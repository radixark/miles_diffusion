"""MAGI-2 Base normalizations and rotary embedding on the BF16 attention-LoRA path.

The four-stream projection consumes normalized FP32 rows. The two branch inputs and rotated
query/key heads need BF16. Round to BF16 at those boundaries only. Accumulate four FP32 lanes
per thread in PyTorch's reduction order, first within a warp, then across the 16 warps of a
24576-wide row. The intermediate squares and products never have to be written to global memory.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _dot4(
    X,
    G,
    Out,
    W,
    A,
    B,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    SQR: tl.constexpr,
    WEIGHT: tl.constexpr,
    GROUP: tl.constexpr = 1,
):
    row = tl.program_id(0)
    idx = tl.arange(0, WIDTH * 4)
    acc = tl.full((WIDTH * 4,), 0.0, tl.float32)
    mode = (row >= A).to(tl.int32) + (row >= B).to(tl.int32)
    for off in tl.static_range(D // (WIDTH * 4)):
        j = row * D + off * WIDTH * 4 + idx
        x = tl.load(X + j).to(tl.float32)
        if SQR:
            g = x
        else:
            g = tl.load(G + (row // GROUP) * D + off * WIDTH * 4 + idx).to(tl.float32)
            if WEIGHT:
                w = tl.load(W + mode * D + off * WIDTH * 4 + idx)
                g = libdevice.mul_rn(g, w)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(x, g))
    # Combine the vector lanes in order. For the long rows reduce each warp before the block.
    left, right = tl.split(tl.reshape(acc, (WIDTH, 2, 2)))
    a, c = tl.split(left)
    b, d = tl.split(right)
    vals = ((a + b) + c) + d
    if WIDTH == 512:
        vals = tl.sum(tl.reshape(vals, (16, 32)), axis=1)
    total = tl.sum(vals, axis=0)
    tl.store(Out + row, total)


def _row_dot(x, g=None, w=None, a=0, b=0, *, group=1):
    """Compute one dot per row. A branch shares its gradient factor across all four streams."""
    d = x.size(-1)
    out = torch.empty(x.numel() // d, dtype=torch.float32, device=x.device)
    width = 512 if d == 24576 else 32
    _dot4[(len(out),)](
        x, g, out, w, a, b, d, width, g is None, w is not None, group, num_warps=width // 32, enable_fp_fusion=False
    )
    return out.view(*x.shape[:-1], 1)


@triton.jit
def _scale(X, G, W, R, A, Y, T, U, D: tl.constexpr, BLOCK: tl.constexpr, BWD: tl.constexpr, WEIGHT: tl.constexpr):
    t = tl.program_id(0)
    i = t * BLOCK + tl.arange(0, BLOCK)
    row = t // (D // BLOCK)
    x = tl.load(X + i).to(tl.float32)
    r = tl.load(R + row)
    if WEIGHT:
        start = ((row >= T).to(tl.int32) + (row >= U).to(tl.int32)) * D
        w = tl.load(W + start + i % D)
    if BWD:
        g = tl.load(G + i).to(tl.float32)
        if WEIGHT:
            g = libdevice.mul_rn(g, w)
        a = tl.load(A + row)
        y = libdevice.add_rn(libdevice.mul_rn(g, r), libdevice.mul_rn(a, 2.0 * x))
    else:
        y = libdevice.mul_rn(x, r)
        if WEIGHT:
            y = libdevice.mul_rn(y, w)
    tl.store(Y + i, y)


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, a, b):
        d = x.size(1)
        sums = _row_dot(x)
        r = torch.rsqrt(sums * (1.0 / d) + 1e-6)
        ctx.save_for_backward(x, w, r)
        ctx.bounds = a, b
        y = torch.empty_like(x, dtype=torch.float32 if w is None else torch.bfloat16)
        _scale[(x.numel() // 1024,)](
            x, None, w, r, None, y, a, b, d, 1024, False, w is not None, enable_fp_fusion=False
        )
        return y

    @staticmethod
    def backward(ctx, g):
        x, w, r = ctx.saved_tensors
        t, u = ctx.bounds
        return _rms_backward(x, g, w, r, t, u), None, None, None


def _rms_backward(x, g, w, r, t, u):
    g = g.contiguous()
    d = x.size(1)
    dr = _row_dot(x, g, w, t, u)
    a = -0.5 * dr * r.pow(3) / d
    out = torch.empty_like(x)
    _scale[(x.numel() // 1024,)](x, g, w, r, a, out, t, u, d, 1024, True, w is not None, enable_fp_fusion=False)
    return out


@triton.jit
def _sum128(val):
    left, right = tl.split(tl.reshape(val, (32, 2, 2)))
    x0, x2 = tl.split(left)
    x1, x3 = tl.split(right)
    return tl.sum(((x0 + x1) + x2) + x3, axis=0)


@triton.jit
def _rotate(val, cos, sin, idx, BWD: tl.constexpr):
    # First 48 pairs of each 128-dimensional head rotate. Leave the last 32 channels intact.
    other = tl.where(idx < 48, idx + 48, idx - 48)
    pair = tl.gather(val, other, axis=0)
    cs = libdevice.mul_rn(val, cos)
    sn = libdevice.mul_rn(pair, sin)
    if BWD:
        return tl.where(idx < 48, cs + sn, tl.where(idx < 96, cs - sn, val))
    return tl.where(idx < 48, cs - sn, tl.where(idx < 96, cs + sn, val))


@triton.jit
def _qk(
    X, W, C, S, ORDER, G, Y, A, B, H: tl.constexpr, STRIDE: tl.constexpr, BWD: tl.constexpr, ROWS: tl.constexpr = 0
):
    bid = tl.program_id(0)
    seq = bid // H
    h = bid % H
    src = tl.load(ORDER + seq).to(tl.int32)
    mode = (src >= A).to(tl.int32) + (src >= B).to(tl.int32)
    j = tl.arange(0, 128)
    x = tl.load(X + src * STRIDE + h * 128 + j).to(tl.float32)
    w = tl.load(W + mode * 128 + j)
    c = tl.load(C + seq * 48 + j % 48)
    s = tl.load(S + seq * 48 + j % 48)
    r = libdevice.rsqrt(_sum128(x * x) * (1.0 / 128.0) + 1e-6)
    if ROWS:
        # At each destination, an eight-head query group shares one K and one V head.
        if H == 64:
            dst = ((h // 8 * ROWS + seq) * 10 + h % 8) * 128 + j
        else:
            dst = ((h * ROWS + seq) * 10 + 8) * 128 + j
        back = src * STRIDE + h * 128 + j
    else:
        dst = bid * 128 + j
        back = (src * H + h) * 128 + j
    if BWD:
        g = tl.load(G + dst).to(tl.float32)
        dy = _rotate(g, c, s, j, True) * w
        dr = _sum128(dy * x)
        a = -0.5 * dr * ((r * r) * r) / 128.0
        dx = libdevice.add_rn(libdevice.mul_rn(dy, r), libdevice.mul_rn(2.0 * x, a))
        tl.store(Y + back, dx)
        if ROWS and H == 8:
            tl.store(Y + back + 1024, tl.load(G + dst + 128))
    else:
        y = _rotate(libdevice.mul_rn(libdevice.mul_rn(x, r), w), c, s, j, False)
        tl.store(Y + dst, y)
        if ROWS and H == 8:
            tl.store(Y + dst + 128, tl.load(X + back + 1024))


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, c, s, order, a, b):
        ctx.save_for_backward(x, w, c, s, order)
        ctx.bounds = a, b
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        _qk[(x.numel() // 128,)](
            x, w, c, s, order, None, y, a, b, x.shape[1], x.stride(0), False, num_warps=1, enable_fp_fusion=False
        )
        return y

    @staticmethod
    def backward(ctx, g):
        x, w, c, s, order = ctx.saved_tensors
        a, b = ctx.bounds
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        _qk[(x.numel() // 128,)](
            x,
            w,
            c,
            s,
            order,
            g.contiguous(),
            out,
            a,
            b,
            x.shape[1],
            x.stride(0),
            True,
            num_warps=1,
            enable_fp_fusion=False,
        )
        return out, None, None, None, None, None, None


def _boundaries(layer, n, counts, dim):
    """Rows are ordered by modality. Shared weights always index the first slice."""
    weight = layer.weight
    if (
        layer.num_modalities not in (1, 3)
        or weight.requires_grad
        or weight.dtype != torch.float32
        or weight.numel() != layer.num_modalities * dim
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected one or three frozen contiguous FP32 norm weights")
    if layer.num_modalities == 1:
        return n, n
    return counts[0], counts[0] + counts[1]


def normalize(x, layer=None, counts=None):
    """Normalize a flattened residual stream or a branch input with a frozen modality weight."""
    dim = 24576 if layer is None else 6144
    if (
        not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.size(1) != dim
        or not x.is_cuda
        or not 0 < len(x) <= 65535
    ):
        raise ValueError("Expected contiguous BF16 MAGI-2 Base rows on CUDA")
    if layer is None:
        return _RMS.apply(x, None, 0, 0)
    return _RMS.apply(x, layer.weight, *_boundaries(layer, len(x), counts, dim))


def rotate(x, layer, rope, order):
    """Normalize Q or K in modality order, then rotate it in sequence order."""
    if (
        x.shape[1:] not in ((64, 128), (8, 128))
        or x.stride()[1:] != (128, 1)
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not 0 < len(x) <= 65535
        or x.stride(0) * len(x) >= 2**31
        or not all(t.shape == (len(x), 48) and t.dtype == torch.float32 and t.is_contiguous() for t in rope)
    ):
        raise ValueError("Expected MAGI-2 Base BF16 heads and contiguous FP32 rotary tables")
    bounds = _boundaries(layer, len(x), order.rows_per_modality, 128)
    return _Rotate.apply(x, layer.weight, *rope, order.to_sequence, *bounds)


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, q, k, c, s, order, a, b):
        ctx.save_for_backward(x, q, k, c, s, order)
        ctx.bounds = a, b
        packed = x.new_empty(8, len(x), 10, 128)
        for w, h, offset in ((q, 64, 0), (k, 8, 8192)):
            _qk[(len(x) * h,)](
                x[:, offset:],
                w,
                c,
                s,
                order,
                None,
                packed,
                a,
                b,
                h,
                10240,
                False,
                len(x),
                num_warps=1,
                enable_fp_fusion=False,
            )
        return packed

    @staticmethod
    def backward(ctx, grad):
        x, q, k, c, s, order = ctx.saved_tensors
        a, b = ctx.bounds
        packed = grad.contiguous()
        out = torch.empty_like(x)
        for w, h, offset in ((q, 64, 0), (k, 8, 8192)):
            _qk[(len(x) * h,)](
                x[:, offset:],
                w,
                c,
                s,
                order,
                packed,
                out[:, offset:],
                a,
                b,
                h,
                10240,
                True,
                len(x),
                num_warps=1,
                enable_fp_fusion=False,
            )
        return out, None, None, None, None, None, None, None


def pack_qkv(x, q, k, rope, order):
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[1:] != (10240,)
        or not x.is_contiguous()
        or not 0 < len(x) <= 65535
        or q.num_modalities != k.num_modalities
        or not all(t.shape == (len(x), 48) and t.dtype == torch.float32 and t.is_contiguous() for t in rope)
    ):
        raise ValueError("Expected MAGI-2 Base contiguous BF16 QKV and matching FP32 rotary tables")
    bounds = _boundaries(q, len(x), order.rows_per_modality, 128)
    _boundaries(k, len(x), order.rows_per_modality, 128)
    return _Pack.apply(x, q.weight, k.weight, *rope, order.to_sequence, *bounds)
