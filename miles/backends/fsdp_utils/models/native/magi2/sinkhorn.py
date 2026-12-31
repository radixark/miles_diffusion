"""Four-stream Sinkhorn updates for MAGI-2. Input and gradient are FP32."""

import torch
import triton
import triton.language as tl


@triton.jit
def _column_sum(x):
    # For contiguous [N, 4, 4] tensors, PyTorch 2.11 sums columns serially.
    # The reduction across a row pairs lanes (0, 2) and (1, 3).
    value = tl.permute(x, (0, 2, 1))
    even, odd = tl.split(tl.reshape(value, (x.shape[0], 4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return ((a + b) + c) + d


@triton.jit
def _normalize(X, Mix, Sums, Y, Count, B: tl.constexpr):
    start = tl.program_id(0) * B
    item = (start + tl.arange(0, B))[:, None, None]
    rc = tl.arange(0, 4)
    offsets = item * 16 + rc[None, :, None] * 4 + rc[None, None, :]
    denom = (start + tl.arange(0, B))[:, None] * 4 + rc[None, :]
    valid = start + tl.arange(0, B) < Count
    a = tl.load(X + offsets, valid[:, None, None], other=1.0)
    for i in tl.range(20, loop_unroll_factor=1):
        s = _column_sum(a) + 1.0e-12
        a = tl.div_rn(a, tl.broadcast_to(s[:, None, :], a.shape))
        tl.store(Sums + (2 * i) * Count * 4 + denom, s, valid[:, None])
        tl.store(Mix + (2 * i) * Count * 16 + offsets, a, valid[:, None, None])
        t = tl.sum(a, axis=2) + 1.0e-12
        a = tl.div_rn(a, tl.broadcast_to(t[:, :, None], a.shape))
        tl.store(Sums + (2 * i + 1) * Count * 4 + denom, t, valid[:, None])
        tl.store(Mix + (2 * i + 1) * Count * 16 + offsets, a, valid[:, None, None])
    tl.store(Y + offsets, a, valid[:, None, None])


@triton.jit
def _grad(G, Mix, Sums, DX, Count, B: tl.constexpr):
    start = tl.program_id(0) * B
    item = (start + tl.arange(0, B))[:, None, None]
    rc = tl.arange(0, 4)
    offsets = item * 16 + rc[None, :, None] * 4 + rc[None, None, :]
    denom = (start + tl.arange(0, B))[:, None] * 4 + rc[None, :]
    valid = start + tl.arange(0, B) < Count
    g = tl.load(G + offsets, valid[:, None, None], other=0.0)
    for i in tl.range(20, loop_unroll_factor=1):
        j = 39 - 2 * i
        a = tl.load(Mix + j * Count * 16 + offsets, valid[:, None, None], other=0.0)
        t = tl.load(Sums + j * Count * 4 + denom, valid[:, None], other=1.0)
        den = tl.broadcast_to(t[:, :, None], g.shape)
        # Differentiate u / sum(u) using the rounded quotient stored in Mix.
        d = tl.sum(-g * tl.div_rn(a, den), axis=2)
        g = tl.div_rn(g, den) + d[:, :, None]
        a = tl.load(Mix + (j - 1) * Count * 16 + offsets, valid[:, None, None], other=0.0)
        t = tl.load(Sums + (j - 1) * Count * 4 + denom, valid[:, None], other=1.0)
        den = tl.broadcast_to(t[:, None, :], g.shape)
        d = _column_sum(-g * tl.div_rn(a, den))
        g = tl.div_rn(g, den) + d[:, None, :]
    tl.store(DX + offsets, g, valid[:, None, None])


class NormalizeMix(torch.autograd.Function):
    """Run all 20 column/row rounds in one launch per direction, retaining rounded FP32 intermediates."""

    @staticmethod
    def forward(ctx, x):
        n = len(x)
        if x.dtype != torch.float32 or x.shape != (n, 4, 4) or not x.is_cuda or not x.is_contiguous():
            raise ValueError("Expected contiguous FP32 MAGI-2 mixing matrices on CUDA")
        y = torch.empty_like(x)
        a = x.new_empty((40, n, 4, 4))
        t = x.new_empty((40, n, 4))
        _normalize[(triton.cdiv(n, 8),)](x, a, t, y, n, 8, enable_fp_fusion=False, enable_reflect_ftz=False)
        ctx.save_for_backward(a, t)
        return y

    @staticmethod
    def backward(ctx, g):
        a, t = ctx.saved_tensors
        dx = torch.empty_like(g, memory_format=torch.contiguous_format)
        _grad[(triton.cdiv(len(g), 8),)](
            g.contiguous(), a, t, dx, len(g), 8, enable_fp_fusion=False, enable_reflect_ftz=False
        )
        return dx
