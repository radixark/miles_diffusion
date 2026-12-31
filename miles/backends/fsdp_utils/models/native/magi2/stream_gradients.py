"""MAGI-2 four-stream weight gradients without materializing FP32 activations.

Match the large-row FP32 batched dot products on B300. Accumulate every sixteenth
channel in FP32, sum 512-channel (pre) or 256-channel (mix) tiles in sequence,
then combine the sixteen lanes. The mix case reuses the original BF16 value
for each of the four output streams.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_lanes(x):
    # Reduce the 16 lanes in index order. tl.sum uses a different reduction tree.
    x = tl.reshape(x, (x.numel // 16, 2, 2, 2, 2))
    a, b = tl.split(x)
    a0, a1 = tl.split(a)
    b0, b1 = tl.split(b)
    a00, a01 = tl.split(a0)
    a10, a11 = tl.split(a1)
    b00, b01 = tl.split(b0)
    b10, b11 = tl.split(b1)
    v0, v8 = tl.split(a00)
    v4, v12 = tl.split(a01)
    v2, v10 = tl.split(a10)
    v6, v14 = tl.split(a11)
    v1, v9 = tl.split(b00)
    v5, v13 = tl.split(b01)
    v3, v11 = tl.split(b10)
    v7, v15 = tl.split(b11)
    return v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15


@triton.jit
def _stream_dots(X, G, Out, N, MIX: tl.constexpr):
    # B300 at ~4,500 rows. Give each mix row one warp to limit register pressure.
    ROWS: tl.constexpr = 8 if MIX else 2
    TILE: tl.constexpr = 256 if MIX else 512
    p = tl.arange(0, 64 * ROWS)
    base = tl.program_id(0) * ROWS
    row = base + p // 64
    channel = p % 16
    x_offset = (row * 4 + (p // 16) % 4) * 6144 + channel
    g_offset = row * (24576 if MIX else 6144) + channel
    d0 = tl.full((64 * ROWS,), 0.0, tl.float32)
    d1 = d0
    d2 = d0
    d3 = d0
    for k in tl.range(6144 // TILE, num_stages=1):
        s0 = tl.full((64 * ROWS,), 0.0, tl.float32)
        s1 = s0
        s2 = s0
        s3 = s0
        for i in tl.static_range(TILE // 16):
            pos = k * TILE + i * 16
            x = tl.load(X + x_offset + pos, row < N, other=0.0).to(tl.float32)
            g = G + g_offset + pos
            s0 = tl.fma(x, tl.load(g, row < N, other=0.0).to(tl.float32), s0)
            if MIX:
                s1 = tl.fma(x, tl.load(g + 6144, row < N, other=0.0).to(tl.float32), s1)
                s2 = tl.fma(x, tl.load(g + 12288, row < N, other=0.0).to(tl.float32), s2)
                s3 = tl.fma(x, tl.load(g + 18432, row < N, other=0.0).to(tl.float32), s3)
        d0 += s0
        if MIX:
            d1 += s1
            d2 += s2
            d3 += s3
    q = base * 4 + tl.arange(0, ROWS * 4)
    if MIX:
        target = Out + (q // 4) * 16 + q % 4
        tl.store(target, _sum_lanes(d0), q < N * 4)
        tl.store(target + 4, _sum_lanes(d1), q < N * 4)
        tl.store(target + 8, _sum_lanes(d2), q < N * 4)
        tl.store(target + 12, _sum_lanes(d3), q < N * 4)
    else:
        tl.store(Out + q, _sum_lanes(d0), q < N * 4)


def stream_weight_grads(x, dh, dy):
    n = len(x)
    # cuBLAS changes its reduction order for short rows of batched products.
    if n < 4096:
        xt = x.float().mT
        return torch.bmm(dh.float()[:, None], xt)[:, 0], torch.bmm(dy.float(), xt)
    pre = x.new_empty(n, 4, dtype=torch.float32)
    mix = x.new_empty(n, 4, 4, dtype=torch.float32)
    _stream_dots[(triton.cdiv(n, 2),)](
        x, dh, pre, n, False, num_warps=1, enable_fp_fusion=False, enable_reflect_ftz=False
    )
    _stream_dots[(triton.cdiv(n, 8),)](
        x, dy, mix, n, True, num_warps=8, enable_fp_fusion=False, enable_reflect_ftz=False
    )
    return pre, mix
