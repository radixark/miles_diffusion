"""Paired rank-16 contractions for attention LoRA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(
    x,
    f,
    rows,
    k0,
    M: tl.constexpr,
    k: tl.constexpr,
    stride: tl.constexpr,
    fs: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    segments = tl.cdiv(k, SPLIT * BK)
    acc = tl.full((BM, 32), 0.0, tl.float32)
    for t in range(segments):
        idx = (k0 * segments + t) * BK + tl.arange(0, BK)
        u = tl.load(
            x + rows[:, None] * k + idx[None, :],
            (rows[:, None] < M) & (idx[None, :] < k),
            other=0.0,
        )
        v = tl.load(
            f + idx[:, None] * stride + tl.arange(0, 16)[None, :] * fs,
            idx[:, None] < k,
            other=0.0,
        )
        hi = v.to(tl.bfloat16)
        lo = (v - hi.to(tl.float32)).to(tl.bfloat16)
        w = tl.reshape(tl.join(hi, lo), (BK, 32))
        acc = tl.dot(u, w, acc)
    return acc


@triton.jit
def _lora_input(
    X,
    G,
    A,
    B,
    T,
    M: tl.constexpr,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    # [X @ A.T, G @ B]. Interleave assignments to share the SM grid.
    bid = tl.program_id(0)
    k0 = (bid // 2) % SPLIT
    rows = bid // (SPLIT * 2) * BM + tl.arange(0, BM)
    side = bid % 2
    if side == 0:
        acc = _partial(X, A, rows, k0, M, IN_DIM, 1, IN_DIM, BM, BK, SPLIT)
    else:
        acc = _partial(G, B, rows, k0, M, OUT_DIM, 16, 1, BM, BK, SPLIT)
    a, b = tl.split(tl.reshape(acc, (BM, 16, 2)))
    tl.store(
        T + ((side * SPLIT + k0) * M + rows[:, None]) * 16 + tl.arange(0, 16)[None, :],
        a + b,
        rows[:, None] < M,
    )


@triton.jit
def _lora_pack(T, P, M: tl.constexpr, SPLIT: tl.constexpr):
    index = tl.program_id(0) * 256 + tl.arange(0, 256)
    g = tl.program_id(1)
    x = tl.full([256], 0.0, tl.float32)
    for i in tl.static_range(SPLIT):
        x += tl.load(T + (g * SPLIT + i) * M * 16 + index, index < M * 16, other=0.0)
    hi = x.to(tl.bfloat16)
    lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
    j = tl.program_id(0) * 512 + tl.arange(0, 512)
    tl.store(P + g * M * 32 + j, tl.reshape(tl.join(hi, lo), (512,)), j < M * 32)


@triton.jit
def _lora_grad(
    X,
    G,
    P,
    DA,
    DB,
    M: tl.constexpr,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
):
    # DA.T = X.T @ (G @ B), DB = G.T @ (X @ A.T).
    bid = tl.program_id(0)
    left = bid < IN_DIM // D
    group = tl.where(left, 1, 0)
    x = tl.where(left, X, G)
    n = tl.where(left, IN_DIM, OUT_DIM)
    rows = tl.where(left, bid, bid - IN_DIM // D) * D + tl.arange(0, D)
    acc = tl.full((D, 32), 0.0, tl.float32)
    for i in range(tl.cdiv(M, K)):
        j = i * K + tl.arange(0, K)
        a = tl.load(
            x + j[None, :] * tl.multiple_of(n, 16) + rows[:, None],
            j[None, :] < M,
            other=0.0,
        )
        b = tl.load(
            P + (group * M + j[:, None]) * 32 + tl.arange(0, 32)[None, :],
            j[:, None] < M,
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    high, low = tl.split(tl.reshape(acc, (D, 16, 2)))
    v = 2.0 * (high + low)
    if left:
        tl.store(DA + rows[:, None] + tl.arange(0, 16)[None, :] * IN_DIM, v)
    else:
        tl.store(DB + rows[:, None] * 16 + tl.arange(0, 16)[None, :], v)


def factor_gradients(x, g, a, b):
    """MAGI-2 attention gradients for contiguous BF16 activations and FP32 rank-16 adapters.

    Split the factors and the two intermediate projections into BF16 high and residual
    components. Each pair shares one read of the large input. Reduce in a fixed order
    with FP32 accumulation and apply alpha / rank = 2 once in the final store.
    """
    m, i = x.shape
    o = g.shape[1]
    # Short text and audio segments need more independent K partitions.
    splits = 64 if m <= 1024 else 8
    tmp = a.new_empty(2, splits, m, 16)
    narrow = x.new_empty(2, m, 32)
    da, db = torch.empty_like(a), torch.empty_like(b)
    _lora_input[(triton.cdiv(m, 128) * splits * 2,)](
        x, g, a, b, tmp, m, i, o, 128, 64, splits, num_warps=4, num_stages=3
    )
    _lora_pack[(triton.cdiv(m * 16, 256), 2)](tmp, narrow, m, splits)
    _lora_grad[((i + o) // 128,)](x, g, narrow, da, db, m, i, o, 128, 128, num_warps=4, num_stages=3)
    return da, db
