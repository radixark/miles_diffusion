"""Fused BF16 weight materialization for MAGI-2's frozen attention projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge(W, A, B, Z, M: tl.constexpr, N: tl.constexpr):
    tile = tl.program_id(0)
    g = tl.program_id(1)
    rows = (tile // (N // 64)) * 64 + tl.arange(0, 64)
    cols = (tile % (N // 64)) * 64 + tl.arange(0, 64)
    p = (g * M + rows[:, None]) * N + cols[None, :]
    base = tl.load(W + p).to(tl.float32)
    # Match the FP32 SGEMM reduction over rank 16. A tensor-core dot can round differently.
    delta = tl.full([64, 64], 0.0, tl.float32)
    for i in tl.static_range(16):
        x = tl.load(B + (g * M + rows) * 16 + i).to(tl.float32)
        y = tl.load(A + (g * 16 + i) * N + cols).to(tl.float32)
        delta = tl.fma(x[:, None], y[None, :], delta)
    tl.store(Z + p, base + 2.0 * delta)


class _MergedWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, a, b):
        groups, m, n = base.shape
        ctx.save_for_backward(a, b)
        result = torch.empty_like(base)
        _merge[(m // 64 * (n // 64), groups)](base, a, b, result, m, n, num_warps=4, enable_reflect_ftz=False)
        return result

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        wide = grad.float()
        da = torch.bmm(b.float().mT, wide)
        db = torch.bmm(wide, a.float().mT)
        return None, da.mul_(2).to(a.dtype), db.mul_(2).to(b.dtype)


def merge_attention(base, a, b):
    """The caller has checked rank 16, scale two and BF16 weights."""
    if (
        base.is_cuda
        and not base.requires_grad
        and base.shape[1:] in ((10240, 6144), (6144, 8192))
        and a.dtype == b.dtype
        and a.dtype in (torch.bfloat16, torch.float32)
        and all(t.is_contiguous() for t in (base, a, b))
        and a.shape == (len(base), 16, base.size(2))
        and b.shape == (len(base), base.size(1), 16)
    ):
        return _MergedWeight.apply(base, a, b)
    return base.float().baddbmm_(b.float(), a.float(), alpha=2).bfloat16()
