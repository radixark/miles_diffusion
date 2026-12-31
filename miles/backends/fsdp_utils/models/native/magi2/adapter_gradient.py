"""Optional MAGI-2 LoRA gradient paths. Both keep the merged weight for forward and input gradients.

Factored mode contracts through the rank dimension. Split mode keeps the full BF16 weight
gradient and splits the adapter factors into two BF16 tensors for the last two products.
"""

import torch
from torch.nn import functional as F


def _contract(x, y, factor):
    """Compute (x @ factor).T @ y without rounding a full-size weight gradient to BF16."""
    if factor.dtype == torch.float32:
        return (x.float() @ factor).T @ y.float()

    projected = torch.mm(x, factor, out_dtype=torch.float32)
    # Keep two BF16 parts of each projected value and sum their products in FP32.
    high = projected.bfloat16()
    low = (projected - high).bfloat16()
    return torch.mm(high.T, y, out_dtype=torch.float32) + torch.mm(low.T, y, out_dtype=torch.float32)


def _split_product(x, factor):
    """Multiply a BF16 weight gradient by a narrow factor. Accumulate both contributions in FP32."""
    if factor.dtype == torch.bfloat16:
        return torch.mm(x, factor, out_dtype=torch.float32)
    high = factor.bfloat16()
    low = (factor - high).bfloat16()
    # Share the read of the large weight gradient across both products.
    packed = torch.cat((high, low), dim=1)
    first, second = torch.mm(x, packed, out_dtype=torch.float32).chunk(2, dim=1)
    return first + second


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, merged, a, b, split):
        ctx.split = split
        ctx.save_for_backward(x, merged, a, b)
        return F.linear(x, merged)

    @staticmethod
    def backward(ctx, grad):
        x, merged, a, b = ctx.saved_tensors
        dx = grad @ merged if ctx.needs_input_grad[0] else None
        if ctx.split:
            dw = grad.T @ x
            da = 2.0 * _split_product(dw.T, b).T
            db = 2.0 * _split_product(dw, a.T)
        elif (
            x.is_cuda
            and x.dtype == grad.dtype == torch.bfloat16
            and a.dtype == b.dtype == torch.float32
            and a.shape == (16, x.size(1))
            and b.shape == (grad.size(1), 16)
            and 0 < x.size(0) <= 65536
            and (x.size(1), grad.size(1)) in ((6144, 10240), (8192, 6144))
            and torch.cuda.get_device_capability(x.device) == (10, 3)
        ):
            from .rank16 import factor_gradients

            da, db = factor_gradients(x.contiguous(), grad.contiguous(), a.contiguous(), b.contiguous())
        else:
            da = 2.0 * _contract(grad, x, b)
            db = 2.0 * _contract(x, grad, a.T).T
        return dx, None, da.to(a.dtype), db.to(b.dtype), None


def project(x, base, a, b, counts, *, split=False):
    """Forward uses the same BF16 weight and FP32 rank-16 merge as the regular fast path."""
    if (
        base.requires_grad
        or base.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Expected a frozen BF16 base and BF16 or FP32 LoRA factors")
    from .adapter_merge import merge_attention

    with torch.no_grad():
        merged = merge_attention(base, a, b)
    if len(base) == 1:
        return _Projection.apply(x, merged[0], a[0], b[0], split)
    # UnbindBackward inserts zero gradients for modes that are absent on this rank.
    parts = [
        _Projection.apply(rows, w, ai, bi, split)
        for rows, w, ai, bi in zip(x.split(counts), merged.unbind(), a.unbind(), b.unbind(), strict=True)
        if len(rows)
    ]
    return torch.cat(parts) if len(parts) > 1 else parts[0]
