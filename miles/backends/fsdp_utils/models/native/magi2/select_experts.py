"""MAGI-2 Base's eight expert choices from each 256-way FP32 router row."""

import torch
import triton
import triton.language as tl


@triton.jit
def _select(S, B, V, IDS, ROWS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 256)
    score = tl.load(S + row * 256 + col) + tl.load(B + (row // ROWS) * 256 + col)
    # Sortable signed keys preserve -0 before +0 and put NaNs above the numeric range.
    bits = score.to(tl.int32, bitcast=True)
    key = bits ^ tl.where(bits < 0, 0x7FFFFFFF, 0)
    key = tl.where(score != score, 0x7FFFFFFF, key)
    cutoff = tl.min(tl.topk(key, 8, dim=0), axis=0)
    # PyTorch CUDA's small-row topk writes all strict winners in source order,
    # then fills the remaining slots with the first experts tied at the cutoff.
    above = key > cutoff
    tied = key == cutoff
    count = tl.sum(above.to(tl.int32), 0)
    slot = tl.where(above, tl.cumsum(above.to(tl.int32), 0), count + tl.cumsum(tied.to(tl.int32), 0)) - 1
    take = above | (tied & (slot < 8))
    tl.store(V + row * 8 + slot, score, take)
    tl.store(IDS + row * 8 + slot, col, take)


@torch.no_grad()
def select_experts(scores, bias):
    """Return integer choices only. The router still gathers the original differentiable scores."""
    out = scores.new_empty((*scores.shape[:2], 8))
    ids = torch.empty_like(out, dtype=torch.long)
    _select[(scores.numel() // 256,)](scores, bias, out, ids, scores.size(1), num_warps=1)
    return ids.gather(-1, out.sort(-1, descending=True).indices)


@triton.jit
def _router_dx(Indices, Weight, Grad, Out, Rows: tl.constexpr):
    # sigmoid_backward is zero outside top-8. Preserve the increasing expert order of
    # the dense FP32 contraction, then round just once at the BF16 input boundary.
    h = tl.program_id(1)
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    acc = tl.full((512,), 0.0, tl.float32)
    for i in tl.static_range(8):
        choice = (h * Rows + row) * 8 + i
        index = tl.load(Indices + choice).to(tl.int32)
        g = tl.load(Grad + choice)
        w = tl.load(Weight + (h * 256 + index) * 512 + col)
        acc = tl.fma(g, w, acc)
    tl.store(Out + (row * 2 + h) * 512 + col, acc)


class _Selected(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, weight, bias):
        # All 256 experts compete. Bias affects which scores win, never their values.
        x = rows.view(-1, 2, 512).float().transpose(0, 1)
        scores = torch.bmm(x, weight.view(2, 256, 512).mT).sigmoid()
        ids = select_experts(scores, bias)
        selected = scores.gather(-1, ids)
        ordered, order = ids.sort(dim=-1)
        ctx.mark_non_differentiable(ordered, order)
        ctx.save_for_backward(weight, selected, ordered, order)
        return selected, ordered, order

    @staticmethod
    def backward(ctx, grad, _ids, _order):
        weight, selected, ids, order = ctx.saved_tensors
        values = torch.ops.aten.sigmoid_backward(grad, selected).gather(-1, order)
        n = ids.size(1)
        dx = weight.new_empty(n * 2, 512, dtype=torch.bfloat16)
        _router_dx[(n, 2)](ids, weight, values, dx, n, num_warps=4, enable_reflect_ftz=False)
        return dx, None, None


def local_choices(rows, router, rank):
    """Route two complete heads locally. Normalize in score order before sorting by expert id."""
    weight = router.weight.narrow(0, rank * 512, 512).contiguous()
    bias = router.expert_bias.narrow(0, rank * 512, 512).contiguous()
    selected, ids, order = _Selected.apply(rows, weight, bias)
    weights = torch.nn.functional.normalize(selected, p=1, dim=-1, eps=1e-12) * router.route_scale
    scores = weights.gather(-1, order)
    ids = ids + torch.arange(2, device=ids.device)[:, None, None] * 256
    return ids.transpose(0, 1).reshape(-1, 8), scores.transpose(0, 1).reshape(-1, 8)
