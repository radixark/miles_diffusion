"""Direct exchange of MAGI-2 Base's 16 expert heads over EP8.

A rank owns exactly two heads. All eight choices of a head are local to the same rank, so each source
sends an equal share of its rows to each peer. There is no second reduction across peers. Keep the
expert id order and separate FP32 rounding of each multiply and add in the generic expert path.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from miles.backends.fsdp_utils.expert_parallel import _exchange


def run_by_head(x, router, experts):
    """Send each pair of heads once. Compute both router scores and expert outputs on the receiving rank."""
    group = experts.ep_group
    if (
        group is None
        or dist.get_world_size(group) != 8
        or experts.num_experts != 4096
        or x.ndim != 2
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or router.top_k != 8
        or router.weight.shape != (4096, 512)
        or router.weight.dtype != torch.float32
        or router.expert_bias.dtype != torch.float32
        or router.weight.requires_grad
    ):
        raise ValueError("Expected MAGI-2 Base BF16, EP8 with a frozen FP32 router and eight choices per head")
    from .select_experts import local_choices

    counts = [len(x) * 2] * 8
    by_rank = x.reshape(-1, 8, 2, 512).transpose(0, 1).reshape(-1, 512)
    received = _exchange(by_rank, counts, counts, group)
    local_ids, scores = local_choices(received, router, dist.get_rank(group))
    # Each row's choices are already in expert-id order.
    sorted_ids, by_expert = local_ids.flatten().sort(stable=True)
    offsets = torch.searchsorted(sorted_ids, torch.arange(513, device=x.device))
    by_choice = torch.empty_like(by_expert).scatter_(0, by_expert, torch.arange(len(by_expert), device=x.device))
    values = experts(received, offsets.diff(), routing=(by_expert // 8, by_choice))
    combined = _WeightedSum.apply(values, scores, by_expert, by_choice)
    returned = _exchange(combined, counts, counts, group)
    return returned.view(8, -1, 2, 512).transpose(0, 1).reshape_as(x)


@triton.jit
def _combine(values, scores, by_choice, result):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    total = tl.full([512], 0.0, tl.float32)
    for k in tl.static_range(8):
        choice = row * 8 + k
        index = tl.load(by_choice + choice).to(tl.int32)
        weight = tl.load(scores + choice)
        value = tl.load(values + index * 512 + col).to(tl.float32)
        total = libdevice.add_rn(total, libdevice.mul_rn(weight, value))
    tl.store(result + row * 512 + col, total)


@triton.jit
def _combine_backward(values, scores, by_expert, grad, dvalues, dscores):
    # Process two choices per CTA. One warp owns a 512-wide dot: add four stripes of 128
    # in order, then the four adjacent values per lane, before reducing across lanes.
    index = tl.program_id(0) * 2 + tl.arange(0, 2)
    choice = tl.load(by_expert + index).to(tl.int32)
    weight = tl.load(scores + choice)
    for n in tl.static_range(4):
        col = tl.arange(0, 128) + n * 128
        j = index[:, None] * 512 + col[None, :]
        value = tl.load(values + j).to(tl.float32)
        dy = tl.load(grad + (choice[:, None] // 8) * 512 + col[None, :]).to(tl.float32)
        tl.store(dvalues + j, dy * weight[:, None])
        product = libdevice.mul_rn(value, dy)
        if n == 0:
            dot = product
        else:
            dot = libdevice.add_rn(dot, product)
    left, right = tl.split(tl.reshape(dot, (2, 32, 2, 2)))
    a, c = tl.split(left)
    b, d = tl.split(right)
    tl.store(dscores + choice, tl.sum(((a + b) + c) + d, axis=1))


class _WeightedSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, scores, by_expert, by_choice):
        ctx.save_for_backward(values, scores, by_expert)
        result = values.new_empty(scores.size(0), 512)
        _combine[(len(scores),)](values, scores, by_choice, result, num_warps=4, enable_fp_fusion=False)
        return result

    @staticmethod
    def backward(ctx, grad):
        values, scores, by_expert = ctx.saved_tensors
        dvalues, dscores = torch.empty_like(values), torch.empty_like(scores)
        _combine_backward[(len(values) // 2,)](
            values, scores, by_expert, grad.contiguous(), dvalues, dscores, num_warps=2, enable_fp_fusion=False
        )
        return dvalues, dscores, None, None


@triton.jit
def _reduce_choices(G, ByChoice, DX):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    # Each row has eight distinct experts. Sum in ascending expert id order, rounding
    # at every BF16 addition, as in the deterministic backward of index_select.
    acc = tl.full((512,), 0.0, tl.bfloat16)
    for k in tl.static_range(8):
        idx = tl.load(ByChoice + row * 8 + k).to(tl.int32)
        x = tl.load(G + idx * 512 + col)
        acc = (acc + x).to(tl.bfloat16)
    tl.store(DX + row * 512 + col, acc)


def reduce_choices(dy, by_choice):
    n = len(by_choice) // 8
    dx = dy.new_empty(n, 512)
    _reduce_choices[(n,)](dy.contiguous(), by_choice, dx)
    return dx
