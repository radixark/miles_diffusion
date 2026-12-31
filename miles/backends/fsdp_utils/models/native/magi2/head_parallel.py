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


def run_by_head(rows, expert_ids, weights, experts):
    group = experts.ep_group
    if (
        group is None
        or dist.get_world_size(group) != 8
        or experts.num_experts != 4096
        or len(rows) % 16
        or rows.shape[1] != 512
        or weights.shape != (len(rows), 8)
        or weights.dtype != torch.float32
        or rows.dtype != torch.bfloat16
        or not rows.is_cuda
    ):
        raise ValueError("Expected MAGI-2 Base BF16, EP8, 16 heads and 8 FP32 router weights per head")
    counts = [len(rows) // 8] * 8

    def dispatch(t):
        by_rank = t.view(-1, 8, 2, t.size(1)).transpose(0, 1).reshape_as(t)
        return _exchange(by_rank, counts, counts, group)

    received = dispatch(rows)
    local_ids, order = dispatch(expert_ids % 512).sort(dim=1)
    scores = dispatch(weights).gather(1, order)
    # First sort orders a row's choices, second sort groups the rows of each expert.
    sorted_ids, by_expert = local_ids.flatten().sort(stable=True)
    offsets = torch.searchsorted(sorted_ids, torch.arange(513, device=rows.device))
    by_choice = torch.empty_like(by_expert).scatter_(0, by_expert, torch.arange(len(by_expert), device=rows.device))
    values = experts(_Expand.apply(received, by_expert, by_choice), offsets.diff())
    combined = _WeightedSum.apply(values, scores, by_expert, by_choice)
    returned = _exchange(combined, counts, counts, group)
    return returned.view(8, -1, 2, 512).transpose(0, 1).reshape_as(rows)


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
    # One warp per expert output. Sum the score gradient in the same order as the contiguous
    # FP32 reduction of a 512-wide row in PyTorch 2.11 (four accumulators per lane).
    index = tl.program_id(0)
    lane = tl.arange(0, 32)
    choice = tl.load(by_expert + index).to(tl.int32)
    weight = tl.load(scores + choice)
    total = tl.full((32,), 0.0, tl.float32)
    for offset in tl.static_range(4):
        part = tl.full((32,), 0.0, tl.float32)
        for n in tl.static_range(4):
            col = lane * 4 + n * 128 + offset
            value = tl.load(values + index * 512 + col).to(tl.float32)
            dy = tl.load(grad + (choice // 8) * 512 + col).to(tl.float32)
            tl.store(dvalues + index * 512 + col, dy * weight)
            part = libdevice.add_rn(part, libdevice.mul_rn(value, dy))
        total = libdevice.add_rn(total, part)
    tl.store(dscores + choice, tl.sum(total, axis=0))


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
        _combine_backward[(len(values),)](
            values, scores, by_expert, grad.contiguous(), dvalues, dscores, num_warps=1, enable_fp_fusion=False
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


class _Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, by_expert, by_choice):
        ctx.save_for_backward(by_choice)
        return rows.index_select(0, by_expert // 8)

    @staticmethod
    def backward(ctx, dy):
        (by_choice,) = ctx.saved_tensors
        n = len(by_choice) // 8
        dx = dy.new_empty(n, 512)
        _reduce_choices[(n,)](dy.contiguous(), by_choice, dx)
        return dx, None, None
