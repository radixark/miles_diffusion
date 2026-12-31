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
