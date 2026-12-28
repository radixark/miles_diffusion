"""A building block of native model families: linears without bias on rows grouped by group, each group its own weight.

    rows [R, in], sorted by group  --  group g's rows through weight[g] [out, in]  -->  [R, out]

A layer's experts (N experts) and modality-specific projections (N modalities) are both this. Under native LoRA
(``native_lora``) each group also carries its own adapter, whose low-rank update the forward adds to its rows' output.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from ..dtensor import to_local

# torch._grouped_mm refuses 1024 groups or more.
MAX_GROUPS_PER_CALL = 1023


class GroupedLinear(nn.Module):
    """``weight`` [num_groups, out_features, in_features] in the ``"stacked"`` layout, or the groups' rows one under the
    other, [num_groups * out_features, in_features], in the ``"concatenated"`` one: the layout the checkpoint keeps, which
    FSDP splits evenly where the groups are few. Split over expert-parallel ranks, a stacked weight leaves each rank a
    share of the groups."""

    # Native LoRA sets these on a module it adapts, with lora_A.weight [num_groups, r, in] and lora_B.weight
    # [num_groups, out, r].
    lora_scaling: float | None = None
    lora_enabled: bool = True
    lora_merged_forward: bool = False

    def __init__(
        self,
        num_groups: int,
        in_features: int,
        out_features: int,
        *,
        layout: Literal["stacked", "concatenated"] = "stacked",
    ) -> None:
        super().__init__()
        self.num_groups, self.in_features, self.out_features = num_groups, in_features, out_features
        if layout == "stacked":
            shape = (num_groups, out_features, in_features)
        elif layout == "concatenated":
            shape = (num_groups * out_features, in_features)
        else:
            raise ValueError(f"unknown GroupedLinear layout {layout!r}")
        self.weight = nn.Parameter(torch.empty(shape))

    def forward(self, rows: torch.Tensor, rows_per_group: torch.Tensor) -> torch.Tensor:
        """``rows`` [R, in] sorted by group, ``rows_per_group`` [groups held] their counts; a group may have none."""
        weights = [to_local(self.weight).view(-1, self.out_features, self.in_features)]
        if self.lora_scaling is not None and self.lora_enabled:
            weights += [to_local(self.lora_A.weight), to_local(self.lora_B.weight)]
        if len(weights) == 3 and self.lora_merged_forward:
            weights = [merge_lora(*weights, self.lora_scaling)]
        num_calls = -(-weights[0].shape[0] // MAX_GROUPS_PER_CALL)
        if num_calls == 1:
            return _grouped_linear(rows, rows_per_group, *weights, scaling=self.lora_scaling)
        counts = rows_per_group.chunk(num_calls)
        rows_per_call = torch.stack([call_counts.sum() for call_counts in counts]).tolist()
        per_call = zip(
            rows.split(rows_per_call), counts, *(weight.chunk(num_calls) for weight in weights), strict=True
        )
        return torch.cat([_grouped_linear(*call, scaling=self.lora_scaling) for call in per_call])


def merge_lora(weight: torch.Tensor, lora_A: torch.Tensor, lora_B: torch.Tensor, scaling: float) -> torch.Tensor:
    """``weight + scaling * lora_B @ lora_A`` of every group, [N, out, in], in float32 or wider, rounded once to
    ``weight.dtype``: the merged forward and the weight sync both take it, so the rollout gets the forward's weight."""
    wide = torch.promote_types(weight.dtype, torch.float32)
    # autocast would run the forward's merge in its low precision, and the sync's in float32
    with torch.autocast(weight.device.type, enabled=False):
        return torch.baddbmm(weight.to(wide), lora_B.to(wide), lora_A.to(wide), alpha=scaling).to(weight.dtype)


def _grouped_linear(rows, rows_per_group, weight, lora_A=None, lora_B=None, *, scaling) -> torch.Tensor:
    offsets = rows_per_group.cumsum(0).to(torch.int32)
    out = _grouped_matmul(rows, weight, offsets)
    if lora_A is None:
        return out
    return out + scaling * _grouped_matmul(_grouped_matmul(rows, lora_A, offsets), lora_B, offsets)


def _grouped_matmul(rows: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return torch._grouped_mm(rows, weight.transpose(1, 2), offs=offsets)
