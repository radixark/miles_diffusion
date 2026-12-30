"""A building block of native model families: linears without bias on rows grouped by group, each group its own weight.

    rows [R, in], sorted by group  --  group g's rows through weight[g] [out, in]  -->  [R, out]

A layer's experts (N experts) and modality-specific projections (N modalities) are both this.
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
        weight = to_local(self.weight).view(-1, self.out_features, self.in_features)
        num_calls = -(-weight.shape[0] // MAX_GROUPS_PER_CALL)
        if num_calls == 1:
            return _grouped_linear(rows, rows_per_group, weight)
        counts = rows_per_group.chunk(num_calls)
        rows_per_call = torch.stack([call_counts.sum() for call_counts in counts]).tolist()
        per_call = zip(rows.split(rows_per_call), counts, weight.chunk(num_calls), strict=True)
        return torch.cat([_grouped_linear(*call) for call in per_call])


def _grouped_linear(rows: torch.Tensor, rows_per_group: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _grouped_matmul(rows, weight, rows_per_group.cumsum(0).to(torch.int32))


def _grouped_matmul(rows: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return torch._grouped_mm(rows, weight.transpose(1, 2), offs=offsets)
