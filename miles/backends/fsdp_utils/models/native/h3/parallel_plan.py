"""MiniMax H3 FSDP wrapping and sequence-parallel declarations."""

from __future__ import annotations

import torch

from miles.backends.fsdp_utils.models.parallel_plan import FSDPParallelPlan
from miles.backends.fsdp_utils.sequence_parallel.plan import SequenceParallelPlan

FSDP_PARALLEL_PLAN = FSDPParallelPlan(
    no_split_modules=("TransformerBlock", "TokenRefinerBlock", "AdaLayerNormOut"),
    # The checkpoint's float32 modules; the patterns cover the audio projections too.
    param_dtype_patterns={
        "*proj_in.*": "fp32",
        "*time_embedder.*": "fp32",
        "*proj_out.*": "fp32",
    },
)


def sequence_parallel_plan(model: torch.nn.Module) -> SequenceParallelPlan:
    raise NotImplementedError("H3 does not support sequence parallelism yet")
