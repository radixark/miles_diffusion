"""MAGI-2 FSDP wrapping and sequence-parallel plan."""

from __future__ import annotations

import torch
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput

from miles.backends.fsdp_utils.models.parallel_plan import FSDPParallelPlan
from miles.backends.fsdp_utils.sequence_parallel.plan import SequenceParallelPlan

from .modeling import Attention, Magi2Transformer

FSDP_PARALLEL_PLAN = FSDPParallelPlan(
    no_split_modules=("TransformerLayer",),
    # The checkpoint's float32 tensors.
    param_dtype_patterns={
        "*pre_adapter.*": "fp32",
        "*post_adapter.*": "fp32",
        "*norm.weight": "fp32",
        "*.linear_g.weight": "fp32",
        "*.sinks": "fp32",
        "*.mhc_attn.*": "fp32",
        "*.mhc_mlp.*": "fp32",
        "*.router.*": "fp32",
    },
)


def sequence_parallel_plan(model: Magi2Transformer) -> SequenceParallelPlan:
    """Every per-row argument is split where it enters the model, and the velocity is gathered where it leaves it."""
    rows = ContextParallelInput(split_dim=0, expected_dims=1, split_output=False)
    row_features = ContextParallelInput(split_dim=0, expected_dims=2, split_output=False)
    boundaries = {
        "": {
            "latents": row_features,
            "text_index": rows,
            "coords": row_features,
            "modality": rows,
            "time_features": row_features,
        },
        "post_adapter": ContextParallelOutput(gather_dim=0, expected_dims=2),
    }
    # The key and value heads split over the Ulysses ranks too, and there are fewer of them.
    return SequenceParallelPlan(boundaries=boundaries, num_attention_heads=model.num_query_groups)


def install_sequence_parallel_attention(model: torch.nn.Module, parallel_state) -> None:
    for module in model.modules():
        if isinstance(module, Attention):
            module.sequence_parallel_groups = (parallel_state.ulysses_group, parallel_state.ring_group)
