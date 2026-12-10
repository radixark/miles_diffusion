"""MiniMax H3 FSDP wrapping and sequence-parallel plan."""

from __future__ import annotations

import torch
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput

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
    """The packed sequence is sharded where it enters the block stack and gathered at the two output heads.

    The three modalities are scattered into the packed buffer with sequence-wide indices, so the split cannot be on
    the model's inputs: it is on the first block's rows, and on everything addressed per packed row next to them
    (the rotary angles, each block's AdaLN row index, the output norm's timestep index). The heads gather the rows
    back because the forward then selects the video and audio rows with sequence-wide indices again. The text
    refiner runs before the buffer exists, on every rank alike.
    """
    per_row = ContextParallelInput(split_dim=0, expected_dims=1, split_output=False)
    boundaries = {
        "rope": {
            0: ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
            1: ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
        },
        **{
            f"transformer_blocks.{index}": {"adaln_indices": per_row} for index in range(len(model.transformer_blocks))
        },
        "norm_out": {"timestep_indices": per_row},
        "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
        "audio_proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    boundaries["transformer_blocks.0"]["hidden_states"] = ContextParallelInput(
        split_dim=1, expected_dims=3, split_output=False
    )
    return SequenceParallelPlan(boundaries=boundaries, num_attention_heads=model.transformer_blocks[0].attn.heads)


def install_sequence_parallel_attention(model: torch.nn.Module, parallel_state) -> None:
    if parallel_state.ring_group is not None and parallel_state.ring_algorithm != "gather":
        raise ValueError("H3 attends a ring stage over gathered keys and values: pass --ring-algorithm gather")
    for block in model.transformer_blocks:
        block.attn.sequence_parallel_groups = (parallel_state.ulysses_group, parallel_state.ring_group)
