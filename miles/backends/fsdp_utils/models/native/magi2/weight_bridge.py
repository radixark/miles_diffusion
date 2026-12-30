"""MAGI-2 train->rollout weight transform: a trainer tensor -> what sglang-diffusion's MAGI-2 takes in a weight update,
in its names, layout and dtype. Experts and router rows are sent for every head; each engine rank keeps those of its own
heads."""

import torch

from miles.backends.fsdp_utils.adaptations.weight_bridge import register_param_transform

from .loading import tensor_dtype


def _rollout_name(name: str) -> str:
    return (
        name.replace("block.layers.", "blocks.", 1)
        .replace(".moe_mlp.router.weight", ".moe_mlp.router.gate")
        .replace(".moe_mlp.experts.W_gate_up.weight", ".moe_mlp.experts.w13_weight")
        .replace(".moe_mlp.experts.W_down.weight", ".moe_mlp.experts.w2")
    )


def _to_rollout(name: str, full: torch.Tensor, model: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    """The rollout's tensor for one trainer tensor."""
    # A buffer the rollout's weight update does not write, and training leaves unchanged.
    if name.endswith(".router.expert_bias"):
        return []
    if name.endswith(".moe_mlp.experts.W_gate_up.weight"):
        # [every gate row | every up row] -> the rollout's alternating gate and up rows
        full = torch.stack(full.chunk(2, dim=1), dim=2).flatten(1, 2)
    return [(_rollout_name(name), full.to(tensor_dtype(name, torch.bfloat16)))]


register_param_transform("magi2", lambda name, param: True, _to_rollout)
