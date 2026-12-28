"""MAGI-2 train->rollout weight transform: a trainer tensor -> what sglang-diffusion's MAGI-2 holds on one expert-parallel
rank, in its names, layout and dtype."""

import torch
import torch.distributed as dist

from miles.backends.fsdp_utils.adaptations.weight_bridge import register_param_transform
from miles.backends.fsdp_utils.expert_parallel import StackedExperts

from .loading import tensor_dtype


def _expert_parallel_rank(model: torch.nn.Module) -> tuple[int, int]:
    group = next(module for module in model.modules() if isinstance(module, StackedExperts)).ep_group
    return (0, 1) if group is None else (dist.get_rank(group), dist.get_world_size(group))


def _rollout_name(name: str) -> str:
    return (
        name.replace("block.layers.", "blocks.", 1)
        .replace(".moe_mlp.router.weight", ".moe_mlp.router.gate")
        .replace(".moe_mlp.experts.W_gate_up", ".moe_mlp.experts.w13_weight")
        .replace(".moe_mlp.experts.W_down", ".moe_mlp.experts.w2")
    )


def _to_rollout(name: str, full: torch.Tensor, model: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    """The rollout's tensor for one trainer tensor; experts arrive as this rank's share already.

    The router's rows are split like the experts: each engine rank holds the rows of its own heads.
    """
    # A buffer the rollout's weight update does not write, and training leaves unchanged.
    if name.endswith(".router.expert_bias"):
        return []
    if name.endswith(".moe_mlp.router.weight"):
        rank, size = _expert_parallel_rank(model)
        full = full.chunk(size)[rank]
    elif name.endswith(".moe_mlp.experts.W_gate_up"):
        # [every gate row | every up row] -> the rollout's alternating gate and up rows
        full = torch.stack(full.chunk(2, dim=1), dim=2).flatten(1, 2)
    return [(_rollout_name(name), full.to(tensor_dtype(name, torch.bfloat16)))]


register_param_transform("magi2", lambda name, param: True, _to_rollout)
