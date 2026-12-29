"""The gradient operations between backward and the optimizer step."""

from collections import defaultdict
from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from .expert_parallel import StackedExperts


def average_expert_grads(model: torch.nn.Module) -> None:
    """Make split experts' gradients the mean over all ranks, as FSDP makes every other gradient.

    FSDP divides by the ranks it shards over, which for an expert leaves out those of the EP group.
    """
    for module in model.modules():
        if isinstance(module, StackedExperts) and module.ep_group is not None:
            for parameter in module.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(dist.get_world_size(module.ep_group))


def clip_grad_norm(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> torch.Tensor:
    """``torch.nn.utils.clip_grad_norm_`` for parameters sharded on more than one device mesh, which it rejects.

    Returns the norm before clipping, equal on every rank.
    """
    parameters_by_mesh = defaultdict(list)
    for parameter in parameters:
        if parameter.grad is not None:
            mesh = parameter.grad.device_mesh if isinstance(parameter.grad, DTensor) else None
            parameters_by_mesh[mesh].append(parameter)

    norms = []
    for mesh, mesh_parameters in parameters_by_mesh.items():
        # A norm is reduced over its own mesh only: on a smaller one the ranks would clip by different norms.
        assert mesh is None or mesh.size() == dist.get_world_size(), f"{mesh} does not span every rank"
        norm = torch.nn.utils.get_total_norm([parameter.grad for parameter in mesh_parameters])
        norms.append(norm.full_tensor() if isinstance(norm, DTensor) else norm)
    total_norm = norms[0] if len(norms) == 1 else torch.linalg.vector_norm(torch.stack(norms))

    for mesh_parameters in parameters_by_mesh.values():
        torch.nn.utils.clip_grads_with_norm_(mesh_parameters, max_norm, total_norm)
    return total_norm
