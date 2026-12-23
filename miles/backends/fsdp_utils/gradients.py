"""The gradient operations between backward and the optimizer step."""

from collections import defaultdict
from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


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
