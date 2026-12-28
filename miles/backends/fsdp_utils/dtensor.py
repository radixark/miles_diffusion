"""DTensor materialization for FSDP2 weight export.

FSDP2 holds each parameter as a sharded ``DTensor``; the rollout engine needs the full tensor. Both
weight-sync paths gather it the same way -- move to CUDA first, then all-gather to ``Replicate``. Two
caveats: ``full_tensor()`` on a CPU DTensor picks the wrong collective backend (so move to CUDA first),
and ``redistribute`` on a 1-rank mesh trips an assert (so world_size==1 falls back to ``full_tensor()``).
"""

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard


def gather_full_param(param: torch.Tensor, *, async_op: bool = False) -> torch.Tensor:
    """Materialize a (possibly FSDP2-sharded) param to a full local tensor on CUDA.

    Non-DTensor inputs are returned moved to CUDA unchanged. With ``async_op=True`` the all-gather is
    issued async and the returned tensor carries a ``.wait()`` the caller must drain before use.
    """
    full = param.cuda()
    if not isinstance(full, DTensor):
        return full
    if dist.get_world_size() == 1:
        # redistribute on a 1-rank mesh trips `assert compute_mesh is not None`
        return full.full_tensor()
    return full.redistribute(
        placements=[Replicate()] * full.device_mesh.ndim,
        async_op=async_op,
    ).to_local()


def is_expert_parallel(param: torch.Tensor) -> bool:
    """Whether ``param`` is a stacked expert parameter split over expert-parallel ranks."""
    return isinstance(param, DTensor) and "ep" in (param.device_mesh.mesh_dim_names or ())


def gather_expert_parallel_share(param: DTensor, *, async_op: bool = False) -> torch.Tensor:
    """This rank's expert-parallel share of a stacked expert parameter, all-gathered on CUDA over its other mesh
    dimensions. The colocated rollout engine rank holds the same share."""
    share = param.cuda()
    placements = [Shard(0) if name == "ep" else Replicate() for name in share.device_mesh.mesh_dim_names]
    return share.redistribute(placements=placements, async_op=async_op).to_local()
