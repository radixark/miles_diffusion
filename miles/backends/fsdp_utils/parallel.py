import logging
from argparse import Namespace
from weakref import WeakKeyDictionary

import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from miles.utils.distributed_utils import get_gloo_group, group_timeout

from ..training_utils.parallel import ParallelState

logger = logging.getLogger(__name__)

_ISOLATED_ALL_TO_ALL_GROUPS: WeakKeyDictionary[dist.ProcessGroup, dist.ProcessGroup] = WeakKeyDictionary()


def isolate_from_default_group(group: dist.ProcessGroup) -> dist.ProcessGroup:
    """Return a dedicated process group when ``group`` aliases ``dist.group.WORLD``.

    ``DeviceMesh._unflatten`` reuses the default world group whenever an axis spans every rank. Running
    ``all_to_all_single`` on that shared communicator after a 1-to-all collective on the default group can deadlock in
    NCCL's lazy P2P setup across nodes when ``NCCL_CUMEM_ENABLE=0``. Caching one replacement group per default group
    keeps all-to-all traffic off ``dist.group.WORLD`` without allocating redundant communicators across layers or
    between full-world EP and SP.
    """
    if group is not dist.group.WORLD or dist.get_world_size(group) <= 1:
        return group
    isolated = _ISOLATED_ALL_TO_ALL_GROUPS.get(group)
    if isolated is None:
        isolated = dist.new_group(
            ranks=list(range(dist.get_world_size(group))),
            timeout=group_timeout(group),
            group_desc="isolated_all_to_all",
        )
        _ISOLATED_ALL_TO_ALL_GROUPS[group] = isolated
    return isolated


def build_fsdp_meshes(
    device_type: str,
    world_size: int,
    dp_replicate: int,
    sp_size: int,
    ep_size: int,
    expert_fsdp_size: int,
) -> dict[str, DeviceMesh]:
    """Build the FSDP hybrid-shard, DP/SP and expert views; the expert view does not depend on the hybrid-shard one."""
    world_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("world",))

    shard_view = world_mesh._unflatten(0, (dp_replicate, world_size // dp_replicate), ("dp_replicate", "fsdp"))
    # A degree-1 replicate axis would all-reduce over a single rank every bucket.
    fsdp_mesh = shard_view if dp_replicate > 1 else shard_view["fsdp"]
    meshes = {"world": world_mesh, "fsdp": fsdp_mesh, "dp": world_mesh}

    if sp_size > 1:
        dp_sp_view = world_mesh._unflatten(0, (world_size // sp_size, sp_size), ("dp", "sp"))
        meshes["dp"] = dp_sp_view["dp"]
        meshes["sp"] = dp_sp_view["sp"]
    if ep_size > 1:
        expert_replicate = world_size // (expert_fsdp_size * ep_size)
        shape = (expert_replicate, expert_fsdp_size, ep_size)
        expert_view = world_mesh._unflatten(0, shape, ("expert_replicate", "expert_fsdp", "ep"))
        shard_view = expert_view["expert_fsdp", "ep"]
        # With a flat view of both axes, DTensor reduces an expert gradient norm in one step instead of two.
        shard_view._flatten()
        meshes["experts"] = expert_view if expert_replicate > 1 else shard_view
    return meshes


def build_sp_groups(
    sp_mesh: DeviceMesh | None,
    ring_degree: int,
    ulysses_degree: int,
) -> tuple[dist.ProcessGroup | None, dist.ProcessGroup | None]:
    if sp_mesh is None:
        return None, None

    sp_group = sp_mesh.get_group()
    if ring_degree == 1:
        return isolate_from_default_group(sp_group), None
    if ulysses_degree == 1:
        return None, isolate_from_default_group(sp_group)
    usp_mesh = sp_mesh._unflatten(0, (ring_degree, ulysses_degree), ("ring", "ulysses"))
    return usp_mesh["ulysses"].get_group(), usp_mesh["ring"].get_group()


def create_fsdp_parallel_state(args: Namespace) -> ParallelState:
    """ParallelState for FSDP with optional hybrid sharding, SP and EP."""
    world_size = dist.get_world_size()
    sp_size = args.sequence_parallel_size
    ulysses_degree = args.ulysses_degree or sp_size
    ring_degree = sp_size // ulysses_degree
    meshes = build_fsdp_meshes(
        "cuda", world_size, args.dp_replicate_size, sp_size, args.expert_parallel_size, args.expert_fsdp_size
    )
    ulysses_group, ring_group = build_sp_groups(meshes.get("sp"), ring_degree, ulysses_degree)
    dp_mesh = meshes["dp"]
    sp_mesh = meshes.get("sp")

    logger.info(
        f"[Rank {meshes['world'].get_local_rank()}] mesh dp={dp_mesh.size()} "
        f"(replicate={args.dp_replicate_size}) "
        f"sp={sp_size} (ulysses={ulysses_degree} ring={ring_degree}) ep={args.expert_parallel_size} "
        f"(expert_fsdp={args.expert_fsdp_size}), "
        f"dp_rank={dp_mesh.get_local_rank()}"
    )

    return ParallelState(
        dp_rank=dp_mesh.get_local_rank(),
        dp_src_rank=0,
        dp_size=dp_mesh.size(),
        dp_group=dp_mesh.get_group(),
        sp_rank=sp_mesh.get_local_rank() if sp_mesh is not None else 0,
        sp_size=sp_mesh.size() if sp_mesh is not None else 1,
        sp_group=sp_mesh.get_group() if sp_mesh is not None else None,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        ulysses_group=ulysses_group,
        ring_group=ring_group,
        ring_algorithm=args.ring_algorithm,
        dp_sp_rank=meshes["world"].get_local_rank(),
        dp_sp_size=meshes["world"].size(),
        dp_sp_group_gloo=get_gloo_group(),
        tp_size=1,
        tp_rank=0,
        tp_group=None,
        meshes=meshes,
    )
