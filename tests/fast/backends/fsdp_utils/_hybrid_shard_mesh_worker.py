"""Gloo worker for test_hybrid_shard_mesh; run under torch.distributed.run."""

import os
import sys
from datetime import timedelta

import torch.distributed as dist

from miles.backends.fsdp_utils.parallel import build_fsdp_meshes, build_sp_groups, isolate_from_default_group
from miles.utils.distributed_utils import group_timeout, init_gloo_group

# (dp_replicate, dp_shard, ring, ulysses) over 4 ranks
CONFIGS = [
    (1, 4, 1, 1),  # flat FSDP, no SP
    (2, 2, 1, 1),  # hybrid sharding, no SP
    (2, 1, 1, 2),  # hybrid sharding x Ulysses
    (2, 1, 2, 1),  # hybrid sharding x Ring
    (1, 1, 2, 2),  # full USP, no replicate
    (1, 1, 1, 4),  # full-world Ulysses (sp == world_size)
    (1, 1, 4, 1),  # full-world Ring (sp == world_size)
]


def mesh_group_ranks(mesh):
    return dist.get_process_group_ranks(mesh.get_group())


def check(rank, world_size, dp_replicate, dp_shard, ring_degree, ulysses_degree):
    sp_size = ring_degree * ulysses_degree
    meshes = build_fsdp_meshes("cpu", world_size, dp_replicate, sp_size, ep_size=1, expert_fsdp_size=1)
    sp_mesh = meshes.get("sp")
    ulysses_group, ring_group = build_sp_groups(sp_mesh, ring_degree, ulysses_degree)
    dp_mesh = meshes["dp"]
    dp_rank, sp_rank = divmod(rank, sp_size)

    assert dp_mesh.get_local_rank() == dp_rank
    assert dp_mesh.size() == dp_replicate * dp_shard

    if sp_size == 1:
        assert sp_mesh is None
    else:
        sp_start = dp_rank * sp_size
        assert mesh_group_ranks(sp_mesh) == list(range(sp_start, sp_start + sp_size))
        assert sp_mesh.get_local_rank() == sp_rank
    if ulysses_degree > 1:
        ulysses_start = sp_start + sp_rank // ulysses_degree * ulysses_degree
        assert dist.get_process_group_ranks(ulysses_group) == list(
            range(ulysses_start, ulysses_start + ulysses_degree)
        )
        assert dist.get_rank(ulysses_group) == sp_rank % ulysses_degree
        if ring_degree == 1:
            if sp_size == world_size:
                assert sp_mesh.get_group() is dist.group.WORLD
                assert ulysses_group is not dist.group.WORLD
            else:
                assert ulysses_group is sp_mesh.get_group()
    else:
        assert ulysses_group is None
    if ring_degree > 1:
        ring_start = sp_start + sp_rank % ulysses_degree
        assert dist.get_process_group_ranks(ring_group) == list(range(ring_start, sp_start + sp_size, ulysses_degree))
        assert dist.get_rank(ring_group) == sp_rank // ulysses_degree
        if ulysses_degree == 1:
            if sp_size == world_size:
                assert sp_mesh.get_group() is dist.group.WORLD
                assert ring_group is not dist.group.WORLD
            else:
                assert ring_group is sp_mesh.get_group()
    else:
        assert ring_group is None

    # fully_shard reads dim 0 as replicate, dim 1 as shard; a degree-1 replicate is dropped.
    fsdp = meshes["fsdp"]
    if dp_replicate > 1:
        assert fsdp.ndim == 2, fsdp
        assert fsdp.mesh_dim_names == ("dp_replicate", "fsdp")
        assert fsdp["dp_replicate"].size() == dp_replicate
        assert fsdp["fsdp"].size() == dp_shard * sp_size
        # dp_replicate outermost makes a shard group a contiguous rank run, i.e. one node.
        shard_ranks = mesh_group_ranks(fsdp["fsdp"])
        assert shard_ranks == list(range(shard_ranks[0], shard_ranks[0] + len(shard_ranks)))
    else:
        assert fsdp.ndim == 1, fsdp
        assert fsdp.size() == dp_shard * sp_size


def check_expert_view(rank, world_size):
    """(expert_replicate, expert_fsdp, ep) with ep innermost, whatever the hybrid-shard view is."""
    ep_ranks, across_ep = [rank // 2 * 2, rank // 2 * 2 + 1], [rank % 2, rank % 2 + 2]
    # One copy of the experts, sharded over the ranks that split them.
    for dp_replicate in (1, 2):
        experts = build_fsdp_meshes("cpu", world_size, dp_replicate, sp_size=1, ep_size=2, expert_fsdp_size=2)
        assert experts["experts"].mesh_dim_names == ("expert_fsdp", "ep")
        assert mesh_group_ranks(experts["experts"]["ep"]) == ep_ranks
        assert mesh_group_ranks(experts["experts"]["expert_fsdp"]) == across_ep

    # Two whole copies, also under a dense view without replicas.
    experts = build_fsdp_meshes("cpu", world_size, dp_replicate=1, sp_size=1, ep_size=2, expert_fsdp_size=1)["experts"]
    assert experts.mesh_dim_names == ("expert_replicate", "expert_fsdp", "ep")
    assert mesh_group_ranks(experts["ep"]) == ep_ranks
    assert mesh_group_ranks(experts["expert_fsdp"]) == [rank]
    assert mesh_group_ranks(experts["expert_replicate"]) == across_ep

    # An EP group wider than a replica of the dense view.
    experts = build_fsdp_meshes("cpu", world_size, dp_replicate=2, sp_size=1, ep_size=4, expert_fsdp_size=1)["experts"]
    assert mesh_group_ranks(experts["ep"]) == list(range(world_size))

    # Isolating the default world group caches one dedicated PG and inherits the world timeout.
    isolated_a = isolate_from_default_group(dist.group.WORLD)
    isolated_b = isolate_from_default_group(dist.group.WORLD)
    assert isolated_a is not dist.group.WORLD
    assert isolated_a is isolated_b
    assert dist.get_process_group_ranks(isolated_a) == list(range(world_size))
    assert group_timeout(isolated_a) == timedelta(minutes=42)

    gloo_pg = init_gloo_group()
    assert gloo_pg is not dist.group.WORLD
    assert group_timeout(gloo_pg) == timedelta(minutes=42)


def main():
    dist.init_process_group("gloo", timeout=timedelta(minutes=42))
    rank, world_size = dist.get_rank(), dist.get_world_size()
    for config in CONFIGS:
        assert config[0] * config[1] * config[2] * config[3] == world_size, config
        check(rank, world_size, *config)
    check_expert_view(rank, world_size)
    dist.destroy_process_group()
    if rank == 0:
        print("OK", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    sys.exit(main())
