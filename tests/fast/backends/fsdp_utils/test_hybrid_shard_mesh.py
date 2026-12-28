"""Hybrid-shard argument and mesh validation."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="stage-a-cpu", labels=["fsdp"])

import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from miles.backends.fsdp_utils.arguments import validate_expert_parallel_args, validate_hybrid_shard_args

_WORKER = Path(__file__).with_name("_hybrid_shard_mesh_worker.py")


def hybrid_shard_args(world_size, dp_replicate_size, sp_size):
    return Namespace(
        actor_num_gpus_per_node=world_size,
        actor_num_nodes=1,
        sequence_parallel_size=sp_size,
        ulysses_degree=0,
        dp_replicate_size=dp_replicate_size,
    )


@pytest.mark.parametrize(
    "world_size, dp_replicate_size, sp_size",
    [
        (8, 3, 1),  # world not divisible by the replica count
        (8, 4, 4),  # each factor divides the world but their product does not
        (8, 0, 1),
        (8, -1, 1),
    ],
)
def test_validate_hybrid_shard_args_rejects(world_size, dp_replicate_size, sp_size):
    with pytest.raises(ValueError):
        validate_hybrid_shard_args(hybrid_shard_args(world_size, dp_replicate_size, sp_size))


@pytest.mark.parametrize(
    "world_size, dp_replicate_size, sp_size",
    [
        (8, 1, 1),  # default: one copy over the whole world (flat FSDP)
        (8, 1, 2),  # sp eats into the shard axis, not the replicate one
        (16, 2, 2),
        (16, 4, 4),  # every rank holds a full copy
    ],
)
def test_validate_hybrid_shard_args_accepts(world_size, dp_replicate_size, sp_size):
    validate_hybrid_shard_args(hybrid_shard_args(world_size, dp_replicate_size, sp_size))


def expert_args(dp_replicate_size, ep_size, expert_fsdp_size):
    args = hybrid_shard_args(8, dp_replicate_size, sp_size=1)
    args.expert_parallel_size, args.expert_fsdp_size = ep_size, expert_fsdp_size
    args.train_only, args.debug_rollout_only = True, False
    return args


@pytest.mark.parametrize(
    "ep_size, expert_fsdp_size",
    [
        (0, 1),
        (3, 1),  # does not divide the world
        (4, 4),  # ep x expert_fsdp over the world
        (1, 2),  # experts sharded without being split
    ],
)
def test_validate_expert_parallel_args_rejects(ep_size, expert_fsdp_size):
    with pytest.raises(ValueError, match="--expert-"):
        validate_expert_parallel_args(expert_args(1, ep_size, expert_fsdp_size))


# The expert view takes no part of the hybrid-shard one: ep may exceed the ranks of a replica.
@pytest.mark.parametrize(
    "dp_replicate_size, ep_size, expert_fsdp_size", [(2, 8, 1), (4, 4, 2), (1, 2, 1), (1, 2, 4), (2, 2, 4)]
)
def test_validate_expert_parallel_args_accepts(dp_replicate_size, ep_size, expert_fsdp_size):
    validate_expert_parallel_args(expert_args(dp_replicate_size, ep_size, expert_fsdp_size))


def expert_parallel_args(ep_size, *, colocate, gpus_per_engine, train_only=False):
    args = hybrid_shard_args(8, dp_replicate_size=1, sp_size=1)
    args.expert_parallel_size, args.expert_fsdp_size = ep_size, 1
    args.colocate, args.rollout_num_gpus_per_engine = colocate, gpus_per_engine
    args.train_only, args.debug_rollout_only = train_only, False
    return args


# Each GPU's engine rank must hold the experts of its training rank.
@pytest.mark.parametrize("colocate, gpus_per_engine", [(False, 4), (True, 8), (True, 2)])
def test_expert_parallel_weight_sync_rejects(colocate, gpus_per_engine):
    args = expert_parallel_args(4, colocate=colocate, gpus_per_engine=gpus_per_engine)
    with pytest.raises(ValueError, match="--colocate"):
        validate_expert_parallel_args(args)


@pytest.mark.parametrize(
    "ep_size, colocate, gpus_per_engine, train_only",
    [(4, True, 4, False), (4, False, 8, True), (1, False, 8, False)],
)
def test_expert_parallel_weight_sync_accepts(ep_size, colocate, gpus_per_engine, train_only):
    args = expert_parallel_args(ep_size, colocate=colocate, gpus_per_engine=gpus_per_engine, train_only=train_only)
    validate_expert_parallel_args(args)


# A family whose engine splits the experts over all its GPUs needs them split alike, also at --expert-parallel-size 1.
@pytest.mark.parametrize("ep_size, gpus_per_engine, accepted", [(1, 8, False), (1, 1, True), (4, 4, True)])
def test_an_engine_that_splits_experts_wants_the_same_split(ep_size, gpus_per_engine, accepted):
    args = expert_parallel_args(ep_size, colocate=True, gpus_per_engine=gpus_per_engine)
    family = Namespace(engine_splits_experts=True)
    if accepted:
        validate_expert_parallel_args(args, family)
    else:
        with pytest.raises(ValueError, match="--expert-parallel-size 1 must equal --rollout-num-gpus-per-engine 8"):
            validate_expert_parallel_args(args, family)


def test_mesh_axes():
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=4",
            str(_WORKER),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout
