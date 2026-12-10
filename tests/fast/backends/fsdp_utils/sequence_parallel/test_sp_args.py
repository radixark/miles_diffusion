from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=["fsdp"])

from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.arguments import validate_sp_args


def _args(ring_algorithm, fsdp_attention_backend, ulysses_degree=2):
    return Namespace(
        actor_num_gpus_per_node=4,
        actor_num_nodes=1,
        sequence_parallel_size=4,
        ulysses_degree=ulysses_degree,
        ring_algorithm=ring_algorithm,
        fsdp_attention_backend=fsdp_attention_backend,
    )


def test_only_a_rotating_ring_stage_needs_a_ring_kernel():
    validate_sp_args(_args("rotate", "_native_cudnn"))
    validate_sp_args(_args("gather", "_flash_4"))
    validate_sp_args(_args("rotate", "_flash_4", ulysses_degree=4))  # no ring stage
    with pytest.raises(ValueError, match="--ring-algorithm gather"):
        validate_sp_args(_args("rotate", "_flash_4"))
