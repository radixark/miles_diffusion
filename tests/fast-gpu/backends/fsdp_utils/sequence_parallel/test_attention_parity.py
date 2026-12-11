from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=360,
    suite="stage-c-5-gpu-h200",
    labels=["fsdp"],
)

import os
import subprocess
import sys
from pathlib import Path

import pytest


_WORKER = Path(__file__).with_name("_attention_parity_worker.py")


def _run_worker(ulysses_degree, *, deterministic=False, ring_backend=None, extra=()):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc_per_node=4",
        str(_WORKER),
        "--ulysses-degree",
        str(ulysses_degree),
    ]
    if ring_backend is not None:
        command += ["--ring-backend", ring_backend]
    command += extra
    if deterministic:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        command.append("--deterministic")
    subprocess.run(
        command,
        check=True,
        env=env,
    )


@pytest.mark.parametrize(
    ("ulysses_degree", "ring_backend"),
    [(4, None), (2, None), (1, None), (2, "_native_cudnn"), (1, "_native_cudnn")],
    ids=["sp4-u4r1", "sp4-u2r2", "sp4-u1r4", "sp4-u2r2-cudnn", "sp4-u1r4-cudnn"],
)
def test_usp_forward_backward_matches_full_sequence_sdpa(ulysses_degree, ring_backend):
    _run_worker(ulysses_degree, ring_backend=ring_backend)


@pytest.mark.parametrize(
    ("ulysses_degree", "extra"),
    [
        (4, ["--sequence-length", "131"]),
        # only a ring stage has keys and values to gather
        (2, ["--sequence-length", "131", "--ring-algorithm", "gather"]),
        (1, ["--sequence-length", "131", "--ring-algorithm", "gather"]),
        (2, ["--ring-algorithm", "gather"]),
        (1, ["--ring-algorithm", "gather"]),
    ],
    ids=[
        "length-131-sp4-u4r1",
        "length-131-sp4-u2r2",
        "length-131-sp4-u1r4",
        "gathered-key-value-sp4-u2r2",
        "gathered-key-value-sp4-u1r4",
    ],
)
def test_usp_matches_full_sequence_sdpa_on_uneven_shards_and_gathered_keys(ulysses_degree, extra):
    """131 rows over four ranks are shards of 33, 33, 33 and 32; only a ring stage that gathers attends them."""
    _run_worker(ulysses_degree, extra=extra)


def test_a_rotating_ring_stage_refuses_members_of_unequal_length():
    """The run's ring algorithm holds for every call: a length that does not divide is an error, not a switch."""
    _run_worker(2, extra=["--sequence-length", "131"])


@pytest.mark.parametrize(
    "ulysses_degree",
    [4, 2, 1],
    ids=["sp4-u4r1", "sp4-u2r2", "sp4-u1r4"],
)
@pytest.mark.parametrize(
    "extra", [[], ["--sequence-length", "131", "--ring-algorithm", "gather"]], ids=["length-128", "length-131"]
)
def test_usp_forward_backward_is_bitwise_repeatable_in_deterministic_mode(ulysses_degree, extra):
    _run_worker(ulysses_degree, deterministic=True, extra=extra)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
