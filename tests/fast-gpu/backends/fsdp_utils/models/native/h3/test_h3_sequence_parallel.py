from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=300,
    suite="stage-c-5-gpu-h200",
    labels=["fsdp"],
)

import os
import subprocess
import sys
from pathlib import Path

import pytest

_WORKER = Path(__file__).with_name("_sp_parity_worker.py")


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
# 37 rows never split evenly; 64 always do.
@pytest.mark.parametrize("rows", [37, 64])
@pytest.mark.parametrize(
    ("sp_size", "ulysses_degree"),
    [(2, 2), (2, 1), (4, 4), (4, 2), (4, 1)],
    ids=["sp2-u2r1", "sp2-u1r2", "sp4-u4r1", "sp4-u2r2", "sp4-u1r4"],
)
def test_native_h3_under_sequence_parallelism_is_the_unsharded_model(sp_size, ulysses_degree, rows, dtype):
    """The gathered outputs and, averaged over the SP group as FSDP's reduce does, the parameter gradients are the
    unsharded model's within the worker's rounding bounds: for pure Ulysses, pure Ring (u=1) and the two together."""
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={sp_size}",
        str(_WORKER),
        "--ulysses-degree",
        str(ulysses_degree),
        "--rows",
        str(rows),
        "--dtype",
        dtype,
    ]
    subprocess.run(command, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
