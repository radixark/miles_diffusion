"""Routing rows to the ranks that hold their experts changes neither the outputs nor any gradient."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="stage-a-cpu", labels=["fsdp"])

import os
import subprocess
import sys
from pathlib import Path


def test_expert_parallel():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=4",
            str(Path(__file__).with_name("_expert_parallel_worker.py")),
        ],
        # Keep CPU/Gloo DeviceMesh on dist.group.WORLD so full-world isolation is exercised even on GPU hosts.
        env={**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout
