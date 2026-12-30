"""After a training step, the weight sync gives sglang-diffusion's MAGI-2 the trainer's velocity, bit for bit."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, suite="stage-b-5-gpu-h200", labels=["fsdp"])

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires four CUDA devices")
def test_magi2_weight_sync(tmp_path):
    pytest.importorskip("sglang.multimodal_gen.runtime.models.dits.magi2_base")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=4",
            str(Path(__file__).with_name("_weight_sync_worker.py")),
            str(tmp_path),
        ],
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
