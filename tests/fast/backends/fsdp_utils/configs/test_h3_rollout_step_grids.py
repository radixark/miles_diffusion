"""H3TrainPipelineConfig.rollout_step_grids rebuilds the rollout's step grids bit for bit:

    sigmas    == sgl-d minimax_h3_time_shift_sigmas(num_steps, shift), visual at --diffusion-flow-shift and audio at
                 --diffusion-audio-flow-shift, as float32
    timesteps == sigmas[:-1] * 1000 in float32 (sgl-d minimax_h3_rollout._replay_timesteps)

sgl-d's function is loaded from its own file: importing its package pulls in GPU kernels.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig

TIME_REQUEST = "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py"


def _sgl_d_time_shift_sigmas():
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("sglang is not installed")
    # CPU CI checks out the sglang repo into ./sglang on PYTHONPATH, shadowing python/sglang as a namespace package.
    candidates = [
        Path(root) / rel
        for root in spec.submodule_search_locations
        for rel in (TIME_REQUEST, Path("python/sglang") / TIME_REQUEST)
    ]
    candidates.extend(Path(entry) / "sglang" / TIME_REQUEST for entry in sys.path if entry)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    assert path is not None, f"installed sglang is missing {TIME_REQUEST}; searched {candidates}"
    module_spec = importlib.util.spec_from_file_location("sgl_d_minimax_h3_time_request", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.minimax_h3_time_shift_sigmas


@pytest.mark.parametrize(
    ("num_steps", "visual_shift", "audio_shift"), [(4, 12.0, 3.0), (8, 5.0, 1.25), (50, 6.0, 3.0)]
)
def test_the_grids_are_sgl_d_grids_bit_for_bit(num_steps, visual_shift, audio_shift):
    reference = _sgl_d_time_shift_sigmas()
    args = Namespace(
        diffusion_num_steps=num_steps, diffusion_flow_shift=visual_shift, diffusion_audio_flow_shift=audio_shift
    )

    grids = H3TrainPipelineConfig.rollout_step_grids(args)

    assert set(grids) == {"visual", "audio"}
    for stream_name, shift in (("visual", visual_shift), ("audio", audio_shift)):
        timesteps, sigmas = grids[stream_name]
        expected = torch.tensor(reference(num_steps=num_steps, shift_scale=shift), dtype=torch.float32)
        assert sigmas.dtype == torch.float32 and torch.equal(sigmas, expected)
        assert torch.equal(timesteps, torch.tensor(expected.tolist()[:-1], dtype=torch.float32) * 1000.0)
        assert len(timesteps) == num_steps and sigmas[-1] == 0.0
