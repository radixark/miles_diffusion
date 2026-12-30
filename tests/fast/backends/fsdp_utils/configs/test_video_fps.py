"""The fps a family's engine renders at when the request names none, the default of --video-fps (args.video_fps).

Covered: each video family declares its engine's default fps, and a family without video declares none (1); H3's
engine pins 24, so a different --video-fps is an error, not a silent mismatch (2); every generated video carries
args.video_fps before its rewards read it, and a video whose fps is unknown fails there, an image needs none (3). The
override itself, fractional rates included, is resolved when the args parse (test_loss_type_recipes_parse.py).
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.backends.fsdp_utils.configs.ltx import LTXAVTrainPipelineConfig, LTXTrainPipelineConfig
from miles.backends.fsdp_utils.configs.magi2 import Magi2TrainPipelineConfig
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.configs.wan2_2 import Wan2_2TrainPipelineConfig
from miles.rollout.sglang_diffusion_rollout import label_generated_video_fps
from miles.utils.types import Sample


@pytest.mark.parametrize(
    "config, fps",
    [
        (LTXTrainPipelineConfig, 24),
        (LTXAVTrainPipelineConfig, 24),
        (Wan2_2TrainPipelineConfig, 16),
        (H3TrainPipelineConfig, 24),
        (Magi2TrainPipelineConfig, 25),
        (TrainPipelineConfig, None),
    ],
)
def test_each_family_declares_the_fps_its_engine_renders_at(config, fps):
    """(1) A reward on another fps than the engine's would cut clips on the wrong time axis."""
    assert config.default_video_fps == fps


def test_h3_rejects_any_fps_but_24():
    """(2) H3's engine pins 24 and the request drops fps, so 25 would be ignored by the engine but read by rewards."""
    with pytest.raises(ValueError, match="renders H3 only at 24 fps"):
        H3TrainPipelineConfig.validate_args(Namespace(video_fps=25.0))


def test_each_generated_video_carries_its_fps_and_an_unknown_one_fails():
    """(3) A reward or saved clip that guessed a clock would cut or play the video at the wrong speed."""
    video, image, undecoded = (
        Sample(generated_output=torch.zeros(3, 12, 8, 8)),
        Sample(generated_output=torch.zeros(3, 1, 8, 8)),
        Sample(),
    )
    label_generated_video_fps([video, image, undecoded], 12.5, TrainPipelineConfig)
    assert (video.video_fps, image.video_fps, undecoded.video_fps) == (12.5, None, None)

    label_generated_video_fps([Sample(generated_output=torch.zeros(3, 1, 8, 8))], None, TrainPipelineConfig)
    with pytest.raises(ValueError, match="12-frame video, but its fps is unknown.*--video-fps is unset"):
        label_generated_video_fps([Sample(generated_output=torch.zeros(3, 12, 8, 8))], None, TrainPipelineConfig)
