"""An H3 rollout request names the run's canvas by aspect ratio and its length by duration; others fail at startup."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.configs.h3 import (
    H3_FPS,
    H3_MAX_DURATION_SECONDS,
    H3_MIN_DURATION_SECONDS,
    H3_ROLLOUT_CANVASES,
    H3TrainPipelineConfig,
)

SGLD_H3_PACKAGE = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3"


def _h3_sampling_params(height=768, width=1344, num_frames=120):
    args = Namespace(
        diffusion_task="t2va",
        diffusion_height=height,
        diffusion_width=width,
        diffusion_output_num_frames=num_frames,
        diffusion_audio_flow_shift=3.0,
        diffusion_flow_shift=12.0,
    )
    sampling_params = {"height": height, "width": width, "num_frames": num_frames, "num_inference_steps": 4}
    extra = {}
    H3TrainPipelineConfig.apply_rollout_sampling_params(args, sampling_params, extra)
    sampling_params["extra_sampling_params"] = extra
    return sampling_params


def _validate_args(**overrides):
    args = dict(
        loss_type="policy_loss",
        diffusion_task="t2va",
        hf_checkpoint_components={"transformer": "transformer"},
        sglang_model_variant=None,
        sglang_model_subfolder=None,
        custom_generate_function_path=None,
        debug_rollout_only=False,
        micro_batch_size=1,
        diffusion_height=768,
        diffusion_width=1344,
        diffusion_output_num_frames=96,
    )
    H3TrainPipelineConfig.validate_args(Namespace(**(args | overrides)))


def test_canvases_match_the_engine_resolver():
    resolved_plan = pytest.importorskip(f"{SGLD_H3_PACKAGE}.resolved_plan")
    for (height, width), aspect_ratio in H3_ROLLOUT_CANVASES.items():
        ratio_w, ratio_h = map(int, aspect_ratio.split(":"))
        shape = resolved_plan.minimax_h3_resolve_spatial_shape(width=ratio_w, height=ratio_h, base_short_edge=768)
        assert (shape["height"], shape["width"]) == (height, width), aspect_ratio


def test_fps_and_durations_match_the_engine():
    constants = pytest.importorskip(f"{SGLD_H3_PACKAGE}.constants")
    assert H3_FPS == constants.MINIMAX_H3_SUPPORTED_FPS
    assert H3_MIN_DURATION_SECONDS == constants.MINIMAX_H3_MIN_DURATION_SECONDS
    assert H3_MAX_DURATION_SECONDS == constants.MINIMAX_H3_MAX_DURATION_SECONDS


@pytest.mark.parametrize(("canvas", "aspect_ratio"), sorted(H3_ROLLOUT_CANVASES.items()))
def test_the_runs_canvas_reaches_every_request_as_its_aspect_ratio(canvas, aspect_ratio):
    sampling_params = _h3_sampling_params(*canvas)

    assert sampling_params["extra_sampling_params"]["target"] == {
        "short_edge": 768,
        "aspect_ratio": aspect_ratio,
        "duration_seconds": 5.0,
    }
    assert not {"height", "width", "num_frames"} & sampling_params.keys()


@pytest.mark.parametrize("canvas", sorted(H3_ROLLOUT_CANVASES))
def test_a_rollout_run_on_an_h3_canvas_passes(canvas):
    height, width = canvas
    _validate_args(diffusion_height=height, diffusion_width=width)


# 96 and 360 frames are 4 and 15 s.
@pytest.mark.parametrize("num_frames", [96, 120, 240, 360])
def test_a_rollout_run_of_4_to_15_s_passes(num_frames):
    _validate_args(diffusion_output_num_frames=num_frames)


# 512x512 is the --diffusion-height / --diffusion-width default
@pytest.mark.parametrize("canvas", [(512, 512), (768, 1360), (1344, 768 + 32), (720, 1280)])
@pytest.mark.parametrize("loss_type", ["policy_loss", "dmd2"])
def test_a_rollout_run_off_the_h3_canvases_is_rejected_at_startup(loss_type, canvas):
    height, width = canvas
    with pytest.raises(ValueError, match=f"--diffusion-height / --diffusion-width gives {height}x{width}"):
        _validate_args(loss_type=loss_type, diffusion_height=height, diffusion_width=width)


# 1 is the --diffusion-output-num-frames default; 95 and 361 frames fall just outside 4 and 15 s.
@pytest.mark.parametrize("num_frames", [1, 95, 361])
@pytest.mark.parametrize("loss_type", ["policy_loss", "dmd2"])
def test_a_rollout_run_outside_4_to_15_s_is_rejected_at_startup(loss_type, num_frames):
    with pytest.raises(ValueError, match=f"--diffusion-output-num-frames {num_frames} is .* s at 24 fps"):
        _validate_args(loss_type=loss_type, diffusion_output_num_frames=num_frames)


def test_an_sft_run_leaves_its_canvas_and_length_to_the_encoder():
    # both outside what a rollout takes
    _validate_args(
        loss_type="sft_loss",
        fsdp_flow_shift={"visual": 8.0, "audio": 3.0},
        diffusion_height=768,
        diffusion_width=1280,
        diffusion_output_num_frames=22,
    )
