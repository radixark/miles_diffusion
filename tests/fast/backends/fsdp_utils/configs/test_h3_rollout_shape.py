"""An H3 rollout request names the run's canvas by aspect ratio and short edge, its length by duration.

    768x1344 (a verified canvas)                         -> 16:9 at short edge 768
    384x672  (multiple of 32, 16:9 at its short edge)    -> 16:9 at short edge 384, with a warning
    720x1280 (not a multiple of 32), 1344x800 (no ratio) -> fails at startup
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import logging
from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.configs.h3 import (
    H3_CANVAS_MULTIPLE,
    H3_FPS,
    H3_MAX_DURATION_SECONDS,
    H3_MAX_PIXELS,
    H3_MIN_DURATION_SECONDS,
    H3_ROLLOUT_CANVASES,
    H3TrainPipelineConfig,
    _rollout_target,
)

SGLD_H3_PACKAGE = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3"

# (height, width, aspect ratio, short edge): canvases off the table that a preset renders at their own short edge
COMPUTED_CANVASES = [
    (384, 896, "21:9", 384),
    (384, 672, "16:9", 384),
    (384, 512, "4:3", 384),
    (512, 512, "1:1", 512),
    (512, 384, "3:4", 384),
    (672, 384, "9:16", 384),
]


def _h3_sampling_params(height=768, width=1344, num_frames=120):
    args = Namespace(
        diffusion_task="t2va",
        diffusion_height=height,
        diffusion_width=width,
        diffusion_output_num_frames=num_frames,
        diffusion_audio_flow_shift=3.0,
        diffusion_flow_shift=12.0,
        diffusion_h3_reference_resize_mode="diffusers",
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
        video_fps=24,
        hf_checkpoint_components={"transformer": "transformer"},
        sglang_model_variant=None,
        sglang_model_subfolder=None,
        custom_generate_function_path=None,
        debug_rollout_only=False,
        micro_batch_size=1,
        ulysses_degree=0,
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
    for height, width, aspect_ratio, short_edge in COMPUTED_CANVASES:
        ratio_w, ratio_h = map(int, aspect_ratio.split(":"))
        shape = resolved_plan.minimax_h3_resolve_spatial_shape(
            width=ratio_w, height=ratio_h, base_short_edge=short_edge
        )
        assert (shape["height"], shape["width"]) == (height, width), (aspect_ratio, short_edge)
    assert H3_CANVAS_MULTIPLE == resolved_plan.MINIMAX_H3_CANVAS_MULTIPLE
    assert H3_MAX_PIXELS == resolved_plan.MINIMAX_H3_MAX_PIXELS

    def renders(aspect_ratio, short_edge):
        ratio_w, ratio_h = map(int, aspect_ratio.split(":"))
        return resolved_plan.minimax_h3_resolve_spatial_shape(
            width=ratio_w, height=ratio_h, base_short_edge=short_edge
        )

    # every multiple-of-32 canvas up to 1600: taken exactly when it is verified or a preset renders it at its own short
    # edge below the area cap, and its target renders it back
    for height in range(32, 1601, H3_CANVAS_MULTIPLE):
        for width in range(32, 1601, H3_CANVAS_MULTIPLE):
            short_edge_render = any(
                (shape["height"], shape["width"]) == (height, width) and shape["size_mode"] == "short_edge"
                for shape in (renders(ratio, min(height, width)) for ratio in H3_ROLLOUT_CANVASES.values())
            )
            target = _rollout_target(height, width)
            taken = (height, width) in H3_ROLLOUT_CANVASES or short_edge_render
            assert (target is not None) == taken, (height, width)
            if target is not None:
                shape = renders(*target)
                assert (shape["height"], shape["width"]) == (height, width), (height, width, target)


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


@pytest.mark.parametrize(("height", "width", "aspect_ratio", "short_edge"), COMPUTED_CANVASES)
def test_an_off_table_canvas_reaches_every_request_as_the_preset_that_renders_it(
    height, width, aspect_ratio, short_edge
):
    target = _h3_sampling_params(height, width)["extra_sampling_params"]["target"]
    assert (target["aspect_ratio"], target["short_edge"]) == (aspect_ratio, short_edge)


@pytest.mark.parametrize(("canvas", "warns"), [((384, 672), True), ((768, 1344), False)])
def test_only_a_canvas_off_the_verified_table_warns(caplog, canvas, warns):
    height, width = canvas
    with caplog.at_level(logging.WARNING):
        _validate_args(diffusion_height=height, diffusion_width=width)
    assert ("not an H3 canvas MiniMax verifies" in caplog.text) == warns


@pytest.mark.parametrize("canvas", sorted(H3_ROLLOUT_CANVASES))
def test_a_rollout_run_on_an_h3_canvas_passes(canvas):
    height, width = canvas
    _validate_args(diffusion_height=height, diffusion_width=width)


# 96 and 360 frames are 4 and 15 s.
@pytest.mark.parametrize("num_frames", [96, 120, 240, 360])
def test_a_rollout_run_of_4_to_15_s_passes(num_frames):
    _validate_args(diffusion_output_num_frames=num_frames)


@pytest.mark.parametrize(
    ("canvas", "reason"),
    [
        ((768, 1360), "multiple of 32"),
        ((720, 1280), "multiple of 32"),
        ((1344, 768 + 32), "no H3 aspect ratio renders it"),
    ],
)
@pytest.mark.parametrize("loss_type", ["policy_loss", "dmd2"])
def test_a_canvas_no_preset_renders_is_rejected_at_startup(loss_type, canvas, reason):
    height, width = canvas
    with pytest.raises(ValueError, match=f"gives {height}x{width}; .*{reason}"):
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
