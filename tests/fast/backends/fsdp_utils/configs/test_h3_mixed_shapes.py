"""H3 takes a mixed-resolution rollout by aspect ratio and short edge, not by height and width, and a mixed-length
one by target.duration_seconds.

    a drawn canvas an aspect ratio renders ──► target.aspect_ratio / short_edge on that group's request
    off the six MiniMax verifies           ──► accepted, one warning per canvas
    any other size                         ──► rejected: at startup for a bucket, before the request for a custom strategy
    the request's height / width           ──► stay dropped (apply_rollout_sampling_params), the shared target untouched

    a drawn frame count of 4 to 15 s       ──► target.duration_seconds on that group's request, n / 24
    the decoded video                      ──► n snapped up to sgl-d's 17n+5 grid (rendered_num_frames)

test_h3_rollout_shape pins the canvas arithmetic to sgl-d's resolver and covers the run's own canvas.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import logging
from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.configs.h3 import (
    H3_CANVAS_MULTIPLE,
    H3_ROLLOUT_CANVASES,
    H3TrainPipelineConfig,
    _warn_unverified_canvas,
)
from miles.rollout.sglang_diffusion_rollout import apply_shape_strategy
from miles.utils.types import Sample


def _h3_sampling_params():
    """The request body H3 builds once per run, before any group draws: the run's own canvas, 16:9, 5 s."""
    args = Namespace(
        diffusion_task="t2va",
        diffusion_height=768,
        diffusion_width=1344,
        diffusion_output_num_frames=120,
        diffusion_audio_flow_shift=3.0,
        diffusion_flow_shift=12.0,
        diffusion_h3_reference_resize_mode="diffusers",
    )
    sampling_params = {"height": 768, "width": 1344, "num_inference_steps": 4}
    extra = {}
    H3TrainPipelineConfig.apply_rollout_sampling_params(args, sampling_params, extra)
    sampling_params["extra_sampling_params"] = extra
    return sampling_params


def test_h3_declares_mixed_resolution_on_its_canvas_grid():
    assert H3TrainPipelineConfig.supports_mixed_resolution
    assert H3TrainPipelineConfig.resolution_granularity == H3_CANVAS_MULTIPLE == 32
    assert all(height % 32 == 0 and width % 32 == 0 for height, width in H3_ROLLOUT_CANVASES)


@pytest.mark.parametrize("canvas", sorted(H3_ROLLOUT_CANVASES))
def test_its_verified_canvases_are_accepted_without_a_warning(caplog, canvas):
    _warn_unverified_canvas.cache_clear()
    with caplog.at_level(logging.WARNING):
        H3TrainPipelineConfig.check_rollout_resolution(*canvas, source="test")
    assert "MiniMax verifies" not in caplog.text


def test_an_off_table_canvas_is_accepted_and_warns_once(caplog):
    _warn_unverified_canvas.cache_clear()
    with caplog.at_level(logging.WARNING):
        for _ in range(3):  # a custom strategy checks every group's draw
            H3TrainPipelineConfig.check_rollout_resolution(512, 512, source="test")
    assert caplog.text.count("512x512 is not an H3 canvas MiniMax verifies") == 1


@pytest.mark.parametrize(
    ("canvas", "reason"),
    [
        ((768, 1360), "multiple of 32"),
        ((720, 1280), "multiple of 32"),
        ((1344, 768 + 32), "no H3 aspect ratio renders it"),
    ],
)
def test_a_size_no_preset_renders_is_rejected(canvas, reason):
    height, width = canvas
    with pytest.raises(ValueError, match=f"test gives {height}x{width}; .*{reason}"):
        H3TrainPipelineConfig.check_rollout_resolution(height, width, source="test")


@pytest.mark.parametrize(
    ("canvas", "target"),
    [
        ((1344, 768), {"short_edge": 768, "aspect_ratio": "9:16"}),
        ((384, 672), {"short_edge": 384, "aspect_ratio": "16:9"}),
    ],
)
def test_a_canvas_reaches_the_request_as_its_aspect_ratio_and_short_edge(canvas, target):
    shared = _h3_sampling_params()
    group_params = shared.copy()  # what each prompt group gets: a shallow copy

    H3TrainPipelineConfig.apply_rollout_resolution(group_params, *canvas)

    assert group_params["extra_sampling_params"]["target"] == {**target, "duration_seconds": 5.0}
    assert "height" not in group_params and "width" not in group_params
    # every other group's request still reads the run's canvas
    assert shared["extra_sampling_params"]["target"] == {
        "short_edge": 768,
        "aspect_ratio": "16:9",
        "duration_seconds": 5.0,
    }


def test_a_group_draw_writes_the_target_and_labels_its_samples():
    group = [Sample(index=i, prompt="p") for i in range(3)]
    shared = _h3_sampling_params()
    group_params = shared.copy()

    drawn = apply_shape_strategy(
        Namespace(),
        group,
        group_params,
        shape_strategy_fn=lambda args, sample, seed: (768, 768),
        train_pipeline_config_cls=H3TrainPipelineConfig,
        seed=0,
    )

    assert drawn == (768, 768, None)
    assert group_params["extra_sampling_params"]["target"]["aspect_ratio"] == "1:1"
    assert shared["extra_sampling_params"]["target"]["aspect_ratio"] == "16:9"
    assert [(sample.height, sample.width) for sample in group] == [(768, 768)] * 3


def test_a_strategy_off_the_h3_canvases_is_rejected_before_the_request():
    group = [Sample(index=0, prompt="p")]
    group_params = _h3_sampling_params()
    with pytest.raises(ValueError, match="no H3 aspect ratio renders it"):
        apply_shape_strategy(
            Namespace(),
            group,
            group_params,
            shape_strategy_fn=lambda args, sample, seed: (1344, 800),
            train_pipeline_config_cls=H3TrainPipelineConfig,
            seed=0,
        )
    assert group[0].height is None
    assert group_params["extra_sampling_params"]["target"]["aspect_ratio"] == "16:9"


# ---------------------------------------------------------------------------
# Mixed length
# ---------------------------------------------------------------------------


def test_h3_declares_mixed_length():
    assert H3TrainPipelineConfig.supports_mixed_num_frames


@pytest.mark.parametrize("num_frames", [96, 120, 192, 360])
def test_a_length_of_4_to_15_s_is_accepted(num_frames):
    H3TrainPipelineConfig.check_rollout_num_frames(num_frames, source="test")


@pytest.mark.parametrize("num_frames", [95, 361])
def test_a_length_outside_4_to_15_s_is_rejected(num_frames):
    with pytest.raises(ValueError, match=f"test {num_frames} is .* s at 24 fps; an H3 rollout renders 4 to 15 s"):
        H3TrainPipelineConfig.check_rollout_num_frames(num_frames, source="test")


def test_a_drawn_length_and_canvas_both_reach_the_request():
    shared = _h3_sampling_params()
    group_params = shared.copy()

    H3TrainPipelineConfig.apply_rollout_resolution(group_params, 1344, 768)
    H3TrainPipelineConfig.apply_rollout_num_frames(group_params, 192)

    assert group_params["extra_sampling_params"]["target"] == {
        "short_edge": 768,
        "aspect_ratio": "9:16",
        "duration_seconds": 8.0,
    }
    assert "num_frames" not in group_params
    # every other group's request still reads the run's 5 s
    assert shared["extra_sampling_params"]["target"]["duration_seconds"] == 5.0


def test_the_rendered_length_matches_the_engines_frame_grid():
    time_request = pytest.importorskip(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request"
    )
    for num_frames in range(96, 361):
        # sgl-d renders round(duration_seconds * 24) frames, snapped up to its grid
        engine = time_request.minimax_h3_align_frame_count(round(num_frames / 24 * 24))
        assert H3TrainPipelineConfig.rendered_num_frames(num_frames) == engine
