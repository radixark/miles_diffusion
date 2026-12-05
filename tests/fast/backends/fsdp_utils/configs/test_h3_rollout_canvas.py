"""H3 names a rollout's canvas by aspect ratio, not by height and width.

    --diffusion-height / --diffusion-width ──► one of H3_ROLLOUT_CANVASES ──► target.aspect_ratio on every request
    the table                              ==  what sgl-d's minimax_h3_resolve_spatial_shape renders at short edge 768
    any other size                         ──► rejected at startup for a rollout run; SFT checks its own canvas
    the request's height / width           ──► dropped (apply_rollout_sampling_params)
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.configs.h3 import H3_ROLLOUT_CANVASES, H3TrainPipelineConfig


def _h3_sampling_params(height, width):
    """The request body H3 builds once per run."""
    args = Namespace(
        diffusion_task="t2va",
        diffusion_height=height,
        diffusion_width=width,
        diffusion_h3_duration_seconds=5.0,
        diffusion_audio_flow_shift=3.0,
        diffusion_flow_shift=12.0,
    )
    sampling_params = {"height": height, "width": width, "num_inference_steps": 4}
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
    )
    H3TrainPipelineConfig.validate_args(Namespace(**(args | overrides)))


def test_canvases_match_the_engine_resolver():
    resolved_plan = pytest.importorskip(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan"
    )
    for (height, width), aspect_ratio in H3_ROLLOUT_CANVASES.items():
        ratio_w, ratio_h = map(int, aspect_ratio.split(":"))
        shape = resolved_plan.minimax_h3_resolve_spatial_shape(width=ratio_w, height=ratio_h, base_short_edge=768)
        assert (shape["height"], shape["width"]) == (height, width), aspect_ratio


def test_every_canvas_is_on_the_latent_grid():
    # H3's latent grid: /16 VAE, then /2 patchify.
    assert all(height % 32 == 0 and width % 32 == 0 for height, width in H3_ROLLOUT_CANVASES)


@pytest.mark.parametrize(("canvas", "aspect_ratio"), sorted(H3_ROLLOUT_CANVASES.items()))
def test_the_runs_canvas_reaches_every_request_as_its_aspect_ratio(canvas, aspect_ratio):
    sampling_params = _h3_sampling_params(*canvas)

    assert sampling_params["extra_sampling_params"]["target"] == {
        "short_edge": 768,
        "aspect_ratio": aspect_ratio,
        "duration_seconds": 5.0,
    }
    assert "height" not in sampling_params and "width" not in sampling_params


@pytest.mark.parametrize("canvas", sorted(H3_ROLLOUT_CANVASES))
@pytest.mark.parametrize("loss_type", ["policy_loss", "dmd2"])
def test_a_rollout_run_on_an_h3_canvas_passes(loss_type, canvas):
    height, width = canvas
    _validate_args(
        loss_type=loss_type,
        diffusion_height=height,
        diffusion_width=width,
        fsdp_flow_shift={"visual": 5.0, "audio": 1.25},
        diffusion_flow_shift=12.0,
        diffusion_audio_flow_shift=3.0,
    )


# 512x512 is the --diffusion-height / --diffusion-width default, which a command that sets neither would keep.
@pytest.mark.parametrize("canvas", [(512, 512), (768, 1360), (1344, 768 + 32), (720, 1280)])
@pytest.mark.parametrize("loss_type", ["policy_loss", "dmd2"])
def test_a_rollout_run_off_the_h3_canvases_is_rejected_at_startup(loss_type, canvas):
    height, width = canvas
    with pytest.raises(ValueError, match=f"--diffusion-height / --diffusion-width gives {height}x{width}"):
        _validate_args(loss_type=loss_type, diffusion_height=height, diffusion_width=width)


def test_an_sft_run_leaves_its_canvas_to_the_encoder():
    # The encoder checks the canvas against the target media; this one is off the rollout table, on H3's grid.
    _validate_args(
        loss_type="sft_loss", fsdp_flow_shift={"visual": 8.0, "audio": 3.0}, diffusion_height=768, diffusion_width=1280
    )
