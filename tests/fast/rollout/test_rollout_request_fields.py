"""Where a rollout request value goes: a field the engine's base SamplingParams defines is sent by name,
a field only the model's own SamplingParams defines goes in extra_sampling_params."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.backends.sglang_diffusion_utils import sglang_diffusion_engine
from miles.rollout.sglang_diffusion_rollout import build_rollout_sampling_params


def test_an_engine_that_drops_unnamed_request_keys_is_not_launched(monkeypatch):
    """It would run the rollout on its own default for a field this trainer sends by name."""
    from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import RolloutRequest

    sglang_diffusion_engine._require_engine_rejects_unnamed_request_keys()
    monkeypatch.setattr(RolloutRequest, "model_config", {})
    with pytest.raises(RuntimeError, match="drops the /rollout/generate fields it does not name"):
        # The check stands before the launch reads anything of the actor, so no actor is built here.
        sglang_diffusion_engine.SGLangDiffusionEngine._init_normal(None, {})


def _args(**overrides):
    values = dict(
        diffusion_negative_prompt=None,
        diffusion_generator_device=None,
        diffusion_quality="exact",
        diffusion_eval_num_steps=None,
        diffusion_num_steps=4,
        diffusion_width=832,
        diffusion_height=480,
        diffusion_guidance_scale=1.0,
        diffusion_guidance_scale_2=None,
        diffusion_true_cfg_scale=None,
        diffusion_output_num_frames=None,
        diffusion_fps=None,
        primary_stream="visual",
        diffusion_sde_type={"visual": "sde"},
        diffusion_noise_level={"visual": 0.7},
        diffusion_log_prob_no_const={"visual": False},
        diffusion_debug_mode=False,
        rollout_video_dtype="uint8",
        forward_extra_streams=[],
        rollout_extra_stream_sde_args={},
        train_pipeline_config_path=None,
        rm_type="pickscore",
        custom_rm_path=None,
        use_output_store=False,
    )
    values.update(overrides)
    return Namespace(**values)


def test_base_sampling_fields_are_sent_by_name():
    """In extra_sampling_params they would repeat a field the request names."""
    sampling_params = build_rollout_sampling_params(_args(diffusion_guidance_scale_2=3.5))
    assert (sampling_params["quality"], sampling_params["guidance_scale_2"]) == ("exact", 3.5)
    assert "extra_sampling_params" not in sampling_params
