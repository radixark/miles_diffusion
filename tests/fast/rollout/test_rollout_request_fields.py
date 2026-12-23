"""Where a rollout request value goes: a field the engine's base SamplingParams defines is sent by name,
a field only the model's own SamplingParams defines goes in extra_sampling_params."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.backends.sglang_diffusion_utils import sglang_diffusion_engine
from miles.rollout.sglang_diffusion_rollout import build_rollout_generate_payload, build_rollout_sampling_params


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


def _h3_args(**overrides):
    return _args(
        train_pipeline_config_path="miles.backends.fsdp_utils.configs.h3.H3TrainPipelineConfig",
        diffusion_task="t2va",
        diffusion_h3_aspect_ratio="16:9",
        diffusion_h3_duration_seconds=5.0,
        diffusion_flow_shift=8.0,
        diffusion_audio_flow_shift=3.0,
        **overrides,
    )


def test_h3_sends_the_visual_flow_shift_by_name_and_its_own_fields_in_extra():
    sampling_params = build_rollout_sampling_params(_h3_args(diffusion_guidance_scale_2=3.5))
    assert sampling_params["flow_shift"] == 8.0
    # H3's sampling params take no guidance_scale_2: left in the request, the engine answers 400.
    assert "guidance_scale_2" not in sampling_params
    assert sampling_params["extra_sampling_params"].keys() == {"task", "conditions", "target", "audio_flow_shift"}


@pytest.mark.parametrize("make_args", [_args, _h3_args], ids=["generic", "h3"])
@pytest.mark.parametrize("evaluation", [False, True], ids=["train", "eval"])
def test_the_installed_engine_names_every_key_the_builder_and_the_family_hook_write(make_args, evaluation):
    """An engine older than a named field would not run the rollout on the value md sent."""
    from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import RolloutRequest

    # Every optional branch of the builder is on.
    args = make_args(
        diffusion_guidance_scale_2=3.5,
        diffusion_negative_prompt="blurry",
        diffusion_output_num_frames=81,
        diffusion_fps=16,
        forward_extra_streams=["audio"],
        rollout_extra_stream_sde_args={"audio": {"rollout_sde_type": "ode"}},
        use_output_store=True,
        rm_type="none",
    )
    payload = build_rollout_generate_payload(build_rollout_sampling_params(args, evaluation=evaluation), "a prompt")
    request_fields = RolloutRequest.model_fields.keys()
    assert payload.keys() <= request_fields
    assert not payload.get("extra_sampling_params", {}).keys() & request_fields
