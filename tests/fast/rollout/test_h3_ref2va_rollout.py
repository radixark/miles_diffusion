"""MiniMax H3 Ref2VA rollouts: each request carries its sample's reference media, and the reference rows come back.

    dataset row {"prompt", "conditions": [...]} ──► Sample.conditions
        │ H3TrainPipelineConfig.rollout_sample_params(args, sample)
    generate_microgroup: extra_sampling_params = {**the static fields, "conditions": this sample's}   (a new dict)
        │ engine (--sglang-model-variant ref2va)
    denoising_env.pos_cond_kwargs: h3_reference_visual / _audio rows and their two timesteps
        │ _parse_cond_kwargs ──► CondKwargs ──► prepare_cond_kwargs ──► the forward's reference rows

    rollout_sample_params      ref2va sends the row's reference conditions; a row without any, with a keyframe, or a
                               t2va row with some, is an error
    generate_microgroup        two requests built from one static dict keep their own conditions, in training and eval
    _parse_cond_kwargs         the four reference fields reach CondKwargs
    validate_args              task and engine partition must agree; ref2va rolls out under Flow-GRPO
    apply_rollout_sampling_params
                               the request's reference_resize_mode is the run's --diffusion-h3-reference-resize-mode
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.utils.diffusion_rollout_response import _parse_cond_kwargs
from miles.utils.types import Sample

IMAGE = {"type": "image", "uri": "/data/a.png", "role": "reference"}
VOICE = {"type": "audio", "uri": "/data/b.wav", "role": "reference"}


def _task(task):
    return Namespace(diffusion_task=task)


def test_a_ref2va_request_carries_its_rows_conditions_in_order():
    sample = Sample(prompt="<Picture 1> speaks as <Audio 1>", conditions=[IMAGE, VOICE])
    assert H3TrainPipelineConfig.rollout_sample_params(_task("ref2va"), sample) == {"conditions": [IMAGE, VOICE]}
    assert H3TrainPipelineConfig.rollout_sample_params(_task("t2va"), Sample(prompt="a boat")) == {}


def test_rows_that_do_not_fit_the_task_are_rejected():
    """The engine would answer 400 to a ref2va request without references, and md retries a failed request for a
    minute before it stops; a t2va run would drop a row's references without a word."""
    with pytest.raises(ValueError, match="rolls out on reference conditions"):
        H3TrainPipelineConfig.rollout_sample_params(_task("ref2va"), Sample(prompt="a boat"))
    keyframe = {"type": "image", "uri": "/data/a.png", "role": "keyframe", "frame_index": 0}
    with pytest.raises(ValueError, match="rolls out on reference conditions"):
        H3TrainPipelineConfig.rollout_sample_params(_task("ref2va"), Sample(prompt="p", conditions=[IMAGE, keyframe]))
    with pytest.raises(ValueError, match="takes no reference media"):
        H3TrainPipelineConfig.rollout_sample_params(_task("t2va"), Sample(prompt="a boat", conditions=[IMAGE]))


def test_the_request_takes_its_reference_resize_mode_from_the_flag():
    args = Namespace(
        diffusion_task="ref2va",
        diffusion_height=384,
        diffusion_width=672,
        diffusion_output_num_frames=120,
        diffusion_audio_flow_shift=3.0,
        diffusion_flow_shift=None,
        diffusion_h3_reference_resize_mode="match",
    )
    extra_sampling_params = {}
    H3TrainPipelineConfig.apply_rollout_sampling_params(args, {}, extra_sampling_params)
    assert extra_sampling_params["reference_resize_mode"] == "match"


@pytest.mark.asyncio
@pytest.mark.parametrize("evaluation", [False, True], ids=["training", "eval"])
async def test_requests_built_from_one_static_dict_keep_their_own_conditions(monkeypatch, evaluation):
    """The static request fields are one dict shared by every request, copied shallowly."""
    from miles.rollout import sglang_diffusion_rollout as rollout_module

    sent = []

    async def post(url, payload, raw):
        sent.append(payload)
        return b""

    parser = SimpleNamespace(apply_raw=SimpleNamespace(remote=lambda pending, raw: pending))
    state = SimpleNamespace(
        step_strategy_fn=None,
        train_pipeline_config_cls=H3TrainPipelineConfig,
        next_parser_idx=lambda: 0,
        parser_inflight=[0],
        response_parsers=[parser],
    )
    monkeypatch.setattr(rollout_module, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout_module, "post", post)
    monkeypatch.setattr(rollout_module.ray, "get", lambda value: value)
    args = SimpleNamespace(
        sglang_router_ip="router",
        sglang_router_port=0,
        rollout_fetch_in_parser=False,
        rollout_extra_stream_sde_args={},
        diffusion_task="ref2va",
    )
    static = {"seed": 0, "num_inference_steps": 4, "extra_sampling_params": {"task": "ref2va", "conditions": []}}

    for conditions in ([IMAGE], [IMAGE, VOICE]):
        await rollout_module.generate_microgroup(
            args, [Sample(index=0, prompt="p", conditions=conditions)], static.copy(), evaluation=evaluation
        )

    assert [payload["extra_sampling_params"]["conditions"] for payload in sent] == [[IMAGE], [IMAGE, VOICE]]
    assert all(payload["extra_sampling_params"]["task"] == "ref2va" for payload in sent)
    assert static["extra_sampling_params"] == {"task": "ref2va", "conditions": []}


def test_reference_rows_of_the_response_reach_the_cond_kwargs():
    visual, audio = torch.full((2, 96), 11.0), torch.zeros(0, 32)
    cond = _parse_cond_kwargs(
        {
            "h3_reference_visual": visual,
            "h3_reference_audio": audio,
            "h3_reference_visual_timestep": 0.999,
            "h3_reference_audio_timestep": 1.0,
        },
        deserialize_func=lambda value: value,
    )
    assert cond.h3_reference_visual is visual and cond.h3_reference_audio is audio
    assert (cond.h3_reference_visual_timestep, cond.h3_reference_audio_timestep) == (0.999, 1.0)
    # A t2va response pins no rows.
    t2va = _parse_cond_kwargs({"h3_token_tags": torch.zeros(3)}, deserialize_func=lambda value: value)
    assert t2va.h3_reference_visual is None and t2va.h3_reference_visual_timestep is None


def _rollout_args(**overrides):
    values = dict(
        diffusion_task="ref2va",
        video_fps=24,
        loss_type="policy_loss",
        sglang_model_variant="ref2va",
        sglang_model_subfolder=None,
        custom_generate_function_path=None,
        debug_rollout_only=False,
        micro_batch_size=1,
        ulysses_degree=0,
        diffusion_height=768,
        diffusion_width=1344,
        diffusion_output_num_frames=96,
    )
    values |= overrides
    component = "transformer_ref" if values["diffusion_task"] == "ref2va" else "transformer"
    return Namespace(hf_checkpoint_components={"transformer": component}, **values)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="ref2va Flow-GRPO on the ref2va partition"),
        pytest.param({"sglang_model_variant": "Ref2VA"}, id="the variant in another case, as the engine reads it"),
        pytest.param({"loss_type": "dmd2", "debug_rollout_only": True}, id="a ref2va render"),
        pytest.param(
            {
                "loss_type": "dmd2",
                "fsdp_flow_shift": {"visual": 5.0, "audio": 1.25},
                "diffusion_flow_shift": 12.0,
                "diffusion_audio_flow_shift": 3.0,
            },
            id="ref2va DMD2, which feeds the audio time",
        ),
        pytest.param({"diffusion_task": "t2va", "sglang_model_variant": None}, id="t2va on the default partition"),
        pytest.param(
            {"loss_type": "sft_loss", "fsdp_flow_shift": {"visual": 8.0, "audio": 3.0}, "sglang_model_variant": None},
            id="SFT starts no engine and reads no engine flag",
        ),
    ],
)
def test_task_and_partition_that_agree_pass(overrides):
    H3TrainPipelineConfig.validate_args(_rollout_args(**overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"sglang_model_variant": None}, "--sglang-model-variant ref2va", id="ref2va on FL2VA engines"),
        pytest.param(
            {"sglang_model_subfolder": "FL2VA"}, "no --sglang-model-subfolder", id="a partition picked by subfolder"
        ),
        pytest.param({"diffusion_task": "t2va"}, "--sglang-model-variant fl2va", id="t2va on ref2va engines"),
        pytest.param(
            {"diffusion_task": "t2va", "sglang_model_variant": "hybrid"},
            "--sglang-model-variant fl2va",
            id="t2va on hybrid engines, which hold the ref2va weights",
        ),
        pytest.param(
            {"custom_generate_function_path": "my.generate"},
            "drop --custom-generate-function-path",
            id="a generate function that never sends the conditions",
        ),
        pytest.param({"loss_type": "nft"}, "train under --loss-type policy_loss", id="ref2va NFT"),
    ],
)
def test_task_and_partition_that_disagree_are_rejected(overrides, message):
    """Each would start: the engine loads whatever partition it is told and takes any weights pushed to its DiT."""
    with pytest.raises(ValueError, match=message):
        H3TrainPipelineConfig.validate_args(_rollout_args(**overrides))
