"""MAGI-2's packed sequence as the model receives it, from a rollout response, and what the family refuses.

    latents [1, 48, T, H, W] and [1, A, 64], packed sequence  ──► the model's rows: video in (T, H, W) order with
                                                                   channels 48..63 zero, audio, static rows, padding
    the model's velocity                                      ──► back in the latents' layouts
    a rollout as sglang-miles' response builder sends it      ──► the same forward inputs, one sample at a time
    a given first frame, conditions, unsupported arguments    ──► refused
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import sys
from argparse import Namespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.magi2 import Magi2TrainPipelineConfig
from miles.backends.fsdp_utils.models.native.magi2.modeling import AUDIO, TEXT, VIDEO
from miles.utils.diffusion_rollout_response import apply_rollout_image_response
from miles.utils.types import CondKwargs, Sample

GRID = (2, 3, 4)  # (frames, height, width) of the video latent: 24 video rows
# 24 video rows, 2 audio rows, 2 text rows, 1 reference video row, 1 padding row
MODALITY = torch.tensor([VIDEO] * 24 + [AUDIO] * 2 + [TEXT] * 2 + [VIDEO] + [TEXT])
TIME_IDS = torch.tensor([VIDEO] * 24 + [AUDIO] * 2 + [TEXT] * 4)
NUM_VALID = 29
TIMESTEPS = {"visual": torch.tensor([700.0]), "audio": torch.tensor([300.0])}


def _time_embedding(time):
    angles = time / 10000 ** (torch.arange(32, dtype=torch.float64) / 32)
    return torch.cat([angles.cos(), angles.sin()]).float()


def _cond():
    """One sample's packed sequence, as the trainer receives it."""
    return dict(
        text=torch.randn(3, 16),
        coords=torch.randn(30, 10),
        modality=MODALITY,
        time_ids=TIME_IDS,
        static_rows=torch.randn(4, 64),
        valid=NUM_VALID,
    )


def _latents():
    return {"visual": torch.randn(1, 48, *GRID), "audio": torch.randn(1, 2, 64)}


def _doubling_model(received):
    def model(**inputs):
        received.update(inputs)
        return inputs["latents"] * 2

    return model


@pytest.mark.parametrize("sequence_parallel_size, num_rows", [(1, 30), (3, 30), (4, 32)])
def test_packed_sequence(sequence_parallel_size, num_rows):
    config = Magi2TrainPipelineConfig()
    config.configure(Namespace(sequence_parallel_size=sequence_parallel_size))
    latents, cond = _latents(), _cond()
    visual, audio = latents["visual"], latents["audio"]
    received = {}

    predictions = config.compute_noise_pred(
        model=_doubling_model(received), latents_input=latents, timesteps_input=TIMESTEPS, pos_cond=cond
    )

    assert torch.equal(received["latents"][:24, :48], visual[0].permute(1, 2, 3, 0).reshape(24, 48))
    assert not received["latents"][:24, 48:].any()
    assert torch.equal(received["latents"][24:26], audio[0])
    assert torch.equal(predictions["visual"], 2 * visual)
    assert torch.equal(predictions["audio"], 2 * audio)
    assert received["num_valid"] == NUM_VALID
    assert {len(received[name]) for name in ("latents", "text_index", "coords", "modality", "time_features")} == {
        num_rows
    }
    assert torch.equal(received["latents"][26:30], cond["static_rows"])
    assert received["modality"].tolist() == MODALITY.tolist() + [TEXT] * (num_rows - 30)
    is_text = received["modality"] == TEXT
    assert received["text_index"][is_text].tolist() == list(range(len(received["text"])))
    expected = [_time_embedding(700)] * 24 + [_time_embedding(300)] * 2 + [_time_embedding(0)] * 3
    expected += [torch.zeros(64)] * (num_rows - NUM_VALID)
    torch.testing.assert_close(received["time_features"], torch.stack(expected), rtol=0, atol=1e-4)


def _rollout_response(cond, latents):
    """One MAGI-2 rollout as sglang-miles' response builder sends it: video the primary stream, audio an extra one."""
    from sglang.multimodal_gen.configs.post_training.rl_rollout import AUDIO_STREAM, PRIMARY_STREAM
    from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import _build_response
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
    from sglang.multimodal_gen.runtime.post_training import rl_dataclasses as engine

    def stream(latent):
        return engine.RolloutStreamData(
            rollout_log_probs=torch.zeros(1, 2),
            dit_trajectory=engine.RolloutDitTrajectory(
                latents=torch.stack([latent[0], latent[0]])[None],
                timesteps=torch.linspace(1000.0, 0.0, 3),
                sigmas=torch.linspace(1.0, 0.0, 3),
            ),
        )

    # The engine holds its batch of one; the builder splits it into samples.
    batched = {name: value[None] if isinstance(value, torch.Tensor) else value for name, value in cond.items()}
    env = engine.RolloutDenoisingEnv(pos_cond_kwargs={"magi2_packed_sequence": batched})
    streams = {PRIMARY_STREAM: stream(latents["visual"]), AUDIO_STREAM: stream(latents["audio"])}
    result = OutputBatch(
        output=torch.rand(1, 3, 1, 8, 8),
        rollout_trajectory_data=engine.RolloutTrajectoryData(denoising_env=env, streams=streams),
    )
    (response,) = _build_response("request", "a prompt", 0, True, result)
    return response.model_dump()


def test_a_rollout_reaches_the_forward_as_its_inputs():
    config = Magi2TrainPipelineConfig()
    config.configure(Namespace(sequence_parallel_size=1))
    cond, latents = _cond(), _latents()
    sample = apply_rollout_image_response(Sample(), _rollout_response(cond, latents))

    prepared = config.prepare_cond_kwargs(sample.denoising_env.pos_cond_kwargs, "cpu")
    first_step = {
        "visual": sample.dit_trajectory.latents[0][None],
        "audio": sample.extra_streams["audio"].dit_trajectory.latents[0][None],
    }
    from_rollout, direct = {}, {}
    config.compute_noise_pred(
        model=_doubling_model(from_rollout),
        latents_input=first_step,
        timesteps_input=TIMESTEPS,
        pos_cond=config.collate_cond_for_sample_batch([prepared], "cpu"),
    )
    config.compute_noise_pred(
        model=_doubling_model(direct), latents_input=latents, timesteps_input=TIMESTEPS, pos_cond=cond
    )

    assert from_rollout.keys() == direct.keys()
    for name, value in direct.items():
        assert (
            torch.equal(from_rollout[name], value) if isinstance(value, torch.Tensor) else from_rollout[name] == value
        )
    with pytest.raises(ValueError, match="magi2_packed_sequence"):
        config.prepare_cond_kwargs(CondKwargs(), "cpu")


def test_a_given_first_frame_is_refused():
    cond = _cond()
    cond["time_ids"] = cond["time_ids"].clone()
    cond["time_ids"][0] = TEXT
    with pytest.raises(NotImplementedError, match="first frame"):
        Magi2TrainPipelineConfig().compute_noise_pred(
            model=None, latents_input=_latents(), timesteps_input=TIMESTEPS, pos_cond=cond
        )


def test_a_samples_references_become_the_requests_groups_in_order():
    references = [{"type": kind, "uri": f"/{kind}", "role": "reference"} for kind in ("image", "video")]
    request = Magi2TrainPipelineConfig.rollout_sample_params(
        Namespace(), Sample(prompt="ref_1", conditions=references)
    )
    assert request == {
        "reference_groups": [{"image_path": "/image"}, {"video_path": "/video", "audio_path": "/video"}]
    }
    assert Magi2TrainPipelineConfig.rollout_sample_params(Namespace(), Sample(prompt="a cat")) == {}
    first_frame = Sample(prompt="a cat", conditions=[{"type": "image", "uri": "/cat", "role": "first_frame"}])
    with pytest.raises(ValueError, match="reference conditions"):
        Magi2TrainPipelineConfig.rollout_sample_params(Namespace(), first_frame)


ACCEPTED = dict(
    video_fps=25,
    diffusion_output_num_frames=None,
    loss_type="policy_loss",
    micro_batch_size=1,
    use_lora=False,
    fsdp_flow_shift=None,
    diffusion_flow_shift=None,
    debug_rollout_only=False,
    diffusion_forward_dtype="bf16",
    fsdp_master_dtype="fp32",
    fsdp_attention_backend="_flash_3",
    sequence_parallel_size=4,
    ulysses_degree=0,
    ring_algorithm="rotate",
)


@pytest.mark.parametrize(
    "refused, message",
    [
        (dict(loss_type="nft"), "--loss-type"),
        (dict(micro_batch_size=2), "--micro-batch-size 1"),
        (dict(diffusion_forward_dtype="fp16"), "--diffusion-forward-dtype bf16"),
        (dict(loss_type="sft_loss", fsdp_flow_shift={"visual": 7.0}), "--fsdp-flow-shift"),
        (dict(fsdp_attention_backend=None), "_flash_3 or _flash_4"),
        (dict(ulysses_degree=2, ring_algorithm="rotate"), "--ring-algorithm gather"),
        (dict(video_fps=24), "25 or 12.5 fps"),
        (dict(diffusion_output_num_frames=125), r"4n\+2 frames at 25 fps"),
        (dict(video_fps=12.5, diffusion_output_num_frames=126), r"4n\+1 frames at 12.5 fps"),
    ],
)
def test_refused_arguments(refused, message):
    Magi2TrainPipelineConfig.validate_args(Namespace(**ACCEPTED))
    with pytest.raises(ValueError, match=message):
        Magi2TrainPipelineConfig.validate_args(Namespace(**ACCEPTED | refused))


@pytest.mark.parametrize(
    ("critic_shifts", "rollout_shift", "message"),
    [
        ({"visual": 5.0, "audio": 2.142857}, None, None),
        ({"visual": 5.0, "audio": 1.25}, 12.0, None),
        ({"visual": 5.0, "audio": 3.0}, None, "equal the rollout shifts"),
        ({"visual": 5.0, "audio": 2.142857}, 12.0, "equal the rollout shifts"),
    ],
)
def test_dmd2_flow_shifts_match_rollout_ratio(critic_shifts, rollout_shift, message):
    """Critic scoring shifts must keep the rollout schedule's visual-to-audio clock ratio."""
    args = Namespace(
        **ACCEPTED | dict(loss_type="dmd2", fsdp_flow_shift=critic_shifts, diffusion_flow_shift=rollout_shift)
    )
    if message is None:
        Magi2TrainPipelineConfig.validate_args(args)
    else:
        with pytest.raises(ValueError, match=message):
            Magi2TrainPipelineConfig.validate_args(args)


def test_debug_rollout_only_skips_trainer_checks():
    """A --debug-rollout-only render builds no trainer and must not require trainer-only flags."""
    Magi2TrainPipelineConfig.validate_args(
        Namespace(**ACCEPTED | dict(debug_rollout_only=True, fsdp_attention_backend=None, micro_batch_size=2))
    )


def test_non_expert_lora_targets_exclude_moe_experts():
    """NON_EXPERT_LORA_TARGETS adapts all 10 non-expert bf16 projections and skips routed MoE experts."""
    from accelerate import init_empty_weights
    from peft import LoraConfig

    from miles.backends.fsdp_utils.configs.magi2 import EXPERT_LORA_TARGETS, NON_EXPERT_LORA_TARGETS
    from miles.backends.fsdp_utils.models.native.magi2.modeling import Magi2Transformer
    from miles.backends.fsdp_utils.models.native_lora import get_native_lora_model

    assert set(Magi2TrainPipelineConfig.lora_target_modules) == set(NON_EXPERT_LORA_TARGETS) | set(EXPERT_LORA_TARGETS)
    assert set(NON_EXPERT_LORA_TARGETS).isdisjoint(EXPERT_LORA_TARGETS)
    with init_empty_weights(include_buffers=False):
        model = Magi2Transformer(
            num_layers=2,
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            num_streams=2,
            intermediate_size=64,
            modality_layers=(0,),
            moe_layers=(1,),
            moe_dim=32,
            num_moe_heads=2,
            experts_per_head=4,
            top_k=2,
            expert_intermediate_size=16,
            shared_expert_intermediate_size=16,
            modality_expert_intermediate_size=16,
            text_channels=16,
        )
    get_native_lora_model(
        model,
        LoraConfig(r=8, lora_alpha=16, target_modules=list(NON_EXPERT_LORA_TARGETS)),
        dtype=torch.float32,
        merged_forward=True,
    )
    lora_param_names = [name for name, _ in model.named_parameters() if ".lora_" in name]
    assert lora_param_names
    assert not any(".moe_mlp." in name for name in lora_param_names)
    adapted_targets = {name.rsplit(".", 3)[-3] for name in lora_param_names}
    assert adapted_targets == set(NON_EXPERT_LORA_TARGETS)


def test_magi2_trainer_rollout_task_and_batch_validation():
    """Trainer rollout on MAGI-2 accepts t2va (none) and ref2va (encoder_only) and rejects other tasks or batching."""
    from miles.utils.arguments import resolve_trainer_rollout_args

    def _args(**overrides) -> Namespace:
        base = dict(
            rollout_denoise_backend="trainer",
            rollout_trainer_micro_batch_size=1,
            train_only=False,
            debug_rollout_only=False,
            custom_generate_function_path=None,
            rollout_function_path="miles.rollout.sglang_diffusion_rollout.generate_rollout",
            rollout_patch_groups=[],
            sglang_enable_cfg_parallel=False,
            diffusion_task="t2va",
        )
        return Namespace(**(base | overrides))

    t2va = _args(diffusion_task="t2va")
    resolve_trainer_rollout_args(t2va, Magi2TrainPipelineConfig)
    assert t2va.rollout_vae_load_mode == "none"

    ref2va = _args(diffusion_task="ref2va")
    resolve_trainer_rollout_args(ref2va, Magi2TrainPipelineConfig)
    assert ref2va.rollout_vae_load_mode == "encoder_only"

    with pytest.raises(ValueError, match="supports_batched_forward=False"):
        resolve_trainer_rollout_args(_args(rollout_trainer_micro_batch_size=2), Magi2TrainPipelineConfig)
    for bad_task in (None, "i2v"):
        with pytest.raises(ValueError, match="t2va or ref2va"):
            resolve_trainer_rollout_args(_args(diffusion_task=bad_task), Magi2TrainPipelineConfig)


def test_rollout_sample_params_ref2va_types_and_task_guards():
    """rollout_sample_params maps video_audio/audio/image, rejects unknown types, and enforces task/condition match."""
    from miles.utils.types import Sample

    conditions = [
        {"type": "image", "uri": "/img.png", "role": "reference"},
        {"type": "audio", "uri": "/voice.wav", "role": "reference"},
        {"type": "video_audio", "uri": "/clip.mp4", "role": "reference"},
    ]
    params = Magi2TrainPipelineConfig.rollout_sample_params(
        Namespace(diffusion_task="ref2va"), Sample(prompt="ref_1 ref_2 ref_3", conditions=conditions)
    )
    assert params == {
        "reference_groups": [
            {"image_path": "/img.png"},
            {"audio_path": "/voice.wav"},
            {"video_path": "/clip.mp4", "audio_path": "/clip.mp4"},
        ]
    }
    with pytest.raises(ValueError, match="takes no reference media"):
        Magi2TrainPipelineConfig.rollout_sample_params(
            Namespace(diffusion_task="t2va"), Sample(prompt="ref_1", conditions=conditions[:1])
        )
    with pytest.raises(ValueError, match="requires reference conditions"):
        Magi2TrainPipelineConfig.rollout_sample_params(
            Namespace(diffusion_task="ref2va"), Sample(prompt="plain prompt")
        )
    with pytest.raises(ValueError, match="reference condition type"):
        Magi2TrainPipelineConfig.rollout_sample_params(
            Namespace(diffusion_task="ref2va"),
            Sample(prompt="ref_1", conditions=[{"type": "mesh", "uri": "/a.obj", "role": "reference"}]),
        )


def test_magi2_trainer_rollout_denoise_dual_stream_dmd2():
    """run_trainer_rollout_denoise steps MAGI-2's dual-stream packed sequence (including Ref2VA rows) with exact x0."""
    from miles.backends.fsdp_utils.trainer_rollout import TrainerRolloutTask, run_trainer_rollout_denoise
    from miles.utils.types import DenoisingEnv

    config = Magi2TrainPipelineConfig()
    config.configure(Namespace(sequence_parallel_size=1))
    latents, cond = _latents(), _cond()
    # Populate non-zero clean reference rows in static_rows to cover Ref2VA conditioning.
    ref_marker = torch.full((2, 64), 3.5)
    cond["static_rows"] = torch.cat([cond["static_rows"], ref_marker], dim=0)
    cond["modality"] = torch.cat([cond["modality"], torch.tensor([0, 1])])
    cond["time_ids"] = torch.cat([cond["time_ids"], torch.tensor([2, 2])])
    cond["coords"] = torch.cat([cond["coords"], torch.ones(2, 10)], dim=0)
    cond["valid"] = int(cond["valid"]) + 2

    t = torch.linspace(1.0, 0.0, 5, dtype=torch.float32)
    video_sigmas = 7.0 * t / (1.0 + 6.0 * t)
    audio_sigmas = 3.0 * t / (1.0 + 2.0 * t)
    task = TrainerRolloutTask(
        sample_index=0,
        seed=7,
        initial_latents={"visual": latents["visual"][0], "audio": latents["audio"][0]},
        uncut_sigmas={"visual": video_sigmas, "audio": audio_sigmas},
        uncut_timesteps={"visual": video_sigmas[:-1] * 1000.0, "audio": audio_sigmas[:-1] * 1000.0},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs(magi2_packed_sequence=cond)),
        stop_step_index=2,
        return_step_indices=[2, 3],
    )
    args = Namespace(
        primary_stream="visual",
        diffusion_guidance_scale=1.0,
        diffusion_guidance_scale_2=None,
        diffusion_true_cfg_scale=None,
        diffusion_sde_type={"visual": "ode", "audio": "ode"},
        diffusion_noise_level={"visual": 0.0, "audio": 0.0},
        diffusion_log_prob_no_const={"visual": True, "audio": True},
        diffusion_debug_mode=False,
        diffusion_generator_device="cpu",
        rollout_trainer_micro_batch_size=1,
    )

    seen_ref_rows = []

    class _HalfVelocity(torch.nn.Module):
        def forward(self, **inputs):
            seen_ref_rows.append(inputs["latents"][-2:].clone())
            return inputs["latents"] * 0.5

    (result,) = run_trainer_rollout_denoise(
        local_tasks=[task],
        fallback_task=None,
        args=args,
        models={"transformer": _HalfVelocity()},
        train_pipeline_config=config,
        sde_backends={},
        compute_noise_pred_fn=lambda model, batch_in: config.compute_noise_pred(
            model=model,
            latents_input=batch_in.latents,
            timesteps_input=batch_in.timesteps_for_model,
            pos_cond=batch_in.pos_cond,
        ),
        device=torch.device("cpu"),
        distributed=False,
    )
    assert len(seen_ref_rows) == 3
    for observed in seen_ref_rows:
        torch.testing.assert_close(observed, ref_marker, rtol=0, atol=0)
    assert set(result.streams) == {"visual", "audio"}
    for stream_name, uncut in (("visual", video_sigmas), ("audio", audio_sigmas)):
        traj = result.streams[stream_name].dit_trajectory
        assert traj.latents.shape[0] == 2
        assert traj.latent_step_indices.tolist() == [2, 3]
        assert torch.allclose(traj.sigmas, torch.cat([uncut[:3], uncut[-1:]]))
        x_stop, x_final = traj.latents[0], traj.latents[1]
        torch.testing.assert_close(x_final, x_stop - uncut[2] * (0.5 * x_stop), rtol=0, atol=0)


@pytest.mark.parametrize("fps, num_frames", [(25, 126), (25, 130), (12.5, 61), (12.5, 65)])
def test_both_frame_rates_take_their_frame_counts(fps, num_frames):
    args = Namespace(**ACCEPTED | dict(video_fps=fps, diffusion_output_num_frames=num_frames))
    Magi2TrainPipelineConfig.validate_args(args)


@pytest.mark.parametrize("fps", [25, 12.5])
def test_the_request_names_its_frame_rate_as_target_fps(fps):
    """The engine refuses a MAGI-2 Base request fps other than 25; target.fps selects the rate."""
    sampling_params, extra_sampling_params = {"fps": fps, "num_frames": 61}, {"quality": "exact"}
    Magi2TrainPipelineConfig.apply_rollout_sampling_params(Namespace(), sampling_params, extra_sampling_params)
    assert sampling_params == {"num_frames": 61}
    assert extra_sampling_params == {"quality": "exact", "target": {"fps": fps}}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
