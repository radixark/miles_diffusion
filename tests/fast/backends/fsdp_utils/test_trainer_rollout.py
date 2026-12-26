"""Unit tests for trainer-side rollout denoising."""

from __future__ import annotations

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=["fsdp"])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.backends.fsdp_utils.configs.qwen_image import QwenImageTrainPipelineConfig
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.configs.wan2_2 import Wan2_2TrainPipelineConfig
from miles.backends.fsdp_utils.ode_step_backend import FlowEulerOdeStepBackend
from miles.backends.fsdp_utils.sde_step_backend import CpsSdeStepBackend, FlowSdeStepBackend
from miles.backends.fsdp_utils.trainer_rollout import (
    TrainerRolloutResult,
    TrainerRolloutTask,
    run_trainer_rollout_denoise,
    shard_trainer_rollout_tasks,
    truncate_rollout_schedule,
)
from miles.ray.data_conversion_hub.dmd2 import expand_samples_to_train_pairs as expand_dmd2_pairs
from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs as expand_grpo_pairs
from miles.rollout.trainer_diffusion_rollout import _apply_trainer_result_to_sample
from miles.utils.arguments import (
    rollout_merges_lora,
    rollout_skips_dit,
    rollout_skips_vae,
    rollout_skips_vae_decoder,
    validate_frozen_params_in_forward_dtype_args,
    validate_trainer_rollout_args,
)
from miles.utils.types import CondKwargs, DenoisingEnv, Sample


def _make_args(**overrides) -> Namespace:
    base = dict(
        primary_stream="visual",
        forward_extra_streams=(),
        diffusion_sde_type={"visual": "sde"},
        diffusion_noise_level={"visual": 0.7},
        diffusion_log_prob_no_const={"visual": False},
        diffusion_debug_mode=True,
        diffusion_guidance_scale=1.0,
        diffusion_guidance_scale_2=None,
        diffusion_true_cfg_scale=None,
        diffusion_generator_device="cpu",
        rollout_trainer_micro_batch_size=1,
        rollout_denoise_backend="trainer",
    )
    base.update(overrides)
    return Namespace(**base)


class _DummyPipelineConfig:
    cfg_batching = False
    num_train_timesteps = 1000

    def process_timestep_as_input(self, timesteps: torch.Tensor) -> torch.Tensor:
        return timesteps

    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        if cond is None or not cond.encoder_hidden_states:
            return {}
        return {"encoder_hidden_states": cond.encoder_hidden_states[0].to(device)}

    def collate_cond_for_sample_batch(
        self, per_sample_cond_kwargs: list[dict], device: torch.device, pad_to_len: int | None = None
    ) -> dict:
        del pad_to_len
        if not per_sample_cond_kwargs or not per_sample_cond_kwargs[0]:
            return {}
        return {
            "encoder_hidden_states": torch.cat(
                [kw["encoder_hidden_states"] for kw in per_sample_cond_kwargs], dim=0
            ).to(device)
        }


class _DualDitPipelineConfig(_DummyPipelineConfig):
    boundary_ratio = 0.5

    def component_for_timestep(self, timestep: float) -> str:
        return "transformer" if timestep >= self.boundary_ratio * self.num_train_timesteps else "transformer_2"

    def select_guidance_scale(self, timestep: float, guidance_scale: float, guidance_scale_2: float | None) -> float:
        return (
            guidance_scale if timestep >= self.boundary_ratio * self.num_train_timesteps else float(guidance_scale_2)
        )


@pytest.mark.parametrize("backend_cls", [FlowSdeStepBackend, CpsSdeStepBackend])
def test_sample_step_matches_score_mode_bitwise(backend_cls):
    """SAMPLE mode and SCORE mode share prev_sample_mean_and_std + log_prob -> 0.0 diff."""
    backend = backend_cls()
    gen_in = torch.Generator().manual_seed(123)
    sample = torch.randn(2, 4, 8, generator=gen_in)
    model_output = torch.randn(2, 4, 8, generator=gen_in)
    sigmas = torch.tensor([1.0, 0.75])
    next_sigmas = torch.tensor([0.75, 0.5])
    sigma_max = torch.tensor([0.75, 0.75])

    step_gen = [torch.Generator().manual_seed(10), torch.Generator().manual_seed(20)]
    sampled, variance_noise = backend.sample_step(
        model_output,
        sample,
        noise_level=0.7,
        sigmas=sigmas,
        next_sigmas=next_sigmas,
        sigma_max=sigma_max,
        generator=step_gen,
    )
    scored = backend.sde_step_logprob(
        model_output,
        sample,
        prev_sample=sampled.prev_sample,
        noise_level=0.7,
        sigmas=sigmas,
        next_sigmas=next_sigmas,
        sigma_max=sigma_max,
    )
    assert torch.equal(sampled.log_prob, scored.log_prob)
    assert torch.equal(sampled.prev_mean, scored.prev_mean)
    assert torch.equal(sampled.noise_std, scored.noise_std)
    assert variance_noise.shape == sample.shape


def test_ode_step_backend_matches_dmd2_x0_bitwise():
    backend = FlowEulerOdeStepBackend()
    sample = torch.randn(1, 16, 96)
    model_output = torch.randn(1, 16, 96)
    sigma = torch.tensor([0.75])
    next_sigma = torch.tensor([0.0])
    prev_sample = backend.step(
        model_output,
        sample,
        sigmas=sigma,
        next_sigmas=next_sigma,
    )
    expected_x0 = sample - sigma.view(1, 1, 1) * model_output
    assert torch.equal(prev_sample, expected_x0)


def test_truncate_rollout_schedule_preserves_uncut_sigma_max():
    uncut_sigmas = torch.tensor([1.0, 0.8, 0.6, 0.3, 0.0])
    uncut_ts = torch.tensor([1000.0, 800.0, 600.0, 300.0])

    sigmas, step_ts, rec_ts, sigma_max = truncate_rollout_schedule(uncut_sigmas, uncut_ts, stop_step_index=0)
    assert sigmas.tolist() == pytest.approx([1.0, 0.0])
    assert step_ts.tolist() == pytest.approx([1000.0])
    assert rec_ts.tolist() == pytest.approx([1000.0, 0.0])
    assert sigma_max == pytest.approx(0.8)

    with pytest.raises(ValueError, match="stop_step_index"):
        truncate_rollout_schedule(uncut_sigmas, uncut_ts, stop_step_index=4)


def test_lpt_sharding_balances_variable_costs():
    def _task(idx: int, stop: int) -> TrainerRolloutTask:
        return TrainerRolloutTask(
            sample_index=idx,
            seed=idx,
            initial_latents={"visual": torch.zeros(2, 4)},
            uncut_sigmas={"visual": torch.linspace(1.0, 0.0, 5)},
            uncut_timesteps={"visual": torch.tensor([1000.0, 750.0, 500.0, 250.0])},
            denoising_env=DenoisingEnv(),
            stop_step_index=stop,
        )

    tasks = [_task(0, 0), _task(1, 3), _task(2, 0), _task(3, 3)]
    shards = shard_trainer_rollout_tasks(tasks, dp_size=2, primary_stream="visual")
    steps_per_rank = [sum(t.stop_step_index + 1 for t in shard) for shard in shards]
    assert steps_per_rank == [5, 5]


def test_dmd2_multistream_trainer_rollout_and_data_conversion():
    """H3-like dual-stream DMD2 early-stop rollout produces exact dmd2 train pairs with 0.0 x0 diff."""
    args = _make_args(
        forward_extra_streams=("audio",),
        diffusion_sde_type={"visual": "ode", "audio": "ode"},
        diffusion_noise_level={"visual": 0.0, "audio": 0.0},
        diffusion_log_prob_no_const={"visual": True, "audio": True},
        diffusion_debug_mode=False,
    )
    uncut_v = torch.tensor([1.0, 0.85, 0.6, 0.3, 0.0])
    uncut_a = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    tasks = [
        TrainerRolloutTask(
            sample_index=i,
            seed=42 + i,
            initial_latents={
                "visual": torch.randn(4, 96, generator=torch.Generator().manual_seed(100 + i)),
                "audio": torch.randn(2, 32, generator=torch.Generator().manual_seed(200 + i)),
            },
            uncut_sigmas={"visual": uncut_v, "audio": uncut_a},
            uncut_timesteps={"visual": uncut_v[:-1] * 1000.0, "audio": uncut_a[:-1] * 1000.0},
            denoising_env=DenoisingEnv(
                pos_cond_kwargs=CondKwargs(encoder_hidden_states=[torch.ones(1, 3, 8) * (i + 1)])
            ),
            sde_step_indices=None,
            return_step_indices=[stop, stop + 1],
            stop_step_index=stop,
        )
        for i, stop in enumerate([0, 2])
    ]

    def _mock_compute_noise_pred(model, batch_in):
        del model
        return {
            "visual": 0.25 * batch_in.latents["visual"] + 0.0001 * batch_in.timesteps["visual"].view(-1, 1, 1),
            "audio": 0.5 * batch_in.latents["audio"] - 0.0001 * batch_in.timesteps["audio"].view(-1, 1, 1),
        }

    results = run_trainer_rollout_denoise(
        local_tasks=tasks,
        fallback_task=tasks[0],
        args=args,
        models={"transformer": torch.nn.Identity()},
        train_pipeline_config=_DummyPipelineConfig(),
        sde_backends={},
        compute_noise_pred_fn=_mock_compute_noise_pred,
        device=torch.device("cpu"),
        distributed=False,
    )

    samples = [Sample(index=t.sample_index, prompt=f"p{t.sample_index}", denoising_env=t.denoising_env) for t in tasks]
    for sample, res in zip(samples, results, strict=True):
        _apply_trainer_result_to_sample(sample, res, args)

    converted = expand_dmd2_pairs(args, samples, [0.0, 0.0], [0.0, 0.0])["train_data"]
    assert len(converted) == 2
    assert [pair["step_index"] for pair in converted] == [0, 2]
    for pair in converted:
        for stream_name in ("visual", "audio"):
            lat = pair["latent"][stream_name].unsqueeze(0)
            ts = pair["timestep"][stream_name].unsqueeze(0)
            sig = pair["sigma"][stream_name].view(1, 1, 1)
            pred = _mock_compute_noise_pred(
                None, SimpleNamespace(latents={"visual": lat, "audio": lat}, timesteps={"visual": ts, "audio": ts})
            )[stream_name]
            x0_recomputed = (lat - sig * pred)[0]
            assert torch.equal(x0_recomputed, pair["x0"][stream_name])


def test_flow_grpo_sde_window_trainer_rollout_zero_logprob_diff_and_microbatch_parity():
    """Flow-GRPO SDE window produces exact train pairs with 0.0 log_prob diff, and micro-batch=2 == micro-batch=1."""
    uncut = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    sde_steps = [1, 2]
    ret_steps = [1, 2, 3]
    tasks = [
        TrainerRolloutTask(
            sample_index=i,
            seed=7 + i,
            initial_latents={"visual": torch.randn(4, 8, generator=torch.Generator().manual_seed(50 + i))},
            uncut_sigmas={"visual": uncut},
            uncut_timesteps={"visual": uncut[:-1] * 1000.0},
            denoising_env=DenoisingEnv(
                pos_cond_kwargs=CondKwargs(encoder_hidden_states=[torch.ones(1, 2, 4) * (i + 1)])
            ),
            sde_step_indices=sde_steps,
            return_step_indices=ret_steps,
            stop_step_index=None,
        )
        for i in range(2)
    ]

    def _mock_pred(model, batch_in):
        del model
        return {"visual": torch.tanh(batch_in.latents["visual"])}

    backend = FlowSdeStepBackend()
    res_mb1 = run_trainer_rollout_denoise(
        local_tasks=tasks,
        fallback_task=tasks[0],
        args=_make_args(rollout_trainer_micro_batch_size=1),
        models={"transformer": torch.nn.Identity()},
        train_pipeline_config=_DummyPipelineConfig(),
        sde_backends={"visual": backend},
        compute_noise_pred_fn=_mock_pred,
        device=torch.device("cpu"),
        distributed=False,
    )
    res_mb2 = run_trainer_rollout_denoise(
        local_tasks=tasks,
        fallback_task=tasks[0],
        args=_make_args(rollout_trainer_micro_batch_size=2),
        models={"transformer": torch.nn.Identity()},
        train_pipeline_config=_DummyPipelineConfig(),
        sde_backends={"visual": backend},
        compute_noise_pred_fn=_mock_pred,
        device=torch.device("cpu"),
        distributed=False,
    )

    for r1, r2 in zip(res_mb1, res_mb2, strict=True):
        assert torch.equal(r1.streams["visual"].dit_trajectory.latents, r2.streams["visual"].dit_trajectory.latents)
        assert torch.equal(r1.streams["visual"].rollout_log_probs, r2.streams["visual"].rollout_log_probs)

    args = _make_args()
    samples = [
        Sample(
            index=t.sample_index,
            prompt=f"p{t.sample_index}",
            denoising_env=t.denoising_env,
            train_metadata={"sde_step_indices": list(sde_steps)},
        )
        for t in tasks
    ]
    for sample, res in zip(samples, res_mb1, strict=True):
        _apply_trainer_result_to_sample(sample, res, args)

    pairs = expand_grpo_pairs(args, samples, [1.0, -1.0], [0.8, 0.2])["train_data"]
    assert len(pairs) == 4  # 2 samples x 2 SDE steps
    for pair in pairs:
        lat = pair["latent"]["visual"].unsqueeze(0)
        nxt = pair["next_latent"]["visual"].unsqueeze(0)
        scored = backend.sde_step_logprob(
            torch.tanh(lat),
            lat,
            prev_sample=nxt,
            noise_level=0.7,
            sigmas=pair["sigma"]["visual"].unsqueeze(0),
            next_sigmas=pair["next_sigma"]["visual"].unsqueeze(0),
            sigma_max=pair["sigma_max"]["visual"].unsqueeze(0),
        )
        assert torch.equal(scored.log_prob[0], pair["log_prob_old"]["visual"])


def test_dual_dit_phase_routing_wan22_style():
    """Multi-DiT models route high-noise steps to transformer and low-noise steps to transformer_2,
    and micro-batching keeps tasks with distinct phase schedules in separate micro-batches."""
    uncut_a = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    uncut_b = torch.tensor([1.0, 0.4, 0.3, 0.2, 0.0])
    task_a = TrainerRolloutTask(
        sample_index=0,
        seed=99,
        initial_latents={"visual": torch.ones(2, 4)},
        uncut_sigmas={"visual": uncut_a},
        uncut_timesteps={"visual": uncut_a[:-1] * 1000.0},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs(encoder_hidden_states=[torch.ones(1, 2, 4)])),
    )
    task_b = TrainerRolloutTask(
        sample_index=1,
        seed=100,
        initial_latents={"visual": torch.ones(2, 4)},
        uncut_sigmas={"visual": uncut_b},
        uncut_timesteps={"visual": uncut_b[:-1] * 1000.0},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs(encoder_hidden_states=[torch.ones(1, 2, 4)])),
    )
    called: list[tuple[str, float, int]] = []

    def _pred(model, batch_in):
        del model
        called.append((batch_in.component_name, batch_in.guidance_scale, int(batch_in.latents["visual"].shape[0])))
        return {"visual": torch.zeros_like(batch_in.latents["visual"])}

    args = _make_args(
        diffusion_sde_type={"visual": "ode"},
        diffusion_noise_level={"visual": 0.0},
        diffusion_log_prob_no_const={"visual": True},
        diffusion_guidance_scale=1.0,
        diffusion_guidance_scale_2=0.5,
        diffusion_debug_mode=False,
        rollout_trainer_micro_batch_size=2,
    )
    run_trainer_rollout_denoise(
        local_tasks=[task_a, task_b],
        fallback_task=task_a,
        args=args,
        models={"transformer": torch.nn.Identity(), "transformer_2": torch.nn.Identity()},
        train_pipeline_config=_DualDitPipelineConfig(),
        sde_backends={},
        compute_noise_pred_fn=_pred,
        device=torch.device("cpu"),
        distributed=False,
    )
    # task_a runs (T, T, T, T2) while task_b runs (T, T2, T2, T2); they must not be merged into batch=2.
    assert all(bs == 1 for _comp, _g, bs in called)
    assert [(c, g) for c, g, _ in called].count(("transformer", 1.0)) == 4
    assert [(c, g) for c, g, _ in called].count(("transformer_2", 0.5)) == 4


def test_validate_trainer_rollout_args_skip_flags_and_guards():
    def _base(**kw):
        d = dict(
            rollout_denoise_backend="trainer",
            rollout_trainer_micro_batch_size=1,
            train_only=False,
            debug_rollout_only=False,
            custom_generate_function_path=None,
            rollout_function_path="miles.rollout.sglang_diffusion_rollout.generate_rollout",
            diffusion_task="t2va",
            rm_type="none",
            custom_rm_path=None,
            eval_interval=None,
            use_lora=True,
            lora_ipc_weight_sync=False,
            colocate=True,
            fsdp_frozen_params_in_forward_dtype=True,
            fsdp_master_dtype="fp32",
            ref_load=None,
            teacher_load=None,
        )
        d.update(kw)
        return Namespace(**d)

    # T2VA skips DiT and entire VAE, and permits LoRA + frozen_params_in_forward_dtype without IPC sync.
    t2va = _base(diffusion_task="t2va")
    validate_trainer_rollout_args(t2va, H3TrainPipelineConfig)
    assert t2va.rollout_skips_dit is True
    assert t2va.rollout_skips_vae is True
    assert t2va.rollout_skips_vae_decoder is False
    assert rollout_skips_dit(t2va) is True
    assert rollout_skips_vae(t2va) is True
    assert rollout_skips_vae_decoder(t2va) is False
    assert rollout_merges_lora(t2va) is False
    validate_frozen_params_in_forward_dtype_args(t2va)

    # Ref2VA skips DiT and VAE decoder only (keeps VAE encoder on SGLang for reference-media encode).
    ref2va = _base(diffusion_task="ref2va")
    validate_trainer_rollout_args(ref2va, H3TrainPipelineConfig)
    assert ref2va.rollout_skips_dit is True
    assert ref2va.rollout_skips_vae is False
    assert ref2va.rollout_skips_vae_decoder is True
    assert rollout_skips_vae(ref2va) is False
    assert rollout_skips_vae_decoder(ref2va) is True

    # A family without supports_skip_vae_decoder_load keeps the full VAE on reference-media tasks.
    unsupported_ref = _base(diffusion_task="i2i")
    validate_trainer_rollout_args(unsupported_ref, TrainPipelineConfig)
    assert unsupported_ref.rollout_skips_dit is True
    assert unsupported_ref.rollout_skips_vae is False
    assert unsupported_ref.rollout_skips_vae_decoder is False

    # Qwen-Image T2I and Wan2.2 T2V skip both DiT and entire VAE; engine backend skips none.
    qwen = _base(diffusion_task="t2i")
    validate_trainer_rollout_args(qwen, QwenImageTrainPipelineConfig)
    assert qwen.rollout_skips_vae is True
    assert qwen.rollout_skips_vae_decoder is False
    wan = _base(diffusion_task="t2v")
    validate_trainer_rollout_args(wan, Wan2_2TrainPipelineConfig)
    assert wan.rollout_skips_vae is True
    assert wan.rollout_skips_vae_decoder is False
    engine = _base(rollout_denoise_backend="engine")
    validate_trainer_rollout_args(engine, H3TrainPipelineConfig)
    assert engine.rollout_skips_dit is False
    assert engine.rollout_skips_vae is False
    assert engine.rollout_skips_vae_decoder is False

    # SGLang engine arg builder forwards mutually exclusive skip_vae_load vs skip_vae_decoder_load.
    from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import _compute_server_args

    def _engine_args(validated):
        return Namespace(
            **vars(validated),
            hf_checkpoint="MiniMaxAI/MiniMax-H3",
            rollout_num_gpus_per_engine=1,
            sglang_tp_size=1,
            sglang_sp_degree=1,
            sglang_enable_cfg_parallel=False,
            use_output_store=False,
            lora_target_modules=[],
        )

    t2va_srv = _compute_server_args(_engine_args(t2va), "127.0.0.1", 30000, 30001)
    assert t2va_srv["skip_dit_load"] is True
    assert t2va_srv["skip_vae_load"] is True
    assert "skip_vae_decoder_load" not in t2va_srv

    ref2va_srv = _compute_server_args(_engine_args(ref2va), "127.0.0.1", 30000, 30001)
    assert ref2va_srv["skip_dit_load"] is True
    assert "skip_vae_load" not in ref2va_srv
    assert ref2va_srv["skip_vae_decoder_load"] is True

    # Invalid combinations fail fast at startup.
    with pytest.raises(ValueError, match="--train-only"):
        validate_trainer_rollout_args(_base(train_only=True), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="--debug-rollout-only"):
        validate_trainer_rollout_args(_base(debug_rollout_only=True), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="--rollout-function-path"):
        validate_trainer_rollout_args(
            _base(rollout_function_path="miles.rollout.sft_rollout.generate_rollout"), H3TrainPipelineConfig
        )
    # Media-decoding reward models and online eval are rejected until trainer-side VAE decoding is added.
    with pytest.raises(ValueError, match="trainer-side VAE decoding"):
        validate_trainer_rollout_args(_base(rm_type="pickscore"), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="trainer-side VAE decoding"):
        validate_trainer_rollout_args(_base(custom_rm_path="my.custom.rm"), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="trainer-side VAE decoding"):
        validate_trainer_rollout_args(_base(eval_interval=1), H3TrainPipelineConfig)


def test_async_training_rejects_trainer_rollout():
    import train_diffusion_async

    args = Namespace(
        rollout_denoise_backend="trainer",
        colocate=False,
        offload_train=False,
        offload_rollout=False,
        loss_type="policy_loss",
    )
    with pytest.raises(ValueError, match="--rollout-denoise-backend engine"):
        train_diffusion_async.train(args)


def test_rollout_manager_offload_onload_are_idempotent(monkeypatch):
    from miles.ray import rollout as rollout_mod

    rpc_calls: list[str] = []

    class _FakeRemote:
        def __init__(self, label: str):
            self.label = label

        def remote(self, *args, **kwargs):
            del args, kwargs
            rpc_calls.append(self.label)
            return self.label

    fake_engine = SimpleNamespace(
        release_memory_occupation=_FakeRemote("release"),
        resume_memory_occupation=_FakeRemote("resume"),
    )
    monkeypatch.setattr(rollout_mod.ray, "get", lambda items: list(items))

    mgr_cls = rollout_mod.RolloutManager.__ray_metadata__.modified_class
    mgr = object.__new__(mgr_cls)
    mgr._engines_offloaded = False
    mgr._health_monitor = None
    mgr.all_rollout_engines = [fake_engine]
    mgr.nodes_per_engine = 1

    mgr.onload()  # already onloaded -> no-op
    assert rpc_calls == []
    mgr.offload()
    mgr.offload()  # second offload -> no-op
    assert rpc_calls == ["release"]
    mgr.onload()
    mgr.onload()  # second onload -> no-op
    assert rpc_calls == ["release", "resume"]


def test_dispatch_trainer_denoise_boxes_fallback_ref(monkeypatch):
    """fallback_box keeps the ObjectRef wrapped in Box so Ray does not dereference it before rollout_denoise."""
    from miles.rollout import trainer_diffusion_rollout as tdr
    from miles.utils.ray_utils import Box
    from miles.utils.types import DiTTrajectory, Sample

    stored: dict[str, object] = {}

    def _fake_put(obj):
        key = f"ref_{len(stored)}"
        stored[key] = obj
        return key

    def _fake_get(ref):
        if isinstance(ref, list):
            return list(ref)
        return stored[ref]

    captured_calls: list[tuple] = []

    class _FakeActor:
        def __init__(self, rank: int):
            self.rank = rank
            self.rollout_denoise = SimpleNamespace(remote=self._remote)

        def _remote(self, shard_refs, fallback_box, *, offload_after):
            captured_calls.append((self.rank, shard_refs, fallback_box, offload_after))
            assert isinstance(fallback_box, Box)
            local = _fake_get(shard_refs[self.rank])
            if not local:
                # Empty shard rank must unwrap Box.inner via ray.get without TypeError/ValueError.
                fb = _fake_get(fallback_box.inner)
                assert fb.sample_index == 0
            return [TrainerRolloutResult(sample_index=t.sample_index) for t in local]

    monkeypatch.setattr(tdr.ray, "put", _fake_put)
    monkeypatch.setattr(tdr.ray, "get", _fake_get)
    prev_runtime = tdr._RUNTIME
    try:
        tdr.set_trainer_rollout_runtime(
            tdr.TrainerRolloutRuntime(
                actors=[_FakeActor(0), _FakeActor(1)],
                dp_size=2,
                sp_size=1,
                offload_engines=lambda: None,
                onload_engines=lambda: None,
            )
        )
        sample = Sample(
            index=0,
            seed=7,
            prompt="test",
            denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
            dit_trajectory=DiTTrajectory(
                latents=torch.zeros(1, 4),
                uncut_sigmas=torch.tensor([1.0, 0.0]),
                uncut_timesteps=torch.tensor([1000.0]),
            ),
        )
        args = Namespace(
            primary_stream="visual",
            forward_extra_streams=[],
            use_output_store=False,
            diffusion_height=768,
            diffusion_width=1344,
            diffusion_output_num_frames=96,
        )
        tdr._dispatch_trainer_denoise(
            args,
            [(sample, None, None, None)],
            evaluation=True,
            decode_media=False,
            offload_after=True,
            train_pipeline_config_cls=None,
        )
        assert len(captured_calls) == 2
    finally:
        tdr._RUNTIME = prev_runtime
