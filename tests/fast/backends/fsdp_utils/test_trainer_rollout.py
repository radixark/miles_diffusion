"""Unit tests for trainer-side rollout denoising."""

from __future__ import annotations

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=["fsdp"])

import logging
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

import miles.backends.fsdp_utils.trainer_rollout as trainer_rollout_mod
from miles.backends.fsdp_utils.configs.cosmos3 import Cosmos3TrainPipelineConfig
from miles.backends.fsdp_utils.configs.flux3_image import Flux3ImageTrainPipelineConfig
from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig
from miles.backends.fsdp_utils.configs.magi2 import Magi2TrainPipelineConfig
from miles.backends.fsdp_utils.configs.qwen_image import QwenImageTrainPipelineConfig
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.configs.wan2_2 import Wan2_2TrainPipelineConfig
from miles.backends.fsdp_utils.ode_step_backend import FlowEulerOdeStepBackend
from miles.backends.fsdp_utils.sde_step_backend import CpsSdeStepBackend, FlowSdeStepBackend
from miles.backends.fsdp_utils.trainer_rollout import (
    TrainerRolloutResult,
    TrainerRolloutTask,
    _GroupDenoiseState,
    _log_lockstep_forward_stats,
    run_trainer_rollout_denoise,
    shard_trainer_rollout_tasks,
    truncate_rollout_schedule,
)
from miles.ray.data_conversion_hub.dmd2 import expand_samples_to_train_pairs as expand_dmd2_pairs
from miles.ray.data_conversion_hub.flow_grpo import expand_samples_to_train_pairs as expand_grpo_pairs
from miles.rollout.step_strategy_hub import stop_at_balanced_step
from miles.rollout.trainer_diffusion_rollout import _apply_trainer_result_to_sample
from miles.utils.arguments import (
    rollout_merges_lora,
    rollout_skips_dit,
    rollout_vae_load_mode,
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


@pytest.mark.parametrize(
    "step_counts, dp_size, expected_sorted_loads",
    [
        # LPT alone yields [5, 7]; 1-for-1 swap tightens to [6, 6].
        ([3, 3, 2, 2, 2], 2, [6, 6]),
        # LPT alone yields [7, 8, 9]; 1-for-1 swap tightens to [8, 8, 8].
        ([4, 4, 4, 3, 3, 2, 2, 2], 3, [8, 8, 8]),
        # LPT alone yields [8, 10]; 1-for-1 swap tightens to [9, 9].
        ([5, 4, 3, 3, 3], 2, [9, 9]),
        # LPT yields [13, 13, 17]; pass 1 swaps to [13, 15, 15], pass 2 1-moves to [14, 14, 15].
        ([7, 7, 7, 5, 5, 5, 5, 1, 1], 3, [14, 14, 15]),
    ],
    ids=["dp2-33222-swap", "dp3-44433222-swap", "dp2-54333-swap", "dp3-777555511-swap-and-move"],
)
def test_sharding_refinement_tightens_non_optimal_lpt_partitions(step_counts, dp_size, expected_sorted_loads):
    """Local 1-move/1-swap refinement must close gaps where greedy LPT stops above the optimal makespan."""
    max_steps = max(step_counts)
    tasks = [
        TrainerRolloutTask(
            sample_index=idx,
            seed=idx,
            initial_latents={"visual": torch.zeros(2, 4)},
            uncut_sigmas={"visual": torch.linspace(1.0, 0.0, max_steps + 1)},
            uncut_timesteps={"visual": torch.linspace(1000.0, 100.0, max_steps)},
            denoising_env=DenoisingEnv(),
            stop_step_index=steps - 1,
        )
        for idx, steps in enumerate(step_counts)
    ]
    shards = shard_trainer_rollout_tasks(tasks, dp_size=dp_size, primary_stream="visual")
    assigned_indices = sorted(t.sample_index for shard in shards for t in shard)
    assert assigned_indices == list(range(len(tasks)))
    steps_per_rank = sorted(sum(t.stop_step_index + 1 for t in shard) for shard in shards)
    assert steps_per_rank == expected_sorted_loads


@pytest.mark.parametrize(
    "num_steps, dp_size, batch_size, rollout_seed",
    [
        # Each config misses the integer remainder floor under greedy LPT alone.
        (4, 8, 22, 2),
        (4, 8, 23, 0),
        (6, 3, 8, 2),
        (8, 4, 12, 0),
    ],
    ids=["s4-dp8-b22", "s4-dp8-b23", "s6-dp3-b8", "s8-dp4-b12"],
)
def test_sharding_refinement_hits_integer_floor_on_non_divisible_balanced_rollouts(
    num_steps, dp_size, batch_size, rollout_seed
):
    """Non-divisible rollout sizes under stop_at_balanced_step must reach the integer remainder floor."""
    args = Namespace(rollout_seed=rollout_seed)
    tasks = []
    for idx in range(batch_size):
        _, _, stop = stop_at_balanced_step(args, Sample(group_index=idx), num_steps=num_steps, seed=idx)
        tasks.append(
            TrainerRolloutTask(
                sample_index=idx,
                seed=idx,
                initial_latents={"visual": torch.zeros(2, 4)},
                uncut_sigmas={"visual": torch.linspace(1.0, 0.0, num_steps + 1)},
                uncut_timesteps={"visual": torch.linspace(1000.0, 100.0, num_steps)},
                denoising_env=DenoisingEnv(),
                stop_step_index=stop,
            )
        )
    shards = shard_trainer_rollout_tasks(tasks, dp_size=dp_size, primary_stream="visual")
    steps_per_rank = [sum(t.stop_step_index + 1 for t in shard) for shard in shards]
    total_steps = sum(steps_per_rank)
    theoretical_floor = max((total_steps + dp_size - 1) // dp_size, max(t.stop_step_index + 1 for t in tasks))
    assert max(steps_per_rank) == theoretical_floor


def test_sharding_refinement_preserves_lockstep_step_ceiling_on_mixed_sequence_lengths():
    """Refining heterogeneous steps * seq_len cost must never raise max per-rank forward steps."""
    # LPT produces cost=[150k, 130k] with steps=[10, 10]; an unguarded swap would equalize cost to
    # [140k, 140k] while regressing lockstep forwards to [8, 12].
    specs = [(3, 10_000), (2, 20_000), (4, 10_000), (1, 20_000), (3, 10_000), (1, 20_000), (2, 10_000), (4, 20_000)]
    seq_len_by_index = {idx: seq_len for idx, (_steps, seq_len) in enumerate(specs)}
    tasks = [
        TrainerRolloutTask(
            sample_index=idx,
            seed=idx,
            initial_latents={"visual": torch.zeros(2, 4)},
            uncut_sigmas={"visual": torch.linspace(1.0, 0.0, 5)},
            uncut_timesteps={"visual": torch.tensor([1000.0, 750.0, 500.0, 250.0])},
            denoising_env=DenoisingEnv(),
            stop_step_index=steps - 1,
        )
        for idx, (steps, _seq_len) in enumerate(specs)
    ]
    shards = shard_trainer_rollout_tasks(
        tasks,
        dp_size=2,
        primary_stream="visual",
        cost_fn=lambda task: float((task.stop_step_index + 1) * seq_len_by_index[task.sample_index]),
    )
    steps_per_rank = [sum(t.stop_step_index + 1 for t in shard) for shard in shards]
    assert max(steps_per_rank) == 10


@pytest.mark.parametrize("scale", [1e-10, 1e9], ids=["tiny-1e-10", "large-1e9"])
def test_sharding_refinement_is_scale_invariant_for_custom_costs(scale):
    """Relative tolerance and linear tie-breaking must work identically across tiny and large cost scales."""
    step_counts = [3, 3, 2, 2, 2]
    tasks = [
        TrainerRolloutTask(
            sample_index=idx,
            seed=idx,
            initial_latents={"visual": torch.zeros(2, 4)},
            uncut_sigmas={"visual": torch.linspace(1.0, 0.0, 5)},
            uncut_timesteps={"visual": torch.tensor([1000.0, 750.0, 500.0, 250.0])},
            denoising_env=DenoisingEnv(),
            stop_step_index=steps - 1,
        )
        for idx, steps in enumerate(step_counts)
    ]
    shards = shard_trainer_rollout_tasks(
        tasks,
        dp_size=2,
        primary_stream="visual",
        cost_fn=lambda task: float(task.stop_step_index + 1) * scale,
    )
    steps_per_rank = [sum(t.stop_step_index + 1 for t in shard) for shard in shards]
    assert steps_per_rank == [6, 6]


def test_log_lockstep_forward_stats_reports_sp_invariant_bubble_on_rank_zero(monkeypatch, caplog):
    """Rank 0 logs sp-invariant lockstep stats using the Gloo group; other ranks and 0-step runs stay silent."""
    fake_group = object()
    state = {"rank": 0, "world_size": 4, "reduced": (50, 2)}

    def _fake_all_reduce(tensor, op, group):
        assert group is fake_group
        assert op == torch.distributed.ReduceOp.SUM
        tensor[0], tensor[1] = state["reduced"]

    def _fake_get_rank(group=None):
        assert group is fake_group
        return state["rank"]

    def _fake_get_world_size(group=None):
        assert group is fake_group
        return state["world_size"]

    monkeypatch.setattr(trainer_rollout_mod, "get_gloo_group", lambda: fake_group)
    monkeypatch.setattr(trainer_rollout_mod.dist, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(trainer_rollout_mod.dist, "get_rank", _fake_get_rank)
    monkeypatch.setattr(trainer_rollout_mod.dist, "get_world_size", _fake_get_world_size)

    with caplog.at_level(logging.INFO, logger=trainer_rollout_mod.__name__):
        _log_lockstep_forward_stats(13, 0, distributed=True)
    assert any("lockstep=13 mean_useful=12.50 mean_dummy=0.50 bubble=3.85%" in rec.message for rec in caplog.records)

    caplog.clear()
    state["rank"] = 1
    with caplog.at_level(logging.INFO, logger=trainer_rollout_mod.__name__):
        _log_lockstep_forward_stats(12, 1, distributed=True)
    assert caplog.records == []

    caplog.clear()
    state["rank"] = 0
    state["reduced"] = (0, 0)
    with caplog.at_level(logging.INFO, logger=trainer_rollout_mod.__name__):
        _log_lockstep_forward_stats(0, 0, distributed=True)
    assert caplog.records == []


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

    converted = expand_dmd2_pairs(args, samples, {"joint": [0.0, 0.0]}, {"joint": [0.0, 0.0]})["train_data"]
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

    pairs = expand_grpo_pairs(args, samples, {"visual": [1.0, -1.0]}, {"visual": [0.8, 0.2]})["train_data"]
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


@pytest.mark.parametrize(
    ("g1", "g2", "expected_cfg_by_comp"),
    [
        (1.0, 3.0, {"transformer": False, "transformer_2": True}),
        (4.0, 1.0, {"transformer": True, "transformer_2": False}),
    ],
)
def test_dual_dit_per_step_cfg_and_phase_boundary_offload(g1, g2, expected_cfg_by_comp):
    """Per-step use_cfg follows select_guidance_scale, and paused multi-DiT groups offload GPU state between phases."""
    uncut = torch.tensor([1.0, 0.75, 0.25, 0.0])
    task = TrainerRolloutTask(
        sample_index=0,
        seed=17,
        initial_latents={"visual": torch.ones(2, 4)},
        uncut_sigmas={"visual": uncut},
        uncut_timesteps={"visual": uncut[:-1] * 1000.0},
        denoising_env=DenoisingEnv(
            pos_cond_kwargs=CondKwargs(encoder_hidden_states=[torch.ones(1, 2, 4)]),
            neg_cond_kwargs=CondKwargs(encoder_hidden_states=[torch.zeros(1, 2, 4)]),
        ),
    )
    seen: list[tuple[str, float, bool, bool]] = []

    def _pred(model, batch_in):
        del model
        seen.append(
            (batch_in.component_name, batch_in.guidance_scale, batch_in.use_cfg, batch_in.neg_cond is not None)
        )
        return {"visual": torch.full_like(batch_in.latents["visual"], 0.1)}

    args = _make_args(
        diffusion_sde_type={"visual": "sde"},
        diffusion_noise_level={"visual": 0.5},
        diffusion_log_prob_no_const={"visual": False},
        diffusion_guidance_scale=g1,
        diffusion_guidance_scale_2=g2,
        diffusion_debug_mode=False,
        rollout_trainer_micro_batch_size=1,
    )
    models = {"transformer": torch.nn.Identity(), "transformer_2": torch.nn.Identity()}
    cfg = _DualDitPipelineConfig()
    sde_backends = {"visual": FlowSdeStepBackend()}
    res = run_trainer_rollout_denoise(
        local_tasks=[task],
        fallback_task=task,
        args=args,
        models=models,
        train_pipeline_config=cfg,
        sde_backends=sde_backends,
        compute_noise_pred_fn=_pred,
        device=torch.device("cpu"),
        distributed=False,
    )
    assert len(seen) == 3
    for comp, _scale, use_cfg, has_neg in seen:
        assert use_cfg is expected_cfg_by_comp[comp]
        assert has_neg is expected_cfg_by_comp[comp]

    # Verify explicit pause/resume offload releases GPU state at the phase boundary without resetting RNG.
    state = _GroupDenoiseState(
        [task],
        args=args,
        models=models,
        train_pipeline_config=cfg,
        sde_backends=sde_backends,
        ode_backend=FlowEulerOdeStepBackend(),
        device=torch.device("cpu"),
    )
    while not state.done and state.next_component == "transformer":
        batch = state.build_step_batch(state.step_idx)
        state.apply_step_prediction(_pred(batch.model, batch))
    state.offload_to_cpu()
    assert state._initialized_on_gpu is False
    assert state.pos_cond is None and state.neg_cond is None and not state.current_latents
    while not state.done:
        batch = state.build_step_batch(state.step_idx)
        state.apply_step_prediction(_pred(batch.model, batch))
    paused_res = state.build_results()[0][0]
    assert torch.equal(
        paused_res.streams["visual"].dit_trajectory.latents, res[0].streams["visual"].dit_trajectory.latents
    )
    assert torch.equal(paused_res.streams["visual"].rollout_log_probs, res[0].streams["visual"].rollout_log_probs)


def test_validate_trainer_rollout_args_skip_flags_and_guards():
    def _base(**kw):
        rm_type = kw.get("rm_type", "none")
        d = dict(
            rollout_denoise_backend="trainer",
            rollout_trainer_micro_batch_size=1,
            rollout_trainer_wave_groups=None,
            train_only=False,
            debug_rollout_only=False,
            custom_generate_function_path=None,
            rollout_function_path="miles.rollout.sglang_diffusion_rollout.generate_rollout",
            eval_function_path=None,
            rollout_patch_groups=[],
            sglang_enable_cfg_parallel=False,
            diffusion_task="t2va",
            diffusion_model_family="h3",
            rm_type=rm_type,
            reward_weights_by_stream_view={"joint": {rm_type: 1.0}} if rm_type else {"joint": {}},
            custom_rm_path=None,
            eval_interval=None,
            use_lora=True,
            lora_implementation="peft",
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
    assert t2va.rollout_vae_load_mode == "none"
    assert rollout_skips_dit(t2va) is True
    assert rollout_vae_load_mode(t2va) == "none"
    assert rollout_merges_lora(t2va) is False
    validate_frozen_params_in_forward_dtype_args(t2va)

    # Ref2VA skips DiT and VAE decoder only (keeps VAE encoder on SGLang for reference-media encode).
    ref2va = _base(diffusion_task="ref2va")
    validate_trainer_rollout_args(ref2va, H3TrainPipelineConfig)
    assert rollout_skips_dit(ref2va) is True
    assert ref2va.rollout_vae_load_mode == "encoder_only"
    assert rollout_vae_load_mode(ref2va) == "encoder_only"

    # Reference-media tasks on any family request encoder_only; SGLang rejects unsupported VAEs at startup.
    generic_ref = _base(diffusion_task="i2i")
    validate_trainer_rollout_args(generic_ref, TrainPipelineConfig)
    assert rollout_skips_dit(generic_ref) is True
    assert generic_ref.rollout_vae_load_mode == "encoder_only"

    # Missing diffusion_task fails loudly instead of silently requesting encoder_only.
    with pytest.raises(ValueError, match="--diffusion-task"):
        validate_trainer_rollout_args(_base(diffusion_task=None), TrainPipelineConfig)

    # Qwen-Image T2I, Wan2.2 T2V, and H3 T2VA skip both DiT and VAE on SGLang and support reward / eval decode.
    qwen = _base(diffusion_task="t2i", diffusion_model_family="qwen_image", rm_type="pickscore", eval_interval=1)
    validate_trainer_rollout_args(qwen, QwenImageTrainPipelineConfig)
    assert rollout_skips_dit(qwen) is True
    assert qwen.rollout_vae_load_mode == "none"
    wan = _base(diffusion_task="t2v", diffusion_model_family="wan2_2", rm_type="pickscore")
    validate_trainer_rollout_args(wan, Wan2_2TrainPipelineConfig)
    assert wan.rollout_vae_load_mode == "none"
    h3_grpo = _base(diffusion_task="t2va", diffusion_model_family="h3", rm_type="dover", eval_interval=1)
    validate_trainer_rollout_args(h3_grpo, H3TrainPipelineConfig)
    assert rollout_skips_dit(h3_grpo) is True
    assert h3_grpo.rollout_vae_load_mode == "none"
    engine = _base(rollout_denoise_backend="engine")
    validate_trainer_rollout_args(engine, H3TrainPipelineConfig)
    assert rollout_skips_dit(engine) is False
    assert engine.rollout_vae_load_mode == "full"

    # SGLang engine arg builder forwards --vae-load-mode when non-full.
    from miles.backends.sglang_diffusion_utils.sglang_diffusion_engine import _compute_server_args

    def _engine_args(validated):
        return Namespace(
            **vars(validated),
            hf_checkpoint="MiniMaxAI/MiniMax-H3",
            num_gpus_per_node=8,
            rollout_num_gpus_per_engine=1,
            sglang_tp_size=1,
            sglang_sp_degree=1,
            use_output_store=False,
            lora_target_modules=[],
        )

    t2va_srv = _compute_server_args(_engine_args(t2va), "127.0.0.1", 30000, 30001)
    assert t2va_srv["skip_dit_load"] is True
    assert t2va_srv["vae_load_mode"] == "none"

    ref2va_srv = _compute_server_args(_engine_args(ref2va), "127.0.0.1", 30000, 30001)
    assert ref2va_srv["skip_dit_load"] is True
    assert ref2va_srv["vae_load_mode"] == "encoder_only"

    engine_srv = _compute_server_args(_engine_args(engine), "127.0.0.1", 30000, 30001)
    assert "skip_dit_load" not in engine_srv
    assert "vae_load_mode" not in engine_srv

    # Unsupported decoder family fails fast when RM or online eval needs trainer-side decode,
    # but is still accepted when no decode is needed (e.g. DMD2 --rm-type none --eval-interval None).
    no_decode = _base(diffusion_model_family="sd3", rm_type="none", eval_interval=None)
    validate_trainer_rollout_args(no_decode, H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="trainer-side VAE decoder"):
        validate_trainer_rollout_args(_base(diffusion_model_family="sd3", rm_type="pickscore"), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="trainer-side VAE decoder"):
        validate_trainer_rollout_args(
            _base(diffusion_model_family="sd3", custom_rm_path="my.custom.rm"), H3TrainPipelineConfig
        )
    with pytest.raises(ValueError, match="trainer-side VAE decoder"):
        validate_trainer_rollout_args(_base(diffusion_model_family="sd3", eval_interval=1), H3TrainPipelineConfig)

    # Single-sample families reject rollout_trainer_micro_batch_size > 1 via supports_batched_forward.
    for family_cfg, task_name in (
        (H3TrainPipelineConfig, "t2va"),
        (Cosmos3TrainPipelineConfig, "t2i"),
        (Flux3ImageTrainPipelineConfig, "t2i"),
        (Magi2TrainPipelineConfig, "ref2va"),
    ):
        with pytest.raises(ValueError, match="supports_batched_forward=False"):
            validate_trainer_rollout_args(
                _base(diffusion_task=task_name, rollout_trainer_micro_batch_size=2), family_cfg
            )
    Flux3ImageTrainPipelineConfig.validate_args(
        Namespace(
            micro_batch_size=1,
            loss_type="policy_loss",
            diffusion_guidance_scale=1.0,
            diffusion_true_cfg_scale=None,
            rollout_patch_groups=[],
            rollout_denoise_backend="trainer",
        )
    )

    # Invalid combinations fail fast at startup.
    with pytest.raises(ValueError, match="--train-only"):
        validate_trainer_rollout_args(_base(train_only=True), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="--debug-rollout-only"):
        validate_trainer_rollout_args(_base(debug_rollout_only=True), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="--rollout-function-path"):
        validate_trainer_rollout_args(
            _base(rollout_function_path="miles.rollout.sft_rollout.generate_rollout"), H3TrainPipelineConfig
        )
    with pytest.raises(ValueError, match="--eval-function-path"):
        validate_trainer_rollout_args(
            _base(eval_interval=1, eval_function_path="miles.rollout.sft_rollout.generate_rollout"),
            H3TrainPipelineConfig,
        )
    with pytest.raises(ValueError, match="--rollout-patch-group"):
        validate_trainer_rollout_args(_base(rollout_patch_groups=["qwen_image"]), QwenImageTrainPipelineConfig)
    with pytest.raises(ValueError, match="--sglang-enable-cfg-parallel"):
        validate_trainer_rollout_args(_base(sglang_enable_cfg_parallel=True), H3TrainPipelineConfig)

    # --rollout-trainer-wave-groups requires positive int and --rollout-denoise-backend trainer.
    validate_trainer_rollout_args(_base(rollout_trainer_wave_groups=4), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="--rollout-trainer-wave-groups must be >= 1"):
        validate_trainer_rollout_args(_base(rollout_trainer_wave_groups=0), H3TrainPipelineConfig)
    with pytest.raises(ValueError, match="--rollout-trainer-wave-groups requires --rollout-denoise-backend trainer"):
        validate_trainer_rollout_args(
            _base(rollout_denoise_backend="engine", rollout_trainer_wave_groups=4), H3TrainPipelineConfig
        )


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


def test_rollout_manager_registers_trainer_runtime_from_train_parallel_config():
    from miles.ray import rollout as rollout_mod
    from miles.rollout.sglang_diffusion_rollout import GenerateState

    mgr_cls = rollout_mod.RolloutManager.__ray_metadata__.modified_class
    mgr = object.__new__(mgr_cls)
    mgr.train_parallel_config = {"dp_size": 4}

    prev_runtime = GenerateState._trainer_rollout_runtime
    try:
        actors = [object(), object(), object(), object()]
        mgr.set_trainer_rollout_actors(actors)
        runtime = GenerateState.require_trainer_rollout_runtime()
        assert runtime.actors is actors
        assert runtime.dp_size == 4
    finally:
        GenerateState.set_trainer_rollout_runtime(prev_runtime)


def test_score_groups_labels_generated_video_fps(monkeypatch):
    import asyncio

    from miles.rollout import trainer_diffusion_rollout as tdr

    async def _fake_rm(args, group):
        del args
        return [0.5 for _ in group]

    monkeypatch.setattr(tdr, "batched_async_rm", _fake_rm)
    video_sample = Sample(index=0, prompt="v", generated_output=torch.zeros(3, 8, 16, 16))
    image_sample = Sample(index=1, prompt="i", generated_output=torch.zeros(3, 1, 16, 16))
    state = SimpleNamespace(train_pipeline_config_cls=H3TrainPipelineConfig, media_outputs_left=0)
    args = Namespace(
        group_rm=False,
        video_fps=24.0,
        save_debug_rollout_data=None,
        save_eval_media_dir=None,
        wandb_log_num_images=0,
    )
    asyncio.run(tdr._score_groups(args, state, [[video_sample, image_sample]], evaluation=False))
    assert video_sample.video_fps == 24.0
    assert image_sample.video_fps is None

    eval_video = Sample(index=2, prompt="ev", generated_output=torch.zeros(3, 8, 16, 16))
    asyncio.run(tdr._score_groups(args, state, [[eval_video]], evaluation=True))
    assert eval_video.video_fps == 24.0

    bad_res = Sample(index=3, prompt="bad", height=32, width=32, generated_output=torch.zeros(3, 8, 16, 16))
    with pytest.raises(ValueError, match="16x16 sample for a 32x32 request"):
        asyncio.run(tdr._score_groups(args, state, [[bad_res]], evaluation=False))


def test_dispatch_trainer_denoise_boxes_fallback_ref(monkeypatch):
    """fallback_box keeps the ObjectRef wrapped in Box so Ray does not dereference it before rollout_denoise."""
    from miles.rollout import trainer_diffusion_rollout as tdr
    from miles.rollout.sglang_diffusion_rollout import GenerateState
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
    prev_runtime = GenerateState._trainer_rollout_runtime
    try:
        GenerateState.set_trainer_rollout_runtime(
            tdr.TrainerRolloutRuntime(
                actors=[_FakeActor(0), _FakeActor(1)],
                dp_size=2,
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
            keep_media_indices=frozenset(),
            offload_after=True,
            train_pipeline_config_cls=None,
        )
        assert len(captured_calls) == 2
    finally:
        GenerateState.set_trainer_rollout_runtime(prev_runtime)


def test_decoder_hub_registry_and_batch_offload_lifecycle():
    from miles.backends.fsdp_utils.decoder_hub import (
        DecodedMedia,
        TrainerMediaDecoder,
        has_trainer_decoder,
        registered_trainer_decoders,
    )

    assert {"h3", "qwen_image", "wan2_2"} <= set(registered_trainer_decoders())
    assert has_trainer_decoder("h3") is True
    assert has_trainer_decoder("qwen_image") is True
    assert has_trainer_decoder("wan2_2") is True
    assert has_trainer_decoder("nonexistent_family") is False

    events: list[tuple] = []

    class _FakeDecoder(TrainerMediaDecoder):
        def __init__(self, args, fail_on_second: bool = False, fail_on_wake: bool = False):
            super().__init__(args)
            self.fail_on_second = fail_on_second
            self.fail_on_wake = fail_on_wake

        def load_on_cpu(self, *, need_audio: bool = False) -> None:
            events.append(("load", need_audio))

        def move_to(self, device, *, include_audio: bool = False) -> None:
            events.append(("move", str(device), include_audio))
            if self.fail_on_wake and str(device) != "cpu":
                raise RuntimeError("wake boom")

        def decode_one(self, task, final_latents, *, device, decode_audio):
            del final_latents, device
            events.append(("decode", task.sample_index, decode_audio))
            if self.fail_on_second and task.sample_index == 1:
                raise RuntimeError("boom")
            visual = torch.full((3, 2, 4, 4), 0.5, dtype=torch.float32)
            audio = torch.zeros(2, 16, dtype=torch.float32) if decode_audio else None
            return DecodedMedia(visual=visual, audio=audio, audio_sample_rate=32000 if decode_audio else None)

    uncut = torch.tensor([1.0, 0.0])
    env = DenoisingEnv(pos_cond_kwargs=CondKwargs())
    t0 = TrainerRolloutTask(
        sample_index=0,
        seed=0,
        initial_latents={"visual": torch.zeros(1)},
        uncut_sigmas={"visual": uncut},
        uncut_timesteps={"visual": uncut[:-1] * 1000.0},
        denoising_env=env,
        decode_media=True,
        decode_audio=False,
    )
    t1 = TrainerRolloutTask(
        sample_index=1,
        seed=1,
        initial_latents={"visual": torch.zeros(1)},
        uncut_sigmas={"visual": uncut},
        uncut_timesteps={"visual": uncut[:-1] * 1000.0},
        denoising_env=env,
        decode_media=True,
        decode_audio=True,
    )

    dec = _FakeDecoder(Namespace())
    out = dec.decode_batch([(t0, {}), (t1, {})], device=torch.device("cpu"), video_dtype="uint8")
    assert events == [
        ("load", True),
        ("move", "cpu", True),
        ("decode", 0, False),
        ("decode", 1, True),
        ("move", "cpu", True),
    ]
    assert out[0][0].visual.dtype == torch.uint8
    assert out[0][0].visual.shape == (3, 2, 4, 4)
    assert int(out[0][0].visual[0, 0, 0, 0]) == 127
    assert out[0][0].audio is None
    assert out[1][0].audio is not None and out[1][0].audio_sample_rate == 32000

    # Offload to CPU still runs in finally even when decode_one or move_to(device) raises.
    events.clear()
    failing = _FakeDecoder(Namespace(), fail_on_second=True)
    with pytest.raises(RuntimeError, match="boom"):
        failing.decode_batch([(t0, {}), (t1, {})], device=torch.device("cpu"), video_dtype="fp32")
    assert events[-1] == ("move", "cpu", True)

    events.clear()
    wake_failing = _FakeDecoder(Namespace(), fail_on_wake=True)
    with pytest.raises(RuntimeError, match="wake boom"):
        wake_failing.decode_batch([(t0, {}), (t1, {})], device=torch.device("meta"), video_dtype="fp32")
    assert events == [("load", True), ("move", "meta", True), ("move", "cpu", True)]


def test_qwen_image_trainer_decoder_unpack_patch_grid_and_decode(monkeypatch):
    from contextlib import contextmanager

    from miles.backends.fsdp_utils.decoder_hub.qwen_image import (
        QwenImageTrainerDecoder,
        _resolve_patch_grid,
        _unpack_qwen_image_latents,
    )

    # 2x3 patch grid -> 4x6 latent spatial dims, 16 channels -> 64 packed channels.
    raw = torch.arange(1 * 16 * 1 * 4 * 6, dtype=torch.float32).reshape(1, 16, 1, 4, 6)
    packed = raw.view(1, 16, 2, 2, 3, 2).permute(0, 2, 4, 1, 3, 5).reshape(6, 64)
    unpacked = _unpack_qwen_image_latents(packed, patch_h=2, patch_w=3)
    assert torch.equal(unpacked, raw)

    uncut = torch.tensor([1.0, 0.0])
    task_with_shapes = TrainerRolloutTask(
        sample_index=0,
        seed=0,
        initial_latents={"visual": packed},
        uncut_sigmas={"visual": uncut},
        uncut_timesteps={"visual": uncut[:-1] * 1000.0},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs(img_shapes=[[(1, 32, 48)]])),
        height=1024,
        width=1024,
    )
    assert _resolve_patch_grid(task_with_shapes, Namespace(diffusion_height=512, diffusion_width=512)) == (32, 48)

    task_fallback = TrainerRolloutTask(
        sample_index=1,
        seed=0,
        initial_latents={"visual": packed},
        uncut_sigmas={"visual": uncut},
        uncut_timesteps={"visual": uncut[:-1] * 1000.0},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
        height=512,
        width=768,
    )
    assert _resolve_patch_grid(task_fallback, Namespace(diffusion_height=256, diffusion_width=256)) == (32, 48)

    seen_latents: list[torch.Tensor] = []

    class _FakeQwenVae:
        dtype = torch.float32

        def decode(self, z: torch.Tensor, return_dict: bool = False):
            assert return_dict is False
            seen_latents.append(z.clone())
            return (torch.full((1, 3, 1, 32, 48), 0.5, dtype=torch.float32),)

    dec = QwenImageTrainerDecoder(Namespace(primary_stream="visual", diffusion_height=32, diffusion_width=48))
    dec._vae = _FakeQwenVae()
    dec._latents_mean = torch.tensor([1.0, -1.0]).view(1, 2, 1, 1, 1)
    dec._latents_std = torch.tensor([2.0, 4.0]).view(1, 2, 1, 1, 1)

    packed_2ch = torch.ones(2 * 3, 2 * 4, dtype=torch.float32)
    task_decode = TrainerRolloutTask(
        sample_index=2,
        seed=0,
        initial_latents={"visual": packed_2ch},
        uncut_sigmas={"visual": uncut},
        uncut_timesteps={"visual": uncut[:-1] * 1000.0},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs(img_shapes=[[(1, 2, 3)]])),
    )
    autocast_calls: list[tuple] = []

    @contextmanager
    def _spy_autocast(*, device_type: str, dtype: torch.dtype, enabled: bool):
        autocast_calls.append((device_type, dtype, enabled))
        yield

    monkeypatch.setattr(torch, "autocast", _spy_autocast)
    media = dec.decode_one(task_decode, {"visual": packed_2ch}, device=torch.device("cpu"), decode_audio=False)
    assert autocast_calls == [("cpu", torch.bfloat16, False)]
    assert len(seen_latents) == 1 and seen_latents[0].shape == (1, 2, 1, 4, 6)
    assert torch.allclose(seen_latents[0][0, 0], torch.full((1, 4, 6), 3.0))
    assert torch.allclose(seen_latents[0][0, 1], torch.full((1, 4, 6), 3.0))
    assert media.visual.shape == (3, 1, 32, 48)
    assert torch.allclose(media.visual, torch.full((3, 1, 32, 48), 0.75))


def test_wan2_2_trainer_decoder_denormalizes_and_clamps(monkeypatch):
    import sys
    import types

    from miles.backends.fsdp_utils.decoder_hub.wan2_2 import Wan2_2TrainerDecoder

    tiling_called = [False]
    seen_latents: list[torch.Tensor] = []

    class _FakeWanVae:
        dtype = torch.float32
        config = SimpleNamespace(z_dim=2, latents_mean=[1.0, -1.0], latents_std=[2.0, 4.0])

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args, kwargs
            return cls()

        def enable_tiling(self):
            tiling_called[0] = True

        def eval(self):
            return self

        def decode(self, z: torch.Tensor, return_dict: bool = False):
            assert return_dict is False
            seen_latents.append(z.clone())
            # Output [-1, 1] range -> should map to [0, 1] after /2 + 0.5 and clamp.
            return (torch.full((1, 3, 2, 4, 4), 0.5, dtype=torch.float32),)

    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(AutoencoderKLWan=_FakeWanVae))
    dec = Wan2_2TrainerDecoder(Namespace(primary_stream="visual", hf_checkpoint="fake-wan"))
    dec.load_on_cpu()
    assert tiling_called[0] is False

    latent_4d = torch.ones(2, 1, 2, 2, dtype=torch.float32)
    task = TrainerRolloutTask(
        sample_index=0,
        seed=0,
        initial_latents={"visual": latent_4d},
        uncut_sigmas={"visual": torch.tensor([1.0, 0.0])},
        uncut_timesteps={"visual": torch.tensor([1000.0])},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
    )
    media = dec.decode_one(task, {"visual": latent_4d}, device=torch.device("cpu"), decode_audio=False)
    assert len(seen_latents) == 1 and seen_latents[0].shape == (1, 2, 1, 2, 2)
    assert torch.allclose(seen_latents[0][0, 0], torch.full((1, 2, 2), 3.0))
    assert torch.allclose(seen_latents[0][0, 1], torch.full((1, 2, 2), 3.0))
    assert media.visual.shape == (3, 2, 4, 4)
    assert torch.allclose(media.visual, torch.full((3, 2, 4, 4), 0.75))


def test_h3_trainer_decoder_honors_diffusion_quality(monkeypatch):
    from contextlib import contextmanager

    from sglang.multimodal_gen.runtime.models.vaes import fast_path_gate

    from miles.backends.fsdp_utils.decoder_hub.h3 import H3TrainerDecoder

    recorded_fast_path: list[bool] = []

    @contextmanager
    def _spy_fast_path(vae, enabled: bool, *, high: bool = False):
        del vae, high
        recorded_fast_path.append(enabled)
        yield

    monkeypatch.setattr(fast_path_gate, "use_vae_fast_path", _spy_fast_path)

    class _FakeProcessor:
        def revert_tensor(self, decoded, runtime_owned: bool = True):
            del runtime_owned
            return decoded

    class _FakeVideoVae:
        processor = _FakeProcessor()

        def decode_base(self, z):
            del z
            return torch.zeros(1, 3, 2, 32, 32, dtype=torch.float32)

    for quality, expected in (("exact", False), ("lossless", True)):
        dec = H3TrainerDecoder(Namespace(diffusion_quality=quality))
        dec._video_vae = _FakeVideoVae()
        dec._video_arch = SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24)
        visual_rows = torch.zeros(1, 96, dtype=torch.float32)
        out = dec._decode_video(visual_rows, target_height=32, target_width=32, device=torch.device("cpu"))
        assert out.shape == (3, 2, 32, 32)
        assert recorded_fast_path[-1] is expected

    # Audio trim matches SGLang's round(num_frames / fps * sample_rate) when trim_audio_to_video=True.
    class _FakeAudioVae:
        sample_rate = 32000

        def decode(self, z):
            del z
            return torch.zeros(2, 1, 165600, dtype=torch.float32)

    audio_rows = torch.zeros(4, 64, dtype=torch.float32)
    dec_trim = H3TrainerDecoder(Namespace(diffusion_quality="exact", video_fps=24))
    dec_trim._audio_vae = _FakeAudioVae()
    dec_trim._audio_arch = SimpleNamespace(latents_mean=[0.0] * 64, latents_std=[1.0] * 64)
    dec_trim._trim_audio_to_video = True
    trimmed, sr = dec_trim._decode_audio(audio_rows, device=torch.device("cpu"), num_frames=124)
    assert sr == 32000 and trimmed.shape == (2, 165333)
    dec_trim._trim_audio_to_video = False
    untrimmed, _ = dec_trim._decode_audio(audio_rows, device=torch.device("cpu"), num_frames=124)
    assert untrimmed.shape == (2, 165600)


def test_actor_rollout_denoise_barriers_even_when_decode_raises(monkeypatch):
    from miles.backends.fsdp_utils import actor as actor_mod

    barriers: list[str] = []
    monkeypatch.setattr(actor_mod.dist, "barrier", lambda group=None: barriers.append("barrier"))
    monkeypatch.setattr(actor_mod, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(actor_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(actor_mod.ray, "get", lambda x: x)
    monkeypatch.setattr(
        actor_mod,
        "run_trainer_rollout_denoise",
        lambda **kwargs: ([TrainerRolloutResult(sample_index=0)], {0: {"visual": torch.zeros(1)}}),
    )

    actor = object.__new__(actor_mod.FSDPTrainRayActor)
    actor.parallel_state = SimpleNamespace(dp_rank=0, sp_rank=0)
    actor.args = Namespace(use_output_store=False, rollout_weights="actor", offload_train=False)
    actor.ema_optimizer = None
    actor.models = {}
    actor.train_pipeline_config = None
    actor.sde_backends = {}
    actor._wake_up_for_rollout = lambda: None
    actor._sleep_after_rollout = lambda: None

    def _boom(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("decode failed on rank 0")

    actor._decode_trainer_rollout_batch = _boom
    task = TrainerRolloutTask(
        sample_index=0,
        seed=0,
        initial_latents={"visual": torch.zeros(1)},
        uncut_sigmas={"visual": torch.tensor([1.0, 0.0])},
        uncut_timesteps={"visual": torch.tensor([1000.0])},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
        decode_media=True,
    )
    with pytest.raises(RuntimeError, match="decode failed on rank 0"):
        actor.rollout_denoise([[task]], SimpleNamespace(inner=task), offload_after=False)
    assert barriers == ["barrier"]


def test_actor_rollout_offload_after_and_ema_lifecycle(monkeypatch):
    """offload_after=False keeps DiT, EMA, and the CUDA cache pool warm across waves and into train()."""
    from contextlib import nullcontext

    from miles.backends.fsdp_utils import actor as actor_mod
    from miles.backends.fsdp_utils import decoder_hub as decoder_hub_mod

    events: list[tuple] = []
    monkeypatch.setattr(actor_mod.dist, "barrier", lambda group=None: events.append(("barrier",)))
    monkeypatch.setattr(actor_mod, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(actor_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(actor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(actor_mod.ray, "get", lambda x: x)
    monkeypatch.setattr(actor_mod, "print_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr(actor_mod, "move_model", lambda _m, dev: events.append(("move_model", dev)))
    monkeypatch.setattr(
        actor_mod,
        "move_optimizer",
        lambda opt, dev: events.append(("move_opt", opt.name, dev)),
    )
    monkeypatch.setattr(
        actor_mod,
        "clear_memory",
        lambda *, collect_garbage=True, **_kw: events.append(("actor_clear_memory", collect_garbage)),
    )
    monkeypatch.setattr(
        decoder_hub_mod,
        "clear_memory",
        lambda *, collect_garbage=True, **_kw: events.append(("decoder_clear_memory", collect_garbage)),
    )

    def _fake_denoise(**_kw):
        events.append(("denoise",))
        return [TrainerRolloutResult(sample_index=0)], {0: {"visual": torch.zeros(1)}}

    monkeypatch.setattr(actor_mod, "run_trainer_rollout_denoise", _fake_denoise)

    class _FakeDecoder(decoder_hub_mod.TrainerMediaDecoder):
        def load_on_cpu(self, *, need_audio: bool = False) -> None:
            del need_audio

        def move_to(self, device, *, include_audio: bool = False) -> None:
            del include_audio
            events.append(("vae_move", torch.device(device).type))

        def decode_one(self, task, final_latents, *, device, decode_audio: bool):
            del task, final_latents, device, decode_audio
            return decoder_hub_mod.DecodedMedia(visual=torch.zeros(3, 1, 2, 2))

    class _FakeOpt:
        def __init__(self, name: str):
            self.name = name

        def zero_grad(self, set_to_none: bool = True):
            del set_to_none

        def use_weights(self, _model):
            return nullcontext()

    actor = object.__new__(actor_mod.FSDPTrainRayActor)
    actor.parallel_state = SimpleNamespace(dp_rank=0, sp_rank=0)
    actor.args = Namespace(
        use_output_store=False,
        rollout_weights="ema",
        offload_train=True,
        fsdp_cpu_offload=False,
        rollout_video_dtype="fp32",
    )
    actor.model = object()
    actor.models = {}
    actor.actor_models_to_sleep = [actor.model]
    actor.frozen_models_to_sleep = []
    actor.frozen_parameter_host_copies_by_model = {}
    actor.optimizer = _FakeOpt("adam")
    actor.ema_optimizer = _FakeOpt("ema")
    actor.train_pipeline_config = None
    actor.sde_backends = {}
    actor._actor_weights_on_gpu = False
    actor._ema_on_gpu = False
    actor._train_state_on_gpu = False
    actor._trainer_decoder = _FakeDecoder(actor.args)

    task = TrainerRolloutTask(
        sample_index=0,
        seed=0,
        initial_latents={"visual": torch.zeros(1)},
        uncut_sigmas={"visual": torch.tensor([1.0, 0.0])},
        uncut_timesteps={"visual": torch.tensor([1000.0])},
        denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
        decode_media=True,
    )

    # Wave 0 (offload_after=False): wakes DiT + EMA, keeps both and CUDA cache warm across VAE decode.
    actor.rollout_denoise([[task]], SimpleNamespace(inner=task), offload_after=False)
    assert events == [
        ("move_model", "cuda"),
        ("move_opt", "ema", "cuda"),
        ("barrier",),
        ("denoise",),
        ("vae_move", "cuda"),
        ("vae_move", "cpu"),
        ("barrier",),
    ]
    assert (actor._actor_weights_on_gpu, actor._ema_on_gpu, actor._train_state_on_gpu) == (True, True, False)

    # Wave 1 (offload_after=False): already resident -> zero weight/EMA moves and zero clear_memory calls.
    events.clear()
    actor.rollout_denoise([[task]], SimpleNamespace(inner=task), offload_after=False)
    assert events == [
        ("denoise",),
        ("vae_move", "cuda"),
        ("vae_move", "cpu"),
        ("barrier",),
    ]

    # train()'s wake_up() skips both DiT and already-resident EMA, waking only the optimizer.
    events.clear()
    actor.wake_up()
    assert events == [
        ("move_opt", "adam", "cuda"),
        ("barrier",),
    ]
    assert (actor._actor_weights_on_gpu, actor._ema_on_gpu, actor._train_state_on_gpu) == (True, True, True)

    # Direct sleep() offloads DiT, optimizer, and EMA cleanly.
    events.clear()
    actor.sleep()
    assert events == [
        ("move_model", "cpu"),
        ("move_opt", "adam", "cpu"),
        ("move_opt", "ema", "cpu"),
        ("actor_clear_memory", True),
        ("barrier",),
    ]
    assert (actor._actor_weights_on_gpu, actor._ema_on_gpu, actor._train_state_on_gpu) == (False, False, False)

    # offload_after=True sleeps DiT + EMA before VAE decode and clears CUDA cache after VAE decode.
    events.clear()
    actor.rollout_denoise([[task]], SimpleNamespace(inner=task), offload_after=True)
    assert events == [
        ("move_model", "cuda"),
        ("move_opt", "ema", "cuda"),
        ("barrier",),
        ("denoise",),
        ("move_model", "cpu"),
        ("move_opt", "ema", "cpu"),
        ("actor_clear_memory", True),
        ("barrier",),
        ("vae_move", "cuda"),
        ("vae_move", "cpu"),
        ("decoder_clear_memory", True),
        ("barrier",),
    ]
    assert (actor._actor_weights_on_gpu, actor._ema_on_gpu, actor._train_state_on_gpu) == (False, False, False)


def test_eval_rollout_async_and_store_cleanup(monkeypatch):
    import asyncio

    from miles.rollout import trainer_diffusion_rollout as tdr
    from miles.rollout.sglang_diffusion_rollout import GenerateState
    from miles.utils.eval_config import EvalDatasetConfig

    events: list[tuple] = []
    deleted_refs: list[object] = []

    class _FakeDataset:
        def __init__(self, **kwargs):
            del kwargs
            self.samples = [Sample(prompt="eval prompt 0")]

    class _FakeStore:
        def delete_many(self, refs):
            deleted_refs.extend(refs)

    class _FakeState:
        def __init__(self):
            self.train_pipeline_config_cls = None
            self.output_store = _FakeStore()

        def reset(self):
            events.append(("reset",))

    async def _fake_encode_group(args, group, encode_params, *, evaluation: bool):
        del args, encode_params
        assert evaluation is True
        group[0].rollout_store_ref = SimpleNamespace(key=f"eval_key_{group[0].index}")
        group[0].denoising_env = DenoisingEnv(pos_cond_kwargs=CondKwargs())
        return group, [(group[0], None, None, None)]

    def _fake_dispatch(args, controls, *, evaluation, keep_media_indices, offload_after, train_pipeline_config_cls):
        del args, train_pipeline_config_cls
        events.append(("dispatch", evaluation, sorted(keep_media_indices), offload_after, len(controls)))
        if fail_dispatch[0]:
            raise RuntimeError("denoise boom")
        for sample, *_ in controls:
            sample.generated_output = torch.zeros(3, 1, 4, 4)

    async def _fake_score(args, state, groups, *, evaluation: bool):
        del args, state
        assert evaluation is True
        for group in groups:
            for sample in group:
                sample.reward = {"dover": 0.75}

    fail_dispatch = [False]
    fake_state = _FakeState()

    class _FakeGenerateState:
        require_trainer_rollout_runtime = staticmethod(GenerateState.require_trainer_rollout_runtime)

        def __new__(cls, args):
            del args
            return fake_state

    monkeypatch.setattr(tdr, "GenerateState", _FakeGenerateState)
    monkeypatch.setattr(tdr, "DiffusionDataset", _FakeDataset)
    monkeypatch.setattr(tdr, "_build_encode_only_sampling_params", lambda args, *, evaluation: {"eval": evaluation})
    monkeypatch.setattr(tdr, "_encode_group_via_sglang", _fake_encode_group)
    monkeypatch.setattr(tdr, "_dispatch_trainer_denoise", _fake_dispatch)
    monkeypatch.setattr(tdr, "_score_groups", _fake_score)
    monkeypatch.setattr(tdr, "EVAL_PROMPT_DATASET", {})

    args = Namespace(
        group_rm=False,
        hf_checkpoint="fake-ckpt",
        rollout_seed=42,
        offload_rollout=True,
        use_output_store=True,
        eval_reward_key="dover",
        eval_datasets=[EvalDatasetConfig(name="ds0", path="/tmp/ds0.jsonl", n_samples_per_eval_prompt=2)],
    )
    prev_runtime = GenerateState._trainer_rollout_runtime
    try:
        GenerateState.set_trainer_rollout_runtime(
            tdr.TrainerRolloutRuntime(
                actors=[object()],
                dp_size=1,
                offload_engines=lambda: events.append(("offload",)),
                onload_engines=lambda: events.append(("onload",)),
            )
        )
        out = asyncio.run(tdr.eval_rollout_async(args, rollout_id=0))
        assert out.data["ds0"]["rewards"] == [0.75, 0.75]
        assert len(out.data["ds0"]["samples"]) == 2
        assert [s.seed for s in out.data["ds0"]["samples"]] == [42, 43]
        assert all(s.denoising_env is None and s.rollout_store_ref is None for s in out.data["ds0"]["samples"])
        assert [r.key for r in deleted_refs] == ["eval_key_0", "eval_key_1"]
        assert events == [("onload",), ("offload",), ("dispatch", True, [0, 1], True, 2), ("reset",)]

        # Output-store refs are still deleted in finally when trainer denoise raises.
        deleted_refs.clear()
        fail_dispatch[0] = True
        with pytest.raises(RuntimeError, match="denoise boom"):
            asyncio.run(tdr.eval_rollout_async(args, rollout_id=1))
        assert [r.key for r in deleted_refs] == ["eval_key_0", "eval_key_1"]
    finally:
        GenerateState.set_trainer_rollout_runtime(prev_runtime)


def test_needs_decoded_audio_routing_and_inline_media_release(monkeypatch):
    from miles.rollout import rm_hub
    from miles.rollout import trainer_diffusion_rollout as tdr
    from miles.rollout.sglang_diffusion_rollout import GenerateState
    from miles.rollout.trainer_diffusion_rollout import (
        _needs_decoded_audio,
        _release_inline_generated_outputs,
        _sample_needs_decoded_media,
    )
    from miles.utils.types import DiTTrajectory, Sample

    # rm_may_require_audio derives media needs directly from built-in reward actors (including newly added RMs).
    assert rm_hub.rm_may_require_audio("none") is False
    assert rm_hub.rm_may_require_audio("pickscore") is False
    assert rm_hub.rm_may_require_audio("videoalign") is False
    assert rm_hub.rm_may_require_audio("clap") is True
    assert rm_hub.rm_may_require_audio("audiobox") is True
    assert rm_hub.rm_may_require_audio("desync") is True
    assert rm_hub.rm_may_require_audio("imagebind") is True
    assert rm_hub.rm_may_require_audio("custom_api") is True

    # Configured custom_api actor reads actor_cls.required_media instead of over-decoding audio.
    class _VisualOnlyApiActor:
        required_media = frozenset({"visual"})

    monkeypatch.setattr(rm_hub, "load_function", lambda path: _VisualOnlyApiActor)
    visual_api_args = Namespace(_custom_api_rm_config=SimpleNamespace(actor_class="fake.VisualApiActor"))
    assert rm_hub.rm_may_require_audio("custom_api", args=visual_api_args) is False

    h3_pickscore = Namespace(
        forward_extra_streams=["audio"],
        rm_type="pickscore",
        reward_weights_by_stream_view={"joint": {"pickscore": 1.0}},
        custom_rm_path=None,
    )
    assert _needs_decoded_audio(h3_pickscore, evaluation=False, decode_media=True, log_media=False) is False
    assert _needs_decoded_audio(h3_pickscore, evaluation=False, decode_media=True, log_media=True) is True
    assert _needs_decoded_audio(h3_pickscore, evaluation=True, decode_media=True, log_media=False) is True

    # Per-sample metadata rm_type override takes precedence over args.rm_type.
    clap_sample = Sample(prompt="p", metadata={"rm_type": "clap"})
    assert _needs_decoded_audio(h3_pickscore, evaluation=False, decode_media=True, log_media=False, sample=clap_sample)
    api_sample = Sample(prompt="p", metadata={"rm_type": "custom_api"})
    assert _needs_decoded_audio(h3_pickscore, evaluation=False, decode_media=True, log_media=False, sample=api_sample)
    none_args = Namespace(
        forward_extra_streams=["audio"],
        rm_type="none",
        reward_weights_by_stream_view={"joint": {"none": 1.0}},
        custom_rm_path=None,
    )
    assert _sample_needs_decoded_media(none_args, clap_sample, evaluation=False) is True
    assert _sample_needs_decoded_media(none_args, Sample(prompt="p"), evaluation=False) is False

    # Per-sample decode_media in _dispatch_trainer_denoise only enables decode on the sample whose RM needs it.
    dispatched_tasks: list[TrainerRolloutTask] = []

    class _RecordingActor:
        def __init__(self):
            self.rollout_denoise = SimpleNamespace(remote=self._remote)

        def _remote(self, shard_refs, fallback_box, *, offload_after):
            del fallback_box, offload_after
            dispatched_tasks.extend(shard_refs[0])
            return [TrainerRolloutResult(sample_index=t.sample_index) for t in shard_refs[0]]

    monkeypatch.setattr(tdr.ray, "put", lambda obj: obj)
    monkeypatch.setattr(tdr.ray, "get", lambda ref: ref)
    prev_runtime = GenerateState._trainer_rollout_runtime
    try:
        GenerateState.set_trainer_rollout_runtime(
            tdr.TrainerRolloutRuntime(
                actors=[_RecordingActor()],
                dp_size=1,
                offload_engines=lambda: None,
                onload_engines=lambda: None,
            )
        )
        s0 = Sample(
            index=0,
            seed=1,
            prompt="override",
            metadata={"rm_type": "clap"},
            denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
            dit_trajectory=DiTTrajectory(
                latents=torch.zeros(1, 4),
                uncut_sigmas=torch.tensor([1.0, 0.0]),
                uncut_timesteps=torch.tensor([1000.0]),
            ),
            extra_streams={
                "audio": SimpleNamespace(
                    dit_trajectory=DiTTrajectory(
                        latents=torch.zeros(1, 2),
                        uncut_sigmas=torch.tensor([1.0, 0.0]),
                        uncut_timesteps=torch.tensor([1000.0]),
                    )
                )
            },
        )
        s1 = Sample(
            index=1,
            seed=2,
            prompt="plain",
            denoising_env=DenoisingEnv(pos_cond_kwargs=CondKwargs()),
            dit_trajectory=DiTTrajectory(
                latents=torch.zeros(1, 4),
                uncut_sigmas=torch.tensor([1.0, 0.0]),
                uncut_timesteps=torch.tensor([1000.0]),
            ),
            extra_streams={
                "audio": SimpleNamespace(
                    dit_trajectory=DiTTrajectory(
                        latents=torch.zeros(1, 2),
                        uncut_sigmas=torch.tensor([1.0, 0.0]),
                        uncut_timesteps=torch.tensor([1000.0]),
                    )
                )
            },
        )
        dispatch_args = Namespace(
            primary_stream="visual",
            forward_extra_streams=["audio"],
            use_output_store=False,
            diffusion_height=32,
            diffusion_width=32,
            diffusion_output_num_frames=8,
            rm_type="none",
            reward_weights_by_stream_view={"joint": {"none": 1.0}},
            custom_rm_path=None,
        )
        tdr._dispatch_trainer_denoise(
            dispatch_args,
            [(s0, None, None, None), (s1, None, None, None)],
            evaluation=False,
            keep_media_indices=frozenset(),
            offload_after=True,
            train_pipeline_config_cls=None,
        )
        by_idx = {t.sample_index: t for t in dispatched_tasks}
        assert by_idx[0].decode_media is True and by_idx[0].decode_audio is True
        assert by_idx[1].decode_media is False and by_idx[1].decode_audio is False
    finally:
        GenerateState.set_trainer_rollout_runtime(prev_runtime)

    h3_clap = Namespace(
        forward_extra_streams=["audio"],
        rm_type="clap",
        reward_weights_by_stream_view={"joint": {"clap": 1.0}},
        custom_rm_path=None,
    )
    assert _needs_decoded_audio(h3_clap, evaluation=False, decode_media=True, log_media=False) is True

    # Weighted and per-stream-view --rm-type expressions route audio decoding accurately.
    h3_weighted_av = Namespace(
        forward_extra_streams=["audio"],
        rm_type="0.5*dover+0.5*audiobox",
        custom_rm_path=None,
        reward_weights_by_stream_view={"joint": {"dover": 0.5, "audiobox": 0.5}},
    )
    assert _needs_decoded_audio(h3_weighted_av, evaluation=False, decode_media=True, log_media=False) is True
    h3_weighted_visual = Namespace(
        forward_extra_streams=["audio"],
        rm_type="0.5*dover+0.5*pickscore",
        custom_rm_path=None,
        reward_weights_by_stream_view={"joint": {"dover": 0.5, "pickscore": 0.5}},
    )
    assert _needs_decoded_audio(h3_weighted_visual, evaluation=False, decode_media=True, log_media=False) is False
    h3_per_view = Namespace(
        forward_extra_streams=["audio"],
        rm_type="visual=dover,audio=0.7*clap+0.3*audiobox",
        custom_rm_path=None,
        reward_weights_by_stream_view={"visual": {"dover": 1.0}, "audio": {"clap": 0.7, "audiobox": 0.3}},
    )
    assert _needs_decoded_audio(h3_per_view, evaluation=False, decode_media=True, log_media=False) is True
    h3_per_view_none = Namespace(
        forward_extra_streams=["audio"],
        rm_type="visual=none,audio=none",
        custom_rm_path=None,
        reward_weights_by_stream_view={"visual": {"none": 1.0}, "audio": {"none": 1.0}},
    )
    assert _sample_needs_decoded_media(h3_per_view_none, Sample(prompt="p"), evaluation=False) is False
    assert _sample_needs_decoded_media(h3_per_view_none, None, evaluation=False) is False

    h3_custom = Namespace(
        forward_extra_streams=["audio"],
        rm_type="none",
        reward_weights_by_stream_view={"joint": {"none": 1.0}},
        custom_rm_path="my.rm",
    )
    assert _needs_decoded_audio(h3_custom, evaluation=False, decode_media=True, log_media=False) is True

    qwen = Namespace(
        forward_extra_streams=[],
        rm_type="pickscore",
        reward_weights_by_stream_view={"joint": {"pickscore": 1.0}},
        custom_rm_path=None,
    )
    assert _needs_decoded_audio(qwen, evaluation=True, decode_media=True, log_media=True) is False

    # Inline decoded media tensors are freed beyond keep_media_indices unless debug dump is enabled.
    samples = [
        Sample(index=i, prompt=f"p{i}", generated_output=torch.zeros(3, 1, 4, 4), generated_audio=torch.zeros(2, 8))
        for i in range(3)
    ]
    _release_inline_generated_outputs(
        Namespace(save_debug_rollout_data=None),
        samples,
        keep_media_indices=frozenset({0}),
    )
    assert samples[0].generated_output is not None and samples[0].generated_audio is not None
    assert samples[1].generated_output is None and samples[1].generated_audio is None
    assert samples[2].generated_output is None and samples[2].generated_audio is None

    # Debug rollout dump preserves all inline tensors.
    debug_sample = Sample(
        index=0, prompt="d", generated_output=torch.zeros(3, 1, 4, 4), generated_audio=torch.zeros(2, 8)
    )
    _release_inline_generated_outputs(
        Namespace(save_debug_rollout_data="/tmp/dbg_{rollout_id}.pt"),
        [debug_sample],
        keep_media_indices=frozenset(),
    )
    assert debug_sample.generated_output is not None and debug_sample.generated_audio is not None


def test_generate_rollout_wave_pipeline_overlaps_rm_and_bounds_inflight(monkeypatch):
    """Wave i+1 denoising starts while wave i RM is still running, and wave i+1 RM waits for wave i RM."""
    import asyncio
    import threading

    from miles.rollout import trainer_diffusion_rollout as tdr
    from miles.rollout.sglang_diffusion_rollout import GenerateState

    events: list[tuple] = []
    dispatched_modes: list[tuple[int, bool, list[int]]] = []
    score_concurrency_flags: list[bool] = []
    wave0_rm_started = threading.Event()
    allow_wave0_rm_finish: asyncio.Event | None = None

    class _FakeState:
        def __init__(self):
            self.train_pipeline_config_cls = None
            self.media_outputs_left = 0

        def reset(self):
            events.append(("reset",))

    async def _fake_encode_group(args, group, encode_params, *, evaluation: bool):
        del args, encode_params, evaluation
        return group, [(s, None, None, None) for s in group]

    def _fake_dispatch(args, controls, *, evaluation, keep_media_indices, offload_after, train_pipeline_config_cls):
        del args, evaluation, train_pipeline_config_cls
        sample_ids = [s.index for s, *_ in controls]
        wave_id = sample_ids[0] // 4
        dispatched_modes.append((wave_id, offload_after, sorted(keep_media_indices)))
        events.append(("denoise_start", wave_id))
        if wave_id == 1:
            # Wave 0 RM must already be in flight while Wave 1 denoises (proves overlap).
            assert wave0_rm_started.wait(timeout=2.0), "Wave 0 RM did not start before Wave 1 denoise"
            events.append(("wave1_saw_wave0_rm_inflight",))
        for sample, *_ in controls:
            sample.generated_output = torch.zeros(3, 1, 4, 4)
        events.append(("denoise_end", wave_id))

    async def _fake_score(args, state, groups, *, evaluation: bool, keep_media_indices=frozenset(), concurrent=False):
        del state, evaluation
        score_concurrency_flags.append(concurrent)
        wave_id = groups[0][0].index // 4
        events.append(("rm_start", wave_id))
        if wave_id == 0:
            wave0_rm_started.set()
            assert allow_wave0_rm_finish is not None
            await allow_wave0_rm_finish.wait()
        for group in groups:
            for sample in group:
                sample.reward = float(sample.index)
            tdr._release_inline_generated_outputs(args, group, keep_media_indices=keep_media_indices)
        events.append(("rm_end", wave_id))

    async def _run():
        nonlocal allow_wave0_rm_finish
        allow_wave0_rm_finish = asyncio.Event()

        def _data_source(n_groups: int):
            groups = []
            idx = 0
            for g in range(n_groups):
                groups.append([Sample(index=idx + j, group_index=g, prompt=f"p{g}") for j in range(2)])
                idx += 2
            return groups

        async def _release_wave0_once_wave1_denoise_ends():
            while ("denoise_end", 1) not in events:
                await asyncio.sleep(0.005)
            allow_wave0_rm_finish.set()

        releaser = asyncio.create_task(_release_wave0_once_wave1_denoise_ends())
        try:
            out = await tdr.generate_rollout_async(args, rollout_id=0, data_source=_data_source)
        finally:
            await releaser
        return out

    fake_state = _FakeState()

    class _FakeGenerateState:
        require_trainer_rollout_runtime = staticmethod(GenerateState.require_trainer_rollout_runtime)

        def __new__(cls, _args):
            return fake_state

    monkeypatch.setattr(tdr, "GenerateState", _FakeGenerateState)
    monkeypatch.setattr(tdr, "logs_rollout_media", lambda _args, _rid: True)
    monkeypatch.setattr(tdr, "compute_trainer_configs", lambda _args: [SimpleNamespace(role="actor")])
    monkeypatch.setattr(tdr, "_build_encode_only_sampling_params", lambda _args, *, evaluation: {})
    monkeypatch.setattr(tdr, "_encode_group_via_sglang", _fake_encode_group)
    monkeypatch.setattr(tdr, "_dispatch_trainer_denoise", _fake_dispatch)
    monkeypatch.setattr(tdr, "_score_groups", _fake_score)

    args = Namespace(
        rollout_global_dataset=True,
        wandb_log_num_images=3,
        dynamic_sampling_filter_path=None,
        rollout_batch_size=6,
        over_sampling_batch_size=6,
        n_samples_per_prompt=2,
        rollout_trainer_wave_groups=2,
        offload_rollout=False,
        rm_type="pickscore",
        reward_weights_by_stream_view={"joint": {"pickscore": 1.0}},
        custom_rm_path=None,
        save_debug_rollout_data=None,
        rollout_sample_filter_path=None,
    )
    prev_runtime = GenerateState._trainer_rollout_runtime
    try:
        GenerateState.set_trainer_rollout_runtime(
            tdr.TrainerRolloutRuntime(
                actors=[object()],
                dp_size=1,
                offload_engines=lambda: None,
                onload_engines=lambda: None,
            )
        )
        out = asyncio.run(_run())
    finally:
        GenerateState.set_trainer_rollout_runtime(prev_runtime)

    # 3 waves of 2 groups: every wave keeps DiT and CUDA cache resident straight into train().
    assert dispatched_modes == [
        (0, False, [0, 1, 2]),
        (1, False, [0, 1, 2]),
        (2, False, [0, 1, 2]),
    ]
    assert score_concurrency_flags == [True, True, True]
    assert ("wave1_saw_wave0_rm_inflight",) in events
    # Back-pressure: Wave 0 RM completes before Wave 1 RM starts.
    assert events.index(("rm_end", 0)) < events.index(("rm_start", 1))
    assert events.index(("denoise_start", 1)) < events.index(("rm_end", 0))
    # Deterministic kept media indices (0, 1, 2) regardless of overlap.
    flat_samples = [s for g in out.samples for s in g]
    assert [s.index for s in flat_samples] == list(range(12))
    assert [s.index for s in flat_samples if s.generated_output is not None] == [0, 1, 2]
    assert fake_state.media_outputs_left == 0

    # Offload decision: single-wave rounds sleep on decode/colocated RM;
    # multi-wave rounds sleep on the last wave only when dynamic_filter or multiple train groups exist.
    assert (
        tdr._should_offload_after_wave(
            is_last_wave=True,
            has_multiple_waves=False,
            must_sleep_after_round=False,
            must_offload_single_wave=True,
        )
        is True
    )
    assert (
        tdr._should_offload_after_wave(
            is_last_wave=True,
            has_multiple_waves=True,
            must_sleep_after_round=True,
            must_offload_single_wave=True,
        )
        is True
    )
    assert (
        tdr._should_offload_after_wave(
            is_last_wave=False,
            has_multiple_waves=True,
            must_sleep_after_round=True,
            must_offload_single_wave=True,
        )
        is False
    )
    assert (
        tdr._should_offload_after_wave(
            is_last_wave=True,
            has_multiple_waves=True,
            must_sleep_after_round=False,
            must_offload_single_wave=True,
        )
        is False
    )


@pytest.mark.parametrize("wave_groups", [None, 4, 8])
def test_generate_rollout_single_wave_offloads_and_scores_sequentially(monkeypatch, wave_groups):
    """Both unset --rollout-trainer-wave-groups and wave_groups >= rollout_batch_size keep single-wave semantics."""
    import asyncio

    from miles.rollout import trainer_diffusion_rollout as tdr
    from miles.rollout.sglang_diffusion_rollout import GenerateState

    class _FakeState:
        def __init__(self):
            self.train_pipeline_config_cls = None
            self.media_outputs_left = 0

        def reset(self):
            pass

    async def _fake_encode_group(args, group, encode_params, *, evaluation: bool):
        del args, encode_params, evaluation
        return group, [(s, None, None, None) for s in group]

    dispatched: list[tuple[bool, int]] = []
    score_calls: list[tuple[bool, int]] = []

    def _fake_dispatch(args, controls, *, evaluation, keep_media_indices, offload_after, train_pipeline_config_cls):
        del args, evaluation, keep_media_indices, train_pipeline_config_cls
        dispatched.append((offload_after, len(controls)))

    async def _fake_score(args, state, groups, *, evaluation: bool, keep_media_indices=frozenset(), concurrent=False):
        del args, state, evaluation, keep_media_indices
        score_calls.append((concurrent, len(groups)))
        for group in groups:
            for sample in group:
                sample.reward = 1.0

    fake_state = _FakeState()

    class _FakeGenerateState:
        require_trainer_rollout_runtime = staticmethod(GenerateState.require_trainer_rollout_runtime)

        def __new__(cls, _args):
            return fake_state

    monkeypatch.setattr(tdr, "GenerateState", _FakeGenerateState)
    monkeypatch.setattr(tdr, "logs_rollout_media", lambda _args, _rid: False)
    monkeypatch.setattr(tdr, "compute_trainer_configs", lambda _args: [SimpleNamespace(role="actor")])
    monkeypatch.setattr(tdr, "_build_encode_only_sampling_params", lambda _args, *, evaluation: {})
    monkeypatch.setattr(tdr, "_encode_group_via_sglang", _fake_encode_group)
    monkeypatch.setattr(tdr, "_dispatch_trainer_denoise", _fake_dispatch)
    monkeypatch.setattr(tdr, "_score_groups", _fake_score)

    args = Namespace(
        rollout_global_dataset=True,
        wandb_log_num_images=0,
        dynamic_sampling_filter_path=None,
        rollout_batch_size=4,
        over_sampling_batch_size=4,
        n_samples_per_prompt=2,
        rollout_trainer_wave_groups=wave_groups,
        offload_rollout=False,
        rm_type="pickscore",
        reward_weights_by_stream_view={"joint": {"pickscore": 1.0}},
        custom_rm_path=None,
        save_debug_rollout_data=None,
        rollout_sample_filter_path=None,
    )

    def _data_source(n_groups: int):
        return [[Sample(index=g * 2 + j, group_index=g, prompt=f"p{g}") for j in range(2)] for g in range(n_groups)]

    prev_runtime = GenerateState._trainer_rollout_runtime
    try:
        GenerateState.set_trainer_rollout_runtime(
            tdr.TrainerRolloutRuntime(
                actors=[object()],
                dp_size=1,
                offload_engines=lambda: None,
                onload_engines=lambda: None,
            )
        )
        out = asyncio.run(tdr.generate_rollout_async(args, rollout_id=0, data_source=_data_source))
    finally:
        GenerateState.set_trainer_rollout_runtime(prev_runtime)

    assert len(out.samples) == 4
    assert dispatched == [(True, 8)]
    assert score_calls == [(False, 4)]


def test_generate_rollout_wave_pipeline_propagates_rm_error_and_cancels_inflight_rm(monkeypatch):
    """Background RM errors propagate on back-pressure drain before Wave i+2; denoise errors cancel & drain RM."""
    import asyncio

    from miles.rollout import trainer_diffusion_rollout as tdr
    from miles.rollout.sglang_diffusion_rollout import GenerateState

    class _FakeState:
        def __init__(self):
            self.train_pipeline_config_cls = None
            self.media_outputs_left = 0

        def reset(self):
            pass

    async def _fake_encode_group(args, group, encode_params, *, evaluation: bool):
        del args, encode_params, evaluation
        return group, [(s, None, None, None) for s in group]

    def _data_source(n_groups: int):
        return [[Sample(index=g, group_index=g, prompt=f"p{g}")] for g in range(n_groups)]

    base_args = Namespace(
        rollout_global_dataset=True,
        wandb_log_num_images=0,
        dynamic_sampling_filter_path=None,
        rollout_batch_size=3,
        over_sampling_batch_size=3,
        n_samples_per_prompt=1,
        rollout_trainer_wave_groups=1,
        offload_rollout=False,
        rm_type="pickscore",
        reward_weights_by_stream_view={"joint": {"pickscore": 1.0}},
        custom_rm_path=None,
        save_debug_rollout_data=None,
        rollout_sample_filter_path=None,
    )

    class _FakeGenerateState:
        require_trainer_rollout_runtime = staticmethod(GenerateState.require_trainer_rollout_runtime)

        def __new__(cls, _args):
            return _FakeState()

    monkeypatch.setattr(tdr, "GenerateState", _FakeGenerateState)
    monkeypatch.setattr(tdr, "logs_rollout_media", lambda _args, _rid: False)
    monkeypatch.setattr(tdr, "compute_trainer_configs", lambda _args: [SimpleNamespace(role="actor")])
    monkeypatch.setattr(tdr, "_build_encode_only_sampling_params", lambda _args, *, evaluation: {})
    monkeypatch.setattr(tdr, "_encode_group_via_sglang", _fake_encode_group)

    prev_runtime = GenerateState._trainer_rollout_runtime
    try:
        GenerateState.set_trainer_rollout_runtime(
            tdr.TrainerRolloutRuntime(
                actors=[object()],
                dp_size=1,
                offload_engines=lambda: None,
                onload_engines=lambda: None,
            )
        )

        # Case 1: Wave 0 RM fails -> error propagates on back-pressure drain after Wave 1 denoise, stopping Wave 2.
        seen_waves: list[int] = []

        def _dispatch_ok(args, controls, **_kw):
            del args
            seen_waves.append(controls[0][0].index)

        async def _rm_boom(args, state, groups, **_kw):
            del args, state, groups
            raise RuntimeError("rm actor oom")

        monkeypatch.setattr(tdr, "_dispatch_trainer_denoise", _dispatch_ok)
        monkeypatch.setattr(tdr, "_score_groups", _rm_boom)
        with pytest.raises(RuntimeError, match="rm actor oom"):
            asyncio.run(tdr.generate_rollout_async(base_args, rollout_id=0, data_source=_data_source))
        assert seen_waves == [0, 1]

        # Case 2: Wave 1 denoise raises while Wave 0 RM is blocked -> Wave 0 RM task is cancelled and drained.
        wave0_cancelled = [False]

        def _dispatch_fail_wave1(args, controls, **_kw):
            del args
            if controls[0][0].index == 1:
                raise RuntimeError("denoise oom")

        async def _rm_hang_until_cancelled(args, state, groups, **_kw):
            del args, state, groups
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                wave0_cancelled[0] = True
                raise

        monkeypatch.setattr(tdr, "_dispatch_trainer_denoise", _dispatch_fail_wave1)
        monkeypatch.setattr(tdr, "_score_groups", _rm_hang_until_cancelled)
        with pytest.raises(RuntimeError, match="denoise oom"):
            asyncio.run(tdr.generate_rollout_async(base_args, rollout_id=1, data_source=_data_source))
        assert wave0_cancelled[0] is True
    finally:
        GenerateState.set_trainer_rollout_runtime(prev_runtime)


def test_score_groups_sequential_default_and_concurrent_wave_mode(monkeypatch):
    """_score_groups is sequential by default (single-wave/eval) and overlaps groups when concurrent=True."""
    import asyncio

    from miles.rollout import trainer_diffusion_rollout as tdr

    async def _noop_release(_state, _group):
        pass

    monkeypatch.setattr(tdr, "release_generated_outputs", _noop_release)
    monkeypatch.setattr(tdr, "check_generated_resolution", lambda *_a, **_kw: None)
    monkeypatch.setattr(tdr, "check_generated_num_frames", lambda *_a, **_kw: None)
    monkeypatch.setattr(tdr, "label_generated_video_fps", lambda *_a, **_kw: None)

    args = Namespace(group_rm=False, video_fps=25.0, save_debug_rollout_data=None)
    state = SimpleNamespace(train_pipeline_config_cls=None)

    # Default concurrent=False runs groups strictly one at a time in order.
    seq_order: list[int] = []
    seq_in_flight = 0
    seq_max_in_flight = 0

    async def _fake_rm_seq(rm_args, group):
        del rm_args
        nonlocal seq_in_flight, seq_max_in_flight
        seq_in_flight += 1
        seq_max_in_flight = max(seq_max_in_flight, seq_in_flight)
        seq_order.append(group[0].index)
        await asyncio.sleep(0)
        seq_in_flight -= 1
        return [1.0 for _ in group]

    monkeypatch.setattr(tdr, "batched_async_rm", _fake_rm_seq)
    seq_groups = [
        [Sample(index=0, prompt="a"), Sample(index=1, prompt="a")],
        [Sample(index=2, prompt="b"), Sample(index=3, prompt="b")],
    ]
    asyncio.run(tdr._score_groups(args, state, seq_groups, evaluation=False, keep_media_indices=frozenset()))
    assert seq_max_in_flight == 1
    assert seq_order == [0, 2]

    # concurrent=True overlaps RM calls across prompt groups without merging samples across groups.
    seen_batch_sizes: list[int] = []
    in_flight = 0
    max_in_flight = 0
    both_entered: asyncio.Event | None = None

    async def _fake_rm_concurrent(rm_args, group):
        del rm_args
        nonlocal in_flight, max_in_flight
        assert both_entered is not None
        seen_batch_sizes.append(len(group))
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        in_flight -= 1
        return [1.0 for _ in group]

    monkeypatch.setattr(tdr, "batched_async_rm", _fake_rm_concurrent)
    groups = [
        [Sample(index=0, prompt="a"), Sample(index=1, prompt="a")],
        [Sample(index=2, prompt="b"), Sample(index=3, prompt="b")],
    ]

    async def _run():
        nonlocal both_entered
        both_entered = asyncio.Event()
        await tdr._score_groups(args, state, groups, evaluation=False, keep_media_indices=frozenset(), concurrent=True)

    asyncio.run(_run())
    assert max_in_flight == 2
    assert seen_batch_sizes == [2, 2]
    assert all(s.reward == 1.0 for g in groups for s in g)
