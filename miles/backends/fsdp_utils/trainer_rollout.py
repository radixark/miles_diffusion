"""FSDP trainer-side diffusion rollout denoising engine.

Executes multi-step denoising (SDE / CPS / ODE, early stop, multi-stream, CFG,
and multi-DiT phase routing) directly on the trainer's FSDP model using the
exact same ``PreparedBatch.model_inputs`` boundary casts, ``compute_noise_pred``
call, and ``SdeStepBackend`` dynamics/log-prob formulas as training.
"""

from __future__ import annotations

import logging
import time
from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from miles.backends.fsdp_utils.ema import reshard_model
from miles.backends.fsdp_utils.loss_hub.types import PreparedBatch
from miles.backends.fsdp_utils.ode_step_backend import FlowEulerOdeStepBackend, OdeStepBackend
from miles.backends.fsdp_utils.sde_step_backend import SdeStepBackend
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.hash_utils import stable_hash
from miles.utils.types import DenoisingEnv, DiTTrajectory, RolloutDebugTensors, RolloutStreamData

logger = logging.getLogger(__name__)


@dataclass
class TrainerRolloutTask:
    """One sample's encoded inputs and denoising plan handed from RolloutManager to FSDP ranks."""

    sample_index: int
    seed: int
    # Keyed by modality stream name (e.g. "visual", "audio"), each a per-sample tensor (no batch dim) or StoredTensor.
    initial_latents: dict[str, Any]
    # Full pre-stop schedule per stream from the engine's 0-step encode.
    uncut_sigmas: dict[str, torch.Tensor]
    uncut_timesteps: dict[str, torch.Tensor]
    denoising_env: DenoisingEnv
    # 0-indexed step controls mirroring /rollout/generate.
    sde_step_indices: list[int] | None = None
    return_step_indices: list[int] | None = None
    stop_step_index: int | None = None
    evaluation: bool = False
    decode_media: bool = False
    decode_audio: bool = False
    # Optional target media metadata for trainer-side VAE decode.
    height: int | None = None
    width: int | None = None
    num_frames: int | None = None


@dataclass
class TrainerRolloutResult:
    """One sample's trainer-denoised trajectory (and optional decoded media) returned to RolloutManager."""

    sample_index: int
    streams: dict[str, RolloutStreamData] = field(default_factory=dict)
    generated_output: Any = None
    generated_audio: Any = None
    audio_sample_rate: int | None = None
    denoise_time_s: float = 0.0
    decode_time_s: float = 0.0


def truncate_rollout_schedule(
    uncut_sigmas: torch.Tensor,
    uncut_timesteps: torch.Tensor,
    stop_step_index: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply an optional early-stop cut to one stream's uncut schedule.

    Returns ``(sigmas, step_timesteps, recorded_timesteps, sigma_max)`` where:
      - ``sigmas`` has length ``T + 1`` (post-cut, terminal sigma included),
      - ``step_timesteps`` has length ``T`` (one per executed step),
      - ``recorded_timesteps`` has length ``T + 1`` (terminal 0 appended),
      - ``sigma_max`` is ``uncut_sigmas[1]`` from the full pre-stop grid.
    """
    uncut_sigmas_f = uncut_sigmas.detach().cpu().float()
    uncut_timesteps_f = uncut_timesteps.detach().cpu().float()
    num_full_steps = int(uncut_timesteps_f.shape[0])
    if int(uncut_sigmas_f.shape[0]) != num_full_steps + 1:
        raise ValueError(
            f"Rollout schedule mismatch: {num_full_steps} timesteps requires {num_full_steps + 1} sigmas, "
            f"got {int(uncut_sigmas_f.shape[0])}"
        )
    if num_full_steps == 0:
        raise ValueError("Rollout schedule has zero steps")
    sigma_max = float(uncut_sigmas_f[min(1, len(uncut_sigmas_f) - 1)].item())

    if stop_step_index is None:
        sigmas = uncut_sigmas_f
        step_timesteps = uncut_timesteps_f
    else:
        if not 0 <= stop_step_index < num_full_steps:
            raise ValueError(f"stop_step_index must be in [0, {num_full_steps}), got {stop_step_index}")
        end = stop_step_index + 1
        sigmas = torch.cat([uncut_sigmas_f[:end], uncut_sigmas_f[-1:]])
        step_timesteps = uncut_timesteps_f[:end]

    recorded_timesteps = torch.cat([step_timesteps, torch.zeros(1, dtype=step_timesteps.dtype)])
    return sigmas, step_timesteps, recorded_timesteps, sigma_max


def task_num_denoise_steps(task: TrainerRolloutTask, primary_stream: str) -> int:
    """Number of DiT forward steps ``task`` will execute."""
    if task.stop_step_index is not None:
        return int(task.stop_step_index) + 1
    return int(task.uncut_timesteps[primary_stream].shape[0])


class _ShardedTaskEntry(NamedTuple):
    cost: float
    steps: int
    pos: int
    task: TrainerRolloutTask


def _find_best_balance_action(
    shard_entries: list[list[_ShardedTaskEntry]],
    rank_costs: list[float],
    rank_steps: list[int],
) -> tuple[int, int, int, int | None] | None:
    max_cost = max(rank_costs)
    if max_cost <= 0.0:
        return None
    dp_size = len(shard_entries)
    max_steps = max(rank_steps)
    eps = 1e-9 * max_cost
    heavy_ranks = [rank for rank, cost in enumerate(rank_costs) if cost >= max_cost - eps]
    best_score = (0.0, 0.0)
    best_action: tuple[int, int, int, int | None] | None = None

    def _consider(
        cost_delta: float,
        gap: float,
        new_heavy_steps: int,
        new_light_steps: int,
        action: tuple[int, int, int, int | None],
    ) -> None:
        nonlocal best_score, best_action
        if not (eps < cost_delta < gap - eps):
            return
        # never raise lockstep forward count when cost_fn combines steps with sequence length
        if max(new_heavy_steps, new_light_steps) > max_steps:
            return
        score = (min(cost_delta, gap - cost_delta), gap)
        if score[0] > best_score[0] + eps or (abs(score[0] - best_score[0]) <= eps and score[1] > best_score[1] + eps):
            best_score = score
            best_action = action

    for heavy_rank in heavy_ranks:
        heavy_cost = rank_costs[heavy_rank]
        heavy_steps = rank_steps[heavy_rank]
        heavy_entries = shard_entries[heavy_rank]
        for light_rank in range(dp_size):
            gap = heavy_cost - rank_costs[light_rank]
            if gap <= eps:
                continue
            light_steps = rank_steps[light_rank]
            light_entries = shard_entries[light_rank]
            for heavy_idx, heavy_entry in enumerate(heavy_entries):
                _consider(
                    heavy_entry.cost,
                    gap,
                    heavy_steps - heavy_entry.steps,
                    light_steps + heavy_entry.steps,
                    (heavy_rank, heavy_idx, light_rank, None),
                )
                for light_idx, light_entry in enumerate(light_entries):
                    step_delta = heavy_entry.steps - light_entry.steps
                    _consider(
                        heavy_entry.cost - light_entry.cost,
                        gap,
                        heavy_steps - step_delta,
                        light_steps + step_delta,
                        (heavy_rank, heavy_idx, light_rank, light_idx),
                    )
    return best_action


def _refine_shard_balance(
    shard_entries: list[list[_ShardedTaskEntry]],
    rank_costs: list[float],
    rank_steps: list[int],
) -> None:
    dp_size = len(shard_entries)
    total_tasks = sum(len(entries) for entries in shard_entries)
    if dp_size <= 1 or total_tasks <= dp_size:
        return

    for _ in range(total_tasks * dp_size):
        best_action = _find_best_balance_action(shard_entries, rank_costs, rank_steps)
        if best_action is None:
            break

        heavy_rank, heavy_idx, light_rank, light_idx = best_action
        if light_idx is None:
            moved_entry = shard_entries[heavy_rank].pop(heavy_idx)
            shard_entries[light_rank].append(moved_entry)
        else:
            shard_entries[heavy_rank][heavy_idx], shard_entries[light_rank][light_idx] = (
                shard_entries[light_rank][light_idx],
                shard_entries[heavy_rank][heavy_idx],
            )
        rank_costs[heavy_rank] = sum(entry.cost for entry in shard_entries[heavy_rank])
        rank_steps[heavy_rank] = sum(entry.steps for entry in shard_entries[heavy_rank])
        rank_costs[light_rank] = sum(entry.cost for entry in shard_entries[light_rank])
        rank_steps[light_rank] = sum(entry.steps for entry in shard_entries[light_rank])


def shard_trainer_rollout_tasks(
    tasks: list[TrainerRolloutTask],
    *,
    dp_size: int,
    primary_stream: str,
    cost_fn: Callable[[TrainerRolloutTask], float] | None = None,
) -> list[list[TrainerRolloutTask]]:
    """Assign rollout tasks across ``dp_size`` DP groups to minimize FSDP lockstep idle padding.

    Seeds an LPT assignment heaviest-first (by ``cost_fn``, defaulting to step count), then runs
    deterministic 1-move and 1-for-1 swap refinement to tighten peak per-rank cost without
    increasing peak step count.
    """
    if dp_size <= 0:
        raise ValueError(f"dp_size must be positive, got {dp_size}")
    if cost_fn is None:
        cost_fn = lambda task: float(task_num_denoise_steps(task, primary_stream))  # noqa: E731

    indexed_costs = [
        _ShardedTaskEntry(float(cost_fn(task)), task_num_denoise_steps(task, primary_stream), pos, task)
        for pos, task in enumerate(tasks)
    ]
    # Heaviest first; ties preserve original sample order.
    indexed_costs.sort(key=lambda entry: (-entry.cost, -entry.steps, entry.pos))

    shard_entries: list[list[_ShardedTaskEntry]] = [[] for _ in range(dp_size)]
    rank_costs = [0.0] * dp_size
    rank_steps = [0] * dp_size
    for entry in indexed_costs:
        target = min(range(dp_size), key=lambda r: (rank_costs[r], rank_steps[r], r))
        shard_entries[target].append(entry)
        rank_costs[target] += entry.cost
        rank_steps[target] += entry.steps

    _refine_shard_balance(shard_entries, rank_costs, rank_steps)
    for entries in shard_entries:
        entries.sort(key=lambda entry: (-entry.cost, -entry.steps, entry.pos))
    return [[entry.task for entry in entries] for entries in shard_entries]


def _stream_step_generators(
    tasks: list[TrainerRolloutTask],
    stream_name: str,
    *,
    generator_device: str,
    cuda_device: torch.device,
) -> list[torch.Generator]:
    """Per-sample RNGs seeded only from (sample.seed, stream_name) so all SP ranks agree bit-for-bit."""
    device = cuda_device if generator_device == "cuda" else torch.device("cpu")
    generators: list[torch.Generator] = []
    for task in tasks:
        seed = stable_hash("trainer_rollout_sde", int(task.seed), stream_name)
        generators.append(torch.Generator(device=device).manual_seed(seed))
    return generators


def _task_step_routing(
    task: TrainerRolloutTask,
    *,
    models: dict[str, torch.nn.Module],
    train_pipeline_config: Any,
    args: Namespace,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Precompute per-step (component_name, guidance_scale) routing for one task."""
    _sigmas, step_timesteps, _rec_ts, _sigma_max = truncate_rollout_schedule(
        task.uncut_sigmas[args.primary_stream],
        task.uncut_timesteps[args.primary_stream],
        task.stop_step_index,
    )
    components: list[str] = []
    guidance_scales: list[float] = []
    for step in range(int(step_timesteps.shape[0])):
        comp_name, _model, g_scale = _resolve_step_component_and_guidance(
            models=models,
            train_pipeline_config=train_pipeline_config,
            primary_timestep=float(step_timesteps[step].item()),
            args=args,
        )
        components.append(comp_name)
        guidance_scales.append(g_scale)
    return tuple(components), tuple(guidance_scales)


def _group_tasks_for_microbatching(
    tasks: list[TrainerRolloutTask],
    *,
    micro_batch_size: int,
    primary_stream: str,
    models: dict[str, torch.nn.Module],
    train_pipeline_config: Any,
    args: Namespace,
) -> list[list[TrainerRolloutTask]]:
    """Chunk compatible tasks into micro-batches of up to ``micro_batch_size`` samples.

    Tasks share a micro-batch only when their latent shapes, step counts, stop indices,
    SDE step masks, evaluation flags, and (for multi-DiT models) per-step component/guidance
    routing match so tensors stack without cross-shape or cross-component mixing.
    """
    if micro_batch_size <= 1:
        return [[task] for task in tasks]

    buckets: dict[tuple, list[TrainerRolloutTask]] = {}
    for task in tasks:
        shapes = tuple((name, tuple(tensor.shape)) for name, tensor in sorted(task.initial_latents.items()))
        routing = (
            _task_step_routing(
                task,
                models=models,
                train_pipeline_config=train_pipeline_config,
                args=args,
            )
            if len(models) > 1
            else None
        )
        key = (
            shapes,
            task_num_denoise_steps(task, primary_stream),
            task.stop_step_index,
            tuple(task.sde_step_indices) if task.sde_step_indices is not None else None,
            task.evaluation,
            routing,
        )
        buckets.setdefault(key, []).append(task)

    groups: list[list[TrainerRolloutTask]] = []
    for bucket_tasks in buckets.values():
        for start in range(0, len(bucket_tasks), micro_batch_size):
            groups.append(bucket_tasks[start : start + micro_batch_size])
    return groups


def _prepare_group_conditioning(
    tasks: list[TrainerRolloutTask],
    *,
    train_pipeline_config: Any,
    use_cfg: bool,
    needs_unguided: bool,
    device: torch.device,
) -> tuple[dict | None, dict | None, dict | None, bool]:
    """Collate loop-invariant conditioning once per micro-batch group."""
    pos_list = [train_pipeline_config.prepare_cond_kwargs(t.denoising_env.pos_cond_kwargs, device) for t in tasks]
    neg_list = (
        [train_pipeline_config.prepare_cond_kwargs(t.denoising_env.neg_cond_kwargs, device) for t in tasks]
        if use_cfg
        else None
    )
    if use_cfg and any(t.denoising_env.neg_cond_kwargs is None for t in tasks):
        raise ValueError(
            "Trainer rollout with CFG enabled (guidance_scale > 1 or true_cfg_scale > 1) requires "
            "neg_cond_kwargs in denoising_env from the encode stage"
        )
    cfg_batching = bool(use_cfg and train_pipeline_config.cfg_batching)
    if cfg_batching:
        joint_cond = train_pipeline_config.collate_cond_for_sample_batch(pos_list + neg_list, device)
        pos_cond = train_pipeline_config.collate_cond_for_sample_batch(pos_list, device) if needs_unguided else None
        return pos_cond, None, joint_cond, True
    pos_cond = train_pipeline_config.collate_cond_for_sample_batch(pos_list, device)
    neg_cond = train_pipeline_config.collate_cond_for_sample_batch(neg_list, device) if use_cfg else None
    return pos_cond, neg_cond, None, False


def _resolve_step_component_and_guidance(
    *,
    models: dict[str, torch.nn.Module],
    train_pipeline_config: Any,
    primary_timestep: float,
    args: Namespace,
) -> tuple[str, torch.nn.Module, float]:
    """Select the DiT component and guidance scale for a denoising step (supports multi-DiT families like Wan2.2)."""
    guidance_scale = float(args.diffusion_guidance_scale)
    if len(models) == 1:
        component_name, model = next(iter(models.items()))
        return component_name, model, guidance_scale
    component_name = train_pipeline_config.component_for_timestep(primary_timestep)
    model = models[component_name]
    guidance_scale = float(
        train_pipeline_config.select_guidance_scale(
            primary_timestep,
            guidance_scale,
            args.diffusion_guidance_scale_2,
        )
    )
    return component_name, model, guidance_scale


class _GroupDenoiseState:
    """Mutable per-microbatch denoising state advanced one step at a time under FSDP lockstep."""

    def __init__(
        self,
        tasks: list[TrainerRolloutTask],
        *,
        args: Namespace,
        models: dict[str, torch.nn.Module],
        train_pipeline_config: Any,
        sde_backends: dict[str, SdeStepBackend],
        ode_backend: OdeStepBackend,
        device: torch.device,
    ) -> None:
        self.tasks = tasks
        self.args = args
        self.models = models
        self.train_pipeline_config = train_pipeline_config
        self.sde_backends = sde_backends
        self.ode_backend = ode_backend
        self.device = device
        self.batch_size = len(tasks)
        self.primary_stream = args.primary_stream
        self.stream_names = tuple(tasks[0].initial_latents.keys())
        self.evaluation = tasks[0].evaluation
        self.debug_mode = bool(args.diffusion_debug_mode and not self.evaluation)

        # Resolve per-stream truncated schedules from task 0 (every task in one micro-batch shares its schedule length;
        # stack per-sample sigmas/timesteps if prompts had distinct dynamic shifts like Qwen-Image mixed resolutions).
        self.sigmas: dict[str, torch.Tensor] = {}
        self.step_timesteps: dict[str, torch.Tensor] = {}
        self.recorded_timesteps: dict[str, torch.Tensor] = {}
        self.sigma_max: dict[str, torch.Tensor] = {}
        for stream_name in self.stream_names:
            per_task_schedules = [
                truncate_rollout_schedule(
                    task.uncut_sigmas[stream_name],
                    task.uncut_timesteps[stream_name],
                    task.stop_step_index,
                )
                for task in tasks
            ]
            self.sigmas[stream_name] = torch.stack([s[0] for s in per_task_schedules], dim=0)  # [B, T+1]
            self.step_timesteps[stream_name] = torch.stack([s[1] for s in per_task_schedules], dim=0)  # [B, T]
            self.recorded_timesteps[stream_name] = torch.stack([s[2] for s in per_task_schedules], dim=0)  # [B, T+1]
            self.sigma_max[stream_name] = torch.tensor([s[3] for s in per_task_schedules], dtype=torch.float32)  # [B]

        self.num_steps = int(self.step_timesteps[self.primary_stream].shape[1])
        self.step_idx = 0
        self.sde_step_set: set[int] | None = (
            set(tasks[0].sde_step_indices) if tasks[0].sde_step_indices is not None else None
        )
        # Per-task kept step indices (tasks in the same micro-batch may request different return sets).
        self.return_step_sets: list[set[int] | None] = [
            None if task.return_step_indices is None else set(task.return_step_indices) for task in tasks
        ]

        # Precompute step -> component_name routing for multi-DiT lockstep coordination and verify
        # every task in the micro-batch agrees on component and guidance scale at every step.
        step_components_0, step_guidance_0 = _task_step_routing(
            tasks[0],
            models=models,
            train_pipeline_config=train_pipeline_config,
            args=args,
        )
        for task in tasks[1:]:
            routing = _task_step_routing(
                task,
                models=models,
                train_pipeline_config=train_pipeline_config,
                args=args,
            )
            if routing != (step_components_0, step_guidance_0):
                raise ValueError(
                    "Tasks grouped into one trainer rollout micro-batch have mismatched "
                    f"multi-DiT step routing: {routing} vs {(step_components_0, step_guidance_0)}"
                )
        self.step_components: list[str] = list(step_components_0)
        self.step_guidance_scales: list[float] = list(step_guidance_0)

        # Resolve per-step CFG policy so multi-DiT families with distinct guidance_scale / guidance_scale_2
        # enable CFG on exactly the steps whose effective scale exceeds 1.0.
        true_cfg_scale = args.diffusion_true_cfg_scale
        self.step_use_cfg: list[bool] = [
            bool((true_cfg_scale if true_cfg_scale is not None else scale) > 1.0)
            for scale in self.step_guidance_scales
        ]
        self.any_cfg: bool = any(self.step_use_cfg)
        self.true_cfg_scale: float | None = true_cfg_scale

        # Lazily materialize GPU conditioning and latents only when this group starts stepping.
        self._initialized_on_gpu = False
        self._paused_latents_cpu: dict[str, torch.Tensor] | None = None
        self.pos_cond: dict | None = None
        self.neg_cond: dict | None = None
        self.joint_cond: dict | None = None
        self.cfg_batching: bool = False
        self.current_latents: dict[str, torch.Tensor] = {}
        self.generators: dict[str, list[torch.Generator]] = {}

        # Per-sample CPU accumulators.
        self.kept_latents: list[dict[str, list[torch.Tensor]]] = [
            {s: [] for s in self.stream_names} for _ in range(self.batch_size)
        ]
        self.kept_indices: list[dict[str, list[int]]] = [
            {s: [] for s in self.stream_names} for _ in range(self.batch_size)
        ]
        self.log_probs: list[dict[str, list[torch.Tensor]]] = [
            {s: [] for s in self.stream_names} for _ in range(self.batch_size)
        ]
        self.debug_variance_noises: list[dict[str, list[torch.Tensor]]] = [
            {s: [] for s in self.stream_names} for _ in range(self.batch_size)
        ]
        self.debug_prev_means: list[dict[str, list[torch.Tensor]]] = [
            {s: [] for s in self.stream_names} for _ in range(self.batch_size)
        ]
        self.debug_noise_stds: list[dict[str, list[torch.Tensor]]] = [
            {s: [] for s in self.stream_names} for _ in range(self.batch_size)
        ]
        self.debug_model_outputs: list[dict[str, list[torch.Tensor]]] = [
            {s: [] for s in self.stream_names} for _ in range(self.batch_size)
        ]
        self.final_latents_cpu: list[dict[str, torch.Tensor]] | None = None
        self.denoise_start_t: float | None = None
        self.denoise_time_s: float = 0.0

    @property
    def done(self) -> bool:
        return self.step_idx >= self.num_steps

    @property
    def next_component(self) -> str | None:
        if self.done:
            return None
        return self.step_components[self.step_idx]

    def ensure_on_gpu(self) -> None:
        if self._initialized_on_gpu:
            return
        if self.denoise_start_t is None:
            self.denoise_start_t = time.perf_counter()
        self.pos_cond, self.neg_cond, self.joint_cond, self.cfg_batching = _prepare_group_conditioning(
            self.tasks,
            train_pipeline_config=self.train_pipeline_config,
            use_cfg=self.any_cfg,
            needs_unguided=not all(self.step_use_cfg),
            device=self.device,
        )
        for stream_name in self.stream_names:
            if self._paused_latents_cpu is not None:
                self.current_latents[stream_name] = self._paused_latents_cpu[stream_name].to(
                    device=self.device, dtype=torch.float32
                )
            else:
                self.current_latents[stream_name] = torch.stack(
                    [task.initial_latents[stream_name] for task in self.tasks], dim=0
                ).to(device=self.device, dtype=torch.float32)
            if stream_name not in self.generators:
                self.generators[stream_name] = _stream_step_generators(
                    self.tasks,
                    stream_name,
                    generator_device=self.args.diffusion_generator_device,
                    cuda_device=self.device,
                )
        self._paused_latents_cpu = None
        self._initialized_on_gpu = True

    def offload_to_cpu(self) -> None:
        """Offload GPU latents and drop GPU conditioning when pausing at a multi-DiT component boundary."""
        if not self._initialized_on_gpu:
            return
        paused = {s: t.detach().cpu() for s, t in self.current_latents.items()}
        self.release_gpu_state()
        self._paused_latents_cpu = paused

    def release_gpu_state(self) -> None:
        self.current_latents.clear()
        self._paused_latents_cpu = None
        self.pos_cond = None
        self.neg_cond = None
        self.joint_cond = None
        self._initialized_on_gpu = False

    def build_step_batch(self, step_idx: int) -> PreparedBatch:
        self.ensure_on_gpu()
        comp_name = self.step_components[step_idx]
        step_use_cfg = self.step_use_cfg[step_idx]
        step_cfg_batching = bool(step_use_cfg and self.cfg_batching)
        timesteps = {
            stream_name: self.step_timesteps[stream_name][:, step_idx].to(device=self.device, dtype=torch.float32)
            for stream_name in self.stream_names
        }
        timesteps_for_model = {
            stream_name: self.train_pipeline_config.process_timestep_as_input(ts)
            for stream_name, ts in timesteps.items()
        }
        return PreparedBatch(
            latents=self.current_latents,
            timesteps=timesteps,
            timesteps_for_model=timesteps_for_model,
            model=self.models[comp_name],
            component_name=comp_name,
            guidance_scale=self.step_guidance_scales[step_idx],
            use_cfg=step_use_cfg,
            cfg_batching=step_cfg_batching,
            true_cfg_scale=self.true_cfg_scale if step_use_cfg else None,
            pos_cond=None if step_cfg_batching else self.pos_cond,
            neg_cond=self.neg_cond if (step_use_cfg and not step_cfg_batching) else None,
            joint_cond=self.joint_cond if step_cfg_batching else None,
            advantage=torch.ones(self.batch_size, device=self.device, dtype=torch.float32),
        )

    def _record_latents_if_kept(self, step_idx: int) -> None:
        if self.evaluation:
            return
        for i in range(self.batch_size):
            keep_set = self.return_step_sets[i]
            if keep_set is not None and step_idx not in keep_set:
                continue
            for stream_name in self.stream_names:
                self.kept_latents[i][stream_name].append(self.current_latents[stream_name][i].detach().cpu())
                self.kept_indices[i][stream_name].append(step_idx)

    def apply_step_prediction(self, pred_by_stream: dict[str, torch.Tensor]) -> None:
        step_idx = self.step_idx
        self._record_latents_if_kept(step_idx)

        for stream_name in self.stream_names:
            model_output = pred_by_stream[stream_name]
            sample = self.current_latents[stream_name]
            curr_sigma = self.sigmas[stream_name][:, step_idx].to(device=self.device, dtype=torch.float32)
            next_sigma = self.sigmas[stream_name][:, step_idx + 1].to(device=self.device, dtype=torch.float32)
            sigma_max = self.sigma_max[stream_name].to(device=self.device, dtype=torch.float32)

            stream_sde_type = "ode" if self.evaluation else self.args.diffusion_sde_type[stream_name]
            is_ode_step = stream_sde_type == "ode" or (
                self.sde_step_set is not None and step_idx not in self.sde_step_set
            )
            if is_ode_step:
                prev_sample = self.ode_backend.step(
                    model_output,
                    sample,
                    sigmas=curr_sigma,
                    next_sigmas=next_sigma,
                )
                self.current_latents[stream_name] = prev_sample
                if not self.evaluation:
                    zero_lp = torch.zeros((), dtype=torch.float32)
                    for i in range(self.batch_size):
                        self.log_probs[i][stream_name].append(zero_lp)
                    if self.debug_mode:
                        pm_cpu = prev_sample.detach().cpu()
                        mo_cpu = model_output.float().detach().cpu()
                        zero_ns = torch.zeros((1,), dtype=torch.float32)
                        for i in range(self.batch_size):
                            self.debug_variance_noises[i][stream_name].append(torch.zeros_like(pm_cpu[i]))
                            self.debug_prev_means[i][stream_name].append(pm_cpu[i])
                            self.debug_noise_stds[i][stream_name].append(zero_ns)
                            self.debug_model_outputs[i][stream_name].append(mo_cpu[i])
            else:
                backend = self.sde_backends[stream_name]
                step_out, variance_noise = backend.sample_step(
                    model_output,
                    sample,
                    noise_level=float(self.args.diffusion_noise_level[stream_name]),
                    sigmas=curr_sigma,
                    next_sigmas=next_sigma,
                    sigma_max=sigma_max,
                    generator=self.generators[stream_name],
                )
                self.current_latents[stream_name] = step_out.prev_sample
                if not self.evaluation:
                    lp_cpu = step_out.log_prob.detach().cpu()
                    for i in range(self.batch_size):
                        self.log_probs[i][stream_name].append(lp_cpu[i])
                    if self.debug_mode:
                        vn_cpu = variance_noise.detach().cpu()
                        pm_cpu = step_out.prev_mean.detach().cpu()
                        ns_cpu = step_out.noise_std.reshape(self.batch_size, 1).detach().cpu()
                        mo_cpu = model_output.float().detach().cpu()
                        for i in range(self.batch_size):
                            self.debug_variance_noises[i][stream_name].append(vn_cpu[i])
                            self.debug_prev_means[i][stream_name].append(pm_cpu[i])
                            self.debug_noise_stds[i][stream_name].append(ns_cpu[i])
                            self.debug_model_outputs[i][stream_name].append(mo_cpu[i])

        self.step_idx += 1
        if self.done:
            self._record_latents_if_kept(self.num_steps)
            self.final_latents_cpu = [
                {s: self.current_latents[s][i].detach().cpu() for s in self.stream_names}
                for i in range(self.batch_size)
            ]
            if self.denoise_start_t is not None:
                self.denoise_time_s = time.perf_counter() - self.denoise_start_t
            self.release_gpu_state()

    def build_results(self) -> list[tuple[TrainerRolloutResult, dict[str, torch.Tensor]]]:
        assert self.done and self.final_latents_cpu is not None
        per_sample_time = self.denoise_time_s / max(1, self.batch_size)
        outputs: list[tuple[TrainerRolloutResult, dict[str, torch.Tensor]]] = []
        for i, task in enumerate(self.tasks):
            streams: dict[str, RolloutStreamData] = {}
            if not self.evaluation:
                for stream_name in self.stream_names:
                    kept = self.kept_latents[i][stream_name]
                    indices = self.kept_indices[i][stream_name]
                    dit_traj = DiTTrajectory(
                        latents=torch.stack(kept, dim=0) if kept else None,
                        timesteps=self.recorded_timesteps[stream_name][i],
                        sigmas=self.sigmas[stream_name][i],
                        latent_step_indices=torch.tensor(indices, dtype=torch.long) if kept else None,
                    )
                    debug_tensors = None
                    if self.debug_mode:
                        debug_tensors = RolloutDebugTensors(
                            rollout_variance_noises=torch.stack(self.debug_variance_noises[i][stream_name], dim=0),
                            rollout_prev_sample_means=torch.stack(self.debug_prev_means[i][stream_name], dim=0),
                            rollout_noise_std_devs=torch.stack(self.debug_noise_stds[i][stream_name], dim=0),
                            rollout_model_outputs=torch.stack(self.debug_model_outputs[i][stream_name], dim=0),
                        )
                    sde_kernel = {
                        "rollout_sde_type": self.args.diffusion_sde_type[stream_name],
                        "rollout_noise_level": float(self.args.diffusion_noise_level[stream_name]),
                        "rollout_log_prob_no_const": bool(self.args.diffusion_log_prob_no_const[stream_name]),
                    }
                    streams[stream_name] = RolloutStreamData(
                        rollout_log_probs=torch.stack(self.log_probs[i][stream_name], dim=0),
                        rollout_debug_tensors=debug_tensors,
                        dit_trajectory=dit_traj,
                        rollout_sde_kernel=sde_kernel,
                    )
            outputs.append(
                (
                    TrainerRolloutResult(
                        sample_index=task.sample_index,
                        streams=streams,
                        denoise_time_s=per_sample_time,
                    ),
                    self.final_latents_cpu[i],
                )
            )
        return outputs


def _all_reduce_max_int(value: int, *, distributed: bool) -> int:
    if not distributed:
        return value
    t = torch.tensor([value], dtype=torch.long)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=get_gloo_group())
    return int(t.item())


def _log_lockstep_forward_stats(useful_forwards: int, dummy_forwards: int, *, distributed: bool) -> None:
    if not distributed:
        return
    gloo_group = get_gloo_group()
    totals = torch.tensor([useful_forwards, dummy_forwards], dtype=torch.long)
    dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=gloo_group)
    if dist.get_rank(group=gloo_group) != 0:
        return
    world_size = dist.get_world_size(group=gloo_group)
    total_useful = int(totals[0].item())
    total_dummy = int(totals[1].item())
    total_executed = total_useful + total_dummy
    if total_executed == 0:
        return
    logger.info(
        "Trainer rollout lockstep forwards: lockstep=%d mean_useful=%.2f mean_dummy=%.2f bubble=%.2f%%",
        useful_forwards + dummy_forwards,
        total_useful / world_size,
        total_dummy / world_size,
        100.0 * total_dummy / total_executed,
    )


def _build_dummy_batch_for_component(
    component_name: str,
    *,
    models: dict[str, torch.nn.Module],
    fallback_task: TrainerRolloutTask,
    args: Namespace,
    train_pipeline_config: Any,
    sde_backends: dict[str, SdeStepBackend],
    ode_backend: OdeStepBackend,
    device: torch.device,
) -> tuple[PreparedBatch, _GroupDenoiseState]:
    """Construct a valid 1-sample PreparedBatch for FSDP lockstep dummy padding on ``component_name``."""
    dummy_state = _GroupDenoiseState(
        [fallback_task],
        args=args,
        models=models,
        train_pipeline_config=train_pipeline_config,
        sde_backends=sde_backends,
        ode_backend=ode_backend,
        device=device,
    )
    step_idx = 0
    for idx, comp in enumerate(dummy_state.step_components):
        if comp == component_name:
            step_idx = idx
            break
    batch = dummy_state.build_step_batch(step_idx)
    if batch.component_name != component_name:
        batch.component_name = component_name
        batch.model = models[component_name]
    return batch, dummy_state


def run_trainer_rollout_denoise(
    *,
    local_tasks: list[TrainerRolloutTask],
    fallback_task: TrainerRolloutTask | None,
    args: Namespace,
    models: dict[str, torch.nn.Module],
    train_pipeline_config: Any,
    sde_backends: dict[str, SdeStepBackend],
    compute_noise_pred_fn: Callable[[torch.nn.Module, PreparedBatch], dict[str, torch.Tensor]],
    device: torch.device,
    distributed: bool = True,
    return_final_latents: bool = False,
) -> list[TrainerRolloutResult] | tuple[list[TrainerRolloutResult], dict[int, dict[str, torch.Tensor]]]:
    """Denoise ``local_tasks`` on the FSDP actor model in strict cross-rank lockstep.

    Every FSDP rank executes the exact same sequence of component forward passes; ranks with
    fewer steps run no-grad dummy forwards and discard their outputs so FSDP collectives never
    deadlock across variable ``stop_step_index`` or partial dynamic-filter rounds.
    """
    ode_backend = FlowEulerOdeStepBackend()
    micro_bs = int(args.rollout_trainer_micro_batch_size)
    grouped_tasks = _group_tasks_for_microbatching(
        local_tasks,
        micro_batch_size=micro_bs,
        primary_stream=args.primary_stream,
        models=models,
        train_pipeline_config=train_pipeline_config,
        args=args,
    )
    group_states = [
        _GroupDenoiseState(
            group,
            args=args,
            models=models,
            train_pipeline_config=train_pipeline_config,
            sde_backends=sde_backends,
            ode_backend=ode_backend,
            device=device,
        )
        for group in grouped_tasks
    ]

    dummy_source = local_tasks[-1] if local_tasks else fallback_task
    dummy_cache: dict[str, tuple[PreparedBatch, _GroupDenoiseState]] = {}
    touched_components: set[str] = set()
    component_names = list(models.keys())
    useful_forwards = 0
    dummy_forwards = 0

    try:
        while True:
            local_remaining = sum(state.num_steps - state.step_idx for state in group_states if not state.done)
            if _all_reduce_max_int(local_remaining, distributed=distributed) == 0:
                break

            for comp_name in component_names:
                # Count how many contiguous steps across unfinished groups are immediately ready for comp_name.
                local_ready = 0
                for state in group_states:
                    idx = state.step_idx
                    while idx < state.num_steps and state.step_components[idx] == comp_name:
                        local_ready += 1
                        idx += 1
                max_ready = _all_reduce_max_int(local_ready, distributed=distributed)
                if max_ready == 0:
                    continue

                touched_components.add(comp_name)
                ran = 0
                for state in group_states:
                    while not state.done and state.next_component == comp_name:
                        step_batch = state.build_step_batch(state.step_idx)
                        pred = compute_noise_pred_fn(step_batch.model, step_batch)
                        state.apply_step_prediction(pred)
                        ran += 1
                    if not state.done and state._initialized_on_gpu:
                        state.offload_to_cpu()

                useful_forwards += ran
                if ran < max_ready:
                    if dummy_source is None:
                        raise RuntimeError(
                            "FSDP trainer rollout needs a fallback task to pad an empty rank in lockstep"
                        )
                    if comp_name not in dummy_cache:
                        dummy_cache[comp_name] = _build_dummy_batch_for_component(
                            comp_name,
                            models=models,
                            fallback_task=dummy_source,
                            args=args,
                            train_pipeline_config=train_pipeline_config,
                            sde_backends=sde_backends,
                            ode_backend=ode_backend,
                            device=device,
                        )
                    dummy_batch, _dummy_state = dummy_cache[comp_name]
                    pad_forwards = max_ready - ran
                    for _ in range(pad_forwards):
                        compute_noise_pred_fn(dummy_batch.model, dummy_batch)
                    dummy_forwards += pad_forwards
    finally:
        for state in group_states:
            state.release_gpu_state()
        for _dummy_batch, dummy_state in dummy_cache.values():
            dummy_state.release_gpu_state()
        # A no-grad forward leaves FSDP's root parameters gathered; reshard before decode or sleep.
        for comp_name in touched_components:
            reshard_model(models[comp_name])

    _log_lockstep_forward_stats(useful_forwards, dummy_forwards, distributed=distributed)

    # Collect results; optionally return final latents for post-sleep batched VAE decode on the actor.
    results: list[TrainerRolloutResult] = []
    final_latents_by_sample: dict[int, dict[str, torch.Tensor]] = {}
    for state in group_states:
        for result, final_latents in state.build_results():
            if return_final_latents:
                final_latents_by_sample[result.sample_index] = final_latents
            results.append(result)
    if return_final_latents:
        return results, final_latents_by_sample
    return results
