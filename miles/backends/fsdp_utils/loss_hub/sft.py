"""SFT batch preparation and loss formula (rectified-flow velocity MSE)."""

from __future__ import annotations

import weakref
from collections.abc import Mapping

import torch
import torch.nn as nn

from miles.backends.fsdp_utils.configs.train_pipeline_config import validate_sft_beta_alpha_beta
from miles.backends.fsdp_utils.loss_hub.types import (
    DiffusionLossContext,
    FlowNoiseSchedule,
    PreparedBatch,
    PreparedBatches,
)
from miles.backends.fsdp_utils.metrics import sigma_bucket_key
from miles.utils.hash_utils import stable_hash
from miles.utils.metric_buffer import MetricBuffer

_EXPERT_COVERAGE_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _sample_log_gamma_parts(
    shape_param: float, bsz: int, *, device: torch.device, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor | None]:
    tiny = torch.finfo(torch.float64).tiny
    boosted = shape_param + 1.0 if shape_param < 1.0 else shape_param
    shape_tensor = torch.full((bsz,), boosted, device=device, dtype=torch.float64)
    log_gamma = torch._standard_gamma(shape_tensor, generator=generator).clamp_min(tiny).log()
    if shape_param < 1.0:
        log_uniform = torch.rand((bsz,), device=device, dtype=torch.float64, generator=generator).clamp_min(tiny).log()
        return log_gamma, log_uniform
    return log_gamma, None


def _sample_clamped_beta(
    alpha: float, beta: float, bsz: int, *, device: torch.device, generator: torch.Generator
) -> torch.Tensor:
    log_g_alpha, log_u_alpha = _sample_log_gamma_parts(alpha, bsz, device=device, generator=generator)
    log_g_beta, log_u_beta = _sample_log_gamma_parts(beta, bsz, device=device, generator=generator)
    if min(alpha, beta) < 1.0:
        scale = min(alpha, beta)
        scaled_diff = scale * (log_g_beta - log_g_alpha)
        if log_u_beta is not None:
            scaled_diff = scaled_diff + (scale / beta) * log_u_beta
        if log_u_alpha is not None:
            scaled_diff = scaled_diff - (scale / alpha) * log_u_alpha
        diff = torch.where(scaled_diff == 0.0, torch.zeros_like(scaled_diff), scaled_diff / scale)
    else:
        diff = log_g_beta - log_g_alpha
    return torch.sigmoid(-diff).clamp(0.001, 0.999)


def _shifted_u(u_beta: torch.Tensor, shift: float) -> torch.Tensor:
    scaled_u = shift * u_beta
    return scaled_u / ((1.0 - u_beta) + scaled_u)


def _validate_expert_stream_coverage(
    config,
    component_for_timestep,
    expert_stream: str,
    expert_schedule: FlowNoiseSchedule,
    flow_shifts: Mapping[str, float],
    active_streams: set[str],
    noise_schedules: Mapping[str, FlowNoiseSchedule],
    num_train_timesteps: int,
    grid_index_range: tuple[int, int] | None,
) -> None:
    if grid_index_range is None and active_streams <= {expert_stream}:
        return
    cache_key = (
        getattr(component_for_timestep, "__func__", component_for_timestep),
        expert_stream,
        float(flow_shifts[expert_stream]),
        tuple(sorted((name, float(flow_shifts[name])) for name in active_streams)),
        num_train_timesteps,
        grid_index_range,
    )
    try:
        validated = _EXPERT_COVERAGE_CACHE.get(config)
    except TypeError:
        validated = None
    if validated is not None and cache_key in validated:
        return
    expert_timesteps = expert_schedule.timesteps.tolist()
    reachable = {component_for_timestep(timestep) for timestep in expert_timesteps}
    for stream_name in sorted(active_streams):
        schedule = (
            noise_schedules[stream_name]
            if stream_name in noise_schedules
            else FlowNoiseSchedule.shifted(flow_shifts[stream_name], num_train_timesteps)
        )
        timesteps = schedule.timesteps.tolist()
        if grid_index_range is not None:
            lo, hi = grid_index_range
            timesteps = [timestep for idx, timestep in enumerate(timesteps) if lo <= idx <= hi]
        served_components = {component_for_timestep(timestep) for timestep in timesteps}
        missing = sorted(reachable - served_components)
        if missing:
            raise ValueError(
                f"Configured stream {stream_name!r} (--fsdp-flow-shift={flow_shifts[stream_name]}) has no training "
                f"timesteps for expert component(s) {missing} within grid_index_range={grid_index_range}"
            )
    try:
        _EXPERT_COVERAGE_CACHE.setdefault(config, set()).add(cache_key)
    except TypeError:
        pass


def _select_component_served(
    ctx: DiffusionLossContext,
    noise_schedule: FlowNoiseSchedule,
    *,
    microbatch_id: int,
    expert_schedule: FlowNoiseSchedule | None = None,
) -> tuple[str, nn.Module, list[int] | None]:
    config = ctx.train_pipeline_config
    timesteps = noise_schedule.timesteps.tolist()
    component_for_timestep = getattr(config, "component_for_timestep", None)
    if len(ctx.models) == 1:
        component_name, model = next(iter(ctx.models.items()))
        if component_for_timestep is None:
            return component_name, model, None
    else:
        # dp_rank stays out of this seed: every rank must forward the same expert.
        expert_generator = torch.Generator().manual_seed(
            stable_hash("expert", int(ctx.args.seed), ctx.rollout_id, microbatch_id)
        )
        flow_shifts = getattr(ctx.args, "fsdp_flow_shift", None)
        if expert_schedule is not None:
            choice_timesteps = timesteps if expert_schedule is noise_schedule else expert_schedule.timesteps.tolist()
        elif isinstance(flow_shifts, Mapping) and flow_shifts:
            declared_primary = getattr(config, "primary_stream", None) or getattr(ctx.args, "primary_stream", "visual")
            expert_stream = declared_primary if declared_primary in flow_shifts else min(flow_shifts)
            choice_timesteps = FlowNoiseSchedule.shifted(
                flow_shifts[expert_stream], config.num_train_timesteps
            ).timesteps.tolist()
        else:
            choice_timesteps = timesteps
        drawn = int(torch.randint(len(choice_timesteps), (1,), generator=expert_generator))
        component_name = component_for_timestep(choice_timesteps[drawn])
        model = ctx.models[component_name]
    served = [i for i, timestep in enumerate(timesteps) if component_for_timestep(timestep) == component_name]
    return component_name, model, served


def select_component(
    ctx: DiffusionLossContext,
    noise_schedule: FlowNoiseSchedule,
    device: torch.device,
    *,
    microbatch_id: int,
    expert_schedule: FlowNoiseSchedule | None = None,
) -> tuple[str, nn.Module, torch.Tensor]:
    """Pick one rank-aligned DiT component and the indices of the grid points it serves."""
    component_name, model, served = _select_component_served(
        ctx, noise_schedule, microbatch_id=microbatch_id, expert_schedule=expert_schedule
    )
    pool = (
        torch.arange(len(noise_schedule.timesteps), device=device)
        if served is None
        else torch.tensor(served, device=device)
    )
    return component_name, model, pool


def sft_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
    grid_index_range: tuple[int, int] | None = None,
    draw: str = "sample",
) -> PreparedBatch:
    """Corrupt every latent stream at one shared schedule coordinate through its own shifted grid.

    The configured ``primary_stream`` schedule selects one rank-aligned DiT component, and the local primary stream
    draws the shared coordinate within the served points and ``grid_index_range`` (inclusive). When
    ``sft_beta_alpha_beta`` is set, ``raw_beta`` is clamped to ``[0.001, 0.999]`` before rescaling into a served
    interval. ``microbatch_id`` and ``draw`` seed the draws, and ``optim_step_idx`` is kept for hook compatibility.
    """
    device = ctx.device
    config = ctx.train_pipeline_config
    if not batch or not batch[0].get("latent"):
        raise ValueError("SFT microbatch must contain at least one sample with non-empty latent streams")
    bsz = len(batch)
    stream_names = set(batch[0]["latent"])
    if any(set(pair["latent"]) != stream_names for pair in batch):
        raise ValueError(f"Every sample in an SFT microbatch must have the latent streams {sorted(stream_names)}")

    declared_primary = getattr(config, "primary_stream", None) or getattr(ctx.args, "primary_stream", "visual")
    if declared_primary in stream_names:
        primary_stream = declared_primary
    elif "visual" in stream_names:
        primary_stream = "visual"
    else:
        primary_stream = min(stream_names)

    flow_shifts = getattr(ctx.args, "fsdp_flow_shift", None) or {}
    for stream_name in sorted(stream_names):
        if stream_name not in flow_shifts:
            raise ValueError(
                f"--loss-type sft_loss requires a {stream_name} --fsdp-flow-shift for the training sigma grid"
            )
    noise_schedules = {
        stream_name: FlowNoiseSchedule.shifted(flow_shifts[stream_name], config.num_train_timesteps)
        for stream_name in stream_names
    }
    expert_stream = declared_primary if declared_primary in flow_shifts else min(flow_shifts)
    if expert_stream in noise_schedules:
        expert_schedule = noise_schedules[expert_stream]
    elif len(ctx.models) > 1:
        expert_schedule = FlowNoiseSchedule.shifted(flow_shifts[expert_stream], config.num_train_timesteps)
    else:
        expert_schedule = noise_schedules[primary_stream]
    if len(ctx.models) > 1 and getattr(config, "component_for_timestep", None) is not None:
        run_extra_streams = getattr(ctx.args, "forward_extra_streams", None)
        if run_extra_streams is None:
            run_extra_streams = getattr(config, "forward_extra_streams", ())
        supervised_streams = getattr(ctx.args, "fsdp_supervised_streams", None)
        supervised_set = set(supervised_streams) if supervised_streams is not None else set(run_extra_streams)
        active_streams = ({declared_primary, primary_stream} | (set(run_extra_streams) & supervised_set)) & set(
            flow_shifts
        )
        _validate_expert_stream_coverage(
            config,
            config.component_for_timestep,
            expert_stream,
            expert_schedule,
            flow_shifts,
            active_streams,
            noise_schedules,
            config.num_train_timesteps,
            grid_index_range,
        )
    component_name, model, served_indices = _select_component_served(
        ctx, noise_schedules[primary_stream], microbatch_id=microbatch_id, expert_schedule=expert_schedule
    )
    num_steps = config.num_train_timesteps
    if served_indices is None:
        full_lo = 0 if grid_index_range is None else max(0, grid_index_range[0])
        full_hi = num_steps - 1 if grid_index_range is None else min(num_steps - 1, grid_index_range[1])
        if full_lo > full_hi:
            raise ValueError(
                "No training timesteps remain in primary_pool for the selected component and grid_index_range"
            )
    else:
        if grid_index_range is not None:
            lo, hi = grid_index_range
            served_indices = [i for i in served_indices if lo <= i <= hi]
        if not served_indices:
            raise ValueError(
                "No training timesteps remain in primary_pool for the selected component and grid_index_range"
            )

    # The visual stream keeps the single-stream seed, so single-stream runs draw as before; other streams add their
    # name, so adding a stream never changes another stream's noise.
    seed_parts = (draw, int(ctx.args.seed), ctx.rollout_id, microbatch_id, ctx.dp_rank)
    generators = {
        stream_name: torch.Generator(device=device).manual_seed(
            stable_hash(*seed_parts) if stream_name == "visual" else stable_hash(*seed_parts, stream_name)
        )
        for stream_name in stream_names
    }

    alpha_beta = validate_sft_beta_alpha_beta(getattr(config, "sft_beta_alpha_beta", None))
    if alpha_beta is None:
        if served_indices is None:
            idx = torch.randint(full_hi - full_lo + 1, (bsz,), device=device, generator=generators[primary_stream])
            if full_lo != 0:
                idx = idx + full_lo
        else:
            primary_pool = torch.tensor(served_indices, device=device)
            idx = primary_pool[
                torch.randint(len(primary_pool), (bsz,), device=device, generator=generators[primary_stream])
            ]
    else:
        alpha, beta = alpha_beta
        raw_beta = _sample_clamped_beta(alpha, beta, bsz, device=device, generator=generators[primary_stream])
        if served_indices is None:
            runs: list[tuple[int, int]] = [(full_lo, full_hi)]
        else:
            runs = []
            run_lo = run_hi = served_indices[0]
            for pool_idx in served_indices[1:]:
                if pool_idx == run_hi + 1:
                    run_hi = pool_idx
                else:
                    runs.append((run_lo, run_hi))
                    run_lo = run_hi = pool_idx
            runs.append((run_lo, run_hi))
        if len(runs) == 1:
            lo_idx, hi_idx = runs[0]
            u_low: float | torch.Tensor = (num_steps - hi_idx) / num_steps
            u_high: float | torch.Tensor = (num_steps - lo_idx) / num_steps
            u_beta = u_low + (u_high - u_low) * raw_beta
        else:
            run_bounds = torch.tensor(
                [[(num_steps - hi) / num_steps, (num_steps - lo) / num_steps] for lo, hi in runs],
                device=device,
                dtype=torch.float64,
            )
            chosen = torch.randint(len(runs), (bsz,), device=device, generator=generators[primary_stream])
            u_low = run_bounds[chosen, 0]
            u_high = run_bounds[chosen, 1]
            u_beta = u_low + (u_high - u_low) * raw_beta

        component_for_timestep = getattr(config, "component_for_timestep", None)
        if component_for_timestep is not None:
            primary_shift = float(flow_shifts[primary_stream])
            primary_t = (_shifted_u(u_beta, primary_shift) * num_steps).to(torch.float32)
            bad_idx = [
                i
                for i, timestep in enumerate(primary_t.tolist())
                if component_for_timestep(float(timestep)) != component_name
            ]
            for _ in range(8):
                if not bad_idx:
                    break
                bad_pos = torch.tensor(bad_idx, device=device, dtype=torch.long)
                retry_raw = _sample_clamped_beta(
                    alpha, beta, len(bad_idx), device=device, generator=generators[primary_stream]
                )
                retry_low = u_low[bad_pos] if isinstance(u_low, torch.Tensor) else u_low
                retry_high = u_high[bad_pos] if isinstance(u_high, torch.Tensor) else u_high
                u_retry = retry_low + (retry_high - retry_low) * retry_raw
                u_beta[bad_pos] = u_retry
                retry_t = (_shifted_u(u_retry, primary_shift) * num_steps).to(torch.float32)
                bad_idx = [
                    pos
                    for pos, timestep in zip(bad_idx, retry_t.tolist(), strict=True)
                    if component_for_timestep(float(timestep)) != component_name
                ]
            if bad_idx:
                bad_pos = torch.tensor(bad_idx, device=device, dtype=torch.long)
                primary_pool = torch.tensor(served_indices, device=device)
                fallback_idx = primary_pool[
                    torch.randint(
                        len(primary_pool), (len(bad_idx),), device=device, generator=generators[primary_stream]
                    )
                ]
                u_beta[bad_pos] = (num_steps - fallback_idx.to(torch.float64)) / num_steps

    latents, timesteps, sigmas, targets = {}, {}, {}, {}
    for stream_name in sorted(stream_names):
        x0 = torch.stack([pair["latent"][stream_name] for pair in batch]).to(device=device, dtype=torch.float32)
        noise_schedule = noise_schedules[stream_name]

        if alpha_beta is None:
            timesteps[stream_name] = noise_schedule.timesteps.to(device=device, dtype=torch.float32)[idx]
            sigmas[stream_name] = noise_schedule.sigmas.to(device=device, dtype=torch.float32)[idx]
        else:
            shift = float(flow_shifts[stream_name])
            shifted_u = _shifted_u(u_beta, shift)
            timesteps[stream_name] = (shifted_u * config.num_train_timesteps).to(torch.float32)
            sigmas[stream_name] = shifted_u.to(torch.float32)

        noise = torch.randn(x0.shape, device=device, dtype=torch.float32, generator=generators[stream_name])
        sigma_exp = sigmas[stream_name].view(bsz, *([1] * (x0.ndim - 1)))
        latents[stream_name] = (1.0 - sigma_exp) * x0 + sigma_exp * noise
        targets[stream_name] = noise - x0

    # Only top-level tensors move here. A family whose cond values nest tensors
    # inside dicts moves them itself in its collate/forward.
    cond_list = [
        {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in pair["cond_kwargs"].items()
        }
        for pair in batch
    ]
    pos_cond = config.collate_cond_for_sample_batch(cond_list, device, pad_to_len=pad_to_len)

    return PreparedBatch(
        latents=latents,
        timesteps=timesteps,
        timesteps_for_model={stream_name: config.process_timestep_as_input(t) for stream_name, t in timesteps.items()},
        model=model,
        component_name=component_name,
        guidance_scale=0.0,
        use_cfg=False,
        cfg_batching=False,
        true_cfg_scale=None,
        pos_cond=pos_cond,
        neg_cond=None,
        joint_cond=None,
        advantage=torch.ones(bsz, device=device, dtype=torch.float32),
        extras={"target": targets, "sigmas": sigmas},
    )


def prepare_sft_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatches:
    """The SFT hook: one stage, the training forward on ``sft_batch``'s draw."""
    return PreparedBatches(
        actor=sft_batch(ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len)
    )


def sft_loss_formula(
    ctx: DiffusionLossContext,
    batch: list[dict],
    prepared: PreparedBatch,
    *,
    new_pred: dict[str, torch.Tensor],
    old_pred: dict[str, torch.Tensor] | None,
    ref_pred: dict[str, torch.Tensor] | None,
    teacher_pred: dict[str, torch.Tensor] | None = None,
    teacher_batch: PreparedBatch | None = None,
    actor_forward_pred: dict[str, torch.Tensor] | None = None,
    actor_forward_batch: PreparedBatch | None = None,
    metrics: MetricBuffer,
    optim_step_idx: int,
    train_output_inputs: list,
    write_old_log_prob: bool = False,
    old_log_prob_from_new: bool = False,
) -> torch.Tensor:
    """Per pair, sum each stream's own velocity MSE, so a stream's weight does not depend on its size.

    A stream is supervised when the config predicts it and --fsdp-supervised-streams names it; any other stream is
    still noised and fed to the DiT.
    """
    loss_sum = 0.0
    per_pair_losses = {}
    for stream_name, target in prepared.extras["target"].items():
        if stream_name not in new_pred or stream_name not in ctx.args.fsdp_supervised_streams:
            continue
        # Shapes must match exactly: broadcasting would silently average the wrong rows.
        if new_pred[stream_name].shape != target.shape:
            raise ValueError(
                f"Stream {stream_name!r} prediction shape {tuple(new_pred[stream_name].shape)} "
                f"does not match target shape {tuple(target.shape)}"
            )
        per_pair_losses[stream_name] = (
            (new_pred[stream_name].float() - target).square().reshape(len(batch), -1).mean(dim=1)
        )
        loss_sum = loss_sum + per_pair_losses[stream_name].sum()

    if not per_pair_losses:
        raise ValueError(
            "No supervised SFT streams participated across "
            f"--fsdp-supervised-streams {list(ctx.args.fsdp_supervised_streams)}, "
            f"batch target streams {sorted(prepared.extras['target'])}, "
            f"and model predicted streams {sorted(new_pred)}"
        )

    supervised_streams = set(ctx.args.fsdp_supervised_streams)
    declared_primary = getattr(ctx.train_pipeline_config, "primary_stream", None) or getattr(
        ctx.args, "primary_stream", "visual"
    )
    run_extra_streams = getattr(ctx.args, "forward_extra_streams", None)
    if run_extra_streams is None:
        run_extra_streams = getattr(ctx.train_pipeline_config, "forward_extra_streams", ())
    run_streams = {declared_primary, *run_extra_streams}
    emit_per_stream = len(per_pair_losses) > 1 or (
        len(supervised_streams) > 1
        and (
            len(run_streams) > 1
            or any(name != declared_primary for name in per_pair_losses)
            or bool(supervised_streams - {"visual", "audio"})
        )
    )

    with torch.no_grad():
        metrics.emit_mean("loss", total=loss_sum, count=len(batch))
        num_buckets = ctx.args.log_loss_sigma_bucket
        # Each stream reads the shared index through its own shift, so a bucket holds one stream's sigma.
        for stream_name, stream_losses in per_pair_losses.items():
            # A lone stream's loss is already the total unless this run supervises multiple streams.
            if emit_per_stream:
                metrics.emit_mean(f"loss_{stream_name}", total=stream_losses.sum(), count=len(batch))
            if num_buckets > 0:
                for pair_loss, sigma in zip(stream_losses, prepared.extras["sigmas"][stream_name], strict=True):
                    bucket = min(int(float(sigma) * num_buckets), num_buckets - 1)
                    metrics.emit_mean(sigma_bucket_key(stream_name, bucket, num_buckets), total=pair_loss, count=1)
    return loss_sum
