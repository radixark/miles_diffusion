"""SFT batch preparation and loss formula (rectified-flow velocity MSE)."""

from __future__ import annotations

import torch
import torch.nn as nn

from miles.backends.fsdp_utils.loss_hub.types import (
    DiffusionLossContext,
    FlowNoiseSchedule,
    PreparedBatch,
    PreparedBatches,
)
from miles.backends.fsdp_utils.metrics import sigma_bucket_key
from miles.streams.view import active_stream_groups, iter_stream_views
from miles.utils.hash_utils import stable_hash
from miles.utils.metric_buffer import MetricBuffer


def select_component(
    ctx: DiffusionLossContext, noise_schedule: FlowNoiseSchedule, device: torch.device, *, microbatch_id: int
) -> tuple[str, nn.Module, torch.Tensor]:
    """Pick one rank-aligned DiT component and the indices of the grid points it serves."""
    config = ctx.train_pipeline_config
    timesteps = noise_schedule.timesteps.tolist()
    component_for_timestep = getattr(config, "component_for_timestep", None)
    if len(ctx.models) == 1:
        component_name, model = next(iter(ctx.models.items()))
        if component_for_timestep is None:
            return component_name, model, torch.arange(len(timesteps), device=device)
    else:
        # dp_rank stays out of this seed: every rank must forward the same expert.
        expert_generator = torch.Generator().manual_seed(
            stable_hash("expert", int(ctx.args.seed), ctx.rollout_id, microbatch_id)
        )
        drawn = int(torch.randint(len(timesteps), (1,), generator=expert_generator))
        component_name = component_for_timestep(timesteps[drawn])
        model = ctx.models[component_name]
    served = [i for i, timestep in enumerate(timesteps) if component_for_timestep(timestep) == component_name]
    return component_name, model, torch.tensor(served, device=device)


def _build_stream_generators(
    stream_names: list[str],
    device: torch.device,
    seed_parts: tuple,
    *,
    primary_stream: str = "visual",
) -> dict[str, torch.Generator]:
    # The primary stream keeps the single-stream seed, so single-stream runs draw as before; other streams add their
    # name, so adding a stream never changes another stream's noise.
    return {
        stream_name: torch.Generator(device=device).manual_seed(
            stable_hash(*seed_parts) if stream_name == primary_stream else stable_hash(*seed_parts, stream_name)
        )
        for stream_name in stream_names
    }


def sft_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
    grid_index_range: tuple[int, int] | None = None,
    draw: str = "sample",
    seed_by_sample: bool = False,
) -> PreparedBatch:
    """Corrupt every latent stream at one shared grid index, each through its own shifted grid; CFG-free cached cond.

    The visual grid picks the DiT component and the index is drawn uniformly from the points it serves, within
    ``grid_index_range`` (inclusive) when given. Sharing the index pairs the streams' sigmas as inference steps them,
    one step index read through each stream's shift. ``microbatch_id`` and ``ctx.dp_rank`` seed the draws by default;
    ``seed_by_sample=True`` seeds each pair by its ``sample_index`` instead, so a sample draws the same on any rank
    and at any micro-batch position. ``draw`` names the draw: a second draw on the same micro-batch (DMD2's scoring
    draw) passes its own name and gets its own noise. ``optim_step_idx`` is part of every prepare hook's signature and
    unused here.
    """
    device = ctx.device
    config = ctx.train_pipeline_config
    bsz = len(batch)
    stream_names = sorted(batch[0]["latent"])
    if any(sorted(pair["latent"]) != stream_names for pair in batch):
        raise ValueError(f"Every sample in an SFT microbatch must have the latent streams {stream_names}")

    primary_stream = getattr(config, "primary_stream", None) or getattr(ctx.args, "primary_stream", "visual")
    noise_schedules = {
        stream_name: FlowNoiseSchedule.shifted(ctx.args.fsdp_flow_shift[stream_name], config.num_train_timesteps)
        for stream_name in stream_names
    }
    component_name, model, primary_pool = select_component(
        ctx, noise_schedules[primary_stream], device, microbatch_id=microbatch_id
    )
    if grid_index_range is not None:
        primary_pool = primary_pool[(primary_pool >= grid_index_range[0]) & (primary_pool <= grid_index_range[1])]

    x0_by_stream = {
        stream_name: torch.stack([pair["latent"][stream_name] for pair in batch]).to(
            device=device, dtype=torch.float32
        )
        for stream_name in stream_names
    }
    if seed_by_sample:
        generators_by_pair = [
            _build_stream_generators(
                stream_names,
                device,
                (draw, int(ctx.args.seed), ctx.rollout_id, "sample", pair["sample_index"]),
                primary_stream=primary_stream,
            )
            for pair in batch
        ]
        idx = primary_pool[
            torch.cat(
                [
                    torch.randint(len(primary_pool), (1,), device=device, generator=generators[primary_stream])
                    for generators in generators_by_pair
                ]
            )
        ]
        noise_by_stream = {
            stream_name: torch.stack(
                [
                    torch.randn(
                        x0_by_stream[stream_name].shape[1:],
                        device=device,
                        dtype=torch.float32,
                        generator=generators[stream_name],
                    )
                    for generators in generators_by_pair
                ]
            )
            for stream_name in stream_names
        }
    else:
        generators = _build_stream_generators(
            stream_names,
            device,
            (draw, int(ctx.args.seed), ctx.rollout_id, microbatch_id, ctx.dp_rank),
            primary_stream=primary_stream,
        )
        idx = primary_pool[torch.randint(len(primary_pool), (bsz,), device=device, generator=generators[primary_stream])]
        noise_by_stream = {
            stream_name: torch.randn(
                x0_by_stream[stream_name].shape,
                device=device,
                dtype=torch.float32,
                generator=generators[stream_name],
            )
            for stream_name in stream_names
        }

    latents, timesteps, sigmas, targets = {}, {}, {}, {}
    for stream_name in stream_names:
        x0 = x0_by_stream[stream_name]
        noise = noise_by_stream[stream_name]
        noise_schedule = noise_schedules[stream_name]
        timesteps[stream_name] = noise_schedule.timesteps.to(device=device, dtype=torch.float32)[idx]
        sigmas[stream_name] = noise_schedule.sigmas.to(device=device, dtype=torch.float32)[idx]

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
    targets = prepared.extras["target"]
    available = [
        s for s in targets if s in new_pred and s in ctx.args.fsdp_supervised_streams
    ]
    for stream_name in available:
        # Shapes must match exactly: broadcasting would silently average the wrong rows.
        if new_pred[stream_name].shape != targets[stream_name].shape:
            raise ValueError(
                f"Stream {stream_name!r} prediction shape {tuple(new_pred[stream_name].shape)} "
                f"does not match target shape {tuple(targets[stream_name].shape)}"
            )

    raw_groups = active_stream_groups(ctx.args, tuple(available))
    available_set = set(available)
    active_groups = []
    for group in raw_groups:
        kept = tuple(s for s in group.streams if s in available_set)
        if kept:
            active_groups.append(
                group if kept == group.streams else type(group)(name=group.name, streams=kept, loss_weight=group.loss_weight)
            )

    loss_sum: torch.Tensor | float = 0.0
    per_pair_losses = {
        stream_name: (new_pred[stream_name].float() - targets[stream_name]).square().reshape(len(batch), -1).mean(dim=1)
        for stream_name in available
    }
    group_losses: dict[str, torch.Tensor] = {}
    for group, view, _, suffix in iter_stream_views(active_groups):
        if view.is_singleton:
            g_loss = per_pair_losses[group.streams[0]]
        else:
            pred_g = view.cat_tensor(new_pred, dtype=torch.float32)
            tgt_g = view.cat_tensor(targets, dtype=torch.float32)
            g_loss = (pred_g - tgt_g).square().reshape(len(batch), -1).mean(dim=1)
        group_losses[group.name] = g_loss
        weighted_sum = group.loss_weight * g_loss.sum() if group.loss_weight != 1.0 else g_loss.sum()
        loss_sum = loss_sum + weighted_sum

    with torch.no_grad():
        metrics.emit_mean("loss", total=loss_sum, count=len(batch))
        num_buckets = ctx.args.log_loss_sigma_bucket
        # Each stream reads the shared index through its own shift, so a bucket holds one stream's sigma.
        for stream_name, stream_losses in per_pair_losses.items():
            # A lone stream's loss is already the total.
            if len(per_pair_losses) > 1:
                metrics.emit_mean(f"loss_{stream_name}", total=stream_losses.sum(), count=len(batch))
            if num_buckets > 0:
                for pair_loss, sigma in zip(stream_losses, prepared.extras["sigmas"][stream_name], strict=True):
                    bucket = min(int(float(sigma) * num_buckets), num_buckets - 1)
                    metrics.emit_mean(sigma_bucket_key(stream_name, bucket, num_buckets), total=pair_loss, count=1)
        for group_name, g_loss in group_losses.items():
            if group_name not in per_pair_losses:
                metrics.emit_mean(f"loss_{group_name}", total=g_loss.sum(), count=len(batch))
    return loss_sum
