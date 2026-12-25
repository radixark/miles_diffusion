"""Flow-GRPO batch preparation and loss formula."""

from __future__ import annotations

import functools
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from miles.backends.fsdp_utils.loss_hub.score_centering import (
    score_centering_term,
    score_centering_term_multistream,
)
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.backends.fsdp_utils.metrics import (
    record_prev_mean_diff_over_noise_std,
    record_rollout_train_abs_diff,
    shape_metric_keys,
)
from miles.streams.view import LogicalStreamView, active_stream_groups, iter_stream_views
from miles.utils.metric_buffer import MetricBuffer
from miles.streams.groups import StreamGroup
from miles.utils.train_data_utils import stack_train_pair_field, stack_train_pair_rollout_debug

if TYPE_CHECKING:
    from miles.backends.fsdp_utils.sde_step_backend import SdeStepOutput


def _stream_weights(latents: dict[str, torch.Tensor]) -> dict[str, float]:
    """Each stream's share of a pair's latent elements; a lone stream's is exactly 1.0."""
    element_counts = {stream_name: latent[0].numel() for stream_name, latent in latents.items()}
    total = sum(element_counts.values())
    return {stream_name: count / total for stream_name, count in element_counts.items()}


def _combine_streams(value_by_stream: dict[str, torch.Tensor], stream_weights: dict[str, float]) -> torch.Tensor:
    """Weight each stream's value by its weight and add them."""
    # Weight first, then add: multiplying by 1.0 keeps a lone stream's values bit for bit.
    return functools.reduce(
        torch.add, (weight * value_by_stream[stream_name] for stream_name, weight in stream_weights.items())
    )


def flow_grpo_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatch:
    """Stack each latent stream's SDE-pair fields and build CFG conditioning (guidance from args).

    The pairs carry their own noise, so ``microbatch_id`` and ``optim_step_idx`` are part of every prepare hook's
    signature and unused here.
    """
    args = ctx.args
    device = ctx.device
    config = ctx.train_pipeline_config
    bsz = len(batch)

    latents = stack_train_pair_field(batch, "latent", device)
    next_latents = stack_train_pair_field(batch, "next_latent", device)
    timesteps = stack_train_pair_field(batch, "timestep", device)
    sigmas = stack_train_pair_field(batch, "sigma", device)
    next_sigmas = stack_train_pair_field(batch, "next_sigma", device)
    sigma_max = stack_train_pair_field(batch, "sigma_max", device)
    log_prob_old = stack_train_pair_field(batch, "log_prob_old", device)
    # Only a labeled pair carries the rollout log-prob the per-bucket drift reads (the conversion writes it beside
    # rollout_shape_labels), and check_single_shape keeps a micro-batch all labeled or all not. Declared buckets do not
    # imply it: a group that drew nothing, e.g. a family with lengths alone at a row without num_frames, has none.
    log_prob_rollout = (
        stack_train_pair_field(batch, "log_prob_rollout", device) if "log_prob_rollout" in batch[0] else None
    )
    if isinstance(batch[0]["advantage"], dict):
        advantage: torch.Tensor | dict[str, torch.Tensor] = {
            group_name: torch.clamp(
                torch.tensor([float(pair["advantage"][group_name]) for pair in batch], device=device, dtype=torch.float32),
                -args.diffusion_adv_clip_max,
                args.diffusion_adv_clip_max,
            )
            for group_name in batch[0]["advantage"]
        }
    else:
        advantage = torch.tensor(
            [float(pair["advantage"]) for pair in batch],
            device=device,
            dtype=torch.float32,
        )
        advantage = torch.clamp(advantage, -args.diffusion_adv_clip_max, args.diffusion_adv_clip_max)

    guidance_scale = args.diffusion_guidance_scale
    true_cfg_scale = args.diffusion_true_cfg_scale
    cfg_scale = true_cfg_scale if true_cfg_scale is not None else guidance_scale
    use_cfg = cfg_scale > 1.0  # matches sglang do_cfg: guidance<=1 runs single-branch

    if len(ctx.models) == 1:
        component_name, model = next(iter(ctx.models.items()))
    else:
        # Only multi-DiT families route timesteps to a phase; the primary stream's timesteps pick it.
        phase_timesteps = timesteps[args.primary_stream]
        components = {config.component_for_timestep(t) for t in phase_timesteps.tolist()}
        if len(components) > 1:
            raise ValueError(
                f"Micro-batch mixes denoising phases {sorted(components)}; set "
                "--micro-batch-size 1 so each forward is phase-pure (one DiT, one CFG scale)."
            )
        component_name = components.pop()
        model = ctx.models[component_name]
        guidance_scale = config.select_guidance_scale(
            float(phase_timesteps[0]),
            guidance_scale,
            args.diffusion_guidance_scale_2,
        )

    timesteps_for_model = {
        stream_name: config.process_timestep_as_input(stream_timesteps)
        for stream_name, stream_timesteps in timesteps.items()
    }

    pos_list = [config.prepare_cond_kwargs(batch[i]["denoising_env"].pos_cond_kwargs, device) for i in range(bsz)]
    neg_list = (
        [config.prepare_cond_kwargs(batch[i]["denoising_env"].neg_cond_kwargs, device) for i in range(bsz)]
        if use_cfg
        else None
    )
    cfg_batching = use_cfg and config.cfg_batching
    joint_cond = pos_cond = neg_cond = None
    if cfg_batching:
        joint_cond = config.collate_cond_for_sample_batch(pos_list + neg_list, device, pad_to_len=pad_to_len)
    else:
        pos_cond = config.collate_cond_for_sample_batch(pos_list, device, pad_to_len=pad_to_len)
        if use_cfg and neg_list is not None:
            neg_cond = config.collate_cond_for_sample_batch(neg_list, device, pad_to_len=pad_to_len)

    return PreparedBatch(
        latents=latents,
        timesteps=timesteps,
        timesteps_for_model=timesteps_for_model,
        model=model,
        component_name=component_name,
        guidance_scale=guidance_scale,
        use_cfg=use_cfg,
        cfg_batching=cfg_batching,
        true_cfg_scale=true_cfg_scale if use_cfg else None,
        pos_cond=pos_cond,
        neg_cond=neg_cond,
        joint_cond=joint_cond,
        advantage=advantage,
        extras={
            "next_latents": next_latents,
            "sigmas": sigmas,
            "next_sigmas": next_sigmas,
            "sigma_max": sigma_max,
            "log_prob_old": log_prob_old,
            "log_prob_rollout": log_prob_rollout,
        },
    )


def prepare_flow_grpo_batch(
    ctx: DiffusionLossContext,
    batch: list[dict],
    *,
    microbatch_id: int,
    optim_step_idx: int,
    pad_to_len: int | None = None,
) -> PreparedBatches:
    """The Flow-GRPO hook: one stage, the training forward on the stacked SDE pairs."""
    return PreparedBatches(
        actor=flow_grpo_batch(
            ctx, batch, microbatch_id=microbatch_id, optim_step_idx=optim_step_idx, pad_to_len=pad_to_len
        )
    )


def flow_grpo_loss_formula(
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
) -> torch.Tensor | None:
    """SDE log-prob + PPO-clip (+ optional KL vs ``ref_pred``). Actor owns DiT forward.

    One step's action is every scored stream's next latent; given the current latents the streams' transitions are
    independent, so the action's per-element mean log-prob is the streams' means weighted by element count;
    --diffusion-log-prob-weight replaces those weights, and the ratio is then no longer the action's. An ode stream
    steps without noise: it conditions the forward and carries no log-prob, so it is not scored.
    """
    args = ctx.args
    clip_range = args.diffusion_clip_range
    positive_kl_betas = {stream_name: beta for stream_name, beta in args.diffusion_kl_beta.items() if beta > 0}

    next_latents = prepared.extras["next_latents"]
    scored_latents = {
        stream_name: latents
        for stream_name, latents in prepared.latents.items()
        if stream_name in args.sde_step_backend_path
    }
    stream_weights = (
        _stream_weights(scored_latents) if args.diffusion_log_prob_weight is None else args.diffusion_log_prob_weight
    )

    def sde_step_logprob_by_stream(
        pred: dict[str, torch.Tensor], stream_names: Iterable[str]
    ) -> dict[str, SdeStepOutput]:
        return {
            stream_name: ctx.sde_backends[stream_name].sde_step_logprob(
                pred[stream_name].float(),
                scored_latents[stream_name].float(),
                prev_sample=next_latents[stream_name].float(),
                noise_level=args.diffusion_noise_level[stream_name],
                sigmas=prepared.extras["sigmas"][stream_name],
                next_sigmas=prepared.extras["next_sigmas"][stream_name],
                sigma_max=prepared.extras["sigma_max"][stream_name],
            )
            for stream_name in stream_names
        }

    step_outs = sde_step_logprob_by_stream(new_pred, scored_latents)
    log_prob_new_by_stream = {stream_name: step_out.log_prob for stream_name, step_out in step_outs.items()}

    if write_old_log_prob:
        per_pair_log_probs = zip(*log_prob_new_by_stream.values(), strict=True)
        for pair, log_probs in zip(batch, per_pair_log_probs, strict=True):
            pair["log_prob_old"] = {
                stream_name: log_prob.cpu()
                for stream_name, log_prob in zip(log_prob_new_by_stream, log_probs, strict=True)
            }
        return None

    log_prob_old_by_stream = (
        {stream_name: log_prob.detach() for stream_name, log_prob in log_prob_new_by_stream.items()}
        if old_log_prob_from_new
        else prepared.extras["log_prob_old"]
    )
    rollout_prev_means = {}
    for stream_name, step_out in step_outs.items():
        rollout_prev_mean = stack_train_pair_rollout_debug(batch, "rollout_step_prev_sample_mean", stream_name)
        if rollout_prev_mean is not None:
            rollout_prev_means[stream_name] = rollout_prev_mean.to(
                device=step_out.prev_mean.device, dtype=torch.float32
            )

    ref_step_outs: dict[str, SdeStepOutput] = {}
    if positive_kl_betas:
        if ref_pred is None:
            raise ValueError("Flow-GRPO KL requires a reference DiT forward; set --ref-mode lora_base or ref")
        ref_step_outs = sde_step_logprob_by_stream(
            ref_pred, [stream_name for stream_name in positive_kl_betas if stream_name in scored_latents]
        )

    groups = active_stream_groups(args, tuple(scored_latents), default_flatten=True)
    bsz = len(batch)
    total_loss_sum: torch.Tensor | None = None
    total_policy_loss_sum: torch.Tensor | None = None
    kl_sum_by_stream: dict[str, torch.Tensor] = {}
    covered_kl_streams: set[str] = set()

    def _stream_kl_sum(stream_name: str) -> torch.Tensor:
        if stream_name in kl_sum_by_stream:
            return kl_sum_by_stream[stream_name]
        step_out = step_outs.get(stream_name)
        if step_out is not None:
            kl_per_pair = ((step_out.prev_mean - ref_step_outs[stream_name].prev_mean) ** 2).mean(
                dim=tuple(range(1, step_out.prev_mean.ndim)),
                keepdim=True,
            ) / (2 * step_out.std_dev_t**2)
        else:
            velocity_diff = new_pred[stream_name].float() - ref_pred[stream_name].float()
            kl_per_pair = (velocity_diff**2).mean(dim=tuple(range(1, velocity_diff.ndim)))
        kl_sum_by_stream[stream_name] = kl_per_pair.sum()
        return kl_sum_by_stream[stream_name]

    log_prob_new_first: torch.Tensor | None = None
    log_prob_old_first: torch.Tensor | None = None

    for group, _view, group_adv, suffix in iter_stream_views(groups, prepared.advantage):
        scored_in_group = tuple(s for s in group.streams if s in scored_latents)
        if not scored_in_group:
            continue
        scored_view = LogicalStreamView(StreamGroup(group.name, scored_in_group))
        if args.diffusion_log_prob_weight is not None:
            if len(groups) > 1:
                raise ValueError(
                    "--diffusion-log-prob-weight is only valid when scored streams share one joint ratio "
                    "(--stream-mode flatten); use --stream-loss-weight with --stream-mode separate"
                )
            g_weights = {s: args.diffusion_log_prob_weight[s] for s in scored_in_group}
            log_prob_new = _combine_streams(log_prob_new_by_stream, g_weights)
            log_prob_old = _combine_streams(log_prob_old_by_stream, g_weights)
        elif len(scored_in_group) == 1:
            s0 = scored_in_group[0]
            log_prob_new = log_prob_new_by_stream[s0]
            log_prob_old = log_prob_old_by_stream[s0]
        else:
            g_weights = _stream_weights({s: scored_latents[s] for s in scored_in_group})
            log_prob_new = _combine_streams(log_prob_new_by_stream, g_weights)
            log_prob_old = _combine_streams(log_prob_old_by_stream, g_weights)

        if log_prob_new_first is None:
            log_prob_new_first = log_prob_new
            log_prob_old_first = log_prob_old

        ratio = torch.exp(log_prob_new - log_prob_old)
        unclipped = -group_adv * ratio
        clipped = -group_adv * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
        per_pair_loss = torch.maximum(unclipped, clipped)

        if args.diffusion_score_centering:
            sc_suffix = suffix if getattr(args, "stream_groups", None) else None
            if len(scored_in_group) == 1:
                s0 = scored_in_group[0]
                per_pair_loss = per_pair_loss + score_centering_term(
                    batch,
                    step_outs[s0],
                    rollout_prev_means.get(s0),
                    stream_name=s0,
                    next_latents=next_latents[s0],
                    log_ratio=log_prob_new - log_prob_old,
                    advantage=group_adv,
                    clip_range=clip_range,
                    loss_dtype=per_pair_loss.dtype,
                    metrics=metrics,
                    metric_suffix=sc_suffix,
                )
            else:
                per_pair_loss = per_pair_loss + score_centering_term_multistream(
                    batch,
                    view=scored_view,
                    step_outs=step_outs,
                    rollout_prev_means=rollout_prev_means,
                    next_latents=next_latents,
                    log_ratio=log_prob_new - log_prob_old,
                    advantage=group_adv,
                    clip_range=clip_range,
                    loss_dtype=per_pair_loss.dtype,
                    metrics=metrics,
                    metric_suffix=sc_suffix,
                )

        group_policy_sum = per_pair_loss.sum()
        group_loss_sum = group_policy_sum
        group_kl_sum = group_policy_sum.new_zeros(())
        for s in group.streams:
            if s in positive_kl_betas:
                covered_kl_streams.add(s)
                s_kl = _stream_kl_sum(s)
                group_kl_sum = group_kl_sum + s_kl
                group_loss_sum = group_loss_sum + positive_kl_betas[s] * s_kl

        weighted_group_loss = group.loss_weight * group_loss_sum if group.loss_weight != 1.0 else group_loss_sum
        total_loss_sum = weighted_group_loss if total_loss_sum is None else total_loss_sum + weighted_group_loss
        total_policy_loss_sum = (
            group_policy_sum if total_policy_loss_sum is None else total_policy_loss_sum + group_policy_sum
        )

        with torch.no_grad():
            metrics.emit_mean("loss_abs_mean", total=per_pair_loss.abs().sum(), count=bsz)
            metrics.emit_mean("adv_abs_mean", total=group_adv.abs().sum(), count=bsz)
            metrics.emit_mean("ratio_abs_minus_1", total=(ratio - 1.0).abs().sum(), count=bsz)
            metrics.emit_mean("approx_kl", total=0.5 * ((log_prob_new - log_prob_old) ** 2).sum(), count=bsz)
            metrics.emit_mean("clipfrac", total=(torch.abs(ratio - 1.0) > clip_range).float().sum(), count=bsz)
            log_prob_abs_diff_sum = torch.abs(log_prob_new - log_prob_old).sum()
            metrics.emit_mean("log_prob_mean_abs_diff", total=log_prob_abs_diff_sum, count=bsz)
            if len(ctx.models) > 1:
                metrics.emit_mean(
                    f"log_prob_mean_abs_diff_{prepared.component_name}",
                    total=log_prob_abs_diff_sum,
                    count=bsz,
                )
            if suffix is not None and getattr(args, "stream_groups", None):
                metrics.emit_mean(f"loss_{suffix}", total=group_loss_sum, count=bsz)
                metrics.emit_mean(f"policy_loss_{suffix}", total=group_policy_sum, count=bsz)
                metrics.emit_mean(f"adv_abs_mean_{suffix}", total=group_adv.abs().sum(), count=bsz)
                metrics.emit_mean(f"ratio_abs_minus_1_{suffix}", total=(ratio - 1.0).abs().sum(), count=bsz)
                metrics.emit_mean(f"approx_kl_{suffix}", total=0.5 * ((log_prob_new - log_prob_old) ** 2).sum(), count=bsz)
                metrics.emit_mean(f"clipfrac_{suffix}", total=(torch.abs(ratio - 1.0) > clip_range).float().sum(), count=bsz)
                if len(scored_in_group) > 1:
                    metrics.emit_mean(f"log_prob_mean_abs_diff_{suffix}", total=log_prob_abs_diff_sum, count=bsz)
                    if positive_kl_betas:
                        metrics.emit_mean(f"kl_loss_{suffix}", total=group_kl_sum, count=bsz)

    # Any ODE / non-group stream with positive KL beta (e.g. an audio stream regularized while visual is scored).
    extra_kl_streams = [s for s in positive_kl_betas if s not in covered_kl_streams]
    for s in extra_kl_streams:
        s_kl = _stream_kl_sum(s)
        total_loss_sum = total_loss_sum + positive_kl_betas[s] * s_kl

    loss_sum = total_loss_sum
    kl_sum = (
        functools.reduce(torch.add, kl_sum_by_stream.values())
        if kl_sum_by_stream
        else loss_sum.new_zeros(())
    )

    with torch.no_grad():
        metrics.emit_mean("loss", total=loss_sum, count=bsz)
        metrics.emit_mean("policy_loss", total=total_policy_loss_sum, count=bsz)
        metrics.emit_mean("kl_loss", total=kl_sum, count=bsz)
        if len(prepared.latents) > 1:
            for stream_name, stream_kl_sum in kl_sum_by_stream.items():
                metrics.emit_mean(f"kl_loss_{stream_name}", total=stream_kl_sum, count=bsz)
        metrics.emit_mean("log_prob_new_idx_0", total=log_prob_new_first[0], count=1)
        metrics.emit_mean("log_prob_old_idx_0", total=log_prob_old_first[0], count=1)
        # Compare against the original rollout log-prob because recompute can replace log_prob_old.
        shape_keys = shape_metric_keys(
            "log_prob_mean_abs_diff",
            batch[0],
            resolutions=args.diffusion_resolution_bucket_list,
            num_frames=args.diffusion_num_frames_bucket_list,
        )
        if shape_keys:
            log_prob_new_all = _combine_streams(log_prob_new_by_stream, stream_weights)
            log_prob_rollout = _combine_streams(prepared.extras["log_prob_rollout"], stream_weights)
            for key in shape_keys:
                metrics.emit_mean(key, total=torch.abs(log_prob_new_all - log_prob_rollout).sum(), count=bsz)

        # Every stream reports under the same keys: a mean over the streams' pairs or elements, a max over all.
        multi_stream = len(prepared.latents) > 1
        for stream_name in prepared.latents:
            step_out = step_outs.get(stream_name)
            if step_out is not None and multi_stream:
                stream_log_prob_abs_diff = torch.abs(step_out.log_prob - log_prob_old_by_stream[stream_name])
                metrics.emit_mean(
                    f"log_prob_mean_abs_diff_{stream_name}", total=stream_log_prob_abs_diff.sum(), count=bsz
                )

            if stream_name in rollout_prev_means:
                record_prev_mean_diff_over_noise_std(
                    metrics, rollout_prev_means[stream_name], step_out.prev_mean, step_out.noise_std
                )

            rollout_model_output = stack_train_pair_rollout_debug(batch, "rollout_step_model_output", stream_name)
            if rollout_model_output is not None:
                record_rollout_train_abs_diff(
                    metrics,
                    "model_output",
                    new_pred[stream_name].float(),
                    rollout_model_output.to(device=ctx.device, dtype=torch.float32),
                    component=prepared.component_name if len(ctx.models) > 1 else None,
                    stream=stream_name if multi_stream else None,
                )

    return loss_sum
