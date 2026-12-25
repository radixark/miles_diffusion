"""DiffusionART (arXiv:2610.12572, reference code vanzll/DiffusionART) train-input hook and loss formula.

An ODE rollout's steps are Flow-GRPO's train pairs, so Flow-GRPO's conversion and prepare hook serve unchanged.
Per prompt c, the rewards and final x0s of its samples are aggregated into one direction, the reward guidance G(c)
(unrelated to CFG's guidance scale). Every pair then regresses the velocity toward the frozen target
``v_old - G(c)``, where ``v_old`` is the trainer's own prediction before the rollout's first optimizer step.

The guidance, the trust-region mask and the loss are adapted from vanzll/DiffusionART@8ba7cf6
``src/visual_rl/algorithms/{covariance,art}.py`` (Apache-2.0, Copyright 2026 DiffusionART contributors): fp32 and
its order of operations, so on the same inputs, in the same call, both give the same bits.
"""

from __future__ import annotations

import itertools

import torch

from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch
from miles.backends.fsdp_utils.metrics import record_rollout_train_abs_diff
from miles.streams.view import active_stream_groups, iter_stream_views
from miles.utils.iter_utils import group_by
from miles.utils.metric_buffer import MetricBuffer
from miles.utils.train_data_utils import stack_train_pair_field, stack_train_pair_rollout_debug

# Every vanzll/DiffusionART config uses 0.8, and below sigma = 1 it only rescales --diffusion-art-mask-threshold.
_MASK_NOISE_LEVEL = 0.8
# The reference's floor under what it divides by, and its tolerance around sigma = 1.
_EPS = 1e-5


@torch.no_grad()
def reward_guidance(x0: torch.Tensor, rewards: torch.Tensor, samples_per_prompt: int) -> torch.Tensor:
    """Each prompt's reward-x0 covariance at unit RMS (the reference's 1e-5 floor under the divisor), zeros for a
    prompt of equal rewards.

    ``x0`` is ``[P * K, *latent]`` and ``rewards`` ``[P * K]``, a prompt's K samples adjacent; returns
    ``[P, *latent]``. The sums go through ``index_add_`` as the reference's do: ``sum`` rounds differently.
    """
    x = x0.float().flatten(1)
    r = rewards.float()
    num_prompts = len(r) // samples_per_prompt
    prompt = torch.arange(num_prompts).repeat_interleave(samples_per_prompt)

    def per_prompt_sum(values: torch.Tensor) -> torch.Tensor:
        return values.new_zeros(num_prompts, *values.shape[1:]).index_add_(0, prompt, values)

    by_prompt = r.view(num_prompts, samples_per_prompt)
    # The mean of equal rewards can round away from them, and the normalization would scale that noise to unit RMS.
    tied = by_prompt.amax(dim=1) == by_prompt.amin(dim=1)
    centered = torch.where(tied[prompt], 0.0, r - (per_prompt_sum(r) / samples_per_prompt)[prompt])
    mean_abs = per_prompt_sum(centered.abs()) / samples_per_prompt
    covariance = per_prompt_sum(centered[:, None] * x) / (samples_per_prompt - 1)
    signal = covariance / mean_abs[:, None]
    rms = signal.square().mean(dim=1).sqrt()
    # == 0 where the reference tests > 0: a NaN reward stays NaN down to the loss, as under Flow-GRPO, instead of
    # an untrained prompt.
    direction = torch.where((mean_abs == 0)[:, None], 0.0, signal / rms.clamp_min(_EPS)[:, None])
    return direction.reshape(num_prompts, *x0.shape[1:])


def attach_reward_guidance(ctx: DiffusionLossContext, train_pairs: list[dict]) -> list[dict]:
    """Give every pair its prompt's ``reward_guidance`` and deal the rank's samples to the rollout's optimizer
    steps.

    Dealt round-robin, every optimizer step trains an equal share of each prompt's samples, as the reference's
    split does. Supports both single-stream and multi-stream ``separate`` / ``flatten`` groups.
    """
    args = ctx.args
    primary_stream = getattr(args, "primary_stream", "visual")
    groups = active_stream_groups(args, (primary_stream,))
    all_streams = tuple(dict.fromkeys(s for g in groups for s in g.streams))

    samples = list(group_by(train_pairs, key=lambda pair: pair["sample_index"]).values())
    prompts = list(itertools.batched(samples, args.n_samples_per_prompt))
    # A sample's final x0 is its last step's next latent, so the rollout's last step has to be a pair.
    if any(
        len(prompt_samples) != args.n_samples_per_prompt
        or len({sample[0]["prompt"] for sample in prompt_samples}) != 1
        or any(sample[-1]["next_sigma"][s] != 0 for sample in prompt_samples for s in all_streams)
        for prompt_samples in prompts
    ):
        raise ValueError(
            "DiffusionART aggregates the final x0s of all of a prompt's samples on one DP rank: train every "
            "step (--diffusion-num-sde-steps = --diffusion-num-steps), keep --train-dp-split-mode contiguous "
            "and make --rollout-batch-size divisible by the DP size"
        )

    guidance_by_group: dict[str, torch.Tensor] = {}
    for group, view, _, _ in iter_stream_views(groups):
        x0_by_s = {s: torch.stack([sample[-1]["next_latent"][s] for sample in samples]) for s in group.streams}
        x0_g = view.cat_tensor(x0_by_s)
        raw_r = torch.tensor(
            [
                float(sample[0]["raw_reward"][group.name])
                if isinstance(sample[0]["raw_reward"], dict)
                else float(sample[0]["raw_reward"])
                for sample in samples
            ]
        )
        guidance_by_group[group.name] = reward_guidance(x0_g, raw_r, args.n_samples_per_prompt)

    for prompt_idx, prompt_samples in enumerate(prompts):
        shared = {group.name: guidance_by_group[group.name][prompt_idx] for group in groups}
        for pair in itertools.chain.from_iterable(prompt_samples):
            pair["reward_guidance"] = shared

    num_optim_steps = args.num_steps_per_rollout
    return [
        pair
        for optim_step in range(num_optim_steps)
        for sample in samples[optim_step::num_optim_steps]
        for pair in sample
    ]


def sde_step_kl(velocity_gap_energy: torch.Tensor, sigma: torch.Tensor, next_sigma: torch.Tensor) -> torch.Tensor:
    """The KL per element between two velocities' SDE steps; ``velocity_gap_energy`` is ``mean((v - v_old)^2)``.

    An ODE step has no finite KL, so both velocities are scored as FlowSdeStepBackend steps at noise level 0.8:
    their means differ by ``(sigma - next_sigma) (1 + 0.8^2 / 2) (v - v_old)`` under the variance
    ``0.8^2 sigma / (1 - sigma) (sigma - next_sigma)``; at ``sigma = 1``, by ``(sigma - next_sigma) (v - v_old)``
    under the variance ``0.8^2``. An ode stream has no sde backend to ask, hence the closed form, written in the
    reference's order of operations.
    """
    step = next_sigma - sigma
    pure_noise = torch.isclose(sigma, torch.ones_like(sigma), atol=_EPS, rtol=0)
    std = torch.where(
        pure_noise,
        torch.full_like(sigma, _MASK_NOISE_LEVEL),
        (_MASK_NOISE_LEVEL**2 * sigma / (1 - sigma).clamp_min(_EPS) * (-step)).clamp_min(0).sqrt(),
    )
    mean_gain = torch.where(pure_noise, step, step * (1 + 0.5 * _MASK_NOISE_LEVEL**2))
    return mean_gain.square() * velocity_gap_energy / (2 * std.square().clamp_min(_EPS**2))


def art_loss_formula(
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
    """``sigma * mean((v_old - G(c) - v_new)^2)`` per pair, zero for a pair the trust region masks.

    The recompute pass (``write_old_log_prob``) runs before the rollout's first optimizer step and stores each
    pair's ``velocity_old``; the first step's own forward is still ``v_old`` (``old_log_prob_from_new``). A pair is
    masked when its velocity has moved from ``v_old`` by --diffusion-art-mask-threshold and the update would push
    it further out; masked pairs and pairs of a prompt without guidance stay in the mean.
    """
    primary_stream = getattr(ctx.args, "primary_stream", "visual")
    groups = active_stream_groups(ctx.args, (primary_stream,))
    all_streams = tuple(dict.fromkeys(s for g in groups for s in g.streams))

    if write_old_log_prob:
        for i, pair in enumerate(batch):
            pair["velocity_old"] = {s: new_pred[s][i].float().cpu() for s in all_streams}
        return None

    velocity_old_by_stream = (
        {s: new_pred[s].float().detach() for s in all_streams}
        if old_log_prob_from_new
        else stack_train_pair_field(batch, "velocity_old", ctx.device)
    )
    guidance_by_group = stack_train_pair_field(batch, "reward_guidance", ctx.device)
    bsz = len(batch)
    multi = len(groups) > 1 or any(len(g.streams) > 1 for g in groups)

    total_loss_sum: torch.Tensor | None = None
    for group, view, _, suffix in iter_stream_views(groups):
        velocity = view.cat_tensor(new_pred, dtype=torch.float32)
        velocity_old = view.cat_tensor(velocity_old_by_stream, dtype=torch.float32)
        guidance = guidance_by_group[group.name]
        per_pair_shape = (-1,) + (1,) * (velocity.ndim - 1)

        # The reference normalizes the guidance once more where it uses it; the DiT predicts noise - x0, so the target
        # that moves x0 along G(c) is v_old - G(c).
        guidance_rms = guidance.square().flatten(1).mean(dim=1).sqrt()
        residual = (velocity_old - guidance / guidance_rms.clamp_min(_EPS).reshape(per_pair_shape)).detach() - velocity
        with torch.no_grad():
            velocity_gap = velocity - velocity_old
            if view.is_singleton:
                s0 = group.streams[0]
                kl = sde_step_kl(
                    velocity_gap.square().flatten(1).mean(dim=1),
                    prepared.extras["sigmas"][s0],
                    prepared.extras["next_sigmas"][s0],
                )
            else:
                per_stream_kl = {
                    s: sde_step_kl(
                        (new_pred[s].float() - velocity_old_by_stream[s].float()).square().flatten(1).mean(dim=1),
                        prepared.extras["sigmas"][s],
                        prepared.extras["next_sigmas"][s],
                    )
                    for s in group.streams
                }
                kl = view.combine_mean_scalar(per_stream_kl, new_pred)
            has_guidance = guidance_rms != 0
            moves_outward = (velocity_gap * residual).flatten(1).mean(dim=1) > 0
            masked = has_guidance & moves_outward & (kl >= ctx.args.diffusion_art_mask_threshold)

        if view.is_singleton:
            sigma = prepared.extras["sigmas"][group.streams[0]]
            pair_loss = sigma * residual.square().flatten(1).mean(dim=1)
        else:
            sigma_elem = view.cat_broadcast(prepared.extras["sigmas"], new_pred, dtype=torch.float32)
            pair_loss = (sigma_elem * residual.square()).flatten(1).mean(dim=1)
        group_loss_sum = torch.where(has_guidance & ~masked, pair_loss, 0.0).sum()
        weighted_group = group.loss_weight * group_loss_sum if group.loss_weight != 1.0 else group_loss_sum
        total_loss_sum = weighted_group if total_loss_sum is None else total_loss_sum + weighted_group

        with torch.no_grad():
            metrics.emit_mean("art_guided_frac", total=has_guidance.sum(), count=bsz)
            metrics.emit_mean("art_masked_frac", total=masked.sum(), count=bsz)
            metrics.emit_mean("art_step_kl", total=kl.sum(), count=bsz)
            if suffix is not None:
                metrics.emit_mean(f"loss_{suffix}", total=group_loss_sum, count=bsz)
                metrics.emit_mean(f"art_guided_frac_{suffix}", total=has_guidance.sum(), count=bsz)
                metrics.emit_mean(f"art_masked_frac_{suffix}", total=masked.sum(), count=bsz)
                metrics.emit_mean(f"art_step_kl_{suffix}", total=kl.sum(), count=bsz)

    assert total_loss_sum is not None
    with torch.no_grad():
        metrics.emit_mean("loss", total=total_loss_sum, count=bsz)
        for s in all_streams:
            rollout_model_output = stack_train_pair_rollout_debug(batch, "rollout_step_model_output", s)
            if rollout_model_output is not None:
                record_rollout_train_abs_diff(
                    metrics,
                    "model_output",
                    velocity_old_by_stream[s].float(),
                    rollout_model_output.to(device=ctx.device, dtype=torch.float32),
                    stream=s if multi else None,
                )

    return total_loss_sum
