"""DiffusionART (arXiv:2610.12572, reference code vanzll/DiffusionART) train-input hook and loss formula.

An ODE rollout's steps are Flow-GRPO's train pairs, converted with ``miles.ray.data_conversion_hub.art`` to attach
each sample's terminal ``final_x0``; Flow-GRPO's prepare hook serves unchanged.
Per prompt c and optimization `StreamView`, the raw rewards and final x0s of its samples are aggregated into one
direction, the reward guidance G(c) (unrelated to CFG's guidance scale). Every pair then regresses the velocity
toward the frozen target ``v_old - G(c)``, where ``v_old`` is the trainer's own prediction before the rollout's
first optimizer step.

The guidance, the trust-region mask and the loss are adapted from vanzll/DiffusionART@8ba7cf6
``src/visual_rl/algorithms/{covariance,art}.py`` (Apache-2.0, Copyright 2026 DiffusionART contributors): fp32 and
its order of operations, so on the same inputs, in the same call, both give the same bits.
"""

from __future__ import annotations

import itertools

import torch

from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch
from miles.backends.fsdp_utils.metrics import emit_stream_view_means, record_rollout_train_abs_diff
from miles.utils.iter_utils import group_by
from miles.utils.metric_buffer import MetricBuffer
from miles.utils.train_data_utils import stack_train_pair_field, stack_train_pair_rollout_debug

# Every vanzll/DiffusionART config uses 0.8, and below sigma = 1 it only rescales --diffusion-art-mask-threshold.
_MASK_NOISE_LEVEL = 0.8
# The reference's floor under what it divides by, and its tolerance around sigma = 1.
_EPS = 1e-5

ART_STREAM_VIEW_METRIC_KEYS: tuple[str, ...] = (
    "art_guided_frac",
    "art_masked_frac",
    "art_step_kl",
    "art_reference_mse",
)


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
    """Give every pair its prompt's per-view ``reward_guidance`` and deal the rank's samples to optimizer steps."""
    args = ctx.args
    supervised_streams = args.fsdp_supervised_streams
    stream_views = args.stream_views
    samples = list(group_by(train_pairs, key=lambda pair: pair["sample_index"]).values())
    prompts = list(itertools.batched(samples, args.n_samples_per_prompt))
    # Each sample's pairs carry its prompt-level final_x0 from data_conversion_hub/art.py.
    if any(
        len(prompt_samples) != args.n_samples_per_prompt
        or len({sample[0]["prompt"] for sample in prompt_samples}) != 1
        or any("final_x0" not in sample[0] for sample in prompt_samples)
        for prompt_samples in prompts
    ):
        raise ValueError(
            "DiffusionART aggregates the final x0s of all of a prompt's samples on one DP rank: keep "
            "--train-dp-split-mode contiguous, make --rollout-batch-size divisible by the DP size, "
            "and convert samples with miles.ray.data_conversion_hub.art.expand_samples_to_train_pairs"
        )
    final_x0_by_stream = {
        stream_name: torch.stack([sample[0]["final_x0"][stream_name] for sample in samples])
        for stream_name in supervised_streams
    }
    for pair in train_pairs:
        pair.pop("final_x0", None)
    guidance_by_stream_view = {
        view.name: reward_guidance(
            view.cat_tensor(final_x0_by_stream),
            torch.tensor([float(sample[0]["view_reward"][view.name]) for sample in samples]),
            args.n_samples_per_prompt,
        )
        for view in stream_views
    }
    for prompt_idx, prompt_samples in enumerate(prompts):
        prompt_guidance_by_stream_view = {
            view.name: guidance_by_stream_view[view.name][prompt_idx] for view in stream_views
        }
        for pair in itertools.chain.from_iterable(prompt_samples):
            pair["reward_guidance"] = prompt_guidance_by_stream_view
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
    """``sigma * mean((v_old - G(c) - v_new)^2)`` per pair and `StreamView`, zero when trust-region masked, plus
    ``--diffusion-art-reference-mse-beta * mean((v_new - v_ref)^2)`` for every pair."""
    args = ctx.args
    supervised_streams = args.fsdp_supervised_streams
    stream_views = args.stream_views
    if write_old_log_prob:
        for idx, pair in enumerate(batch):
            pair["velocity_old"] = {
                stream_name: new_pred[stream_name][idx].float().cpu() for stream_name in supervised_streams
            }
        return None

    velocity_by_stream = {stream_name: new_pred[stream_name].float() for stream_name in supervised_streams}
    velocity_old_by_stream = (
        {stream_name: vel.detach() for stream_name, vel in velocity_by_stream.items()}
        if old_log_prob_from_new
        else stack_train_pair_field(batch, "velocity_old", ctx.device)
    )
    guidance_by_stream_view = stack_train_pair_field(batch, "reward_guidance", ctx.device)
    sigmas_by_stream = prepared.extras["sigmas"]
    next_sigmas_by_stream = prepared.extras["next_sigmas"]
    bsz = len(batch)
    forward_streams = (args.primary_stream, *args.forward_extra_streams)
    reference_mse_beta = args.diffusion_art_reference_mse_beta
    if reference_mse_beta > 0 and ref_pred is None:
        raise ValueError("--diffusion-art-reference-mse-beta needs a reference forward: --ref-mode lora_base or ref")

    total_loss_sum: torch.Tensor | None = None
    for view in stream_views:
        guidance = guidance_by_stream_view[view.name]
        velocity = view.cat_tensor(velocity_by_stream)
        velocity_old = view.cat_tensor(velocity_old_by_stream)
        per_pair = (-1,) + (1,) * (velocity.ndim - 1)

        # The reference normalizes the guidance once more where it uses it; the DiT predicts noise - x0, so the target
        # that moves x0 along G(c) is v_old - G(c).
        guidance_rms = guidance.square().flatten(1).mean(dim=1).sqrt()
        residual = (velocity_old - guidance / guidance_rms.clamp_min(_EPS).reshape(per_pair)).detach() - velocity
        with torch.no_grad():
            velocity_gap = velocity - velocity_old
            kl_by_stream = {
                stream_name: sde_step_kl(
                    (velocity_by_stream[stream_name] - velocity_old_by_stream[stream_name])
                    .square()
                    .flatten(1)
                    .mean(dim=1),
                    sigmas_by_stream[stream_name],
                    next_sigmas_by_stream[stream_name],
                )
                for stream_name in view.streams
            }
            kl = view.mean_scalar(kl_by_stream, velocity_by_stream)
            has_guidance = guidance_rms != 0
            moves_outward = (velocity_gap * residual).flatten(1).mean(dim=1) > 0
            masked = has_guidance & moves_outward & (kl >= args.diffusion_art_mask_threshold)
        pair_loss = view.scale_and_reduce_mean(residual.square(), sigmas_by_stream, velocity_by_stream)
        view_loss_sum = torch.where(has_guidance & ~masked, pair_loss, 0.0).sum()
        totals = {"art_guided_frac": has_guidance.sum(), "art_masked_frac": masked.sum(), "art_step_kl": kl.sum()}
        if reference_mse_beta > 0:
            # Also for a masked pair: the anchor to the reference model holds wherever the policy term does not.
            reference = view.cat_tensor({stream_name: ref_pred[stream_name].float() for stream_name in view.streams})
            reference_mse = (velocity - reference).square().flatten(1).mean(dim=1)
            view_loss_sum = view_loss_sum + reference_mse_beta * reference_mse.sum()
            totals["art_reference_mse"] = reference_mse.detach().sum()
        weighted_loss = view.weight_loss(view_loss_sum)
        total_loss_sum = weighted_loss if total_loss_sum is None else total_loss_sum + weighted_loss

        with torch.no_grad():
            emit_stream_view_means(metrics, stream_views, view, totals, count=bsz, view_loss_total=view_loss_sum)

    assert total_loss_sum is not None
    with torch.no_grad():
        metrics.emit_mean("loss", total=total_loss_sum, count=bsz)
        # With --diffusion-debug-mode: how far the trainer's v_old is from the velocity the engine stepped with.
        for stream_name in supervised_streams:
            rollout_model_output = stack_train_pair_rollout_debug(batch, "rollout_step_model_output", stream_name)
            if rollout_model_output is not None:
                record_rollout_train_abs_diff(
                    metrics,
                    "model_output",
                    velocity_old_by_stream[stream_name],
                    rollout_model_output.to(device=ctx.device, dtype=torch.float32),
                    stream=stream_name if len(forward_streams) > 1 else None,
                )

    return total_loss_sum


art_loss_formula.stream_view_metric_keys = ART_STREAM_VIEW_METRIC_KEYS
