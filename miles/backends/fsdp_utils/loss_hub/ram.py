"""RAM, Reinforce Adjoint Matching (arXiv:2605.10759, reference code AndreasBergmeister/ram): loss formula.

RAM trains on NFT's pairs, a rollout's final x0 noised again to ``x_t = (1 - t) x0 + t eps``, so NFT's prepare hook
serves unchanged; the pairs' noise levels come from ``data_conversion_hub.ram``. The velocity regresses onto the
reference model's, moved by the advantage A along the gap between the sample's own velocity and pi_old's:

    v_target = v_ref + c A ((eps - x0) - v_old),   c = --diffusion-ram-reward-multiplier

The target and the loss follow ``compute_loss`` in the reference's ``scripts/training_sd3.py`` (@9b7002fb).
"""

from __future__ import annotations

import torch

from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch
from miles.utils.metric_buffer import MetricBuffer


def ram_loss_formula(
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
    """``mean((v_new - v_target)^2)`` per pair, with the advantage unclipped as in the reference."""
    stream_name = ctx.args.primary_stream
    velocity = new_pred[stream_name].float()
    velocity_old = old_pred[stream_name].float()
    velocity_ref = ref_pred[stream_name].float()

    scale = ctx.args.diffusion_ram_reward_multiplier * prepared.advantage
    with torch.no_grad():
        sample_velocity = prepared.extras["noise"] - prepared.extras["x0"]
        target = velocity_ref + scale.view(-1, *[1] * (velocity.ndim - 1)) * (sample_velocity - velocity_old)
    loss_sum = (velocity - target).square().flatten(1).mean(dim=1).sum()

    with torch.no_grad():
        bsz = len(batch)
        metrics.emit_mean("loss", total=loss_sum, count=bsz)
        metrics.emit_mean("adv_abs_mean", total=prepared.advantage.abs().sum(), count=bsz)
        metrics.emit_mean("ram_target_sq_mean", total=target.square().flatten(1).mean(dim=1).sum(), count=bsz)
        ref_gap = (velocity - velocity_ref).square().flatten(1).mean(dim=1)
        metrics.emit_mean("ram_ref_gap_sq_mean", total=ref_gap.sum(), count=bsz)
    return loss_sum
