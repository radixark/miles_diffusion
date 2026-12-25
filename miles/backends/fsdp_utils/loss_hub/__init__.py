"""Diffusion batch preparation and loss hooks, resolved through ALGORITHM_REGISTRY."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches

__all__ = ["LOSS_HOOKS", "DiffusionLossContext", "LossHooks", "PreparedBatch", "PreparedBatches", "get_loss_hooks"]


@dataclass(frozen=True)
class LossHooks:
    """The hooks one trainer group runs on a rollout.

    ``prepare(ctx, batch, *, microbatch_id, optim_step_idx, pad_to_len=None) -> PreparedBatches`` builds a
    micro-batch's stages: the training forward's input and, when the loss wants them, the teacher's and the actor's
    extra no-grad forward's. ``formula(ctx, batch, prepared, *, new_pred, old_pred, ref_pred, teacher_pred,
    teacher_batch, actor_forward_pred, actor_forward_batch, metrics, optim_step_idx, train_output_inputs,
    write_old_log_prob, old_log_prob_from_new)`` turns the predictions into its loss, each stage's prediction next to
    its batch (None for a stage the prepare hook did not ask for). ``train_input`` preprocesses the rank's train pairs
    before micro-batching, and ``train_output(ctx, train_pairs, train_output_inputs)`` runs after the train steps and
    hands its return value to the groups that train later; ``train_output_inputs`` is the list the formulas filled
    during this train call. ``recompute_old`` runs the no-grad pass over the pairs of optimizer steps 1.. before the
    first step, as --diffusion-recompute-old-log-prob does, for a formula that stores there (``write_old_log_prob``)
    what it reads from the weights before the rollout's first update.
    """

    prepare: Callable[..., PreparedBatches]
    formula: Callable[..., torch.Tensor | None]
    train_input: Callable[[DiffusionLossContext, list], list] | None = None
    train_output: Callable[[DiffusionLossContext, list, list], Any] | None = None
    recompute_old: bool = False
    needs_ema_pred: bool = False
    requires_sample_aligned_windows: bool = False


def _populate_builtin_loss_hooks() -> dict[tuple[str, str], LossHooks]:
    from miles.plugins.registry import ALGORITHM_REGISTRY

    dummy_args = Namespace(
        loss_type="policy_loss",
        diffusion_recompute_old_log_prob=False,
        dmd2_critic_steps_per_rollout=1,
        critic_load=None,
        critic_lr=0.0,
        load=None,
        save=None,
        global_batch_size=1,
    )
    hooks: dict[tuple[str, str], LossHooks] = {}
    for plugin in ALGORITHM_REGISTRY.all():
        if plugin.loss_type == "custom_loss":
            continue
        for cfg in plugin.get_trainer_configs(dummy_args):
            hooks[(plugin.loss_type, cfg.role)] = plugin.get_loss_hooks(dummy_args, cfg.role)
    return hooks


LOSS_HOOKS: dict[tuple[str, str], LossHooks] = _populate_builtin_loss_hooks()


def get_loss_hooks(args: Namespace, role: str) -> LossHooks:
    """Resolve the hooks of ``args.loss_type`` for ``role`` via ALGORITHM_REGISTRY."""
    key = (args.loss_type, role)
    if args.loss_type != "custom_loss" and key in LOSS_HOOKS:
        return LOSS_HOOKS[key]
    from miles.plugins.registry import ALGORITHM_REGISTRY

    plugin = ALGORITHM_REGISTRY.maybe_get(args.loss_type)
    if plugin is None:
        raise KeyError(key)
    return plugin.get_loss_hooks(args, role)
