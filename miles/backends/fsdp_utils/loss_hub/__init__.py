"""Diffusion batch preparation and loss hooks, selected by ``--loss-type`` and trainer role."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from miles.backends.fsdp_utils.loss_hub.art import art_loss_formula, attach_reward_guidance
from miles.backends.fsdp_utils.loss_hub.dmd2 import (
    critic_loss_formula,
    dmd2_loss_formula,
    prepare_critic_batch,
    prepare_generator_batch,
    score_last_step_samples,
    select_scored_pairs,
)
from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_loss_formula, prepare_flow_grpo_batch
from miles.backends.fsdp_utils.loss_hub.nft import nft_loss_formula, prepare_nft_batch
from miles.backends.fsdp_utils.loss_hub.sft import prepare_sft_batch, sft_loss_formula
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, PreparedBatch, PreparedBatches
from miles.utils.misc import load_function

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


LOSS_HOOKS: dict[tuple[str, str], LossHooks] = {
    ("policy_loss", "actor"): LossHooks(prepare_flow_grpo_batch, flow_grpo_loss_formula),
    ("nft", "actor"): LossHooks(prepare_nft_batch, nft_loss_formula),
    ("sft_loss", "actor"): LossHooks(prepare_sft_batch, sft_loss_formula),
    ("dmd2", "actor"): LossHooks(prepare_generator_batch, dmd2_loss_formula, train_input=select_scored_pairs),
    ("dmd2", "critic"): LossHooks(prepare_critic_batch, critic_loss_formula, train_output=score_last_step_samples),
    ("art", "actor"): LossHooks(
        prepare_flow_grpo_batch, art_loss_formula, train_input=attach_reward_guidance, recompute_old=True
    ),
}


def get_loss_hooks(args: Namespace, role: str) -> LossHooks:
    """The hooks of ``--loss-type`` for the trainer ``role``; only ``custom_loss`` reads the ``--custom-*-path`` flags.

    Under ``custom_loss`` an unset prepare or formula path falls back to Flow-GRPO's.
    """
    if args.loss_type != "custom_loss":
        return LOSS_HOOKS[(args.loss_type, role)]
    flow_grpo_hooks = LOSS_HOOKS[("policy_loss", "actor")]
    prepare = load_function(args.custom_prepare_train_batch_path)
    formula = load_function(args.custom_loss_function_path)
    return LossHooks(
        prepare=flow_grpo_hooks.prepare if prepare is None else prepare,
        formula=flow_grpo_hooks.formula if formula is None else formula,
        train_input=load_function(args.custom_train_input_postprocess_path),
        train_output=load_function(args.custom_train_output_function_path),
    )
