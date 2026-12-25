"""DiffusionART (arXiv:2610.12572) algorithm plugin manifest."""

from __future__ import annotations

import math
from typing import Any

from miles.utils.metric_buffer import MetricReduce
from miles.plugins import AlgorithmPlugin

_SCHEMA: dict[str, MetricReduce] = {
    "art_guided_frac": MetricReduce.MEAN,
    "art_masked_frac": MetricReduce.MEAN,
    "art_step_kl": MetricReduce.MEAN,
    "model_output_mean_abs_diff": MetricReduce.MEAN,
    "model_output_max_abs_diff": MetricReduce.MAX,
    "model_output_rel_max": MetricReduce.MAX,
}

_STREAM_SCHEMA: dict[str, MetricReduce] = {
    "loss": MetricReduce.MEAN,
    "art_guided_frac": MetricReduce.MEAN,
    "art_masked_frac": MetricReduce.MEAN,
    "art_step_kl": MetricReduce.MEAN,
    "model_output_mean_abs_diff": MetricReduce.MEAN,
}


def _validate_args(args: Any) -> None:
    """DiffusionART's v_old and per-prompt aggregation hold only for the rollout and train layout checked here."""
    if args.loss_type != "art" or args.debug_rollout_only:
        return
    from miles.rollout.step_strategy_hub import sde_window
    from miles.utils.misc import load_function

    if set(args.diffusion_sde_type.values()) != {"ode"}:
        raise ValueError(
            f"--loss-type art trains on a deterministic rollout: set --diffusion-sde-type ode, got "
            f"{args.diffusion_sde_type}"
        )
    if (
        load_function(args.diffusion_step_strategy_path) is not sde_window
        or args.diffusion_num_sde_steps != args.diffusion_num_steps
        or args.diffusion_sde_window_range is not None
    ):
        raise ValueError(
            "--loss-type art trains every rollout step: pass --diffusion-step-strategy-path "
            f"miles.rollout.step_strategy_hub.sde_window --diffusion-num-sde-steps {args.diffusion_num_steps}, "
            "without --diffusion-sde-window-range"
        )
    if args.rollout_weights != "actor":
        raise ValueError(
            "--loss-type art takes v_old from the actor's weights; drop --use-ema and --rollout-weights ema"
        )
    if args.ref_mode != "none":
        raise ValueError("--loss-type art uses no reference model; drop --ref-mode and --diffusion-kl-beta")
    if args.diffusion_recompute_old_log_prob:
        raise ValueError(
            "--loss-type art always runs the pass that stores v_old; drop --diffusion-recompute-old-log-prob"
        )
    if args.micro_batch_size_sample is not None or args.diffusion_shape_strategy_path is not None:
        raise ValueError(
            "--loss-type art deals each prompt's samples to the optimizer steps: use --micro-batch-size, without "
            "--micro-batch-size-sample / --micro-batch-size-tstep and without --diffusion-shape-strategy-path"
        )
    if args.num_steps_per_rollout > 2:
        raise ValueError(
            "--loss-type art takes the reference's 2 optimizer steps per rollout (1 is its ablation without the "
            f"restoring second step), got {args.num_steps_per_rollout}: pass --num-steps-per-rollout 2"
        )
    dp_size = args.actor_num_gpus_per_node * args.actor_num_nodes // args.sequence_parallel_size
    num_samples = args.rollout_batch_size * args.n_samples_per_prompt
    if (
        args.train_dp_split_mode != "contiguous"
        or args.rollout_batch_size % dp_size != 0
        or args.n_samples_per_prompt < 2
        or args.n_samples_per_prompt % args.num_steps_per_rollout != 0
        or num_samples != args.global_batch_size * args.num_steps_per_rollout
    ):
        raise ValueError(
            "--loss-type art takes each prompt's direction from all of its samples on one DP rank and splits them "
            "evenly over the optimizer steps: it needs --train-dp-split-mode contiguous, --rollout-batch-size "
            f"{args.rollout_batch_size} divisible by the {dp_size} DP ranks, --n-samples-per-prompt "
            f"{args.n_samples_per_prompt} >= 2 and divisible by --num-steps-per-rollout "
            f"{args.num_steps_per_rollout}, and a rollout's {num_samples} samples equal to --global-batch-size "
            f"{args.global_batch_size} x --num-steps-per-rollout"
        )
    if not (math.isfinite(args.diffusion_art_mask_threshold) and args.diffusion_art_mask_threshold > 0):
        raise ValueError(
            f"--diffusion-art-mask-threshold must be finite and positive, got {args.diffusion_art_mask_threshold}"
        )


def _loss_hooks(args: Any, role: str) -> Any:
    if role != "actor":
        raise KeyError(("art", role))
    from miles.backends.fsdp_utils.loss_hub import LossHooks
    from miles.backends.fsdp_utils.loss_hub.art import art_loss_formula, attach_reward_guidance
    from miles.backends.fsdp_utils.loss_hub.flow_grpo import prepare_flow_grpo_batch

    return LossHooks(
        prepare=prepare_flow_grpo_batch,
        formula=art_loss_formula,
        train_input=attach_reward_guidance,
        recompute_old=True,
    )


PLUGIN = AlgorithmPlugin(
    loss_type="art",
    loss_hooks_fn=_loss_hooks,
    uses_rewards=True,
    conversion=("pairs", "miles.ray.data_conversion_hub.flow_grpo.expand_samples_to_train_pairs"),
    metric_schema=_SCHEMA,
    stream_metric_schema=_STREAM_SCHEMA,
    exclusive_flags=(("diffusion_art_mask_threshold", "--diffusion-art-mask-threshold"),),
    validate_args_fn=_validate_args,
)


def register(registry) -> None:
    registry.register(PLUGIN.loss_type, PLUGIN)
