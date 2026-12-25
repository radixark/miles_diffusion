"""DMD2 / PDMD multi-role algorithm plugin manifest."""

from __future__ import annotations

from typing import Any

from miles.plugins import AlgorithmPlugin
from miles.utils.metric_buffer import MetricReduce

_METRIC_SCHEMA: dict[str, MetricReduce] = {
    "dmd2_grad_abs_mean": MetricReduce.MEAN,
    "dmd2_score_gap_abs_mean": MetricReduce.MEAN,
    "dmd2_teacher_dist_abs_mean": MetricReduce.MEAN,
    "dmd2_grad_kept_norm_ratio": MetricReduce.MEAN,
    "dmd2_x0_mean": MetricReduce.MEAN,
    "dmd2_x0_std": MetricReduce.MEAN,
    "x0_mean_abs_diff": MetricReduce.MEAN,
    "x0_max_abs_diff": MetricReduce.MAX,
    "x0_rel_max": MetricReduce.MAX,
}

_STEP_METRIC_SCHEMA: dict[str, MetricReduce] = {
    "dmd2_grad_abs_mean": MetricReduce.MEAN,
    "dmd2_score_gap_abs_mean": MetricReduce.MEAN,
    "dmd2_teacher_dist_abs_mean": MetricReduce.MEAN,
    "dmd2_grad_kept_norm_ratio": MetricReduce.MEAN,
    "x0_mean_abs_diff": MetricReduce.MEAN,
}

_STREAM_METRIC_SCHEMA: dict[str, MetricReduce] = {
    "loss": MetricReduce.MEAN,
    "x0_mean_abs_diff": MetricReduce.MEAN,
    "dmd2_grad_abs_mean": MetricReduce.MEAN,
    "dmd2_score_gap_abs_mean": MetricReduce.MEAN,
    "dmd2_teacher_dist_abs_mean": MetricReduce.MEAN,
    "dmd2_grad_kept_norm_ratio": MetricReduce.MEAN,
    "dmd2_x0_mean": MetricReduce.MEAN,
    "dmd2_x0_std": MetricReduce.MEAN,
}


def _trainer_configs(args: Any) -> list[Any]:
    from miles.utils.trainer_config import TrainerConfig

    critic_steps = args.dmd2_critic_steps_per_rollout
    critic_overrides = {
        "hf_checkpoint": args.critic_load,
        "lr": args.critic_lr,
        # A sibling dir, as upstream's --critic-save: sharing one would clobber the actor's iteration tracker.
        "load": None if args.load is None else args.load.rstrip("/") + "_critic",
        "save": None if args.save is None else args.save.rstrip("/") + "_critic",
        "num_steps_per_rollout": critic_steps,
        "global_batch_size": args.global_batch_size // critic_steps,
        # Only the actor's EMA has a reader (its weight sync); the critic's would be built, stepped and saved for nothing.
        "use_ema": False,
    }
    return [
        TrainerConfig(role="critic", overrides=critic_overrides, syncs_weights_to_rollout=False),
        TrainerConfig(role="actor", overrides={"teacher_load": None}, syncs_weights_to_rollout=True),
    ]


def _loss_hooks(args: Any, role: str) -> Any:
    from miles.backends.fsdp_utils.loss_hub import LossHooks
    from miles.backends.fsdp_utils.loss_hub.dmd2 import (
        critic_loss_formula,
        dmd2_loss_formula,
        prepare_critic_batch,
        prepare_generator_batch,
        score_last_step_samples,
        select_scored_pairs,
    )

    if role == "critic":
        return LossHooks(
            prepare=prepare_critic_batch,
            formula=critic_loss_formula,
            train_output=score_last_step_samples,
        )
    if role == "actor":
        return LossHooks(
            prepare=prepare_generator_batch,
            formula=dmd2_loss_formula,
            train_input=select_scored_pairs,
        )
    raise KeyError(("dmd2", role))


PLUGIN = AlgorithmPlugin(
    loss_type="dmd2",
    loss_hooks_fn=_loss_hooks,
    uses_rewards=False,
    supports_length_balanced_microbatches=True,
    conversion=("pairs", "miles.ray.data_conversion_hub.dmd2.expand_samples_to_train_pairs"),
    metric_schema=_METRIC_SCHEMA,
    stream_metric_schema=_STREAM_METRIC_SCHEMA,
    step_metric_schema=_STEP_METRIC_SCHEMA,
    exclusive_flags=(
        ("dmd2_critic_steps_per_rollout", "--dmd2-critic-steps-per-rollout"),
        ("dmd2_teacher_guidance_scale", "--dmd2-teacher-guidance-scale"),
        ("dmd2_score_sigma_range", "--dmd2-score-sigma-range"),
        ("dmd2_critic_loss_space", "--dmd2-critic-loss-space"),
        ("dmd2_critic_scoring", "--dmd2-critic-scoring"),
        ("dmd2_critic_draw_seed", "--dmd2-critic-draw-seed"),
        ("dmd2_pdmd", "--dmd2-pdmd"),
    ),
    trainer_configs_fn=_trainer_configs,
)


def register(registry) -> None:
    registry.register(PLUGIN.loss_type, PLUGIN)
