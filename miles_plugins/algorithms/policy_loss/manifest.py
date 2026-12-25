"""Flow-GRPO (policy_loss) algorithm plugin manifest."""

from __future__ import annotations

from typing import Any

from miles.plugins import AlgorithmPlugin
from miles.utils.metric_buffer import MetricReduce

_METRIC_SCHEMA: dict[str, MetricReduce] = {
    "policy_loss": MetricReduce.MEAN,
    "kl_loss": MetricReduce.MEAN,
    "loss_abs_mean": MetricReduce.MEAN,
    "adv_abs_mean": MetricReduce.MEAN,
    "ratio_abs_minus_1": MetricReduce.MEAN,
    "approx_kl": MetricReduce.MEAN,
    "clipfrac": MetricReduce.MEAN,
    "log_prob_new_idx_0": MetricReduce.MEAN,
    "log_prob_old_idx_0": MetricReduce.MEAN,
    "log_prob_mean_abs_diff": MetricReduce.MEAN,
    "model_output_mean_abs_diff": MetricReduce.MEAN,
    "model_output_max_abs_diff": MetricReduce.MAX,
    "model_output_rel_max": MetricReduce.MAX,
    "prev_mean_diff_over_noise_std": MetricReduce.MEAN,
    "score_center_expected_clipped_ratio": MetricReduce.MEAN,
    "score_center_density_abs_diff": MetricReduce.MEAN,
}

_STREAM_METRIC_SCHEMA: dict[str, MetricReduce] = {
    "loss": MetricReduce.MEAN,
    "policy_loss": MetricReduce.MEAN,
    "kl_loss": MetricReduce.MEAN,
    "adv_abs_mean": MetricReduce.MEAN,
    "ratio_abs_minus_1": MetricReduce.MEAN,
    "approx_kl": MetricReduce.MEAN,
    "clipfrac": MetricReduce.MEAN,
    "log_prob_mean_abs_diff": MetricReduce.MEAN,
    "model_output_mean_abs_diff": MetricReduce.MEAN,
    "prev_mean_diff_over_noise_std": MetricReduce.MEAN,
    "score_center_expected_clipped_ratio": MetricReduce.MEAN,
    "score_center_density_abs_diff": MetricReduce.MEAN,
}


def _loss_hooks(args: Any, role: str) -> Any:
    if role != "actor":
        raise KeyError(("policy_loss", role))
    from miles.backends.fsdp_utils.loss_hub import LossHooks
    from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_loss_formula, prepare_flow_grpo_batch

    return LossHooks(prepare=prepare_flow_grpo_batch, formula=flow_grpo_loss_formula)


PLUGIN = AlgorithmPlugin(
    loss_type="policy_loss",
    loss_hooks_fn=_loss_hooks,
    uses_rewards=True,
    supports_async_overlap=True,
    conversion=("pairs", "miles.ray.data_conversion_hub.flow_grpo.expand_samples_to_train_pairs"),
    metric_schema=_METRIC_SCHEMA,
    stream_metric_schema=_STREAM_METRIC_SCHEMA,
    exclusive_flags=(
        ("diffusion_recompute_old_log_prob", "--diffusion-recompute-old-log-prob"),
        ("diffusion_score_centering", "--diffusion-score-centering"),
    ),
)


def register(registry) -> None:
    registry.register(PLUGIN.loss_type, PLUGIN)
