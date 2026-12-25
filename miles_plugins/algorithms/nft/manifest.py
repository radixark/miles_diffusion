"""DiffusionNFT algorithm plugin manifest."""

from __future__ import annotations

from typing import Any

from miles.plugins import AlgorithmPlugin
from miles.utils.metric_buffer import MetricReduce

_METRIC_SCHEMA: dict[str, MetricReduce] = {
    "policy_loss": MetricReduce.MEAN,
    "kl_loss": MetricReduce.MEAN,
    "adv_abs_mean": MetricReduce.MEAN,
    "nft_loss": MetricReduce.MEAN,
    "nft_loss_per_pair": MetricReduce.MEAN,
    "nft_r_mean": MetricReduce.MEAN,
    "nft_pos_loss": MetricReduce.MEAN,
    "nft_neg_loss": MetricReduce.MEAN,
    "nft_adv_mean": MetricReduce.MEAN,
    "nft_t_mean": MetricReduce.MEAN,
    "nft_num_timesteps": MetricReduce.MEAN,
}

_STREAM_METRIC_SCHEMA: dict[str, MetricReduce] = {
    "loss": MetricReduce.MEAN,
    "kl_loss": MetricReduce.MEAN,
    "adv_abs_mean": MetricReduce.MEAN,
    "nft_loss": MetricReduce.MEAN,
    "nft_loss_per_pair": MetricReduce.MEAN,
    "nft_r_mean": MetricReduce.MEAN,
    "nft_pos_loss": MetricReduce.MEAN,
    "nft_neg_loss": MetricReduce.MEAN,
    "nft_adv_mean": MetricReduce.MEAN,
    "nft_t_mean": MetricReduce.MEAN,
}


def _loss_hooks(args: Any, role: str) -> Any:
    if role != "actor":
        raise KeyError(("nft", role))
    from miles.backends.fsdp_utils.loss_hub import LossHooks
    from miles.backends.fsdp_utils.loss_hub.nft import nft_loss_formula, prepare_nft_batch

    return LossHooks(
        prepare=prepare_nft_batch,
        formula=nft_loss_formula,
        needs_ema_pred=True,
        requires_sample_aligned_windows=True,
    )


PLUGIN = AlgorithmPlugin(
    loss_type="nft",
    loss_hooks_fn=_loss_hooks,
    uses_rewards=True,
    supports_async_overlap=True,
    conversion=("pairs", "miles.ray.data_conversion_hub.nft.expand_samples_to_train_pairs"),
    metric_schema=_METRIC_SCHEMA,
    stream_metric_schema=_STREAM_METRIC_SCHEMA,
    exclusive_flags=(
        ("diffusion_nft_beta", "--diffusion-nft-beta"),
        ("diffusion_nft_adaptive_weight", "--no-diffusion-nft-adaptive-weight"),
        ("diffusion_nft_timestep_strategy_path", "--diffusion-nft-timestep-strategy-path"),
        ("diffusion_nft_num_dropped_timesteps", "--diffusion-nft-num-dropped-timesteps"),
    ),
)


def register(registry) -> None:
    registry.register(PLUGIN.loss_type, PLUGIN)
