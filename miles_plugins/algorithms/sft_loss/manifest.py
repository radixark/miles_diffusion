"""SFT (sft_loss) algorithm plugin manifest."""

from __future__ import annotations

from typing import Any

from miles.plugins import AlgorithmPlugin
from miles.utils.metric_buffer import MetricReduce


def _trainer_configs(args: Any) -> list[Any]:
    from miles.utils.trainer_config import TrainerConfig

    return [TrainerConfig(role="actor", syncs_weights_to_rollout=not getattr(args, "train_only", False))]


def _loss_hooks(args: Any, role: str) -> Any:
    if role != "actor":
        raise KeyError(("sft_loss", role))
    from miles.backends.fsdp_utils.loss_hub import LossHooks
    from miles.backends.fsdp_utils.loss_hub.sft import prepare_sft_batch, sft_loss_formula

    return LossHooks(prepare=prepare_sft_batch, formula=sft_loss_formula)


PLUGIN = AlgorithmPlugin(
    loss_type="sft_loss",
    loss_hooks_fn=_loss_hooks,
    uses_rewards=False,
    uses_encode_pool=True,
    conversion=("full", "miles.rollout.sft_rollout.convert_samples_to_train_data"),
    metric_schema={"loss_visual": MetricReduce.MEAN, "loss_audio": MetricReduce.MEAN},
    stream_metric_schema={"loss": MetricReduce.MEAN},
    exclusive_flags=(
        ("sft_frame_stride", "--sft-frame-stride"),
        ("sft_offload_encoder", "--sft-offload-encoder"),
        ("sft_encoder_checkpoint", "--sft-encoder-checkpoint"),
    ),
    trainer_configs_fn=_trainer_configs,
)


def register(registry) -> None:
    registry.register(PLUGIN.loss_type, PLUGIN)
