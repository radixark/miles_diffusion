"""Custom loss escape-hatch algorithm plugin manifest."""

from __future__ import annotations

from typing import Any

from miles.plugins import AlgorithmPlugin
from miles_plugins.algorithms.dmd2.manifest import _STEP_METRIC_SCHEMA as _DMD2_STEP_METRIC_SCHEMA
from miles_plugins.algorithms.dmd2.manifest import _STREAM_METRIC_SCHEMA as _DMD2_STREAM_METRIC_SCHEMA
from miles_plugins.algorithms.policy_loss.manifest import _STREAM_METRIC_SCHEMA as _FLOW_GRPO_STREAM_METRIC_SCHEMA


def _loss_hooks(args: Any, role: str) -> Any:
    if role != "actor":
        raise KeyError(("custom_loss", role))
    from miles.backends.fsdp_utils.loss_hub import LossHooks
    from miles.backends.fsdp_utils.loss_hub.flow_grpo import flow_grpo_loss_formula, prepare_flow_grpo_batch
    from miles.utils.misc import load_function

    prepare = load_function(getattr(args, "custom_prepare_train_batch_path", None))
    formula = load_function(getattr(args, "custom_loss_function_path", None))
    train_input = load_function(getattr(args, "custom_train_input_postprocess_path", None))
    train_output = load_function(getattr(args, "custom_train_output_function_path", None))
    return LossHooks(
        prepare=prepare_flow_grpo_batch if prepare is None else prepare,
        formula=flow_grpo_loss_formula if formula is None else formula,
        train_input=train_input,
        train_output=train_output,
        recompute_old=bool(getattr(args, "diffusion_recompute_old_log_prob", False)),
    )


PLUGIN = AlgorithmPlugin(
    loss_type="custom_loss",
    loss_hooks_fn=_loss_hooks,
    uses_rewards=True,
    conversion=("pairs", "miles.ray.data_conversion_hub.flow_grpo.expand_samples_to_train_pairs"),
    metric_schema=None,  # fall back to the built-in union SCHEMA
    stream_metric_schema={**_DMD2_STREAM_METRIC_SCHEMA, **_FLOW_GRPO_STREAM_METRIC_SCHEMA},
    step_metric_schema=dict(_DMD2_STEP_METRIC_SCHEMA),
)


def register(registry) -> None:
    registry.register(PLUGIN.loss_type, PLUGIN)
