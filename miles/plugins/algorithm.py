"""Training algorithm plugin specification (stdlib-only)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from miles.plugins import import_attr


@dataclass
class AlgorithmPlugin:
    """Self-contained registration spec for one training algorithm (instantiable or subclassable)."""

    loss_type: str
    loss_hooks_fn: Callable[[Any, str], Any] | None = None
    uses_rewards: bool = True
    uses_encode_pool: bool = False
    supports_async_overlap: bool = False
    supports_length_balanced_microbatches: bool = False
    # ``(kind, dotted_path)`` where ``kind`` is ``"pairs"`` or ``"full"``.
    conversion: tuple[str, str] | None = None
    # ``None`` falls back to the built-in union ``SCHEMA`` (used by ``custom_loss``).
    metric_schema: dict[str, Any] | None = field(default_factory=dict)
    stream_metric_schema: dict[str, Any] = field(default_factory=dict)
    step_metric_schema: dict[str, Any] = field(default_factory=dict)
    exclusive_flags: tuple[tuple[str, str], ...] = ()
    trainer_configs_fn: Callable[[Any], list[Any]] | None = None
    validate_args_fn: Callable[[Any], None] | None = None
    add_arguments_fn: Callable[[Any], None] | None = None

    def add_arguments(self, parser: Any) -> None:
        if self.add_arguments_fn is not None:
            self.add_arguments_fn(parser)

    def validate_args(self, args: Any) -> None:
        if self.validate_args_fn is not None:
            self.validate_args_fn(args)

    def get_trainer_configs(self, args: Any) -> list[Any]:
        if self.trainer_configs_fn is not None:
            return self.trainer_configs_fn(args)
        from miles.utils.trainer_config import TrainerConfig

        return [TrainerConfig(role="actor", syncs_weights_to_rollout=True)]

    def get_conversion(self, args: Any) -> Any:
        from miles.ray.data_conversion_hub import Conversion

        if self.conversion is None:
            return None
        kind, dotted_path = self.conversion
        return Conversion(kind, dotted_path, import_attr(dotted_path))

    def get_loss_hooks(self, args: Any, role: str) -> Any:
        if self.loss_hooks_fn is not None:
            return self.loss_hooks_fn(args, role)
        raise NotImplementedError(f"AlgorithmPlugin {self.loss_type!r} has no loss_hooks_fn")


__all__ = ["AlgorithmPlugin"]
