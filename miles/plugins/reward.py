"""Reward model plugin specification (stdlib-only)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from miles.plugins import import_attr


@dataclass
class RewardPlugin:
    """Self-contained registration spec for one reward model (instantiable or subclassable)."""

    rm_type: str
    required_media: frozenset[str] = frozenset()
    # Dotted import path to an async ``(args, samples) -> scores`` function, an async callable, or ``None`` (zeros).
    rm_fn: str | Callable[[Any, Sequence[Any]], Any] | None = None
    colocate_flag: str | None = None
    num_workers_flag: str | None = None
    pool_cls_path: str | None = None
    api_config_flag: str | None = None
    exclusive_flags: tuple[tuple[str, str], ...] = ()
    validate_args_fn: Callable[[Any], None] | None = None
    add_arguments_fn: Callable[[Any], None] | None = None

    def add_arguments(self, parser: Any) -> None:
        if self.add_arguments_fn is not None:
            self.add_arguments_fn(parser)

    def validate_args(self, args: Any) -> None:
        if self.validate_args_fn is not None:
            self.validate_args_fn(args)

    def resolve_args(self, args: Any) -> None:
        if not self.api_config_flag:
            return
        from miles.utils.api_rm_config import load_api_rm_config

        value = getattr(args, self.api_config_flag, None)
        flag_name = f"--{self.api_config_flag.replace('_', '-')}"
        config = load_api_rm_config(value, flag_name=flag_name) if value else None
        setattr(args, f"_{self.api_config_flag}", config)

    def is_colocated(self, args: Any) -> bool:
        return bool(self.colocate_flag and getattr(args, self.colocate_flag, False))

    def num_colocated_workers(self, args: Any) -> int:
        if not self.is_colocated(args) or not self.num_workers_flag:
            return 0
        return int(getattr(args, self.num_workers_flag, 0))

    def create_colocated_pool(self, args: Any, placement_group: Any, slots: Any) -> Any | None:
        if not self.is_colocated(args) or not self.pool_cls_path:
            return None
        pool_cls = import_attr(self.pool_cls_path)
        return pool_cls(args, placement_group=placement_group, slots=slots)

    async def score_batch(self, args: Any, samples: Sequence[Any]) -> Sequence[float | dict[str, float]]:
        if self.rm_fn is None:
            return [0.0] * len(samples)
        fn = import_attr(self.rm_fn) if isinstance(self.rm_fn, str) else self.rm_fn
        return await fn(args, list(samples))


__all__ = ["RewardPlugin"]
