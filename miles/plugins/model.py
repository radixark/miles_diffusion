"""Model family plugin specification (stdlib-only)."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from miles.plugins import import_attr

if TYPE_CHECKING:
    from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import AtomicUpdateGroup


@dataclass
class ModelFamilyPlugin:
    """Self-contained registration spec for one model family (instantiable or subclassable)."""

    model_family: str
    config_cls_path: str
    hf_ckpt_name_patterns: tuple[str, ...] = ()
    fsdp_parallel_plan_module: str | None = None
    atomic_update_groups: tuple[AtomicUpdateGroup, ...] = ()
    sft_encoder_modules: dict[str | None, str] = field(default_factory=dict)
    rollout_patch_modules: dict[str, str] = field(default_factory=dict)
    write_sample_media_fn: Callable[..., str | None] | None = None
    exclusive_flags: tuple[tuple[str, str], ...] = ()
    add_arguments_fn: Callable[[Any], None] | None = None

    def add_arguments(self, parser: Any) -> None:
        if self.add_arguments_fn is not None:
            self.add_arguments_fn(parser)

    def get_config_cls(self) -> type:
        return import_attr(self.config_cls_path)

    def get_fsdp_parallel_plan(self) -> Any | None:
        if not self.fsdp_parallel_plan_module:
            return None
        return importlib.import_module(self.fsdp_parallel_plan_module).FSDP_PARALLEL_PLAN

    def get_sft_encoder(self, task: str | None) -> Any | None:
        if not self.sft_encoder_modules:
            return None
        mod_path = self.sft_encoder_modules.get(task) or self.sft_encoder_modules.get(None)
        return importlib.import_module(mod_path) if mod_path else None

    def get_rollout_patch_appliers(self) -> dict[str, Callable[[], None]]:
        def _make_applier(mod_path: str) -> Callable[[], None]:
            def _apply() -> None:
                importlib.import_module(mod_path).apply()

            _apply.__name__ = f"apply_{mod_path.rsplit('.', 1)[-1]}"
            return _apply

        return {group_name: _make_applier(mod_path) for group_name, mod_path in self.rollout_patch_modules.items()}

    def write_sample_media(self, sample: Any, stem: str, *, fps: float) -> str | None:
        if self.write_sample_media_fn is not None:
            return self.write_sample_media_fn(sample, stem, fps=fps)
        from miles.utils.media import write_sample_media

        return write_sample_media(sample, stem, fps=fps)


__all__ = ["ModelFamilyPlugin"]
