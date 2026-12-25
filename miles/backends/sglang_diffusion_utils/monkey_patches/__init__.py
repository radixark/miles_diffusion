"""sgl-d numerical-parity monkey patches, discovered via lightweight model plugin manifests.

Delegates manifest discovery to :mod:`miles.plugins.registry` so spawned sglang-d
scheduler grandchildren discover every model family's patch appliers without
importing torch, diffusers, sglang, triton, or ray.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

from miles.plugins.registry import all_rollout_patch_appliers

logger = logging.getLogger(__name__)

ROLLOUT_PATCH_GROUPS_ENV = "MILES_ROLLOUT_PATCH_GROUPS"

# Baseline snapshot taken at import time so we can distinguish explicit mutations
# on ``_ROLLOUT_PATCH_APPLIERS`` from post-import MODEL_REGISTRY registrations.
_INITIAL_APPLIERS: dict[str, Callable[[], None]] = all_rollout_patch_appliers()
_ROLLOUT_PATCH_APPLIERS: dict[str, Callable[[], None]] = dict(_INITIAL_APPLIERS)
_DEFAULT_APPLIERS_DICT = _ROLLOUT_PATCH_APPLIERS


def register_rollout_patch_group(name: str):
    """Register a patch-group applier under ``name``."""

    def wrapper(fn: Callable[[], None]) -> Callable[[], None]:
        _ROLLOUT_PATCH_APPLIERS[name] = fn
        return fn

    return wrapper


def _effective_appliers() -> dict[str, Callable[[], None]]:
    # If a caller/test replaced ``_ROLLOUT_PATCH_APPLIERS`` via monkeypatch, honor
    # that dict exclusively so removals and isolated registrations take full effect.
    if _ROLLOUT_PATCH_APPLIERS is not _DEFAULT_APPLIERS_DICT:
        return dict(_ROLLOUT_PATCH_APPLIERS)
    merged = all_rollout_patch_appliers()
    for name in _INITIAL_APPLIERS:
        if name not in _ROLLOUT_PATCH_APPLIERS:
            merged.pop(name, None)
    for name, fn in _ROLLOUT_PATCH_APPLIERS.items():
        if name not in _INITIAL_APPLIERS or _INITIAL_APPLIERS[name] is not fn:
            merged[name] = fn
    return merged


def validate_rollout_patch_groups(names: list[str]) -> None:
    """Reject group names with no registered applier."""
    appliers = _effective_appliers()
    unknown = [name for name in names if name not in appliers]
    if unknown:
        raise ValueError(
            f"Unknown rollout patch group(s) {unknown}; known: {sorted(appliers)}. "
            "Each group must be registered via a model plugin manifest or @register_rollout_patch_group."
        )


def apply_env_selected_rollout_patches() -> None:
    """Apply every group named in ``MILES_ROLLOUT_PATCH_GROUPS`` (runs in scheduler grandchild)."""
    names = [name for name in os.environ.get(ROLLOUT_PATCH_GROUPS_ENV, "").split(",") if name]
    if not names:
        return
    appliers = _effective_appliers()
    unknown = [name for name in names if name not in appliers]
    if unknown:
        raise ValueError(f"Unknown rollout patch group(s) {unknown}; known: {sorted(appliers)}.")
    for name in names:
        appliers[name]()
        logger.info("Applied rollout patch group %r (from %s)", name, ROLLOUT_PATCH_GROUPS_ENV)


__all__ = [
    "ROLLOUT_PATCH_GROUPS_ENV",
    "_ROLLOUT_PATCH_APPLIERS",
    "all_rollout_patch_appliers",
    "apply_env_selected_rollout_patches",
    "register_rollout_patch_group",
    "validate_rollout_patch_groups",
]
