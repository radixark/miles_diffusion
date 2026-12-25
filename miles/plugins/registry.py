"""Lightweight stdlib-only plugin registries and arg-ownership validation.

Discovery imports only lightweight plugin manifests (zero torch / diffusers /
sglang / triton / ray imports) so spawned rollout scheduler grandchildren can
discover rollout patches safely.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable, Collection, Iterator
from importlib import metadata as importlib_metadata
from typing import Any, Generic, TypeVar

from miles.plugins import AlgorithmPlugin, ModelFamilyPlugin, RewardPlugin

T = TypeVar("T")

_PLUGIN_ROOT_PARTS = ("miles_plugins",)


class PluginRegistry(Generic[T]):
    """Generic lazy plugin registry with manifest + entry-point discovery."""

    def __init__(self, *, kind: str, subdir: str, entry_point_group: str) -> None:
        self.kind = kind
        self.subdir = subdir
        self.entry_point_group = entry_point_group
        self._entries: dict[str, T] = {}
        self._discovered = False

    def register(self, name: str, entry: T, *, override: bool = False) -> T:
        key = name.strip().lower()
        if not key:
            raise ValueError(f"{self.kind} plugin name must be non-empty")
        if key in self._entries and not override:
            existing = self._entries[key]
            if existing is entry:
                return entry
            raise ValueError(
                f"Duplicate {self.kind} plugin name {key!r}: already registered as {existing!r}, "
                f"cannot register {entry!r}"
            )
        self._entries[key] = entry
        return entry

    def unregister(self, name: str) -> None:
        self._entries.pop(name.strip().lower(), None)

    def ensure_discovered(self) -> None:
        if self._discovered:
            return
        self._discovered = True
        self._discover_builtin_manifests()
        self._discover_entry_points()

    def _discover_builtin_manifests(self) -> None:
        pkg_name = ".".join((*_PLUGIN_ROOT_PARTS, self.subdir))
        try:
            pkg = importlib.import_module(pkg_name)
        except ModuleNotFoundError:
            return
        pkg_path = getattr(pkg, "__path__", None)
        if not pkg_path:
            return
        for mod_info in sorted(pkgutil.iter_modules(pkg_path), key=lambda m: m.name):
            if mod_info.name.startswith("_"):
                continue
            target_name = f"{pkg_name}.{mod_info.name}.manifest" if mod_info.ispkg else f"{pkg_name}.{mod_info.name}"
            try:
                mod = importlib.import_module(target_name)
            except ModuleNotFoundError as exc:
                if exc.name == target_name:
                    continue
                raise
            register_fn = getattr(mod, "register", None)
            if callable(register_fn):
                register_fn(self)

    def _discover_entry_points(self) -> None:
        try:
            eps = importlib_metadata.entry_points(group=self.entry_point_group)
        except Exception:
            return
        for ep in sorted(eps, key=lambda e: e.name):
            loaded = ep.load()
            if callable(loaded) and getattr(loaded, "__name__", "") == "register":
                loaded(self)
            else:
                self.register(ep.name, loaded)

    def get(self, name: str) -> T:
        self.ensure_discovered()
        key = name.strip().lower()
        if key not in self._entries:
            raise ValueError(f"Unknown {self.kind} plugin {name!r}; registered: {sorted(self._entries)}")
        return self._entries[key]

    def maybe_get(self, name: str | None) -> T | None:
        if not name:
            return None
        self.ensure_discovered()
        return self._entries.get(name.strip().lower())

    def names(self) -> tuple[str, ...]:
        self.ensure_discovered()
        return tuple(sorted(self._entries))

    def all(self) -> tuple[T, ...]:
        self.ensure_discovered()
        return tuple(self._entries[k] for k in sorted(self._entries))

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        self.ensure_discovered()
        return name.strip().lower() in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        self.ensure_discovered()
        return len(self._entries)


ALGORITHM_REGISTRY: PluginRegistry[AlgorithmPlugin] = PluginRegistry(
    kind="algorithm",
    subdir="algorithms",
    entry_point_group="miles.diffusion.algorithms",
)

MODEL_REGISTRY: PluginRegistry[ModelFamilyPlugin] = PluginRegistry(
    kind="model",
    subdir="models",
    entry_point_group="miles.diffusion.models",
)

REWARD_REGISTRY: PluginRegistry[RewardPlugin] = PluginRegistry(
    kind="reward",
    subdir="rewards",
    entry_point_group="miles.diffusion.rewards",
)

SDE_BACKEND_REGISTRY: PluginRegistry[str] = PluginRegistry(
    kind="sde_backend",
    subdir="sde_backends",
    entry_point_group="miles.diffusion.sde_backends",
)


def all_rollout_patch_appliers() -> dict[str, Callable[[], None]]:
    """Collect lazy rollout patch appliers from every registered model family plugin."""
    appliers: dict[str, Callable[[], None]] = {}
    owners: dict[str, str] = {}
    for plugin in MODEL_REGISTRY.all():
        for group_name, applier in plugin.get_rollout_patch_appliers().items():
            if group_name in appliers:
                raise ValueError(
                    f"Duplicate rollout patch group {group_name!r}: registered by both "
                    f"{owners[group_name]!r} and {plugin.model_family!r}"
                )
            appliers[group_name] = applier
            owners[group_name] = plugin.model_family
    return appliers


def validate_plugin_arg_ownership(
    args: Any,
    *,
    defaults: dict[str, Any],
    algorithm_plugins: Collection[AlgorithmPlugin],
    reward_plugins: Collection[RewardPlugin],
    model_plugins: Collection[ModelFamilyPlugin],
    active_loss_type: str | None,
    active_model_family: str | None,
    active_rm_types: Collection[str],
    exempt_rewards: bool = False,
    explicit_dests: Collection[str] | None = None,
) -> None:
    """Reject any inactive plugin-exclusive CLI/YAML flag that was explicitly set."""
    owned: dict[str, tuple[str, str, str]] = {}

    def _register(flags: Collection[tuple[str, str]], owner_kind: str, owner_name: str) -> None:
        norm = owner_name.lower()
        for dest, flag in flags:
            entry = (flag, owner_kind, norm)
            existing = owned.get(dest)
            if existing is not None and existing != entry:
                raise ValueError(
                    f"Argument {flag} (dest={dest!r}) already owned by {existing[1]}:{existing[2]}, "
                    f"cannot re-register to {owner_kind}:{norm}"
                )
            owned[dest] = entry

    for plugin in algorithm_plugins:
        _register(plugin.exclusive_flags, "algorithm", plugin.loss_type)
    for plugin in reward_plugins:
        _register(plugin.exclusive_flags, "reward", plugin.rm_type)
    for plugin in model_plugins:
        _register(plugin.exclusive_flags, "model", plugin.model_family)

    active_algo_norm = active_loss_type.lower() if active_loss_type else None
    active_model_norm = active_model_family.lower() if active_model_family else None
    active_rm_norm = {r.lower() for r in active_rm_types if r}
    explicit_set = set(explicit_dests) if explicit_dests is not None else None

    for dest, (flag, owner_kind, owner_name) in sorted(owned.items()):
        if not hasattr(args, dest):
            continue
        if getattr(args, dest) == defaults.get(dest) and (explicit_set is None or dest not in explicit_set):
            continue
        if owner_kind == "algorithm" and active_algo_norm is not None and owner_name != active_algo_norm:
            raise ValueError(
                f"{flag} is owned by algorithm {owner_name!r}, which is inactive under --loss-type {active_loss_type!r}"
            )
        if owner_kind == "reward" and not exempt_rewards and owner_name not in active_rm_norm:
            raise ValueError(
                f"{flag} is owned by reward {owner_name!r}, which is not among active rewards {sorted(active_rm_norm)}"
            )
        if owner_kind == "model" and active_model_norm is not None and owner_name != active_model_norm:
            raise ValueError(
                f"{flag} is owned by model family {owner_name!r}, "
                f"which is inactive under --diffusion-model-family {active_model_family!r}"
            )


__all__ = [
    "ALGORITHM_REGISTRY",
    "MODEL_REGISTRY",
    "PluginRegistry",
    "REWARD_REGISTRY",
    "SDE_BACKEND_REGISTRY",
    "all_rollout_patch_appliers",
    "validate_plugin_arg_ownership",
]
