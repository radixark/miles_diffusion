"""StreamGroup resolution for separate and flatten multi-stream RL / SFT / distillation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from miles.plugins.registry import ALGORITHM_REGISTRY, REWARD_REGISTRY


@dataclass(frozen=True)
class StreamGroup:
    """One optimization unit: a singleton physical stream (separate) or concatenated streams (flatten)."""

    name: str
    streams: tuple[str, ...]
    loss_weight: float = 1.0
    reward_weights: tuple[tuple[str, float], ...] = ()
    reward_key: str | None = None


def parse_rm_spec(raw: str) -> tuple[tuple[str, float], ...]:
    """Parse one reward expression: ``"pickscore"`` or ``"0.6*pickscore+0.4*clap"``."""
    text = raw.strip()
    if not text:
        raise ValueError("Reward specification must be non-empty")
    terms: list[tuple[str, float]] = []
    seen: set[str] = set()
    for part in text.split("+"):
        token = part.strip()
        if not token:
            raise ValueError(f"Malformed reward expression {raw!r}: empty term around '+'")
        if "*" in token:
            weight_str, _, rm_type = token.partition("*")
            weight_str = weight_str.strip()
            rm_type = rm_type.strip()
            if not rm_type or "*" in rm_type:
                raise ValueError(f"Malformed weighted reward term {token!r} in {raw!r}")
            try:
                weight = float(weight_str)
            except ValueError as exc:
                raise ValueError(f"Invalid reward weight {weight_str!r} in {raw!r}") from exc
            if not (math.isfinite(weight) and weight >= 0.0):
                raise ValueError(f"Reward weight must be finite and >= 0, got {weight} in {raw!r}")
        else:
            rm_type = token
            weight = 1.0
        if rm_type in seen:
            raise ValueError(f"Duplicate reward {rm_type!r} in {raw!r}")
        seen.add(rm_type)
        terms.append((rm_type, weight))
    if sum(w for _, w in terms) <= 0.0:
        raise ValueError(f"Reward weights in {raw!r} must sum to a positive value")
    return tuple(terms)


def parse_per_group_rm_type(raw: str | None) -> dict[str | None, tuple[tuple[str, float], ...]]:
    """Parse ``--rm-type`` into ``{None: weights}`` or ``{group_name: weights}``.

    Examples:
        ``"pickscore"`` -> ``{None: (("pickscore", 1.0),)}``
        ``"0.6*pickscore+0.4*clap"`` -> ``{None: (("pickscore", 0.6), ("clap", 0.4))}``
        ``"visual=pickscore,audio=clap"`` -> ``{"visual": (("pickscore", 1.0),), "audio": (("clap", 1.0),)}``
        ``"joint=0.6*pickscore+0.4*clap"`` -> ``{"joint": (("pickscore", 0.6), ("clap", 0.4))}``
    """
    return _parse_per_group(raw, parse_rm_spec, flag_name="--rm-type")


def parse_per_group_reward_key(raw: str | None) -> dict[str | None, str]:
    """Parse ``--reward-key`` / ``--eval-reward-key`` into ``{None: key}`` or ``{group_name: key}``."""
    return _parse_per_group(raw, str, flag_name="--reward-key")


def _parse_nonnegative_float(raw: Any, *, flag_name: str) -> float:
    val = float(raw)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"{flag_name} must be finite and >= 0, got {raw!r}")
    return val


def _parse_per_group(raw: Any, cast: Callable[[str], Any], *, flag_name: str) -> dict[str | None, Any]:
    """Parse a scalar value or ``group=val,group2=val2`` mapping."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return {k: cast(str(v)) for k, v in raw.items()}
    text = str(raw).strip()
    if "=" not in text:
        return {None: cast(text)}
    parsed: dict[str | None, Any] = {}
    for entry in text.split(","):
        item = entry.strip()
        if not item:
            continue
        key, sep, val = item.partition("=")
        key, val = key.strip(), val.strip()
        if not sep or not key or not val:
            raise ValueError(f"Invalid {flag_name} entry {item!r}; expected group=value")
        if key in parsed:
            raise ValueError(f"Duplicate group {key!r} in {flag_name} {raw!r}")
        parsed[key] = cast(val)
    return parsed


def _resolve_supervised_tuple(args: Any) -> tuple[str, ...]:
    supervised = getattr(args, "fsdp_supervised_streams", None)
    if supervised:
        return tuple(supervised)
    primary = getattr(args, "primary_stream", None)
    if not primary:
        raise ValueError("args must declare fsdp_supervised_streams or primary_stream")
    return (primary,)


def resolve_stream_groups(args: Any) -> tuple[StreamGroup, ...]:
    """Resolve ``args`` into an ordered tuple of :class:`StreamGroup` objects.

    Single-stream runs default to one singleton group without requiring
    ``--stream-mode``. Multi-stream runs require explicit
    ``--stream-mode separate`` (one group per supervised stream) or
    ``--stream-mode flatten`` (one ``"joint"`` group spanning all supervised
    streams).
    """
    streams = _resolve_supervised_tuple(args)
    mode = getattr(args, "stream_mode", None)
    if mode is not None and mode not in ("separate", "flatten"):
        raise ValueError(f"--stream-mode must be 'separate' or 'flatten', got {mode!r}")

    if len(streams) == 1:
        raw_groups: list[tuple[str, tuple[str, ...]]] = [(streams[0], streams)]
    else:
        if mode is None:
            raise ValueError(
                f"Multi-stream training over {list(streams)} requires explicit "
                "--stream-mode separate or --stream-mode flatten"
            )
        if mode == "separate":
            raw_groups = [(s, (s,)) for s in streams]
        else:
            raw_groups = [("joint", streams)]

    group_names = [name for name, _ in raw_groups]
    group_name_set = set(group_names)

    weight_map = _parse_per_group(
        getattr(args, "stream_loss_weight", None),
        lambda s: _parse_nonnegative_float(s, flag_name="--stream-loss-weight"),
        flag_name="--stream-loss-weight",
    )
    if weight_map and None not in weight_map:
        unknown = sorted(set(weight_map) - group_name_set)
        if unknown:
            raise ValueError(f"--stream-loss-weight references unknown group(s) {unknown}; valid: {group_names}")

    loss_type = getattr(args, "loss_type", None)
    algo_plugin = ALGORITHM_REGISTRY.maybe_get(loss_type) if loss_type else None
    uses_rewards = True if algo_plugin is None else bool(algo_plugin.uses_rewards)
    custom_rm_path = getattr(args, "custom_rm_path", None)

    rm_map = parse_per_group_rm_type(getattr(args, "rm_type", None))
    if rm_map and None not in rm_map:
        unknown = sorted(set(rm_map) - group_name_set)
        if unknown:
            raise ValueError(f"--rm-type references unknown group(s) {unknown}; valid: {group_names}")
        if uses_rewards and not custom_rm_path:
            missing = [g for g in group_names if g not in rm_map]
            if missing:
                raise ValueError(f"--rm-type missing reward assignment for group(s) {missing}; valid: {group_names}")

    if uses_rewards and not custom_rm_path:
        known_rms = set(REWARD_REGISTRY.names())
        for weights in rm_map.values():
            for rm_type, _ in weights:
                if rm_type not in known_rms:
                    raise ValueError(f"Unknown reward {rm_type!r} in --rm-type; registered: {sorted(known_rms)}")

    key_map = _parse_per_group(getattr(args, "reward_key", None), str, flag_name="--reward-key")
    if key_map and None not in key_map:
        unknown = sorted(set(key_map) - group_name_set)
        if unknown:
            raise ValueError(f"--reward-key references unknown group(s) {unknown}; valid: {group_names}")

    groups: list[StreamGroup] = []
    for name, group_streams in raw_groups:
        loss_weight = weight_map.get(name, weight_map.get(None, 1.0))
        if uses_rewards and not custom_rm_path:
            reward_weights = rm_map.get(name, rm_map.get(None, ()))
        else:
            reward_weights = ()
        reward_key = key_map.get(name, key_map.get(None))
        groups.append(
            StreamGroup(
                name=name,
                streams=group_streams,
                loss_weight=loss_weight,
                reward_weights=reward_weights,
                reward_key=reward_key,
            )
        )

    if sum(g.loss_weight for g in groups) <= 0.0:
        raise ValueError("At least one stream group must have a positive --stream-loss-weight")

    return tuple(groups)


def active_reward_names(stream_groups: Sequence[StreamGroup]) -> set[str]:
    """All non-'none' reward model types referenced across ``stream_groups``."""
    return {rm_type for g in stream_groups for rm_type, _ in g.reward_weights if rm_type and rm_type != "none"}


def requires_decoded_media(args: Any, stream_groups: Sequence[StreamGroup] | None = None) -> bool:
    """True when any active training reward consumer needs decoded media from the rollout engine."""
    if getattr(args, "custom_rm_path", None):
        return True
    groups = stream_groups if stream_groups is not None else (getattr(args, "stream_groups", None) or ())
    names = active_reward_names(groups)
    if not groups and getattr(args, "rm_type", None):
        for weights in parse_per_group_rm_type(args.rm_type).values():
            names.update(rm_type for rm_type, _ in weights if rm_type != "none")
    for rm_type in names:
        plugin = REWARD_REGISTRY.maybe_get(rm_type)
        if plugin is None or bool(plugin.required_media):
            return True
    return False
