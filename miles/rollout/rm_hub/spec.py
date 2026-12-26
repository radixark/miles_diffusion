"""RewardSpec parsing and validation for single, weighted, and per-view `--rm-type` / `--reward-key`."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from miles.rollout.rm_hub import BUILTIN_RM_TYPES

UNREWARDED_LOSS_TYPES = frozenset({"sft_loss"})


@dataclass(frozen=True)
class RewardSpec:
    """Reward configuration for one optimization view or evaluation target."""

    weights: tuple[tuple[str, float], ...] = ()
    reward_key: str | None = None
    allow_metadata_override: bool = False


def is_extended_rm_expression(raw: str | None) -> bool:
    """Return True when `raw` uses weighted (`+`, `*`) or per-view (`=`) syntax."""
    text = (raw or "").strip()
    return bool(text) and any(char in text for char in ("=", "+", "*"))


def parse_rm_spec(raw: str) -> tuple[tuple[str, float], ...]:
    """Parse one reward expression such as `"pickscore"` or `"0.6*pickscore+0.4*clap"`."""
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
            weight_str, rm_type = weight_str.strip(), rm_type.strip()
            if not rm_type or "*" in rm_type:
                raise ValueError(f"Malformed weighted reward term {token!r} in {raw!r}")
            try:
                weight = float(weight_str)
            except ValueError as exc:
                raise ValueError(f"Invalid reward weight {weight_str!r} in {raw!r}") from exc
            if not (math.isfinite(weight) and weight > 0.0):
                raise ValueError(f"Reward weight must be finite and > 0, got {weight} in {raw!r}")
        else:
            rm_type, weight = token, 1.0
        if rm_type in seen:
            raise ValueError(f"Duplicate reward {rm_type!r} in {raw!r}")
        seen.add(rm_type)
        terms.append((rm_type, weight))
    return tuple(terms)


def parse_per_view_mapping(raw: str | None, cast: Callable[[str], Any], *, flag_name: str) -> dict[str | None, Any]:
    """Parse either a scalar string into `{None: cast(raw)}` or `view=val,...` into `{view: cast(val)}`."""
    text = (raw or "").strip()
    if not text:
        return {}
    if "=" not in text:
        return {None: cast(text)}
    parsed: dict[str | None, Any] = {}
    for segment in text.split(","):
        entry = segment.strip()
        if not entry:
            continue
        key, sep, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise ValueError(f"Invalid {flag_name} entry {entry!r}; expected view=value")
        if key in parsed:
            raise ValueError(f"Duplicate view {key!r} in {flag_name} {raw!r}")
        parsed[key] = cast(value)
    return parsed


def parse_per_view_rm_type(raw: str | None) -> dict[str | None, tuple[tuple[str, float], ...]]:
    """Parse `--rm-type` into `{None: weights}` or `{view_name: weights}`."""
    return parse_per_view_mapping(raw, parse_rm_spec, flag_name="--rm-type")


def parse_per_view_reward_key(raw: str | None) -> dict[str | None, str]:
    """Parse `--reward-key` / `--eval-reward-key` into `{None: key}` or `{view_name: key}`."""
    return parse_per_view_mapping(raw, str, flag_name="--reward-key")


def validate_view_keys(flag_name: str, mapping: dict[str | None, Any], view_names: Sequence[str]) -> None:
    """Reject keys in `mapping` that do not match any active view in `view_names`."""
    if mapping and None not in mapping:
        unknown = sorted(set(mapping) - set(view_names))
        if unknown:
            raise ValueError(f"{flag_name} references unknown stream view(s) {unknown}; valid: {list(view_names)}")


def resolve_reward_specs(args: Any, view_names: Sequence[str]) -> dict[str, RewardSpec]:
    """Resolve CLI `--rm-type` and `--reward-key` into one `RewardSpec` per active `view_name`.

    Args:
        args: Parsed CLI namespace containing `loss_type`, `rm_type`, `custom_rm_path`, and `reward_key`.
        view_names: Ordered active `StreamView` names for the current run.

    Returns:
        Ordered mapping `{view_name: RewardSpec}` for every view in `view_names`.
    """
    names = list(view_names)
    rm_by_view = parse_per_view_rm_type(args.rm_type)
    key_by_view = parse_per_view_reward_key(args.reward_key)
    validate_view_keys("--rm-type", rm_by_view, names)
    validate_view_keys("--reward-key", key_by_view, names)

    has_named_rm = bool(rm_by_view) and None not in rm_by_view
    uses_builtin_rm = args.loss_type not in UNREWARDED_LOSS_TYPES and not args.custom_rm_path
    if uses_builtin_rm:
        if has_named_rm:
            missing = [name for name in names if name not in rm_by_view]
            if missing:
                raise ValueError(f"--rm-type missing reward assignment for view(s) {missing}; valid: {names}")
        for weights in rm_by_view.values():
            for rm_type, _ in weights:
                if rm_type not in BUILTIN_RM_TYPES:
                    raise ValueError(f"Unknown reward {rm_type!r} in --rm-type; valid: {sorted(BUILTIN_RM_TYPES)}")

    allow_override = not is_extended_rm_expression(args.rm_type) and not args.custom_rm_path
    return {
        name: RewardSpec(
            weights=rm_by_view.get(name, rm_by_view.get(None, ())) if uses_builtin_rm else (),
            reward_key=key_by_view.get(name, key_by_view.get(None)),
            allow_metadata_override=allow_override and len(names) == 1,
        )
        for name in names
    }


def resolve_eval_reward_specs(args: Any) -> dict[str, RewardSpec] | None:
    """Resolve `args.rm_type` for evaluation when it uses weighted or per-view syntax; else `None`."""
    if args.custom_rm_path or not is_extended_rm_expression(args.rm_type):
        return None
    rm_by_view = parse_per_view_rm_type(args.rm_type)
    raw_eval_key = args.eval_reward_key if args.eval_reward_key is not None else args.reward_key
    key_by_view = parse_per_view_reward_key(raw_eval_key)
    for weights in rm_by_view.values():
        for rm_type, _ in weights:
            if rm_type not in BUILTIN_RM_TYPES:
                raise ValueError(f"Unknown reward {rm_type!r} in --rm-type; valid: {sorted(BUILTIN_RM_TYPES)}")
    if None in rm_by_view:
        return {"eval": RewardSpec(weights=rm_by_view[None], reward_key=key_by_view.get(None))}
    validate_view_keys("--eval-reward-key", key_by_view, list(rm_by_view))
    return {
        view_name: RewardSpec(weights=weights, reward_key=key_by_view.get(view_name, key_by_view.get(None)))
        for view_name, weights in rm_by_view.items()
        if view_name is not None
    }


def requires_decoded_media(args: Any) -> bool:
    """Return True unless every view specifies `--rm-type none` without `--custom-rm-path`."""
    if args.custom_rm_path or not args.rm_type:
        return True
    parsed = parse_per_view_rm_type(args.rm_type)
    return any(rm_type != "none" for weights in parsed.values() for rm_type, _ in weights)
