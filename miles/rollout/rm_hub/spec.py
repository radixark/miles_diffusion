"""RewardSpec parsing and validation for single, linear-combination, and per-stream-view `--rm-type` / `--reward-key`."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from miles.rollout.rm_hub import BUILTIN_RM_TYPES

UNREWARDED_LOSS_TYPES = frozenset({"sft_loss"})

_TERM_RE = re.compile(
    r"\s*([+-]?)\s*(?:((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[iI][nN][fF]|[nN][aA][nN])\s*\*\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*(?::[A-Za-z_][A-Za-z0-9_]*)?)\s*"
)


@dataclass(frozen=True)
class RewardSpec:
    """Linear combination `weights` of `(target, weight)` terms for one `StreamView`."""

    weights: tuple[tuple[str, float], ...] = ()
    reward_key: str | None = None


def is_extended_rm_expression(raw: str | None) -> bool:
    """Return True when `raw` uses linear-combination (`+`, `-`, `*`), subkey (`:`), or per-stream-view (`=`) syntax."""
    text = (raw or "").strip()
    return bool(text) and any(char in text for char in ("=", "+", "-", "*", ":"))


def parse_rm_spec(raw: str) -> tuple[tuple[str, float], ...]:
    """Parse a linear combination such as `"pickscore"`, `"1.0*pickscore+0.0*hps"`, or `"pickscore-0.2*audiobox:ce"`."""
    text = raw.strip()
    if not text:
        raise ValueError("Reward specification must be non-empty")
    terms: list[tuple[str, float]] = []
    seen: set[str] = set()
    pos = 0
    while pos < len(text):
        match = _TERM_RE.match(text, pos)
        if match is None or (pos > 0 and not match.group(1)):
            raise ValueError(f"Malformed reward expression {raw!r}")
        sign_str, weight_str, target = match.groups()
        sign = -1.0 if sign_str == "-" else 1.0
        weight = sign * (float(weight_str) if weight_str is not None else 1.0)
        if not math.isfinite(weight):
            raise ValueError(f"Reward weight must be finite, got {weight} in {raw!r}")
        if target in seen:
            raise ValueError(f"Duplicate reward {target!r} in {raw!r}")
        seen.add(target)
        terms.append((target, weight))
        pos = match.end()
    return tuple(terms)


def parse_per_stream_view_mapping(
    raw: str | None, cast: Callable[[str], Any], *, flag_name: str
) -> dict[str | None, Any]:
    """Parse either a scalar string into `{None: cast(raw)}` or `stream_view=val,...` into `{stream_view: cast(val)}`."""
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
            raise ValueError(f"Invalid {flag_name} entry {entry!r}; expected stream_view=value")
        if key in parsed:
            raise ValueError(f"Duplicate stream view {key!r} in {flag_name} {raw!r}")
        parsed[key] = cast(value)
    return parsed


def parse_per_stream_view_rm_type(raw: str | None) -> dict[str | None, tuple[tuple[str, float], ...]]:
    """Parse `--rm-type` into `{None: weights}` or `{stream_view_name: weights}`."""
    return parse_per_stream_view_mapping(raw, parse_rm_spec, flag_name="--rm-type")


def parse_per_stream_view_reward_key(raw: str | None) -> dict[str | None, str]:
    """Parse `--reward-key` / `--eval-reward-key` into `{None: key}` or `{stream_view_name: key}`."""
    return parse_per_stream_view_mapping(raw, str, flag_name="--reward-key")


def validate_stream_view_keys(
    flag_name: str, mapping: dict[str | None, Any], stream_view_names: Sequence[str]
) -> None:
    """Reject keys in `mapping` that do not match any active `StreamView` in `stream_view_names`."""
    if mapping and None not in mapping:
        unknown = sorted(set(mapping) - set(stream_view_names))
        if unknown:
            raise ValueError(
                f"{flag_name} references unknown stream view(s) {unknown}; valid: {list(stream_view_names)}"
            )


def resolve_reward_specs(
    args: Any, stream_view_names: Sequence[str], *, evaluation: bool = False
) -> dict[str, RewardSpec]:
    """Resolve `--rm-type` and `--reward-key` / `--eval-reward-key` into `{stream_view_name: RewardSpec}`."""
    if not evaluation and args.loss_type in UNREWARDED_LOSS_TYPES and not args.custom_rm_path:
        return {name: RewardSpec() for name in stream_view_names}

    rm_by_stream_view = parse_per_stream_view_rm_type(args.rm_type)
    raw_key = (
        args.eval_reward_key
        if args.eval_reward_key is not None
        else args.reward_key if evaluation else args.reward_key
    )
    key_by_stream_view = parse_per_stream_view_reward_key(raw_key)
    names = (
        list(rm_by_stream_view)
        if (evaluation and rm_by_stream_view and None not in rm_by_stream_view and len(stream_view_names) <= 1)
        else list(stream_view_names)
    )

    validate_stream_view_keys("--rm-type", rm_by_stream_view, names)
    validate_stream_view_keys("--eval-reward-key" if evaluation else "--reward-key", key_by_stream_view, names)

    if rm_by_stream_view and None not in rm_by_stream_view:
        missing = [name for name in names if name not in rm_by_stream_view]
        if missing:
            raise ValueError(f"--rm-type missing reward assignment for stream view(s) {missing}; valid: {names}")

    if not args.custom_rm_path:
        for weights in rm_by_stream_view.values():
            for target, _ in weights:
                rm_name, _, _ = target.partition(":")
                if rm_name not in BUILTIN_RM_TYPES:
                    raise ValueError(f"Unknown reward {rm_name!r} in --rm-type; valid: {sorted(BUILTIN_RM_TYPES)}")

    return {
        name: RewardSpec(
            weights=rm_by_stream_view.get(name, rm_by_stream_view.get(None, ())),
            reward_key=key_by_stream_view.get(name, key_by_stream_view.get(None)),
        )
        for name in names
    }


def requires_decoded_media(args: Any) -> bool:
    """Return True unless every stream view specifies `--rm-type none` without `--custom-rm-path`."""
    if args.custom_rm_path or not args.rm_type:
        return True
    parsed = parse_per_stream_view_rm_type(args.rm_type)
    return any(target.partition(":")[0] != "none" for weights in parsed.values() for target, _ in weights)
