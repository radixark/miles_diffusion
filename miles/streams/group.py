"""Resolves supervised streams and `--stream-mode` / `--stream-loss-weight` into `StreamView`s."""

from __future__ import annotations

import math
from collections.abc import Sequence

from miles.streams.view import StreamView

STREAM_MODES = ("separate", "flatten")
STREAM_FILTER_POLICIES = ("any", "all", "primary")


def _parse_positive_weight(value: str, raw: str | None) -> float:
    try:
        weight = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid --stream-loss-weight value {value!r} in {raw!r}") from exc
    if not (math.isfinite(weight) and weight > 0.0):
        raise ValueError(f"--stream-loss-weight must be finite and > 0, got {weight} in {raw!r}")
    return weight


def parse_stream_loss_weights(raw: str | None, streams: Sequence[str]) -> dict[str, float]:
    """Parse `--stream-loss-weight` (`"visual=1.0,audio=0.5"`) for `streams`."""
    stream_tuple = tuple(streams)
    text = (raw or "").strip()
    if not text:
        return dict.fromkeys(stream_tuple, 1.0)
    weights: dict[str, float] = {}
    for part in text.split(","):
        entry = part.strip()
        if not entry:
            raise ValueError(f"Empty entry in --stream-loss-weight {raw!r}")
        name, sep, value = entry.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name or not value:
            raise ValueError(f"Invalid --stream-loss-weight entry {entry!r}; expected stream=weight")
        if name in weights:
            raise ValueError(f"Duplicate stream {name!r} in --stream-loss-weight {raw!r}")
        weights[name] = _parse_positive_weight(value, raw)
    unknown = sorted(set(weights) - set(stream_tuple))
    if unknown:
        raise ValueError(
            f"--stream-loss-weight references unknown supervised stream(s) {unknown}; valid: {list(stream_tuple)}"
        )
    return {stream: weights.get(stream, 1.0) for stream in stream_tuple}


def build_stream_views(
    streams: Sequence[str],
    *,
    mode: str | None = None,
    raw_loss_weight: str | None = None,
) -> tuple[StreamView, ...]:
    """Resolve `streams` and `--stream-mode` / `--stream-loss-weight` into `StreamView`s."""
    stream_tuple = tuple(streams)
    if not stream_tuple:
        raise ValueError("build_stream_views requires at least one supervised stream")
    if mode is not None and mode not in STREAM_MODES:
        raise ValueError(f"Unknown --stream-mode {mode!r}; expected one of {STREAM_MODES}")
    if len(stream_tuple) == 1 and (mode is not None or raw_loss_weight is not None):
        raise ValueError(
            "--stream-mode and --stream-loss-weight require multiple supervised streams; "
            f"got single stream {list(stream_tuple)}"
        )
    if len(stream_tuple) > 1 and mode is None:
        raise ValueError(
            f"Multiple supervised streams {list(stream_tuple)} require explicit --stream-mode "
            f"({' or '.join(STREAM_MODES)})"
        )
    if mode == "flatten":
        if raw_loss_weight is not None:
            raise ValueError(
                "--stream-loss-weight is only valid with --stream-mode separate; "
                "--stream-mode flatten concatenates streams into one joint view weighted by element count"
            )
        return (StreamView(name="joint", streams=stream_tuple),)
    weights = parse_stream_loss_weights(raw_loss_weight, stream_tuple)
    return tuple(StreamView(name=stream, streams=(stream,), loss_weight=weights[stream]) for stream in stream_tuple)
