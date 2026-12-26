"""StreamGroup: resolves supervised streams into one or more `StreamView` optimization views."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

from miles.streams.view import StreamView

STREAM_MODES = ("separate", "flatten")


def _parse_positive_weight(value: str, raw: str | None) -> float:
    try:
        weight = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid --stream-loss-weight value {value!r} in {raw!r}") from exc
    if not (math.isfinite(weight) and weight > 0.0):
        raise ValueError(f"--stream-loss-weight must be finite and > 0, got {weight} in {raw!r}")
    return weight


def parse_stream_loss_weights(raw: str | None, streams: Sequence[str]) -> dict[str, float]:
    """Parse `--stream-loss-weight` (`"visual=1.0,audio=0.5"` or `"1.0"`) for `streams`."""
    stream_tuple = tuple(streams)
    text = (raw or "").strip()
    if not text:
        return dict.fromkeys(stream_tuple, 1.0)
    if "=" not in text:
        weight = _parse_positive_weight(text, raw)
        return dict.fromkeys(stream_tuple, weight)
    weights: dict[str, float] = {}
    for part in text.split(","):
        entry = part.strip()
        if not entry:
            continue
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


@dataclass(frozen=True)
class StreamGroup:
    """A run's supervised latent streams and the `StreamView`(s) they project into."""

    streams: tuple[str, ...]
    views: tuple[StreamView, ...]

    @property
    def view_names(self) -> tuple[str, ...]:
        return tuple(view.name for view in self.views)

    def iter_views(
        self,
        view_values: Mapping[str, torch.Tensor],
    ) -> Iterator[tuple[StreamView, torch.Tensor, str | None]]:
        """Yield `(view, view_values[view.name], metric_suffix)` for every optimization view.

        Args:
            view_values: Per-view `[B]` tensor map (e.g. `prepared.view_advantages`).

        Returns:
            Iterator of `(view, value, metric_suffix)` where `metric_suffix` is `None` when
            only one view exists (single-stream or `flatten`) and `view.name` under `separate`.
        """
        multi_view = len(self.views) > 1
        for view in self.views:
            yield view, view_values[view.name], (view.name if multi_view else None)


def build_stream_group(
    streams: Sequence[str],
    *,
    mode: str | None = None,
    raw_loss_weight: str | None = None,
) -> StreamGroup:
    """Resolve `streams` and `--stream-mode` / `--stream-loss-weight` into a `StreamGroup`.

    Args:
        streams: Ordered supervised physical stream names.
        mode: `None`, `"separate"`, or `"flatten"`.
        raw_loss_weight: Optional `--stream-loss-weight` string (`"visual=1.0,audio=0.5"`).

    Returns:
        `StreamGroup` holding `streams` and their projected `StreamView`(s).
    """
    stream_tuple = tuple(streams)
    if not stream_tuple:
        raise ValueError("StreamGroup requires at least one supervised stream")
    if mode is not None and mode not in STREAM_MODES:
        raise ValueError(f"Unknown --stream-mode {mode!r}; expected one of {STREAM_MODES}")
    if len(stream_tuple) == 1:
        sole = stream_tuple[0]
        sole_weight = parse_stream_loss_weights(raw_loss_weight, stream_tuple)[sole] if raw_loss_weight else 1.0
        return StreamGroup(
            streams=stream_tuple,
            views=(StreamView(name=sole, streams=(sole,), loss_weight=sole_weight),),
        )
    if mode is None:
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
        return StreamGroup(streams=stream_tuple, views=(StreamView(name="joint", streams=stream_tuple),))
    weights = parse_stream_loss_weights(raw_loss_weight, stream_tuple)
    views = tuple(StreamView(name=stream, streams=(stream,), loss_weight=weights[stream]) for stream in stream_tuple)
    return StreamGroup(streams=stream_tuple, views=views)
