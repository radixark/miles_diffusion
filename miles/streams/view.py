"""StreamView: rank-invariant tensor projection, loss weighting, and `--stream-mode` resolution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

STREAM_MODES = ("separate", "flatten")
STREAM_FILTER_POLICIES = ("any", "all", "primary")


@dataclass(frozen=True)
class StreamView:
    """One optimization view (`separate` singleton or `flatten` joint).

    `cat_tensor` returns the stream's native `[B, ...]` tensor without copying for a singleton
    view and a flattened `[B, D]` concatenation across `streams` for a multi-stream view. Loss
    formulas operating on a `StreamView` must be rank-invariant beyond dimension 0 (reduce via
    `view.reduce_mean` or `flatten(1)`).
    """

    name: str
    streams: tuple[str, ...]
    loss_weight: float = 1.0

    def cat_tensor(self, tensors_by_stream: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return `[B, ...]` zero-copy for 1 stream, or `[B, sum(D_s)]` concatenated across `streams`."""
        if len(self.streams) == 1:
            return tensors_by_stream[self.streams[0]]
        bsz = tensors_by_stream[self.streams[0]].shape[0]
        return torch.cat([tensors_by_stream[stream].reshape(bsz, -1) for stream in self.streams], dim=1)

    def cat_broadcast(
        self,
        scalars_by_stream: Mapping[str, torch.Tensor],
        reference_by_stream: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Broadcast per-sample `[B]` stream scalars to match `cat_tensor(reference_by_stream)`."""
        if len(self.streams) == 1:
            stream = self.streams[0]
            ref = reference_by_stream[stream]
            return scalars_by_stream[stream].view(ref.shape[0], *([1] * (ref.ndim - 1)))
        bsz = reference_by_stream[self.streams[0]].shape[0]
        parts = [
            scalars_by_stream[stream].view(bsz, 1).expand(bsz, reference_by_stream[stream][0].numel())
            for stream in self.streams
        ]
        return torch.cat(parts, dim=1)

    def mean_scalar(
        self,
        scalars_by_stream: Mapping[str, torch.Tensor],
        reference_by_stream: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Return `[B]` stream scalars directly for 1 stream, or element-count-weighted `[B]` mean."""
        if len(self.streams) == 1:
            return scalars_by_stream[self.streams[0]]
        counts = [reference_by_stream[stream][0].numel() for stream in self.streams]
        total = float(sum(counts))
        return sum(
            (count / total) * scalars_by_stream[stream] for stream, count in zip(self.streams, counts, strict=True)
        )

    def scale_and_reduce_mean(
        self,
        per_element: torch.Tensor,
        scalars_by_stream: Mapping[str, torch.Tensor],
        reference_by_stream: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Scale each stream's elements by its `[B]` scalar and average across non-batch dimensions."""
        if len(self.streams) == 1:
            return scalars_by_stream[self.streams[0]] * per_element.flatten(1).mean(dim=1)
        return (self.cat_broadcast(scalars_by_stream, reference_by_stream) * per_element).mean(dim=1)

    def reduce_mean(self, per_element: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
        """Reduce a `[B, ...]` per-element tensor from `cat_tensor` across non-batch dimensions."""
        return per_element.mean(dim=tuple(range(1, per_element.ndim)), keepdim=keepdim)

    def weight_loss(self, loss_sum: torch.Tensor) -> torch.Tensor:
        """Scale `loss_sum` by `loss_weight`, skipping `* 1.0` to preserve single-stream fp32 rounding."""
        return loss_sum if self.loss_weight == 1.0 else self.loss_weight * loss_sum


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
