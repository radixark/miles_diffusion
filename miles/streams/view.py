"""StreamView: rank-invariant tensor projection and loss weighting for one optimization view."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StreamView:
    """One optimization view produced by a `StreamGroup` (`separate` singleton or `flatten` joint).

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
