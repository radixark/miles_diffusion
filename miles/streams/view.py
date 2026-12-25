"""LogicalStreamView: project one StreamGroup's physical streams into a single view.

Single-stream groups pass tensors through zero-copy for exact bitwise parity with
legacy single-stream formulas. Multi-stream flattened groups concatenate physical
stream tensors along feature dimension 1 so any objective computes one joint loss
over the concatenated tensor.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import torch

from miles.streams.groups import StreamGroup


class LogicalStreamView:
    """Projection of one :class:`StreamGroup`'s physical stream tensors into a single logical tensor."""

    def __init__(self, group: StreamGroup) -> None:
        self.group = group
        self.streams = group.streams
        self.is_singleton = len(group.streams) == 1

    def cat_tensor(
        self,
        tensors_by_stream: Mapping[str, torch.Tensor],
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return the singleton stream tensor zero-copy, or concat flattened streams along dim=1."""
        if self.is_singleton:
            tensor = tensors_by_stream[self.streams[0]]
            return tensor if dtype is None or tensor.dtype == dtype else tensor.to(dtype=dtype)
        parts = [tensors_by_stream[s] for s in self.streams]
        target_dtype = dtype
        if target_dtype is None:
            target_dtype = parts[0].dtype
            for part in parts[1:]:
                target_dtype = torch.promote_types(target_dtype, part.dtype)
        flat = [
            (part if part.dtype == target_dtype else part.to(dtype=target_dtype)).reshape(part.shape[0], -1)
            for part in parts
        ]
        return torch.cat(flat, dim=1)

    def cat_broadcast(
        self,
        values_by_stream: Mapping[str, torch.Tensor],
        reference_tensors: Mapping[str, torch.Tensor],
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Broadcast per-sample stream values ``[B]`` to match ``cat_tensor(reference_tensors)`` shape."""
        if self.is_singleton:
            s = self.streams[0]
            val = values_by_stream[s]
            ref = reference_tensors[s]
            out = val.reshape(val.shape[0], *([1] * (ref.ndim - 1)))
            return out if dtype is None or out.dtype == dtype else out.to(dtype=dtype)
        parts = []
        for s in self.streams:
            val = values_by_stream[s]
            ref = reference_tensors[s]
            width = ref.reshape(ref.shape[0], -1).shape[1]
            v = val if dtype is None or val.dtype == dtype else val.to(dtype=dtype)
            parts.append(v.reshape(v.shape[0], 1).expand(v.shape[0], width))
        return torch.cat(parts, dim=1)

    def combine_mean_scalar(
        self,
        means_by_stream: Mapping[str, torch.Tensor],
        reference_tensors: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Element-count-weighted mean of per-stream scalar/per-sample means across ``self.streams``."""
        if self.is_singleton:
            return means_by_stream[self.streams[0]]
        total_elems = 0
        weighted_sum = None
        for s in self.streams:
            ref = reference_tensors[s]
            n_elems = ref.reshape(ref.shape[0], -1).shape[1]
            term = means_by_stream[s] * float(n_elems)
            weighted_sum = term if weighted_sum is None else weighted_sum + term
            total_elems += n_elems
        return weighted_sum / float(max(total_elems, 1))


def active_stream_groups(
    args,
    default_streams: Sequence[str],
    *,
    default_flatten: bool = False,
) -> tuple[StreamGroup, ...]:
    """Return ``args.stream_groups`` if resolved, else derive fallback groups from ``default_streams``."""
    groups = getattr(args, "stream_groups", None)
    if groups:
        return tuple(groups)
    streams = tuple(default_streams)
    if len(streams) <= 1:
        return (StreamGroup(name=streams[0], streams=streams),) if streams else ()
    mode = getattr(args, "stream_mode", None)
    if mode == "flatten" or (mode is None and default_flatten):
        return (StreamGroup(name="joint", streams=streams),)
    return tuple(StreamGroup(name=s, streams=(s,)) for s in streams)


def iter_stream_views(
    groups: Sequence[StreamGroup],
    advantages: torch.Tensor | Mapping[str, torch.Tensor] | None = None,
) -> Iterator[tuple[StreamGroup, LogicalStreamView, torch.Tensor | None, str | None]]:
    """Yield ``(group, view, group_advantage, metric_suffix)`` for each active stream group.

    ``metric_suffix`` is ``None`` for a single-group 1-stream run so single-stream
    metric keys match legacy runs identically; otherwise it is ``group.name``.
    """
    multi = len(groups) > 1 or any(len(g.streams) > 1 for g in groups)
    for group in groups:
        view = LogicalStreamView(group)
        if advantages is None:
            group_adv = None
        elif isinstance(advantages, Mapping):
            group_adv = advantages[group.name]
        else:
            group_adv = advantages
        suffix = group.name if multi else None
        yield group, view, group_adv, suffix
