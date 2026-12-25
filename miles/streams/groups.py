"""StreamGroup topology primitive (stdlib-only)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StreamGroup:
    """One optimization unit: a singleton physical stream (separate) or concatenated streams (flatten)."""

    name: str
    streams: tuple[str, ...]
    loss_weight: float = 1.0
    reward_weights: tuple[tuple[str, float], ...] = ()
    reward_key: str | None = None


__all__ = ["StreamGroup"]
