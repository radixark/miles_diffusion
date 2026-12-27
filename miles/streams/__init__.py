"""Latent stream view projections (`separate` / `flatten`) for diffusion RL."""

from miles.streams.view import (
    STREAM_FILTER_POLICIES,
    STREAM_MODES,
    StreamView,
    build_stream_views,
    parse_stream_loss_weights,
)

__all__ = [
    "STREAM_FILTER_POLICIES",
    "STREAM_MODES",
    "StreamView",
    "build_stream_views",
    "parse_stream_loss_weights",
]
