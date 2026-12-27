"""Latent stream view projections (`separate` / `flatten`) for diffusion RL."""

from miles.streams.group import STREAM_FILTER_POLICIES, STREAM_MODES, build_stream_views, parse_stream_loss_weights
from miles.streams.view import StreamView

__all__ = [
    "STREAM_FILTER_POLICIES",
    "STREAM_MODES",
    "StreamView",
    "build_stream_views",
    "parse_stream_loss_weights",
]
