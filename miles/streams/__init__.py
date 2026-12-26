"""Latent stream group and view projections (`separate` / `flatten`) for diffusion RL."""

from miles.streams.group import (
    STREAM_FILTER_POLICIES,
    STREAM_MODES,
    StreamGroup,
    build_joint_stream_group,
    build_stream_group,
    parse_stream_loss_weights,
)
from miles.streams.view import StreamView

__all__ = [
    "STREAM_FILTER_POLICIES",
    "STREAM_MODES",
    "StreamGroup",
    "StreamView",
    "build_joint_stream_group",
    "build_stream_group",
    "parse_stream_loss_weights",
]
