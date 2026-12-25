"""Frozen-encoder resolution per model family and --diffusion-task, delegated to MODEL_REGISTRY."""

from __future__ import annotations

from miles.plugins.registry import MODEL_REGISTRY


def get_encoder(family: str | None, task: str | None):
    plugin = MODEL_REGISTRY.maybe_get(family)
    if plugin is not None:
        encoder = plugin.get_sft_encoder(task)
        if encoder is not None:
            return encoder
    raise ValueError(f"no encoder_hub entry for model family {family!r}")
