"""MiniMax H3 attention backend selection."""

from __future__ import annotations

import torch


def set_attention_backend(model: torch.nn.Module, backend: str) -> None:
    if backend != "native":
        raise ValueError(
            f"H3 --fsdp-attention-backend {backend!r} is not supported: the model calls torch's "
            "scaled_dot_product_attention, which is 'native'"
        )
