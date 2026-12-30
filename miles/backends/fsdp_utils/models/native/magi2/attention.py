"""MAGI-2 attention backend selection."""

from __future__ import annotations

import torch

from miles.backends.fsdp_utils.models.sink_attention import select_sink_attention

from .modeling import Attention


def set_attention_backend(model: torch.nn.Module, backend: str) -> None:
    attend = select_sink_attention(backend)
    for module in model.modules():
        if isinstance(module, Attention):
            module.attend = attend
