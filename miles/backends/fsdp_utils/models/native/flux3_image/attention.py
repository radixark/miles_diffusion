"""FLUX.3 image attention backend selection."""

from __future__ import annotations

import torch

from ..attention import resolve_native_attention_kernel
from . import modeling


def set_attention_backend(model: torch.nn.Module, backend: str) -> None:
    attend = resolve_native_attention_kernel(backend, family="FLUX.3 image")
    for module in model.modules():
        if isinstance(module, modeling.Flux3ImageBlock):
            module.attend = attend
