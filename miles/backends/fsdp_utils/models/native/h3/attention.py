"""MiniMax H3 attention backend selection."""

from __future__ import annotations

import importlib
from collections.abc import Callable

import torch

from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN

from . import modeling


def set_attention_backend(model: torch.nn.Module, backend: str) -> None:
    if backend == "native":
        attend = modeling.attend_with_sdpa
    elif backend in INSTALLED_FLASH_ATTN:
        attend = _attend_with_installed_flash(backend)
    else:
        raise ValueError(
            f"H3 --fsdp-attention-backend {backend!r} is not supported: choose native "
            f"or one of {sorted(INSTALLED_FLASH_ATTN)}"
        )
    for module in model.modules():
        if isinstance(module, modeling.Attention):
            module.attend = attend


def _attend_with_installed_flash(backend: str) -> Callable[..., torch.Tensor]:
    """The installed flash-attn package ``backend`` names, as an ``Attention.attend`` kernel."""
    package = importlib.import_module(INSTALLED_FLASH_ATTN[backend][0])

    def attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        # read at each call: deterministic mode replaces the package's function
        out = package.flash_attn_func(q=query, k=key, v=value)
        # flash-attn 4 returns (out, lse)
        return out[0] if isinstance(out, tuple) else out

    return attend
