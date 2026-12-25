"""Shared attention kernel selection for native FSDP transformer packages."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType

import torch
import torch.nn.functional as F

from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN

AttentionKernel = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def attend_with_sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """torch's SDPA on ``[B, S, heads, head_dim]`` tensors, in and out."""
    return F.scaled_dot_product_attention(
        query.permute(0, 2, 1, 3), key.permute(0, 2, 1, 3), value.permute(0, 2, 1, 3)
    ).permute(0, 2, 1, 3)


def attend_with_installed_flash(backend: str) -> AttentionKernel:
    """The installed flash-attn package ``backend`` names, on ``[B, S, heads, head_dim]`` tensors."""
    package = importlib.import_module(INSTALLED_FLASH_ATTN[backend][0])

    def attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        # Looked up per call so deterministic mode's patch on the module applies.
        out = package.flash_attn_func(q=query, k=key, v=value)
        # flash-attn 4 returns (out, lse).
        return out[0] if isinstance(out, tuple) else out

    return attend


def resolve_native_attention_kernel(backend: str, *, family: str) -> AttentionKernel:
    """Resolve ``--fsdp-attention-backend`` to a ``[B, S, heads, head_dim]`` attention callable."""
    if backend == "native":
        return attend_with_sdpa
    if backend in INSTALLED_FLASH_ATTN:
        return attend_with_installed_flash(backend)
    raise ValueError(
        f"{family} --fsdp-attention-backend {backend!r} is not supported: choose native "
        f"or one of {sorted(INSTALLED_FLASH_ATTN)}"
    )


def installed_flash_attention_entrypoints(backend: str) -> list[tuple[str, ModuleType, str]]:
    """The installed flash kernel ``backend`` names, which deterministic mode patches with ``deterministic=True``."""
    return [(backend, importlib.import_module(INSTALLED_FLASH_ATTN[backend][0]), "flash_attn_func")]


def required_flash_kernel_label(backend: str) -> str:
    return backend
