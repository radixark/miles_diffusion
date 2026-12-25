"""MiniMax H3 attention backend selection."""

from __future__ import annotations

import importlib
from collections.abc import Callable

import torch

from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import (
    FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD,
    INSTALLED_FLASH_ATTN,
)

from ..attention import resolve_native_attention_kernel
from . import modeling


def set_attention_backend(model: torch.nn.Module, backend: str) -> None:
    attend = resolve_native_attention_kernel(backend, family="H3")
    attend_with_output_cache = (
        _attend_with_installed_flash_and_output_cache(backend)
        if backend in FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD
        else None
    )
    for module in model.modules():
        if isinstance(module, modeling.Attention):
            module.attend = attend
            module.attend_with_output_cache = attend_with_output_cache


class _FlashAttentionFromCache(torch.autograd.Function):
    """What a checkpointed block's recomputation runs in place of flash-attn's ``FlashAttnFunc``, kernel left out.

    Gradient checkpointing recomputes a block to collect, in their order, the tensors its first pass saved for the
    backward, and hands them to the first pass's own nodes. ``FlashAttnFunc`` saves (q, k, v, out, lse): the three
    inputs are the recomputation's, ``out`` and ``lse`` the ones the first pass cached.
    """

    @staticmethod
    def forward(ctx, query, key, value, out, lse):
        ctx.save_for_backward(query, key, value, out, lse)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_out):
        raise AssertionError("gradient checkpointing differentiates a block's first pass, never its recomputation")


def _attend_with_installed_flash_and_output_cache(backend: str) -> Callable[..., torch.Tensor]:
    """The installed flash-attn package ``backend`` names, as an ``Attention.attend_with_output_cache`` kernel."""
    package = importlib.import_module(INSTALLED_FLASH_ATTN[backend][0])
    return_lse = {FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD[backend]: True}

    def attend_with_output_cache(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, output_cache: modeling.AttentionOutputCache
    ) -> torch.Tensor:
        out_and_lse = output_cache.take()
        if out_and_lse is not None:
            return _FlashAttentionFromCache.apply(query, key, value, *out_and_lse)
        # read at each call: deterministic mode replaces the package's function
        out, lse = package.flash_attn_func(q=query, k=key, v=value, **return_lse)
        # detached: the block's graph holds the cache
        output_cache.offer(out.detach(), lse.detach())
        return out

    return attend_with_output_cache
