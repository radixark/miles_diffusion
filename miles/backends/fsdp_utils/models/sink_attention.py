"""Attention with a learned sink per query head, on the flash-attn packages installed in the image.

A sink is one more logit in every query's softmax, whose value vector is zero. It only scales the attention output, by
the share of the softmax it leaves to the keys: ``sigmoid(lse - sink)``, with the log-sum-exp flash-attn returns.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable

import torch

from .diffusers.installed_flash_attn import FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD, INSTALLED_FLASH_ATTN


def select_sink_attention(backend: str) -> Callable[..., torch.Tensor]:
    """The attention ``backend`` runs: ``attend(query, key, value, sinks)``.

    Args:
        backend: a ``--fsdp-attention-backend`` value, ``_flash_3`` or ``_flash_4``.

    Returns:
        A function of query [B, S, H, D], key and value [B, T, G, D] with G dividing H, and float32 sinks [H], to
        [B, S, H, D].
    """
    if backend == "_flash_3":
        return _Flash3SinkAttention.apply
    if backend == "_flash_4":
        return functools.partial(_attend, backend)
    raise ValueError(f"attention sinks need the log-sum-exp of _flash_3 or _flash_4, not backend {backend!r}")


def _attend(backend: str, query, key, value, sinks) -> torch.Tensor:
    out, lse = _flash_attention(backend, query, key, value)
    return _scale_by_sinks(out, lse, sinks)


def _flash_attention(backend: str, query, key, value) -> tuple[torch.Tensor, torch.Tensor]:
    # read at each call: deterministic mode replaces the package's function
    flash_attn_func = importlib.import_module(INSTALLED_FLASH_ATTN[backend][0]).flash_attn_func
    return_lse = {FLASH_ATTN_FUNC_RETURN_LSE_KEYWORD[backend]: True}
    return flash_attn_func(query, key, value, softmax_scale=query.shape[-1] ** -0.5, **return_lse)[:2]


def _scale_by_sinks(out, lse, sinks) -> torch.Tensor:
    kept = torch.sigmoid(lse.transpose(1, 2).float() - sinks)  # lse is [B, H, S]
    return (out.float() * kept[..., None]).to(out.dtype)


class _Flash3SinkAttention(torch.autograd.Function):
    """flash-attn 3 returns the log-sum-exp but drops its gradient, which query and key need here."""

    @staticmethod
    def forward(ctx, query, key, value, sinks):
        out, lse = _flash_attention("_flash_3", query, key, value)
        out = _scale_by_sinks(out, lse, sinks)
        ctx.save_for_backward(query, key, value, out, lse, sinks)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from flash_attn_interface import _flash_attn_backward

        query, key, value, out, lse, sinks = ctx.saved_tensors
        # out and this log-sum-exp are those of the softmax that has the sinks in it, so flash-attn's formula holds.
        lse_with_sinks = torch.logaddexp(lse, sinks[None, :, None])
        grad_query, grad_key, grad_value, _ = _flash_attn_backward(
            grad_out,
            query,
            key,
            value,
            out,
            lse_with_sinks,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            sequed_q=None,
            sequed_k=None,
            max_seqlen_q=query.shape[1],
            max_seqlen_k=key.shape[1],
            dq=torch.empty_like(query),
            dk=torch.empty_like(key),
            dv=torch.empty_like(value),
            softmax_scale=query.shape[-1] ** -0.5,
            causal=False,
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )
        sink_share = torch.sigmoid(sinks - lse.transpose(1, 2).float())
        grad_sinks = -(sink_share * (out.float() * grad_out.float()).sum(dim=-1)).sum(dim=(0, 1))
        return grad_query, grad_key, grad_value, grad_sinks
