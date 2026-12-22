"""MiniMax H3 omni transformer, as the trainer runs it.

One packed attention sequence of video, audio and text rows; no cross-attention. Parameter names, their order and
shapes are those of diffusers' ``MiniMaxH3Transformer3DModel``, whose checkpoint it loads; the forward takes the same
tensors and computes the same values. One operation differs in its result: a trained modulation table is gathered
through float32 (``_select_rows``), which changes its bfloat16 gradient on CUDA. The rotary embedding and the
modulation are written differently to the same bits, for fewer passes over the sequence: the first per half of its
channels, the second with 1 + scale taken on the table before its rows are selected.
"""

from __future__ import annotations

import importlib
import logging
import math
from types import ModuleType

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN
from miles.backends.fsdp_utils.sequence_parallel.attention import usp_attention

logger = logging.getLogger(__name__)

# A row's modality tag: 0 video, 1 text, 2 audio. Each (timestep, modality) pair owns one row of an AdaLN table.
MODALITY_NUM = 3


def flash_attention_entrypoints(backend: str) -> list[tuple[str, ModuleType, str]]:
    """The installed flash kernel ``backend`` names, which deterministic mode patches with ``deterministic=True``."""
    return [(backend, importlib.import_module(INSTALLED_FLASH_ATTN[backend][0]), "flash_attn_func")]


def required_flash_kernel_label(backend: str) -> str:
    return backend


def enable_gradient_checkpointing(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = True


def enable_attention_output_cache(model: H3Transformer, *, max_nbytes: int) -> None:
    model.attention_output_cache_max_nbytes = max_nbytes


class AttentionOutputCacheBudget:
    """The memory one training forward may still spend on its blocks' attention output caches."""

    def __init__(self, nbytes: int):
        self.remaining_nbytes = nbytes
        self.num_cached_outputs = 0


class AttentionOutputCache:
    """A checkpointed block's attention output and log-sum-exp, kept from the block's first pass for its
    recomputation, which then runs no attention kernel. An output the forward's budget has no room for is not kept."""

    def __init__(self, budget: AttentionOutputCacheBudget):
        self._budget = budget
        self._out_and_lse = None

    def offer(self, out: torch.Tensor, lse: torch.Tensor) -> None:
        nbytes = out.nbytes + lse.nbytes
        if nbytes <= self._budget.remaining_nbytes:
            self._budget.remaining_nbytes -= nbytes
            self._budget.num_cached_outputs += 1
            self._out_and_lse = (out, lse)

    def take(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        out_and_lse, self._out_and_lse = self._out_and_lse, None
        return out_and_lse


def _apply_rotary_emb(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the leading ``cos.shape[-1]`` channels of every head; ``hidden_states`` is [B, S, heads, head_dim].

    diffusers computes ``rotary * cos + cat(-x2, x1) * sin`` over the halves (x1, x2) of the rotated channels, then
    concatenates the result with the other channels. The two halves are written out here, x1 * cos - x2 * sin and
    x2 * cos + x1 * sin: the same bits, since negating an operand only negates a product, without the negation and
    with one concatenation instead of two.
    """
    half = cos.shape[-1] // 2
    x1, x2, passed = hidden_states[..., :half], hidden_states[..., half : 2 * half], hidden_states[..., 2 * half :]
    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    return torch.cat(
        (x1 * cos[..., :half] - x2 * sin[..., :half], x2 * cos[..., half:] + x1 * sin[..., half:], passed), dim=-1
    )


class RotaryPosEmbed(nn.Module):
    """One set of ``rope_freq_dim`` frequencies shared by the (t, h, w) axes of a row's position."""

    def __init__(self, rope_freq_dim: int, rope_theta: float):
        super().__init__()
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


def attend_with_sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """torch's SDPA on [B, S, heads, head_dim] tensors, in and out."""
    return F.scaled_dot_product_attention(
        query.permute(0, 2, 1, 3), key.permute(0, 2, 1, 3), value.permute(0, 2, 1, 3)
    ).permute(0, 2, 1, 3)


class Attention(nn.Module):
    """Full self-attention with per-head RMSNorm on queries and keys."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, qk_norm_eps: float):
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        # (ulysses group, ring group) once the rows it sees are one shard of the sequence
        self.sequence_parallel_groups = None
        # the kernel, [B, S, heads, head_dim] in and out; attention.set_attention_backend swaps it
        self.attend = attend_with_sdpa
        # the kernel on a checkpointed block's AttentionOutputCache; None on a backend that has no such form
        self.attend_with_output_cache = None
        self.to_q = nn.Linear(hidden_size, heads * dim_head, bias=False)
        self.to_k = nn.Linear(hidden_size, heads * dim_head, bias=False)
        self.to_v = nn.Linear(hidden_size, heads * dim_head, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList([nn.Linear(heads * dim_head, hidden_size, bias=False)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_cache: AttentionOutputCache | None = None,
    ) -> torch.Tensor:
        query = self.norm_q(self.to_q(hidden_states).unflatten(-1, (-1, self.head_dim)))
        key = self.norm_k(self.to_k(hidden_states).unflatten(-1, (-1, self.head_dim)))
        value = self.to_v(hidden_states).unflatten(-1, (-1, self.head_dim))
        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)
        if self.sequence_parallel_groups is None:
            if output_cache is None:
                out = self.attend(query, key, value)
            else:
                out = self.attend_with_output_cache(query, key, value, output_cache)
        else:
            # Keys and values are gathered rather than rotated: the packed length is rarely a multiple of the
            # group, and one kernel call over the whole sequence is the attention itself.
            out = usp_attention(
                query,
                key,
                value,
                *self.sequence_parallel_groups,
                local_attention_fn=self.attend,
                ring_algorithm="gather",
            )
        return self.to_out[0](out.flatten(2, 3).type_as(query))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, inner_dim * 2, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return hidden_states * F.silu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        # The checkpoint names the output projection net.2: slot 1 is a dropout of probability 0 there.
        self.net = nn.ModuleList([SwiGLU(dim, inner_dim), nn.Identity(), nn.Linear(inner_dim, dim, bias=False)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[0](hidden_states))


def _select_rows(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``table.index_select(0, indices)`` with the gradient summed in float32: every sequence row of one timestep and
    modality selects the same table row, and CUDA's bfloat16 ``index_add_`` rounds that sum after each of them.

    A table no gradient reaches (a frozen AdaLN under LoRA, a no-grad forward) has no such sum: its rows are selected
    as they are, without a float32 copy of every sequence row."""
    if not table.requires_grad:
        return table.index_select(0, indices)
    return table.float().index_select(0, indices).to(table.dtype)


def _modulate(
    hidden_states: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """``hidden_states * (1 + scale[indices]) + shift[indices]``, each row of the sequence by its row of the tables.

    1 + scale is taken on the table's few rows before they are selected: every selected row gets the value it would
    get after, and the tables' gradients the same sums, without that pass over the sequence."""
    return hidden_states * _select_rows(1.0 + scale, indices) + _select_rows(shift, indices)


class AdaLayerNormModulation(nn.Module):
    """The six modulation tables of one block: [num_timesteps, time_embed_dim] -> 6 x [num_timesteps * MODALITY_NUM,
    hidden_size], rows ordered ``timestep_index * MODALITY_NUM + token_tag``."""

    def __init__(self, time_embed_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, 6 * hidden_size * MODALITY_NUM, bias=True)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = self.linear(F.silu(temb).to(self.linear.weight.dtype))
        return temb.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class AdaLayerNormOut(nn.Module):
    """Final norm, shift / scale modulated per row by the row's timestep."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        shift, scale = self.linear(F.silu(temb).to(self.linear.weight.dtype)).chunk(2, dim=-1)
        return _modulate(self.norm(hidden_states), scale, shift, timestep_indices)


class TokenRefinerBlock(nn.Module):
    """Pre-norm block over the text rows alone: no AdaLN, no rotary embedding."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, ffn_dim: int, norm_eps: float, qk_norm_eps: float):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = Attention(hidden_size, heads, dim_head, qk_norm_eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = FeedForward(hidden_size, ffn_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class TokenRefiner(nn.Module):
    def __init__(self, num_layers: int, final_norm_eps: float, **block_kwargs):
        super().__init__()
        self.refiner_blocks = nn.ModuleList([TokenRefinerBlock(**block_kwargs) for _ in range(num_layers)])
        self.final_norm = nn.RMSNorm(block_kwargs["hidden_size"], eps=final_norm_eps)
        self.gradient_checkpointing = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.refiner_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
            else:
                hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class TransformerBlock(nn.Module):
    """Pre-norm self-attention and feed-forward, each modulated per row from the block's AdaLN tables."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        dim_head: int,
        ffn_dim: int,
        time_embed_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = Attention(hidden_size, heads, dim_head, qk_norm_eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = FeedForward(hidden_size, ffn_dim)
        self.adaln_proj = AdaLayerNormModulation(time_embed_dim, hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_output_cache: AttentionOutputCache | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

        residual = hidden_states
        hidden_states = _modulate(self.norm1(hidden_states), scale_msa, shift_msa, adaln_indices)
        hidden_states = residual + _select_rows(gate_msa, adaln_indices) * self.attn(
            hidden_states, rotary_emb, attention_output_cache
        )

        residual = hidden_states
        hidden_states = _modulate(self.norm2(hidden_states), scale_mlp, shift_mlp, adaln_indices)
        return residual + _select_rows(gate_mlp, adaln_indices) * self.ff(hidden_states)


class TimestepEmbedding(nn.Module):
    def __init__(self, freq_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.freq_dim = freq_dim
        self.linear_1 = nn.Linear(freq_dim, hidden_dim, bias=True)
        self.linear_2 = nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half_dim = self.freq_dim // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timestep.device)
        angles = timestep[:, None].float() * torch.exp(exponent / half_dim)[None, :]
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return self.linear_2(F.silu(self.linear_1(embedding.to(self.linear_1.weight.dtype))))


class H3Transformer(nn.Module):
    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        audio_in_channels: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
    ):
        super().__init__()
        video_patch_dim = in_channels * math.prod(patch_size)
        block_kwargs = dict(
            hidden_size=hidden_size,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            ffn_dim=ffn_dim,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
        )

        self.proj_in = nn.Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(audio_in_channels, hidden_size, bias=True)
        self.context_embedder = nn.Linear(text_dim, hidden_size, bias=True)
        self.time_embedder = TimestepEmbedding(freq_dim, time_embed_hidden_dim, time_embed_dim)
        self.rope = RotaryPosEmbed(rope_freq_dim, rope_theta)
        self.token_refiner = TokenRefiner(num_refiner_layers, final_norm_eps, **block_kwargs)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(time_embed_dim=time_embed_dim, **block_kwargs) for _ in range(num_layers)]
        )
        self.norm_out = AdaLayerNormOut(hidden_size, time_embed_dim, final_norm_eps)
        self.proj_out = nn.Linear(hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(hidden_size, audio_in_channels, bias=True)
        self.gradient_checkpointing = False
        # what a training forward under gradient checkpointing may keep of its blocks' attention outputs; 0: none
        self.attention_output_cache_max_nbytes = 0
        self._logged_attention_output_cache = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The video and audio velocities of the rows ``video_indices`` / ``audio_indices`` address, in their order.

        ``hidden_states`` [B, video rows, patch dim], ``audio_hidden_states`` [B, audio rows, audio channels] and
        ``encoder_hidden_states`` [B, text rows, text dim] are scattered to the positions their ``*_indices`` give in
        the packed sequence. ``timestep`` holds the distinct times in the sequence, in [0, 1]; ``timestep_indices``,
        ``token_tags`` and ``position_ids`` ([seq_len, 3], the rotary (t, h, w)) describe every packed row.
        """
        rotary_emb = self.rope(position_ids)

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text_embeds = self.token_refiner(text_embeds)

        # The text rows set the dtype of the packed sequence.
        hidden_states = text_embeds.new_zeros((text_embeds.shape[0], position_ids.shape[0], text_embeds.shape[-1]))
        hidden_states = hidden_states.index_copy(1, text_indices, text_embeds)
        hidden_states = hidden_states.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        hidden_states = hidden_states.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self.time_embedder(timestep)
        adaln_indices = timestep_indices * MODALITY_NUM + token_tags
        checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
        cache_budget = (
            AttentionOutputCacheBudget(self.attention_output_cache_max_nbytes)
            if checkpointing and self.attention_output_cache_max_nbytes > 0
            else None
        )
        for block in self.transformer_blocks:
            if checkpointing:
                attention_output_cache = None if cache_budget is None else AttentionOutputCache(cache_budget)
                hidden_states = checkpoint(
                    block, hidden_states, temb, adaln_indices, rotary_emb, attention_output_cache, use_reentrant=False
                )
            else:
                hidden_states = block(hidden_states, temb, adaln_indices, rotary_emb)
        if cache_budget is not None and not self._logged_attention_output_cache:
            # a budget below one block's output keeps nothing, and the run would not show it
            self._logged_attention_output_cache = True
            logger.info(
                "Attention output cache: the first training forward (%d rows) kept %d of %d blocks' outputs "
                "in %.2f of %.2f GiB",
                hidden_states.shape[0] * hidden_states.shape[1],
                cache_budget.num_cached_outputs,
                len(self.transformer_blocks),
                (self.attention_output_cache_max_nbytes - cache_budget.remaining_nbytes) / 2**30,
                self.attention_output_cache_max_nbytes / 2**30,
            )

        hidden_states = self.norm_out(hidden_states, temb, timestep_indices).to(self.proj_out.weight.dtype)
        return (
            self.proj_out(hidden_states).index_select(1, video_indices),
            self.audio_proj_out(hidden_states).index_select(1, audio_indices),
        )
