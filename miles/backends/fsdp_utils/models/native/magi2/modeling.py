"""The MAGI-2 transformer, as the trainer runs it.

One sequence of video, audio, text and reference rows runs through layers of attention and an MLP, dense in the first
and last layers and a multi-head mixture of experts in the others. Parameter names and shapes are the released
checkpoint's, except that the experts are a module of their own (``loading.checkpoint_name``).

The values are bit for bit those of sglang-diffusion's ``exact`` quality at the same sequence-parallel size: every cast
below is one the inference code makes at the same place. sglang adds up a row's experts in any order, so it has to run
with ``torch.use_deterministic_algorithms`` for that; without it, two of its own runs differ too. Sequences shorter than
a clip (8372 rows at 4 ranks) can round differently in the experts.

A rank's rows are kept sorted by modality between the layers, so that a per-modality weight meets one slice of them.
Only attention needs them in the order of the sequence. Under sequence parallelism a rank holds an even share of the
rows, padding included, so the sequence is padded to a multiple of the ranks.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from miles.backends.fsdp_utils.expert_parallel import StackedExperts, run_experts
from miles.backends.fsdp_utils.models.diffusers.installed_flash_attn import INSTALLED_FLASH_ATTN
from miles.backends.fsdp_utils.models.grouped_linear import GroupedLinear, merge_lora
from miles.backends.fsdp_utils.sequence_parallel.attention import usp_attention


VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITIES = 3

# The two precisions of the forward: hidden rows and large projections, and everything the inference code widens.
HIDDEN_DTYPE = torch.bfloat16
WIDE_DTYPE = torch.float32

# A rank's experts run in this many calls, so that the SwiGLU features of one call are alive at a time. A rank gets
# as many rows whatever its share of the experts, so the calls are counted, not their experts. torch._grouped_mm takes
# fewer than 1024 experts.
CALLS_PER_LAYER = 8


def flash_attention_entrypoints(backend: str) -> list[tuple[str, ModuleType, str]]:
    """The installed flash kernel ``backend`` names, which deterministic mode patches with ``deterministic=True``."""
    return [(backend, importlib.import_module(INSTALLED_FLASH_ATTN[backend][0]), "flash_attn_func")]


def required_flash_kernel_label(backend: str) -> str:
    return backend


def enable_gradient_checkpointing(model: Magi2Transformer) -> None:
    model.gradient_checkpointing = True


@dataclass(frozen=True)
class RowOrder:
    """How this rank's rows go between the order of the sequence and the order of their modalities."""

    to_modality: torch.Tensor
    to_sequence: torch.Tensor
    rows_per_modality: list[int]

    @classmethod
    def of(cls, modality: torch.Tensor) -> RowOrder:
        to_modality = modality.argsort(stable=True)
        rows_per_modality = torch.bincount(modality, minlength=NUM_MODALITIES).tolist()
        return cls(to_modality, to_modality.argsort(), rows_per_modality)


# ----------------------------------------------- shared pieces ------------------------------------------------


def _rms_normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.to(WIDE_DTYPE)
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


class ModalityRMSNorm(nn.Module):
    """RMSNorm with one weight per modality, or one for all rows, on rows sorted by modality."""

    def __init__(self, dim: int, num_modalities: int = 1):
        super().__init__()
        self.num_modalities = num_modalities
        self.weight = nn.Parameter(torch.ones(num_modalities * dim))

    def forward(self, x: torch.Tensor, rows_per_modality: list[int]) -> torch.Tensor:
        x = _rms_normalize(x)
        if self.num_modalities == 1:
            return x * self.weight
        weights = self.weight.chunk(self.num_modalities)
        return torch.cat([rows * weight for rows, weight in zip(x.split(rows_per_modality), weights, strict=True)])


def _with_adapter(linear: GroupedLinear) -> list[torch.Tensor]:
    """``linear``'s weight, then its adapter's lora_A and lora_B while native LoRA runs it with one."""
    if linear.lora_scaling is None or not linear.lora_enabled:
        return [linear.weight]
    return [linear.weight, linear.lora_A.weight, linear.lora_B.weight]


class ModalityLinear(GroupedLinear):
    """A linear without bias, with one weight per modality or one for all rows, on rows sorted by modality.

    Its groups are the modalities, few enough to run one ``F.linear`` each, as the inference code does.
    """

    def __init__(self, in_features: int, out_features: int, num_modalities: int = 1):
        super().__init__(num_modalities, in_features, out_features, layout="concatenated")

    def forward(self, x: torch.Tensor, rows_per_modality: list[int]) -> torch.Tensor:
        weight, *adapter = _with_adapter(self)
        weights = weight.view(self.num_groups, self.out_features, self.in_features)
        if adapter and self.lora_merged_forward:
            weights, adapter = merge_lora(weights, *adapter, self.lora_scaling), []
        parts = [x] if self.num_groups == 1 else x.split(rows_per_modality)
        outputs = []
        for group, (rows, group_weight) in enumerate(zip(parts, weights, strict=True)):
            out = F.linear(rows, group_weight)
            if adapter:
                lora_A, lora_B = (half[group] for half in adapter)
                out = out + self.lora_scaling * F.linear(F.linear(rows, lora_A), lora_B)
            outputs.append(out)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _swiglu_fwd_kernel(x_ptr, out_ptr, stride_x, stride_out, H, BLOCK_H: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs < H
        row_x = x_ptr + row * stride_x
        gate = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(row_x + H + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        sig = tl.sigmoid(1.702 * gate)
        up = tl.minimum(tl.maximum(up, -7.0), 7.0) + 1.0
        out = gate * sig * up
        tl.store(out_ptr + row * stride_out + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        x_ptr, go_ptr, gx_ptr, stride_x, stride_go, stride_gx, H, BLOCK_H: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs < H
        row_x = x_ptr + row * stride_x
        row_gx = gx_ptr + row * stride_gx
        g_raw = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
        u_raw = tl.load(row_x + H + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + row * stride_go + offs, mask=mask, other=0.0).to(tl.float32)

        g = tl.minimum(g_raw, 7.0)
        sig = tl.sigmoid(1.702 * g)
        gs = g * sig
        u = tl.minimum(tl.maximum(u_raw, -7.0), 7.0) + 1.0

        d_g = go * u * sig * (1.0 + 1.702 * g * (1.0 - sig))
        d_g = tl.where(g_raw <= 7.0, d_g, 0.0)
        d_u = tl.where((u_raw >= -7.0) & (u_raw <= 7.0), go * gs, 0.0)

        tl.store(row_gx + offs, d_g.to(gx_ptr.dtype.element_ty), mask=mask)
        tl.store(row_gx + H + offs, d_u.to(gx_ptr.dtype.element_ty), mask=mask)


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_and_up: torch.Tensor) -> torch.Tensor:
        x = gate_and_up.contiguous()
        H = x.shape[-1] // 2
        x_2d = x.view(-1, 2 * H)
        N = x_2d.shape[0]
        out = torch.empty((*x.shape[:-1], H), device=x.device, dtype=HIDDEN_DTYPE)
        if N > 0:
            BLOCK_H = triton.next_power_of_2(H)
            _swiglu_fwd_kernel[(N,)](
                x_2d, out.view(N, H), x_2d.stride(0), H, H, BLOCK_H=BLOCK_H, num_warps=4 if BLOCK_H <= 2048 else 8
            )
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        go = grad_out.contiguous()
        H = x.shape[-1] // 2
        x_2d = x.view(-1, 2 * H)
        N = x_2d.shape[0]
        gx = torch.empty_like(x)
        if N > 0:
            BLOCK_H = triton.next_power_of_2(H)
            _swiglu_bwd_kernel[(N,)](
                x_2d,
                go.view(N, H),
                gx.view(N, 2 * H),
                x_2d.stride(0),
                H,
                2 * H,
                H,
                BLOCK_H=BLOCK_H,
                num_warps=4 if BLOCK_H <= 2048 else 8,
            )
        return gx


def _swiglu(gate_and_up: torch.Tensor) -> torch.Tensor:
    """SwiGLU of [gate | up] features, clamped at 7, in the hidden dtype."""
    if triton is not None and gate_and_up.is_cuda and gate_and_up.shape[-1] <= 32768:
        return _FusedSwiGLU.apply(gate_and_up)
    gate, up = gate_and_up.to(WIDE_DTYPE).chunk(2, dim=-1)
    gate = gate.clamp(max=7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7.0, 7.0) + 1)).to(HIDDEN_DTYPE)


# ------------------------------------------------- attention --------------------------------------------------


class RotaryEmbedding(nn.Module):
    """cos and sin of every row's position on four axes: text order, time, height and width.

    A row of ``coords`` is (text order, t, h, w, T, H, W, reference T, reference H, reference W). h and w are centred
    on their grid, and each axis is stretched from its grid size to its reference size.
    """

    def __init__(self, num_bands: int):
        super().__init__()
        exponents = torch.arange(num_bands, dtype=torch.float32) / num_bands
        self.register_buffer("bands", 1.0 / 10000.0**exponents, persistent=False)

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        text_order, position, size, reference = coords.to(WIDE_DTYPE).split((1, 3, 3, 3), dim=-1)
        stretch = ((reference - 1) / (size - 1)).where((size != 1) | (reference != 1), 1.0)
        center = (size - 1) / 2 * position.new_tensor([0, 1, 1])
        positions = torch.cat([text_order, (position - center) * stretch], dim=-1)
        angles = (positions[..., None] * self.bands).flatten(1)
        return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate the leading channels of every head; ``x`` is [rows, heads, head dim]."""
    cos, sin = (table[:, None] for table in rope)
    half = cos.shape[-1]
    first, second, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([first * cos - second * sin, second * cos + first * sin, rest], dim=-1).to(HIDDEN_DTYPE)


class Attention(nn.Module):
    """Grouped-query attention over every valid row, with a sink per query head and a sigmoid gate per output head."""

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int, num_modalities: int):
        super().__init__()
        self.head_dim = head_dim
        self.qkv_sizes = [heads * head_dim for heads in (num_heads, num_kv_heads, num_kv_heads)]
        self.pre_norm = ModalityRMSNorm(hidden_size, num_modalities)
        self.linear_g = ModalityLinear(hidden_size, num_heads, num_modalities)
        self.linear_qkv = ModalityLinear(hidden_size, sum(self.qkv_sizes), num_modalities)
        self.linear_proj = ModalityLinear(num_heads * head_dim, hidden_size, num_modalities)
        self.q_norm = ModalityRMSNorm(head_dim, num_modalities)
        self.k_norm = ModalityRMSNorm(head_dim, num_modalities)
        self.sinks = nn.Parameter(torch.empty(num_heads))
        self.attend = None  # attention.set_attention_backend
        self.sequence_parallel_groups = (None, None)  # Ulysses and ring, parallel_plan

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], order: RowOrder, num_valid: int):
        rows_per_modality = order.rows_per_modality
        x = self.pre_norm(x, rows_per_modality).to(HIDDEN_DTYPE)
        gate = torch.sigmoid(self.linear_g(x.to(WIDE_DTYPE), rows_per_modality))
        query, key, value = (
            part.unflatten(-1, (-1, self.head_dim))
            for part in self.linear_qkv(x, rows_per_modality).split(self.qkv_sizes, dim=-1)
        )
        query = _rotate(self.q_norm(query, rows_per_modality)[order.to_sequence], rope)
        key = _rotate(self.k_norm(key, rows_per_modality)[order.to_sequence], rope)
        out = self._attend_valid_rows(query, key, value[order.to_sequence], num_valid)[order.to_modality]
        return self.linear_proj((out.to(WIDE_DTYPE) * gate[..., None]).to(HIDDEN_DTYPE).flatten(1), rows_per_modality)

    def _attend_valid_rows(self, query, key, value, num_valid: int) -> torch.Tensor:
        """Padding, the rows after ``num_valid``, neither attends nor is attended to, and gets zeros."""
        ulysses_group, ring_group = self.sequence_parallel_groups
        sinks = self.sinks
        if ulysses_group is not None:
            sinks = sinks.chunk(dist.get_world_size(ulysses_group))[dist.get_rank(ulysses_group)]

        def attend(query, key, value):
            # A ring member attends its own share of the queries, over all the keys.
            first_query = 0 if ring_group is None else dist.get_rank(ring_group) * query.shape[1]
            num_queries = min(max(num_valid - first_query, 0), query.shape[1])
            out = self.attend(query[:, :num_queries], key[:, :num_valid], value[:, :num_valid], sinks)
            return F.pad(out, (0, 0, 0, 0, 0, query.shape[1] - num_queries))

        return usp_attention(
            *(x[None] for x in (query, key, value)),
            ulysses_group=ulysses_group,
            ring_group=ring_group,
            local_attention_fn=attend,
            ring_algorithm="gather",
        )[0]


# --------------------------------------------------- MLPs -----------------------------------------------------


class DenseMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_modalities: int):
        super().__init__()
        self.pre_norm = ModalityRMSNorm(hidden_size, num_modalities)
        self.gate_up_proj = ModalityLinear(hidden_size, 2 * intermediate_size, num_modalities)
        self.down_proj = ModalityLinear(intermediate_size, hidden_size, num_modalities)

    def forward(self, x: torch.Tensor, rows_per_modality: list[int]) -> torch.Tensor:
        x = self.pre_norm(x, rows_per_modality).to(HIDDEN_DTYPE)
        return self.down_proj(_swiglu(self.gate_up_proj(x, rows_per_modality)), rows_per_modality)


class Router(nn.Module):
    """Picks ``top_k`` of a head's own experts for each row by a sigmoid score; the bias steers the choice alone."""

    def __init__(self, num_heads: int, experts_per_head: int, head_dim: int, top_k: int, route_scale: float):
        super().__init__()
        self.num_heads, self.experts_per_head, self.top_k = num_heads, experts_per_head, top_k
        self.route_scale = route_scale
        self.weight = nn.Parameter(torch.empty(num_heads * experts_per_head, head_dim))
        self.register_buffer("expert_bias", torch.zeros(num_heads * experts_per_head))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Ids over the experts of all heads, and weights, both [rows * heads, top_k], of ``x`` [rows, heads, D]."""
        by_head = (self.num_heads, self.experts_per_head)
        scores = torch.bmm(
            x.to(WIDE_DTYPE).transpose(0, 1), self.weight.unflatten(0, by_head).transpose(1, 2)
        ).sigmoid()
        expert_ids = (scores + self.expert_bias.view(self.num_heads, 1, -1)).topk(self.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(-1, expert_ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        first_expert = torch.arange(self.num_heads, device=x.device) * self.experts_per_head
        expert_ids = expert_ids + first_expert[:, None, None]
        return expert_ids.transpose(0, 1).flatten(0, 1), weights.transpose(0, 1).flatten(0, 1)


def _grouped_linear(rows: torch.Tensor, weights: torch.Tensor, rows_per_expert: torch.Tensor) -> torch.Tensor:
    """Each expert's own rows through its weight of ``weights`` [experts, out, in]; ``rows`` are grouped by expert."""
    return torch._grouped_mm(rows, weights.transpose(1, 2), offs=rows_per_expert.cumsum(0).int())


def _expert_linear(
    linear: GroupedLinear, rows: torch.Tensor, rows_per_expert: torch.Tensor, weight: torch.Tensor, *adapter
) -> torch.Tensor:
    """Each expert's rows through its ``weight`` of ``linear``, and its share of ``linear``'s adapter if it has one."""
    if adapter and linear.lora_merged_forward:
        weight, adapter = merge_lora(weight, *adapter, linear.lora_scaling), ()
    out = _grouped_linear(rows, weight, rows_per_expert)
    if not adapter:
        return out
    lora_A, lora_B = adapter
    low_rank = _grouped_linear(_grouped_linear(rows, lora_A, rows_per_expert), lora_B, rows_per_expert)
    return out + linear.lora_scaling * low_rank


def _swiglu_experts(
    experts: Experts, rows: torch.Tensor, rows_per_expert: torch.Tensor, gate_up: list, down: list
) -> torch.Tensor:
    """``gate_up`` and ``down``: the weights of some experts, each followed by its adapter's halves if it has one."""
    hidden = _swiglu(_expert_linear(experts.W_gate_up, rows, rows_per_expert, *gate_up))
    return _expert_linear(experts.W_down, hidden, rows_per_expert, *down)


class Experts(StackedExperts):
    """The SwiGLU experts of all heads of a layer, head by head."""

    def __init__(self, num_experts: int, head_dim: int, intermediate_size: int):
        super().__init__(num_experts)
        self.W_gate_up = GroupedLinear(num_experts, head_dim, 2 * intermediate_size)
        self.W_down = GroupedLinear(num_experts, intermediate_size, head_dim)

    def forward(self, rows: torch.Tensor, rows_per_expert: torch.Tensor) -> torch.Tensor:
        per_call = [
            [self.held(tensor).chunk(CALLS_PER_LAYER) for tensor in _with_adapter(linear)]
            for linear in (self.W_gate_up, self.W_down)
        ]
        counts_per_call = rows_per_expert.chunk(CALLS_PER_LAYER)
        rows_per_call = torch.stack([counts.sum() for counts in counts_per_call]).tolist()
        outputs = []
        for call, (call_rows, counts) in enumerate(zip(rows.split(rows_per_call), counts_per_call, strict=True)):
            gate_up, down = ([chunks[call] for chunks in tensors] for tensors in per_call)
            # Kept for the backward, the features of a layer's 128 row parts per row take over 100 GiB at real sizes.
            call = (_swiglu_experts, self, call_rows, counts, gate_up, down)
            outputs.append(checkpoint(*call, use_reentrant=False, preserve_rng_state=False))
        return torch.cat(outputs)


class MultiHeadMoE(nn.Module):
    """Splits each row into heads, and runs every head's part through its own routed experts."""

    def __init__(
        self, dim: int, num_heads: int, experts_per_head: int, top_k: int, route_scale: float, intermediate: int
    ):
        super().__init__()
        self.num_heads = num_heads
        self.router = Router(num_heads, experts_per_head, dim // num_heads, top_k, route_scale)
        self.experts = Experts(num_heads * experts_per_head, dim // num_heads, intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        by_head = x.unflatten(-1, (self.num_heads, -1))
        expert_ids, weights = self.router(by_head)
        return run_experts(by_head.flatten(0, 1), expert_ids, weights, self.experts).view_as(x)


class MoEMLP(nn.Module):
    """Routed experts between two projections, plus an expert all rows share and one per modality."""

    def __init__(self, hidden_size: int, moe_dim: int, shared_size: int, modality_size: int, **moe_kwargs):
        super().__init__()
        self.pre_norm = ModalityRMSNorm(hidden_size, NUM_MODALITIES)
        self.split_linear = ModalityLinear(hidden_size, moe_dim)
        self.moe_mlp = MultiHeadMoE(moe_dim, **moe_kwargs)
        self.merge_linear = ModalityLinear(moe_dim, hidden_size)
        self.shared_gate_up_proj = ModalityLinear(hidden_size, 2 * shared_size)
        self.shared_down_proj = ModalityLinear(shared_size, hidden_size)
        self.modality_gate_up_proj = ModalityLinear(hidden_size, 2 * modality_size, NUM_MODALITIES)
        self.modality_down_proj = ModalityLinear(modality_size, hidden_size, NUM_MODALITIES)

    def forward(self, x: torch.Tensor, rows_per_modality: list[int]) -> torch.Tensor:
        x = self.pre_norm(x, rows_per_modality).to(HIDDEN_DTYPE)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x, rows_per_modality)), rows_per_modality)
        shared = self.shared_down_proj(_swiglu(self.shared_gate_up_proj(x, rows_per_modality)), rows_per_modality)
        per_modality = self.modality_down_proj(
            _swiglu(self.modality_gate_up_proj(x, rows_per_modality)), rows_per_modality
        )
        return routed + (shared + per_modality)


# --------------------------------------------------- model ----------------------------------------------------


class HyperConnection(nn.Module):
    """Runs one branch on a mix of the residual streams, and spreads its output back while the streams mix.

    One projection of the normalized streams gives, for every row, the weights of the branch's input, of its output on
    each stream, and of the mix between streams, which Sinkhorn's iterations make doubly stochastic.
    """

    SINKHORN_ITERATIONS = 20
    EPS = 1e-12

    def __init__(self, num_streams: int, hidden_size: int, num_modalities: int):
        super().__init__()
        self.num_streams = num_streams
        num_logits = num_streams * (num_streams + 2)
        self.proj = ModalityLinear(num_streams * hidden_size, num_logits, num_modalities)
        self.bias = nn.Parameter(torch.empty(num_logits))

    def forward(self, streams: torch.Tensor, rows_per_modality: list[int], branch) -> torch.Tensor:
        n = self.num_streams
        logits = self.proj(_rms_normalize(streams.flatten(1)), rows_per_modality) + self.bias
        pre, post, mix = logits.split((n, n, n * n), dim=-1)
        mix = mix.unflatten(-1, (n, n)).softmax(dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERATIONS):
            mix = mix / (mix.sum(dim=-2, keepdim=True) + self.EPS)
            mix = mix / (mix.sum(dim=-1, keepdim=True) + self.EPS)

        def rounded(weights):
            return weights.to(HIDDEN_DTYPE).to(WIDE_DTYPE)

        wide_streams = streams.to(WIDE_DTYPE)
        out = branch(torch.bmm(rounded(pre.sigmoid())[:, None], wide_streams)[:, 0].to(HIDDEN_DTYPE))
        spread = rounded(2 * post.sigmoid())[..., None] * out.to(WIDE_DTYPE)[:, None]
        return (torch.bmm(rounded(mix), wide_streams) + spread).to(HIDDEN_DTYPE)


class TransformerLayer(nn.Module):
    def __init__(self, num_streams: int, hidden_size: int, num_modalities: int, attention: Attention, mlp: nn.Module):
        super().__init__()
        self.attention = attention
        self.mlp = mlp
        self.mhc_attn = HyperConnection(num_streams, hidden_size, num_modalities)
        self.mhc_mlp = HyperConnection(num_streams, hidden_size, num_modalities)

    def forward(self, streams: torch.Tensor, rope, order: RowOrder, num_valid: int) -> torch.Tensor:
        rows_per_modality = order.rows_per_modality
        streams = self.mhc_attn(streams, rows_per_modality, lambda x: self.attention(x, rope, order, num_valid))
        return self.mhc_mlp(streams, rows_per_modality, lambda x: self.mlp(x, rows_per_modality))


class PreAdapter(nn.Module):
    """Embeds each row by its modality, wide enough for all residual streams."""

    def __init__(self, width: int, video_channels: int, audio_channels: int, text_channels: int):
        super().__init__()
        self.width = width
        self.video_embedder = nn.Linear(video_channels, width)
        self.audio_embedder = nn.Linear(audio_channels, width)
        self.text_embedder = nn.Linear(text_channels, width)

    def forward(self, latents, text, text_index, modality) -> torch.Tensor:
        embedded = torch.zeros(latents.shape[0], self.width, dtype=HIDDEN_DTYPE, device=latents.device)
        # Every embedder runs, also on no rows: its weight needs a gradient on every rank.
        for tag, embedder in ((VIDEO, self.video_embedder), (AUDIO, self.audio_embedder), (TEXT, self.text_embedder)):
            rows = (modality == tag).nonzero().flatten()
            features = text[text_index[rows]] if tag == TEXT else latents[rows, : embedder.in_features]
            embedded[rows] = embedder(features.to(WIDE_DTYPE)).to(HIDDEN_DTYPE)
        return embedded


class PostAdapter(nn.Module):
    """The velocity of every video and audio row, zero-padded to the wider of the two; zeros for the other rows."""

    def __init__(self, width: int, video_channels: int, audio_channels: int):
        super().__init__()
        self.out_channels = max(video_channels, audio_channels)
        self.final_linear_video = nn.Linear(width, video_channels, bias=False)
        self.final_linear_audio = nn.Linear(width, audio_channels, bias=False)

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        velocity = torch.zeros(x.shape[0], self.out_channels, dtype=WIDE_DTYPE, device=x.device)
        for tag, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == tag).nonzero().flatten()
            velocity[rows, : linear.out_features] = linear(_rms_normalize(x[rows]))
        return velocity


class Magi2Transformer(nn.Module):
    """The defaults are the released model's sizes."""

    def __init__(
        self,
        num_layers: int = 40,
        hidden_size: int = 6144,
        num_heads: int = 64,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        num_streams: int = 4,
        intermediate_size: int = 16384,
        modality_layers: tuple[int, ...] = (0, 1, 38, 39),
        moe_layers: tuple[int, ...] = tuple(range(2, 38)),
        moe_dim: int = 8192,
        num_moe_heads: int = 16,
        experts_per_head: int = 256,
        top_k: int = 8,
        route_scale: float = 5.16,
        expert_intermediate_size: int = 2048,
        shared_expert_intermediate_size: int = 2048,
        modality_expert_intermediate_size: int = 2048,
        video_channels: int = 48,
        audio_channels: int = 64,
        text_channels: int = 5120,
    ):
        super().__init__()
        self.num_streams = num_streams
        self.num_kv_heads = num_kv_heads
        self.gradient_checkpointing = False
        width = num_streams * hidden_size
        self.rope = RotaryEmbedding(hidden_size // num_heads // 8)
        self.pre_adapter = PreAdapter(width, video_channels, audio_channels, text_channels)
        layers = []
        for index in range(num_layers):
            num_modalities = NUM_MODALITIES if index in modality_layers else 1
            attention = Attention(hidden_size, num_heads, num_kv_heads, head_dim, num_modalities)
            if index in moe_layers:
                mlp = MoEMLP(
                    hidden_size,
                    moe_dim,
                    shared_expert_intermediate_size,
                    modality_expert_intermediate_size,
                    num_heads=num_moe_heads,
                    experts_per_head=experts_per_head,
                    top_k=top_k,
                    route_scale=route_scale,
                    intermediate=expert_intermediate_size,
                )
            else:
                mlp = DenseMLP(hidden_size, intermediate_size, num_modalities)
            layers.append(TransformerLayer(num_streams, hidden_size, num_modalities, attention, mlp))
        self.block = nn.ModuleDict({"layers": nn.ModuleList(layers)})  # as the checkpoint names them
        self.post_adapter = PostAdapter(width, video_channels, audio_channels)

    def forward(
        self,
        latents: torch.Tensor,
        text: torch.Tensor,
        text_index: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        num_valid: int,
    ) -> torch.Tensor:
        """The velocity of one packed sequence.

        Args:
            latents: [rows, max(video, audio) channels], the latent of every video and audio row, zero elsewhere.
            text: [text rows, text_channels], the text encoder's features.
            text_index: [rows], each text row's index into ``text``; not read for other rows.
            coords: [rows, 10], see ``RotaryEmbedding``.
            modality: [rows], ``VIDEO``, ``AUDIO`` or ``TEXT``; padding counts as text.
            time_features: [rows, C], written over the first C embedding channels.
            num_valid: rows of the whole sequence before its padding.

        Returns:
            [rows, max(video, audio) channels] in float32; zero for text rows.

        Under sequence parallelism the arguments and the result are whole, and ``parallel_plan`` splits and gathers the
        rows; ``text`` stays whole.
        """
        rope = self.rope(coords)
        hidden = self.pre_adapter(latents, text, text_index, modality)
        hidden[:, : time_features.shape[-1]] = time_features.to(HIDDEN_DTYPE)
        order = RowOrder.of(modality)
        streams = hidden[order.to_modality].unflatten(-1, (self.num_streams, -1))
        for layer in self.block.layers:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                streams = checkpoint(layer, streams, rope, order, num_valid, use_reentrant=False)
            else:
                streams = layer(streams, rope, order, num_valid)
        return self.post_adapter(streams.flatten(1)[order.to_sequence], modality)
