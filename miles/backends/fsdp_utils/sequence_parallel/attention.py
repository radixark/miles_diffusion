"""Differentiable USP (Ulysses x Ring) attention operators, owned by the trainer.

Layout convention matches sglang-diffusion's USP (heads sharded across the ulysses
group inside attention, sequence sharded outside), so training numerics stay
aligned with rollout; the collectives only move data. Local attention is torch
SDPA by default and may be injected by the model adapter; ring attention uses
torch's ring templates with an aten fused op selected per RING_KERNELS.

A sequence the group size does not divide is sharded unevenly (the first shards hold
one more row). The collectives exchange equal buffers, so a shorter shard is padded for
the exchange and the padding rows are dropped before anything attends to them.
"""

import torch
import torch.distributed as dist


class _GatherSequence(torch.autograd.Function):
    """All-gather local shards along dim; backward sums then returns each rank's slice.

    The backward all-reduces the incoming gradient over the sp group first:
    downstream partial grads then carry an sp factor, so FSDP's
    1/(dp*sp) mean over a dp x sp shard mesh restores (1/dp) * sum_dp exactly.
    """

    @staticmethod
    def forward(ctx, x, group, sp_rank, sp_size, dim):
        ctx.group = group
        ctx.sp_rank = sp_rank
        ctx.dim = dim
        ctx.local_size = x.shape[dim]
        parts = [torch.empty_like(x) for _ in range(sp_size)]
        dist.all_gather(parts, x.contiguous(), group=group)
        return torch.cat(parts, dim=dim)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad, group=ctx.group)
        start = ctx.sp_rank * ctx.local_size
        return grad.narrow(ctx.dim, start, ctx.local_size), None, None, None, None


def shard_sequence(x, sp_rank, sp_size, dim=1):
    # the first `remainder` shards hold one more row
    quotient, remainder = divmod(x.shape[dim], sp_size)
    start = sp_rank * quotient + min(sp_rank, remainder)
    return x.narrow(dim, start, quotient + (sp_rank < remainder))


def _gather_member_lengths(x, group, dim):
    """Every group member's length along ``dim``, in group-rank order."""
    local = torch.tensor([x.shape[dim]], dtype=torch.int64, device=x.device)
    lengths = torch.empty(dist.get_world_size(group), dtype=torch.int64, device=x.device)
    dist.all_gather_into_tensor(lengths, local, group=group)
    return lengths.tolist()


def _pad_to_length(x, length, dim):
    """Zero rows appended along ``dim`` up to ``length``."""
    if x.shape[dim] == length:
        return x
    shape = list(x.shape)
    shape[dim] = length - x.shape[dim]
    return torch.cat([x, x.new_zeros(shape)], dim=dim)


def _locate_real_rows(lengths, device):
    """Where the members' real rows sit in the concatenation of their buffers, each padded to the longest."""
    longest = max(lengths)
    return torch.cat([member * longest + torch.arange(length, device=device) for member, length in enumerate(lengths)])


def gather_sequence(x, group, sp_rank, sp_size, dim=1):
    lengths = _gather_member_lengths(x, group, dim)
    gathered = _GatherSequence.apply(_pad_to_length(x, max(lengths), dim), group, sp_rank, sp_size, dim)
    if len(set(lengths)) == 1:
        return gathered
    return gathered.index_select(dim, _locate_real_rows(lengths, x.device))


class _AllToAllSingle(torch.autograd.Function):
    """Even-split all-to-all; an involution, so the adjoint is the same collective."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        out = torch.empty_like(x)
        dist.all_to_all_single(out, x, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        out = torch.empty_like(grad)
        dist.all_to_all_single(out, grad.contiguous(), group=ctx.group)
        return out, None


def _all_to_all_4d(x, group):
    shape = x.shape
    return _AllToAllSingle.apply(x.flatten(), group).reshape(shape)


def ulysses_input_all_to_all(x, group):
    """[b, s_local, h, d] -> [b, s_local * world, h / world, d]: shard heads, gather sequence."""
    world_size = dist.get_world_size(group)
    if world_size <= 1:
        return x
    b, s_local, h_global, d = x.shape
    if h_global % world_size:
        raise ValueError(f"num_heads({h_global}) is not divisible by ulysses world size({world_size})")
    h_local = h_global // world_size

    x = x.reshape(b, s_local, world_size, h_local, d).permute(2, 1, 0, 3, 4).contiguous()
    # Pack by destination so the receive buffer is sequence-major; return a view.
    x = _AllToAllSingle.apply(x.flatten(), group)
    x = x.reshape(world_size * s_local, b, h_local, d)
    return x.permute(1, 0, 2, 3)


def ulysses_output_all_to_all(x, group):
    """[b, s_global, h_local, d] -> [b, s_global / world, h_local * world, d]: inverse of input."""
    world_size = dist.get_world_size(group)
    if world_size <= 1:
        return x
    b, s_global, h_local, d = x.shape
    if s_global % world_size:
        raise ValueError(f"sequence({s_global}) is not divisible by ulysses world size({world_size})")
    s_local, h_global = s_global // world_size, h_local * world_size

    x = x.permute(1, 0, 2, 3).contiguous()  # [s_global, b, h_local, d]
    x = _all_to_all_4d(x, group)
    x = x.reshape(world_size, s_local, b, h_local, d)
    return x.permute(2, 1, 0, 3, 4).contiguous().reshape(b, s_local, h_global, d)


# --ring-algorithm: how a ring stage's members attend over each other's keys and values, one choice for the run.
RING_ALGORITHMS = ("rotate", "gather")
# --fsdp-attention-backend values a rotating ring stage honors: aten ops returning LSE with a real backward.
RING_KERNELS = {None: "flash", "_native_flash": "flash", "_native_cudnn": "cudnn"}


class _RingAttention(torch.autograd.Function):
    """Ring attention via torch's ring templates (fwd + reverse-ring bwd), aten fused ops.

    q/k/v: [B, H, S, D].
    """

    @staticmethod
    def forward(ctx, query, key, value, group, scale, kernel):
        # torch's private ring templates, at their torch >= 2.11 home (2.9: experimental._attention).
        from torch.distributed.tensor.experimental._context_parallel._attention import (
            _cp_options,
            _templated_ring_attention,
        )

        _cp_options.enable_load_balance = False
        if kernel == "cudnn":
            op = torch.ops.aten._scaled_dot_product_cudnn_attention
            # cudnn computes LSE only on request; ring merging always needs it
            op_kwargs = {"attn_bias": None, "compute_log_sumexp": True}
        else:
            op = torch.ops.aten._scaled_dot_product_flash_attention
            op_kwargs = {}
        out, lse, cum_q, cum_k, max_q, max_k, philox_seed, philox_offset, _dbg = _templated_ring_attention(
            group,
            2,
            op,
            query=query,
            key=key,
            value=value,
            is_causal=False,
            dropout_p=0.0,
            scale=scale,
            **op_kwargs,
        )
        out = out.to(query.dtype)
        ctx.save_for_backward(query, key, value, out, lse, cum_q, cum_k, philox_seed, philox_offset)
        ctx.group, ctx.scale, ctx.max_q, ctx.max_k = group, scale, max_q, max_k
        ctx.kernel = kernel
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from torch.distributed.tensor.experimental._context_parallel._attention import (
            _templated_ring_attention_backward,
        )

        if ctx.kernel == "cudnn":
            op = torch.ops.aten._scaled_dot_product_cudnn_attention_backward.default
            op_kwargs = {"attn_bias": None}
        else:
            op = torch.ops.aten._scaled_dot_product_flash_attention_backward.default
            op_kwargs = {}
        query, key, value, out, lse, cum_q, cum_k, philox_seed, philox_offset = ctx.saved_tensors
        grad_q, grad_k, grad_v, *_ = _templated_ring_attention_backward(
            ctx.group,
            2,
            op,
            grad_out=grad_out.contiguous(),
            grad_out_name="grad_out",
            query=query,
            key=key,
            value=value,
            out=out,
            logsumexp=lse,
            is_causal=False,
            cum_seq_q=cum_q,
            cum_seq_k=cum_k,
            max_q=ctx.max_q,
            max_k=ctx.max_k,
            dropout_p=0.0,
            philox_seed=philox_seed,
            philox_offset=philox_offset,
            scale=ctx.scale,
            **op_kwargs,
        )
        return grad_q, grad_k, grad_v, None, None, None


def _sdpa(query, key, value):
    """Plain SDPA on [B, S, H, D] tensors; the queries may be fewer rows than the keys."""
    scale = query.shape[-1] ** -0.5
    out = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), dropout_p=0.0, is_causal=False, scale=scale
    )
    return out.transpose(1, 2).contiguous()


def _gathered_key_value_attention(query, key, value, ring_group, lengths, local_attention_fn):
    """Each member attends its own queries over every member's keys and values, gathered whole.

    The exact attention with no log-sum-exp merge, for any shard lengths. A member holds every member's keys and
    values while it attends.
    """
    ring_rank = dist.get_group_rank(ring_group, dist.get_rank())
    real_rows = _locate_real_rows(lengths, query.device)
    key, value = (
        _GatherSequence.apply(_pad_to_length(x, max(lengths), 1), ring_group, ring_rank, len(lengths), 1).index_select(
            1, real_rows
        )
        for x in (key, value)
    )
    return (local_attention_fn or _sdpa)(query, key, value)


def usp_attention(
    query,
    key,
    value,
    ulysses_group=None,
    ring_group=None,
    local_attention_fn=None,
    ring_backend=None,
    ring_algorithm="rotate",
):
    """USP self-attention on [B, S_local, H, D] tensors; returns the same layout.

    Ulysses all-to-all temporarily gathers the sequence (sharding heads), the ring
    stage covers the remaining split with the run's ``ring_algorithm``. Without a
    ring stage, and in one that gathers keys and values, the attention is one call
    to ``local_attention_fn``, the model's configured attention backend; the
    fallback is plain SDPA. A rotating ring stage needs members of equal length and
    uses the kernel ``ring_backend`` picks per ``RING_KERNELS``, so a caller with a
    ring group passes both.
    """
    if ulysses_group is not None:
        local_length = query.shape[1]
        ulysses_lengths = _gather_member_lengths(query, ulysses_group, 1)
        uneven = len(set(ulysses_lengths)) > 1
        real_rows = _locate_real_rows(ulysses_lengths, query.device)
        query, key, value = (
            ulysses_input_all_to_all(_pad_to_length(x, max(ulysses_lengths), 1), ulysses_group)
            for x in (query, key, value)
        )
        if uneven:
            query, key, value = (x.index_select(1, real_rows) for x in (query, key, value))

    ring_lengths = None if ring_group is None else _gather_member_lengths(query, ring_group, 1)
    if ring_group is not None and ring_algorithm == "gather":
        out = _gathered_key_value_attention(query, key, value, ring_group, ring_lengths, local_attention_fn)
    elif ring_group is not None:
        if len(set(ring_lengths)) > 1:
            raise ValueError(
                f"a rotating ring stage needs members of equal length, got {ring_lengths}; "
                "--ring-algorithm gather attends any lengths"
            )
        if ring_backend not in RING_KERNELS:
            raise ValueError(f"ring attention has no kernel for attention backend {ring_backend!r}")
        scale = query.shape[-1] ** -0.5
        q = query.transpose(1, 2)  # [B, H, S, D]
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        out = _RingAttention.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), ring_group, scale, RING_KERNELS[ring_backend]
        )
        out = out.transpose(1, 2).contiguous()  # [B, S, H, D]
    elif local_attention_fn is not None:
        out = local_attention_fn(query, key, value)
    else:
        out = _sdpa(query, key, value)

    if ulysses_group is not None:
        if uneven:
            # Back to the padded layout the exchange carries: each member's rows first, its padding after.
            padded = out.new_zeros(out.shape[0], len(ulysses_lengths) * max(ulysses_lengths), *out.shape[2:])
            out = padded.index_copy(1, real_rows, out)
        out = ulysses_output_all_to_all(out, ulysses_group).narrow(1, 0, local_length)
    return out
