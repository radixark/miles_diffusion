"""MAGI-2 Base attention LoRA on EP8. Frozen experts only need the gradient of their input.

The layer checkpoint keeps one BF16 result per expert row. Replaying the layer rebuilds the input
and routing, but reuses the result of the grouped GEMMs. Backward needs gate/up again, so recompute
just that projection, with the FP32 activation derivative fused into one pass over the BF16 rows.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _activation(
    X,
    Y,
    DY,
    DX,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
    LUT=None,
    PAIRED: tl.constexpr = False,
):
    # One tile of one expert row. Both halves are contiguous on the last axis.
    start = tl.program_id(0).to(tl.int64) * BLOCK
    i = start + tl.arange(0, BLOCK)
    j = i + (start // DIM) * DIM
    if PAIRED:
        # The fused forward stores adjacent (gate, up) pairs. Split in registers, then
        # write the gradient as two contiguous halves for the original projection weight.
        pair = tl.load(X + 2 * start + tl.arange(0, BLOCK * 2))
        bits, upper = tl.split(tl.reshape(pair, (BLOCK, 2)))
    else:
        bits = tl.load(X + j)
        upper = tl.load(X + j + DIM)
    raw = bits.to(tl.float32)
    up = upper.to(tl.float32)
    gate = tl.minimum(raw, 7.0)
    value = tl.maximum(-7.0, tl.minimum(up, 7.0)) + 1.0
    if LUT is None:
        sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-1.702 * gate))
    else:
        sigmoid = tl.load(LUT + bits.to(tl.uint16, bitcast=True).to(tl.int32))
    hidden = gate * sigmoid
    if BACKWARD:
        dy = tl.load(DY + i).to(tl.float32)
        dh = dy * value
        ds = dh * gate
        # Round both paths separately, as in eager sigmoid_backward and the gradient sum.
        dg = libdevice.add_rn(libdevice.mul_rn(dh, sigmoid), libdevice.mul_rn(1.702, ds * (1.0 - sigmoid) * sigmoid))
        tl.store(DX + j, tl.where(raw <= 7.0, dg, 0.0))
        tl.store(DX + j + DIM, tl.where((up >= -7.0) & (up <= 7.0), dy * hidden, 0.0))
    else:
        tl.store(Y + i, hidden * value)


@dataclass
class _LayerCache:
    # MAGI-2 has exactly one routed expert block per MoE layer.
    output: torch.Tensor | None = None
    retained: dict[torch.nn.Module, torch.Tensor | tuple[torch.Tensor, ...]] = field(default_factory=dict)


_cache: ContextVar[_LayerCache | None] = ContextVar("magi2_expert_result", default=None)


@contextmanager
def _use_cache(cache):
    token = _cache.set(cache)
    try:
        yield
    finally:
        _cache.reset(token)


def checkpoint_contexts():
    """Scope the shared result to this layer's forward and its matching checkpoint replay."""
    cache = _LayerCache()
    return _use_cache(cache), _use_cache(cache)


def retain_once(module, fn, *args):
    """Save this subgraph normally instead of replaying it in the layer checkpoint.

    Each such module runs once per layer. Its first autograd graph owns the saved tensors for backward.
    Only the detached output is needed to reconstruct downstream operations in the checkpoint replay.
    Detaching packed tensors avoids a reference cycle with their own autograd nodes.
    """
    state = _cache.get()
    if state is None:
        return fn(*args)
    if module in state.retained:
        return state.retained[module]
    with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda tensor: tensor):
        result = fn(*args)

    def detached(tensor):
        return tensor.detach().requires_grad_(tensor.requires_grad)

    state.retained[module] = tuple(detached(t) for t in result) if isinstance(result, tuple) else detached(result)
    return result


def frozen_experts(rows, gate_up, down, counts, *, routing=None, retain_gate_up=False, quack=False):
    source, by_choice = (None, None) if routing is None else routing
    n = len(rows) if source is None else len(source)
    if source is not None and (n != 8 * len(rows) or len(by_choice) != n):
        raise ValueError("Compact EP8 needs eight assignments per input")
    if torch.is_grad_enabled() and _cache.get() is None and routing is None:
        raise RuntimeError("Frozen experts require a checkpointed MAGI-2 layer")
    if (
        rows.dtype != torch.bfloat16
        or not rows.is_cuda
        or rows.shape[1] != 512
        or gate_up.shape[1:] != (4096, 512)
        or down.shape[1:] != (512, 2048)
        or len(counts) >= 1024
        or not 0 < n < 2**20
    ):
        raise ValueError(
            "Frozen expert cache requires MAGI-2 Base BF16 on CUDA, <1024 local experts and 1..1048575 routed rows per rank"
        )
    offsets = counts.cumsum(0).int()
    quack = quack and source is not None
    if quack:
        offsets = torch.nn.functional.pad(offsets, (1, 0))
    return _ExpertsInputGrad.apply(
        rows, gate_up, down, offsets, source, by_choice, retain_gate_up and source is not None, quack
    )


def _project(rows, weight, offsets, quack):
    if quack:
        from .quack_experts import project

        return project(rows, weight, offsets)
    return torch._grouped_mm(rows, weight, offs=offsets)


def _gather(x, source, quack):
    if quack:
        from .quack_experts import gather

        return gather(x, source)
    return x.index_select(0, source)


class _ExpertsInputGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_up, down, offsets, source, by_choice, retain_gate_up, quack):
        ctx.quack = quack
        if gate_up.requires_grad or down.requires_grad:
            raise ValueError("Frozen expert cache cannot train expert weights")
        if not retain_gate_up:
            # Keep only one copy of each input head when recomputing the projection.
            ctx.save_for_backward(x, gate_up, down, offsets, source, by_choice, None)
        if source is not None:
            x = _gather(x, source, quack)
        result = _cache.get()
        if retain_gate_up and result is not None:
            raise ValueError("Retained gate/up requires a layer without checkpoint replay")
        if result is not None and result.output is not None:
            return result.output.view_as(x)
        if quack:
            from .quack_experts import activated

            h, z = activated(x, gate_up, offsets, retain=retain_gate_up)
        else:
            z = _project(x, gate_up.mT, offsets, quack)
            h = x.new_empty((x.size(0), 2048))
            _activation[(len(h),)](
                z, h, None, None, 2048, 2048, False, num_warps=2, enable_fp_fusion=False, enable_reflect_ftz=False
            )
        if retain_gate_up:
            ctx.save_for_backward(None, gate_up, down, offsets, None, by_choice, z)
        y = torch._grouped_mm(h, down.mT, offs=offsets[1:] if quack else offsets)
        if result is not None:
            result.output = y.detach()
        return y

    @staticmethod
    def backward(ctx, dy):
        x, gate_up, down, offsets, source, by_choice, z = ctx.saved_tensors
        paired = ctx.quack and z is not None
        if z is None:
            if source is not None:
                x = _gather(x, source, ctx.quack)
            z = _project(x, gate_up.mT, offsets, ctx.quack)
        dh = _project(dy.contiguous(), down, offsets, ctx.quack)
        lut = None
        if ctx.quack:
            from .quack_experts import gate_table

            lut = gate_table(z, False)
        dz = torch.empty_like(z)
        block = 512 if paired else 1024
        _activation[(dh.numel() // block,)](
            z,
            None,
            dh,
            dz,
            2048,
            block,
            True,
            lut,
            paired,
            num_warps=2,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
        dx = _project(dz, gate_up, offsets, ctx.quack)
        if by_choice is not None:
            from .head_parallel import reduce_choices

            dx = reduce_choices(dx, by_choice)
        return dx, None, None, None, None, None, None, None


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if (
            not x.is_contiguous()
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.shape[1] not in (4096, 32768)
            or x.numel() >= 2**31
        ):
            raise ValueError("Expected contiguous MAGI-2 Base BF16 gate/up projection")
        d = x.size(1) // 2
        ctx.save_for_backward(x)
        y = x.new_empty(x.size(0), d)
        _activation[(y.numel() // 1024,)](
            x, y, None, None, d, 1024, False, enable_fp_fusion=False, enable_reflect_ftz=False
        )
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        d = x.size(1) // 2
        _activation[(dy.numel() // 1024,)](
            x, None, dy.contiguous(), dx, d, 1024, True, enable_fp_fusion=False, enable_reflect_ftz=False
        )
        return dx
