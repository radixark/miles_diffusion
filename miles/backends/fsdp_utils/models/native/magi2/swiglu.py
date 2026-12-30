"""MAGI-2's SwiGLU, clamped at 7, in one Triton kernel each way.

    [gate | up] bf16 --> gate * sigmoid(1.702 * gate) * (up + 1), gate <= 7, -7 <= up <= 7, in float32 --> bf16

Eager PyTorch keeps several float32 copies of the features for the backward, each twice the size of the bf16 input;
this keeps the bf16 input alone and recomputes the rest. Both kernels take the eager code's float32 steps in its order,
with its exp and its IEEE division and without fused multiply-adds, so they give its values bit for bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_BLOCK = 1024


@triton.jit
def _sigmoid_of_scaled(gate):
    # torch.sigmoid: 1 / (1 + exp(-x)), of 1.702 * gate
    return libdevice.div_rn(1.0, 1.0 + libdevice.exp(-(1.702 * gate)))


@triton.jit
def _forward_kernel(x_ptr, out_ptr, half, BLOCK: tl.constexpr):
    # int64: rows * features passes 2**31 at a layer's expert rows
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < half
    gate_in = tl.load(x_ptr + row * 2 * half + cols, mask=mask).to(tl.float32)
    up_in = tl.load(x_ptr + row * 2 * half + half + cols, mask=mask).to(tl.float32)
    gate = tl.minimum(gate_in, 7.0)
    out = gate * _sigmoid_of_scaled(gate) * (tl.minimum(tl.maximum(up_in, -7.0), 7.0) + 1.0)
    tl.store(out_ptr + row * half + cols, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _backward_kernel(x_ptr, grad_out_ptr, grad_x_ptr, half, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < half
    gate_in = tl.load(x_ptr + row * 2 * half + cols, mask=mask).to(tl.float32)
    up_in = tl.load(x_ptr + row * 2 * half + half + cols, mask=mask).to(tl.float32)
    grad_out = tl.load(grad_out_ptr + row * half + cols, mask=mask).to(tl.float32)
    gate = tl.minimum(gate_in, 7.0)
    sig = _sigmoid_of_scaled(gate)
    gated = gate * sig
    shifted_up = tl.minimum(tl.maximum(up_in, -7.0), 7.0) + 1.0
    # autograd's steps: the product, then sigmoid's backward (grad * (1 - y) * y), then the scalar
    grad_gated = grad_out * shifted_up
    grad_up = grad_out * gated
    grad_sig = grad_gated * gate
    grad_gate = grad_gated * sig + grad_sig * (1.0 - sig) * sig * 1.702
    grad_gate = tl.where(gate_in <= 7.0, grad_gate, 0.0)
    grad_up = tl.where((up_in >= -7.0) & (up_in <= 7.0), grad_up, 0.0)
    tl.store(grad_x_ptr + row * 2 * half + cols, grad_gate.to(tl.bfloat16), mask=mask)
    tl.store(grad_x_ptr + row * 2 * half + half + cols, grad_up.to(tl.bfloat16), mask=mask)


def _grid(rows: int, half: int) -> tuple[int, int]:
    return rows, triton.cdiv(half, _BLOCK)


class _SwiGLU7(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_and_up: torch.Tensor) -> torch.Tensor:
        x = gate_and_up.contiguous()
        half = x.shape[-1] // 2
        out = x.new_empty(*x.shape[:-1], half)
        rows = x.numel() // x.shape[-1]
        if rows:
            _forward_kernel[_grid(rows, half)](x, out, half, BLOCK=_BLOCK, enable_fp_fusion=False)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        half = x.shape[-1] // 2
        grad_x = torch.empty_like(x)
        rows = x.numel() // x.shape[-1]
        if rows:
            _backward_kernel[_grid(rows, half)](
                x, grad_out.contiguous(), grad_x, half, BLOCK=_BLOCK, enable_fp_fusion=False
            )
        return grad_x


def swiglu7(gate_and_up: torch.Tensor) -> torch.Tensor:
    """SwiGLU of bf16 [gate | up] features on the GPU, clamped at 7, in bf16."""
    return _SwiGLU7.apply(gate_and_up)
