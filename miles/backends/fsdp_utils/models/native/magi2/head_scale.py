"""Multiply each BF16 head by a scalar in FP32. Keep the per-head dot product in PyTorch reduction order."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _scale_heads(X, W, DY, Y, DW, BWD: tl.constexpr, N: tl.constexpr, ORDER=None):
    row = tl.program_id(0) * N + tl.arange(0, N)
    j = row[:, None] * 128 + tl.arange(0, 128)[None, :]
    if ORDER is None:
        src = j
    else:
        # Each program covers the eight heads received from one rank.
        dest = tl.program_id(0)
        seq = tl.load(ORDER + dest // 8).to(tl.int32)
        first = (dest % 8 * (tl.num_programs(0) // 8) + seq) * 8
        src = (first + tl.arange(0, 8)[:, None]) * 128 + tl.arange(0, 128)[None, :]
    w = tl.load(W + row)
    x = tl.load(X + src).to(tl.float32)
    if BWD:
        g = tl.load(DY + j).to(tl.float32)
        tl.store(Y + src, g * w[:, None])
        left, right = tl.split(tl.reshape(libdevice.mul_rn(x, g), (N, 32, 2, 2)))
        a, c = tl.split(left)
        b, d = tl.split(right)
        dw = tl.sum(((a + b) + c) + d, axis=1)
        tl.store(DW + row, dw)
    else:
        tl.store(Y + j, x * w[:, None])


class ScaleHeads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, order=None):
        w = w.contiguous()
        x = x.contiguous()
        ctx.save_for_backward(x, w, order)
        if (
            x.shape[-1] != 128
            or (order is None and x.shape[:-1] != w.shape)
            or (order is not None and (x.shape != (8, len(order), 8, 128) or w.shape != (len(order), 64)))
            or w.numel() % 8
            or x.dtype != torch.bfloat16
            or w.dtype != torch.float32
            or not x.is_cuda
            or x.numel() >= 2**31
        ):
            raise ValueError("Expected 128-wide BF16 heads with one FP32 weight per head")
        y = x.new_empty(*w.shape, 128)
        _scale_heads[(w.numel() // 8,)](x, w, None, y, None, False, 8, order, num_warps=8, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, g):
        x, w, order = ctx.saved_tensors
        dx, dw = torch.empty_like(x), torch.empty_like(w)
        _scale_heads[(w.numel() // 8,)](
            x, w, g.contiguous(), dx, dw, True, 8, order, num_warps=8, enable_fp_fusion=False
        )
        return (dx, dw) if order is None else (dx, dw, None)


def attend_with_sinks(query, key, value, sinks):
    from miles.backends.fsdp_utils.models.sink_attention import _flash_attention

    out, lse = _flash_attention("_flash_4", query, key, value)
    kept = torch.sigmoid(lse.transpose(1, 2).float() - sinks)
    return ScaleHeads.apply(out, kept)
