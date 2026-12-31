"""Multiply each BF16 head by a scalar in FP32. Keep the per-head dot product in PyTorch reduction order."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _scale_heads(X, W, DY, Y, DW, BWD: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0) * N + tl.arange(0, N)
    j = row[:, None] * 128 + tl.arange(0, 128)[None, :]
    w = tl.load(W + row)
    x = tl.load(X + j).to(tl.float32)
    if BWD:
        g = tl.load(DY + j).to(tl.float32)
        tl.store(Y + j, g * w[:, None])
        left, right = tl.split(tl.reshape(libdevice.mul_rn(x, g), (N, 32, 2, 2)))
        a, c = tl.split(left)
        b, d = tl.split(right)
        dw = tl.sum(((a + b) + c) + d, axis=1)
        tl.store(DW + row, dw)
    else:
        tl.store(Y + j, x * w[:, None])


class ScaleHeads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        w = w.contiguous()
        x = x.contiguous()
        ctx.save_for_backward(x, w)
        if (
            x.shape[-1] != 128
            or x.shape[:-1] != w.shape
            or w.numel() % 8
            or x.dtype != torch.bfloat16
            or w.dtype != torch.float32
            or not x.is_cuda
            or x.numel() >= 2**31
        ):
            raise ValueError("Expected 128-wide BF16 heads with one FP32 weight per head")
        y = torch.empty_like(x)
        _scale_heads[(w.numel() // 8,)](x, w, None, y, None, False, 8, num_warps=8, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        dx, dw = torch.empty_like(x), torch.empty_like(w)
        _scale_heads[(w.numel() // 8,)](x, w, g.contiguous(), dx, dw, True, 8, num_warps=8, enable_fp_fusion=False)
        return dx, dw


def attend_with_sinks(query, key, value, sinks):
    from miles.backends.fsdp_utils.models.sink_attention import _flash_attention

    out, lse = _flash_attention("_flash_4", query, key, value)
    kept = torch.sigmoid(lse.transpose(1, 2).float() - sinks)
    return ScaleHeads.apply(out, kept)
