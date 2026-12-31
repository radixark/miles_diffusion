"""Combine the four MAGI-2 residual streams without materializing each full-size addend."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _combine_streams(x, post, mix, branch, result, D: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    index = row * 4 * D + col
    if not BACKWARD:
        out = tl.load(branch + row * D + col).to(tl.float32)
    for h in tl.static_range(4):
        residual = tl.full([BLOCK], 0.0, tl.float32)
        for k in tl.static_range(4):
            weight = k * 4 + h if BACKWARD else h * 4 + k
            coeff = tl.load(mix + row * 16 + weight)
            stream = tl.load(x + index + k * D)
            residual = libdevice.add_rn(residual, libdevice.mul_rn(coeff, stream))
        if not BACKWARD:
            residual += tl.load(post + row * 4 + h) * out
        tl.store(result + index + h * D, residual)


class CombineStreams(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, post, mix, branch, source):
        if (
            streams.dtype != torch.float32
            or streams.shape[1:] != (4, 6144)
            or not all(t.is_contiguous() for t in (streams, post, mix, branch))
            or not 0 < len(streams) <= 65535
            or branch.dtype != torch.bfloat16
            or post.shape != (len(streams), 4)
            or mix.shape != (len(streams), 4, 4)
            or branch.shape != (len(streams), 6144)
            or post.dtype != torch.float32
            or mix.dtype != torch.float32
        ):
            raise ValueError("Expected contiguous MAGI-2 Base streams and a BF16 branch")
        # Both residual paths differentiate the same FP32 cast. Keep its BF16 source
        # for backward, so the 40 layers do not retain another set of wide streams.
        ctx.save_for_backward(source, post, mix, branch)
        result = torch.empty_like(streams, dtype=torch.bfloat16)
        _combine_streams[(len(streams), 6144 // 512)](
            streams, post, mix, branch, result, 6144, 512, False, enable_fp_fusion=False
        )
        return result

    @staticmethod
    def backward(ctx, grad):
        source, post, mix, branch = ctx.saved_tensors
        streams = source.float()
        dy = grad.float()
        dx = torch.empty_like(streams)
        _combine_streams[(len(streams), 6144 // 512)](
            dy.contiguous(), None, mix, None, dx, 6144, 512, True, enable_fp_fusion=False
        )
        dpost = (dy * branch.float()[:, None]).sum(-1)
        dmix = torch.bmm(dy, streams.transpose(1, 2))
        dbranch = (dy * post[..., None]).sum(1).to(branch.dtype)
        return dx, dpost, dmix, dbranch, None


@triton.jit
def _collapse(X, W, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full([BLOCK], 0.0, tl.float32)
    for i in tl.static_range(4):
        value = tl.load(X + (row * 4 + i) * D + col)
        coeff = tl.load(W + row * 4 + i)
        total = libdevice.add_rn(total, libdevice.mul_rn(coeff, value))
    tl.store(Out + row * D + col, total)


class CollapseStreams(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, pre, source):
        if (
            streams.shape[1:] != (4, 6144)
            or not (pre.is_contiguous() and streams.is_contiguous())
            or pre.shape != (len(streams), 4)
            or not 0 < len(streams) <= 65535
            or streams.dtype != torch.float32
            or pre.dtype != torch.float32
        ):
            raise ValueError("Expected four contiguous MAGI-2 Base streams")
        ctx.save_for_backward(source, pre)
        out = streams.new_empty((len(streams), 6144), dtype=torch.bfloat16)
        _collapse[(len(streams), 6144 // 512)](streams, pre, out, 6144, 512, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        source, pre = ctx.saved_tensors
        streams = source.float()
        grad = grad.float()[:, None]
        dpre = torch.bmm(grad, streams.transpose(1, 2))[:, 0]
        return pre[..., None] * grad, dpre, None
