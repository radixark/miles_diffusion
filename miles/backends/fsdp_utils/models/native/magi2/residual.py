"""MAGI-2 Base: split the four streams together, then add back one BF16 branch."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _split(X, W, Mix, H, Y, D: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    base = row * 4 * D + col
    if BACKWARD:
        grad = tl.load(H + row * D + col).to(tl.float32)
    else:
        out = tl.full([BLOCK], 0.0, tl.float32)
        for k in tl.static_range(4):
            v = tl.load(X + base + k * D).to(tl.float32)
            p = tl.load(W + row * 4 + k)
            out = libdevice.add_rn(out, libdevice.mul_rn(v, p))
        tl.store(H + row * D + col, out)
    for i in tl.static_range(4):
        total = tl.full([BLOCK], 0.0, tl.float32)
        for k in tl.static_range(4):
            idx = k * 4 + i if BACKWARD else i * 4 + k
            m = tl.load(Mix + row * 16 + idx)
            v = tl.load(X + base + k * D).to(tl.float32)
            total = libdevice.add_rn(total, libdevice.mul_rn(m, v))
        if BACKWARD:
            p = tl.load(W + row * 4 + i)
            total = libdevice.add_rn(total, libdevice.mul_rn(p, grad))
        tl.store(Y + base + i * D, total)


@triton.jit
def _branch(X, W, H, Y, D: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if BACKWARD:
        grad = tl.full([BLOCK], 0.0, tl.float32)
    else:
        h = tl.load(H + row * D + col).to(tl.float32)
    for i in tl.static_range(4):
        idx = (row * 4 + i) * D + col
        p = tl.load(W + row * 4 + i)
        v = tl.load(X + idx).to(tl.float32)
        if BACKWARD:
            if Y is not None:
                tl.store(Y + idx, v)
            grad = libdevice.add_rn(grad, libdevice.mul_rn(p, v))
        else:
            tl.store(Y + idx, libdevice.add_rn(v, libdevice.mul_rn(p, h)))
    if BACKWARD:
        tl.store(H + row * D + col, grad)


class SplitStreams(torch.autograd.Function):
    """Compute pre @ x and mix @ x in one pass, keeping the latter in FP32 until the branch returns.

    Both paths share the same FP32 input in eager mode. Add their gradients in FP32 before rounding once
    to BF16. MAGI-2 rounds pre, post and mix to BF16 and widens them to FP32 in HyperConnection._weights.
    """

    @staticmethod
    def forward(ctx, x, pre, mix):
        if (
            x.dtype != torch.bfloat16
            or x.shape[1:] != (4, 6144)
            or not all(t.is_contiguous() for t in (x, pre, mix))
            or not 0 < len(x) <= 65535
            or pre.shape != (len(x), 4)
            or mix.shape != (len(x), 4, 4)
            or pre.dtype != torch.float32
            or mix.dtype != torch.float32
        ):
            raise ValueError("Expected four contiguous BF16 streams and FP32 mixing weights")
        ctx.save_for_backward(x, pre, mix)
        h = x.new_empty(len(x), 6144)
        residual = torch.empty_like(x, dtype=torch.float32)
        _split[(len(x), 12)](x, pre, mix, h, residual, 6144, 512, False, enable_fp_fusion=False)
        return h, residual

    @staticmethod
    def backward(ctx, dh, dy):
        x, pre, mix = ctx.saved_tensors
        dh, dy = dh.contiguous(), dy.contiguous()
        dx = torch.empty_like(x)
        _split[(len(x), 12)](dy, pre, mix, dh, dx, 6144, 512, True, enable_fp_fusion=False)
        from .stream_gradients import stream_weight_grads

        dpre, dmix = stream_weight_grads(x, dh, dy)
        return dx, dpre, dmix


class AddBranch(torch.autograd.Function):
    """Add the post-weighted branch to the residual, preserving the FP32 sum before the output cast."""

    @staticmethod
    def forward(ctx, residual, post, branch):
        if (
            residual.shape[1:] != (4, 6144)
            or residual.dtype != torch.float32
            or not all(t.is_contiguous() for t in (residual, post, branch))
            or not 0 < len(branch) <= 65535
            or branch.shape != (len(residual), 6144)
            or post.shape != (len(branch), 4)
            or post.dtype != torch.float32
            or branch.dtype != torch.bfloat16
        ):
            raise ValueError("Expected FP32 residuals and post weights and a contiguous BF16 branch")
        ctx.save_for_backward(post, branch)
        out = torch.empty_like(residual, dtype=torch.bfloat16)
        _branch[(len(out), 12)](residual, post, branch, out, 6144, 512, False, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, g):
        from .normalization import _row_dot

        post, branch = ctx.saved_tensors
        db = torch.empty_like(branch)
        g = g.contiguous()
        dy = torch.empty_like(g, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        _branch[(len(g), 12)](g, post, db, dy, 6144, 512, True, enable_fp_fusion=False)
        dp = _row_dot(g, branch, group=4).view_as(post) if ctx.needs_input_grad[1] else None
        return dy, dp, db
