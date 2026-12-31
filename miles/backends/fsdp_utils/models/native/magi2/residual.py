"""Mix MAGI-2's four residual streams after computing the branch.

Keep the skip tensor and its incoming gradient in BF16. Each complete weighted sum
still accumulates in FP32, with the original multiply/add order and a single final cast.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _collapse(X, W, H, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full([BLOCK], 0.0, tl.float32)
    for i in tl.static_range(4):
        v = tl.load(X + (row * 4 + i) * 6144 + col).to(tl.float32)
        w = tl.load(W + row * 4 + i)
        total = libdevice.add_rn(total, libdevice.mul_rn(w, v))
    tl.store(H + row * 6144 + col, total)


@triton.jit
def _mix_add(X, W, Mix, H, Y, TRANSPOSE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(H + row * 6144 + col).to(tl.float32)
    for i in tl.static_range(4):
        total = tl.full([BLOCK], 0.0, tl.float32)
        for k in tl.static_range(4):
            idx = k * 4 + i if TRANSPOSE else i * 4 + k
            m = tl.load(Mix + row * 16 + idx)
            v = tl.load(X + (row * 4 + k) * 6144 + col).to(tl.float32)
            total = libdevice.add_rn(total, libdevice.mul_rn(m, v))
        w = tl.load(W + row * 4 + i)
        tl.store(Y + (row * 4 + i) * 6144 + col, libdevice.add_rn(total, libdevice.mul_rn(w, h)))


def _combine(x, w, mix, h, transpose):
    y = torch.empty_like(x)
    _mix_add[(len(x), 12)](x, w, mix, h, y, transpose, 512, enable_fp_fusion=False)
    return y


def _reduce(x, w):
    h = x.new_empty(len(x), 6144)
    _collapse[(len(x), 12)](x, w, h, 512, enable_fp_fusion=False)
    return h


def _joined(g):
    return (
        4096 <= len(g) <= 65535
        and g.is_cuda
        and torch.cuda.get_device_capability(g.device) == (10, 3)
        and hasattr(torch.cuda, "_compile_kernel")
    )


class _BranchInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pre, mix):
        ctx.save_for_backward(x, pre, mix)
        return _reduce(x, pre), x

    @staticmethod
    def backward(ctx, dh, g):
        from .stream_gradients import stream_weight_grads

        x, pre, mix = ctx.saved_tensors
        # A transposed upstream gradient selects a different eager BMM reduction order.
        if not g.is_contiguous():
            dy, dh = g.float(), dh.float()
            xt = x.float().mT
            dx = torch.bmm(mix.mT, dy) + pre[..., None] * dh[:, None]
            return dx.bfloat16(), torch.bmm(dh[:, None], xt)[:, 0], torch.bmm(dy, xt)
        dh = dh.contiguous()
        if _joined(g):
            from .branch_gradients import input_grads

            return input_grads(x, g, dh, pre, mix)
        dx = _combine(g, pre, mix, dh, True)
        dpre, dmix = stream_weight_grads(x, dh, g)
        return dx, dpre, dmix


class _BranchOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip, post, mix, branch):
        if branch.shape != (len(skip), 6144) or branch.dtype != torch.bfloat16 or not branch.is_contiguous():
            raise ValueError("Expected a contiguous BF16 branch with 6144 channels")
        ctx.save_for_backward(post, branch)
        return _combine(skip, post, mix, branch, False)

    @staticmethod
    def backward(ctx, g):
        from .normalization import _row_dot

        post, branch = ctx.saved_tensors
        if not g.is_contiguous():
            # Preserve strides through both sums and on the private skip edge.
            dy = g.float()
            db = (dy * post[..., None]).sum(1).bfloat16()
            dp = (dy * branch.float()[:, None]).sum(2) if ctx.needs_input_grad[1] else None
            return g, dp, None, db
        if ctx.needs_input_grad[1] and _joined(g):
            from .branch_gradients import output_grads

            db, dp = output_grads(g, branch, post)
            return g, dp, None, db
        db = _reduce(g, post)
        dp = _row_dot(g, branch, group=4).view_as(post) if ctx.needs_input_grad[1] else None
        return g, dp, None, db


def run_branch(x, pre, post, mix, branch):
    """Defer mix @ x to the branch output, and its derivative to the branch input.

    The private skip edge carries x forward and the unmodified output gradient back.
    _BranchInput owns both gradients of mix @ x so dx is rounded only after adding pre * dh.
    """
    if (
        x.dtype != torch.bfloat16
        or x.shape[1:] != (4, 6144)
        or not 0 < len(x) <= 65535
        or pre.shape != (len(x), 4)
        or post.shape != pre.shape
        or mix.shape != (len(x), 4, 4)
        or not x.is_contiguous()
        or not all(w.is_contiguous() and w.dtype == torch.float32 for w in (pre, post, mix))
    ):
        raise ValueError("Expected four contiguous BF16 streams and FP32 mixing weights")
    hidden, skip = _BranchInput.apply(x, pre, mix)
    return _BranchOutput.apply(skip, post, mix.detach(), branch(hidden))
