"""FP32 HyperConnection projection for MAGI-2 Base on the B300 with deterministic cuBLAS workspace.

The 24 logits share a long input row. Transpose while scaling, so each group of eight lanes can
accumulate four rows and three channels per lane in registers. Preserve cuBLAS's two-level sum.
"""

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .normalization import _rms_backward, _row_dot, normalize

# Observed K partition for 24576 x 24 on SM103 with the pinned torch/cuBLAS build.
_SPLITS = {4312: 1184, 4319: 1184, 4503: 1248, 4504: 1248}


@triton.jit
def _scale_transpose(X, R, Y, M: tl.constexpr, P: tl.constexpr):
    row = tl.program_id(0) * 128 + tl.arange(0, 128)
    col = tl.program_id(1) * 32 + tl.arange(0, 32)
    x = tl.load(X + row[:, None] * 24576 + col[None, :], row[:, None] < M, other=0.0).to(tl.float32)
    r = tl.load(R + row, row < M, other=0.0)
    tl.store(Y + col[:, None] * P + row[None, :], tl.trans(x * r[:, None]), row[None, :] < P)


@triton.jit
def _reduce(Y, Z, M: tl.constexpr, P: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    v = tl.load(Y + i, i < M * 24, other=0.0)
    for p in tl.static_range(1, P):
        v += tl.load(Y + p * M * 24 + i, i < M * 24, other=0.0)
    tl.store(Z + i, v, i < M * 24)


@lru_cache(maxsize=16)
def _kernel(depth, device):
    source = """
extern "C" __global__ void dots(const float4 *__restrict__ x, const float *__restrict__ weights,
                                float *__restrict__ out, int m) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8 * 4;
    if (row >= m) return;
    const int col = (threadIdx.x % 8) * 3;
    float acc[4][3] = {};
    const int first = blockIdx.y * DEPTH;
    const int end = min(first + DEPTH, 24576);
    #pragma unroll 2
    for (int k = first; k < end; ++k) {
        float4 items = x[k * (m / 4) + row / 4];
        float a[4] = {items.x, items.y, items.z, items.w};
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float b = weights[k * 24 + col + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i][j] = __fmaf_rn(a[i], b, acc[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) out[(blockIdx.y * m + row + i) * 24 + col + j] = acc[i][j];
    }
}
"""
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(source.replace("DEPTH", str(depth)), "dots")


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, depth):
        r = torch.rsqrt(_row_dot(x) * (1.0 / 24576) + 1e-6)
        ctx.save_for_backward(x, weight, r)
        m = len(x)
        p = triton.cdiv(m, 8) * 8
        chunks = triton.cdiv(24576, depth)
        a = weight.new_empty(24576, p)
        b = weight.T.contiguous()
        _scale_transpose[(triton.cdiv(m, 128), 768)](x, r, a, m, p)
        partial = weight.new_empty(chunks, p, 24)
        out = weight.new_empty(p, 24)
        _kernel(depth, x.device)(grid=(triton.cdiv(p, 64), chunks, 1), block=(128, 1, 1), args=[a, b, partial, p])
        _reduce[(triton.cdiv(p * 24, 256),)](partial, out, p, chunks, enable_fp_fusion=False)
        return out[:m]

    @staticmethod
    def backward(ctx, grad):
        x, w, r = ctx.saved_tensors
        return _rms_backward(x, grad @ w, None, r, 0, 0), None, None


def project(x, proj, counts):
    m = len(x) if proj.num_modalities == 1 else counts[0]
    if (
        m not in _SPLITS
        or proj.lora_scaling is not None
        or proj.weight.requires_grad
        or proj.weight.shape != (24 * proj.num_modalities, 24576)
        or proj.weight.dtype != torch.float32
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.size(1) != 24576
        or not x.is_contiguous()
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
        or not hasattr(torch.cuda, "_compile_kernel")
    ):
        return proj(normalize(x), counts)
    weights = proj.weight.chunk(proj.num_modalities)
    main = _Project.apply(x[:m], weights[0], _SPLITS[m])
    if m == len(x):
        return main
    other = normalize(x[m:]).split(counts[1:])
    return torch.cat([main, *(v @ w.T for v, w in zip(other, weights[1:], strict=True))])
