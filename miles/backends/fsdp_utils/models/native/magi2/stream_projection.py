"""FP32 HyperConnection projection for MAGI-2 Base on the B300 with deterministic cuBLAS workspace.

Scale and transpose each 32-channel tile in shared memory. The 24 logits share
the input, with eight rows and three output channels per lane. Both the forward
K partition and the backward dot product preserve the original FP32 sum order.
"""

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .normalization import _row_dot, normalize

# Observed K partition for 24576 x 24 on SM103 with the pinned torch/cuBLAS build.
_SPLITS = {4312: 1184, 4319: 1184, 4503: 1248, 4504: 1248}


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
extern "C" __global__ void scaled_dot(const uint4* __restrict__ x, const float* __restrict__ norm,
                                     const float4* __restrict__ w, float* __restrict__ out, int m) {
    constexpr int D = 24576;
    const int tid = threadIdx.x;
    const int start = blockIdx.x * 128;
    const int row = (tid / 8) * 8;
    const int col = (tid % 8) * 3;
    const int first = blockIdx.y * DEPTH;
    const int last = min(D, first + DEPTH);
    // Padding makes the transpose conflict-free across the four lanes loading each row.
    __shared__ float sx[32][129], sw[32 * 24];
    float acc[8][3] = {};
    float scale[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = start + i * 32 + tid / 4;
        scale[i] = q < m ? norm[q] : 0.0f;
    }
    for (int k = first; k < last; k += 32) {
        uint4 packed[4];
        float4 weights[2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = start + i * 32 + tid / 4;
            packed[i] = x[min(m - 1, q) * (D / 8) + k / 8 + tid % 4];
        }
        weights[0] = w[k * 6 + tid];
        if (tid < 64) weights[1] = w[k * 6 + tid + 128];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 v = packed[i];
            unsigned pairs[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int u = (tid % 4) * 8 + j * 2;
                // Recover each BF16 number as the upper half of a float.
                sx[u][i * 32 + tid / 4] = __uint_as_float(pairs[j] << 16) * scale[i];
                sx[u+1][i * 32 + tid / 4] = __uint_as_float(pairs[j] & 0xffff0000u) * scale[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (tid + i * 128 < 192) {
                float4 t = weights[i];
                int p = (tid + i * 128) * 4;
                sw[p] = t.x;
                sw[p+1] = t.y;
                sw[p+2] = t.z;
                sw[p+3] = t.w;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k0 = 0; k0 < 32; ++k0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = sx[k0][row + i];
                #pragma unroll
                for (int j = 0; j < 3; ++j) acc[i][j] = __fmaf_rn(a, sw[k0 * 24 + col + j], acc[i][j]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (start + row + i < m) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) out[(blockIdx.y * m + start + row + i) * 24 + col + j] = acc[i][j];
        }
    }
}
"""
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(source.replace("DEPTH", str(depth)), "scaled_dot")


@triton.jit
def _stream_rms_dx(X, G, R, Cube, Out):
    # One CTA per stream row. Keep the row live until the derivative of the inverse RMS is known.
    row = tl.program_id(0)
    idx = row * 24576 + tl.arange(0, 2048)
    acc = tl.full((2048,), 0.0, tl.float32)
    xs = ()
    gs = ()
    for i in tl.static_range(12):
        x = tl.load(X + idx + i * 2048).to(tl.float32)
        g = tl.load(G + idx + i * 2048)
        xs += (x,)
        gs += (g,)
        acc = libdevice.add_rn(acc, libdevice.mul_rn(x, g))
    left, right = tl.split(tl.reshape(acc, (512, 2, 2)))
    a, c = tl.split(left)
    b, d = tl.split(right)
    vals = tl.sum(tl.reshape(((a + b) + c) + d, (16, 32)), axis=1)
    total = tl.sum(vals, axis=0)
    r = tl.load(R + row)
    dr = libdevice.mul_rn(-0.5 * total, tl.load(Cube + row)) * (1.0 / 24576)
    for i in tl.static_range(12):
        y = libdevice.add_rn(libdevice.mul_rn(gs[i], r), libdevice.mul_rn(dr, 2.0 * xs[i]))
        tl.store(Out + idx + i * 2048, y)


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, depth):
        r = torch.rsqrt(_row_dot(x) * (1.0 / 24576) + 1e-6)
        ctx.save_for_backward(x, weight, r)
        m = len(x)
        chunks = triton.cdiv(24576, depth)
        b = weight.T.contiguous()
        partial = weight.new_empty(chunks, m, 24)
        out = weight.new_empty(m, 24)
        _kernel(depth, x.device)(grid=(triton.cdiv(m, 128), chunks, 1), block=(128, 1, 1), args=[x, r, b, partial, m])
        _reduce[(triton.cdiv(m * 24, 256),)](partial, out, m, chunks, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, w, r = ctx.saved_tensors
        dx = torch.empty_like(x)
        _stream_rms_dx[(len(x),)](x, grad @ w, r, r.pow(3), dx, num_warps=16, enable_fp_fusion=False)
        return dx, None, None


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
        or x.storage_offset() % 8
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
