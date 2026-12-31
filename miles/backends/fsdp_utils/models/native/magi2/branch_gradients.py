"""Input and weight gradients for the two sides of a MAGI-2 Base residual branch.

The incoming gradient has 4 x 6144 BF16 values per token. Read it once on each
side of the branch. The FP32 sums match the separate B300 kernels, including
the different tile lengths of the two weight gradients.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@lru_cache(maxsize=8)
def _input_kernel(device):
    # A half-warp owns 512 channels. It produces one pre tile and two mix tiles.
    # Using 37 instead of 36 vectors staggers successive half-warps across banks.
    source = r"""
__device__ __forceinline__ float wide(unsigned short v) {
    return __uint_as_float((unsigned)v << 16);
}

extern "C" __global__ void mix_grad(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ g,
    const unsigned short* __restrict__ dh, const float* __restrict__ pre, const float* __restrict__ mix,
    unsigned short* __restrict__ dx, float* __restrict__ dp, float* __restrict__ dm) {
    constexpr int width = 6144;
    constexpr int stride = 37 * 16;
    const int tid = threadIdx.x;
    const int lane = tid % 16;
    const int tile = tid / 16;
    const int row = blockIdx.x;
    const int base = row * 4 * width;
    __shared__ float partial[12][stride];
    __shared__ float lanes[16][21];

    float w[4], m[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = pre[row * 4 + i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) m[i][j] = mix[row * 16 + j * 4 + i];
    }
    float p[4] = {};
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        float s[4][4] = {};
        #pragma unroll 8
        for (int inner = 0; inner < 16; ++inner) {
            int k = tile * 512 + half * 256 + inner * 16 + lane;
            float h = wide(dh[row * width + k]);
            float v[4], y[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = wide(x[base + j * width + k]);
                y[j] = wide(g[base + j * width + k]);
            }
            // Weight products use fused multiplies. The skip gradient rounds each product separately.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = __fmaf_rn(v[i], h, p[i]);
                float total = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[j][i] = __fmaf_rn(v[i], y[j], s[j][i]);
                    total = __fadd_rn(total, __fmul_rn(m[i][j], y[j]));
                }
                total = __fadd_rn(total, __fmul_rn(w[i], h));
                unsigned short value;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(value) : "f"(total));
                dx[base + i * width + k] = value;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) partial[tile][(4 + 16 * half + 4 * j + i) * 16 + lane] = s[j][i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) partial[tile][16 * i + lane] = p[i];
    __syncthreads();

    // Match the original reduction order, first across tiles and then across lanes.
    for (int c = tile; c < 20; c += 12) {
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            total = __fadd_rn(total, partial[i][c * 16 + lane]);
            if (c >= 4) total = __fadd_rn(total, partial[i][(16 + c) * 16 + lane]);
        }
        lanes[lane][c] = total;
    }
    __syncthreads();
    if (tid < 20) {
        float y = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) y = __fadd_rn(y, lanes[j][tid]);
        if (tid < 4) dp[row * 4 + tid] = y;
        else dm[row * 16 + tid - 4] = y;
    }
}
"""
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(source, "mix_grad")


def input_grads(x, g, dh, pre, mix):
    dx, dp, dm = torch.empty_like(x), torch.empty_like(pre), torch.empty_like(mix)
    _input_kernel(x.device)(grid=(len(x), 1, 1), block=(192, 1, 1), args=[x, g, dh, pre, mix, dx, dp, dm])
    return dx, dp, dm


@triton.jit
def _collapse_grad(G, H, Post, DB, DP):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    v = tl.full((128,), 0.0, tl.float32)
    acc = (v, v, v, v)
    # A warp computes all four dot products in the same order as normalization._row_dot.
    for t in tl.range(48, num_stages=1):
        idx = row * 6144 + t * 128 + col
        h = tl.load(H + idx).to(tl.float32)
        total = tl.full((128,), 0.0, tl.float32)
        nxt = ()
        for j in tl.static_range(4):
            w = tl.load(Post + row * 4 + j)
            g = tl.load(G + idx + (row * 3 + j) * 6144).to(tl.float32)
            total = libdevice.add_rn(total, libdevice.mul_rn(g, w))
            nxt += (libdevice.add_rn(acc[j], libdevice.mul_rn(g, h)),)
        acc = nxt
        tl.store(DB + idx, total)
    for j in tl.static_range(4):
        left, right = tl.split(tl.reshape(acc[j], (32, 2, 2)))
        a, c = tl.split(left)
        b, d = tl.split(right)
        tl.store(DP + row * 4 + j, tl.sum(((a + b) + c) + d, axis=0))


def output_grads(g, branch, post):
    db, dp = torch.empty_like(branch), torch.empty_like(post)
    _collapse_grad[(len(g),)](g, branch, post, db, dp, num_warps=1, enable_fp_fusion=False)
    return db, dp
