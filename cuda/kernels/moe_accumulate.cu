#include <cuda_runtime.h>
#include <stdint.h>

#include "pdl.h"

extern "C" {

__global__ void moe_accumulate_f32_kernel(
    float* __restrict__ accum,
    const float* __restrict__ src,
    float w,
    int n
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    MANTLE_PDL_WAIT();
    for (size_t i = idx; i < (size_t)n; i += stride) {
        accum[i] = fmaf(w, src[i], accum[i]);
    }
    MANTLE_PDL_TRIGGER();
}

int mantleCudaMoEAccumulateF32(
    float* accum,
    const float* src,
    float w,
    int n,
    cudaStream_t stream
) {
    if (n <= 0) {
        return cudaSuccess;
    }
    if (accum == nullptr || src == nullptr) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    size_t grid = ((size_t)n + block - 1) / block;
    if (grid > 1024) grid = 1024;
    return mantle_launch_pdl(
        stream, dim3(static_cast<unsigned>(grid)), dim3(block), 0,
        moe_accumulate_f32_kernel, accum, src, w, n);
}

__global__ void scale_by_sigmoid_rows_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ logits,
    int n_rows,
    int cols
) {
    const int row = static_cast<int>(blockIdx.y);
    if (row < n_rows) {
        float* y_row = y + static_cast<size_t>(row) * static_cast<size_t>(cols);
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t stride = (size_t)blockDim.x * gridDim.x;
        MANTLE_PDL_WAIT();
        const float s = 1.0f / (1.0f + expf(-__ldg(logits + row)));
        for (size_t i = idx; i < (size_t)cols; i += stride) {
            y_row[i] *= s;
        }
    }
    MANTLE_PDL_TRIGGER();
}

int mantleCudaScaleBySigmoidRowsF32(
    float* y,
    const float* logits,
    int n_rows,
    int cols,
    cudaStream_t stream
) {
    if (n_rows <= 0 || cols <= 0) {
        return cudaSuccess;
    }
    if (y == nullptr || logits == nullptr || n_rows > 65535) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    size_t gx = ((size_t)cols + block - 1) / block;
    if (gx > 1024) gx = 1024;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(n_rows));
    return mantle_launch_pdl(
        stream, grid, dim3(block), 0,
        scale_by_sigmoid_rows_f32_kernel, y, logits, n_rows, cols);
}

int mantleCudaScaleBySigmoidScalarF32(
    float* y,
    const float* logit,
    int n,
    cudaStream_t stream
) {
    return mantleCudaScaleBySigmoidRowsF32(y, logit, 1, n, stream);
}

__global__ void dot_sigmoid_scale_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ w,
    const float* __restrict__ x,
    int n
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sum = 0.0f;
    MANTLE_PDL_WAIT();
    if ((n & 3) == 0 && (((uintptr_t)w | (uintptr_t)x) & 15u) == 0) {
        const int n4 = n >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
            const float4 wv = __ldg(w4 + i4);
            const float4 xv = __ldg(x4 + i4);
            sum = fmaf(
                wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, sum))));
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            sum = fmaf(w[i], x[i], sum);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    __shared__ float warp_smem[8];
    if (lane == 0) warp_smem[warp] = sum;
    __syncthreads();
    __shared__ float gate;
    if (warp == 0) {
        float wv = (lane < 8) ? warp_smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0xffffffffu, wv, off);
        }
        if (lane == 0) {
            gate = 1.0f / (1.0f + expf(-wv));
        }
    }
    __syncthreads();
    const float g = gate;
    if ((n & 3) == 0 && ((uintptr_t)y & 15u) == 0) {
        const int n4 = n >> 2;
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
            float4 yv = y4[i4];
            yv.x *= g;
            yv.y *= g;
            yv.z *= g;
            yv.w *= g;
            y4[i4] = yv;
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            y[i] *= g;
        }
    }
    MANTLE_PDL_TRIGGER();
}

int mantleCudaDotSigmoidScaleF32(
    float* y,
    const float* w,
    const float* x,
    int n,
    cudaStream_t stream
) {
    if (n <= 0) {
        return cudaSuccess;
    }
    if (y == nullptr || w == nullptr || x == nullptr) {
        return cudaErrorInvalidValue;
    }
    return mantle_launch_pdl(
        stream, dim3(1), dim3(256), 0,
        dot_sigmoid_scale_f32_kernel, y, w, x, n);
}

// Reduces `top_k` expert outputs per token in deterministic slot order:
//   acc = sum_{s=0..top_k-1} (w != 0 && valid(eid) ? w * expert_out[(tok*top_k + s)*hidden + i] : 0)
//   out[tok*hidden + i] = accumulate ? (out[tok*hidden + i] + acc) : acc
// Zero-weight or out-of-range-expert slots are skipped before loading `expert_out`,
// so untouched slots cannot introduce NaNs and `out` needs no prior zero-fill.
__global__ void moe_weighted_reduce_batch_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ expert_out,
    const int* __restrict__ indices,
    const float* __restrict__ weights,
    int n_tokens,
    int top_k,
    int num_experts,
    int hidden,
    int accumulate
) {
    const int tok = static_cast<int>(blockIdx.y);
    if (tok < n_tokens) {
        const size_t tok_slot_base = static_cast<size_t>(tok) * static_cast<size_t>(top_k);
        const size_t tok_out_base = static_cast<size_t>(tok) * static_cast<size_t>(hidden);
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t stride = (size_t)blockDim.x * gridDim.x;
        MANTLE_PDL_WAIT();
        for (size_t i = idx; i < (size_t)hidden; i += stride) {
            float acc = 0.0f;
            for (int s = 0; s < top_k; ++s) {
                const size_t slot = tok_slot_base + static_cast<size_t>(s);
                const float w = __ldg(weights + slot);
                if (w != 0.0f) {
                    if (indices != nullptr) {
                        const int eid = __ldg(indices + slot);
                        if (eid < 0 || eid >= num_experts) {
                            continue;
                        }
                    }
                    acc = fmaf(w, expert_out[slot * (size_t)hidden + i], acc);
                }
            }
            if (accumulate) {
                out[tok_out_base + i] += acc;
            } else {
                out[tok_out_base + i] = acc;
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

int mantleCudaMoEWeightedReduceBatchF32(
    float* out,
    const float* expert_out,
    const int* indices,
    const float* weights,
    int n_tokens,
    int top_k,
    int num_experts,
    int hidden,
    int accumulate,
    cudaStream_t stream
) {
    if (n_tokens <= 0 || hidden <= 0) {
        return cudaSuccess;
    }
    if (top_k < 0 || out == nullptr || n_tokens > 65535) {
        return cudaErrorInvalidValue;
    }
    if (top_k > 0 && (expert_out == nullptr || weights == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (indices != nullptr && num_experts <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    size_t gx = ((size_t)hidden + block - 1) / block;
    if (gx > 1024) gx = 1024;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(n_tokens));
    return mantle_launch_pdl(
        stream, grid, dim3(block), 0,
        moe_weighted_reduce_batch_f32_kernel,
        out, expert_out, indices, weights, n_tokens, top_k, num_experts, hidden, accumulate);
}

int mantleCudaMoEWeightedReduceF32(
    float* out,
    const float* expert_out,
    const float* weights,
    int top_k,
    int hidden,
    cudaStream_t stream
) {
    return mantleCudaMoEWeightedReduceBatchF32(
        out, expert_out, nullptr, weights, 1, top_k, 0, hidden, 0, stream);
}

} // extern "C"
