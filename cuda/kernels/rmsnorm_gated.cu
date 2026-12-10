#include <cuda_runtime.h>
#include "pdl.h"
#include "quant_act.h"

__device__ __forceinline__ float silu_fast(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float rmsnorm_gated_block_sum_f32(float val, float *warp_smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) {
        warp_smem[warp] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        float wv = (lane < warps) ? warp_smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0xffffffffu, wv, off);
        }
        total = wv;
    }
    return total;
}

template <bool NormBeforeGate, bool SigmoidGate>
__global__ void rmsnorm_gated_f32_kernel(
    float *__restrict__ out,
    const float *__restrict__ y,
    const float *__restrict__ z,
    const float *__restrict__ weight,
    int8_t *__restrict__ xq,
    float *__restrict__ xs,
    float eps,
    int n) {
    const size_t head_offset = (size_t)blockIdx.x * (size_t)n;
    if (out != nullptr) out += head_offset;
    y += head_offset;
    z += head_offset;

    __shared__ float shmem[32];
    __shared__ float scale;
    const int tid = threadIdx.x;

    float sum_sq = 0.0f;
    if (NormBeforeGate) {
        for (size_t i = tid; i < (size_t)n; i += blockDim.x) {
            float v = y[i];
            sum_sq += v * v;
        }
    } else {
        for (size_t i = tid; i < (size_t)n; i += blockDim.x) {
            float gate = SigmoidGate ? sigmoid_exact(z[i]) : silu_fast(z[i]);
            float t = y[i] * gate;
            out[i] = t;
            sum_sq += t * t;
        }
    }
    float total = rmsnorm_gated_block_sum_f32(sum_sq, shmem);
    if (tid == 0) {
        scale = rsqrtf(total / float(n) + eps);
    }
    __syncthreads();

    for (size_t base = 0; base < (size_t)n; base += blockDim.x) {
        size_t i = base + (size_t)tid;
        int valid = i < (size_t)n;
        float val = 0.0f;
        if (valid) {
            if (NormBeforeGate) {
                float yn = y[i] * scale * weight[i];
                float gate = SigmoidGate ? sigmoid_exact(z[i]) : silu_fast(z[i]);
                val = yn * gate;
            } else {
                val = out[i] * scale * weight[i];
            }
            if (out != nullptr) {
                out[i] = val;
            }
        }
        if (xq != nullptr) {
            size_t warp_base = base + (size_t)(tid & ~31);
            if (warp_base < (size_t)n) {
                mantle_quantize_block_32(
                    val, valid, tid & 31, xq, xs, (int)((head_offset + warp_base) >> 5));
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

extern "C" {

int mantleCudaRMSNormGatedHeadsQuantF32(
    float *out,
    const float *y,
    const float *z,
    const float *weight,
    int8_t *xq,
    float *xs,
    float eps,
    int head_dim,
    int n_heads,
    int norm_before_gate,
    int sigmoid_gate,
    cudaStream_t stream) {
    if (head_dim <= 0 || n_heads <= 0) {
        return cudaSuccess;
    }
    if ((!out && !xq) || (!norm_before_gate && !out)) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || (n_heads > 1 && (head_dim % 32) != 0))) {
        return cudaErrorInvalidValue;
    }
    int blockSize = 256;
    if (head_dim < 256) blockSize = 128;
    if (head_dim < 128) blockSize = 64;
    if (norm_before_gate && sigmoid_gate) {
        rmsnorm_gated_f32_kernel<true, true>
            <<<n_heads, blockSize, 0, stream>>>(out, y, z, weight, xq, xs, eps, head_dim);
    } else if (norm_before_gate) {
        rmsnorm_gated_f32_kernel<true, false>
            <<<n_heads, blockSize, 0, stream>>>(out, y, z, weight, xq, xs, eps, head_dim);
    } else if (sigmoid_gate) {
        rmsnorm_gated_f32_kernel<false, true>
            <<<n_heads, blockSize, 0, stream>>>(out, y, z, weight, xq, xs, eps, head_dim);
    } else {
        rmsnorm_gated_f32_kernel<false, false>
            <<<n_heads, blockSize, 0, stream>>>(out, y, z, weight, xq, xs, eps, head_dim);
    }
    return cudaGetLastError();
}

int mantleCudaRMSNormGatedHeadsF32(
    float *out,
    const float *y,
    const float *z,
    const float *weight,
    float eps,
    int head_dim,
    int n_heads,
    int norm_before_gate,
    int sigmoid_gate,
    cudaStream_t stream) {
    return mantleCudaRMSNormGatedHeadsQuantF32(
        out, y, z, weight, nullptr, nullptr, eps, head_dim, n_heads, norm_before_gate,
        sigmoid_gate, stream);
}

int mantleCudaRMSNormGatedF32(
    float *out,
    const float *y,
    const float *z,
    const float *weight,
    float eps,
    int n,
    int norm_before_gate,
    int sigmoid_gate,
    cudaStream_t stream) {
    return mantleCudaRMSNormGatedHeadsF32(
        out, y, z, weight, eps, n, 1, norm_before_gate, sigmoid_gate, stream);
}

}
