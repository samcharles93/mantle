#include <cuda_runtime.h>
#include "quant_act.h"

__device__ __forceinline__ float silu_fast(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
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
    out += head_offset;
    y += head_offset;
    z += head_offset;

    __shared__ float shmem[256];
    __shared__ float scale;
    const int tid = threadIdx.x;

    if (NormBeforeGate) {
        float sum_sq = 0.0f;
        for (size_t i = tid; i < (size_t)n; i += blockDim.x) {
            float v = y[i];
            sum_sq += v * v;
        }
        shmem[tid] = sum_sq;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) shmem[tid] += shmem[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            scale = rsqrtf(shmem[0] / float(n) + eps);
        }
        __syncthreads();
    } else {
        float sum_sq = 0.0f;
        for (size_t i = tid; i < (size_t)n; i += blockDim.x) {
            float gate = SigmoidGate ? sigmoid_exact(z[i]) : silu_fast(z[i]);
            float t = y[i] * gate;
            out[i] = t;
            sum_sq += t * t;
        }
        shmem[tid] = sum_sq;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) shmem[tid] += shmem[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            scale = rsqrtf(shmem[0] / float(n) + eps);
        }
        __syncthreads();
    }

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
            out[i] = val;
        }
        if (xq != nullptr) {
            size_t warp_base = base + (size_t)(tid & ~31);
            if (warp_base < (size_t)n) {
                mantle_quantize_block_32(
                    val, valid, tid & 31, xq, xs, (int)((head_offset + warp_base) >> 5));
            }
        }
    }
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
