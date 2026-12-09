#include <cuda_runtime.h>

extern "C" {

__global__ void moe_accumulate_f32_kernel(
    float* __restrict__ accum,
    const float* __restrict__ src,
    float w,
    int n
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < (size_t)n; i += stride) {
        accum[i] = fmaf(w, src[i], accum[i]);
    }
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
    moe_accumulate_f32_kernel<<<(unsigned)grid, block, 0, stream>>>(accum, src, w, n);
    return cudaGetLastError();
}

__global__ void scale_by_sigmoid_scalar_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ logit,
    int n
) {
    const float s = 1.0f / (1.0f + expf(-logit[0]));
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < (size_t)n; i += stride) {
        y[i] *= s;
    }
}

int mantleCudaScaleBySigmoidScalarF32(
    float* y,
    const float* logit,
    int n,
    cudaStream_t stream
) {
    if (n <= 0) {
        return cudaSuccess;
    }
    if (y == nullptr || logit == nullptr) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    size_t grid = ((size_t)n + block - 1) / block;
    if (grid > 1024) grid = 1024;
    scale_by_sigmoid_scalar_f32_kernel<<<(unsigned)grid, block, 0, stream>>>(y, logit, n);
    return cudaGetLastError();
}

// Overwrites `out[i] = sum_{slot=0..top_k-1} (w != 0 ? w * expert_out[slot*hidden + i] : 0)`.
// Zero-weight slots are skipped before loading `expert_out`, so untouched slots
// cannot introduce NaNs and `out` needs no prior zero-fill.
__global__ void moe_weighted_reduce_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ expert_out,
    const float* __restrict__ weights,
    int top_k,
    int hidden
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < (size_t)hidden; i += stride) {
        float acc = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            float w = __ldg(weights + slot);
            if (w != 0.0f) {
                acc = fmaf(w, expert_out[(size_t)slot * (size_t)hidden + i], acc);
            }
        }
        out[i] = acc;
    }
}

int mantleCudaMoEWeightedReduceF32(
    float* out,
    const float* expert_out,
    const float* weights,
    int top_k,
    int hidden,
    cudaStream_t stream
) {
    if (hidden <= 0) {
        return cudaSuccess;
    }
    if (top_k < 0 || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (top_k > 0 && (expert_out == nullptr || weights == nullptr)) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    size_t grid = ((size_t)hidden + block - 1) / block;
    if (grid > 1024) grid = 1024;
    moe_weighted_reduce_f32_kernel<<<(unsigned)grid, block, 0, stream>>>(
        out, expert_out, weights, top_k, hidden);
    return cudaGetLastError();
}

} // extern "C"
