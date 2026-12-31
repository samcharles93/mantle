#include <cuda_runtime.h>
#include "pdl.h"
#include "quant_act.h"

template <typename Kernel, typename... Args>
static inline int launch_1d_pdl(
    cudaStream_t stream,
    size_t total,
    Kernel kernel,
    Args... args
) {
    const unsigned block = 256;
    const unsigned grid = static_cast<unsigned>((total + block - 1) / block);
    return static_cast<int>(
        mantle_launch_pdl(stream, dim3(grid), dim3(block), 0, kernel, args...));
}

extern "C" {

// Element-wise addition: dst[i] += src[i] for i in [0, n)
__global__ void add_vectors_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)n) {
        MANTLE_PDL_WAIT();
        dst[idx] += src[idx];
    }
    MANTLE_PDL_TRIGGER();
}

// Wrapper function that launches the kernel with appropriate grid/block size.
__host__ int mantleCudaAddVectorsF32(
    float* dst,
    const float* src,
    int n,
    cudaStream_t stream
) {
    if (!dst || !src || n <= 0) return cudaErrorInvalidValue;
    return launch_1d_pdl(stream, static_cast<size_t>(n), add_vectors_f32_kernel, dst, src, n);
}


// Scaled addition: dst[i] += src[i] * scale (residual multiplier).
__global__ void scale_add_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float scale,
    int n
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)n) {
        MANTLE_PDL_WAIT();
        dst[idx] += src[idx] * scale;
    }
    MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaScaleAddF32(
    float* dst,
    const float* src,
    float scale,
    int n,
    cudaStream_t stream
) {
    if (!dst || !src || n <= 0) return cudaErrorInvalidValue;
    return launch_1d_pdl(
        stream, static_cast<size_t>(n), scale_add_f32_kernel, dst, src, scale, n);
}

// Attention output gate: attn[row, i] *= sigmoid(gate[row, ...]).
// perHead != 0: gate has nHead values per row, one per head (LFM3).
// perHead == 0: gate has qDim values per row, one per element.
__global__ void attn_gate_scale_f32_kernel(
    float* __restrict__ attn,        // [nRows, qDim]
    const float* __restrict__ gate,  // [nRows, nHead] or [nRows, qDim]
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int nRows,
    int qDim,
    int nHead,
    int headDim,
    int perHead
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nRows * qDim;
    int valid = idx < total;
    float val = 0.0f;
    MANTLE_PDL_WAIT();
    if (valid) {
        float g;
        if (perHead) {
            // Only the per-head layout needs the row split, and a 64-bit divide
            // costs about 12% of this kernel on the 32K-element case.
            g = gate[(idx / qDim) * nHead + ((idx % qDim) / headDim)];
        } else {
            g = gate[idx];
        }
        val = attn[idx] * (1.0f / (1.0f + __expf(-g)));
        attn[idx] = val;
    }
    if (xq != nullptr) {
        size_t blk = idx >> 5;
        if (blk * 32 < total) {
            mantle_quantize_block_32(val, valid, threadIdx.x & 31, xq, xs, (int)blk);
        }
    }
    MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaAttnGateScaleQuantF32(
    float* attn,
    const float* gate,
    int8_t* xq,
    float* xs,
    int nRows,
    int qDim,
    int nHead,
    int headDim,
    int perHead,
    cudaStream_t stream
) {
    if (!attn || !gate || nRows <= 0 || qDim <= 0) return cudaErrorInvalidValue;
    if (xq && (!xs || nRows != 1)) return cudaErrorInvalidValue;
    return launch_1d_pdl(
        stream, static_cast<size_t>(nRows) * qDim, attn_gate_scale_f32_kernel,
        attn, gate, xq, xs, nRows, qDim, nHead, headDim, perHead);
}

__host__ int mantleCudaAttnGateScaleF32(
    float* attn,
    const float* gate,
    int nRows,
    int qDim,
    int nHead,
    int headDim,
    int perHead,
    cudaStream_t stream
) {
    return mantleCudaAttnGateScaleQuantF32(
        attn, gate, nullptr, nullptr, nRows, qDim, nHead, headDim, perHead, stream);
}

// Transpose [d0, d1, d2] -> [d1, d0, d2] (used to lay out batched per-layer
// inputs [N, layers, pleDim] as contiguous [layers, N, pleDim] slices).
__global__ void transpose_3d_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int d0,
    int d1,
    int d2
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)d0 * d1 * d2;
    if (idx < total) {
        size_t k = idx % d2;
        size_t tmp = idx / d2;
        size_t j = tmp % d1;
        size_t i = tmp / d1;
        MANTLE_PDL_WAIT();
        dst[(j * d0 + i) * d2 + k] = src[idx];
    }
    MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaTranspose3DF32(
    float* dst,
    const float* src,
    int d0,
    int d1,
    int d2,
    cudaStream_t stream
) {
    if (!dst || !src || d0 <= 0 || d1 <= 0 || d2 <= 0) return cudaErrorInvalidValue;
    return launch_1d_pdl(
        stream, static_cast<size_t>(d0) * d1 * d2, transpose_3d_f32_kernel,
        dst, src, d0, d1, d2);
}

} // extern "C"

