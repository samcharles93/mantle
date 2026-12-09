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

} // extern "C"
