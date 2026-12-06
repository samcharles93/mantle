#include <cuda_runtime.h>

extern "C" {

// dst[r * width + w] = src[r * src_stride + src_offset + w]: one column band of
// a row-major matrix, packed contiguously.
__global__ void copy_strided_rows_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int rows,
    int width,
    long long src_stride,
    long long src_offset
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * (size_t)width;
    if (idx < total) {
        size_t row = idx / (size_t)width;
        size_t col = idx % (size_t)width;
        dst[idx] = src[(size_t)((long long)row * src_stride + src_offset) + col];
    }
}

__host__ int mantleCudaCopyStridedRowsF32(
    float* dst,
    const float* src,
    int rows,
    int width,
    long long src_stride,
    long long src_offset,
    cudaStream_t stream
) {
    if (!dst || !src || rows <= 0 || width <= 0) return cudaErrorInvalidValue;
    const int blockSize = 256;
    size_t total = (size_t)rows * (size_t)width;
    size_t gridSize = (total + blockSize - 1) / blockSize;
    copy_strided_rows_f32_kernel<<<gridSize, blockSize, 0, stream>>>(
        dst, src, rows, width, src_stride, src_offset);
    return cudaGetLastError();
}

} // extern "C"
