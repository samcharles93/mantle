#ifndef MANTLE_REDUCE_UTILS_CUH
#define MANTLE_REDUCE_UTILS_CUH

#include <cuda_runtime.h>

__device__ __forceinline__ float mantle_block_sum_f32(float val, float* warp_smem) {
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

template <typename Kernel, typename... Args>
__host__ inline cudaError_t mantle_launch_2d_f32(
    Kernel kernel,
    int n_rows,
    int cols,
    cudaStream_t stream,
    Args... args
) {
    if (n_rows <= 0 || cols <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)n_rows * (size_t)cols;
    constexpr int kBlock = 256;
    const size_t grid = (total + kBlock - 1) / kBlock;
    kernel<<<grid, kBlock, 0, stream>>>(args..., n_rows, cols);
    return cudaGetLastError();
}

#endif // MANTLE_REDUCE_UTILS_CUH
