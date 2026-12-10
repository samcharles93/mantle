#pragma once

#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ int qb_swizzle_64(int r, int col) {
    return col ^ ((r & 6) << 3);
}

__device__ __forceinline__ void qb_ldmatrix_x4(unsigned dst[4], const void* smemPtr) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smemPtr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_cp_async16(void* smem, const void* gmem, bool valid) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    int size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

__device__ __forceinline__ void mma_cp_async4(void* smem, const void* gmem, bool valid) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    int size = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

__device__ __forceinline__ void mma_cp_async16_s(unsigned s, const void* gmem, bool valid) {
    const int size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

__device__ __forceinline__ void mma_cp_async4_s(unsigned s, const void* gmem, bool valid) {
    const int size = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}
#endif
