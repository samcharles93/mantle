#pragma once

#include <cuda_runtime.h>
#include <utility>

__device__ __forceinline__ void mantle_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void mantle_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

#define MANTLE_PDL_TRIGGER() mantle_pdl_trigger()
#define MANTLE_PDL_WAIT() mantle_pdl_wait()

template <int MinMajor>
inline bool mantle_device_cc_at_least() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        int major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cached = (major >= MinMajor) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

inline bool mantle_pdl_enabled() {
    return mantle_device_cc_at_least<9>();
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t mantle_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args
) {
    if (!mantle_pdl_enabled()) {
        kernel<<<grid, block, smem, stream>>>(std::forward<ActTypes>(args)...);
        return cudaGetLastError();
    }

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
}
