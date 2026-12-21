#include <cuda_runtime.h>
#include <stddef.h>

extern "C" int mantle_memcpy_batch_async(
    void* const* dsts,
    const void* const* srcs,
    const size_t* sizes,
    size_t count,
    int is_h2d,
    cudaStream_t stream
) {
    if (count == 0) {
        return 0;
    }

    const enum cudaMemcpyKind kind =
        is_h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    cudaMemcpyAttributes attr = {};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr.flags = cudaMemcpyFlagDefault;
    size_t attr_idx = 0;
    cudaError_t err = cudaMemcpyBatchAsync(
        dsts, srcs, sizes, count, &attr, &attr_idx, 1, stream
    );
    if (err != cudaErrorNotSupported) {
        return static_cast<int>(err);
    }
    (void)cudaGetLastError();
#endif

    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        cudaError_t err = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], kind, stream);
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
    }
    return 0;
}
