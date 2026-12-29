#include "quant_batch_common.cuh"

extern "C" {

// --- Cached-int8 batched launchers ---

__host__ int mantleCudaQuantMatVecCachedBatch(
    const int8_t* q,
    const float* scales,
    const float* x,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    if (!q || !scales || !x || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchF32(CachedInt8Weights{q, scales}, x, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecCachedBatchDp4a(
    const int8_t* q,
    const float* scales,
    const float* x,
    int8_t* xq,
    float* xsc,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    if (!q || !scales || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchDp4a(CachedInt8Weights{q, scales}, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecCachedBatchMMA(
    const int8_t* q,
    const float* scales,
    const float* x,
    int8_t* xq,
    float* xsc,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    if (!q || !scales || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchMMA(CachedInt8Weights{q, scales}, q, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecCachedBatchMMAHilo(
    const int8_t* q,
    const float* scales,
    const float* x,
    int8_t* xq,
    float* xsc,
    int8_t* xq2,
    float* xsc2,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    if (!q || !scales || !x || !xq || !xsc || (xq2 == nullptr) != (xsc2 == nullptr) || !y || rows <= 0 || n <= 0 || cols <= 0 ||
        blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchMMAHilo(CachedInt8Weights{q, scales}, q, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

// --- Raw K6 batched launchers ---

__host__ int mantleCudaQuantMatVecK6Batch(
    const uint8_t* qData,
    const uint16_t* superScalesF16,
    const uint8_t* subScales,
    const float* x,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    return launchKBatchF32<K6RawWeights>(qData, superScalesF16, subScales, x, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecK6BatchDp4a(
    const uint8_t* qData,
    const uint16_t* superScalesF16,
    const uint8_t* subScales,
    const float* x,
    int8_t* xq,
    float* xsc,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    return launchKBatchDp4a<K6RawWeights>(qData, superScalesF16, subScales, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecK6BatchMMA(
    const uint8_t* qData,
    const uint16_t* superScalesF16,
    const uint8_t* subScales,
    const float* x,
    int8_t* xq,
    float* xsc,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    return launchKBatchMMA<K6RawWeights>(qData, superScalesF16, subScales, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecK6BatchMMAHilo(
    const uint8_t* qData,
    const uint16_t* superScalesF16,
    const uint8_t* subScales,
    const float* x,
    int8_t* xq,
    float* xsc,
    int8_t* xq2,
    float* xsc2,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    return launchKBatchMMAHilo<K6RawWeights>(qData, superScalesF16, subScales, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

} // extern "C"
