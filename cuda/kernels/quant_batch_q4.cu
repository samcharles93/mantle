#include "quant_batch_common.cuh"

extern "C" {

// --- Raw Q4 batched launchers ---

__host__ int mantleCudaQuantMatVecQ4Batch(
    const uint8_t* qData,
    const uint16_t* scalesF16,
    const float* x,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    if (!qData || !scalesF16 || !x || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchF32(Q4RawWeights{qData, scalesF16}, x, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecQ4BatchDp4a(
    const uint8_t* qData,
    const uint16_t* scalesF16,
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
    if (!qData || !scalesF16 || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchDp4a(Q4RawWeights{qData, scalesF16}, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecQ4BatchMMA(
    const uint8_t* qData,
    const uint16_t* scalesF16,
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
    if (!qData || !scalesF16 || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchMMA(Q4RawWeights{qData, scalesF16}, qData, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecQ4BatchMMAHilo(
    const uint8_t* qData,
    const uint16_t* scalesF16,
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
    if (!qData || !scalesF16 || !x || !xq || !xsc || (xq2 == nullptr) != (xsc2 == nullptr) || !y ||
        rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchMMAHilo(Q4RawWeights{qData, scalesF16}, qData, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecQ4GateUpActBatchMMA(
    const uint8_t* qGate,
    const uint16_t* scalesGate,
    const uint8_t* qUp,
    const uint16_t* scalesUp,
    const float* x,
    int8_t* xq,
    float* xsc,
    float* y,
    int8_t* outXq,
    float* outXsc,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    int act,
    cudaStream_t stream
) {
    if (!qGate || !scalesGate || !qUp || !scalesUp || !x || !xq || !xsc || !y ||
        (outXq == nullptr) != (outXsc == nullptr) ||
        rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchGateUpActMMA(Q4RawWeights{qGate, scalesGate}, Q4RawWeights{qUp, scalesUp},
                                   qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
}

} // extern "C"
