#include "quant_batch_common.cuh"

extern "C" {

// --- Raw K4 batched launchers ---

__host__ int mantleCudaQuantMatVecK4Batch(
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
    return launchKBatchF32<K4RawWeights>(qData, superScalesF16, subScales, x, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecK4BatchDp4a(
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
    return launchKBatchDp4a<K4RawWeights>(qData, superScalesF16, subScales, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecK4BatchMMA(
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
    return launchKBatchMMA<K4RawWeights>(qData, superScalesF16, subScales, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecK4BatchMMAHilo(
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
    return launchKBatchMMAHilo<K4RawWeights>(qData, superScalesF16, subScales, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecK4GateUpActBatchMMA(
    const uint8_t* qGate,
    const uint16_t* superGate,
    const uint8_t* subGate,
    const uint8_t* qUp,
    const uint16_t* superUp,
    const uint8_t* subUp,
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
    if (!qGate || !superGate || !subGate || !qUp || !superUp || !subUp || !x || !xq || !xsc || !y ||
        (outXq == nullptr) != (outXsc == nullptr) ||
        rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    const int sb = (blocksPerRow + 7) / 8;
    const K4RawWeights Wg{qGate, superGate, subGate, sb};
    const K4RawWeights Wu{qUp, superUp, subUp, sb};
    return launchBatchGateUpActMMA(Wg, Wu, qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
}

} // extern "C"
