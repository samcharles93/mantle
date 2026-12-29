#include "quant_batch_common.cuh"

int mantle_qb_q8table_batch(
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
    return launchBatchF32(
        Q8TableRawWeights{qData, scalesF16},
        x, y, rows, n, cols, blocksPerRow, stream);
}

int mantle_qb_q8table_batch_mma_hilo(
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
    return launchBatchMMAHilo(
        Q8TableRawWeights{qData, scalesF16},
        qData, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}
