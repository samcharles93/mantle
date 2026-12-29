#include "quant_batch_common.cuh"

int mantle_qb_nq4_batch(
    const uint8_t* qData,
    const uint16_t* scalesBf16,
    int groupsPerRow,
    int groupShift,
    const float* x,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    return launchBatchF32(
        Nq4RawWeights{qData, scalesBf16, groupsPerRow, groupShift},
        x, y, rows, n, cols, blocksPerRow, stream);
}

int mantle_qb_nq4_batch_mma_hilo(
    const uint8_t* qData,
    const uint16_t* scalesBf16,
    int groupsPerRow,
    int groupShift,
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
        Nq4RawWeights{qData, scalesBf16, groupsPerRow, groupShift},
        qData, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

int mantle_qb_nq4_gate_up_act_batch_mma(
    const uint8_t* qGate,
    const uint16_t* scalesGate,
    const uint8_t* qUp,
    const uint16_t* scalesUp,
    int groupsPerRow,
    int groupShift,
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
    return launchBatchGateUpActMMA(
        Nq4RawWeights{qGate, scalesGate, groupsPerRow, groupShift},
        Nq4RawWeights{qUp, scalesUp, groupsPerRow, groupShift},
        qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
}
