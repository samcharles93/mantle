#include "quant_batch_common.cuh"

int mantle_qb_tc2_batch(
    const uint8_t* qData,
    const uint16_t* scalesBf16,
    int groupsPerRow,
    int groupShift,
    int blocks64PerRow,
    const float* x,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    return launchBatchF32(
        TcRawWeights<2>{qData, scalesBf16, groupsPerRow, groupShift, blocks64PerRow},
        x, y, rows, n, cols, blocksPerRow, stream);
}

int mantle_qb_tc2_batch_mma_hilo(
    const uint8_t* qData,
    const uint16_t* scalesBf16,
    int groupsPerRow,
    int groupShift,
    int blocks64PerRow,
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
        TcRawWeights<2>{qData, scalesBf16, groupsPerRow, groupShift, blocks64PerRow},
        qData, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

int mantle_qb_tc2_gate_up_act_batch_mma(
    const uint8_t* qGate,
    const uint16_t* scalesGate,
    const uint8_t* qUp,
    const uint16_t* scalesUp,
    int groupsPerRow,
    int groupShift,
    int blocks64PerRow,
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
    return launchBatchGateUpActMMAHilo(
        TcRawWeights<2>{qGate, scalesGate, groupsPerRow, groupShift, blocks64PerRow},
        TcRawWeights<2>{qUp, scalesUp, groupsPerRow, groupShift, blocks64PerRow},
        qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
}
