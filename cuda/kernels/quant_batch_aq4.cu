#include "quant_batch_common.cuh"

static inline bool aq4GroupValid(int group) {
    return group >= 32 && (group & (group - 1)) == 0;
}

extern "C" {

// --- Raw AQ4 batched launchers ---

__host__ int mantleCudaQuantMatVecAq4BatchMMAHilo(
    const uint8_t* codes,
    const uint16_t* scalesF16,
    const uint16_t* biasF16,
    int group,
    int form,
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
    if (!codes || !scalesF16 || !biasF16 || !x || !xq || !xsc || !y ||
        (xq2 == nullptr) != (xsc2 == nullptr) ||
        rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0 ||
        !aq4GroupValid(group) || (form != 0 && form != 1)) {
        return cudaErrorInvalidValue;
    }
    const int groupsPerRow = (cols + group - 1) / group;
    const int groupShift = __builtin_ctz(group >> 5);
    const Aq4RawWeights W{codes, scalesF16, biasF16, groupsPerRow, groupShift, form};
    return launchBatchMMAHilo(W, codes, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

__host__ int mantleCudaQuantMatVecAq4GateUpActBatchMMA(
    const uint8_t* codesGate,
    const uint16_t* scalesGate,
    const uint16_t* biasGate,
    const uint8_t* codesUp,
    const uint16_t* scalesUp,
    const uint16_t* biasUp,
    int group,
    int form,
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
    if (!codesGate || !scalesGate || !biasGate || !codesUp || !scalesUp || !biasUp ||
        !x || !xq || !xsc || !y || (outXq == nullptr) != (outXsc == nullptr) ||
        rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0 ||
        !aq4GroupValid(group) || (form != 0 && form != 1)) {
        return cudaErrorInvalidValue;
    }
    const int groupsPerRow = (cols + group - 1) / group;
    const int groupShift = __builtin_ctz(group >> 5);
    const Aq4RawWeights Wg{codesGate, scalesGate, biasGate, groupsPerRow, groupShift, form};
    const Aq4RawWeights Wu{codesUp, scalesUp, biasUp, groupsPerRow, groupShift, form};
    const int savedReuse = mantle_qb_peek_reuse_quantised();
    const int e = launchBatchGateUpActMMA(
        Wg, Wu, codesGate, codesUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
    if (e != cudaErrorNotSupported) return e;
    mantle_qb_set_reuse_quantised(savedReuse);
    return launchBatchGateUpActMMAHilo(
        Wg, Wu, codesGate, codesUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
}

} // extern "C"
