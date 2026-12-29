#include "quant_batch_common.cuh"

// Non-template activation quantizers, shared thread-local profiler/reuse state,
// MMA capability check, and host-side table format dispatchers. Per-format
// template instantiations live in quant_batch_{aq4,k4,q4,cached_k6,nq4,tq,tc2,tc3,q8table}.cu
// so each model only lazy-loads the quant formats it uses.

// Quantizes x [n, cols] to int8 per 32-element block with an f32 scale per
// block (maxAbs/127), producing xq [n, cols] and xsc [n, blocksPerRow].
// One warp handles one 32-element block so reads and writes coalesce.
__global__ void quantize_x_blocks_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xsc,
    int n,
    int cols,
    int blocksPerRow
) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int warpInCta = threadIdx.x >> 5;
    const int warpsPerCta = blockDim.x >> 5;
    const size_t bStride = static_cast<size_t>(gridDim.y) * warpsPerCta;
    for (size_t b = static_cast<size_t>(blockIdx.y) * warpsPerCta + warpInCta;
         b < static_cast<size_t>(blocksPerRow); b += bStride) {
        const size_t idx = static_cast<size_t>(row) * blocksPerRow + b;
        const size_t base = static_cast<size_t>(row) * cols + b * 32;
        const int len = static_cast<int>(
            min(static_cast<size_t>(32), static_cast<size_t>(cols) - b * 32));
        const float v = (lane < len) ? x[base + lane] : 0.0f;
        const float maxAbs = qb_warp_max_abs(fabsf(v));
        const float scale = maxAbs / 127.0f;
        if (lane == 0) {
            xsc[idx] = scale;
        }
        if (lane < len) {
            float qf = (scale > 0.0f) ? (v / scale) : 0.0f;
            qf = fminf(fmaxf(qf, -127.0f), 127.0f);
            xq[base + lane] = static_cast<int8_t>(__float2int_rn(qf));
        }
    }
}

// quantize_x_blocks_kernel over a flat run of whole 32-value blocks (cols a
// multiple of 32, so rows are contiguous): eight lanes own one block through
// 16-byte loads and a 4-byte store each, four blocks per warp. The arithmetic
// per value is the same, so the codes and scales are bit-identical.
__global__ void quantize_x_flat_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xsc,
    size_t nBlocks
) {
    const size_t warp = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const size_t blk = warp * 4 + (lane >> 3);
    const int sub = lane & 7;
    const bool valid = blk < nBlocks;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (valid) v = __ldg(reinterpret_cast<const float4*>(x) + blk * 8 + sub);
    float maxAbs = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) maxAbs = fmaxf(maxAbs, __shfl_xor_sync(0xffffffffu, maxAbs, o));
    if (!valid) return;
    const float scale = maxAbs / 127.0f;
    auto code = [&](float f) -> uint32_t {
        float qf = (scale > 0.0f) ? (f / scale) : 0.0f;
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        return static_cast<uint32_t>(__float2int_rn(qf)) & 0xFFu;
    };
    reinterpret_cast<uint32_t*>(xq)[blk * 8 + sub] =
        code(v.x) | (code(v.y) << 8) | (code(v.z) << 16) | (code(v.w) << 24);
    if (sub == 0) xsc[blk] = scale;
}

// Two-term variant of quantize_x_blocks_kernel: each activation value is split
// into x = s1*q1 + s2*q2 with q1 and q2 int8 and both scales f32 per
// 32-element block.
__global__ void quantize_x_blocks_hi_lo_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xsc,
    int8_t* __restrict__ xq2,
    float* __restrict__ xsc2,
    int n,
    int cols,
    int blocksPerRow
) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int warpInCta = threadIdx.x >> 5;
    const int warpsPerCta = blockDim.x >> 5;
    const size_t bStride = static_cast<size_t>(gridDim.y) * warpsPerCta;
    for (size_t b = static_cast<size_t>(blockIdx.y) * warpsPerCta + warpInCta;
         b < static_cast<size_t>(blocksPerRow); b += bStride) {
        const size_t idx = static_cast<size_t>(row) * blocksPerRow + b;
        const size_t base = static_cast<size_t>(row) * cols + b * 32;
        const int len = static_cast<int>(
            min(static_cast<size_t>(32), static_cast<size_t>(cols) - b * 32));
        const float v = (lane < len) ? x[base + lane] : 0.0f;
        const float maxAbs = qb_warp_max_abs(fabsf(v));
        const float scale1 = maxAbs / 127.0f;
        int q1 = 0;
        if (lane < len && scale1 > 0.0f) {
            const float s = fminf(fmaxf(v / scale1, -127.0f), 127.0f);
            q1 = __float2int_rn(s);
        }
        const float r = (lane < len) ? (v - scale1 * static_cast<float>(q1)) : 0.0f;
        const float maxRes = qb_warp_max_abs(fabsf(r));
        const float scale2 = maxRes / 127.0f;
        int q2 = 0;
        if (lane < len && scale2 > 0.0f) {
            const float s = fminf(fmaxf(r / scale2, -127.0f), 127.0f);
            q2 = __float2int_rn(s);
        }
        if (lane == 0) {
            xsc[idx] = scale1;
            xsc2[idx] = scale2;
        }
        if (lane < len) {
            xq[base + lane] = static_cast<int8_t>(q1);
            xq2[base + lane] = static_cast<int8_t>(q2);
        }
    }
}

// Block-64 RHT + single-term / two-term activation quantizers for `tc2`/`tc3`
// tensor-core batches. Each warp transforms one 64-element chunk in registers.
__device__ __forceinline__ void qb_quantize_lane_block(
    float v,
    int len,
    int lane,
    size_t idx,
    size_t base,
    int8_t* __restrict__ xq,
    float* __restrict__ xsc,
    int8_t* __restrict__ xq2,
    float* __restrict__ xsc2
) {
    const float maxAbs = qb_warp_max_abs(fabsf(lane < len ? v : 0.0f));
    const float scale1 = maxAbs / 127.0f;
    int q1 = 0;
    if (lane < len && scale1 > 0.0f) {
        const float s = fminf(fmaxf(v / scale1, -127.0f), 127.0f);
        q1 = __float2int_rn(s);
    }
    if (lane == 0) {
        xsc[idx] = scale1;
    }
    if (lane < len) {
        xq[base + lane] = static_cast<int8_t>(q1);
    }
    if (xq2 != nullptr) {
        const float r = (lane < len) ? (v - scale1 * static_cast<float>(q1)) : 0.0f;
        const float maxRes = qb_warp_max_abs(fabsf(r));
        const float scale2 = maxRes / 127.0f;
        int q2 = 0;
        if (lane < len && scale2 > 0.0f) {
            const float s = fminf(fmaxf(r / scale2, -127.0f), 127.0f);
            q2 = __float2int_rn(s);
        }
        if (lane == 0) {
            xsc2[idx] = scale2;
        }
        if (lane < len) {
            xq2[base + lane] = static_cast<int8_t>(q2);
        }
    }
}

__global__ void quantize_x_blocks_rht64_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xsc,
    int8_t* __restrict__ xq2,
    float* __restrict__ xsc2,
    int n,
    int cols,
    int blocksPerRow
) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int warpInCta = threadIdx.x >> 5;
    const int warpsPerCta = blockDim.x >> 5;
    const size_t blocks64 = static_cast<size_t>((blocksPerRow + 1) >> 1);
    const size_t bStride = static_cast<size_t>(gridDim.y) * warpsPerCta;
    for (size_t b64 = static_cast<size_t>(blockIdx.y) * warpsPerCta + warpInCta;
         b64 < blocks64; b64 += bStride) {
        const size_t b0 = b64 << 1;
        const size_t b1 = b0 + 1;
        const size_t base0 = static_cast<size_t>(row) * cols + b0 * 32;
        const int len0 = static_cast<int>(min(static_cast<size_t>(32), static_cast<size_t>(cols) - b0 * 32));
        const bool has1 = b1 < static_cast<size_t>(blocksPerRow);
        const size_t base1 = static_cast<size_t>(row) * cols + b1 * 32;
        const int len1 = has1 ? static_cast<int>(min(static_cast<size_t>(32), static_cast<size_t>(cols) - b1 * 32)) : 0;
        float v0 = (lane < len0) ? x[base0 + lane] : 0.0f;
        float v1 = (lane < len1) ? x[base1 + lane] : 0.0f;
        if (b0 * 32 + 64 <= static_cast<size_t>(cols)) {
            rht64_warp_forward(v0, v1, lane);
        }
        qb_quantize_lane_block(v0, len0, lane, static_cast<size_t>(row) * blocksPerRow + b0, base0, xq, xsc, xq2, xsc2);
        if (has1) {
            qb_quantize_lane_block(v1, len1, lane, static_cast<size_t>(row) * blocksPerRow + b1, base1, xq, xsc, xq2, xsc2);
        }
    }
}

static dim3 makeQuantizeGrid(int n, int blocksPerRow, int& qThreads) {
    const int warps = min(4, max(1, blocksPerRow));
    qThreads = warps * 32;
    const size_t bTiles = (static_cast<size_t>(blocksPerRow) + warps - 1) / warps;
    const unsigned gridY = static_cast<unsigned>(bTiles > 65535 ? 65535 : bTiles);
    return dim3(static_cast<unsigned>(n), gridY);
}

// A profiler arms one event around a batched projection. The first launcher
// that quantises its activations records it between the quantise kernel and the
// GEMM, which splits the two in the stream's timeline. A launcher that has no
// quantise step leaves it untaken. Disabled, this is one thread-local load.
static thread_local cudaEvent_t g_profileSplit = nullptr;
static thread_local int g_profileSplitTaken = 0;

// The next single-launch tensor-core batch finds its activations already
// quantised in the buffers it is given, because the previous projection of the
// same input left them there, and skips the quantise kernel. Consumed by that
// launch.
static thread_local int g_reuseQuantised = 0;

void mantle_qb_record_profile_split(cudaStream_t stream) {
    if (g_profileSplit != nullptr) {
        cudaEventRecord(g_profileSplit, stream);
        g_profileSplit = nullptr;
        g_profileSplitTaken = 1;
    }
}

int mantle_qb_take_reuse_quantised() {
    const int val = g_reuseQuantised;
    g_reuseQuantised = 0;
    return val;
}

int mantle_qb_peek_reuse_quantised() {
    return g_reuseQuantised;
}

void mantle_qb_set_reuse_quantised(int val) {
    g_reuseQuantised = val;
}

cudaError_t mantle_qb_quantize_x(
    const float* x,
    int8_t* xq,
    float* xsc,
    int8_t* xq2,
    float* xsc2,
    int n,
    int cols,
    int blocksPerRow,
    bool wantsRht64,
    bool reuse,
    bool splitHiLo,
    bool forceBlocks,
    cudaStream_t stream
) {
    if (reuse) {
        return cudaSuccess;
    }
    int qThreads = 0;
    if (wantsRht64) {
        const dim3 qGrid64 = makeQuantizeGrid(n, (blocksPerRow + 1) >> 1, qThreads);
        quantize_x_blocks_rht64_kernel<<<qGrid64, qThreads, 0, stream>>>(
            x, xq, xsc, xq2, xsc2, n, cols, blocksPerRow);
    } else if (splitHiLo) {
        const dim3 qGrid = makeQuantizeGrid(n, blocksPerRow, qThreads);
        quantize_x_blocks_hi_lo_kernel<<<qGrid, qThreads, 0, stream>>>(
            x, xq, xsc, xq2, xsc2, n, cols, blocksPerRow);
    } else if (forceBlocks || (reinterpret_cast<uintptr_t>(x) & 15) != 0) {
        const dim3 qGrid = makeQuantizeGrid(n, blocksPerRow, qThreads);
        quantize_x_blocks_kernel<<<qGrid, qThreads, 0, stream>>>(x, xq, xsc, n, cols, blocksPerRow);
    } else {
        // cols is a whole number of blocks here, so the rows form one flat run.
        const size_t nBlocks = static_cast<size_t>(n) * blocksPerRow;
        const size_t warps = (nBlocks + 3) / 4;
        constexpr int kThreads = 256;
        const size_t ctas = (warps * 32 + kThreads - 1) / kThreads;
        quantize_x_flat_kernel<<<static_cast<unsigned>(ctas), kThreads, 0, stream>>>(x, xq, xsc, nBlocks);
    }
    return cudaGetLastError();
}

// --- Raw level-table argument validation ---
//
// `format` is TABLE_NQ4, TABLE_TQ, TABLE_TC2, TABLE_TC3, or TABLE_Q8 and `group`
// its scale group in columns. nq4/tc2/q8 block data must be 16-byte aligned;
// tc3 8-byte aligned; tq super-blocks 4-byte aligned.
static bool tableBatchArgsValid(
    const uint8_t* qData,
    const uint16_t* scales,
    int format,
    int group,
    int rows,
    int n,
    int cols,
    int blocksPerRow
) {
    const uintptr_t align = (format == TABLE_TQ) ? 3 : ((format == TABLE_TC3) ? 7 : 15);
    return qData && scales && table_group_valid(format, group) && rows > 0 && n > 0 && cols > 0 &&
           blocksPerRow > 0 && (reinterpret_cast<uintptr_t>(qData) & align) == 0;
}

extern "C" {

__host__ void mantleCudaQuantReuseNext(void) {
    g_reuseQuantised = 1;
}

__host__ void mantleCudaProfileArmSplit(cudaEvent_t event) {
    g_profileSplit = event;
    g_profileSplitTaken = 0;
}

// Returns 1 when a launch recorded the armed event since it was armed.
__host__ int mantleCudaProfileDisarmSplit(void) {
    g_profileSplit = nullptr;
    return g_profileSplitTaken;
}

// mantleCudaQuantBatchMMASupported reports whether the current device runs the
// tensor-core kernel (compute capability 8.0 or later).
__host__ int mantleCudaQuantBatchMMASupported(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return major >= 8 ? 1 : 0;
}

__host__ int mantleCudaQuantMatVecTableBatch(
    const uint8_t* qData,
    const uint16_t* scalesBf16,
    int format,
    int group,
    const float* x,
    float* y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    cudaStream_t stream
) {
    if (!x || !y || !tableBatchArgsValid(qData, scalesBf16, format, group, rows, n, cols, blocksPerRow)) {
        return cudaErrorInvalidValue;
    }
    const int groupsPerRow = (cols + group - 1) / group;
    const int groupShift = __builtin_ctz(group >> 5);
    switch (format) {
        case TABLE_TQ:
            return mantle_qb_tq_batch(
                qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 7) >> 3,
                x, y, rows, n, cols, blocksPerRow, stream);
        case TABLE_TC2:
            return mantle_qb_tc2_batch(
                qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1,
                x, y, rows, n, cols, blocksPerRow, stream);
        case TABLE_TC3:
            return mantle_qb_tc3_batch(
                qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1,
                x, y, rows, n, cols, blocksPerRow, stream);
        case TABLE_Q8:
            return mantle_qb_q8table_batch(
                qData, scalesBf16, x, y, rows, n, cols, blocksPerRow, stream);
        default:
            return mantle_qb_nq4_batch(
                qData, scalesBf16, groupsPerRow, groupShift, x, y, rows, n, cols, blocksPerRow, stream);
    }
}

__host__ int mantleCudaQuantMatVecTableBatchMMAHilo(
    const uint8_t* qData,
    const uint16_t* scalesBf16,
    int format,
    int group,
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
    if (!x || !xq || !xsc || (xq2 == nullptr) != (xsc2 == nullptr) || !y ||
        !tableBatchArgsValid(qData, scalesBf16, format, group, rows, n, cols, blocksPerRow)) {
        return cudaErrorInvalidValue;
    }
    const int groupsPerRow = (cols + group - 1) / group;
    const int groupShift = __builtin_ctz(group >> 5);
    switch (format) {
        case TABLE_TQ:
            return mantle_qb_tq_batch_mma_hilo(
                qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 7) >> 3,
                x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
        case TABLE_TC2:
            return mantle_qb_tc2_batch_mma_hilo(
                qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1,
                x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
        case TABLE_TC3:
            return mantle_qb_tc3_batch_mma_hilo(
                qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1,
                x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
        case TABLE_Q8:
            return mantle_qb_q8table_batch_mma_hilo(
                qData, scalesBf16, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
        default:
            return mantle_qb_nq4_batch_mma_hilo(
                qData, scalesBf16, groupsPerRow, groupShift, x, xq, xsc, xq2, xsc2, y,
                rows, n, cols, blocksPerRow, stream);
    }
}

__host__ int mantleCudaQuantMatVecTableGateUpActBatchMMA(
    const uint8_t* qGate,
    const uint16_t* scalesGate,
    const uint8_t* qUp,
    const uint16_t* scalesUp,
    int format,
    int group,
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
    if (!x || !xq || !xsc || !y || (outXq == nullptr) != (outXsc == nullptr) ||
        !tableBatchArgsValid(qGate, scalesGate, format, group, rows, n, cols, blocksPerRow) ||
        !tableBatchArgsValid(qUp, scalesUp, format, group, rows, n, cols, blocksPerRow)) {
        return cudaErrorInvalidValue;
    }
    const int groupsPerRow = (cols + group - 1) / group;
    const int groupShift = __builtin_ctz(group >> 5);
    switch (format) {
        case TABLE_NQ4:
            return mantle_qb_nq4_gate_up_act_batch_mma(
                qGate, scalesGate, qUp, scalesUp, groupsPerRow, groupShift,
                x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
        case TABLE_TC2:
            return mantle_qb_tc2_gate_up_act_batch_mma(
                qGate, scalesGate, qUp, scalesUp, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1,
                x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
        case TABLE_TC3:
            return mantle_qb_tc3_gate_up_act_batch_mma(
                qGate, scalesGate, qUp, scalesUp, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1,
                x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
        case TABLE_TQ:
            return mantle_qb_tq_gate_up_act_batch_mma(
                qGate, scalesGate, qUp, scalesUp, groupsPerRow, groupShift, (blocksPerRow + 7) >> 3,
                x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
        default:
            return cudaErrorNotSupported;
    }
}

} // extern "C"
