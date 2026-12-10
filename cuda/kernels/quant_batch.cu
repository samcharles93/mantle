#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include "table_format.h"

// Batched quantized matvec (GEMM) kernels supporting three on-device weight
// layouts:
//   - CachedInt8Weights (quantMatFormatCachedInt8): q holds totalBlocks*32
//     int8 values, scales one f32 per 32-element block.
//   - K4RawWeights (quantMatFormatK4Raw): packed 4-bit two's-complement nibbles
//     (16 bytes per 32-element block) + f16 super-scales (1 per 8 blocks) +
//     6-bit sub-scales (u6 / 32.0f).
//   - Q4RawWeights (quantMatFormatQ4Raw): packed 4-bit two's-complement nibbles
//     (16 bytes per 32-element block) + f16 block scales.
//   - Nq4RawWeights (nq4): 16-byte blocks of 4-bit indices into the nq4 level
//     table + one bf16 scale per group of 32, 64 or 128 columns.
//   - TqRawWeights (tq): 52-byte super-blocks of 256 base-3 digits + one bf16
//     scale per group of 64, 128 or 256 columns.
//
// All five layouts unpack into identical int8 weight tiles and f32 per-block
// scales in shared memory, so every kernel (f32 activations, single-term dp4a,
// single-term sm_80+ MMA, and two-term 14-bit hi/lo sm_80+ MMA) produces
// bit-identical results across raw K4/Q4 and cached-int8 without allocating a
// second cached-int8 weight copy in VRAM.

#define TILE_R 32
#define TILE_N 16
#define CHUNK 256
#define CHUNKS_PER_BLOCK (CHUNK / 32)

#define MMA_BM 64
#define MMA_BN 64
#define MMA_BK 128
#define MMA_KB (MMA_BK / 32)
#define MMA_LDS (MMA_BK + 16) // 144-byte rows: fragment loads hit 32 distinct banks
#define MMA_THREADS 128

#define MMA_HL_BM 64
#define MMA_HL_BN 64
#define MMA_Q8_BN 128 // the single-term kernel carries no residual tile, so it fits a wider one
#define MMA_Q8_ONE_TILE_ROWS 192
#define MMA_HL_BK 64
#define MMA_HL_KB (MMA_HL_BK / 32)
#define MMA_HL_LDS MMA_HL_BK
#define MMA_HL_THREADS 128

struct CachedInt8Weights {
    const int8_t* q;
    const float* scales;
};

struct K4RawWeights {
    const uint8_t* q;
    const uint16_t* superScales;
    const uint8_t* subScales;
    int superBlocksPerRow;
};

struct Q4RawWeights {
    const uint8_t* q;
    const uint16_t* scalesF16;
};

struct Nq4RawWeights {
    const uint8_t* q;
    const uint16_t* scalesBf16;
    int groupsPerRow;
    int groupShift; // log2(group / 32): blocks per scale group
};

struct TqRawWeights {
    const uint8_t* q;
    const uint16_t* scalesBf16;
    int groupsPerRow;
    int groupShift; // log2(group / 32): blocks per scale group
    int supersPerRow;
};

__device__ __forceinline__ float qb_f16_to_f32(uint16_t raw) {
    return __half2float(__ushort_as_half(raw));
}

// Unpacks 4 packed bytes (8 two's-complement 4-bit nibbles, low nibble first)
// into 8 signed int8 values in two uint32_t words.
// For any nibble n in [0..15], u = n ^ 8 is in [0..15], and ((u + 0x78) ^ 0x80)
// yields the exact signed int8 in [-8..+7] with zero cross-byte carries.
__device__ __forceinline__ void qb_unpack_s4x8_to_s8x8(uint32_t w, uint32_t& out0, uint32_t& out1) {
    const uint32_t u = w ^ 0x88888888u;
    const uint32_t e = u & 0x0F0F0F0Fu;
    const uint32_t o = (u >> 4) & 0x0F0F0F0Fu;
    const uint32_t p0 = __byte_perm(e, o, 0x5140);
    const uint32_t p1 = __byte_perm(e, o, 0x7362);
    out0 = (p0 + 0x78787878u) ^ 0x80808080u;
    out1 = (p1 + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ int qb_swizzle_64(int r, int col) {
    return col ^ ((r & 6) << 3);
}

__device__ __forceinline__ void qb_unpack_block4_levels(const uint4& qv, uint4& lo, uint4& hi) {
    qb_unpack_s4x8_to_s8x8(qv.x, lo.x, lo.y);
    qb_unpack_s4x8_to_s8x8(qv.y, lo.z, lo.w);
    qb_unpack_s4x8_to_s8x8(qv.z, hi.x, hi.y);
    qb_unpack_s4x8_to_s8x8(qv.w, hi.z, hi.w);
}

__device__ __forceinline__ void qb_unpack_block4_pair(const uint8_t* __restrict__ src16, uint4& lo, uint4& hi) {
    uint4 qv;
    if ((((uintptr_t)src16) & 15) == 0) {
        qv = *reinterpret_cast<const uint4*>(src16);
    } else {
        auto loadU32 = [&](int off) -> uint32_t {
            return ((uint32_t)__ldg(src16 + off + 0)) |
                   ((uint32_t)__ldg(src16 + off + 1) << 8) |
                   ((uint32_t)__ldg(src16 + off + 2) << 16) |
                   ((uint32_t)__ldg(src16 + off + 3) << 24);
        };
        qv = make_uint4(loadU32(0), loadU32(4), loadU32(8), loadU32(12));
    }
    qb_unpack_block4_levels(qv, lo, hi);
}

__device__ __forceinline__ void qb_unpack_nq4_levels(const uint4& qv, uint4& lo, uint4& hi) {
    nq4_levels8(qv.x, lo.x, lo.y);
    nq4_levels8(qv.y, lo.z, lo.w);
    nq4_levels8(qv.z, hi.x, hi.y);
    nq4_levels8(qv.w, hi.z, hi.w);
}

__device__ __forceinline__ void qb_unpack_nq4_pair(const uint8_t* __restrict__ src16, uint4& lo, uint4& hi) {
    qb_unpack_nq4_levels(*reinterpret_cast<const uint4*>(src16), lo, hi);
}

template <typename TableW>
__device__ __forceinline__ float qb_group_scale(const TableW& W, size_t row, int gb) {
    return table_bf16_to_f32(__ldg(W.scalesBf16 + row * W.groupsPerRow + (gb >> W.groupShift)));
}

__device__ __forceinline__ void qb_ldmatrix_x4(unsigned dst[4], const void* smemPtr) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smemPtr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

__device__ __forceinline__ void load_w_tile(
    const CachedInt8Weights& W,
    int8_t wsh[TILE_R][CHUNK + 16],
    float wsc[TILE_R][CHUNKS_PER_BLOCK + 1],
    int tid,
    int mBase,
    int cBase,
    int cLen,
    int rows,
    int blocksPerRow
) {
    for (int idx = tid; idx < TILE_R * cLen; idx += blockDim.x) {
        const int lrl = idx / cLen;
        const int c = idx % cLen;
        const int rr = mBase + lrl;
        wsh[lrl][c] = (rr < rows) ? W.q[(size_t)rr * blocksPerRow * 32 + (size_t)(cBase + c)] : (int8_t)0;
    }
    for (int idx = tid; idx < TILE_R * CHUNKS_PER_BLOCK; idx += blockDim.x) {
        const int lrl = idx / CHUNKS_PER_BLOCK;
        const int b = idx % CHUNKS_PER_BLOCK;
        const int rr = mBase + lrl;
        const int gb = (cBase + b * 32) / 32;
        wsc[lrl][b] = (rr < rows && gb < blocksPerRow) ? W.scales[(size_t)rr * blocksPerRow + gb] : 0.0f;
    }
}

// The raw packed formats. `qb_fetch_block` reads block `gb` of row `row`: it
// returns false for a block that contributes nothing (zero scale), and
// otherwise its f32 scale and its 32 int8 levels in `lo` (elements 0..15) and
// `hi` (16..31). The tile loaders below are shared by all of them.
template <typename W>
constexpr bool kRawPacked = false;
template <>
constexpr bool kRawPacked<K4RawWeights> = true;
template <>
constexpr bool kRawPacked<Q4RawWeights> = true;
template <>
constexpr bool kRawPacked<Nq4RawWeights> = true;
template <>
constexpr bool kRawPacked<TqRawWeights> = true;

__device__ __forceinline__ bool qb_fetch_block(const K4RawWeights& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const uint8_t u6 = __ldg(W.subScales + blk) & 0x3Fu;
    const float super = qb_f16_to_f32(__ldg(W.superScales + (size_t)row * W.superBlocksPerRow + (gb >> 3)));
    if (super == 0.0f || u6 == 0) return false;
    scale = super * (static_cast<float>(u6) * (1.0f / 32.0f));
    qb_unpack_block4_pair(W.q + blk * 16, lo, hi);
    return true;
}

__device__ __forceinline__ bool qb_fetch_block(const Q4RawWeights& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const float sc = qb_f16_to_f32(__ldg(W.scalesF16 + blk));
    if (sc == 0.0f) return false;
    scale = sc;
    qb_unpack_block4_pair(W.q + blk * 16, lo, hi);
    return true;
}

__device__ __forceinline__ bool qb_fetch_block(const Nq4RawWeights& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    scale = qb_group_scale(W, row, gb);
    qb_unpack_nq4_pair(W.q + ((size_t)row * blocksPerRow + gb) * 16, lo, hi);
    return true;
}

__device__ __forceinline__ bool qb_fetch_block(const TqRawWeights& W, int row, int gb, int, float& scale, uint4& lo, uint4& hi) {
    scale = qb_group_scale(W, row, gb);
    const uint8_t* super = W.q + ((size_t)row * W.supersPerRow + (gb >> 3)) * TQ_SUPER_BYTES;
    lo = tq_weights16(super, (gb & 7) << 1);
    hi = tq_weights16(super, ((gb & 7) << 1) | 1);
    return true;
}

// `qb_fetch_block` in two halves, so a tile loader can issue the global loads
// for the next k-tile before the current one is multiplied and unpack them
// afterwards: `qb_raw_load` only reads memory, `qb_raw_finish` does the
// arithmetic on what it read.
struct QbRawBlock {
    uint4 a;
    uint4 b;
    uint32_t meta;
};

__device__ __forceinline__ QbRawBlock qb_raw_load(const K4RawWeights& W, int row, int gb, int blocksPerRow) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    QbRawBlock r;
    r.a = __ldg(reinterpret_cast<const uint4*>(W.q + blk * 16));
    r.b = make_uint4(0, 0, 0, 0);
    r.meta = (uint32_t)(__ldg(W.subScales + blk) & 0x3Fu) |
             ((uint32_t)__ldg(W.superScales + (size_t)row * W.superBlocksPerRow + (gb >> 3)) << 8);
    return r;
}

__device__ __forceinline__ bool qb_raw_finish(const K4RawWeights&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    const uint32_t u6 = r.meta & 0xFFu;
    const float super = qb_f16_to_f32((uint16_t)(r.meta >> 8));
    if (super == 0.0f || u6 == 0) return false;
    scale = super * (static_cast<float>(u6) * (1.0f / 32.0f));
    qb_unpack_block4_levels(r.a, lo, hi);
    return true;
}

__device__ __forceinline__ QbRawBlock qb_raw_load(const Q4RawWeights& W, int row, int gb, int blocksPerRow) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    QbRawBlock r;
    r.a = __ldg(reinterpret_cast<const uint4*>(W.q + blk * 16));
    r.b = make_uint4(0, 0, 0, 0);
    r.meta = __ldg(W.scalesF16 + blk);
    return r;
}

__device__ __forceinline__ bool qb_raw_finish(const Q4RawWeights&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    const float sc = qb_f16_to_f32((uint16_t)r.meta);
    if (sc == 0.0f) return false;
    scale = sc;
    qb_unpack_block4_levels(r.a, lo, hi);
    return true;
}

__device__ __forceinline__ QbRawBlock qb_raw_load(const Nq4RawWeights& W, int row, int gb, int blocksPerRow) {
    QbRawBlock r;
    r.a = __ldg(reinterpret_cast<const uint4*>(W.q + ((size_t)row * blocksPerRow + gb) * 16));
    r.b = make_uint4(0, 0, 0, 0);
    r.meta = __ldg(W.scalesBf16 + (size_t)row * W.groupsPerRow + (gb >> W.groupShift));
    return r;
}

__device__ __forceinline__ bool qb_raw_finish(const Nq4RawWeights&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    scale = table_bf16_to_f32((uint16_t)r.meta);
    qb_unpack_nq4_levels(r.a, lo, hi);
    return true;
}

// The tq decode reads several fields per block, so it is done at load time.
__device__ __forceinline__ QbRawBlock qb_raw_load(const TqRawWeights& W, int row, int gb, int) {
    QbRawBlock r;
    const uint8_t* super = W.q + ((size_t)row * W.supersPerRow + (gb >> 3)) * TQ_SUPER_BYTES;
    r.a = tq_weights16(super, (gb & 7) << 1);
    r.b = tq_weights16(super, ((gb & 7) << 1) | 1);
    r.meta = __float_as_uint(qb_group_scale(W, row, gb));
    return r;
}

__device__ __forceinline__ bool qb_raw_finish(const TqRawWeights&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    scale = __uint_as_float(r.meta);
    lo = r.a;
    hi = r.b;
    return true;
}

template <typename RawW, typename = std::enable_if_t<kRawPacked<RawW>>>
__device__ __forceinline__ void load_w_tile(
    const RawW& W,
    int8_t wsh[TILE_R][CHUNK + 16],
    float wsc[TILE_R][CHUNKS_PER_BLOCK + 1],
    int tid,
    int mBase,
    int cBase,
    int cLen,
    int rows,
    int blocksPerRow
) {
    const int kb0 = cBase >> 5;
    for (int idx = tid; idx < TILE_R * CHUNKS_PER_BLOCK; idx += blockDim.x) {
        const int lrl = idx / CHUNKS_PER_BLOCK;
        const int b = idx % CHUNKS_PER_BLOCK;
        const int rr = mBase + lrl;
        const int gb = kb0 + b;
        uint4 lo = make_uint4(0, 0, 0, 0);
        uint4 hi = make_uint4(0, 0, 0, 0);
        float scale = 0.0f;
        if (rr < rows && gb < blocksPerRow && b * 32 < cLen) {
            if (!qb_fetch_block(W, rr, gb, blocksPerRow, scale, lo, hi)) scale = 0.0f;
        }
        wsc[lrl][b] = scale;
        *reinterpret_cast<uint4*>(&wsh[lrl][b * 32]) = lo;
        *reinterpret_cast<uint4*>(&wsh[lrl][b * 32 + 16]) = hi;
    }
}

template <typename WType>
__global__ void quant_matvec_batch_f32_kernel(
    WType W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int n,
    int cols,
    int blocksPerRow
) {
    __shared__ __align__(16) int8_t wsh[TILE_R][CHUNK + 16];
    __shared__ float wsc[TILE_R][CHUNKS_PER_BLOCK + 1];
    __shared__ float xsh[TILE_N][CHUNK + 4];

    const int tid = threadIdx.x;
    const int r = blockIdx.x * TILE_R + (tid / TILE_N);
    const int ni = blockIdx.y * TILE_N + (tid % TILE_N);
    const bool active = (r < rows) && (ni < n);
    const int rl = tid / TILE_N;
    const int nl = tid % TILE_N;

    const int nChunks = (cols + CHUNK - 1) / CHUNK;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int ch = 0; ch < nChunks; ch++) {
        const int cBase = ch * CHUNK;
        const int cLen = min(CHUNK, cols - cBase);
        if (cLen <= 0) break;
        load_w_tile(W, wsh, wsc, tid, blockIdx.x * TILE_R, cBase, cLen, rows, blocksPerRow);
        for (int idx = tid; idx < TILE_N * cLen; idx += blockDim.x) {
            int lnl = idx / cLen;
            int c = idx % cLen;
            int nn = blockIdx.y * TILE_N + lnl;
            xsh[lnl][c] = (nn < n) ? x[(size_t)nn * cols + (size_t)(cBase + c)] : 0.0f;
        }
        __syncthreads();
        if (active) {
            const int8_t* wrow = wsh[rl];
            const float* xrow = xsh[nl];
            for (int b = 0; b < CHUNKS_PER_BLOCK; b++) {
                const int c = b * 32;
                if (c >= cLen) break;
                const float s = wsc[rl][b];
                if (s == 0.0f) continue;
                const int len = min(32, cLen - c);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                int i = 0;
                for (; i + 8 <= len; i += 8) {
                    const char4 w0 = *reinterpret_cast<const char4*>(wrow + c + i);
                    const char4 w1 = *reinterpret_cast<const char4*>(wrow + c + i + 4);
                    const float4 x0 = *reinterpret_cast<const float4*>(xrow + c + i);
                    const float4 x1 = *reinterpret_cast<const float4*>(xrow + c + i + 4);
                    d0 = fmaf((float)w0.x, x0.x, d0);
                    d1 = fmaf((float)w0.y, x0.y, d1);
                    d2 = fmaf((float)w0.z, x0.z, d2);
                    d3 = fmaf((float)w0.w, x0.w, d3);
                    d4 = fmaf((float)w1.x, x1.x, d4);
                    d5 = fmaf((float)w1.y, x1.y, d5);
                    d6 = fmaf((float)w1.z, x1.z, d6);
                    d7 = fmaf((float)w1.w, x1.w, d7);
                }
                float dot = ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7));
                for (; i < len; i++) {
                    dot = fmaf((float)wrow[c + i], xrow[c + i], dot);
                }
                acc[0] = fmaf(s, dot, acc[0]);
            }
        }
        __syncthreads();
    }
    if (active) {
        y[(size_t)ni * rows + r] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    }
}

__device__ __forceinline__ float qb_warp_max_abs(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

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

template <typename WType>
__global__ void quant_matvec_batch_dp4a_kernel(
    WType W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    float* __restrict__ y,
    int rows,
    int n,
    int cols,
    int blocksPerRow
) {
    // +16 padding keeps every row 16-byte aligned for uint4 block stores and int32 dp4a loads
    __shared__ __align__(16) int8_t wsh[TILE_R][CHUNK + 16];
    __shared__ float wsc[TILE_R][CHUNKS_PER_BLOCK + 1];
    __shared__ int8_t xsh[TILE_N][CHUNK + 4];
    __shared__ float xscsh[TILE_N][CHUNKS_PER_BLOCK + 1];

    const int tid = threadIdx.x;
    const int r = blockIdx.x * TILE_R + (tid / TILE_N);
    const int ni = blockIdx.y * TILE_N + (tid % TILE_N);
    const bool active = (r < rows) && (ni < n);
    const int rl = tid / TILE_N;
    const int nl = tid % TILE_N;

    const int nChunks = (cols + CHUNK - 1) / CHUNK;
    float acc = 0.0f;
    for (int ch = 0; ch < nChunks; ch++) {
        const int cBase = ch * CHUNK;
        const int cLen = min(CHUNK, cols - cBase);
        if (cLen <= 0) break;
        load_w_tile(W, wsh, wsc, tid, blockIdx.x * TILE_R, cBase, cLen, rows, blocksPerRow);
        for (int idx = tid; idx < TILE_N * cLen; idx += blockDim.x) {
            int lnl = idx / cLen;
            int c = idx % cLen;
            int nn = blockIdx.y * TILE_N + lnl;
            xsh[lnl][c] = (nn < n) ? xq[(size_t)nn * cols + (size_t)(cBase + c)] : (int8_t)0;
        }
        for (int idx = tid; idx < TILE_N * CHUNKS_PER_BLOCK; idx += blockDim.x) {
            int lnl = idx / CHUNKS_PER_BLOCK;
            int b = idx % CHUNKS_PER_BLOCK;
            int nn = blockIdx.y * TILE_N + lnl;
            int gb = (cBase + b * 32) / 32;
            xscsh[lnl][b] = (nn < n && gb < blocksPerRow) ? xsc[(size_t)nn * blocksPerRow + gb] : 0.0f;
        }
        // zero the shared padding beyond cLen so dp4a never reads stale data
        for (int idx = tid; idx < TILE_R * (CHUNK - cLen); idx += blockDim.x) {
            int lrl = idx / (CHUNK - cLen);
            int c = cLen + idx % (CHUNK - cLen);
            wsh[lrl][c] = (int8_t)0;
        }
        for (int idx = tid; idx < TILE_N * (CHUNK - cLen); idx += blockDim.x) {
            int lnl = idx / (CHUNK - cLen);
            int c = cLen + idx % (CHUNK - cLen);
            xsh[lnl][c] = (int8_t)0;
        }
        __syncthreads();
        if (active) {
#if __CUDA_ARCH__ >= 610
            const int nBlocks = (cLen + 31) / 32;
            for (int b = 0; b < nBlocks; b++) {
                int d = 0;
                const int c0 = b * 32;
                const int rem = min(32, cLen - c0);
                const int n4 = min(8, (rem + 3) / 4);
                for (int j = 0; j < n4; j++) {
                    const int c = c0 + j * 4;
                    int w4 = *(const int*)&wsh[rl][c];
                    int x4 = *(const int*)&xsh[nl][c];
                    d = __dp4a(w4, x4, d);
                }
                for (int c = c0 + n4 * 4; c < c0 + rem; c++) {
                    d += (int)wsh[rl][c] * (int)xsh[nl][c];
                }
                acc += wsc[rl][b] * xscsh[nl][b] * (float)d;
            }
#else
            for (int c = 0; c < cLen; c++) {
                acc += wsc[rl][c / 32] * (float)wsh[rl][c] * (float)xsh[nl][c] * xscsh[nl][c / 32];
            }
#endif
        }
        __syncthreads();
    }
    if (active) {
        y[(size_t)ni * rows + r] = acc;
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_cp_async16(void* smem, const void* gmem, bool valid) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    int size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

__device__ __forceinline__ void mma_cp_async4(void* smem, const void* gmem, bool valid) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    int size = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

// The same copies with the shared address already converted and the source
// byte count taken from `valid`: an invalid copy reads nothing and fills zero.
__device__ __forceinline__ void mma_cp_async16_s(unsigned s, const void* gmem, bool valid) {
    const int size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

__device__ __forceinline__ void mma_cp_async4_s(unsigned s, const void* gmem, bool valid) {
    const int size = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

template <int BM, int BK, int KB, int LDS, int THREADS, bool Swiz64 = false>
__device__ __forceinline__ void load_mma_w_stage(
    const CachedInt8Weights& W,
    int8_t ws[BM][LDS],
    float wsc[BM][KB],
    int tid,
    int mBase,
    int kb0,
    int rows,
    int cols,
    int blocksPerRow
) {
    const int kByte = kb0 * 32;
    const size_t wRowBytes = (size_t)blocksPerRow * 32;
    constexpr int chunksPerRow = BK / 16;
    for (int c = tid; c < BM * chunksPerRow; c += THREADS) {
        const int r = c / chunksPerRow;
        const int off = (c % chunksPerRow) * 16;
        const bool inK = kByte + off < cols;
        const int gr = mBase + r;
        const bool wv = inK && gr < rows;
        const int dstOff = Swiz64 ? qb_swizzle_64(r, off) : off;
        mma_cp_async16(&ws[r][dstOff], wv ? W.q + (size_t)gr * wRowBytes + kByte + off : W.q, wv);
    }
    for (int c = tid; c < BM * KB; c += THREADS) {
        const int r = c / KB;
        const int j = c % KB;
        const bool inK = kb0 + j < blocksPerRow;
        const int gr = mBase + r;
        const bool wv = inK && gr < rows;
        mma_cp_async4(&wsc[r][j], wv ? W.scales + (size_t)gr * blocksPerRow + kb0 + j : W.scales, wv);
    }
}

template <int BM, int BK, int KB, int LDS, int THREADS, bool Swiz64 = false, typename RawW,
          typename = std::enable_if_t<kRawPacked<RawW>>>
__device__ __forceinline__ void load_mma_w_stage(
    const RawW& W,
    int8_t ws[BM][LDS],
    float wsc[BM][KB],
    int tid,
    int mBase,
    int kb0,
    int rows,
    int cols,
    int blocksPerRow
) {
    (void)cols;
    for (int c = tid; c < BM * KB; c += THREADS) {
        const int r = c / KB;
        const int j = c % KB;
        const int gr = mBase + r;
        const int gb = kb0 + j;
        const int off0 = Swiz64 ? qb_swizzle_64(r, j * 32) : (j * 32);
        const int off1 = Swiz64 ? qb_swizzle_64(r, j * 32 + 16) : (j * 32 + 16);
        uint4 lo = make_uint4(0, 0, 0, 0);
        uint4 hi = make_uint4(0, 0, 0, 0);
        float scale = 0.0f;
        if (gr < rows && gb < blocksPerRow) {
            if (!qb_fetch_block(W, gr, gb, blocksPerRow, scale, lo, hi)) scale = 0.0f;
        }
        wsc[r][j] = scale;
        *reinterpret_cast<uint4*>(&ws[r][off0]) = lo;
        *reinterpret_cast<uint4*>(&ws[r][off1]) = hi;
    }
}
#endif

template <typename WType>
__global__ void __launch_bounds__(MMA_THREADS) quant_matmul_mma_kernel(
    WType W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    float* __restrict__ y,
    int rows,
    int n,
    int cols,
    int blocksPerRow
) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) int8_t ws[2][MMA_BM][MMA_LDS];
    __shared__ __align__(16) int8_t xs[2][MMA_BN][MMA_LDS];
    __shared__ float wsc[2][MMA_BM][MMA_KB];
    __shared__ float xss[2][MMA_BN][MMA_KB];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warpM = (warp >> 1) * 32;
    const int warpN = (warp & 1) * 32;
    const int mBase = blockIdx.x * MMA_BM;
    const int nBase = blockIdx.y * MMA_BN;
    const int nTiles = (blocksPerRow + MMA_KB - 1) / MMA_KB;

    auto loadStage = [&](int stage, int kt) {
        const int kb0 = kt * MMA_KB;
        const int kByte = kb0 * 32;
        load_mma_w_stage<MMA_BM, MMA_BK, MMA_KB, MMA_LDS, MMA_THREADS>(
            W, ws[stage], wsc[stage], tid, mBase, kb0, rows, cols, blocksPerRow);
        for (int c = tid; c < MMA_BN * (MMA_BK / 16); c += MMA_THREADS) {
            const int r = c >> 3;
            const int off = (c & 7) * 16;
            const bool inK = kByte + off < cols;
            const int gn = nBase + r;
            const bool xv = inK && gn < n;
            mma_cp_async16(&xs[stage][r][off], xv ? xq + (size_t)gn * cols + kByte + off : xq, xv);
        }
        for (int c = tid; c < MMA_BN * MMA_KB; c += MMA_THREADS) {
            const int r = c / MMA_KB;
            const int j = c % MMA_KB;
            const bool inK = kb0 + j < blocksPerRow;
            const int gn = nBase + r;
            const bool xv = inK && gn < n;
            mma_cp_async4(&xss[stage][r][j], xv ? xsc + (size_t)gn * blocksPerRow + kb0 + j : xsc, xv);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0.0f;

    loadStage(0, 0);
    for (int kt = 0; kt < nTiles; kt++) {
        const int s = kt & 1;
        if (kt + 1 < nTiles) {
            loadStage(s ^ 1, kt + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const int kbValid = min(MMA_KB, blocksPerRow - kt * MMA_KB);
        for (int j = 0; j < kbValid; j++) {
            const int koff = j * 32 + t * 4;
            unsigned a[2][4], b[4][2];
            float wsv[2][2], xsv[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int r0 = warpM + mi * 16 + g;
                a[mi][0] = *reinterpret_cast<const unsigned*>(&ws[s][r0][koff]);
                a[mi][1] = *reinterpret_cast<const unsigned*>(&ws[s][r0 + 8][koff]);
                a[mi][2] = *reinterpret_cast<const unsigned*>(&ws[s][r0][koff + 16]);
                a[mi][3] = *reinterpret_cast<const unsigned*>(&ws[s][r0 + 8][koff + 16]);
                wsv[mi][0] = wsc[s][r0][j];
                wsv[mi][1] = wsc[s][r0 + 8][j];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int n0 = warpN + ni * 8;
                b[ni][0] = *reinterpret_cast<const unsigned*>(&xs[s][n0 + g][koff]);
                b[ni][1] = *reinterpret_cast<const unsigned*>(&xs[s][n0 + g][koff + 16]);
                xsv[ni][0] = xss[s][n0 + t * 2][j];
                xsv[ni][1] = xss[s][n0 + t * 2 + 1][j];
            }
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                          "r"(b[ni][0]), "r"(b[ni][1]), "r"(0));
                    acc[mi][ni][0] = fmaf(wsv[mi][0] * xsv[ni][0], (float)c0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(wsv[mi][0] * xsv[ni][1], (float)c1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(wsv[mi][1] * xsv[ni][0], (float)c2, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(wsv[mi][1] * xsv[ni][1], (float)c3, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int m = mBase + warpM + mi * 16 + g + (e >> 1) * 8;
                const int nn = nBase + warpN + ni * 8 + t * 2 + (e & 1);
                if (m < rows && nn < n) {
                    y[(size_t)nn * rows + m] = acc[mi][ni][e];
                }
            }
        }
    }
#else
    __trap();
#endif
}

// Lo selects the second (residual) activation term; without it the kernel is
// the plain Q8 activation product over the same tiling.
// Two resident CTAs per SM, not the three the register file would allow: the
// deeper weight prefetch and the wide scale reads need the registers more than
// a third CTA needs the occupancy.
template <typename WType, int TILE_BN, bool Lo = true>
__global__ void __launch_bounds__(MMA_HL_THREADS, 2) quant_matmul_mma_hilo_kernel(
    WType W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    const int8_t* __restrict__ xq2,
    const float* __restrict__ xsc2,
    float* __restrict__ y,
    int rows,
    int n,
    int cols,
    int blocksPerRow
) {
#if __CUDA_ARCH__ >= 800
    constexpr int THREADS = MMA_HL_THREADS;
    constexpr int NI = TILE_BN / 16;
    __shared__ __align__(16) int8_t ws[2][MMA_HL_BM][MMA_HL_LDS];
    __shared__ __align__(16) int8_t xs[2][TILE_BN][MMA_HL_LDS];
    constexpr int LO_TILE = Lo ? TILE_BN : 1;
    __shared__ __align__(16) int8_t xs2[2][LO_TILE][MMA_HL_LDS];
    static_assert(MMA_HL_KB == 2, "the scale layouts below pair the two blocks of a k-tile");
    // Scales are laid out so that the fragment loop fetches them in wide reads:
    // a weight row's two block scales sit together, and so do the two block
    // scales of an activation row pair.
    __shared__ __align__(16) float wsc[2][MMA_HL_BM][MMA_HL_KB];
    __shared__ __align__(16) float xss[2][TILE_BN / 2][MMA_HL_KB][2];
    __shared__ __align__(16) float xss2[2][Lo ? TILE_BN / 2 : 1][MMA_HL_KB][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warpM = (warp >> 1) * 32;
    const int warpN = (warp & 1) * (TILE_BN / 2);
    const int mBase = blockIdx.x * MMA_HL_BM;
    const int nBase = blockIdx.y * TILE_BN;
    const int nTiles = (blocksPerRow + MMA_HL_KB - 1) / MMA_HL_KB;

    // Every copy a thread issues has the same shared destination and the same
    // global row in every k-tile, so those are worked out once here and a tile
    // only advances the k offset. Rows past the end are clamped onto the last
    // one: their results are never stored, so they need no zero fill.
    constexpr int X_ITEMS = (TILE_BN * (MMA_HL_BK / 16) + THREADS - 1) / THREADS;
    constexpr int XS_ITEMS = (TILE_BN * MMA_HL_KB + THREADS - 1) / THREADS;
    constexpr int XS_TILE_BYTES = TILE_BN * MMA_HL_LDS;
    constexpr int XSS_TILE_BYTES = TILE_BN * MMA_HL_KB * 4;
    unsigned xssDst[XS_ITEMS];
    const unsigned xsBase = static_cast<unsigned>(__cvta_generic_to_shared(&xs[0][0][0]));
    const unsigned xssBase = static_cast<unsigned>(__cvta_generic_to_shared(&xss[0][0][0]));
    const unsigned xs2Base = static_cast<unsigned>(__cvta_generic_to_shared(&xs2[0][0][0]));
    const unsigned xss2Base = static_cast<unsigned>(__cvta_generic_to_shared(&xss2[0][0][0]));
    const int8_t* xg[X_ITEMS];
    const int8_t* xg2[Lo ? X_ITEMS : 1];
    unsigned xDst[X_ITEMS];
#pragma unroll
    for (int i = 0; i < X_ITEMS; i++) {
        const int c = tid + i * THREADS;
        const int r = c >> 2;
        const int off = (c & 3) * 16;
        const int gn = min(nBase + min(r, TILE_BN - 1), n - 1);
        xg[i] = xq + (size_t)gn * cols + off;
        if constexpr (Lo) xg2[i] = xq2 + (size_t)gn * cols + off;
        xDst[i] = r * MMA_HL_LDS + qb_swizzle_64(r, off);
    }
    const float* xsg[XS_ITEMS];
    const float* xsg2[Lo ? XS_ITEMS : 1];
#pragma unroll
    for (int i = 0; i < XS_ITEMS; i++) {
        const int c = tid + i * THREADS;
        const int gn = min(nBase + min(c / MMA_HL_KB, TILE_BN - 1), n - 1);
        xsg[i] = xsc + (size_t)gn * blocksPerRow + c % MMA_HL_KB;
        {
            const int r = min(c / MMA_HL_KB, TILE_BN - 1);
            xssDst[i] = (((r >> 1) * MMA_HL_KB + c % MMA_HL_KB) * 2 + (r & 1)) * 4;
        }
        if constexpr (Lo) xsg2[i] = xsc2 + (size_t)gn * blocksPerRow + c % MMA_HL_KB;
    }
    // Cached int8 weights are copied the same way. Raw packed ones are decoded
    // by the threads below and need none of this.
    constexpr int WCP_ITEMS = MMA_HL_BM * 4 / THREADS;
    const int8_t* wg[WCP_ITEMS];
    unsigned wDst[WCP_ITEMS];
    const float* wsg;
    if constexpr (!kRawPacked<WType>) {
#pragma unroll
        for (int i = 0; i < WCP_ITEMS; i++) {
            const int c = tid + i * THREADS;
            const int r = c >> 2;
            const int off = (c & 3) * 16;
            const int gr = min(mBase + r, rows - 1);
            wg[i] = W.q + (size_t)gr * blocksPerRow * 32 + off;
            wDst[i] = r * MMA_HL_LDS + qb_swizzle_64(r, off);
        }
        wsg = W.scales + (size_t)min(mBase + (tid >> 1), rows - 1) * blocksPerRow + (tid & 1);
    }
    const unsigned wsBase = static_cast<unsigned>(__cvta_generic_to_shared(&ws[0][0][0]));
    const unsigned wscBase = static_cast<unsigned>(__cvta_generic_to_shared(&wsc[0][0][0]));

    auto loadStage = [&](int stage, int kt) {
        const int kb0 = kt * MMA_HL_KB;
        const int kByte = kb0 * 32;
        const int kRem = cols - kByte;
#pragma unroll
        for (int i = 0; i < X_ITEMS; i++) {
            const int c = tid + i * THREADS;
            if (c < TILE_BN * (MMA_HL_BK / 16)) {
                const bool v = (c & 3) * 16 < kRem;
                mma_cp_async16_s(xsBase + stage * XS_TILE_BYTES + xDst[i], xg[i] + kByte, v);
                if constexpr (Lo) {
                    mma_cp_async16_s(xs2Base + stage * XS_TILE_BYTES + xDst[i], xg2[i] + kByte, v);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < XS_ITEMS; i++) {
            const int c = tid + i * THREADS;
            if (c < TILE_BN * MMA_HL_KB) {
                const bool v = kb0 + (c % MMA_HL_KB) < blocksPerRow;
                mma_cp_async4_s(xssBase + stage * XSS_TILE_BYTES + xssDst[i], xsg[i] + kb0, v);
                if constexpr (Lo) {
                    mma_cp_async4_s(xss2Base + stage * XSS_TILE_BYTES + xssDst[i], xsg2[i] + kb0, v);
                }
            }
        }
        if constexpr (!kRawPacked<WType>) {
#pragma unroll
            for (int i = 0; i < WCP_ITEMS; i++) {
                const bool v = ((tid + i * THREADS) & 3) * 16 < kRem;
                mma_cp_async16_s(wsBase + stage * MMA_HL_BM * MMA_HL_LDS + wDst[i], wg[i] + kByte, v);
            }
            mma_cp_async4_s(wscBase + stage * MMA_HL_BM * MMA_HL_KB * 4 + tid * 4, wsg + kb0,
                            kb0 + (tid & 1) < blocksPerRow);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // Packed weights are decoded by the threads rather than copied, so their
    // global loads are issued two k-tiles ahead into registers and unpacked into
    // shared memory once the current tile has been multiplied. Otherwise every
    // tile would stall on memory before its first mma.
    constexpr int W_ITEMS = (MMA_HL_BM * MMA_HL_KB + THREADS - 1) / THREADS;
    constexpr int W_REGS = kRawPacked<WType> ? W_ITEMS : 1;
    QbRawBlock wpfA[W_REGS];
    QbRawBlock wpfB[W_REGS];
    auto fetchW = [&](QbRawBlock(&wpf)[W_REGS], int kt) {
        if constexpr (kRawPacked<WType>) {
#pragma unroll
            for (int i = 0; i < W_ITEMS; i++) {
                const int c = tid + i * THREADS;
                const int gr = mBase + c / MMA_HL_KB;
                const int gb = kt * MMA_HL_KB + c % MMA_HL_KB;
                if (c < MMA_HL_BM * MMA_HL_KB && gr < rows && gb < blocksPerRow) {
                    wpf[i] = qb_raw_load(W, gr, gb, blocksPerRow);
                } else {
                    wpf[i].a = make_uint4(0, 0, 0, 0);
                    wpf[i].b = make_uint4(0, 0, 0, 0);
                    wpf[i].meta = 0;
                }
            }
        }
    };
    auto storeW = [&](const QbRawBlock(&wpf)[W_REGS], int stage) {
        if constexpr (kRawPacked<WType>) {
#pragma unroll
            for (int i = 0; i < W_ITEMS; i++) {
                const int c = tid + i * THREADS;
                if (c >= MMA_HL_BM * MMA_HL_KB) continue;
                const int r = c / MMA_HL_KB;
                const int j = c % MMA_HL_KB;
                float scale = 0.0f;
                uint4 lo = make_uint4(0, 0, 0, 0);
                uint4 hi = make_uint4(0, 0, 0, 0);
                if (!qb_raw_finish(W, wpf[i], scale, lo, hi)) scale = 0.0f;
                wsc[stage][r][j] = scale;
                *reinterpret_cast<uint4*>(&ws[stage][r][qb_swizzle_64(r, j * 32)]) = lo;
                *reinterpret_cast<uint4*>(&ws[stage][r][qb_swizzle_64(r, j * 32 + 16)]) = hi;
            }
        }
    };

    float acc[2][NI][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < NI; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0.0f;

    loadStage(0, 0);
    fetchW(wpfA, 0);
    storeW(wpfA, 0);
    if (nTiles > 1) fetchW(wpfA, 1);
    auto step = [&](int kt, QbRawBlock(&held)[W_REGS], QbRawBlock(&flying)[W_REGS]) {
        const int s = kt & 1;
        if (kt + 1 < nTiles) {
            loadStage(s ^ 1, kt + 1);
            if (kt + 2 < nTiles) fetchW(flying, kt + 2);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const int kbValid = min(MMA_HL_KB, blocksPerRow - kt * MMA_HL_KB);
        // Both blocks' weight scales of the rows this thread owns, in four reads.
        float2 wsv2[2][2];
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            const int r0 = warpM + mi * 16 + g;
            wsv2[mi][0] = *reinterpret_cast<const float2*>(&wsc[s][r0][0]);
            wsv2[mi][1] = *reinterpret_cast<const float2*>(&wsc[s][r0 + 8][0]);
        }
#pragma unroll
        for (int j = 0; j < MMA_HL_KB; j++) {
            if (j >= kbValid) break;
            unsigned a[2][4], b[NI][2];
            float wsv[2][2], xsv[NI][2];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int rowA = warpM + mi * 16 + (lane & 15);
                const int colA = j * 32 + (lane & 16);
                qb_ldmatrix_x4(a[mi], &ws[s][rowA][qb_swizzle_64(rowA, colA)]);
                wsv[mi][0] = j == 0 ? wsv2[mi][0].x : wsv2[mi][0].y;
                wsv[mi][1] = j == 0 ? wsv2[mi][1].x : wsv2[mi][1].y;
            }

            // Phase 1: high activation term (xs / xss).
#pragma unroll
            for (int ni0 = 0; ni0 < NI; ni0 += 2) {
                const int nb = warpN + ni0 * 8 + ((lane >> 4) << 3) + (lane & 7);
                const int cb = j * 32 + ((lane & 8) << 1);
                unsigned tmp[4];
                qb_ldmatrix_x4(tmp, &xs[s][nb][qb_swizzle_64(nb, cb)]);
                b[ni0][0] = tmp[0];
                b[ni0][1] = tmp[1];
                b[ni0 + 1][0] = tmp[2];
                b[ni0 + 1][1] = tmp[3];
            }
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                const float2 xv = *reinterpret_cast<const float2*>(&xss[s][(warpN + ni * 8) / 2 + t][j][0]);
                xsv[ni][0] = xv.x;
                xsv[ni][1] = xv.y;
            }
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
#pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    int c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                          "r"(b[ni][0]), "r"(b[ni][1]), "r"(0));
                    acc[mi][ni][0] = fmaf(wsv[mi][0] * xsv[ni][0], (float)c0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(wsv[mi][0] * xsv[ni][1], (float)c1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(wsv[mi][1] * xsv[ni][0], (float)c2, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(wsv[mi][1] * xsv[ni][1], (float)c3, acc[mi][ni][3]);
                }
            }

            if constexpr (Lo) {
                // Phase 2: low activation term (xs2 / xss2), reusing b and xsv registers.
#pragma unroll
                for (int ni0 = 0; ni0 < NI; ni0 += 2) {
                    const int nb = warpN + ni0 * 8 + ((lane >> 4) << 3) + (lane & 7);
                    const int cb = j * 32 + ((lane & 8) << 1);
                    unsigned tmp[4];
                    qb_ldmatrix_x4(tmp, &xs2[s][nb][qb_swizzle_64(nb, cb)]);
                    b[ni0][0] = tmp[0];
                    b[ni0][1] = tmp[1];
                    b[ni0 + 1][0] = tmp[2];
                    b[ni0 + 1][1] = tmp[3];
                }
#pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    const float2 xv = *reinterpret_cast<const float2*>(&xss2[s][(warpN + ni * 8) / 2 + t][j][0]);
                    xsv[ni][0] = xv.x;
                    xsv[ni][1] = xv.y;
                }
#pragma unroll
                for (int mi = 0; mi < 2; mi++) {
#pragma unroll
                    for (int ni = 0; ni < NI; ni++) {
                        int d0, d1, d2, d3;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                              "r"(b[ni][0]), "r"(b[ni][1]), "r"(0));
                        acc[mi][ni][0] = fmaf(wsv[mi][0] * xsv[ni][0], (float)d0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(wsv[mi][0] * xsv[ni][1], (float)d1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(wsv[mi][1] * xsv[ni][0], (float)d2, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(wsv[mi][1] * xsv[ni][1], (float)d3, acc[mi][ni][3]);
                    }
                }
            }
        }
        if (kt + 1 < nTiles) storeW(held, s ^ 1);
        __syncthreads();
    };
    for (int kt = 0; kt < nTiles; kt += 2) {
        step(kt, wpfA, wpfB);
        if (kt + 1 < nTiles) step(kt + 1, wpfB, wpfA);
    }

#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
#pragma unroll
        for (int ni = 0; ni < NI; ni++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int m = mBase + warpM + mi * 16 + g + (e >> 1) * 8;
                const int nn = nBase + warpN + ni * 8 + t * 2 + (e & 1);
                if (m < rows && nn < n) {
                    y[(size_t)nn * rows + m] = acc[mi][ni][e];
                }
            }
        }
    }
#else
    __trap();
#endif
}

static dim3 makeQuantizeGrid(int n, int blocksPerRow, int& qThreads) {
    const int warps = min(4, max(1, blocksPerRow));
    qThreads = warps * 32;
    const size_t bTiles = (static_cast<size_t>(blocksPerRow) + warps - 1) / warps;
    const unsigned gridY = static_cast<unsigned>(bTiles > 65535 ? 65535 : bTiles);
    return dim3(static_cast<unsigned>(n), gridY);
}

template <typename WType>
static int launchBatchF32(WType W, const float* x, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    const int blockSize = TILE_R * TILE_N;
    dim3 block(blockSize);
    dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + TILE_R - 1) / TILE_R),
              static_cast<unsigned>((static_cast<size_t>(n) + TILE_N - 1) / TILE_N));
    quant_matvec_batch_f32_kernel<<<grid, block, 0, stream>>>(W, x, y, rows, n, cols, blocksPerRow);
    return cudaGetLastError();
}

// A profiler arms one event around a batched projection. The first launcher
// that quantises its activations records it between the quantise kernel and the
// GEMM, which splits the two in the stream's timeline. A launcher that has no
// quantise step leaves it untaken. Disabled, this is one thread-local load.
static thread_local cudaEvent_t g_profileSplit = nullptr;
static thread_local int g_profileSplitTaken = 0;

static inline void recordProfileSplit(cudaStream_t stream) {
    if (g_profileSplit != nullptr) {
        cudaEventRecord(g_profileSplit, stream);
        g_profileSplit = nullptr;
        g_profileSplitTaken = 1;
    }
}

// The next single-launch tensor-core batch finds its activations already
// quantised in the buffers it is given, because the previous projection of the
// same input left them there, and skips the quantise kernel. Consumed by that
// launch.
static thread_local int g_reuseQuantised = 0;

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

} // extern "C"

template <typename WType>
static int launchBatchDp4a(WType W, const float* x, int8_t* xq, float* xsc, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    int qThreads = 0;
    const dim3 qGrid = makeQuantizeGrid(n, blocksPerRow, qThreads);
    quantize_x_blocks_kernel<<<qGrid, qThreads, 0, stream>>>(x, xq, xsc, n, cols, blocksPerRow);
    cudaError_t qe = cudaGetLastError();
    if (qe != cudaSuccess) return qe;
    recordProfileSplit(stream);

    const int blockSize = TILE_R * TILE_N;
    dim3 block(blockSize);
    dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + TILE_R - 1) / TILE_R),
              static_cast<unsigned>((static_cast<size_t>(n) + TILE_N - 1) / TILE_N));
    quant_matvec_batch_dp4a_kernel<<<grid, block, 0, stream>>>(W, xq, xsc, y, rows, n, cols, blocksPerRow);
    return cudaGetLastError();
}

extern "C" {

// mantleCudaQuantBatchMMASupported reports whether the current device runs the
// tensor-core kernel (compute capability 8.0 or later).
__host__ int mantleCudaQuantBatchMMASupported(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return major >= 8 ? 1 : 0;
}

} // extern "C"

template <typename WType>
static int launchBatchMMA(WType W, const void* wPtr, const float* x, int8_t* xq, float* xsc, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    if (static_cast<size_t>(cols) != static_cast<size_t>(blocksPerRow) * 32 ||
        ((reinterpret_cast<uintptr_t>(wPtr) | reinterpret_cast<uintptr_t>(xq)) & 15) != 0 ||
        !mantleCudaQuantBatchMMASupported()) {
        return cudaErrorNotSupported;
    }
    int qThreads = 0;
    const dim3 qGrid = makeQuantizeGrid(n, blocksPerRow, qThreads);
    quantize_x_blocks_kernel<<<qGrid, qThreads, 0, stream>>>(x, xq, xsc, n, cols, blocksPerRow);
    cudaError_t qe = cudaGetLastError();
    if (qe != cudaSuccess) return qe;
    recordProfileSplit(stream);

    dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + MMA_BM - 1) / MMA_BM),
              static_cast<unsigned>((static_cast<size_t>(n) + MMA_BN - 1) / MMA_BN));
    quant_matmul_mma_kernel<<<grid, MMA_THREADS, 0, stream>>>(W, xq, xsc, y, rows, n, cols, blocksPerRow);
    return cudaGetLastError();
}

template <typename WType>
static int launchBatchMMAHilo(WType W, const void* wPtr, const float* x, int8_t* xq, float* xsc, int8_t* xq2, float* xsc2, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    const bool reuse = g_reuseQuantised != 0;
    g_reuseQuantised = 0;
    if (static_cast<size_t>(cols) != static_cast<size_t>(blocksPerRow) * 32 ||
        ((reinterpret_cast<uintptr_t>(wPtr) | reinterpret_cast<uintptr_t>(xq) | reinterpret_cast<uintptr_t>(xq2)) & 15) != 0 ||
        !mantleCudaQuantBatchMMASupported()) {
        return cudaErrorNotSupported;
    }
    int qThreads = 0;
    const dim3 qGrid = makeQuantizeGrid(n, blocksPerRow, qThreads);
    // Without a residual buffer the activations stay a single Q8 term.
    const bool lo = xq2 != nullptr;
    if (reuse) {
        // Nothing to quantise: the buffers already hold this input.
    } else if (lo) {
        quantize_x_blocks_hi_lo_kernel<<<qGrid, qThreads, 0, stream>>>(
            x, xq, xsc, xq2, xsc2, n, cols, blocksPerRow);
    } else if ((reinterpret_cast<uintptr_t>(x) & 15) != 0) {
        quantize_x_blocks_kernel<<<qGrid, qThreads, 0, stream>>>(x, xq, xsc, n, cols, blocksPerRow);
    } else {
        // cols is a whole number of blocks here, so the rows form one flat run.
        const size_t nBlocks = static_cast<size_t>(n) * blocksPerRow;
        const size_t warps = (nBlocks + 3) / 4;
        constexpr int kThreads = 256;
        const size_t ctas = (warps * 32 + kThreads - 1) / kThreads;
        quantize_x_flat_kernel<<<static_cast<unsigned>(ctas), kThreads, 0, stream>>>(x, xq, xsc, nBlocks);
    }
    cudaError_t qe = cudaGetLastError();
    if (qe != cudaSuccess) return qe;
    recordProfileSplit(stream);

    if (!lo) {
        // Select the smallest 32-multiple tile BN >= n (up to 192) to avoid
        // excessive padding, register pressure, and 1-CTA/SM shared-memory
        // limits on mid-size chunks (e.g. n=34, n=88).
        auto run = [&](auto bn) {
            constexpr int BN = decltype(bn)::value;
            static bool carvedOutSingle = false;
            if (!carvedOutSingle) {
                (void)cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(quant_matmul_mma_hilo_kernel<WType, BN, false>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                carvedOutSingle = true;
            }
            dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + MMA_HL_BM - 1) / MMA_HL_BM),
                      static_cast<unsigned>((static_cast<size_t>(n) + BN - 1) / BN));
            quant_matmul_mma_hilo_kernel<WType, BN, false><<<grid, MMA_HL_THREADS, 0, stream>>>(
                W, xq, xsc, nullptr, nullptr, y, rows, n, cols, blocksPerRow);
        };
        if (n <= 32) {
            run(std::integral_constant<int, 32>{});
        } else if (n <= MMA_HL_BN) {
            run(std::integral_constant<int, MMA_HL_BN>{});
        } else if (n <= 96) {
            run(std::integral_constant<int, 96>{});
        } else if (n <= MMA_Q8_BN || n > MMA_Q8_ONE_TILE_ROWS) {
            run(std::integral_constant<int, MMA_Q8_BN>{});
        } else {
            run(std::integral_constant<int, MMA_Q8_ONE_TILE_ROWS>{});
        }
    } else if (n <= 32) {
        dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + MMA_HL_BM - 1) / MMA_HL_BM),
                  static_cast<unsigned>((static_cast<size_t>(n) + 31) / 32));
        quant_matmul_mma_hilo_kernel<WType, 32><<<grid, MMA_HL_THREADS, 0, stream>>>(
            W, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow);
    } else {
        static bool carvedOut = false;
        if (!carvedOut) {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(quant_matmul_mma_hilo_kernel<WType, MMA_HL_BN>),
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            carvedOut = true;
        }
        dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + MMA_HL_BM - 1) / MMA_HL_BM),
                  static_cast<unsigned>((static_cast<size_t>(n) + MMA_HL_BN - 1) / MMA_HL_BN));
        quant_matmul_mma_hilo_kernel<WType, MMA_HL_BN><<<grid, MMA_HL_THREADS, 0, stream>>>(
            W, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow);
    }
    return cudaGetLastError();
}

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
    if (!qData || !superScalesF16 || !subScales || !x || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    const K4RawWeights W{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8};
    return launchBatchF32(W, x, y, rows, n, cols, blocksPerRow, stream);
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
    if (!qData || !superScalesF16 || !subScales || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    const K4RawWeights W{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8};
    return launchBatchDp4a(W, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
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
    if (!qData || !superScalesF16 || !subScales || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    const K4RawWeights W{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8};
    return launchBatchMMA(W, qData, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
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
    if (!qData || !superScalesF16 || !subScales || !x || !xq || !xsc || (xq2 == nullptr) != (xsc2 == nullptr) || !y ||
        rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    const K4RawWeights W{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8};
    return launchBatchMMAHilo(W, qData, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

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

} // extern "C"

// --- Raw level-table batched launchers ---
//
// `format` is TABLE_NQ4 or TABLE_TQ and `group` its scale group in columns.
// nq4 block data must be 16-byte aligned (one block per uint4); tq super-blocks
// 4-byte aligned (one word at a time).

static bool tableBatchArgsValid(const uint8_t* qData, const uint16_t* scales, int format, int group, int rows, int n, int cols, int blocksPerRow) {
    const uintptr_t align = format == TABLE_TQ ? 3 : 15;
    return qData && scales && table_group_valid(format, group) && rows > 0 && n > 0 && cols > 0 &&
           blocksPerRow > 0 && (reinterpret_cast<uintptr_t>(qData) & align) == 0;
}

// Calls `launch` with the weight view for `format`.
template <typename Launch>
static int withTableWeights(const uint8_t* qData, const uint16_t* scalesBf16, int format, int group, int cols, int blocksPerRow, Launch launch) {
    const int groupsPerRow = (cols + group - 1) / group;
    const int groupShift = __builtin_ctz(group >> 5);
    if (format == TABLE_TQ) {
        return launch(TqRawWeights{qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 7) >> 3});
    }
    return launch(Nq4RawWeights{qData, scalesBf16, groupsPerRow, groupShift});
}

extern "C" {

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
    return withTableWeights(qData, scalesBf16, format, group, cols, blocksPerRow, [&](auto W) {
        return launchBatchF32(W, x, y, rows, n, cols, blocksPerRow, stream);
    });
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
    return withTableWeights(qData, scalesBf16, format, group, cols, blocksPerRow, [&](auto W) {
        return launchBatchMMAHilo(W, qData, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
    });
}

} // extern "C"
