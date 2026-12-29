#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include "mma_utils.h"
#include "k6_dot.h"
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

struct K6RawWeights {
    const uint8_t* q;
    const uint16_t* superScales;
    const uint8_t* subScales;
    int superBlocksPerRow;
};

struct Q4RawWeights {
    const uint8_t* q;
    const uint16_t* scalesF16;
};

struct Q8TableRawWeights {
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

template <int kBits>
struct TcRawWeights {
    const uint8_t* q;
    const uint16_t* scalesBf16;
    int groupsPerRow;
    int groupShift; // log2(group / 32): blocks per scale group
    int blocks64PerRow;
};

struct Aq4RawWeights {
    const uint8_t* q;
    const uint16_t* scalesF16;
    const uint16_t* biasF16;
    int groupsPerRow;
    int groupShift; // log2(group / 32): blocks per scale group
    int form;       // 0 = offset (b = raw * a), 1 = min (b = raw)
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

// Unpacks 4 packed bytes (8 unsigned 4-bit nibbles, low nibble first) into
// 8 signed int8 values in [0..15] in two uint32_t words.
__device__ __forceinline__ void qb_unpack_u4x8_to_s8x8(uint32_t w, uint32_t& out0, uint32_t& out1) {
    const uint32_t e = w & 0x0F0F0F0Fu;
    const uint32_t o = (w >> 4) & 0x0F0F0F0Fu;
    out0 = __byte_perm(e, o, 0x5140);
    out1 = __byte_perm(e, o, 0x7362);
}

__device__ __forceinline__ void qb_unpack_u4_levels(const uint4& qv, uint4& lo, uint4& hi) {
    qb_unpack_u4x8_to_s8x8(qv.x, lo.x, lo.y);
    qb_unpack_u4x8_to_s8x8(qv.y, lo.z, lo.w);
    qb_unpack_u4x8_to_s8x8(qv.z, hi.x, hi.y);
    qb_unpack_u4x8_to_s8x8(qv.w, hi.z, hi.w);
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
constexpr bool kRawPacked<K6RawWeights> = true;
template <>
constexpr bool kRawPacked<Q4RawWeights> = true;
template <>
constexpr bool kRawPacked<Q8TableRawWeights> = true;
template <>
constexpr bool kRawPacked<Nq4RawWeights> = true;
template <>
constexpr bool kRawPacked<TqRawWeights> = true;
template <>
constexpr bool kRawPacked<TcRawWeights<2>> = true;
template <>
constexpr bool kRawPacked<TcRawWeights<3>> = true;
template <>
constexpr bool kRawPacked<Aq4RawWeights> = true;

template <typename W>
constexpr bool kWantsRht64 = false;
template <>
constexpr bool kWantsRht64<TcRawWeights<2>> = true;
template <>
constexpr bool kWantsRht64<TcRawWeights<3>> = true;

template <typename W>
constexpr bool kHasAffineBias = false;
template <>
constexpr bool kHasAffineBias<Aq4RawWeights> = true;

// Tc raw metadata uses bit 17 to keep out-of-range prefetches at zero weight.
constexpr uint32_t TC_RAW_INVALID_META = 1u << 17;

__device__ __forceinline__ bool qb_fetch_block(const CachedInt8Weights& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const float sc = __ldg(W.scales + blk);
    if (sc == 0.0f) return false;
    scale = sc;
    const uint4* p = reinterpret_cast<const uint4*>(W.q + blk * 32);
    lo = __ldg(p);
    hi = __ldg(p + 1);
    return true;
}

__device__ __forceinline__ bool qb_fetch_block(const K4RawWeights& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const uint8_t u6 = __ldg(W.subScales + blk) & 0x3Fu;
    const float super = qb_f16_to_f32(__ldg(W.superScales + (size_t)row * W.superBlocksPerRow + (gb >> 3)));
    if (super == 0.0f || u6 == 0) return false;
    scale = super * (static_cast<float>(u6) * (1.0f / 32.0f));
    qb_unpack_block4_pair(W.q + blk * 16, lo, hi);
    return true;
}

__device__ __forceinline__ bool qb_fetch_block(const K6RawWeights& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const uint8_t u6 = __ldg(W.subScales + blk) & 0x3Fu;
    const float super = qb_f16_to_f32(__ldg(W.superScales + (size_t)row * W.superBlocksPerRow + (gb >> 3)));
    if (super == 0.0f || u6 == 0) return false;
    scale = super * (static_cast<float>(u6) * (1.0f / 32.0f));
    const uint2* p = reinterpret_cast<const uint2*>(W.q + blk * QD_K6_BLOCK_BYTES);
    const uint2 v0 = __ldg(p);
    const uint2 v1 = __ldg(p + 1);
    const uint2 v2 = __ldg(p + 2);
    lo = qd_k6_unpack16(v0.x, v0.y, v1.x);
    hi = qd_k6_unpack16(v1.y, v2.x, v2.y);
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

__device__ __forceinline__ bool qb_fetch_block(const Q8TableRawWeights& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const float sc = qb_f16_to_f32(__ldg(W.scalesF16 + blk));
    if (sc == 0.0f) return false;
    scale = sc;
    const uint4* p = reinterpret_cast<const uint4*>(W.q + blk * 32);
    lo = __ldg(p);
    hi = __ldg(p + 1);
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

__device__ __forceinline__ QbRawBlock qb_raw_load(const K6RawWeights& W, int row, int gb, int blocksPerRow) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const uint2* p = reinterpret_cast<const uint2*>(W.q + blk * QD_K6_BLOCK_BYTES);
    const uint2 v0 = __ldg(p);
    const uint2 v1 = __ldg(p + 1);
    const uint2 v2 = __ldg(p + 2);
    QbRawBlock r;
    r.a = make_uint4(v0.x, v0.y, v1.x, v1.y);
    r.b = make_uint4(v2.x, v2.y, 0, 0);
    r.meta = (uint32_t)(__ldg(W.subScales + blk) & 0x3Fu) |
             ((uint32_t)__ldg(W.superScales + (size_t)row * W.superBlocksPerRow + (gb >> 3)) << 8);
    return r;
}

__device__ __forceinline__ bool qb_raw_finish(const K6RawWeights&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    const uint32_t u6 = r.meta & 0xFFu;
    const float super = qb_f16_to_f32((uint16_t)(r.meta >> 8));
    if (super == 0.0f || u6 == 0) return false;
    scale = super * (static_cast<float>(u6) * (1.0f / 32.0f));
    lo = qd_k6_unpack16(r.a.x, r.a.y, r.a.z);
    hi = qd_k6_unpack16(r.a.w, r.b.x, r.b.y);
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

__device__ __forceinline__ QbRawBlock qb_raw_load(const Q8TableRawWeights& W, int row, int gb, int blocksPerRow) {
    const size_t blk = (size_t)row * blocksPerRow + gb;
    const uint4* p = reinterpret_cast<const uint4*>(W.q + blk * 32);
    QbRawBlock r;
    r.a = __ldg(p);
    r.b = __ldg(p + 1);
    r.meta = __ldg(W.scalesF16 + blk);
    return r;
}

__device__ __forceinline__ bool qb_raw_finish(const Q8TableRawWeights&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    const float sc = qb_f16_to_f32((uint16_t)r.meta);
    if (sc == 0.0f) return false;
    scale = sc;
    lo = r.a;
    hi = r.b;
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

template <int kBits>
__device__ __forceinline__ QbRawBlock qb_raw_load(const TcRawWeights<kBits>& W, int row, int gb, int) {
    constexpr size_t kBlockBytes = (kBits == 2) ? TC2_BLOCK_BYTES : TC3_BLOCK_BYTES;
    QbRawBlock r;
    const uint8_t* blk = W.q + ((size_t)row * W.blocks64PerRow + (gb >> 1)) * kBlockBytes;
    if constexpr (kBits == 2) {
        r.a = __ldg(reinterpret_cast<const uint4*>(blk));
        r.b = make_uint4(0, 0, 0, 0);
    } else {
        const uint2* p = reinterpret_cast<const uint2*>(blk);
        const uint2 a = __ldg(p);
        const uint2 b = __ldg(p + 1);
        const uint2 c = __ldg(p + 2);
        r.a = make_uint4(a.x, a.y, b.x, b.y);
        r.b = make_uint4(c.x, c.y, 0, 0);
    }
    // Bits 0..15 hold the bf16 scale and bit 16 selects the odd 32-column half.
    r.meta = (uint32_t)__ldg(W.scalesBf16 + (size_t)row * W.groupsPerRow + (gb >> W.groupShift)) |
             ((uint32_t)(gb & 1) << 16);
    return r;
}

template <int kBits>
__device__ __forceinline__ bool qb_raw_finish(const TcRawWeights<kBits>&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    if ((r.meta & TC_RAW_INVALID_META) != 0) return false;
    scale = table_bf16_to_f32((uint16_t)r.meta);
    const bool odd = ((r.meta >> 16) & 1u) != 0;
    if constexpr (kBits == 2) {
        if (odd) {
            lo = tc2_weights16_pair(r.a.z, r.a.w);
            hi = tc2_weights16_pair(r.a.w, r.a.x);
        } else {
            lo = tc2_weights16_pair(r.a.x, r.a.y);
            hi = tc2_weights16_pair(r.a.y, r.a.z);
        }
    } else {
        if (odd) {
            lo = tc3_weights16_pair(r.a.w, r.b.x);
            hi = tc3_weights16_pair(__funnelshift_r(r.b.x, r.b.y, 16),
                                    __funnelshift_r(r.b.y, r.a.x, 16));
        } else {
            lo = tc3_weights16_pair(r.a.x, r.a.y);
            hi = tc3_weights16_pair(__funnelshift_r(r.a.y, r.a.z, 16),
                                    __funnelshift_r(r.a.z, r.a.w, 16));
        }
    }
    return true;
}

template <int kBits>
__device__ __forceinline__ bool qb_fetch_block(const TcRawWeights<kBits>& W, int row, int gb, int blocksPerRow, float& scale, uint4& lo, uint4& hi) {
    const QbRawBlock r = qb_raw_load(W, row, gb, blocksPerRow);
    return qb_raw_finish(W, r, scale, lo, hi);
}

__device__ __forceinline__ QbRawBlock qb_raw_load(const Aq4RawWeights& W, int row, int gb, int blocksPerRow) {
    QbRawBlock r;
    r.a = __ldg(reinterpret_cast<const uint4*>(W.q + ((size_t)row * blocksPerRow + gb) * 16));
    r.b = make_uint4(0, 0, 0, 0);
    const size_t gi = (size_t)row * W.groupsPerRow + (gb >> W.groupShift);
    r.meta = static_cast<uint32_t>(__ldg(W.scalesF16 + gi)) |
             (static_cast<uint32_t>(__ldg(W.biasF16 + gi)) << 16);
    return r;
}

__device__ __forceinline__ float qb_raw_bias(const Aq4RawWeights& W, const QbRawBlock& r, float scale) {
    const float raw = qb_f16_to_f32(static_cast<uint16_t>(r.meta >> 16));
    return (W.form == 0) ? (raw * scale) : raw;
}

template <typename WType>
__device__ __forceinline__ float qb_raw_bias(const WType&, const QbRawBlock&, float) {
    return 0.0f;
}

__device__ __forceinline__ bool qb_raw_finish(const Aq4RawWeights&, const QbRawBlock& r, float& scale, uint4& lo, uint4& hi) {
    scale = qb_f16_to_f32(static_cast<uint16_t>(r.meta & 0xFFFFu));
    qb_unpack_u4_levels(r.a, lo, hi);
    return true;
}

__device__ __forceinline__ bool qb_fetch_block_affine(
    const Aq4RawWeights& W, int row, int gb, int blocksPerRow,
    float& scale, float& bias, uint4& lo, uint4& hi
) {
    const QbRawBlock r = qb_raw_load(W, row, gb, blocksPerRow);
    qb_raw_finish(W, r, scale, lo, hi);
    bias = qb_raw_bias(W, r, scale);
    return (scale != 0.0f) || (bias != 0.0f);
}

template <typename WType>
__device__ __forceinline__ bool qb_fetch_block_affine(
    const WType& W, int row, int gb, int blocksPerRow,
    float& scale, float& bias, uint4& lo, uint4& hi
) {
    bias = 0.0f;
    return qb_fetch_block(W, row, gb, blocksPerRow, scale, lo, hi);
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
        if constexpr (kWantsRht64<WType>) {
            const int n64 = cLen / 64;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int nWarps = blockDim.x >> 5;
            for (int job = warp; job < TILE_N * n64; job += nWarps) {
                const int lnl = job / n64;
                const int b64 = job % n64;
                float v0 = xsh[lnl][b64 * 64 + lane];
                float v1 = xsh[lnl][b64 * 64 + 32 + lane];
                rht64_warp_forward(v0, v1, lane);
                xsh[lnl][b64 * 64 + lane] = v0;
                xsh[lnl][b64 * 64 + 32 + lane] = v1;
            }
            __syncthreads();
        }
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

// Gated activation for fused gate+up MMA epilogues: 1 = SiLU, 2 = GELU (tanh
// approximation matching gelu_mul_f32_kernel and df_act_mul_quant_kernel).
template <int FusedAct>
__device__ __forceinline__ float qb_apply_glu(float g, float u) {
    if constexpr (FusedAct == 1) {
        return (g * (1.0f / (1.0f + __expf(-g)))) * u;
    } else {
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        const float act = 0.5f * g * (1.0f + static_cast<float>(tanh(static_cast<double>(inner))));
        return act * u;
    }
}

#if __CUDA_ARCH__ >= 800
// Reduces the 8 int8 activation codes held by each lane in a 4-lane column
// group (g = lane >> 2, t = lane & 3) into per-block sums and broadcasts the
// two column sums (2*t, 2*t + 1) matching m16n8k32 output lanes.
__device__ __forceinline__ void qb_xsum_pair(uint32_t b0, uint32_t b1, int t, float& xsum0, float& xsum1) {
    int xsCol = __dp4a(0x01010101, static_cast<int>(b0),
                       __dp4a(0x01010101, static_cast<int>(b1), 0));
    xsCol += __shfl_xor_sync(0xffffffffu, xsCol, 1);
    xsCol += __shfl_xor_sync(0xffffffffu, xsCol, 2);
    const float xsColF = static_cast<float>(xsCol);
    xsum0 = __shfl_sync(0xffffffffu, xsColF, 8 * t);
    xsum1 = __shfl_sync(0xffffffffu, xsColF, 8 * t + 4);
}
#endif

// Lo selects the second (residual) activation term; without it the kernel is
// the plain Q8 activation product over the same tiling. FusedAct = 1 (SiLU) or
// 2 (GELU) pairs gate (mi=0) and up (mi=1) for 32 output rows per CTA and
// optionally quantizes the activated epilogue straight into (outXq, outXsc).
// Two resident CTAs per SM, not the three the register file would allow: the
// deeper weight prefetch and the wide scale reads need the registers more than
// a third CTA needs the occupancy.
template <typename WType, int TILE_BN, bool Lo = true, int FusedAct = 0>
__global__ void __launch_bounds__(MMA_HL_THREADS, 2) quant_matmul_mma_hilo_kernel(
    WType W,
    WType W_up,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    const int8_t* __restrict__ xq2,
    const float* __restrict__ xsc2,
    float* __restrict__ y,
    int8_t* __restrict__ outXq,
    float* __restrict__ outXsc,
    int rows,
    int n,
    int cols,
    int blocksPerRow
) {
#if __CUDA_ARCH__ >= 800
    static_assert(FusedAct == 0 || !Lo, "fused gate+up runs on single-term activations");
    constexpr int THREADS = MMA_HL_THREADS;
    constexpr int NI = TILE_BN / 16;
    constexpr int OUT_BM = FusedAct ? (MMA_HL_BM / 2) : MMA_HL_BM;
    constexpr bool HAS_BIAS = kHasAffineBias<WType>;
    __shared__ __align__(16) union {
        struct {
            int8_t ws[2][MMA_HL_BM][MMA_HL_LDS];
            int8_t xs[2][TILE_BN][MMA_HL_LDS];
        } tiles;
        float ep[FusedAct ? TILE_BN : 1][FusedAct ? (MMA_HL_BM / 2 + 1) : 1];
    } smem;
    auto& ws = smem.tiles.ws;
    auto& xs = smem.tiles.xs;
    constexpr int LO_TILE = Lo ? TILE_BN : 1;
    __shared__ __align__(16) int8_t xs2[2][LO_TILE][MMA_HL_LDS];
    static_assert(MMA_HL_KB == 2, "the scale layouts below pair the two blocks of a k-tile");
    // Scales are laid out so that the fragment loop fetches them in wide reads:
    // a weight row's two block scales sit together, and so do the two block
    // scales of an activation row pair.
    __shared__ __align__(16) float wsc[2][MMA_HL_BM][MMA_HL_KB];
    __shared__ __align__(16) float wbi[HAS_BIAS ? 2 : 1][HAS_BIAS ? MMA_HL_BM : 1][MMA_HL_KB];
    __shared__ __align__(16) float xss[2][TILE_BN / 2][MMA_HL_KB][2];
    __shared__ __align__(16) float xss2[2][Lo ? TILE_BN / 2 : 1][MMA_HL_KB][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warpM = (warp >> 1) * 32;
    const int warpN = (warp & 1) * (TILE_BN / 2);
    const int mBase = blockIdx.x * OUT_BM;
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
                const int r = c / MMA_HL_KB;
                const bool isUp = (FusedAct != 0) && (((r >> 4) & 1) != 0);
                const int outRow = (FusedAct != 0) ? (((r >> 5) << 4) | (r & 15)) : r;
                const int gr = mBase + outRow;
                const int gb = kt * MMA_HL_KB + c % MMA_HL_KB;
                if (c < MMA_HL_BM * MMA_HL_KB && gr < rows && gb < blocksPerRow) {
                    wpf[i] = qb_raw_load(isUp ? W_up : W, gr, gb, blocksPerRow);
                } else {
                    wpf[i].a = make_uint4(0, 0, 0, 0);
                    wpf[i].b = make_uint4(0, 0, 0, 0);
                    wpf[i].meta = kWantsRht64<WType> ? TC_RAW_INVALID_META : 0;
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
                if constexpr (HAS_BIAS) {
                    wbi[stage][r][j] = qb_raw_bias(W, wpf[i], scale);
                }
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
        float2 wbv2[HAS_BIAS ? 2 : 1][HAS_BIAS ? 2 : 1];
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            const int r0 = warpM + mi * 16 + g;
            wsv2[mi][0] = *reinterpret_cast<const float2*>(&wsc[s][r0][0]);
            wsv2[mi][1] = *reinterpret_cast<const float2*>(&wsc[s][r0 + 8][0]);
            if constexpr (HAS_BIAS) {
                wbv2[mi][0] = *reinterpret_cast<const float2*>(&wbi[s][r0][0]);
                wbv2[mi][1] = *reinterpret_cast<const float2*>(&wbi[s][r0 + 8][0]);
            }
        }
#pragma unroll
        for (int j = 0; j < MMA_HL_KB; j++) {
            if (j >= kbValid) break;
            unsigned a[2][4], b[NI][2];
            float wsv[2][2], xsv[NI][2];
            float wbv[HAS_BIAS ? 2 : 1][HAS_BIAS ? 2 : 1];
            float xsum[HAS_BIAS ? NI : 1][HAS_BIAS ? 2 : 1];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int rowA = warpM + mi * 16 + (lane & 15);
                const int colA = j * 32 + (lane & 16);
                qb_ldmatrix_x4(a[mi], &ws[s][rowA][qb_swizzle_64(rowA, colA)]);
                wsv[mi][0] = j == 0 ? wsv2[mi][0].x : wsv2[mi][0].y;
                wsv[mi][1] = j == 0 ? wsv2[mi][1].x : wsv2[mi][1].y;
                if constexpr (HAS_BIAS) {
                    wbv[mi][0] = j == 0 ? wbv2[mi][0].x : wbv2[mi][0].y;
                    wbv[mi][1] = j == 0 ? wbv2[mi][1].x : wbv2[mi][1].y;
                }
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
                if constexpr (HAS_BIAS) {
                    qb_xsum_pair(b[ni][0], b[ni][1], t, xsum[ni][0], xsum[ni][1]);
                }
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
                    if constexpr (HAS_BIAS) {
                        acc[mi][ni][0] = fmaf(xsv[ni][0], fmaf(wsv[mi][0], (float)c0, wbv[mi][0] * xsum[ni][0]), acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(xsv[ni][1], fmaf(wsv[mi][0], (float)c1, wbv[mi][0] * xsum[ni][1]), acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(xsv[ni][0], fmaf(wsv[mi][1], (float)c2, wbv[mi][1] * xsum[ni][0]), acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(xsv[ni][1], fmaf(wsv[mi][1], (float)c3, wbv[mi][1] * xsum[ni][1]), acc[mi][ni][3]);
                    } else {
                        acc[mi][ni][0] = fmaf(wsv[mi][0] * xsv[ni][0], (float)c0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(wsv[mi][0] * xsv[ni][1], (float)c1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(wsv[mi][1] * xsv[ni][0], (float)c2, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(wsv[mi][1] * xsv[ni][1], (float)c3, acc[mi][ni][3]);
                    }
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
                    if constexpr (HAS_BIAS) {
                        qb_xsum_pair(b[ni][0], b[ni][1], t, xsum[ni][0], xsum[ni][1]);
                    }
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
                        if constexpr (HAS_BIAS) {
                            acc[mi][ni][0] = fmaf(xsv[ni][0], fmaf(wsv[mi][0], (float)d0, wbv[mi][0] * xsum[ni][0]), acc[mi][ni][0]);
                            acc[mi][ni][1] = fmaf(xsv[ni][1], fmaf(wsv[mi][0], (float)d1, wbv[mi][0] * xsum[ni][1]), acc[mi][ni][1]);
                            acc[mi][ni][2] = fmaf(xsv[ni][0], fmaf(wsv[mi][1], (float)d2, wbv[mi][1] * xsum[ni][0]), acc[mi][ni][2]);
                            acc[mi][ni][3] = fmaf(xsv[ni][1], fmaf(wsv[mi][1], (float)d3, wbv[mi][1] * xsum[ni][1]), acc[mi][ni][3]);
                        } else {
                            acc[mi][ni][0] = fmaf(wsv[mi][0] * xsv[ni][0], (float)d0, acc[mi][ni][0]);
                            acc[mi][ni][1] = fmaf(wsv[mi][0] * xsv[ni][1], (float)d1, acc[mi][ni][1]);
                            acc[mi][ni][2] = fmaf(wsv[mi][1] * xsv[ni][0], (float)d2, acc[mi][ni][2]);
                            acc[mi][ni][3] = fmaf(wsv[mi][1] * xsv[ni][1], (float)d3, acc[mi][ni][3]);
                        }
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

    if constexpr (FusedAct == 0) {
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
    } else {
        if (outXq != nullptr) {
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int localRow = (warpM >> 1) + g + (e >> 1) * 8;
                    const int localCol = warpN + ni * 8 + t * 2 + (e & 1);
                    smem.ep[localCol][localRow] =
                        qb_apply_glu<FusedAct>(acc[0][ni][e], acc[1][ni][e]);
                }
            }
            __syncthreads();
            const int outBlocksPerRow = rows >> 5;
            for (int localCol = warp; localCol < TILE_BN; localCol += 4) {
                const int col = nBase + localCol;
                if (col >= n || mBase >= rows) continue;
                const float v = smem.ep[localCol][lane];
                const float maxAbs = qb_warp_max_abs(fabsf(v));
                const float scale = maxAbs / 127.0f;
                const size_t blk = static_cast<size_t>(col) * outBlocksPerRow + (mBase >> 5);
                if (lane == 0) outXsc[blk] = scale;
                float qf = (scale > 0.0f) ? (v / scale) : 0.0f;
                qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                outXq[blk * 32 + lane] = static_cast<int8_t>(__float2int_rn(qf));
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int m = mBase + (warpM >> 1) + g + (e >> 1) * 8;
                    const int nn = nBase + warpN + ni * 8 + t * 2 + (e & 1);
                    if (m < rows && nn < n) {
                        y[(size_t)nn * rows + m] =
                            qb_apply_glu<FusedAct>(acc[0][ni][e], acc[1][ni][e]);
                    }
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

// Few-row tensor-core GEMM for single-term batches of up to 32 activation
// rows, over packed 4-bit weights with 16-byte blocks (nq4, q4, k4, and aq4).
//
// The 64-row tile kernel above stages decoded weights in shared memory behind
// two block barriers per 64 columns. With 32 or fewer activation rows its
// per-tile work is a handful of MMAs, so each CTA waits on memory with only a
// few KB in flight, and 64-row tiles leave SMs idle on narrow projections.
// Here a CTA owns 16 (or 32) weight rows and its four warps split K. Each warp
// streams raw packed blocks into its own cp.async ring, so only __syncwarp
// orders the ring and up to three stages per warp are in flight. A lane
// decodes its weight fragment straight from the ring into MMA registers.
//
// k order inside a block: lane t's A word is packed byte 4t..4t+3, which holds
// elements 8t..8t+7. The MMA reads a0 (k 4t..4t+3) and a2 (k 16+4t..16+4t+3)
// from it, so k = 4t+i is element 8t+i and k = 16+4t+i is element 8t+4+i. The
// B fragment uses the same map, which makes it one 8-byte load of activation
// elements 8t..8t+7. The dot product of a block does not depend on k order.
#define FEW_ROWS 16
#define FEW_WARPS 4
#define FEW_UNIT 4                        // blocks per ring stage
#define FEW_STAGES 3                      // two stages in flight per warp, and three CTAs fit an SM
#define FEW_WROW (FEW_UNIT * 16)          // chunks are swizzled by few_chunk, so rows need no padding
#define FEW_SWORDS 3                      // scale words per row and stage: four u16 scales from any alignment

template <typename W>
struct FewFormat {
    static constexpr bool kOk = false;
    static constexpr bool kIsK4 = false;
    static constexpr bool kHasBias = false;
    static constexpr int kSWords = FEW_SWORDS;
};

template <>
struct FewFormat<Nq4RawWeights> {
    static constexpr bool kOk = true;
    static constexpr bool kIsK4 = false;
    static constexpr bool kHasBias = false;
    static constexpr int kSWords = FEW_SWORDS;
    __host__ __device__ static const uint8_t* q(const Nq4RawWeights& w) { return w.q; }
    __host__ __device__ static const uint16_t* scales(const Nq4RawWeights& w) { return w.scalesBf16; }
    __host__ __device__ static int scalesPerRow(const Nq4RawWeights& w, int) { return w.groupsPerRow; }
    __host__ __device__ static int groupShift(const Nq4RawWeights& w) { return w.groupShift; }
    __device__ static float scale(uint16_t raw) { return table_bf16_to_f32(raw); }
    __device__ static void decode(uint32_t word, uint32_t& first4, uint32_t& last4) { nq4_levels8(word, first4, last4); }
};

template <>
struct FewFormat<Q4RawWeights> {
    static constexpr bool kOk = true;
    static constexpr bool kIsK4 = false;
    static constexpr bool kHasBias = false;
    static constexpr int kSWords = FEW_SWORDS;
    __host__ __device__ static const uint8_t* q(const Q4RawWeights& w) { return w.q; }
    __host__ __device__ static const uint16_t* scales(const Q4RawWeights& w) { return w.scalesF16; }
    __host__ __device__ static int scalesPerRow(const Q4RawWeights&, int blocksPerRow) { return blocksPerRow; }
    __host__ __device__ static int groupShift(const Q4RawWeights&) { return 0; }
    __device__ static float scale(uint16_t raw) { return qb_f16_to_f32(raw); }
    __device__ static void decode(uint32_t word, uint32_t& first4, uint32_t& last4) { qb_unpack_s4x8_to_s8x8(word, first4, last4); }
};

// K4 shares the 16-byte 4-bit block layout with Q4 and packs one 4-byte
// super-scale word + two 4-byte sub-scale words into the same FEW_SWORDS (12B)
// per-row stage slot, since all four blocks of a stage lie inside one 8-block
// super-block (`gb0 >> 3` is constant across j = 0..3).
template <>
struct FewFormat<K4RawWeights> {
    static constexpr bool kOk = true;
    static constexpr bool kIsK4 = true;
    static constexpr bool kHasBias = false;
    static constexpr int kSWords = FEW_SWORDS;
    __host__ __device__ static const uint8_t* q(const K4RawWeights& w) { return w.q; }
    __host__ __device__ static const uint16_t* scales(const K4RawWeights& w) { return w.superScales; }
    __host__ __device__ static int scalesPerRow(const K4RawWeights& w, int) { return w.superBlocksPerRow; }
    __host__ __device__ static int groupShift(const K4RawWeights&) { return 3; }
    __device__ static float scale(uint16_t raw) { return qb_f16_to_f32(raw); }
    __device__ static void decode(uint32_t word, uint32_t& first4, uint32_t& last4) { qb_unpack_s4x8_to_s8x8(word, first4, last4); }
};

// Aq4 shares the 16-byte 4-bit block layout with unsigned [0..15] nibbles and
// pairs each row's FEW_SWORDS scale words with FEW_SWORDS bias words (24B per
// row and stage) so group sizes from 32 up to 256+ stream through cp.async.
template <>
struct FewFormat<Aq4RawWeights> {
    static constexpr bool kOk = true;
    static constexpr bool kIsK4 = false;
    static constexpr bool kHasBias = true;
    static constexpr int kSWords = FEW_SWORDS * 2;
    __host__ __device__ static const uint8_t* q(const Aq4RawWeights& w) { return w.q; }
    __host__ __device__ static const uint16_t* scales(const Aq4RawWeights& w) { return w.scalesF16; }
    __host__ __device__ static int scalesPerRow(const Aq4RawWeights& w, int) { return w.groupsPerRow; }
    __host__ __device__ static int groupShift(const Aq4RawWeights& w) { return w.groupShift; }
    __device__ static float scale(uint16_t raw) { return qb_f16_to_f32(raw); }
    __device__ static void decode(uint32_t word, uint32_t& first4, uint32_t& last4) { qb_unpack_u4x8_to_s8x8(word, first4, last4); }
};

template <typename WType>
__host__ static bool fewScalePtrsAligned(const WType& W, int rows, int blocksPerRow, int& scaleCount, int& subCount) {
    using F = FewFormat<WType>;
    if constexpr (F::kIsK4) {
        const long long supC = (long long)rows * W.superBlocksPerRow;
        const long long subC = (long long)rows * blocksPerRow;
        if (supC >= (1LL << 30) || subC >= (1LL << 30) ||
            (reinterpret_cast<uintptr_t>(W.superScales) & 3) != 0 ||
            (reinterpret_cast<uintptr_t>(W.subScales) & 3) != 0) {
            return false;
        }
        scaleCount = static_cast<int>(supC);
        subCount = static_cast<int>(subC);
        return true;
    } else {
        const long long sc = (long long)rows * F::scalesPerRow(W, blocksPerRow);
        if (sc >= (1LL << 30) || (reinterpret_cast<uintptr_t>(F::scales(W)) & 3) != 0) {
            return false;
        }
        if constexpr (F::kHasBias) {
            if ((reinterpret_cast<uintptr_t>(W.biasF16) & 3) != 0) {
                return false;
            }
        }
        scaleCount = static_cast<int>(sc);
        subCount = 0;
        return true;
    }
}

__device__ __forceinline__ void few_cp_async4(unsigned dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}

template <typename WType, int FusedAct = 0>
__device__ __forceinline__ void few_issue_scale_word(
    unsigned dst,
    const WType& W,
    const WType& W_up,
    bool isUp,
    int gr,
    int sw,
    int gb0,
    int spr,
    int gs,
    int blocksPerRow,
    int scaleCount,
    int subCount
) {
    using F = FewFormat<WType>;
    if constexpr (F::kIsK4) {
        if (sw == 0) {
            const uint16_t* sup = (FusedAct != 0 && isUp) ? W_up.superScales : W.superScales;
            const int e = (gr * spr + (gb0 >> 3)) & ~1;
            const int bytes = e + 2 <= scaleCount ? 4 : (e < scaleCount ? 2 : 0);
            few_cp_async4(dst, sup + (bytes ? e : 0), bytes);
        } else {
            const uint8_t* sub = (FusedAct != 0 && isUp) ? W_up.subScales : W.subScales;
            const int b = ((gr * blocksPerRow + gb0) & ~3) + (sw - 1) * 4;
            const int rem = subCount - b;
            const int bytes = rem >= 4 ? 4 : (rem > 0 ? rem : 0);
            few_cp_async4(dst, sub + (bytes ? b : 0), bytes);
        }
    } else if constexpr (F::kHasBias) {
        (void)blocksPerRow;
        (void)subCount;
        const bool isBias = sw >= FEW_SWORDS;
        const int subSw = isBias ? (sw - FEW_SWORDS) : sw;
        // Larger scale groups reuse one (group >= 128) or two (group == 64)
        // 4-byte words across the 4-block stage; skip unused trailing slots.
        if ((gs >= 2 && subSw > 0) || (gs == 1 && subSw == 2)) return;
        const uint16_t* ptr = isBias
            ? ((FusedAct != 0 && isUp) ? W_up.biasF16 : W.biasF16)
            : ((FusedAct != 0 && isUp) ? W_up.scalesF16 : W.scalesF16);
        const int e = (((gr * spr + (gb0 >> gs)) >> 1) + subSw) * 2;
        const int bytes = e + 2 <= scaleCount ? 4 : (e < scaleCount ? 2 : 0);
        few_cp_async4(dst, ptr + (bytes ? e : 0), bytes);
    } else {
        (void)blocksPerRow;
        (void)subCount;
        const uint16_t* sc = (FusedAct != 0 && isUp) ? F::scales(W_up) : F::scales(W);
        const int e = (((gr * spr + (gb0 >> gs)) >> 1) + sw) * 2;
        const int bytes = e + 2 <= scaleCount ? 4 : (e < scaleCount ? 2 : 0);
        few_cp_async4(dst, sc + (bytes ? e : 0), bytes);
    }
}

template <typename WType>
__device__ __forceinline__ float few_read_scale(
    const uint16_t* sc,
    int slot,
    int odd,
    int subOff,
    int gq0,
    int sj,
    int j
) {
    using F = FewFormat<WType>;
    if constexpr (F::kIsK4) {
        (void)sj;
        const float sup = qb_f16_to_f32(sc[slot + ((odd + gq0) & 1)]);
        const uint8_t* sub = reinterpret_cast<const uint8_t*>(sc + slot) + 4;
        const uint8_t u6 = sub[subOff + j] & 0x3Fu;
        return sup * (static_cast<float>(u6) * (1.0f / 32.0f));
    } else {
        (void)subOff;
        (void)j;
        return F::scale(sc[slot + ((odd + gq0) & 1) + sj]);
    }
}

template <typename WType>
__device__ __forceinline__ float few_read_bias(
    const WType& W,
    const uint16_t* sc,
    int slot,
    int odd,
    int gq0,
    int sj,
    float scale
) {
    using F = FewFormat<WType>;
    if constexpr (F::kHasBias) {
        const float raw = qb_f16_to_f32(sc[slot + FEW_SWORDS * 2 + ((odd + gq0) & 1) + sj]);
        return (W.form == 0) ? (raw * scale) : raw;
    } else {
        (void)W;
        (void)sc;
        (void)slot;
        (void)odd;
        (void)gq0;
        (void)sj;
        (void)scale;
        return 0.0f;
    }
}

template <bool HasBias>
__device__ __forceinline__ void few_accum_mma(
    float (&acc)[4],
    const int (&d)[4],
    float ws0,
    float ws1,
    float wb0,
    float wb1,
    float xs0,
    float xs1,
    float xsum0,
    float xsum1
) {
    if constexpr (HasBias) {
        acc[0] = fmaf(xs0, fmaf(ws0, (float)d[0], wb0 * xsum0), acc[0]);
        acc[1] = fmaf(xs1, fmaf(ws0, (float)d[1], wb0 * xsum1), acc[1]);
        acc[2] = fmaf(xs0, fmaf(ws1, (float)d[2], wb1 * xsum0), acc[2]);
        acc[3] = fmaf(xs1, fmaf(ws1, (float)d[3], wb1 * xsum1), acc[3]);
    } else {
        (void)wb0;
        (void)wb1;
        (void)xsum0;
        (void)xsum1;
        acc[0] = fmaf(ws0 * xs0, (float)d[0], acc[0]);
        acc[1] = fmaf(ws0 * xs1, (float)d[1], acc[1]);
        acc[2] = fmaf(ws1 * xs0, (float)d[2], acc[2]);
        acc[3] = fmaf(ws1 * xs1, (float)d[3], acc[3]);
    }
}

// Ring position of 16-byte chunk `j` of tile row `r`. The eight rows a
// fragment word read touches then fall into 32 distinct banks.
__device__ __forceinline__ int few_chunk(int r, int j) {
    return r * FEW_WROW + ((j ^ (r >> 1)) & (FEW_UNIT - 1)) * 16;
}

__device__ __forceinline__ void few_mma(const uint32_t (&a)[4], uint2 b, int (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(0));
}

template <typename WType, int NMT>
__host__ __device__ constexpr int few_stage_bytes() {
    return FEW_ROWS * NMT * (FEW_WROW + FewFormat<WType>::kSWords * 4);
}

template <typename WType, int NCG, int NMT>
__host__ __device__ constexpr int few_smem_bytes() {
    constexpr int ring = FEW_WARPS * FEW_STAGES * few_stage_bytes<WType, NMT>();
    constexpr int reduce = (FEW_WARPS - 1) * NMT * NCG * 4 * 32 * 4;
    return ring > reduce ? ring : reduce;
}

template <typename WType, int NCG, int NMT, int FusedAct = 0>
__global__ void __launch_bounds__(FEW_WARPS * 32, NCG * NMT > 6 ? 2 : 3) quant_matmul_few_kernel(
    WType W,
    WType W_up,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    float* __restrict__ y,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    int scaleCount,
    int subCount
) {
#if __CUDA_ARCH__ >= 800
    static_assert(FusedAct == 0 || NMT == 2, "fused gate+up pairs m=0 (gate) with m=1 (up)");
    using F = FewFormat<WType>;
    constexpr int MR = FEW_ROWS * NMT;
    constexpr int OUT_MR = FusedAct ? FEW_ROWS : MR;
    constexpr int W_BYTES = MR * FEW_WROW;
    constexpr int STAGE_BYTES = few_stage_bytes<WType, NMT>();
    constexpr int W_ITEMS = MR * FEW_UNIT / 32;
    constexpr int S_ITEMS = (MR * F::kSWords + 31) / 32;
    extern __shared__ __align__(16) uint8_t few_smem[];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mBase = blockIdx.x * OUT_MR;
    uint8_t* ring = few_smem + warp * FEW_STAGES * STAGE_BYTES;
    const unsigned ringS = static_cast<unsigned>(__cvta_generic_to_shared(ring));
    const int spr = F::scalesPerRow(W, blocksPerRow);
    const int gs = F::groupShift(W);

    // Warp w takes units w, w + 4, ...: the four warps of a CTA read adjacent
    // 64-byte pieces of each row in step.
    const int nUnits = (blocksPerRow + FEW_UNIT - 1) / FEW_UNIT;
    const int count = warp < nUnits ? (nUnits - warp + FEW_WARPS - 1) / FEW_WARPS : 0;

    // Everything a copy needs but the unit is fixed per thread. Rows past the
    // end are clamped onto the last one; their results are never stored.
    const uint8_t* wSrc[W_ITEMS];
#pragma unroll
    for (int i = 0; i < W_ITEMS; i++) {
        const int c = lane + i * 32;
        const int tr = c / FEW_UNIT;
        const bool isUp = FusedAct != 0 && (tr >= FEW_ROWS);
        const int outRow = FusedAct ? (tr & (FEW_ROWS - 1)) : tr;
        const int row = min(mBase + outRow, rows - 1);
        const uint8_t* qBase = isUp ? F::q(W_up) : F::q(W);
        wSrc[i] = qBase + ((size_t)row * blocksPerRow + c % FEW_UNIT) * 16;
    }
    int sRow[S_ITEMS];
#pragma unroll
    for (int i = 0; i < S_ITEMS; i++) {
        const int c = lane + i * 32;
        const int tr = min(c, MR * F::kSWords - 1) / F::kSWords;
        const int outRow = FusedAct ? (tr & (FEW_ROWS - 1)) : tr;
        sRow[i] = min(mBase + outRow, rows - 1);
    }

    auto issue = [&](int stage, int u) {
        const unsigned base = ringS + stage * STAGE_BYTES;
        const int gb0 = u * FEW_UNIT;
#pragma unroll
        for (int i = 0; i < W_ITEMS; i++) {
            const int c = lane + i * 32;
            const bool v = gb0 + c % FEW_UNIT < blocksPerRow;
            mma_cp_async16_s(base + few_chunk(c / FEW_UNIT, c % FEW_UNIT),
                             v ? wSrc[i] + gb0 * 16 : wSrc[i], v);
        }
#pragma unroll
        for (int i = 0; i < S_ITEMS; i++) {
            const int c = lane + i * 32;
            if (c < MR * F::kSWords) {
                const int tr = c / F::kSWords;
                const bool isUp = FusedAct != 0 && (tr >= FEW_ROWS);
                few_issue_scale_word<WType, FusedAct>(
                    base + W_BYTES + c * 4, W, W_up, isUp, sRow[i], c % F::kSWords,
                    gb0, spr, gs, blocksPerRow, scaleCount, subCount);
            }
        }
    };

    // The activation fragments of a lane: column c*8+g, its B column. The
    // output scales a lane needs belong to columns c*8+2t and c*8+2t+1 and
    // come from the lanes holding those columns. Columns past the end are
    // clamped like the rows.
    const uint2* xPtr[NCG];
    const float* sPtr[NCG];
#pragma unroll
    for (int c = 0; c < NCG; c++) {
        const int col = min(c * 8 + g, n - 1);
        xPtr[c] = reinterpret_cast<const uint2*>(xq + (size_t)col * cols + 8 * t);
        sPtr[c] = xsc + (size_t)col * blocksPerRow;
    }
    // A unit's four scales of a column are one 16-byte load when rows of
    // scales stay 16-byte aligned.
    const bool wideScales = (blocksPerRow % FEW_UNIT) == 0 && (reinterpret_cast<uintptr_t>(xsc) & 15) == 0;
    uint2 xva[FEW_UNIT][NCG], xvb[FEW_UNIT][NCG];
    float xsa[FEW_UNIT][NCG], xsb[FEW_UNIT][NCG];
    auto loadX = [&](uint2 (&xv)[FEW_UNIT][NCG], float (&xs)[FEW_UNIT][NCG], int u) {
        const int gb0 = u * FEW_UNIT;
#pragma unroll
        for (int j = 0; j < FEW_UNIT; j++) {
            // A block past the end reads block 0 again; compute skips it.
            const int gb = gb0 + j < blocksPerRow ? gb0 + j : 0;
#pragma unroll
            for (int c = 0; c < NCG; c++) xv[j][c] = __ldg(xPtr[c] + gb * 4);
        }
        if (wideScales) {
#pragma unroll
            for (int c = 0; c < NCG; c++) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(sPtr[c] + gb0));
                xs[0][c] = v.x;
                xs[1][c] = v.y;
                xs[2][c] = v.z;
                xs[3][c] = v.w;
            }
        } else {
#pragma unroll
            for (int j = 0; j < FEW_UNIT; j++) {
                const int gb = gb0 + j < blocksPerRow ? gb0 + j : 0;
#pragma unroll
                for (int c = 0; c < NCG; c++) xs[j][c] = __ldg(sPtr[c] + gb);
            }
        }
    };

    // Ring offsets of this lane's fragment words and of the u16 scale slot
    // of its rows, before the per-block parts are added.
    int sSlot[NMT][2];
    int sOdd[NMT][2];
    int sSubOff[NMT][2];
#pragma unroll
    for (int m = 0; m < NMT; m++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = m * 16 + g + h * 8;
            const int outRow = FusedAct ? (g + h * 8) : r;
            const int gr = min(mBase + outRow, rows - 1);
            sSlot[m][h] = r * F::kSWords * 2;
            sOdd[m][h] = (gr * spr) & 1;
            sSubOff[m][h] = F::kIsK4 ? ((gr * blocksPerRow) & 3) : 0;
        }
    }

    float acc[NMT][NCG][4];
#pragma unroll
    for (int m = 0; m < NMT; m++)
#pragma unroll
        for (int c = 0; c < NCG; c++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[m][c][e] = 0.0f;

    auto compute = [&](int stage, int u, const uint2 (&xv)[FEW_UNIT][NCG], const float (&xs)[FEW_UNIT][NCG]) {
        const uint8_t* st = ring + stage * STAGE_BYTES + t * 4;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(ring + stage * STAGE_BYTES + W_BYTES);
        // The stage's first scale word starts at an even element, so a row's
        // first scale sits at the parity of its element index.
        const int gq0 = (u * FEW_UNIT) >> gs;
        float wsv[NMT][2];
        float wbv[F::kHasBias ? NMT : 1][F::kHasBias ? 2 : 1];
#pragma unroll
        for (int j = 0; j < FEW_UNIT; j++) {
            if (u * FEW_UNIT + j >= blocksPerRow) break;
            const int sj = ((u * FEW_UNIT + j) >> gs) - gq0;
            uint32_t a[NMT][4];
#pragma unroll
            for (int m = 0; m < NMT; m++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint32_t word = *reinterpret_cast<const uint32_t*>(st + few_chunk(m * 16 + g + h * 8, j));
                    F::decode(word, a[m][h], a[m][h + 2]);
                    if (j == 0 || gs < 2 || F::kIsK4) {
                        wsv[m][h] = few_read_scale<WType>(sc, sSlot[m][h], sOdd[m][h], sSubOff[m][h], gq0, sj, j);
                        if constexpr (F::kHasBias) {
                            wbv[m][h] = few_read_bias(W, sc, sSlot[m][h], sOdd[m][h], gq0, sj, wsv[m][h]);
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NCG; c++) {
                const float xs0 = __shfl_sync(0xffffffffu, xs[j][c], 8 * t);
                const float xs1 = __shfl_sync(0xffffffffu, xs[j][c], 8 * t + 4);
                float xsum0 = 0.0f, xsum1 = 0.0f;
                if constexpr (F::kHasBias) {
                    qb_xsum_pair(xv[j][c].x, xv[j][c].y, t, xsum0, xsum1);
                }
#pragma unroll
                for (int m = 0; m < NMT; m++) {
                    int d[4];
                    few_mma(a[m], xv[j][c], d);
                    float wb0 = 0.0f, wb1 = 0.0f;
                    if constexpr (F::kHasBias) {
                        wb0 = wbv[m][0];
                        wb1 = wbv[m][1];
                    }
                    few_accum_mma<F::kHasBias>(
                        acc[m][c], d, wsv[m][0], wsv[m][1], wb0, wb1, xs0, xs1, xsum0, xsum1);
                }
            }
        }
    };

#pragma unroll
    for (int s = 0; s < FEW_STAGES - 1; s++) {
        if (s < count) issue(s, warp + s * FEW_WARPS);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    if (count > 0) loadX(xva, xsa, warp);

    auto step = [&](int i, const uint2 (&xvCur)[FEW_UNIT][NCG], const float (&xsCur)[FEW_UNIT][NCG],
                    uint2 (&xvNext)[FEW_UNIT][NCG], float (&xsNext)[FEW_UNIT][NCG]) {
        const int ahead = i + FEW_STAGES - 1;
        if (ahead < count) issue(ahead % FEW_STAGES, warp + ahead * FEW_WARPS);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group %0;\n" ::"n"(FEW_STAGES - 1));
        __syncwarp();
        if (i + 1 < count) loadX(xvNext, xsNext, warp + (i + 1) * FEW_WARPS);
        compute(i % FEW_STAGES, warp + i * FEW_WARPS, xvCur, xsCur);
        __syncwarp(); // the stage is refilled by the next issue
    };
    for (int i = 0; i < count; i += 2) {
        step(i, xva, xsa, xvb, xsb);
        if (i + 1 < count) step(i + 1, xvb, xsb, xva, xsa);
    }
    asm volatile("cp.async.wait_all;\n" ::);

    // Sum the four warps' K slices in a fixed order, through the idle ring.
    constexpr int NSUM = NMT * NCG * 4;
    float* flat = &acc[0][0][0];
    float* red = reinterpret_cast<float*>(few_smem);
    __syncthreads();
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < NSUM; i++) red[((warp - 1) * NSUM + i) * 32 + lane] = flat[i];
    }
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int w = 0; w < FEW_WARPS - 1; w++)
#pragma unroll
        for (int i = 0; i < NSUM; i++) flat[i] += red[(w * NSUM + i) * 32 + lane];

    if constexpr (FusedAct == 0) {
#pragma unroll
        for (int m = 0; m < NMT; m++) {
#pragma unroll
            for (int c = 0; c < NCG; c++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int row = mBase + m * 16 + g + (e >> 1) * 8;
                    const int col = c * 8 + 2 * t + (e & 1);
                    if (row < rows && col < n) y[(size_t)col * rows + row] = acc[m][c][e];
                }
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < NCG; c++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int row = mBase + g + (e >> 1) * 8;
                const int col = c * 8 + 2 * t + (e & 1);
                if (row < rows && col < n) {
                    y[(size_t)col * rows + row] = qb_apply_glu<FusedAct>(acc[0][c][e], acc[1][c][e]);
                }
            }
        }
    }
#else
    __trap();
#endif
}

// The few-row kernel for `W` when its format, the batch and the scale
// alignment allow it; cudaErrorNotSupported leaves the caller on the tile path.
template <typename WType, int FusedAct = 0>
static int launchBatchFew(WType W, WType W_up, const int8_t* xq, const float* xsc, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    if constexpr (!FewFormat<WType>::kOk) {
        return cudaErrorNotSupported;
    } else {
        int scaleCount = 0;
        int subCount = 0;
        if (n < 1 || !fewScalePtrsAligned(W, rows, blocksPerRow, scaleCount, subCount)) {
            return cudaErrorNotSupported;
        }
        if constexpr (FusedAct != 0) {
            int upScaleCount = 0;
            int upSubCount = 0;
            if (!fewScalePtrsAligned(W_up, rows, blocksPerRow, upScaleCount, upSubCount)) {
                return cudaErrorNotSupported;
            }
        }
        auto run = [&](auto ncg, auto nmt) {
            constexpr int NCG = decltype(ncg)::value;
            constexpr int NMT = decltype(nmt)::value;
            constexpr int OUT_MR = FusedAct ? FEW_ROWS : (FEW_ROWS * NMT);
            constexpr int smem = few_smem_bytes<WType, NCG, NMT>();
            static_assert(smem <= 48 * 1024, "the few-row ring must fit the default dynamic shared limit");
            // Wider batches run as one launch per 32 activation rows.
            const unsigned grid = static_cast<unsigned>((rows + OUT_MR - 1) / OUT_MR);
            for (int c0 = 0; c0 < n; c0 += 32) {
                quant_matmul_few_kernel<WType, NCG, NMT, FusedAct><<<grid, FEW_WARPS * 32, smem, stream>>>(
                    W, W_up, xq + (size_t)c0 * cols, xsc + (size_t)c0 * blocksPerRow, y + (size_t)c0 * rows, rows,
                    min(32, n - c0), cols, blocksPerRow, scaleCount, subCount);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) return static_cast<int>(e);
            }
            return static_cast<int>(cudaSuccess);
        };
        // 32-row tiles: they halve the activation reads per weight byte, and
        // on a 16-SM part even a 512-row projection still fills the device.
        constexpr std::integral_constant<int, 2> nmt{};
        switch ((min(n, 32) + 7) / 8) {
            case 1: return run(std::integral_constant<int, 1>{}, nmt);
            case 2: return run(std::integral_constant<int, 2>{}, nmt);
            case 3: return run(std::integral_constant<int, 3>{}, nmt);
            default: return run(std::integral_constant<int, 4>{}, nmt);
        }
    }
}

// Wide-batch tensor-core GEMM for single-term activations over packed 4-bit
// weights with 16-byte blocks (nq4, q4, k4, and aq4): 128 weight rows by 64 or
// 128 activation rows per CTA, eight warps, and a three-stage cp.async ring of
// raw packed weights, activation codes and both sets of scales.
//
// The 64-row tile kernel above decodes weights through registers into shared
// memory and crosses two block barriers per 64 columns, so with 8 warps per SM
// most of its time goes to barrier and dependency stalls rather than MMAs.
// Here a stage covers 128 columns behind one barrier, and a lane decodes its A
// fragment straight from the packed bytes in the ring, using the same in-block
// k order as the few-row kernel (lane t owns elements 8t..8t+7 of a block, so
// its B fragment is one 8-byte read). Per output, blocks are accumulated in
// increasing k with the tile kernel's fmaf(ws * xs, dot, acc), so the result
// matches it bit for bit.
#define TL_BM 128
#define TL_WARPS 8
#define TL_UNIT 4                          // blocks per stage
#define TL_STAGES 3
#define TL_WROW (TL_UNIT * 16)             // packed bytes per weight row and stage
#define TL_XROW (TL_UNIT * 32)             // activation codes per column and stage

template <typename WType, int BN>
struct TlLayout {
    static constexpr int W = TL_BM * TL_WROW;
    static constexpr int S = TL_BM * FewFormat<WType>::kSWords * 4;
    static constexpr int X = BN * TL_XROW;
    static constexpr int XS = TL_UNIT * BN * 4;
    static constexpr int STAGE = W + S + X + XS;
    static constexpr int BYTES = TL_STAGES * STAGE;
};

// Ring position of 16-byte chunk `c` (0..7) of activation column `col`. The
// eight lanes of a half-warp 8-byte read then hit distinct bank pairs.
__device__ __forceinline__ int tl_xchunk(int col, int c) {
    return col * TL_XROW + ((c ^ ((col & 3) << 1)) & 7) * 16;
}

template <typename WType, int BN, int FusedAct = 0>
__global__ void __launch_bounds__(TL_WARPS * 32, 1) quant_matmul_tile_kernel(
    WType W,
    WType W_up,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    float* __restrict__ y,
    int8_t* __restrict__ outXq,
    float* __restrict__ outXsc,
    int rows,
    int n,
    int cols,
    int blocksPerRow,
    int scaleCount,
    int subCount
) {
#if __CUDA_ARCH__ >= 800
    using F = FewFormat<WType>;
    using L = TlLayout<WType, BN>;
    constexpr int THREADS = TL_WARPS * 32;
    constexpr int NI = BN / 16;            // 8-column MMA tiles per warp
    constexpr int OUT_BM = FusedAct ? (TL_BM / 2) : TL_BM;
    extern __shared__ __align__(16) uint8_t tl_smem[];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warpM = (warp >> 1) * 32;
    const int warpN = (warp & 1) * (BN / 2);
    // Column tiles vary fastest, so CTAs sharing a band of weight rows run
    // together and all but the first read it from L2.
    const int nBase = blockIdx.x * BN;
    const int mBase = blockIdx.y * OUT_BM;
    const unsigned ringS = static_cast<unsigned>(__cvta_generic_to_shared(tl_smem));
    const int spr = F::scalesPerRow(W, blocksPerRow);
    const int gs = F::groupShift(W);
    const int nTiles = (blocksPerRow + TL_UNIT - 1) / TL_UNIT;

    // Per-thread copy sources at k = 0; a stage only adds its k offset.
    constexpr int W_ITEMS = TL_BM * TL_UNIT / THREADS;
    constexpr int S_ITEMS = (TL_BM * F::kSWords + THREADS - 1) / THREADS;
    constexpr int X_ITEMS = BN * (TL_XROW / 16) / THREADS;
    constexpr int XS_ITEMS = (TL_UNIT * BN + THREADS - 1) / THREADS;
    static_assert(W_ITEMS * THREADS == TL_BM * TL_UNIT && X_ITEMS * THREADS == BN * (TL_XROW / 16),
                  "every weight and activation chunk maps to one thread");
    const uint8_t* wSrc[W_ITEMS];
#pragma unroll
    for (int i = 0; i < W_ITEMS; i++) {
        const int c = tid + i * THREADS;
        const int tr = c / TL_UNIT;
        const bool isUp = FusedAct != 0 && (((tr >> 4) & 1) != 0);
        const int outRow = FusedAct ? (((tr >> 5) << 4) | (tr & 15)) : tr;
        const uint8_t* qBase = isUp ? F::q(W_up) : F::q(W);
        wSrc[i] = qBase + ((size_t)min(mBase + outRow, rows - 1) * blocksPerRow + c % TL_UNIT) * 16;
    }
    int sRow[S_ITEMS];
#pragma unroll
    for (int i = 0; i < S_ITEMS; i++) {
        const int c = min(tid + i * THREADS, TL_BM * F::kSWords - 1);
        const int tr = c / F::kSWords;
        const int outRow = FusedAct ? (((tr >> 5) << 4) | (tr & 15)) : tr;
        sRow[i] = min(mBase + outRow, rows - 1);
    }
    const int8_t* xSrc[X_ITEMS];
#pragma unroll
    for (int i = 0; i < X_ITEMS; i++) {
        const int c = tid + i * THREADS;
        xSrc[i] = xq + (size_t)min(nBase + c / 8, n - 1) * cols + (c % 8) * 16;
    }
    const float* xsSrc[XS_ITEMS];
#pragma unroll
    for (int i = 0; i < XS_ITEMS; i++) {
        const int c = min(tid + i * THREADS, TL_UNIT * BN - 1); // (j, col) with col fastest
        xsSrc[i] = xsc + (size_t)min(nBase + c % BN, n - 1) * blocksPerRow + c / BN;
    }

    auto issue = [&](int stage, int kt) {
        const unsigned base = ringS + stage * L::STAGE;
        const int gb0 = kt * TL_UNIT;
#pragma unroll
        for (int i = 0; i < W_ITEMS; i++) {
            const int c = tid + i * THREADS;
            const int r = c / TL_UNIT;
            const int j = c % TL_UNIT;
            const bool v = gb0 + j < blocksPerRow;
            mma_cp_async16_s(base + r * TL_WROW + ((j ^ (r >> 1)) & (TL_UNIT - 1)) * 16,
                             v ? wSrc[i] + gb0 * 16 : wSrc[i], v);
        }
#pragma unroll
        for (int i = 0; i < S_ITEMS; i++) {
            const int c = tid + i * THREADS;
            if (c < TL_BM * F::kSWords) {
                const int tr = c / F::kSWords;
                const bool isUp = FusedAct != 0 && (((tr >> 4) & 1) != 0);
                few_issue_scale_word<WType, FusedAct>(
                    base + L::W + c * 4, W, W_up, isUp, sRow[i], c % F::kSWords,
                    gb0, spr, gs, blocksPerRow, scaleCount, subCount);
            }
        }
#pragma unroll
        for (int i = 0; i < X_ITEMS; i++) {
            const int c = tid + i * THREADS;
            const bool v = gb0 + (c % 8) / 2 < blocksPerRow;
            mma_cp_async16_s(base + L::W + L::S + tl_xchunk(c / 8, c % 8), v ? xSrc[i] + gb0 * 32 : xSrc[i], v);
        }
#pragma unroll
        for (int i = 0; i < XS_ITEMS; i++) {
            const int c = tid + i * THREADS;
            if (c < TL_UNIT * BN) {
                const bool v = gb0 + c / BN < blocksPerRow;
                mma_cp_async4_s(base + L::W + L::S + L::X + c * 4, v ? xsSrc[i] + gb0 : xsSrc[i], v);
            }
        }
    };

    int sSlot[2][2];
    int sOdd[2][2];
    int sSubOff[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = warpM + mi * 16 + g + h * 8;
            const int outRow = FusedAct ? ((warpM >> 1) + g + h * 8) : r;
            const int gr = min(mBase + outRow, rows - 1);
            sSlot[mi][h] = r * F::kSWords * 2;
            sOdd[mi][h] = (gr * spr) & 1;
            sSubOff[mi][h] = F::kIsK4 ? ((gr * blocksPerRow) & 3) : 0;
        }
    }

    float acc[2][NI][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < NI; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0.0f;

    auto compute = [&](int stage, int kt) {
        const uint8_t* st = tl_smem + stage * L::STAGE;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(st + L::W);
        const uint8_t* xs = st + L::W + L::S;
        const float* xss = reinterpret_cast<const float*>(st + L::W + L::S + L::X);
        const int gq0 = (kt * TL_UNIT) >> gs;
        float wsv[2][2];
        float wbv[F::kHasBias ? 2 : 1][F::kHasBias ? 2 : 1];
#pragma unroll
        for (int j = 0; j < TL_UNIT; j++) {
            if (kt * TL_UNIT + j >= blocksPerRow) break;
            const int sj = ((kt * TL_UNIT + j) >> gs) - gq0;
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int r = warpM + mi * 16 + g + h * 8;
                    const uint32_t word = *reinterpret_cast<const uint32_t*>(
                        st + r * TL_WROW + ((j ^ (r >> 1)) & (TL_UNIT - 1)) * 16 + t * 4);
                    F::decode(word, a[mi][h], a[mi][h + 2]);
                    if (j == 0 || gs < 2 || F::kIsK4) {
                        wsv[mi][h] = few_read_scale<WType>(sc, sSlot[mi][h], sOdd[mi][h], sSubOff[mi][h], gq0, sj, j);
                        if constexpr (F::kHasBias) {
                            wbv[mi][h] = few_read_bias(W, sc, sSlot[mi][h], sOdd[mi][h], gq0, sj, wsv[mi][h]);
                        }
                    }
                }
            }
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                const int colB = warpN + ni * 8 + g;
                const uint2 b = *reinterpret_cast<const uint2*>(xs + tl_xchunk(colB, 2 * j + (t >> 1)) + 8 * (t & 1));
                const float2 xv = *reinterpret_cast<const float2*>(xss + j * BN + warpN + ni * 8 + 2 * t);
                float xsum0 = 0.0f, xsum1 = 0.0f;
                if constexpr (F::kHasBias) {
                    qb_xsum_pair(b.x, b.y, t, xsum0, xsum1);
                }
#pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    int d[4];
                    few_mma(a[mi], b, d);
                    float wb0 = 0.0f, wb1 = 0.0f;
                    if constexpr (F::kHasBias) {
                        wb0 = wbv[mi][0];
                        wb1 = wbv[mi][1];
                    }
                    few_accum_mma<F::kHasBias>(
                        acc[mi][ni], d, wsv[mi][0], wsv[mi][1], wb0, wb1, xv.x, xv.y, xsum0, xsum1);
                }
            }
        }
    };

#pragma unroll
    for (int s = 0; s < TL_STAGES - 1; s++) {
        if (s < nTiles) issue(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int kt = 0; kt < nTiles; kt++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(TL_STAGES - 2));
        // Also the point after which every warp is done with the stage the
        // next issue refills.
        __syncthreads();
        const int ahead = kt + TL_STAGES - 1;
        if (ahead < nTiles) issue(ahead % TL_STAGES, ahead);
        asm volatile("cp.async.commit_group;\n" ::);
        compute(kt % TL_STAGES, kt);
    }
    asm volatile("cp.async.wait_all;\n" ::);

    if constexpr (FusedAct == 0) {
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int row = mBase + warpM + mi * 16 + g + (e >> 1) * 8;
                    const int col = nBase + warpN + ni * 8 + 2 * t + (e & 1);
                    if (row < rows && col < n) y[(size_t)col * rows + row] = acc[mi][ni][e];
                }
            }
        }
    } else {
        if (outXq != nullptr) {
            // Stage activated outputs in idle tile smem ([BN][OUT_BM + 1]) and
            // quantize each 32-row block per token directly into (outXq, outXsc),
            // matching `quantize_x_flat_kernel` bit for bit while skipping the
            // intermediate f32 `act` write and read.
            constexpr int EP_STRIDE = OUT_BM + 1;
            static_assert(BN * EP_STRIDE * static_cast<int>(sizeof(float)) <= L::BYTES,
                          "epilogue staging fits in tile smem");
            __syncthreads();
            float* ep = reinterpret_cast<float*>(tl_smem);
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int localRow = (warpM >> 1) + g + (e >> 1) * 8;
                    const int localCol = warpN + ni * 8 + 2 * t + (e & 1);
                    ep[localCol * EP_STRIDE + localRow] =
                        qb_apply_glu<FusedAct>(acc[0][ni][e], acc[1][ni][e]);
                }
            }
            __syncthreads();
            const int outBlocksPerRow = rows >> 5;
            for (int job = warp; job < BN * 2; job += TL_WARPS) {
                const int localCol = job >> 1;
                const int b = job & 1;
                const int col = nBase + localCol;
                const int bRow = mBase + b * 32;
                if (col >= n || bRow >= rows) continue;
                const float v = ep[localCol * EP_STRIDE + b * 32 + lane];
                const float maxAbs = qb_warp_max_abs(fabsf(v));
                const float scale = maxAbs / 127.0f;
                const size_t blk = static_cast<size_t>(col) * outBlocksPerRow + (bRow >> 5);
                if (lane == 0) outXsc[blk] = scale;
                float qf = (scale > 0.0f) ? (v / scale) : 0.0f;
                qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                outXq[blk * 32 + lane] = static_cast<int8_t>(__float2int_rn(qf));
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int row = mBase + (warpM >> 1) + g + (e >> 1) * 8;
                    const int col = nBase + warpN + ni * 8 + 2 * t + (e & 1);
                    if (row < rows && col < n) {
                        y[(size_t)col * rows + row] = qb_apply_glu<FusedAct>(acc[0][ni][e], acc[1][ni][e]);
                    }
                }
            }
        }
    }
#else
    __trap();
#endif
}

template <typename WType, int FusedAct = 0>
static int launchBatchTile(WType W, WType W_up, int bn, const int8_t* xq, const float* xsc, float* y, int8_t* outXq, float* outXsc, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    if constexpr (!FewFormat<WType>::kOk) {
        return cudaErrorNotSupported;
    } else {
        int scaleCount = 0;
        int subCount = 0;
        if (n < 1 || !fewScalePtrsAligned(W, rows, blocksPerRow, scaleCount, subCount)) {
            return cudaErrorNotSupported;
        }
        if constexpr (FusedAct != 0) {
            int upScaleCount = 0;
            int upSubCount = 0;
            if (!fewScalePtrsAligned(W_up, rows, blocksPerRow, upScaleCount, upSubCount)) {
                return cudaErrorNotSupported;
            }
        }
        constexpr int OUT_BM = FusedAct ? (TL_BM / 2) : TL_BM;
        auto run = [&](auto bn) {
            constexpr int BN = decltype(bn)::value;
            constexpr int smem = TlLayout<WType, BN>::BYTES;
            static bool attributed = false;
            if (!attributed) {
                (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(quant_matmul_tile_kernel<WType, BN, FusedAct>),
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                attributed = true;
            }
            const dim3 grid(static_cast<unsigned>((n + BN - 1) / BN),
                            static_cast<unsigned>((rows + OUT_BM - 1) / OUT_BM));
            quant_matmul_tile_kernel<WType, BN, FusedAct><<<grid, TL_WARPS * 32, smem, stream>>>(
                W, W_up, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, scaleCount, subCount);
            return static_cast<int>(cudaGetLastError());
        };
        switch (bn) {
            case 32: return run(std::integral_constant<int, 32>{});
            case 64: return run(std::integral_constant<int, 64>{});
            case 96: return run(std::integral_constant<int, 96>{});
            default: return run(std::integral_constant<int, 128>{});
        }
    }
}

// The single-term 64-row tile kernel's column tile for `n` activation rows:
// the smallest that covers the batch, up to the one-tile limit.
static int tiledSingleBn(int n) {
    if (n <= 32) return 32;
    if (n <= MMA_HL_BN) return MMA_HL_BN;
    if (n <= 96) return 96;
    if (n <= MMA_Q8_BN || n > MMA_Q8_ONE_TILE_ROWS) return MMA_Q8_BN;
    return MMA_Q8_ONE_TILE_ROWS;
}

// Resident CTAs per SM for `kernel` at its launch shape, worked out once per
// kernel by the caller's static.
static int residentCtas(const void* kernel, int threads, int smem) {
    int ctas = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, threads, smem) != cudaSuccess) return 1;
    return ctas > 0 ? ctas : 1;
}

// Estimated time of a launch of `ctas` CTAs that each do `work` units, on
// `sms` SMs holding `slots` CTAs apiece, for a kernel that spends `cost` SM
// time per unit. A full wave takes `slots` CTAs' worth of SM time. A partial
// last wave takes as many as its busiest SM holds, but no less than 0.7 of a
// full wave: a CTA with an SM to itself runs faster, though its few warps
// cannot use the whole SM (a lone 64-row tile CTA measured 1.46x a shared one).
static double waveTime(long long ctas, int slots, int sms, double work, double cost) {
    const long long full = static_cast<long long>(slots) * sms;
    const long long rem = ctas % full;
    const double perCta = work * cost;
    const double tail = rem ? fmax(static_cast<double>((rem + sms - 1) / sms), 0.7 * slots) * perCta : 0.0;
    return static_cast<double>(ctas / full) * slots * perCta + tail;
}

// Which single-term kernel a packed 4-bit batch of more than 32 activation
// rows runs on.
struct WideChoice {
    enum Kind { kTiled, kWide, kFew } kind;
    int bn; // wide-kernel column tile
};

// The relative per-unit costs come from timing every kernel at full waves on
// an sm_86 part (Granite 3B projections, 615 activation rows): the 128-row
// wide kernel is the reference, narrower column tiles amortise each decoded
// weight fragment over fewer MMAs, and the few-row kernel decodes the weights
// once per 32 columns. The choice is a ranking, so only the ratios matter.
template <typename WType>
static WideChoice chooseWide(int rows, int n, int cols, int tiledBn) {
    int dev = 0;
    int sms = 1;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1) {
        sms = 1;
    }
    auto ceilDiv = [](long long a, long long b) { return (a + b - 1) / b; };
    const double k = cols;
    WideChoice best{WideChoice::kTiled, 0};
    // The 64-row tile kernel at the column tile the launcher would pick, with
    // its usual two CTAs per SM.
    double bestTime = waveTime(ceilDiv(rows, MMA_HL_BM) * ceilDiv(n, tiledBn), 2, sms, (double)MMA_HL_BM * tiledBn * k, 1.11);
    auto wide = [&](auto bnc, double cost) {
        constexpr int BN = decltype(bnc)::value;
        static const int slots = residentCtas(reinterpret_cast<const void*>(quant_matmul_tile_kernel<WType, BN>),
                                              TL_WARPS * 32, TlLayout<WType, BN>::BYTES);
        const double time = waveTime(ceilDiv(rows, TL_BM) * ceilDiv(n, BN), slots, sms, (double)TL_BM * BN * k, cost);
        if (time < bestTime) {
            bestTime = time;
            best = WideChoice{WideChoice::kWide, BN};
        }
    };
    wide(std::integral_constant<int, 128>{}, 1.00);
    wide(std::integral_constant<int, 96>{}, 1.04);
    wide(std::integral_constant<int, 64>{}, 1.19);
    wide(std::integral_constant<int, 32>{}, 1.56);
    {
        constexpr int NCG = 4;
        constexpr int NMT = 2;
        static const int slots = residentCtas(reinterpret_cast<const void*>(quant_matmul_few_kernel<WType, NCG, NMT>),
                                              FEW_WARPS * 32, few_smem_bytes<WType, NCG, NMT>());
        // One launch per 32 activation rows, each its own set of waves.
        const double time = ceilDiv(n, 32) * waveTime(ceilDiv(rows, FEW_ROWS * NMT), slots, sms, (double)FEW_ROWS * NMT * 32 * k, 1.76);
        if (time < bestTime) best = WideChoice{WideChoice::kFew, 32};
    }
    return best;
}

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
static int launchBatchQuantizeX(const float* x, int8_t* xq, float* xsc, int8_t* xq2, float* xsc2, int n, int cols, int blocksPerRow, bool reuse, bool lo, cudaStream_t stream) {
    if (reuse) {
        return cudaSuccess;
    }
    int qThreads = 0;
    const dim3 qGrid = makeQuantizeGrid(n, blocksPerRow, qThreads);
    if constexpr (kWantsRht64<WType>) {
        int qThreads64 = 0;
        const dim3 qGrid64 = makeQuantizeGrid(n, (blocksPerRow + 1) >> 1, qThreads64);
        quantize_x_blocks_rht64_kernel<<<qGrid64, qThreads64, 0, stream>>>(
            x, xq, xsc, xq2, xsc2, n, cols, blocksPerRow);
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
    return cudaGetLastError();
}

__device__ __forceinline__ int qb_dot16(uint4 a, uint4 b) {
    int d = __dp4a(static_cast<int>(a.x), static_cast<int>(b.x), 0);
    d = __dp4a(static_cast<int>(a.y), static_cast<int>(b.y), d);
    d = __dp4a(static_cast<int>(a.z), static_cast<int>(b.z), d);
    return __dp4a(static_cast<int>(a.w), static_cast<int>(b.w), d);
}

__device__ __forceinline__ int qb_sum16(uint4 x) {
    constexpr int kOnes = 0x01010101;
    int s = __dp4a(kOnes, static_cast<int>(x.x), 0);
    s = __dp4a(kOnes, static_cast<int>(x.y), s);
    s = __dp4a(kOnes, static_cast<int>(x.z), s);
    return __dp4a(kOnes, static_cast<int>(x.w), s);
}

// Register-tiled small-batch dp4a kernel for `n <= 8` (speculative verify and
// small continuous-batching steps): 1 warp per output row loads each weight
// block once and evaluates up to `TN` tokens in registers without padding `n`
// to a 32-column MMA tile or staging weights through shared memory.
template <typename WType, int TN, int FusedAct = 0>
__global__ void quant_matvec_small_batch_dp4a_kernel(
    WType W,
    WType W_up,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    float* __restrict__ y,
    int rows,
    int n,
    int blocksPerRow
) {
    const int lane = threadIdx.x;
    const int row = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + threadIdx.y;
    if (row >= rows) return;
    const int tok0 = static_cast<int>(blockIdx.y) * TN;
    const int nt = min(TN, n - tok0);
    if (nt <= 0) return;

    constexpr bool HAS_BIAS = kHasAffineBias<WType>;
    const size_t xStride = static_cast<size_t>(blocksPerRow) * 32;
    float acc[TN];
    float accUp[FusedAct ? TN : 1];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        acc[t] = 0.0f;
        if constexpr (FusedAct != 0) accUp[t] = 0.0f;
    }

    for (int gb = lane; gb < blocksPerRow; gb += 32) {
        float wsc = 0.0f, wbi = 0.0f;
        uint4 wlo, whi;
        const bool hasG = qb_fetch_block_affine(W, row, gb, blocksPerRow, wsc, wbi, wlo, whi);
        float wscU = 0.0f, wbiU = 0.0f;
        uint4 wloU, whiU;
        bool hasU = false;
        if constexpr (FusedAct != 0) {
            hasU = qb_fetch_block_affine(W_up, row, gb, blocksPerRow, wscU, wbiU, wloU, whiU);
        }
        if (!hasG && !hasU) continue;
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            if (t < nt) {
                const size_t tok = static_cast<size_t>(tok0 + t);
                const int8_t* xb = xq + tok * xStride + static_cast<size_t>(gb) * 32;
                const uint4 xlo = *reinterpret_cast<const uint4*>(xb);
                const uint4 xhi = *reinterpret_cast<const uint4*>(xb + 16);
                const float xsVal = __ldg(xsc + tok * blocksPerRow + gb);
                float xSum = 0.0f;
                if constexpr (HAS_BIAS) {
                    xSum = static_cast<float>(qb_sum16(xlo) + qb_sum16(xhi));
                }
                if (hasG) {
                    const int d = qb_dot16(wlo, xlo) + qb_dot16(whi, xhi);
                    if constexpr (HAS_BIAS) {
                        acc[t] = fmaf(xsVal, fmaf(wsc, static_cast<float>(d), wbi * xSum), acc[t]);
                    } else {
                        acc[t] = fmaf(wsc * xsVal, static_cast<float>(d), acc[t]);
                    }
                }
                if constexpr (FusedAct != 0) {
                    if (hasU) {
                        const int du = qb_dot16(wloU, xlo) + qb_dot16(whiU, xhi);
                        if constexpr (HAS_BIAS) {
                            accUp[t] = fmaf(xsVal, fmaf(wscU, static_cast<float>(du), wbiU * xSum), accUp[t]);
                        } else {
                            accUp[t] = fmaf(wscU * xsVal, static_cast<float>(du), accUp[t]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TN; ++t) {
        if (t < nt) {
            float s = acc[t];
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if constexpr (FusedAct != 0) {
                float su = accUp[t];
                su += __shfl_xor_sync(0xffffffffu, su, 16);
                su += __shfl_xor_sync(0xffffffffu, su, 8);
                su += __shfl_xor_sync(0xffffffffu, su, 4);
                su += __shfl_xor_sync(0xffffffffu, su, 2);
                su += __shfl_xor_sync(0xffffffffu, su, 1);
                if (lane == 0) {
                    y[static_cast<size_t>(tok0 + t) * rows + row] = qb_apply_glu<FusedAct>(s, su);
                }
            } else {
                if (lane == 0) {
                    y[static_cast<size_t>(tok0 + t) * rows + row] = s;
                }
            }
        }
    }
}

template <typename WType, int FusedAct = 0>
static int launchBatchSmallDp4a(
    WType W,
    WType W_up,
    const int8_t* xq,
    const float* xsc,
    float* y,
    int rows,
    int n,
    int blocksPerRow,
    cudaStream_t stream
) {
    constexpr int kWarps = 4;
    const dim3 block(32, kWarps);
    const unsigned rowBlocks = static_cast<unsigned>((rows + kWarps - 1) / kWarps);
    if (n <= 2) {
        quant_matvec_small_batch_dp4a_kernel<WType, 2, FusedAct>
            <<<dim3(rowBlocks, 1u), block, 0, stream>>>(W, W_up, xq, xsc, y, rows, n, blocksPerRow);
    } else if (n <= 4) {
        quant_matvec_small_batch_dp4a_kernel<WType, 4, FusedAct>
            <<<dim3(rowBlocks, 1u), block, 0, stream>>>(W, W_up, xq, xsc, y, rows, n, blocksPerRow);
    } else {
        const unsigned tokBlocks = static_cast<unsigned>((n + 7) / 8);
        quant_matvec_small_batch_dp4a_kernel<WType, 8, FusedAct>
            <<<dim3(rowBlocks, tokBlocks), block, 0, stream>>>(W, W_up, xq, xsc, y, rows, n, blocksPerRow);
    }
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
    // Without a residual buffer the activations stay a single Q8 term.
    const bool lo = xq2 != nullptr;
    const int qe = launchBatchQuantizeX<WType>(x, xq, xsc, xq2, xsc2, n, cols, blocksPerRow, reuse, lo, stream);
    if (qe != cudaSuccess) return qe;
    recordProfileSplit(stream);

    if (!lo) {
        if (n <= 4) {
            return launchBatchSmallDp4a(W, W, xq, xsc, y, rows, n, blocksPerRow, stream);
        }
        if constexpr (FewFormat<WType>::kOk) {
            int fe = cudaErrorNotSupported;
            if (n <= 32) {
                fe = launchBatchFew(W, W, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
            } else {
                const WideChoice choice = chooseWide<WType>(rows, n, cols, tiledSingleBn(n));
                if (choice.kind == WideChoice::kWide) {
                    fe = launchBatchTile(W, W, choice.bn, xq, xsc, y, nullptr, nullptr, rows, n, cols, blocksPerRow, stream);
                } else if (choice.kind == WideChoice::kFew) {
                    fe = launchBatchFew(W, W, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
                }
            }
            if (fe != cudaErrorNotSupported) return fe;
        }
        // Select the smallest 32-multiple tile BN >= n (up to 192) to avoid
        // excessive padding, register pressure, and 1-CTA/SM shared-memory
        // limits on mid-size chunks (e.g. n=34, n=88).
        auto run = [&](auto bn) {
            constexpr int BN = decltype(bn)::value;
            static bool carvedOutSingle = false;
            if (!carvedOutSingle) {
                (void)cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(quant_matmul_mma_hilo_kernel<WType, BN, false, 0>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                carvedOutSingle = true;
            }
            dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + MMA_HL_BM - 1) / MMA_HL_BM),
                      static_cast<unsigned>((static_cast<size_t>(n) + BN - 1) / BN));
            quant_matmul_mma_hilo_kernel<WType, BN, false, 0><<<grid, MMA_HL_THREADS, 0, stream>>>(
                W, W, xq, xsc, nullptr, nullptr, y, nullptr, nullptr, rows, n, cols, blocksPerRow);
        };
        switch (tiledSingleBn(n)) {
            case 32: run(std::integral_constant<int, 32>{}); break;
            case MMA_HL_BN: run(std::integral_constant<int, MMA_HL_BN>{}); break;
            case 96: run(std::integral_constant<int, 96>{}); break;
            case MMA_Q8_BN: run(std::integral_constant<int, MMA_Q8_BN>{}); break;
            default: run(std::integral_constant<int, MMA_Q8_ONE_TILE_ROWS>{}); break;
        }
    } else if (n <= 32) {
        dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + MMA_HL_BM - 1) / MMA_HL_BM),
                  static_cast<unsigned>((static_cast<size_t>(n) + 31) / 32));
        quant_matmul_mma_hilo_kernel<WType, 32, true, 0><<<grid, MMA_HL_THREADS, 0, stream>>>(
            W, W, xq, xsc, xq2, xsc2, y, nullptr, nullptr, rows, n, cols, blocksPerRow);
    } else {
        static bool carvedOut = false;
        if (!carvedOut) {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(quant_matmul_mma_hilo_kernel<WType, MMA_HL_BN, true, 0>),
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            carvedOut = true;
        }
        dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + MMA_HL_BM - 1) / MMA_HL_BM),
                  static_cast<unsigned>((static_cast<size_t>(n) + MMA_HL_BN - 1) / MMA_HL_BN));
        quant_matmul_mma_hilo_kernel<WType, MMA_HL_BN, true, 0><<<grid, MMA_HL_THREADS, 0, stream>>>(
            W, W, xq, xsc, xq2, xsc2, y, nullptr, nullptr, rows, n, cols, blocksPerRow);
    }
    return cudaGetLastError();
}

// Single-term fused `y = act(x @ W_gate^T) * (x @ W_up^T)` for any raw-packed
// weight format supported by `quant_matmul_mma_hilo_kernel` (TC2, TC3, TQ, AQ4).
// Uses `quant_matvec_small_batch_dp4a_kernel` for `n <= 4` and the 64-row (32
// output-row) tensor-core tile kernel for `n >= 5`, optionally quantizing the
// activated epilogue directly into `(outXq, outXsc)`.
template <typename WType>
static int launchBatchGateUpActMMAHilo(
    WType W_gate,
    WType W_up,
    const void* wGatePtr,
    const void* wUpPtr,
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
    const bool reuse = g_reuseQuantised != 0;
    g_reuseQuantised = 0;
    if ((act != 1 && act != 2) ||
        (outXq == nullptr) != (outXsc == nullptr) ||
        (outXq != nullptr && ((rows & 31) != 0 || (reinterpret_cast<uintptr_t>(outXq) & 15) != 0)) ||
        static_cast<size_t>(cols) != static_cast<size_t>(blocksPerRow) * 32 ||
        ((reinterpret_cast<uintptr_t>(wGatePtr) | reinterpret_cast<uintptr_t>(wUpPtr) |
          reinterpret_cast<uintptr_t>(xq)) & 15) != 0 ||
        !mantleCudaQuantBatchMMASupported()) {
        return cudaErrorNotSupported;
    }
    const int qe = launchBatchQuantizeX<WType>(x, xq, xsc, nullptr, nullptr, n, cols, blocksPerRow, reuse, false, stream);
    if (qe != cudaSuccess) return qe;
    recordProfileSplit(stream);

    auto dispatch = [&](auto act_tag) -> int {
        constexpr int kAct = decltype(act_tag)::value;
        if (n <= 4) {
            const int e = launchBatchSmallDp4a<WType, kAct>(
                W_gate, W_up, xq, xsc, y, rows, n, blocksPerRow, stream);
            if (e != cudaSuccess || outXq == nullptr) return e;
            return launchBatchQuantizeX<Q4RawWeights>(
                y, outXq, outXsc, nullptr, nullptr, n, rows, rows >> 5, false, false, stream);
        }
        constexpr int OUT_BM = MMA_HL_BM / 2;
        auto run = [&](auto bn) -> int {
            constexpr int BN = decltype(bn)::value;
            static bool carvedOut = false;
            if (!carvedOut) {
                (void)cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(quant_matmul_mma_hilo_kernel<WType, BN, false, kAct>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                carvedOut = true;
            }
            dim3 grid(static_cast<unsigned>((static_cast<size_t>(rows) + OUT_BM - 1) / OUT_BM),
                      static_cast<unsigned>((static_cast<size_t>(n) + BN - 1) / BN));
            quant_matmul_mma_hilo_kernel<WType, BN, false, kAct><<<grid, MMA_HL_THREADS, 0, stream>>>(
                W_gate, W_up, xq, xsc, nullptr, nullptr, y, outXq, outXsc, rows, n, cols, blocksPerRow);
            return static_cast<int>(cudaGetLastError());
        };
        switch (tiledSingleBn(n)) {
            case 32: return run(std::integral_constant<int, 32>{});
            case MMA_HL_BN: return run(std::integral_constant<int, MMA_HL_BN>{});
            case 96: return run(std::integral_constant<int, 96>{});
            case MMA_Q8_BN: return run(std::integral_constant<int, MMA_Q8_BN>{});
            default: return run(std::integral_constant<int, MMA_Q8_ONE_TILE_ROWS>{});
        }
    };
    if (act == 1) {
        return dispatch(std::integral_constant<int, 1>{});
    }
    return dispatch(std::integral_constant<int, 2>{});
}

// Single-term fused `y = act(x @ W_gate^T) * (x @ W_up^T)` over packed 4-bit
// weights (K4, Q4, Nq4, Aq4). act: 1 = SiLU, 2 = GELU. When `outXq` is
// non-null (and `rows` is a multiple of 32), the tile path quantizes the
// activated epilogue straight into `(outXq, outXsc)` without writing `y`; the
// small-batch and few-row paths write `y` and quantize it into `(outXq, outXsc)`.
template <typename WType>
static int launchBatchGateUpActMMA(
    WType W_gate,
    WType W_up,
    const void* wGatePtr,
    const void* wUpPtr,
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
    const bool reuse = g_reuseQuantised != 0;
    g_reuseQuantised = 0;
    if constexpr (!FewFormat<WType>::kOk) {
        return cudaErrorNotSupported;
    } else {
        if ((act != 1 && act != 2) ||
            (outXq == nullptr) != (outXsc == nullptr) ||
            (outXq != nullptr && ((rows & 31) != 0 || (reinterpret_cast<uintptr_t>(outXq) & 15) != 0)) ||
            static_cast<size_t>(cols) != static_cast<size_t>(blocksPerRow) * 32 ||
            ((reinterpret_cast<uintptr_t>(wGatePtr) | reinterpret_cast<uintptr_t>(wUpPtr) |
              reinterpret_cast<uintptr_t>(xq)) & 15) != 0 ||
            !mantleCudaQuantBatchMMASupported()) {
            return cudaErrorNotSupported;
        }
        int scG = 0, subG = 0, scU = 0, subU = 0;
        if (!fewScalePtrsAligned(W_gate, rows, blocksPerRow, scG, subG) ||
            !fewScalePtrsAligned(W_up, rows, blocksPerRow, scU, subU)) {
            return cudaErrorNotSupported;
        }
        const int qe = launchBatchQuantizeX<WType>(x, xq, xsc, nullptr, nullptr, n, cols, blocksPerRow, reuse, false, stream);
        if (qe != cudaSuccess) return qe;
        recordProfileSplit(stream);

        auto dispatch = [&](auto act_tag) -> int {
            constexpr int kAct = decltype(act_tag)::value;
            if (n <= 4) {
                const int e = launchBatchSmallDp4a<WType, kAct>(
                    W_gate, W_up, xq, xsc, y, rows, n, blocksPerRow, stream);
                if (e != cudaSuccess || outXq == nullptr) return e;
                return launchBatchQuantizeX<Q4RawWeights>(
                    y, outXq, outXsc, nullptr, nullptr, n, rows, rows >> 5, false, false, stream);
            }
            auto runFewAndQuant = [&]() -> int {
                const int e = launchBatchFew<WType, kAct>(W_gate, W_up, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
                if (e != cudaSuccess || outXq == nullptr) return e;
                return launchBatchQuantizeX<Q4RawWeights>(y, outXq, outXsc, nullptr, nullptr, n, rows, rows >> 5, false, false, stream);
            };
            if (n <= 32) {
                return runFewAndQuant();
            }
            const WideChoice choice = chooseWide<WType>(rows * 2, n, cols, tiledSingleBn(n));
            if (choice.kind == WideChoice::kFew) {
                return runFewAndQuant();
            }
            const int bn = (choice.kind == WideChoice::kWide)
                               ? choice.bn
                               : (n <= 64 ? 64 : (n <= 96 ? 96 : 128));
            return launchBatchTile<WType, kAct>(
                W_gate, W_up, bn, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, stream);
        };
        if (act == 1) {
            return dispatch(std::integral_constant<int, 1>{});
        }
        return dispatch(std::integral_constant<int, 2>{});
    }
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

} // extern "C"

template <typename KWeights>
static int launchKBatchF32(const uint8_t* qData, const uint16_t* superScalesF16, const uint8_t* subScales,
                           const float* x, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    if (!qData || !superScalesF16 || !subScales || !x || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchF32(KWeights{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8}, x, y, rows, n, cols, blocksPerRow, stream);
}

template <typename KWeights>
static int launchKBatchDp4a(const uint8_t* qData, const uint16_t* superScalesF16, const uint8_t* subScales,
                            const float* x, int8_t* xq, float* xsc, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    if (!qData || !superScalesF16 || !subScales || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchDp4a(KWeights{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8}, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

template <typename KWeights>
static int launchKBatchMMA(const uint8_t* qData, const uint16_t* superScalesF16, const uint8_t* subScales,
                           const float* x, int8_t* xq, float* xsc, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    if (!qData || !superScalesF16 || !subScales || !x || !xq || !xsc || !y || rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchMMA(KWeights{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8}, qData, x, xq, xsc, y, rows, n, cols, blocksPerRow, stream);
}

template <typename KWeights>
static int launchKBatchMMAHilo(const uint8_t* qData, const uint16_t* superScalesF16, const uint8_t* subScales,
                               const float* x, int8_t* xq, float* xsc, int8_t* xq2, float* xsc2, float* y, int rows, int n, int cols, int blocksPerRow, cudaStream_t stream) {
    if (!qData || !superScalesF16 || !subScales || !x || !xq || !xsc || (xq2 == nullptr) != (xsc2 == nullptr) || !y ||
        rows <= 0 || n <= 0 || cols <= 0 || blocksPerRow <= 0) {
        return cudaErrorInvalidValue;
    }
    return launchBatchMMAHilo(KWeights{qData, superScalesF16, subScales, (blocksPerRow + 7) / 8}, qData, x, xq, xsc, xq2, xsc2, y, rows, n, cols, blocksPerRow, stream);
}

extern "C" {

// --- Raw K4 / K6 batched launchers ---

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
    const uintptr_t align = (format == TABLE_TQ) ? 3 : ((format == TABLE_TC3) ? 7 : 15);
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
    if (format == TABLE_TC2) {
        return launch(TcRawWeights<2>{qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1});
    }
    if (format == TABLE_TC3) {
        return launch(TcRawWeights<3>{qData, scalesBf16, groupsPerRow, groupShift, (blocksPerRow + 1) >> 1});
    }
    if (format == TABLE_Q8) {
        return launch(Q8TableRawWeights{qData, scalesBf16});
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
    if (format == TABLE_NQ4) {
        return launchBatchGateUpActMMA(Nq4RawWeights{qGate, scalesGate, groupsPerRow, groupShift},
                                       Nq4RawWeights{qUp, scalesUp, groupsPerRow, groupShift},
                                       qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
    }
    if (format == TABLE_TC2) {
        const int blocks64 = (blocksPerRow + 1) >> 1;
        return launchBatchGateUpActMMAHilo(TcRawWeights<2>{qGate, scalesGate, groupsPerRow, groupShift, blocks64},
                                           TcRawWeights<2>{qUp, scalesUp, groupsPerRow, groupShift, blocks64},
                                           qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
    }
    if (format == TABLE_TC3) {
        const int blocks64 = (blocksPerRow + 1) >> 1;
        return launchBatchGateUpActMMAHilo(TcRawWeights<3>{qGate, scalesGate, groupsPerRow, groupShift, blocks64},
                                           TcRawWeights<3>{qUp, scalesUp, groupsPerRow, groupShift, blocks64},
                                           qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
    }
    if (format == TABLE_TQ) {
        const int supers = (blocksPerRow + 7) >> 3;
        return launchBatchGateUpActMMAHilo(TqRawWeights{qGate, scalesGate, groupsPerRow, groupShift, supers},
                                           TqRawWeights{qUp, scalesUp, groupsPerRow, groupShift, supers},
                                           qGate, qUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
    }
    return cudaErrorNotSupported;
}

static bool aq4GroupValid(int group) {
    return group >= 32 && (group & (group - 1)) == 0;
}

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
    const int savedReuse = g_reuseQuantised;
    const int e = launchBatchGateUpActMMA(
        Wg, Wu, codesGate, codesUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
    if (e != cudaErrorNotSupported) return e;
    g_reuseQuantised = savedReuse;
    return launchBatchGateUpActMMAHilo(
        Wg, Wu, codesGate, codesUp, x, xq, xsc, y, outXq, outXsc, rows, n, cols, blocksPerRow, act, stream);
}

} // extern "C"
