#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "nq4_lut.h"
#include "tc_lut.h"

// The level-table formats kept packed on the device. The codes match
// `TableFormat::code` on the Rust side.
#define TABLE_NQ4 0
#define TABLE_TQ 1
#define TABLE_TC2 2
#define TABLE_TC3 3
#define TABLE_Q8 4

// tq: 52-byte super-blocks of 256 base-3 digits, element e in digit e % 5 of
// byte e / 5, weight digit - 1.
#define TQ_SUPER_BYTES 52

// tc2/tc3: 64-weight cyclic shift-register trellis blocks in block-64 RHT basis.
#define TC2_BLOCK_BYTES 16
#define TC3_BLOCK_BYTES 24
#define TC_RHT_SIGNS 0x96A5C35A693CA569ULL

__device__ __forceinline__ float table_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

// The scale group, in columns, each format accepts.
static inline bool table_group_valid(int format, int group) {
    switch (format) {
    case TABLE_NQ4:
        return group == 32 || group == 64 || group == 128;
    case TABLE_TQ:
        return group == 64 || group == 128 || group == 256;
    case TABLE_TC2:
    case TABLE_TC3:
        return group == 64 || group == 128;
    case TABLE_Q8:
        return group == 32;
    default:
        return false;
    }
}

// Bytes of packed indices per row of `blocksPerRow` 32-column blocks.
__host__ __device__ __forceinline__ size_t table_row_bytes(int format, int blocksPerRow) {
    switch (format) {
    case TABLE_TQ:
        return static_cast<size_t>((blocksPerRow + 7) >> 3) * TQ_SUPER_BYTES;
    case TABLE_TC2:
        return static_cast<size_t>((blocksPerRow + 1) >> 1) * TC2_BLOCK_BYTES;
    case TABLE_TC3:
        return static_cast<size_t>((blocksPerRow + 1) >> 1) * TC3_BLOCK_BYTES;
    case TABLE_Q8:
        return static_cast<size_t>(blocksPerRow) * 32;
    default:
        return static_cast<size_t>(blocksPerRow) * 16;
    }
}

// The five base-3 digits of `b` as nibbles, digit k in nibble k. `x * 171 >> 9`
// is `x / 3` for every x below 512, so this is `(b / 3^k) % 3` for any byte,
// the out-of-range bytes above 242 included.
__device__ __forceinline__ uint32_t tq_digits5(uint32_t b) {
    const uint32_t q1 = (b * 171u) >> 9;
    const uint32_t q2 = (q1 * 171u) >> 9;
    const uint32_t q3 = (q2 * 171u) >> 9;
    const uint32_t q4 = (q3 * 171u) >> 9;
    const uint32_t q5 = (q4 * 171u) >> 9;
    return (b - 3u * q1) | ((q1 - 3u * q2) << 4) | ((q2 - 3u * q3) << 8) |
           ((q3 - 3u * q4) << 12) | ((q4 - 3u * q5) << 16);
}

// Signed int8 weights for four digit nibbles: digit 0, 1, 2 selects byte
// 0xFF, 0x00, 0x01 of the table word.
__device__ __forceinline__ uint32_t tq_levels4(uint32_t nibbles) {
    return __byte_perm(0x000100FFu, 0u, nibbles);
}

// Elements 16h..16h+15 of the super-block at `super` (4-byte aligned) as
// sixteen int8 weights in element order. They start at digit h % 5 of byte
// 16h / 5 and span at most four bytes.
__device__ __forceinline__ uint4 tq_weights16(const uint8_t* __restrict__ super, int h) {
    const int off = (h * 16) / 5;
    const uint32_t p4 = static_cast<uint32_t>(h * 16 - off * 5) * 4;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(super + (off & ~3));
    const uint32_t sh = static_cast<uint32_t>(off & 3) * 8;
    // An aligned run needs no second word, and for the last run of a
    // super-block that word would lie past it.
    const uint32_t lo = __ldg(words);
    const uint32_t hi = sh ? __ldg(words + 1) : 0u;
    const uint32_t bytes = __funnelshift_r(lo, hi, sh);
    const uint32_t n0 = tq_digits5(bytes & 0xFFu);
    const uint32_t n1 = tq_digits5((bytes >> 8) & 0xFFu);
    const uint32_t n2 = tq_digits5((bytes >> 16) & 0xFFu);
    const uint32_t n3 = tq_digits5(bytes >> 24);
    // The 20 digits as one 80-bit nibble stream, then the 16 from digit h % 5.
    const uint32_t s0 = n0 | (n1 << 20);
    const uint32_t s1 = (n1 >> 12) | (n2 << 8) | (n3 << 28);
    const uint32_t s2 = n3 >> 4;
    const uint32_t first8 = __funnelshift_r(s0, s1, p4);
    const uint32_t last8 = __funnelshift_r(s1, s2, p4);
    return make_uint4(tq_levels4(first8), tq_levels4(first8 >> 16), tq_levels4(last8),
                      tq_levels4(last8 >> 16));
}

// The weight of element `e` (0..255) of the super-block at `super`.
__device__ __forceinline__ int tq_weight1(const uint8_t* __restrict__ super, int e) {
    const uint32_t digits = tq_digits5(__ldg(super + e / 5));
    return static_cast<int>((digits >> (4 * (e % 5))) & 0xFu) - 1;
}

// Forward block-64 Randomized Walsh-Hadamard Transform (`H_64 * D`) across a
// 32-lane warp: lane `l` holds element `l` in `v0` and element `32 + l` in `v1`.
__device__ __forceinline__ void rht64_warp_forward(float& v0, float& v1, int lane) {
    if ((TC_RHT_SIGNS >> lane) & 1ULL) v0 = -v0;
    if ((TC_RHT_SIGNS >> (32 + lane)) & 1ULL) v1 = -v1;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d);
        v0 = (lane & d) ? (p0 - v0) : (v0 + p0);
        v1 = (lane & d) ? (p1 - v1) : (v1 + p1);
    }
    const float a = (v0 + v1) * 0.125f;
    const float b = (v0 - v1) * 0.125f;
    v0 = a;
    v1 = b;
}

__device__ __forceinline__ uint32_t tc_pair_u16(uint32_t idx) {
    return __ldg(TC_PAIR_LUT_I8 + (idx & 0x3FFu));
}

struct TcGlobalLut {
    __device__ __forceinline__ uint32_t operator()(uint32_t idx) const {
        return tc_pair_u16(idx);
    }
};

// Shared-memory 2 KiB pair LUT reader: avoids random L1TEX sector contention
// across 32 lanes (25.3 sectors/lookup in L1 vs direct LDS.U16 in SMEM).
struct TcSmemLut {
    const uint16_t* __restrict__ lut;
    __device__ __forceinline__ uint32_t operator()(uint32_t idx) const {
        return static_cast<uint32_t>(lut[idx & 0x3FFu]);
    }
};

__device__ __forceinline__ void tc_load_smem_lut(uint16_t (&s_lut)[1024]) {
    const uint4* src = reinterpret_cast<const uint4*>(TC_PAIR_LUT_I8);
    uint4* dst = reinterpret_cast<uint4*>(s_lut);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        dst[i] = __ldg(src + i);
    }
    __syncthreads();
}

// Unpacks 16 signed int8 weights (8 pairs) for one quarter of a `tc2` block
// from two consecutive 32-bit words (`lo` holds bits 0..31, `hi` bits 32..37).
// Every shift is a compile-time constant so `nvcc` keeps `lo`/`hi` in registers.
template <typename Lut = TcGlobalLut>
__device__ __forceinline__ uint4 tc2_weights16_pair(uint32_t lo, uint32_t hi, Lut lut = {}) {
    return make_uint4(
        lut(lo) | (lut(lo >> 4) << 16),
        lut(lo >> 8) | (lut(lo >> 12) << 16),
        lut(lo >> 16) | (lut(lo >> 20) << 16),
        lut(__funnelshift_r(lo, hi, 24)) |
            (lut(__funnelshift_r(lo, hi, 28)) << 16));
}

// Unpacks 16 signed int8 weights (8 pairs) for one quarter of a `tc3` block
// from two consecutive 32-bit words (`lo` holds bits 0..31, `hi` bits 32..51).
template <typename Lut = TcGlobalLut>
__device__ __forceinline__ uint4 tc3_weights16_pair(uint32_t lo, uint32_t hi, Lut lut = {}) {
    return make_uint4(
        lut(lo) | (lut(lo >> 6) << 16),
        lut(lo >> 12) | (lut(lo >> 18) << 16),
        lut(__funnelshift_r(lo, hi, 24)) |
            (lut(__funnelshift_r(lo, hi, 30)) << 16),
        lut(hi >> 4) | (lut(hi >> 10) << 16));
}

template <int kBits, typename Lut = TcGlobalLut>
__device__ __forceinline__ uint4 tc_weights16_words(const uint32_t* w, int q16, Lut lut = {}) {
    if constexpr (kBits == 2) {
        uint32_t lo, hi;
        if (q16 == 0) {
            lo = w[0];
            hi = w[1];
        } else if (q16 == 1) {
            lo = w[1];
            hi = w[2];
        } else if (q16 == 2) {
            lo = w[2];
            hi = w[3];
        } else {
            lo = w[3];
            hi = w[0];
        }
        return tc2_weights16_pair(lo, hi, lut);
    } else {
        uint32_t lo, hi;
        if (q16 == 0) {
            lo = w[0];
            hi = w[1];
        } else if (q16 == 1) {
            lo = __funnelshift_r(w[1], w[2], 16);
            hi = __funnelshift_r(w[2], w[3], 16);
        } else if (q16 == 2) {
            lo = w[3];
            hi = w[4];
        } else {
            lo = __funnelshift_r(w[4], w[5], 16);
            hi = __funnelshift_r(w[5], w[0], 16);
        }
        return tc3_weights16_pair(lo, hi, lut);
    }
}

// Quarter `q16` (0..3, elements 16*q16..16*q16+15) of a 16-byte `tc2` block.
template <typename Lut = TcGlobalLut>
__device__ __forceinline__ uint4 tc2_weights16(const uint8_t* __restrict__ blk16, int q16,
                                               Lut lut = {}) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk16);
    const uint32_t lo = __ldg(p + (q16 & 3));
    const uint32_t hi = __ldg(p + ((q16 + 1) & 3));
    return tc2_weights16_pair(lo, hi, lut);
}

// Quarter `q16` (0..3, elements 16*q16..16*q16+15) of a 24-byte `tc3` block.
template <typename Lut = TcGlobalLut>
__device__ __forceinline__ uint4 tc3_weights16(const uint8_t* __restrict__ blk24, int q16,
                                               Lut lut = {}) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk24);
    uint32_t lo, hi;
    if (q16 == 0) {
        lo = __ldg(p);
        hi = __ldg(p + 1);
    } else if (q16 == 1) {
        const uint32_t w1 = __ldg(p + 1);
        const uint32_t w2 = __ldg(p + 2);
        const uint32_t w3 = __ldg(p + 3);
        lo = __funnelshift_r(w1, w2, 16);
        hi = __funnelshift_r(w2, w3, 16);
    } else if (q16 == 2) {
        lo = __ldg(p + 3);
        hi = __ldg(p + 4);
    } else {
        const uint32_t w4 = __ldg(p + 4);
        const uint32_t w5 = __ldg(p + 5);
        const uint32_t w0 = __ldg(p);
        lo = __funnelshift_r(w4, w5, 16);
        hi = __funnelshift_r(w5, w0, 16);
    }
    return tc3_weights16_pair(lo, hi, lut);
}

__device__ __forceinline__ int tc2_weight1(const uint8_t* __restrict__ blk16, int e) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk16);
    const uint32_t bp = static_cast<uint32_t>(e >> 1) * 4u;
    const uint32_t wi = bp >> 5;
    const uint32_t lo = __ldg(p32 + wi);
    const uint32_t hi = __ldg(p32 + ((wi + 1u) & 3u));
    const uint32_t pair = tc_pair_u16(__funnelshift_r(lo, hi, bp & 31u) & 0x3FFu);
    return static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(
        (e & 1) ? (pair >> 8) : pair)));
}

__device__ __forceinline__ int tc3_weight1(const uint8_t* __restrict__ blk24, int e) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk24);
    const uint32_t bp = static_cast<uint32_t>(e >> 1) * 6u;
    const uint32_t wi = bp >> 5;
    const uint32_t hi_wi = (wi == 5u) ? 0u : (wi + 1u);
    const uint32_t lo = __ldg(p32 + wi);
    const uint32_t hi = __ldg(p32 + hi_wi);
    const uint32_t pair = tc_pair_u16(__funnelshift_r(lo, hi, bp & 31u) & 0x3FFu);
    return static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(
        (e & 1) ? (pair >> 8) : pair)));
}
