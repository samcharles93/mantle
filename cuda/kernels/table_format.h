#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "nq4_lut.h"

// The level-table formats kept packed on the device. The codes match
// `TableFormat::code` on the Rust side.
#define TABLE_NQ4 0
#define TABLE_TQ 1

// tq: 52-byte super-blocks of 256 base-3 digits, element e in digit e % 5 of
// byte e / 5, weight digit - 1.
#define TQ_SUPER_BYTES 52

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
    default:
        return false;
    }
}

// Bytes of packed indices per row of `blocksPerRow` 32-column blocks.
__host__ __device__ __forceinline__ size_t table_row_bytes(int format, int blocksPerRow) {
    return format == TABLE_TQ ? static_cast<size_t>((blocksPerRow + 7) >> 3) * TQ_SUPER_BYTES
                              : static_cast<size_t>(blocksPerRow) * 16;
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
