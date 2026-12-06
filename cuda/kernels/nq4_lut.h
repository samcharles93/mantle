#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// nq4 level table (mcf::NQ4_LEVELS) packed as four little-endian words of four
// int8 levels each. A device test runs every (code, position) pair against the
// host table, so a drift between the two fails there.
#define NQ4_LUT_W0 0xBFAD9881u
#define NQ4_LUT_W1 0xF6EADDCFu
#define NQ4_LUT_W2 0x26190D01u
#define NQ4_LUT_W3 0x71594535u

// Maps the four nibbles in the low 16 bits of `w` (nibble i = element i) to
// four int8 levels in element order. A byte permute reads only a 3-bit index,
// so the table is split in two halves of eight levels and the nibble's top bit
// picks which half supplies each byte.
__device__ __forceinline__ uint32_t nq4_levels4(uint32_t w) {
    const uint32_t idx = w & 0x7777u;
    const uint32_t low = __byte_perm(NQ4_LUT_W0, NQ4_LUT_W1, idx);
    const uint32_t high = __byte_perm(NQ4_LUT_W2, NQ4_LUT_W3, idx);
    const uint32_t pick = 0x3210u | ((w & 0x8888u) >> 1);
    return __byte_perm(low, high, pick);
}

__device__ __forceinline__ float nq4_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

// Four packed bytes (eight nibbles, even element in the low nibble) to eight
// int8 levels in element order.
__device__ __forceinline__ void nq4_levels8(uint32_t w, uint32_t& first4, uint32_t& last4) {
    first4 = nq4_levels4(w);
    last4 = nq4_levels4(w >> 16);
}

// The int8 level of one nibble (0..15).
__device__ __forceinline__ int nq4_level1(uint32_t nibble) {
    const uint32_t n = nibble & 0xFu;
    const uint32_t word = (n & 8u) ? ((n & 4u) ? NQ4_LUT_W3 : NQ4_LUT_W2)
                                   : ((n & 4u) ? NQ4_LUT_W1 : NQ4_LUT_W0);
    return static_cast<int8_t>(__byte_perm(word, 0u, n & 3u));
}
