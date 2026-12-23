#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Portable Hadamard-rotated FP4 (E2M1) KV cache primitives with per-16 FP8 E4M3
// scales (4.5 bits/element). Runs on every architecture from sm_75 through
// sm_120 without architecture-specific FP4 PTX instructions.
//
// Layout per row of `kv_stride` elements (where head_dim in {32,64,128,256,512}
// and kv_stride % 16 == 0):
//   - packed nibbles: kv_stride / 2 bytes; byte b holds element 2b in the low
//     nibble and element 2b + 1 in the high nibble.
//   - scales: kv_stride / 16 bytes; one non-negative OCP FP8 E4M3 byte per
//     contiguous 16-element group, capped at 0x7E (448.0, never 0x7F NaN).
//
// Orthogonal rotation per head:
//   - Forward:  R(x)   = H_d(D * x)  (applied to Q before attention and K/V on store)
//   - Inverse:  R^T(y) = D * H_d(y)  (applied to attention output O after attention)
// where H_d is the normalized Sylvester Walsh-Hadamard transform and D is a
// deterministic Rademacher diagonal (+1/-1) that breaks DC/constant-channel
// alignment as well as single-channel spikes.

static constexpr int KV_FP4_BLOCK = 16;

// Cache mode values carried in AttnDecodeArgs::{use_q8_k, use_q8_v}.
static constexpr int KV_MODE_F16 = 0;
static constexpr int KV_MODE_Q8 = 1;
static constexpr int KV_MODE_FP4 = 2;

__device__ __forceinline__ uint32_t fp4_hadamard_sign_bit(int i) {
    uint32_t x = static_cast<uint32_t>(i) * 0x9E3779B1u + 0x85EBCA77u;
    x ^= x >> 16;
    x *= 0xC2B2AE3Du;
    return (x & 1u) << 31;
}

__device__ __forceinline__ float fp4_apply_sign(float x, int i) {
    return __uint_as_float(__float_as_uint(x) ^ fp4_hadamard_sign_bit(i));
}

// Scale factor to undo the 2^-126 exponent bias of fp4_unpack_x8_field.
// Splitting 2^126 as 2^63 * 2^63 keeps both intermediate operands ~50 bits
// clear of f32 overflow and subnormal underflow.
static constexpr float FP4_HALF_FIELD_SCALE = 0x1p63f;

// Decodes a positive OCP FP8 E4M3 scale byte (0x00..=0x7E) to f32 in two
// instructions: shifting by 20 places E4M3 normals and subnormals into the
// exact f32 exponent/mantissa fields scaled by 2^-120.
__device__ __forceinline__ float fp4_e4m3_to_f32(uint8_t s) {
    const uint32_t u = static_cast<uint32_t>(s) & 0x7Fu;
    return __uint_as_float(u << 20) * 0x1p120f;
}

// Encodes a non-negative f32 scale to OCP FP8 E4M3 (0x00..=0x7E, round-to-nearest-even).
__device__ __forceinline__ uint8_t fp4_e4m3_from_f32(float s) {
    if (!(s > 0.0f)) {
        return 0u;
    }
    if (s >= 448.0f) {
        return 0x7Eu;
    }
    if (s < 0.015625f) { // 2^-6: subnormal range, 0x08 seamlessly becomes smallest normal
        const int q = __float2int_rn(s * 512.0f);
        return static_cast<uint8_t>(q < 0 ? 0 : q);
    }
    const uint32_t bits = __float_as_uint(s);
    uint32_t exp = ((bits >> 23) & 0xFFu) - 120u;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t q = mant >> 20;
    const uint32_t rem = mant & 0xFFFFFu;
    constexpr uint32_t half = 1u << 19;
    if (rem > half || (rem == half && (q & 1u))) {
        q++;
    }
    if (q == 8u) {
        q = 0u;
        exp++;
    }
    const uint32_t code = (exp << 3) | q;
    return static_cast<uint8_t>(code > 0x7Eu ? 0x7Eu : code);
}

// Encodes one scaled float into a 4-bit E2M1 nibble (round-to-nearest-even):
// magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 is sign.
__device__ __forceinline__ uint32_t fp4_e2m1_from_f32(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    const uint32_t mag = static_cast<uint32_t>(a > 0.25f) +
                         static_cast<uint32_t>(a >= 0.75f) +
                         static_cast<uint32_t>(a > 1.25f) +
                         static_cast<uint32_t>(a >= 1.75f) +
                         static_cast<uint32_t>(a > 2.5f) +
                         static_cast<uint32_t>(a >= 3.5f) +
                         static_cast<uint32_t>(a > 5.0f);
    return sign | mag;
}

// Decodes one 4-bit E2M1 nibble into its exact value times 2^-126 in two
// integer instructions: placing the nibble in bits 31..28 and arithmetic
// right-shifting by 6 puts sign at bit 31 and (e1,e0,m0) at bits 24..22,
// matching IEEE-754 f32 normals (m=2..7) and subnormals (m=0,1) exactly.
__device__ __forceinline__ float fp4_e2m1_field(uint32_t nib) {
    const int w = static_cast<int>(nib << 28);
    return __int_as_float((w >> 6) & static_cast<int>(0x81C00000u));
}

// Unpacks 8 consecutive E2M1 nibbles (one uint32_t) into exact values * 2^-126.
__device__ __forceinline__ void fp4_unpack_x8_field(uint32_t raw, float (&dst)[8]) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int w = static_cast<int>(raw << (28 - 4 * i));
        dst[i] = __int_as_float((w >> 6) & static_cast<int>(0x81C00000u));
    }
}

// Decodes one 4-bit E2M1 nibble into 2x its value in f32 (for callers that
// multiply by `scale * 0.5f`).
__device__ __forceinline__ float fp4_e2m1_x2_to_f32(uint32_t nib) {
    return (fp4_e2m1_field(nib) * 0x1p64f) * 0x1p63f;
}

// Unpacks 8 consecutive E2M1 nibbles (one uint32_t) multiplied by `scale`.
__device__ __forceinline__ void fp4_unpack_x8(uint32_t raw, float scale, float (&dst)[8]) {
    const float s1 = scale * FP4_HALF_FIELD_SCALE;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int w = static_cast<int>(raw << (28 - 4 * i));
        dst[i] = (__int_as_float((w >> 6) & static_cast<int>(0x81C00000u)) * FP4_HALF_FIELD_SCALE) * s1;
    }
}

// Unpacks 4 consecutive E2M1 nibbles (one uint16_t) multiplied by `scale`.
__device__ __forceinline__ void fp4_unpack_x4(uint16_t raw, float scale, float (&dst)[4]) {
    const float s1 = scale * FP4_HALF_FIELD_SCALE;
    const uint32_t bits = static_cast<uint32_t>(raw);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int w = static_cast<int>(bits << (28 - 4 * i));
        dst[i] = (__int_as_float((w >> 6) & static_cast<int>(0x81C00000u)) * FP4_HALF_FIELD_SCALE) * s1;
    }
}

// Normalized Sylvester Walsh-Hadamard transform of length D = 32 * E over one
// warp, with lane `lane` holding contiguous elements `lane * E .. lane * E + E - 1`.
template <int E>
__device__ __forceinline__ void fp4_wht_warp(float (&v)[E], int lane) {
    static_assert(E == 1 || E == 2 || E == 4 || E == 8 || E == 16,
                  "fp4_wht_warp supports head_dim in {32, 64, 128, 256, 512}");
#pragma unroll
    for (int s = 1; s < E; s <<= 1) {
#pragma unroll
        for (int i = 0; i < E; i += (s << 1)) {
#pragma unroll
            for (int j = 0; j < s; j++) {
                const float a = v[i + j];
                const float b = v[i + j + s];
                v[i + j] = a + b;
                v[i + j + s] = a - b;
            }
        }
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & s) != 0;
#pragma unroll
        for (int i = 0; i < E; i++) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], s);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float inv_sqrt_d = (E == 1)  ? 0.1767766952966369f
                               : (E == 2)  ? 0.125f
                               : (E == 4)  ? 0.08838834764831845f
                               : (E == 8)  ? 0.0625f
                                           : 0.04419417382415922f;
#pragma unroll
    for (int i = 0; i < E; i++) {
        v[i] *= inv_sqrt_d;
    }
}

// Forward R(x) = H_d(D * x) or inverse R^T(x) = D * H_d(x) in place over one
// head of width D = 32 * E.
template <int E, bool FORWARD>
__device__ __forceinline__ void fp4_rotate_head_warp(float (&v)[E], int lane) {
    const int base = lane * E;
    if constexpr (FORWARD) {
#pragma unroll
        for (int i = 0; i < E; i++) {
            v[i] = fp4_apply_sign(v[i], base + i);
        }
        fp4_wht_warp<E>(v, lane);
    } else {
        fp4_wht_warp<E>(v, lane);
#pragma unroll
        for (int i = 0; i < E; i++) {
            v[i] = fp4_apply_sign(v[i], base + i);
        }
    }
}

// Loads one head of width D = 32 * E, applies forward R(x) = H_d(D * x),
// quantizes each 16-element group to E2M1 nibbles + E4M3 scale, and writes
// coalesced packed bytes to `qdst` (D/2 bytes) and scales to `sdst` (D/16 bytes).
template <int E>
__device__ __forceinline__ void fp4_rotate_quantize_head_warp(
    const float* __restrict__ src,
    uint8_t* __restrict__ qdst,
    uint8_t* __restrict__ sdst,
    int lane)
{
    float v[E];
    const int base = lane * E;
#pragma unroll
    for (int i = 0; i < E; i++) {
        v[i] = src[base + i];
    }
    fp4_rotate_head_warp<E, true>(v, lane);

    // Per-16-element group absmax.
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < E; i++) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    constexpr int LANES_PER_GROUP = 16 / E;
#pragma unroll
    for (int s = LANES_PER_GROUP / 2; s > 0; s >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    }

    // Encode scale to E4M3 and quantize using the decoded scale so E4M3
    // rounding does not introduce a systematic gain bias.
    const uint8_t s_u8 = fp4_e4m3_from_f32(amax * (1.0f / 6.0f));
    const float s_dec = fp4_e4m3_to_f32(s_u8);
    const float inv_s = (s_dec > 0.0f) ? (1.0f / s_dec) : 0.0f;
    if ((lane & (LANES_PER_GROUP - 1)) == 0) {
        sdst[base >> 4] = s_u8;
    }

    if constexpr (E == 1) {
        const uint32_t nib = fp4_e2m1_from_f32(v[0] * inv_s);
        const uint32_t hi = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
        if ((lane & 1) == 0) {
            qdst[lane >> 1] = static_cast<uint8_t>(nib | (hi << 4));
        }
    } else if constexpr (E == 2) {
        const uint32_t lo = fp4_e2m1_from_f32(v[0] * inv_s);
        const uint32_t hi = fp4_e2m1_from_f32(v[1] * inv_s);
        qdst[lane] = static_cast<uint8_t>(lo | (hi << 4));
    } else if constexpr (E == 4) {
        const uint32_t b0 = fp4_e2m1_from_f32(v[0] * inv_s) |
                            (fp4_e2m1_from_f32(v[1] * inv_s) << 4);
        const uint32_t b1 = fp4_e2m1_from_f32(v[2] * inv_s) |
                            (fp4_e2m1_from_f32(v[3] * inv_s) << 4);
        reinterpret_cast<uint16_t*>(qdst)[lane] =
            static_cast<uint16_t>(b0 | (b1 << 8));
    } else if constexpr (E == 8) {
        uint32_t word = 0u;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            word |= fp4_e2m1_from_f32(v[i] * inv_s) << (4 * i);
        }
        reinterpret_cast<uint32_t*>(qdst)[lane] = word;
    } else { // E == 16
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            w0 |= fp4_e2m1_from_f32(v[i] * inv_s) << (4 * i);
            w1 |= fp4_e2m1_from_f32(v[i + 8] * inv_s) << (4 * i);
        }
        reinterpret_cast<uint2*>(qdst)[lane] = make_uint2(w0, w1);
    }
}
