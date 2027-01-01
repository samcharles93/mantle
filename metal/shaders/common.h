#ifndef MANTLE_METAL_COMMON_H
#define MANTLE_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

// Bit-exact BF16 <-> F32 conversion compatible with all Metal 3.x targets.
inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return ushort((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0x0000u));
    }
    uint lsb = (u >> 16) & 1u;
    uint rounded = u + 0x7fffu + lsb;
    return ushort(rounded >> 16);
}

inline float f16_to_f32(ushort bits) {
    return float(as_type<half>(bits));
}

inline ushort f32_to_f16(float x) {
    return as_type<ushort>(half(x));
}

// Signed 4-bit nibble extraction matching Mantle's packed4 layout.
inline int s4_lo(uchar byte) {
    return int(char(byte << 4)) >> 4;
}

inline int s4_hi(uchar byte) {
    return int(char(byte)) >> 4;
}

// Scalar activations.
inline float act_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float act_gelu(float x) {
    return 0.5f * x * (1.0f + erf(x * 0.70710678118654752440f));
}

inline float act_gelu_tanh(float x) {
    const float k0 = 0.79788456080286535588f; // sqrt(2/pi)
    const float k1 = 0.044715f;
    float inner = k0 * (x + k1 * x * x * x);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float apply_gate_act(float gate, float up, uint act_kind) {
    // 0 = silu, 1 = gelu (tanh), 2 = gelu (exact), 3 = identity (up only)
    if (act_kind == 0u) {
        return act_silu(gate) * up;
    } else if (act_kind == 1u) {
        return act_gelu_tanh(gate) * up;
    } else if (act_kind == 2u) {
        return act_gelu(gate) * up;
    }
    return up;
}

// Fast in-place 64-point Walsh-Hadamard Transform across two SIMD groups or single thread.
inline void fwht64_thread(thread float* v) {
    for (uint h = 1u; h < 64u; h <<= 1u) {
        for (uint i = 0u; i < 64u; i += (h << 1u)) {
            for (uint j = i; j < i + h; ++j) {
                float a = v[j];
                float b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const float inv_sqrt64 = 0.125f;
    for (uint i = 0u; i < 64u; ++i) {
        v[i] *= inv_sqrt64;
    }
}

#endif // MANTLE_METAL_COMMON_H
