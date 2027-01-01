#include "common.h"

struct ElemParams {
    uint n;
    uint op; // 0=add, 1=mul, 2=scale, 3=silu, 4=gelu_tanh, 5=gelu, 6=swiglu, 7=geglu, 8=softcap, 9=bf16_round, 10=copy, 11=add_scaled
    float scalar;
};

struct QuantActParams {
    uint rows;
    uint blocks;
};

struct ArgmaxParams {
    uint n;
    uint groups;
};

kernel void elementwise(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    float av = a[i];
    float bv = b[i];
    float r = av;
    switch (p.op) {
        case 0u: r = av + bv; break;
        case 1u: r = av * bv; break;
        case 2u: r = av * p.scalar; break;
        case 3u: r = act_silu(av); break;
        case 4u: r = act_gelu_tanh(av); break;
        case 5u: r = act_gelu(av); break;
        case 6u: r = act_silu(av) * bv; break;
        case 7u: r = act_gelu_tanh(av) * bv; break;
        case 8u: r = tanh(av / p.scalar) * p.scalar; break;
        case 9u: r = bf16_to_f32(f32_to_bf16(av)); break;
        case 10u: r = av; break;
        case 11u: r = fma(bv, p.scalar, av); break;
        default: r = av; break;
    }
    out[i] = r;
}

// Block-32 Q8 activation quantization matching `quantize_activation_blocks`.
kernel void quantize_act_q8(
    device const float* x [[buffer(0)]],
    device char* out_q [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant QuantActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    if (blk >= p.blocks || row >= p.rows) return;
    ulong bi = ulong(row) * ulong(p.blocks) + ulong(blk);
    ulong base = bi * 32ul;
    float amax = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
        amax = max(amax, fabs(x[base + i]));
    }
    float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    float inv = scale > 0.0f ? (127.0f / amax) : 0.0f;
    out_scales[bi] = scale;
    for (uint i = 0u; i < 32u; ++i) {
        float q = rint(x[base + i] * inv);
        out_q[base + i] = char(clamp(int(q), -127, 127));
    }
}

kernel void ffn_act_quant_q8(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device char* out_q [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant QuantActParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    if (blk >= p.blocks || row >= p.rows) return;
    ulong bi = ulong(row) * ulong(p.blocks) + ulong(blk);
    ulong base = bi * 32ul;
    float vals[32];
    float amax = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
        float v = act_silu(gate[base + i]) * up[base + i];
        vals[i] = v;
        amax = max(amax, fabs(v));
    }
    float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    float inv = scale > 0.0f ? (127.0f / amax) : 0.0f;
    out_scales[bi] = scale;
    for (uint i = 0u; i < 32u; ++i) {
        float q = rint(vals[i] * inv);
        out_q[base + i] = char(clamp(int(q), -127, 127));
    }
}

kernel void argmax(
    device const float* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idx [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0u;
    uint stride = p.groups * tg_size;
    for (uint idx = group * tg_size + tid; idx < p.n; idx += stride) {
        float v = logits[idx];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    threadgroup float s_vals[256];
    threadgroup uint s_idx[256];
    s_vals[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = tg_size >> 1; step > 0u; step >>= 1) {
        if (tid < step) {
            float ov = s_vals[tid + step];
            uint oi = s_idx[tid + step];
            if (ov > s_vals[tid] || (ov == s_vals[tid] && oi < s_idx[tid])) {
                s_vals[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial_vals[group] = s_vals[0];
        partial_idx[group] = s_idx[0];
    }
}

kernel void argmax_final(
    device const float* partial_vals [[buffer(0)]],
    device const uint* partial_idx [[buffer(1)]],
    device uint* out_token [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.groups; i += tg_size) {
        float v = partial_vals[i];
        uint idx = partial_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    threadgroup float s_vals[256];
    threadgroup uint s_idx[256];
    s_vals[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half = tg_size >> 1; half > 0u; half >>= 1) {
        if (tid < half) {
            float ov = s_vals[tid + half];
            uint oi = s_idx[tid + half];
            if (ov > s_vals[tid] || (ov == s_vals[tid] && oi < s_idx[tid])) {
                s_vals[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_token[0] = s_idx[0];
    }
}
