#include "common.h"

struct RmsNormParams {
    uint dim;
    uint rows;
    float eps;
    float add_weight_one;
};

struct RopeParams {
    uint head_count;
    uint head_dim;
    uint rope_half;
    uint pos;
    float attn_scale;
};

struct QkPrepParams {
    uint q_heads;
    uint k_heads;
    uint head_dim;
    uint rope_half;
    uint pos;
    uint cache_len;
    uint kv_is_q8;
    float eps;
    float attn_scale;
};

struct EmbedParams {
    uint hidden;
    uint vocab_size;
    uint count;
    uint dtype; // 0=f32, 1=f16, 2=bf16, 3=q8, 4=k4
    float scale;
};

kernel void rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float* xr = x + ulong(row) * ulong(p.dim);
    device float* orow = out + ulong(row) * ulong(p.dim);
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float partials[8];
    uint sg = tid / 32u;
    uint lane = tid % 32u;
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    uint nsg = (tg_size + 31u) / 32u;
    for (uint i = 0u; i < nsg; ++i) total += partials[i];
    float inv = rsqrt(total / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tg_size) {
        float w = weight[i] + p.add_weight_one;
        orow[i] = xr[i] * inv * w;
    }
}

kernel void residual_add_rmsnorm(
    device float* residual [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.dim);
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = residual[base + i] + delta[base + i];
        residual[base + i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float partials[8];
    uint sg = tid / 32u;
    uint lane = tid % 32u;
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    uint nsg = (tg_size + 31u) / 32u;
    for (uint i = 0u; i < nsg; ++i) total += partials[i];
    float inv = rsqrt(total / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tg_size) {
        float w = weight[i] + p.add_weight_one;
        out[base + i] = residual[base + i] * inv * w;
    }
}

kernel void rope(
    device float* x [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    constant RopeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint h = gid.y;
    if (h >= p.head_count || i >= p.rope_half) return;
    device float* vh = x + ulong(h) * ulong(p.head_dim);
    float angle = float(p.pos) * inv_freq[i];
    float c = cos(angle) * p.attn_scale;
    float s = sin(angle) * p.attn_scale;
    float x0 = vh[i];
    float x1 = vh[i + p.rope_half];
    vh[i] = x0 * c - x1 * s;
    vh[i + p.rope_half] = x0 * s + x1 * c;
}

kernel void qk_prep_decode(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    device ushort* kv_k_f16 [[buffer(6)]],
    device ushort* kv_v_f16 [[buffer(7)]],
    constant QkPrepParams& p [[buffer(8)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    bool is_q = head < p.q_heads;
    uint h = is_q ? head : (head - p.q_heads);
    if (!is_q && h >= p.k_heads) return;

    device float* vec = is_q ? (q + ulong(h) * ulong(p.head_dim))
                             : (k + ulong(h) * ulong(p.head_dim));
    device const float* nw = is_q ? q_norm : k_norm;

    // Optional per-head RMSNorm (skipped if nw is null pointer via eps < 0 sentinel).
    if (p.eps >= 0.0f) {
        float ss = 0.0f;
        for (uint i = tid; i < p.head_dim; i += tg_size) {
            float val = vec[i];
            ss = fma(val, val, ss);
        }
        ss = simd_sum(ss);
        threadgroup float partials[8];
        if ((tid & 31u) == 0u) partials[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        uint nsg = (tg_size + 31u) / 32u;
        for (uint i = 0u; i < nsg; ++i) total += partials[i];
        float inv = rsqrt(total / float(p.head_dim) + p.eps);
        for (uint i = tid; i < p.head_dim; i += tg_size) {
            vec[i] = vec[i] * inv * nw[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // RoPE rotation.
    for (uint i = tid; i < p.rope_half; i += tg_size) {
        float angle = float(p.pos) * inv_freq[i];
        float c = cos(angle) * p.attn_scale;
        float s = sin(angle) * p.attn_scale;
        float x0 = vec[i];
        float x1 = vec[i + p.rope_half];
        vec[i] = x0 * c - x1 * s;
        vec[i + p.rope_half] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store K and V into F16 KV cache slot.
    if (!is_q && p.kv_is_q8 == 0u) {
        uint slot = p.pos % p.cache_len;
        ulong base = (ulong(slot) * ulong(p.k_heads) + ulong(h)) * ulong(p.head_dim);
        device const float* vh = v + ulong(h) * ulong(p.head_dim);
        for (uint i = tid; i < p.head_dim; i += tg_size) {
            kv_k_f16[base + i] = f32_to_f16(vec[i]);
            kv_v_f16[base + i] = f32_to_f16(vh[i]);
        }
    }
}

kernel void embed_gather(
    device const uchar* table [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint t = gid.y;
    if (i >= p.hidden || t >= p.count) return;
    uint tok = tokens[t];
    if (tok >= p.vocab_size) {
        out[ulong(t) * ulong(p.hidden) + ulong(i)] = 0.0f;
        return;
    }
    ulong idx = ulong(tok) * ulong(p.hidden) + ulong(i);
    float val = 0.0f;
    if (p.dtype == 0u) {
        val = ((device const float*)table)[idx];
    } else if (p.dtype == 1u) {
        val = f16_to_f32(((device const ushort*)table)[idx]);
    } else if (p.dtype == 2u) {
        val = bf16_to_f32(((device const ushort*)table)[idx]);
    }
    out[ulong(t) * ulong(p.hidden) + ulong(i)] = val * p.scale;
}
