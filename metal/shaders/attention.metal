#include "common.h"

struct KvStoreParams {
    uint head_kv;
    uint head_dim;
    uint cache_len;
    uint pos;
    uint count;
};

struct AttnDecodeParams {
    uint head_count;
    uint head_kv;
    uint head_dim;
    uint cache_len;
    uint seq_len;
    uint window;
    uint splits;
    float scale;
    float softcap;
};

struct AttnPrefillParams {
    uint head_count;
    uint head_kv;
    uint head_dim;
    uint cache_len;
    uint start_pos;
    uint count;
    uint window;
    uint kv_is_q8;
    float scale;
    float softcap;
};

// Store F32 K/V rows into F16 KV cache slots (ring buffer modulo cache_len).
kernel void kv_store_f16(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device ushort* kv_k [[buffer(2)]],
    device ushort* kv_v [[buffer(3)]],
    constant KvStoreParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || h >= p.head_kv || t >= p.count) return;
    uint slot = (p.pos + t) % p.cache_len;
    ulong src = (ulong(t) * ulong(p.head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(d);
    ulong dst = (ulong(slot) * ulong(p.head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(d);
    kv_k[dst] = f32_to_f16(k[src]);
    kv_v[dst] = f32_to_f16(v[src]);
}

// Store F32 K/V rows into Q8 KV cache (symmetric per-head-row scale).
kernel void kv_store_q8(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device char* kv_k [[buffer(2)]],
    device char* kv_v [[buffer(3)]],
    device float* kv_ks [[buffer(4)]],
    device float* kv_vs [[buffer(5)]],
    constant KvStoreParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint t = gid.y;
    if (h >= p.head_kv || t >= p.count) return;
    uint slot = (p.pos + t) % p.cache_len;
    ulong src_base = (ulong(t) * ulong(p.head_kv) + ulong(h)) * ulong(p.head_dim);
    ulong dst_base = (ulong(slot) * ulong(p.head_kv) + ulong(h)) * ulong(p.head_dim);
    ulong scale_idx = ulong(slot) * ulong(p.head_kv) + ulong(h);

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (uint d = 0u; d < p.head_dim; ++d) {
        k_max = max(k_max, fabs(k[src_base + d]));
        v_max = max(v_max, fabs(v[src_base + d]));
    }
    float ks = k_max > 0.0f ? (k_max / 127.0f) : 0.0f;
    float vs = v_max > 0.0f ? (v_max / 127.0f) : 0.0f;
    float ki = ks > 0.0f ? (127.0f / k_max) : 0.0f;
    float vi = vs > 0.0f ? (127.0f / v_max) : 0.0f;
    kv_ks[scale_idx] = ks;
    kv_vs[scale_idx] = vs;
    for (uint d = 0u; d < p.head_dim; ++d) {
        kv_k[dst_base + d] = char(clamp(int(rint(k[src_base + d] * ki)), -127, 127));
        kv_v[dst_base + d] = char(clamp(int(rint(v[src_base + d] * vi)), -127, 127));
    }
}

inline float apply_softcap(float score, float softcap) {
    if (softcap > 0.0f) {
        return tanh(score / softcap) * softcap;
    }
    return score;
}

// Split-KV Flash-Decoding attention for F16 KV cache.
kernel void attn_decode_f16(
    device const float* q [[buffer(0)]],
    device const ushort* kv_k [[buffer(1)]],
    device const ushort* kv_v [[buffer(2)]],
    device float* partial_ml [[buffer(3)]],
    device float* partial_acc [[buffer(4)]],
    constant AttnDecodeParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.head_count || sp >= p.splits) return;
    uint group = p.head_count / p.head_kv;
    uint kh = h / max(group, 1u);

    uint start = (p.window > 0u && p.seq_len > p.window) ? (p.seq_len - p.window) : 0u;
    uint total = p.seq_len - start;
    uint per_split = (total + p.splits - 1u) / p.splits;
    uint t0 = start + sp * per_split;
    uint t1 = min(t0 + per_split, p.seq_len);

    device const float* qh = q + ulong(h) * ulong(p.head_dim);
    ulong out_ml = (ulong(h) * ulong(p.splits) + ulong(sp)) * 2ul;
    ulong out_acc = (ulong(h) * ulong(p.splits) + ulong(sp)) * ulong(p.head_dim);

    if (t0 >= t1) {
        if (tid == 0u) {
            partial_ml[out_ml] = -INFINITY;
            partial_ml[out_ml + 1u] = 0.0f;
        }
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            partial_acc[out_acc + d] = 0.0f;
        }
        return;
    }

    float m = -INFINITY;
    float l = 0.0f;
    threadgroup float score_sh[1];
    threadgroup float partials[8];
    // Per-thread accumulator assuming head_dim <= 256 with tg_size >= 32.
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint t = t0; t < t1; ++t) {
        uint slot = t % p.cache_len;
        ulong kb = (ulong(slot) * ulong(p.head_kv) + ulong(kh)) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            dot = fma(qh[d], f16_to_f32(kv_k[kb + d]), dot);
        }
        dot = simd_sum(dot);
        if ((tid & 31u) == 0u) partials[tid >> 5] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total_dot = 0.0f;
            uint nsg = (tg_size + 31u) / 32u;
            for (uint i = 0u; i < nsg; ++i) total_dot += partials[i];
            score_sh[0] = apply_softcap(total_dot * p.scale, p.softcap);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = score_sh[0];
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float beta = exp(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        uint k_idx = 0u;
        for (uint d = tid; d < p.head_dim && k_idx < 8u; d += tg_size, ++k_idx) {
            acc[k_idx] = fma(beta, f16_to_f32(kv_v[kb + d]), acc[k_idx] * alpha);
        }
    }
    if (tid == 0u) {
        partial_ml[out_ml] = m;
        partial_ml[out_ml + 1u] = l;
    }
    uint k_idx = 0u;
    for (uint d = tid; d < p.head_dim && k_idx < 8u; d += tg_size, ++k_idx) {
        partial_acc[out_acc + d] = acc[k_idx];
    }
}

// Split-KV Flash-Decoding attention for Q8 KV cache.
kernel void attn_decode_q8(
    device const float* q [[buffer(0)]],
    device const char* kv_k [[buffer(1)]],
    device const char* kv_v [[buffer(2)]],
    device const float* kv_ks [[buffer(3)]],
    device const float* kv_vs [[buffer(4)]],
    device float* partial_ml [[buffer(5)]],
    device float* partial_acc [[buffer(6)]],
    constant AttnDecodeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.head_count || sp >= p.splits) return;
    uint group = p.head_count / p.head_kv;
    uint kh = h / max(group, 1u);

    uint start = (p.window > 0u && p.seq_len > p.window) ? (p.seq_len - p.window) : 0u;
    uint total = p.seq_len - start;
    uint per_split = (total + p.splits - 1u) / p.splits;
    uint t0 = start + sp * per_split;
    uint t1 = min(t0 + per_split, p.seq_len);

    device const float* qh = q + ulong(h) * ulong(p.head_dim);
    ulong out_ml = (ulong(h) * ulong(p.splits) + ulong(sp)) * 2ul;
    ulong out_acc = (ulong(h) * ulong(p.splits) + ulong(sp)) * ulong(p.head_dim);

    if (t0 >= t1) {
        if (tid == 0u) {
            partial_ml[out_ml] = -INFINITY;
            partial_ml[out_ml + 1u] = 0.0f;
        }
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            partial_acc[out_acc + d] = 0.0f;
        }
        return;
    }

    float m = -INFINITY;
    float l = 0.0f;
    threadgroup float score_sh[1];
    threadgroup float partials[8];
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint t = t0; t < t1; ++t) {
        uint slot = t % p.cache_len;
        ulong scale_idx = ulong(slot) * ulong(p.head_kv) + ulong(kh);
        ulong kb = scale_idx * ulong(p.head_dim);
        float ks = kv_ks[scale_idx];
        float vs = kv_vs[scale_idx];
        float dot = 0.0f;
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            dot = fma(qh[d], float(kv_k[kb + d]) * ks, dot);
        }
        dot = simd_sum(dot);
        if ((tid & 31u) == 0u) partials[tid >> 5] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total_dot = 0.0f;
            uint nsg = (tg_size + 31u) / 32u;
            for (uint i = 0u; i < nsg; ++i) total_dot += partials[i];
            score_sh[0] = apply_softcap(total_dot * p.scale, p.softcap);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = score_sh[0];
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float beta = exp(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        uint k_idx = 0u;
        for (uint d = tid; d < p.head_dim && k_idx < 8u; d += tg_size, ++k_idx) {
            acc[k_idx] = fma(beta, float(kv_v[kb + d]) * vs, acc[k_idx] * alpha);
        }
    }
    if (tid == 0u) {
        partial_ml[out_ml] = m;
        partial_ml[out_ml + 1u] = l;
    }
    uint k_idx = 0u;
    for (uint d = tid; d < p.head_dim && k_idx < 8u; d += tg_size, ++k_idx) {
        partial_acc[out_acc + d] = acc[k_idx];
    }
}

// Reduce split-KV partial (m, l, acc) across splits into final output.
kernel void attn_decode_reduce(
    device const float* partial_ml [[buffer(0)]],
    device const float* partial_acc [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant AttnDecodeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    if (h >= p.head_count || d >= p.head_dim) return;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        float m = partial_ml[(ulong(h) * ulong(p.splits) + ulong(sp)) * 2ul];
        m_max = max(m_max, m);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        ulong ml = (ulong(h) * ulong(p.splits) + ulong(sp)) * 2ul;
        float m = partial_ml[ml];
        float l = partial_ml[ml + 1u];
        if (l > 0.0f) {
            float w = exp(m - m_max);
            l_sum += l * w;
            acc += partial_acc[(ulong(h) * ulong(p.splits) + ulong(sp)) * ulong(p.head_dim) + ulong(d)] * w;
        }
    }
    out[ulong(h) * ulong(p.head_dim) + ulong(d)] = l_sum > 0.0f ? (acc / l_sum) : 0.0f;
}

// Causal prefill attention (F16 KV cache).
kernel void attn_prefill(
    device const float* q [[buffer(0)]],
    device const ushort* kv_k [[buffer(1)]],
    device const ushort* kv_v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnPrefillParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.head_count || qi >= p.count) return;
    uint group = p.head_count / p.head_kv;
    uint kh = h / max(group, 1u);
    uint abs_pos = p.start_pos + qi;
    uint end_t = abs_pos + 1u;
    uint start_t = (p.window > 0u && end_t > p.window) ? (end_t - p.window) : 0u;

    device const float* qh = q + (ulong(qi) * ulong(p.head_count) + ulong(h)) * ulong(p.head_dim);
    ulong out_base = (ulong(qi) * ulong(p.head_count) + ulong(h)) * ulong(p.head_dim);

    float m = -INFINITY;
    float l = 0.0f;
    threadgroup float score_sh[1];
    threadgroup float partials[8];
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint t = start_t; t < end_t; ++t) {
        uint slot = t % p.cache_len;
        ulong kb = (ulong(slot) * ulong(p.head_kv) + ulong(kh)) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            dot = fma(qh[d], f16_to_f32(kv_k[kb + d]), dot);
        }
        dot = simd_sum(dot);
        if ((tid & 31u) == 0u) partials[tid >> 5] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total_dot = 0.0f;
            uint nsg = (tg_size + 31u) / 32u;
            for (uint i = 0u; i < nsg; ++i) total_dot += partials[i];
            score_sh[0] = apply_softcap(total_dot * p.scale, p.softcap);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = score_sh[0];
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float beta = exp(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        uint k_idx = 0u;
        for (uint d = tid; d < p.head_dim && k_idx < 8u; d += tg_size, ++k_idx) {
            acc[k_idx] = fma(beta, f16_to_f32(kv_v[kb + d]), acc[k_idx] * alpha);
        }
    }
    float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    uint k_idx = 0u;
    for (uint d = tid; d < p.head_dim && k_idx < 8u; d += tg_size, ++k_idx) {
        out[out_base + d] = acc[k_idx] * inv_l;
    }
}
