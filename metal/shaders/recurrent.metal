#include "common.h"

struct ShortConvParams {
    uint embd;
    uint klen;
};

struct DeltaNetParams {
    uint conv_dim;
    uint conv_klen;
    uint num_k_heads;
    uint num_v_heads;
    uint head_k_dim;
    uint head_v_dim;
    uint is_sigmoid;
};

struct MambaParams {
    uint num_heads;
    uint head_dim;
    uint d_state;
    uint conv_channels;
    uint klen;
};

// Depthwise causal short convolution with gated input/output (LFM).
kernel void shortconv(
    device const float* proj [[buffer(0)]],   // [3 * embd] (b, c, x)
    device const float* conv_w [[buffer(1)]], // [embd * klen]
    device float* state [[buffer(2)]],        // [embd * (klen - 1)]
    device float* out [[buffer(3)]],          // [embd]
    constant ShortConvParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.embd) return;
    float b = proj[i];
    float c = proj[p.embd + i];
    float x = proj[2u * p.embd + i];
    float bx = b * x;

    uint state_len = p.klen > 0u ? (p.klen - 1u) : 0u;
    ulong sb = ulong(i) * ulong(state_len);
    ulong wb = ulong(i) * ulong(p.klen);

    float acc = 0.0f;
    for (uint k = 0u; k < state_len; ++k) {
        acc = fma(state[sb + k], conv_w[wb + k], acc);
    }
    if (p.klen > 0u) {
        acc = fma(bx, conv_w[wb + state_len], acc);
    }
    // Shift state left by 1 and append bx.
    if (state_len > 0u) {
        for (uint k = 0u; k + 1u < state_len; ++k) {
            state[sb + k] = state[sb + k + 1u];
        }
        state[sb + state_len - 1u] = bx;
    }
    out[i] = c * acc;
}

// Gated DeltaNet depthwise causal convolution + SiLU.
kernel void deltanet_conv(
    device const float* qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DeltaNetParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.conv_dim) return;
    uint state_len = p.conv_klen > 0u ? (p.conv_klen - 1u) : 0u;
    ulong sb = ulong(i) * ulong(state_len);
    ulong wb = ulong(i) * ulong(p.conv_klen);
    float acc = 0.0f;
    for (uint k = 0u; k < state_len; ++k) {
        acc = fma(conv_state[sb + k], conv_w[wb + k], acc);
    }
    float cur = qkv[i];
    if (p.conv_klen > 0u) {
        acc = fma(cur, conv_w[wb + state_len], acc);
    }
    if (state_len > 0u) {
        for (uint k = 0u; k + 1u < state_len; ++k) {
            conv_state[sb + k] = conv_state[sb + k + 1u];
        }
        conv_state[sb + state_len - 1u] = cur;
    }
    out[i] = act_silu(acc);
}

// Gated DeltaNet recurrent state update (one thread per (v_head, v_dim)).
kernel void deltanet_step(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_proj [[buffer(1)]],
    device const float* b_proj [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* rec_state [[buffer(5)]], // [num_v_heads, head_k_dim, head_v_dim]
    device float* out [[buffer(6)]],       // [num_v_heads * head_v_dim]
    constant DeltaNetParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint vd = gid.x;
    uint vh = gid.y;
    if (vd >= p.head_v_dim || vh >= p.num_v_heads) return;

    uint qk_total = p.num_k_heads * p.head_k_dim;
    uint kh = (vh * p.num_k_heads) / max(p.num_v_heads, 1u);
    device const float* q = qkv_conv + ulong(kh) * ulong(p.head_k_dim);
    device const float* k = qkv_conv + ulong(qk_total) + ulong(kh) * ulong(p.head_k_dim);
    float v = qkv_conv[2ul * ulong(qk_total) + ulong(vh) * ulong(p.head_v_dim) + ulong(vd)];

    float gate_in = a_proj[vh] + dt_bias[vh];
    float sp = log(1.0f + exp(gate_in));
    float decay = exp(-exp(a_log[vh]) * sp);
    float beta = p.is_sigmoid != 0u ? (1.0f / (1.0f + exp(-b_proj[vh]))) : b_proj[vh];

    ulong state_base = ulong(vh) * ulong(p.head_k_dim) * ulong(p.head_v_dim) + ulong(vd);
    float kv_mem = 0.0f;
    for (uint kd = 0u; kd < p.head_k_dim; ++kd) {
        ulong idx = state_base + ulong(kd) * ulong(p.head_v_dim);
        float s = rec_state[idx] * decay;
        rec_state[idx] = s;
        kv_mem = fma(s, k[kd], kv_mem);
    }
    float delta = (v - kv_mem) * beta;
    float y = 0.0f;
    for (uint kd = 0u; kd < p.head_k_dim; ++kd) {
        ulong idx = state_base + ulong(kd) * ulong(p.head_v_dim);
        float s = fma(k[kd], delta, rec_state[idx]);
        rec_state[idx] = s;
        y = fma(s, q[kd], y);
    }
    out[ulong(vh) * ulong(p.head_v_dim) + ulong(vd)] = y;
}

// Gated DeltaNet output RMSNorm + SiLU gate.
kernel void deltanet_norm(
    device const float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DeltaNetParams& p [[buffer(4)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (vh >= p.num_v_heads) return;
    ulong base = ulong(vh) * ulong(p.head_v_dim);
    float ss = 0.0f;
    for (uint i = tid; i < p.head_v_dim; i += tg_size) {
        float val = y[base + i];
        ss = fma(val, val, ss);
    }
    ss = simd_sum(ss);
    threadgroup float partials[8];
    if ((tid & 31u) == 0u) partials[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    uint nsg = (tg_size + 31u) / 32u;
    for (uint i = 0u; i < nsg; ++i) total += partials[i];
    float inv = rsqrt(total / float(p.head_v_dim) + 1e-6f);
    for (uint i = tid; i < p.head_v_dim; i += tg_size) {
        out[base + i] = y[base + i] * inv * norm_w[i] * act_silu(z[base + i]);
    }
}

// Mamba2 SSM recurrent step (one thread per (head, head_dim)).
kernel void mamba_step(
    device const float* x [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    device const float* dt [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* d_skip [[buffer(5)]],
    device float* state [[buffer(6)]], // [num_heads, head_dim, d_state]
    device float* out [[buffer(7)]],
    constant MambaParams& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint hd = gid.x;
    uint h = gid.y;
    if (hd >= p.head_dim || h >= p.num_heads) return;
    float dtv = dt[h];
    float a = -exp(a_log[h]);
    float da = exp(dtv * a);
    float xv = x[ulong(h) * ulong(p.head_dim) + ulong(hd)];
    ulong sb = (ulong(h) * ulong(p.head_dim) + ulong(hd)) * ulong(p.d_state);
    float y = d_skip[h] * xv;
    for (uint s = 0u; s < p.d_state; ++s) {
        float st = state[sb + s] * da + dtv * b[s] * xv;
        state[sb + s] = st;
        y = fma(st, c[s], y);
    }
    out[ulong(h) * ulong(p.head_dim) + ulong(hd)] = y;
}
