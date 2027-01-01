#include "common.h"

struct StreamMixParams {
    uint hidden;
    uint streams;
};

struct QsaParams {
    uint seq_len;
    uint head_dim;
    uint top_k;
};

struct NgramParams {
    uint hidden;
    uint klen;
};

struct MediaParams {
    uint hidden;
    uint count;
};

// Parallel residual stream mixing (Qwen4 / mHC-style).
kernel void stream_mix(
    device const float* streams_in [[buffer(0)]], // [streams, hidden]
    device const float* mix_weights [[buffer(1)]], // [streams, streams]
    device float* streams_out [[buffer(2)]],       // [streams, hidden]
    constant StreamMixParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint s_out = gid.y;
    if (i >= p.hidden || s_out >= p.streams) return;
    float acc = 0.0f;
    for (uint s_in = 0u; s_in < p.streams; ++s_in) {
        float w = mix_weights[ulong(s_out) * ulong(p.streams) + ulong(s_in)];
        acc = fma(streams_in[ulong(s_in) * ulong(p.hidden) + ulong(i)], w, acc);
    }
    streams_out[ulong(s_out) * ulong(p.hidden) + ulong(i)] = acc;
}

// Sparse QSA scoring against compressed key summary buffer.
kernel void qsa_score(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant QsaParams& p [[buffer(3)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= p.seq_len) return;
    ulong base = ulong(t) * ulong(p.head_dim);
    float acc = 0.0f;
    for (uint d = 0u; d < p.head_dim; ++d) {
        acc = fma(q[d], keys[base + d], acc);
    }
    scores[t] = acc;
}

// Sparse QSA top-k index selection.
kernel void qsa_select(
    device const float* scores [[buffer(0)]],
    device uint* selected [[buffer(1)]],
    constant QsaParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint take = min(p.top_k, p.seq_len);
    for (uint k = 0u; k < take; ++k) {
        float best = -INFINITY;
        uint best_idx = 0u;
        for (uint t = 0u; t < p.seq_len; ++t) {
            bool used = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (selected[prev] == t) {
                    used = true;
                    break;
                }
            }
            if (!used && scores[t] > best) {
                best = scores[t];
                best_idx = t;
            }
        }
        selected[k] = best_idx;
    }
}

// Engram n-gram gated residual injection.
kernel void ngram_gate(
    device float* hidden [[buffer(0)]],
    device const float* ngram_val [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    constant NgramParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.hidden) return;
    float g = 1.0f / (1.0f + exp(-gate[i]));
    hidden[i] = fma(ngram_val[i], g, hidden[i]);
}

// Splice pre-encoded vision/audio embeddings into the token hidden buffer.
kernel void media_splice(
    device float* hidden [[buffer(0)]],
    device const float* media_embeds [[buffer(1)]],
    device const int* dst_slots [[buffer(2)]],
    constant MediaParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint t = gid.y;
    if (i >= p.hidden || t >= p.count) return;
    int slot = dst_slots[t];
    if (slot < 0) return;
    hidden[ulong(slot) * ulong(p.hidden) + ulong(i)] =
        media_embeds[ulong(t) * ulong(p.hidden) + ulong(i)];
}
