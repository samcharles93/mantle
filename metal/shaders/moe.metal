#include "common.h"

struct MoeRouterParams {
    uint num_experts;
    uint top_k;
    uint use_sigmoid;
    uint renormalize;
    float route_scale;
};

struct MoeCombineParams {
    uint hidden;
    uint top_k;
    uint has_shared;
    uint has_shared_gate;
};

// Computes softmax/sigmoid + optional bias and selects top-k experts (single threadgroup).
kernel void moe_router_topk(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    device float* out_weights [[buffer(3)]],
    constant MoeRouterParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    float m = -INFINITY;
    for (uint e = 0u; e < p.num_experts; ++e) {
        m = max(m, logits[e]);
    }
    float sum = 0.0f;
    for (uint e = 0u; e < p.num_experts; ++e) {
        sum += exp(logits[e] - m);
    }
    float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;

    bool chosen[256];
    for (uint e = 0u; e < p.num_experts && e < 256u; ++e) {
        chosen[e] = false;
    }

    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_e = 0u;
        float best_score = -INFINITY;
        float best_weight = 0.0f;
        for (uint e = 0u; e < p.num_experts && e < 256u; ++e) {
            if (chosen[e]) continue;
            float base = (p.use_sigmoid != 0u)
                ? (1.0f / (1.0f + exp(-logits[e])))
                : (exp(logits[e] - m) * inv_sum);
            float score = base + bias[e];
            if (score > best_score) {
                best_score = score;
                best_e = e;
                best_weight = base;
            }
        }
        chosen[best_e] = true;
        out_indices[k] = best_e;
        out_weights[k] = best_weight;
        w_sum += best_weight;
    }

    float norm = (p.renormalize != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        out_weights[k] = out_weights[k] * norm * p.route_scale;
    }
}

// Weighted sum of routed expert outputs + optional gated shared expert.
kernel void moe_combine(
    device const float* expert_outs [[buffer(0)]], // [top_k, hidden]
    device const float* weights [[buffer(1)]],     // [top_k]
    device const float* shared_out [[buffer(2)]],  // [hidden]
    device const float* shared_gate [[buffer(3)]], // [1]
    device float* dst [[buffer(4)]],               // [hidden]
    constant MoeCombineParams& p [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.hidden) return;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc = fma(expert_outs[ulong(k) * ulong(p.hidden) + ulong(i)], weights[k], acc);
    }
    if (p.has_shared != 0u) {
        float sg = p.has_shared_gate != 0u ? (1.0f / (1.0f + exp(-shared_gate[0]))) : 1.0f;
        acc = fma(shared_out[i], sg, acc);
    }
    dst[i] = acc;
}
