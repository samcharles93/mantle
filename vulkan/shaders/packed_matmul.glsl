// The format-specific decoder supplies eight consecutive weights, never
// crossing a scale boundary. Both projections use the same activation basis.
layout(std430, binding = 1) readonly buffer Inputs { float x[]; };
layout(std430, binding = 1) readonly buffer Inputs4 { vec4 x4[]; };
layout(std430, binding = 2) buffer Output { float dst[]; };

vec4 input4(uint token, uint col) {
    uint i = token * params.cols + col;
    if (col + 4u <= params.cols && (i & 3u) == 0u) return x4[i >> 2u];
    vec4 v = vec4(0.0);
    for (uint j = 0u; j < 4u && col + j < params.cols; ++j) v[j] = x[i + j];
    return v;
}

#ifndef MANTLE_GATE_UP
void store_result(uint index, float value) {
    dst[index] = params.accumulate != 0u ? dst[index] + value : value;
}
#endif

#ifdef MANTLE_TILE
// One decode per weight for a 32-token tile. Keep both operands in f32:
// rounding the RHT output or affine offsets to f16 changes the greedy path.
shared vec4 activations[32][9];
shared vec4 weights[32][9];

void main() {
    init_codebook();
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * 32u;
    uint first_token = gl_WorkGroupID.y * 32u;
    uint r = tid >> 2u;
    uint slice = (tid & 3u) * 2u;
    uint row = first_row + r;
    uint token = first_token + r;
    uint i = (tid & 15u) * 2u;
    uint j = (tid >> 4u) * 4u;
    vec4 sum0 = vec4(0.0), sum1 = vec4(0.0);
    for (uint k = 0u; k < params.cols; k += 32u) {
        uint col = k + slice * 4u;
        vec4 lo = vec4(0.0), hi = vec4(0.0);
        if (row < params.rows && col < params.cols) decode8(row, col, false, lo, hi);
        weights[r][slice] = lo;
        weights[r][slice + 1u] = hi;
        activations[r][slice] = token < params.batch ? input4(token, col) : vec4(0.0);
        activations[r][slice + 1u] = token < params.batch ? input4(token, col + 4u) : vec4(0.0);
        barrier();
        for (uint s = 0u; s < 8u; ++s) {
            vec4 w0 = weights[i][s], w1 = weights[i + 1u][s];
            for (uint t = 0u; t < 4u; ++t) {
                vec4 a = activations[j + t][s];
                sum0[t] += dot(w0, a);
                sum1[t] += dot(w1, a);
            }
        }
        barrier();
    }
    for (uint t = 0u; t < 4u && first_token + j + t < params.batch; ++t) {
        uint index = (first_token + j + t) * params.rows + first_row + i;
        if (first_row + i < params.rows) store_result(index, sum0[t]);
        if (first_row + i + 1u < params.rows) store_result(index + 1u, sum1[t]);
    }
}
#else
#ifdef MANTLE_GATE_UP
#include "gate_act.glsl"
#define Sum vec2
#elif defined(MANTLE_BATCH4)
#define Sum vec4
#else
#define Sum float
#endif
#ifndef MANTLE_SG
shared Sum partial[64];
#endif

void main() {
    init_codebook();
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
#ifdef MANTLE_SG
    uint row = wg * gl_NumSubgroups + gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint width = gl_SubgroupSize;
#else
    uint row = wg;
    uint lane = gl_LocalInvocationID.x;
    uint width = 64u;
#endif
#ifdef MANTLE_BATCH4
    uint b = gl_WorkGroupID.z * 4u;
#else
    uint b = gl_WorkGroupID.z;
#endif
    if (row >= params.rows || b >= params.batch) return;
    Sum sum = Sum(0.0);
    for (uint col = lane * 8u; col < params.cols; col += width * 8u) {
        vec4 lo, hi;
        decode8(row, col, false, lo, hi);
#ifdef MANTLE_BATCH4
        for (uint t = 0u; t < 4u && b + t < params.batch; ++t) {
            sum[t] += dot(lo, input4(b + t, col)) + dot(hi, input4(b + t, col + 4u));
        }
#else
        vec4 x0 = input4(b, col), x1 = input4(b, col + 4u);
#ifdef MANTLE_GATE_UP
        sum.x += dot(lo, x0) + dot(hi, x1);
        decode8(row, col, true, lo, hi);
        sum.y += dot(lo, x0) + dot(hi, x1);
#else
        sum += dot(lo, x0) + dot(hi, x1);
#endif
#endif
    }
#ifdef MANTLE_SG
    sum = subgroupAdd(sum);
#else
    partial[lane] = sum;
    barrier();
    for (uint s = 32u; s > 1u; s >>= 1u) {
        if (lane < s) partial[lane] += partial[lane + s];
        barrier();
    }
    if (lane == 0u) sum = partial[0] + partial[1];
#endif
    if (lane != 0u) return;
#ifdef MANTLE_GATE_UP
    dst[row] = gate_act(sum.x, sum.y, params.act_type);
#elif defined(MANTLE_BATCH4)
    for (uint t = 0u; t < 4u && b + t < params.batch; ++t)
        store_result((b + t) * params.rows + row, sum[t]);
#else
    store_result(b * params.rows + row, sum);
#endif
}
#endif
