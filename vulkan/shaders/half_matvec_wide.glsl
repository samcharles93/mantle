// Wide vectorized 128-bit BF16/F16 GEMV: 1 row per workgroup (128 threads).
// Collaboratively reduces K across 128 threads and combines subgroup partials with 1 barrier.
// Requires cols and stride_elems to be multiples of 8 (stride_u32 multiple of 4).

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Params {
    uint rows;
    uint cols;
    uint stride_u32;
    uint accumulate;
} params;

layout(std430, binding = 0) readonly buffer Weights {
    uvec4 w4[];
};

layout(std430, binding = 1) readonly buffer Input {
    vec4 x4[];
};

layout(std430, binding = 2) buffer Output {
    float dst[];
};

shared float s_sg[128];

#include "half_matvec_dot.glsl"

void main() {
    uint row = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (row >= params.rows) {
        return;
    }

    uint tid = gl_LocalInvocationID.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;

    uint stride_u4 = params.stride_u32 >> 2u;
    uint n_u4 = params.cols >> 3u;
    uint base = row * stride_u4;
    float sum = 0.0;

    uint k = tid;
    for (; k + 128u < n_u4; k += 256u) {
        uvec4 wa = w4[base + k];
        uvec4 wb = w4[base + k + 128u];
        vec4 xa0 = x4[k * 2u];
        vec4 xa1 = x4[k * 2u + 1u];
        uint k1 = k + 128u;
        vec4 xb0 = x4[k1 * 2u];
        vec4 xb1 = x4[k1 * 2u + 1u];
        sum += dot_half_uvec4(wa, xa0, xa1) + dot_half_uvec4(wb, xb0, xb1);
    }
    for (; k < n_u4; k += 128u) {
        uvec4 wa = w4[base + k];
        vec4 xa0 = x4[k * 2u];
        vec4 xa1 = x4[k * 2u + 1u];
        sum += dot_half_uvec4(wa, xa0, xa1);
    }

    float sg_sum = subgroupAdd(sum);
    if (lane == 0u) {
        s_sg[sg] = sg_sum;
    }
    barrier();

    if (tid == 0u) {
        float total = 0.0;
        for (uint i = 0u; i < gl_NumSubgroups; i++) {
            total += s_sg[i];
        }
        if (params.accumulate != 0u) {
            dst[row] += total;
        } else {
            dst[row] = total;
        }
    }
}
