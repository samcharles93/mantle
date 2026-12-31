// Vectorized 128-bit BF16/F16 GEMV: one row per subgroup, 128 threads per workgroup.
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

#include "half_matvec_dot.glsl"

void main() {
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint row = wg * gl_NumSubgroups + sg;
    if (row >= params.rows) {
        return;
    }

    uint stride_u4 = params.stride_u32 >> 2u;
    uint n_u4 = params.cols >> 3u;
    uint base = row * stride_u4;
    float sum = 0.0;

    uint step = gl_SubgroupSize;
    uint k = lane;
    for (; k + step < n_u4; k += 2u * step) {
        uint k1 = k + step;
        uvec4 wa = w4[base + k];
        uvec4 wb = w4[base + k1];
        vec4 xa0 = x4[k * 2u];
        vec4 xa1 = x4[k * 2u + 1u];
        vec4 xb0 = x4[k1 * 2u];
        vec4 xb1 = x4[k1 * 2u + 1u];
        sum += dot_half_uvec4(wa, xa0, xa1) + dot_half_uvec4(wb, xb0, xb1);
    }
    for (; k < n_u4; k += step) {
        uvec4 wa = w4[base + k];
        vec4 xa0 = x4[k * 2u];
        vec4 xa1 = x4[k * 2u + 1u];
        sum += dot_half_uvec4(wa, xa0, xa1);
    }

    float total = subgroupAdd(sum);
    if (lane == 0u) {
        if (params.accumulate != 0u) {
            dst[row] += total;
        } else {
            dst[row] = total;
        }
    }
}
