// Shared tiled BF16/F16 GEMM: C[M, N] = A[M, K] * B^T[N, K] (+ optional accumulate).
// Define MANTLE_HALF_BF16 for BF16 weights; omit for F16 weights.

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(push_constant) uniform Params {
    uint m;
    uint n;
    uint k;
    uint stride_b_u16;
    uint accumulate;
} params;

layout(std430, binding = 0) readonly buffer MatB {
    uint b[];
};

layout(std430, binding = 1) readonly buffer MatA {
    float a[];
};

layout(std430, binding = 2) buffer MatC {
    float c[];
};

shared float As[64][17];
shared float Bs[64][17];

float read_half(uint idx_u16) {
    uint word = b[idx_u16 >> 1u];
    uint bits = ((idx_u16 & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
#ifdef MANTLE_HALF_BF16
    return uintBitsToFloat(bits << 16u);
#else
    return unpackHalf2x16(bits).x;
#endif
}

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 16u + tx;

    uint n0 = gl_WorkGroupID.x * 64u;
    uint m0 = gl_WorkGroupID.y * 64u;

    float acc[4][4];
    for (uint i = 0u; i < 4u; i++) {
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = 0.0;
        }
    }

    for (uint k0 = 0u; k0 < params.k; k0 += 16u) {
        for (uint e = 0u; e < 4u; e++) {
            uint idx = tid + e * 256u;
            uint r = idx >> 4u;
            uint kc = idx & 15u;
            uint gm = m0 + r;
            uint gk = k0 + kc;
            As[r][kc] = (gm < params.m && gk < params.k) ? a[gm * params.k + gk] : 0.0;

            uint gn = n0 + r;
            Bs[r][kc] = (gn < params.n && gk < params.k)
                ? read_half(gn * params.stride_b_u16 + gk)
                : 0.0;
        }
        barrier();

        for (uint kk = 0u; kk < 16u; kk++) {
            float ar[4];
            float br[4];
            for (uint i = 0u; i < 4u; i++) {
                ar[i] = As[ty * 4u + i][kk];
            }
            for (uint j = 0u; j < 4u; j++) {
                br[j] = Bs[tx * 4u + j][kk];
            }
            for (uint i = 0u; i < 4u; i++) {
                for (uint j = 0u; j < 4u; j++) {
                    acc[i][j] = fma(ar[i], br[j], acc[i][j]);
                }
            }
        }
        barrier();
    }

    for (uint i = 0u; i < 4u; i++) {
        uint gm = m0 + ty * 4u + i;
        if (gm >= params.m) continue;
        for (uint j = 0u; j < 4u; j++) {
            uint gn = n0 + tx * 4u + j;
            if (gn >= params.n) continue;
            uint out_idx = gm * params.n + gn;
            if (params.accumulate != 0u) {
                c[out_idx] += acc[i][j];
            } else {
                c[out_idx] = acc[i][j];
            }
        }
    }
}
