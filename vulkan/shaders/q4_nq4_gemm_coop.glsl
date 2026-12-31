// Shared body for cooperative-matrix Q4/NQ4 GEMM (16x16x16 FP16 tensor cores).
// Define MANTLE_COOP_NQ4 for NQ4 (grouped BF16 scales + codebook levels); omit for Q4 (F16 scales + signed nibbles).

layout(local_size_x = 4 * SG_SIZE, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Params {
    uint m;
    uint n;
    uint k;
    uint blocks_per_row;
#ifdef MANTLE_COOP_NQ4
    uint groups_per_row;
    uint group_blocks;
#endif
    uint data_off_u8;
    uint accumulate;
} params;

layout(std430, binding = 0) readonly buffer MatB { uint b[]; };
layout(std430, binding = 1) readonly buffer MatA { float a[]; };
layout(std430, binding = 2) buffer MatC { float c[]; };

shared float16_t As[64 * 40];
shared float16_t Bs[64 * 40];
shared float Cs_w[4][256];

#ifdef MANTLE_COOP_NQ4
const int NQ4_LEVELS[16] = int[16](
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
);

float read_scale(uint idx_u16) {
    uint word = b[idx_u16 >> 1u];
    uint bits = ((idx_u16 & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
    return uintBitsToFloat(bits << 16u);
}
#else
float read_scale(uint idx_u16) {
    uint word = b[idx_u16 >> 1u];
    uint bits = ((idx_u16 & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
    return unpackHalf2x16(bits).x;
}
#endif

#define STORE_COOP_TILE(ACC, CM, CN)                                                               \
    do {                                                                                           \
        coopMatStore((ACC), Cs_w[wid], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);               \
        subgroupBarrier();                                                                         \
        for (uint e = 0u; e < 256u / SG_SIZE; e++) {                                               \
            uint idx = lane + e * SG_SIZE;                                                         \
            uint gm = (CM) + (idx >> 4u);                                                          \
            uint gn = (CN) + (idx & 15u);                                                          \
            if (gm < params.m && gn < params.n) {                                                  \
                uint out_idx = gm * params.n + gn;                                                 \
                if (params.accumulate != 0u) {                                                     \
                    c[out_idx] += Cs_w[wid][idx];                                                  \
                } else {                                                                           \
                    c[out_idx] = Cs_w[wid][idx];                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        subgroupBarrier();                                                                         \
    } while (false)

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = tid / SG_SIZE;
    uint lane = tid % SG_SIZE;
    uint warp_m = wid >> 1u;
    uint warp_n = wid & 1u;

    uint n0 = gl_WorkGroupID.x * 64u;
    uint m0 = gl_WorkGroupID.y * 64u;
    uint data_off_u32 = params.data_off_u8 >> 2u;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    uint a_base0 = (warp_m * 32u) * 40u;
    uint a_base1 = (warp_m * 32u + 16u) * 40u;
    uint b_base0 = (warp_n * 32u) * 40u;
    uint b_base1 = (warp_n * 32u + 16u) * 40u;

    for (uint k0 = 0u; k0 < params.k; k0 += 32u) {
        uint blk = k0 >> 5u;
        for (uint e = 0u; e < 1024u / (4u * SG_SIZE); e++) {
            uint pid = tid + e * (4u * SG_SIZE);
            uint r = pid >> 4u;
            uint kc = (pid & 15u) * 2u;
            uint gk = k0 + kc;
            uint s_off = r * 40u + kc;
            uint gm = m0 + r;
            float a0 = (gm < params.m && gk < params.k) ? a[gm * params.k + gk] : 0.0;
            float a1 = (gm < params.m && gk + 1u < params.k) ? a[gm * params.k + gk + 1u] : 0.0;
            As[s_off] = float16_t(clamp(a0, -65504.0, 65504.0));
            As[s_off + 1u] = float16_t(clamp(a1, -65504.0, 65504.0));
        }

        for (uint e = 0u; e < 256u / (4u * SG_SIZE); e++) {
            uint pid = tid + e * (4u * SG_SIZE);
            uint r = pid >> 2u;
            uint sub = pid & 3u;
            uint kc = sub * 8u;
            uint gk = k0 + kc;
            uint s_off = r * 40u + kc;
            uint gn = n0 + r;
            if (gn < params.n && gk < params.k) {
#ifdef MANTLE_COOP_NQ4
                float ws = read_scale(gn * params.groups_per_row + (blk / params.group_blocks));
#else
                float ws = read_scale(gn * params.blocks_per_row + blk);
#endif
                uint word = b[data_off_u32 + (gn * params.blocks_per_row + blk) * 4u + sub];
                for (uint t = 0u; t < 8u; t++) {
#ifdef MANTLE_COOP_NQ4
                    uint nib = (word >> (t * 4u)) & 0xFu;
                    float bv = (gk + t < params.k) ? (float(NQ4_LEVELS[nib]) * ws) : 0.0;
#else
                    int qv = bitfieldExtract(int(word), int(t * 4u), 4);
                    float bv = (gk + t < params.k) ? (float(qv) * ws) : 0.0;
#endif
                    Bs[s_off + t] = float16_t(clamp(bv, -65504.0, 65504.0));
                }
            } else {
                for (uint t = 0u; t < 8u; t++) {
                    Bs[s_off + t] = float16_t(0.0);
                }
            }
        }
        barrier();

        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> ma0, ma1;
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> mb0, mb1;

        coopMatLoad(ma0, As, a_base0, 40u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(ma1, As, a_base1, 40u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(mb0, Bs, b_base0, 40u, gl_CooperativeMatrixLayoutColumnMajor);
        coopMatLoad(mb1, Bs, b_base1, 40u, gl_CooperativeMatrixLayoutColumnMajor);
        acc00 = coopMatMulAdd(ma0, mb0, acc00);
        acc01 = coopMatMulAdd(ma0, mb1, acc01);
        acc10 = coopMatMulAdd(ma1, mb0, acc10);
        acc11 = coopMatMulAdd(ma1, mb1, acc11);

        coopMatLoad(ma0, As, a_base0 + 16u, 40u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(ma1, As, a_base1 + 16u, 40u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(mb0, Bs, b_base0 + 16u, 40u, gl_CooperativeMatrixLayoutColumnMajor);
        coopMatLoad(mb1, Bs, b_base1 + 16u, 40u, gl_CooperativeMatrixLayoutColumnMajor);
        acc00 = coopMatMulAdd(ma0, mb0, acc00);
        acc01 = coopMatMulAdd(ma0, mb1, acc01);
        acc10 = coopMatMulAdd(ma1, mb0, acc10);
        acc11 = coopMatMulAdd(ma1, mb1, acc11);

        barrier();
    }

    uint cm0 = m0 + warp_m * 32u;
    uint cn0 = n0 + warp_n * 32u;
    STORE_COOP_TILE(acc00, cm0, cn0);
    STORE_COOP_TILE(acc01, cm0, cn0 + 16u);
    STORE_COOP_TILE(acc10, cm0 + 16u, cn0);
    STORE_COOP_TILE(acc11, cm0 + 16u, cn0 + 16u);
}
