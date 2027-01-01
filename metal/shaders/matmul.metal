#include "common.h"

struct MatvecParams {
    uint rows;
    uint cols;
    uint stride;
};

struct GemmParams {
    uint m;      // batch / token count
    uint n;      // output rows
    uint k;      // input cols
    uint act;    // activation kind for fused gate_up kernels
};

struct K4Params {
    uint rows;
    uint blocks;
    uint super_blocks;
    uint act;
};

struct Q8Params {
    uint rows;
    uint cols;
    uint blocks;
    uint act;
};

struct Nq4Params {
    uint rows;
    uint cols;
    uint blocks;
    uint act;
};

struct TcParams {
    uint rows;
    uint cols;
    uint blocks;
    uint m;
};

// -----------------------------------------------------------------------------
// F32 matvec & GEMM
// -----------------------------------------------------------------------------
kernel void f32_matvec(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float* w_row = w + ulong(row) * ulong(p.stride);
    float acc = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        acc = fma(w_row[c], x[c], acc);
    }
    acc = simd_sum(acc);
    threadgroup float partials[8];
    uint sg = tid / 32u;
    uint lane = tid % 32u;
    if (lane == 0u) partials[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum = 0.0f;
        uint nsg = (tg_size + 31u) / 32u;
        for (uint i = 0u; i < nsg; ++i) sum += partials[i];
        dst[row] = sum;
    }
}

kernel void f32_gemm(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x; // output row n
    uint row = gid.y; // token m
    if (row >= p.m || col >= p.n) return;
    device const float* w_row = w + ulong(col) * ulong(p.k);
    device const float* x_row = x + ulong(row) * ulong(p.k);
    float acc = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        acc = fma(w_row[i], x_row[i], acc);
    }
    dst[ulong(row) * ulong(p.n) + ulong(col)] = acc;
}

// -----------------------------------------------------------------------------
// F16 matvec, GEMM, fused gate_up_act
// -----------------------------------------------------------------------------
kernel void f16_matvec(
    device const ushort* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const ushort* w_row = w + ulong(row) * ulong(p.stride);
    float acc = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        acc = fma(f16_to_f32(w_row[c]), x[c], acc);
    }
    acc = simd_sum(acc);
    threadgroup float partials[8];
    uint sg = tid / 32u;
    uint lane = tid % 32u;
    if (lane == 0u) partials[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum = 0.0f;
        uint nsg = (tg_size + 31u) / 32u;
        for (uint i = 0u; i < nsg; ++i) sum += partials[i];
        dst[row] = sum;
    }
}

kernel void f16_gemm(
    device const ushort* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    device const ushort* w_row = w + ulong(col) * ulong(p.k);
    device const float* x_row = x + ulong(row) * ulong(p.k);
    float acc = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        acc = fma(f16_to_f32(w_row[i]), x_row[i], acc);
    }
    dst[ulong(row) * ulong(p.n) + ulong(col)] = acc;
}

kernel void f16_gate_up_act(
    device const ushort* w_gate [[buffer(0)]],
    device const ushort* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    device const ushort* g_row = w_gate + ulong(col) * ulong(p.k);
    device const ushort* u_row = w_up + ulong(col) * ulong(p.k);
    device const float* x_row = x + ulong(row) * ulong(p.k);
    float ga = 0.0f;
    float ua = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        float xv = x_row[i];
        ga = fma(f16_to_f32(g_row[i]), xv, ga);
        ua = fma(f16_to_f32(u_row[i]), xv, ua);
    }
    dst[ulong(row) * ulong(p.n) + ulong(col)] = apply_gate_act(ga, ua, p.act);
}

// -----------------------------------------------------------------------------
// BF16 matvec, GEMM, fused gate_up_act
// -----------------------------------------------------------------------------
kernel void bf16_matvec(
    device const ushort* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const ushort* w_row = w + ulong(row) * ulong(p.stride);
    float acc = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        acc = fma(bf16_to_f32(w_row[c]), x[c], acc);
    }
    acc = simd_sum(acc);
    threadgroup float partials[8];
    uint sg = tid / 32u;
    uint lane = tid % 32u;
    if (lane == 0u) partials[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum = 0.0f;
        uint nsg = (tg_size + 31u) / 32u;
        for (uint i = 0u; i < nsg; ++i) sum += partials[i];
        dst[row] = sum;
    }
}

kernel void bf16_gemm(
    device const ushort* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    device const ushort* w_row = w + ulong(col) * ulong(p.k);
    device const float* x_row = x + ulong(row) * ulong(p.k);
    float acc = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        acc = fma(bf16_to_f32(w_row[i]), x_row[i], acc);
    }
    dst[ulong(row) * ulong(p.n) + ulong(col)] = acc;
}

kernel void bf16_gate_up_act(
    device const ushort* w_gate [[buffer(0)]],
    device const ushort* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    device const ushort* g_row = w_gate + ulong(col) * ulong(p.k);
    device const ushort* u_row = w_up + ulong(col) * ulong(p.k);
    device const float* x_row = x + ulong(row) * ulong(p.k);
    float ga = 0.0f;
    float ua = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        float xv = x_row[i];
        ga = fma(bf16_to_f32(g_row[i]), xv, ga);
        ua = fma(bf16_to_f32(u_row[i]), xv, ua);
    }
    dst[ulong(row) * ulong(p.n) + ulong(col)] = apply_gate_act(ga, ua, p.act);
}

// -----------------------------------------------------------------------------
// K4 block-major matvec, GEMM, fused gate_up_act
// Bit-exact accumulation order matching `mantle-vulkan`'s `k4_reference`.
// -----------------------------------------------------------------------------
kernel void k4_matvec(
    device const uchar* w_data [[buffer(0)]],
    device const float* w_subs [[buffer(1)]],
    device const float* w_supers [[buffer(2)]],
    device const char* x_q [[buffer(3)]],
    device const float* x_scales [[buffer(4)]],
    device float* dst [[buffer(5)]],
    constant K4Params& p [[buffer(6)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    float acc = 0.0f;
    for (uint sb = 0u; sb < p.super_blocks; ++sb) {
        uint b0 = sb * 8u;
        uint b_end = min(b0 + 8u, p.blocks);
        float s = 0.0f;
        for (uint b = b0; b < b_end; ++b) {
            ulong base = (ulong(b) * ulong(p.rows) + ulong(row)) * 16ul;
            device const char* even = x_q + ulong(b) * 32ul;
            device const char* odd = even + 16;
            int dot = 0;
            for (uint i = 0u; i < 16u; ++i) {
                uchar byte = w_data[base + i];
                dot += s4_lo(byte) * int(even[i]) + s4_hi(byte) * int(odd[i]);
            }
            float u = w_subs[ulong(b) * ulong(p.rows) + ulong(row)];
            s = fma(float(dot) * u, x_scales[b], s);
        }
        acc = fma(s, w_supers[ulong(sb) * ulong(p.rows) + ulong(row)], acc);
    }
    dst[row] = acc;
}

kernel void k4_gemm(
    device const uchar* w_data [[buffer(0)]],
    device const float* w_subs [[buffer(1)]],
    device const float* w_supers [[buffer(2)]],
    device const char* x_q [[buffer(3)]],
    device const float* x_scales [[buffer(4)]],
    device float* dst [[buffer(5)]],
    constant K4Params& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.x; // output row
    uint m = gid.y;   // token index
    if (row >= p.rows) return;
    device const char* xm = x_q + ulong(m) * ulong(p.blocks) * 32ul;
    device const float* xsm = x_scales + ulong(m) * ulong(p.blocks);
    float acc = 0.0f;
    for (uint sb = 0u; sb < p.super_blocks; ++sb) {
        uint b0 = sb * 8u;
        uint b_end = min(b0 + 8u, p.blocks);
        float s = 0.0f;
        for (uint b = b0; b < b_end; ++b) {
            ulong base = (ulong(b) * ulong(p.rows) + ulong(row)) * 16ul;
            device const char* even = xm + ulong(b) * 32ul;
            device const char* odd = even + 16;
            int dot = 0;
            for (uint i = 0u; i < 16u; ++i) {
                uchar byte = w_data[base + i];
                dot += s4_lo(byte) * int(even[i]) + s4_hi(byte) * int(odd[i]);
            }
            float u = w_subs[ulong(b) * ulong(p.rows) + ulong(row)];
            s = fma(float(dot) * u, xsm[b], s);
        }
        acc = fma(s, w_supers[ulong(sb) * ulong(p.rows) + ulong(row)], acc);
    }
    dst[ulong(m) * ulong(p.rows) + ulong(row)] = acc;
}

kernel void k4_gate_up_act(
    device const uchar* g_data [[buffer(0)]],
    device const float* g_subs [[buffer(1)]],
    device const float* g_supers [[buffer(2)]],
    device const uchar* u_data [[buffer(3)]],
    device const float* u_subs [[buffer(4)]],
    device const float* u_supers [[buffer(5)]],
    device const char* x_q [[buffer(6)]],
    device const float* x_scales [[buffer(7)]],
    device float* dst [[buffer(8)]],
    constant K4Params& p [[buffer(9)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    float ga = 0.0f;
    float ua = 0.0f;
    for (uint sb = 0u; sb < p.super_blocks; ++sb) {
        uint b0 = sb * 8u;
        uint b_end = min(b0 + 8u, p.blocks);
        float gs = 0.0f;
        float us = 0.0f;
        for (uint b = b0; b < b_end; ++b) {
            ulong base = (ulong(b) * ulong(p.rows) + ulong(row)) * 16ul;
            device const char* even = x_q + ulong(b) * 32ul;
            device const char* odd = even + 16;
            int gdot = 0;
            int udot = 0;
            for (uint i = 0u; i < 16u; ++i) {
                uchar gb = g_data[base + i];
                uchar ub = u_data[base + i];
                int ev = int(even[i]);
                int od = int(odd[i]);
                gdot += s4_lo(gb) * ev + s4_hi(gb) * od;
                udot += s4_lo(ub) * ev + s4_hi(ub) * od;
            }
            float xs = x_scales[b];
            gs = fma(float(gdot) * g_subs[ulong(b) * ulong(p.rows) + ulong(row)], xs, gs);
            us = fma(float(udot) * u_subs[ulong(b) * ulong(p.rows) + ulong(row)], xs, us);
        }
        ulong si = ulong(sb) * ulong(p.rows) + ulong(row);
        ga = fma(gs, g_supers[si], ga);
        ua = fma(us, u_supers[si], ua);
    }
    dst[row] = apply_gate_act(ga, ua, p.act);
}

// -----------------------------------------------------------------------------
// Q8 block-32 matvec, GEMM, fused gate_up_act
// -----------------------------------------------------------------------------
kernel void q8_matvec(
    device const char* w_data [[buffer(0)]],
    device const ushort* w_scales [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_scales [[buffer(3)]],
    device float* dst [[buffer(4)]],
    constant Q8Params& p [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    float acc = 0.0f;
    for (uint b = 0u; b < p.blocks; ++b) {
        ulong w_off = (ulong(row) * ulong(p.blocks) + ulong(b)) * 32ul;
        ulong x_off = ulong(b) * 32ul;
        int dot = 0;
        for (uint i = 0u; i < 32u; ++i) {
            dot += int(w_data[w_off + i]) * int(x_q[x_off + i]);
        }
        float ws = f16_to_f32(w_scales[ulong(row) * ulong(p.blocks) + ulong(b)]);
        acc = fma(float(dot) * ws, x_scales[b], acc);
    }
    dst[row] = acc;
}

kernel void q8_gemm(
    device const char* w_data [[buffer(0)]],
    device const ushort* w_scales [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_scales [[buffer(3)]],
    device float* dst [[buffer(4)]],
    constant Q8Params& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.x;
    uint m = gid.y;
    if (row >= p.rows) return;
    device const char* xm = x_q + ulong(m) * ulong(p.blocks) * 32ul;
    device const float* xsm = x_scales + ulong(m) * ulong(p.blocks);
    float acc = 0.0f;
    for (uint b = 0u; b < p.blocks; ++b) {
        ulong w_off = (ulong(row) * ulong(p.blocks) + ulong(b)) * 32ul;
        ulong x_off = ulong(b) * 32ul;
        int dot = 0;
        for (uint i = 0u; i < 32u; ++i) {
            dot += int(w_data[w_off + i]) * int(xm[x_off + i]);
        }
        float ws = f16_to_f32(w_scales[ulong(row) * ulong(p.blocks) + ulong(b)]);
        acc = fma(float(dot) * ws, xsm[b], acc);
    }
    dst[ulong(m) * ulong(p.rows) + ulong(row)] = acc;
}

kernel void q8_gate_up_act(
    device const char* g_data [[buffer(0)]],
    device const ushort* g_scales [[buffer(1)]],
    device const char* u_data [[buffer(2)]],
    device const ushort* u_scales [[buffer(3)]],
    device const char* x_q [[buffer(4)]],
    device const float* x_scales [[buffer(5)]],
    device float* dst [[buffer(6)]],
    constant Q8Params& p [[buffer(7)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    float ga = 0.0f;
    float ua = 0.0f;
    for (uint b = 0u; b < p.blocks; ++b) {
        ulong off = (ulong(row) * ulong(p.blocks) + ulong(b)) * 32ul;
        ulong x_off = ulong(b) * 32ul;
        int gdot = 0;
        int udot = 0;
        for (uint i = 0u; i < 32u; ++i) {
            int xv = int(x_q[x_off + i]);
            gdot += int(g_data[off + i]) * xv;
            udot += int(u_data[off + i]) * xv;
        }
        ulong si = ulong(row) * ulong(p.blocks) + ulong(b);
        float xs = x_scales[b];
        ga = fma(float(gdot) * f16_to_f32(g_scales[si]), xs, ga);
        ua = fma(float(udot) * f16_to_f32(u_scales[si]), xs, ua);
    }
    dst[row] = apply_gate_act(ga, ua, p.act);
}

// -----------------------------------------------------------------------------
// Q4 / NQ4 / K6 quantized matvec & GEMM
// -----------------------------------------------------------------------------
kernel void q4_matvec(
    device const uchar* w_data [[buffer(0)]],
    device const ushort* w_scales [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_scales [[buffer(3)]],
    device float* dst [[buffer(4)]],
    constant Q8Params& p [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    float acc = 0.0f;
    for (uint b = 0u; b < p.blocks; ++b) {
        ulong base = (ulong(row) * ulong(p.blocks) + ulong(b)) * 16ul;
        device const char* even = x_q + ulong(b) * 32ul;
        device const char* odd = even + 16;
        int dot = 0;
        for (uint i = 0u; i < 16u; ++i) {
            uchar byte = w_data[base + i];
            dot += s4_lo(byte) * int(even[i]) + s4_hi(byte) * int(odd[i]);
        }
        float ws = f16_to_f32(w_scales[ulong(row) * ulong(p.blocks) + ulong(b)]);
        acc = fma(float(dot) * ws, x_scales[b], acc);
    }
    dst[row] = acc;
}

kernel void nq4_matvec(
    device const uchar* w_data [[buffer(0)]],
    device const float* w_scales [[buffer(1)]],
    device const float* w_mins [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* dst [[buffer(4)]],
    constant Nq4Params& p [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    float acc = 0.0f;
    for (uint b = 0u; b < p.blocks; ++b) {
        ulong bi = ulong(row) * ulong(p.blocks) + ulong(b);
        ulong base = bi * 16ul;
        float sc = w_scales[bi];
        float mn = w_mins[bi];
        device const float* xb = x + ulong(b) * 32ul;
        float sum = 0.0f;
        for (uint i = 0u; i < 16u; ++i) {
            uchar byte = w_data[base + i];
            float q0 = float(byte & 0x0Fu);
            float q1 = float(byte >> 4);
            sum = fma(fma(q0, sc, mn), xb[i], sum);
            sum = fma(fma(q1, sc, mn), xb[i + 16u], sum);
        }
        acc += sum;
    }
    dst[row] = acc;
}

kernel void k6_matvec(
    device const uchar* w_data [[buffer(0)]],
    device const float* w_scales [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_scales [[buffer(3)]],
    device float* dst [[buffer(4)]],
    constant Q8Params& p [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    float acc = 0.0f;
    for (uint b = 0u; b < p.blocks; ++b) {
        ulong bi = ulong(row) * ulong(p.blocks) + ulong(b);
        // 32 6-bit values packed in 24 bytes per block.
        ulong base = bi * 24ul;
        device const char* xb = x_q + ulong(b) * 32ul;
        int dot = 0;
        for (uint g = 0u; g < 8u; ++g) {
            uint b0 = w_data[base + g * 3u + 0u];
            uint b1 = w_data[base + g * 3u + 1u];
            uint b2 = w_data[base + g * 3u + 2u];
            int v0 = int(b0 & 0x3Fu) - 32;
            int v1 = int(((b0 >> 6) | (b1 << 2)) & 0x3Fu) - 32;
            int v2 = int(((b1 >> 4) | (b2 << 4)) & 0x3Fu) - 32;
            int v3 = int((b2 >> 2) & 0x3Fu) - 32;
            dot += v0 * int(xb[g * 4u + 0u]);
            dot += v1 * int(xb[g * 4u + 1u]);
            dot += v2 * int(xb[g * 4u + 2u]);
            dot += v3 * int(xb[g * 4u + 3u]);
        }
        acc = fma(float(dot) * w_scales[bi], x_scales[b], acc);
    }
    dst[row] = acc;
}

// -----------------------------------------------------------------------------
// TC (Transform-Coded) / AQ / TQ matmul helpers
// -----------------------------------------------------------------------------
kernel void tc_rht(
    device const float* src [[buffer(0)]],
    device const uint* signs [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant TcParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint blk = gid.x;
    uint row = gid.y;
    if (blk >= p.blocks || row >= p.m) return;
    uint base = (row * p.blocks + blk) * 64u;
    float v[64];
    for (uint i = 0u; i < 64u; ++i) {
        uint word = signs[(blk * 64u + i) >> 5];
        float s = ((word >> (i & 31u)) & 1u) ? -1.0f : 1.0f;
        v[i] = src[base + i] * s;
    }
    fwht64_thread(v);
    for (uint i = 0u; i < 64u; ++i) {
        dst[base + i] = v[i];
    }
}

kernel void tc_matmul(
    device const char* w_codes [[buffer(0)]],
    device const float* w_scales [[buffer(1)]],
    device const float* x_rht [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant TcParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint r = gid.x;
    uint m = gid.y;
    if (r >= p.rows || m >= p.m) return;
    float acc = 0.0f;
    for (uint i = 0u; i < p.cols; ++i) {
        float wv = float(w_codes[ulong(r) * ulong(p.cols) + ulong(i)]);
        acc = fma(wv, x_rht[ulong(m) * ulong(p.cols) + ulong(i)], acc);
    }
    dst[ulong(m) * ulong(p.rows) + ulong(r)] = acc * w_scales[r];
}
