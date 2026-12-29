#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

namespace {

constexpr int DS_GDN_HEAD_DIM = 128;
constexpr int DS_MAX_WY_ROWS = 16;
constexpr int DS_MAX_ALIBI_HD = 128;
constexpr int DS_MAX_TOPM = 32;
constexpr float DS_L2_EPS = 1e-6f;

__device__ __forceinline__ float ds_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ float ds_load_weight(const void* w, size_t idx, int is_bf16) {
    return is_bf16
        ? ds_bf16_to_f32(static_cast<const uint16_t*>(w)[idx])
        : static_cast<const float*>(w)[idx];
}

__device__ __forceinline__ float ds_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ds_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float ds_softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return expf(x);
    }
    return log1pf(expf(x));
}

__device__ __forceinline__ float ds_block_sum_bcast(float val, float* warp_smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = (static_cast<int>(blockDim.x) + 31) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) {
        warp_smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < warps) ? warp_smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0xffffffffu, wv, off);
        }
        if (lane == 0) {
            warp_smem[0] = wv;
        }
    }
    __syncthreads();
    return warp_smem[0];
}

__device__ __forceinline__ float ds_row_mean_sq(
    const float* __restrict__ src,
    int len,
    float* warp_smem
) {
    float sum_sq = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < len; i += static_cast<int>(blockDim.x)) {
        const float v = src[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    return ds_block_sum_bcast(sum_sq, warp_smem) / static_cast<float>(len);
}

__device__ __forceinline__ uint64_t ds_pack_score_key(float score, int pos) {
    if (isnan(score)) {
        return static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(pos));
    }
    const float norm = (score == 0.0f) ? 0.0f : score;
    const uint32_t bits = __float_as_uint(norm);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    const uint32_t ordered = bits ^ mask;
    return (static_cast<uint64_t>(ordered) << 32)
        | static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(pos));
}

// ---------------------------------------------------------------------------
// 1. QSA 1+w RMSNorm, q_scale_1p, Q/gate split, mul_sigmoid
// ---------------------------------------------------------------------------

__global__ void dspine_rms_norm_unit_offset_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ x,
    const void* __restrict__ weight,
    float eps,
    int add_unit,
    int weight_is_bf16,
    int n_vecs,
    int hd
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= n_vecs) {
        return;
    }
    __shared__ float warp_smem[32];
    const size_t base = static_cast<size_t>(v) * static_cast<size_t>(hd);
    const float* x_v = x + base;
    float* out_v = out + base;

    const float inv_rms = rsqrtf(ds_row_mean_sq(x_v, hd, warp_smem) + eps);
    const float unit = add_unit ? 1.0f : 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < hd; i += static_cast<int>(blockDim.x)) {
        const float w = ds_load_weight(weight, static_cast<size_t>(i), weight_is_bf16) + unit;
        out_v[i] = x_v[i] * inv_rms * w;
    }
}

__global__ void dspine_q_scale_unit_offset_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const void* __restrict__ q_scale,
    size_t total,
    int head_stride,
    int scale_is_bf16
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t col = idx % static_cast<size_t>(head_stride);
    const float s = 1.0f + ds_load_weight(q_scale, col, scale_is_bf16);
    out[idx] = q[idx] * s;
}

__global__ void dspine_split_q_gate_f32_kernel(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const float* __restrict__ qg,
    int rows,
    int num_heads,
    int hd,
    int per_head_interleaved
) {
    const size_t head_total = static_cast<size_t>(num_heads) * static_cast<size_t>(hd);
    const size_t total = static_cast<size_t>(rows) * head_total;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t r = idx / head_total;
    const size_t rem = idx - r * head_total;
    if (per_head_interleaved) {
        const size_t h = rem / static_cast<size_t>(hd);
        const size_t d = rem - h * static_cast<size_t>(hd);
        const size_t src = (r * static_cast<size_t>(num_heads) + h) * (2 * static_cast<size_t>(hd)) + d;
        q_out[idx] = qg[src];
        gate_out[idx] = qg[src + static_cast<size_t>(hd)];
    } else {
        const size_t src = r * (2 * head_total) + rem;
        q_out[idx] = qg[src];
        gate_out[idx] = qg[src + head_total];
    }
}

__global__ void dspine_mul_sigmoid_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ gate,
    size_t total
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] *= ds_sigmoid(gate[idx]);
    }
}

// ---------------------------------------------------------------------------
// 2. GDN Boundary Conv4 + SiLU + L2 norm, non-mutating readonly, inblock_wy,
//    and configurable gated Group RMSNorm
// ---------------------------------------------------------------------------

__global__ void dspine_gdn_boundary_conv4_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ bnd_x,
    const float* __restrict__ blk_x,
    const void* __restrict__ conv_w,
    int bnd_valid_mask,
    int rows,
    int conv_dim,
    int l2_norm_heads,
    int weight_is_bf16
) {
    const int slice = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane_in_slice = static_cast<int>(threadIdx.x);
    const int c = slice * DS_GDN_HEAD_DIM + lane_in_slice;
    if (t >= rows) {
        return;
    }

    const bool active = c < conv_dim;
    float val = 0.0f;
    if (active) {
        const size_t ch = static_cast<size_t>(conv_dim);
        auto sample_at = [&](int s) -> float {
            if (s < 0) {
                const int slot = 3 + s;
                if (((bnd_valid_mask >> slot) & 1) == 0) {
                    return 0.0f;
                }
                return bnd_x[static_cast<size_t>(slot) * ch + static_cast<size_t>(c)];
            }
            return blk_x[static_cast<size_t>(s) * ch + static_cast<size_t>(c)];
        };
        const size_t w_base = static_cast<size_t>(c) * 4;
        const float w0 = ds_load_weight(conv_w, w_base + 0, weight_is_bf16);
        const float w1 = ds_load_weight(conv_w, w_base + 1, weight_is_bf16);
        const float w2 = ds_load_weight(conv_w, w_base + 2, weight_is_bf16);
        const float w3 = ds_load_weight(conv_w, w_base + 3, weight_is_bf16);
        float conv = w0 * sample_at(t - 3);
        conv = fmaf(w1, sample_at(t - 2), conv);
        conv = fmaf(w2, sample_at(t - 1), conv);
        conv = fmaf(w3, sample_at(t), conv);
        val = ds_silu(conv);
    }

    if (slice < l2_norm_heads) {
        __shared__ float warp_smem[4];
        const float sq = val * val;
        const float head_sq = ds_block_sum_bcast(sq, warp_smem);
        val *= rsqrtf(head_sq + DS_L2_EPS);
    }

    if (active) {
        out[static_cast<size_t>(t) * static_cast<size_t>(conv_dim) + static_cast<size_t>(c)] = val;
    }
}

__global__ void dspine_gdn_readonly_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ state,
    float scale,
    int rows,
    int q_row_stride,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads
) {
    const int hv = static_cast<int>(blockIdx.x);
    if (hv >= n_value_heads) {
        return;
    }
    const int group_size = n_value_heads / n_key_heads;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;
    const int tid = static_cast<int>(threadIdx.x);

    const float* state_h =
        state + static_cast<size_t>(hv) * static_cast<size_t>(head_key_dim) * head_value_dim;

    __shared__ float q_sh[DS_MAX_WY_ROWS][DS_GDN_HEAD_DIM + 1];

    for (int r0 = 0; r0 < rows; r0 += DS_MAX_WY_ROWS) {
        const int r_cnt = min(DS_MAX_WY_ROWS, rows - r0);
        for (int vd0 = 0; vd0 < head_value_dim; vd0 += DS_GDN_HEAD_DIM) {
            const int vd = vd0 + tid;
            float acc[DS_MAX_WY_ROWS];
#pragma unroll
            for (int r = 0; r < DS_MAX_WY_ROWS; ++r) {
                acc[r] = 0.0f;
            }
            for (int k0 = 0; k0 < head_key_dim; k0 += DS_GDN_HEAD_DIM) {
                const int k_cnt = min(DS_GDN_HEAD_DIM, head_key_dim - k0);
                for (int r = 0; r < r_cnt; ++r) {
                    if (tid < k_cnt) {
                        const size_t q_off = static_cast<size_t>(r0 + r) * q_row_stride
                            + static_cast<size_t>(hk) * head_key_dim + k0 + tid;
                        q_sh[r][tid] = q[q_off];
                    }
                }
                __syncthreads();
                if (vd < head_value_dim) {
                    for (int kk = 0; kk < k_cnt; ++kk) {
                        const float s_val =
                            state_h[static_cast<size_t>(k0 + kk) * head_value_dim + vd];
                        for (int r = 0; r < r_cnt; ++r) {
                            acc[r] = fmaf(s_val, q_sh[r][kk], acc[r]);
                        }
                    }
                }
                __syncthreads();
            }
            if (vd < head_value_dim) {
                for (int r = 0; r < r_cnt; ++r) {
                    const size_t o_off = (static_cast<size_t>(r0 + r) * n_value_heads + hv)
                        * head_value_dim + vd;
                    out[o_off] = acc[r] * scale;
                }
            }
        }
    }
}

__global__ void dspine_gdn_inblock_wy_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ state,
    float scale,
    int rows,
    int q_row_stride,
    int k_row_stride,
    int v_row_stride,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads
) {
    const int hv = static_cast<int>(blockIdx.x);
    if (hv >= n_value_heads) {
        return;
    }
    const int group_size = n_value_heads / n_key_heads;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;
    const int tid = static_cast<int>(threadIdx.x);

    const float* state_h =
        state + static_cast<size_t>(hv) * static_cast<size_t>(head_key_dim) * head_value_dim;

    __shared__ float q_sh[DS_MAX_WY_ROWS][DS_GDN_HEAD_DIM + 1];
    __shared__ float k_sh[DS_MAX_WY_ROWS][DS_GDN_HEAD_DIM + 1];
    __shared__ float kk_dot[DS_MAX_WY_ROWS][DS_MAX_WY_ROWS + 1];
    __shared__ float qk_dot[DS_MAX_WY_ROWS][DS_MAX_WY_ROWS + 1];
    __shared__ float T_mat[DS_MAX_WY_ROWS][DS_MAX_WY_ROWS + 1];
    __shared__ float M_mat[DS_MAX_WY_ROWS][DS_MAX_WY_ROWS + 1];
    __shared__ float P_mat[DS_MAX_WY_ROWS][DS_MAX_WY_ROWS + 1];
    __shared__ float D_qk[DS_MAX_WY_ROWS][DS_MAX_WY_ROWS + 1];
    __shared__ float s_cg[DS_MAX_WY_ROWS];
    __shared__ float s_gamma[DS_MAX_WY_ROWS];
    __shared__ float s_beta[DS_MAX_WY_ROWS];

    for (int r = 0; r < rows; ++r) {
        if (tid < head_key_dim) {
            const size_t q_off =
                static_cast<size_t>(r) * q_row_stride + static_cast<size_t>(hk) * head_key_dim + tid;
            const size_t k_off =
                static_cast<size_t>(r) * k_row_stride + static_cast<size_t>(hk) * head_key_dim + tid;
            q_sh[r][tid] = q[q_off];
            k_sh[r][tid] = k[k_off];
        }
    }
    __syncthreads();

    for (int half = 0; half < 2; ++half) {
        const int idx = tid + half * 128;
        const int i = idx >> 4;
        const int j = idx & 15;
        float kk = 0.0f;
        float qk = 0.0f;
        if (i < rows && j <= i) {
            for (int d = 0; d < head_key_dim; ++d) {
                const float kd = k_sh[j][d];
                kk = fmaf(k_sh[i][d], kd, kk);
                qk = fmaf(q_sh[i][d], kd, qk);
            }
        }
        kk_dot[i][j] = kk;
        qk_dot[i][j] = qk;
    }

    if (tid < DS_MAX_WY_ROWS) {
        const int r = tid;
        float g_val = 0.0f;
        float bet = 0.0f;
        if (r < rows) {
            const size_t r_hv = static_cast<size_t>(r) * n_value_heads + hv;
            const float sp = ds_softplus(a[r_hv] + dt_bias[hv]);
            g_val = -expf(a_log[hv]) * sp;
            bet = ds_sigmoid(b[r_hv]);
        }
#pragma unroll
        for (int off = 1; off < DS_MAX_WY_ROWS; off <<= 1) {
            const float prev = __shfl_up_sync(0x0000ffffu, g_val, off);
            if (r >= off) {
                g_val += prev;
            }
        }
        s_cg[r] = g_val;
        s_gamma[r] = (r < rows) ? expf(g_val) : 0.0f;
        s_beta[r] = bet;
    }
    __syncthreads();

    for (int half = 0; half < 2; ++half) {
        const int idx = tid + half * 128;
        const int i = idx >> 4;
        const int j = idx & 15;
        float l_val = 0.0f;
        float d_val = 0.0f;
        if (i < rows && j <= i) {
            const float dec_ij = expf(s_cg[i] - s_cg[j]);
            d_val = dec_ij * qk_dot[i][j];
            if (j < i) {
                l_val = s_beta[i] * dec_ij * kk_dot[i][j];
            }
        }
        P_mat[i][j] = l_val;
        T_mat[i][j] = (i == j) ? 1.0f : -l_val;
        D_qk[i][j] = d_val;
    }
    __syncthreads();

    // Invert (I + L) via (I - L)(I + L^2)(I + L^4)(I + L^8); L^16 == 0 for rows <= 16.
    for (int step = 0; step < 3; ++step) {
        for (int half = 0; half < 2; ++half) {
            const int idx = tid + half * 128;
            const int i = idx >> 4;
            const int j = idx & 15;
            float p2 = 0.0f;
            if (i < rows && j < i) {
                for (int m = j + 1; m < i; ++m) {
                    p2 = fmaf(P_mat[i][m], P_mat[m][j], p2);
                }
            }
            M_mat[i][j] = p2;
        }
        __syncthreads();
        for (int half = 0; half < 2; ++half) {
            const int idx = tid + half * 128;
            const int i = idx >> 4;
            const int j = idx & 15;
            P_mat[i][j] = M_mat[i][j];
        }
        __syncthreads();
        for (int half = 0; half < 2; ++half) {
            const int idx = tid + half * 128;
            const int i = idx >> 4;
            const int j = idx & 15;
            float acc = T_mat[i][j];
            if (i < rows && j < i) {
                for (int m = j + 1; m <= i; ++m) {
                    acc = fmaf(T_mat[i][m], P_mat[m][j], acc);
                }
            }
            M_mat[i][j] = acc;
        }
        __syncthreads();
        for (int half = 0; half < 2; ++half) {
            const int idx = tid + half * 128;
            const int i = idx >> 4;
            const int j = idx & 15;
            T_mat[i][j] = M_mat[i][j];
        }
        __syncthreads();
    }

    for (int vd0 = 0; vd0 < head_value_dim; vd0 += DS_GDN_HEAD_DIM) {
        const int vd = vd0 + tid;
        if (vd >= head_value_dim) {
            continue;
        }
        float ks_u[DS_MAX_WY_ROWS];
        float qs[DS_MAX_WY_ROWS];
        for (int r = 0; r < rows; ++r) {
            ks_u[r] = 0.0f;
            qs[r] = 0.0f;
        }
        for (int kk = 0; kk < head_key_dim; ++kk) {
            const float s_val = state_h[static_cast<size_t>(kk) * head_value_dim + vd];
            for (int r = 0; r < rows; ++r) {
                ks_u[r] = fmaf(s_val, k_sh[r][kk], ks_u[r]);
                qs[r] = fmaf(s_val, q_sh[r][kk], qs[r]);
            }
        }
        for (int r = 0; r < rows; ++r) {
            const float v_val = v[static_cast<size_t>(r) * v_row_stride
                + static_cast<size_t>(hv) * head_value_dim + vd];
            ks_u[r] = s_beta[r] * (v_val - s_gamma[r] * ks_u[r]);
        }
        float v_new[DS_MAX_WY_ROWS];
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (int j = 0; j <= r; ++j) {
                sum = fmaf(T_mat[r][j], ks_u[j], sum);
            }
            v_new[r] = sum;
        }
        for (int r = 0; r < rows; ++r) {
            float o_val = s_gamma[r] * qs[r];
            for (int j = 0; j <= r; ++j) {
                o_val = fmaf(D_qk[r][j], v_new[j], o_val);
            }
            out[(static_cast<size_t>(r) * n_value_heads + hv) * head_value_dim + vd] =
                o_val * scale;
        }
    }
}

__global__ void dspine_group_rmsnorm_gated_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ o,
    const float* __restrict__ z,
    const void* __restrict__ weight,
    float eps,
    int group_size,
    int n_groups,
    int use_sigmoid,
    int share_weight,
    int weight_is_bf16
) {
    const int g = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const size_t value_dim = static_cast<size_t>(n_groups) * static_cast<size_t>(group_size);
    const size_t group_off = share_weight ? 0 : static_cast<size_t>(g) * static_cast<size_t>(group_size);
    const size_t base_off = static_cast<size_t>(r) * value_dim
        + static_cast<size_t>(g) * static_cast<size_t>(group_size);

    const float* o_g = o + base_off;
    const float* z_g = z + base_off;
    float* out_g = out + base_off;

    __shared__ float warp_smem[32];
    const float inv_rms = rsqrtf(ds_row_mean_sq(o_g, group_size, warp_smem) + eps);

    for (int i = static_cast<int>(threadIdx.x); i < group_size; i += static_cast<int>(blockDim.x)) {
        const float w = ds_load_weight(weight, group_off + static_cast<size_t>(i), weight_is_bf16);
        const float gate = use_sigmoid ? ds_sigmoid(z_g[i]) : ds_silu(z_g[i]);
        out_g[i] = (o_g[i] * inv_rms * w) * gate;
    }
}

// ---------------------------------------------------------------------------
// 3. Token Spine bridge (qsp_bridge)
// ---------------------------------------------------------------------------

__global__ void dspine_bridge_topm_embed_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ logits,
    const void* __restrict__ emb_core,
    const float* __restrict__ raw_e,
    float raw_inv_temp,
    int n_logit_rows,
    int k_core,
    int hidden,
    int top_m,
    int emb_is_bf16
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (row == n_logit_rows) {
        if (raw_e != nullptr) {
            for (int c = tid; c < hidden; c += static_cast<int>(blockDim.x)) {
                out[c] = raw_e[c];
            }
        }
        return;
    }
    if (row > n_logit_rows) {
        return;
    }

    using Scan = cub::BlockScan<int, 256>;
    __shared__ Scan::TempStorage scan_temp;
    __shared__ int bins[256];
    __shared__ uint64_t s_cutoff;
    __shared__ int s_rank;
    __shared__ int s_written;
    __shared__ int s_idx[DS_MAX_TOPM];
    __shared__ float s_val[DS_MAX_TOPM];
    __shared__ float s_prob[DS_MAX_TOPM];

    const float* row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(k_core);
    const int m_eff = min(top_m, k_core);

    if (k_core <= m_eff) {
        if (tid < m_eff) {
            s_idx[tid] = tid;
            s_val[tid] = row_logits[tid];
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            s_cutoff = 0ull;
            s_rank = m_eff;
            s_written = 0;
        }
        __syncthreads();

        uint64_t mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            bins[tid] = 0;
            __syncthreads();
            const uint64_t prefix = s_cutoff;
            const int target = s_rank;
            for (int i = tid; i < k_core; i += 256) {
                const uint64_t key = ds_pack_score_key(row_logits[i], i);
                if ((key & mask) == prefix) {
                    atomicAdd(&bins[255 - static_cast<int>((key >> shift) & 255ull)], 1);
                }
            }
            __syncthreads();
            const int count = bins[tid];
            int before = 0;
            Scan(scan_temp).ExclusiveSum(count, before);
            __syncthreads();
            if (before < target && target <= before + count) {
                s_cutoff = prefix | (static_cast<uint64_t>(255 - tid) << shift);
                s_rank = target - before;
            }
            mask |= 255ull << shift;
            __syncthreads();
        }

        const uint64_t final_cutoff = s_cutoff;
        for (int base = 0; base < k_core; base += 256) {
            const int i = base + tid;
            const float v = (i < k_core) ? row_logits[i] : 0.0f;
            const int take = (i < k_core && ds_pack_score_key(v, i) >= final_cutoff) ? 1 : 0;
            int offset = 0;
            int total = 0;
            Scan(scan_temp).ExclusiveSum(take, offset, total);
            const int w_base = s_written;
            if (take && (w_base + offset) < m_eff) {
                s_idx[w_base + offset] = i;
                s_val[w_base + offset] = v;
            }
            __syncthreads();
            if (tid == 0) {
                s_written = w_base + total;
            }
            __syncthreads();
        }
    }

    if (tid < 32) {
        const float beta = 0.5f + 11.5f * ds_sigmoid(raw_inv_temp);
        const float v_s = (tid < m_eff) ? (s_val[tid] * beta) : -FLT_MAX;
        float mx = v_s;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float w = (tid < m_eff && isfinite(mx))
            ? (isfinite(v_s) ? expf(v_s - mx) : 0.0f)
            : ((tid < m_eff && v_s == mx) ? 1.0f : 0.0f);
        float sm = w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sm += __shfl_xor_sync(0xffffffffu, sm, off);
        }
        if (tid < m_eff) {
            s_prob[tid] = (sm > 0.0f) ? (w / sm) : (1.0f / static_cast<float>(m_eff));
        }
    }
    __syncthreads();

    float* row_out = out + static_cast<size_t>(row + 1) * static_cast<size_t>(hidden);
    for (int c = tid; c < hidden; c += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int m = 0; m < m_eff; ++m) {
            const size_t e_idx =
                static_cast<size_t>(s_idx[m]) * static_cast<size_t>(hidden) + static_cast<size_t>(c);
            acc = fmaf(s_prob[m], ds_load_weight(emb_core, e_idx, emb_is_bf16), acc);
        }
        row_out[c] = acc;
    }
}

__global__ void dspine_bridge_alibi_cross_attn_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ slopes,
    float scale,
    int rows,
    int num_heads,
    int hd
) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (h >= num_heads || row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_scores[DS_MAX_WY_ROWS];
    __shared__ float s_warp[2];

    const float slope = slopes[h];
    const size_t head_stride = static_cast<size_t>(num_heads) * static_cast<size_t>(hd);
    const float* q_row = q + static_cast<size_t>(row) * head_stride + static_cast<size_t>(h) * hd;

    const float q0 = (tid < hd) ? q_row[tid] : 0.0f;
    const float q1 = (tid + 64 < hd) ? q_row[tid + 64] : 0.0f;

    for (int j = 0; j <= row; ++j) {
        const float* k_j = k + static_cast<size_t>(j) * head_stride + static_cast<size_t>(h) * hd;
        float partial = 0.0f;
        if (tid < hd) {
            partial = fmaf(q0, k_j[tid], partial);
        }
        if (tid + 64 < hd) {
            partial = fmaf(q1, k_j[tid + 64], partial);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xffffffffu, partial, off);
        }
        if (lane == 0) {
            s_warp[warp] = partial;
        }
        __syncthreads();
        if (tid == 0) {
            const float dot = s_warp[0] + s_warp[1];
            s_scores[j] = fmaf(scale, dot, slope * static_cast<float>(row - j));
        }
        __syncthreads();
    }

    if (tid < 32) {
        const float sv = (tid <= row) ? s_scores[tid] : -FLT_MAX;
        float mx = sv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float ew = (tid <= row) ? expf(sv - mx) : 0.0f;
        float es = ew;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            es += __shfl_xor_sync(0xffffffffu, es, off);
        }
        if (tid <= row) {
            s_scores[tid] = ew / es;
        }
    }
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int j = 0; j <= row; ++j) {
        const float p = s_scores[j];
        const float* v_j = v + static_cast<size_t>(j) * head_stride + static_cast<size_t>(h) * hd;
        if (tid < hd) {
            acc0 = fmaf(p, v_j[tid], acc0);
        }
        if (tid + 64 < hd) {
            acc1 = fmaf(p, v_j[tid + 64], acc1);
        }
    }
    float* out_row = out + static_cast<size_t>(row) * head_stride + static_cast<size_t>(h) * hd;
    if (tid < hd) {
        out_row[tid] = acc0;
    }
    if (tid + 64 < hd) {
        out_row[tid + 64] = acc1;
    }
}

__global__ void dspine_bridge_rms_writeback_f32_kernel(
    float* __restrict__ h,
    const float* __restrict__ u,
    float write_scale,
    float rms_floor,
    int rows,
    int hidden
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) {
        return;
    }
    __shared__ float warp_smem[32];
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(hidden);
    float* h_r = h + base;
    const float* u_r = u + base;

    const float rms = fmaxf(sqrtf(ds_row_mean_sq(h_r, hidden, warp_smem)), rms_floor);
    const float sc = rms * write_scale;
    for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x)) {
        h_r[c] = fmaf(sc, u_r[c], h_r[c]);
    }
}

// ---------------------------------------------------------------------------
// 4. Entry & Slot Init helpers
// ---------------------------------------------------------------------------

__global__ void dspine_rms_concat_pair_weighted_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ left,
    const float* __restrict__ right,
    const void* __restrict__ w_left,
    const void* __restrict__ w_right,
    float eps,
    int rows,
    int hidden,
    int left_w_bf16,
    int right_w_bf16
) {
    const int r = static_cast<int>(blockIdx.x);
    const int half = static_cast<int>(blockIdx.y);
    if (r >= rows) {
        return;
    }
    __shared__ float warp_smem[32];
    const size_t in_off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
    const float* src = (half == 0) ? (left + in_off) : (right + in_off);
    const void* w = (half == 0) ? w_left : w_right;
    const int is_bf16 = (half == 0) ? left_w_bf16 : right_w_bf16;
    float* dst = out + (static_cast<size_t>(r) * 2 + static_cast<size_t>(half)) * hidden;

    const float inv_rms = rsqrtf(ds_row_mean_sq(src, hidden, warp_smem) + eps);
    for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x)) {
        dst[c] = src[c] * inv_rms * ds_load_weight(w, static_cast<size_t>(c), is_bf16);
    }
}

__global__ void dspine_weighted_sum_taps6_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ layer_fusion_weights,
    const float* __restrict__ taps6,
    int num_layers,
    int hidden,
    int accumulate
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    if (l >= num_layers) {
        return;
    }
    __shared__ float s_w[6];
    if (threadIdx.x == 0) {
        const float* lw = layer_fusion_weights + static_cast<size_t>(l) * 6;
        float mx = lw[0];
#pragma unroll
        for (int k = 1; k < 6; ++k) {
            mx = fmaxf(mx, lw[k]);
        }
        float sm = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const float ew = expf(lw[k] - mx);
            s_w[k] = ew;
            sm += ew;
        }
        const float inv_sm = 1.0f / sm;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            s_w[k] *= inv_sm;
        }
    }
    __syncthreads();

    if (c < hidden) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            acc = fmaf(s_w[k], taps6[static_cast<size_t>(k) * hidden + static_cast<size_t>(c)], acc);
        }
        const size_t dst_idx = static_cast<size_t>(l) * static_cast<size_t>(hidden) + c;
        if (accumulate) {
            out[dst_idx] += acc;
        } else {
            out[dst_idx] = acc;
        }
    }
}

__global__ void dspine_slot_init_assemble_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ raw_e,
    const void* __restrict__ slot_embed,
    const float* __restrict__ silu_up,
    float eps,
    int n_slots,
    int hidden,
    int slot_embed_is_bf16
) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= n_slots) {
        return;
    }
    __shared__ float warp_smem[32];
    const float anc_rms = sqrtf(fmaxf(ds_row_mean_sq(raw_e, hidden, warp_smem), eps));
    const size_t base = static_cast<size_t>(j) * static_cast<size_t>(hidden);
    for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x)) {
        const size_t idx = base + static_cast<size_t>(c);
        const float emb = ds_load_weight(slot_embed, idx, slot_embed_is_bf16);
        out[idx] = anc_rms * (emb + silu_up[idx]);
    }
}

} // namespace

extern "C" {

int mantleCudaDspineRmsNormUnitOffsetF32(
    float* out,
    const float* x,
    const void* weight,
    float eps,
    int add_unit,
    int weight_is_bf16,
    int n_vecs,
    int hd,
    cudaStream_t stream
) {
    if (!out || !x || !weight || n_vecs <= 0 || hd <= 0) {
        return cudaErrorInvalidValue;
    }
    dspine_rms_norm_unit_offset_f32_kernel<<<static_cast<unsigned>(n_vecs), 256, 0, stream>>>(
        out, x, weight, eps, add_unit, weight_is_bf16, n_vecs, hd);
    return cudaGetLastError();
}

int mantleCudaDspineQScaleUnitOffsetF32(
    float* out,
    const float* q,
    const void* q_scale,
    int rows,
    int head_stride,
    int scale_is_bf16,
    cudaStream_t stream
) {
    if (!out || !q || !q_scale || rows <= 0 || head_stride <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(head_stride);
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    dspine_q_scale_unit_offset_f32_kernel<<<grid, 256, 0, stream>>>(
        out, q, q_scale, total, head_stride, scale_is_bf16);
    return cudaGetLastError();
}

int mantleCudaDspineSplitQGateF32(
    float* q_out,
    float* gate_out,
    const float* qg,
    int rows,
    int num_heads,
    int hd,
    int per_head_interleaved,
    cudaStream_t stream
) {
    if (!q_out || !gate_out || !qg || rows <= 0 || num_heads <= 0 || hd <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(num_heads) * hd;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    dspine_split_q_gate_f32_kernel<<<grid, 256, 0, stream>>>(
        q_out, gate_out, qg, rows, num_heads, hd, per_head_interleaved);
    return cudaGetLastError();
}

int mantleCudaDspineMulSigmoidF32(
    float* out,
    const float* gate,
    int n,
    cudaStream_t stream
) {
    if (!out || !gate || n <= 0) {
        return cudaErrorInvalidValue;
    }
    const unsigned grid = static_cast<unsigned>((static_cast<size_t>(n) + 255) / 256);
    dspine_mul_sigmoid_f32_kernel<<<grid, 256, 0, stream>>>(out, gate, static_cast<size_t>(n));
    return cudaGetLastError();
}

int mantleCudaDspineGdnBoundaryConv4F32(
    float* out,
    const float* bnd_x,
    const float* blk_x,
    const void* conv_w,
    int bnd_valid_mask,
    int rows,
    int conv_dim,
    int l2_norm_heads,
    int weight_is_bf16,
    cudaStream_t stream
) {
    if (!out || !blk_x || !conv_w || rows <= 0 || conv_dim <= 0 || l2_norm_heads < 0
        || l2_norm_heads * DS_GDN_HEAD_DIM > conv_dim) {
        return cudaErrorInvalidValue;
    }
    if ((bnd_valid_mask & 7) != 0 && !bnd_x) {
        return cudaErrorInvalidValue;
    }
    const unsigned num_slices =
        static_cast<unsigned>((conv_dim + DS_GDN_HEAD_DIM - 1) / DS_GDN_HEAD_DIM);
    dim3 grid(num_slices, static_cast<unsigned>(rows));
    dspine_gdn_boundary_conv4_f32_kernel<<<grid, DS_GDN_HEAD_DIM, 0, stream>>>(
        out, bnd_x, blk_x, conv_w, bnd_valid_mask, rows, conv_dim, l2_norm_heads, weight_is_bf16);
    return cudaGetLastError();
}

int mantleCudaDspineGdnReadonlyF32(
    float* out,
    const float* q,
    const float* state,
    float scale,
    int rows,
    int q_row_stride,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    cudaStream_t stream
) {
    if (!out || !q || !state || rows <= 0 || head_key_dim <= 0 || head_value_dim <= 0
        || n_value_heads <= 0 || n_key_heads <= 0 || (n_value_heads % n_key_heads) != 0
        || q_row_stride < n_key_heads * head_key_dim) {
        return cudaErrorInvalidValue;
    }
    dspine_gdn_readonly_f32_kernel<<<static_cast<unsigned>(n_value_heads), DS_GDN_HEAD_DIM, 0, stream>>>(
        out, q, state, scale, rows, q_row_stride, head_key_dim, head_value_dim, n_value_heads,
        n_key_heads);
    return cudaGetLastError();
}

int mantleCudaDspineGdnInblockWyF32(
    float* out,
    const float* q,
    const float* k,
    const float* v,
    const float* a,
    const float* b,
    const float* a_log,
    const float* dt_bias,
    const float* state,
    float scale,
    int rows,
    int q_row_stride,
    int k_row_stride,
    int v_row_stride,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    cudaStream_t stream
) {
    if (!out || !q || !k || !v || !a || !b || !a_log || !dt_bias || !state || rows <= 0
        || rows > DS_MAX_WY_ROWS || head_key_dim <= 0 || head_key_dim > DS_GDN_HEAD_DIM
        || head_value_dim <= 0 || n_value_heads <= 0 || n_key_heads <= 0
        || (n_value_heads % n_key_heads) != 0
        || q_row_stride < n_key_heads * head_key_dim
        || k_row_stride < n_key_heads * head_key_dim
        || v_row_stride < n_value_heads * head_value_dim) {
        return cudaErrorInvalidValue;
    }
    dspine_gdn_inblock_wy_f32_kernel<<<static_cast<unsigned>(n_value_heads), DS_GDN_HEAD_DIM, 0, stream>>>(
        out, q, k, v, a, b, a_log, dt_bias, state, scale, rows, q_row_stride, k_row_stride,
        v_row_stride, head_key_dim, head_value_dim, n_value_heads, n_key_heads);
    return cudaGetLastError();
}

int mantleCudaDspineGroupRmsNormGatedF32(
    float* out,
    const float* o,
    const float* z,
    const void* weight,
    float eps,
    int rows,
    int group_size,
    int n_groups,
    int use_sigmoid,
    int share_weight,
    int weight_is_bf16,
    cudaStream_t stream
) {
    if (!out || !o || !z || !weight || rows <= 0 || group_size <= 0 || n_groups <= 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(static_cast<unsigned>(n_groups), static_cast<unsigned>(rows));
    dspine_group_rmsnorm_gated_f32_kernel<<<grid, 256, 0, stream>>>(
        out, o, z, weight, eps, group_size, n_groups, use_sigmoid, share_weight, weight_is_bf16);
    return cudaGetLastError();
}

int mantleCudaDspineBridgeTopMEmbedF32(
    float* out,
    const float* logits,
    const void* emb_core,
    const float* raw_e,
    float raw_inv_temp,
    int n_logit_rows,
    int k_core,
    int hidden,
    int top_m,
    int emb_is_bf16,
    cudaStream_t stream
) {
    if (!out || !logits || !emb_core || n_logit_rows <= 0 || k_core <= 0 || hidden <= 0
        || top_m <= 0 || top_m > DS_MAX_TOPM) {
        return cudaErrorInvalidValue;
    }
    const unsigned grid = static_cast<unsigned>(n_logit_rows + (raw_e != nullptr ? 1 : 0));
    dspine_bridge_topm_embed_f32_kernel<<<grid, 256, 0, stream>>>(
        out, logits, emb_core, raw_e, raw_inv_temp, n_logit_rows, k_core, hidden, top_m,
        emb_is_bf16);
    return cudaGetLastError();
}

int mantleCudaDspineBridgeAlibiCrossAttnF32(
    float* out,
    const float* q,
    const float* k,
    const float* v,
    const float* slopes,
    float scale,
    int rows,
    int num_heads,
    int hd,
    cudaStream_t stream
) {
    if (!out || !q || !k || !v || !slopes || rows <= 0 || rows > DS_MAX_WY_ROWS || num_heads <= 0
        || hd <= 0 || hd > DS_MAX_ALIBI_HD) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(static_cast<unsigned>(num_heads), static_cast<unsigned>(rows));
    dspine_bridge_alibi_cross_attn_f32_kernel<<<grid, 64, 0, stream>>>(
        out, q, k, v, slopes, scale, rows, num_heads, hd);
    return cudaGetLastError();
}

int mantleCudaDspineBridgeRmsWritebackF32(
    float* h,
    const float* u,
    float write_scale,
    float rms_floor,
    int rows,
    int hidden,
    cudaStream_t stream
) {
    if (!h || !u || rows <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    dspine_bridge_rms_writeback_f32_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        h, u, write_scale, rms_floor, rows, hidden);
    return cudaGetLastError();
}

int mantleCudaDspineRmsConcatPairWeightedF32(
    float* out,
    const float* left,
    const float* right,
    const void* w_left,
    const void* w_right,
    float eps,
    int rows,
    int hidden,
    int left_w_bf16,
    int right_w_bf16,
    cudaStream_t stream
) {
    if (!out || !left || !right || !w_left || !w_right || rows <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(static_cast<unsigned>(rows), 2);
    dspine_rms_concat_pair_weighted_f32_kernel<<<grid, 256, 0, stream>>>(
        out, left, right, w_left, w_right, eps, rows, hidden, left_w_bf16, right_w_bf16);
    return cudaGetLastError();
}

int mantleCudaDspineWeightedSumTaps6F32(
    float* out,
    const float* layer_fusion_weights,
    const float* taps6,
    int num_layers,
    int hidden,
    int accumulate,
    cudaStream_t stream
) {
    if (!out || !layer_fusion_weights || !taps6 || num_layers <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(static_cast<unsigned>((hidden + 255) / 256), static_cast<unsigned>(num_layers));
    dspine_weighted_sum_taps6_f32_kernel<<<grid, 256, 0, stream>>>(
        out, layer_fusion_weights, taps6, num_layers, hidden, accumulate);
    return cudaGetLastError();
}

int mantleCudaDspineSlotInitAssembleF32(
    float* out,
    const float* raw_e,
    const void* slot_embed,
    const float* silu_up,
    float eps,
    int n_slots,
    int hidden,
    int slot_embed_is_bf16,
    cudaStream_t stream
) {
    if (!out || !raw_e || !slot_embed || !silu_up || n_slots <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    dspine_slot_init_assemble_f32_kernel<<<static_cast<unsigned>(n_slots), 256, 0, stream>>>(
        out, raw_e, slot_embed, silu_up, eps, n_slots, hidden, slot_embed_is_bf16);
    return cudaGetLastError();
}

} // extern "C"
