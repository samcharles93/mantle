#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "pdl.h"
#include "quant_act.h"
#include "table_format.h"

__device__ __forceinline__ void deltanet_decay_beta(
    float a,
    float da_val,
    float dt_b,
    float db_val,
    float& dec,
    float& bet
) {
    float da = da_val + dt_b;
    float sp;
    if (da > 20.0f) {
        sp = da;
    } else if (da < -20.0f) {
        sp = expf(da);
    } else {
        sp = log1pf(expf(da));
    }
    dec = expf(-expf(a) * sp);
    bet = 1.0f / (1.0f + expf(-db_val));
}

__device__ __forceinline__ void deltanet_step_device(
    float* __restrict__ state_h,
    const float* __restrict__ q_h,
    const float* __restrict__ k_h,
    const float* __restrict__ v_h,
    float a,
    float da_val,
    float db_val,
    float dt_b,
    float* __restrict__ out_h,
    float scale,
    float* delta,
    float* s_scalars,
    int head_key_dim,
    int head_value_dim
) {
    size_t kvSize = (size_t)head_key_dim * head_value_dim;
    int tid = threadIdx.x;

    // Phase 0: thread 0 fuses decay/beta from raw weights.
    // decay = exp(-exp(a_log) * softplus(delta_a + dt_bias))
    // beta  = sigmoid(delta_b)
    if (tid == 0) {
        float dec_val, bet_val;
        deltanet_decay_beta(a, da_val, dt_b, db_val, dec_val, bet_val);
        s_scalars[0] = dec_val;
        s_scalars[1] = bet_val;
    }
    __syncthreads();

    float dec = s_scalars[0];
    float bet = s_scalars[1];

    for (size_t idx = tid; idx < kvSize; idx += blockDim.x) {
        state_h[idx] *= dec;
    }
    __syncthreads();

    for (int v_idx = tid; v_idx < head_value_dim; v_idx += blockDim.x) {
        float kvMem = 0.0f;
        for (int kk = 0; kk < head_key_dim; kk++) {
            kvMem += state_h[(size_t)kk * head_value_dim + v_idx] * k_h[kk];
        }
        delta[v_idx] = (v_h[v_idx] - kvMem) * bet;
    }
    __syncthreads();

    for (size_t idx = tid; idx < kvSize; idx += blockDim.x) {
        size_t kk = idx / head_value_dim;
        size_t v_idx = idx - kk * head_value_dim;
        state_h[idx] += k_h[kk] * delta[v_idx];
    }
    __syncthreads();

    for (int v_idx = tid; v_idx < head_value_dim; v_idx += blockDim.x) {
        float sum = 0.0f;
        for (int kk = 0; kk < head_key_dim; kk++) {
            sum += state_h[(size_t)kk * head_value_dim + v_idx] * q_h[kk];
        }
        out_h[v_idx] = sum * scale;
    }
}

__global__ void deltanet_recurrent_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k_buf,
    const float* __restrict__ v,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float scale,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size
) {
    int hv = blockIdx.x;
    if (hv >= n_value_heads) return;
    int hk = (group_size > 1) ? (hv / group_size) : hv;

    size_t kvSize = (size_t)head_key_dim * head_value_dim;
    float* state_h = state + (size_t)hv * kvSize;
    const float* q_h = q + (size_t)hk * head_key_dim;
    const float* k_h = k_buf + (size_t)hk * head_key_dim;
    const float* v_h = v + (size_t)hv * head_value_dim;
    float* out_h = out + (size_t)hv * head_value_dim;

    extern __shared__ float shmem[];
    float* delta = shmem;
    float* s_scalars = shmem + head_value_dim; // [0]=decay, [1]=beta

    deltanet_step_device(
        state_h,
        q_h,
        k_h,
        v_h,
        a_log[hv],
        delta_a[hv],
        delta_b[hv],
        dt_bias[hv],
        out_h,
        scale,
        delta,
        s_scalars,
        head_key_dim,
        head_value_dim);
}

__device__ __forceinline__ float deltanet_conv_silu_step_1_channel(
    float xt,
    const float* __restrict__ conv_w,
    float* __restrict__ state,
    size_t c,
    size_t ch,
    int klen
) {
    const float* kw = conv_w + c * (size_t)klen;
    float sum;
    if (klen == 4) {
        const float h0 = state[c];
        const float h1 = state[ch + c];
        const float h2 = state[2 * ch + c];
        if (((uintptr_t)conv_w & 15) == 0) {
            const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
            sum = w4.w * xt + w4.x * h0 + w4.y * h1 + w4.z * h2;
        } else {
            sum = kw[3] * xt + kw[0] * h0 + kw[1] * h1 + kw[2] * h2;
        }
        state[c] = h1;
        state[ch + c] = h2;
        state[2 * ch + c] = xt;
    } else {
        sum = kw[klen - 1] * xt;
        for (int k = 0; k < klen - 1; ++k) {
            sum += kw[k] * state[(size_t)k * ch + c];
        }
        for (int k = 0; k < klen - 2; ++k) {
            state[(size_t)k * ch + c] = state[(size_t)(k + 1) * ch + c];
        }
        if (klen > 1) {
            state[(size_t)(klen - 2) * ch + c] = xt;
        }
    }
    return sum / (1.0f + __expf(-sum));
}

__global__ void deltanet_conv_silu_step1_kernel(
    const float* __restrict__ in,
    const float* __restrict__ conv_w,
    float* __restrict__ state,
    float* __restrict__ out,
    int channels,
    int klen
) {
    MANTLE_PDL_WAIT();
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < (size_t)channels) {
        out[c] = deltanet_conv_silu_step_1_channel(in[c], conv_w, state, c, (size_t)channels, klen);
    }
    MANTLE_PDL_TRIGGER();
}

template <bool WRITE_SNAPS = false>
__global__ void deltanet_conv_silu_small_k4_kernel(
    const float* __restrict__ in,
    const float* __restrict__ conv_w,
    float* __restrict__ state,
    float* __restrict__ out,
    float* __restrict__ state_snaps,
    int n,
    int channels
) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t)channels) return;
    const size_t ch = (size_t)channels;

    float w0, w1, w2, w3;
    if (((uintptr_t)conv_w & 15) == 0) {
        const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
        w0 = w4.x; w1 = w4.y; w2 = w4.z; w3 = w4.w;
    } else {
        const float* kw = conv_w + c * 4;
        w0 = kw[0]; w1 = kw[1]; w2 = kw[2]; w3 = kw[3];
    }
    float h0 = state[c];
    float h1 = state[ch + c];
    float h2 = state[2 * ch + c];

    for (int t = 0; t < n; ++t) {
        const float xt = in[(size_t)t * ch + c];
        const float sum = w3 * xt + w0 * h0 + w1 * h1 + w2 * h2;
        h0 = h1;
        h1 = h2;
        h2 = xt;
        out[(size_t)t * ch + c] = sum / (1.0f + __expf(-sum));
        if constexpr (WRITE_SNAPS) {
            float* snap_t = state_snaps + (size_t)t * (3 * ch);
            snap_t[c] = h0;
            snap_t[ch + c] = h1;
            snap_t[2 * ch + c] = h2;
        }
    }
    state[c] = h0;
    state[ch + c] = h1;
    state[2 * ch + c] = h2;
}

__global__ void deltanet_conv_silu_snap_gen_kernel(
    const float* __restrict__ in,
    const float* __restrict__ conv_w,
    float* __restrict__ state,
    float* __restrict__ out,
    float* __restrict__ state_snaps,
    int n,
    int channels,
    int klen
) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t)channels) return;
    const size_t ch = (size_t)channels;
    const int hist = klen - 1;
    const float* kw = conv_w + c * (size_t)klen;

    for (int t = 0; t < n; ++t) {
        float sum = kw[hist] * in[(size_t)t * ch + c];
        for (int k = 0; k < hist; ++k) {
            const int s = t - hist + k;
            const float sample = (s >= 0)
                ? in[(size_t)s * ch + c]
                : state[(size_t)(hist + s) * ch + c];
            sum += kw[k] * sample;
        }
        out[(size_t)t * ch + c] = sum / (1.0f + __expf(-sum));
        if (hist > 0) {
            float* snap_t = state_snaps + (size_t)t * (size_t)hist * ch;
            for (int row = 0; row < hist; ++row) {
                const int s = (t + 1) + row - hist;
                snap_t[(size_t)row * ch + c] = (s < 0)
                    ? state[(size_t)(row + (t + 1)) * ch + c]
                    : in[(size_t)s * ch + c];
            }
        }
    }
    for (int row = 0; row < hist; ++row) {
        const int s = n + row - hist;
        state[(size_t)row * ch + c] = (s < 0)
            ? state[(size_t)(row + n) * ch + c]
            : in[(size_t)s * ch + c];
    }
}

// 2D-parallel causal depthwise conv1d + SiLU for prefill (klen == 4).
// Reads `state` read-only so time tiles run concurrently across the GPU with
// zero stack spill; `deltanet_conv_state_advance_kernel` updates `state` after.
template <int TILE_T>
__global__ void deltanet_conv_silu_prefill_2d_k4_kernel(
    const float* __restrict__ in,
    const float* __restrict__ conv_w,
    const float* __restrict__ state,
    float* __restrict__ out,
    int n,
    int channels
) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = (int)blockIdx.y * TILE_T;
    if (c >= (size_t)channels || t0 >= n) return;
    const size_t ch = (size_t)channels;
    const int t_end = min(n, t0 + TILE_T);

    float w0, w1, w2, w3;
    if (((uintptr_t)conv_w & 15) == 0) {
        const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
        w0 = w4.x; w1 = w4.y; w2 = w4.z; w3 = w4.w;
    } else {
        const float* kw = conv_w + c * 4;
        w0 = kw[0]; w1 = kw[1]; w2 = kw[2]; w3 = kw[3];
    }

    auto load_src = [&](int idx) -> float {
        return (idx < 0) ? state[(size_t)(3 + idx) * ch + c] : in[(size_t)idx * ch + c];
    };
    float h0 = load_src(t0 - 3);
    float h1 = load_src(t0 - 2);
    float h2 = load_src(t0 - 1);

    for (int t = t0; t < t_end; ++t) {
        const float xt = in[(size_t)t * ch + c];
        const float sum = w3 * xt + w0 * h0 + w1 * h1 + w2 * h2;
        h0 = h1;
        h1 = h2;
        h2 = xt;
        out[(size_t)t * ch + c] = sum / (1.0f + __expf(-sum));
    }
}

template <int TILE_T>
__global__ void deltanet_conv_silu_prefill_2d_gen_kernel(
    const float* __restrict__ in,
    const float* __restrict__ conv_w,
    const float* __restrict__ state,
    float* __restrict__ out,
    int n,
    int channels,
    int klen
) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = (int)blockIdx.y * TILE_T;
    if (c >= (size_t)channels || t0 >= n) return;
    const size_t ch = (size_t)channels;
    const int t_end = min(n, t0 + TILE_T);
    const float* kw = conv_w + c * (size_t)klen;
    const int hist = klen - 1;

    for (int t = t0; t < t_end; ++t) {
        float sum = kw[hist] * in[(size_t)t * ch + c];
        for (int k = 0; k < hist; ++k) {
            const int src_t = t - hist + k;
            const float xv = (src_t < 0)
                ? state[(size_t)(hist + src_t) * ch + c]
                : in[(size_t)src_t * ch + c];
            sum += kw[k] * xv;
        }
        out[(size_t)t * ch + c] = sum / (1.0f + __expf(-sum));
    }
}

__global__ void deltanet_conv_state_advance_kernel(
    const float* __restrict__ in,
    float* __restrict__ state,
    int n,
    int channels,
    int klen
) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int hist = klen - 1;
    if (c >= (size_t)channels || hist <= 0) return;
    const size_t ch = (size_t)channels;

    // Ascending k guarantees k + n > k, so in-place shifts never clobber unread slots.
    for (int k = 0; k < hist; ++k) {
        const int src_t = n - hist + k;
        const float xv = (src_t < 0)
            ? state[(size_t)(k + n) * ch + c]
            : in[(size_t)src_t * ch + c];
        state[(size_t)k * ch + c] = xv;
    }
}

// Batched single-step causal depthwise conv + SiLU for N independent sequences.
// Each sequence r updates its own state_ptrs[r] in place.
__global__ void deltanet_conv_silu_decode_batch_kernel(
    const float* __restrict__ in,
    const float* __restrict__ conv_w,
    float* const* __restrict__ state_ptrs,
    float* __restrict__ out,
    int N,
    int channels,
    int klen
) {
    const int r = (int)blockIdx.x;
    const size_t c = (size_t)blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= N || c >= (size_t)channels) return;
    const size_t ch = (size_t)channels;
    const float xt = in[(size_t)r * ch + c];
    out[(size_t)r * ch + c] =
        deltanet_conv_silu_step_1_channel(xt, conv_w, state_ptrs[r], c, ch, klen);
}

__device__ __forceinline__ void deltanet_l2norm_and_step_device(
    float* __restrict__ state_h,
    const float* __restrict__ row,
    float a,
    float da_val,
    float db_val,
    float dt_b,
    float* __restrict__ out_t,
    float scale,
    float* q_sh,
    float* k_sh,
    float* delta,
    float* red_q,
    float* red_k,
    float* s_scalars,
    int hk,
    int hv,
    int key_dim,
    int head_key_dim,
    int head_value_dim
) {
    const int tid = threadIdx.x;
    const float* q_t = row + (size_t)hk * head_key_dim;
    const float* k_t = row + (size_t)key_dim + (size_t)hk * head_key_dim;
    const float* v_t = row + (size_t)(2 * key_dim) + (size_t)hv * head_value_dim;

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = tid; i < head_key_dim; i += blockDim.x) {
        float qv = q_t[i];
        float kv = k_t[i];
        q_sh[i] = qv;
        k_sh[i] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    red_q[tid] = q_sq;
    red_k[tid] = k_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red_q[tid] += red_q[tid + s];
            red_k[tid] += red_k[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_scalars[2] = rsqrtf(red_q[0] + 1e-6f);
        s_scalars[3] = rsqrtf(red_k[0] + 1e-6f);
    }
    __syncthreads();
    const float qs = s_scalars[2];
    const float ks = s_scalars[3];
    for (int i = tid; i < head_key_dim; i += blockDim.x) {
        q_sh[i] *= qs;
        k_sh[i] *= ks;
    }
    __syncthreads();

    deltanet_step_device(
        state_h,
        q_sh,
        k_sh,
        v_t,
        a,
        da_val,
        db_val,
        dt_b,
        out_t,
        scale,
        delta,
        s_scalars,
        head_key_dim,
        head_value_dim);
}

template <bool WRITE_SNAPS = false>
__global__ void deltanet_prefill_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float* __restrict__ state_snaps,
    float scale,
    int n,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size
) {
    int hv = blockIdx.x;
    if (hv >= n_value_heads) return;
    int hk = (group_size > 1) ? (hv / group_size) : hv;

    const int key_dim = n_key_heads * head_key_dim;
    const int value_dim = n_value_heads * head_value_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const size_t kvSize = (size_t)head_key_dim * head_value_dim;
    float* state_h = state + (size_t)hv * kvSize;

    const float a = a_log[hv];
    const float dt_b = dt_bias[hv];

    extern __shared__ float shmem[];
    float* q_sh = shmem;
    float* k_sh = q_sh + head_key_dim;
    float* delta = k_sh + head_key_dim;
    float* red_q = delta + head_value_dim;
    float* red_k = red_q + blockDim.x;
    float* s_scalars = red_k + blockDim.x;

    for (int t = 0; t < n; ++t) {
        const float* row = conv_out + (size_t)t * (size_t)conv_dim;
        float* out_t = out + (size_t)t * (size_t)value_dim + (size_t)hv * head_value_dim;
        const size_t t_hv = (size_t)t * (size_t)n_value_heads + (size_t)hv;
        deltanet_l2norm_and_step_device(
            state_h,
            row,
            a,
            delta_a[t_hv],
            delta_b[t_hv],
            dt_b,
            out_t,
            scale,
            q_sh,
            k_sh,
            delta,
            red_q,
            red_k,
            s_scalars,
            hk,
            hv,
            key_dim,
            head_key_dim,
            head_value_dim);
        __syncthreads();
        if constexpr (WRITE_SNAPS) {
            float* snap_h = state_snaps + ((size_t)t * (size_t)n_value_heads + (size_t)hv) * kvSize;
            for (size_t idx = (size_t)threadIdx.x; idx < kvSize; idx += (size_t)blockDim.x) {
                snap_h[idx] = state_h[idx];
            }
            __syncthreads();
        }
    }
}

// Batched single-step DeltaNet recurrence across N independent sequences for
// arbitrary (head_key_dim, head_value_dim).
__global__ void deltanet_decode_batch_f32_kernel(
    float* const* __restrict__ state_ptrs,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float scale,
    int n_seqs,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size
) {
    const int hv = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    if (hv >= n_value_heads || r >= n_seqs) return;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;

    const int key_dim = n_key_heads * head_key_dim;
    const int value_dim = n_value_heads * head_value_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const size_t kvSize = (size_t)head_key_dim * head_value_dim;
    float* state_h = state_ptrs[r] + (size_t)hv * kvSize;

    extern __shared__ float shmem[];
    float* q_sh = shmem;
    float* k_sh = q_sh + head_key_dim;
    float* delta = k_sh + head_key_dim;
    float* red_q = delta + head_value_dim;
    float* red_k = red_q + blockDim.x;
    float* s_scalars = red_k + blockDim.x;

    const float* row = conv_out + (size_t)r * (size_t)conv_dim;
    float* out_r = out + (size_t)r * (size_t)value_dim + (size_t)hv * head_value_dim;
    const size_t r_hv = (size_t)r * (size_t)n_value_heads + (size_t)hv;
    deltanet_l2norm_and_step_device(
        state_h,
        row,
        a_log[hv],
        delta_a[r_hv],
        delta_b[r_hv],
        dt_bias[hv],
        out_r,
        scale,
        q_sh,
        k_sh,
        delta,
        red_q,
        red_k,
        s_scalars,
        hk,
        hv,
        key_dim,
        head_key_dim,
        head_value_dim);
}

template <int HKD, int WARPS, int MIN_BLOCKS = (WARPS >= 8) ? 4 : 8>
__launch_bounds__(WARPS * 32, MIN_BLOCKS)
__global__ void deltanet_recurrent_col_kernel(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k_buf,
    const float* __restrict__ v,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float scale,
    int head_value_dim,
    int n_value_heads,
    int group_size
) {
    static_assert(HKD % WARPS == 0, "HKD must be divisible by WARPS");
    static_assert(HKD / WARPS <= 32, "K_PER_WARP must fit in one warp");

    const int hv = blockIdx.x;
    if (hv >= n_value_heads) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_idx = blockIdx.y * 32 + lane;
    const bool valid_v = v_idx < head_value_dim;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;

    constexpr int K_PER_WARP = HKD / WARPS;
    const int k_start = warp * K_PER_WARP;

    const size_t stride = (size_t)head_value_dim;
    const size_t kvSize = (size_t)HKD * stride;
    float* state_h = state + (size_t)hv * kvSize;
    const size_t base_off = (size_t)k_start * stride + (size_t)v_idx;
    const float* q_h = q + (size_t)hk * HKD;
    const float* k_h = k_buf + (size_t)hk * HKD;

    __shared__ float red_kv[WARPS][32];
    __shared__ float red_out[WARPS][32];

    float dec = 0.0f;
    float bet = 0.0f;
    if (lane == 0) {
        deltanet_decay_beta(a_log[hv], delta_a[hv], dt_bias[hv], delta_b[hv], dec, bet);
    }
    dec = __shfl_sync(0xffffffffu, dec, 0);
    bet = __shfl_sync(0xffffffffu, bet, 0);

    const float k_lane = (lane < K_PER_WARP) ? k_h[k_start + lane] : 0.0f;
    const float q_lane = (lane < K_PER_WARP) ? q_h[k_start + lane] : 0.0f;

    float s[K_PER_WARP];
    float kvMem = 0.0f;
    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        const float k_val = __shfl_sync(0xffffffffu, k_lane, i);
        const float sk = valid_v ? (state_h[base_off + (size_t)i * stride] * dec) : 0.0f;
        s[i] = sk;
        kvMem += sk * k_val;
    }

    if (WARPS > 1) {
        red_kv[warp][lane] = kvMem;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            total += red_kv[w][lane];
        }
        kvMem = total;
    }

    const float v_val = valid_v ? v[(size_t)hv * stride + (size_t)v_idx] : 0.0f;
    const float delta = (v_val - kvMem) * bet;

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        const float k_val = __shfl_sync(0xffffffffu, k_lane, i);
        const float q_val = __shfl_sync(0xffffffffu, q_lane, i);
        const float sk = s[i] + k_val * delta;
        if (valid_v) {
            state_h[base_off + (size_t)i * stride] = sk;
        }
        sum += sk * q_val;
    }

    if (WARPS > 1) {
        red_out[warp][lane] = sum;
        __syncthreads();
        if (warp == 0 && valid_v) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                total += red_out[w][lane];
            }
            out[(size_t)hv * stride + (size_t)v_idx] = total * scale;
        }
    } else if (valid_v) {
        out[(size_t)hv * stride + (size_t)v_idx] = sum * scale;
    }
}

template <int HKD, int WARPS, int COL_SLICE = 32, bool WRITE_SNAPS = false>
__global__ void deltanet_prefill_col_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float* __restrict__ state_snaps,
    float scale,
    int n,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size
) {
    constexpr int COL_SUB = 32 / COL_SLICE;
    constexpr int TOTAL_SLICES = WARPS * COL_SUB;
    constexpr int K_PER_THREAD = HKD / TOTAL_SLICES;
    static_assert(32 % COL_SLICE == 0, "COL_SLICE must divide warp width 32");
    static_assert(HKD % TOTAL_SLICES == 0, "HKD must be divisible by TOTAL_SLICES");
    static_assert(K_PER_THREAD <= COL_SLICE, "K_PER_THREAD must fit in COL_SLICE lanes");

    const int hv = blockIdx.x;
    if (hv >= n_value_heads || n <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane / COL_SLICE;
    const int v_off = lane % COL_SLICE;
    const int slice = warp * COL_SUB + sub;
    const int v_idx = blockIdx.y * COL_SLICE + v_off;
    const bool valid_v = v_idx < head_value_dim;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;

    const int k_start = slice * K_PER_THREAD;

    const int key_dim = n_key_heads * HKD;
    const int value_dim = n_value_heads * head_value_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const size_t stride = (size_t)head_value_dim;
    const size_t kvSize = (size_t)HKD * stride;
    float* state_h = state + (size_t)hv * kvSize;
    const size_t base_off = (size_t)k_start * stride + (size_t)v_idx;

    const float a = a_log[hv];
    const float dt_b = dt_bias[hv];

    // Three separate scratch regions keep every read-to-next-write across
    // iterations separated by at least two block barriers.
    __shared__ float red_q[WARPS];
    __shared__ float red_k[WARPS];
    __shared__ float s_scalars[2];
    __shared__ float red_kv[TOTAL_SLICES][COL_SLICE];
    __shared__ float red_out[TOTAL_SLICES][COL_SLICE];

    float s[K_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < K_PER_THREAD; ++i) {
        s[i] = valid_v ? state_h[base_off + (size_t)i * stride] : 0.0f;
    }

    for (int t = 0; t < n; ++t) {
        const float* row = conv_out + (size_t)t * (size_t)conv_dim;
        const float* q_t = row + (size_t)hk * HKD;
        const float* k_t = row + (size_t)key_dim + (size_t)hk * HKD;
        const float* v_t = row + (size_t)(2 * key_dim) + (size_t)hv * stride;
        float* out_t = out + (size_t)t * (size_t)value_dim + (size_t)hv * stride;
        const size_t t_hv = (size_t)t * (size_t)n_value_heads + (size_t)hv;

        const float qv = (v_off < K_PER_THREAD) ? q_t[k_start + v_off] : 0.0f;
        const float kv = (v_off < K_PER_THREAD) ? k_t[k_start + v_off] : 0.0f;
        float q_sq = qv * qv;
        float k_sq = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
            k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
        }

        float dec = 0.0f;
        float bet = 0.0f;
        if constexpr (WARPS > 1) {
            if (lane == 0) {
                red_q[warp] = q_sq;
                red_k[warp] = k_sq;
            }
            if (tid == 0) {
                float d, b;
                deltanet_decay_beta(a, delta_a[t_hv], dt_b, delta_b[t_hv], d, b);
                s_scalars[0] = d;
                s_scalars[1] = b;
            }
            __syncthreads();
            float q_tot = 0.0f;
            float k_tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                q_tot += red_q[w];
                k_tot += red_k[w];
            }
            q_sq = q_tot;
            k_sq = k_tot;
            dec = s_scalars[0];
            bet = s_scalars[1];
        } else {
            if (lane == 0) {
                deltanet_decay_beta(a, delta_a[t_hv], dt_b, delta_b[t_hv], dec, bet);
            }
            dec = __shfl_sync(0xffffffffu, dec, 0);
            bet = __shfl_sync(0xffffffffu, bet, 0);
        }

        const float q_lane = qv * rsqrtf(q_sq + 1e-6f);
        const float k_lane = kv * rsqrtf(k_sq + 1e-6f);

        float kvMem = 0.0f;
        #pragma unroll
        for (int i = 0; i < K_PER_THREAD; ++i) {
            const float k_val = __shfl_sync(0xffffffffu, k_lane, sub * COL_SLICE + i);
            const float sk = s[i] * dec;
            s[i] = sk;
            kvMem += sk * k_val;
        }

        if constexpr (TOTAL_SLICES > 1) {
            red_kv[slice][v_off] = kvMem;
            __syncthreads();
            float total = 0.0f;
            #pragma unroll
            for (int sl = 0; sl < TOTAL_SLICES; ++sl) {
                total += red_kv[sl][v_off];
            }
            kvMem = total;
        }

        const float v_val = valid_v ? v_t[v_idx] : 0.0f;
        const float delta = (v_val - kvMem) * bet;

        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < K_PER_THREAD; ++i) {
            const float k_val = __shfl_sync(0xffffffffu, k_lane, sub * COL_SLICE + i);
            const float q_val = __shfl_sync(0xffffffffu, q_lane, sub * COL_SLICE + i);
            const float sk = s[i] + k_val * delta;
            s[i] = sk;
            sum += sk * q_val;
        }

        if constexpr (TOTAL_SLICES > 1) {
            red_out[slice][v_off] = sum;
            __syncthreads();
            if (slice == 0 && valid_v) {
                float total = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < TOTAL_SLICES; ++sl) {
                    total += red_out[sl][v_off];
                }
                out_t[v_idx] = total * scale;
            }
        } else if (valid_v) {
            out_t[v_idx] = sum * scale;
        }
        if constexpr (WRITE_SNAPS) {
            if (valid_v) {
                float* snap_h = state_snaps
                    + ((size_t)t * (size_t)n_value_heads + (size_t)hv) * kvSize;
                #pragma unroll
                for (int i = 0; i < K_PER_THREAD; ++i) {
                    snap_h[base_off + (size_t)i * stride] = s[i];
                }
            }
        }
    }

    if (valid_v) {
        #pragma unroll
        for (int i = 0; i < K_PER_THREAD; ++i) {
            state_h[base_off + (size_t)i * stride] = s[i];
        }
    }
}

__device__ __forceinline__ float deltanet_gate_val(float zv, int sigmoid_gate) {
    return sigmoid_gate ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + __expf(-zv)));
}

__device__ __forceinline__ uint32_t deltanet_pack_q8_elem(float v, float inv_d) {
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
}

// Fused single-step (n=1) DeltaNet recurrence + per-head RMSNorm-gated +
// optional int8 block quantization for head_key_dim=128, head_value_dim=128.
// One CTA handles one value head (8 warps = 256 threads): each lane loads
// coalesced float4 chunks across the 128 value columns for 16 k-rows, keeping
// the entire state slice in registers for a single read+write pass, then warp 0
// performs the per-head RMSNorm-gate and writes f32/q8 outputs directly.
template <int HKD, int HVD, int WARPS>
__device__ __forceinline__ void deltanet_step_gated_quant_128_impl(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    const float* __restrict__ z,
    const float* __restrict__ norm_weight,
    float* __restrict__ out_f32,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    float scale,
    float eps,
    int hv,
    int n_key_heads,
    int group_size,
    int norm_before_gate,
    int sigmoid_gate,
    int rht64
) {
    static_assert(HKD == 128 && HVD == 128 && WARPS == 8, "specialized for 128x128 with 8 warps");
    constexpr int K_ROWS_PER_WARP = HKD / WARPS; // 16

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;

    const int key_dim = n_key_heads * HKD;
    const float* q_t = conv_out + (size_t)hk * HKD;
    const float* k_t = conv_out + (size_t)key_dim + (size_t)hk * HKD;
    const float* v_t = conv_out + (size_t)(2 * key_dim) + (size_t)hv * HVD;
    float* state_h = state + (size_t)hv * ((size_t)HKD * HVD);

    __shared__ float q_sh[HKD];
    __shared__ float k_sh[HKD];
    __shared__ float red_qk[2][4];
    __shared__ float s_scalars[2];
    __shared__ float red_vec[WARPS][4][32];
    __shared__ float red_out[WARPS][4][32];

    if (warp < 4) {
        const float qv = q_t[tid];
        const float kv = k_t[tid];
        q_sh[tid] = qv;
        k_sh[tid] = kv;
        float q_sq = qv * qv;
        float k_sq = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
            k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
        }
        if (lane == 0) {
            red_qk[0][warp] = q_sq;
            red_qk[1][warp] = k_sq;
        }
    } else if (tid == 128) {
        float dec_val, bet_val;
        deltanet_decay_beta(a_log[hv], delta_a[hv], dt_bias[hv], delta_b[hv], dec_val, bet_val);
        s_scalars[0] = dec_val;
        s_scalars[1] = bet_val;
    }
    __syncthreads();

    const float inv_q = rsqrtf(red_qk[0][0] + red_qk[0][1] + red_qk[0][2] + red_qk[0][3] + 1e-6f);
    const float inv_k = rsqrtf(red_qk[1][0] + red_qk[1][1] + red_qk[1][2] + red_qk[1][3] + 1e-6f);
    const float dec = s_scalars[0];
    const float bet = s_scalars[1];
    const float4 v4 = reinterpret_cast<const float4*>(v_t)[lane];

    float4 s[K_ROWS_PER_WARP];
    float4 kv_mem4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* state_v4 = reinterpret_cast<const float4*>(state_h);
    #pragma unroll
    for (int i = 0; i < K_ROWS_PER_WARP; ++i) {
        const int k_row = warp * K_ROWS_PER_WARP + i;
        float4 st = state_v4[k_row * 32 + lane];
        st.x *= dec;
        st.y *= dec;
        st.z *= dec;
        st.w *= dec;
        s[i] = st;
        const float kv = k_sh[k_row] * inv_k;
        kv_mem4.x += st.x * kv;
        kv_mem4.y += st.y * kv;
        kv_mem4.z += st.z * kv;
        kv_mem4.w += st.w * kv;
    }
    red_vec[warp][0][lane] = kv_mem4.x;
    red_vec[warp][1][lane] = kv_mem4.y;
    red_vec[warp][2][lane] = kv_mem4.z;
    red_vec[warp][3][lane] = kv_mem4.w;
    __syncthreads();

    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        kv0 += red_vec[w][0][lane];
        kv1 += red_vec[w][1][lane];
        kv2 += red_vec[w][2][lane];
        kv3 += red_vec[w][3][lane];
    }
    const float4 delta4 = make_float4(
        (v4.x - kv0) * bet,
        (v4.y - kv1) * bet,
        (v4.z - kv2) * bet,
        (v4.w - kv3) * bet
    );

    float4 out4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* state_v4_mut = reinterpret_cast<float4*>(state_h);
    #pragma unroll
    for (int i = 0; i < K_ROWS_PER_WARP; ++i) {
        const int k_row = warp * K_ROWS_PER_WARP + i;
        const float kv = k_sh[k_row] * inv_k;
        const float qv = q_sh[k_row] * inv_q;
        float4 st = s[i];
        st.x += kv * delta4.x;
        st.y += kv * delta4.y;
        st.z += kv * delta4.z;
        st.w += kv * delta4.w;
        state_v4_mut[k_row * 32 + lane] = st;
        out4.x += st.x * qv;
        out4.y += st.y * qv;
        out4.z += st.z * qv;
        out4.w += st.w * qv;
    }
    red_out[warp][0][lane] = out4.x;
    red_out[warp][1][lane] = out4.y;
    red_out[warp][2][lane] = out4.z;
    red_out[warp][3][lane] = out4.w;
    __syncthreads();

    if (warp == 0) {
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            y4.x += red_out[w][0][lane];
            y4.y += red_out[w][1][lane];
            y4.z += red_out[w][2][lane];
            y4.w += red_out[w][3][lane];
        }
        y4.x *= scale;
        y4.y *= scale;
        y4.z *= scale;
        y4.w *= scale;

        const float4 z4 = reinterpret_cast<const float4*>(z + (size_t)hv * HVD)[lane];
        const float4 w4 = reinterpret_cast<const float4*>(norm_weight)[lane];

        float4 fin4;
        if (norm_before_gate) {
            float sq = y4.x * y4.x + y4.y * y4.y + y4.z * y4.z + y4.w * y4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            }
            const float inv_rms = rsqrtf(sq * (1.0f / (float)HVD) + eps);
            fin4.x = (y4.x * inv_rms * w4.x) * deltanet_gate_val(z4.x, sigmoid_gate);
            fin4.y = (y4.y * inv_rms * w4.y) * deltanet_gate_val(z4.y, sigmoid_gate);
            fin4.z = (y4.z * inv_rms * w4.z) * deltanet_gate_val(z4.z, sigmoid_gate);
            fin4.w = (y4.w * inv_rms * w4.w) * deltanet_gate_val(z4.w, sigmoid_gate);
        } else {
            const float4 t4 = make_float4(
                y4.x * deltanet_gate_val(z4.x, sigmoid_gate),
                y4.y * deltanet_gate_val(z4.y, sigmoid_gate),
                y4.z * deltanet_gate_val(z4.z, sigmoid_gate),
                y4.w * deltanet_gate_val(z4.w, sigmoid_gate)
            );
            float sq = t4.x * t4.x + t4.y * t4.y + t4.z * t4.z + t4.w * t4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            }
            const float inv_rms = rsqrtf(sq * (1.0f / (float)HVD) + eps);
            fin4.x = t4.x * inv_rms * w4.x;
            fin4.y = t4.y * inv_rms * w4.y;
            fin4.z = t4.z * inv_rms * w4.z;
            fin4.w = t4.w * inv_rms * w4.w;
        }

        if (out_f32 != nullptr) {
            reinterpret_cast<float4*>(out_f32 + (size_t)hv * HVD)[lane] = fin4;
        }
        if (xq != nullptr) {
            if (rht64) {
                // `q_sh` is dead after the recurrence loop; reuse it to
                // transpose the warp's interleaved float4 results into two
                // contiguous 64-element blocks for RHT-64.
                reinterpret_cast<float4*>(q_sh)[lane] = fin4;
                __syncwarp();
                #pragma unroll
                for (int b64 = 0; b64 < 2; ++b64) {
                    float v0 = q_sh[b64 * 64 + lane];
                    float v1 = q_sh[b64 * 64 + 32 + lane];
                    rht64_warp_forward(v0, v1, lane);
                    mantle_quantize_block_32(v0, 1, lane, xq, xs, hv * 4 + b64 * 2);
                    mantle_quantize_block_32(v1, 1, lane, xq, xs, hv * 4 + b64 * 2 + 1);
                }
            } else {
                float amax = fmaxf(
                    fmaxf(fabsf(fin4.x), fabsf(fin4.y)),
                    fmaxf(fabsf(fin4.z), fabsf(fin4.w))
                );
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                }
                const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
                uint32_t packed = 0u;
                if (d > 0.0f) {
                    const float inv_d = 1.0f / d;
                    packed = deltanet_pack_q8_elem(fin4.x, inv_d)
                        | (deltanet_pack_q8_elem(fin4.y, inv_d) << 8)
                        | (deltanet_pack_q8_elem(fin4.z, inv_d) << 16)
                        | (deltanet_pack_q8_elem(fin4.w, inv_d) << 24);
                }
                reinterpret_cast<uint32_t*>(xq)[(size_t)hv * 32 + (size_t)lane] = packed;
                if ((lane & 7) == 0) {
                    xs[(size_t)hv * 4 + (size_t)(lane >> 3)] = d;
                }
            }
        }
    }
}

template <int HKD, int HVD, int WARPS>
__global__ void deltanet_step_gated_quant_128_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    const float* __restrict__ z,
    const float* __restrict__ norm_weight,
    float* __restrict__ out_f32,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    float scale,
    float eps,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    int norm_before_gate,
    int sigmoid_gate,
    int rht64
) {
    MANTLE_PDL_WAIT();
    const int hv = blockIdx.x;
    if (hv < n_value_heads) {
        deltanet_step_gated_quant_128_impl<HKD, HVD, WARPS>(
            state, conv_out, a_log, delta_a, delta_b, dt_bias, z, norm_weight,
            out_f32, xq, xs, scale, eps, hv, n_key_heads, group_size,
            norm_before_gate, sigmoid_gate, rht64);
    }
    MANTLE_PDL_TRIGGER();
}

// Hopper (sm_90+) multi-CTA cluster specialization for 128x128 DeltaNet decode.
// Splits each V-head across CLUSTER_X cooperating CTAs using Distributed Shared
// Memory for the per-head RMSNorm reduction (zero global scratch, zero extra
// launches). CLUSTER_X=4 (rht64==0) gives 1 Q8 block and 16 state floats/lane;
// CLUSTER_X=2 (rht64!=0) gives 1 RHT-64 block in native warp layout (no SMEM
// transpose) and 32 state floats/lane.
template <int CLUSTER_X>
__global__ void deltanet_step_gated_quant_128_cluster_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    const float* __restrict__ z,
    const float* __restrict__ norm_weight,
    float* __restrict__ out_f32,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    float scale,
    float eps,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    int norm_before_gate,
    int sigmoid_gate
) {
    static_assert(CLUSTER_X == 2 || CLUSTER_X == 4, "CLUSTER_X must be 2 (RHT-64) or 4 (Q8)");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int HKD = 128;
    constexpr int HVD = 128;
    constexpr int WARPS = 8;
    constexpr int K_ROWS_PER_WARP = HKD / WARPS;
    constexpr int V_COLS_PER_CTA = HVD / CLUSTER_X;
    constexpr int V_PER_LANE = V_COLS_PER_CTA / 32;

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    MANTLE_PDL_WAIT();

    const int hv = (int)blockIdx.y;
    const int cta_rank = (int)cluster.block_rank();
    const int v_base = cta_rank * V_COLS_PER_CTA;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;

    const int key_dim = n_key_heads * HKD;
    const float* q_t = conv_out + (size_t)hk * HKD;
    const float* k_t = conv_out + (size_t)key_dim + (size_t)hk * HKD;
    const float* v_t = conv_out + (size_t)(2 * key_dim) + (size_t)hv * HVD;
    float* state_h = state + (size_t)hv * ((size_t)HKD * HVD);

    __shared__ float q_sh[HKD];
    __shared__ float k_sh[HKD];
    __shared__ float red_qk[2][4];
    __shared__ float s_scalars[2];
    __shared__ float red_vec[WARPS][V_PER_LANE][32];
    __shared__ float red_out[WARPS][V_PER_LANE][32];
    __shared__ float s_sq;

    float y_reg[V_PER_LANE];
    float w_reg[V_PER_LANE];
    float g_reg[V_PER_LANE];

    if (hv < n_value_heads) {
        if (warp < 4) {
            const float qv = q_t[tid];
            const float kv = k_t[tid];
            q_sh[tid] = qv;
            k_sh[tid] = kv;
            float q_sq = qv * qv;
            float k_sq = kv * kv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
                k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
            }
            if (lane == 0) {
                red_qk[0][warp] = q_sq;
                red_qk[1][warp] = k_sq;
            }
        } else if (tid == 128) {
            float dec_val, bet_val;
            deltanet_decay_beta(a_log[hv], delta_a[hv], dt_bias[hv], delta_b[hv], dec_val, bet_val);
            s_scalars[0] = dec_val;
            s_scalars[1] = bet_val;
        }
        __syncthreads();

        const float inv_q = rsqrtf(red_qk[0][0] + red_qk[0][1] + red_qk[0][2] + red_qk[0][3] + 1e-6f);
        const float inv_k = rsqrtf(red_qk[1][0] + red_qk[1][1] + red_qk[1][2] + red_qk[1][3] + 1e-6f);
        const float dec = s_scalars[0];
        const float bet = s_scalars[1];

        float v_reg[V_PER_LANE];
        #pragma unroll
        for (int j = 0; j < V_PER_LANE; ++j) {
            v_reg[j] = v_t[v_base + j * 32 + lane];
        }

        float s[K_ROWS_PER_WARP][V_PER_LANE];
        float kv_mem[V_PER_LANE];
        #pragma unroll
        for (int j = 0; j < V_PER_LANE; ++j) {
            kv_mem[j] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < K_ROWS_PER_WARP; ++i) {
            const int k_row = warp * K_ROWS_PER_WARP + i;
            const float kv = k_sh[k_row] * inv_k;
            #pragma unroll
            for (int j = 0; j < V_PER_LANE; ++j) {
                const float st = state_h[k_row * HVD + v_base + j * 32 + lane] * dec;
                s[i][j] = st;
                kv_mem[j] += st * kv;
            }
        }
        #pragma unroll
        for (int j = 0; j < V_PER_LANE; ++j) {
            red_vec[warp][j][lane] = kv_mem[j];
        }
        __syncthreads();

        float delta[V_PER_LANE];
        #pragma unroll
        for (int j = 0; j < V_PER_LANE; ++j) {
            float kv_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                kv_sum += red_vec[w][j][lane];
            }
            delta[j] = (v_reg[j] - kv_sum) * bet;
        }

        float out_acc[V_PER_LANE];
        #pragma unroll
        for (int j = 0; j < V_PER_LANE; ++j) {
            out_acc[j] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < K_ROWS_PER_WARP; ++i) {
            const int k_row = warp * K_ROWS_PER_WARP + i;
            const float kv = k_sh[k_row] * inv_k;
            const float qv = q_sh[k_row] * inv_q;
            #pragma unroll
            for (int j = 0; j < V_PER_LANE; ++j) {
                const float st = s[i][j] + kv * delta[j];
                state_h[k_row * HVD + v_base + j * 32 + lane] = st;
                out_acc[j] += st * qv;
            }
        }
        #pragma unroll
        for (int j = 0; j < V_PER_LANE; ++j) {
            red_out[warp][j][lane] = out_acc[j];
        }
        __syncthreads();

        if (warp == 0) {
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < V_PER_LANE; ++j) {
                float yv = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    yv += red_out[w][j][lane];
                }
                yv *= scale;
                const int v_col = v_base + j * 32 + lane;
                const float zv = z[(size_t)hv * HVD + v_col];
                const float wv = norm_weight[v_col];
                const float gv = deltanet_gate_val(zv, sigmoid_gate);
                y_reg[j] = yv;
                w_reg[j] = wv;
                g_reg[j] = gv;
                const float rv = norm_before_gate ? yv : (yv * gv);
                sq += rv * rv;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            }
            if (lane == 0) {
                s_sq = sq;
            }
        }
    }

    // All threads in every CTA of the cluster must execute cluster.sync().
    __syncthreads();
    cluster.sync();

    if (hv < n_value_heads && warp == 0) {
        float total_sq = 0.0f;
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < CLUSTER_X; ++r) {
                total_sq += *cluster.map_shared_rank(&s_sq, r);
            }
        }
        total_sq = __shfl_sync(0xffffffffu, total_sq, 0);
        const float inv_rms = rsqrtf(total_sq * (1.0f / (float)HVD) + eps);
        float fin[V_PER_LANE];
        #pragma unroll
        for (int j = 0; j < V_PER_LANE; ++j) {
            fin[j] = norm_before_gate
                ? ((y_reg[j] * inv_rms * w_reg[j]) * g_reg[j])
                : ((y_reg[j] * g_reg[j]) * inv_rms * w_reg[j]);
        }
        if (out_f32 != nullptr) {
            #pragma unroll
            for (int j = 0; j < V_PER_LANE; ++j) {
                const int v_col = v_base + j * 32 + lane;
                out_f32[(size_t)hv * HVD + v_col] = fin[j];
            }
        }
        if (xq != nullptr) {
            if constexpr (CLUSTER_X == 2) {
                float v0 = fin[0];
                float v1 = fin[1];
                rht64_warp_forward(v0, v1, lane);
                mantle_quantize_block_32(v0, 1, lane, xq, xs, hv * 4 + cta_rank * 2);
                mantle_quantize_block_32(v1, 1, lane, xq, xs, hv * 4 + cta_rank * 2 + 1);
            } else {
                mantle_quantize_block_32(fin[0], 1, lane, xq, xs, hv * 4 + cta_rank);
            }
        }
    }

    // Keep s_sq alive until every CTA in the cluster has read it.
    cluster.sync();
    MANTLE_PDL_TRIGGER();
#else
    __trap();
#endif
}

// Batched single-step fused DeltaNet recurrence + per-head RMSNorm-gated +
// optional int8 quantization across N independent sequences (128x128 heads).
template <int HKD, int HVD, int WARPS>
__global__ void deltanet_step_gated_quant_128_batch_kernel(
    float* const* __restrict__ state_ptrs,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    const float* __restrict__ z,
    const float* __restrict__ norm_weight,
    float* __restrict__ out_f32,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    float scale,
    float eps,
    int n_seqs,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    int norm_before_gate,
    int sigmoid_gate,
    int rht64
) {
    const int hv = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    if (hv >= n_value_heads || r >= n_seqs) return;
    const size_t key_dim = (size_t)n_key_heads * HKD;
    const size_t value_dim = (size_t)n_value_heads * HVD;
    const size_t conv_dim = 2 * key_dim + value_dim;
    deltanet_step_gated_quant_128_impl<HKD, HVD, WARPS>(
        state_ptrs[r],
        conv_out + (size_t)r * conv_dim,
        a_log,
        delta_a + (size_t)r * (size_t)n_value_heads,
        delta_b + (size_t)r * (size_t)n_value_heads,
        dt_bias,
        z + (size_t)r * value_dim,
        norm_weight,
        out_f32 ? (out_f32 + (size_t)r * value_dim) : nullptr,
        xq ? (xq + (size_t)r * value_dim) : nullptr,
        xs ? (xs + (size_t)r * (value_dim >> 5)) : nullptr,
        scale, eps, hv, n_key_heads, group_size,
        norm_before_gate, sigmoid_gate, rht64);
}

template <bool WRITE_SNAPS>
static int launch_deltanet_prefill_f32(
    float* state,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    float* out,
    float* state_snaps,
    float scale,
    int n,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    cudaStream_t stream
) {
    if (head_key_dim == 16 || head_key_dim == 64 || head_key_dim == 128) {
        if (head_key_dim == 128 && n == 1 && (head_value_dim & 7) == 0) {
            dim3 grid((unsigned)n_value_heads, (unsigned)(head_value_dim / 8));
            deltanet_prefill_col_kernel<128, 4, 8, WRITE_SNAPS><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, state_snaps, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
            return cudaGetLastError();
        }
        if (head_key_dim == 128 && n <= 16 && (head_value_dim & 15) == 0) {
            dim3 grid((unsigned)n_value_heads, (unsigned)(head_value_dim / 16));
            deltanet_prefill_col_kernel<128, 4, 16, WRITE_SNAPS><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, state_snaps, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
            return cudaGetLastError();
        }
        dim3 grid((unsigned)n_value_heads, (unsigned)((head_value_dim + 31) / 32));
        if (head_key_dim == 16) {
            deltanet_prefill_col_kernel<16, 1, 32, WRITE_SNAPS><<<grid, 32, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, state_snaps, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
        } else if (head_key_dim == 64) {
            deltanet_prefill_col_kernel<64, 4, 32, WRITE_SNAPS><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, state_snaps, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
        } else {
            deltanet_prefill_col_kernel<128, 4, 32, WRITE_SNAPS><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, state_snaps, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
        }
        return cudaGetLastError();
    }
    int blockSize = 128;
    if (head_value_dim >= 256 || head_key_dim >= 256) blockSize = 256;
    size_t shmemBytes =
        (size_t)(2 * head_key_dim + head_value_dim + 2 * blockSize + 4) * sizeof(float);
    deltanet_prefill_f32_kernel<WRITE_SNAPS><<<n_value_heads, blockSize, shmemBytes, stream>>>(
        state, conv_out, a_log, delta_a, delta_b, dt_bias, out, state_snaps, scale,
        n, head_key_dim, head_value_dim, n_value_heads, n_key_heads, group_size);
    return cudaGetLastError();
}

template <int CLUSTER_X>
inline cudaError_t launch_deltanet_step_gated_quant_128_cluster(
    cudaStream_t stream,
    int n_value_heads,
    float* state,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    const float* z,
    const float* norm_weight,
    float* out_f32,
    int8_t* xq,
    float* xs,
    float scale,
    float eps,
    int n_key_heads,
    int group_size,
    int norm_before_gate,
    int sigmoid_gate
) {
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CLUSTER_X;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((unsigned)CLUSTER_X, (unsigned)n_value_heads, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(
        &cfg,
        deltanet_step_gated_quant_128_cluster_kernel<CLUSTER_X>,
        state, conv_out, a_log, delta_a, delta_b, dt_bias, z, norm_weight,
        out_f32, xq, xs, scale, eps, n_value_heads, n_key_heads, group_size,
        norm_before_gate, sigmoid_gate);
}

extern "C" {

int mantleCudaDeltaNetRecurrentF32(
    float* state,
    const float* q,
    const float* k_buf,
    const float* v,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    float* out,
    float scale,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    cudaStream_t stream
) {
    if (head_key_dim == 16 || head_key_dim == 32 || head_key_dim == 64
        || head_key_dim == 96 || head_key_dim == 128) {
        dim3 grid((unsigned)n_value_heads, (unsigned)((head_value_dim + 31) / 32));
        if (head_key_dim == 16) {
            deltanet_recurrent_col_kernel<16, 1><<<grid, 32, 0, stream>>>(
                state, q, k_buf, v, a_log, delta_a, delta_b, dt_bias, out, scale,
                head_value_dim, n_value_heads, group_size);
        } else if (head_key_dim == 32) {
            deltanet_recurrent_col_kernel<32, 2><<<grid, 64, 0, stream>>>(
                state, q, k_buf, v, a_log, delta_a, delta_b, dt_bias, out, scale,
                head_value_dim, n_value_heads, group_size);
        } else if (head_key_dim == 64) {
            deltanet_recurrent_col_kernel<64, 4><<<grid, 128, 0, stream>>>(
                state, q, k_buf, v, a_log, delta_a, delta_b, dt_bias, out, scale,
                head_value_dim, n_value_heads, group_size);
        } else if (head_key_dim == 96) {
            deltanet_recurrent_col_kernel<96, 6><<<grid, 192, 0, stream>>>(
                state, q, k_buf, v, a_log, delta_a, delta_b, dt_bias, out, scale,
                head_value_dim, n_value_heads, group_size);
        } else {
            deltanet_recurrent_col_kernel<128, 4><<<grid, 128, 0, stream>>>(
                state, q, k_buf, v, a_log, delta_a, delta_b, dt_bias, out, scale,
                head_value_dim, n_value_heads, group_size);
        }
        return cudaGetLastError();
    }
    int blockSize = 128;
    if (head_value_dim >= 256) blockSize = 256;
    size_t shmemBytes = (size_t)(head_value_dim + 2) * sizeof(float);
    deltanet_recurrent_f32_kernel<<<n_value_heads, blockSize, shmemBytes, stream>>>(
        state, q, k_buf, v, a_log, delta_a, delta_b, dt_bias, out, scale,
        head_key_dim, head_value_dim, n_value_heads, n_key_heads, group_size);
    return cudaGetLastError();
}

int mantleCudaDeltaNetConvSiLUBatchF32(
    const float* in,
    const float* conv_w,
    float* state,
    float* out,
    int n,
    int channels,
    int klen,
    cudaStream_t stream
) {
    if (!in || !conv_w || !state || !out || n <= 0 || channels <= 0 || klen <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n == 1) {
        const int blockSize = 256;
        unsigned gridSize = (unsigned)(((size_t)channels + blockSize - 1) / blockSize);
        return mantle_launch_pdl(
            stream, dim3(gridSize), dim3(blockSize), 0,
            deltanet_conv_silu_step1_kernel,
            in, conv_w, state, out, channels, klen);
    }
    if (n <= 8 && klen == 4) {
        const int blockSize = 256;
        unsigned gridSize = (unsigned)(((size_t)channels + blockSize - 1) / blockSize);
        deltanet_conv_silu_small_k4_kernel<false><<<gridSize, blockSize, 0, stream>>>(
            in, conv_w, state, out, nullptr, n, channels);
        return cudaGetLastError();
    }
    constexpr int TILE_T = 8;
    const int block2d = 128;
    dim3 grid2d(
        (unsigned)(((size_t)channels + block2d - 1) / block2d),
        (unsigned)((n + TILE_T - 1) / TILE_T));
    if (klen == 4) {
        deltanet_conv_silu_prefill_2d_k4_kernel<TILE_T><<<grid2d, block2d, 0, stream>>>(
            in, conv_w, state, out, n, channels);
    } else {
        deltanet_conv_silu_prefill_2d_gen_kernel<TILE_T><<<grid2d, block2d, 0, stream>>>(
            in, conv_w, state, out, n, channels, klen);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (klen > 1) {
        const int advBlock = 256;
        unsigned advGrid = (unsigned)(((size_t)channels + advBlock - 1) / advBlock);
        deltanet_conv_state_advance_kernel<<<advGrid, advBlock, 0, stream>>>(
            in, state, n, channels, klen);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

int mantleCudaDeltaNetConvSiLUBatchSnapsF32(
    const float* in,
    const float* conv_w,
    float* state,
    float* out,
    float* state_snaps,
    int n,
    int channels,
    int klen,
    cudaStream_t stream
) {
    if (!in || !conv_w || !state || !out || (klen > 1 && !state_snaps)
        || n <= 0 || channels <= 0 || klen <= 0) {
        return cudaErrorInvalidValue;
    }
    const int blockSize = 256;
    unsigned gridSize = (unsigned)(((size_t)channels + blockSize - 1) / blockSize);
    if (klen == 4) {
        deltanet_conv_silu_small_k4_kernel<true><<<gridSize, blockSize, 0, stream>>>(
            in, conv_w, state, out, state_snaps, n, channels);
    } else {
        deltanet_conv_silu_snap_gen_kernel<<<gridSize, blockSize, 0, stream>>>(
            in, conv_w, state, out, state_snaps, n, channels, klen);
    }
    return cudaGetLastError();
}

int mantleCudaDeltaNetPrefillF32(
    float* state,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    float* out,
    float scale,
    int n,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    cudaStream_t stream
) {
    return launch_deltanet_prefill_f32<false>(
        state, conv_out, a_log, delta_a, delta_b, dt_bias, out, nullptr, scale,
        n, head_key_dim, head_value_dim, n_value_heads, n_key_heads, group_size, stream);
}

int mantleCudaDeltaNetPrefillSnapsF32(
    float* state,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    float* out,
    float* state_snaps,
    float scale,
    int n,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    cudaStream_t stream
) {
    if (!state_snaps) return cudaErrorInvalidValue;
    return launch_deltanet_prefill_f32<true>(
        state, conv_out, a_log, delta_a, delta_b, dt_bias, out, state_snaps, scale,
        n, head_key_dim, head_value_dim, n_value_heads, n_key_heads, group_size, stream);
}

int mantleCudaDeltaNetStepGatedQuantF32(
    float* state,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    const float* z,
    const float* norm_weight,
    float* out_f32,
    int8_t* xq,
    float* xs,
    float scale,
    float eps,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    int norm_before_gate,
    int sigmoid_gate,
    int rht64,
    cudaStream_t stream
) {
    if (!state || !conv_out || !a_log || !delta_a || !delta_b || !dt_bias || !z || !norm_weight) {
        return cudaErrorInvalidValue;
    }
    if (!out_f32 && !xq) {
        return cudaErrorInvalidValue;
    }
    if (xq && !xs) {
        return cudaErrorInvalidValue;
    }
    if (head_key_dim != 128 || head_value_dim != 128 || n_value_heads <= 0 || n_key_heads <= 0
        || group_size <= 0) {
        return cudaErrorInvalidValue;
    }
    if (mantle_device_cc_at_least<9>() && n_value_heads <= 64) {
        if (rht64) {
            return launch_deltanet_step_gated_quant_128_cluster<2>(
                stream, n_value_heads, state, conv_out, a_log, delta_a, delta_b, dt_bias,
                z, norm_weight, out_f32, xq, xs, scale, eps, n_key_heads, group_size,
                norm_before_gate, sigmoid_gate);
        }
        return launch_deltanet_step_gated_quant_128_cluster<4>(
            stream, n_value_heads, state, conv_out, a_log, delta_a, delta_b, dt_bias,
            z, norm_weight, out_f32, xq, xs, scale, eps, n_key_heads, group_size,
            norm_before_gate, sigmoid_gate);
    }
    return mantle_launch_pdl(
        stream, dim3((unsigned)n_value_heads), dim3(256), 0,
        deltanet_step_gated_quant_128_kernel<128, 128, 8>,
        state, conv_out, a_log, delta_a, delta_b, dt_bias, z, norm_weight, out_f32, xq, xs,
        scale, eps, n_value_heads, n_key_heads, group_size, norm_before_gate, sigmoid_gate, rht64);
}

int mantleCudaDeltaNetConvSiLUDecodeBatchF32(
    const float* in,
    const float* conv_w,
    float* const* state_ptrs,
    float* out,
    int n_seqs,
    int channels,
    int klen,
    cudaStream_t stream
) {
    if (!in || !conv_w || !state_ptrs || !out || n_seqs <= 0 || channels <= 0 || klen <= 0) {
        return cudaErrorInvalidValue;
    }
    const int blockSize = 256;
    const unsigned channelBlocks = (unsigned)(((size_t)channels + blockSize - 1) / blockSize);
    if (channelBlocks > 65535) return cudaErrorInvalidValue;
    dim3 grid((unsigned)n_seqs, channelBlocks);
    deltanet_conv_silu_decode_batch_kernel<<<grid, blockSize, 0, stream>>>(
        in, conv_w, state_ptrs, out, n_seqs, channels, klen);
    return cudaGetLastError();
}

int mantleCudaDeltaNetDecodeBatchF32(
    float* const* state_ptrs,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    float* out,
    float scale,
    int n_seqs,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    cudaStream_t stream
) {
    if (!state_ptrs || !conv_out || !a_log || !delta_a || !delta_b || !dt_bias || !out) {
        return cudaErrorInvalidValue;
    }
    if (n_seqs <= 0 || n_seqs > 65535 || head_key_dim <= 0 || head_value_dim <= 0
        || n_value_heads <= 0 || n_key_heads <= 0 || group_size <= 0) {
        return cudaErrorInvalidValue;
    }
    int blockSize = 128;
    if (head_value_dim >= 256 || head_key_dim >= 256) blockSize = 256;
    size_t shmemBytes =
        (size_t)(2 * head_key_dim + head_value_dim + 2 * blockSize + 4) * sizeof(float);
    dim3 grid((unsigned)n_value_heads, (unsigned)n_seqs);
    deltanet_decode_batch_f32_kernel<<<grid, blockSize, shmemBytes, stream>>>(
        state_ptrs, conv_out, a_log, delta_a, delta_b, dt_bias, out, scale,
        n_seqs, head_key_dim, head_value_dim, n_value_heads, n_key_heads, group_size);
    return cudaGetLastError();
}

int mantleCudaDeltaNetStepGatedQuantBatchF32(
    float* const* state_ptrs,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    const float* z,
    const float* norm_weight,
    float* out_f32,
    int8_t* xq,
    float* xs,
    float scale,
    float eps,
    int n_seqs,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    int norm_before_gate,
    int sigmoid_gate,
    int rht64,
    cudaStream_t stream
) {
    if (!state_ptrs || !conv_out || !a_log || !delta_a || !delta_b || !dt_bias || !z
        || !norm_weight) {
        return cudaErrorInvalidValue;
    }
    if (!out_f32 && !xq) return cudaErrorInvalidValue;
    if (xq && !xs) return cudaErrorInvalidValue;
    if (n_seqs <= 0 || n_seqs > 65535 || head_key_dim != 128 || head_value_dim != 128
        || n_value_heads <= 0 || n_key_heads <= 0 || group_size <= 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)n_value_heads, (unsigned)n_seqs);
    deltanet_step_gated_quant_128_batch_kernel<128, 128, 8><<<grid, 256, 0, stream>>>(
        state_ptrs, conv_out, a_log, delta_a, delta_b, dt_bias, z, norm_weight, out_f32, xq, xs,
        scale, eps, n_seqs, n_value_heads, n_key_heads, group_size, norm_before_gate, sigmoid_gate,
        rht64);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Chunked WY Tensor-Core Prefill (PIECE = 16, HKD = 128, HVD = 128)
// ---------------------------------------------------------------------------

constexpr int DN_CHUNK_PIECE = 16;
constexpr int DN_CHUNK_DIM = 128;
// External scratch stride kept at 576 floats; only the first 289 floats are used
// (`Tb` [256 halfs] + `D` [256 halfs] = 256 floats, followed by `gamma`, `tail`, `decay`).
constexpr int DN_META_STRIDE_F32 = 576;
constexpr int DN_META_TB_OFF = 0;
constexpr int DN_META_D_OFF = 256;
constexpr int DN_META_GAMMA_OFF = 256;
constexpr int DN_META_TAIL_OFF = 272;
constexpr int DN_META_DECAY_OFF = 288;

__device__ __forceinline__ uint32_t dn_pack_half2(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t dn_pack_f32x2_half2(float a, float b) {
    __half2 h2 = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void dn_mma_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

// Stage 1: per (piece, key_head) L2-normalize Q/K once into FP16 `work_qkv`,
// compute Q@K^T and K@K^T once on Tensor Cores across all 4 warps, then emit
// per-value-head cumulative decays (`gamma`, `tail`, `piece_decay`), causal
// triangle `D`, and forward-substituted WY inverse `Tb` into `work_meta`.
__global__ void deltanet_chunk_prepare_128_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    uint16_t* __restrict__ work_qkv_u16,
    float* __restrict__ work_meta,
    int n,
    int n_value_heads,
    int n_key_heads,
    int group_size
) {
    const int p = blockIdx.x;
    const int t0 = p * DN_CHUNK_PIECE;
    const int hk = blockIdx.y;
    const int hv_start = (group_size > 1) ? (hk * group_size) : hk;
    const int hv_end = (group_size > 1) ? min(n_value_heads, hv_start + group_size) : (hk + 1);
    if (t0 >= n || hv_start >= n_value_heads) return;

    const int p_len = min(DN_CHUNK_PIECE, n - t0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int key_dim = n_key_heads * DN_CHUNK_DIM;
    const int value_dim = n_value_heads * DN_CHUNK_DIM;
    const int conv_dim = 2 * key_dim + value_dim;

    __half* work_h = reinterpret_cast<__half*>(work_qkv_u16);
    __half* q_g = work_h;
    __half* k_g = q_g + (size_t)n * key_dim;

    __shared__ __align__(16) __half Q_h[16][136];
    __shared__ __align__(16) __half K_h[16][136];
    __shared__ float qk_dot[16][17];
    __shared__ float kk_dot[16][17];
    __shared__ float A_mat[16][17];
    __shared__ float Tb_mat[16][17];
    __shared__ float s_gcum[16];
    __shared__ float s_beta[16];

    // Load & L2-normalize Q and K once for key head `hk` (4 rows/warp, 4 dims/lane).
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r = warp + step * 4;
        const int d = lane * 4;
        uint2 q2 = make_uint2(0u, 0u);
        uint2 k2 = make_uint2(0u, 0u);
        if (r < p_len) {
            const float* row = conv_out + (size_t)(t0 + r) * conv_dim;
            float4 q4 = *reinterpret_cast<const float4*>(row + (size_t)hk * DN_CHUNK_DIM + d);
            float4 k4 = *reinterpret_cast<const float4*>(row + key_dim + (size_t)hk * DN_CHUNK_DIM + d);
            float q_sq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
            float k_sq = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
                k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
            }
            const float inv_q = rsqrtf(q_sq + 1e-6f);
            const float inv_k = rsqrtf(k_sq + 1e-6f);
            q4.x *= inv_q; q4.y *= inv_q; q4.z *= inv_q; q4.w *= inv_q;
            k4.x *= inv_k; k4.y *= inv_k; k4.z *= inv_k; k4.w *= inv_k;

            q2 = make_uint2(dn_pack_f32x2_half2(q4.x, q4.y), dn_pack_f32x2_half2(q4.z, q4.w));
            k2 = make_uint2(dn_pack_f32x2_half2(k4.x, k4.y), dn_pack_f32x2_half2(k4.z, k4.w));
            const size_t qk_off = (size_t)(t0 + r) * key_dim + (size_t)hk * DN_CHUNK_DIM + d;
            *reinterpret_cast<uint2*>(q_g + qk_off) = q2;
            *reinterpret_cast<uint2*>(k_g + qk_off) = k2;
        }
        *reinterpret_cast<uint2*>(&Q_h[r][d]) = q2;
        *reinterpret_cast<uint2*>(&K_h[r][d]) = k2;
    }
    __syncthreads();

    // Compute Q @ K^T (warps 0, 1) and K @ K^T (warps 2, 3) on Tensor Cores.
#if __CUDA_ARCH__ >= 800
    {
        const int g = lane >> 2;
        const int t = (lane & 3) * 2;
        const bool is_kk = warp >= 2;
        const int nt8 = warp & 1;
        const __half (*A_src)[136] = is_kk ? K_h : Q_h;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r_b = nt8 * 8 + g;
        #pragma unroll
        for (int kt16 = 0; kt16 < 8; ++kt16) {
            const int k_off = kt16 * 16 + t;
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&A_src[g][k_off]),
                *reinterpret_cast<const uint32_t*>(&A_src[g + 8][k_off]),
                *reinterpret_cast<const uint32_t*>(&A_src[g][k_off + 8]),
                *reinterpret_cast<const uint32_t*>(&A_src[g + 8][k_off + 8]),
            };
            const uint32_t b[2] = {
                *reinterpret_cast<const uint32_t*>(&K_h[r_b][k_off]),
                *reinterpret_cast<const uint32_t*>(&K_h[r_b][k_off + 8]),
            };
            dn_mma_m16n8k16(acc, a, b);
        }
        float (*dst)[17] = is_kk ? kk_dot : qk_dot;
        dst[g][nt8 * 8 + t] = acc[0];
        dst[g][nt8 * 8 + t + 1] = acc[1];
        dst[g + 8][nt8 * 8 + t] = acc[2];
        dst[g + 8][nt8 * 8 + t + 1] = acc[3];
    }
#else
    for (int half = 0; half < 2; ++half) {
        const int i = (tid >> 4) + half * 8;
        const int j = tid & 15;
        float qk = 0.0f;
        float kk = 0.0f;
        if (i < p_len && j <= i) {
            for (int d = 0; d < DN_CHUNK_DIM; ++d) {
                const float kj = __half2float(K_h[j][d]);
                qk += __half2float(Q_h[i][d]) * kj;
                kk += __half2float(K_h[i][d]) * kj;
            }
        }
        qk_dot[i][j] = qk;
        kk_dot[i][j] = kk;
    }
#endif
    __syncthreads();

    for (int hv = hv_start; hv < hv_end; ++hv) {
        float* meta_f = work_meta + ((size_t)p * n_value_heads + hv) * DN_META_STRIDE_F32;
        __half* meta_h = reinterpret_cast<__half*>(meta_f);

        if (tid < 16) {
            const int r = tid;
            float log_dec = 0.0f;
            float bet = 0.0f;
            if (r < p_len) {
                const size_t t_hv = (size_t)(t0 + r) * n_value_heads + hv;
                const float da = delta_a[t_hv] + dt_bias[hv];
                float sp;
                if (da > 20.0f) {
                    sp = da;
                } else if (da < -20.0f) {
                    sp = expf(da);
                } else {
                    sp = log1pf(expf(da));
                }
                log_dec = -expf(a_log[hv]) * sp;
                bet = 1.0f / (1.0f + expf(-delta_b[t_hv]));
            }
            float g_val = log_dec;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float prev = __shfl_up_sync(0x0000ffffu, g_val, off);
                if (r >= off) g_val += prev;
            }
            s_gcum[r] = g_val;
            s_beta[r] = bet;
            const float g_end = __shfl_sync(0x0000ffffu, g_val, p_len - 1);
            meta_f[DN_META_GAMMA_OFF + r] = (r < p_len) ? expf(g_val) : 0.0f;
            meta_f[DN_META_TAIL_OFF + r] = (r < p_len) ? expf(g_end - g_val) : 0.0f;
            if (r == 0) {
                meta_f[DN_META_DECAY_OFF] = expf(g_end);
            }
        }
        __syncthreads();

        for (int half = 0; half < 2; ++half) {
            const int idx = tid + half * 128;
            const int i = idx >> 4;
            const int j = idx & 15;
            float a_val = (i == j) ? 1.0f : 0.0f;
            float d_val = 0.0f;
            if (i < p_len && j <= i) {
                const float dec_ij = expf(s_gcum[i] - s_gcum[j]);
                if (j < i) {
                    a_val = s_beta[i] * dec_ij * kk_dot[i][j];
                }
                d_val = dec_ij * qk_dot[i][j];
            }
            A_mat[i][j] = a_val;
            meta_h[DN_META_D_OFF + idx] = __float2half_rn(d_val);
        }
        __syncthreads();

        // Forward substitution for T = (I + strict_lower(A))^{-1}, column-parallel over j = 0..15.
        // Write directly into `Tb_mat[i][j]` in shared memory so the runtime-indexed
        // inner loop needs no per-thread local stack array.
        if (tid < 16) {
            const int j = tid;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                Tb_mat[i][j] = (i == j && j < p_len) ? 1.0f : 0.0f;
            }
            for (int i = j + 1; i < p_len; ++i) {
                float sum = 0.0f;
                for (int m = j; m < i; ++m) {
                    sum -= A_mat[i][m] * Tb_mat[m][j];
                }
                Tb_mat[i][j] = sum;
            }
            const float bet_j = s_beta[j];
            for (int i = j; i < p_len; ++i) {
                Tb_mat[i][j] *= bet_j;
            }
        }
        __syncthreads();

        for (int half = 0; half < 2; ++half) {
            const int idx = tid + half * 128;
            const int i = idx >> 4;
            const int j = idx & 15;
            meta_h[DN_META_TB_OFF + idx] = __float2half_rn(Tb_mat[i][j]);
        }
        if (hv + 1 < hv_end) {
            __syncthreads();
        }
    }
}

// Stage 2: single-pass FP16 Tensor-Core (m16n8k16) WY scan with persistent F32
// state registers across all pieces for one (hv, v_half).
__launch_bounds__(128, 4)
__global__ void deltanet_chunk_scan_128_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const uint16_t* __restrict__ work_qkv_u16,
    const float* __restrict__ work_meta,
    float* __restrict__ out,
    float scale,
    int n,
    int n_pieces,
    int n_value_heads,
    int n_key_heads,
    int group_size
) {
    const int hv = blockIdx.x;
    const int v_half = blockIdx.y;
    if (hv >= n_value_heads || v_half >= 2) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = (lane & 3) * 2;
    const int v_col0 = v_half * 64;
    const int v_base = v_col0 + warp * 16;
    const int hk = (group_size > 1) ? (hv / group_size) : hv;

    const int key_dim = n_key_heads * DN_CHUNK_DIM;
    const int value_dim = n_value_heads * DN_CHUNK_DIM;
    const int conv_dim = 2 * key_dim + value_dim;

    const __half* work_h = reinterpret_cast<const __half*>(work_qkv_u16);
    const __half* q_g = work_h;
    const __half* k_g = q_g + (size_t)n * key_dim;
    float* state_h = state + (size_t)hv * ((size_t)DN_CHUNK_DIM * DN_CHUNK_DIM);

    // Total shared memory = 12,672 B (7 CTAs/SM under 100 KB carveout).
    // Padded strides avoid shared-memory bank conflicts on Tb/D/UW_T/o_tmp.
    __shared__ __align__(16) __half K_h[16][136];
    __shared__ __align__(16) __half Q_or_KT_h[16][136];
    __shared__ __align__(16) __half UW_T_h[64][18];
    __shared__ __align__(16) __half Tb_h[16][24];
    __shared__ __align__(16) __half D_h[16][24];
    __shared__ float s_gamma[16];
    __shared__ float s_tail[16];

    float st_reg[16][4];
    float (*s_tile)[68] = reinterpret_cast<float (*)[68]>(K_h);

    // Load initial state [128, 64] -> st_reg[16][4] via 8 chunks of 16 k-rows.
    for (int kt16 = 0; kt16 < 8; ++kt16) {
        for (int c = tid; c < 16 * 16; c += 128) {
            const int kr = c >> 4;
            const int vc4 = (c & 15) * 4;
            const float4 st4 = *reinterpret_cast<const float4*>(
                state_h + (size_t)(kt16 * 16 + kr) * DN_CHUNK_DIM + v_col0 + vc4);
            s_tile[kr][vc4 + 0] = st4.x;
            s_tile[kr][vc4 + 1] = st4.y;
            s_tile[kr][vc4 + 2] = st4.z;
            s_tile[kr][vc4 + 3] = st4.w;
        }
        __syncthreads();
        const int v0 = warp * 16;
        st_reg[2 * kt16][0] = s_tile[t][v0 + g];
        st_reg[2 * kt16][1] = s_tile[t + 1][v0 + g];
        st_reg[2 * kt16][2] = s_tile[t][v0 + g + 8];
        st_reg[2 * kt16][3] = s_tile[t + 1][v0 + g + 8];
        st_reg[2 * kt16 + 1][0] = s_tile[t + 8][v0 + g];
        st_reg[2 * kt16 + 1][1] = s_tile[t + 9][v0 + g];
        st_reg[2 * kt16 + 1][2] = s_tile[t + 8][v0 + g + 8];
        st_reg[2 * kt16 + 1][3] = s_tile[t + 9][v0 + g + 8];
        __syncthreads();
    }

    for (int p = 0; p < n_pieces; ++p) {
        const int t0 = p * DN_CHUNK_PIECE;
        const int p_len = min(DN_CHUNK_PIECE, n - t0);
        const float* meta_f = work_meta + ((size_t)p * n_value_heads + hv) * DN_META_STRIDE_F32;
        const __half* meta_h = reinterpret_cast<const __half*>(meta_f);

        for (int c = tid; c < 16 * 16; c += 128) {
            const int r = c >> 4;
            const int d8 = (c & 15) * 8;
            uint4 kh4 = make_uint4(0, 0, 0, 0);
            uint4 qh4 = make_uint4(0, 0, 0, 0);
            if (r < p_len) {
                const size_t qk_off = (size_t)(t0 + r) * key_dim + (size_t)hk * DN_CHUNK_DIM + d8;
                kh4 = *reinterpret_cast<const uint4*>(k_g + qk_off);
                qh4 = *reinterpret_cast<const uint4*>(q_g + qk_off);
            }
            *reinterpret_cast<uint4*>(&K_h[r][d8]) = kh4;
            *reinterpret_cast<uint4*>(&Q_or_KT_h[r][d8]) = qh4;
        }
        if (tid < 32) {
            const int r = tid >> 1;
            const int c8 = (tid & 1) * 8;
            *reinterpret_cast<uint4*>(&Tb_h[r][c8]) =
                *reinterpret_cast<const uint4*>(meta_h + DN_META_TB_OFF + tid * 8);
            *reinterpret_cast<uint4*>(&D_h[r][c8]) =
                *reinterpret_cast<const uint4*>(meta_h + DN_META_D_OFF + tid * 8);
        }
        if (tid < 16) {
            s_gamma[tid] = meta_f[DN_META_GAMMA_OFF + tid];
            s_tail[tid] = meta_f[DN_META_TAIL_OFF + tid];
        }
        const float piece_decay = meta_f[DN_META_DECAY_OFF];
        __syncthreads();

        float ks_acc[2][4] = {{0}};
        float qs_acc[2][4] = {{0}};
        #pragma unroll
        for (int kt16 = 0; kt16 < 8; ++kt16) {
            const int kA = 2 * kt16;
            const int kB = kA + 1;
            const uint32_t a_h[4] = {
                dn_pack_f32x2_half2(st_reg[kA][0], st_reg[kA][1]),
                dn_pack_f32x2_half2(st_reg[kA][2], st_reg[kA][3]),
                dn_pack_f32x2_half2(st_reg[kB][0], st_reg[kB][1]),
                dn_pack_f32x2_half2(st_reg[kB][2], st_reg[kB][3]),
            };
            const int k_off = kt16 * 16 + t;
            #pragma unroll
            for (int nt8 = 0; nt8 < 2; ++nt8) {
                const int r = nt8 * 8 + g;
                const uint32_t bk[2] = {
                    *reinterpret_cast<const uint32_t*>(&K_h[r][k_off]),
                    *reinterpret_cast<const uint32_t*>(&K_h[r][k_off + 8]),
                };
                dn_mma_m16n8k16(ks_acc[nt8], a_h, bk);

                const uint32_t bq[2] = {
                    *reinterpret_cast<const uint32_t*>(&Q_or_KT_h[r][k_off]),
                    *reinterpret_cast<const uint32_t*>(&Q_or_KT_h[r][k_off + 8]),
                };
                dn_mma_m16n8k16(qs_acc[nt8], a_h, bq);
            }
        }
        __syncthreads();

        // Scale K by tail into Q_or_KT_h (all 128 threads cooperatively, reusing Q's slot).
        for (int c = tid; c < 16 * 16; c += 128) {
            const int r = c >> 4;
            const int d8 = (c & 15) * 8;
            const __half2 tr2 = __float2half2_rn(s_tail[r]);
            const __half2* kh2 = reinterpret_cast<const __half2*>(&K_h[r][d8]);
            __half2 kth2[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                kth2[e] = __hmul2(kh2[e], tr2);
            }
            *reinterpret_cast<uint4*>(&Q_or_KT_h[r][d8]) = *reinterpret_cast<const uint4*>(kth2);
        }

        // Compute U = V - gamma * KS -> W = Tb @ U -> O_dw = D @ W per warp.
        const int v0_g = v_base + g;
        const int v1_g = v_base + g + 8;
        #pragma unroll
        for (int nt8 = 0; nt8 < 2; ++nt8) {
            const int r0 = nt8 * 8 + t;
            const int r1 = r0 + 1;
            const float* vrow0 = conv_out + (size_t)(t0 + r0) * conv_dim + 2 * key_dim + (size_t)hv * DN_CHUNK_DIM;
            const float* vrow1 = conv_out + (size_t)(t0 + r1) * conv_dim + 2 * key_dim + (size_t)hv * DN_CHUNK_DIM;
            const float u00 = (r0 < p_len) ? (vrow0[v0_g] - s_gamma[r0] * ks_acc[nt8][0]) : 0.0f;
            const float u10 = (r1 < p_len) ? (vrow1[v0_g] - s_gamma[r1] * ks_acc[nt8][1]) : 0.0f;
            const float u01 = (r0 < p_len) ? (vrow0[v1_g] - s_gamma[r0] * ks_acc[nt8][2]) : 0.0f;
            const float u11 = (r1 < p_len) ? (vrow1[v1_g] - s_gamma[r1] * ks_acc[nt8][3]) : 0.0f;
            *reinterpret_cast<uint32_t*>(&UW_T_h[warp * 16 + g][nt8 * 8 + t]) = dn_pack_f32x2_half2(u00, u10);
            *reinterpret_cast<uint32_t*>(&UW_T_h[warp * 16 + g + 8][nt8 * 8 + t]) = dn_pack_f32x2_half2(u01, u11);
        }
        __syncwarp();

        float w_acc[2][4] = {{0}};
        {
            const uint32_t a_h[4] = {
                *reinterpret_cast<const uint32_t*>(&Tb_h[g][t]),
                *reinterpret_cast<const uint32_t*>(&Tb_h[g + 8][t]),
                *reinterpret_cast<const uint32_t*>(&Tb_h[g][t + 8]),
                *reinterpret_cast<const uint32_t*>(&Tb_h[g + 8][t + 8]),
            };
            #pragma unroll
            for (int nt8 = 0; nt8 < 2; ++nt8) {
                const int vr = warp * 16 + nt8 * 8 + g;
                const uint32_t b_h[2] = {
                    *reinterpret_cast<const uint32_t*>(&UW_T_h[vr][t]),
                    *reinterpret_cast<const uint32_t*>(&UW_T_h[vr][t + 8]),
                };
                dn_mma_m16n8k16(w_acc[nt8], a_h, b_h);
            }
        }
        __syncwarp();

        // Store W^T into UW_T_h (replaces U_T; consumed by both D@W and state update).
        #pragma unroll
        for (int nt8 = 0; nt8 < 2; ++nt8) {
            const int vc0 = warp * 16 + nt8 * 8 + t;
            const int vc1 = vc0 + 1;
            UW_T_h[vc0][g] = __float2half_rn(w_acc[nt8][0]);
            UW_T_h[vc1][g] = __float2half_rn(w_acc[nt8][1]);
            UW_T_h[vc0][g + 8] = __float2half_rn(w_acc[nt8][2]);
            UW_T_h[vc1][g + 8] = __float2half_rn(w_acc[nt8][3]);
        }
        __syncwarp();

        float o_acc[2][4] = {{0}};
        {
            const uint32_t a_h[4] = {
                *reinterpret_cast<const uint32_t*>(&D_h[g][t]),
                *reinterpret_cast<const uint32_t*>(&D_h[g + 8][t]),
                *reinterpret_cast<const uint32_t*>(&D_h[g][t + 8]),
                *reinterpret_cast<const uint32_t*>(&D_h[g + 8][t + 8]),
            };
            #pragma unroll
            for (int nt8 = 0; nt8 < 2; ++nt8) {
                const int vr = warp * 16 + nt8 * 8 + g;
                const uint32_t b_h[2] = {
                    *reinterpret_cast<const uint32_t*>(&UW_T_h[vr][t]),
                    *reinterpret_cast<const uint32_t*>(&UW_T_h[vr][t + 8]),
                };
                dn_mma_m16n8k16(o_acc[nt8], a_h, b_h);
            }
        }
        __syncthreads();

        // K_h is now dead; alias per-warp float[16][17] inside K_h (4352 B == 4352 B)
        // to add transposed gamma * QS to o_acc and emit coalesced output stores.
        float (*o_tmp)[16][17] = reinterpret_cast<float (*)[16][17]>(K_h);
        #pragma unroll
        for (int nt8 = 0; nt8 < 2; ++nt8) {
            o_tmp[warp][g][nt8 * 8 + t] = o_acc[nt8][0];
            o_tmp[warp][g][nt8 * 8 + t + 1] = o_acc[nt8][1];
            o_tmp[warp][g + 8][nt8 * 8 + t] = o_acc[nt8][2];
            o_tmp[warp][g + 8][nt8 * 8 + t + 1] = o_acc[nt8][3];
        }
        __syncwarp();
        #pragma unroll
        for (int nt8 = 0; nt8 < 2; ++nt8) {
            const int r0 = nt8 * 8 + t;
            const int r1 = r0 + 1;
            o_tmp[warp][r0][g] += s_gamma[r0] * qs_acc[nt8][0];
            o_tmp[warp][r1][g] += s_gamma[r1] * qs_acc[nt8][1];
            o_tmp[warp][r0][g + 8] += s_gamma[r0] * qs_acc[nt8][2];
            o_tmp[warp][r1][g + 8] += s_gamma[r1] * qs_acc[nt8][3];
        }
        __syncwarp();
        for (int c = lane; c < p_len * 16; c += 32) {
            const int r = c >> 4;
            const int vc = c & 15;
            out[(size_t)(t0 + r) * value_dim + (size_t)hv * DN_CHUNK_DIM + v_base + vc] =
                o_tmp[warp][r][vc] * scale;
        }

        // Update persistent state registers: S^T = piece_decay * S^T + W^T @ K_tail.
        const uint32_t wt_h[4] = {
            *reinterpret_cast<const uint32_t*>(&UW_T_h[warp * 16 + g][t]),
            *reinterpret_cast<const uint32_t*>(&UW_T_h[warp * 16 + g + 8][t]),
            *reinterpret_cast<const uint32_t*>(&UW_T_h[warp * 16 + g][t + 8]),
            *reinterpret_cast<const uint32_t*>(&UW_T_h[warp * 16 + g + 8][t + 8]),
        };
        #pragma unroll
        for (int kt16 = 0; kt16 < 8; ++kt16) {
            const int kA = 2 * kt16;
            const int kB = kA + 1;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                st_reg[kA][e] *= piece_decay;
                st_reg[kB][e] *= piece_decay;
            }
            const int r_row = t;
            const int r_row2 = t + 8;
            #pragma unroll
            for (int nt8 = 0; nt8 < 2; ++nt8) {
                const int k_col = kt16 * 16 + nt8 * 8 + g;
                const uint32_t bkt_h[2] = {
                    dn_pack_half2(Q_or_KT_h[r_row][k_col], Q_or_KT_h[r_row + 1][k_col]),
                    dn_pack_half2(Q_or_KT_h[r_row2][k_col], Q_or_KT_h[r_row2 + 1][k_col]),
                };
                float (&dst)[4] = (nt8 == 0) ? st_reg[kA] : st_reg[kB];
                dn_mma_m16n8k16(dst, wt_h, bkt_h);
            }
        }
        __syncthreads();
    }

    // Store final state st_reg[16][4] -> global state_h[128][64].
    for (int kt16 = 0; kt16 < 8; ++kt16) {
        const int v0 = warp * 16;
        s_tile[t][v0 + g] = st_reg[2 * kt16][0];
        s_tile[t + 1][v0 + g] = st_reg[2 * kt16][1];
        s_tile[t][v0 + g + 8] = st_reg[2 * kt16][2];
        s_tile[t + 1][v0 + g + 8] = st_reg[2 * kt16][3];
        s_tile[t + 8][v0 + g] = st_reg[2 * kt16 + 1][0];
        s_tile[t + 9][v0 + g] = st_reg[2 * kt16 + 1][1];
        s_tile[t + 8][v0 + g + 8] = st_reg[2 * kt16 + 1][2];
        s_tile[t + 9][v0 + g + 8] = st_reg[2 * kt16 + 1][3];
        __syncthreads();
        for (int c = tid; c < 16 * 16; c += 128) {
            const int kr = c >> 4;
            const int vc4 = (c & 15) * 4;
            *reinterpret_cast<float4*>(
                state_h + (size_t)(kt16 * 16 + kr) * DN_CHUNK_DIM + v_col0 + vc4) =
                make_float4(s_tile[kr][vc4 + 0], s_tile[kr][vc4 + 1],
                            s_tile[kr][vc4 + 2], s_tile[kr][vc4 + 3]);
        }
        __syncthreads();
    }
}

int mantleCudaDeltaNetPrefillChunked128F32(
    float* state,
    const float* conv_out,
    const float* a_log,
    const float* delta_a,
    const float* delta_b,
    const float* dt_bias,
    float* work_qkv,
    float* work_meta,
    float* out,
    float scale,
    int n,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int group_size,
    cudaStream_t stream
) {
    if (!state || !conv_out || !a_log || !delta_a || !delta_b || !dt_bias
        || !work_qkv || !work_meta || !out) {
        return cudaErrorInvalidValue;
    }
    if (n <= 0 || head_key_dim != 128 || head_value_dim != 128
        || n_value_heads <= 0 || n_key_heads <= 0 || group_size <= 0) {
        return cudaErrorInvalidValue;
    }
    const int n_pieces = (n + DN_CHUNK_PIECE - 1) / DN_CHUNK_PIECE;
    static bool carvedOut = false;
    if (!carvedOut) {
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(deltanet_chunk_prepare_128_kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(deltanet_chunk_scan_128_kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        carvedOut = true;
    }
    const int prep_heads = (group_size > 1) ? n_key_heads : n_value_heads;
    dim3 prep_grid((unsigned)n_pieces, (unsigned)prep_heads);
    deltanet_chunk_prepare_128_kernel<<<prep_grid, 128, 0, stream>>>(
        conv_out, a_log, delta_a, delta_b, dt_bias,
        reinterpret_cast<uint16_t*>(work_qkv), work_meta,
        n, n_value_heads, n_key_heads, group_size);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 scan_grid((unsigned)n_value_heads, 2u);
    deltanet_chunk_scan_128_kernel<<<scan_grid, 128, 0, stream>>>(
        state, conv_out, reinterpret_cast<const uint16_t*>(work_qkv), work_meta,
        out, scale, n, n_pieces, n_value_heads, n_key_heads, group_size);
    return cudaGetLastError();
}

} // extern "C"
