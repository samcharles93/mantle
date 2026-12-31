#include <cuda_runtime.h>
#include "quant_act.h"
#include "reduce_utils.cuh"

namespace {

__device__ __forceinline__ float ll_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float ll_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ll_silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void concat_3_rows_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    int n_rows,
    int a_cols,
    int b_cols,
    int c_cols
) {
    const int total_cols = a_cols + b_cols + c_cols;
    const size_t total = (size_t)n_rows * (size_t)total_cols;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t row = idx / (size_t)total_cols;
    const int col = (int)(idx - row * (size_t)total_cols);
    if (col < a_cols) {
        out[idx] = a[row * (size_t)a_cols + (size_t)col];
    } else if (col < a_cols + b_cols) {
        out[idx] = b[row * (size_t)b_cols + (size_t)(col - a_cols)];
    } else {
        out[idx] = c[row * (size_t)c_cols + (size_t)(col - a_cols - b_cols)];
    }
}

// Register-resident Gated DeltaProduct (GDP) recurrence tiled across value
// columns (`blockIdx.y`). Each block holds one `[HKD, 32]` tile of `state_h`
// in registers across all timesteps and Householder steps, with each warp
// owning `HKD / WARPS` key rows and each lane owning one value column.
// `qkv_order == 0` expects `[v_0..v_{M-1}, k_0..k_{M-1}, q]` (Vkq);
// `qkv_order != 0` expects `[q, k_0..k_{M-1}, v_0..v_{M-1}]` (Qkv).
template <int HKD, int WARPS, int MIN_BLOCKS = (WARPS >= 8) ? 4 : 8>
__launch_bounds__(WARPS * 32, MIN_BLOCKS)
__global__ void gdp_recurrent_col_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float scale,
    float l2_eps,
    float decay_lower_bound,
    int n,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int n_householder,
    int qkv_order,
    int head_major
) {
    static_assert(HKD % WARPS == 0, "HKD must be divisible by WARPS");
    static_assert(HKD / WARPS <= 32, "K_PER_WARP must fit in one warp");

    const int hv = (int)blockIdx.x;
    if (hv >= n_value_heads || n <= 0) return;
    const int group_size = n_value_heads / n_key_heads;
    const int hk = hv / group_size;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_idx = (int)blockIdx.y * 32 + lane;
    const bool valid_v = v_idx < head_value_dim;

    constexpr int K_PER_WARP = HKD / WARPS;
    const int k_start = warp * K_PER_WARP;

    const int key_dim = n_key_heads * HKD;
    const int value_dim = n_value_heads * head_value_dim;
    const int conv_dim = n_householder * value_dim + (n_householder + 1) * key_dim;
    const size_t v_base = qkv_order ? (size_t)(n_householder + 1) * (size_t)key_dim : 0;
    const size_t k_base = qkv_order ? (size_t)key_dim : (size_t)n_householder * (size_t)value_dim;
    const size_t q_base = qkv_order ? 0 : k_base + (size_t)n_householder * (size_t)key_dim;

    const size_t stride = (size_t)head_value_dim;
    const size_t kv_size = (size_t)HKD * stride;
    float* state_h = state + (size_t)hv * kv_size;
    const size_t base_off = (size_t)k_start * stride + (size_t)v_idx;

    const float a = a_log[hv];
    const float dt_b = dt_bias[hv];

    __shared__ float red_norm[WARPS];
    __shared__ float red_vec[WARPS][32];

    float s[K_PER_WARP];
#pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        s[i] = valid_v ? state_h[base_off + (size_t)i * stride] : 0.0f;
    }

    for (int t = 0; t < n; ++t) {
        const float* row = conv_out + (size_t)t * (size_t)conv_dim;
        float dec = 0.0f;
        if (lane == 0) {
            const float da = a_in[(size_t)t * (size_t)n_value_heads + (size_t)hv] + dt_b;
            const float log_dec = fmaxf(-expf(a) * ll_softplus(da), decay_lower_bound);
            dec = expf(log_dec);
        }
        dec = __shfl_sync(0xffffffffu, dec, 0);
#pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            s[i] *= dec;
        }

        for (int h = 0; h < n_householder; ++h) {
            const int ki = head_major ? (hk * n_householder + h) : (h * n_key_heads + hk);
            const int vi = head_major ? (hv * n_householder + h) : (h * n_value_heads + hv);
            const float* k_h = row + k_base + (size_t)ki * HKD;
            const float kv = (lane < K_PER_WARP) ? k_h[k_start + lane] : 0.0f;
            float k_sq = kv * kv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
            }
            float bet = 0.0f;
            if (lane == 0) {
                red_norm[warp] = k_sq;
                const size_t b_idx =
                    (size_t)t * (size_t)n_householder * (size_t)n_value_heads + (size_t)vi;
                bet = ll_sigmoid(b_in[b_idx]);
            }
            bet = __shfl_sync(0xffffffffu, bet, 0);
            __syncthreads();

            float total_k_sq = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                total_k_sq += red_norm[w];
            }
            const float k_norm_lane = kv * rsqrtf(total_k_sq + l2_eps);

            float kv_mem = 0.0f;
#pragma unroll
            for (int i = 0; i < K_PER_WARP; ++i) {
                const float k_val = __shfl_sync(0xffffffffu, k_norm_lane, i);
                kv_mem += s[i] * k_val;
            }
            red_vec[warp][lane] = kv_mem;
            __syncthreads();

            float total_kv = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                total_kv += red_vec[w][lane];
            }
            const float* v_h = row + v_base + (size_t)vi * stride;
            const float v_val = valid_v ? v_h[v_idx] : 0.0f;
            const float delta = bet * (v_val - total_kv);
#pragma unroll
            for (int i = 0; i < K_PER_WARP; ++i) {
                const float k_val = __shfl_sync(0xffffffffu, k_norm_lane, i);
                s[i] += k_val * delta;
            }
        }

        const float* q_t = row + q_base + (size_t)hk * HKD;
        const float qv = (lane < K_PER_WARP) ? q_t[k_start + lane] : 0.0f;
        float q_sq = qv * qv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
        }
        if (lane == 0) {
            red_norm[warp] = q_sq;
        }
        __syncthreads();

        float total_q_sq = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            total_q_sq += red_norm[w];
        }
        const float q_norm_lane = qv * rsqrtf(total_q_sq + l2_eps);

        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            const float q_val = __shfl_sync(0xffffffffu, q_norm_lane, i);
            sum += s[i] * q_val;
        }
        red_vec[warp][lane] = sum;
        __syncthreads();

        if (warp == 0 && valid_v) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                total += red_vec[w][lane];
            }
            float* out_t = out + (size_t)t * (size_t)value_dim + (size_t)hv * stride;
            out_t[v_idx] = total * scale;
        }
    }

    if (valid_v) {
#pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            state_h[base_off + (size_t)i * stride] = s[i];
        }
    }
}

__global__ void gdp_recurrent_generic_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float scale,
    float l2_eps,
    float decay_lower_bound,
    int n,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int n_householder,
    int qkv_order,
    int head_major
) {
    const int hv = (int)blockIdx.x;
    if (hv >= n_value_heads || n <= 0) return;
    const int group_size = n_value_heads / n_key_heads;
    const int hk = hv / group_size;

    const int tid = (int)threadIdx.x;
    const int key_dim = n_key_heads * head_key_dim;
    const int value_dim = n_value_heads * head_value_dim;
    const int conv_dim = n_householder * value_dim + (n_householder + 1) * key_dim;
    const size_t v_base = qkv_order ? (size_t)(n_householder + 1) * (size_t)key_dim : 0;
    const size_t k_base = qkv_order ? (size_t)key_dim : (size_t)n_householder * (size_t)value_dim;
    const size_t q_base = qkv_order ? 0 : k_base + (size_t)n_householder * (size_t)key_dim;
    const size_t kv_size = (size_t)head_key_dim * (size_t)head_value_dim;
    float* state_h = state + (size_t)hv * kv_size;

    const float a = a_log[hv];
    const float dt_b = dt_bias[hv];

    extern __shared__ float shmem[];
    float* qk_sh = shmem;
    float* delta = qk_sh + head_key_dim;
    float* red = delta + head_value_dim;
    float* s_scalars = red + blockDim.x;

    for (int t = 0; t < n; ++t) {
        const float* row = conv_out + (size_t)t * (size_t)conv_dim;
        if (tid == 0) {
            const float da = a_in[(size_t)t * (size_t)n_value_heads + (size_t)hv] + dt_b;
            const float log_dec = fmaxf(-expf(a) * ll_softplus(da), decay_lower_bound);
            s_scalars[0] = expf(log_dec);
        }
        __syncthreads();
        const float dec = s_scalars[0];
        for (size_t idx = (size_t)tid; idx < kv_size; idx += blockDim.x) {
            state_h[idx] *= dec;
        }
        __syncthreads();

        for (int h = 0; h < n_householder; ++h) {
            const int ki = head_major ? (hk * n_householder + h) : (h * n_key_heads + hk);
            const int vi = head_major ? (hv * n_householder + h) : (h * n_value_heads + hv);
            const float* k_h = row + k_base + (size_t)ki * (size_t)head_key_dim;
            float sq = 0.0f;
            for (int i = tid; i < head_key_dim; i += blockDim.x) {
                const float kv = k_h[i];
                qk_sh[i] = kv;
                sq += kv * kv;
            }
            red[tid] = sq;
            __syncthreads();
            for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    red[tid] += red[tid + stride];
                }
                __syncthreads();
            }
            if (tid == 0) {
                s_scalars[0] = rsqrtf(red[0] + l2_eps);
                const size_t b_idx =
                    (size_t)t * (size_t)n_householder * (size_t)n_value_heads + (size_t)vi;
                s_scalars[1] = ll_sigmoid(b_in[b_idx]);
            }
            __syncthreads();
            const float inv_k = s_scalars[0];
            const float bet = s_scalars[1];
            for (int i = tid; i < head_key_dim; i += blockDim.x) {
                qk_sh[i] *= inv_k;
            }
            __syncthreads();

            const float* v_h = row + v_base + (size_t)vi * (size_t)head_value_dim;
            for (int v_idx = tid; v_idx < head_value_dim; v_idx += blockDim.x) {
                float pred = 0.0f;
                for (int kk = 0; kk < head_key_dim; ++kk) {
                    pred += state_h[(size_t)kk * (size_t)head_value_dim + (size_t)v_idx] * qk_sh[kk];
                }
                delta[v_idx] = (v_h[v_idx] - pred) * bet;
            }
            __syncthreads();

            for (size_t idx = (size_t)tid; idx < kv_size; idx += blockDim.x) {
                const size_t kk = idx / (size_t)head_value_dim;
                const size_t v_idx = idx - kk * (size_t)head_value_dim;
                state_h[idx] += qk_sh[kk] * delta[v_idx];
            }
            __syncthreads();
        }

        const float* q_t = row + q_base + (size_t)hk * (size_t)head_key_dim;
        float q_sq = 0.0f;
        for (int i = tid; i < head_key_dim; i += blockDim.x) {
            const float qv = q_t[i];
            qk_sh[i] = qv;
            q_sq += qv * qv;
        }
        red[tid] = q_sq;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                red[tid] += red[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_scalars[0] = rsqrtf(red[0] + l2_eps);
        }
        __syncthreads();
        const float inv_q = s_scalars[0];
        for (int i = tid; i < head_key_dim; i += blockDim.x) {
            qk_sh[i] *= inv_q;
        }
        __syncthreads();

        float* out_t = out + (size_t)t * (size_t)value_dim + (size_t)hv * (size_t)head_value_dim;
        for (int v_idx = tid; v_idx < head_value_dim; v_idx += blockDim.x) {
            float sum = 0.0f;
            for (int kk = 0; kk < head_key_dim; ++kk) {
                sum += state_h[(size_t)kk * (size_t)head_value_dim + (size_t)v_idx] * qk_sh[kk];
            }
            out_t[v_idx] = sum * scale;
        }
        __syncthreads();
    }
}

// Group RMSNorm with per-channel weights `[n_groups * group_size]`, SiLU gate,
// configurable `NormBeforeGate`, and optional fused int8 block quantization
// when `group_size % 32 == 0`.
template <bool NormBeforeGate>
__global__ void group_rmsnorm_gated_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ o,
    const float* __restrict__ z,
    const float* __restrict__ weight,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    float eps,
    int group_size,
    int n_groups
) {
    const int g = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const size_t value_dim = (size_t)n_groups * (size_t)group_size;
    const size_t group_off = (size_t)g * (size_t)group_size;
    const size_t base_off = (size_t)r * value_dim + group_off;

    const float* o_g = o + base_off;
    const float* z_g = z + base_off;
    const float* w_g = weight + group_off;
    float* out_g = (out != nullptr) ? (out + base_off) : nullptr;

    __shared__ float warp_smem[32];
    __shared__ float inv_rms;
    const int tid = (int)threadIdx.x;

    float sum_sq = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float u = NormBeforeGate ? o_g[i] : (o_g[i] * ll_silu(z_g[i]));
        sum_sq += u * u;
    }
    const float total = mantle_block_sum_f32(sum_sq, warp_smem);
    if (tid == 0) {
        inv_rms = rsqrtf(total / (float)group_size + eps);
    }
    __syncthreads();

    const float sc = inv_rms;
    for (int base = 0; base < group_size; base += blockDim.x) {
        const int i = base + tid;
        const int valid = i < group_size;
        float val = 0.0f;
        if (valid) {
            if constexpr (NormBeforeGate) {
                val = (o_g[i] * sc * w_g[i]) * ll_silu(z_g[i]);
            } else {
                val = (o_g[i] * ll_silu(z_g[i])) * sc * w_g[i];
            }
            if (out_g != nullptr) {
                out_g[i] = val;
            }
        }
        if (xq != nullptr) {
            const int warp_base = base + (tid & ~31);
            if (warp_base < group_size) {
                mantle_quantize_block_32(
                    val, valid, tid & 31, xq, xs, (int)((base_off + (size_t)warp_base) >> 5));
            }
        }
    }
}

__global__ void relu2_quant_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ input,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int n_elems
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int valid = idx < (size_t)n_elems;
    float val = 0.0f;
    if (valid) {
        const float v = input[idx];
        val = (v > 0.0f) ? (v * v) : 0.0f;
        if (out != nullptr) {
            out[idx] = val;
        }
    }
    if (xq != nullptr) {
        const size_t blk = idx >> 5;
        if (blk * 32 < (size_t)n_elems) {
            mantle_quantize_block_32(val, valid, threadIdx.x & 31, xq, xs, (int)blk);
        }
    }
}

template <bool HasResAdd, bool HasResGate>
__global__ void rmsnorm_film_f32_kernel(
    float* __restrict__ out,
    float* __restrict__ x,
    const float* __restrict__ residual_add,
    const float* __restrict__ residual_gate,
    const float* __restrict__ norm_w,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    const float* __restrict__ input_mix,
    const float* __restrict__ input_h,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    float eps,
    int hidden
) {
    const int r = (int)blockIdx.x;
    const size_t row_off = (size_t)r * (size_t)hidden;
    float* x_r = x + row_off;
    const float* res_r = HasResAdd ? (residual_add + row_off) : nullptr;
    float* out_r = out + row_off;
    const float* ih_r = (input_h != nullptr) ? (input_h + row_off) : nullptr;

    __shared__ float warp_smem[32];
    __shared__ float inv_rms;
    const int tid = (int)threadIdx.x;

    // Cache up to 8 elements per thread in registers (covers hidden <= 4096 at
    // block = 512 and hidden <= 2048 at block = 256) so pass 2 avoids re-reading x.
    float regs[8];
    const bool use_regs = (hidden <= blockDim.x * 8);

    float sum_sq = 0.0f;
    if (use_regs) {
        int k = 0;
        for (int i = tid; i < hidden; i += blockDim.x, ++k) {
            float v = x_r[i];
            if constexpr (HasResAdd) {
                const float ra = res_r[i];
                v += HasResGate ? (residual_gate[i] * ra) : ra;
                x_r[i] = v;
            }
            regs[k & 7] = v;
            sum_sq += v * v;
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            float v = x_r[i];
            if constexpr (HasResAdd) {
                const float ra = res_r[i];
                v += HasResGate ? (residual_gate[i] * ra) : ra;
                x_r[i] = v;
            }
            sum_sq += v * v;
        }
    }
    const float total = mantle_block_sum_f32(sum_sq, warp_smem);
    if (tid == 0) {
        inv_rms = rsqrtf(total / (float)hidden + eps);
    }
    __syncthreads();

    const float sc = inv_rms;
    int k = 0;
    for (int base = 0; base < hidden; base += blockDim.x, ++k) {
        const int i = base + tid;
        const int valid = i < hidden;
        float y = 0.0f;
        if (valid) {
            const float v = use_regs ? regs[k & 7] : x_r[i];
            y = v * sc * norm_w[i];
            if (scale != nullptr) {
                y = scale[i] * y + shift[i];
            }
            if (input_mix != nullptr && ih_r != nullptr) {
                y += input_mix[i] * ih_r[i];
            }
            out_r[i] = y;
        }
        if (xq != nullptr) {
            const int warp_base = base + (tid & ~31);
            if (warp_base < hidden) {
                mantle_quantize_block_32(
                    y, valid, tid & 31, xq, xs, (int)((row_off + (size_t)warp_base) >> 5));
            }
        }
    }
}

// Fuses loop-conditioning adapter epilogue for CachedInt8 `up_proj` (`rank <= 256`,
// `rank % 32 == 0`):
//   1. `mid[k] = adapter_mid[k] * adapter_gate[k]`, quantized in SMEM into `(s_q, s_s)`.
//   2. `y[row] += dot_dp4a(up_proj[row], s_q, s_s)` (32 rows per block, 4 threads/row).
//   3. Optional inline block-32 int8 quantization of updated `y` into `(xq, xs)`.
__global__ void adapter_up_add_quant_q8_dp4a_kernel(
    float* __restrict__ y,
    const float* __restrict__ adapter_mid,
    const float* __restrict__ adapter_gate,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_s,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int hidden,
    int rank
) {
    alignas(16) __shared__ int8_t s_q[256];
    __shared__ float s_s[8];
    __shared__ float s_out[32];

    const int tid = (int)threadIdx.x;
    const int bpr = rank >> 5;
    for (int base = 0; base < rank; base += blockDim.x) {
        const int k = base + tid;
        const int valid = k < rank;
        const float v = valid ? (adapter_mid[k] * adapter_gate[k]) : 0.0f;
        const int warp_base = base + (tid & ~31);
        if (warp_base < rank) {
            mantle_quantize_block_32(v, valid, tid & 31, s_q, s_s, warp_base >> 5);
        }
    }
    __syncthreads();

    const int row_in_blk = tid >> 2;  // 0..31
    const int sub = tid & 3;          // 0..3
    const int row = (int)blockIdx.x * 32 + row_in_blk;

    float acc = 0.0f;
    if (row < hidden) {
        const int8_t* wrow = w_q + (size_t)row * (size_t)rank;
        const float* srow = w_s + (size_t)row * (size_t)bpr;
        for (int blk = sub; blk < bpr; blk += 4) {
            const int4 w0 = __ldg(reinterpret_cast<const int4*>(wrow + blk * 32));
            const int4 w1 = __ldg(reinterpret_cast<const int4*>(wrow + blk * 32 + 16));
            const int4 q0 = *reinterpret_cast<const int4*>(s_q + blk * 32);
            const int4 q1 = *reinterpret_cast<const int4*>(s_q + blk * 32 + 16);
            int dot = 0;
            dot = __dp4a(w0.x, q0.x, dot);
            dot = __dp4a(w0.y, q0.y, dot);
            dot = __dp4a(w0.z, q0.z, dot);
            dot = __dp4a(w0.w, q0.w, dot);
            dot = __dp4a(w1.x, q1.x, dot);
            dot = __dp4a(w1.y, q1.y, dot);
            dot = __dp4a(w1.z, q1.z, dot);
            dot = __dp4a(w1.w, q1.w, dot);
            acc = fmaf(__ldg(srow + blk) * s_s[blk], (float)dot, acc);
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (sub == 0 && row < hidden) {
        const float out_val = y[row] + acc;
        y[row] = out_val;
        s_out[row_in_blk] = out_val;
    }
    __syncthreads();

    if (xq != nullptr && tid < 32) {
        const int out_row = (int)blockIdx.x * 32 + tid;
        const int valid = out_row < hidden;
        const float val = valid ? s_out[tid] : 0.0f;
        mantle_quantize_block_32(val, valid, tid, xq, xs, (int)blockIdx.x);
    }
}

__global__ void mul_broadcast_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ vec,
    int n_rows,
    int cols
) {
    const size_t total = (size_t)n_rows * (size_t)cols;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (int)(idx % (size_t)cols);
    x[idx] *= vec[c];
}

__global__ void gated_residual_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ gate,
    int n_rows,
    int cols
) {
    const size_t total = (size_t)n_rows * (size_t)cols;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (int)(idx % (size_t)cols);
    x[idx] += gate[c] * branch[idx];
}

__global__ void add2_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int n_elems
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)n_elems) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void loop_state_update_exit_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ proj_out,
    const float* __restrict__ proj_bias,
    const float* __restrict__ base_alpha_sp,
    const float* __restrict__ exit_gate,
    int n_rows,
    int hidden
) {
    const size_t total = (size_t)n_rows * (size_t)hidden;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (int)(idx % (size_t)hidden);
    const float beta_s = ll_sigmoid(proj_out[idx] + proj_bias[c]) * base_alpha_sp[c];
    const float st = state[idx];
    const float new_st = st + beta_s * (x[idx] - st);
    state[idx] = st + exit_gate[c] * (new_st - st);
}

} // namespace

extern "C" {

int mantleCudaConcat3RowsF32(
    float* out,
    const float* a,
    const float* b,
    const float* c,
    int n_rows,
    int a_cols,
    int b_cols,
    int c_cols,
    cudaStream_t stream
) {
    if (!out || !a || !b || !c || n_rows <= 0 || a_cols <= 0 || b_cols <= 0 || c_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)n_rows * (size_t)(a_cols + b_cols + c_cols);
    const int block = 256;
    const size_t grid = (total + block - 1) / block;
    concat_3_rows_f32_kernel<<<grid, block, 0, stream>>>(
        out, a, b, c, n_rows, a_cols, b_cols, c_cols);
    return cudaGetLastError();
}

int mantleCudaGdpRecurrentF32(
    float* state,
    const float* conv_out,
    const float* a_log,
    const float* a_in,
    const float* b_in,
    const float* dt_bias,
    float* out,
    float scale,
    float l2_eps,
    float decay_lower_bound,
    int n,
    int head_key_dim,
    int head_value_dim,
    int n_value_heads,
    int n_key_heads,
    int n_householder,
    int qkv_order,
    int head_major,
    cudaStream_t stream
) {
    if (!state || !conv_out || !a_log || !a_in || !b_in || !dt_bias || !out) {
        return cudaErrorInvalidValue;
    }
    if (n <= 0 || head_key_dim <= 0 || head_value_dim <= 0 || n_value_heads <= 0
        || n_key_heads <= 0 || n_householder <= 0 || (n_value_heads % n_key_heads) != 0) {
        return cudaErrorInvalidValue;
    }
    if (head_key_dim == 32 || head_key_dim == 64 || head_key_dim == 128) {
        dim3 grid((unsigned)n_value_heads, (unsigned)((head_value_dim + 31) / 32));
        if (head_key_dim == 32) {
            gdp_recurrent_col_kernel<32, 2><<<grid, 64, 0, stream>>>(
                state, conv_out, a_log, a_in, b_in, dt_bias, out, scale, l2_eps,
                decay_lower_bound, n, head_value_dim, n_value_heads, n_key_heads,
                n_householder, qkv_order, head_major);
        } else if (head_key_dim == 64) {
            gdp_recurrent_col_kernel<64, 4><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, a_in, b_in, dt_bias, out, scale, l2_eps,
                decay_lower_bound, n, head_value_dim, n_value_heads, n_key_heads,
                n_householder, qkv_order, head_major);
        } else {
            gdp_recurrent_col_kernel<128, 8><<<grid, 256, 0, stream>>>(
                state, conv_out, a_log, a_in, b_in, dt_bias, out, scale, l2_eps,
                decay_lower_bound, n, head_value_dim, n_value_heads, n_key_heads,
                n_householder, qkv_order, head_major);
        }
        return cudaGetLastError();
    }
    int block = 128;
    if (head_key_dim <= 32 && head_value_dim <= 32) block = 64;
    const size_t shmem = ((size_t)head_key_dim + (size_t)head_value_dim + (size_t)block + 2)
        * sizeof(float);
    gdp_recurrent_generic_f32_kernel<<<n_value_heads, block, shmem, stream>>>(
        state, conv_out, a_log, a_in, b_in, dt_bias, out, scale, l2_eps, decay_lower_bound, n,
        head_key_dim, head_value_dim, n_value_heads, n_key_heads, n_householder, qkv_order,
        head_major);
    return cudaGetLastError();
}

int mantleCudaGroupRmsNormGatedF32(
    float* out,
    const float* o,
    const float* z,
    const float* weight,
    int8_t* xq,
    float* xs,
    float eps,
    int group_size,
    int n_groups,
    int n_rows,
    int norm_before_gate,
    cudaStream_t stream
) {
    if (!o || !z || !weight || group_size <= 0 || n_groups <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!out && !xq) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || (group_size % 32) != 0)) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (group_size < 256) block = 128;
    if (group_size < 128) block = 64;
    dim3 grid(n_groups, n_rows);
    if (norm_before_gate) {
        group_rmsnorm_gated_f32_kernel<true><<<grid, block, 0, stream>>>(
            out, o, z, weight, xq, xs, eps, group_size, n_groups);
    } else {
        group_rmsnorm_gated_f32_kernel<false><<<grid, block, 0, stream>>>(
            out, o, z, weight, xq, xs, eps, group_size, n_groups);
    }
    return cudaGetLastError();
}

int mantleCudaRelu2QuantF32(
    float* out,
    const float* input,
    int8_t* xq,
    float* xs,
    int n_elems,
    cudaStream_t stream
) {
    if (!input || n_elems <= 0 || (!out && !xq)) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || (n_elems % 32) != 0)) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const size_t grid = ((size_t)n_elems + block - 1) / block;
    relu2_quant_f32_kernel<<<grid, block, 0, stream>>>(out, input, xq, xs, n_elems);
    return cudaGetLastError();
}

int mantleCudaGatedResidualRmsNormFilmQuantF32(
    float* out,
    float* x,
    const float* residual_add,
    const float* residual_gate,
    const float* norm_w,
    const float* scale,
    const float* shift,
    const float* input_mix,
    const float* input_h,
    int8_t* xq,
    float* xs,
    float eps,
    int n_rows,
    int hidden,
    cudaStream_t stream
) {
    if (!out || !x || !norm_w || n_rows <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!residual_add && residual_gate) {
        return cudaErrorInvalidValue;
    }
    if ((scale == nullptr) != (shift == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if ((input_mix == nullptr) != (input_h == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || (hidden & 31) != 0)) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden >= 2048) block = 512;
    else if (hidden < 128) block = 64;
    else if (hidden < 256) block = 128;
    if (!residual_add) {
        rmsnorm_film_f32_kernel<false, false><<<n_rows, block, 0, stream>>>(
            out, x, nullptr, nullptr, norm_w, scale, shift, input_mix, input_h, xq, xs, eps, hidden);
    } else if (!residual_gate) {
        rmsnorm_film_f32_kernel<true, false><<<n_rows, block, 0, stream>>>(
            out, x, residual_add, nullptr, norm_w, scale, shift, input_mix, input_h, xq, xs, eps, hidden);
    } else {
        rmsnorm_film_f32_kernel<true, true><<<n_rows, block, 0, stream>>>(
            out, x, residual_add, residual_gate, norm_w, scale, shift, input_mix, input_h, xq, xs, eps, hidden);
    }
    return cudaGetLastError();
}

int mantleCudaRmsNormFilmQuantF32(
    float* out,
    const float* x,
    const float* norm_w,
    const float* scale,
    const float* shift,
    const float* input_mix,
    const float* input_h,
    int8_t* xq,
    float* xs,
    float eps,
    int n_rows,
    int hidden,
    cudaStream_t stream
) {
    return mantleCudaGatedResidualRmsNormFilmQuantF32(
        out, const_cast<float*>(x), nullptr, nullptr, norm_w, scale, shift, input_mix, input_h,
        xq, xs, eps, n_rows, hidden, stream);
}

int mantleCudaRmsNormFilmF32(
    float* out,
    const float* x,
    const float* norm_w,
    const float* scale,
    const float* shift,
    const float* input_mix,
    const float* input_h,
    float eps,
    int n_rows,
    int hidden,
    cudaStream_t stream
) {
    return mantleCudaRmsNormFilmQuantF32(
        out, x, norm_w, scale, shift, input_mix, input_h, nullptr, nullptr, eps, n_rows, hidden,
        stream);
}

int mantleCudaAdapterUpAddQuantQ8Dp4aF32(
    float* y,
    const float* adapter_mid,
    const float* adapter_gate,
    const int8_t* w_q,
    const float* w_s,
    int8_t* xq,
    float* xs,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!y || !adapter_mid || !adapter_gate || !w_q || !w_s || hidden <= 0 || rank <= 0
        || rank > 256 || (rank & 31) != 0) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || (hidden & 31) != 0)) {
        return cudaErrorInvalidValue;
    }
    const unsigned grid = (unsigned)((hidden + 31) / 32);
    adapter_up_add_quant_q8_dp4a_kernel<<<grid, 128, 0, stream>>>(
        y, adapter_mid, adapter_gate, w_q, w_s, xq, xs, hidden, rank);
    return cudaGetLastError();
}

int mantleCudaMulBroadcastF32(
    float* x,
    const float* vec,
    int n_rows,
    int cols,
    cudaStream_t stream
) {
    if (!x || !vec || n_rows <= 0 || cols <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)n_rows * (size_t)cols;
    const int block = 256;
    const size_t grid = (total + block - 1) / block;
    mul_broadcast_f32_kernel<<<grid, block, 0, stream>>>(x, vec, n_rows, cols);
    return cudaGetLastError();
}

int mantleCudaGatedResidualF32(
    float* x,
    const float* branch,
    const float* gate,
    int n_rows,
    int cols,
    cudaStream_t stream
) {
    if (!x || !branch || !gate) {
        return cudaErrorInvalidValue;
    }
    return mantle_launch_2d_f32(
        gated_residual_f32_kernel, n_rows, cols, stream, x, branch, gate);
}

int mantleCudaAdd2F32(
    float* out,
    const float* a,
    const float* b,
    int n_elems,
    cudaStream_t stream
) {
    if (!out || !a || !b || n_elems <= 0) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const size_t grid = ((size_t)n_elems + block - 1) / block;
    add2_f32_kernel<<<grid, block, 0, stream>>>(out, a, b, n_elems);
    return cudaGetLastError();
}

int mantleCudaLoopStateUpdateExitF32(
    float* state,
    const float* x,
    const float* proj_out,
    const float* proj_bias,
    const float* base_alpha_sp,
    const float* exit_gate,
    int n_rows,
    int hidden,
    cudaStream_t stream
) {
    if (!state || !x || !proj_out || !proj_bias || !base_alpha_sp || !exit_gate
        || n_rows <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)n_rows * (size_t)hidden;
    const int block = 256;
    const size_t grid = (total + block - 1) / block;
    loop_state_update_exit_f32_kernel<<<grid, block, 0, stream>>>(
        state, x, proj_out, proj_bias, base_alpha_sp, exit_gate, n_rows, hidden);
    return cudaGetLastError();
}

} // extern "C"
