#include <cuda_runtime.h>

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

__global__ void deltanet_conv_silu_batch_kernel(
    const float* __restrict__ in,
    const float* __restrict__ conv_w,
    float* __restrict__ state,
    float* __restrict__ out,
    int n,
    int channels,
    int klen
) {
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t)channels) return;

    const float* kw = conv_w + c * (size_t)klen;
    if (n == 1 && klen == 4) {
        const size_t ch = (size_t)channels;
        const float xt = in[c];
        const float h0 = state[c];
        const float h1 = state[ch + c];
        const float h2 = state[2 * ch + c];
        float sum = kw[3] * xt + kw[0] * h0 + kw[1] * h1 + kw[2] * h2;
        state[c] = h1;
        state[ch + c] = h2;
        state[2 * ch + c] = xt;
        out[c] = sum / (1.0f + __expf(-sum));
        return;
    }
    if (klen <= 16) {
        float w[16];
        float h[15];
        for (int k = 0; k < klen; ++k) {
            w[k] = kw[k];
        }
        for (int k = 0; k < klen - 1; ++k) {
            h[k] = state[(size_t)k * (size_t)channels + c];
        }
        for (int t = 0; t < n; ++t) {
            float xt = in[(size_t)t * (size_t)channels + c];
            float sum = w[klen - 1] * xt;
            for (int k = 0; k < klen - 1; ++k) {
                sum += w[k] * h[k];
            }
            for (int k = 0; k < klen - 2; ++k) {
                h[k] = h[k + 1];
            }
            if (klen > 1) {
                h[klen - 2] = xt;
            }
            out[(size_t)t * (size_t)channels + c] = sum / (1.0f + __expf(-sum));
        }
        for (int k = 0; k < klen - 1; ++k) {
            state[(size_t)k * (size_t)channels + c] = h[k];
        }
    } else {
        for (int t = 0; t < n; ++t) {
            float xt = in[(size_t)t * (size_t)channels + c];
            float sum = kw[klen - 1] * xt;
            for (int k = 0; k < klen - 1; ++k) {
                sum += kw[k] * state[(size_t)k * (size_t)channels + c];
            }
            for (int k = 0; k < klen - 2; ++k) {
                state[(size_t)k * (size_t)channels + c] =
                    state[(size_t)(k + 1) * (size_t)channels + c];
            }
            state[(size_t)(klen - 2) * (size_t)channels + c] = xt;
            out[(size_t)t * (size_t)channels + c] = sum / (1.0f + __expf(-sum));
        }
    }
}

__global__ void deltanet_prefill_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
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
    const int tid = threadIdx.x;

    extern __shared__ float shmem[];
    float* q_sh = shmem;
    float* k_sh = q_sh + head_key_dim;
    float* delta = k_sh + head_key_dim;
    float* red_q = delta + head_value_dim;
    float* red_k = red_q + blockDim.x;
    float* s_scalars = red_k + blockDim.x;

    for (int t = 0; t < n; ++t) {
        const float* row = conv_out + (size_t)t * (size_t)conv_dim;
        const float* q_t = row + (size_t)hk * head_key_dim;
        const float* k_t = row + (size_t)key_dim + (size_t)hk * head_key_dim;
        const float* v_t = row + (size_t)(2 * key_dim) + (size_t)hv * head_value_dim;
        float* out_t = out + (size_t)t * (size_t)value_dim + (size_t)hv * head_value_dim;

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

        const size_t t_hv = (size_t)t * (size_t)n_value_heads + (size_t)hv;
        deltanet_step_device(
            state_h,
            q_sh,
            k_sh,
            v_t,
            a,
            delta_a[t_hv],
            delta_b[t_hv],
            dt_b,
            out_t,
            scale,
            delta,
            s_scalars,
            head_key_dim,
            head_value_dim);
        __syncthreads();
    }
}

template <int HKD, int WARPS>
__launch_bounds__(WARPS * 32, 8)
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

template <int HKD, int WARPS, int COL_SLICE = 32>
__global__ void deltanet_prefill_col_kernel(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ a_log,
    const float* __restrict__ delta_a,
    const float* __restrict__ delta_b,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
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
    }

    if (valid_v) {
        #pragma unroll
        for (int i = 0; i < K_PER_THREAD; ++i) {
            state_h[base_off + (size_t)i * stride] = s[i];
        }
    }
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
    if (head_key_dim == 16 || head_key_dim == 64 || head_key_dim == 128) {
        dim3 grid((unsigned)n_value_heads, (unsigned)((head_value_dim + 31) / 32));
        if (head_key_dim == 16) {
            deltanet_recurrent_col_kernel<16, 1><<<grid, 32, 0, stream>>>(
                state, q, k_buf, v, a_log, delta_a, delta_b, dt_bias, out, scale,
                head_value_dim, n_value_heads, group_size);
        } else if (head_key_dim == 64) {
            deltanet_recurrent_col_kernel<64, 4><<<grid, 128, 0, stream>>>(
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
    const int blockSize = 256;
    unsigned gridSize = (unsigned)(((size_t)channels + blockSize - 1) / blockSize);
    deltanet_conv_silu_batch_kernel<<<gridSize, blockSize, 0, stream>>>(
        in, conv_w, state, out, n, channels, klen);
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
    if (head_key_dim == 16 || head_key_dim == 64 || head_key_dim == 128) {
        if (head_key_dim == 128 && n == 1 && (head_value_dim & 7) == 0) {
            dim3 grid((unsigned)n_value_heads, (unsigned)(head_value_dim / 8));
            deltanet_prefill_col_kernel<128, 4, 8><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
            return cudaGetLastError();
        }
        dim3 grid((unsigned)n_value_heads, (unsigned)((head_value_dim + 31) / 32));
        if (head_key_dim == 16) {
            deltanet_prefill_col_kernel<16, 1><<<grid, 32, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
        } else if (head_key_dim == 64) {
            deltanet_prefill_col_kernel<64, 4><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
        } else {
            deltanet_prefill_col_kernel<128, 4><<<grid, 128, 0, stream>>>(
                state, conv_out, a_log, delta_a, delta_b, dt_bias, out, scale,
                n, head_value_dim, n_value_heads, n_key_heads, group_size);
        }
        return cudaGetLastError();
    }
    int blockSize = 128;
    if (head_value_dim >= 256 || head_key_dim >= 256) blockSize = 256;
    size_t shmemBytes =
        (size_t)(2 * head_key_dim + head_value_dim + 2 * blockSize + 4) * sizeof(float);
    deltanet_prefill_f32_kernel<<<n_value_heads, blockSize, shmemBytes, stream>>>(
        state, conv_out, a_log, delta_a, delta_b, dt_bias, out, scale,
        n, head_key_dim, head_value_dim, n_value_heads, n_key_heads, group_size);
    return cudaGetLastError();
}

} // extern "C"
