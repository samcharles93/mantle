#include <cuda_runtime.h>

extern "C" {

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
        float da = da_val + dt_b;
        float sp;
        if (da > 20.0f) {
            sp = da;
        } else if (da < -20.0f) {
            sp = expf(da);
        } else {
            sp = log1pf(expf(da));
        }
        s_scalars[0] = expf(-expf(a) * sp);
        s_scalars[1] = 1.0f / (1.0f + expf(-db_val));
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
