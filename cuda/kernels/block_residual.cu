#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float block_reduce_sum(float val, float* shmem) {
    int tid = threadIdx.x;
    shmem[tid] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shmem[tid] += shmem[tid + s];
        }
        __syncthreads();
    }
    return shmem[0];
}

int head_block_size(int head_dim) {
    int b = 256;
    if (head_dim < 256) b = 128;
    if (head_dim < 128) b = 64;
    if (head_dim < 64) b = 32;
    return b;
}

// Block-attention residual over [stack; cur] for up to MAX_ROWS rows and
// MAX_QUERIES queries. Each row is unweighted-RMS-normalised with `eps`,
// each query scores the normalised rows at 1/sqrt(hidden), softmaxes over
// rows, and mixes the normalised rows into its output.
template <int MAX_ROWS, int MAX_QUERIES>
__global__ void block_residual_multi_f32_kernel(
    const float* __restrict__ stack,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    float* __restrict__ outs,
    float eps,
    int rows,
    int n_queries,
    int hidden,
    int64_t stack_row_stride,
    int64_t out_query_stride
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float shmem[256];
    __shared__ float inv_rms[MAX_ROWS];
    __shared__ float weights[MAX_QUERIES][MAX_ROWS];

    const float* cur_t = cur + (int64_t)t * hidden;

    for (int r = 0; r < rows; ++r) {
        const float* row_ptr = (r < rows - 1)
            ? (stack + (int64_t)r * stack_row_stride + (int64_t)t * hidden)
            : cur_t;
        float sum_sq = 0.0f;
        for (int i = tid; i < hidden; i += blockDim.x) {
            float v = row_ptr[i];
            sum_sq += v * v;
        }
        float total = block_reduce_sum(sum_sq, shmem);
        if (tid == 0) {
            inv_rms[r] = rsqrtf(total / (float)hidden + eps);
        }
        __syncthreads();
    }

    const float scale = rsqrtf((float)hidden);
    for (int q = 0; q < n_queries; ++q) {
        const float* q_ptr = queries + (int64_t)q * hidden;
        for (int r = 0; r < rows; ++r) {
            const float* row_ptr = (r < rows - 1)
                ? (stack + (int64_t)r * stack_row_stride + (int64_t)t * hidden)
                : cur_t;
            float dot = 0.0f;
            for (int i = tid; i < hidden; i += blockDim.x) {
                dot += (row_ptr[i] * inv_rms[r]) * q_ptr[i];
            }
            float total_dot = block_reduce_sum(dot, shmem);
            if (tid == 0) {
                weights[q][r] = total_dot * scale;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float mx = weights[q][0];
            for (int r = 1; r < rows; ++r) {
                mx = fmaxf(mx, weights[q][r]);
            }
            float sum = 0.0f;
            for (int r = 0; r < rows; ++r) {
                float e = expf(weights[q][r] - mx);
                weights[q][r] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (int r = 0; r < rows; ++r) {
                weights[q][r] *= inv;
            }
        }
        __syncthreads();

        float* out_qt = outs + (int64_t)q * out_query_stride + (int64_t)t * hidden;
        for (int i = tid; i < hidden; i += blockDim.x) {
            float acc = 0.0f;
            for (int r = 0; r < rows; ++r) {
                const float* row_ptr = (r < rows - 1)
                    ? (stack + (int64_t)r * stack_row_stride + (int64_t)t * hidden)
                    : cur_t;
                acc += weights[q][r] * (row_ptr[i] * inv_rms[r]);
            }
            out_qt[i] = acc;
        }
        __syncthreads();
    }
}

// Per-head L2 clip with optional per-element learned scale:
//   v = scale ? src * scale : src
//   dst = v * min(threshold / (|v|_2 + 1e-6), 1.0)
__global__ void l2_clip_headwise_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ scale,
    int head_dim,
    int heads_per_token,
    int total_heads,
    float threshold
) {
    int h = blockIdx.x;
    if (h >= total_heads) return;
    int tid = threadIdx.x;

    __shared__ float shmem[256];
    const float* s_h = src + (int64_t)h * head_dim;
    float* d_h = dst + (int64_t)h * head_dim;
    const float* sc_h = scale ? (scale + (int64_t)(h % heads_per_token) * head_dim) : nullptr;

    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = sc_h ? (s_h[i] * sc_h[i]) : s_h[i];
        sum_sq += v * v;
    }
    float total = block_reduce_sum(sum_sq, shmem);
    __shared__ float factor;
    if (tid == 0) {
        float norm = sqrtf(total);
        factor = fminf(threshold / (norm + 1e-6f), 1.0f);
    }
    __syncthreads();

    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = sc_h ? (s_h[i] * sc_h[i]) : s_h[i];
        d_h[i] = v * factor;
    }
}

// Per-position log scaling:
//   dst[t, i] = src[t, i] * (1 + alpha * ln(max((start_pos + t + 1) / floor_pos, 1))).
__global__ void log_scale_positions_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int width,
    int n_tokens,
    int start_pos,
    float alpha,
    int floor_pos
) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int pos = start_pos + t;
    float ratio = fmaxf((float)(pos + 1) / (float)floor_pos, 1.0f);
    float scale = 1.0f + alpha * logf(ratio);

    const float* s_row = src + (int64_t)t * width;
    float* d_row = dst + (int64_t)t * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        d_row[i] = s_row[i] * scale;
    }
}

// Unweighted per-head RMS norm: dst[h, i] = src[h, i] * rsqrt(mean(src[h]^2) + eps).
__global__ void rms0_headwise_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float eps,
    int head_dim,
    int n_heads
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;

    __shared__ float shmem[256];
    const float* s_h = src + (int64_t)h * head_dim;
    float* d_h = dst + (int64_t)h * head_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = s_h[i];
        sum_sq += v * v;
    }
    float total = block_reduce_sum(sum_sq, shmem);
    __shared__ float inv_rms;
    if (tid == 0) {
        inv_rms = rsqrtf(total / (float)head_dim + eps);
    }
    __syncthreads();

    for (int i = tid; i < head_dim; i += blockDim.x) {
        d_h[i] = s_h[i] * inv_rms;
    }
}

// dst[i] = (1 - tanh(forget[i])) * hidden[i] + tanh(gain[i]) * message[i].
__global__ void tanh_gated_blend_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ hidden,
    const float* __restrict__ message,
    const float* __restrict__ forget,
    const float* __restrict__ gain,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = (1.0f - tanhf(forget[i])) * hidden[i] + tanhf(gain[i]) * message[i];
    }
}

// dst[i] *= 1 / (1 + exp(-gate[i])).
__global__ void mul_sigmoid_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ gate,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
}

} // namespace

extern "C" {

int mantleCudaBlockResidualMultiF32(
    const float* stack,
    const float* cur,
    const float* queries,
    float* outs,
    float eps,
    int rows,
    int n_queries,
    int n_tokens,
    int hidden,
    int64_t stack_row_stride,
    int64_t out_query_stride,
    cudaStream_t stream
) {
    if (!cur || !queries || !outs || rows <= 0 || rows > 16 || n_queries <= 0 || n_queries > 4 ||
        n_tokens <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    if (rows > 1 && !stack) {
        return cudaErrorInvalidValue;
    }
    block_residual_multi_f32_kernel<16, 4><<<n_tokens, 256, 0, stream>>>(
        stack, cur, queries, outs, eps, rows, n_queries, hidden, stack_row_stride, out_query_stride);
    return cudaGetLastError();
}

int mantleCudaL2ClipHeadwiseF32(
    float* dst,
    const float* src,
    const float* scale,
    int head_dim,
    int heads_per_token,
    int total_heads,
    float threshold,
    cudaStream_t stream
) {
    if (!dst || !src || head_dim <= 0 || heads_per_token <= 0 || total_heads <= 0) {
        return cudaErrorInvalidValue;
    }
    l2_clip_headwise_f32_kernel<<<total_heads, head_block_size(head_dim), 0, stream>>>(
        dst, src, scale, head_dim, heads_per_token, total_heads, threshold);
    return cudaGetLastError();
}

int mantleCudaLogScalePositionsF32(
    float* dst,
    const float* src,
    int width,
    int n_tokens,
    int start_pos,
    float alpha,
    int floor_pos,
    cudaStream_t stream
) {
    if (!dst || !src || width <= 0 || n_tokens <= 0 || floor_pos <= 0) {
        return cudaErrorInvalidValue;
    }
    log_scale_positions_f32_kernel<<<n_tokens, 256, 0, stream>>>(
        dst, src, width, n_tokens, start_pos, alpha, floor_pos);
    return cudaGetLastError();
}

int mantleCudaRMS0HeadwiseF32(
    float* dst,
    const float* src,
    float eps,
    int head_dim,
    int n_heads,
    cudaStream_t stream
) {
    if (!dst || !src || head_dim <= 0 || n_heads <= 0) {
        return cudaErrorInvalidValue;
    }
    rms0_headwise_f32_kernel<<<n_heads, head_block_size(head_dim), 0, stream>>>(
        dst, src, eps, head_dim, n_heads);
    return cudaGetLastError();
}

int mantleCudaTanhGatedBlendF32(
    float* dst,
    const float* hidden,
    const float* message,
    const float* forget,
    const float* gain,
    int n,
    cudaStream_t stream
) {
    if (!dst || !hidden || !message || !forget || !gain || n <= 0) {
        return cudaErrorInvalidValue;
    }
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    tanh_gated_blend_f32_kernel<<<grid_size, block_size, 0, stream>>>(
        dst, hidden, message, forget, gain, n);
    return cudaGetLastError();
}

int mantleCudaMulSigmoidF32(
    float* dst,
    const float* gate,
    int n,
    cudaStream_t stream
) {
    if (!dst || !gate || n <= 0) {
        return cudaErrorInvalidValue;
    }
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    mul_sigmoid_f32_kernel<<<grid_size, block_size, 0, stream>>>(dst, gate, n);
    return cudaGetLastError();
}

} // extern "C"
