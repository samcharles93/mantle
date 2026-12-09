#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "quant_act.h"

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* warp_buf) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        warp_buf[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        val = (tid < num_warps) ? warp_buf[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) {
            warp_buf[0] = val;
        }
    }
    __syncthreads();
    return warp_buf[0];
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
//
// Two-pass design:
//   Pass 1 reads each stack row once to accumulate its sum-of-squares and its
//   unnormalised dot products with all `n_queries` queries simultaneously,
//   exploiting `dot(row * inv_rms, q) = inv_rms * dot(row, q)`.
//   Pass 2 reads each stack row once to accumulate all `n_queries` outputs.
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
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;

    __shared__ float warp_buf[8][MAX_QUERIES + 1];
    __shared__ float inv_rms[MAX_ROWS];
    __shared__ float weights[MAX_QUERIES][MAX_ROWS];

    const float* cur_t = cur + (int64_t)t * hidden;
    const float scale = rsqrtf((float)hidden);

    // Pass 1: one read of each row computes sum_sq and all n_queries dot products.
    for (int r = 0; r < rows; ++r) {
        const float* row_ptr = (r < rows - 1)
            ? (stack + (int64_t)r * stack_row_stride + (int64_t)t * hidden)
            : cur_t;
        float sum_sq = 0.0f;
        float dots[MAX_QUERIES];
#pragma unroll
        for (int q = 0; q < MAX_QUERIES; ++q) {
            dots[q] = 0.0f;
        }
        for (int i = tid; i < hidden; i += blockDim.x) {
            float v = row_ptr[i];
            sum_sq += v * v;
            for (int q = 0; q < n_queries; ++q) {
                dots[q] = fmaf(v, queries[(int64_t)q * hidden + i], dots[q]);
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) {
            warp_buf[warp][0] = sum_sq;
        }
        for (int q = 0; q < n_queries; ++q) {
            float d = warp_reduce_sum(dots[q]);
            if (lane == 0) {
                warp_buf[warp][q + 1] = d;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float total_sq = 0.0f;
            for (int w = 0; w < num_warps; ++w) {
                total_sq += warp_buf[w][0];
            }
            float ir = rsqrtf(total_sq / (float)hidden + eps);
            inv_rms[r] = ir;
            for (int q = 0; q < n_queries; ++q) {
                float total_dot = 0.0f;
                for (int w = 0; w < num_warps; ++w) {
                    total_dot += warp_buf[w][q + 1];
                }
                weights[q][r] = total_dot * ir * scale;
            }
        }
        __syncthreads();
    }

    // Softmax per query over rows, folded with inv_rms[r] for Pass 2.
    if (tid == 0) {
        for (int q = 0; q < n_queries; ++q) {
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
                weights[q][r] *= inv * inv_rms[r];
            }
        }
    }
    __syncthreads();

    // Pass 2: one read of each row accumulates all n_queries outputs.
    for (int i = tid; i < hidden; i += blockDim.x) {
        float acc[MAX_QUERIES];
#pragma unroll
        for (int q = 0; q < MAX_QUERIES; ++q) {
            acc[q] = 0.0f;
        }
        for (int r = 0; r < rows; ++r) {
            const float* row_ptr = (r < rows - 1)
                ? (stack + (int64_t)r * stack_row_stride + (int64_t)t * hidden)
                : cur_t;
            float v = row_ptr[i];
            for (int q = 0; q < n_queries; ++q) {
                acc[q] = fmaf(weights[q][r], v, acc[q]);
            }
        }
        for (int q = 0; q < n_queries; ++q) {
            outs[(int64_t)q * out_query_stride + (int64_t)t * hidden + i] = acc[q];
        }
    }
}

// Per-head L2 clip with optional per-element learned scale:
//   v = scale ? src * scale : src
//   dst = v * min(threshold / (|v|_2 + 1e-6), 1.0)
// Safe in-place when dst == src.
__global__ void l2_clip_headwise_f32_kernel(
    float* dst,
    const float* src,
    const float* __restrict__ scale,
    int head_dim,
    int heads_per_token,
    int total_heads,
    float threshold
) {
    int h = blockIdx.x;
    if (h >= total_heads) return;
    int tid = threadIdx.x;

    __shared__ float shmem[8];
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
// Safe in-place when dst == src.
__global__ void log_scale_positions_f32_kernel(
    float* dst,
    const float* src,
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
// Safe in-place when dst == src.
__global__ void rms0_headwise_f32_kernel(
    float* dst,
    const float* src,
    float eps,
    int head_dim,
    int n_heads
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;

    __shared__ float shmem[8];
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

// Unweighted RMS norm of two [n_tokens, hidden] inputs concatenated row-wise
// into dst [n_tokens, 2 * hidden]:
//   dst[t, 0..hidden]          = rms0(a[t])
//   dst[t, hidden..2*hidden]   = rms0(b[b_offset + t * hidden])
__global__ void rms0_concat_pair_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int64_t b_offset,
    float eps,
    int hidden,
    int n_tokens
) {
    int t = blockIdx.x;
    int half = blockIdx.y;
    if (t >= n_tokens) return;
    int tid = threadIdx.x;

    __shared__ float shmem[8];
    const float* src = (half == 0)
        ? (a + (int64_t)t * hidden)
        : (b + b_offset + (int64_t)t * hidden);
    float* out = dst + ((int64_t)t * 2 + half) * hidden;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = src[i];
        sum_sq += v * v;
    }
    float total = block_reduce_sum(sum_sq, shmem);
    __shared__ float inv_rms;
    if (tid == 0) {
        inv_rms = rsqrtf(total / (float)hidden + eps);
    }
    __syncthreads();

    for (int i = tid; i < hidden; i += blockDim.x) {
        out[i] = src[i] * inv_rms;
    }
}

// dst[i] = (1 - tanh(forget[i])) * hidden[i] + tanh(gain[i]) * message[message_offset + i].
// Safe in-place when dst == hidden.
__global__ void tanh_gated_blend_f32_kernel(
    float* dst,
    const float* hidden,
    const float* __restrict__ message,
    int64_t message_offset,
    const float* __restrict__ forget,
    const float* __restrict__ gain,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = (1.0f - tanhf(forget[i])) * hidden[i] + tanhf(gain[i]) * message[message_offset + i];
    }
}

// dst[i] *= 1 / (1 + exp(-gate[i])).
__global__ void mul_sigmoid_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ gate,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int valid = i < n;
    float val = 0.0f;
    if (valid) {
        val = dst[i] * (1.0f / (1.0f + expf(-gate[i])));
        dst[i] = val;
    }
    if (xq != nullptr) {
        int blk = i >> 5;
        if ((size_t)blk * 32 < (size_t)n) {
            mantle_quantize_block_32(val, valid, threadIdx.x & 31, xq, xs, blk);
        }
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

int mantleCudaRMS0ConcatPairF32(
    float* dst,
    const float* a,
    const float* b,
    int64_t b_offset,
    float eps,
    int hidden,
    int n_tokens,
    cudaStream_t stream
) {
    if (!dst || !a || !b || b_offset < 0 || hidden <= 0 || n_tokens <= 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(n_tokens, 2);
    rms0_concat_pair_f32_kernel<<<grid, head_block_size(hidden), 0, stream>>>(
        dst, a, b, b_offset, eps, hidden, n_tokens);
    return cudaGetLastError();
}

int mantleCudaTanhGatedBlendF32(
    float* dst,
    const float* hidden,
    const float* message,
    int64_t message_offset,
    const float* forget,
    const float* gain,
    int n,
    cudaStream_t stream
) {
    if (!dst || !hidden || !message || message_offset < 0 || !forget || !gain || n <= 0) {
        return cudaErrorInvalidValue;
    }
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    tanh_gated_blend_f32_kernel<<<grid_size, block_size, 0, stream>>>(
        dst, hidden, message, message_offset, forget, gain, n);
    return cudaGetLastError();
}

int mantleCudaMulSigmoidQuantF32(
    float* dst,
    const float* gate,
    int8_t* xq,
    float* xs,
    int n,
    cudaStream_t stream
) {
    if (!dst || !gate || n <= 0) {
        return cudaErrorInvalidValue;
    }
    if (xq && !xs) {
        return cudaErrorInvalidValue;
    }
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    mul_sigmoid_f32_kernel<<<grid_size, block_size, 0, stream>>>(dst, gate, xq, xs, n);
    return cudaGetLastError();
}

int mantleCudaMulSigmoidF32(
    float* dst,
    const float* gate,
    int n,
    cudaStream_t stream
) {
    return mantleCudaMulSigmoidQuantF32(dst, gate, nullptr, nullptr, n, stream);
}

} // extern "C"
