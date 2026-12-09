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
template <bool IsBf16>
__device__ __forceinline__ float mg_read_w(const void* w, size_t idx) {
    if constexpr (IsBf16) {
        uint16_t bits = static_cast<const uint16_t*>(w)[idx];
        return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    } else {
        return static_cast<const float*>(w)[idx];
    }
}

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
    constexpr int NUM_WARPS = 16;
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float warp_buf[NUM_WARPS][MAX_QUERIES + 1];
    __shared__ float inv_rms[MAX_ROWS];
    __shared__ float weights[MAX_QUERIES][MAX_ROWS];

    const float* cur_t = cur + (int64_t)t * hidden;
    const float scale = rsqrtf((float)hidden);
    const bool vec4_p1 = ((hidden & 3) == 0) && ((stack_row_stride & 3) == 0)
        && (((uintptr_t)cur & 15) == 0) && (((uintptr_t)queries & 15) == 0)
        && (rows <= 1 || (((uintptr_t)stack & 15) == 0));
    const bool vec4_p2 = vec4_p1 && ((out_query_stride & 3) == 0)
        && (((uintptr_t)outs & 15) == 0);

    // Pass 1: assign at least one warp per boundary row so all rows run concurrently.
    const int warps_per_row = NUM_WARPS / rows;
    const int r = warp / warps_per_row;
    const int w_in_row = warp - r * warps_per_row;
    if (r < rows) {
        const float* row_ptr = (r < rows - 1)
            ? (stack + (int64_t)r * stack_row_stride + (int64_t)t * hidden)
            : cur_t;
        float sum_sq = 0.0f;
        float dots[MAX_QUERIES];
#pragma unroll
        for (int q = 0; q < MAX_QUERIES; ++q) {
            dots[q] = 0.0f;
        }
        if (vec4_p1) {
            const int hidden4 = hidden >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = w_in_row * 32 + lane; i4 < hidden4; i4 += warps_per_row * 32) {
                float4 v = row4[i4];
                sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                for (int q = 0; q < n_queries; ++q) {
                    const float4 qv = reinterpret_cast<const float4*>(
                        queries + (int64_t)q * hidden)[i4];
                    dots[q] = fmaf(
                        v.x, qv.x, fmaf(v.y, qv.y, fmaf(v.z, qv.z, fmaf(v.w, qv.w, dots[q]))));
                }
            }
        } else {
            for (int i = w_in_row * 32 + lane; i < hidden; i += warps_per_row * 32) {
                float v = row_ptr[i];
                sum_sq += v * v;
                for (int q = 0; q < n_queries; ++q) {
                    dots[q] = fmaf(v, queries[(int64_t)q * hidden + i], dots[q]);
                }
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
    }
    __syncthreads();

    // Fold per-warp partials and compute softmax weights folded with inv_rms[r].
    if (tid == 0) {
        for (int row = 0; row < rows; ++row) {
            float total_sq = 0.0f;
            float total_dot[MAX_QUERIES];
            for (int q = 0; q < n_queries; ++q) {
                total_dot[q] = 0.0f;
            }
            const int w0 = row * warps_per_row;
            for (int w = 0; w < warps_per_row; ++w) {
                total_sq += warp_buf[w0 + w][0];
                for (int q = 0; q < n_queries; ++q) {
                    total_dot[q] += warp_buf[w0 + w][q + 1];
                }
            }
            float ir = rsqrtf(total_sq / (float)hidden + eps);
            inv_rms[row] = ir;
            for (int q = 0; q < n_queries; ++q) {
                weights[q][row] = total_dot[q] * ir * scale;
            }
        }
        for (int q = 0; q < n_queries; ++q) {
            float mx = weights[q][0];
            for (int row = 1; row < rows; ++row) {
                mx = fmaxf(mx, weights[q][row]);
            }
            float sum = 0.0f;
            for (int row = 0; row < rows; ++row) {
                float e = expf(weights[q][row] - mx);
                weights[q][row] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (int row = 0; row < rows; ++row) {
                weights[q][row] *= inv * inv_rms[row];
            }
        }
    }
    __syncthreads();

    // Pass 2: one read of each row accumulates all n_queries outputs.
    if (vec4_p2) {
        const int hidden4 = hidden >> 2;
        for (int i4 = tid; i4 < hidden4; i4 += blockDim.x) {
            float4 acc[MAX_QUERIES];
#pragma unroll
            for (int q = 0; q < MAX_QUERIES; ++q) {
                acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int row = 0; row < rows; ++row) {
                const float* row_ptr = (row < rows - 1)
                    ? (stack + (int64_t)row * stack_row_stride + (int64_t)t * hidden)
                    : cur_t;
                float4 v = reinterpret_cast<const float4*>(row_ptr)[i4];
                for (int q = 0; q < n_queries; ++q) {
                    float w = weights[q][row];
                    acc[q].x = fmaf(w, v.x, acc[q].x);
                    acc[q].y = fmaf(w, v.y, acc[q].y);
                    acc[q].z = fmaf(w, v.z, acc[q].z);
                    acc[q].w = fmaf(w, v.w, acc[q].w);
                }
            }
            for (int q = 0; q < n_queries; ++q) {
                float* out_ptr = outs + (int64_t)q * out_query_stride + (int64_t)t * hidden;
                reinterpret_cast<float4*>(out_ptr)[i4] = acc[q];
            }
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            float acc[MAX_QUERIES];
#pragma unroll
            for (int q = 0; q < MAX_QUERIES; ++q) {
                acc[q] = 0.0f;
            }
            for (int row = 0; row < rows; ++row) {
                const float* row_ptr = (row < rows - 1)
                    ? (stack + (int64_t)row * stack_row_stride + (int64_t)t * hidden)
                    : cur_t;
                float v = row_ptr[i];
                for (int q = 0; q < n_queries; ++q) {
                    acc[q] = fmaf(weights[q][row], v, acc[q]);
                }
            }
            for (int q = 0; q < n_queries; ++q) {
                outs[(int64_t)q * out_query_stride + (int64_t)t * hidden + i] = acc[q];
            }
        }
    }
}

template <bool IsBf16>
__global__ void message_gate_down_kernel(
    float* __restrict__ out_rank,
    const float* __restrict__ input,
    const float* __restrict__ msg,
    const void* __restrict__ w_down,
    float eps,
    int hidden
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(2 * hidden);

    float sum_a = 0.0f;
    float sum_b = 0.0f;
    float dot_a = 0.0f;
    float dot_b = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float va = input[i];
        float vb = msg[i];
        sum_a += va * va;
        sum_b += vb * vb;
        dot_a = fmaf(mg_read_w<IsBf16>(w_down, row_off + static_cast<size_t>(i)), va, dot_a);
        dot_b = fmaf(
            mg_read_w<IsBf16>(w_down, row_off + static_cast<size_t>(hidden + i)), vb, dot_b);
    }

    __shared__ float warp_buf[8][4];
    float sa = warp_reduce_sum(sum_a);
    float sb = warp_reduce_sum(sum_b);
    float da = warp_reduce_sum(dot_a);
    float db = warp_reduce_sum(dot_b);
    if (lane == 0) {
        warp_buf[warp][0] = sa;
        warp_buf[warp][1] = sb;
        warp_buf[warp][2] = da;
        warp_buf[warp][3] = db;
    }
    __syncthreads();
    if (warp == 0) {
        float v0 = warp_reduce_sum((lane < 8) ? warp_buf[lane][0] : 0.0f);
        float v1 = warp_reduce_sum((lane < 8) ? warp_buf[lane][1] : 0.0f);
        float v2 = warp_reduce_sum((lane < 8) ? warp_buf[lane][2] : 0.0f);
        float v3 = warp_reduce_sum((lane < 8) ? warp_buf[lane][3] : 0.0f);
        if (lane == 0) {
            float inv_a = rsqrtf(v0 / static_cast<float>(hidden) + eps);
            float inv_b = rsqrtf(v1 / static_cast<float>(hidden) + eps);
            out_rank[r] = fmaf(v2, inv_a, v3 * inv_b);
        }
    }
}

template <bool IsBf16>
__global__ void message_gate_up_blend_kernel(
    float* __restrict__ input,
    const float* __restrict__ msg,
    const float* __restrict__ rank_in,
    const void* __restrict__ w_forget,
    const void* __restrict__ w_gain,
    int hidden,
    int rank
) {
    __shared__ float s_rank[256];
    const int tid = threadIdx.x;
    for (int r = tid; r < rank; r += blockDim.x) {
        s_rank[r] = rank_in[r];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i = blockIdx.x * 4 + warp;
    if (i >= hidden) return;

    const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(rank);
    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (int r = lane; r < rank; r += 32) {
        float rk = s_rank[r];
        f_acc = fmaf(mg_read_w<IsBf16>(w_forget, row_off + r), rk, f_acc);
        g_acc = fmaf(mg_read_w<IsBf16>(w_gain, row_off + r), rk, g_acc);
    }
    f_acc = warp_reduce_sum(f_acc);
    g_acc = warp_reduce_sum(g_acc);
    if (lane == 0) {
        input[i] = (1.0f - tanhf(f_acc)) * input[i] + tanhf(g_acc) * msg[i];
    }
}

// Per-head L2 clip with optional per-element learned scale and optional
// per-position log scaling:
//   v = scale ? src * scale : src
//   dst = v * min(threshold / (|v|_2 + 1e-6), 1.0) * (LOG_SCALE ? log_scale : 1.0)
// Safe in-place when dst == src.
template <bool LOG_SCALE>
__global__ void l2_clip_headwise_f32_kernel(
    float* dst,
    const float* src,
    const float* __restrict__ scale,
    int head_dim,
    int heads_per_token,
    int total_heads,
    float threshold,
    const int* pos_ptr,
    int start_pos,
    float alpha,
    int floor_pos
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
        float f = fminf(threshold / (norm + 1e-6f), 1.0f);
        if constexpr (LOG_SCALE) {
            int pos = (pos_ptr ? *pos_ptr : start_pos) + (h / heads_per_token);
            float ratio = fmaxf((float)(pos + 1) / (float)floor_pos, 1.0f);
            f *= (1.0f + alpha * logf(ratio));
        }
        factor = f;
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
    const int* pos_ptr,
    int start_pos,
    float alpha,
    int floor_pos
) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int pos = (pos_ptr ? *pos_ptr : start_pos) + t;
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
    block_residual_multi_f32_kernel<16, 4><<<n_tokens, 512, 0, stream>>>(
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
    l2_clip_headwise_f32_kernel<false><<<total_heads, head_block_size(head_dim), 0, stream>>>(
        dst, src, scale, head_dim, heads_per_token, total_heads, threshold, nullptr, 0, 0.0f, 1);
    return cudaGetLastError();
}

static int launch_l2_clip_log_scale(
    float* dst,
    const float* src,
    const float* scale,
    int head_dim,
    int heads_per_token,
    int total_heads,
    float threshold,
    const int* pos_ptr,
    int start_pos,
    float alpha,
    int floor_pos,
    cudaStream_t stream
) {
    if (!dst || !src || head_dim <= 0 || heads_per_token <= 0 || total_heads <= 0 ||
        floor_pos <= 0 || (!pos_ptr && start_pos < 0)) {
        return cudaErrorInvalidValue;
    }
    l2_clip_headwise_f32_kernel<true><<<total_heads, head_block_size(head_dim), 0, stream>>>(
        dst, src, scale, head_dim, heads_per_token, total_heads, threshold, pos_ptr, start_pos,
        alpha, floor_pos);
    return cudaGetLastError();
}

int mantleCudaL2ClipLogScaleHeadwiseF32(
    float* dst,
    const float* src,
    const float* scale,
    int head_dim,
    int heads_per_token,
    int total_heads,
    float threshold,
    int start_pos,
    float alpha,
    int floor_pos,
    cudaStream_t stream
) {
    return launch_l2_clip_log_scale(
        dst, src, scale, head_dim, heads_per_token, total_heads, threshold, nullptr, start_pos,
        alpha, floor_pos, stream);
}

int mantleCudaL2ClipLogScaleHeadwiseF32Dev(
    float* dst,
    const float* src,
    const float* scale,
    int head_dim,
    int heads_per_token,
    int total_heads,
    float threshold,
    const int* pos_ptr,
    float alpha,
    int floor_pos,
    cudaStream_t stream
) {
    if (!pos_ptr) {
        return cudaErrorInvalidValue;
    }
    return launch_l2_clip_log_scale(
        dst, src, scale, head_dim, heads_per_token, total_heads, threshold, pos_ptr, 0, alpha,
        floor_pos, stream);
}

static int launch_log_scale_positions(
    float* dst,
    const float* src,
    int width,
    int n_tokens,
    const int* pos_ptr,
    int start_pos,
    float alpha,
    int floor_pos,
    cudaStream_t stream
) {
    if (!dst || !src || width <= 0 || n_tokens <= 0 || floor_pos <= 0 ||
        (!pos_ptr && start_pos < 0)) {
        return cudaErrorInvalidValue;
    }
    log_scale_positions_f32_kernel<<<n_tokens, 256, 0, stream>>>(
        dst, src, width, n_tokens, pos_ptr, start_pos, alpha, floor_pos);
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
    return launch_log_scale_positions(
        dst, src, width, n_tokens, nullptr, start_pos, alpha, floor_pos, stream);
}

int mantleCudaLogScalePositionsF32Dev(
    float* dst,
    const float* src,
    int width,
    int n_tokens,
    const int* pos_ptr,
    float alpha,
    int floor_pos,
    cudaStream_t stream
) {
    if (!pos_ptr) {
        return cudaErrorInvalidValue;
    }
    return launch_log_scale_positions(
        dst, src, width, n_tokens, pos_ptr, 0, alpha, floor_pos, stream);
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

int mantleCudaMessageGateDownF32(
    float* out_rank,
    const float* input,
    const float* message,
    int64_t message_offset,
    const float* w_down,
    float eps,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!out_rank || !input || !message || message_offset < 0 || !w_down ||
        hidden <= 0 || rank <= 0) {
        return cudaErrorInvalidValue;
    }
    message_gate_down_kernel<false><<<rank, 256, 0, stream>>>(
        out_rank, input, message + message_offset, w_down, eps, hidden);
    return cudaGetLastError();
}

int mantleCudaMessageGateDownBF16(
    float* out_rank,
    const float* input,
    const float* message,
    int64_t message_offset,
    const uint16_t* w_down,
    float eps,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!out_rank || !input || !message || message_offset < 0 || !w_down ||
        hidden <= 0 || rank <= 0) {
        return cudaErrorInvalidValue;
    }
    message_gate_down_kernel<true><<<rank, 256, 0, stream>>>(
        out_rank, input, message + message_offset, w_down, eps, hidden);
    return cudaGetLastError();
}

int mantleCudaMessageGateUpBlendF32(
    float* input,
    const float* message,
    int64_t message_offset,
    const float* rank_in,
    const float* w_forget,
    const float* w_gain,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!input || !message || message_offset < 0 || !rank_in || !w_forget || !w_gain ||
        hidden <= 0 || rank <= 0 || rank > 256) {
        return cudaErrorInvalidValue;
    }
    int grid = (hidden + 3) / 4;
    message_gate_up_blend_kernel<false><<<grid, 128, 0, stream>>>(
        input, message + message_offset, rank_in, w_forget, w_gain, hidden, rank);
    return cudaGetLastError();
}

int mantleCudaMessageGateUpBlendBF16(
    float* input,
    const float* message,
    int64_t message_offset,
    const float* rank_in,
    const uint16_t* w_forget,
    const uint16_t* w_gain,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!input || !message || message_offset < 0 || !rank_in || !w_forget || !w_gain ||
        hidden <= 0 || rank <= 0 || rank > 256) {
        return cudaErrorInvalidValue;
    }
    int grid = (hidden + 3) / 4;
    message_gate_up_blend_kernel<true><<<grid, 128, 0, stream>>>(
        input, message + message_offset, rank_in, w_forget, w_gain, hidden, rank);
    return cudaGetLastError();
}

} // extern "C"
