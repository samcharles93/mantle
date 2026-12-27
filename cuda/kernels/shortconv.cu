#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "pdl.h"
#include "quant_act.h"

struct InklingLocalQkvrArgs {
    float* q;
    const float* q_clip_scale;
    float* k;
    const float* k_conv_w;
    float* k_conv_state;
    float* v;
    const float* v_conv_w;
    float* v_conv_state;
    float* rel;
    const float* rel_clip_scale;
    int8_t* k_q_cache;
    float* k_scales;
    int8_t* v_q_cache;
    float* v_scales;
    const int* pos_ptr;
    int cache_pos;
    int cache_len;
    int kv_stride;
    int blocks_per_row;
    int n_head;
    int kv_heads;
    int head_dim;
    int d_rel;
    int kernel;
    float qk_threshold;
    float rel_threshold;
    float eps;
};

template <bool EXACT>
__device__ __forceinline__ float shortconv_step_channel(
    const float* __restrict__ prow,
    const float* __restrict__ conv_w,
    float* __restrict__ state,
    size_t i,
    int embd,
    int klen
) {
    float b  = prow[i];
    float c  = prow[(size_t)embd + i];
    float xg = prow[(size_t)2 * embd + i];
    float bx = EXACT ? __fmul_rn(b, xg) : (b * xg);

    const float* kw = conv_w + i * klen;
    float sum = 0.0f;
    for (int k = 0; k < klen - 1; k++) {
        float st = state[(size_t)k * embd + i];
        sum = EXACT ? __fadd_rn(sum, __fmul_rn(kw[k], st)) : (sum + kw[k] * st);
    }
    sum = EXACT ? __fadd_rn(sum, __fmul_rn(kw[klen - 1], bx)) : (sum + kw[klen - 1] * bx);

    for (int k = 0; k < klen - 2; k++) {
        state[(size_t)k * embd + i] = state[(size_t)(k + 1) * embd + i];
    }
    if (klen > 1) {
        state[(size_t)(klen - 2) * embd + i] = bx;
    }

    return EXACT ? __fmul_rn(c, sum) : (c * sum);
}

// Batched single-step depthwise short-conv for N independent sequences.
// Each row r reads proj[r, 3*embd], updates state_ptrs[r] in place, and writes
// out[r, embd] (when non-null) and/or int8 block-32 quantized (xq, xs) (when
// xq is non-null and embd is a multiple of 32).
template <bool EXACT>
__global__ void shortconv_depthwise_decode_batch_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ conv_w,
    float* const* __restrict__ state_ptrs,
    float* __restrict__ out,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int N,
    int embd,
    int klen
) {
    const int r = (int)blockIdx.x;
    const size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= N) return;

    const bool valid = i < (size_t)embd;
    float y = 0.0f;
    if (valid) {
        const float* prow = proj + (size_t)r * 3 * (size_t)embd;
        float* state = state_ptrs[r];
        y = shortconv_step_channel<EXACT>(prow, conv_w, state, i, embd, klen);
        if (out != nullptr) {
            out[(size_t)r * (size_t)embd + i] = y;
        }
    }
    if (xq != nullptr) {
        const int lane = threadIdx.x & 31;
        const int blocks_per_row = embd >> 5;
        const int blk_in_row = (int)(i >> 5);
        if (blk_in_row < blocks_per_row) {
            const int blk = r * blocks_per_row + blk_in_row;
            mantle_quantize_block_32(y, 1, lane, xq, xs, blk);
        }
    }
}

// Single-step depthwise short-conv with optional inline block-32 int8
// quantization of the output for a following DP4A `out_proj`.
template <bool EXACT>
__global__ void shortconv_depthwise_step_kernel(
    const float* __restrict__ proj,       // [3*embd] InProj output: b|c|xg
    const float* __restrict__ conv_w,     // [embd*klen] conv kernel weights (row-major)
    float*       __restrict__ state,      // [embd*(klen-1)] conv state, updated in-place
    float*       __restrict__ out,        // [embd] optional f32 output for OutProj
    int8_t*      __restrict__ xq,         // [embd] optional int8 quantized output
    float*       __restrict__ xs,         // [embd/32] optional per-block scales
    int embd,
    int klen
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = i < (size_t)embd;
    float y = 0.0f;
    if (valid) {
        y = shortconv_step_channel<EXACT>(proj, conv_w, state, i, embd, klen);
        if (out != nullptr) {
            out[i] = y;
        }
    }
    if (xq != nullptr) {
        const int blk = (int)(i >> 5);
        if (blk < (embd >> 5)) {
            mantle_quantize_block_32(y, 1, threadIdx.x & 31, xq, xs, blk);
        }
    }
}

extern "C" {

__host__ int mantleCudaShortConvDepthwiseQuant(
    const float* proj,
    const float* conv_w,
    float* state,
    float* out,
    int8_t* xq,
    float* xs,
    int embd,
    int klen,
    int exact,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !state || embd <= 0 || klen <= 0) return cudaErrorInvalidValue;
    if (!out && !xq) return cudaErrorInvalidValue;
    if (xq && (!xs || (embd & 31) != 0)) return cudaErrorInvalidValue;
    const int blockSize = 256;
    unsigned gridSize = (unsigned)(((size_t)embd + blockSize - 1) / blockSize);
    if (exact) {
        shortconv_depthwise_step_kernel<true><<<gridSize, blockSize, 0, stream>>>(
            proj, conv_w, state, out, xq, xs, embd, klen);
    } else {
        shortconv_depthwise_step_kernel<false><<<gridSize, blockSize, 0, stream>>>(
            proj, conv_w, state, out, xq, xs, embd, klen);
    }
    return cudaGetLastError();
}

__host__ int mantleCudaShortConvDepthwise(
    const float* proj,
    const float* conv_w,
    float* state,
    float* out,
    int embd,
    int klen,
    cudaStream_t stream
) {
    return mantleCudaShortConvDepthwiseQuant(
        proj, conv_w, state, out, nullptr, nullptr, embd, klen, 0, stream);
}

__host__ int mantleCudaShortConvDepthwiseExact(
    const float* proj,
    const float* conv_w,
    float* state,
    float* out,
    int embd,
    int klen,
    cudaStream_t stream
) {
    return mantleCudaShortConvDepthwiseQuant(
        proj, conv_w, state, out, nullptr, nullptr, embd, klen, 1, stream);
}

// Batched depthwise short-conv for a prefill chunk of N rows.
// proj is [N, 3*embd] (b|c|xg per row); out is [N, embd] (c * convOut, the
// OutProj input). Tap k of row r (weight kw[k], input at global position
// pos-(klen-1)+k) reads chunk row r-klen+1+k when that is inside the chunk,
// else state slot r+k (state is oldest-first: state[k] = bx at
// startPos-(klen-2)+k). The final tap reads the row's own bx. State is NOT
// rotated here; see shortconv_state_rotate_kernel.
__global__ void shortconv_depthwise_batch_kernel(
    const float* __restrict__ proj,   // [N, 3*embd]
    const float* __restrict__ conv_w, // [embd*klen]
    const float* __restrict__ state,  // [embd*(klen-1)], read-only here
    float*       __restrict__ out,    // [N, embd]
    float*       __restrict__ bxAll,  // [N, embd] gated conv inputs (for state rotate)
    int N,
    int embd,
    int klen
) {
    size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; // channel
    int r = blockIdx.x;                                     // chunk row
    if (i >= (size_t)embd || r >= N) return;

    const float* prow = proj + (size_t)r * 3 * embd;
    float bx = prow[i] * prow[(size_t)2 * embd + i];
    const float* kw = conv_w + i * klen;
    float sum = 0.0f;
    for (int k = 0; k < klen - 1; k++) {
        int j = r - klen + 1 + k;
        if (j >= 0) {
            const float* pj = proj + (size_t)j * 3 * embd;
            sum += kw[k] * (pj[i] * pj[(size_t)2 * embd + i]);
        } else {
            sum += kw[k] * state[((size_t)r + k) * embd + i];
        }
    }
    sum += kw[klen - 1] * bx;
    out[(size_t)r * embd + i] = prow[(size_t)embd + i] * sum; // c * convOut
    if (bxAll) bxAll[(size_t)r * embd + i] = bx;
}

// Rotates the conv state forward by N chunk rows: afterwards state[k] holds
// bx at global position startPos+N-klen+1+k, i.e. chunk row N-klen+1+k when
// inside the chunk, else old state slot N+k. Reads old state, writes newState
// (caller copies newState back over state to avoid read/write races).
__global__ void shortconv_state_rotate_kernel(
    const float* __restrict__ state,     // [embd*(klen-1)] old
    const float* __restrict__ bxAll,     // [N, embd] gated conv inputs (b*xg)
    float*       __restrict__ newState,  // [embd*(klen-1)]
    int N,
    int embd,
    int klen
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)(klen - 1) * embd;
    if (idx >= total) return;
    int k = (int)(idx / embd);
    int i = (int)(idx % embd);
    int row = N - klen + 1 + k;
    newState[idx] = (row >= 0) ? bxAll[(size_t)row * embd + i]
                               : state[((size_t)N + k) * embd + i];
}

__host__ int mantleCudaShortConvDepthwiseBatch(
    const float* proj,
    const float* conv_w,
    const float* state,
    float* out,
    float* bxAll,
    int N,
    int embd,
    int klen,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !state || !out || N <= 0 || embd <= 0 || klen <= 0) return cudaErrorInvalidValue;
    const int blockSize = 256;
    const unsigned channelBlocks = (unsigned)(((size_t)embd + blockSize - 1) / blockSize);
    // gridDim.y caps at 65535, which a channel count reaches only past 16M
    // channels, while the chunk rows that sit on gridDim.x have no such cap.
    if (channelBlocks > 65535) return cudaErrorInvalidValue;
    dim3 block(blockSize);
    dim3 grid((unsigned)N, channelBlocks);
    shortconv_depthwise_batch_kernel<<<grid, block, 0, stream>>>(
        proj, conv_w, state, out, bxAll, N, embd, klen);
    return cudaGetLastError();
}

__host__ int mantleCudaShortConvStateRotate(
    const float* state,
    const float* bxAll,
    float* newState,
    int N,
    int embd,
    int klen,
    cudaStream_t stream
) {
    if (!state || !bxAll || !newState || N <= 0 || embd <= 0 || klen <= 1) return cudaErrorInvalidValue;
    const size_t total = (size_t)(klen - 1) * embd;
    const int blockSize = 256;
    // (klen - 1) * embd passes 2^32 for a wide model, so the block count stays
    // 64-bit up to the launch, which caps gridDim.x at 2^31 - 1.
    const size_t gridSize = (total + blockSize - 1) / blockSize;
    if (gridSize > 0x7fffffffu) return cudaErrorInvalidValue;
    shortconv_state_rotate_kernel<<<(unsigned)gridSize, blockSize, 0, stream>>>(
        state, bxAll, newState, N, embd, klen);
    return cudaGetLastError();
}

__host__ int mantleCudaShortConvDepthwiseDecodeBatch(
    const float* proj,
    const float* conv_w,
    float* const* state_ptrs,
    float* out,
    int8_t* xq,
    float* xs,
    int N,
    int embd,
    int klen,
    int exact,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !state_ptrs || N <= 0 || embd <= 0 || klen <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!out && !xq) return cudaErrorInvalidValue;
    if (xq && (!xs || (embd & 31) != 0)) return cudaErrorInvalidValue;
    const int blockSize = 256;
    const unsigned channelBlocks = (unsigned)(((size_t)embd + blockSize - 1) / blockSize);
    if (channelBlocks > 65535) return cudaErrorInvalidValue;
    dim3 block(blockSize);
    dim3 grid((unsigned)N, channelBlocks);
    if (exact) {
        shortconv_depthwise_decode_batch_kernel<true><<<grid, block, 0, stream>>>(
            proj, conv_w, state_ptrs, out, xq, xs, N, embd, klen);
    } else {
        shortconv_depthwise_decode_batch_kernel<false><<<grid, block, 0, stream>>>(
            proj, conv_w, state_ptrs, out, xq, xs, N, embd, klen);
    }
    return cudaGetLastError();
}

} // extern "C"

namespace {

// Causal depthwise short convolution with residual and sqrt-kernel normalisation,
// updating `state` ([(kernel - 1) * channels], oldest first) in-place.
// Static mode: weight is [channels, kernel] in convolution orientation,
//   output = (sum_lag weight[c, kernel - 1 - lag] * x[t - lag] + x[t]) / sqrt(kernel + 1).
// Dynamic mode: weight is [kernel, channels] in backward-lag order, dynamic is
//   [n_tokens, heads, kernel],
//   output = (sum_lag (weight[lag, c] + dynamic[t, head, lag]) * x[t - lag] + x[t]) / sqrt(2*kernel + 1).
// Safe in-place when dst == src.
template <bool DYNAMIC, int MAX_K>
__global__ void causal_shortconv_f32_kernel(
    float* dst,
    const float* src,
    const float* __restrict__ weight,
    const float* __restrict__ dynamic,
    float* __restrict__ state,
    const float* __restrict__ residual_base,
    float* __restrict__ boundary_dst,
    int n_tokens,
    int channels,
    int kernel,
    int heads,
    int head_dim,
    float scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    if constexpr (MAX_K == 4) {
        // Host dispatches MAX_K=4 strictly for kernel == 4, so every lag is a
        // compile-time constant and ring/static_taps stay in registers.
        float ring[4];
#pragma unroll
        for (int lag = 1; lag < 4; ++lag) {
            ring[lag] = state[(size_t)(3 - lag) * channels + c];
        }
        int head = DYNAMIC ? (c / head_dim) : 0;
        float static_taps[4];
        if constexpr (!DYNAMIC) {
            const float* w_c = weight + (size_t)c * 4;
#pragma unroll
            for (int lag = 0; lag < 4; ++lag) {
                static_taps[lag] = w_c[3 - lag];
            }
        } else {
#pragma unroll
            for (int lag = 0; lag < 4; ++lag) {
                static_taps[lag] = weight[(size_t)lag * channels + c];
            }
        }
        for (int t = 0; t < n_tokens; ++t) {
            float x_cur = src[(size_t)t * channels + c];
            ring[0] = x_cur;
            float sum = 0.0f;
            if constexpr (DYNAMIC) {
                const float* dyn = dynamic + ((size_t)t * heads + head) * 4;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    sum += (static_taps[lag] + dyn[lag]) * ring[lag];
                }
            } else {
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    sum += static_taps[lag] * ring[lag];
                }
            }
            float conv_val = (sum + x_cur) / scale;
            if (residual_base != nullptr) {
                float base_val = residual_base[(size_t)t * channels + c];
                if (boundary_dst != nullptr) {
                    if (t == 0) {
                        boundary_dst[c] = base_val;
                    }
                    dst[(size_t)t * channels + c] = conv_val;
                } else {
                    dst[(size_t)t * channels + c] = base_val + conv_val;
                }
            } else {
                dst[(size_t)t * channels + c] = conv_val;
            }
            ring[3] = ring[2];
            ring[2] = ring[1];
            ring[1] = ring[0];
        }
#pragma unroll
        for (int lag = 1; lag < 4; ++lag) {
            state[(size_t)(3 - lag) * channels + c] = ring[lag];
        }
        return;
    }

    float ring[MAX_K];
    for (int lag = 1; lag < kernel; ++lag) {
        ring[lag] = state[(size_t)(kernel - 1 - lag) * channels + c];
    }

    int head = DYNAMIC ? (c / head_dim) : 0;
    float static_taps[MAX_K];
    if constexpr (!DYNAMIC) {
        const float* w_c = weight + (size_t)c * kernel;
        for (int lag = 0; lag < kernel; ++lag) {
            static_taps[lag] = w_c[kernel - 1 - lag];
        }
    } else {
        for (int lag = 0; lag < kernel; ++lag) {
            static_taps[lag] = weight[(size_t)lag * channels + c];
        }
    }

    for (int t = 0; t < n_tokens; ++t) {
        float x_cur = src[(size_t)t * channels + c];
        ring[0] = x_cur;
        float sum = 0.0f;
        if constexpr (DYNAMIC) {
            const float* dyn = dynamic + ((size_t)t * heads + head) * kernel;
            for (int lag = 0; lag < kernel; ++lag) {
                sum += (static_taps[lag] + dyn[lag]) * ring[lag];
            }
        } else {
            for (int lag = 0; lag < kernel; ++lag) {
                sum += static_taps[lag] * ring[lag];
            }
        }
        float conv_val = (sum + x_cur) / scale;
        if (residual_base != nullptr) {
            float base_val = residual_base[(size_t)t * channels + c];
            if (boundary_dst != nullptr) {
                if (t == 0) {
                    boundary_dst[c] = base_val;
                }
                dst[(size_t)t * channels + c] = conv_val;
            } else {
                dst[(size_t)t * channels + c] = base_val + conv_val;
            }
        } else {
            dst[(size_t)t * channels + c] = conv_val;
        }

        for (int lag = kernel - 1; lag >= 1; --lag) {
            ring[lag] = ring[lag - 1];
        }
    }

    for (int lag = 1; lag < kernel; ++lag) {
        state[(size_t)(kernel - 1 - lag) * channels + c] = ring[lag];
    }
}

__device__ __forceinline__ float sc_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float sc_block_sum_128(float v, float* red) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = sc_warp_sum(v);
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float t = (tid < 4) ? red[tid] : 0.0f;
        t = sc_warp_sum(t);
        if (tid == 0) {
            red[0] = t;
        }
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float sc_static_step_1tok(
    float x_cur,
    const float* __restrict__ w_c,
    float* __restrict__ state,
    int channels,
    int c,
    int kernel,
    float inv_sqrt_k1
) {
    float ring[4];
    float taps[4];
    if (kernel == 4) {
#pragma unroll
        for (int lag = 1; lag < 4; ++lag) {
            ring[lag] = state[(size_t)(3 - lag) * channels + c];
        }
        ring[0] = x_cur;
#pragma unroll
        for (int lag = 0; lag < 4; ++lag) {
            taps[lag] = w_c[3 - lag];
        }
        float sum = 0.0f;
#pragma unroll
        for (int lag = 0; lag < 4; ++lag) {
            sum += taps[lag] * ring[lag];
        }
#pragma unroll
        for (int lag = 1; lag < 4; ++lag) {
            state[(size_t)(3 - lag) * channels + c] = ring[lag - 1];
        }
        return (sum + x_cur) * inv_sqrt_k1;
    }
    if (kernel == 3) {
        const float h0 = state[(size_t)channels + c];
        const float h1 = state[c];
        const float sum = w_c[2] * x_cur + w_c[1] * h0 + w_c[0] * h1;
        state[c] = h0;
        state[(size_t)channels + c] = x_cur;
        return (sum + x_cur) * inv_sqrt_k1;
    }
    const float h0 = state[c];
    const float sum = w_c[1] * x_cur + w_c[0] * h0;
    state[c] = x_cur;
    return (sum + x_cur) * inv_sqrt_k1;
}

__global__ void inkling_local_qkvr_prep_store_q8_kernel(const InklingLocalQkvrArgs a) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[4];
    __shared__ float smem_kv[512];

    if (blk < a.n_head || blk >= a.n_head + 2 * a.kv_heads) {
        const bool is_q = blk < a.n_head;
        if (is_q && !a.q_clip_scale) {
            return;
        }
        const int h = is_q ? blk : (blk - a.n_head - 2 * a.kv_heads);
        const int dim = is_q ? a.head_dim : a.d_rel;
        const float thresh = is_q ? a.qk_threshold : a.rel_threshold;
        const float* sc_h = is_q
            ? (a.q_clip_scale ? a.q_clip_scale + (size_t)h * dim : nullptr)
            : (a.rel_clip_scale ? a.rel_clip_scale + (size_t)h * dim : nullptr);
        float* x_h = (is_q ? a.q : a.rel) + (size_t)h * dim;

        float sum_sq = 0.0f;
        for (int i = tid; i < dim; i += 128) {
            float v = sc_h ? (x_h[i] * sc_h[i]) : x_h[i];
            sum_sq += v * v;
        }
        const float total = sc_block_sum_128(sum_sq, red);
        const float factor = fminf(thresh / (sqrtf(total) + 1e-6f), 1.0f);
        for (int i = tid; i < dim; i += 128) {
            float v = sc_h ? (x_h[i] * sc_h[i]) : x_h[i];
            x_h[i] = v * factor;
        }
        MANTLE_PDL_TRIGGER();
        return;
    }

    const int kv_rel = blk - a.n_head;
    const bool is_k = kv_rel < a.kv_heads;
    const int h = is_k ? kv_rel : (kv_rel - a.kv_heads);
    const int channels = a.kv_heads * a.head_dim;
    const float* conv_w = is_k ? a.k_conv_w : a.v_conv_w;
    float* conv_state = is_k ? a.k_conv_state : a.v_conv_state;
    const float* src = is_k ? a.k : a.v;
    const float inv_sqrt_k1 = rsqrtf((float)(a.kernel + 1));

    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = tid + r * 128;
        if (i < a.head_dim) {
            const int c = h * a.head_dim + i;
            const float v = sc_static_step_1tok(
                src[c], conv_w + (size_t)c * a.kernel, conv_state, channels, c, a.kernel, inv_sqrt_k1);
            vals[r] = v;
            sum_sq += v * v;
        }
    }
    const float total = sc_block_sum_128(sum_sq, red);
    const float factor = is_k
        ? fminf(a.qk_threshold / (sqrtf(total) + 1e-6f), 1.0f)
        : rsqrtf(total / (float)a.head_dim + a.eps);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = tid + r * 128;
        if (i < a.head_dim) {
            smem_kv[i] = vals[r] * factor;
        }
    }
    __syncthreads();

    const int pos_val = a.pos_ptr ? *a.pos_ptr : 0;
    const int cache_mask = ((a.cache_len & (a.cache_len - 1)) == 0) ? (a.cache_len - 1) : -1;
    const int slot = a.pos_ptr
        ? (cache_mask >= 0 ? (pos_val & cache_mask) : (pos_val % a.cache_len))
        : a.cache_pos;
    const int blocks_per_head = a.head_dim >> 5;
    const int lane = tid & 31;
    int8_t* qdst = (is_k ? a.k_q_cache : a.v_q_cache)
        + (size_t)slot * a.kv_stride
        + (size_t)h * a.head_dim;
    float* sdst = (is_k ? a.k_scales : a.v_scales)
        + (size_t)slot * a.blocks_per_row
        + (size_t)h * blocks_per_head;
    for (int qblk = tid >> 5; qblk < blocks_per_head; qblk += 4) {
        mantle_quantize_kv_block_q8(qdst, sdst, smem_kv, qblk, a.head_dim, lane);
    }
    MANTLE_PDL_TRIGGER();
}

} // namespace

extern "C" {

static int launch_causal_shortconv_static(
    float* dst,
    const float* src,
    const float* weight,
    float* state,
    const float* residual_base,
    float* boundary_dst,
    int n_tokens,
    int channels,
    int kernel,
    cudaStream_t stream
) {
    if (!dst || !src || !weight || (!state && kernel > 1) || n_tokens <= 0 || channels <= 0 ||
        kernel <= 0 || kernel > 16) {
        return cudaErrorInvalidValue;
    }
    const float scale = sqrtf((float)(kernel + 1));
    const int block_size = 256;
    const unsigned grid_size = (unsigned)(((size_t)channels + block_size - 1) / block_size);
    if (kernel == 4) {
        causal_shortconv_f32_kernel<false, 4><<<grid_size, block_size, 0, stream>>>(
            dst, src, weight, nullptr, state, residual_base, boundary_dst, n_tokens, channels,
            kernel, 1, channels, scale);
    } else {
        causal_shortconv_f32_kernel<false, 16><<<grid_size, block_size, 0, stream>>>(
            dst, src, weight, nullptr, state, residual_base, boundary_dst, n_tokens, channels,
            kernel, 1, channels, scale);
    }
    return cudaGetLastError();
}

__host__ int mantleCudaCausalShortConvStaticF32(
    float* dst,
    const float* src,
    const float* weight,
    float* state,
    int n_tokens,
    int channels,
    int kernel,
    cudaStream_t stream
) {
    return launch_causal_shortconv_static(
        dst, src, weight, state, nullptr, nullptr, n_tokens, channels, kernel, stream);
}

__host__ int mantleCudaCausalShortConvStaticResidualF32(
    float* dst,
    const float* src,
    const float* weight,
    float* state,
    const float* residual_base,
    float* boundary_dst,
    int n_tokens,
    int channels,
    int kernel,
    cudaStream_t stream
) {
    if (!residual_base) {
        return cudaErrorInvalidValue;
    }
    return launch_causal_shortconv_static(
        dst, src, weight, state, residual_base, boundary_dst, n_tokens, channels, kernel, stream);
}

__host__ int mantleCudaCausalShortConvDynamicF32(
    float* dst,
    const float* src,
    const float* static_weight,
    const float* dynamic,
    float* state,
    int n_tokens,
    int heads,
    int head_dim,
    int kernel,
    cudaStream_t stream
) {
    const int channels = heads * head_dim;
    if (!dst || !src || !static_weight || !dynamic || (!state && kernel > 1) || n_tokens <= 0 ||
        heads <= 0 || head_dim <= 0 || kernel <= 0 || kernel > 16) {
        return cudaErrorInvalidValue;
    }
    const float scale = sqrtf((float)(2 * kernel + 1));
    const int block_size = 256;
    const unsigned grid_size = (unsigned)(((size_t)channels + block_size - 1) / block_size);
    if (kernel == 4) {
        causal_shortconv_f32_kernel<true, 4><<<grid_size, block_size, 0, stream>>>(
            dst, src, static_weight, dynamic, state, nullptr, nullptr, n_tokens, channels, kernel,
            heads, head_dim, scale);
    } else {
        causal_shortconv_f32_kernel<true, 16><<<grid_size, block_size, 0, stream>>>(
            dst, src, static_weight, dynamic, state, nullptr, nullptr, n_tokens, channels, kernel,
            heads, head_dim, scale);
    }
    return cudaGetLastError();
}

__host__ int mantleCudaInklingLocalQkvrPrepStoreQ8(
    const InklingLocalQkvrArgs* args,
    cudaStream_t stream
) {
    if (!args) return cudaErrorInvalidValue;
    const InklingLocalQkvrArgs a = *args;
    if (!a.q || !a.k || !a.k_conv_w || !a.k_conv_state || !a.v || !a.v_conv_w || !a.v_conv_state ||
        !a.k_q_cache || !a.k_scales || !a.v_q_cache || !a.v_scales ||
        a.n_head <= 0 || a.kv_heads <= 0 || a.head_dim <= 0 || a.head_dim > 512 ||
        (a.head_dim & 31) != 0 || a.kernel <= 1 || a.kernel > 4 ||
        a.kv_stride < a.kv_heads * a.head_dim ||
        a.blocks_per_row < (a.kv_heads * a.head_dim) / 32 ||
        (a.pos_ptr ? a.cache_len <= 0 : a.cache_pos < 0) ||
        (a.rel && (a.d_rel <= 0 || a.d_rel > 128))) {
        return cudaErrorInvalidValue;
    }
    const int blocks = a.n_head + 2 * a.kv_heads + (a.rel ? a.n_head : 0);
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(static_cast<unsigned>(blocks)), dim3(128), 0,
        inkling_local_qkvr_prep_store_q8_kernel, a));
}

} // extern "C"

