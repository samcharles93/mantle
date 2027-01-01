#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "pdl.h"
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

template <bool IsBf16>
__device__ __forceinline__ float mg_read_w(const void* w, size_t idx) {
    if constexpr (IsBf16) {
        uint16_t bits = static_cast<const uint16_t*>(w)[idx];
        return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    } else {
        return static_cast<const float*>(w)[idx];
    }
}

// Block-attention residual over [stack; cur] for up to MAX_ROWS rows and
// exactly NQ queries. Each row is unweighted-RMS-normalised with `eps`,
// each query scores the normalised rows at 1/sqrt(hidden), softmaxes over
// rows, and mixes the normalised rows into its output. The query count is a
// template argument so the per-query accumulators stay in registers.
//
// Two-pass design:
//   Pass 1 reads each stack row once to accumulate its sum-of-squares and its
//   unnormalised dot products with all NQ queries simultaneously,
//   exploiting `dot(row * inv_rms, q) = inv_rms * dot(row, q)`.
//   Pass 2 reads each stack row once to accumulate all NQ outputs.
template <int MAX_ROWS, int NQ>
__device__ __forceinline__ void block_residual_compute_weights(
    const float* __restrict__ stack,
    const float* __restrict__ cur_t,
    const float* __restrict__ queries,
    float eps,
    int rows,
    int hidden,
    int64_t stack_row_stride,
    int t,
    bool vec4_p1,
    float (*weights)[MAX_ROWS],
    float* inv_rms
) {
    // Up to 32 warps (1024 threads); the block size decides how many there are.
    const int num_warps = blockDim.x >> 5;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float warp_buf[32][NQ + 1];
    const float scale = rsqrtf((float)hidden);

    // Pass 1: assign at least one warp per boundary row so all rows run concurrently.
    const int warps_per_row = num_warps / rows;
    const int r = warp / warps_per_row;
    const int w_in_row = warp - r * warps_per_row;
    if (r < rows) {
        const float* row_ptr = (r < rows - 1)
            ? (stack + (int64_t)r * stack_row_stride + (int64_t)t * hidden)
            : cur_t;
        float sum_sq = 0.0f;
        float dots[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            dots[q] = 0.0f;
        }
        if (vec4_p1) {
            const int hidden4 = hidden >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            for (int i4 = w_in_row * 32 + lane; i4 < hidden4; i4 += warps_per_row * 32) {
                float4 v = row4[i4];
                sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                #pragma unroll
                for (int q = 0; q < NQ; ++q) {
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
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    dots[q] = fmaf(v, queries[(int64_t)q * hidden + i], dots[q]);
                }
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) {
            warp_buf[warp][0] = sum_sq;
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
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
            float total_dot[NQ];
            for (int q = 0; q < NQ; ++q) {
                total_dot[q] = 0.0f;
            }
            const int w0 = row * warps_per_row;
            for (int w = 0; w < warps_per_row; ++w) {
                total_sq += warp_buf[w0 + w][0];
                for (int q = 0; q < NQ; ++q) {
                    total_dot[q] += warp_buf[w0 + w][q + 1];
                }
            }
            float ir = rsqrtf(total_sq / (float)hidden + eps);
            inv_rms[row] = ir;
            for (int q = 0; q < NQ; ++q) {
                weights[q][row] = total_dot[q] * ir * scale;
            }
        }
        for (int q = 0; q < NQ; ++q) {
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
}

// Where the mixed rows go. With `count == 0` query q writes `outs` at
// `q * out_query_stride`; otherwise destination d receives query `d % NQ`,
// which lets one query feed several consumers (Q, K and V inputs) without a
// copy per consumer. Every destination is `[n_tokens, hidden]`.
struct BlockResidualDsts {
    float* outs;
    int64_t out_query_stride;
    float* dst[3];
    int count;
};

template <int NQ>
__device__ __forceinline__ void block_residual_store4(
    const BlockResidualDsts& d, const float4 (&acc)[NQ], int64_t at4
) {
    if (d.count == 0) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            reinterpret_cast<float4*>(d.outs + (int64_t)q * d.out_query_stride)[at4] = acc[q];
        }
        return;
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < d.count) {
            reinterpret_cast<float4*>(d.dst[k])[at4] = acc[k % NQ];
        }
    }
}

template <int NQ>
__device__ __forceinline__ void block_residual_store1(
    const BlockResidualDsts& d, const float (&acc)[NQ], int64_t at
) {
    if (d.count == 0) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            d.outs[(int64_t)q * d.out_query_stride + at] = acc[q];
        }
        return;
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < d.count) {
            d.dst[k][at] = acc[k % NQ];
        }
    }
}

template <int MAX_ROWS, int NQ>
__global__ void block_residual_multi_f32_kernel(
    const float* __restrict__ stack,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    BlockResidualDsts dsts,
    float eps,
    int rows,
    int hidden,
    int64_t stack_row_stride
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float inv_rms[MAX_ROWS];
    __shared__ float weights[NQ][MAX_ROWS];

    const float* cur_t = cur + (int64_t)t * hidden;
    const bool vec4_p1 = ((hidden & 3) == 0) && ((stack_row_stride & 3) == 0)
        && (((uintptr_t)cur & 15) == 0) && (((uintptr_t)queries & 15) == 0)
        && (rows <= 1 || (((uintptr_t)stack & 15) == 0));
    bool dst_aligned = dsts.count == 0
        ? ((dsts.out_query_stride & 3) == 0) && (((uintptr_t)dsts.outs & 15) == 0)
        : true;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        dst_aligned = dst_aligned && (k >= dsts.count || (((uintptr_t)dsts.dst[k] & 15) == 0));
    }
    const bool vec4_p2 = vec4_p1 && dst_aligned;

    MANTLE_PDL_WAIT();
    block_residual_compute_weights<MAX_ROWS, NQ>(
        stack, cur_t, queries, eps, rows, hidden, stack_row_stride, t, vec4_p1, weights, inv_rms);

    // Pass 2: one read of each row accumulates all NQ outputs.
    if (vec4_p2) {
        const int hidden4 = hidden >> 2;
        const int64_t base4 = (int64_t)t * hidden4;
        for (int i4 = tid; i4 < hidden4; i4 += blockDim.x) {
            float4 acc[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int row = 0; row < rows; ++row) {
                const float* row_ptr = (row < rows - 1)
                    ? (stack + (int64_t)row * stack_row_stride + (int64_t)t * hidden)
                    : cur_t;
                float4 v = reinterpret_cast<const float4*>(row_ptr)[i4];
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    float w = weights[q][row];
                    acc[q].x = fmaf(w, v.x, acc[q].x);
                    acc[q].y = fmaf(w, v.y, acc[q].y);
                    acc[q].z = fmaf(w, v.z, acc[q].z);
                    acc[q].w = fmaf(w, v.w, acc[q].w);
                }
            }
            block_residual_store4<NQ>(dsts, acc, base4 + i4);
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            float acc[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                acc[q] = 0.0f;
            }
            for (int row = 0; row < rows; ++row) {
                const float* row_ptr = (row < rows - 1)
                    ? (stack + (int64_t)row * stack_row_stride + (int64_t)t * hidden)
                    : cur_t;
                float v = row_ptr[i];
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    acc[q] = fmaf(weights[q][row], v, acc[q]);
                }
            }
            block_residual_store1<NQ>(dsts, acc, (int64_t)t * hidden + i);
        }
    }
    MANTLE_PDL_TRIGGER();
}

// One block per decode row. Element i = tid + k * blockDim stays in a
// register from the mix through the norm, so the row is never read back, and
// for a fixed k one warp owns 32 consecutive elements: exactly one int8 block.
template <int MAX_ROWS, int K>
__global__ void block_residual_rmsnorm_quant_f32_kernel(
    const float* __restrict__ stack,
    const float* __restrict__ cur,
    const float* __restrict__ query,
    float* __restrict__ normed_out,
    float* __restrict__ raw_out,
    const float* __restrict__ norm_weight,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    float res_eps,
    float norm_eps,
    int rows,
    int hidden,
    int64_t stack_row_stride
) {
    const int tid = threadIdx.x;
    __shared__ float inv_rms[MAX_ROWS];
    __shared__ float weights[1][MAX_ROWS];
    __shared__ float red_buf[32];

    const bool vec4_p1 = ((hidden & 3) == 0) && ((stack_row_stride & 3) == 0)
        && (((uintptr_t)cur & 15) == 0) && (((uintptr_t)query & 15) == 0)
        && (rows <= 1 || (((uintptr_t)stack & 15) == 0));

    MANTLE_PDL_WAIT();
    block_residual_compute_weights<MAX_ROWS, 1>(
        stack, cur, query, res_eps, rows, hidden, stack_row_stride, 0, vec4_p1, weights, inv_rms);

    float acc[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        acc[k] = 0.0f;
    }
    for (int row = 0; row < rows; ++row) {
        const float* row_ptr = (row < rows - 1) ? (stack + (int64_t)row * stack_row_stride) : cur;
        const float w = weights[0][row];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int i = tid + k * blockDim.x;
            if (i < hidden) {
                acc[k] = fmaf(w, row_ptr[i], acc[k]);
            }
        }
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * blockDim.x;
        if (i < hidden && raw_out != nullptr) {
            raw_out[i] = acc[k];
        }
        sum_sq += acc[k] * acc[k];
    }
    const float total_sq = block_reduce_sum(sum_sq, red_buf);
    const float norm_scale = rsqrtf(total_sq / (float)hidden + norm_eps);

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * blockDim.x;
        const int valid = i < hidden;
        float val = 0.0f;
        if (valid) {
            val = acc[k] * norm_scale * norm_weight[i];
            normed_out[i] = val;
        }
        if (xq != nullptr) {
            const int warp_base = k * blockDim.x + (tid & ~31);
            if (warp_base < hidden) {
                mantle_quantize_block_32(val, valid, tid & 31, xq, xs, warp_base >> 5);
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

template <bool IsBf16>
__device__ __forceinline__ void mg_down_slot(
    float* __restrict__ out_rank,
    const float* __restrict__ input,
    const float* __restrict__ msg,
    const void* __restrict__ w_down,
    float eps,
    int hidden,
    int r
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(2 * hidden);

    float sum_a = 0.0f;
    float sum_b = 0.0f;
    float dot_a = 0.0f;
    float dot_b = 0.0f;
    if constexpr (IsBf16) {
        const uint16_t* wa = static_cast<const uint16_t*>(w_down) + row_off;
        const uint16_t* wb = wa + hidden;
        if ((hidden & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(msg) |
               reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(wb)) & 15u) == 0)) {
            const int n8 = hidden >> 3;
            const float4* iv = reinterpret_cast<const float4*>(input);
            const float4* mv = reinterpret_cast<const float4*>(msg);
            const uint4* wav = reinterpret_cast<const uint4*>(wa);
            const uint4* wbv = reinterpret_cast<const uint4*>(wb);
            for (int i8 = tid; i8 < n8; i8 += blockDim.x) {
                const float4 a0 = __ldg(iv + i8 * 2);
                const float4 a1 = __ldg(iv + i8 * 2 + 1);
                const float4 b0 = __ldg(mv + i8 * 2);
                const float4 b1 = __ldg(mv + i8 * 2 + 1);
                const uint4 wa8 = __ldg(wav + i8);
                const uint4 wb8 = __ldg(wbv + i8);
                sum_a += a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
                         a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
                sum_b += b0.x * b0.x + b0.y * b0.y + b0.z * b0.z + b0.w * b0.w +
                         b1.x * b1.x + b1.y * b1.y + b1.z * b1.z + b1.w * b1.w;
                auto bf_lo = [](uint32_t p) { return __uint_as_float((p & 0xffffu) << 16); };
                auto bf_hi = [](uint32_t p) { return __uint_as_float(p & 0xffff0000u); };
                dot_a = fmaf(bf_lo(wa8.x), a0.x, dot_a);
                dot_a = fmaf(bf_hi(wa8.x), a0.y, dot_a);
                dot_a = fmaf(bf_lo(wa8.y), a0.z, dot_a);
                dot_a = fmaf(bf_hi(wa8.y), a0.w, dot_a);
                dot_a = fmaf(bf_lo(wa8.z), a1.x, dot_a);
                dot_a = fmaf(bf_hi(wa8.z), a1.y, dot_a);
                dot_a = fmaf(bf_lo(wa8.w), a1.z, dot_a);
                dot_a = fmaf(bf_hi(wa8.w), a1.w, dot_a);
                dot_b = fmaf(bf_lo(wb8.x), b0.x, dot_b);
                dot_b = fmaf(bf_hi(wb8.x), b0.y, dot_b);
                dot_b = fmaf(bf_lo(wb8.y), b0.z, dot_b);
                dot_b = fmaf(bf_hi(wb8.y), b0.w, dot_b);
                dot_b = fmaf(bf_lo(wb8.z), b1.x, dot_b);
                dot_b = fmaf(bf_hi(wb8.z), b1.y, dot_b);
                dot_b = fmaf(bf_lo(wb8.w), b1.z, dot_b);
                dot_b = fmaf(bf_hi(wb8.w), b1.w, dot_b);
            }
        } else {
            for (int i = tid; i < hidden; i += blockDim.x) {
                float va = input[i];
                float vb = msg[i];
                sum_a += va * va;
                sum_b += vb * vb;
                dot_a = fmaf(mg_read_w<true>(w_down, row_off + static_cast<size_t>(i)), va, dot_a);
                dot_b = fmaf(
                    mg_read_w<true>(w_down, row_off + static_cast<size_t>(hidden + i)), vb, dot_b);
            }
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            float va = input[i];
            float vb = msg[i];
            sum_a += va * va;
            sum_b += vb * vb;
            dot_a = fmaf(mg_read_w<false>(w_down, row_off + static_cast<size_t>(i)), va, dot_a);
            dot_b = fmaf(
                mg_read_w<false>(w_down, row_off + static_cast<size_t>(hidden + i)), vb, dot_b);
        }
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
__global__ void message_gate_down_kernel(
    float* __restrict__ out_rank,
    const float* __restrict__ input,
    const float* __restrict__ msg,
    const void* __restrict__ w_down,
    float eps,
    int hidden
) {
    MANTLE_PDL_WAIT();
    mg_down_slot<IsBf16>(out_rank, input, msg, w_down, eps, hidden, blockIdx.x);
    MANTLE_PDL_TRIGGER();
}

struct MessageGateBatch3Params {
    float* out_rank;
    float* in0;
    float* in1;
    float* in2;
    const float* message;
    const void* wd0;
    const void* wd1;
    const void* wd2;
    const void* wf0;
    const void* wf1;
    const void* wf2;
    const void* wg0;
    const void* wg1;
    const void* wg2;
    float eps;
    int hidden;
    int rank;
};

template <bool IsBf16>
__global__ void message_gate_down_batch3_kernel(MessageGateBatch3Params p) {
    const int s = blockIdx.y;
    float* in_ptr = (s == 0) ? p.in0 : ((s == 1) ? p.in1 : p.in2);
    const void* wd_ptr = (s == 0) ? p.wd0 : ((s == 1) ? p.wd1 : p.wd2);
    MANTLE_PDL_WAIT();
    mg_down_slot<IsBf16>(
        p.out_rank + static_cast<size_t>(s) * p.rank,
        in_ptr,
        p.message + static_cast<size_t>(s) * p.hidden,
        wd_ptr,
        p.eps,
        p.hidden,
        blockIdx.x);
    MANTLE_PDL_TRIGGER();
}

__device__ __forceinline__ float stream_mix_bf16_dot8(
    uint4 w, float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    float d = 0.0f;
    d = fmaf(__uint_as_float((w.x & 0xffffu) << 16), x0, d);
    d = fmaf(__uint_as_float(w.x & 0xffff0000u), x1, d);
    d = fmaf(__uint_as_float((w.y & 0xffffu) << 16), x2, d);
    d = fmaf(__uint_as_float(w.y & 0xffff0000u), x3, d);
    d = fmaf(__uint_as_float((w.z & 0xffffu) << 16), x4, d);
    d = fmaf(__uint_as_float(w.z & 0xffff0000u), x5, d);
    d = fmaf(__uint_as_float((w.w & 0xffffu) << 16), x6, d);
    d = fmaf(__uint_as_float(w.w & 0xffff0000u), x7, d);
    return d;
}

template <bool IsBf16>
__device__ __forceinline__ float mg_up_blend_row(
    const float* __restrict__ input,
    const float* __restrict__ msg,
    const float* __restrict__ s_rank,
    const void* __restrict__ w_forget,
    const void* __restrict__ w_gain,
    int i,
    int rank,
    int lane
) {
    const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(rank);
    float f_acc = 0.0f;
    float g_acc = 0.0f;
    if constexpr (IsBf16) {
        const uint16_t* wf = static_cast<const uint16_t*>(w_forget) + row_off;
        const uint16_t* wg = static_cast<const uint16_t*>(w_gain) + row_off;
        if ((rank & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(wf) | reinterpret_cast<uintptr_t>(wg)) & 15u) == 0)) {
            const int r8 = rank >> 3;
            const uint4* wf8 = reinterpret_cast<const uint4*>(wf);
            const uint4* wg8 = reinterpret_cast<const uint4*>(wg);
            for (int k8 = lane; k8 < r8; k8 += 32) {
                const uint4 fp = __ldg(wf8 + k8);
                const uint4 gp = __ldg(wg8 + k8);
                const float4 r0 = *reinterpret_cast<const float4*>(s_rank + k8 * 8);
                const float4 r1 = *reinterpret_cast<const float4*>(s_rank + k8 * 8 + 4);
                f_acc += stream_mix_bf16_dot8(fp, r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w);
                g_acc += stream_mix_bf16_dot8(gp, r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w);
            }
        } else {
            for (int r = lane; r < rank; r += 32) {
                float rk = s_rank[r];
                f_acc = fmaf(mg_read_w<true>(w_forget, row_off + r), rk, f_acc);
                g_acc = fmaf(mg_read_w<true>(w_gain, row_off + r), rk, g_acc);
            }
        }
    } else {
        for (int r = lane; r < rank; r += 32) {
            float rk = s_rank[r];
            f_acc = fmaf(mg_read_w<false>(w_forget, row_off + r), rk, f_acc);
            g_acc = fmaf(mg_read_w<false>(w_gain, row_off + r), rk, g_acc);
        }
    }
    f_acc = warp_reduce_sum(f_acc);
    g_acc = warp_reduce_sum(g_acc);
    if (lane == 0) {
        return (1.0f - tanhf(f_acc)) * input[i] + tanhf(g_acc) * msg[i];
    }
    return 0.0f;
}

template <bool IsBf16>
__device__ __forceinline__ void mg_up_blend_slot(
    float* __restrict__ input,
    const float* __restrict__ msg,
    const float* __restrict__ rank_in,
    const void* __restrict__ w_forget,
    const void* __restrict__ w_gain,
    int hidden,
    int rank
) {
    __shared__ __align__(16) float s_rank[256];
    const int tid = threadIdx.x;
    for (int r = tid; r < rank; r += blockDim.x) {
        s_rank[r] = rank_in[r];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i = blockIdx.x * 4 + warp;
    if (i >= hidden) return;

    const float blended = mg_up_blend_row<IsBf16>(
        input, msg, s_rank, w_forget, w_gain, i, rank, lane);
    if (lane == 0) {
        input[i] = blended;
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
    MANTLE_PDL_WAIT();
    mg_up_blend_slot<IsBf16>(input, msg, rank_in, w_forget, w_gain, hidden, rank);
    MANTLE_PDL_TRIGGER();
}

template <bool IsBf16>
__global__ void message_gate_up_blend_batch3_kernel(MessageGateBatch3Params p) {
    const int s = blockIdx.y;
    float* in_ptr = (s == 0) ? p.in0 : ((s == 1) ? p.in1 : p.in2);
    const void* wf_ptr = (s == 0) ? p.wf0 : ((s == 1) ? p.wf1 : p.wf2);
    const void* wg_ptr = (s == 0) ? p.wg0 : ((s == 1) ? p.wg1 : p.wg2);
    MANTLE_PDL_WAIT();
    mg_up_blend_slot<IsBf16>(
        in_ptr,
        p.message + static_cast<size_t>(s) * p.hidden,
        p.out_rank + static_cast<size_t>(s) * p.rank,
        wf_ptr,
        wg_ptr,
        p.hidden,
        p.rank);
    MANTLE_PDL_TRIGGER();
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

    MANTLE_PDL_WAIT();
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
    MANTLE_PDL_TRIGGER();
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
    MANTLE_PDL_WAIT();
    int pos = (pos_ptr ? *pos_ptr : start_pos) + t;
    float ratio = fmaxf((float)(pos + 1) / (float)floor_pos, 1.0f);
    float scale = 1.0f + alpha * logf(ratio);

    const float* s_row = src + (int64_t)t * width;
    float* d_row = dst + (int64_t)t * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        d_row[i] = s_row[i] * scale;
    }
    MANTLE_PDL_TRIGGER();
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

    MANTLE_PDL_WAIT();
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
    MANTLE_PDL_TRIGGER();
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

    MANTLE_PDL_WAIT();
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
    MANTLE_PDL_TRIGGER();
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
    MANTLE_PDL_WAIT();
    if (i < n) {
        dst[i] = (1.0f - tanhf(forget[i])) * hidden[i] + tanhf(gain[i]) * message[message_offset + i];
    }
    MANTLE_PDL_TRIGGER();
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
    MANTLE_PDL_WAIT();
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
    MANTLE_PDL_TRIGGER();
}

template <bool BF16, typename WeightPtr>
int launch_message_gate_down(
    float* out_rank,
    const float* input,
    const float* message,
    int64_t message_offset,
    WeightPtr w_down,
    float eps,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!out_rank || !input || !message || message_offset < 0 || !w_down ||
        hidden <= 0 || rank <= 0) {
        return cudaErrorInvalidValue;
    }
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(rank), dim3(256), 0, message_gate_down_kernel<BF16>,
        out_rank, input, message + message_offset, w_down, eps, hidden));
}

template <bool BF16, typename WeightPtr>
int launch_message_gate_up_blend(
    float* input,
    const float* message,
    int64_t message_offset,
    const float* rank_in,
    WeightPtr w_forget,
    WeightPtr w_gain,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!input || !message || message_offset < 0 || !rank_in || !w_forget || !w_gain ||
        hidden <= 0 || rank <= 0 || rank > 256) {
        return cudaErrorInvalidValue;
    }
    int grid = (hidden + 3) / 4;
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid), dim3(128), 0, message_gate_up_blend_kernel<BF16>,
        input, message + message_offset, rank_in, w_forget, w_gain, hidden, rank));
}


// BF16 stream_mix decode fusion. Swift-Qwen4 keeps `mixer.down`, `mixer.up`
// and `mixer.inject` in DenseBf16, so the DenseBf16 resident stages every
// activation through a f32->bf16 copy and a cuBLAS matvec. These kernels read
// the f32 activation directly against the bf16 weight rows.
__device__ __forceinline__ float stream_mix_bf16_dot_f32(
    const uint16_t* __restrict__ row,
    const float* __restrict__ x,
    int width,
    float* warp_buf
) {
    float partial = 0.0f;
    if ((width & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0) {
        const uint4* wv = reinterpret_cast<const uint4*>(row);
        const float4* xv = reinterpret_cast<const float4*>(x);
        const int n8 = width >> 3;
        for (int i8 = threadIdx.x; i8 < n8; i8 += blockDim.x) {
            const uint4 w = __ldg(wv + i8);
            const float4 lo = __ldg(xv + i8 * 2);
            const float4 hi = __ldg(xv + i8 * 2 + 1);
            partial += stream_mix_bf16_dot8(w, lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
        }
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            partial = fmaf(mg_read_w<true>(row, static_cast<size_t>(i)), __ldg(x + i), partial);
        }
    }
    return block_reduce_sum(partial, warp_buf);
}

// One block per weight row: `blockIdx.x < inj_blocks` computes an inject row
// (`2 * sigmoid(v / streams)`), the rest a down row (`silu(v / streams)`).
__global__ void stream_mix_down_inject_bf16_kernel(
    float* __restrict__ down_out,
    float* __restrict__ inject_out,
    const uint16_t* __restrict__ down_bf16,
    const uint16_t* __restrict__ inject_bf16,
    const float* __restrict__ normed,
    int width,
    int streams,
    int inj_blocks
) {
    __shared__ float warp_buf[32];
    MANTLE_PDL_WAIT();
    const int b = static_cast<int>(blockIdx.x);
    const float inv_streams = 1.0f / static_cast<float>(streams);
    if (b < inj_blocks) {
        const float total = stream_mix_bf16_dot_f32(
            inject_bf16 + static_cast<size_t>(b) * width, normed, width, warp_buf);
        if (threadIdx.x == 0) {
            inject_out[b] = 2.0f / (1.0f + expf(-total * inv_streams));
        }
    } else {
        const int row = b - inj_blocks;
        const float total = stream_mix_bf16_dot_f32(
            down_bf16 + static_cast<size_t>(row) * width, normed, width, warp_buf);
        if (threadIdx.x == 0) {
            const float v = total * inv_streams;
            down_out[row] = v / (1.0f + expf(-v));
        }
    }
    MANTLE_PDL_TRIGGER();
}

inline int bf16_stream_mix_sm_count() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        int sm = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            cached = sm;
        } else {
            cached = 0;
        }
    }
    return cached;
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_cluster_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    int cluster_x,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args
) {
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = cluster_x;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
}

// Fused BF16 `mixer.up` + `stream_mix_reduce` (+ optional int8 quantise).
// Default `COLS_PER_CTA == 32` covers 32 output columns per block (8 warps x 4
// cols/warp) so quantisation runs in one warp. `COLS_PER_CTA == 8` assigns 1
// warp per column for 4x higher CTA occupancy on wide GPUs; with
// `CLUSTER_QUANT == true` on Hopper (`sm_90+`), a 4-CTA cluster reduces block
// `amax` through DSMEM to produce bit-identical Q8 outputs.
template <int COLS_PER_CTA = 32, bool CLUSTER_QUANT = false>
__global__ void stream_mix_up_reduce_quant_bf16_kernel(
    float* __restrict__ mixed,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    const float* __restrict__ low,
    const float* __restrict__ normed,
    const uint16_t* __restrict__ up_bf16,
    int hidden,
    int rank,
    int streams
) {
    static_assert(COLS_PER_CTA == 32 || COLS_PER_CTA == 8);
    static_assert(!CLUSTER_QUANT || COLS_PER_CTA == 8);
    constexpr int WARPS = 8;
    constexpr int COLS_PER_WARP = COLS_PER_CTA / WARPS;
    __shared__ __align__(16) float s_low[512];
    __shared__ float s_out[COLS_PER_CTA];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.x) * COLS_PER_CTA;
    MANTLE_PDL_WAIT();
    for (int i = tid; i < rank; i += WARPS * 32) {
        s_low[i] = __ldg(low + i);
    }
    __syncthreads();
    const bool vec8 = (rank & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(up_bf16) & 15u) == 0);
    for (int j = 0; j < COLS_PER_WARP; ++j) {
        const int c = warp * COLS_PER_WARP + j;
        const int col = col_base + c;
        if (col >= hidden) continue;
        float acc = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const size_t row = static_cast<size_t>(s) * hidden + col;
            const uint16_t* wrow = up_bf16 + row * rank;
            float dot = 0.0f;
            if (vec8) {
                const uint4* wv = reinterpret_cast<const uint4*>(wrow);
                const int n8 = rank >> 3;
                for (int i8 = lane; i8 < n8; i8 += 32) {
                    const uint4 w = __ldg(wv + i8);
                    const float* lp = s_low + i8 * 8;
                    const float4 l0 = *reinterpret_cast<const float4*>(lp);
                    const float4 l1 = *reinterpret_cast<const float4*>(lp + 4);
                    dot += stream_mix_bf16_dot8(
                        w, l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w);
                }
            } else {
                for (int k = lane; k < rank; k += 32) {
                    dot = fmaf(mg_read_w<true>(wrow, k), s_low[k], dot);
                }
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                acc += (1.0f / (1.0f + expf(-dot))) * __ldg(normed + row);
            }
        }
        if (lane == 0) {
            const float v = acc / static_cast<float>(streams);
            if constexpr (COLS_PER_CTA == 8 && !CLUSTER_QUANT) {
                mixed[col] = v;
            } else if constexpr (CLUSTER_QUANT) {
                s_out[c] = v;
                mixed[col] = v;
            } else {
                s_out[c] = v;
            }
        }
    }
    if constexpr (CLUSTER_QUANT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        __shared__ float s_amax;
        namespace cg = cooperative_groups;
        cg::cluster_group cluster = cg::this_cluster();
        __syncthreads();
        if (warp == 0) {
            float local_amax = 0.0f;
            if (lane < COLS_PER_CTA) {
                const int col = col_base + lane;
                local_amax = (col < hidden) ? fabsf(s_out[lane]) : 0.0f;
            }
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, offset));
            }
            if (lane == 0) {
                s_amax = local_amax;
            }
        }
        __syncthreads();
        cluster.sync();
        if (warp == 0 && lane < COLS_PER_CTA) {
            float g_amax = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float* peer_amax = cluster.map_shared_rank(&s_amax, r);
                g_amax = fmaxf(g_amax, *peer_amax);
            }
            const float d = (g_amax > 0.0f) ? (g_amax * (1.0f / 127.0f)) : 0.0f;
            const int col = col_base + lane;
            const bool valid = (col < hidden);
            int quantized = 0;
            if (d > 0.0f && valid) {
                const float scaled = s_out[lane] * (1.0f / d);
                quantized = __float2int_rn(scaled);
                quantized = max(-127, min(127, quantized));
            }
            const int blk = static_cast<int>(blockIdx.x) >> 2;
            const int rank_in_cluster = static_cast<int>(cluster.block_rank());
            out_xq[static_cast<size_t>(blk) * 32 + rank_in_cluster * COLS_PER_CTA + lane] =
                valid ? static_cast<int8_t>(quantized) : static_cast<int8_t>(0);
            if (rank_in_cluster == 0 && lane == 0) {
                out_xs[blk] = d;
            }
        }
        cluster.sync();
#endif
    } else if constexpr (COLS_PER_CTA == 32) {
        __syncthreads();
        if (warp == 0) {
            const int col = col_base + lane;
            const float v = (col < hidden) ? s_out[lane] : 0.0f;
            if (col < hidden) {
                mixed[col] = v;
            }
            if (out_xq != nullptr) {
                mantle_quantize_block_32(v, col < hidden, lane, out_xq, out_xs, col_base >> 5);
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

constexpr int kMgNormMaxCoopCtas = 128;
__device__ float g_mg_norm_sum_sq[2] = {0.0f, 0.0f};
__device__ uint32_t g_mg_norm_epoch = 0u;

// Fused MessageGateUpBlend + RMSNorm + optional Q8 quantisation.
// Each CTA owns a contiguous span of 32-element Q8 blocks so quantisation stays
// local to a single warp.
//   SYNC_MODE == 0: single-CTA fallback (small hidden or no coop launch).
//   SYNC_MODE == 1: Hopper (sm_90+) 8-CTA Thread Block Cluster via DSMEM.
//   SYNC_MODE == 2: multi-CTA cooperative grid (< sm_90) via ping-pong scalar.
template <bool IsBf16, int SYNC_MODE, int SMEM_CAP>
__global__ void message_gate_up_blend_rmsnorm_quant_kernel(
    float* __restrict__ input,
    float* __restrict__ norm_out,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    const float* __restrict__ msg,
    const float* __restrict__ rank_vec,
    const void* __restrict__ w_forget,
    const void* __restrict__ w_gain,
    const float* __restrict__ norm_w,
    float eps,
    int hidden,
    int rank
) {
    __shared__ __align__(16) float s_rank[256];
    __shared__ float s_blended[SMEM_CAP];
    __shared__ float s_warp_sq[32];
    __shared__ float s_sum_sq;
    __shared__ float s_inv_rms;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    const int n_ctas = (SYNC_MODE == 1) ? 8 : ((SYNC_MODE == 2) ? static_cast<int>(gridDim.x) : 1);
    const int cta_rank = (SYNC_MODE == 0) ? 0 : static_cast<int>(blockIdx.x);
    const uint32_t slot = (SYNC_MODE == 2) ? (g_mg_norm_epoch & 1u) : 0u;
    const int n_blocks32 = (hidden + 31) >> 5;
    const int blks_per_cta = (n_blocks32 + n_ctas - 1) / n_ctas;
    const int cta_blk_start = cta_rank * blks_per_cta;
    const int cta_blk_end = min(cta_blk_start + blks_per_cta, n_blocks32);
    const int col_start = cta_blk_start << 5;
    const int col_end = min(cta_blk_end << 5, hidden);
    const int local_n = (col_end > col_start) ? (col_end - col_start) : 0;
    const bool use_smem = (local_n <= SMEM_CAP);

    MANTLE_PDL_WAIT();
    if constexpr (SYNC_MODE == 2) {
        if (cta_rank == 0 && tid == 0) {
            g_mg_norm_sum_sq[slot ^ 1u] = 0.0f;
        }
    }
    for (int r = tid; r < rank; r += blockDim.x) {
        s_rank[r] = __ldg(rank_vec + r);
    }
    __syncthreads();

    float local_sum_sq = 0.0f;
    for (int local_i = warp; local_i < local_n; local_i += num_warps) {
        const int i = col_start + local_i;
        const float blended = mg_up_blend_row<IsBf16>(
            input, msg, s_rank, w_forget, w_gain, i, rank, lane);
        if (lane == 0) {
            if (use_smem) {
                s_blended[local_i] = blended;
            } else {
                input[i] = blended;
            }
            local_sum_sq = fmaf(blended, blended, local_sum_sq);
        }
    }

    if (lane == 0) {
        s_warp_sq[warp] = local_sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < num_warps) ? s_warp_sq[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            if constexpr (SYNC_MODE == 1) {
                s_sum_sq = v;
            } else if constexpr (SYNC_MODE == 2) {
                atomicAdd(&g_mg_norm_sum_sq[slot], v);
            } else {
                s_inv_rms = rsqrtf(v / static_cast<float>(hidden) + eps);
            }
        }
    }

    float inv_rms = 0.0f;
    if constexpr (SYNC_MODE == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        namespace cg = cooperative_groups;
        cg::cluster_group cluster = cg::this_cluster();
        cluster.sync();
        if (tid == 0) {
            float total_sq = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                total_sq += *cluster.map_shared_rank(&s_sum_sq, r);
            }
            s_inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
        }
        cluster.sync();
#else
        __syncthreads();
        if (tid == 0) {
            s_inv_rms = rsqrtf(s_sum_sq / static_cast<float>(hidden) + eps);
        }
        __syncthreads();
#endif
        inv_rms = s_inv_rms;
    } else if constexpr (SYNC_MODE == 2) {
        namespace cg = cooperative_groups;
        cg::this_grid().sync();
        inv_rms = rsqrtf(g_mg_norm_sum_sq[slot] / static_cast<float>(hidden) + eps);
        if (cta_rank == 0 && tid == 0) {
            g_mg_norm_epoch = slot ^ 1u;
        }
    } else {
        __syncthreads();
        inv_rms = s_inv_rms;
    }

    const int n_local_blks = (cta_blk_end > cta_blk_start) ? (cta_blk_end - cta_blk_start) : 0;
    for (int b = warp; b < n_local_blks; b += num_warps) {
        const int blk = cta_blk_start + b;
        const int i = (blk << 5) + lane;
        const int valid = i < hidden;
        float val = 0.0f;
        if (valid) {
            const float x = use_smem ? s_blended[(b << 5) + lane] : input[i];
            if (use_smem) {
                input[i] = x;
            }
            val = x * inv_rms * __ldg(norm_w + i);
            norm_out[i] = val;
        }
        if (xq != nullptr) {
            mantle_quantize_block_32(val, valid, lane, xq, xs, blk);
        }
    }
    MANTLE_PDL_TRIGGER();
}

template <bool BF16>
inline int mg_norm_coop_max_ctas() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        int coop = 0;
        int sm = bf16_stream_mix_sm_count();
        int bpsm = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess &&
            coop != 0 && sm > 0 &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &bpsm, message_gate_up_blend_rmsnorm_quant_kernel<BF16, 2, 256>, 256, 0) ==
                cudaSuccess &&
            bpsm > 0) {
            const int max_ctas = sm * bpsm;
            cached = (max_ctas > kMgNormMaxCoopCtas) ? kMgNormMaxCoopCtas : max_ctas;
        } else {
            cached = 0;
        }
    }
    return cached;
}

template <bool BF16, typename WeightPtr>
int launch_message_gate_up_blend_rmsnorm_quant(
    float* input,
    float* norm_out,
    int8_t* xq,
    float* xs,
    const float* message_all,
    int message_offset,
    const float* rank_vec,
    WeightPtr w_forget,
    WeightPtr w_gain,
    const float* norm_w,
    float eps,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    if (!input || !norm_out || !message_all || message_offset < 0 || !rank_vec ||
        !w_forget || !w_gain || !norm_w || hidden <= 0 || rank <= 0 || rank > 256) {
        return cudaErrorInvalidValue;
    }
    if (xq && !xs) {
        return cudaErrorInvalidValue;
    }
    const float* msg = message_all + static_cast<size_t>(message_offset);
    if (mantle_device_cc_at_least<9>()) {
        return static_cast<int>(launch_cluster_pdl(
            stream, dim3(8), dim3(512), 8,
            message_gate_up_blend_rmsnorm_quant_kernel<BF16, 1, 1024>,
            input, norm_out, xq, xs, msg, rank_vec, w_forget, w_gain, norm_w, eps, hidden, rank));
    }
    const int n_blocks32 = (hidden + 31) >> 5;
    const int max_coop = mg_norm_coop_max_ctas<BF16>();
    if (n_blocks32 > 1 && max_coop >= 2) {
        const int grid = (n_blocks32 < max_coop) ? n_blocks32 : max_coop;
        const void* wf_void = static_cast<const void*>(w_forget);
        const void* wg_void = static_cast<const void*>(w_gain);
        void* args[] = {
            &input, &norm_out, &xq, &xs, &msg, &rank_vec,
            &wf_void, &wg_void, &norm_w, &eps, &hidden, &rank
        };
        return static_cast<int>(cudaLaunchCooperativeKernel(
            reinterpret_cast<void*>(message_gate_up_blend_rmsnorm_quant_kernel<BF16, 2, 256>),
            dim3(grid), dim3(256), args, 0, stream));
    }
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(1), dim3(512), 0,
        message_gate_up_blend_rmsnorm_quant_kernel<BF16, 0, 4096>,
        input, norm_out, xq, xs, msg, rank_vec, w_forget, w_gain, norm_w, eps, hidden, rank));
}

} // namespace

extern "C" {

int mantleCudaBlockResidualMultiF32(
    const float* stack,
    const float* cur,
    const float* queries,
    float* outs,
    float* dst0,
    float* dst1,
    float* dst2,
    int dst_count,
    float eps,
    int rows,
    int n_queries,
    int n_tokens,
    int hidden,
    int64_t stack_row_stride,
    int64_t out_query_stride,
    cudaStream_t stream
) {
    if (!cur || !queries || rows <= 0 || rows > 16 || n_queries <= 0 || n_queries > 4 ||
        n_tokens <= 0 || hidden <= 0 || dst_count < 0 || dst_count > 3) {
        return cudaErrorInvalidValue;
    }
    if (rows > 1 && !stack) {
        return cudaErrorInvalidValue;
    }
    BlockResidualDsts dsts{outs, out_query_stride, {dst0, dst1, dst2}, dst_count};
    if (dst_count == 0 ? !outs : (!dst0 || (dst_count > 1 && !dst1) || (dst_count > 2 && !dst2))) {
        return cudaErrorInvalidValue;
    }
    switch (n_queries) {
    case 1:
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(n_tokens), dim3(512), 0, block_residual_multi_f32_kernel<16, 1>,
            stack, cur, queries, dsts, eps, rows, hidden, stack_row_stride));
    case 2:
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(n_tokens), dim3(512), 0, block_residual_multi_f32_kernel<16, 2>,
            stack, cur, queries, dsts, eps, rows, hidden, stack_row_stride));
    case 3:
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(n_tokens), dim3(512), 0, block_residual_multi_f32_kernel<16, 3>,
            stack, cur, queries, dsts, eps, rows, hidden, stack_row_stride));
    default:
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(n_tokens), dim3(512), 0, block_residual_multi_f32_kernel<16, 4>,
            stack, cur, queries, dsts, eps, rows, hidden, stack_row_stride));
    }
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
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(total_heads), dim3(head_block_size(head_dim)), 0,
        l2_clip_headwise_f32_kernel<false>,
        dst, src, scale, head_dim, heads_per_token, total_heads, threshold, nullptr, 0, 0.0f, 1));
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
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(total_heads), dim3(head_block_size(head_dim)), 0,
        l2_clip_headwise_f32_kernel<true>,
        dst, src, scale, head_dim, heads_per_token, total_heads, threshold, pos_ptr, start_pos,
        alpha, floor_pos));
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
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(n_tokens), dim3(256), 0, log_scale_positions_f32_kernel,
        dst, src, width, n_tokens, pos_ptr, start_pos, alpha, floor_pos));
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
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(n_heads), dim3(head_block_size(head_dim)), 0, rms0_headwise_f32_kernel,
        dst, src, eps, head_dim, n_heads));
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
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, dim3(head_block_size(hidden)), 0, rms0_concat_pair_f32_kernel,
        dst, a, b, b_offset, eps, hidden, n_tokens));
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
    int block_size = (n <= 4096) ? 128 : 256;
    int grid_size = (n + block_size - 1) / block_size;
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid_size), dim3(block_size), 0, tanh_gated_blend_f32_kernel,
        dst, hidden, message, message_offset, forget, gain, n));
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
    int block_size = (n <= 4096) ? 128 : 256;
    int grid_size = (n + block_size - 1) / block_size;
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid_size), dim3(block_size), 0, mul_sigmoid_f32_kernel,
        dst, gate, xq, xs, n));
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
    return launch_message_gate_down<false>(
        out_rank, input, message, message_offset, w_down, eps, hidden, rank, stream);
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
    return launch_message_gate_down<true>(
        out_rank, input, message, message_offset, w_down, eps, hidden, rank, stream);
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
    return launch_message_gate_up_blend<false>(
        input, message, message_offset, rank_in, w_forget, w_gain, hidden, rank, stream);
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
    return launch_message_gate_up_blend<true>(
        input, message, message_offset, rank_in, w_forget, w_gain, hidden, rank, stream);
}

int mantleCudaMessageGateUpBlendRmsNormQuantF32(
    float* input,
    float* norm_out,
    int8_t* xq,
    float* xs,
    const float* message_all,
    int message_offset,
    const float* rank_vec,
    const float* w_forget,
    const float* w_gain,
    const float* norm_w,
    float eps,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    return launch_message_gate_up_blend_rmsnorm_quant<false>(
        input, norm_out, xq, xs, message_all, message_offset, rank_vec, w_forget, w_gain, norm_w,
        eps, hidden, rank, stream);
}

int mantleCudaMessageGateUpBlendRmsNormQuantBF16(
    float* input,
    float* norm_out,
    int8_t* xq,
    float* xs,
    const float* message_all,
    int message_offset,
    const float* rank_vec,
    const uint16_t* w_forget,
    const uint16_t* w_gain,
    const float* norm_w,
    float eps,
    int hidden,
    int rank,
    cudaStream_t stream
) {
    return launch_message_gate_up_blend_rmsnorm_quant<true>(
        input, norm_out, xq, xs, message_all, message_offset, rank_vec, w_forget, w_gain, norm_w,
        eps, hidden, rank, stream);
}

int mantleCudaBlockResidualRmsNormQuantF32(
    const float* stack,
    const float* cur,
    const float* query,
    float* normed_out,
    float* raw_out,
    const float* norm_weight,
    int8_t* xq,
    float* xs,
    float res_eps,
    float norm_eps,
    int rows,
    int hidden,
    int64_t stack_row_stride,
    cudaStream_t stream
) {
    if (!cur || !query || !normed_out || !norm_weight || rows <= 0 || rows > 16 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    if (rows > 1 && !stack) {
        return cudaErrorInvalidValue;
    }
    if (xq && !xs) {
        return cudaErrorInvalidValue;
    }
    // At least 256 threads, doubling to 1024 until each holds at most two
    // elements: the quantise runs one warp-wide block per element a thread
    // holds, serially.
    int threads = 256;
    while (threads < 1024 && (hidden + threads - 1) / threads > 2) {
        threads *= 2;
    }
    const int per_thread = (hidden + threads - 1) / threads;
#define BR_LAUNCH(K)                                                                            \
    return static_cast<int>(mantle_launch_pdl(                                                  \
        stream, dim3(1), dim3(threads), 0, block_residual_rmsnorm_quant_f32_kernel<16, K>,      \
        stack, cur, query, normed_out, raw_out, norm_weight, xq, xs, res_eps, norm_eps, rows,   \
        hidden, stack_row_stride))
    if (per_thread <= 1) {
        BR_LAUNCH(1);
    } else if (per_thread <= 2) {
        BR_LAUNCH(2);
    } else if (per_thread <= 4) {
        BR_LAUNCH(4);
    } else if (per_thread <= 8) {
        BR_LAUNCH(8);
    } else if (per_thread <= 16) {
        BR_LAUNCH(16);
    } else {
        return cudaErrorInvalidValue;
    }
#undef BR_LAUNCH
}

int mantleCudaMessageGateDownBatch3(
    float* out_rank,
    float* in0,
    float* in1,
    float* in2,
    const float* message,
    const void* wd0,
    const void* wd1,
    const void* wd2,
    float eps,
    int hidden,
    int rank,
    int is_bf16,
    cudaStream_t stream
) {
    if (!out_rank || !in0 || !in1 || !in2 || !message || !wd0 || !wd1 || !wd2 || hidden <= 0 ||
        rank <= 0) {
        return cudaErrorInvalidValue;
    }
    MessageGateBatch3Params p{};
    p.out_rank = out_rank;
    p.in0 = in0;
    p.in1 = in1;
    p.in2 = in2;
    p.message = message;
    p.wd0 = wd0;
    p.wd1 = wd1;
    p.wd2 = wd2;
    p.eps = eps;
    p.hidden = hidden;
    p.rank = rank;
    dim3 grid(static_cast<unsigned>(rank), 3);
    if (is_bf16) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, dim3(256), 0, message_gate_down_batch3_kernel<true>, p));
    } else {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, dim3(256), 0, message_gate_down_batch3_kernel<false>, p));
    }
}

int mantleCudaMessageGateUpBlendBatch3(
    float* in0,
    float* in1,
    float* in2,
    const float* message,
    const float* rank_in,
    const void* wf0,
    const void* wf1,
    const void* wf2,
    const void* wg0,
    const void* wg1,
    const void* wg2,
    int hidden,
    int rank,
    int is_bf16,
    cudaStream_t stream
) {
    if (!in0 || !in1 || !in2 || !message || !rank_in || !wf0 || !wf1 || !wf2 || !wg0 || !wg1 ||
        !wg2 || hidden <= 0 || rank <= 0 || rank > 256) {
        return cudaErrorInvalidValue;
    }
    MessageGateBatch3Params p{};
    p.out_rank = const_cast<float*>(rank_in);
    p.in0 = in0;
    p.in1 = in1;
    p.in2 = in2;
    p.message = message;
    p.wf0 = wf0;
    p.wf1 = wf1;
    p.wf2 = wf2;
    p.wg0 = wg0;
    p.wg1 = wg1;
    p.wg2 = wg2;
    p.hidden = hidden;
    p.rank = rank;
    dim3 grid(static_cast<unsigned>((hidden + 3) / 4), 3);
    if (is_bf16) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, dim3(128), 0, message_gate_up_blend_batch3_kernel<true>, p));
    } else {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, dim3(128), 0, message_gate_up_blend_batch3_kernel<false>, p));
    }
}


int mantleCudaStreamMixDownInjectBf16F32(
    float* down_out,
    float* inject_out,
    const uint16_t* down_bf16,
    const uint16_t* inject_bf16,
    const float* normed,
    int rank,
    int width,
    int streams,
    cudaStream_t stream
) {
    if (!down_out || !down_bf16 || !normed || rank <= 0 || width <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    if ((inject_bf16 != nullptr) != (inject_out != nullptr)) {
        return cudaErrorInvalidValue;
    }
    const int inj_blocks = inject_bf16 ? streams : 0;
    const int threads = (width >= 4096) ? 256 : 128;
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(inj_blocks + rank), dim3(threads), 0, stream_mix_down_inject_bf16_kernel,
        down_out, inject_out, down_bf16, inject_bf16, normed, width, streams, inj_blocks));
}

int mantleCudaStreamMixUpReduceQuantBf16F32(
    float* mixed,
    int8_t* out_xq,
    float* out_xs,
    const float* low,
    const float* normed,
    const uint16_t* up_bf16,
    int hidden,
    int rank,
    int streams,
    cudaStream_t stream
) {
    if (!mixed || !low || !normed || !up_bf16 || hidden <= 0 || (hidden % 32) != 0 ||
        rank <= 0 || rank > 512 || (rank % 32) != 0 || streams <= 0 || streams > 8) {
        return cudaErrorInvalidValue;
    }
    if (out_xq && !out_xs) {
        return cudaErrorInvalidValue;
    }
    const int sm_count = bf16_stream_mix_sm_count();
    const bool underfill = sm_count > 0 && (hidden / 32) < sm_count;
    if (out_xq == nullptr && underfill && (hidden % 8) == 0) {
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(hidden / 8), dim3(256), 0,
            stream_mix_up_reduce_quant_bf16_kernel<8, false>,
            mixed, out_xq, out_xs, low, normed, up_bf16, hidden, rank, streams));
    }
    if (out_xq != nullptr && underfill && (hidden % 32) == 0 && mantle_device_cc_at_least<9>()) {
        return static_cast<int>(launch_cluster_pdl(
            stream, dim3(hidden / 8), dim3(256), 4,
            stream_mix_up_reduce_quant_bf16_kernel<8, true>,
            mixed, out_xq, out_xs, low, normed, up_bf16, hidden, rank, streams));
    }
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(hidden / 32), dim3(256), 0,
        stream_mix_up_reduce_quant_bf16_kernel<32, false>,
        mixed, out_xq, out_xs, low, normed, up_bf16, hidden, rank, streams));
}

} // extern "C"
