#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "pdl.h"

namespace {

__global__ void mtp_mix_taps_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ taps,
    const float* __restrict__ alpha,
    int num_taps,
    int tap_cap,
    int n_rows,
    int hidden)
{
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || d >= hidden) return;

    MANTLE_PDL_WAIT();
    float sum = 0.0f;
    for (int s = 0; s < num_taps; ++s) {
        const size_t off = ((size_t)s * (size_t)tap_cap + (size_t)row) * (size_t)hidden + (size_t)d;
        sum += alpha[s] * taps[off];
    }
    out[(size_t)row * (size_t)hidden + (size_t)d] = sum;
    MANTLE_PDL_TRIGGER();
}

// Non-causal block attention for MTP drafting (one warp per (row, head)).
// Every query row s in [0, block_len) attends to:
//   - context KV positions t in [ctx_start, pos) from the F16 ring cache
//     (where ctx_start = window > 0 && pos > window ? pos - window : 0,
//     uniform across the whole block), and
//   - all block_len ephemeral block KV rows in F32.
constexpr int MTP_MAX_DPL = 16; // supports head_dim up to 512

template <int DPL>
__device__ __forceinline__ void attention_mtp_block_f16_body(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const uint16_t* __restrict__ cache_k,
    const uint16_t* __restrict__ cache_v,
    float* __restrict__ out,
    int block_len,
    int pos,
    int kv_stride,
    int head_dim,
    int n_head,
    int group,
    int cache_len,
    float scale,
    int window)
{
    if (pos < 0) return;
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    const int kv_head = head / group;
    const int kv_off = kv_head * head_dim;

    const float* q_ptr = q + ((size_t)row * (size_t)n_head + (size_t)head) * (size_t)head_dim;
    float q_reg[DPL];
    float acc[DPL];
#pragma unroll
    for (int k = 0; k < DPL; ++k) {
        const int d = lane + k * 32;
        q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[k] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    const int ctx_start = (window > 0 && pos > window) ? (pos - window) : 0;

    // 1. Committed context KV in [ctx_start, pos) from the F16 ring cache.
    for (int t = ctx_start; t < pos; ++t) {
        const size_t slot = (size_t)t % (size_t)cache_len;
        const size_t base = slot * (size_t)kv_stride + (size_t)kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const int d = lane + k * 32;
            if (d < head_dim) {
                const float kv = __half2float(__ushort_as_half(cache_k[base + d]));
                dot += q_reg[k] * kv;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const int d = lane + k * 32;
            if (d < head_dim) {
                const float vv = __half2float(__ushort_as_half(cache_v[base + d]));
                acc[k] = acc[k] * alpha + p * vv;
            }
        }
        m = m_new;
    }

    // 2. Ephemeral block KV (all block_len positions, bidirectional).
    for (int j = 0; j < block_len; ++j) {
        const size_t base = (size_t)j * (size_t)kv_stride + (size_t)kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const int d = lane + k * 32;
            if (d < head_dim) {
                dot += q_reg[k] * k_blk[base + d];
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const int d = lane + k * 32;
            if (d < head_dim) {
                acc[k] = acc[k] * alpha + p * v_blk[base + d];
            }
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* out_ptr = out + ((size_t)row * (size_t)n_head + (size_t)head) * (size_t)head_dim;
#pragma unroll
    for (int k = 0; k < DPL; ++k) {
        const int d = lane + k * 32;
        if (d < head_dim) {
            out_ptr[d] = acc[k] * inv_l;
        }
    }
}

template <int DPL>
__global__ void attention_mtp_block_f16_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const uint16_t* __restrict__ cache_k,
    const uint16_t* __restrict__ cache_v,
    float* __restrict__ out,
    int block_len,
    int pos,
    int kv_stride,
    int head_dim,
    int n_head,
    int group,
    int cache_len,
    float scale,
    int window)
{
    MANTLE_PDL_WAIT();
    attention_mtp_block_f16_body<DPL>(
        q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos, kv_stride, head_dim, n_head,
        group, cache_len, scale, window);
    MANTLE_PDL_TRIGGER();
}

template <int DPL>
__global__ void attention_mtp_block_f16_dev_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const uint16_t* __restrict__ cache_k,
    const uint16_t* __restrict__ cache_v,
    float* __restrict__ out,
    int block_len,
    const int* __restrict__ pos_ptr,
    int kv_stride,
    int head_dim,
    int n_head,
    int group,
    int cache_len,
    float scale,
    int window)
{
    MANTLE_PDL_WAIT();
    attention_mtp_block_f16_body<DPL>(
        q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos_ptr[0], kv_stride, head_dim, n_head,
        group, cache_len, scale, window);
    MANTLE_PDL_TRIGGER();
}

__global__ void mtp_copy_f_rnn_dev_kernel(
    float* __restrict__ dst,
    const float* __restrict__ ring,
    const int* __restrict__ pos_ptr,
    int ring_len,
    int hidden)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    MANTLE_PDL_WAIT();
    const int pos = pos_ptr[0];
    if (pos <= 0) {
        MANTLE_PDL_TRIGGER();
        return;
    }
    const int slot = (pos - 1) % ring_len;
    dst[i] = ring[(size_t)slot * (size_t)hidden + (size_t)i];
    MANTLE_PDL_TRIGGER();
}

__global__ void mtp_markov_step_f32_kernel(
    const float* __restrict__ joint,
    const float* __restrict__ bias,
    float* __restrict__ state,
    float* __restrict__ markov,
    int rank)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    MANTLE_PDL_WAIT();
    const float j0 = joint[r] + bias[r];
    const float j1 = joint[rank + r] + bias[rank + r];
    const float j2 = joint[2 * rank + r] + bias[2 * rank + r];
    const float gate = 1.0f / (1.0f + expf(-j0));
    const float cand = tanhf(j1);
    state[r] = gate * state[r] + (1.0f - gate) * cand;
    markov[r] = tanhf(j2);
    MANTLE_PDL_TRIGGER();
}

__global__ void mtp_add_hidden_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ h_row,
    const float* __restrict__ delta_h,
    const float* __restrict__ bias,
    int hidden)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    MANTLE_PDL_WAIT();
    out[i] = h_row[i] + delta_h[i] + bias[i];
    MANTLE_PDL_TRIGGER();
}

template <typename Kernel, typename A, typename B, typename C, typename D>
int launch_mtp_elemwise_f32(
    Kernel kernel,
    A* a,
    B* b,
    C* c,
    D* d,
    int n,
    cudaStream_t stream)
{
    if (!a || !b || !c || !d || n <= 0) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const unsigned grid = (unsigned)((n + block - 1) / block);
    return static_cast<int>(mantle_launch_pdl(stream, grid, block, 0, kernel, a, b, c, d, n));
}

} // namespace

extern "C" {

__host__ int mantleCudaMtpMixTapsF32(
    float* out,
    const float* taps,
    const float* alpha,
    int num_taps,
    int tap_cap,
    int n_rows,
    int hidden,
    cudaStream_t stream)
{
    if (!out || !taps || !alpha || num_taps <= 0 || tap_cap <= 0 || n_rows <= 0 ||
        n_rows > tap_cap || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    dim3 grid((unsigned)((hidden + block - 1) / block), (unsigned)n_rows);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, block, 0, mtp_mix_taps_f32_kernel,
        out, taps, alpha, num_taps, tap_cap, n_rows, hidden));
}

__host__ int mantleCudaAttentionMtpBlockF16(
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* cache_k,
    const uint16_t* cache_v,
    float* out,
    int block_len,
    int pos,
    int kv_stride,
    int head_dim,
    int n_head,
    int kv_heads,
    int cache_len,
    float scale,
    int window,
    cudaStream_t stream)
{
    if (!q || !k_blk || !v_blk || !cache_k || !cache_v || !out || block_len <= 0 || pos < 0 ||
        kv_stride <= 0 || head_dim <= 0 || head_dim > MTP_MAX_DPL * 32 || n_head <= 0 ||
        kv_heads <= 0 || n_head % kv_heads != 0 || cache_len <= 0 || window < 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)block_len, (unsigned)n_head);
    const int group = n_head / kv_heads;
    if (head_dim <= 64) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_kernel<2>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    } else if (head_dim <= 128) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_kernel<4>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    } else if (head_dim <= 256) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_kernel<8>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    } else {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_kernel<MTP_MAX_DPL>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    }
}

__host__ int mantleCudaAttentionMtpBlockF16Dev(
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* cache_k,
    const uint16_t* cache_v,
    float* out,
    int block_len,
    const int* pos_ptr,
    int kv_stride,
    int head_dim,
    int n_head,
    int kv_heads,
    int cache_len,
    float scale,
    int window,
    cudaStream_t stream)
{
    if (!q || !k_blk || !v_blk || !cache_k || !cache_v || !out || !pos_ptr || block_len <= 0 ||
        kv_stride <= 0 || head_dim <= 0 || head_dim > MTP_MAX_DPL * 32 || n_head <= 0 ||
        kv_heads <= 0 || n_head % kv_heads != 0 || cache_len <= 0 || window < 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)block_len, (unsigned)n_head);
    const int group = n_head / kv_heads;
    if (head_dim <= 64) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_dev_kernel<2>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos_ptr, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    } else if (head_dim <= 128) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_dev_kernel<4>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos_ptr, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    } else if (head_dim <= 256) {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_dev_kernel<8>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos_ptr, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    } else {
        return static_cast<int>(mantle_launch_pdl(
            stream, grid, 32, 0, attention_mtp_block_f16_dev_kernel<MTP_MAX_DPL>,
            q, k_blk, v_blk, cache_k, cache_v, out, block_len, pos_ptr, kv_stride, head_dim, n_head,
            group, cache_len, scale, window));
    }
}

__host__ int mantleCudaMtpCopyFRnnDev(
    float* dst,
    const float* ring,
    const int* pos_ptr,
    int ring_len,
    int hidden,
    cudaStream_t stream)
{
    if (!dst || !ring || !pos_ptr || ring_len <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const unsigned grid = (unsigned)((hidden + block - 1) / block);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, block, 0, mtp_copy_f_rnn_dev_kernel, dst, ring, pos_ptr, ring_len, hidden));
}

__host__ int mantleCudaMtpMarkovStepF32(
    const float* joint,
    const float* bias,
    float* state,
    float* markov,
    int rank,
    cudaStream_t stream)
{
    return launch_mtp_elemwise_f32(
        mtp_markov_step_f32_kernel, joint, bias, state, markov, rank, stream);
}

__host__ int mantleCudaMtpAddHiddenF32(
    float* out,
    const float* h_row,
    const float* delta_h,
    const float* bias,
    int hidden,
    cudaStream_t stream)
{
    return launch_mtp_elemwise_f32(
        mtp_add_hidden_f32_kernel, out, h_row, delta_h, bias, hidden, stream);
}

} // extern "C"
