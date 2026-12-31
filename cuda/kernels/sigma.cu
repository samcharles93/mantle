#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int SIGMA_ATTN_MAX_DPL = 16; // supports head_dim up to 512
constexpr int SIGMA_ATTN_ROWS_PER_BLK = 8;
constexpr int SIGMA_ATTN_TILE_K_DEFAULT = 16;
constexpr int SIGMA_ATTN_TILE_K_WIDE = 8; // keeps head_dim > 256 within 48 KiB default smem
constexpr int SIGMA_PRIOR_Z_TILE = 32;
constexpr int SIGMA_MAX_EMBED_DIM = 64;

struct F16PrefixReader {
    const uint16_t* cache_k;
    const uint16_t* cache_v;
    int kv_stride;
    int cache_len;
    int kv_off;

    __device__ __forceinline__ bool valid() const {
        return cache_k != nullptr && cache_v != nullptr && cache_len > 0;
    }

    __device__ __forceinline__ void load(
        int t,
        int d,
        bool ring,
        float& k_out,
        float& v_out) const
    {
        const size_t slot = ring
            ? (static_cast<size_t>(t) % static_cast<size_t>(cache_len))
            : static_cast<size_t>(t);
        const size_t idx =
            slot * static_cast<size_t>(kv_stride) + static_cast<size_t>(kv_off + d);
        k_out = __half2float(__ushort_as_half(cache_k[idx]));
        v_out = __half2float(__ushort_as_half(cache_v[idx]));
    }
};

struct Q8PrefixReader {
    const int8_t* cache_k;
    const int8_t* cache_v;
    const float* k_scales;
    const float* v_scales;
    int kv_stride;
    int blocks_per_row;
    int cache_len;
    int kv_off;

    __device__ __forceinline__ bool valid() const {
        return cache_k != nullptr && cache_v != nullptr && k_scales != nullptr &&
               v_scales != nullptr && cache_len > 0 && blocks_per_row > 0;
    }

    __device__ __forceinline__ void load(
        int t,
        int d,
        bool ring,
        float& k_out,
        float& v_out) const
    {
        const size_t slot = ring
            ? (static_cast<size_t>(t) % static_cast<size_t>(cache_len))
            : static_cast<size_t>(t);
        const int elem = kv_off + d;
        const size_t idx = slot * static_cast<size_t>(kv_stride) + static_cast<size_t>(elem);
        const size_t s_idx =
            slot * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(elem >> 5);
        k_out = static_cast<float>(cache_k[idx]) * k_scales[s_idx];
        v_out = static_cast<float>(cache_v[idx]) * v_scales[s_idx];
    }
};

template <int DPL, int TILE_K>
__device__ __forceinline__ void attend_shared_tile(
    const float* __restrict__ s_k,
    const float* __restrict__ s_v,
    const float (&q_reg)[DPL],
    float (&acc)[DPL],
    float& m,
    float& l,
    int tile_len,
    int head_dim,
    int lane,
    float scale,
    float softcap,
    uint32_t valid_mask)
{
    float scores[TILE_K];
    float tile_max = -FLT_MAX;
    for (int ti = 0; ti < tile_len; ++ti) {
        if (((valid_mask >> ti) & 1u) == 0u) {
            scores[ti] = -FLT_MAX;
            continue;
        }
        const float* tk = s_k + (size_t)ti * (size_t)head_dim;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const int d = lane + k * 32;
            if (d < head_dim) {
                dot = fmaf(q_reg[k], tk[d], dot);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        }
        float score = dot * scale;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        scores[ti] = score;
        tile_max = fmaxf(tile_max, score);
    }

    if (tile_max == -FLT_MAX) {
        return;
    }

    const float m_new = fmaxf(m, tile_max);
    const float alpha = (m > -FLT_MAX) ? expf(m - m_new) : 0.0f;
    l *= alpha;
#pragma unroll
    for (int k = 0; k < DPL; ++k) {
        acc[k] *= alpha;
    }

    for (int ti = 0; ti < tile_len; ++ti) {
        if (((valid_mask >> ti) & 1u) == 0u) {
            continue;
        }
        const float p = expf(scores[ti] - m_new);
        l += p;
        const float* tv = s_v + (size_t)ti * (size_t)head_dim;
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const int d = lane + k * 32;
            if (d < head_dim) {
                acc[k] = fmaf(p, tv[d], acc[k]);
            }
        }
    }
    m = m_new;
}

// Block attention over an optional F16 or Q8 committed prefix (dense, windowed,
// or sparse-indexed) plus ephemeral F32 block KV rows. Eight warps per block
// share each tiled K/V load through shared memory.
//
// When `guided != 0`, input holds `2 * block_len` rows:
//   - branch 0 (`0..block_len`) attends to prefix and ephemeral block rows
//     `0..block_len`;
//   - branch 1 (`block_len..2*block_len`) attends only to ephemeral block rows
//     `block_len..2*block_len`.
// When `causal_in_block != 0`, block row `b` attends only to block rows `j <= b`.
template <typename PrefixReader, int DPL, int TILE_K>
__global__ void sigma_block_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    PrefixReader prefix_reader,
    float* __restrict__ out,
    int block_len,
    int prefix_len,
    const int* __restrict__ prefix_len_dev,
    int min_prefix_pos,
    const int* __restrict__ min_prefix_pos_dev,
    const float* __restrict__ sink_logits,
    const int* __restrict__ sparse_indices,
    int sparse_len,
    int blocks_per_half,
    int guided,
    int causal_in_block,
    int ring,
    int kv_stride,
    int head_dim,
    int n_head,
    int group,
    float scale,
    float softcap,
    int window)
{
    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_v = smem + (size_t)TILE_K * (size_t)head_dim;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int head = blockIdx.y;
    const int branch = guided ? (blockIdx.x / blocks_per_half) : 0;
    const int blk_idx = guided ? (blockIdx.x % blocks_per_half) : blockIdx.x;
    const int row_in_branch = blk_idx * SIGMA_ATTN_ROWS_PER_BLK + warp;
    const bool active = row_in_branch < block_len;
    const int row = branch * block_len + row_in_branch;
    const int blk_start = branch * block_len;

    const int kv_head = head / group;
    const int kv_off = kv_head * head_dim;
    prefix_reader.kv_off = kv_off;

    float q_reg[DPL];
    float acc[DPL];
#pragma unroll
    for (int k = 0; k < DPL; ++k) {
        q_reg[k] = 0.0f;
        acc[k] = 0.0f;
    }
    if (active) {
        const float* q_ptr = q + ((size_t)row * (size_t)n_head + (size_t)head) * (size_t)head_dim;
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const int d = lane + k * 32;
            if (d < head_dim) {
                q_reg[k] = q_ptr[d];
            }
        }
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    const int eff_prefix_len = prefix_len_dev ? *prefix_len_dev : prefix_len;
    const int eff_min_prefix_pos =
        min_prefix_pos_dev ? *min_prefix_pos_dev : min_prefix_pos;

    // 1. Committed prefix KV (conditional branch only).
    if (branch == 0 && eff_prefix_len > 0 && prefix_reader.valid()) {
        const bool use_sparse = (sparse_indices != nullptr && eff_prefix_len > sparse_len);
        const int eff_window = ring
            ? ((window > 0 && window < prefix_reader.cache_len) ? window : prefix_reader.cache_len)
            : window;
        int ctx_start =
            (eff_window > 0 && eff_prefix_len > eff_window) ? (eff_prefix_len - eff_window) : 0;
        if (!use_sparse && eff_min_prefix_pos > ctx_start) {
            ctx_start = eff_min_prefix_pos;
        }
        const int prefix_count = use_sparse ? sparse_len : max(0, eff_prefix_len - ctx_start);

        for (int t0 = 0; t0 < prefix_count; t0 += TILE_K) {
            const int tile_len = min(TILE_K, prefix_count - t0);
            uint32_t valid_mask = 0u;
            for (int ti = 0; ti < tile_len; ++ti) {
                const int pos = use_sparse ? sparse_indices[t0 + ti] : (ctx_start + t0 + ti);
                if (pos >= 0 && (ring != 0 || pos < prefix_reader.cache_len)) {
                    valid_mask |= (1u << ti);
                }
            }
            for (int ti = warp; ti < tile_len; ti += SIGMA_ATTN_ROWS_PER_BLK) {
                const bool row_valid = ((valid_mask >> ti) & 1u) != 0u;
                const int pos = row_valid
                    ? (use_sparse ? sparse_indices[t0 + ti] : (ctx_start + t0 + ti))
                    : 0;
                float* sk_row = s_k + (size_t)ti * (size_t)head_dim;
                float* sv_row = s_v + (size_t)ti * (size_t)head_dim;
#pragma unroll
                for (int k = 0; k < DPL; ++k) {
                    const int d = lane + k * 32;
                    if (d < head_dim) {
                        float kv = 0.0f;
                        float vv = 0.0f;
                        if (row_valid) {
                            prefix_reader.load(pos, d, ring != 0, kv, vv);
                        }
                        sk_row[d] = kv;
                        sv_row[d] = vv;
                    }
                }
            }
            __syncthreads();
            if (active && valid_mask != 0u) {
                uint32_t warp_mask = valid_mask;
                if (eff_window > 0 && causal_in_block != 0 && !use_sparse) {
                    const int min_kp = (eff_prefix_len + row_in_branch + 1) - eff_window;
                    const int tile_start = ctx_start + t0;
                    for (int ti = 0; ti < tile_len; ++ti) {
                        if ((tile_start + ti) < min_kp) {
                            warp_mask &= ~(1u << ti);
                        }
                    }
                }
                if (warp_mask != 0u) {
                    attend_shared_tile<DPL, TILE_K>(
                        s_k,
                        s_v,
                        q_reg,
                        acc,
                        m,
                        l,
                        tile_len,
                        head_dim,
                        lane,
                        scale,
                        softcap,
                        warp_mask);
                }
            }
            __syncthreads();
        }
    }

    // 2. Ephemeral block KV (bidirectional or causal across this branch's block_len rows).
    const int eff_block_window = (ring != 0 && prefix_reader.valid())
        ? ((window > 0 && window < prefix_reader.cache_len) ? window : prefix_reader.cache_len)
        : window;
    const int max_row_in_cta = min(block_len - 1, blk_idx * SIGMA_ATTN_ROWS_PER_BLK + SIGMA_ATTN_ROWS_PER_BLK - 1);
    for (int j0 = 0; j0 < block_len; j0 += TILE_K) {
        if (causal_in_block != 0 && j0 > max_row_in_cta) {
            break;
        }
        const int tile_len = min(TILE_K, block_len - j0);
        for (int ti = warp; ti < tile_len; ti += SIGMA_ATTN_ROWS_PER_BLK) {
            const size_t row_base =
                (size_t)(blk_start + j0 + ti) * (size_t)kv_stride + (size_t)kv_off;
            float* sk_row = s_k + (size_t)ti * (size_t)head_dim;
            float* sv_row = s_v + (size_t)ti * (size_t)head_dim;
#pragma unroll
            for (int k = 0; k < DPL; ++k) {
                const int d = lane + k * 32;
                if (d < head_dim) {
                    sk_row[d] = k_blk[row_base + (size_t)d];
                    sv_row[d] = v_blk[row_base + (size_t)d];
                }
            }
        }
        __syncthreads();
        if (active) {
            const int warp_tile_len = causal_in_block != 0
                ? max(0, min(tile_len, row_in_branch - j0 + 1))
                : tile_len;
            uint32_t blk_mask = (1u << TILE_K) - 1u;
            if (causal_in_block != 0 && eff_block_window > 0) {
                const int min_j = row_in_branch + 1 - eff_block_window;
                for (int ti = 0; ti < warp_tile_len; ++ti) {
                    if ((j0 + ti) < min_j) {
                        blk_mask &= ~(1u << ti);
                    }
                }
            }
            if (warp_tile_len > 0 && blk_mask != 0u) {
                attend_shared_tile<DPL, TILE_K>(
                    s_k,
                    s_v,
                    q_reg,
                    acc,
                    m,
                    l,
                    warp_tile_len,
                    head_dim,
                    lane,
                    scale,
                    softcap,
                    blk_mask);
            }
        }
        __syncthreads();
    }

    if (active) {
        if (sink_logits != nullptr) {
            const float sink = sink_logits[head];
            const float m_new = fmaxf(m, sink);
            const float alpha = expf(m - m_new);
            l = l * alpha + expf(sink - m_new);
#pragma unroll
            for (int k = 0; k < DPL; ++k) {
                acc[k] *= alpha;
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
}

template <typename PrefixReader>
__host__ int launch_sigma_block_attn(
    const float* q,
    const float* k_blk,
    const float* v_blk,
    PrefixReader reader,
    bool has_prefix_cache,
    float* out,
    int block_len,
    int prefix_len,
    const int* prefix_len_dev,
    int min_prefix_pos,
    const int* min_prefix_pos_dev,
    const float* sink_logits,
    const int* sparse_indices,
    int sparse_len,
    int guided,
    int causal_in_block,
    int ring,
    int kv_stride,
    int head_dim,
    int n_head,
    int kv_heads,
    int cache_len,
    float scale,
    float softcap,
    int window,
    cudaStream_t stream)
{
    if (!q || !k_blk || !v_blk || !out || block_len <= 0 ||
        (!prefix_len_dev && prefix_len < 0) ||
        (!min_prefix_pos_dev && min_prefix_pos < 0) || sparse_len < 0 ||
        kv_stride < kv_heads * head_dim || kv_stride <= 0 || head_dim <= 0 ||
        head_dim > SIGMA_ATTN_MAX_DPL * 32 || n_head <= 0 || kv_heads <= 0 ||
        n_head % kv_heads != 0 || window < 0) {
        return cudaErrorInvalidValue;
    }
    if ((prefix_len_dev != nullptr || prefix_len > 0) && (!has_prefix_cache || cache_len <= 0)) {
        return cudaErrorInvalidValue;
    }
    if (ring == 0 && prefix_len_dev == nullptr &&
        (sparse_indices == nullptr || prefix_len <= sparse_len) && prefix_len > cache_len) {
        return cudaErrorInvalidValue;
    }

    const int blocks_per_half =
        (block_len + SIGMA_ATTN_ROWS_PER_BLK - 1) / SIGMA_ATTN_ROWS_PER_BLK;
    const int grid_x = guided ? (2 * blocks_per_half) : blocks_per_half;
    const dim3 grid((unsigned)grid_x, (unsigned)n_head);
    const dim3 block(32, SIGMA_ATTN_ROWS_PER_BLK);
    const int group = n_head / kv_heads;
    const int dpl = (head_dim + 31) / 32;

    if (dpl <= 2) {
        const size_t smem_bytes =
            2u * (size_t)SIGMA_ATTN_TILE_K_DEFAULT * (size_t)head_dim * sizeof(float);
        sigma_block_attn_kernel<PrefixReader, 2, SIGMA_ATTN_TILE_K_DEFAULT>
            <<<grid, block, smem_bytes, stream>>>(
                q, k_blk, v_blk, reader, out, block_len, prefix_len, prefix_len_dev,
                min_prefix_pos, min_prefix_pos_dev, sink_logits, sparse_indices, sparse_len,
                blocks_per_half, guided, causal_in_block, ring, kv_stride, head_dim, n_head,
                group, scale, softcap, window);
    } else if (dpl <= 4) {
        const size_t smem_bytes =
            2u * (size_t)SIGMA_ATTN_TILE_K_DEFAULT * (size_t)head_dim * sizeof(float);
        sigma_block_attn_kernel<PrefixReader, 4, SIGMA_ATTN_TILE_K_DEFAULT>
            <<<grid, block, smem_bytes, stream>>>(
                q, k_blk, v_blk, reader, out, block_len, prefix_len, prefix_len_dev,
                min_prefix_pos, min_prefix_pos_dev, sink_logits, sparse_indices, sparse_len,
                blocks_per_half, guided, causal_in_block, ring, kv_stride, head_dim, n_head,
                group, scale, softcap, window);
    } else if (dpl <= 8) {
        const size_t smem_bytes =
            2u * (size_t)SIGMA_ATTN_TILE_K_DEFAULT * (size_t)head_dim * sizeof(float);
        sigma_block_attn_kernel<PrefixReader, 8, SIGMA_ATTN_TILE_K_DEFAULT>
            <<<grid, block, smem_bytes, stream>>>(
                q, k_blk, v_blk, reader, out, block_len, prefix_len, prefix_len_dev,
                min_prefix_pos, min_prefix_pos_dev, sink_logits, sparse_indices, sparse_len,
                blocks_per_half, guided, causal_in_block, ring, kv_stride, head_dim, n_head,
                group, scale, softcap, window);
    } else {
        const size_t smem_bytes =
            2u * (size_t)SIGMA_ATTN_TILE_K_WIDE * (size_t)head_dim * sizeof(float);
        sigma_block_attn_kernel<PrefixReader, 16, SIGMA_ATTN_TILE_K_WIDE>
            <<<grid, block, smem_bytes, stream>>>(
                q, k_blk, v_blk, reader, out, block_len, prefix_len, prefix_len_dev,
                min_prefix_pos, min_prefix_pos_dev, sink_logits, sparse_indices, sparse_len,
                blocks_per_half, guided, causal_in_block, ring, kv_stride, head_dim, n_head,
                group, scale, softcap, window);
    }
    return cudaGetLastError();
}

__device__ __forceinline__ float llama4_scale_factor(
    int pos,
    double beta,
    int64_t original_max)
{
    if ((int64_t)pos < original_max) {
        return 1.0f;
    }
    const double blocks = floor((double)pos / (double)original_max);
    return (float)(1.0 + beta * log(1.0 + blocks));
}

__global__ void scale_rows_llama4_f32_kernel(
    float* __restrict__ q,
    int n_rows,
    int period,
    int q_dim,
    int start_pos,
    const int* __restrict__ pos_ptr,
    double beta,
    int64_t original_max)
{
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || col >= q_dim) return;
    const int base_pos = pos_ptr ? *pos_ptr : start_pos;
    const int pos = base_pos + (row % period);
    const float factor = llama4_scale_factor(pos, beta, original_max);
    if (factor != 1.0f) {
        q[(size_t)row * (size_t)q_dim + (size_t)col] *= factor;
    }
}

// Output prior: `logits[r, v] += (float)(coef * dot(z[r % z_rows], E[v]))`.
// Splits each FP64 `z` tile and `coef` into hi+lo FP32 pairs in shared memory
// and uses TwoProd (`fmaf`) + TwoSum compensated accumulation so consumer GPUs
// avoid 1:64 FP64 stalls while preserving ~48-bit accuracy across `embed_dim`.
// Loads `E[v]` once per thread across all rows (and reuses the exact same delta
// for both halves when `guided != 0`), cutting E reads by z_rows and math by
// 2x during CFG.
template <int MAX_ED>
__global__ void sigma_add_prior_f32_kernel(
    float* __restrict__ logits,
    const double* __restrict__ z,
    const float* __restrict__ e,
    int z_rows,
    int guided,
    int vocab,
    int vocab_stride,
    int embed_dim,
    double coef)
{
    extern __shared__ float s_z[];
    const int tid = threadIdx.x;
    const int v = blockIdx.x * blockDim.x + tid;
    const bool valid = v < vocab;
    const float coef_hi = (float)coef;
    const float coef_lo = (float)(coef - (double)coef_hi);

    float e_reg[MAX_ED];
    if (valid) {
        const float* ev = e + (size_t)v * (size_t)embed_dim;
        for (int i = 0; i < embed_dim; ++i) {
            e_reg[i] = ev[i];
        }
    }

    const int tile_stride = SIGMA_PRIOR_Z_TILE * embed_dim;
    float* s_z_hi = s_z;
    float* s_z_lo = s_z + (size_t)tile_stride;

    for (int r0 = 0; r0 < z_rows; r0 += SIGMA_PRIOR_Z_TILE) {
        const int tile_rows = min(SIGMA_PRIOR_Z_TILE, z_rows - r0);
        const int total_z = tile_rows * embed_dim;
        for (int idx = tid; idx < total_z; idx += blockDim.x) {
            const double zv = z[(size_t)r0 * (size_t)embed_dim + (size_t)idx];
            const float zhi = (float)zv;
            s_z_hi[idx] = zhi;
            s_z_lo[idx] = (float)(zv - (double)zhi);
        }
        __syncthreads();

        if (valid) {
            for (int ri = 0; ri < tile_rows; ++ri) {
                const float* zhi = s_z_hi + (size_t)ri * (size_t)embed_dim;
                const float* zlo = s_z_lo + (size_t)ri * (size_t)embed_dim;
                float hi = 0.0f;
                float lo = 0.0f;
                for (int i = 0; i < embed_dim; ++i) {
                    const float ei = e_reg[i];
                    const float p = zhi[i] * ei;
                    const float p_err = fmaf(zhi[i], ei, -p);
                    const float s = hi + p;
                    const float v_tmp = s - hi;
                    const float s_err = (hi - (s - v_tmp)) + (p - v_tmp);
                    hi = s;
                    lo = fmaf(zlo[i], ei, lo + p_err + s_err);
                }
                const float delta = fmaf(coef_hi, hi, fmaf(coef_hi, lo, coef_lo * hi));
                const int r = r0 + ri;
                logits[(size_t)r * (size_t)vocab_stride + (size_t)v] += delta;
                if (guided) {
                    logits[(size_t)(z_rows + r) * (size_t)vocab_stride + (size_t)v] += delta;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float block_reduce_max_f32(float val, float* shared) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        const int num_warps = blockDim.x >> 5;
        val = (lane < num_warps) ? shared[lane] : -FLT_MAX;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
        }
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ void hilo_add_f32(
    float& a_hi,
    float& a_lo,
    float b_hi,
    float b_lo)
{
    const float s = a_hi + b_hi;
    const float v = s - a_hi;
    const float err = (a_hi - (s - v)) + (b_hi - v);
    const float lo = a_lo + b_lo + err;
    const float t = s + lo;
    const float w = t - s;
    a_hi = t;
    a_lo = (s - (t - w)) + (lo - w);
}

// Reduces a compensated FP32 `(hi, lo)` pair across the block into thread 0.
// The trailing `__syncthreads()` ensures warp 0 finishes reading shared memory
// before the next loop iteration writes to it.
__device__ __forceinline__ void block_reduce_sum_hilo(
    float& hi,
    float& lo,
    float* s_hi,
    float* s_lo)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_hi = __shfl_down_sync(0xFFFFFFFFu, hi, offset);
        const float o_lo = __shfl_down_sync(0xFFFFFFFFu, lo, offset);
        hilo_add_f32(hi, lo, o_hi, o_lo);
    }
    if (lane == 0) {
        s_hi[warp] = hi;
        s_lo[warp] = lo;
    }
    __syncthreads();
    if (warp == 0) {
        const int num_warps = blockDim.x >> 5;
        hi = (lane < num_warps) ? s_hi[lane] : 0.0f;
        lo = (lane < num_warps) ? s_lo[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float o_hi = __shfl_down_sync(0xFFFFFFFFu, hi, offset);
            const float o_lo = __shfl_down_sync(0xFFFFFFFFu, lo, offset);
            hilo_add_f32(hi, lo, o_hi, o_lo);
        }
    }
    __syncthreads();
}

// Fused max-subtracted softmax(logits) @ E with hi+lo FP32 compensated
// accumulators (TwoProd + TwoSum) so consumer GPUs avoid 1:64 FP64 stalls
// while preserving ~48-bit precision before the final FP64 divide on thread 0.
// One 256-thread block per row; skips zero-weight tail entries (`expf == 0`).
template <int MAX_ED>
__global__ void sigma_softmax_e_f64_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ e,
    double* __restrict__ out,
    int vocab,
    int vocab_stride,
    int embed_dim)
{
    __shared__ float s_max[8];
    __shared__ float s_hi[8];
    __shared__ float s_lo[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_logits = logits + (size_t)row * (size_t)vocab_stride;

    float local_max = -FLT_MAX;
    for (int v = tid; v < vocab; v += blockDim.x) {
        local_max = fmaxf(local_max, row_logits[v]);
    }
    const float row_max = block_reduce_max_f32(local_max, s_max);

    float sum_hi = 0.0f;
    float sum_lo = 0.0f;
    float acc_hi[MAX_ED];
    float acc_lo[MAX_ED];
#pragma unroll
    for (int i = 0; i < MAX_ED; ++i) {
        acc_hi[i] = 0.0f;
        acc_lo[i] = 0.0f;
    }

    for (int v = tid; v < vocab; v += blockDim.x) {
        const float wf = expf(row_logits[v] - row_max);
        if (wf > 0.0f) {
            const float ss = sum_hi + wf;
            const float sv = ss - sum_hi;
            const float sum_err = (sum_hi - (ss - sv)) + (wf - sv);
            sum_hi = ss;
            sum_lo += sum_err;

            const float* ev = e + (size_t)v * (size_t)embed_dim;
            if constexpr (MAX_ED <= 16) {
#pragma unroll
                for (int i = 0; i < MAX_ED; ++i) {
                    if (i < embed_dim) {
                        const float ei = ev[i];
                        const float p = wf * ei;
                        const float p_err = fmaf(wf, ei, -p);
                        const float s = acc_hi[i] + p;
                        const float v_tmp = s - acc_hi[i];
                        const float s_err = (acc_hi[i] - (s - v_tmp)) + (p - v_tmp);
                        acc_hi[i] = s;
                        acc_lo[i] += p_err + s_err;
                    }
                }
            } else {
                for (int i = 0; i < embed_dim; ++i) {
                    const float ei = ev[i];
                    const float p = wf * ei;
                    const float p_err = fmaf(wf, ei, -p);
                    const float s = acc_hi[i] + p;
                    const float v_tmp = s - acc_hi[i];
                    const float s_err = (acc_hi[i] - (s - v_tmp)) + (p - v_tmp);
                    acc_hi[i] = s;
                    acc_lo[i] += p_err + s_err;
                }
            }
        }
    }

    block_reduce_sum_hilo(sum_hi, sum_lo, s_hi, s_lo);
    const double total_sum = (double)sum_hi + (double)sum_lo;
    double* row_out = out + (size_t)row * (size_t)embed_dim;
    if constexpr (MAX_ED <= 16) {
#pragma unroll
        for (int i = 0; i < MAX_ED; ++i) {
            if (i < embed_dim) {
                float hi_i = acc_hi[i];
                float lo_i = acc_lo[i];
                block_reduce_sum_hilo(hi_i, lo_i, s_hi, s_lo);
                if (tid == 0) {
                    const double total_i = (double)hi_i + (double)lo_i;
                    row_out[i] = (total_sum > 0.0) ? (total_i / total_sum) : 0.0;
                }
            }
        }
    } else {
        for (int i = 0; i < embed_dim; ++i) {
            float hi_i = acc_hi[i];
            float lo_i = acc_lo[i];
            block_reduce_sum_hilo(hi_i, lo_i, s_hi, s_lo);
            if (tid == 0) {
                const double total_i = (double)hi_i + (double)lo_i;
                row_out[i] = (total_sum > 0.0) ? (total_i / total_sum) : 0.0;
            }
        }
    }
}

} // namespace

extern "C" {

__host__ int mantleCudaSigmaBlockAttentionF32(
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* cache_k_f16,
    const uint16_t* cache_v_f16,
    const int8_t* cache_k_q8,
    const int8_t* cache_v_q8,
    const float* cache_k_scales,
    const float* cache_v_scales,
    float* out,
    int block_len,
    int prefix_len,
    int guided,
    int use_q8,
    int kv_stride,
    int blocks_per_row,
    int head_dim,
    int n_head,
    int kv_heads,
    int cache_len,
    float scale,
    float softcap,
    int window,
    cudaStream_t stream)
{
    if (use_q8) {
        const bool has_prefix =
            cache_k_q8 && cache_v_q8 && cache_k_scales && cache_v_scales && blocks_per_row > 0;
        Q8PrefixReader reader{
            cache_k_q8, cache_v_q8, cache_k_scales, cache_v_scales,
            kv_stride, blocks_per_row, cache_len, 0};
        return launch_sigma_block_attn(
            q, k_blk, v_blk, reader, has_prefix, out, block_len, prefix_len, nullptr, 0, nullptr,
            nullptr, nullptr, 0, guided, 0, 1, kv_stride, head_dim, n_head, kv_heads, cache_len,
            scale, softcap, window, stream);
    }
    const bool has_prefix = cache_k_f16 && cache_v_f16;
    F16PrefixReader reader{cache_k_f16, cache_v_f16, kv_stride, cache_len, 0};
    return launch_sigma_block_attn(
        q, k_blk, v_blk, reader, has_prefix, out, block_len, prefix_len, nullptr, 0, nullptr,
        nullptr, nullptr, 0, guided, 0, 1, kv_stride, head_dim, n_head, kv_heads, cache_len, scale,
        softcap, window, stream);
}

__host__ int mantleCudaSigmaBlockAttnExtF16(
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* cache_k,
    const uint16_t* cache_v,
    float* out,
    int block_len,
    int prefix_len,
    const int* prefix_len_dev,
    int min_prefix_pos,
    const int* min_prefix_pos_dev,
    const float* sink_logits,
    const int* sparse_indices,
    int sparse_len,
    int guided,
    int causal_in_block,
    int ring,
    int kv_stride,
    int head_dim,
    int n_head,
    int kv_heads,
    int cache_len,
    float scale,
    float softcap,
    int window,
    cudaStream_t stream)
{
    const bool has_prefix = cache_k && cache_v;
    F16PrefixReader reader{cache_k, cache_v, kv_stride, cache_len, 0};
    return launch_sigma_block_attn(
        q, k_blk, v_blk, reader, has_prefix, out, block_len, prefix_len, prefix_len_dev,
        min_prefix_pos, min_prefix_pos_dev, sink_logits, sparse_indices, sparse_len, guided,
        causal_in_block, ring, kv_stride, head_dim, n_head, kv_heads, cache_len, scale, softcap,
        window, stream);
}

__host__ int mantleCudaSigmaBlockAttnExtQ8(
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const int8_t* cache_k,
    const int8_t* cache_v,
    const float* cache_k_scales,
    const float* cache_v_scales,
    float* out,
    int block_len,
    int prefix_len,
    const int* prefix_len_dev,
    int min_prefix_pos,
    const int* min_prefix_pos_dev,
    const float* sink_logits,
    const int* sparse_indices,
    int sparse_len,
    int guided,
    int causal_in_block,
    int ring,
    int kv_stride,
    int blocks_per_row,
    int head_dim,
    int n_head,
    int kv_heads,
    int cache_len,
    float scale,
    float softcap,
    int window,
    cudaStream_t stream)
{
    const bool has_prefix = cache_k && cache_v && cache_k_scales && cache_v_scales &&
        blocks_per_row > 0 && blocks_per_row * 32 >= kv_heads * head_dim;
    Q8PrefixReader reader{
        cache_k, cache_v, cache_k_scales, cache_v_scales,
        kv_stride, blocks_per_row, cache_len, 0};
    return launch_sigma_block_attn(
        q, k_blk, v_blk, reader, has_prefix, out, block_len, prefix_len, prefix_len_dev,
        min_prefix_pos, min_prefix_pos_dev, sink_logits, sparse_indices, sparse_len, guided,
        causal_in_block, ring, kv_stride, head_dim, n_head, kv_heads, cache_len, scale, softcap,
        window, stream);
}

__host__ int mantleCudaScaleRowsLlama4F32(
    float* q,
    int n_rows,
    int period,
    int q_dim,
    int start_pos,
    const int* pos_ptr,
    double beta,
    int64_t original_max,
    cudaStream_t stream)
{
    if (!q || n_rows <= 0 || period <= 0 || q_dim <= 0 || original_max <= 0 ||
        (!pos_ptr && start_pos < 0)) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const dim3 grid((unsigned)((q_dim + block - 1) / block), (unsigned)n_rows);
    scale_rows_llama4_f32_kernel<<<grid, block, 0, stream>>>(
        q, n_rows, period, q_dim, start_pos, pos_ptr, beta, original_max);
    return cudaGetLastError();
}

__host__ int mantleCudaSigmaAddPriorF32(
    float* logits,
    const double* z,
    const float* e,
    int z_rows,
    int guided,
    int vocab,
    int vocab_stride,
    int embed_dim,
    double coef,
    cudaStream_t stream)
{
    if (!logits || !z || !e || z_rows <= 0 || vocab <= 0 || vocab_stride < vocab ||
        embed_dim <= 0 || embed_dim > SIGMA_MAX_EMBED_DIM) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const unsigned grid = (unsigned)((vocab + block - 1) / block);
    const size_t smem_bytes =
        2u * (size_t)SIGMA_PRIOR_Z_TILE * (size_t)embed_dim * sizeof(float);
    if (embed_dim <= 16) {
        sigma_add_prior_f32_kernel<16><<<grid, block, smem_bytes, stream>>>(
            logits, z, e, z_rows, guided, vocab, vocab_stride, embed_dim, coef);
    } else {
        sigma_add_prior_f32_kernel<SIGMA_MAX_EMBED_DIM><<<grid, block, smem_bytes, stream>>>(
            logits, z, e, z_rows, guided, vocab, vocab_stride, embed_dim, coef);
    }
    return cudaGetLastError();
}

__host__ int mantleCudaSigmaSoftmaxEF64(
    const float* logits,
    const float* e,
    double* out,
    int n_rows,
    int vocab,
    int vocab_stride,
    int embed_dim,
    cudaStream_t stream)
{
    if (!logits || !e || !out || n_rows <= 0 || vocab <= 0 || vocab_stride < vocab ||
        embed_dim <= 0 || embed_dim > SIGMA_MAX_EMBED_DIM) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    if (embed_dim <= 16) {
        sigma_softmax_e_f64_kernel<16><<<(unsigned)n_rows, block, 0, stream>>>(
            logits, e, out, vocab, vocab_stride, embed_dim);
    } else {
        sigma_softmax_e_f64_kernel<SIGMA_MAX_EMBED_DIM><<<(unsigned)n_rows, block, 0, stream>>>(
            logits, e, out, vocab, vocab_stride, embed_dim);
    }
    return cudaGetLastError();
}

} // extern "C"
