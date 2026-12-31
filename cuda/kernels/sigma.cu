#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "mma_utils.h"

namespace {

constexpr int SIGMA_ATTN_MAX_DPL = 16; // supports head_dim up to 512
constexpr int SIGMA_ATTN_ROWS_PER_BLK = 8;
constexpr int SIGMA_ATTN_TILE_K_DEFAULT = 16;
constexpr int SIGMA_ATTN_TILE_K_WIDE = 8; // keeps head_dim > 256 within 48 KiB default smem
constexpr int SIGMA_PRIOR_Z_TILE = 32;
constexpr int SIGMA_MAX_EMBED_DIM = 64;

struct F16PrefixReader {
    static constexpr bool kCanCpAsync = true;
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

    template <bool IS_K>
    __device__ __forceinline__ uint4 load8_one(size_t slot, int elem) const {
        const size_t idx = slot * static_cast<size_t>(kv_stride) + static_cast<size_t>(elem);
        return *reinterpret_cast<const uint4*>((IS_K ? cache_k : cache_v) + idx);
    }

#if __CUDA_ARCH__ >= 800
    template <bool IS_K>
    __device__ __forceinline__ void cp_async8_one(
        void* smem_dst,
        size_t slot,
        int elem,
        bool is_valid) const
    {
        const size_t idx = slot * static_cast<size_t>(kv_stride) + static_cast<size_t>(elem);
        mma_cp_async16(smem_dst, (IS_K ? cache_k : cache_v) + idx, is_valid);
    }
#endif
};

struct Q8PrefixReader {
    static constexpr bool kCanCpAsync = false;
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

    static __device__ __forceinline__ float sat_f16(float x) {
        return fminf(fmaxf(x, -65504.0f), 65504.0f);
    }

    // `elem` must be a multiple of 8 so all 8 values share one 32-element scale.
    template <bool IS_K>
    __device__ __forceinline__ uint4 load8_one(size_t slot, int elem) const {
        const size_t idx = slot * static_cast<size_t>(kv_stride) + static_cast<size_t>(elem);
        const size_t s_idx =
            slot * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(elem >> 5);
        const uint2 raw = *reinterpret_cast<const uint2*>((IS_K ? cache_k : cache_v) + idx);
        const float sc = (IS_K ? k_scales : v_scales)[s_idx];
        const bool need_sat = fabsf(sc) > 511.75f;
        unsigned packed[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t word = i < 2 ? raw.x : raw.y;
            const int shift = 16 * (i & 1);
            float lo = static_cast<float>(static_cast<int8_t>((word >> shift) & 0xFFu)) * sc;
            float hi = static_cast<float>(static_cast<int8_t>((word >> (shift + 8)) & 0xFFu)) * sc;
            if (need_sat) {
                lo = sat_f16(lo);
                hi = sat_f16(hi);
            }
            const __half2 h = __floats2half2_rn(lo, hi);
            packed[i] = *reinterpret_cast<const unsigned*>(&h);
        }
        return make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }

#if __CUDA_ARCH__ >= 800
    template <bool IS_K>
    __device__ __forceinline__ void cp_async8_one(void*, size_t, int, bool) const {}
#endif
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

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ int sigma_swizzle(int row, int col) {
    return (col & ~63) + ((col & 63) ^ ((row & 7) << 3));
}

__device__ __forceinline__ unsigned sigma_pack_f16(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void sigma_ldmatrix_x4_trans(unsigned (&r)[4], const void* smem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void sigma_mma_f16(
    float (&c)[4],
    const unsigned (&a)[4],
    unsigned b0,
    unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float sigma_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool IS_K, int HD, int BK, int THREADS, typename PrefixReader>
__device__ __forceinline__ bool sigma_stage_kv_tile(
    uint16_t* dst,
    const float* kv_blk,
    const PrefixReader& reader,
    int t0,
    int eff_prefix_len,
    int total_keys,
    int kv_stride,
    int kv_off,
    int tid)
{
    constexpr int VEC_PER_ROW = HD / 8;
    constexpr int TOTAL_VECS = BK * VEC_PER_ROW;
    const bool all_prefix = (t0 + BK <= eff_prefix_len);
    const bool all_valid = (t0 + BK <= total_keys);

    if constexpr (PrefixReader::kCanCpAsync) {
        if (all_prefix) {
            const bool no_wrap = (t0 + BK <= reader.cache_len);
#pragma unroll 2
            for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
                const int j = idx / VEC_PER_ROW;
                const int d = (idx % VEC_PER_ROW) * 8;
                const int t = t0 + j;
                const size_t slot = no_wrap ? (size_t)t : ((size_t)t % (size_t)reader.cache_len);
                reader.template cp_async8_one<IS_K>(
                    dst + j * HD + sigma_swizzle(j, d), slot, kv_off + d, true);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            return true;
        }
    }

    if (t0 >= eff_prefix_len) {
        const float* base = kv_blk + (size_t)(t0 - eff_prefix_len) * (size_t)kv_stride + kv_off;
#pragma unroll 1
        for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
            const int j = idx / VEC_PER_ROW;
            const int d = (idx % VEC_PER_ROW) * 8;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (all_valid || (t0 + j < total_keys)) {
                const float* src = base + (size_t)j * (size_t)kv_stride + d;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                packed = make_uint4(
                    sigma_pack_f16(v0.x, v0.y),
                    sigma_pack_f16(v0.z, v0.w),
                    sigma_pack_f16(v1.x, v1.y),
                    sigma_pack_f16(v1.z, v1.w));
            }
            *reinterpret_cast<uint4*>(dst + j * HD + sigma_swizzle(j, d)) = packed;
        }
        return false;
    }

    if (all_prefix) {
        const bool no_wrap = (t0 + BK <= reader.cache_len);
#pragma unroll 1
        for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
            const int j = idx / VEC_PER_ROW;
            const int d = (idx % VEC_PER_ROW) * 8;
            const int t = t0 + j;
            const size_t slot = no_wrap ? (size_t)t : ((size_t)t % (size_t)reader.cache_len);
            *reinterpret_cast<uint4*>(dst + j * HD + sigma_swizzle(j, d)) =
                reader.template load8_one<IS_K>(slot, kv_off + d);
        }
        return false;
    }

#pragma unroll 1
    for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
        const int j = idx / VEC_PER_ROW;
        const int d = (idx % VEC_PER_ROW) * 8;
        const int t = t0 + j;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (all_valid || (t < total_keys)) {
            if (t < eff_prefix_len) {
                const size_t slot =
                    t < reader.cache_len ? (size_t)t : ((size_t)t % (size_t)reader.cache_len);
                packed = reader.template load8_one<IS_K>(slot, kv_off + d);
            } else {
                const float* src =
                    kv_blk + (size_t)(t - eff_prefix_len) * (size_t)kv_stride + kv_off + d;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                packed = make_uint4(
                    sigma_pack_f16(v0.x, v0.y),
                    sigma_pack_f16(v0.z, v0.w),
                    sigma_pack_f16(v1.x, v1.y),
                    sigma_pack_f16(v1.z, v1.w));
            }
        }
        *reinterpret_cast<uint4*>(dst + j * HD + sigma_swizzle(j, d)) = packed;
    }
    return false;
}
#endif

// GQA-packed bidirectional F16 MMA Tensor Core block attention for Ampere+.
// Every valid query row attends to all keys `0 .. eff_prefix_len + block_len`
// (ring-wrapped prefix slots followed by ephemeral F32 block KV rows).
template <int HD, int WARPS, int WARP_ROWS, int BK, typename PrefixReader>
__global__ void __launch_bounds__(WARPS * 32) sigma_block_attn_mma_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    PrefixReader reader,
    float* __restrict__ out,
    int block_len,
    int prefix_len,
    const int* __restrict__ prefix_len_dev,
    int causal_in_block,
    int kv_stride,
    int n_head,
    int group,
    float scale,
    float softcap)
{
#if __CUDA_ARCH__ >= 800
    constexpr int THREADS = WARPS * 32;
    constexpr int BQ = WARP_ROWS * 16;
    constexpr int D_SPLITS = WARPS / WARP_ROWS;
    constexpr int HD_OUT = HD / D_SPLITS;
    constexpr int KSTEPS = HD / 16;
    constexpr int NT_S = BK / 8;
    constexpr int NT_O = HD_OUT / 8;
    extern __shared__ __align__(16) uint16_t sigma_mma_smem[];
    uint16_t* qf_smem = sigma_mma_smem;
    uint16_t* ks = sigma_mma_smem;
    uint16_t* vs = ks + BK * HD;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warp_row = warp / D_SPLITS;
    const int d_out0 = (warp % D_SPLITS) * HD_OUT;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int kv_head = blockIdx.y;
    const int kv_off = kv_head * HD;
    const size_t q_stride = (size_t)n_head * (size_t)HD;
    const int flat0 = (int)blockIdx.x * BQ;

    for (int idx = tid; idx < BQ * (HD / 4); idx += THREADS) {
        const int qv = idx / (HD / 4);
        const int d = (idx % (HD / 4)) * 4;
        const int flat = flat0 + qv;
        const int r = flat / group;
        const int h = kv_head * group + (flat % group);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < block_len) {
            v = *reinterpret_cast<const float4*>(q + (size_t)r * q_stride + (size_t)h * HD + d);
        }
        *reinterpret_cast<uint2*>(qf_smem + qv * HD + sigma_swizzle(qv, d)) =
            make_uint2(sigma_pack_f16(v.x, v.y), sigma_pack_f16(v.z, v.w));
    }
    __syncthreads();

    unsigned qf[KSTEPS][4];
#pragma unroll
    for (int ks_i = 0; ks_i < KSTEPS; ++ks_i) {
        const int mi = lane >> 3;
        const int row = warp_row * 16 + (lane & 7) + ((mi & 1) << 3);
        const int col = ks_i * 16 + ((mi >> 1) << 3);
        qb_ldmatrix_x4(qf[ks_i], qf_smem + row * HD + sigma_swizzle(row, col));
    }
    __syncthreads();

    const int eff_prefix_len = prefix_len_dev ? max(0, *prefix_len_dev) : prefix_len;
    const int total_keys = eff_prefix_len + block_len;
    const int max_cta_row = min(block_len - 1, (flat0 + BQ - 1) / group);
    const int cta_keys = causal_in_block != 0
                             ? min(total_keys, eff_prefix_len + max_cta_row + 1)
                             : total_keys;
    const int row_key_limit[2] = {
        causal_in_block != 0
            ? min(total_keys, eff_prefix_len + ((flat0 + warp_row * 16 + g) / group) + 1)
            : total_keys,
        causal_in_block != 0
            ? min(total_keys, eff_prefix_len + ((flat0 + warp_row * 16 + g + 8) / group) + 1)
            : total_keys,
    };
    const int unmasked_limit = causal_in_block != 0 ? eff_prefix_len : total_keys;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = scale * LOG2E;
    const bool no_softcap = (softcap == 0.0f);

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[NT_O][4];
#pragma unroll
    for (int i = 0; i < NT_O; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            o[i][e] = 0.0f;
        }
    }

    if (cta_keys > 0) {
        if (sigma_stage_kv_tile<true, HD, BK, THREADS>(
                ks, k_blk, reader, 0, eff_prefix_len, cta_keys, kv_stride, kv_off, tid)) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
    }

    for (int t0 = 0; t0 < cta_keys; t0 += BK) {
        const bool v_async = sigma_stage_kv_tile<false, HD, BK, THREADS>(
            vs, v_blk, reader, t0, eff_prefix_len, cta_keys, kv_stride, kv_off, tid);

        float s[NT_S][4];
#pragma unroll
        for (int i = 0; i < NT_S; ++i) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[i][e] = 0.0f;
            }
        }
#pragma unroll
        for (int ks_i = 0; ks_i < KSTEPS; ++ks_i) {
#pragma unroll
            for (int nt = 0; nt < NT_S; nt += 2) {
                const int mi = lane >> 3;
                const int key = (nt + (mi >> 1)) * 8 + (lane & 7);
                const int col = ks_i * 16 + ((mi & 1) << 3);
                unsigned b[4];
                qb_ldmatrix_x4(b, ks + key * HD + sigma_swizzle(lane, col));
                sigma_mma_f16(s[nt], qf[ks_i], b[0], b[1]);
                sigma_mma_f16(s[nt + 1], qf[ks_i], b[2], b[3]);
            }
        }

        float alpha[2];
        unsigned p_frag[BK / 16][4];
        if (no_softcap && (t0 + BK <= unmasked_limit)) {
            float tmax_raw[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < NT_S; ++nt) {
                tmax_raw[0] = fmaxf(tmax_raw[0], fmaxf(s[nt][0], s[nt][1]));
                tmax_raw[1] = fmaxf(tmax_raw[1], fmaxf(s[nt][2], s[nt][3]));
            }
            float neg_m[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                tmax_raw[i] = fmaxf(tmax_raw[i], __shfl_xor_sync(0xffffffffu, tmax_raw[i], 1));
                tmax_raw[i] = fmaxf(tmax_raw[i], __shfl_xor_sync(0xffffffffu, tmax_raw[i], 2));
                const float m_new = fmaxf(m[i], tmax_raw[i] * scale_log2);
                alpha[i] = sigma_ex2(m[i] - m_new);
                m[i] = m_new;
                l[i] *= alpha[i];
                neg_m[i] = -m_new;
            }
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
                const float p00 = sigma_ex2(fmaf(s[2 * kk][0], scale_log2, neg_m[0]));
                const float p01 = sigma_ex2(fmaf(s[2 * kk][1], scale_log2, neg_m[0]));
                const float p02 = sigma_ex2(fmaf(s[2 * kk][2], scale_log2, neg_m[1]));
                const float p03 = sigma_ex2(fmaf(s[2 * kk][3], scale_log2, neg_m[1]));
                const float p10 = sigma_ex2(fmaf(s[2 * kk + 1][0], scale_log2, neg_m[0]));
                const float p11 = sigma_ex2(fmaf(s[2 * kk + 1][1], scale_log2, neg_m[0]));
                const float p12 = sigma_ex2(fmaf(s[2 * kk + 1][2], scale_log2, neg_m[1]));
                const float p13 = sigma_ex2(fmaf(s[2 * kk + 1][3], scale_log2, neg_m[1]));
                l[0] += p00 + p01 + p10 + p11;
                l[1] += p02 + p03 + p12 + p13;
                p_frag[kk][0] = sigma_pack_f16(p00, p01);
                p_frag[kk][1] = sigma_pack_f16(p02, p03);
                p_frag[kk][2] = sigma_pack_f16(p10, p11);
                p_frag[kk][3] = sigma_pack_f16(p12, p13);
            }
        } else {
            float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < NT_S; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int key = t0 + nt * 8 + t4 * 2 + (e & 1);
                    const bool valid = key < row_key_limit[i];
                    float sc = s[nt][e] * scale;
                    if (!no_softcap) {
                        sc = softcap * tanhf(sc / softcap);
                    }
                    sc = valid ? (sc * LOG2E) : -INFINITY;
                    s[nt][e] = sc;
                    tmax[i] = fmaxf(tmax[i], sc);
                }
            }
            float neg_m[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffffu, tmax[i], 1));
                tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffffu, tmax[i], 2));
                const float m_new = fmaxf(m[i], tmax[i]);
                const float m_use = m_new == -INFINITY ? 0.0f : m_new;
                alpha[i] = sigma_ex2(m[i] - m_use);
                m[i] = m_new;
                l[i] *= alpha[i];
                neg_m[i] = -m_use;
            }
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
                const float p00 = sigma_ex2(s[2 * kk][0] + neg_m[0]);
                const float p01 = sigma_ex2(s[2 * kk][1] + neg_m[0]);
                const float p02 = sigma_ex2(s[2 * kk][2] + neg_m[1]);
                const float p03 = sigma_ex2(s[2 * kk][3] + neg_m[1]);
                const float p10 = sigma_ex2(s[2 * kk + 1][0] + neg_m[0]);
                const float p11 = sigma_ex2(s[2 * kk + 1][1] + neg_m[0]);
                const float p12 = sigma_ex2(s[2 * kk + 1][2] + neg_m[1]);
                const float p13 = sigma_ex2(s[2 * kk + 1][3] + neg_m[1]);
                l[0] += p00 + p01 + p10 + p11;
                l[1] += p02 + p03 + p12 + p13;
                p_frag[kk][0] = sigma_pack_f16(p00, p01);
                p_frag[kk][1] = sigma_pack_f16(p02, p03);
                p_frag[kk][2] = sigma_pack_f16(p10, p11);
                p_frag[kk][3] = sigma_pack_f16(p12, p13);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT_O; ++nt) {
            o[nt][0] *= alpha[0];
            o[nt][1] *= alpha[0];
            o[nt][2] *= alpha[1];
            o[nt][3] *= alpha[1];
        }

        if (v_async) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const bool has_next = (t0 + BK < cta_keys);
        bool next_k_async = false;
        if (has_next) {
            next_k_async = sigma_stage_kv_tile<true, HD, BK, THREADS>(
                ks, k_blk, reader, t0 + BK, eff_prefix_len, cta_keys, kv_stride, kv_off, tid);
        }

#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
#pragma unroll
            for (int dt = 0; dt < NT_O; dt += 2) {
                const int mi = lane >> 3;
                const int key = kk * 16 + ((mi & 1) << 3) + (lane & 7);
                const int d = d_out0 + (dt + (mi >> 1)) * 8;
                unsigned b[4];
                sigma_ldmatrix_x4_trans(b, vs + key * HD + sigma_swizzle(lane, d));
                sigma_mma_f16(o[dt], p_frag[kk], b[0], b[1]);
                sigma_mma_f16(o[dt + 1], p_frag[kk], b[2], b[3]);
            }
        }

        if (has_next) {
            if (next_k_async) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int flat = flat0 + warp_row * 16 + g + i * 8;
        const int r = flat / group;
        if (r >= block_len) continue;
        const int h = kv_head * group + (flat % group);
        float* oh = out + (size_t)r * q_stride + (size_t)h * HD + d_out0;
        const float inv = 1.0f / (l[i] + 1e-12f);
#pragma unroll
        for (int nt = 0; nt < NT_O; ++nt) {
            *reinterpret_cast<float2*>(oh + nt * 8 + t4 * 2) =
                make_float2(o[nt][i * 2] * inv, o[nt][i * 2 + 1] * inv);
        }
    }
#else
    __trap();
#endif
}

static inline int sigma_device_sm_major() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 0;
    }
    static std::atomic<int> cached_dev{-1};
    static std::atomic<int> cached_major{0};
    if (cached_dev.load(std::memory_order_acquire) == dev) {
        return cached_major.load(std::memory_order_acquire);
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        return 0;
    }
    cached_major.store(major, std::memory_order_relaxed);
    cached_dev.store(dev, std::memory_order_release);
    return major;
}

template <int HD, int WARPS, int WARP_ROWS, int BK, typename PrefixReader>
static inline int launch_sigma_block_attn_mma(
    const float* q,
    const float* k_blk,
    const float* v_blk,
    PrefixReader reader,
    float* out,
    int block_len,
    int prefix_len,
    const int* prefix_len_dev,
    int causal_in_block,
    int kv_stride,
    int n_head,
    int kv_heads,
    int group,
    float scale,
    float softcap,
    cudaStream_t stream)
{
    constexpr int BQ = WARP_ROWS * 16;
    const size_t smem_bytes = sizeof(uint16_t) * (size_t)(2 * BK) * (size_t)HD;
    const dim3 grid((unsigned)((block_len * group + BQ - 1) / BQ), (unsigned)kv_heads);
    sigma_block_attn_mma_kernel<HD, WARPS, WARP_ROWS, BK, PrefixReader>
        <<<grid, WARPS * 32, smem_bytes, stream>>>(
            q, k_blk, v_blk, reader, out, block_len, prefix_len, prefix_len_dev,
            causal_in_block, kv_stride, n_head, group, scale, softcap);
    return cudaGetLastError();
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

    const int group = n_head / kv_heads;
    if (sigma_device_sm_major() >= 8 && (head_dim == 64 || head_dim == 128) &&
        block_len * group >= 16 && (prefix_len > 0 || prefix_len_dev != nullptr) &&
        guided == 0 && ring != 0 && window == 0 &&
        sink_logits == nullptr && sparse_indices == nullptr &&
        min_prefix_pos == 0 && min_prefix_pos_dev == nullptr && (kv_stride & 7) == 0) {
        if (head_dim == 64) {
            return launch_sigma_block_attn_mma<64, 4, 2, 64>(
                q, k_blk, v_blk, reader, out, block_len, prefix_len, prefix_len_dev,
                causal_in_block, kv_stride, n_head, kv_heads, group, scale, softcap, stream);
        }
        return launch_sigma_block_attn_mma<128, 4, 2, 64>(
            q, k_blk, v_blk, reader, out, block_len, prefix_len, prefix_len_dev,
            causal_in_block, kv_stride, n_head, kv_heads, group, scale, softcap, stream);
    }

    const int blocks_per_half =
        (block_len + SIGMA_ATTN_ROWS_PER_BLK - 1) / SIGMA_ATTN_ROWS_PER_BLK;
    const int grid_x = guided ? (2 * blocks_per_half) : blocks_per_half;
    const dim3 grid((unsigned)grid_x, (unsigned)n_head);
    const dim3 block(32, SIGMA_ATTN_ROWS_PER_BLK);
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
