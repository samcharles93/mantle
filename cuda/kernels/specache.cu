#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

#include "kv_fp4.h"
#include "quant_act.h"

// SpeCache CUDA kernels:
//   1. specache_calib_stats_kernel: per-channel mean, rms, inv_rms (f64 accum).
//   2. specache_quantize_keys_kernel: pack F32 keys into 1-bit (6 B/32) or
//      2-bit (12 B/32) channel-calibrated proxies.
//   3. specache_score_proxy_topk: two-pass online softmax GQA importance
//      scoring + deterministic bitonic Top-K selection in bounded scratch.
//   4. specache_append_kv / specache_scatter_misses: head-major exact VRAM
//      cache ([kv_heads, total_slots, head_dim]) append and batch miss scatter
//      for F16, Q8, and Hadamard-rotated FP4 KV caches.
//   5. specache_attend_gathered_kernel: exact GQA online-softmax attention
//      over per-KV-head gathered slot tables (F16, Q8, and FP4).
//   6. specache_prefill_tile_merge_kernel: exact FlashAttention-style online
//      softmax tile merge for chunked long prefill (F16, Q8, and FP4).

namespace {

constexpr int kProxyBlock = 32;
constexpr int kMaxTopK = 2048;
constexpr int kMaxScoreChunks = 64;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_min(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float apply_softcap(float s, float softcap) {
    return (softcap > 0.0f) ? (tanhf(s / softcap) * softcap) : s;
}

// Packs `(score, pos)` into a u64 so larger score wins and exact ties break in
// favour of smaller `pos`. Sentinel `0ull` is strictly below every valid key.
__device__ __forceinline__ uint64_t pack_specache_key(float score, uint32_t pos) {
    if (isnan(score)) {
        score = -INFINITY;
    }
    if (score == 0.0f) {
        score = 0.0f;
    }
    uint32_t bits = __float_as_uint(score);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    uint32_t ordered = bits ^ mask;
    return (static_cast<uint64_t>(ordered) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - pos);
}

__device__ __forceinline__ void merge_online_ml(
    float& m_acc,
    float& l_acc,
    float m_in,
    float l_in) {
    if (l_in <= 0.0f || m_in == -INFINITY) {
        return;
    }
    if (l_acc <= 0.0f || m_acc == -INFINITY) {
        m_acc = m_in;
        l_acc = l_in;
        return;
    }
    if (m_in > m_acc) {
        l_acc = l_acc * expf(m_acc - m_in) + l_in;
        m_acc = m_in;
    } else {
        l_acc += l_in * expf(m_in - m_acc);
    }
}

// Decodes one lane's approximate normalized key element from a packed 1-bit or
// 2-bit 32-element proxy block.
template <int BITS>
__device__ __forceinline__ float load_proxy_lane(
    const uint8_t* __restrict__ proxy_row,
    int blk,
    int lane) {
    if constexpr (BITS == 1) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(proxy_row + (size_t)blk * 6);
        uint32_t mask = static_cast<uint32_t>(__ldg(p16)) |
                        (static_cast<uint32_t>(__ldg(p16 + 1)) << 16);
        float scale = __half2float(__ushort_as_half(__ldg(p16 + 2)));
        return ((mask >> lane) & 1u) ? scale : -scale;
    } else {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(proxy_row + (size_t)blk * 12);
        uint32_t w = __ldg(p32 + (lane >> 4));
        uint32_t sz = __ldg(p32 + 2);
        uint32_t code = (w >> ((lane & 15) * 2)) & 3u;
        float scale = __half2float(__ushort_as_half(static_cast<uint16_t>(sz & 0xFFFFu)));
        float zp = __half2float(__ushort_as_half(static_cast<uint16_t>(sz >> 16)));
        return fmaf(scale, static_cast<float>(code), zp);
    }
}

// Full Batcher bitonic sort over power-of-2 `len` elements in shared memory.
// Every compare-swap stage operates on disjoint pairs followed by a barrier.
__device__ __forceinline__ void bitonic_sort_u64(
    uint64_t* __restrict__ arr,
    int len,
    bool ascending) {
    const int tid = threadIdx.x;
    for (int k = 2; k <= len; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < len; idx += blockDim.x) {
                int ixj = idx ^ j;
                if (ixj > idx) {
                    uint64_t a = arr[idx];
                    uint64_t b = arr[ixj];
                    bool want_asc = ((idx & k) == 0) ? ascending : !ascending;
                    if (want_asc ? (a > b) : (a < b)) {
                        arr[idx] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Single bitonic merge pass (`log2(len)` stages) restoring monotonic order
// on a bitonic sequence of power-of-2 length `len`.
__device__ __forceinline__ void bitonic_merge_u64(
    uint64_t* __restrict__ arr,
    int len,
    bool ascending) {
    const int tid = threadIdx.x;
    for (int j = len >> 1; j > 0; j >>= 1) {
        for (int idx = tid; idx < len; idx += blockDim.x) {
            int ixj = idx ^ j;
            if (ixj > idx) {
                uint64_t a = arr[idx];
                uint64_t b = arr[ixj];
                if (ascending ? (a > b) : (a < b)) {
                    arr[idx] = b;
                    arr[ixj] = a;
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Per-channel calibration statistics (mean, rms, inv_rms)
// ---------------------------------------------------------------------------

__global__ void specache_calib_stats_kernel(
    const float* __restrict__ keys,
    float* __restrict__ mean_out,
    float* __restrict__ rms_out,
    float* __restrict__ inv_rms_out,
    int n_rows,
    int kv_stride) {
    constexpr int kWarps = 8;
    const int tx = threadIdx.x & 31;
    const int ty = threadIdx.x >> 5;
    const int c = blockIdx.x * 32 + tx;

    __shared__ double s_acc[kWarps][32];
    __shared__ float s_mean[32];

    double sum = 0.0;
    if (c < kv_stride) {
        for (int r = ty; r < n_rows; r += kWarps) {
            sum += static_cast<double>(keys[(size_t)r * (size_t)kv_stride + (size_t)c]);
        }
    }
    s_acc[ty][tx] = sum;
    __syncthreads();

    if (ty == 0 && c < kv_stride) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_acc[w][tx];
        }
        float m = static_cast<float>(total / static_cast<double>(n_rows));
        s_mean[tx] = m;
        mean_out[c] = m;
    }
    __syncthreads();

    double var_sum = 0.0;
    if (c < kv_stride) {
        const float m = s_mean[tx];
        for (int r = ty; r < n_rows; r += kWarps) {
            double d = static_cast<double>(
                keys[(size_t)r * (size_t)kv_stride + (size_t)c] - m);
            var_sum += d * d;
        }
    }
    s_acc[ty][tx] = var_sum;
    __syncthreads();

    if (ty == 0 && c < kv_stride) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_acc[w][tx];
        }
        float r = static_cast<float>(sqrt(total / static_cast<double>(n_rows)));
        float clamped = (isfinite(r) && r > 1e-5f) ? r : 1.0f;
        rms_out[c] = clamped;
        inv_rms_out[c] = 1.0f / clamped;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Channel-calibrated 1-bit / 2-bit key proxy packer
// ---------------------------------------------------------------------------

template <int BITS>
__global__ void specache_quantize_keys_kernel(
    const float* __restrict__ keys,
    const float* __restrict__ mean,
    const float* __restrict__ inv_rms,
    uint8_t* __restrict__ proxy_out,
    int start_pos,
    int n_rows,
    int kv_stride,
    int blocks_per_row) {
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const size_t total_blocks = (size_t)n_rows * (size_t)blocks_per_row;
    const size_t stride_warps = (size_t)gridDim.x * (size_t)warps_per_block;

    for (size_t linear = (size_t)blockIdx.x * (size_t)warps_per_block + (size_t)(threadIdx.x >> 5);
         linear < total_blocks;
         linear += stride_warps) {
        const size_t row = linear / (size_t)blocks_per_row;
        const int blk = static_cast<int>(linear - row * (size_t)blocks_per_row);
        const int col = blk * kProxyBlock + lane;
        float v = keys[row * (size_t)kv_stride + (size_t)col];
        if (mean != nullptr && inv_rms != nullptr) {
            v = (v - mean[col]) * inv_rms[col];
        }

        const size_t dst_blk = ((size_t)start_pos + row) * (size_t)blocks_per_row + (size_t)blk;
        if constexpr (BITS == 1) {
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, v >= 0.0f);
            float abs_sum = warp_reduce_sum(fabsf(v));
            if (lane == 0) {
                float sc = fminf(fmaxf(abs_sum * (1.0f / 32.0f), 0.0f), 65504.0f);
                uint16_t sc_h = __half_as_ushort(__float2half(sc));
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(proxy_out + dst_blk * 6);
                dst16[0] = static_cast<uint16_t>(mask & 0xFFFFu);
                dst16[1] = static_cast<uint16_t>(mask >> 16);
                dst16[2] = sc_h;
            }
        } else {
            float lo = warp_reduce_min(v);
            float hi = warp_reduce_max(v);
            if (!isfinite(lo) || !isfinite(hi)) {
                lo = 0.0f;
                hi = 0.0f;
            }
            float range = hi - lo;
            uint16_t zp_h = __half_as_ushort(
                __float2half(fminf(fmaxf(lo, -65504.0f), 65504.0f)));
            float zp_f = __half2float(__ushort_as_half(zp_h));
            uint16_t sc_h = 0;
            float inv_scale = 0.0f;
            if (range > 1e-12f) {
                float sc = fminf(fmaxf(range * (1.0f / 3.0f), 0.0f), 65504.0f);
                sc_h = __half_as_ushort(__float2half(sc));
                float sf = __half2float(__ushort_as_half(sc_h));
                if (sf != 0.0f) {
                    inv_scale = 1.0f / sf;
                }
            }
            uint32_t code = 0u;
            if (inv_scale != 0.0f) {
                float qf = roundf((v - zp_f) * inv_scale);
                qf = fminf(fmaxf(qf, 0.0f), 3.0f);
                code = static_cast<uint32_t>(qf);
            }
            uint32_t w0 = (lane < 16) ? (code << (lane * 2)) : 0u;
            uint32_t w1 = (lane >= 16) ? (code << ((lane - 16) * 2)) : 0u;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                w0 |= __shfl_xor_sync(0xFFFFFFFFu, w0, off);
                w1 |= __shfl_xor_sync(0xFFFFFFFFu, w1, off);
            }
            if (lane == 0) {
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(proxy_out + dst_blk * 12);
                dst32[0] = w0;
                dst32[1] = w1;
                dst32[2] = static_cast<uint32_t>(sc_h) | (static_cast<uint32_t>(zp_h) << 16);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: GQA proxy softmax-mass scoring + deterministic Top-K
// ---------------------------------------------------------------------------

__global__ void specache_fill_trivial_middle_kernel(
    int* __restrict__ out_pos,
    int kv_heads,
    int top_k,
    int middle_start,
    int middle_len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kv_heads * top_k;
    if (idx >= total) {
        return;
    }
    const int i = idx % top_k;
    out_pos[idx] = (i < middle_len) ? (middle_start + i) : -1;
}

// Pre-loads `q_eff = q * rms` for one KV head's GQA group into shared memory.
__device__ __forceinline__ void load_q_eff_smem(
    float* __restrict__ q_smem,
    const float* __restrict__ q,
    const float* __restrict__ rms_head,
    int h0,
    int per_kv,
    int head_dim) {
    const int total_q = per_kv * head_dim;
    for (int idx = threadIdx.x; idx < total_q; idx += blockDim.x) {
        int g = idx / head_dim;
        int d = idx - g * head_dim;
        float qv = q[(size_t)(h0 + g) * (size_t)head_dim + (size_t)d];
        if (rms_head != nullptr) {
            qv *= rms_head[d];
        }
        q_smem[idx] = qv;
    }
}

// Extracts positions from descending `top[0..top_k)`, sorts them ascending in
// `buf[0..top_pow2)`, and writes `out_pos[kv_h, 0..top_k)`.
__device__ __forceinline__ void emit_sorted_positions(
    const uint64_t* __restrict__ top,
    uint64_t* __restrict__ buf,
    int* __restrict__ out_pos,
    int kv_h,
    int top_k,
    int top_pow2) {
    const int tid = threadIdx.x;
    for (int i = tid; i < top_pow2; i += blockDim.x) {
        if (i < top_k) {
            uint32_t inv_pos = static_cast<uint32_t>(top[i] & 0xFFFFFFFFull);
            buf[i] = static_cast<uint64_t>(0xFFFFFFFFu - inv_pos);
        } else {
            buf[i] = 0xFFFFFFFFFFFFFFFFull;
        }
    }
    __syncthreads();
    bitonic_sort_u64(buf, top_pow2, true);
    for (int i = tid; i < top_k; i += blockDim.x) {
        out_pos[(size_t)kv_h * (size_t)top_k + (size_t)i] = static_cast<int>(buf[i]);
    }
}

// Scores a group of up to 8 GQA query heads against one proxy key row `(pos, kv_h)`.
template <int BITS>
__device__ __forceinline__ void dot_proxy_gqa_group(
    const uint8_t* __restrict__ proxy_head,
    const float* __restrict__ q_src,
    const float* __restrict__ rms_head,
    bool q_is_prefolded,
    int head_dim,
    int head_blocks,
    int g_cnt,
    int lane,
    float dots_out[8]) {
#pragma unroll
    for (int gi = 0; gi < 8; ++gi) {
        dots_out[gi] = 0.0f;
    }
    for (int b = 0; b < head_blocks; ++b) {
        const float k_val = load_proxy_lane<BITS>(proxy_head, b, lane);
        const int d = b * kProxyBlock + lane;
        const float r_val = (!q_is_prefolded && rms_head != nullptr) ? __ldg(rms_head + d) : 1.0f;
#pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < g_cnt) {
                float qv = q_src[(size_t)gi * (size_t)head_dim + (size_t)d];
                if (!q_is_prefolded && rms_head != nullptr) {
                    qv *= r_val;
                }
                dots_out[gi] = fmaf(qv, k_val, dots_out[gi]);
            }
        }
    }
#pragma unroll
    for (int gi = 0; gi < 8; ++gi) {
        if (gi < g_cnt) {
            dots_out[gi] = warp_reduce_sum(dots_out[gi]);
        }
    }
}

template <int BITS>
__global__ void specache_proxy_stats_kernel(
    const float* __restrict__ q,
    const float* __restrict__ rms,
    const uint8_t* __restrict__ proxy,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ head_max,
    float* __restrict__ head_inv_sum,
    int middle_start,
    int middle_end,
    int n_chunks,
    int n_head,
    int kv_heads,
    int head_dim,
    float inv_sqrt_d,
    float softcap,
    bool q_cached) {
    constexpr int kWarps = 8;
    constexpr int kBlockBytes = (BITS == 1) ? 6 : 12;
    const int chunk_id = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int per_kv = n_head / kv_heads;
    const int h0 = kv_h * per_kv;
    const int head_blocks = head_dim / kProxyBlock;
    const int blocks_per_row = kv_heads * head_blocks;
    const size_t row_bytes = (size_t)blocks_per_row * (size_t)kBlockBytes;
    const size_t head_byte_off = (size_t)kv_h * (size_t)head_blocks * (size_t)kBlockBytes;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float q_smem[];
    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];

    const float* rms_head = (rms != nullptr) ? (rms + (size_t)kv_h * (size_t)head_dim) : nullptr;
    if (q_cached) {
        load_q_eff_smem(q_smem, q, rms_head, h0, per_kv, head_dim);
        __syncthreads();
    }

    const int middle_len = middle_end - middle_start;
    const int chunk_len = (middle_len + n_chunks - 1) / n_chunks;
    const int lo = middle_start + chunk_id * chunk_len;
    const int hi = min(middle_end, lo + chunk_len);

    for (int g_base = 0; g_base < per_kv; g_base += 8) {
        const int g_cnt = min(8, per_kv - g_base);
        const float* q_grp = q_cached
            ? (q_smem + (size_t)g_base * (size_t)head_dim)
            : (q + (size_t)(h0 + g_base) * (size_t)head_dim);

        float m_w[8];
        float l_w[8];
#pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            m_w[gi] = -INFINITY;
            l_w[gi] = 0.0f;
        }

        for (int pos = lo + warp_id; pos < hi; pos += kWarps) {
            const uint8_t* proxy_head = proxy + (size_t)pos * row_bytes + head_byte_off;
            float dots[8];
            dot_proxy_gqa_group<BITS>(
                proxy_head, q_grp, rms_head, q_cached, head_dim, head_blocks, g_cnt, lane, dots);
            if (lane == 0) {
#pragma unroll
                for (int gi = 0; gi < 8; ++gi) {
                    if (gi < g_cnt) {
                        float s = apply_softcap(dots[gi] * inv_sqrt_d, softcap);
                        if (m_w[gi] == -INFINITY) {
                            m_w[gi] = s;
                            l_w[gi] = 1.0f;
                        } else if (s > m_w[gi]) {
                            l_w[gi] = l_w[gi] * expf(m_w[gi] - s) + 1.0f;
                            m_w[gi] = s;
                        } else {
                            l_w[gi] += expf(s - m_w[gi]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < g_cnt) {
                if (lane == 0) {
                    sm_m[warp_id] = m_w[gi];
                    sm_l[warp_id] = l_w[gi];
                }
                __syncthreads();
                if (tid == 0) {
                    float m_all = -INFINITY;
                    float l_all = 0.0f;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) {
                        merge_online_ml(m_all, l_all, sm_m[w], sm_l[w]);
                    }
                    const int h = h0 + g_base + gi;
                    if (n_chunks == 1) {
                        head_max[h] = m_all;
                        head_inv_sum[h] = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
                    } else {
                        part_m[(size_t)chunk_id * (size_t)n_head + (size_t)h] = m_all;
                        part_l[(size_t)chunk_id * (size_t)n_head + (size_t)h] = l_all;
                    }
                }
                __syncthreads();
            }
        }
    }
}

__global__ void specache_proxy_stats_reduce_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ head_max,
    float* __restrict__ head_inv_sum,
    int n_chunks,
    int n_head) {
    const int h = blockIdx.x;
    if (h >= n_head) {
        return;
    }
    const int lane = threadIdx.x;
    float m = -INFINITY;
    float l = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        merge_online_ml(
            m,
            l,
            part_m[(size_t)c * (size_t)n_head + (size_t)h],
            part_l[(size_t)c * (size_t)n_head + (size_t)h]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, m, off);
        float ol = __shfl_down_sync(0xFFFFFFFFu, l, off);
        if (lane < off) {
            merge_online_ml(m, l, om, ol);
        }
    }
    if (lane == 0) {
        head_max[h] = m;
        head_inv_sum[h] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
}

template <int BITS>
__global__ void specache_proxy_score_chunk_topk_kernel(
    const float* __restrict__ q,
    const float* __restrict__ rms,
    const uint8_t* __restrict__ proxy,
    const float* __restrict__ head_max,
    const float* __restrict__ head_inv_sum,
    uint64_t* __restrict__ chunk_topk,
    int* __restrict__ out_pos,
    int middle_start,
    int middle_end,
    int n_chunks,
    int top_k,
    int top_pow2,
    int n_head,
    int kv_heads,
    int head_dim,
    float inv_sqrt_d,
    float softcap,
    bool q_cached) {
    constexpr int kWarps = 8;
    constexpr int kBlockBytes = (BITS == 1) ? 6 : 12;
    const int chunk_id = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int per_kv = n_head / kv_heads;
    const int h0 = kv_h * per_kv;
    const int head_blocks = head_dim / kProxyBlock;
    const int blocks_per_row = kv_heads * head_blocks;
    const size_t row_bytes = (size_t)blocks_per_row * (size_t)kBlockBytes;
    const size_t head_byte_off = (size_t)kv_h * (size_t)head_blocks * (size_t)kBlockBytes;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ uint64_t smem[];
    uint64_t* top = smem;
    uint64_t* buf = smem + top_pow2;
    float* q_smem = reinterpret_cast<float*>(smem + 2 * top_pow2);

    const float* rms_head = (rms != nullptr) ? (rms + (size_t)kv_h * (size_t)head_dim) : nullptr;
    if (q_cached) {
        load_q_eff_smem(q_smem, q, rms_head, h0, per_kv, head_dim);
    }
    for (int i = tid; i < top_pow2; i += blockDim.x) {
        top[i] = 0ull;
    }
    __syncthreads();

    const int middle_len = middle_end - middle_start;
    const int chunk_len = (middle_len + n_chunks - 1) / n_chunks;
    const int lo = middle_start + chunk_id * chunk_len;
    const int hi = min(middle_end, lo + chunk_len);

    for (int batch = lo; batch < hi; batch += top_pow2) {
        for (int local = warp_id; local < top_pow2; local += kWarps) {
            const int pos = batch + local;
            if (pos < hi) {
                const uint8_t* proxy_head = proxy + (size_t)pos * row_bytes + head_byte_off;
                float mass = 0.0f;
                for (int g_base = 0; g_base < per_kv; g_base += 8) {
                    const int g_cnt = min(8, per_kv - g_base);
                    const float* q_grp = q_cached
                        ? (q_smem + (size_t)g_base * (size_t)head_dim)
                        : (q + (size_t)(h0 + g_base) * (size_t)head_dim);
                    float dots[8];
                    dot_proxy_gqa_group<BITS>(
                        proxy_head, q_grp, rms_head, q_cached, head_dim, head_blocks, g_cnt, lane, dots);
                    if (lane == 0) {
#pragma unroll
                        for (int gi = 0; gi < 8; ++gi) {
                            if (gi < g_cnt) {
                                const int h = h0 + g_base + gi;
                                float s = apply_softcap(dots[gi] * inv_sqrt_d, softcap);
                                mass += expf(s - head_max[h]) * head_inv_sum[h];
                            }
                        }
                    }
                }
                if (lane == 0) {
                    buf[local] = pack_specache_key(mass, static_cast<uint32_t>(pos));
                }
            } else if (lane == 0) {
                buf[local] = 0ull;
            }
        }
        __syncthreads();

        bitonic_sort_u64(buf, top_pow2, true);
        for (int i = tid; i < top_pow2; i += blockDim.x) {
            if (buf[i] > top[i]) {
                top[i] = buf[i];
            }
        }
        __syncthreads();
        bitonic_merge_u64(top, top_pow2, false);
    }

    if (n_chunks == 1) {
        emit_sorted_positions(top, buf, out_pos, kv_h, top_k, top_pow2);
    } else {
        uint64_t* dst = chunk_topk +
            ((size_t)kv_h * (size_t)n_chunks + (size_t)chunk_id) * (size_t)top_k;
        for (int i = tid; i < top_k; i += blockDim.x) {
            dst[i] = top[i];
        }
    }
}

__global__ void specache_topk_merge_kernel(
    const uint64_t* __restrict__ chunk_topk,
    int* __restrict__ out_pos,
    int n_chunks,
    int top_k,
    int top_pow2) {
    const int kv_h = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ uint64_t smem[];
    uint64_t* top = smem;
    uint64_t* buf = smem + top_pow2;

    const uint64_t* base = chunk_topk + (size_t)kv_h * (size_t)n_chunks * (size_t)top_k;
    for (int i = tid; i < top_pow2; i += blockDim.x) {
        top[i] = (i < top_k) ? base[i] : 0ull;
    }
    __syncthreads();

    for (int c = 1; c < n_chunks; ++c) {
        const uint64_t* src = base + (size_t)c * (size_t)top_k;
        // Reverse descending chunk Top-K into ascending `buf` for single-pass merge.
        const int pad = top_pow2 - top_k;
        for (int i = tid; i < top_pow2; i += blockDim.x) {
            buf[i] = (i >= pad) ? src[top_pow2 - 1 - i] : 0ull;
        }
        __syncthreads();
        for (int i = tid; i < top_pow2; i += blockDim.x) {
            if (buf[i] > top[i]) {
                top[i] = buf[i];
            }
        }
        __syncthreads();
        bitonic_merge_u64(top, top_pow2, false);
    }

    emit_sorted_positions(top, buf, out_pos, kv_h, top_k, top_pow2);
}

// ---------------------------------------------------------------------------
// Kernel 4: Head-major exact KV append & miss batch-scatter (F16 / Q8 / FP4)
// ---------------------------------------------------------------------------

template <int E>
__device__ __forceinline__ void fp4_decode_lane(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    int lane,
    float (&out)[E]) {
    const int base = lane * E;
    const float sc = fp4_e4m3_to_f32(__ldg(scales + (base >> 4)));
    if constexpr (E == 1) {
        const uint8_t b = __ldg(packed + (lane >> 1));
        const uint32_t nib = (lane & 1) ? static_cast<uint32_t>(b >> 4)
                                        : static_cast<uint32_t>(b & 0xFu);
        out[0] = (fp4_e2m1_field(nib) * FP4_HALF_FIELD_SCALE) * (sc * FP4_HALF_FIELD_SCALE);
    } else if constexpr (E == 2) {
        const uint8_t b = __ldg(packed + lane);
        const float s1 = sc * FP4_HALF_FIELD_SCALE;
        out[0] = (fp4_e2m1_field(static_cast<uint32_t>(b & 0xFu)) * FP4_HALF_FIELD_SCALE) * s1;
        out[1] = (fp4_e2m1_field(static_cast<uint32_t>(b >> 4)) * FP4_HALF_FIELD_SCALE) * s1;
    } else if constexpr (E == 4) {
        const uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(packed) + lane);
        fp4_unpack_x4(raw, sc, out);
    } else if constexpr (E == 8) {
        const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(packed) + lane);
        fp4_unpack_x8(raw, sc, out);
    } else { // E == 16
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(packed) + lane);
        float lo[8];
        float hi[8];
        fp4_unpack_x8(raw.x, sc, lo);
        fp4_unpack_x8(raw.y, sc, hi);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = lo[i];
            out[i + 8] = hi[i];
        }
    }
}

template <int E>
__global__ void specache_append_kv_fp4_kernel(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    uint8_t* __restrict__ cache_k_fp4,
    uint8_t* __restrict__ cache_k_scales,
    uint8_t* __restrict__ cache_v_fp4,
    uint8_t* __restrict__ cache_v_scales,
    uint8_t* __restrict__ mirror_k_fp4,
    uint8_t* __restrict__ mirror_k_scales,
    uint8_t* __restrict__ mirror_v_fp4,
    uint8_t* __restrict__ mirror_v_scales,
    const int* __restrict__ head_slots,
    int uniform_slot,
    int kv_heads,
    int total_slots) {
    constexpr int D = 32 * E;
    constexpr int kPackedBytes = D / 2;
    constexpr int kScaleBytes = D / 16;
    const int kv_h = blockIdx.x;
    const bool is_v = (blockIdx.y != 0);
    const int row = blockIdx.z;
    if (kv_h >= kv_heads) {
        return;
    }
    const int slot = (head_slots != nullptr) ? head_slots[kv_h] : (uniform_slot + row);
    if (slot < 0 || slot >= total_slots) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t src_head = (size_t)row * (size_t)kv_heads + (size_t)kv_h;
    const float* src = (is_v ? v_f32 : k_f32) + src_head * (size_t)D;
    const size_t dst_row = (size_t)kv_h * (size_t)total_slots + (size_t)slot;
    uint8_t* qdst = (is_v ? cache_v_fp4 : cache_k_fp4) + dst_row * (size_t)kPackedBytes;
    uint8_t* sdst = (is_v ? cache_v_scales : cache_k_scales) + dst_row * (size_t)kScaleBytes;
    fp4_rotate_quantize_head_warp<E>(src, qdst, sdst, lane);

    uint8_t* mq_base = is_v ? mirror_v_fp4 : mirror_k_fp4;
    uint8_t* ms_base = is_v ? mirror_v_scales : mirror_k_scales;
    if (mq_base != nullptr) {
        __syncwarp();
        uint8_t* mqdst = mq_base + src_head * (size_t)kPackedBytes;
        for (int b = lane; b < kPackedBytes; b += 32) {
            mqdst[b] = qdst[b];
        }
        if (ms_base != nullptr) {
            uint8_t* msdst = ms_base + src_head * (size_t)kScaleBytes;
            for (int b = lane; b < kScaleBytes; b += 32) {
                msdst[b] = sdst[b];
            }
        }
    }
}

template <bool USE_Q8>
__global__ void specache_append_kv_kernel(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    uint16_t* __restrict__ cache_k_f16,
    uint16_t* __restrict__ cache_v_f16,
    int8_t* __restrict__ cache_k_q8,
    float* __restrict__ cache_k_scales,
    int8_t* __restrict__ cache_v_q8,
    float* __restrict__ cache_v_scales,
    uint16_t* __restrict__ mirror_k_f16,
    uint16_t* __restrict__ mirror_v_f16,
    int8_t* __restrict__ mirror_k_q8,
    float* __restrict__ mirror_k_scales,
    int8_t* __restrict__ mirror_v_q8,
    float* __restrict__ mirror_v_scales,
    const int* __restrict__ head_slots,
    int uniform_slot,
    int kv_heads,
    int total_slots,
    int head_dim,
    int head_blocks) {
    const int kv_h = blockIdx.x;
    const bool is_v = (blockIdx.y != 0);
    const int row = blockIdx.z;
    if (kv_h >= kv_heads) {
        return;
    }
    const int slot = (head_slots != nullptr) ? head_slots[kv_h] : (uniform_slot + row);
    if (slot < 0 || slot >= total_slots) {
        return;
    }
    const size_t src_head = (size_t)row * (size_t)kv_heads + (size_t)kv_h;
    const float* src = (is_v ? v_f32 : k_f32) + src_head * (size_t)head_dim;
    const size_t dst_row = (size_t)kv_h * (size_t)total_slots + (size_t)slot;

    if constexpr (!USE_Q8) {
        uint16_t* dst = (is_v ? cache_v_f16 : cache_k_f16) + dst_row * (size_t)head_dim;
        uint16_t* mirror_base = is_v ? mirror_v_f16 : mirror_k_f16;
        uint16_t* mdst =
            (mirror_base != nullptr) ? (mirror_base + src_head * (size_t)head_dim) : nullptr;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const uint16_t h = __half_as_ushort(__float2half(src[d]));
            dst[d] = h;
            if (mdst != nullptr) {
                mdst[d] = h;
            }
        }
    } else {
        int8_t* qdst = (is_v ? cache_v_q8 : cache_k_q8) + dst_row * (size_t)head_dim;
        float* sdst = (is_v ? cache_v_scales : cache_k_scales) + dst_row * (size_t)head_blocks;
        int8_t* mq_base = is_v ? mirror_v_q8 : mirror_k_q8;
        float* ms_base = is_v ? mirror_v_scales : mirror_k_scales;
        int8_t* mqdst =
            (mq_base != nullptr) ? (mq_base + src_head * (size_t)head_dim) : nullptr;
        float* msdst =
            (ms_base != nullptr) ? (ms_base + src_head * (size_t)head_blocks) : nullptr;
        const int lane = threadIdx.x & 31;
        const int warps = blockDim.x >> 5;
        for (int blk = threadIdx.x >> 5; blk < head_blocks; blk += warps) {
            mantle_quantize_kv_block_q8(qdst, sdst, src, blk, head_dim, lane);
            if (mqdst != nullptr) {
                const int elem = blk * 32 + lane;
                if (elem < head_dim) {
                    mqdst[elem] = qdst[elem];
                }
                if (lane == 0 && msdst != nullptr) {
                    msdst[blk] = sdst[blk];
                }
            }
        }
    }
}

template <int KV_MODE>
__global__ void specache_scatter_misses_kernel(
    const uint16_t* __restrict__ src_k_f16,
    const uint16_t* __restrict__ src_v_f16,
    const int8_t* __restrict__ src_k_q8,
    const float* __restrict__ src_k_scales,
    const int8_t* __restrict__ src_v_q8,
    const float* __restrict__ src_v_scales,
    const uint8_t* __restrict__ src_k_fp4,
    const uint8_t* __restrict__ src_k_fp4_scales,
    const uint8_t* __restrict__ src_v_fp4,
    const uint8_t* __restrict__ src_v_fp4_scales,
    uint16_t* __restrict__ cache_k_f16,
    uint16_t* __restrict__ cache_v_f16,
    int8_t* __restrict__ cache_k_q8,
    float* __restrict__ cache_k_scales,
    int8_t* __restrict__ cache_v_q8,
    float* __restrict__ cache_v_scales,
    uint8_t* __restrict__ cache_k_fp4,
    uint8_t* __restrict__ cache_k_fp4_scales,
    uint8_t* __restrict__ cache_v_fp4,
    uint8_t* __restrict__ cache_v_fp4_scales,
    const int* __restrict__ miss_desc,
    int n_misses,
    int kv_heads,
    int total_slots,
    int head_dim,
    int head_blocks) {
    const int m = blockIdx.x;
    if (m >= n_misses) {
        return;
    }
    const int kv_h = miss_desc[m * 2];
    const int slot = miss_desc[m * 2 + 1];
    if (kv_h < 0 || kv_h >= kv_heads || slot < 0 || slot >= total_slots) {
        return;
    }
    const size_t dst_row = (size_t)kv_h * (size_t)total_slots + (size_t)slot;

    if constexpr (KV_MODE == KV_MODE_F16) {
        const size_t src_off = (size_t)m * (size_t)head_dim;
        const size_t dst_off = dst_row * (size_t)head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            cache_k_f16[dst_off + (size_t)d] = src_k_f16[src_off + (size_t)d];
            cache_v_f16[dst_off + (size_t)d] = src_v_f16[src_off + (size_t)d];
        }
    } else if constexpr (KV_MODE == KV_MODE_Q8) {
        const size_t src_off = (size_t)m * (size_t)head_dim;
        const size_t dst_off = dst_row * (size_t)head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            cache_k_q8[dst_off + (size_t)d] = src_k_q8[src_off + (size_t)d];
            cache_v_q8[dst_off + (size_t)d] = src_v_q8[src_off + (size_t)d];
        }
        const size_t src_soff = (size_t)m * (size_t)head_blocks;
        const size_t dst_soff = dst_row * (size_t)head_blocks;
        for (int b = threadIdx.x; b < head_blocks; b += blockDim.x) {
            cache_k_scales[dst_soff + (size_t)b] = src_k_scales[src_soff + (size_t)b];
            cache_v_scales[dst_soff + (size_t)b] = src_v_scales[src_soff + (size_t)b];
        }
    } else {
        const int packed_bytes = head_dim >> 1;
        const int scale_bytes = head_dim >> 4;
        const size_t src_poff = (size_t)m * (size_t)packed_bytes;
        const size_t dst_poff = dst_row * (size_t)packed_bytes;
        for (int b = threadIdx.x; b < packed_bytes; b += blockDim.x) {
            cache_k_fp4[dst_poff + (size_t)b] = src_k_fp4[src_poff + (size_t)b];
            cache_v_fp4[dst_poff + (size_t)b] = src_v_fp4[src_poff + (size_t)b];
        }
        const size_t src_soff = (size_t)m * (size_t)scale_bytes;
        const size_t dst_soff = dst_row * (size_t)scale_bytes;
        for (int b = threadIdx.x; b < scale_bytes; b += blockDim.x) {
            cache_k_fp4_scales[dst_soff + (size_t)b] = src_k_fp4_scales[src_soff + (size_t)b];
            cache_v_fp4_scales[dst_soff + (size_t)b] = src_v_fp4_scales[src_soff + (size_t)b];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Exact GQA online-softmax attention over gathered VRAM slots
// ---------------------------------------------------------------------------

template <int MAX_D, bool USE_Q8>
__global__ void specache_attend_gathered_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ cache_k_f16,
    const uint16_t* __restrict__ cache_v_f16,
    const int8_t* __restrict__ cache_k_q8,
    const float* __restrict__ cache_k_scales,
    const int8_t* __restrict__ cache_v_q8,
    const float* __restrict__ cache_v_scales,
    const int* __restrict__ slot_table,
    const int* __restrict__ head_lens,
    float* __restrict__ out,
    int n_head,
    int kv_heads,
    int head_dim,
    int head_blocks,
    int total_slots,
    int slot_stride,
    int attended_len,
    int n_rows,
    int slot_mode,
    float scale,
    float softcap) {
    constexpr int kWarps = 8;
    constexpr int kElems = MAX_D / 32;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    if (h >= n_head || row >= n_rows) {
        return;
    }
    const int per_kv = n_head / kv_heads;
    const int kv_h = h / per_kv;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int len;
    const int* slots;
    if (slot_mode == 3) {
        len = attended_len;
        slots = nullptr;
    } else if (slot_mode == 2) {
        const int* row_hdr = slot_table + (size_t)row * (size_t)slot_stride;
        len = __ldg(row_hdr);
        slots = row_hdr + 1;
    } else if (slot_mode == 1) {
        len = (head_lens != nullptr) ? head_lens[row] : attended_len;
        slots = slot_table + (size_t)row * (size_t)slot_stride;
    } else {
        len = (head_lens != nullptr) ? head_lens[kv_h] : attended_len;
        slots = slot_table + (size_t)kv_h * (size_t)slot_stride;
    }
    const size_t q_head_off = ((size_t)row * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const float* qh = q + q_head_off;
    const size_t head_slot_base = (size_t)kv_h * (size_t)total_slots;

    float q_r[kElems];
    float acc_r[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        int d = lane + e * 32;
        q_r[e] = (d < head_dim) ? qh[d] : 0.0f;
        acc_r[e] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int i = warp_id; i < len; i += kWarps) {
        const int slot = (slots != nullptr) ? __ldg(slots + i) : i;
        if (slot < 0 || slot >= total_slots) {
            continue;
        }
        const size_t row_idx = head_slot_base + (size_t)slot;
        const size_t kv_off = row_idx * (size_t)head_dim;
        const size_t s_off = row_idx * (size_t)head_blocks;

        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) {
                float kval;
                if constexpr (USE_Q8) {
                    kval = static_cast<float>(__ldg(cache_k_q8 + kv_off + d)) *
                           __ldg(cache_k_scales + s_off + (d >> 5));
                } else {
                    kval = __half2float(__ushort_as_half(__ldg(cache_k_f16 + kv_off + d)));
                }
                dot = fmaf(q_r[e], kval, dot);
            }
        }
        dot = warp_reduce_sum(dot);
        float s = apply_softcap(dot * scale, softcap);
        float new_m = fmaxf(m_w, s);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
        float beta = expf(s - new_m);
        l_w = l_w * alpha + beta;
        m_w = new_m;

#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) {
                float vval;
                if constexpr (USE_Q8) {
                    vval = static_cast<float>(__ldg(cache_v_q8 + kv_off + d)) *
                           __ldg(cache_v_scales + s_off + (d >> 5));
                } else {
                    vval = __half2float(__ushort_as_half(__ldg(cache_v_f16 + kv_off + d)));
                }
                acc_r[e] = fmaf(beta, vval, acc_r[e] * alpha);
            }
        }
    }

    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    extern __shared__ float sm_acc[];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        int d = lane + e * 32;
        if (d < head_dim) {
            sm_acc[(size_t)warp_id * (size_t)head_dim + (size_t)d] = acc_r[e];
        }
    }
    __syncthreads();

    float* oh = out + q_head_off;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            m_all = fmaxf(m_all, sm_m[w]);
        }
        float l_all = 0.0f;
        float num = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm_m[w] != -INFINITY && sm_l[w] > 0.0f) {
                float ws = expf(sm_m[w] - m_all);
                l_all += sm_l[w] * ws;
                num = fmaf(sm_acc[(size_t)w * (size_t)head_dim + (size_t)d], ws, num);
            }
        }
        oh[d] = (l_all > 0.0f) ? (num / l_all) : 0.0f;
    }
}

template <int E>
__global__ void specache_attend_gathered_fp4_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k_fp4,
    const uint8_t* __restrict__ cache_k_scales,
    const uint8_t* __restrict__ cache_v_fp4,
    const uint8_t* __restrict__ cache_v_scales,
    const int* __restrict__ slot_table,
    const int* __restrict__ head_lens,
    float* __restrict__ out,
    int n_head,
    int kv_heads,
    int total_slots,
    int slot_stride,
    int attended_len,
    int n_rows,
    int slot_mode,
    float scale,
    float softcap) {
    constexpr int kWarps = 8;
    constexpr int D = 32 * E;
    constexpr int kPackedBytes = D / 2;
    constexpr int kScaleBytes = D / 16;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    if (h >= n_head || row >= n_rows) {
        return;
    }
    const int per_kv = n_head / kv_heads;
    const int kv_h = h / per_kv;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int len;
    const int* slots;
    if (slot_mode == 3) {
        len = attended_len;
        slots = nullptr;
    } else if (slot_mode == 2) {
        const int* row_hdr = slot_table + (size_t)row * (size_t)slot_stride;
        len = __ldg(row_hdr);
        slots = row_hdr + 1;
    } else if (slot_mode == 1) {
        len = (head_lens != nullptr) ? head_lens[row] : attended_len;
        slots = slot_table + (size_t)row * (size_t)slot_stride;
    } else {
        len = (head_lens != nullptr) ? head_lens[kv_h] : attended_len;
        slots = slot_table + (size_t)kv_h * (size_t)slot_stride;
    }
    const size_t q_head_off = ((size_t)row * (size_t)n_head + (size_t)h) * (size_t)D;
    const float* qh = q + q_head_off;
    const size_t head_slot_base = (size_t)kv_h * (size_t)total_slots;

    float q_r[E];
    float acc_r[E];
    const int base = lane * E;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        q_r[e] = qh[base + e];
        acc_r[e] = 0.0f;
    }
    fp4_rotate_head_warp<E, true>(q_r, lane);

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int i = warp_id; i < len; i += kWarps) {
        const int slot = (slots != nullptr) ? __ldg(slots + i) : i;
        if (slot < 0 || slot >= total_slots) {
            continue;
        }
        const size_t row_idx = head_slot_base + (size_t)slot;
        const size_t p_off = row_idx * (size_t)kPackedBytes;
        const size_t s_off = row_idx * (size_t)kScaleBytes;

        float kv[E];
        fp4_decode_lane<E>(cache_k_fp4 + p_off, cache_k_scales + s_off, lane, kv);
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            dot = fmaf(q_r[e], kv[e], dot);
        }
        dot = warp_reduce_sum(dot);
        float s = apply_softcap(dot * scale, softcap);
        float new_m = fmaxf(m_w, s);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
        float beta = expf(s - new_m);
        l_w = l_w * alpha + beta;
        m_w = new_m;

        float vv[E];
        fp4_decode_lane<E>(cache_v_fp4 + p_off, cache_v_scales + s_off, lane, vv);
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc_r[e] = fmaf(beta, vv[e], acc_r[e] * alpha);
        }
    }

    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    extern __shared__ float sm_acc[];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
#pragma unroll
    for (int e = 0; e < E; ++e) {
        sm_acc[(size_t)warp_id * (size_t)D + (size_t)(base + e)] = acc_r[e];
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            m_all = fmaxf(m_all, sm_m[w]);
        }
        float l_all = 0.0f;
        float o_r[E];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            o_r[e] = 0.0f;
        }
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm_m[w] != -INFINITY && sm_l[w] > 0.0f) {
                float ws = expf(sm_m[w] - m_all);
                l_all += sm_l[w] * ws;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    o_r[e] = fmaf(sm_acc[(size_t)w * (size_t)D + (size_t)(base + e)], ws, o_r[e]);
                }
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            o_r[e] *= inv_l;
        }
        fp4_rotate_head_warp<E, false>(o_r, lane);
        float* oh = out + q_head_off;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            oh[base + e] = o_r[e];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Chunked long-prefill FlashAttention online-softmax tile merge
// ---------------------------------------------------------------------------

template <int MAX_D, int BK, bool USE_Q8>
__global__ void specache_prefill_tile_merge_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ tile_k_f16,
    const uint16_t* __restrict__ tile_v_f16,
    const int8_t* __restrict__ tile_k_q8,
    const float* __restrict__ tile_k_scales,
    const int8_t* __restrict__ tile_v_q8,
    const float* __restrict__ tile_v_scales,
    float* __restrict__ acc_out,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    int n_rows,
    int q_start_pos,
    int tile_start,
    int tile_len,
    int n_head,
    int kv_heads,
    int head_dim,
    int head_blocks,
    bool is_first_tile,
    bool is_last_tile,
    float scale,
    float softcap) {
    constexpr int kWarps = 8;
    constexpr int kElems = MAX_D / 32;
    const int r_base = blockIdx.x * kWarps;
    const int h = blockIdx.y;
    if (h >= n_head) {
        return;
    }
    const int per_kv = n_head / kv_heads;
    const int kv_h = h / per_kv;
    const int kv_stride = kv_heads * head_dim;
    const int blocks_per_row = kv_heads * head_blocks;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = r_base + warp_id;
    const bool row_live = (r < n_rows);

    const int row_valid = row_live
        ? min(tile_len, max(0, q_start_pos + r - tile_start + 1))
        : 0;
    const int r_last = min(n_rows - 1, r_base + kWarps - 1);
    const int block_max_valid =
        min(tile_len, max(0, q_start_pos + r_last - tile_start + 1));

    const size_t q_off = ((size_t)r * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const size_t stat_off = (size_t)r * (size_t)n_head + (size_t)h;

    float q_r[kElems];
    float acc_r[kElems];
    float m = -INFINITY;
    float l = 0.0f;

    if (row_live) {
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            int d = lane + e * 32;
            q_r[e] = (d < head_dim) ? q[q_off + (size_t)d] : 0.0f;
            acc_r[e] = (!is_first_tile && d < head_dim) ? acc_out[q_off + (size_t)d] : 0.0f;
        }
        if (!is_first_tile) {
            m = row_max[stat_off];
            l = row_sum[stat_off];
        }
    } else {
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            q_r[e] = 0.0f;
            acc_r[e] = 0.0f;
        }
    }

    extern __shared__ float smem_kv[];
    float* sh_k = smem_kv;
    float* sh_v = smem_kv + (size_t)BK * (size_t)head_dim;

    for (int k0 = 0; k0 < block_max_valid; k0 += BK) {
        const int bk = min(BK, block_max_valid - k0);
        for (int j = warp_id; j < bk; j += kWarps) {
            const size_t kv_row_off =
                (size_t)(k0 + j) * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
            const size_t s_row_off =
                (size_t)(k0 + j) * (size_t)blocks_per_row + (size_t)kv_h * (size_t)head_blocks;
            float* dk = sh_k + (size_t)j * (size_t)head_dim;
            float* dv = sh_v + (size_t)j * (size_t)head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                if constexpr (USE_Q8) {
                    const size_t s_idx = s_row_off + (size_t)(d >> 5);
                    dk[d] = static_cast<float>(__ldg(tile_k_q8 + kv_row_off + d)) *
                            __ldg(tile_k_scales + s_idx);
                    dv[d] = static_cast<float>(__ldg(tile_v_q8 + kv_row_off + d)) *
                            __ldg(tile_v_scales + s_idx);
                } else {
                    dk[d] = __half2float(__ushort_as_half(__ldg(tile_k_f16 + kv_row_off + d)));
                    dv[d] = __half2float(__ushort_as_half(__ldg(tile_v_f16 + kv_row_off + d)));
                }
            }
        }
        __syncthreads();

        if (row_live) {
            const int j_end = min(bk, max(0, row_valid - k0));
            for (int j = 0; j < j_end; ++j) {
                const float* kj = sh_k + (size_t)j * (size_t)head_dim;
                const float* vj = sh_v + (size_t)j * (size_t)head_dim;
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    int d = lane + e * 32;
                    if (d < head_dim) {
                        dot = fmaf(q_r[e], kj[d], dot);
                    }
                }
                dot = warp_reduce_sum(dot);
                float s = apply_softcap(dot * scale, softcap);
                float new_m = fmaxf(m, s);
                float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
                float beta = expf(s - new_m);
                l = l * alpha + beta;
                m = new_m;
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    int d = lane + e * 32;
                    if (d < head_dim) {
                        acc_r[e] = fmaf(beta, vj[d], acc_r[e] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_live) {
        const float out_scale = is_last_tile ? ((l > 0.0f) ? (1.0f / l) : 0.0f) : 1.0f;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) {
                acc_out[q_off + (size_t)d] = acc_r[e] * out_scale;
            }
        }
        if (lane == 0) {
            row_max[stat_off] = m;
            row_sum[stat_off] = l;
        }
    }
}

template <int E, int BK>
__global__ void specache_prefill_tile_merge_fp4_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ tile_k_fp4,
    const uint8_t* __restrict__ tile_k_scales,
    const uint8_t* __restrict__ tile_v_fp4,
    const uint8_t* __restrict__ tile_v_scales,
    float* __restrict__ acc_out,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    int n_rows,
    int q_start_pos,
    int tile_start,
    int tile_len,
    int n_head,
    int kv_heads,
    bool is_first_tile,
    bool is_last_tile,
    float scale,
    float softcap) {
    constexpr int kWarps = 8;
    constexpr int D = 32 * E;
    constexpr int kPackedBytes = D / 2;
    constexpr int kScaleBytes = D / 16;
    const int r_base = blockIdx.x * kWarps;
    const int h = blockIdx.y;
    if (h >= n_head) {
        return;
    }
    const int per_kv = n_head / kv_heads;
    const int kv_h = h / per_kv;
    const int packed_stride = kv_heads * kPackedBytes;
    const int scale_stride = kv_heads * kScaleBytes;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base = lane * E;
    const int r = r_base + warp_id;
    const bool row_live = (r < n_rows);

    const int row_valid = row_live
        ? min(tile_len, max(0, q_start_pos + r - tile_start + 1))
        : 0;
    const int r_last = min(n_rows - 1, r_base + kWarps - 1);
    const int block_max_valid =
        min(tile_len, max(0, q_start_pos + r_last - tile_start + 1));

    const size_t q_off = ((size_t)r * (size_t)n_head + (size_t)h) * (size_t)D;
    const size_t stat_off = (size_t)r * (size_t)n_head + (size_t)h;

    float q_r[E];
    float acc_r[E];
    float m = -INFINITY;
    float l = 0.0f;

    if (row_live) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            q_r[e] = q[q_off + (size_t)(base + e)];
            acc_r[e] = !is_first_tile ? acc_out[q_off + (size_t)(base + e)] : 0.0f;
        }
        fp4_rotate_head_warp<E, true>(q_r, lane);
        if (!is_first_tile) {
            m = row_max[stat_off];
            l = row_sum[stat_off];
        }
    } else {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            q_r[e] = 0.0f;
            acc_r[e] = 0.0f;
        }
    }

    extern __shared__ float smem_kv[];
    float* sh_k = smem_kv;
    float* sh_v = smem_kv + (size_t)BK * (size_t)D;

    for (int k0 = 0; k0 < block_max_valid; k0 += BK) {
        const int bk = min(BK, block_max_valid - k0);
        for (int j = warp_id; j < bk; j += kWarps) {
            const size_t p_row_off =
                (size_t)(k0 + j) * (size_t)packed_stride + (size_t)kv_h * (size_t)kPackedBytes;
            const size_t s_row_off =
                (size_t)(k0 + j) * (size_t)scale_stride + (size_t)kv_h * (size_t)kScaleBytes;
            float kv[E];
            float vv[E];
            fp4_decode_lane<E>(tile_k_fp4 + p_row_off, tile_k_scales + s_row_off, lane, kv);
            fp4_decode_lane<E>(tile_v_fp4 + p_row_off, tile_v_scales + s_row_off, lane, vv);
            float* dk = sh_k + (size_t)j * (size_t)D + (size_t)base;
            float* dv = sh_v + (size_t)j * (size_t)D + (size_t)base;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                dk[e] = kv[e];
                dv[e] = vv[e];
            }
        }
        __syncthreads();

        if (row_live) {
            const int j_end = min(bk, max(0, row_valid - k0));
            for (int j = 0; j < j_end; ++j) {
                const float* kj = sh_k + (size_t)j * (size_t)D + (size_t)base;
                const float* vj = sh_v + (size_t)j * (size_t)D + (size_t)base;
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    dot = fmaf(q_r[e], kj[e], dot);
                }
                dot = warp_reduce_sum(dot);
                float s = apply_softcap(dot * scale, softcap);
                float new_m = fmaxf(m, s);
                float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
                float beta = expf(s - new_m);
                l = l * alpha + beta;
                m = new_m;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    acc_r[e] = fmaf(beta, vj[e], acc_r[e] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (row_live) {
        if (is_last_tile) {
            const float out_scale = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                acc_r[e] *= out_scale;
            }
            fp4_rotate_head_warp<E, false>(acc_r, lane);
        }
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc_out[q_off + (size_t)(base + e)] = acc_r[e];
        }
        if (lane == 0) {
            row_max[stat_off] = m;
            row_sum[stat_off] = l;
        }
    }
}

static inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static inline int next_pow2_min32(int v) {
    int p = 32;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

template <int BITS>
static int launch_score_proxy_topk(
    const float* q,
    const float* rms,
    const uint8_t* proxy,
    int* out_pos,
    uint8_t* scratch,
    size_t scratch_bytes,
    int middle_start,
    int middle_end,
    int top_k,
    int n_head,
    int kv_heads,
    int head_dim,
    float inv_sqrt_d,
    float softcap,
    cudaStream_t stream) {
    const int middle_len = middle_end - middle_start;
    const int per_kv = n_head / kv_heads;
    const int top_pow2 = next_pow2_min32(top_k);
    int n_chunks = 1;
    if (middle_len > 1024) {
        n_chunks = (middle_len + 511) / 512;
        if (n_chunks > kMaxScoreChunks) {
            n_chunks = kMaxScoreChunks;
        }
        if (n_chunks > middle_len) {
            n_chunks = middle_len;
        }
    }

    size_t off = 0;
    const size_t part_bytes = align256((size_t)n_chunks * (size_t)n_head * sizeof(float));
    const size_t head_bytes = align256((size_t)n_head * sizeof(float));
    const size_t chunk_topk_bytes = (n_chunks > 1)
        ? align256((size_t)kv_heads * (size_t)n_chunks * (size_t)top_k * sizeof(uint64_t))
        : 0u;

    size_t part_m_off = off;
    off += part_bytes;
    size_t part_l_off = off;
    off += part_bytes;
    size_t head_max_off = off;
    off += head_bytes;
    size_t head_inv_off = off;
    off += head_bytes;
    size_t chunk_topk_off = off;
    off += chunk_topk_bytes;

    if (off > scratch_bytes) {
        return cudaErrorInvalidValue;
    }

    float* part_m = reinterpret_cast<float*>(scratch + part_m_off);
    float* part_l = reinterpret_cast<float*>(scratch + part_l_off);
    float* head_max = reinterpret_cast<float*>(scratch + head_max_off);
    float* head_inv_sum = reinterpret_cast<float*>(scratch + head_inv_off);
    uint64_t* chunk_topk = (n_chunks > 1)
        ? reinterpret_cast<uint64_t*>(scratch + chunk_topk_off)
        : nullptr;

    const size_t q_smem_bytes = (size_t)per_kv * (size_t)head_dim * sizeof(float);
    const bool stats_q_cached = (q_smem_bytes <= 40u * 1024u);
    const size_t stats_smem = stats_q_cached ? q_smem_bytes : 0u;

    dim3 grid(n_chunks, kv_heads);
    specache_proxy_stats_kernel<BITS><<<grid, 256, stats_smem, stream>>>(
        q,
        rms,
        proxy,
        part_m,
        part_l,
        head_max,
        head_inv_sum,
        middle_start,
        middle_end,
        n_chunks,
        n_head,
        kv_heads,
        head_dim,
        inv_sqrt_d,
        softcap,
        stats_q_cached);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    if (n_chunks > 1) {
        specache_proxy_stats_reduce_kernel<<<n_head, 32, 0, stream>>>(
            part_m, part_l, head_max, head_inv_sum, n_chunks, n_head);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
    }

    const size_t topk_smem_base = 2u * (size_t)top_pow2 * sizeof(uint64_t);
    const bool score_q_cached = (topk_smem_base + q_smem_bytes <= 44u * 1024u);
    const size_t score_smem = topk_smem_base + (score_q_cached ? q_smem_bytes : 0u);
    specache_proxy_score_chunk_topk_kernel<BITS><<<grid, 256, score_smem, stream>>>(
        q,
        rms,
        proxy,
        head_max,
        head_inv_sum,
        chunk_topk,
        out_pos,
        middle_start,
        middle_end,
        n_chunks,
        top_k,
        top_pow2,
        n_head,
        kv_heads,
        head_dim,
        inv_sqrt_d,
        softcap,
        score_q_cached);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    if (n_chunks > 1) {
        specache_topk_merge_kernel<<<kv_heads, 256, topk_smem_base, stream>>>(
            chunk_topk, out_pos, n_chunks, top_k, top_pow2);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <bool USE_Q8>
static int dispatch_attend_gathered(
    const float* q,
    const uint16_t* cache_k_f16,
    const uint16_t* cache_v_f16,
    const int8_t* cache_k_q8,
    const float* cache_k_scales,
    const int8_t* cache_v_q8,
    const float* cache_v_scales,
    const int* slot_table,
    const int* head_lens,
    float* out,
    int n_head,
    int kv_heads,
    int head_dim,
    int head_blocks,
    int total_slots,
    int slot_stride,
    int attended_len,
    int n_rows,
    int slot_mode,
    float scale,
    float softcap,
    cudaStream_t stream) {
    const size_t smem = 8u * (size_t)head_dim * sizeof(float);
    dim3 grid(n_head, n_rows);
    if (head_dim <= 64) {
        specache_attend_gathered_kernel<64, USE_Q8><<<grid, 256, smem, stream>>>(
            q, cache_k_f16, cache_v_f16, cache_k_q8, cache_k_scales, cache_v_q8, cache_v_scales,
            slot_table, head_lens, out, n_head, kv_heads, head_dim, head_blocks, total_slots,
            slot_stride, attended_len, n_rows, slot_mode, scale, softcap);
    } else if (head_dim <= 128) {
        specache_attend_gathered_kernel<128, USE_Q8><<<grid, 256, smem, stream>>>(
            q, cache_k_f16, cache_v_f16, cache_k_q8, cache_k_scales, cache_v_q8, cache_v_scales,
            slot_table, head_lens, out, n_head, kv_heads, head_dim, head_blocks, total_slots,
            slot_stride, attended_len, n_rows, slot_mode, scale, softcap);
    } else if (head_dim <= 256) {
        specache_attend_gathered_kernel<256, USE_Q8><<<grid, 256, smem, stream>>>(
            q, cache_k_f16, cache_v_f16, cache_k_q8, cache_k_scales, cache_v_q8, cache_v_scales,
            slot_table, head_lens, out, n_head, kv_heads, head_dim, head_blocks, total_slots,
            slot_stride, attended_len, n_rows, slot_mode, scale, softcap);
    } else if (head_dim <= 512) {
        specache_attend_gathered_kernel<512, USE_Q8><<<grid, 256, smem, stream>>>(
            q, cache_k_f16, cache_v_f16, cache_k_q8, cache_k_scales, cache_v_q8, cache_v_scales,
            slot_table, head_lens, out, n_head, kv_heads, head_dim, head_blocks, total_slots,
            slot_stride, attended_len, n_rows, slot_mode, scale, softcap);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

template <bool USE_Q8>
static int dispatch_prefill_tile_merge(
    const float* q,
    const uint16_t* tile_k_f16,
    const uint16_t* tile_v_f16,
    const int8_t* tile_k_q8,
    const float* tile_k_scales,
    const int8_t* tile_v_q8,
    const float* tile_v_scales,
    float* acc_out,
    float* row_max,
    float* row_sum,
    int n_rows,
    int q_start_pos,
    int tile_start,
    int tile_len,
    int n_head,
    int kv_heads,
    int head_dim,
    int head_blocks,
    bool is_first_tile,
    bool is_last_tile,
    float scale,
    float softcap,
    cudaStream_t stream) {
    dim3 grid((n_rows + 7) / 8, n_head);
    if (head_dim <= 64) {
        const size_t smem = 2u * 32u * (size_t)head_dim * sizeof(float);
        specache_prefill_tile_merge_kernel<64, 32, USE_Q8><<<grid, 256, smem, stream>>>(
            q, tile_k_f16, tile_v_f16, tile_k_q8, tile_k_scales, tile_v_q8, tile_v_scales,
            acc_out, row_max, row_sum, n_rows, q_start_pos, tile_start, tile_len, n_head,
            kv_heads, head_dim, head_blocks, is_first_tile, is_last_tile, scale, softcap);
    } else if (head_dim <= 128) {
        const size_t smem = 2u * 16u * (size_t)head_dim * sizeof(float);
        specache_prefill_tile_merge_kernel<128, 16, USE_Q8><<<grid, 256, smem, stream>>>(
            q, tile_k_f16, tile_v_f16, tile_k_q8, tile_k_scales, tile_v_q8, tile_v_scales,
            acc_out, row_max, row_sum, n_rows, q_start_pos, tile_start, tile_len, n_head,
            kv_heads, head_dim, head_blocks, is_first_tile, is_last_tile, scale, softcap);
    } else if (head_dim <= 256) {
        const size_t smem = 2u * 8u * (size_t)head_dim * sizeof(float);
        specache_prefill_tile_merge_kernel<256, 8, USE_Q8><<<grid, 256, smem, stream>>>(
            q, tile_k_f16, tile_v_f16, tile_k_q8, tile_k_scales, tile_v_q8, tile_v_scales,
            acc_out, row_max, row_sum, n_rows, q_start_pos, tile_start, tile_len, n_head,
            kv_heads, head_dim, head_blocks, is_first_tile, is_last_tile, scale, softcap);
    } else if (head_dim <= 512) {
        const size_t smem = 2u * 4u * (size_t)head_dim * sizeof(float);
        specache_prefill_tile_merge_kernel<512, 4, USE_Q8><<<grid, 256, smem, stream>>>(
            q, tile_k_f16, tile_v_f16, tile_k_q8, tile_k_scales, tile_v_q8, tile_v_scales,
            acc_out, row_max, row_sum, n_rows, q_start_pos, tile_start, tile_len, n_head,
            kv_heads, head_dim, head_blocks, is_first_tile, is_last_tile, scale, softcap);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

static int dispatch_attend_gathered_fp4(
    const float* q,
    const uint8_t* cache_k_fp4,
    const uint8_t* cache_k_scales,
    const uint8_t* cache_v_fp4,
    const uint8_t* cache_v_scales,
    const int* slot_table,
    const int* head_lens,
    float* out,
    int n_head,
    int kv_heads,
    int head_dim,
    int total_slots,
    int slot_stride,
    int attended_len,
    int n_rows,
    int slot_mode,
    float scale,
    float softcap,
    cudaStream_t stream) {
    const size_t smem = 8u * (size_t)head_dim * sizeof(float);
    dim3 grid(n_head, n_rows);
    switch (head_dim) {
    case 32:
        specache_attend_gathered_fp4_kernel<1><<<grid, 256, smem, stream>>>(
            q, cache_k_fp4, cache_k_scales, cache_v_fp4, cache_v_scales, slot_table, head_lens,
            out, n_head, kv_heads, total_slots, slot_stride, attended_len, n_rows, slot_mode, scale,
            softcap);
        break;
    case 64:
        specache_attend_gathered_fp4_kernel<2><<<grid, 256, smem, stream>>>(
            q, cache_k_fp4, cache_k_scales, cache_v_fp4, cache_v_scales, slot_table, head_lens,
            out, n_head, kv_heads, total_slots, slot_stride, attended_len, n_rows, slot_mode, scale,
            softcap);
        break;
    case 128:
        specache_attend_gathered_fp4_kernel<4><<<grid, 256, smem, stream>>>(
            q, cache_k_fp4, cache_k_scales, cache_v_fp4, cache_v_scales, slot_table, head_lens,
            out, n_head, kv_heads, total_slots, slot_stride, attended_len, n_rows, slot_mode, scale,
            softcap);
        break;
    case 256:
        specache_attend_gathered_fp4_kernel<8><<<grid, 256, smem, stream>>>(
            q, cache_k_fp4, cache_k_scales, cache_v_fp4, cache_v_scales, slot_table, head_lens,
            out, n_head, kv_heads, total_slots, slot_stride, attended_len, n_rows, slot_mode, scale,
            softcap);
        break;
    case 512:
        specache_attend_gathered_fp4_kernel<16><<<grid, 256, smem, stream>>>(
            q, cache_k_fp4, cache_k_scales, cache_v_fp4, cache_v_scales, slot_table, head_lens,
            out, n_head, kv_heads, total_slots, slot_stride, attended_len, n_rows, slot_mode, scale,
            softcap);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

static int dispatch_prefill_tile_merge_fp4(
    const float* q,
    const uint8_t* tile_k_fp4,
    const uint8_t* tile_k_scales,
    const uint8_t* tile_v_fp4,
    const uint8_t* tile_v_scales,
    float* acc_out,
    float* row_max,
    float* row_sum,
    int n_rows,
    int q_start_pos,
    int tile_start,
    int tile_len,
    int n_head,
    int kv_heads,
    int head_dim,
    bool is_first_tile,
    bool is_last_tile,
    float scale,
    float softcap,
    cudaStream_t stream) {
    dim3 grid((n_rows + 7) / 8, n_head);
    switch (head_dim) {
    case 32: {
        const size_t smem = 2u * 32u * 32u * sizeof(float);
        specache_prefill_tile_merge_fp4_kernel<1, 32><<<grid, 256, smem, stream>>>(
            q, tile_k_fp4, tile_k_scales, tile_v_fp4, tile_v_scales, acc_out, row_max, row_sum,
            n_rows, q_start_pos, tile_start, tile_len, n_head, kv_heads, is_first_tile,
            is_last_tile, scale, softcap);
        break;
    }
    case 64: {
        const size_t smem = 2u * 32u * 64u * sizeof(float);
        specache_prefill_tile_merge_fp4_kernel<2, 32><<<grid, 256, smem, stream>>>(
            q, tile_k_fp4, tile_k_scales, tile_v_fp4, tile_v_scales, acc_out, row_max, row_sum,
            n_rows, q_start_pos, tile_start, tile_len, n_head, kv_heads, is_first_tile,
            is_last_tile, scale, softcap);
        break;
    }
    case 128: {
        const size_t smem = 2u * 16u * 128u * sizeof(float);
        specache_prefill_tile_merge_fp4_kernel<4, 16><<<grid, 256, smem, stream>>>(
            q, tile_k_fp4, tile_k_scales, tile_v_fp4, tile_v_scales, acc_out, row_max, row_sum,
            n_rows, q_start_pos, tile_start, tile_len, n_head, kv_heads, is_first_tile,
            is_last_tile, scale, softcap);
        break;
    }
    case 256: {
        const size_t smem = 2u * 8u * 256u * sizeof(float);
        specache_prefill_tile_merge_fp4_kernel<8, 8><<<grid, 256, smem, stream>>>(
            q, tile_k_fp4, tile_k_scales, tile_v_fp4, tile_v_scales, acc_out, row_max, row_sum,
            n_rows, q_start_pos, tile_start, tile_len, n_head, kv_heads, is_first_tile,
            is_last_tile, scale, softcap);
        break;
    }
    case 512: {
        const size_t smem = 2u * 4u * 512u * sizeof(float);
        specache_prefill_tile_merge_fp4_kernel<16, 4><<<grid, 256, smem, stream>>>(
            q, tile_k_fp4, tile_k_scales, tile_v_fp4, tile_v_scales, acc_out, row_max, row_sum,
            n_rows, q_start_pos, tile_start, tile_len, n_head, kv_heads, is_first_tile,
            is_last_tile, scale, softcap);
        break;
    }
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace

extern "C" {

int mantleCudaSpecacheCalibStatsF32(
    const float* keys,
    float* mean_out,
    float* rms_out,
    float* inv_rms_out,
    int n_rows,
    int kv_stride,
    cudaStream_t stream) {
    if (!keys || !mean_out || !rms_out || !inv_rms_out || n_rows <= 0 || kv_stride <= 0) {
        return cudaErrorInvalidValue;
    }
    const int grid = (kv_stride + 31) / 32;
    specache_calib_stats_kernel<<<grid, 256, 0, stream>>>(
        keys, mean_out, rms_out, inv_rms_out, n_rows, kv_stride);
    return cudaGetLastError();
}

int mantleCudaSpecacheQuantizeKeys(
    const float* keys,
    const float* mean,
    const float* inv_rms,
    uint8_t* proxy_out,
    int start_pos,
    int n_rows,
    int kv_stride,
    int bits,
    cudaStream_t stream) {
    if (!keys || !proxy_out || start_pos < 0 || n_rows <= 0 || kv_stride <= 0 ||
        (kv_stride % kProxyBlock) != 0 || (bits != 1 && bits != 2)) {
        return cudaErrorInvalidValue;
    }
    if ((mean == nullptr) != (inv_rms == nullptr)) {
        return cudaErrorInvalidValue;
    }
    const int blocks_per_row = kv_stride / kProxyBlock;
    const size_t total_blocks = (size_t)n_rows * (size_t)blocks_per_row;
    const size_t raw_grid = (total_blocks + 3u) / 4u;
    const int grid = static_cast<int>(raw_grid < 65535u ? raw_grid : 65535u);
    if (bits == 1) {
        specache_quantize_keys_kernel<1><<<grid, 128, 0, stream>>>(
            keys, mean, inv_rms, proxy_out, start_pos, n_rows, kv_stride, blocks_per_row);
    } else {
        specache_quantize_keys_kernel<2><<<grid, 128, 0, stream>>>(
            keys, mean, inv_rms, proxy_out, start_pos, n_rows, kv_stride, blocks_per_row);
    }
    return cudaGetLastError();
}

int mantleCudaSpecacheScoreProxyTopK(
    const float* q,
    const float* rms,
    const uint8_t* proxy,
    int* out_pos,
    uint8_t* scratch,
    size_t scratch_bytes,
    int middle_start,
    int middle_end,
    int top_k,
    int n_head,
    int kv_heads,
    int head_dim,
    int bits,
    float inv_sqrt_d,
    float softcap,
    cudaStream_t stream) {
    if (!q || !proxy || !out_pos || !scratch || middle_start < 0 || middle_end < middle_start ||
        top_k <= 0 || top_k > kMaxTopK || n_head <= 0 || kv_heads <= 0 ||
        (n_head % kv_heads) != 0 || head_dim <= 0 || (head_dim % kProxyBlock) != 0 ||
        (bits != 1 && bits != 2)) {
        return cudaErrorInvalidValue;
    }
    const int middle_len = middle_end - middle_start;
    if (middle_len <= top_k) {
        const int total = kv_heads * top_k;
        const int grid = (total + 255) / 256;
        specache_fill_trivial_middle_kernel<<<grid, 256, 0, stream>>>(
            out_pos, kv_heads, top_k, middle_start, middle_len);
        return cudaGetLastError();
    }
    if (bits == 1) {
        return launch_score_proxy_topk<1>(
            q, rms, proxy, out_pos, scratch, scratch_bytes, middle_start, middle_end, top_k,
            n_head, kv_heads, head_dim, inv_sqrt_d, softcap, stream);
    }
    return launch_score_proxy_topk<2>(
        q, rms, proxy, out_pos, scratch, scratch_bytes, middle_start, middle_end, top_k,
        n_head, kv_heads, head_dim, inv_sqrt_d, softcap, stream);
}

int mantleCudaSpecacheAppendKVRows(
    const float* k_f32,
    const float* v_f32,
    uint16_t* cache_k_f16,
    uint16_t* cache_v_f16,
    int8_t* cache_k_q8,
    float* cache_k_scales,
    int8_t* cache_v_q8,
    float* cache_v_scales,
    uint8_t* cache_k_fp4,
    uint8_t* cache_k_fp4_scales,
    uint8_t* cache_v_fp4,
    uint8_t* cache_v_fp4_scales,
    uint16_t* mirror_k_f16,
    uint16_t* mirror_v_f16,
    int8_t* mirror_k_q8,
    float* mirror_k_scales,
    int8_t* mirror_v_q8,
    float* mirror_v_scales,
    uint8_t* mirror_k_fp4,
    uint8_t* mirror_k_fp4_scales,
    uint8_t* mirror_v_fp4,
    uint8_t* mirror_v_fp4_scales,
    const int* head_slots,
    int uniform_slot,
    int n_rows,
    int kv_heads,
    int total_slots,
    int head_dim,
    int kv_mode,
    cudaStream_t stream) {
    if (!k_f32 || !v_f32 || n_rows <= 0 || n_rows > 65535 || kv_heads <= 0 || total_slots <= 0 ||
        head_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    if (head_slots && n_rows > 1) {
        return cudaErrorInvalidValue;
    }
    if (!head_slots && (uniform_slot < 0 || uniform_slot + n_rows > total_slots)) {
        return cudaErrorInvalidValue;
    }
    const int head_blocks = (head_dim + 31) / 32;
    dim3 grid(kv_heads, 2, n_rows);
    if (kv_mode == KV_MODE_FP4) {
        if (!cache_k_fp4 || !cache_k_fp4_scales || !cache_v_fp4 || !cache_v_fp4_scales) {
            return cudaErrorInvalidValue;
        }
        switch (head_dim) {
        case 32:
            specache_append_kv_fp4_kernel<1><<<grid, 32, 0, stream>>>(
                k_f32, v_f32, cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales,
                mirror_k_fp4, mirror_k_fp4_scales, mirror_v_fp4, mirror_v_fp4_scales, head_slots,
                uniform_slot, kv_heads, total_slots);
            break;
        case 64:
            specache_append_kv_fp4_kernel<2><<<grid, 32, 0, stream>>>(
                k_f32, v_f32, cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales,
                mirror_k_fp4, mirror_k_fp4_scales, mirror_v_fp4, mirror_v_fp4_scales, head_slots,
                uniform_slot, kv_heads, total_slots);
            break;
        case 128:
            specache_append_kv_fp4_kernel<4><<<grid, 32, 0, stream>>>(
                k_f32, v_f32, cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales,
                mirror_k_fp4, mirror_k_fp4_scales, mirror_v_fp4, mirror_v_fp4_scales, head_slots,
                uniform_slot, kv_heads, total_slots);
            break;
        case 256:
            specache_append_kv_fp4_kernel<8><<<grid, 32, 0, stream>>>(
                k_f32, v_f32, cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales,
                mirror_k_fp4, mirror_k_fp4_scales, mirror_v_fp4, mirror_v_fp4_scales, head_slots,
                uniform_slot, kv_heads, total_slots);
            break;
        case 512:
            specache_append_kv_fp4_kernel<16><<<grid, 32, 0, stream>>>(
                k_f32, v_f32, cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales,
                mirror_k_fp4, mirror_k_fp4_scales, mirror_v_fp4, mirror_v_fp4_scales, head_slots,
                uniform_slot, kv_heads, total_slots);
            break;
        default:
            return cudaErrorInvalidValue;
        }
    } else if (kv_mode == KV_MODE_Q8) {
        if (!cache_k_q8 || !cache_k_scales || !cache_v_q8 || !cache_v_scales) {
            return cudaErrorInvalidValue;
        }
        int block = min(256, max(32, head_blocks * 32));
        specache_append_kv_kernel<true><<<grid, block, 0, stream>>>(
            k_f32, v_f32, nullptr, nullptr, cache_k_q8, cache_k_scales, cache_v_q8,
            cache_v_scales, nullptr, nullptr, mirror_k_q8, mirror_k_scales, mirror_v_q8,
            mirror_v_scales, head_slots, uniform_slot, kv_heads, total_slots, head_dim,
            head_blocks);
    } else if (kv_mode == KV_MODE_F16) {
        if (!cache_k_f16 || !cache_v_f16) {
            return cudaErrorInvalidValue;
        }
        int block = min(256, max(32, ((head_dim + 31) / 32) * 32));
        specache_append_kv_kernel<false><<<grid, block, 0, stream>>>(
            k_f32, v_f32, cache_k_f16, cache_v_f16, nullptr, nullptr, nullptr, nullptr,
            mirror_k_f16, mirror_v_f16, nullptr, nullptr, nullptr, nullptr, head_slots,
            uniform_slot, kv_heads, total_slots, head_dim, head_blocks);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

int mantleCudaSpecacheAppendKV(
    const float* k_f32,
    const float* v_f32,
    uint16_t* cache_k_f16,
    uint16_t* cache_v_f16,
    int8_t* cache_k_q8,
    float* cache_k_scales,
    int8_t* cache_v_q8,
    float* cache_v_scales,
    uint8_t* cache_k_fp4,
    uint8_t* cache_k_fp4_scales,
    uint8_t* cache_v_fp4,
    uint8_t* cache_v_fp4_scales,
    uint16_t* mirror_k_f16,
    uint16_t* mirror_v_f16,
    int8_t* mirror_k_q8,
    float* mirror_k_scales,
    int8_t* mirror_v_q8,
    float* mirror_v_scales,
    uint8_t* mirror_k_fp4,
    uint8_t* mirror_k_fp4_scales,
    uint8_t* mirror_v_fp4,
    uint8_t* mirror_v_fp4_scales,
    const int* head_slots,
    int uniform_slot,
    int kv_heads,
    int total_slots,
    int head_dim,
    int kv_mode,
    cudaStream_t stream) {
    return mantleCudaSpecacheAppendKVRows(
        k_f32, v_f32, cache_k_f16, cache_v_f16, cache_k_q8, cache_k_scales, cache_v_q8,
        cache_v_scales, cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales,
        mirror_k_f16, mirror_v_f16, mirror_k_q8, mirror_k_scales, mirror_v_q8, mirror_v_scales,
        mirror_k_fp4, mirror_k_fp4_scales, mirror_v_fp4, mirror_v_fp4_scales, head_slots,
        uniform_slot, 1, kv_heads, total_slots, head_dim, kv_mode, stream);
}

int mantleCudaSpecacheScatterMisses(
    const uint16_t* src_k_f16,
    const uint16_t* src_v_f16,
    const int8_t* src_k_q8,
    const float* src_k_scales,
    const int8_t* src_v_q8,
    const float* src_v_scales,
    const uint8_t* src_k_fp4,
    const uint8_t* src_k_fp4_scales,
    const uint8_t* src_v_fp4,
    const uint8_t* src_v_fp4_scales,
    uint16_t* cache_k_f16,
    uint16_t* cache_v_f16,
    int8_t* cache_k_q8,
    float* cache_k_scales,
    int8_t* cache_v_q8,
    float* cache_v_scales,
    uint8_t* cache_k_fp4,
    uint8_t* cache_k_fp4_scales,
    uint8_t* cache_v_fp4,
    uint8_t* cache_v_fp4_scales,
    const int* miss_desc,
    int n_misses,
    int kv_heads,
    int total_slots,
    int head_dim,
    int kv_mode,
    cudaStream_t stream) {
    if (n_misses < 0 || kv_heads <= 0 || total_slots <= 0 || head_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_misses == 0) {
        return cudaSuccess;
    }
    if (!miss_desc) {
        return cudaErrorInvalidValue;
    }
    const int head_blocks = (head_dim + 31) / 32;
    const int block = min(256, max(32, ((head_dim + 31) / 32) * 32));
    if (kv_mode == KV_MODE_FP4) {
        if ((head_dim & 15) != 0 || !src_k_fp4 || !src_k_fp4_scales || !src_v_fp4 ||
            !src_v_fp4_scales || !cache_k_fp4 || !cache_k_fp4_scales || !cache_v_fp4 ||
            !cache_v_fp4_scales) {
            return cudaErrorInvalidValue;
        }
        specache_scatter_misses_kernel<KV_MODE_FP4><<<n_misses, block, 0, stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, src_k_fp4, src_k_fp4_scales,
            src_v_fp4, src_v_fp4_scales, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales, miss_desc, n_misses,
            kv_heads, total_slots, head_dim, head_blocks);
    } else if (kv_mode == KV_MODE_Q8) {
        if (!src_k_q8 || !src_k_scales || !src_v_q8 || !src_v_scales ||
            !cache_k_q8 || !cache_k_scales || !cache_v_q8 || !cache_v_scales) {
            return cudaErrorInvalidValue;
        }
        specache_scatter_misses_kernel<KV_MODE_Q8><<<n_misses, block, 0, stream>>>(
            nullptr, nullptr, src_k_q8, src_k_scales, src_v_q8, src_v_scales, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, cache_k_q8, cache_k_scales, cache_v_q8,
            cache_v_scales, nullptr, nullptr, nullptr, nullptr, miss_desc, n_misses, kv_heads,
            total_slots, head_dim, head_blocks);
    } else if (kv_mode == KV_MODE_F16) {
        if (!src_k_f16 || !src_v_f16 || !cache_k_f16 || !cache_v_f16) {
            return cudaErrorInvalidValue;
        }
        specache_scatter_misses_kernel<KV_MODE_F16><<<n_misses, block, 0, stream>>>(
            src_k_f16, src_v_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, cache_k_f16, cache_v_f16, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, miss_desc, n_misses, kv_heads, total_slots, head_dim,
            head_blocks);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

int mantleCudaSpecacheAttendGatheredBatchF32(
    const float* q,
    const uint16_t* cache_k_f16,
    const uint16_t* cache_v_f16,
    const int8_t* cache_k_q8,
    const float* cache_k_scales,
    const int8_t* cache_v_q8,
    const float* cache_v_scales,
    const uint8_t* cache_k_fp4,
    const uint8_t* cache_k_fp4_scales,
    const uint8_t* cache_v_fp4,
    const uint8_t* cache_v_fp4_scales,
    const int* slot_table,
    const int* head_lens,
    float* out,
    int n_head,
    int kv_heads,
    int head_dim,
    int total_slots,
    int slot_stride,
    int attended_len,
    int n_rows,
    int slot_mode,
    int kv_mode,
    float scale,
    float softcap,
    cudaStream_t stream) {
    if (!q || !out || n_head <= 0 || kv_heads <= 0 || (n_head % kv_heads) != 0 || head_dim <= 0 ||
        head_dim > 512 || total_slots <= 0 || slot_stride < 0 || attended_len < 0 || n_rows <= 0 ||
        n_rows > 65535 || slot_mode < 0 || slot_mode > 3) {
        return cudaErrorInvalidValue;
    }
    if (slot_mode != 3 && !slot_table) {
        return cudaErrorInvalidValue;
    }
    if ((slot_mode == 0 || slot_mode == 1) && !head_lens && attended_len > slot_stride) {
        return cudaErrorInvalidValue;
    }
    if (slot_mode == 3 && attended_len > total_slots) {
        return cudaErrorInvalidValue;
    }
    const int head_blocks = (head_dim + 31) / 32;
    if (kv_mode == KV_MODE_FP4) {
        if (!cache_k_fp4 || !cache_k_fp4_scales || !cache_v_fp4 || !cache_v_fp4_scales) {
            return cudaErrorInvalidValue;
        }
        return dispatch_attend_gathered_fp4(
            q, cache_k_fp4, cache_k_fp4_scales, cache_v_fp4, cache_v_fp4_scales, slot_table,
            head_lens, out, n_head, kv_heads, head_dim, total_slots, slot_stride, attended_len,
            n_rows, slot_mode, scale, softcap, stream);
    }
    if (kv_mode == KV_MODE_Q8) {
        if (!cache_k_q8 || !cache_k_scales || !cache_v_q8 || !cache_v_scales) {
            return cudaErrorInvalidValue;
        }
        return dispatch_attend_gathered<true>(
            q, nullptr, nullptr, cache_k_q8, cache_k_scales, cache_v_q8, cache_v_scales,
            slot_table, head_lens, out, n_head, kv_heads, head_dim, head_blocks, total_slots,
            slot_stride, attended_len, n_rows, slot_mode, scale, softcap, stream);
    }
    if (kv_mode == KV_MODE_F16) {
        if (!cache_k_f16 || !cache_v_f16) {
            return cudaErrorInvalidValue;
        }
        return dispatch_attend_gathered<false>(
            q, cache_k_f16, cache_v_f16, nullptr, nullptr, nullptr, nullptr,
            slot_table, head_lens, out, n_head, kv_heads, head_dim, head_blocks, total_slots,
            slot_stride, attended_len, n_rows, slot_mode, scale, softcap, stream);
    }
    return cudaErrorInvalidValue;
}

int mantleCudaSpecachePrefillTileMergeF32(
    const float* q,
    const uint16_t* tile_k_f16,
    const uint16_t* tile_v_f16,
    const int8_t* tile_k_q8,
    const float* tile_k_scales,
    const int8_t* tile_v_q8,
    const float* tile_v_scales,
    const uint8_t* tile_k_fp4,
    const uint8_t* tile_k_fp4_scales,
    const uint8_t* tile_v_fp4,
    const uint8_t* tile_v_fp4_scales,
    float* acc_out,
    float* row_max,
    float* row_sum,
    int n_rows,
    int q_start_pos,
    int tile_start,
    int tile_len,
    int n_head,
    int kv_heads,
    int head_dim,
    int kv_mode,
    int is_first_tile,
    int is_last_tile,
    float scale,
    float softcap,
    cudaStream_t stream) {
    if (!q || !acc_out || !row_max || !row_sum || n_rows <= 0 || q_start_pos < 0 ||
        tile_start < 0 || tile_len < 0 || n_head <= 0 || kv_heads <= 0 ||
        (n_head % kv_heads) != 0 || head_dim <= 0 || head_dim > 512) {
        return cudaErrorInvalidValue;
    }
    const int head_blocks = (head_dim + 31) / 32;
    if (kv_mode == KV_MODE_FP4) {
        if (tile_len > 0 &&
            (!tile_k_fp4 || !tile_k_fp4_scales || !tile_v_fp4 || !tile_v_fp4_scales)) {
            return cudaErrorInvalidValue;
        }
        return dispatch_prefill_tile_merge_fp4(
            q, tile_k_fp4, tile_k_fp4_scales, tile_v_fp4, tile_v_fp4_scales, acc_out, row_max,
            row_sum, n_rows, q_start_pos, tile_start, tile_len, n_head, kv_heads, head_dim,
            is_first_tile != 0, is_last_tile != 0, scale, softcap, stream);
    }
    if (kv_mode == KV_MODE_Q8) {
        if (tile_len > 0 && (!tile_k_q8 || !tile_k_scales || !tile_v_q8 || !tile_v_scales)) {
            return cudaErrorInvalidValue;
        }
        return dispatch_prefill_tile_merge<true>(
            q, nullptr, nullptr, tile_k_q8, tile_k_scales, tile_v_q8, tile_v_scales,
            acc_out, row_max, row_sum, n_rows, q_start_pos, tile_start, tile_len, n_head,
            kv_heads, head_dim, head_blocks, is_first_tile != 0, is_last_tile != 0, scale,
            softcap, stream);
    }
    if (kv_mode == KV_MODE_F16) {
        if (tile_len > 0 && (!tile_k_f16 || !tile_v_f16)) {
            return cudaErrorInvalidValue;
        }
        return dispatch_prefill_tile_merge<false>(
            q, tile_k_f16, tile_v_f16, nullptr, nullptr, nullptr, nullptr,
            acc_out, row_max, row_sum, n_rows, q_start_pos, tile_start, tile_len, n_head,
            kv_heads, head_dim, head_blocks, is_first_tile != 0, is_last_tile != 0, scale,
            softcap, stream);
    }
    return cudaErrorInvalidValue;
}

} // extern "C"
