#include <climits>
#include <cuda_runtime.h>
#include "pdl.h"
#include "rope.h"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#if defined(__has_include) && __has_include(<cub/device/device_topk.cuh>)
#define MANTLE_HAS_CUB_TOPK 1
#include <cub/device/device_topk.cuh>
#include <cuda/__execution/determinism.h>
#include <cuda/__execution/output_ordering.h>
#include <cuda/__execution/require.h>
#include <cuda/std/execution>
#else
#define MANTLE_HAS_CUB_TOPK 0
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint64_t pack_score_key(float score, int block) {
    uint32_t bits = __float_as_uint(score);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    uint32_t ordered = bits ^ mask;
    // Invert the block index in the low 32 bits so TopK::MaxKeys breaks
    // exact-score ties in favour of the smaller block index.
    return (static_cast<uint64_t>(ordered) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(block));
}

__global__ void qsa_average_tail_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ tail,
    int ratio,
    int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < head_dim) {
        MANTLE_PDL_WAIT();
        float sum = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            sum += tail[(size_t)r * (size_t)head_dim + (size_t)d];
        }
        out[d] = sum / static_cast<float>(ratio);
        MANTLE_PDL_TRIGGER();
    }
}

__device__ __forceinline__ void qsa_score_block_warp(
    uint64_t* __restrict__ keys_out,
    const float* __restrict__ q,
    const float* __restrict__ blocks,
    int heads,
    int head_dim,
    int lane,
    int block_idx) {
    const float* key = blocks + (size_t)block_idx * (size_t)head_dim;
    float score = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float* qh = q + (size_t)h * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += qh[d] * key[d];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, offset);
        }
        if (lane == 0) {
            score += fmaxf(dot, 0.0f);
        }
    }
    if (lane == 0) {
        keys_out[block_idx] = pack_score_key(score / sqrtf(static_cast<float>(head_dim)), block_idx);
    }
}

__global__ void qsa_score_blocks_u64_kernel(
    uint64_t* __restrict__ keys_out,
    const float* __restrict__ q,
    const float* __restrict__ blocks,
    int heads,
    int head_dim,
    int complete_blocks,
    int start_pos,
    int ratio) {
    const int row = blockIdx.y;
    keys_out += (size_t)row * complete_blocks;
    q += (size_t)row * heads * head_dim;
    if (ratio) complete_blocks = (start_pos + row + 1) / ratio;
    constexpr int kWarpsPerBlock = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int block_idx = blockIdx.x * kWarpsPerBlock + warp_id;
    if (block_idx >= complete_blocks) {
        return;
    }
    MANTLE_PDL_WAIT();
    qsa_score_block_warp(keys_out, q, blocks, heads, head_dim, lane, block_idx);
    MANTLE_PDL_TRIGGER();
}

// Decode graph variant: one query row, `cap_blocks` worth of warps, and the
// valid count read from device memory so a captured launch sequence stays
// correct as the position advances. Blocks past the current prefix get the
// zero sentinel, which loses Top-K to every packed valid key.
__global__ void qsa_score_blocks_u64_dev_kernel(
    uint64_t* __restrict__ keys_out,
    const float* __restrict__ q,
    const float* __restrict__ blocks,
    int heads,
    int head_dim,
    int cap_blocks,
    int ratio,
    const int* __restrict__ pos_ptr) {
    constexpr int kWarpsPerBlock = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int block_idx = blockIdx.x * kWarpsPerBlock + warp_id;
    if (block_idx >= cap_blocks) {
        return;
    }
    MANTLE_PDL_WAIT();
    const int complete = (*pos_ptr + 1) / ratio;
    if (block_idx >= complete) {
        if (lane == 0) {
            keys_out[block_idx] = 0;
        }
        MANTLE_PDL_TRIGGER();
        return;
    }
    qsa_score_block_warp(keys_out, q, blocks, heads, head_dim, lane, block_idx);
    MANTLE_PDL_TRIGGER();
}

// Find the keep-th largest packed key, then compact in block order. The
// inverted block id makes the cutoff unique even when all scores tie.
__global__ void qsa_select_rows_kernel(
    const uint64_t* keys, int* selected, int pitch, int start_pos, int keep, int ratio) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ Scan::TempStorage temp;
    __shared__ int bins[256];
    __shared__ uint64_t cutoff;
    __shared__ int rank;
    const int tid = threadIdx.x;
    const int end = start_pos + blockIdx.x + 1;
    const int complete = end / ratio;
    keys += (size_t)blockIdx.x * pitch;
    selected += (size_t)blockIdx.x * (keep + 1) * ratio;
    MANTLE_PDL_WAIT();
    if (tid == 0) {
        cutoff = 0;
        rank = keep;
        selected[0] = keep * ratio + end % ratio;
    }
    uint64_t mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        const uint64_t prefix = cutoff;
        const int target = rank;
        for (int i = tid; i < complete; i += 256) {
            const uint64_t key = keys[i];
            if ((key & mask) == prefix)
                atomicAdd(&bins[255 - ((key >> shift) & 255)], 1);
        }
        __syncthreads();
        const int count = bins[tid];
        int before;
        Scan(temp).ExclusiveSum(count, before);
        if (before < target && target <= before + count) {
            cutoff = prefix | ((uint64_t)(255 - tid) << shift);
            rank = target - before;
        }
        mask |= uint64_t(255) << shift;
        __syncthreads();
    }
    int written = 0;
    for (int base = 0; base < complete; base += 256) {
        const int i = base + tid;
        const int take = i < complete && keys[i] >= cutoff;
        int offset, total;
        Scan(temp).ExclusiveSum(take, offset, total);
        if (take) {
            for (int j = 0; j < ratio; ++j)
                selected[1 + (written + offset) * ratio + j] = i * ratio + j;
        }
        written += total;
        __syncthreads();
    }
    for (int j = tid; j < end % ratio; j += 256)
        selected[1 + keep * ratio + j] = complete * ratio + j;
    MANTLE_PDL_TRIGGER();
}

__global__ void qsa_pack_scores_u64_kernel(
    uint64_t* __restrict__ keys_out,
    const float* __restrict__ scores,
    int complete_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < complete_blocks) {
        MANTLE_PDL_WAIT();
        keys_out[b] = pack_score_key(scores[b], b);
        MANTLE_PDL_TRIGGER();
    }
}

__global__ void qsa_unpack_blocks_kernel(
    int* __restrict__ kept_unsorted,
    const uint64_t* __restrict__ topk_keys,
    int keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < keep) {
        MANTLE_PDL_WAIT();
        uint32_t inv_block = static_cast<uint32_t>(topk_keys[i] & 0xFFFFFFFFull);
        kept_unsorted[i] = static_cast<int>(0xFFFFFFFFu - inv_block);
        MANTLE_PDL_TRIGGER();
    }
}

// Single-CTA fused unpack + block radix sort + position expand for keep <= 1024
// (replaces unpack + multi-pass DeviceRadixSort + expand with 1 kernel launch).
template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void qsa_unpack_sort_expand_kernel(
    const uint64_t* __restrict__ topk_keys,
    int* __restrict__ kept_sorted,
    int* __restrict__ selected_pos,
    int keep,
    int ratio,
    int complete_blocks,
    int tail_len,
    const int* __restrict__ pos_ptr) {
    using BlockSort = cub::BlockRadixSort<int, BLOCK_THREADS, ITEMS_PER_THREAD>;
    __shared__ typename BlockSort::TempStorage sort_temp;
    __shared__ int s_sorted[BLOCK_THREADS * ITEMS_PER_THREAD];

    const int tid = threadIdx.x;
    MANTLE_PDL_WAIT();
    int items[ITEMS_PER_THREAD];
#pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
        const int idx = tid * ITEMS_PER_THREAD + k;
        if (idx < keep) {
            const uint32_t inv_block = static_cast<uint32_t>(topk_keys[idx] & 0xFFFFFFFFull);
            items[k] = static_cast<int>(0xFFFFFFFFu - inv_block);
        } else {
            items[k] = INT_MAX;
        }
    }
    BlockSort(sort_temp).Sort(items);
#pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
        const int idx = tid * ITEMS_PER_THREAD + k;
        if (idx < keep) {
            s_sorted[idx] = items[k];
            if (kept_sorted) {
                kept_sorted[idx] = items[k];
            }
        }
    }
    __syncthreads();

    if (pos_ptr) {
        const int pos = *pos_ptr;
        complete_blocks = (pos + 1) / ratio;
        tail_len = pos + 1 - complete_blocks * ratio;
    }
    const int prefix_len = keep * ratio;
    const int total = prefix_len + tail_len;
    for (int idx = tid; idx < total; idx += BLOCK_THREADS) {
        if (idx < prefix_len) {
            const int slot = idx / ratio;
            const int rem = idx % ratio;
            selected_pos[idx] = s_sorted[slot] * ratio + rem;
        } else {
            selected_pos[idx] = complete_blocks * ratio + (idx - prefix_len);
        }
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void qsa_expand_positions_kernel(
    int* __restrict__ selected_pos,
    const int* __restrict__ kept_sorted,
    int keep,
    int ratio,
    int complete_blocks,
    int tail_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int prefix_len = keep * ratio;
    int total = prefix_len + tail_len;
    if (idx >= total) {
        return;
    }
    MANTLE_PDL_WAIT();
    if (idx < prefix_len) {
        int slot = idx / ratio;
        int rem = idx % ratio;
        selected_pos[idx] = kept_sorted[slot] * ratio + rem;
    } else {
        int tail_offset = idx - prefix_len;
        selected_pos[idx] = complete_blocks * ratio + tail_offset;
    }
    MANTLE_PDL_TRIGGER();
}

// Decode graph variant: the prefix count and causal tail length come from
// device memory so one captured launch covers every position. The grid is
// frozen at the capacity bound `(keep + 1) * ratio`, which the selection
// scratch is sized for; threads past the live length idle.
__global__ void qsa_expand_positions_dev_kernel(
    int* __restrict__ selected_pos,
    const int* __restrict__ kept_sorted,
    int keep,
    int ratio,
    const int* __restrict__ pos_ptr) {
    MANTLE_PDL_WAIT();
    const int pos = *pos_ptr;
    const int complete_blocks = (pos + 1) / ratio;
    const int tail_len = pos + 1 - complete_blocks * ratio;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int prefix_len = keep * ratio;
    int total = prefix_len + tail_len;
    if (idx >= total) {
        return;
    }
    if (idx < prefix_len) {
        int slot = idx / ratio;
        int rem = idx % ratio;
        selected_pos[idx] = kept_sorted[slot] * ratio + rem;
    } else {
        int tail_offset = idx - prefix_len;
        selected_pos[idx] = complete_blocks * ratio + tail_offset;
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void gather_kv_f16_kernel(
    uint16_t* __restrict__ dst_k,
    uint16_t* __restrict__ dst_v,
    const uint16_t* __restrict__ src_k,
    const uint16_t* __restrict__ src_v,
    const int* __restrict__ selected_pos,
    int kv_stride) {
    int row = blockIdx.x;
    MANTLE_PDL_WAIT();
    int src_row = selected_pos[row];
    size_t dst_base = (size_t)row * (size_t)kv_stride;
    size_t src_base = (size_t)src_row * (size_t)kv_stride;
    for (int col = threadIdx.x; col < kv_stride; col += blockDim.x) {
        dst_k[dst_base + (size_t)col] = src_k[src_base + (size_t)col];
        dst_v[dst_base + (size_t)col] = src_v[src_base + (size_t)col];
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void gather_kv_q8_kernel(
    int8_t* __restrict__ dst_k,
    float* __restrict__ dst_k_scales,
    int8_t* __restrict__ dst_v,
    float* __restrict__ dst_v_scales,
    const int8_t* __restrict__ src_k,
    const float* __restrict__ src_k_scales,
    const int8_t* __restrict__ src_v,
    const float* __restrict__ src_v_scales,
    const int* __restrict__ selected_pos,
    int kv_stride,
    int blocks_per_row) {
    int row = blockIdx.x;
    MANTLE_PDL_WAIT();
    int src_row = selected_pos[row];
    size_t dst_base = (size_t)row * (size_t)kv_stride;
    size_t src_base = (size_t)src_row * (size_t)kv_stride;
    for (int col = threadIdx.x; col < kv_stride; col += blockDim.x) {
        dst_k[dst_base + (size_t)col] = src_k[src_base + (size_t)col];
        dst_v[dst_base + (size_t)col] = src_v[src_base + (size_t)col];
    }
    size_t dst_sbase = (size_t)row * (size_t)blocks_per_row;
    size_t src_sbase = (size_t)src_row * (size_t)blocks_per_row;
    for (int blk = threadIdx.x; blk < blocks_per_row; blk += blockDim.x) {
        dst_k_scales[dst_sbase + (size_t)blk] = src_k_scales[src_sbase + (size_t)blk];
        dst_v_scales[dst_sbase + (size_t)blk] = src_v_scales[src_sbase + (size_t)blk];
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void qsa_compress_blocks_batch_f32_kernel(
    float* __restrict__ blocks_out,
    const float* __restrict__ qk_batch,
    const float* __restrict__ tail,
    const float* __restrict__ k_norm,
    const double* __restrict__ inv_freq,
    int start_pos,
    int first_block,
    int heads,
    int head_dim,
    int ratio,
    int rope_half,
    float rope_scale,
    float eps,
    int max_blocks) {
    const int block_idx = first_block + blockIdx.x;
    if (block_idx >= max_blocks) {
        return;
    }
    const size_t qk_stride = (size_t)(heads + 1) * (size_t)head_dim;
    const size_t key_off = (size_t)heads * (size_t)head_dim;
    float* dst = blocks_out + (size_t)block_idx * (size_t)head_dim;

    __shared__ float shmem[256];
    __shared__ float scale;
    const int tid = threadIdx.x;

    float sum_sq = 0.0f;
    const int base_pos = block_idx * ratio;
    const float inv_ratio = 1.0f / static_cast<float>(ratio);
    MANTLE_PDL_WAIT();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            int p = base_pos + r;
            float val = (p < start_pos)
                ? tail[(size_t)(p % ratio) * (size_t)head_dim + (size_t)d]
                : qk_batch[(size_t)(p - start_pos) * qk_stride + key_off + (size_t)d];
            sum += val;
        }
        float avg = sum * inv_ratio;
        dst[d] = avg;
        sum_sq += avg * avg;
    }
    shmem[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        scale = rsqrtf(shmem[0] / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        dst[d] *= scale * k_norm[d];
    }
    if (rope_half > 0) {
        __syncthreads();
        for (int i = tid; i < rope_half; i += blockDim.x) {
            float c, s;
            rope_sincosf(static_cast<double>(base_pos), inv_freq[i], &s, &c);
            c *= rope_scale;
            s *= rope_scale;
            float x0 = dst[i];
            float x1 = dst[i + rope_half];
            dst[i] = x0 * c - x1 * s;
            dst[i + rope_half] = x0 * s + x1 * c;
        }
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void qsa_snapshot_tail_batch_f32_kernel(
    float* __restrict__ tail_snaps,
    const float* __restrict__ tail,
    const float* __restrict__ qk_batch,
    int start_pos,
    int n_rows,
    int heads,
    int head_dim,
    int ratio) {
    const int t = blockIdx.x;
    if (t >= n_rows) {
        return;
    }
    const int last = start_pos + t;
    const size_t qk_stride = (size_t)(heads + 1) * (size_t)head_dim;
    const size_t key_off = (size_t)heads * (size_t)head_dim;
    float* snap_t = tail_snaps + (size_t)t * (size_t)ratio * (size_t)head_dim;
    MANTLE_PDL_WAIT();
    for (int r = 0; r < ratio; ++r) {
        const int delta = (last % ratio + ratio - r) % ratio;
        const int p = last - delta;
        float* dst = snap_t + (size_t)r * (size_t)head_dim;
        if (p >= start_pos) {
            const float* src = qk_batch + (size_t)(p - start_pos) * qk_stride + key_off;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dst[d] = src[d];
            }
        } else if (p >= 0) {
            const float* src = tail + (size_t)r * (size_t)head_dim;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dst[d] = src[d];
            }
        } else {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dst[d] = 0.0f;
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void qsa_update_tail_batch_f32_kernel(
    float* __restrict__ tail,
    const float* __restrict__ qk_batch,
    int start_pos,
    int first_tail_pos,
    int tail_rows,
    int heads,
    int head_dim,
    int ratio) {
    const int t = blockIdx.x;
    if (t >= tail_rows) {
        return;
    }
    const int p = first_tail_pos + t;
    const size_t qk_stride = (size_t)(heads + 1) * (size_t)head_dim;
    const float* src = qk_batch
        + (size_t)(p - start_pos) * qk_stride
        + (size_t)heads * (size_t)head_dim;
    float* dst = tail + (size_t)(p % ratio) * (size_t)head_dim;
    MANTLE_PDL_WAIT();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void qsa_prep_queries_batch_f32_kernel(
    float* __restrict__ q_out,
    const float* __restrict__ qk_batch,
    const float* __restrict__ q_norm,
    const double* __restrict__ inv_freq,
    int start_pos,
    int row_offset,
    int heads,
    int head_dim,
    int rope_half,
    float rope_scale,
    float eps) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const size_t qk_stride = (size_t)(heads + 1) * (size_t)head_dim;
    const float* src = qk_batch
        + (size_t)(row_offset + r) * qk_stride
        + (size_t)h * (size_t)head_dim;
    float* dst = q_out + ((size_t)r * (size_t)heads + (size_t)h) * (size_t)head_dim;

    __shared__ float shmem[256];
    __shared__ float scale;
    const int tid = threadIdx.x;

    float sum_sq = 0.0f;
    MANTLE_PDL_WAIT();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = src[d];
        sum_sq += v * v;
    }
    shmem[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        scale = rsqrtf(shmem[0] / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        dst[d] = src[d] * scale * q_norm[d];
    }
    if (rope_half > 0) {
        __syncthreads();
        const double pos = static_cast<double>(start_pos + row_offset + r);
        for (int i = tid; i < rope_half; i += blockDim.x) {
            float c, s;
            rope_sincosf(pos, inv_freq[i], &s, &c);
            c *= rope_scale;
            s *= rope_scale;
            float x0 = dst[i];
            float x1 = dst[i + rope_half];
            dst[i] = x0 * c - x1 * s;
            dst[i + rope_half] = x0 * s + x1 * c;
        }
    }
    MANTLE_PDL_TRIGGER();
}

__global__ void qsa_step_tail_compress_f32_kernel(
    float* __restrict__ tail,
    float* __restrict__ blocks_out,
    const float* __restrict__ qk,
    const float* __restrict__ k_norm,
    const double* __restrict__ inv_freq,
    const int* pos_ptr,
    int pos_val,
    int heads,
    int head_dim,
    int ratio,
    int rope_half,
    float rope_scale,
    float eps,
    int max_blocks) {
    MANTLE_PDL_WAIT();
    const int pos = pos_ptr ? *pos_ptr : pos_val;
    const int slot = pos % ratio;
    const int tid = threadIdx.x;
    const float* src_key = qk + (size_t)heads * (size_t)head_dim;
    float* tail_slot = tail + (size_t)slot * (size_t)head_dim;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        tail_slot[d] = src_key[d];
    }
    __syncthreads();

    if (slot + 1 != ratio) {
        MANTLE_PDL_TRIGGER();
        return;
    }
    const int block_idx = pos / ratio;
    if (block_idx >= max_blocks) {
        MANTLE_PDL_TRIGGER();
        return;
    }

    float* dst = blocks_out + (size_t)block_idx * (size_t)head_dim;
    __shared__ float shmem[256];
    __shared__ float scale;
    const float inv_ratio = 1.0f / static_cast<float>(ratio);
    float sum_sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            sum += tail[(size_t)r * (size_t)head_dim + (size_t)d];
        }
        float avg = sum * inv_ratio;
        dst[d] = avg;
        sum_sq += avg * avg;
    }
    shmem[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        scale = rsqrtf(shmem[0] / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        dst[d] *= scale * k_norm[d];
    }
    if (rope_half > 0) {
        __syncthreads();
        const double rope_pos = static_cast<double>(pos + 1 - ratio);
        for (int i = tid; i < rope_half; i += blockDim.x) {
            float c, s;
            rope_sincosf(rope_pos, inv_freq[i], &s, &c);
            c *= rope_scale;
            s *= rope_scale;
            float x0 = dst[i];
            float x1 = dst[i + rope_half];
            dst[i] = x0 * c - x1 * s;
            dst[i + rope_half] = x0 * s + x1 * c;
        }
    }
    MANTLE_PDL_TRIGGER();
}

#if MANTLE_HAS_CUB_TOPK
inline auto make_topk_env(cudaStream_t stream) {
    return cuda::std::execution::env{
        cuda::stream_ref{stream},
        cuda::execution::require(
            cuda::execution::determinism::not_guaranteed,
            cuda::execution::output_ordering::unsorted)};
}
#else
static inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}
#endif

} // namespace

extern "C" {

int mantleCudaQsaStepTailCompressF32(
    float* tail,
    float* blocks_out,
    const float* qk,
    const float* k_norm,
    const double* inv_freq,
    const int* pos_ptr,
    int pos_val,
    int heads,
    int head_dim,
    int ratio,
    int rope_half,
    float rope_scale,
    float eps,
    int max_blocks,
    cudaStream_t stream) {
    if (!tail || !blocks_out || !qk || !k_norm || (!pos_ptr && pos_val < 0) ||
        heads < 0 || head_dim <= 0 || ratio <= 0 || rope_half < 0 ||
        rope_half * 2 > head_dim || max_blocks < 0) {
        return cudaErrorInvalidValue;
    }
    if (rope_half > 0 && !inv_freq) {
        return cudaErrorInvalidValue;
    }
    if (rope_scale == 0.0f) {
        rope_scale = 1.0f;
    }
    int block = 256;
    if (head_dim < 256) block = 128;
    if (head_dim < 128) block = 64;
    return static_cast<int>(mantle_launch_pdl(
        stream, 1, block, 0, qsa_step_tail_compress_f32_kernel,
        tail, blocks_out, qk, k_norm, inv_freq, pos_ptr, pos_val,
        heads, head_dim, ratio, rope_half, rope_scale, eps, max_blocks));
}

int mantleCudaQsaAverageTailF32(
    float* out,
    const float* tail,
    int ratio,
    int head_dim,
    cudaStream_t stream) {
    if (!out || !tail || ratio <= 0 || head_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (head_dim + block - 1) / block;
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, block, 0, qsa_average_tail_f32_kernel, out, tail, ratio, head_dim));
}

int mantleCudaQsaScoreBlocksU64(
    uint64_t* keys_out,
    const float* q,
    const float* blocks,
    int heads,
    int head_dim,
    int complete_blocks,
    cudaStream_t stream) {
    if (!keys_out || !q || !blocks || heads <= 0 || head_dim <= 0 || complete_blocks <= 0) {
        return cudaErrorInvalidValue;
    }
    constexpr int kWarpsPerBlock = 8;
    int threads = kWarpsPerBlock * 32;
    int grid = (complete_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, qsa_score_blocks_u64_kernel,
        keys_out, q, blocks, heads, head_dim, complete_blocks, 0, 0));
}

int mantleCudaQsaSelectRows(
    uint64_t* keys, int* selected, const float* q, const float* blocks,
    int rows, int start_pos, int heads, int head_dim, int keep, int ratio,
    cudaStream_t stream) {
    if (!keys || !selected || !q || !blocks || rows <= 0 || rows > 65535 ||
        start_pos < 0 || start_pos > INT_MAX - rows || heads <= 0 || head_dim <= 0 ||
        keep <= 0 || ratio <= 0 || (start_pos + 1) / ratio <= keep)
        return cudaErrorInvalidValue;
    const int pitch = (start_pos + rows) / ratio;
    dim3 grid((pitch + 7u) / 8, rows);
    cudaError_t err = mantle_launch_pdl(
        stream, grid, 256, 0, qsa_score_blocks_u64_kernel,
        keys, q, blocks, heads, head_dim, pitch, start_pos, ratio);
    if (err != cudaSuccess) return err;
    return static_cast<int>(mantle_launch_pdl(
        stream, rows, 256, 0, qsa_select_rows_kernel,
        keys, selected, pitch, start_pos, keep, ratio));
}

int mantleCudaQsaPackScoresU64(
    uint64_t* keys_out,
    const float* scores,
    int complete_blocks,
    cudaStream_t stream) {
    if (!keys_out || !scores || complete_blocks <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (complete_blocks + block - 1) / block;
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, block, 0, qsa_pack_scores_u64_kernel, keys_out, scores, complete_blocks));
}

int mantleCudaQsaTopKTempBytes(
    int max_blocks,
    int keep,
    size_t* out_bytes) {
    if (!out_bytes || max_blocks <= 0 || keep <= 0 || max_blocks < keep) {
        return cudaErrorInvalidValue;
    }
#if MANTLE_HAS_CUB_TOPK
    auto env = make_topk_env(nullptr);
    size_t max_bytes = 0;
    auto query_topk = [&](int n) -> cudaError_t {
        size_t bytes = 0;
        cudaError_t qerr = cub::DeviceTopK::MaxKeys(
            nullptr,
            bytes,
            static_cast<const uint64_t*>(nullptr),
            static_cast<uint64_t*>(nullptr),
            n,
            keep,
            env);
        if (qerr == cudaSuccess && bytes > max_bytes) {
            max_bytes = bytes;
        }
        return qerr;
    };
    cudaError_t err = query_topk(max_blocks);
    if (err != cudaSuccess) {
        return err;
    }
    if (max_blocks > keep + 1) {
        err = query_topk(keep + 1);
        if (err != cudaSuccess) {
            return err;
        }
        // Also cover every power-of-two bucket used by graphed QSA selection.
        for (int bucket = 1; bucket < max_blocks; bucket <<= 1) {
            if (bucket > keep + 1) {
                err = query_topk(bucket);
                if (err != cudaSuccess) {
                    return err;
                }
            }
            if (bucket > max_blocks / 2) {
                break;
            }
        }
    }
#else
    size_t radix_bytes = 0;
    cudaError_t err = cub::DeviceRadixSort::SortKeysDescending(
        nullptr,
        radix_bytes,
        static_cast<const uint64_t*>(nullptr),
        static_cast<uint64_t*>(nullptr),
        max_blocks,
        0,
        64);
    if (err != cudaSuccess) {
        return err;
    }
    size_t max_bytes = align256(static_cast<size_t>(max_blocks) * sizeof(uint64_t)) + radix_bytes;
#endif
    size_t sort_bytes = 0;
    err = cub::DeviceRadixSort::SortKeys(
        nullptr,
        sort_bytes,
        static_cast<const int*>(nullptr),
        static_cast<int*>(nullptr),
        keep);
    if (err != cudaSuccess) {
        return err;
    }
    size_t needed = max_bytes > sort_bytes ? max_bytes : sort_bytes;
    *out_bytes = needed > 0 ? needed : 1;
    return cudaSuccess;
}

static cudaError_t qsa_topk_keys_only(
    void* temp_storage,
    size_t temp_bytes,
    const uint64_t* keys_in,
    uint64_t* topk_keys,
    int num_keys,
    int keep,
    cudaStream_t stream) {
#if MANTLE_HAS_CUB_TOPK
    size_t topk_avail = temp_bytes;
    return cub::DeviceTopK::MaxKeys(
        temp_storage,
        topk_avail,
        keys_in,
        topk_keys,
        num_keys,
        keep,
        make_topk_env(stream));
#else
    size_t sorted_bytes = align256(static_cast<size_t>(num_keys) * sizeof(uint64_t));
    if (temp_bytes <= sorted_bytes) {
        return cudaErrorInvalidValue;
    }
    uint64_t* sorted_keys = static_cast<uint64_t*>(temp_storage);
    void* radix_temp = static_cast<char*>(temp_storage) + sorted_bytes;
    size_t radix_avail = temp_bytes - sorted_bytes;
    cudaError_t err = cub::DeviceRadixSort::SortKeysDescending(
        radix_temp,
        radix_avail,
        keys_in,
        sorted_keys,
        num_keys,
        0,
        64,
        stream);
    if (err != cudaSuccess) {
        return err;
    }
    return cudaMemcpyAsync(
        topk_keys,
        sorted_keys,
        static_cast<size_t>(keep) * sizeof(uint64_t),
        cudaMemcpyDeviceToDevice,
        stream);
#endif
}

static cudaError_t qsa_topk_and_sort_blocks(
    void* temp_storage,
    size_t temp_bytes,
    const uint64_t* keys_in,
    uint64_t* topk_keys,
    int* kept_unsorted,
    int* kept_sorted,
    int num_keys,
    int keep,
    cudaStream_t stream) {
    cudaError_t err =
        qsa_topk_keys_only(temp_storage, temp_bytes, keys_in, topk_keys, num_keys, keep, stream);
    if (err != cudaSuccess) {
        return err;
    }

    int block = 256;
    int unpack_grid = (keep + block - 1) / block;
    err = mantle_launch_pdl(
        stream, unpack_grid, block, 0, qsa_unpack_blocks_kernel, kept_unsorted, topk_keys, keep);
    if (err != cudaSuccess) {
        return err;
    }

    size_t sort_avail = temp_bytes;
    return cub::DeviceRadixSort::SortKeys(
        temp_storage,
        sort_avail,
        kept_unsorted,
        kept_sorted,
        keep,
        0,
        32,
        stream);
}

static cudaError_t qsa_launch_fused_unpack_sort_expand(
    const uint64_t* topk_keys,
    int* kept_sorted,
    int* selected_pos,
    int keep,
    int ratio,
    int complete_blocks,
    int tail_len,
    const int* pos_ptr,
    cudaStream_t stream) {
    if (keep <= 512) {
        return mantle_launch_pdl(
            stream, 1, 256, 0, qsa_unpack_sort_expand_kernel<256, 2>,
            topk_keys, kept_sorted, selected_pos, keep, ratio, complete_blocks, tail_len, pos_ptr);
    } else {
        return mantle_launch_pdl(
            stream, 1, 256, 0, qsa_unpack_sort_expand_kernel<256, 4>,
            topk_keys, kept_sorted, selected_pos, keep, ratio, complete_blocks, tail_len, pos_ptr);
    }
}

int mantleCudaQsaSelectPositions(
    void* temp_storage,
    size_t temp_bytes,
    const uint64_t* keys_in,
    uint64_t* topk_keys,
    int* kept_unsorted,
    int* kept_sorted,
    int* selected_pos,
    int complete_blocks,
    int keep,
    int ratio,
    int pos,
    cudaStream_t stream) {
    if (!temp_storage || temp_bytes == 0 || !keys_in || !topk_keys || !kept_unsorted ||
        !kept_sorted || !selected_pos || keep <= 0 || ratio <= 0 || complete_blocks <= keep) {
        return cudaErrorInvalidValue;
    }
    int tail_len = pos + 1 - complete_blocks * ratio;
    if (tail_len < 0) {
        return cudaErrorInvalidValue;
    }

    if (keep <= 1024) {
        cudaError_t err = qsa_topk_keys_only(
            temp_storage, temp_bytes, keys_in, topk_keys, complete_blocks, keep, stream);
        if (err != cudaSuccess) {
            return err;
        }
        return qsa_launch_fused_unpack_sort_expand(
            topk_keys, kept_sorted, selected_pos, keep, ratio, complete_blocks, tail_len, nullptr,
            stream);
    }

    cudaError_t err = qsa_topk_and_sort_blocks(
        temp_storage,
        temp_bytes,
        keys_in,
        topk_keys,
        kept_unsorted,
        kept_sorted,
        complete_blocks,
        keep,
        stream);
    if (err != cudaSuccess) {
        return err;
    }

    int block = 256;
    int total = keep * ratio + tail_len;
    int expand_grid = (total + block - 1) / block;
    return static_cast<int>(mantle_launch_pdl(
        stream, expand_grid, block, 0, qsa_expand_positions_kernel,
        selected_pos, kept_sorted, keep, ratio, complete_blocks, tail_len));
}

int mantleCudaQsaScoreBlocksU64Dev(
    uint64_t* keys_out,
    const float* q,
    const float* blocks,
    int heads,
    int head_dim,
    int cap_blocks,
    int ratio,
    const int* pos_ptr,
    cudaStream_t stream) {
    if (!keys_out || !q || !blocks || !pos_ptr || heads <= 0 || head_dim <= 0 ||
        cap_blocks <= 0 || ratio <= 0) {
        return cudaErrorInvalidValue;
    }
    constexpr int kWarpsPerBlock = 8;
    int grid = (cap_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, kWarpsPerBlock * 32, 0, qsa_score_blocks_u64_dev_kernel,
        keys_out, q, blocks, heads, head_dim, cap_blocks, ratio, pos_ptr));
}

int mantleCudaQsaSelectPositionsDev(
    void* temp_storage,
    size_t temp_bytes,
    const uint64_t* keys_in,
    uint64_t* topk_keys,
    int* kept_unsorted,
    int* kept_sorted,
    int* selected_pos,
    int keep,
    int ratio,
    int cap_blocks,
    const int* pos_ptr,
    cudaStream_t stream) {
    if (!temp_storage || temp_bytes == 0 || !keys_in || !topk_keys || !kept_unsorted ||
        !kept_sorted || !selected_pos || !pos_ptr || keep <= 0 || ratio <= 0 ||
        cap_blocks <= keep) {
        return cudaErrorInvalidValue;
    }

    if (keep <= 1024) {
        cudaError_t err = qsa_topk_keys_only(
            temp_storage, temp_bytes, keys_in, topk_keys, cap_blocks, keep, stream);
        if (err != cudaSuccess) {
            return err;
        }
        return qsa_launch_fused_unpack_sort_expand(
            topk_keys, kept_sorted, selected_pos, keep, ratio, 0, 0, pos_ptr, stream);
    }

    cudaError_t err = qsa_topk_and_sort_blocks(
        temp_storage,
        temp_bytes,
        keys_in,
        topk_keys,
        kept_unsorted,
        kept_sorted,
        cap_blocks,
        keep,
        stream);
    if (err != cudaSuccess) {
        return err;
    }

    int block = 256;
    int capacity_total = (keep + 1) * ratio;
    int expand_grid = (capacity_total + block - 1) / block;
    return static_cast<int>(mantle_launch_pdl(
        stream, expand_grid, block, 0, qsa_expand_positions_dev_kernel,
        selected_pos, kept_sorted, keep, ratio, pos_ptr));
}

int mantleCudaGatherKvF16(
    uint16_t* dst_k,
    uint16_t* dst_v,
    const uint16_t* src_k,
    const uint16_t* src_v,
    const int* selected_pos,
    int selected_len,
    int kv_stride,
    cudaStream_t stream) {
    if (!dst_k || !dst_v || !src_k || !src_v || !selected_pos ||
        selected_len <= 0 || kv_stride <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    return static_cast<int>(mantle_launch_pdl(
        stream, selected_len, block, 0, gather_kv_f16_kernel,
        dst_k, dst_v, src_k, src_v, selected_pos, kv_stride));
}

int mantleCudaGatherKvQ8(
    int8_t* dst_k,
    float* dst_k_scales,
    int8_t* dst_v,
    float* dst_v_scales,
    const int8_t* src_k,
    const float* src_k_scales,
    const int8_t* src_v,
    const float* src_v_scales,
    const int* selected_pos,
    int selected_len,
    int kv_stride,
    int blocks_per_row,
    cudaStream_t stream) {
    if (!dst_k || !dst_k_scales || !dst_v || !dst_v_scales ||
        !src_k || !src_k_scales || !src_v || !src_v_scales ||
        !selected_pos || selected_len <= 0 || kv_stride <= 0 || blocks_per_row <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    return static_cast<int>(mantle_launch_pdl(
        stream, selected_len, block, 0, gather_kv_q8_kernel,
        dst_k, dst_k_scales, dst_v, dst_v_scales,
        src_k, src_k_scales, src_v, src_v_scales,
        selected_pos, kv_stride, blocks_per_row));
}

int mantleCudaQsaCompressBlocksBatchF32(
    float* blocks_out,
    const float* qk_batch,
    const float* tail,
    const float* k_norm,
    const double* inv_freq,
    int start_pos,
    int n_rows,
    int heads,
    int head_dim,
    int ratio,
    int rope_half,
    float rope_scale,
    float eps,
    int max_blocks,
    cudaStream_t stream) {
    if (!blocks_out || !qk_batch || !tail || !k_norm || start_pos < 0 || n_rows < 0 ||
        heads <= 0 || head_dim <= 0 || ratio <= 0 || rope_half < 0 || rope_half * 2 > head_dim ||
        max_blocks < 0) {
        return cudaErrorInvalidValue;
    }
    if (rope_half > 0 && !inv_freq) {
        return cudaErrorInvalidValue;
    }
    int first_block = start_pos / ratio;
    int end_block = (start_pos + n_rows) / ratio;
    int new_blocks = end_block - first_block;
    if (new_blocks <= 0) {
        return cudaSuccess;
    }
    if (rope_scale == 0.0f) {
        rope_scale = 1.0f;
    }
    int block = 256;
    if (head_dim < 256) block = 128;
    if (head_dim < 128) block = 64;
    return static_cast<int>(mantle_launch_pdl(
        stream, new_blocks, block, 0, qsa_compress_blocks_batch_f32_kernel,
        blocks_out, qk_batch, tail, k_norm, inv_freq, start_pos, first_block,
        heads, head_dim, ratio, rope_half, rope_scale, eps, max_blocks));
}

int mantleCudaQsaSnapshotTailBatchF32(
    float* tail_snaps,
    const float* tail,
    const float* qk_batch,
    int start_pos,
    int n_rows,
    int heads,
    int head_dim,
    int ratio,
    cudaStream_t stream) {
    if (!tail_snaps || !tail || !qk_batch || start_pos < 0 || n_rows < 0 ||
        heads <= 0 || head_dim <= 0 || ratio <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_rows == 0) {
        return cudaSuccess;
    }
    int block = 256;
    if (head_dim < 256) block = 128;
    if (head_dim < 128) block = 64;
    return static_cast<int>(mantle_launch_pdl(
        stream, n_rows, block, 0, qsa_snapshot_tail_batch_f32_kernel,
        tail_snaps, tail, qk_batch, start_pos, n_rows, heads, head_dim, ratio));
}

int mantleCudaQsaUpdateTailBatchF32(
    float* tail,
    const float* qk_batch,
    int start_pos,
    int n_rows,
    int heads,
    int head_dim,
    int ratio,
    cudaStream_t stream) {
    if (!tail || !qk_batch || start_pos < 0 || n_rows < 0 ||
        heads <= 0 || head_dim <= 0 || ratio <= 0) {
        return cudaErrorInvalidValue;
    }
    int end_pos = start_pos + n_rows;
    int end_block = end_pos / ratio;
    int first_tail_pos = (start_pos > end_block * ratio) ? start_pos : end_block * ratio;
    int tail_rows = end_pos - first_tail_pos;
    if (tail_rows <= 0) {
        return cudaSuccess;
    }
    int block = 256;
    if (head_dim < 256) block = 128;
    if (head_dim < 128) block = 64;
    return static_cast<int>(mantle_launch_pdl(
        stream, tail_rows, block, 0, qsa_update_tail_batch_f32_kernel,
        tail, qk_batch, start_pos, first_tail_pos, tail_rows, heads, head_dim, ratio));
}

int mantleCudaQsaPrepQueriesBatchF32(
    float* q_out,
    const float* qk_batch,
    const float* q_norm,
    const double* inv_freq,
    int start_pos,
    int row_offset,
    int out_rows,
    int heads,
    int head_dim,
    int rope_half,
    float rope_scale,
    float eps,
    cudaStream_t stream) {
    if (!q_out || !qk_batch || !q_norm || start_pos < 0 || row_offset < 0 || out_rows < 0 ||
        heads <= 0 || head_dim <= 0 || rope_half < 0 || rope_half * 2 > head_dim ||
        heads > 65535) {
        return cudaErrorInvalidValue;
    }
    if (rope_half > 0 && !inv_freq) {
        return cudaErrorInvalidValue;
    }
    if (out_rows == 0) {
        return cudaSuccess;
    }
    if (rope_scale == 0.0f) {
        rope_scale = 1.0f;
    }
    int block = 256;
    if (head_dim < 256) block = 128;
    if (head_dim < 128) block = 64;
    dim3 grid(out_rows, heads);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, block, 0, qsa_prep_queries_batch_f32_kernel,
        q_out, qk_batch, q_norm, inv_freq, start_pos, row_offset,
        heads, head_dim, rope_half, rope_scale, eps));
}

} // extern "C"
