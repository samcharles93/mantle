#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_topk.cuh>
#include <cuda/__execution/determinism.h>
#include <cuda/__execution/output_ordering.h>
#include <cuda/__execution/require.h>
#include <cuda/std/execution>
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
        float sum = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            sum += tail[(size_t)r * (size_t)head_dim + (size_t)d];
        }
        out[d] = sum / static_cast<float>(ratio);
    }
}

__global__ void qsa_score_blocks_u64_kernel(
    uint64_t* __restrict__ keys_out,
    const float* __restrict__ q,
    const float* __restrict__ blocks,
    int heads,
    int head_dim,
    int complete_blocks) {
    constexpr int kWarpsPerBlock = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int block_idx = blockIdx.x * kWarpsPerBlock + warp_id;
    if (block_idx >= complete_blocks) {
        return;
    }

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

__global__ void qsa_pack_scores_u64_kernel(
    uint64_t* __restrict__ keys_out,
    const float* __restrict__ scores,
    int complete_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < complete_blocks) {
        keys_out[b] = pack_score_key(scores[b], b);
    }
}

__global__ void qsa_unpack_blocks_kernel(
    int* __restrict__ kept_unsorted,
    const uint64_t* __restrict__ topk_keys,
    int keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < keep) {
        uint32_t inv_block = static_cast<uint32_t>(topk_keys[i] & 0xFFFFFFFFull);
        kept_unsorted[i] = static_cast<int>(0xFFFFFFFFu - inv_block);
    }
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
    if (idx < prefix_len) {
        int slot = idx / ratio;
        int rem = idx % ratio;
        selected_pos[idx] = kept_sorted[slot] * ratio + rem;
    } else {
        int tail_offset = idx - prefix_len;
        selected_pos[idx] = complete_blocks * ratio + tail_offset;
    }
}

__global__ void gather_kv_f16_kernel(
    uint16_t* __restrict__ dst_k,
    uint16_t* __restrict__ dst_v,
    const uint16_t* __restrict__ src_k,
    const uint16_t* __restrict__ src_v,
    const int* __restrict__ selected_pos,
    int kv_stride) {
    int row = blockIdx.x;
    int src_row = selected_pos[row];
    size_t dst_base = (size_t)row * (size_t)kv_stride;
    size_t src_base = (size_t)src_row * (size_t)kv_stride;
    for (int col = threadIdx.x; col < kv_stride; col += blockDim.x) {
        dst_k[dst_base + (size_t)col] = src_k[src_base + (size_t)col];
        dst_v[dst_base + (size_t)col] = src_v[src_base + (size_t)col];
    }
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
}

inline auto make_topk_env(cudaStream_t stream) {
    return cuda::std::execution::env{
        cuda::stream_ref{stream},
        cuda::execution::require(
            cuda::execution::determinism::not_guaranteed,
            cuda::execution::output_ordering::unsorted)};
}

} // namespace

extern "C" {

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
    qsa_average_tail_f32_kernel<<<grid, block, 0, stream>>>(out, tail, ratio, head_dim);
    return cudaGetLastError();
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
    qsa_score_blocks_u64_kernel<<<grid, threads, 0, stream>>>(
        keys_out, q, blocks, heads, head_dim, complete_blocks);
    return cudaGetLastError();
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
    qsa_pack_scores_u64_kernel<<<grid, block, 0, stream>>>(keys_out, scores, complete_blocks);
    return cudaGetLastError();
}

int mantleCudaQsaTopKTempBytes(
    int max_blocks,
    int keep,
    size_t* out_bytes) {
    if (!out_bytes || max_blocks <= 0 || keep <= 0 || max_blocks < keep) {
        return cudaErrorInvalidValue;
    }
    auto env = make_topk_env(nullptr);
    size_t max_bytes = 0;
    cudaError_t err = cub::DeviceTopK::MaxKeys(
        nullptr,
        max_bytes,
        static_cast<const uint64_t*>(nullptr),
        static_cast<uint64_t*>(nullptr),
        max_blocks,
        keep,
        env);
    if (err != cudaSuccess) {
        return err;
    }
    if (max_blocks > keep + 1) {
        size_t min_bytes = 0;
        err = cub::DeviceTopK::MaxKeys(
            nullptr,
            min_bytes,
            static_cast<const uint64_t*>(nullptr),
            static_cast<uint64_t*>(nullptr),
            keep + 1,
            keep,
            env);
        if (err != cudaSuccess) {
            return err;
        }
        if (min_bytes > max_bytes) {
            max_bytes = min_bytes;
        }
    }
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

    size_t topk_avail = temp_bytes;
    cudaError_t err = cub::DeviceTopK::MaxKeys(
        temp_storage,
        topk_avail,
        keys_in,
        topk_keys,
        complete_blocks,
        keep,
        make_topk_env(stream));
    if (err != cudaSuccess) {
        return err;
    }

    int block = 256;
    int unpack_grid = (keep + block - 1) / block;
    qsa_unpack_blocks_kernel<<<unpack_grid, block, 0, stream>>>(kept_unsorted, topk_keys, keep);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    size_t sort_avail = temp_bytes;
    err = cub::DeviceRadixSort::SortKeys(
        temp_storage,
        sort_avail,
        kept_unsorted,
        kept_sorted,
        keep,
        0,
        32,
        stream);
    if (err != cudaSuccess) {
        return err;
    }

    int total = keep * ratio + tail_len;
    int expand_grid = (total + block - 1) / block;
    qsa_expand_positions_kernel<<<expand_grid, block, 0, stream>>>(
        selected_pos, kept_sorted, keep, ratio, complete_blocks, tail_len);
    return cudaGetLastError();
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
    gather_kv_f16_kernel<<<selected_len, block, 0, stream>>>(
        dst_k, dst_v, src_k, src_v, selected_pos, kv_stride);
    return cudaGetLastError();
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
    gather_kv_q8_kernel<<<selected_len, block, 0, stream>>>(
        dst_k, dst_k_scales, dst_v, dst_v_scales,
        src_k, src_k_scales, src_v, src_v_scales,
        selected_pos, kv_stride, blocks_per_row);
    return cudaGetLastError();
}

} // extern "C"
