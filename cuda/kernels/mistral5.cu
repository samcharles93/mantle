#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float m5_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint64_t m5_pack_score_key(float score, int pos) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    const uint32_t ordered = bits ^ mask;
    return (static_cast<uint64_t>(ordered) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(pos));
}

__global__ void wide_residual_read_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    int n_rows,
    int n_streams,
    int hidden
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)n_rows * (size_t)hidden;
    if (idx >= total) {
        return;
    }
    const int row = static_cast<int>(idx / (size_t)hidden);
    const int d = static_cast<int>(idx - (size_t)row * (size_t)hidden);
    const float* row_streams = streams + (size_t)row * (size_t)n_streams * (size_t)hidden;
    float acc = 0.0f;
    for (int s = 0; s < n_streams; ++s) {
        const float alpha = m5_sigmoid(read_logit[s]);
        acc += alpha * row_streams[(size_t)s * (size_t)hidden + (size_t)d];
    }
    out[idx] = acc;
}

__global__ void wide_residual_write_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int n_rows,
    int n_streams,
    int hidden
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)n_rows * (size_t)n_streams * (size_t)hidden;
    if (idx >= total) {
        return;
    }
    const int row_s = static_cast<int>(idx / (size_t)hidden);
    const int d = static_cast<int>(idx - (size_t)row_s * (size_t)hidden);
    const int row = row_s / n_streams;
    const int s = row_s - row * n_streams;
    const float w = 2.0f * m5_sigmoid(write_logit[s]);
    const float gamma = 1.0f - max_forget * m5_sigmoid(-retention_logit[s]);
    streams[idx] = gamma * streams[idx] + w * update[(size_t)row * (size_t)hidden + (size_t)d];
}

__global__ void clamped_relu2_f32_kernel(float* __restrict__ data, size_t n, float clamp_scale) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) {
        return;
    }
    const float x = data[idx];
    if (x <= 0.0f) {
        data[idx] = 0.0f;
        return;
    }
    const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x / clamp_scale)) : x;
    data[idx] = c * c;
}

__global__ void dsa_score_keys_u64_kernel(
    uint64_t* __restrict__ keys_out,
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ weights,
    int pitch,
    int start_pos,
    int heads,
    int head_dim
) {
    const int row = blockIdx.y;
    const int seq_len = start_pos + row + 1;
    constexpr int kWarpsPerBlock = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos_j = blockIdx.x * kWarpsPerBlock + warp_id;
    if (pos_j >= seq_len) {
        return;
    }
    const float* q_row = q + (size_t)row * (size_t)heads * (size_t)head_dim;
    const float* w_row = weights + (size_t)row * (size_t)heads;
    const float* key = k_cache + (size_t)pos_j * (size_t)head_dim;
    float score = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float* qh = q_row + (size_t)h * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += qh[d] * key[d];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) {
            score += w_row[h] * fmaxf(dot, 0.0f);
        }
    }
    if (lane == 0) {
        const float scale = rsqrtf(static_cast<float>(heads) * static_cast<float>(head_dim));
        keys_out[(size_t)row * (size_t)pitch + (size_t)pos_j] =
            m5_pack_score_key(score * scale, pos_j);
    }
}

__global__ void dsa_radix_select_kernel(
    const uint64_t* __restrict__ keys,
    int* __restrict__ out_indices,
    int pitch,
    int start_pos,
    int topk
) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ Scan::TempStorage temp;
    __shared__ int bins[256];
    __shared__ uint64_t cutoff;
    __shared__ int rank;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int seq_len = start_pos + row + 1;
    const uint64_t* row_keys = keys + (size_t)row * (size_t)pitch;
    int* row_out = out_indices + (size_t)row * (size_t)topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) {
            row_out[i] = i;
        }
        return;
    }

    if (tid == 0) {
        cutoff = 0;
        rank = topk;
    }
    __syncthreads();

    uint64_t mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        const uint64_t prefix = cutoff;
        const int target = rank;
        for (int i = tid; i < seq_len; i += 256) {
            const uint64_t key = row_keys[i];
            if ((key & mask) == prefix) {
                atomicAdd(&bins[255 - static_cast<int>((key >> shift) & 255ull)], 1);
            }
        }
        __syncthreads();
        const int count = bins[tid];
        int before = 0;
        Scan(temp).ExclusiveSum(count, before);
        if (before < target && target <= before + count) {
            cutoff = prefix | (static_cast<uint64_t>(255 - tid) << shift);
            rank = target - before;
        }
        mask |= 255ull << shift;
        __syncthreads();
    }

    const uint64_t final_cutoff = cutoff;
    int written = 0;
    for (int base = 0; base < seq_len; base += 256) {
        const int i = base + tid;
        const int take = (i < seq_len && row_keys[i] >= final_cutoff) ? 1 : 0;
        int offset = 0;
        int total = 0;
        Scan(temp).ExclusiveSum(take, offset, total);
        if (take && (written + offset) < topk) {
            row_out[written + offset] = i;
        }
        written += total;
        __syncthreads();
    }
}

__global__ void gather_kv_fp4_kernel(
    uint8_t* __restrict__ dst_k,
    uint8_t* __restrict__ dst_k_scales,
    uint8_t* __restrict__ dst_v,
    uint8_t* __restrict__ dst_v_scales,
    const uint8_t* __restrict__ src_k,
    const uint8_t* __restrict__ src_k_scales,
    const uint8_t* __restrict__ src_v,
    const uint8_t* __restrict__ src_v_scales,
    const int* __restrict__ indices,
    int count,
    int packed_cols,
    int scale_cols
) {
    const int r = blockIdx.y;
    if (r >= count) {
        return;
    }
    const int src_row = indices[r];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < packed_cols) {
        const size_t dst_off = (size_t)r * (size_t)packed_cols + (size_t)tid;
        const size_t src_off = (size_t)src_row * (size_t)packed_cols + (size_t)tid;
        dst_k[dst_off] = src_k[src_off];
        dst_v[dst_off] = src_v[src_off];
    }
    if (tid < scale_cols) {
        const size_t dst_off = (size_t)r * (size_t)scale_cols + (size_t)tid;
        const size_t src_off = (size_t)src_row * (size_t)scale_cols + (size_t)tid;
        dst_k_scales[dst_off] = src_k_scales[src_off];
        dst_v_scales[dst_off] = src_v_scales[src_off];
    }
}

__global__ void mistral5_route_topk_f32_kernel(
    int* __restrict__ out_indices,
    float* __restrict__ out_weights,
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int num_experts,
    int top_k,
    float routed_scale,
    int bias_in_logit_space
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_logits = logits + (size_t)row * (size_t)num_experts;
    int* row_idx = out_indices + (size_t)row * (size_t)top_k;
    float* row_w = out_weights + (size_t)row * (size_t)top_k;

    __shared__ float s_best_val[256];
    __shared__ int s_best_idx[256];
    __shared__ int s_picked[32];
    __shared__ float s_picked_score[32];

    for (int slot = 0; slot < top_k; ++slot) {
        float best_v = -INFINITY;
        int best_i = num_experts;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            bool already = false;
            for (int p = 0; p < slot; ++p) {
                if (s_picked[p] == e) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float logit = row_logits[e];
            const float bias = biases ? biases[e] : 0.0f;
            const float routing = bias_in_logit_space ? m5_sigmoid(logit + bias)
                                                      : (m5_sigmoid(logit) + bias);
            if (routing > best_v || (routing == best_v && e < best_i)) {
                best_v = routing;
                best_i = e;
            }
        }
        s_best_val[tid] = best_v;
        s_best_idx[tid] = best_i;
        __syncthreads();

        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = s_best_val[tid + stride];
                const int oi = s_best_idx[tid + stride];
                const float cv = s_best_val[tid];
                const int ci = s_best_idx[tid];
                if (ov > cv || (ov == cv && oi < ci)) {
                    s_best_val[tid] = ov;
                    s_best_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int chosen = s_best_idx[0];
            s_picked[slot] = chosen;
            s_picked_score[slot] = (chosen < num_experts) ? m5_sigmoid(row_logits[chosen]) : 0.0f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            denom += s_picked_score[slot];
        }
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            row_idx[slot] = s_picked[slot];
            row_w[slot] = s_picked_score[slot] * scale;
        }
    }
}

__global__ void weighted_accum_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float weight,
    size_t n
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < n) {
        dst[idx] += weight * src[idx];
    }
}

}  // namespace

extern "C" {

int mantleCudaWideResidualReadF32(
    float* out,
    const float* streams,
    const float* read_logit,
    int n_rows,
    int n_streams,
    int hidden,
    cudaStream_t stream
) {
    if (!out || !streams || !read_logit || n_rows <= 0 || n_streams <= 0 || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)n_rows * (size_t)hidden;
    const int block = 256;
    const size_t grid = (total + block - 1) / block;
    wide_residual_read_f32_kernel<<<grid, block, 0, stream>>>(
        out, streams, read_logit, n_rows, n_streams, hidden);
    return cudaGetLastError();
}

int mantleCudaWideResidualWriteF32(
    float* streams,
    const float* update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int n_rows,
    int n_streams,
    int hidden,
    cudaStream_t stream
) {
    if (!streams || !update || !write_logit || !retention_logit || n_rows <= 0 || n_streams <= 0
        || hidden <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)n_rows * (size_t)n_streams * (size_t)hidden;
    const int block = 256;
    const size_t grid = (total + block - 1) / block;
    wide_residual_write_f32_kernel<<<grid, block, 0, stream>>>(
        streams, update, write_logit, retention_logit, max_forget, n_rows, n_streams, hidden);
    return cudaGetLastError();
}

int mantleCudaClampedRelu2F32(float* data, int n, float clamp_scale, cudaStream_t stream) {
    if (!data || n <= 0) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const int grid = (n + block - 1) / block;
    clamped_relu2_f32_kernel<<<grid, block, 0, stream>>>(data, static_cast<size_t>(n), clamp_scale);
    return cudaGetLastError();
}

int mantleCudaDsaScoreSelectF32(
    uint64_t* packed_keys,
    int* out_indices,
    const float* q,
    const float* k_cache,
    const float* weights,
    int n_rows,
    int start_pos,
    int heads,
    int head_dim,
    int topk,
    cudaStream_t stream
) {
    if (!packed_keys || !out_indices || !q || !k_cache || !weights || n_rows <= 0 || start_pos < 0
        || heads <= 0 || head_dim <= 0 || topk <= 0) {
        return cudaErrorInvalidValue;
    }
    const int max_seq_len = start_pos + n_rows;
    constexpr int kWarpsPerBlock = 8;
    const dim3 score_grid((max_seq_len + kWarpsPerBlock - 1) / kWarpsPerBlock, n_rows);
    dsa_score_keys_u64_kernel<<<score_grid, kWarpsPerBlock * 32, 0, stream>>>(
        packed_keys, q, k_cache, weights, max_seq_len, start_pos, heads, head_dim);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    dsa_radix_select_kernel<<<n_rows, 256, 0, stream>>>(
        packed_keys, out_indices, max_seq_len, start_pos, topk);
    return cudaGetLastError();
}

int mantleCudaGatherKvFp4(
    uint8_t* dst_k,
    uint8_t* dst_k_scales,
    uint8_t* dst_v,
    uint8_t* dst_v_scales,
    const uint8_t* src_k,
    const uint8_t* src_k_scales,
    const uint8_t* src_v,
    const uint8_t* src_v_scales,
    const int* indices,
    int count,
    int kv_stride,
    cudaStream_t stream
) {
    if (!dst_k || !dst_k_scales || !dst_v || !dst_v_scales || !src_k || !src_k_scales || !src_v
        || !src_v_scales || !indices || count <= 0 || kv_stride <= 0 || (kv_stride % 16) != 0) {
        return cudaErrorInvalidValue;
    }
    const int packed_cols = kv_stride / 2;
    const int scale_cols = kv_stride / 16;
    const int block = 256;
    const dim3 grid((packed_cols + block - 1) / block, count);
    gather_kv_fp4_kernel<<<grid, block, 0, stream>>>(
        dst_k,
        dst_k_scales,
        dst_v,
        dst_v_scales,
        src_k,
        src_k_scales,
        src_v,
        src_v_scales,
        indices,
        count,
        packed_cols,
        scale_cols);
    return cudaGetLastError();
}

int mantleCudaMistral5RouteTopkF32(
    int* out_indices,
    float* out_weights,
    const float* logits,
    const float* biases,
    int n_rows,
    int num_experts,
    int top_k,
    float routed_scale,
    int bias_in_logit_space,
    cudaStream_t stream
) {
    if (!out_indices || !out_weights || !logits || n_rows <= 0 || num_experts <= 0 || top_k <= 0
        || top_k > 32 || top_k > num_experts) {
        return cudaErrorInvalidValue;
    }
    mistral5_route_topk_f32_kernel<<<n_rows, 256, 0, stream>>>(
        out_indices,
        out_weights,
        logits,
        biases,
        num_experts,
        top_k,
        routed_scale,
        bias_in_logit_space);
    return cudaGetLastError();
}

int mantleCudaWeightedAccumF32(
    float* dst,
    const float* src,
    float weight,
    int n,
    cudaStream_t stream
) {
    if (!dst || !src || n <= 0) {
        return cudaErrorInvalidValue;
    }
    const int block = 256;
    const int grid = (n + block - 1) / block;
    weighted_accum_f32_kernel<<<grid, block, 0, stream>>>(dst, src, weight, static_cast<size_t>(n));
    return cudaGetLastError();
}

}  // extern "C"
