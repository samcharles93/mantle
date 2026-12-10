#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include "pdl.h"
#include "q8_dot.h"
#include "quant_act.h"

template <bool WRITE_BACK>
__global__ void rmsnorm_grouped_f32_kernel(
    float* __restrict__ out,
    float* __restrict__ x,
    const float* __restrict__ wb_out,
    const float* __restrict__ wb_inject,
    const float* __restrict__ weight,
    int8_t* __restrict__ xq,
    float* __restrict__ act_xs,
    float eps,
    int hidden,
    int streams) {
    const int block_idx = blockIdx.x;
    const int row = block_idx / streams;
    const int s = block_idx % streams;
    const size_t x_offset = ((size_t)row * (size_t)streams + (size_t)s) * (size_t)hidden;
    const size_t w_offset = (size_t)s * (size_t)hidden;
    float* xs = x + x_offset;
    const float* ws = weight + w_offset;
    float* os = out + x_offset;
    const float inj_s =
        WRITE_BACK ? wb_inject[(size_t)row * (size_t)streams + (size_t)s] : 0.0f;
    const float* wb_row = WRITE_BACK ? (wb_out + (size_t)row * (size_t)hidden) : nullptr;

    __shared__ float shmem[256];
    __shared__ float scale;
    const int tid = threadIdx.x;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = xs[i];
        if constexpr (WRITE_BACK) {
            v += wb_row[i] * inj_s;
            xs[i] = v;
        }
        sum_sq += v * v;
    }
    shmem[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) shmem[tid] += shmem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        scale = rsqrtf(shmem[0] / float(hidden) + eps);
    }
    __syncthreads();
    for (int base = 0; base < hidden; base += blockDim.x) {
        int i = base + tid;
        int valid = i < hidden;
        float val = 0.0f;
        if (valid) {
            val = xs[i] * scale * ws[i];
            os[i] = val;
        }
        if (xq != nullptr) {
            int warp_base = base + (tid & ~31);
            if (warp_base < hidden) {
                mantle_quantize_block_32(
                    val, valid, tid & 31, xq, act_xs,
                    (int)((x_offset + (size_t)warp_base) >> 5));
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

template <bool WRITE_BACK>
static int launch_rmsnorm_grouped(
    float* out,
    float* x,
    const float* wb_out,
    const float* wb_inject,
    const float* weight,
    int8_t* xq,
    float* xs,
    float eps,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    if (!out || !x || !weight || hidden <= 0 || streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    if constexpr (WRITE_BACK) {
        if (!wb_out || !wb_inject) {
            return cudaErrorInvalidValue;
        }
    }
    if (xq && (!xs || n_rows != 1 || (streams > 1 && (hidden % 32) != 0))) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden < 256) block = 128;
    if (hidden < 128) block = 64;
    int grid = n_rows * streams;
    rmsnorm_grouped_f32_kernel<WRITE_BACK><<<grid, block, 0, stream>>>(
        out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams);
    return cudaGetLastError();
}

__global__ void stream_mix_down_inject_dp4a_kernel(
    float* __restrict__ down_out,
    float* __restrict__ inject_out,
    const int8_t* __restrict__ down_q,
    const float* __restrict__ down_s,
    const uint16_t* __restrict__ inject_bf16,
    const float* __restrict__ normed,
    const int8_t* __restrict__ normed_xq,
    const float* __restrict__ normed_xs,
    int rank,
    int width,
    int down_bpr,
    int streams) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float partial = 0.0f;

    if (blockIdx.x < (unsigned)rank) {
        const int row = static_cast<int>(blockIdx.x);
        const int full_blocks = min(down_bpr, width >> 5);
        partial = qd_row_dot(
            down_q, down_s, normed_xq, normed_xs,
            static_cast<size_t>(row) * down_bpr,
            full_blocks, down_bpr, width, lane, warp, 4);
    } else {
        const int s = static_cast<int>(blockIdx.x) - rank;
        if (inject_bf16 == nullptr || s >= streams) return;
        const uint16_t* wrow = inject_bf16 + static_cast<size_t>(s) * width;
        if ((width & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(wrow) | reinterpret_cast<uintptr_t>(normed)) & 15u) ==
             0)) {
            const uint4* wv = reinterpret_cast<const uint4*>(wrow);
            const float4* xv = reinterpret_cast<const float4*>(normed);
            const int n8 = width >> 3;
            for (int i8 = tid; i8 < n8; i8 += 128) {
                const uint4 wb = __ldg(wv + i8);
                const float4 x0 = __ldg(xv + i8 * 2);
                const float4 x1 = __ldg(xv + i8 * 2 + 1);
                partial =
                    fmaf(__int_as_float(static_cast<int>(wb.x & 0xffffu) << 16), x0.x, partial);
                partial = fmaf(__int_as_float(static_cast<int>(wb.x & 0xffff0000u)), x0.y, partial);
                partial =
                    fmaf(__int_as_float(static_cast<int>(wb.y & 0xffffu) << 16), x0.z, partial);
                partial = fmaf(__int_as_float(static_cast<int>(wb.y & 0xffff0000u)), x0.w, partial);
                partial =
                    fmaf(__int_as_float(static_cast<int>(wb.z & 0xffffu) << 16), x1.x, partial);
                partial = fmaf(__int_as_float(static_cast<int>(wb.z & 0xffff0000u)), x1.y, partial);
                partial =
                    fmaf(__int_as_float(static_cast<int>(wb.w & 0xffffu) << 16), x1.z, partial);
                partial = fmaf(__int_as_float(static_cast<int>(wb.w & 0xffff0000u)), x1.w, partial);
            }
        } else {
            for (int i = tid; i < width; i += 128) {
                float w = __int_as_float(static_cast<int>(__ldg(wrow + i)) << 16);
                partial = fmaf(w, __ldg(normed + i), partial);
            }
        }
    }

    __shared__ float smem[4];
    const float wsum = qd_warp_reduce_sum(partial);
    if (lane == 0) smem[warp] = wsum;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float total = smem[0] + smem[1] + smem[2] + smem[3];
        float v = total / static_cast<float>(streams);
        if (blockIdx.x < (unsigned)rank) {
            down_out[blockIdx.x] = v / (1.0f + expf(-v));
        } else {
            inject_out[blockIdx.x - rank] = 2.0f / (1.0f + expf(-v));
        }
    }
}

__global__ void stream_mix_up_reduce_quant_dp4a_kernel(
    float* __restrict__ mixed,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    const float* __restrict__ low,
    const float* __restrict__ normed,
    const int8_t* __restrict__ up_q,
    const float* __restrict__ up_s,
    int hidden,
    int rank,
    int up_bpr,
    int streams) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.x) * 32;
    const int n_blk = rank >> 5;

    __shared__ alignas(16) int8_t s_low_q[512];
    __shared__ float s_low_s[16];
    __shared__ float s_out[32];

    for (int b = warp; b < n_blk; b += 8) {
        float v = __ldg(low + b * 32 + lane);
        mantle_quantize_block_32(v, true, lane, s_low_q, s_low_s, b);
    }
    __syncthreads();

    for (int c = warp; c < 32; c += 8) {
        const int col = col_base + c;
        float acc = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const size_t row = static_cast<size_t>(s) * hidden + col;
            float sum = qd_row_dot<true>(
                up_q, up_s, s_low_q, s_low_s,
                row * up_bpr, n_blk, up_bpr, rank, lane, 0, 1);
            sum = qd_warp_reduce_sum(sum);
            if (lane == 0) {
                float gate = 1.0f / (1.0f + expf(-sum));
                acc += gate * __ldg(normed + row);
            }
        }
        if (lane == 0) {
            s_out[c] = acc / static_cast<float>(streams);
        }
    }
    __syncthreads();

    if (warp == 0) {
        float out_val = s_out[lane];
        mixed[col_base + lane] = out_val;
        if (out_xq != nullptr) {
            mantle_quantize_block_32(out_val, true, lane, out_xq, out_xs, blockIdx.x);
        }
    }
    MANTLE_PDL_TRIGGER();
}

extern "C" {

__global__ void repeat_streams_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int hidden,
    int streams,
    size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t width = (size_t)streams * (size_t)hidden;
        size_t row = idx / width;
        size_t col = idx % (size_t)hidden;
        dst[idx] = src[row * (size_t)hidden + col];
    }
}

// rmsnorm_grouped_f32_kernel lives above extern "C" as a C++ template.

__global__ void stream_mix_activation_f32_kernel(
    float* __restrict__ down,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    size_t total,
    float divisor) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int valid = i < total;
    float out_val = 0.0f;
    if (valid) {
        float v = down[i] / divisor;
        out_val = v / (1.0f + expf(-v));
        down[i] = out_val;
    }
    if (xq != nullptr) {
        size_t blk = i >> 5;
        if (blk * 32 < total) {
            mantle_quantize_block_32(out_val, valid, threadIdx.x & 31, xq, xs, (int)blk);
        }
    }
}

__global__ void stream_mix_reduce_f32_kernel(
    float* __restrict__ mixed,
    const float* __restrict__ up,
    const float* __restrict__ normed,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int hidden,
    int streams,
    size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int valid = idx < total;
    float out_val = 0.0f;
    if (valid) {
        size_t row = idx / (size_t)hidden;
        size_t i = idx % (size_t)hidden;
        size_t row_base = row * (size_t)streams * (size_t)hidden + i;
        float sum = 0.0f;
        for (int s = 0; s < streams; ++s) {
            size_t at = row_base + (size_t)s * (size_t)hidden;
            float gate = 1.0f / (1.0f + expf(-up[at]));
            sum += gate * normed[at];
        }
        out_val = sum / float(streams);
        mixed[idx] = out_val;
    }
    if (xq != nullptr) {
        size_t blk = idx >> 5;
        if (blk * 32 < total) {
            mantle_quantize_block_32(out_val, valid, threadIdx.x & 31, xq, xs, (int)blk);
        }
    }
}

__global__ void stream_inject_weights_f32_kernel(
    float* __restrict__ logits,
    size_t total,
    float divisor) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float v = logits[idx] / divisor;
        logits[idx] = 2.0f / (1.0f + expf(-v));
    }
}

__global__ void stream_write_back_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ out,
    const float* __restrict__ inject,
    int hidden,
    int streams,
    size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t width = (size_t)streams * (size_t)hidden;
        size_t row = idx / width;
        size_t rem = idx % width;
        size_t s = rem / (size_t)hidden;
        size_t i = rem % (size_t)hidden;
        state[idx] += out[row * (size_t)hidden + i] * inject[row * (size_t)streams + s];
    }
}

__global__ void ngram_gate_value_f32_kernel(
    float* __restrict__ gated,
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    int hidden,
    int streams) {
    const int block_idx = blockIdx.x;
    const int row = block_idx / streams;
    const int s = block_idx % streams;
    const size_t stream_offset = ((size_t)row * (size_t)streams + (size_t)s) * (size_t)hidden;
    const float* ks = key_normed + stream_offset;
    const float* qs = query_normed + stream_offset;
    const float* vs = value + (size_t)row * (size_t)hidden;
    float* gs = gated + stream_offset;

    __shared__ float shmem[256];
    __shared__ float gate_weight;
    const int tid = threadIdx.x;

    float dot = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        dot += ks[i] * qs[i];
    }
    shmem[tid] = dot;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) shmem[tid] += shmem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        float g = shmem[0] / sqrtf(float(hidden));
        if (g != 0.0f) {
            g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
        }
        gate_weight = 1.0f / (1.0f + expf(-g));
    }
    __syncthreads();
    for (int i = tid; i < hidden; i += blockDim.x) {
        gs[i] = gate_weight * vs[i];
    }
}

__global__ void causal_conv_dilated_f32_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* __restrict__ state,
    float* __restrict__ out,
    int channels,
    int klen,
    int dilation,
    int n_rows) {
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t)channels) return;

    const int history = (klen - 1) * dilation;
    const float* taps = weight + c * (size_t)klen;
    for (int t = 0; t < n_rows; ++t) {
        float sum = 0.0f;
        for (int j = 0; j < klen; ++j) {
            int back = (klen - 1 - j) * dilation;
            int s = t - back;
            float sample = (s >= 0)
                ? in[(size_t)s * (size_t)channels + c]
                : state[(size_t)(history + s) * (size_t)channels + c];
            sum += taps[j] * sample;
        }
        out[(size_t)t * (size_t)channels + c] = sum;
    }
    for (int row = 0; row < history; ++row) {
        int s = n_rows + row - history;
        state[(size_t)row * (size_t)channels + c] = (s < 0)
            ? state[(size_t)(row + n_rows) * (size_t)channels + c]
            : in[(size_t)s * (size_t)channels + c];
    }
}

__global__ void ngram_residual_silu_add_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ gated,
    const float* __restrict__ conv,
    size_t width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        float c = conv[i];
        float act = c / (1.0f + expf(-c));
        state[i] += gated[i] + act;
    }
}

int mantleCudaRepeatStreamsF32(
    float* dst,
    const float* src,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    if (!dst || !src || hidden <= 0 || streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = (size_t)n_rows * (size_t)hidden * (size_t)streams;
    int block = 256;
    int grid = (int)((total + block - 1) / block);
    repeat_streams_f32_kernel<<<grid, block, 0, stream>>>(dst, src, hidden, streams, total);
    return cudaGetLastError();
}

int mantleCudaRMSNormGroupedQuantF32(
    float* out,
    const float* x,
    const float* weight,
    int8_t* xq,
    float* xs,
    float eps,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    return launch_rmsnorm_grouped<false>(
        out, const_cast<float*>(x), nullptr, nullptr, weight, xq, xs, eps, hidden, streams,
        n_rows, stream);
}

int mantleCudaStreamWriteBackRmsNormGroupedQuantF32(
    float* out,
    float* x,
    const float* wb_out,
    const float* wb_inject,
    const float* weight,
    int8_t* xq,
    float* xs,
    float eps,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    return launch_rmsnorm_grouped<true>(
        out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams, n_rows, stream);
}

int mantleCudaStreamMixDownInjectDp4aF32(
    float* down_out,
    float* inject_out,
    const int8_t* down_q,
    const float* down_s,
    const uint16_t* inject_bf16,
    const float* normed,
    const int8_t* normed_xq,
    const float* normed_xs,
    int rank,
    int width,
    int down_bpr,
    int streams,
    cudaStream_t stream) {
    if (!down_out || !down_q || !down_s || !normed || !normed_xq || !normed_xs || rank <= 0 ||
        width <= 0 || down_bpr <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    if ((inject_bf16 != nullptr) != (inject_out != nullptr)) {
        return cudaErrorInvalidValue;
    }
    int grid = rank + (inject_bf16 ? streams : 0);
    stream_mix_down_inject_dp4a_kernel<<<grid, 128, 0, stream>>>(
        down_out, inject_out, down_q, down_s, inject_bf16, normed, normed_xq, normed_xs, rank,
        width, down_bpr, streams);
    return cudaGetLastError();
}

int mantleCudaStreamMixUpReduceQuantDp4aF32(
    float* mixed,
    int8_t* out_xq,
    float* out_xs,
    const float* low,
    const float* normed,
    const int8_t* up_q,
    const float* up_s,
    int hidden,
    int rank,
    int up_bpr,
    int streams,
    cudaStream_t stream) {
    if (!mixed || !low || !normed || !up_q || !up_s || hidden <= 0 || (hidden % 32) != 0 ||
        rank <= 0 || rank > 512 || (rank % 32) != 0 || up_bpr <= 0 || streams <= 0 ||
        streams > 8) {
        return cudaErrorInvalidValue;
    }
    if (out_xq && !out_xs) {
        return cudaErrorInvalidValue;
    }
    int grid = hidden / 32;
    stream_mix_up_reduce_quant_dp4a_kernel<<<grid, 256, 0, stream>>>(
        mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, streams);
    return cudaGetLastError();
}

int mantleCudaRMSNormGroupedF32(
    float* out,
    const float* x,
    const float* weight,
    float eps,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    return mantleCudaRMSNormGroupedQuantF32(
        out, x, weight, nullptr, nullptr, eps, hidden, streams, n_rows, stream);
}

int mantleCudaStreamMixActivationQuantF32(
    float* down,
    int8_t* xq,
    float* xs,
    int rank,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    if (!down || rank <= 0 || streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || n_rows != 1)) {
        return cudaErrorInvalidValue;
    }
    size_t total = (size_t)n_rows * (size_t)rank;
    int block = 256;
    int grid = (int)((total + block - 1) / block);
    stream_mix_activation_f32_kernel<<<grid, block, 0, stream>>>(
        down, xq, xs, total, float(streams));
    return cudaGetLastError();
}

int mantleCudaStreamMixActivationF32(
    float* down,
    int rank,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    return mantleCudaStreamMixActivationQuantF32(
        down, nullptr, nullptr, rank, streams, n_rows, stream);
}

int mantleCudaStreamMixReduceQuantF32(
    float* mixed,
    const float* up,
    const float* normed,
    int8_t* xq,
    float* xs,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    if (!mixed || !up || !normed || hidden <= 0 || streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || n_rows != 1)) {
        return cudaErrorInvalidValue;
    }
    size_t total = (size_t)n_rows * (size_t)hidden;
    int block = 256;
    int grid = (int)((total + block - 1) / block);
    stream_mix_reduce_f32_kernel<<<grid, block, 0, stream>>>(
        mixed, up, normed, xq, xs, hidden, streams, total);
    return cudaGetLastError();
}

int mantleCudaStreamMixReduceF32(
    float* mixed,
    const float* up,
    const float* normed,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    return mantleCudaStreamMixReduceQuantF32(
        mixed, up, normed, nullptr, nullptr, hidden, streams, n_rows, stream);
}

int mantleCudaStreamInjectWeightsF32(
    float* logits,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    if (!logits || streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = (size_t)n_rows * (size_t)streams;
    int block = (total <= 64) ? 64 : 256;
    int grid = (int)((total + block - 1) / block);
    stream_inject_weights_f32_kernel<<<grid, block, 0, stream>>>(logits, total, float(streams));
    return cudaGetLastError();
}

int mantleCudaStreamWriteBackF32(
    float* state,
    const float* out,
    const float* inject,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    if (!state || !out || !inject || hidden <= 0 || streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = (size_t)n_rows * (size_t)hidden * (size_t)streams;
    int block = 256;
    int grid = (int)((total + block - 1) / block);
    stream_write_back_f32_kernel<<<grid, block, 0, stream>>>(
        state, out, inject, hidden, streams, total);
    return cudaGetLastError();
}

int mantleCudaNgramGateValueF32(
    float* gated,
    const float* key_normed,
    const float* query_normed,
    const float* value,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    if (!gated || !key_normed || !query_normed || !value || hidden <= 0 || streams <= 0 ||
        n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden < 256) block = 128;
    if (hidden < 128) block = 64;
    int grid = n_rows * streams;
    ngram_gate_value_f32_kernel<<<grid, block, 0, stream>>>(
        gated, key_normed, query_normed, value, hidden, streams);
    return cudaGetLastError();
}

int mantleCudaCausalConvDilatedStepF32(
    const float* in,
    const float* weight,
    float* state,
    float* out,
    int channels,
    int klen,
    int dilation,
    int n_rows,
    cudaStream_t stream) {
    if (!in || !weight || !state || !out || channels <= 0 || klen <= 0 || dilation <= 0 ||
        n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (channels + block - 1) / block;
    causal_conv_dilated_f32_kernel<<<grid, block, 0, stream>>>(
        in, weight, state, out, channels, klen, dilation, n_rows);
    return cudaGetLastError();
}

int mantleCudaNgramResidualSiluAddF32(
    float* state,
    const float* gated,
    const float* conv,
    size_t width,
    cudaStream_t stream) {
    if (!state || !gated || !conv || width == 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (int)((width + block - 1) / block);
    ngram_residual_silu_add_f32_kernel<<<grid, block, 0, stream>>>(state, gated, conv, width);
    return cudaGetLastError();
}

} // extern "C"
