#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include "quant_act.h"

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

__global__ void rmsnorm_grouped_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ x,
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
    const float* xs = x + x_offset;
    const float* ws = weight + w_offset;
    float* os = out + x_offset;

    __shared__ float shmem[256];
    __shared__ float scale;
    const int tid = threadIdx.x;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = xs[i];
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
}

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
    if (!out || !x || !weight || hidden <= 0 || streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    if (xq && (!xs || n_rows != 1 || (streams > 1 && (hidden % 32) != 0))) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden < 256) block = 128;
    if (hidden < 128) block = 64;
    int grid = n_rows * streams;
    rmsnorm_grouped_f32_kernel<<<grid, block, 0, stream>>>(
        out, x, weight, xq, xs, eps, hidden, streams);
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
