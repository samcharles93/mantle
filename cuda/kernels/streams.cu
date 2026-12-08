#include <cuda_runtime.h>
#include <math.h>

extern "C" {

__global__ void repeat_streams_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int hidden,
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        dst[idx] = src[idx % hidden];
    }
}

__global__ void rmsnorm_grouped_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float eps,
    int hidden) {
    const int s = blockIdx.x;
    const size_t offset = (size_t)s * (size_t)hidden;
    const float* xs = x + offset;
    const float* ws = weight + offset;
    float* os = out + offset;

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
    for (int i = tid; i < hidden; i += blockDim.x) {
        os[i] = xs[i] * scale * ws[i];
    }
}

__global__ void stream_mix_activation_f32_kernel(
    float* __restrict__ down,
    int rank,
    float divisor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rank) {
        float v = down[i] / divisor;
        down[i] = v / (1.0f + expf(-v));
    }
}

__global__ void stream_mix_reduce_f32_kernel(
    float* __restrict__ mixed,
    const float* __restrict__ up,
    const float* __restrict__ normed,
    int hidden,
    int streams) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        float sum = 0.0f;
        for (int s = 0; s < streams; ++s) {
            size_t at = (size_t)s * (size_t)hidden + (size_t)i;
            float gate = 1.0f / (1.0f + expf(-up[at]));
            sum += gate * normed[at];
        }
        mixed[i] = sum / float(streams);
    }
}

__global__ void stream_inject_weights_f32_kernel(
    float* __restrict__ logits,
    int streams) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < streams) {
        float v = logits[s] / float(streams);
        logits[s] = 2.0f / (1.0f + expf(-v));
    }
}

__global__ void stream_write_back_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ out,
    const float* __restrict__ inject,
    int hidden,
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int s = idx / hidden;
        int i = idx % hidden;
        state[idx] += out[i] * inject[s];
    }
}

__global__ void ngram_gate_value_f32_kernel(
    float* __restrict__ gated,
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    int hidden) {
    const int s = blockIdx.x;
    const size_t offset = (size_t)s * (size_t)hidden;
    const float* ks = key_normed + offset;
    const float* qs = query_normed + offset;
    float* gs = gated + offset;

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
        gs[i] = gate_weight * value[i];
    }
}

__global__ void causal_conv_dilated_step_f32_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* __restrict__ state,
    float* __restrict__ out,
    int channels,
    int klen,
    int dilation) {
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t)channels) return;

    const int history = (klen - 1) * dilation;
    const float* taps = weight + c * (size_t)klen;
    const float xc = in[c];
    float sum = 0.0f;
    for (int j = 0; j < klen; ++j) {
        int back = (klen - 1 - j) * dilation;
        float sample = (back == 0) ? xc : state[(size_t)(history - back) * (size_t)channels + c];
        sum += taps[j] * sample;
    }
    out[c] = sum;
    if (history > 0) {
        for (int row = 0; row < history - 1; ++row) {
            state[(size_t)row * (size_t)channels + c] =
                state[(size_t)(row + 1) * (size_t)channels + c];
        }
        state[(size_t)(history - 1) * (size_t)channels + c] = xc;
    }
}

__global__ void ngram_residual_silu_add_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ gated,
    const float* __restrict__ conv,
    int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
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
    cudaStream_t stream) {
    if (!dst || !src || hidden <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    int total = hidden * streams;
    int block = 256;
    int grid = (total + block - 1) / block;
    repeat_streams_f32_kernel<<<grid, block, 0, stream>>>(dst, src, hidden, total);
    return cudaGetLastError();
}

int mantleCudaRMSNormGroupedF32(
    float* out,
    const float* x,
    const float* weight,
    float eps,
    int hidden,
    int streams,
    cudaStream_t stream) {
    if (!out || !x || !weight || hidden <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden < 256) block = 128;
    if (hidden < 128) block = 64;
    rmsnorm_grouped_f32_kernel<<<streams, block, 0, stream>>>(out, x, weight, eps, hidden);
    return cudaGetLastError();
}

int mantleCudaStreamMixActivationF32(
    float* down,
    int rank,
    int streams,
    cudaStream_t stream) {
    if (!down || rank <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (rank + block - 1) / block;
    stream_mix_activation_f32_kernel<<<grid, block, 0, stream>>>(down, rank, float(streams));
    return cudaGetLastError();
}

int mantleCudaStreamMixReduceF32(
    float* mixed,
    const float* up,
    const float* normed,
    int hidden,
    int streams,
    cudaStream_t stream) {
    if (!mixed || !up || !normed || hidden <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (hidden + block - 1) / block;
    stream_mix_reduce_f32_kernel<<<grid, block, 0, stream>>>(mixed, up, normed, hidden, streams);
    return cudaGetLastError();
}

int mantleCudaStreamInjectWeightsF32(
    float* logits,
    int streams,
    cudaStream_t stream) {
    if (!logits || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = (streams <= 64) ? 64 : 256;
    int grid = (streams + block - 1) / block;
    stream_inject_weights_f32_kernel<<<grid, block, 0, stream>>>(logits, streams);
    return cudaGetLastError();
}

int mantleCudaStreamWriteBackF32(
    float* state,
    const float* out,
    const float* inject,
    int hidden,
    int streams,
    cudaStream_t stream) {
    if (!state || !out || !inject || hidden <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    int total = hidden * streams;
    int block = 256;
    int grid = (total + block - 1) / block;
    stream_write_back_f32_kernel<<<grid, block, 0, stream>>>(state, out, inject, hidden, total);
    return cudaGetLastError();
}

int mantleCudaNgramGateValueF32(
    float* gated,
    const float* key_normed,
    const float* query_normed,
    const float* value,
    int hidden,
    int streams,
    cudaStream_t stream) {
    if (!gated || !key_normed || !query_normed || !value || hidden <= 0 || streams <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden < 256) block = 128;
    if (hidden < 128) block = 64;
    ngram_gate_value_f32_kernel<<<streams, block, 0, stream>>>(
        gated, key_normed, query_normed, value, hidden);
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
    cudaStream_t stream) {
    if (!in || !weight || !state || !out || channels <= 0 || klen <= 0 || dilation <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (channels + block - 1) / block;
    causal_conv_dilated_step_f32_kernel<<<grid, block, 0, stream>>>(
        in, weight, state, out, channels, klen, dilation);
    return cudaGetLastError();
}

int mantleCudaNgramResidualSiluAddF32(
    float* state,
    const float* gated,
    const float* conv,
    int width,
    cudaStream_t stream) {
    if (!state || !gated || !conv || width <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (width + block - 1) / block;
    ngram_residual_silu_add_f32_kernel<<<grid, block, 0, stream>>>(state, gated, conv, width);
    return cudaGetLastError();
}

} // extern "C"
