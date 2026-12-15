#include <cuda_runtime.h>
#include <stddef.h>

__global__ void audio_stride2(const float* input, const float* weight,
                              const float* bias, float* output, int height,
                              int width, int channels, bool first, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int c = i % channels;
    size_t pixel = i / channels;
    size_t ow = ((size_t)width + 1) / 2;
    int y = (int)(pixel / ow) * 2;
    int x = (int)(pixel % ow) * 2;
    float sum = bias[c];
    for (int ky = 0; ky < 3; ++ky) {
        int row = y + (ky - 1);
        if (row < 0 || row >= height) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int col = x + (kx - 1);
            if (col < 0 || col >= width) continue;
            size_t src = (size_t)row * width + col;
            if (!first) src = src * channels + c;
            sum += input[src] * weight[(size_t)c * 9 + ky * 3 + kx];
        }
    }
    output[i] = sum;
}

__global__ void audio_flatten(const float* input, float* output, int height,
                              int width, int channels, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    size_t c = i % channels;
    size_t frame = (i / channels) % width;
    size_t bin = (i / channels) / width;
    output[(frame * channels + c) * height + bin] = input[i];
}

extern "C" int mantleCudaAudioStride2(const float* input, const float* weight,
                                      const float* bias, float* output, int height,
                                      int width, int channels, int first, cudaStream_t stream) {
    size_t n = (((size_t)height + 1) / 2) * (((size_t)width + 1) / 2) * channels;
    audio_stride2<<<(n + 255) / 256, 256, 0, stream>>>(
        input, weight, bias, output, height, width, channels, first != 0, n);
    return (int)cudaGetLastError();
}

extern "C" int mantleCudaAudioFlatten(const float* input, float* output,
                                      int height, int width, int channels, cudaStream_t stream) {
    size_t n = (size_t)height * width * channels;
    audio_flatten<<<(n + 255) / 256, 256, 0, stream>>>(
        input, output, height, width, channels, n);
    return (int)cudaGetLastError();
}
