#include <cuda_runtime.h>

extern "C" {

// ShortConv depthwise convolution kernel.
// Given InProj output (proj = [b|c|xg], each embd elements):
//   1. bx[i] = b[i] * xg[i]
//   2. convOut[i] = dot(conv_weights[i*klen..], [state[0..klen-2], bx[i]])
//   3. state update: shift left, append bx[i]
//   4. out[i] = c[i] * convOut[i]
//
// Each thread handles one channel.
__global__ void shortconv_depthwise_kernel(
    const float* __restrict__ proj,       // [3*embd] InProj output: b|c|xg
    const float* __restrict__ conv_w,     // [embd*klen] conv kernel weights (row-major)
    float*       __restrict__ state,      // [embd*(klen-1)] conv state, updated in-place
    float*       __restrict__ out,        // [embd] output for OutProj
    int embd,
    int klen
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)embd) return;

    float b  = proj[i];
    float c  = proj[(size_t)embd + i];
    float xg = proj[(size_t)2 * embd + i];
    float bx = b * xg;

    // Depthwise 1D convolution
    const float* kw = conv_w + i * klen;
    float sum = 0.0f;
    for (int k = 0; k < klen - 1; k++) {
        sum += kw[k] * state[(size_t)k * embd + i];
    }
    sum += kw[klen - 1] * bx;

    // State update: shift left, append bx
    for (int k = 0; k < klen - 2; k++) {
        state[(size_t)k * embd + i] = state[(size_t)(k + 1) * embd + i];
    }
    if (klen > 1) {
        state[(size_t)(klen - 2) * embd + i] = bx;
    }

    // Output: c * convOut
    out[i] = c * sum;
}

__host__ int mantleCudaShortConvDepthwise(
    const float* proj,
    const float* conv_w,
    float* state,
    float* out,
    int embd,
    int klen,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !state || !out || embd <= 0 || klen <= 0) return cudaErrorInvalidValue;
    const int blockSize = 256;
    unsigned gridSize = (unsigned)(((size_t)embd + blockSize - 1) / blockSize);
    shortconv_depthwise_kernel<<<gridSize, blockSize, 0, stream>>>(
        proj, conv_w, state, out, embd, klen);
    return cudaGetLastError();
}


// Depthwise short-conv with the host's separate multiply and add.
//
// The kernel above lets nvcc contract `sum += kw * v` into FFMA. The dense
// short-conv host fallback (a recurrent layer with a BF16/F32 projection) runs the
// same arithmetic on the host, where the product and the add are two roundings.
// This variant pins `__fmul_rn` / `__fadd_rn` so a dense layer can stay on the
// device and still match the reference bit for bit.
__global__ void shortconv_depthwise_exact_kernel(
    const float* __restrict__ proj,       // [3*embd] InProj output: b|c|xg
    const float* __restrict__ conv_w,     // [embd*klen] conv kernel weights (row-major)
    float*       __restrict__ state,      // [embd*(klen-1)] conv state, updated in-place
    float*       __restrict__ out,        // [embd] output for OutProj
    int embd,
    int klen
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)embd) return;

    float bx = __fmul_rn(proj[i], proj[(size_t)2 * embd + i]);

    const float* kw = conv_w + i * klen;
    float sum = 0.0f;
    for (int k = 0; k < klen - 1; k++) {
        sum = __fadd_rn(sum, __fmul_rn(kw[k], state[(size_t)k * embd + i]));
    }
    sum = __fadd_rn(sum, __fmul_rn(kw[klen - 1], bx));

    for (int k = 0; k < klen - 2; k++) {
        state[(size_t)k * embd + i] = state[(size_t)(k + 1) * embd + i];
    }
    if (klen > 1) {
        state[(size_t)(klen - 2) * embd + i] = bx;
    }

    out[i] = __fmul_rn(proj[(size_t)embd + i], sum);
}

__host__ int mantleCudaShortConvDepthwiseExact(
    const float* proj,
    const float* conv_w,
    float* state,
    float* out,
    int embd,
    int klen,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !state || !out || embd <= 0 || klen <= 0) return cudaErrorInvalidValue;
    const int blockSize = 256;
    unsigned gridSize = (unsigned)(((size_t)embd + blockSize - 1) / blockSize);
    shortconv_depthwise_exact_kernel<<<gridSize, blockSize, 0, stream>>>(
        proj, conv_w, state, out, embd, klen);
    return cudaGetLastError();
}

// Batched depthwise short-conv for a prefill chunk of N rows.
// proj is [N, 3*embd] (b|c|xg per row); out is [N, embd] (c * convOut, the
// OutProj input). Tap k of row r (weight kw[k], input at global position
// pos-(klen-1)+k) reads chunk row r-klen+1+k when that is inside the chunk,
// else state slot r+k (state is oldest-first: state[k] = bx at
// startPos-(klen-2)+k). The final tap reads the row's own bx. State is NOT
// rotated here; see shortconv_state_rotate_kernel.
__global__ void shortconv_depthwise_batch_kernel(
    const float* __restrict__ proj,   // [N, 3*embd]
    const float* __restrict__ conv_w, // [embd*klen]
    const float* __restrict__ state,  // [embd*(klen-1)], read-only here
    float*       __restrict__ out,    // [N, embd]
    float*       __restrict__ bxAll,  // [N, embd] gated conv inputs (for state rotate)
    int N,
    int embd,
    int klen
) {
    size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; // channel
    int r = blockIdx.x;                                     // chunk row
    if (i >= (size_t)embd || r >= N) return;

    const float* prow = proj + (size_t)r * 3 * embd;
    float bx = prow[i] * prow[(size_t)2 * embd + i];
    const float* kw = conv_w + i * klen;
    float sum = 0.0f;
    for (int k = 0; k < klen - 1; k++) {
        int j = r - klen + 1 + k;
        if (j >= 0) {
            const float* pj = proj + (size_t)j * 3 * embd;
            sum += kw[k] * (pj[i] * pj[(size_t)2 * embd + i]);
        } else {
            sum += kw[k] * state[((size_t)r + k) * embd + i];
        }
    }
    sum += kw[klen - 1] * bx;
    out[(size_t)r * embd + i] = prow[(size_t)embd + i] * sum; // c * convOut
    if (bxAll) bxAll[(size_t)r * embd + i] = bx;
}

// Rotates the conv state forward by N chunk rows: afterwards state[k] holds
// bx at global position startPos+N-klen+1+k, i.e. chunk row N-klen+1+k when
// inside the chunk, else old state slot N+k. Reads old state, writes newState
// (caller copies newState back over state to avoid read/write races).
__global__ void shortconv_state_rotate_kernel(
    const float* __restrict__ state,     // [embd*(klen-1)] old
    const float* __restrict__ bxAll,     // [N, embd] gated conv inputs (b*xg)
    float*       __restrict__ newState,  // [embd*(klen-1)]
    int N,
    int embd,
    int klen
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)(klen - 1) * embd;
    if (idx >= total) return;
    int k = (int)(idx / embd);
    int i = (int)(idx % embd);
    int row = N - klen + 1 + k;
    newState[idx] = (row >= 0) ? bxAll[(size_t)row * embd + i]
                               : state[((size_t)N + k) * embd + i];
}

__host__ int mantleCudaShortConvDepthwiseBatch(
    const float* proj,
    const float* conv_w,
    const float* state,
    float* out,
    float* bxAll,
    int N,
    int embd,
    int klen,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !state || !out || N <= 0 || embd <= 0 || klen <= 0) return cudaErrorInvalidValue;
    const int blockSize = 256;
    const unsigned channelBlocks = (unsigned)(((size_t)embd + blockSize - 1) / blockSize);
    // gridDim.y caps at 65535, which a channel count reaches only past 16M
    // channels, while the chunk rows that sit on gridDim.x have no such cap.
    if (channelBlocks > 65535) return cudaErrorInvalidValue;
    dim3 block(blockSize);
    dim3 grid((unsigned)N, channelBlocks);
    shortconv_depthwise_batch_kernel<<<grid, block, 0, stream>>>(
        proj, conv_w, state, out, bxAll, N, embd, klen);
    return cudaGetLastError();
}

__host__ int mantleCudaShortConvStateRotate(
    const float* state,
    const float* bxAll,
    float* newState,
    int N,
    int embd,
    int klen,
    cudaStream_t stream
) {
    if (!state || !bxAll || !newState || N <= 0 || embd <= 0 || klen <= 1) return cudaErrorInvalidValue;
    const size_t total = (size_t)(klen - 1) * embd;
    const int blockSize = 256;
    // (klen - 1) * embd passes 2^32 for a wide model, so the block count stays
    // 64-bit up to the launch, which caps gridDim.x at 2^31 - 1.
    const size_t gridSize = (total + blockSize - 1) / blockSize;
    if (gridSize > 0x7fffffffu) return cudaErrorInvalidValue;
    shortconv_state_rotate_kernel<<<(unsigned)gridSize, blockSize, 0, stream>>>(
        state, bxAll, newState, N, embd, klen);
    return cudaGetLastError();
}

} // extern "C"

