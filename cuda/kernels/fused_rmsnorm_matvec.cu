#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "pdl.h"

extern "C" {

// Fused RMSNorm + MatVec for BF16 weights
// Computes: out = matmul(W, rmsnorm(x, weight, eps))
// Avoids writing RMSNorm output to memory
__global__ void fusedRMSNormMatVecBF16(
    float* out,              // output vector [rows]
    const __nv_bfloat16* W,  // weight matrix [rows x cols], row-major
    const float* x,          // input vector [cols]
    const float* normWeight, // RMSNorm weight [cols]
    float eps,
    int rows,
    int cols
) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    // Step 1: Compute RMS of input (shared across all threads)
    // Use shared memory for reduction. Every thread in the block takes part,
    // including the threads past `rows` in a partial final block: the reduction
    // is over `x` alone, so their partial sums are the same ones a full block
    // would contribute. Returning before the reduction would leave their
    // slots uninitialised and fold stale shared memory into the scale.
    __shared__ float shmem[256];
    float sum_sq = 0.0f;

    // Each thread computes partial sum
    MANTLE_PDL_WAIT();
    for (size_t i = threadIdx.x; i < (size_t)cols; i += blockDim.x) {
        float val = x[i];
        sum_sq += val * val;
    }

    shmem[threadIdx.x] = sum_sq;
    __syncthreads();

    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shmem[threadIdx.x] += shmem[threadIdx.x + s];
        }
        __syncthreads();
    }

    float rms_scale;
    if (threadIdx.x == 0) {
        float mean = shmem[0] / cols;
        rms_scale = rsqrtf(mean + eps);
        shmem[0] = rms_scale;
    }
    __syncthreads();
    rms_scale = shmem[0];

    // Only now is it safe to drop the threads past `rows`: every barrier has
    // been reached and the scale is identical for the whole block.
    if (row >= (size_t)rows) return;

    // Step 2: Compute dot product with normalized input (on-the-fly)
    // out[row] = sum(W[row, i] * (x[i] * rms_scale * normWeight[i]))
    float acc = 0.0f;
    const __nv_bfloat16* W_row = W + row * cols;

    for (int i = 0; i < cols; i++) {
        float x_normalized = x[i] * rms_scale * normWeight[i];
        float w_val = __bfloat162float(W_row[i]);
        acc += w_val * x_normalized;
    }

    out[row] = acc;
    MANTLE_PDL_TRIGGER();
}

// Fused RMSNorm + MatVec for F32 weights
__global__ void fusedRMSNormMatVecF32(
    float* out,
    const float* W,
    const float* x,
    const float* normWeight,
    float eps,
    int rows,
    int cols
) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    // See the BF16 kernel: the whole block must reach the reduction, or a
    // partial final block folds stale shared memory into the scale.
    __shared__ float shmem[256];
    float sum_sq = 0.0f;

    MANTLE_PDL_WAIT();
    for (size_t i = threadIdx.x; i < (size_t)cols; i += blockDim.x) {
        float val = x[i];
        sum_sq += val * val;
    }

    shmem[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shmem[threadIdx.x] += shmem[threadIdx.x + s];
        }
        __syncthreads();
    }

    float rms_scale;
    if (threadIdx.x == 0) {
        float mean = shmem[0] / cols;
        rms_scale = rsqrtf(mean + eps);
        shmem[0] = rms_scale;
    }
    __syncthreads();
    rms_scale = shmem[0];

    if (row >= (size_t)rows) return;

    float acc = 0.0f;
    const float* W_row = W + row * cols;

    for (int i = 0; i < cols; i++) {
        float x_normalized = x[i] * rms_scale * normWeight[i];
        acc += W_row[i] * x_normalized;
    }

    out[row] = acc;
    MANTLE_PDL_TRIGGER();
}

} // extern "C"

template <typename WeightT, typename Kernel>
static inline int launch_fused_rmsnorm_matvec(
    Kernel kernel,
    float* out,
    const WeightT* W,
    const float* x,
    const float* normWeight,
    float eps,
    int rows,
    int cols,
    cudaStream_t stream
) {
    int blockSize = 256;
    unsigned gridSize = (unsigned)(((size_t)rows + blockSize - 1) / blockSize);
    return static_cast<int>(mantle_launch_pdl(
        stream, gridSize, blockSize, 0, kernel,
        out, W, x, normWeight, eps, rows, cols));
}

extern "C" {

// Launch wrappers
int launchFusedRMSNormMatVecBF16(
    float* out,
    const __nv_bfloat16* W,
    const float* x,
    const float* normWeight,
    float eps,
    int rows,
    int cols,
    cudaStream_t stream
) {
    return launch_fused_rmsnorm_matvec(
        fusedRMSNormMatVecBF16, out, W, x, normWeight, eps, rows, cols, stream);
}

int launchFusedRMSNormMatVecF32(
    float* out,
    const float* W,
    const float* x,
    const float* normWeight,
    float eps,
    int rows,
    int cols,
    cudaStream_t stream
) {
    return launch_fused_rmsnorm_matvec(
        fusedRMSNormMatVecF32, out, W, x, normWeight, eps, rows, cols, stream);
}

} // extern "C"
