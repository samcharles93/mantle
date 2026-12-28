#include <cuda_runtime.h>

extern "C" {

// dt[i] = clamp(softplus(dt[i] + bias[i]), t_min, t_max), then if
// (t_floor > 0 && dt[i] < t_floor) dt[i] = t_floor.
// Preprocesses dt before the selective-SSM scan. Grid-stride loop tolerates
// small launch configs.
//
// softplus(x) = log1p(exp(x)) computed stably: for x > 20, softplus(x) ~= x.

__global__ void mamba_dt_softplus_clamp_f32_kernel(
    float *__restrict__ dt,
    const float *__restrict__ bias,
    int n,
    float t_min,
    float t_max,
    float t_floor) {
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)n; i += stride) {
        float v = dt[i] + bias[i];
        float sp;
        if (v > 20.0f) {
            sp = v;
        } else if (v < -20.0f) {
            sp = __expf(v);
        } else {
            sp = log1pf(__expf(v));
        }
        if (sp < t_min) sp = t_min;
        if (sp > t_max) sp = t_max;
        if (t_floor > 0.0f && sp < t_floor) sp = t_floor;
        dt[i] = sp;
    }
}

int mantleCudaMambaDtSoftplusClampF32(
    float *dt,
    const float *bias,
    int n,
    float t_min,
    float t_max,
    float t_floor,
    cudaStream_t stream) {
    if (n <= 0) {
        return cudaSuccess;
    }
    constexpr int kBlock = 256;
    size_t blocks = ((size_t)n + kBlock - 1) / kBlock;
    if (blocks > 4096) {
        blocks = 4096;
    }
    mamba_dt_softplus_clamp_f32_kernel<<<(unsigned)blocks, kBlock, 0, stream>>>(
        dt, bias, n, t_min, t_max, t_floor);
    return cudaGetLastError();
}

__global__ void scale_f32_inplace_kernel(float *__restrict__ x, int n, float scale) {
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)n; i += stride) {
        x[i] = x[i] * scale;
    }
}

int mantleCudaScaleF32InPlace(float *x, int n, float scale, cudaStream_t stream) {
    if (n <= 0 || scale == 1.0f) {
        return cudaSuccess;
    }
    constexpr int kBlock = 256;
    size_t blocks = ((size_t)n + kBlock - 1) / kBlock;
    if (blocks > 4096) {
        blocks = 4096;
    }
    scale_f32_inplace_kernel<<<(unsigned)blocks, kBlock, 0, stream>>>(x, n, scale);
    return cudaGetLastError();
}

__global__ void mamba_scale_proj_rows_f32_kernel(
    float *__restrict__ proj,
    int n_rows,
    int d_in_proj,
    int inner,
    int groups_dstate,
    float s0,
    float s1,
    float s2,
    float s3,
    float s4) {
    const size_t total = (size_t)n_rows * (size_t)d_in_proj;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    const int e0 = inner;
    const int e1 = 2 * inner;
    const int e2 = e1 + groups_dstate;
    const int e3 = e2 + groups_dstate;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int col = (int)(idx % (size_t)d_in_proj);
        float s = s4;
        if (col < e0) {
            s = s0;
        } else if (col < e1) {
            s = s1;
        } else if (col < e2) {
            s = s2;
        } else if (col < e3) {
            s = s3;
        }
        if (s != 1.0f) {
            proj[idx] *= s;
        }
    }
}

int mantleCudaMambaScaleProjRowsF32(
    float *proj,
    int n_rows,
    int d_in_proj,
    int inner,
    int groups_dstate,
    float s0,
    float s1,
    float s2,
    float s3,
    float s4,
    cudaStream_t stream) {
    if (!proj || n_rows <= 0 || d_in_proj <= 0) {
        return cudaSuccess;
    }
    if (s0 == 1.0f && s1 == 1.0f && s2 == 1.0f && s3 == 1.0f && s4 == 1.0f) {
        return cudaSuccess;
    }
    constexpr int kBlock = 256;
    const size_t total = (size_t)n_rows * (size_t)d_in_proj;
    size_t blocks = (total + kBlock - 1) / kBlock;
    if (blocks > 4096) {
        blocks = 4096;
    }
    mamba_scale_proj_rows_f32_kernel<<<(unsigned)blocks, kBlock, 0, stream>>>(
        proj, n_rows, d_in_proj, inner, groups_dstate, s0, s1, s2, s3, s4);
    return cudaGetLastError();
}

} // extern "C"
