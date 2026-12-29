#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>

namespace {

template <typename BaseT>
__device__ __forceinline__ float load_base_f32(const BaseT* base_kernel, size_t idx);

template <>
__device__ __forceinline__ float load_base_f32<float>(
    const float* base_kernel,
    size_t idx
) {
    return base_kernel[idx];
}

template <>
__device__ __forceinline__ float load_base_f32<__nv_bfloat16>(
    const __nv_bfloat16* base_kernel,
    size_t idx
) {
    return __bfloat162float(base_kernel[idx]);
}

// Applies the two-tap grouped dynamic causal convolution for one stage:
//   out[t, c] = (base[stage, 0, c] + dyn[t, stage, 0, g]) * x[t, c]
//             + (base[stage, 1, c] + dyn[t, stage, 1, g]) * prev[t, c]
// where g = c / group_size and prev[0, c] = 0.0f.
// Mapping threadIdx.x across c keeps x, base_kernel, and out coalesced.
template <typename BaseT>
__global__ void grouped_dynamic_conv2_f32_kernel(
    const float* __restrict__ x,
    const BaseT* __restrict__ base_kernel,
    const float* __restrict__ dyn_w,
    float* __restrict__ out,
    int rows,
    int hidden,
    int group_size,
    int groups,
    int stage
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= rows) {
        return;
    }

    const size_t hidden_sz = static_cast<size_t>(hidden);
    const size_t groups_sz = static_cast<size_t>(groups);
    const size_t group_sz = static_cast<size_t>(group_size);
    const size_t base_off0 = static_cast<size_t>(stage) * 2 * hidden_sz;
    const size_t base_off1 = base_off0 + hidden_sz;
    const size_t dyn_base =
        (static_cast<size_t>(t) * 4 + static_cast<size_t>(stage) * 2) * groups_sz;
    const size_t row_off = static_cast<size_t>(t) * hidden_sz;
    const size_t prev_off = t > 0 ? static_cast<size_t>(t - 1) * hidden_sz : 0;

    const size_t stride = static_cast<size_t>(gridDim.y) * static_cast<size_t>(blockDim.x);
    for (size_t c = static_cast<size_t>(blockIdx.y) * static_cast<size_t>(blockDim.x)
             + static_cast<size_t>(threadIdx.x);
         c < hidden_sz;
         c += stride) {
        const size_t g = c / group_sz;
        const float base0 = load_base_f32(base_kernel, base_off0 + c);
        const float base1 = load_base_f32(base_kernel, base_off1 + c);
        const float dyn0 = dyn_w[dyn_base + g];
        const float dyn1 = dyn_w[dyn_base + groups_sz + g];
        const float cur = x[row_off + c];
        const float prev = t > 0 ? x[prev_off + c] : 0.0f;
        out[row_off + c] = (base0 + dyn0) * cur + (base1 + dyn1) * prev;
    }
}

}  // namespace

extern "C" int mantleCudaGroupedDynamicConv2F32(
    const float* x,
    const void* base_kernel,
    int base_is_bf16,
    const float* dyn_w,
    float* out,
    int rows,
    int hidden,
    int group_size,
    int stage,
    cudaStream_t stream
) {
    if (!x || !base_kernel || !dyn_w || !out) {
        return -2;
    }
    if (x == out || out == dyn_w || static_cast<const void*>(out) == base_kernel) {
        return -2;
    }
    if (rows <= 0 || hidden <= 0 || group_size <= 0 || stage < 0 || stage >= 2) {
        return -2;
    }
    if ((hidden % group_size) != 0) {
        return -2;
    }

    const int groups = hidden / group_size;
    const int block_size = 256;
    const size_t col_blocks = (static_cast<size_t>(hidden) + block_size - 1) / block_size;
    const unsigned int grid_y =
        static_cast<unsigned int>(col_blocks > 65535 ? 65535 : col_blocks);
    const dim3 grid(static_cast<unsigned int>(rows), grid_y, 1);
    const dim3 block(block_size, 1, 1);

    if (base_is_bf16 != 0) {
        grouped_dynamic_conv2_f32_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            x,
            static_cast<const __nv_bfloat16*>(base_kernel),
            dyn_w,
            out,
            rows,
            hidden,
            group_size,
            groups,
            stage
        );
    } else {
        grouped_dynamic_conv2_f32_kernel<float><<<grid, block, 0, stream>>>(
            x,
            static_cast<const float*>(base_kernel),
            dyn_w,
            out,
            rows,
            hidden,
            group_size,
            groups,
            stage
        );
    }

    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}
