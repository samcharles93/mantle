#include <cuda_runtime.h>
#include <stdint.h>
#include "pdl.h"

namespace {

template <typename Elem>
struct SmallMatArgs {
    const Elem* w0;
    const Elem* w1;
    float* y0;
    float* y1;
    int rows0;
    int rows1;
    int n_segs;
    int cols;
};

__device__ __forceinline__ float bf16_to_f32_lo(uint32_t pair) {
    return __uint_as_float((pair & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_to_f32_hi(uint32_t pair) {
    return __uint_as_float(pair & 0xFFFF0000u);
}

struct Bf16WeightPolicy {
    using Elem = uint16_t;
    static constexpr uintptr_t VEC8_ALIGN = 15u;
    static constexpr uintptr_t VEC4_ALIGN = 7u;

    __device__ __forceinline__ static float load1(const uint16_t* p) {
        return __uint_as_float(static_cast<uint32_t>(__ldg(p)) << 16);
    }

    __device__ __forceinline__ static void load4(const uint16_t* p, float (&out)[4]) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(p));
        out[0] = bf16_to_f32_lo(w2.x);
        out[1] = bf16_to_f32_hi(w2.x);
        out[2] = bf16_to_f32_lo(w2.y);
        out[3] = bf16_to_f32_hi(w2.y);
    }

    __device__ __forceinline__ static float fma8(
        const uint16_t* wrow,
        int idx,
        float4 x0,
        float4 x1,
        float acc
    ) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(wrow) + idx);
        acc = fmaf(bf16_to_f32_lo(w4.x), x0.x, acc);
        acc = fmaf(bf16_to_f32_hi(w4.x), x0.y, acc);
        acc = fmaf(bf16_to_f32_lo(w4.y), x0.z, acc);
        acc = fmaf(bf16_to_f32_hi(w4.y), x0.w, acc);
        acc = fmaf(bf16_to_f32_lo(w4.z), x1.x, acc);
        acc = fmaf(bf16_to_f32_hi(w4.z), x1.y, acc);
        acc = fmaf(bf16_to_f32_lo(w4.w), x1.z, acc);
        acc = fmaf(bf16_to_f32_hi(w4.w), x1.w, acc);
        return acc;
    }
};

struct F32WeightPolicy {
    using Elem = float;
    static constexpr uintptr_t VEC8_ALIGN = 15u;
    static constexpr uintptr_t VEC4_ALIGN = 15u;

    __device__ __forceinline__ static float load1(const float* p) {
        return __ldg(p);
    }

    __device__ __forceinline__ static void load4(const float* p, float (&out)[4]) {
        const float4 w4 = __ldg(reinterpret_cast<const float4*>(p));
        out[0] = w4.x;
        out[1] = w4.y;
        out[2] = w4.z;
        out[3] = w4.w;
    }

    __device__ __forceinline__ static float fma8(
        const float* wrow,
        int idx,
        float4 x0,
        float4 x1,
        float acc
    ) {
        const float4* w_v = reinterpret_cast<const float4*>(wrow);
        const float4 w0 = __ldg(w_v + idx * 2);
        const float4 w1 = __ldg(w_v + idx * 2 + 1);
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w0.z, x0.z, acc);
        acc = fmaf(w0.w, x0.w, acc);
        acc = fmaf(w1.x, x1.x, acc);
        acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w1.z, x1.z, acc);
        acc = fmaf(w1.w, x1.w, acc);
        return acc;
    }
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

template <typename Policy, int W>
__global__ void small_matvec_multi_f32_kernel(
    SmallMatArgs<typename Policy::Elem> args,
    const float* __restrict__ x
) {
    constexpr int ROWS_PER_BLK = (W == 1) ? 4 : 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_row = blockIdx.x * ROWS_PER_BLK + ((W == 1) ? warp : 0);

    int seg = 0;
    int local_row = global_row;
    if (args.n_segs > 1 && local_row >= args.rows0) {
        seg = 1;
        local_row -= args.rows0;
    }
    const int seg_rows = (seg == 0) ? args.rows0 : args.rows1;
    if (local_row >= seg_rows) {
        return;
    }

    const int cols = args.cols;
    const typename Policy::Elem* __restrict__ wbase = (seg == 0) ? args.w0 : args.w1;
    const typename Policy::Elem* __restrict__ wrow =
        wbase + static_cast<size_t>(local_row) * cols;
    float* __restrict__ y = (seg == 0) ? args.y0 : args.y1;

    const int t_in_row = (W == 1) ? lane : threadIdx.x;
    constexpr int STEP_THREADS = W * 32;

    MANTLE_PDL_WAIT();

    float acc = 0.0f;
    const bool vec8 = ((cols & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(wrow) & Policy::VEC8_ALIGN) == 0)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);

    if (vec8) {
        const int vec_cols = cols >> 3;
        const float4* __restrict__ x_v = reinterpret_cast<const float4*>(x);
        for (int idx = t_in_row; idx < vec_cols; idx += STEP_THREADS) {
            const float4 x0 = __ldg(x_v + idx * 2);
            const float4 x1 = __ldg(x_v + idx * 2 + 1);
            acc = Policy::fma8(wrow, idx, x0, x1, acc);
        }
    } else {
        for (int c = t_in_row; c < cols; c += STEP_THREADS) {
            acc = fmaf(Policy::load1(wrow + c), __ldg(x + c), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if constexpr (W == 1) {
        if (lane == 0) {
            y[local_row] = acc;
        }
    } else {
        __shared__ float warp_sums[W];
        if (lane == 0) {
            warp_sums[warp] = acc;
        }
        __syncthreads();
        if (warp == 0) {
            float total = (lane < W) ? warp_sums[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0) {
                y[local_row] = total;
            }
        }
    }
}

template <typename Policy>
int launch_small_matvec(
    const SmallMatArgs<typename Policy::Elem>& args,
    const float* x,
    cudaStream_t stream
) {
    int total_rows = (args.rows0 > 0) ? args.rows0 : 0;
    if (args.n_segs > 1 && args.rows1 > 0) {
        total_rows += args.rows1;
    }
    if (total_rows <= 0 || args.cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }

    cudaError_t err;
    if (args.cols >= 1024 && total_rows <= 64) {
        err = mantle_launch_pdl(
            stream,
            dim3(static_cast<unsigned>(total_rows)),
            dim3(256),
            0,
            small_matvec_multi_f32_kernel<Policy, 8>,
            args,
            x);
    } else if (args.cols >= 256 && total_rows <= 128) {
        err = mantle_launch_pdl(
            stream,
            dim3(static_cast<unsigned>(total_rows)),
            dim3(128),
            0,
            small_matvec_multi_f32_kernel<Policy, 4>,
            args,
            x);
    } else {
        const unsigned grid_x = static_cast<unsigned>((total_rows + 3) / 4);
        err = mantle_launch_pdl(
            stream,
            dim3(grid_x),
            dim3(128),
            0,
            small_matvec_multi_f32_kernel<Policy, 1>,
            args,
            x);
    }
    return static_cast<int>(err);
}

template <typename Policy, int TILE_N, int WARPS, int ROWS_PER_WARP>
__global__ void small_matmul2_f32_kernel(
    SmallMatArgs<typename Policy::Elem> args,
    const float* __restrict__ x,
    int n,
    int total_rows
) {
    constexpr int TILE_K = 128;
    constexpr int THREADS = WARPS * 32;
    constexpr int ROWS_PER_BLK = WARPS * ROWS_PER_WARP;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * ROWS_PER_BLK;
    const int n0 = blockIdx.y * TILE_N;
    if (n0 >= n) {
        return;
    }
    const int n_valid = min(TILE_N, n - n0);
    const int cols = args.cols;

    __shared__ __align__(16) float x_sh[TILE_N][TILE_K + 4];

    int seg[ROWS_PER_WARP];
    int lrow[ROWS_PER_WARP];
    const typename Policy::Elem* wptr[ROWS_PER_WARP];
    bool row_valid[ROWS_PER_WARP];
    bool w_aligned[ROWS_PER_WARP];
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int gr = m0 + warp * ROWS_PER_WARP + i;
        row_valid[i] = gr < total_rows;
        if (row_valid[i]) {
            if (args.n_segs > 1 && gr >= args.rows0) {
                seg[i] = 1;
                lrow[i] = gr - args.rows0;
            } else {
                seg[i] = 0;
                lrow[i] = gr;
            }
            const typename Policy::Elem* wbase = (seg[i] == 0) ? args.w0 : args.w1;
            wptr[i] = wbase + static_cast<size_t>(lrow[i]) * cols;
            w_aligned[i] = ((reinterpret_cast<uintptr_t>(wptr[i]) & Policy::VEC4_ALIGN) == 0);
        } else {
            seg[i] = 0;
            lrow[i] = 0;
            wptr[i] = nullptr;
            w_aligned[i] = false;
        }
    }

    float acc[ROWS_PER_WARP][TILE_N];
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
#pragma unroll
        for (int t = 0; t < TILE_N; ++t) {
            acc[i][t] = 0.0f;
        }
    }

    const bool x_vec4 = ((cols & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);

    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        if (x_vec4 && k0 + TILE_K <= cols) {
            constexpr int VEC4_COUNT = TILE_N * (TILE_K / 4);
#pragma unroll
            for (int idx = tid; idx < VEC4_COUNT; idx += THREADS) {
                const int t = idx >> 5;
                const int c4 = (idx & 31) << 2;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (t < n_valid) {
                    v = __ldg(reinterpret_cast<const float4*>(
                        x + static_cast<size_t>(n0 + t) * cols + k0 + c4));
                }
                *reinterpret_cast<float4*>(&x_sh[t][c4]) = v;
            }
        } else {
            for (int idx = tid; idx < TILE_N * TILE_K; idx += THREADS) {
                const int t = idx / TILE_K;
                const int c = idx % TILE_K;
                const int gc = k0 + c;
                x_sh[t][c] = (t < n_valid && gc < cols)
                    ? __ldg(x + static_cast<size_t>(n0 + t) * cols + gc)
                    : 0.0f;
            }
        }
        __syncthreads();

        const int c = k0 + lane * 4;
        float4 xv[TILE_N];
#pragma unroll
        for (int t = 0; t < TILE_N; ++t) {
            xv[t] = (t < n_valid)
                ? *reinterpret_cast<const float4*>(&x_sh[t][lane * 4])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

#pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; ++i) {
            if (!row_valid[i]) {
                continue;
            }
            float wvals[4];
            if (c + 3 < cols && w_aligned[i]) {
                Policy::load4(wptr[i] + c, wvals);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wvals[j] = (c + j < cols) ? Policy::load1(wptr[i] + c + j) : 0.0f;
                }
            }
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                if (t < n_valid) {
                    acc[i][t] = fmaf(wvals[0], xv[t].x, acc[i][t]);
                    acc[i][t] = fmaf(wvals[1], xv[t].y, acc[i][t]);
                    acc[i][t] = fmaf(wvals[2], xv[t].z, acc[i][t]);
                    acc[i][t] = fmaf(wvals[3], xv[t].w, acc[i][t]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        if (!row_valid[i]) continue;
        float* const y_seg = (seg[i] == 0) ? args.y0 : args.y1;
        const int r_stride = (seg[i] == 0) ? args.rows0 : args.rows1;
        const int lr = lrow[i];
#pragma unroll
        for (int t = 0; t < TILE_N; ++t) {
            if (t < n_valid) {
                const float sum = warp_reduce_sum(acc[i][t]);
                if (lane == 0) {
                    y_seg[static_cast<size_t>(n0 + t) * r_stride + lr] = sum;
                }
            }
        }
    }
}

template <typename Policy>
int launch_small_matmul2(
    const SmallMatArgs<typename Policy::Elem>& args,
    const float* x,
    int n,
    cudaStream_t stream
) {
    if (n <= 0 || args.cols <= 0 || (args.rows0 <= 0 && args.rows1 <= 0)) {
        return static_cast<int>(cudaSuccess);
    }
    const int total_rows = args.rows0 + args.rows1;
    // For prefill batches (n >= 16), cover all small-gate rows in one CTA along M
    // so the wide f32 activation matrix `x` is read from DRAM once while the
    // compact weights stay resident in L2.
    if (n >= 16 && total_rows <= 128) {
        if (total_rows > 32) {
            constexpr int TILE_N = 4;
            constexpr int WARPS = 8;
            constexpr int ROWS_PER_WARP = 8;
            constexpr int ROWS_PER_BLK = WARPS * ROWS_PER_WARP;
            dim3 grid(
                static_cast<unsigned>((total_rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK),
                static_cast<unsigned>((n + TILE_N - 1) / TILE_N));
            small_matmul2_f32_kernel<Policy, TILE_N, WARPS, ROWS_PER_WARP>
                <<<grid, WARPS * 32, 0, stream>>>(args, x, n, total_rows);
        } else {
            constexpr int TILE_N = 4;
            constexpr int WARPS = 8;
            constexpr int ROWS_PER_WARP = 4;
            constexpr int ROWS_PER_BLK = WARPS * ROWS_PER_WARP;
            dim3 grid(
                static_cast<unsigned>((total_rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK),
                static_cast<unsigned>((n + TILE_N - 1) / TILE_N));
            small_matmul2_f32_kernel<Policy, TILE_N, WARPS, ROWS_PER_WARP>
                <<<grid, WARPS * 32, 0, stream>>>(args, x, n, total_rows);
        }
    } else {
        constexpr int TILE_N = 8;
        constexpr int WARPS = 4;
        constexpr int ROWS_PER_WARP = 2;
        constexpr int ROWS_PER_BLK = WARPS * ROWS_PER_WARP;
        dim3 grid(
            static_cast<unsigned>((total_rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK),
            static_cast<unsigned>((n + TILE_N - 1) / TILE_N));
        small_matmul2_f32_kernel<Policy, TILE_N, WARPS, ROWS_PER_WARP>
            <<<grid, WARPS * 32, 0, stream>>>(args, x, n, total_rows);
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" int mantleCudaSmallBf16MatVecF32(
    const uint16_t* w,
    size_t w_elem_offset,
    const float* x,
    float* y,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    SmallMatArgs<uint16_t> args{};
    args.w0 = w + w_elem_offset;
    args.y0 = y;
    args.rows0 = rows;
    args.n_segs = 1;
    args.cols = cols;
    return launch_small_matvec<Bf16WeightPolicy>(args, x, stream);
}

extern "C" int mantleCudaSmallBf16MatVec2F32(
    const uint16_t* w0,
    float* y0,
    int rows0,
    const uint16_t* w1,
    float* y1,
    int rows1,
    const float* x,
    int cols,
    cudaStream_t stream
) {
    if ((rows0 <= 0 && rows1 <= 0) || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    SmallMatArgs<uint16_t> args{};
    args.w0 = w0;
    args.y0 = y0;
    args.rows0 = rows0;
    args.w1 = w1;
    args.y1 = y1;
    args.rows1 = rows1;
    args.n_segs = 2;
    args.cols = cols;
    return launch_small_matvec<Bf16WeightPolicy>(args, x, stream);
}

extern "C" int mantleCudaSmallBf16MatMul2F32(
    const uint16_t* w0,
    float* y0,
    int rows0,
    const uint16_t* w1,
    float* y1,
    int rows1,
    const float* x,
    int n,
    int cols,
    cudaStream_t stream
) {
    SmallMatArgs<uint16_t> args{};
    args.w0 = w0;
    args.y0 = y0;
    args.rows0 = rows0;
    args.w1 = w1;
    args.y1 = y1;
    args.rows1 = rows1;
    args.n_segs = (rows1 > 0) ? 2 : 1;
    args.cols = cols;
    return launch_small_matmul2<Bf16WeightPolicy>(args, x, n, stream);
}

extern "C" int mantleCudaSmallF32MatVec2F32(
    const float* w0,
    float* y0,
    int rows0,
    const float* w1,
    float* y1,
    int rows1,
    const float* x,
    int cols,
    cudaStream_t stream
) {
    if ((rows0 <= 0 && rows1 <= 0) || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    SmallMatArgs<float> args{};
    args.w0 = w0;
    args.y0 = y0;
    args.rows0 = rows0;
    args.w1 = w1;
    args.y1 = y1;
    args.rows1 = rows1;
    args.n_segs = 2;
    args.cols = cols;
    return launch_small_matvec<F32WeightPolicy>(args, x, stream);
}

extern "C" int mantleCudaSmallF32MatMul2F32(
    const float* w0,
    float* y0,
    int rows0,
    const float* w1,
    float* y1,
    int rows1,
    const float* x,
    int n,
    int cols,
    cudaStream_t stream
) {
    SmallMatArgs<float> args{};
    args.w0 = w0;
    args.y0 = y0;
    args.rows0 = rows0;
    args.w1 = w1;
    args.y1 = y1;
    args.rows1 = rows1;
    args.n_segs = (rows1 > 0) ? 2 : 1;
    args.cols = cols;
    return launch_small_matmul2<F32WeightPolicy>(args, x, n, stream);
}
