#include <cuda_runtime.h>
#include <stdint.h>
#include "pdl.h"

namespace {

struct SmallBf16Args {
    const uint16_t* w[2];
    float* y[2];
    int rows[2];
    int n_segs;
    int cols;
};

__device__ __forceinline__ float bf16_to_f32_lo(uint32_t pair) {
    return __uint_as_float((pair & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_to_f32_hi(uint32_t pair) {
    return __uint_as_float(pair & 0xFFFF0000u);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

template <int W>
__global__ void small_bf16_matvec_multi_f32_kernel(SmallBf16Args args, const float* __restrict__ x) {
    constexpr int ROWS_PER_BLK = (W == 1) ? 4 : 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_row = blockIdx.x * ROWS_PER_BLK + ((W == 1) ? warp : 0);

    int seg = 0;
    int local_row = global_row;
    if (args.n_segs > 1 && local_row >= args.rows[0]) {
        seg = 1;
        local_row -= args.rows[0];
    }
    if (local_row >= args.rows[seg]) {
        return;
    }

    const int cols = args.cols;
    const uint16_t* __restrict__ wrow = args.w[seg] + static_cast<size_t>(local_row) * cols;
    float* __restrict__ y = args.y[seg];

    const int t_in_row = (W == 1) ? lane : threadIdx.x;
    constexpr int STEP_THREADS = W * 32;

    MANTLE_PDL_WAIT();

    float acc = 0.0f;
    const bool vec8 = ((cols & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(wrow) & 15) == 0))
        && (((reinterpret_cast<uintptr_t>(x) & 15) == 0));

    if (vec8) {
        const int vec_cols = cols >> 3;
        const uint4* __restrict__ w_v = reinterpret_cast<const uint4*>(wrow);
        const float4* __restrict__ x_v = reinterpret_cast<const float4*>(x);
        for (int idx = t_in_row; idx < vec_cols; idx += STEP_THREADS) {
            const uint4 w4 = __ldg(w_v + idx);
            const float4 x0 = __ldg(x_v + idx * 2);
            const float4 x1 = __ldg(x_v + idx * 2 + 1);
            acc = fmaf(bf16_to_f32_lo(w4.x), x0.x, acc);
            acc = fmaf(bf16_to_f32_hi(w4.x), x0.y, acc);
            acc = fmaf(bf16_to_f32_lo(w4.y), x0.z, acc);
            acc = fmaf(bf16_to_f32_hi(w4.y), x0.w, acc);
            acc = fmaf(bf16_to_f32_lo(w4.z), x1.x, acc);
            acc = fmaf(bf16_to_f32_hi(w4.z), x1.y, acc);
            acc = fmaf(bf16_to_f32_lo(w4.w), x1.z, acc);
            acc = fmaf(bf16_to_f32_hi(w4.w), x1.w, acc);
        }
    } else {
        for (int c = t_in_row; c < cols; c += STEP_THREADS) {
            const uint16_t bits = __ldg(wrow + c);
            const float wval = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            acc = fmaf(wval, __ldg(x + c), acc);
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

int launch_small_bf16(const SmallBf16Args& args, const float* x, cudaStream_t stream) {
    int total_rows = 0;
    for (int i = 0; i < args.n_segs; ++i) {
        if (args.rows[i] > 0) {
            total_rows += args.rows[i];
        }
    }
    if (total_rows <= 0 || args.cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }

    cudaError_t err;
    if (args.cols >= 1024 && total_rows <= 512) {
        err = mantle_launch_pdl(
            stream,
            dim3(static_cast<unsigned>(total_rows)),
            dim3(256),
            0,
            small_bf16_matvec_multi_f32_kernel<8>,
            args,
            x);
    } else if (args.cols >= 256 && total_rows <= 1024) {
        err = mantle_launch_pdl(
            stream,
            dim3(static_cast<unsigned>(total_rows)),
            dim3(128),
            0,
            small_bf16_matvec_multi_f32_kernel<4>,
            args,
            x);
    } else {
        const unsigned grid_x = static_cast<unsigned>((total_rows + 3) / 4);
        err = mantle_launch_pdl(
            stream,
            dim3(grid_x),
            dim3(128),
            0,
            small_bf16_matvec_multi_f32_kernel<1>,
            args,
            x);
    }
    return static_cast<int>(err);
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
    SmallBf16Args args{};
    args.w[0] = w + w_elem_offset;
    args.y[0] = y;
    args.rows[0] = rows;
    args.n_segs = 1;
    args.cols = cols;
    return launch_small_bf16(args, x, stream);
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
    SmallBf16Args args{};
    args.w[0] = w0;
    args.y[0] = y0;
    args.rows[0] = rows0;
    args.w[1] = w1;
    args.y[1] = y1;
    args.rows[1] = rows1;
    args.n_segs = 2;
    args.cols = cols;
    return launch_small_bf16(args, x, stream);
}

template <int TILE_N, int WARPS, int ROWS_PER_WARP>
__global__ void small_bf16_matmul2_f32_kernel(
    SmallBf16Args args,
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
    const uint16_t* wptr[ROWS_PER_WARP];
    bool row_valid[ROWS_PER_WARP];
    bool w_aligned[ROWS_PER_WARP];
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int gr = m0 + warp * ROWS_PER_WARP + i;
        row_valid[i] = gr < total_rows;
        if (row_valid[i]) {
            if (args.n_segs > 1 && gr >= args.rows[0]) {
                seg[i] = 1;
                lrow[i] = gr - args.rows[0];
            } else {
                seg[i] = 0;
                lrow[i] = gr;
            }
            wptr[i] = args.w[seg[i]] + static_cast<size_t>(lrow[i]) * cols;
            w_aligned[i] = ((reinterpret_cast<uintptr_t>(wptr[i]) & 7u) == 0);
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
        float wvals[ROWS_PER_WARP][4];
#pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; ++i) {
            if (row_valid[i] && c + 3 < cols && w_aligned[i]) {
                const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(wptr[i] + c));
                wvals[i][0] = bf16_to_f32_lo(w2.x);
                wvals[i][1] = bf16_to_f32_hi(w2.x);
                wvals[i][2] = bf16_to_f32_lo(w2.y);
                wvals[i][3] = bf16_to_f32_hi(w2.y);
            } else if (row_valid[i]) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wvals[i][j] = (c + j < cols)
                        ? __uint_as_float(static_cast<uint32_t>(__ldg(wptr[i] + c + j)) << 16)
                        : 0.0f;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wvals[i][j] = 0.0f;
                }
            }
        }

#pragma unroll
        for (int t = 0; t < TILE_N; ++t) {
            if (t < n_valid) {
                const float4 xv = *reinterpret_cast<const float4*>(&x_sh[t][lane * 4]);
#pragma unroll
                for (int i = 0; i < ROWS_PER_WARP; ++i) {
                    acc[i][t] = fmaf(wvals[i][0], xv.x, acc[i][t]);
                    acc[i][t] = fmaf(wvals[i][1], xv.y, acc[i][t]);
                    acc[i][t] = fmaf(wvals[i][2], xv.z, acc[i][t]);
                    acc[i][t] = fmaf(wvals[i][3], xv.w, acc[i][t]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        if (!row_valid[i]) continue;
        float* const y_seg = args.y[seg[i]];
        const int r_stride = args.rows[seg[i]];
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
    if (n <= 0 || cols <= 0 || (rows0 <= 0 && rows1 <= 0)) {
        return static_cast<int>(cudaSuccess);
    }
    SmallBf16Args args{};
    args.w[0] = w0;
    args.y[0] = y0;
    args.rows[0] = rows0;
    args.w[1] = w1;
    args.y[1] = y1;
    args.rows[1] = rows1;
    args.n_segs = (rows1 > 0) ? 2 : 1;
    args.cols = cols;

    const int total_rows = rows0 + rows1;
    constexpr int TILE_N = 8;
    constexpr int WARPS = 4;
    constexpr int ROWS_PER_WARP = 2;
    constexpr int ROWS_PER_BLK = WARPS * ROWS_PER_WARP;
    dim3 grid(
        static_cast<unsigned>((total_rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK),
        static_cast<unsigned>((n + TILE_N - 1) / TILE_N));
    small_bf16_matmul2_f32_kernel<TILE_N, WARPS, ROWS_PER_WARP>
        <<<grid, WARPS * 32, 0, stream>>>(args, x, n, total_rows);
    return static_cast<int>(cudaGetLastError());
}
