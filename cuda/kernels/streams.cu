#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include "mma_utils.h"
#include "pdl.h"
#include "q8_dot.h"
#include "quant_act.h"
#include "table_dot.h"

template <bool WRITE_BACK, int K, bool RHT64 = false>
__global__ void rmsnorm_grouped_reg_f32_kernel(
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
    const int k = block_idx % streams;
    const size_t x_offset = ((size_t)row * (size_t)streams + (size_t)k) * (size_t)hidden;
    const size_t w_offset = (size_t)k * (size_t)hidden;
    float* xs = x + x_offset;
    const float* ws = weight + w_offset;
    float* os = out + x_offset;
    const float* wb_row = WRITE_BACK ? (wb_out + (size_t)row * (size_t)hidden) : nullptr;

    __shared__ float shmem[8];
    __shared__ float scale;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    MANTLE_PDL_WAIT();
    const float inj_s =
        WRITE_BACK ? wb_inject[(size_t)row * (size_t)streams + (size_t)k] : 0.0f;

    float v[K];
    float sum_sq = 0.0f;
    if constexpr (RHT64) {
        // Pair each warp's elements into contiguous 64-element blocks so
        // `rht64_warp_forward` runs directly in registers after scaling.
#pragma unroll
        for (int p = 0; p < K / 2; ++p) {
            const int b64 = p * nwarps + warp;
            const int i0 = b64 * 64 + lane;
            const int i1 = i0 + 32;
            float a0 = 0.0f;
            float a1 = 0.0f;
            if (i0 < hidden) {
                a0 = xs[i0];
                if constexpr (WRITE_BACK) {
                    a0 += wb_row[i0] * inj_s;
                    xs[i0] = a0;
                }
            }
            if (i1 < hidden) {
                a1 = xs[i1];
                if constexpr (WRITE_BACK) {
                    a1 += wb_row[i1] * inj_s;
                    xs[i1] = a1;
                }
            }
            v[2 * p] = a0;
            v[2 * p + 1] = a1;
            sum_sq += a0 * a0 + a1 * a1;
        }
    } else {
#pragma unroll
        for (int j = 0; j < K; ++j) {
            const int i = tid + j * blockDim.x;
            float val = 0.0f;
            if (i < hidden) {
                val = xs[i];
                if constexpr (WRITE_BACK) {
                    val += wb_row[i] * inj_s;
                    xs[i] = val;
                }
            }
            v[j] = val;
            sum_sq += val * val;
        }
    }
    const float wsum = qd_warp_reduce_sum(sum_sq);
    if (lane == 0) shmem[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < nwarps) ? shmem[lane] : 0.0f;
        total = qd_warp_reduce_sum(total);
        if (lane == 0) {
            scale = rsqrtf(total / float(hidden) + eps);
        }
    }
    __syncthreads();

    const float sc = scale;
    if constexpr (RHT64) {
#pragma unroll
        for (int p = 0; p < K / 2; ++p) {
            const int b64 = p * nwarps + warp;
            const int i0 = b64 * 64 + lane;
            const int i1 = i0 + 32;
            float a0 = 0.0f;
            float a1 = 0.0f;
            if (i0 < hidden) {
                a0 = v[2 * p] * sc * ws[i0];
                os[i0] = a0;
            }
            if (i1 < hidden) {
                a1 = v[2 * p + 1] * sc * ws[i1];
                os[i1] = a1;
            }
            if (xq != nullptr && b64 * 64 < hidden) {
                rht64_warp_forward(a0, a1, lane);
                const int blk0 = (int)((x_offset >> 5) + (size_t)b64 * 2);
                mantle_quantize_block_32(a0, true, lane, xq, act_xs, blk0);
                mantle_quantize_block_32(a1, true, lane, xq, act_xs, blk0 + 1);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < K; ++j) {
            const int base = j * blockDim.x;
            const int i = base + tid;
            const int valid = i < hidden;
            float val = 0.0f;
            if (valid) {
                val = v[j] * sc * ws[i];
                os[i] = val;
            }
            if (xq != nullptr) {
                const int warp_base = base + (tid & ~31);
                if (warp_base < hidden) {
                    mantle_quantize_block_32(
                        val, valid, lane, xq, act_xs,
                        (int)((x_offset + (size_t)warp_base) >> 5));
                }
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

template <bool WRITE_BACK>
__global__ void rmsnorm_grouped_f32_kernel(
    float* __restrict__ out,
    float* __restrict__ x,
    const float* __restrict__ wb_out,
    const float* __restrict__ wb_inject,
    const float* __restrict__ weight,
    int8_t* __restrict__ xq,
    float* __restrict__ act_xs,
    const uint16_t* __restrict__ inject_bf16,
    float* __restrict__ partial_inj,
    float eps,
    int hidden,
    int streams,
    int n_rows) {
    const int block_idx = blockIdx.x;
    const int row = block_idx / streams;
    const int k = block_idx % streams;
    const int width = streams * hidden;
    const size_t x_offset = ((size_t)row * (size_t)streams + (size_t)k) * (size_t)hidden;
    const size_t w_offset = (size_t)k * (size_t)hidden;
    float* xs = x + x_offset;
    const float* ws = weight + w_offset;
    float* os = out + x_offset;
    const float* wb_row = WRITE_BACK ? (wb_out + (size_t)row * (size_t)hidden) : nullptr;

    __shared__ float shmem[32];
    __shared__ float scale;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    MANTLE_PDL_WAIT();
    const float inj_s =
        WRITE_BACK ? wb_inject[(size_t)row * (size_t)streams + (size_t)k] : 0.0f;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = xs[i];
        if constexpr (WRITE_BACK) {
            v += wb_row[i] * inj_s;
            xs[i] = v;
        }
        sum_sq += v * v;
    }
    const float wsum = qd_warp_reduce_sum(sum_sq);
    if (lane == 0) shmem[warp] = wsum;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float total = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) total += shmem[w];
        scale = rsqrtf(total / float(hidden) + eps);
    }
    __syncthreads();

    const bool fuse_inj = (partial_inj != nullptr) && (inject_bf16 != nullptr) && (streams <= 4);
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int base = 0; base < hidden; base += blockDim.x) {
        int i = base + tid;
        int valid = i < hidden;
        float val = 0.0f;
        if (valid) {
            val = xs[i] * scale * ws[i];
            os[i] = val;
            if (fuse_inj) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (s < streams) {
                        const uint16_t* iw =
                            inject_bf16 + static_cast<size_t>(s) * width + w_offset;
                        inj_acc[s] = fmaf(
                            __int_as_float(static_cast<int>(__ldg(iw + i)) << 16), val,
                            inj_acc[s]);
                    }
                }
            }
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
    if (fuse_inj) {
        const int nwarps = blockDim.x >> 5;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < streams) {
                const float wi = qd_warp_reduce_sum(inj_acc[s]);
                if (lane == 0) shmem[s * 8 + warp] = wi;
            }
        }
        __syncthreads();
        if (tid < streams) {
            float tot = 0.0f;
            for (int w = 0; w < nwarps; ++w) tot += shmem[tid * 8 + w];
            partial_inj[(static_cast<size_t>(k) * n_rows + row) * streams + tid] = tot;
        }
    } else if (partial_inj != nullptr && inject_bf16 != nullptr) {
        for (int s = 0; s < streams; ++s) {
            float acc = 0.0f;
            const uint16_t* iw = inject_bf16 + static_cast<size_t>(s) * width + w_offset;
            for (int i = tid; i < hidden; i += blockDim.x) {
                acc = fmaf(__int_as_float(static_cast<int>(__ldg(iw + i)) << 16), os[i], acc);
            }
            const float wi = qd_warp_reduce_sum(acc);
            if (lane == 0) shmem[warp] = wi;
            __syncthreads();
            if (tid == 0) {
                const int nwarps = blockDim.x >> 5;
                float tot = 0.0f;
                for (int w = 0; w < nwarps; ++w) tot += shmem[w];
                partial_inj[(static_cast<size_t>(k) * n_rows + row) * streams + s] = tot;
            }
            __syncthreads();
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
    const uint16_t* inject_bf16,
    float* partial_inj,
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
    if (xq && (!xs || ((streams > 1 || n_rows > 1) && (hidden % 32) != 0))) {
        return cudaErrorInvalidValue;
    }
    if ((inject_bf16 != nullptr) != (partial_inj != nullptr)) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden < 256) block = 128;
    if (hidden < 128) block = 64;
    int grid = n_rows * streams;
    if (inject_bf16 == nullptr) {
        const int per_thread = (hidden + block - 1) / block;
        if (per_thread <= 1) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(block), 0, rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 1>,
                out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
        } else if (per_thread <= 2) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(block), 0, rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 2>,
                out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
        } else if (per_thread <= 4) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(block), 0, rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 4>,
                out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
        } else if (per_thread <= 8) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(block), 0, rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 8>,
                out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
        } else if (per_thread <= 16) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(block), 0, rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 16>,
                out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
        }
    }
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid), dim3(block), 0, rmsnorm_grouped_f32_kernel<WRITE_BACK>, out, x, wb_out,
        wb_inject, weight, xq, xs, inject_bf16, partial_inj, eps, hidden, streams, n_rows));
}

inline int stream_mix_sm_count() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        int sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 0) {
            cached = sms;
        } else {
            cached = 1;
        }
    }
    return cached;
}

template <int CLUSTER_X, typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_cluster_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args) {
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CLUSTER_X;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
}

// 4-CTA Hopper cluster quantisation: each CTA owns 8 contiguous columns, so a
// 4-CTA cluster owns one 32-element block (`blk = blockIdx.x >> 2`). Matches
// `mantle_quantize_block_32` bit-for-bit using DSMEM without global scratch.
template <bool CLUSTER_QUANT>
__device__ __forceinline__ void stream_mix_cluster_quant_8(
    int col_base,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int warp,
    int lane,
    const float* s_out,
    float* s_amax) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (CLUSTER_QUANT) {
        __syncthreads();
        if (warp == 0) {
            float amax = (lane < 8) ? fabsf(s_out[lane]) : 0.0f;
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (lane == 0) *s_amax = amax;
        }
        __syncthreads();
        auto cluster = cooperative_groups::this_cluster();
        cluster.sync();
        if (warp == 0 && lane < 8) {
            const float g_amax = fmaxf(
                fmaxf(*cluster.map_shared_rank(s_amax, 0), *cluster.map_shared_rank(s_amax, 1)),
                fmaxf(*cluster.map_shared_rank(s_amax, 2), *cluster.map_shared_rank(s_amax, 3)));
            const float d = g_amax > 0.0f ? g_amax * (1.0f / 127.0f) : 0.0f;
            int quantized = 0;
            if (d > 0.0f) {
                const float scaled = s_out[lane] * (1.0f / d);
                quantized = __float2int_rn(scaled);
                quantized = max(-127, min(127, quantized));
            }
            out_xq[static_cast<size_t>(col_base) + lane] = static_cast<int8_t>(quantized);
            if (cluster.block_rank() == 0 && lane == 0) {
                out_xs[static_cast<int>(blockIdx.x) >> 2] = d;
            }
        }
        cluster.sync();
    }
#else
    (void)col_base; (void)out_xq; (void)out_xs;
    (void)warp; (void)lane; (void)s_out; (void)s_amax;
#endif
}

// 8-CTA Hopper cluster RHT-64 quantisation: each CTA owns 8 contiguous columns,
// so an 8-CTA cluster owns one 64-element RHT-64 block (`b0 = (blockIdx.x >> 3) * 2`).
// Matches `quant_decode_quantize_x_rht64_kernel` bit-for-bit via DSMEM.
__device__ __forceinline__ void stream_mix_cluster_rht64_quant_8(
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int warp,
    int lane,
    const float* s_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    if (cluster.block_rank() == 0 && warp == 0) {
        const int sub = lane >> 3;
        const int idx = lane & 7;
        const float* r0 = cluster.map_shared_rank(s_out, sub);
        const float* r1 = cluster.map_shared_rank(s_out, sub + 4);
        float v0 = r0[idx];
        float v1 = r1[idx];
        rht64_warp_forward(v0, v1, lane);
        const int b0 = (static_cast<int>(blockIdx.x) >> 3) * 2;
        mantle_quantize_block_32(v0, true, lane, out_xq, out_xs, b0);
        mantle_quantize_block_32(v1, true, lane, out_xq, out_xs, b0 + 1);
    }
    cluster.sync();
#else
    (void)out_xq; (void)out_xs; (void)warp; (void)lane; (void)s_out;
#endif
}

template <int WARPS_PER_ROW>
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
    int streams,
    int inj_blocks) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int BLOCK_WARPS = (WARPS_PER_ROW == 8) ? 8 : 4;
    constexpr int BLOCK_THREADS = BLOCK_WARPS * 32;

    if (static_cast<int>(blockIdx.x) < inj_blocks) {
        const int s = static_cast<int>(blockIdx.x);
        const uint16_t* wrow = inject_bf16 + static_cast<size_t>(s) * width;
        MANTLE_PDL_WAIT();
        float partial = 0.0f;
        if ((width & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(wrow) | reinterpret_cast<uintptr_t>(normed)) & 15u) ==
             0)) {
            const uint4* wv = reinterpret_cast<const uint4*>(wrow);
            const float4* xv = reinterpret_cast<const float4*>(normed);
            const int n8 = width >> 3;
            for (int i8 = tid; i8 < n8; i8 += BLOCK_THREADS) {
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
            for (int i = tid; i < width; i += BLOCK_THREADS) {
                float w = __int_as_float(static_cast<int>(__ldg(wrow + i)) << 16);
                partial = fmaf(w, __ldg(normed + i), partial);
            }
        }
        __shared__ float smem[BLOCK_WARPS];
        const float wsum = qd_warp_reduce_sum(partial);
        if (lane == 0) smem[warp] = wsum;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < BLOCK_WARPS; ++w) total += smem[w];
            float v = total / static_cast<float>(streams);
            inject_out[s] = 2.0f / (1.0f + expf(-v));
        }
        MANTLE_PDL_TRIGGER();
        return;
    }

    const int down_block = static_cast<int>(blockIdx.x) - inj_blocks;
    if constexpr (WARPS_PER_ROW > 1) {
        const int row = down_block;
        if (row >= rank) return;
        const int full_blocks = min(down_bpr, width >> 5);
        MANTLE_PDL_WAIT();
        float partial = qd_row_dot(
            down_q, down_s, normed_xq, normed_xs,
            static_cast<size_t>(row) * down_bpr,
            full_blocks, down_bpr, width, lane, warp, WARPS_PER_ROW);
        __shared__ float smem[WARPS_PER_ROW];
        const float wsum = qd_warp_reduce_sum(partial);
        if (lane == 0) smem[warp] = wsum;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) total += smem[w];
            const float v = total / static_cast<float>(streams);
            down_out[row] = v / (1.0f + expf(-v));
        }
    } else {
        const int row = down_block * 4 + warp;
        if (row >= rank) return;
        const int full_blocks = min(down_bpr, width >> 5);
        MANTLE_PDL_WAIT();
        float partial = qd_row_dot(
            down_q, down_s, normed_xq, normed_xs,
            static_cast<size_t>(row) * down_bpr,
            full_blocks, down_bpr, width, lane, 0, 1);
        const float total = qd_warp_reduce_sum(partial);
        if (lane == 0) {
            const float v = total / static_cast<float>(streams);
            down_out[row] = v / (1.0f + expf(-v));
        }
    }
    MANTLE_PDL_TRIGGER();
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

    MANTLE_PDL_WAIT();
    for (int b = warp; b < n_blk; b += 8) {
        float v = __ldg(low + b * 32 + lane);
        mantle_quantize_block_32(v, true, lane, s_low_q, s_low_s, b);
    }
    __syncthreads();

    if (n_blk <= 8 && streams <= 4) {
        const int b = lane & 7;
        const int s = lane >> 3;
        uint4 x0 = make_uint4(0, 0, 0, 0);
        uint4 x1 = make_uint4(0, 0, 0, 0);
        float xs = 0.0f;
        if (b < n_blk) {
            x0 = *reinterpret_cast<const uint4*>(s_low_q + b * 32);
            x1 = *reinterpret_cast<const uint4*>(s_low_q + b * 32 + 16);
            xs = s_low_s[b];
        }
        const bool active = (b < n_blk) && (s < streams);
        for (int c = warp; c < 32; c += 8) {
            const int col = col_base + c;
            float p = 0.0f;
            if (active) {
                const size_t row = static_cast<size_t>(s) * hidden + col;
                const int8_t* wptr = up_q + (row * up_bpr + b) * 32;
                const uint4 w0 = *reinterpret_cast<const uint4*>(wptr);
                const uint4 w1 = *reinterpret_cast<const uint4*>(wptr + 16);
                const float ws = __ldg(up_s + row * up_bpr + b);
                const int d = qd_dot16(w0, x0) + qd_dot16(w1, x1);
                p = (ws * xs) * static_cast<float>(d);
            }
            p += __shfl_xor_sync(0xffffffffu, p, 4);
            p += __shfl_xor_sync(0xffffffffu, p, 2);
            p += __shfl_xor_sync(0xffffffffu, p, 1);
            float g = 0.0f;
            if (b == 0 && s < streams) {
                const size_t row = static_cast<size_t>(s) * hidden + col;
                const float gate = 1.0f / (1.0f + expf(-p));
                g = gate * __ldg(normed + row);
            }
            g += __shfl_down_sync(0xffffffffu, g, 16);
            g += __shfl_down_sync(0xffffffffu, g, 8);
            if (lane == 0) {
                s_out[c] = g / static_cast<float>(streams);
            }
        }
    } else {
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

// Coalesced 16-lane/row decode kernel for rank=256, streams<=4.
// 512 threads (32 half-warps) cover all 32 output columns in one pass. For
// STREAMS == 4, swizzling the stream index by `warp` spreads accesses across
// the 512 KiB power-of-two stream stride while keeping register count <= 32.
template <int STREAMS, int COLS_PER_CTA = 32, bool CLUSTER_QUANT = false>
__global__ void __launch_bounds__(COLS_PER_CTA * 16, (COLS_PER_CTA == 32) ? 3 : 8)
stream_mix_up_reduce_quant_dp4a_256_kernel(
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
    static_assert(COLS_PER_CTA == 32 || COLS_PER_CTA == 8, "unsupported COLS_PER_CTA");
    static_assert(!CLUSTER_QUANT || COLS_PER_CTA == 8, "CLUSTER_QUANT requires COLS_PER_CTA == 8");
    constexpr int NWARPS = COLS_PER_CTA / 2;
    __shared__ alignas(16) int8_t s_low_q[256];
    __shared__ float s_low_s[8];
    __shared__ float s_out[(COLS_PER_CTA == 32) ? 32 : (CLUSTER_QUANT ? 8 : 1)];
    __shared__ float s_amax;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.x) * COLS_PER_CTA;

    MANTLE_PDL_WAIT();
#pragma unroll
    for (int lb = warp; lb < 8; lb += NWARPS) {
        mantle_quantize_block_32(__ldg(low + lb * 32 + lane), true, lane, s_low_q, s_low_s, lb);
    }
    __syncthreads();

    const int sub_lane = lane & 15;
    const int pair = lane >> 4;
    const int b = sub_lane >> 1;
    const uint4 xq4 = *reinterpret_cast<const uint4*>(s_low_q + sub_lane * 16);
    const float xsc = s_low_s[b];

    const int c = warp * 2 + pair;
    const int col = col_base + c;
    float acc = 0.0f;
    if constexpr (STREAMS == 4) {
#pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int s = (idx + warp) & 3;
            const size_t row = static_cast<size_t>(s) * hidden + col;
            const uint4 wq4 = *reinterpret_cast<const uint4*>(up_q + row * 256 + sub_lane * 16);
            const float wsc = __ldg(up_s + row * up_bpr + b);
            const int d = qd_dot16(wq4, xq4);
            float p = (wsc * xsc) * static_cast<float>(d);
            p += __shfl_xor_sync(0xffffffffu, p, 8);
            p += __shfl_xor_sync(0xffffffffu, p, 4);
            p += __shfl_xor_sync(0xffffffffu, p, 2);
            p += __shfl_xor_sync(0xffffffffu, p, 1);
            if (sub_lane == 0) {
                const float gate = 1.0f / (1.0f + expf(-p));
                acc += gate * __ldg(normed + row);
            }
        }
        if (sub_lane == 0) {
            const float out_val = acc * 0.25f;
            if constexpr (COLS_PER_CTA == 32) {
                s_out[c] = out_val;
            } else {
                mixed[col] = out_val;
                if constexpr (CLUSTER_QUANT) s_out[c] = out_val;
            }
        }
    } else {
        for (int s = 0; s < streams; ++s) {
            const size_t row = static_cast<size_t>(s) * hidden + col;
            const uint4 wq4 = *reinterpret_cast<const uint4*>(up_q + row * rank + sub_lane * 16);
            const float wsc = __ldg(up_s + row * up_bpr + b);
            const int d = qd_dot16(wq4, xq4);
            float p = (wsc * xsc) * static_cast<float>(d);
            p += __shfl_xor_sync(0xffffffffu, p, 8);
            p += __shfl_xor_sync(0xffffffffu, p, 4);
            p += __shfl_xor_sync(0xffffffffu, p, 2);
            p += __shfl_xor_sync(0xffffffffu, p, 1);
            if (sub_lane == 0) {
                const float gate = 1.0f / (1.0f + expf(-p));
                acc += gate * __ldg(normed + row);
            }
        }
        if (sub_lane == 0) {
            const float out_val = acc / static_cast<float>(streams);
            if constexpr (COLS_PER_CTA == 32) {
                s_out[c] = out_val;
            } else {
                mixed[col] = out_val;
                if constexpr (CLUSTER_QUANT) s_out[c] = out_val;
            }
        }
    }
    if constexpr (COLS_PER_CTA == 32) {
        __syncthreads();

        if (warp == 0) {
            float out_val = s_out[lane];
            mixed[col_base + lane] = out_val;
            if (out_xq != nullptr) {
                mantle_quantize_block_32(out_val, true, lane, out_xq, out_xs, blockIdx.x);
            }
        }
    } else if constexpr (CLUSTER_QUANT) {
        stream_mix_cluster_quant_8<true>(col_base, out_xq, out_xs, warp, lane, s_out, &s_amax);
    }
    MANTLE_PDL_TRIGGER();
}

// Fused RawTable decode kernel for `mixer.down` (silu(v/streams)) and optional
// same-format `mixer.inject` (2*sigmoid(v/streams)). Shares `qd_table_row_dot`
// with the level-table decode path so q8/nq4/tc2/tc3/tq all fuse in one launch.
template <typename Format, int WARPS_PER_ROW>
__global__ void stream_mix_down_inject_table_dp4a_kernel(
    float* __restrict__ down_out,
    float* __restrict__ inject_out,
    const uint8_t* __restrict__ down_q,
    const uint16_t* __restrict__ down_s,
    const uint8_t* __restrict__ inj_q,
    const uint16_t* __restrict__ inj_s,
    const int8_t* __restrict__ normed_xq,
    const float* __restrict__ normed_xs,
    int rank,
    int width,
    int down_bpr,
    int groups_per_row,
    int gshift,
    int streams,
    int inj_blocks) {
    // Load the 2 KiB trellis pair LUT before any early return so the
    // barrier inside `tc_load_smem_lut` is reached by every thread.
    __shared__ TableLutStorage<Format> s_lut;
    const auto lut = s_lut.init();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);
    const bool is_inj = bid < inj_blocks;

    QuantDecodeTableSeg seg{};
    seg.q = is_inj ? inj_q : down_q;
    seg.scales = is_inj ? inj_s : down_s;
    seg.groupsPerRow = groups_per_row;
    seg.gshift = gshift;

    if constexpr (WARPS_PER_ROW > 1) {
        const int row = is_inj ? bid : (bid - inj_blocks);
        const int max_rows = is_inj ? streams : rank;
        if (row >= max_rows) return;
        MANTLE_PDL_WAIT();
        const float partial = qd_table_row_dot<Format>(
            seg, row, normed_xq, normed_xs, down_bpr, width, lane, warp, WARPS_PER_ROW, lut);
        __shared__ float smem[WARPS_PER_ROW];
        const float wsum = qd_warp_reduce_sum(partial);
        if (lane == 0) smem[warp] = wsum;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) total += smem[w];
            const float v = total / static_cast<float>(streams);
            if (is_inj) {
                inject_out[row] = 2.0f / (1.0f + expf(-v));
            } else {
                down_out[row] = v / (1.0f + expf(-v));
            }
        }
    } else {
        const int row = is_inj ? bid : ((bid - inj_blocks) * 4 + warp);
        if (is_inj && warp != 0) return;
        if (row >= (is_inj ? streams : rank)) return;
        MANTLE_PDL_WAIT();
        const float partial = qd_table_row_dot<Format>(
            seg, row, normed_xq, normed_xs, down_bpr, width, lane, 0, 1, lut);
        const float total = qd_warp_reduce_sum(partial);
        if (lane == 0) {
            const float v = total / static_cast<float>(streams);
            if (is_inj) {
                inject_out[row] = 2.0f / (1.0f + expf(-v));
            } else {
                down_out[row] = v / (1.0f + expf(-v));
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

template <typename Format>
__device__ __forceinline__ void stream_mix_quantize_low_smem(
    const float* __restrict__ low,
    int8_t* __restrict__ s_low_q,
    float* __restrict__ s_low_s,
    int rank,
    int warp,
    int lane,
    int nwarps) {
    if constexpr (Format::kWantsRht64) {
        const int n64 = rank >> 6;
        for (int b64 = warp; b64 < n64; b64 += nwarps) {
            float v0 = __ldg(low + b64 * 64 + lane);
            float v1 = __ldg(low + b64 * 64 + 32 + lane);
            rht64_warp_forward(v0, v1, lane);
            mantle_quantize_block_32(v0, true, lane, s_low_q, s_low_s, b64 * 2);
            mantle_quantize_block_32(v1, true, lane, s_low_q, s_low_s, b64 * 2 + 1);
        }
    } else {
        const int n_blk = rank >> 5;
        for (int b = warp; b < n_blk; b += nwarps) {
            mantle_quantize_block_32(__ldg(low + b * 32 + lane), true, lane, s_low_q, s_low_s, b);
        }
    }
}

// Coalesced 16-lane/row RawTable `up + sigmoid*normed + reduce + quant` for
// `rank == 256, streams <= 4`. Applies RHT-64 in shared memory for tc2/tc3
// inputs and optionally rotates the mixed output with block-64 RHT.
template <typename Format, int STREAMS, int COLS_PER_CTA = 32, bool CLUSTER_QUANT = false,
          bool OUT_RHT64 = false>
__global__ void __launch_bounds__(COLS_PER_CTA * 16, (COLS_PER_CTA == 32) ? 3 : 8)
stream_mix_up_reduce_quant_table_dp4a_256_kernel(
    float* __restrict__ mixed,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    const float* __restrict__ low,
    const float* __restrict__ normed,
    const uint8_t* __restrict__ up_q,
    const uint16_t* __restrict__ up_s,
    int hidden,
    int up_gpr,
    int up_gshift,
    int streams) {
    static_assert(COLS_PER_CTA == 32 || COLS_PER_CTA == 8, "unsupported COLS_PER_CTA");
    static_assert(!CLUSTER_QUANT || COLS_PER_CTA == 8, "CLUSTER_QUANT requires COLS_PER_CTA == 8");
    static_assert(!OUT_RHT64 || COLS_PER_CTA == 32 || CLUSTER_QUANT,
                  "OUT_RHT64 requires COLS_PER_CTA == 32 or CLUSTER_QUANT");
    constexpr int NWARPS = COLS_PER_CTA / 2;
    constexpr int CHUNKS = (COLS_PER_CTA == 32 && OUT_RHT64) ? 2 : 1;
    __shared__ TableLutStorage<Format> s_lut;
    const auto lut = s_lut.init();
    __shared__ alignas(16) int8_t s_low_q[256];
    __shared__ float s_low_s[8];
    __shared__ float s_out[(COLS_PER_CTA == 32) ? (OUT_RHT64 ? 64 : 32) : (CLUSTER_QUANT ? 8 : 1)];
    __shared__ float s_amax;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.x) * (COLS_PER_CTA * CHUNKS);

    MANTLE_PDL_WAIT();
    stream_mix_quantize_low_smem<Format>(low, s_low_q, s_low_s, 256, warp, lane, NWARPS);
    __syncthreads();

    const int sub_lane = lane & 15;
    const int pair = lane >> 4;
    const int b = sub_lane >> 1;
    const int half = sub_lane & 1;
    const uint4 xq4 = *reinterpret_cast<const uint4*>(s_low_q + sub_lane * 16);
    const float xsc = s_low_s[b];
    const size_t row_bytes = Format::row_bytes(8);
    const int tc2_next = (lane & ~3) | ((lane + 1) & 3);
    const int base_lane = lane & ~15;

    const int s_count = (STREAMS == 4) ? 4 : streams;
#pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
        const int c = ch * COLS_PER_CTA + warp * 2 + pair;
        const int col = col_base + c;
        float acc = 0.0f;
        for (int idx = 0; idx < s_count; ++idx) {
            const int s = (STREAMS == 4) ? ((idx + warp) & 3) : idx;
            const size_t row = static_cast<size_t>(s) * hidden + col;
            const uint8_t* wrow = up_q + row * row_bytes;
            uint4 w;
            if constexpr (Format::kIsTc2) {
                const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(wrow) + sub_lane);
                const uint32_t hi = __shfl_sync(0xffffffffu, lo, tc2_next);
                w = tc2_weights16_pair(lo, hi, lut);
            } else if constexpr (Format::kWantsRht64) {
                // Coalesced half-warp load for 4 x 24-byte tc3 blocks (24 uint32 words).
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(wrow);
                const uint32_t w0 = __ldg(p32 + sub_lane);
                const uint32_t w1 = (sub_lane < 8) ? __ldg(p32 + 16 + sub_lane) : 0u;
                const int g = sub_lane >> 2;
                const int q = sub_lane & 3;
                const int idx0 = g * 6 + ((q * 3) >> 1);
                const int idx1 = idx0 + 1;
                const int idx2 = g * 6 + ((q == 1) ? 3 : 0);
                const uint32_t u0_a = __shfl_sync(0xffffffffu, w0, base_lane + (idx0 & 15));
                const uint32_t u0_b = __shfl_sync(0xffffffffu, w1, base_lane + (idx0 & 15));
                const uint32_t u0 = (idx0 < 16) ? u0_a : u0_b;
                const uint32_t u1_a = __shfl_sync(0xffffffffu, w0, base_lane + (idx1 & 15));
                const uint32_t u1_b = __shfl_sync(0xffffffffu, w1, base_lane + (idx1 & 15));
                const uint32_t u1 = (idx1 < 16) ? u1_a : u1_b;
                const uint32_t u2_a = __shfl_sync(0xffffffffu, w0, base_lane + (idx2 & 15));
                const uint32_t u2_b = __shfl_sync(0xffffffffu, w1, base_lane + (idx2 & 15));
                const uint32_t u2 = (idx2 < 16) ? u2_a : u2_b;
                const uint32_t lo = (q & 1) ? __funnelshift_r(u0, u1, 16) : u0;
                const uint32_t hi = (q & 1) ? __funnelshift_r(u1, u2, 16) : u1;
                w = tc3_weights16_pair(lo, hi, lut);
            } else {
                w = Format::half16(wrow, b, half, lut);
            }
            const float wsc = Format::scale_f32(__ldg(up_s + row * up_gpr + (b >> up_gshift)));
            float p = (wsc * xsc) * static_cast<float>(qd_dot16(w, xq4));
            p += __shfl_xor_sync(0xffffffffu, p, 8);
            p += __shfl_xor_sync(0xffffffffu, p, 4);
            p += __shfl_xor_sync(0xffffffffu, p, 2);
            p += __shfl_xor_sync(0xffffffffu, p, 1);
            if (sub_lane == 0) {
                const float gate = 1.0f / (1.0f + expf(-p));
                acc += gate * __ldg(normed + row);
            }
        }
        if (sub_lane == 0) {
            const float out_val =
                (STREAMS == 4) ? (acc * 0.25f) : (acc / static_cast<float>(streams));
            if constexpr (COLS_PER_CTA == 32) {
                s_out[c] = out_val;
            } else {
                mixed[col] = out_val;
                if constexpr (CLUSTER_QUANT) s_out[c] = out_val;
            }
        }
    }
    if constexpr (COLS_PER_CTA == 32) {
        __syncthreads();

        if (warp == 0) {
            if constexpr (OUT_RHT64) {
                float v0 = s_out[lane];
                float v1 = s_out[32 + lane];
                mixed[col_base + lane] = v0;
                mixed[col_base + 32 + lane] = v1;
                if (out_xq != nullptr) {
                    rht64_warp_forward(v0, v1, lane);
                    const int b0 = static_cast<int>(blockIdx.x) * 2;
                    mantle_quantize_block_32(v0, true, lane, out_xq, out_xs, b0);
                    mantle_quantize_block_32(v1, true, lane, out_xq, out_xs, b0 + 1);
                }
            } else {
                const float out_val = s_out[lane];
                mixed[col_base + lane] = out_val;
                if (out_xq != nullptr) {
                    mantle_quantize_block_32(out_val, true, lane, out_xq, out_xs, blockIdx.x);
                }
            }
        }
    } else if constexpr (CLUSTER_QUANT) {
        if constexpr (OUT_RHT64) {
            stream_mix_cluster_rht64_quant_8(out_xq, out_xs, warp, lane, s_out);
        } else {
            stream_mix_cluster_quant_8<true>(col_base, out_xq, out_xs, warp, lane, s_out, &s_amax);
        }
    }
    MANTLE_PDL_TRIGGER();
}

template <typename Format, bool OUT_RHT64 = false>
__global__ void stream_mix_up_reduce_quant_table_dp4a_kernel(
    float* __restrict__ mixed,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    const float* __restrict__ low,
    const float* __restrict__ normed,
    const uint8_t* __restrict__ up_q,
    const uint16_t* __restrict__ up_s,
    int hidden,
    int rank,
    int up_bpr,
    int up_gpr,
    int up_gshift,
    int streams) {
    constexpr int COLS = OUT_RHT64 ? 64 : 32;
    __shared__ TableLutStorage<Format> s_lut;
    const auto lut = s_lut.init();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.x) * COLS;

    __shared__ alignas(16) int8_t s_low_q[512];
    __shared__ float s_low_s[16];
    __shared__ float s_out[COLS];

    MANTLE_PDL_WAIT();
    stream_mix_quantize_low_smem<Format>(low, s_low_q, s_low_s, rank, warp, lane, 8);
    __syncthreads();

    const int n_halves = up_bpr * 2;
    const size_t row_bytes = Format::row_bytes(up_bpr);

    for (int c = warp; c < COLS; c += 8) {
        const int col = col_base + c;
        float acc = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const size_t row = static_cast<size_t>(s) * hidden + col;
            const uint8_t* wrow = up_q + row * row_bytes;
            float sum = 0.0f;
            if (lane < n_halves) {
                const int blk = lane >> 1;
                const int half = lane & 1;
                const uint4 x = *reinterpret_cast<const uint4*>(s_low_q + lane * 16);
                const float xsc = s_low_s[blk];
                const uint4 w = Format::half16(wrow, blk, half, lut);
                const float wsc = Format::scale_f32(
                    __ldg(up_s + row * up_gpr + (blk >> up_gshift)));
                sum = (wsc * xsc) * static_cast<float>(qd_dot16(w, x));
            }
            sum = qd_warp_reduce_sum(sum);
            if (lane == 0) {
                const float gate = 1.0f / (1.0f + expf(-sum));
                acc += gate * __ldg(normed + row);
            }
        }
        if (lane == 0) {
            s_out[c] = acc / static_cast<float>(streams);
        }
    }
    __syncthreads();

    if (warp == 0) {
        if constexpr (OUT_RHT64) {
            float v0 = s_out[lane];
            float v1 = s_out[32 + lane];
            mixed[col_base + lane] = v0;
            mixed[col_base + 32 + lane] = v1;
            if (out_xq != nullptr) {
                rht64_warp_forward(v0, v1, lane);
                const int b0 = static_cast<int>(blockIdx.x) * 2;
                mantle_quantize_block_32(v0, true, lane, out_xq, out_xs, b0);
                mantle_quantize_block_32(v1, true, lane, out_xq, out_xs, b0 + 1);
            }
        } else {
            const float out_val = s_out[lane];
            mixed[col_base + lane] = out_val;
            if (out_xq != nullptr) {
                mantle_quantize_block_32(out_val, true, lane, out_xq, out_xs, blockIdx.x);
            }
        }
    }
    MANTLE_PDL_TRIGGER();
}

// Batched prefill MMA kernels for stream_mix (sm_80+).
__device__ __forceinline__ void stream_mix_ldmatrix_x2(unsigned dst[2], const void* smemPtr) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smemPtr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(dst[0]), "=r"(dst[1])
        : "r"(addr));
}

// Shared 32xBN MMA step over KB=2 K-blocks of 32 bytes for a 2x2 warp layout (16 x BN/2 per warp).
template <int BN_W>
__device__ __forceinline__ void stream_mix_mma_step(
    float (&acc)[BN_W / 16][4],
    const int8_t (&ws)[32][64],
    const float (&wsc)[32][2],
    const int8_t (&xs)[BN_W][64],
    const float (&xss)[BN_W / 2][2][2],
    int kbValid,
    int warpM,
    int warpN,
    int lane,
    int g,
    int t) {
#if __CUDA_ARCH__ >= 800
    constexpr int NI = BN_W / 16;
    static_assert(BN_W == 16 || BN_W == 32 || BN_W == 64, "BN_W must be 16, 32, or 64");
    const float2 wsv2_0 = *reinterpret_cast<const float2*>(&wsc[warpM + g][0]);
    const float2 wsv2_1 = *reinterpret_cast<const float2*>(&wsc[warpM + g + 8][0]);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= kbValid) break;
        unsigned a[4], b[NI][2];
        const int rowA = warpM + (lane & 15);
        const int colA = j * 32 + (lane & 16);
        qb_ldmatrix_x4(a, &ws[rowA][qb_swizzle_64(rowA & 15, colA)]);
        const float wsv0 = j == 0 ? wsv2_0.x : wsv2_0.y;
        const float wsv1 = j == 0 ? wsv2_1.x : wsv2_1.y;

        const int cb = j * 32 + ((lane & 8) << 1);
        if constexpr (NI == 1) {
            const int nb = warpN + (lane & 7);
            stream_mix_ldmatrix_x2(b[0], &xs[nb][qb_swizzle_64(nb, cb)]);
        } else {
#pragma unroll
            for (int blk = 0; blk < NI / 2; ++blk) {
                const int nb = warpN + blk * 16 + ((lane >> 4) << 3) + (lane & 7);
                unsigned tmp[4];
                qb_ldmatrix_x4(tmp, &xs[nb][qb_swizzle_64(nb, cb)]);
                b[blk * 2 + 0][0] = tmp[0];
                b[blk * 2 + 0][1] = tmp[1];
                b[blk * 2 + 1][0] = tmp[2];
                b[blk * 2 + 1][1] = tmp[3];
            }
        }

#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const float2 xv =
                *reinterpret_cast<const float2*>(&xss[(warpN + ni * 8) / 2 + t][j][0]);
            int c0, c1, c2, c3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[ni][0]), "r"(b[ni][1]),
                  "r"(0));
            acc[ni][0] = fmaf(wsv0 * xv.x, static_cast<float>(c0), acc[ni][0]);
            acc[ni][1] = fmaf(wsv0 * xv.y, static_cast<float>(c1), acc[ni][1]);
            acc[ni][2] = fmaf(wsv1 * xv.x, static_cast<float>(c2), acc[ni][2]);
            acc[ni][3] = fmaf(wsv1 * xv.y, static_cast<float>(c3), acc[ni][3]);
        }
    }
#else
    (void)acc; (void)ws; (void)wsc; (void)xs; (void)xss;
    (void)kbValid; (void)warpM; (void)warpN; (void)lane; (void)g; (void)t;
#endif
}

template <int BN>
__global__ void __launch_bounds__(128) stream_mix_down_batch_mma_kernel(
    const int8_t* __restrict__ down_q,
    const float* __restrict__ down_s,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xsc,
    float* __restrict__ partials,
    int rank,
    int n,
    int width,
    int down_bpr,
    int k_split) {
#if __CUDA_ARCH__ >= 800
    constexpr int BM = 32;
    constexpr int NI = BN / 16;
    constexpr int KB = 2;
    constexpr int LDS = 64;
    constexpr int THREADS = 128;

    __shared__ __align__(16) int8_t ws[2][BM][LDS];
    __shared__ __align__(16) int8_t xs[2][BN][LDS];
    __shared__ __align__(16) float wsc[2][BM][KB];
    __shared__ __align__(16) float xss[2][BN / 2][KB][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warpM = (warp >> 1) * 16;
    const int warpN = (warp & 1) * (BN / 2);
    const int mBase = static_cast<int>(blockIdx.x) * BM;
    const int nBase = static_cast<int>(blockIdx.y) * BN;

    const int totalTiles = (down_bpr + KB - 1) / KB;
    const int tilesPerSplit = (totalTiles + k_split - 1) / k_split;
    const int ktStart = static_cast<int>(blockIdx.z) * tilesPerSplit;
    const int ktEnd = min(totalTiles, ktStart + tilesPerSplit);
    if (ktStart >= ktEnd) return;

    constexpr int X_CHUNKS = BN * (LDS / 16);
    constexpr int X_ITEMS = (X_CHUNKS + THREADS - 1) / THREADS;
    const int8_t* xg[X_ITEMS];
    unsigned xDst[X_ITEMS];
#pragma unroll
    for (int i = 0; i < X_ITEMS; ++i) {
        const int c = tid + i * THREADS;
        const int r = min(c >> 2, BN - 1);
        const int off = (c & 3) * 16;
        const int gn = min(nBase + r, n - 1);
        xg[i] = xq + static_cast<size_t>(gn) * width + off;
        xDst[i] = r * LDS + qb_swizzle_64(r, off);
    }
    const int xsRow = tid >> 1;
    const int xsJ = tid & 1;
    const int xsRowClamped = min(xsRow, BN - 1);
    const int xsGn = min(nBase + xsRowClamped, n - 1);
    const float* xsg = xsc + static_cast<size_t>(xsGn) * down_bpr + xsJ;
    const unsigned xssDst = (((xsRowClamped >> 1) * KB + xsJ) * 2 + (xsRowClamped & 1)) * 4;

    const int wRow = tid >> 2;
    const int wOff = (tid & 3) * 16;
    const int wGr = min(mBase + wRow, rank - 1);
    const int8_t* wg = down_q + static_cast<size_t>(wGr) * down_bpr * 32 + wOff;
    const unsigned wDst = wRow * LDS + qb_swizzle_64(wRow, wOff);

    const int wscRow = tid >> 1;
    const int wscJ = tid & 1;
    const int wscGr = min(mBase + wscRow, rank - 1);
    const float* wsg = down_s + static_cast<size_t>(wscGr) * down_bpr + wscJ;

    const unsigned wsBase = static_cast<unsigned>(__cvta_generic_to_shared(&ws[0][0][0]));
    const unsigned wscBase = static_cast<unsigned>(__cvta_generic_to_shared(&wsc[0][0][0]));
    const unsigned xsBase = static_cast<unsigned>(__cvta_generic_to_shared(&xs[0][0][0]));
    const unsigned xssBase = static_cast<unsigned>(__cvta_generic_to_shared(&xss[0][0][0]));

    auto loadStage = [&](int stage, int kt) {
        const int kb0 = kt * KB;
        const int kByte = kb0 * 32;
        const int kRem = width - kByte;
#pragma unroll
        for (int i = 0; i < X_ITEMS; ++i) {
            const int c = tid + i * THREADS;
            if (c < X_CHUNKS) {
                const bool v = (c & 3) * 16 < kRem;
                mma_cp_async16_s(xsBase + stage * BN * LDS + xDst[i], xg[i] + kByte, v);
            }
        }
        if (tid < BN * KB) {
            mma_cp_async4_s(xssBase + stage * BN * KB * 4 + xssDst, xsg + kb0,
                            kb0 + xsJ < down_bpr);
        }
        const bool wv = (wOff < kRem) && (mBase + wRow < rank);
        mma_cp_async16_s(wsBase + stage * BM * LDS + wDst, wg + kByte, wv);
        if (tid < 64) {
            const bool sv = (kb0 + wscJ < down_bpr) && (mBase + wscRow < rank);
            mma_cp_async4_s(wscBase + stage * BM * KB * 4 + tid * 4, wsg + kb0, sv);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[NI][4];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

    loadStage(0, ktStart);
    for (int kt = ktStart; kt < ktEnd; ++kt) {
        const int s = (kt - ktStart) & 1;
        if (kt + 1 < ktEnd) {
            loadStage(s ^ 1, kt + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const int kbValid = min(KB, down_bpr - kt * KB);
        stream_mix_mma_step<BN>(
            acc, ws[s], wsc[s], xs[s], xss[s], kbValid, warpM, warpN, lane, g, t);
        __syncthreads();
    }

    const size_t split_base = static_cast<size_t>(blockIdx.z) * n * rank;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = mBase + warpM + g + (e >> 1) * 8;
            const int nn = nBase + warpN + ni * 8 + t * 2 + (e & 1);
            if (m < rank && nn < n) {
                partials[split_base + static_cast<size_t>(nn) * rank + m] = acc[ni][e];
            }
        }
    }
#else
    (void)down_q; (void)down_s; (void)xq; (void)xsc; (void)partials;
    (void)rank; (void)n; (void)width; (void)down_bpr; (void)k_split;
    __trap();
#endif
}

__global__ void __launch_bounds__(128) stream_mix_inject_batch_bf16_kernel(
    const uint16_t* __restrict__ inject_bf16,
    const float* __restrict__ normed,
    float* __restrict__ partial_inj,
    int n,
    int width,
    int streams,
    int k_split_inj) {
    const int s = static_cast<int>(blockIdx.x);
    const int kz = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n8 = width >> 3;
    const int chunk8 = (n8 + k_split_inj - 1) / k_split_inj;
    const int i8_start = kz * chunk8;
    const int i8_end = min(n8, i8_start + chunk8);
    const int len8 = i8_end - i8_start;
    if (len8 <= 0) {
        for (int nn = tid; nn < n; nn += 128) {
            partial_inj[(static_cast<size_t>(kz) * n + nn) * streams + s] = 0.0f;
        }
        return;
    }

    const uint4* wv = reinterpret_cast<const uint4*>(inject_bf16 + static_cast<size_t>(s) * width) +
                      i8_start;

    __shared__ float s_w[1024];
    __shared__ float smem[4][16];

    const bool cache_w = len8 <= 128;
    if (cache_w && tid < len8) {
        const uint4 wb = __ldg(wv + tid);
        s_w[tid * 8 + 0] = __int_as_float(static_cast<int>(wb.x & 0xffffu) << 16);
        s_w[tid * 8 + 1] = __int_as_float(static_cast<int>(wb.x & 0xffff0000u));
        s_w[tid * 8 + 2] = __int_as_float(static_cast<int>(wb.y & 0xffffu) << 16);
        s_w[tid * 8 + 3] = __int_as_float(static_cast<int>(wb.y & 0xffff0000u));
        s_w[tid * 8 + 4] = __int_as_float(static_cast<int>(wb.z & 0xffffu) << 16);
        s_w[tid * 8 + 5] = __int_as_float(static_cast<int>(wb.z & 0xffff0000u));
        s_w[tid * 8 + 6] = __int_as_float(static_cast<int>(wb.w & 0xffffu) << 16);
        s_w[tid * 8 + 7] = __int_as_float(static_cast<int>(wb.w & 0xffff0000u));
    }
    if (cache_w) __syncthreads();

    for (int n0 = 0; n0 < n; n0 += 16) {
        const int rows_left = min(16, n - n0);
        float acc[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

        if (cache_w) {
            if (tid < len8) {
                const float4 w0 = *reinterpret_cast<const float4*>(&s_w[tid * 8]);
                const float4 w1 = *reinterpret_cast<const float4*>(&s_w[tid * 8 + 4]);
                for (int r = 0; r < rows_left; ++r) {
                    const float4* xv = reinterpret_cast<const float4*>(
                                           normed + static_cast<size_t>(n0 + r) * width) +
                                       (i8_start + tid) * 2;
                    const float4 x0 = __ldg(xv);
                    const float4 x1 = __ldg(xv + 1);
                    acc[r] = fmaf(w0.x, x0.x, acc[r]);
                    acc[r] = fmaf(w0.y, x0.y, acc[r]);
                    acc[r] = fmaf(w0.z, x0.z, acc[r]);
                    acc[r] = fmaf(w0.w, x0.w, acc[r]);
                    acc[r] = fmaf(w1.x, x1.x, acc[r]);
                    acc[r] = fmaf(w1.y, x1.y, acc[r]);
                    acc[r] = fmaf(w1.z, x1.z, acc[r]);
                    acc[r] = fmaf(w1.w, x1.w, acc[r]);
                }
            }
        } else {
            for (int i8 = tid; i8 < len8; i8 += 128) {
                const uint4 wb = __ldg(wv + i8);
                const float w0 = __int_as_float(static_cast<int>(wb.x & 0xffffu) << 16);
                const float w1 = __int_as_float(static_cast<int>(wb.x & 0xffff0000u));
                const float w2 = __int_as_float(static_cast<int>(wb.y & 0xffffu) << 16);
                const float w3 = __int_as_float(static_cast<int>(wb.y & 0xffff0000u));
                const float w4 = __int_as_float(static_cast<int>(wb.z & 0xffffu) << 16);
                const float w5 = __int_as_float(static_cast<int>(wb.z & 0xffff0000u));
                const float w6 = __int_as_float(static_cast<int>(wb.w & 0xffffu) << 16);
                const float w7 = __int_as_float(static_cast<int>(wb.w & 0xffff0000u));
                for (int r = 0; r < rows_left; ++r) {
                    const float4* xv = reinterpret_cast<const float4*>(
                                           normed + static_cast<size_t>(n0 + r) * width) +
                                       (i8_start + i8) * 2;
                    const float4 x0 = __ldg(xv);
                    const float4 x1 = __ldg(xv + 1);
                    acc[r] = fmaf(w0, x0.x, acc[r]);
                    acc[r] = fmaf(w1, x0.y, acc[r]);
                    acc[r] = fmaf(w2, x0.z, acc[r]);
                    acc[r] = fmaf(w3, x0.w, acc[r]);
                    acc[r] = fmaf(w4, x1.x, acc[r]);
                    acc[r] = fmaf(w5, x1.y, acc[r]);
                    acc[r] = fmaf(w6, x1.z, acc[r]);
                    acc[r] = fmaf(w7, x1.w, acc[r]);
                }
            }
        }
        for (int r = 0; r < rows_left; ++r) {
            const float wsum = qd_warp_reduce_sum(acc[r]);
            if (lane == 0) smem[warp][r] = wsum;
        }
        __syncthreads();
        if (tid < rows_left) {
            const float tot = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
            partial_inj[(static_cast<size_t>(kz) * n + (n0 + tid)) * streams + s] = tot;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) stream_mix_down_inject_finalize_quant_kernel(
    float* __restrict__ down_out,
    int8_t* __restrict__ low_xq,
    float* __restrict__ low_xsc,
    float* __restrict__ inject_out,
    const float* __restrict__ partial_down,
    const float* __restrict__ partial_inj,
    int rank,
    int n,
    int streams,
    int k_split,
    int k_split_inj) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_r = rank >> 5;

    for (int b = warp; b < blocks_r; b += 8) {
        const int c = b * 32 + lane;
        float sum = 0.0f;
        for (int kz = 0; kz < k_split; ++kz) {
            sum += partial_down[(static_cast<size_t>(kz) * n + row) * rank + c];
        }
        const float v = sum / static_cast<float>(streams);
        const float act = v / (1.0f + expf(-v));
        down_out[static_cast<size_t>(row) * rank + c] = act;
        mantle_quantize_block_32(
            act, true, lane, low_xq + static_cast<size_t>(row) * rank,
            low_xsc + static_cast<size_t>(row) * blocks_r, b);
    }
    if (inject_out != nullptr && tid < streams) {
        float sum = 0.0f;
        for (int kz = 0; kz < k_split_inj; ++kz) {
            sum += partial_inj[(static_cast<size_t>(kz) * n + row) * streams + tid];
        }
        const float v = sum / static_cast<float>(streams);
        inject_out[static_cast<size_t>(row) * streams + tid] = 2.0f / (1.0f + expf(-v));
    }
}

template <int BN>
__global__ void __launch_bounds__(128) stream_mix_up_reduce_batch_mma_kernel(
    float* __restrict__ out,
    const int8_t* __restrict__ up_q,
    const float* __restrict__ up_s,
    const int8_t* __restrict__ low_xq,
    const float* __restrict__ low_xsc,
    const float* __restrict__ normed,
    int hidden,
    int n,
    int rank,
    int up_bpr,
    int streams) {
#if __CUDA_ARCH__ >= 800
    constexpr int BM = 32;
    constexpr int NI = BN / 16;
    constexpr int KB = 2;
    constexpr int LDS = 64;
    constexpr int SN_PAD = 36;
    constexpr int THREADS = 128;

    __shared__ __align__(16) int8_t xs[4][BN][LDS];
    __shared__ __align__(16) float xss[4][BN / 2][KB][2];
    __shared__ __align__(16) int8_t ws[2][BM][LDS];
    __shared__ __align__(16) float wsc[2][BM][KB];
    __shared__ __align__(16) float s_norm[BN][SN_PAD];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warpM = (warp >> 1) * 16;
    const int warpN = (warp & 1) * (BN / 2);
    const int colBase = static_cast<int>(blockIdx.x) * BM;
    const int nBase = static_cast<int>(blockIdx.y) * BN;
    const int nTiles = (up_bpr + KB - 1) / KB;

    constexpr int X_CHUNKS = BN * (LDS / 16);
    constexpr int X_ITEMS = (X_CHUNKS + THREADS - 1) / THREADS;
    const int xsRow = tid >> 1;
    const int xsJ = tid & 1;
    const int xsRowClamped = min(xsRow, BN - 1);
    const int xsGn = min(nBase + xsRowClamped, n - 1);
    const unsigned xssDst = (((xsRowClamped >> 1) * KB + xsJ) * 2 + (xsRowClamped & 1)) * 4;
    const unsigned xsBase = static_cast<unsigned>(__cvta_generic_to_shared(&xs[0][0][0]));
    const unsigned xssBase = static_cast<unsigned>(__cvta_generic_to_shared(&xss[0][0][0]));

    for (int kt = 0; kt < nTiles; ++kt) {
        const int kb0 = kt * KB;
        const int kByte = kb0 * 32;
        const int kRem = rank - kByte;
#pragma unroll
        for (int i = 0; i < X_ITEMS; ++i) {
            const int c = tid + i * THREADS;
            if (c < X_CHUNKS) {
                const int r = c >> 2;
                const int off = (c & 3) * 16;
                const int gn = min(nBase + r, n - 1);
                const bool v = off < kRem;
                const int8_t* src = low_xq + static_cast<size_t>(gn) * rank + kByte + off;
                mma_cp_async16_s(xsBase + kt * BN * LDS + r * LDS + qb_swizzle_64(r, off), src, v);
            }
        }
        if (tid < BN * KB) {
            mma_cp_async4_s(
                xssBase + kt * BN * KB * 4 + xssDst,
                low_xsc + static_cast<size_t>(xsGn) * up_bpr + kb0 + xsJ, kb0 + xsJ < up_bpr);
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);

    const int wRow = tid >> 2;
    const int wOff = (tid & 3) * 16;
    const unsigned wDst = wRow * LDS + qb_swizzle_64(wRow, wOff);
    const int wscRow = tid >> 1;
    const int wscJ = tid & 1;
    const unsigned wsBase = static_cast<unsigned>(__cvta_generic_to_shared(&ws[0][0][0]));
    const unsigned wscBase = static_cast<unsigned>(__cvta_generic_to_shared(&wsc[0][0][0]));
    const unsigned snBase = static_cast<unsigned>(__cvta_generic_to_shared(&s_norm[0][0]));
    const size_t width = static_cast<size_t>(streams) * hidden;

    const int sn_c4 = tid & 7;
    const int sn_r0 = tid >> 3;

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    float mixed[NI][4];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) mixed[ni][e] = 0.0f;

    for (int s = 0; s < streams; ++s) {
        const int mBase = s * hidden + colBase;
        auto loadWStage = [&](int stage, int kt) {
            const int kb0 = kt * KB;
            const int kByte = kb0 * 32;
            const int kRem = rank - kByte;
            const int gr = min(mBase + wRow, static_cast<int>(width) - 1);
            const bool v = (wOff < kRem) && (colBase + wRow < hidden);
            mma_cp_async16_s(
                wsBase + stage * BM * LDS + wDst,
                up_q + static_cast<size_t>(gr) * up_bpr * 32 + kByte + wOff, v);
            if (tid < 64) {
                const int sgr = min(mBase + wscRow, static_cast<int>(width) - 1);
                const bool sv = (kb0 + wscJ < up_bpr) && (colBase + wscRow < hidden);
                mma_cp_async4_s(
                    wscBase + stage * BM * KB * 4 + tid * 4,
                    up_s + static_cast<size_t>(sgr) * up_bpr + kb0 + wscJ, sv);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        float acc[NI][4];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

        loadWStage(0, 0);
        for (int kt = 0; kt < nTiles; ++kt) {
            const int st = kt & 1;
            if (kt + 1 < nTiles) {
                loadWStage(st ^ 1, kt + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();

            if (kt + 1 == nTiles) {
#pragma unroll
                for (int it = 0; it < BN / 16; ++it) {
                    const int r = sn_r0 + it * 16;
                    const int gn = min(nBase + r, n - 1);
                    const bool v = (nBase + r < n) && (colBase + sn_c4 * 4 < hidden);
                    mma_cp_async16_s(
                        snBase + (r * SN_PAD + sn_c4 * 4) * 4,
                        normed + static_cast<size_t>(gn) * width + static_cast<size_t>(s) * hidden +
                            colBase + sn_c4 * 4,
                        v);
                }
                asm volatile("cp.async.commit_group;\n" ::);
            }

            const int kbValid = min(KB, up_bpr - kt * KB);
            stream_mix_mma_step<BN>(
                acc, ws[st], wsc[st], xs[kt], xss[kt], kbValid, warpM, warpN, lane, g, t);

            if (kt + 1 == nTiles) {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
        }

#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int lm = warpM + g + (e >> 1) * 8;
                const int ln = warpN + ni * 8 + t * 2 + (e & 1);
                if (colBase + lm < hidden && nBase + ln < n) {
                    const float gate = 1.0f / (1.0f + expf(-acc[ni][e]));
                    mixed[ni][e] += gate * s_norm[ln][lm];
                }
            }
        }
        __syncthreads();
    }

    const float inv_s = 1.0f / static_cast<float>(streams);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = colBase + warpM + g + (e >> 1) * 8;
            const int nn = nBase + warpN + ni * 8 + t * 2 + (e & 1);
            if (m < hidden && nn < n) {
                out[static_cast<size_t>(nn) * hidden + m] = mixed[ni][e] * inv_s;
            }
        }
    }
#else
    (void)out; (void)up_q; (void)up_s; (void)low_xq; (void)low_xsc; (void)normed;
    (void)hidden; (void)n; (void)rank; (void)up_bpr; (void)streams;
    __trap();
#endif
}

template <bool WRITE_BACK>
static int launch_rmsnorm_grouped_rht64(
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
    if (!out || !x || !weight || !xq || !xs || hidden <= 0 || (hidden & 63) != 0 ||
        streams <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    if constexpr (WRITE_BACK) {
        if (!wb_out || !wb_inject) return cudaErrorInvalidValue;
    }
    int block = 256;
    if (hidden < 512) block = 128;
    if (hidden < 256) block = 64;
    const int grid = n_rows * streams;
    const int per_thread = (hidden + block - 1) / block;
    if (per_thread <= 2) {
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(block), 0,
            rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 2, true>,
            out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
    } else if (per_thread <= 4) {
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(block), 0,
            rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 4, true>,
            out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
    } else if (per_thread <= 8) {
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(block), 0,
            rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 8, true>,
            out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
    } else if (per_thread <= 16) {
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(block), 0,
            rmsnorm_grouped_reg_f32_kernel<WRITE_BACK, 16, true>,
            out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams));
    }
    return cudaErrorNotSupported;
}

template <typename Format>
static int launch_stream_mix_down_inject_table(
    float* down_out,
    float* inject_out,
    const uint8_t* down_q,
    const uint16_t* down_s,
    const uint8_t* inj_q,
    const uint16_t* inj_s,
    const int8_t* normed_xq,
    const float* normed_xs,
    int rank,
    int width,
    int down_bpr,
    int groups_per_row,
    int gshift,
    int streams,
    cudaStream_t stream) {
    const int inj_blocks = inj_q ? streams : 0;
    const int sms = stream_mix_sm_count();
    const int down_blocks_w1 = (rank + 3) / 4;
    if (down_bpr >= 64 && down_blocks_w1 < sms * 4) {
        const int grid = inj_blocks + rank;
        if (down_bpr >= 128 && rank <= sms * 2) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(256), 0,
                stream_mix_down_inject_table_dp4a_kernel<Format, 8>,
                down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
                rank, width, down_bpr, groups_per_row, gshift, streams, inj_blocks));
        }
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(128), 0,
            stream_mix_down_inject_table_dp4a_kernel<Format, 4>,
            down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
            rank, width, down_bpr, groups_per_row, gshift, streams, inj_blocks));
    }
    const int grid = inj_blocks + down_blocks_w1;
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid), dim3(128), 0,
        stream_mix_down_inject_table_dp4a_kernel<Format, 1>,
        down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
        rank, width, down_bpr, groups_per_row, gshift, streams, inj_blocks));
}

template <typename Format>
static int launch_stream_mix_up_reduce_quant_table(
    float* mixed,
    int8_t* out_xq,
    float* out_xs,
    const float* low,
    const float* normed,
    const uint8_t* up_q,
    const uint16_t* up_s,
    int hidden,
    int rank,
    int up_bpr,
    int up_gpr,
    int up_gshift,
    int streams,
    int out_rht64,
    cudaStream_t stream) {
    if constexpr (Format::kWantsRht64) {
        if ((rank & 63) != 0) return cudaErrorInvalidValue;
    }
    const bool do_rht64 = (out_xq != nullptr) && (out_rht64 != 0);
    if (do_rht64 && (hidden % 64) != 0) return cudaErrorInvalidValue;
    const int grid = hidden / 32;
    const int sms = stream_mix_sm_count();
    if (rank == 256 && streams <= 4) {
        if (do_rht64) {
            if (mantle_device_cc_at_least<9>() && grid < sms) {
                const int grid8 = hidden / 8;
                if (streams == 4) {
                    return static_cast<int>(launch_cluster_pdl<8>(
                        stream, dim3(grid8), dim3(128), 0,
                        stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 4, 8, true, true>,
                        mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                        streams));
                }
                return static_cast<int>(launch_cluster_pdl<8>(
                    stream, dim3(grid8), dim3(128), 0,
                    stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 0, 8, true, true>,
                    mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                    streams));
            }
            const int grid64 = hidden / 64;
            if (streams == 4) {
                return static_cast<int>(mantle_launch_pdl(
                    stream, dim3(grid64), dim3(512), 0,
                    stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 4, 32, false, true>,
                    mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                    streams));
            }
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid64), dim3(512), 0,
                stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 0, 32, false, true>,
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                streams));
        }
        if (out_xq != nullptr && mantle_device_cc_at_least<9>() && grid < sms &&
            (hidden % 32) == 0) {
            const int grid8 = hidden / 8;
            if (streams == 4) {
                return static_cast<int>(launch_cluster_pdl<4>(
                    stream, dim3(grid8), dim3(128), 0,
                    stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 4, 8, true>,
                    mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                    streams));
            }
            return static_cast<int>(launch_cluster_pdl<4>(
                stream, dim3(grid8), dim3(128), 0,
                stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 0, 8, true>,
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                streams));
        }
        if (out_xq == nullptr && grid < sms && (hidden % 8) == 0) {
            const int grid8 = hidden / 8;
            if (streams == 4) {
                return static_cast<int>(mantle_launch_pdl(
                    stream, dim3(grid8), dim3(128), 0,
                    stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 4, 8>,
                    mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                    streams));
            }
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid8), dim3(128), 0,
                stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 0, 8>,
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                streams));
        }
        if (streams == 4) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(512), 0,
                stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 4, 32>,
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift,
                streams));
        }
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(512), 0,
            stream_mix_up_reduce_quant_table_dp4a_256_kernel<Format, 0, 32>,
            mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, up_gpr, up_gshift, streams));
    }
    if (do_rht64) {
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(hidden / 64), dim3(256), 0,
            stream_mix_up_reduce_quant_table_dp4a_kernel<Format, true>,
            mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, up_gpr,
            up_gshift, streams));
    }
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid), dim3(256), 0,
        stream_mix_up_reduce_quant_table_dp4a_kernel<Format, false>,
        mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, up_gpr, up_gshift,
        streams));
}

template <bool WRITE_SNAPS = false>
__global__ void causal_conv_dilated_f32_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* __restrict__ state,
    float* __restrict__ out,
    float* __restrict__ state_snaps,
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
        if constexpr (WRITE_SNAPS) {
            if (history > 0) {
                float* snap_t = state_snaps + (size_t)t * (size_t)history * (size_t)channels;
                for (int row = 0; row < history; ++row) {
                    int s = (t + 1) + row - history;
                    snap_t[(size_t)row * (size_t)channels + c] = (s < 0)
                        ? state[(size_t)(row + (t + 1)) * (size_t)channels + c]
                        : in[(size_t)s * (size_t)channels + c];
                }
            }
        }
    }
    for (int row = 0; row < history; ++row) {
        int s = n_rows + row - history;
        state[(size_t)row * (size_t)channels + c] = (s < 0)
            ? state[(size_t)(row + n_rows) * (size_t)channels + c]
            : in[(size_t)s * (size_t)channels + c];
    }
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

// One token per sequence; each row reads and updates its own state pointer.
__global__ void causal_conv_dilated_batch_ptrs_f32_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* const* __restrict__ state_ptrs,
    float* __restrict__ out,
    int channels,
    int klen,
    int dilation,
    int n_rows) {
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int t = (int)blockIdx.y;
    if (c >= (size_t)channels || t >= n_rows) return;

    const int history = (klen - 1) * dilation;
    const float* taps = weight + c * (size_t)klen;
    float* state = state_ptrs[t];
    const float* x = in + (size_t)t * (size_t)channels;
    float sum = 0.0f;
    for (int j = 0; j < klen; ++j) {
        int back = (klen - 1 - j) * dilation;
        float sample = (back == 0)
            ? x[c]
            : state[(size_t)(history - back) * (size_t)channels + c];
        sum += taps[j] * sample;
    }
    out[(size_t)t * (size_t)channels + c] = sum;
    for (int r = 0; r < history; ++r) {
        state[(size_t)r * (size_t)channels + c] = (r + 1 < history)
            ? state[(size_t)(r + 1) * (size_t)channels + c]
            : x[c];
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

__device__ __forceinline__ void copy_engram_row_f32(
    float* dst,
    const float* src,
    int head_dim) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    if ((head_dim & 3) == 0 &&
        (((uintptr_t)dst | (uintptr_t)src) & 15) == 0) {
        const int vec_dim = head_dim >> 2;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (int i = tid; i < vec_dim; i += stride) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = tid; i < head_dim; i += stride) {
            dst[i] = src[i];
        }
    }
}

// Assemble `n_rows` n-gram embedding rows from a device-resident cache and/or
// a miss staging buffer, and simultaneously insert `n_misses` newly fetched
// rows into disjoint victim slots of `cache_slots`.
//
// Caller invariant: every `miss_dest_slot[m] >= 0` is strictly disjoint from
// every hit index `gather_idx[r] >= 0` in the same launch, so blocks `0..n_rows`
// reading `cache_slots` and blocks `n_rows..n_rows+n_misses` writing
// `cache_slots` never alias.
__global__ void gather_engram_rows_f32_kernel(
    float* __restrict__ out,
    float* cache_slots,
    const float* __restrict__ miss_rows,
    const int* __restrict__ gather_idx,
    const int* __restrict__ miss_dest_slot,
    int n_rows,
    int n_misses,
    int cache_cap,
    int head_dim) {
    const int b = blockIdx.x;
    if (b < n_rows) {
        const int idx = gather_idx[b];
        const float* src = nullptr;
        if (idx >= 0) {
            if (cache_slots && idx < cache_cap) {
                src = cache_slots + (size_t)idx * (size_t)head_dim;
            }
        } else {
            const int m = -idx - 1;
            if (miss_rows && m >= 0 && m < n_misses) {
                src = miss_rows + (size_t)m * (size_t)head_dim;
            }
        }
        if (src && out) {
            copy_engram_row_f32(out + (size_t)b * (size_t)head_dim, src, head_dim);
        }
        return;
    }
    const int m = b - n_rows;
    if (m < n_misses && cache_slots && miss_rows && miss_dest_slot) {
        const int dest = miss_dest_slot[m];
        if (dest >= 0 && dest < cache_cap) {
            copy_engram_row_f32(
                cache_slots + (size_t)dest * (size_t)head_dim,
                miss_rows + (size_t)m * (size_t)head_dim,
                head_dim);
        }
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
        out, const_cast<float*>(x), nullptr, nullptr, weight, xq, xs, nullptr, nullptr, eps,
        hidden, streams, n_rows, stream);
}

int mantleCudaRMSNormGroupedQuantInjectF32(
    float* out,
    const float* x,
    const float* weight,
    int8_t* xq,
    float* xs,
    const uint16_t* inject_bf16,
    float* partial_inj,
    float eps,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    return launch_rmsnorm_grouped<false>(
        out, const_cast<float*>(x), nullptr, nullptr, weight, xq, xs, inject_bf16, partial_inj,
        eps, hidden, streams, n_rows, stream);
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
        out, x, wb_out, wb_inject, weight, xq, xs, nullptr, nullptr, eps, hidden, streams, n_rows,
        stream);
}

int mantleCudaStreamWriteBackRmsNormGroupedQuantInjectF32(
    float* out,
    float* x,
    const float* wb_out,
    const float* wb_inject,
    const float* weight,
    int8_t* xq,
    float* xs,
    const uint16_t* inject_bf16,
    float* partial_inj,
    float eps,
    int hidden,
    int streams,
    int n_rows,
    cudaStream_t stream) {
    return launch_rmsnorm_grouped<true>(
        out, x, wb_out, wb_inject, weight, xq, xs, inject_bf16, partial_inj, eps, hidden,
        streams, n_rows, stream);
}

int mantleCudaStreamRmsNormGroupedQuantRht64F32(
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
    int write_back,
    cudaStream_t stream) {
    if (write_back) {
        return launch_rmsnorm_grouped_rht64<true>(
            out, x, wb_out, wb_inject, weight, xq, xs, eps, hidden, streams, n_rows, stream);
    }
    return launch_rmsnorm_grouped_rht64<false>(
        out, x, nullptr, nullptr, weight, xq, xs, eps, hidden, streams, n_rows, stream);
}

int mantleCudaStreamMixDownInjectTableDp4aF32(
    float* down_out,
    float* inject_out,
    const uint8_t* down_q,
    const uint16_t* down_s,
    const uint8_t* inj_q,
    const uint16_t* inj_s,
    const int8_t* normed_xq,
    const float* normed_xs,
    int format,
    int group,
    int rank,
    int width,
    int down_bpr,
    int streams,
    cudaStream_t stream) {
    if (!down_out || !down_q || !down_s || !normed_xq || !normed_xs ||
        !table_group_valid(format, group) || rank <= 0 || width <= 0 || down_bpr <= 0 ||
        streams <= 0) {
        return cudaErrorInvalidValue;
    }
    if ((inj_q != nullptr) != (inj_s != nullptr) || (inj_q != nullptr) != (inject_out != nullptr)) {
        return cudaErrorInvalidValue;
    }
    const int gpr = (width + group - 1) / group;
    const int gshift = __builtin_ctz(group >> 5);
    switch (format) {
        case TABLE_Q8:
            return launch_stream_mix_down_inject_table<Q8Format>(
                down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
                rank, width, down_bpr, gpr, gshift, streams, stream);
        case TABLE_NQ4:
            return launch_stream_mix_down_inject_table<Nq4Format>(
                down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
                rank, width, down_bpr, gpr, gshift, streams, stream);
        case TABLE_TC2:
            return launch_stream_mix_down_inject_table<TcFormat<2>>(
                down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
                rank, width, down_bpr, gpr, gshift, streams, stream);
        case TABLE_TC3:
            return launch_stream_mix_down_inject_table<TcFormat<3>>(
                down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
                rank, width, down_bpr, gpr, gshift, streams, stream);
        case TABLE_TQ:
            return launch_stream_mix_down_inject_table<TqFormat>(
                down_out, inject_out, down_q, down_s, inj_q, inj_s, normed_xq, normed_xs,
                rank, width, down_bpr, gpr, gshift, streams, stream);
        default:
            return cudaErrorInvalidValue;
    }
}

int mantleCudaStreamMixUpReduceQuantTableDp4aF32(
    float* mixed,
    int8_t* out_xq,
    float* out_xs,
    const float* low,
    const float* normed,
    const uint8_t* up_q,
    const uint16_t* up_s,
    int format,
    int group,
    int hidden,
    int rank,
    int up_bpr,
    int streams,
    int out_rht64,
    cudaStream_t stream) {
    if (!mixed || !low || !normed || !up_q || !up_s || !table_group_valid(format, group) ||
        hidden <= 0 || (hidden % 32) != 0 || rank <= 0 || rank > 512 || (rank % 32) != 0 ||
        up_bpr <= 0 || streams <= 0 || streams > 8) {
        return cudaErrorInvalidValue;
    }
    if (out_xq && !out_xs) return cudaErrorInvalidValue;
    if (out_xq && out_rht64 && (hidden % 64) != 0) return cudaErrorInvalidValue;
    const int up_gpr = (rank + group - 1) / group;
    const int up_gshift = __builtin_ctz(group >> 5);
    switch (format) {
        case TABLE_Q8:
            return launch_stream_mix_up_reduce_quant_table<Q8Format>(
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, up_gpr,
                up_gshift, streams, out_rht64, stream);
        case TABLE_NQ4:
            return launch_stream_mix_up_reduce_quant_table<Nq4Format>(
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, up_gpr,
                up_gshift, streams, out_rht64, stream);
        case TABLE_TC2:
            return launch_stream_mix_up_reduce_quant_table<TcFormat<2>>(
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, up_gpr,
                up_gshift, streams, out_rht64, stream);
        case TABLE_TC3:
            return launch_stream_mix_up_reduce_quant_table<TcFormat<3>>(
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, up_gpr,
                up_gshift, streams, out_rht64, stream);
        case TABLE_TQ:
            return launch_stream_mix_up_reduce_quant_table<TqFormat>(
                mixed, out_xq, out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, up_gpr,
                up_gshift, streams, out_rht64, stream);
        default:
            return cudaErrorInvalidValue;
    }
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
    int inj_blocks = inject_bf16 ? streams : 0;
    const int sms = stream_mix_sm_count();
    const int down_blocks_w1 = (rank + 3) / 4;
    if (down_bpr >= 64 && down_blocks_w1 < sms * 4) {
        int grid = inj_blocks + rank;
        if (down_bpr >= 128 && rank <= sms * 2) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(256), 0, stream_mix_down_inject_dp4a_kernel<8>, down_out,
                inject_out, down_q, down_s, inject_bf16, normed, normed_xq, normed_xs, rank, width,
                down_bpr, streams, inj_blocks));
        }
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(128), 0, stream_mix_down_inject_dp4a_kernel<4>, down_out,
            inject_out, down_q, down_s, inject_bf16, normed, normed_xq, normed_xs, rank, width,
            down_bpr, streams, inj_blocks));
    }
    int grid = inj_blocks + down_blocks_w1;
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid), dim3(128), 0, stream_mix_down_inject_dp4a_kernel<1>, down_out,
        inject_out, down_q, down_s, inject_bf16, normed, normed_xq, normed_xs, rank, width,
        down_bpr, streams, inj_blocks));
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
    const int sms = stream_mix_sm_count();
    if (rank == 256 && streams <= 4) {
        if (out_xq != nullptr && mantle_device_cc_at_least<9>() && grid < sms &&
            (hidden % 32) == 0) {
            const int grid8 = hidden / 8;
            if (streams == 4) {
                return static_cast<int>(launch_cluster_pdl<4>(
                    stream, dim3(grid8), dim3(128), 0,
                    stream_mix_up_reduce_quant_dp4a_256_kernel<4, 8, true>, mixed, out_xq, out_xs,
                    low, normed, up_q, up_s, hidden, rank, up_bpr, streams));
            }
            return static_cast<int>(launch_cluster_pdl<4>(
                stream, dim3(grid8), dim3(128), 0,
                stream_mix_up_reduce_quant_dp4a_256_kernel<0, 8, true>, mixed, out_xq, out_xs, low,
                normed, up_q, up_s, hidden, rank, up_bpr, streams));
        }
        if (out_xq == nullptr && grid < sms && (hidden % 8) == 0) {
            const int grid8 = hidden / 8;
            if (streams == 4) {
                return static_cast<int>(mantle_launch_pdl(
                    stream, dim3(grid8), dim3(128), 0,
                    stream_mix_up_reduce_quant_dp4a_256_kernel<4, 8>, mixed, out_xq, out_xs, low,
                    normed, up_q, up_s, hidden, rank, up_bpr, streams));
            }
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid8), dim3(128), 0,
                stream_mix_up_reduce_quant_dp4a_256_kernel<0, 8>, mixed, out_xq, out_xs, low,
                normed, up_q, up_s, hidden, rank, up_bpr, streams));
        }
        if (streams == 4) {
            return static_cast<int>(mantle_launch_pdl(
                stream, dim3(grid), dim3(512), 0,
                stream_mix_up_reduce_quant_dp4a_256_kernel<4, 32>, mixed, out_xq, out_xs, low,
                normed, up_q, up_s, hidden, rank, up_bpr, streams));
        }
        return static_cast<int>(mantle_launch_pdl(
            stream, dim3(grid), dim3(512), 0,
            stream_mix_up_reduce_quant_dp4a_256_kernel<0, 32>, mixed, out_xq, out_xs, low,
            normed, up_q, up_s, hidden, rank, up_bpr, streams));
    }
    return static_cast<int>(mantle_launch_pdl(
        stream, dim3(grid), dim3(256), 0, stream_mix_up_reduce_quant_dp4a_kernel, mixed, out_xq,
        out_xs, low, normed, up_q, up_s, hidden, rank, up_bpr, streams));
}

int mantleCudaStreamMixDownInjectBatchMmaF32(
    float* down_out,
    int8_t* low_xq,
    float* low_xsc,
    float* inject_out,
    float* scratch,
    const int8_t* down_q,
    const float* down_s,
    const uint16_t* inject_bf16,
    const float* normed,
    const int8_t* normed_xq,
    const float* normed_xsc,
    int rank,
    int n,
    int width,
    int down_bpr,
    int streams,
    cudaStream_t stream) {
    if (!down_out || !low_xq || !low_xsc || !scratch || !down_q || !down_s || !normed ||
        !normed_xq || !normed_xsc || rank <= 0 || (rank % 32) != 0 || n < 2 || width <= 0 ||
        (width % 32) != 0 || down_bpr != width / 32 || streams <= 0 || streams > 8) {
        return cudaErrorInvalidValue;
    }
    if (inject_bf16 != nullptr && inject_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(down_q) | reinterpret_cast<uintptr_t>(normed_xq)) & 15u) !=
        0u) {
        return cudaErrorNotSupported;
    }

    const int m_tiles = (rank + 31) / 32;
    const int n_tiles = (n + 63) / 64;
    const int total_k_tiles = (down_bpr + 1) / 2;
    int k_split = 1;
    if (m_tiles * n_tiles <= 16 && total_k_tiles >= 8) {
        k_split = 8;
    } else if (m_tiles * n_tiles <= 64 && total_k_tiles >= 4) {
        k_split = 4;
    } else if (m_tiles * n_tiles < 32 && total_k_tiles >= 2) {
        k_split = 2;
    }
    float* partial_down = scratch;
    float* partial_inj = scratch + static_cast<size_t>(k_split) * n * rank;

    auto launch_down = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        dim3 down_grid(static_cast<unsigned>(m_tiles),
                       static_cast<unsigned>((n + BN - 1) / BN),
                       static_cast<unsigned>(k_split));
        stream_mix_down_batch_mma_kernel<BN><<<down_grid, 128, 0, stream>>>(
            down_q, down_s, normed_xq, normed_xsc, partial_down, rank, n, width, down_bpr, k_split);
    };
    if (n <= 16) {
        launch_down(std::integral_constant<int, 16>{});
    } else if (n <= 32) {
        launch_down(std::integral_constant<int, 32>{});
    } else {
        launch_down(std::integral_constant<int, 64>{});
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int k_split_inj = 1;
    if (inject_bf16 != nullptr) {
        k_split_inj = min(8, max(1, (width >> 3) / 64));
        if (k_split_inj < 1) k_split_inj = 1;
        dim3 inj_grid(static_cast<unsigned>(streams), static_cast<unsigned>(k_split_inj));
        stream_mix_inject_batch_bf16_kernel<<<inj_grid, 128, 0, stream>>>(
            inject_bf16, normed, partial_inj, n, width, streams, k_split_inj);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else if (inject_out != nullptr) {
        // Prefused partials computed in rmsnorm_grouped live in `partial_inj` across `streams`.
        k_split_inj = streams;
    }

    stream_mix_down_inject_finalize_quant_kernel<<<n, 256, 0, stream>>>(
        down_out, low_xq, low_xsc, inject_out, partial_down, partial_inj, rank, n, streams,
        k_split, k_split_inj);
    return cudaGetLastError();
}

int mantleCudaStreamMixUpReduceBatchMmaF32(
    float* out,
    const int8_t* up_q,
    const float* up_s,
    const int8_t* low_xq,
    const float* low_xsc,
    const float* normed,
    int hidden,
    int n,
    int rank,
    int up_bpr,
    int streams,
    cudaStream_t stream) {
    if (!out || !up_q || !up_s || !low_xq || !low_xsc || !normed || hidden <= 0 ||
        (hidden % 32) != 0 || n < 2 || rank <= 0 || rank > 256 || (rank % 32) != 0 ||
        up_bpr != rank / 32 || streams <= 0 || streams > 8) {
        return cudaErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(up_q) | reinterpret_cast<uintptr_t>(low_xq)) & 15u) != 0u) {
        return cudaErrorNotSupported;
    }
    auto launch_up = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        dim3 grid(static_cast<unsigned>((hidden + 31) / 32),
                  static_cast<unsigned>((n + BN - 1) / BN));
        stream_mix_up_reduce_batch_mma_kernel<BN><<<grid, 128, 0, stream>>>(
            out, up_q, up_s, low_xq, low_xsc, normed, hidden, n, rank, up_bpr, streams);
    };
    if (n <= 16) {
        launch_up(std::integral_constant<int, 16>{});
    } else if (n <= 32) {
        launch_up(std::integral_constant<int, 32>{});
    } else {
        launch_up(std::integral_constant<int, 64>{});
    }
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
    if (xq && (!xs || (n_rows != 1 && (rank & 31) != 0))) {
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
    causal_conv_dilated_f32_kernel<false><<<grid, block, 0, stream>>>(
        in, weight, state, out, nullptr, channels, klen, dilation, n_rows);
    return cudaGetLastError();
}

int mantleCudaCausalConvDilatedStepSnapsF32(
    const float* in,
    const float* weight,
    float* state,
    float* out,
    float* state_snaps,
    int channels,
    int klen,
    int dilation,
    int n_rows,
    cudaStream_t stream) {
    if (!in || !weight || !state || !out || (klen > 1 && !state_snaps)
        || channels <= 0 || klen <= 0 || dilation <= 0 || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    int grid = (channels + block - 1) / block;
    causal_conv_dilated_f32_kernel<true><<<grid, block, 0, stream>>>(
        in, weight, state, out, state_snaps, channels, klen, dilation, n_rows);
    return cudaGetLastError();
}

int mantleCudaCausalConvDilatedStepPtrsF32(
    const float* in,
    const float* weight,
    float* const* state_ptrs,
    float* out,
    int channels,
    int klen,
    int dilation,
    int n_rows,
    cudaStream_t stream) {
    if (!in || !weight || !state_ptrs || !out || channels <= 0 || klen <= 0 || dilation <= 0 ||
        n_rows <= 0 || n_rows > 65535) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    dim3 grid((channels + block - 1) / block, n_rows);
    causal_conv_dilated_batch_ptrs_f32_kernel<<<grid, block, 0, stream>>>(
        in, weight, state_ptrs, out, channels, klen, dilation, n_rows);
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

int mantleCudaGatherEngramRowsF32(
    float* out,
    float* cache_slots,
    const float* miss_rows,
    const int* gather_idx,
    const int* miss_dest_slot,
    int n_rows,
    int n_misses,
    int cache_cap,
    int head_dim,
    cudaStream_t stream) {
    if (n_rows < 0 || n_misses < 0 || cache_cap < 0 || head_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_rows > 0 && (!out || !gather_idx)) {
        return cudaErrorInvalidValue;
    }
    if (n_misses > 0 && !miss_rows) {
        return cudaErrorInvalidValue;
    }
    const int grid = n_rows + n_misses;
    if (grid == 0) {
        return cudaSuccess;
    }
    const int elems = ((head_dim & 3) == 0) ? (head_dim >> 2) : head_dim;
    int block = 32;
    while (block < elems && block < 256) {
        block <<= 1;
    }
    gather_engram_rows_f32_kernel<<<grid, block, 0, stream>>>(
        out, cache_slots, miss_rows, gather_idx, miss_dest_slot,
        n_rows, n_misses, cache_cap, head_dim);
    return cudaGetLastError();
}

} // extern "C"
