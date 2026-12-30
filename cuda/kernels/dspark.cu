#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int DSPARK_BLOCK_THREADS = 256;
constexpr int DSPARK_WARPS = DSPARK_BLOCK_THREADS / 32;
constexpr int DSPARK_ARGMAX_MAX_BLOCKS = 64;
constexpr int DSPARK_MULTIBLOCK_THRESHOLD = 4096;

__device__ __forceinline__ double dspark_sigmoid_f64(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    }
    const double e = exp(z);
    return e / (1.0 + e);
}

__global__ void dspark_confidence_logit_f32_kernel(
    const float* __restrict__ conf_w,
    float conf_b,
    const float* __restrict__ normed_h,
    const float* __restrict__ markov,
    int hidden,
    int rank,
    float* __restrict__ out_conf
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total = hidden + rank;

    double sum = 0.0;
    for (int i = tid; i < total; i += DSPARK_BLOCK_THREADS) {
        const double x = static_cast<double>(
            (i < hidden) ? normed_h[i] : markov[i - hidden]
        );
        sum += static_cast<double>(conf_w[i]) * x;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }

    __shared__ double warp_sums[DSPARK_WARPS];
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        double total_sum = (lane < DSPARK_WARPS) ? warp_sums[lane] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total_sum += __shfl_down_sync(0xffffffffu, total_sum, off);
        }
        if (lane == 0) {
            const double z = total_sum + static_cast<double>(conf_b);
            out_conf[0] = static_cast<float>(dspark_sigmoid_f64(z));
        }
    }
}

struct ArgmaxStats {
    float best_v;
    int best_i;
    float second_v;
    double sum_exp;
};

template <bool NEED_MARGIN, bool NEED_PROB>
__device__ __forceinline__ void update_argmax_stats(ArgmaxStats& st, float v, int i) {
    if (st.best_i < 0) {
        st.best_v = v;
        st.best_i = i;
        if constexpr (NEED_MARGIN) {
            st.second_v = -INFINITY;
        }
        if constexpr (NEED_PROB) {
            st.sum_exp = 1.0;
        }
    } else if (v > st.best_v || (v == st.best_v && i < st.best_i)) {
        if constexpr (NEED_PROB) {
            const double scale = (st.best_v == v)
                ? 1.0
                : exp(static_cast<double>(st.best_v) - static_cast<double>(v));
            st.sum_exp = st.sum_exp * scale + 1.0;
        }
        if constexpr (NEED_MARGIN) {
            st.second_v = st.best_v;
        }
        st.best_v = v;
        st.best_i = i;
    } else {
        if constexpr (NEED_MARGIN) {
            if (v > st.second_v) {
                st.second_v = v;
            }
        }
        if constexpr (NEED_PROB) {
            const double term = (v == st.best_v)
                ? 1.0
                : exp(static_cast<double>(v) - static_cast<double>(st.best_v));
            st.sum_exp += term;
        }
    }
}

template <bool NEED_MARGIN, bool NEED_PROB>
__device__ __forceinline__ ArgmaxStats merge_argmax_stats(ArgmaxStats a, ArgmaxStats b) {
    if (a.best_i < 0) {
        return b;
    }
    if (b.best_i < 0) {
        return a;
    }
    const bool a_wins = (a.best_v > b.best_v) || (a.best_v == b.best_v && a.best_i < b.best_i);
    ArgmaxStats hi = a_wins ? a : b;
    ArgmaxStats lo = a_wins ? b : a;
    if constexpr (NEED_MARGIN) {
        hi.second_v = fmaxf(hi.second_v, lo.best_v);
    }
    if constexpr (NEED_PROB) {
        // Guard equal values so (-inf) - (-inf) never produces NaN.
        const double scale = (lo.best_v == hi.best_v)
            ? 1.0
            : exp(static_cast<double>(lo.best_v) - static_cast<double>(hi.best_v));
        hi.sum_exp = hi.sum_exp + lo.sum_exp * scale;
    }
    return hi;
}

template <bool NEED_MARGIN, bool NEED_PROB>
__device__ __forceinline__ ArgmaxStats block_reduce_argmax_stats(ArgmaxStats st) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ArgmaxStats other;
        other.best_v = __shfl_down_sync(0xffffffffu, st.best_v, off);
        other.best_i = __shfl_down_sync(0xffffffffu, st.best_i, off);
        other.second_v = NEED_MARGIN ? __shfl_down_sync(0xffffffffu, st.second_v, off) : -INFINITY;
        other.sum_exp = NEED_PROB ? __shfl_down_sync(0xffffffffu, st.sum_exp, off) : 0.0;
        st = merge_argmax_stats<NEED_MARGIN, NEED_PROB>(st, other);
    }

    __shared__ float s_best_v[DSPARK_WARPS];
    __shared__ int s_best_i[DSPARK_WARPS];
    __shared__ float s_second_v[DSPARK_WARPS];
    __shared__ double s_sum_exp[DSPARK_WARPS];

    if (lane == 0) {
        s_best_v[warp] = st.best_v;
        s_best_i[warp] = st.best_i;
        if constexpr (NEED_MARGIN) {
            s_second_v[warp] = st.second_v;
        }
        if constexpr (NEED_PROB) {
            s_sum_exp[warp] = st.sum_exp;
        }
    }
    __syncthreads();

    ArgmaxStats wst{-FLT_MAX, -1, -INFINITY, 0.0};
    if (warp == 0) {
        if (lane < warps) {
            wst.best_v = s_best_v[lane];
            wst.best_i = s_best_i[lane];
            if constexpr (NEED_MARGIN) {
                wst.second_v = s_second_v[lane];
            }
            if constexpr (NEED_PROB) {
                wst.sum_exp = s_sum_exp[lane];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ArgmaxStats other;
            other.best_v = __shfl_down_sync(0xffffffffu, wst.best_v, off);
            other.best_i = __shfl_down_sync(0xffffffffu, wst.best_i, off);
            other.second_v =
                NEED_MARGIN ? __shfl_down_sync(0xffffffffu, wst.second_v, off) : -INFINITY;
            other.sum_exp = NEED_PROB ? __shfl_down_sync(0xffffffffu, wst.sum_exp, off) : 0.0;
            wst = merge_argmax_stats<NEED_MARGIN, NEED_PROB>(wst, other);
        }
    }
    return wst;
}

template <bool NEED_MARGIN, bool NEED_PROB>
__device__ __forceinline__ void write_argmax_stats(
    const ArgmaxStats& wst,
    int* __restrict__ out_idx,
    float* __restrict__ out_margin,
    float* __restrict__ out_prob
) {
    out_idx[0] = wst.best_i;
    if constexpr (NEED_MARGIN) {
        out_margin[0] = isfinite(wst.second_v) ? (wst.best_v - wst.second_v) : 0.0f;
    }
    if constexpr (NEED_PROB) {
        out_prob[0] = (wst.sum_exp > 0.0) ? static_cast<float>(1.0 / wst.sum_exp) : 0.0f;
    }
}

template <bool NEED_MARGIN, bool NEED_PROB>
__global__ void dspark_add_bias_argmax_stats_partial_f32_kernel(
    float* __restrict__ logits,
    const float* __restrict__ bias,
    int n,
    float* __restrict__ partial_v,
    int* __restrict__ partial_i,
    float* __restrict__ partial_second,
    double* __restrict__ partial_sum,
    int single_block_finalize,
    int* __restrict__ out_idx,
    float* __restrict__ out_margin,
    float* __restrict__ out_prob
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

    ArgmaxStats st{-FLT_MAX, -1, -INFINITY, 0.0};
    const bool aligned = ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);
    if (aligned) {
        const int n4 = n >> 2;
        float4* logits4 = reinterpret_cast<float4*>(logits);
        const float4* bias4 = reinterpret_cast<const float4*>(bias);
        for (int i4 = gtid; i4 < n4; i4 += gstride) {
            float4 lv = logits4[i4];
            const float4 bv = bias4[i4];
            lv.x += bv.x;
            lv.y += bv.y;
            lv.z += bv.z;
            lv.w += bv.w;
            logits4[i4] = lv;
            const int base = i4 << 2;
            update_argmax_stats<NEED_MARGIN, NEED_PROB>(st, lv.x, base + 0);
            update_argmax_stats<NEED_MARGIN, NEED_PROB>(st, lv.y, base + 1);
            update_argmax_stats<NEED_MARGIN, NEED_PROB>(st, lv.z, base + 2);
            update_argmax_stats<NEED_MARGIN, NEED_PROB>(st, lv.w, base + 3);
        }
        const int tail_start = n4 << 2;
        for (int i = tail_start + gtid; i < n; i += gstride) {
            const float v = logits[i] + bias[i];
            logits[i] = v;
            update_argmax_stats<NEED_MARGIN, NEED_PROB>(st, v, i);
        }
    } else {
        for (int i = gtid; i < n; i += gstride) {
            const float v = logits[i] + bias[i];
            logits[i] = v;
            update_argmax_stats<NEED_MARGIN, NEED_PROB>(st, v, i);
        }
    }

    const ArgmaxStats wst = block_reduce_argmax_stats<NEED_MARGIN, NEED_PROB>(st);
    if (tid == 0) {
        if (single_block_finalize) {
            write_argmax_stats<NEED_MARGIN, NEED_PROB>(wst, out_idx, out_margin, out_prob);
        } else {
            partial_v[blockIdx.x] = wst.best_v;
            partial_i[blockIdx.x] = wst.best_i;
            if constexpr (NEED_MARGIN) {
                partial_second[blockIdx.x] = wst.second_v;
            }
            if constexpr (NEED_PROB) {
                partial_sum[blockIdx.x] = wst.sum_exp;
            }
        }
    }
}

template <bool NEED_MARGIN, bool NEED_PROB>
__global__ void dspark_finalize_argmax_stats_f32_kernel(
    const float* __restrict__ partial_v,
    const int* __restrict__ partial_i,
    const float* __restrict__ partial_second,
    const double* __restrict__ partial_sum,
    int blocks,
    int* __restrict__ out_idx,
    float* __restrict__ out_margin,
    float* __restrict__ out_prob
) {
    const int tid = static_cast<int>(threadIdx.x);
    ArgmaxStats st{-FLT_MAX, -1, -INFINITY, 0.0};
    if (tid < blocks) {
        st.best_v = partial_v[tid];
        st.best_i = partial_i[tid];
        if constexpr (NEED_MARGIN) {
            st.second_v = partial_second[tid];
        }
        if constexpr (NEED_PROB) {
            st.sum_exp = partial_sum[tid];
        }
    }
    const ArgmaxStats wst = block_reduce_argmax_stats<NEED_MARGIN, NEED_PROB>(st);
    if (tid == 0) {
        write_argmax_stats<NEED_MARGIN, NEED_PROB>(wst, out_idx, out_margin, out_prob);
    }
}

template <bool NEED_MARGIN, bool NEED_PROB>
int launch_add_bias_argmax_stats(
    float* logits,
    const float* bias,
    int n,
    float* partial_v,
    int* partial_i,
    float* partial_second,
    double* partial_sum,
    int* out_idx,
    float* out_margin,
    float* out_prob,
    cudaStream_t stream
) {
    const bool use_multiblock =
        n > DSPARK_MULTIBLOCK_THRESHOLD && partial_v != nullptr && partial_i != nullptr
        && (!NEED_MARGIN || partial_second != nullptr) && (!NEED_PROB || partial_sum != nullptr);
    if (!use_multiblock) {
        dspark_add_bias_argmax_stats_partial_f32_kernel<NEED_MARGIN, NEED_PROB>
            <<<1, DSPARK_BLOCK_THREADS, 0, stream>>>(
                logits, bias, n, nullptr, nullptr, nullptr, nullptr, 1, out_idx, out_margin,
                out_prob
            );
        return static_cast<int>(cudaGetLastError());
    }
    int blocks = (n + DSPARK_BLOCK_THREADS * 4 - 1) / (DSPARK_BLOCK_THREADS * 4);
    if (blocks > DSPARK_ARGMAX_MAX_BLOCKS) {
        blocks = DSPARK_ARGMAX_MAX_BLOCKS;
    }
    if (blocks < 2) {
        blocks = 2;
    }
    dspark_add_bias_argmax_stats_partial_f32_kernel<NEED_MARGIN, NEED_PROB>
        <<<static_cast<unsigned>(blocks), DSPARK_BLOCK_THREADS, 0, stream>>>(
            logits, bias, n, partial_v, partial_i, partial_second, partial_sum, 0, out_idx,
            out_margin, out_prob
        );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    dspark_finalize_argmax_stats_f32_kernel<NEED_MARGIN, NEED_PROB>
        <<<1, DSPARK_ARGMAX_MAX_BLOCKS, 0, stream>>>(
            partial_v, partial_i, partial_second, partial_sum, blocks, out_idx, out_margin,
            out_prob
        );
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" {

int mantleCudaDsparkConfidenceLogitF32(
    const float* conf_w,
    float conf_b,
    const float* normed_h,
    const float* markov,
    int hidden,
    int rank,
    float* out_conf,
    cudaStream_t stream
) {
    if (!conf_w || !normed_h || !markov || !out_conf || hidden <= 0 || rank < 0) {
        return cudaErrorInvalidValue;
    }
    dspark_confidence_logit_f32_kernel<<<1, DSPARK_BLOCK_THREADS, 0, stream>>>(
        conf_w, conf_b, normed_h, markov, hidden, rank, out_conf
    );
    return static_cast<int>(cudaGetLastError());
}

int mantleCudaDsparkAddBiasArgmaxStatsF32(
    float* logits,
    const float* bias,
    int n,
    int need_margin,
    int need_prob,
    float* partial_v,
    int* partial_i,
    float* partial_second,
    double* partial_sum,
    int* out_idx,
    float* out_margin,
    float* out_prob,
    cudaStream_t stream
) {
    if (!logits || !bias || !out_idx || n <= 0) {
        return cudaErrorInvalidValue;
    }
    if ((need_margin && !out_margin) || (need_prob && !out_prob)) {
        return cudaErrorInvalidValue;
    }
    if (!need_margin && !need_prob) {
        return launch_add_bias_argmax_stats<false, false>(
            logits, bias, n, partial_v, partial_i, partial_second, partial_sum, out_idx,
            out_margin, out_prob, stream
        );
    }
    if (need_margin && !need_prob) {
        return launch_add_bias_argmax_stats<true, false>(
            logits, bias, n, partial_v, partial_i, partial_second, partial_sum, out_idx,
            out_margin, out_prob, stream
        );
    }
    if (!need_margin && need_prob) {
        return launch_add_bias_argmax_stats<false, true>(
            logits, bias, n, partial_v, partial_i, partial_second, partial_sum, out_idx,
            out_margin, out_prob, stream
        );
    }
    return launch_add_bias_argmax_stats<true, true>(
        logits, bias, n, partial_v, partial_i, partial_second, partial_sum, out_idx, out_margin,
        out_prob, stream
    );
}

} // extern "C"
