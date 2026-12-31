#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "pdl.h"
#include "quant_act.h"
#include "rope.h"

// Decode-time elementwise kernels that replace short launch chains. Each
// reproduces the arithmetic of the kernels it replaces, one expression per
// original rounding step, so a fused launch matches the unfused sequence to
// within the reduction order of its norms.

#define DF_WARP 32
#define DF_QBLOCK 32

// Sum of `v` over the block, returned to every thread, with the pairwise tree
// the standalone RMSNorm kernels use, so a fused norm reproduces their result
// bit for bit (a different order moves BF16-rounded activations across a
// rounding boundary). `shmem` holds one float per thread, at most 256, and must
// not be reused by another call.
__device__ __forceinline__ float df_block_sum(float v, float *shmem) {
  const int tid = threadIdx.x;
  shmem[tid] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s >= DF_WARP; s >>= 1) {
    if (tid < s)
      shmem[tid] += shmem[tid + s];
    __syncthreads();
  }
  // The last five levels pair lane l with lane l + s inside one warp, which
  // is what a shuffle down does, without a barrier per level. Every warp
  // repeats it so each thread has the total.
  float total = shmem[tid & (DF_WARP - 1)];
#pragma unroll
  for (int s = DF_WARP / 2; s > 0; s >>= 1)
    total += __shfl_down_sync(0xffffffffu, total, s);
  return __shfl_sync(0xffffffffu, total, 0);
}

// The wide single-row block's sum: each warp folds its 32 values with
// shuffles, warp 0 folds the per-warp sums, and every thread reads the total.
// Two barriers at any block size, where the tree above takes one per halving.
// It sums in a different order from the standalone RMSNorm kernels, so it is
// used only where the result is not held to theirs bit for bit.
__device__ __forceinline__ float df_block_sum_wide(float v, float *shmem) {
  const int tid = threadIdx.x;
  const int lane = tid & (DF_WARP - 1);
  const int warp = tid / DF_WARP;
  const int warps = blockDim.x / DF_WARP;
#pragma unroll
  for (int s = DF_WARP / 2; s > 0; s >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, s);
  if (lane == 0)
    shmem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float total = lane < warps ? shmem[lane] : 0.0f;
#pragma unroll
    for (int s = DF_WARP / 2; s > 0; s >>= 1)
      total += __shfl_down_sync(0xffffffffu, total, s);
    if (lane == 0)
      shmem[DF_WARP] = total;
  }
  __syncthreads();
  return shmem[DF_WARP];
}

// The most threads the fused residual + RMSNorm kernel launches with.
#define DF_ROW_THREADS_MAX 1024

// The block size for a single decode row of `n`. One block does the row, so
// each thread's share of the quantise (one warp-wide block of 32 per element
// it holds) runs serially; up to 1024 threads keep that share at two.
static __host__ int df_row_threads(int n) {
  int threads = 256;
  while (threads < DF_ROW_THREADS_MAX && (n + threads - 1) / threads > 2)
    threads *= 2;
  return threads;
}

// The block size the standalone RMSNorm kernels pick for a vector of `n`.
static __host__ int df_norm_threads(int n) {
  if (n < 128)
    return 64;
  if (n < 256)
    return 128;
  return 256;
}

__device__ __forceinline__ float df_round_bf16(float value) {
  const unsigned int bits = __float_as_uint(value);
  const unsigned int lsb = (bits >> 16) & 1;
  return __uint_as_float((bits + 0x7FFFu + lsb) & 0xFFFF0000u);
}

// `df_quantize_block` shares the warp-32 quantizer from `quant_act.h`.
__device__ __forceinline__ void df_quantize_block(float value, int valid,
                                                  int lane, int8_t *xq,
                                                  float *xs, int blk) {
  mantle_quantize_block_32(value, valid, lane, xq, xs, blk);
}

// x += scale * postnorm(branch); out = rmsnorm(x) * w; optionally the int8
// blocks the following matvecs read.
//
// `branch` null skips the residual (a plain norm). `post_w` null skips the
// sandwich norm on the branch. `xq` null skips the quantise; `quant_cols` is
// the width the consumer quantizes. One block does the whole vector, with each
// thread holding its K elements in registers across the reductions. Element
// i = tid + k * blockDim, so for a fixed k one warp owns 32 consecutive
// elements, which is exactly one int8 block: the quantise needs only warp
// shuffles.
template <int K, bool MultiRow, bool Wide>
__global__ void df_residual_rmsnorm_kernel(
    float *__restrict__ x, const float *__restrict__ branch,
    const float *__restrict__ post_w, const float *__restrict__ norm_w,
    float *__restrict__ out, int8_t *__restrict__ xq, float *__restrict__ xs,
    int n, int quant_cols, float eps, float post_eps, float res_scale,
    int round_x, int round_norm) {
  // The tree sum stages every thread (at most 256 here); the wide sum one
  // slot per warp and the total.
  __shared__ float red_post[Wide ? DF_WARP + 1 : 256];
  __shared__ float red_norm[Wide ? DF_WARP + 1 : 256];
  const size_t row = MultiRow ? static_cast<size_t>(blockIdx.x) : 0;
  const size_t row_off = MultiRow ? row * static_cast<size_t>(n) : 0;
  const int tid = threadIdx.x;
  const int lane = tid & (DF_WARP - 1);
  const int warp = tid / DF_WARP;
  const int warps = blockDim.x / DF_WARP;

  MANTLE_PDL_WAIT();
  float v[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int i = tid + k * blockDim.x;
    v[k] = i < n ? x[row_off + i] : 0.0f;
  }

  if (branch) {
    float b[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int i = tid + k * blockDim.x;
      b[k] = i < n ? branch[row_off + i] : 0.0f;
    }
    if (post_w) {
      float sum_sq = 0.0f;
#pragma unroll
      for (int k = 0; k < K; ++k)
        sum_sq += b[k] * b[k];
      const float total = Wide ? df_block_sum_wide(sum_sq, red_post)
                               : df_block_sum(sum_sq, red_post);
      const float branch_eps = post_eps > 0.0f ? post_eps : eps;
      const float branch_scale = rsqrtf(total / float(n) + branch_eps);
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int i = tid + k * blockDim.x;
        if (i < n)
          b[k] = b[k] * branch_scale * post_w[i];
      }
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int i = tid + k * blockDim.x;
      if (i < n) {
        float t = b[k];
        if (res_scale != 1.0f)
          t = __fmul_rn(t, res_scale);
        t = __fadd_rn(v[k], t);
        if (round_x)
          t = df_round_bf16(t);
        v[k] = t;
        x[row_off + i] = t;
      }
    }
  }

  float sum_sq = 0.0f;
#pragma unroll
  for (int k = 0; k < K; ++k)
    sum_sq += v[k] * v[k];
  const float total = Wide ? df_block_sum_wide(sum_sq, red_norm)
                           : df_block_sum(sum_sq, red_norm);
  const float scale = rsqrtf(total / float(n) + eps);

  int8_t *xq_row =
      (MultiRow && xq) ? (xq + row * static_cast<size_t>(quant_cols)) : xq;
  float *xs_row =
      (MultiRow && xq)
          ? (xs + row * ((static_cast<size_t>(quant_cols) + DF_QBLOCK - 1) /
                         DF_QBLOCK))
          : xs;

#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int i = tid + k * blockDim.x;
    float o = 0.0f;
    if (i < n) {
      o = v[k] * scale * norm_w[i];
      if (round_norm)
        o = df_round_bf16(o);
      out[row_off + i] = o;
    }
    if (xq_row) {
      const int blk = warp + k * warps;
      if (blk * DF_QBLOCK < quant_cols)
        df_quantize_block(o, i < quant_cols, lane, xq_row, xs_row, blk);
    }
  }
  MANTLE_PDL_TRIGGER();
}

struct DecodeQkPrepStoreArgs {
  const float *q_in;
  const float *k_in;
  const float *v_in;
  float *q_out;
  void *k_cache;
  float *k_scales;
  void *v_cache;
  float *v_scales;
  const float *q_bias;
  const float *k_bias;
  const float *v_bias;
  const float *q_w;
  const float *k_w;
  const float *v_ones;
  const double *inv_freq;
  const int *pos_ptr;
  const int *rope_pos_ptr;
  int pos;
  int cache_pos;
  int cache_len;
  int kv_stride;
  int blocks_per_row;
  float rope_scale;
  int head_dim;
  int half;
  int n_heads_q;
  int n_heads_k;
  float eps;
};

__device__ __forceinline__ void df_prep_head(
    const float *__restrict__ src, const float *__restrict__ bias,
    const float *__restrict__ w, const double *__restrict__ inv_freq,
    float *dst, float *red, int pos_val, float rope_scale, int head_dim,
    int half, float eps) {
  const int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < head_dim; i += blockDim.x) {
    float v = src[i];
    if (bias)
      v = __fadd_rn(v, bias[i]);
    dst[i] = v;
    sum_sq += v * v;
  }
  if (w) {
    const float total = df_block_sum(sum_sq, red);
    const float scale = rsqrtf(total / float(head_dim) + eps);
    for (int i = tid; i < head_dim; i += blockDim.x)
      dst[i] = dst[i] * scale * w[i];
  }

  if (half > 0) {
    __syncthreads();
    for (int i = tid; i < half; i += blockDim.x) {
      float c, s;
      rope_sincosf(static_cast<double>(pos_val), inv_freq[i], &s, &c);
      c *= rope_scale;
      s *= rope_scale;
      const float x0 = dst[i];
      const float x1 = dst[i + half];
      dst[i] = x0 * c - x1 * s;
      dst[i + half] = x0 * s + x1 * c;
    }
  }
}

// Bias, per-head RMSNorm and RoPE for the Q heads and (when n_heads_k > 0) the
// K heads, one block per head. Q and K are read from the projection buffers
// and written to the normalised ones, so the projections stay intact.
// Null weights skip the norm; null biases skip the bias.
__global__ void df_qk_prep_kernel(
    const float *__restrict__ q_in, const float *__restrict__ k_in,
    float *__restrict__ q_out, float *__restrict__ k_out,
    const float *__restrict__ q_bias, const float *__restrict__ k_bias,
    const float *__restrict__ q_w, const float *__restrict__ k_w,
    const double *__restrict__ inv_freq, const int *pos_ptr, int pos,
    float rope_scale, int head_dim, int half, int n_heads_q, int n_heads_k,
    float eps) {
  __shared__ float red[256];
  __shared__ float head_buf[256];
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const float *src;
  float *dst;
  const float *bias;
  const float *w;
  int h;
  size_t row_off;
  if (head < n_heads_q) {
    src = q_in;
    dst = q_out;
    bias = q_bias;
    w = q_w;
    h = head;
    row_off = static_cast<size_t>(row) * n_heads_q * head_dim;
  } else {
    src = k_in;
    dst = k_out;
    bias = k_bias;
    w = k_w;
    h = head - n_heads_q;
    row_off = static_cast<size_t>(row) * n_heads_k * head_dim;
  }
  const size_t head_off = static_cast<size_t>(h) * head_dim;
  const size_t base = row_off + head_off;
  MANTLE_PDL_WAIT();
  const int pos_val = (pos_ptr ? *pos_ptr : pos) + row;
  if (head_dim <= 256) {
    df_prep_head(src + base, bias ? bias + head_off : nullptr, w, inv_freq,
                 head_buf, red, pos_val, rope_scale, head_dim, half, eps);
    __syncthreads();
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
      dst[base + i] = head_buf[i];
  } else {
    df_prep_head(src + base, bias ? bias + head_off : nullptr, w, inv_freq,
                 dst + base, red, pos_val, rope_scale, head_dim, half, eps);
  }
  MANTLE_PDL_TRIGGER();
}

// Fused Q/K norm+RoPE + V optional bias/norm + Q8 or F16 K/V cache store.
// Grid: n_heads_q (Q) + n_heads_k (K) + n_heads_k (V).
template <bool IsQ8>
__global__ void df_qk_prep_store_kv_kernel(const DecodeQkPrepStoreArgs a) {
  __shared__ float red[256];
  __shared__ float kv_tmp[1024];
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  MANTLE_PDL_WAIT();
  const int kv_pos_val = a.pos_ptr ? *a.pos_ptr : a.pos;
  const int rope_pos_val = a.rope_pos_ptr ? *a.rope_pos_ptr : kv_pos_val;

  if (head < a.n_heads_q) {
    const size_t base = static_cast<size_t>(head) * a.head_dim;
    df_prep_head(a.q_in + base, a.q_bias ? a.q_bias + base : nullptr, a.q_w,
                 a.inv_freq, kv_tmp, red, rope_pos_val, a.rope_scale,
                 a.head_dim, a.half, a.eps);
    __syncthreads();
    for (int i = tid; i < a.head_dim; i += blockDim.x)
      a.q_out[base + i] = kv_tmp[i];
    MANTLE_PDL_TRIGGER();
    return;
  }

  const int kv_idx = head - a.n_heads_q;
  const bool is_k = kv_idx < a.n_heads_k;
  const int h = is_k ? kv_idx : (kv_idx - a.n_heads_k);
  const size_t base = static_cast<size_t>(h) * a.head_dim;
  if (is_k) {
    df_prep_head(a.k_in + base, a.k_bias ? a.k_bias + base : nullptr, a.k_w,
                 a.inv_freq, kv_tmp, red, rope_pos_val, a.rope_scale, a.head_dim,
                 a.half, a.eps);
  } else {
    df_prep_head(a.v_in + base, a.v_bias ? a.v_bias + base : nullptr,
                 a.v_ones, nullptr, kv_tmp, red, kv_pos_val, 1.0f, a.head_dim, 0,
                 a.eps);
  }
  __syncthreads();

  const int slot = a.pos_ptr ? (kv_pos_val % a.cache_len) : a.cache_pos;
  if constexpr (IsQ8) {
    const int blocks_per_head = a.head_dim >> 5;
    const int warps = blockDim.x >> 5;
    const int lane = tid & 31;
    int8_t *qdst = reinterpret_cast<int8_t *>(is_k ? a.k_cache : a.v_cache) +
                   static_cast<size_t>(slot) * a.kv_stride +
                   static_cast<size_t>(h) * a.head_dim;
    float *sdst = (is_k ? a.k_scales : a.v_scales) +
                  static_cast<size_t>(slot) * a.blocks_per_row +
                  static_cast<size_t>(h) * blocks_per_head;
    for (int blk = tid >> 5; blk < blocks_per_head; blk += warps) {
      mantle_quantize_kv_block_q8(qdst, sdst, kv_tmp, blk, a.head_dim, lane);
    }
  } else {
    uint16_t *dst = reinterpret_cast<uint16_t *>(is_k ? a.k_cache : a.v_cache) +
                    static_cast<size_t>(slot) * a.kv_stride +
                    static_cast<size_t>(h) * a.head_dim;
    for (int i = tid; i < a.head_dim; i += blockDim.x) {
      dst[i] = __half_as_ushort(__float2half(kv_tmp[i]));
    }
  }
  MANTLE_PDL_TRIGGER();
}

// out[i] = act(gate[i]) * up[i], then the int8 blocks of `out`. One warp per
// 32-element block. act: 1 silu, 2 gelu, with the expressions of
// silu_mul_f32_kernel and gelu_mul_f32_kernel.
__global__ void df_act_mul_quant_kernel(const float *__restrict__ gate,
                                        const float *__restrict__ up,
                                        float *__restrict__ out,
                                        int8_t *__restrict__ xq,
                                        float *__restrict__ xs, int n,
                                        int act) {
  const int lane = threadIdx.x & (DF_WARP - 1);
  const int blk = blockIdx.x * (blockDim.x / DF_WARP) + threadIdx.x / DF_WARP;
  const int idx = blk * DF_QBLOCK + lane;
  const int valid = idx < n;
  float value = 0.0f;
  MANTLE_PDL_WAIT();
  if (valid) {
    const float g = gate[idx];
    const float u = up[idx];
    if (act == 1) {
      const float s = 1.0f / (1.0f + __expf(-g));
      value = (g * s) * u;
    } else {
      const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
      const float a = 0.5f * g *
                      (1.0f + static_cast<float>(tanh(static_cast<double>(inner))));
      value = a * u;
    }
    out[idx] = value;
  }
  if (blk * DF_QBLOCK < n)
    df_quantize_block(value, valid, lane, xq, xs, blk);
  MANTLE_PDL_TRIGGER();
}

// Dequantizes one embedding row to f32 and applies the model's embedding
// multipliers, each as its own rounding (1.0 skips). format: 0 bf16, 1 f32,
// 2 cached int8 codes with f32 block scales, 3 raw k4. The arithmetic is the
// host `dequantize_row` one, `code * scale` in f32.
__global__ void df_embed_gather_kernel(float *__restrict__ out,
                                       const void *__restrict__ data,
                                       const void *__restrict__ scales,
                                       const void *__restrict__ sub_scales,
                                       int format, const int *row_ptr, int row,
                                       int cols, int stride, int blocks_per_row,
                                       float multiplier, float mu_p) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < cols) {
    MANTLE_PDL_WAIT();
    const int r_val = row_ptr ? *row_ptr : row;
    const size_t r = static_cast<size_t>(r_val);
    const int block = col >> 5;
    const int in_block = col & 31;
    float v;
    if (format == 0) {
      const uint16_t raw = static_cast<const uint16_t *>(data)[r * stride + col];
      v = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    } else if (format == 1) {
      v = static_cast<const float *>(data)[r * stride + col];
    } else if (format == 2) {
      const size_t blk = r * blocks_per_row + block;
      const int8_t code = static_cast<const int8_t *>(data)[blk * 32 + in_block];
      v = static_cast<float>(code) * static_cast<const float *>(scales)[blk];
    } else if (format == 3) {
      const size_t blk = r * blocks_per_row + block;
      const size_t super_row = r * ((blocks_per_row + 7) / 8);
      const float super_scale = __half2float(
          __ushort_as_half(static_cast<const uint16_t *>(scales)[super_row + block / 8]));
      const uint8_t u6 = static_cast<const uint8_t *>(sub_scales)[blk] & 0x3F;
      if (super_scale == 0.0f || u6 == 0) {
        v = 0.0f;
      } else {
        const float s = super_scale * (static_cast<float>(u6) * (1.0f / 32.0f));
        const uint8_t packed =
            static_cast<const uint8_t *>(data)[blk * 16 + (in_block >> 1)];
        const uint8_t nib = (in_block & 1) ? (packed >> 4) : (packed & 0x0F);
        const int code = nib < 8 ? static_cast<int>(nib) : static_cast<int>(nib) - 16;
        v = static_cast<float>(code) * s;
      }
    } else {
      const size_t blk = r * blocks_per_row + block;
      const size_t super_row = r * ((blocks_per_row + 7) / 8);
      const float super_scale = __half2float(
          __ushort_as_half(static_cast<const uint16_t *>(scales)[super_row + block / 8]));
      const uint8_t u6 = static_cast<const uint8_t *>(sub_scales)[blk] & 0x3F;
      if (super_scale == 0.0f || u6 == 0) {
        v = 0.0f;
      } else {
        const float s = super_scale * (static_cast<float>(u6) * (1.0f / 32.0f));
        const uint8_t *qb = static_cast<const uint8_t *>(data) + blk * 24;
        const int off = (in_block >> 2) * 3;
        const uint32_t word = static_cast<uint32_t>(qb[off]) |
                              (static_cast<uint32_t>(qb[off + 1]) << 8) |
                              (static_cast<uint32_t>(qb[off + 2]) << 16);
        const uint32_t raw6 = (word >> ((in_block & 3) * 6)) & 0x3Fu;
        const int code = (raw6 & 32u) ? (static_cast<int>(raw6) - 64) : static_cast<int>(raw6);
        v = static_cast<float>(code) * s;
      }
    }
    if (multiplier != 1.0f)
      v = __fmul_rn(v, multiplier);
    if (mu_p != 1.0f)
      v = __fmul_rn(v, mu_p);
    out[col] = v;
  }
  MANTLE_PDL_TRIGGER();
}

static int launch_decode_qk_prep(
    const float *q_in, const float *k_in, float *q_out, float *k_out,
    const float *q_bias, const float *k_bias, const float *q_w,
    const float *k_w, const double *inv_freq, const int *pos_ptr, int pos,
    float rope_scale, int head_dim, int half, int n_heads_q, int n_heads_k,
    int n_rows, float eps, cudaStream_t stream) {
  if (!q_in || !q_out || head_dim <= 0 || n_heads_q <= 0 || n_heads_k < 0 ||
      n_rows <= 0 || half < 0 || half * 2 > head_dim || (half > 0 && !inv_freq) ||
      (n_heads_k > 0 && (!k_in || !k_out)) ||
      static_cast<size_t>(n_heads_q) + static_cast<size_t>(n_heads_k) > 65535)
    return cudaErrorInvalidValue;
  if (rope_scale == 0.0f)
    rope_scale = 1.0f;
  const int threads = df_norm_threads(head_dim);
  const dim3 grid(static_cast<unsigned>(n_rows),
                  static_cast<unsigned>(n_heads_q + n_heads_k));
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, dim3(threads), 0, df_qk_prep_kernel, q_in, k_in, q_out,
      k_out, q_bias, k_bias, q_w, k_w, inv_freq, pos_ptr, pos, rope_scale,
      head_dim, half, n_heads_q, n_heads_k, eps));
}

static int launch_decode_embed_gather(
    float *out, const void *data, const void *scales, const void *sub_scales,
    int format, const int *row_ptr, int row, int cols, int stride,
    int blocks_per_row, float multiplier, float mu_p, cudaStream_t stream) {
  if (!out || !data || (!row_ptr && row < 0) || cols <= 0 || format < 0 ||
      format > 4 || (format >= 2 && !scales) || (format >= 3 && !sub_scales))
    return cudaErrorInvalidValue;
  return static_cast<int>(mantle_launch_pdl(
      stream, dim3((cols + 255) / 256), dim3(256), 0, df_embed_gather_kernel,
      out, data, scales, sub_scales, format, row_ptr, row, cols, stride,
      blocks_per_row, multiplier, mu_p));
}

template <bool IsQ8>
static int launch_decode_qk_prep_store_kv(const DecodeQkPrepStoreArgs *args,
                                          cudaStream_t stream) {
  if (!args)
    return cudaErrorInvalidValue;
  DecodeQkPrepStoreArgs a = *args;
  if (!a.q_in || !a.k_in || !a.v_in || !a.q_out || !a.k_cache || !a.v_cache ||
      a.head_dim <= 0 || a.head_dim > 1024 || a.n_heads_q <= 0 ||
      a.n_heads_k <= 0 || a.half < 0 || a.half * 2 > a.head_dim ||
      (a.half > 0 && !a.inv_freq) ||
      a.kv_stride < a.n_heads_k * a.head_dim ||
      (a.pos_ptr ? a.cache_len <= 0 : a.cache_pos < 0))
    return cudaErrorInvalidValue;
  if constexpr (IsQ8) {
    if (!a.k_scales || !a.v_scales || (a.head_dim & 31) != 0 ||
        a.blocks_per_row < (a.n_heads_k * a.head_dim) / 32)
      return cudaErrorInvalidValue;
  }
  if (a.rope_scale == 0.0f)
    a.rope_scale = 1.0f;
  const int threads = df_norm_threads(a.head_dim);
  const unsigned grid_x = static_cast<unsigned>(a.n_heads_q + 2 * a.n_heads_k);
  return static_cast<int>(mantle_launch_pdl(
      stream, dim3(grid_x), dim3(threads), 0,
      df_qk_prep_store_kv_kernel<IsQ8>, a));
}

extern "C" {

int mantleCudaDecodeResidualRmsNormRows(
    float *x, const float *branch, const float *post_w, const float *norm_w,
    float *out, int8_t *xq, float *xs, int n, int n_rows, int quant_cols,
    float eps, float post_eps, float res_scale, int round_x, int round_norm,
    cudaStream_t stream) {
  if (!x || !norm_w || !out || n <= 0 || n_rows <= 0 ||
      (xq && (!xs || quant_cols <= 0 || quant_cols > n)))
    return cudaErrorInvalidValue;
  // One quantised row with no BF16 rounding takes the wide block: only the
  // quantise has per-element serial work worth more threads, and only without
  // rounding may the sum order differ from the standalone RMSNorm kernels.
  const bool wide = n_rows == 1 && xq && !round_x && !round_norm &&
                    n <= 16 * DF_ROW_THREADS_MAX;
  const int threads = wide ? df_row_threads(n) : df_norm_threads(n);
  const int per_thread = (n + threads - 1) / threads;
  const unsigned grid = static_cast<unsigned>(n_rows);
#define DF_LAUNCH(K)                                                           \
  do {                                                                         \
    if (wide)                                                                  \
      return static_cast<int>(mantle_launch_pdl(                               \
          stream, dim3(1), dim3(threads), 0,                                   \
          df_residual_rmsnorm_kernel<(K > 16 ? 16 : K), false, true>, x,       \
          branch, post_w, norm_w, out, xq, xs, n, quant_cols, eps, post_eps,   \
          res_scale, round_x, round_norm));                                    \
    if (n_rows == 1)                                                           \
      return static_cast<int>(mantle_launch_pdl(                               \
          stream, dim3(1), dim3(threads), 0,                                   \
          df_residual_rmsnorm_kernel<K, false, false>, x, branch, post_w,      \
          norm_w, out, xq, xs, n, quant_cols, eps, post_eps, res_scale,        \
          round_x, round_norm));                                               \
    return static_cast<int>(mantle_launch_pdl(                                 \
        stream, dim3(grid), dim3(threads), 0,                                  \
        df_residual_rmsnorm_kernel<K, true, false>, x, branch, post_w,         \
        norm_w, out, xq, xs, n, quant_cols, eps, post_eps, res_scale,          \
        round_x, round_norm));                                                 \
  } while (0)
  if (per_thread <= 1)
    DF_LAUNCH(1);
  else if (per_thread <= 2)
    DF_LAUNCH(2);
  else if (per_thread <= 4)
    DF_LAUNCH(4);
  else if (per_thread <= 8)
    DF_LAUNCH(8);
  else if (per_thread <= 16)
    DF_LAUNCH(16);
  else if (per_thread <= 32)
    DF_LAUNCH(32);
  else if (per_thread <= 64)
    DF_LAUNCH(64);
  else
    return cudaErrorInvalidValue;
#undef DF_LAUNCH
}

int mantleCudaDecodeResidualRmsNorm(
    float *x, const float *branch, const float *post_w, const float *norm_w,
    float *out, int8_t *xq, float *xs, int n, int quant_cols, float eps,
    float res_scale, int round_x, int round_norm, cudaStream_t stream) {
  return mantleCudaDecodeResidualRmsNormRows(
      x, branch, post_w, norm_w, out, xq, xs, n, 1, quant_cols, eps, 0.0f,
      res_scale, round_x, round_norm, stream);
}

int mantleCudaDecodeQkPrepRows(const float *q_in, const float *k_in,
                               float *q_out, float *k_out, const float *q_bias,
                               const float *k_bias, const float *q_w,
                               const float *k_w, const double *inv_freq,
                               int start_pos, float rope_scale, int head_dim,
                               int half, int n_heads_q, int n_heads_k,
                               int n_rows, float eps, cudaStream_t stream) {
  return launch_decode_qk_prep(q_in, k_in, q_out, k_out, q_bias, k_bias, q_w,
                               k_w, inv_freq, nullptr, start_pos, rope_scale,
                               head_dim, half, n_heads_q, n_heads_k, n_rows,
                               eps, stream);
}

int mantleCudaDecodeQkPrep(const float *q_in, const float *k_in, float *q_out,
                           float *k_out, const float *q_bias,
                           const float *k_bias, const float *q_w,
                           const float *k_w, const double *inv_freq, int pos,
                           float rope_scale, int head_dim, int half,
                           int n_heads_q, int n_heads_k, float eps,
                           cudaStream_t stream) {
  return launch_decode_qk_prep(q_in, k_in, q_out, k_out, q_bias, k_bias, q_w,
                               k_w, inv_freq, nullptr, pos, rope_scale,
                               head_dim, half, n_heads_q, n_heads_k, 1, eps,
                               stream);
}

int mantleCudaDecodeQkPrepRowsDev(const float *q_in, const float *k_in,
                                  float *q_out, float *k_out,
                                  const float *q_bias, const float *k_bias,
                                  const float *q_w, const float *k_w,
                                  const double *inv_freq, const int *pos_ptr,
                                  float rope_scale, int head_dim, int half,
                                  int n_heads_q, int n_heads_k, int n_rows,
                                  float eps, cudaStream_t stream) {
  if (!pos_ptr)
    return cudaErrorInvalidValue;
  return launch_decode_qk_prep(q_in, k_in, q_out, k_out, q_bias, k_bias, q_w,
                               k_w, inv_freq, pos_ptr, 0, rope_scale, head_dim,
                               half, n_heads_q, n_heads_k, n_rows, eps, stream);
}

int mantleCudaDecodeQkPrepDev(const float *q_in, const float *k_in,
                              float *q_out, float *k_out, const float *q_bias,
                              const float *k_bias, const float *q_w,
                              const float *k_w, const double *inv_freq,
                              const int *pos_ptr, float rope_scale,
                              int head_dim, int half, int n_heads_q,
                              int n_heads_k, float eps, cudaStream_t stream) {
  if (!pos_ptr)
    return cudaErrorInvalidValue;
  return launch_decode_qk_prep(q_in, k_in, q_out, k_out, q_bias, k_bias, q_w,
                               k_w, inv_freq, pos_ptr, 0, rope_scale, head_dim,
                               half, n_heads_q, n_heads_k, 1, eps, stream);
}

int mantleCudaDecodeQkPrepStoreKvQ8(const DecodeQkPrepStoreArgs *args,
                                    cudaStream_t stream) {
  return launch_decode_qk_prep_store_kv<true>(args, stream);
}

int mantleCudaDecodeQkPrepStoreKvF16(const DecodeQkPrepStoreArgs *args,
                                     cudaStream_t stream) {
  return launch_decode_qk_prep_store_kv<false>(args, stream);
}

int mantleCudaDecodeActMulQuant(const float *gate, const float *up, float *out,
                                int8_t *xq, float *xs, int n, int act,
                                cudaStream_t stream) {
  if (!gate || !up || !out || !xq || !xs || n <= 0 || (act != 1 && act != 2))
    return cudaErrorInvalidValue;
  const int blocks = (n + DF_QBLOCK - 1) / DF_QBLOCK;
  const int warps_per_block = 8;
  return static_cast<int>(mantle_launch_pdl(
      stream, dim3((blocks + warps_per_block - 1) / warps_per_block),
      dim3(warps_per_block * DF_WARP), 0, df_act_mul_quant_kernel, gate, up,
      out, xq, xs, n, act));
}

int mantleCudaDecodeEmbedGather(float *out, const void *data,
                                const void *scales, const void *sub_scales,
                                int format, int row, int cols, int stride,
                                int blocks_per_row, float multiplier,
                                float mu_p, cudaStream_t stream) {
  return launch_decode_embed_gather(out, data, scales, sub_scales, format,
                                    nullptr, row, cols, stride, blocks_per_row,
                                    multiplier, mu_p, stream);
}

int mantleCudaDecodeEmbedGatherDev(float *out, const void *data,
                                   const void *scales, const void *sub_scales,
                                   int format, const int *row_ptr, int cols,
                                   int stride, int blocks_per_row,
                                   float multiplier, float mu_p,
                                   cudaStream_t stream) {
  if (!row_ptr)
    return cudaErrorInvalidValue;
  return launch_decode_embed_gather(out, data, scales, sub_scales, format,
                                    row_ptr, 0, cols, stride, blocks_per_row,
                                    multiplier, mu_p, stream);
}

} // extern "C"
