#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "k4_dot.h"
#include "k6_dot.h"
#include "pdl.h"
#include "q8_dot.h"
#include "table_dot.h"

namespace {

constexpr int DF_TOPK_MAX_ROWS = 16;
constexpr int DF_TOPK_MAX_K = 1024;

constexpr int DF_WEIGHT_BF16 = 0;
constexpr int DF_WEIGHT_F16 = 1;
constexpr int DF_WEIGHT_F32 = 2;
constexpr int DF_WEIGHT_Q8 = 3;
constexpr int DF_WEIGHT_K4 = 4;
constexpr int DF_WEIGHT_K6 = 5;
constexpr int DF_WEIGHT_NQ4 = 6;
constexpr int DF_WEIGHT_AQ4 = 7;

constexpr int DF_SUCC_F32 = 0;
constexpr int DF_SUCC_BF16 = 1;
constexpr int DF_SUCC_INDEXED_BF16 = 2;

__device__ __forceinline__ uint64_t df_pack_score_key(float score, int idx) {
  if (isnan(score)) {
    score = -INFINITY;
  } else if (score == 0.0f) {
    score = 0.0f;
  }
  const uint32_t bits = __float_as_uint(score);
  const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  const uint32_t ordered = bits ^ mask;
  return (static_cast<uint64_t>(ordered) << 32) |
         static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(idx));
}

// Deterministic 8-pass radix selection + shared-memory bitonic sort for
// dense [rows, vocab] F32 logits (rows <= 16, k <= 1024).
__global__ void __launch_bounds__(256)
batch_topk_logits_f32_kernel(const float *__restrict__ logits,
                             int32_t *__restrict__ cand_ids,
                             float *__restrict__ cand_vals, int vocab, int k) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ int bins[256];
  __shared__ uint64_t cutoff;
  __shared__ int rank;
  __shared__ float s_vals[DF_TOPK_MAX_K];
  __shared__ int32_t s_ids[DF_TOPK_MAX_K];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float *row_logits = logits + static_cast<size_t>(row) * vocab;
  int32_t *row_ids = cand_ids + static_cast<size_t>(row) * k;
  float *row_vals =
      cand_vals ? (cand_vals + static_cast<size_t>(row) * k) : nullptr;

  MANTLE_PDL_WAIT();

  if (vocab <= k) {
    for (int i = tid; i < vocab; i += 256) {
      s_vals[i] = __ldg(row_logits + i);
      s_ids[i] = i;
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      cutoff = 0ull;
      rank = k;
    }
    __syncthreads();

    uint64_t mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
      bins[tid] = 0;
      __syncthreads();
      const uint64_t prefix = cutoff;
      const int target = rank;
      for (int i = tid; i < vocab; i += 256) {
        const uint64_t key = df_pack_score_key(__ldg(row_logits + i), i);
        if ((key & mask) == prefix) {
          atomicAdd(&bins[255 - static_cast<int>((key >> shift) & 255ull)], 1);
        }
      }
      __syncthreads();
      const int count = bins[tid];
      int before = 0;
      Scan(temp).ExclusiveSum(count, before);
      if (before < target && target <= before + count) {
        cutoff = prefix | (static_cast<uint64_t>(255 - tid) << shift);
        rank = target - before;
      }
      mask |= 255ull << shift;
      __syncthreads();
    }

    const uint64_t final_cutoff = cutoff;
    int written = 0;
    for (int base = 0; base < vocab; base += 256) {
      const int i = base + tid;
      const float v = (i < vocab) ? __ldg(row_logits + i) : -INFINITY;
      const int take =
          (i < vocab && df_pack_score_key(v, i) >= final_cutoff) ? 1 : 0;
      int offset = 0;
      int total = 0;
      Scan(temp).ExclusiveSum(take, offset, total);
      if (take && (written + offset) < k) {
        const int slot = written + offset;
        s_vals[slot] = v;
        s_ids[slot] = i;
      }
      written += total;
      __syncthreads();
    }
  }

  int n_pow2 = 1;
  while (n_pow2 < k)
    n_pow2 <<= 1;
  for (int i = k + tid; i < n_pow2; i += 256) {
    s_vals[i] = -INFINITY;
    s_ids[i] = 0x7fffffff;
  }
  __syncthreads();

  const int half = n_pow2 >> 1;
  for (int size = 2; size <= n_pow2; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int p = tid; p < half; p += 256) {
        const int lo = p & (stride - 1);
        const int hi = (p - lo) << 1;
        const int i = hi | lo;
        const int j = i | stride;
        const bool dir_desc = ((i & size) == 0);
        const uint64_t ki = df_pack_score_key(s_vals[i], s_ids[i]);
        const uint64_t kj = df_pack_score_key(s_vals[j], s_ids[j]);
        if (dir_desc ? (kj > ki) : (ki > kj)) {
          const float tv = s_vals[i];
          const int32_t ti = s_ids[i];
          s_vals[i] = s_vals[j];
          s_ids[i] = s_ids[j];
          s_vals[j] = tv;
          s_ids[j] = ti;
        }
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < k; i += 256) {
    row_ids[i] = s_ids[i];
    if (row_vals) {
      row_vals[i] = s_vals[i];
    }
  }
}

template <bool IS_BF16>
struct GatherDense16 {
  const uint16_t *weights;
  int stride;

  __device__ __forceinline__ static float cvt(uint16_t raw) {
    if constexpr (IS_BF16) {
      return table_bf16_to_f32(raw);
    } else {
      return __half2float(__ushort_as_half(raw));
    }
  }

  __device__ __forceinline__ float dot(int row, const float *x, int hidden,
                                       int lane) const {
    const uint16_t *wrow = weights + static_cast<size_t>(row) * stride;
    float sum = 0.0f;
    int c = 0;
    if (((reinterpret_cast<uintptr_t>(wrow) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)) {
      const int vec_end = hidden & ~7;
      for (int col = lane * 8; col < vec_end; col += 256) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wrow + col));
        const float4 x0 = __ldg(reinterpret_cast<const float4 *>(x + col));
        const float4 x1 = __ldg(reinterpret_cast<const float4 *>(x + col + 4));
        sum = fmaf(cvt(static_cast<uint16_t>(wv.x & 0xffffu)), x0.x, sum);
        sum = fmaf(cvt(static_cast<uint16_t>(wv.x >> 16)), x0.y, sum);
        sum = fmaf(cvt(static_cast<uint16_t>(wv.y & 0xffffu)), x0.z, sum);
        sum = fmaf(cvt(static_cast<uint16_t>(wv.y >> 16)), x0.w, sum);
        sum = fmaf(cvt(static_cast<uint16_t>(wv.z & 0xffffu)), x1.x, sum);
        sum = fmaf(cvt(static_cast<uint16_t>(wv.z >> 16)), x1.y, sum);
        sum = fmaf(cvt(static_cast<uint16_t>(wv.w & 0xffffu)), x1.z, sum);
        sum = fmaf(cvt(static_cast<uint16_t>(wv.w >> 16)), x1.w, sum);
      }
      c = vec_end;
    }
    for (int col = c + lane; col < hidden; col += 32) {
      sum = fmaf(cvt(__ldg(wrow + col)), __ldg(x + col), sum);
    }
    return sum;
  }
};

struct GatherF32 {
  const float *weights;
  int stride;

  __device__ __forceinline__ float dot(int row, const float *x, int hidden,
                                       int lane) const {
    const float *wrow = weights + static_cast<size_t>(row) * stride;
    float sum = 0.0f;
    int c = 0;
    if (((reinterpret_cast<uintptr_t>(wrow) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)) {
      const int vec_end = hidden & ~3;
      for (int col = lane * 4; col < vec_end; col += 128) {
        const float4 wv = __ldg(reinterpret_cast<const float4 *>(wrow + col));
        const float4 xv = __ldg(reinterpret_cast<const float4 *>(x + col));
        sum = fmaf(wv.x, xv.x, sum);
        sum = fmaf(wv.y, xv.y, sum);
        sum = fmaf(wv.z, xv.z, sum);
        sum = fmaf(wv.w, xv.w, sum);
      }
      c = vec_end;
    }
    for (int col = c + lane; col < hidden; col += 32) {
      sum = fmaf(__ldg(wrow + col), __ldg(x + col), sum);
    }
    return sum;
  }
};

struct GatherQ8 {
  const int8_t *q;
  const float *scales;
  int blocks_per_row;

  __device__ __forceinline__ float dot(int row, const float *x, int hidden,
                                       int lane) const {
    const size_t row_blk_base = static_cast<size_t>(row) * blocks_per_row;
    const int full_blocks = min(blocks_per_row, hidden >> 5);
    float sum = 0.0f;
    for (int b = 0; b < full_blocks; ++b) {
      const float s = __ldg(scales + row_blk_base + b);
      if (s == 0.0f)
        continue;
      const int8_t qv = __ldg(q + (row_blk_base + b) * 32 + lane);
      sum = fmaf(s * static_cast<float>(qv), __ldg(x + (b << 5) + lane), sum);
    }
    if (full_blocks < blocks_per_row) {
      const int rem = hidden - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        const float s = __ldg(scales + row_blk_base + full_blocks);
        if (s != 0.0f) {
          const int8_t qv =
              __ldg(q + (row_blk_base + full_blocks) * 32 + lane);
          sum = fmaf(s * static_cast<float>(qv),
                     __ldg(x + (full_blocks << 5) + lane), sum);
        }
      }
    }
    return sum;
  }
};

template <int BITS>
struct GatherK {
  const uint8_t *q;
  const uint16_t *super_scales;
  const uint8_t *sub_scales;
  int blocks_per_row;
  int super_blocks_per_row;

  __device__ __forceinline__ float elem_weight(size_t row_blk_base,
                                               size_t sup_base, int b,
                                               int e) const {
    const uint8_t u6 = __ldg(sub_scales + row_blk_base + b) & 0x3Fu;
    const float sup = __half2float(
        __ushort_as_half(__ldg(super_scales + sup_base + (b >> 3))));
    if (sup == 0.0f || u6 == 0)
      return 0.0f;
    const float s = sup * static_cast<float>(u6) * (1.0f / 32.0f);
    int qv;
    if constexpr (BITS == 6) {
      qv = qd_k6_weight1(q + (row_blk_base + b) * QD_K6_BLOCK_BYTES, e);
    } else {
      const uint8_t packed = __ldg(q + (row_blk_base + b) * 16 + (e >> 1));
      const int nib = (e & 1) ? (packed >> 4) : (packed & 0x0F);
      qv = (nib & 8) ? (nib - 16) : nib;
    }
    return s * static_cast<float>(qv);
  }

  __device__ __forceinline__ float dot(int row, const float *x, int hidden,
                                       int lane) const {
    const size_t row_blk_base = static_cast<size_t>(row) * blocks_per_row;
    const size_t sup_base = static_cast<size_t>(row) * super_blocks_per_row;
    const int full_blocks = min(blocks_per_row, hidden >> 5);
    float sum = 0.0f;
    for (int b = 0; b < full_blocks; ++b) {
      const float w = elem_weight(row_blk_base, sup_base, b, lane);
      if (w != 0.0f) {
        sum = fmaf(w, __ldg(x + (b << 5) + lane), sum);
      }
    }
    if (full_blocks < blocks_per_row) {
      const int rem = hidden - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        const float w = elem_weight(row_blk_base, sup_base, full_blocks, lane);
        if (w != 0.0f) {
          sum = fmaf(w, __ldg(x + (full_blocks << 5) + lane), sum);
        }
      }
    }
    return sum;
  }
};

struct GatherNq4 {
  const uint8_t *q;
  const uint16_t *scales;
  int blocks_per_row;
  int groups_per_row;
  int gshift;

  __device__ __forceinline__ float dot(int row, const float *x, int hidden,
                                       int lane) const {
    const uint8_t *wrow =
        q + static_cast<size_t>(row) * blocks_per_row * 16;
    const uint16_t *srow = scales + static_cast<size_t>(row) * groups_per_row;
    const int full_blocks = min(blocks_per_row, hidden >> 5);
    float sum = 0.0f;
    for (int b = 0; b < full_blocks; ++b) {
      const float s = table_bf16_to_f32(__ldg(srow + (b >> gshift)));
      const int qv = Nq4Format::weight1(wrow, b, lane);
      sum = fmaf(s * static_cast<float>(qv), __ldg(x + (b << 5) + lane), sum);
    }
    if (full_blocks < blocks_per_row) {
      const int rem = hidden - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        const float s =
            table_bf16_to_f32(__ldg(srow + (full_blocks >> gshift)));
        const int qv = Nq4Format::weight1(wrow, full_blocks, lane);
        sum = fmaf(s * static_cast<float>(qv),
                   __ldg(x + (full_blocks << 5) + lane), sum);
      }
    }
    return sum;
  }
};

struct GatherAq4 {
  const uint8_t *codes;
  const uint16_t *scales;
  const uint16_t *bias;
  int blocks_per_row;
  int groups_per_row;
  int group;
  int form;

  __device__ __forceinline__ float elem_dot(const uint8_t *row_codes,
                                            size_t s_base, int b, int e,
                                            const float *x) const {
    const int col = (b << 5) + e;
    const uint8_t byte =
        __ldg(row_codes + static_cast<size_t>(b) * 16 + (e >> 1));
    const int qv = (e & 1) ? (byte >> 4) : (byte & 0x0F);
    const size_t si = s_base + col / group;
    const float a = __half2float(__ushort_as_half(__ldg(scales + si)));
    const float raw_b = __half2float(__ushort_as_half(__ldg(bias + si)));
    const float bval = (form == 0) ? raw_b * a : raw_b;
    return fmaf(static_cast<float>(qv), a, bval) * __ldg(x + col);
  }

  __device__ __forceinline__ float dot(int row, const float *x, int hidden,
                                       int lane) const {
    const uint8_t *row_codes =
        codes + static_cast<size_t>(row) * blocks_per_row * 16;
    const size_t s_base = static_cast<size_t>(row) * groups_per_row;
    const int full_blocks = min(blocks_per_row, hidden >> 5);
    float sum = 0.0f;
    for (int b = 0; b < full_blocks; ++b) {
      sum += elem_dot(row_codes, s_base, b, lane, x);
    }
    if (full_blocks < blocks_per_row) {
      const int rem = hidden - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        sum += elem_dot(row_codes, s_base, full_blocks, lane, x);
      }
    }
    return sum;
  }
};

template <typename Scorer>
__global__ void __launch_bounds__(256)
lm_head_gather_dot_kernel(Scorer scorer, int vocab, int hidden,
                          const float *__restrict__ x,
                          const int32_t *__restrict__ cand_ids, int rows, int k,
                          float lm_head_multiplier, float softcap,
                          float *__restrict__ out_scores) {
  constexpr int kWarpsPerBlock = 8;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const size_t pair_idx =
      static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + warp;
  const size_t total_pairs = static_cast<size_t>(rows) * k;

  MANTLE_PDL_WAIT();

  if (pair_idx >= total_pairs)
    return;

  const int r = static_cast<int>(pair_idx / k);
  const int row = __ldg(cand_ids + pair_idx);
  if (row < 0 || row >= vocab) {
    if (lane == 0)
      out_scores[pair_idx] = -INFINITY;
    return;
  }
  const float *x_row = x + static_cast<size_t>(r) * hidden;
  float sum = qd_warp_reduce_sum(scorer.dot(row, x_row, hidden, lane));
  if (lane == 0) {
    float s = (lm_head_multiplier == 1.0f) ? sum : (sum * lm_head_multiplier);
    if (softcap > 0.0f) {
      s = softcap * tanhf(s / softcap);
    }
    out_scores[pair_idx] = s;
  }
}

template <typename Scorer>
static inline int launch_gather_dot(Scorer scorer, int vocab, int hidden,
                                    const float *x, const int32_t *cand_ids,
                                    int rows, int k, float lm_head_multiplier,
                                    float softcap, float *out_scores,
                                    cudaStream_t stream) {
  const size_t total_pairs = static_cast<size_t>(rows) * k;
  const unsigned grid = static_cast<unsigned>((total_pairs + 7) / 8);
  const cudaError_t err = mantle_launch_pdl(
      stream, dim3(grid), dim3(256), 0, lm_head_gather_dot_kernel<Scorer>,
      scorer, vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
      out_scores);
  return static_cast<int>(err);
}

template <int SUCC_MODE>
__global__ void __launch_bounds__(256)
dflash_candidate_score_f32_kernel(const float *__restrict__ unary,
                                  const float *__restrict__ pred_vec,
                                  const float *__restrict__ h_sel,
                                  const void *__restrict__ succ,
                                  const int32_t *__restrict__ cand_ids,
                                  float *__restrict__ out_scores, int top_k,
                                  int rank, int vocab) {
  constexpr int kWarpsPerBlock = 8;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = blockIdx.x * kWarpsPerBlock + warp;

  MANTLE_PDL_WAIT();

  if (j >= top_k)
    return;

  int row = j;
  if constexpr (SUCC_MODE == DF_SUCC_INDEXED_BF16) {
    row = __ldg(cand_ids + j);
    if (row < 0 || row >= vocab) {
      if (lane == 0)
        out_scores[j] = -INFINITY;
      return;
    }
  }

  float acc = 0.0f;
  for (int d = lane; d < rank; d += 32) {
    const float q = __ldg(pred_vec + d) * __ldg(h_sel + d);
    float s;
    if constexpr (SUCC_MODE == DF_SUCC_F32) {
      s = __ldg(static_cast<const float *>(succ) +
                static_cast<size_t>(j) * rank + d);
    } else if constexpr (SUCC_MODE == DF_SUCC_BF16) {
      s = table_bf16_to_f32(__ldg(static_cast<const uint16_t *>(succ) +
                                  static_cast<size_t>(j) * rank + d));
    } else {
      s = table_bf16_to_f32(__ldg(static_cast<const uint16_t *>(succ) +
                                  static_cast<size_t>(row) * rank + d));
    }
    acc = fmaf(q, s, acc);
  }
  acc = qd_warp_reduce_sum(acc);
  if (lane == 0) {
    out_scores[j] = __ldg(unary + j) + acc;
  }
}

__global__ void __launch_bounds__(256)
gather_codebook_rows_bf16_kernel(const uint16_t *__restrict__ codebook,
                                 const int32_t *__restrict__ ids,
                                 void *__restrict__ out, int vocab, int rank,
                                 int n, int out_is_f32) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(n) * rank;
  if (idx >= total)
    return;
  const int r = static_cast<int>(idx / rank);
  const int d = static_cast<int>(idx - static_cast<size_t>(r) * rank);
  const int row = __ldg(ids + r);
  const uint16_t raw =
      (row >= 0 && row < vocab)
          ? __ldg(codebook + static_cast<size_t>(row) * rank + d)
          : 0u;
  if (out_is_f32) {
    static_cast<float *>(out)[idx] = table_bf16_to_f32(raw);
  } else {
    static_cast<uint16_t *>(out)[idx] = raw;
  }
}

} // namespace

extern "C" {

__host__ int mantleCudaBatchTopKLogitsF32(const float *logits,
                                          int32_t *cand_ids, float *cand_vals,
                                          int rows, int vocab, int k,
                                          cudaStream_t stream) {
  if (!logits || !cand_ids || rows <= 0 || rows > DF_TOPK_MAX_ROWS ||
      vocab <= 0 || k <= 0 || k > DF_TOPK_MAX_K || k > vocab) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaError_t err = mantle_launch_pdl(
      stream, dim3(static_cast<unsigned>(rows)), dim3(256), 0,
      batch_topk_logits_f32_kernel, logits, cand_ids, cand_vals, vocab, k);
  return static_cast<int>(err);
}

__host__ int mantleCudaLmHeadGatherDot(
    const void *w_primary, const void *w_scales, const void *w_sub_scales,
    int format, int vocab, int hidden, int stride, int blocks_per_row,
    int groups_per_row, int group, int aq_form, const float *x,
    const int32_t *cand_ids, int rows, int k, float lm_head_multiplier,
    float softcap, float *out_scores, cudaStream_t stream) {
  if (!w_primary || !x || !cand_ids || !out_scores || vocab <= 0 ||
      hidden <= 0 || rows <= 0 || k <= 0 || !isfinite(lm_head_multiplier) ||
      !isfinite(softcap)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int min_blocks = (hidden + 31) >> 5;
  switch (format) {
    case DF_WEIGHT_BF16:
      if (stride < hidden)
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherDense16<true>{static_cast<const uint16_t *>(w_primary), stride},
          vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
          out_scores, stream);
    case DF_WEIGHT_F16:
      if (stride < hidden)
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherDense16<false>{static_cast<const uint16_t *>(w_primary),
                               stride},
          vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
          out_scores, stream);
    case DF_WEIGHT_F32:
      if (stride < hidden)
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherF32{static_cast<const float *>(w_primary), stride}, vocab,
          hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap, out_scores,
          stream);
    case DF_WEIGHT_Q8:
      if (!w_scales || blocks_per_row < min_blocks)
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherQ8{static_cast<const int8_t *>(w_primary),
                   static_cast<const float *>(w_scales), blocks_per_row},
          vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
          out_scores, stream);
    case DF_WEIGHT_K4:
      if (!w_scales || !w_sub_scales || blocks_per_row < min_blocks)
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherK<4>{static_cast<const uint8_t *>(w_primary),
                     static_cast<const uint16_t *>(w_scales),
                     static_cast<const uint8_t *>(w_sub_scales), blocks_per_row,
                     (blocks_per_row + 7) >> 3},
          vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
          out_scores, stream);
    case DF_WEIGHT_K6:
      if (!w_scales || !w_sub_scales || blocks_per_row < min_blocks)
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherK<6>{static_cast<const uint8_t *>(w_primary),
                     static_cast<const uint16_t *>(w_scales),
                     static_cast<const uint8_t *>(w_sub_scales), blocks_per_row,
                     (blocks_per_row + 7) >> 3},
          vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
          out_scores, stream);
    case DF_WEIGHT_NQ4: {
      if (!w_scales || blocks_per_row < min_blocks)
        return static_cast<int>(cudaErrorInvalidValue);
      int gshift = -1;
      if (group == 32)
        gshift = 0;
      else if (group == 64)
        gshift = 1;
      else if (group == 128)
        gshift = 2;
      if (gshift < 0 || groups_per_row < ((hidden + group - 1) / group))
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherNq4{static_cast<const uint8_t *>(w_primary),
                    static_cast<const uint16_t *>(w_scales), blocks_per_row,
                    groups_per_row, gshift},
          vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
          out_scores, stream);
    }
    case DF_WEIGHT_AQ4:
      if (!w_scales || !w_sub_scales || blocks_per_row < min_blocks ||
          group <= 0 || (group % 32) != 0 ||
          groups_per_row < ((hidden + group - 1) / group) ||
          (aq_form != 0 && aq_form != 1))
        return static_cast<int>(cudaErrorInvalidValue);
      return launch_gather_dot(
          GatherAq4{static_cast<const uint8_t *>(w_primary),
                    static_cast<const uint16_t *>(w_scales),
                    static_cast<const uint16_t *>(w_sub_scales), blocks_per_row,
                    groups_per_row, group, aq_form},
          vocab, hidden, x, cand_ids, rows, k, lm_head_multiplier, softcap,
          out_scores, stream);
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
}

__host__ int mantleCudaDflashCandidateScoreF32(
    const float *unary, const float *pred_vec, const float *h_sel,
    const void *succ, const int32_t *cand_ids, float *out_scores, int top_k,
    int rank, int vocab, int succ_mode, cudaStream_t stream) {
  if (!unary || !pred_vec || !h_sel || !succ || !out_scores || top_k <= 0 ||
      rank <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const unsigned grid = static_cast<unsigned>((top_k + 7) / 8);
  cudaError_t err;
  switch (succ_mode) {
    case DF_SUCC_F32:
      err = mantle_launch_pdl(
          stream, dim3(grid), dim3(256), 0,
          dflash_candidate_score_f32_kernel<DF_SUCC_F32>, unary, pred_vec,
          h_sel, succ, cand_ids, out_scores, top_k, rank, vocab);
      break;
    case DF_SUCC_BF16:
      err = mantle_launch_pdl(
          stream, dim3(grid), dim3(256), 0,
          dflash_candidate_score_f32_kernel<DF_SUCC_BF16>, unary, pred_vec,
          h_sel, succ, cand_ids, out_scores, top_k, rank, vocab);
      break;
    case DF_SUCC_INDEXED_BF16:
      if (!cand_ids || vocab <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
      err = mantle_launch_pdl(
          stream, dim3(grid), dim3(256), 0,
          dflash_candidate_score_f32_kernel<DF_SUCC_INDEXED_BF16>, unary,
          pred_vec, h_sel, succ, cand_ids, out_scores, top_k, rank, vocab);
      break;
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(err);
}

__host__ int mantleCudaGatherCodebookRowsBf16(const uint16_t *codebook,
                                              const int32_t *ids, void *out,
                                              int vocab, int rank, int n,
                                              int out_is_f32,
                                              cudaStream_t stream) {
  if (!codebook || !ids || !out || vocab <= 0 || rank <= 0 || n <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t total = static_cast<size_t>(n) * rank;
  const unsigned grid = static_cast<unsigned>((total + 255) / 256);
  gather_codebook_rows_bf16_kernel<<<grid, 256, 0, stream>>>(
      codebook, ids, out, vocab, rank, n, out_is_f32);
  return static_cast<int>(cudaGetLastError());
}

} // extern "C"
