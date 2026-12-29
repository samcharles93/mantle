#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "k4_dot.h"
#include "k6_dot.h"
#include "pdl.h"
#include "q8_dot.h"
#include "table_dot.h"

// Two-stage 2-bit LM head screening for greedy argmax.
//
// Stage 1 builds an on-device 2-bit proxy of the output head (2.5 bits/weight:
// four uniform levels centered at 1.5 with one fp16 scale per 32-weight group,
// packed in coalesced 32-row tiles). Each decode step screens every row against
// the already-quantized int8 activation via `__dp4a`, keeping the top
// `SCREEN_K_PER_TILE` rows per 32-row tile.
//
// Stage 2 deterministically collects all candidates within `SCREEN_DELTA` logit
// units of the approximate maximum (capped at `SCREEN_MAX_CAND` via an 8-pass
// radix select so the set never depends on thread arrival order), rescores only
// those rows with the head's exact weight arithmetic (`qd_row_dot`,
// `qd_k4_rows_dot`, `qd_table_row_dot`, or BF16->F32), and writes the argmax
// token id (lowest row on a tie).

namespace {

constexpr int SCREEN_TILE_ROWS = 32;
constexpr int SCREEN_K_PER_TILE = 4;
constexpr int SCREEN_MAX_CAND = 128;
constexpr int SCREEN_BATCH_MAX_ROWS = 16;
constexpr int SCREEN_BATCH_MAX_TOPK = 2048;
constexpr int SCREEN_BATCH_TILE_K = 512;
constexpr float SCREEN_DELTA = 8.0f;
constexpr float SCREEN_TOPK_DELTA = 12.0f;

__host__ __device__ __forceinline__ int screen_tiles(int n_rows) {
  return (n_rows + SCREEN_TILE_ROWS - 1) / SCREEN_TILE_ROWS;
}

// Quantization level (0..3) representing (level - 1.5) * sh.
__device__ __forceinline__ int screen_level(float w, float sh) {
  return min(3, max(0, static_cast<int>(floorf(w / sh + 2.0f))));
}

// Fits one 32-weight group to four levels with MSE search across six candidate
// steps, then unshrinks the stored fp16 scale by sqrt(|w|^2 / <w, w_hat>) so
// approximate logits match the scale of exact logits.
__device__ __forceinline__ __half screen_fit_group(const float *w,
                                                   float &sh_out) {
  float amax = 1e-9f;
#pragma unroll
  for (int l = 0; l < 32; ++l)
    amax = fmaxf(amax, fabsf(w[l]));
  float best_s = amax / 1.5f;
  float best_e = INFINITY;
#pragma unroll
  for (int t = 0; t < 6; ++t) {
    const float s = (amax / 1.5f) * (1.0f - 0.1f * static_cast<float>(t));
    const float sh = __half2float(__float2half(s));
    if (sh <= 0.0f)
      continue;
    float e = 0.0f;
    for (int l = 0; l < 32; ++l) {
      const float r = (static_cast<float>(screen_level(w[l], sh)) - 1.5f) * sh -
                      w[l];
      e = fmaf(r, r, e);
    }
    if (e < best_e) {
      best_e = e;
      best_s = s;
    }
  }
  __half hs = __float2half(best_s);
  const float sh = __half2float(hs);
  sh_out = (sh > 0.0f) ? sh : 1e-9f;
  float ww = 0.0f;
  float wr = 0.0f;
  for (int l = 0; l < 32; ++l) {
    const float r =
        (static_cast<float>(screen_level(w[l], sh_out)) - 1.5f) * sh_out;
    ww = fmaf(w[l], w[l], ww);
    wr = fmaf(w[l], r, wr);
  }
  if (wr > 0.0f) {
    hs = __float2half(sh_out * sqrtf(ww / wr));
  }
  return hs;
}

__device__ __forceinline__ void screen_pack_group(const float *w, int row,
                                                  int g, int nw4,
                                                  uint4 *__restrict__ wq,
                                                  uint16_t *__restrict__ sc) {
  float sh;
  const __half hs = screen_fit_group(w, sh);
  const int tile = row >> 5;
  const int lane = row & 31;
  const int w4 = g >> 1;
  const int h = g & 1;
  uint32_t words[2] = {0u, 0u};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
#pragma unroll
      for (int bb = 0; bb < 4; ++bb) {
        const int lv = screen_level(w[c * 16 + 4 * ii + bb], sh);
        words[c] |= static_cast<uint32_t>(lv) << (8 * bb + 2 * ii);
      }
    }
  }
  const size_t base = (static_cast<size_t>(tile) * nw4 + w4) * 32 + lane;
  uint32_t *wd = reinterpret_cast<uint32_t *>(wq) + base * 4 + 2 * h;
  wd[0] = words[0];
  wd[1] = words[1];
  sc[base * 2 + h] = __half_as_ushort(hs);
}

// Per-format weight group loaders for packing.
struct ScreenQ8Packer {
  const int8_t *q;
  const float *scales;
  int blocks_per_row;

  __device__ __forceinline__ void load(int row, int g, float w[32]) const {
    const size_t blk = static_cast<size_t>(row) * blocks_per_row + g;
    const float d = __ldg(scales + blk);
    const int8_t *src = q + blk * 32;
#pragma unroll
    for (int l = 0; l < 32; ++l)
      w[l] = d * static_cast<float>(__ldg(src + l));
  }
};

template <int BITS>
struct ScreenKPacker {
  const uint8_t *q;
  const uint16_t *super_scales;
  const uint8_t *sub_scales;
  int blocks_per_row;
  int super_blocks_per_row;

  __device__ __forceinline__ void load(int row, int g, float w[32]) const {
    const size_t row_blk = static_cast<size_t>(row) * blocks_per_row + g;
    const uint8_t u6 = __ldg(sub_scales + row_blk) & 0x3Fu;
    const float sup = __half2float(__ushort_as_half(
        __ldg(super_scales + static_cast<size_t>(row) * super_blocks_per_row +
              (g >> 3))));
    const float s = sup * static_cast<float>(u6) * (1.0f / 32.0f);
    if constexpr (BITS == 6) {
      const uint8_t *src = q + row_blk * QD_K6_BLOCK_BYTES;
#pragma unroll
      for (int l = 0; l < 32; ++l)
        w[l] = s * static_cast<float>(qd_k6_weight1(src, l));
    } else {
      const uint8_t *src = q + row_blk * 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint8_t packed = __ldg(src + i);
        const int n0 = packed & 0x0F;
        const int n1 = packed >> 4;
        w[2 * i] = s * static_cast<float>((n0 & 8) ? (n0 - 16) : n0);
        w[2 * i + 1] = s * static_cast<float>((n1 & 8) ? (n1 - 16) : n1);
      }
    }
  }
};

struct ScreenNq4Packer {
  const uint8_t *q;
  const uint16_t *scales;
  int blocks_per_row;
  int groups_per_row;
  int gshift;

  __device__ __forceinline__ void load(int row, int g, float w[32]) const {
    const float s = table_bf16_to_f32(
        __ldg(scales + static_cast<size_t>(row) * groups_per_row + (g >> gshift)));
    const uint8_t *src =
        q + (static_cast<size_t>(row) * blocks_per_row + g) * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t packed = __ldg(src + i);
      w[2 * i] = s * static_cast<float>(nq4_level1(packed));
      w[2 * i + 1] = s * static_cast<float>(nq4_level1(packed >> 4));
    }
  }
};

struct ScreenAq4Packer {
  const uint8_t *codes;
  const uint16_t *scales;
  const uint16_t *bias;
  int blocks_per_row;
  int groups_per_row;
  int group;
  int form;

  __device__ __forceinline__ void load(int row, int g, float w[32]) const {
    const int grp = (g << 5) / group;
    const size_t si = static_cast<size_t>(row) * groups_per_row + grp;
    const float a = __half2float(__ushort_as_half(__ldg(scales + si)));
    const float raw_b = __half2float(__ushort_as_half(__ldg(bias + si)));
    const float b = (form == 0) ? raw_b * a : raw_b;
    const uint8_t *src =
        codes + (static_cast<size_t>(row) * blocks_per_row + g) * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t packed = __ldg(src + i);
      w[2 * i] = fmaf(static_cast<float>(packed & 0x0F), a, b);
      w[2 * i + 1] = fmaf(static_cast<float>(packed >> 4), a, b);
    }
  }
};

struct ScreenBf16Packer {
  const uint16_t *weights;
  int stride;

  __device__ __forceinline__ void load(int row, int g, float w[32]) const {
    const uint16_t *src =
        weights + static_cast<size_t>(row) * stride + static_cast<size_t>(g) * 32;
#pragma unroll
    for (int l = 0; l < 32; ++l)
      w[l] = table_bf16_to_f32(__ldg(src + l));
  }
};

template <typename Packer>
__global__ void lm_head_screen_pack_kernel(Packer packer, int n_rows, int cols,
                                           uint4 *__restrict__ wq,
                                           uint16_t *__restrict__ sc) {
  const int nb = cols >> 5;
  const int nw4 = cols >> 6;
  const size_t total = static_cast<size_t>(n_rows) * nb;
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int row = static_cast<int>(idx / nb);
  const int g = static_cast<int>(idx - static_cast<size_t>(row) * nb);
  float w[32];
  packer.load(row, g, w);
  screen_pack_group(w, row, g, nw4, wq, sc);
}

// Stage 1: score every 32-row tile against the pre-quantized int8 activation
// (`xq`, `xs`) and write each tile's top `SCREEN_K_PER_TILE` candidates.
// Dynamic shared memory layout:
//   int   xi[cols / 4]       (cols bytes)
//   float xdd[cols / 32]     (cols / 8 bytes)
//   float xs_sum[cols / 32]  (cols / 8 bytes)
//   float red[4][32]         (512 bytes)
__global__ void __launch_bounds__(128)
lm_head_screen_score_kernel(const uint4 *__restrict__ wq,
                            const uint32_t *__restrict__ sc,
                            const int8_t *__restrict__ xq,
                            const float *__restrict__ xs, int n_rows, int cols,
                            float logit_scale, float2 *__restrict__ cand) {
  extern __shared__ char smem[];
  const int nb = cols >> 5;
  const int nw4 = cols >> 6;
  const int nw = nw4 >> 2;
  int *xi = reinterpret_cast<int *>(smem);
  float *xdd = reinterpret_cast<float *>(xi + (cols >> 2));
  float *xs_sum = xdd + nb;
  float *red = xs_sum + nb;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = blockIdx.x;
  const int row = tile * SCREEN_TILE_ROWS + lane;

  MANTLE_PDL_WAIT();

  const int *xq_i32 = reinterpret_cast<const int *>(xq);
  for (int i = tid; i < (cols >> 2); i += 128)
    xi[i] = __ldg(xq_i32 + i);
  __syncthreads();

  for (int g = tid; g < nb; g += 128) {
    const int *q = xi + g * 8;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sum = __dp4a(0x01010101, q[i], sum);
    const float d8 = __ldg(xs + g);
    xdd[g] = d8;
    xs_sum[g] = d8 * static_cast<float>(sum);
  }
  __syncthreads();

  const size_t base =
      (static_cast<size_t>(tile) * nw4 + static_cast<size_t>(warp) * nw) * 32 +
      lane;
  float acc = 0.0f;
#pragma unroll 4
  for (int j = 0; j < nw; ++j) {
    const uint4 w = __ldcs(wq + base + static_cast<size_t>(j) * 32);
    const uint32_t s = __ldcs(sc + base + static_cast<size_t>(j) * 32);
    const int w4 = warp * nw + j;
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int g = 2 * w4 + h;
      int dot = 0;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint32_t v = ww[2 * h + c];
        const int4 x0 = *reinterpret_cast<const int4 *>(&xi[g * 8 + c * 4]);
        dot = __dp4a(static_cast<int>(v & 0x03030303u), x0.x, dot);
        dot = __dp4a(static_cast<int>((v >> 2) & 0x03030303u), x0.y, dot);
        dot = __dp4a(static_cast<int>((v >> 4) & 0x03030303u), x0.z, dot);
        dot = __dp4a(static_cast<int>((v >> 6) & 0x03030303u), x0.w, dot);
      }
      const unsigned short raw_s =
          static_cast<unsigned short>(h ? (s >> 16) : (s & 0xffffu));
      const float sg = __half2float(__ushort_as_half(raw_s));
      acc = fmaf(sg, fmaf(xdd[g], static_cast<float>(dot), -1.5f * xs_sum[g]),
                 acc);
    }
  }
  red[warp * 32 + lane] = acc;
  __syncthreads();
  if (warp != 0)
    return;

  const float ninf = __int_as_float(0xff800000);
  float v = (row < n_rows)
                ? (red[lane] + red[32 + lane] + red[64 + lane] +
                   red[96 + lane]) *
                      logit_scale
                : ninf;
#pragma unroll
  for (int k = 0; k < SCREEN_K_PER_TILE; ++k) {
    float bv = v;
    int bi = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      cand[static_cast<size_t>(tile) * SCREEN_K_PER_TILE + k] =
          make_float2(bv, __int_as_float(tile * SCREEN_TILE_ROWS + bi));
    }
    if (lane == bi)
      v = ninf;
  }
}

struct ScreenFinalShared {
  float wmax[16];
  int list[SCREEN_MAX_CAND];
  float ex[SCREEN_MAX_CAND];
  int hist[256];
  unsigned long long want;
  int cnt;
  int need;
};

__device__ __forceinline__ unsigned long long screen_cand_key(float2 c) {
  const unsigned u = __float_as_uint(c.x);
  const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (static_cast<unsigned long long>(o) << 32) |
         static_cast<unsigned>(0xffffffffu -
                               static_cast<unsigned>(__float_as_int(c.y)));
}

__device__ __forceinline__ unsigned long long
screen_kth_key(ScreenFinalShared &f, int nc, const float2 *__restrict__ cand,
               float m, float delta) {
  const int tid = threadIdx.x;
  const float ninf = __int_as_float(0xff800000);
  if (tid == 0) {
    f.want = 0ull;
    f.need = SCREEN_MAX_CAND;
  }
  __syncthreads();
  unsigned long long mask = 0ull;
  for (int shift = 56; shift >= 0; shift -= 8) {
    if (tid < 256)
      f.hist[tid] = 0;
    __syncthreads();
    const unsigned long long want = f.want;
    for (int i = tid; i < nc; i += 512) {
      const float2 c = __ldcg(&cand[i]);
      if (c.x > ninf && c.x >= m - delta) {
        const unsigned long long k = screen_cand_key(c);
        if ((k & mask) == want)
          atomicAdd(&f.hist[(k >> shift) & 255u], 1);
      }
    }
    __syncthreads();
    if (tid == 0) {
      for (int b = 255; b >= 0; --b) {
        if (f.hist[b] >= f.need) {
          f.want |= static_cast<unsigned long long>(b) << shift;
          break;
        }
        f.need -= f.hist[b];
      }
    }
    mask |= 255ull << shift;
    __syncthreads();
  }
  return f.want;
}

template <bool TOPK>
__device__ __forceinline__ int screen_collect(ScreenFinalShared &f, int n_tiles,
                                              const float2 *__restrict__ cand,
                                              int32_t *__restrict__ out_buf) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nc = n_tiles * SCREEN_K_PER_TILE;
  const float ninf = __int_as_float(0xff800000);

  if (tid == 0)
    f.cnt = 0;
  float m = ninf;
  for (int i = tid; i < nc; i += 512)
    m = fmaxf(m, __ldcg(&cand[i].x));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0)
    f.wmax[warp] = m;
  __syncthreads();
  m = f.wmax[0];
#pragma unroll
  for (int i = 1; i < 16; ++i)
    m = fmaxf(m, f.wmax[i]);
  if (m == ninf) {
    if (tid == 0)
      *out_buf = 0;
    return 0;
  }

  // Scale the screening window with large pre-softcap logit magnitudes so 2-bit
  // relative error on models with softcapping (e.g. Gemma 3/4) still keeps the
  // exact candidates inside the set. Top-K mode uses a wider base floor to
  // retain the tail for temperature/top-p sampling and repetition penalties.
  constexpr float kBaseDelta = TOPK ? SCREEN_TOPK_DELTA : SCREEN_DELTA;
  const float delta = fmaxf(kBaseDelta, 0.25f * fabsf(m));

  for (int i = tid; i < nc; i += 512) {
    const float2 c = __ldcg(&cand[i]);
    if (c.x > ninf && c.x >= m - delta) {
      const int p = atomicAdd(&f.cnt, 1);
      if (p < SCREEN_MAX_CAND)
        f.list[p] = __float_as_int(c.y);
    }
  }
  __syncthreads();
  const int total = f.cnt;
  if (total > SCREEN_MAX_CAND) {
    const unsigned long long kth = screen_kth_key(f, nc, cand, m, delta);
    if (tid == 0)
      f.cnt = 0;
    __syncthreads();
    for (int i = tid; i < nc; i += 512) {
      const float2 c = __ldcg(&cand[i]);
      if (c.x > ninf && c.x >= m - delta && screen_cand_key(c) >= kth) {
        const int p = atomicAdd(&f.cnt, 1);
        if (p < SCREEN_MAX_CAND)
          f.list[p] = __float_as_int(c.y);
      }
    }
    __syncthreads();
  }

  const int n = (total < SCREEN_MAX_CAND) ? total : SCREEN_MAX_CAND;
  int row = 0;
  int rank = 0;
  if (tid < n) {
    row = f.list[tid];
    for (int j = 0; j < n; ++j)
      rank += (f.list[j] < row);
  }
  __syncthreads();
  if (tid < n)
    f.list[rank] = row;
  __syncthreads();
  return n;
}

// Per-format exact row rescorers, reusing Mantle's production row-dot helpers.
struct ScreenQ8Rescorer {
  const int8_t *q;
  const float *scales;
  const int8_t *xq;
  const float *xs;
  int blocks_per_row;
  int cols;

  __device__ __forceinline__ float score(int row, int lane) const {
    const int full_blocks = min(blocks_per_row, cols >> 5);
    const float partial = qd_row_dot<false>(
        q, scales, xq, xs, static_cast<size_t>(row) * blocks_per_row,
        full_blocks, blocks_per_row, cols, lane);
    return qd_warp_reduce_sum(partial);
  }
};

template <int BITS>
struct ScreenKRescorer {
  const uint8_t *q;
  const uint16_t *super_scales;
  const uint8_t *sub_scales;
  const int8_t *xq;
  const float *xs;
  int n_rows;
  int blocks_per_row;
  int cols;

  __device__ __forceinline__ float score(int row, int lane) const {
    const int full_blocks = min(blocks_per_row, cols >> 5);
    float sum[1];
    if constexpr (BITS == 6) {
      qd_k6_rows_dot<1>(q, super_scales, sub_scales, xq, xs, row, n_rows,
                        blocks_per_row, full_blocks, cols, lane, sum);
    } else {
      qd_k4_rows_dot<1>(q, super_scales, sub_scales, xq, xs, row, n_rows,
                        blocks_per_row, full_blocks, cols, lane, sum);
    }
    return qd_warp_reduce_sum(sum[0]);
  }
};

struct ScreenNq4Rescorer {
  QuantDecodeTableSeg seg;
  const int8_t *xq;
  const float *xs;
  int blocks_per_row;
  int cols;

  __device__ __forceinline__ float score(int row, int lane) const {
    const float partial = qd_table_row_dot<Nq4Format>(
        seg, row, xq, xs, blocks_per_row, cols, lane);
    return qd_warp_reduce_sum(partial);
  }
};

struct ScreenBf16Rescorer {
  const uint16_t *weights;
  const float *x;
  int stride;
  int cols;

  __device__ __forceinline__ float score(int row, int lane) const {
    const uint16_t *wrow = weights + static_cast<size_t>(row) * stride;
    float sum = 0.0f;
    for (int base = 0; base < cols; base += 256) {
      const int off = base + lane * 8;
      const uint4 wv =
          __ldg(reinterpret_cast<const uint4 *>(wrow + off));
      const float4 x0 = __ldg(reinterpret_cast<const float4 *>(x + off));
      const float4 x1 = __ldg(reinterpret_cast<const float4 *>(x + off + 4));
      sum = fmaf(table_bf16_to_f32(wv.x & 0xffffu), x0.x, sum);
      sum = fmaf(table_bf16_to_f32(wv.x >> 16), x0.y, sum);
      sum = fmaf(table_bf16_to_f32(wv.y & 0xffffu), x0.z, sum);
      sum = fmaf(table_bf16_to_f32(wv.y >> 16), x0.w, sum);
      sum = fmaf(table_bf16_to_f32(wv.z & 0xffffu), x1.x, sum);
      sum = fmaf(table_bf16_to_f32(wv.z >> 16), x1.y, sum);
      sum = fmaf(table_bf16_to_f32(wv.w & 0xffffu), x1.z, sum);
      sum = fmaf(table_bf16_to_f32(wv.w >> 16), x1.w, sum);
    }
    return qd_warp_reduce_sum(sum);
  }
};

struct ScreenAq4Rescorer {
  const uint8_t *codes;
  const uint16_t *scales;
  const uint16_t *bias;
  const int8_t *xq;
  const float *xs;
  int blocks_per_row;
  int groups_per_row;
  int group;
  int form;
  int cols;

  __device__ __forceinline__ float score(int row, int lane) const {
    const int full_blocks = cols >> 5;
    const uint8_t *row_codes =
        codes + static_cast<size_t>(row) * blocks_per_row * 16;
    float sum = 0.0f;
    for (int blk = lane; blk < full_blocks; blk += 32) {
      const uint4 packed = __ldg(
          reinterpret_cast<const uint4 *>(row_codes + static_cast<size_t>(blk) * 16));
      uint4 w_lo, w_hi;
      auto unpack = [](uint32_t w, uint32_t &lo, uint32_t &hi) {
        const uint32_t even = w & 0x0F0F0F0Fu;
        const uint32_t odd = (w >> 4) & 0x0F0F0F0Fu;
        lo = __byte_perm(even, odd, 0x5140);
        hi = __byte_perm(even, odd, 0x7362);
      };
      unpack(packed.x, w_lo.x, w_lo.y);
      unpack(packed.y, w_lo.z, w_lo.w);
      unpack(packed.z, w_hi.x, w_hi.y);
      unpack(packed.w, w_hi.z, w_hi.w);
      const int8_t *xb = xq + static_cast<size_t>(blk) * 32;
      const uint4 x_lo = *reinterpret_cast<const uint4 *>(xb);
      const uint4 x_hi = *reinterpret_cast<const uint4 *>(xb + 16);
      const int dot = qd_dot16(w_lo, x_lo) + qd_dot16(w_hi, x_hi);
      const int ones = 0x01010101;
      int xs_i = __dp4a(ones, static_cast<int>(x_lo.x), 0);
      xs_i = __dp4a(ones, static_cast<int>(x_lo.y), xs_i);
      xs_i = __dp4a(ones, static_cast<int>(x_lo.z), xs_i);
      xs_i = __dp4a(ones, static_cast<int>(x_lo.w), xs_i);
      xs_i = __dp4a(ones, static_cast<int>(x_hi.x), xs_i);
      xs_i = __dp4a(ones, static_cast<int>(x_hi.y), xs_i);
      xs_i = __dp4a(ones, static_cast<int>(x_hi.z), xs_i);
      xs_i = __dp4a(ones, static_cast<int>(x_hi.w), xs_i);
      const size_t si =
          static_cast<size_t>(row) * groups_per_row + (blk << 5) / group;
      const float a = __half2float(__ushort_as_half(__ldg(scales + si)));
      const float raw_b = __half2float(__ushort_as_half(__ldg(bias + si)));
      const float b = (form == 0) ? raw_b * a : raw_b;
      sum = fmaf(__ldg(xs + blk),
                 a * static_cast<float>(dot) + b * static_cast<float>(xs_i),
                 sum);
    }
    return qd_warp_reduce_sum(sum);
  }
};

template <typename Rescorer, bool TOPK>
__global__ void __launch_bounds__(512)
lm_head_screen_final_kernel(Rescorer rescorer, int n_tiles,
                            const float2 *__restrict__ cand, float logit_scale,
                            float softcap, int32_t *__restrict__ out_buf) {
  __shared__ ScreenFinalShared f;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  MANTLE_PDL_WAIT();

  const int n = screen_collect<TOPK>(f, n_tiles, cand, out_buf);
  if (n == 0)
    return;

  for (int c = warp; c < n; c += 16) {
    float y = rescorer.score(f.list[c], lane);
    if (lane == 0) {
      if (logit_scale != 1.0f)
        y *= logit_scale;
      if (softcap > 0.0f)
        y = softcap * tanhf(y / softcap);
      f.ex[c] = y;
    }
  }
  __syncthreads();

  if constexpr (TOPK) {
    if (tid == 0)
      out_buf[0] = n;
    for (int c = tid; c < n; c += 512) {
      out_buf[1 + 2 * c] = f.list[c];
      out_buf[1 + 2 * c + 1] = __float_as_int(f.ex[c]);
    }
    return;
  }

  if (warp != 0)
    return;
  const float ninf = __int_as_float(0xff800000);
  float bv = ninf;
  int bi = 0x7fffffff;
  for (int c = lane; c < n; c += 32) {
    const float ev = f.ex[c];
    const int row = f.list[c];
    if (ev > bv || (ev == bv && row < bi)) {
      bv = ev;
      bi = row;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0)
    *out_buf = (bi < 0x7fffffff) ? bi : 0;
}

__device__ __forceinline__ uint64_t screen_batch_pack_key(float score,
                                                          int idx) {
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

// Batched Stage 1: evaluates up to 16 activation rows against each 32-row 2-bit
// proxy tile using a 512-col K-chunked shared buffer (10.5 KiB static shmem).
__global__ void __launch_bounds__(128)
lm_head_screen_batch_score_kernel(const uint4 *__restrict__ wq,
                                  const uint32_t *__restrict__ sc,
                                  const int8_t *__restrict__ xq,
                                  const float *__restrict__ xs, int n_rows,
                                  int cols, int batch_rows, float logit_scale,
                                  float *__restrict__ scores_out) {
  __shared__ int xi[SCREEN_BATCH_MAX_ROWS][SCREEN_BATCH_TILE_K / 4];
  __shared__ float xdd[SCREEN_BATCH_MAX_ROWS][SCREEN_BATCH_TILE_K / 32];
  __shared__ float xs_sum[SCREEN_BATCH_MAX_ROWS][SCREEN_BATCH_TILE_K / 32];
  __shared__ float red[4][32];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = blockIdx.x;
  const int row = tile * SCREEN_TILE_ROWS + lane;
  const int nb = cols >> 5;
  const int nw4 = cols >> 6;

  MANTLE_PDL_WAIT();

  float acc[SCREEN_BATCH_MAX_ROWS];
#pragma unroll
  for (int r = 0; r < SCREEN_BATCH_MAX_ROWS; ++r)
    acc[r] = 0.0f;

  for (int k0 = 0; k0 < cols; k0 += SCREEN_BATCH_TILE_K) {
    const int chunk_cols = min(SCREEN_BATCH_TILE_K, cols - k0);
    const int chunk_ints = chunk_cols >> 2;
    const int chunk_nb = chunk_cols >> 5;
    const int chunk_nw4 = chunk_cols >> 6;

    for (int r = 0; r < batch_rows; ++r) {
      const int *xq_r =
          reinterpret_cast<const int *>(xq + static_cast<size_t>(r) * cols + k0);
      for (int i = tid; i < chunk_ints; i += 128)
        xi[r][i] = __ldg(xq_r + i);
    }
    __syncthreads();

    const int total_g = batch_rows * chunk_nb;
    for (int idx = tid; idx < total_g; idx += 128) {
      const int r = idx / chunk_nb;
      const int g = idx - r * chunk_nb;
      const int *q = &xi[r][g * 8];
      int sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        sum = __dp4a(0x01010101, q[i], sum);
      const float d8 =
          __ldg(xs + static_cast<size_t>(r) * nb + (k0 >> 5) + g);
      xdd[r][g] = d8;
      xs_sum[r][g] = d8 * static_cast<float>(sum);
    }
    __syncthreads();

    for (int w4_local = warp; w4_local < chunk_nw4; w4_local += 4) {
      const int w4 = (k0 >> 6) + w4_local;
      const size_t w_off = (static_cast<size_t>(tile) * nw4 + w4) * 32 + lane;
      const uint4 w = __ldcs(wq + w_off);
      const uint32_t s = __ldcs(sc + w_off);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      for (int r = 0; r < batch_rows; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int g = 2 * w4_local + h;
          int dot = 0;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const uint32_t v = ww[2 * h + c];
            const int4 x0 =
                *reinterpret_cast<const int4 *>(&xi[r][g * 8 + c * 4]);
            dot = __dp4a(static_cast<int>(v & 0x03030303u), x0.x, dot);
            dot = __dp4a(static_cast<int>((v >> 2) & 0x03030303u), x0.y, dot);
            dot = __dp4a(static_cast<int>((v >> 4) & 0x03030303u), x0.z, dot);
            dot = __dp4a(static_cast<int>((v >> 6) & 0x03030303u), x0.w, dot);
          }
          const unsigned short raw_s =
              static_cast<unsigned short>(h ? (s >> 16) : (s & 0xffffu));
          const float sg = __half2float(__ushort_as_half(raw_s));
          acc[r] = fmaf(
              sg,
              fmaf(xdd[r][g], static_cast<float>(dot), -1.5f * xs_sum[r][g]),
              acc[r]);
        }
      }
    }
    __syncthreads();
  }

  for (int r = 0; r < batch_rows; ++r) {
    red[warp][lane] = acc[r];
    __syncthreads();
    if (warp == 0 && row < n_rows) {
      const float val =
          (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]) *
          logit_scale;
      scores_out[static_cast<size_t>(r) * n_rows + row] = val;
    }
    __syncthreads();
  }
}

// Batched Stage 2: deterministic 8-pass radix select + bitonic sort for
// top_k <= 2048 per batch row (~18 KiB static shmem).
__global__ void __launch_bounds__(256)
lm_head_screen_batch_topk_select_kernel(const float *__restrict__ scores,
                                        int n_rows, int top_k,
                                        int32_t *__restrict__ out_ids) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ int bins[256];
  __shared__ uint64_t cutoff;
  __shared__ int rank;
  __shared__ float s_vals[SCREEN_BATCH_MAX_TOPK];
  __shared__ int32_t s_ids[SCREEN_BATCH_MAX_TOPK];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float *row_scores = scores + static_cast<size_t>(row) * n_rows;
  int32_t *row_out = out_ids + static_cast<size_t>(row) * top_k;

  MANTLE_PDL_WAIT();

  if (n_rows <= top_k) {
    for (int i = tid; i < n_rows; i += 256) {
      s_vals[i] = __ldg(row_scores + i);
      s_ids[i] = i;
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      cutoff = 0ull;
      rank = top_k;
    }
    __syncthreads();

    uint64_t mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
      bins[tid] = 0;
      __syncthreads();
      const uint64_t prefix = cutoff;
      const int target = rank;
      for (int i = tid; i < n_rows; i += 256) {
        const uint64_t key = screen_batch_pack_key(__ldg(row_scores + i), i);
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
    for (int base = 0; base < n_rows; base += 256) {
      const int i = base + tid;
      const float v = (i < n_rows) ? __ldg(row_scores + i) : -INFINITY;
      const int take =
          (i < n_rows && screen_batch_pack_key(v, i) >= final_cutoff) ? 1 : 0;
      int offset = 0;
      int total = 0;
      Scan(temp).ExclusiveSum(take, offset, total);
      if (take && (written + offset) < top_k) {
        const int slot = written + offset;
        s_vals[slot] = v;
        s_ids[slot] = i;
      }
      written += total;
      __syncthreads();
    }
  }

  int n_pow2 = 1;
  while (n_pow2 < top_k)
    n_pow2 <<= 1;
  for (int i = top_k + tid; i < n_pow2; i += 256) {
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
        const uint64_t ki = screen_batch_pack_key(s_vals[i], s_ids[i]);
        const uint64_t kj = screen_batch_pack_key(s_vals[j], s_ids[j]);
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

  for (int i = tid; i < top_k; i += 256)
    row_out[i] = s_ids[i];
}

static inline size_t score_smem_bytes(int cols) {
  const int nb = cols >> 5;
  return static_cast<size_t>(cols) + static_cast<size_t>(nb) * 2 * sizeof(float) +
         4 * 32 * sizeof(float);
}

static inline bool screen_shape_valid(int n_rows, int cols) {
  return n_rows > 0 && cols >= 256 && (cols & 255) == 0 && cols <= 16384;
}

template <typename Packer>
static inline int launch_pack(Packer packer, int n_rows, int cols, void *wq,
                              void *sc, cudaStream_t stream) {
  if (!screen_shape_valid(n_rows, cols) || !wq || !sc)
    return static_cast<int>(cudaErrorInvalidValue);
  const int nb = cols >> 5;
  const size_t total = static_cast<size_t>(n_rows) * nb;
  const unsigned grid = static_cast<unsigned>((total + 255) / 256);
  lm_head_screen_pack_kernel<<<grid, 256, 0, stream>>>(
      packer, n_rows, cols, reinterpret_cast<uint4 *>(wq),
      reinterpret_cast<uint16_t *>(sc));
  return static_cast<int>(cudaGetLastError());
}

template <typename Rescorer>
static inline int launch_screen(const void *wq, const void *sc,
                                const int8_t *xq, const float *xs, int n_rows,
                                int cols, float logit_scale, float softcap,
                                int emit_topk, void *cand_scratch,
                                Rescorer rescorer, int32_t *out_buf,
                                cudaStream_t stream) {
  if (!screen_shape_valid(n_rows, cols) || !wq || !sc || !xq || !xs ||
      !cand_scratch || !out_buf || !(logit_scale > 0.0f))
    return static_cast<int>(cudaErrorInvalidValue);
  const int tiles = screen_tiles(n_rows);
  const size_t smem = score_smem_bytes(cols);
  float2 *cand = reinterpret_cast<float2 *>(cand_scratch);
  cudaError_t err = mantle_launch_pdl(
      stream, dim3(static_cast<unsigned>(tiles)), dim3(128), smem,
      lm_head_screen_score_kernel, reinterpret_cast<const uint4 *>(wq),
      reinterpret_cast<const uint32_t *>(sc), xq, xs, n_rows, cols,
      logit_scale, cand);
  if (err != cudaSuccess)
    return static_cast<int>(err);
  if (emit_topk) {
    err = mantle_launch_pdl(stream, dim3(1), dim3(512), 0,
                            lm_head_screen_final_kernel<Rescorer, true>,
                            rescorer, tiles, static_cast<const float2 *>(cand),
                            logit_scale, softcap, out_buf);
  } else {
    err = mantle_launch_pdl(stream, dim3(1), dim3(512), 0,
                            lm_head_screen_final_kernel<Rescorer, false>,
                            rescorer, tiles, static_cast<const float2 *>(cand),
                            logit_scale, softcap, out_buf);
  }
  return static_cast<int>(err);
}

template <int BITS>
static inline int launch_pack_k(const uint8_t *q, const uint16_t *super_scales,
                                const uint8_t *sub_scales, int n_rows,
                                int blocks_per_row, int cols, void *wq,
                                void *sc, cudaStream_t stream) {
  if (!q || !super_scales || !sub_scales || blocks_per_row < (cols >> 5))
    return static_cast<int>(cudaErrorInvalidValue);
  const int super_blocks_per_row = (blocks_per_row + 7) >> 3;
  return launch_pack(ScreenKPacker<BITS>{q, super_scales, sub_scales,
                                         blocks_per_row, super_blocks_per_row},
                     n_rows, cols, wq, sc, stream);
}

template <int BITS>
static inline int launch_screen_k(
    const void *wq, const void *sc, const uint8_t *q,
    const uint16_t *super_scales, const uint8_t *sub_scales, const int8_t *xq,
    const float *xs, int n_rows, int blocks_per_row, int cols,
    float logit_scale, float softcap, int emit_topk, void *cand_scratch,
    int32_t *out_buf, cudaStream_t stream) {
  if (!q || !super_scales || !sub_scales || blocks_per_row < (cols >> 5))
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_screen(
      wq, sc, xq, xs, n_rows, cols, logit_scale, softcap, emit_topk,
      cand_scratch,
      ScreenKRescorer<BITS>{q, super_scales, sub_scales, xq, xs, n_rows,
                            blocks_per_row, cols},
      out_buf, stream);
}

} // namespace

extern "C" {

__host__ int mantleCudaLmHeadScreenPackQ8(const int8_t *q, const float *scales,
                                          int n_rows, int blocks_per_row,
                                          int cols, void *wq, void *sc,
                                          cudaStream_t stream) {
  if (!q || !scales || blocks_per_row < (cols >> 5))
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_pack(ScreenQ8Packer{q, scales, blocks_per_row}, n_rows, cols,
                     wq, sc, stream);
}

__host__ int mantleCudaLmHeadScreenPackK4(const uint8_t *q,
                                          const uint16_t *super_scales,
                                          const uint8_t *sub_scales, int n_rows,
                                          int blocks_per_row, int cols,
                                          void *wq, void *sc,
                                          cudaStream_t stream) {
  return launch_pack_k<4>(q, super_scales, sub_scales, n_rows, blocks_per_row,
                          cols, wq, sc, stream);
}

__host__ int mantleCudaLmHeadScreenPackK6(const uint8_t *q,
                                          const uint16_t *super_scales,
                                          const uint8_t *sub_scales, int n_rows,
                                          int blocks_per_row, int cols,
                                          void *wq, void *sc,
                                          cudaStream_t stream) {
  return launch_pack_k<6>(q, super_scales, sub_scales, n_rows, blocks_per_row,
                          cols, wq, sc, stream);
}

__host__ int mantleCudaLmHeadScreenPackNq4(const uint8_t *q,
                                           const uint16_t *scales, int n_rows,
                                           int blocks_per_row,
                                           int groups_per_row, int gshift,
                                           int cols, void *wq, void *sc,
                                           cudaStream_t stream) {
  if (!q || !scales || blocks_per_row < (cols >> 5) || groups_per_row <= 0 ||
      gshift < 0 || gshift > 2)
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_pack(
      ScreenNq4Packer{q, scales, blocks_per_row, groups_per_row, gshift},
      n_rows, cols, wq, sc, stream);
}

__host__ int mantleCudaLmHeadScreenPackAq4(
    const uint8_t *codes, const uint16_t *scales, const uint16_t *bias,
    int n_rows, int blocks_per_row, int groups_per_row, int group, int form,
    int cols, void *wq, void *sc, cudaStream_t stream) {
  if (!codes || !scales || !bias || blocks_per_row < (cols >> 5) ||
      groups_per_row <= 0 || group <= 0 || (group % 32) != 0 ||
      (form != 0 && form != 1))
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_pack(
      ScreenAq4Packer{codes, scales, bias, blocks_per_row, groups_per_row,
                      group, form},
      n_rows, cols, wq, sc, stream);
}

__host__ int mantleCudaLmHeadScreenPackBf16(const uint16_t *weights, int n_rows,
                                            int stride, int cols, void *wq,
                                            void *sc, cudaStream_t stream) {
  if (!weights || stride < cols)
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_pack(ScreenBf16Packer{weights, stride}, n_rows, cols, wq, sc,
                     stream);
}

__host__ int mantleCudaLmHeadScreenTop1Q8(const void *wq, const void *sc,
                                          const int8_t *q, const float *scales,
                                          const int8_t *xq, const float *xs,
                                          int n_rows, int blocks_per_row,
                                          int cols, float logit_scale,
                                          float softcap, int emit_topk,
                                          void *cand_scratch, int32_t *out_buf,
                                          cudaStream_t stream) {
  if (!q || !scales || blocks_per_row < (cols >> 5))
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_screen(wq, sc, xq, xs, n_rows, cols, logit_scale, softcap,
                       emit_topk, cand_scratch,
                       ScreenQ8Rescorer{q, scales, xq, xs, blocks_per_row, cols},
                       out_buf, stream);
}

__host__ int mantleCudaLmHeadScreenTop1K4(
    const void *wq, const void *sc, const uint8_t *q,
    const uint16_t *super_scales, const uint8_t *sub_scales, const int8_t *xq,
    const float *xs, int n_rows, int blocks_per_row, int cols,
    float logit_scale, float softcap, int emit_topk, void *cand_scratch,
    int32_t *out_buf, cudaStream_t stream) {
  return launch_screen_k<4>(wq, sc, q, super_scales, sub_scales, xq, xs, n_rows,
                            blocks_per_row, cols, logit_scale, softcap,
                            emit_topk, cand_scratch, out_buf, stream);
}

__host__ int mantleCudaLmHeadScreenTop1K6(
    const void *wq, const void *sc, const uint8_t *q,
    const uint16_t *super_scales, const uint8_t *sub_scales, const int8_t *xq,
    const float *xs, int n_rows, int blocks_per_row, int cols,
    float logit_scale, float softcap, int emit_topk, void *cand_scratch,
    int32_t *out_buf, cudaStream_t stream) {
  return launch_screen_k<6>(wq, sc, q, super_scales, sub_scales, xq, xs, n_rows,
                            blocks_per_row, cols, logit_scale, softcap,
                            emit_topk, cand_scratch, out_buf, stream);
}

__host__ int mantleCudaLmHeadScreenTop1Nq4(
    const void *wq, const void *sc, const uint8_t *q, const uint16_t *scales,
    const int8_t *xq, const float *xs, int n_rows, int blocks_per_row,
    int groups_per_row, int gshift, int cols, float logit_scale, float softcap,
    int emit_topk, void *cand_scratch, int32_t *out_buf, cudaStream_t stream) {
  if (!q || !scales || blocks_per_row < (cols >> 5) || groups_per_row <= 0 ||
      gshift < 0 || gshift > 2)
    return static_cast<int>(cudaErrorInvalidValue);
  QuantDecodeTableSeg seg{q, scales, nullptr, nullptr, n_rows, groups_per_row,
                          gshift, TABLE_NQ4, 0};
  return launch_screen(wq, sc, xq, xs, n_rows, cols, logit_scale, softcap,
                       emit_topk, cand_scratch,
                       ScreenNq4Rescorer{seg, xq, xs, blocks_per_row, cols},
                       out_buf, stream);
}

__host__ int mantleCudaLmHeadScreenTop1Aq4(
    const void *wq, const void *sc, const uint8_t *codes,
    const uint16_t *scales, const uint16_t *bias, const int8_t *xq,
    const float *xs, int n_rows, int blocks_per_row, int groups_per_row,
    int group, int form, int cols, float logit_scale, float softcap,
    int emit_topk, void *cand_scratch, int32_t *out_buf, cudaStream_t stream) {
  if (!codes || !scales || !bias || blocks_per_row < (cols >> 5) ||
      groups_per_row <= 0 || group <= 0 || (group % 32) != 0 ||
      (form != 0 && form != 1))
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_screen(
      wq, sc, xq, xs, n_rows, cols, logit_scale, softcap, emit_topk,
      cand_scratch,
      ScreenAq4Rescorer{codes, scales, bias, xq, xs, blocks_per_row,
                        groups_per_row, group, form, cols},
      out_buf, stream);
}

__host__ int mantleCudaLmHeadScreenTop1Bf16(const void *wq, const void *sc,
                                            const uint16_t *weights,
                                            const float *x, const int8_t *xq,
                                            const float *xs, int n_rows,
                                            int stride, int cols,
                                            float logit_scale, float softcap,
                                            int emit_topk, void *cand_scratch,
                                            int32_t *out_buf,
                                            cudaStream_t stream) {
  if (!weights || !x || stride < cols)
    return static_cast<int>(cudaErrorInvalidValue);
  return launch_screen(wq, sc, xq, xs, n_rows, cols, logit_scale, softcap,
                       emit_topk, cand_scratch,
                       ScreenBf16Rescorer{weights, x, stride, cols}, out_buf,
                       stream);
}

__host__ int mantleCudaLmHeadScreenBatchTopk(
    const void *wq, const void *sc, const int8_t *xq, const float *xs,
    int n_rows, int cols, int batch_rows, int top_k, float logit_scale,
    float *scores_scratch, int32_t *out_ids, cudaStream_t stream) {
  if (!screen_shape_valid(n_rows, cols) || !wq || !sc || !xq || !xs ||
      !scores_scratch || !out_ids || batch_rows <= 0 ||
      batch_rows > SCREEN_BATCH_MAX_ROWS || top_k <= 0 ||
      top_k > SCREEN_BATCH_MAX_TOPK || top_k > n_rows ||
      !(logit_scale > 0.0f) || !isfinite(logit_scale))
    return static_cast<int>(cudaErrorInvalidValue);
  const int tiles = screen_tiles(n_rows);
  cudaError_t err = mantle_launch_pdl(
      stream, dim3(static_cast<unsigned>(tiles)), dim3(128), 0,
      lm_head_screen_batch_score_kernel, reinterpret_cast<const uint4 *>(wq),
      reinterpret_cast<const uint32_t *>(sc), xq, xs, n_rows, cols, batch_rows,
      logit_scale, scores_scratch);
  if (err != cudaSuccess)
    return static_cast<int>(err);
  err = mantle_launch_pdl(
      stream, dim3(static_cast<unsigned>(batch_rows)), dim3(256), 0,
      lm_head_screen_batch_topk_select_kernel,
      static_cast<const float *>(scores_scratch), n_rows, top_k, out_ids);
  return static_cast<int>(err);
}

} // extern "C"
