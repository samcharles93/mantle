#include <climits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "pdl.h"
#include "q8_dot.h"
#include "quant_act.h"
#include "table_format.h"

// Fast cached-int8 decode matvec (ADR-010).
//
// The exact path in softmax.cu keeps one warp per row and one 32-element block
// per lane-step, so each lane loads a single weight byte per block and folds
// fmaf(scale * q, x, sum) in float. That is the exact reference path and it is
// latency-bound: on LFM3-1.7B q8 it reaches about 115 GB/s of a 192 GB/s peak.
//
// This kernel trades bit-identity for weight bandwidth, the way llama.cpp's
// Q8_0 dot does: the activation is quantized to int8 per 32-element block, then
// the row dot is a __dp4a over four bytes at a time with 16 weight bytes per
// lane. The integer dots are exact; the float fold is per lane
// (w_scale * x_scale) * idot reduced across the warp, which is a different
// summation order from the exact kernel. The exact kernel stays in the tree and
// is the parity reference; this one is selected explicitly by the host.
//
// Layout assumptions, both checked by the host wrappers:
//   - q holds rows * blocksPerRow * 32 int8, one contiguous 32-byte block per
//     (row, block); 16-byte aligned.
//   - scales holds rows * blocksPerRow f32.
//   - xq holds blocksPerRow * 32 int8, one contiguous 32-byte block per block;
//     16-byte aligned. xs holds blocksPerRow f32.

#define QD_ROWS_PER_BLOCK 8

// Splits a single matrix row across W warps when `total_rows` cannot saturate
// the device's SMs with 1 warp/row. Keeping `blocks_per_row >= 64` preserves the
// exact 1-warp path on short rows, and 1-segment callers share the same `W` and
// K-stride order so `table_dp4a` remains bit-identical to `dp4a`.
static inline int qd_choose_warps_per_row(size_t total_rows, int blocks_per_row,
                                          int sm_count) {
  if (blocks_per_row < 64 || sm_count <= 0)
    return 1;
  const size_t target_blocks = static_cast<size_t>(sm_count) * 4;
  if ((total_rows + QD_ROWS_PER_BLOCK - 1) / QD_ROWS_PER_BLOCK >= target_blocks)
    return 1;
  if ((total_rows + 1) / 2 >= target_blocks)
    return 2;
  if (blocks_per_row >= 128 && total_rows <= static_cast<size_t>(sm_count) * 2)
    return 8;
  return 4;
}

template <int W>
__device__ __forceinline__ float qd_reduce_row_split(float partial, int lane,
                                                     int warp) {
  const float wsum = qd_warp_reduce_sum(partial);
  if constexpr (W == 1) {
    return wsum;
  } else {
    __shared__ float smem[2][W];
    const int row_in_block = warp / W;
    const int warp_in_row = warp - row_in_block * W;
    if (lane == 0)
      smem[row_in_block][warp_in_row] = wsum;
    __syncthreads();
    float total = 0.0f;
    if (warp_in_row == 0 && lane == 0) {
#pragma unroll
      for (int s = 0; s < W; s++)
        total += smem[row_in_block][s];
    }
    return total;
  }
}

#define QD_LAUNCH_SPLIT(W_VAL, TOTAL_ROWS, STREAM, KERNEL, ...)                \
  do {                                                                         \
    cudaError_t qd_err = cudaSuccess;                                          \
    switch (W_VAL) {                                                           \
      case 8: {                                                                \
        const unsigned grid = static_cast<unsigned>(TOTAL_ROWS);               \
        qd_err = mantle_launch_pdl(STREAM, grid, 8 * QD_WARP, 0, KERNEL<8>,    \
                                   __VA_ARGS__);                               \
        break;                                                                 \
      }                                                                        \
      case 4: {                                                                \
        const unsigned grid = static_cast<unsigned>(TOTAL_ROWS);               \
        qd_err = mantle_launch_pdl(STREAM, grid, 4 * QD_WARP, 0, KERNEL<4>,    \
                                   __VA_ARGS__);                               \
        break;                                                                 \
      }                                                                        \
      case 2: {                                                                \
        const unsigned grid = static_cast<unsigned>(((TOTAL_ROWS) + 1) / 2);   \
        qd_err = mantle_launch_pdl(STREAM, grid, 2 * 2 * QD_WARP, 0,           \
                                   KERNEL<2>, __VA_ARGS__);                    \
        break;                                                                 \
      }                                                                        \
      default: {                                                               \
        const int threads = QD_ROWS_PER_BLOCK * QD_WARP;                       \
        const unsigned grid = static_cast<unsigned>(                           \
            ((TOTAL_ROWS) + QD_ROWS_PER_BLOCK - 1) / QD_ROWS_PER_BLOCK);       \
        qd_err = mantle_launch_pdl(STREAM, grid, threads, 0, KERNEL<1>,        \
                                   __VA_ARGS__);                               \
        break;                                                                 \
      }                                                                        \
    }                                                                          \
    return static_cast<int>(qd_err);                                           \
  } while (0)

template <int W>
__global__ void quant_decode_dp4a_kernel(const int8_t *__restrict__ q,
                                         const float *__restrict__ scales,
                                         const int8_t *__restrict__ xq,
                                         const float *__restrict__ xs,
                                         float *__restrict__ y, int rows,
                                         int blocks_per_row, int cols) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int rows_per_block = warps_per_block / W;
  const int warp_in_row = warp % W;
  const int row = blockIdx.x * rows_per_block + warp / W;
  const bool active = row < rows;
  MANTLE_PDL_WAIT();
  float sum = 0.0f;
  if (active) {
    const int full_blocks = min(blocks_per_row, cols >> 5);
    sum = qd_row_dot(q, scales, xq, xs, static_cast<size_t>(row) * blocks_per_row,
                     full_blocks, blocks_per_row, cols, lane, warp_in_row, W);
  }
  const float total = qd_reduce_row_split<W>(sum, lane, warp);
  if (active && warp_in_row == 0 && lane == 0)
    y[row] = total;
}

// Multi-segment launch: up to six cached-int8 matrices that share one
// quantized activation, dispatched per warp cleanly (segments concatenated,
// warp resolves its global row to a segment). Segment `y2` optionally writes
// the second half of interleaved `[n_head, 2 * splitHeadDim]` Q+gate heads.
#define QD_MAX_SEGS 6

struct QuantDecodeSeg {
  const int8_t *q;
  const float *scales;
  float *y;
  float *y2;
  int rows;
  int splitHeadDim;
};

struct QuantDecodeSegArray {
  QuantDecodeSeg seg[QD_MAX_SEGS];
  int nSegs;
  int totalRows;
};

// Moves (seg, lrow) forward until `lrow` falls inside segment `seg`'s rows (the
// last segment absorbs any overshoot). Shared by the cached-int8, K4 and level-table
// multi-segment kernels.
template <typename SegArray>
__device__ __forceinline__ void qd_seg_advance(const SegArray &sa, int &seg,
                                               int &lrow) {
  while (seg < sa.nSegs - 1 && lrow >= sa.seg[seg].rows) {
    lrow -= sa.seg[seg].rows;
    seg++;
  }
}

template <int W>
__global__ void quant_decode_dp4a_multi_kernel(QuantDecodeSegArray sa,
                                              const int8_t *__restrict__ xq,
                                              const float *__restrict__ xs,
                                              int cols, int blocksPerRow) {
  const QuantDecodeSeg *segs = sa.seg;
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int rows_per_block = warps_per_block / W;
  const int warp_in_row = warp % W;
  const int grow = blockIdx.x * rows_per_block + warp / W;

  int seg = 0;
  int lrow = grow;
  qd_seg_advance(sa, seg, lrow);
  const bool active = grow < sa.totalRows && lrow < sa.seg[seg].rows;
  MANTLE_PDL_WAIT();

  float sum = 0.0f;
  if (active) {
    const int full_blocks = min(blocksPerRow, cols >> 5);
    sum = qd_row_dot(segs[seg].q, segs[seg].scales, xq, xs,
                     static_cast<size_t>(lrow) * blocksPerRow, full_blocks,
                     blocksPerRow, cols, lane, warp_in_row, W);
  }
  const float total = qd_reduce_row_split<W>(sum, lane, warp);
  if (active && warp_in_row == 0 && lane == 0) {
    if (segs[seg].y2 != nullptr) {
      const int d = segs[seg].splitHeadDim;
      const int head = lrow / (2 * d);
      const int off = lrow - head * (2 * d);
      if (off < d)
        segs[seg].y[head * d + off] = total;
      else
        segs[seg].y2[head * d + (off - d)] = total;
    } else {
      segs[seg].y[lrow] = total;
    }
  }
}

// Quantizes one 32-element block per warp via shared `quant_act.h`.
__device__ __forceinline__ void qd_quantize_block(float value, int valid,
                                                  int lane, int8_t *xq,
                                                  float *xs, int blk) {
  mantle_quantize_block_32(value, valid, lane, xq, xs, blk);
}

// Per-32-block int8 activation quantizer with one f32 scale per block.
// d = amax / 127; xq = round(x / d) clamped to [-127, 127]. A zero block
// produces d = 0 and xq = 0, so its contribution is exactly zero.
// `blockIdx.y` indexes the row in `[0, nRows)`.
__global__ void quant_decode_quantize_x_kernel(const float *__restrict__ x,
                                               int8_t *__restrict__ xq,
                                               float *__restrict__ xs, int cols,
                                               int blocks_per_row) {
  const int blk = blockIdx.x;
  const int row = blockIdx.y;
  if (blk >= blocks_per_row)
    return;
  const size_t base = static_cast<size_t>(blk) * QD_BLOCK;
  const int n = static_cast<int>(
      min(static_cast<size_t>(QD_BLOCK), static_cast<size_t>(cols) - base));
  const int lane = threadIdx.x;
  const int valid = lane < n;
  const float value =
      valid ? __ldg(x + static_cast<size_t>(row) * cols + base + lane) : 0.0f;
  qd_quantize_block(value, valid, lane,
                    xq + static_cast<size_t>(row) * blocks_per_row * QD_BLOCK,
                    xs + static_cast<size_t>(row) * blocks_per_row, blk);
}

// Block-64 forward RHT (`H_64 * D`) followed by per-32-block int8 activation
// quantization for `tc2`/`tc3` matvecs. Each warp transforms one 64-element
// chunk in registers with zero shared memory and writes two 32-element blocks.
// Any trailing partial chunk (`cols % 64 != 0`) stays in spatial coordinates,
// matching `mcf::rht64_forward_slice_in_place`.
__global__ void quant_decode_quantize_x_rht64_kernel(
    const float *__restrict__ x, int8_t *__restrict__ xq,
    float *__restrict__ xs, int cols, int blocks_per_row) {
  const int b64 = blockIdx.x;
  const int row = blockIdx.y;
  const int b0 = b64 * 2;
  if (b0 >= blocks_per_row)
    return;
  const int b1 = b0 + 1;
  const int lane = threadIdx.x;
  const int c0 = b0 * QD_BLOCK + lane;
  const int c1 = b1 * QD_BLOCK + lane;
  const int valid0 = c0 < cols;
  const int valid1 = (b1 < blocks_per_row) && (c1 < cols);
  const float *xrow = x + static_cast<size_t>(row) * cols;
  float v0 = valid0 ? __ldg(xrow + c0) : 0.0f;
  float v1 = valid1 ? __ldg(xrow + c1) : 0.0f;
  if (b0 * QD_BLOCK + 64 <= cols) {
    rht64_warp_forward(v0, v1, lane);
  }
  int8_t *xq_row = xq + static_cast<size_t>(row) * blocks_per_row * QD_BLOCK;
  float *xs_row = xs + static_cast<size_t>(row) * blocks_per_row;
  qd_quantize_block(v0, valid0, lane, xq_row, xs_row, b0);
  if (b1 < blocks_per_row) {
    qd_quantize_block(v1, valid1, lane, xq_row, xs_row, b1);
  }
}

// Fast raw-K4 decode matvec using pre-quantized int8 activations and `__dp4a`.
//
// Two lanes cover each 32-element K4 block (16 nibbles = 8 weight bytes per
// lane, paired with 16 int8 activation bytes per lane), so both weight loads
// (`uint2`) and activation loads (`uint4`) are 100% coalesced across the warp.
// Deinterleaving `xq` into even/odd bytes once per half-block moves every
// `__byte_perm` outside the row loop; each row then needs only XOR/AND/SHR and
// four `__dp4a` instructions per 16 elements.
__device__ __forceinline__ void qd_k4_load_x16(const int8_t *__restrict__ xq16,
                                               int &xe0, int &xo0, int &xe1,
                                               int &xo1, int &xsum8) {
  const uint4 x = *reinterpret_cast<const uint4 *>(xq16);
  xe0 = static_cast<int>(__byte_perm(x.x, x.y, 0x6420));
  xo0 = static_cast<int>(__byte_perm(x.x, x.y, 0x7531));
  xe1 = static_cast<int>(__byte_perm(x.z, x.w, 0x6420));
  xo1 = static_cast<int>(__byte_perm(x.z, x.w, 0x7531));
  int xsum = __dp4a(0x01010101, static_cast<int>(x.x), 0);
  xsum = __dp4a(0x01010101, static_cast<int>(x.y), xsum);
  xsum = __dp4a(0x01010101, static_cast<int>(x.z), xsum);
  xsum = __dp4a(0x01010101, static_cast<int>(x.w), xsum);
  xsum8 = xsum << 3;
}

__device__ __forceinline__ int qd_k4_dot16(uint2 w, int xe0, int xo0, int xe1,
                                           int xo1, int xsum8) {
  const uint32_t u0 = w.x ^ 0x88888888u;
  const uint32_t u1 = w.y ^ 0x88888888u;
  int d = __dp4a(static_cast<int>(u0 & 0x0F0F0F0Fu), xe0, 0);
  d = __dp4a(static_cast<int>((u0 >> 4) & 0x0F0F0F0Fu), xo0, d);
  d = __dp4a(static_cast<int>(u1 & 0x0F0F0F0Fu), xe1, d);
  d = __dp4a(static_cast<int>((u1 >> 4) & 0x0F0F0F0Fu), xo1, d);
  return d - xsum8;
}

template <int ROWS>
__device__ __forceinline__ void qd_k4_accum_step(
    const uint8_t *__restrict__ q_data,
    const uint16_t *__restrict__ super_scales,
    const uint8_t *__restrict__ sub_scales, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int row0, int rows, int blocks_per_row,
    int super_blocks_per_row, int blk, int half, float sum[ROWS]) {
  const size_t x_off = static_cast<size_t>(blk) * QD_BLOCK + half * 16;
  const size_t q_off = static_cast<size_t>(blk) * 16 + half * 8;
  int xe0, xo0, xe1, xo1, xsum8;
  qd_k4_load_x16(xq + x_off, xe0, xo0, xe1, xo1, xsum8);
  const float xs_div32 = __ldg(xs + blk) * (1.0f / 32.0f);

  uint2 wv[ROWS];
  uint8_t u6v[ROWS];
  uint16_t supv[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    const int row = row0 + r;
    if (row < rows) {
      const size_t row_blk_base = static_cast<size_t>(row) * blocks_per_row;
      wv[r] = __ldg(reinterpret_cast<const uint2 *>(q_data + row_blk_base * 16 + q_off));
      u6v[r] = __ldg(sub_scales + row_blk_base + blk) & 0x3Fu;
      supv[r] = __ldg(super_scales +
                      static_cast<size_t>(row) * super_blocks_per_row + (blk >> 3));
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    if (row0 + r >= rows)
      break;
    const int d = qd_k4_dot16(wv[r], xe0, xo0, xe1, xo1, xsum8);
    const float sup = __half2float(__ushort_as_half(supv[r]));
    const float s = sup * static_cast<float>(u6v[r]) * xs_div32;
    sum[r] = fmaf(s, static_cast<float>(d), sum[r]);
  }
}

template <int ROWS>
__device__ __forceinline__ void qd_k4_rows_dot(
    const uint8_t *__restrict__ q_data,
    const uint16_t *__restrict__ super_scales,
    const uint8_t *__restrict__ sub_scales, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int row0, int rows, int blocks_per_row,
    int full_blocks, int cols, int lane, float sum[ROWS], int warp_in_row = 0,
    int warps_per_row = 1) {
  const int super_blocks_per_row = (blocks_per_row + 7) >> 3;
  const int half = lane & 1;
  const int lane_blk = lane >> 1;

#pragma unroll
  for (int r = 0; r < ROWS; r++)
    sum[r] = 0.0f;

  // Two lanes cover each 32-element block (16 blocks = 512 cols per warp
  // step): coalesced 64-bit weight loads and 128-bit activation loads at low
  // register pressure, with all ROWS loads hoisted ahead of the DP4A dots.
  for (int b = warp_in_row * QD_BLOCKS_PER_STEP;
       b + QD_BLOCKS_PER_STEP <= full_blocks;
       b += warps_per_row * QD_BLOCKS_PER_STEP) {
    qd_k4_accum_step<ROWS>(q_data, super_scales, sub_scales, xq, xs, row0, rows,
                           blocks_per_row, super_blocks_per_row, b + lane_blk,
                           half, sum);
  }

  if (warp_in_row == 0) {
    const int tail_start = (full_blocks / QD_BLOCKS_PER_STEP) * QD_BLOCKS_PER_STEP;
    if (tail_start < full_blocks && lane_blk < (full_blocks - tail_start)) {
      qd_k4_accum_step<ROWS>(q_data, super_scales, sub_scales, xq, xs, row0, rows,
                             blocks_per_row, super_blocks_per_row,
                             tail_start + lane_blk, half, sum);
    }
    if (full_blocks < blocks_per_row) {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        const int blk = full_blocks;
        const float xs_div32 = __ldg(xs + blk) * (1.0f / 32.0f);
        const int xv = __ldg(xq + static_cast<size_t>(blk) * QD_BLOCK + lane);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
          const int row = row0 + r;
          if (row >= rows)
            break;
          const size_t row_blk_base = static_cast<size_t>(row) * blocks_per_row;
          const uint8_t u6 = __ldg(sub_scales + row_blk_base + blk) & 0x3Fu;
          const float sup = __half2float(__ushort_as_half(__ldg(
              super_scales + static_cast<size_t>(row) * super_blocks_per_row +
              (blk >> 3))));
          if (sup != 0.0f && u6 != 0) {
            const uint8_t packed =
                __ldg(q_data + (row_blk_base + blk) * 16 + (lane >> 1));
            const int nib = (lane & 1) ? (packed >> 4) : (packed & 0x0F);
            const int qv = (nib & 8) ? (nib - 16) : nib;
            const float s = sup * static_cast<float>(u6) * xs_div32;
            sum[r] =
                fmaf(s * static_cast<float>(qv), static_cast<float>(xv), sum[r]);
          }
        }
      }
    }
  }
}

template <int ROWS>
__global__ void quant_decode_k4_dp4a_kernel(
    const uint8_t *__restrict__ q_data,
    const uint16_t *__restrict__ super_scales,
    const uint8_t *__restrict__ sub_scales, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, float *__restrict__ y, int rows,
    int blocks_per_row, int cols) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int row0 = (blockIdx.x * warps_per_block + warp) * ROWS;
  if (row0 >= rows)
    return;
  MANTLE_PDL_WAIT();
  const int full_blocks = min(blocks_per_row, cols >> 5);
  float sum[ROWS];
  qd_k4_rows_dot<ROWS>(q_data, super_scales, sub_scales, xq, xs, row0, rows,
                       blocks_per_row, full_blocks, cols, lane, sum);
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    const float total = qd_warp_reduce_sum(sum[r]);
    if (lane == 0 && row0 + r < rows)
      y[row0 + r] = total;
  }
}

template <int W>
__global__ void quant_decode_k4_dp4a_split_kernel(
    const uint8_t *__restrict__ q_data,
    const uint16_t *__restrict__ super_scales,
    const uint8_t *__restrict__ sub_scales, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, float *__restrict__ y, int rows,
    int blocks_per_row, int cols) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int rows_per_block = warps_per_block / W;
  const int warp_in_row = warp % W;
  const int row = blockIdx.x * rows_per_block + warp / W;
  const bool active = row < rows;
  MANTLE_PDL_WAIT();
  float sum1[1] = {0.0f};
  if (active) {
    const int full_blocks = min(blocks_per_row, cols >> 5);
    qd_k4_rows_dot<1>(q_data, super_scales, sub_scales, xq, xs, row, rows,
                      blocks_per_row, full_blocks, cols, lane, sum1,
                      warp_in_row, W);
  }
  const float total = qd_reduce_row_split<W>(sum1[0], lane, warp);
  if (active && warp_in_row == 0 && lane == 0)
    y[row] = total;
}

struct QuantDecodeK4Seg {
  const uint8_t *q;
  const uint16_t *super_scales;
  const uint8_t *sub_scales;
  float *y;
  int rows;
};

struct QuantDecodeK4SegArray {
  QuantDecodeK4Seg seg[QD_MAX_SEGS];
  int nSegs;
  int totalRows;
};

template <int ROWS>
__global__ void quant_decode_k4_dp4a_multi_kernel(
    QuantDecodeK4SegArray sa, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int cols, int blocks_per_row) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int grow0 = (blockIdx.x * warps_per_block + warp) * ROWS;
  if (grow0 >= sa.totalRows)
    return;
  MANTLE_PDL_WAIT();

  const int full_blocks = min(blocks_per_row, cols >> 5);
  int seg = 0;
  int lrow = grow0;
  qd_seg_advance(sa, seg, lrow);

  // Fast path: all ROWS owned by this warp stay inside one segment.
  if (lrow + ROWS <= sa.seg[seg].rows) {
    const QuantDecodeK4Seg &s = sa.seg[seg];
    float sum[ROWS];
    qd_k4_rows_dot<ROWS>(s.q, s.super_scales, s.sub_scales, xq, xs, lrow,
                         s.rows, blocks_per_row, full_blocks, cols, lane, sum);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const float total = qd_warp_reduce_sum(sum[r]);
      if (lane == 0)
        s.y[lrow + r] = total;
    }
    return;
  }

  // Boundary fallback: a warp straddling a segment edge or the tail runs one
  // row at a time so arbitrary segment row counts work without register bloat.
  for (int r = 0; r < ROWS; r++) {
    const int grow = grow0 + r;
    if (grow >= sa.totalRows)
      break;
    qd_seg_advance(sa, seg, lrow);
    const QuantDecodeK4Seg &s = sa.seg[seg];
    float sum1[1];
    qd_k4_rows_dot<1>(s.q, s.super_scales, s.sub_scales, xq, xs, lrow, s.rows,
                      blocks_per_row, full_blocks, cols, lane, sum1);
    const float total = qd_warp_reduce_sum(sum1[0]);
    if (lane == 0)
      s.y[lrow] = total;
    lrow++;
  }
}

template <int W>
__global__ void quant_decode_k4_dp4a_multi_split_kernel(
    QuantDecodeK4SegArray sa, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int cols, int blocks_per_row) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int rows_per_block = warps_per_block / W;
  const int warp_in_row = warp % W;
  const int grow = blockIdx.x * rows_per_block + warp / W;

  int seg = 0;
  int lrow = grow;
  qd_seg_advance(sa, seg, lrow);
  const bool active = grow < sa.totalRows && lrow < sa.seg[seg].rows;
  MANTLE_PDL_WAIT();

  float sum1[1] = {0.0f};
  if (active) {
    const int full_blocks = min(blocks_per_row, cols >> 5);
    const QuantDecodeK4Seg &s = sa.seg[seg];
    qd_k4_rows_dot<1>(s.q, s.super_scales, s.sub_scales, xq, xs, lrow, s.rows,
                      blocks_per_row, full_blocks, cols, lane, sum1,
                      warp_in_row, W);
  }
  const float total = qd_reduce_row_split<W>(sum1[0], lane, warp);
  if (active && warp_in_row == 0 && lane == 0)
    sa.seg[seg].y[lrow] = total;
}

// Raw level-table decode matvec (nq4, tq). The weights stay packed: each lane
// expands the 16 elements of its half block into int8 in registers and feeds
// the same `__dp4a` and per-lane fold as the cached-int8 kernel, with the same
// lane-to-block mapping, so the output is bit-identical to it. The scale is
// one bf16 per group of `1 << gshift` blocks.
//
// A format supplies the row stride, the 16 weights of half `half` of block
// `blk`, and the weight of element `e` of block `blk` for the ragged tail.
struct Nq4Format {
  static constexpr bool kIsNq4 = true;
  static constexpr bool kWantsRht64 = false;
  static __device__ __forceinline__ size_t row_bytes(int blocks_per_row) {
    return static_cast<size_t>(blocks_per_row) * 16;
  }
  static __device__ __forceinline__ uint4 half16(const uint8_t *__restrict__ wrow,
                                                 int blk, int half) {
    const uint2 w = __ldg(reinterpret_cast<const uint2 *>(
        wrow + static_cast<size_t>(blk) * 16 + half * 8));
    uint4 out;
    nq4_levels8(w.x, out.x, out.y);
    nq4_levels8(w.y, out.z, out.w);
    return out;
  }
  template <int kRows>
  static __device__ __forceinline__ void accum_rows_half16(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int half, int gidx, const uint4 x, float xs_val,
      float acc[kRows]) {
    uint2 wv[kRows];
    uint16_t sv[kRows];
    const size_t w_off = static_cast<size_t>(blk) * 16 + half * 8;
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r < rows) {
        wv[r] = __ldg(reinterpret_cast<const uint2 *>(
            wbase + static_cast<size_t>(r) * row_bytes + w_off));
        sv[r] = __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      uint4 w;
      nq4_levels8(wv[r].x, w.x, w.y);
      nq4_levels8(wv[r].y, w.z, w.w);
      const float sc = table_bf16_to_f32(sv[r]) * xs_val;
      acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
    }
  }
  template <int kRows>
  static __device__ __forceinline__ void accum_rows_full32(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int gidx, const int8_t *__restrict__ xblk, float xs_w,
      float acc[kRows]) {
    const uint4 x0 = *reinterpret_cast<const uint4 *>(xblk);
    const uint4 x1 = *reinterpret_cast<const uint4 *>(xblk + 16);
    const size_t w_off = static_cast<size_t>(blk) * 16;
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      const uint4 wraw = __ldg(reinterpret_cast<const uint4 *>(
          wbase + static_cast<size_t>(r) * row_bytes + w_off));
      const uint16_t sv =
          __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx);
      uint4 w;
      nq4_levels8(wraw.x, w.x, w.y);
      nq4_levels8(wraw.y, w.z, w.w);
      int d = qd_dot16(w, x0);
      nq4_levels8(wraw.z, w.x, w.y);
      nq4_levels8(wraw.w, w.z, w.w);
      d += qd_dot16(w, x1);
      const float sc = table_bf16_to_f32(sv) * xs_w;
      acc[r] = fmaf(sc, static_cast<float>(d), acc[r]);
    }
  }
  static __device__ __forceinline__ int weight1(const uint8_t *__restrict__ wrow,
                                                int blk, int e) {
    const uint32_t byte = __ldg(wrow + static_cast<size_t>(blk) * 16 + (e >> 1));
    return nq4_level1((e & 1) ? byte >> 4 : byte);
  }
};

struct TqFormat {
  static constexpr bool kIsNq4 = false;
  static constexpr bool kWantsRht64 = false;
  static __device__ __forceinline__ size_t row_bytes(int blocks_per_row) {
    return static_cast<size_t>((blocks_per_row + 7) >> 3) * TQ_SUPER_BYTES;
  }
  static __device__ __forceinline__ uint4 half16(const uint8_t *__restrict__ wrow,
                                                 int blk, int half) {
    return tq_weights16(wrow + (blk >> 3) * TQ_SUPER_BYTES,
                        ((blk & 7) << 1) | half);
  }
  template <int kRows>
  static __device__ __forceinline__ void accum_rows_half16(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int half, int gidx, const uint4 x, float xs_val,
      float acc[kRows]) {
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      const uint8_t *wrow = wbase + static_cast<size_t>(r) * row_bytes;
      const uint4 w = half16(wrow, blk, half);
      const float sc =
          table_bf16_to_f32(
              __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx)) *
          xs_val;
      acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
    }
  }
  template <int kRows>
  static __device__ __forceinline__ void accum_rows_full32(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int gidx, const int8_t *__restrict__ xblk, float xs_w,
      float acc[kRows]) {
    const size_t sup_off = static_cast<size_t>(blk >> 3) * TQ_SUPER_BYTES;
    const int h0 = (blk & 7) << 1;
#pragma unroll 1
    for (int half = 0; half < 2; half++) {
      const uint4 x = *reinterpret_cast<const uint4 *>(xblk + half * 16);
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (row0 + r >= rows)
          break;
        const uint8_t *sup =
            wbase + static_cast<size_t>(r) * row_bytes + sup_off;
        const uint4 w = tq_weights16(sup, h0 + half);
        const float sc =
            table_bf16_to_f32(
                __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx)) *
            xs_w;
        acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
      }
    }
  }
  static __device__ __forceinline__ int weight1(const uint8_t *__restrict__ wrow,
                                                int blk, int e) {
    return tq_weight1(wrow + (blk >> 3) * TQ_SUPER_BYTES, ((blk & 7) << 5) + e);
  }
};

template <int kBits> struct TcFormat {
  static constexpr bool kIsNq4 = false;
  static constexpr bool kWantsRht64 = true;
  static constexpr size_t kBlockBytes =
      (kBits == 2) ? TC2_BLOCK_BYTES : TC3_BLOCK_BYTES;
  static __device__ __forceinline__ size_t row_bytes(int blocks_per_row) {
    return static_cast<size_t>((blocks_per_row + 1) >> 1) * kBlockBytes;
  }
  static __device__ __forceinline__ uint4 half16(const uint8_t *__restrict__ wrow,
                                                 int blk, int half) {
    const uint8_t *bptr = wrow + static_cast<size_t>(blk >> 1) * kBlockBytes;
    const int q16 = ((blk & 1) << 1) | half;
    if constexpr (kBits == 2)
      return tc2_weights16(bptr, q16);
    else
      return tc3_weights16(bptr, q16);
  }
  template <int kRows>
  static __device__ __forceinline__ void accum_rows_half16(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int half, int gidx, const uint4 x, float xs_val,
      float acc[kRows]) {
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      const uint8_t *wrow = wbase + static_cast<size_t>(r) * row_bytes;
      const uint4 w = half16(wrow, blk, half);
      const float sc =
          table_bf16_to_f32(
              __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx)) *
          xs_val;
      acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
    }
  }
  template <int kRows>
  static __device__ __forceinline__ void accum_rows_full32(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int gidx, const int8_t *__restrict__ xblk, float xs_w,
      float acc[kRows]) {
    const size_t blk_off = static_cast<size_t>(blk >> 1) * kBlockBytes;
    const int q0 = (blk & 1) << 1;
#pragma unroll 1
    for (int half = 0; half < 2; half++) {
      const uint4 x = *reinterpret_cast<const uint4 *>(xblk + half * 16);
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (row0 + r >= rows)
          break;
        const uint8_t *bptr =
            wbase + static_cast<size_t>(r) * row_bytes + blk_off;
        const uint4 w = (kBits == 2) ? tc2_weights16(bptr, q0 + half)
                                     : tc3_weights16(bptr, q0 + half);
        const float sc =
            table_bf16_to_f32(
                __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx)) *
            xs_w;
        acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
      }
    }
  }
  static __device__ __forceinline__ int weight1(const uint8_t *__restrict__ wrow,
                                                int blk, int e) {
    const uint8_t *bptr = wrow + static_cast<size_t>(blk >> 1) * kBlockBytes;
    const int idx = ((blk & 1) << 5) + e;
    if constexpr (kBits == 2)
      return tc2_weight1(bptr, idx);
    else
      return tc3_weight1(bptr, idx);
  }
};

struct QuantDecodeTableSeg {
  const uint8_t *q;
  const uint16_t *scales;
  float *y;
  int rows;
  int groupsPerRow;
  int gshift;
  int format;
};

struct QuantDecodeTableSegArray {
  QuantDecodeTableSeg seg[QD_MAX_SEGS];
  int nSegs;
  int totalRows;
};

// One row per warp, the same ascending-block fold as the cached-int8 kernel.
// Two or four rows per warp sharing each activation load (as K4 does) and a
// two-step unroll both measured slower for nq4 on an RTX 3060.
template <typename Format>
__device__ __forceinline__ float qd_table_row_dot(
    const QuantDecodeTableSeg &s, int row, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int blocks_per_row, int cols, int lane,
    int warp_in_row = 0, int warps_per_row = 1) {
  const int full_blocks = min(blocks_per_row, cols >> 5);
  const int half = lane & 1;
  const uint8_t *wrow = s.q + static_cast<size_t>(row) * Format::row_bytes(blocks_per_row);
  const uint16_t *srow = s.scales + static_cast<size_t>(row) * s.groupsPerRow;
  float sum = 0.0f;
  int b = warp_in_row * QD_BLOCKS_PER_STEP;
  if constexpr (Format::kIsNq4) {
    if (warps_per_row == 1) {
      for (; b + 32 <= full_blocks; b += 32) {
        const uint4 wraw = __ldg(
            reinterpret_cast<const uint4 *>(wrow + static_cast<size_t>(b) * 16) +
            lane);
        const int src0 = lane >> 1;
        const uint32_t s0_x = __shfl_sync(0xffffffffu, wraw.x, src0);
        const uint32_t s0_y = __shfl_sync(0xffffffffu, wraw.y, src0);
        const uint32_t s0_z = __shfl_sync(0xffffffffu, wraw.z, src0);
        const uint32_t s0_w = __shfl_sync(0xffffffffu, wraw.w, src0);
        uint4 w0;
        nq4_levels8(half ? s0_z : s0_x, w0.x, w0.y);
        nq4_levels8(half ? s0_w : s0_y, w0.z, w0.w);
        const uint4 x0 = *reinterpret_cast<const uint4 *>(
            xq + static_cast<size_t>(b) * QD_BLOCK + lane * 16);
        const int blk0 = b + src0;
        const float sc0 =
            table_bf16_to_f32(__ldg(srow + (blk0 >> s.gshift))) *
            __ldg(xs + blk0);
        sum = fmaf(sc0, static_cast<float>(qd_dot16(w0, x0)), sum);

        const int src1 = 16 + (lane >> 1);
        const uint32_t s1_x = __shfl_sync(0xffffffffu, wraw.x, src1);
        const uint32_t s1_y = __shfl_sync(0xffffffffu, wraw.y, src1);
        const uint32_t s1_z = __shfl_sync(0xffffffffu, wraw.z, src1);
        const uint32_t s1_w = __shfl_sync(0xffffffffu, wraw.w, src1);
        uint4 w1;
        nq4_levels8(half ? s1_z : s1_x, w1.x, w1.y);
        nq4_levels8(half ? s1_w : s1_y, w1.z, w1.w);
        const uint4 x1 = *reinterpret_cast<const uint4 *>(
            xq + static_cast<size_t>(b + 16) * QD_BLOCK + lane * 16);
        const int blk1 = b + src1;
        const float sc1 =
            table_bf16_to_f32(__ldg(srow + (blk1 >> s.gshift))) *
            __ldg(xs + blk1);
        sum = fmaf(sc1, static_cast<float>(qd_dot16(w1, x1)), sum);
      }
    }
  }
  for (; b + QD_BLOCKS_PER_STEP <= full_blocks;
       b += warps_per_row * QD_BLOCKS_PER_STEP) {
    const int blk = b + (lane >> 1);
    const uint4 w = Format::half16(wrow, blk, half);
    const uint4 x = *reinterpret_cast<const uint4 *>(
        xq + static_cast<size_t>(b) * QD_BLOCK + lane * 16);
    const float sc = table_bf16_to_f32(__ldg(srow + (blk >> s.gshift))) * __ldg(xs + blk);
    sum = fmaf(sc, static_cast<float>(qd_dot16(w, x)), sum);
  }
  if (warp_in_row == 0) {
    const int rem_b = (full_blocks / QD_BLOCKS_PER_STEP) * QD_BLOCKS_PER_STEP;
    if (rem_b < full_blocks) {
      const int blk = rem_b + (lane >> 1);
      if (blk < full_blocks) {
        const uint4 w = Format::half16(wrow, blk, half);
        const uint4 x = *reinterpret_cast<const uint4 *>(
            xq + static_cast<size_t>(blk) * QD_BLOCK + half * 16);
        const float sc = table_bf16_to_f32(__ldg(srow + (blk >> s.gshift))) * __ldg(xs + blk);
        sum = fmaf(sc, static_cast<float>(qd_dot16(w, x)), sum);
      }
    }
    if (full_blocks < blocks_per_row) {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        const int blk = full_blocks;
        const float sc = table_bf16_to_f32(__ldg(srow + (blk >> s.gshift))) * __ldg(xs + blk);
        const int qv = Format::weight1(wrow, blk, lane);
        const int xv = __ldg(xq + static_cast<size_t>(blk) * QD_BLOCK + lane);
        sum = fmaf(sc * static_cast<float>(qv), static_cast<float>(xv), sum);
      }
    }
  }
  return sum;
}

// Multi-row full-warp level-table dot product: loads each 16-byte activation
// half-block and its scale once in registers and accumulates into `acc[0..kRows)`
// for consecutive rows sharing one format and scale geometry.
template <typename Format, int kRows, bool kScaleByWeight>
__device__ __forceinline__ void qd_table_rows_dot_core(
    const uint8_t *__restrict__ wbase, const uint16_t *__restrict__ sbase,
    int groups_per_row, int gshift, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int lane, float weight, float acc[kRows]) {
  const int full_blocks = min(blocks_per_row, cols >> 5);
  const int half = lane & 1;
  const int lane_blk = lane >> 1;
  const size_t row_bytes = Format::row_bytes(blocks_per_row);

  int b = 0;
  for (; b + QD_BLOCKS_PER_STEP <= full_blocks; b += QD_BLOCKS_PER_STEP) {
    const int blk = b + lane_blk;
    const uint4 x = *reinterpret_cast<const uint4 *>(
        xq + static_cast<size_t>(b) * QD_BLOCK + lane * 16);
    const float xs_val =
        kScaleByWeight ? (__ldg(xs + blk) * weight) : __ldg(xs + blk);
    const int gidx = blk >> gshift;
    Format::template accum_rows_half16<kRows>(
        wbase, row_bytes, sbase, groups_per_row, row0, rows, blk, half, gidx, x,
        xs_val, acc);
  }
  if (b < full_blocks) {
    const int blk = b + lane_blk;
    if (blk < full_blocks) {
      const uint4 x = *reinterpret_cast<const uint4 *>(
          xq + static_cast<size_t>(blk) * QD_BLOCK + half * 16);
      const float xs_val =
          kScaleByWeight ? (__ldg(xs + blk) * weight) : __ldg(xs + blk);
      const int gidx = blk >> gshift;
      Format::template accum_rows_half16<kRows>(
          wbase, row_bytes, sbase, groups_per_row, row0, rows, blk, half, gidx,
          x, xs_val, acc);
    }
  }
  if (full_blocks < blocks_per_row) {
    const int rem = cols - (full_blocks << 5);
    if (rem > 0 && lane < rem) {
      const int blk = full_blocks;
      const float xs_val =
          kScaleByWeight ? (__ldg(xs + blk) * weight) : __ldg(xs + blk);
      const int gidx = blk >> gshift;
      const int xv = __ldg(xq + static_cast<size_t>(blk) * QD_BLOCK + lane);
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (row0 + r >= rows)
          break;
        const uint8_t *wrow = wbase + static_cast<size_t>(r) * row_bytes;
        const float sc =
            table_bf16_to_f32(
                __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx)) *
            xs_val;
        const int qv = Format::weight1(wrow, blk, lane);
        acc[r] =
            fmaf(sc * static_cast<float>(qv), static_cast<float>(xv), acc[r]);
      }
    }
  }
}

// Format-specialized multi-row decode kernel: keeps register pressure to a
// single format (avoiding the 4-format switch bloat) and shares each loaded
// activation half-block across `ROWS` consecutive output rows.
template <typename Format, int ROWS>
__global__ void quant_decode_table_dp4a_fmt_multi_kernel(
    QuantDecodeTableSegArray sa, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int cols, int blocks_per_row) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int grow0 = (blockIdx.x * warps_per_block + warp) * ROWS;
  if (grow0 >= sa.totalRows)
    return;
  MANTLE_PDL_WAIT();

  int seg = 0;
  int lrow = grow0;
  qd_seg_advance(sa, seg, lrow);

  if (lrow + ROWS <= sa.seg[seg].rows) {
    const QuantDecodeTableSeg &s = sa.seg[seg];
    const size_t row_bytes = Format::row_bytes(blocks_per_row);
    float sum[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++)
      sum[r] = 0.0f;
    qd_table_rows_dot_core<Format, ROWS, false>(
        s.q + static_cast<size_t>(lrow) * row_bytes,
        s.scales + static_cast<size_t>(lrow) * s.groupsPerRow, s.groupsPerRow,
        s.gshift, lrow, s.rows, xq, xs, blocks_per_row, cols, lane, 1.0f, sum);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const float total = qd_warp_reduce_sum(sum[r]);
      if (lane == 0)
        s.y[lrow + r] = total;
    }
    return;
  }

  for (int r = 0; r < ROWS; r++) {
    const int grow = grow0 + r;
    if (grow >= sa.totalRows)
      break;
    qd_seg_advance(sa, seg, lrow);
    const QuantDecodeTableSeg &s = sa.seg[seg];
    const size_t row_bytes = Format::row_bytes(blocks_per_row);
    float sum1[1] = {0.0f};
    qd_table_rows_dot_core<Format, 1, false>(
        s.q + static_cast<size_t>(lrow) * row_bytes,
        s.scales + static_cast<size_t>(lrow) * s.groupsPerRow, s.groupsPerRow,
        s.gshift, lrow, s.rows, xq, xs, blocks_per_row, cols, lane, 1.0f, sum1);
    const float total = qd_warp_reduce_sum(sum1[0]);
    if (lane == 0)
      s.y[lrow] = total;
    lrow++;
  }
}

// Format-specialized split-K decode kernel (1 row per `W` warps) without the
// 4-format runtime switch, keeping register pressure minimal per format.
template <typename Format, int W>
__global__ void quant_decode_table_dp4a_fmt_split_kernel(
    QuantDecodeTableSegArray sa, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int cols, int blocksPerRow) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int rows_per_block = warps_per_block / W;
  const int warp_in_row = warp % W;
  const int grow = blockIdx.x * rows_per_block + warp / W;
  int seg = 0;
  int lrow = grow;
  qd_seg_advance(sa, seg, lrow);
  const bool active = grow < sa.totalRows && lrow < sa.seg[seg].rows;
  MANTLE_PDL_WAIT();
  float sum = 0.0f;
  if (active) {
    sum = qd_table_row_dot<Format>(sa.seg[seg], lrow, xq, xs, blocksPerRow,
                                   cols, lane, warp_in_row, W);
  }
  const float total = qd_reduce_row_split<W>(sum, lane, warp);
  if (active && warp_in_row == 0 && lane == 0)
    sa.seg[seg].y[lrow] = total;
}

// Mixed-format fallback when a multi-segment call mixes table formats.
template <int W>
__global__ void quant_decode_table_dp4a_kernel(QuantDecodeTableSegArray sa,
                                               const int8_t *__restrict__ xq,
                                               const float *__restrict__ xs,
                                               int cols, int blocksPerRow) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warps_per_block = blockDim.x / QD_WARP;
  const int rows_per_block = warps_per_block / W;
  const int warp_in_row = warp % W;
  const int grow = blockIdx.x * rows_per_block + warp / W;
  int seg = 0;
  int lrow = grow;
  qd_seg_advance(sa, seg, lrow);
  const bool active = grow < sa.totalRows && lrow < sa.seg[seg].rows;
  MANTLE_PDL_WAIT();
  float sum = 0.0f;
  if (active) {
    const QuantDecodeTableSeg &s = sa.seg[seg];
    switch (s.format) {
      case TABLE_TQ:
        sum = qd_table_row_dot<TqFormat>(s, lrow, xq, xs, blocksPerRow, cols,
                                         lane, warp_in_row, W);
        break;
      case TABLE_TC2:
        sum = qd_table_row_dot<TcFormat<2>>(s, lrow, xq, xs, blocksPerRow, cols,
                                            lane, warp_in_row, W);
        break;
      case TABLE_TC3:
        sum = qd_table_row_dot<TcFormat<3>>(s, lrow, xq, xs, blocksPerRow, cols,
                                            lane, warp_in_row, W);
        break;
      default:
        sum = qd_table_row_dot<Nq4Format>(s, lrow, xq, xs, blocksPerRow, cols,
                                          lane, warp_in_row, W);
        break;
    }
  }
  const float total = qd_reduce_row_split<W>(sum, lane, warp);
  if (active && warp_in_row == 0 && lane == 0)
    sa.seg[seg].y[lrow] = total;
}

// Exact level-table matvec on f32 activations: the fold of the cached-int8
// exact kernel. Lane l owns element l of every block and accumulates
// fmaf(scale * level, x, sum) over ascending blocks, skipping zero-scale
// blocks, then the warp reduces, so the output is bit-identical to it.
template <typename Format>
__global__ void quant_matvec_table_exact_kernel(
    const uint8_t *__restrict__ q, const uint16_t *__restrict__ scales,
    const float *__restrict__ x, float *__restrict__ y, int rows,
    int blocks_per_row, int cols, int groups_per_row, int gshift) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int row = blockIdx.x * (blockDim.x / QD_WARP) + threadIdx.x / QD_WARP;
  if (row >= rows)
    return;
  const uint8_t *qrow = q + static_cast<size_t>(row) * Format::row_bytes(blocks_per_row);
  const uint16_t *srow = scales + static_cast<size_t>(row) * groups_per_row;
  float sum = 0.0f;
  if constexpr (Format::kWantsRht64) {
    const int blocks64 = (blocks_per_row + 1) >> 1;
    for (int b64 = 0; b64 < blocks64; b64++) {
      const int b0 = b64 << 1;
      const int b1 = b0 + 1;
      const int c0 = b0 * 32 + lane;
      const int c1 = b1 * 32 + lane;
      float v0 = (c0 < cols) ? __ldg(x + c0) : 0.0f;
      float v1 = (b1 < blocks_per_row && c1 < cols) ? __ldg(x + c1) : 0.0f;
      if (b0 * 32 + 64 <= cols) {
        rht64_warp_forward(v0, v1, lane);
      }
      if (c0 < cols) {
        const float s0 = table_bf16_to_f32(__ldg(srow + (b0 >> gshift)));
        if (s0 != 0.0f) {
          const int q0 = Format::weight1(qrow, b0, lane);
          sum = fmaf(s0 * static_cast<float>(q0), v0, sum);
        }
      }
      if (b1 < blocks_per_row && c1 < cols) {
        const float s1 = table_bf16_to_f32(__ldg(srow + (b1 >> gshift)));
        if (s1 != 0.0f) {
          const int q1 = Format::weight1(qrow, b1, lane);
          sum = fmaf(s1 * static_cast<float>(q1), v1, sum);
        }
      }
    }
  } else {
    for (int b = 0; b < blocks_per_row; b++) {
      const int c = b * 32 + lane;
      if (c >= cols)
        break;
      const float s = table_bf16_to_f32(__ldg(srow + (b >> gshift)));
      if (s == 0.0f)
        continue;
      const int qv = Format::weight1(qrow, b, lane);
      sum = fmaf(s * static_cast<float>(qv), __ldg(x + c), sum);
    }
  }
  const float total = qd_warp_reduce_sum(sum);
  if (lane == 0)
    y[row] = total;
}

extern "C" {

// Quantizes `nRows` rows of `x` [nRows, cols] into int8 blocks with one f32
// scale per 32 elements.
int mantleCudaQuantDecodeQuantizeXBatch(const float *x, int8_t *xq, float *xs,
                                        int nRows, int cols, int blocksPerRow,
                                        cudaStream_t stream) {
  if (nRows <= 0)
    return cudaSuccess;
  if (!x || !xq || !xs || cols <= 0 || blocksPerRow <= 0 || nRows > 65535)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(blocksPerRow),
                  static_cast<unsigned>(nRows));
  quant_decode_quantize_x_kernel<<<grid, QD_WARP, 0, stream>>>(
      x, xq, xs, cols, blocksPerRow);
  return (int)cudaGetLastError();
}

// Quantizes `x` [cols] into int8 blocks with one f32 scale per 32 elements.
int mantleCudaQuantDecodeQuantizeX(const float *x, int8_t *xq, float *xs,
                                   int cols, int blocksPerRow,
                                   cudaStream_t stream) {
  return mantleCudaQuantDecodeQuantizeXBatch(x, xq, xs, 1, cols, blocksPerRow,
                                             stream);
}

// Applies block-64 forward RHT (`H_64 * D`) and quantizes `nRows` rows of `x`
// [nRows, cols] into int8 blocks with one f32 scale per 32 elements.
int mantleCudaQuantDecodeQuantizeXRht64Batch(const float *x, int8_t *xq,
                                             float *xs, int nRows, int cols,
                                             int blocksPerRow,
                                             cudaStream_t stream) {
  if (nRows <= 0)
    return cudaSuccess;
  if (!x || !xq || !xs || cols <= 0 || blocksPerRow <= 0 || nRows > 65535)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const int blocks64 = (blocksPerRow + 1) >> 1;
  const dim3 grid(static_cast<unsigned>(blocks64),
                  static_cast<unsigned>(nRows));
  quant_decode_quantize_x_rht64_kernel<<<grid, QD_WARP, 0, stream>>>(
      x, xq, xs, cols, blocksPerRow);
  return (int)cudaGetLastError();
}

int mantleCudaQuantDecodeQuantizeXRht64(const float *x, int8_t *xq, float *xs,
                                        int cols, int blocksPerRow,
                                        cudaStream_t stream) {
  return mantleCudaQuantDecodeQuantizeXRht64Batch(x, xq, xs, 1, cols,
                                                  blocksPerRow, stream);
}

int mantleCudaQuantDecodeDp4a(const int8_t *q, const float *scales,
                              const int8_t *xq, const float *xs, float *y,
                              int rows, int blocksPerRow, int cols,
                              int smCount, cudaStream_t stream) {
  if (!q || !scales || !xq || !xs || !y || rows <= 0 || blocksPerRow <= 0 ||
      cols <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const int w = qd_choose_warps_per_row(static_cast<size_t>(rows), blocksPerRow,
                                        smCount);
  QD_LAUNCH_SPLIT(w, rows, stream, quant_decode_dp4a_kernel, q, scales, xq, xs,
                  y, rows, blocksPerRow, cols);
}

int mantleCudaQuantDecodeDp4aMulti(const int8_t *const *qs,
                                   const float *const *scales, float *const *ys,
                                   float *const *y2s, const int *rows,
                                   const int *splitHeadDims, int nSegs,
                                   const int8_t *xq, const float *xs, int cols,
                                   int blocksPerRow, int smCount,
                                   cudaStream_t stream) {
  if (nSegs < 1 || nSegs > QD_MAX_SEGS || !qs || !scales || !ys || !rows ||
      !xq || !xs || cols <= 0 || blocksPerRow <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  QuantDecodeSegArray sa;
  size_t total = 0;
  for (int i = 0; i < QD_MAX_SEGS; i++) {
    sa.seg[i] = QuantDecodeSeg{nullptr, nullptr, nullptr, nullptr, 0, 0};
  }
  for (int i = 0; i < nSegs; i++) {
    float *y2 = y2s ? y2s[i] : nullptr;
    int split_d = splitHeadDims ? splitHeadDims[i] : 0;
    if (!qs[i] || !scales[i] || !ys[i] || rows[i] <= 0)
      return cudaErrorInvalidValue;
    if (y2 != nullptr && (split_d <= 0 || (rows[i] % (2 * split_d)) != 0))
      return cudaErrorInvalidValue;
    sa.seg[i] = QuantDecodeSeg{qs[i], scales[i], ys[i], y2, rows[i], split_d};
    total += static_cast<size_t>(rows[i]);
  }
  if (total > static_cast<size_t>(INT_MAX))
    return cudaErrorInvalidValue;
  sa.nSegs = nSegs;
  sa.totalRows = static_cast<int>(total);
  const int w = qd_choose_warps_per_row(total, blocksPerRow, smCount);
  QD_LAUNCH_SPLIT(w, total, stream, quant_decode_dp4a_multi_kernel, sa, xq, xs,
                  cols, blocksPerRow);
}

int mantleCudaQuantDecodeK4Dp4a(const uint8_t *qData,
                                const uint16_t *superScalesF16,
                                const uint8_t *subScales, const int8_t *xq,
                                const float *xs, float *y, int rows,
                                int blocksPerRow, int cols, int smCount,
                                cudaStream_t stream) {
  if (!qData || !superScalesF16 || !subScales || !xq || !xs || !y ||
      rows <= 0 || blocksPerRow <= 0 || cols <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const size_t k4_hi = (smCount > 0) ? (static_cast<size_t>(smCount) * 32) : 1024;
  const size_t k4_mid = (smCount > 0) ? (static_cast<size_t>(smCount) * 16) : 512;
  if (static_cast<size_t>(rows) >= k4_hi) {
    constexpr int kRows = 4;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>(
        (static_cast<size_t>(rows) + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k4_dp4a_kernel<kRows>, qData,
        superScalesF16, subScales, xq, xs, y, rows, blocksPerRow, cols));
  } else if (static_cast<size_t>(rows) >= k4_mid) {
    constexpr int kRows = 2;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>(
        (static_cast<size_t>(rows) + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k4_dp4a_kernel<kRows>, qData,
        superScalesF16, subScales, xq, xs, y, rows, blocksPerRow, cols));
  } else {
    const int w =
        qd_choose_warps_per_row(static_cast<size_t>(rows), blocksPerRow, smCount);
    QD_LAUNCH_SPLIT(w, rows, stream, quant_decode_k4_dp4a_split_kernel, qData,
                    superScalesF16, subScales, xq, xs, y, rows, blocksPerRow,
                    cols);
  }
}

int mantleCudaQuantDecodeK4Dp4aMulti(const uint8_t *const *qs,
                                     const uint16_t *const *sups,
                                     const uint8_t *const *subs,
                                     float *const *ys, const int *rows,
                                     int nSegs, const int8_t *xq,
                                     const float *xs, int cols,
                                     int blocksPerRow, int smCount,
                                     cudaStream_t stream) {
  if (nSegs < 1 || nSegs > QD_MAX_SEGS || !qs || !sups || !subs || !ys ||
      !rows || !xq || !xs || cols <= 0 || blocksPerRow <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  QuantDecodeK4SegArray sa;
  size_t total = 0;
  for (int i = 0; i < QD_MAX_SEGS; i++) {
    sa.seg[i] = QuantDecodeK4Seg{nullptr, nullptr, nullptr, nullptr, 0};
  }
  for (int i = 0; i < nSegs; i++) {
    if (!qs[i] || !sups[i] || !subs[i] || !ys[i] || rows[i] <= 0)
      return cudaErrorInvalidValue;
    sa.seg[i] = QuantDecodeK4Seg{qs[i], sups[i], subs[i], ys[i], rows[i]};
    total += static_cast<size_t>(rows[i]);
  }
  if (total > static_cast<size_t>(INT_MAX))
    return cudaErrorInvalidValue;
  sa.nSegs = nSegs;
  sa.totalRows = static_cast<int>(total);
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const size_t k4_hi = (smCount > 0) ? (static_cast<size_t>(smCount) * 32) : 1024;
  const size_t k4_mid = (smCount > 0) ? (static_cast<size_t>(smCount) * 16) : 512;
  if (total >= k4_hi) {
    constexpr int kRows = 4;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k4_dp4a_multi_kernel<kRows>, sa,
        xq, xs, cols, blocksPerRow));
  } else if (total >= k4_mid) {
    constexpr int kRows = 2;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k4_dp4a_multi_kernel<kRows>, sa,
        xq, xs, cols, blocksPerRow));
  } else {
    const int w = qd_choose_warps_per_row(total, blocksPerRow, smCount);
    QD_LAUNCH_SPLIT(w, total, stream, quant_decode_k4_dp4a_multi_split_kernel,
                    sa, xq, xs, cols, blocksPerRow);
  }
}

// `formats[i]` is TABLE_NQ4 or TABLE_TQ and `groups[i]` its scale group in
// columns (32, 64 or 128 for nq4; 64, 128 or 256 for tq).
int mantleCudaQuantDecodeTableDp4a(const uint8_t *const *qs,
                                   const uint16_t *const *scales,
                                   float *const *ys, const int *rows,
                                   const int *formats, const int *groups,
                                   int nSegs, const int8_t *xq,
                                   const float *xs, int cols, int blocksPerRow,
                                   int smCount, cudaStream_t stream) {
  if (nSegs < 1 || nSegs > QD_MAX_SEGS || !qs || !scales || !ys || !rows ||
      !formats || !groups || !xq || !xs || cols <= 0 || blocksPerRow <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  QuantDecodeTableSegArray sa;
  for (int i = 0; i < QD_MAX_SEGS; i++)
    sa.seg[i] = QuantDecodeTableSeg{nullptr, nullptr, nullptr, 0, 0, 0, 0};
  size_t total = 0;
  for (int i = 0; i < nSegs; i++) {
    const int g = groups[i];
    if (!qs[i] || !scales[i] || !ys[i] || rows[i] <= 0 ||
        !table_group_valid(formats[i], g))
      return cudaErrorInvalidValue;
    sa.seg[i] = QuantDecodeTableSeg{qs[i], scales[i], ys[i], rows[i],
                                    (cols + g - 1) / g, __builtin_ctz(g >> 5),
                                    formats[i]};
    total += static_cast<size_t>(rows[i]);
  }
  if (total > static_cast<size_t>(INT_MAX))
    return cudaErrorInvalidValue;
  sa.nSegs = nSegs;
  sa.totalRows = static_cast<int>(total);
  bool uniform = true;
  for (int i = 1; i < nSegs; i++) {
    if (formats[i] != formats[0]) {
      uniform = false;
      break;
    }
  }
  if (uniform) {
    const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
    const size_t hi = (smCount > 0) ? (static_cast<size_t>(smCount) * 32) : 1024;
    const size_t mid = (smCount > 0) ? (static_cast<size_t>(smCount) * 16) : 512;
    const int w = qd_choose_warps_per_row(total, blocksPerRow, smCount);
    auto launch_fmt = [&](auto fmt_tag) -> int {
      using Fmt = decltype(fmt_tag);
      if constexpr (Fmt::kIsNq4) {
        if (w == 1 && total >= hi) {
          constexpr int kRows = 4;
          const int rpb = QD_ROWS_PER_BLOCK * kRows;
          const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
          return static_cast<int>(mantle_launch_pdl(
              stream, grid, threads, 0,
              quant_decode_table_dp4a_fmt_multi_kernel<Fmt, kRows>, sa, xq, xs,
              cols, blocksPerRow));
        } else if (w == 1 && total >= mid) {
          constexpr int kRows = 2;
          const int rpb = QD_ROWS_PER_BLOCK * kRows;
          const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
          return static_cast<int>(mantle_launch_pdl(
              stream, grid, threads, 0,
              quant_decode_table_dp4a_fmt_multi_kernel<Fmt, kRows>, sa, xq, xs,
              cols, blocksPerRow));
        }
      }
      auto launch_w = [&](auto w_tag) -> int {
        constexpr int kW = decltype(w_tag)::value;
        const int t = (kW >= 4) ? (kW * QD_WARP) : (QD_ROWS_PER_BLOCK * QD_WARP);
        const unsigned g = (kW >= 4)
                               ? static_cast<unsigned>(total)
                               : static_cast<unsigned>(
                                     (total + (QD_ROWS_PER_BLOCK / kW) - 1) /
                                     (QD_ROWS_PER_BLOCK / kW));
        return static_cast<int>(mantle_launch_pdl(
            stream, g, t, 0, quant_decode_table_dp4a_fmt_split_kernel<Fmt, kW>,
            sa, xq, xs, cols, blocksPerRow));
      };
      switch (w) {
        case 8:
          return launch_w(std::integral_constant<int, 8>{});
        case 4:
          return launch_w(std::integral_constant<int, 4>{});
        case 2:
          return launch_w(std::integral_constant<int, 2>{});
        default:
          return launch_w(std::integral_constant<int, 1>{});
      }
    };
    switch (formats[0]) {
      case TABLE_TQ:
        return launch_fmt(TqFormat{});
      case TABLE_TC2:
        return launch_fmt(TcFormat<2>{});
      case TABLE_TC3:
        return launch_fmt(TcFormat<3>{});
      default:
        return launch_fmt(Nq4Format{});
    }
  }
  const int w = qd_choose_warps_per_row(total, blocksPerRow, smCount);
  QD_LAUNCH_SPLIT(w, total, stream, quant_decode_table_dp4a_kernel, sa, xq, xs,
                  cols, blocksPerRow);
}

int mantleCudaQuantMatVecTableF32(const uint8_t *q, const uint16_t *scales,
                                  int format, int group, const float *x,
                                  float *y, int rows, int blocksPerRow,
                                  int cols, cudaStream_t stream) {
  if (!q || !scales || !x || !y || rows <= 0 || blocksPerRow <= 0 ||
      cols <= 0 || !table_group_valid(format, group))
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const unsigned grid = static_cast<unsigned>(
      (static_cast<size_t>(rows) + QD_ROWS_PER_BLOCK - 1) / QD_ROWS_PER_BLOCK);
  const int groupsPerRow = (cols + group - 1) / group;
  const int gshift = __builtin_ctz(group >> 5);
  switch (format) {
    case TABLE_TQ:
      quant_matvec_table_exact_kernel<TqFormat><<<grid, threads, 0, stream>>>(
          q, scales, x, y, rows, blocksPerRow, cols, groupsPerRow, gshift);
      break;
    case TABLE_TC2:
      quant_matvec_table_exact_kernel<TcFormat<2>><<<grid, threads, 0, stream>>>(
          q, scales, x, y, rows, blocksPerRow, cols, groupsPerRow, gshift);
      break;
    case TABLE_TC3:
      quant_matvec_table_exact_kernel<TcFormat<3>><<<grid, threads, 0, stream>>>(
          q, scales, x, y, rows, blocksPerRow, cols, groupsPerRow, gshift);
      break;
    default:
      quant_matvec_table_exact_kernel<Nq4Format><<<grid, threads, 0, stream>>>(
          q, scales, x, y, rows, blocksPerRow, cols, groupsPerRow, gshift);
      break;
  }
  return (int)cudaGetLastError();
}

} // extern "C"

// Per-expert slice descriptor for device-indexed level-table MoE kernels.
// Layout matches `ffi::QuantTableExpertDesc` on the Rust side.
struct QuantTableExpertDesc {
  uint64_t qOff;       // byte offset into base q buffer
  uint64_t scaleOff;   // uint16_t element offset into base scales buffer
  int32_t groupsPerRow;
  int32_t gshift;      // __builtin_ctz(group >> 5)
  int32_t format;      // TABLE_NQ4 (0) or TABLE_TQ (1)
  int32_t pad;
};

// Multi-row full-warp level-table dot product: loads each 16-byte activation
// half-block and its scale once in registers and accumulates into `acc[0..kRows)`
// for consecutive rows of the same expert.
template <typename Format, int kRows, bool kScaleByWeight>
__device__ __forceinline__ void qd_table_rows_dot_accum(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int lane, float weight, float acc[kRows]) {
  const size_t row_bytes = Format::row_bytes(blocks_per_row);
  qd_table_rows_dot_core<Format, kRows, kScaleByWeight>(
      qBase + d.qOff + static_cast<size_t>(row0) * row_bytes,
      scalesBase + d.scaleOff + static_cast<size_t>(row0) * d.groupsPerRow,
      d.groupsPerRow, d.gshift, row0, rows, xq, xs, blocks_per_row, cols, lane,
      weight, acc);
}

// 16-lane half-warp level-table dot product for `blocks_per_row <= 16`
// (cols <= 512): each lane `subLane` owns one full 32-element block
// (`blk = subLane`) in a single step with coalesced 16-byte nq4 loads, while
// two half-warps process two routed slots in parallel before one final 32-lane
// warp reduction.
template <typename Format, int kRows>
__device__ __forceinline__ void qd_table_rows_dot_halfwarp_accum(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int subLane, float weight, float acc[kRows]) {
  const int full_blocks = min(blocks_per_row, cols >> 5);
  const size_t row_bytes = Format::row_bytes(blocks_per_row);
  const uint8_t *wbase = qBase + d.qOff + static_cast<size_t>(row0) * row_bytes;
  const uint16_t *sbase =
      scalesBase + d.scaleOff + static_cast<size_t>(row0) * d.groupsPerRow;

  if (subLane < full_blocks) {
    const int blk = subLane;
    const int8_t *xblk = xq + static_cast<size_t>(blk) * QD_BLOCK;
    const float xs_w = __ldg(xs + blk) * weight;
    const int gidx = blk >> d.gshift;
    Format::template accum_rows_full32<kRows>(
        wbase, row_bytes, sbase, d.groupsPerRow, row0, rows, blk, gidx, xblk,
        xs_w, acc);
  }

  if (full_blocks < blocks_per_row) {
    const int rem = cols - (full_blocks << 5);
    if (rem > 0) {
      const int blk = full_blocks;
      const float xs_w = __ldg(xs + blk) * weight;
      const int gidx = blk >> d.gshift;
      const int8_t *xblk = xq + static_cast<size_t>(blk) * QD_BLOCK;
      const bool v0 = subLane < rem;
      const bool v1 = (subLane + 16) < rem;
      if (v0 || v1) {
        const int xv0 = v0 ? __ldg(xblk + subLane) : 0;
        const int xv1 = v1 ? __ldg(xblk + subLane + 16) : 0;
#pragma unroll
        for (int r = 0; r < kRows; r++) {
          if (row0 + r >= rows)
            break;
          const uint8_t *wrow = wbase + static_cast<size_t>(r) * row_bytes;
          const float sc =
              table_bf16_to_f32(__ldg(
                  sbase + static_cast<size_t>(r) * d.groupsPerRow + gidx)) *
              xs_w;
          int partial = 0;
          if (v0)
            partial += Format::weight1(wrow, blk, subLane) * xv0;
          if (v1)
            partial += Format::weight1(wrow, blk, subLane + 16) * xv1;
          acc[r] = fmaf(sc, static_cast<float>(partial), acc[r]);
        }
      }
    }
  }
}

// Format specialization mode for table MoE kernels (`formatHint`:
// `0 = Nq4, 1 = Tq, 2 = Tc2, 3 = Tc3, other = Mixed/Dynamic`).
enum TableFmtMode {
  TABLE_FMT_DYNAMIC = 0,
  TABLE_FMT_NQ4 = 1,
  TABLE_FMT_TQ = 2,
  TABLE_FMT_TC2 = 3,
  TABLE_FMT_TC3 = 4,
};

static inline int qd_format_hint_to_mode(int formatHint) {
  if (formatHint == TABLE_NQ4)
    return TABLE_FMT_NQ4;
  if (formatHint == TABLE_TQ)
    return TABLE_FMT_TQ;
  if (formatHint == TABLE_TC2)
    return TABLE_FMT_TC2;
  if (formatHint == TABLE_TC3)
    return TABLE_FMT_TC3;
  return TABLE_FMT_DYNAMIC;
}

template <int FmtMode, int kRows, bool kScaleByWeight>
__device__ __forceinline__ void qd_table_rows_dot_dispatch(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int lane, float weight, float acc[kRows]) {
  if constexpr (FmtMode == TABLE_FMT_NQ4) {
    qd_table_rows_dot_accum<Nq4Format, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  } else if constexpr (FmtMode == TABLE_FMT_TQ) {
    qd_table_rows_dot_accum<TqFormat, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  } else if constexpr (FmtMode == TABLE_FMT_TC2) {
    qd_table_rows_dot_accum<TcFormat<2>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  } else if constexpr (FmtMode == TABLE_FMT_TC3) {
    qd_table_rows_dot_accum<TcFormat<3>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  } else if (d.format == TABLE_TQ) {
    qd_table_rows_dot_accum<TqFormat, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  } else if (d.format == TABLE_TC2) {
    qd_table_rows_dot_accum<TcFormat<2>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  } else if (d.format == TABLE_TC3) {
    qd_table_rows_dot_accum<TcFormat<3>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  } else {
    qd_table_rows_dot_accum<Nq4Format, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc);
  }
}

template <int FmtMode, int kRows>
__device__ __forceinline__ void qd_table_rows_dot_halfwarp_dispatch(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int subLane, float weight, float acc[kRows]) {
  if constexpr (FmtMode == TABLE_FMT_NQ4) {
    qd_table_rows_dot_halfwarp_accum<Nq4Format, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  } else if constexpr (FmtMode == TABLE_FMT_TQ) {
    qd_table_rows_dot_halfwarp_accum<TqFormat, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  } else if constexpr (FmtMode == TABLE_FMT_TC2) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<2>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  } else if constexpr (FmtMode == TABLE_FMT_TC3) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<3>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  } else if (d.format == TABLE_TQ) {
    qd_table_rows_dot_halfwarp_accum<TqFormat, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  } else if (d.format == TABLE_TC2) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<2>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  } else if (d.format == TABLE_TC3) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<3>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  } else {
    qd_table_rows_dot_halfwarp_accum<Nq4Format, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc);
  }
}

__device__ __forceinline__ float qd_swiglu_value(
    float g, float u, int actMode, float gateCap, float upCap) {
  const float sig = 1.0f / (1.0f + expf(-g));
  if (actMode == 0)
    return sig * g * u;
  return (gateCap * tanhf(g / gateCap)) * sig * (upCap * tanhf(u / upCap));
}

// Gate/Up projection for `topK` selected experts indexed directly on the device.
// Separate experts (`qUp != nullptr`): `rows` is `intermediate`, `grid.x` is
// `2 * halfBlocks` so gate and up never share a warp, and output per slot is
// `[gate(rows), up(rows)]` (halves layout).
// Stacked experts (`qUp == nullptr`): `rows` is `2 * intermediate` and output
// per slot keeps the stacked tensor's row order.
template <int FmtMode, int kRows>
__global__ void moe_table_gate_up_dp4a_kernel(
    const uint8_t *__restrict__ qGate, const uint16_t *__restrict__ scalesGate,
    const QuantTableExpertDesc *__restrict__ descGate,
    const uint8_t *__restrict__ qUp, const uint16_t *__restrict__ scalesUp,
    const QuantTableExpertDesc *__restrict__ descUp,
    const int *__restrict__ expertIds, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, float *__restrict__ y, int rows,
    int halfBlocks, int topK, int numExperts, int cols, int blocksPerRow) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warpsPerBlock = blockDim.x / QD_WARP;
  const int tok = blockIdx.z;
  const int slot = blockIdx.y;
  const bool useUp = (qUp != nullptr && static_cast<int>(blockIdx.x) >= halfBlocks);
  const int localBlock =
      useUp ? (static_cast<int>(blockIdx.x) - halfBlocks) : static_cast<int>(blockIdx.x);
  const int localRow0 = (localBlock * warpsPerBlock + warp) * kRows;
  if (slot >= topK || localRow0 >= rows)
    return;

  const int flatSlot = tok * topK + slot;
  const int outRowsPerSlot = (qUp != nullptr) ? (2 * rows) : rows;
  const int outRow0 = (useUp ? rows : 0) + localRow0;
  float *outPtr = y + static_cast<size_t>(flatSlot) * outRowsPerSlot + outRow0;
  const int eid = __ldg(expertIds + flatSlot);
  if (eid < 0 || eid >= numExperts) {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (localRow0 + r < rows)
          outPtr[r] = 0.0f;
      }
    }
    return;
  }

  const int8_t *xqTok = xq + static_cast<size_t>(tok) * blocksPerRow * QD_BLOCK;
  const float *xsTok = xs + static_cast<size_t>(tok) * blocksPerRow;
  const uint8_t *qBase = useUp ? qUp : qGate;
  const uint16_t *scalesBase = useUp ? scalesUp : scalesGate;
  const QuantTableExpertDesc d = useUp ? descUp[eid] : descGate[eid];
  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; r++)
    acc[r] = 0.0f;
  qd_table_rows_dot_dispatch<FmtMode, kRows, false>(
      qBase, scalesBase, d, localRow0, rows, xqTok, xsTok, blocksPerRow, cols,
      lane, 1.0f, acc);
#pragma unroll
  for (int r = 0; r < kRows; r++) {
    const float total = qd_warp_reduce_sum(acc[r]);
    if (lane == 0 && localRow0 + r < rows)
      outPtr[r] = total;
  }
}

// Fused gate_up + SwiGLU activation + int8 activation quantization per
// 32-element output block (`blk = blockIdx.x`, `slot = blockIdx.y`,
// `tok = blockIdx.z`), eliminating the `topK * 2 * width` F32 intermediate.
template <int FmtMode>
__global__ void moe_table_gate_up_act_quant_dp4a_kernel(
    const uint8_t *__restrict__ qGate, const uint16_t *__restrict__ scalesGate,
    const QuantTableExpertDesc *__restrict__ descGate,
    const uint8_t *__restrict__ qUp, const uint16_t *__restrict__ scalesUp,
    const QuantTableExpertDesc *__restrict__ descUp,
    const int *__restrict__ expertIds, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int8_t *__restrict__ actXq,
    float *__restrict__ actXs, int width, int topK, int numExperts, int cols,
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int blk = blockIdx.x;
  const int slot = blockIdx.y;
  const int tok = blockIdx.z;
  const int flatSlot = tok * topK + slot;
  const int idx0 = blk * QD_BLOCK + warp * 4;
  __shared__ float sAct[QD_BLOCK];
  MANTLE_PDL_WAIT();

  const int eid = __ldg(expertIds + flatSlot);
  if (eid >= 0 && eid < numExperts && idx0 < width) {
    const int8_t *xqTok = xq + static_cast<size_t>(tok) * xBpr * QD_BLOCK;
    const float *xsTok = xs + static_cast<size_t>(tok) * xBpr;
    const QuantTableExpertDesc dGate = descGate[eid];
    float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qUp != nullptr) {
      const QuantTableExpertDesc dUp = descUp[eid];
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qGate, scalesGate, dGate, idx0, width, xqTok, xsTok, xBpr, cols, lane,
          1.0f, gate);
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qUp, scalesUp, dUp, idx0, width, xqTok, xsTok, xBpr, cols, lane,
          1.0f, up);
    } else if (layout == 0) {
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qGate, scalesGate, dGate, idx0, width, xqTok, xsTok, xBpr, cols, lane,
          1.0f, gate);
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qGate, scalesGate, dGate, width + idx0, 2 * width, xqTok, xsTok, xBpr,
          cols, lane, 1.0f, up);
    } else {
      float pair0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qGate, scalesGate, dGate, 2 * idx0, 2 * width, xqTok, xsTok, xBpr,
          cols, lane, 1.0f, pair0);
      gate[0] = pair0[0];
      up[0] = pair0[1];
      gate[1] = pair0[2];
      up[1] = pair0[3];
      if (idx0 + 2 < width) {
        float pair1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        qd_table_rows_dot_dispatch<FmtMode, 4, false>(
            qGate, scalesGate, dGate, 2 * idx0 + 4, 2 * width, xqTok, xsTok,
            xBpr, cols, lane, 1.0f, pair1);
        gate[2] = pair1[0];
        up[2] = pair1[1];
        gate[3] = pair1[2];
        up[3] = pair1[3];
      }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const float g = qd_warp_reduce_sum(gate[r]);
      const float u = qd_warp_reduce_sum(up[r]);
      if (lane == 0) {
        sAct[warp * 4 + r] =
            (idx0 + r < width) ? qd_swiglu_value(g, u, actMode, gateCap, upCap) : 0.0f;
      }
    }
  } else if (lane == 0) {
#pragma unroll
    for (int r = 0; r < 4; r++)
      sAct[warp * 4 + r] = 0.0f;
  }
  __syncthreads();
  if (warp == 0) {
    const int col = blk * QD_BLOCK + lane;
    const int valid = col < width;
    qd_quantize_block(valid ? sAct[lane] : 0.0f, valid, lane,
                      actXq + static_cast<size_t>(flatSlot) * actBpr * QD_BLOCK,
                      actXs + static_cast<size_t>(flatSlot) * actBpr, blk);
  }
  MANTLE_PDL_TRIGGER();
}

// Applies gated activation (SiLU or softcapped SwiGLU) to `topK` gate/up slots
// (`layout == 0`: halves, `layout == 1`: interleaved) and quantizes each slot's
// output to int8 blocks for the down projection.
__global__ void moe_act_quantize_kernel(const float *__restrict__ gateUp,
                                        int8_t *__restrict__ actXq,
                                        float *__restrict__ actXs, int width,
                                        int blocksPerRow, int topK, int layout,
                                        int actMode, float gateCap,
                                        float upCap) {
  const int blk = blockIdx.x;
  const int slot = blockIdx.y;
  if (blk >= blocksPerRow || slot >= topK)
    return;
  const int lane = threadIdx.x;
  const int col = blk * QD_BLOCK + lane;
  const int valid = col < width;
  float val = 0.0f;
  if (valid) {
    const size_t slotBase = static_cast<size_t>(slot) * static_cast<size_t>(width) * 2;
    const float g = (layout == 1) ? __ldg(gateUp + slotBase + 2 * col)
                                  : __ldg(gateUp + slotBase + col);
    const float u = (layout == 1) ? __ldg(gateUp + slotBase + 2 * col + 1)
                                  : __ldg(gateUp + slotBase + width + col);
    val = qd_swiglu_value(g, u, actMode, gateCap, upCap);
  }
  qd_quantize_block(val, valid, lane,
                    actXq + static_cast<size_t>(slot) * blocksPerRow * QD_BLOCK,
                    actXs + static_cast<size_t>(slot) * blocksPerRow, blk);
}

// Block-64 RHT variant of `moe_act_quantize_kernel` for `tc2`/`tc3` down
// projections: computes SwiGLU, applies `rht64_warp_forward` in registers on
// each full 64-element pair of blocks, and quantizes directly to int8 blocks.
__global__ void moe_act_quantize_rht64_kernel(
    const float *__restrict__ gateUp, int8_t *__restrict__ actXq,
    float *__restrict__ actXs, int width, int blocksPerRow, int topK,
    int layout, int actMode, float gateCap, float upCap) {
  const int b64 = blockIdx.x;
  const int slot = blockIdx.y;
  const int b0 = b64 * 2;
  if (b0 >= blocksPerRow || slot >= topK)
    return;
  const int b1 = b0 + 1;
  const int lane = threadIdx.x;
  const int c0 = b0 * QD_BLOCK + lane;
  const int c1 = b1 * QD_BLOCK + lane;
  const int valid0 = c0 < width;
  const int valid1 = (b1 < blocksPerRow) && (c1 < width);
  const size_t slotBase =
      static_cast<size_t>(slot) * static_cast<size_t>(width) * 2;
  float v0 = 0.0f;
  if (valid0) {
    const float g = (layout == 1) ? __ldg(gateUp + slotBase + 2 * c0)
                                  : __ldg(gateUp + slotBase + c0);
    const float u = (layout == 1) ? __ldg(gateUp + slotBase + 2 * c0 + 1)
                                  : __ldg(gateUp + slotBase + width + c0);
    v0 = qd_swiglu_value(g, u, actMode, gateCap, upCap);
  }
  float v1 = 0.0f;
  if (valid1) {
    const float g = (layout == 1) ? __ldg(gateUp + slotBase + 2 * c1)
                                  : __ldg(gateUp + slotBase + c1);
    const float u = (layout == 1) ? __ldg(gateUp + slotBase + 2 * c1 + 1)
                                  : __ldg(gateUp + slotBase + width + c1);
    v1 = qd_swiglu_value(g, u, actMode, gateCap, upCap);
  }
  if (b0 * QD_BLOCK + 64 <= width) {
    rht64_warp_forward(v0, v1, lane);
  }
  int8_t *xq_slot = actXq + static_cast<size_t>(slot) * blocksPerRow * QD_BLOCK;
  float *xs_slot = actXs + static_cast<size_t>(slot) * blocksPerRow;
  qd_quantize_block(v0, valid0, lane, xq_slot, xs_slot, b0);
  if (b1 < blocksPerRow) {
    qd_quantize_block(v1, valid1, lane, xq_slot, xs_slot, b1);
  }
}

// Down projection + weighted slot reduction in deterministic order with zero
// host synchronization or atomics. Accumulates weighted per-lane contributions
// across all slots and reduces once per output row at the end. When
// `kHalfWarp` is true (`blocksPerRow <= 16 && topK >= 2`), two 16-lane
// half-warps evaluate even and odd slots in parallel before the final 32-lane
// warp reduction sums both halves together.
template <int FmtMode, int kRows, int kSlotWarps>
__global__ void moe_table_down_accum_slot_dp4a_kernel(
    const uint8_t *__restrict__ qDown, const uint16_t *__restrict__ scalesDown,
    const QuantTableExpertDesc *__restrict__ descDown,
    const int *__restrict__ expertIds, const float *__restrict__ expertWeights,
    const int8_t *__restrict__ actXq, const float *__restrict__ actXs,
    float *__restrict__ out, int accumulate, int rows, int cols,
    int blocksPerRow, int topK, int numExperts) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int tok = blockIdx.y;
  const int row0 = static_cast<int>(blockIdx.x) * kRows;
  if (row0 >= rows)
    return;
  MANTLE_PDL_WAIT();

  const size_t tokSlotBase = static_cast<size_t>(tok) * topK;
  const int *tokExpertIds = expertIds + tokSlotBase;
  const float *tokExpertWeights = expertWeights + tokSlotBase;
  const int8_t *tokActXq =
      actXq + tokSlotBase * static_cast<size_t>(blocksPerRow) * QD_BLOCK;
  const float *tokActXs = actXs + tokSlotBase * static_cast<size_t>(blocksPerRow);
  float *tokOut = out + static_cast<size_t>(tok) * rows;

  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; r++)
    acc[r] = 0.0f;

  for (int slot = warp; slot < topK; slot += kSlotWarps) {
    const float w = __ldg(tokExpertWeights + slot);
    const int eid = __ldg(tokExpertIds + slot);
    if (w == 0.0f || eid < 0 || eid >= numExperts)
      continue;
    const QuantTableExpertDesc d = descDown[eid];
    const int8_t *xqSlot =
        tokActXq + static_cast<size_t>(slot) * blocksPerRow * QD_BLOCK;
    const float *xsSlot = tokActXs + static_cast<size_t>(slot) * blocksPerRow;
    qd_table_rows_dot_dispatch<FmtMode, kRows, true>(
        qDown, scalesDown, d, row0, rows, xqSlot, xsSlot, blocksPerRow, cols,
        lane, w, acc);
  }

  __shared__ float smem[kSlotWarps][kRows];
#pragma unroll
  for (int r = 0; r < kRows; r++) {
    const float wsum = qd_warp_reduce_sum(acc[r]);
    if (lane == 0)
      smem[warp][r] = wsum;
  }
  __syncthreads();
  if (threadIdx.x < kRows && row0 + threadIdx.x < rows) {
    const int r = threadIdx.x;
    float total = 0.0f;
#pragma unroll
    for (int s = 0; s < kSlotWarps; s++)
      total += smem[s][r];
    tokOut[row0 + r] = accumulate ? (tokOut[row0 + r] + total) : total;
  }
}

template <int FmtMode, int kRows, bool kHalfWarp>
__global__ void moe_table_down_accum_dp4a_kernel(
    const uint8_t *__restrict__ qDown, const uint16_t *__restrict__ scalesDown,
    const QuantTableExpertDesc *__restrict__ descDown,
    const int *__restrict__ expertIds, const float *__restrict__ expertWeights,
    const int8_t *__restrict__ actXq, const float *__restrict__ actXs,
    float *__restrict__ out, int accumulate, int rows, int cols,
    int blocksPerRow, int topK, int numExperts) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int warpsPerBlock = blockDim.x / QD_WARP;
  const int tok = blockIdx.y;
  const int row0 = (blockIdx.x * warpsPerBlock + warp) * kRows;
  if (row0 >= rows)
    return;
  MANTLE_PDL_WAIT();

  const size_t tokSlotBase = static_cast<size_t>(tok) * topK;
  const int *tokExpertIds = expertIds + tokSlotBase;
  const float *tokExpertWeights = expertWeights + tokSlotBase;
  const int8_t *tokActXq =
      actXq + tokSlotBase * static_cast<size_t>(blocksPerRow) * QD_BLOCK;
  const float *tokActXs = actXs + tokSlotBase * static_cast<size_t>(blocksPerRow);
  float *tokOut = out + static_cast<size_t>(tok) * rows;

  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; r++)
    acc[r] = 0.0f;

  if constexpr (kHalfWarp) {
    const int halfWarp = lane >> 4;
    const int subLane = lane & 15;
    for (int slot = halfWarp; slot < topK; slot += 2) {
      const float w = __ldg(tokExpertWeights + slot);
      const int eid = __ldg(tokExpertIds + slot);
      if (w == 0.0f || eid < 0 || eid >= numExperts)
        continue;
      const QuantTableExpertDesc d = descDown[eid];
      const int8_t *xqSlot =
          tokActXq + static_cast<size_t>(slot) * blocksPerRow * QD_BLOCK;
      const float *xsSlot = tokActXs + static_cast<size_t>(slot) * blocksPerRow;
      qd_table_rows_dot_halfwarp_dispatch<FmtMode, kRows>(
          qDown, scalesDown, d, row0, rows, xqSlot, xsSlot, blocksPerRow, cols,
          subLane, w, acc);
    }
  } else {
    for (int slot = 0; slot < topK; slot++) {
      const float w = __ldg(tokExpertWeights + slot);
      const int eid = __ldg(tokExpertIds + slot);
      if (w == 0.0f || eid < 0 || eid >= numExperts)
        continue;
      const QuantTableExpertDesc d = descDown[eid];
      const int8_t *xqSlot =
          tokActXq + static_cast<size_t>(slot) * blocksPerRow * QD_BLOCK;
      const float *xsSlot = tokActXs + static_cast<size_t>(slot) * blocksPerRow;
      qd_table_rows_dot_dispatch<FmtMode, kRows, true>(
          qDown, scalesDown, d, row0, rows, xqSlot, xsSlot, blocksPerRow, cols,
          lane, w, acc);
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; r++) {
    const float total = qd_warp_reduce_sum(acc[r]);
    if (lane == 0 && row0 + r < rows)
      tokOut[row0 + r] = accumulate ? (tokOut[row0 + r] + total) : total;
  }
}

#define QD_DISPATCH_FMT_MODE(HINT, FN, ...)                                    \
  do {                                                                         \
    switch (qd_format_hint_to_mode(HINT)) {                                    \
      case TABLE_FMT_NQ4:                                                      \
        return FN<TABLE_FMT_NQ4>(__VA_ARGS__);                                 \
      case TABLE_FMT_TQ:                                                       \
        return FN<TABLE_FMT_TQ>(__VA_ARGS__);                                  \
      case TABLE_FMT_TC2:                                                      \
        return FN<TABLE_FMT_TC2>(__VA_ARGS__);                                 \
      case TABLE_FMT_TC3:                                                      \
        return FN<TABLE_FMT_TC3>(__VA_ARGS__);                                 \
      default:                                                                 \
        return FN<TABLE_FMT_DYNAMIC>(__VA_ARGS__);                             \
    }                                                                          \
  } while (0)

template <int FmtMode, int kRows>
static void launch_moe_table_gate_up_dp4a(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int nTokens, int topK, int numExperts, int cols, int blocksPerRow,
    cudaStream_t stream) {
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const int rpb = QD_ROWS_PER_BLOCK * kRows;
  const int halfBlocks =
      static_cast<int>((static_cast<size_t>(rows) + rpb - 1) / rpb);
  const unsigned gridX =
      static_cast<unsigned>((qUp != nullptr) ? (2 * halfBlocks) : halfBlocks);
  const dim3 grid(gridX, static_cast<unsigned>(topK),
                  static_cast<unsigned>(nTokens));
  moe_table_gate_up_dp4a_kernel<FmtMode, kRows><<<grid, threads, 0, stream>>>(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, y,
      rows, halfBlocks, topK, numExperts, cols, blocksPerRow);
}

template <int FmtMode>
static int launch_moe_table_gate_up_dp4a_typed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int nTokens, int topK, int numExperts, int cols, int blocksPerRow,
    cudaStream_t stream) {
  const int outRowsPerSlot = (qUp != nullptr) ? (2 * rows) : rows;
  if (outRowsPerSlot >= 512) {
    launch_moe_table_gate_up_dp4a<FmtMode, 2>(
        qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
        y, rows, nTokens, topK, numExperts, cols, blocksPerRow, stream);
  } else {
    launch_moe_table_gate_up_dp4a<FmtMode, 1>(
        qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
        y, rows, nTokens, topK, numExperts, cols, blocksPerRow, stream);
  }
  return (int)cudaGetLastError();
}

static int launch_moe_table_gate_up_dp4a_dispatch(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int nTokens, int topK, int numExperts, int cols, int blocksPerRow,
    int formatHint, cudaStream_t stream) {
  if (!qGate || !scalesGate || !descGate || !expertIds || !xq || !xs || !y ||
      rows <= 0 || nTokens <= 0 || topK <= 0 || numExperts <= 0 || cols <= 0 ||
      blocksPerRow <= 0)
    return cudaErrorInvalidValue;
  if (qUp != nullptr && (!scalesUp || !descUp))
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  QD_DISPATCH_FMT_MODE(formatHint, launch_moe_table_gate_up_dp4a_typed, qGate,
                       scalesGate, descGate, qUp, scalesUp, descUp, expertIds,
                       xq, xs, y, rows, nTokens, topK, numExperts, cols,
                       blocksPerRow, stream);
}

template <int FmtMode>
static int launch_moe_table_gate_up_act_quant_dp4a_typed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs,
    int8_t *actXq, float *actXs, int width, int nTokens, int topK,
    int numExperts, int cols, int xBpr, int actBpr, int layout, int actMode,
    float gateCap, float upCap, cudaStream_t stream) {
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const dim3 grid(static_cast<unsigned>(actBpr), static_cast<unsigned>(topK),
                  static_cast<unsigned>(nTokens));
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, threads, 0, moe_table_gate_up_act_quant_dp4a_kernel<FmtMode>,
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
      actXq, actXs, width, topK, numExperts, cols, xBpr, actBpr, layout,
      actMode, gateCap, upCap));
}

static int launch_moe_table_gate_up_act_quant_dp4a_dispatch(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs,
    int8_t *actXq, float *actXs, int width, int nTokens, int topK,
    int numExperts, int cols, int xBpr, int actBpr, int layout, int actMode,
    float gateCap, float upCap, int formatHint, cudaStream_t stream) {
  if (!qGate || !scalesGate || !descGate || !expertIds || !xq || !xs ||
      !actXq || !actXs || width <= 0 || nTokens <= 0 || topK <= 0 ||
      numExperts <= 0 || cols <= 0 || xBpr <= 0 || actBpr <= 0)
    return cudaErrorInvalidValue;
  if (qUp != nullptr && (!scalesUp || !descUp))
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(xBpr) * QD_BLOCK < static_cast<size_t>(cols) ||
      static_cast<size_t>(actBpr) * QD_BLOCK < static_cast<size_t>(width))
    return cudaErrorInvalidValue;
  if ((layout != 0 && layout != 1) || (actMode != 0 && actMode != 1))
    return cudaErrorInvalidValue;
  if (actMode == 1 && (!(gateCap > 0.0f) || !(upCap > 0.0f)))
    return cudaErrorInvalidValue;
  QD_DISPATCH_FMT_MODE(formatHint, launch_moe_table_gate_up_act_quant_dp4a_typed,
                       qGate, scalesGate, descGate, qUp, scalesUp, descUp,
                       expertIds, xq, xs, actXq, actXs, width, nTokens, topK,
                       numExperts, cols, xBpr, actBpr, layout, actMode, gateCap,
                       upCap, stream);
}

template <int FmtMode, int kRows, bool kHalfWarp>
static int launch_moe_table_down_accum_dp4a(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, cudaStream_t stream) {
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const int rpb = QD_ROWS_PER_BLOCK * kRows;
  const unsigned rowBlocks =
      static_cast<unsigned>((static_cast<size_t>(rows) + rpb - 1) / rpb);
  const dim3 grid(rowBlocks, static_cast<unsigned>(nTokens));
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, threads, 0,
      moe_table_down_accum_dp4a_kernel<FmtMode, kRows, kHalfWarp>, qDown,
      scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
      accumulate, rows, cols, blocksPerRow, topK, numExperts));
}

template <int FmtMode>
static int launch_moe_table_down_accum_dp4a_typed(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, cudaStream_t stream) {
  if (topK >= 8 && rows >= 256) {
    constexpr int kRows = 4;
    constexpr int kSlotWarps = 8;
    const unsigned rowBlocks =
        static_cast<unsigned>((static_cast<size_t>(rows) + kRows - 1) / kRows);
    const dim3 grid(rowBlocks, static_cast<unsigned>(nTokens));
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, kSlotWarps * QD_WARP, 0,
        moe_table_down_accum_slot_dp4a_kernel<FmtMode, kRows, kSlotWarps>, qDown,
        scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
        accumulate, rows, cols, blocksPerRow, topK, numExperts));
  } else if (topK >= 4 && rows >= 256) {
    constexpr int kRows = 2;
    constexpr int kSlotWarps = 4;
    const unsigned rowBlocks =
        static_cast<unsigned>((static_cast<size_t>(rows) + kRows - 1) / kRows);
    const dim3 grid(rowBlocks, static_cast<unsigned>(nTokens));
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, kSlotWarps * QD_WARP, 0,
        moe_table_down_accum_slot_dp4a_kernel<FmtMode, kRows, kSlotWarps>, qDown,
        scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
        accumulate, rows, cols, blocksPerRow, topK, numExperts));
  } else {
    const bool useHalfWarp = (blocksPerRow <= 16 && topK >= 2);
    if (rows >= 512) {
      if (useHalfWarp) {
        return launch_moe_table_down_accum_dp4a<FmtMode, 2, true>(
            qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
            out, accumulate, rows, cols, blocksPerRow, nTokens, topK,
            numExperts, stream);
      }
      return launch_moe_table_down_accum_dp4a<FmtMode, 2, false>(
          qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
          out, accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,
          stream);
    } else {
      if (useHalfWarp) {
        return launch_moe_table_down_accum_dp4a<FmtMode, 1, true>(
            qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
            out, accumulate, rows, cols, blocksPerRow, nTokens, topK,
            numExperts, stream);
      }
      return launch_moe_table_down_accum_dp4a<FmtMode, 1, false>(
          qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
          out, accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,
          stream);
    }
  }
}

static int launch_moe_table_down_accum_dp4a_dispatch(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, int formatHint, cudaStream_t stream) {
  if (!qDown || !scalesDown || !descDown || !expertIds || !expertWeights ||
      !actXq || !actXs || !out || rows <= 0 || cols <= 0 ||
      blocksPerRow <= 0 || nTokens <= 0 || topK <= 0 || numExperts <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  QD_DISPATCH_FMT_MODE(formatHint, launch_moe_table_down_accum_dp4a_typed, qDown,
                       scalesDown, descDown, expertIds, expertWeights, actXq,
                       actXs, out, accumulate, rows, cols, blocksPerRow,
                       nTokens, topK, numExperts, stream);
}

extern "C" {

int mantleCudaMoeTableGateUpDp4a(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int topK, int numExperts, int cols, int blocksPerRow,
    int formatHint, cudaStream_t stream) {
  return launch_moe_table_gate_up_dp4a_dispatch(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, y,
      rows, 1, topK, numExperts, cols, blocksPerRow, formatHint, stream);
}

int mantleCudaMoeTableGateUpDp4aBatch(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int nTokens, int topK, int numExperts, int cols, int blocksPerRow,
    int formatHint, cudaStream_t stream) {
  return launch_moe_table_gate_up_dp4a_dispatch(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, y,
      rows, nTokens, topK, numExperts, cols, blocksPerRow, formatHint, stream);
}

int mantleCudaMoeTableGateUpActQuantDp4a(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs,
    int8_t *actXq, float *actXs, int width, int nTokens, int topK,
    int numExperts, int cols, int xBpr, int actBpr, int layout, int actMode,
    float gateCap, float upCap, int formatHint, cudaStream_t stream) {
  return launch_moe_table_gate_up_act_quant_dp4a_dispatch(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
      actXq, actXs, width, nTokens, topK, numExperts, cols, xBpr, actBpr,
      layout, actMode, gateCap, upCap, formatHint, stream);
}

int mantleCudaMoeActQuantize(const float *gateUp, int8_t *actXq, float *actXs,
                             int width, int blocksPerRow, int topK, int layout,
                             int actMode, float gateCap, float upCap,
                             cudaStream_t stream) {
  if (!gateUp || !actXq || !actXs || width <= 0 || blocksPerRow <= 0 ||
      topK <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(width))
    return cudaErrorInvalidValue;
  if ((layout != 0 && layout != 1) || (actMode != 0 && actMode != 1))
    return cudaErrorInvalidValue;
  if (actMode == 1 && (!(gateCap > 0.0f) || !(upCap > 0.0f)))
    return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(blocksPerRow),
                  static_cast<unsigned>(topK));
  moe_act_quantize_kernel<<<grid, QD_WARP, 0, stream>>>(
      gateUp, actXq, actXs, width, blocksPerRow, topK, layout, actMode, gateCap,
      upCap);
  return (int)cudaGetLastError();
}

int mantleCudaMoeActQuantizeRht64(const float *gateUp, int8_t *actXq,
                                  float *actXs, int width, int blocksPerRow,
                                  int topK, int layout, int actMode,
                                  float gateCap, float upCap,
                                  cudaStream_t stream) {
  if (!gateUp || !actXq || !actXs || width <= 0 || blocksPerRow <= 0 ||
      topK <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(width))
    return cudaErrorInvalidValue;
  if ((layout != 0 && layout != 1) || (actMode != 0 && actMode != 1))
    return cudaErrorInvalidValue;
  if (actMode == 1 && (!(gateCap > 0.0f) || !(upCap > 0.0f)))
    return cudaErrorInvalidValue;
  const int blocks64 = (blocksPerRow + 1) >> 1;
  const dim3 grid(static_cast<unsigned>(blocks64),
                  static_cast<unsigned>(topK));
  moe_act_quantize_rht64_kernel<<<grid, QD_WARP, 0, stream>>>(
      gateUp, actXq, actXs, width, blocksPerRow, topK, layout, actMode, gateCap,
      upCap);
  return (int)cudaGetLastError();
}

int mantleCudaMoeTableDownAccumDp4a(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow, int topK,
    int numExperts, int formatHint, cudaStream_t stream) {
  return launch_moe_table_down_accum_dp4a_dispatch(
      qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
      accumulate, rows, cols, blocksPerRow, 1, topK, numExperts, formatHint,
      stream);
}

int mantleCudaMoeTableDownAccumDp4aBatch(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, int formatHint, cudaStream_t stream) {
  return launch_moe_table_down_accum_dp4a_dispatch(
      qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
      accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,
      formatHint, stream);
}

} // extern "C"

#define QD_MOE_TILE_M 8

// Multi-token level-table row dot: loads and unpacks each weight block and its
// bf16 scale once, then dots against up to `TILE_M` quantized activations in
// registers with the same per-lane fold order as `qd_table_row_dot`.
template <typename Format, int TILE_M>
__device__ __forceinline__ void qd_table_row_dot_tile(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, const size_t *sXqOff, const size_t *sXsOff,
    int m, int blocks_per_row, int cols, int lane, float sum[TILE_M]) {
#pragma unroll
  for (int j = 0; j < TILE_M; j++)
    sum[j] = 0.0f;

  const int full_blocks = min(blocks_per_row, cols >> 5);
  const int half = lane & 1;
  const uint8_t *wrow =
      qBase + d.qOff +
      static_cast<size_t>(row) * Format::row_bytes(blocks_per_row);
  const uint16_t *srow =
      scalesBase + d.scaleOff + static_cast<size_t>(row) * d.groupsPerRow;

  int b = 0;
  for (; b + QD_BLOCKS_PER_STEP <= full_blocks; b += QD_BLOCKS_PER_STEP) {
    const int blk = b + (lane >> 1);
    const uint4 w = Format::half16(wrow, blk, half);
    const float ws = table_bf16_to_f32(__ldg(srow + (blk >> d.gshift)));
    const size_t x_off = static_cast<size_t>(b) * QD_BLOCK + lane * 16;
    if (m == TILE_M) {
#pragma unroll
      for (int j = 0; j < TILE_M; j++) {
        const uint4 x = *reinterpret_cast<const uint4 *>(xq + sXqOff[j] + x_off);
        const float sc = ws * __ldg(xs + sXsOff[j] + blk);
        sum[j] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), sum[j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < TILE_M; j++) {
        if (j >= m)
          break;
        const uint4 x = *reinterpret_cast<const uint4 *>(xq + sXqOff[j] + x_off);
        const float sc = ws * __ldg(xs + sXsOff[j] + blk);
        sum[j] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), sum[j]);
      }
    }
  }
  if (b < full_blocks) {
    const int blk = b + (lane >> 1);
    if (blk < full_blocks) {
      const uint4 w = Format::half16(wrow, blk, half);
      const float ws = table_bf16_to_f32(__ldg(srow + (blk >> d.gshift)));
      const size_t x_off = static_cast<size_t>(blk) * QD_BLOCK + half * 16;
#pragma unroll
      for (int j = 0; j < TILE_M; j++) {
        if (j >= m)
          break;
        const uint4 x = *reinterpret_cast<const uint4 *>(xq + sXqOff[j] + x_off);
        const float sc = ws * __ldg(xs + sXsOff[j] + blk);
        sum[j] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), sum[j]);
      }
    }
  }
  if (full_blocks < blocks_per_row) {
    const int rem = cols - (full_blocks << 5);
    if (rem > 0 && lane < rem) {
      const int blk = full_blocks;
      const float ws = table_bf16_to_f32(__ldg(srow + (blk >> d.gshift)));
      const int qv = Format::weight1(wrow, blk, lane);
      const size_t x_off = static_cast<size_t>(blk) * QD_BLOCK + lane;
#pragma unroll
      for (int j = 0; j < TILE_M; j++) {
        if (j >= m)
          break;
        const float sc = ws * __ldg(xs + sXsOff[j] + blk);
        const int xv = __ldg(xq + sXqOff[j] + x_off);
        sum[j] = fmaf(sc * static_cast<float>(qv), static_cast<float>(xv),
                      sum[j]);
      }
    }
  }
}

// Expert-grouped multi-token level-table matmul (`grid.x` tiles output rows,
// `grid.y` indexes pre-tiled expert work items of up to `TILE_M` tokens each).
// Handles separate gate/up (`qUp != nullptr`), stacked gate_up (`qUp == nullptr`),
// and down projections (`inIndices == nullptr`, `outIndices == sortedSlots`).
template <int TILE_M>
__global__ void moe_table_grouped_dp4a_kernel(
    const uint8_t *__restrict__ qGate, const uint16_t *__restrict__ scalesGate,
    const QuantTableExpertDesc *__restrict__ descGate,
    const uint8_t *__restrict__ qUp, const uint16_t *__restrict__ scalesUp,
    const QuantTableExpertDesc *__restrict__ descUp,
    const int *__restrict__ tileExpert, const int *__restrict__ tileOffset,
    const int *__restrict__ tileLen, const int *__restrict__ inIndices,
    const int *__restrict__ outIndices, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, float *__restrict__ y, int rows,
    int numTiles, int numExperts, int cols, int blocksPerRow) {
  __shared__ size_t sXqOff[TILE_M];
  __shared__ size_t sXsOff[TILE_M];
  __shared__ int sOutRow[TILE_M];

  const int tile = blockIdx.y;
  if (tile >= numTiles)
    return;
  const int eid = tileExpert[tile];
  const int p0 = tileOffset[tile];
  const int m = tileLen[tile];
  if (eid < 0 || eid >= numExperts || m <= 0 || m > TILE_M)
    return;

  if (threadIdx.x < m) {
    const int p = p0 + threadIdx.x;
    const size_t ir = static_cast<size_t>(inIndices ? inIndices[p] : p);
    sXqOff[threadIdx.x] = ir * static_cast<size_t>(blocksPerRow) * QD_BLOCK;
    sXsOff[threadIdx.x] = ir * static_cast<size_t>(blocksPerRow);
    sOutRow[threadIdx.x] = outIndices ? outIndices[p] : p;
  }
  __syncthreads();

  const int lane = threadIdx.x & (QD_WARP - 1);
  const int outRow =
      blockIdx.x * (blockDim.x / QD_WARP) + threadIdx.x / QD_WARP;
  const int outRows = (qUp != nullptr) ? (2 * rows) : rows;
  if (outRow >= outRows)
    return;

  const bool useUp = (qUp != nullptr && outRow >= rows);
  const uint8_t *qBase = useUp ? qUp : qGate;
  const uint16_t *scalesBase = useUp ? scalesUp : scalesGate;
  const QuantTableExpertDesc d = useUp ? descUp[eid] : descGate[eid];
  const int localRow = useUp ? (outRow - rows) : outRow;

  float sum[TILE_M];
  switch (d.format) {
    case TABLE_TQ:
      qd_table_row_dot_tile<TqFormat, TILE_M>(
          qBase, scalesBase, d, localRow, xq, xs, sXqOff, sXsOff, m,
          blocksPerRow, cols, lane, sum);
      break;
    case TABLE_TC2:
      qd_table_row_dot_tile<TcFormat<2>, TILE_M>(
          qBase, scalesBase, d, localRow, xq, xs, sXqOff, sXsOff, m,
          blocksPerRow, cols, lane, sum);
      break;
    case TABLE_TC3:
      qd_table_row_dot_tile<TcFormat<3>, TILE_M>(
          qBase, scalesBase, d, localRow, xq, xs, sXqOff, sXsOff, m,
          blocksPerRow, cols, lane, sum);
      break;
    default:
      qd_table_row_dot_tile<Nq4Format, TILE_M>(
          qBase, scalesBase, d, localRow, xq, xs, sXqOff, sXsOff, m,
          blocksPerRow, cols, lane, sum);
      break;
  }

#pragma unroll
  for (int j = 0; j < TILE_M; j++) {
    if (j >= m)
      break;
    const float total = qd_warp_reduce_sum(sum[j]);
    if (lane == 0) {
      y[static_cast<size_t>(sOutRow[j]) * outRows + outRow] = total;
    }
  }
}

extern "C" int mantleCudaMoeTableGroupedDp4a(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *tileExpert, const int *tileOffset, const int *tileLen,
    const int *inIndices, const int *outIndices, const int8_t *xq,
    const float *xs, float *y, int rows, int numTiles, int numExperts, int cols,
    int blocksPerRow, cudaStream_t stream) {
  if (numTiles <= 0)
    return cudaSuccess;
  if (!qGate || !scalesGate || !descGate || !tileExpert || !tileOffset ||
      !tileLen || !xq || !xs || !y || rows <= 0 || numExperts <= 0 ||
      cols <= 0 || blocksPerRow <= 0 || numTiles > 65535)
    return cudaErrorInvalidValue;
  if (qUp != nullptr && (!scalesUp || !descUp))
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const int outRows = (qUp != nullptr) ? (2 * rows) : rows;
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const dim3 grid(
      static_cast<unsigned>(
          (static_cast<size_t>(outRows) + QD_ROWS_PER_BLOCK - 1) /
          QD_ROWS_PER_BLOCK),
      static_cast<unsigned>(numTiles));
  moe_table_grouped_dp4a_kernel<QD_MOE_TILE_M><<<grid, threads, 0, stream>>>(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
      tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles,
      numExperts, cols, blocksPerRow);
  return (int)cudaGetLastError();
}
