#include <climits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "mma_utils.h"
#include "pdl.h"
#include "q8_dot.h"
#include "quant_act.h"
#include "k4_dot.h"
#include "k6_dot.h"
#include "table_dot.h"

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
    __shared__ float smem[QD_ROWS_PER_BLOCK / W][W];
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
  if (active && warp_in_row == 0 && lane == 0)
    qd_store_seg_row(segs[seg], lrow, total);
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

template <int BITS, int ROWS>
__device__ __forceinline__ void qd_k_rows_dot(
    const uint8_t *__restrict__ q_data,
    const uint16_t *__restrict__ super_scales,
    const uint8_t *__restrict__ sub_scales, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int row0, int rows, int blocks_per_row,
    int full_blocks, int cols, int lane, float sum[ROWS], int warp_in_row = 0,
    int warps_per_row = 1) {
  if constexpr (BITS == 6) {
    qd_k6_rows_dot<ROWS>(q_data, super_scales, sub_scales, xq, xs, row0, rows,
                         blocks_per_row, full_blocks, cols, lane, sum,
                         warp_in_row, warps_per_row);
  } else {
    qd_k4_rows_dot<ROWS>(q_data, super_scales, sub_scales, xq, xs, row0, rows,
                         blocks_per_row, full_blocks, cols, lane, sum,
                         warp_in_row, warps_per_row);
  }
}

template <int BITS, int ROWS>
__global__ void quant_decode_k_dp4a_kernel(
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
  qd_k_rows_dot<BITS, ROWS>(q_data, super_scales, sub_scales, xq, xs, row0,
                            rows, blocks_per_row, full_blocks, cols, lane, sum);
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    const float total = qd_warp_reduce_sum(sum[r]);
    if (lane == 0 && row0 + r < rows)
      y[row0 + r] = total;
  }
}

template <int BITS, int W>
__global__ void quant_decode_k_dp4a_split_kernel(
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
    qd_k_rows_dot<BITS, 1>(q_data, super_scales, sub_scales, xq, xs, row, rows,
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
  float *y2;
  int rows;
  int splitHeadDim;
};

struct QuantDecodeK4SegArray {
  QuantDecodeK4Seg seg[QD_MAX_SEGS];
  int nSegs;
  int totalRows;
};

template <int BITS, int ROWS>
__global__ void quant_decode_k_dp4a_multi_kernel(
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
    qd_k_rows_dot<BITS, ROWS>(s.q, s.super_scales, s.sub_scales, xq, xs, lrow,
                              s.rows, blocks_per_row, full_blocks, cols, lane,
                              sum);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const float total = qd_warp_reduce_sum(sum[r]);
      if (lane == 0)
        qd_store_seg_row(s, lrow + r, total);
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
    qd_k_rows_dot<BITS, 1>(s.q, s.super_scales, s.sub_scales, xq, xs, lrow,
                           s.rows, blocks_per_row, full_blocks, cols, lane,
                           sum1);
    const float total = qd_warp_reduce_sum(sum1[0]);
    if (lane == 0)
      qd_store_seg_row(s, lrow, total);
    lrow++;
  }
}

template <int BITS, int W>
__global__ void quant_decode_k_dp4a_multi_split_kernel(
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
    qd_k_rows_dot<BITS, 1>(s.q, s.super_scales, s.sub_scales, xq, xs, lrow,
                           s.rows, blocks_per_row, full_blocks, cols, lane,
                           sum1, warp_in_row, W);
  }
  const float total = qd_reduce_row_split<W>(sum1[0], lane, warp);
  if (active && warp_in_row == 0 && lane == 0)
    qd_store_seg_row(sa.seg[seg], lrow, total);
}

// Multi-row full-warp level-table dot product: loads each 16-byte activation
// half-block and its scale once in registers and accumulates into `acc[0..kRows)`
// for consecutive rows sharing one format and scale geometry.
template <typename Format, int kRows, bool kScaleByWeight,
          typename Lut = TcGlobalLut>
__device__ __forceinline__ void qd_table_rows_dot_core(
    const uint8_t *__restrict__ wbase, const uint16_t *__restrict__ sbase,
    int groups_per_row, int gshift, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int lane, float weight, float acc[kRows],
    Lut lut = {}) {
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
    Format::template accum_rows_half16_warp<kRows>(
        wbase, row_bytes, sbase, groups_per_row, row0, rows, b, lane, blk, half,
        gidx, x, xs_val, acc, lut);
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
          x, xs_val, acc, lut);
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
            Format::scale_f32(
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
  __shared__ TableLutStorage<Format> s_lut;
  const auto lut = s_lut.init();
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
        s.gshift, lrow, s.rows, xq, xs, blocks_per_row, cols, lane, 1.0f, sum,
        lut);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const float total = qd_warp_reduce_sum(sum[r]);
      if (lane == 0)
        qd_store_seg_row(s, lrow + r, total);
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
        s.gshift, lrow, s.rows, xq, xs, blocks_per_row, cols, lane, 1.0f, sum1,
        lut);
    const float total = qd_warp_reduce_sum(sum1[0]);
    if (lane == 0)
      qd_store_seg_row(s, lrow, total);
    lrow++;
  }
}

// Format-specialized split-K decode kernel (1 row per `W` warps) without the
// 4-format runtime switch, keeping register pressure minimal per format.
template <typename Format, int W>
__global__ void quant_decode_table_dp4a_fmt_split_kernel(
    QuantDecodeTableSegArray sa, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int cols, int blocksPerRow) {
  __shared__ TableLutStorage<Format> s_lut;
  const auto lut = s_lut.init();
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
                                   cols, lane, warp_in_row, W, lut);
  }
  const float total = qd_reduce_row_split<W>(sum, lane, warp);
  if (active && warp_in_row == 0 && lane == 0)
    qd_store_seg_row(sa.seg[seg], lrow, total);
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
      case TABLE_Q8:
        sum = qd_table_row_dot<Q8Format>(s, lrow, xq, xs, blocksPerRow, cols,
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
    qd_store_seg_row(sa.seg[seg], lrow, total);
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
      const float s = Format::scale_f32(__ldg(srow + (b >> gshift)));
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

} // extern "C"

template <typename LaunchFn>
static inline int qd_dispatch_split_w(int w, size_t total, LaunchFn &&launch) {
  auto run = [&](auto w_tag) -> int {
    constexpr int kW = decltype(w_tag)::value;
    const int threads = (kW >= 4) ? (kW * QD_WARP)
                                  : ((kW == 2) ? (4 * QD_WARP)
                                               : (QD_ROWS_PER_BLOCK * QD_WARP));
    const size_t rpb = static_cast<size_t>(threads / (kW * QD_WARP));
    const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
    return static_cast<int>(launch(w_tag, grid, threads));
  };
  switch (w) {
    case 8: return run(std::integral_constant<int, 8>{});
    case 4: return run(std::integral_constant<int, 4>{});
    case 2: return run(std::integral_constant<int, 2>{});
    default: return run(std::integral_constant<int, 1>{});
  }
}

template <int BITS>
static int launch_quant_decode_k_dp4a(const uint8_t *qData,
                                      const uint16_t *superScalesF16,
                                      const uint8_t *subScales,
                                      const int8_t *xq, const float *xs,
                                      float *y, int rows, int blocksPerRow,
                                      int cols, int smCount,
                                      cudaStream_t stream) {
  if (!qData || !superScalesF16 || !subScales || !xq || !xs || !y ||
      rows <= 0 || blocksPerRow <= 0 || cols <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const size_t k_hi = (smCount > 0) ? (static_cast<size_t>(smCount) * 32) : 1024;
  const size_t k_mid = (smCount > 0) ? (static_cast<size_t>(smCount) * 16) : 512;
  if (static_cast<size_t>(rows) >= k_hi) {
    constexpr int kRows = 4;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>(
        (static_cast<size_t>(rows) + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k_dp4a_kernel<BITS, kRows>, qData,
        superScalesF16, subScales, xq, xs, y, rows, blocksPerRow, cols));
  } else if (static_cast<size_t>(rows) >= k_mid) {
    constexpr int kRows = 2;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>(
        (static_cast<size_t>(rows) + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k_dp4a_kernel<BITS, kRows>, qData,
        superScalesF16, subScales, xq, xs, y, rows, blocksPerRow, cols));
  } else {
    const int w =
        qd_choose_warps_per_row(static_cast<size_t>(rows), blocksPerRow, smCount);
    return qd_dispatch_split_w(
        w, static_cast<size_t>(rows), [&](auto w_tag, unsigned grid, int t) {
          constexpr int kW = decltype(w_tag)::value;
          return mantle_launch_pdl(
              stream, grid, t, 0, quant_decode_k_dp4a_split_kernel<BITS, kW>,
              qData, superScalesF16, subScales, xq, xs, y, rows, blocksPerRow,
              cols);
        });
  }
}

template <int BITS>
static int launch_quant_decode_k_dp4a_multi(
    const uint8_t *const *qs, const uint16_t *const *sups,
    const uint8_t *const *subs, float *const *ys, float *const *y2s,
    const int *rows, const int *splitHeadDims, int nSegs, const int8_t *xq,
    const float *xs, int cols, int blocksPerRow, int smCount,
    cudaStream_t stream) {
  if (nSegs < 1 || nSegs > QD_MAX_SEGS || !qs || !sups || !subs || !ys ||
      !rows || !xq || !xs || cols <= 0 || blocksPerRow <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  QuantDecodeK4SegArray sa;
  size_t total = 0;
  for (int i = 0; i < QD_MAX_SEGS; i++) {
    sa.seg[i] = QuantDecodeK4Seg{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0};
  }
  for (int i = 0; i < nSegs; i++) {
    float *y2 = y2s ? y2s[i] : nullptr;
    int split_d = splitHeadDims ? splitHeadDims[i] : 0;
    if (!qs[i] || !sups[i] || !subs[i] || !ys[i] || rows[i] <= 0)
      return cudaErrorInvalidValue;
    if (y2 != nullptr && (split_d <= 0 || (rows[i] % (2 * split_d)) != 0))
      return cudaErrorInvalidValue;
    sa.seg[i] = QuantDecodeK4Seg{qs[i], sups[i], subs[i], ys[i], y2, rows[i],
                                 split_d};
    total += static_cast<size_t>(rows[i]);
  }
  if (total > static_cast<size_t>(INT_MAX))
    return cudaErrorInvalidValue;
  sa.nSegs = nSegs;
  sa.totalRows = static_cast<int>(total);
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const size_t k_hi = (smCount > 0) ? (static_cast<size_t>(smCount) * 32) : 1024;
  const size_t k_mid = (smCount > 0) ? (static_cast<size_t>(smCount) * 16) : 512;
  if (total >= k_hi) {
    constexpr int kRows = 4;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k_dp4a_multi_kernel<BITS, kRows>,
        sa, xq, xs, cols, blocksPerRow));
  } else if (total >= k_mid) {
    constexpr int kRows = 2;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k_dp4a_multi_kernel<BITS, kRows>,
        sa, xq, xs, cols, blocksPerRow));
  } else {
    const int w = qd_choose_warps_per_row(total, blocksPerRow, smCount);
    return qd_dispatch_split_w(w, total, [&](auto w_tag, unsigned grid, int t) {
      constexpr int kW = decltype(w_tag)::value;
      return mantle_launch_pdl(
          stream, grid, t, 0, quant_decode_k_dp4a_multi_split_kernel<BITS, kW>,
          sa, xq, xs, cols, blocksPerRow);
    });
  }
}

extern "C" {

int mantleCudaQuantDecodeK4Dp4a(const uint8_t *qData,
                                const uint16_t *superScalesF16,
                                const uint8_t *subScales, const int8_t *xq,
                                const float *xs, float *y, int rows,
                                int blocksPerRow, int cols, int smCount,
                                cudaStream_t stream) {
  return launch_quant_decode_k_dp4a<4>(qData, superScalesF16, subScales, xq, xs,
                                       y, rows, blocksPerRow, cols, smCount,
                                       stream);
}

int mantleCudaQuantDecodeK4Dp4aMulti(const uint8_t *const *qs,
                                     const uint16_t *const *sups,
                                     const uint8_t *const *subs,
                                     float *const *ys, float *const *y2s,
                                     const int *rows, const int *splitHeadDims,
                                     int nSegs, const int8_t *xq,
                                     const float *xs, int cols,
                                     int blocksPerRow, int smCount,
                                     cudaStream_t stream) {
  return launch_quant_decode_k_dp4a_multi<4>(
      qs, sups, subs, ys, y2s, rows, splitHeadDims, nSegs, xq, xs, cols,
      blocksPerRow, smCount, stream);
}

int mantleCudaQuantDecodeK6Dp4a(const uint8_t *qData,
                                const uint16_t *superScalesF16,
                                const uint8_t *subScales, const int8_t *xq,
                                const float *xs, float *y, int rows,
                                int blocksPerRow, int cols, int smCount,
                                cudaStream_t stream) {
  return launch_quant_decode_k_dp4a<6>(qData, superScalesF16, subScales, xq, xs,
                                       y, rows, blocksPerRow, cols, smCount,
                                       stream);
}

int mantleCudaQuantDecodeK6Dp4aMulti(const uint8_t *const *qs,
                                     const uint16_t *const *sups,
                                     const uint8_t *const *subs,
                                     float *const *ys, float *const *y2s,
                                     const int *rows, const int *splitHeadDims,
                                     int nSegs, const int8_t *xq,
                                     const float *xs, int cols,
                                     int blocksPerRow, int smCount,
                                     cudaStream_t stream) {
  return launch_quant_decode_k_dp4a_multi<6>(
      qs, sups, subs, ys, y2s, rows, splitHeadDims, nSegs, xq, xs, cols,
      blocksPerRow, smCount, stream);
}

// `formats[i]` is TABLE_NQ4 or TABLE_TQ and `groups[i]` its scale group in
// columns (32, 64 or 128 for nq4; 64, 128 or 256 for tq).
int mantleCudaQuantDecodeTableDp4a(const uint8_t *const *qs,
                                   const uint16_t *const *scales,
                                   float *const *ys, float *const *y2s,
                                   const int *rows, const int *splitHeadDims,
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
    sa.seg[i] =
        QuantDecodeTableSeg{nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0};
  size_t total = 0;
  for (int i = 0; i < nSegs; i++) {
    const int g = groups[i];
    float *y2 = y2s ? y2s[i] : nullptr;
    int split_d = splitHeadDims ? splitHeadDims[i] : 0;
    if (!qs[i] || !scales[i] || !ys[i] || rows[i] <= 0 ||
        !table_group_valid(formats[i], g))
      return cudaErrorInvalidValue;
    if (y2 != nullptr && (split_d <= 0 || (rows[i] % (2 * split_d)) != 0))
      return cudaErrorInvalidValue;
    sa.seg[i] = QuantDecodeTableSeg{qs[i], scales[i], ys[i], y2, rows[i],
                                    (cols + g - 1) / g, __builtin_ctz(g >> 5),
                                    formats[i], split_d};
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
      } else if constexpr (Fmt::kWantsRht64) {
        if (w == 1 && total >= mid) {
          constexpr int kRows = 2;
          const int rpb = QD_ROWS_PER_BLOCK * kRows;
          const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
          return static_cast<int>(mantle_launch_pdl(
              stream, grid, threads, 0,
              quant_decode_table_dp4a_fmt_multi_kernel<Fmt, kRows>, sa, xq, xs,
              cols, blocksPerRow));
        }
      }
      return qd_dispatch_split_w(w, total, [&](auto w_tag, unsigned grid, int t) {
        constexpr int kW = decltype(w_tag)::value;
        return mantle_launch_pdl(
            stream, grid, t, 0, quant_decode_table_dp4a_fmt_split_kernel<Fmt, kW>,
            sa, xq, xs, cols, blocksPerRow);
      });
    };
    switch (formats[0]) {
      case TABLE_TQ:
        return launch_fmt(TqFormat{});
      case TABLE_TC2:
        return launch_fmt(TcFormat<2>{});
      case TABLE_TC3:
        return launch_fmt(TcFormat<3>{});
      case TABLE_Q8:
        return launch_fmt(Q8Format{});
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
    case TABLE_Q8:
      quant_matvec_table_exact_kernel<Q8Format><<<grid, threads, 0, stream>>>(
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
template <typename Format, int kRows, bool kScaleByWeight,
          typename Lut = TcGlobalLut>
__device__ __forceinline__ void qd_table_rows_dot_accum(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int lane, float weight, float acc[kRows],
    Lut lut = {}) {
  const size_t row_bytes = Format::row_bytes(blocks_per_row);
  qd_table_rows_dot_core<Format, kRows, kScaleByWeight>(
      qBase + d.qOff + static_cast<size_t>(row0) * row_bytes,
      scalesBase + d.scaleOff + static_cast<size_t>(row0) * d.groupsPerRow,
      d.groupsPerRow, d.gshift, row0, rows, xq, xs, blocks_per_row, cols, lane,
      weight, acc, lut);
}

// 16-lane half-warp level-table dot product for `blocks_per_row <= 16`
// (cols <= 512): each lane `subLane` owns one full 32-element block
// (`blk = subLane`) in a single step with coalesced 16-byte nq4 loads, while
// two half-warps process two routed slots in parallel before one final 32-lane
// warp reduction.
template <typename Format, int kRows, typename Lut = TcGlobalLut>
__device__ __forceinline__ void qd_table_rows_dot_halfwarp_accum(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int subLane, float weight, float acc[kRows],
    Lut lut = {}) {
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
        xs_w, acc, lut);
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
              Format::scale_f32(__ldg(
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
  TABLE_FMT_Q8 = 5,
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
  if (formatHint == TABLE_Q8)
    return TABLE_FMT_Q8;
  return TABLE_FMT_DYNAMIC;
}

template <int FmtMode>
struct MoeLutStorage {
  __device__ __forceinline__ TcGlobalLut init() { return {}; }
};

template <>
struct MoeLutStorage<TABLE_FMT_TC2> {
  uint16_t lut[1024];
  __device__ __forceinline__ TcSmemLut init() {
    tc_load_smem_lut(lut);
    return TcSmemLut{lut};
  }
};

template <>
struct MoeLutStorage<TABLE_FMT_TC3> {
  uint16_t lut[1024];
  __device__ __forceinline__ TcSmemLut init() {
    tc_load_smem_lut(lut);
    return TcSmemLut{lut};
  }
};

template <int FmtMode, int kRows, bool kScaleByWeight,
          typename Lut = TcGlobalLut>
__device__ __forceinline__ void qd_table_rows_dot_dispatch(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int lane, float weight, float acc[kRows],
    Lut lut = {}) {
  if constexpr (FmtMode == TABLE_FMT_NQ4) {
    qd_table_rows_dot_accum<Nq4Format, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_TQ) {
    qd_table_rows_dot_accum<TqFormat, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_TC2) {
    qd_table_rows_dot_accum<TcFormat<2>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_TC3) {
    qd_table_rows_dot_accum<TcFormat<3>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_Q8) {
    qd_table_rows_dot_accum<Q8Format, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if (d.format == TABLE_TQ) {
    qd_table_rows_dot_accum<TqFormat, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if (d.format == TABLE_TC2) {
    qd_table_rows_dot_accum<TcFormat<2>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if (d.format == TABLE_TC3) {
    qd_table_rows_dot_accum<TcFormat<3>, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else if (d.format == TABLE_Q8) {
    qd_table_rows_dot_accum<Q8Format, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  } else {
    qd_table_rows_dot_accum<Nq4Format, kRows, kScaleByWeight>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, lane,
        weight, acc, lut);
  }
}

template <int FmtMode, int kRows, typename Lut = TcGlobalLut>
__device__ __forceinline__ void qd_table_rows_dot_halfwarp_dispatch(
    const uint8_t *__restrict__ qBase, const uint16_t *__restrict__ scalesBase,
    const QuantTableExpertDesc &d, int row0, int rows,
    const int8_t *__restrict__ xq, const float *__restrict__ xs,
    int blocks_per_row, int cols, int subLane, float weight, float acc[kRows],
    Lut lut = {}) {
  if constexpr (FmtMode == TABLE_FMT_NQ4) {
    qd_table_rows_dot_halfwarp_accum<Nq4Format, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_TQ) {
    qd_table_rows_dot_halfwarp_accum<TqFormat, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_TC2) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<2>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_TC3) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<3>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if constexpr (FmtMode == TABLE_FMT_Q8) {
    qd_table_rows_dot_halfwarp_accum<Q8Format, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if (d.format == TABLE_TQ) {
    qd_table_rows_dot_halfwarp_accum<TqFormat, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if (d.format == TABLE_TC2) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<2>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if (d.format == TABLE_TC3) {
    qd_table_rows_dot_halfwarp_accum<TcFormat<3>, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else if (d.format == TABLE_Q8) {
    qd_table_rows_dot_halfwarp_accum<Q8Format, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
  } else {
    qd_table_rows_dot_halfwarp_accum<Nq4Format, kRows>(
        qBase, scalesBase, d, row0, rows, xq, xs, blocks_per_row, cols, subLane,
        weight, acc, lut);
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
  __shared__ MoeLutStorage<FmtMode> s_lut;
  const auto lut = s_lut.init();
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
      lane, 1.0f, acc, lut);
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
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap,
    int rht64) {
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  // Each warp produces 4 activations; an RHT-64 down projection needs the
  // full 64-column block in one CTA before rotating, so that launch uses
  // twice the warps.
  const int colsPerCta = (blockDim.x / QD_WARP) * 4;
  const int blk = blockIdx.x;
  const int slot = blockIdx.y;
  const int tok = blockIdx.z;
  const int flatSlot = tok * topK + slot;
  const int idx0 = blk * colsPerCta + warp * 4;
  __shared__ MoeLutStorage<FmtMode> s_lut;
  const auto lut = s_lut.init();
  __shared__ float sAct[2 * QD_BLOCK];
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
          1.0f, gate, lut);
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qUp, scalesUp, dUp, idx0, width, xqTok, xsTok, xBpr, cols, lane,
          1.0f, up, lut);
    } else if (layout == 0) {
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qGate, scalesGate, dGate, idx0, width, xqTok, xsTok, xBpr, cols, lane,
          1.0f, gate, lut);
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qGate, scalesGate, dGate, width + idx0, 2 * width, xqTok, xsTok, xBpr,
          cols, lane, 1.0f, up, lut);
    } else {
      float pair0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qd_table_rows_dot_dispatch<FmtMode, 4, false>(
          qGate, scalesGate, dGate, 2 * idx0, 2 * width, xqTok, xsTok, xBpr,
          cols, lane, 1.0f, pair0, lut);
      gate[0] = pair0[0];
      up[0] = pair0[1];
      gate[1] = pair0[2];
      up[1] = pair0[3];
      if (idx0 + 2 < width) {
        float pair1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        qd_table_rows_dot_dispatch<FmtMode, 4, false>(
            qGate, scalesGate, dGate, 2 * idx0 + 4, 2 * width, xqTok, xsTok,
            xBpr, cols, lane, 1.0f, pair1, lut);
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
    int8_t *xqSlot = actXq + static_cast<size_t>(flatSlot) * actBpr * QD_BLOCK;
    float *xsSlot = actXs + static_cast<size_t>(flatSlot) * actBpr;
    if (rht64) {
      // Same rotation and block order as `moe_act_quantize_rht64_kernel`.
      const int b0 = blk * 2;
      const int b1 = b0 + 1;
      const int c0 = b0 * QD_BLOCK + lane;
      const int c1 = b1 * QD_BLOCK + lane;
      const int valid0 = c0 < width;
      const int valid1 = c1 < width;
      float v0 = valid0 ? sAct[lane] : 0.0f;
      float v1 = valid1 ? sAct[QD_BLOCK + lane] : 0.0f;
      if (b0 * QD_BLOCK + 64 <= width)
        rht64_warp_forward(v0, v1, lane);
      qd_quantize_block(v0, valid0, lane, xqSlot, xsSlot, b0);
      if (b1 < actBpr)
        qd_quantize_block(v1, valid1, lane, xqSlot, xsSlot, b1);
    } else {
      const int col = blk * QD_BLOCK + lane;
      const int valid = col < width;
      qd_quantize_block(valid ? sAct[lane] : 0.0f, valid, lane, xqSlot, xsSlot, blk);
    }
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
  __shared__ MoeLutStorage<FmtMode> s_lut;
  const auto lut = s_lut.init();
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
        lane, w, acc, lut);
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
  __shared__ MoeLutStorage<FmtMode> s_lut;
  const auto lut = s_lut.init();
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
          subLane, w, acc, lut);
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
          lane, w, acc, lut);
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
      case TABLE_FMT_Q8:                                                       \
        return FN<TABLE_FMT_Q8>(__VA_ARGS__);                                  \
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
    float gateCap, float upCap, int rht64, cudaStream_t stream) {
  const int threads = (rht64 ? 2 : 1) * QD_ROWS_PER_BLOCK * QD_WARP;
  const unsigned colBlocks =
      static_cast<unsigned>(rht64 ? (actBpr + 1) / 2 : actBpr);
  const dim3 grid(colBlocks, static_cast<unsigned>(topK),
                  static_cast<unsigned>(nTokens));
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, threads, 0, moe_table_gate_up_act_quant_dp4a_kernel<FmtMode>,
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
      actXq, actXs, width, topK, numExperts, cols, xBpr, actBpr, layout,
      actMode, gateCap, upCap, rht64));
}

static int launch_moe_table_gate_up_act_quant_dp4a_dispatch(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs,
    int8_t *actXq, float *actXs, int width, int nTokens, int topK,
    int numExperts, int cols, int xBpr, int actBpr, int layout, int actMode,
    float gateCap, float upCap, int rht64, int formatHint, cudaStream_t stream) {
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
                       upCap, rht64, stream);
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
    float gateCap, float upCap, int rht64, int formatHint, cudaStream_t stream) {
  return launch_moe_table_gate_up_act_quant_dp4a_dispatch(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
      actXq, actXs, width, nTokens, topK, numExperts, cols, xBpr, actBpr,
      layout, actMode, gateCap, upCap, rht64, formatHint, stream);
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
    const float ws = Format::scale_f32(__ldg(srow + (blk >> d.gshift)));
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
      const float ws = Format::scale_f32(__ldg(srow + (blk >> d.gshift)));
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
      const float ws = Format::scale_f32(__ldg(srow + (blk >> d.gshift)));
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
  if (eid < 0 || eid >= numExperts)
    return;
  const int p0 = tileOffset[tile];
  const int m = tileLen[tile];
  if (m <= 0 || m > TILE_M)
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
    case TABLE_Q8:
      qd_table_row_dot_tile<Q8Format, TILE_M>(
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

#define QD_MOE_MMA_BM 64
#define QD_MOE_MMA_BN 32
#define QD_MOE_MMA_BK 64
#define QD_MOE_MMA_KB 2
#define QD_MOE_MMA_THREADS 128
#define QD_MOE_MMA_NI (QD_MOE_MMA_BN / 8)

struct MoeMmaRawBlock {
  uint4 a;
  uint4 b;
  uint16_t s;
};

template <typename Format>
__device__ __forceinline__ MoeMmaRawBlock
moe_mma_load_block(const uint8_t *__restrict__ wrow,
                   const uint16_t *__restrict__ srow, int gb, int gshift) {
  MoeMmaRawBlock r;
  r.a = Format::half16(wrow, gb, 0);
  r.b = Format::half16(wrow, gb, 1);
  r.s = __ldg(srow + (gb >> gshift));
  return r;
}

template <>
__device__ __forceinline__ MoeMmaRawBlock
moe_mma_load_block<Nq4Format>(const uint8_t *__restrict__ wrow,
                              const uint16_t *__restrict__ srow, int gb,
                              int gshift) {
  MoeMmaRawBlock r;
  r.a = __ldg(
      reinterpret_cast<const uint4 *>(wrow + static_cast<size_t>(gb) * 16));
  r.b = make_uint4(0, 0, 0, 0);
  r.s = __ldg(srow + (gb >> gshift));
  return r;
}

template <typename Format>
__device__ __forceinline__ void
moe_mma_unpack_block(const MoeMmaRawBlock &r, float &scale, uint4 &lo,
                     uint4 &hi) {
  scale = Format::scale_f32(r.s);
  lo = r.a;
  hi = r.b;
}

template <>
__device__ __forceinline__ void
moe_mma_unpack_block<Nq4Format>(const MoeMmaRawBlock &r, float &scale,
                                uint4 &lo, uint4 &hi) {
  scale = table_bf16_to_f32(r.s);
  nq4_levels8(r.a.x, lo.x, lo.y);
  nq4_levels8(r.a.y, lo.z, lo.w);
  nq4_levels8(r.a.z, hi.x, hi.y);
  nq4_levels8(r.a.w, hi.z, hi.w);
}

// INT8 Tensor Core (sm_80+ m16n8k32) expert-grouped level-table matmul.
// Each 4-warp CTA computes a 64-row x up-to-32-token tile for one expert with
// 2-stage cp.async activation pipelining and register-prefetched weight decode.
template <typename Format>
__global__ void __launch_bounds__(QD_MOE_MMA_THREADS)
    moe_table_grouped_mma_kernel(
        const uint8_t *__restrict__ qGate,
        const uint16_t *__restrict__ scalesGate,
        const QuantTableExpertDesc *__restrict__ descGate,
        const uint8_t *__restrict__ qUp,
        const uint16_t *__restrict__ scalesUp,
        const QuantTableExpertDesc *__restrict__ descUp,
        const int *__restrict__ tileExpert, const int *__restrict__ tileOffset,
        const int *__restrict__ tileLen, const int *__restrict__ inIndices,
        const int *__restrict__ outIndices, const int8_t *__restrict__ xq,
        const float *__restrict__ xsScale, float *__restrict__ y, int rows,
        int numTiles, int numExperts, int cols, int blocksPerRow) {
#if __CUDA_ARCH__ >= 800
  __shared__ size_t sXqOff[QD_MOE_MMA_BN];
  __shared__ size_t sXsOff[QD_MOE_MMA_BN];
  __shared__ int sOutRow[QD_MOE_MMA_BN];
  __shared__ __align__(16) int8_t ws[2][QD_MOE_MMA_BM][QD_MOE_MMA_BK];
  __shared__ __align__(16) int8_t xs[2][QD_MOE_MMA_BN][QD_MOE_MMA_BK];
  __shared__ float wsc[2][QD_MOE_MMA_BM][QD_MOE_MMA_KB];
  __shared__ float xss[2][QD_MOE_MMA_BN / 2][QD_MOE_MMA_KB][2];

  const int tile = blockIdx.y;
  if (tile >= numTiles)
    return;
  const int eid = tileExpert[tile];
  if (eid < 0 || eid >= numExperts)
    return;
  const int p0 = tileOffset[tile];
  const int m = tileLen[tile];
  if (m <= 0 || m > QD_MOE_MMA_BN)
    return;

  const int tid = threadIdx.x;
  if (tid < m) {
    const int p = p0 + tid;
    const size_t ir = static_cast<size_t>(inIndices ? inIndices[p] : p);
    sXqOff[tid] = ir * static_cast<size_t>(blocksPerRow) * QD_BLOCK;
    sXsOff[tid] = ir * static_cast<size_t>(blocksPerRow);
    sOutRow[tid] = outIndices ? outIndices[p] : p;
  }
  __syncthreads();

  const int outRows = (qUp != nullptr) ? (2 * rows) : rows;
  const int mBase = static_cast<int>(blockIdx.x) * QD_MOE_MMA_BM;
  if (mBase >= outRows)
    return;

  // Caller guarantees `rows % 64 == 0` when `qUp != nullptr`, so every row in
  // this CTA comes from the same side (`gate` or `up`).
  const bool useUp = (qUp != nullptr && mBase >= rows);
  const uint8_t *qBase = useUp ? qUp : qGate;
  const uint16_t *scalesBase = useUp ? scalesUp : scalesGate;
  const QuantTableExpertDesc d = useUp ? descUp[eid] : descGate[eid];

  const int wr = tid >> 1;
  const int wj = tid & 1;
  const int globalRow = mBase + wr;
  const bool rowValid = globalRow < outRows;
  const int localRow = useUp ? (globalRow - rows) : globalRow;
  const uint8_t *wrow =
      rowValid ? (qBase + d.qOff +
                  static_cast<size_t>(localRow) * Format::row_bytes(blocksPerRow))
               : nullptr;
  const uint16_t *srow =
      rowValid ? (scalesBase + d.scaleOff +
                  static_cast<size_t>(localRow) * d.groupsPerRow)
               : nullptr;

  const int xr = tid >> 2;
  const int xc = (tid & 3) * 16;
  const int xSwz = qb_swizzle_64(xr, xc);
  const int wSwzLo = qb_swizzle_64(wr, wj * 32);
  const int wSwzHi = qb_swizzle_64(wr, wj * 32 + 16);

  auto loadXStage = [&](int stage, int kt) {
    const int kByte = kt * QD_MOE_MMA_BK;
    const bool xValid = (xr < m) && (kByte + xc < cols);
    const int8_t *xSrc = xValid ? (xq + sXqOff[xr] + kByte + xc) : xq;
    mma_cp_async16(&xs[stage][xr][xSwz], xSrc, xValid);
    if (tid < QD_MOE_MMA_BN * QD_MOE_MMA_KB) {
      const int sr = tid >> 1;
      const int sb = tid & 1;
      const int gb = kt * QD_MOE_MMA_KB + sb;
      const bool sValid = (sr < m) && (gb < blocksPerRow);
      const float *sSrc = sValid ? (xsScale + sXsOff[sr] + gb) : xsScale;
      mma_cp_async4(&xss[stage][sr >> 1][sb][sr & 1], sSrc, sValid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  auto fetchW = [&](MoeMmaRawBlock &dst, int kt) {
    const int gb = kt * QD_MOE_MMA_KB + wj;
    if (rowValid && gb < blocksPerRow) {
      dst = moe_mma_load_block<Format>(wrow, srow, gb, d.gshift);
    } else {
      dst.a = make_uint4(0, 0, 0, 0);
      dst.b = make_uint4(0, 0, 0, 0);
      dst.s = 0;
    }
  };

  auto storeW = [&](const MoeMmaRawBlock &src, int stage, int kt) {
    const int gb = kt * QD_MOE_MMA_KB + wj;
    float sc = 0.0f;
    uint4 lo = make_uint4(0, 0, 0, 0);
    uint4 hi = make_uint4(0, 0, 0, 0);
    if (rowValid && gb < blocksPerRow) {
      moe_mma_unpack_block<Format>(src, sc, lo, hi);
    }
    wsc[stage][wr][wj] = sc;
    *reinterpret_cast<uint4 *>(&ws[stage][wr][wSwzLo]) = lo;
    *reinterpret_cast<uint4 *>(&ws[stage][wr][wSwzHi]) = hi;
  };

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warpM = warp * 16;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rowA = warpM + (lane & 15);
  const int colAOff = lane & 16;

  float acc[QD_MOE_MMA_NI][4];
#pragma unroll
  for (int ni = 0; ni < QD_MOE_MMA_NI; ni++) {
#pragma unroll
    for (int e = 0; e < 4; e++)
      acc[ni][e] = 0.0f;
  }

  const int nTiles = (blocksPerRow + QD_MOE_MMA_KB - 1) / QD_MOE_MMA_KB;
  MoeMmaRawBlock wpfA, wpfB;
  loadXStage(0, 0);
  fetchW(wpfA, 0);
  storeW(wpfA, 0, 0);
  if (nTiles > 1)
    fetchW(wpfA, 1);

  auto step = [&](int kt, MoeMmaRawBlock &held, MoeMmaRawBlock &flying) {
    const int s = kt & 1;
    if (kt + 1 < nTiles) {
      loadXStage(s ^ 1, kt + 1);
      if (kt + 2 < nTiles)
        fetchW(flying, kt + 2);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    const int kbValid = min(QD_MOE_MMA_KB, blocksPerRow - kt * QD_MOE_MMA_KB);
    const float2 wsv2_0 = *reinterpret_cast<const float2 *>(&wsc[s][warpM + g][0]);
    const float2 wsv2_1 =
        *reinterpret_cast<const float2 *>(&wsc[s][warpM + g + 8][0]);

#pragma unroll
    for (int j = 0; j < QD_MOE_MMA_KB; j++) {
      if (j >= kbValid)
        break;
      unsigned a[4];
      qb_ldmatrix_x4(a, &ws[s][rowA][qb_swizzle_64(rowA, j * 32 + colAOff)]);
      const float wsv0 = (j == 0) ? wsv2_0.x : wsv2_0.y;
      const float wsv1 = (j == 0) ? wsv2_1.x : wsv2_1.y;

      unsigned b[QD_MOE_MMA_NI][2];
      float xsv[QD_MOE_MMA_NI][2];
#pragma unroll
      for (int ni0 = 0; ni0 < QD_MOE_MMA_NI; ni0 += 2) {
        if (ni0 * 8 >= m)
          break;
        const int nb = ni0 * 8 + ((lane >> 4) << 3) + (lane & 7);
        const int cb = j * 32 + ((lane & 8) << 1);
        unsigned tmp[4];
        qb_ldmatrix_x4(tmp, &xs[s][nb][qb_swizzle_64(nb, cb)]);
        b[ni0][0] = tmp[0];
        b[ni0][1] = tmp[1];
        b[ni0 + 1][0] = tmp[2];
        b[ni0 + 1][1] = tmp[3];
      }
#pragma unroll
      for (int ni = 0; ni < QD_MOE_MMA_NI; ni++) {
        if (ni * 8 >= m)
          break;
        const float2 xv =
            *reinterpret_cast<const float2 *>(&xss[s][ni * 4 + t][j][0]);
        xsv[ni][0] = xv.x;
        xsv[ni][1] = xv.y;
      }
#pragma unroll
      for (int ni = 0; ni < QD_MOE_MMA_NI; ni++) {
        if (ni * 8 >= m)
          break;
        int c0, c1, c2, c3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[ni][0]),
              "r"(b[ni][1]), "r"(0));
        acc[ni][0] =
            fmaf(wsv0 * xsv[ni][0], static_cast<float>(c0), acc[ni][0]);
        acc[ni][1] =
            fmaf(wsv0 * xsv[ni][1], static_cast<float>(c1), acc[ni][1]);
        acc[ni][2] =
            fmaf(wsv1 * xsv[ni][0], static_cast<float>(c2), acc[ni][2]);
        acc[ni][3] =
            fmaf(wsv1 * xsv[ni][1], static_cast<float>(c3), acc[ni][3]);
      }
    }

    if (kt + 1 < nTiles)
      storeW(held, s ^ 1, kt + 1);
    __syncthreads();
  };

  for (int kt = 0; kt < nTiles; kt += 2) {
    step(kt, wpfA, wpfB);
    if (kt + 1 < nTiles)
      step(kt + 1, wpfB, wpfA);
  }

#pragma unroll
  for (int ni = 0; ni < QD_MOE_MMA_NI; ni++) {
    if (ni * 8 >= m)
      break;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int row = mBase + warpM + g + (e >> 1) * 8;
      const int col = ni * 8 + t * 2 + (e & 1);
      if (row < outRows && col < m) {
        y[static_cast<size_t>(sOutRow[col]) * outRows + row] = acc[ni][e];
      }
    }
  }
#else
  __trap();
#endif
}

extern "C" int mantleCudaMoeTableGroupedMma(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *tileExpert, const int *tileOffset, const int *tileLen,
    const int *inIndices, const int *outIndices, const int8_t *xq,
    const float *xs, float *y, int rows, int numTiles, int numExperts, int cols,
    int blocksPerRow, int formatHint, cudaStream_t stream) {
  if (numTiles <= 0)
    return cudaSuccess;
  if (!qGate || !scalesGate || !descGate || !tileExpert || !tileOffset ||
      !tileLen || !xq || !xs || !y || rows <= 0 || numExperts <= 0 ||
      cols <= 0 || blocksPerRow <= 0 || (cols & 31) != 0 ||
      numTiles > 65535 || formatHint < 0)
    return cudaErrorInvalidValue;
  if (qUp != nullptr && (!scalesUp || !descUp || (rows & 63) != 0))
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  const int outRows = (qUp != nullptr) ? (2 * rows) : rows;
  const dim3 grid(
      static_cast<unsigned>(
          (static_cast<size_t>(outRows) + QD_MOE_MMA_BM - 1) / QD_MOE_MMA_BM),
      static_cast<unsigned>(numTiles));
  switch (formatHint) {
    case TABLE_TQ:
      moe_table_grouped_mma_kernel<TqFormat>
          <<<grid, QD_MOE_MMA_THREADS, 0, stream>>>(
              qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
              tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows,
              numTiles, numExperts, cols, blocksPerRow);
      break;
    case TABLE_TC2:
      moe_table_grouped_mma_kernel<TcFormat<2>>
          <<<grid, QD_MOE_MMA_THREADS, 0, stream>>>(
              qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
              tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows,
              numTiles, numExperts, cols, blocksPerRow);
      break;
    case TABLE_TC3:
      moe_table_grouped_mma_kernel<TcFormat<3>>
          <<<grid, QD_MOE_MMA_THREADS, 0, stream>>>(
              qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
              tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows,
              numTiles, numExperts, cols, blocksPerRow);
      break;
    case TABLE_Q8:
      moe_table_grouped_mma_kernel<Q8Format>
          <<<grid, QD_MOE_MMA_THREADS, 0, stream>>>(
              qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
              tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows,
              numTiles, numExperts, cols, blocksPerRow);
      break;
    default:
      moe_table_grouped_mma_kernel<Nq4Format>
          <<<grid, QD_MOE_MMA_THREADS, 0, stream>>>(
              qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
              tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows,
              numTiles, numExperts, cols, blocksPerRow);
      break;
  }
  return (int)cudaGetLastError();
}

