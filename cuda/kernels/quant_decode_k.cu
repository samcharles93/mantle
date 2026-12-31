#include "quant_decode_common.cuh"
#include "k4_dot.h"
#include "k6_dot.h"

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
  MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_TRIGGER();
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
    MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_TRIGGER();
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
        stream, grid, threads, 0, quant_decode_k_dp4a_kernel<BITS, kRows>,
        qData, superScalesF16, subScales, xq, xs, y, rows, blocksPerRow, cols));
  } else if (static_cast<size_t>(rows) >= k_mid) {
    constexpr int kRows = 2;
    const int rpb = QD_ROWS_PER_BLOCK * kRows;
    const unsigned grid = static_cast<unsigned>(
        (static_cast<size_t>(rows) + rpb - 1) / rpb);
    return static_cast<int>(mantle_launch_pdl(
        stream, grid, threads, 0, quant_decode_k_dp4a_kernel<BITS, kRows>,
        qData, superScalesF16, subScales, xq, xs, y, rows, blocksPerRow, cols));
  } else {
    const int w = qd_choose_warps_per_row(static_cast<size_t>(rows),
                                          blocksPerRow, smCount);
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
    sa.seg[i] =
        QuantDecodeK4Seg{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0};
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

} // extern "C"
