#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#define QD_WARP 32
#define QD_BLOCK 32
#ifndef QD_MAX_SEGS
#define QD_MAX_SEGS 6
#endif
// Blocks covered by one warp iteration: 16 blocks * 32B = 512B, and each of the
// 32 lanes loads one aligned 16-byte half of a block.
#define QD_BLOCKS_PER_STEP 16

// Advances (seg, lrow) until `lrow` lies within segment `seg` (with the last
// segment absorbing any tail). Shared across multi-segment decode kernels.
template <typename SegArray>
__device__ __forceinline__ void qd_seg_advance(const SegArray &sa, int &seg,
                                               int &lrow) {
  while (seg < sa.nSegs - 1 && lrow >= sa.seg[seg].rows) {
    lrow -= sa.seg[seg].rows;
    seg++;
  }
}

// Writes one segment row, optionally deinterleaving `[n_head, 2 * splitHeadDim]`
// Q+gate heads directly into `(s.y, s.y2)`.
template <typename Seg>
__device__ __forceinline__ void qd_store_seg_row(const Seg &s, int lrow,
                                                 float total) {
  if (s.y2 != nullptr) {
    const int d = s.splitHeadDim;
    const int head = lrow / (2 * d);
    const int off = lrow - head * (2 * d);
    if (off < d)
      s.y[head * d + off] = total;
    else
      s.y2[head * d + (off - d)] = total;
  } else {
    s.y[lrow] = total;
  }
}

__device__ __forceinline__ float qd_warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = QD_WARP / 2; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}

__device__ __forceinline__ int qd_dot16(const uint4 w, const uint4 x) {
  // Both operands hold signed int8 lanes; the int overload sign-extends them.
  int d = __dp4a(static_cast<int>(w.x), static_cast<int>(x.x), 0);
  d = __dp4a(static_cast<int>(w.y), static_cast<int>(x.y), d);
  d = __dp4a(static_cast<int>(w.z), static_cast<int>(x.z), d);
  d = __dp4a(static_cast<int>(w.w), static_cast<int>(x.w), d);
  return d;
}

// One row per warp (or shared across `warps_per_row` warps). `lane` covers
// bytes [lane*16, lane*16+16) of each 512-byte step. Set `X_SHARED = true`
// when `(xq, xs)` reside in `__shared__` memory so loads avoid `__ldg`.
template <bool X_SHARED = false>
__device__ __forceinline__ float qd_row_dot(const int8_t *__restrict__ q,
                                            const float *__restrict__ scales,
                                            const int8_t *__restrict__ xq,
                                            const float *__restrict__ xs,
                                            size_t row_block_base, int full_blocks,
                                            int blocks_per_row, int cols,
                                            int lane, int warp_in_row = 0,
                                            int warps_per_row = 1) {
  float sum = 0.0f;
  const int8_t *wrow = q + row_block_base * QD_BLOCK;
  for (int b = warp_in_row * QD_BLOCKS_PER_STEP;
       b + QD_BLOCKS_PER_STEP <= full_blocks;
       b += warps_per_row * QD_BLOCKS_PER_STEP) {
    const size_t step_off = static_cast<size_t>(b) * QD_BLOCK + lane * 16;
    const uint4 w = *reinterpret_cast<const uint4 *>(wrow + step_off);
    const uint4 x = *reinterpret_cast<const uint4 *>(xq + step_off);
    const int blk = b + (lane >> 1);
    const float sx = X_SHARED ? xs[blk] : __ldg(xs + blk);
    const float s = __ldg(scales + row_block_base + blk) * sx;
    sum = fmaf(s, static_cast<float>(qd_dot16(w, x)), sum);
  }
  if (warp_in_row == 0) {
    // Whole blocks that did not fill a 16-block step: one 16-byte half per
    // lane pair, so at most 15 blocks remain and every lane still loads 16
    // bytes.
    const int b = (full_blocks / QD_BLOCKS_PER_STEP) * QD_BLOCKS_PER_STEP;
    if (b < full_blocks) {
      const int remaining = full_blocks - b;
      const int half = lane & 1;
      const int blk_in_step = lane >> 1;
      if (blk_in_step < remaining) {
        const int blk = b + blk_in_step;
        const size_t blk_off = static_cast<size_t>(blk) * QD_BLOCK + half * 16;
        const uint4 w = *reinterpret_cast<const uint4 *>(wrow + blk_off);
        const uint4 x = *reinterpret_cast<const uint4 *>(xq + blk_off);
        const float sx = X_SHARED ? xs[blk] : __ldg(xs + blk);
        const float s = __ldg(scales + row_block_base + blk) * sx;
        sum = fmaf(s, static_cast<float>(qd_dot16(w, x)), sum);
      }
    }
    if (full_blocks < blocks_per_row) {
      // Partial final block (cols not a multiple of 32). Kept scalar so the
      // kernel covers every shape the exact path covers, including the
      // one-element tail an odd hidden width produces.
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        const int blk = full_blocks;
        const float sx = X_SHARED ? xs[blk] : __ldg(xs + blk);
        const float s = __ldg(scales + row_block_base + blk) * sx;
        const int qv = __ldg(wrow + (size_t)blk * QD_BLOCK + lane);
        const size_t x_off = (size_t)blk * QD_BLOCK + lane;
        const int xv = X_SHARED ? xq[x_off] : __ldg(xq + x_off);
        sum = fmaf(s * static_cast<float>(qv), static_cast<float>(xv), sum);
      }
    }
  }
  return sum;
}
