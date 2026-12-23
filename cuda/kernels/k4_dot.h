#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "q8_dot.h"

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
