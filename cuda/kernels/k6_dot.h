#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "q8_dot.h"

#define QD_K6_BLOCK_BYTES 24

// Unpacks four 6-bit two's-complement codes from the low 24 bits of `t` into
// four signed int8 lanes packed in a uint32_t.
// Each 6-bit code c in [0..63] maps via u = c ^ 32 into [0..63], and
// ((u + 0x60) ^ 0x80) yields the exact signed int8 in [-32..+31] with no
// cross-byte carries (max sum 63 + 96 = 159 < 256).
__device__ __forceinline__ uint32_t qd_k6_unpack4(uint32_t t) {
  const uint32_t b = (t & 0x0000003Fu) | ((t << 2) & 0x00003F00u) |
                     ((t << 4) & 0x003F0000u) | ((t << 6) & 0x3F000000u);
  const uint32_t u = b ^ 0x20202020u;
  return (u + 0x60606060u) ^ 0x80808080u;
}

// Unpacks 12 packed K6 bytes (three 32-bit words, 16 six-bit signed codes)
// into 16 signed int8 values in element order.
__device__ __forceinline__ uint4 qd_k6_unpack16(uint32_t w0, uint32_t w1,
                                                uint32_t w2) {
  const uint32_t t0 = w0;
  const uint32_t t1 = __funnelshift_r(w0, w1, 24);
  const uint32_t t2 = __funnelshift_r(w1, w2, 16);
  const uint32_t t3 = w2 >> 8;
  return make_uint4(qd_k6_unpack4(t0), qd_k6_unpack4(t1), qd_k6_unpack4(t2),
                    qd_k6_unpack4(t3));
}

// Extracts element `lane` (0..31) from a 24-byte K6 block as a signed int in
// [-32, 31].
__device__ __forceinline__ int qd_k6_weight1(const uint8_t *__restrict__ blk24,
                                             int lane) {
  const int group = lane >> 2;
  const int k = lane & 3;
  const int off = group * 3;
  const uint32_t word = static_cast<uint32_t>(__ldg(blk24 + off)) |
                        (static_cast<uint32_t>(__ldg(blk24 + off + 1)) << 8) |
                        (static_cast<uint32_t>(__ldg(blk24 + off + 2)) << 16);
  const uint32_t v = (word >> (k * 6)) & 0x3Fu;
  return (v & 32u) ? (static_cast<int>(v) - 64) : static_cast<int>(v);
}

template <int ROWS>
__device__ __forceinline__ void qd_k6_accum_step(
    const uint8_t *__restrict__ q_data,
    const uint16_t *__restrict__ super_scales,
    const uint8_t *__restrict__ sub_scales, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int row0, int rows, int blocks_per_row,
    int super_blocks_per_row, int blk, int half, float sum[ROWS]) {
  const size_t x_off = static_cast<size_t>(blk) * QD_BLOCK + half * 16;
  const size_t q_off =
      static_cast<size_t>(blk) * QD_K6_BLOCK_BYTES + half * 12;
  const uint4 x = *reinterpret_cast<const uint4 *>(xq + x_off);
  const float xs_div32 = __ldg(xs + blk) * (1.0f / 32.0f);

  uint32_t w0v[ROWS], w1v[ROWS], w2v[ROWS];
  uint8_t u6v[ROWS];
  uint16_t supv[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    const int row = row0 + r;
    if (row < rows) {
      const size_t row_blk_base = static_cast<size_t>(row) * blocks_per_row;
      const uint32_t *wp = reinterpret_cast<const uint32_t *>(
          q_data + row_blk_base * QD_K6_BLOCK_BYTES + q_off);
      w0v[r] = __ldg(wp);
      w1v[r] = __ldg(wp + 1);
      w2v[r] = __ldg(wp + 2);
      u6v[r] = __ldg(sub_scales + row_blk_base + blk) & 0x3Fu;
      supv[r] = __ldg(super_scales +
                      static_cast<size_t>(row) * super_blocks_per_row +
                      (blk >> 3));
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    if (row0 + r >= rows)
      break;
    const uint4 w = qd_k6_unpack16(w0v[r], w1v[r], w2v[r]);
    const int d = qd_dot16(w, x);
    const float sup = __half2float(__ushort_as_half(supv[r]));
    const float s = sup * static_cast<float>(u6v[r]) * xs_div32;
    sum[r] = fmaf(s, static_cast<float>(d), sum[r]);
  }
}

template <int ROWS>
__device__ __forceinline__ void qd_k6_rows_dot(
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

  for (int b = warp_in_row * QD_BLOCKS_PER_STEP;
       b + QD_BLOCKS_PER_STEP <= full_blocks;
       b += warps_per_row * QD_BLOCKS_PER_STEP) {
    qd_k6_accum_step<ROWS>(q_data, super_scales, sub_scales, xq, xs, row0, rows,
                           blocks_per_row, super_blocks_per_row, b + lane_blk,
                           half, sum);
  }

  if (warp_in_row == 0) {
    const int tail_start =
        (full_blocks / QD_BLOCKS_PER_STEP) * QD_BLOCKS_PER_STEP;
    if (tail_start < full_blocks && lane_blk < (full_blocks - tail_start)) {
      qd_k6_accum_step<ROWS>(q_data, super_scales, sub_scales, xq, xs, row0,
                             rows, blocks_per_row, super_blocks_per_row,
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
            const int qv = qd_k6_weight1(
                q_data + (row_blk_base + blk) * QD_K6_BLOCK_BYTES, lane);
            const float s = sup * static_cast<float>(u6) * xs_div32;
            sum[r] =
                fmaf(s * static_cast<float>(qv), static_cast<float>(xv), sum[r]);
          }
        }
      }
    }
  }
}
