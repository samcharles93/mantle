#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "q8_dot.h"
#include "table_format.h"

#ifndef QD_MAX_SEGS
#define QD_MAX_SEGS 6
#endif

// Raw level-table decode matvec (nq4, tq, tc2, tc3). The weights stay packed:
// each lane expands the 16 elements of its half block into int8 in registers
// and feeds the same `__dp4a` and per-lane fold as the cached-int8 kernel, with
// the same lane-to-block mapping, so the output is bit-identical to it. The
// scale is one bf16 per group of `1 << gshift` blocks.
//
// A format supplies the row stride, the 16 weights of half `half` of block
// `blk`, and the weight of element `e` of block `blk` for the ragged tail.
struct Nq4Format {
  static constexpr bool kIsNq4 = true;
  static constexpr bool kWantsRht64 = false;
  static constexpr bool kIsTc2 = false;
  static __device__ __forceinline__ float scale_f32(uint16_t raw) {
    return table_bf16_to_f32(raw);
  }
  static __device__ __forceinline__ size_t row_bytes(int blocks_per_row) {
    return static_cast<size_t>(blocks_per_row) * 16;
  }
  template <typename Lut = TcGlobalLut>
  static __device__ __forceinline__ uint4 half16(const uint8_t *__restrict__ wrow,
                                                 int blk, int half, Lut = {}) {
    const uint2 w = __ldg(reinterpret_cast<const uint2 *>(
        wrow + static_cast<size_t>(blk) * 16 + half * 8));
    uint4 out;
    nq4_levels8(w.x, out.x, out.y);
    nq4_levels8(w.y, out.z, out.w);
    return out;
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int half, int gidx, const uint4 x, float xs_val,
      float acc[kRows], Lut = {}) {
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
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16_warp(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int b, int lane, int blk, int half, int gidx, const uint4 x,
      float xs_val, float acc[kRows], Lut = {}) {
    (void)b;
    (void)lane;
    accum_rows_half16<kRows>(wbase, row_bytes, sbase, groups_per_row, row0,
                             rows, blk, half, gidx, x, xs_val, acc);
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_full32(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int gidx, const int8_t *__restrict__ xblk, float xs_w,
      float acc[kRows], Lut = {}) {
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
  static constexpr bool kIsTc2 = false;
  static __device__ __forceinline__ float scale_f32(uint16_t raw) {
    return table_bf16_to_f32(raw);
  }
  static __device__ __forceinline__ size_t row_bytes(int blocks_per_row) {
    return static_cast<size_t>((blocks_per_row + 7) >> 3) * TQ_SUPER_BYTES;
  }
  template <typename Lut = TcGlobalLut>
  static __device__ __forceinline__ uint4 half16(const uint8_t *__restrict__ wrow,
                                                 int blk, int half, Lut = {}) {
    return tq_weights16(wrow + (blk >> 3) * TQ_SUPER_BYTES,
                        ((blk & 7) << 1) | half);
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int half, int gidx, const uint4 x, float xs_val,
      float acc[kRows], Lut = {}) {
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
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16_warp(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int b, int lane, int blk, int half, int gidx, const uint4 x,
      float xs_val, float acc[kRows], Lut = {}) {
    (void)b;
    (void)lane;
    accum_rows_half16<kRows>(wbase, row_bytes, sbase, groups_per_row, row0,
                             rows, blk, half, gidx, x, xs_val, acc);
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_full32(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int gidx, const int8_t *__restrict__ xblk, float xs_w,
      float acc[kRows], Lut = {}) {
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
  static constexpr bool kIsTc2 = (kBits == 2);
  static __device__ __forceinline__ float scale_f32(uint16_t raw) {
    return table_bf16_to_f32(raw);
  }
  static constexpr size_t kBlockBytes =
      (kBits == 2) ? TC2_BLOCK_BYTES : TC3_BLOCK_BYTES;
  static __device__ __forceinline__ size_t row_bytes(int blocks_per_row) {
    return static_cast<size_t>((blocks_per_row + 1) >> 1) * kBlockBytes;
  }
  template <typename Lut = TcGlobalLut>
  static __device__ __forceinline__ uint4 half16(const uint8_t *__restrict__ wrow,
                                                 int blk, int half, Lut lut = {}) {
    const uint8_t *bptr = wrow + static_cast<size_t>(blk >> 1) * kBlockBytes;
    const int q16 = ((blk & 1) << 1) | half;
    if constexpr (kBits == 2)
      return tc2_weights16(bptr, q16, lut);
    else
      return tc3_weights16(bptr, q16, lut);
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int half, int gidx, const uint4 x, float xs_val,
      float acc[kRows], Lut lut = {}) {
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      const uint8_t *wrow = wbase + static_cast<size_t>(r) * row_bytes;
      const uint4 w = half16(wrow, blk, half, lut);
      const float sc =
          table_bf16_to_f32(
              __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx)) *
          xs_val;
      acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
    }
  }
  // Full-warp coalesced loader for 16 consecutive 32-col blocks (8 x 64-col
  // trellis blocks, `b` even, all 32 lanes active). Each lane fetches its
  // contiguous word(s) once and shuffles neighbor words across the warp,
  // cutting memory transactions by 4x and avoiding runtime `q16` indexing.
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16_warp(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int b, int lane, int blk, int half, int gidx, const uint4 x,
      float xs_val, float acc[kRows], Lut lut = {}) {
    (void)blk;
    (void)half;
    const size_t blk_off = static_cast<size_t>(b >> 1) * kBlockBytes;
    if constexpr (kBits == 2) {
      uint32_t lov[kRows];
      uint16_t sv[kRows];
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (row0 + r < rows) {
          const uint32_t *p32 = reinterpret_cast<const uint32_t *>(
              wbase + static_cast<size_t>(r) * row_bytes + blk_off);
          lov[r] = __ldg(p32 + lane);
          sv[r] = __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx);
        } else {
          lov[r] = 0u;
          sv[r] = 0u;
        }
      }
      const int next_lane = (lane & ~3) | ((lane + 1) & 3);
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (row0 + r >= rows)
          break;
        const uint32_t hi = __shfl_sync(0xffffffffu, lov[r], next_lane);
        const uint4 w = tc2_weights16_pair(lov[r], hi, lut);
        const float sc = table_bf16_to_f32(sv[r]) * xs_val;
        acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
      }
    } else {
      // Zero-SHFL direct L1 loads: each 24-byte block is three 8-byte-aligned
      // `uint2` words, so every lane reads its quarter with one `uint2` load
      // plus one predicated `uint32_t` load. Removing the 6 warp shuffles
      // takes pressure off the MIO pipe shared with `LDS.U16` LUT lookups
      // and drops register usage from 48 to 40 on `sm_86`.
      const int g = lane >> 2;
      const int q = lane & 3;
      const int u2_idx = g * 3 + ((q == 0) ? 0 : ((q == 3) ? 2 : 1));
      const int ex_idx = g * 6 + ((q == 1) ? 1 : ((q == 2) ? 4 : 0));
      uint2 pv[kRows];
      uint32_t ev[kRows];
      uint16_t sv[kRows];
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (row0 + r < rows) {
          const uint8_t *bp =
              wbase + static_cast<size_t>(r) * row_bytes + blk_off;
          pv[r] = __ldg(reinterpret_cast<const uint2 *>(bp) + u2_idx);
          ev[r] =
              q ? __ldg(reinterpret_cast<const uint32_t *>(bp) + ex_idx) : 0u;
          sv[r] = __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx);
        } else {
          pv[r] = make_uint2(0u, 0u);
          ev[r] = 0u;
          sv[r] = 0u;
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; r++) {
        if (row0 + r >= rows)
          break;
        uint32_t lo, hi;
        if (q == 0) {
          lo = pv[r].x;
          hi = pv[r].y;
        } else if (q == 1) {
          lo = __funnelshift_r(ev[r], pv[r].x, 16);
          hi = __funnelshift_r(pv[r].x, pv[r].y, 16);
        } else if (q == 2) {
          lo = pv[r].y;
          hi = ev[r];
        } else {
          lo = __funnelshift_r(pv[r].x, pv[r].y, 16);
          hi = __funnelshift_r(pv[r].y, ev[r], 16);
        }
        const uint4 w = tc3_weights16_pair(lo, hi, lut);
        const float sc = table_bf16_to_f32(sv[r]) * xs_val;
        acc[r] = fmaf(sc, static_cast<float>(qd_dot16(w, x)), acc[r]);
      }
    }
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_full32(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int gidx, const int8_t *__restrict__ xblk, float xs_w,
      float acc[kRows], Lut lut = {}) {
    const uint4 x0 = *reinterpret_cast<const uint4 *>(xblk);
    const uint4 x1 = *reinterpret_cast<const uint4 *>(xblk + 16);
    const size_t blk_off = static_cast<size_t>(blk >> 1) * kBlockBytes;
    const bool odd = (blk & 1) != 0;
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      const uint8_t *bptr =
          wbase + static_cast<size_t>(r) * row_bytes + blk_off;
      const uint16_t sv =
          __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx);
      uint4 w0, w1;
      if constexpr (kBits == 2) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(bptr));
        if (odd) {
          w0 = tc2_weights16_pair(raw.z, raw.w, lut);
          w1 = tc2_weights16_pair(raw.w, raw.x, lut);
        } else {
          w0 = tc2_weights16_pair(raw.x, raw.y, lut);
          w1 = tc2_weights16_pair(raw.y, raw.z, lut);
        }
      } else {
        const uint2 *p2 = reinterpret_cast<const uint2 *>(bptr);
        if (odd) {
          const uint32_t *p32 = reinterpret_cast<const uint32_t *>(bptr);
          const uint32_t t0 = __ldg(p32);
          const uint32_t t3 = __ldg(p32 + 3);
          const uint2 c = __ldg(p2 + 2);
          w0 = tc3_weights16_pair(t3, c.x, lut);
          w1 = tc3_weights16_pair(__funnelshift_r(c.x, c.y, 16),
                                  __funnelshift_r(c.y, t0, 16), lut);
        } else {
          const uint2 a = __ldg(p2);
          const uint2 b = __ldg(p2 + 1);
          w0 = tc3_weights16_pair(a.x, a.y, lut);
          w1 = tc3_weights16_pair(__funnelshift_r(a.y, b.x, 16),
                                  __funnelshift_r(b.x, b.y, 16), lut);
        }
      }
      const int d = qd_dot16(w0, x0) + qd_dot16(w1, x1);
      const float sc = table_bf16_to_f32(sv) * xs_w;
      acc[r] = fmaf(sc, static_cast<float>(d), acc[r]);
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

struct Q8Format {
  static constexpr bool kIsNq4 = false;
  static constexpr bool kWantsRht64 = false;
  static constexpr bool kIsTc2 = false;
  static __device__ __forceinline__ float scale_f32(uint16_t raw) {
    return __half2float(__ushort_as_half(raw));
  }
  static __device__ __forceinline__ size_t row_bytes(int blocks_per_row) {
    return static_cast<size_t>(blocks_per_row) * 32;
  }
  template <typename Lut = TcGlobalLut>
  static __device__ __forceinline__ uint4 half16(const uint8_t *__restrict__ wrow,
                                                 int blk, int half, Lut = {}) {
    return __ldg(reinterpret_cast<const uint4 *>(
        wrow + static_cast<size_t>(blk) * 32 + half * 16));
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int half, int gidx, const uint4 x, float xs_val,
      float acc[kRows], Lut = {}) {
    uint4 wv[kRows];
    uint16_t sv[kRows];
    const size_t w_off = static_cast<size_t>(blk) * 32 + half * 16;
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r < rows) {
        wv[r] = __ldg(reinterpret_cast<const uint4 *>(
            wbase + static_cast<size_t>(r) * row_bytes + w_off));
        sv[r] = __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      const float sc = scale_f32(sv[r]) * xs_val;
      acc[r] = fmaf(sc, static_cast<float>(qd_dot16(wv[r], x)), acc[r]);
    }
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_half16_warp(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int b, int lane, int blk, int half, int gidx, const uint4 x,
      float xs_val, float acc[kRows], Lut = {}) {
    (void)b;
    (void)lane;
    accum_rows_half16<kRows>(wbase, row_bytes, sbase, groups_per_row, row0,
                             rows, blk, half, gidx, x, xs_val, acc);
  }
  template <int kRows, typename Lut = TcGlobalLut>
  static __device__ __forceinline__ void accum_rows_full32(
      const uint8_t *__restrict__ wbase, size_t row_bytes,
      const uint16_t *__restrict__ sbase, int groups_per_row, int row0,
      int rows, int blk, int gidx, const int8_t *__restrict__ xblk, float xs_w,
      float acc[kRows], Lut = {}) {
    const uint4 x0 = *reinterpret_cast<const uint4 *>(xblk);
    const uint4 x1 = *reinterpret_cast<const uint4 *>(xblk + 16);
    const size_t w_off = static_cast<size_t>(blk) * 32;
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      if (row0 + r >= rows)
        break;
      const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(
          wbase + static_cast<size_t>(r) * row_bytes + w_off));
      const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(
          wbase + static_cast<size_t>(r) * row_bytes + w_off + 16));
      const uint16_t sv =
          __ldg(sbase + static_cast<size_t>(r) * groups_per_row + gidx);
      const int d = qd_dot16(w0, x0) + qd_dot16(w1, x1);
      const float sc = scale_f32(sv) * xs_w;
      acc[r] = fmaf(sc, static_cast<float>(d), acc[r]);
    }
  }
  static __device__ __forceinline__ int weight1(const uint8_t *__restrict__ wrow,
                                                int blk, int e) {
    return static_cast<int>(
        static_cast<int8_t>(__ldg(wrow + static_cast<size_t>(blk) * 32 + e)));
  }
};

struct QuantDecodeTableSeg {
  const uint8_t *q;
  const uint16_t *scales;
  float *y;
  float *y2;
  int rows;
  int groupsPerRow;
  int gshift;
  int format;
  int splitHeadDim;
};

struct QuantDecodeTableSegArray {
  QuantDecodeTableSeg seg[QD_MAX_SEGS];
  int nSegs;
  int totalRows;
};

// Optional shared-memory staging for `TC_PAIR_LUT_I8` (2 KiB for tc2/tc3,
// zero bytes and zero barriers for non-trellis formats).
template <typename Format>
struct TableLutStorage {
  __device__ __forceinline__ TcGlobalLut init() { return {}; }
};

template <int kBits>
struct TableLutStorage<TcFormat<kBits>> {
  uint16_t lut[1024];
  __device__ __forceinline__ TcSmemLut init() {
    tc_load_smem_lut(lut);
    return TcSmemLut{lut};
  }
};

// One row per warp, the same ascending-block fold as the cached-int8 kernel.
// Two or four rows per warp sharing each activation load (as K4 does) and a
// two-step unroll both measured slower for nq4 on an RTX 3060.
template <typename Format, typename Lut = TcGlobalLut>
__device__ __forceinline__ float qd_table_row_dot(
    const QuantDecodeTableSeg &s, int row, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int blocks_per_row, int cols, int lane,
    int warp_in_row = 0, int warps_per_row = 1, Lut lut = {}) {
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
    const uint4 x = *reinterpret_cast<const uint4 *>(
        xq + static_cast<size_t>(b) * QD_BLOCK + lane * 16);
    float acc1[1] = {sum};
    Format::template accum_rows_half16_warp<1>(
        wrow, 0, srow, s.groupsPerRow, 0, 1, b, lane, blk, half, blk >> s.gshift,
        x, __ldg(xs + blk), acc1, lut);
    sum = acc1[0];
  }
  if (warp_in_row == 0) {
    const int rem_b = (full_blocks / QD_BLOCKS_PER_STEP) * QD_BLOCKS_PER_STEP;
    if (rem_b < full_blocks) {
      const int blk = rem_b + (lane >> 1);
      if (blk < full_blocks) {
        const uint4 w = Format::half16(wrow, blk, half, lut);
        const uint4 x = *reinterpret_cast<const uint4 *>(
            xq + static_cast<size_t>(blk) * QD_BLOCK + half * 16);
        const float sc = Format::scale_f32(__ldg(srow + (blk >> s.gshift))) * __ldg(xs + blk);
        sum = fmaf(sc, static_cast<float>(qd_dot16(w, x)), sum);
      }
    }
    if (full_blocks < blocks_per_row) {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem) {
        const int blk = full_blocks;
        const float sc = Format::scale_f32(__ldg(srow + (blk >> s.gshift))) * __ldg(xs + blk);
        const int qv = Format::weight1(wrow, blk, lane);
        const int xv = __ldg(xq + static_cast<size_t>(blk) * QD_BLOCK + lane);
        sum = fmaf(sc * static_cast<float>(qv), static_cast<float>(xv), sum);
      }
    }
  }
  return sum;
}
