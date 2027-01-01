#pragma once

#include <climits>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include "mma_utils.h"
#include "pdl.h"
#include "q8_dot.h"
#include "quant_act.h"
#include "table_dot.h"

#define QD_ROWS_PER_BLOCK 8

// Splits a single matrix row across W warps when `total_rows` cannot saturate
// the device's SMs with 1 warp/row. Keeping `blocks_per_row >= 64` on consumer
// GPUs (`sm_count < 64`) preserves the exact 1-warp path on short rows, and
// 1-segment callers share the same `W` and K-stride order so `table_dp4a`
// remains bit-identical to `dp4a`.
static inline int qd_choose_warps_per_row(size_t total_rows, int blocks_per_row,
                                          int sm_count) {
  if (sm_count <= 0)
    return 1;
  if (blocks_per_row < 64) {
    // On wide GPUs (64+ SMs, e.g. H200: 132 SMs), 32..63-block projections
    // (such as 2048x1024 shared down_proj) launch only 256 CTAs with w = 1;
    // splitting across 2 warps keeps >= 1 full 16-block step per warp and
    // raises active warps/SM from 15.5 to 31.0.
    if (sm_count >= 64 && blocks_per_row >= 32) {
      const size_t target_blocks = static_cast<size_t>(sm_count) * 4;
      if ((total_rows + QD_ROWS_PER_BLOCK - 1) / QD_ROWS_PER_BLOCK <
          target_blocks)
        return 2;
    }
    return 1;
  }
  const size_t target_blocks = static_cast<size_t>(sm_count) * 4;
  if ((total_rows + QD_ROWS_PER_BLOCK - 1) / QD_ROWS_PER_BLOCK >= target_blocks)
    return 1;
  // `w = 2` launches 4 warps/CTA (`rpb = 2`, vs 8 warps/CTA for `w = 1`).
  // On 64+ SM GPUs, require >= 10 CTAs/SM (40 warps/SM) before settling for
  // `w = 2`, so 2048-row projections (`o_proj`) split to `w = 4` (2048 CTAs =
  // 15.5 CTAs/SM on H200) instead of stopping at 1024 CTAs (31 warps/SM).
  const size_t target_blocks_w2 =
      (sm_count >= 64) ? (static_cast<size_t>(sm_count) * 10) : target_blocks;
  if ((total_rows + 1) / 2 >= target_blocks_w2)
    return 2;
  if (blocks_per_row >= 128 && total_rows <= static_cast<size_t>(sm_count) * 2)
    return 8;
  return 4;
}

inline int qd_device_sm_count() {
  static int cached = -1;
  if (cached >= 0) return cached;
  int dev = 0, sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
    return cached = 0;
  return cached = sm;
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

// Quantizes one 32-element block per warp via shared `quant_act.h`.
__device__ __forceinline__ void qd_quantize_block(float value, int valid,
                                                  int lane, int8_t *xq,
                                                  float *xs, int blk) {
  mantle_quantize_block_32(value, valid, lane, xq, xs, blk);
}

__device__ __forceinline__ float qd_swiglu_value(
    float g, float u, int actMode, float gateCap, float upCap) {
  const float sig = 1.0f / (1.0f + expf(-g));
  if (actMode == 0)
    return sig * g * u;
  return (gateCap * tanhf(g / gateCap)) * sig * (upCap * tanhf(u / upCap));
}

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

// Format specialization mode for table MoE kernels (`formatHint`:
// `0 = Nq4, 1 = Tq, 2 = Tc2, 3 = Tc3, 4 = Q8, other = Mixed/Dynamic`).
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
// single format (avoiding the multi-format switch bloat) and shares each loaded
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
    MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_TRIGGER();
}

// Format-specialized split-K decode kernel (1 row per `W` warps) without the
// multi-format runtime switch, keeping register pressure minimal per format.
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
  MANTLE_PDL_TRIGGER();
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
  const uint8_t *qrow =
      q + static_cast<size_t>(row) * Format::row_bytes(blocks_per_row);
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
  const bool useUp =
      (qUp != nullptr && static_cast<int>(blockIdx.x) >= halfBlocks);
  const int localBlock = useUp ? (static_cast<int>(blockIdx.x) - halfBlocks)
                               : static_cast<int>(blockIdx.x);
  const int localRow0 = (localBlock * warpsPerBlock + warp) * kRows;
  if (slot >= topK || localRow0 >= rows)
    return;
  MANTLE_PDL_WAIT();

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
    MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_TRIGGER();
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
            (idx0 + r < width) ? qd_swiglu_value(g, u, actMode, gateCap, upCap)
                               : 0.0f;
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
      qd_quantize_block(valid ? sAct[lane] : 0.0f, valid, lane, xqSlot, xsSlot,
                        blk);
    }
  }
  MANTLE_PDL_TRIGGER();
}

// Hopper sm_90 cluster variant of `moe_table_gate_up_act_quant_dp4a_kernel`:
// each 8-warp CTA computes 16 activations (2 rows/warp instead of 4), doubling
// or quadrupling CTA count on wide GPUs. Rank 0 gathers all cluster ranks'
// activations through DSMEM, runs optional RHT-64, and quantizes to int8.
template <int FmtMode, int CLUSTER_X>
__global__ void moe_table_gate_up_act_quant_cluster_dp4a_kernel(
    const uint8_t *__restrict__ qGate, const uint16_t *__restrict__ scalesGate,
    const QuantTableExpertDesc *__restrict__ descGate,
    const uint8_t *__restrict__ qUp, const uint16_t *__restrict__ scalesUp,
    const QuantTableExpertDesc *__restrict__ descUp,
    const int *__restrict__ expertIds, const int8_t *__restrict__ xq,
    const float *__restrict__ xs, int8_t *__restrict__ actXq,
    float *__restrict__ actXs, int width, int topK, int numExperts, int cols,
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap) {
  static_assert(CLUSTER_X == 2 || CLUSTER_X == 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int lane = threadIdx.x & (QD_WARP - 1);
  const int warp = threadIdx.x / QD_WARP;
  const int slot = blockIdx.y;
  const int tok = blockIdx.z;
  const int flatSlot = tok * topK + slot;
  const int idx0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
  __shared__ MoeLutStorage<FmtMode> s_lut;
  const auto lut = s_lut.init();
  __shared__ float sAct[16];
  MANTLE_PDL_WAIT();

  const int eid = __ldg(expertIds + flatSlot);
  if (eid >= 0 && eid < numExperts && idx0 < width) {
    const int8_t *xqTok = xq + static_cast<size_t>(tok) * xBpr * QD_BLOCK;
    const float *xsTok = xs + static_cast<size_t>(tok) * xBpr;
    const QuantTableExpertDesc dGate = descGate[eid];
    const bool interleaved = (qUp == nullptr && layout != 0);
    const uint8_t *qB = (qUp != nullptr) ? qUp : qGate;
    const uint16_t *sB = (qUp != nullptr) ? scalesUp : scalesGate;
    const QuantTableExpertDesc dB = (qUp != nullptr) ? descUp[eid] : dGate;
    const int rowA = interleaved ? (2 * idx0) : idx0;
    const int rowsA = interleaved ? (2 * width) : width;
    const int rowB = interleaved ? (2 * idx0 + 2)
                                 : ((qUp != nullptr) ? idx0 : (width + idx0));
    const int rowsB = (qUp != nullptr) ? width : (2 * width);
    float a[2] = {0.0f, 0.0f};
    float b[2] = {0.0f, 0.0f};
    qd_table_rows_dot_dispatch<FmtMode, 2, false>(
        qGate, scalesGate, dGate, rowA, rowsA, xqTok, xsTok, xBpr, cols, lane,
        1.0f, a, lut);
    if (rowB < rowsB) {
      qd_table_rows_dot_dispatch<FmtMode, 2, false>(
          qB, sB, dB, rowB, rowsB, xqTok, xsTok, xBpr, cols, lane, 1.0f, b,
          lut);
    }
    const float g0 = qd_warp_reduce_sum(a[0]);
    const float u0 = qd_warp_reduce_sum(interleaved ? a[1] : b[0]);
    const float g1 = qd_warp_reduce_sum(interleaved ? b[0] : a[1]);
    const float u1 = qd_warp_reduce_sum(b[1]);
    if (lane == 0) {
      sAct[warp * 2] = qd_swiglu_value(g0, u0, actMode, gateCap, upCap);
      sAct[warp * 2 + 1] =
          (idx0 + 1 < width) ? qd_swiglu_value(g1, u1, actMode, gateCap, upCap)
                             : 0.0f;
    }
  } else if (lane == 0) {
    sAct[warp * 2] = 0.0f;
    sAct[warp * 2 + 1] = 0.0f;
  }
  __syncthreads();

  auto cluster = cooperative_groups::this_cluster();
  cluster.sync();
  if (cluster.block_rank() == 0 && warp == 0) {
    int8_t *xqSlot = actXq + static_cast<size_t>(flatSlot) * actBpr * QD_BLOCK;
    float *xsSlot = actXs + static_cast<size_t>(flatSlot) * actBpr;
    const int clusterBlk = static_cast<int>(blockIdx.x) / CLUSTER_X;
    const float *r0 = cluster.map_shared_rank(sAct, 0);
    const float *r1 = cluster.map_shared_rank(sAct, 1);
    if constexpr (CLUSTER_X == 4) {
      const float *r2 = cluster.map_shared_rank(sAct, 2);
      const float *r3 = cluster.map_shared_rank(sAct, 3);
      const int b0 = clusterBlk * 2;
      const int b1 = b0 + 1;
      const int c0 = b0 * QD_BLOCK + lane;
      const int c1 = b1 * QD_BLOCK + lane;
      const int valid0 = c0 < width;
      const int valid1 = c1 < width;
      float v0 = valid0 ? ((lane < 16) ? r0[lane] : r1[lane - 16]) : 0.0f;
      float v1 = valid1 ? ((lane < 16) ? r2[lane] : r3[lane - 16]) : 0.0f;
      if (b0 * QD_BLOCK + 64 <= width)
        rht64_warp_forward(v0, v1, lane);
      qd_quantize_block(v0, valid0, lane, xqSlot, xsSlot, b0);
      if (b1 < actBpr)
        qd_quantize_block(v1, valid1, lane, xqSlot, xsSlot, b1);
    } else {
      const int col = clusterBlk * QD_BLOCK + lane;
      const int valid = col < width;
      const float v = (lane < 16) ? r0[lane] : r1[lane - 16];
      qd_quantize_block(valid ? v : 0.0f, valid, lane, xqSlot, xsSlot,
                        clusterBlk);
    }
  }
  cluster.sync();
  MANTLE_PDL_TRIGGER();
#else
  (void)qGate;
  (void)scalesGate;
  (void)descGate;
  (void)qUp;
  (void)scalesUp;
  (void)descUp;
  (void)expertIds;
  (void)xq;
  (void)xs;
  (void)actXq;
  (void)actXs;
  (void)width;
  (void)topK;
  (void)numExperts;
  (void)cols;
  (void)xBpr;
  (void)actBpr;
  (void)layout;
  (void)actMode;
  (void)gateCap;
  (void)upCap;
  __trap();
#endif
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
  const float *tokActXs =
      actXs + tokSlotBase * static_cast<size_t>(blocksPerRow);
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
  MANTLE_PDL_TRIGGER();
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
  const float *tokActXs =
      actXs + tokSlotBase * static_cast<size_t>(blocksPerRow);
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
  MANTLE_PDL_TRIGGER();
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
  uint16_t odd;
};

template <typename Format>
__device__ __forceinline__ MoeMmaRawBlock
moe_mma_load_block(const uint8_t *__restrict__ wrow,
                   const uint16_t *__restrict__ srow, int gb, int gshift) {
  MoeMmaRawBlock r;
  r.a = Format::half16(wrow, gb, 0);
  r.b = Format::half16(wrow, gb, 1);
  r.s = __ldg(srow + (gb >> gshift));
  r.odd = 0;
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
  r.odd = 0;
  return r;
}

template <>
__device__ __forceinline__ MoeMmaRawBlock
moe_mma_load_block<TcFormat<2>>(const uint8_t *__restrict__ wrow,
                                const uint16_t *__restrict__ srow, int gb,
                                int gshift) {
  MoeMmaRawBlock r;
  const uint8_t *blk = wrow + static_cast<size_t>(gb >> 1) * TC2_BLOCK_BYTES;
  r.a = __ldg(reinterpret_cast<const uint4 *>(blk));
  r.b = make_uint4(0, 0, 0, 0);
  r.s = __ldg(srow + (gb >> gshift));
  r.odd = static_cast<uint16_t>(gb & 1);
  return r;
}

template <>
__device__ __forceinline__ MoeMmaRawBlock
moe_mma_load_block<TcFormat<3>>(const uint8_t *__restrict__ wrow,
                                const uint16_t *__restrict__ srow, int gb,
                                int gshift) {
  MoeMmaRawBlock r;
  const uint8_t *blk = wrow + static_cast<size_t>(gb >> 1) * TC3_BLOCK_BYTES;
  const uint2 *p = reinterpret_cast<const uint2 *>(blk);
  const uint2 a = __ldg(p);
  const uint2 b = __ldg(p + 1);
  const uint2 c = __ldg(p + 2);
  r.a = make_uint4(a.x, a.y, b.x, b.y);
  r.b = make_uint4(c.x, c.y, 0, 0);
  r.s = __ldg(srow + (gb >> gshift));
  r.odd = static_cast<uint16_t>(gb & 1);
  return r;
}

template <typename Format, typename Lut = TcGlobalLut>
__device__ __forceinline__ void
moe_mma_unpack_block(const MoeMmaRawBlock &r, float &scale, uint4 &lo,
                     uint4 &hi, Lut lut = {}) {
  if constexpr (std::is_same_v<Format, Nq4Format>) {
    (void)lut;
    scale = table_bf16_to_f32(r.s);
    nq4_levels8(r.a.x, lo.x, lo.y);
    nq4_levels8(r.a.y, lo.z, lo.w);
    nq4_levels8(r.a.z, hi.x, hi.y);
    nq4_levels8(r.a.w, hi.z, hi.w);
  } else if constexpr (std::is_same_v<Format, TcFormat<2>>) {
    scale = table_bf16_to_f32(r.s);
    if (r.odd) {
      lo = tc2_weights16_pair(r.a.z, r.a.w, lut);
      hi = tc2_weights16_pair(r.a.w, r.a.x, lut);
    } else {
      lo = tc2_weights16_pair(r.a.x, r.a.y, lut);
      hi = tc2_weights16_pair(r.a.y, r.a.z, lut);
    }
  } else if constexpr (std::is_same_v<Format, TcFormat<3>>) {
    scale = table_bf16_to_f32(r.s);
    if (r.odd) {
      lo = tc3_weights16_pair(r.a.w, r.b.x, lut);
      hi = tc3_weights16_pair(__funnelshift_r(r.b.x, r.b.y, 16),
                              __funnelshift_r(r.b.y, r.a.x, 16), lut);
    } else {
      lo = tc3_weights16_pair(r.a.x, r.a.y, lut);
      hi = tc3_weights16_pair(__funnelshift_r(r.a.y, r.a.z, 16),
                              __funnelshift_r(r.a.z, r.a.w, 16), lut);
    }
  } else {
    (void)lut;
    scale = Format::scale_f32(r.s);
    lo = r.a;
    hi = r.b;
  }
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
  __shared__ TableLutStorage<Format> s_lut;
  const auto lut = s_lut.init();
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
      dst.odd = 0;
    }
  };

  auto storeW = [&](const MoeMmaRawBlock &src, int stage, int kt) {
    const int gb = kt * QD_MOE_MMA_KB + wj;
    float sc = 0.0f;
    uint4 lo = make_uint4(0, 0, 0, 0);
    uint4 hi = make_uint4(0, 0, 0, 0);
    if (rowValid && gb < blocksPerRow) {
      moe_mma_unpack_block<Format>(src, sc, lo, hi, lut);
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
    const float2 wsv2_0 =
        *reinterpret_cast<const float2 *>(&wsc[s][warpM + g][0]);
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

// Per-format launcher templates instantiated exclusively in each format TU so
// CUDA lazy loading pulls only the active format's cubin.

template <typename Format>
inline int qd_launch_table_dp4a_fmt(const QuantDecodeTableSegArray &sa,
                                    const int8_t *xq, const float *xs, int cols,
                                    int blocksPerRow, int smCount,
                                    cudaStream_t stream) {
  const size_t total = static_cast<size_t>(sa.totalRows);
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  static constexpr bool kIsQ8 = std::is_same_v<Format, Q8Format>;
  // Require grid >= smCount * 4 for both kRows=4 (rpb=32 -> 128*smCount) and
  // kRows=2 (rpb=16 -> 64*smCount) on 64+ SM GPUs (e.g. H200) to avoid wave
  // quantisation on 5k..6k-row q/k/v while keeping large FFN/lm_head multi-row.
  const size_t hi_nq4 =
      (smCount >= 64) ? (static_cast<size_t>(smCount) * 128)
      : (smCount > 0) ? (static_cast<size_t>(smCount) * 32)
                      : 1024;
  const size_t hi_q8_raw =
      (smCount > 0) ? (static_cast<size_t>(smCount) * 128) : 1024;
  const size_t hi_q8 = (hi_q8_raw > 1024) ? hi_q8_raw : 1024;
  const size_t mid =
      (smCount >= 64) ? (static_cast<size_t>(smCount) * 64)
      : (smCount > 0) ? (static_cast<size_t>(smCount) * 16)
                      : 512;
  const int w = qd_choose_warps_per_row(total, blocksPerRow, smCount);
  if constexpr (Format::kIsNq4 || kIsQ8) {
    const size_t hi = kIsQ8 ? hi_q8 : hi_nq4;
    if (w == 1 && total >= hi) {
      constexpr int kRows = 4;
      const int rpb = QD_ROWS_PER_BLOCK * kRows;
      const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
      return static_cast<int>(mantle_launch_pdl(
          stream, grid, threads, 0,
          quant_decode_table_dp4a_fmt_multi_kernel<Format, kRows>, sa, xq, xs,
          cols, blocksPerRow));
    } else if (w == 1 && total >= mid) {
      constexpr int kRows = 2;
      const int rpb = QD_ROWS_PER_BLOCK * kRows;
      const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
      return static_cast<int>(mantle_launch_pdl(
          stream, grid, threads, 0,
          quant_decode_table_dp4a_fmt_multi_kernel<Format, kRows>, sa, xq, xs,
          cols, blocksPerRow));
    }
  } else if constexpr (Format::kWantsRht64) {
    if (w == 1 && total >= mid) {
      constexpr int kRows = 2;
      const int rpb = QD_ROWS_PER_BLOCK * kRows;
      const unsigned grid = static_cast<unsigned>((total + rpb - 1) / rpb);
      return static_cast<int>(mantle_launch_pdl(
          stream, grid, threads, 0,
          quant_decode_table_dp4a_fmt_multi_kernel<Format, kRows>, sa, xq, xs,
          cols, blocksPerRow));
    }
  }
  return qd_dispatch_split_w(w, total, [&](auto w_tag, unsigned grid, int t) {
    constexpr int kW = decltype(w_tag)::value;
    return mantle_launch_pdl(
        stream, grid, t, 0,
        quant_decode_table_dp4a_fmt_split_kernel<Format, kW>, sa, xq, xs, cols,
        blocksPerRow);
  });
}

template <typename Format>
inline int qd_launch_matvec_table_f32_fmt(const uint8_t *q,
                                          const uint16_t *scales,
                                          const float *x, float *y, int rows,
                                          int blocksPerRow, int cols,
                                          int groupsPerRow, int gshift,
                                          cudaStream_t stream) {
  const int threads = QD_ROWS_PER_BLOCK * QD_WARP;
  const unsigned grid = static_cast<unsigned>(
      (static_cast<size_t>(rows) + QD_ROWS_PER_BLOCK - 1) / QD_ROWS_PER_BLOCK);
  quant_matvec_table_exact_kernel<Format><<<grid, threads, 0, stream>>>(
      q, scales, x, y, rows, blocksPerRow, cols, groupsPerRow, gshift);
  return static_cast<int>(cudaGetLastError());
}

template <int CLUSTER_X, typename... ExpTypes, typename... ActTypes>
inline cudaError_t qd_launch_cluster_pdl(
    cudaStream_t stream, dim3 grid, dim3 block, void (*kernel)(ExpTypes...),
    ActTypes &&...args) {
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {CLUSTER_X, 1, 1};
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.stream = stream;
  cfg.attrs = attrs; cfg.numAttrs = 2;
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
}

template <int FmtMode, int kRows>
inline int launch_moe_table_gate_up_dp4a(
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
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, threads, 0, moe_table_gate_up_dp4a_kernel<FmtMode, kRows>,
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, y,
      rows, halfBlocks, topK, numExperts, cols, blocksPerRow));
}

template <int FmtMode>
inline int launch_moe_table_gate_up_dp4a_typed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int nTokens, int topK, int numExperts, int cols, int blocksPerRow,
    cudaStream_t stream) {
  const int outRowsPerSlot = (qUp != nullptr) ? (2 * rows) : rows;
  if (outRowsPerSlot >= 512) {
    return launch_moe_table_gate_up_dp4a<FmtMode, 2>(
        qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
        y, rows, nTokens, topK, numExperts, cols, blocksPerRow, stream);
  }
  return launch_moe_table_gate_up_dp4a<FmtMode, 1>(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, y,
      rows, nTokens, topK, numExperts, cols, blocksPerRow, stream);
}

template <int FmtMode>
inline int launch_moe_table_gate_up_act_quant_dp4a_typed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, int8_t *actXq,
    float *actXs, int width, int nTokens, int topK, int numExperts, int cols,
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap,
    int rht64, cudaStream_t stream) {
  const unsigned colBlocks =
      static_cast<unsigned>(rht64 ? (actBpr + 1) / 2 : actBpr);
  if (mantle_device_cc_at_least<9>() && nTokens == 1 && width > 0) {
    const dim3 block(QD_ROWS_PER_BLOCK * QD_WARP);
    if (rht64 != 0 && (width % 64) == 0) {
      return static_cast<int>(qd_launch_cluster_pdl<4>(
          stream, dim3(colBlocks * 4, static_cast<unsigned>(topK), 1), block,
          moe_table_gate_up_act_quant_cluster_dp4a_kernel<FmtMode, 4>, qGate,
          scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, actXq,
          actXs, width, topK, numExperts, cols, xBpr, actBpr, layout, actMode,
          gateCap, upCap));
    }
    if (rht64 == 0 && (width % 32) == 0) {
      return static_cast<int>(qd_launch_cluster_pdl<2>(
          stream, dim3(colBlocks * 2, static_cast<unsigned>(topK), 1), block,
          moe_table_gate_up_act_quant_cluster_dp4a_kernel<FmtMode, 2>, qGate,
          scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, actXq,
          actXs, width, topK, numExperts, cols, xBpr, actBpr, layout, actMode,
          gateCap, upCap));
    }
  }
  const int threads = (rht64 ? 2 : 1) * QD_ROWS_PER_BLOCK * QD_WARP;
  const dim3 grid(colBlocks, static_cast<unsigned>(topK),
                  static_cast<unsigned>(nTokens));
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, threads, 0,
      moe_table_gate_up_act_quant_dp4a_kernel<FmtMode>, qGate, scalesGate,
      descGate, qUp, scalesUp, descUp, expertIds, xq, xs, actXq, actXs, width,
      topK, numExperts, cols, xBpr, actBpr, layout, actMode, gateCap, upCap,
      rht64));
}

template <int FmtMode, int kRows, bool kHalfWarp>
inline int launch_moe_table_down_accum_dp4a(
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

template <int FmtMode, int kRows, int kSlotWarps>
inline int launch_moe_table_down_accum_slot_dp4a(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, cudaStream_t stream) {
  const unsigned rowBlocks =
      static_cast<unsigned>((static_cast<size_t>(rows) + kRows - 1) / kRows);
  const dim3 grid(rowBlocks, static_cast<unsigned>(nTokens));
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, kSlotWarps * QD_WARP, 0,
      moe_table_down_accum_slot_dp4a_kernel<FmtMode, kRows, kSlotWarps>, qDown,
      scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
      accumulate, rows, cols, blocksPerRow, topK, numExperts));
}

template <int FmtMode>
inline int launch_moe_table_down_accum_dp4a_typed_for_sm(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, int smCount, cudaStream_t stream) {
  if (topK >= 8 && rows >= 256) {
    // On wide GPUs (smCount >= 64, e.g. H200: 132 SMs), kRows=4 produces only
    // 512 CTAs for rows=2048 and pushes NQ4 (80 regs), TQ/TC2 (72 regs), and
    // TC3 (93 regs) into 2..3 CTAs/SM (16..24 warps/SM, 64.6% wave eff).
    // kRows=2 doubles grid to 1024 CTAs and drops registers to 56..64 (4
    // CTAs/SM = 32 warps/SM, 97% wave eff). For short-row TC2/TC3 (bpr <= 16),
    // kRows=2/kSlotWarps=4 raises active warps/SM from 7.76 (4x2) to 31.0
    // (1 full wave, 64 regs) while keeping 2 slots/warp LUT amortisation.
    if constexpr (FmtMode != TABLE_FMT_DYNAMIC) {
      if (smCount >= 64) {
        if constexpr (FmtMode == TABLE_FMT_TC2 || FmtMode == TABLE_FMT_TC3) {
          if (blocksPerRow <= 16) {
            return launch_moe_table_down_accum_slot_dp4a<FmtMode, 2, 4>(
                qDown, scalesDown, descDown, expertIds, expertWeights, actXq,
                actXs, out, accumulate, rows, cols, blocksPerRow, nTokens, topK,
                numExperts, stream);
          }
        }
        return launch_moe_table_down_accum_slot_dp4a<FmtMode, 2, 8>(
            qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
            out, accumulate, rows, cols, blocksPerRow, nTokens, topK,
            numExperts, stream);
      }
    }
    if constexpr (FmtMode == TABLE_FMT_TC2 || FmtMode == TABLE_FMT_TC3 ||
                  FmtMode == TABLE_FMT_TQ) {
      if (blocksPerRow <= 16) {
        // Amortise the 2 KiB SMEM LUT load across 4+ slots per warp on short
        // rows instead of running 8 warps for a single 16-block step each.
        return launch_moe_table_down_accum_slot_dp4a<FmtMode, 4, 2>(
            qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
            out, accumulate, rows, cols, blocksPerRow, nTokens, topK,
            numExperts, stream);
      }
    }
    return launch_moe_table_down_accum_slot_dp4a<FmtMode, 4, 8>(
        qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
        out, accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,
        stream);
  } else if (topK >= 4 && rows >= 256) {
    return launch_moe_table_down_accum_slot_dp4a<FmtMode, 2, 4>(
        qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,
        out, accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,
        stream);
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

template <int FmtMode>
inline int launch_moe_table_down_accum_dp4a_typed(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, cudaStream_t stream) {
  return launch_moe_table_down_accum_dp4a_typed_for_sm<FmtMode>(
      qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
      accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,
      qd_device_sm_count(), stream);
}

template <typename Format>
inline int qd_launch_moe_table_grouped_mma_fmt(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *tileExpert, const int *tileOffset, const int *tileLen,
    const int *inIndices, const int *outIndices, const int8_t *xq,
    const float *xs, float *y, int rows, int numTiles, int numExperts, int cols,
    int blocksPerRow, cudaStream_t stream) {
  const int outRows = (qUp != nullptr) ? (2 * rows) : rows;
  const dim3 grid(
      static_cast<unsigned>(
          (static_cast<size_t>(outRows) + QD_MOE_MMA_BM - 1) / QD_MOE_MMA_BM),
      static_cast<unsigned>(numTiles));
  moe_table_grouped_mma_kernel<Format>
      <<<grid, QD_MOE_MMA_THREADS, 0, stream>>>(
          qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
          tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles,
          numExperts, cols, blocksPerRow);
  return static_cast<int>(cudaGetLastError());
}

// Internal per-format dispatch declarations implemented by each per-format TU
// (`quant_decode_{nq4,tq,tc2,tc3,q8,table_mixed}.cu`) and called by
// `quant_decode.cu`.

#define QD_DECLARE_TABLE_FORMAT_LAUNCHERS(SUFFIX)                              \
  int qd_table_dp4a_launch_##SUFFIX(                                           \
      const QuantDecodeTableSegArray &sa, const int8_t *xq, const float *xs,   \
      int cols, int blocksPerRow, int smCount, cudaStream_t stream);           \
  int qd_matvec_table_f32_launch_##SUFFIX(                                     \
      const uint8_t *q, const uint16_t *scales, const float *x, float *y,      \
      int rows, int blocksPerRow, int cols, int groupsPerRow, int gshift,      \
      cudaStream_t stream);                                                    \
  int qd_moe_gate_up_dp4a_launch_##SUFFIX(                                     \
      const uint8_t *qGate, const uint16_t *scalesGate,                        \
      const QuantTableExpertDesc *descGate, const uint8_t *qUp,                \
      const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,            \
      const int *expertIds, const int8_t *xq, const float *xs, float *y,       \
      int rows, int nTokens, int topK, int numExperts, int cols,               \
      int blocksPerRow, cudaStream_t stream);                                  \
  int qd_moe_gate_up_act_quant_dp4a_launch_##SUFFIX(                           \
      const uint8_t *qGate, const uint16_t *scalesGate,                        \
      const QuantTableExpertDesc *descGate, const uint8_t *qUp,                \
      const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,            \
      const int *expertIds, const int8_t *xq, const float *xs, int8_t *actXq,  \
      float *actXs, int width, int nTokens, int topK, int numExperts,          \
      int cols, int xBpr, int actBpr, int layout, int actMode, float gateCap,  \
      float upCap, int rht64, cudaStream_t stream);                            \
  int qd_moe_down_accum_dp4a_launch_##SUFFIX(                                  \
      const uint8_t *qDown, const uint16_t *scalesDown,                        \
      const QuantTableExpertDesc *descDown, const int *expertIds,              \
      const float *expertWeights, const int8_t *actXq, const float *actXs,     \
      float *out, int accumulate, int rows, int cols, int blocksPerRow,        \
      int nTokens, int topK, int numExperts, cudaStream_t stream);             \
  int qd_moe_grouped_mma_launch_##SUFFIX(                                      \
      const uint8_t *qGate, const uint16_t *scalesGate,                        \
      const QuantTableExpertDesc *descGate, const uint8_t *qUp,                \
      const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,            \
      const int *tileExpert, const int *tileOffset, const int *tileLen,        \
      const int *inIndices, const int *outIndices, const int8_t *xq,           \
      const float *xs, float *y, int rows, int numTiles, int numExperts,       \
      int cols, int blocksPerRow, cudaStream_t stream);

#define QD_DEFINE_TABLE_FORMAT_LAUNCHERS(SUFFIX, FMT_TYPE, FMT_MODE)           \
  int qd_table_dp4a_launch_##SUFFIX(                                           \
      const QuantDecodeTableSegArray &sa, const int8_t *xq, const float *xs,   \
      int cols, int blocksPerRow, int smCount, cudaStream_t stream) {          \
    return qd_launch_table_dp4a_fmt<FMT_TYPE>(sa, xq, xs, cols, blocksPerRow,  \
                                              smCount, stream);                \
  }                                                                            \
  int qd_matvec_table_f32_launch_##SUFFIX(                                     \
      const uint8_t *q, const uint16_t *scales, const float *x, float *y,      \
      int rows, int blocksPerRow, int cols, int groupsPerRow, int gshift,      \
      cudaStream_t stream) {                                                   \
    return qd_launch_matvec_table_f32_fmt<FMT_TYPE>(                           \
        q, scales, x, y, rows, blocksPerRow, cols, groupsPerRow, gshift,       \
        stream);                                                               \
  }                                                                            \
  int qd_moe_gate_up_dp4a_launch_##SUFFIX(                                     \
      const uint8_t *qGate, const uint16_t *scalesGate,                        \
      const QuantTableExpertDesc *descGate, const uint8_t *qUp,                \
      const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,            \
      const int *expertIds, const int8_t *xq, const float *xs, float *y,       \
      int rows, int nTokens, int topK, int numExperts, int cols,               \
      int blocksPerRow, cudaStream_t stream) {                                 \
    return launch_moe_table_gate_up_dp4a_typed<FMT_MODE>(                      \
        qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, \
        y, rows, nTokens, topK, numExperts, cols, blocksPerRow, stream);       \
  }                                                                            \
  int qd_moe_gate_up_act_quant_dp4a_launch_##SUFFIX(                           \
      const uint8_t *qGate, const uint16_t *scalesGate,                        \
      const QuantTableExpertDesc *descGate, const uint8_t *qUp,                \
      const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,            \
      const int *expertIds, const int8_t *xq, const float *xs, int8_t *actXq,  \
      float *actXs, int width, int nTokens, int topK, int numExperts,          \
      int cols, int xBpr, int actBpr, int layout, int actMode, float gateCap,  \
      float upCap, int rht64, cudaStream_t stream) {                           \
    return launch_moe_table_gate_up_act_quant_dp4a_typed<FMT_MODE>(            \
        qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, \
        actXq, actXs, width, nTokens, topK, numExperts, cols, xBpr, actBpr,    \
        layout, actMode, gateCap, upCap, rht64, stream);                       \
  }                                                                            \
  int qd_moe_down_accum_dp4a_launch_##SUFFIX(                                  \
      const uint8_t *qDown, const uint16_t *scalesDown,                        \
      const QuantTableExpertDesc *descDown, const int *expertIds,              \
      const float *expertWeights, const int8_t *actXq, const float *actXs,     \
      float *out, int accumulate, int rows, int cols, int blocksPerRow,        \
      int nTokens, int topK, int numExperts, cudaStream_t stream) {            \
    return launch_moe_table_down_accum_dp4a_typed<FMT_MODE>(                   \
        qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs,   \
        out, accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,  \
        stream);                                                               \
  }                                                                            \
  int qd_moe_grouped_mma_launch_##SUFFIX(                                      \
      const uint8_t *qGate, const uint16_t *scalesGate,                        \
      const QuantTableExpertDesc *descGate, const uint8_t *qUp,                \
      const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,            \
      const int *tileExpert, const int *tileOffset, const int *tileLen,        \
      const int *inIndices, const int *outIndices, const int8_t *xq,           \
      const float *xs, float *y, int rows, int numTiles, int numExperts,       \
      int cols, int blocksPerRow, cudaStream_t stream) {                       \
    return qd_launch_moe_table_grouped_mma_fmt<FMT_TYPE>(                      \
        qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,        \
        tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles, \
        numExperts, cols, blocksPerRow, stream);                               \
  }

QD_DECLARE_TABLE_FORMAT_LAUNCHERS(nq4)
QD_DECLARE_TABLE_FORMAT_LAUNCHERS(tq)
QD_DECLARE_TABLE_FORMAT_LAUNCHERS(tc2)
QD_DECLARE_TABLE_FORMAT_LAUNCHERS(tc3)
QD_DECLARE_TABLE_FORMAT_LAUNCHERS(q8)

int qd_table_dp4a_launch_mixed(const QuantDecodeTableSegArray &sa,
                               const int8_t *xq, const float *xs, int cols,
                               int blocksPerRow, int smCount,
                               cudaStream_t stream);
int qd_moe_gate_up_dp4a_launch_mixed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int nTokens, int topK, int numExperts, int cols, int blocksPerRow,
    cudaStream_t stream);
int qd_moe_gate_up_act_quant_dp4a_launch_mixed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, int8_t *actXq,
    float *actXs, int width, int nTokens, int topK, int numExperts, int cols,
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap,
    int rht64, cudaStream_t stream);
int qd_moe_down_accum_dp4a_launch_mixed(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, cudaStream_t stream);
