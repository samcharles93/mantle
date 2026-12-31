#include "quant_decode_common.cuh"

// Fast cached-int8 decode matvec (ADR-010) and host dispatchers for the
// per-format level-table decode / MoE translation units.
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
  MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_WAIT();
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
  MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_WAIT();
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
  MANTLE_PDL_WAIT();
  const int lane = threadIdx.x;
  const int col = blk * QD_BLOCK + lane;
  const int valid = col < width;
  float val = 0.0f;
  if (valid) {
    const size_t slotBase =
        static_cast<size_t>(slot) * static_cast<size_t>(width) * 2;
    const float g = (layout == 1) ? __ldg(gateUp + slotBase + 2 * col)
                                  : __ldg(gateUp + slotBase + col);
    const float u = (layout == 1) ? __ldg(gateUp + slotBase + 2 * col + 1)
                                  : __ldg(gateUp + slotBase + width + col);
    val = qd_swiglu_value(g, u, actMode, gateCap, upCap);
  }
  qd_quantize_block(val, valid, lane,
                    actXq + static_cast<size_t>(slot) * blocksPerRow * QD_BLOCK,
                    actXs + static_cast<size_t>(slot) * blocksPerRow, blk);
  MANTLE_PDL_TRIGGER();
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
  MANTLE_PDL_WAIT();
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
  MANTLE_PDL_TRIGGER();
}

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
// Kept in `quant_decode.cu` so uniform small-batch prefill avoids loading the
// larger `quant_decode_table_mixed.cu` cubin.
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

#define QD_DISPATCH_FMT_MODE_FN(HINT, PREFIX, ...)                             \
  do {                                                                         \
    switch (qd_format_hint_to_mode(HINT)) {                                    \
      case TABLE_FMT_NQ4:                                                      \
        return PREFIX##_nq4(__VA_ARGS__);                                      \
      case TABLE_FMT_TQ:                                                       \
        return PREFIX##_tq(__VA_ARGS__);                                       \
      case TABLE_FMT_TC2:                                                      \
        return PREFIX##_tc2(__VA_ARGS__);                                      \
      case TABLE_FMT_TC3:                                                      \
        return PREFIX##_tc3(__VA_ARGS__);                                      \
      case TABLE_FMT_Q8:                                                       \
        return PREFIX##_q8(__VA_ARGS__);                                       \
      default:                                                                 \
        return PREFIX##_mixed(__VA_ARGS__);                                    \
    }                                                                          \
  } while (0)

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
  QD_DISPATCH_FMT_MODE_FN(formatHint, qd_moe_gate_up_dp4a_launch, qGate,
                          scalesGate, descGate, qUp, scalesUp, descUp,
                          expertIds, xq, xs, y, rows, nTokens, topK, numExperts,
                          cols, blocksPerRow, stream);
}

static int launch_moe_table_gate_up_act_quant_dp4a_dispatch(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, int8_t *actXq,
    float *actXs, int width, int nTokens, int topK, int numExperts, int cols,
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap,
    int rht64, int formatHint, cudaStream_t stream) {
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
  QD_DISPATCH_FMT_MODE_FN(formatHint, qd_moe_gate_up_act_quant_dp4a_launch,
                          qGate, scalesGate, descGate, qUp, scalesUp, descUp,
                          expertIds, xq, xs, actXq, actXs, width, nTokens, topK,
                          numExperts, cols, xBpr, actBpr, layout, actMode,
                          gateCap, upCap, rht64, stream);
}

static int launch_moe_table_down_accum_dp4a_dispatch(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, int formatHint,
    cudaStream_t stream) {
  if (!qDown || !scalesDown || !descDown || !expertIds || !expertWeights ||
      !actXq || !actXs || !out || rows <= 0 || cols <= 0 ||
      blocksPerRow <= 0 || nTokens <= 0 || topK <= 0 || numExperts <= 0)
    return cudaErrorInvalidValue;
  if (static_cast<size_t>(blocksPerRow) * QD_BLOCK < static_cast<size_t>(cols))
    return cudaErrorInvalidValue;
  QD_DISPATCH_FMT_MODE_FN(formatHint, qd_moe_down_accum_dp4a_launch, qDown,
                          scalesDown, descDown, expertIds, expertWeights, actXq,
                          actXs, out, accumulate, rows, cols, blocksPerRow,
                          nTokens, topK, numExperts, stream);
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
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, QD_WARP, 0, quant_decode_quantize_x_kernel,
      x, xq, xs, cols, blocksPerRow));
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
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, QD_WARP, 0, quant_decode_quantize_x_rht64_kernel,
      x, xq, xs, cols, blocksPerRow));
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

// `formats[i]` is TABLE_NQ4, TABLE_TQ, TABLE_TC2, TABLE_TC3, or TABLE_Q8 and
// `groups[i]` its scale group in columns.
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
    switch (formats[0]) {
      case TABLE_TQ:
        return qd_table_dp4a_launch_tq(sa, xq, xs, cols, blocksPerRow, smCount,
                                       stream);
      case TABLE_TC2:
        return qd_table_dp4a_launch_tc2(sa, xq, xs, cols, blocksPerRow, smCount,
                                        stream);
      case TABLE_TC3:
        return qd_table_dp4a_launch_tc3(sa, xq, xs, cols, blocksPerRow, smCount,
                                        stream);
      case TABLE_Q8:
        return qd_table_dp4a_launch_q8(sa, xq, xs, cols, blocksPerRow, smCount,
                                       stream);
      default:
        return qd_table_dp4a_launch_nq4(sa, xq, xs, cols, blocksPerRow, smCount,
                                        stream);
    }
  }
  return qd_table_dp4a_launch_mixed(sa, xq, xs, cols, blocksPerRow, smCount,
                                    stream);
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
  const int groupsPerRow = (cols + group - 1) / group;
  const int gshift = __builtin_ctz(group >> 5);
  switch (format) {
    case TABLE_TQ:
      return qd_matvec_table_f32_launch_tq(q, scales, x, y, rows, blocksPerRow,
                                           cols, groupsPerRow, gshift, stream);
    case TABLE_TC2:
      return qd_matvec_table_f32_launch_tc2(q, scales, x, y, rows, blocksPerRow,
                                            cols, groupsPerRow, gshift, stream);
    case TABLE_TC3:
      return qd_matvec_table_f32_launch_tc3(q, scales, x, y, rows, blocksPerRow,
                                            cols, groupsPerRow, gshift, stream);
    case TABLE_Q8:
      return qd_matvec_table_f32_launch_q8(q, scales, x, y, rows, blocksPerRow,
                                           cols, groupsPerRow, gshift, stream);
    default:
      return qd_matvec_table_f32_launch_nq4(q, scales, x, y, rows, blocksPerRow,
                                            cols, groupsPerRow, gshift, stream);
  }
}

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
    const int *expertIds, const int8_t *xq, const float *xs, int8_t *actXq,
    float *actXs, int width, int nTokens, int topK, int numExperts, int cols,
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap,
    int rht64, int formatHint, cudaStream_t stream) {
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
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, QD_WARP, 0, moe_act_quantize_kernel,
      gateUp, actXq, actXs, width, blocksPerRow, topK, layout, actMode, gateCap,
      upCap));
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
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, QD_WARP, 0, moe_act_quantize_rht64_kernel,
      gateUp, actXq, actXs, width, blocksPerRow, topK, layout, actMode, gateCap,
      upCap));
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
    int nTokens, int topK, int numExperts, int formatHint,
    cudaStream_t stream) {
  return launch_moe_table_down_accum_dp4a_dispatch(
      qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
      accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts,
      formatHint, stream);
}

int mantleCudaMoeTableGroupedDp4a(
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

int mantleCudaMoeTableGroupedMma(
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
  switch (formatHint) {
    case TABLE_TQ:
      return qd_moe_grouped_mma_launch_tq(
          qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
          tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles,
          numExperts, cols, blocksPerRow, stream);
    case TABLE_TC2:
      return qd_moe_grouped_mma_launch_tc2(
          qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
          tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles,
          numExperts, cols, blocksPerRow, stream);
    case TABLE_TC3:
      return qd_moe_grouped_mma_launch_tc3(
          qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
          tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles,
          numExperts, cols, blocksPerRow, stream);
    case TABLE_Q8:
      return qd_moe_grouped_mma_launch_q8(
          qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
          tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles,
          numExperts, cols, blocksPerRow, stream);
    default:
      return qd_moe_grouped_mma_launch_nq4(
          qGate, scalesGate, descGate, qUp, scalesUp, descUp, tileExpert,
          tileOffset, tileLen, inIndices, outIndices, xq, xs, y, rows, numTiles,
          numExperts, cols, blocksPerRow, stream);
  }
}

} // extern "C"
