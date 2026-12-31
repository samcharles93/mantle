#include "quant_decode_common.cuh"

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
  MANTLE_PDL_TRIGGER();
}

int qd_table_dp4a_launch_mixed(const QuantDecodeTableSegArray &sa,
                               const int8_t *xq, const float *xs, int cols,
                               int blocksPerRow, int smCount,
                               cudaStream_t stream) {
  const size_t total = static_cast<size_t>(sa.totalRows);
  const int w = qd_choose_warps_per_row(total, blocksPerRow, smCount);
  QD_LAUNCH_SPLIT(w, total, stream, quant_decode_table_dp4a_kernel, sa, xq, xs,
                  cols, blocksPerRow);
}

int qd_moe_gate_up_dp4a_launch_mixed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, float *y,
    int rows, int nTokens, int topK, int numExperts, int cols, int blocksPerRow,
    cudaStream_t stream) {
  return launch_moe_table_gate_up_dp4a_typed<TABLE_FMT_DYNAMIC>(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs, y,
      rows, nTokens, topK, numExperts, cols, blocksPerRow, stream);
}

int qd_moe_gate_up_act_quant_dp4a_launch_mixed(
    const uint8_t *qGate, const uint16_t *scalesGate,
    const QuantTableExpertDesc *descGate, const uint8_t *qUp,
    const uint16_t *scalesUp, const QuantTableExpertDesc *descUp,
    const int *expertIds, const int8_t *xq, const float *xs, int8_t *actXq,
    float *actXs, int width, int nTokens, int topK, int numExperts, int cols,
    int xBpr, int actBpr, int layout, int actMode, float gateCap, float upCap,
    int rht64, cudaStream_t stream) {
  return launch_moe_table_gate_up_act_quant_dp4a_typed<TABLE_FMT_DYNAMIC>(
      qGate, scalesGate, descGate, qUp, scalesUp, descUp, expertIds, xq, xs,
      actXq, actXs, width, nTokens, topK, numExperts, cols, xBpr, actBpr,
      layout, actMode, gateCap, upCap, rht64, stream);
}

int qd_moe_down_accum_dp4a_launch_mixed(
    const uint8_t *qDown, const uint16_t *scalesDown,
    const QuantTableExpertDesc *descDown, const int *expertIds,
    const float *expertWeights, const int8_t *actXq, const float *actXs,
    float *out, int accumulate, int rows, int cols, int blocksPerRow,
    int nTokens, int topK, int numExperts, cudaStream_t stream) {
  return launch_moe_table_down_accum_dp4a_typed<TABLE_FMT_DYNAMIC>(
      qDown, scalesDown, descDown, expertIds, expertWeights, actXq, actXs, out,
      accumulate, rows, cols, blocksPerRow, nTokens, topK, numExperts, stream);
}
