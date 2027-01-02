#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "pdl.h"
#include "q8_dot.h"

// `aq` asymmetric 4-bit decode kernels (MCF v1.6: `aq4-256`, `aq4m-32`).
//
// Codes are unsigned nibbles, two per byte, even column in the low nibble,
// 16 bytes per 32-column block. Each group of G columns (G a multiple of 32)
// has a binary16 scale and a binary16 bias. With `w = q * a + b` per group
// (offset form: a = scale, b = offset * scale; min form: a = scale, b = min)
// and the per-block int8 activation `x = xs * xq`:
//
//   sum_i w_i x_i = xs * (a * dot(q, xq) + b * sum(xq))
//
// so one dp4a dot and one dp4a sum per block cover both forms. Every block of
// a group shares (a, b) because G is a multiple of the 32-column block.

#define AQ_BLOCK_BYTES 16
#define AQ_FORM_OFFSET 0
#define AQ_FORM_MIN 1
#define AQ_WARPS 4
#define AQ_TILE_TOKENS 8
#define AQ_MAX_GRID_Y 65535

struct AqMatrix {
  const uint8_t *codes;
  const uint16_t *scales;
  const uint16_t *bias;
  int rows;
  int cols;
  int blocks_per_row;
  int groups_per_row;
  int group;
  int gshift;
  int form;
};

struct AqDecodeSeg {
  const uint8_t *codes;
  const uint16_t *scales;
  const uint16_t *bias;
  float *y;
  float *y2;
  int rows;
  int splitHeadDim;
};

struct AqDecodeSegArray {
  AqDecodeSeg seg[QD_MAX_SEGS];
  int nSegs;
  int totalRows;
  int cols;
  int blocksPerRow;
  int groupsPerRow;
  int group;
  int gshift;
  int form;
};

static inline int aq_group_shift(int group) {
  return (group >= QD_BLOCK && (group & (group - 1)) == 0) ? __builtin_ctz(group >> 5) : -1;
}

__device__ __forceinline__ int aq_group_idx(int blk, int group, int gshift) {
  return (gshift >= 0) ? (blk >> gshift) : ((blk << 5) / group);
}

__device__ __forceinline__ float aq_f16(uint16_t raw) {
  return __half2float(__ushort_as_half(raw));
}

// Spreads the 8 nibbles of `w` into two words of 4 bytes, column order.
__device__ __forceinline__ void aq_unpack_word(uint32_t w, uint32_t &lo, uint32_t &hi) {
  const uint32_t even = w & 0x0F0F0F0Fu;
  const uint32_t odd = (w >> 4) & 0x0F0F0F0Fu;
  lo = __byte_perm(even, odd, 0x5140);
  hi = __byte_perm(even, odd, 0x7362);
}

__device__ __forceinline__ int aq_sum16(const uint4 x) {
  const int ones = 0x01010101;
  int s = __dp4a(ones, static_cast<int>(x.x), 0);
  s = __dp4a(ones, static_cast<int>(x.y), s);
  s = __dp4a(ones, static_cast<int>(x.z), s);
  return __dp4a(ones, static_cast<int>(x.w), s);
}

__device__ __forceinline__ void aq_affine_raw(const uint16_t *scales, const uint16_t *bias,
                                              int groups_per_row, int form, int row, int g,
                                              float &a, float &b) {
  const size_t i = static_cast<size_t>(row) * groups_per_row + g;
  a = aq_f16(__ldg(scales + i));
  const float raw = aq_f16(__ldg(bias + i));
  b = (form == AQ_FORM_OFFSET) ? raw * a : raw;
}

__device__ __forceinline__ void aq_affine(const AqMatrix &m, int row, int g, float &a, float &b) {
  aq_affine_raw(m.scales, m.bias, m.groups_per_row, m.form, row, g, a, b);
}

__device__ float aq_row_dot(const AqMatrix &m, int row, const int8_t *__restrict__ xq,
                            const float *__restrict__ xs, int lane) {
  const int full_blocks = m.cols >> 5;
  const uint8_t *codes = m.codes + static_cast<size_t>(row) * m.blocks_per_row * AQ_BLOCK_BYTES;
  float sum = 0.0f;
  for (int blk = lane; blk < full_blocks; blk += QD_WARP) {
    const uint4 packed = __ldg(reinterpret_cast<const uint4 *>(codes + static_cast<size_t>(blk) * AQ_BLOCK_BYTES));
    uint4 w_lo, w_hi;
    aq_unpack_word(packed.x, w_lo.x, w_lo.y);
    aq_unpack_word(packed.y, w_lo.z, w_lo.w);
    aq_unpack_word(packed.z, w_hi.x, w_hi.y);
    aq_unpack_word(packed.w, w_hi.z, w_hi.w);
    const int8_t *xb = xq + static_cast<size_t>(blk) * QD_BLOCK;
    const uint4 x_lo = *reinterpret_cast<const uint4 *>(xb);
    const uint4 x_hi = *reinterpret_cast<const uint4 *>(xb + 16);
    const int dot = qd_dot16(w_lo, x_lo) + qd_dot16(w_hi, x_hi);
    const int x_sum = aq_sum16(x_lo) + aq_sum16(x_hi);
    float a, b;
    aq_affine(m, row, aq_group_idx(blk, m.group, m.gshift), a, b);
    // Explicit FMA keeps rounding identical across single-row, tiled, and multi-segment kernels.
    sum = fmaf(__ldg(xs + blk), fmaf(a, static_cast<float>(dot), b * static_cast<float>(x_sum)),
               sum);
  }
  // Partial final block: one column per lane.
  const int rem = m.cols - (full_blocks << 5);
  if (rem > 0 && lane < rem) {
    const int col = (full_blocks << 5) + lane;
    const uint8_t byte = __ldg(codes + static_cast<size_t>(full_blocks) * AQ_BLOCK_BYTES + (lane >> 1));
    const int q = (lane & 1) ? (byte >> 4) : (byte & 0x0F);
    const float x = static_cast<float>(__ldg(xq + col));
    float a, b;
    aq_affine(m, row, col / m.group, a, b);
    sum = fmaf(__ldg(xs + full_blocks) * x, fmaf(static_cast<float>(q), a, b), sum);
  }
  return qd_warp_reduce_sum(sum);
}

__global__ void aq_matvec_kernel(const AqMatrix m, const int8_t *__restrict__ xq,
                                 const float *__restrict__ xs, float *__restrict__ dst,
                                 int tok0) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= m.rows) {
    return;
  }
  const int tok = tok0 + static_cast<int>(blockIdx.y);
  const size_t x_stride = static_cast<size_t>(m.blocks_per_row) * QD_BLOCK;
  const float acc = aq_row_dot(m, row, xq + tok * x_stride,
                               xs + static_cast<size_t>(tok) * m.blocks_per_row, threadIdx.x);
  if (threadIdx.x == 0) {
    dst[static_cast<size_t>(tok) * m.rows + row] = acc;
  }
}

// Register-tiled multi-token batch kernel: unpacks each 16-byte weight block
// and its group (a, b) once and evaluates up to TN tokens in registers, cutting
// global weight reads by TN during prefill and verify batches.
template <int TN>
__global__ void aq_matvec_tiled_kernel(const AqMatrix m, const int8_t *__restrict__ xq,
                                       const float *__restrict__ xs, float *__restrict__ dst,
                                       int n, int base_tok) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= m.rows) {
    return;
  }
  const int tok0 = base_tok + static_cast<int>(blockIdx.y) * TN;
  const int nt = (n - tok0) < TN ? (n - tok0) : TN;
  if (nt <= 0) {
    return;
  }
  const int lane = threadIdx.x;
  const int full_blocks = m.cols >> 5;
  const size_t x_stride = static_cast<size_t>(m.blocks_per_row) * QD_BLOCK;
  const uint8_t *codes = m.codes + static_cast<size_t>(row) * m.blocks_per_row * AQ_BLOCK_BYTES;
  float sum[TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    sum[t] = 0.0f;
  }

  for (int blk = lane; blk < full_blocks; blk += QD_WARP) {
    const uint4 packed =
        __ldg(reinterpret_cast<const uint4 *>(codes + static_cast<size_t>(blk) * AQ_BLOCK_BYTES));
    uint4 w_lo, w_hi;
    aq_unpack_word(packed.x, w_lo.x, w_lo.y);
    aq_unpack_word(packed.y, w_lo.z, w_lo.w);
    aq_unpack_word(packed.z, w_hi.x, w_hi.y);
    aq_unpack_word(packed.w, w_hi.z, w_hi.w);
    float a, b;
    aq_affine(m, row, aq_group_idx(blk, m.group, m.gshift), a, b);
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      if (t < nt) {
        const size_t tok = static_cast<size_t>(tok0 + t);
        const int8_t *xb = xq + tok * x_stride + static_cast<size_t>(blk) * QD_BLOCK;
        const uint4 x_lo = *reinterpret_cast<const uint4 *>(xb);
        const uint4 x_hi = *reinterpret_cast<const uint4 *>(xb + 16);
        const int dot = qd_dot16(w_lo, x_lo) + qd_dot16(w_hi, x_hi);
        const int x_sum = aq_sum16(x_lo) + aq_sum16(x_hi);
        const float xs_val = __ldg(xs + tok * m.blocks_per_row + blk);
        sum[t] = fmaf(xs_val, fmaf(a, static_cast<float>(dot), b * static_cast<float>(x_sum)),
                      sum[t]);
      }
    }
  }

  const int rem = m.cols - (full_blocks << 5);
  if (rem > 0 && lane < rem) {
    const int col = (full_blocks << 5) + lane;
    const uint8_t byte =
        __ldg(codes + static_cast<size_t>(full_blocks) * AQ_BLOCK_BYTES + (lane >> 1));
    const int q = (lane & 1) ? (byte >> 4) : (byte & 0x0F);
    float a, b;
    aq_affine(m, row, col / m.group, a, b);
    const float w = fmaf(static_cast<float>(q), a, b);
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      if (t < nt) {
        const size_t tok = static_cast<size_t>(tok0 + t);
        const float x = static_cast<float>(__ldg(xq + tok * x_stride + col));
        const float xs_val = __ldg(xs + tok * m.blocks_per_row + full_blocks);
        sum[t] = fmaf(xs_val * x, w, sum[t]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < TN; ++t) {
    if (t < nt) {
      const float acc = qd_warp_reduce_sum(sum[t]);
      if (lane == 0) {
        dst[static_cast<size_t>(tok0 + t) * m.rows + row] = acc;
      }
    }
  }
}

// Multi-segment decode kernel: fuses up to 6 `aq` projections sharing one
// quantized activation (such as Q+gate|K|V or FFN up|gate) into a single launch,
// sharing each loaded activation block and its `x_sum` across `ROWS` consecutive
// rows in registers.
template <int ROWS>
__global__ void aq_matvec_multi_kernel(const AqDecodeSegArray sa,
                                       const int8_t *__restrict__ xq,
                                       const float *__restrict__ xs) {
  const int lane = threadIdx.x;
  const int grow0 = (blockIdx.x * blockDim.y + threadIdx.y) * ROWS;
  if (grow0 >= sa.totalRows) {
    return;
  }
  MANTLE_PDL_WAIT();
  int seg = 0;
  int lrow = grow0;
  qd_seg_advance(sa, seg, lrow);

  const int full_blocks = sa.cols >> 5;
  const int rem = sa.cols - (full_blocks << 5);
  const size_t row_bytes = static_cast<size_t>(sa.blocksPerRow) * AQ_BLOCK_BYTES;

  if (ROWS > 1 && lrow + ROWS <= sa.seg[seg].rows) {
    const AqDecodeSeg &s = sa.seg[seg];
    float sum[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      sum[r] = 0.0f;
    }
    for (int blk = lane; blk < full_blocks; blk += QD_WARP) {
      const int8_t *xb = xq + static_cast<size_t>(blk) * QD_BLOCK;
      const uint4 x_lo = *reinterpret_cast<const uint4 *>(xb);
      const uint4 x_hi = *reinterpret_cast<const uint4 *>(xb + 16);
      const int x_sum = aq_sum16(x_lo) + aq_sum16(x_hi);
      const float x_sum_f = static_cast<float>(x_sum);
      const float xs_val = __ldg(xs + blk);
      const int g = aq_group_idx(blk, sa.group, sa.gshift);
      uint4 packed_v[ROWS];
      uint16_t sv[ROWS];
      uint16_t bv[ROWS];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const uint8_t *codes = s.codes + static_cast<size_t>(lrow + r) * row_bytes;
        packed_v[r] = __ldg(
            reinterpret_cast<const uint4 *>(codes + static_cast<size_t>(blk) * AQ_BLOCK_BYTES));
        const size_t si = static_cast<size_t>(lrow + r) * sa.groupsPerRow + g;
        sv[r] = __ldg(s.scales + si);
        bv[r] = __ldg(s.bias + si);
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        uint4 w_lo, w_hi;
        aq_unpack_word(packed_v[r].x, w_lo.x, w_lo.y);
        aq_unpack_word(packed_v[r].y, w_lo.z, w_lo.w);
        aq_unpack_word(packed_v[r].z, w_hi.x, w_hi.y);
        aq_unpack_word(packed_v[r].w, w_hi.z, w_hi.w);
        const int dot = qd_dot16(w_lo, x_lo) + qd_dot16(w_hi, x_hi);
        const float a = aq_f16(sv[r]);
        const float raw_b = aq_f16(bv[r]);
        const float b = (sa.form == AQ_FORM_OFFSET) ? raw_b * a : raw_b;
        sum[r] = fmaf(xs_val, fmaf(a, static_cast<float>(dot), b * x_sum_f), sum[r]);
      }
    }
    if (rem > 0 && lane < rem) {
      const int col = (full_blocks << 5) + lane;
      const float x = __ldg(xs + full_blocks) * static_cast<float>(__ldg(xq + col));
      const int g = col / sa.group;
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const uint8_t *codes = s.codes + static_cast<size_t>(lrow + r) * row_bytes;
        const uint8_t byte =
            __ldg(codes + static_cast<size_t>(full_blocks) * AQ_BLOCK_BYTES + (lane >> 1));
        const int q = (lane & 1) ? (byte >> 4) : (byte & 0x0F);
        float a, b;
        aq_affine_raw(s.scales, s.bias, sa.groupsPerRow, sa.form, lrow + r, g, a, b);
        sum[r] = fmaf(x, fmaf(static_cast<float>(q), a, b), sum[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float acc = qd_warp_reduce_sum(sum[r]);
      if (lane == 0) {
        qd_store_seg_row(s, lrow + r, acc);
      }
    }
    MANTLE_PDL_TRIGGER();
    return;
  }

  for (int r = 0; r < ROWS; ++r) {
    const int grow = grow0 + r;
    if (grow >= sa.totalRows) {
      break;
    }
    qd_seg_advance(sa, seg, lrow);
    const AqDecodeSeg &s = sa.seg[seg];
    const AqMatrix m{s.codes,      s.scales,        s.bias,   s.rows,
                     sa.cols,      sa.blocksPerRow, sa.groupsPerRow,
                     sa.group,     sa.gshift,       sa.form};
    const float acc = aq_row_dot(m, lrow, xq, xs, lane);
    if (lane == 0) {
      qd_store_seg_row(s, lrow, acc);
    }
    lrow++;
  }
  MANTLE_PDL_TRIGGER();
}

// Exact f32-activation matvec for `aq` weights (`Int8Decode::Exact` and
// single-row unquantized callers).
__global__ void aq_matvec_f32_kernel(const AqMatrix m, const float *__restrict__ x,
                                     float *__restrict__ dst) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= m.rows) {
    return;
  }
  const int lane = threadIdx.x;
  const int full_blocks = m.cols >> 5;
  const uint8_t *codes = m.codes + static_cast<size_t>(row) * m.blocks_per_row * AQ_BLOCK_BYTES;
  float sum = 0.0f;
  for (int b = 0; b < full_blocks; ++b) {
    const int col = (b << 5) + lane;
    const uint8_t byte =
        __ldg(codes + static_cast<size_t>(b) * AQ_BLOCK_BYTES + (lane >> 1));
    const int q = (lane & 1) ? (byte >> 4) : (byte & 0x0F);
    float a, bias;
    aq_affine(m, row, col / m.group, a, bias);
    sum = fmaf(fmaf(static_cast<float>(q), a, bias), __ldg(x + col), sum);
  }
  const int rem = m.cols - (full_blocks << 5);
  if (rem > 0 && lane < rem) {
    const int col = (full_blocks << 5) + lane;
    const uint8_t byte =
        __ldg(codes + static_cast<size_t>(full_blocks) * AQ_BLOCK_BYTES + (lane >> 1));
    const int q = (lane & 1) ? (byte >> 4) : (byte & 0x0F);
    float a, bias;
    aq_affine(m, row, col / m.group, a, bias);
    sum = fmaf(fmaf(static_cast<float>(q), a, bias), __ldg(x + col), sum);
  }
  const float acc = qd_warp_reduce_sum(sum);
  if (lane == 0) {
    dst[row] = acc;
  }
}

// Decodes one row of `aq` codes to f32 (embedding lookups).
__global__ void aq_decode_row_kernel(const AqMatrix m, int row, float *__restrict__ dst) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= m.cols) {
    return;
  }
  const uint8_t byte = __ldg(m.codes + static_cast<size_t>(row) * m.blocks_per_row * AQ_BLOCK_BYTES + (col >> 1));
  const int q = (col & 1) ? (byte >> 4) : (byte & 0x0F);
  float a, b;
  aq_affine(m, row, col / m.group, a, b);
  dst[col] = fmaf(static_cast<float>(q), a, b);
}

static bool aq_valid_shape(int cols, int blocks_per_row, int groups_per_row, int group, int form) {
  if (cols <= 0 || (form != AQ_FORM_OFFSET && form != AQ_FORM_MIN)) {
    return false;
  }
  if (group <= 0 || (group % QD_BLOCK) != 0) {
    return false;
  }
  if (blocks_per_row != (cols + QD_BLOCK - 1) / QD_BLOCK) {
    return false;
  }
  return groups_per_row == (cols + group - 1) / group;
}

static bool aq_valid(const AqMatrix &m) {
  if (!m.codes || !m.scales || !m.bias || m.rows <= 0) {
    return false;
  }
  return aq_valid_shape(m.cols, m.blocks_per_row, m.groups_per_row, m.group, m.form);
}

extern "C" int mantleCudaAqMatVecBatch(const uint8_t *codes, const uint16_t *scales,
                                       const uint16_t *bias, const int8_t *xq, const float *xs,
                                       float *dst, int rows, int n, int blocks_per_row,
                                       int groups_per_row, int cols, int group, int form,
                                       cudaStream_t stream) {
  const AqMatrix m{codes, scales, bias, rows, cols, blocks_per_row, groups_per_row, group,
                   aq_group_shift(group), form};
  if (!aq_valid(m) || !xq || !xs || !dst || n <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 block(QD_WARP, AQ_WARPS);
  const unsigned row_blocks = static_cast<unsigned>((rows + AQ_WARPS - 1) / AQ_WARPS);
  if (n == 1) {
    aq_matvec_kernel<<<dim3(row_blocks, 1u), block, 0, stream>>>(m, xq, xs, dst, 0);
    return static_cast<int>(cudaGetLastError());
  }
  const int max_tokens_per_launch = AQ_MAX_GRID_Y * AQ_TILE_TOKENS;
  for (int base_tok = 0; base_tok < n; base_tok += max_tokens_per_launch) {
    const int rem_tok = (n - base_tok) < max_tokens_per_launch ? (n - base_tok) : max_tokens_per_launch;
    const unsigned tile_blocks =
        static_cast<unsigned>((rem_tok + AQ_TILE_TOKENS - 1) / AQ_TILE_TOKENS);
    aq_matvec_tiled_kernel<AQ_TILE_TOKENS>
        <<<dim3(row_blocks, tile_blocks), block, 0, stream>>>(m, xq, xs, dst, n, base_tok);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
  }
  return static_cast<int>(cudaSuccess);
}

static int aq_sm_count() {
  static const int sms = []() {
    int dev = 0;
    int count = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        count > 0) {
      return count;
    }
    return 0;
  }();
  return sms;
}

template <int ROWS>
static int launch_aq_matvec_multi(const AqDecodeSegArray &sa, const int8_t *xq,
                                  const float *xs, cudaStream_t stream) {
  const dim3 block(QD_WARP, AQ_WARPS);
  const size_t rows_per_cta = static_cast<size_t>(AQ_WARPS) * ROWS;
  const unsigned grid = static_cast<unsigned>(
      (static_cast<size_t>(sa.totalRows) + rows_per_cta - 1) / rows_per_cta);
  return static_cast<int>(
      mantle_launch_pdl(stream, dim3(grid), block, 0, aq_matvec_multi_kernel<ROWS>, sa, xq, xs));
}

extern "C" int mantleCudaAqMatVecMultiSplit(
    const uint8_t *const *codes, const uint16_t *const *scales,
    const uint16_t *const *biases, float *const *ys, float *const *y2s,
    const int *rows, const int *split_head_dims, int n_segs,
    const int8_t *xq, const float *xs, int cols, int blocks_per_row,
    int groups_per_row, int group, int form, cudaStream_t stream) {
  if (n_segs < 1 || n_segs > QD_MAX_SEGS || !codes || !scales || !biases ||
      !ys || !rows || !xq || !xs ||
      !aq_valid_shape(cols, blocks_per_row, groups_per_row, group, form)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  AqDecodeSegArray sa{};
  sa.nSegs = n_segs;
  sa.cols = cols;
  sa.blocksPerRow = blocks_per_row;
  sa.groupsPerRow = groups_per_row;
  sa.group = group;
  sa.gshift = aq_group_shift(group);
  sa.form = form;
  size_t total = 0;
  for (int i = 0; i < n_segs; ++i) {
    float *y2 = y2s ? y2s[i] : nullptr;
    const int split_dim = split_head_dims ? split_head_dims[i] : 0;
    if (!codes[i] || !scales[i] || !biases[i] || !ys[i] || rows[i] <= 0) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((y2 != nullptr) != (split_dim > 0)) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    if (split_dim > 0 && (rows[i] % (2 * split_dim)) != 0) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    sa.seg[i] = AqDecodeSeg{codes[i], scales[i], biases[i], ys[i], y2, rows[i], split_dim};
    total += static_cast<size_t>(rows[i]);
  }
  if (total == 0 || total > 0x7fffffffu) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  sa.totalRows = static_cast<int>(total);
  const int sm_count = aq_sm_count();
  const size_t k_hi = (sm_count > 0) ? (static_cast<size_t>(sm_count) * 32) : 1024;
  const size_t k_mid = (sm_count > 0) ? (static_cast<size_t>(sm_count) * 16) : 512;
  if (total >= k_hi) {
    return launch_aq_matvec_multi<4>(sa, xq, xs, stream);
  }
  if (total >= k_mid) {
    return launch_aq_matvec_multi<2>(sa, xq, xs, stream);
  }
  return launch_aq_matvec_multi<1>(sa, xq, xs, stream);
}

extern "C" int mantleCudaAqMatVecF32(const uint8_t *codes, const uint16_t *scales,
                                     const uint16_t *bias, const float *x, float *dst,
                                     int rows, int blocks_per_row, int groups_per_row,
                                     int cols, int group, int form,
                                     cudaStream_t stream) {
  const AqMatrix m{codes, scales, bias, rows, cols, blocks_per_row, groups_per_row, group,
                   aq_group_shift(group), form};
  if (!aq_valid(m) || !x || !dst) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 block(QD_WARP, AQ_WARPS);
  const unsigned row_blocks = static_cast<unsigned>((rows + AQ_WARPS - 1) / AQ_WARPS);
  aq_matvec_f32_kernel<<<dim3(row_blocks, 1u), block, 0, stream>>>(m, x, dst);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mantleCudaAqDecodeRow(const uint8_t *codes, const uint16_t *scales,
                                     const uint16_t *bias, float *dst, int rows, int row,
                                     int blocks_per_row, int groups_per_row, int cols, int group,
                                     int form, cudaStream_t stream) {
  const AqMatrix m{codes, scales, bias, rows, cols, blocks_per_row, groups_per_row, group,
                   aq_group_shift(group), form};
  if (!aq_valid(m) || !dst || row < 0 || row >= rows) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int threads = 256;
  aq_decode_row_kernel<<<(cols + threads - 1) / threads, threads, 0, stream>>>(m, row, dst);
  return static_cast<int>(cudaGetLastError());
}
