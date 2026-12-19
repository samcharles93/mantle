#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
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
  int form;
};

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

__device__ __forceinline__ void aq_affine(const AqMatrix &m, int row, int g, float &a, float &b) {
  const size_t i = static_cast<size_t>(row) * m.groups_per_row + g;
  a = aq_f16(__ldg(m.scales + i));
  const float raw = aq_f16(__ldg(m.bias + i));
  b = (m.form == AQ_FORM_OFFSET) ? raw * a : raw;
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
    aq_affine(m, row, (blk << 5) / m.group, a, b);
    sum = fmaf(__ldg(xs + blk), a * static_cast<float>(dot) + b * static_cast<float>(x_sum), sum);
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

static bool aq_valid(const AqMatrix &m) {
  if (!m.codes || !m.scales || !m.bias || m.rows <= 0 || m.cols <= 0) {
    return false;
  }
  if (m.form != AQ_FORM_OFFSET && m.form != AQ_FORM_MIN) {
    return false;
  }
  if (m.group <= 0 || (m.group % QD_BLOCK) != 0) {
    return false;
  }
  if (m.blocks_per_row != (m.cols + QD_BLOCK - 1) / QD_BLOCK) {
    return false;
  }
  return m.groups_per_row == (m.cols + m.group - 1) / m.group;
}

extern "C" int mantleCudaAqMatVecBatch(const uint8_t *codes, const uint16_t *scales,
                                       const uint16_t *bias, const int8_t *xq, const float *xs,
                                       float *dst, int rows, int n, int blocks_per_row,
                                       int groups_per_row, int cols, int group, int form,
                                       cudaStream_t stream) {
  const AqMatrix m{codes, scales, bias, rows, cols, blocks_per_row, groups_per_row, group, form};
  if (!aq_valid(m) || !xq || !xs || !dst || n <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 block(QD_WARP, AQ_WARPS);
  const unsigned row_blocks = static_cast<unsigned>((rows + AQ_WARPS - 1) / AQ_WARPS);
  for (int tok0 = 0; tok0 < n; tok0 += AQ_MAX_GRID_Y) {
    const int chunk = (n - tok0) < AQ_MAX_GRID_Y ? (n - tok0) : AQ_MAX_GRID_Y;
    aq_matvec_kernel<<<dim3(row_blocks, static_cast<unsigned>(chunk)), block, 0, stream>>>(
        m, xq, xs, dst, tok0);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
  }
  return static_cast<int>(cudaSuccess);
}

extern "C" int mantleCudaAqDecodeRow(const uint8_t *codes, const uint16_t *scales,
                                     const uint16_t *bias, float *dst, int rows, int row,
                                     int blocks_per_row, int groups_per_row, int cols, int group,
                                     int form, cudaStream_t stream) {
  const AqMatrix m{codes, scales, bias, rows, cols, blocks_per_row, groups_per_row, group, form};
  if (!aq_valid(m) || !dst || row < 0 || row >= rows) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int threads = 256;
  aq_decode_row_kernel<<<(cols + threads - 1) / threads, threads, 0, stream>>>(m, row, dst);
  return static_cast<int>(cudaGetLastError());
}
