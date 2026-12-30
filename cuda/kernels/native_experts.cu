#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "mma_utils.h"
#include "pdl.h"

// Native NVFP4, MXFP4, and MXFP8 matvec kernels: y[row] = dot(W[row, ..], x[..])
//
// Reads the packed weights and block scales directly from device memory in
// registers, with no intermediate BF16/F16/F32 expansion.

#define NE_WARP 32
#define NE_WARPS_PER_BLOCK 8
#define NE_MOE_TILE_M 8

__device__ __forceinline__ float ne_warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = NE_WARP / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

// High bytes of IEEE-754 binary16 magnitudes {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
// Every E2M1 value has low byte 0x00 in binary16, and sign sits in bit 15.
static constexpr uint32_t NE_E2M1_FP16_HI_LO = 0x3E3C3800u;
static constexpr uint32_t NE_E2M1_FP16_HI_HI = 0x46444240u;

__device__ __forceinline__ float ne_decode_e2m1(uint32_t code) {
  uint32_t hi = __byte_perm(NE_E2M1_FP16_HI_LO, NE_E2M1_FP16_HI_HI, ((code & 7u) << 4) | 0x4404u);
  uint16_t hbits = static_cast<uint16_t>(hi | ((code & 8u) << 12));
  return __half2float(*reinterpret_cast<const __half *>(&hbits));
}

__device__ __forceinline__ void ne_decode_u32_4(uint32_t p16, float &w0, float &w1, float &w2, float &w3) {
  uint32_t hi4 = __byte_perm(NE_E2M1_FP16_HI_LO, NE_E2M1_FP16_HI_HI, p16 & 0x7777u);
  uint32_t h01 = __byte_perm(hi4, 0u, 0x1404u) | ((p16 & 0x0008u) << 12) | ((p16 & 0x0080u) << 24);
  uint32_t h23 = __byte_perm(hi4, 0u, 0x3424u) | ((p16 & 0x0800u) << 4) | ((p16 & 0x8000u) << 16);
  float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&h01));
  float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&h23));
  w0 = f01.x;
  w1 = f01.y;
  w2 = f23.x;
  w3 = f23.y;
}

__device__ __forceinline__ float ne_decode_e4m3(uint8_t bits) {
  uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
  uint32_t abs = bits & 0x7Fu;
  if (abs < 8u) {
    return __uint_as_float(__float_as_uint(static_cast<float>(abs) * (1.0f / 512.0f)) | sign);
  }
  if (abs == 0x7Fu) {
    return __uint_as_float(0x7FC00000u | sign);
  }
  return __uint_as_float(sign | ((abs << 20) + (120u << 23)));
}

__device__ __forceinline__ float ne_decode_e8m0(uint8_t bits) {
  if (bits == 0u) {
    return __uint_as_float(1u << 22);
  }
  return __uint_as_float(static_cast<uint32_t>(bits) << 23);
}

__device__ __forceinline__ void ne_decode_u32_8(uint32_t packed4, float w[8]) {
  ne_decode_u32_4(packed4, w[0], w[1], w[2], w[3]);
  ne_decode_u32_4(packed4 >> 16, w[4], w[5], w[6], w[7]);
}

__device__ __forceinline__ float ne_dot_w8(const float w[8], const float4 x0, const float4 x1) {
  float acc = fmaf(w[0], x0.x, w[1] * x0.y);
  acc += fmaf(w[2], x0.z, w[3] * x0.w);
  acc += fmaf(w[4], x1.x, w[5] * x1.y);
  acc += fmaf(w[6], x1.z, w[7] * x1.w);
  return acc;
}

__device__ __forceinline__ float ne_dot_u32_8(uint32_t packed4, const float4 x0, const float4 x1) {
  float w[8];
  ne_decode_u32_8(packed4, w);
  return ne_dot_w8(w, x0, x1);
}

template <bool kMxFp4, int kRows>
__device__ __forceinline__ void ne_fp4_rows_dot(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    float factor,
    const float *__restrict__ x,
    int row0,
    int rows,
    int cols,
    int lane,
    float sum[kRows]) {
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    sum[r] = 0.0f;
  }
  constexpr int kBlockCols = kMxFp4 ? 32 : 16;
  int blocks_per_row = cols / kBlockCols;
  int packed_cols = cols / 2;
  const uint8_t *cbase = codes + static_cast<size_t>(row0) * packed_cols;
  const uint8_t *sbase = scales + static_cast<size_t>(row0) * blocks_per_row;
  const int active = min(kRows, rows - row0);

  for (int b = lane; b < blocks_per_row; b += NE_WARP) {
    const float4 *xp = reinterpret_cast<const float4 *>(x + static_cast<size_t>(b) * kBlockCols);
    const float4 x0 = __ldg(xp);
    const float4 x1 = __ldg(xp + 1);
    const float4 x2 = __ldg(xp + 2);
    const float4 x3 = __ldg(xp + 3);
    float4 x4{};
    float4 x5{};
    float4 x6{};
    float4 x7{};
    if constexpr (kMxFp4) {
      x4 = __ldg(xp + 4);
      x5 = __ldg(xp + 5);
      x6 = __ldg(xp + 6);
      x7 = __ldg(xp + 7);
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r >= active) {
        break;
      }
      const uint8_t *crow = cbase + static_cast<size_t>(r) * packed_cols;
      uint8_t sraw = __ldg(sbase + static_cast<size_t>(r) * blocks_per_row + b);
      float dot;
      float scale;
      if constexpr (kMxFp4) {
        const uint4 packed16 = __ldg(reinterpret_cast<const uint4 *>(crow) + b);
        dot = ne_dot_u32_8(packed16.x, x0, x1);
        dot += ne_dot_u32_8(packed16.y, x2, x3);
        dot += ne_dot_u32_8(packed16.z, x4, x5);
        dot += ne_dot_u32_8(packed16.w, x6, x7);
        scale = ne_decode_e8m0(sraw);
      } else {
        const uint2 packed8 = __ldg(reinterpret_cast<const uint2 *>(crow) + b);
        dot = ne_dot_u32_8(packed8.x, x0, x1);
        dot += ne_dot_u32_8(packed8.y, x2, x3);
        scale = ne_decode_e4m3(sraw) * factor;
      }
      sum[r] = fmaf(scale, dot, sum[r]);
    }
  }
}

template <bool kMxFp4>
__device__ __forceinline__ float ne_fp4_row_dot(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    float factor,
    const float *__restrict__ x,
    int row,
    int cols,
    int lane) {
  float sum[1];
  ne_fp4_rows_dot<kMxFp4, 1>(codes, scales, factor, x, row, row + 1, cols, lane, sum);
  return ne_warp_reduce_sum(sum[0]);
}

template <bool kMxFp4, int TILE_M>
__device__ __forceinline__ void ne_fp4_row_dot_tile(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    float factor,
    const float *__restrict__ x,
    const size_t *sXOff,
    int m,
    int row,
    int cols,
    int lane,
    float sum[TILE_M]) {
#pragma unroll
  for (int j = 0; j < TILE_M; ++j) {
    sum[j] = 0.0f;
  }
  constexpr int kBlockCols = kMxFp4 ? 32 : 16;
  int blocks_per_row = cols / kBlockCols;
  int packed_cols = cols / 2;
  const uint8_t *crow = codes + static_cast<size_t>(row) * packed_cols;
  const uint8_t *srow = scales + static_cast<size_t>(row) * blocks_per_row;

  for (int b = lane; b < blocks_per_row; b += NE_WARP) {
    float w0[8];
    float w1[8];
    float w2[8];
    float w3[8];
    float scale;
    uint8_t sraw = __ldg(srow + b);
    if constexpr (kMxFp4) {
      const uint4 packed16 = __ldg(reinterpret_cast<const uint4 *>(crow) + b);
      ne_decode_u32_8(packed16.x, w0);
      ne_decode_u32_8(packed16.y, w1);
      ne_decode_u32_8(packed16.z, w2);
      ne_decode_u32_8(packed16.w, w3);
      scale = ne_decode_e8m0(sraw);
    } else {
      const uint2 packed8 = reinterpret_cast<const uint2 *>(crow)[b];
      ne_decode_u32_8(packed8.x, w0);
      ne_decode_u32_8(packed8.y, w1);
      scale = ne_decode_e4m3(sraw) * factor;
    }
    const size_t col_off = static_cast<size_t>(b) * kBlockCols;
    if (m == TILE_M) {
#pragma unroll
      for (int j = 0; j < TILE_M; ++j) {
        const float4 *xp = reinterpret_cast<const float4 *>(x + sXOff[j] + col_off);
        float dot = ne_dot_w8(w0, __ldg(xp), __ldg(xp + 1));
        dot += ne_dot_w8(w1, __ldg(xp + 2), __ldg(xp + 3));
        if constexpr (kMxFp4) {
          dot += ne_dot_w8(w2, __ldg(xp + 4), __ldg(xp + 5));
          dot += ne_dot_w8(w3, __ldg(xp + 6), __ldg(xp + 7));
        }
        sum[j] = fmaf(scale, dot, sum[j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < TILE_M; ++j) {
        if (j >= m) {
          break;
        }
        const float4 *xp = reinterpret_cast<const float4 *>(x + sXOff[j] + col_off);
        float dot = ne_dot_w8(w0, __ldg(xp), __ldg(xp + 1));
        dot += ne_dot_w8(w1, __ldg(xp + 2), __ldg(xp + 3));
        if constexpr (kMxFp4) {
          dot += ne_dot_w8(w2, __ldg(xp + 4), __ldg(xp + 5));
          dot += ne_dot_w8(w3, __ldg(xp + 6), __ldg(xp + 7));
        }
        sum[j] = fmaf(scale, dot, sum[j]);
      }
    }
  }
}

template <int kRows>
__device__ __forceinline__ void ne_mxfp8_rows_dot(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ x,
    int row0,
    int rows,
    int cols,
    int lane,
    float sum[kRows]) {
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    sum[r] = 0.0f;
  }
  int blocks_per_row = cols / 32;
  const uint8_t *cbase = codes + static_cast<size_t>(row0) * cols;
  const uint8_t *sbase = scales + static_cast<size_t>(row0) * blocks_per_row;

  for (int b = 0; b < blocks_per_row; ++b) {
    int col = b * 32 + lane;
    float xv = __ldg(x + col);
    uint8_t cv[kRows];
    uint8_t sv[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (row0 + r < rows) {
        cv[r] = __ldg(cbase + static_cast<size_t>(r) * cols + col);
        sv[r] = __ldg(sbase + static_cast<size_t>(r) * blocks_per_row + b);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (row0 + r >= rows) {
        break;
      }
      float w = ne_decode_e4m3(cv[r]);
      float scale = ne_decode_e8m0(sv[r]);
      sum[r] = fmaf(w * scale, xv, sum[r]);
    }
  }
}

__device__ __forceinline__ float ne_mxfp8_row_dot(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ x,
    int row,
    int cols,
    int lane) {
  float sum[1];
  ne_mxfp8_rows_dot<1>(codes, scales, x, row, row + 1, cols, lane, sum);
  return ne_warp_reduce_sum(sum[0]);
}

template <int TILE_M>
__device__ __forceinline__ void ne_mxfp8_row_dot_tile(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ x,
    const size_t *sXOff,
    int m,
    int row,
    int cols,
    int lane,
    float sum[TILE_M]) {
#pragma unroll
  for (int j = 0; j < TILE_M; ++j) {
    sum[j] = 0.0f;
  }
  int blocks_per_row = cols / 32;
  const uint8_t *crow = codes + static_cast<size_t>(row) * cols;
  const uint8_t *srow = scales + static_cast<size_t>(row) * blocks_per_row;

  for (int b = 0; b < blocks_per_row; ++b) {
    int col = b * 32 + lane;
    float ws = ne_decode_e4m3(__ldg(crow + col)) * ne_decode_e8m0(__ldg(srow + b));
    if (m == TILE_M) {
#pragma unroll
      for (int j = 0; j < TILE_M; ++j) {
        sum[j] = fmaf(ws, __ldg(x + sXOff[j] + col), sum[j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < TILE_M; ++j) {
        if (j >= m) {
          break;
        }
        sum[j] = fmaf(ws, __ldg(x + sXOff[j] + col), sum[j]);
      }
    }
  }
}

struct Nvfp4Format {
  static constexpr int kBlockCols = 16;
  static constexpr int kStrideAlign = 4;
  static constexpr bool kHasFactors = true;

  static __device__ __forceinline__ size_t packed_cols(int cols) {
    return static_cast<size_t>(cols / 2);
  }

  static __device__ __forceinline__ float row_dot(
      const uint8_t *codes,
      const uint8_t *scales,
      float factor,
      const float *x,
      int row,
      int cols,
      int lane) {
    return ne_fp4_row_dot<false>(codes, scales, factor, x, row, cols, lane);
  }

  template <int kRows>
  static __device__ __forceinline__ void rows_dot(
      const uint8_t *codes,
      const uint8_t *scales,
      float factor,
      const float *x,
      int row0,
      int rows,
      int cols,
      int lane,
      float sum[kRows]) {
    ne_fp4_rows_dot<false, kRows>(codes, scales, factor, x, row0, rows, cols, lane, sum);
  }

  template <int TILE_M>
  static __device__ __forceinline__ void row_dot_tile(
      const uint8_t *codes,
      const uint8_t *scales,
      float factor,
      const float *x,
      const size_t *sXOff,
      int m,
      int row,
      int cols,
      int lane,
      float sum[TILE_M]) {
    ne_fp4_row_dot_tile<false, TILE_M>(codes, scales, factor, x, sXOff, m, row, cols, lane, sum);
  }
};

struct Mxfp4Format {
  static constexpr int kBlockCols = 32;
  static constexpr int kStrideAlign = 4;
  static constexpr bool kHasFactors = false;

  static __device__ __forceinline__ size_t packed_cols(int cols) {
    return static_cast<size_t>(cols / 2);
  }

  static __device__ __forceinline__ float row_dot(
      const uint8_t *codes,
      const uint8_t *scales,
      float /*factor*/,
      const float *x,
      int row,
      int cols,
      int lane) {
    return ne_fp4_row_dot<true>(codes, scales, 1.0f, x, row, cols, lane);
  }

  template <int kRows>
  static __device__ __forceinline__ void rows_dot(
      const uint8_t *codes,
      const uint8_t *scales,
      float /*factor*/,
      const float *x,
      int row0,
      int rows,
      int cols,
      int lane,
      float sum[kRows]) {
    ne_fp4_rows_dot<true, kRows>(codes, scales, 1.0f, x, row0, rows, cols, lane, sum);
  }

  template <int TILE_M>
  static __device__ __forceinline__ void row_dot_tile(
      const uint8_t *codes,
      const uint8_t *scales,
      float /*factor*/,
      const float *x,
      const size_t *sXOff,
      int m,
      int row,
      int cols,
      int lane,
      float sum[TILE_M]) {
    ne_fp4_row_dot_tile<true, TILE_M>(codes, scales, 1.0f, x, sXOff, m, row, cols, lane, sum);
  }
};

struct Mxfp8Format {
  static constexpr int kBlockCols = 32;
  static constexpr int kStrideAlign = 1;
  static constexpr bool kHasFactors = false;

  static __device__ __forceinline__ size_t packed_cols(int cols) {
    return static_cast<size_t>(cols);
  }

  static __device__ __forceinline__ float row_dot(
      const uint8_t *codes,
      const uint8_t *scales,
      float /*factor*/,
      const float *x,
      int row,
      int cols,
      int lane) {
    return ne_mxfp8_row_dot(codes, scales, x, row, cols, lane);
  }

  template <int kRows>
  static __device__ __forceinline__ void rows_dot(
      const uint8_t *codes,
      const uint8_t *scales,
      float /*factor*/,
      const float *x,
      int row0,
      int rows,
      int cols,
      int lane,
      float sum[kRows]) {
    ne_mxfp8_rows_dot<kRows>(codes, scales, x, row0, rows, cols, lane, sum);
  }

  template <int TILE_M>
  static __device__ __forceinline__ void row_dot_tile(
      const uint8_t *codes,
      const uint8_t *scales,
      float /*factor*/,
      const float *x,
      const size_t *sXOff,
      int m,
      int row,
      int cols,
      int lane,
      float sum[TILE_M]) {
    ne_mxfp8_row_dot_tile<TILE_M>(codes, scales, x, sXOff, m, row, cols, lane, sum);
  }
};

template <typename Fmt>
__global__ void native_matvec_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    float factor,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows,
    int cols) {
  int warp_id = threadIdx.x / NE_WARP;
  int lane = threadIdx.x & (NE_WARP - 1);
  int row = static_cast<int>(blockIdx.x) * NE_WARPS_PER_BLOCK + warp_id;
  if (row >= rows) {
    return;
  }
  float sum = Fmt::row_dot(codes, scales, factor, x, row, cols, lane);
  if (lane == 0) {
    y[row] = sum;
  }
}

template <typename Fmt>
__device__ __forceinline__ bool ne_routed_slot_weights(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    int num_experts,
    int slot,
    int rows,
    int cols,
    const uint8_t *&ecodes,
    const uint8_t *&escales,
    float &factor) {
  float w = __ldg(weights + slot);
  int expert = __ldg(indices + slot);
  if (w == 0.0f || expert < 0 || expert >= num_experts) {
    return false;
  }
  size_t codes_per_expert = static_cast<size_t>(rows) * Fmt::packed_cols(cols);
  size_t scales_per_expert =
      static_cast<size_t>(rows) * static_cast<size_t>(cols / Fmt::kBlockCols);
  ecodes = codes + static_cast<size_t>(expert) * codes_per_expert;
  escales = scales + static_cast<size_t>(expert) * scales_per_expert;
  factor = (Fmt::kHasFactors && factors != nullptr) ? __ldg(factors + expert) : 1.0f;
  return true;
}

__device__ __forceinline__ float ne_softcap(float x, float cap) {
  return cap * tanhf(x / cap);
}

__device__ __forceinline__ float ne_swiglu_value(
    float g, float u, int mode, float gate_cap, float up_cap) {
  float sig = 1.0f / (1.0f + expf(-g));
  if (mode == 0) {
    return sig * g * u;
  }
  return ne_softcap(g, gate_cap) * sig * ne_softcap(u, up_cap);
}

// 3D-grid routed matvec: blockIdx.x tiles output rows, blockIdx.y indexes the
// selected slot in [0, top_k), and blockIdx.z indexes the token in [0, n_tokens).
// Reads `indices[slot]` and `weights[slot]` from device memory so all tokens
// and top-k experts run in parallel without a host sync.
// Processes `kRows` consecutive rows per warp to reuse `x` loads in registers.
template <typename Fmt, int kRows>
__global__ void native_routed_matvec_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ factors,
    const int *__restrict__ indices,
    const float *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    int num_experts,
    int top_k,
    int rows,
    int cols,
    int x_stride) {
  int tok = static_cast<int>(blockIdx.z);
  int slot_in_tok = static_cast<int>(blockIdx.y);
  int slot = tok * top_k + slot_in_tok;
  int warp_id = threadIdx.x / NE_WARP;
  int lane = threadIdx.x & (NE_WARP - 1);
  int row0 = (static_cast<int>(blockIdx.x) * NE_WARPS_PER_BLOCK + warp_id) * kRows;
  if (row0 >= rows) {
    return;
  }
  const uint8_t *ecodes = nullptr;
  const uint8_t *escales = nullptr;
  float factor = 1.0f;
  if (!ne_routed_slot_weights<Fmt>(
          codes, scales, factors, indices, weights, num_experts, slot, rows, cols, ecodes, escales,
          factor)) {
    return;
  }
  const float *x_slot = (x_stride == 0)
      ? (x + static_cast<size_t>(tok) * static_cast<size_t>(cols))
      : (x + static_cast<size_t>(slot) * static_cast<size_t>(x_stride));

  float sum[kRows];
  Fmt::template rows_dot<kRows>(ecodes, escales, factor, x_slot, row0, rows, cols, lane, sum);
  size_t y_base = static_cast<size_t>(slot) * static_cast<size_t>(rows) + static_cast<size_t>(row0);
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float total = ne_warp_reduce_sum(sum[r]);
    if (lane == 0 && row0 + r < rows) {
      y[y_base + static_cast<size_t>(r)] = total;
    }
  }
}

// Fused gate_up + SwiGLU activation directly into `act_out`
// (`layout == 0`: halves `[gate, up]`, `layout == 1`: interleaved `(g, u)` pairs).
template <typename Fmt, int kPairs>
__global__ void native_routed_gate_up_act_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ factors,
    const int *__restrict__ indices,
    const float *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ act_out,
    int num_experts,
    int top_k,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap) {
  int tok = static_cast<int>(blockIdx.z);
  int slot_in_tok = static_cast<int>(blockIdx.y);
  int slot = tok * top_k + slot_in_tok;
  int warp_id = threadIdx.x / NE_WARP;
  int lane = threadIdx.x & (NE_WARP - 1);
  int pair0 = (static_cast<int>(blockIdx.x) * NE_WARPS_PER_BLOCK + warp_id) * kPairs;
  if (pair0 >= width) {
    return;
  }
  MANTLE_PDL_WAIT();
  int rows = 2 * width;
  const uint8_t *ecodes = nullptr;
  const uint8_t *escales = nullptr;
  float factor = 1.0f;
  if (!ne_routed_slot_weights<Fmt>(
          codes, scales, factors, indices, weights, num_experts, slot, rows, cols, ecodes, escales,
          factor)) {
    return;
  }
  const float *x_tok = x + static_cast<size_t>(tok) * static_cast<size_t>(cols);

  float sum[2 * kPairs];
  if (layout == 1) {
    Fmt::template rows_dot<2 * kPairs>(
        ecodes, escales, factor, x_tok, 2 * pair0, rows, cols, lane, sum);
  } else {
    Fmt::template rows_dot<kPairs>(
        ecodes, escales, factor, x_tok, pair0, width, cols, lane, sum);
    Fmt::template rows_dot<kPairs>(
        ecodes, escales, factor, x_tok, width + pair0, rows, cols, lane, sum + kPairs);
  }
  size_t out_base =
      static_cast<size_t>(slot) * static_cast<size_t>(width) + static_cast<size_t>(pair0);
#pragma unroll
  for (int p = 0; p < kPairs; ++p) {
    const int g_idx = (layout == 1) ? (2 * p) : p;
    const int u_idx = (layout == 1) ? (2 * p + 1) : (kPairs + p);
    float g = ne_warp_reduce_sum(sum[g_idx]);
    float u = ne_warp_reduce_sum(sum[u_idx]);
    if (lane == 0 && pair0 + p < width) {
      act_out[out_base + static_cast<size_t>(p)] =
          ne_swiglu_value(g, u, mode, gate_cap, up_cap);
    }
  }
  MANTLE_PDL_TRIGGER();
}

template <typename Fmt>
static int launch_native_matvec(
    const uint8_t *codes,
    const uint8_t *scales,
    float factor,
    const float *x,
    float *y,
    int rows,
    int cols,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) {
    return 0;
  }
  if (cols % Fmt::kBlockCols != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unsigned grid = static_cast<unsigned>(
      (static_cast<size_t>(rows) + NE_WARPS_PER_BLOCK - 1) / NE_WARPS_PER_BLOCK);
  int block = NE_WARP * NE_WARPS_PER_BLOCK;
  native_matvec_f32_kernel<Fmt><<<grid, block, 0, stream>>>(
      codes, scales, factor, x, y, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

template <typename Fmt, int kPairs>
static int launch_routed_gate_up_act_variant(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *act_out,
    int num_experts,
    int n_tokens,
    int top_k,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  constexpr int ppb = NE_WARPS_PER_BLOCK * kPairs;
  unsigned pair_blocks = static_cast<unsigned>((static_cast<size_t>(width) + ppb - 1) / ppb);
  dim3 grid(pair_blocks, static_cast<unsigned>(top_k), static_cast<unsigned>(n_tokens));
  int block = NE_WARP * NE_WARPS_PER_BLOCK;
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, block, 0, native_routed_gate_up_act_f32_kernel<Fmt, kPairs>,
      codes, scales, factors, indices, weights, x, act_out, num_experts, top_k, width, cols,
      layout, mode, gate_cap, up_cap));
}

template <typename Fmt>
static int launch_native_routed_gate_up_act(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *act_out,
    int num_experts,
    int n_tokens,
    int top_k,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  if (n_tokens <= 0 || width <= 0 || cols <= 0 || top_k <= 0) {
    return 0;
  }
  if (num_experts <= 0 || cols % Fmt::kBlockCols != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (n_tokens > 1 && cols % Fmt::kStrideAlign != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if ((layout != 0 && layout != 1) || (mode != 0 && mode != 1)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (mode == 1 && (!(gate_cap > 0.0f) || !(up_cap > 0.0f))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (codes == nullptr || scales == nullptr || indices == nullptr || weights == nullptr ||
      x == nullptr || act_out == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  return launch_routed_gate_up_act_variant<Fmt, 1>(
      codes, scales, factors, indices, weights, x, act_out, num_experts, n_tokens, top_k, width,
      cols, layout, mode, gate_cap, up_cap, stream);
}

extern "C" int mantleCudaNvfp4RoutedGateUpActF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *act_out,
    int num_experts,
    int n_tokens,
    int top_k,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  return launch_native_routed_gate_up_act<Nvfp4Format>(
      codes, scales, factors, indices, weights, x, act_out, num_experts, n_tokens, top_k, width,
      cols, layout, mode, gate_cap, up_cap, stream);
}

extern "C" int mantleCudaMxfp8RoutedGateUpActF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *indices,
    const float *weights,
    const float *x,
    float *act_out,
    int num_experts,
    int n_tokens,
    int top_k,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  return launch_native_routed_gate_up_act<Mxfp8Format>(
      codes, scales, nullptr, indices, weights, x, act_out, num_experts, n_tokens, top_k, width,
      cols, layout, mode, gate_cap, up_cap, stream);
}

template <typename Fmt>
static int launch_native_routed_matvec(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *y,
    int num_experts,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  if (n_tokens <= 0 || rows <= 0 || cols <= 0 || top_k <= 0) {
    return 0;
  }
  if (num_experts <= 0 || cols % Fmt::kBlockCols != 0 || x_stride < 0 ||
      x_stride % Fmt::kStrideAlign != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (codes == nullptr || scales == nullptr || indices == nullptr || weights == nullptr ||
      x == nullptr || y == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  int block = NE_WARP * NE_WARPS_PER_BLOCK;
  if (rows >= 512) {
    constexpr int kRows = 2;
    int rpb = NE_WARPS_PER_BLOCK * kRows;
    unsigned row_blocks =
        static_cast<unsigned>((static_cast<size_t>(rows) + rpb - 1) / rpb);
    dim3 grid(row_blocks, static_cast<unsigned>(top_k), static_cast<unsigned>(n_tokens));
    native_routed_matvec_f32_kernel<Fmt, kRows><<<grid, block, 0, stream>>>(
        codes, scales, factors, indices, weights, x, y, num_experts, top_k, rows, cols, x_stride);
  } else {
    unsigned row_blocks = static_cast<unsigned>(
        (static_cast<size_t>(rows) + NE_WARPS_PER_BLOCK - 1) / NE_WARPS_PER_BLOCK);
    dim3 grid(row_blocks, static_cast<unsigned>(top_k), static_cast<unsigned>(n_tokens));
    native_routed_matvec_f32_kernel<Fmt, 1><<<grid, block, 0, stream>>>(
        codes, scales, factors, indices, weights, x, y, num_experts, top_k, rows, cols, x_stride);
  }
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mantleCudaNvfp4MatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    float factor,
    const float *x,
    float *y,
    int rows,
    int cols,
    cudaStream_t stream) {
  return launch_native_matvec<Nvfp4Format>(codes, scales, factor, x, y, rows, cols, stream);
}

extern "C" int mantleCudaMxfp8MatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *x,
    float *y,
    int rows,
    int cols,
    cudaStream_t stream) {
  return launch_native_matvec<Mxfp8Format>(codes, scales, 1.0f, x, y, rows, cols, stream);
}

extern "C" int mantleCudaMxfp4MatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *x,
    float *y,
    int rows,
    int cols,
    cudaStream_t stream) {
  return launch_native_matvec<Mxfp4Format>(codes, scales, 1.0f, x, y, rows, cols, stream);
}

extern "C" int mantleCudaNvfp4RoutedMatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *y,
    int num_experts,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_matvec<Nvfp4Format>(
      codes, scales, factors, indices, weights, x, y, num_experts, 1, top_k, rows, cols, x_stride,
      stream);
}

extern "C" int mantleCudaMxfp8RoutedMatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *indices,
    const float *weights,
    const float *x,
    float *y,
    int num_experts,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_matvec<Mxfp8Format>(
      codes, scales, nullptr, indices, weights, x, y, num_experts, 1, top_k, rows, cols, x_stride,
      stream);
}

extern "C" int mantleCudaNvfp4RoutedMatVecBatchF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *y,
    int num_experts,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_matvec<Nvfp4Format>(
      codes, scales, factors, indices, weights, x, y, num_experts, n_tokens, top_k, rows, cols,
      x_stride, stream);
}

extern "C" int mantleCudaMxfp8RoutedMatVecBatchF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *indices,
    const float *weights,
    const float *x,
    float *y,
    int num_experts,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_matvec<Mxfp8Format>(
      codes, scales, nullptr, indices, weights, x, y, num_experts, n_tokens, top_k, rows, cols,
      x_stride, stream);
}

template <typename Fmt, int kRows, int kSlotWarps>
__global__ void native_routed_down_accum_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ factors,
    const int *__restrict__ indices,
    const float *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ out,
    int accumulate,
    int num_experts,
    int top_k,
    int rows,
    int cols,
    int x_stride) {
  int warp_id = static_cast<int>(threadIdx.x) / NE_WARP;
  int lane = static_cast<int>(threadIdx.x) & (NE_WARP - 1);
  int tok = static_cast<int>(blockIdx.y);
  int row0 = (kSlotWarps > 1)
      ? (static_cast<int>(blockIdx.x) * kRows)
      : ((static_cast<int>(blockIdx.x) * NE_WARPS_PER_BLOCK + warp_id) * kRows);
  if (row0 >= rows) {
    return;
  }
  MANTLE_PDL_WAIT();

  const int *tok_indices = indices + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
  const float *tok_weights = weights + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
  const float *tok_x =
      x + static_cast<size_t>(tok) * static_cast<size_t>(top_k) * static_cast<size_t>(x_stride);
  float *tok_out = out + static_cast<size_t>(tok) * static_cast<size_t>(rows);

  float slot_acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    slot_acc[r] = 0.0f;
  }

  size_t codes_per_expert = static_cast<size_t>(rows) * Fmt::packed_cols(cols);
  size_t scales_per_expert =
      static_cast<size_t>(rows) * static_cast<size_t>(cols / Fmt::kBlockCols);

  const int slot_start = (kSlotWarps > 1) ? warp_id : 0;
  const int slot_step = (kSlotWarps > 1) ? kSlotWarps : 1;
  for (int slot = slot_start; slot < top_k; slot += slot_step) {
    float w_slot = __ldg(tok_weights + slot);
    int expert = __ldg(tok_indices + slot);
    if (w_slot == 0.0f || expert < 0 || expert >= num_experts) {
      continue;
    }
    const uint8_t *ecodes = codes + static_cast<size_t>(expert) * codes_per_expert;
    const uint8_t *escales = scales + static_cast<size_t>(expert) * scales_per_expert;
    float factor = (Fmt::kHasFactors && factors != nullptr) ? __ldg(factors + expert) : 1.0f;
    const float *x_slot = tok_x + static_cast<size_t>(slot) * static_cast<size_t>(x_stride);

    float sum[kRows];
    Fmt::template rows_dot<kRows>(ecodes, escales, factor, x_slot, row0, rows, cols, lane, sum);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      float row_dot = ne_warp_reduce_sum(sum[r]);
      if (lane == 0 && row0 + r < rows) {
        slot_acc[r] = fmaf(w_slot, row_dot, slot_acc[r]);
      }
    }
  }

  if constexpr (kSlotWarps > 1) {
    __shared__ float smem[kSlotWarps][kRows];
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        smem[warp_id][r] = slot_acc[r];
      }
    }
    __syncthreads();
    if (threadIdx.x < kRows && row0 + static_cast<int>(threadIdx.x) < rows) {
      int r = static_cast<int>(threadIdx.x);
      float total = 0.0f;
#pragma unroll
      for (int s = 0; s < kSlotWarps; ++s) {
        total += smem[s][r];
      }
      tok_out[row0 + r] = accumulate ? (tok_out[row0 + r] + total) : total;
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (row0 + r < rows) {
          tok_out[row0 + r] = accumulate ? (tok_out[row0 + r] + slot_acc[r]) : slot_acc[r];
        }
      }
    }
  }
}

template <typename Fmt, int kRows, int kSlotWarps>
static int launch_native_down_accum_variant(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *out,
    int accumulate,
    int num_experts,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  constexpr int row_step = (kSlotWarps > 1 ? 1 : NE_WARPS_PER_BLOCK) * kRows;
  unsigned row_blocks =
      static_cast<unsigned>((static_cast<size_t>(rows) + row_step - 1) / row_step);
  dim3 grid(row_blocks, static_cast<unsigned>(n_tokens));
  constexpr int warps = (kSlotWarps > 1) ? kSlotWarps : NE_WARPS_PER_BLOCK;
  return static_cast<int>(mantle_launch_pdl(
      stream, grid, warps * NE_WARP, 0,
      native_routed_down_accum_f32_kernel<Fmt, kRows, kSlotWarps>,
      codes, scales, factors, indices, weights, x, out, accumulate, num_experts, top_k, rows,
      cols, x_stride));
}

template <typename Fmt>
static int launch_native_routed_down_accum(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *out,
    int accumulate,
    int num_experts,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  if (n_tokens <= 0 || rows <= 0 || cols <= 0 || top_k <= 0) {
    return 0;
  }
  if (num_experts <= 0 || cols % Fmt::kBlockCols != 0 || x_stride < 0 ||
      x_stride % Fmt::kStrideAlign != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (codes == nullptr || scales == nullptr || indices == nullptr || weights == nullptr ||
      x == nullptr || out == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (top_k >= 8) {
    return launch_native_down_accum_variant<Fmt, 2, 8>(
        codes, scales, factors, indices, weights, x, out, accumulate, num_experts, n_tokens,
        top_k, rows, cols, x_stride, stream);
  }
  if (top_k >= 4) {
    return launch_native_down_accum_variant<Fmt, 2, 4>(
        codes, scales, factors, indices, weights, x, out, accumulate, num_experts, n_tokens,
        top_k, rows, cols, x_stride, stream);
  }
  return launch_native_down_accum_variant<Fmt, 2, 1>(
      codes, scales, factors, indices, weights, x, out, accumulate, num_experts, n_tokens,
      top_k, rows, cols, x_stride, stream);
}

extern "C" int mantleCudaNvfp4RoutedDownAccumF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *out,
    int accumulate,
    int num_experts,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_down_accum<Nvfp4Format>(
      codes, scales, factors, indices, weights, x, out, accumulate, num_experts, 1, top_k, rows,
      cols, x_stride, stream);
}

extern "C" int mantleCudaMxfp8RoutedDownAccumF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *indices,
    const float *weights,
    const float *x,
    float *out,
    int accumulate,
    int num_experts,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_down_accum<Mxfp8Format>(
      codes, scales, nullptr, indices, weights, x, out, accumulate, num_experts, 1, top_k, rows,
      cols, x_stride, stream);
}

extern "C" int mantleCudaNvfp4RoutedDownAccumBatchF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *indices,
    const float *weights,
    const float *x,
    float *out,
    int accumulate,
    int num_experts,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_down_accum<Nvfp4Format>(
      codes, scales, factors, indices, weights, x, out, accumulate, num_experts, n_tokens, top_k,
      rows, cols, x_stride, stream);
}

extern "C" int mantleCudaMxfp8RoutedDownAccumBatchF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *indices,
    const float *weights,
    const float *x,
    float *out,
    int accumulate,
    int num_experts,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  return launch_native_routed_down_accum<Mxfp8Format>(
      codes, scales, nullptr, indices, weights, x, out, accumulate, num_experts, n_tokens, top_k,
      rows, cols, x_stride, stream);
}

// Expert-grouped multi-token native matmul: `blockIdx.x` tiles output rows,
// `blockIdx.y` indexes pre-tiled expert work items of up to `TILE_M` tokens.
// Loads and decodes each weight block once for all `m` tokens in the tile.
template <typename Fmt, int TILE_M>
__global__ void native_grouped_matvec_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ factors,
    const int *__restrict__ tile_expert,
    const int *__restrict__ tile_offset,
    const int *__restrict__ tile_len,
    const int *__restrict__ in_indices,
    const int *__restrict__ out_indices,
    const float *__restrict__ x,
    float *__restrict__ y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols) {
  __shared__ size_t sXOff[TILE_M];
  __shared__ int sOutRow[TILE_M];

  int tile = static_cast<int>(blockIdx.y);
  if (tile >= num_tiles) {
    return;
  }
  int expert = __ldg(tile_expert + tile);
  int p0 = __ldg(tile_offset + tile);
  int m = __ldg(tile_len + tile);
  if (expert < 0 || expert >= num_experts || m <= 0 || m > TILE_M) {
    return;
  }

  if (static_cast<int>(threadIdx.x) < m) {
    int p = p0 + static_cast<int>(threadIdx.x);
    size_t ir = static_cast<size_t>(in_indices != nullptr ? __ldg(in_indices + p) : p);
    sXOff[threadIdx.x] = ir * static_cast<size_t>(cols);
    sOutRow[threadIdx.x] = out_indices != nullptr ? __ldg(out_indices + p) : p;
  }
  __syncthreads();

  int warp_id = threadIdx.x / NE_WARP;
  int lane = threadIdx.x & (NE_WARP - 1);
  int row = static_cast<int>(blockIdx.x) * NE_WARPS_PER_BLOCK + warp_id;
  if (row >= rows) {
    return;
  }

  size_t codes_per_expert = static_cast<size_t>(rows) * Fmt::packed_cols(cols);
  size_t scales_per_expert =
      static_cast<size_t>(rows) * static_cast<size_t>(cols / Fmt::kBlockCols);
  const uint8_t *ecodes = codes + static_cast<size_t>(expert) * codes_per_expert;
  const uint8_t *escales = scales + static_cast<size_t>(expert) * scales_per_expert;
  float factor = (Fmt::kHasFactors && factors != nullptr) ? __ldg(factors + expert) : 1.0f;

  float sum[TILE_M];
  Fmt::template row_dot_tile<TILE_M>(
      ecodes, escales, factor, x, sXOff, m, row, cols, lane, sum);

#pragma unroll
  for (int j = 0; j < TILE_M; ++j) {
    if (j >= m) {
      break;
    }
    float total = ne_warp_reduce_sum(sum[j]);
    if (lane == 0) {
      y[static_cast<size_t>(sOutRow[j]) * static_cast<size_t>(rows) + static_cast<size_t>(row)] =
          total;
    }
  }
}

template <typename Fmt>
static int launch_native_grouped_matvec(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const float *x,
    float *y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || num_tiles <= 0) {
    return 0;
  }
  if (num_experts <= 0 || cols % Fmt::kBlockCols != 0 || num_tiles > 65535) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (codes == nullptr || scales == nullptr || tile_expert == nullptr ||
      tile_offset == nullptr || tile_len == nullptr || x == nullptr || y == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unsigned row_blocks = static_cast<unsigned>(
      (static_cast<size_t>(rows) + NE_WARPS_PER_BLOCK - 1) / NE_WARPS_PER_BLOCK);
  dim3 grid(row_blocks, static_cast<unsigned>(num_tiles));
  int block = NE_WARP * NE_WARPS_PER_BLOCK;
  native_grouped_matvec_f32_kernel<Fmt, NE_MOE_TILE_M><<<grid, block, 0, stream>>>(
      codes, scales, factors, tile_expert, tile_offset, tile_len, in_indices, out_indices, x, y,
      num_experts, num_tiles, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mantleCudaNvfp4GroupedMatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const float *x,
    float *y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols,
    cudaStream_t stream) {
  return launch_native_grouped_matvec<Nvfp4Format>(
      codes, scales, factors, tile_expert, tile_offset, tile_len, in_indices, out_indices, x, y,
      num_experts, num_tiles, rows, cols, stream);
}

extern "C" int mantleCudaMxfp8GroupedMatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const float *x,
    float *y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols,
    cudaStream_t stream) {
  return launch_native_grouped_matvec<Mxfp8Format>(
      codes, scales, nullptr, tile_expert, tile_offset, tile_len, in_indices, out_indices, x, y,
      num_experts, num_tiles, rows, cols, stream);
}

// ---------------------------------------------------------------------------
// Tensor Core BF16 MMA grouped MoE kernels (sm_80+).
//
// Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` so:
//   - E2M1 (NVFP4) and E4M3 (MXFP8) weights decode into BF16 with zero loss.
//   - Activations stay in full FP32 exponent range (no FP16 overflow).
//   - K = 16 matches NVFP4's block size exactly (1 E4M3 scale per MMA), and
//     2 consecutive K = 16 steps share MXFP8's E8M0 scale (block size 32).
//   - Per-expert NVFP4 `factor` is applied once in the epilogue.
//
// Tile geometry: BM = 64 output rows (4 warps x 16), BN = 32 tokens (4 x 8),
// BK = 64 elements per double-buffered cp.async stage.
// ---------------------------------------------------------------------------

#define NE_MMA_BM 64
#define NE_MMA_BN 32
#define NE_MMA_BK 64
#define NE_MMA_WARPS 4
#define NE_MMA_THREADS (NE_MMA_WARPS * NE_WARP)
#define NE_MMA_STAGES 2
#define NE_MMA_N_SUB (NE_MMA_BN / 8)
#define NE_MMA_K_STEPS (NE_MMA_BK / 16)

// BF16 encodings for E2M1 magnitudes {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
//   0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0.
static constexpr uint32_t NE_E2M1_BF16_HI_LO = 0x3F3F3F00u;
static constexpr uint32_t NE_E2M1_BF16_HI_HI = 0x40404040u;
static constexpr uint32_t NE_E2M1_BF16_LO_LO = 0xC0800000u;
static constexpr uint32_t NE_E2M1_BF16_LO_HI = 0xC0804000u;

__device__ __forceinline__ uint32_t ne_decode_e2m1_pair_bf16(uint32_t byte) {
  uint32_t sel = byte & 0x77u;
  uint32_t hi2 = __byte_perm(NE_E2M1_BF16_HI_LO, NE_E2M1_BF16_HI_HI, sel);
  uint32_t lo2 = __byte_perm(NE_E2M1_BF16_LO_LO, NE_E2M1_BF16_LO_HI, sel);
  return __byte_perm(lo2, hi2, 0x5140u) | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
}

__device__ __forceinline__ uint16_t ne_decode_e4m3_bf16(uint8_t bits) {
  uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 8;
  uint32_t abs = bits & 0x7Fu;
  if (abs == 0x7Fu) {
    return static_cast<uint16_t>(0x7FC0u | sign);
  }
  if (abs < 8u) {
    return static_cast<uint16_t>(
        (__float_as_uint(static_cast<float>(abs) * (1.0f / 512.0f)) >> 16) | sign);
  }
  return static_cast<uint16_t>(sign | ((abs << 4) + (120u << 7)));
}

__device__ __forceinline__ uint32_t ne_decode_e4m3_pair_bf16(uint8_t b0, uint8_t b1) {
  return static_cast<uint32_t>(ne_decode_e4m3_bf16(b0)) |
      (static_cast<uint32_t>(ne_decode_e4m3_bf16(b1)) << 16);
}

__device__ __forceinline__ int ne_x_swizzle_chunk(int row, int chunk) {
  return chunk ^ (row & 7);
}

__device__ __forceinline__ uint16_t ne_f32_to_bf16_bits(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t *>(&b);
}

__device__ __forceinline__ void ne_mma_bf16_zero(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f), "f"(0.0f),
        "f"(0.0f), "f"(0.0f));
#else
  (void)a;
  (void)b0;
  (void)b1;
  d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ void ne_mma_bf16_accum(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ void ne_cp_async16(void *smem, const void *gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  mma_cp_async16(smem, gmem, valid);
#else
  (void)smem;
  (void)gmem;
  (void)valid;
#endif
}

__device__ __forceinline__ void ne_cp_async4(void *smem, const void *gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  mma_cp_async4(smem, gmem, valid);
#else
  (void)smem;
  (void)gmem;
  (void)valid;
#endif
}

__device__ __forceinline__ void ne_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void ne_cp_async_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__device__ __forceinline__ void ne_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

template <typename Fmt>
struct NeMmaTraits;

template <>
struct NeMmaTraits<Nvfp4Format> {
  static constexpr int kWRowBytes = NE_MMA_BK / 2;   // 32 B
  static constexpr int kSRowBytes = NE_MMA_BK / 16;  // 4 B
  static constexpr int kWChunks = kWRowBytes / 16;   // 2 x 16B per row
  static constexpr bool kScaleEveryStep = true;

  static __device__ __forceinline__ void load_w_stage(
      uint8_t *sW,
      uint8_t *sS,
      const uint8_t *ecodes,
      const uint8_t *escales,
      int row_base,
      int rows,
      int k0,
      int cols,
      int tid) {
    int packed_cols = cols / 2;
    int scale_bpr = cols / 16;
    int k_byte = k0 / 2;
    int kb0 = k0 / 16;
    // 64 rows * 2 chunks = 128 chunks -> 1 cp.async16 per thread.
    int r = tid / kWChunks;
    int c = tid % kWChunks;
    int gr = row_base + r;
    bool valid = gr < rows;
    const uint8_t *src =
        valid ? (ecodes + static_cast<size_t>(gr) * packed_cols + k_byte + c * 16) : ecodes;
    ne_cp_async16(sW + r * kWRowBytes + c * 16, src, valid);
    if (tid < NE_MMA_BM) {
      int gs = row_base + tid;
      bool sv = gs < rows;
      const uint8_t *ssrc =
          sv ? (escales + static_cast<size_t>(gs) * scale_bpr + kb0) : escales;
      ne_cp_async4(sS + tid * kSRowBytes, ssrc, sv);
    }
  }

  static __device__ __forceinline__ void load_a_frag(
      uint32_t (&a)[4],
      const uint8_t *sW,
      int r0,
      int r1,
      int k_step,
      int tid4) {
    int off = k_step * 8 + tid4;
    a[0] = ne_decode_e2m1_pair_bf16(sW[r0 * kWRowBytes + off]);
    a[1] = ne_decode_e2m1_pair_bf16(sW[r1 * kWRowBytes + off]);
    a[2] = ne_decode_e2m1_pair_bf16(sW[r0 * kWRowBytes + off + 4]);
    a[3] = ne_decode_e2m1_pair_bf16(sW[r1 * kWRowBytes + off + 4]);
  }

  static __device__ __forceinline__ void load_scales(
      const uint8_t *sS, int r0, int r1, int k_step, float &s0, float &s1) {
    s0 = ne_decode_e4m3(sS[r0 * kSRowBytes + k_step]);
    s1 = ne_decode_e4m3(sS[r1 * kSRowBytes + k_step]);
  }
};

template <>
struct NeMmaTraits<Mxfp8Format> {
  static constexpr int kWRowBytes = NE_MMA_BK;       // 64 B
  static constexpr int kSRowBytes = NE_MMA_BK / 32;  // 2 B
  static constexpr int kWChunks = kWRowBytes / 16;   // 4 x 16B per row
  static constexpr bool kScaleEveryStep = false;

  static __device__ __forceinline__ void load_w_stage(
      uint8_t *sW,
      uint8_t *sS,
      const uint8_t *ecodes,
      const uint8_t *escales,
      int row_base,
      int rows,
      int k0,
      int cols,
      int tid) {
    int scale_bpr = cols / 32;
    int kb0 = k0 / 32;
    // 64 rows * 4 chunks = 256 chunks -> 2 cp.async16 per thread.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int idx = tid + i * NE_MMA_THREADS;
      int r = idx / kWChunks;
      int c = idx % kWChunks;
      int gr = row_base + r;
      bool valid = gr < rows;
      const uint8_t *src = valid ? (ecodes + static_cast<size_t>(gr) * cols + k0 + c * 16) : ecodes;
      ne_cp_async16(sW + r * kWRowBytes + c * 16, src, valid);
    }
    if (tid < NE_MMA_BM) {
      int gs = row_base + tid;
      if (gs < rows) {
        const uint8_t *ssrc = escales + static_cast<size_t>(gs) * scale_bpr + kb0;
        *reinterpret_cast<uint16_t *>(sS + tid * kSRowBytes) =
            *reinterpret_cast<const uint16_t *>(ssrc);
      } else {
        *reinterpret_cast<uint16_t *>(sS + tid * kSRowBytes) = 0;
      }
    }
  }

  static __device__ __forceinline__ void load_a_frag(
      uint32_t (&a)[4],
      const uint8_t *sW,
      int r0,
      int r1,
      int k_step,
      int tid4) {
    int off = k_step * 16 + tid4 * 2;
    const uint8_t *p0 = sW + r0 * kWRowBytes + off;
    const uint8_t *p1 = sW + r1 * kWRowBytes + off;
    a[0] = ne_decode_e4m3_pair_bf16(p0[0], p0[1]);
    a[1] = ne_decode_e4m3_pair_bf16(p1[0], p1[1]);
    a[2] = ne_decode_e4m3_pair_bf16(p0[8], p0[9]);
    a[3] = ne_decode_e4m3_pair_bf16(p1[8], p1[9]);
  }

  static __device__ __forceinline__ void load_scales(
      const uint8_t *sS, int r0, int r1, int k_step, float &s0, float &s1) {
    int sb = k_step >> 1;
    s0 = ne_decode_e8m0(sS[r0 * kSRowBytes + sb]);
    s1 = ne_decode_e8m0(sS[r1 * kSRowBytes + sb]);
  }
};

__device__ __forceinline__ void ne_load_x_stage(
    uint16_t *sX,
    const uint16_t *x,
    const size_t *sXOff,
    int m,
    int k0,
    int tid) {
  // 32 tokens * 8 chunks (8 bf16 = 16 B) = 256 chunks -> 2 cp.async16 per thread.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int idx = tid + i * NE_MMA_THREADS;
    int r = idx >> 3;
    int c = idx & 7;
    int sc = ne_x_swizzle_chunk(r, c);
    bool valid = r < m;
    const uint16_t *src = valid ? (x + sXOff[r] + k0 + c * 8) : x;
    ne_cp_async16(sX + r * NE_MMA_BK + sc * 8, src, valid);
  }
}

__device__ __forceinline__ void ne_load_b_frag(
    const uint16_t *sX, int n_sub, int k_step, int group_id, int tid4, uint32_t &b0, uint32_t &b1) {
  int nr = n_sub * 8 + group_id;
  const uint16_t *row_ptr = sX + nr * NE_MMA_BK;
  int c0 = ne_x_swizzle_chunk(nr, k_step * 2);
  int c1 = ne_x_swizzle_chunk(nr, k_step * 2 + 1);
  b0 = *reinterpret_cast<const uint32_t *>(row_ptr + c0 * 8 + tid4 * 2);
  b1 = *reinterpret_cast<const uint32_t *>(row_ptr + c1 * 8 + tid4 * 2);
}

template <typename Fmt>
__device__ __forceinline__ void ne_mma_k_block(
    const uint8_t *sW,
    const uint8_t *sS,
    const uint16_t *sX,
    int r0,
    int r1,
    int group_id,
    int tid4,
    int n_subs,
    float acc[NE_MMA_N_SUB][4]) {
  using Traits = NeMmaTraits<Fmt>;
  if constexpr (Traits::kScaleEveryStep) {
#pragma unroll
    for (int k_step = 0; k_step < NE_MMA_K_STEPS; ++k_step) {
      uint32_t a[4];
      Traits::load_a_frag(a, sW, r0, r1, k_step, tid4);
      float s0, s1;
      Traits::load_scales(sS, r0, r1, k_step, s0, s1);
#pragma unroll
      for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
        if (ns >= n_subs) {
          break;
        }
        uint32_t b0, b1;
        ne_load_b_frag(sX, ns, k_step, group_id, tid4, b0, b1);
        float t[4];
        ne_mma_bf16_zero(t, a, b0, b1);
        acc[ns][0] = fmaf(s0, t[0], acc[ns][0]);
        acc[ns][1] = fmaf(s0, t[1], acc[ns][1]);
        acc[ns][2] = fmaf(s1, t[2], acc[ns][2]);
        acc[ns][3] = fmaf(s1, t[3], acc[ns][3]);
      }
    }
  } else {
    // MXFP8: two consecutive k=16 steps share one E8M0 scale.
#pragma unroll
    for (int half = 0; half < NE_MMA_K_STEPS / 2; ++half) {
      int k0 = half * 2;
      uint32_t a0[4], a1[4];
      Traits::load_a_frag(a0, sW, r0, r1, k0, tid4);
      Traits::load_a_frag(a1, sW, r0, r1, k0 + 1, tid4);
      float s0, s1;
      Traits::load_scales(sS, r0, r1, k0, s0, s1);
#pragma unroll
      for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
        if (ns >= n_subs) {
          break;
        }
        uint32_t b0, b1;
        float t[4];
        ne_load_b_frag(sX, ns, k0, group_id, tid4, b0, b1);
        ne_mma_bf16_zero(t, a0, b0, b1);
        ne_load_b_frag(sX, ns, k0 + 1, group_id, tid4, b0, b1);
        ne_mma_bf16_accum(t, a1, b0, b1);
        acc[ns][0] = fmaf(s0, t[0], acc[ns][0]);
        acc[ns][1] = fmaf(s0, t[1], acc[ns][1]);
        acc[ns][2] = fmaf(s1, t[2], acc[ns][2]);
        acc[ns][3] = fmaf(s1, t[3], acc[ns][3]);
      }
    }
  }
}

template <typename Fmt>
__global__ void __launch_bounds__(NE_MMA_THREADS) native_grouped_mma_bf16_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ factors,
    const int *__restrict__ tile_expert,
    const int *__restrict__ tile_offset,
    const int *__restrict__ tile_len,
    const int *__restrict__ in_indices,
    const int *__restrict__ out_indices,
    const uint16_t *__restrict__ x,
    float *__restrict__ y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols) {
  using Traits = NeMmaTraits<Fmt>;
  __shared__ size_t sXOff[NE_MMA_BN];
  __shared__ int sOutRow[NE_MMA_BN];
  __shared__ __align__(16) uint16_t sX[NE_MMA_STAGES][NE_MMA_BN * NE_MMA_BK];
  __shared__ __align__(16) uint8_t sW[NE_MMA_STAGES][NE_MMA_BM * Traits::kWRowBytes];
  __shared__ __align__(4) uint8_t sS[NE_MMA_STAGES][NE_MMA_BM * Traits::kSRowBytes];

  int tile = static_cast<int>(blockIdx.y);
  if (tile >= num_tiles) {
    return;
  }
  int expert = __ldg(tile_expert + tile);
  int p0 = __ldg(tile_offset + tile);
  int m = __ldg(tile_len + tile);
  if (expert < 0 || expert >= num_experts || m <= 0 || m > NE_MMA_BN) {
    return;
  }
  int tid = static_cast<int>(threadIdx.x);
  if (tid < NE_MMA_BN) {
    if (tid < m) {
      int p = p0 + tid;
      size_t ir = static_cast<size_t>(in_indices != nullptr ? __ldg(in_indices + p) : p);
      sXOff[tid] = ir * static_cast<size_t>(cols);
      sOutRow[tid] = out_indices != nullptr ? __ldg(out_indices + p) : p;
    } else {
      sXOff[tid] = 0;
      sOutRow[tid] = 0;
    }
  }
  __syncthreads();

  int row_base = static_cast<int>(blockIdx.x) * NE_MMA_BM;
  size_t codes_per_expert = static_cast<size_t>(rows) * Fmt::packed_cols(cols);
  size_t scales_per_expert =
      static_cast<size_t>(rows) * static_cast<size_t>(cols / Fmt::kBlockCols);
  const uint8_t *ecodes = codes + static_cast<size_t>(expert) * codes_per_expert;
  const uint8_t *escales = scales + static_cast<size_t>(expert) * scales_per_expert;
  float factor = (Fmt::kHasFactors && factors != nullptr) ? __ldg(factors + expert) : 1.0f;

  int warp_id = tid / NE_WARP;
  int lane = tid & (NE_WARP - 1);
  int group_id = lane >> 2;
  int tid4 = lane & 3;
  int r0 = warp_id * 16 + group_id;
  int r1 = r0 + 8;
  int n_subs = (m + 7) >> 3;

  float acc[NE_MMA_N_SUB][4];
#pragma unroll
  for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
    acc[ns][0] = 0.0f;
    acc[ns][1] = 0.0f;
    acc[ns][2] = 0.0f;
    acc[ns][3] = 0.0f;
  }

  int num_stages = cols / NE_MMA_BK;
  ne_load_x_stage(sX[0], x, sXOff, m, 0, tid);
  Traits::load_w_stage(sW[0], sS[0], ecodes, escales, row_base, rows, 0, cols, tid);
  ne_cp_async_commit();

  for (int st = 0; st < num_stages; ++st) {
    int cur = st & 1;
    int next = cur ^ 1;
    if (st + 1 < num_stages) {
      int k_next = (st + 1) * NE_MMA_BK;
      ne_load_x_stage(sX[next], x, sXOff, m, k_next, tid);
      Traits::load_w_stage(sW[next], sS[next], ecodes, escales, row_base, rows, k_next, cols, tid);
      ne_cp_async_commit();
      ne_cp_async_wait1();
    } else {
      ne_cp_async_wait0();
    }
    __syncthreads();
    ne_mma_k_block<Fmt>(sW[cur], sS[cur], sX[cur], r0, r1, group_id, tid4, n_subs, acc);
    __syncthreads();
  }

  int gr0 = row_base + r0;
  int gr1 = row_base + r1;
#pragma unroll
  for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
    if (ns >= n_subs) {
      break;
    }
    int c0 = ns * 8 + tid4 * 2;
    int c1 = c0 + 1;
    if (c0 < m) {
      size_t base = static_cast<size_t>(sOutRow[c0]) * static_cast<size_t>(rows);
      if (gr0 < rows) y[base + static_cast<size_t>(gr0)] = acc[ns][0] * factor;
      if (gr1 < rows) y[base + static_cast<size_t>(gr1)] = acc[ns][2] * factor;
    }
    if (c1 < m) {
      size_t base = static_cast<size_t>(sOutRow[c1]) * static_cast<size_t>(rows);
      if (gr0 < rows) y[base + static_cast<size_t>(gr0)] = acc[ns][1] * factor;
      if (gr1 < rows) y[base + static_cast<size_t>(gr1)] = acc[ns][3] * factor;
    }
  }
}

// Fused gate_up + SwiGLU activation directly into BF16 `act_out`
// (`layout == 0`: halves `[gate, up]`, `layout == 1`: interleaved `(g, u)` pairs).
template <typename Fmt, int LAYOUT>
__global__ void __launch_bounds__(NE_MMA_THREADS) native_grouped_gate_up_act_mma_bf16_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ factors,
    const int *__restrict__ tile_expert,
    const int *__restrict__ tile_offset,
    const int *__restrict__ tile_len,
    const int *__restrict__ in_indices,
    const int *__restrict__ out_indices,
    const uint16_t *__restrict__ x,
    uint16_t *__restrict__ act_out,
    int num_experts,
    int num_tiles,
    int width,
    int cols,
    int mode,
    float gate_cap,
    float up_cap) {
  using Traits = NeMmaTraits<Fmt>;
  __shared__ size_t sXOff[NE_MMA_BN];
  __shared__ int sOutRow[NE_MMA_BN];
  __shared__ __align__(16) uint16_t sX[NE_MMA_STAGES][NE_MMA_BN * NE_MMA_BK];
  __shared__ __align__(16) uint8_t sW[NE_MMA_STAGES][NE_MMA_BM * Traits::kWRowBytes];
  __shared__ __align__(4) uint8_t sS[NE_MMA_STAGES][NE_MMA_BM * Traits::kSRowBytes];

  int tile = static_cast<int>(blockIdx.y);
  if (tile >= num_tiles) {
    return;
  }
  int expert = __ldg(tile_expert + tile);
  int p0 = __ldg(tile_offset + tile);
  int m = __ldg(tile_len + tile);
  if (expert < 0 || expert >= num_experts || m <= 0 || m > NE_MMA_BN) {
    return;
  }
  int tid = static_cast<int>(threadIdx.x);
  if (tid < NE_MMA_BN) {
    if (tid < m) {
      int p = p0 + tid;
      size_t ir = static_cast<size_t>(in_indices != nullptr ? __ldg(in_indices + p) : p);
      sXOff[tid] = ir * static_cast<size_t>(cols);
      sOutRow[tid] = out_indices != nullptr ? __ldg(out_indices + p) : p;
    } else {
      sXOff[tid] = 0;
      sOutRow[tid] = 0;
    }
  }
  __syncthreads();

  int rows = 2 * width;
  size_t codes_per_expert = static_cast<size_t>(rows) * Fmt::packed_cols(cols);
  size_t scales_per_expert =
      static_cast<size_t>(rows) * static_cast<size_t>(cols / Fmt::kBlockCols);
  const uint8_t *ecodes = codes + static_cast<size_t>(expert) * codes_per_expert;
  const uint8_t *escales = scales + static_cast<size_t>(expert) * scales_per_expert;
  float factor = (Fmt::kHasFactors && factors != nullptr) ? __ldg(factors + expert) : 1.0f;

  int warp_id = tid / NE_WARP;
  int lane = tid & (NE_WARP - 1);
  int group_id = lane >> 2;
  int tid4 = lane & 3;
  int r0 = warp_id * 16 + group_id;
  int r1 = r0 + 8;
  int n_subs = (m + 7) >> 3;
  int num_stages = cols / NE_MMA_BK;

  if constexpr (LAYOUT == 1) {
    // Interleaved `(g, u)` pairs: 64 rows/CTA = 32 pairs/CTA.
    int row_base = static_cast<int>(blockIdx.x) * NE_MMA_BM;
    float acc[NE_MMA_N_SUB][4];
#pragma unroll
    for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
      acc[ns][0] = 0.0f;
      acc[ns][1] = 0.0f;
      acc[ns][2] = 0.0f;
      acc[ns][3] = 0.0f;
    }

    ne_load_x_stage(sX[0], x, sXOff, m, 0, tid);
    Traits::load_w_stage(sW[0], sS[0], ecodes, escales, row_base, rows, 0, cols, tid);
    ne_cp_async_commit();

    for (int st = 0; st < num_stages; ++st) {
      int cur = st & 1;
      int next = cur ^ 1;
      if (st + 1 < num_stages) {
        int k_next = (st + 1) * NE_MMA_BK;
        ne_load_x_stage(sX[next], x, sXOff, m, k_next, tid);
        Traits::load_w_stage(
            sW[next], sS[next], ecodes, escales, row_base, rows, k_next, cols, tid);
        ne_cp_async_commit();
        ne_cp_async_wait1();
      } else {
        ne_cp_async_wait0();
      }
      __syncthreads();
      ne_mma_k_block<Fmt>(sW[cur], sS[cur], sX[cur], r0, r1, group_id, tid4, n_subs, acc);
      __syncthreads();
    }

    // Even group_id holds gate; group_id + 1 (lane ^ 4) holds matching up.
    int pair0 = (row_base + r0) >> 1;
    int pair1 = (row_base + r1) >> 1;
    bool is_gate = (group_id & 1) == 0;
#pragma unroll
    for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
      if (ns >= n_subs) {
        break;
      }
      float g0 = acc[ns][0] * factor;
      float u0 = __shfl_xor_sync(0xffffffffu, g0, 4);
      float g1 = acc[ns][1] * factor;
      float u1 = __shfl_xor_sync(0xffffffffu, g1, 4);
      float g2 = acc[ns][2] * factor;
      float u2 = __shfl_xor_sync(0xffffffffu, g2, 4);
      float g3 = acc[ns][3] * factor;
      float u3 = __shfl_xor_sync(0xffffffffu, g3, 4);
      if (is_gate) {
        int c0 = ns * 8 + tid4 * 2;
        int c1 = c0 + 1;
        if (c0 < m) {
          size_t base = static_cast<size_t>(sOutRow[c0]) * static_cast<size_t>(width);
          if (pair0 < width) {
            act_out[base + static_cast<size_t>(pair0)] =
                ne_f32_to_bf16_bits(ne_swiglu_value(g0, u0, mode, gate_cap, up_cap));
          }
          if (pair1 < width) {
            act_out[base + static_cast<size_t>(pair1)] =
                ne_f32_to_bf16_bits(ne_swiglu_value(g2, u2, mode, gate_cap, up_cap));
          }
        }
        if (c1 < m) {
          size_t base = static_cast<size_t>(sOutRow[c1]) * static_cast<size_t>(width);
          if (pair0 < width) {
            act_out[base + static_cast<size_t>(pair0)] =
                ne_f32_to_bf16_bits(ne_swiglu_value(g1, u1, mode, gate_cap, up_cap));
          }
          if (pair1 < width) {
            act_out[base + static_cast<size_t>(pair1)] =
                ne_f32_to_bf16_bits(ne_swiglu_value(g3, u3, mode, gate_cap, up_cap));
          }
        }
      }
    }
  } else {
    // Halves `[gate, up]`: 64 pairs/CTA; reuse sX stage for gate and up loads.
    int pair_base = static_cast<int>(blockIdx.x) * NE_MMA_BM;
    int gate_rows = width;
    int up_base = width + pair_base;
    float acc_g[NE_MMA_N_SUB][4];
    float acc_u[NE_MMA_N_SUB][4];
#pragma unroll
    for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc_g[ns][i] = 0.0f;
        acc_u[ns][i] = 0.0f;
      }
    }

    for (int st = 0; st < num_stages; ++st) {
      int k0 = st * NE_MMA_BK;
      int cur = st & 1;
      ne_load_x_stage(sX[cur], x, sXOff, m, k0, tid);
      Traits::load_w_stage(sW[0], sS[0], ecodes, escales, pair_base, gate_rows, k0, cols, tid);
      ne_cp_async_commit();
      ne_cp_async_wait0();
      __syncthreads();
      ne_mma_k_block<Fmt>(sW[0], sS[0], sX[cur], r0, r1, group_id, tid4, n_subs, acc_g);
      __syncthreads();

      Traits::load_w_stage(sW[1], sS[1], ecodes, escales, up_base, rows, k0, cols, tid);
      ne_cp_async_commit();
      ne_cp_async_wait0();
      __syncthreads();
      ne_mma_k_block<Fmt>(sW[1], sS[1], sX[cur], r0, r1, group_id, tid4, n_subs, acc_u);
      __syncthreads();
    }

    int gp0 = pair_base + r0;
    int gp1 = pair_base + r1;
#pragma unroll
    for (int ns = 0; ns < NE_MMA_N_SUB; ++ns) {
      if (ns >= n_subs) {
        break;
      }
      int c0 = ns * 8 + tid4 * 2;
      int c1 = c0 + 1;
      if (c0 < m) {
        size_t base = static_cast<size_t>(sOutRow[c0]) * static_cast<size_t>(width);
        if (gp0 < width) {
          act_out[base + static_cast<size_t>(gp0)] = ne_f32_to_bf16_bits(ne_swiglu_value(
              acc_g[ns][0] * factor, acc_u[ns][0] * factor, mode, gate_cap, up_cap));
        }
        if (gp1 < width) {
          act_out[base + static_cast<size_t>(gp1)] = ne_f32_to_bf16_bits(ne_swiglu_value(
              acc_g[ns][2] * factor, acc_u[ns][2] * factor, mode, gate_cap, up_cap));
        }
      }
      if (c1 < m) {
        size_t base = static_cast<size_t>(sOutRow[c1]) * static_cast<size_t>(width);
        if (gp0 < width) {
          act_out[base + static_cast<size_t>(gp0)] = ne_f32_to_bf16_bits(ne_swiglu_value(
              acc_g[ns][1] * factor, acc_u[ns][1] * factor, mode, gate_cap, up_cap));
        }
        if (gp1 < width) {
          act_out[base + static_cast<size_t>(gp1)] = ne_f32_to_bf16_bits(ne_swiglu_value(
              acc_g[ns][3] * factor, acc_u[ns][3] * factor, mode, gate_cap, up_cap));
        }
      }
    }
  }
}
static bool ne_native_mma_device_supported() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      cached = (major >= 8) ? 1 : 0;
    } else {
      cached = 0;
    }
  }
  return cached != 0;
}

extern "C" int mantleCudaNativeMmaSupported() {
  return ne_native_mma_device_supported() ? 1 : 0;
}

template <typename Fmt>
static int launch_native_grouped_mma_bf16(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const uint16_t *x,
    float *y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || num_tiles <= 0) {
    return 0;
  }
  if (!ne_native_mma_device_supported()) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  if (num_experts <= 0 || cols % NE_MMA_BK != 0 || num_tiles > 65535) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (codes == nullptr || scales == nullptr || tile_expert == nullptr ||
      tile_offset == nullptr || tile_len == nullptr || x == nullptr || y == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unsigned row_blocks = static_cast<unsigned>(
      (static_cast<size_t>(rows) + NE_MMA_BM - 1) / NE_MMA_BM);
  dim3 grid(row_blocks, static_cast<unsigned>(num_tiles));
  native_grouped_mma_bf16_f32_kernel<Fmt><<<grid, NE_MMA_THREADS, 0, stream>>>(
      codes, scales, factors, tile_expert, tile_offset, tile_len, in_indices, out_indices, x, y,
      num_experts, num_tiles, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

template <typename Fmt>
static int launch_native_grouped_gate_up_act_mma_bf16(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const uint16_t *x,
    uint16_t *act_out,
    int num_experts,
    int num_tiles,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  if (width <= 0 || cols <= 0 || num_tiles <= 0) {
    return 0;
  }
  if (!ne_native_mma_device_supported()) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  if (num_experts <= 0 || cols % NE_MMA_BK != 0 || num_tiles > 65535 ||
      (layout != 0 && layout != 1) || (mode != 0 && mode != 1)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (mode == 1 && (!(gate_cap > 0.0f) || !(up_cap > 0.0f))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (codes == nullptr || scales == nullptr || tile_expert == nullptr ||
      tile_offset == nullptr || tile_len == nullptr || x == nullptr || act_out == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  int pairs_per_cta = (layout == 1) ? (NE_MMA_BM / 2) : NE_MMA_BM;
  unsigned pair_blocks = static_cast<unsigned>(
      (static_cast<size_t>(width) + pairs_per_cta - 1) / pairs_per_cta);
  dim3 grid(pair_blocks, static_cast<unsigned>(num_tiles));
  if (layout == 1) {
    native_grouped_gate_up_act_mma_bf16_kernel<Fmt, 1><<<grid, NE_MMA_THREADS, 0, stream>>>(
        codes, scales, factors, tile_expert, tile_offset, tile_len, in_indices, out_indices, x,
        act_out, num_experts, num_tiles, width, cols, mode, gate_cap, up_cap);
  } else {
    native_grouped_gate_up_act_mma_bf16_kernel<Fmt, 0><<<grid, NE_MMA_THREADS, 0, stream>>>(
        codes, scales, factors, tile_expert, tile_offset, tile_len, in_indices, out_indices, x,
        act_out, num_experts, num_tiles, width, cols, mode, gate_cap, up_cap);
  }
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mantleCudaNvfp4GroupedMmaBf16F32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const uint16_t *x,
    float *y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols,
    cudaStream_t stream) {
  return launch_native_grouped_mma_bf16<Nvfp4Format>(
      codes, scales, factors, tile_expert, tile_offset, tile_len, in_indices, out_indices, x, y,
      num_experts, num_tiles, rows, cols, stream);
}

extern "C" int mantleCudaMxfp8GroupedMmaBf16F32(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const uint16_t *x,
    float *y,
    int num_experts,
    int num_tiles,
    int rows,
    int cols,
    cudaStream_t stream) {
  return launch_native_grouped_mma_bf16<Mxfp8Format>(
      codes, scales, nullptr, tile_expert, tile_offset, tile_len, in_indices, out_indices, x, y,
      num_experts, num_tiles, rows, cols, stream);
}

extern "C" int mantleCudaNvfp4GroupedGateUpActMmaBf16(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *factors,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const uint16_t *x,
    uint16_t *act_out,
    int num_experts,
    int num_tiles,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  return launch_native_grouped_gate_up_act_mma_bf16<Nvfp4Format>(
      codes, scales, factors, tile_expert, tile_offset, tile_len, in_indices, out_indices, x,
      act_out, num_experts, num_tiles, width, cols, layout, mode, gate_cap, up_cap, stream);
}

extern "C" int mantleCudaMxfp8GroupedGateUpActMmaBf16(
    const uint8_t *codes,
    const uint8_t *scales,
    const int *tile_expert,
    const int *tile_offset,
    const int *tile_len,
    const int *in_indices,
    const int *out_indices,
    const uint16_t *x,
    uint16_t *act_out,
    int num_experts,
    int num_tiles,
    int width,
    int cols,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  return launch_native_grouped_gate_up_act_mma_bf16<Mxfp8Format>(
      codes, scales, nullptr, tile_expert, tile_offset, tile_len, in_indices, out_indices, x,
      act_out, num_experts, num_tiles, width, cols, layout, mode, gate_cap, up_cap, stream);
}

// Gated activation over a stacked gate/up buffer, matching the CPU block's
// layout (`layout == 0`: halves `[gate, up]` per slot, `layout == 1`: interleaved
// `(g, u)` pairs).
//
//   mode 0 (silu)             : sigmoid(g) * g * u
//   mode 1 (softcapped swiglu) : a(g) * sigmoid(g) * b(u), a(x)=gc*tanh(x/gc),
//                                b(x)=uc*tanh(x/uc)
__global__ void moe_swiglu_f32_kernel(
    const float *__restrict__ gate_up,
    float *__restrict__ out,
    int width,
    int n,
    int layout,
    int mode,
    float gate_cap,
    float up_cap) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(n)) {
    return;
  }
  float g;
  float u;
  if (layout == 1) {
    g = gate_up[2 * i];
    u = gate_up[2 * i + 1];
  } else {
    size_t w = static_cast<size_t>(width);
    size_t slot = i / w;
    size_t col = i - slot * w;
    size_t base = slot * 2 * w;
    g = gate_up[base + col];
    u = gate_up[base + w + col];
  }
  out[i] = ne_swiglu_value(g, u, mode, gate_cap, up_cap);
}

extern "C" int mantleCudaMoeSwigluF32(
    const float *gate_up,
    float *out,
    int width,
    int n,
    int layout,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  if (n <= 0) {
    return 0;
  }
  if (width <= 0 || (layout != 0 && layout != 1) || (mode != 0 && mode != 1)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (mode == 1 && (!(gate_cap > 0.0f) || !(up_cap > 0.0f))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  int block = 256;
  unsigned grid = static_cast<unsigned>((static_cast<size_t>(n) + block - 1) / block);
  moe_swiglu_f32_kernel<<<grid, block, 0, stream>>>(
      gate_up, out, width, n, layout, mode, gate_cap, up_cap);
  return static_cast<int>(cudaGetLastError());
}
