#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "pdl.h"

// Native NVFP4 and MXFP8 matvec kernels: y[row] = dot(W[row, ..], x[..])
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

template <int kRows>
__device__ __forceinline__ void ne_nvfp4_rows_dot(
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
  int blocks_per_row = cols / 16;
  int packed_cols = cols / 2;
  const uint8_t *cbase = codes + static_cast<size_t>(row0) * packed_cols;
  const uint8_t *sbase = scales + static_cast<size_t>(row0) * blocks_per_row;
  const int active = min(kRows, rows - row0);

  for (int b = lane; b < blocks_per_row; b += NE_WARP) {
    const float4 *xp = reinterpret_cast<const float4 *>(x + static_cast<size_t>(b) * 16);
    const float4 x0 = __ldg(xp);
    const float4 x1 = __ldg(xp + 1);
    const float4 x2 = __ldg(xp + 2);
    const float4 x3 = __ldg(xp + 3);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r >= active) {
        break;
      }
      const uint8_t *crow = cbase + static_cast<size_t>(r) * packed_cols;
      const uint2 packed8 = __ldg(reinterpret_cast<const uint2 *>(crow) + b);
      float dot = ne_dot_u32_8(packed8.x, x0, x1);
      dot += ne_dot_u32_8(packed8.y, x2, x3);
      float scale = ne_decode_e4m3(__ldg(sbase + static_cast<size_t>(r) * blocks_per_row + b)) *
          factor;
      sum[r] = fmaf(scale, dot, sum[r]);
    }
  }
}

__device__ __forceinline__ float ne_nvfp4_row_dot(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    float factor,
    const float *__restrict__ x,
    int row,
    int cols,
    int lane) {
  float sum[1];
  ne_nvfp4_rows_dot<1>(codes, scales, factor, x, row, row + 1, cols, lane, sum);
  return ne_warp_reduce_sum(sum[0]);
}

template <int TILE_M>
__device__ __forceinline__ void ne_nvfp4_row_dot_tile(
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
  int blocks_per_row = cols / 16;
  int packed_cols = cols / 2;
  const uint8_t *crow = codes + static_cast<size_t>(row) * packed_cols;
  const uint8_t *srow = scales + static_cast<size_t>(row) * blocks_per_row;

  for (int b = lane; b < blocks_per_row; b += NE_WARP) {
    const uint2 packed8 = reinterpret_cast<const uint2 *>(crow)[b];
    float w0[8];
    float w1[8];
    ne_decode_u32_8(packed8.x, w0);
    ne_decode_u32_8(packed8.y, w1);
    float scale = ne_decode_e4m3(__ldg(srow + b)) * factor;
    const size_t col_off = static_cast<size_t>(b) * 16;
    if (m == TILE_M) {
#pragma unroll
      for (int j = 0; j < TILE_M; ++j) {
        const float4 *xp = reinterpret_cast<const float4 *>(x + sXOff[j] + col_off);
        float dot = ne_dot_w8(w0, __ldg(xp), __ldg(xp + 1));
        dot += ne_dot_w8(w1, __ldg(xp + 2), __ldg(xp + 3));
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
    return ne_nvfp4_row_dot(codes, scales, factor, x, row, cols, lane);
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
    ne_nvfp4_rows_dot<kRows>(codes, scales, factor, x, row0, rows, cols, lane, sum);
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
    ne_nvfp4_row_dot_tile<TILE_M>(codes, scales, factor, x, sXOff, m, row, cols, lane, sum);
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
