#include <cuda_runtime.h>
#include <cstdint>

// Native NVFP4 and MXFP8 matvec kernels: y[row] = dot(W[row, ..], x[..])
//
// Reads the packed weights and block scales directly from device memory in
// registers, with no intermediate BF16/F16/F32 expansion.

#define NE_WARP 32
#define NE_WARPS_PER_BLOCK 8

__device__ __forceinline__ float ne_warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = NE_WARP / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ float ne_decode_e2m1(uint32_t code) {
  const float mags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint32_t sign = (code & 8u) << 28;
  uint32_t mag = code & 7u;
  return __uint_as_float(__float_as_uint(mags[mag]) | sign);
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

__device__ __forceinline__ float ne_dot_byte_pair(uint32_t byte_val, float x0, float x1) {
  float w0 = ne_decode_e2m1(byte_val & 0x0Fu);
  float w1 = ne_decode_e2m1((byte_val >> 4) & 0x0Fu);
  return fmaf(w0, x0, w1 * x1);
}

__device__ __forceinline__ float ne_dot_u32_8(uint32_t packed4, const float4 x0, const float4 x1) {
  float acc = ne_dot_byte_pair(packed4 & 0xFFu, x0.x, x0.y);
  acc += ne_dot_byte_pair((packed4 >> 8) & 0xFFu, x0.z, x0.w);
  acc += ne_dot_byte_pair((packed4 >> 16) & 0xFFu, x1.x, x1.y);
  acc += ne_dot_byte_pair((packed4 >> 24) & 0xFFu, x1.z, x1.w);
  return acc;
}

__global__ void nvfp4_matvec_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    float factor,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows,
    int cols) {
  int warp_id = threadIdx.x / NE_WARP;
  int lane = threadIdx.x & (NE_WARP - 1);
  int row = blockIdx.x * NE_WARPS_PER_BLOCK + warp_id;
  if (row >= rows) {
    return;
  }

  int blocks_per_row = cols / 16;
  int packed_cols = cols / 2;
  const uint8_t *crow = codes + static_cast<size_t>(row) * packed_cols;
  const uint8_t *srow = scales + static_cast<size_t>(row) * blocks_per_row;

  float sum = 0.0f;
  for (int b = lane; b < blocks_per_row; b += NE_WARP) {
    const uint2 packed8 = reinterpret_cast<const uint2 *>(crow)[b];
    const float4 *xp = reinterpret_cast<const float4 *>(x + static_cast<size_t>(b) * 16);
    float dot = ne_dot_u32_8(packed8.x, __ldg(xp), __ldg(xp + 1));
    dot += ne_dot_u32_8(packed8.y, __ldg(xp + 2), __ldg(xp + 3));
    float scale = ne_decode_e4m3(__ldg(srow + b)) * factor;
    sum = fmaf(scale, dot, sum);
  }

  sum = ne_warp_reduce_sum(sum);
  if (lane == 0) {
    y[row] = sum;
  }
}

__global__ void mxfp8_matvec_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows,
    int cols) {
  int warp_id = threadIdx.x / NE_WARP;
  int lane = threadIdx.x & (NE_WARP - 1);
  int row = blockIdx.x * NE_WARPS_PER_BLOCK + warp_id;
  if (row >= rows) {
    return;
  }

  int blocks_per_row = cols / 32;
  const uint8_t *crow = codes + static_cast<size_t>(row) * cols;
  const uint8_t *srow = scales + static_cast<size_t>(row) * blocks_per_row;

  float sum = 0.0f;
  for (int b = 0; b < blocks_per_row; ++b) {
    int col = b * 32 + lane;
    float w = ne_decode_e4m3(__ldg(crow + col));
    float xv = __ldg(x + col);
    float scale = ne_decode_e8m0(__ldg(srow + b));
    sum = fmaf(w * scale, xv, sum);
  }

  sum = ne_warp_reduce_sum(sum);
  if (lane == 0) {
    y[row] = sum;
  }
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
  if (rows <= 0 || cols <= 0) {
    return 0;
  }
  if (cols % 16 != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unsigned grid = static_cast<unsigned>(
      (static_cast<size_t>(rows) + NE_WARPS_PER_BLOCK - 1) / NE_WARPS_PER_BLOCK);
  int block = NE_WARP * NE_WARPS_PER_BLOCK;
  nvfp4_matvec_f32_kernel<<<grid, block, 0, stream>>>(codes, scales, factor, x, y, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mantleCudaMxfp8MatVecF32(
    const uint8_t *codes,
    const uint8_t *scales,
    const float *x,
    float *y,
    int rows,
    int cols,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) {
    return 0;
  }
  if (cols % 32 != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unsigned grid = static_cast<unsigned>(
      (static_cast<size_t>(rows) + NE_WARPS_PER_BLOCK - 1) / NE_WARPS_PER_BLOCK);
  int block = NE_WARP * NE_WARPS_PER_BLOCK;
  mxfp8_matvec_f32_kernel<<<grid, block, 0, stream>>>(codes, scales, x, y, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

// Gated activation over an interleaved gate/up pair, matching the CPU block's
// layout: gate_up[2i] is the gate row and gate_up[2i+1] the up row.
//
//   mode 0 (silu)             : sigmoid(g) * g * u
//   mode 1 (softcapped swiglu) : a(g) * sigmoid(g) * b(u), a(x)=gc*tanh(x/gc),
//                                b(x)=uc*tanh(x/uc)
//
// Mode 1 is exact on purpose: the CPU's `softcapped_swiglu` uses `tanh` and
// `exp`, not the fast approximations, so the device matches it.
//
// Mode 0 deliberately differs: the CPU's `silu` goes through `fast_sigmoid`,
// which saturates to 0/1 outside +/-10 and uses a polynomial `fast_exp` inside,
// while this computes the exact sigmoid. Below |g| = 10 the two agree to about
// 1e-6; past the clamp the unit differs by ~4.5e-5 relative. That is inside
// ADR-010's bound, but a fixture with large gates is what would show it, so do
// not read a small-gate parity number as a global guarantee.
__device__ __forceinline__ float ne_softcap(float x, float cap) {
  return cap * tanhf(x / cap);
}

__global__ void moe_swiglu_interleaved_f32_kernel(
    const float *__restrict__ gate_up,
    float *__restrict__ out,
    int n,
    int mode,
    float gate_cap,
    float up_cap) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(n)) {
    return;
  }
  float g = gate_up[2 * i];
  float u = gate_up[2 * i + 1];
  float sig = 1.0f / (1.0f + expf(-g));
  if (mode == 0) {
    out[i] = sig * g * u;
    return;
  }
  out[i] = ne_softcap(g, gate_cap) * sig * ne_softcap(u, up_cap);
}

extern "C" int mantleCudaMoeSwigluInterleavedF32(
    const float *gate_up,
    float *out,
    int n,
    int mode,
    float gate_cap,
    float up_cap,
    cudaStream_t stream) {
  if (n <= 0) {
    return 0;
  }
  if (mode != 0 && mode != 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (mode == 1 && (!(gate_cap > 0.0f) || !(up_cap > 0.0f))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  int block = 256;
  unsigned grid = static_cast<unsigned>((static_cast<size_t>(n) + block - 1) / block);
  moe_swiglu_interleaved_f32_kernel<<<grid, block, 0, stream>>>(
      gate_up, out, n, mode, gate_cap, up_cap);
  return static_cast<int>(cudaGetLastError());
}
