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

__device__ __forceinline__ float ne_nvfp4_row_dot(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    float factor,
    const float *__restrict__ x,
    int row,
    int cols,
    int lane) {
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
  return ne_warp_reduce_sum(sum);
}

__device__ __forceinline__ float ne_mxfp8_row_dot(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ x,
    int row,
    int cols,
    int lane) {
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
  return ne_warp_reduce_sum(sum);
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

// 2D-grid routed matvec: blockIdx.x tiles output rows, blockIdx.y indexes the
// selected slot in [0, top_k). Reads `indices[slot]` and `weights[slot]` from
// device memory so all top-k experts run in parallel without a host sync.
template <typename Fmt>
__global__ void native_routed_matvec_f32_kernel(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    const float *__restrict__ factors,
    const int *__restrict__ indices,
    const float *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    int num_experts,
    int rows,
    int cols,
    int x_stride) {
  int slot = static_cast<int>(blockIdx.y);
  float w = __ldg(weights + slot);
  int expert = __ldg(indices + slot);
  if (w == 0.0f || expert < 0 || expert >= num_experts) {
    return;
  }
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
  const float *x_slot = x + static_cast<size_t>(slot) * static_cast<size_t>(x_stride);

  float sum = Fmt::row_dot(ecodes, escales, factor, x_slot, row, cols, lane);
  if (lane == 0) {
    y[static_cast<size_t>(slot) * static_cast<size_t>(rows) + static_cast<size_t>(row)] = sum;
  }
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
    int top_k,
    int rows,
    int cols,
    int x_stride,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || top_k <= 0) {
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
  unsigned row_blocks = static_cast<unsigned>(
      (static_cast<size_t>(rows) + NE_WARPS_PER_BLOCK - 1) / NE_WARPS_PER_BLOCK);
  dim3 grid(row_blocks, static_cast<unsigned>(top_k));
  int block = NE_WARP * NE_WARPS_PER_BLOCK;
  native_routed_matvec_f32_kernel<Fmt><<<grid, block, 0, stream>>>(
      codes, scales, factors, indices, weights, x, y, num_experts, rows, cols, x_stride);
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
      codes, scales, factors, indices, weights, x, y, num_experts, top_k, rows, cols, x_stride,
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
      codes, scales, nullptr, indices, weights, x, y, num_experts, top_k, rows, cols, x_stride,
      stream);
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
