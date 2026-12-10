#include <climits>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>

#include "pdl.h"
#include "quant_act.h"

#define WARP_SIZE 32
#define Q8_BLOCK_SIZE 32
// Warps one decode-attention block runs, one (query head, KV chunk) each. Four
// keeps a block at 128 threads so the scheduler packs twelve per SM.
#define ATTN_DECODE_WARPS 4

constexpr size_t QUANT_MATVEC_X_SHARED_LIMIT = 48 * 1024;

__device__ __forceinline__ float warp_reduce_max(float val)
{
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
  {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
  }
  return __shfl_sync(0xffffffff, val, 0);
}

__device__ __forceinline__ float warp_reduce_sum(float val)
{
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
  {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return __shfl_sync(0xffffffff, val, 0);
}

__device__ __forceinline__ int8_t decode_q4_nibble(uint8_t packed,
                                                   int idx_in_block)
{
  const uint8_t nib = (idx_in_block & 1) ? (packed >> 4) : (packed & 0x0F);
  return (nib < 8) ? static_cast<int8_t>(nib)
                   : static_cast<int8_t>(static_cast<int>(nib) - 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t raw)
{
  return __half2float(__ushort_as_half(raw));
}

// quant_matvec_k4_f32_rows_kernel computes ROWS rows per warp. Each lane
// handles whole 32-element blocks (blocks lane, lane+32, ...). It loads a
// block's 32 activations and their sum (for the sign-folding correction) into
// registers once and reuses them for all ROWS rows; for each row it makes one
// 16-byte load of the block's nibbles and loads the block's two scales. Each
// block's dot product is accumulated in float and scaled once, then the warp
// reduces each row's partial sums. The kernel handles only whole blocks: the
// launcher sends widths with a partial last block, and buffers not aligned to
// 16 bytes, to the per-element kernels.
template <int ROWS>
__global__ void quant_matvec_k4_f32_rows_kernel(
    const uint8_t *__restrict__ q_data,
    const uint16_t *__restrict__ super_scales_f16,
    const uint8_t *__restrict__ sub_scales,
    const float *__restrict__ x, float *__restrict__ y,
    int rows, int blocks_per_row)
{
  const int lane = threadIdx.x & (WARP_SIZE - 1);
  const int warp = threadIdx.x / WARP_SIZE;
  const int warps_per_block = blockDim.x / WARP_SIZE;
  const int row0 = (blockIdx.x * warps_per_block + warp) * ROWS;
  if (row0 >= rows)
    return;
  const int super_blocks_per_row = (blocks_per_row + 7) / 8;

  float sum[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++)
    sum[r] = 0.0f;

  for (int b = lane; b < blocks_per_row; b += WARP_SIZE)
  {
    const float4 *xb = reinterpret_cast<const float4 *>(x + b * 32);
    float xv[32];
    float xsum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++)
    {
      const float4 v = __ldg(xb + k);
      xv[4 * k] = v.x;
      xv[4 * k + 1] = v.y;
      xv[4 * k + 2] = v.z;
      xv[4 * k + 3] = v.w;
      xsum += (v.x + v.y) + (v.z + v.w);
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++)
    {
      const int row = row0 + r;
      if (row >= rows)
        break;
      const size_t blk = static_cast<size_t>(row) * blocks_per_row + b;
      // All three loads issue before any of them is used: a branch on the
      // scales here would serialise the nibble load behind them.
      const uint8_t u6 = __ldg(sub_scales + blk) & 0x3F;
      const float super_scale = f16_to_f32(
          __ldg(super_scales_f16 + static_cast<size_t>(row) * super_blocks_per_row + (b >> 3)));
      const uint4 qv = __ldg(reinterpret_cast<const uint4 *>(q_data) + blk);
      const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
      float dot = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; w++)
      {
        // Element 8w+k is nibble k of word w (low nibble first). In 4-bit
        // two's complement, u = nib ^ 8 is the value plus 8, in [0, 15];
        // the -8 is applied once per block as -8*sum(x) below.
        const uint32_t wu = words[w] ^ 0x88888888u;
#pragma unroll
        for (int k = 0; k < 8; k++)
        {
          // 0x4B000000 | u is the float 2^23 + u, so subtracting 2^23 gives
          // u exactly, avoiding the quarter-rate integer-to-float conversion.
          const float u =
              __uint_as_float(0x4B000000u | ((wu >> (4 * k)) & 0xFu)) - 8388608.0f;
          dot = fmaf(u, xv[8 * w + k], dot);
        }
      }
      dot = fmaf(-8.0f, xsum, dot);
      // A block with a zero scale contributes nothing, even when x is
      // non-finite, matching the per-element kernels.
      if (super_scale != 0.0f && u6 != 0)
        sum[r] = fmaf(super_scale * (static_cast<float>(u6) * (1.0f / 32.0f)),
                      dot, sum[r]);
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; r++)
  {
    const float total = warp_reduce_sum(sum[r]);
    if (lane == 0 && row0 + r < rows)
      y[row0 + r] = total;
  }
}

extern "C"
{

  __global__ void quant_matvec_int8_blocks_f32_kernel(
      const int8_t *__restrict__ q, const float *__restrict__ scales,
      const float *__restrict__ x, float *__restrict__ y, int rows,
      int blocks_per_row, int cols)
  {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows)
      return;

    float sum = 0.0f;
    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const int full_blocks = min(blocks_per_row, cols >> 5);

    for (int b = 0; b < full_blocks; b++)
    {
      const float s = __ldg(scales + row_block_base + b);
      if (s == 0.0f)
      {
        continue;
      }
      const int8_t *qb = q + (row_block_base + b) * 32;
      const float *xb = x + b * 32;
      if (lane < 8)
      {
        const char4 qv = reinterpret_cast<const char4 *>(qb)[lane];
        const float4 xv = reinterpret_cast<const float4 *>(xb)[lane];
        float dot = static_cast<float>(qv.x) * xv.x;
        dot = fmaf(static_cast<float>(qv.y), xv.y, dot);
        dot = fmaf(static_cast<float>(qv.z), xv.z, dot);
        dot = fmaf(static_cast<float>(qv.w), xv.w, dot);
        sum = fmaf(s, dot, sum);
      }
    }

    for (int b = full_blocks; b < blocks_per_row; b++)
    {
      const int col_base = b * 32;
      const int n = min(32, cols - col_base);
      if (n <= 0)
      {
        break;
      }

      const float s = __ldg(scales + row_block_base + b);
      if (s == 0.0f)
      {
        continue;
      }
      const int8_t *qb = q + (row_block_base + b) * 32;
      for (int i = lane; i < n; i += WARP_SIZE)
      {
        const float xv = __ldg(x + col_base + i);
        const int8_t qv = __ldg(qb + i);
        sum = fmaf(s * static_cast<float>(qv), xv, sum);
      }
    }

    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
      y[row] = warp_sum;
    }
  }

  __global__ void quant_matvec_int8_blocks_f32_xshared_kernel(
      const int8_t *__restrict__ q, const float *__restrict__ scales,
      const float *__restrict__ x, float *__restrict__ y, int rows,
      int blocks_per_row, int cols)
  {
    extern __shared__ float shared_x[];

    const int tid = threadIdx.x;
    for (int i = tid; i < cols; i += blockDim.x)
    {
      shared_x[i] = __ldg(x + i);
    }
    __syncthreads();

    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows)
      return;

    float sum = 0.0f;
    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const int full_blocks = min(blocks_per_row, cols >> 5);

    for (int b = 0; b < full_blocks; b++)
    {
      const float s = __ldg(scales + row_block_base + b);
      if (s == 0.0f)
      {
        continue;
      }
      const int8_t qv = __ldg(q + (row_block_base + b) * 32 + lane);
      sum = fmaf(s * static_cast<float>(qv), shared_x[b * 32 + lane], sum);
    }

    if (full_blocks < blocks_per_row)
    {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem)
      {
        const float s = __ldg(scales + row_block_base + full_blocks);
        if (s != 0.0f)
        {
          const int8_t qv = __ldg(q + (row_block_base + full_blocks) * 32 + lane);
          sum = fmaf(s * static_cast<float>(qv),
                     shared_x[(full_blocks * 32) + lane], sum);
        }
      }
    }

    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
      y[row] = warp_sum;
    }
  }

  // ---------------------------------------------------------------------------
  // Fused multi-segment decode matvec.
  //
  // One launch computes up to 4 quantized matvecs that share the same input
  // vector x (e.g. Wq | gate | Wk | Wv, or FFN Up | Gate). One warp per row;
  // the b-loop is unrolled 8 deep so each lane keeps 8 independent 1-byte
  // weight loads in flight (decode is weight-bandwidth bound and the
  // per-lane 1-byte loads of the xshared kernel are latency-bound).
  //
  // Bit-stability: every output row is computed exactly like
  // quant_matvec_int8_blocks_f32_xshared_kernel would compute it — lane l
  // accumulates elements c = b*32 + l for ascending block b via
  // sum = fmaf(s * (float)q[c], x[c], sum), blocks with s == 0 skipped, and a
  // final warp_reduce_sum. When act != 0 the x vector is applied inline as
  // x[c] = act(xGate[c]) * xUp[c] with the exact expressions the
  // silu_mul/gelu_mul kernels use, so the fused launch is bit-identical to
  // running the activation kernel and then the matvec over its output.
  // ---------------------------------------------------------------------------

#define QMV_MAX_SEGS 4
#define QMV_UNROLL 32
#define QMV_ROWS_PER_BLOCK_DEF 8 // warps per block, one row per warp

  struct QuantMatVecSeg
  {
    const int8_t *q;
    const float *scales;
    float *y;
    int rows;
  };

  // Passed by value as a single kernel parameter (a bare array parameter
  // would decay to a host pointer).
  struct QuantMatVecSegArray
  {
    QuantMatVecSeg seg[QMV_MAX_SEGS];
    int nSegs;
    int totalRows;
  };

  __device__ __forceinline__ float qmv_apply_act(int act, float g, float u)
  {
    if (act == 1) // silu — identical expression to silu_mul_f32_kernel
    {
      const float s = 1.0f / (1.0f + __expf(-g));
      return (g * s) * u;
    }
    if (act == 2) // gelu — identical expression to gelu_mul_f32_kernel
    {
      const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
      const float a = 0.5f * g * (1.0f + static_cast<float>(tanh(static_cast<double>(inner))));
      return a * u;
    }
    return u;
  }

  // Row dot-product with the activation mode compiled in (ACT: 0 none,
  // 1 silu, 2 gelu) so the act == 0 decode path has no per-element branch and
  // unrolls cleanly. Bit-identical to the legacy xshared kernel per row.
  extern "C++" {
  template <int ACT>
  __device__ __forceinline__ void qmv_row_dot(
      const int8_t *__restrict__ q, const float *__restrict__ scales,
      const float *__restrict__ xUp, const float *__restrict__ xGate,
      size_t row_block_base, int full_blocks, int blocksPerRow, int cols,
      int lane, float &sum)
  {
    int b = 0;
    for (; b + QMV_UNROLL <= full_blocks; b += QMV_UNROLL)
    {
      // One coalesced 128B scale load per warp covers QMV_UNROLL blocks; the
      // per-block scale is then broadcast with a shuffle. This keeps the
      // scale stream from doubling the L2 sector traffic (a warp-uniform
      // scalar load per block costs one 32B sector per 32 weight bytes).
      // The shuffled value is bit-identical to a direct load of scales[bb].
      const float sv = __ldg(scales + row_block_base + b + lane);
      int8_t qv[QMV_UNROLL];
      float xv[QMV_UNROLL];
#pragma unroll
      for (int u = 0; u < QMV_UNROLL; u++)
      {
        const size_t bb = row_block_base + b + u;
        const int c = (b + u) * 32 + lane;
        qv[u] = __ldg(q + bb * 32 + lane);
        if (ACT == 0)
          xv[u] = __ldg(xUp + c);
        else
          xv[u] = qmv_apply_act(ACT, __ldg(xGate + c), __ldg(xUp + c));
      }
#pragma unroll
      for (int u = 0; u < QMV_UNROLL; u++)
      {
        const float s = __shfl_sync(0xffffffffu, sv, u);
        if (s != 0.0f)
          sum = fmaf(s * static_cast<float>(qv[u]), xv[u], sum);
      }
    }
    for (; b < full_blocks; b++)
    {
      const float s = __ldg(scales + row_block_base + b);
      if (s == 0.0f)
        continue;
      const int8_t qv = __ldg(q + (row_block_base + b) * 32 + lane);
      const int c = b * 32 + lane;
      const float xv = (ACT == 0) ? __ldg(xUp + c)
                                  : qmv_apply_act(ACT, __ldg(xGate + c), __ldg(xUp + c));
      sum = fmaf(s * static_cast<float>(qv), xv, sum);
    }
    if (full_blocks < blocksPerRow)
    {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem)
      {
        const float s = __ldg(scales + row_block_base + full_blocks);
        if (s != 0.0f)
        {
          const int8_t qv = __ldg(q + (row_block_base + full_blocks) * 32 + lane);
          const int c = (full_blocks * 32) + lane;
          const float xv = (ACT == 0) ? __ldg(xUp + c)
                                      : qmv_apply_act(ACT, __ldg(xGate + c), __ldg(xUp + c));
          sum = fmaf(s * static_cast<float>(qv), xv, sum);
        }
      }
    }
  }

  } // extern "C++"

  __global__ void quant_matvec_int8_blocks_f32_multi_act_kernel(
      QuantMatVecSegArray sa,
      const float *__restrict__ xUp,
      const float *__restrict__ xGate, // may be null when act == 0
      int act,
      int cols,
      int blocksPerRow)
  {
    const QuantMatVecSeg *segs = sa.seg;
    const int nSegs = sa.nSegs;
    const int totalRows = sa.totalRows;

    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp = threadIdx.x / WARP_SIZE;
    const int wpb = blockDim.x / WARP_SIZE;

    // Resolve this warp's global row to (segment, local row).
    const int grow = blockIdx.x * wpb + warp;
    int seg = 0;
    int lrow = grow;
    while (seg < nSegs - 1 && lrow >= segs[seg].rows)
    {
      lrow -= segs[seg].rows;
      seg++;
    }
    if (grow >= totalRows || lrow >= segs[seg].rows)
      return;

    const int8_t *q = segs[seg].q;
    const float *scales = segs[seg].scales;
    const size_t row_block_base = static_cast<size_t>(lrow) * blocksPerRow;
    const int full_blocks = min(blocksPerRow, cols >> 5);

    float sum = 0.0f;
    if (act == 0)
      qmv_row_dot<0>(q, scales, xUp, xGate, row_block_base, full_blocks,
                     blocksPerRow, cols, lane, sum);
    else if (act == 1)
      qmv_row_dot<1>(q, scales, xUp, xGate, row_block_base, full_blocks,
                     blocksPerRow, cols, lane, sum);
    else
      qmv_row_dot<2>(q, scales, xUp, xGate, row_block_base, full_blocks,
                     blocksPerRow, cols, lane, sum);

    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
      segs[seg].y[lrow] = warp_sum;
    }
  }

  __global__ void softmax_rows_optimized_kernel(float *__restrict__ __align__(16)
                                                    data,
                                                int rows, int cols)
  {
    __shared__ float shared_max[8];
    __shared__ float shared_sum[8];

    const int row = blockIdx.x;
    if (row >= rows)
      return;

    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;

    float *row_ptr = data + static_cast<size_t>(row) * cols;
    // The float4 loads need a 16-byte aligned address. The base pointer is
    // 16-byte aligned, so a row starts aligned exactly when its element offset
    // is a multiple of four; rows of widths that are not a multiple of four
    // alternate between aligned and unaligned. Keep the vector path for
    // aligned rows and use scalar loads for the others (including the tail of
    // an aligned row whose width is not a multiple of four).
    const bool vectorized = (static_cast<size_t>(row) * cols & 3) == 0;

    float local_max = -INFINITY;
    for (size_t i = static_cast<size_t>(tid) * 4; i < static_cast<size_t>(cols);
         i += static_cast<size_t>(blockDim.x) * 4)
    {
      if (vectorized && i + 3 < static_cast<size_t>(cols))
      {
        float4 vals = reinterpret_cast<float4 *>(&row_ptr[i])[0];
        local_max =
            fmaxf(local_max, fmaxf(fmaxf(vals.x, vals.y), fmaxf(vals.z, vals.w)));
      }
      else
      {
#pragma unroll
        for (int j = 0; j < 4 && (i + j) < static_cast<size_t>(cols); j++)
        {
          local_max = fmaxf(local_max, row_ptr[i + j]);
        }
      }
    }

    float warp_max = warp_reduce_max(local_max);
    if (lane == 0)
      shared_max[warp] = warp_max;
    __syncthreads();

    if (warp == 0)
    {
      float val = (lane < warps_per_block) ? shared_max[lane] : -INFINITY;
      float block_max = warp_reduce_max(val);
      if (lane == 0)
        shared_max[0] = block_max;
    }
    __syncthreads();

    const float row_max = shared_max[0];

    float local_sum = 0.0f;
    for (size_t i = static_cast<size_t>(tid) * 4; i < static_cast<size_t>(cols);
         i += static_cast<size_t>(blockDim.x) * 4)
    {
      if (vectorized && i + 3 < static_cast<size_t>(cols))
      {
        float4 vals = reinterpret_cast<float4 *>(&row_ptr[i])[0];
        vals.x = __expf(vals.x - row_max);
        vals.y = __expf(vals.y - row_max);
        vals.z = __expf(vals.z - row_max);
        vals.w = __expf(vals.w - row_max);
        local_sum += vals.x + vals.y + vals.z + vals.w;
        reinterpret_cast<float4 *>(&row_ptr[i])[0] = vals;
      }
      else
      {
#pragma unroll
        for (int j = 0; j < 4 && (i + j) < static_cast<size_t>(cols); j++)
        {
          float e = __expf(row_ptr[i + j] - row_max);
          row_ptr[i + j] = e;
          local_sum += e;
        }
      }
    }

    float warp_sum = warp_reduce_sum(local_sum);
    if (lane == 0)
      shared_sum[warp] = warp_sum;
    __syncthreads();

    if (warp == 0)
    {
      float val = (lane < warps_per_block) ? shared_sum[lane] : 0.0f;
      float block_sum = warp_reduce_sum(val);
      if (lane == 0)
        shared_sum[0] = block_sum;
    }
    __syncthreads();

    float inv_sum = 1.0f / (shared_sum[0] + FLT_EPSILON);

    for (size_t i = static_cast<size_t>(tid) * 4; i < static_cast<size_t>(cols);
         i += static_cast<size_t>(blockDim.x) * 4)
    {
      if (vectorized && i + 3 < static_cast<size_t>(cols))
      {
        float4 vals = reinterpret_cast<float4 *>(&row_ptr[i])[0];
        vals.x *= inv_sum;
        vals.y *= inv_sum;
        vals.z *= inv_sum;
        vals.w *= inv_sum;
        reinterpret_cast<float4 *>(&row_ptr[i])[0] = vals;
      }
      else
      {
#pragma unroll
        for (int j = 0; j < 4 && (i + j) < static_cast<size_t>(cols); j++)
        {
          row_ptr[i + j] *= inv_sum;
        }
      }
    }
  }

  __global__ void
  quant_matvec_q4_f32_kernel(const uint8_t *__restrict__ q_data,
                             const uint16_t *__restrict__ scales_f16,
                             const float *__restrict__ x, float *__restrict__ y,
                             int rows, int blocks_per_row, int cols)
  {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows)
      return;

    float sum = 0.0f;
    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const int full_blocks = min(blocks_per_row, cols >> 5);

    for (int b = 0; b < full_blocks; b++)
    {
      const float s = f16_to_f32(__ldg(scales_f16 + row_block_base + b));
      if (s == 0.0f)
      {
        continue;
      }
      const uint8_t *qb = q_data + (row_block_base + b) * 16;
      const uint8_t packed = __ldg(qb + (lane >> 1));
      const int8_t qv = decode_q4_nibble(packed, lane);
      const float xv = __ldg(x + b * 32 + lane);
      sum = fmaf(s * static_cast<float>(qv), xv, sum);
    }

    if (full_blocks < blocks_per_row)
    {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem)
      {
        const float s =
            f16_to_f32(__ldg(scales_f16 + row_block_base + full_blocks));
        if (s != 0.0f)
        {
          const uint8_t *qb = q_data + (row_block_base + full_blocks) * 16;
          const uint8_t packed = __ldg(qb + (lane >> 1));
          const int8_t qv = decode_q4_nibble(packed, lane);
          const float xv = __ldg(x + full_blocks * 32 + lane);
          sum = fmaf(s * static_cast<float>(qv), xv, sum);
        }
      }
    }

    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
      y[row] = warp_sum;
    }
  }

  __global__ void quant_matvec_q4_f32_xshared_kernel(
      const uint8_t *__restrict__ q_data, const uint16_t *__restrict__ scales_f16,
      const float *__restrict__ x, float *__restrict__ y, int rows,
      int blocks_per_row, int cols)
  {
    extern __shared__ float shared_x[];

    const int tid = threadIdx.x;
    for (int i = tid; i < cols; i += blockDim.x)
    {
      shared_x[i] = __ldg(x + i);
    }
    __syncthreads();

    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows)
      return;

    float sum = 0.0f;
    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const int full_blocks = min(blocks_per_row, cols >> 5);

    for (int b = 0; b < full_blocks; b++)
    {
      const float s = f16_to_f32(__ldg(scales_f16 + row_block_base + b));
      if (s == 0.0f)
      {
        continue;
      }
      const uint8_t *qb = q_data + (row_block_base + b) * 16;
      const uint8_t packed = __ldg(qb + (lane >> 1));
      const int8_t qv = decode_q4_nibble(packed, lane);
      sum = fmaf(s * static_cast<float>(qv), shared_x[b * 32 + lane], sum);
    }

    if (full_blocks < blocks_per_row)
    {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem)
      {
        const float s =
            f16_to_f32(__ldg(scales_f16 + row_block_base + full_blocks));
        if (s != 0.0f)
        {
          const uint8_t *qb = q_data + (row_block_base + full_blocks) * 16;
          const uint8_t packed = __ldg(qb + (lane >> 1));
          const int8_t qv = decode_q4_nibble(packed, lane);
          sum = fmaf(s * static_cast<float>(qv),
                     shared_x[(full_blocks * 32) + lane], sum);
        }
      }
    }

    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
      y[row] = warp_sum;
    }
  }

  __global__ void
  quant_matvec_k4_f32_kernel(const uint8_t *__restrict__ q_data,
                             const uint16_t *__restrict__ super_scales_f16,
                             const uint8_t *__restrict__ sub_scales,
                             const float *__restrict__ x, float *__restrict__ y,
                             int rows, int blocks_per_row, int cols)
  {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows)
      return;

    const int super_blocks_per_row = (blocks_per_row + 7) / 8;
    float sum = 0.0f;
    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const size_t row_super_base = static_cast<size_t>(row) * super_blocks_per_row;
    const int full_blocks = min(blocks_per_row, cols >> 5);

    for (int b = 0; b < full_blocks; b++)
    {
      const float super_scale =
          f16_to_f32(__ldg(super_scales_f16 + row_super_base + (b >> 3)));
      const uint8_t u6 = __ldg(sub_scales + row_block_base + b) & 0x3F;
      if (super_scale == 0.0f || u6 == 0)
      {
        continue;
      }
      const float s = super_scale * (static_cast<float>(u6) * (1.0f / 32.0f));
      const uint8_t *qb = q_data + (row_block_base + b) * 16;
      const uint8_t packed = __ldg(qb + (lane >> 1));
      const int8_t qv = decode_q4_nibble(packed, lane);
      const float xv = __ldg(x + b * 32 + lane);
      sum = fmaf(s * static_cast<float>(qv), xv, sum);
    }

    if (full_blocks < blocks_per_row)
    {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem)
      {
        const float super_scale =
            f16_to_f32(__ldg(super_scales_f16 + row_super_base + (full_blocks >> 3)));
        const uint8_t u6 = __ldg(sub_scales + row_block_base + full_blocks) & 0x3F;
        if (super_scale != 0.0f && u6 != 0)
        {
          const float s = super_scale * (static_cast<float>(u6) * (1.0f / 32.0f));
          const uint8_t *qb = q_data + (row_block_base + full_blocks) * 16;
          const uint8_t packed = __ldg(qb + (lane >> 1));
          const int8_t qv = decode_q4_nibble(packed, lane);
          const float xv = __ldg(x + full_blocks * 32 + lane);
          sum = fmaf(s * static_cast<float>(qv), xv, sum);
        }
      }
    }

    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
      y[row] = warp_sum;
    }
  }

  __global__ void quant_matvec_k4_f32_xshared_kernel(
      const uint8_t *__restrict__ q_data,
      const uint16_t *__restrict__ super_scales_f16,
      const uint8_t *__restrict__ sub_scales,
      const float *__restrict__ x, float *__restrict__ y,
      int rows, int blocks_per_row, int cols)
  {
    extern __shared__ float shared_x[];

    const int tid = threadIdx.x;
    for (int i = tid; i < cols; i += blockDim.x)
    {
      shared_x[i] = __ldg(x + i);
    }
    __syncthreads();

    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows)
      return;

    const int super_blocks_per_row = (blocks_per_row + 7) / 8;
    float sum = 0.0f;
    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const size_t row_super_base = static_cast<size_t>(row) * super_blocks_per_row;
    const int full_blocks = min(blocks_per_row, cols >> 5);

    for (int b = 0; b < full_blocks; b++)
    {
      const float super_scale =
          f16_to_f32(__ldg(super_scales_f16 + row_super_base + (b >> 3)));
      const uint8_t u6 = __ldg(sub_scales + row_block_base + b) & 0x3F;
      if (super_scale == 0.0f || u6 == 0)
      {
        continue;
      }
      const float s = super_scale * (static_cast<float>(u6) * (1.0f / 32.0f));
      const uint8_t *qb = q_data + (row_block_base + b) * 16;
      const uint8_t packed = __ldg(qb + (lane >> 1));
      const int8_t qv = decode_q4_nibble(packed, lane);
      sum = fmaf(s * static_cast<float>(qv), shared_x[b * 32 + lane], sum);
    }

    if (full_blocks < blocks_per_row)
    {
      const int rem = cols - (full_blocks << 5);
      if (rem > 0 && lane < rem)
      {
        const float super_scale =
            f16_to_f32(__ldg(super_scales_f16 + row_super_base + (full_blocks >> 3)));
        const uint8_t u6 = __ldg(sub_scales + row_block_base + full_blocks) & 0x3F;
        if (super_scale != 0.0f && u6 != 0)
        {
          const float s = super_scale * (static_cast<float>(u6) * (1.0f / 32.0f));
          const uint8_t *qb = q_data + (row_block_base + full_blocks) * 16;
          const uint8_t packed = __ldg(qb + (lane >> 1));
          const int8_t qv = decode_q4_nibble(packed, lane);
          sum = fmaf(s * static_cast<float>(qv),
                     shared_x[(full_blocks * 32) + lane], sum);
        }
      }
    }

    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
      y[row] = warp_sum;
    }
  }

  __global__ void dequantize_q4_to_f16_kernel(
      const uint8_t *__restrict__ q_data, const uint16_t *__restrict__ scales_f16,
      uint16_t *__restrict__ out_f16, int rows, int blocks_per_row, int cols)
  {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total)
      return;

    const size_t row = idx / cols;
    const int col = static_cast<int>(idx - row * cols);
    const int block = col >> 5; // /32
    const int in_block = col & 31;

    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const float s = f16_to_f32(scales_f16[row_block_base + block]);
    if (s == 0.0f)
    {
      out_f16[idx] = __half_as_ushort(__float2half(0.0f));
      return;
    }

    const uint8_t packed =
        q_data[(row_block_base + block) * 16 + (in_block >> 1)];
    const int8_t qv = decode_q4_nibble(packed, in_block);
    out_f16[idx] = __half_as_ushort(__float2half(s * static_cast<float>(qv)));
  }

  __global__ void
  dequantize_k4_to_f16_kernel(const uint8_t *__restrict__ q_data,
                              const uint16_t *__restrict__ super_scales_f16,
                              const uint8_t *__restrict__ sub_scales,
                              uint16_t *__restrict__ out_f16, int rows,
                              int blocks_per_row, int cols)
  {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total)
      return;

    const size_t row = idx / cols;
    const int col = static_cast<int>(idx - row * cols);
    const int block = col >> 5; // /32
    const int in_block = col & 31;

    const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
    const int super_blocks_per_row = (blocks_per_row + 7) / 8;
    const size_t row_super_base = static_cast<size_t>(row) * super_blocks_per_row;

    const float super_scale =
        f16_to_f32(super_scales_f16[row_super_base + (block / 8)]);
    const uint8_t u6 = sub_scales[row_block_base + block] & 0x3F;
    if (super_scale == 0.0f || u6 == 0)
    {
      out_f16[idx] = __half_as_ushort(__float2half(0.0f));
      return;
    }
    const float s = super_scale * (static_cast<float>(u6) * (1.0f / 32.0f));
    const uint8_t packed =
        q_data[(row_block_base + block) * 16 + (in_block >> 1)];
    const int8_t qv = decode_q4_nibble(packed, in_block);
    out_f16[idx] = __half_as_ushort(__float2half(s * static_cast<float>(qv)));
  }

  __global__ void silu_mul_f32_kernel(const float *__restrict__ gate,
                                      const float *__restrict__ up,
                                      float *__restrict__ out, int n)
  {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(n))
      return;
    const float g = gate[idx];
    const float u = up[idx];
    const float s = 1.0f / (1.0f + __expf(-g));
    out[idx] = (g * s) * u;
  }

  __global__ void gelu_mul_f32_kernel(const float *__restrict__ gate,
                                      const float *__restrict__ up,
                                      float *__restrict__ out, int n)
  {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(n))
      return;
    const float g = gate[idx];
    const float u = up[idx];
    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    const float act = 0.5f * g * (1.0f + static_cast<float>(tanh(static_cast<double>(inner))));
    out[idx] = act * u;
  }

  __global__ void convert_f32_to_f16_kernel(const float *__restrict__ in,
                                            uint16_t *__restrict__ out, int n)
  {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(n))
      return;
    out[idx] = __half_as_ushort(__float2half(in[idx]));
  }

  __device__ __forceinline__ uint16_t f32_to_bf16(float f)
  {
    uint32_t i = __float_as_uint(f);
    uint32_t r = i + 0x7FFF + ((i >> 16) & 1);
    return static_cast<uint16_t>(r >> 16);
  }

  __global__ void convert_f32_to_bf16_kernel(const float *__restrict__ in,
                                             uint16_t *__restrict__ out, int n)
  {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(n))
      return;
    out[idx] = f32_to_bf16(in[idx]);
  }

  __global__ void argmax_rows_f32_kernel(const float *__restrict__ x, int n,
                                         int stride, int *__restrict__ out_idx)
  {
    extern __shared__ unsigned char smem[];
    float *s_val = reinterpret_cast<float *>(smem);
    int *s_idx = reinterpret_cast<int *>(s_val + blockDim.x);

    const float *row = x + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(stride);
    const int tid = threadIdx.x;
    float best_val = -FLT_MAX;
    int best_idx = 0;
    for (size_t i = tid; i < static_cast<size_t>(n); i += blockDim.x)
    {
      const float v = row[i];
      if (v > best_val)
      {
        best_val = v;
        best_idx = static_cast<int>(i);
      }
    }
    s_val[tid] = best_val;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
      if (tid < s)
      {
        const float v = s_val[tid + s];
        const int idx = s_idx[tid + s];
        if (v > s_val[tid] || (v == s_val[tid] && idx < s_idx[tid]))
        {
          s_val[tid] = v;
          s_idx[tid] = idx;
        }
      }
      __syncthreads();
    }
    if (tid == 0)
    {
      out_idx[blockIdx.x] = s_idx[0];
    }
  }

  // Decode attention, split over KV positions (FlashDecoding).
  //
  // One warp owns one (query head, KV chunk) pair. The dot product, the online
  // softmax state and the weighted-V accumulator all stay inside the warp: the
  // accumulator is a per-warp shared-memory row, the softmax scalars are
  // registers, and nothing reaches a block barrier or an output-row
  // read-modify-write inside the position loop. The old kernel paid about 11
  // block barriers and one global read plus write of the output row per KV
  // position.
  //
  // Splitting the scan over blocks is what fills the device. One block per head
  // leaves 16 to 40 blocks on 16 SMs, and a single block walking every position
  // reaches about 1.5% of memory bandwidth.
  //
  // The warps of a block take consecutive query heads of the same chunk, so the
  // query heads sharing a KV head read the same K/V row from L1 instead of each
  // re-reading it from DRAM.
  //
  // `attention_decode_reduce_kernel` merges the per-chunk partials. When the
  // scan fits in one chunk the partial kernel normalises and writes the output
  // row itself, so a short context keeps one launch per layer.
  struct AttnDecodeArgs
  {
    const float *q;
    const uint16_t *cache_k_f16;
    const uint16_t *cache_v_f16;
    const int8_t *cache_k_q8;
    const int8_t *cache_v_q8;
    const float *cache_k_scales;
    const float *cache_v_scales;
    float *out;
    float *part_acc;
    float *part_m;
    float *part_l;
    int pos;
    int start;
    int kv_stride;
    int head_dim;
    int n_head;
    int kv_heads;
    int cache_len;
    float scale;
    float softcap;
    int use_q8_k;
    int use_q8_v;
    int n_chunks;
    // Query heads per KV head when the counts divide, else 0.
    int gqa;
    // Set by the host when this cache wraps: positions are read at
    // `t % cache_len`. Never inferred from `cache_len` here, because a
    // mis-sized cache_len would then silently turn a full cache into a ring
    // that overwrites itself.
    int ring;
    const float *sinks;
    const float *rel_states;
    const float *rel_proj;
    int d_rel;
    int rel_extent;
    const int *pos_ptr;
    int window;
    const float *out_gate;
    int8_t *out_xq;
    float *out_xs;
    int gate_per_head;
    const int *selected_pos;
  };

} // extern "C": the templated decode kernel below cannot carry C linkage

namespace
{

  // Sums `val` over one group of LANES lanes and broadcasts the total to the
  // group. `mask` names the group's lanes and `base_lane` is its first lane, so
  // the shuffles a group issues never name a lane outside it.
  template <int LANES>
  __device__ __forceinline__ float group_reduce_sum(float val, unsigned mask,
                                                    int base_lane)
  {
#pragma unroll
    for (int offset = LANES / 2; offset > 0; offset >>= 1)
    {
      val += __shfl_down_sync(mask, val, offset);
    }
    return __shfl_sync(mask, val, base_lane);
  }

  // Reads the `ELEMS` f16 head dims one lane owns. The lane's window is
  // contiguous (`d0 .. d0 + ELEMS`), so the lanes of a group cover the head row
  // and one vector load per lane per array fetches it.
  template <int ELEMS>
  __device__ __forceinline__ void load_f16_lane(const uint16_t *p,
                                                float (&dst)[ELEMS])
  {
    static_assert(ELEMS == 4, "a decode lane carries 4 f16 head dims");
    const uint2 raw = *reinterpret_cast<const uint2 *>(p);
    dst[0] = f16_to_f32(raw.x & 0xFFFFu);
    dst[1] = f16_to_f32(raw.x >> 16);
    dst[2] = f16_to_f32(raw.y & 0xFFFFu);
    dst[3] = f16_to_f32(raw.y >> 16);
  }

  // The int8 equivalent. Every element a lane owns sits in one 32-element scale
  // block, so the caller passes the block's scale once.
  template <int ELEMS>
  __device__ __forceinline__ void load_q8_lane(const int8_t *p, float scale,
                                               float (&dst)[ELEMS])
  {
    static_assert(ELEMS == 4, "a decode lane carries 4 int8 head dims");
    const uint32_t raw = *reinterpret_cast<const uint32_t *>(p);
#pragma unroll
    for (int byte = 0; byte < 4; byte++)
    {
      dst[byte] = static_cast<float>(
                      static_cast<int8_t>((raw >> (8 * byte)) & 0xFFu)) *
                  scale;
    }
  }

  // The loop is bound by the latency of the dependency chain through the
  // reduce, the softmax scalars and the accumulator, not by issue rate or
  // bandwidth, so two numbers in this kernel are load-bearing.
  // `__launch_bounds__` pins the register budget at 40 so twelve 128-thread
  // blocks stay resident per SM, which is the SM's 48-warp ceiling: dropping to
  // 56 registers costs a third of the warps and 1.4x the time at 8K context on
  // head_dim 128. The position loop below is unrolled two ways for the same
  // reason, so a warp issues the next position's loads before it finishes the
  // reduce of the one in flight. Both are measured on the reference RTX 3050
  // Laptop, and both survive the wider lane shape at the same 40 registers.
  //
  // One reduction group of LANES lanes owns one query head, so a warp runs
  // `WARP_SIZE / LANES` heads, each in its own shared-memory q and accumulator
  // rows. At head_dim 128 a lane covers four head dims and a whole warp serves
  // one head; at head_dim 64 two 16-lane groups serve two heads, which halves
  // the shuffle count per byte and doubles the loads in flight per position.
  //
  // `ELEMS` is how many head dims one lane owns, when the head layout is a
  // compile-time shape (`head_dim == LANES * ELEMS`); the lane's window is then
  // contiguous and each array is read with one vector load. `ELEMS == 0` keeps
  // the runtime strided loop that serves every other head_dim.
  template <int LANES, int ELEMS>
  __launch_bounds__(ATTN_DECODE_WARPS * WARP_SIZE, 12)
  __global__ void attention_decode_partial_kernel(const AttnDecodeArgs a)
  {
    constexpr int HEADS_PER_WARP = WARP_SIZE / LANES;
    constexpr int HEADS_PER_BLOCK = ATTN_DECODE_WARPS * HEADS_PER_WARP;
    constexpr int LANE_ELEMS = ELEMS > 0 ? ELEMS : 1;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp = threadIdx.x / WARP_SIZE;
    const int group = lane / LANES;
    const int sub = lane & (LANES - 1);
    const int d0 = ELEMS > 0 ? sub * ELEMS : sub;
    const int h = blockIdx.y * HEADS_PER_BLOCK + warp * HEADS_PER_WARP + group;
    const int chunk = blockIdx.x;
    // Every lane of a group takes the same `h`, so a group returns as a whole
    // and the group masks below stay uniform.
    if (h >= a.n_head || chunk >= a.n_chunks)
      return;
    // A group that spans the warp names all 32 lanes; shifting by LANES there
    // would be a 32-bit shift by 32.
    const unsigned mask =
        LANES == WARP_SIZE ? 0xFFFFFFFFu
                           : (((1u << LANES) - 1u) << (group * LANES));
    const int base_lane = group * LANES;

    // Chunk `chunk` of `n_chunks` equal contiguous runs over start..=pos. The
    // host keeps n_chunks <= pos - start + 1, so no run is empty and the
    // reduce never sees a partial with a zero sum.
    const int pos = a.pos_ptr ? *a.pos_ptr : a.pos;
    const int start = a.pos_ptr
        ? (a.window > 0 ? max(pos - a.window + 1, 0) : 0)
        : a.start;
    const int total = pos - start + 1;
    const int per = (total + a.n_chunks - 1) / a.n_chunks;
    const int lo = start + chunk * per;
    const int hi = min(lo + per - 1, pos);

    const int kv_head = (h * a.kv_heads) / a.n_head;
    const size_t head_off = static_cast<size_t>(kv_head) * a.head_dim;
    const int scale_stride = a.kv_stride >> 5;
    // The store writes one scale per 32-element block of the whole row, so the
    // block index is taken from the row-wide element index. Indexing per head
    // would only agree when the head dimension is a multiple of 32.
    const bool use_ring = a.ring != 0;
    const bool kq8 = a.use_q8_k != 0;
    const bool vq8 = a.use_q8_v != 0;

    const size_t q_off = static_cast<size_t>(h) * a.head_dim;
    // The query and the weighted-V accumulator live in registers when the lane
    // shape is a compile-time constant. That is not just an addressing saving:
    // accumulating through shared memory puts one position's store and the next
    // position's load of the same element on the dependency chain, which at 8K
    // context costs 15% of the launch. The runtime shapes keep both rows in
    // shared memory, because their length is only known at launch.
    float acc_r[LANE_ELEMS];
    float q_r[LANE_ELEMS];
    if constexpr (ELEMS > 0)
    {
#pragma unroll
      for (int k = 0; k < ELEMS; k++)
      {
        q_r[k] = a.q[q_off + d0 + k];
        acc_r[k] = 0.0f;
      }
    }

    extern __shared__ float sh[];
    const int row = warp * HEADS_PER_WARP + group;
    float *q_s = sh + static_cast<size_t>(row) * a.head_dim;
    float *acc_s =
        sh + static_cast<size_t>(HEADS_PER_BLOCK + row) * a.head_dim;
    if constexpr (ELEMS == 0)
    {
      for (int d = sub; d < a.head_dim; d += LANES)
      {
        q_s[d] = a.q[q_off + d];
        acc_s[d] = 0.0f;
      }
    }

    float m = (a.n_chunks == 1 && a.sinks != nullptr) ? a.sinks[h] : -INFINITY;
    float l = (a.n_chunks == 1 && a.sinks != nullptr) ? 1.0f : 0.0f;

    // Two positions in flight: the loop is bound by the latency of the K load
    // feeding the dot product, so an unrolled pair issues both positions' loads
    // before either reduce and keeps two requests per warp outstanding.
#pragma unroll 2
    for (int t = lo; t <= hi; t++)
    {
      const int cache_pos =
          a.selected_pos != nullptr ? __ldg(a.selected_pos + t)
                                    : (use_ring ? (t % a.cache_len) : t);
      const size_t kv_base =
          static_cast<size_t>(cache_pos) * a.kv_stride + head_off;
      const size_t scale_base = static_cast<size_t>(cache_pos) * scale_stride;

      float dot = 0.0f;
      if constexpr (ELEMS > 0)
      {
        // One 32-element scale block covers a lane's whole window.
        const size_t scale_index = scale_base + ((head_off + d0) >> 5);
        float kvals[ELEMS];
        if (kq8)
        {
          load_q8_lane<ELEMS>(a.cache_k_q8 + kv_base + d0,
                              a.cache_k_scales[scale_index], kvals);
        }
        else
        {
          load_f16_lane<ELEMS>(a.cache_k_f16 + kv_base + d0, kvals);
        }
#pragma unroll
        for (int k = 0; k < ELEMS; k++)
        {
          dot = fmaf(q_r[k], kvals[k], dot);
        }
      }
      else if (kq8)
      {
        for (int d = sub; d < a.head_dim; d += LANES)
        {
          dot = fmaf(q_s[d],
                     static_cast<float>(a.cache_k_q8[kv_base + d]) *
                         a.cache_k_scales[scale_base + ((head_off + d) >> 5)],
                     dot);
        }
      }
      else
      {
        for (int d = sub; d < a.head_dim; d += LANES)
        {
          dot = fmaf(q_s[d], f16_to_f32(a.cache_k_f16[kv_base + d]), dot);
        }
      }

      float s = group_reduce_sum<LANES>(dot, mask, base_lane) * a.scale;
      if (a.rel_states != nullptr)
      {
        const int dist = pos - t;
        if (dist >= 0 && dist < a.rel_extent)
        {
          float bias = 0.0f;
          const float *rs = a.rel_states + static_cast<size_t>(h) * a.d_rel;
          for (int r = sub; r < a.d_rel; r += LANES)
          {
            bias = fmaf(__ldg(rs + r), __ldg(a.rel_proj + static_cast<size_t>(dist) * a.d_rel + r), bias);
          }
          s += group_reduce_sum<LANES>(bias, mask, base_lane);
        }
      }
      if (a.softcap > 0.0f)
      {
        s = tanhf(s / a.softcap) * a.softcap;
      }

      const float m_new = fmaxf(m, s);
      const float alpha = __expf(m - m_new);
      const float beta = __expf(s - m_new);
      l = l * alpha + beta;
      m = m_new;

      if constexpr (ELEMS > 0)
      {
        const size_t scale_index = scale_base + ((head_off + d0) >> 5);
        float vvals[ELEMS];
        if (vq8)
        {
          load_q8_lane<ELEMS>(a.cache_v_q8 + kv_base + d0,
                              a.cache_v_scales[scale_index], vvals);
        }
        else
        {
          load_f16_lane<ELEMS>(a.cache_v_f16 + kv_base + d0, vvals);
        }
#pragma unroll
        for (int k = 0; k < ELEMS; k++)
        {
          acc_r[k] = fmaf(acc_r[k], alpha, beta * vvals[k]);
        }
      }
      else if (vq8)
      {
        for (int d = sub; d < a.head_dim; d += LANES)
        {
          const float vd = static_cast<float>(a.cache_v_q8[kv_base + d]) *
                           a.cache_v_scales[scale_base + ((head_off + d) >> 5)];
          acc_s[d] = fmaf(acc_s[d], alpha, beta * vd);
        }
      }
      else
      {
        for (int d = sub; d < a.head_dim; d += LANES)
        {
          const float vd = f16_to_f32(a.cache_v_f16[kv_base + d]);
          acc_s[d] = fmaf(acc_s[d], alpha, beta * vd);
        }
      }
    }

    if (a.n_chunks == 1)
    {
      const float inv_l = 1.0f / (l + 1e-12f);
      if constexpr (ELEMS > 0)
      {
#pragma unroll
        for (int k = 0; k < ELEMS; k++)
        {
          a.out[q_off + d0 + k] = acc_r[k] * inv_l;
        }
      }
      else
      {
        for (int d = sub; d < a.head_dim; d += LANES)
        {
          a.out[q_off + d] = acc_s[d] * inv_l;
        }
      }
      return;
    }

    const size_t part_row = static_cast<size_t>(h) * a.n_chunks + chunk;
    float *acc_out = a.part_acc + part_row * a.head_dim;
    if constexpr (ELEMS > 0)
    {
#pragma unroll
      for (int k = 0; k < ELEMS; k++)
      {
        acc_out[d0 + k] = acc_r[k];
      }
    }
    else
    {
      for (int d = sub; d < a.head_dim; d += LANES)
      {
        acc_out[d] = acc_s[d];
      }
    }
    if (sub == 0)
    {
      a.part_m[part_row] = m;
      a.part_l[part_row] = l;
    }
  }

  // Positions one lane group keeps in flight per loop trip. Each position's K
  // and V rows are issued before any of the group's reduces, so the memory
  // system sees UNROLL independent requests per group instead of one chain.
  constexpr int SPLIT_UNROLL = 4;

  // The f16 bits of K and V placed in an f32 exponent field with two integer
  // operations per element, instead of a conversion. The result is the f16 value
  // times 2^-112, exactly, subnormals included, so a caller multiplies the other
  // operand of the product by `F16_FIELD_SCALE`. Conversions run at a quarter of
  // the integer rate on this architecture and a row is converted once per query
  // head, so the saving is the loop's largest single cost.
  constexpr float F16_FIELD_SCALE = 0x1p112f;

  __device__ __forceinline__ void unpack_f16x8(const uint4 raw, float (&dst)[8])
  {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
      const int w = static_cast<int>(words[i]);
      dst[2 * i] = __int_as_float(((w << 16) >> 3) & 0x8FFFE000);
      dst[2 * i + 1] = __int_as_float((w >> 3) & 0x8FFFE000);
    }
  }

  __device__ __forceinline__ void unpack_q8x8(const uint2 raw, const float scale,
                                              float (&dst)[8])
  {
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
      const uint32_t word = i < 4 ? raw.x : raw.y;
      dst[i] = static_cast<float>(
                   static_cast<int8_t>((word >> (8 * (i & 3))) & 0xFFu)) *
               scale;
    }
  }

  // Decode attention for head layouts whose rows are read as 8-element
  // vectors. One warp owns one (KV head, up to GH query heads, KV chunk): each
  // K and V row is loaded once and serves all of the warp's query heads, so the
  // heads of a GQA group stop re-reading the same row through L1 and L2.
  //
  // A row of `head_dim` is `head_dim / 8` vectors. LPP lanes (lanes per
  // position) cover it, NV vectors each, so a warp holds `32 / LPP` positions at
  // once, one per lane group. Each group walks its own positions with its own
  // online-softmax state per head; the groups are merged once at the end. The
  // dot product reduces over LPP lanes instead of the warp.
  //
  // The loop is bound by memory traffic, not issue rate, so a lane keeps
  // UNROLL positions of K and V in registers before it reduces any of them,
  // and rescales the softmax once per UNROLL positions to shorten the chain
  // through the accumulator. `__launch_bounds__` allows four 128-thread blocks
  // per SM; more resident warps measured no faster.
  //
  // GH is capped so a lane's q and accumulator registers stay near 64 floats:
  // 4 heads at one vector per lane, 2 at two, 1 at four. The exception is a
  // GQA group of 3 to 8 heads at one vector per lane, which one warp takes
  // whole: on Granite's five-head groups that measured faster at depth than
  // splitting the group across warps, despite the extra registers.
  template <int LPP, int NV, int GH>
  __launch_bounds__(ATTN_DECODE_WARPS * WARP_SIZE, 2)
  __global__ void attention_decode_split_kernel(const AttnDecodeArgs a)
  {
    constexpr int SLOTS = WARP_SIZE / LPP;
    constexpr int U = SPLIT_UNROLL;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int local_warp = threadIdx.x / WARP_SIZE;
    const int head_warps =
        (a.gqa > 0) ? a.kv_heads * ((a.gqa + GH - 1) / GH) : a.n_head;
    const int chunks_per_block =
        head_warps < ATTN_DECODE_WARPS ? ATTN_DECODE_WARPS / head_warps : 1;
    if (chunks_per_block > 1 && local_warp >= chunks_per_block * head_warps)
      return;
    const int warp = chunks_per_block > 1
                         ? (local_warp % head_warps)
                         : (blockIdx.y * ATTN_DECODE_WARPS + local_warp);
    const int slot = lane / LPP;
    const int sub = lane & (LPP - 1);
    const int chunk =
        chunks_per_block > 1
            ? (blockIdx.x * chunks_per_block + local_warp / head_warps)
            : blockIdx.x;

    // `a.gqa` query heads share each KV head, GH to a warp. Layouts where the
    // head counts do not divide (`gqa == 0`) keep one head per warp and map
    // it with the integer ratio.
    int kv_head;
    int first;
    int count;
    if (a.gqa > 0)
    {
      const int per_kv = (a.gqa + GH - 1) / GH;
      kv_head = warp / per_kv;
      first = kv_head * a.gqa + (warp % per_kv) * GH;
      count = min(GH, kv_head * a.gqa + a.gqa - first);
      if (kv_head >= a.kv_heads)
        return;
    }
    else
    {
      kv_head = (warp * a.kv_heads) / a.n_head;
      first = warp;
      count = warp < a.n_head ? 1 : 0;
    }
    // The whole warp shares these, so it returns together and every shuffle
    // below names all 32 lanes.
    if (count <= 0 || chunk >= a.n_chunks)
      return;

    const int pos = a.pos_ptr ? *a.pos_ptr : a.pos;
    const int start = a.pos_ptr
        ? (a.window > 0 ? max(pos - a.window + 1, 0) : 0)
        : a.start;
    const int total = pos - start + 1;
    const int per = (total + a.n_chunks - 1) / a.n_chunks;
    const int lo = start + chunk * per;
    const int hi = min(lo + per - 1, pos);
    const int span = hi - lo + 1;

    const size_t head_off = static_cast<size_t>(kv_head) * a.head_dim;
    const int scale_stride = a.kv_stride >> 5;
    const bool use_ring = a.ring != 0;
    const int cache_mask =
        ((a.cache_len & (a.cache_len - 1)) == 0) ? (a.cache_len - 1) : -1;
    const bool kq8 = a.use_q8_k != 0;
    const bool vq8 = a.use_q8_v != 0;

    // First element of this lane's r-th vector.
    int dim0[NV];
#pragma unroll
    for (int r = 0; r < NV; r++)
      dim0[r] = (r * LPP + sub) * 8;

    // An f16 side is read in its f32 field form (see `unpack_f16x8`), so the
    // other operand carries the compensating factor; a Q8 side is exact.
    const float k_field = kq8 ? 1.0f : F16_FIELD_SCALE;
    const float v_field = vq8 ? 1.0f : F16_FIELD_SCALE;
    float q_r[GH][NV][8];
    float acc[GH][NV][8];
    float m[GH];
    float l[GH];
    float rs_reg[GH];
    MANTLE_PDL_WAIT();
#pragma unroll
    for (int g = 0; g < GH; g++)
    {
      const size_t q_off = static_cast<size_t>(first + (g < count ? g : 0)) * a.head_dim;
#pragma unroll
      for (int r = 0; r < NV; r++)
      {
        const float4 q0 =
            *reinterpret_cast<const float4 *>(a.q + q_off + dim0[r]);
        const float4 q1 =
            *reinterpret_cast<const float4 *>(a.q + q_off + dim0[r] + 4);
        q_r[g][r][0] = q0.x * k_field; q_r[g][r][1] = q0.y * k_field;
        q_r[g][r][2] = q0.z * k_field; q_r[g][r][3] = q0.w * k_field;
        q_r[g][r][4] = q1.x * k_field; q_r[g][r][5] = q1.y * k_field;
        q_r[g][r][6] = q1.z * k_field; q_r[g][r][7] = q1.w * k_field;
#pragma unroll
        for (int k = 0; k < 8; k++)
          acc[g][r][k] = 0.0f;
      }
      // The sink joins the softmax denominator once, so only one lane group
      // seeds it.
      const bool seed_sink = a.n_chunks == 1 && a.sinks != nullptr &&
                             slot == 0 && g < count;
      m[g] = seed_sink ? a.sinks[first + g] : -INFINITY;
      l[g] = seed_sink ? 1.0f : 0.0f;
      rs_reg[g] = (a.rel_states != nullptr && a.d_rel <= LPP && g < count && sub < a.d_rel)
                      ? __ldg(a.rel_states + static_cast<size_t>(first + g) * a.d_rel + sub)
                      : 0.0f;
    }

    for (int base = 0; base < span; base += SLOTS * U)
    {
      uint4 kraw[U][NV];
      uint4 vraw[U][NV];
      float kscale[U][NV];
      float vscale[U][NV];
      bool live[U];
      int tpos[U];
#pragma unroll
      for (int j = 0; j < U; j++)
      {
        const int t = lo + base + j * SLOTS + slot;
        live[j] = t <= hi;
        tpos[j] = live[j] ? t : hi;
        const int cache_pos =
            a.selected_pos != nullptr
                ? __ldg(a.selected_pos + tpos[j])
                : (use_ring ? (cache_mask >= 0 ? (tpos[j] & cache_mask)
                                               : (tpos[j] % a.cache_len))
                            : tpos[j]);
        const size_t kv_base =
            static_cast<size_t>(cache_pos) * a.kv_stride + head_off;
        const size_t scale_base = static_cast<size_t>(cache_pos) * scale_stride;
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
          const size_t scale_index = scale_base + ((head_off + dim0[r]) >> 5);
          if (kq8)
          {
            const uint2 raw = *reinterpret_cast<const uint2 *>(
                a.cache_k_q8 + kv_base + dim0[r]);
            kraw[j][r] = make_uint4(raw.x, raw.y, 0u, 0u);
            kscale[j][r] = a.cache_k_scales[scale_index];
          }
          else
          {
            kraw[j][r] = *reinterpret_cast<const uint4 *>(a.cache_k_f16 +
                                                          kv_base + dim0[r]);
            kscale[j][r] = 1.0f;
          }
          if (vq8)
          {
            const uint2 raw = *reinterpret_cast<const uint2 *>(
                a.cache_v_q8 + kv_base + dim0[r]);
            vraw[j][r] = make_uint4(raw.x, raw.y, 0u, 0u);
            vscale[j][r] = a.cache_v_scales[scale_index];
          }
          else
          {
            vraw[j][r] = *reinterpret_cast<const uint4 *>(a.cache_v_f16 +
                                                          kv_base + dim0[r]);
            vscale[j][r] = 1.0f;
          }
        }
      }

      float s[GH][U];
#pragma unroll
      for (int j = 0; j < U; j++)
      {
        float kv[NV][8];
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
          if (kq8)
            unpack_q8x8(make_uint2(kraw[j][r].x, kraw[j][r].y), kscale[j][r],
                        kv[r]);
          else
            unpack_f16x8(kraw[j][r], kv[r]);
        }
#pragma unroll
        for (int g = 0; g < GH; g++)
        {
          float dot = 0.0f;
#pragma unroll
          for (int r = 0; r < NV; r++)
          {
#pragma unroll
            for (int k = 0; k < 8; k++)
              dot = fmaf(q_r[g][r][k], kv[r][k], dot);
          }
#pragma unroll
          for (int offset = LPP / 2; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset, LPP);
          s[g][j] = dot * a.scale;
        }
      }

      float rp_reg[U];
      if (a.rel_states != nullptr && a.d_rel <= LPP)
      {
#pragma unroll
        for (int j = 0; j < U; j++)
        {
          const int dist = pos - tpos[j];
          rp_reg[j] = (live[j] && dist >= 0 && dist < a.rel_extent && sub < a.d_rel)
                          ? __ldg(a.rel_proj + static_cast<size_t>(dist) * a.d_rel + sub)
                          : 0.0f;
        }
      }

#pragma unroll
      for (int g = 0; g < GH; g++)
      {
        const int h = first + g;
        if (a.rel_states != nullptr && g < count)
        {
          if (a.d_rel <= LPP)
          {
#pragma unroll
            for (int j = 0; j < U; j++)
            {
              float bias = rs_reg[g] * rp_reg[j];
#pragma unroll
              for (int offset = LPP / 2; offset > 0; offset >>= 1)
                bias += __shfl_xor_sync(0xFFFFFFFFu, bias, offset, LPP);
              s[g][j] += bias;
            }
          }
          else
          {
            const float *rs = a.rel_states + static_cast<size_t>(h) * a.d_rel;
#pragma unroll
            for (int j = 0; j < U; j++)
            {
              const int dist = pos - tpos[j];
              float bias = 0.0f;
              if (live[j] && dist >= 0 && dist < a.rel_extent)
              {
                for (int r = sub; r < a.d_rel; r += LPP)
                  bias = fmaf(
                      __ldg(rs + r),
                      __ldg(a.rel_proj + static_cast<size_t>(dist) * a.d_rel + r),
                      bias);
              }
#pragma unroll
              for (int offset = LPP / 2; offset > 0; offset >>= 1)
                bias += __shfl_xor_sync(0xFFFFFFFFu, bias, offset, LPP);
              s[g][j] += bias;
            }
          }
        }
        float batch_max = -INFINITY;
#pragma unroll
        for (int j = 0; j < U; j++)
        {
          if (a.softcap > 0.0f)
            s[g][j] = tanhf(s[g][j] / a.softcap) * a.softcap;
          // A group past the end of the chunk sits out through -inf, which the
          // exponentials below turn into a zero weight.
          if (!live[j])
            s[g][j] = -INFINITY;
          batch_max = fmaxf(batch_max, s[g][j]);
        }
        const float m_new = fmaxf(m[g], batch_max);
        const float alpha = (m_new == -INFINITY) ? 0.0f : __expf(m[g] - m_new);
        l[g] *= alpha;
#pragma unroll
        for (int j = 0; j < U; j++)
        {
          const float w = live[j] ? __expf(s[g][j] - m_new) : 0.0f;
          l[g] += w;
          s[g][j] = w * v_field;
        }
        m[g] = m_new;
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
#pragma unroll
          for (int k = 0; k < 8; k++)
            acc[g][r][k] *= alpha;
        }
      }
#pragma unroll
      for (int j = 0; j < U; j++)
      {
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
          float vv[8];
          if (vq8)
            unpack_q8x8(make_uint2(vraw[j][r].x, vraw[j][r].y), vscale[j][r],
                        vv);
          else
            unpack_f16x8(vraw[j][r], vv);
#pragma unroll
          for (int g = 0; g < GH; g++)
          {
#pragma unroll
            for (int k = 0; k < 8; k++)
              acc[g][r][k] = fmaf(s[g][j], vv[k], acc[g][r][k]);
          }
        }
      }
    }

    // Merge the lane groups' softmax states into group 0. A group that saw no
    // position has m = -inf and contributes nothing.
#pragma unroll
    for (int g = 0; g < GH; g++)
    {
#pragma unroll
      for (int offset = LPP; offset < WARP_SIZE; offset <<= 1)
      {
        const float m_o = __shfl_xor_sync(0xFFFFFFFFu, m[g], offset);
        const float l_o = __shfl_xor_sync(0xFFFFFFFFu, l[g], offset);
        float acc_o[NV][8];
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
#pragma unroll
          for (int k = 0; k < 8; k++)
            acc_o[r][k] = __shfl_xor_sync(0xFFFFFFFFu, acc[g][r][k], offset);
        }
        const float m_new = fmaxf(m[g], m_o);
        if (m_new == -INFINITY)
          continue;
        const float a1 = (m[g] == -INFINITY) ? 0.0f : __expf(m[g] - m_new);
        const float a2 = (m_o == -INFINITY) ? 0.0f : __expf(m_o - m_new);
        l[g] = l[g] * a1 + l_o * a2;
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
#pragma unroll
          for (int k = 0; k < 8; k++)
            acc[g][r][k] = acc[g][r][k] * a1 + acc_o[r][k] * a2;
        }
        m[g] = m_new;
      }
    }
    if (slot != 0)
      return;

    const bool single = a.n_chunks == 1;
    const unsigned slot0_mask =
        (LPP == WARP_SIZE) ? 0xFFFFFFFFu : ((1u << LPP) - 1u);
#pragma unroll
    for (int g = 0; g < GH; g++)
    {
      if (g >= count)
        break;
      const int h = first + g;
      const float inv_l = 1.0f / (l[g] + 1e-12f);
      const size_t part_row = static_cast<size_t>(h) * a.n_chunks + chunk;
      float *dst = single ? a.out + static_cast<size_t>(h) * a.head_dim
                          : a.part_acc + part_row * a.head_dim;
      const float scale_out = single ? inv_l : 1.0f;
      const float gate_head_scale =
          (single && a.out_gate != nullptr && a.gate_per_head != 0)
              ? (1.0f / (1.0f + __expf(-a.out_gate[h])))
              : 1.0f;
#pragma unroll
      for (int r = 0; r < NV; r++)
      {
        const size_t out_off = static_cast<size_t>(h) * a.head_dim + dim0[r];
        float val[8];
#pragma unroll
        for (int k = 0; k < 8; k++)
          val[k] = acc[g][r][k] * scale_out;
        if (single && a.out_gate != nullptr)
        {
          if (a.gate_per_head != 0)
          {
#pragma unroll
            for (int k = 0; k < 8; k++)
              val[k] *= gate_head_scale;
          }
          else
          {
            const float4 g0 =
                *reinterpret_cast<const float4 *>(a.out_gate + out_off);
            const float4 g1 =
                *reinterpret_cast<const float4 *>(a.out_gate + out_off + 4);
            const float gs[8] = {g0.x, g0.y, g0.z, g0.w,
                                 g1.x, g1.y, g1.z, g1.w};
#pragma unroll
            for (int k = 0; k < 8; k++)
              val[k] *= 1.0f / (1.0f + __expf(-gs[k]));
          }
        }
        *reinterpret_cast<float4 *>(dst + dim0[r]) =
            make_float4(val[0], val[1], val[2], val[3]);
        *reinterpret_cast<float4 *>(dst + dim0[r] + 4) =
            make_float4(val[4], val[5], val[6], val[7]);
        if (single && a.out_xq != nullptr)
        {
          float amax = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; k++)
            amax = fmaxf(amax, fabsf(val[k]));
          amax = fmaxf(amax, __shfl_xor_sync(slot0_mask, amax, 1, LPP));
          amax = fmaxf(amax, __shfl_xor_sync(slot0_mask, amax, 2, LPP));
          const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
          const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
          uint32_t p0 = 0;
          uint32_t p1 = 0;
#pragma unroll
          for (int k = 0; k < 4; k++)
          {
            int q0 = 0;
            int q1 = 0;
            if (d > 0.0f)
            {
              q0 = max(-127, min(127, __float2int_rn(val[k] * inv_d)));
              q1 = max(-127, min(127, __float2int_rn(val[k + 4] * inv_d)));
            }
            p0 |= static_cast<uint32_t>(
                      static_cast<uint8_t>(static_cast<int8_t>(q0)))
                  << (8 * k);
            p1 |= static_cast<uint32_t>(
                      static_cast<uint8_t>(static_cast<int8_t>(q1)))
                  << (8 * k);
          }
          *reinterpret_cast<uint2 *>(a.out_xq + out_off) = make_uint2(p0, p1);
          if ((sub & 3) == 0)
            a.out_xs[out_off >> 5] = d;
        }
      }
      if (!single && sub == 0)
      {
        a.part_m[part_row] = m[g];
        a.part_l[part_row] = l[g];
      }
    }
  }

  // `extern "C"` reopens for the exported launchers; everything between the
  // two markers is C++-only.
} // namespace

extern "C"
{

  // Merges the per-chunk partials of one query head with the online softmax
  // merge the chunked scan itself used, in chunk order. One thread per query
  // dim; the chunk scalars are broadcast to every thread.
  __global__ void attention_decode_reduce_kernel(
      const float *__restrict__ part_acc, const float *__restrict__ part_m,
      const float *__restrict__ part_l, const float *__restrict__ sinks,
      float *__restrict__ out, const float *__restrict__ out_gate,
      int8_t *__restrict__ out_xq, float *__restrict__ out_xs, int head_dim,
      int n_chunks, int gate_per_head)
  {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const bool valid = d < head_dim;
    float val = 0.0f;
    if (valid)
    {
      const float *m_row = part_m + static_cast<size_t>(h) * n_chunks;
      const float *l_row = part_l + static_cast<size_t>(h) * n_chunks;
      const float *acc_row =
          part_acc + static_cast<size_t>(h) * n_chunks * head_dim + d;

      float m = sinks ? sinks[h] : -INFINITY;
      float l = sinks ? 1.0f : 0.0f;
      float acc = 0.0f;
      for (int c = 0; c < n_chunks; c++)
      {
        const float m_c = m_row[c];
        // Every chunk covers at least one position, so `m_c` is finite; the
        // guard keeps a zero-length chunk from turning the merge into exp(-inf -
        // -inf) = NaN.
        if (m_c == -INFINITY)
          continue;
        const float l_c = l_row[c];
        const float acc_c = acc_row[static_cast<size_t>(c) * head_dim];
        if (m == -INFINITY)
        {
          m = m_c;
          l = l_c;
          acc = acc_c;
          continue;
        }
        const float m_new = fmaxf(m, m_c);
        const float alpha = __expf(m - m_new);
        const float beta = __expf(m_c - m_new);
        l = l * alpha + l_c * beta;
        acc = acc * alpha + acc_c * beta;
        m = m_new;
      }
      val = acc / (l + 1e-12f);
      if (out_gate != nullptr)
      {
        const float g = gate_per_head
                            ? out_gate[h]
                            : out_gate[static_cast<size_t>(h) * head_dim + d];
        val *= 1.0f / (1.0f + __expf(-g));
      }
      out[static_cast<size_t>(h) * head_dim + d] = val;
    }
    if (out_xq != nullptr && (d & ~31) < head_dim)
    {
      const size_t base = static_cast<size_t>(h) * head_dim;
      const int blk = static_cast<int>((base + d) >> 5);
      mantle_quantize_block_32(val, valid, d & 31, out_xq, out_xs, blk);
    }
  }
  // Batched variant of attention_inner_f16_cache_f32_kernel. One block per
  // (query row, head) pair: blockIdx.x selects the query row and blockIdx.y the
  // head, so a single launch processes `n_tokens` rows. Query row `row` lives
  // at q + row*n_head*head_dim and attends ring positions 0..(start_pos+row)
  // with a zero window start. The per-block body is the same online-softmax
  // recurrence as the single-query kernel, so the result is bit-identical to
  // calling it once per row with pos = start_pos + row and start = 0.
  __global__ void attention_inner_f16_cache_f32_batch_kernel(
      const float *__restrict__ q, const uint16_t *__restrict__ cache_k,
      const uint16_t *__restrict__ cache_v, float *__restrict__ out,
      int n_tokens, int start_pos, int kv_stride, int head_dim, int n_head,
      int kv_heads, int cache_len, float scale, float softcap, int window,
      int ring)
  {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (row >= n_tokens || h >= n_head)
      return;

    const int pos = start_pos + row;
    const int start = window > 0 ? max(pos - window + 1, 0) : 0;
    const int kv_head = (h * kv_heads) / n_head;
    const float *qh = q + ((size_t)row * n_head + h) * head_dim;
    float *out_h = out + ((size_t)row * n_head + h) * head_dim;

    for (int d = tid; d < head_dim; d += blockDim.x)
    {
      out_h[d] = 0.0f;
    }
    __syncthreads();

    __shared__ float partial[256];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;
    __shared__ float s_beta;

    if (tid == 0)
    {
      s_m = -INFINITY;
      s_l = 0.0f;
    }
    __syncthreads();

    const bool use_ring = ring != 0;

    for (int t = start; t <= pos; t++)
    {
      const int cache_pos = use_ring ? (t % cache_len) : t;
      const size_t k_base =
          static_cast<size_t>(cache_pos) * kv_stride + static_cast<size_t>(kv_head) * head_dim;

      float dot_part = 0.0f;
      for (int d = tid; d < head_dim; d += blockDim.x)
      {
        const float kf = f16_to_f32(cache_k[k_base + d]);
        dot_part += qh[d] * kf;
      }
      partial[tid] = dot_part;
      __syncthreads();

      for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
      {
        if (tid < stride)
        {
          partial[tid] += partial[tid + stride];
        }
        __syncthreads();
      }

      if (tid == 0)
      {
        float s = partial[0] * scale;
        if (softcap > 0.0f)
        {
          s = tanhf(s / softcap) * softcap;
        }
        const float m_new = fmaxf(s_m, s);
        s_alpha = __expf(s_m - m_new);
        s_beta = __expf(s - m_new);
        s_l = s_l * s_alpha + s_beta;
        s_m = m_new;
      }
      __syncthreads();

      const size_t v_base =
          static_cast<size_t>(cache_pos) * kv_stride + static_cast<size_t>(kv_head) * head_dim;
      for (int d = tid; d < head_dim; d += blockDim.x)
      {
        const float vf = f16_to_f32(cache_v[v_base + d]);
        out_h[d] = out_h[d] * s_alpha + s_beta * vf;
      }
      __syncthreads();
    }

    for (int d = tid; d < head_dim; d += blockDim.x)
    {
      out_h[d] = out_h[d] / (s_l + 1e-12f);
    }
  }
  // Batched variant of attention_inner_mixed_cache_f32_kernel. Same (query row,
  // head) block mapping and the same online-softmax recurrence as the
  // single-query mixed kernel; query row `row` lives at q +
  // row*n_head*head_dim and attends ring positions 0..(start_pos+row) with a
  // zero window start. Numerically identical to calling the single-query mixed
  // kernel once per row with pos = start_pos + row and start = 0.
  __global__ void attention_inner_mixed_cache_f32_batch_kernel(
      const float *__restrict__ q,
      const uint16_t *__restrict__ cache_k_f16,
      const uint16_t *__restrict__ cache_v_f16,
      const int8_t *__restrict__ cache_k_q8,
      const int8_t *__restrict__ cache_v_q8,
      const float *__restrict__ cache_k_scales,
      const float *__restrict__ cache_v_scales,
      const float *__restrict__ sinks,
      const float *__restrict__ rel_states,
      const float *__restrict__ rel_proj,
      float *__restrict__ out,
      int use_q8_k, int use_q8_v, int n_tokens, int start_pos, int kv_stride,
      int head_dim, int n_head, int kv_heads, int cache_len, float scale,
      float softcap, int window, int ring, int d_rel, int rel_extent)
  {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int warp_count = blockDim.x / WARP_SIZE;

    if (row >= n_tokens || h >= n_head)
      return;

    const int pos = start_pos + row;
    const int start = window > 0 ? max(pos - window + 1, 0) : 0;
    const int kv_head = (h * kv_heads) / n_head;
    const float *qh = q + ((size_t)row * n_head + h) * head_dim;
    float *out_h = out + ((size_t)row * n_head + h) * head_dim;
    const bool use_q8_k_cache = use_q8_k != 0;
    const bool use_q8_v_cache = use_q8_v != 0;
    const bool register_out = head_dim <= blockDim.x;

    float out_acc = 0.0f;

    // Zero out shared/global memory if not using the register optimization
    if (!register_out)
    {
      for (int d = tid; d < head_dim; d += blockDim.x)
      {
        out_h[d] = 0.0f;
      }
      __syncthreads();
    }

    __shared__ float partial[WARP_SIZE];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;
    __shared__ float s_beta;

    if (tid == 0)
    {
      s_m = sinks ? sinks[static_cast<size_t>(row) * n_head + h] : -INFINITY;
      s_l = sinks ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Reusable constants for block-wise indexing. One scale per 32-element
    // block of the whole row, indexed from the row-wide element index.
    const int scale_stride = kv_stride / 32;
    const size_t head_block = static_cast<size_t>(kv_head) * head_dim;

    const bool use_ring = ring != 0;

    for (int t = start; t <= pos; t++)
    {
      const int cache_pos = use_ring ? (t % cache_len) : t;
      const size_t kv_base =
          static_cast<size_t>(cache_pos) * kv_stride + static_cast<size_t>(kv_head) * head_dim;
      const size_t head_scale_base = static_cast<size_t>(cache_pos) * scale_stride;

      // --- 1. Dot Product (Q @ K) ---
      float dot_part = 0.0f;
      if (use_q8_k_cache)
      {
        const int8_t *k_q8 = cache_k_q8 + kv_base;
        for (int d = tid; d < head_dim; d += blockDim.x)
        {
          float k_scale = cache_k_scales[head_scale_base + ((head_block + d) >> 5)];
          dot_part += qh[d] * (static_cast<float>(k_q8[d]) * k_scale);
        }
      }
      else
      {
        const uint16_t *k_f16 = cache_k_f16 + kv_base;
        for (int d = tid; d < head_dim; d += blockDim.x)
        {
          dot_part += qh[d] * f16_to_f32(k_f16[d]);
        }
      }

      // Intra-block reduction for dot product
      dot_part = warp_reduce_sum(dot_part);
      if (lane == 0)
        partial[warp] = dot_part;
      __syncthreads();

      if (warp == 0)
      {
        float block_dot = (lane < warp_count) ? partial[lane] : 0.0f;
        block_dot = warp_reduce_sum(block_dot);
        if (lane == 0)
          partial[0] = block_dot;
      }
      __syncthreads();

      // --- 2. Online Softmax Update ---
      float rel_bias_val = 0.0f;
      if (rel_states != nullptr)
      {
        const int dist = pos - t;
        if (dist >= 0 && dist < rel_extent && warp == 0)
        {
          const float *rs =
              rel_states + (static_cast<size_t>(row) * n_head + h) * d_rel;
          float b = 0.0f;
          for (int r = lane; r < d_rel; r += 32)
          {
            b = fmaf(__ldg(rs + r), __ldg(rel_proj + static_cast<size_t>(dist) * d_rel + r), b);
          }
          rel_bias_val = warp_reduce_sum(b);
        }
      }
      if (tid == 0)
      {
        float s = partial[0] * scale + rel_bias_val;
        if (softcap > 0.0f)
          s = tanhf(s / softcap) * softcap;

        const float m_new = fmaxf(s_m, s);
        s_alpha = __expf(s_m - m_new);
        s_beta = __expf(s - m_new);
        s_l = s_l * s_alpha + s_beta;
        s_m = m_new;
      }
      __syncthreads();

      // --- 3. Weighted Sum (Score @ V) ---
      if (register_out)
      {
        if (tid < head_dim)
        {
          float v_val;
          if (use_q8_v_cache)
          {
            float v_scale = cache_v_scales[head_scale_base + ((head_block + tid) >> 5)];
            v_val = static_cast<float>(cache_v_q8[kv_base + tid]) * v_scale;
          }
          else
          {
            v_val = f16_to_f32(cache_v_f16[kv_base + tid]);
          }
          out_acc = out_acc * s_alpha + s_beta * v_val;
        }
      }
      else
      {
        for (int d = tid; d < head_dim; d += blockDim.x)
        {
          float v_val;
          if (use_q8_v_cache)
          {
            float v_scale = cache_v_scales[head_scale_base + ((head_block + d) >> 5)];
            v_val = static_cast<float>(cache_v_q8[kv_base + d]) * v_scale;
          }
          else
          {
            v_val = f16_to_f32(cache_v_f16[kv_base + d]);
          }
          out_h[d] = out_h[d] * s_alpha + s_beta * v_val;
        }
      }
      __syncthreads();
    }

    // --- 4. Final Normalization ---
    const float inv_l = 1.0f / (s_l + 1e-12f);
    if (register_out)
    {
      if (tid < head_dim)
        out_h[tid] = out_acc * inv_l;
    }
    else
    {
      for (int d = tid; d < head_dim; d += blockDim.x)
      {
        out_h[d] *= inv_l;
      }
    }
  }

  __global__ void logit_softcap_f32_kernel(float *__restrict__ data,
                                           float softcap, int n)
  {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(n))
      return;
    data[idx] = tanhf(data[idx] / softcap) * softcap;
  }

  int mantleCudaSoftmaxRowsF32(float *data, int rows, int cols,
                               cudaStream_t stream)
  {
    if (!data || rows <= 0 || cols <= 0)
      return cudaErrorInvalidValue;
    if (rows > INT_MAX / cols)
      return cudaErrorInvalidValue;

    const int threads = 256;
    dim3 block(threads);
    dim3 grid(rows);

    softmax_rows_optimized_kernel<<<grid, block, 0, stream>>>(data, rows, cols);

    cudaError_t err = cudaGetLastError();
    return (int)err;
  }

  static void qmv_launch_multi(QuantMatVecSegArray sa,
                               const float *xUp, const float *xGate, int act,
                               int cols, int blocksPerRow, cudaStream_t stream)
  {
    const int threads = QMV_ROWS_PER_BLOCK_DEF * WARP_SIZE;
    dim3 block(threads);
    dim3 grid(static_cast<unsigned>(
        (static_cast<size_t>(sa.totalRows) + QMV_ROWS_PER_BLOCK_DEF - 1) /
        QMV_ROWS_PER_BLOCK_DEF));
    quant_matvec_int8_blocks_f32_multi_act_kernel<<<grid, block, 0, stream>>>(
        sa, xUp, xGate, act, cols, blocksPerRow);
  }

  // Legacy single-matvec entry: always uses the original per-lane kernels.
  // Kept for bit-parity tests and as an explicit fallback.
  int mantleCudaQuantMatVecInt8BlocksF32Legacy(const int8_t *q, const float *scales,
                                               const float *x, float *y, int rows,
                                               int blocksPerRow, int cols,
                                               cudaStream_t stream)
  {
    if (!q || !scales || !x || !y || rows <= 0 || blocksPerRow <= 0 || cols <= 0)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const int warps_per_block = threads / WARP_SIZE;
    dim3 block(threads);
    dim3 grid(static_cast<unsigned>(
        (static_cast<size_t>(rows) + warps_per_block - 1) / warps_per_block));
    const size_t shared_x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const bool use_xshared =
        shared_x_bytes > 0 && shared_x_bytes <= QUANT_MATVEC_X_SHARED_LIMIT;
    if (use_xshared)
    {
      quant_matvec_int8_blocks_f32_xshared_kernel<<<grid, block, shared_x_bytes,
                                                    stream>>>(
          q, scales, x, y, rows, blocksPerRow, cols);
    }
    else
    {
      quant_matvec_int8_blocks_f32_kernel<<<grid, block, 0, stream>>>(
          q, scales, x, y, rows, blocksPerRow, cols);
    }
    return (int)cudaGetLastError();
  }

  int mantleCudaQuantMatVecInt8BlocksF32(const int8_t *q, const float *scales,
                                         const float *x, float *y, int rows,
                                         int blocksPerRow, int cols,
                                         cudaStream_t stream)
  {
    if (!q || !scales || !x || !y || rows <= 0 || blocksPerRow <= 0 || cols <= 0)
      return cudaErrorInvalidValue;
    // Route through the fused kernel (single segment, no activation); it is
    // bit-identical to the legacy kernels but keeps wide loads in flight.
    QuantMatVecSegArray sa;
    sa.seg[0] = {q, scales, y, rows};
    sa.nSegs = 1;
    sa.totalRows = rows;
    qmv_launch_multi(sa, x, nullptr, 0, cols, blocksPerRow, stream);
    return (int)cudaGetLastError();
  }

  // Fused multi-segment matvec: segs i in [0, nSegs) all multiply the same
  // xUp [cols] (optionally activated by xGate with act) into their own y.
  // act: 0 = none, 1 = silu, 2 = gelu (applied as act(xGate[c]) * xUp[c]).
  int mantleCudaQuantMatVecInt8BlocksF32Multi(
      const int8_t *q0, const float *s0, float *y0, int rows0,
      const int8_t *q1, const float *s1, float *y1, int rows1,
      const int8_t *q2, const float *s2, float *y2, int rows2,
      const int8_t *q3, const float *s3, float *y3, int rows3,
      int nSegs,
      const float *xUp, const float *xGate, int act,
      int cols, int blocksPerRow, cudaStream_t stream)
  {
    if (nSegs < 1 || nSegs > QMV_MAX_SEGS || !xUp || cols <= 0 || blocksPerRow <= 0)
      return cudaErrorInvalidValue;
    if (act != 0 && !xGate)
      return cudaErrorInvalidValue;
    if (act < 0 || act > 2)
      return cudaErrorInvalidValue;
    const int8_t *qs[QMV_MAX_SEGS] = {q0, q1, q2, q3};
    const float *ss[QMV_MAX_SEGS] = {s0, s1, s2, s3};
    float *ys[QMV_MAX_SEGS] = {y0, y1, y2, y3};
    const int rws[QMV_MAX_SEGS] = {rows0, rows1, rows2, rows3};
    QuantMatVecSegArray sa;
    sa.nSegs = nSegs;
    size_t totalRows = 0;
    for (int i = 0; i < nSegs; i++)
    {
      if (!qs[i] || !ss[i] || !ys[i] || rws[i] <= 0)
        return cudaErrorInvalidValue;
      sa.seg[i] = {qs[i], ss[i], ys[i], rws[i]};
      totalRows += static_cast<size_t>(rws[i]);
    }
    if (totalRows > static_cast<size_t>(INT_MAX))
      return cudaErrorInvalidValue;
    sa.totalRows = static_cast<int>(totalRows);
    qmv_launch_multi(sa, xUp, xGate, act, cols, blocksPerRow, stream);
    return (int)cudaGetLastError();
  }

  int mantleCudaQuantMatVecQ4F32(const uint8_t *qData, const uint16_t *scalesF16,
                                 const float *x, float *y, int rows,
                                 int blocksPerRow, int cols,
                                 cudaStream_t stream)
  {
    if (!qData || !scalesF16 || !x || !y || rows <= 0 || blocksPerRow <= 0 ||
        cols <= 0)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const int warps_per_block = threads / WARP_SIZE;
    dim3 block(threads);
    dim3 grid(static_cast<unsigned>(
        (static_cast<size_t>(rows) + warps_per_block - 1) / warps_per_block));
    const size_t shared_x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const bool use_xshared =
        shared_x_bytes > 0 && shared_x_bytes <= QUANT_MATVEC_X_SHARED_LIMIT;
    if (use_xshared)
    {
      quant_matvec_q4_f32_xshared_kernel<<<grid, block, shared_x_bytes, stream>>>(
          qData, scalesF16, x, y, rows, blocksPerRow, cols);
    }
    else
    {
      quant_matvec_q4_f32_kernel<<<grid, block, 0, stream>>>(
          qData, scalesF16, x, y, rows, blocksPerRow, cols);
    }
    return (int)cudaGetLastError();
  }

  int mantleCudaQuantMatVecK4F32(const uint8_t *qData,
                                  const uint16_t *superScalesF16,
                                  const uint8_t *subScales, const float *x,
                                  float *y, int rows, int blocksPerRow, int cols,
                                  cudaStream_t stream)
  {
    if (!qData || !superScalesF16 || !subScales || !x || !y || rows <= 0 ||
        blocksPerRow <= 0 || cols <= 0)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const int warps_per_block = threads / WARP_SIZE;
    dim3 block(threads);
    // Widths of whole blocks, with nibbles and activations aligned to 16
    // bytes, take the vectorised kernel. Matrices of at least 1024 rows use
    // four rows per warp so each activation load serves four rows; smaller
    // ones, which would launch few warps at four rows each, use one.
    const bool aligned = (reinterpret_cast<uintptr_t>(qData) & 15) == 0 &&
                         (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    if (aligned && static_cast<size_t>(cols) == static_cast<size_t>(blocksPerRow) * 32)
    {
      constexpr int kRowsPerWarp = 4;
      if (rows >= 1024)
      {
        const int rows_per_block = warps_per_block * kRowsPerWarp;
        dim3 grid(static_cast<unsigned>(
            (static_cast<size_t>(rows) + rows_per_block - 1) / rows_per_block));
        quant_matvec_k4_f32_rows_kernel<kRowsPerWarp><<<grid, block, 0, stream>>>(
            qData, superScalesF16, subScales, x, y, rows, blocksPerRow);
      }
      else
      {
        dim3 grid(static_cast<unsigned>(
            (static_cast<size_t>(rows) + warps_per_block - 1) / warps_per_block));
        quant_matvec_k4_f32_rows_kernel<1><<<grid, block, 0, stream>>>(
            qData, superScalesF16, subScales, x, y, rows, blocksPerRow);
      }
      return (int)cudaGetLastError();
    }
    dim3 grid(static_cast<unsigned>(
        (static_cast<size_t>(rows) + warps_per_block - 1) / warps_per_block));
    const size_t shared_x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const bool use_xshared =
        shared_x_bytes > 0 && shared_x_bytes <= QUANT_MATVEC_X_SHARED_LIMIT;
    if (use_xshared)
    {
      quant_matvec_k4_f32_xshared_kernel<<<grid, block, shared_x_bytes, stream>>>(
          qData, superScalesF16, subScales, x, y, rows, blocksPerRow, cols);
    }
    else
    {
      quant_matvec_k4_f32_kernel<<<grid, block, 0, stream>>>(
          qData, superScalesF16, subScales, x, y, rows, blocksPerRow, cols);
    }
    return (int)cudaGetLastError();
  }

  int mantleCudaDequantizeQ4ToF16(const uint8_t *qData, const uint16_t *scalesF16,
                                  uint16_t *outF16, int rows, int blocksPerRow,
                                  int cols, cudaStream_t stream)
  {
    if (!qData || !scalesF16 || !outF16 || rows <= 0 || blocksPerRow <= 0 ||
        cols <= 0)
      return cudaErrorInvalidValue;
    const size_t total = static_cast<size_t>(rows) * cols;
    const int threads = 256;
    // One element per thread over the whole plane, so the block count stays a
    // size_t until it is known to fit the grid.
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > static_cast<size_t>(INT_MAX))
      return cudaErrorInvalidValue;
    dequantize_q4_to_f16_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                                 stream>>>(
        qData, scalesF16, outF16, rows, blocksPerRow, cols);
    return (int)cudaGetLastError();
  }

  int mantleCudaDequantizeK4ToF16(const uint8_t *qData,
                                  const uint16_t *superScalesF16,
                                  const uint8_t *subScales, uint16_t *outF16,
                                  int rows, int blocksPerRow, int cols,
                                  cudaStream_t stream)
  {
    if (!qData || !superScalesF16 || !subScales || !outF16 || rows <= 0 ||
        blocksPerRow <= 0 || cols <= 0)
      return cudaErrorInvalidValue;
    const size_t total = static_cast<size_t>(rows) * cols;
    const int threads = 256;
    // One element per thread over the whole plane, so the block count stays a
    // size_t until it is known to fit the grid.
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > static_cast<size_t>(INT_MAX))
      return cudaErrorInvalidValue;
    dequantize_k4_to_f16_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                                 stream>>>(
        qData, superScalesF16, subScales, outF16, rows, blocksPerRow, cols);
    return (int)cudaGetLastError();
  }

  int mantleCudaSiluMulF32(const float *gate, const float *up, float *out, int n,
                           cudaStream_t stream)
  {
    if (!gate || !up || !out || n <= 0)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const unsigned blocks =
        static_cast<unsigned>((static_cast<size_t>(n) + threads - 1) / threads);
    silu_mul_f32_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, n);
    return (int)cudaGetLastError();
  }

  int mantleCudaGeluMulF32(const float *gate, const float *up, float *out, int n,
                           cudaStream_t stream)
  {
    if (!gate || !up || !out || n <= 0)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const unsigned blocks =
        static_cast<unsigned>((static_cast<size_t>(n) + threads - 1) / threads);
    gelu_mul_f32_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, n);
    return (int)cudaGetLastError();
  }

  int mantleCudaConvertF32ToF16(const float *in, uint16_t *out, int n,
                                cudaStream_t stream)
  {
    if (!in || !out || n <= 0)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const unsigned blocks =
        static_cast<unsigned>((static_cast<size_t>(n) + threads - 1) / threads);
    convert_f32_to_f16_kernel<<<blocks, threads, 0, stream>>>(in, out, n);
    return (int)cudaGetLastError();
  }

  int mantleCudaConvertF32ToBF16(const float *in, uint16_t *out, int n,
                                 cudaStream_t stream)
  {
    if (!in || !out || n <= 0)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const unsigned blocks =
        static_cast<unsigned>((static_cast<size_t>(n) + threads - 1) / threads);
    convert_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(in, out, n);
    return (int)cudaGetLastError();
  }

  int mantleCudaArgMaxRowsF32(const float *x, int rows, int n, int stride,
                              int *outIdx, cudaStream_t stream)
  {
    if (!x || !outIdx || rows <= 0 || n <= 0 || stride < n)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const size_t shmem = threads * (sizeof(float) + sizeof(int));
    argmax_rows_f32_kernel<<<static_cast<unsigned>(rows), threads, shmem,
                             stream>>>(x, n, stride, outIdx);
    return (int)cudaGetLastError();
  }

  int mantleCudaArgMaxF32(const float *x, int n, int *outIdx,
                          cudaStream_t stream)
  {
    return mantleCudaArgMaxRowsF32(x, 1, n, n, outIdx, stream);
  }

  int mantleCudaLogitSoftcapF32(float *data, float softcap, int n,
                                cudaStream_t stream)
  {
    if (!data || n <= 0 || softcap <= 0.0f)
      return cudaErrorInvalidValue;
    const int threads = 256;
    const unsigned blocks =
        static_cast<unsigned>((static_cast<size_t>(n) + threads - 1) / threads);
    logit_softcap_f32_kernel<<<blocks, threads, 0, stream>>>(data, softcap, n);
    return (int)cudaGetLastError();
  }

  // Lanes one reduction group spans for a given head_dim: a group owns one
  // query head, and `WARP_SIZE / lanes` heads share a warp. A 64-dim head over
  // 16 lanes puts two heads in a warp and halves the shuffles per byte; 128 and
  // wider keep the whole warp on one head, which already covers four head dims
  // per lane. Narrower layouts keep the full warp.
  static int decode_lanes(int head_dim)
  {
    if (head_dim >= 128)
      return 32;
    if (head_dim >= 64)
      return 16;
    return 32;
  }

  // Whether the cache can hold every slot a batched launch will read. With the
  // ring the kernel reads slot `t % cacheLen`, so a position past the end is
  // fine and what matters is that the widest scan (the last row's window) does
  // not lap the cache; without it every position is its own slot, so the last
  // row's position has to be resident. The Rust layer checks the same rule with
  // the caller's error message; this keeps a direct caller honest.
  static bool attention_batch_slots_fit(int nTokens, int startPos, int cacheLen,
                                        int window, int ring)
  {
    const long long last = static_cast<long long>(startPos) + nTokens - 1;
    if (ring == 0)
    {
      return last < cacheLen;
    }
    // The kernel's own `start`: a row without a window reads from position 0.
    long long first = 0;
    if (window > 0)
    {
      first = static_cast<long long>(startPos) - (window - 1);
      if (first < 0)
        first = 0;
    }
    return last - first + 1 <= cacheLen;
  }

  // Head dims one lane owns, for a head layout that fits a compile-time shape:
  // the lane's window is then contiguous and each array is read with one 8-byte
  // vector load per lane. Zero keeps the runtime strided loop, which serves every
  // other head_dim. The window needs the row offsets aligned to it, hence the
  // stride check: a 64-dim head over 16 lanes is `sub * 4` f16 from the row
  // start, so the strides have to be a multiple of four elements.
  static int decode_lane_elems(int head_dim, int kv_stride)
  {
    if (head_dim == 64 && kv_stride % 4 == 0)
      return 4;
    return 0;
  }

  // Merges the chunk partials into the output when the scan was split.
  static void launch_decode_reduce(const AttnDecodeArgs &a, cudaStream_t stream)
  {
    if (a.n_chunks > 1)
    {
      const int threads = static_cast<int>(
          ((static_cast<size_t>(a.head_dim) + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE);
      attention_decode_reduce_kernel<<<a.n_head, threads, 0, stream>>>(
          a.part_acc, a.part_m, a.part_l, a.sinks, a.out, a.out_gate,
          a.out_xq, a.out_xs, a.head_dim, a.n_chunks, a.gate_per_head);
    }
  }

  // Launches the split decode attention: one block per (chunk, head group),
  // then the reduce over chunks when the scan was split.
  static void attention_decode_launch(const AttnDecodeArgs &a,
                                     cudaStream_t stream)
  {
    const dim3 block(ATTN_DECODE_WARPS * WARP_SIZE);
    const int elems = decode_lane_elems(a.head_dim, a.kv_stride);
    const int lanes = elems > 0 ? a.head_dim / elems : decode_lanes(a.head_dim);
    const int heads = ATTN_DECODE_WARPS * (WARP_SIZE / lanes);
    const dim3 grid(static_cast<unsigned>(a.n_chunks),
                    static_cast<unsigned>(
                        (static_cast<size_t>(a.n_head) + heads - 1) / heads));
    // The register path keeps both rows off the shared memory, so it asks for
    // none.
    const size_t shmem = elems > 0
                             ? 0
                             : static_cast<size_t>(2) *
                                   static_cast<size_t>(heads) *
                                   static_cast<size_t>(a.head_dim) *
                                   sizeof(float);
    // Rows of 8-element vectors, 16-byte aligned, take the grouped kernel. Its
    // lane shape is the largest power of two of vectors up to a warp, and the
    // rest of the row is folded into extra vectors per lane.
    if (a.head_dim % 8 == 0 && a.kv_stride % 8 == 0 && a.head_dim >= 64 &&
        a.head_dim <= 1024 && (a.head_dim & (a.head_dim - 1)) == 0)
    {
      const int vectors = a.head_dim / 8;
      const int gqa = (a.n_head % a.kv_heads == 0) ? a.n_head / a.kv_heads : 0;
      const int cap = vectors <= 32 ? 4 : (vectors == 64 ? 2 : 1);
      // A whole GQA group of 3 to 8 heads takes one warp when a row is one
      // vector per lane (8 or 16 vectors = head_dim 64 or 128); head_dim >= 256
      // keeps cap <= 4 so registers never spill to local memory.
      const bool wide = (vectors == 8 && gqa > 2 && gqa <= 8) ||
                        (vectors == 16 && gqa == 3);
      const int gh = gqa == 0 ? 1
                     : wide   ? gqa
                     : (gqa >= cap ? cap : (gqa >= 2 ? 2 : 1));
      AttnDecodeArgs split = a;
      split.gqa = gqa;
      const int warps = gqa == 0
                            ? a.n_head
                            : a.kv_heads * ((gqa + gh - 1) / gh);
      const int chunks_per_block =
          warps < ATTN_DECODE_WARPS ? ATTN_DECODE_WARPS / warps : 1;
      const int chunk_blocks =
          (a.n_chunks + chunks_per_block - 1) / chunks_per_block;
      const dim3 split_grid(
          static_cast<unsigned>(chunk_blocks),
          static_cast<unsigned>((warps + ATTN_DECODE_WARPS - 1) /
                                ATTN_DECODE_WARPS));
#define MANTLE_SPLIT_LAUNCH(LPP, NV)                                           \
  do                                                                           \
  {                                                                            \
    if (gh == 4)                                                               \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, NV, 4>,       \
                              split);                                          \
    else if (gh == 2)                                                          \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, NV, 2>,       \
                              split);                                          \
    else                                                                       \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, NV, 1>,       \
                              split);                                          \
  } while (0)
#define MANTLE_SPLIT_WIDE(LPP)                                                 \
  do                                                                           \
  {                                                                            \
    if (gh == 8)                                                               \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, 1, 8>,        \
                              split);                                          \
    else if (gh == 7)                                                          \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, 1, 7>,        \
                              split);                                          \
    else if (gh == 6)                                                          \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, 1, 6>,        \
                              split);                                          \
    else if (gh == 5)                                                          \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, 1, 5>,        \
                              split);                                          \
    else if (gh == 4)                                                          \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, 1, 4>,        \
                              split);                                          \
    else                                                                       \
      (void)mantle_launch_pdl(stream, split_grid, block, 0,                    \
                              attention_decode_split_kernel<LPP, 1, 3>,        \
                              split);                                          \
  } while (0)
      if (wide && vectors == 8)
        MANTLE_SPLIT_WIDE(8);
      else if (wide && vectors == 16)
        MANTLE_SPLIT_WIDE(16);
      else if (wide)
        MANTLE_SPLIT_WIDE(32);
      else if (vectors == 8)
        MANTLE_SPLIT_LAUNCH(8, 1);
      else if (vectors == 16)
        MANTLE_SPLIT_LAUNCH(16, 1);
      else if (vectors == 32)
        MANTLE_SPLIT_LAUNCH(32, 1);
      else if (vectors == 64)
        MANTLE_SPLIT_LAUNCH(32, 2);
      else
        MANTLE_SPLIT_LAUNCH(32, 4);
#undef MANTLE_SPLIT_WIDE
#undef MANTLE_SPLIT_LAUNCH
      launch_decode_reduce(a, stream);
      return;
    }
    if (lanes == 16 && elems == 4)
      attention_decode_partial_kernel<16, 4><<<grid, block, shmem, stream>>>(a);
    else if (lanes == 16)
      attention_decode_partial_kernel<16, 0><<<grid, block, shmem, stream>>>(a);
    else
      attention_decode_partial_kernel<32, 0><<<grid, block, shmem, stream>>>(a);
    launch_decode_reduce(a, stream);
  }

  // Decode attention, f16 cache. One warp per (query head, KV chunk); the
  // partial rows are merged by `attention_decode_reduce_kernel` unless the
  // whole scan fits in one chunk.
  static int launch_attention_inner_f16_cache(
      const float *q, const uint16_t *cacheK, const uint16_t *cacheV, float *out,
      float *partAcc, float *partM, float *partL, const int *posPtr, int pos,
      int start, int window, int kvStride, int headDim, int nHead, int kvHeads,
      int cacheLen, int nChunks, float scale, float softcap, int ring,
      cudaStream_t stream)
  {
    if (!q || !cacheK || !cacheV || !out || kvStride <= 0 || headDim <= 0 ||
        nHead <= 0 || kvHeads <= 0 || cacheLen <= 0 || nChunks < 1 ||
        (nChunks > 1 && (!partAcc || !partM || !partL)))
    {
      return cudaErrorInvalidValue;
    }
    if (posPtr)
    {
      if (window < 0)
        return cudaErrorInvalidValue;
    }
    else
    {
      if (pos < 0 || start < 0 || start > pos || nChunks > pos - start + 1)
        return cudaErrorInvalidValue;
      // A wrapping scan longer than the cache reads slots it has already
      // overwritten, so the host has to size the ring.
      if (ring != 0 && pos - start + 1 > cacheLen)
        return cudaErrorInvalidValue;
    }
    AttnDecodeArgs a{};
    a.q = q;
    a.cache_k_f16 = cacheK;
    a.cache_v_f16 = cacheV;
    a.out = out;
    a.part_acc = partAcc;
    a.part_m = partM;
    a.part_l = partL;
    a.pos = pos;
    a.start = start;
    a.kv_stride = kvStride;
    a.head_dim = headDim;
    a.n_head = nHead;
    a.kv_heads = kvHeads;
    a.cache_len = cacheLen;
    a.scale = scale;
    a.softcap = softcap;
    a.n_chunks = nChunks;
    a.ring = ring;
    a.pos_ptr = posPtr;
    a.window = window;
    attention_decode_launch(a, stream);
    return (int)cudaGetLastError();
  }

  int mantleCudaAttentionInnerF16CacheF32(
      const float *q, const uint16_t *cacheK, const uint16_t *cacheV, float *out,
      float *partAcc, float *partM, float *partL, int pos, int start,
      int kvStride, int headDim, int nHead, int kvHeads, int cacheLen,
      int nChunks, float scale, float softcap, int ring, cudaStream_t stream)
  {
    return launch_attention_inner_f16_cache(
        q, cacheK, cacheV, out, partAcc, partM, partL, nullptr, pos, start, 0,
        kvStride, headDim, nHead, kvHeads, cacheLen, nChunks, scale, softcap,
        ring, stream);
  }

  int mantleCudaAttentionInnerF16CacheF32Dev(
      const float *q, const uint16_t *cacheK, const uint16_t *cacheV, float *out,
      float *partAcc, float *partM, float *partL, const int *posPtr, int window,
      int kvStride, int headDim, int nHead, int kvHeads, int cacheLen,
      int nChunks, float scale, float softcap, int ring, cudaStream_t stream)
  {
    if (!posPtr)
      return cudaErrorInvalidValue;
    return launch_attention_inner_f16_cache(
        q, cacheK, cacheV, out, partAcc, partM, partL, posPtr, 0, 0, window,
        kvStride, headDim, nHead, kvHeads, cacheLen, nChunks, scale, softcap,
        ring, stream);
  }

  // Decode attention, mixed f16/Q8 cache, with optional sinks and relative-position bias.
  static int launch_attention_decode_mixed_biased(
      const float *q, const uint16_t *cacheKF16, const uint16_t *cacheVF16,
      const int8_t *cacheKQ8, const int8_t *cacheVQ8, const float *cacheKScales,
      const float *cacheVScales, const float *sinks, const float *relStates,
      const float *relProj, float *out, int useQ8K, int useQ8V,
      float *partAcc, float *partM, float *partL, const int *posPtr, int pos,
      int start, int window, int kvStride, int headDim, int nHead, int kvHeads,
      int cacheLen, int nChunks, float scale, float softcap, int ring, int dRel,
      int relExtent, cudaStream_t stream)
  {
    if (!q || !out || kvStride <= 0 || headDim <= 0 || nHead <= 0 ||
        kvHeads <= 0 || cacheLen <= 0 || nChunks < 1 ||
        (nChunks > 1 && (!partAcc || !partM || !partL)))
    {
      return cudaErrorInvalidValue;
    }
    if ((relStates != nullptr) != (relProj != nullptr) ||
        (relStates != nullptr && (dRel <= 0 || relExtent <= 0)))
    {
      return cudaErrorInvalidValue;
    }
    if (posPtr)
    {
      if (window < 0)
        return cudaErrorInvalidValue;
    }
    else
    {
      if (pos < 0 || start < 0 || start > pos || nChunks > pos - start + 1)
        return cudaErrorInvalidValue;
      if (ring != 0 && pos - start + 1 > cacheLen)
        return cudaErrorInvalidValue;
    }
    if (useQ8K)
    {
      if (!cacheKQ8 || !cacheKScales)
        return cudaErrorInvalidValue;
    }
    else if (!cacheKF16)
    {
      return cudaErrorInvalidValue;
    }
    if (useQ8V)
    {
      if (!cacheVQ8 || !cacheVScales)
        return cudaErrorInvalidValue;
    }
    else if (!cacheVF16)
    {
      return cudaErrorInvalidValue;
    }
    AttnDecodeArgs a{};
    a.q = q;
    a.cache_k_f16 = cacheKF16;
    a.cache_v_f16 = cacheVF16;
    a.cache_k_q8 = cacheKQ8;
    a.cache_v_q8 = cacheVQ8;
    a.cache_k_scales = cacheKScales;
    a.cache_v_scales = cacheVScales;
    a.out = out;
    a.part_acc = partAcc;
    a.part_m = partM;
    a.part_l = partL;
    a.pos = pos;
    a.start = start;
    a.kv_stride = kvStride;
    a.head_dim = headDim;
    a.n_head = nHead;
    a.kv_heads = kvHeads;
    a.cache_len = cacheLen;
    a.scale = scale;
    a.softcap = softcap;
    a.use_q8_k = useQ8K;
    a.use_q8_v = useQ8V;
    a.n_chunks = nChunks;
    a.ring = ring;
    a.sinks = sinks;
    a.rel_states = relStates;
    a.rel_proj = relProj;
    a.d_rel = dRel;
    a.rel_extent = relExtent;
    a.pos_ptr = posPtr;
    a.window = window;
    attention_decode_launch(a, stream);
    return (int)cudaGetLastError();
  }

  int mantleCudaAttentionDecodeMixedBiasedF32(
      const float *q, const uint16_t *cacheKF16, const uint16_t *cacheVF16,
      const int8_t *cacheKQ8, const int8_t *cacheVQ8, const float *cacheKScales,
      const float *cacheVScales, const float *sinks, const float *relStates,
      const float *relProj, float *out, int useQ8K, int useQ8V,
      float *partAcc, float *partM, float *partL, int pos, int start,
      int kvStride, int headDim, int nHead, int kvHeads, int cacheLen,
      int nChunks, float scale, float softcap, int ring, int dRel,
      int relExtent, cudaStream_t stream)
  {
    return launch_attention_decode_mixed_biased(
        q, cacheKF16, cacheVF16, cacheKQ8, cacheVQ8, cacheKScales, cacheVScales,
        sinks, relStates, relProj, out, useQ8K, useQ8V, partAcc, partM, partL,
        nullptr, pos, start, 0, kvStride, headDim, nHead, kvHeads, cacheLen,
        nChunks, scale, softcap, ring, dRel, relExtent, stream);
  }

  int mantleCudaAttentionDecodeMixedBiasedF32Dev(
      const float *q, const uint16_t *cacheKF16, const uint16_t *cacheVF16,
      const int8_t *cacheKQ8, const int8_t *cacheVQ8, const float *cacheKScales,
      const float *cacheVScales, const float *sinks, const float *relStates,
      const float *relProj, float *out, int useQ8K, int useQ8V,
      float *partAcc, float *partM, float *partL, const int *posPtr, int window,
      int kvStride, int headDim, int nHead, int kvHeads, int cacheLen,
      int nChunks, float scale, float softcap, int ring, int dRel,
      int relExtent, cudaStream_t stream)
  {
    if (!posPtr)
      return cudaErrorInvalidValue;
    return launch_attention_decode_mixed_biased(
        q, cacheKF16, cacheVF16, cacheKQ8, cacheVQ8, cacheKScales, cacheVScales,
        sinks, relStates, relProj, out, useQ8K, useQ8V, partAcc, partM, partL,
        posPtr, 0, 0, window, kvStride, headDim, nHead, kvHeads, cacheLen,
        nChunks, scale, softcap, ring, dRel, relExtent, stream);
  }

  int mantleCudaAttentionDecodeMixedBiasedEpilogueF32(
      const AttnDecodeArgs *args, cudaStream_t stream)
  {
    if (!args)
      return cudaErrorInvalidValue;
    const AttnDecodeArgs &a = *args;
    if (!a.q || !a.out || a.kv_stride <= 0 || a.head_dim <= 0 || a.n_head <= 0 ||
        a.kv_heads <= 0 || a.cache_len <= 0 || a.n_chunks < 1 ||
        (a.n_chunks > 1 && (!a.part_acc || !a.part_m || !a.part_l)))
      return cudaErrorInvalidValue;
    if (a.out_xq && (!a.out_xs || (a.head_dim & 31) != 0 || a.head_dim < 64 ||
                     a.head_dim > 1024 || (a.head_dim & (a.head_dim - 1)) != 0 ||
                     (a.kv_stride & 7) != 0))
      return cudaErrorInvalidValue;
    if ((a.rel_states != nullptr) != (a.rel_proj != nullptr) ||
        (a.rel_states != nullptr && (a.d_rel <= 0 || a.rel_extent <= 0)))
      return cudaErrorInvalidValue;
    if (a.selected_pos != nullptr &&
        (a.pos_ptr != nullptr || a.ring != 0 || a.start != 0 ||
         a.rel_states != nullptr || a.pos >= a.cache_len))
      return cudaErrorInvalidValue;
    if (a.pos_ptr)
    {
      if (a.window < 0)
        return cudaErrorInvalidValue;
    }
    else
    {
      if (a.pos < 0 || a.start < 0 || a.start > a.pos ||
          a.n_chunks > a.pos - a.start + 1)
        return cudaErrorInvalidValue;
      if (a.ring != 0 && a.pos - a.start + 1 > a.cache_len)
        return cudaErrorInvalidValue;
    }
    if (a.use_q8_k ? (!a.cache_k_q8 || !a.cache_k_scales) : !a.cache_k_f16)
      return cudaErrorInvalidValue;
    if (a.use_q8_v ? (!a.cache_v_q8 || !a.cache_v_scales) : !a.cache_v_f16)
      return cudaErrorInvalidValue;
    AttnDecodeArgs copy = a;
    copy.gqa = 0;
    attention_decode_launch(copy, stream);
    return (int)cudaGetLastError();
  }

  // Decode attention, mixed f16/Q8 cache. The Q8 sides are dequantized in the
  // position loop from the per-block scales the store writes.
  int mantleCudaAttentionInnerMixedCacheF32(
      const float *q, const uint16_t *cacheKF16, const uint16_t *cacheVF16,
      const int8_t *cacheKQ8, const int8_t *cacheVQ8, const float *cacheKScales,
      const float *cacheVScales, float *out, int useQ8K, int useQ8V,
      float *partAcc, float *partM, float *partL, int pos, int start,
      int kvStride, int headDim, int nHead, int kvHeads, int cacheLen,
      int nChunks, float scale, float softcap, int ring, cudaStream_t stream)
  {
    return mantleCudaAttentionDecodeMixedBiasedF32(
        q, cacheKF16, cacheVF16, cacheKQ8, cacheVQ8, cacheKScales, cacheVScales,
        nullptr, nullptr, nullptr, out, useQ8K, useQ8V, partAcc, partM, partL,
        pos, start, kvStride, headDim, nHead, kvHeads, cacheLen, nChunks,
        scale, softcap, ring, 0, 0, stream);
  }

  int mantleCudaAttentionInnerF16CacheF32Batch(
      const float *q, const uint16_t *cacheK, const uint16_t *cacheV,
      float *out, int nTokens, int startPos, int kvStride, int headDim,
      int nHead, int kvHeads, int cacheLen, float scale, float softcap,
      int window, int ring, cudaStream_t stream)
  {
    if (!q || !cacheK || !cacheV || !out || nTokens <= 0 || startPos < 0 ||
        kvStride <= 0 || headDim <= 0 || nHead <= 0 || kvHeads <= 0 ||
        cacheLen <= 0)
    {
      return cudaErrorInvalidValue;
    }
    if (!attention_batch_slots_fit(nTokens, startPos, cacheLen, window, ring))
    {
      return cudaErrorInvalidValue;
    }
    const int threads = 256;
    dim3 block(threads);
    // grid.x is the query row (large limit), grid.y the head (small).
    dim3 grid(nTokens, nHead);
    attention_inner_f16_cache_f32_batch_kernel<<<grid, block, 0, stream>>>(
        q, cacheK, cacheV, out, nTokens, startPos, kvStride, headDim, nHead,
        kvHeads, cacheLen, scale, softcap, window, ring);
    return (int)cudaGetLastError();
  }

  int mantleCudaAttentionBatchMixedBiasedF32(
      const float *q, const uint16_t *cacheKF16, const uint16_t *cacheVF16,
      const int8_t *cacheKQ8, const int8_t *cacheVQ8, const float *cacheKScales,
      const float *cacheVScales, const float *sinks, const float *relStates,
      const float *relProj, float *out, int useQ8K, int useQ8V,
      int nTokens, int startPos, int kvStride, int headDim, int nHead,
      int kvHeads, int cacheLen, float scale, float softcap,
      int window, int ring, int dRel, int relExtent, cudaStream_t stream)
  {
    if (!q || !out || nTokens <= 0 || startPos < 0 || kvStride <= 0 ||
        headDim <= 0 || nHead <= 0 || kvHeads <= 0 || cacheLen <= 0)
    {
      return cudaErrorInvalidValue;
    }
    if ((relStates != nullptr) != (relProj != nullptr) ||
        (relStates != nullptr && (dRel <= 0 || relExtent <= 0)))
    {
      return cudaErrorInvalidValue;
    }
    if (!attention_batch_slots_fit(nTokens, startPos, cacheLen, window, ring))
    {
      return cudaErrorInvalidValue;
    }
    if (useQ8K)
    {
      if (!cacheKQ8 || !cacheKScales)
        return cudaErrorInvalidValue;
    }
    else if (!cacheKF16)
    {
      return cudaErrorInvalidValue;
    }
    if (useQ8V)
    {
      if (!cacheVQ8 || !cacheVScales)
        return cudaErrorInvalidValue;
    }
    else if (!cacheVF16)
    {
      return cudaErrorInvalidValue;
    }

    const int threads = 256;
    dim3 block(threads);
    dim3 grid(nTokens, nHead);
    attention_inner_mixed_cache_f32_batch_kernel<<<grid, block, 0, stream>>>(
        q, cacheKF16, cacheVF16, cacheKQ8, cacheVQ8, cacheKScales, cacheVScales,
        sinks, relStates, relProj, out, useQ8K, useQ8V, nTokens, startPos,
        kvStride, headDim, nHead, kvHeads, cacheLen, scale, softcap, window,
        ring, dRel, relExtent);
    return (int)cudaGetLastError();
  }

  int mantleCudaAttentionInnerMixedCacheF32Batch(
      const float *q, const uint16_t *cacheKF16, const uint16_t *cacheVF16,
      const int8_t *cacheKQ8, const int8_t *cacheVQ8, const float *cacheKScales,
      const float *cacheVScales, float *out, int useQ8K, int useQ8V,
      int nTokens, int startPos, int kvStride, int headDim, int nHead,
      int kvHeads, int cacheLen, float scale, float softcap,
      int window, int ring, cudaStream_t stream)
  {
    return mantleCudaAttentionBatchMixedBiasedF32(
        q, cacheKF16, cacheVF16, cacheKQ8, cacheVQ8, cacheKScales, cacheVScales,
        nullptr, nullptr, nullptr, out, useQ8K, useQ8V, nTokens, startPos,
        kvStride, headDim, nHead, kvHeads, cacheLen, scale, softcap, window,
        ring, 0, 0, stream);
  }
}
