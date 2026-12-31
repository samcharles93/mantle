#include <climits>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kv_fp4.h"
#include "pdl.h"
#include "quant_act.h"
#include "reduce_utils.cuh"
#include "rope.h"

// Kernels used to keep the fused attention pipeline fully on the device:
//   1. apply_rope_f32_inplace: rotary positional embedding, in-place on
//      [nHead, headDim] F32 tensor, using a pre-uploaded F64 inv_freq table.
//   2. store_kv_f16_row: F32 -> F16 conversion of one KV vector, written
//      at cachePos * kvStride in the device KV cache.
//   3. store_kv_q8_row_broadcast: absmax Q8 quantization of one KV vector,
//      with one scale per 32-element block of the row.

extern "C" {

// One block per head. Each thread handles multiple (i) pairs.
__global__ void apply_rope_f32_inplace_kernel(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    int pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads)
{
  const int head = blockIdx.x;
  if (head < n_heads) {
    const int tid = threadIdx.x;
    float* xh = x + (size_t)head * head_dim;
    MANTLE_PDL_WAIT();
    for (size_t i = tid; i < (size_t)half; i += blockDim.x) {
      float c, s;
      rope_sincosf((double)pos, inv_freq[i], &s, &c);
      c *= attn_scale;
      s *= attn_scale;
      const size_t i0 = i;
      const size_t i1 = i + half;
      float x0 = xh[i0];
      float x1 = xh[i1];
      xh[i0] = x0 * c - x1 * s;
      xh[i1] = x0 * s + x1 * c;
    }
  }
  MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaApplyRoPEInplaceF32(
    float* x,
    const double* inv_freq,
    int pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads,
    cudaStream_t stream)
{
  if (!x || !inv_freq || head_dim <= 0 || half <= 0 || n_heads <= 0) {
    return cudaErrorInvalidValue;
  }
  if (half * 2 > head_dim) {
    return cudaErrorInvalidValue;
  }
  if (attn_scale == 0.0f) attn_scale = 1.0f;
  int block = 128;
  if (half < 128) block = 64;
  if (half < 64) block = 32;
  return mantle_launch_pdl(
      stream, n_heads, block, 0, apply_rope_f32_inplace_kernel,
      x, inv_freq, pos, attn_scale, head_dim, half, n_heads);
}

// One block. Each thread converts multiple elements.
__global__ void store_kv_f16_row_kernel(
    uint16_t* __restrict__ cache,
    const float* __restrict__ src,
    int cache_pos,
    int kv_stride)
{
  const int tid = threadIdx.x;
  uint16_t* dst = cache + (size_t)cache_pos * (size_t)kv_stride;
  MANTLE_PDL_WAIT();
  for (size_t i = tid; i < (size_t)kv_stride; i += blockDim.x) {
    __half h = __float2half(src[i]);
    dst[i] = __half_as_ushort(h);
  }
  MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaStoreKVF16Row(
    uint16_t* cache,
    const float* src,
    int cache_pos,
    int kv_stride,
    cudaStream_t stream)
{
  if (!cache || !src || cache_pos < 0 || kv_stride <= 0) {
    return cudaErrorInvalidValue;
  }
  int block = 256;
  if (kv_stride < 256) block = 128;
  if (kv_stride < 128) block = 64;
  return mantle_launch_pdl(
      stream, 1, block, 0, store_kv_f16_row_kernel,
      cache, src, cache_pos, kv_stride);
}

// Q8 row quantizer. One warp owns one 32-element block of the row: lane `l`
// reads element `block * 32 + l`, the absmax reduce is a shuffle, and only that
// block's scale is written, so an outlier head cannot flatten the range of the
// heads beside it. `scale = absmax / 127` (0 when the block is all zeros) and
// each element is rounded toward zero-symmetric half-up, as the host does.
__device__ __forceinline__ void quantize_block_q8(
    int8_t* __restrict__ qdst,
    float* __restrict__ sdst,
    const float* __restrict__ src,
    int block,
    int kv_stride,
    int lane)
{
  mantle_quantize_kv_block_q8(qdst, sdst, src, block, kv_stride, lane);
}

__global__ void store_kv_q8_row_broadcast_kernel(
    int8_t* __restrict__ q_cache,
    float* __restrict__ scales,
    const float* __restrict__ src,
    int cache_pos,
    int kv_stride,
    int blocks_per_row)
{
  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  int8_t* qdst = q_cache + (size_t)cache_pos * (size_t)kv_stride;
  float* sdst = scales + (size_t)cache_pos * (size_t)blocks_per_row;
  MANTLE_PDL_WAIT();
  for (int block = threadIdx.x >> 5; block < blocks_per_row; block += warps) {
    quantize_block_q8(qdst, sdst, src, block, kv_stride, lane);
  }
  MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaStoreKVQ8RowBroadcast(
    int8_t* q_cache,
    float* scales,
    const float* src,
    int cache_pos,
    int kv_stride,
    int blocks_per_row,
    cudaStream_t stream)
{
  if (!q_cache || !scales || !src || cache_pos < 0 || kv_stride <= 0 ||
      blocks_per_row <= 0) {
    return cudaErrorInvalidValue;
  }
  return mantle_launch_pdl(
      stream, 1, 256, 0, store_kv_q8_row_broadcast_kernel,
      q_cache, scales, src, cache_pos, kv_stride, blocks_per_row);
}

// One launch applies RoPE in place to both the Q tensor [nHeadsQ, headDim]
// and the K tensor [nHeadsK, headDim] (grid = nHeadsQ + nHeadsK). Per-element
// math is identical to apply_rope_f32_inplace_kernel, so results are
// bit-identical to two separate launches.
__global__ void apply_rope_f32_pair_kernel(
    float* __restrict__ xQ,
    float* __restrict__ xK,
    const double* __restrict__ inv_freq,
    int pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads_q,
    int n_heads_k)
{
  const int head = blockIdx.x;
  float* x;
  int h;
  if (head < n_heads_q) {
    x = xQ;
    h = head;
  } else {
    x = xK;
    h = head - n_heads_q;
  }
  const int tid = threadIdx.x;
  float* xh = x + (size_t)h * head_dim;
  MANTLE_PDL_WAIT();
  for (size_t i = tid; i < (size_t)half; i += blockDim.x) {
    float c, s;
    rope_sincosf((double)pos, inv_freq[i], &s, &c);
    c *= attn_scale;
    s *= attn_scale;
    const size_t i0 = i;
    const size_t i1 = i + half;
    float x0 = xh[i0];
    float x1 = xh[i1];
    xh[i0] = x0 * c - x1 * s;
    xh[i1] = x0 * s + x1 * c;
  }
  MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaApplyRoPEPairF32(
    float* xQ,
    float* xK,
    const double* inv_freq,
    int pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads_q,
    int n_heads_k,
    cudaStream_t stream)
{
  if (!xQ || !xK || !inv_freq || head_dim <= 0 || half <= 0 || n_heads_q <= 0 || n_heads_k <= 0) {
    return cudaErrorInvalidValue;
  }
  if (half * 2 > head_dim) {
    return cudaErrorInvalidValue;
  }
  if (attn_scale == 0.0f) attn_scale = 1.0f;
  size_t total_heads = (size_t)n_heads_q + n_heads_k;
  if (total_heads > (size_t)INT_MAX) {
    return cudaErrorInvalidValue;
  }
  int block = 128;
  if (half < 128) block = 64;
  if (half < 64) block = 32;
  return mantle_launch_pdl(
      stream, (unsigned)total_heads, block, 0, apply_rope_f32_pair_kernel,
      xQ, xK, inv_freq, pos, attn_scale, head_dim, half, n_heads_q, n_heads_k);
}

// One launch writes both the K and V f16 rows (grid = 2: block 0 -> K,
// block 1 -> V). Per-element conversion is identical to store_kv_f16_row_kernel.
__global__ void store_kv_pair_f16_kernel(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const int* pos_ptr,
    int cache_len,
    int cache_pos,
    int kv_stride)
{
  uint16_t* cache = (blockIdx.x == 0) ? k_cache : v_cache;
  const float* src = (blockIdx.x == 0) ? k_src : v_src;
  const int tid = threadIdx.x;
  MANTLE_PDL_WAIT();
  const int slot = pos_ptr ? (*pos_ptr % cache_len) : cache_pos;
  uint16_t* dst = cache + (size_t)slot * (size_t)kv_stride;
  for (size_t i = tid; i < (size_t)kv_stride; i += blockDim.x) {
    __half h = __float2half(src[i]);
    dst[i] = __half_as_ushort(h);
  }
  MANTLE_PDL_TRIGGER();
}

static __host__ int launch_store_kv_pairs_f16(
    uint16_t* k_cache,
    uint16_t* v_cache,
    const float* k_src,
    const float* v_src,
    const int* pos_ptr,
    int cache_len,
    int cache_pos,
    int kv_stride,
    cudaStream_t stream)
{
  if (!k_cache || !v_cache || !k_src || !v_src || kv_stride <= 0 ||
      (pos_ptr ? cache_len <= 0 : cache_pos < 0)) {
    return cudaErrorInvalidValue;
  }
  int block = 256;
  if (kv_stride < 256) block = 128;
  if (kv_stride < 128) block = 64;
  return mantle_launch_pdl(
      stream, 2, block, 0, store_kv_pair_f16_kernel,
      k_cache, v_cache, k_src, v_src, pos_ptr, cache_len, cache_pos, kv_stride);
}

__host__ int mantleCudaStoreKVPairsF16(
    uint16_t* k_cache,
    uint16_t* v_cache,
    const float* k_src,
    const float* v_src,
    int cache_pos,
    int kv_stride,
    cudaStream_t stream)
{
  return launch_store_kv_pairs_f16(
      k_cache, v_cache, k_src, v_src, nullptr, 1, cache_pos, kv_stride, stream);
}

__host__ int mantleCudaStoreKVPairsF16Dev(
    uint16_t* k_cache,
    uint16_t* v_cache,
    const float* k_src,
    const float* v_src,
    const int* pos_ptr,
    int cache_len,
    int kv_stride,
    cudaStream_t stream)
{
  if (!pos_ptr) {
    return cudaErrorInvalidValue;
  }
  return launch_store_kv_pairs_f16(
      k_cache, v_cache, k_src, v_src, pos_ptr, cache_len, 0, kv_stride, stream);
}

// One launch quantizes and stores both the K and V q8 rows (grid = 2:
// block 0 -> K, block 1 -> V). Each warp owns one 32-element block, so the
// derived scale, the quantized bytes and the block scale strip are identical to
// two separate store_kv_q8_row_broadcast_kernel launches.
__global__ void store_kv_pair_q8_row_broadcast_kernel(
    int8_t* __restrict__ k_q_cache,
    float* __restrict__ k_scales,
    int8_t* __restrict__ v_q_cache,
    float* __restrict__ v_scales,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const int* pos_ptr,
    int cache_len,
    int cache_pos,
    int kv_stride,
    int blocks_per_row)
{
  int8_t* q_cache = (blockIdx.x == 0) ? k_q_cache : v_q_cache;
  float* scales = (blockIdx.x == 0) ? k_scales : v_scales;
  const float* src = (blockIdx.x == 0) ? k_src : v_src;

  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  MANTLE_PDL_WAIT();
  const int slot = pos_ptr ? (*pos_ptr % cache_len) : cache_pos;
  int8_t* qdst = q_cache + (size_t)slot * (size_t)kv_stride;
  float* sdst = scales + (size_t)slot * (size_t)blocks_per_row;
  for (int block = threadIdx.x >> 5; block < blocks_per_row; block += warps) {
    quantize_block_q8(qdst, sdst, src, block, kv_stride, lane);
  }
  MANTLE_PDL_TRIGGER();
}

static __host__ int launch_store_kv_pairs_q8_row_broadcast(
    int8_t* k_q_cache,
    float* k_scales,
    int8_t* v_q_cache,
    float* v_scales,
    const float* k_src,
    const float* v_src,
    const int* pos_ptr,
    int cache_len,
    int cache_pos,
    int kv_stride,
    int blocks_per_row,
    cudaStream_t stream)
{
  if (!k_q_cache || !k_scales || !v_q_cache || !v_scales || !k_src || !v_src ||
      kv_stride <= 0 || blocks_per_row <= 0 ||
      (pos_ptr ? cache_len <= 0 : cache_pos < 0)) {
    return cudaErrorInvalidValue;
  }
  return mantle_launch_pdl(
      stream, 2, 256, 0, store_kv_pair_q8_row_broadcast_kernel,
      k_q_cache, k_scales, v_q_cache, v_scales, k_src, v_src,
      pos_ptr, cache_len, cache_pos, kv_stride, blocks_per_row);
}

__host__ int mantleCudaStoreKVPairsQ8RowBroadcast(
    int8_t* k_q_cache,
    float* k_scales,
    int8_t* v_q_cache,
    float* v_scales,
    const float* k_src,
    const float* v_src,
    int cache_pos,
    int kv_stride,
    int blocks_per_row,
    cudaStream_t stream)
{
  return launch_store_kv_pairs_q8_row_broadcast(
      k_q_cache, k_scales, v_q_cache, v_scales, k_src, v_src,
      nullptr, 1, cache_pos, kv_stride, blocks_per_row, stream);
}

__host__ int mantleCudaStoreKVPairsQ8RowBroadcastDev(
    int8_t* k_q_cache,
    float* k_scales,
    int8_t* v_q_cache,
    float* v_scales,
    const float* k_src,
    const float* v_src,
    const int* pos_ptr,
    int cache_len,
    int kv_stride,
    int blocks_per_row,
    cudaStream_t stream)
{
  if (!pos_ptr) {
    return cudaErrorInvalidValue;
  }
  return launch_store_kv_pairs_q8_row_broadcast(
      k_q_cache, k_scales, v_q_cache, v_scales, k_src, v_src,
      pos_ptr, cache_len, 0, kv_stride, blocks_per_row, stream);
}

// Rows row0..n_rows of K and V into a q8 cache in one launch, one block per
// (row, K or V) with blockIdx.y selecting V. Every row goes through
// quantize_block_q8 exactly as the single-row store does, so the bytes and
// scales are identical to n_rows - row0 store_kv_pair_q8_row_broadcast
// launches.
__global__ void store_kv_q8_rows_kernel(
    int8_t* __restrict__ k_q_cache,
    float* __restrict__ k_scales,
    int8_t* __restrict__ v_q_cache,
    float* __restrict__ v_scales,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int start_pos,
    int row0,
    int kv_stride,
    int blocks_per_row,
    int modulo_len)
{
  const int row = row0 + blockIdx.x;
  const bool is_v = blockIdx.y == 1;
  int8_t* q_cache = is_v ? v_q_cache : k_q_cache;
  float* scales = is_v ? v_scales : k_scales;
  const float* src = (is_v ? v : k) + (size_t)row * (size_t)kv_stride;
  // Summed wide, as in store_kv_f16_rows: start_pos runs to INT_MAX.
  const size_t slot = ((size_t)start_pos + (size_t)row) % (size_t)modulo_len;
  int8_t* qdst = q_cache + slot * (size_t)kv_stride;
  float* sdst = scales + slot * (size_t)blocks_per_row;
  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  for (int block = threadIdx.x >> 5; block < blocks_per_row; block += warps) {
    quantize_block_q8(qdst, sdst, src, block, kv_stride, lane);
  }
}

__host__ int mantleCudaStoreKVQ8Rows(
    int8_t* k_q_cache,
    float* k_scales,
    int8_t* v_q_cache,
    float* v_scales,
    const float* k,
    const float* v,
    int start_pos,
    int row0,
    int n_rows,
    int kv_stride,
    int blocks_per_row,
    int modulo_len,
    cudaStream_t stream)
{
  if (!k_q_cache || !k_scales || !v_q_cache || !v_scales || !k || !v || start_pos < 0 ||
      row0 < 0 || n_rows <= row0 || kv_stride <= 0 || blocks_per_row <= 0 ||
      (int64_t)blocks_per_row * 32 < kv_stride || modulo_len <= 0 ||
      n_rows - row0 > modulo_len) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(n_rows - row0, 2);
  store_kv_q8_rows_kernel<<<grid, 256, 0, stream>>>(
      k_q_cache, k_scales, v_q_cache, v_scales, k, v, start_pos, row0, kv_stride,
      blocks_per_row, modulo_len);
  return cudaGetLastError();
}

// Deinterleave fused [q_0 | gate_0 | q_1 | gate_1 | ...] into contiguous q and
// gate tensors of [n_head, head_dim].
__global__ void split_fused_q_gate_f32_kernel(
    float* __restrict__ q,
    float* __restrict__ gate,
    const float* __restrict__ fused,
    int n_head,
    int head_dim)
{
  const size_t total = (size_t)n_head * (size_t)head_dim;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total) {
    const size_t head = idx / (size_t)head_dim;
    const size_t d = idx % (size_t)head_dim;
    const size_t base = head * (size_t)(2 * head_dim);
    MANTLE_PDL_WAIT();
    q[idx] = fused[base + d];
    gate[idx] = fused[base + (size_t)head_dim + d];
  }
  MANTLE_PDL_TRIGGER();
}

__host__ int mantleCudaSplitFusedQGateF32(
    float* q,
    float* gate,
    const float* fused,
    int n_head,
    int head_dim,
    cudaStream_t stream)
{
  if (!q || !gate || !fused || n_head <= 0 || head_dim <= 0) {
    return cudaErrorInvalidValue;
  }
  const size_t total = (size_t)n_head * (size_t)head_dim;
  constexpr int kBlock = 256;
  const size_t grid = (total + kBlock - 1) / kBlock;
  return mantle_launch_pdl(
      stream, (unsigned)grid, kBlock, 0, split_fused_q_gate_f32_kernel,
      q, gate, fused, n_head, head_dim);
}

// Excise one disjoint chunk [src_pos, src_pos + count) -> [dst_pos, dst_pos + count)
// of an F16 KV cache. Values copy verbatim; keys rotate by R(-delta) with unit
// attention factor when inv_freq != nullptr and half > 0.
__global__ void excise_kv_f16_chunk_kernel(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const double* __restrict__ inv_freq,
    int dst_pos,
    int src_pos,
    int count,
    int delta,
    int kv_heads,
    int head_dim,
    int half)
{
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  if (row >= count || head >= kv_heads) return;
  const int tid = threadIdx.x;
  const size_t src_base =
      ((size_t)(src_pos + row) * (size_t)kv_heads + (size_t)head) * (size_t)head_dim;
  const size_t dst_base =
      ((size_t)(dst_pos + row) * (size_t)kv_heads + (size_t)head) * (size_t)head_dim;

  for (int d = tid; d < head_dim; d += blockDim.x) {
    v_cache[dst_base + d] = v_cache[src_base + d];
  }
  if (!inv_freq || half <= 0 || delta == 0) {
    for (int d = tid; d < head_dim; d += blockDim.x) {
      k_cache[dst_base + d] = k_cache[src_base + d];
    }
    return;
  }
  const double neg_delta = -static_cast<double>(delta);
  for (int i = tid; i < half; i += blockDim.x) {
    float s, c;
    rope_sincosf(neg_delta, inv_freq[i], &s, &c);
    const float x0 = __half2float(__ushort_as_half(k_cache[src_base + i]));
    const float x1 = __half2float(__ushort_as_half(k_cache[src_base + i + half]));
    float y0 = x0 * c - x1 * s;
    float y1 = x0 * s + x1 * c;
    y0 = fminf(fmaxf(y0, -65504.0f), 65504.0f);
    y1 = fminf(fmaxf(y1, -65504.0f), 65504.0f);
    k_cache[dst_base + i] = __half_as_ushort(__float2half(y0));
    k_cache[dst_base + i + half] = __half_as_ushort(__float2half(y1));
  }
  for (int d = 2 * half + tid; d < head_dim; d += blockDim.x) {
    k_cache[dst_base + d] = k_cache[src_base + d];
  }
}

__host__ int mantleCudaExciseKVF16(
    uint16_t* k_cache,
    uint16_t* v_cache,
    const double* inv_freq,
    int cut_start,
    int cut_end,
    int cur_len,
    int kv_heads,
    int head_dim,
    int half,
    cudaStream_t stream)
{
  if (!k_cache || !v_cache || cut_start < 0 || cut_end <= cut_start ||
      cur_len < cut_end || kv_heads <= 0 || head_dim <= 0 || half < 0 ||
      half * 2 > head_dim) {
    return cudaErrorInvalidValue;
  }
  if (half > 0 && !inv_freq) {
    return cudaErrorInvalidValue;
  }
  const int tail_len = cur_len - cut_end;
  if (tail_len == 0) return cudaSuccess;
  const int delta = cut_end - cut_start;
  int block = 128;
  if (head_dim <= 64) block = 64;
  if (head_dim <= 32) block = 32;
  // Launch in stream-ordered chunks of size <= delta so [dst, dst+count) and
  // [src, src+count) are strictly disjoint without allocating temporary VRAM.
  for (int off = 0; off < tail_len; off += delta) {
    const int count = (tail_len - off < delta) ? (tail_len - off) : delta;
    dim3 grid(count, kv_heads);
    excise_kv_f16_chunk_kernel<<<grid, block, 0, stream>>>(
        k_cache, v_cache, inv_freq, cut_start + off, cut_end + off, count,
        delta, kv_heads, head_dim, half);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

// Excise one disjoint chunk [src_pos, src_pos + count) -> [dst_pos, dst_pos + count)
// of a per-32-block Q8 KV cache. Values copy verbatim; keys dequantize into
// dynamic shared memory, rotate by R(-delta), and re-quantize via
// `mantle_quantize_kv_block_q8`.
__global__ void excise_kv_q8_chunk_kernel(
    int8_t* __restrict__ k_q,
    float* __restrict__ k_scales,
    int8_t* __restrict__ v_q,
    float* __restrict__ v_scales,
    const double* __restrict__ inv_freq,
    int dst_pos,
    int src_pos,
    int count,
    int delta,
    int kv_heads,
    int head_dim,
    int half,
    int blocks_per_row)
{
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  if (row >= count) return;
  const int tid = threadIdx.x;
  const int kv_stride = kv_heads * head_dim;
  const size_t src_row = (size_t)(src_pos + row);
  const size_t dst_row = (size_t)(dst_pos + row);
  const size_t src_off = src_row * (size_t)kv_stride;
  const size_t dst_off = dst_row * (size_t)kv_stride;
  const size_t src_s = src_row * (size_t)blocks_per_row;
  const size_t dst_s = dst_row * (size_t)blocks_per_row;

  for (int j = tid; j < kv_stride; j += blockDim.x) {
    v_q[dst_off + j] = v_q[src_off + j];
  }
  for (int b = tid; b < blocks_per_row; b += blockDim.x) {
    v_scales[dst_s + b] = v_scales[src_s + b];
  }

  if (!inv_freq || half <= 0 || delta == 0) {
    for (int j = tid; j < kv_stride; j += blockDim.x) {
      k_q[dst_off + j] = k_q[src_off + j];
    }
    for (int b = tid; b < blocks_per_row; b += blockDim.x) {
      k_scales[dst_s + b] = k_scales[src_s + b];
    }
    return;
  }

  for (int j = tid; j < kv_stride; j += blockDim.x) {
    const float sc = k_scales[src_s + (j >> 5)];
    smem[j] = static_cast<float>(k_q[src_off + j]) * sc;
  }
  __syncthreads();

  const double neg_delta = -static_cast<double>(delta);
  const int total_pairs = kv_heads * half;
  for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
    const int head = idx / half;
    const int i = idx - head * half;
    float s, c;
    rope_sincosf(neg_delta, inv_freq[i], &s, &c);
    const int base = head * head_dim;
    const float x0 = smem[base + i];
    const float x1 = smem[base + i + half];
    smem[base + i] = x0 * c - x1 * s;
    smem[base + i + half] = x0 * s + x1 * c;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int warps = blockDim.x >> 5;
  int8_t* qdst = k_q + dst_off;
  float* sdst = k_scales + dst_s;
  for (int b = tid >> 5; b < blocks_per_row; b += warps) {
    mantle_quantize_kv_block_q8(qdst, sdst, smem, b, kv_stride, lane);
  }
}

__host__ int mantleCudaExciseKVQ8(
    int8_t* k_q,
    float* k_scales,
    int8_t* v_q,
    float* v_scales,
    const double* inv_freq,
    int cut_start,
    int cut_end,
    int cur_len,
    int kv_heads,
    int head_dim,
    int half,
    int blocks_per_row,
    cudaStream_t stream)
{
  if (!k_q || !k_scales || !v_q || !v_scales || cut_start < 0 ||
      cut_end <= cut_start || cur_len < cut_end || kv_heads <= 0 ||
      head_dim <= 0 || half < 0 || half * 2 > head_dim || blocks_per_row <= 0) {
    return cudaErrorInvalidValue;
  }
  if (half > 0 && !inv_freq) {
    return cudaErrorInvalidValue;
  }
  const int kv_stride = kv_heads * head_dim;
  if ((int64_t)blocks_per_row * 32 < kv_stride) {
    return cudaErrorInvalidValue;
  }
  const size_t smem_bytes = (size_t)kv_stride * sizeof(float);
  if (smem_bytes > 48 * 1024) {
    return cudaErrorInvalidValue;
  }
  const int tail_len = cur_len - cut_end;
  if (tail_len == 0) return cudaSuccess;
  const int delta = cut_end - cut_start;
  for (int off = 0; off < tail_len; off += delta) {
    const int count = (tail_len - off < delta) ? (tail_len - off) : delta;
    excise_kv_q8_chunk_kernel<<<count, 256, smem_bytes, stream>>>(
        k_q, k_scales, v_q, v_scales, inv_freq, cut_start + off, cut_end + off,
        count, delta, kv_heads, head_dim, half, blocks_per_row);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

// Single-pass exact FP32 attention over up to two contiguous key ranges
// [r0_lo, r0_hi) and [r1_lo, r1_hi) per query row (used by D1 `set` / `state` /
// `prompt` masks on full_attention layers). One warp owns one (q_row, q_head).
__global__ void attention_ranges_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    const int* __restrict__ ranges,
    int n,
    int n_head,
    int kv_heads,
    int head_dim,
    float scale,
    float softcap)
{
  const int h = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  if (h >= n_head || row >= n) return;

  const int group = (n_head / kv_heads > 0) ? (n_head / kv_heads) : 1;
  const int kv_h = h / group;
  const int q_dim = n_head * head_dim;
  const int kv_stride = kv_heads * head_dim;

  const int r0_lo = ranges[row * 4 + 0];
  const int r0_hi = ranges[row * 4 + 1];
  const int r1_lo = ranges[row * 4 + 2];
  const int r1_hi = ranges[row * 4 + 3];

  const float* q_ptr = q + (size_t)row * q_dim + (size_t)h * head_dim;
  float* out_ptr = out + (size_t)row * q_dim + (size_t)h * head_dim;

  // Up to 512 head_dim -> at most 16 elements per lane.
  float q_reg[16];
  float acc[16];
  int elem_count = 0;
  for (int d = lane; d < head_dim; d += 32) {
    q_reg[elem_count] = q_ptr[d];
    acc[elem_count] = 0.0f;
    elem_count++;
  }

  float m = -INFINITY;
  float l = 0.0f;

  const int bounds[2][2] = {{r0_lo, r0_hi}, {r1_lo, r1_hi}};
  for (int seg = 0; seg < 2; ++seg) {
    const int lo = bounds[seg][0];
    const int hi = bounds[seg][1];
    for (int kv = lo; kv < hi; ++kv) {
      const float* k_ptr = k + (size_t)kv * kv_stride + (size_t)kv_h * head_dim;
      const float* v_ptr = v + (size_t)kv * kv_stride + (size_t)kv_h * head_dim;
      float dot = 0.0f;
      for (int i = 0; i < elem_count; ++i) {
        dot = fmaf(q_reg[i], k_ptr[lane + i * 32], dot);
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
      }
      float s = dot * scale;
      if (softcap > 0.0f) {
        s = tanhf(s / softcap) * softcap;
      }
      float new_m = fmaxf(m, s);
      float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
      float p = expf(s - new_m);
      l = l * alpha + p;
      for (int i = 0; i < elem_count; ++i) {
        acc[i] = fmaf(p, v_ptr[lane + i * 32], acc[i] * alpha);
      }
      m = new_m;
    }
  }

  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  for (int i = 0; i < elem_count; ++i) {
    out_ptr[lane + i * 32] = acc[i] * inv_l;
  }
}

__host__ int mantleCudaAttentionRangesF32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const int* ranges,
    int n,
    int n_head,
    int kv_heads,
    int head_dim,
    float scale,
    float softcap,
    cudaStream_t stream)
{
  if (!q || !k || !v || !out || !ranges || n <= 0 || n_head <= 0 ||
      kv_heads <= 0 || head_dim <= 0 || head_dim > 512) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(n_head, n);
  attention_ranges_f32_kernel<<<grid, 32, 0, stream>>>(
      q, k, v, out, ranges, n, n_head, kv_heads, head_dim, scale, softcap);
  return cudaGetLastError();
}

} // extern "C"

namespace {

constexpr int FP4_WARPS_PER_BLOCK = 4;

template <int E, bool FORWARD>
__global__ void hadamard_heads_f32_kernel(
    float* __restrict__ x,
    int n_heads_total)
{
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int head = blockIdx.x * FP4_WARPS_PER_BLOCK + warp;
  if (head < n_heads_total) {
    float* xh = x + static_cast<size_t>(head) * (32 * E);
    float v[E];
    const int base = lane * E;
    MANTLE_PDL_WAIT();
#pragma unroll
    for (int i = 0; i < E; i++) {
      v[i] = xh[base + i];
    }
    fp4_rotate_head_warp<E, FORWARD>(v, lane);
#pragma unroll
    for (int i = 0; i < E; i++) {
      xh[base + i] = v[i];
    }
  }
  MANTLE_PDL_TRIGGER();
}

template <int E>
__global__ void hadamard_out_epilogue_f32_kernel(
    float* __restrict__ attn,
    const float* __restrict__ gate,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int n_head,
    int gate_per_head)
{
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * FP4_WARPS_PER_BLOCK + warp;
  if (h < n_head) {
    constexpr int HD = 32 * E;
    const size_t head_off = static_cast<size_t>(h) * HD;
    float* ah = attn + head_off;
    float v[E];
    const int base = lane * E;
    MANTLE_PDL_WAIT();
#pragma unroll
    for (int i = 0; i < E; i++) {
      v[i] = ah[base + i];
    }
    fp4_rotate_head_warp<E, false>(v, lane);
    if (gate != nullptr) {
      if (gate_per_head != 0) {
        const float gs = 1.0f / (1.0f + __expf(-gate[h]));
#pragma unroll
        for (int i = 0; i < E; i++) {
          v[i] *= gs;
        }
      } else {
        const float* gh = gate + head_off + base;
#pragma unroll
        for (int i = 0; i < E; i++) {
          v[i] *= 1.0f / (1.0f + __expf(-gh[i]));
        }
      }
    }
#pragma unroll
    for (int i = 0; i < E; i++) {
      ah[base + i] = v[i];
    }
    if (xq != nullptr) {
      // One 32-element Q8 block spans `32 / E` consecutive lanes (32, 16, 8, 4, 2).
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < E; i++) {
        amax = fmaxf(amax, fabsf(v[i]));
      }
      constexpr int LANES_PER_Q8 = 32 / E;
#pragma unroll
      for (int s = LANES_PER_Q8 / 2; s > 0; s >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
      }
      const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
      const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
      int8_t* xqh = xq + head_off + base;
#pragma unroll
      for (int i = 0; i < E; i++) {
        const int q = d > 0.0f ? max(-127, min(127, __float2int_rn(v[i] * inv_d))) : 0;
        xqh[i] = static_cast<int8_t>(q);
      }
      if ((lane & (LANES_PER_Q8 - 1)) == 0) {
        xs[(head_off + base) >> 5] = d;
      }
    }
  }
  MANTLE_PDL_TRIGGER();
}

template <int E>
__global__ void store_kv_pairs_fp4_kernel(
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    uint8_t* __restrict__ v_scales,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    float* __restrict__ q_inplace,
    const int* pos_ptr,
    int cache_len,
    int cache_pos,
    int kv_heads,
    int n_head_q,
    int kv_stride)
{
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int idx = blockIdx.x * FP4_WARPS_PER_BLOCK + warp;
  const int kv_total = 2 * kv_heads;
  constexpr int HD = 32 * E;

  MANTLE_PDL_WAIT();
  if (idx < kv_total) {
    const bool is_v = idx >= kv_heads;
    const int kh = is_v ? (idx - kv_heads) : idx;
    const int slot = pos_ptr ? (*pos_ptr % cache_len) : cache_pos;
    const size_t row_bytes = static_cast<size_t>(kv_stride) >> 1;
    const size_t row_scales = static_cast<size_t>(kv_stride) >> 4;
    const float* src = (is_v ? v_src : k_src) + static_cast<size_t>(kh) * HD;
    uint8_t* qdst = (is_v ? v_cache : k_cache) + static_cast<size_t>(slot) * row_bytes +
                    static_cast<size_t>(kh) * (HD >> 1);
    uint8_t* sdst = (is_v ? v_scales : k_scales) + static_cast<size_t>(slot) * row_scales +
                    static_cast<size_t>(kh) * (HD >> 4);
    fp4_rotate_quantize_head_warp<E>(src, qdst, sdst, lane);
  } else if (q_inplace != nullptr) {
    const int qh = idx - kv_total;
    if (qh < n_head_q) {
      float* qp = q_inplace + static_cast<size_t>(qh) * HD;
      float v[E];
      const int base = lane * E;
#pragma unroll
      for (int i = 0; i < E; i++) {
        v[i] = qp[base + i];
      }
      fp4_rotate_head_warp<E, true>(v, lane);
#pragma unroll
      for (int i = 0; i < E; i++) {
        qp[base + i] = v[i];
      }
    }
  }
  MANTLE_PDL_TRIGGER();
}

template <int E>
__global__ void store_kv_fp4_rows_kernel(
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    uint8_t* __restrict__ v_scales,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    int start_pos,
    int row0,
    int n_store,
    int kv_heads,
    int kv_stride,
    int modulo_len)
{
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int idx = blockIdx.x * FP4_WARPS_PER_BLOCK + warp;
  const int per_row = 2 * kv_heads;
  const int total_warps = n_store * per_row;
  if (idx >= total_warps) return;

  const int local_row = idx / per_row;
  const int rem = idx - local_row * per_row;
  const bool is_v = rem >= kv_heads;
  const int kh = is_v ? (rem - kv_heads) : rem;
  const int row = row0 + local_row;
  const size_t slot = (static_cast<size_t>(start_pos) + static_cast<size_t>(row)) %
                      static_cast<size_t>(modulo_len);
  constexpr int HD = 32 * E;
  const size_t row_bytes = static_cast<size_t>(kv_stride) >> 1;
  const size_t row_scales = static_cast<size_t>(kv_stride) >> 4;
  const float* src = (is_v ? v_src : k_src) + static_cast<size_t>(row) * kv_stride +
                     static_cast<size_t>(kh) * HD;
  uint8_t* qdst = (is_v ? v_cache : k_cache) + slot * row_bytes +
                  static_cast<size_t>(kh) * (HD >> 1);
  uint8_t* sdst = (is_v ? v_scales : k_scales) + slot * row_scales +
                  static_cast<size_t>(kh) * (HD >> 4);
  fp4_rotate_quantize_head_warp<E>(src, qdst, sdst, lane);
}

static bool fp4_head_dim_supported(int head_dim) {
  return head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512;
}

static __host__ int launch_store_kv_pairs_fp4(
    uint8_t* k_cache,
    uint8_t* k_scales,
    uint8_t* v_cache,
    uint8_t* v_scales,
    const float* k_src,
    const float* v_src,
    float* q_inplace,
    const int* pos_ptr,
    int cache_len,
    int cache_pos,
    int kv_heads,
    int n_head_q,
    int head_dim,
    int kv_stride,
    cudaStream_t stream)
{
  if (!k_cache || !k_scales || !v_cache || !v_scales || !k_src || !v_src ||
      kv_heads <= 0 || !fp4_head_dim_supported(head_dim) ||
      kv_stride < kv_heads * head_dim || (kv_stride & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  if (q_inplace && n_head_q <= 0) {
    return cudaErrorInvalidValue;
  }
  if (pos_ptr) {
    if (cache_len <= 0) return cudaErrorInvalidValue;
  } else if (cache_pos < 0) {
    return cudaErrorInvalidValue;
  }
  const int total_warps = 2 * kv_heads + (q_inplace ? n_head_q : 0);
  const int blocks = (total_warps + FP4_WARPS_PER_BLOCK - 1) / FP4_WARPS_PER_BLOCK;
  const int threads = FP4_WARPS_PER_BLOCK * 32;
  switch (head_dim) {
  case 32:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, store_kv_pairs_fp4_kernel<1>,
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, q_inplace, pos_ptr,
        cache_len, cache_pos, kv_heads, n_head_q, kv_stride);
  case 64:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, store_kv_pairs_fp4_kernel<2>,
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, q_inplace, pos_ptr,
        cache_len, cache_pos, kv_heads, n_head_q, kv_stride);
  case 128:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, store_kv_pairs_fp4_kernel<4>,
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, q_inplace, pos_ptr,
        cache_len, cache_pos, kv_heads, n_head_q, kv_stride);
  case 256:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, store_kv_pairs_fp4_kernel<8>,
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, q_inplace, pos_ptr,
        cache_len, cache_pos, kv_heads, n_head_q, kv_stride);
  default:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, store_kv_pairs_fp4_kernel<16>,
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, q_inplace, pos_ptr,
        cache_len, cache_pos, kv_heads, n_head_q, kv_stride);
  }
}

} // namespace

extern "C" {

__host__ int mantleCudaHadamardHeadsF32(
    float* x,
    int n_heads_total,
    int head_dim,
    int forward,
    cudaStream_t stream)
{
  if (!x || n_heads_total <= 0 || !fp4_head_dim_supported(head_dim)) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (n_heads_total + FP4_WARPS_PER_BLOCK - 1) / FP4_WARPS_PER_BLOCK;
  const int threads = FP4_WARPS_PER_BLOCK * 32;
  if (forward != 0) {
    switch (head_dim) {
    case 32:  return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<1, true>, x, n_heads_total);
    case 64:  return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<2, true>, x, n_heads_total);
    case 128: return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<4, true>, x, n_heads_total);
    case 256: return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<8, true>, x, n_heads_total);
    default:  return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<16, true>, x, n_heads_total);
    }
  } else {
    switch (head_dim) {
    case 32:  return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<1, false>, x, n_heads_total);
    case 64:  return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<2, false>, x, n_heads_total);
    case 128: return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<4, false>, x, n_heads_total);
    case 256: return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<8, false>, x, n_heads_total);
    default:  return mantle_launch_pdl(stream, blocks, threads, 0, hadamard_heads_f32_kernel<16, false>, x, n_heads_total);
    }
  }
}

__host__ int mantleCudaHadamardOutEpilogueF32(
    float* attn,
    const float* gate,
    int8_t* xq,
    float* xs,
    int n_head,
    int head_dim,
    int gate_per_head,
    cudaStream_t stream)
{
  if (!attn || n_head <= 0 || !fp4_head_dim_supported(head_dim)) {
    return cudaErrorInvalidValue;
  }
  if ((xq != nullptr) != (xs != nullptr)) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (n_head + FP4_WARPS_PER_BLOCK - 1) / FP4_WARPS_PER_BLOCK;
  const int threads = FP4_WARPS_PER_BLOCK * 32;
  switch (head_dim) {
  case 32:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, hadamard_out_epilogue_f32_kernel<1>,
        attn, gate, xq, xs, n_head, gate_per_head);
  case 64:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, hadamard_out_epilogue_f32_kernel<2>,
        attn, gate, xq, xs, n_head, gate_per_head);
  case 128:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, hadamard_out_epilogue_f32_kernel<4>,
        attn, gate, xq, xs, n_head, gate_per_head);
  case 256:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, hadamard_out_epilogue_f32_kernel<8>,
        attn, gate, xq, xs, n_head, gate_per_head);
  default:
    return mantle_launch_pdl(
        stream, blocks, threads, 0, hadamard_out_epilogue_f32_kernel<16>,
        attn, gate, xq, xs, n_head, gate_per_head);
  }
}

__host__ int mantleCudaStoreKVPairsFp4(
    uint8_t* k_cache,
    uint8_t* k_scales,
    uint8_t* v_cache,
    uint8_t* v_scales,
    const float* k_src,
    const float* v_src,
    float* q_inplace,
    int cache_pos,
    int kv_heads,
    int n_head_q,
    int head_dim,
    int kv_stride,
    cudaStream_t stream)
{
  return launch_store_kv_pairs_fp4(
      k_cache, k_scales, v_cache, v_scales, k_src, v_src, q_inplace, nullptr,
      0, cache_pos, kv_heads, n_head_q, head_dim, kv_stride, stream);
}

__host__ int mantleCudaStoreKVPairsFp4Dev(
    uint8_t* k_cache,
    uint8_t* k_scales,
    uint8_t* v_cache,
    uint8_t* v_scales,
    const float* k_src,
    const float* v_src,
    float* q_inplace,
    const int* pos_ptr,
    int cache_len,
    int kv_heads,
    int n_head_q,
    int head_dim,
    int kv_stride,
    cudaStream_t stream)
{
  if (!pos_ptr) return cudaErrorInvalidValue;
  return launch_store_kv_pairs_fp4(
      k_cache, k_scales, v_cache, v_scales, k_src, v_src, q_inplace, pos_ptr,
      cache_len, 0, kv_heads, n_head_q, head_dim, kv_stride, stream);
}

__host__ int mantleCudaStoreKVFp4Rows(
    uint8_t* k_cache,
    uint8_t* k_scales,
    uint8_t* v_cache,
    uint8_t* v_scales,
    const float* k_src,
    const float* v_src,
    int start_pos,
    int row0,
    int n_rows,
    int kv_heads,
    int head_dim,
    int kv_stride,
    int modulo_len,
    cudaStream_t stream)
{
  if (!k_cache || !k_scales || !v_cache || !v_scales || !k_src || !v_src ||
      start_pos < 0 || row0 < 0 || n_rows <= row0 || kv_heads <= 0 ||
      !fp4_head_dim_supported(head_dim) || kv_stride < kv_heads * head_dim ||
      (kv_stride & 15) != 0 || modulo_len <= 0 || n_rows - row0 > modulo_len) {
    return cudaErrorInvalidValue;
  }
  const int n_store = n_rows - row0;
  const int64_t total_warps = static_cast<int64_t>(n_store) * 2 * kv_heads;
  const int64_t blocks = (total_warps + FP4_WARPS_PER_BLOCK - 1) / FP4_WARPS_PER_BLOCK;
  if (blocks > INT_MAX) return cudaErrorInvalidValue;
  const int threads = FP4_WARPS_PER_BLOCK * 32;
  switch (head_dim) {
  case 32:
    store_kv_fp4_rows_kernel<1><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, start_pos, row0,
        n_store, kv_heads, kv_stride, modulo_len);
    break;
  case 64:
    store_kv_fp4_rows_kernel<2><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, start_pos, row0,
        n_store, kv_heads, kv_stride, modulo_len);
    break;
  case 128:
    store_kv_fp4_rows_kernel<4><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, start_pos, row0,
        n_store, kv_heads, kv_stride, modulo_len);
    break;
  case 256:
    store_kv_fp4_rows_kernel<8><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, start_pos, row0,
        n_store, kv_heads, kv_stride, modulo_len);
    break;
  default:
    store_kv_fp4_rows_kernel<16><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        k_cache, k_scales, v_cache, v_scales, k_src, v_src, start_pos, row0,
        n_store, kv_heads, kv_stride, modulo_len);
    break;
  }
  return cudaGetLastError();
}

} // extern "C"
