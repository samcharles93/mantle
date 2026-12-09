#include <climits>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
  if (head >= n_heads) return;
  const int tid = threadIdx.x;
  float* xh = x + (size_t)head * head_dim;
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
  apply_rope_f32_inplace_kernel<<<n_heads, block, 0, stream>>>(
      x, inv_freq, pos, attn_scale, head_dim, half, n_heads);
  return cudaGetLastError();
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
  for (size_t i = tid; i < (size_t)kv_stride; i += blockDim.x) {
    __half h = __float2half(src[i]);
    dst[i] = __half_as_ushort(h);
  }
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
  store_kv_f16_row_kernel<<<1, block, 0, stream>>>(
      cache, src, cache_pos, kv_stride);
  return cudaGetLastError();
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
  const int index = block * 32 + lane;
  const bool live = index < kv_stride;
  const float v = live ? src[index] : 0.0f;
  float absmax = fabsf(v);
  for (int offset = 16; offset > 0; offset >>= 1) {
    absmax = fmaxf(absmax, __shfl_xor_sync(0xFFFFFFFFu, absmax, offset));
  }
  const float scale = (absmax == 0.0f) ? 0.0f : (absmax / 127.0f);
  const float inv_scale = (scale == 0.0f) ? 0.0f : (127.0f / absmax);
  if (lane == 0) sdst[block] = scale;
  if (!live) return;
  if (inv_scale == 0.0f) {
    qdst[index] = 0;
    return;
  }
  const float scaled = v * inv_scale;
  const float rounded = (v >= 0.0f) ? (scaled + 0.5f) : (scaled - 0.5f);
  int q = static_cast<int>(rounded);
  if (q > 127) q = 127;
  else if (q < -127) q = -127;
  qdst[index] = static_cast<int8_t>(q);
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
  for (int block = threadIdx.x >> 5; block < blocks_per_row; block += warps) {
    quantize_block_q8(qdst, sdst, src, block, kv_stride, lane);
  }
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
  store_kv_q8_row_broadcast_kernel<<<1, 256, 0, stream>>>(
      q_cache, scales, src, cache_pos, kv_stride, blocks_per_row);
  return cudaGetLastError();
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
  apply_rope_f32_pair_kernel<<<(unsigned)total_heads, block, 0, stream>>>(
      xQ, xK, inv_freq, pos, attn_scale, head_dim, half, n_heads_q, n_heads_k);
  return cudaGetLastError();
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
  const int slot = pos_ptr ? (*pos_ptr % cache_len) : cache_pos;
  uint16_t* dst = cache + (size_t)slot * (size_t)kv_stride;
  for (size_t i = tid; i < (size_t)kv_stride; i += blockDim.x) {
    __half h = __float2half(src[i]);
    dst[i] = __half_as_ushort(h);
  }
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
  store_kv_pair_f16_kernel<<<2, block, 0, stream>>>(
      k_cache, v_cache, k_src, v_src, pos_ptr, cache_len, cache_pos, kv_stride);
  return cudaGetLastError();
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
  const int slot = pos_ptr ? (*pos_ptr % cache_len) : cache_pos;
  int8_t* qdst = q_cache + (size_t)slot * (size_t)kv_stride;
  float* sdst = scales + (size_t)slot * (size_t)blocks_per_row;
  for (int block = threadIdx.x >> 5; block < blocks_per_row; block += warps) {
    quantize_block_q8(qdst, sdst, src, block, kv_stride, lane);
  }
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
  store_kv_pair_q8_row_broadcast_kernel<<<2, 256, 0, stream>>>(
      k_q_cache, k_scales, v_q_cache, v_scales, k_src, v_src,
      pos_ptr, cache_len, cache_pos, kv_stride, blocks_per_row);
  return cudaGetLastError();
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
  if (idx >= total) return;
  const size_t head = idx / (size_t)head_dim;
  const size_t d = idx % (size_t)head_dim;
  const size_t base = head * (size_t)(2 * head_dim);
  q[idx] = fused[base + d];
  gate[idx] = fused[base + (size_t)head_dim + d];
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
  const int block = 256;
  const size_t grid = (total + block - 1) / block;
  split_fused_q_gate_f32_kernel<<<grid, block, 0, stream>>>(
      q, gate, fused, n_head, head_dim);
  return cudaGetLastError();
}

} // extern "C"
