#pragma once
#include <cstdint>

// One warp quantizes one 32-element block: d = amax / 127; xq = round(x / d)
// clamped to [-127, 127]. Unused tail lanes write 0 so padded DP4A reads stay
// deterministic and bit-identical to `quant_decode_quantize_x_kernel`.
__device__ __forceinline__ void mantle_quantize_block_32(float value, int valid,
                                                         int lane, int8_t *xq,
                                                         float *xs, int blk) {
  float amax = fabsf(valid ? value : 0.0f);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
  int quantized = 0;
  if (d > 0.0f && valid) {
    const float scaled = value * (1.0f / d);
    quantized = __float2int_rn(scaled);
    quantized = max(-127, min(127, quantized));
  }
  xq[static_cast<size_t>(blk) * 32 + lane] =
      valid ? static_cast<int8_t>(quantized) : static_cast<int8_t>(0);
  if (lane == 0)
    xs[blk] = d;
}

// KV-cache Q8 block quantizer using zero-symmetric half-up rounding, matching
// `store_kv_q8_row_broadcast_kernel` and CPU KV quantization bit for bit.
__device__ __forceinline__ void mantle_quantize_kv_block_q8(
    int8_t *__restrict__ qdst, float *__restrict__ sdst,
    const float *__restrict__ src, int block, int kv_stride, int lane) {
  const int index = block * 32 + lane;
  const bool live = index < kv_stride;
  const float v = live ? src[index] : 0.0f;
  float absmax = fabsf(v);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    absmax = fmaxf(absmax, __shfl_xor_sync(0xFFFFFFFFu, absmax, offset));
  const float scale = (absmax == 0.0f) ? 0.0f : (absmax / 127.0f);
  const float inv_scale = (scale == 0.0f) ? 0.0f : (127.0f / absmax);
  if (lane == 0)
    sdst[block] = scale;
  if (!live)
    return;
  if (inv_scale == 0.0f) {
    qdst[index] = 0;
    return;
  }
  const float scaled = v * inv_scale;
  const float rounded = (v >= 0.0f) ? (scaled + 0.5f) : (scaled - 0.5f);
  int q = static_cast<int>(rounded);
  if (q > 127)
    q = 127;
  else if (q < -127)
    q = -127;
  qdst[index] = static_cast<int8_t>(q);
}
