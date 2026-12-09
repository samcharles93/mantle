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
