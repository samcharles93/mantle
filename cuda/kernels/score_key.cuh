#pragma once

#include <cmath>
#include <cstdint>

__device__ __forceinline__ uint64_t mantle_pack_score_key(float score, int idx) {
  if (isnan(score)) {
    score = -INFINITY;
  } else if (score == 0.0f) {
    score = 0.0f;
  }
  const uint32_t bits = __float_as_uint(score);
  const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  const uint32_t ordered = bits ^ mask;
  return (static_cast<uint64_t>(ordered) << 32) |
         static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(idx));
}
