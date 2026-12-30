#include "table_format.h"
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
constexpr float kLutRms = 57.95f;

__device__ __forceinline__ uint16_t tc_bf16_from_f32(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t round = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + round) >> 16);
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ void tc_load_f32_lut(float (&s_lut0)[1024],
                                                  float (&s_lut1)[1024]) {
  for (int i = threadIdx.x; i < 1024; i += kThreadsPerBlock) {
    const uint16_t packed = __ldg(TC_PAIR_LUT_I8 + i);
    const int8_t q0 = static_cast<int8_t>(packed & 0xFFu);
    const int8_t q1 = static_cast<int8_t>(packed >> 8);
    s_lut0[i] = static_cast<float>(q0);
    s_lut1[i] = static_cast<float>(q1);
  }
  __syncthreads();
}

template <int kBits>
__device__ __forceinline__ void tc_pack_block_dev(uint8_t *dst,
                                                  const uint8_t *u) {
  if constexpr (kBits == 2) {
    uint64_t lo = 0;
    uint64_t hi = 0;
#pragma unroll
    for (int t = 0; t < 32; t++) {
      const int bp = (t * 4 + 6) & 127;
      const uint64_t v = static_cast<uint64_t>(u[t] & 0x0Fu);
      if (bp < 64) {
        lo |= v << bp;
        if (bp > 60) {
          hi |= v >> (64 - bp);
        }
      } else {
        const int sub = bp - 64;
        hi |= v << sub;
        if (sub > 60) {
          lo |= v >> (64 - sub);
        }
      }
    }
    uint64_t *words = reinterpret_cast<uint64_t *>(dst);
    words[0] = lo;
    words[1] = hi;
  } else {
    uint64_t ws[3] = {0, 0, 0};
#pragma unroll
    for (int t = 0; t < 32; t++) {
      const int bp = (t * 6 + 4) % 192;
      const int wi = bp / 64;
      const int off = bp % 64;
      const uint64_t v = static_cast<uint64_t>(u[t] & 0x3Fu);
      ws[wi] |= v << off;
      if (off > 58) {
        ws[(wi + 1) % 3] |= v >> (64 - off);
      }
    }
    uint64_t *words = reinterpret_cast<uint64_t *>(dst);
    words[0] = ws[0];
    words[1] = ws[1];
    words[2] = ws[2];
  }
}

template <int kBits>
__device__ void tc_viterbi_block_warp(
    const float *__restrict__ blk, float scale, const float *__restrict__ s_lut0,
    const float *__restrict__ s_lut1, float *__restrict__ s_y,
    float *__restrict__ s_dp, float *__restrict__ s_next_dp,
    uint8_t *__restrict__ s_bp, uint8_t *__restrict__ u_out,
    int8_t *__restrict__ q_out, int lane) {
  constexpr int kStates = (kBits == 2) ? 64 : 16;
  if (scale == 0.0f || !isfinite(scale)) {
    const float q0f = s_lut0[0];
    const float q1f = s_lut1[0];
    u_out[lane] = 0u;
    q_out[2 * lane] = static_cast<int8_t>(q0f);
    q_out[2 * lane + 1] = static_cast<int8_t>(q1f);
    __syncwarp();
    return;
  }

  const float inv_s = 1.0f / scale;
  s_y[lane] = blk[lane] * inv_s;
  s_y[lane + 32] = blk[lane + 32] * inv_s;
  s_dp[lane] = 0.0f;
  s_dp[lane + 32] = 0.0f;
  __syncwarp();

  if constexpr (kBits == 3) {
    // Pass 1: 4 warmup steps (t = 28..32), one state ns = lane per active lane.
    for (int t = 28; t < 32; t++) {
      const float y0 = s_y[2 * t];
      const float y1 = s_y[2 * t + 1];
      if (lane < 16) {
        const int ns = lane;
        float best = INFINITY;
        for (int q = 0; q < 4; q++) {
          const int i0 = (ns << 6) | (q << 4);
#pragma unroll
          for (int r = 0; r < 16; r++) {
            const float d0 = y0 - s_lut0[i0 + r];
            const float d1 = y1 - s_lut1[i0 + r];
            const float cost = s_dp[r] + d0 * d0 + d1 * d1;
            if (cost < best) {
              best = cost;
            }
          }
        }
        s_next_dp[ns] = best;
      }
      __syncwarp();
      if (lane < 16) {
        s_dp[lane] = s_next_dp[lane];
      }
      __syncwarp();
    }

    int s_star = 0;
    if (lane == 0) {
      float best_end = s_dp[0];
      for (int s = 1; s < 16; s++) {
        if (s_dp[s] < best_end) {
          best_end = s_dp[s];
          s_star = s;
        }
      }
    }
    s_star = __shfl_sync(0xFFFFFFFFu, s_star, 0);

    // Pass 2: pin s_0 = s_star, record backpointers across t = 0..32.
    if (lane < 16) {
      s_dp[lane] = (lane == s_star) ? 0.0f : INFINITY;
    }
    __syncwarp();
    for (int t = 0; t < 32; t++) {
      const float y0 = s_y[2 * t];
      const float y1 = s_y[2 * t + 1];
      if (lane < 16) {
        const int ns = lane;
        float best = INFINITY;
        int best_r = 0;
        int best_q = 0;
        for (int q = 0; q < 4; q++) {
          const int i0 = (ns << 6) | (q << 4);
#pragma unroll
          for (int r = 0; r < 16; r++) {
            const float d0 = y0 - s_lut0[i0 + r];
            const float d1 = y1 - s_lut1[i0 + r];
            const float cost = s_dp[r] + d0 * d0 + d1 * d1;
            if (cost < best) {
              best = cost;
              best_r = r;
              best_q = q;
            }
          }
        }
        s_next_dp[ns] = best;
        s_bp[t * 16 + ns] = static_cast<uint8_t>(best_r);
        s_bp[512 + t * 16 + ns] = static_cast<uint8_t>((ns << 2) | best_q);
      }
      __syncwarp();
      if (lane < 16) {
        s_dp[lane] = s_next_dp[lane];
      }
      __syncwarp();
    }

    if (lane == 0) {
      int cur = s_star;
      for (int t = 31; t >= 0; t--) {
        const int ps = static_cast<int>(s_bp[t * 16 + cur]);
        const int u = static_cast<int>(s_bp[512 + t * 16 + cur]);
        u_out[t] = static_cast<uint8_t>(u);
        const int idx = ps | (u << 4);
        q_out[2 * t] = static_cast<int8_t>(s_lut0[idx]);
        q_out[2 * t + 1] = static_cast<int8_t>(s_lut1[idx]);
        cur = ps;
      }
    }
    __syncwarp();
    return;
  }

  // Pass 1: 4 warmup steps (t = 28..32), kBits == 2 (64 states across 32 lanes).
  for (int t = 28; t < 32; t++) {
    const float y0 = s_y[2 * t];
    const float y1 = s_y[2 * t + 1];
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      const int ns = lane + pass * 32;
      const int s0 = (ns & 3) << 4;
      const int i0 = ns << 4;
      float best = INFINITY;
#pragma unroll
      for (int r = 0; r < 16; r++) {
        const float d0 = y0 - s_lut0[i0 + r];
        const float d1 = y1 - s_lut1[i0 + r];
        const float cost = s_dp[s0 + r] + d0 * d0 + d1 * d1;
        if (cost < best) {
          best = cost;
        }
      }
      s_next_dp[ns] = best;
    }
    __syncwarp();
    s_dp[lane] = s_next_dp[lane];
    s_dp[lane + 32] = s_next_dp[lane + 32];
    __syncwarp();
  }

  int s_star = 0;
  if (lane == 0) {
    float best_end = s_dp[0];
    for (int s = 1; s < 64; s++) {
      const float c = s_dp[s];
      if (c < best_end) {
        best_end = c;
        s_star = s;
      }
    }
  }
  s_star = __shfl_sync(0xFFFFFFFFu, s_star, 0);

  // Pass 2: pin s_0 = s_star, record backpointers across t = 0..32.
  s_dp[lane] = (lane == s_star) ? 0.0f : INFINITY;
  s_dp[lane + 32] = ((lane + 32) == s_star) ? 0.0f : INFINITY;
  __syncwarp();

  for (int t = 0; t < 32; t++) {
    const float y0 = s_y[2 * t];
    const float y1 = s_y[2 * t + 1];
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      const int ns = lane + pass * 32;
      const int s0 = (ns & 3) << 4;
      const int i0 = ns << 4;
      float best = INFINITY;
      int best_r = 0;
#pragma unroll
      for (int r = 0; r < 16; r++) {
        const float d0 = y0 - s_lut0[i0 + r];
        const float d1 = y1 - s_lut1[i0 + r];
        const float cost = s_dp[s0 + r] + d0 * d0 + d1 * d1;
        if (cost < best) {
          best = cost;
          best_r = r;
        }
      }
      s_next_dp[ns] = best;
      s_bp[t * 64 + ns] = static_cast<uint8_t>(s0 + best_r);
    }
    __syncwarp();
    s_dp[lane] = s_next_dp[lane];
    s_dp[lane + 32] = s_next_dp[lane + 32];
    __syncwarp();
  }

  if (lane == 0) {
    int cur = s_star;
    for (int t = 31; t >= 0; t--) {
      const int ps = static_cast<int>(s_bp[t * 64 + cur]);
      const int u = cur >> 2;
      u_out[t] = static_cast<uint8_t>(u);
      const int idx = ps | (u << 6);
      q_out[2 * t] = static_cast<int8_t>(s_lut0[idx]);
      q_out[2 * t + 1] = static_cast<int8_t>(s_lut1[idx]);
      cur = ps;
    }
  }
  __syncwarp();
}

template <int kBits, int kB64PerGroup>
__device__ uint16_t tc_encode_group_warp(
    const float *__restrict__ s_blk, const float *__restrict__ b_imp, int nb,
    const float *__restrict__ s_lut0, const float *__restrict__ s_lut1,
    float *__restrict__ s_y, float *__restrict__ s_dp,
    float *__restrict__ s_next_dp, uint8_t *__restrict__ s_bp,
    uint8_t *__restrict__ s_u, int8_t *__restrict__ s_q, int lane) {
  double my_sum_sq = 0.0;
  double my_count = 0.0;
  for (int b = 0; b < nb; b++) {
    const double w = static_cast<double>(b_imp[b]);
    if (w > 0.0) {
      const double v0 = static_cast<double>(s_blk[b * 64 + lane]);
      const double v1 = static_cast<double>(s_blk[b * 64 + 32 + lane]);
      my_sum_sq += w * (v0 * v0 + v1 * v1);
      my_count += 2.0 * w;
    }
  }
  const double sum_sq = warp_sum_f64(my_sum_sq);
  const double count = warp_sum_f64(my_count);
  if (sum_sq == 0.0 || count == 0.0) {
    const int8_t q0 = static_cast<int8_t>(s_lut0[0]);
    const int8_t q1 = static_cast<int8_t>(s_lut1[0]);
    for (int b = 0; b < nb; b++) {
      s_u[b * 32 + lane] = 0u;
      s_q[b * 64 + 2 * lane] = q0;
      s_q[b * 64 + 2 * lane + 1] = q1;
    }
    __syncwarp();
    return 0u;
  }

  const float rms = static_cast<float>(sqrt(sum_sq / count));
  uint16_t scale_bits = tc_bf16_from_f32(rms / kLutRms);
  float scale = table_bf16_to_f32(scale_bits);
  if (scale == 0.0f) {
    scale_bits = tc_bf16_from_f32(rms);
    scale = table_bf16_to_f32(scale_bits);
  }

  for (int iter = 0; iter < 2; iter++) {
    for (int b = 0; b < nb; b++) {
      tc_viterbi_block_warp<kBits>(s_blk + b * 64, scale, s_lut0, s_lut1, s_y,
                                   s_dp, s_next_dp, s_bp, s_u + b * 32,
                                   s_q + b * 64, lane);
    }
    if (iter == 1) {
      break;
    }
    double my_num = 0.0;
    double my_den = 0.0;
    for (int b = 0; b < nb; b++) {
      const double w = static_cast<double>(b_imp[b]);
      const double q0 = static_cast<double>(s_q[b * 64 + lane]);
      const double q1 = static_cast<double>(s_q[b * 64 + 32 + lane]);
      my_num += w * (static_cast<double>(s_blk[b * 64 + lane]) * q0 +
                     static_cast<double>(s_blk[b * 64 + 32 + lane]) * q1);
      my_den += w * (q0 * q0 + q1 * q1);
    }
    const double num = warp_sum_f64(my_num);
    const double den = warp_sum_f64(my_den);
    if (den > 0.0 && num > 0.0) {
      const uint16_t next_bits =
          tc_bf16_from_f32(static_cast<float>(num / den));
      if (next_bits == scale_bits) {
        break;
      }
      const float next_scale = table_bf16_to_f32(next_bits);
      if (next_scale > 0.0f) {
        scale_bits = next_bits;
        scale = next_scale;
      }
    }
  }
  return scale_bits;
}

__global__ void rht64_rows_inplace_kernel(float *__restrict__ work, int rows,
                                          int cols, int blocks64) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int total_blocks = rows * blocks64;
  if (warp_id >= total_blocks) {
    return;
  }
  const int row = warp_id / blocks64;
  const int b64 = warp_id - row * blocks64;
  float *ptr = work + static_cast<size_t>(row) * cols + b64 * 64;
  float v0 = ptr[lane];
  float v1 = ptr[32 + lane];
  rht64_warp_forward(v0, v1, lane);
  ptr[lane] = v0;
  ptr[32 + lane] = v1;
}

template <int kBits, int kB64PerGroup>
__global__ void tc_encode_unguided_kernel(
    const float *__restrict__ src, const float *__restrict__ block_imp,
    uint16_t *__restrict__ scales, uint8_t *__restrict__ data, int rows,
    int cols, int groups, int blocks64) {
  __shared__ float s_lut0[1024];
  __shared__ float s_lut1[1024];
  __shared__ float s_blk[kWarpsPerBlock][128];
  __shared__ float s_y[kWarpsPerBlock][64];
  __shared__ float s_dp[kWarpsPerBlock][64];
  __shared__ float s_next_dp[kWarpsPerBlock][64];
  __shared__ uint8_t s_bp[kWarpsPerBlock][2048];
  __shared__ uint8_t s_u[kWarpsPerBlock][64];
  __shared__ int8_t s_q[kWarpsPerBlock][128];

  tc_load_f32_lut(s_lut0, s_lut1);

  const int local_warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * kWarpsPerBlock + local_warp;
  const int total_work = rows * groups;
  if (global_warp >= total_work) {
    return;
  }

  const int row = global_warp / groups;
  const int g = global_warp - row * groups;
  const int b0_blk = g * kB64PerGroup;
  const int nb = min(kB64PerGroup, blocks64 - b0_blk);
  const float *src_row = src + static_cast<size_t>(row) * cols;

  float local_imp[2];
  for (int bi = 0; bi < nb; bi++) {
    const int c0 = (b0_blk + bi) * 64;
    const int valid = min(64, cols - c0);
    float v0 = (lane < valid) ? __ldg(src_row + c0 + lane) : 0.0f;
    float v1 = ((32 + lane) < valid) ? __ldg(src_row + c0 + 32 + lane) : 0.0f;
    if (valid == 64) {
      rht64_warp_forward(v0, v1, lane);
    }
    s_blk[local_warp][bi * 64 + lane] = v0;
    s_blk[local_warp][bi * 64 + 32 + lane] = v1;
    local_imp[bi] = __ldg(block_imp + b0_blk + bi);
  }
  __syncwarp();

  const uint16_t h = tc_encode_group_warp<kBits, kB64PerGroup>(
      s_blk[local_warp], local_imp, nb, s_lut0, s_lut1, s_y[local_warp],
      s_dp[local_warp], s_next_dp[local_warp], s_bp[local_warp], s_u[local_warp],
      s_q[local_warp], lane);

  constexpr int kBlockBytes = (kBits == 2) ? TC2_BLOCK_BYTES : TC3_BLOCK_BYTES;
  if (lane == 0) {
    scales[static_cast<size_t>(row) * groups + g] = h;
    for (int bi = 0; bi < nb; bi++) {
      const size_t off =
          (static_cast<size_t>(row) * blocks64 + b0_blk + bi) * kBlockBytes;
      tc_pack_block_dev<kBits>(data + off, s_u[local_warp] + bi * 32);
    }
  }
}

template <int kBits, int kB64PerGroup>
__global__ void tc_encode_gptq_group_kernel(
    const float *__restrict__ work, const float *__restrict__ u_mat,
    const float *__restrict__ block_imp, uint16_t *__restrict__ scales,
    uint8_t *__restrict__ data, float *__restrict__ err, int rows, int cols,
    int groups, int blocks64, int group_idx) {
  __shared__ float s_lut0[1024];
  __shared__ float s_lut1[1024];
  __shared__ float s_blk[kWarpsPerBlock][128];
  __shared__ float s_y[kWarpsPerBlock][64];
  __shared__ float s_dp[kWarpsPerBlock][64];
  __shared__ float s_next_dp[kWarpsPerBlock][64];
  __shared__ uint8_t s_bp[kWarpsPerBlock][2048];
  __shared__ uint8_t s_u[kWarpsPerBlock][64];
  __shared__ int8_t s_q[kWarpsPerBlock][128];

  tc_load_f32_lut(s_lut0, s_lut1);

  const int local_warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + local_warp;
  if (row >= rows) {
    return;
  }

  const int b0_blk = group_idx * kB64PerGroup;
  const int nb = min(kB64PerGroup, blocks64 - b0_blk);
  const int c0 = b0_blk * 64;
  const int bw = nb * 64;
  const float *work_row = work + static_cast<size_t>(row) * cols + c0;

  float local_imp[2];
  for (int bi = 0; bi < nb; bi++) {
    s_blk[local_warp][bi * 64 + lane] = __ldg(work_row + bi * 64 + lane);
    s_blk[local_warp][bi * 64 + 32 + lane] =
        __ldg(work_row + bi * 64 + 32 + lane);
    local_imp[bi] = __ldg(block_imp + b0_blk + bi);
  }
  __syncwarp();

  const uint16_t h = tc_encode_group_warp<kBits, kB64PerGroup>(
      s_blk[local_warp], local_imp, nb, s_lut0, s_lut1, s_y[local_warp],
      s_dp[local_warp], s_next_dp[local_warp], s_bp[local_warp], s_u[local_warp],
      s_q[local_warp], lane);

  constexpr int kBlockBytes = (kBits == 2) ? TC2_BLOCK_BYTES : TC3_BLOCK_BYTES;
  if (lane == 0) {
    scales[static_cast<size_t>(row) * groups + group_idx] = h;
    for (int bi = 0; bi < nb; bi++) {
      const size_t off =
          (static_cast<size_t>(row) * blocks64 + b0_blk + bi) * kBlockBytes;
      tc_pack_block_dev<kBits>(data + off, s_u[local_warp] + bi * 32);
    }
  }
  __syncwarp();

  // Exact intra-group triangular GPTQ error solve over columns c0..c0+bw.
  const float s = table_bf16_to_f32(h);
  float *__restrict__ err_row = err + static_cast<size_t>(row) * bw;
  for (int dk = 0; dk < bw; dk++) {
    const int col = c0 + dk;
    const float *__restrict__ urow =
        u_mat + static_cast<size_t>(col) * cols + c0;
    float e = 0.0f;
    if (lane == 0) {
      const float qv = s * static_cast<float>(s_q[local_warp][dk]);
      e = (s_blk[local_warp][dk] - qv) / urow[dk];
      err_row[dk] = e;
    }
    e = __shfl_sync(0xFFFFFFFFu, e, 0);
    for (int j = dk + 1 + lane; j < bw; j += 32) {
      s_blk[local_warp][j] -= e * __ldg(urow + j);
    }
    __syncwarp();
  }
}

} // namespace

extern "C" {

__host__ int mantleCudaRht64RowsInPlaceF32(float *work, int rows, int cols,
                                           cudaStream_t stream) {
  if (!work || rows <= 0 || cols <= 0 || (cols % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const int blocks64 = cols / 64;
  const int total_warps = rows * blocks64;
  const int blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
  rht64_rows_inplace_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      work, rows, cols, blocks64);
  return cudaGetLastError();
}

__host__ int mantleCudaTcEncodeUnguidedF32(const float *src,
                                           const float *block_imp,
                                           uint16_t *scales, uint8_t *data,
                                           int rows, int cols, int bits,
                                           int group, cudaStream_t stream) {
  if (!src || !block_imp || !scales || !data || rows <= 0 || cols <= 0) {
    return cudaErrorInvalidValue;
  }
  if ((bits != 2 && bits != 3) || (group != 64 && group != 128)) {
    return cudaErrorInvalidValue;
  }
  const int groups = (cols + group - 1) / group;
  const int blocks64 = (cols + 63) / 64;
  const int total_warps = rows * groups;
  const int grid = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (bits == 2 && group == 64) {
    tc_encode_unguided_kernel<2, 1><<<grid, kThreadsPerBlock, 0, stream>>>(
        src, block_imp, scales, data, rows, cols, groups, blocks64);
  } else if (bits == 2 && group == 128) {
    tc_encode_unguided_kernel<2, 2><<<grid, kThreadsPerBlock, 0, stream>>>(
        src, block_imp, scales, data, rows, cols, groups, blocks64);
  } else if (bits == 3 && group == 64) {
    tc_encode_unguided_kernel<3, 1><<<grid, kThreadsPerBlock, 0, stream>>>(
        src, block_imp, scales, data, rows, cols, groups, blocks64);
  } else {
    tc_encode_unguided_kernel<3, 2><<<grid, kThreadsPerBlock, 0, stream>>>(
        src, block_imp, scales, data, rows, cols, groups, blocks64);
  }
  return cudaGetLastError();
}

__host__ int mantleCudaTcEncodeGptqGroupF32(
    const float *work, const float *u_mat, const float *block_imp,
    uint16_t *scales, uint8_t *data, float *err, int rows, int cols,
    int group_idx, int bits, int group, cudaStream_t stream) {
  if (!work || !u_mat || !block_imp || !scales || !data || !err || rows <= 0 ||
      cols <= 0 || (cols % 64) != 0 || group_idx < 0) {
    return cudaErrorInvalidValue;
  }
  if ((bits != 2 && bits != 3) || (group != 64 && group != 128)) {
    return cudaErrorInvalidValue;
  }
  const int groups = (cols + group - 1) / group;
  if (group_idx >= groups) {
    return cudaErrorInvalidValue;
  }
  const int blocks64 = cols / 64;
  const int grid = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (bits == 2 && group == 64) {
    tc_encode_gptq_group_kernel<2, 1><<<grid, kThreadsPerBlock, 0, stream>>>(
        work, u_mat, block_imp, scales, data, err, rows, cols, groups, blocks64,
        group_idx);
  } else if (bits == 2 && group == 128) {
    tc_encode_gptq_group_kernel<2, 2><<<grid, kThreadsPerBlock, 0, stream>>>(
        work, u_mat, block_imp, scales, data, err, rows, cols, groups, blocks64,
        group_idx);
  } else if (bits == 3 && group == 64) {
    tc_encode_gptq_group_kernel<3, 1><<<grid, kThreadsPerBlock, 0, stream>>>(
        work, u_mat, block_imp, scales, data, err, rows, cols, groups, blocks64,
        group_idx);
  } else {
    tc_encode_gptq_group_kernel<3, 2><<<grid, kThreadsPerBlock, 0, stream>>>(
        work, u_mat, block_imp, scales, data, err, rows, cols, groups, blocks64,
        group_idx);
  }
  return cudaGetLastError();
}

} // extern "C"
