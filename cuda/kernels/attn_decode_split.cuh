#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>

#include "kv_fp4.h"
#include "pdl.h"

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

#ifndef ATTN_DECODE_WARPS
// Warps one decode-attention block runs, one (query head, KV chunk) each. Four
// keeps a block at 128 threads so the scheduler packs twelve per SM.
#define ATTN_DECODE_WARPS 4
#endif

// The f16 bits of K and V placed in an f32 exponent field with two integer
// operations per element, instead of a conversion. The result is the f16 value
// times 2^-112, exactly, subnormals included, so a caller multiplies the other
// operand of the product by `F16_FIELD_SCALE`. Conversions run at a quarter of
// the integer rate on this architecture and a row is converted once per query
// head, so the saving is the loop's largest single cost.
static constexpr float F16_FIELD_SCALE = 0x1p112f;
static constexpr float DECODE_LOG2E = 1.4426950408889634f;
static constexpr float DECODE_LN2 = 0.6931471805599453f;

static constexpr int DECODE_MODE_F16_FAST = 0;
static constexpr int DECODE_MODE_Q8_FAST = 1;
static constexpr int DECODE_MODE_FP4_FAST = 2;
static constexpr int DECODE_MODE_GENERAL = 3;
static constexpr int DECODE_MODE_F16_SPARSE = 4;
static constexpr int DECODE_MODE_Q8_SPARSE = 5;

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
  const uint8_t *key_valid;
  int selected_rows;
  int selected_stride;
  // Sparse QSA graph mode: selection length = sel_len_base + (pos+1) % sel_mod.
  int sel_len_base;
  int sel_mod;
  const uint8_t *cache_k_fp4;
  const uint8_t *cache_v_fp4;
  const uint8_t *cache_k_fp4_scales;
  const uint8_t *cache_v_fp4_scales;
  // Element stride between KV heads; 0 uses row-major `head_dim`, non-zero
  // indexes head-major `[kv_head, slot, head_dim]` caches directly.
  size_t kv_head_stride;
};

static __device__ __forceinline__ float f16_to_f32(uint16_t raw)
{
  return __half2float(__ushort_as_half(raw));
}

// Sparse prefill has enough independent rows to skip split-K reduction.
// Each selection starts with its length, including the partial final block.
static __device__ __forceinline__ AttnDecodeArgs selected_row(AttnDecodeArgs a)
{
  if (a.selected_stride)
  {
    const size_t row = blockIdx.z;
    const size_t offset = row * a.n_head * a.head_dim;
    a.q += offset;
    a.out += offset;
    a.selected_pos += row * a.selected_stride;
    a.pos = *a.selected_pos++ - 1;
  }
  return a;
}

// Single-instruction hardware base-2 exponential (matches __expf precision
// without the extra multiply by log2(e) or libdevice exp2f's slow path).
static __device__ __forceinline__ float fast_exp2f(float x)
{
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __device__ __forceinline__ void unpack_f16x8(const uint4 raw,
                                                    float (&dst)[8])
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

static __device__ __forceinline__ void unpack_q8x8(const uint2 raw,
                                                   const float scale,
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

namespace
{

  // Decode attention for head layouts whose rows are read as 8-element
  // vectors. One block of ATTN_DECODE_WARPS warps owns one
  // (KV chunk, KV head / up to GH query heads) group. All warps in the block
  // cooperate over the chunk's KV positions (interleaved by WARPS * SLOTS so
  // neighbouring warps stream consecutive rows for DRAM row-buffer locality)
  // and merge their per-warp online-softmax states once in shared memory.
  //
  // Sharing Q across all warps in the block via bank-conflict-free shared
  // memory (for GH * NV >= 3) and software-pipelining K/V loads (issuing V_curr
  // before K_curr dots and K_next before V_curr FMAs) cuts register pressure
  // roughly in half while keeping 4x as many warps active per SM.
  //
  // MODE specializes the hot loop:
  //   DECODE_MODE_F16_FAST: f16 K/V, linear cache, no rel_bias, no softcap.
  //   DECODE_MODE_Q8_FAST:  q8  K/V, linear cache, no rel_bias, no softcap.
  //   DECODE_MODE_FP4_FAST: fp4 K/V, linear cache, no rel_bias, no softcap.
  //   DECODE_MODE_GENERAL:  mixed f16/q8/fp4, ring wrap, selected_pos, rel_bias,
  //                         or softcap.
  template <int LPP, int NV, int GH, int MODE>
  __launch_bounds__(ATTN_DECODE_WARPS * WARP_SIZE, 4)
  __global__ void attention_decode_split_kernel(const AttnDecodeArgs args)
  {
    constexpr bool SPARSE =
        (MODE == DECODE_MODE_F16_SPARSE || MODE == DECODE_MODE_Q8_SPARSE);
    const AttnDecodeArgs a =
        (MODE == DECODE_MODE_GENERAL || SPARSE) ? selected_row(args) : args;
    constexpr int W = ATTN_DECODE_WARPS;
    constexpr int SLOTS = WARP_SIZE / LPP;
    constexpr int STRIDE_POS = W * SLOTS;
    constexpr bool FAST = (MODE != DECODE_MODE_GENERAL);
    constexpr bool FAST_Q8 =
        (MODE == DECODE_MODE_Q8_FAST || MODE == DECODE_MODE_Q8_SPARSE);
    constexpr bool FAST_FP4 = (MODE == DECODE_MODE_FP4_FAST);
    // Keep up to 4 heads of Q in registers when NV == 1 (all heads for GH <= 4,
    // 3 of 5 for Granite F16 GH == 5 with heads 3..4 in bank-conflict-free
    // shared memory), and all heads for NV * GH <= 4 on F16 fast mode. Q8 and
    // general modes carry extra scale/address state, so wider groups stage Q in
    // shared memory to guarantee zero register spills across all fast paths.
    constexpr int Q_REG_HEADS =
        (MODE == DECODE_MODE_F16_FAST || MODE == DECODE_MODE_F16_SPARSE)
            ? ((NV == 1 && GH <= 4) ? GH
               : (NV == 1 && GH == 5) ? 3
               : (GH * NV <= 4) ? GH
                                : 0)
            : ((NV == 1 && GH <= 3) ? GH : 0);
    constexpr int Q_SMEM_HEADS = GH - Q_REG_HEADS;
    constexpr bool HAS_Q_SMEM = (Q_SMEM_HEADS > 0);
    constexpr bool HAS_Q_REG = (Q_REG_HEADS > 0);

    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int local_warp = tid / WARP_SIZE;
    const int slot = lane / LPP;
    const int sub = lane & (LPP - 1);
    const unsigned slot_mask =
        (LPP == WARP_SIZE) ? 0xFFFFFFFFu : (((1u << LPP) - 1u) << (slot * LPP));
    const int chunk = blockIdx.x;
    const int head_group = blockIdx.y;

    int kv_head;
    int first;
    int count;
    if (a.gqa > 0)
    {
      const int per_kv = (a.gqa + GH - 1) / GH;
      kv_head = head_group / per_kv;
      first = kv_head * a.gqa + (head_group % per_kv) * GH;
      count = min(GH, kv_head * a.gqa + a.gqa - first);
      if (kv_head >= a.kv_heads)
        return;
    }
    else
    {
      kv_head = (head_group * a.kv_heads) / a.n_head;
      first = head_group;
      count = head_group < a.n_head ? 1 : 0;
    }
    if (count <= 0 || chunk >= a.n_chunks)
      return;

    // Sparse QSA under graph replay: the selection length tracks device
    // positions, so reinterpret the raw position as a selection cursor and let
    // the frozen chunk split re-partition [0, len).
    const bool sel_dev =
        a.selected_pos != nullptr && a.pos_ptr != nullptr && a.sel_mod > 0;
    const int raw_pos = a.pos_ptr ? *a.pos_ptr : a.pos;
    const int pos = sel_dev
        ? (a.sel_len_base + ((raw_pos + 1) % a.sel_mod)) - 1
        : raw_pos;
    const int start = sel_dev
        ? 0
        : (a.pos_ptr ? (a.window > 0 ? max(pos - a.window + 1, 0) : 0) : a.start);
    const int total = pos - start + 1;
    const int per = (total + a.n_chunks - 1) / a.n_chunks;
    const int lo = start + chunk * per;
    const int hi = min(lo + per - 1, pos);
    const int span = hi - lo + 1;

    const size_t head_off =
        static_cast<size_t>(kv_head) *
        (a.kv_head_stride > 0 ? a.kv_head_stride
                              : static_cast<size_t>(a.head_dim));
    const int scale_stride = a.kv_stride >> 5;
    const size_t fp4_row_bytes = static_cast<size_t>(a.kv_stride) >> 1;
    const size_t fp4_scale_stride = static_cast<size_t>(a.kv_stride) >> 4;
    const bool use_ring = !FAST && (a.ring != 0);
    const int cache_mask =
        (!FAST && ((a.cache_len & (a.cache_len - 1)) == 0)) ? (a.cache_len - 1) : -1;
    const int k_mode = FAST ? (FAST_FP4 ? KV_MODE_FP4 : (FAST_Q8 ? KV_MODE_Q8 : KV_MODE_F16))
                            : a.use_q8_k;
    const int v_mode = FAST ? (FAST_FP4 ? KV_MODE_FP4 : (FAST_Q8 ? KV_MODE_Q8 : KV_MODE_F16))
                            : a.use_q8_v;

    int dim0[NV];
#pragma unroll
    for (int r = 0; r < NV; r++)
      dim0[r] = (r * LPP + sub) * 8;

    const float k_field = (k_mode == KV_MODE_F16) ? F16_FIELD_SCALE
                        : (FAST_FP4)              ? FP4_HALF_FIELD_SCALE
                                                  : 1.0f;
    const float v_field = (v_mode == KV_MODE_F16) ? F16_FIELD_SCALE
                        : (FAST_FP4)              ? FP4_HALF_FIELD_SCALE
                                                  : 1.0f;
    // Pre-scale Q by scale * k_field * log2(e) whenever there is no softcap or
    // relative bias, so dot products sit directly in base-2 log space and both
    // the linear fast path and ring/mixed general path agree bit-for-bit.
    const bool use_log2 =
        FAST || (a.softcap <= 0.0f && a.rel_states == nullptr);
    const float q_pre_scale =
        use_log2 ? (a.scale * k_field * DECODE_LOG2E) : k_field;

    // Bank-conflict-free shared Q layout for heads Q_REG_HEADS..GH-1.
    __shared__ float4 s_q[HAS_Q_SMEM ? Q_SMEM_HEADS : 1][HAS_Q_SMEM ? NV : 1][2][HAS_Q_SMEM ? LPP : 1];
    // Cross-warp merge buffer for warps 1..W-1.
    __shared__ float4 s_merge_acc[W - 1][GH][NV][2][LPP];
    __shared__ float s_merge_m[W - 1][GH];
    __shared__ float s_merge_l[W - 1][GH];

    float q_reg[HAS_Q_REG ? Q_REG_HEADS : 1][HAS_Q_REG ? NV : 1][8];
    MANTLE_PDL_WAIT();
    if constexpr (HAS_Q_SMEM)
    {
      constexpr int total_q4 = Q_SMEM_HEADS * NV * 2 * LPP;
      for (int idx = tid; idx < total_q4; idx += W * WARP_SIZE)
      {
        const int s_sub = idx & (LPP - 1);
        const int rem0 = idx / LPP;
        const int half = rem0 & 1;
        const int rem1 = rem0 >> 1;
        const int r = rem1 % NV;
        const int sg = rem1 / NV;
        const int g = Q_REG_HEADS + sg;
        const size_t q_off =
            static_cast<size_t>(first + (g < count ? g : 0)) * a.head_dim;
        const int d = (r * LPP + s_sub) * 8 + half * 4;
        float4 v = *reinterpret_cast<const float4 *>(a.q + q_off + d);
        v.x *= q_pre_scale;
        v.y *= q_pre_scale;
        v.z *= q_pre_scale;
        v.w *= q_pre_scale;
        s_q[sg][r][half][s_sub] = v;
      }
      __syncthreads();
    }
    if constexpr (HAS_Q_REG)
    {
#pragma unroll
      for (int g = 0; g < Q_REG_HEADS; g++)
      {
        const size_t q_off =
            static_cast<size_t>(first + (g < count ? g : 0)) * a.head_dim;
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
          const float4 q0 =
              *reinterpret_cast<const float4 *>(a.q + q_off + dim0[r]);
          const float4 q1 =
              *reinterpret_cast<const float4 *>(a.q + q_off + dim0[r] + 4);
          q_reg[g][r][0] = q0.x * q_pre_scale;
          q_reg[g][r][1] = q0.y * q_pre_scale;
          q_reg[g][r][2] = q0.z * q_pre_scale;
          q_reg[g][r][3] = q0.w * q_pre_scale;
          q_reg[g][r][4] = q1.x * q_pre_scale;
          q_reg[g][r][5] = q1.y * q_pre_scale;
          q_reg[g][r][6] = q1.z * q_pre_scale;
          q_reg[g][r][7] = q1.w * q_pre_scale;
        }
      }
    }

    float acc[GH][NV][8];
    float m[GH];
    float l[GH];
    float rs_reg[FAST ? 1 : GH];
#pragma unroll
    for (int g = 0; g < GH; g++)
    {
#pragma unroll
      for (int r = 0; r < NV; r++)
      {
#pragma unroll
        for (int k = 0; k < 8; k++)
          acc[g][r][k] = 0.0f;
      }
      const bool seed_sink = a.n_chunks == 1 && a.sinks != nullptr &&
                             local_warp == 0 && slot == 0 && g < count;
      m[g] = seed_sink
                 ? (use_log2 ? a.sinks[first + g] * DECODE_LOG2E : a.sinks[first + g])
                 : -INFINITY;
      l[g] = seed_sink ? 1.0f : 0.0f;
      if constexpr (!FAST)
      {
        rs_reg[g] =
            (a.rel_states != nullptr && a.d_rel <= LPP && g < count && sub < a.d_rel)
                ? __ldg(a.rel_states + static_cast<size_t>(first + g) * a.d_rel + sub)
                : 0.0f;
      }
    }

    int t = lo + local_warp * SLOTS + slot;

    if constexpr (FAST)
    {
      // Software-pipelined linear scan:
      // 1. Full-warp main loop where every lane in the warp is live, so all
      //    shuffles use the compile-time constant 0xFFFFFFFFu mask (no VOTEU /
      //    BRA.DIV overhead) and K_next loads overlap V_curr FMAs unconditionally.
      // 2. At most one partial-warp tail iteration using `slot_mask`.
      const size_t row_step = static_cast<size_t>(STRIDE_POS) * a.kv_stride;
      const int warp_t0 = lo + local_warp * SLOTS;
      const int full_iters =
          (warp_t0 + SLOTS - 1 <= hi)
              ? ((hi - (warp_t0 + SLOTS - 1)) / STRIDE_POS + 1)
              : 0;

      if constexpr (!FAST_Q8 && !FAST_FP4)
      {
        const size_t head_dim_off = head_off + (NV == 1 ? dim0[0] : 0);
        const size_t base_off =
            SPARSE ? 0 : (static_cast<size_t>(t) * a.kv_stride + head_dim_off);
        const uint16_t *k_ptr = a.cache_k_f16 + base_off;
        const uint16_t *v_ptr = a.cache_v_f16 + base_off;

        auto load_k_f16 = [&](const uint16_t *ptr, uint4 (&dst)[NV]) {
#pragma unroll
          for (int r = 0; r < NV; r++)
            dst[r] = __ldg(reinterpret_cast<const uint4 *>(
                ptr + (NV == 1 ? 0 : dim0[r])));
        };

        if (full_iters > 0)
        {
          if constexpr (SPARSE)
          {
            const size_t off0 =
                static_cast<size_t>(__ldg(a.selected_pos + t)) * a.kv_stride +
                head_dim_off;
            k_ptr = a.cache_k_f16 + off0;
            v_ptr = a.cache_v_f16 + off0;
          }
          uint4 kraw[NV];
          load_k_f16(k_ptr, kraw);
          for (int iter = 0; iter < full_iters; iter++)
          {
            uint4 vraw[NV];
            load_k_f16(v_ptr, vraw);

            float kv[NV][8];
#pragma unroll
            for (int r = 0; r < NV; r++)
              unpack_f16x8(kraw[r], kv[r]);

            float w_v[GH];
#pragma unroll
            for (int g = 0; g < GH; g++)
            {
              float dot = 0.0f;
#pragma unroll
              for (int r = 0; r < NV; r++)
              {
                if (g >= Q_REG_HEADS)
                {
                  const int sg = g >= Q_REG_HEADS ? (g - Q_REG_HEADS) : 0;
                  const float4 q0 = s_q[sg][r][0][sub];
                  const float4 q1 = s_q[sg][r][1][sub];
                  dot = fmaf(q0.x, kv[r][0], dot);
                  dot = fmaf(q0.y, kv[r][1], dot);
                  dot = fmaf(q0.z, kv[r][2], dot);
                  dot = fmaf(q0.w, kv[r][3], dot);
                  dot = fmaf(q1.x, kv[r][4], dot);
                  dot = fmaf(q1.y, kv[r][5], dot);
                  dot = fmaf(q1.z, kv[r][6], dot);
                  dot = fmaf(q1.w, kv[r][7], dot);
                }
                else
                {
                  const int rg = g < Q_REG_HEADS ? g : 0;
#pragma unroll
                  for (int k = 0; k < 8; k++)
                    dot = fmaf(q_reg[rg][r][k], kv[r][k], dot);
                }
              }
#pragma unroll
              for (int offset = LPP / 2; offset > 0; offset >>= 1)
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset, LPP);

              if (dot > m[g])
              {
                const float alpha =
                    (m[g] == -INFINITY) ? 0.0f : fast_exp2f(m[g] - dot);
                l[g] = fmaf(l[g], alpha, 1.0f);
                m[g] = dot;
#pragma unroll
                for (int r = 0; r < NV; r++)
                {
#pragma unroll
                  for (int k = 0; k < 8; k++)
                    acc[g][r][k] *= alpha;
                }
                w_v[g] = v_field;
              }
              else
              {
                const float w =
                    (dot > -INFINITY) ? fast_exp2f(dot - m[g]) : 0.0f;
                l[g] += w;
                w_v[g] = w * v_field;
              }
            }

            if constexpr (SPARSE)
            {
              if (iter + 1 < full_iters)
              {
                const int next_cp =
                    __ldg(a.selected_pos + t + (iter + 1) * STRIDE_POS);
                const size_t next_off =
                    static_cast<size_t>(next_cp) * a.kv_stride + head_dim_off;
                k_ptr = a.cache_k_f16 + next_off;
                v_ptr = a.cache_v_f16 + next_off;
                load_k_f16(k_ptr, kraw);
              }
            }
            else
            {
              k_ptr += row_step;
              v_ptr += row_step;
              if (iter + 1 < full_iters)
                load_k_f16(k_ptr, kraw);
            }

#pragma unroll
            for (int r = 0; r < NV; r++)
            {
              float vv[8];
              unpack_f16x8(vraw[r], vv);
#pragma unroll
              for (int g = 0; g < GH; g++)
              {
#pragma unroll
                for (int k = 0; k < 8; k++)
                  acc[g][r][k] = fmaf(w_v[g], vv[k], acc[g][r][k]);
              }
            }
          }
          t += full_iters * STRIDE_POS;
        }

        if (t <= hi)
        {
          if constexpr (SPARSE)
          {
            const size_t tail_off =
                static_cast<size_t>(__ldg(a.selected_pos + t)) * a.kv_stride +
                head_dim_off;
            k_ptr = a.cache_k_f16 + tail_off;
            v_ptr = a.cache_v_f16 + tail_off;
          }
          uint4 kraw[NV];
          uint4 vraw[NV];
          load_k_f16(k_ptr, kraw);
          load_k_f16(v_ptr, vraw);

          float kv[NV][8];
#pragma unroll
          for (int r = 0; r < NV; r++)
            unpack_f16x8(kraw[r], kv[r]);

          float w_v[GH];
#pragma unroll
          for (int g = 0; g < GH; g++)
          {
            float dot = 0.0f;
#pragma unroll
            for (int r = 0; r < NV; r++)
            {
              if (g >= Q_REG_HEADS)
              {
                const int sg = g >= Q_REG_HEADS ? (g - Q_REG_HEADS) : 0;
                const float4 q0 = s_q[sg][r][0][sub];
                const float4 q1 = s_q[sg][r][1][sub];
                dot = fmaf(q0.x, kv[r][0], dot);
                dot = fmaf(q0.y, kv[r][1], dot);
                dot = fmaf(q0.z, kv[r][2], dot);
                dot = fmaf(q0.w, kv[r][3], dot);
                dot = fmaf(q1.x, kv[r][4], dot);
                dot = fmaf(q1.y, kv[r][5], dot);
                dot = fmaf(q1.z, kv[r][6], dot);
                dot = fmaf(q1.w, kv[r][7], dot);
              }
              else
              {
                const int rg = g < Q_REG_HEADS ? g : 0;
#pragma unroll
                for (int k = 0; k < 8; k++)
                  dot = fmaf(q_reg[rg][r][k], kv[r][k], dot);
              }
            }
#pragma unroll
            for (int offset = LPP / 2; offset > 0; offset >>= 1)
              dot += __shfl_xor_sync(slot_mask, dot, offset, LPP);

            if (dot > m[g])
            {
              const float alpha =
                  (m[g] == -INFINITY) ? 0.0f : fast_exp2f(m[g] - dot);
              l[g] = fmaf(l[g], alpha, 1.0f);
              m[g] = dot;
#pragma unroll
              for (int r = 0; r < NV; r++)
              {
#pragma unroll
                for (int k = 0; k < 8; k++)
                  acc[g][r][k] *= alpha;
              }
              w_v[g] = v_field;
            }
            else
            {
              const float w = (dot > -INFINITY) ? fast_exp2f(dot - m[g]) : 0.0f;
              l[g] += w;
              w_v[g] = w * v_field;
            }
          }

#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            float vv[8];
            unpack_f16x8(vraw[r], vv);
#pragma unroll
            for (int g = 0; g < GH; g++)
            {
#pragma unroll
              for (int k = 0; k < 8; k++)
                acc[g][r][k] = fmaf(w_v[g], vv[k], acc[g][r][k]);
            }
          }
        }
      }
      else if constexpr (FAST_Q8)
      {
        const size_t head_dim_off = head_off + (NV == 1 ? dim0[0] : 0);
        const size_t base_off =
            SPARSE ? 0 : (static_cast<size_t>(t) * a.kv_stride + head_dim_off);
        const size_t scale_step = static_cast<size_t>(STRIDE_POS) * scale_stride;
        const size_t scale_base0 =
            SPARSE ? 0 : (static_cast<size_t>(t) * scale_stride);
        const int8_t *k_ptr = a.cache_k_q8 + base_off;
        const int8_t *v_ptr = a.cache_v_q8 + base_off;
        const float *ks_ptr = a.cache_k_scales + scale_base0;
        const float *vs_ptr = a.cache_v_scales + scale_base0;
        size_t s_off[NV];
#pragma unroll
        for (int r = 0; r < NV; r++)
          s_off[r] = (head_off + dim0[r]) >> 5;

        auto load_q8 = [&](const int8_t *ptr, const float *sptr, uint2 (&dst)[NV],
                           float (&sdst)[NV]) {
#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            dst[r] = __ldg(reinterpret_cast<const uint2 *>(
                ptr + (NV == 1 ? 0 : dim0[r])));
            sdst[r] = __ldg(sptr + s_off[r]);
          }
        };

        if (full_iters > 0)
        {
          if constexpr (SPARSE)
          {
            const int cp0 = __ldg(a.selected_pos + t);
            const size_t off0 =
                static_cast<size_t>(cp0) * a.kv_stride + head_dim_off;
            const size_t sb0 = static_cast<size_t>(cp0) * scale_stride;
            k_ptr = a.cache_k_q8 + off0;
            v_ptr = a.cache_v_q8 + off0;
            ks_ptr = a.cache_k_scales + sb0;
            vs_ptr = a.cache_v_scales + sb0;
          }
          uint2 kraw[NV];
          float kscale[NV];
          load_q8(k_ptr, ks_ptr, kraw, kscale);
          for (int iter = 0; iter < full_iters; iter++)
          {
            uint2 vraw[NV];
            float vscale[NV];
            load_q8(v_ptr, vs_ptr, vraw, vscale);

            float kv[NV][8];
#pragma unroll
            for (int r = 0; r < NV; r++)
              unpack_q8x8(kraw[r], kscale[r], kv[r]);

            float w_v[GH];
#pragma unroll
            for (int g = 0; g < GH; g++)
            {
              float dot = 0.0f;
#pragma unroll
              for (int r = 0; r < NV; r++)
              {
                if (g >= Q_REG_HEADS)
                {
                  const int sg = g >= Q_REG_HEADS ? (g - Q_REG_HEADS) : 0;
                  const float4 q0 = s_q[sg][r][0][sub];
                  const float4 q1 = s_q[sg][r][1][sub];
                  dot = fmaf(q0.x, kv[r][0], dot);
                  dot = fmaf(q0.y, kv[r][1], dot);
                  dot = fmaf(q0.z, kv[r][2], dot);
                  dot = fmaf(q0.w, kv[r][3], dot);
                  dot = fmaf(q1.x, kv[r][4], dot);
                  dot = fmaf(q1.y, kv[r][5], dot);
                  dot = fmaf(q1.z, kv[r][6], dot);
                  dot = fmaf(q1.w, kv[r][7], dot);
                }
                else
                {
                  const int rg = g < Q_REG_HEADS ? g : 0;
#pragma unroll
                  for (int k = 0; k < 8; k++)
                    dot = fmaf(q_reg[rg][r][k], kv[r][k], dot);
                }
              }
#pragma unroll
              for (int offset = LPP / 2; offset > 0; offset >>= 1)
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset, LPP);

              if (dot > m[g])
              {
                const float alpha =
                    (m[g] == -INFINITY) ? 0.0f : fast_exp2f(m[g] - dot);
                l[g] = fmaf(l[g], alpha, 1.0f);
                m[g] = dot;
#pragma unroll
                for (int r = 0; r < NV; r++)
                {
#pragma unroll
                  for (int k = 0; k < 8; k++)
                    acc[g][r][k] *= alpha;
                }
                w_v[g] = 1.0f;
              }
              else
              {
                const float w =
                    (dot > -INFINITY) ? fast_exp2f(dot - m[g]) : 0.0f;
                l[g] += w;
                w_v[g] = w;
              }
            }

            if constexpr (SPARSE)
            {
              if (iter + 1 < full_iters)
              {
                const int next_cp =
                    __ldg(a.selected_pos + t + (iter + 1) * STRIDE_POS);
                const size_t next_off =
                    static_cast<size_t>(next_cp) * a.kv_stride + head_dim_off;
                const size_t next_sb =
                    static_cast<size_t>(next_cp) * scale_stride;
                k_ptr = a.cache_k_q8 + next_off;
                v_ptr = a.cache_v_q8 + next_off;
                ks_ptr = a.cache_k_scales + next_sb;
                vs_ptr = a.cache_v_scales + next_sb;
                load_q8(k_ptr, ks_ptr, kraw, kscale);
              }
            }
            else
            {
              k_ptr += row_step;
              v_ptr += row_step;
              ks_ptr += scale_step;
              vs_ptr += scale_step;
              if (iter + 1 < full_iters)
                load_q8(k_ptr, ks_ptr, kraw, kscale);
            }

#pragma unroll
            for (int r = 0; r < NV; r++)
            {
              float vv[8];
              unpack_q8x8(vraw[r], vscale[r], vv);
#pragma unroll
              for (int g = 0; g < GH; g++)
              {
#pragma unroll
                for (int k = 0; k < 8; k++)
                  acc[g][r][k] = fmaf(w_v[g], vv[k], acc[g][r][k]);
              }
            }
          }
          t += full_iters * STRIDE_POS;
        }

        if (t <= hi)
        {
          if constexpr (SPARSE)
          {
            const int tail_cp = __ldg(a.selected_pos + t);
            const size_t tail_off =
                static_cast<size_t>(tail_cp) * a.kv_stride + head_dim_off;
            const size_t tail_sb = static_cast<size_t>(tail_cp) * scale_stride;
            k_ptr = a.cache_k_q8 + tail_off;
            v_ptr = a.cache_v_q8 + tail_off;
            ks_ptr = a.cache_k_scales + tail_sb;
            vs_ptr = a.cache_v_scales + tail_sb;
          }
          uint2 kraw[NV];
          float kscale[NV];
          uint2 vraw[NV];
          float vscale[NV];
          load_q8(k_ptr, ks_ptr, kraw, kscale);
          load_q8(v_ptr, vs_ptr, vraw, vscale);

          float kv[NV][8];
#pragma unroll
          for (int r = 0; r < NV; r++)
            unpack_q8x8(kraw[r], kscale[r], kv[r]);

          float w_v[GH];
#pragma unroll
          for (int g = 0; g < GH; g++)
          {
            float dot = 0.0f;
#pragma unroll
            for (int r = 0; r < NV; r++)
            {
              if (g >= Q_REG_HEADS)
              {
                const int sg = g >= Q_REG_HEADS ? (g - Q_REG_HEADS) : 0;
                const float4 q0 = s_q[sg][r][0][sub];
                const float4 q1 = s_q[sg][r][1][sub];
                dot = fmaf(q0.x, kv[r][0], dot);
                dot = fmaf(q0.y, kv[r][1], dot);
                dot = fmaf(q0.z, kv[r][2], dot);
                dot = fmaf(q0.w, kv[r][3], dot);
                dot = fmaf(q1.x, kv[r][4], dot);
                dot = fmaf(q1.y, kv[r][5], dot);
                dot = fmaf(q1.z, kv[r][6], dot);
                dot = fmaf(q1.w, kv[r][7], dot);
              }
              else
              {
                const int rg = g < Q_REG_HEADS ? g : 0;
#pragma unroll
                for (int k = 0; k < 8; k++)
                  dot = fmaf(q_reg[rg][r][k], kv[r][k], dot);
              }
            }
#pragma unroll
            for (int offset = LPP / 2; offset > 0; offset >>= 1)
              dot += __shfl_xor_sync(slot_mask, dot, offset, LPP);

            if (dot > m[g])
            {
              const float alpha =
                  (m[g] == -INFINITY) ? 0.0f : fast_exp2f(m[g] - dot);
              l[g] = fmaf(l[g], alpha, 1.0f);
              m[g] = dot;
#pragma unroll
              for (int r = 0; r < NV; r++)
              {
#pragma unroll
                for (int k = 0; k < 8; k++)
                  acc[g][r][k] *= alpha;
              }
              w_v[g] = 1.0f;
            }
            else
            {
              const float w = (dot > -INFINITY) ? fast_exp2f(dot - m[g]) : 0.0f;
              l[g] += w;
              w_v[g] = w;
            }
          }

#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            float vv[8];
            unpack_q8x8(vraw[r], vscale[r], vv);
#pragma unroll
            for (int g = 0; g < GH; g++)
            {
#pragma unroll
              for (int k = 0; k < 8; k++)
                acc[g][r][k] = fmaf(w_v[g], vv[k], acc[g][r][k]);
            }
          }
        }
      }
      else
      {
        const size_t fp4_row_step = static_cast<size_t>(STRIDE_POS) * fp4_row_bytes;
        const size_t fp4_scale_step = static_cast<size_t>(STRIDE_POS) * fp4_scale_stride;
        const size_t fp4_base_off =
            static_cast<size_t>(t) * fp4_row_bytes + (head_off >> 1) +
            (NV == 1 ? (dim0[0] >> 1) : 0);
        const size_t fp4_sbase0 = static_cast<size_t>(t) * fp4_scale_stride;
        const uint8_t *k_ptr = a.cache_k_fp4 + fp4_base_off;
        const uint8_t *v_ptr = a.cache_v_fp4 + fp4_base_off;
        const uint8_t *ks_ptr = a.cache_k_fp4_scales + fp4_sbase0;
        const uint8_t *vs_ptr = a.cache_v_fp4_scales + fp4_sbase0;
        size_t s_off[NV];
#pragma unroll
        for (int r = 0; r < NV; r++)
          s_off[r] = (head_off + dim0[r]) >> 4;

        auto load_fp4 = [&](const uint8_t *ptr, const uint8_t *sptr,
                            uint32_t (&dst)[NV], uint8_t (&sdst)[NV]) {
#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            dst[r] = __ldg(reinterpret_cast<const uint32_t *>(
                ptr + (NV == 1 ? 0 : (dim0[r] >> 1))));
            sdst[r] = __ldg(sptr + s_off[r]);
          }
        };

        if (full_iters > 0)
        {
          uint32_t kraw[NV];
          uint8_t kscale[NV];
          load_fp4(k_ptr, ks_ptr, kraw, kscale);
          for (int iter = 0; iter < full_iters; iter++)
          {
            uint32_t vraw[NV];
            uint8_t vscale[NV];
            load_fp4(v_ptr, vs_ptr, vraw, vscale);

            float kv[NV][8];
            float khs[NV];
#pragma unroll
            for (int r = 0; r < NV; r++)
            {
              fp4_unpack_x8_field(kraw[r], kv[r]);
              khs[r] = fp4_e4m3_to_f32(kscale[r]) * FP4_HALF_FIELD_SCALE;
            }

            float w_v[GH];
#pragma unroll
            for (int g = 0; g < GH; g++)
            {
              float dot = 0.0f;
#pragma unroll
              for (int r = 0; r < NV; r++)
              {
                float d8 = 0.0f;
                if (g >= Q_REG_HEADS)
                {
                  const int sg = g >= Q_REG_HEADS ? (g - Q_REG_HEADS) : 0;
                  const float4 q0 = s_q[sg][r][0][sub];
                  const float4 q1 = s_q[sg][r][1][sub];
                  d8 = fmaf(q0.x, kv[r][0], d8);
                  d8 = fmaf(q0.y, kv[r][1], d8);
                  d8 = fmaf(q0.z, kv[r][2], d8);
                  d8 = fmaf(q0.w, kv[r][3], d8);
                  d8 = fmaf(q1.x, kv[r][4], d8);
                  d8 = fmaf(q1.y, kv[r][5], d8);
                  d8 = fmaf(q1.z, kv[r][6], d8);
                  d8 = fmaf(q1.w, kv[r][7], d8);
                }
                else
                {
                  const int rg = g < Q_REG_HEADS ? g : 0;
#pragma unroll
                  for (int k = 0; k < 8; k++)
                    d8 = fmaf(q_reg[rg][r][k], kv[r][k], d8);
                }
                dot = fmaf(khs[r], d8, dot);
              }
#pragma unroll
              for (int offset = LPP / 2; offset > 0; offset >>= 1)
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset, LPP);

              if (dot > m[g])
              {
                const float alpha =
                    (m[g] == -INFINITY) ? 0.0f : fast_exp2f(m[g] - dot);
                l[g] = fmaf(l[g], alpha, 1.0f);
                m[g] = dot;
#pragma unroll
                for (int r = 0; r < NV; r++)
                {
#pragma unroll
                  for (int k = 0; k < 8; k++)
                    acc[g][r][k] *= alpha;
                }
                w_v[g] = v_field;
              }
              else
              {
                const float w =
                    (dot > -INFINITY) ? fast_exp2f(dot - m[g]) : 0.0f;
                l[g] += w;
                w_v[g] = w * v_field;
              }
            }

            k_ptr += fp4_row_step;
            v_ptr += fp4_row_step;
            ks_ptr += fp4_scale_step;
            vs_ptr += fp4_scale_step;
            if (iter + 1 < full_iters)
              load_fp4(k_ptr, ks_ptr, kraw, kscale);

#pragma unroll
            for (int r = 0; r < NV; r++)
            {
              float vv[8];
              fp4_unpack_x8_field(vraw[r], vv);
              const float vhs = fp4_e4m3_to_f32(vscale[r]);
#pragma unroll
              for (int g = 0; g < GH; g++)
              {
                const float wv = w_v[g] * vhs;
#pragma unroll
                for (int k = 0; k < 8; k++)
                  acc[g][r][k] = fmaf(wv, vv[k], acc[g][r][k]);
              }
            }
          }
          t += full_iters * STRIDE_POS;
        }

        if (t <= hi)
        {
          uint32_t kraw[NV];
          uint8_t kscale[NV];
          uint32_t vraw[NV];
          uint8_t vscale[NV];
          load_fp4(k_ptr, ks_ptr, kraw, kscale);
          load_fp4(v_ptr, vs_ptr, vraw, vscale);

          float kv[NV][8];
          float khs[NV];
#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            fp4_unpack_x8_field(kraw[r], kv[r]);
            khs[r] = fp4_e4m3_to_f32(kscale[r]) * FP4_HALF_FIELD_SCALE;
          }

          float w_v[GH];
#pragma unroll
          for (int g = 0; g < GH; g++)
          {
            float dot = 0.0f;
#pragma unroll
            for (int r = 0; r < NV; r++)
            {
              float d8 = 0.0f;
              if (g >= Q_REG_HEADS)
              {
                const int sg = g >= Q_REG_HEADS ? (g - Q_REG_HEADS) : 0;
                const float4 q0 = s_q[sg][r][0][sub];
                const float4 q1 = s_q[sg][r][1][sub];
                d8 = fmaf(q0.x, kv[r][0], d8);
                d8 = fmaf(q0.y, kv[r][1], d8);
                d8 = fmaf(q0.z, kv[r][2], d8);
                d8 = fmaf(q0.w, kv[r][3], d8);
                d8 = fmaf(q1.x, kv[r][4], d8);
                d8 = fmaf(q1.y, kv[r][5], d8);
                d8 = fmaf(q1.z, kv[r][6], d8);
                d8 = fmaf(q1.w, kv[r][7], d8);
              }
              else
              {
                const int rg = g < Q_REG_HEADS ? g : 0;
#pragma unroll
                for (int k = 0; k < 8; k++)
                  d8 = fmaf(q_reg[rg][r][k], kv[r][k], d8);
              }
              dot = fmaf(khs[r], d8, dot);
            }
#pragma unroll
            for (int offset = LPP / 2; offset > 0; offset >>= 1)
              dot += __shfl_xor_sync(slot_mask, dot, offset, LPP);

            if (dot > m[g])
            {
              const float alpha =
                  (m[g] == -INFINITY) ? 0.0f : fast_exp2f(m[g] - dot);
              l[g] = fmaf(l[g], alpha, 1.0f);
              m[g] = dot;
#pragma unroll
              for (int r = 0; r < NV; r++)
              {
#pragma unroll
                for (int k = 0; k < 8; k++)
                  acc[g][r][k] *= alpha;
              }
              w_v[g] = v_field;
            }
            else
            {
              const float w = (dot > -INFINITY) ? fast_exp2f(dot - m[g]) : 0.0f;
              l[g] += w;
              w_v[g] = w * v_field;
            }
          }

#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            float vv[8];
            fp4_unpack_x8_field(vraw[r], vv);
            const float vhs = fp4_e4m3_to_f32(vscale[r]);
#pragma unroll
            for (int g = 0; g < GH; g++)
            {
              const float wv = w_v[g] * vhs;
#pragma unroll
              for (int k = 0; k < 8; k++)
                acc[g][r][k] = fmaf(wv, vv[k], acc[g][r][k]);
            }
          }
        }
      }
    }
    else
    {
      // General path: mixed f16/q8/fp4, ring wrap, selected_pos, rel_bias, softcap.
      // Every lane group of a warp runs the same loop trips so LPP shuffles stay
      // converged even when a tail position only populates part of the warp.
      for (int base = local_warp * SLOTS; base < span; base += STRIDE_POS)
      {
        const int cur_t = lo + base + slot;
        const bool live = cur_t <= hi;
        const int tpos = live ? cur_t : hi;
        const int cache_pos =
            a.selected_pos != nullptr
                ? __ldg(a.selected_pos + tpos)
                : (use_ring ? (cache_mask >= 0 ? (tpos & cache_mask)
                                               : (tpos % a.cache_len))
                            : tpos);
        const size_t kv_base =
            static_cast<size_t>(cache_pos) * a.kv_stride + head_off;
        const size_t scale_base = static_cast<size_t>(cache_pos) * scale_stride;
        const size_t fp4_base =
            static_cast<size_t>(cache_pos) * fp4_row_bytes + (head_off >> 1);
        const size_t fp4_sbase =
            static_cast<size_t>(cache_pos) * fp4_scale_stride;

        uint4 kraw[NV];
        uint4 vraw[NV];
        float kscale[NV];
        float vscale[NV];
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
          if (k_mode == KV_MODE_FP4)
          {
            const uint32_t raw = __ldg(reinterpret_cast<const uint32_t *>(
                a.cache_k_fp4 + fp4_base + (dim0[r] >> 1)));
            kraw[r] = make_uint4(raw, 0u, 0u, 0u);
            kscale[r] = fp4_e4m3_to_f32(__ldg(
                a.cache_k_fp4_scales + fp4_sbase + ((head_off + dim0[r]) >> 4)));
          }
          else if (k_mode == KV_MODE_Q8)
          {
            const size_t scale_index = scale_base + ((head_off + dim0[r]) >> 5);
            const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(
                a.cache_k_q8 + kv_base + dim0[r]));
            kraw[r] = make_uint4(raw.x, raw.y, 0u, 0u);
            kscale[r] = __ldg(a.cache_k_scales + scale_index);
          }
          else
          {
            kraw[r] = __ldg(reinterpret_cast<const uint4 *>(
                a.cache_k_f16 + kv_base + dim0[r]));
            kscale[r] = 1.0f;
          }
          if (v_mode == KV_MODE_FP4)
          {
            const uint32_t raw = __ldg(reinterpret_cast<const uint32_t *>(
                a.cache_v_fp4 + fp4_base + (dim0[r] >> 1)));
            vraw[r] = make_uint4(raw, 0u, 0u, 0u);
            vscale[r] = fp4_e4m3_to_f32(__ldg(
                a.cache_v_fp4_scales + fp4_sbase + ((head_off + dim0[r]) >> 4)));
          }
          else if (v_mode == KV_MODE_Q8)
          {
            const size_t scale_index = scale_base + ((head_off + dim0[r]) >> 5);
            const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(
                a.cache_v_q8 + kv_base + dim0[r]));
            vraw[r] = make_uint4(raw.x, raw.y, 0u, 0u);
            vscale[r] = __ldg(a.cache_v_scales + scale_index);
          }
          else
          {
            vraw[r] = __ldg(reinterpret_cast<const uint4 *>(
                a.cache_v_f16 + kv_base + dim0[r]));
            vscale[r] = 1.0f;
          }
        }

        float kv[NV][8];
#pragma unroll
        for (int r = 0; r < NV; r++)
        {
          if (k_mode == KV_MODE_FP4)
            fp4_unpack_x8(kraw[r].x, kscale[r], kv[r]);
          else if (k_mode == KV_MODE_Q8)
            unpack_q8x8(make_uint2(kraw[r].x, kraw[r].y), kscale[r], kv[r]);
          else
            unpack_f16x8(kraw[r], kv[r]);
        }

        float rp_val = 0.0f;
        if (a.rel_states != nullptr && a.d_rel <= LPP)
        {
          const int dist = pos - tpos;
          rp_val = (live && dist >= 0 && dist < a.rel_extent && sub < a.d_rel)
                       ? __ldg(a.rel_proj + static_cast<size_t>(dist) * a.d_rel + sub)
                       : 0.0f;
        }

        float w_v[GH];
#pragma unroll
        for (int g = 0; g < GH; g++)
        {
          float dot = 0.0f;
#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            if (g >= Q_REG_HEADS)
            {
              const int sg = g >= Q_REG_HEADS ? (g - Q_REG_HEADS) : 0;
              const float4 q0 = s_q[sg][r][0][sub];
              const float4 q1 = s_q[sg][r][1][sub];
              dot = fmaf(q0.x, kv[r][0], dot);
              dot = fmaf(q0.y, kv[r][1], dot);
              dot = fmaf(q0.z, kv[r][2], dot);
              dot = fmaf(q0.w, kv[r][3], dot);
              dot = fmaf(q1.x, kv[r][4], dot);
              dot = fmaf(q1.y, kv[r][5], dot);
              dot = fmaf(q1.z, kv[r][6], dot);
              dot = fmaf(q1.w, kv[r][7], dot);
            }
            else
            {
              const int rg = g < Q_REG_HEADS ? g : 0;
#pragma unroll
              for (int k = 0; k < 8; k++)
                dot = fmaf(q_reg[rg][r][k], kv[r][k], dot);
            }
          }
#pragma unroll
          for (int offset = LPP / 2; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset, LPP);
          float sc = use_log2 ? dot : (dot * a.scale);

          if (a.rel_states != nullptr && g < count)
          {
            if (a.d_rel <= LPP)
            {
              float bias = rs_reg[g] * rp_val;
#pragma unroll
              for (int offset = LPP / 2; offset > 0; offset >>= 1)
                bias += __shfl_xor_sync(0xFFFFFFFFu, bias, offset, LPP);
              sc += bias;
            }
            else
            {
              const int h = first + g;
              const float *rs = a.rel_states + static_cast<size_t>(h) * a.d_rel;
              const int dist = pos - tpos;
              float bias = 0.0f;
              if (live && dist >= 0 && dist < a.rel_extent)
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
              sc += bias;
            }
          }
          if (a.softcap > 0.0f)
            sc = tanhf(sc / a.softcap) * a.softcap;
          if (!live)
            sc = -INFINITY;

          if (sc > m[g])
          {
            const float alpha =
                (m[g] == -INFINITY)
                    ? 0.0f
                    : (use_log2 ? fast_exp2f(m[g] - sc) : __expf(m[g] - sc));
            l[g] = fmaf(l[g], alpha, 1.0f);
            m[g] = sc;
#pragma unroll
            for (int r = 0; r < NV; r++)
            {
#pragma unroll
              for (int k = 0; k < 8; k++)
                acc[g][r][k] *= alpha;
            }
            w_v[g] = v_field;
          }
          else
          {
            const float w =
                (live && sc > -INFINITY)
                    ? (use_log2 ? fast_exp2f(sc - m[g]) : __expf(sc - m[g]))
                    : 0.0f;
            l[g] += w;
            w_v[g] = w * v_field;
          }
        }

#pragma unroll
        for (int r = 0; r < NV; r++)
        {
          float vv[8];
          if (v_mode == KV_MODE_FP4)
            fp4_unpack_x8(vraw[r].x, vscale[r], vv);
          else if (v_mode == KV_MODE_Q8)
            unpack_q8x8(make_uint2(vraw[r].x, vraw[r].y), vscale[r], vv);
          else
            unpack_f16x8(vraw[r], vv);
#pragma unroll
          for (int g = 0; g < GH; g++)
          {
#pragma unroll
            for (int k = 0; k < 8; k++)
              acc[g][r][k] = fmaf(w_v[g], vv[k], acc[g][r][k]);
          }
        }
      }
    }

    // Merge the warp's SLOTS lane groups into slot 0.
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
        const float a1 = (m[g] == -INFINITY)
                             ? 0.0f
                             : (use_log2 ? fast_exp2f(m[g] - m_new)
                                         : __expf(m[g] - m_new));
        const float a2 = (m_o == -INFINITY)
                             ? 0.0f
                             : (use_log2 ? fast_exp2f(m_o - m_new)
                                         : __expf(m_o - m_new));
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

    // Merge warps 1..W-1 into warp 0 via shared memory when more than one warp
    // had live positions in this chunk.
    if (span > SLOTS)
    {
      if (local_warp > 0 && slot == 0)
      {
        const int mw = local_warp - 1;
#pragma unroll
        for (int g = 0; g < GH; g++)
        {
#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            s_merge_acc[mw][g][r][0][sub] = make_float4(
                acc[g][r][0], acc[g][r][1], acc[g][r][2], acc[g][r][3]);
            s_merge_acc[mw][g][r][1][sub] = make_float4(
                acc[g][r][4], acc[g][r][5], acc[g][r][6], acc[g][r][7]);
          }
          if (sub == 0)
          {
            s_merge_m[mw][g] = m[g];
            s_merge_l[mw][g] = l[g];
          }
        }
      }
      __syncthreads();
      if (local_warp != 0 || slot != 0)
        return;

#pragma unroll
      for (int mw = 0; mw < W - 1; mw++)
      {
#pragma unroll
        for (int g = 0; g < GH; g++)
        {
          const float m_o = s_merge_m[mw][g];
          if (m_o == -INFINITY)
            continue;
          const float l_o = s_merge_l[mw][g];
          const float m_new = fmaxf(m[g], m_o);
          const float a1 = (m[g] == -INFINITY)
                               ? 0.0f
                               : (use_log2 ? fast_exp2f(m[g] - m_new)
                                           : __expf(m[g] - m_new));
          const float a2 =
              use_log2 ? fast_exp2f(m_o - m_new) : __expf(m_o - m_new);
          l[g] = l[g] * a1 + l_o * a2;
#pragma unroll
          for (int r = 0; r < NV; r++)
          {
            const float4 v0 = s_merge_acc[mw][g][r][0][sub];
            const float4 v1 = s_merge_acc[mw][g][r][1][sub];
            acc[g][r][0] = acc[g][r][0] * a1 + v0.x * a2;
            acc[g][r][1] = acc[g][r][1] * a1 + v0.y * a2;
            acc[g][r][2] = acc[g][r][2] * a1 + v0.z * a2;
            acc[g][r][3] = acc[g][r][3] * a1 + v0.w * a2;
            acc[g][r][4] = acc[g][r][4] * a1 + v1.x * a2;
            acc[g][r][5] = acc[g][r][5] * a1 + v1.y * a2;
            acc[g][r][6] = acc[g][r][6] * a1 + v1.z * a2;
            acc[g][r][7] = acc[g][r][7] * a1 + v1.w * a2;
          }
          m[g] = m_new;
        }
      }
    }
    else if (local_warp != 0 || slot != 0)
    {
      return;
    }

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
      const float acc_field = FAST_FP4 ? FP4_HALF_FIELD_SCALE : 1.0f;
      const float scale_out = (single ? inv_l : 1.0f) * acc_field;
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
        a.part_m[part_row] = use_log2 ? (m[g] * DECODE_LN2) : m[g];
        a.part_l[part_row] = l[g];
      }
    }
    MANTLE_PDL_TRIGGER();
  }

  template <int MODE>
  inline cudaError_t launch_attn_decode_split_hd64(
      int group, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
      const AttnDecodeArgs &args)
  {
    if (group == 8)
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<8, 1, 8, MODE>, args);
    if (group == 7)
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<8, 1, 7, MODE>, args);
    if (group == 6)
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<8, 1, 6, MODE>, args);
    if (group == 5)
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<8, 1, 5, MODE>, args);
    if (group == 4)
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<8, 1, 4, MODE>, args);
    if (group == 3)
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<8, 1, 3, MODE>, args);
    if (group == 2)
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<8, 1, 2, MODE>, args);
    return mantle_launch_pdl(
        stream, grid, block, smem,
        attention_decode_split_kernel<8, 1, 1, MODE>, args);
  }

  template <int MODE>
  inline cudaError_t launch_attn_decode_split_hd128(
      int vectors, int group, dim3 grid, dim3 block, size_t smem,
      cudaStream_t stream, const AttnDecodeArgs &args)
  {
    if (vectors == 16)
    {
      if (group == 4)
        return mantle_launch_pdl(
            stream, grid, block, smem,
            attention_decode_split_kernel<16, 1, 4, MODE>, args);
      if (group == 3)
        return mantle_launch_pdl(
            stream, grid, block, smem,
            attention_decode_split_kernel<16, 1, 3, MODE>, args);
      if (group == 2)
        return mantle_launch_pdl(
            stream, grid, block, smem,
            attention_decode_split_kernel<16, 1, 2, MODE>, args);
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<16, 1, 1, MODE>, args);
    }
    if (vectors == 32)
    {
      if (group == 4)
        return mantle_launch_pdl(
            stream, grid, block, smem,
            attention_decode_split_kernel<32, 1, 4, MODE>, args);
      if (group == 2)
        return mantle_launch_pdl(
            stream, grid, block, smem,
            attention_decode_split_kernel<32, 1, 2, MODE>, args);
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<32, 1, 1, MODE>, args);
    }
    if (vectors == 64)
    {
      if (group == 2)
        return mantle_launch_pdl(
            stream, grid, block, smem,
            attention_decode_split_kernel<32, 2, 2, MODE>, args);
      return mantle_launch_pdl(
          stream, grid, block, smem,
          attention_decode_split_kernel<32, 2, 1, MODE>, args);
    }
    return mantle_launch_pdl(
        stream, grid, block, smem,
        attention_decode_split_kernel<32, 4, 1, MODE>, args);
  }

} // namespace

cudaError_t mantle_attn_decode_f16_hd64(int group, dim3 grid, dim3 block,
                                        size_t smem, cudaStream_t stream,
                                        const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_f16_hd128(int vectors, int group, dim3 grid,
                                         dim3 block, size_t smem,
                                         cudaStream_t stream,
                                         const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_q8_hd64(int group, dim3 grid, dim3 block,
                                       size_t smem, cudaStream_t stream,
                                       const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_q8_hd128(int vectors, int group, dim3 grid,
                                        dim3 block, size_t smem,
                                        cudaStream_t stream,
                                        const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_fp4_hd64(int group, dim3 grid, dim3 block,
                                        size_t smem, cudaStream_t stream,
                                        const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_fp4_hd128(int vectors, int group, dim3 grid,
                                         dim3 block, size_t smem,
                                         cudaStream_t stream,
                                         const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_general_hd64(int group, dim3 grid, dim3 block,
                                            size_t smem, cudaStream_t stream,
                                            const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_general_hd128(int vectors, int group, dim3 grid,
                                             dim3 block, size_t smem,
                                             cudaStream_t stream,
                                             const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_f16_sparse_hd64(int group, dim3 grid, dim3 block,
                                               size_t smem, cudaStream_t stream,
                                               const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_f16_sparse_hd128(int vectors, int group,
                                                dim3 grid, dim3 block,
                                                size_t smem,
                                                cudaStream_t stream,
                                                const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_q8_sparse_hd64(int group, dim3 grid, dim3 block,
                                              size_t smem, cudaStream_t stream,
                                              const AttnDecodeArgs &args);
cudaError_t mantle_attn_decode_q8_sparse_hd128(int vectors, int group,
                                               dim3 grid, dim3 block,
                                               size_t smem, cudaStream_t stream,
                                               const AttnDecodeArgs &args);
