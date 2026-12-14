#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "rope.h"

// Kernels for the batched (prompt) attention block, replacing the per-row
// RoPE / KV-store launches and the one-key-at-a-time batched attention:
//
//   apply_rope_f32_rows: apply_rope_f32_inplace (attn_fused.cu) for n rows at
//     positions start_pos.., one launch; per-element math is identical.
//     `rope_sincosf` is defined in attn_fused.cu and shared, so both files
//     perform the angle reduction in F64.
//   store_kv_f16_rows: store_kv_f16_row for rows row0..n-1 of K and V, one
//     launch; per-element conversion is identical.
//   attention_prefill_f16: causal (optionally sliding-window) attention for
//     n query rows. Positions before start_pos come from the f16 cache;
//     positions in the chunk come from the chunk's own K/V rows, rounded
//     through f16 so they hold exactly what the cache would. Because no key is
//     read from a slot the chunk writes, the cache store can follow the
//     attention, and a chunk longer than a sliding-window ring needs no
//     per-row interleaving.
//   attention_prefill_q8: the same kernels over a q8 cache. The chunk is
//     stored (store_kv_q8_rows, attn_fused.cu) before the launch and every key
//     is read from the cache, dequantised to f16 as its tile is staged.

__global__ void apply_rope_f32_rows_kernel(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    int start_pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads)
{
    const int head = blockIdx.y;
    const int row = blockIdx.x;
    float* xh = x + ((size_t)row * n_heads + head) * head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float c, s;
        rope_sincosf((double)((int64_t)start_pos + row), inv_freq[i], &s, &c);
        c *= attn_scale;
        s *= attn_scale;
        float x0 = xh[i];
        float x1 = xh[i + half];
        xh[i] = x0 * c - x1 * s;
        xh[i + half] = x0 * s + x1 * c;
    }
}

extern "C" __host__ int mantleCudaApplyRoPERowsF32(
    float* x,
    const double* inv_freq,
    int start_pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads,
    int n_rows,
    cudaStream_t stream)
{
    if (!x || !inv_freq || head_dim <= 0 || half <= 0 || n_heads <= 0 || n_rows <= 0 || start_pos < 0) {
        return cudaErrorInvalidValue;
    }
    if (half * 2 > head_dim) {
        return cudaErrorInvalidValue;
    }
    // gridDim.y caps at 65535, so the prompt rows take gridDim.x and the heads
    // take gridDim.y, which no head layout reaches.
    if (n_heads > 65535) {
        return cudaErrorInvalidValue;
    }
    if (attn_scale == 0.0f) attn_scale = 1.0f;
    int block = 128;
    if (half < 128) block = 64;
    if (half < 64) block = 32;
    dim3 grid(n_rows, n_heads);
    apply_rope_f32_rows_kernel<<<grid, block, 0, stream>>>(x, inv_freq, start_pos, attn_scale, head_dim, half, n_heads);
    return cudaGetLastError();
}

// blockIdx.y selects K (0) or V (1).
__global__ void store_kv_f16_rows_kernel(
    uint16_t* __restrict__ cache_k,
    uint16_t* __restrict__ cache_v,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int start_pos,
    int row0,
    int kv_stride,
    int modulo_len)
{
    const int row = row0 + blockIdx.x;
    const bool isV = blockIdx.y == 1;
    uint16_t* cache = isV ? cache_v : cache_k;
    const float* src = (isV ? v : k) + (size_t)row * kv_stride;
    // start_pos runs to INT_MAX while row is small, so the ring slot is summed
    // wide: narrowed, the sum wrapped negative and the store landed before the
    // cache.
    uint16_t* dst = cache + (((size_t)start_pos + row) % (size_t)modulo_len) * kv_stride;
    for (size_t i = threadIdx.x; i < (size_t)kv_stride; i += blockDim.x) {
        dst[i] = __half_as_ushort(__float2half(src[i]));
    }
}

extern "C" __host__ int mantleCudaStoreKVF16Rows(
    uint16_t* cache_k,
    uint16_t* cache_v,
    const float* k,
    const float* v,
    int start_pos,
    int row0,
    int n_rows,
    int kv_stride,
    int modulo_len,
    cudaStream_t stream)
{
    if (!cache_k || !cache_v || !k || !v || start_pos < 0 || row0 < 0 || n_rows <= row0 || kv_stride <= 0 ||
        modulo_len <= 0 || n_rows - row0 > modulo_len) {
        return cudaErrorInvalidValue;
    }
    int block = 256;
    if (kv_stride < 256) block = 128;
    if (kv_stride < 128) block = 64;
    dim3 grid(n_rows - row0, 2);
    store_kv_f16_rows_kernel<<<grid, block, 0, stream>>>(cache_k, cache_v, k, v, start_pos, row0, kv_stride, modulo_len);
    return cudaGetLastError();
}

// The tiled kernels read positions already in the cache through one of these
// readers. Both hand back f16 bits for the shared-memory tiles, so staging and
// everything after it is the same code for either cache. `slot` is the ring
// slot and `col` the element within the row (kv head offset plus dim).
struct F16CacheReader {
    const uint16_t* k;
    const uint16_t* v;
    int kv_stride;

    __device__ __forceinline__ void load(size_t slot, int col, uint16_t& kOut, uint16_t& vOut) const {
        const size_t off = slot * (size_t)kv_stride + col;
        kOut = k[off];
        vOut = v[off];
    }

    // Eight consecutive elements from a col that is a multiple of 8.
    __device__ __forceinline__ void load8(size_t slot, int col, uint4& kOut, uint4& vOut) const {
        const size_t off = slot * (size_t)kv_stride + col;
        kOut = *reinterpret_cast<const uint4*>(k + off);
        vOut = *reinterpret_cast<const uint4*>(v + off);
    }
};

// A q8 cache row holds int8 values and one f32 scale per 32 elements. Each value
// is dequantised in f32, as the row-at-a-time kernel does, and then rounded to
// f16 for the tile: a relative 2^-11 on top of the q8 step, which is up to
// absmax/254 of its block. A block whose absmax lies past the f16 range
// saturates at the f16 limit, as the CPU f16 store does; rounding it unclamped
// would give an infinity that softmax spreads as NaN.
struct Q8CacheReader {
    const int8_t* k;
    const int8_t* v;
    const float* kScales;
    const float* vScales;
    int kv_stride;
    int blocks_per_row;

    __device__ __forceinline__ void load(size_t slot, int col, uint16_t& kOut, uint16_t& vOut) const {
        const size_t off = slot * (size_t)kv_stride + col;
        const size_t s = slot * (size_t)blocks_per_row + (col >> 5);
        kOut = __half_as_ushort(__float2half(saturate(static_cast<float>(k[off]) * kScales[s])));
        vOut = __half_as_ushort(__float2half(saturate(static_cast<float>(v[off]) * vScales[s])));
    }

    // A col that is a multiple of 8 keeps all eight in one 32-element block.
    __device__ __forceinline__ void load8(size_t slot, int col, uint4& kOut, uint4& vOut) const {
        const size_t off = slot * (size_t)kv_stride + col;
        const size_t s = slot * (size_t)blocks_per_row + (col >> 5);
        kOut = dequant8(*reinterpret_cast<const uint2*>(k + off), kScales[s]);
        vOut = dequant8(*reinterpret_cast<const uint2*>(v + off), vScales[s]);
    }

    static __device__ __forceinline__ float saturate(float x) {
        return fminf(fmaxf(x, -65504.0f), 65504.0f);
    }

    static __device__ __forceinline__ uint4 dequant8(uint2 raw, float scale) {
        unsigned packed[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t word = i < 2 ? raw.x : raw.y;
            const int shift = 16 * (i & 1);
            const float lo = static_cast<float>(static_cast<int8_t>((word >> shift) & 0xFFu)) * scale;
            const float hi = static_cast<float>(static_cast<int8_t>((word >> (shift + 8)) & 0xFFu)) * scale;
            const __half2 h = __floats2half2_rn(saturate(lo), saturate(hi));
            packed[i] = *reinterpret_cast<const unsigned*>(&h);
        }
        return make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
};

#define PREFILL_WARPS 4
#define PREFILL_KT 32                          // keys per tile, one per lane

// The additive terms of a sink-and-relative-bias attention layer (Inkling).
// table is [n, nHead, extent]: entry dist is the bias of the key dist positions
// before the query, added to the scaled score before the softcap, and keys
// further back get none. sinks is [n, nHead]: a logit that joins the softmax
// denominator with no value. Either may be null; both are read only by the
// BIASED kernels, so the plain kernels compile as before.
struct PrefillBias {
    const float* sinks;
    const float* table;
    int extent;
};

// One block per (tile of QV query vectors, kv head). A query vector is one
// (row, head-in-group) pair, and the tile is QV consecutive such pairs, so a
// group that does not divide QV only leaves the block's last row partial - the
// next block covers the rest of that row. Each warp owns QPW of the tile's
// vectors. Per 32-key tile, lane j scores key j against all QPW of its warp's
// vectors (each K element loaded once for QPW FMAs), then each vector updates
// its online softmax and accumulates V, every lane owning the head dims lane,
// lane+32, ...
//
// K and V tiles are staged as f16 (uint16_t) in shared memory — bit-identical
// to staging prefill_f16_round floats, while halving shared-memory footprint
// so head_dim=512 (QPW=4, QV=16) fits within 99 KiB opt-in shared memory.
// When k_new is nullptr (shared-KV consumer layers), all positions read
// directly from cache_k/cache_v.
//
// DPL is head_dim / 32; QPW is query vectors per warp (8 for HD<=256, 4 for HD=512).
template <int DPL, int QPW, bool BIASED, typename Cache>
__global__ void __launch_bounds__(PREFILL_WARPS * 32) attention_prefill_f16_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    const Cache cache,
    float* __restrict__ out,
    int n,
    int start_pos,
    int kv_stride,
    int n_head,
    int group,
    int cache_len,
    float scale,
    float softcap,
    int window,
    const PrefillBias bias)
{
    constexpr int HD = DPL * 32;
    constexpr int QV = PREFILL_WARPS * QPW;
    constexpr int KS_STRIDE = HD + 2; // 4-byte aligned, avoids bank conflicts
    extern __shared__ float smem[];
    float* qs = smem;                                       // [QV][HD]
    uint16_t* ks = reinterpret_cast<uint16_t*>(qs + QV * HD); // [PREFILL_KT][KS_STRIDE]
    uint16_t* vs = ks + PREFILL_KT * KS_STRIDE;             // [PREFILL_KT][HD]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvHead = blockIdx.y;
    const size_t qStride = (size_t)n_head * HD;
    // The tile is QV consecutive (row, head-in-group) pairs, flat = r * group +
    // headInGroup, so row r0..rLast and no divisibility assumption on group.
    const int64_t flat0 = (int64_t)blockIdx.x * QV;
    const int r0 = (int)(flat0 / group);
    const int64_t lastRow = (flat0 + QV - 1) / group;
    const int rLast = lastRow < (int64_t)(n - 1) ? (int)lastRow : n - 1;

    // Stage the block's query vectors (zero for rows past n).
    for (int idx = tid; idx < QV * HD; idx += blockDim.x) {
        const int qv = idx / HD;
        const int d = idx % HD;
        const int64_t flat = flat0 + qv;
        const int r = (int)(flat / group);
        const int h = kvHead * group + (int)(flat % group);
        qs[idx] = r < n ? q[(size_t)r * qStride + (size_t)h * HD + d] : 0.0f;
    }

    // Per-vector causal bounds and softmax state.
    int vPos[QPW], vStart[QPW];
    float m[QPW], l[QPW], acc[QPW][DPL];
#pragma unroll
    for (int i = 0; i < QPW; i++) {
        const int64_t flat = flat0 + warp * QPW + i;
        const int r = (int)(flat / group);
        if (r < n) {
            vPos[i] = start_pos + r;
            vStart[i] = window > 0 ? max(vPos[i] - window + 1, 0) : 0;
        } else {
            vPos[i] = -1;
            vStart[i] = 0;
        }
        m[i] = -INFINITY;
        l[i] = 0.0f;
        if constexpr (BIASED) {
            if (r < n && bias.sinks) {
                m[i] = bias.sinks[(size_t)r * n_head + kvHead * group + (int)(flat % group)];
                l[i] = 1.0f;
            }
        }
#pragma unroll
        for (int k = 0; k < DPL; k++) acc[i][k] = 0.0f;
    }

    const int keyEnd = start_pos + rLast;
    const int keyBegin = window > 0 ? max(start_pos + r0 - window + 1, 0) : 0;
    const size_t headOff = (size_t)kvHead * HD;

    for (int t0 = keyBegin; t0 <= keyEnd; t0 += PREFILL_KT) {
        __syncthreads();
        for (int idx = tid; idx < PREFILL_KT * HD; idx += blockDim.x) {
            const int j = idx / HD;
            const int d = idx % HD;
            const int t = t0 + j;
            uint16_t kv = 0, vv = 0;
            if (t <= keyEnd) {
                if (!k_new || t < start_pos) {
                    cache.load((size_t)(t % cache_len), (int)headOff + d, kv, vv);
                } else {
                    const size_t off = (size_t)(t - start_pos) * kv_stride + headOff + d;
                    kv = __half_as_ushort(__float2half(k_new[off]));
                    vv = __half_as_ushort(__float2half(v_new[off]));
                }
            }
            ks[j * KS_STRIDE + d] = kv;
            vs[j * HD + d] = vv;
        }
        __syncthreads();

        const int t = t0 + lane;
        float s[QPW];
#pragma unroll
        for (int i = 0; i < QPW; i++) s[i] = 0.0f;
        const float* qw = qs + warp * QPW * HD;
        const uint16_t* kr = ks + lane * KS_STRIDE;
        for (int d = 0; d < HD; d++) {
            const float kd = __half2float(__ushort_as_half(kr[d]));
#pragma unroll
            for (int i = 0; i < QPW; i++) s[i] = fmaf(qw[i * HD + d], kd, s[i]);
        }

#pragma unroll
        for (int i = 0; i < QPW; i++) {
            if (vPos[i] < 0 || t0 > vPos[i] || t0 + PREFILL_KT <= vStart[i]) continue;
            const bool valid = t >= vStart[i] && t <= vPos[i];
            float sc = s[i] * scale;
            if constexpr (BIASED) {
                const int dist = vPos[i] - t;
                if (bias.table && valid && dist < bias.extent) {
                    const int64_t flat = flat0 + warp * QPW + i;
                    const size_t rh = (size_t)(flat / group) * n_head + kvHead * group + (int)(flat % group);
                    sc += bias.table[rh * bias.extent + dist];
                }
            }
            if (softcap > 0.0f) sc = tanhf(sc / softcap) * softcap;
            sc = valid ? sc : -INFINITY;
            float tmax = sc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
            const float mNew = fmaxf(m[i], tmax);
            const float alpha = __expf(m[i] - mNew);
            const float p = valid ? __expf(sc - mNew) : 0.0f;
            float psum = p;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
            l[i] = l[i] * alpha + psum;
            m[i] = mNew;
#pragma unroll
            for (int k = 0; k < DPL; k++) acc[i][k] *= alpha;
            for (int j = 0; j < PREFILL_KT; j++) {
                const float pj = __shfl_sync(0xffffffffu, p, j);
#pragma unroll
                for (int k = 0; k < DPL; k++) {
                    const float vv = __half2float(__ushort_as_half(vs[j * HD + lane + 32 * k]));
                    acc[i][k] = fmaf(pj, vv, acc[i][k]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < QPW; i++) {
        if (vPos[i] < 0) continue;
        const int64_t flat = flat0 + warp * QPW + i;
        const int r = (int)(flat / group);
        const int h = kvHead * group + (int)(flat % group);
        float* oh = out + (size_t)r * qStride + (size_t)h * HD;
        const float inv = 1.0f / (l[i] + 1e-12f);
#pragma unroll
        for (int k = 0; k < DPL; k++) oh[lane + 32 * k] = acc[i][k] * inv;
    }
}

// Tensor-core variant of attention_prefill_f16 for head_dim 64, 128, 256 and
// 512. One block owns BQ = WARP_ROWS * 16 consecutive (row, head-in-group)
// pairs, with D_SPLITS = MMA_ATT_WARPS / WARP_ROWS warps splitting head_dim
// across the output columns so each warp's accumulator stays within 128
// columns. A KV group shares every staged K/V tile across its heads and the
// block's key range is that of the rows the tile spans. Scores come from
// m16n8k16 f16 mma with f32 accumulation, the online softmax runs on the
// accumulator fragments, and the probabilities are rounded to f16 straight into
// the A fragments of the P*V mma, so nothing but K/V (and Q for HD >= 256)
// passes through shared memory. An f16 cache makes the K/V mma operands exact;
// a q8 cache adds the f16 rounding of each dequantised value (see Q8CacheReader).
// P is in [0, 1] and its f16 rounding is a relative 2^-11 on a weight, which
// averages out over the keys. Q is split into two f16 terms because the score
// error is absolute in the logit, and exp() turns that into a relative error on
// every weight of the row.
#define MMA_ATT_WARPS 4
#define MMA_ATT_PAD 8

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void att_ldmatrix_x4(unsigned (&r)[4], const void* smem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void att_ldmatrix_x4_trans(unsigned (&r)[4], const void* smem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void att_mma_f16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned att_pack_f16(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
#endif

template <int HD, int WARP_ROWS, int BK, bool BIASED, typename Cache>
__global__ void __launch_bounds__(MMA_ATT_WARPS * 32) attention_prefill_mma_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    const Cache cache,
    float* __restrict__ out,
    int n,
    int start_pos,
    int kv_stride,
    int n_head,
    int group,
    int cache_len,
    float scale,
    float softcap,
    int window,
    const PrefillBias bias)
{
#if __CUDA_ARCH__ >= 800
    constexpr int BQ = WARP_ROWS * 16;
    constexpr int D_SPLITS = MMA_ATT_WARPS / WARP_ROWS;
    constexpr int HD_OUT = HD / D_SPLITS;
    constexpr int LD = HD + MMA_ATT_PAD;
    constexpr int KSTEPS = HD / 16;
    constexpr int NT_S = BK / 8;
    constexpr int NT_O = HD_OUT / 8;
    constexpr bool Q_IN_REG = HD <= 128;
    extern __shared__ __align__(16) uint16_t att_smem[];
    uint16_t* qf_smem = att_smem;                                 // [BQ][LD]
    uint16_t* qlo_smem = Q_IN_REG ? qf_smem : qf_smem + BQ * LD;  // [BQ][LD] when !Q_IN_REG
    uint16_t* ks = qlo_smem + BQ * LD;                            // [BK][LD]
    uint16_t* vs = ks + BK * LD;                                  // [BK][LD]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warpRow = warp / D_SPLITS;
    const int dOut0 = (warp % D_SPLITS) * HD_OUT;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int kvHead = blockIdx.y;
    const size_t qStride = (size_t)n_head * HD;
    const int64_t flat0 = (int64_t)blockIdx.x * BQ;
    const int r0 = (int)(flat0 / group);
    const int64_t lastRow = (flat0 + BQ - 1) / group;
    const int rLast = lastRow < (int64_t)(n - 1) ? (int)lastRow : n - 1;

    // Q is staged twice, as its f16 rounding and as the f16 rounding of what
    // that dropped, so the scores see about 22 bits of Q rather than 11. The
    // scores are scaled and exponentiated, so a rounding error of 2^-11 on a
    // logit of 50 would otherwise move a probability by a few percent.
    // For HD <= 128, both terms stay in registers across the key loop; for
    // HD >= 256, they stay in shared memory to avoid register spilling.
    unsigned qf[Q_IN_REG ? KSTEPS : 1][4], qlo[Q_IN_REG ? KSTEPS : 1][4];
    if constexpr (Q_IN_REG) {
#pragma unroll
        for (int part = 0; part < 2; part++) {
            for (int idx = tid; idx < BQ * (HD / 4); idx += blockDim.x) {
                const int qv = idx / (HD / 4);
                const int d = (idx % (HD / 4)) * 4;
                const int64_t flat = flat0 + qv;
                const int r = (int)(flat / group);
                const int h = kvHead * group + (int)(flat % group);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < n) v = *reinterpret_cast<const float4*>(q + (size_t)r * qStride + (size_t)h * HD + d);
                if (part == 1) {
                    v.x -= __half2float(__float2half(v.x));
                    v.y -= __half2float(__float2half(v.y));
                    v.z -= __half2float(__float2half(v.z));
                    v.w -= __half2float(__float2half(v.w));
                }
                uint2 packed = make_uint2(att_pack_f16(v.x, v.y), att_pack_f16(v.z, v.w));
                *reinterpret_cast<uint2*>(qf_smem + qv * LD + d) = packed;
            }
            __syncthreads();
#pragma unroll
            for (int ks_i = 0; ks_i < KSTEPS; ks_i++) {
                const int mi = lane >> 3;
                const int row = warpRow * 16 + (lane & 7) + ((mi & 1) << 3);
                const int col = ks_i * 16 + ((mi >> 1) << 3);
                att_ldmatrix_x4(part == 0 ? qf[ks_i] : qlo[ks_i], qf_smem + row * LD + col);
            }
            __syncthreads();
        }
    } else {
        for (int idx = tid; idx < BQ * (HD / 4); idx += blockDim.x) {
            const int qv = idx / (HD / 4);
            const int d = (idx % (HD / 4)) * 4;
            const int64_t flat = flat0 + qv;
            const int r = (int)(flat / group);
            const int h = kvHead * group + (int)(flat % group);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < n) v = *reinterpret_cast<const float4*>(q + (size_t)r * qStride + (size_t)h * HD + d);
            *reinterpret_cast<uint2*>(qf_smem + qv * LD + d) =
                make_uint2(att_pack_f16(v.x, v.y), att_pack_f16(v.z, v.w));
            v.x -= __half2float(__float2half(v.x));
            v.y -= __half2float(__float2half(v.y));
            v.z -= __half2float(__float2half(v.z));
            v.w -= __half2float(__float2half(v.w));
            *reinterpret_cast<uint2*>(qlo_smem + qv * LD + d) =
                make_uint2(att_pack_f16(v.x, v.y), att_pack_f16(v.z, v.w));
        }
        __syncthreads();
    }

    // This thread's two score rows (g and g + 8 of the warp's 16 vectors).
    int vPos[2], vStart[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int64_t flat = flat0 + warpRow * 16 + g + i * 8;
        const int r = (int)(flat / group);
        if (r < n) {
            vPos[i] = start_pos + r;
            vStart[i] = window > 0 ? max(vPos[i] - window + 1, 0) : 0;
        } else {
            vPos[i] = -1;
            vStart[i] = 0;
        }
    }
    // The warp's key range, for skipping tiles that are fully masked for it.
    int warpPosMax = max(vPos[0], vPos[1]);
    warpPosMax = max(warpPosMax, __shfl_xor_sync(0xffffffffu, warpPosMax, 4));
    warpPosMax = max(warpPosMax, __shfl_xor_sync(0xffffffffu, warpPosMax, 8));
    warpPosMax = max(warpPosMax, __shfl_xor_sync(0xffffffffu, warpPosMax, 16));
    int warpStartMin = min(vStart[0], vStart[1]);
    warpStartMin = min(warpStartMin, __shfl_xor_sync(0xffffffffu, warpStartMin, 4));
    warpStartMin = min(warpStartMin, __shfl_xor_sync(0xffffffffu, warpStartMin, 8));
    warpStartMin = min(warpStartMin, __shfl_xor_sync(0xffffffffu, warpStartMin, 16));

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.f, 0.f};
    // This thread's two rows of the bias table. A row's sum is spread over its
    // four lanes, so only the first of them counts the sink's 1.
    const float* biasRow[2] = {nullptr, nullptr};
    if constexpr (BIASED) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            if (vPos[i] < 0) continue;
            const int64_t flat = flat0 + warpRow * 16 + g + i * 8;
            const size_t rh = (size_t)(flat / group) * n_head + kvHead * group + (int)(flat % group);
            if (bias.table) biasRow[i] = bias.table + rh * bias.extent;
            if (bias.sinks) {
                m[i] = bias.sinks[rh];
                l[i] = t4 == 0 ? 1.0f : 0.0f;
            }
        }
    }
    float o[NT_O][4];
#pragma unroll
    for (int i = 0; i < NT_O; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[i][e] = 0.f;

    const int keyEnd = start_pos + rLast;
    const int keyBegin = window > 0 ? max(start_pos + r0 - window + 1, 0) : 0;
    const size_t headOff = (size_t)kvHead * HD;

    for (int t0 = keyBegin; t0 <= keyEnd; t0 += BK) {
        __syncthreads();
        for (int idx = tid; idx < BK * (HD / 8); idx += blockDim.x) {
            const int j = idx / (HD / 8);
            const int d = (idx % (HD / 8)) * 8;
            const int t = t0 + j;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (t <= keyEnd) {
                if (!k_new || t < start_pos) {
                    cache.load8((size_t)(t % cache_len), (int)headOff + d, kv, vv);
                } else {
                    const size_t off = (size_t)(t - start_pos) * kv_stride + headOff + d;
                    const float4 k0 = *reinterpret_cast<const float4*>(k_new + off);
                    const float4 k1 = *reinterpret_cast<const float4*>(k_new + off + 4);
                    const float4 v0 = *reinterpret_cast<const float4*>(v_new + off);
                    const float4 v1 = *reinterpret_cast<const float4*>(v_new + off + 4);
                    kv = make_uint4(att_pack_f16(k0.x, k0.y), att_pack_f16(k0.z, k0.w),
                                    att_pack_f16(k1.x, k1.y), att_pack_f16(k1.z, k1.w));
                    vv = make_uint4(att_pack_f16(v0.x, v0.y), att_pack_f16(v0.z, v0.w),
                                    att_pack_f16(v1.x, v1.y), att_pack_f16(v1.z, v1.w));
                }
            }
            *reinterpret_cast<uint4*>(ks + j * LD + d) = kv;
            *reinterpret_cast<uint4*>(vs + j * LD + d) = vv;
        }
        __syncthreads();

        if (t0 > warpPosMax || t0 + BK <= warpStartMin) continue;

        float s[NT_S][4];
#pragma unroll
        for (int i = 0; i < NT_S; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) s[i][e] = 0.f;
#pragma unroll
        for (int ks_i = 0; ks_i < KSTEPS; ks_i++) {
            unsigned qf_t[4], qlo_t[4];
            if constexpr (!Q_IN_REG) {
                const int mi = lane >> 3;
                const int qrow = warpRow * 16 + (lane & 7) + ((mi & 1) << 3);
                const int qcol = ks_i * 16 + ((mi >> 1) << 3);
                att_ldmatrix_x4(qf_t, qf_smem + qrow * LD + qcol);
                att_ldmatrix_x4(qlo_t, qlo_smem + qrow * LD + qcol);
            }
#pragma unroll
            for (int nt = 0; nt < NT_S; nt += 2) {
                const int mi = lane >> 3;
                const int key = (nt + (mi >> 1)) * 8 + (lane & 7);
                const int col = ks_i * 16 + ((mi & 1) << 3);
                unsigned b[4];
                att_ldmatrix_x4(b, ks + key * LD + col);
                const unsigned (&qa)[4] = Q_IN_REG ? qf[Q_IN_REG ? ks_i : 0] : qf_t;
                const unsigned (&qloa)[4] = Q_IN_REG ? qlo[Q_IN_REG ? ks_i : 0] : qlo_t;
                att_mma_f16(s[nt], qa, b[0], b[1]);
                att_mma_f16(s[nt + 1], qa, b[2], b[3]);
                att_mma_f16(s[nt], qloa, b[0], b[1]);
                att_mma_f16(s[nt + 1], qloa, b[2], b[3]);
            }
        }

        // Scores to masked, scaled logits; per-row running max.
        float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < NT_S; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int i = e >> 1;
                const int key = t0 + nt * 8 + t4 * 2 + (e & 1);
                float sc = s[nt][e] * scale;
                if constexpr (BIASED) {
                    const int dist = vPos[i] - key;
                    if (biasRow[i] && dist >= 0 && dist < bias.extent && key >= vStart[i]) sc += biasRow[i][dist];
                }
                if (softcap > 0.0f) sc = tanhf(sc / softcap) * softcap;
                sc = (key >= vStart[i] && key <= vPos[i]) ? sc : -INFINITY;
                s[nt][e] = sc;
                tmax[i] = fmaxf(tmax[i], sc);
            }
        }
        float alpha[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffffu, tmax[i], 1));
            tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffffu, tmax[i], 2));
            const float mNew = fmaxf(m[i], tmax[i]);
            // A row with no valid key yet keeps m at -inf, so nothing is rescaled.
            const float mUse = mNew == -INFINITY ? 0.0f : mNew;
            alpha[i] = __expf(m[i] - mUse);
            m[i] = mNew;
            l[i] *= alpha[i];
        }
#pragma unroll
        for (int nt = 0; nt < NT_S; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int i = e >> 1;
                const float mUse = m[i] == -INFINITY ? 0.0f : m[i];
                const float p = __expf(s[nt][e] - mUse);
                s[nt][e] = p;
                l[i] += p;
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT_O; nt++) {
            o[nt][0] *= alpha[0];
            o[nt][1] *= alpha[0];
            o[nt][2] *= alpha[1];
            o[nt][3] *= alpha[1];
        }

#pragma unroll
        for (int kk = 0; kk < BK / 16; kk++) {
            unsigned a[4];
            a[0] = att_pack_f16(s[2 * kk][0], s[2 * kk][1]);
            a[1] = att_pack_f16(s[2 * kk][2], s[2 * kk][3]);
            a[2] = att_pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            a[3] = att_pack_f16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT_O; dt += 2) {
                const int mi = lane >> 3;
                const int key = kk * 16 + ((mi & 1) << 3) + (lane & 7);
                const int d = dOut0 + (dt + (mi >> 1)) * 8;
                unsigned b[4];
                att_ldmatrix_x4_trans(b, vs + key * LD + d);
                att_mma_f16(o[dt], a, b[0], b[1]);
                att_mma_f16(o[dt + 1], a, b[2], b[3]);
            }
        }
    }

    // Each row's sum is spread over its four lanes.
#pragma unroll
    for (int i = 0; i < 2; i++) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        if (vPos[i] < 0) continue;
        const int64_t flat = flat0 + warpRow * 16 + g + i * 8;
        const int r = (int)(flat / group);
        const int h = kvHead * group + (int)(flat % group);
        float* oh = out + (size_t)r * qStride + (size_t)h * HD + dOut0;
        const float inv = 1.0f / (l[i] + 1e-12f);
#pragma unroll
        for (int nt = 0; nt < NT_O; nt++) {
            *reinterpret_cast<float2*>(oh + nt * 8 + t4 * 2) =
                make_float2(o[nt][i * 2] * inv, o[nt][i * 2 + 1] * inv);
        }
    }
#else
    __trap();
#endif
}

static int prefillMmaBQ(int headDim) {
    if (headDim <= 128) return 64;
    if (headDim == 256) return 32;
    return 16;
}

static size_t prefillMmaSmemBytes(int headDim) {
    const int bq = prefillMmaBQ(headDim);
    const int bk = headDim <= 128 ? 64 : 32;
    const int qCopies = headDim <= 128 ? 1 : 2;
    return sizeof(uint16_t) * (size_t)(qCopies * bq + 2 * bk) * (size_t)(headDim + MMA_ATT_PAD);
}

// The tensor-core kernel takes head_dim 64, 128, 256 and 512 on sm_80+ when
// its tiles fit the opt-in shared memory.
static bool prefillMmaUsable(int headDim, int group) {
    if (headDim != 64 && headDim != 128 && headDim != 256 && headDim != 512) return false;
    if (group > prefillMmaBQ(headDim)) return false;
    int dev = 0, major = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return false;
    return major >= 8 && prefillMmaSmemBytes(headDim) <= (size_t)optin;
}

template <int HD, int WARP_ROWS, int BK, bool BIASED, typename Cache>
static int launchPrefillMma(const float* q, const float* kNew, const float* vNew, const Cache& cache, float* out,
                            int n, int startPos, int kvStride, int nHead, int group, int cacheLen, float scale,
                            float softcap, int window, const PrefillBias& bias, cudaStream_t stream) {
    const size_t smem = prefillMmaSmemBytes(HD);
    cudaError_t e = cudaFuncSetAttribute(attention_prefill_mma_kernel<HD, WARP_ROWS, BK, BIASED, Cache>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return e;
    const int bq = WARP_ROWS * 16;
    const int blocks = (int)(((int64_t)n * group + bq - 1) / bq);
    dim3 grid(blocks, nHead / group);
    attention_prefill_mma_kernel<HD, WARP_ROWS, BK, BIASED, Cache><<<grid, MMA_ATT_WARPS * 32, smem, stream>>>(
        q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias);
    return cudaGetLastError();
}

static size_t prefillSmemBytesFor(int headDim, int qpw) {
    const size_t qBytes = sizeof(float) * (size_t)(PREFILL_WARPS * qpw) * (size_t)headDim;
    const size_t kvBytes = sizeof(uint16_t) * (size_t)PREFILL_KT * ((size_t)(headDim + 2) + (size_t)headDim);
    return qBytes + kvBytes;
}

static int deviceOptinSmem() {
    int dev = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return 0;
    return optin;
}

// Query vectors per warp for the scalar kernel. head_dim=256 with QPW=8 needs
// 65,664 B (128 B over Turing sm_75's 64 KiB opt-in limit), so drop to QPW=4
// (49,280 B) whenever QPW=8 does not fit the device's opt-in shared memory.
static int prefillScalarQPW(int headDim, size_t optin) {
    if (headDim == 512) return 4;
    if (headDim == 256 && prefillSmemBytesFor(256, 8) > optin) return 4;
    return 8;
}

template <int DPL, int QPW, bool BIASED, typename Cache>
static int launchPrefill(const float* q, const float* kNew, const float* vNew, const Cache& cache, float* out,
                         int n, int startPos, int kvStride, int nHead, int group, int cacheLen, float scale,
                         float softcap, int window, const PrefillBias& bias, cudaStream_t stream) {
    const size_t smem = prefillSmemBytesFor(DPL * 32, QPW);
    cudaError_t e = cudaFuncSetAttribute(attention_prefill_f16_kernel<DPL, QPW, BIASED, Cache>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return e;
    const int qv = PREFILL_WARPS * QPW;
    const int blocks = (int)(((int64_t)n * group + qv - 1) / qv);
    dim3 grid(blocks, nHead / group);
    attention_prefill_f16_kernel<DPL, QPW, BIASED, Cache><<<grid, PREFILL_WARPS * 32, smem, stream>>>(
        q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias);
    return cudaGetLastError();
}

// The tensor-core kernel where it fits, else the scalar kernel for headDim.
// The caller has checked mantleCudaAttentionPrefillF16Supported.
template <bool BIASED, typename Cache>
static int dispatchPrefillAs(const float* q, const float* kNew, const float* vNew, const Cache& cache, float* out,
                             int n, int startPos, int kvStride, int headDim, int nHead, int group, int cacheLen,
                             float scale, float softcap, int window, const PrefillBias& bias, cudaStream_t stream) {
    if (prefillMmaUsable(headDim, group)) {
        switch (headDim) {
        case 64:
            return launchPrefillMma<64, 4, 64, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        case 128:
            return launchPrefillMma<128, 4, 64, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        case 256:
            return launchPrefillMma<256, 2, 32, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        default:
            return launchPrefillMma<512, 1, 32, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        }
    }
    switch (headDim) {
    case 32:
        return launchPrefill<1, 8, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
    case 64:
        return launchPrefill<2, 8, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
    case 128:
        return launchPrefill<4, 8, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
    case 256: {
        const int qpw = prefillScalarQPW(256, (size_t)deviceOptinSmem());
        if (qpw == 4) {
            return launchPrefill<8, 4, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        }
        return launchPrefill<8, 8, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
    }
    default:
        return launchPrefill<16, 4, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
    }
}

// The plain kernels unless the layer has a sink or a relative bias.
template <typename Cache>
static int dispatchPrefill(const float* q, const float* kNew, const float* vNew, const Cache& cache, float* out,
                           int n, int startPos, int kvStride, int headDim, int nHead, int group, int cacheLen,
                           float scale, float softcap, int window, const PrefillBias& bias, cudaStream_t stream) {
    if (bias.sinks || bias.table) {
        return dispatchPrefillAs<true>(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
                                       cacheLen, scale, softcap, window, bias, stream);
    }
    return dispatchPrefillAs<false>(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
                                    cacheLen, scale, softcap, window, bias, stream);
}

// mantleCudaAttentionPrefillF16Supported reports whether
// mantleCudaAttentionPrefillF16 takes this head layout and fits the device's
// per-block shared memory.
extern "C" __host__ int mantleCudaAttentionPrefillF16Supported(int headDim, int nHead, int kvHeads) {
    if (headDim <= 0 || nHead <= 0 || kvHeads <= 0 || nHead % kvHeads != 0) return 0;
    if (headDim != 32 && headDim != 64 && headDim != 128 && headDim != 256 && headDim != 512) return 0;
    // A group wider than the tile would split one row's heads over several
    // blocks for no gain, so it stays on the per-row paths.
    const int group = nHead / kvHeads;
    const int maxGroup = PREFILL_WARPS * (headDim == 512 ? 4 : 8);
    if (group > maxGroup) return 0;
    if (prefillMmaUsable(headDim, group)) return 1;
    const int optin = deviceOptinSmem();
    if (optin <= 0) return 0;
    const int qpw = prefillScalarQPW(headDim, (size_t)optin);
    if (group > PREFILL_WARPS * qpw) return 0;
    return prefillSmemBytesFor(headDim, qpw) <= (size_t)optin ? 1 : 0;
}

// mantleCudaAttentionPrefillF16 computes attention for n query rows at
// positions start_pos..start_pos+n-1. q and out are [n, nHead*headDim];
// kNew and vNew are the chunk's [n, kvStride] rows after RoPE (or both nullptr
// for shared-KV consumer layers that read every position from cacheK/cacheV);
// the f16 cache supplies positions below start_pos (or all positions when
// kNew == nullptr) at slot t % cacheLen. Row r attends
// [max(pos-window+1, 0), pos] (window 0 means no window).
extern "C" __host__ int mantleCudaAttentionPrefillF16(
    const float* q,
    const float* kNew,
    const float* vNew,
    const uint16_t* cacheK,
    const uint16_t* cacheV,
    float* out,
    int n,
    int startPos,
    int kvStride,
    int headDim,
    int nHead,
    int kvHeads,
    int cacheLen,
    float scale,
    float softcap,
    int window,
    const float* sinks,
    const float* relTable,
    int relExtent,
    cudaStream_t stream)
{
    if (!q || !cacheK || !cacheV || !out || ((kNew == nullptr) != (vNew == nullptr)) ||
        n <= 0 || startPos < 0 || kvStride <= 0 || cacheLen <= 0 || (relTable && relExtent <= 0) ||
        !mantleCudaAttentionPrefillF16Supported(headDim, nHead, kvHeads)) {
        return cudaErrorInvalidValue;
    }
    // Positions stay in an int inside the kernel, so the last one must not wrap.
    if (startPos > INT32_MAX - n) {
        return cudaErrorInvalidValue;
    }
    const F16CacheReader cache{cacheK, cacheV, kvStride};
    const PrefillBias bias{sinks, relTable, relExtent};
    return dispatchPrefill(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, nHead / kvHeads,
                           cacheLen, scale, softcap, window, bias, stream);
}

// mantleCudaAttentionPrefillQ8 is mantleCudaAttentionPrefillF16 over a q8 cache
// (int8 rows, one f32 scale per 32 elements). The chunk's own rows must be seen
// as quantised, as decode will see them, which the caller arranges one of two
// ways:
//   - kNew == vNew == nullptr: the chunk is stored first and every position is
//     read from the cache. That needs the whole chunk resident in its own
//     slots, so startPos + n must not pass cacheLen.
//   - kNew and vNew are the chunk's rows already rounded through q8
//     (mantleCudaDequantKVQ8Rows). Older positions come from the cache and the
//     chunk is stored afterwards, so a sliding-window ring may wrap inside it.
extern "C" __host__ int mantleCudaAttentionPrefillQ8(
    const float* q,
    const float* kNew,
    const float* vNew,
    const int8_t* cacheK,
    const int8_t* cacheV,
    const float* kScales,
    const float* vScales,
    float* out,
    int n,
    int startPos,
    int kvStride,
    int headDim,
    int nHead,
    int kvHeads,
    int cacheLen,
    int blocksPerRow,
    float scale,
    float softcap,
    int window,
    const float* sinks,
    const float* relTable,
    int relExtent,
    cudaStream_t stream)
{
    if ((relTable && relExtent <= 0) || !q || !cacheK || !cacheV || !kScales || !vScales || !out ||
        ((kNew == nullptr) != (vNew == nullptr)) ||
        n <= 0 || startPos < 0 || kvStride <= 0 || cacheLen <= 0 || blocksPerRow <= 0 ||
        (int64_t)blocksPerRow * 32 < kvStride || (!kNew && (int64_t)startPos + n > cacheLen) ||
        startPos > INT32_MAX - n || !mantleCudaAttentionPrefillF16Supported(headDim, nHead, kvHeads)) {
        return cudaErrorInvalidValue;
    }
    const Q8CacheReader cache{cacheK, cacheV, kScales, vScales, kvStride, blocksPerRow};
    const PrefillBias bias{sinks, relTable, relExtent};
    return dispatchPrefill(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, nHead / kvHeads,
                           cacheLen, scale, softcap, window, bias, stream);
}

// One element per thread over [nRows, kvStride] for K (blockIdx.y 0) and V (1).
// The value is Q8CacheReader's before its f16 rounding, which the prefill
// kernel then applies to the chunk's rows, so a row read from here and the
// same row read back from the cache stage identical f16 bits.
__global__ void dequant_kv_q8_rows_kernel(
    const int8_t* __restrict__ kq,
    const float* __restrict__ kScales,
    const int8_t* __restrict__ vq,
    const float* __restrict__ vScales,
    float* __restrict__ kOut,
    float* __restrict__ vOut,
    size_t total,
    int kvStride,
    int blocksPerRow)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const bool isV = blockIdx.y == 1;
    const size_t row = i / (size_t)kvStride;
    const int col = (int)(i % (size_t)kvStride);
    const float s = (isV ? vScales : kScales)[row * (size_t)blocksPerRow + (col >> 5)];
    const float x = static_cast<float>((isV ? vq : kq)[i]) * s;
    (isV ? vOut : kOut)[i] = Q8CacheReader::saturate(x);
}

// mantleCudaDequantKVQ8Rows expands nRows contiguous q8 rows (as
// mantleCudaStoreKVQ8Rows lays them out with modulo nRows from slot 0) into f32.
extern "C" __host__ int mantleCudaDequantKVQ8Rows(
    const int8_t* kq,
    const float* kScales,
    const int8_t* vq,
    const float* vScales,
    float* kOut,
    float* vOut,
    int nRows,
    int kvStride,
    int blocksPerRow,
    cudaStream_t stream)
{
    if (!kq || !kScales || !vq || !vScales || !kOut || !vOut || nRows <= 0 || kvStride <= 0 ||
        blocksPerRow <= 0 || (int64_t)blocksPerRow * 32 < kvStride) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)nRows * (size_t)kvStride;
    const int threads = 256;
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > INT32_MAX) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)blocks, 2);
    dequant_kv_q8_rows_kernel<<<grid, threads, 0, stream>>>(kq, kScales, vq, vScales, kOut, vOut, total, kvStride,
                                                            blocksPerRow);
    return cudaGetLastError();
}

// One block per (row, head) pair: table[rh][dist] = states[rh] . proj[dist]
// over d_rel, for every dist below extent.
__global__ void rel_bias_table_kernel(
    const float* __restrict__ states,
    const float* __restrict__ proj,
    float* __restrict__ table,
    int extent,
    int dRel)
{
    const size_t rh = blockIdx.x;
    const float* st = states + rh * (size_t)dRel;
    float* row = table + rh * (size_t)extent;
    for (int dist = threadIdx.x; dist < extent; dist += blockDim.x) {
        const float* p = proj + (size_t)dist * dRel;
        float b = 0.0f;
        for (int r = 0; r < dRel; r++) b = fmaf(__ldg(st + r), __ldg(p + r), b);
        row[dist] = b;
    }
}

// mantleCudaRelBiasTable fills the [rows, extent] table the BIASED prefill
// kernels read, from states [rows, dRel] and proj [extent, dRel], where rows
// is n * nHead.
extern "C" __host__ int mantleCudaRelBiasTable(
    const float* states,
    const float* proj,
    float* table,
    int rows,
    int dRel,
    int extent,
    cudaStream_t stream)
{
    if (!states || !proj || !table || rows <= 0 || dRel <= 0 || extent <= 0) {
        return cudaErrorInvalidValue;
    }
    rel_bias_table_kernel<<<rows, 256, 0, stream>>>(states, proj, table, extent, dRel);
    return cudaGetLastError();
}
