#include <atomic>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kv_fp4.h"
#include "mma_utils.h"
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

__device__ __forceinline__ void apply_rope_f32_rows_body(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    int start_pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads)
{
    if (start_pos < 0) return;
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

__global__ void apply_rope_f32_rows_kernel(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    int start_pos,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads)
{
    apply_rope_f32_rows_body(x, inv_freq, start_pos, attn_scale, head_dim, half, n_heads);
}

__global__ void apply_rope_f32_rows_dev_kernel(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    const int* __restrict__ pos_ptr,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads)
{
    apply_rope_f32_rows_body(x, inv_freq, pos_ptr[0], attn_scale, head_dim, half, n_heads);
}

static bool valid_rope_rows(
    const float* x,
    const double* inv_freq,
    int head_dim,
    int half,
    int n_heads,
    int n_rows)
{
    // gridDim.y caps at 65535, so the prompt rows take gridDim.x and the heads
    // take gridDim.y, which no head layout reaches.
    return x && inv_freq && head_dim > 0 && half > 0 && n_heads > 0 && n_rows > 0 &&
           half * 2 <= head_dim && n_heads <= 65535;
}

static int rope_rows_block(int half) {
    if (half < 64) return 32;
    if (half < 128) return 64;
    return 128;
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
    if (!valid_rope_rows(x, inv_freq, head_dim, half, n_heads, n_rows) || start_pos < 0) {
        return cudaErrorInvalidValue;
    }
    if (attn_scale == 0.0f) attn_scale = 1.0f;
    dim3 grid(n_rows, n_heads);
    apply_rope_f32_rows_kernel<<<grid, rope_rows_block(half), 0, stream>>>(
        x, inv_freq, start_pos, attn_scale, head_dim, half, n_heads);
    return cudaGetLastError();
}

extern "C" __host__ int mantleCudaApplyRoPERowsF32Dev(
    float* x,
    const double* inv_freq,
    const int* pos_ptr,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads,
    int n_rows,
    cudaStream_t stream)
{
    if (!valid_rope_rows(x, inv_freq, head_dim, half, n_heads, n_rows) || !pos_ptr) {
        return cudaErrorInvalidValue;
    }
    if (attn_scale == 0.0f) attn_scale = 1.0f;
    dim3 grid(n_rows, n_heads);
    apply_rope_f32_rows_dev_kernel<<<grid, rope_rows_block(half), 0, stream>>>(
        x, inv_freq, pos_ptr, attn_scale, head_dim, half, n_heads);
    return cudaGetLastError();
}

// 3D MRoPE over [n_rows, n_heads, head_dim]: each pair i selects axis_map[i]
// in {0, 1, 2} from that row's (t, h, w) triple in pos_thw and leaves
// [2*half, head_dim) untouched.
__global__ void apply_mrope_f32_rows_kernel(
    float* __restrict__ x,
    const double* __restrict__ inv_freq,
    const int* __restrict__ pos_thw,
    const int* __restrict__ axis_map,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads)
{
    const int head = blockIdx.y;
    const int row = blockIdx.x;
    float* xh = x + ((size_t)row * n_heads + head) * head_dim;
    const int* thw = pos_thw + (size_t)row * 3;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const int axis = axis_map[i];
        if (axis < 0 || axis >= 3) continue;
        float c, s;
        rope_sincosf((double)thw[axis], inv_freq[i], &s, &c);
        c *= attn_scale;
        s *= attn_scale;
        float x0 = xh[i];
        float x1 = xh[i + half];
        xh[i] = x0 * c - x1 * s;
        xh[i + half] = x0 * s + x1 * c;
    }
}

extern "C" __host__ int mantleCudaApplyMRoPERowsF32(
    float* x,
    const double* inv_freq,
    const int* pos_thw,
    const int* axis_map,
    float attn_scale,
    int head_dim,
    int half,
    int n_heads,
    int n_rows,
    cudaStream_t stream)
{
    if (!valid_rope_rows(x, inv_freq, head_dim, half, n_heads, n_rows) || !pos_thw || !axis_map) {
        return cudaErrorInvalidValue;
    }
    if (attn_scale == 0.0f) attn_scale = 1.0f;
    dim3 grid(n_rows, n_heads);
    apply_mrope_f32_rows_kernel<<<grid, rope_rows_block(half), 0, stream>>>(
        x, inv_freq, pos_thw, axis_map, attn_scale, head_dim, half, n_heads);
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
    static constexpr bool kCanCpAsync = true;
    const uint16_t* k;
    const uint16_t* v;
    int kv_stride;

    __device__ __forceinline__ void load(size_t slot, int col, uint16_t& kOut, uint16_t& vOut) const {
        const size_t off = slot * (size_t)kv_stride + col;
        kOut = k[off];
        vOut = v[off];
    }

    template <bool IS_K>
    __device__ __forceinline__ uint4 load8_one(size_t slot, int col) const {
        const size_t off = slot * (size_t)kv_stride + col;
        return *reinterpret_cast<const uint4*>((IS_K ? k : v) + off);
    }

#if __CUDA_ARCH__ >= 800
    template <bool IS_K>
    __device__ __forceinline__ void cp_async8_one(void* smemDst, size_t slot, int col, bool valid) const {
        const size_t off = slot * (size_t)kv_stride + col;
        mma_cp_async16(smemDst, (IS_K ? k : v) + off, valid);
    }
#endif
};

// A q8 cache row holds int8 values and one f32 scale per 32 elements. Each value
// is dequantised in f32, as the row-at-a-time kernel does, and then rounded to
// f16 for the tile: a relative 2^-11 on top of the q8 step, which is up to
// absmax/254 of its block. A block whose absmax lies past the f16 range
// saturates at the f16 limit, as the CPU f16 store does; rounding it unclamped
// would give an infinity that softmax spreads as NaN.
struct Q8CacheReader {
    static constexpr bool kCanCpAsync = false;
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
    template <bool IS_K>
    __device__ __forceinline__ uint4 load8_one(size_t slot, int col) const {
        const size_t off = slot * (size_t)kv_stride + col;
        const size_t s = slot * (size_t)blocks_per_row + (col >> 5);
        const int8_t* ptr = IS_K ? k : v;
        const float* sc = IS_K ? kScales : vScales;
        return dequant8(*reinterpret_cast<const uint2*>(ptr + off), sc[s]);
    }

#if __CUDA_ARCH__ >= 800
    template <bool IS_K>
    __device__ __forceinline__ void cp_async8_one(void*, size_t, int, bool) const {}
#endif

    static __device__ __forceinline__ float saturate(float x) {
        return fminf(fmaxf(x, -65504.0f), 65504.0f);
    }

    static __device__ __forceinline__ uint4 dequant8(uint2 raw, float scale) {
        // |int8| <= 128, so |int8 * scale| <= 65504 whenever |scale| <= 511.75.
        const bool needSat = fabsf(scale) > 511.75f;
        unsigned packed[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t word = i < 2 ? raw.x : raw.y;
            const int shift = 16 * (i & 1);
            float lo = static_cast<float>(static_cast<int8_t>((word >> shift) & 0xFFu)) * scale;
            float hi = static_cast<float>(static_cast<int8_t>((word >> (shift + 8)) & 0xFFu)) * scale;
            if (needSat) {
                lo = saturate(lo);
                hi = saturate(hi);
            }
            const __half2 h = __floats2half2_rn(lo, hi);
            packed[i] = *reinterpret_cast<const unsigned*>(&h);
        }
        return make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
};

// An FP4 cache row holds packed E2M1 nibbles (kv_stride / 2 bytes) and one
// positive OCP FP8 E4M3 scale per 16 elements (kv_stride / 16 bytes). Since
// max E4M3 is 448 and max E2M1 is 6, every dequantised value fits comfortably
// inside f16 without saturation (|x| <= 2688 <= 65504).
struct Fp4CacheReader {
    static constexpr bool kCanCpAsync = false;
    const uint8_t* k;
    const uint8_t* v;
    const uint8_t* kScales;
    const uint8_t* vScales;
    int kv_stride;

    __device__ __forceinline__ void load(size_t slot, int col, uint16_t& kOut, uint16_t& vOut) const {
        const size_t row_bytes = static_cast<size_t>(kv_stride) >> 1;
        const size_t row_scales = static_cast<size_t>(kv_stride) >> 4;
        const size_t byte_off = slot * row_bytes + (static_cast<size_t>(col) >> 1);
        const size_t scale_off = slot * row_scales + (static_cast<size_t>(col) >> 4);
        const int shift = (col & 1) << 2;
        const float ks = fp4_e4m3_to_f32(kScales[scale_off]) * 0.5f;
        const float vs = fp4_e4m3_to_f32(vScales[scale_off]) * 0.5f;
        const float kv = fp4_e2m1_x2_to_f32((k[byte_off] >> shift) & 0xFu) * ks;
        const float vv = fp4_e2m1_x2_to_f32((v[byte_off] >> shift) & 0xFu) * vs;
        kOut = __half_as_ushort(__float2half(kv));
        vOut = __half_as_ushort(__float2half(vv));
    }

    // A col that is a multiple of 8 keeps all 8 nibbles in one aligned uint32_t
    // and inside one 16-element E4M3 scale group.
    template <bool IS_K>
    __device__ __forceinline__ uint4 load8_one(size_t slot, int col) const {
        const size_t row_bytes = static_cast<size_t>(kv_stride) >> 1;
        const size_t row_scales = static_cast<size_t>(kv_stride) >> 4;
        const size_t byte_off = slot * row_bytes + (static_cast<size_t>(col) >> 1);
        const size_t scale_off = slot * row_scales + (static_cast<size_t>(col) >> 4);
        const uint8_t* ptr = IS_K ? k : v;
        const uint8_t* sc = IS_K ? kScales : vScales;
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr + byte_off);
        const float half_scale = fp4_e4m3_to_f32(sc[scale_off]) * 0.5f;
        unsigned packed[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float lo = fp4_e2m1_x2_to_f32((raw >> (8 * i)) & 0xFu) * half_scale;
            const float hi = fp4_e2m1_x2_to_f32((raw >> (8 * i + 4)) & 0xFu) * half_scale;
            const __half2 h = __floats2half2_rn(lo, hi);
            packed[i] = *reinterpret_cast<const unsigned*>(&h);
        }
        return make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }

#if __CUDA_ARCH__ >= 800
    template <bool IS_K>
    __device__ __forceinline__ void cp_async8_one(void*, size_t, int, bool) const {}
#endif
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
// pairs, with D_SPLITS = WARPS / WARP_ROWS warps splitting head_dim across the
// output columns so each warp's accumulator stays within 256 columns (128 for
// HD <= 128, 256 for HD >= 256). A KV group shares every staged K/V tile across
// its heads and blocks are scheduled in reverse causal order so long blocks
// launch first while keeping per-kvHead L2 locality.
//
// Q, K, and V tiles are staged as f16 with a 16-byte XOR swizzle (stride == HD,
// no padding) so ldmatrix and 16-byte stores/cp.async are bank-conflict-free.
// For HD <= 128, Q is held in warp registers across the K/V loop and ks/vs
// alias qf_smem after the prologue, fitting 3-4 blocks/SM. Scores come from a
// single m16n8k16 f16 MMA pass with f32 accumulation; online softmax runs in
// log2 units with ex2.approx.ftz.f32 and packs probabilities straight into f16
// A-fragments (pFrag) before the V barrier, cutting live registers across
// __syncthreads(). V[t] staging overlaps Q@K[t]^T + softmax and K[t+1] staging
// overlaps P[t]@V[t] (asynchronously via cp.async for f16 cache reads). An f16
// cache makes K/V operands exact; a q8 cache adds f16 rounding of each
// dequantised value (see Q8CacheReader).
#if __CUDA_ARCH__ >= 800
// XOR swizzle for 16-byte (8 x f16) chunks across 8-row tiles. Because
// ((row & 7) << 3) leaves bits 0..2 and bits >= 6 untouched, both 4-element
// (uint2) and 8-element (uint4 / cp.async16 / ldmatrix) accesses stay
// contiguous and conflict-free with LD == HD (zero row padding), and adding
// multiples of 64 elements (128 bytes) commutes with the swizzle.
__device__ __forceinline__ int att_swizzle(int row, int col) {
    return (col & ~63) + ((col & 63) ^ ((row & 7) << 3));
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

__device__ __forceinline__ void att_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void att_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ float att_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool IS_K, int HD, int BK, int THREADS, typename Cache>
__device__ __forceinline__ bool att_stage_kv_tile(
    uint16_t* dst,
    const float* kv_new,
    const Cache& cache,
    int t0,
    int keyEnd,
    int start_pos,
    int kv_stride,
    size_t headOff,
    int cache_len,
    int tid)
{
    constexpr int VEC_PER_ROW = HD / 8;
    constexpr int TOTAL_VECS = BK * VEC_PER_ROW;
    const bool allFromCache = (!kv_new) || (t0 + BK <= start_pos);
    const bool allValid = (t0 + BK - 1 <= keyEnd);

    if constexpr (Cache::kCanCpAsync) {
        if (allFromCache) {
            const bool noWrap = (t0 + BK <= cache_len);
#pragma unroll 2
            for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
                const int j = idx / VEC_PER_ROW;
                const int d = (idx % VEC_PER_ROW) * 8;
                const int t = t0 + j;
                const bool valid = allValid || (t <= keyEnd);
                const size_t slot = valid ? (noWrap ? (size_t)t : (size_t)(t % cache_len)) : 0;
                cache.template cp_async8_one<IS_K>(dst + j * HD + att_swizzle(j, d), slot, (int)headOff + d, valid);
            }
            att_cp_async_commit();
            return true;
        }
    }

    if (kv_new && t0 >= start_pos) {
        const float* base = kv_new + (size_t)(t0 - start_pos) * kv_stride + headOff;
#pragma unroll 1
        for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
            const int j = idx / VEC_PER_ROW;
            const int d = (idx % VEC_PER_ROW) * 8;
            uint4 packed = make_uint4(0, 0, 0, 0);
            if (allValid || (t0 + j <= keyEnd)) {
                const float* src = base + (size_t)j * kv_stride + d;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                packed = make_uint4(att_pack_f16(v0.x, v0.y), att_pack_f16(v0.z, v0.w),
                                    att_pack_f16(v1.x, v1.y), att_pack_f16(v1.z, v1.w));
            }
            *reinterpret_cast<uint4*>(dst + j * HD + att_swizzle(j, d)) = packed;
        }
        return false;
    }

    if (allFromCache) {
        const bool noWrap = (t0 + BK <= cache_len);
#pragma unroll 1
        for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
            const int j = idx / VEC_PER_ROW;
            const int d = (idx % VEC_PER_ROW) * 8;
            const int t = t0 + j;
            uint4 packed = make_uint4(0, 0, 0, 0);
            if (allValid || (t <= keyEnd)) {
                const size_t slot = noWrap ? (size_t)t : (size_t)(t % cache_len);
                packed = cache.template load8_one<IS_K>(slot, (int)headOff + d);
            }
            *reinterpret_cast<uint4*>(dst + j * HD + att_swizzle(j, d)) = packed;
        }
        return false;
    }

#pragma unroll 1
    for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
        const int j = idx / VEC_PER_ROW;
        const int d = (idx % VEC_PER_ROW) * 8;
        const int t = t0 + j;
        uint4 packed = make_uint4(0, 0, 0, 0);
        if (allValid || (t <= keyEnd)) {
            if (t < start_pos) {
                const size_t slot = t < cache_len ? (size_t)t : (size_t)(t % cache_len);
                packed = cache.template load8_one<IS_K>(slot, (int)headOff + d);
            } else {
                const float* src = kv_new + (size_t)(t - start_pos) * kv_stride + headOff + d;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                packed = make_uint4(att_pack_f16(v0.x, v0.y), att_pack_f16(v0.z, v0.w),
                                    att_pack_f16(v1.x, v1.y), att_pack_f16(v1.z, v1.w));
            }
        }
        *reinterpret_cast<uint4*>(dst + j * HD + att_swizzle(j, d)) = packed;
    }
    return false;
}
#endif

template <int HD, int WARPS, int WARP_ROWS, int BK, int MIN_BLOCKS, bool BIASED, typename Cache>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLOCKS) attention_prefill_mma_kernel(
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
    constexpr int THREADS = WARPS * 32;
    constexpr int BQ = WARP_ROWS * 16;
    constexpr int D_SPLITS = WARPS / WARP_ROWS;
    constexpr int HD_OUT = HD / D_SPLITS;
    constexpr int KSTEPS = HD / 16;
    constexpr int NT_S = BK / 8;
    constexpr int NT_O = HD_OUT / 8;
    constexpr bool Q_IN_REG = HD <= 128;
    extern __shared__ __align__(16) uint16_t att_smem[];
    // When Q stays in registers across the key loop, ks/vs alias qf_smem after
    // the prologue load. With XOR swizzling (stride == HD, no row padding),
    // HD=128 fits 3 blocks/SM (32 KiB each) and HD=256 fits 8 warps/block in 96 KiB.
    uint16_t* qf_smem = att_smem;
    uint16_t* ks = Q_IN_REG ? att_smem : (qf_smem + BQ * HD);
    uint16_t* vs = ks + BK * HD;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warpRow = warp / D_SPLITS;
    const int dOut0 = (warp % D_SPLITS) * HD_OUT;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int kvHead = blockIdx.y;
    const size_t qStride = (size_t)n_head * HD;
    // Schedule longest causal blocks first so the tail wave runs 1-tile blocks
    // while keeping consecutive blocks on the same kvHead for L2 reuse.
    const int bx = gridDim.x - 1 - blockIdx.x;
    const int64_t flat0 = (int64_t)bx * BQ;
    const int r0 = (int)(flat0 / group);
    const int64_t lastRow = (flat0 + BQ - 1) / group;
    const int rLast = lastRow < (int64_t)(n - 1) ? (int)lastRow : n - 1;

    unsigned qf[Q_IN_REG ? KSTEPS : 1][4];
    for (int idx = tid; idx < BQ * (HD / 4); idx += THREADS) {
        const int qv = idx / (HD / 4);
        const int d = (idx % (HD / 4)) * 4;
        const int64_t flat = flat0 + qv;
        const int r = (int)(flat / group);
        const int h = kvHead * group + (int)(flat % group);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < n) v = *reinterpret_cast<const float4*>(q + (size_t)r * qStride + (size_t)h * HD + d);
        *reinterpret_cast<uint2*>(qf_smem + qv * HD + att_swizzle(qv, d)) =
            make_uint2(att_pack_f16(v.x, v.y), att_pack_f16(v.z, v.w));
    }
    __syncthreads();
    if constexpr (Q_IN_REG) {
#pragma unroll
        for (int ks_i = 0; ks_i < KSTEPS; ks_i++) {
            const int mi = lane >> 3;
            const int row = warpRow * 16 + (lane & 7) + ((mi & 1) << 3);
            const int col = ks_i * 16 + ((mi >> 1) << 3);
            qb_ldmatrix_x4(qf[ks_i], qf_smem + row * HD + att_swizzle(row, col));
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
    // Warp-wide causal bounds: [warpStartMin, warpPosMax] skips fully masked
    // tiles; [warpStartMax, warpPosMin] identifies fully unmasked interior tiles.
    int warpPosMax = max(vPos[0], vPos[1]);
    int warpPosMin = min(vPos[0], vPos[1]);
    int warpStartMin = min(vStart[0], vStart[1]);
    int warpStartMax = max(vStart[0], vStart[1]);
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        warpPosMax = max(warpPosMax, __shfl_xor_sync(0xffffffffu, warpPosMax, o));
        warpPosMin = min(warpPosMin, __shfl_xor_sync(0xffffffffu, warpPosMin, o));
        warpStartMin = min(warpStartMin, __shfl_xor_sync(0xffffffffu, warpStartMin, o));
        warpStartMax = max(warpStartMax, __shfl_xor_sync(0xffffffffu, warpStartMax, o));
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const float scaleLog2 = scale * LOG2E;
    const bool simpleSoftmax = (!BIASED) && (softcap == 0.0f) && (scale > 0.0f);

    // Running max m[2] is kept in log2-scaled units so inner softmax uses
    // single-instruction ex2.approx.ftz.f32 without extra LOG2E multiplies.
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.f, 0.f};
    const float* biasRow[2] = {nullptr, nullptr};
    if constexpr (BIASED) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            if (vPos[i] < 0) continue;
            const int64_t flat = flat0 + warpRow * 16 + g + i * 8;
            const size_t rh = (size_t)(flat / group) * n_head + kvHead * group + (int)(flat % group);
            if (bias.table) biasRow[i] = bias.table + rh * bias.extent;
            if (bias.sinks) {
                m[i] = bias.sinks[rh] * LOG2E;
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

    // Prologue: stage K[keyBegin] into ks.
    if (keyBegin <= keyEnd) {
        if (att_stage_kv_tile<true, HD, BK, THREADS>(
                ks, k_new, cache, keyBegin, keyEnd, start_pos, kv_stride, headOff, cache_len, tid)) {
            att_cp_async_wait_all();
        }
        __syncthreads();
    }

    for (int t0 = keyBegin; t0 <= keyEnd; t0 += BK) {
        // Overlap V[t0] staging (cp.async for f16 cache) with Q@K[t0]^T + softmax.
        const bool vAsync = att_stage_kv_tile<false, HD, BK, THREADS>(
            vs, v_new, cache, t0, keyEnd, start_pos, kv_stride, headOff, cache_len, tid);

        const bool active = (t0 <= warpPosMax) && (t0 + BK > warpStartMin);
        unsigned pFrag[BK / 16][4];
        if (active) {
            float s[NT_S][4];
#pragma unroll
            for (int i = 0; i < NT_S; i++)
#pragma unroll
                for (int e = 0; e < 4; e++) s[i][e] = 0.f;
            if constexpr (Q_IN_REG) {
#pragma unroll
                for (int ks_i = 0; ks_i < KSTEPS; ks_i++) {
#pragma unroll
                    for (int nt = 0; nt < NT_S; nt += 2) {
                        const int mi = lane >> 3;
                        const int key = (nt + (mi >> 1)) * 8 + (lane & 7);
                        const int col = ks_i * 16 + ((mi & 1) << 3);
                        unsigned b[4];
                        qb_ldmatrix_x4(b, ks + key * HD + att_swizzle(lane, col));
                        att_mma_f16(s[nt], qf[ks_i], b[0], b[1]);
                        att_mma_f16(s[nt + 1], qf[ks_i], b[2], b[3]);
                    }
                }
            } else {
#pragma unroll 4
                for (int ks_i = 0; ks_i < KSTEPS; ks_i++) {
                    unsigned qf_t[4];
                    const int mi = lane >> 3;
                    const int qrow = warpRow * 16 + (lane & 7) + ((mi & 1) << 3);
                    const int qcol = ks_i * 16 + ((mi >> 1) << 3);
                    qb_ldmatrix_x4(qf_t, qf_smem + qrow * HD + att_swizzle(lane, qcol));
#pragma unroll
                    for (int nt = 0; nt < NT_S; nt += 2) {
                        const int key = (nt + (mi >> 1)) * 8 + (lane & 7);
                        const int col = ks_i * 16 + ((mi & 1) << 3);
                        unsigned b[4];
                        qb_ldmatrix_x4(b, ks + key * HD + att_swizzle(lane, col));
                        att_mma_f16(s[nt], qf_t, b[0], b[1]);
                        att_mma_f16(s[nt + 1], qf_t, b[2], b[3]);
                    }
                }
            }

            float alpha[2];
            const bool fullTile = simpleSoftmax && (t0 >= warpStartMax) && (t0 + BK - 1 <= warpPosMin);
            if (fullTile) {
                float tmaxRaw[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int nt = 0; nt < NT_S; nt++) {
                    tmaxRaw[0] = fmaxf(tmaxRaw[0], fmaxf(s[nt][0], s[nt][1]));
                    tmaxRaw[1] = fmaxf(tmaxRaw[1], fmaxf(s[nt][2], s[nt][3]));
                }
                float negM[2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    tmaxRaw[i] = fmaxf(tmaxRaw[i], __shfl_xor_sync(0xffffffffu, tmaxRaw[i], 1));
                    tmaxRaw[i] = fmaxf(tmaxRaw[i], __shfl_xor_sync(0xffffffffu, tmaxRaw[i], 2));
                    const float mNew = fmaxf(m[i], tmaxRaw[i] * scaleLog2);
                    alpha[i] = att_ex2(m[i] - mNew);
                    m[i] = mNew;
                    l[i] *= alpha[i];
                    negM[i] = -mNew;
                }
#pragma unroll
                for (int kk = 0; kk < BK / 16; kk++) {
                    const float p00 = att_ex2(fmaf(s[2 * kk][0], scaleLog2, negM[0]));
                    const float p01 = att_ex2(fmaf(s[2 * kk][1], scaleLog2, negM[0]));
                    const float p02 = att_ex2(fmaf(s[2 * kk][2], scaleLog2, negM[1]));
                    const float p03 = att_ex2(fmaf(s[2 * kk][3], scaleLog2, negM[1]));
                    const float p10 = att_ex2(fmaf(s[2 * kk + 1][0], scaleLog2, negM[0]));
                    const float p11 = att_ex2(fmaf(s[2 * kk + 1][1], scaleLog2, negM[0]));
                    const float p12 = att_ex2(fmaf(s[2 * kk + 1][2], scaleLog2, negM[1]));
                    const float p13 = att_ex2(fmaf(s[2 * kk + 1][3], scaleLog2, negM[1]));
                    l[0] += p00;
                    l[0] += p01;
                    l[0] += p10;
                    l[0] += p11;
                    l[1] += p02;
                    l[1] += p03;
                    l[1] += p12;
                    l[1] += p13;
                    pFrag[kk][0] = att_pack_f16(p00, p01);
                    pFrag[kk][1] = att_pack_f16(p02, p03);
                    pFrag[kk][2] = att_pack_f16(p10, p11);
                    pFrag[kk][3] = att_pack_f16(p12, p13);
                }
            } else {
                float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int nt = 0; nt < NT_S; nt++) {
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int i = e >> 1;
                        const int key = t0 + nt * 8 + t4 * 2 + (e & 1);
                        const bool valid = (key >= vStart[i]) && (key <= vPos[i]);
                        float sc;
                        if (simpleSoftmax) {
                            sc = valid ? (s[nt][e] * scaleLog2) : -INFINITY;
                        } else {
                            sc = s[nt][e] * scale;
                            if constexpr (BIASED) {
                                const int dist = vPos[i] - key;
                                if (biasRow[i] && valid && dist < bias.extent) sc += biasRow[i][dist];
                            }
                            if (softcap > 0.0f) sc = tanhf(sc / softcap) * softcap;
                            sc = valid ? (sc * LOG2E) : -INFINITY;
                        }
                        s[nt][e] = sc;
                        tmax[i] = fmaxf(tmax[i], sc);
                    }
                }
                float negM[2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffffu, tmax[i], 1));
                    tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffffu, tmax[i], 2));
                    const float mNew = fmaxf(m[i], tmax[i]);
                    const float mUse = mNew == -INFINITY ? 0.0f : mNew;
                    alpha[i] = att_ex2(m[i] - mUse);
                    m[i] = mNew;
                    l[i] *= alpha[i];
                    negM[i] = -mUse;
                }
#pragma unroll
                for (int kk = 0; kk < BK / 16; kk++) {
                    const float p00 = att_ex2(s[2 * kk][0] + negM[0]);
                    const float p01 = att_ex2(s[2 * kk][1] + negM[0]);
                    const float p02 = att_ex2(s[2 * kk][2] + negM[1]);
                    const float p03 = att_ex2(s[2 * kk][3] + negM[1]);
                    const float p10 = att_ex2(s[2 * kk + 1][0] + negM[0]);
                    const float p11 = att_ex2(s[2 * kk + 1][1] + negM[0]);
                    const float p12 = att_ex2(s[2 * kk + 1][2] + negM[1]);
                    const float p13 = att_ex2(s[2 * kk + 1][3] + negM[1]);
                    l[0] += p00;
                    l[0] += p01;
                    l[0] += p10;
                    l[0] += p11;
                    l[1] += p02;
                    l[1] += p03;
                    l[1] += p12;
                    l[1] += p13;
                    pFrag[kk][0] = att_pack_f16(p00, p01);
                    pFrag[kk][1] = att_pack_f16(p02, p03);
                    pFrag[kk][2] = att_pack_f16(p10, p11);
                    pFrag[kk][3] = att_pack_f16(p12, p13);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT_O; nt++) {
                o[nt][0] *= alpha[0];
                o[nt][1] *= alpha[0];
                o[nt][2] *= alpha[1];
                o[nt][3] *= alpha[1];
            }
        }

        if (vAsync) att_cp_async_wait_all();
        __syncthreads();

        // Overlap K[t0 + BK] staging with P[t0]@V[t0].
        const bool hasNext = (t0 + BK <= keyEnd);
        bool nextKAsync = false;
        if (hasNext) {
            nextKAsync = att_stage_kv_tile<true, HD, BK, THREADS>(
                ks, k_new, cache, t0 + BK, keyEnd, start_pos, kv_stride, headOff, cache_len, tid);
        }

        if (active) {
#pragma unroll
            for (int kk = 0; kk < BK / 16; kk++) {
#pragma unroll
                for (int dt = 0; dt < NT_O; dt += 2) {
                    const int mi = lane >> 3;
                    const int key = kk * 16 + ((mi & 1) << 3) + (lane & 7);
                    const int d = dOut0 + (dt + (mi >> 1)) * 8;
                    unsigned b[4];
                    att_ldmatrix_x4_trans(b, vs + key * HD + att_swizzle(lane, d));
                    att_mma_f16(o[dt], pFrag[kk], b[0], b[1]);
                    att_mma_f16(o[dt + 1], pFrag[kk], b[2], b[3]);
                }
            }
        }

        if (hasNext) {
            if (nextKAsync) att_cp_async_wait_all();
            __syncthreads();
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
    if (headDim == 256) return 128;
    return 32;
}

static size_t prefillMmaSmemBytes(int headDim) {
    const int bq = prefillMmaBQ(headDim);
    const int bk = headDim <= 128 ? 64 : 32;
    const int rows = (headDim <= 128) ? (bq > 2 * bk ? bq : 2 * bk) : (bq + 2 * bk);
    return sizeof(uint16_t) * (size_t)rows * (size_t)headDim;
}

// Cache (sm_major, sm_minor, max_optin_smem) per device so repeated prefill
// support and dispatch checks do not re-query the CUDA driver every layer.
static bool prefillDeviceAttrs(int& smOut, int& optinOut) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    constexpr int kMaxCachedDevs = 64;
    static std::atomic<int> cached_sm[kMaxCachedDevs];
    static std::atomic<int> cached_smem[kMaxCachedDevs];
    if (dev >= 0 && dev < kMaxCachedDevs) {
        const int sm = cached_sm[dev].load(std::memory_order_acquire);
        if (sm > 0) {
            smOut = sm;
            optinOut = cached_smem[dev].load(std::memory_order_relaxed);
            return true;
        }
    }
    int major = 0, minor = 0, optin = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return false;
    const int sm = major * 100 + minor;
    if (dev >= 0 && dev < kMaxCachedDevs && sm > 0) {
        cached_smem[dev].store(optin, std::memory_order_relaxed);
        cached_sm[dev].store(sm, std::memory_order_release);
    }
    smOut = sm;
    optinOut = optin;
    return true;
}

static cudaError_t ensurePrefillMaxDynamicSmem(
    const void* kernel,
    size_t smem,
    std::atomic<int>& configured_dev) {
    constexpr size_t kDefaultMaxDynamicSmem = 48 * 1024;
    if (smem <= kDefaultMaxDynamicSmem) return cudaSuccess;
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    if (configured_dev.load(std::memory_order_acquire) == dev) return cudaSuccess;
    e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return e;
    configured_dev.store(dev, std::memory_order_release);
    return cudaSuccess;
}

// The tensor-core kernel takes head_dim 64, 128, 256 and 512 on sm_80+ when
// its tiles fit the opt-in shared memory.
static bool prefillMmaUsable(int headDim, int group) {
    if (headDim != 64 && headDim != 128 && headDim != 256 && headDim != 512) return false;
    if (group > prefillMmaBQ(headDim)) return false;
    int sm = 0, optin = 0;
    if (!prefillDeviceAttrs(sm, optin)) return false;
    return (sm / 100) >= 8 && prefillMmaSmemBytes(headDim) <= (size_t)optin;
}

template <int HD, int WARPS, int WARP_ROWS, int BK, int MIN_BLOCKS, bool BIASED, typename Cache>
static int launchPrefillMma(const float* q, const float* kNew, const float* vNew, const Cache& cache, float* out,
                            int n, int startPos, int kvStride, int nHead, int group, int cacheLen, float scale,
                            float softcap, int window, const PrefillBias& bias, cudaStream_t stream) {
    const size_t smem = prefillMmaSmemBytes(HD);
    static std::atomic<int> configured_dev{-1};
    cudaError_t e = ensurePrefillMaxDynamicSmem(
        reinterpret_cast<const void*>(
            attention_prefill_mma_kernel<HD, WARPS, WARP_ROWS, BK, MIN_BLOCKS, BIASED, Cache>),
        smem, configured_dev);
    if (e != cudaSuccess) return e;
    const int bq = WARP_ROWS * 16;
    const int blocks = (int)(((int64_t)n * group + bq - 1) / bq);
    dim3 grid(blocks, nHead / group);
    attention_prefill_mma_kernel<HD, WARPS, WARP_ROWS, BK, MIN_BLOCKS, BIASED, Cache>
        <<<grid, WARPS * 32, smem, stream>>>(
            q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias);
    return cudaGetLastError();
}

static size_t prefillSmemBytesFor(int headDim, int qpw) {
    const size_t qBytes = sizeof(float) * (size_t)(PREFILL_WARPS * qpw) * (size_t)headDim;
    const size_t kvBytes = sizeof(uint16_t) * (size_t)PREFILL_KT * ((size_t)(headDim + 2) + (size_t)headDim);
    return qBytes + kvBytes;
}

static int deviceOptinSmem() {
    int sm = 0, optin = 0;
    if (!prefillDeviceAttrs(sm, optin)) return 0;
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
    static std::atomic<int> configured_dev{-1};
    cudaError_t e = ensurePrefillMaxDynamicSmem(
        reinterpret_cast<const void*>(attention_prefill_f16_kernel<DPL, QPW, BIASED, Cache>),
        smem, configured_dev);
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
            return launchPrefillMma<64, 4, 4, 64, 4, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        case 128:
            return launchPrefillMma<128, 4, 4, 64, 3, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        case 256:
            return launchPrefillMma<256, 8, 8, 32, 1, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
        default:
            return launchPrefillMma<512, 4, 2, 32, 1, BIASED>(q, kNew, vNew, cache, out, n, startPos, kvStride, nHead, group, cacheLen, scale, softcap, window, bias, stream);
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

// mantleCudaAttentionPrefillFp4 is mantleCudaAttentionPrefillQ8 over an
// FP4 (E2M1 + E4M3 per-16 scale) cache. Query vectors are already rotated into
// the Hadamard basis by the caller before launch, and the output is un-rotated
// after launch.
extern "C" __host__ int mantleCudaAttentionPrefillFp4(
    const float* q,
    const float* kNew,
    const float* vNew,
    const uint8_t* cacheK,
    const uint8_t* cacheV,
    const uint8_t* kScales,
    const uint8_t* vScales,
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
    if ((relTable && relExtent <= 0) || !q || !cacheK || !cacheV || !kScales || !vScales || !out ||
        ((kNew == nullptr) != (vNew == nullptr)) ||
        n <= 0 || startPos < 0 || kvStride <= 0 || (kvStride & 15) != 0 || cacheLen <= 0 ||
        (!kNew && (int64_t)startPos + n > cacheLen) ||
        startPos > INT32_MAX - n || !mantleCudaAttentionPrefillF16Supported(headDim, nHead, kvHeads)) {
        return cudaErrorInvalidValue;
    }
    const Fp4CacheReader cache{cacheK, cacheV, kScales, vScales, kvStride};
    const PrefillBias bias{sinks, relTable, relExtent};
    return dispatchPrefill(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, nHead / kvHeads,
                           cacheLen, scale, softcap, window, bias, stream);
}

__global__ void dequant_kv_fp4_rows_kernel(
    const uint8_t* __restrict__ kf,
    const uint8_t* __restrict__ kScales,
    const uint8_t* __restrict__ vf,
    const uint8_t* __restrict__ vScales,
    float* __restrict__ kOut,
    float* __restrict__ vOut,
    size_t total,
    int kvStride)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const bool isV = blockIdx.y == 1;
    const size_t row = i / (size_t)kvStride;
    const int col = (int)(i % (size_t)kvStride);
    const size_t row_bytes = (size_t)kvStride >> 1;
    const size_t row_scales = (size_t)kvStride >> 4;
    const uint8_t packed = (isV ? vf : kf)[row * row_bytes + (col >> 1)];
    const uint8_t scale_u8 = (isV ? vScales : kScales)[row * row_scales + (col >> 4)];
    const float half_s = fp4_e4m3_to_f32(scale_u8) * 0.5f;
    const uint32_t nib = (packed >> ((col & 1) << 2)) & 0xFu;
    (isV ? vOut : kOut)[i] = fp4_e2m1_x2_to_f32(nib) * half_s;
}

extern "C" __host__ int mantleCudaDequantKVFp4Rows(
    const uint8_t* kf,
    const uint8_t* kScales,
    const uint8_t* vf,
    const uint8_t* vScales,
    float* kOut,
    float* vOut,
    int nRows,
    int kvStride,
    cudaStream_t stream)
{
    if (!kf || !kScales || !vf || !vScales || !kOut || !vOut || nRows <= 0 || kvStride <= 0 ||
        (kvStride & 15) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t total = (size_t)nRows * (size_t)kvStride;
    const int threads = 256;
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > INT32_MAX) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)blocks, 2);
    dequant_kv_fp4_rows_kernel<<<grid, threads, 0, stream>>>(kf, kScales, vf, vScales, kOut, vOut, total, kvStride);
    return cudaGetLastError();
}

// One block per (row, head) pair: table[rh][dist] = states[rh] . proj[dist]
// over d_rel, for every dist below extent.
// Tiled SMEM matrix multiply `table[rows, extent] = states[rows, dRel] * proj[extent, dRel]^T`.
// Coalesces both `states` and `proj` loads along `dRel` and reuses each 32x32
// `proj` tile across 16 rows (and each 16x32 `states` tile across 32 distances).
__global__ void rel_bias_table_kernel(
    const float* __restrict__ states,
    const float* __restrict__ proj,
    float* __restrict__ table,
    int rows,
    int extent,
    int dRel)
{
    const int dist0 = (int)blockIdx.x * 32;
    const int row0 = (int)blockIdx.y * 16;
    const int tid = (int)threadIdx.x;
    const int r_local = tid >> 5;   // 0..7
    const int d_local = tid & 31;   // 0..31

    __shared__ float s_st[16][33];
    __shared__ float s_pr[32][33];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int k0 = 0; k0 < dRel; k0 += 32) {
        const int k_len = (dRel - k0 < 32) ? (dRel - k0) : 32;
        const int gk = k0 + d_local;
        const bool k_ok = d_local < k_len;

        const int r0 = row0 + r_local;
        const int r1 = r0 + 8;
        s_st[r_local][d_local] =
            (k_ok && r0 < rows) ? __ldg(states + (size_t)r0 * (size_t)dRel + gk) : 0.0f;
        s_st[r_local + 8][d_local] =
            (k_ok && r1 < rows) ? __ldg(states + (size_t)r1 * (size_t)dRel + gk) : 0.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ld = r_local + j * 8;
            const int gd = dist0 + ld;
            s_pr[ld][d_local] =
                (k_ok && gd < extent) ? __ldg(proj + (size_t)gd * (size_t)dRel + gk) : 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < k_len; ++k) {
            const float p = s_pr[d_local][k];
            acc0 = fmaf(s_st[r_local][k], p, acc0);
            acc1 = fmaf(s_st[r_local + 8][k], p, acc1);
        }
        __syncthreads();
    }

    const int gd = dist0 + d_local;
    if (gd < extent) {
        const int r0 = row0 + r_local;
        if (r0 < rows) {
            table[(size_t)r0 * (size_t)extent + (size_t)gd] = acc0;
        }
        const int r1 = r0 + 8;
        if (r1 < rows) {
            table[(size_t)r1 * (size_t)extent + (size_t)gd] = acc1;
        }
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
    dim3 grid((unsigned)((extent + 31) / 32), (unsigned)((rows + 15) / 16));
    rel_bias_table_kernel<<<grid, 256, 0, stream>>>(states, proj, table, rows, extent, dRel);
    return cudaGetLastError();
}
