#include <atomic>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "attn_prefill_common.cuh"
#include "rope.h"

// Kernels for the batched (prompt) attention block, replacing the per-row
// RoPE / KV-store launches and the one-key-at-a-time batched attention:
//
//   apply_rope_f32_rows: apply_rope_f32_inplace (attn_fused.cu) for n rows at
//     positions start_pos.., one launch; per-element math is identical.
//     `rope_sincosf` is defined in rope.h and shared, so both files perform
//     the angle reduction in F64.
//   store_kv_f16_rows: store_kv_f16_row for rows row0..n-1 of K and V, one
//     launch; per-element conversion is identical.
//   attention_prefill_{f16,q8,fp4}: causal (optionally sliding-window)
//     attention for n query rows, split across per-KV-dtype MMA and scalar TUs
//     so lazy CUDA module loading pulls in only the active kernel family.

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

// Cache (sm_major, sm_minor, max_optin_smem) per device so repeated prefill
// support and dispatch checks do not re-query the CUDA driver every layer.
bool prefillDeviceAttrs(int& smOut, int& optinOut) {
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

// The tensor-core kernel takes head_dim 64, 128, 256 and 512 on sm_80+ when
// its tiles fit the opt-in shared memory.
bool prefillMmaUsable(int headDim, int group) {
    if (headDim != 64 && headDim != 128 && headDim != 256 && headDim != 512) return false;
    if (group > prefillMmaBQ(headDim)) return false;
    int sm = 0, optin = 0;
    if (!prefillDeviceAttrs(sm, optin)) return false;
    return (sm / 100) >= 8 && prefillMmaSmemBytes(headDim) <= (size_t)optin;
}

int deviceOptinSmem() {
    int sm = 0, optin = 0;
    if (!prefillDeviceAttrs(sm, optin)) return 0;
    return optin;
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
    const int group = nHead / kvHeads;
    if (prefillMmaUsable(headDim, group)) {
        return mantle_attn_prefill_f16_mma(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
                                           cacheLen, scale, softcap, window, bias, stream);
    }
    return mantle_attn_prefill_f16_scalar(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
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
    const int group = nHead / kvHeads;
    if (prefillMmaUsable(headDim, group)) {
        return mantle_attn_prefill_q8_mma(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
                                          cacheLen, scale, softcap, window, bias, stream);
    }
    return mantle_attn_prefill_q8_scalar(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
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
    const int group = nHead / kvHeads;
    if (prefillMmaUsable(headDim, group)) {
        return mantle_attn_prefill_fp4_mma(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
                                           cacheLen, scale, softcap, window, bias, stream);
    }
    return mantle_attn_prefill_fp4_scalar(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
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
