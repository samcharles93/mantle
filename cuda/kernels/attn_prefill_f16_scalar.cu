#include "attn_prefill_common.cuh"

int mantle_attn_prefill_f16_scalar(
    const float* q, const float* kNew, const float* vNew, const F16CacheReader& cache, float* out,
    int n, int startPos, int kvStride, int headDim, int nHead, int group, int cacheLen,
    float scale, float softcap, int window, const PrefillBias& bias, cudaStream_t stream)
{
    return dispatchPrefillScalar(q, kNew, vNew, cache, out, n, startPos, kvStride, headDim, nHead, group,
                                 cacheLen, scale, softcap, window, bias, stream);
}
