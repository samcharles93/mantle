#include <cuda_runtime.h>
#include <float.h>

extern "C" {

// MoE router kernel.
// Inputs:
//   raw[numExperts]        — router logits (post-matvec, in-place)
//   bias[numExperts]       — additive selection bias (may be nullptr if biasLen==0)
//   biasLen                — number of valid bias entries (rest treated as 0)
//   k                      — number of experts to select (k <= 16, mantle_ops::MAX_TOP_K)
//   routeScale             — final weight scaling factor
//   normEps                — added to denominator sum before normalization
//   scoreMode              — 0 = fast sigmoid (RouterScore::FastSigmoid),
//                            1 = exact sigmoid (RouterScore::ExactSigmoid),
//                            2 = softmax (RouterScore::Softmax)
//   numExperts             — total experts
// Outputs:
//   raw                    — overwritten with score(raw) (no bias added)
//   idx[k]                 — selected expert indices (deterministic, lower-index wins ties)
//   weights[k]             — normalized weights: (raw[idx[j]] / (sum_raw_selected + normEps)) * routeScale
//
// Semantics:
//   raw[i]   = score(raw[i])
//   sel[i]   = raw[i] + (i < biasLen ? bias[i] : 0)
//   top-k argmax over sel[] with lower-index tiebreak
//   denom    = sum(raw[idx[j]] for j in 0..k-1); if denom + normEps == 0 -> denom=1 else denom += normEps
//   w[j]     = raw[idx[j]] / denom * routeScale   (or 0 if idx<0)
//
// One block per token (grid.x == nTokens). Threads == numExperts (rounded to
// next pow2, capped at 1024).

__global__ void moe_router_f32_kernel(
    float* __restrict__ raw,
    const float* __restrict__ bias,
    int biasLen,
    int k,
    float routeScale,
    float normEps,
    int scoreMode,
    int numExperts,
    int* __restrict__ idxOut,
    float* __restrict__ weightsOut
) {
    extern __shared__ float smem[];
    // Layout:
    //   smem[0 .. numExperts-1]            : sel scores (mutable; -INF marks selected)
    //   smem[numExperts .. 2*numExperts-1] : raw scores (post-score, immutable)
    //   smem[2*numExperts .. ]             : reduction scratch (val pairs)
    float* sel = smem;
    float* sig = smem + numExperts;
    float* redVal = smem + 2 * numExperts;
    int* redIdx = (int*)(redVal + blockDim.x);

    const size_t tok = static_cast<size_t>(blockIdx.x);
    float* rawTok = raw + tok * static_cast<size_t>(numExperts);
    int* idxTok = idxOut + tok * static_cast<size_t>(k);
    float* weightsTok = weightsOut + tok * static_cast<size_t>(k);

    int tid = threadIdx.x;

    // Phase 1: score(raw) into both sig[] and raw[]; sel[] = score + bias
    if (scoreMode == 2) {
        float localMax = -FLT_MAX;
        for (int i = tid; i < numExperts; i += blockDim.x) {
            localMax = fmaxf(localMax, rawTok[i]);
        }
        redVal[tid] = localMax;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                redVal[tid] = fmaxf(redVal[tid], redVal[tid + s]);
            }
            __syncthreads();
        }
        float maxVal = redVal[0];
        __syncthreads();

        float localSum = 0.0f;
        for (int i = tid; i < numExperts; i += blockDim.x) {
            float e = expf(rawTok[i] - maxVal);
            sig[i] = e;
            localSum += e;
        }
        redVal[tid] = localSum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                redVal[tid] += redVal[tid + s];
            }
            __syncthreads();
        }
        float sumExp = (redVal[0] > 0.0f) ? redVal[0] : 1.0f;
        for (int i = tid; i < numExperts; i += blockDim.x) {
            float s = sig[i] / sumExp;
            sig[i] = s;
            rawTok[i] = s;
            float b = (bias != nullptr && i < biasLen) ? bias[i] : 0.0f;
            sel[i] = s + b;
        }
    } else {
        for (int i = tid; i < numExperts; i += blockDim.x) {
            float v = rawTok[i];
            // scoreMode 0 is `RouterScore::FastSigmoid`, 1 is `ExactSigmoid`. The two
            // must not be collapsed: a block configured for the exact score would
            // otherwise route on a different sigmoid here than on the CPU.
            float s = (scoreMode == 1) ? 1.0f / (1.0f + expf(-v))
                                       : 1.0f / (1.0f + __expf(-v));
            sig[i] = s;
            rawTok[i] = s;
            float b = (bias != nullptr && i < biasLen) ? bias[i] : 0.0f;
            sel[i] = s + b;
        }
    }
    __syncthreads();

    // Phase 2: iterative top-K argmax with lower-index tiebreak.
    for (int j = 0; j < k; ++j) {
        // Each thread scans its strided slice; track local best (max value, lowest index).
        float bestV = -FLT_MAX;
        int   bestI = -1;
        for (int i = tid; i < numExperts; i += blockDim.x) {
            float v = sel[i];
            if (v > bestV || (v == bestV && (bestI < 0 || i < bestI))) {
                bestV = v;
                bestI = i;
            }
        }
        redVal[tid] = bestV;
        redIdx[tid] = bestI;
        __syncthreads();

        // Tree reduction: max value with lower-index tiebreak.
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                float vR = redVal[tid + s];
                int   iR = redIdx[tid + s];
                float vL = redVal[tid];
                int   iL = redIdx[tid];
                bool takeR = (vR > vL) || (vR == vL && iR >= 0 && (iL < 0 || iR < iL));
                if (takeR) {
                    redVal[tid] = vR;
                    redIdx[tid] = iR;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int chosen = redIdx[0];
            idxTok[j] = chosen;
            if (chosen >= 0 && chosen < numExperts) {
                sel[chosen] = -FLT_MAX;
            }
        }
        __syncthreads();
    }

    // Phase 3: weight normalization. denom = sum(sig[idx[j]]) over j with idx>=0.
    if (tid == 0) {
        float denom = 0.0f;
        for (int j = 0; j < k; ++j) {
            int id = idxTok[j];
            if (id >= 0 && id < numExperts) {
                denom += sig[id];
            }
        }
        if (denom + normEps == 0.0f) {
            denom = 1.0f;
        } else {
            denom += normEps;
        }
        for (int j = 0; j < k; ++j) {
            int id = idxTok[j];
            if (id < 0 || id >= numExperts) {
                weightsTok[j] = 0.0f;
            } else {
                weightsTok[j] = (sig[id] / denom) * routeScale;
            }
        }
    }
}

static int nextPow2(int v) {
    int p = 1;
    while (p < v) p <<= 1;
    return p;
}

int mantleCudaMoERouterBatchF32(
    float* raw,
    const float* bias,
    int biasLen,
    int k,
    float routeScale,
    float normEps,
    int scoreMode,
    int numExperts,
    int nTokens,
    int* idxOut,
    float* weightsOut,
    cudaStream_t stream
) {
    if (nTokens <= 0) {
        return cudaSuccess;
    }
    if (numExperts <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }
    if (scoreMode != 0 && scoreMode != 1 && scoreMode != 2) {
        return cudaErrorInvalidValue;
    }
    int blockSize = nextPow2(numExperts);
    if (blockSize > 1024) blockSize = 1024;
    if (blockSize < 32) blockSize = 32;
    size_t shBytes = sizeof(float) * (size_t)numExperts * 2
                   + sizeof(float) * (size_t)blockSize
                   + sizeof(int)   * (size_t)blockSize;
    moe_router_f32_kernel<<<static_cast<unsigned>(nTokens), blockSize, shBytes, stream>>>(
        raw, bias, biasLen, k, routeScale, normEps, scoreMode, numExperts, idxOut, weightsOut);
    return cudaGetLastError();
}

int mantleCudaMoERouterF32(
    float* raw,
    const float* bias,
    int biasLen,
    int k,
    float routeScale,
    float normEps,
    int scoreMode,
    int numExperts,
    int* idxOut,
    float* weightsOut,
    cudaStream_t stream
) {
    return mantleCudaMoERouterBatchF32(
        raw, bias, biasLen, k, routeScale, normEps, scoreMode, numExperts, 1,
        idxOut, weightsOut, stream);
}

} // extern "C"
