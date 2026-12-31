#include <climits>
#include <cstdint>
#include <cuda_runtime.h>
#include <float.h>
#include "pdl.h"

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

__device__ __forceinline__ float mr_warp_max(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    }
    return val;
}

__device__ __forceinline__ float mr_warp_sum(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ void mr_warp_argmax(float& bestV, int& bestI) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float vO = __shfl_xor_sync(0xffffffffu, bestV, off);
        int iO = __shfl_xor_sync(0xffffffffu, bestI, off);
        if (vO > bestV || (vO == bestV && iO >= 0 && (bestI < 0 || iO < bestI))) {
            bestV = vO;
            bestI = iO;
        }
    }
}

// Register-resident 1-warp path when numExperts <= 256 && k <= 16: zero shared
// memory and zero block barriers. Each lane owns up to 8 experts in registers.
__global__ void moe_router_warp_f32_kernel(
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
    const int lane = threadIdx.x;
    const size_t tok = static_cast<size_t>(blockIdx.x);
    float* rawTok = raw + tok * static_cast<size_t>(numExperts);
    int* idxTok = idxOut + tok * static_cast<size_t>(k);
    float* weightsTok = weightsOut + tok * static_cast<size_t>(k);

    MANTLE_PDL_WAIT();

    float my_sig[8];
    float my_sel[8];
    if (scoreMode == 2) {
        float localMax = -FLT_MAX;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int i = lane + (m << 5);
            if (i < numExperts) {
                float v = rawTok[i];
                my_sig[m] = v;
                localMax = fmaxf(localMax, v);
            } else {
                my_sig[m] = -FLT_MAX;
            }
        }
        const float maxVal = mr_warp_max(localMax);
        float localSum = 0.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int i = lane + (m << 5);
            if (i < numExperts) {
                float e = expf(my_sig[m] - maxVal);
                my_sig[m] = e;
                localSum += e;
            } else {
                my_sig[m] = 0.0f;
            }
        }
        float sumExp = mr_warp_sum(localSum);
        if (!(sumExp > 0.0f)) sumExp = 1.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int i = lane + (m << 5);
            if (i < numExperts) {
                float s = my_sig[m] / sumExp;
                my_sig[m] = s;
                rawTok[i] = s;
                float b = (bias != nullptr && i < biasLen) ? bias[i] : 0.0f;
                my_sel[m] = s + b;
            } else {
                my_sig[m] = 0.0f;
                my_sel[m] = -FLT_MAX;
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int i = lane + (m << 5);
            if (i < numExperts) {
                float v = rawTok[i];
                float s = (scoreMode == 1) ? 1.0f / (1.0f + expf(-v))
                                           : 1.0f / (1.0f + __expf(-v));
                my_sig[m] = s;
                rawTok[i] = s;
                float b = (bias != nullptr && i < biasLen) ? bias[i] : 0.0f;
                my_sel[m] = s + b;
            } else {
                my_sig[m] = 0.0f;
                my_sel[m] = -FLT_MAX;
            }
        }
    }

    int slot_idx = -1;
    float slot_sig = 0.0f;
    float denom_seq = 0.0f;
    for (int j = 0; j < k; ++j) {
        float bestV = -FLT_MAX;
        int bestI = -1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int i = lane + (m << 5);
            if (i < numExperts) {
                float v = my_sel[m];
                if (v > bestV || (v == bestV && (bestI < 0 || i < bestI))) {
                    bestV = v;
                    bestI = i;
                }
            }
        }
        mr_warp_argmax(bestV, bestI);
        int chosen = bestI;
        bool valid = (chosen >= 0 && chosen < numExperts);
        int owner = valid ? (chosen & 31) : 0;
        int slot_m = valid ? (chosen >> 5) : 0;
        float owner_sig = 0.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m == slot_m) {
                owner_sig = my_sig[m];
                if (valid && lane == owner) {
                    my_sel[m] = -FLT_MAX;
                }
            }
        }
        float chosen_sig = valid ? __shfl_sync(0xffffffffu, owner_sig, owner) : 0.0f;
        if (lane == 0 && valid) {
            denom_seq += chosen_sig;
        }
        if (lane == j) {
            slot_idx = chosen;
            slot_sig = chosen_sig;
        }
    }

    float denom = __shfl_sync(0xffffffffu, denom_seq, 0);
    if (denom + normEps == 0.0f) {
        denom = 1.0f;
    } else {
        denom += normEps;
    }
    if (lane < k) {
        idxTok[lane] = slot_idx;
        weightsTok[lane] = (slot_idx < 0 || slot_idx >= numExperts)
                               ? 0.0f
                               : (slot_sig / denom) * routeScale;
    }
    MANTLE_PDL_TRIGGER();
}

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

    MANTLE_PDL_WAIT();

    // Phase 1: score(raw) into both sig[] and raw[]; sel[] = score + bias
    if (scoreMode == 2) {
        float localMax = -FLT_MAX;
        for (int i = tid; i < numExperts; i += blockDim.x) {
            localMax = fmaxf(localMax, rawTok[i]);
        }
        localMax = mr_warp_max(localMax);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nWarps = blockDim.x >> 5;
        if (lane == 0) redVal[warp] = localMax;
        __syncthreads();
        float maxVal = -FLT_MAX;
        if (warp == 0) {
            float v = (lane < nWarps) ? redVal[lane] : -FLT_MAX;
            maxVal = mr_warp_max(v);
            if (lane == 0) redVal[0] = maxVal;
        }
        __syncthreads();
        maxVal = redVal[0];

        float localSum = 0.0f;
        for (int i = tid; i < numExperts; i += blockDim.x) {
            float e = expf(rawTok[i] - maxVal);
            sig[i] = e;
            localSum += e;
        }
        localSum = mr_warp_sum(localSum);
        if (lane == 0) redVal[warp] = localSum;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nWarps) ? redVal[lane] : 0.0f;
            v = mr_warp_sum(v);
            if (lane == 0) redVal[0] = (v > 0.0f) ? v : 1.0f;
        }
        __syncthreads();
        float sumExp = redVal[0];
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
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nWarps = blockDim.x >> 5;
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
        mr_warp_argmax(bestV, bestI);
        if (lane == 0) {
            redVal[warp] = bestV;
            redIdx[warp] = bestI;
        }
        __syncthreads();

        if (warp == 0) {
            float wV = (lane < nWarps) ? redVal[lane] : -FLT_MAX;
            int wI = (lane < nWarps) ? redIdx[lane] : -1;
            mr_warp_argmax(wV, wI);
            if (lane == 0) {
                idxTok[j] = wI;
                if (wI >= 0 && wI < numExperts) {
                    sel[wI] = -FLT_MAX;
                }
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
    MANTLE_PDL_TRIGGER();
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
    if (numExperts <= 256 && k <= 16) {
        return mantle_launch_pdl(
            stream,
            dim3(static_cast<unsigned>(nTokens)),
            dim3(32),
            0,
            moe_router_warp_f32_kernel,
            raw, bias, biasLen, k, routeScale, normEps, scoreMode, numExperts, idxOut, weightsOut);
    }
    int blockSize = nextPow2(numExperts);
    if (blockSize > 1024) blockSize = 1024;
    if (blockSize < 32) blockSize = 32;
    size_t shBytes = sizeof(float) * (size_t)numExperts * 2
                   + sizeof(float) * (size_t)blockSize
                   + sizeof(int)   * (size_t)blockSize;
    return mantle_launch_pdl(
        stream,
        dim3(static_cast<unsigned>(nTokens)),
        dim3(static_cast<unsigned>(blockSize)),
        shBytes,
        moe_router_f32_kernel,
        raw, bias, biasLen, k, routeScale, normEps, scoreMode, numExperts, idxOut, weightsOut);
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

__global__ void mask_resident_weights_kernel(
    int* __restrict__ indices,
    float* __restrict__ weights,
    const unsigned char* __restrict__ residentMask,
    int numExperts,
    int totalSlots
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= totalSlots) {
        return;
    }
    int e = indices[i];
    if (e >= 0 && e < numExperts && residentMask[e] != 0) {
        return;
    }
    indices[i] = 0;
    weights[i] = 0.0f;
}

int mantleCudaMaskResidentWeights(
    int* indices,
    float* weights,
    const unsigned char* residentMask,
    int numExperts,
    int totalSlots,
    cudaStream_t stream
) {
    if (totalSlots <= 0) {
        return cudaSuccess;
    }
    if (numExperts <= 0) {
        return cudaErrorInvalidValue;
    }
    int blocks = (totalSlots + 31) / 32;
    mask_resident_weights_kernel<<<static_cast<unsigned>(blocks), 32, 0, stream>>>(
        indices, weights, residentMask, numExperts, totalSlots);
    return cudaGetLastError();
}

#define MR_GROUP_THREADS 256
#define MR_GROUP_WARPS (MR_GROUP_THREADS / 32)
#define MR_GROUP_MAX_EXPERTS 1024

// Builds the tiled expert-grouping plan on the device without host sync:
//   plan[0 .. maxTiles)                          : tileExpert (-1 for unused trailing tiles)
//   plan[maxTiles .. 2 * maxTiles)               : tileOffset
//   plan[2 * maxTiles .. 3 * maxTiles)           : tileLen
//   plan[3 * maxTiles .. 3 * maxTiles + S)       : sortedTokens (tok = slot / topK)
//   plan[3 * maxTiles + S .. 3 * maxTiles + 2*S) : sortedSlots  (slot)
// where S = nTokens * topK.
__global__ void build_expert_groups_tiled_kernel(
    const int* __restrict__ indices,
    int totalSlots,
    int topK,
    int numExperts,
    int tileM,
    int maxTiles,
    int* __restrict__ plan
) {
    extern __shared__ int groupSmem[];
    int* counts = groupSmem;
    int* rowOff = counts + numExperts;
    int* tileOff = rowOff + numExperts;
    int* warpRow = tileOff + numExperts;
    int* warpTile = warpRow + MR_GROUP_WARPS;
    int* carryRow = warpTile + MR_GROUP_WARPS;
    int* carryTile = carryRow + 1;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int e = tid; e < numExperts; e += MR_GROUP_THREADS) {
        counts[e] = 0;
    }
    __syncthreads();

    for (int slot = tid; slot < totalSlots; slot += MR_GROUP_THREADS) {
        const int eid = indices[slot];
        if (eid >= 0 && eid < numExperts) {
            atomicAdd(&counts[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        carryRow[0] = 0;
        carryTile[0] = 0;
    }
    __syncthreads();

    for (int base = 0; base < numExperts; base += MR_GROUP_THREADS) {
        const int e = base + tid;
        const int c = (e < numExperts) ? counts[e] : 0;
        const int t = (c > 0) ? ((c - 1) / tileM + 1) : 0;

        int rInc = c;
        int tInc = t;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int rPrev = __shfl_up_sync(0xffffffffu, rInc, off);
            const int tPrev = __shfl_up_sync(0xffffffffu, tInc, off);
            if (lane >= off) {
                rInc += rPrev;
                tInc += tPrev;
            }
        }

        if (lane == 31) {
            warpRow[warp] = rInc;
            warpTile[warp] = tInc;
        }
        __syncthreads();

        if (warp == 0) {
            int wr = (lane < MR_GROUP_WARPS) ? warpRow[lane] : 0;
            int wt = (lane < MR_GROUP_WARPS) ? warpTile[lane] : 0;
#pragma unroll
            for (int off = 1; off < MR_GROUP_WARPS; off <<= 1) {
                const int wrPrev = __shfl_up_sync(0xffffffffu, wr, off);
                const int wtPrev = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off) {
                    wr += wrPrev;
                    wt += wtPrev;
                }
            }
            if (lane < MR_GROUP_WARPS) {
                warpRow[lane] = wr;
                warpTile[lane] = wt;
            }
        }
        __syncthreads();

        const int blockRBase = carryRow[0];
        const int blockTBase = carryTile[0];
        const int warpRExc = (warp > 0) ? warpRow[warp - 1] : 0;
        const int warpTExc = (warp > 0) ? warpTile[warp - 1] : 0;

        if (e < numExperts) {
            rowOff[e] = blockRBase + warpRExc + (rInc - c);
            tileOff[e] = blockTBase + warpTExc + (tInc - t);
        }
        __syncthreads();

        if (tid == 0) {
            carryRow[0] = blockRBase + warpRow[MR_GROUP_WARPS - 1];
            carryTile[0] = blockTBase + warpTile[MR_GROUP_WARPS - 1];
        }
        __syncthreads();
    }

    const int totalTiles = carryTile[0];
    int* tileExpert = plan;
    int* tileOffset = plan + maxTiles;
    int* tileLen = plan + 2 * maxTiles;
    int* sortedTokens = plan + 3 * maxTiles;
    int* sortedSlots = sortedTokens + totalSlots;

    for (int e = tid; e < numExperts; e += MR_GROUP_THREADS) {
        const int c = counts[e];
        if (c > 0) {
            const int rBase = rowOff[e];
            const int tBase = tileOff[e];
            const int nTilesE = (c - 1) / tileM + 1;
            for (int k = 0; k < nTilesE; ++k) {
                const int tIdx = tBase + k;
                const int off = k * tileM;
                const int rem = c - off;
                tileExpert[tIdx] = e;
                tileOffset[tIdx] = rBase + off;
                tileLen[tIdx] = (rem < tileM) ? rem : tileM;
            }
        }
    }
    for (int t = totalTiles + tid; t < maxTiles; t += MR_GROUP_THREADS) {
        tileExpert[t] = -1;
        tileOffset[t] = 0;
        tileLen[t] = 0;
    }
    // All threads finish reading `rowOff[e]` before phase 5 increments it via atomicAdd.
    __syncthreads();

    for (int slot = tid; slot < totalSlots; slot += MR_GROUP_THREADS) {
        const int eid = indices[slot];
        if (eid >= 0 && eid < numExperts) {
            const int pos = atomicAdd(&rowOff[eid], 1);
            sortedTokens[pos] = slot / topK;
            sortedSlots[pos] = slot;
        }
    }
}

int mantleCudaBuildExpertGroupsTiled(
    const int* indices,
    int nTokens,
    int topK,
    int numExperts,
    int tileM,
    int maxTiles,
    int* plan,
    cudaStream_t stream
) {
    if (nTokens == 0) {
        return cudaSuccess;
    }
    if (nTokens < 0 || topK <= 0 || numExperts <= 0 ||
        numExperts > MR_GROUP_MAX_EXPERTS || tileM <= 0 ||
        indices == nullptr || plan == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int64_t totalSlots64 =
        static_cast<int64_t>(nTokens) * static_cast<int64_t>(topK);
    if (totalSlots64 > INT_MAX) {
        return cudaErrorInvalidValue;
    }
    const int totalSlots = static_cast<int>(totalSlots64);
    const int activeCap = (numExperts < totalSlots) ? numExperts : totalSlots;
    const int minMaxTiles = activeCap + (totalSlots - activeCap) / tileM;
    if (maxTiles < minMaxTiles) {
        return cudaErrorInvalidValue;
    }
    const size_t shInts =
        static_cast<size_t>(numExperts) * 3 + MR_GROUP_WARPS * 2 + 2;
    const size_t shBytes = shInts * sizeof(int);
    build_expert_groups_tiled_kernel<<<1, MR_GROUP_THREADS, shBytes, stream>>>(
        indices, totalSlots, topK, numExperts, tileM, maxTiles, plan);
    return cudaGetLastError();
}

} // extern "C"
