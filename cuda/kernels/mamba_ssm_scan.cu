#include <cstdint>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ float mamba_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float mamba_softplus_clamp(
    float v,
    float t_min,
    float t_max,
    float t_floor) {
    float sp;
    if (v > 20.0f) {
        sp = v;
    } else if (v < -20.0f) {
        sp = __expf(v);
    } else {
        sp = log1pf(__expf(v));
    }
    if (sp < t_min) sp = t_min;
    if (sp > t_max) sp = t_max;
    if (t_floor > 0.0f && sp < t_floor) sp = t_floor;
    return sp;
}

__device__ __forceinline__ float mamba_reduce_dstate(float partial, float* smem, int n) {
    smem[n] = partial;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (n < offset && n + offset < blockDim.x) {
            smem[n] += smem[n + offset];
        }
        __syncthreads();
    }
    float sum = 0.0f;
    if (n == 0) {
        sum = smem[0];
        int bd = blockDim.x;
        int pow2 = 1;
        while ((pow2 << 1) <= bd) pow2 <<= 1;
        if (bd != pow2) {
            for (int k = pow2; k < bd; ++k) {
                sum += smem[k];
            }
        }
    }
    return sum;
}

__global__ void mamba_conv_silu_prefill_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ conv_w,
    const float* __restrict__ bias,
    float* __restrict__ conv_state,
    float* __restrict__ xbc_out,
    float* __restrict__ z_out,
    int n_rows,
    int d_in_proj,
    int inner,
    int conv_channels,
    int klen,
    int has_bias) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t)conv_channels) {
        return;
    }
    const float* kw = conv_w + c * (size_t)klen;
    const float b = (has_bias != 0) ? bias[c] : 0.0f;
    const int hist = klen - 1;

    for (int t = 0; t < n_rows; ++t) {
        float sum = b;
        for (int k = 0; k < klen; ++k) {
            const int src_t = t - (hist - k);
            const float xv = (src_t < 0)
                ? conv_state[(size_t)(hist + src_t) * (size_t)conv_channels + c]
                : proj[(size_t)src_t * (size_t)d_in_proj + (size_t)inner + c];
            sum += kw[k] * xv;
        }
        xbc_out[(size_t)t * (size_t)conv_channels + c] = mamba_silu(sum);
        if (c < (size_t)inner) {
            z_out[(size_t)t * (size_t)inner + c] = proj[(size_t)t * (size_t)d_in_proj + c];
        }
    }

    // Shift state left by n_rows and append the newest inputs. Iterating slot
    // ascending ensures (hist + src_t = slot + n_rows > slot) is read before write.
    for (int slot = 0; slot < hist; ++slot) {
        const int src_t = n_rows - (hist - slot);
        const float xv = (src_t < 0)
            ? conv_state[(size_t)(hist + src_t) * (size_t)conv_channels + c]
            : proj[(size_t)src_t * (size_t)d_in_proj + (size_t)inner + c];
        conv_state[(size_t)slot * (size_t)conv_channels + c] = xv;
    }
}

__global__ void mamba_conv_silu_decode_batch_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ conv_w,
    const float* __restrict__ bias,
    const uint64_t* __restrict__ conv_state_ptrs,
    float* __restrict__ xbc_out,
    float* __restrict__ z_out,
    int n_seqs,
    int d_in_proj,
    int inner,
    int conv_channels,
    int klen,
    int has_bias) {
    const int r = blockIdx.y;
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_seqs || c >= (size_t)conv_channels) {
        return;
    }
    const float* row = proj + (size_t)r * (size_t)d_in_proj;
    const float* kw = conv_w + c * (size_t)klen;
    float* state = reinterpret_cast<float*>(conv_state_ptrs[r]);
    const float xc = row[(size_t)inner + c];

    float sum = (has_bias != 0) ? bias[c] : 0.0f;
    for (int k = 0; k < klen - 1; ++k) {
        sum += kw[k] * state[(size_t)k * (size_t)conv_channels + c];
    }
    sum += kw[klen - 1] * xc;

    for (int k = 0; k < klen - 2; ++k) {
        state[(size_t)k * (size_t)conv_channels + c] =
            state[(size_t)(k + 1) * (size_t)conv_channels + c];
    }
    if (klen > 1) {
        state[(size_t)(klen - 2) * (size_t)conv_channels + c] = xc;
    }

    xbc_out[(size_t)r * (size_t)conv_channels + c] = mamba_silu(sum);
    if (c < (size_t)inner) {
        z_out[(size_t)r * (size_t)inner + c] = row[c];
    }
}

__global__ void mamba_dt_extract_softplus_clamp_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ dt_bias,
    float* __restrict__ dt_out,
    int n_rows,
    int d_in_proj,
    int dt_offset,
    int head_count,
    float t_min,
    float t_max,
    float t_floor) {
    const size_t total = (size_t)n_rows * (size_t)head_count;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t t = idx / (size_t)head_count;
        const size_t h = idx % (size_t)head_count;
        const float v = proj[t * (size_t)d_in_proj + (size_t)dt_offset + h] + dt_bias[h];
        dt_out[idx] = mamba_softplus_clamp(v, t_min, t_max, t_floor);
    }
}

__global__ void mamba_ssm_scan_prefill_kernel(
    const float* __restrict__ xbc,
    const float* __restrict__ dt,
    const float* __restrict__ a_log,
    const float* __restrict__ d_vec,
    float* __restrict__ state,
    float* __restrict__ out,
    int n_rows,
    int head_count,
    int head_dim,
    int d_state,
    int groups,
    int group_size) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int n = threadIdx.x;

    const int inner = head_count * head_dim;
    const int groups_dstate = groups * d_state;
    const int conv_channels = inner + 2 * groups_dstate;
    const int group = h / group_size;
    const float a = -__expf(a_log[h]);
    const float d_val = d_vec[h];
    const size_t state_idx = ((size_t)h * (size_t)head_dim + (size_t)p) * (size_t)d_state + (size_t)n;
    const size_t hp_off = (size_t)h * (size_t)head_dim + (size_t)p;
    const size_t b_off = (size_t)inner + (size_t)group * (size_t)d_state + (size_t)n;
    const size_t c_off = (size_t)inner + (size_t)groups_dstate + (size_t)group * (size_t)d_state + (size_t)n;

    extern __shared__ float smem[];
    float s = state[state_idx];

    for (int t = 0; t < n_rows; ++t) {
        const float* row = xbc + (size_t)t * (size_t)conv_channels;
        const float dtH = dt[(size_t)t * (size_t)head_count + (size_t)h];
        const float dA = __expf(a * dtH);
        const float xhp = row[hp_off];
        const float bn = row[b_off];
        const float cn = row[c_off];

        s = s * dA + dtH * bn * xhp;
        const float sum = mamba_reduce_dstate(cn * s, smem, n);
        if (n == 0) {
            out[(size_t)t * (size_t)inner + hp_off] = sum + d_val * xhp;
        }
        __syncthreads();
    }

    state[state_idx] = s;
}

__global__ void mamba_ssm_scan_decode_batch_kernel(
    const float* __restrict__ xbc,
    const float* __restrict__ dt,
    const float* __restrict__ a_log,
    const float* __restrict__ d_vec,
    const uint64_t* __restrict__ state_ptrs,
    float* __restrict__ out,
    int n_seqs,
    int head_count,
    int head_dim,
    int d_state,
    int groups,
    int group_size) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int r = blockIdx.z;
    const int n = threadIdx.x;
    if (r >= n_seqs) {
        return;
    }

    const int inner = head_count * head_dim;
    const int groups_dstate = groups * d_state;
    const int conv_channels = inner + 2 * groups_dstate;
    const int group = h / group_size;
    const float a = -__expf(a_log[h]);
    const float dtH = dt[(size_t)r * (size_t)head_count + (size_t)h];
    const float dA = __expf(a * dtH);
    const size_t hp_off = (size_t)h * (size_t)head_dim + (size_t)p;
    const float* row = xbc + (size_t)r * (size_t)conv_channels;
    const float xhp = row[hp_off];
    const float bn = row[(size_t)inner + (size_t)group * (size_t)d_state + (size_t)n];
    const float cn = row[(size_t)inner + (size_t)groups_dstate + (size_t)group * (size_t)d_state + (size_t)n];

    float* state = reinterpret_cast<float*>(state_ptrs[r]);
    const size_t idx = hp_off * (size_t)d_state + (size_t)n;
    const float s = state[idx] * dA + dtH * bn * xhp;
    state[idx] = s;

    extern __shared__ float smem[];
    const float sum = mamba_reduce_dstate(cn * s, smem, n);
    if (n == 0) {
        out[(size_t)r * (size_t)inner + hp_off] = sum + d_vec[h] * xhp;
    }
}

} // namespace

extern "C" {

// Mamba selective SSM scan kernel.
//
// For each head h in [0, head_count), position p in [0, head_dim):
//   group  = h / group_size
//   a      = -exp(a_log[h])
//   dA     = exp(a * dt[h])
//   xhp    = x[h*head_dim + p]
//   for n in [0, d_state):
//     idx  = (h*head_dim + p) * d_state + n
//     state[idx] = state[idx] * dA + dt[h] * b[group*d_state + n] * xhp
//     sum += c[group*d_state + n] * state[idx]
//   out[h*head_dim + p] = sum + d_vec[h] * xhp
//
// Launch shape:
//   grid  = (head_count, head_dim)
//   block = d_state threads
// Each thread owns one state dimension n; the block computes sum via shared
// memory reduction and thread 0 writes the per-(h,p) output scalar.
__global__ void mamba_ssm_scan_kernel(
    const float* __restrict__ x,        // [head_count * head_dim]
    const float* __restrict__ dt,       // [head_count]
    const float* __restrict__ b,        // [groups * d_state]
    const float* __restrict__ c,        // [groups * d_state]
    const float* __restrict__ a_log,    // [head_count]
    const float* __restrict__ d_vec,    // [head_count]
    float*       __restrict__ state,    // [head_count * head_dim * d_state]
    float*       __restrict__ out,      // [head_count * head_dim]
    int head_dim,
    int d_state,
    int group_size
) {
    int h = blockIdx.x;
    int p = blockIdx.y;
    int n = threadIdx.x;

    int group = h / group_size;
    float dtH  = dt[h];
    float a    = -__expf(a_log[h]);
    float dA   = __expf(a * dtH);
    float xhp  = x[(size_t)h * head_dim + p];

    size_t idx = ((size_t)h * head_dim + p) * d_state + n;
    float bn = b[(size_t)group * d_state + n];
    float cn = c[(size_t)group * d_state + n];

    float s = state[idx] * dA + dtH * bn * xhp;
    state[idx] = s;

    extern __shared__ float smem[];
    float sum = mamba_reduce_dstate(cn * s, smem, n);
    if (n == 0) {
        out[(size_t)h * head_dim + p] = sum + d_vec[h] * xhp;
    }
}

__host__ int mantleCudaMambaSSMScan(
    const float* x,
    const float* dt,
    const float* b,
    const float* c,
    const float* a_log,
    const float* d_vec,
    float*       state,
    float*       out,
    int head_count,
    int head_dim,
    int d_state,
    int group_size,
    cudaStream_t stream
) {
    if (!x || !dt || !b || !c || !a_log || !d_vec || !state || !out) {
        return cudaErrorInvalidValue;
    }
    if (head_count <= 0 || head_dim <= 0 || d_state <= 0 || group_size <= 0) {
        return cudaErrorInvalidValue;
    }
    if (d_state > 1024) {
        // Block dim limit; dState in real Mamba configs is <= 256.
        return cudaErrorInvalidValue;
    }
    dim3 grid(head_count, head_dim, 1);
    dim3 block(d_state, 1, 1);
    size_t smem = d_state * sizeof(float);
    mamba_ssm_scan_kernel<<<grid, block, smem, stream>>>(
        x, dt, b, c, a_log, d_vec, state, out,
        head_dim, d_state, group_size);
    return cudaGetLastError();
}

__host__ int mantleCudaMambaConvSiluDtPrefill(
    const float* proj,
    const float* conv_w,
    const float* conv_bias,
    const float* dt_bias,
    float* conv_state,
    float* xbc_out,
    float* z_out,
    float* dt_out,
    int n_rows,
    int d_in_proj,
    int inner,
    int conv_channels,
    int head_count,
    int klen,
    int has_bias,
    float t_min,
    float t_max,
    float t_floor,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !dt_bias || !conv_state || !xbc_out || !z_out || !dt_out) {
        return cudaErrorInvalidValue;
    }
    if (has_bias != 0 && !conv_bias) {
        return cudaErrorInvalidValue;
    }
    if (n_rows <= 0 || inner <= 0 || conv_channels < inner || head_count <= 0 || klen <= 0 ||
        d_in_proj < inner + conv_channels + head_count) {
        return cudaErrorInvalidValue;
    }
    constexpr int kBlock = 256;
    const unsigned conv_grid = (unsigned)(((size_t)conv_channels + kBlock - 1) / kBlock);
    mamba_conv_silu_prefill_kernel<<<conv_grid, kBlock, 0, stream>>>(
        proj, conv_w, conv_bias, conv_state, xbc_out, z_out, n_rows, d_in_proj, inner,
        conv_channels, klen, has_bias);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    const size_t total_dt = (size_t)n_rows * (size_t)head_count;
    size_t dt_grid = (total_dt + kBlock - 1) / kBlock;
    if (dt_grid > 4096) dt_grid = 4096;
    mamba_dt_extract_softplus_clamp_kernel<<<(unsigned)dt_grid, kBlock, 0, stream>>>(
        proj, dt_bias, dt_out, n_rows, d_in_proj, inner + conv_channels, head_count, t_min, t_max,
        t_floor);
    return cudaGetLastError();
}

__host__ int mantleCudaMambaSSMScanPrefill(
    const float* xbc,
    const float* dt,
    const float* a_log,
    const float* d_vec,
    float* state,
    float* out,
    int n_rows,
    int head_count,
    int head_dim,
    int d_state,
    int group_size,
    cudaStream_t stream
) {
    if (!xbc || !dt || !a_log || !d_vec || !state || !out) {
        return cudaErrorInvalidValue;
    }
    if (n_rows <= 0 || head_count <= 0 || head_dim <= 0 || d_state <= 0 || group_size <= 0 ||
        (head_count % group_size) != 0 || d_state > 1024) {
        return cudaErrorInvalidValue;
    }
    const int groups = head_count / group_size;
    dim3 grid(head_count, head_dim, 1);
    dim3 block(d_state, 1, 1);
    size_t smem = (size_t)d_state * sizeof(float);
    mamba_ssm_scan_prefill_kernel<<<grid, block, smem, stream>>>(
        xbc, dt, a_log, d_vec, state, out, n_rows, head_count, head_dim, d_state, groups,
        group_size);
    return cudaGetLastError();
}

__host__ int mantleCudaMambaConvSiluDtDecodeBatch(
    const float* proj,
    const float* conv_w,
    const float* conv_bias,
    const float* dt_bias,
    const uint64_t* conv_state_ptrs,
    float* xbc_out,
    float* z_out,
    float* dt_out,
    int n_seqs,
    int d_in_proj,
    int inner,
    int conv_channels,
    int head_count,
    int klen,
    int has_bias,
    float t_min,
    float t_max,
    float t_floor,
    cudaStream_t stream
) {
    if (!proj || !conv_w || !dt_bias || !conv_state_ptrs || !xbc_out || !z_out || !dt_out) {
        return cudaErrorInvalidValue;
    }
    if (has_bias != 0 && !conv_bias) {
        return cudaErrorInvalidValue;
    }
    if (n_seqs <= 0 || inner <= 0 || conv_channels < inner || head_count <= 0 || klen <= 0 ||
        d_in_proj < inner + conv_channels + head_count) {
        return cudaErrorInvalidValue;
    }
    constexpr int kBlock = 256;
    dim3 conv_grid((unsigned)(((size_t)conv_channels + kBlock - 1) / kBlock), (unsigned)n_seqs, 1);
    mamba_conv_silu_decode_batch_kernel<<<conv_grid, kBlock, 0, stream>>>(
        proj, conv_w, conv_bias, conv_state_ptrs, xbc_out, z_out, n_seqs, d_in_proj, inner,
        conv_channels, klen, has_bias);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    const size_t total_dt = (size_t)n_seqs * (size_t)head_count;
    size_t dt_grid = (total_dt + kBlock - 1) / kBlock;
    if (dt_grid > 4096) dt_grid = 4096;
    mamba_dt_extract_softplus_clamp_kernel<<<(unsigned)dt_grid, kBlock, 0, stream>>>(
        proj, dt_bias, dt_out, n_seqs, d_in_proj, inner + conv_channels, head_count, t_min, t_max,
        t_floor);
    return cudaGetLastError();
}

__host__ int mantleCudaMambaSSMScanDecodeBatch(
    const float* xbc,
    const float* dt,
    const float* a_log,
    const float* d_vec,
    const uint64_t* state_ptrs,
    float* out,
    int n_seqs,
    int head_count,
    int head_dim,
    int d_state,
    int group_size,
    cudaStream_t stream
) {
    if (!xbc || !dt || !a_log || !d_vec || !state_ptrs || !out) {
        return cudaErrorInvalidValue;
    }
    if (n_seqs <= 0 || head_count <= 0 || head_dim <= 0 || d_state <= 0 || group_size <= 0 ||
        (head_count % group_size) != 0 || d_state > 1024) {
        return cudaErrorInvalidValue;
    }
    const int groups = head_count / group_size;
    dim3 grid(head_count, head_dim, n_seqs);
    dim3 block(d_state, 1, 1);
    size_t smem = (size_t)d_state * sizeof(float);
    mamba_ssm_scan_decode_batch_kernel<<<grid, block, smem, stream>>>(
        xbc, dt, a_log, d_vec, state_ptrs, out, n_seqs, head_count, head_dim, d_state, groups,
        group_size);
    return cudaGetLastError();
}

} // extern "C"
