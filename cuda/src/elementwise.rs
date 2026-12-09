//! Normalisation and elementwise kernels.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim};

fn same_len(
    operation: &'static str,
    buffers: &[(&DeviceBuffer, &'static str)],
    expected: usize,
) -> Result<(), CudaError> {
    for (buffer, name) in buffers {
        if buffer.len != expected {
            return Err(CudaError::invalid(
                operation,
                format!("{name} has {} elements, expected {expected}", buffer.len),
            ));
        }
    }
    Ok(())
}

/// Batched RMSNorm, one block per head.
///
/// `out`, `x` and `weight` hold `n_heads * head_dim` `f32` elements.
pub fn rmsnorm_batched(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormBatchedF32";
    let total = head_dim
        .checked_mul(n_heads)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads overflows usize"))?;
    same_len(OP, &[(out, "out"), (x, "x"), (weight, "weight")], total)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_heads_cuda = dim(OP, "n_heads", n_heads)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: all three buffers hold `total` f32 elements, the dimension ints
    // match them, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaRMSNormBatchedF32(
                out_ptr,
                x_ptr,
                weight_ptr,
                eps,
                head_dim_cuda,
                n_heads_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// RMSNorm over `rows` consecutive vectors of `width`, one block per row.
///
/// The same launch as [`rmsnorm_batched`], but every row shares one weight
/// vector of `width` elements (the kernel reads a `width`-sized prefix), so a
/// `[n, hidden]` activation does not need `n` copies of its norm weight.
/// `out` and `x` must hold at least `rows * width` elements and `weight` at
/// least `width`.
pub fn rmsnorm_rows(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    width: usize,
    rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormBatchedF32";
    let total = width
        .checked_mul(rows)
        .ok_or_else(|| CudaError::invalid(OP, "width * rows overflows usize"))?;
    out.require_len(total, OP)?;
    x.require_len(total, OP)?;
    weight.require_len(width, OP)?;
    let width_cuda = dim(OP, "width", width)?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: out and x hold at least width*rows f32 elements, weight holds at
    // least width, the dimension ints match them, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaRMSNormBatchedF32(
                out_ptr,
                x_ptr,
                weight_ptr,
                eps,
                width_cuda,
                rows_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused RMSNorm plus residual add: `out[i] += x[i] * scale * weight[i]`.
///
/// Bit-identical to RMSNorm into a temporary followed by `add_vectors`.
pub fn rmsnorm_residual(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormResidualF32";
    let n = x.len;
    same_len(OP, &[(out, "out"), (weight, "weight")], n)?;
    let n_cuda = dim(OP, "n", n)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: all buffers hold `n` f32 elements and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaRMSNormResidualF32(out_ptr, x_ptr, weight_ptr, eps, n_cuda, cuda.stream)
        },
        OP,
    )
}

/// Batched RMSNorm over Q and K tensors in one launch, using a prefix of each
/// activation buffer and a single `head_dim`-wide weight vector per side.
pub fn rmsnorm_rows_pair(
    cuda: &Cuda,
    out_q: &mut DeviceBuffer,
    x_q: &DeviceBuffer,
    w_q: &DeviceBuffer,
    out_k: &mut DeviceBuffer,
    x_k: &DeviceBuffer,
    w_k: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads_q: usize,
    n_heads_k: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormBatchedPairF32";
    let total_q = head_dim
        .checked_mul(n_heads_q)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads_q overflows usize"))?;
    let total_k = head_dim
        .checked_mul(n_heads_k)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads_k overflows usize"))?;
    out_q.require_len(total_q, OP)?;
    x_q.require_len(total_q, OP)?;
    w_q.require_len(head_dim, OP)?;
    out_k.require_len(total_k, OP)?;
    x_k.require_len(total_k, OP)?;
    w_k.require_len(head_dim, OP)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_heads_q_cuda = dim(OP, "n_heads_q", n_heads_q)?;
    let n_heads_k_cuda = dim(OP, "n_heads_k", n_heads_k)?;
    let out_q_ptr = out_q.f32_ptr(OP)?;
    let x_q_ptr = x_q.f32_const(OP)?;
    let w_q_ptr = w_q.f32_const(OP)?;
    let out_k_ptr = out_k.f32_ptr(OP)?;
    let x_k_ptr = x_k.f32_const(OP)?;
    let w_k_ptr = w_k.f32_const(OP)?;
    // SAFETY: Q/K activation buffers cover their head-major f32 lengths, each
    // weight covers `head_dim`, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaRMSNormBatchedPairF32(
                out_q_ptr,
                x_q_ptr,
                w_q_ptr,
                out_k_ptr,
                x_k_ptr,
                w_k_ptr,
                eps,
                head_dim_cuda,
                n_heads_q_cuda,
                n_heads_k_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched RMSNorm over Q and K tensors in one launch.
///
/// `x_q`/`w_q` hold `n_heads_q * head_dim`, `x_k`/`w_k` hold
/// `n_heads_k * head_dim`.
pub fn rmsnorm_batched_pair(
    cuda: &Cuda,
    out_q: &mut DeviceBuffer,
    x_q: &DeviceBuffer,
    w_q: &DeviceBuffer,
    out_k: &mut DeviceBuffer,
    x_k: &DeviceBuffer,
    w_k: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads_q: usize,
    n_heads_k: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormBatchedPairF32";
    let total_q = head_dim
        .checked_mul(n_heads_q)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads_q overflows usize"))?;
    let total_k = head_dim
        .checked_mul(n_heads_k)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads_k overflows usize"))?;
    same_len(OP, &[(out_q, "out_q"), (x_q, "x_q"), (w_q, "w_q")], total_q)?;
    same_len(OP, &[(out_k, "out_k"), (x_k, "x_k"), (w_k, "w_k")], total_k)?;
    rmsnorm_rows_pair(
        cuda, out_q, x_q, w_q, out_k, x_k, w_k, eps, head_dim, n_heads_q, n_heads_k,
    )
}

fn launch_rmsnorm_gated(
    op: &'static str,
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    y: &DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
    norm_before_gate: bool,
    sigmoid_gate: bool,
) -> Result<(), CudaError> {
    let head_cuda = dim(op, "head_dim", head_dim)?;
    let heads_cuda = dim(op, "n_heads", n_heads)?;
    let out_ptr = out.f32_ptr(op)?;
    let y_ptr = y.f32_const(op)?;
    let z_ptr = z.f32_const(op)?;
    let weight_ptr = weight.f32_const(op)?;
    // SAFETY: callers verified out/y/z cover n_heads*head_dim and weight
    // covers head_dim f32 elements on a live stream.
    check(
        unsafe {
            ffi::mantleCudaRMSNormGatedHeadsF32(
                out_ptr,
                y_ptr,
                z_ptr,
                weight_ptr,
                eps,
                head_cuda,
                heads_cuda,
                i32::from(norm_before_gate),
                i32::from(sigmoid_gate),
                cuda.stream,
            )
        },
        op,
    )
}

/// Fused RMSNorm with a SiLU or sigmoid gate.
///
/// `norm_before_gate` selects `rmsnorm(y) * gate(z)` when true, or
/// `rmsnorm(y * gate(z))` when false. All buffers hold `n` f32 elements.
pub fn rmsnorm_gated(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    y: &DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    norm_before_gate: bool,
    sigmoid_gate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormGatedF32";
    let n = y.len;
    same_len(OP, &[(out, "out"), (z, "z"), (weight, "weight")], n)?;
    launch_rmsnorm_gated(
        OP,
        cuda,
        out,
        y,
        z,
        weight,
        eps,
        n,
        1,
        norm_before_gate,
        sigmoid_gate,
    )
}

/// Per-head fused RMSNorm with a SiLU or sigmoid gate over `n_heads` heads of
/// `head_dim`.
///
/// `out`, `y`, and `z` hold at least `n_heads * head_dim` f32 elements, and
/// `weight` holds at least `head_dim` f32 elements shared across heads.
pub fn rmsnorm_gated_heads(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    y: &DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
    norm_before_gate: bool,
    sigmoid_gate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormGatedHeadsF32";
    let total = head_dim
        .checked_mul(n_heads)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads overflows"))?;
    out.require_len(total, OP)?;
    y.require_len(total, OP)?;
    z.require_len(total, OP)?;
    weight.require_len(head_dim, OP)?;
    launch_rmsnorm_gated(
        OP,
        cuda,
        out,
        y,
        z,
        weight,
        eps,
        head_dim,
        n_heads,
        norm_before_gate,
        sigmoid_gate,
    )
}

/// `data[i] = bf16_round(data[i] * scale)` in place for the first `n` elements.
pub fn scale_round_bf16_n(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    scale: f32,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaScaleRoundBF16InPlaceF32";
    data.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let data_ptr = data.f32_ptr(OP)?;
    // SAFETY: `data` holds at least `n` f32 elements and is mutated in place on
    // a live stream; `&mut` gives exclusive access.
    check(
        unsafe { ffi::mantleCudaScaleRoundBF16InPlaceF32(data_ptr, scale, n_cuda, cuda.stream) },
        OP,
    )
}

/// `data[i] = bf16_round(data[i] * scale)` in place.
pub fn scale_round_bf16(cuda: &Cuda, data: &mut DeviceBuffer, scale: f32) -> Result<(), CudaError> {
    scale_round_bf16_n(cuda, data, scale, data.len)
}

/// `dst[r * width + w] = src[r * src_stride + src_offset + w]` for `rows` rows:
/// one column band of a row-major matrix, packed.
pub fn copy_strided_rows(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    rows: usize,
    width: usize,
    src_stride: usize,
    src_offset: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCopyStridedRowsF32";
    let packed = rows
        .checked_mul(width)
        .ok_or_else(|| CudaError::invalid(OP, "rows * width overflows usize"))?;
    let last_end = rows
        .checked_sub(1)
        .and_then(|last| last.checked_mul(src_stride))
        .and_then(|start| start.checked_add(src_offset))
        .and_then(|start| start.checked_add(width))
        .ok_or_else(|| CudaError::invalid(OP, "source extent overflows usize"))?;
    if src_offset + width > src_stride {
        return Err(CudaError::invalid(
            OP,
            "band does not fit inside a source row",
        ));
    }
    dst.require_len(packed, OP)?;
    src.require_len(last_end, OP)?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let width_cuda = dim(OP, "width", width)?;
    let stride_cuda =
        i64::try_from(src_stride).map_err(|_| CudaError::invalid(OP, "src_stride exceeds i64"))?;
    let offset_cuda =
        i64::try_from(src_offset).map_err(|_| CudaError::invalid(OP, "src_offset exceeds i64"))?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: dst holds rows*width elements, src covers the last row's band
    // (checked above), and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaCopyStridedRowsF32(
                dst_ptr,
                src_ptr,
                rows_cuda,
                width_cuda,
                stride_cuda,
                offset_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `x[i] = x[i] / (1 + exp(-x[i]))` in place for the first `n` elements.
pub fn silu_f32_in_place_n(cuda: &Cuda, x: &mut DeviceBuffer, n: usize) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSiluF32InPlace";
    x.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let x_ptr = x.f32_ptr(OP)?;
    // SAFETY: `x` holds at least `n` f32 elements and is mutated in place on
    // a live stream; `&mut` gives exclusive access.
    check(
        unsafe { ffi::mantleCudaSiluF32InPlace(x_ptr, n_cuda, cuda.stream) },
        OP,
    )
}

/// `x[i] = x[i] / (1 + exp(-x[i]))` in place.
pub fn silu_f32_in_place(cuda: &Cuda, x: &mut DeviceBuffer) -> Result<(), CudaError> {
    silu_f32_in_place_n(cuda, x, x.len)
}

/// `out[i] = silu(gate[i]) * up[i]` for the first `n` elements.
pub fn silu_mul_n(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSiluMulF32";
    out.require_len(n, OP)?;
    gate.require_len(n, OP)?;
    up.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let out_ptr = out.f32_ptr(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    let up_ptr = up.f32_const(OP)?;
    // SAFETY: all three buffers hold at least `n` f32 elements and the stream
    // is live.
    check(
        unsafe { ffi::mantleCudaSiluMulF32(gate_ptr, up_ptr, out_ptr, n_cuda, cuda.stream) },
        OP,
    )
}

/// `out[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSiluMulF32";
    let n = gate.len;
    same_len(OP, &[(out, "out"), (up, "up")], n)?;
    silu_mul_n(cuda, out, gate, up, n)
}

/// `out[i] = gelu(gate[i]) * up[i]` (tanh approximation) for the first `n`
/// elements.
pub fn gelu_mul_n(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGeluMulF32";
    out.require_len(n, OP)?;
    gate.require_len(n, OP)?;
    up.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let out_ptr = out.f32_ptr(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    let up_ptr = up.f32_const(OP)?;
    // SAFETY: all three buffers hold at least `n` f32 elements and the stream
    // is live.
    check(
        unsafe { ffi::mantleCudaGeluMulF32(gate_ptr, up_ptr, out_ptr, n_cuda, cuda.stream) },
        OP,
    )
}

/// `out[i] = gelu(gate[i]) * up[i]` (the tanh approximation used by the kernel).
pub fn gelu_mul(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGeluMulF32";
    let n = gate.len;
    same_len(OP, &[(out, "out"), (up, "up")], n)?;
    gelu_mul_n(cuda, out, gate, up, n)
}

/// `x[i] *= scale` in place for the first `n` elements.
pub fn scale_f32_in_place_n(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    scale: f32,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaScaleF32InPlace";
    x.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let x_ptr = x.f32_ptr(OP)?;
    // SAFETY: `x` holds at least `n` f32 elements and is mutated in place on a
    // live stream; `&mut` gives exclusive access.
    check(
        unsafe { ffi::mantleCudaScaleF32InPlace(x_ptr, n_cuda, scale, cuda.stream) },
        OP,
    )
}

/// `x[i] *= scale` in place.
pub fn scale_f32_in_place(cuda: &Cuda, x: &mut DeviceBuffer, scale: f32) -> Result<(), CudaError> {
    scale_f32_in_place_n(cuda, x, scale, x.len)
}

/// `dst[i] += src[i] * scale`.
pub fn scale_add(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    scale: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaScaleAddF32";
    let n = dst.len;
    same_len(OP, &[(src, "src")], n)?;
    let n_cuda = dim(OP, "n", n)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: both buffers hold `n` f32 elements and the stream is live.
    check(
        unsafe { ffi::mantleCudaScaleAddF32(dst_ptr, src_ptr, scale, n_cuda, cuda.stream) },
        OP,
    )
}

/// Transposes a contiguous `[d0, d1, d2]` tensor into `[d1, d0, d2]`.
pub fn transpose_3d(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    d0: usize,
    d1: usize,
    d2: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaTranspose3DF32";
    let total = d0
        .checked_mul(d1)
        .and_then(|value| value.checked_mul(d2))
        .ok_or_else(|| CudaError::invalid(OP, "d0 * d1 * d2 overflows usize"))?;
    same_len(OP, &[(dst, "dst"), (src, "src")], total)?;
    let d0_cuda = dim(OP, "d0", d0)?;
    let d1_cuda = dim(OP, "d1", d1)?;
    let d2_cuda = dim(OP, "d2", d2)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: both buffers hold d0*d1*d2 f32 elements and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaTranspose3DF32(dst_ptr, src_ptr, d0_cuda, d1_cuda, d2_cuda, cuda.stream)
        },
        OP,
    )
}

/// Scales attention output rows by `sigmoid(gate)`.
///
/// With `per_head`, `gate` holds `n_rows * n_head` values and each head's gate
/// scales `head_dim` elements; otherwise it holds `n_rows * q_dim` values, one
/// per element.
#[allow(clippy::too_many_arguments)]
pub fn attn_gate_scale(
    cuda: &Cuda,
    attn: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    n_rows: usize,
    q_dim: usize,
    n_head: usize,
    head_dim: usize,
    per_head: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttnGateScaleF32";
    let total = n_rows
        .checked_mul(q_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * q_dim overflows usize"))?;
    attn.require_len(total, OP)?;
    let gate_len = if per_head {
        n_rows
            .checked_mul(n_head)
            .ok_or_else(|| CudaError::invalid(OP, "n_rows * n_head overflows usize"))?
    } else {
        total
    };
    gate.require_len(gate_len, OP)?;
    if per_head && head_dim == 0 {
        return Err(CudaError::invalid(OP, "head_dim must be greater than zero"));
    }
    let n_rows_cuda = dim(OP, "n_rows", n_rows)?;
    let q_dim_cuda = dim(OP, "q_dim", q_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let attn_ptr = attn.f32_ptr(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    // SAFETY: `attn` covers n_rows*q_dim f32 elements and `gate` covers the
    // per-head or per-element length checked above; the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAttnGateScaleF32(
                attn_ptr,
                gate_ptr,
                n_rows_cuda,
                q_dim_cuda,
                n_head_cuda,
                head_dim_cuda,
                i32::from(per_head),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Converts `n` `f32` elements to `f16` raw bits.
pub fn convert_f32_to_f16(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    input: &DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaConvertF32ToF16";
    let n = input.len;
    if out.len != n || out.dtype() != DType::F16 {
        return Err(CudaError::invalid(
            OP,
            format!(
                "out must be {n} f16 elements, got {} {:?}",
                out.len,
                out.dtype()
            ),
        ));
    }
    let n_cuda = dim(OP, "n", n)?;
    let out_ptr: *mut u16 = out.typed_ptr(DType::F16, OP)?.cast();
    let input_ptr = input.f32_const(OP)?;
    // SAFETY: `input` holds `n` f32 elements, `out` holds `n` u16 elements of
    // f16 storage, and the stream is live.
    check(
        unsafe { ffi::mantleCudaConvertF32ToF16(input_ptr, out_ptr, n_cuda, cuda.stream) },
        OP,
    )
}

/// Converts the first `n` `f32` elements of `input` to `bf16` raw bits in `out`.
pub fn convert_f32_to_bf16_n(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    input: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaConvertF32ToBF16";
    if out.dtype() != DType::BF16 {
        return Err(CudaError::invalid(
            OP,
            format!("out must be BF16, got {:?}", out.dtype()),
        ));
    }
    input.require_len(n, OP)?;
    out.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let out_ptr: *mut u16 = out.typed_ptr(DType::BF16, OP)?.cast();
    let input_ptr = input.f32_const(OP)?;
    // SAFETY: `input` holds at least `n` f32 elements, `out` holds at least
    // `n` u16 elements of bf16 storage, and the stream is live.
    check(
        unsafe { ffi::mantleCudaConvertF32ToBF16(input_ptr, out_ptr, n_cuda, cuda.stream) },
        OP,
    )
}

/// Converts `n` `f32` elements to `bf16` raw bits.
pub fn convert_f32_to_bf16(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    input: &DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaConvertF32ToBF16";
    let n = input.len;
    if out.len != n || out.dtype() != DType::BF16 {
        return Err(CudaError::invalid(
            OP,
            format!(
                "out must be {n} bf16 elements, got {} {:?}",
                out.len,
                out.dtype()
            ),
        ));
    }
    convert_f32_to_bf16_n(cuda, out, input, n)
}

/// In-place row-wise softmax over a `[rows, cols]` `f32` matrix.
///
/// Accepts any positive `cols`. Rows whose start is not 16-byte aligned (which
/// happens when `cols` is not a multiple of four) use scalar loads; aligned
/// rows keep the vector path.
pub fn softmax_rows(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSoftmaxRowsF32";
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows usize"))?;
    data.require_len(total, OP)?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let data_ptr = data.f32_ptr(OP)?;
    // SAFETY: `data` covers rows*cols f32 elements and is mutated in place on
    // a live stream; `&mut` gives exclusive access.
    check(
        unsafe { ffi::mantleCudaSoftmaxRowsF32(data_ptr, rows_cuda, cols_cuda, cuda.stream) },
        OP,
    )
}

/// In-place logit softcap: `data[i] = tanh(data[i] / softcap) * softcap`.
///
/// A non-positive `softcap` is a no-op.
pub fn logit_softcap(cuda: &Cuda, data: &mut DeviceBuffer, softcap: f32) -> Result<(), CudaError> {
    logit_softcap_n(cuda, data, softcap, data.len)
}

/// Applies `softcap * tanh(x / softcap)` to the first `n` floats of `data`.
pub fn logit_softcap_n(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    softcap: f32,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLogitSoftcapF32";
    if softcap <= 0.0 || n == 0 {
        return Ok(());
    }
    crate::attn::require_f32(OP, data, n, "data")?;
    let n_cuda = dim(OP, "n", n)?;
    let data_ptr = data.f32_ptr(OP)?;
    // SAFETY: `data` holds at least `n` f32 elements and is mutated in place on
    // a live stream; `&mut` gives exclusive access.
    check(
        unsafe { ffi::mantleCudaLogitSoftcapF32(data_ptr, softcap, n_cuda, cuda.stream) },
        OP,
    )
}

/// Writes the index of the largest element of `x[..n]` into `out_idx[0]`.
///
/// Ties keep the lower index, matching the kernel's strict `>` comparison.
pub fn argmax_into_n(
    cuda: &Cuda,
    x: &DeviceBuffer,
    n: usize,
    out_idx: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaArgMaxF32";
    if out_idx.len < 1 || out_idx.dtype() != DType::I32 {
        return Err(CudaError::invalid(
            OP,
            "out_idx must hold at least one i32 element",
        ));
    }
    x.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let x_ptr = x.f32_const(OP)?;
    let out_ptr = out_idx.i32_ptr(OP)?;
    // SAFETY: `x` holds at least `n` f32 elements, `out_idx` holds at least one
    // i32, and the stream is live.
    check(
        unsafe { ffi::mantleCudaArgMaxF32(x_ptr, n_cuda, out_ptr, cuda.stream) },
        OP,
    )
}

/// Writes the index of the largest element of `x` into `out_idx[0]`.
///
/// Ties keep the lower index, matching the kernel's strict `>` comparison.
pub fn argmax_into(
    cuda: &Cuda,
    x: &DeviceBuffer,
    out_idx: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    argmax_into_n(cuda, x, x.len, out_idx)
}

/// Block-attention residual over `[stack; cur]` for `n_tokens` positions.
///
/// `stack` holds `rows - 1` boundary states of `[n_tokens, hidden]` with stride
/// `stack_row_stride` elements between rows (unused when `rows == 1`).
/// `cur` holds `[n_tokens, hidden]`, `queries` holds `[n_queries, hidden]`,
/// and `outs` receives `[n_queries, n_tokens, hidden]` with `out_query_stride`
/// elements between query outputs.
pub fn block_residual_multi(
    cuda: &Cuda,
    stack: Option<&DeviceBuffer>,
    cur: &DeviceBuffer,
    queries: &DeviceBuffer,
    outs: &mut DeviceBuffer,
    eps: f32,
    rows: usize,
    n_queries: usize,
    n_tokens: usize,
    hidden: usize,
    stack_row_stride: usize,
    out_query_stride: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaBlockResidualMultiF32";
    if rows == 0 || rows > 16 {
        return Err(CudaError::invalid(
            OP,
            format!("rows {rows} must be in 1..=16"),
        ));
    }
    if n_queries == 0 || n_queries > 4 {
        return Err(CudaError::invalid(
            OP,
            format!("n_queries {n_queries} must be in 1..=4"),
        ));
    }
    let tok_elems = n_tokens
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_tokens * hidden overflows"))?;
    cur.require_len(tok_elems, OP)?;
    queries.require_len(n_queries * hidden, OP)?;
    let min_out = (n_queries - 1) * out_query_stride + tok_elems;
    outs.require_len(min_out, OP)?;
    if out_query_stride < tok_elems {
        return Err(CudaError::invalid(
            OP,
            "out_query_stride < n_tokens * hidden",
        ));
    }

    let stack_ptr = if rows > 1 {
        let s = stack.ok_or_else(|| CudaError::invalid(OP, "missing stack buffer"))?;
        if stack_row_stride < tok_elems {
            return Err(CudaError::invalid(
                OP,
                "stack_row_stride < n_tokens * hidden",
            ));
        }
        s.require_len((rows - 2) * stack_row_stride + tok_elems, OP)?;
        s.f32_const(OP)?
    } else {
        std::ptr::null()
    };

    let rows_c = dim(OP, "rows", rows)?;
    let n_queries_c = dim(OP, "n_queries", n_queries)?;
    let n_tokens_c = dim(OP, "n_tokens", n_tokens)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let cur_ptr = cur.f32_const(OP)?;
    let q_ptr = queries.f32_const(OP)?;
    let out_ptr = outs.f32_ptr(OP)?;

    // SAFETY: all buffer lengths and strides are validated above.
    check(
        unsafe {
            ffi::mantleCudaBlockResidualMultiF32(
                stack_ptr,
                cur_ptr,
                q_ptr,
                out_ptr,
                eps,
                rows_c,
                n_queries_c,
                n_tokens_c,
                hidden_c,
                stack_row_stride as i64,
                out_query_stride as i64,
                cuda.stream,
            )
        },
        OP,
    )
}

fn launch_l2_clip(
    cuda: &Cuda,
    dst_ptr: *mut f32,
    src_ptr: *const f32,
    scale: Option<&DeviceBuffer>,
    head_dim: usize,
    heads_per_token: usize,
    total_heads: usize,
    threshold: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaL2ClipHeadwiseF32";
    let scale_ptr = match scale {
        Some(s) => {
            s.require_len(heads_per_token * head_dim, OP)?;
            s.f32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let heads_pt_c = dim(OP, "heads_per_token", heads_per_token)?;
    let total_heads_c = dim(OP, "total_heads", total_heads)?;
    // SAFETY: caller validated dst/src lengths; scale validated above.
    check(
        unsafe {
            ffi::mantleCudaL2ClipHeadwiseF32(
                dst_ptr,
                src_ptr,
                scale_ptr,
                head_dim_c,
                heads_pt_c,
                total_heads_c,
                threshold,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Per-head L2 clip: `dst = clip(src * scale?, threshold)` over `total_heads`
/// contiguous chunks of `head_dim`.
pub fn l2_clip_headwise(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    scale: Option<&DeviceBuffer>,
    head_dim: usize,
    heads_per_token: usize,
    total_heads: usize,
    threshold: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaL2ClipHeadwiseF32";
    let total = total_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "total_heads * head_dim overflows"))?;
    src.require_len(total, OP)?;
    dst.require_len(total, OP)?;
    launch_l2_clip(
        cuda,
        dst.f32_ptr(OP)?,
        src.f32_const(OP)?,
        scale,
        head_dim,
        heads_per_token,
        total_heads,
        threshold,
    )
}

/// In-place per-head L2 clip: `data = clip(data * scale?, threshold)`.
pub fn l2_clip_headwise_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    scale: Option<&DeviceBuffer>,
    head_dim: usize,
    heads_per_token: usize,
    total_heads: usize,
    threshold: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaL2ClipHeadwiseF32";
    let total = total_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "total_heads * head_dim overflows"))?;
    data.require_len(total, OP)?;
    let ptr = data.f32_ptr(OP)?;
    launch_l2_clip(
        cuda,
        ptr,
        ptr as *const f32,
        scale,
        head_dim,
        heads_per_token,
        total_heads,
        threshold,
    )
}

fn launch_log_scale(
    cuda: &Cuda,
    dst_ptr: *mut f32,
    src_ptr: *const f32,
    width: usize,
    n_tokens: usize,
    start_pos: usize,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLogScalePositionsF32";
    let width_c = dim(OP, "width", width)?;
    let n_tokens_c = dim(OP, "n_tokens", n_tokens)?;
    let start_pos_c = crate::count(OP, "start_pos", start_pos)?;
    let floor_c = dim(OP, "floor", floor)?;
    // SAFETY: caller validated dst/src lengths.
    check(
        unsafe {
            ffi::mantleCudaLogScalePositionsF32(
                dst_ptr,
                src_ptr,
                width_c,
                n_tokens_c,
                start_pos_c,
                alpha,
                floor_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Per-position log scaling: `dst[t] = src[t] * (1 + alpha * ln(max((pos + 1) / floor, 1)))`.
pub fn log_scale_positions(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    width: usize,
    n_tokens: usize,
    start_pos: usize,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLogScalePositionsF32";
    let total = width
        .checked_mul(n_tokens)
        .ok_or_else(|| CudaError::invalid(OP, "width * n_tokens overflows"))?;
    src.require_len(total, OP)?;
    dst.require_len(total, OP)?;
    launch_log_scale(
        cuda,
        dst.f32_ptr(OP)?,
        src.f32_const(OP)?,
        width,
        n_tokens,
        start_pos,
        alpha,
        floor,
    )
}

/// In-place per-position log scaling.
pub fn log_scale_positions_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    width: usize,
    n_tokens: usize,
    start_pos: usize,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLogScalePositionsF32";
    let total = width
        .checked_mul(n_tokens)
        .ok_or_else(|| CudaError::invalid(OP, "width * n_tokens overflows"))?;
    data.require_len(total, OP)?;
    let ptr = data.f32_ptr(OP)?;
    launch_log_scale(
        cuda,
        ptr,
        ptr as *const f32,
        width,
        n_tokens,
        start_pos,
        alpha,
        floor,
    )
}

/// Unweighted per-head RMSNorm: `dst[h] = src[h] * rsqrt(mean(src[h]^2) + eps)`.
pub fn rms0_headwise(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMS0HeadwiseF32";
    let total = head_dim
        .checked_mul(n_heads)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads overflows"))?;
    src.require_len(total, OP)?;
    dst.require_len(total, OP)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let n_heads_c = dim(OP, "n_heads", n_heads)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: buffer sizes are validated above.
    check(
        unsafe {
            ffi::mantleCudaRMS0HeadwiseF32(
                dst_ptr,
                src_ptr,
                eps,
                head_dim_c,
                n_heads_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// In-place unweighted per-head RMSNorm.
pub fn rms0_headwise_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMS0HeadwiseF32";
    let total = head_dim
        .checked_mul(n_heads)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads overflows"))?;
    data.require_len(total, OP)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let n_heads_c = dim(OP, "n_heads", n_heads)?;
    let ptr = data.f32_ptr(OP)?;
    // SAFETY: kernel is safe in-place and `data` covers `total` f32 elements.
    check(
        unsafe {
            ffi::mantleCudaRMS0HeadwiseF32(
                ptr,
                ptr as *const f32,
                eps,
                head_dim_c,
                n_heads_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Computes `dst[t, 0..hidden] = rms0(a[t])` and
/// `dst[t, hidden..2*hidden] = rms0(b[b_offset + t*hidden])` in one launch.
pub fn rms0_concat_pair(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    b_offset: usize,
    eps: f32,
    hidden: usize,
    n_tokens: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMS0ConcatPairF32";
    let tok_elems = n_tokens
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_tokens * hidden overflows"))?;
    let dst_elems = tok_elems
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(OP, "2 * n_tokens * hidden overflows"))?;
    let b_end = b_offset
        .checked_add(tok_elems)
        .ok_or_else(|| CudaError::invalid(OP, "b_offset + n_tokens * hidden overflows"))?;
    dst.require_len(dst_elems, OP)?;
    a.require_len(tok_elems, OP)?;
    b.require_len(b_end, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let n_tokens_c = dim(OP, "n_tokens", n_tokens)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let a_ptr = a.f32_const(OP)?;
    let b_ptr = b.f32_const(OP)?;
    // SAFETY: all buffer ranges are validated above.
    check(
        unsafe {
            ffi::mantleCudaRMS0ConcatPairF32(
                dst_ptr,
                a_ptr,
                b_ptr,
                b_offset as i64,
                eps,
                hidden_c,
                n_tokens_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `dst[i] = (1 - tanh(forget[i])) * hidden[i] + tanh(gain[i]) * message[i]`.
pub fn tanh_gated_blend(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    hidden: &DeviceBuffer,
    message: &DeviceBuffer,
    forget: &DeviceBuffer,
    gain: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaTanhGatedBlendF32";
    dst.require_len(n, OP)?;
    hidden.require_len(n, OP)?;
    message.require_len(n, OP)?;
    forget.require_len(n, OP)?;
    gain.require_len(n, OP)?;
    let n_c = dim(OP, "n", n)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let hidden_ptr = hidden.f32_const(OP)?;
    let message_ptr = message.f32_const(OP)?;
    let forget_ptr = forget.f32_const(OP)?;
    let gain_ptr = gain.f32_const(OP)?;
    // SAFETY: buffer sizes are validated above.
    check(
        unsafe {
            ffi::mantleCudaTanhGatedBlendF32(
                dst_ptr,
                hidden_ptr,
                message_ptr,
                0,
                forget_ptr,
                gain_ptr,
                n_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// In-place `hidden[i] = (1 - tanh(forget[i])) * hidden[i] + tanh(gain[i]) * message[message_offset + i]`.
pub fn tanh_gated_blend_in_place(
    cuda: &Cuda,
    hidden: &mut DeviceBuffer,
    message: &DeviceBuffer,
    message_offset: usize,
    forget: &DeviceBuffer,
    gain: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaTanhGatedBlendF32";
    let msg_end = message_offset
        .checked_add(n)
        .ok_or_else(|| CudaError::invalid(OP, "message_offset + n overflows"))?;
    hidden.require_len(n, OP)?;
    message.require_len(msg_end, OP)?;
    forget.require_len(n, OP)?;
    gain.require_len(n, OP)?;
    let n_c = dim(OP, "n", n)?;
    let ptr = hidden.f32_ptr(OP)?;
    let message_ptr = message.f32_const(OP)?;
    let forget_ptr = forget.f32_const(OP)?;
    let gain_ptr = gain.f32_const(OP)?;
    // SAFETY: kernel is safe in-place and all ranges are validated above.
    check(
        unsafe {
            ffi::mantleCudaTanhGatedBlendF32(
                ptr,
                ptr as *const f32,
                message_ptr,
                message_offset as i64,
                forget_ptr,
                gain_ptr,
                n_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `dst[i] *= sigmoid(gate[i])`.
pub fn mul_sigmoid(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMulSigmoidF32";
    dst.require_len(n, OP)?;
    gate.require_len(n, OP)?;
    let n_c = dim(OP, "n", n)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    // SAFETY: buffer sizes are validated above.
    check(
        unsafe { ffi::mantleCudaMulSigmoidF32(dst_ptr, gate_ptr, n_c, cuda.stream) },
        OP,
    )
}
