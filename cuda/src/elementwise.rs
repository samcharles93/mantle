//! Normalisation and elementwise kernels.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::fused::{QuantTarget, quant_target_ptrs};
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
    out: Option<&mut DeviceBuffer>,
    y: &DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
    norm_before_gate: bool,
    sigmoid_gate: bool,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    if quant.is_some() && n_heads > 1 && !head_dim.is_multiple_of(32) {
        return Err(CudaError::invalid(
            op,
            format!("multi-head quant requires head_dim divisible by 32, got {head_dim}"),
        ));
    }
    if out.is_none() && !norm_before_gate {
        return Err(CudaError::invalid(
            op,
            "norm_before_gate=false requires a non-null out buffer",
        ));
    }
    let total = head_dim
        .checked_mul(n_heads)
        .ok_or_else(|| CudaError::invalid(op, "head_dim * n_heads overflows"))?;
    let has_quant = quant.is_some();
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(op, quant, Some(total))?;
    let head_cuda = dim(op, "head_dim", head_dim)?;
    let heads_cuda = dim(op, "n_heads", n_heads)?;
    let out_ptr = match out {
        Some(buf) => buf.f32_ptr(op)?,
        None => {
            if !has_quant {
                return Err(CudaError::invalid(
                    op,
                    "either out or quant target must be provided",
                ));
            }
            std::ptr::null_mut()
        }
    };
    let y_ptr = y.f32_const(op)?;
    let z_ptr = z.f32_const(op)?;
    let weight_ptr = weight.f32_const(op)?;
    // SAFETY: callers verified out/y/z cover n_heads*head_dim, weight covers
    // head_dim f32 elements, and any optional quant target covers the row blocks.
    check(
        unsafe {
            ffi::mantleCudaRMSNormGatedHeadsQuantF32(
                out_ptr,
                y_ptr,
                z_ptr,
                weight_ptr,
                xq_ptr,
                xs_ptr,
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
        Some(out),
        y,
        z,
        weight,
        eps,
        n,
        1,
        norm_before_gate,
        sigmoid_gate,
        None,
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
    rmsnorm_gated_heads_quant(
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
        None,
    )
}

/// Per-head fused RMSNorm with gate, optionally quantizing the flattened output
/// row into `(xq, xs)` blocks of 32.
pub fn rmsnorm_gated_heads_quant(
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
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    rmsnorm_gated_heads_quant_opt(
        cuda,
        Some(out),
        y,
        z,
        weight,
        eps,
        head_dim,
        n_heads,
        norm_before_gate,
        sigmoid_gate,
        quant,
    )
}

/// Per-head fused RMSNorm with gate, writing f32 output when `out` is `Some`
/// and/or quantizing the flattened output row into `(xq, xs)` blocks of 32.
pub fn rmsnorm_gated_heads_quant_opt(
    cuda: &Cuda,
    out: Option<&mut DeviceBuffer>,
    y: &DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
    norm_before_gate: bool,
    sigmoid_gate: bool,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormGatedHeadsQuantF32";
    let total = head_dim
        .checked_mul(n_heads)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads overflows"))?;
    if let Some(buf) = out.as_deref() {
        buf.require_len(total, OP)?;
    }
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
        quant,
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

/// Shared launch for the gated activations: `out[i] = act(gate[i]) * up[i]`.
fn gated_activation_mul_n(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    n: usize,
    op: &'static str,
    kernel: unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, ffi::CudaStream) -> i32,
) -> Result<(), CudaError> {
    out.require_len(n, op)?;
    gate.require_len(n, op)?;
    up.require_len(n, op)?;
    let n_cuda = dim(op, "n", n)?;
    let out_ptr = out.f32_ptr(op)?;
    let gate_ptr = gate.f32_const(op)?;
    let up_ptr = up.f32_const(op)?;
    // SAFETY: all three buffers hold at least `n` f32 elements and the stream
    // is live.
    check(
        unsafe { kernel(gate_ptr, up_ptr, out_ptr, n_cuda, cuda.stream) },
        op,
    )
}

/// `out[i] = silu(gate[i]) * up[i]` for the first `n` elements.
pub fn silu_mul_n(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    gated_activation_mul_n(
        cuda,
        out,
        gate,
        up,
        n,
        "mantleCudaSiluMulF32",
        ffi::mantleCudaSiluMulF32,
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
    gated_activation_mul_n(
        cuda,
        out,
        gate,
        up,
        n,
        "mantleCudaGeluMulF32",
        ffi::mantleCudaGeluMulF32,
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
    attn_gate_scale_quant(
        cuda, attn, gate, n_rows, q_dim, n_head, head_dim, per_head, None,
    )
}

/// `attn[row, i] *= sigmoid(gate[row, ...])`, optionally quantizing single-row
/// output blocks into `(xq, xs)`.
pub fn attn_gate_scale_quant(
    cuda: &Cuda,
    attn: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    n_rows: usize,
    q_dim: usize,
    n_head: usize,
    head_dim: usize,
    per_head: bool,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttnGateScaleQuantF32";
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
    if quant.is_some() && n_rows != 1 {
        return Err(CudaError::invalid(OP, "quantization requires n_rows == 1"));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(q_dim))?;
    let n_rows_cuda = dim(OP, "n_rows", n_rows)?;
    let q_dim_cuda = dim(OP, "q_dim", q_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let attn_ptr = attn.f32_ptr(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    // SAFETY: `attn` covers n_rows*q_dim f32 elements, `gate` covers the
    // per-head or per-element length checked above, and quant pointers match `q_dim`.
    check(
        unsafe {
            ffi::mantleCudaAttnGateScaleQuantF32(
                attn_ptr,
                gate_ptr,
                xq_ptr,
                xs_ptr,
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

/// Converts the first `n` `bf16` raw bit elements of `input` to `f32` in `out`.
pub fn convert_bf16_to_f32_n(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    input: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaConvertBF16ToF32";
    if input.dtype() != DType::BF16 || out.dtype() != DType::F32 {
        return Err(CudaError::invalid(
            OP,
            format!(
                "expected BF16 input and F32 out, got {:?} -> {:?}",
                input.dtype(),
                out.dtype()
            ),
        ));
    }
    input.require_len(n, OP)?;
    out.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let input_ptr: *const u16 = input.typed_ptr(DType::BF16, OP)?.cast();
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: `input` holds at least `n` bf16 elements, `out` holds at least
    // `n` f32 elements, and the stream is live.
    check(
        unsafe { ffi::mantleCudaConvertBF16ToF32(input_ptr, out_ptr, n_cuda, cuda.stream) },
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
/// Shared validation and launch for an in-place `f32` row op over
/// `[first, second]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_f32_row_op(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    first: usize,
    second: usize,
    first_name: &'static str,
    second_name: &'static str,
    op: &'static str,
    overflow: &'static str,
    kernel: unsafe extern "C" fn(*mut f32, i32, i32, ffi::CudaStream) -> i32,
) -> Result<(), CudaError> {
    let total = first
        .checked_mul(second)
        .ok_or_else(|| CudaError::invalid(op, overflow))?;
    data.require_len(total, op)?;
    let first_cuda = dim(op, first_name, first)?;
    let second_cuda = dim(op, second_name, second)?;
    let ptr = data.f32_ptr(op)?;
    // SAFETY: `data` covers `first * second` f32 elements and is mutated in
    // place on a live stream; `&mut` gives exclusive access.
    check(
        unsafe { kernel(ptr, first_cuda, second_cuda, cuda.stream) },
        op,
    )
}

pub fn softmax_rows(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    launch_f32_row_op(
        cuda,
        data,
        rows,
        cols,
        "rows",
        "cols",
        "mantleCudaSoftmaxRowsF32",
        "rows * cols overflows usize",
        ffi::mantleCudaSoftmaxRowsF32,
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
    argmax_rows_into(cuda, x, 1, n, n, out_idx)
}

/// Writes the per-row argmax of `rows` contiguous slices of `n` elements spaced
/// by `stride` in `x` into `out_idx[..rows]`.
///
/// Used by batched MTP verification so `[n, vocab]` logits stay on the device
/// and only `rows` `i32` indices cross PCIe.
pub fn argmax_rows_into(
    cuda: &Cuda,
    x: &DeviceBuffer,
    rows: usize,
    n: usize,
    stride: usize,
    out_idx: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaArgMaxRowsF32";
    if rows == 0 {
        return Ok(());
    }
    if stride < n {
        return Err(CudaError::invalid(
            OP,
            format!("stride {stride} must be >= n {n}"),
        ));
    }
    if out_idx.len < rows || out_idx.dtype() != DType::I32 {
        return Err(CudaError::invalid(
            OP,
            format!("out_idx must hold at least {rows} i32 elements"),
        ));
    }
    let need_x = (rows - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(n))
        .ok_or_else(|| CudaError::invalid(OP, "x span overflows usize"))?;
    x.require_len(need_x, OP)?;
    let rows_c = dim(OP, "rows", rows)?;
    let n_cuda = dim(OP, "n", n)?;
    let stride_c = dim(OP, "stride", stride)?;
    let x_ptr = x.f32_const(OP)?;
    let out_ptr = out_idx.i32_ptr(OP)?;
    // SAFETY: `x` covers `(rows - 1) * stride + n` f32 elements, `out_idx` holds
    // at least `rows` i32 values, and the stream is live.
    let status = unsafe {
        if rows == 1 && stride == n {
            ffi::mantleCudaArgMaxF32(x_ptr, n_cuda, out_ptr, cuda.stream)
        } else {
            ffi::mantleCudaArgMaxRowsF32(x_ptr, rows_c, n_cuda, stride_c, out_ptr, cuda.stream)
        }
    };
    check(status, OP)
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

/// Where [`block_residual_multi`] and [`block_residual_multi_into`] write.
enum BlockResidualTarget<'a, 'b> {
    /// Query `q` at `outs[q * query_stride..]`.
    Strided {
        outs: &'a mut DeviceBuffer,
        query_stride: usize,
    },
    /// Destination `d` receives query `d % n_queries`.
    Fan(&'a mut [&'b mut DeviceBuffer]),
}

/// Block-attention residual over `[stack; cur]` for `n_tokens` positions.
///
/// `stack` holds `rows - 1` boundary states of `[n_tokens, hidden]` with stride
/// `stack_row_stride` elements between rows (unused when `rows == 1`).
/// `cur` holds `[n_tokens, hidden]`, `queries` holds `[n_queries, hidden]`,
/// and `outs` receives `[n_queries, n_tokens, hidden]` with `out_query_stride`
/// elements between query outputs.
#[allow(clippy::too_many_arguments)]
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
    launch_block_residual_multi(
        cuda,
        stack,
        cur,
        queries,
        BlockResidualTarget::Strided {
            outs,
            query_stride: out_query_stride,
        },
        eps,
        rows,
        n_queries,
        n_tokens,
        hidden,
        stack_row_stride,
    )
}

/// [`block_residual_multi`] writing each output straight into its consumer:
/// destination `d` of `dsts` (one to three, each `[n_tokens, hidden]`)
/// receives query `d % n_queries`. One query can so feed the Q, K and V
/// inputs, or three queries one each, without a copy per consumer.
#[allow(clippy::too_many_arguments)]
pub fn block_residual_multi_into(
    cuda: &Cuda,
    stack: Option<&DeviceBuffer>,
    cur: &DeviceBuffer,
    queries: &DeviceBuffer,
    dsts: &mut [&mut DeviceBuffer],
    eps: f32,
    rows: usize,
    n_queries: usize,
    n_tokens: usize,
    hidden: usize,
    stack_row_stride: usize,
) -> Result<(), CudaError> {
    launch_block_residual_multi(
        cuda,
        stack,
        cur,
        queries,
        BlockResidualTarget::Fan(dsts),
        eps,
        rows,
        n_queries,
        n_tokens,
        hidden,
        stack_row_stride,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_block_residual_multi(
    cuda: &Cuda,
    stack: Option<&DeviceBuffer>,
    cur: &DeviceBuffer,
    queries: &DeviceBuffer,
    target: BlockResidualTarget<'_, '_>,
    eps: f32,
    rows: usize,
    n_queries: usize,
    n_tokens: usize,
    hidden: usize,
    stack_row_stride: usize,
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

    let mut outs_ptr = std::ptr::null_mut();
    let mut out_query_stride = 0usize;
    let mut dst_ptrs = [std::ptr::null_mut(); 3];
    let mut dst_count = 0usize;
    match target {
        BlockResidualTarget::Strided { outs, query_stride } => {
            if query_stride < tok_elems {
                return Err(CudaError::invalid(
                    OP,
                    "out_query_stride < n_tokens * hidden",
                ));
            }
            outs.require_len((n_queries - 1) * query_stride + tok_elems, OP)?;
            outs_ptr = outs.f32_ptr(OP)?;
            out_query_stride = query_stride;
        }
        BlockResidualTarget::Fan(dsts) => {
            if dsts.is_empty() || dsts.len() > 3 {
                return Err(CudaError::invalid(
                    OP,
                    format!("{} destinations, must be 1..=3", dsts.len()),
                ));
            }
            for (slot, dst) in dst_ptrs.iter_mut().zip(dsts.iter_mut()) {
                dst.require_len(tok_elems, OP)?;
                *slot = dst.f32_ptr(OP)?;
            }
            dst_count = dsts.len();
        }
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

    // SAFETY: all buffer lengths and strides are validated above; unused
    // output pointers are null and the kernel reads only `dst_count` of them.
    check(
        unsafe {
            ffi::mantleCudaBlockResidualMultiF32(
                stack_ptr,
                cur_ptr,
                q_ptr,
                outs_ptr,
                dst_ptrs[0],
                dst_ptrs[1],
                dst_ptrs[2],
                dst_count as i32,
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

/// Fused single-query, single-token block-attention residual followed by
/// RMSNorm and optional Q8 activation quantization.
#[allow(clippy::too_many_arguments)]
pub fn block_residual_rmsnorm_quant(
    cuda: &Cuda,
    stack: Option<&DeviceBuffer>,
    cur: &DeviceBuffer,
    query: &DeviceBuffer,
    normed_out: &mut DeviceBuffer,
    raw_out: Option<&mut DeviceBuffer>,
    norm_weight: &DeviceBuffer,
    res_eps: f32,
    norm_eps: f32,
    rows: usize,
    hidden: usize,
    stack_row_stride: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaBlockResidualRmsNormQuantF32";
    if rows == 0 || rows > 16 {
        return Err(CudaError::invalid(
            OP,
            format!("rows {rows} must be in 1..=16"),
        ));
    }
    // The kernel holds the row in registers, at most 16 elements per thread
    // of a 1024-thread block.
    if hidden > 16 * 1024 {
        return Err(CudaError::invalid(
            OP,
            format!("hidden {hidden} exceeds the single-block limit of 16384"),
        ));
    }
    cur.require_len(hidden, OP)?;
    query.require_len(hidden, OP)?;
    normed_out.require_len(hidden, OP)?;
    norm_weight.require_len(hidden, OP)?;
    let raw_ptr = match raw_out {
        Some(raw) => {
            raw.require_len(hidden, OP)?;
            raw.f32_ptr(OP)?
        }
        None => std::ptr::null_mut(),
    };
    let stack_ptr = if rows > 1 {
        let s = stack.ok_or_else(|| CudaError::invalid(OP, "missing stack buffer"))?;
        if stack_row_stride < hidden {
            return Err(CudaError::invalid(OP, "stack_row_stride < hidden"));
        }
        s.require_len((rows - 2) * stack_row_stride + hidden, OP)?;
        s.f32_const(OP)?
    } else {
        std::ptr::null()
    };
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(hidden))?;
    let rows_c = dim(OP, "rows", rows)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let cur_ptr = cur.f32_const(OP)?;
    let q_ptr = query.f32_const(OP)?;
    let normed_ptr = normed_out.f32_ptr(OP)?;
    let nw_ptr = norm_weight.f32_const(OP)?;
    // SAFETY: all buffer shapes, strides, and optional quant targets are validated above.
    check(
        unsafe {
            ffi::mantleCudaBlockResidualRmsNormQuantF32(
                stack_ptr,
                cur_ptr,
                q_ptr,
                normed_ptr,
                raw_ptr,
                nw_ptr,
                xq_ptr,
                xs_ptr,
                res_eps,
                norm_eps,
                rows_c,
                hidden_c,
                stack_row_stride as i64,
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

/// Fused in-place per-head L2 clip and per-position log scaling (`pos` from host).
#[allow(clippy::too_many_arguments)]
pub fn l2_clip_log_scale_headwise_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    scale: Option<&DeviceBuffer>,
    head_dim: usize,
    heads_per_token: usize,
    total_heads: usize,
    threshold: f32,
    start_pos: usize,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    launch_l2_clip_log_scale_in_place(
        cuda,
        data,
        scale,
        head_dim,
        heads_per_token,
        total_heads,
        threshold,
        None,
        start_pos,
        alpha,
        floor,
    )
}

/// Fused in-place per-head L2 clip and per-position log scaling (`pos` from `step_meta[1]`).
#[allow(clippy::too_many_arguments)]
pub fn l2_clip_log_scale_headwise_in_place_dev(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    scale: Option<&DeviceBuffer>,
    head_dim: usize,
    heads_per_token: usize,
    total_heads: usize,
    threshold: f32,
    step_meta: &DeviceBuffer,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    launch_l2_clip_log_scale_in_place(
        cuda,
        data,
        scale,
        head_dim,
        heads_per_token,
        total_heads,
        threshold,
        Some(step_meta),
        0,
        alpha,
        floor,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_l2_clip_log_scale_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    scale: Option<&DeviceBuffer>,
    head_dim: usize,
    heads_per_token: usize,
    total_heads: usize,
    threshold: f32,
    step_meta: Option<&DeviceBuffer>,
    start_pos: usize,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaL2ClipLogScaleHeadwiseF32";
    let total = total_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "total_heads * head_dim overflows"))?;
    data.require_len(total, OP)?;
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
    let floor_c = dim(OP, "floor", floor)?;
    let ptr = data.f32_ptr(OP)?;
    let status = match step_meta {
        Some(meta) => {
            let pos_ptr = meta.i32_const_at(OP, 1)?;
            // SAFETY: validated `data`, optional `scale`, and `pos_ptr` into live `step_meta`.
            unsafe {
                ffi::mantleCudaL2ClipLogScaleHeadwiseF32Dev(
                    ptr,
                    ptr as *const f32,
                    scale_ptr,
                    head_dim_c,
                    heads_pt_c,
                    total_heads_c,
                    threshold,
                    pos_ptr,
                    alpha,
                    floor_c,
                    cuda.stream,
                )
            }
        }
        None => {
            let start_c = crate::count(OP, "start_pos", start_pos)?;
            // SAFETY: validated `data` and optional `scale`.
            unsafe {
                ffi::mantleCudaL2ClipLogScaleHeadwiseF32(
                    ptr,
                    ptr as *const f32,
                    scale_ptr,
                    head_dim_c,
                    heads_pt_c,
                    total_heads_c,
                    threshold,
                    start_c,
                    alpha,
                    floor_c,
                    cuda.stream,
                )
            }
        }
    };
    check(status, OP)
}

/// Fused local-layer Inkling Q/K/V/rel prep (static short-conv + L2 clip + V rms0) and Q8 KV store.
#[allow(clippy::too_many_arguments)]
pub fn inkling_local_qkvr_prep_store_q8(
    cuda: &Cuda,
    q: &mut DeviceBuffer,
    q_clip_scale: Option<&DeviceBuffer>,
    k: &mut DeviceBuffer,
    k_conv_w: &DeviceBuffer,
    k_conv_state: &mut DeviceBuffer,
    v: &mut DeviceBuffer,
    v_conv_w: &DeviceBuffer,
    v_conv_state: &mut DeviceBuffer,
    rel: Option<&mut DeviceBuffer>,
    rel_clip_scale: Option<&DeviceBuffer>,
    k_q_cache: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q_cache: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    step_meta: Option<&DeviceBuffer>,
    cache_pos: usize,
    cache_len: usize,
    kv_stride: usize,
    blocks_per_row: usize,
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    kernel: usize,
    qk_threshold: f32,
    rel_threshold: f32,
    eps: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaInklingLocalQkvrPrepStoreQ8";
    if head_dim > 512 || !head_dim.is_multiple_of(32) || !(2..=4).contains(&kernel) {
        return Err(CudaError::invalid(
            OP,
            "requires head_dim <= 512 multiple of 32 and kernel in 2..=4",
        ));
    }
    let q_total = n_head * head_dim;
    let kv_total = kv_heads * head_dim;
    if kv_stride < kv_total || blocks_per_row < kv_total / 32 {
        return Err(CudaError::invalid(OP, "kv_stride/blocks_per_row too small"));
    }
    q.require_len(q_total, OP)?;
    k.require_len(kv_total, OP)?;
    v.require_len(kv_total, OP)?;
    k_conv_w.require_len(kv_total * kernel, OP)?;
    v_conv_w.require_len(kv_total * kernel, OP)?;
    k_conv_state.require_len(kv_total * (kernel - 1), OP)?;
    v_conv_state.require_len(kv_total * (kernel - 1), OP)?;
    k_q_cache.require_len(cache_len * kv_stride, OP)?;
    v_q_cache.require_len(cache_len * kv_stride, OP)?;
    k_scales.require_len(cache_len * blocks_per_row, OP)?;
    v_scales.require_len(cache_len * blocks_per_row, OP)?;

    let q_clip_ptr = match q_clip_scale {
        Some(sc) => {
            sc.require_len(q_total, OP)?;
            sc.f32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let (rel_ptr, rel_clip_ptr, d_rel_c) = match (rel, rel_clip_scale) {
        (Some(r), Some(rc)) => {
            let rel_total = n_head * d_rel;
            r.require_len(rel_total, OP)?;
            rc.require_len(rel_total, OP)?;
            (r.f32_ptr(OP)?, rc.f32_const(OP)?, dim(OP, "d_rel", d_rel)?)
        }
        (Some(r), None) => {
            let rel_total = n_head * d_rel;
            r.require_len(rel_total, OP)?;
            (r.f32_ptr(OP)?, std::ptr::null(), dim(OP, "d_rel", d_rel)?)
        }
        (None, _) => (std::ptr::null_mut(), std::ptr::null(), 0),
    };
    let (pos_ptr, cache_pos_c) = match step_meta {
        Some(meta) => (meta.i32_const_at(OP, 1)?, 0),
        None => (std::ptr::null(), crate::count(OP, "cache_pos", cache_pos)?),
    };
    let args = ffi::InklingLocalQkvrArgsC {
        q: q.f32_ptr(OP)?,
        q_clip_scale: q_clip_ptr,
        k: k.f32_ptr(OP)?,
        k_conv_w: k_conv_w.f32_const(OP)?,
        k_conv_state: k_conv_state.f32_ptr(OP)?,
        v: v.f32_ptr(OP)?,
        v_conv_w: v_conv_w.f32_const(OP)?,
        v_conv_state: v_conv_state.f32_ptr(OP)?,
        rel: rel_ptr,
        rel_clip_scale: rel_clip_ptr,
        k_q_cache: k_q_cache.i8_ptr(OP)?,
        k_scales: k_scales.f32_ptr(OP)?,
        v_q_cache: v_q_cache.i8_ptr(OP)?,
        v_scales: v_scales.f32_ptr(OP)?,
        pos_ptr,
        cache_pos: cache_pos_c,
        cache_len: dim(OP, "cache_len", cache_len)?,
        kv_stride: dim(OP, "kv_stride", kv_stride)?,
        blocks_per_row: dim(OP, "blocks_per_row", blocks_per_row)?,
        n_head: dim(OP, "n_head", n_head)?,
        kv_heads: dim(OP, "kv_heads", kv_heads)?,
        head_dim: dim(OP, "head_dim", head_dim)?,
        d_rel: d_rel_c,
        kernel: dim(OP, "kernel", kernel)?,
        qk_threshold,
        rel_threshold,
        eps,
    };
    // SAFETY: every buffer pointer inside `args` covers its validated shape on the live stream.
    check(
        unsafe { ffi::mantleCudaInklingLocalQkvrPrepStoreQ8(&args, cuda.stream) },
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

#[allow(clippy::too_many_arguments)]
fn launch_log_scale(
    cuda: &Cuda,
    dst_ptr: *mut f32,
    src_ptr: *const f32,
    width: usize,
    n_tokens: usize,
    start_pos: usize,
    pos_ptr: Option<*const i32>,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLogScalePositionsF32";
    let width_c = dim(OP, "width", width)?;
    let n_tokens_c = dim(OP, "n_tokens", n_tokens)?;
    let floor_c = dim(OP, "floor", floor)?;
    let status = match pos_ptr {
        Some(ptr) => {
            // SAFETY: caller validated dst/src lengths and `ptr` points into live `step_meta`.
            unsafe {
                ffi::mantleCudaLogScalePositionsF32Dev(
                    dst_ptr,
                    src_ptr,
                    width_c,
                    n_tokens_c,
                    ptr,
                    alpha,
                    floor_c,
                    cuda.stream,
                )
            }
        }
        None => {
            let start_pos_c = crate::count(OP, "start_pos", start_pos)?;
            // SAFETY: caller validated dst/src lengths.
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
            }
        }
    };
    check(status, OP)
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
        None,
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
        None,
        alpha,
        floor,
    )
}

/// In-place per-position log scaling reading `pos` from `step_meta[1]`.
pub fn log_scale_positions_in_place_dev(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    width: usize,
    step_meta: &DeviceBuffer,
    alpha: f32,
    floor: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLogScalePositionsF32";
    data.require_len(width, OP)?;
    let pos_ptr = step_meta.i32_const_at(OP, 1)?;
    let ptr = data.f32_ptr(OP)?;
    launch_log_scale(
        cuda,
        ptr,
        ptr as *const f32,
        width,
        1,
        0,
        Some(pos_ptr),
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
    mul_sigmoid_quant(cuda, dst, gate, n, None)
}

/// `dst[i] *= sigmoid(gate[i])`, optionally quantizing `dst[..n]` into `(xq, xs)`.
pub fn mul_sigmoid_quant(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    n: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMulSigmoidQuantF32";
    dst.require_len(n, OP)?;
    gate.require_len(n, OP)?;
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(n))?;
    let n_c = dim(OP, "n", n)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    // SAFETY: buffer sizes and optional quant targets are validated above.
    check(
        unsafe {
            ffi::mantleCudaMulSigmoidQuantF32(dst_ptr, gate_ptr, xq_ptr, xs_ptr, n_c, cuda.stream)
        },
        OP,
    )
}

/// Fuses `rms0(input)`, `rms0(message[msg_offset..])`, and `w_down` into
/// `out_rank[..rank]` in one launch for dense `F32` / `BF16` weights.
pub fn message_gate_down(
    cuda: &Cuda,
    out_rank: &mut DeviceBuffer,
    input: &DeviceBuffer,
    message: &DeviceBuffer,
    message_offset: usize,
    w_down: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    rank: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMessageGateDown";
    let msg_end = message_offset
        .checked_add(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "message_offset + hidden overflows"))?;
    let w_elems = rank
        .checked_mul(2 * hidden)
        .ok_or_else(|| CudaError::invalid(OP, "rank * 2 * hidden overflows"))?;
    out_rank.require_len(rank, OP)?;
    input.require_len(hidden, OP)?;
    message.require_len(msg_end, OP)?;
    if w_down.len() < w_elems {
        return Err(CudaError::invalid(
            OP,
            format!("w_down must hold {w_elems} elements"),
        ));
    }
    let out_ptr = out_rank.f32_ptr(OP)?;
    let in_ptr = input.f32_const(OP)?;
    let msg_ptr = message.f32_const(OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    // SAFETY: all input/weight lengths and offsets were verified above.
    check(
        unsafe {
            match w_down.dtype() {
                DType::F32 => ffi::mantleCudaMessageGateDownF32(
                    out_ptr,
                    in_ptr,
                    msg_ptr,
                    message_offset as i64,
                    w_down.f32_const(OP)?,
                    eps,
                    hidden_c,
                    rank_c,
                    cuda.stream,
                ),
                DType::BF16 => ffi::mantleCudaMessageGateDownBF16(
                    out_ptr,
                    in_ptr,
                    msg_ptr,
                    message_offset as i64,
                    w_down.typed_ptr(DType::BF16, OP)?.cast(),
                    eps,
                    hidden_c,
                    rank_c,
                    cuda.stream,
                ),
                other => {
                    return Err(CudaError::invalid(
                        OP,
                        format!("unsupported w_down dtype {other:?}"),
                    ));
                }
            }
        },
        OP,
    )
}

/// Fuses `forget = w_forget * rank_in`, `gain = w_gain * rank_in`, and
/// `input = (1 - tanh(forget)) * input + tanh(gain) * message[msg_offset..]`
/// into one launch (`rank <= 256`, matching `F32` / `BF16` weights).
pub fn message_gate_up_blend(
    cuda: &Cuda,
    input: &mut DeviceBuffer,
    message: &DeviceBuffer,
    message_offset: usize,
    rank_in: &DeviceBuffer,
    w_forget: &DeviceBuffer,
    w_gain: &DeviceBuffer,
    hidden: usize,
    rank: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMessageGateUpBlend";
    if rank == 0 || rank > 256 {
        return Err(CudaError::invalid(
            OP,
            format!("rank {rank} must be in 1..=256"),
        ));
    }
    if w_forget.dtype() != w_gain.dtype() {
        return Err(CudaError::invalid(
            OP,
            "w_forget and w_gain must share a dtype",
        ));
    }
    let msg_end = message_offset
        .checked_add(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "message_offset + hidden overflows"))?;
    let w_elems = hidden
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * rank overflows"))?;
    input.require_len(hidden, OP)?;
    message.require_len(msg_end, OP)?;
    rank_in.require_len(rank, OP)?;
    if w_forget.len() < w_elems || w_gain.len() < w_elems {
        return Err(CudaError::invalid(
            OP,
            format!("weights must hold {w_elems} elements"),
        ));
    }
    let in_ptr = input.f32_ptr(OP)?;
    let msg_ptr = message.f32_const(OP)?;
    let rank_ptr = rank_in.f32_const(OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    // SAFETY: input, message, rank vector, and weight matrices cover the checked dimensions.
    check(
        unsafe {
            match w_forget.dtype() {
                DType::F32 => ffi::mantleCudaMessageGateUpBlendF32(
                    in_ptr,
                    msg_ptr,
                    message_offset as i64,
                    rank_ptr,
                    w_forget.f32_const(OP)?,
                    w_gain.f32_const(OP)?,
                    hidden_c,
                    rank_c,
                    cuda.stream,
                ),
                DType::BF16 => ffi::mantleCudaMessageGateUpBlendBF16(
                    in_ptr,
                    msg_ptr,
                    message_offset as i64,
                    rank_ptr,
                    w_forget.typed_ptr(DType::BF16, OP)?.cast(),
                    w_gain.typed_ptr(DType::BF16, OP)?.cast(),
                    hidden_c,
                    rank_c,
                    cuda.stream,
                ),
                other => {
                    return Err(CudaError::invalid(
                        OP,
                        format!("unsupported gate dtype {other:?}"),
                    ));
                }
            }
        },
        OP,
    )
}

/// Fuses `message_gate_up_blend` + `rmsnorm` + optional Q8 activation
/// quantisation into a single launch (8-CTA Hopper cluster on `sm_90+`,
/// cooperative grid on `< sm_90`).
#[allow(clippy::too_many_arguments)]
pub fn message_gate_up_blend_rmsnorm_quant(
    cuda: &Cuda,
    input: &mut DeviceBuffer,
    norm_out: &mut DeviceBuffer,
    message: &DeviceBuffer,
    message_offset: usize,
    rank_in: &DeviceBuffer,
    w_forget: &DeviceBuffer,
    w_gain: &DeviceBuffer,
    norm_w: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    rank: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMessageGateUpBlendRmsNormQuant";
    if rank == 0 || rank > 256 || w_forget.dtype() != w_gain.dtype() {
        return Err(CudaError::invalid(
            OP,
            "invalid rank or mismatched gate weight dtypes",
        ));
    }
    let msg_end = message_offset
        .checked_add(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "message_offset + hidden overflows"))?;
    let w_elems = hidden
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * rank overflows"))?;
    input.require_len(hidden, OP)?;
    norm_out.require_len(hidden, OP)?;
    norm_w.require_len(hidden, OP)?;
    message.require_len(msg_end, OP)?;
    rank_in.require_len(rank, OP)?;
    if w_forget.len() < w_elems || w_gain.len() < w_elems {
        return Err(CudaError::invalid(
            OP,
            format!("weights must hold {w_elems} elements"),
        ));
    }
    let (xq_ptr, xs_ptr) = match quant {
        Some(q) => {
            if q.cols != hidden {
                return Err(CudaError::invalid(OP, "quant cols must equal hidden"));
            }
            let blocks = hidden.div_ceil(32);
            q.xq.require_len(blocks * 32, OP)?;
            q.xs.require_len(blocks, OP)?;
            (q.xq.i8_ptr(OP)?, q.xs.f32_ptr(OP)?)
        }
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let msg_off_c = dim(OP, "message_offset", message_offset)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    // SAFETY: all device buffers cover the validated element counts on `cuda.stream`.
    check(
        unsafe {
            match w_forget.dtype() {
                DType::F32 => ffi::mantleCudaMessageGateUpBlendRmsNormQuantF32(
                    input.f32_ptr(OP)?,
                    norm_out.f32_ptr(OP)?,
                    xq_ptr,
                    xs_ptr,
                    message.f32_const(OP)?,
                    msg_off_c,
                    rank_in.f32_const(OP)?,
                    w_forget.f32_const(OP)?,
                    w_gain.f32_const(OP)?,
                    norm_w.f32_const(OP)?,
                    eps,
                    hidden_c,
                    rank_c,
                    cuda.stream,
                ),
                DType::BF16 => ffi::mantleCudaMessageGateUpBlendRmsNormQuantBF16(
                    input.f32_ptr(OP)?,
                    norm_out.f32_ptr(OP)?,
                    xq_ptr,
                    xs_ptr,
                    message.f32_const(OP)?,
                    msg_off_c,
                    rank_in.f32_const(OP)?,
                    w_forget.typed_ptr(DType::BF16, OP)?.cast(),
                    w_gain.typed_ptr(DType::BF16, OP)?.cast(),
                    norm_w.f32_const(OP)?,
                    eps,
                    hidden_c,
                    rank_c,
                    cuda.stream,
                ),
                other => {
                    return Err(CudaError::invalid(
                        OP,
                        format!("unsupported gate dtype {other:?}"),
                    ));
                }
            }
        },
        OP,
    )
}

/// Fused 3-slot `message_gate_down` over Q, K, V inputs and contiguous
/// `[3 * hidden]` messages into `out_rank[3 * rank]`.
#[allow(clippy::too_many_arguments)]
pub fn message_gate_down_batch3(
    cuda: &Cuda,
    out_rank: &mut DeviceBuffer,
    in0: &mut DeviceBuffer,
    in1: &mut DeviceBuffer,
    in2: &mut DeviceBuffer,
    message: &DeviceBuffer,
    w_down: [&DeviceBuffer; 3],
    eps: f32,
    hidden: usize,
    rank: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMessageGateDownBatch3";
    let msg_elems = 3usize
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "3 * hidden overflows"))?;
    let rank_elems = 3usize
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "3 * rank overflows"))?;
    let w_elems = rank
        .checked_mul(2 * hidden)
        .ok_or_else(|| CudaError::invalid(OP, "rank * 2 * hidden overflows"))?;
    out_rank.require_len(rank_elems, OP)?;
    in0.require_len(hidden, OP)?;
    in1.require_len(hidden, OP)?;
    in2.require_len(hidden, OP)?;
    message.require_len(msg_elems, OP)?;
    let dtype = w_down[0].dtype();
    for w in w_down {
        if w.dtype() != dtype || w.len() < w_elems {
            return Err(CudaError::invalid(
                OP,
                "w_down matrices must match dtype and cover rank * 2 * hidden",
            ));
        }
    }
    let is_bf16 = match dtype {
        DType::F32 => 0,
        DType::BF16 => 1,
        other => {
            return Err(CudaError::invalid(
                OP,
                format!("unsupported w_down dtype {other:?}"),
            ));
        }
    };
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    let out_ptr = out_rank.f32_ptr(OP)?;
    let p0 = in0.f32_ptr(OP)?;
    let p1 = in1.f32_ptr(OP)?;
    let p2 = in2.f32_ptr(OP)?;
    let msg_ptr = message.f32_const(OP)?;
    let w_ptr = |w: &DeviceBuffer| -> Result<*const std::ffi::c_void, CudaError> {
        Ok(match dtype {
            DType::F32 => w.f32_const(OP)?.cast(),
            DType::BF16 => w.typed_ptr(DType::BF16, OP)?.cast(),
            _ => unreachable!(),
        })
    };
    let (wd0, wd1, wd2) = (w_ptr(w_down[0])?, w_ptr(w_down[1])?, w_ptr(w_down[2])?);
    // SAFETY: all 3 slot buffers, weights, and rank output are validated above.
    check(
        unsafe {
            ffi::mantleCudaMessageGateDownBatch3(
                out_ptr,
                p0,
                p1,
                p2,
                msg_ptr,
                wd0,
                wd1,
                wd2,
                eps,
                hidden_c,
                rank_c,
                is_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused 3-slot `message_gate_up_blend` over Q, K, V inputs using `rank_in[3 * rank]`.
#[allow(clippy::too_many_arguments)]
pub fn message_gate_up_blend_batch3(
    cuda: &Cuda,
    in0: &mut DeviceBuffer,
    in1: &mut DeviceBuffer,
    in2: &mut DeviceBuffer,
    message: &DeviceBuffer,
    rank_in: &DeviceBuffer,
    w_forget: [&DeviceBuffer; 3],
    w_gain: [&DeviceBuffer; 3],
    hidden: usize,
    rank: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMessageGateUpBlendBatch3";
    if rank == 0 || rank > 256 {
        return Err(CudaError::invalid(
            OP,
            format!("rank {rank} must be in 1..=256"),
        ));
    }
    let msg_elems = 3usize
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "3 * hidden overflows"))?;
    let rank_elems = 3usize
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "3 * rank overflows"))?;
    let w_elems = hidden
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * rank overflows"))?;
    in0.require_len(hidden, OP)?;
    in1.require_len(hidden, OP)?;
    in2.require_len(hidden, OP)?;
    message.require_len(msg_elems, OP)?;
    rank_in.require_len(rank_elems, OP)?;
    let dtype = w_forget[0].dtype();
    for w in w_forget.into_iter().chain(w_gain) {
        if w.dtype() != dtype || w.len() < w_elems {
            return Err(CudaError::invalid(
                OP,
                "gate weights must match dtype and cover hidden * rank",
            ));
        }
    }
    let is_bf16 = match dtype {
        DType::F32 => 0,
        DType::BF16 => 1,
        other => {
            return Err(CudaError::invalid(
                OP,
                format!("unsupported gate dtype {other:?}"),
            ));
        }
    };
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    let p0 = in0.f32_ptr(OP)?;
    let p1 = in1.f32_ptr(OP)?;
    let p2 = in2.f32_ptr(OP)?;
    let msg_ptr = message.f32_const(OP)?;
    let rank_ptr = rank_in.f32_const(OP)?;
    let w_ptr = |w: &DeviceBuffer| -> Result<*const std::ffi::c_void, CudaError> {
        Ok(match dtype {
            DType::F32 => w.f32_const(OP)?.cast(),
            DType::BF16 => w.typed_ptr(DType::BF16, OP)?.cast(),
            _ => unreachable!(),
        })
    };
    let (wf0, wf1, wf2) = (
        w_ptr(w_forget[0])?,
        w_ptr(w_forget[1])?,
        w_ptr(w_forget[2])?,
    );
    let (wg0, wg1, wg2) = (w_ptr(w_gain[0])?, w_ptr(w_gain[1])?, w_ptr(w_gain[2])?);
    // SAFETY: all 3 slot buffers, weights, and rank vectors are validated above.
    check(
        unsafe {
            ffi::mantleCudaMessageGateUpBlendBatch3(
                p0,
                p1,
                p2,
                msg_ptr,
                rank_ptr,
                wf0,
                wf1,
                wf2,
                wg0,
                wg1,
                wg2,
                hidden_c,
                rank_c,
                is_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fused::tests::assert_quant_matches_reference;

    fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 19 + seed * 7) % 61) as f32 - 30.0) * scale)
            .collect()
    }

    #[test]
    fn attn_gate_scale_and_mul_sigmoid_quant_match_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        for (n_head, head_dim, per_head) in [(2, 20, false), (4, 32, false), (4, 32, true)] {
            let q_dim = n_head * head_dim;
            let attn_v = pattern(q_dim, 1, 0.05);
            let gate_v = pattern(if per_head { n_head } else { q_dim }, 2, 0.08);
            let mut d_ref = cuda.alloc_from(&attn_v).expect("ref");
            let d_gate = cuda.alloc_from(&gate_v).expect("gate");
            attn_gate_scale(
                &cuda, &mut d_ref, &d_gate, 1, q_dim, n_head, head_dim, per_head,
            )
            .expect("unfused");

            let blocks = q_dim.div_ceil(32);
            let mut d_out = cuda.alloc_from(&attn_v).expect("out");
            let mut d_xq = cuda.alloc_i8(blocks * 32).expect("xq");
            let mut d_xs = cuda.alloc_f32(blocks).expect("xs");
            attn_gate_scale_quant(
                &cuda,
                &mut d_out,
                &d_gate,
                1,
                q_dim,
                n_head,
                head_dim,
                per_head,
                Some(QuantTarget {
                    xq: &mut d_xq,
                    xs: &mut d_xs,
                    cols: q_dim,
                }),
            )
            .expect("quant");

            let mut got = vec![0.0f32; q_dim];
            let mut want = vec![0.0f32; q_dim];
            d_out.download(&cuda, &mut got).expect("dl got");
            d_ref.download(&cuda, &mut want).expect("dl want");
            assert_eq!(got, want, "attn_gate_scale q_dim={q_dim}");
            assert_quant_matches_reference(&cuda, &d_out, &d_xq, &d_xs, q_dim);
        }

        for n in [32usize, 40, 256] {
            let dst_v = pattern(n, 3, 0.06);
            let gate_v = pattern(n, 4, 0.07);
            let mut d_ref = cuda.alloc_from(&dst_v).expect("ref");
            let d_gate = cuda.alloc_from(&gate_v).expect("gate");
            mul_sigmoid(&cuda, &mut d_ref, &d_gate, n).expect("unfused");

            let blocks = n.div_ceil(32);
            let mut d_out = cuda.alloc_from(&dst_v).expect("out");
            let mut d_xq = cuda.alloc_i8(blocks * 32).expect("xq");
            let mut d_xs = cuda.alloc_f32(blocks).expect("xs");
            mul_sigmoid_quant(
                &cuda,
                &mut d_out,
                &d_gate,
                n,
                Some(QuantTarget {
                    xq: &mut d_xq,
                    xs: &mut d_xs,
                    cols: n,
                }),
            )
            .expect("quant");

            let mut got = vec![0.0f32; n];
            let mut want = vec![0.0f32; n];
            d_out.download(&cuda, &mut got).expect("dl got");
            d_ref.download(&cuda, &mut want).expect("dl want");
            assert_eq!(got, want, "mul_sigmoid n={n}");
            assert_quant_matches_reference(&cuda, &d_out, &d_xq, &d_xs, n);
        }
    }

    #[test]
    fn rmsnorm_gated_heads_quant_matches_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        for (n_heads, head_dim) in [(1usize, 40usize), (4, 64), (4, 256)] {
            let total = n_heads * head_dim;
            let blocks = total.div_ceil(32);
            let d_y = cuda.alloc_from(&pattern(total, 5, 0.05)).expect("y");
            let d_z = cuda.alloc_from(&pattern(total, 6, 0.08)).expect("z");
            let d_w = cuda
                .alloc_from(
                    &pattern(head_dim, 7, 0.03)
                        .into_iter()
                        .map(|v| v + 1.0)
                        .collect::<Vec<_>>(),
                )
                .expect("w");
            for norm_before_gate in [false, true] {
                for sigmoid_gate in [false, true] {
                    let mut d_ref = cuda.alloc_f32(total).expect("ref");
                    rmsnorm_gated_heads(
                        &cuda,
                        &mut d_ref,
                        &d_y,
                        &d_z,
                        &d_w,
                        1e-6,
                        head_dim,
                        n_heads,
                        norm_before_gate,
                        sigmoid_gate,
                    )
                    .expect("unfused");

                    let mut d_out = cuda.alloc_f32(total).expect("out");
                    let mut d_xq = cuda.alloc_i8(blocks * 32).expect("xq");
                    let mut d_xs = cuda.alloc_f32(blocks).expect("xs");
                    rmsnorm_gated_heads_quant(
                        &cuda,
                        &mut d_out,
                        &d_y,
                        &d_z,
                        &d_w,
                        1e-6,
                        head_dim,
                        n_heads,
                        norm_before_gate,
                        sigmoid_gate,
                        Some(QuantTarget {
                            xq: &mut d_xq,
                            xs: &mut d_xs,
                            cols: total,
                        }),
                    )
                    .expect("quant");

                    let mut got = vec![0.0f32; total];
                    let mut want = vec![0.0f32; total];
                    d_out.download(&cuda, &mut got).expect("dl got");
                    d_ref.download(&cuda, &mut want).expect("dl want");
                    assert_eq!(
                        got, want,
                        "n_heads={n_heads} head_dim={head_dim} before={norm_before_gate} sig={sigmoid_gate}"
                    );
                    assert_quant_matches_reference(&cuda, &d_out, &d_xq, &d_xs, total);
                }
            }
        }
    }

    fn bf16_round_to_f32(v: f32) -> (u16, f32) {
        let bits = (v.to_bits() >> 16) as u16;
        (bits, f32::from_bits(u32::from(bits) << 16))
    }

    #[test]
    fn message_gate_down_and_up_blend_match_unfused() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = crate::Blas::new(&cuda).expect("blas");
        let eps = 1e-6f32;
        for hidden in [256usize, 2048usize] {
            let rank = 64usize;
            let slots = 3usize;
            let msg_slot = 1usize;
            let msg_offset = msg_slot * hidden;

            let input_v = pattern(hidden, 11, 0.04);
            let msg_v = pattern(slots * hidden, 12, 0.05);
            let w_down_f32 = pattern(rank * 2 * hidden, 13, 0.02);
            let w_forget_f32 = pattern(hidden * rank, 14, 0.03);
            let w_gain_f32 = pattern(hidden * rank, 15, 0.03);

            // 1. F32 path
            let d_in = cuda.alloc_from(&input_v).expect("in");
            let d_msg = cuda.alloc_from(&msg_v).expect("msg");
            let d_wd = cuda.alloc_from(&w_down_f32).expect("wd");
            let d_wf = cuda.alloc_from(&w_forget_f32).expect("wf");
            let d_wg = cuda.alloc_from(&w_gain_f32).expect("wg");

            let mut d_concat = cuda.alloc_f32(2 * hidden).expect("concat");
            crate::rms0_concat_pair(
                &cuda,
                &mut d_concat,
                &d_in,
                &d_msg,
                msg_offset,
                eps,
                hidden,
                1,
            )
            .expect("rms0");
            let mut d_ref_rank = cuda.alloc_f32(rank).expect("ref rank");
            blas.matvec_f32(
                &mut d_ref_rank,
                &d_wd,
                &d_concat,
                rank,
                2 * hidden,
                2 * hidden,
            )
            .expect("blas down");
            let mut d_ref_f = cuda.alloc_f32(hidden).expect("ref f");
            let mut d_ref_g = cuda.alloc_f32(hidden).expect("ref g");
            blas.matvec_f32(&mut d_ref_f, &d_wf, &d_ref_rank, hidden, rank, rank)
                .expect("blas f");
            blas.matvec_f32(&mut d_ref_g, &d_wg, &d_ref_rank, hidden, rank, rank)
                .expect("blas g");
            let mut d_ref_out = cuda.alloc_from(&input_v).expect("ref out");
            crate::tanh_gated_blend_in_place(
                &cuda,
                &mut d_ref_out,
                &d_msg,
                msg_offset,
                &d_ref_f,
                &d_ref_g,
                hidden,
            )
            .expect("blend");

            let mut d_got_rank = cuda.alloc_f32(rank).expect("got rank");
            message_gate_down(
                &cuda,
                &mut d_got_rank,
                &d_in,
                &d_msg,
                msg_offset,
                &d_wd,
                eps,
                hidden,
                rank,
            )
            .expect("fused down");
            let mut d_got_out = cuda.alloc_from(&input_v).expect("got out");
            message_gate_up_blend(
                &cuda,
                &mut d_got_out,
                &d_msg,
                msg_offset,
                &d_got_rank,
                &d_wf,
                &d_wg,
                hidden,
                rank,
            )
            .expect("fused up blend");

            let rel_err = |a: &[f32], b: &[f32]| {
                let err = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let mag = b.iter().fold(1.0f32, |m, y| m.max(y.abs()));
                err / mag
            };

            let mut got_r = vec![0.0f32; rank];
            let mut want_r = vec![0.0f32; rank];
            d_got_rank.download(&cuda, &mut got_r).expect("dl gr");
            d_ref_rank.download(&cuda, &mut want_r).expect("dl wr");
            let err_r = rel_err(&got_r, &want_r);
            assert!(err_r < 1e-5, "F32 down hidden={hidden}: rel_err={err_r}");

            let mut got_o = vec![0.0f32; hidden];
            let mut want_o = vec![0.0f32; hidden];
            d_got_out.download(&cuda, &mut got_o).expect("dl go");
            d_ref_out.download(&cuda, &mut want_o).expect("dl wo");
            let err_o = rel_err(&got_o, &want_o);
            assert!(
                err_o < 1e-5,
                "F32 up blend hidden={hidden}: rel_err={err_o}"
            );

            // Wrong-input check.
            let neg_msg: Vec<f32> = msg_v.iter().map(|v| -v).collect();
            let d_nmsg = cuda.alloc_from(&neg_msg).expect("nmsg");
            let mut d_bad_out = cuda.alloc_from(&input_v).expect("bad out");
            message_gate_up_blend(
                &cuda,
                &mut d_bad_out,
                &d_nmsg,
                msg_offset,
                &d_got_rank,
                &d_wf,
                &d_wg,
                hidden,
                rank,
            )
            .expect("bad blend");
            let mut bad_o = vec![0.0f32; hidden];
            d_bad_out.download(&cuda, &mut bad_o).expect("dl bad");
            assert!(
                got_o
                    .iter()
                    .zip(&bad_o)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
                    > 1e-2
            );

            // 2. BF16 path against truncated-to-f32 weights on cuBLAS.
            let upload_bf16 = |src: &[f32]| -> (DeviceBuffer, DeviceBuffer) {
                let mut u16_v = Vec::with_capacity(src.len());
                let mut f32_v = Vec::with_capacity(src.len());
                for &v in src {
                    let (b, f) = bf16_round_to_f32(v);
                    u16_v.push(b);
                    f32_v.push(f);
                }
                let d_b = cuda.alloc_bf16(src.len()).expect("alloc bf16");
                let bytes: Vec<u8> = u16_v.iter().flat_map(|x| x.to_le_bytes()).collect();
                d_b.upload_bytes(&cuda, &bytes).expect("up bf16");
                let d_f = cuda.alloc_from(&f32_v).expect("alloc f");
                (d_b, d_f)
            };
            let (d_wd_b, d_wd_bf) = upload_bf16(&w_down_f32);
            let (d_wf_b, d_wf_bf) = upload_bf16(&w_forget_f32);
            let (d_wg_b, d_wg_bf) = upload_bf16(&w_gain_f32);

            let mut d_ref_rb = cuda.alloc_f32(rank).expect("rr b");
            blas.matvec_f32(
                &mut d_ref_rb,
                &d_wd_bf,
                &d_concat,
                rank,
                2 * hidden,
                2 * hidden,
            )
            .expect("blas bf down");
            let mut d_got_rb = cuda.alloc_f32(rank).expect("gr b");
            message_gate_down(
                &cuda,
                &mut d_got_rb,
                &d_in,
                &d_msg,
                msg_offset,
                &d_wd_b,
                eps,
                hidden,
                rank,
            )
            .expect("fused bf down");
            d_got_rb.download(&cuda, &mut got_r).expect("dl grb");
            d_ref_rb.download(&cuda, &mut want_r).expect("dl wrb");
            let err_rb = rel_err(&got_r, &want_r);
            assert!(err_rb < 1e-5, "BF16 down hidden={hidden}: rel_err={err_rb}");

            blas.matvec_f32(&mut d_ref_f, &d_wf_bf, &d_ref_rb, hidden, rank, rank)
                .expect("blas bf f");
            blas.matvec_f32(&mut d_ref_g, &d_wg_bf, &d_ref_rb, hidden, rank, rank)
                .expect("blas bf g");
            let mut d_ref_ob = cuda.alloc_from(&input_v).expect("ref ob");
            crate::tanh_gated_blend_in_place(
                &cuda,
                &mut d_ref_ob,
                &d_msg,
                msg_offset,
                &d_ref_f,
                &d_ref_g,
                hidden,
            )
            .expect("blend bf");
            let mut d_got_ob = cuda.alloc_from(&input_v).expect("got ob");
            message_gate_up_blend(
                &cuda,
                &mut d_got_ob,
                &d_msg,
                msg_offset,
                &d_got_rb,
                &d_wf_b,
                &d_wg_b,
                hidden,
                rank,
            )
            .expect("fused bf up");
            d_got_ob.download(&cuda, &mut got_o).expect("dl gob");
            d_ref_ob.download(&cuda, &mut want_o).expect("dl wob");
            let err_ob = rel_err(&got_o, &want_o);
            assert!(
                err_ob < 1e-5,
                "BF16 up blend hidden={hidden}: rel_err={err_ob}"
            );
        }
    }

    #[test]
    fn block_residual_multi_parallel_and_aligned_variants_match_cpu() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let eps = 1e-6f32;
        for &(rows, n_queries, hidden, n_tokens) in &[
            (1usize, 1usize, 64usize, 1usize),
            (3, 3, 65, 2),
            (8, 4, 2048, 2),
            (16, 3, 2048, 1),
        ] {
            let stack_stride = n_tokens * hidden;
            let out_stride = n_tokens * hidden;
            let cur = pattern(n_tokens * hidden, 21, 0.08);
            let stack = if rows > 1 {
                pattern((rows - 1) * stack_stride, 22, 0.08)
            } else {
                Vec::new()
            };
            let queries = pattern(n_queries * hidden, 23, 0.12);

            let mut cpu_outs = vec![0.0f32; n_queries * out_stride];
            let scale = 1.0f64 / (hidden as f64).sqrt();
            for t in 0..n_tokens {
                let mut norm_rows = vec![vec![0.0f64; hidden]; rows];
                let mut scores = vec![vec![0.0f64; rows]; n_queries];
                for r in 0..rows {
                    let row = if r < rows - 1 {
                        &stack[r * stack_stride + t * hidden..r * stack_stride + (t + 1) * hidden]
                    } else {
                        &cur[t * hidden..(t + 1) * hidden]
                    };
                    let mean_sq = row
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        / hidden as f64;
                    let ir = 1.0f64 / (mean_sq + f64::from(eps)).sqrt();
                    for i in 0..hidden {
                        norm_rows[r][i] = f64::from(row[i]) * ir;
                    }
                    for q in 0..n_queries {
                        let dot: f64 = (0..hidden)
                            .map(|i| norm_rows[r][i] * f64::from(queries[q * hidden + i]))
                            .sum();
                        scores[q][r] = dot * scale;
                    }
                }
                for q in 0..n_queries {
                    let mx = scores[q].iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores[q].iter().map(|s| (s - mx).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    for i in 0..hidden {
                        cpu_outs[q * out_stride + t * hidden + i] = (0..rows)
                            .map(|r| (exps[r] / sum) * norm_rows[r][i])
                            .sum::<f64>()
                            as f32;
                    }
                }
            }

            let d_cur = cuda.alloc_from(&cur).expect("cur");
            let d_stack = (rows > 1).then(|| cuda.alloc_from(&stack).expect("stack"));
            let d_q = cuda.alloc_from(&queries).expect("q");
            let mut d_outs = cuda.alloc_f32(n_queries * out_stride).expect("outs");
            block_residual_multi(
                &cuda,
                d_stack.as_ref(),
                &d_cur,
                &d_q,
                &mut d_outs,
                eps,
                rows,
                n_queries,
                n_tokens,
                hidden,
                stack_stride,
                out_stride,
            )
            .expect("block_residual_multi");
            let mut gpu_outs = vec![0.0f32; n_queries * out_stride];
            d_outs.download(&cuda, &mut gpu_outs).expect("dl outs");
            let max_err = gpu_outs
                .iter()
                .zip(&cpu_outs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_abs = cpu_outs.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert!(
                max_err / max_abs < 1e-5,
                "rows={rows} q={n_queries} h={hidden} tok={n_tokens}: rel_err={}",
                max_err / max_abs
            );

            // Wrong-input discrimination: negating `cur` and `stack` negates output.
            let neg_cur: Vec<f32> = cur.iter().map(|v| -v).collect();
            let d_ncur = cuda.alloc_from(&neg_cur).expect("ncur");
            let d_nstack = (rows > 1).then(|| {
                let neg_stack: Vec<f32> = stack.iter().map(|v| -v).collect();
                cuda.alloc_from(&neg_stack).expect("nstack")
            });
            let mut d_bad = cuda.alloc_f32(n_queries * out_stride).expect("bad");
            block_residual_multi(
                &cuda,
                d_nstack.as_ref(),
                &d_ncur,
                &d_q,
                &mut d_bad,
                eps,
                rows,
                n_queries,
                n_tokens,
                hidden,
                stack_stride,
                out_stride,
            )
            .expect("bad");
            let mut bad = vec![0.0f32; n_queries * out_stride];
            d_bad.download(&cuda, &mut bad).expect("dl bad");
            assert!(
                gpu_outs
                    .iter()
                    .zip(&bad)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
                    > 1e-2
            );
        }
    }

    #[test]
    fn log_scale_positions_dev_matches_scalar_bit_for_bit() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let step_meta = cuda.alloc_i32(2).expect("step_meta");
        let width = 128usize;
        let alpha = 0.35f32;
        let floor = 16usize;
        let input = pattern(width, 91, 1.0);
        let mut wrong = cuda.alloc_from(&input).expect("wrong");
        step_meta.upload_i32_async(&cuda, &[0, 0]).expect("meta 0");
        log_scale_positions_in_place_dev(&cuda, &mut wrong, width, &step_meta, alpha, floor)
            .expect("wrong run");
        let mut pos0 = vec![0.0f32; width];
        wrong.download(&cuda, &mut pos0).expect("dl 0");

        for &pos in &[0usize, 5, 31, 64, 257] {
            let mut ref_buf = cuda.alloc_from(&input).expect("ref");
            let mut dev_buf = cuda.alloc_from(&input).expect("dev");
            log_scale_positions_in_place(&cuda, &mut ref_buf, width, 1, pos, alpha, floor)
                .expect("scalar");
            step_meta
                .upload_i32_async(&cuda, &[0, pos as i32])
                .expect("meta");
            log_scale_positions_in_place_dev(&cuda, &mut dev_buf, width, &step_meta, alpha, floor)
                .expect("dev");
            let mut want = vec![0.0f32; width];
            let mut got = vec![0.0f32; width];
            ref_buf.download(&cuda, &mut want).expect("dl want");
            dev_buf.download(&cuda, &mut got).expect("dl got");
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "pos={pos}: bit mismatch"
            );
            if pos >= floor {
                assert_ne!(got, pos0, "pos={pos} must differ from pos=0");
            }
        }
    }

    #[test]
    fn argmax_rows_into_matches_scalar_and_respects_stride() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows = 5usize;
        let n = 300usize;
        let stride = 320usize;
        let mut flat = vec![-100.0f32; rows * stride];
        let mut want = Vec::with_capacity(rows);
        // Include ties (row 2 has identical peaks at 17 and 290; lower index 17 must win)
        // and larger padding noise in columns n..stride that must be ignored.
        for r in 0..rows {
            let base = r * stride;
            for c in 0..n {
                flat[base + c] = ((r * 31 + c * 17) % 101) as f32 * 0.01 - 0.5;
            }
            for c in n..stride {
                flat[base + c] = 999.0;
            }
            let peak = match r {
                0 => 0,
                1 => 299,
                2 => {
                    flat[base + 290] = 42.0;
                    17
                }
                3 => 155,
                _ => 260,
            };
            flat[base + peak] = 42.0;
            want.push(peak as i32);
        }
        let d_x = cuda.alloc_from(&flat).expect("x");
        let mut d_out = cuda.alloc_i32(rows).expect("out");
        argmax_rows_into(&cuda, &d_x, rows, n, stride, &mut d_out).expect("argmax_rows");
        let mut got = vec![0i32; rows];
        d_out.download_i32(&cuda, &mut got).expect("dl");
        assert_eq!(got, want);
    }

    #[test]
    fn inkling_local_qkvr_prep_store_q8_matches_unfused_path() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let (n_head, kv_heads, head_dim, d_rel, kernel) =
            (24usize, 8usize, 128usize, 16usize, 4usize);
        let q_total = n_head * head_dim;
        let kv_total = kv_heads * head_dim;
        let rel_total = n_head * d_rel;
        let cache_len = 8usize;
        let bpr = kv_total / 32;
        let (qk_thresh, rel_thresh, eps) = (25.0f32, 25.0f32, 1e-6f32);

        let vec = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 17 + seed) % 97) as f32 - 48.0) * 0.05)
                .collect()
        };
        let q_init = vec(q_total, 1);
        let q_sc = vec(q_total, 2)
            .into_iter()
            .map(|v| v.abs() + 0.5)
            .collect::<Vec<_>>();
        let k_init = vec(kv_total, 3);
        let v_init = vec(kv_total, 4);
        let kw_init = vec(kv_total * kernel, 5);
        let vw_init = vec(kv_total * kernel, 6);
        let ks_init = vec(kv_total * (kernel - 1), 7);
        let vs_init = vec(kv_total * (kernel - 1), 8);
        let rel_init = vec(rel_total, 9);
        let rel_sc = vec(rel_total, 10)
            .into_iter()
            .map(|v| v.abs() + 0.5)
            .collect::<Vec<_>>();

        // Unfused reference
        let mut ref_q = cuda.alloc_from(&q_init).expect("rq");
        let d_q_sc = cuda.alloc_from(&q_sc).expect("qs");
        let mut ref_k = cuda.alloc_from(&k_init).expect("rk");
        let mut ref_v = cuda.alloc_from(&v_init).expect("rv");
        let d_kw = cuda.alloc_from(&kw_init).expect("kw");
        let d_vw = cuda.alloc_from(&vw_init).expect("vw");
        let mut ref_ks = cuda.alloc_from(&ks_init).expect("rks");
        let mut ref_vs = cuda.alloc_from(&vs_init).expect("rvs");
        let mut ref_rel = cuda.alloc_from(&rel_init).expect("rrel");
        let d_rel_sc = cuda.alloc_from(&rel_sc).expect("rs");
        let mut ref_kq = cuda.alloc_i8(cache_len * kv_total).expect("rkq");
        let mut ref_ksc = cuda.alloc_f32(cache_len * bpr).expect("rksc");
        let mut ref_vq = cuda.alloc_i8(cache_len * kv_total).expect("rvq");
        let mut ref_vsc = cuda.alloc_f32(cache_len * bpr).expect("rvsc");

        crate::causal_short_conv_static_in_place(
            &cuda,
            &mut ref_k,
            &d_kw,
            &mut ref_ks,
            1,
            kv_total,
            kernel,
        )
        .expect("conv k");
        l2_clip_headwise_in_place(
            &cuda, &mut ref_k, None, head_dim, kv_heads, kv_heads, qk_thresh,
        )
        .expect("clip k");
        crate::causal_short_conv_static_in_place(
            &cuda,
            &mut ref_v,
            &d_vw,
            &mut ref_vs,
            1,
            kv_total,
            kernel,
        )
        .expect("conv v");
        rms0_headwise_in_place(&cuda, &mut ref_v, eps, head_dim, kv_heads).expect("rms0 v");
        l2_clip_headwise_in_place(
            &cuda,
            &mut ref_q,
            Some(&d_q_sc),
            head_dim,
            n_head,
            n_head,
            qk_thresh,
        )
        .expect("clip q");
        l2_clip_headwise_in_place(
            &cuda,
            &mut ref_rel,
            Some(&d_rel_sc),
            d_rel,
            n_head,
            n_head,
            rel_thresh,
        )
        .expect("clip rel");
        let slot = 3usize;
        crate::store_kv_pairs_q8_row_broadcast(
            &cuda,
            &mut ref_kq,
            &mut ref_ksc,
            &mut ref_vq,
            &mut ref_vsc,
            &ref_k,
            &ref_v,
            slot,
            kv_total,
            bpr,
        )
        .expect("store ref");

        // Fused path
        let mut got_q = cuda.alloc_from(&q_init).expect("gq");
        let mut got_k = cuda.alloc_from(&k_init).expect("gk");
        let mut got_v = cuda.alloc_from(&v_init).expect("gv");
        let mut got_ks = cuda.alloc_from(&ks_init).expect("gks");
        let mut got_vs = cuda.alloc_from(&vs_init).expect("gvs");
        let mut got_rel = cuda.alloc_from(&rel_init).expect("grel");
        let mut got_kq = cuda.alloc_i8(cache_len * kv_total).expect("gkq");
        let mut got_ksc = cuda.alloc_f32(cache_len * bpr).expect("gksc");
        let mut got_vq = cuda.alloc_i8(cache_len * kv_total).expect("gvq");
        let mut got_vsc = cuda.alloc_f32(cache_len * bpr).expect("gvsc");
        let step_meta = cuda.alloc_i32(2).expect("meta");
        step_meta
            .upload_i32_async(&cuda, &[0, (cache_len + slot) as i32])
            .expect("up meta");

        inkling_local_qkvr_prep_store_q8(
            &cuda,
            &mut got_q,
            Some(&d_q_sc),
            &mut got_k,
            &d_kw,
            &mut got_ks,
            &mut got_v,
            &d_vw,
            &mut got_vs,
            Some(&mut got_rel),
            Some(&d_rel_sc),
            &mut got_kq,
            &mut got_ksc,
            &mut got_vq,
            &mut got_vsc,
            Some(&step_meta),
            0,
            cache_len,
            kv_total,
            bpr,
            n_head,
            kv_heads,
            head_dim,
            d_rel,
            kernel,
            qk_thresh,
            rel_thresh,
            eps,
        )
        .expect("fused qkvr");

        let mut rq_h = vec![0.0f32; q_total];
        let mut gq_h = vec![0.0f32; q_total];
        ref_q.download(&cuda, &mut rq_h).expect("dl rq");
        got_q.download(&cuda, &mut gq_h).expect("dl gq");
        let max_q = rq_h
            .iter()
            .zip(&gq_h)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(max_q <= 1e-5, "q diff={max_q}");

        let mut rr_h = vec![0.0f32; rel_total];
        let mut gr_h = vec![0.0f32; rel_total];
        ref_rel.download(&cuda, &mut rr_h).expect("dl rr");
        got_rel.download(&cuda, &mut gr_h).expect("dl gr");
        let max_rel = rr_h
            .iter()
            .zip(&gr_h)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(max_rel <= 1e-5, "rel diff={max_rel}");

        let mut rks_h = vec![0.0f32; kv_total * (kernel - 1)];
        let mut gks_h = vec![0.0f32; kv_total * (kernel - 1)];
        ref_ks.download(&cuda, &mut rks_h).expect("dl rks");
        got_ks.download(&cuda, &mut gks_h).expect("dl gks");
        assert_eq!(rks_h, gks_h, "k conv state mismatch");

        let mut rkq_h = vec![0i8; cache_len * kv_total];
        let mut gkq_h = vec![0i8; cache_len * kv_total];
        ref_kq.download_i8(&cuda, &mut rkq_h).expect("dl rkq");
        got_kq.download_i8(&cuda, &mut gkq_h).expect("dl gkq");
        let slice_range = slot * kv_total..(slot + 1) * kv_total;
        let max_iq = rkq_h[slice_range.clone()]
            .iter()
            .zip(&gkq_h[slice_range])
            .fold(0i32, |m, (a, b)| m.max((*a as i32 - *b as i32).abs()));
        assert!(max_iq <= 1, "k q8 max code delta={max_iq}");

        let mut rvq_h = vec![0i8; cache_len * kv_total];
        let mut gvq_h = vec![0i8; cache_len * kv_total];
        ref_vq.download_i8(&cuda, &mut rvq_h).expect("dl rvq");
        got_vq.download_i8(&cuda, &mut gvq_h).expect("dl gvq");
        let slice_range = slot * kv_total..(slot + 1) * kv_total;
        let max_vq = rvq_h[slice_range.clone()]
            .iter()
            .zip(&gvq_h[slice_range])
            .fold(0i32, |m, (a, b)| m.max((*a as i32 - *b as i32).abs()));
        assert!(max_vq <= 1, "v q8 max code delta={max_vq}");
    }

    #[test]
    fn block_residual_rmsnorm_quant_and_batch3_message_gate_match_unfused() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let hidden = 128usize;
        let rows = 3usize;
        let stack_v = pattern((rows - 1) * hidden, 3, 0.05);
        let cur_v = pattern(hidden, 7, 0.04);
        let query_v = pattern(hidden, 11, 0.03);
        let nw_v = pattern(hidden, 13, 0.02);

        let d_stack = cuda.alloc_from(&stack_v).expect("stack");
        let d_cur = cuda.alloc_from(&cur_v).expect("cur");
        let d_query = cuda.alloc_from(&query_v).expect("query");
        let d_nw = cuda.alloc_from(&nw_v).expect("nw");

        // Reference: block_residual_multi + rmsnorm_quant
        let mut d_ref_res = cuda.alloc_f32(hidden).expect("ref_res");
        block_residual_multi(
            &cuda,
            Some(&d_stack),
            &d_cur,
            &d_query,
            &mut d_ref_res,
            1e-6,
            rows,
            1,
            1,
            hidden,
            hidden,
            hidden,
        )
        .expect("ref res");
        let mut d_ref_norm = cuda.alloc_f32(hidden).expect("ref_norm");
        let mut d_ref_xq = cuda.alloc_i8(hidden).expect("ref_xq");
        let mut d_ref_xs = cuda.alloc_f32(hidden / 32).expect("ref_xs");
        crate::ResidualRmsNorm {
            x: &mut d_ref_res,
            branch: None,
            post_weight: None,
            scale: 1.0,
            norm_weight: &d_nw,
            out: &mut d_ref_norm,
            quant: Some(QuantTarget {
                xq: &mut d_ref_xq,
                xs: &mut d_ref_xs,
                cols: hidden,
            }),
            eps: 1e-6,
            n: hidden,
            round_x: false,
            round_norm: false,
        }
        .run(&cuda)
        .expect("ref norm");

        // Fused
        let mut d_fus_raw = cuda.alloc_f32(hidden).expect("fus_raw");
        let mut d_fus_norm = cuda.alloc_f32(hidden).expect("fus_norm");
        let mut d_fus_xq = cuda.alloc_i8(hidden).expect("fus_xq");
        let mut d_fus_xs = cuda.alloc_f32(hidden / 32).expect("fus_xs");
        block_residual_rmsnorm_quant(
            &cuda,
            Some(&d_stack),
            &d_cur,
            &d_query,
            &mut d_fus_norm,
            Some(&mut d_fus_raw),
            &d_nw,
            1e-6,
            1e-6,
            rows,
            hidden,
            hidden,
            Some(QuantTarget {
                xq: &mut d_fus_xq,
                xs: &mut d_fus_xs,
                cols: hidden,
            }),
        )
        .expect("fus res+norm");

        let mut got_r = vec![0.0f32; hidden];
        let mut want_r = vec![0.0f32; hidden];
        d_fus_raw.download(&cuda, &mut got_r).expect("dl raw");
        d_ref_res.download(&cuda, &mut want_r).expect("dl ref_raw");
        for (a, b) in got_r.iter().zip(&want_r) {
            assert!((a - b).abs() <= 1e-6, "raw diff {a} vs {b}");
        }
        let mut got_n = vec![0.0f32; hidden];
        let mut want_n = vec![0.0f32; hidden];
        d_fus_norm.download(&cuda, &mut got_n).expect("dl norm");
        d_ref_norm
            .download(&cuda, &mut want_n)
            .expect("dl ref_norm");
        for (a, b) in got_n.iter().zip(&want_n) {
            assert!((a - b).abs() <= 1e-5, "norm diff {a} vs {b}");
        }
        assert_quant_matches_reference(&cuda, &d_fus_norm, &d_fus_xq, &d_fus_xs, hidden);

        // Batch3 BF16 message gate parity vs 3 individual calls
        let rank = 64usize;
        let to_bf16_buf = |vals: &[f32]| {
            let bits: Vec<u16> = vals
                .iter()
                .map(|v| ((v.to_bits() >> 16) & 0xffff) as u16)
                .collect();
            let b = cuda.alloc_bf16(bits.len()).expect("alloc bf16");
            b.upload_u16(&cuda, &bits).expect("ul bf16");
            b
        };
        let msg_v = pattern(3 * hidden, 21, 0.05);
        let d_msg = cuda.alloc_from(&msg_v).expect("msg");
        let in0_v = pattern(hidden, 31, 0.04);
        let in1_v = pattern(hidden, 37, 0.04);
        let in2_v = pattern(hidden, 41, 0.04);
        let wd = [
            to_bf16_buf(&pattern(rank * 2 * hidden, 51, 0.02)),
            to_bf16_buf(&pattern(rank * 2 * hidden, 53, 0.02)),
            to_bf16_buf(&pattern(rank * 2 * hidden, 59, 0.02)),
        ];
        let wf = [
            to_bf16_buf(&pattern(hidden * rank, 61, 0.03)),
            to_bf16_buf(&pattern(hidden * rank, 67, 0.03)),
            to_bf16_buf(&pattern(hidden * rank, 71, 0.03)),
        ];
        let wg = [
            to_bf16_buf(&pattern(hidden * rank, 73, 0.03)),
            to_bf16_buf(&pattern(hidden * rank, 79, 0.03)),
            to_bf16_buf(&pattern(hidden * rank, 83, 0.03)),
        ];

        let mut ref_ins = [
            cuda.alloc_from(&in0_v).expect("ri0"),
            cuda.alloc_from(&in1_v).expect("ri1"),
            cuda.alloc_from(&in2_v).expect("ri2"),
        ];
        let mut ref_rank = cuda.alloc_f32(rank).expect("rr");
        for s in 0..3 {
            message_gate_down(
                &cuda,
                &mut ref_rank,
                &ref_ins[s],
                &d_msg,
                s * hidden,
                &wd[s],
                1e-6,
                hidden,
                rank,
            )
            .expect("single down");
            message_gate_up_blend(
                &cuda,
                &mut ref_ins[s],
                &d_msg,
                s * hidden,
                &ref_rank,
                &wf[s],
                &wg[s],
                hidden,
                rank,
            )
            .expect("single up");
        }

        let mut b0 = cuda.alloc_from(&in0_v).expect("b0");
        let mut b1 = cuda.alloc_from(&in1_v).expect("b1");
        let mut b2 = cuda.alloc_from(&in2_v).expect("b2");
        let mut d_rank3 = cuda.alloc_f32(3 * rank).expect("rank3");
        message_gate_down_batch3(
            &cuda,
            &mut d_rank3,
            &mut b0,
            &mut b1,
            &mut b2,
            &d_msg,
            [&wd[0], &wd[1], &wd[2]],
            1e-6,
            hidden,
            rank,
        )
        .expect("batch3 down");
        message_gate_up_blend_batch3(
            &cuda,
            &mut b0,
            &mut b1,
            &mut b2,
            &d_msg,
            &d_rank3,
            [&wf[0], &wf[1], &wf[2]],
            [&wg[0], &wg[1], &wg[2]],
            hidden,
            rank,
        )
        .expect("batch3 up");

        for (s, (rb, bb)) in ref_ins.iter().zip([&b0, &b1, &b2]).enumerate() {
            let mut rv = vec![0.0f32; hidden];
            let mut bv = vec![0.0f32; hidden];
            rb.download(&cuda, &mut rv).expect("dl rv");
            bb.download(&cuda, &mut bv).expect("dl bv");
            let diff = rv
                .iter()
                .zip(&bv)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(diff <= 1e-5, "batch3 slot {s} diff {diff}");
        }
    }
}
