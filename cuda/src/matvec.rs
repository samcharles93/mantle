//! Fused normalisation/matvec and quantized matvec (single-vector and batched).

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::profile::{Cost, Op, span};
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, count, dim, require};

/// Activation fused into a multi-segment quantized matvec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantActivation {
    /// No activation.
    None,
    /// `silu(x_gate[c]) * x_up[c]`.
    Silu,
    /// `gelu(x_gate[c]) * x_up[c]`.
    Gelu,
}

impl QuantActivation {
    fn code(self) -> i32 {
        match self {
            Self::None => 0,
            Self::Silu => 1,
            Self::Gelu => 2,
        }
    }
}

/// One weight matrix and output buffer of a fused multi-segment matvec.
pub struct QuantSegment<'a> {
    /// Cached-int8 weights, `rows * blocks_per_row * 32` elements.
    pub q: &'a DeviceBuffer,
    /// One `f32` scale per 32-element block, `rows * blocks_per_row`.
    pub scales: &'a DeviceBuffer,
    /// Output, `rows` elements; overwritten.
    pub y: &'a mut DeviceBuffer,
    /// Rows in this segment.
    pub rows: usize,
}

/// One raw-K4 weight matrix and output buffer of a fused multi-segment matvec.
pub struct QuantK4Segment<'a> {
    /// Packed 4-bit nibbles, `rows * blocks_per_row * 16` bytes.
    pub q: &'a DeviceBuffer,
    /// One `f16` super-scale per 8 blocks per row.
    pub super_scales: &'a DeviceBuffer,
    /// One 6-bit sub-scale byte per 32-element block.
    pub sub_scales: &'a DeviceBuffer,
    /// Output, `rows` elements; overwritten.
    pub y: &'a mut DeviceBuffer,
    /// Rows in this segment.
    pub rows: usize,
}

fn require_dtype(
    operation: &'static str,
    buffer: &DeviceBuffer,
    dtype: DType,
    name: &'static str,
) -> Result<(), CudaError> {
    if buffer.dtype() != dtype {
        return Err(CudaError::invalid(
            operation,
            format!("{name} must be {dtype:?}, got {:?}", buffer.dtype()),
        ));
    }
    Ok(())
}

/// `out = W * rmsnorm(x, norm_weight, eps)` with `bf16` weights.
///
/// Works for any positive `rows`; a partial final block still reduces over the
/// whole input, so the scale does not depend on earlier kernel launches.
pub fn fused_rmsnorm_matvec_bf16(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    w: &DeviceBuffer,
    x: &DeviceBuffer,
    norm_weight: &DeviceBuffer,
    eps: f32,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "launchFusedRMSNormMatVecBF16";
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows usize"))?;
    require_dtype(OP, w, DType::BF16, "w")?;
    require(OP, w, total, "w")?;
    require(OP, out, rows, "out")?;
    require(OP, x, cols, "x")?;
    require(OP, norm_weight, cols, "norm_weight")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let out_ptr = out.f32_ptr(OP)?;
    let w_ptr: *const u16 = w.typed_ptr(DType::BF16, OP)?.cast_const().cast();
    let x_ptr = x.f32_const(OP)?;
    let norm_ptr = norm_weight.f32_const(OP)?;
    // SAFETY: `w` covers rows*cols bf16 elements, `x`/`norm_weight` cover cols,
    // `out` covers rows, and the stream is live.
    check(
        unsafe {
            ffi::launchFusedRMSNormMatVecBF16(
                out_ptr,
                w_ptr,
                x_ptr,
                norm_ptr,
                eps,
                rows_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `out = W * rmsnorm(x, norm_weight, eps)` with `f32` weights.
///
/// Same shape support as [`fused_rmsnorm_matvec_bf16`].
pub fn fused_rmsnorm_matvec_f32(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    w: &DeviceBuffer,
    x: &DeviceBuffer,
    norm_weight: &DeviceBuffer,
    eps: f32,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "launchFusedRMSNormMatVecF32";
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows usize"))?;
    require(OP, w, total, "w")?;
    require(OP, out, rows, "out")?;
    require(OP, x, cols, "x")?;
    require(OP, norm_weight, cols, "norm_weight")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let out_ptr = out.f32_ptr(OP)?;
    let w_ptr = w.f32_const(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let norm_ptr = norm_weight.f32_const(OP)?;
    // SAFETY: all buffers cover the documented shapes and the stream is live.
    check(
        unsafe {
            ffi::launchFusedRMSNormMatVecF32(
                out_ptr,
                w_ptr,
                x_ptr,
                norm_ptr,
                eps,
                rows_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

fn check_cached_layout(
    operation: &'static str,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let weight_elems = rows
        .checked_mul(blocks_per_row)
        .and_then(|value| value.checked_mul(32))
        .ok_or_else(|| CudaError::invalid(operation, "rows * blocks_per_row * 32 overflows"))?;
    let scale_elems = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(operation, "rows * blocks_per_row overflows"))?;
    if blocks_per_row * 32 < cols {
        return Err(CudaError::invalid(
            operation,
            format!(
                "blocks_per_row * 32 ({}) is smaller than cols ({cols})",
                blocks_per_row * 32
            ),
        ));
    }
    require_dtype(operation, q, DType::I8, "q")?;
    require_dtype(operation, scales, DType::F32, "scales")?;
    require(operation, q, weight_elems, "q")?;
    require(operation, scales, scale_elems, "scales")
}

fn check_k_layout(
    operation: &'static str,
    q_data: &DeviceBuffer,
    super_scales: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
    block_bytes: usize,
) -> Result<(), CudaError> {
    let blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(operation, "rows * blocks_per_row overflows"))?;
    let super_blocks_per_row = blocks_per_row.div_ceil(8);
    let super_count = rows
        .checked_mul(super_blocks_per_row)
        .ok_or_else(|| CudaError::invalid(operation, "rows * super_blocks_per_row overflows"))?;
    if blocks_per_row * 32 < cols {
        return Err(CudaError::invalid(
            operation,
            format!(
                "blocks_per_row * 32 ({}) is smaller than cols ({cols})",
                blocks_per_row * 32
            ),
        ));
    }
    require_dtype(operation, q_data, DType::U8, "q_data")?;
    require_dtype(operation, super_scales, DType::F16, "super_scales")?;
    require_dtype(operation, sub_scales, DType::U8, "sub_scales")?;
    require(operation, q_data, blocks * block_bytes, "q_data")?;
    require(operation, super_scales, super_count, "super_scales")?;
    require(operation, sub_scales, blocks, "sub_scales")
}

/// Layout check shared by the packed 4-bit formats whose scales are one
/// 16-bit value per entry: `scale_count` of them, named `scales_name`.
fn check_packed4_layout(
    operation: &'static str,
    q_data: &DeviceBuffer,
    scales: &DeviceBuffer,
    scales_name: &'static str,
    scale_count: usize,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let data_bytes = rows
        .checked_mul(blocks_per_row)
        .and_then(|blocks| blocks.checked_mul(16))
        .ok_or_else(|| CudaError::invalid(operation, "rows * blocks_per_row overflows"))?;
    check_packed_layout(
        operation,
        q_data,
        data_bytes,
        scales,
        scales_name,
        scale_count,
        cols,
        blocks_per_row,
    )
}

/// Packed weight bytes plus 16-bit scales covering `cols` in
/// `blocks_per_row` 32-column blocks.
fn check_packed_layout(
    operation: &'static str,
    q_data: &DeviceBuffer,
    data_bytes: usize,
    scales: &DeviceBuffer,
    scales_name: &'static str,
    scale_count: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    if blocks_per_row * 32 < cols {
        return Err(CudaError::invalid(
            operation,
            format!(
                "blocks_per_row * 32 ({}) is smaller than cols ({cols})",
                blocks_per_row * 32
            ),
        ));
    }
    require_dtype(operation, q_data, DType::U8, "q_data")?;
    require_dtype(operation, scales, DType::F16, scales_name)?;
    require(operation, q_data, data_bytes, "q_data")?;
    require(operation, scales, scale_count, scales_name)
}

fn check_q4_layout(
    operation: &'static str,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    check_packed4_layout(
        operation,
        q_data,
        scales_f16,
        "scales_f16",
        rows * blocks_per_row,
        rows,
        cols,
        blocks_per_row,
    )
}

/// `y = W * x` for the cached-int8 layout with `f32` activations.
pub fn quant_matvec_int8_blocks(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    quant_matvec_int8_impl(cuda, q, scales, x, y, rows, blocks_per_row, cols, false)
}

/// The legacy per-lane int8-blocks matvec. Bit-identical to
/// [`quant_matvec_int8_blocks`].
pub fn quant_matvec_int8_blocks_legacy(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    quant_matvec_int8_impl(cuda, q, scales, x, y, rows, blocks_per_row, cols, true)
}

fn quant_matvec_int8_impl(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
    legacy: bool,
) -> Result<(), CudaError> {
    const OP_NEW: &str = "mantleCudaQuantMatVecInt8BlocksF32";
    const OP_LEGACY: &str = "mantleCudaQuantMatVecInt8BlocksF32Legacy";
    let op = if legacy { OP_LEGACY } else { OP_NEW };
    check_cached_layout(op, q, scales, rows, cols, blocks_per_row)?;
    require(op, x, cols, "x")?;
    require(op, y, rows, "y")?;
    let rows_cuda = dim(op, "rows", rows)?;
    let bpr_cuda = dim(op, "blocks_per_row", blocks_per_row)?;
    let cols_cuda = dim(op, "cols", cols)?;
    let q_ptr = q.i8_const(op)?;
    let scales_ptr = scales.f32_const(op)?;
    let x_ptr = x.f32_const(op)?;
    let y_ptr = y.f32_ptr(op)?;
    // SAFETY: the layout and activation lengths are checked above and the
    // stream is live.
    let code = if legacy {
        unsafe {
            ffi::mantleCudaQuantMatVecInt8BlocksF32Legacy(
                q_ptr,
                scales_ptr,
                x_ptr,
                y_ptr,
                rows_cuda,
                bpr_cuda,
                cols_cuda,
                cuda.stream,
            )
        }
    } else {
        unsafe {
            ffi::mantleCudaQuantMatVecInt8BlocksF32(
                q_ptr,
                scales_ptr,
                x_ptr,
                y_ptr,
                rows_cuda,
                bpr_cuda,
                cols_cuda,
                cuda.stream,
            )
        }
    };
    check(code, op)
}

/// Quantizes `n_rows` rows of an `f32` activation `[n_rows, cols]` into int8
/// blocks with one `f32` scale per 32 elements.
pub fn quant_decode_quantize_x_batch(
    cuda: &Cuda,
    xq: &mut DeviceBuffer,
    xs: &mut DeviceBuffer,
    x: &DeviceBuffer,
    n_rows: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_quantize_x_batch_inner(cuda, xq, xs, x, n_rows, cols, blocks_per_row, false)
}

/// Block-64 RHT (`H_64 * D`) followed by per-32-block int8 activation
/// quantization across `n_rows` rows, for `tc2`/`tc3` decode and MoE paths.
pub fn quant_decode_quantize_x_rht64_batch(
    cuda: &Cuda,
    xq: &mut DeviceBuffer,
    xs: &mut DeviceBuffer,
    x: &DeviceBuffer,
    n_rows: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_quantize_x_batch_inner(cuda, xq, xs, x, n_rows, cols, blocks_per_row, true)
}

/// Single-row block-64 RHT + int8 activation quantization for `tc2`/`tc3`.
pub fn quant_decode_quantize_x_rht64(
    cuda: &Cuda,
    xq: &mut DeviceBuffer,
    xs: &mut DeviceBuffer,
    x: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_quantize_x_batch_inner(cuda, xq, xs, x, 1, cols, blocks_per_row, true)
}

#[allow(clippy::too_many_arguments)]
fn quant_decode_quantize_x_batch_inner(
    cuda: &Cuda,
    xq: &mut DeviceBuffer,
    xs: &mut DeviceBuffer,
    x: &DeviceBuffer,
    n_rows: usize,
    cols: usize,
    blocks_per_row: usize,
    rht64: bool,
) -> Result<(), CudaError> {
    let op = if rht64 {
        "mantleCudaQuantDecodeQuantizeXRht64Batch"
    } else {
        "mantleCudaQuantDecodeQuantizeXBatch"
    };
    if n_rows == 0 {
        return Ok(());
    }
    if blocks_per_row == 0 || blocks_per_row * 32 < cols {
        return Err(CudaError::invalid(
            op,
            format!("blocks_per_row ({blocks_per_row}) does not cover cols ({cols})"),
        ));
    }
    require_dtype(op, xq, DType::I8, "xq")?;
    require_dtype(op, xs, DType::F32, "xs")?;
    let xq_need = n_rows
        .checked_mul(blocks_per_row)
        .and_then(|v| v.checked_mul(32))
        .ok_or_else(|| CudaError::invalid(op, "xq size overflows usize"))?;
    let xs_need = n_rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(op, "xs size overflows usize"))?;
    let x_need = n_rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(op, "x size overflows usize"))?;
    require(op, xq, xq_need, "xq")?;
    require(op, xs, xs_need, "xs")?;
    require(op, x, x_need, "x")?;
    let rows_cuda = dim(op, "n_rows", n_rows)?;
    let cols_cuda = dim(op, "cols", cols)?;
    let bpr_cuda = dim(op, "blocks_per_row", blocks_per_row)?;
    let _span = span!(
        cuda,
        Op::QuantizeActivations,
        Cost::quantize_activations(n_rows, cols),
        "quantise_x [{n_rows}x{cols}]"
    );
    // SAFETY: the quantized block and scale buffers cover `n_rows * blocks_per_row`
    // and the activation covers `n_rows * cols`; the stream is live.
    let status = unsafe {
        if rht64 {
            ffi::mantleCudaQuantDecodeQuantizeXRht64Batch(
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xs.f32_ptr(op)?,
                rows_cuda,
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        } else {
            ffi::mantleCudaQuantDecodeQuantizeXBatch(
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xs.f32_ptr(op)?,
                rows_cuda,
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        }
    };
    check(status, op)
}

/// Quantizes an `f32` activation into int8 blocks for the fast decode path.
///
/// `xq` must hold `blocks_per_row * 32` `i8`, `xs` must hold
/// `blocks_per_row` `f32`. Each block gets `d = amax / 127` and
/// `xq = round(x / d)` clamped to `[-127, 127]`; an all-zero block yields
/// `d = 0` and zero codes, so it contributes nothing to a dot.
pub fn quant_decode_quantize_x(
    cuda: &Cuda,
    xq: &mut DeviceBuffer,
    xs: &mut DeviceBuffer,
    x: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_quantize_x_batch(cuda, xq, xs, x, 1, cols, blocks_per_row)
}

/// `y = W * x` on cached-int8 weights with a pre-quantized activation, using
/// `__dp4a` over four weight bytes at a time.
///
/// This is the ADR-010 fast path: integer dots are exact but the float fold is
/// per lane, so outputs differ from [`quant_matvec_int8_blocks`] in the last
/// bits. The exact kernel remains the parity reference.
pub fn quant_decode_dp4a(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantDecodeDp4a";
    check_cached_layout(OP, q, scales, rows, cols, blocks_per_row)?;
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;
    require(OP, y, rows, "y")?;
    // SAFETY: layouts are checked above and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeDp4a(
                q.i8_const(OP)?,
                scales.f32_const(OP)?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                y.f32_ptr(OP)?,
                dim(OP, "rows", rows)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                dim(OP, "cols", cols)?,
                cuda.sm_count() as i32,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Maximum number of weight segments fused into one decode DP4A launch.
const MAX_DECODE_SEGS: usize = 6;

/// Multi-segment variant of [`quant_decode_dp4a`]: up to six matrices share
/// one quantized activation.
pub fn quant_decode_dp4a_multi(
    cuda: &Cuda,
    segments: &mut [QuantSegment<'_>],
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_dp4a_multi_split(cuda, segments, None, xq, xs, cols, blocks_per_row)
}

fn prepare_split_q_gate(
    op: &'static str,
    rows0: usize,
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
) -> Result<([*mut f32; MAX_DECODE_SEGS], [i32; MAX_DECODE_SEGS]), CudaError> {
    let mut y2_ptrs = [std::ptr::null_mut(); MAX_DECODE_SEGS];
    let mut split_dims = [0i32; MAX_DECODE_SEGS];
    if let Some((gate, head_dim)) = split_q_gate {
        if head_dim == 0 || !rows0.is_multiple_of(2 * head_dim) {
            return Err(CudaError::invalid(
                op,
                "segment 0 rows must be a non-zero multiple of 2 * head_dim",
            ));
        }
        require(op, gate, rows0 / 2, "split_q_gate.gate")?;
        y2_ptrs[0] = gate.f32_ptr(op)?;
        split_dims[0] = dim(op, "split_head_dim", head_dim)?;
    }
    Ok((y2_ptrs, split_dims))
}

/// Multi-segment [`quant_decode_dp4a`] that optionally deinterleaves segment 0's
/// `[n_head, 2 * head_dim]` rows directly into `(segments[0].y, gate)` without
/// a separate `split_fused_q_gate` kernel launch.
pub fn quant_decode_dp4a_multi_split(
    cuda: &Cuda,
    segments: &mut [QuantSegment<'_>],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantDecodeDp4aMulti";
    if segments.is_empty() || segments.len() > MAX_DECODE_SEGS {
        return Err(CudaError::invalid(OP, "segments must hold 1..=6 entries"));
    }
    for (index, segment) in segments.iter().enumerate() {
        check_cached_layout(
            OP,
            segment.q,
            segment.scales,
            segment.rows,
            cols,
            blocks_per_row,
        )?;
        let y_needed = if index == 0 && split_q_gate.is_some() {
            segment.rows / 2
        } else {
            segment.rows
        };
        require(OP, segment.y, y_needed, "segment.y")?;
    }
    let (y2_ptrs, split_dims) = prepare_split_q_gate(OP, segments[0].rows, split_q_gate)?;
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;

    let mut q_ptrs = [std::ptr::null(); MAX_DECODE_SEGS];
    let mut s_ptrs = [std::ptr::null(); MAX_DECODE_SEGS];
    let mut y_ptrs = [std::ptr::null_mut(); MAX_DECODE_SEGS];
    let mut row_counts = [0i32; MAX_DECODE_SEGS];
    for (index, segment) in segments.iter().enumerate() {
        q_ptrs[index] = segment.q.i8_const(OP)?;
        s_ptrs[index] = segment.scales.f32_const(OP)?;
        y_ptrs[index] = segment.y.f32_ptr(OP)?;
        row_counts[index] = dim(OP, "segment.rows", segment.rows)?;
    }
    // SAFETY: every populated segment covers its declared shape, unused slots
    // are null and excluded by `n_segs`, the pointer arrays outlive the call,
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeDp4aMulti(
                q_ptrs.as_ptr(),
                s_ptrs.as_ptr(),
                y_ptrs.as_ptr(),
                y2_ptrs.as_ptr(),
                row_counts.as_ptr(),
                split_dims.as_ptr(),
                count(OP, "n_segs", segments.len())?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                cuda.sm_count() as i32,
                cuda.stream,
            )
        },
        OP,
    )
}

#[allow(clippy::too_many_arguments)]
fn quant_decode_k_dp4a(
    cuda: &Cuda,
    op: &'static str,
    block_bytes: usize,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    check_k_layout(
        op,
        q_data,
        super_scales_f16,
        sub_scales,
        rows,
        cols,
        blocks_per_row,
        block_bytes,
    )?;
    require_dtype(op, xq, DType::I8, "xq")?;
    require_dtype(op, xs, DType::F32, "xs")?;
    require(op, xq, blocks_per_row * 32, "xq")?;
    require(op, xs, blocks_per_row, "xs")?;
    require(op, y, rows, "y")?;
    let launch = if block_bytes == 24 {
        ffi::mantleCudaQuantDecodeK6Dp4a
    } else {
        ffi::mantleCudaQuantDecodeK4Dp4a
    };
    // SAFETY: weight layout and quantized activation lengths are validated
    // above and the stream is live.
    check(
        unsafe {
            launch(
                q_data.u8_const(op)?,
                super_scales_f16.u16_const(op)?,
                sub_scales.u8_const(op)?,
                xq.i8_const(op)?,
                xs.f32_const(op)?,
                y.f32_ptr(op)?,
                dim(op, "rows", rows)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                dim(op, "cols", cols)?,
                cuda.sm_count() as i32,
                cuda.stream,
            )
        },
        op,
    )
}

#[allow(clippy::too_many_arguments)]
fn quant_decode_k_dp4a_multi(
    cuda: &Cuda,
    op: &'static str,
    block_bytes: usize,
    segments: &mut [QuantK4Segment<'_>],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    if segments.is_empty() || segments.len() > MAX_DECODE_SEGS {
        return Err(CudaError::invalid(op, "segments must hold 1..=6 entries"));
    }
    for (index, segment) in segments.iter().enumerate() {
        check_k_layout(
            op,
            segment.q,
            segment.super_scales,
            segment.sub_scales,
            segment.rows,
            cols,
            blocks_per_row,
            block_bytes,
        )?;
        let y_needed = if index == 0 && split_q_gate.is_some() {
            segment.rows / 2
        } else {
            segment.rows
        };
        require(op, segment.y, y_needed, "segment.y")?;
    }
    let (y2_ptrs, split_dims) = prepare_split_q_gate(op, segments[0].rows, split_q_gate)?;
    require_dtype(op, xq, DType::I8, "xq")?;
    require_dtype(op, xs, DType::F32, "xs")?;
    require(op, xq, blocks_per_row * 32, "xq")?;
    require(op, xs, blocks_per_row, "xs")?;

    let mut q_ptrs = [std::ptr::null(); MAX_DECODE_SEGS];
    let mut sup_ptrs = [std::ptr::null(); MAX_DECODE_SEGS];
    let mut sub_ptrs = [std::ptr::null(); MAX_DECODE_SEGS];
    let mut y_ptrs = [std::ptr::null_mut(); MAX_DECODE_SEGS];
    let mut row_counts = [0i32; MAX_DECODE_SEGS];
    for (index, segment) in segments.iter().enumerate() {
        q_ptrs[index] = segment.q.u8_const(op)?;
        sup_ptrs[index] = segment.super_scales.u16_const(op)?;
        sub_ptrs[index] = segment.sub_scales.u8_const(op)?;
        y_ptrs[index] = segment.y.f32_ptr(op)?;
        row_counts[index] = dim(op, "segment.rows", segment.rows)?;
    }
    let launch = if block_bytes == 24 {
        ffi::mantleCudaQuantDecodeK6Dp4aMulti
    } else {
        ffi::mantleCudaQuantDecodeK4Dp4aMulti
    };
    // SAFETY: every populated segment covers its declared K4/K6 shape, unused
    // slots are null and excluded by `n_segs`, pointer arrays outlive the call,
    // and the stream is live.
    check(
        unsafe {
            launch(
                q_ptrs.as_ptr(),
                sup_ptrs.as_ptr(),
                sub_ptrs.as_ptr(),
                y_ptrs.as_ptr(),
                y2_ptrs.as_ptr(),
                row_counts.as_ptr(),
                split_dims.as_ptr(),
                count(op, "n_segs", segments.len())?,
                xq.i8_const(op)?,
                xs.f32_const(op)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                cuda.sm_count() as i32,
                cuda.stream,
            )
        },
        op,
    )
}

/// `y = W * x` on raw-K4 weights with a pre-quantized int8 activation (`__dp4a`).
///
/// Shares the ADR-010 numeric contract with [`quant_decode_dp4a`]: activations
/// are quantized per 32-element block and integer dots are exact, while the
/// float scale fold differs in summation order from [`quant_matvec_k4`].
#[allow(clippy::too_many_arguments)]
pub fn quant_decode_k4_dp4a(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    quant_decode_k_dp4a(
        cuda,
        "mantleCudaQuantDecodeK4Dp4a",
        16,
        q_data,
        super_scales_f16,
        sub_scales,
        xq,
        xs,
        y,
        rows,
        blocks_per_row,
        cols,
    )
}

/// Multi-segment variant of [`quant_decode_k4_dp4a`]: up to six raw-K4
/// matrices share one pre-quantized activation in a single kernel launch.
pub fn quant_decode_k4_dp4a_multi(
    cuda: &Cuda,
    segments: &mut [QuantK4Segment<'_>],
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_k4_dp4a_multi_split(cuda, segments, None, xq, xs, cols, blocks_per_row)
}

/// Multi-segment [`quant_decode_k4_dp4a`] with optional inline Q+gate split on
/// segment 0.
pub fn quant_decode_k4_dp4a_multi_split(
    cuda: &Cuda,
    segments: &mut [QuantK4Segment<'_>],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_k_dp4a_multi(
        cuda,
        "mantleCudaQuantDecodeK4Dp4aMulti",
        16,
        segments,
        split_q_gate,
        xq,
        xs,
        cols,
        blocks_per_row,
    )
}

/// `y = W * x` on raw-K6 weights with a pre-quantized int8 activation (`__dp4a`).
#[allow(clippy::too_many_arguments)]
pub fn quant_decode_k6_dp4a(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    quant_decode_k_dp4a(
        cuda,
        "mantleCudaQuantDecodeK6Dp4a",
        24,
        q_data,
        super_scales_f16,
        sub_scales,
        xq,
        xs,
        y,
        rows,
        blocks_per_row,
        cols,
    )
}

/// Multi-segment variant of [`quant_decode_k6_dp4a`]: up to six raw-K6
/// matrices share one pre-quantized activation in a single kernel launch.
pub fn quant_decode_k6_dp4a_multi(
    cuda: &Cuda,
    segments: &mut [QuantK4Segment<'_>],
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_k6_dp4a_multi_split(cuda, segments, None, xq, xs, cols, blocks_per_row)
}

/// Multi-segment [`quant_decode_k6_dp4a`] with optional inline Q+gate split on
/// segment 0.
pub fn quant_decode_k6_dp4a_multi_split(
    cuda: &Cuda,
    segments: &mut [QuantK4Segment<'_>],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_k_dp4a_multi(
        cuda,
        "mantleCudaQuantDecodeK6Dp4aMulti",
        24,
        segments,
        split_q_gate,
        xq,
        xs,
        cols,
        blocks_per_row,
    )
}

/// Fused multi-segment cached-int8 matvec sharing one activation vector.
///
/// `segments` must hold between 1 and 4 entries. When `activation` is not
/// [`QuantActivation::None`], `x_gate` must cover `cols` elements.
pub fn quant_matvec_int8_blocks_multi(
    cuda: &Cuda,
    segments: &mut [QuantSegment<'_>],
    x_up: &DeviceBuffer,
    x_gate: Option<&DeviceBuffer>,
    activation: QuantActivation,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantMatVecInt8BlocksF32Multi";
    if segments.is_empty() || segments.len() > 4 {
        return Err(CudaError::invalid(OP, "segments must hold 1..=4 entries"));
    }
    for segment in segments.iter() {
        check_cached_layout(
            OP,
            segment.q,
            segment.scales,
            segment.rows,
            cols,
            blocks_per_row,
        )?;
        require(OP, segment.y, segment.rows, "segment.y")?;
    }
    require(OP, x_up, cols, "x_up")?;
    let gate_ptr = match (activation, x_gate) {
        (QuantActivation::None, _) => std::ptr::null(),
        (_, Some(gate)) => {
            require(OP, gate, cols, "x_gate")?;
            gate.f32_const(OP)?
        }
        (_, None) => {
            return Err(CudaError::invalid(
                OP,
                "x_gate is required when an activation is selected",
            ));
        }
    };
    let n_segs_cuda = count(OP, "n_segs", segments.len())?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;

    let mut q_ptrs = [std::ptr::null(); 4];
    let mut s_ptrs = [std::ptr::null(); 4];
    let mut y_ptrs = [std::ptr::null_mut(); 4];
    let mut row_counts = [0i32; 4];
    for (index, segment) in segments.iter().enumerate() {
        q_ptrs[index] = segment.q.i8_const(OP)?;
        s_ptrs[index] = segment.scales.f32_const(OP)?;
        y_ptrs[index] = segment.y.f32_ptr(OP)?;
        row_counts[index] = dim(OP, "segment.rows", segment.rows)?;
    }
    // SAFETY: every populated segment's q, scales and y cover its declared
    // shape, unused slots are null and excluded by n_segs, x_up/x_gate cover
    // cols, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecInt8BlocksF32Multi(
                q_ptrs[0],
                s_ptrs[0],
                y_ptrs[0],
                row_counts[0],
                q_ptrs[1],
                s_ptrs[1],
                y_ptrs[1],
                row_counts[1],
                q_ptrs[2],
                s_ptrs[2],
                y_ptrs[2],
                row_counts[2],
                q_ptrs[3],
                s_ptrs[3],
                y_ptrs[3],
                row_counts[3],
                n_segs_cuda,
                x_up.f32_const(OP)?,
                gate_ptr,
                activation.code(),
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `y = W * x` for the raw Q4 layout with `f32` activations.
pub fn quant_matvec_q4(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantMatVecQ4F32";
    check_q4_layout(OP, q_data, scales_f16, rows, cols, blocks_per_row)?;
    require(OP, x, cols, "x")?;
    require(OP, y, rows, "y")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let q_ptr = q_data.u8_const(OP)?;
    let scales_ptr = scales_f16.u16_const(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let y_ptr = y.f32_ptr(OP)?;
    // SAFETY: the Q4 layout and activation lengths are checked above and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecQ4F32(
                q_ptr,
                scales_ptr,
                x_ptr,
                y_ptr,
                rows_cuda,
                bpr_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

#[allow(clippy::too_many_arguments)]
fn quant_matvec_k_f32(
    cuda: &Cuda,
    op: &'static str,
    block_bytes: usize,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    check_k_layout(
        op,
        q_data,
        super_scales_f16,
        sub_scales,
        rows,
        cols,
        blocks_per_row,
        block_bytes,
    )?;
    require(op, x, cols, "x")?;
    require(op, y, rows, "y")?;
    let rows_cuda = dim(op, "rows", rows)?;
    let bpr_cuda = dim(op, "blocks_per_row", blocks_per_row)?;
    let cols_cuda = dim(op, "cols", cols)?;
    let q_ptr = q_data.u8_const(op)?;
    let super_ptr = super_scales_f16.u16_const(op)?;
    let sub_ptr = sub_scales.u8_const(op)?;
    let x_ptr = x.f32_const(op)?;
    let y_ptr = y.f32_ptr(op)?;
    let launch = if block_bytes == 24 {
        ffi::mantleCudaQuantMatVecK6F32
    } else {
        ffi::mantleCudaQuantMatVecK4F32
    };
    // SAFETY: the K4/K6 layout and activation lengths are checked above and the
    // stream is live.
    check(
        unsafe {
            launch(
                q_ptr,
                super_ptr,
                sub_ptr,
                x_ptr,
                y_ptr,
                rows_cuda,
                bpr_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        op,
    )
}

/// `y = W * x` for the raw K4 layout with `f32` activations.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k4(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    quant_matvec_k_f32(
        cuda,
        "mantleCudaQuantMatVecK4F32",
        16,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        y,
        rows,
        blocks_per_row,
        cols,
    )
}

/// `y = W * x` for the raw K6 layout with `f32` activations.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k6(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    quant_matvec_k_f32(
        cuda,
        "mantleCudaQuantMatVecK6F32",
        24,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        y,
        rows,
        blocks_per_row,
        cols,
    )
}

/// Dequantizes the raw Q4 layout into `f16` values.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_q4_to_f16(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    out_f16: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDequantizeQ4ToF16";
    check_q4_layout(OP, q_data, scales_f16, rows, cols, blocks_per_row)?;
    if out_f16.dtype() != DType::F16 {
        return Err(CudaError::invalid(OP, "out_f16 must be F16"));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows usize"))?;
    require(OP, out_f16, total, "out_f16")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let q_ptr = q_data.u8_const(OP)?;
    let scales_ptr = scales_f16.u16_const(OP)?;
    let out_ptr: *mut u16 = out_f16.typed_ptr(DType::F16, OP)?.cast();
    // SAFETY: q/scales fit the layout, out covers rows*cols f16 elements, and
    // the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDequantizeQ4ToF16(
                q_ptr,
                scales_ptr,
                out_ptr,
                rows_cuda,
                bpr_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Dequantizes the raw K4 layout into `f16` values.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_k4_to_f16(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    out_f16: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDequantizeK4ToF16";
    check_k_layout(
        OP,
        q_data,
        super_scales_f16,
        sub_scales,
        rows,
        cols,
        blocks_per_row,
        16,
    )?;
    if out_f16.dtype() != DType::F16 {
        return Err(CudaError::invalid(OP, "out_f16 must be F16"));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows usize"))?;
    require(OP, out_f16, total, "out_f16")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let q_ptr = q_data.u8_const(OP)?;
    let super_ptr = super_scales_f16.u16_const(OP)?;
    let sub_ptr = sub_scales.u8_const(OP)?;
    let out_ptr: *mut u16 = out_f16.typed_ptr(DType::F16, OP)?.cast();
    // SAFETY: q/super/sub fit the layout, out covers rows*cols f16 elements,
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDequantizeK4ToF16(
                q_ptr,
                super_ptr,
                sub_ptr,
                out_ptr,
                rows_cuda,
                bpr_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Whether the current device runs the sm_80+ tensor-core quant GEMM.
pub fn quant_batch_mma_supported(_cuda: &Cuda) -> bool {
    // SAFETY: no pointers are passed; the runtime only queries the current
    // device's compute capability.
    unsafe { ffi::mantleCudaQuantBatchMMASupported() != 0 }
}

#[derive(Clone, Copy)]
enum BatchEngine {
    F32,
    Dp4a,
    Mma,
    MmaHilo,
}

impl BatchEngine {
    fn name(self, layout: &'static str) -> &'static str {
        match (layout, self) {
            ("cached", Self::F32) => "mantleCudaQuantMatVecCachedBatch",
            ("cached", Self::Dp4a) => "mantleCudaQuantMatVecCachedBatchDp4a",
            ("cached", Self::Mma) => "mantleCudaQuantMatVecCachedBatchMMA",
            ("cached", Self::MmaHilo) => "mantleCudaQuantMatVecCachedBatchMMAHilo",
            ("k4", Self::F32) => "mantleCudaQuantMatVecK4Batch",
            ("k4", Self::Dp4a) => "mantleCudaQuantMatVecK4BatchDp4a",
            ("k4", Self::Mma) => "mantleCudaQuantMatVecK4BatchMMA",
            ("k4", Self::MmaHilo) => "mantleCudaQuantMatVecK4BatchMMAHilo",
            ("k6", Self::F32) => "mantleCudaQuantMatVecK6Batch",
            ("k6", Self::Dp4a) => "mantleCudaQuantMatVecK6BatchDp4a",
            ("k6", Self::Mma) => "mantleCudaQuantMatVecK6BatchMMA",
            ("k6", Self::MmaHilo) => "mantleCudaQuantMatVecK6BatchMMAHilo",
            ("q4", Self::F32) => "mantleCudaQuantMatVecQ4Batch",
            ("q4", Self::Dp4a) => "mantleCudaQuantMatVecQ4BatchDp4a",
            ("q4", Self::Mma) => "mantleCudaQuantMatVecQ4BatchMMA",
            ("q4", Self::MmaHilo) => "mantleCudaQuantMatVecQ4BatchMMAHilo",
            _ => "mantleCudaQuantMatVecBatch",
        }
    }

    fn needs_scratch(self) -> bool {
        !matches!(self, Self::F32)
    }

    fn needs_second_scratch(self) -> bool {
        matches!(self, Self::MmaHilo)
    }

    fn is_mma(self) -> bool {
        matches!(self, Self::Mma | Self::MmaHilo)
    }
}

struct BatchShape {
    rows: usize,
    n: usize,
    cols: usize,
    bpr: usize,
}

impl BatchShape {
    fn validate(
        &self,
        op: &'static str,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        engine: BatchEngine,
    ) -> Result<(), CudaError> {
        let x_elems = self
            .n
            .checked_mul(self.cols)
            .ok_or_else(|| CudaError::invalid(op, "n * cols overflows"))?;
        let y_elems = self
            .n
            .checked_mul(self.rows)
            .ok_or_else(|| CudaError::invalid(op, "n * rows overflows"))?;
        require(op, x, x_elems, "x")?;
        require(op, y, y_elems, "y")?;
        if engine.is_mma() {
            if self.cols != self.bpr * 32 {
                return Err(CudaError::invalid(
                    op,
                    format!(
                        "tensor-core kernel needs cols == blocks_per_row*32 ({} != {})",
                        self.cols,
                        self.bpr * 32
                    ),
                ));
            }
            // SAFETY: no pointers are passed; this only queries the current
            // device's compute capability.
            if unsafe { ffi::mantleCudaQuantBatchMMASupported() } == 0 {
                return Err(CudaError::invalid(
                    op,
                    "device does not support the sm_80+ tensor-core quant GEMM",
                ));
            }
        }
        Ok(())
    }
}

fn check_batch_shape(
    op: &'static str,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<BatchShape, CudaError> {
    if blocks_per_row == 0 || blocks_per_row * 32 < cols {
        return Err(CudaError::invalid(
            op,
            "blocks_per_row must cover ceil(cols / 32)",
        ));
    }
    Ok(BatchShape {
        rows,
        n,
        cols,
        bpr: blocks_per_row,
    })
}

/// The residual activation buffers of a hi/lo launch, both null when the
/// caller wants the single Q8 term.
fn residual_ptrs(
    op: &'static str,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
) -> Result<(*mut i8, *mut f32), CudaError> {
    match (xq2, xsc2) {
        (Some(xq2), Some(xsc2)) => Ok((xq2.i8_ptr(op)?, xsc2.f32_ptr(op)?)),
        (None, None) => Ok((std::ptr::null_mut(), std::ptr::null_mut())),
        _ => Err(CudaError::invalid(
            op,
            "xq2 and xsc2 must both be present or both absent",
        )),
    }
}

fn check_scratch(
    op: &'static str,
    shape: &BatchShape,
    xq: &DeviceBuffer,
    xsc: &DeviceBuffer,
    xq2: Option<&DeviceBuffer>,
    xsc2: Option<&DeviceBuffer>,
) -> Result<(), CudaError> {
    let x_elems = shape
        .n
        .checked_mul(shape.cols)
        .ok_or_else(|| CudaError::invalid(op, "n * cols overflows"))?;
    let scale_elems = shape
        .n
        .checked_mul(shape.bpr)
        .ok_or_else(|| CudaError::invalid(op, "n * blocks_per_row overflows"))?;
    require_dtype(op, xq, DType::I8, "xq")?;
    require_dtype(op, xsc, DType::F32, "xsc")?;
    require(op, xq, x_elems, "xq")?;
    require(op, xsc, scale_elems, "xsc")?;
    if let Some(buffer) = xq2 {
        require_dtype(op, buffer, DType::I8, "xq2")?;
        require(op, buffer, x_elems, "xq2")?;
    }
    if let Some(buffer) = xsc2 {
        require_dtype(op, buffer, DType::F32, "xsc2")?;
        require(op, buffer, scale_elems, "xsc2")?;
    }
    Ok(())
}

fn launch_cached(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: Option<&mut DeviceBuffer>,
    xsc: Option<&mut DeviceBuffer>,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
    engine: BatchEngine,
) -> Result<(), CudaError> {
    let op = engine.name("cached");
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_cached_layout(op, q, scales, rows, cols, blocks_per_row)?;
    shape.validate(op, x, y, engine)?;
    let rows_cuda = dim(op, "rows", rows)?;
    let n_cuda = dim(op, "n", n)?;
    let cols_cuda = dim(op, "cols", cols)?;
    let bpr_cuda = dim(op, "blocks_per_row", blocks_per_row)?;
    let q_ptr = q.i8_const(op)?;
    let scales_ptr = scales.f32_const(op)?;
    let x_ptr = x.f32_const(op)?;
    let y_ptr = y.f32_ptr(op)?;
    if !engine.needs_scratch() {
        // SAFETY: cached layout, x and y lengths are checked and the stream is live.
        return check(
            unsafe {
                ffi::mantleCudaQuantMatVecCachedBatch(
                    q_ptr,
                    scales_ptr,
                    x_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            },
            op,
        );
    }
    let (Some(xq), Some(xsc)) = (xq, xsc) else {
        return Err(CudaError::invalid(op, "xq and xsc are required"));
    };
    check_scratch(op, &shape, xq, xsc, xq2.as_deref(), xsc2.as_deref())?;
    let xq_ptr = xq.i8_ptr(op)?;
    let xsc_ptr = xsc.f32_ptr(op)?;
    if engine.needs_second_scratch() {
        let (xq2_ptr, xsc2_ptr) = residual_ptrs(op, xq2, xsc2)?;
        // SAFETY: all buffers meet the layout and scratch lengths checked
        // above and the stream is live.
        return check(
            unsafe {
                ffi::mantleCudaQuantMatVecCachedBatchMMAHilo(
                    q_ptr,
                    scales_ptr,
                    x_ptr,
                    xq_ptr,
                    xsc_ptr,
                    xq2_ptr,
                    xsc2_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            },
            op,
        );
    }
    let code = if matches!(engine, BatchEngine::Dp4a) {
        // SAFETY: buffers meet the checked layout and the stream is live.
        unsafe {
            ffi::mantleCudaQuantMatVecCachedBatchDp4a(
                q_ptr,
                scales_ptr,
                x_ptr,
                xq_ptr,
                xsc_ptr,
                y_ptr,
                rows_cuda,
                n_cuda,
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        }
    } else {
        // SAFETY: buffers meet the checked layout and the stream is live.
        unsafe {
            ffi::mantleCudaQuantMatVecCachedBatchMMA(
                q_ptr,
                scales_ptr,
                x_ptr,
                xq_ptr,
                xsc_ptr,
                y_ptr,
                rows_cuda,
                n_cuda,
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        }
    };
    check(code, op)
}

/// `y[n, rows] = x[n, cols] * W^T` for cached-int8 weights, `f32` activations.
pub fn quant_matvec_cached_batch(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_cached(
        cuda,
        q,
        scales,
        x,
        None,
        None,
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::F32,
    )
}

/// Cached-int8 batch with single-term int8 activation quantization and dp4a.
pub fn quant_matvec_cached_batch_dp4a(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_cached(
        cuda,
        q,
        scales,
        x,
        Some(xq),
        Some(xsc),
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::Dp4a,
    )
}

/// Cached-int8 batch on sm_80+ int8 tensor cores, bit-identical to dp4a.
pub fn quant_matvec_cached_batch_mma(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_cached(
        cuda,
        q,
        scales,
        x,
        Some(xq),
        Some(xsc),
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::Mma,
    )
}

/// Makes the next tensor-core quant batch on this thread skip quantising its
/// activations: the buffers it is given already hold the quantisation of the
/// same input, left by the projection before it.
pub(crate) fn quant_reuse_next() {
    // SAFETY: sets a thread-local flag; takes and returns nothing.
    unsafe { ffi::mantleCudaQuantReuseNext() };
}

/// Cached-int8 two-term (14-bit; no residual buffers selects the single Q8 term) tensor-core batch, bit-identical to dp4a.
pub fn quant_matvec_cached_batch_mma_hilo(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_cached(
        cuda,
        q,
        scales,
        x,
        Some(xq),
        Some(xsc),
        xq2,
        xsc2,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::MmaHilo,
    )
}

fn launch_raw(
    cuda: &Cuda,
    layout: &'static str,
    q_data: &DeviceBuffer,
    super_scales: Option<&DeviceBuffer>,
    sub_scales: Option<&DeviceBuffer>,
    scales_f16: Option<&DeviceBuffer>,
    x: &DeviceBuffer,
    xq: Option<&mut DeviceBuffer>,
    xsc: Option<&mut DeviceBuffer>,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
    engine: BatchEngine,
) -> Result<(), CudaError> {
    let op = engine.name(layout);
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    match layout {
        "k4" | "k6" => check_k_layout(
            op,
            q_data,
            super_scales.ok_or_else(|| CudaError::invalid(op, "super_scales is required"))?,
            sub_scales.ok_or_else(|| CudaError::invalid(op, "sub_scales is required"))?,
            rows,
            cols,
            blocks_per_row,
            if layout == "k6" { 24 } else { 16 },
        )?,
        _ => check_q4_layout(
            op,
            q_data,
            scales_f16.ok_or_else(|| CudaError::invalid(op, "scales_f16 is required"))?,
            rows,
            cols,
            blocks_per_row,
        )?,
    }
    shape.validate(op, x, y, engine)?;
    let rows_cuda = dim(op, "rows", rows)?;
    let n_cuda = dim(op, "n", n)?;
    let cols_cuda = dim(op, "cols", cols)?;
    let bpr_cuda = dim(op, "blocks_per_row", blocks_per_row)?;
    let q_ptr = q_data.u8_const(op)?;
    let x_ptr = x.f32_const(op)?;
    let y_ptr = y.f32_ptr(op)?;

    let is_k = matches!(layout, "k4" | "k6");
    let (super_ptr, sub_ptr, scales_ptr) = if is_k {
        (
            super_scales
                .map(|buffer| buffer.u16_const(op))
                .transpose()?,
            sub_scales.map(|buffer| buffer.u8_const(op)).transpose()?,
            None,
        )
    } else {
        (
            None,
            None,
            scales_f16.map(|buffer| buffer.u16_const(op)).transpose()?,
        )
    };

    if !engine.needs_scratch() {
        let code = if is_k {
            let launch = if layout == "k6" {
                ffi::mantleCudaQuantMatVecK6Batch
            } else {
                ffi::mantleCudaQuantMatVecK4Batch
            };
            // SAFETY: K4/K6 layout and activation lengths are checked; unused
            // pointers are null.
            unsafe {
                launch(
                    q_ptr,
                    super_ptr.unwrap(),
                    sub_ptr.unwrap(),
                    x_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        } else {
            // SAFETY: Q4 layout and activation lengths are checked.
            unsafe {
                ffi::mantleCudaQuantMatVecQ4Batch(
                    q_ptr,
                    scales_ptr.unwrap(),
                    x_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        };
        return check(code, op);
    }

    let (Some(xq), Some(xsc)) = (xq, xsc) else {
        return Err(CudaError::invalid(op, "xq and xsc are required"));
    };
    check_scratch(op, &shape, xq, xsc, xq2.as_deref(), xsc2.as_deref())?;
    let xq_ptr = xq.i8_ptr(op)?;
    let xsc_ptr = xsc.f32_ptr(op)?;
    let code = if engine.needs_second_scratch() {
        let (xq2_ptr, xsc2_ptr) = residual_ptrs(op, xq2, xsc2)?;
        if is_k {
            let launch = if layout == "k6" {
                ffi::mantleCudaQuantMatVecK6BatchMMAHilo
            } else {
                ffi::mantleCudaQuantMatVecK4BatchMMAHilo
            };
            // SAFETY: all buffers meet the checked layout and scratch lengths.
            unsafe {
                launch(
                    q_ptr,
                    super_ptr.unwrap(),
                    sub_ptr.unwrap(),
                    x_ptr,
                    xq_ptr,
                    xsc_ptr,
                    xq2_ptr,
                    xsc2_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        } else {
            // SAFETY: all buffers meet the checked layout and scratch lengths.
            unsafe {
                ffi::mantleCudaQuantMatVecQ4BatchMMAHilo(
                    q_ptr,
                    scales_ptr.unwrap(),
                    x_ptr,
                    xq_ptr,
                    xsc_ptr,
                    xq2_ptr,
                    xsc2_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        }
    } else if matches!(engine, BatchEngine::Dp4a) {
        if is_k {
            let launch = if layout == "k6" {
                ffi::mantleCudaQuantMatVecK6BatchDp4a
            } else {
                ffi::mantleCudaQuantMatVecK4BatchDp4a
            };
            // SAFETY: all buffers meet the checked layout and scratch lengths.
            unsafe {
                launch(
                    q_ptr,
                    super_ptr.unwrap(),
                    sub_ptr.unwrap(),
                    x_ptr,
                    xq_ptr,
                    xsc_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        } else {
            // SAFETY: all buffers meet the checked layout and scratch lengths.
            unsafe {
                ffi::mantleCudaQuantMatVecQ4BatchDp4a(
                    q_ptr,
                    scales_ptr.unwrap(),
                    x_ptr,
                    xq_ptr,
                    xsc_ptr,
                    y_ptr,
                    rows_cuda,
                    n_cuda,
                    cols_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        }
    } else if is_k {
        let launch = if layout == "k6" {
            ffi::mantleCudaQuantMatVecK6BatchMMA
        } else {
            ffi::mantleCudaQuantMatVecK4BatchMMA
        };
        // SAFETY: all buffers meet the checked layout and scratch lengths.
        unsafe {
            launch(
                q_ptr,
                super_ptr.unwrap(),
                sub_ptr.unwrap(),
                x_ptr,
                xq_ptr,
                xsc_ptr,
                y_ptr,
                rows_cuda,
                n_cuda,
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        }
    } else {
        // SAFETY: all buffers meet the checked layout and scratch lengths.
        unsafe {
            ffi::mantleCudaQuantMatVecQ4BatchMMA(
                q_ptr,
                scales_ptr.unwrap(),
                x_ptr,
                xq_ptr,
                xsc_ptr,
                y_ptr,
                rows_cuda,
                n_cuda,
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        }
    };
    check(code, op)
}

/// K4/K6 raw batch with f32 activations, forwarding to launch_raw.
fn launch_k_f32_batch(
    cuda: &Cuda,
    layout: &'static str,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_raw(
        cuda,
        layout,
        q_data,
        Some(super_scales_f16),
        Some(sub_scales),
        None,
        x,
        None,
        None,
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::F32,
    )
}

/// K4/K6 raw batch with quantized activations, forwarding to launch_raw.
#[allow(clippy::too_many_arguments)]
fn launch_k_quant_batch(
    cuda: &Cuda,
    layout: &'static str,
    engine: BatchEngine,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_raw(
        cuda,
        layout,
        q_data,
        Some(super_scales_f16),
        Some(sub_scales),
        None,
        x,
        Some(xq),
        Some(xsc),
        xq2,
        xsc2,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        engine,
    )
}

/// K4 raw batch, `f32` activations.
pub fn quant_matvec_k4_batch(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_f32_batch(
        cuda,
        "k4",
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// K4 raw batch with dp4a activation quantization.
pub fn quant_matvec_k4_batch_dp4a(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_quant_batch(
        cuda,
        "k4",
        BatchEngine::Dp4a,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        xq,
        xsc,
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// K4 raw batch on sm_80+ tensor cores.
pub fn quant_matvec_k4_batch_mma(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_quant_batch(
        cuda,
        "k4",
        BatchEngine::Mma,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        xq,
        xsc,
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// K4 raw batch with two-term (14-bit; no residual buffers selects the single Q8 term) tensor cores.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k4_batch_mma_hilo(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_quant_batch(
        cuda,
        "k4",
        BatchEngine::MmaHilo,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        xq,
        xsc,
        xq2,
        xsc2,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// K6 raw batch, `f32` activations.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k6_batch(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_f32_batch(
        cuda,
        "k6",
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// K6 raw batch with dp4a activation quantization.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k6_batch_dp4a(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_quant_batch(
        cuda,
        "k6",
        BatchEngine::Dp4a,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        xq,
        xsc,
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// K6 raw batch on sm_80+ tensor cores.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k6_batch_mma(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_quant_batch(
        cuda,
        "k6",
        BatchEngine::Mma,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        xq,
        xsc,
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// K6 raw batch with two-term (14-bit; no residual buffers selects the single Q8 term) tensor cores.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k6_batch_mma_hilo(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_k_quant_batch(
        cuda,
        "k6",
        BatchEngine::MmaHilo,
        q_data,
        super_scales_f16,
        sub_scales,
        x,
        xq,
        xsc,
        xq2,
        xsc2,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
    )
}

/// Q4 raw batch, `f32` activations.
pub fn quant_matvec_q4_batch(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_raw(
        cuda,
        "q4",
        q_data,
        None,
        None,
        Some(scales_f16),
        x,
        None,
        None,
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::F32,
    )
}

/// Q4 raw batch with dp4a activation quantization.
pub fn quant_matvec_q4_batch_dp4a(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_raw(
        cuda,
        "q4",
        q_data,
        None,
        None,
        Some(scales_f16),
        x,
        Some(xq),
        Some(xsc),
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::Dp4a,
    )
}

/// Q4 raw batch on sm_80+ tensor cores.
pub fn quant_matvec_q4_batch_mma(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_raw(
        cuda,
        "q4",
        q_data,
        None,
        None,
        Some(scales_f16),
        x,
        Some(xq),
        Some(xsc),
        None,
        None,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::Mma,
    )
}

/// Q4 raw batch with two-term (14-bit; no residual buffers selects the single Q8 term) tensor cores.
pub fn quant_matvec_q4_batch_mma_hilo(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_raw(
        cuda,
        "q4",
        q_data,
        None,
        None,
        Some(scales_f16),
        x,
        Some(xq),
        Some(xsc),
        xq2,
        xsc2,
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::MmaHilo,
    )
}

/// Native `NVFP4` matvec: `y[r] = dot(W[r, ..], x[..])`, decoding E2M1 codes,
/// E4M3 scales (per 16), and `factor` directly in registers.
///
/// This is the whole-tensor form: one expert, no offset. A routed block holds a
/// stacked payload in one buffer per region and launches the same kernel at a
/// per-expert byte offset instead (`NativeExpertWeights::matvec`), because a
/// [`DeviceBuffer`] has no view type to hand this signature a slice.
pub fn nvfp4_matvec_f32(
    cuda: &Cuda,
    codes: &DeviceBuffer,
    scales: &DeviceBuffer,
    factor: f32,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    let op = "nvfp4_matvec_f32";
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if !cols.is_multiple_of(16) {
        return Err(CudaError::invalid(
            op,
            format!("cols {cols} must be a multiple of 16"),
        ));
    }
    require_dtype(op, codes, DType::U8, "codes")?;
    require_dtype(op, scales, DType::U8, "scales")?;
    require_dtype(op, x, DType::F32, "x")?;
    require_dtype(op, y, DType::F32, "y")?;
    let need_codes = rows
        .checked_mul(cols / 2)
        .ok_or_else(|| CudaError::invalid(op, "codes size overflows usize"))?;
    let need_scales = rows
        .checked_mul(cols / 16)
        .ok_or_else(|| CudaError::invalid(op, "scales size overflows usize"))?;
    require(op, codes, need_codes, "codes")?;
    require(op, scales, need_scales, "scales")?;
    require(op, x, cols, "x")?;
    require(op, y, rows, "y")?;

    let status = unsafe {
        ffi::mantleCudaNvfp4MatVecF32(
            codes.u8_const(op)?,
            scales.u8_const(op)?,
            factor,
            x.f32_const(op)?,
            y.f32_ptr(op)?,
            dim(op, "rows", rows)?,
            dim(op, "cols", cols)?,
            cuda.stream,
        )
    };
    check(status, op)
}

/// Native `MXFP8` matvec: `y[r] = dot(W[r, ..], x[..])`, decoding E4M3 codes
/// and E8M0 scales (per 32) directly in registers.
///
/// This is the whole-tensor form; see [`nvfp4_matvec_f32`] for why a routed
/// block launches the kernel at an offset instead.
pub fn mxfp8_matvec_f32(
    cuda: &Cuda,
    codes: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    mxfp_matvec_f32_impl(
        "mxfp8_matvec_f32",
        true,
        cuda,
        codes,
        scales,
        x,
        y,
        rows,
        cols,
    )
}

/// Native `MXFP4` matvec: `y[r] = dot(W[r, ..], x[..])`, decoding E2M1 nibbles
/// and E8M0 scales (per 32) directly in registers.
pub fn mxfp4_matvec_f32(
    cuda: &Cuda,
    codes: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    mxfp_matvec_f32_impl(
        "mxfp4_matvec_f32",
        false,
        cuda,
        codes,
        scales,
        x,
        y,
        rows,
        cols,
    )
}

fn mxfp_matvec_f32_impl(
    op: &'static str,
    is_fp8: bool,
    cuda: &Cuda,
    codes: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if !cols.is_multiple_of(32) {
        return Err(CudaError::invalid(
            op,
            format!("cols {cols} must be a multiple of 32"),
        ));
    }
    if !x.address().is_multiple_of(16) {
        return Err(CudaError::invalid(op, "x must be 16-byte aligned"));
    }
    require_dtype(op, codes, DType::U8, "codes")?;
    require_dtype(op, scales, DType::U8, "scales")?;
    require_dtype(op, x, DType::F32, "x")?;
    require_dtype(op, y, DType::F32, "y")?;
    let packed_cols = if is_fp8 { cols } else { cols / 2 };
    let need_codes = rows
        .checked_mul(packed_cols)
        .ok_or_else(|| CudaError::invalid(op, "codes size overflows usize"))?;
    let need_scales = rows
        .checked_mul(cols / 32)
        .ok_or_else(|| CudaError::invalid(op, "scales size overflows usize"))?;
    require(op, codes, need_codes, "codes")?;
    require(op, scales, need_scales, "scales")?;
    require(op, x, cols, "x")?;
    require(op, y, rows, "y")?;

    let status = unsafe {
        if is_fp8 {
            ffi::mantleCudaMxfp8MatVecF32(
                codes.u8_const(op)?,
                scales.u8_const(op)?,
                x.f32_const(op)?,
                y.f32_ptr(op)?,
                dim(op, "rows", rows)?,
                dim(op, "cols", cols)?,
                cuda.stream,
            )
        } else {
            ffi::mantleCudaMxfp4MatVecF32(
                codes.u8_const(op)?,
                scales.u8_const(op)?,
                x.f32_const(op)?,
                y.f32_ptr(op)?,
                dim(op, "rows", rows)?,
                dim(op, "cols", cols)?,
                cuda.stream,
            )
        }
    };
    check(status, op)
}

/// A level-table weight format kept packed on the device: bf16 scales per
/// `group` columns plus indices the kernels expand to int8 in registers.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum TableFormat {
    /// 16-byte blocks of 4-bit nq4 level indices; group 32, 64 or 128.
    Nq4 { group: usize },
    /// 52-byte super-blocks of 256 base-3 digits; group 64, 128 or 256.
    Tq { group: usize },
    /// 16-byte (`bits = 2`) or 24-byte (`bits = 3`) 64-weight cyclic trellis
    /// blocks in block-64 RHT basis; group 64 or 128.
    Tc { bits: u8, group: usize },
    /// 32-byte blocks of signed int8 weights with one f16 scale per 32-column block.
    Q8,
}

impl TableFormat {
    /// The device format for an `nq4-*`, `tq-*`, `tc{2,3}-*` or `q8` dtype.
    pub fn for_dtype(dtype: mcf::DType) -> Option<Self> {
        if dtype == mcf::DType::Q8 {
            Some(Self::Q8)
        } else if let Some(group) = mcf::nq_group(dtype) {
            Some(Self::Nq4 {
                group: group as usize,
            })
        } else if let Some(group) = mcf::tq_group(dtype) {
            Some(Self::Tq {
                group: group as usize,
            })
        } else {
            mcf::tc_params(dtype).map(|(bits, group)| Self::Tc {
                bits: bits as u8,
                group: group as usize,
            })
        }
    }

    /// Scale group in columns.
    pub fn group(self) -> usize {
        match self {
            Self::Nq4 { group } | Self::Tq { group } | Self::Tc { group, .. } => group,
            Self::Q8 => 32,
        }
    }

    /// Whether the weights live in block-64 RHT coordinates (`tc2`/`tc3`), so
    /// input activations must be transformed with `rht64_warp_forward` first.
    pub fn wants_rht64(self) -> bool {
        matches!(self, Self::Tc { .. })
    }

    /// Packed index bytes for `rows` rows of `blocks_per_row` 32-column blocks.
    pub fn data_bytes(self, rows: usize, blocks_per_row: usize) -> Option<usize> {
        let row_bytes = match self {
            Self::Nq4 { .. } => blocks_per_row.checked_mul(16)?,
            Self::Tq { .. } => blocks_per_row
                .div_ceil(8)
                .checked_mul(mcf::TQ_SUPER_BYTES)?,
            Self::Tc { bits, .. } => blocks_per_row
                .div_ceil(2)
                .checked_mul(mcf::tc_block_bytes(u32::from(bits)))?,
            Self::Q8 => blocks_per_row.checked_mul(32)?,
        };
        rows.checked_mul(row_bytes)
    }

    /// The kernels' `TABLE_*` code (`table_format.h`).
    pub(crate) fn code(self) -> i32 {
        match self {
            Self::Nq4 { .. } => 0,
            Self::Tq { .. } => 1,
            Self::Tc { bits: 2, .. } => 2,
            Self::Tc { bits: 3, .. } => 3,
            Self::Tc { .. } => -1,
            Self::Q8 => 4,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Nq4 { .. } => "nq4",
            Self::Tq { .. } => "tq",
            Self::Tc { bits: 2, .. } => "tc2",
            Self::Tc { bits: 3, .. } => "tc3",
            Self::Tc { .. } => "tc",
            Self::Q8 => "q8",
        }
    }

    pub(crate) fn group_valid(self) -> bool {
        match self {
            Self::Nq4 { group } => matches!(group, 32 | 64 | 128),
            Self::Tq { group } => matches!(group, 64 | 128 | 256),
            Self::Tc { bits, group } => matches!(bits, 2 | 3) && matches!(group, 64 | 128),
            Self::Q8 => true,
        }
    }
}

/// One raw level-table weight matrix and output buffer of a fused
/// multi-segment decode.
pub struct QuantTableSegment<'a> {
    /// Packed indices, [`TableFormat::data_bytes`] long.
    pub q: &'a DeviceBuffer,
    /// One bf16 scale per `format.group()` columns per row, stored as
    /// `f16`-typed bytes.
    pub scales: &'a DeviceBuffer,
    pub format: TableFormat,
    /// Output, `rows` elements; overwritten.
    pub y: &'a mut DeviceBuffer,
    /// Rows in this segment.
    pub rows: usize,
}

fn check_table_layout(
    operation: &'static str,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    format: TableFormat,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    if !format.group_valid() {
        return Err(CudaError::invalid(
            operation,
            format!(
                "{} group {} is not supported",
                format.name(),
                format.group()
            ),
        ));
    }
    let data_bytes = format
        .data_bytes(rows, blocks_per_row)
        .ok_or_else(|| CudaError::invalid(operation, "packed data size overflows"))?;
    check_packed_layout(
        operation,
        q_data,
        data_bytes,
        scales_bf16,
        "scales_bf16",
        rows * cols.div_ceil(format.group()),
        cols,
        blocks_per_row,
    )
}

/// Multi-segment raw level-table decode matvec: up to four matrices that share
/// one pre-quantized activation (see [`quant_decode_quantize_x`]) in one
/// launch. Segments may mix nq4 and tq.
///
/// The weights stay packed and are expanded to int8 in registers. The integer
/// dots are exact and the float fold follows the cached-int8
/// [`quant_decode_dp4a`] lane for lane, so the output matches it bit for bit.
pub fn quant_decode_table_dp4a_multi(
    cuda: &Cuda,
    segments: &mut [QuantTableSegment<'_>],
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    quant_decode_table_dp4a_multi_split(cuda, segments, None, xq, xs, cols, blocks_per_row)
}

/// Multi-segment raw level-table decode matvec with optional inline Q+gate
/// split on segment 0.
pub fn quant_decode_table_dp4a_multi_split(
    cuda: &Cuda,
    segments: &mut [QuantTableSegment<'_>],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantDecodeTableDp4a";
    if segments.is_empty() || segments.len() > MAX_DECODE_SEGS {
        return Err(CudaError::invalid(OP, "segments must hold 1..=6 entries"));
    }
    for (index, segment) in segments.iter().enumerate() {
        check_table_layout(
            OP,
            segment.q,
            segment.scales,
            segment.format,
            segment.rows,
            cols,
            blocks_per_row,
        )?;
        let y_needed = if index == 0 && split_q_gate.is_some() {
            segment.rows / 2
        } else {
            segment.rows
        };
        require(OP, segment.y, y_needed, "segment.y")?;
    }
    let (y2_ptrs, split_dims) = prepare_split_q_gate(OP, segments[0].rows, split_q_gate)?;
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;

    let mut q_ptrs = [std::ptr::null(); MAX_DECODE_SEGS];
    let mut s_ptrs = [std::ptr::null(); MAX_DECODE_SEGS];
    let mut y_ptrs = [std::ptr::null_mut(); MAX_DECODE_SEGS];
    let mut row_counts = [0i32; MAX_DECODE_SEGS];
    let mut formats = [0i32; MAX_DECODE_SEGS];
    let mut groups = [0i32; MAX_DECODE_SEGS];
    for (index, segment) in segments.iter().enumerate() {
        q_ptrs[index] = segment.q.u8_const(OP)?;
        s_ptrs[index] = segment.scales.u16_const(OP)?;
        y_ptrs[index] = segment.y.f32_ptr(OP)?;
        row_counts[index] = dim(OP, "segment.rows", segment.rows)?;
        formats[index] = segment.format.code();
        groups[index] = dim(OP, "segment.group", segment.format.group())?;
    }
    // SAFETY: every populated segment covers its checked layout, the pointer
    // arrays outlive the call, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeTableDp4a(
                q_ptrs.as_ptr(),
                s_ptrs.as_ptr(),
                y_ptrs.as_ptr(),
                y2_ptrs.as_ptr(),
                row_counts.as_ptr(),
                split_dims.as_ptr(),
                formats.as_ptr(),
                groups.as_ptr(),
                count(OP, "n_segs", segments.len())?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                cuda.sm_count() as i32,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `y = W * x` for a raw level-table layout with `f32` activations.
/// Bit-identical to [`quant_matvec_int8_blocks`] on the int8 expansion of the
/// same weights.
pub fn quant_matvec_table(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    format: TableFormat,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantMatVecTableF32";
    check_table_layout(OP, q_data, scales_bf16, format, rows, cols, blocks_per_row)?;
    require(OP, x, cols, "x")?;
    require(OP, y, rows, "y")?;
    // SAFETY: the layout and activation lengths are checked above and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecTableF32(
                q_data.u8_const(OP)?,
                scales_bf16.u16_const(OP)?,
                format.code(),
                dim(OP, "group", format.group())?,
                x.f32_const(OP)?,
                y.f32_ptr(OP)?,
                dim(OP, "rows", rows)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                dim(OP, "cols", cols)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Raw level-table batch with `f32` activations.
pub fn quant_matvec_table_batch(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    format: TableFormat,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecTableBatch";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_table_layout(op, q_data, scales_bf16, format, rows, cols, blocks_per_row)?;
    shape.validate(op, x, y, BatchEngine::F32)?;
    // SAFETY: the layout and activation lengths are checked above and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecTableBatch(
                q_data.u8_const(op)?,
                scales_bf16.u16_const(op)?,
                format.code(),
                dim(op, "group", format.group())?,
                x.f32_const(op)?,
                y.f32_ptr(op)?,
                dim(op, "rows", rows)?,
                dim(op, "n", n)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                cuda.stream,
            )
        },
        op,
    )
}

fn check_out_quant(
    op: &'static str,
    rows: usize,
    n: usize,
    out_quant: Option<(&mut DeviceBuffer, &mut DeviceBuffer)>,
) -> Result<(*mut i8, *mut f32), CudaError> {
    let Some((oxq, oxsc)) = out_quant else {
        return Ok((std::ptr::null_mut(), std::ptr::null_mut()));
    };
    if !rows.is_multiple_of(32) {
        return Err(CudaError::invalid(
            op,
            "epilogue quantization requires rows to be a multiple of 32",
        ));
    }
    require(op, oxq, n * rows, "out_xq")?;
    require(op, oxsc, n * (rows / 32), "out_xsc")?;
    Ok((oxq.i8_ptr(op)?, oxsc.f32_ptr(op)?))
}

/// Fused single-term tensor-core batch `y = act(x @ W_gate^T) * (x @ W_up^T)`
/// for raw K4 weights, optionally quantizing the activated epilogue into
/// `out_quant` for the following projection.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_k4_gate_up_act_batch_mma(
    cuda: &Cuda,
    q_gate: &DeviceBuffer,
    super_gate: &DeviceBuffer,
    sub_gate: &DeviceBuffer,
    q_up: &DeviceBuffer,
    super_up: &DeviceBuffer,
    sub_up: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    out_quant: Option<(&mut DeviceBuffer, &mut DeviceBuffer)>,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
    act: QuantActivation,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecK4GateUpActBatchMMA";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_k_layout(
        op,
        q_gate,
        super_gate,
        sub_gate,
        rows,
        cols,
        blocks_per_row,
        16,
    )?;
    check_k_layout(op, q_up, super_up, sub_up, rows, cols, blocks_per_row, 16)?;
    shape.validate(op, x, y, BatchEngine::MmaHilo)?;
    check_scratch(op, &shape, xq, xsc, None, None)?;
    let (out_xq_ptr, out_xsc_ptr) = check_out_quant(op, rows, n, out_quant)?;
    // SAFETY: both K4 layouts, activations, and scratch lengths are checked above.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecK4GateUpActBatchMMA(
                q_gate.u8_const(op)?,
                super_gate.u16_const(op)?,
                sub_gate.u8_const(op)?,
                q_up.u8_const(op)?,
                super_up.u16_const(op)?,
                sub_up.u8_const(op)?,
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xsc.f32_ptr(op)?,
                y.f32_ptr(op)?,
                out_xq_ptr,
                out_xsc_ptr,
                dim(op, "rows", rows)?,
                dim(op, "n", n)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                act.code(),
                cuda.stream,
            )
        },
        op,
    )
}

/// Fused single-term tensor-core batch `y = act(x @ W_gate^T) * (x @ W_up^T)`
/// for raw Q4 weights, optionally quantizing the activated epilogue into
/// `out_quant`.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_q4_gate_up_act_batch_mma(
    cuda: &Cuda,
    q_gate: &DeviceBuffer,
    scales_gate: &DeviceBuffer,
    q_up: &DeviceBuffer,
    scales_up: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    out_quant: Option<(&mut DeviceBuffer, &mut DeviceBuffer)>,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
    act: QuantActivation,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecQ4GateUpActBatchMMA";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_q4_layout(op, q_gate, scales_gate, rows, cols, blocks_per_row)?;
    check_q4_layout(op, q_up, scales_up, rows, cols, blocks_per_row)?;
    shape.validate(op, x, y, BatchEngine::MmaHilo)?;
    check_scratch(op, &shape, xq, xsc, None, None)?;
    let (out_xq_ptr, out_xsc_ptr) = check_out_quant(op, rows, n, out_quant)?;
    // SAFETY: both Q4 layouts, activations, and scratch lengths are checked above.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecQ4GateUpActBatchMMA(
                q_gate.u8_const(op)?,
                scales_gate.u16_const(op)?,
                q_up.u8_const(op)?,
                scales_up.u16_const(op)?,
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xsc.f32_ptr(op)?,
                y.f32_ptr(op)?,
                out_xq_ptr,
                out_xsc_ptr,
                dim(op, "rows", rows)?,
                dim(op, "n", n)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                act.code(),
                cuda.stream,
            )
        },
        op,
    )
}

/// Fused single-term tensor-core batch `y = act(x @ W_gate^T) * (x @ W_up^T)`
/// for raw level-table weights (`Nq4`, `Tq`, `Tc2`, `Tc3`), optionally
/// quantizing the activated epilogue into `out_quant`.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_table_gate_up_act_batch_mma(
    cuda: &Cuda,
    q_gate: &DeviceBuffer,
    scales_gate: &DeviceBuffer,
    q_up: &DeviceBuffer,
    scales_up: &DeviceBuffer,
    format: TableFormat,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    out_quant: Option<(&mut DeviceBuffer, &mut DeviceBuffer)>,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
    act: QuantActivation,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecTableGateUpActBatchMMA";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_table_layout(op, q_gate, scales_gate, format, rows, cols, blocks_per_row)?;
    check_table_layout(op, q_up, scales_up, format, rows, cols, blocks_per_row)?;
    shape.validate(op, x, y, BatchEngine::MmaHilo)?;
    check_scratch(op, &shape, xq, xsc, None, None)?;
    let (out_xq_ptr, out_xsc_ptr) = check_out_quant(op, rows, n, out_quant)?;
    // SAFETY: both table layouts, activations, and scratch lengths are checked above.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecTableGateUpActBatchMMA(
                q_gate.u8_const(op)?,
                scales_gate.u16_const(op)?,
                q_up.u8_const(op)?,
                scales_up.u16_const(op)?,
                format.code(),
                dim(op, "group", format.group())?,
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xsc.f32_ptr(op)?,
                y.f32_ptr(op)?,
                out_xq_ptr,
                out_xsc_ptr,
                dim(op, "rows", rows)?,
                dim(op, "n", n)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                act.code(),
                cuda.stream,
            )
        },
        op,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_aq4_mma_layout(
    op: &'static str,
    codes: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    bias_f16: &DeviceBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
    group: usize,
) -> Result<(), CudaError> {
    if group < 32 || !group.is_power_of_two() {
        return Err(CudaError::invalid(
            op,
            format!("aq4 MMA requires power-of-two group >= 32, got {group}"),
        ));
    }
    let need_codes = rows
        .checked_mul(blocks_per_row)
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| CudaError::invalid(op, "aq4 code buffer length overflows"))?;
    let groups_per_row = cols.div_ceil(group);
    let need_scales = rows
        .checked_mul(groups_per_row)
        .ok_or_else(|| CudaError::invalid(op, "aq4 scale length overflows"))?;
    if codes.dtype() != DType::U8 || codes.len() < need_codes {
        return Err(CudaError::invalid(
            op,
            format!("codes must be U8 with at least {need_codes} bytes"),
        ));
    }
    if scales_f16.dtype() != DType::F16 || scales_f16.len() < need_scales {
        return Err(CudaError::invalid(
            op,
            format!("scales must be F16 with at least {need_scales} elements"),
        ));
    }
    if bias_f16.dtype() != DType::F16 || bias_f16.len() < need_scales {
        return Err(CudaError::invalid(
            op,
            format!("bias must be F16 with at least {need_scales} elements"),
        ));
    }
    Ok(())
}

/// Raw `aq4` / `aq4m` tensor-core batched matmul (single-term Q8 when `xq2` is
/// `None`, or two-term 14-bit hi/lo when `xq2` and `xsc2` are provided).
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_aq4_batch_mma_hilo(
    cuda: &Cuda,
    codes: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    bias_f16: &DeviceBuffer,
    group: usize,
    form: mcf::AqForm,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecAq4BatchMMAHilo";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_aq4_mma_layout(
        op,
        codes,
        scales_f16,
        bias_f16,
        rows,
        cols,
        blocks_per_row,
        group,
    )?;
    shape.validate(op, x, y, BatchEngine::MmaHilo)?;
    check_scratch(op, &shape, xq, xsc, xq2.as_deref(), xsc2.as_deref())?;
    let (xq2_ptr, xsc2_ptr) = residual_ptrs(op, xq2, xsc2)?;
    // SAFETY: aq4 buffers, activations, and scratch lengths are checked above.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecAq4BatchMMAHilo(
                codes.u8_const(op)?,
                scales_f16.u16_const(op)?,
                bias_f16.u16_const(op)?,
                dim(op, "group", group)?,
                crate::aq::aq_form_code(form),
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xsc.f32_ptr(op)?,
                xq2_ptr,
                xsc2_ptr,
                y.f32_ptr(op)?,
                dim(op, "rows", rows)?,
                dim(op, "n", n)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                cuda.stream,
            )
        },
        op,
    )
}

/// Fused single-term tensor-core batch `y = act(x @ W_gate^T) * (x @ W_up^T)`
/// for raw `aq4` / `aq4m` weights, optionally quantizing the activated epilogue
/// into `out_quant`.
#[allow(clippy::too_many_arguments)]
pub fn quant_matvec_aq4_gate_up_act_batch_mma(
    cuda: &Cuda,
    codes_gate: &DeviceBuffer,
    scales_gate: &DeviceBuffer,
    bias_gate: &DeviceBuffer,
    codes_up: &DeviceBuffer,
    scales_up: &DeviceBuffer,
    bias_up: &DeviceBuffer,
    group: usize,
    form: mcf::AqForm,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    out_quant: Option<(&mut DeviceBuffer, &mut DeviceBuffer)>,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
    act: QuantActivation,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecAq4GateUpActBatchMMA";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_aq4_mma_layout(
        op,
        codes_gate,
        scales_gate,
        bias_gate,
        rows,
        cols,
        blocks_per_row,
        group,
    )?;
    check_aq4_mma_layout(
        op,
        codes_up,
        scales_up,
        bias_up,
        rows,
        cols,
        blocks_per_row,
        group,
    )?;
    shape.validate(op, x, y, BatchEngine::MmaHilo)?;
    check_scratch(op, &shape, xq, xsc, None, None)?;
    let (out_xq_ptr, out_xsc_ptr) = check_out_quant(op, rows, n, out_quant)?;
    // SAFETY: both aq4 matrices, activations, and scratch lengths are checked above.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecAq4GateUpActBatchMMA(
                codes_gate.u8_const(op)?,
                scales_gate.u16_const(op)?,
                bias_gate.u16_const(op)?,
                codes_up.u8_const(op)?,
                scales_up.u16_const(op)?,
                bias_up.u16_const(op)?,
                dim(op, "group", group)?,
                crate::aq::aq_form_code(form),
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xsc.f32_ptr(op)?,
                y.f32_ptr(op)?,
                out_xq_ptr,
                out_xsc_ptr,
                dim(op, "rows", rows)?,
                dim(op, "n", n)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                act.code(),
                cuda.stream,
            )
        },
        op,
    )
}

/// Raw level-table two-term (14-bit; no residual buffers selects the single Q8 term) tensor-core batch, bit-identical to the
/// cached-int8 [`quant_matvec_cached_batch_mma_hilo`].
pub fn quant_matvec_table_batch_mma_hilo(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    format: TableFormat,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: Option<&mut DeviceBuffer>,
    xsc2: Option<&mut DeviceBuffer>,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecTableBatchMMAHilo";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_table_layout(op, q_data, scales_bf16, format, rows, cols, blocks_per_row)?;
    shape.validate(op, x, y, BatchEngine::MmaHilo)?;
    check_scratch(op, &shape, xq, xsc, xq2.as_deref(), xsc2.as_deref())?;
    let (xq2_ptr, xsc2_ptr) = residual_ptrs(op, xq2, xsc2)?;
    // SAFETY: the layout, activation and scratch lengths are checked above
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecTableBatchMMAHilo(
                q_data.u8_const(op)?,
                scales_bf16.u16_const(op)?,
                format.code(),
                dim(op, "group", format.group())?,
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xsc.f32_ptr(op)?,
                xq2_ptr,
                xsc2_ptr,
                y.f32_ptr(op)?,
                dim(op, "rows", rows)?,
                dim(op, "n", n)?,
                dim(op, "cols", cols)?,
                dim(op, "blocks_per_row", blocks_per_row)?,
                cuda.stream,
            )
        },
        op,
    )
}

/// `y = W[row_offset..row_offset + rows, ..] * x` for BF16 weights and F32 activation.
pub fn small_bf16_matvec_f32_slice(
    cuda: &Cuda,
    w: &DeviceBuffer,
    row_offset: usize,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSmallBf16MatVecF32";
    require_dtype(OP, w, DType::BF16, "w")?;
    let end_row = row_offset
        .checked_add(rows)
        .ok_or_else(|| CudaError::invalid(OP, "row_offset + rows overflows usize"))?;
    let need = end_row
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "end_row * cols overflows usize"))?;
    let w_elem_offset = row_offset
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "row_offset * cols overflows usize"))?;
    require(OP, w, need, "w")?;
    require(OP, x, cols, "x")?;
    require(OP, y, rows, "y")?;
    // SAFETY: `w` covers `(row_offset + rows) * cols` BF16 elements, `x` and `y` cover `cols`/`rows`,
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaSmallBf16MatVecF32(
                w.typed_ptr(DType::BF16, OP)?.cast_const().cast(),
                w_elem_offset,
                x.f32_const(OP)?,
                y.f32_ptr(OP)?,
                dim(OP, "rows", rows)?,
                dim(OP, "cols", cols)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `y = W * x` for small BF16 matrices and an F32 activation.
pub fn small_bf16_matvec_f32(
    cuda: &Cuda,
    w: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    small_bf16_matvec_f32_slice(cuda, w, 0, x, y, rows, cols)
}

#[allow(clippy::too_many_arguments)]
fn check_small_mat2_bounds(
    op: &'static str,
    dtype: DType,
    w0: &DeviceBuffer,
    y0: &DeviceBuffer,
    rows0: usize,
    w1: &DeviceBuffer,
    y1: &DeviceBuffer,
    rows1: usize,
    x: &DeviceBuffer,
    n: usize,
    cols: usize,
) -> Result<(), CudaError> {
    require_dtype(op, w0, dtype, "w0")?;
    require_dtype(op, w1, dtype, "w1")?;
    let n0 = rows0
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(op, "rows0 * cols overflows usize"))?;
    let n1 = rows1
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(op, "rows1 * cols overflows usize"))?;
    let x_elems = n
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(op, "n * cols overflows usize"))?;
    let y0_elems = n
        .checked_mul(rows0)
        .ok_or_else(|| CudaError::invalid(op, "n * rows0 overflows usize"))?;
    let y1_elems = n
        .checked_mul(rows1)
        .ok_or_else(|| CudaError::invalid(op, "n * rows1 overflows usize"))?;
    require(op, w0, n0, "w0")?;
    require(op, w1, n1, "w1")?;
    require(op, x, x_elems, "x")?;
    require(op, y0, y0_elems, "y0")?;
    require(op, y1, y1_elems, "y1")?;
    Ok(())
}

/// Fused two-segment `y0 = W0 * x`, `y1 = W1 * x` for small BF16 matrices and shared F32 input.
#[allow(clippy::too_many_arguments)]
pub fn small_bf16_matvec2_f32(
    cuda: &Cuda,
    w0: &DeviceBuffer,
    y0: &mut DeviceBuffer,
    rows0: usize,
    w1: &DeviceBuffer,
    y1: &mut DeviceBuffer,
    rows1: usize,
    x: &DeviceBuffer,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSmallBf16MatVec2F32";
    check_small_mat2_bounds(OP, DType::BF16, w0, y0, rows0, w1, y1, rows1, x, 1, cols)?;
    // SAFETY: both weight buffers, outputs, and input cover their checked shapes and stream is live.
    check(
        unsafe {
            ffi::mantleCudaSmallBf16MatVec2F32(
                w0.typed_ptr(DType::BF16, OP)?.cast_const().cast(),
                y0.f32_ptr(OP)?,
                dim(OP, "rows0", rows0)?,
                w1.typed_ptr(DType::BF16, OP)?.cast_const().cast(),
                y1.f32_ptr(OP)?,
                dim(OP, "rows1", rows1)?,
                x.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused two-segment `y0[n, rows0] = x[n, cols] * W0^T`, `y1[n, rows1] = x[n, cols] * W1^T`
/// for small BF16 matrices sharing one F32 batched activation input.
#[allow(clippy::too_many_arguments)]
pub fn small_bf16_matmul2_f32(
    cuda: &Cuda,
    w0: &DeviceBuffer,
    y0: &mut DeviceBuffer,
    rows0: usize,
    w1: &DeviceBuffer,
    y1: &mut DeviceBuffer,
    rows1: usize,
    x: &DeviceBuffer,
    n: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSmallBf16MatMul2F32";
    check_small_mat2_bounds(OP, DType::BF16, w0, y0, rows0, w1, y1, rows1, x, n, cols)?;
    // SAFETY: weight, activation, and output buffers cover their checked shapes and stream is live.
    check(
        unsafe {
            ffi::mantleCudaSmallBf16MatMul2F32(
                w0.typed_ptr(DType::BF16, OP)?.cast_const().cast(),
                y0.f32_ptr(OP)?,
                dim(OP, "rows0", rows0)?,
                w1.typed_ptr(DType::BF16, OP)?.cast_const().cast(),
                y1.f32_ptr(OP)?,
                dim(OP, "rows1", rows1)?,
                x.f32_const(OP)?,
                dim(OP, "n", n)?,
                dim(OP, "cols", cols)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `y = W * x` for small F32 matrices and an F32 activation.
pub fn small_f32_matvec_f32(
    cuda: &Cuda,
    w: &DeviceBuffer,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSmallF32MatVecF32";
    require_dtype(OP, w, DType::F32, "w")?;
    let need = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows usize"))?;
    require(OP, w, need, "w")?;
    require(OP, x, cols, "x")?;
    require(OP, y, rows, "y")?;
    // SAFETY: `w` covers `rows * cols` F32 elements, `x` and `y` cover `cols`/`rows`,
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaSmallF32MatVecF32(
                w.f32_const(OP)?,
                x.f32_const(OP)?,
                y.f32_ptr(OP)?,
                dim(OP, "rows", rows)?,
                dim(OP, "cols", cols)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused two-segment `y0 = W0 * x`, `y1 = W1 * x` for small F32 matrices and shared F32 input.
#[allow(clippy::too_many_arguments)]
pub fn small_f32_matvec2_f32(
    cuda: &Cuda,
    w0: &DeviceBuffer,
    y0: &mut DeviceBuffer,
    rows0: usize,
    w1: &DeviceBuffer,
    y1: &mut DeviceBuffer,
    rows1: usize,
    x: &DeviceBuffer,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSmallF32MatVec2F32";
    check_small_mat2_bounds(OP, DType::F32, w0, y0, rows0, w1, y1, rows1, x, 1, cols)?;
    // SAFETY: both weight buffers, outputs, and input cover their checked shapes and stream is live.
    check(
        unsafe {
            ffi::mantleCudaSmallF32MatVec2F32(
                w0.f32_const(OP)?,
                y0.f32_ptr(OP)?,
                dim(OP, "rows0", rows0)?,
                w1.f32_const(OP)?,
                y1.f32_ptr(OP)?,
                dim(OP, "rows1", rows1)?,
                x.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused two-segment `y0[n, rows0] = x[n, cols] * W0^T`, `y1[n, rows1] = x[n, cols] * W1^T`
/// for small F32 matrices sharing one F32 batched activation input.
#[allow(clippy::too_many_arguments)]
pub fn small_f32_matmul2_f32(
    cuda: &Cuda,
    w0: &DeviceBuffer,
    y0: &mut DeviceBuffer,
    rows0: usize,
    w1: &DeviceBuffer,
    y1: &mut DeviceBuffer,
    rows1: usize,
    x: &DeviceBuffer,
    n: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSmallF32MatMul2F32";
    check_small_mat2_bounds(OP, DType::F32, w0, y0, rows0, w1, y1, rows1, x, n, cols)?;
    // SAFETY: weight, activation, and output buffers cover their checked shapes and stream is live.
    check(
        unsafe {
            ffi::mantleCudaSmallF32MatMul2F32(
                w0.f32_const(OP)?,
                y0.f32_ptr(OP)?,
                dim(OP, "rows0", rows0)?,
                w1.f32_const(OP)?,
                y1.f32_ptr(OP)?,
                dim(OP, "rows1", rows1)?,
                x.f32_const(OP)?,
                dim(OP, "n", n)?,
                dim(OP, "cols", cols)?,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // The decoders come from `mcf`, the crate that owns the format: a local copy
    // would make this test self-consistent instead of checking the kernels against
    // the reference decoders the CPU path uses.
    use mcf::{E2M1_VALUES, e4m3_to_f32, e8m0_to_f32};

    fn upload_u8(cuda: &Cuda, data: &[u8]) -> DeviceBuffer {
        let buf = cuda.alloc_u8(data.len()).expect("alloc u8");
        buf.upload_u8(cuda, data).expect("upload u8");
        buf
    }

    #[test]
    fn native_nvfp4_and_mxfp8_matvec_match_f32_reference() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let cuda = Cuda::new().expect("cuda device");
        let rows = 67usize;
        let cols = 544usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
        let d_x = cuda.alloc_from(&x).expect("upload x");

        let nv_codes: Vec<u8> = (0..rows * cols / 2)
            .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 5 + 1) & 0x0F) as u8)
            .collect();
        let nv_scales: Vec<u8> = (0..rows * cols / 16)
            .map(|i| if i % 3 == 0 { 0x38 } else { 0x30 })
            .collect();
        let factor = 0.375f32;
        let d_nv_codes = upload_u8(&cuda, &nv_codes);
        let d_nv_scales = upload_u8(&cuda, &nv_scales);
        let mut d_y = cuda.alloc_f32(rows).expect("alloc y");
        nvfp4_matvec_f32(
            &cuda,
            &d_nv_codes,
            &d_nv_scales,
            factor,
            &d_x,
            &mut d_y,
            rows,
            cols,
        )
        .expect("nvfp4_matvec_f32");
        let mut got = vec![0.0f32; rows];
        d_y.download(&cuda, &mut got).expect("download nv y");
        for r in 0..rows {
            let mut want = 0.0f32;
            for b in 0..(cols / 16) {
                let s = e4m3_to_f32(nv_scales[r * (cols / 16) + b]) * factor;
                for i in 0..8 {
                    let byte = nv_codes[r * (cols / 2) + b * 8 + i];
                    let lo = E2M1_VALUES[usize::from(byte & 0x0F)];
                    let hi = E2M1_VALUES[usize::from(byte >> 4)];
                    want += s * (lo * x[b * 16 + i * 2] + hi * x[b * 16 + i * 2 + 1]);
                }
            }
            assert!(
                (got[r] - want).abs() <= 1e-4,
                "NVFP4 row {r}: got {}, want {want}",
                got[r]
            );
        }

        let mx_codes: Vec<u8> = (0..rows * cols)
            .map(|i| match i % 5 {
                0 => 0x38,
                1 => 0x40,
                2 => 0xb8,
                3 => 0x05,
                _ => 0x30,
            })
            .collect();
        let mx_scales: Vec<u8> = (0..rows * cols / 32).map(|i| 125 + (i % 5) as u8).collect();
        let d_mx_codes = upload_u8(&cuda, &mx_codes);
        let d_mx_scales = upload_u8(&cuda, &mx_scales);
        mxfp8_matvec_f32(&cuda, &d_mx_codes, &d_mx_scales, &d_x, &mut d_y, rows, cols)
            .expect("mxfp8_matvec_f32");
        d_y.download(&cuda, &mut got).expect("download mx y");
        for r in 0..rows {
            let mut want = 0.0f32;
            for b in 0..(cols / 32) {
                let s = e8m0_to_f32(mx_scales[r * (cols / 32) + b]);
                for i in 0..32 {
                    let w = e4m3_to_f32(mx_codes[r * cols + b * 32 + i]);
                    want += w * s * x[b * 32 + i];
                }
            }
            assert!(
                (got[r] - want).abs() <= 1e-4,
                "MXFP8 row {r}: got {}, want {want}",
                got[r]
            );
        }

        // MXFP4: E2M1 nibbles (lo=even, hi=odd) + E8M0 scales per 32, including 0x00 subnormal.
        let mx4_codes: Vec<u8> = (0..rows * cols / 2)
            .map(|i| (((i * 11 + 3) & 0x0F) << 4) as u8 | ((i * 7 + 5) & 0x0F) as u8)
            .collect();
        let mx4_scales: Vec<u8> = (0..rows * cols / 32)
            .map(|i| {
                if i % 7 == 0 {
                    0x00
                } else {
                    125 + (i % 5) as u8
                }
            })
            .collect();
        let d_mx4_codes = upload_u8(&cuda, &mx4_codes);
        let d_mx4_scales = upload_u8(&cuda, &mx4_scales);
        mxfp4_matvec_f32(
            &cuda,
            &d_mx4_codes,
            &d_mx4_scales,
            &d_x,
            &mut d_y,
            rows,
            cols,
        )
        .expect("mxfp4_matvec_f32");
        d_y.download(&cuda, &mut got).expect("download mx4 y");
        for r in 0..rows {
            let mut want = 0.0f32;
            for b in 0..(cols / 32) {
                let s = e8m0_to_f32(mx4_scales[r * (cols / 32) + b]);
                for i in 0..16 {
                    let byte = mx4_codes[r * (cols / 2) + b * 16 + i];
                    let lo = E2M1_VALUES[usize::from(byte & 0x0F)];
                    let hi = E2M1_VALUES[usize::from(byte >> 4)];
                    want += s * (lo * x[b * 32 + i * 2] + hi * x[b * 32 + i * 2 + 1]);
                }
            }
            assert!(
                (got[r] - want).abs() <= 1e-4,
                "MXFP4 row {r}: got {}, want {want}",
                got[r]
            );
        }
    }

    #[test]
    fn k4_dp4a_matches_exact_and_multi_is_bit_identical() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let upload_k4 = |rows: usize, cols: usize, seed: usize| {
            let bpr = cols.div_ceil(32);
            let sbpr = bpr.div_ceil(8);
            let blocks = rows * bpr;
            let q: Vec<u8> = (0..blocks * 16)
                .map(|i| ((i.wrapping_mul(13) + seed) & 0xFF) as u8)
                .collect();
            let sub: Vec<u8> = (0..blocks)
                .map(|i| {
                    if (i + seed).is_multiple_of(19) {
                        0
                    } else {
                        ((i * 7 + seed) % 63 + 1) as u8
                    }
                })
                .collect();
            // f16 0.25 = 0x3400, 0.5 = 0x3800, 0.0 = 0x0000
            let sup: Vec<u16> = (0..rows * sbpr)
                .map(|i| match (i + seed) % 11 {
                    0 => 0x0000,
                    n if n.is_multiple_of(2) => 0x3400,
                    _ => 0x3800,
                })
                .collect();
            let d_q = cuda.alloc_u8(q.len()).expect("alloc q");
            d_q.upload_u8(&cuda, &q).expect("up q");
            let d_sup = cuda.alloc_f16(sup.len()).expect("alloc sup");
            let sup_bytes: Vec<u8> = sup.iter().flat_map(|v| v.to_le_bytes()).collect();
            d_sup.upload_bytes(&cuda, &sup_bytes).expect("up sup");
            let d_sub = cuda.alloc_u8(sub.len()).expect("alloc sub");
            d_sub.upload_u8(&cuda, &sub).expect("up sub");
            (d_q, d_sup, d_sub, bpr)
        };

        // Cover ROWS=1, ROWS=2, ROWS=4, whole blocks, remainder blocks (<16), and partial tail.
        for (rows, cols) in [(37, 77), (530, 160), (1050, 640)] {
            let (d_q, d_sup, d_sub, bpr) = upload_k4(rows, cols, rows + cols);
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.0625)
                .collect();
            let d_x = cuda.alloc_from(&x).expect("x");
            let mut d_xq = cuda.alloc_i8(bpr * 32).expect("xq");
            let mut d_xs = cuda.alloc_f32(bpr).expect("xs");
            quant_decode_quantize_x(&cuda, &mut d_xq, &mut d_xs, &d_x, cols, bpr)
                .expect("quantize x");

            let mut d_ref = cuda.alloc_f32(rows).expect("ref");
            quant_matvec_k4(
                &cuda, &d_q, &d_sup, &d_sub, &d_x, &mut d_ref, rows, bpr, cols,
            )
            .expect("exact k4");
            let mut d_got = cuda.alloc_f32(rows).expect("got");
            quant_decode_k4_dp4a(
                &cuda, &d_q, &d_sup, &d_sub, &d_xq, &d_xs, &mut d_got, rows, bpr, cols,
            )
            .expect("dp4a k4");

            let mut want = vec![0.0f32; rows];
            let mut got = vec![0.0f32; rows];
            d_ref.download(&cuda, &mut want).expect("dl ref");
            d_got.download(&cuda, &mut got).expect("dl got");
            let max_abs = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
            let max_err = want
                .iter()
                .zip(&got)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                max_err / max_abs <= 0.02,
                "k4 dp4a ({rows}x{cols}): max_err={max_err:.4e} max_abs={max_abs:.4e}"
            );
        }

        // Multi-segment bit-identity vs single launches, with row counts crossing 4-row boundaries.
        let cols = 576;
        let seg_rows = [515usize, 259, 603];
        let bpr = cols / 32;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
        let d_x = cuda.alloc_from(&x).expect("x");
        let mut d_xq = cuda.alloc_i8(bpr * 32).expect("xq");
        let mut d_xs = cuda.alloc_f32(bpr).expect("xs");
        quant_decode_quantize_x(&cuda, &mut d_xq, &mut d_xs, &d_x, cols, bpr).expect("qx");

        let mats: Vec<_> = seg_rows
            .iter()
            .enumerate()
            .map(|(i, &r)| upload_k4(r, cols, 100 + i * 17))
            .collect();
        let mut singles: Vec<Vec<f32>> = Vec::new();
        for (i, &r) in seg_rows.iter().enumerate() {
            let mut d_y = cuda.alloc_f32(r).expect("y");
            quant_decode_k4_dp4a(
                &cuda, &mats[i].0, &mats[i].1, &mats[i].2, &d_xq, &d_xs, &mut d_y, r, bpr, cols,
            )
            .expect("single");
            let mut out = vec![0.0f32; r];
            d_y.download(&cuda, &mut out).expect("dl single");
            singles.push(out);
        }
        let mut y0 = cuda.alloc_f32(seg_rows[0]).expect("y0");
        let mut y1 = cuda.alloc_f32(seg_rows[1]).expect("y1");
        let mut y2 = cuda.alloc_f32(seg_rows[2]).expect("y2");
        let mut segs = [
            QuantK4Segment {
                q: &mats[0].0,
                super_scales: &mats[0].1,
                sub_scales: &mats[0].2,
                y: &mut y0,
                rows: seg_rows[0],
            },
            QuantK4Segment {
                q: &mats[1].0,
                super_scales: &mats[1].1,
                sub_scales: &mats[1].2,
                y: &mut y1,
                rows: seg_rows[1],
            },
            QuantK4Segment {
                q: &mats[2].0,
                super_scales: &mats[2].1,
                sub_scales: &mats[2].2,
                y: &mut y2,
                rows: seg_rows[2],
            },
        ];
        quant_decode_k4_dp4a_multi(&cuda, &mut segs, &d_xq, &d_xs, cols, bpr).expect("multi");
        for (i, (y, want)) in [y0, y1, y2].into_iter().zip(&singles).enumerate() {
            let mut got = vec![0.0f32; want.len()];
            y.download(&cuda, &mut got).expect("dl multi");
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "segment {i} multi vs single mismatch"
            );
        }
    }

    /// A level-table matrix on the device beside the cached-int8 expansion the
    /// CPU would have built from the same payload.
    struct TableCase {
        rows: usize,
        format: TableFormat,
        bpr: usize,
        q: DeviceBuffer,
        scales: DeviceBuffer,
        cached_q: DeviceBuffer,
        cached_scales: DeviceBuffer,
        /// Every code the format can hold appears in the packed data: all 16
        /// nq4 nibbles, or all 256 tq byte values (the out-of-range ones
        /// above 242 included).
        covers_all_codes: bool,
    }

    fn nq4(group: usize) -> TableFormat {
        TableFormat::Nq4 { group }
    }

    fn tq(group: usize) -> TableFormat {
        TableFormat::Tq { group }
    }

    fn table_case(
        cuda: &Cuda,
        format: TableFormat,
        rows: usize,
        cols: usize,
        seed: usize,
    ) -> TableCase {
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + seed * 13) % 97) as f32 - 48.0) * 0.045)
            .collect();
        let group = format.group() as u32;
        let shape = [rows as u64, cols as u64];
        let (dtype, mut payload, data_off) = match format {
            TableFormat::Nq4 { .. } => {
                let (dtype, payload) =
                    mcf::encode_nq_tensor(&src, rows, cols, group).expect("encode nq4");
                let layout = mcf::nq_payload_layout_for(&shape, dtype).expect("nq4 layout");
                (dtype, payload, layout.data_off as usize)
            }
            TableFormat::Tq { .. } => {
                let (dtype, payload) =
                    mcf::encode_tq_tensor(&src, rows, cols, group).expect("encode tq");
                let layout = mcf::tq_payload_layout_for(&shape, dtype).expect("tq layout");
                (dtype, payload, layout.data_off as usize)
            }
            TableFormat::Tc { .. } => unreachable!("tc* has its own RHT-64 parity suite"),
            TableFormat::Q8 => {
                let payload = mcf::encode_q_tensor(&src, rows, cols, 8).expect("encode q8");
                let bpr = cols.div_ceil(32);
                let scale_bytes = rows * bpr * 2;
                let data_off = (scale_bytes + 63) & !63;
                (mcf::DType::Q8, payload, data_off)
            }
        };
        let bpr = cols.div_ceil(32);
        let data_bytes = format.data_bytes(rows, bpr).expect("data bytes");
        if let TableFormat::Tq { .. } = format {
            // The encoder writes only in-range bytes; a stream over every byte
            // value exercises each digit position and the 243..=255 bytes.
            for (i, byte) in payload[data_off..data_off + data_bytes]
                .iter_mut()
                .enumerate()
            {
                *byte = ((i * 167 + seed * 61) % 256) as u8;
            }
        }
        let data = &payload[data_off..data_off + data_bytes];
        let covers_all_codes = match format {
            TableFormat::Nq4 { .. } => {
                let mut seen = 0u16;
                for &byte in data {
                    seen |= 1 << (byte & 0x0F);
                    seen |= 1 << (byte >> 4);
                }
                seen == 0xFFFF
            }
            TableFormat::Tq { .. } => {
                let mut seen = [false; 256];
                for &byte in data {
                    seen[usize::from(byte)] = true;
                }
                seen.iter().all(|&s| s)
            }
            TableFormat::Tc { .. } => unreachable!("tc* has its own RHT-64 parity suite"),
            TableFormat::Q8 => true,
        };
        let built = mantle_kernels::gemm::quant::build_quant_cache(
            &mantle_kernels::gemm::quant::QuantMat {
                rows,
                cols,
                dtype,
                raw: &payload,
                cache: None,
                packed4x8: None,
            },
        )
        .expect("cached expansion");
        let q = upload_u8(cuda, data);
        let scale_count = rows * cols.div_ceil(format.group());
        let scales = cuda.alloc_f16(scale_count).expect("alloc scales");
        scales
            .upload_bytes(cuda, &payload[..scale_count * 2])
            .expect("upload scales");
        let cached_q = cuda.alloc_i8(built.q.len()).expect("alloc cached q");
        cached_q.upload_i8(cuda, &built.q).expect("upload cached q");
        let cached_scales = cuda
            .alloc_from(&built.scales)
            .expect("upload cached scales");
        TableCase {
            rows,
            format,
            bpr,
            q,
            scales,
            cached_q,
            cached_scales,
            covers_all_codes,
        }
    }

    fn quantized_activation(cuda: &Cuda, cols: usize, bpr: usize) -> (DeviceBuffer, DeviceBuffer) {
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 11 % 37) as f32 - 18.0) * 0.07)
            .collect();
        let d_x = cuda.alloc_from(&x).expect("x");
        let mut xq = cuda.alloc_i8(bpr * 32).expect("xq");
        let mut xs = cuda.alloc_f32(bpr).expect("xs");
        quant_decode_quantize_x(cuda, &mut xq, &mut xs, &d_x, cols, bpr).expect("quantize x");
        (xq, xs)
    }

    fn download(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        buffer.download(cuda, &mut out).expect("download");
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn table_decode_matches_cached_int8_decode_bit_for_bit() {
        let cuda = Cuda::new().expect("cuda device");
        // 70 and 1056 columns cover a partial last block and a 16-block step
        // plus remainder; each group size appears with a ragged group count,
        // and tq rows end in partial super-blocks.
        for (format, rows, cols) in [
            (nq4(32), 37usize, 64usize),
            (nq4(64), 37, 576),
            (nq4(32), 21, 70),
            (nq4(128), 29, 1056),
            (nq4(64), 16, 96),
            (tq(64), 37, 576),
            (tq(128), 21, 70),
            (tq(256), 29, 1056),
            (tq(64), 16, 96),
            (tq(256), 7, 256),
        ] {
            let case = table_case(&cuda, format, rows, cols, 1);
            assert!(
                case.covers_all_codes,
                "{format:?} fixture must use every code"
            );
            let other = table_case(&cuda, format, rows, cols, 2);
            let (xq, xs) = quantized_activation(&cuda, cols, case.bpr);

            let mut want = cuda.alloc_f32(rows).expect("want");
            quant_decode_dp4a(
                &cuda,
                &case.cached_q,
                &case.cached_scales,
                &xq,
                &xs,
                &mut want,
                rows,
                case.bpr,
                cols,
            )
            .expect("cached decode");
            let mut got = cuda.alloc_f32(rows).expect("got");
            quant_decode_table_dp4a_multi(
                &cuda,
                &mut [QuantTableSegment {
                    q: &case.q,
                    scales: &case.scales,
                    format,
                    y: &mut got,
                    rows,
                }],
                &xq,
                &xs,
                cols,
                case.bpr,
            )
            .expect("table decode");
            let mut wrong = cuda.alloc_f32(rows).expect("wrong");
            quant_decode_dp4a(
                &cuda,
                &other.cached_q,
                &other.cached_scales,
                &xq,
                &xs,
                &mut wrong,
                rows,
                case.bpr,
                cols,
            )
            .expect("wrong-input decode");

            let want = download(&cuda, &want, rows);
            let got = download(&cuda, &got, rows);
            let wrong = download(&cuda, &wrong, rows);
            let residual = max_abs_diff(&got, &want);
            let wrong_err = max_abs_diff(&got, &wrong);
            println!(
                "{format:?} decode {rows}x{cols}: residual {residual:.3e}, wrong-input error {wrong_err:.3e}"
            );
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{format:?} decode must equal the cached-int8 decode"
            );
            assert!(wrong_err > 1e-2, "the gate must see a different matrix");
        }
    }

    #[test]
    fn table_decode_multi_matches_single_launches() {
        let cuda = Cuda::new().expect("cuda device");
        let cols = 576;
        // One launch may mix formats: each warp branches on its own segment.
        let cases: Vec<TableCase> = [
            (515usize, nq4(32)),
            (259, tq(64)),
            (603, nq4(128)),
            (130, tq(256)),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(rows, format))| table_case(&cuda, format, rows, cols, 3 + i))
        .collect();
        let bpr = cols / 32;
        let (xq, xs) = quantized_activation(&cuda, cols, bpr);
        let mut singles = Vec::new();
        for case in &cases {
            let mut y = cuda.alloc_f32(case.rows).expect("y");
            quant_decode_table_dp4a_multi(
                &cuda,
                &mut [QuantTableSegment {
                    q: &case.q,
                    scales: &case.scales,
                    format: case.format,
                    y: &mut y,
                    rows: case.rows,
                }],
                &xq,
                &xs,
                cols,
                bpr,
            )
            .expect("single");
            singles.push(download(&cuda, &y, case.rows));
        }
        let mut outs: Vec<DeviceBuffer> = cases
            .iter()
            .map(|case| cuda.alloc_f32(case.rows).expect("out"))
            .collect();
        let mut segments: Vec<QuantTableSegment<'_>> = cases
            .iter()
            .zip(outs.iter_mut())
            .map(|(case, y)| QuantTableSegment {
                q: &case.q,
                scales: &case.scales,
                format: case.format,
                y,
                rows: case.rows,
            })
            .collect();
        quant_decode_table_dp4a_multi(&cuda, &mut segments, &xq, &xs, cols, bpr).expect("multi");
        drop(segments);
        for ((case, out), want) in cases.iter().zip(&outs).zip(&singles) {
            let got = download(&cuda, out, case.rows);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "multi launch must equal single launches"
            );
        }
    }

    #[test]
    fn table_batch_matches_cached_int8_batch() {
        let cuda = Cuda::new().expect("cuda device");
        for (format, rows, cols, n) in [
            (nq4(32), 45usize, 96usize, 5usize),
            (nq4(64), 70, 576, 40),
            (nq4(128), 33, 256, 17),
            (nq4(32), 21, 70, 3),
            (nq4(32), 45, 96, 1),
            (tq(64), 45, 96, 5),
            (tq(128), 70, 576, 40),
            (tq(256), 33, 256, 17),
            (tq(64), 21, 70, 3),
            (tq(256), 70, 1056, 1),
        ] {
            let case = table_case(&cuda, format, rows, cols, 5);
            let other = table_case(&cuda, format, rows, cols, 6);
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i * 5 % 41) as f32 - 20.0) * 0.03)
                .collect();
            let d_x = cuda.alloc_from(&x).expect("x");

            let mut want = cuda.alloc_f32(n * rows).expect("want");
            quant_matvec_cached_batch(
                &cuda,
                &case.cached_q,
                &case.cached_scales,
                &d_x,
                &mut want,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("cached batch");
            let mut got = cuda.alloc_f32(n * rows).expect("got");
            quant_matvec_table_batch(
                &cuda,
                &case.q,
                &case.scales,
                format,
                &d_x,
                &mut got,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("table batch");
            let mut wrong = cuda.alloc_f32(n * rows).expect("wrong");
            quant_matvec_cached_batch(
                &cuda,
                &other.cached_q,
                &other.cached_scales,
                &d_x,
                &mut wrong,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("wrong-input batch");
            let want = download(&cuda, &want, n * rows);
            let got = download(&cuda, &got, n * rows);
            let wrong = download(&cuda, &wrong, n * rows);
            let residual = max_abs_diff(&got, &want);
            let wrong_err = max_abs_diff(&got, &wrong);
            println!(
                "{format:?} batch f32 {rows}x{cols} n{n}: residual {residual:.3e}, wrong-input error {wrong_err:.3e}"
            );
            assert_eq!(residual, 0.0, "f32 batch must equal the cached batch");
            assert!(wrong_err > 1e-2, "the gate must see a different matrix");

            assert!(
                case.covers_all_codes,
                "{format:?} fixture must use every code"
            );
            if !quant_batch_mma_supported(&cuda) || cols != case.bpr * 32 {
                println!(
                    "{format:?} batch hilo {rows}x{cols} n{n}: skipped (no tensor-core support or ragged last block)"
                );
                continue;
            }
            let scratch = |len: usize| cuda.alloc_i8(len).expect("i8 scratch");
            let fscratch = |len: usize| cuda.alloc_f32(len).expect("f32 scratch");
            let (mut xq, mut xsc, mut xq2, mut xsc2) = (
                scratch(n * cols),
                fscratch(n * case.bpr),
                scratch(n * cols),
                fscratch(n * case.bpr),
            );
            let mut want_hilo = cuda.alloc_f32(n * rows).expect("want hilo");
            quant_matvec_cached_batch_mma_hilo(
                &cuda,
                &case.cached_q,
                &case.cached_scales,
                &d_x,
                &mut xq,
                &mut xsc,
                Some(&mut xq2),
                Some(&mut xsc2),
                &mut want_hilo,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("cached hilo");
            let mut got_hilo = cuda.alloc_f32(n * rows).expect("got hilo");
            quant_matvec_table_batch_mma_hilo(
                &cuda,
                &case.q,
                &case.scales,
                format,
                &d_x,
                &mut xq,
                &mut xsc,
                Some(&mut xq2),
                Some(&mut xsc2),
                &mut got_hilo,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("table hilo");
            let want_hilo = download(&cuda, &want_hilo, n * rows);
            let got_hilo = download(&cuda, &got_hilo, n * rows);
            let hilo_residual = max_abs_diff(&got_hilo, &want_hilo);
            println!(
                "{format:?} batch hilo {rows}x{cols} n{n}: residual {hilo_residual:.3e}, wrong-input error {:.3e}",
                max_abs_diff(&got_hilo, &wrong)
            );
            assert_eq!(hilo_residual, 0.0, "hilo must equal the cached hilo");
            assert!(
                max_abs_diff(&got_hilo, &wrong) > 1e-2,
                "the hilo gate must see a different matrix"
            );
        }
    }

    /// A single Q8 activation term against the f32-activation batch, with the
    /// two-term split beside it so the cost of the dropped residual is visible,
    /// and a different matrix to show the bound separates right from wrong.
    ///
    /// The row counts straddle the width at which the kernel switches to its
    /// wider activation tile.
    #[test]
    fn single_term_activations_stay_within_the_q8_bound() {
        let cuda = Cuda::new().expect("cuda device");
        if !quant_batch_mma_supported(&cuda) {
            println!("single-term check skipped: no tensor-core support");
            return;
        }
        for (format, n) in [(nq4(32), 70usize), (nq4(32), 300), (tq(64), 300)] {
            single_term_case(&cuda, format, n);
        }
    }

    fn single_term_case(cuda: &Cuda, format: TableFormat, n: usize) {
        let (rows, cols) = (192usize, 1024usize);
        let case = table_case(cuda, format, rows, cols, 11);
        let other = table_case(cuda, format, rows, cols, 12);
        let x: Vec<f32> = (0..n * cols)
            .map(|i| (((i * 7919) % 2003) as f32 / 1001.5 - 1.0) * (1.0 + (i % 97) as f32 * 0.05))
            .collect();
        let d_x = cuda.alloc_from(&x).expect("x");
        let batch = |q: &DeviceBuffer, scales: &DeviceBuffer| {
            let mut y = cuda.alloc_f32(n * rows).expect("y");
            quant_matvec_cached_batch(cuda, q, scales, &d_x, &mut y, rows, n, cols, case.bpr)
                .expect("exact batch");
            download(cuda, &y, n * rows)
        };
        let exact = batch(&case.cached_q, &case.cached_scales);
        let wrong = batch(&other.cached_q, &other.cached_scales);
        let scratch = |len: usize| cuda.alloc_i8(len).expect("i8 scratch");
        let fscratch = |len: usize| cuda.alloc_f32(len).expect("f32 scratch");
        let (mut xq, mut xsc) = (scratch(n * cols), fscratch(n * case.bpr));
        let (mut xq2, mut xsc2) = (scratch(n * cols), fscratch(n * case.bpr));
        let mut run = |two_term: bool| {
            let mut y = cuda.alloc_f32(n * rows).expect("y");
            let (r2, s2) = if two_term {
                (Some(&mut xq2), Some(&mut xsc2))
            } else {
                (None, None)
            };
            quant_matvec_table_batch_mma_hilo(
                cuda,
                &case.q,
                &case.scales,
                format,
                &d_x,
                &mut xq,
                &mut xsc,
                r2,
                s2,
                &mut y,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("mma batch");
            download(cuda, &y, n * rows)
        };
        let two = run(true);
        let one = run(false);
        let scale = exact.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let two_err = max_abs_diff(&two, &exact) / scale;
        let one_err = max_abs_diff(&one, &exact) / scale;
        let wrong_err = max_abs_diff(&one, &wrong) / scale;
        println!(
            "{format:?} n{n} relative to the largest output: two-term {two_err:.3e}, single-term {one_err:.3e}, wrong matrix {wrong_err:.3e}"
        );
        assert!(
            one_err < 1e-2,
            "single-term error {one_err:e} is past the Q8 bound"
        );
        assert!(
            two_err < one_err / 4.0,
            "the residual term must tighten the result"
        );
        assert!(
            wrong_err > 10.0 * one_err,
            "the bound must separate a wrong matrix"
        );
    }

    #[test]
    fn table_exact_matvec_matches_cached_exact_matvec_bit_for_bit() {
        let cuda = Cuda::new().expect("cuda device");
        // 70 columns leave a partial last block; the others cover each group.
        for (format, rows, cols) in [
            (nq4(32), 37usize, 64usize),
            (nq4(64), 37, 576),
            (nq4(32), 21, 70),
            (nq4(128), 29, 1056),
            (tq(64), 37, 576),
            (tq(128), 21, 70),
            (tq(256), 29, 1056),
        ] {
            let case = table_case(&cuda, format, rows, cols, 7);
            let other = table_case(&cuda, format, rows, cols, 8);
            assert!(
                case.covers_all_codes,
                "{format:?} fixture must use every code"
            );
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 11 % 37) as f32 - 18.0) * 0.07)
                .collect();
            let d_x = cuda.alloc_from(&x).expect("x");
            let mut want = cuda.alloc_f32(rows).expect("want");
            quant_matvec_int8_blocks(
                &cuda,
                &case.cached_q,
                &case.cached_scales,
                &d_x,
                &mut want,
                rows,
                case.bpr,
                cols,
            )
            .expect("cached exact");
            let mut wrong = cuda.alloc_f32(rows).expect("wrong");
            quant_matvec_int8_blocks(
                &cuda,
                &other.cached_q,
                &other.cached_scales,
                &d_x,
                &mut wrong,
                rows,
                case.bpr,
                cols,
            )
            .expect("wrong-input exact");
            let mut got = cuda.alloc_f32(rows).expect("got");
            quant_matvec_table(
                &cuda,
                &case.q,
                &case.scales,
                format,
                &d_x,
                &mut got,
                rows,
                case.bpr,
                cols,
            )
            .expect("table exact");
            let want = download(&cuda, &want, rows);
            let got = download(&cuda, &got, rows);
            let wrong = download(&cuda, &wrong, rows);
            let residual = max_abs_diff(&got, &want);
            let wrong_err = max_abs_diff(&got, &wrong);
            println!(
                "{format:?} exact {rows}x{cols}: residual {residual:.3e}, wrong-input error {wrong_err:.3e}"
            );
            assert_eq!(
                residual, 0.0,
                "{format:?} exact must equal the cached exact kernel"
            );
            assert!(wrong_err > 1e-2, "the gate must see a different matrix");
        }
    }

    /// Every (code, position) pair through the device level table against
    /// `mcf::NQ4_LEVELS`. Row r holds code (r + e) % 16 at element e and the
    /// activations are all distinct, so a wrong level, a swapped byte
    /// position or a nibble mix-up changes the dot of some row.
    #[test]
    fn nq4_level_table_decodes_every_code_and_position_like_the_host_table() {
        let cuda = Cuda::new().expect("cuda device");
        let rows = 16usize;
        let cols = 64usize;
        let code = |r: usize, e: usize| (r + e) % 16;
        let data: Vec<u8> = (0..rows)
            .flat_map(|r| {
                (0..cols / 2).map(move |i| (code(r, 2 * i) | (code(r, 2 * i + 1) << 4)) as u8)
            })
            .collect();
        let groups = cols / 32;
        let scales_bytes: Vec<u8> = (0..rows * groups)
            .flat_map(|_| 0x3F80u16.to_le_bytes())
            .collect();
        let q = upload_u8(&cuda, &data);
        let scales = cuda.alloc_f16(rows * groups).expect("scales");
        scales.upload_bytes(&cuda, &scales_bytes).expect("upload");
        let x: Vec<f32> = (0..cols).map(|e| (e + 1) as f32).collect();
        let d_x = cuda.alloc_from(&x).expect("x");
        let mut y = cuda.alloc_f32(rows).expect("y");
        quant_matvec_table(
            &cuda,
            &q,
            &scales,
            nq4(32),
            &d_x,
            &mut y,
            rows,
            cols / 32,
            cols,
        )
        .expect("matvec");
        let got = download(&cuda, &y, rows);
        for (r, value) in got.iter().enumerate() {
            let want: i32 = (0..cols)
                .map(|e| i32::from(mcf::NQ4_LEVELS[code(r, e)]) * (e as i32 + 1))
                .sum();
            assert_eq!(*value, want as f32, "row {r}");
        }
    }

    /// The tq digit decode against `mcf::decode_tq_super` for every byte value
    /// at every byte position of a super-block. Row r holds byte
    /// (r * 53 + j * 7) % 256 at position j and the activations are distinct
    /// integers, so a wrong digit, phase or run offset changes some row's dot.
    /// Both the per-element (exact) and the 16-element run (batch) decode are
    /// checked; with unit scales and integer activations both are exact.
    #[test]
    fn tq_digits_decode_every_byte_and_position_like_the_host_decoder() {
        let cuda = Cuda::new().expect("cuda device");
        let rows = 16usize;
        let cols = mcf::TQ_SUPER_SIZE;
        let byte = |r: usize, j: usize| ((r * 53 + j * 7) % 256) as u8;
        let data: Vec<u8> = (0..rows)
            .flat_map(|r| (0..mcf::TQ_SUPER_BYTES).map(move |j| byte(r, j)))
            .collect();
        let mut seen = [false; 256];
        for &b in &data {
            seen[usize::from(b)] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "fixture must hold every byte value"
        );
        let format = tq(64);
        let groups = cols / format.group();
        let scales_bytes: Vec<u8> = (0..rows * groups)
            .flat_map(|_| 0x3F80u16.to_le_bytes())
            .collect();
        let q = upload_u8(&cuda, &data);
        let scales = cuda.alloc_f16(rows * groups).expect("scales");
        scales.upload_bytes(&cuda, &scales_bytes).expect("upload");
        let x: Vec<f32> = (0..cols).map(|e| (e + 1) as f32).collect();
        let want: Vec<f32> = data
            .as_chunks::<{ mcf::TQ_SUPER_BYTES }>()
            .0
            .iter()
            .map(|super_block| {
                let mut digits = [0i8; mcf::TQ_SUPER_SIZE];
                mcf::decode_tq_super(&mut digits, super_block);
                digits
                    .iter()
                    .enumerate()
                    .map(|(e, &t)| i32::from(t) * (e as i32 + 1))
                    .sum::<i32>() as f32
            })
            .collect();

        let d_x = cuda.alloc_from(&x).expect("x");
        let mut y = cuda.alloc_f32(rows).expect("y");
        quant_matvec_table(
            &cuda,
            &q,
            &scales,
            format,
            &d_x,
            &mut y,
            rows,
            cols / 32,
            cols,
        )
        .expect("exact matvec");
        assert_eq!(download(&cuda, &y, rows), want, "per-element decode");

        let n = 2;
        let xn: Vec<f32> = x.iter().chain(&x).copied().collect();
        let d_xn = cuda.alloc_from(&xn).expect("xn");
        let mut yn = cuda.alloc_f32(n * rows).expect("yn");
        quant_matvec_table_batch(
            &cuda,
            &q,
            &scales,
            format,
            &d_xn,
            &mut yn,
            rows,
            n,
            cols,
            cols / 32,
        )
        .expect("batch");
        let got = download(&cuda, &yn, n * rows);
        for (token, chunk) in got.chunks(rows).enumerate() {
            assert_eq!(
                chunk,
                want.as_slice(),
                "16-element run decode, token {token}"
            );
        }
    }

    #[test]
    fn dp4a_multi_six_segments_and_fused_q_gate_split_match_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let cols = 72usize;
        let bpr = cols.div_ceil(32);
        let n_head = 3usize;
        let head_dim = 8usize;
        // Seg 0 has interleaved [n_head, 2 * head_dim] = 48 rows (Q + gate).
        let seg_rows = [n_head * 2 * head_dim, 16, 12, 20, 8, 10];
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let d_x = cuda.alloc_from(&x).expect("x");
        let mut d_xq = cuda.alloc_i8(bpr * 32).expect("xq");
        let mut d_xs = cuda.alloc_f32(bpr).expect("xs");
        quant_decode_quantize_x(&cuda, &mut d_xq, &mut d_xs, &d_x, cols, bpr).expect("qx");

        let mats: Vec<(DeviceBuffer, DeviceBuffer)> = seg_rows
            .iter()
            .enumerate()
            .map(|(s, &rows)| {
                let q: Vec<i8> = (0..rows * bpr * 32)
                    .map(|i| (((i * 7 + s * 13 + 3) % 127) as i32 - 63) as i8)
                    .collect();
                let sc: Vec<f32> = (0..rows * bpr)
                    .map(|i| 0.02 + ((i * 11 + s * 5) % 19) as f32 * 0.01)
                    .collect();
                let dq = cuda.alloc_i8(q.len()).expect("dq");
                dq.upload_i8(&cuda, &q).expect("up q");
                let ds = cuda.alloc_from(&sc).expect("ds");
                (dq, ds)
            })
            .collect();

        // Reference: unfused q_fused projection + split_fused_q_gate + 5 separate outputs.
        let mut ref_outs: Vec<DeviceBuffer> = seg_rows
            .iter()
            .map(|&r| cuda.alloc_f32(r).expect("ref_y"))
            .collect();
        let mut ref_segs: Vec<QuantSegment<'_>> = mats
            .iter()
            .zip(ref_outs.iter_mut())
            .zip(seg_rows.iter())
            .map(|(((q, sc), y), &rows)| QuantSegment {
                q,
                scales: sc,
                y,
                rows,
            })
            .collect();
        quant_decode_dp4a_multi(&cuda, &mut ref_segs, &d_xq, &d_xs, cols, bpr).expect("ref multi");
        let mut want_q = cuda.alloc_f32(n_head * head_dim).expect("want_q");
        let mut want_gate = cuda.alloc_f32(n_head * head_dim).expect("want_gate");
        crate::split_fused_q_gate(
            &cuda,
            &mut want_q,
            &mut want_gate,
            &ref_outs[0],
            n_head,
            head_dim,
        )
        .expect("split");

        // Split path: 6 segments with direct Q + gate deinterleaving.
        let mut got_q = cuda.alloc_f32(n_head * head_dim).expect("got_q");
        let mut got_gate = cuda.alloc_f32(n_head * head_dim).expect("got_gate");
        let mut got_rest: Vec<DeviceBuffer> = seg_rows[1..]
            .iter()
            .map(|&r| cuda.alloc_f32(r).expect("got_y"))
            .collect();
        let mut rest_iter = got_rest.iter_mut();
        let mut split_segs: Vec<QuantSegment<'_>> = Vec::with_capacity(6);
        split_segs.push(QuantSegment {
            q: &mats[0].0,
            scales: &mats[0].1,
            y: &mut got_q,
            rows: seg_rows[0],
        });
        for i in 1..6 {
            split_segs.push(QuantSegment {
                q: &mats[i].0,
                scales: &mats[i].1,
                y: rest_iter.next().expect("rest"),
                rows: seg_rows[i],
            });
        }
        quant_decode_dp4a_multi_split(
            &cuda,
            &mut split_segs,
            Some((&mut got_gate, head_dim)),
            &d_xq,
            &d_xs,
            cols,
            bpr,
        )
        .expect("split multi");

        assert_eq!(
            download(&cuda, &got_q, n_head * head_dim)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            download(&cuda, &want_q, n_head * head_dim)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            "q split bits mismatch"
        );
        assert_eq!(
            download(&cuda, &got_gate, n_head * head_dim)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            download(&cuda, &want_gate, n_head * head_dim)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            "gate split bits mismatch"
        );
        for (i, (got, want)) in got_rest.iter().zip(&ref_outs[1..]).enumerate() {
            let n = seg_rows[i + 1];
            assert_eq!(
                download(&cuda, got, n)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                download(&cuda, want, n)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                "segment {} bits mismatch",
                i + 1
            );
        }

        // Wrong-input discrimination: negating x flips outputs.
        let neg_x: Vec<f32> = x.iter().map(|v| -v).collect();
        let d_nx = cuda.alloc_from(&neg_x).expect("nx");
        quant_decode_quantize_x(&cuda, &mut d_xq, &mut d_xs, &d_nx, cols, bpr).expect("nqx");
        let mut neg_q = cuda.alloc_f32(n_head * head_dim).expect("nq");
        let mut neg_gate = cuda.alloc_f32(n_head * head_dim).expect("ng");
        let mut neg_rest: Vec<DeviceBuffer> = seg_rows[1..]
            .iter()
            .map(|&r| cuda.alloc_f32(r).expect("nr"))
            .collect();
        let mut nrest_iter = neg_rest.iter_mut();
        let mut nsegs = vec![QuantSegment {
            q: &mats[0].0,
            scales: &mats[0].1,
            y: &mut neg_q,
            rows: seg_rows[0],
        }];
        for i in 1..6 {
            nsegs.push(QuantSegment {
                q: &mats[i].0,
                scales: &mats[i].1,
                y: nrest_iter.next().expect("nrest"),
                rows: seg_rows[i],
            });
        }
        quant_decode_dp4a_multi_split(
            &cuda,
            &mut nsegs,
            Some((&mut neg_gate, head_dim)),
            &d_xq,
            &d_xs,
            cols,
            bpr,
        )
        .expect("neg multi");
        assert_ne!(
            download(&cuda, &neg_q, n_head * head_dim),
            download(&cuda, &want_q, n_head * head_dim)
        );
    }

    #[test]
    fn split_k_decode_gemv_matches_exact_across_widths() {
        let cuda = Cuda::new().expect("cuda device");
        // Cols >= 2048 (bpr >= 64) triggers W = 2, 4, 8 split-K when rows are
        // below 2 * sm_count * QD_ROWS_PER_BLOCK; 2245 covers <16 remainder
        // blocks and a partial final block.
        for &(rows, cols) in &[(16usize, 2048usize), (64, 2245), (128, 4096), (256, 2048)] {
            for fmt in [nq4(32), tq(64)] {
                let case = table_case(&cuda, fmt, rows, cols, rows + cols);
                let wrong = table_case(&cuda, fmt, rows, cols, rows + cols + 7);
                let (xq, xs) = quantized_activation(&cuda, cols, case.bpr);

                let mut d_dp4a = cuda.alloc_f32(rows).expect("dp4a");
                quant_decode_dp4a(
                    &cuda,
                    &case.cached_q,
                    &case.cached_scales,
                    &xq,
                    &xs,
                    &mut d_dp4a,
                    rows,
                    case.bpr,
                    cols,
                )
                .expect("dp4a");

                let mut d_table = cuda.alloc_f32(rows).expect("table");
                quant_decode_table_dp4a_multi(
                    &cuda,
                    &mut [QuantTableSegment {
                        q: &case.q,
                        scales: &case.scales,
                        format: fmt,
                        y: &mut d_table,
                        rows,
                    }],
                    &xq,
                    &xs,
                    cols,
                    case.bpr,
                )
                .expect("table dp4a");

                let mut d_wrong = cuda.alloc_f32(rows).expect("wrong");
                quant_decode_dp4a(
                    &cuda,
                    &wrong.cached_q,
                    &wrong.cached_scales,
                    &xq,
                    &xs,
                    &mut d_wrong,
                    rows,
                    case.bpr,
                    cols,
                )
                .expect("wrong dp4a");

                let got_dp4a = download(&cuda, &d_dp4a, rows);
                let got_table = download(&cuda, &d_table, rows);
                let got_wrong = download(&cuda, &d_wrong, rows);
                assert_eq!(
                    got_table.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    got_dp4a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "split-K {fmt:?} {rows}x{cols} must equal dp4a bit-for-bit"
                );
                assert!(
                    max_abs_diff(&got_dp4a, &got_wrong) > 1e-2,
                    "split-K discrimination failed for {rows}x{cols}"
                );
            }

            // Multi-segment + split_q_gate at W > 1 rows.
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.04)
                .collect();
            let d_x = cuda.alloc_from(&x).expect("x");
            let bpr = cols.div_ceil(32);
            let mut d_xq = cuda.alloc_i8(bpr * 32).expect("xq");
            let mut d_xs = cuda.alloc_f32(bpr).expect("xs");
            quant_decode_quantize_x(&cuda, &mut d_xq, &mut d_xs, &d_x, cols, bpr).expect("qx");

            let q0: Vec<i8> = (0..rows * bpr * 32)
                .map(|i| (((i * 7 + 3) % 127) as i32 - 63) as i8)
                .collect();
            let s0: Vec<f32> = (0..rows * bpr)
                .map(|i| 0.02 + ((i * 11) % 19) as f32 * 0.01)
                .collect();
            let d_q0 = cuda.alloc_i8(q0.len()).expect("dq0");
            d_q0.upload_i8(&cuda, &q0).expect("up q0");
            let d_s0 = cuda.alloc_from(&s0).expect("ds0");

            let mut d_want = cuda.alloc_f32(rows).expect("want");
            quant_decode_dp4a(
                &cuda,
                &d_q0,
                &d_s0,
                &d_xq,
                &d_xs,
                &mut d_want,
                rows,
                bpr,
                cols,
            )
            .expect("single");
            let mut d_ref = cuda.alloc_f32(rows).expect("exact ref");
            quant_matvec_int8_blocks(&cuda, &d_q0, &d_s0, &d_x, &mut d_ref, rows, bpr, cols)
                .expect("exact");
            let want = download(&cuda, &d_want, rows);
            let exact = download(&cuda, &d_ref, rows);
            let max_abs = exact.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert!(
                max_abs_diff(&want, &exact) / max_abs <= 0.02,
                "split-K dp4a {rows}x{cols} drifted from exact"
            );

            // Split Q+gate at half rows.
            let head_dim = 4usize;
            let half_rows = rows / 2;
            let mut want_q = cuda.alloc_f32(half_rows).expect("wq");
            let mut want_g = cuda.alloc_f32(half_rows).expect("wg");
            crate::split_fused_q_gate(
                &cuda,
                &mut want_q,
                &mut want_g,
                &d_want,
                rows / (2 * head_dim),
                head_dim,
            )
            .expect("split ref");
            let mut got_q = cuda.alloc_f32(half_rows).expect("gq");
            let mut got_g = cuda.alloc_f32(half_rows).expect("gg");
            quant_decode_dp4a_multi_split(
                &cuda,
                &mut [QuantSegment {
                    q: &d_q0,
                    scales: &d_s0,
                    y: &mut got_q,
                    rows,
                }],
                Some((&mut got_g, head_dim)),
                &d_xq,
                &d_xs,
                cols,
                bpr,
            )
            .expect("multi split");
            assert_eq!(
                download(&cuda, &got_q, half_rows)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                download(&cuda, &want_q, half_rows)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
            );
            assert_eq!(
                download(&cuda, &got_g, half_rows)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                download(&cuda, &want_g, half_rows)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
            );

            // K4 single and multi split-K.
            let sbpr = bpr.div_ceil(8);
            let k4_q: Vec<u8> = (0..rows * bpr * 16)
                .map(|i| (((i * 5 + 1) & 0x0F) << 4 | ((i * 3 + 7) & 0x0F)) as u8)
                .collect();
            let k4_sub: Vec<u8> = (0..rows * bpr)
                .map(|i| ((i * 7 + 1) % 63 + 1) as u8)
                .collect();
            let k4_sup: Vec<u16> = (0..rows * sbpr)
                .map(|i| if i % 3 == 0 { 0x3400 } else { 0x3800 })
                .collect();
            let dq_k4 = upload_u8(&cuda, &k4_q);
            let d_sub = upload_u8(&cuda, &k4_sub);
            let d_sup = cuda.alloc_f16(k4_sup.len()).expect("sup");
            let sup_bytes: Vec<u8> = k4_sup.iter().flat_map(|v| v.to_le_bytes()).collect();
            d_sup.upload_bytes(&cuda, &sup_bytes).expect("up sup");

            let mut d_k4_ref = cuda.alloc_f32(rows).expect("k4 ref");
            quant_matvec_k4(
                &cuda,
                &dq_k4,
                &d_sup,
                &d_sub,
                &d_x,
                &mut d_k4_ref,
                rows,
                bpr,
                cols,
            )
            .expect("exact k4");
            let mut d_k4_dp4a = cuda.alloc_f32(rows).expect("k4 dp4a");
            quant_decode_k4_dp4a(
                &cuda,
                &dq_k4,
                &d_sup,
                &d_sub,
                &d_xq,
                &d_xs,
                &mut d_k4_dp4a,
                rows,
                bpr,
                cols,
            )
            .expect("dp4a k4");
            let mut d_k4_multi = cuda.alloc_f32(rows).expect("k4 multi");
            quant_decode_k4_dp4a_multi(
                &cuda,
                &mut [QuantK4Segment {
                    q: &dq_k4,
                    super_scales: &d_sup,
                    sub_scales: &d_sub,
                    y: &mut d_k4_multi,
                    rows,
                }],
                &d_xq,
                &d_xs,
                cols,
                bpr,
            )
            .expect("multi k4");
            let k4_ref = download(&cuda, &d_k4_ref, rows);
            let k4_got = download(&cuda, &d_k4_dp4a, rows);
            let k4_multi = download(&cuda, &d_k4_multi, rows);
            let k4_abs = k4_ref.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert!(max_abs_diff(&k4_got, &k4_ref) / k4_abs <= 0.02);
            assert_eq!(
                k4_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                k4_multi.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn small_bf16_matvec_matches_blas_and_handles_slice_and_two_segments() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = crate::Blas::new(&cuda).expect("blas");
        let f32_to_bf16_bits = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };

        for (rows, cols) in [(24, 2304), (32, 2048), (128, 2048), (19, 77)] {
            let w_bits: Vec<u16> = (0..rows * cols)
                .map(|i| {
                    let v = ((i % 29) as f32 - 14.0) * 0.0625;
                    f32_to_bf16_bits(v)
                })
                .collect();
            let x_f32: Vec<f32> = (0..cols)
                .map(|i| bf16_to_f32(f32_to_bf16_bits(((i % 19) as f32 - 9.0) * 0.125)))
                .collect();
            let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();

            let d_w = cuda.alloc_bf16(w_bits.len()).expect("alloc bf16 w");
            let w_bytes: Vec<u8> = w_bits.iter().flat_map(|v| v.to_le_bytes()).collect();
            d_w.upload_bytes(&cuda, &w_bytes).expect("upload bf16 w");

            let d_x_f32 = cuda.alloc_from(&x_f32).expect("x f32");
            let d_x_bf16 = cuda.alloc_bf16(cols).expect("alloc bf16 x");
            let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            d_x_bf16
                .upload_bytes(&cuda, &x_bytes)
                .expect("upload bf16 x");

            let mut d_ref = cuda.alloc_f32(rows).expect("y ref");
            blas.matvec_bf16(&mut d_ref, &d_w, &d_x_bf16, rows, cols, cols)
                .expect("blas bf16");
            let mut d_got = cuda.alloc_f32(rows).expect("y got");
            small_bf16_matvec_f32(&cuda, &d_w, &d_x_f32, &mut d_got, rows, cols)
                .expect("small bf16");

            let want = download(&cuda, &d_ref, rows);
            let got = download(&cuda, &d_got, rows);
            assert!(
                max_abs_diff(&got, &want) <= 1e-3,
                "rows={rows} cols={cols} diff={}",
                max_abs_diff(&got, &want)
            );
        }

        // Row slice (e.g. QSA key rows 512..640) + 2-segment dispatch (a_proj + b_proj)
        let total_rows = 640usize;
        let cols = 2048usize;
        let full_w: Vec<u16> = (0..total_rows * cols)
            .map(|i| f32_to_bf16_bits(((i * 7 % 31) as f32 - 15.0) * 0.03125))
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
        let d_full_w = cuda.alloc_bf16(full_w.len()).expect("alloc full");
        d_full_w
            .upload_bytes(
                &cuda,
                &full_w
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("upload full");
        let d_x = cuda.alloc_from(&x).expect("x");
        let mut d_slice_y = cuda.alloc_f32(128).expect("slice y");
        small_bf16_matvec_f32_slice(&cuda, &d_full_w, 512, &d_x, &mut d_slice_y, 128, cols)
            .expect("slice bf16");
        let got_slice = download(&cuda, &d_slice_y, 128);
        for (r, &g) in got_slice.iter().enumerate() {
            let want: f32 = (0..cols)
                .map(|c| bf16_to_f32(full_w[(512 + r) * cols + c]) * x[c])
                .sum();
            assert!((g - want).abs() <= 1e-3, "slice row {r}: {g} vs {want}");
        }

        let r0 = 32usize;
        let r1 = 32usize;
        let w0_bits = full_w[..r0 * cols].to_vec();
        let w1_bits = full_w[512 * cols..(512 + r1) * cols].to_vec();
        let d_w0 = cuda.alloc_bf16(w0_bits.len()).expect("w0");
        let d_w1 = cuda.alloc_bf16(w1_bits.len()).expect("w1");
        d_w0.upload_bytes(
            &cuda,
            &w0_bits
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("up w0");
        d_w1.upload_bytes(
            &cuda,
            &w1_bits
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("up w1");
        let mut d_y0 = cuda.alloc_f32(r0).expect("y0");
        let mut d_y1 = cuda.alloc_f32(r1).expect("y1");
        small_bf16_matvec2_f32(
            &cuda, &d_w0, &mut d_y0, r0, &d_w1, &mut d_y1, r1, &d_x, cols,
        )
        .expect("two seg");
        let got0 = download(&cuda, &d_y0, r0);
        let got1 = download(&cuda, &d_y1, r1);
        for r in 0..r0 {
            let want0: f32 = (0..cols)
                .map(|c| bf16_to_f32(w0_bits[r * cols + c]) * x[c])
                .sum();
            let want1: f32 = (0..cols)
                .map(|c| bf16_to_f32(w1_bits[r * cols + c]) * x[c])
                .sum();
            assert!((got0[r] - want0).abs() <= 1e-3);
            assert!((got1[r] - want1).abs() <= 1e-3);
        }
    }

    #[test]
    fn small_bf16_matmul2_matches_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let f32_to_bf16_bits = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };

        for (r0, r1, n, cols) in [
            (16, 16, 20, 2048),
            (32, 32, 34, 2048),
            (5, 7, 11, 131),
            (32, 32, 88, 2048),
        ] {
            let w0_bits: Vec<u16> = (0..r0 * cols)
                .map(|i| f32_to_bf16_bits(((i * 7 % 31) as f32 - 15.0) * 0.03125))
                .collect();
            let w1_bits: Vec<u16> = (0..r1 * cols)
                .map(|i| f32_to_bf16_bits(((i * 11 % 29) as f32 - 14.0) * 0.03125))
                .collect();
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.05)
                .collect();

            let d_w0 = cuda.alloc_bf16(w0_bits.len()).expect("w0");
            let d_w1 = cuda.alloc_bf16(w1_bits.len()).expect("w1");
            d_w0.upload_bytes(
                &cuda,
                &w0_bits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("up w0");
            d_w1.upload_bytes(
                &cuda,
                &w1_bits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("up w1");
            let d_x = cuda.alloc_from(&x).expect("x");
            let mut d_y0 = cuda.alloc_f32(n * r0).expect("y0");
            let mut d_y1 = cuda.alloc_f32(n * r1).expect("y1");

            small_bf16_matmul2_f32(
                &cuda, &d_w0, &mut d_y0, r0, &d_w1, &mut d_y1, r1, &d_x, n, cols,
            )
            .expect("matmul2");

            let got0 = download(&cuda, &d_y0, n * r0);
            let got1 = download(&cuda, &d_y1, n * r1);
            for t in 0..n {
                for r in 0..r0 {
                    let want0: f32 = (0..cols)
                        .map(|c| bf16_to_f32(w0_bits[r * cols + c]) * x[t * cols + c])
                        .sum();
                    assert!(
                        (got0[t * r0 + r] - want0).abs() <= 1e-3,
                        "r0={r0} n={n} cols={cols} t={t} r={r}: {} vs {want0}",
                        got0[t * r0 + r]
                    );
                }
                for r in 0..r1 {
                    let want1: f32 = (0..cols)
                        .map(|c| bf16_to_f32(w1_bits[r * cols + c]) * x[t * cols + c])
                        .sum();
                    assert!(
                        (got1[t * r1 + r] - want1).abs() <= 1e-3,
                        "r1={r1} n={n} cols={cols} t={t} r={r}: {} vs {want1}",
                        got1[t * r1 + r]
                    );
                }
            }
        }
    }

    #[test]
    fn small_f32_matvec2_and_matmul2_match_reference() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        for (r0, r1, n, cols) in [
            (16, 16, 1, 2560),
            (32, 32, 1, 2560),
            (16, 16, 20, 2560),
            (32, 32, 37, 2560),
            (5, 7, 11, 131),
        ] {
            let w0: Vec<f32> = (0..r0 * cols)
                .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.03125)
                .collect();
            let w1: Vec<f32> = (0..r1 * cols)
                .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.03125)
                .collect();
            let x: Vec<f32> = (0..n * cols)
                .map(|i| (((i * 13 + 1) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let d_w0 = cuda.alloc_from(&w0).expect("w0");
            let d_w1 = cuda.alloc_from(&w1).expect("w1");
            let d_x = cuda.alloc_from(&x).expect("x");
            let mut d_y0 = cuda.alloc_f32(n * r0).expect("y0");
            let mut d_y1 = cuda.alloc_f32(n * r1).expect("y1");
            if n == 1 {
                small_f32_matvec2_f32(
                    &cuda, &d_w0, &mut d_y0, r0, &d_w1, &mut d_y1, r1, &d_x, cols,
                )
                .expect("f32 matvec2");
            } else {
                small_f32_matmul2_f32(
                    &cuda, &d_w0, &mut d_y0, r0, &d_w1, &mut d_y1, r1, &d_x, n, cols,
                )
                .expect("f32 matmul2");
            }
            let got0 = download(&cuda, &d_y0, n * r0);
            let got1 = download(&cuda, &d_y1, n * r1);
            for t in 0..n {
                for r in 0..r0 {
                    let want0: f32 = (0..cols).map(|c| w0[r * cols + c] * x[t * cols + c]).sum();
                    assert!(
                        (got0[t * r0 + r] - want0).abs() <= 1e-3,
                        "f32 r0={r0} n={n} cols={cols} t={t} r={r}: {} vs {want0}",
                        got0[t * r0 + r]
                    );
                }
                for r in 0..r1 {
                    let want1: f32 = (0..cols).map(|c| w1[r * cols + c] * x[t * cols + c]).sum();
                    assert!(
                        (got1[t * r1 + r] - want1).abs() <= 1e-3,
                        "f32 r1={r1} n={n} cols={cols} t={t} r={r}: {} vs {want1}",
                        got1[t * r1 + r]
                    );
                }
            }
        }
    }

    #[test]
    fn tc_lut_covers_every_index_through_production_decoders() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        const ROWS: usize = 2048;
        const COLS: usize = 64;

        for (bits, seed) in [
            (2u32, 0x7c23_9a11_4455_6677u64),
            (3u32, 0x7c23_9a11_4455_6678u64),
        ] {
            let dtype = mcf::tc_dtype(bits, 64).expect("tc dtype");
            let layout =
                mcf::tc_payload_layout_for(&[ROWS as u64, COLS as u64], dtype).expect("tc layout");
            let block_bytes = layout.block64_bytes as usize;
            let data_off = layout.data_off as usize;
            let mut payload = vec![0u8; layout.total_bytes as usize];
            let mut seen = [false; mcf::TC_LUT_SIZE];
            let mut rng = seed;

            for row in 0..ROWS {
                let scale = match row % 17 {
                    0 => 0x0000u16,
                    1 => 0x8000u16,
                    _ => 0x3f80u16,
                };
                payload[row * 2..row * 2 + 2].copy_from_slice(&scale.to_le_bytes());
                let block_start = data_off + row * block_bytes;
                for byte in &mut payload[block_start..block_start + block_bytes] {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *byte = (rng >> 32) as u8;
                }
                let mut codes = [0i8; mcf::TC_BLOCK_SIZE];
                mcf::decode_tc_block_codes(
                    &mut codes,
                    &payload[block_start..block_start + block_bytes],
                    bits,
                );
                for pair in codes.as_chunks::<2>().0 {
                    let index = mcf::TC_LUT_I8
                        .iter()
                        .position(|candidate| candidate[0] == pair[0] && candidate[1] == pair[1])
                        .expect("decoded pair must exist in the LUT");
                    seen[index] = true;
                }
            }
            let covered = seen.iter().filter(|&&present| present).count();
            assert_eq!(covered, mcf::TC_LUT_SIZE, "tc{bits} fixture coverage");

            let mut want = vec![0.0f32; ROWS * COLS];
            for row in 0..ROWS {
                mcf::decode_tc_row(
                    &payload,
                    &layout,
                    row,
                    COLS,
                    &mut want[row * COLS..(row + 1) * COLS],
                )
                .expect("host tc decode");
            }

            let data_bytes = layout.data_bytes as usize;
            let d_q = upload_u8(&cuda, &payload[data_off..data_off + data_bytes]);
            let d_scales = cuda.alloc_f16(ROWS).expect("tc scales");
            d_scales
                .upload_bytes(&cuda, &payload[..ROWS * 2])
                .expect("upload tc scales");
            let format = TableFormat::Tc {
                bits: bits as u8,
                group: 64,
            };
            let max_error = |got: &[f32], reference: &[f32]| {
                got.iter()
                    .zip(reference)
                    .fold(0.0f32, |worst, (&a, &b)| worst.max((a - b).abs()))
            };

            // One-hot inputs turn each matvec into a full decoded-weight comparison.
            let mut got_exact = vec![0.0f32; ROWS * COLS];
            let mut d_y = cuda.alloc_f32(ROWS).expect("exact tc output");
            for col in 0..COLS {
                let mut x = vec![0.0f32; COLS];
                x[col] = 1.0;
                let d_x = cuda.alloc_from(&x).expect("exact tc input");
                quant_matvec_table(
                    &cuda,
                    &d_q,
                    &d_scales,
                    format,
                    &d_x,
                    &mut d_y,
                    ROWS,
                    COLS / 32,
                    COLS,
                )
                .expect("exact tc matvec");
                let mut y = vec![0.0f32; ROWS];
                d_y.download(&cuda, &mut y)
                    .expect("download exact tc output");
                for row in 0..ROWS {
                    got_exact[row * COLS + col] = y[row];
                }
            }
            let exact_error = max_error(&got_exact, &want);
            assert!(exact_error < 0.05, "tc{bits} exact max error {exact_error}");

            let mut x = vec![0.0f32; COLS * COLS];
            for col in 0..COLS {
                x[col * COLS + col] = 1.0;
            }
            let d_x = cuda.alloc_from(&x).expect("batch tc input");
            let mut d_y = cuda.alloc_f32(COLS * ROWS).expect("batch tc output");
            quant_matvec_table_batch(
                &cuda,
                &d_q,
                &d_scales,
                format,
                &d_x,
                &mut d_y,
                ROWS,
                COLS,
                COLS,
                COLS / 32,
            )
            .expect("batch tc matvec");
            let mut batch = vec![0.0f32; COLS * ROWS];
            d_y.download(&cuda, &mut batch)
                .expect("download batch tc output");
            let mut got_batch = vec![0.0f32; ROWS * COLS];
            for col in 0..COLS {
                for row in 0..ROWS {
                    got_batch[row * COLS + col] = batch[col * ROWS + row];
                }
            }
            let batch_error = max_error(&got_batch, &want);
            assert!(batch_error < 0.05, "tc{bits} batch max error {batch_error}");
        }
    }

    #[test]
    fn tc_decode_and_batch_match_spatial_reference_with_discrimination() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let mut rng = 0x7c23_9a11_4455_6677u64;
        let mut next = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 32) as f32 / (u32::MAX as f32) - 0.5) * 2.0
        };
        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let num: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| {
                    let d = f64::from(*x) - f64::from(*y);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let den: f64 = b
                .iter()
                .map(|y| f64::from(*y) * f64::from(*y))
                .sum::<f64>()
                .sqrt();
            num / den.max(1e-12)
        };

        for (rows, cols, n) in [(37usize, 192usize, 19usize), (19, 96, 5), (23, 70, 7)] {
            let bpr = cols.div_ceil(32);
            let w_src: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
            let x: Vec<f32> = (0..n * cols).map(|_| next()).collect();
            let x_wrong: Vec<f32> = (0..n * cols).map(|_| next()).collect();
            let d_x = cuda.alloc_from(&x).expect("d_x");
            let d_x0 = cuda.alloc_from(&x[..cols]).expect("d_x0");

            for format in [
                TableFormat::Tc { bits: 2, group: 64 },
                TableFormat::Tc {
                    bits: 2,
                    group: 128,
                },
                TableFormat::Tc { bits: 3, group: 64 },
                TableFormat::Tc {
                    bits: 3,
                    group: 128,
                },
            ] {
                let TableFormat::Tc { bits, group } = format else {
                    unreachable!();
                };
                let (dtype, payload) =
                    mcf::encode_tc_tensor(&w_src, rows, cols, u32::from(bits), group as u32)
                        .expect("encode tc");
                let layout = mcf::tc_payload_layout_for(&[rows as u64, cols as u64], dtype)
                    .expect("tc layout");
                let data_off = layout.data_off as usize;
                let data_bytes = layout.data_bytes as usize;
                let scale_bytes = layout.scale_bytes as usize;

                let d_q = upload_u8(&cuda, &payload[data_off..data_off + data_bytes]);
                let d_scales = cuda.alloc_f16(scale_bytes / 2).expect("d_scales");
                d_scales
                    .upload_bytes(&cuda, &payload[..scale_bytes])
                    .expect("upload scales");

                // Host spatial reference via mcf::decode_tc_row.
                let mut decoded = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    mcf::decode_tc_row(
                        &payload,
                        &layout,
                        r,
                        cols,
                        &mut decoded[r * cols..(r + 1) * cols],
                    )
                    .expect("decode tc row");
                }
                let mut want_batch = vec![0.0f32; n * rows];
                let mut wrong_batch = vec![0.0f32; n * rows];
                for t in 0..n {
                    for r in 0..rows {
                        let mut acc = 0.0f32;
                        let mut wacc = 0.0f32;
                        for c in 0..cols {
                            acc += decoded[r * cols + c] * x[t * cols + c];
                            wacc += decoded[r * cols + c] * x_wrong[t * cols + c];
                        }
                        want_batch[t * rows + r] = acc;
                        wrong_batch[t * rows + r] = wacc;
                    }
                }
                let want0 = &want_batch[..rows];
                let wrong0 = &wrong_batch[..rows];

                // 1. Exact f32 decode (`quant_matvec_table`).
                let mut d_y0 = cuda.alloc_f32(rows).expect("d_y0");
                quant_matvec_table(
                    &cuda, &d_q, &d_scales, format, &d_x0, &mut d_y0, rows, bpr, cols,
                )
                .expect("quant_matvec_table");
                let got_exact = download(&cuda, &d_y0, rows);
                let rel_exact = rel_l2(&got_exact, want0);
                let wrong_exact = rel_l2(&got_exact, wrong0);
                assert!(
                    rel_exact < 1e-5,
                    "{dtype} ({rows}x{cols}) exact rel={rel_exact:.3e} wrong={wrong_exact:.3e}"
                );
                assert!(
                    wrong_exact > 0.5,
                    "{dtype} exact discrimination {wrong_exact:.3e}"
                );

                // 2. Fast DP4A decode (`quant_decode_quantize_x_rht64` + `quant_decode_table_dp4a_multi`).
                let mut d_xq = cuda.alloc_i8(bpr * 32).expect("d_xq");
                let mut d_xs = cuda.alloc_f32(bpr).expect("d_xs");
                quant_decode_quantize_x_rht64(&cuda, &mut d_xq, &mut d_xs, &d_x0, cols, bpr)
                    .expect("quantize rht64");
                quant_decode_table_dp4a_multi(
                    &cuda,
                    &mut [QuantTableSegment {
                        q: &d_q,
                        scales: &d_scales,
                        format,
                        y: &mut d_y0,
                        rows,
                    }],
                    &d_xq,
                    &d_xs,
                    cols,
                    bpr,
                )
                .expect("table dp4a");
                let got_dp4a = download(&cuda, &d_y0, rows);
                let rel_dp4a = rel_l2(&got_dp4a, want0);
                let wrong_dp4a = rel_l2(&got_dp4a, wrong0);
                assert!(
                    rel_dp4a < 2e-2,
                    "{dtype} ({rows}x{cols}) dp4a rel={rel_dp4a:.3e} wrong={wrong_dp4a:.3e}"
                );
                assert!(
                    wrong_dp4a > 0.5,
                    "{dtype} dp4a discrimination {wrong_dp4a:.3e}"
                );

                // 3. F32 batched prefill (`quant_matvec_table_batch`).
                let mut d_yb = cuda.alloc_f32(n * rows).expect("d_yb");
                quant_matvec_table_batch(
                    &cuda, &d_q, &d_scales, format, &d_x, &mut d_yb, rows, n, cols, bpr,
                )
                .expect("table batch f32");
                let got_batch = download(&cuda, &d_yb, n * rows);
                let rel_batch = rel_l2(&got_batch, &want_batch);
                let wrong_batch_r = rel_l2(&got_batch, &wrong_batch);
                assert!(
                    rel_batch < 1e-5,
                    "{dtype} ({rows}x{n}x{cols}) batch_f32 rel={rel_batch:.3e} wrong={wrong_batch_r:.3e}"
                );
                assert!(wrong_batch_r > 0.5);

                // 4. Tensor-core MMA batch (1-term and 2-term hi/lo) when supported.
                if quant_batch_mma_supported(&cuda) && cols == bpr * 32 {
                    let mut b_xq = cuda.alloc_i8(n * bpr * 32).expect("b_xq");
                    let mut b_xsc = cuda.alloc_f32(n * bpr).expect("b_xsc");
                    let mut b_xq2 = cuda.alloc_i8(n * bpr * 32).expect("b_xq2");
                    let mut b_xsc2 = cuda.alloc_f32(n * bpr).expect("b_xsc2");
                    quant_matvec_table_batch_mma_hilo(
                        &cuda,
                        &d_q,
                        &d_scales,
                        format,
                        &d_x,
                        &mut b_xq,
                        &mut b_xsc,
                        Some(&mut b_xq2),
                        Some(&mut b_xsc2),
                        &mut d_yb,
                        rows,
                        n,
                        cols,
                        bpr,
                    )
                    .expect("table batch mma hilo");
                    let got_mma = download(&cuda, &d_yb, n * rows);
                    let rel_mma = rel_l2(&got_mma, &want_batch);
                    let wrong_mma = rel_l2(&got_mma, &wrong_batch);
                    println!(
                        "cuda {dtype} ({rows}x{n}x{cols}): exact={rel_exact:.2e} dp4a={rel_dp4a:.2e} batch={rel_batch:.2e} mma_hilo={rel_mma:.2e} wrong_x={wrong_mma:.2e}"
                    );
                    assert!(
                        rel_mma < 1e-3,
                        "{dtype} ({rows}x{n}x{cols}) mma_hilo rel={rel_mma:.3e}"
                    );
                    assert!(wrong_mma > 0.5);
                }
            }
        }
    }

    #[test]
    fn fused_gate_up_act_batch_mma_matches_unfused_bit_for_bit() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        if !quant_batch_mma_supported(&cuda) {
            return;
        }
        let upload_f16 = |data: &[u16]| -> DeviceBuffer {
            let buf = cuda.alloc_f16(data.len()).expect("alloc f16");
            buf.upload_u16(&cuda, data).expect("upload u16");
            buf
        };
        let make_bytes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len).map(|i| ((i * 53 + seed) & 0xFF) as u8).collect()
        };
        let make_f16_scales = |len: usize, seed: usize| -> Vec<u16> {
            // Valid positive normal f16 values in [0.0625 .. 0.484].
            (0..len)
                .map(|i| 0x2C00u16 + (((i * 17 + seed) % 23) as u16) * 0x0080u16)
                .collect()
        };
        for &(rows, cols, n) in &[(70usize, 576usize, 17usize), (134, 512, 72)] {
            let bpr = cols / 32;
            let sb = bpr.div_ceil(8);
            let x_host: Vec<f32> = (0..n * cols)
                .map(|i| (((i * 29 + 7) % 199) as f32 - 99.0) * 0.025)
                .collect();
            let d_x = cuda.alloc_from(&x_host).expect("upload x");
            let mut d_xq = cuda.alloc_i8(n * cols).expect("xq");
            let mut d_xsc = cuda.alloc_f32(n * bpr).expect("xsc");
            let mut d_gate_out = cuda.alloc_f32(n * rows).expect("gate out");
            let mut d_up_out = cuda.alloc_f32(n * rows).expect("up out");
            let mut d_ref = cuda.alloc_f32(n * rows).expect("ref out");
            let mut d_fused = cuda.alloc_f32(n * rows).expect("fused out");

            // 1. K4 (tests FewFormat<K4RawWeights> standalone AND fused few/tile).
            let qg = upload_u8(&cuda, &make_bytes(rows * bpr * 16, 11));
            let sg = upload_f16(&make_f16_scales(rows * sb, 3));
            let subg = upload_u8(
                &cuda,
                &(0..rows * bpr)
                    .map(|i| ((i * 13 + 5) % 64) as u8)
                    .collect::<Vec<_>>(),
            );
            let qu = upload_u8(&cuda, &make_bytes(rows * bpr * 16, 97));
            let su = upload_f16(&make_f16_scales(rows * sb, 19));
            let subu = upload_u8(
                &cuda,
                &(0..rows * bpr)
                    .map(|i| ((i * 19 + 9) % 64) as u8)
                    .collect::<Vec<_>>(),
            );
            quant_matvec_k4_batch_mma_hilo(
                &cuda,
                &qg,
                &sg,
                &subg,
                &d_x,
                &mut d_xq,
                &mut d_xsc,
                None,
                None,
                &mut d_gate_out,
                rows,
                n,
                cols,
                bpr,
            )
            .expect("k4 gate");
            quant_matvec_k4_batch_mma_hilo(
                &cuda,
                &qu,
                &su,
                &subu,
                &d_x,
                &mut d_xq,
                &mut d_xsc,
                None,
                None,
                &mut d_up_out,
                rows,
                n,
                cols,
                bpr,
            )
            .expect("k4 up");
            for act in [QuantActivation::Silu, QuantActivation::Gelu] {
                match act {
                    QuantActivation::Silu => {
                        crate::silu_mul_n(&cuda, &mut d_ref, &d_gate_out, &d_up_out, n * rows)
                            .expect("silu")
                    }
                    QuantActivation::Gelu => {
                        crate::gelu_mul_n(&cuda, &mut d_ref, &d_gate_out, &d_up_out, n * rows)
                            .expect("gelu")
                    }
                    QuantActivation::None => unreachable!(),
                }
                quant_matvec_k4_gate_up_act_batch_mma(
                    &cuda,
                    &qg,
                    &sg,
                    &subg,
                    &qu,
                    &su,
                    &subu,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    &mut d_fused,
                    None,
                    rows,
                    n,
                    cols,
                    bpr,
                    act,
                )
                .expect("k4 fused");
                let got = download(&cuda, &d_fused, n * rows);
                let want = download(&cuda, &d_ref, n * rows);
                let diff = max_abs_diff(&got, &want);
                let wrong = max_abs_diff(&got, &download(&cuda, &d_up_out, n * rows));
                println!("k4 fused {act:?} ({rows}x{n}x{cols}): diff={diff:.3e} wrong={wrong:.3e}");
                assert_eq!(diff, 0.0, "k4 fused {act:?} ({rows}x{n}x{cols})");
                assert!(wrong > 1.0, "k4 discrimination {wrong}");
            }

            // 2. Q4
            let q4_sg = upload_f16(&make_f16_scales(rows * bpr, 7));
            let q4_su = upload_f16(&make_f16_scales(rows * bpr, 23));
            quant_matvec_q4_batch_mma_hilo(
                &cuda,
                &qg,
                &q4_sg,
                &d_x,
                &mut d_xq,
                &mut d_xsc,
                None,
                None,
                &mut d_gate_out,
                rows,
                n,
                cols,
                bpr,
            )
            .expect("q4 gate");
            quant_matvec_q4_batch_mma_hilo(
                &cuda,
                &qu,
                &q4_su,
                &d_x,
                &mut d_xq,
                &mut d_xsc,
                None,
                None,
                &mut d_up_out,
                rows,
                n,
                cols,
                bpr,
            )
            .expect("q4 up");
            for act in [QuantActivation::Silu, QuantActivation::Gelu] {
                match act {
                    QuantActivation::Silu => {
                        crate::silu_mul_n(&cuda, &mut d_ref, &d_gate_out, &d_up_out, n * rows)
                            .expect("silu")
                    }
                    QuantActivation::Gelu => {
                        crate::gelu_mul_n(&cuda, &mut d_ref, &d_gate_out, &d_up_out, n * rows)
                            .expect("gelu")
                    }
                    QuantActivation::None => unreachable!(),
                }
                quant_matvec_q4_gate_up_act_batch_mma(
                    &cuda,
                    &qg,
                    &q4_sg,
                    &qu,
                    &q4_su,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    &mut d_fused,
                    None,
                    rows,
                    n,
                    cols,
                    bpr,
                    act,
                )
                .expect("q4 fused");
                let got = download(&cuda, &d_fused, n * rows);
                let want = download(&cuda, &d_ref, n * rows);
                let diff = max_abs_diff(&got, &want);
                let wrong = max_abs_diff(&got, &download(&cuda, &d_up_out, n * rows));
                println!("q4 fused {act:?} ({rows}x{n}x{cols}): diff={diff:.3e} wrong={wrong:.3e}");
                assert_eq!(diff, 0.0, "q4 fused {act:?} ({rows}x{n}x{cols})");
                assert!(wrong > 1.0, "q4 discrimination {wrong}");
            }

            // 3. Nq4 (group 32 and group 64)
            for group in [32usize, 64] {
                let fmt = nq4(group);
                let gpr = cols.div_ceil(group);
                let bf16 = |len: usize, seed: usize| -> Vec<u16> {
                    (0..len)
                        .map(|i| {
                            let v = 0.02f32 + (((i * 11 + seed) % 19) as f32) * 0.005;
                            (v.to_bits() >> 16) as u16
                        })
                        .collect()
                };
                let nq_sg = upload_f16(&bf16(rows * gpr, 5));
                let nq_su = upload_f16(&bf16(rows * gpr, 29));
                quant_matvec_table_batch_mma_hilo(
                    &cuda,
                    &qg,
                    &nq_sg,
                    fmt,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    None,
                    None,
                    &mut d_gate_out,
                    rows,
                    n,
                    cols,
                    bpr,
                )
                .expect("nq4 gate");
                quant_matvec_table_batch_mma_hilo(
                    &cuda,
                    &qu,
                    &nq_su,
                    fmt,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    None,
                    None,
                    &mut d_up_out,
                    rows,
                    n,
                    cols,
                    bpr,
                )
                .expect("nq4 up");
                for act in [QuantActivation::Silu, QuantActivation::Gelu] {
                    match act {
                        QuantActivation::Silu => {
                            crate::silu_mul_n(&cuda, &mut d_ref, &d_gate_out, &d_up_out, n * rows)
                                .expect("silu")
                        }
                        QuantActivation::Gelu => {
                            crate::gelu_mul_n(&cuda, &mut d_ref, &d_gate_out, &d_up_out, n * rows)
                                .expect("gelu")
                        }
                        QuantActivation::None => unreachable!(),
                    }
                    quant_matvec_table_gate_up_act_batch_mma(
                        &cuda,
                        &qg,
                        &nq_sg,
                        &qu,
                        &nq_su,
                        fmt,
                        &d_x,
                        &mut d_xq,
                        &mut d_xsc,
                        &mut d_fused,
                        None,
                        rows,
                        n,
                        cols,
                        bpr,
                        act,
                    )
                    .expect("nq4 fused");
                    let got = download(&cuda, &d_fused, n * rows);
                    let want = download(&cuda, &d_ref, n * rows);
                    let diff = max_abs_diff(&got, &want);
                    let wrong = max_abs_diff(&got, &download(&cuda, &d_up_out, n * rows));
                    println!(
                        "nq4-{group} fused {act:?} ({rows}x{n}x{cols}): diff={diff:.3e} wrong={wrong:.3e}"
                    );
                    assert_eq!(diff, 0.0, "nq4-{group} fused {act:?} ({rows}x{n}x{cols})");
                    assert!(wrong > 1.0, "nq4-{group} discrimination {wrong}");
                }
            }
        }

        // Epilogue int8 quantization: both `few` (n=17) and `tile` (n=72) paths
        // with rows=160 (5 blocks/row, partial 32-row tail in the 3rd 64-row tile)
        // must match the standalone f32 output quantized per 32-element block.
        for &(rows, n, cols) in &[(160usize, 17usize, 512usize), (160, 72, 512)] {
            let bpr = cols / 32;
            let sb = bpr.div_ceil(8);
            let x: Vec<f32> = (0..n * cols)
                .map(|i| (((i * 29 + 11) % 61) as f32 - 30.0) * 0.03)
                .collect();
            let d_x = cuda.alloc_from(&x).expect("upload x");
            let mut d_xq = cuda.alloc_i8(n * cols).expect("xq");
            let mut d_xsc = cuda.alloc_f32(n * bpr).expect("xsc");
            let mut d_f32 = cuda.alloc_f32(n * rows).expect("f32");
            let mut d_oxq = cuda.alloc_i8(n * rows).expect("oxq");
            let mut d_oxsc = cuda.alloc_f32(n * (rows / 32)).expect("oxsc");
            let qg = upload_u8(&cuda, &make_bytes(rows * bpr * 16, 13));
            let sg = upload_f16(&make_f16_scales(rows * sb, 7));
            let subg = upload_u8(
                &cuda,
                &(0..rows * bpr)
                    .map(|i| ((i * 17 + 3) % 64) as u8)
                    .collect::<Vec<_>>(),
            );
            let qu = upload_u8(&cuda, &make_bytes(rows * bpr * 16, 71));
            let su = upload_f16(&make_f16_scales(rows * sb, 29));
            let subu = upload_u8(
                &cuda,
                &(0..rows * bpr)
                    .map(|i| ((i * 23 + 11) % 64) as u8)
                    .collect::<Vec<_>>(),
            );
            quant_matvec_k4_gate_up_act_batch_mma(
                &cuda,
                &qg,
                &sg,
                &subg,
                &qu,
                &su,
                &subu,
                &d_x,
                &mut d_xq,
                &mut d_xsc,
                &mut d_f32,
                None,
                rows,
                n,
                cols,
                bpr,
                QuantActivation::Silu,
            )
            .expect("k4 fused f32 ref");
            let ref_f32 = download(&cuda, &d_f32, n * rows);
            quant_matvec_k4_gate_up_act_batch_mma(
                &cuda,
                &qg,
                &sg,
                &subg,
                &qu,
                &su,
                &subu,
                &d_x,
                &mut d_xq,
                &mut d_xsc,
                &mut d_f32,
                Some((&mut d_oxq, &mut d_oxsc)),
                rows,
                n,
                cols,
                bpr,
                QuantActivation::Silu,
            )
            .expect("k4 fused epilogue quant");
            let mut got_xq = vec![0i8; n * rows];
            let mut got_xsc = vec![0f32; n * (rows / 32)];
            d_oxq.download_i8(&cuda, &mut got_xq).expect("dl oxq");
            d_oxsc.download(&cuda, &mut got_xsc).expect("dl oxsc");
            let mut max_sc_diff = 0.0f32;
            let mut max_q_diff = 0i32;
            let mut non_zero_q = 0usize;
            for blk in 0..n * (rows / 32) {
                let slice = &ref_f32[blk * 32..(blk + 1) * 32];
                let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let sc = amax / 127.0;
                max_sc_diff = max_sc_diff.max((got_xsc[blk] - sc).abs());
                for (lane, &v) in slice.iter().enumerate() {
                    let qf = if sc > 0.0 {
                        (v / sc).clamp(-127.0, 127.0)
                    } else {
                        0.0
                    };
                    let want_q = qf.round_ties_even() as i8;
                    let got_q = got_xq[blk * 32 + lane];
                    if got_q != 0 {
                        non_zero_q += 1;
                    }
                    max_q_diff = max_q_diff.max((got_q as i32 - want_q as i32).abs());
                }
            }
            println!(
                "k4 epilogue quant ({rows}x{n}x{cols}): sc_diff={max_sc_diff:.3e} q_diff={max_q_diff} nz={non_zero_q}"
            );
            assert_eq!(max_sc_diff, 0.0, "scale mismatch ({rows}x{n}x{cols})");
            assert_eq!(max_q_diff, 0, "code mismatch ({rows}x{n}x{cols})");
            assert!(
                non_zero_q > n * rows / 4,
                "discrimination: too few non-zeros"
            );
        }
    }

    #[test]
    fn quant_decode_table_and_k_split_q_gate_and_split_k_match_unsplit() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // Cover both small row counts (triggering W=8 and W=2 split-K paths,
        // where K4/K6 previously fell back to W=1 and W=2 could overflow smem)
        // and wide row counts (multi-row kernel).
        for &(heads, head_dim, cols) in
            &[(2usize, 8usize, 4096usize), (4, 32, 2048), (16, 64, 2560)]
        {
            let rows = heads * 2 * head_dim;
            let bpr = cols / 32;
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.04)
                .collect();
            let d_x = cuda.alloc_from(&x).unwrap();
            let mut xq = cuda.alloc_i8(bpr * 32).unwrap();
            let mut xs = cuda.alloc_f32(bpr).unwrap();
            quant_decode_quantize_x(&cuda, &mut xq, &mut xs, &d_x, cols, bpr).unwrap();

            // 1. Nq4 table inline Q+gate split vs unsplit + manual deinterleave.
            let group = 64usize;
            let gpr = cols / group;
            let nq_q: Vec<u8> = (0..rows * bpr * 16)
                .map(|i| ((i * 37 + 13) & 0xff) as u8)
                .collect();
            let nq_s: Vec<u16> = (0..rows * gpr)
                .map(|i| ((0.02 + ((i * 11) % 29) as f32 * 0.004).to_bits() >> 16) as u16)
                .collect();
            let d_nqq = cuda.alloc_u8(nq_q.len()).unwrap();
            d_nqq.upload_bytes(&cuda, &nq_q).unwrap();
            let d_nqs = cuda.alloc_f16(nq_s.len()).unwrap();
            d_nqs.upload_u16(&cuda, &nq_s).unwrap();

            let mut y_unsplit = cuda.alloc_f32(rows).unwrap();
            quant_decode_table_dp4a_multi(
                &cuda,
                &mut [QuantTableSegment {
                    q: &d_nqq,
                    scales: &d_nqs,
                    format: TableFormat::Nq4 { group },
                    y: &mut y_unsplit,
                    rows,
                }],
                &xq,
                &xs,
                cols,
                bpr,
            )
            .unwrap();
            let mut y_q = cuda.alloc_f32(rows / 2).unwrap();
            let mut y_g = cuda.alloc_f32(rows / 2).unwrap();
            quant_decode_table_dp4a_multi_split(
                &cuda,
                &mut [QuantTableSegment {
                    q: &d_nqq,
                    scales: &d_nqs,
                    format: TableFormat::Nq4 { group },
                    y: &mut y_q,
                    rows,
                }],
                Some((&mut y_g, head_dim)),
                &xq,
                &xs,
                cols,
                bpr,
            )
            .unwrap();
            let unsplit = download(&cuda, &y_unsplit, rows);
            let got_q = download(&cuda, &y_q, rows / 2);
            let got_g = download(&cuda, &y_g, rows / 2);
            for h in 0..heads {
                let q_want = &unsplit[h * 2 * head_dim..h * 2 * head_dim + head_dim];
                let g_want = &unsplit[h * 2 * head_dim + head_dim..(h + 1) * 2 * head_dim];
                assert_eq!(
                    &got_q[h * head_dim..(h + 1) * head_dim],
                    q_want,
                    "nq4 split Q mismatch ({heads}x{head_dim}, cols={cols})"
                );
                assert_eq!(
                    &got_g[h * head_dim..(h + 1) * head_dim],
                    g_want,
                    "nq4 split gate mismatch ({heads}x{head_dim}, cols={cols})"
                );
            }

            // 2. K4 and K6 single + multi split vs unsplit (covers W=8 and W=2).
            let pos_f32_to_f16 = |v: f32| -> u16 {
                let b = v.to_bits();
                let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
                ((exp as u16) << 10) | (((b >> 13) & 0x3ff) as u16)
            };
            let super_blocks = bpr.div_ceil(8);
            let sup: Vec<u16> = (0..rows * super_blocks)
                .map(|i| pos_f32_to_f16(0.03 + ((i * 7) % 19) as f32 * 0.005))
                .collect();
            let sub: Vec<u8> = (0..rows * bpr).map(|i| ((i * 13) % 63 + 1) as u8).collect();
            let d_sup = cuda.alloc_f16(sup.len()).unwrap();
            d_sup.upload_u16(&cuda, &sup).unwrap();
            let d_sub = cuda.alloc_u8(sub.len()).unwrap();
            d_sub.upload_bytes(&cuda, &sub).unwrap();

            for &(is_k6, bbytes) in &[(false, 16usize), (true, 24usize)] {
                let kq: Vec<u8> = (0..rows * bpr * bbytes)
                    .map(|i| ((i * 53 + 7) & 0xff) as u8)
                    .collect();
                let d_kq = cuda.alloc_u8(kq.len()).unwrap();
                d_kq.upload_bytes(&cuda, &kq).unwrap();
                let mut y_single = cuda.alloc_f32(rows).unwrap();
                let mut y_q = cuda.alloc_f32(rows / 2).unwrap();
                let mut y_g = cuda.alloc_f32(rows / 2).unwrap();
                if is_k6 {
                    quant_decode_k6_dp4a(
                        &cuda,
                        &d_kq,
                        &d_sup,
                        &d_sub,
                        &xq,
                        &xs,
                        &mut y_single,
                        rows,
                        bpr,
                        cols,
                    )
                    .unwrap();
                    quant_decode_k6_dp4a_multi_split(
                        &cuda,
                        &mut [QuantK4Segment {
                            q: &d_kq,
                            super_scales: &d_sup,
                            sub_scales: &d_sub,
                            y: &mut y_q,
                            rows,
                        }],
                        Some((&mut y_g, head_dim)),
                        &xq,
                        &xs,
                        cols,
                        bpr,
                    )
                    .unwrap();
                } else {
                    quant_decode_k4_dp4a(
                        &cuda,
                        &d_kq,
                        &d_sup,
                        &d_sub,
                        &xq,
                        &xs,
                        &mut y_single,
                        rows,
                        bpr,
                        cols,
                    )
                    .unwrap();
                    quant_decode_k4_dp4a_multi_split(
                        &cuda,
                        &mut [QuantK4Segment {
                            q: &d_kq,
                            super_scales: &d_sup,
                            sub_scales: &d_sub,
                            y: &mut y_q,
                            rows,
                        }],
                        Some((&mut y_g, head_dim)),
                        &xq,
                        &xs,
                        cols,
                        bpr,
                    )
                    .unwrap();
                }
                let unsplit = download(&cuda, &y_single, rows);
                let got_q = download(&cuda, &y_q, rows / 2);
                let got_g = download(&cuda, &y_g, rows / 2);
                for h in 0..heads {
                    let q_want = &unsplit[h * 2 * head_dim..h * 2 * head_dim + head_dim];
                    let g_want = &unsplit[h * 2 * head_dim + head_dim..(h + 1) * 2 * head_dim];
                    assert_eq!(
                        &got_q[h * head_dim..(h + 1) * head_dim],
                        q_want,
                        "k{} split Q mismatch ({heads}x{head_dim}, cols={cols})",
                        if is_k6 { 6 } else { 4 }
                    );
                    assert_eq!(
                        &got_g[h * head_dim..(h + 1) * head_dim],
                        g_want,
                        "k{} split gate mismatch ({heads}x{head_dim}, cols={cols})",
                        if is_k6 { 6 } else { 4 }
                    );
                }
            }
        }
    }

    #[test]
    fn aq4_mma_prefill_and_fused_gate_up_act_match_unfused_and_f32() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        if !quant_batch_mma_supported(&cuda) {
            return;
        }
        let rows = 96usize;
        let cols = 256usize;
        let bpr = cols / 32;
        for &(form, group) in &[(mcf::AqForm::Offset, 256usize), (mcf::AqForm::Min, 32usize)] {
            let dtype = mcf::aq_dtype(form);
            let mut src_g: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.137).sin() * 1.4 - 0.15 + ((i % 7) as f32) * 0.04)
                .collect();
            let src_u: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.193).cos() * 1.2 + 0.1 - ((i % 9) as f32) * 0.03)
                .collect();
            // Exercise constant non-zero group (scale == 0, min != 0) on row 0 for Min form.
            if form == mcf::AqForm::Min {
                for v in &mut src_g[..group] {
                    *v = 0.375;
                }
            }
            let pay_g = mcf::encode_aq_tensor(&src_g, rows, cols, dtype).expect("enc g");
            let pay_u = mcf::encode_aq_tensor(&src_u, rows, cols, dtype).expect("enc u");
            let layout =
                mcf::aq_payload_layout_for(&[rows as u64, cols as u64], dtype).expect("layout");
            let upload_aq = |pay: &[u8]| -> (DeviceBuffer, DeviceBuffer, DeviceBuffer) {
                let sb = layout.scale_bytes as usize;
                let bo = layout.bias_off as usize;
                let doff = layout.data_off as usize;
                let halves = |b: &[u8]| -> Vec<u16> {
                    b.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect()
                };
                let sc = cuda.alloc_f16(sb / 2).expect("sc");
                sc.upload_u16(&cuda, &halves(&pay[..sb])).expect("up sc");
                let bi = cuda.alloc_f16(sb / 2).expect("bi");
                bi.upload_u16(&cuda, &halves(&pay[bo..bo + sb]))
                    .expect("up bi");
                let cd = cuda.alloc_u8(pay.len() - doff).expect("cd");
                cd.upload_u8(&cuda, &pay[doff..]).expect("up cd");
                (cd, sc, bi)
            };
            let (cd_g, sc_g, bi_g) = upload_aq(&pay_g);
            let (cd_u, sc_u, bi_u) = upload_aq(&pay_u);
            let mut dense_g = vec![0.0f32; rows * cols];
            for (r, row) in dense_g.chunks_exact_mut(cols).enumerate() {
                mcf::decode_aq_row(&pay_g, &layout, r, row).expect("dec g");
            }

            for &n in &[2usize, 4, 5, 33, 65, 130, 193] {
                let x_host: Vec<f32> = (0..n * cols)
                    .map(|i| (((i * 31 + 11) % 199) as f32 - 99.0) * 0.025)
                    .collect();
                let d_x = cuda.alloc_from(&x_host).expect("x");
                let mut d_xq = cuda.alloc_i8(n * cols).expect("xq");
                let mut d_xsc = cuda.alloc_f32(n * bpr).expect("xsc");
                let mut d_xq2 = cuda.alloc_i8(n * cols).expect("xq2");
                let mut d_xsc2 = cuda.alloc_f32(n * bpr).expect("xsc2");
                let mut d_dp4a = cuda.alloc_f32(n * rows).expect("dp4a");
                let mut d_mma1 = cuda.alloc_f32(n * rows).expect("mma1");
                let mut d_mma2 = cuda.alloc_f32(n * rows).expect("mma2");

                quant_decode_quantize_x_batch(&cuda, &mut d_xq, &mut d_xsc, &d_x, n, cols, bpr)
                    .expect("qx");
                crate::aq_matvec_batch_raw(
                    &cuda,
                    &cd_g,
                    &sc_g,
                    &bi_g,
                    &d_xq,
                    &d_xsc,
                    &mut d_dp4a,
                    rows,
                    n,
                    bpr,
                    cols,
                    group,
                    form,
                )
                .expect("aq dp4a");
                // Reuse the exact `(xq, xsc)` produced above to verify bit/FMA parity
                // between MMA and scalar dp4a, then run again without reuse to exercise
                // `quantize_x_flat_kernel` end-to-end.
                quant_reuse_next();
                quant_matvec_aq4_batch_mma_hilo(
                    &cuda,
                    &cd_g,
                    &sc_g,
                    &bi_g,
                    group,
                    form,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    None,
                    None,
                    &mut d_mma1,
                    rows,
                    n,
                    cols,
                    bpr,
                )
                .expect("aq mma1 reuse");
                let got_dp4a = download(&cuda, &d_dp4a, n * rows);
                let got_mma1_reuse = download(&cuda, &d_mma1, n * rows);
                let diff_reuse = max_abs_diff(&got_mma1_reuse, &got_dp4a);
                let scale = got_dp4a
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()))
                    .max(1e-6);
                assert!(
                    diff_reuse / scale < 1e-5,
                    "aq4 {form:?} n={n}: single-term MMA vs dp4a (same xq) rel diff {:.3e}",
                    diff_reuse / scale
                );

                quant_matvec_aq4_batch_mma_hilo(
                    &cuda,
                    &cd_g,
                    &sc_g,
                    &bi_g,
                    group,
                    form,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    None,
                    None,
                    &mut d_mma1,
                    rows,
                    n,
                    cols,
                    bpr,
                )
                .expect("aq mma1");
                quant_matvec_aq4_batch_mma_hilo(
                    &cuda,
                    &cd_g,
                    &sc_g,
                    &bi_g,
                    group,
                    form,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    Some(&mut d_xq2),
                    Some(&mut d_xsc2),
                    &mut d_mma2,
                    rows,
                    n,
                    cols,
                    bpr,
                )
                .expect("aq mma2");

                let got_mma1 = download(&cuda, &d_mma1, n * rows);
                let got_mma2 = download(&cuda, &d_mma2, n * rows);
                let mut worst_q8 = 0.0f64;
                let mut worst_hilo = 0.0f64;
                for t in 0..n {
                    let xt = &x_host[t * cols..(t + 1) * cols];
                    for r in 0..rows {
                        let want: f64 = (0..cols)
                            .map(|c| f64::from(dense_g[r * cols + c]) * f64::from(xt[c]))
                            .sum();
                        let s: f64 = (0..cols)
                            .map(|c| (f64::from(dense_g[r * cols + c]) * f64::from(xt[c])).abs())
                            .sum();
                        worst_q8 =
                            worst_q8.max((f64::from(got_mma1[t * rows + r]) - want).abs() / s);
                        worst_hilo =
                            worst_hilo.max((f64::from(got_mma2[t * rows + r]) - want).abs() / s);
                    }
                }
                assert!(
                    worst_q8 < 5e-3,
                    "aq4 {form:?} n={n}: single-term MMA residual {worst_q8:.3e}"
                );
                assert!(
                    worst_hilo < 5e-4,
                    "aq4 {form:?} n={n}: hi/lo MMA residual {worst_hilo:.3e}"
                );

                // Fused gate_up_act (SiLU & GELU, with & without epilogue quant).
                let mut d_up = cuda.alloc_f32(n * rows).expect("up");
                let mut d_ref = cuda.alloc_f32(n * rows).expect("ref");
                let mut d_fused = cuda.alloc_f32(n * rows).expect("fused");
                let mut d_oxq = cuda.alloc_i8(n * rows).expect("oxq");
                let mut d_oxsc = cuda.alloc_f32(n * (rows / 32)).expect("oxsc");
                quant_matvec_aq4_batch_mma_hilo(
                    &cuda, &cd_u, &sc_u, &bi_u, group, form, &d_x, &mut d_xq, &mut d_xsc, None,
                    None, &mut d_up, rows, n, cols, bpr,
                )
                .expect("aq up");
                for act in [QuantActivation::Silu, QuantActivation::Gelu] {
                    match act {
                        QuantActivation::Silu => {
                            crate::silu_mul_n(&cuda, &mut d_ref, &d_mma1, &d_up, n * rows)
                                .expect("silu");
                        }
                        QuantActivation::Gelu => {
                            crate::gelu_mul_n(&cuda, &mut d_ref, &d_mma1, &d_up, n * rows)
                                .expect("gelu");
                        }
                        QuantActivation::None => unreachable!(),
                    }
                    quant_matvec_aq4_gate_up_act_batch_mma(
                        &cuda,
                        &cd_g,
                        &sc_g,
                        &bi_g,
                        &cd_u,
                        &sc_u,
                        &bi_u,
                        group,
                        form,
                        &d_x,
                        &mut d_xq,
                        &mut d_xsc,
                        &mut d_fused,
                        None,
                        rows,
                        n,
                        cols,
                        bpr,
                        act,
                    )
                    .expect("aq fused");
                    let got_f = download(&cuda, &d_fused, n * rows);
                    let want_f = download(&cuda, &d_ref, n * rows);
                    let diff_f = max_abs_diff(&got_f, &want_f);
                    assert_eq!(diff_f, 0.0, "aq4 {form:?} {act:?} n={n} fused mismatch");

                    quant_matvec_aq4_gate_up_act_batch_mma(
                        &cuda,
                        &cd_g,
                        &sc_g,
                        &bi_g,
                        &cd_u,
                        &sc_u,
                        &bi_u,
                        group,
                        form,
                        &d_x,
                        &mut d_xq,
                        &mut d_xsc,
                        &mut d_fused,
                        Some((&mut d_oxq, &mut d_oxsc)),
                        rows,
                        n,
                        cols,
                        bpr,
                        act,
                    )
                    .expect("aq fused quant");
                    let mut got_xq = vec![0i8; n * rows];
                    let mut got_xsc = vec![0f32; n * (rows / 32)];
                    d_oxq.download_i8(&cuda, &mut got_xq).expect("dl oxq");
                    d_oxsc.download(&cuda, &mut got_xsc).expect("dl oxsc");
                    for blk in 0..n * (rows / 32) {
                        let sl = &want_f[blk * 32..(blk + 1) * 32];
                        let sc = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 127.0;
                        assert_eq!(got_xsc[blk], sc, "aq4 epilogue scale mismatch blk={blk}");
                        for (lane, &v) in sl.iter().enumerate() {
                            let qf = if sc > 0.0 {
                                (v / sc).clamp(-127.0, 127.0)
                            } else {
                                0.0
                            };
                            assert_eq!(
                                got_xq[blk * 32 + lane],
                                qf.round_ties_even() as i8,
                                "aq4 epilogue code mismatch blk={blk} lane={lane}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn aq4_few_and_tile_groups_and_tails_match_reference() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        if !quant_batch_mma_supported(&cuda) {
            return;
        }
        let upload_f16 = |data: &[u16]| -> DeviceBuffer {
            let buf = cuda.alloc_f16(data.len()).expect("alloc f16");
            buf.upload_u16(&cuda, data).expect("upload u16");
            buf
        };
        let make_codes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((i * 53 + seed * 17 + 7) & 0xFF) as u8)
                .collect()
        };
        let make_scales = |len: usize, seed: usize| -> Vec<u16> {
            (0..len)
                .map(|i| {
                    let v = 0.04 + (((i * 19 + seed * 11) % 23) as f32) * 0.015;
                    mcf::float32_to_fp16(v)
                })
                .collect()
        };
        let make_biases = |len: usize, seed: usize, form: mcf::AqForm| -> Vec<u16> {
            (0..len)
                .map(|i| {
                    let base = (((i * 23 + seed * 7) % 19) as f32) - 9.0;
                    let v = match form {
                        mcf::AqForm::Offset => base * 0.75,
                        mcf::AqForm::Min => base * 0.08,
                    };
                    mcf::float32_to_fp16(v)
                })
                .collect()
        };
        let decode_dense = |codes: &[u8],
                            scales: &[u16],
                            biases: &[u16],
                            rows: usize,
                            cols: usize,
                            group: usize,
                            form: mcf::AqForm|
         -> Vec<f32> {
            let bpr = cols / 32;
            let gpr = cols.div_ceil(group);
            let mut dense = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let blk = r * bpr + (c / 32);
                    let byte = codes[blk * 16 + ((c % 32) / 2)];
                    let code = if (c & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                    let gi = r * gpr + (c / group);
                    let sc = mcf::fp16_to_f32(scales[gi]);
                    let raw_b = mcf::fp16_to_f32(biases[gi]);
                    let bias = match form {
                        mcf::AqForm::Offset => raw_b * sc,
                        mcf::AqForm::Min => raw_b,
                    };
                    dense[r * cols + c] = sc * f32::from(code) + bias;
                }
            }
            dense
        };

        // Cover `few_kernel` with ragged rows/cols/groups (70x576, n=17),
        // `tile_kernel` with ragged rows (134x512, n=72), and epilogue int8
        // quantization on both `few` (160x512, n=17) and `tile` (160x512, n=136).
        for &(rows, cols, n) in &[
            (70usize, 576usize, 17usize),
            (134, 512, 72),
            (160, 512, 17),
            (160, 512, 136),
        ] {
            let bpr = cols / 32;
            let x_host: Vec<f32> = (0..n * cols)
                .map(|i| (((i * 31 + 13) % 199) as f32 - 99.0) * 0.025)
                .collect();
            let d_x = cuda.alloc_from(&x_host).expect("x");
            let mut d_xq = cuda.alloc_i8(n * cols).expect("xq");
            let mut d_xsc = cuda.alloc_f32(n * bpr).expect("xsc");
            let mut d_dp4a = cuda.alloc_f32(n * rows).expect("dp4a");
            let mut d_gate = cuda.alloc_f32(n * rows).expect("gate");
            let mut d_up = cuda.alloc_f32(n * rows).expect("up");
            let mut d_ref = cuda.alloc_f32(n * rows).expect("ref");
            let mut d_fused = cuda.alloc_f32(n * rows).expect("fused");

            for &group in &[32usize, 64, 128, 256] {
                let gpr = cols.div_ceil(group);
                for &form in &[mcf::AqForm::Offset, mcf::AqForm::Min] {
                    let codes_g = make_codes(rows * bpr * 16, group + 1);
                    let mut scales_g = make_scales(rows * gpr, group + 3);
                    let mut biases_g = make_biases(rows * gpr, group + 5, form);
                    // Exercise constant non-zero group (scale == 0, bias != 0) on row 0.
                    if form == mcf::AqForm::Min {
                        scales_g[0] = mcf::float32_to_fp16(0.0);
                        biases_g[0] = mcf::float32_to_fp16(0.375);
                    }
                    let codes_u = make_codes(rows * bpr * 16, group + 17);
                    let scales_u = make_scales(rows * gpr, group + 19);
                    let biases_u = make_biases(rows * gpr, group + 23, form);

                    let cd_g = upload_u8(&cuda, &codes_g);
                    let sc_g = upload_f16(&scales_g);
                    let bi_g = upload_f16(&biases_g);
                    let cd_u = upload_u8(&cuda, &codes_u);
                    let sc_u = upload_f16(&scales_u);
                    let bi_u = upload_f16(&biases_u);

                    // 1. Standalone MMA vs scalar dp4a on identical `(xq, xsc)`.
                    quant_decode_quantize_x_batch(&cuda, &mut d_xq, &mut d_xsc, &d_x, n, cols, bpr)
                        .expect("qx");
                    crate::aq_matvec_batch_raw(
                        &cuda,
                        &cd_g,
                        &sc_g,
                        &bi_g,
                        &d_xq,
                        &d_xsc,
                        &mut d_dp4a,
                        rows,
                        n,
                        bpr,
                        cols,
                        group,
                        form,
                    )
                    .expect("aq dp4a");
                    quant_reuse_next();
                    quant_matvec_aq4_batch_mma_hilo(
                        &cuda,
                        &cd_g,
                        &sc_g,
                        &bi_g,
                        group,
                        form,
                        &d_x,
                        &mut d_xq,
                        &mut d_xsc,
                        None,
                        None,
                        &mut d_gate,
                        rows,
                        n,
                        cols,
                        bpr,
                    )
                    .expect("aq mma reuse");
                    let got_dp4a = download(&cuda, &d_dp4a, n * rows);
                    let got_reuse = download(&cuda, &d_gate, n * rows);
                    let scale_mag = got_dp4a
                        .iter()
                        .fold(0.0f32, |m, v| m.max(v.abs()))
                        .max(1e-6);
                    let rel_dp4a = max_abs_diff(&got_reuse, &got_dp4a) / scale_mag;
                    assert!(
                        rel_dp4a < 1e-5,
                        "aq4-{group} {form:?} ({rows}x{n}x{cols}) MMA vs dp4a rel={rel_dp4a:.3e}"
                    );

                    // 2. End-to-end standalone MMA vs exact CPU dense reference.
                    quant_matvec_aq4_batch_mma_hilo(
                        &cuda,
                        &cd_g,
                        &sc_g,
                        &bi_g,
                        group,
                        form,
                        &d_x,
                        &mut d_xq,
                        &mut d_xsc,
                        None,
                        None,
                        &mut d_gate,
                        rows,
                        n,
                        cols,
                        bpr,
                    )
                    .expect("aq gate");
                    let got_gate = download(&cuda, &d_gate, n * rows);
                    let dense_g =
                        decode_dense(&codes_g, &scales_g, &biases_g, rows, cols, group, form);
                    let mut worst_rel = 0.0f64;
                    let mut wrong_rel = 0.0f64;
                    for t in 0..n {
                        let xt = &x_host[t * cols..(t + 1) * cols];
                        let wt = &x_host[((t + 1) % n) * cols..((t + 1) % n + 1) * cols];
                        for r in 0..rows {
                            let mut want = 0.0f64;
                            let mut denom = 0.0f64;
                            let mut wrong = 0.0f64;
                            for c in 0..cols {
                                let w = f64::from(dense_g[r * cols + c]);
                                want += w * f64::from(xt[c]);
                                denom += (w * f64::from(xt[c])).abs();
                                wrong += w * f64::from(wt[c]);
                            }
                            let got = f64::from(got_gate[t * rows + r]);
                            worst_rel = worst_rel.max((got - want).abs() / denom.max(1e-6));
                            wrong_rel = wrong_rel.max((got - wrong).abs() / denom.max(1e-6));
                        }
                    }
                    assert!(
                        worst_rel < 5e-3,
                        "aq4-{group} {form:?} ({rows}x{n}x{cols}) dense residual={worst_rel:.3e} wrong={wrong_rel:.3e}"
                    );
                    assert!(
                        wrong_rel > 0.25,
                        "aq4-{group} {form:?} ({rows}x{n}x{cols}) discrimination={wrong_rel:.3e}"
                    );

                    // 3. Fused gate+up+act matches unfused bit-for-bit across SiLU and GELU.
                    quant_matvec_aq4_batch_mma_hilo(
                        &cuda, &cd_u, &sc_u, &bi_u, group, form, &d_x, &mut d_xq, &mut d_xsc, None,
                        None, &mut d_up, rows, n, cols, bpr,
                    )
                    .expect("aq up");
                    let got_up = download(&cuda, &d_up, n * rows);
                    for act in [QuantActivation::Silu, QuantActivation::Gelu] {
                        match act {
                            QuantActivation::Silu => {
                                crate::silu_mul_n(&cuda, &mut d_ref, &d_gate, &d_up, n * rows)
                                    .expect("silu");
                            }
                            QuantActivation::Gelu => {
                                crate::gelu_mul_n(&cuda, &mut d_ref, &d_gate, &d_up, n * rows)
                                    .expect("gelu");
                            }
                            QuantActivation::None => unreachable!(),
                        }
                        quant_matvec_aq4_gate_up_act_batch_mma(
                            &cuda,
                            &cd_g,
                            &sc_g,
                            &bi_g,
                            &cd_u,
                            &sc_u,
                            &bi_u,
                            group,
                            form,
                            &d_x,
                            &mut d_xq,
                            &mut d_xsc,
                            &mut d_fused,
                            None,
                            rows,
                            n,
                            cols,
                            bpr,
                            act,
                        )
                        .expect("aq fused");
                        let got_f = download(&cuda, &d_fused, n * rows);
                        let want_f = download(&cuda, &d_ref, n * rows);
                        let diff_f = max_abs_diff(&got_f, &want_f);
                        let disc_f = max_abs_diff(&got_f, &got_up);
                        assert_eq!(
                            diff_f, 0.0,
                            "aq4-{group} {form:?} {act:?} ({rows}x{n}x{cols}) fused diff={diff_f:.3e}"
                        );
                        assert!(
                            disc_f > 1e-2,
                            "aq4-{group} {form:?} {act:?} ({rows}x{n}x{cols}) discrimination={disc_f:.3e}"
                        );

                        if rows.is_multiple_of(32) && act == QuantActivation::Silu {
                            let mut d_oxq = cuda.alloc_i8(n * rows).expect("oxq");
                            let mut d_oxsc = cuda.alloc_f32(n * (rows / 32)).expect("oxsc");
                            quant_matvec_aq4_gate_up_act_batch_mma(
                                &cuda,
                                &cd_g,
                                &sc_g,
                                &bi_g,
                                &cd_u,
                                &sc_u,
                                &bi_u,
                                group,
                                form,
                                &d_x,
                                &mut d_xq,
                                &mut d_xsc,
                                &mut d_fused,
                                Some((&mut d_oxq, &mut d_oxsc)),
                                rows,
                                n,
                                cols,
                                bpr,
                                act,
                            )
                            .expect("aq fused quant");
                            let mut got_xq = vec![0i8; n * rows];
                            let mut got_xsc = vec![0f32; n * (rows / 32)];
                            d_oxq.download_i8(&cuda, &mut got_xq).expect("dl oxq");
                            d_oxsc.download(&cuda, &mut got_xsc).expect("dl oxsc");
                            for blk in 0..n * (rows / 32) {
                                let sl = &want_f[blk * 32..(blk + 1) * 32];
                                let sc = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 127.0;
                                assert_eq!(
                                    got_xsc[blk], sc,
                                    "aq4-{group} {form:?} ({rows}x{n}x{cols}) epilogue scale blk={blk}"
                                );
                                for (lane, &v) in sl.iter().enumerate() {
                                    let qf = if sc > 0.0 {
                                        (v / sc).clamp(-127.0, 127.0)
                                    } else {
                                        0.0
                                    };
                                    assert_eq!(
                                        got_xq[blk * 32 + lane],
                                        qf.round_ties_even() as i8,
                                        "aq4-{group} {form:?} ({rows}x{n}x{cols}) epilogue code blk={blk} lane={lane}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tc2_tc3_tq_fused_gate_up_act_batch_mma_matches_unfused() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        if !quant_batch_mma_supported(&cuda) {
            return;
        }
        let rows = 96usize;
        let cols = 256usize;
        let bpr = cols / 32;
        let make_bytes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((i * 53 + seed * 17 + 7) & 0xff) as u8)
                .collect()
        };
        let make_bf16 = |len: usize, seed: usize| -> Vec<u16> {
            (0..len)
                .map(|i| {
                    let v = 0.02 + (((i * 19 + seed * 7) % 31) as f32) * 0.005;
                    (v.to_bits() >> 16) as u16
                })
                .collect()
        };
        for format in [
            TableFormat::Tc { bits: 2, group: 64 },
            TableFormat::Tc { bits: 3, group: 64 },
            TableFormat::Tq { group: 128 },
        ] {
            let data_bytes = format.data_bytes(rows, cols).expect("data_bytes");
            let scale_elems = rows * cols.div_ceil(format.group());
            let qg = upload_u8(&cuda, &make_bytes(data_bytes, 3));
            let qu = upload_u8(&cuda, &make_bytes(data_bytes, 19));
            let sg = cuda.alloc_f16(scale_elems).expect("sg");
            sg.upload_u16(&cuda, &make_bf16(scale_elems, 5))
                .expect("up sg");
            let su = cuda.alloc_f16(scale_elems).expect("su");
            su.upload_u16(&cuda, &make_bf16(scale_elems, 23))
                .expect("up su");

            for &n in &[2usize, 4, 8, 33, 65, 130] {
                let x_host: Vec<f32> = (0..n * cols)
                    .map(|i| (((i * 29 + 13) % 199) as f32 - 99.0) * 0.03)
                    .collect();
                let d_x = cuda.alloc_from(&x_host).expect("x");
                let mut d_xq = cuda.alloc_i8(n * cols).expect("xq");
                let mut d_xsc = cuda.alloc_f32(n * bpr).expect("xsc");
                let mut d_gate = cuda.alloc_f32(n * rows).expect("gate");
                let mut d_up = cuda.alloc_f32(n * rows).expect("up");
                let mut d_ref = cuda.alloc_f32(n * rows).expect("ref");
                let mut d_fused = cuda.alloc_f32(n * rows).expect("fused");
                let mut d_oxq = cuda.alloc_i8(n * rows).expect("oxq");
                let mut d_oxsc = cuda.alloc_f32(n * (rows / 32)).expect("oxsc");

                quant_matvec_table_batch_mma_hilo(
                    &cuda,
                    &qg,
                    &sg,
                    format,
                    &d_x,
                    &mut d_xq,
                    &mut d_xsc,
                    None,
                    None,
                    &mut d_gate,
                    rows,
                    n,
                    cols,
                    bpr,
                )
                .expect("table gate");
                quant_matvec_table_batch_mma_hilo(
                    &cuda, &qu, &su, format, &d_x, &mut d_xq, &mut d_xsc, None, None, &mut d_up,
                    rows, n, cols, bpr,
                )
                .expect("table up");

                for act in [QuantActivation::Silu, QuantActivation::Gelu] {
                    match act {
                        QuantActivation::Silu => {
                            crate::silu_mul_n(&cuda, &mut d_ref, &d_gate, &d_up, n * rows)
                                .expect("silu");
                        }
                        QuantActivation::Gelu => {
                            crate::gelu_mul_n(&cuda, &mut d_ref, &d_gate, &d_up, n * rows)
                                .expect("gelu");
                        }
                        QuantActivation::None => unreachable!(),
                    }
                    quant_matvec_table_gate_up_act_batch_mma(
                        &cuda,
                        &qg,
                        &sg,
                        &qu,
                        &su,
                        format,
                        &d_x,
                        &mut d_xq,
                        &mut d_xsc,
                        &mut d_fused,
                        None,
                        rows,
                        n,
                        cols,
                        bpr,
                        act,
                    )
                    .expect("table fused");
                    let got = download(&cuda, &d_fused, n * rows);
                    let want = download(&cuda, &d_ref, n * rows);
                    let diff = max_abs_diff(&got, &want);
                    let wrong = max_abs_diff(&got, &download(&cuda, &d_up, n * rows));
                    assert_eq!(diff, 0.0, "{format:?} {act:?} n={n}: fused diff {diff}");
                    assert!(
                        wrong > 1e-2,
                        "{format:?} {act:?} n={n}: discrimination {wrong}"
                    );

                    quant_matvec_table_gate_up_act_batch_mma(
                        &cuda,
                        &qg,
                        &sg,
                        &qu,
                        &su,
                        format,
                        &d_x,
                        &mut d_xq,
                        &mut d_xsc,
                        &mut d_fused,
                        Some((&mut d_oxq, &mut d_oxsc)),
                        rows,
                        n,
                        cols,
                        bpr,
                        act,
                    )
                    .expect("table fused quant");
                    let mut got_xq = vec![0i8; n * rows];
                    let mut got_xsc = vec![0f32; n * (rows / 32)];
                    d_oxq.download_i8(&cuda, &mut got_xq).expect("dl oxq");
                    d_oxsc.download(&cuda, &mut got_xsc).expect("dl oxsc");
                    for blk in 0..n * (rows / 32) {
                        let sl = &want[blk * 32..(blk + 1) * 32];
                        let sc = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 127.0;
                        assert_eq!(got_xsc[blk], sc, "{format:?} epilogue scale mismatch");
                        for (lane, &v) in sl.iter().enumerate() {
                            let qf = if sc > 0.0 {
                                (v / sc).clamp(-127.0, 127.0)
                            } else {
                                0.0
                            };
                            assert_eq!(
                                got_xq[blk * 32 + lane],
                                qf.round_ties_even() as i8,
                                "{format:?} epilogue code mismatch"
                            );
                        }
                    }
                }
            }
        }
    }
}
