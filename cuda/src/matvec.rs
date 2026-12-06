//! Fused normalisation/matvec and quantized matvec (single-vector and batched).

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, count, dim};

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

fn require(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    let got = buffer.len;
    if got < needed {
        return Err(CudaError::invalid(
            operation,
            format!("{name} holds {got} elements, kernel needs {needed}"),
        ));
    }
    Ok(())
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

fn check_k4_layout(
    operation: &'static str,
    q_data: &DeviceBuffer,
    super_scales: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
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
    require(operation, q_data, blocks * 16, "q_data")?;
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
    let blocks = rows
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
    require_dtype(operation, q_data, DType::U8, "q_data")?;
    require_dtype(operation, scales, DType::F16, scales_name)?;
    require(operation, q_data, blocks * 16, "q_data")?;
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
    const OP: &str = "mantleCudaQuantDecodeQuantizeX";
    if blocks_per_row == 0 || blocks_per_row * 32 < cols {
        return Err(CudaError::invalid(
            OP,
            format!("blocks_per_row ({blocks_per_row}) does not cover cols ({cols})"),
        ));
    }
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;
    require(OP, x, cols, "x")?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    // SAFETY: the quantized block and scale buffers cover the block count and
    // the activation covers `cols`; the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeQuantizeX(
                x.f32_const(OP)?,
                xq.i8_ptr(OP)?,
                xs.f32_ptr(OP)?,
                cols_cuda,
                bpr_cuda,
                cuda.stream,
            )
        },
        OP,
    )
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
                cuda.stream,
            )
        },
        OP,
    )
}

/// Multi-segment variant of [`quant_decode_dp4a`]: up to four matrices share
/// one quantized activation.
pub fn quant_decode_dp4a_multi(
    cuda: &Cuda,
    segments: &mut [QuantSegment<'_>],
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantDecodeDp4aMulti";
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
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;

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
    // SAFETY: every populated segment covers its declared shape, unused slots
    // are null and excluded by `n_segs`, the quantized activation covers
    // `blocks_per_row * 32`, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeDp4aMulti(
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
                count(OP, "n_segs", segments.len())?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `y = W * x` on raw-K4 weights with a pre-quantized int8 activation (`__dp4a`).
///
/// Shares the ADR-010 numeric contract with [`quant_decode_dp4a`]: activations
/// are quantized per 32-element block and integer dots are exact, while the
/// float scale fold differs in summation order from [`quant_matvec_k4`].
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
    const OP: &str = "mantleCudaQuantDecodeK4Dp4a";
    check_k4_layout(
        OP,
        q_data,
        super_scales_f16,
        sub_scales,
        rows,
        cols,
        blocks_per_row,
    )?;
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;
    require(OP, y, rows, "y")?;
    // SAFETY: K4 weight layout and quantized activation lengths are validated
    // above and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeK4Dp4a(
                q_data.u8_const(OP)?,
                super_scales_f16.u16_const(OP)?,
                sub_scales.u8_const(OP)?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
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

/// Multi-segment variant of [`quant_decode_k4_dp4a`]: up to four raw-K4
/// matrices share one pre-quantized activation in a single kernel launch.
pub fn quant_decode_k4_dp4a_multi(
    cuda: &Cuda,
    segments: &mut [QuantK4Segment<'_>],
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantDecodeK4Dp4aMulti";
    if segments.is_empty() || segments.len() > 4 {
        return Err(CudaError::invalid(OP, "segments must hold 1..=4 entries"));
    }
    for segment in segments.iter() {
        check_k4_layout(
            OP,
            segment.q,
            segment.super_scales,
            segment.sub_scales,
            segment.rows,
            cols,
            blocks_per_row,
        )?;
        require(OP, segment.y, segment.rows, "segment.y")?;
    }
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;

    let mut q_ptrs = [std::ptr::null(); 4];
    let mut sup_ptrs = [std::ptr::null(); 4];
    let mut sub_ptrs = [std::ptr::null(); 4];
    let mut y_ptrs = [std::ptr::null_mut(); 4];
    let mut row_counts = [0i32; 4];
    for (index, segment) in segments.iter().enumerate() {
        q_ptrs[index] = segment.q.u8_const(OP)?;
        sup_ptrs[index] = segment.super_scales.u16_const(OP)?;
        sub_ptrs[index] = segment.sub_scales.u8_const(OP)?;
        y_ptrs[index] = segment.y.f32_ptr(OP)?;
        row_counts[index] = dim(OP, "segment.rows", segment.rows)?;
    }
    // SAFETY: every populated segment covers its declared K4 shape, unused
    // slots are null and excluded by `n_segs`, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeK4Dp4aMulti(
                q_ptrs[0],
                sup_ptrs[0],
                sub_ptrs[0],
                y_ptrs[0],
                row_counts[0],
                q_ptrs[1],
                sup_ptrs[1],
                sub_ptrs[1],
                y_ptrs[1],
                row_counts[1],
                q_ptrs[2],
                sup_ptrs[2],
                sub_ptrs[2],
                y_ptrs[2],
                row_counts[2],
                q_ptrs[3],
                sup_ptrs[3],
                sub_ptrs[3],
                y_ptrs[3],
                row_counts[3],
                count(OP, "n_segs", segments.len())?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                cuda.stream,
            )
        },
        OP,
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

/// `y = W * x` for the raw K4 layout with `f32` activations.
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
    const OP: &str = "mantleCudaQuantMatVecK4F32";
    check_k4_layout(
        OP,
        q_data,
        super_scales_f16,
        sub_scales,
        rows,
        cols,
        blocks_per_row,
    )?;
    require(OP, x, cols, "x")?;
    require(OP, y, rows, "y")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let q_ptr = q_data.u8_const(OP)?;
    let super_ptr = super_scales_f16.u16_const(OP)?;
    let sub_ptr = sub_scales.u8_const(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let y_ptr = y.f32_ptr(OP)?;
    // SAFETY: the K4 layout and activation lengths are checked above and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecK4F32(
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
        OP,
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
    check_k4_layout(
        OP,
        q_data,
        super_scales_f16,
        sub_scales,
        rows,
        cols,
        blocks_per_row,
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
        let (Some(xq2), Some(xsc2)) = (xq2, xsc2) else {
            return Err(CudaError::invalid(op, "xq2 and xsc2 are required"));
        };
        let xq2_ptr = xq2.i8_ptr(op)?;
        let xsc2_ptr = xsc2.f32_ptr(op)?;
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

/// Cached-int8 two-term (14-bit) tensor-core batch, bit-identical to dp4a.
pub fn quant_matvec_cached_batch_mma_hilo(
    cuda: &Cuda,
    q: &DeviceBuffer,
    scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: &mut DeviceBuffer,
    xsc2: &mut DeviceBuffer,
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
        Some(xq2),
        Some(xsc2),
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
        "k4" => check_k4_layout(
            op,
            q_data,
            super_scales.ok_or_else(|| CudaError::invalid(op, "super_scales is required"))?,
            sub_scales.ok_or_else(|| CudaError::invalid(op, "sub_scales is required"))?,
            rows,
            cols,
            blocks_per_row,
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

    let (super_ptr, sub_ptr, scales_ptr) = if layout == "k4" {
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
        let code = if layout == "k4" {
            // SAFETY: K4 layout and activation lengths are checked; unused
            // pointers are null.
            unsafe {
                ffi::mantleCudaQuantMatVecK4Batch(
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
        let (Some(xq2), Some(xsc2)) = (xq2, xsc2) else {
            return Err(CudaError::invalid(op, "xq2 and xsc2 are required"));
        };
        let xq2_ptr = xq2.i8_ptr(op)?;
        let xsc2_ptr = xsc2.f32_ptr(op)?;
        if layout == "k4" {
            // SAFETY: all buffers meet the checked layout and scratch lengths.
            unsafe {
                ffi::mantleCudaQuantMatVecK4BatchMMAHilo(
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
        if layout == "k4" {
            // SAFETY: all buffers meet the checked layout and scratch lengths.
            unsafe {
                ffi::mantleCudaQuantMatVecK4BatchDp4a(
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
    } else if layout == "k4" {
        // SAFETY: all buffers meet the checked layout and scratch lengths.
        unsafe {
            ffi::mantleCudaQuantMatVecK4BatchMMA(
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
    launch_raw(
        cuda,
        "k4",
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
    launch_raw(
        cuda,
        "k4",
        q_data,
        Some(super_scales_f16),
        Some(sub_scales),
        None,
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
    launch_raw(
        cuda,
        "k4",
        q_data,
        Some(super_scales_f16),
        Some(sub_scales),
        None,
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

/// K4 raw batch with two-term (14-bit) tensor cores.
pub fn quant_matvec_k4_batch_mma_hilo(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    super_scales_f16: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: &mut DeviceBuffer,
    xsc2: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    launch_raw(
        cuda,
        "k4",
        q_data,
        Some(super_scales_f16),
        Some(sub_scales),
        None,
        x,
        Some(xq),
        Some(xsc),
        Some(xq2),
        Some(xsc2),
        y,
        rows,
        n,
        cols,
        blocks_per_row,
        BatchEngine::MmaHilo,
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

/// Q4 raw batch with two-term (14-bit) tensor cores.
pub fn quant_matvec_q4_batch_mma_hilo(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_f16: &DeviceBuffer,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: &mut DeviceBuffer,
    xsc2: &mut DeviceBuffer,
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
        Some(xq2),
        Some(xsc2),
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
    let op = "mxfp8_matvec_f32";
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if !cols.is_multiple_of(32) {
        return Err(CudaError::invalid(
            op,
            format!("cols {cols} must be a multiple of 32"),
        ));
    }
    require_dtype(op, codes, DType::U8, "codes")?;
    require_dtype(op, scales, DType::U8, "scales")?;
    require_dtype(op, x, DType::F32, "x")?;
    require_dtype(op, y, DType::F32, "y")?;
    let need_codes = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(op, "codes size overflows usize"))?;
    let need_scales = rows
        .checked_mul(cols / 32)
        .ok_or_else(|| CudaError::invalid(op, "scales size overflows usize"))?;
    require(op, codes, need_codes, "codes")?;
    require(op, scales, need_scales, "scales")?;
    require(op, x, cols, "x")?;
    require(op, y, rows, "y")?;

    let status = unsafe {
        ffi::mantleCudaMxfp8MatVecF32(
            codes.u8_const(op)?,
            scales.u8_const(op)?,
            x.f32_const(op)?,
            y.f32_ptr(op)?,
            dim(op, "rows", rows)?,
            dim(op, "cols", cols)?,
            cuda.stream,
        )
    };
    check(status, op)
}

/// One raw-nq4 weight matrix and output buffer of a fused multi-segment decode.
pub struct QuantNq4Segment<'a> {
    /// Packed 4-bit level indices, `rows * blocks_per_row * 16` bytes.
    pub q: &'a DeviceBuffer,
    /// One bf16 scale per `group` columns per row, stored as `f16`-typed bytes.
    pub scales: &'a DeviceBuffer,
    /// Scale group in columns: 32, 64 or 128.
    pub group: usize,
    /// Output, `rows` elements; overwritten.
    pub y: &'a mut DeviceBuffer,
    /// Rows in this segment.
    pub rows: usize,
}

fn check_nq4_layout(
    operation: &'static str,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    group: usize,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    if !matches!(group, 32 | 64 | 128) {
        return Err(CudaError::invalid(
            operation,
            format!("nq4 group {group} is not 32, 64 or 128"),
        ));
    }
    check_packed4_layout(
        operation,
        q_data,
        scales_bf16,
        "scales_bf16",
        rows * cols.div_ceil(group),
        rows,
        cols,
        blocks_per_row,
    )
}

/// Multi-segment raw-nq4 decode matvec: up to four matrices that share one
/// pre-quantized activation (see [`quant_decode_quantize_x`]) in one launch.
///
/// The weights stay packed and are expanded through the nq4 level table in
/// registers. The integer dots are exact and the float fold follows the
/// cached-int8 [`quant_decode_dp4a`] lane for lane, so the output matches it
/// bit for bit.
pub fn quant_decode_nq4_dp4a_multi(
    cuda: &Cuda,
    segments: &mut [QuantNq4Segment<'_>],
    xq: &DeviceBuffer,
    xs: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantDecodeNq4Dp4a";
    if segments.is_empty() || segments.len() > 4 {
        return Err(CudaError::invalid(OP, "segments must hold 1..=4 entries"));
    }
    for segment in segments.iter() {
        check_nq4_layout(
            OP,
            segment.q,
            segment.scales,
            segment.group,
            segment.rows,
            cols,
            blocks_per_row,
        )?;
        require(OP, segment.y, segment.rows, "segment.y")?;
    }
    require_dtype(OP, xq, DType::I8, "xq")?;
    require_dtype(OP, xs, DType::F32, "xs")?;
    require(OP, xq, blocks_per_row * 32, "xq")?;
    require(OP, xs, blocks_per_row, "xs")?;

    let mut q_ptrs = [std::ptr::null(); 4];
    let mut s_ptrs = [std::ptr::null(); 4];
    let mut y_ptrs = [std::ptr::null_mut(); 4];
    let mut row_counts = [0i32; 4];
    let mut groups = [0i32; 4];
    for (index, segment) in segments.iter().enumerate() {
        q_ptrs[index] = segment.q.u8_const(OP)?;
        s_ptrs[index] = segment.scales.u16_const(OP)?;
        y_ptrs[index] = segment.y.f32_ptr(OP)?;
        row_counts[index] = dim(OP, "segment.rows", segment.rows)?;
        groups[index] = dim(OP, "segment.group", segment.group)?;
    }
    // SAFETY: every populated segment covers its checked nq4 shape, the
    // pointer arrays outlive the call, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantDecodeNq4Dp4a(
                q_ptrs.as_ptr(),
                s_ptrs.as_ptr(),
                y_ptrs.as_ptr(),
                row_counts.as_ptr(),
                groups.as_ptr(),
                count(OP, "n_segs", segments.len())?,
                xq.i8_const(OP)?,
                xs.f32_const(OP)?,
                dim(OP, "cols", cols)?,
                dim(OP, "blocks_per_row", blocks_per_row)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `y = W * x` for the raw nq4 layout with `f32` activations. Bit-identical to
/// [`quant_matvec_int8_blocks`] on the int8 expansion of the same weights.
pub fn quant_matvec_nq4(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    group: usize,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQuantMatVecNq4F32";
    check_nq4_layout(OP, q_data, scales_bf16, group, rows, cols, blocks_per_row)?;
    require(OP, x, cols, "x")?;
    require(OP, y, rows, "y")?;
    // SAFETY: the nq4 layout and activation lengths are checked above and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecNq4F32(
                q_data.u8_const(OP)?,
                scales_bf16.u16_const(OP)?,
                dim(OP, "group", group)?,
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

/// Raw nq4 batch with `f32` activations.
pub fn quant_matvec_nq4_batch(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    group: usize,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecNq4Batch";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_nq4_layout(op, q_data, scales_bf16, group, rows, cols, blocks_per_row)?;
    shape.validate(op, x, y, BatchEngine::F32)?;
    // SAFETY: the nq4 layout and activation lengths are checked above and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecNq4Batch(
                q_data.u8_const(op)?,
                scales_bf16.u16_const(op)?,
                dim(op, "group", group)?,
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

/// Raw nq4 two-term (14-bit) tensor-core batch, bit-identical to the
/// cached-int8 [`quant_matvec_cached_batch_mma_hilo`].
pub fn quant_matvec_nq4_batch_mma_hilo(
    cuda: &Cuda,
    q_data: &DeviceBuffer,
    scales_bf16: &DeviceBuffer,
    group: usize,
    x: &DeviceBuffer,
    xq: &mut DeviceBuffer,
    xsc: &mut DeviceBuffer,
    xq2: &mut DeviceBuffer,
    xsc2: &mut DeviceBuffer,
    y: &mut DeviceBuffer,
    rows: usize,
    n: usize,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let op = "mantleCudaQuantMatVecNq4BatchMMAHilo";
    let shape = check_batch_shape(op, rows, n, cols, blocks_per_row)?;
    check_nq4_layout(op, q_data, scales_bf16, group, rows, cols, blocks_per_row)?;
    shape.validate(op, x, y, BatchEngine::MmaHilo)?;
    check_scratch(op, &shape, xq, xsc, Some(xq2), Some(xsc2))?;
    // SAFETY: the nq4 layout, activation and scratch lengths are checked above
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQuantMatVecNq4BatchMMAHilo(
                q_data.u8_const(op)?,
                scales_bf16.u16_const(op)?,
                dim(op, "group", group)?,
                x.f32_const(op)?,
                xq.i8_ptr(op)?,
                xsc.f32_ptr(op)?,
                xq2.i8_ptr(op)?,
                xsc2.f32_ptr(op)?,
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

    /// An nq4 matrix on the device beside the cached-int8 expansion the CPU
    /// would have built from the same payload.
    struct Nq4Case {
        rows: usize,
        group: usize,
        bpr: usize,
        q: DeviceBuffer,
        scales: DeviceBuffer,
        cached_q: DeviceBuffer,
        cached_scales: DeviceBuffer,
        nibbles_seen: u16,
    }

    fn nq4_case(cuda: &Cuda, rows: usize, cols: usize, group: u32, seed: usize) -> Nq4Case {
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + seed * 13) % 97) as f32 - 48.0) * 0.045)
            .collect();
        let (dtype, payload) = mcf::encode_nq_tensor(&src, rows, cols, group).expect("encode nq4");
        let layout =
            mcf::nq_payload_layout_for(&[rows as u64, cols as u64], dtype).expect("nq4 layout");
        let scale_bytes = layout.scale_bytes as usize;
        let data = &payload[layout.data_off as usize..];
        let bpr = cols.div_ceil(32);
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
        let scales = cuda.alloc_f16(scale_bytes / 2).expect("alloc scales");
        scales
            .upload_bytes(cuda, &payload[..scale_bytes])
            .expect("upload scales");
        let cached_q = cuda.alloc_i8(built.q.len()).expect("alloc cached q");
        cached_q.upload_i8(cuda, &built.q).expect("upload cached q");
        let cached_scales = cuda
            .alloc_from(&built.scales)
            .expect("upload cached scales");
        let mut nibbles_seen = 0u16;
        for &byte in &data[..rows * bpr * 16] {
            nibbles_seen |= 1 << (byte & 0x0F);
            nibbles_seen |= 1 << (byte >> 4);
        }
        Nq4Case {
            rows,
            group: group as usize,
            bpr,
            q,
            scales,
            cached_q,
            cached_scales,
            nibbles_seen,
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
    fn nq4_decode_matches_cached_int8_decode_bit_for_bit() {
        let cuda = Cuda::new().expect("cuda device");
        // 70 and 1056 columns cover a partial last block and a 16-block step
        // plus remainder; each group size appears with a ragged group count.
        for (rows, cols, group) in [
            (37usize, 64usize, 32u32),
            (37, 576, 64),
            (21, 70, 32),
            (29, 1056, 128),
            (16, 96, 64),
        ] {
            let case = nq4_case(&cuda, rows, cols, group, 1);
            assert_eq!(case.nibbles_seen, 0xFFFF, "fixture must use all 16 levels");
            let other = nq4_case(&cuda, rows, cols, group, 2);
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
            quant_decode_nq4_dp4a_multi(
                &cuda,
                &mut [QuantNq4Segment {
                    q: &case.q,
                    scales: &case.scales,
                    group: case.group,
                    y: &mut got,
                    rows,
                }],
                &xq,
                &xs,
                cols,
                case.bpr,
            )
            .expect("nq4 decode");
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
                "nq4 decode {rows}x{cols} g{group}: residual {residual:.3e}, wrong-input error {wrong_err:.3e}"
            );
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "nq4 decode must equal the cached-int8 decode"
            );
            assert!(wrong_err > 1e-2, "the gate must see a different matrix");
        }
    }

    #[test]
    fn nq4_decode_multi_matches_single_launches() {
        let cuda = Cuda::new().expect("cuda device");
        let cols = 576;
        let cases: Vec<Nq4Case> = [(515usize, 32u32), (259, 64), (603, 128)]
            .iter()
            .enumerate()
            .map(|(i, &(rows, group))| nq4_case(&cuda, rows, cols, group, 3 + i))
            .collect();
        let bpr = cols / 32;
        let (xq, xs) = quantized_activation(&cuda, cols, bpr);
        let mut singles = Vec::new();
        for case in &cases {
            let mut y = cuda.alloc_f32(case.rows).expect("y");
            quant_decode_nq4_dp4a_multi(
                &cuda,
                &mut [QuantNq4Segment {
                    q: &case.q,
                    scales: &case.scales,
                    group: case.group,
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
        let mut segments: Vec<QuantNq4Segment<'_>> = cases
            .iter()
            .zip(outs.iter_mut())
            .map(|(case, y)| QuantNq4Segment {
                q: &case.q,
                scales: &case.scales,
                group: case.group,
                y,
                rows: case.rows,
            })
            .collect();
        quant_decode_nq4_dp4a_multi(&cuda, &mut segments, &xq, &xs, cols, bpr).expect("multi");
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
    fn nq4_batch_matches_cached_int8_batch() {
        let cuda = Cuda::new().expect("cuda device");
        for (rows, cols, group, n) in [
            (45usize, 96usize, 32u32, 5usize),
            (70, 576, 64, 40),
            (33, 256, 128, 17),
            (21, 70, 32, 3),
            (45, 96, 32, 1),
        ] {
            let case = nq4_case(&cuda, rows, cols, group, 5);
            let other = nq4_case(&cuda, rows, cols, group, 6);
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
            quant_matvec_nq4_batch(
                &cuda,
                &case.q,
                &case.scales,
                case.group,
                &d_x,
                &mut got,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("nq4 batch");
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
                "nq4 batch f32 {rows}x{cols} g{group} n{n}: residual {residual:.3e}, wrong-input error {wrong_err:.3e}"
            );
            assert_eq!(residual, 0.0, "f32 batch must equal the cached batch");
            assert!(wrong_err > 1e-2, "the gate must see a different matrix");

            assert_eq!(case.nibbles_seen, 0xFFFF, "fixture must use all 16 levels");
            if !quant_batch_mma_supported(&cuda) || cols != case.bpr * 32 {
                println!(
                    "nq4 batch hilo {rows}x{cols} g{group} n{n}: skipped (no tensor-core support or ragged last block)"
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
                &mut xq2,
                &mut xsc2,
                &mut want_hilo,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("cached hilo");
            let mut got_hilo = cuda.alloc_f32(n * rows).expect("got hilo");
            quant_matvec_nq4_batch_mma_hilo(
                &cuda,
                &case.q,
                &case.scales,
                case.group,
                &d_x,
                &mut xq,
                &mut xsc,
                &mut xq2,
                &mut xsc2,
                &mut got_hilo,
                rows,
                n,
                cols,
                case.bpr,
            )
            .expect("nq4 hilo");
            let want_hilo = download(&cuda, &want_hilo, n * rows);
            let got_hilo = download(&cuda, &got_hilo, n * rows);
            let hilo_residual = max_abs_diff(&got_hilo, &want_hilo);
            println!(
                "nq4 batch hilo {rows}x{cols} g{group} n{n}: residual {hilo_residual:.3e}, wrong-input error {:.3e}",
                max_abs_diff(&got_hilo, &wrong)
            );
            assert_eq!(hilo_residual, 0.0, "hilo must equal the cached hilo");
            assert!(
                max_abs_diff(&got_hilo, &wrong) > 1e-2,
                "the hilo gate must see a different matrix"
            );
        }
    }

    #[test]
    fn nq4_exact_matvec_matches_cached_exact_matvec_bit_for_bit() {
        let cuda = Cuda::new().expect("cuda device");
        // 70 columns leave a partial last block; the others cover each group.
        for (rows, cols, group) in [
            (37usize, 64usize, 32u32),
            (37, 576, 64),
            (21, 70, 32),
            (29, 1056, 128),
        ] {
            let case = nq4_case(&cuda, rows, cols, group, 7);
            let other = nq4_case(&cuda, rows, cols, group, 8);
            assert_eq!(case.nibbles_seen, 0xFFFF, "fixture must use all 16 levels");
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
            quant_matvec_nq4(
                &cuda,
                &case.q,
                &case.scales,
                case.group,
                &d_x,
                &mut got,
                rows,
                case.bpr,
                cols,
            )
            .expect("nq4 exact");
            let want = download(&cuda, &want, rows);
            let got = download(&cuda, &got, rows);
            let wrong = download(&cuda, &wrong, rows);
            let residual = max_abs_diff(&got, &want);
            let wrong_err = max_abs_diff(&got, &wrong);
            println!(
                "nq4 exact {rows}x{cols} g{group}: residual {residual:.3e}, wrong-input error {wrong_err:.3e}"
            );
            assert_eq!(
                residual, 0.0,
                "nq4 exact must equal the cached exact kernel"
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
        quant_matvec_nq4(&cuda, &q, &scales, 32, &d_x, &mut y, rows, cols / 32, cols)
            .expect("matvec");
        let got = download(&cuda, &y, rows);
        for (r, value) in got.iter().enumerate() {
            let want: i32 = (0..cols)
                .map(|e| i32::from(mcf::NQ4_LEVELS[code(r, e)]) * (e as i32 + 1))
                .sum();
            assert_eq!(*value, want as f32, "row {r}");
        }
    }
}
