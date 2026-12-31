//! Safe wrappers for hyper-connection residual stream and n-gram PLE kernels.

use crate::ffi;
use crate::fused::{QuantTarget, quant_target_ptrs};
use crate::{Cuda, CudaError, DeviceBuffer, TableFormat, check, dim};

pub fn repeat_streams(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    hidden: usize,
    streams: usize,
) -> Result<(), CudaError> {
    repeat_streams_rows(cuda, dst, src, hidden, streams, 1)
}

pub fn repeat_streams_rows(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    hidden: usize,
    streams: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRepeatStreamsF32";
    let src_elems = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?;
    let dst_elems = src_elems
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden * streams overflows"))?;
    src.require_len(src_elems, OP)?;
    dst.require_len(dst_elems, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: `src` covers `n_rows * hidden`, `dst` covers `n_rows * hidden * streams`.
    check(
        unsafe {
            ffi::mantleCudaRepeatStreamsF32(
                dst_ptr,
                src_ptr,
                hidden_c,
                streams_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

pub fn rmsnorm_grouped(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    streams: usize,
) -> Result<(), CudaError> {
    rmsnorm_grouped_rows(cuda, out, x, weight, eps, hidden, streams, 1)
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_grouped_rows(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    streams: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    rmsnorm_grouped_rows_quant(cuda, out, x, weight, eps, hidden, streams, n_rows, None)
}

#[allow(clippy::too_many_arguments)]
fn check_rmsnorm_grouped_args(
    op: &'static str,
    out: &DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    hidden: usize,
    streams: usize,
    n_rows: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(i32, i32, i32, *mut i8, *mut f32), CudaError> {
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(op, "hidden * streams overflows"))?;
    let total = width
        .checked_mul(n_rows)
        .ok_or_else(|| CudaError::invalid(op, "n_rows * width overflows"))?;
    out.require_len(total, op)?;
    x.require_len(total, op)?;
    weight.require_len(width, op)?;
    if quant.is_some() && ((streams > 1 || n_rows > 1) && !hidden.is_multiple_of(32)) {
        return Err(CudaError::invalid(
            op,
            format!(
                "quant requires hidden % 32 == 0 when streams > 1 or n_rows > 1 (got n_rows={n_rows}, hidden={hidden}, streams={streams})"
            ),
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(op, quant, Some(total))?;
    Ok((
        dim(op, "hidden", hidden)?,
        dim(op, "streams", streams)?,
        dim(op, "n_rows", n_rows)?,
        xq_ptr,
        xs_ptr,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_grouped_rows_quant(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    streams: usize,
    n_rows: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    rmsnorm_grouped_rows_quant_inject(
        cuda, out, x, weight, eps, hidden, streams, n_rows, quant, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_grouped_rows_quant_inject(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    streams: usize,
    n_rows: usize,
    quant: Option<QuantTarget<'_>>,
    inject: Option<(&DeviceBuffer, &mut DeviceBuffer, usize)>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRMSNormGroupedQuantInjectF32";
    let (hidden_c, streams_c, rows_c, xq_ptr, xs_ptr) =
        check_rmsnorm_grouped_args(OP, out, x, weight, hidden, streams, n_rows, quant)?;
    let (inj_bf16_ptr, partial_inj_ptr) =
        check_partial_inj_args(OP, inject, hidden, streams, n_rows)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: `x` and `out` cover `n_rows * width`, `weight` covers `width`, and any quant/inject target is bounds-checked.
    check(
        unsafe {
            ffi::mantleCudaRMSNormGroupedQuantInjectF32(
                out_ptr,
                x_ptr,
                weight_ptr,
                xq_ptr,
                xs_ptr,
                inj_bf16_ptr,
                partial_inj_ptr,
                eps,
                hidden_c,
                streams_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_partial_inj_args(
    op: &'static str,
    inject: Option<(&DeviceBuffer, &mut DeviceBuffer, usize)>,
    hidden: usize,
    streams: usize,
    n_rows: usize,
) -> Result<(*const u16, *mut f32), CudaError> {
    if let Some((inj_bf16, scratch, offset)) = inject {
        let width = hidden
            .checked_mul(streams)
            .ok_or_else(|| CudaError::invalid(op, "hidden * streams overflows"))?;
        inj_bf16.require_len(streams * width, op)?;
        let inj_elems = offset
            .checked_add(streams * streams * n_rows)
            .ok_or_else(|| CudaError::invalid(op, "partial_inj offset overflows"))?;
        scratch.require_len(inj_elems, op)?;
        let ptr = scratch.f32_ptr(op)?;
        // SAFETY: `inj_elems <= scratch.len()` was just verified above.
        Ok((inj_bf16.u16_const(op)?, unsafe { ptr.add(offset) }))
    } else {
        Ok((std::ptr::null(), std::ptr::null_mut()))
    }
}

/// Fuse post-sublayer `stream_write_back` (`x += wb_out * wb_inject`) into
/// `rmsnorm_grouped_rows_quant` when reading back `ss.state`.
#[allow(clippy::too_many_arguments)]
pub fn stream_write_back_rmsnorm_grouped_rows_quant(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &mut DeviceBuffer,
    wb_out: &DeviceBuffer,
    wb_inject: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    streams: usize,
    n_rows: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    stream_write_back_rmsnorm_grouped_rows_quant_inject(
        cuda, out, x, wb_out, wb_inject, weight, eps, hidden, streams, n_rows, quant, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn stream_write_back_rmsnorm_grouped_rows_quant_inject(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &mut DeviceBuffer,
    wb_out: &DeviceBuffer,
    wb_inject: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    streams: usize,
    n_rows: usize,
    quant: Option<QuantTarget<'_>>,
    inject: Option<(&DeviceBuffer, &mut DeviceBuffer, usize)>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamWriteBackRmsNormGroupedQuantInjectF32";
    let (hidden_c, streams_c, rows_c, xq_ptr, xs_ptr) =
        check_rmsnorm_grouped_args(OP, out, x, weight, hidden, streams, n_rows, quant)?;
    let (inj_bf16_ptr, partial_inj_ptr) =
        check_partial_inj_args(OP, inject, hidden, streams, n_rows)?;
    let out_elems = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?;
    let inj_elems = n_rows
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * streams overflows"))?;
    wb_out.require_len(out_elems, OP)?;
    wb_inject.require_len(inj_elems, OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_ptr(OP)?;
    let wb_out_ptr = wb_out.f32_const(OP)?;
    let wb_inj_ptr = wb_inject.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: buffers match the checked row, hidden, and stream counts above.
    check(
        unsafe {
            ffi::mantleCudaStreamWriteBackRmsNormGroupedQuantInjectF32(
                out_ptr,
                x_ptr,
                wb_out_ptr,
                wb_inj_ptr,
                weight_ptr,
                xq_ptr,
                xs_ptr,
                inj_bf16_ptr,
                partial_inj_ptr,
                eps,
                hidden_c,
                streams_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Grouped RMSNorm (with optional residual write-back) fused with block-64
/// RHT rotation and int8 activation quantization for `tc2`/`tc3` mixers.
#[allow(clippy::too_many_arguments)]
pub fn stream_rmsnorm_grouped_rows_quant_rht64(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &mut DeviceBuffer,
    wb: Option<(&DeviceBuffer, &DeviceBuffer)>,
    weight: &DeviceBuffer,
    eps: f32,
    hidden: usize,
    streams: usize,
    n_rows: usize,
    quant: QuantTarget<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamRmsNormGroupedQuantRht64F32";
    if !hidden.is_multiple_of(64) || hidden > 4096 {
        return Err(CudaError::invalid(
            OP,
            format!("rht64 grouped rmsnorm requires 64 | hidden <= 4096, got {hidden}"),
        ));
    }
    let (hidden_c, streams_c, rows_c, xq_ptr, xs_ptr) =
        check_rmsnorm_grouped_args(OP, out, x, weight, hidden, streams, n_rows, Some(quant))?;
    let (wb_out_ptr, wb_inj_ptr, write_back) = if let Some((wb_out, wb_inj)) = wb {
        wb_out.require_len(
            n_rows
                .checked_mul(hidden)
                .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?,
            OP,
        )?;
        wb_inj.require_len(
            n_rows
                .checked_mul(streams)
                .ok_or_else(|| CudaError::invalid(OP, "n_rows * streams overflows"))?,
            OP,
        )?;
        (wb_out.f32_const(OP)?, wb_inj.f32_const(OP)?, 1)
    } else {
        (std::ptr::null(), std::ptr::null(), 0)
    };
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_ptr(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: buffers are validated for `n_rows * streams * hidden` and optional write-back.
    check(
        unsafe {
            ffi::mantleCudaStreamRmsNormGroupedQuantRht64F32(
                out_ptr,
                x_ptr,
                wb_out_ptr,
                wb_inj_ptr,
                weight_ptr,
                xq_ptr,
                xs_ptr,
                eps,
                hidden_c,
                streams_c,
                rows_c,
                write_back,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused decode step for a `RawTable` `mixer.down` (`silu(v/streams)`) and
/// optional same-format `mixer.inject` (`2 * sigmoid(v/streams)`).
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_down_inject_table_dp4a(
    cuda: &Cuda,
    down_out: &mut DeviceBuffer,
    inject: Option<(&DeviceBuffer, &DeviceBuffer, &mut DeviceBuffer)>,
    down_q: &DeviceBuffer,
    down_scales: &DeviceBuffer,
    format: TableFormat,
    normed_xq: &DeviceBuffer,
    normed_xs: &DeviceBuffer,
    rank: usize,
    hidden: usize,
    streams: usize,
    down_bpr: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixDownInjectTableDp4aF32";
    if !format.group_valid() {
        return Err(CudaError::invalid(OP, "invalid table format group"));
    }
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    let groups_per_row = width.div_ceil(format.group());
    let down_q_bytes = format
        .data_bytes(rank, down_bpr)
        .ok_or_else(|| CudaError::invalid(OP, "down_q size overflows"))?;
    let down_scale_elems = rank
        .checked_mul(groups_per_row)
        .ok_or_else(|| CudaError::invalid(OP, "rank * groups_per_row overflows"))?;
    let act_q_elems = down_bpr
        .checked_mul(32)
        .ok_or_else(|| CudaError::invalid(OP, "down_bpr * 32 overflows"))?;
    down_out.require_len(rank, OP)?;
    down_q.require_len(down_q_bytes, OP)?;
    down_scales.require_len(down_scale_elems, OP)?;
    normed_xq.require_len(act_q_elems, OP)?;
    normed_xs.require_len(down_bpr, OP)?;
    let (inj_q_ptr, inj_s_ptr, inj_out_ptr) = if let Some((inj_q, inj_s, inj_out)) = inject {
        let inj_q_bytes = format
            .data_bytes(streams, down_bpr)
            .ok_or_else(|| CudaError::invalid(OP, "inj_q size overflows"))?;
        let inj_scale_elems = streams
            .checked_mul(groups_per_row)
            .ok_or_else(|| CudaError::invalid(OP, "streams * groups_per_row overflows"))?;
        inj_q.require_len(inj_q_bytes, OP)?;
        inj_s.require_len(inj_scale_elems, OP)?;
        inj_out.require_len(streams, OP)?;
        (
            inj_q.u8_const(OP)?,
            inj_s.u16_const(OP)?,
            inj_out.f32_ptr(OP)?,
        )
    } else {
        (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
    };
    let group_c = dim(OP, "group", format.group())?;
    let rank_c = dim(OP, "rank", rank)?;
    let width_c = dim(OP, "width", width)?;
    let down_bpr_c = dim(OP, "down_bpr", down_bpr)?;
    let streams_c = dim(OP, "streams", streams)?;
    // SAFETY: all weight, scale, activation, and output buffers were bounds-checked above.
    check(
        unsafe {
            ffi::mantleCudaStreamMixDownInjectTableDp4aF32(
                down_out.f32_ptr(OP)?,
                inj_out_ptr,
                down_q.u8_const(OP)?,
                down_scales.u16_const(OP)?,
                inj_q_ptr,
                inj_s_ptr,
                normed_xq.i8_const(OP)?,
                normed_xs.f32_const(OP)?,
                format.code(),
                group_c,
                rank_c,
                width_c,
                down_bpr_c,
                streams_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused decode step for a `RawTable` `mixer.up`: SMEM-quantize (and RHT-64
/// rotate for `tc2`/`tc3`) `low`, compute `up` DP4A across all streams, reduce
/// `mean_s(sigmoid(up_s) * normed_s) -> mixed`, and optionally quantize `mixed`
/// (with optional block-64 RHT rotation when `out_rht64` is true).
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_up_reduce_quant_table_dp4a(
    cuda: &Cuda,
    mixed: &mut DeviceBuffer,
    low: &DeviceBuffer,
    normed: &DeviceBuffer,
    up_q: &DeviceBuffer,
    up_scales: &DeviceBuffer,
    format: TableFormat,
    hidden: usize,
    rank: usize,
    up_bpr: usize,
    streams: usize,
    quant: Option<QuantTarget<'_>>,
    out_rht64: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixUpReduceQuantTableDp4aF32";
    if !format.group_valid()
        || !hidden.is_multiple_of(32)
        || (quant.is_some() && out_rht64 && !hidden.is_multiple_of(64))
        || rank == 0
        || rank > 512
        || !rank.is_multiple_of(32)
        || (format.wants_rht64() && !rank.is_multiple_of(64))
        || streams > 8
    {
        return Err(CudaError::invalid(
            OP,
            format!("unsupported table up mix hidden={hidden} rank={rank} streams={streams}"),
        ));
    }
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    let groups_per_row = rank.div_ceil(format.group());
    let up_q_bytes = format
        .data_bytes(width, up_bpr)
        .ok_or_else(|| CudaError::invalid(OP, "up_q size overflows"))?;
    let up_scale_elems = width
        .checked_mul(groups_per_row)
        .ok_or_else(|| CudaError::invalid(OP, "width * groups_per_row overflows"))?;
    mixed.require_len(hidden, OP)?;
    low.require_len(rank, OP)?;
    normed.require_len(width, OP)?;
    up_q.require_len(up_q_bytes, OP)?;
    up_scales.require_len(up_scale_elems, OP)?;
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(hidden))?;
    let group_c = dim(OP, "group", format.group())?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    let up_bpr_c = dim(OP, "up_bpr", up_bpr)?;
    let streams_c = dim(OP, "streams", streams)?;
    // SAFETY: buffers match the checked `hidden`, `rank`, `up_bpr`, `format`, and `streams` bounds.
    check(
        unsafe {
            ffi::mantleCudaStreamMixUpReduceQuantTableDp4aF32(
                mixed.f32_ptr(OP)?,
                xq_ptr,
                xs_ptr,
                low.f32_const(OP)?,
                normed.f32_const(OP)?,
                up_q.u8_const(OP)?,
                up_scales.u16_const(OP)?,
                format.code(),
                group_c,
                hidden_c,
                rank_c,
                up_bpr_c,
                streams_c,
                i32::from(out_rht64),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused decode step for `mixer.down` (Q8 DP4A + `silu(v/streams)`) and
/// optional BF16 `mixer.inject` (`2 * sigmoid(v/streams)`).
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_down_inject_dp4a(
    cuda: &Cuda,
    down_out: &mut DeviceBuffer,
    inject: Option<(&DeviceBuffer, &mut DeviceBuffer)>,
    down_q: &DeviceBuffer,
    down_scales: &DeviceBuffer,
    normed: &DeviceBuffer,
    normed_xq: &DeviceBuffer,
    normed_xs: &DeviceBuffer,
    rank: usize,
    hidden: usize,
    streams: usize,
    down_bpr: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixDownInjectDp4aF32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    let down_scale_elems = rank
        .checked_mul(down_bpr)
        .ok_or_else(|| CudaError::invalid(OP, "rank * down_bpr overflows"))?;
    let down_q_elems = down_scale_elems
        .checked_mul(32)
        .ok_or_else(|| CudaError::invalid(OP, "down q elements overflow"))?;
    let act_q_elems = down_bpr
        .checked_mul(32)
        .ok_or_else(|| CudaError::invalid(OP, "down_bpr * 32 overflows"))?;
    down_out.require_len(rank, OP)?;
    down_q.require_len(down_q_elems, OP)?;
    down_scales.require_len(down_scale_elems, OP)?;
    normed.require_len(width, OP)?;
    normed_xq.require_len(act_q_elems, OP)?;
    normed_xs.require_len(down_bpr, OP)?;
    let (inj_bf16_ptr, inj_out_ptr) = if let Some((inj_w, inj_out)) = inject {
        let inj_elems = streams
            .checked_mul(width)
            .ok_or_else(|| CudaError::invalid(OP, "streams * width overflows"))?;
        inj_w.require_len(inj_elems, OP)?;
        inj_out.require_len(streams, OP)?;
        (inj_w.u16_const(OP)?, inj_out.f32_ptr(OP)?)
    } else {
        (std::ptr::null(), std::ptr::null_mut())
    };
    let rank_c = dim(OP, "rank", rank)?;
    let width_c = dim(OP, "width", width)?;
    let down_bpr_c = dim(OP, "down_bpr", down_bpr)?;
    let streams_c = dim(OP, "streams", streams)?;
    // SAFETY: all input/output buffers match `rank`, `width`, `down_bpr`, and `streams`.
    check(
        unsafe {
            ffi::mantleCudaStreamMixDownInjectDp4aF32(
                down_out.f32_ptr(OP)?,
                inj_out_ptr,
                down_q.i8_const(OP)?,
                down_scales.f32_const(OP)?,
                inj_bf16_ptr,
                normed.f32_const(OP)?,
                normed_xq.i8_const(OP)?,
                normed_xs.f32_const(OP)?,
                rank_c,
                width_c,
                down_bpr_c,
                streams_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused decode step: SMEM-quantize `low`, compute `up` Q8 DP4A across all
/// streams, reduce `mean_s(sigmoid(up_s) * normed_s) -> mixed`, and optionally
/// quantize `mixed` to `(xq, xs)`.
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_up_reduce_quant_dp4a(
    cuda: &Cuda,
    mixed: &mut DeviceBuffer,
    low: &DeviceBuffer,
    normed: &DeviceBuffer,
    up_q: &DeviceBuffer,
    up_scales: &DeviceBuffer,
    hidden: usize,
    rank: usize,
    up_bpr: usize,
    streams: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixUpReduceQuantDp4aF32";
    if !hidden.is_multiple_of(32)
        || rank == 0
        || rank > 512
        || !rank.is_multiple_of(32)
        || streams > 8
    {
        return Err(CudaError::invalid(
            OP,
            format!("unsupported dimensions hidden={hidden} rank={rank} streams={streams}"),
        ));
    }
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    let up_scale_elems = width
        .checked_mul(up_bpr)
        .ok_or_else(|| CudaError::invalid(OP, "width * up_bpr overflows"))?;
    let up_q_elems = up_scale_elems
        .checked_mul(32)
        .ok_or_else(|| CudaError::invalid(OP, "up q elements overflow"))?;
    mixed.require_len(hidden, OP)?;
    low.require_len(rank, OP)?;
    normed.require_len(width, OP)?;
    up_q.require_len(up_q_elems, OP)?;
    up_scales.require_len(up_scale_elems, OP)?;
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(hidden))?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    let up_bpr_c = dim(OP, "up_bpr", up_bpr)?;
    let streams_c = dim(OP, "streams", streams)?;
    // SAFETY: buffers match the checked `hidden`, `rank`, `up_bpr`, and `streams` bounds.
    check(
        unsafe {
            ffi::mantleCudaStreamMixUpReduceQuantDp4aF32(
                mixed.f32_ptr(OP)?,
                xq_ptr,
                xs_ptr,
                low.f32_const(OP)?,
                normed.f32_const(OP)?,
                up_q.i8_const(OP)?,
                up_scales.f32_const(OP)?,
                hidden_c,
                rank_c,
                up_bpr_c,
                streams_c,
                cuda.stream,
            )
        },
        OP,
    )
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaStreamMixDownInjectBf16F32(
        down_out: *mut f32,
        inject_out: *mut f32,
        down_bf16: *const u16,
        inject_bf16: *const u16,
        normed: *const f32,
        rank: i32,
        width: i32,
        streams: i32,
        stream: ffi::CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaStreamMixUpReduceQuantBf16F32(
        mixed: *mut f32,
        out_xq: *mut i8,
        out_xs: *mut f32,
        low: *const f32,
        normed: *const f32,
        up_bf16: *const u16,
        hidden: i32,
        rank: i32,
        streams: i32,
        stream: ffi::CudaStream,
    ) -> i32;
}

/// Fused decode step for DenseBf16 `mixer.down` (`silu(v/streams)`) and
/// optional DenseBf16 `mixer.inject` (`2 * sigmoid(v/streams)`), reading the
/// f32 `normed` row once with no f32->bf16 staging or cuBLAS matvec.
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_down_inject_bf16(
    cuda: &Cuda,
    down_out: &mut DeviceBuffer,
    inject: Option<(&DeviceBuffer, &mut DeviceBuffer)>,
    down_bf16: &DeviceBuffer,
    normed: &DeviceBuffer,
    rank: usize,
    hidden: usize,
    streams: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixDownInjectBf16F32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    let down_elems = rank
        .checked_mul(width)
        .ok_or_else(|| CudaError::invalid(OP, "rank * width overflows"))?;
    down_out.require_len(rank, OP)?;
    down_bf16.require_len(down_elems, OP)?;
    normed.require_len(width, OP)?;
    let (inj_bf16_ptr, inj_out_ptr) = if let Some((w, out)) = inject {
        let inj_elems = streams
            .checked_mul(width)
            .ok_or_else(|| CudaError::invalid(OP, "streams * width overflows"))?;
        w.require_len(inj_elems, OP)?;
        out.require_len(streams, OP)?;
        (w.u16_const(OP)?, out.f32_ptr(OP)?)
    } else {
        (std::ptr::null(), std::ptr::null_mut())
    };
    let rank_c = dim(OP, "rank", rank)?;
    let width_c = dim(OP, "width", width)?;
    let streams_c = dim(OP, "streams", streams)?;
    // SAFETY: every weight, activation and output buffer matches the checked
    // `rank`, `width` and `streams` extents above.
    check(
        unsafe {
            mantleCudaStreamMixDownInjectBf16F32(
                down_out.f32_ptr(OP)?,
                inj_out_ptr,
                down_bf16.u16_const(OP)?,
                inj_bf16_ptr,
                normed.f32_const(OP)?,
                rank_c,
                width_c,
                streams_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused decode step for DenseBf16 `mixer.up`: `up_bf16 @ low` against the
/// f32 `low` row, `mean_s(sigmoid(up_s) * normed_s) -> mixed`, and optional
/// int8 quantisation of `mixed`.
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_up_reduce_quant_bf16(
    cuda: &Cuda,
    mixed: &mut DeviceBuffer,
    low: &DeviceBuffer,
    normed: &DeviceBuffer,
    up_bf16: &DeviceBuffer,
    hidden: usize,
    rank: usize,
    streams: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixUpReduceQuantBf16F32";
    if !hidden.is_multiple_of(32)
        || rank == 0
        || rank > 512
        || !rank.is_multiple_of(32)
        || streams > 8
    {
        return Err(CudaError::invalid(
            OP,
            format!("unsupported dimensions hidden={hidden} rank={rank} streams={streams}"),
        ));
    }
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    let up_elems = width
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "width * rank overflows"))?;
    mixed.require_len(hidden, OP)?;
    low.require_len(rank, OP)?;
    normed.require_len(width, OP)?;
    up_bf16.require_len(up_elems, OP)?;
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(hidden))?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = dim(OP, "rank", rank)?;
    let streams_c = dim(OP, "streams", streams)?;
    // SAFETY: buffers match the checked `hidden`, `rank`, `streams` extents, and
    // the optional quant target was bounds-checked by `quant_target_ptrs`.
    check(
        unsafe {
            mantleCudaStreamMixUpReduceQuantBf16F32(
                mixed.f32_ptr(OP)?,
                xq_ptr,
                xs_ptr,
                low.f32_const(OP)?,
                normed.f32_const(OP)?,
                up_bf16.u16_const(OP)?,
                hidden_c,
                rank_c,
                streams_c,
                cuda.stream,
            )
        },
        OP,
    )
}

pub(crate) fn stream_mix_down_batch_k_split(rank: usize, n: usize, down_bpr: usize) -> usize {
    let m_tiles = rank.div_ceil(32);
    let n_tiles = n.div_ceil(64);
    let total_k_tiles = down_bpr.div_ceil(2);
    if m_tiles * n_tiles <= 16 && total_k_tiles >= 8 {
        8
    } else if m_tiles * n_tiles <= 64 && total_k_tiles >= 4 {
        4
    } else if m_tiles * n_tiles < 32 && total_k_tiles >= 2 {
        2
    } else {
        1
    }
}

/// Fused batched prefill step for `mixer.down` (K-split int8 MMA, `silu(v/streams)`,
/// and int8 activation quantization into `(low_xq, low_xsc)`) and optional BF16
/// `mixer.inject` (`2 * sigmoid(v/streams)`).
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_down_inject_batch_mma(
    cuda: &Cuda,
    down_out: &mut DeviceBuffer,
    low_xq: &mut DeviceBuffer,
    low_xsc: &mut DeviceBuffer,
    inject: Option<(&DeviceBuffer, &mut DeviceBuffer)>,
    scratch: &mut DeviceBuffer,
    down_q: &DeviceBuffer,
    down_scales: &DeviceBuffer,
    normed: &DeviceBuffer,
    normed_xq: &DeviceBuffer,
    normed_xsc: &DeviceBuffer,
    rank: usize,
    n: usize,
    hidden: usize,
    streams: usize,
    down_bpr: usize,
) -> Result<(), CudaError> {
    let (inj_bf16, inj_out) = match inject {
        Some((w, out)) => (Some(w), Some(out)),
        None => (None, None),
    };
    stream_mix_down_inject_batch_mma_inner(
        cuda,
        down_out,
        low_xq,
        low_xsc,
        inj_bf16,
        inj_out,
        scratch,
        down_q,
        down_scales,
        normed,
        normed_xq,
        normed_xsc,
        rank,
        n,
        hidden,
        streams,
        down_bpr,
    )
}

/// Fused batched prefill `mixer.down` finalizing `partial_inj` already computed
/// by `rmsnorm_grouped_rows_quant_inject`.
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_down_batch_mma_prefused(
    cuda: &Cuda,
    down_out: &mut DeviceBuffer,
    low_xq: &mut DeviceBuffer,
    low_xsc: &mut DeviceBuffer,
    inject_out: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    down_q: &DeviceBuffer,
    down_scales: &DeviceBuffer,
    normed: &DeviceBuffer,
    normed_xq: &DeviceBuffer,
    normed_xsc: &DeviceBuffer,
    rank: usize,
    n: usize,
    hidden: usize,
    streams: usize,
    down_bpr: usize,
) -> Result<(), CudaError> {
    stream_mix_down_inject_batch_mma_inner(
        cuda,
        down_out,
        low_xq,
        low_xsc,
        None,
        Some(inject_out),
        scratch,
        down_q,
        down_scales,
        normed,
        normed_xq,
        normed_xsc,
        rank,
        n,
        hidden,
        streams,
        down_bpr,
    )
}

#[allow(clippy::too_many_arguments)]
fn stream_mix_down_inject_batch_mma_inner(
    cuda: &Cuda,
    down_out: &mut DeviceBuffer,
    low_xq: &mut DeviceBuffer,
    low_xsc: &mut DeviceBuffer,
    inj_bf16: Option<&DeviceBuffer>,
    inj_out: Option<&mut DeviceBuffer>,
    scratch: &mut DeviceBuffer,
    down_q: &DeviceBuffer,
    down_scales: &DeviceBuffer,
    normed: &DeviceBuffer,
    normed_xq: &DeviceBuffer,
    normed_xsc: &DeviceBuffer,
    rank: usize,
    n: usize,
    hidden: usize,
    streams: usize,
    down_bpr: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixDownInjectBatchMmaF32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    if rank == 0
        || !rank.is_multiple_of(32)
        || n < 2
        || !width.is_multiple_of(32)
        || down_bpr != width / 32
        || streams == 0
        || streams > 8
    {
        return Err(CudaError::invalid(
            OP,
            format!(
                "unsupported shape rank={rank} n={n} width={width} down_bpr={down_bpr} streams={streams}"
            ),
        ));
    }
    let k_split = stream_mix_down_batch_k_split(rank, n, down_bpr);
    let k_split_inj = if inj_bf16.is_some() {
        (width >> 3).div_ceil(64).clamp(1, 8)
    } else if inj_out.is_some() {
        streams
    } else {
        0
    };
    let need_scratch = k_split * n * rank + k_split_inj * n * streams;
    scratch.require_len(need_scratch, OP)?;
    down_out.require_len(n * rank, OP)?;
    low_xq.require_len(n * rank, OP)?;
    low_xsc.require_len(n * (rank / 32), OP)?;
    down_q.require_len(rank * down_bpr * 32, OP)?;
    down_scales.require_len(rank * down_bpr, OP)?;
    normed.require_len(n * width, OP)?;
    normed_xq.require_len(n * width, OP)?;
    normed_xsc.require_len(n * down_bpr, OP)?;
    let inj_bf16_ptr = if let Some(inj_w) = inj_bf16 {
        inj_w.require_len(streams * width, OP)?;
        inj_w.u16_const(OP)?
    } else {
        std::ptr::null()
    };
    let inj_out_ptr = if let Some(out) = inj_out {
        out.require_len(n * streams, OP)?;
        out.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: all input/output buffers match checked batch and dimension bounds.
    check(
        unsafe {
            ffi::mantleCudaStreamMixDownInjectBatchMmaF32(
                down_out.f32_ptr(OP)?,
                low_xq.i8_ptr(OP)?,
                low_xsc.f32_ptr(OP)?,
                inj_out_ptr,
                scratch.f32_ptr(OP)?,
                down_q.i8_const(OP)?,
                down_scales.f32_const(OP)?,
                inj_bf16_ptr,
                normed.f32_const(OP)?,
                normed_xq.i8_const(OP)?,
                normed_xsc.f32_const(OP)?,
                dim(OP, "rank", rank)?,
                dim(OP, "n", n)?,
                dim(OP, "width", width)?,
                dim(OP, "down_bpr", down_bpr)?,
                dim(OP, "streams", streams)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused batched prefill step: caches quantized `low` in SMEM, computes `up`
/// across all streams via int8 MMA, and writes `mean_s(sigmoid(up_s) * normed_s)`
/// directly to `out`.
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_up_reduce_batch_mma(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    up_q: &DeviceBuffer,
    up_scales: &DeviceBuffer,
    low_xq: &DeviceBuffer,
    low_xsc: &DeviceBuffer,
    normed: &DeviceBuffer,
    hidden: usize,
    n: usize,
    rank: usize,
    up_bpr: usize,
    streams: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixUpReduceBatchMmaF32";
    if hidden == 0
        || !hidden.is_multiple_of(32)
        || n < 2
        || rank == 0
        || rank > 256
        || !rank.is_multiple_of(32)
        || up_bpr != rank / 32
        || streams == 0
        || streams > 8
    {
        return Err(CudaError::invalid(
            OP,
            format!(
                "unsupported shape hidden={hidden} n={n} rank={rank} up_bpr={up_bpr} streams={streams}"
            ),
        ));
    }
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    out.require_len(n * hidden, OP)?;
    up_q.require_len(width * up_bpr * 32, OP)?;
    up_scales.require_len(width * up_bpr, OP)?;
    low_xq.require_len(n * rank, OP)?;
    low_xsc.require_len(n * up_bpr, OP)?;
    normed.require_len(n * width, OP)?;
    // SAFETY: all buffers verified against checked `hidden`, `n`, `rank`, `up_bpr`, `streams`.
    check(
        unsafe {
            ffi::mantleCudaStreamMixUpReduceBatchMmaF32(
                out.f32_ptr(OP)?,
                up_q.i8_const(OP)?,
                up_scales.f32_const(OP)?,
                low_xq.i8_const(OP)?,
                low_xsc.f32_const(OP)?,
                normed.f32_const(OP)?,
                dim(OP, "hidden", hidden)?,
                dim(OP, "n", n)?,
                dim(OP, "rank", rank)?,
                dim(OP, "up_bpr", up_bpr)?,
                dim(OP, "streams", streams)?,
                cuda.stream,
            )
        },
        OP,
    )
}

pub fn stream_mix_activation(
    cuda: &Cuda,
    down: &mut DeviceBuffer,
    rank: usize,
    streams: usize,
) -> Result<(), CudaError> {
    stream_mix_activation_rows(cuda, down, rank, streams, 1)
}

pub fn stream_mix_activation_rows(
    cuda: &Cuda,
    down: &mut DeviceBuffer,
    rank: usize,
    streams: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    stream_mix_activation_rows_quant(cuda, down, rank, streams, n_rows, None)
}

pub fn stream_mix_activation_rows_quant(
    cuda: &Cuda,
    down: &mut DeviceBuffer,
    rank: usize,
    streams: usize,
    n_rows: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixActivationQuantF32";
    let total = n_rows
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * rank overflows"))?;
    down.require_len(total, OP)?;
    if quant.is_some() && n_rows != 1 && !rank.is_multiple_of(32) {
        return Err(CudaError::invalid(
            OP,
            "multi-row quantization requires rank to be a multiple of 32",
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(total))?;
    let rank_c = dim(OP, "rank", rank)?;
    let streams_c = dim(OP, "streams", streams)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let down_ptr = down.f32_ptr(OP)?;
    // SAFETY: `down` covers `n_rows * rank` f32 elements and any quant target covers `rank`.
    check(
        unsafe {
            ffi::mantleCudaStreamMixActivationQuantF32(
                down_ptr,
                xq_ptr,
                xs_ptr,
                rank_c,
                streams_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

pub fn stream_mix_reduce(
    cuda: &Cuda,
    mixed: &mut DeviceBuffer,
    up: &DeviceBuffer,
    normed: &DeviceBuffer,
    hidden: usize,
    streams: usize,
) -> Result<(), CudaError> {
    stream_mix_reduce_rows(cuda, mixed, up, normed, hidden, streams, 1)
}

pub fn stream_mix_reduce_rows(
    cuda: &Cuda,
    mixed: &mut DeviceBuffer,
    up: &DeviceBuffer,
    normed: &DeviceBuffer,
    hidden: usize,
    streams: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    stream_mix_reduce_rows_quant(cuda, mixed, up, normed, hidden, streams, n_rows, None)
}

#[allow(clippy::too_many_arguments)]
pub fn stream_mix_reduce_rows_quant(
    cuda: &Cuda,
    mixed: &mut DeviceBuffer,
    up: &DeviceBuffer,
    normed: &DeviceBuffer,
    hidden: usize,
    streams: usize,
    n_rows: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamMixReduceQuantF32";
    let mixed_elems = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?;
    let stream_elems = mixed_elems
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden * streams overflows"))?;
    mixed.require_len(mixed_elems, OP)?;
    up.require_len(stream_elems, OP)?;
    normed.require_len(stream_elems, OP)?;
    if quant.is_some() && n_rows != 1 {
        return Err(CudaError::invalid(OP, "quantization requires n_rows == 1"));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(hidden))?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let mixed_ptr = mixed.f32_ptr(OP)?;
    let up_ptr = up.f32_const(OP)?;
    let normed_ptr = normed.f32_const(OP)?;
    // SAFETY: `mixed` covers `n_rows * hidden`, `up`/`normed` cover `n_rows * hidden * streams`, and any quant target covers `hidden`.
    check(
        unsafe {
            ffi::mantleCudaStreamMixReduceQuantF32(
                mixed_ptr,
                up_ptr,
                normed_ptr,
                xq_ptr,
                xs_ptr,
                hidden_c,
                streams_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

pub fn stream_inject_weights(
    cuda: &Cuda,
    logits: &mut DeviceBuffer,
    streams: usize,
) -> Result<(), CudaError> {
    stream_inject_weights_rows(cuda, logits, streams, 1)
}

pub fn stream_inject_weights_rows(
    cuda: &Cuda,
    logits: &mut DeviceBuffer,
    streams: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    crate::elementwise::launch_f32_row_op(
        cuda,
        logits,
        streams,
        n_rows,
        "streams",
        "n_rows",
        "mantleCudaStreamInjectWeightsF32",
        "n_rows * streams overflows",
        ffi::mantleCudaStreamInjectWeightsF32,
    )
}

pub fn stream_write_back(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    out: &DeviceBuffer,
    inject: &DeviceBuffer,
    hidden: usize,
    streams: usize,
) -> Result<(), CudaError> {
    stream_write_back_rows(cuda, state, out, inject, hidden, streams, 1)
}

pub fn stream_write_back_rows(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    out: &DeviceBuffer,
    inject: &DeviceBuffer,
    hidden: usize,
    streams: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStreamWriteBackF32";
    let out_elems = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?;
    let state_elems = out_elems
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden * streams overflows"))?;
    let inject_elems = n_rows
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * streams overflows"))?;
    state.require_len(state_elems, OP)?;
    out.require_len(out_elems, OP)?;
    inject.require_len(inject_elems, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_const(OP)?;
    let inject_ptr = inject.f32_const(OP)?;
    // SAFETY: buffer sizes checked above on a live stream.
    check(
        unsafe {
            ffi::mantleCudaStreamWriteBackF32(
                state_ptr,
                out_ptr,
                inject_ptr,
                hidden_c,
                streams_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

pub fn ngram_gate_value(
    cuda: &Cuda,
    gated: &mut DeviceBuffer,
    key_normed: &DeviceBuffer,
    query_normed: &DeviceBuffer,
    value: &DeviceBuffer,
    hidden: usize,
    streams: usize,
) -> Result<(), CudaError> {
    ngram_gate_value_rows(
        cuda,
        gated,
        key_normed,
        query_normed,
        value,
        hidden,
        streams,
        1,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ngram_gate_value_rows(
    cuda: &Cuda,
    gated: &mut DeviceBuffer,
    key_normed: &DeviceBuffer,
    query_normed: &DeviceBuffer,
    value: &DeviceBuffer,
    hidden: usize,
    streams: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaNgramGateValueF32";
    let value_elems = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?;
    let stream_elems = value_elems
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden * streams overflows"))?;
    gated.require_len(stream_elems, OP)?;
    key_normed.require_len(stream_elems, OP)?;
    query_normed.require_len(stream_elems, OP)?;
    value.require_len(value_elems, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let gated_ptr = gated.f32_ptr(OP)?;
    let key_ptr = key_normed.f32_const(OP)?;
    let query_ptr = query_normed.f32_const(OP)?;
    let value_ptr = value.f32_const(OP)?;
    // SAFETY: buffer sizes verified above on a live stream.
    check(
        unsafe {
            ffi::mantleCudaNgramGateValueF32(
                gated_ptr,
                key_ptr,
                query_ptr,
                value_ptr,
                hidden_c,
                streams_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn causal_conv_dilated_step(
    cuda: &Cuda,
    input: &DeviceBuffer,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    channels: usize,
    klen: usize,
    dilation: usize,
) -> Result<(), CudaError> {
    causal_conv_dilated_batch(cuda, input, weight, state, out, channels, klen, dilation, 1)
}

#[allow(clippy::too_many_arguments)]
pub fn causal_conv_dilated_batch(
    cuda: &Cuda,
    input: &DeviceBuffer,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    channels: usize,
    klen: usize,
    dilation: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    causal_conv_dilated_batch_impl(
        cuda, input, weight, state, out, None, channels, klen, dilation, n_rows,
    )
}

/// Same as [`causal_conv_dilated_batch`] while writing each step's post-update
/// conv window to `state_snaps` (`[n_rows, (klen - 1) * dilation, channels]` f32).
#[allow(clippy::too_many_arguments)]
pub fn causal_conv_dilated_batch_snaps(
    cuda: &Cuda,
    input: &DeviceBuffer,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    state_snaps: &mut DeviceBuffer,
    channels: usize,
    klen: usize,
    dilation: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    causal_conv_dilated_batch_impl(
        cuda,
        input,
        weight,
        state,
        out,
        Some(state_snaps),
        channels,
        klen,
        dilation,
        n_rows,
    )
}

#[allow(clippy::too_many_arguments)]
fn causal_conv_dilated_batch_impl(
    cuda: &Cuda,
    input: &DeviceBuffer,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    state_snaps: Option<&mut DeviceBuffer>,
    channels: usize,
    klen: usize,
    dilation: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalConvDilatedStepF32";
    let io_elems = n_rows
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * channels overflows"))?;
    let weight_elems = channels
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "channels * klen overflows"))?;
    let history = klen
        .checked_sub(1)
        .and_then(|t| t.checked_mul(dilation))
        .ok_or_else(|| CudaError::invalid(OP, "conv history overflows"))?;
    let state_elems = history
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "conv state overflows"))?;
    input.require_len(io_elems, OP)?;
    weight.require_len(weight_elems, OP)?;
    state.require_len(state_elems, OP)?;
    out.require_len(io_elems, OP)?;
    let channels_c = dim(OP, "channels", channels)?;
    let klen_c = dim(OP, "klen", klen)?;
    let dilation_c = dim(OP, "dilation", dilation)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let in_ptr = input.f32_const(OP)?;
    let w_ptr = weight.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    if let Some(snaps) = state_snaps {
        let snap_elems = n_rows
            .checked_mul(state_elems)
            .ok_or_else(|| CudaError::invalid(OP, "n_rows * state_elems overflows"))?;
        if snap_elems > 0 {
            snaps.require_len(snap_elems, OP)?;
        }
        let snaps_ptr = snaps.f32_ptr(OP)?;
        // SAFETY: buffer sizes verified above on a live stream.
        check(
            unsafe {
                ffi::mantleCudaCausalConvDilatedStepSnapsF32(
                    in_ptr,
                    w_ptr,
                    state_ptr,
                    out_ptr,
                    snaps_ptr,
                    channels_c,
                    klen_c,
                    dilation_c,
                    rows_c,
                    cuda.stream,
                )
            },
            "mantleCudaCausalConvDilatedStepSnapsF32",
        )
    } else {
        // SAFETY: buffer sizes verified above on a live stream.
        check(
            unsafe {
                ffi::mantleCudaCausalConvDilatedStepF32(
                    in_ptr,
                    w_ptr,
                    state_ptr,
                    out_ptr,
                    channels_c,
                    klen_c,
                    dilation_c,
                    rows_c,
                    cuda.stream,
                )
            },
            OP,
        )
    }
}

/// Causal dilated convolution for one token per sequence, each row updating
/// its own `*mut f32` state from `state_ptrs`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn causal_conv_dilated_batch_ptrs(
    cuda: &Cuda,
    input: &DeviceBuffer,
    weight: &DeviceBuffer,
    state_ptrs: &DeviceBuffer,
    out: &mut DeviceBuffer,
    channels: usize,
    klen: usize,
    dilation: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalConvDilatedStepPtrsF32";
    let io_elems = n_rows
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * channels overflows"))?;
    let weight_elems = channels
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "channels * klen overflows"))?;
    input.require_len(io_elems, OP)?;
    weight.require_len(weight_elems, OP)?;
    state_ptrs.require_len(n_rows, OP)?;
    out.require_len(io_elems, OP)?;
    let channels_c = dim(OP, "channels", channels)?;
    let klen_c = dim(OP, "klen", klen)?;
    let dilation_c = dim(OP, "dilation", dilation)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let in_ptr = input.f32_const(OP)?;
    let w_ptr = weight.f32_const(OP)?;
    let states_ptr = state_ptrs.u64_const(OP)?.cast::<*mut f32>();
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: `state_ptrs` holds `n_rows` valid per-sequence state pointers (each
    // at least `(klen - 1) * dilation * channels` floats); all other buffers
    // were sized above and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaCausalConvDilatedStepPtrsF32(
                in_ptr,
                w_ptr,
                states_ptr,
                out_ptr,
                channels_c,
                klen_c,
                dilation_c,
                rows_c,
                cuda.stream,
            )
        },
        OP,
    )
}

pub fn ngram_residual_silu_add(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    gated: &DeviceBuffer,
    conv: &DeviceBuffer,
    width: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaNgramResidualSiluAddF32";
    state.require_len(width, OP)?;
    gated.require_len(width, OP)?;
    conv.require_len(width, OP)?;
    if width == 0 {
        return Err(CudaError::invalid(OP, "width must be positive"));
    }
    let state_ptr = state.f32_ptr(OP)?;
    let gated_ptr = gated.f32_const(OP)?;
    let conv_ptr = conv.f32_const(OP)?;
    // SAFETY: buffer sizes verified above on a live stream.
    check(
        unsafe {
            ffi::mantleCudaNgramResidualSiluAddF32(
                state_ptr,
                gated_ptr,
                conv_ptr,
                width,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Assemble `n_rows` n-gram embedding rows of width `head_dim` into `out` from
/// a device-resident cache (`cache_slots`) and/or a miss staging buffer
/// (`miss_rows`), while simultaneously populating `cache_slots` at
/// `miss_dest_slot[m] >= 0` for each miss `m`.
///
/// Passing `out: None` with `n_rows == 0` performs cache-only population for
/// lookahead draft prefetching.
///
/// Caller invariant: every `miss_dest_slot[m] >= 0` is strictly disjoint from
/// every cache hit slot in `gather_idx[0..n_rows]`.
#[allow(clippy::too_many_arguments)]
pub fn gather_engram_rows_f32(
    cuda: &Cuda,
    out: Option<&mut DeviceBuffer>,
    cache_slots: Option<&mut DeviceBuffer>,
    miss_rows: Option<&DeviceBuffer>,
    gather_idx: Option<&DeviceBuffer>,
    miss_dest_slot: Option<&DeviceBuffer>,
    n_rows: usize,
    n_misses: usize,
    cache_cap: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGatherEngramRowsF32";
    if head_dim == 0 {
        return Err(CudaError::invalid(OP, "head_dim must be positive"));
    }
    let n_rows_c =
        i32::try_from(n_rows).map_err(|_| CudaError::invalid(OP, "n_rows exceeds i32::MAX"))?;
    let n_misses_c =
        i32::try_from(n_misses).map_err(|_| CudaError::invalid(OP, "n_misses exceeds i32::MAX"))?;
    let cache_cap_c = i32::try_from(cache_cap)
        .map_err(|_| CudaError::invalid(OP, "cache_cap exceeds i32::MAX"))?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    if n_rows == 0 && n_misses == 0 {
        return Ok(());
    }
    let out_ptr = if n_rows > 0 {
        let out =
            out.ok_or_else(|| CudaError::invalid(OP, "out buffer required for n_rows > 0"))?;
        let needed = n_rows
            .checked_mul(head_dim)
            .ok_or_else(|| CudaError::invalid(OP, "out length overflows usize"))?;
        out.require_len(needed, OP)?;
        out.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    let gather_ptr = if n_rows > 0 {
        let idx = gather_idx
            .ok_or_else(|| CudaError::invalid(OP, "gather_idx required for n_rows > 0"))?;
        idx.require_len(n_rows, OP)?;
        idx.i32_const(OP)?
    } else {
        std::ptr::null()
    };
    let cache_ptr = if let Some(slots) = cache_slots
        && cache_cap > 0
    {
        let needed = cache_cap
            .checked_mul(head_dim)
            .ok_or_else(|| CudaError::invalid(OP, "cache_slots length overflows usize"))?;
        slots.require_len(needed, OP)?;
        slots.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    let miss_ptr = if n_misses > 0 {
        let miss = miss_rows
            .ok_or_else(|| CudaError::invalid(OP, "miss_rows required for n_misses > 0"))?;
        let needed = n_misses
            .checked_mul(head_dim)
            .ok_or_else(|| CudaError::invalid(OP, "miss_rows length overflows usize"))?;
        miss.require_len(needed, OP)?;
        miss.f32_const(OP)?
    } else {
        std::ptr::null()
    };
    let dest_ptr = if n_misses > 0
        && let Some(dest) = miss_dest_slot
    {
        dest.require_len(n_misses, OP)?;
        dest.i32_const(OP)?
    } else {
        std::ptr::null()
    };
    // SAFETY: every non-null buffer pointer, dtype, and element count was
    // validated above on a live stream.
    check(
        unsafe {
            ffi::mantleCudaGatherEngramRowsF32(
                out_ptr,
                cache_ptr,
                miss_ptr,
                gather_ptr,
                dest_ptr,
                n_rows_c,
                n_misses_c,
                cache_cap_c,
                head_dim_c,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn causal_conv_dilated_batch_ptrs_matches_per_sequence_steps() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let (channels, klen, dilation, n_seqs, prefix, next) =
            (40usize, 3usize, 2usize, 3usize, 3usize, 1usize);
        let history = (klen - 1) * dilation;
        let state_len = history * channels;
        let weight: Vec<f32> = (0..channels * klen)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.03)
            .collect();
        let inputs: Vec<f32> = (0..n_seqs * (prefix + next) * channels)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05)
            .collect();
        let d_weight = cuda.alloc_from(&weight).expect("weight");

        let mut want_states = Vec::new();
        let mut want_next = Vec::with_capacity(n_seqs * channels);
        for seq in 0..n_seqs {
            let base = seq * (prefix + next) * channels;
            let mut state = cuda.alloc_f32(state_len).expect("state");
            state.upload(&cuda, &vec![0.0f32; state_len]).expect("zero");
            let mut out = cuda.alloc_f32((prefix + next) * channels).expect("out");
            let d_in = cuda
                .alloc_from(&inputs[base..base + (prefix + next) * channels])
                .expect("in");
            causal_conv_dilated_batch(
                &cuda,
                &d_in,
                &d_weight,
                &mut state,
                &mut out,
                channels,
                klen,
                dilation,
                prefix + next,
            )
            .expect("single");
            let mut out_host = vec![0.0f32; (prefix + next) * channels];
            out.download(&cuda, &mut out_host).expect("dl");
            want_next.extend_from_slice(&out_host[prefix * channels..]);
            let mut state_host = vec![0.0f32; state_len];
            state.download(&cuda, &mut state_host).expect("dl state");
            want_states.push(state_host);
        }
        let mut current_states = Vec::with_capacity(n_seqs);
        let mut batch_in = Vec::with_capacity(n_seqs * channels);
        for seq in 0..n_seqs {
            let mut state = cuda.alloc_f32(state_len).expect("state");
            state.upload(&cuda, &vec![0.0f32; state_len]).expect("zero");
            let base = seq * (prefix + next) * channels;
            let d_in = cuda
                .alloc_from(&inputs[base..base + prefix * channels])
                .expect("in");
            let mut out = cuda.alloc_f32(prefix * channels).expect("out");
            causal_conv_dilated_batch(
                &cuda, &d_in, &d_weight, &mut state, &mut out, channels, klen, dilation, prefix,
            )
            .expect("prefix");
            current_states.push(state);
            batch_in.extend_from_slice(
                &inputs[base + prefix * channels..base + (prefix + next) * channels],
            );
        }
        let ptr_addrs: Vec<u64> = current_states.iter().map(|s| s.address() as u64).collect();
        let d_ptrs = cuda.alloc_u64(n_seqs).expect("ptrs");
        d_ptrs.upload_u64(&cuda, &ptr_addrs).expect("up ptrs");
        let d_in = cuda.alloc_from(&batch_in).expect("in");
        let mut out = cuda.alloc_f32(n_seqs * channels).expect("out");
        unsafe {
            causal_conv_dilated_batch_ptrs(
                &cuda, &d_in, &d_weight, &d_ptrs, &mut out, channels, klen, dilation, n_seqs,
            )
            .expect("ptrs");
        }
        let mut got_next = vec![0.0f32; n_seqs * channels];
        out.download(&cuda, &mut got_next).expect("dl");
        assert!(max_diff(&got_next, &want_next) < 1e-6);
        for (seq, state) in current_states.iter().enumerate() {
            let mut got_state = vec![0.0f32; state_len];
            state.download(&cuda, &mut got_state).expect("dl state");
            assert!(max_diff(&got_state, &want_states[seq]) < 1e-6);
        }
    }

    #[test]
    fn batched_stream_and_ngram_kernels_match_single_row_sequence() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let hidden = 96usize;
        let streams = 4usize;
        let width = hidden * streams;
        let n_rows = 14usize;

        let x: Vec<f32> = (0..n_rows * width)
            .map(|i| ((i * 17 % 53) as f32 - 26.0) * 0.05)
            .collect();
        let norm_w: Vec<f32> = (0..width)
            .map(|i| 0.8 + ((i * 7 % 19) as f32) * 0.02)
            .collect();
        let up: Vec<f32> = (0..n_rows * width)
            .map(|i| ((i * 11 % 41) as f32 - 20.0) * 0.08)
            .collect();
        let out_vec: Vec<f32> = (0..n_rows * hidden)
            .map(|i| ((i * 13 % 37) as f32 - 18.0) * 0.06)
            .collect();
        let inject: Vec<f32> = (0..n_rows * streams)
            .map(|i| 0.4 + (i % 7) as f32 * 0.1)
            .collect();
        let key: Vec<f32> = (0..n_rows * width)
            .map(|i| ((i * 19 % 47) as f32 - 23.0) * 0.04)
            .collect();
        let value: Vec<f32> = (0..n_rows * hidden)
            .map(|i| ((i * 23 % 43) as f32 - 21.0) * 0.05)
            .collect();

        // rmsnorm_grouped_rows + stream_mix_reduce_rows + stream_write_back_rows + ngram_gate_value_rows
        let mut seq_normed = vec![0.0f32; n_rows * width];
        let mut seq_mixed = vec![0.0f32; n_rows * hidden];
        let mut seq_state = x.clone();
        let mut seq_gated = vec![0.0f32; n_rows * width];

        let mut d_row_x = cuda.alloc_f32(width).expect("alloc");
        let mut d_row_out = cuda.alloc_f32(width).expect("alloc");
        let d_norm_w = cuda.alloc_from(&norm_w).expect("alloc");
        let d_row_up = cuda.alloc_f32(width).expect("alloc");
        let mut d_row_mixed = cuda.alloc_f32(hidden).expect("alloc");
        let d_row_branch = cuda.alloc_f32(hidden).expect("alloc");
        let d_row_inj = cuda.alloc_f32(streams).expect("alloc");
        let d_row_key = cuda.alloc_f32(width).expect("alloc");
        let d_row_val = cuda.alloc_f32(hidden).expect("alloc");
        let mut d_row_gated = cuda.alloc_f32(width).expect("alloc");

        for r in 0..n_rows {
            d_row_x
                .upload(&cuda, &x[r * width..(r + 1) * width])
                .expect("up");
            rmsnorm_grouped(
                &cuda,
                &mut d_row_out,
                &d_row_x,
                &d_norm_w,
                1e-5,
                hidden,
                streams,
            )
            .expect("norm");
            d_row_out
                .download(&cuda, &mut seq_normed[r * width..(r + 1) * width])
                .expect("dn");

            d_row_up
                .upload(&cuda, &up[r * width..(r + 1) * width])
                .expect("up");
            stream_mix_reduce(
                &cuda,
                &mut d_row_mixed,
                &d_row_up,
                &d_row_out,
                hidden,
                streams,
            )
            .expect("reduce");
            d_row_mixed
                .download(&cuda, &mut seq_mixed[r * hidden..(r + 1) * hidden])
                .expect("dn");

            d_row_branch
                .upload(&cuda, &out_vec[r * hidden..(r + 1) * hidden])
                .expect("up");
            d_row_inj
                .upload(&cuda, &inject[r * streams..(r + 1) * streams])
                .expect("up");
            stream_write_back(
                &cuda,
                &mut d_row_x,
                &d_row_branch,
                &d_row_inj,
                hidden,
                streams,
            )
            .expect("wb");
            d_row_x
                .download(&cuda, &mut seq_state[r * width..(r + 1) * width])
                .expect("dn");

            d_row_key
                .upload(&cuda, &key[r * width..(r + 1) * width])
                .expect("up");
            d_row_val
                .upload(&cuda, &value[r * hidden..(r + 1) * hidden])
                .expect("up");
            ngram_gate_value(
                &cuda,
                &mut d_row_gated,
                &d_row_key,
                &d_row_out,
                &d_row_val,
                hidden,
                streams,
            )
            .expect("gate");
            d_row_gated
                .download(&cuda, &mut seq_gated[r * width..(r + 1) * width])
                .expect("dn");
        }

        let d_bx = cuda.alloc_from(&x).expect("bx");
        let mut d_bnormed = cuda.alloc_f32(n_rows * width).expect("bnormed");
        let d_bup = cuda.alloc_from(&up).expect("bup");
        let mut d_bmixed = cuda.alloc_f32(n_rows * hidden).expect("bmixed");
        let mut d_bstate = cuda.alloc_from(&x).expect("bstate");
        let d_bbranch = cuda.alloc_from(&out_vec).expect("bbranch");
        let d_binj = cuda.alloc_from(&inject).expect("binj");
        let d_bkey = cuda.alloc_from(&key).expect("bkey");
        let d_bval = cuda.alloc_from(&value).expect("bval");
        let mut d_bgated = cuda.alloc_f32(n_rows * width).expect("bgated");

        rmsnorm_grouped_rows(
            &cuda,
            &mut d_bnormed,
            &d_bx,
            &d_norm_w,
            1e-5,
            hidden,
            streams,
            n_rows,
        )
        .expect("bnorm");
        stream_mix_reduce_rows(
            &cuda,
            &mut d_bmixed,
            &d_bup,
            &d_bnormed,
            hidden,
            streams,
            n_rows,
        )
        .expect("bmix");
        stream_write_back_rows(
            &cuda,
            &mut d_bstate,
            &d_bbranch,
            &d_binj,
            hidden,
            streams,
            n_rows,
        )
        .expect("bwb");
        ngram_gate_value_rows(
            &cuda,
            &mut d_bgated,
            &d_bkey,
            &d_bnormed,
            &d_bval,
            hidden,
            streams,
            n_rows,
        )
        .expect("bgate");

        let mut got_normed = vec![0.0f32; n_rows * width];
        let mut got_mixed = vec![0.0f32; n_rows * hidden];
        let mut got_state = vec![0.0f32; n_rows * width];
        let mut got_gated = vec![0.0f32; n_rows * width];
        d_bnormed.download(&cuda, &mut got_normed).expect("dn");
        d_bmixed.download(&cuda, &mut got_mixed).expect("dn");
        d_bstate.download(&cuda, &mut got_state).expect("dn");
        d_bgated.download(&cuda, &mut got_gated).expect("dn");

        assert!(max_diff(&got_normed, &seq_normed) < 1e-6);
        assert!(max_diff(&got_mixed, &seq_mixed) < 1e-6);
        assert!(max_diff(&got_state, &seq_state) < 1e-6);
        assert!(max_diff(&got_gated, &seq_gated) < 1e-6);

        // Dilated causal conv across two chunks: first n=5 (< history=9), then n=9 (== history), plus one chunk n=14.
        let channels = width;
        let klen = 4usize;
        let dilation = 3usize;
        let history = (klen - 1) * dilation;
        let conv_w: Vec<f32> = (0..channels * klen)
            .map(|i| ((i * 31 % 29) as f32 - 14.0) * 0.05)
            .collect();
        let init_state: Vec<f32> = (0..history * channels)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.03)
            .collect();
        let d_conv_w = cuda.alloc_from(&conv_w).expect("cw");

        let mut seq_conv_out = vec![0.0f32; n_rows * channels];
        let mut d_seq_state = cuda.alloc_from(&init_state).expect("ss");
        let d_step_in = cuda.alloc_f32(channels).expect("si");
        let mut d_step_out = cuda.alloc_f32(channels).expect("so");
        for r in 0..n_rows {
            d_step_in
                .upload(&cuda, &x[r * channels..(r + 1) * channels])
                .expect("up");
            causal_conv_dilated_step(
                &cuda,
                &d_step_in,
                &d_conv_w,
                &mut d_seq_state,
                &mut d_step_out,
                channels,
                klen,
                dilation,
            )
            .expect("step");
            d_step_out
                .download(&cuda, &mut seq_conv_out[r * channels..(r + 1) * channels])
                .expect("dn");
        }
        let mut want_state = vec![0.0f32; history * channels];
        d_seq_state.download(&cuda, &mut want_state).expect("dn");

        // Chunked 5 + 9 (tests both n < history and n >= history in one state buffer)
        let mut d_chunk_state = cuda.alloc_from(&init_state).expect("cs");
        let d_in1 = cuda.alloc_from(&x[..5 * channels]).expect("in1");
        let mut d_out1 = cuda.alloc_f32(5 * channels).expect("o1");
        causal_conv_dilated_batch(
            &cuda,
            &d_in1,
            &d_conv_w,
            &mut d_chunk_state,
            &mut d_out1,
            channels,
            klen,
            dilation,
            5,
        )
        .expect("chunk1");
        let d_in2 = cuda.alloc_from(&x[5 * channels..]).expect("in2");
        let mut d_out2 = cuda.alloc_f32(9 * channels).expect("o2");
        causal_conv_dilated_batch(
            &cuda,
            &d_in2,
            &d_conv_w,
            &mut d_chunk_state,
            &mut d_out2,
            channels,
            klen,
            dilation,
            9,
        )
        .expect("chunk2");
        let mut got_chunk_out = vec![0.0f32; n_rows * channels];
        d_out1
            .download(&cuda, &mut got_chunk_out[..5 * channels])
            .expect("dn");
        d_out2
            .download(&cuda, &mut got_chunk_out[5 * channels..])
            .expect("dn");
        let mut got_chunk_state = vec![0.0f32; history * channels];
        d_chunk_state
            .download(&cuda, &mut got_chunk_state)
            .expect("dn");

        assert!(max_diff(&got_chunk_out, &seq_conv_out) < 1e-6);
        assert!(max_diff(&got_chunk_state, &want_state) < 1e-6);
    }

    #[test]
    fn stream_mix_quant_kernels_match_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let eps = 1e-5f32;
        for (hidden, streams, rank) in [(40usize, 1usize, 40usize), (64, 4, 100)] {
            let width = hidden * streams;
            let x: Vec<f32> = (0..width)
                .map(|i| (((i * 17 + 3) % 43) as f32 - 21.0) * 0.05)
                .collect();
            let norm_w: Vec<f32> = (0..width)
                .map(|i| 0.75 + ((i * 11) % 13) as f32 * 0.03)
                .collect();
            let d_x = cuda.alloc_from(&x).expect("x");
            let d_nw = cuda.alloc_from(&norm_w).expect("nw");

            // 1. rmsnorm_grouped_rows_quant
            let mut d_ref_norm = cuda.alloc_f32(width).expect("ref_norm");
            rmsnorm_grouped_rows(&cuda, &mut d_ref_norm, &d_x, &d_nw, eps, hidden, streams, 1)
                .expect("unfused norm");
            let blocks_w = width.div_ceil(32);
            let mut d_out_norm = cuda.alloc_f32(width).expect("out_norm");
            let mut d_xq_w = cuda.alloc_i8(blocks_w * 32).expect("xq_w");
            let mut d_xs_w = cuda.alloc_f32(blocks_w).expect("xs_w");
            rmsnorm_grouped_rows_quant(
                &cuda,
                &mut d_out_norm,
                &d_x,
                &d_nw,
                eps,
                hidden,
                streams,
                1,
                Some(QuantTarget {
                    xq: &mut d_xq_w,
                    xs: &mut d_xs_w,
                    cols: width,
                }),
            )
            .expect("quant norm");
            let mut got_n = vec![0.0f32; width];
            let mut want_n = vec![0.0f32; width];
            d_out_norm.download(&cuda, &mut got_n).expect("dl got_n");
            d_ref_norm.download(&cuda, &mut want_n).expect("dl want_n");
            assert_eq!(got_n, want_n, "rmsnorm_grouped width={width}");
            crate::fused::tests::assert_quant_matches_reference(
                &cuda,
                &d_out_norm,
                &d_xq_w,
                &d_xs_w,
                width,
            );

            // 2. stream_mix_activation_rows_quant
            let low: Vec<f32> = (0..rank)
                .map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.08)
                .collect();
            let mut d_ref_low = cuda.alloc_from(&low).expect("ref_low");
            stream_mix_activation_rows(&cuda, &mut d_ref_low, rank, streams, 1)
                .expect("unfused act");
            let blocks_r = rank.div_ceil(32);
            let mut d_out_low = cuda.alloc_from(&low).expect("out_low");
            let mut d_xq_r = cuda.alloc_i8(blocks_r * 32).expect("xq_r");
            let mut d_xs_r = cuda.alloc_f32(blocks_r).expect("xs_r");
            stream_mix_activation_rows_quant(
                &cuda,
                &mut d_out_low,
                rank,
                streams,
                1,
                Some(QuantTarget {
                    xq: &mut d_xq_r,
                    xs: &mut d_xs_r,
                    cols: rank,
                }),
            )
            .expect("quant act");
            let mut got_l = vec![0.0f32; rank];
            let mut want_l = vec![0.0f32; rank];
            d_out_low.download(&cuda, &mut got_l).expect("dl got_l");
            d_ref_low.download(&cuda, &mut want_l).expect("dl want_l");
            assert_eq!(got_l, want_l, "stream_mix_activation rank={rank}");
            crate::fused::tests::assert_quant_matches_reference(
                &cuda, &d_out_low, &d_xq_r, &d_xs_r, rank,
            );

            // 3. stream_mix_reduce_rows_quant
            let up: Vec<f32> = (0..width)
                .map(|i| (((i * 13 + 9) % 39) as f32 - 19.0) * 0.06)
                .collect();
            let d_up = cuda.alloc_from(&up).expect("up");
            let mut d_ref_mix = cuda.alloc_f32(hidden).expect("ref_mix");
            stream_mix_reduce_rows(
                &cuda,
                &mut d_ref_mix,
                &d_up,
                &d_out_norm,
                hidden,
                streams,
                1,
            )
            .expect("unfused red");
            let blocks_h = hidden.div_ceil(32);
            let mut d_out_mix = cuda.alloc_f32(hidden).expect("out_mix");
            let mut d_xq_h = cuda.alloc_i8(blocks_h * 32).expect("xq_h");
            let mut d_xs_h = cuda.alloc_f32(blocks_h).expect("xs_h");
            stream_mix_reduce_rows_quant(
                &cuda,
                &mut d_out_mix,
                &d_up,
                &d_out_norm,
                hidden,
                streams,
                1,
                Some(QuantTarget {
                    xq: &mut d_xq_h,
                    xs: &mut d_xs_h,
                    cols: hidden,
                }),
            )
            .expect("quant red");
            let mut got_m = vec![0.0f32; hidden];
            let mut want_m = vec![0.0f32; hidden];
            d_out_mix.download(&cuda, &mut got_m).expect("dl got_m");
            d_ref_mix.download(&cuda, &mut want_m).expect("dl want_m");
            assert_eq!(got_m, want_m, "stream_mix_reduce hidden={hidden}");
            crate::fused::tests::assert_quant_matches_reference(
                &cuda, &d_out_mix, &d_xq_h, &d_xs_h, hidden,
            );
        }
    }

    #[test]
    fn fused_stream_mix_dp4a_matches_unfused_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // Covers: small W=1 (128x4 r64/256), W=4 split (512x4 r64), W=8 split
        // (1024x4 r32), non-4-stream rank=256 (256x3 r256), and Qwen4 decode
        // shape (2048x4 r256, K=8 reg rmsnorm + 4-stream prefetched up+reduce).
        let cases = [
            (128usize, 4usize, 64usize),
            (128, 4, 256),
            (512, 4, 64),
            (1024, 4, 32),
            (256, 3, 256),
            (2048, 4, 256),
        ];
        for (hidden, streams, rank) in cases {
            let width = hidden * streams;
            let up_bpr = rank / 32;

            let down_bpr = width / 32;
            let x_init: Vec<f32> = (0..width)
                .map(|i| (((i * 19 + 3) % 47) as f32 - 23.0) * 0.04)
                .collect();
            let wb_out: Vec<f32> = (0..hidden)
                .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) * 0.03)
                .collect();
            let wb_inj: Vec<f32> = [0.4f32, -0.7, 1.1, 0.25][..streams].to_vec();
            let weight: Vec<f32> = (0..width)
                .map(|i| 0.5 + (((i * 7 + 2) % 29) as f32) * 0.02)
                .collect();

            // Reference write_back + rmsnorm_grouped_rows_quant
            let mut d_ref_state = cuda.alloc_from(&x_init).expect("ref_state");
            let d_wb_out = cuda.alloc_from(&wb_out).expect("wb_out");
            let d_wb_inj = cuda.alloc_from(&wb_inj).expect("wb_inj");
            let d_weight = cuda.alloc_from(&weight).expect("weight");
            let mut d_ref_normed = cuda.alloc_f32(width).expect("ref_normed");
            let mut d_ref_nxq = cuda.alloc_i8(down_bpr * 32).expect("ref_nxq");
            let mut d_ref_nxs = cuda.alloc_f32(down_bpr).expect("ref_nxs");
            stream_write_back_rows(
                &cuda,
                &mut d_ref_state,
                &d_wb_out,
                &d_wb_inj,
                hidden,
                streams,
                1,
            )
            .expect("ref wb");
            rmsnorm_grouped_rows_quant(
                &cuda,
                &mut d_ref_normed,
                &d_ref_state,
                &d_weight,
                1e-6,
                hidden,
                streams,
                1,
                Some(QuantTarget {
                    xq: &mut d_ref_nxq,
                    xs: &mut d_ref_nxs,
                    cols: width,
                }),
            )
            .expect("ref rmsnorm");

            // Fused write_back + rmsnorm_grouped_rows_quant
            let mut d_fus_state = cuda.alloc_from(&x_init).expect("fus_state");
            let mut d_fus_normed = cuda.alloc_f32(width).expect("fus_normed");
            let mut d_fus_nxq = cuda.alloc_i8(down_bpr * 32).expect("fus_nxq");
            let mut d_fus_nxs = cuda.alloc_f32(down_bpr).expect("fus_nxs");
            stream_write_back_rmsnorm_grouped_rows_quant(
                &cuda,
                &mut d_fus_normed,
                &mut d_fus_state,
                &d_wb_out,
                &d_wb_inj,
                &d_weight,
                1e-6,
                hidden,
                streams,
                1,
                Some(QuantTarget {
                    xq: &mut d_fus_nxq,
                    xs: &mut d_fus_nxs,
                    cols: width,
                }),
            )
            .expect("fus wb+norm");

            let mut got_state = vec![0.0f32; width];
            let mut want_state = vec![0.0f32; width];
            d_fus_state
                .download(&cuda, &mut got_state)
                .expect("dl state");
            d_ref_state
                .download(&cuda, &mut want_state)
                .expect("dl ref_state");
            for (a, b) in got_state.iter().zip(want_state.iter()) {
                assert!((a - b).abs() <= 1e-6, "state mismatch {a} vs {b}");
            }
            let mut got_norm = vec![0.0f32; width];
            let mut want_norm = vec![0.0f32; width];
            d_fus_normed
                .download(&cuda, &mut got_norm)
                .expect("dl norm");
            d_ref_normed
                .download(&cuda, &mut want_norm)
                .expect("dl ref_norm");
            for (a, b) in got_norm.iter().zip(want_norm.iter()) {
                assert!((a - b).abs() <= 1e-5, "norm mismatch {a} vs {b}");
            }

            // Quantized down + up weights + BF16 inject weights
            let down_f32: Vec<f32> = (0..rank * width)
                .map(|i| (((i * 23 + 1) % 53) as f32 - 26.0) * 0.02)
                .collect();
            let d_down_f32 = cuda.alloc_from(&down_f32).expect("down_f32");
            let mut d_down_q = cuda.alloc_i8(rank * down_bpr * 32).expect("down_q");
            let mut d_down_s = cuda.alloc_f32(rank * down_bpr).expect("down_s");
            crate::matvec::quant_decode_quantize_x_batch(
                &cuda,
                &mut d_down_q,
                &mut d_down_s,
                &d_down_f32,
                rank,
                width,
                down_bpr,
            )
            .expect("q down");

            let up_f32: Vec<f32> = (0..width * rank)
                .map(|i| (((i * 29 + 7) % 43) as f32 - 21.0) * 0.02)
                .collect();
            let d_up_f32 = cuda.alloc_from(&up_f32).expect("up_f32");
            let mut d_up_q = cuda.alloc_i8(width * up_bpr * 32).expect("up_q");
            let mut d_up_s = cuda.alloc_f32(width * up_bpr).expect("up_s");
            crate::matvec::quant_decode_quantize_x_batch(
                &cuda,
                &mut d_up_q,
                &mut d_up_s,
                &d_up_f32,
                width,
                rank,
                up_bpr,
            )
            .expect("q up");

            let inj_bf16: Vec<u16> = (0..streams * width)
                .map(|i| {
                    let v = (((i * 17 + 11) % 37) as f32 - 18.0) * 0.015;
                    ((v.to_bits() >> 16) & 0xffff) as u16
                })
                .collect();
            let d_inj_bf16 = cuda.alloc_bf16(inj_bf16.len()).expect("inj_bf16");
            d_inj_bf16
                .upload_u16(&cuda, &inj_bf16)
                .expect("ul inj_bf16");

            // Unfused down + inject + act + up + reduce + quant
            let mut d_ref_low = cuda.alloc_f32(rank).expect("ref_low");
            let mut d_ref_inj = cuda.alloc_f32(streams).expect("ref_inj");
            crate::matvec::quant_decode_dp4a(
                &cuda,
                &d_down_q,
                &d_down_s,
                &d_ref_nxq,
                &d_ref_nxs,
                &mut d_ref_low,
                rank,
                down_bpr,
                width,
            )
            .expect("ref down dp4a");
            crate::matvec::small_bf16_matvec_f32(
                &cuda,
                &d_inj_bf16,
                &d_ref_normed,
                &mut d_ref_inj,
                streams,
                width,
            )
            .expect("ref inj bf16");
            stream_inject_weights_rows(&cuda, &mut d_ref_inj, streams, 1).expect("ref inj act");
            let mut d_ref_lxq = cuda.alloc_i8(up_bpr * 32).expect("ref_lxq");
            let mut d_ref_lxs = cuda.alloc_f32(up_bpr).expect("ref_lxs");
            stream_mix_activation_rows_quant(
                &cuda,
                &mut d_ref_low,
                rank,
                streams,
                1,
                Some(QuantTarget {
                    xq: &mut d_ref_lxq,
                    xs: &mut d_ref_lxs,
                    cols: rank,
                }),
            )
            .expect("ref low act");
            let mut d_ref_up = cuda.alloc_f32(width).expect("ref_up");
            crate::matvec::quant_decode_dp4a(
                &cuda,
                &d_up_q,
                &d_up_s,
                &d_ref_lxq,
                &d_ref_lxs,
                &mut d_ref_up,
                width,
                up_bpr,
                rank,
            )
            .expect("ref up dp4a");
            let mut d_ref_mixed = cuda.alloc_f32(hidden).expect("ref_mixed");
            let blocks_h = hidden / 32;
            let mut d_ref_mxq = cuda.alloc_i8(blocks_h * 32).expect("ref_mxq");
            let mut d_ref_mxs = cuda.alloc_f32(blocks_h).expect("ref_mxs");
            stream_mix_reduce_rows_quant(
                &cuda,
                &mut d_ref_mixed,
                &d_ref_up,
                &d_ref_normed,
                hidden,
                streams,
                1,
                Some(QuantTarget {
                    xq: &mut d_ref_mxq,
                    xs: &mut d_ref_mxs,
                    cols: hidden,
                }),
            )
            .expect("ref reduce");

            // Fused down+inject + up+reduce+quant
            let mut d_fus_low = cuda.alloc_f32(rank).expect("fus_low");
            let mut d_fus_inj = cuda.alloc_f32(streams).expect("fus_inj");
            stream_mix_down_inject_dp4a(
                &cuda,
                &mut d_fus_low,
                Some((&d_inj_bf16, &mut d_fus_inj)),
                &d_down_q,
                &d_down_s,
                &d_fus_normed,
                &d_fus_nxq,
                &d_fus_nxs,
                rank,
                hidden,
                streams,
                down_bpr,
            )
            .expect("fus down+inj");
            let mut d_fus_mixed = cuda.alloc_f32(hidden).expect("fus_mixed");
            let mut d_fus_mxq = cuda.alloc_i8(blocks_h * 32).expect("fus_mxq");
            let mut d_fus_mxs = cuda.alloc_f32(blocks_h).expect("fus_mxs");
            stream_mix_up_reduce_quant_dp4a(
                &cuda,
                &mut d_fus_mixed,
                &d_fus_low,
                &d_fus_normed,
                &d_up_q,
                &d_up_s,
                hidden,
                rank,
                up_bpr,
                streams,
                Some(QuantTarget {
                    xq: &mut d_fus_mxq,
                    xs: &mut d_fus_mxs,
                    cols: hidden,
                }),
            )
            .expect("fus up+red");

            let mut got_inj = vec![0.0f32; streams];
            let mut want_inj = vec![0.0f32; streams];
            d_fus_inj.download(&cuda, &mut got_inj).expect("dl inj");
            d_ref_inj
                .download(&cuda, &mut want_inj)
                .expect("dl ref_inj");
            for (a, b) in got_inj.iter().zip(want_inj.iter()) {
                assert!((a - b).abs() <= 1e-4, "inject mismatch {a} vs {b}");
            }
            let mut got_mix = vec![0.0f32; hidden];
            let mut want_mix = vec![0.0f32; hidden];
            d_fus_mixed.download(&cuda, &mut got_mix).expect("dl mix");
            d_ref_mixed
                .download(&cuda, &mut want_mix)
                .expect("dl ref_mix");
            for (a, b) in got_mix.iter().zip(want_mix.iter()) {
                assert!((a - b).abs() <= 1e-3, "mixed mismatch {a} vs {b}");
            }
            crate::fused::tests::assert_quant_matches_reference(
                &cuda,
                &d_fus_mixed,
                &d_fus_mxq,
                &d_fus_mxs,
                hidden,
            );
        }
    }

    #[test]
    fn batched_stream_mix_mma_matches_unfused_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        if !crate::matvec::quant_batch_mma_supported(&cuda) {
            return;
        }
        let hidden = 256usize;
        let streams = 4usize;
        let width = hidden * streams;
        let rank = 256usize;
        let down_bpr = width / 32;
        let up_bpr = rank / 32;

        let norm_w: Vec<f32> = (0..width)
            .map(|i| 0.5 + (((i * 7 + 2) % 29) as f32) * 0.02)
            .collect();
        let d_norm_w = cuda.alloc_from(&norm_w).expect("norm_w");

        let down_f32: Vec<f32> = (0..rank * width)
            .map(|i| (((i * 23 + 1) % 53) as f32 - 26.0) * 0.02)
            .collect();
        let d_down_f32 = cuda.alloc_from(&down_f32).expect("down_f32");
        let mut d_down_q = cuda.alloc_i8(rank * down_bpr * 32).expect("down_q");
        let mut d_down_s = cuda.alloc_f32(rank * down_bpr).expect("down_s");
        crate::matvec::quant_decode_quantize_x_batch(
            &cuda,
            &mut d_down_q,
            &mut d_down_s,
            &d_down_f32,
            rank,
            width,
            down_bpr,
        )
        .expect("q down");

        let up_f32: Vec<f32> = (0..width * rank)
            .map(|i| (((i * 29 + 7) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let d_up_f32 = cuda.alloc_from(&up_f32).expect("up_f32");
        let mut d_up_q = cuda.alloc_i8(width * up_bpr * 32).expect("up_q");
        let mut d_up_s = cuda.alloc_f32(width * up_bpr).expect("up_s");
        crate::matvec::quant_decode_quantize_x_batch(
            &cuda,
            &mut d_up_q,
            &mut d_up_s,
            &d_up_f32,
            width,
            rank,
            up_bpr,
        )
        .expect("q up");

        let inj_bf16: Vec<u16> = (0..streams * width)
            .map(|i| {
                let v = (((i * 17 + 11) % 37) as f32 - 18.0) * 0.015;
                ((v.to_bits() >> 16) & 0xffff) as u16
            })
            .collect();
        let d_inj_bf16 = cuda.alloc_bf16(inj_bf16.len()).expect("inj_bf16");
        d_inj_bf16.upload_u16(&cuda, &inj_bf16).expect("ul inj");
        let inj_f32: Vec<f32> = inj_bf16
            .iter()
            .map(|&bits| f32::from_bits(u32::from(bits) << 16))
            .collect();
        let d_inj_f32 = cuda.alloc_from(&inj_f32).expect("inj_f32");

        let blas = crate::Blas::new(&cuda).expect("blas");

        // Cover BN=16 (partial/full), BN=32, and BN=64 MMA tiles.
        for n in [5usize, 16, 21, 67] {
            let x_init: Vec<f32> = (0..n * width)
                .map(|i| (((i * 19 + 3) % 47) as f32 - 23.0) * 0.04)
                .collect();
            let wb_out: Vec<f32> = (0..n * hidden)
                .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) * 0.03)
                .collect();
            let wb_inj: Vec<f32> = (0..n * streams)
                .map(|i| 0.3 + ((i * 7) % 11) as f32 * 0.1)
                .collect();

            let d_wb_out = cuda.alloc_from(&wb_out).expect("wb_out");
            let d_wb_inj = cuda.alloc_from(&wb_inj).expect("wb_inj");

            // Reference unfused batch path
            let mut d_ref_state = cuda.alloc_from(&x_init).expect("ref_state");
            stream_write_back_rows(
                &cuda,
                &mut d_ref_state,
                &d_wb_out,
                &d_wb_inj,
                hidden,
                streams,
                n,
            )
            .expect("ref wb");
            let mut d_ref_normed = cuda.alloc_f32(n * width).expect("ref_normed");
            rmsnorm_grouped_rows(
                &cuda,
                &mut d_ref_normed,
                &d_ref_state,
                &d_norm_w,
                1e-6,
                hidden,
                streams,
                n,
            )
            .expect("ref norm");
            let mut d_ref_low = cuda.alloc_f32(n * rank).expect("ref_low");
            let mut d_ref_xq = cuda.alloc_i8(n * width).expect("ref_xq");
            let mut d_ref_xsc = cuda.alloc_f32(n * down_bpr).expect("ref_xsc");
            crate::matvec::quant_matvec_cached_batch_mma_hilo(
                &cuda,
                &d_down_q,
                &d_down_s,
                &d_ref_normed,
                &mut d_ref_xq,
                &mut d_ref_xsc,
                None,
                None,
                &mut d_ref_low,
                rank,
                n,
                width,
                down_bpr,
            )
            .expect("ref down");
            let mut d_ref_inj = cuda.alloc_f32(n * streams).expect("ref_inj");
            blas.gemm_f32(
                &mut d_ref_inj,
                &d_inj_f32,
                &d_ref_normed,
                crate::GemmShape {
                    rows: streams,
                    n,
                    cols: width,
                    stride: width,
                },
            )
            .expect("ref inj gemm");
            stream_inject_weights_rows(&cuda, &mut d_ref_inj, streams, n).expect("ref inj act");
            stream_mix_activation_rows(&cuda, &mut d_ref_low, rank, streams, n)
                .expect("ref low act");
            let mut d_ref_up = cuda.alloc_f32(n * width).expect("ref_up");
            crate::matvec::quant_matvec_cached_batch_mma_hilo(
                &cuda,
                &d_up_q,
                &d_up_s,
                &d_ref_low,
                &mut d_ref_xq,
                &mut d_ref_xsc,
                None,
                None,
                &mut d_ref_up,
                width,
                n,
                rank,
                up_bpr,
            )
            .expect("ref up");
            let mut d_ref_out = cuda.alloc_f32(n * hidden).expect("ref_out");
            stream_mix_reduce_rows(
                &cuda,
                &mut d_ref_out,
                &d_ref_up,
                &d_ref_normed,
                hidden,
                streams,
                n,
            )
            .expect("ref red");

            // Fused batched MMA path
            let mut d_fus_state = cuda.alloc_from(&x_init).expect("fus_state");
            let mut d_fus_normed = cuda.alloc_f32(n * width).expect("fus_normed");
            let mut d_fus_xq = cuda.alloc_i8(n * width).expect("fus_xq");
            let mut d_fus_xsc = cuda.alloc_f32(n * down_bpr).expect("fus_xsc");
            stream_write_back_rmsnorm_grouped_rows_quant(
                &cuda,
                &mut d_fus_normed,
                &mut d_fus_state,
                &d_wb_out,
                &d_wb_inj,
                &d_norm_w,
                1e-6,
                hidden,
                streams,
                n,
                Some(QuantTarget {
                    xq: &mut d_fus_xq,
                    xs: &mut d_fus_xsc,
                    cols: n * width,
                }),
            )
            .expect("fus wb+norm+quant");

            let mut d_fus_low = cuda.alloc_f32(n * rank).expect("fus_low");
            let mut d_fus_lxq = cuda.alloc_i8(n * rank).expect("fus_lxq");
            let mut d_fus_lxsc = cuda.alloc_f32(n * up_bpr).expect("fus_lxsc");
            let mut d_fus_inj = cuda.alloc_f32(n * streams).expect("fus_inj");
            let mut d_scratch = cuda
                .alloc_f32(8 * n * rank + 8 * n * streams)
                .expect("scratch");
            stream_mix_down_inject_batch_mma(
                &cuda,
                &mut d_fus_low,
                &mut d_fus_lxq,
                &mut d_fus_lxsc,
                Some((&d_inj_bf16, &mut d_fus_inj)),
                &mut d_scratch,
                &d_down_q,
                &d_down_s,
                &d_fus_normed,
                &d_fus_xq,
                &d_fus_xsc,
                rank,
                n,
                hidden,
                streams,
                down_bpr,
            )
            .expect("fus down+inj");
            let mut d_fus_out = cuda.alloc_f32(n * hidden).expect("fus_out");
            stream_mix_up_reduce_batch_mma(
                &cuda,
                &mut d_fus_out,
                &d_up_q,
                &d_up_s,
                &d_fus_lxq,
                &d_fus_lxsc,
                &d_fus_normed,
                hidden,
                n,
                rank,
                up_bpr,
                streams,
            )
            .expect("fus up+red");

            let mut got_inj = vec![0.0f32; n * streams];
            let mut want_inj = vec![0.0f32; n * streams];
            d_fus_inj.download(&cuda, &mut got_inj).expect("dl inj");
            d_ref_inj
                .download(&cuda, &mut want_inj)
                .expect("dl want_inj");
            assert!(
                max_diff(&got_inj, &want_inj) < 1e-3,
                "n={n} batch inj diff {}",
                max_diff(&got_inj, &want_inj)
            );
            let mut got_out = vec![0.0f32; n * hidden];
            let mut want_out = vec![0.0f32; n * hidden];
            d_fus_out.download(&cuda, &mut got_out).expect("dl out");
            d_ref_out
                .download(&cuda, &mut want_out)
                .expect("dl want_out");
            let mut got_low = vec![0.0f32; n * rank];
            let mut want_low = vec![0.0f32; n * rank];
            d_fus_low.download(&cuda, &mut got_low).expect("dl low");
            d_ref_low
                .download(&cuda, &mut want_low)
                .expect("dl want_low");
            eprintln!(
                "n={n} batch low diff = {}, inj diff = {}, out diff = {}",
                max_diff(&got_low, &want_low),
                max_diff(&got_inj, &want_inj),
                max_diff(&got_out, &want_out)
            );
            assert!(
                max_diff(&got_low, &want_low) < 5e-3,
                "n={n} batch low diff {}",
                max_diff(&got_low, &want_low)
            );
            assert!(
                max_diff(&got_out, &want_out) < 5e-3,
                "n={n} batch out diff {}",
                max_diff(&got_out, &want_out)
            );

            // Also verify prefused inject inside wb+rmsnorm + down_batch_mma_prefused.
            let mut d_pf_state = cuda.alloc_from(&x_init).expect("pf_state");
            let mut d_pf_normed = cuda.alloc_f32(n * width).expect("pf_normed");
            let mut d_pf_xq = cuda.alloc_i8(n * width).expect("pf_xq");
            let mut d_pf_xsc = cuda.alloc_f32(n * down_bpr).expect("pf_xsc");
            let mut d_pf_low = cuda.alloc_f32(n * rank).expect("pf_low");
            let mut d_pf_lxq = cuda.alloc_i8(n * rank).expect("pf_lxq");
            let mut d_pf_lxsc = cuda.alloc_f32(n * up_bpr).expect("pf_lxsc");
            let mut d_pf_inj = cuda.alloc_f32(n * streams).expect("pf_inj");
            let mut d_pf_scratch = cuda
                .alloc_f32(8 * n * rank + 8 * n * streams)
                .expect("pf_scratch");
            let inj_off = stream_mix_down_batch_k_split(rank, n, down_bpr) * n * rank;
            stream_write_back_rmsnorm_grouped_rows_quant_inject(
                &cuda,
                &mut d_pf_normed,
                &mut d_pf_state,
                &d_wb_out,
                &d_wb_inj,
                &d_norm_w,
                1e-6,
                hidden,
                streams,
                n,
                Some(QuantTarget {
                    xq: &mut d_pf_xq,
                    xs: &mut d_pf_xsc,
                    cols: n * width,
                }),
                Some((&d_inj_bf16, &mut d_pf_scratch, inj_off)),
            )
            .expect("pf wb+norm+inj");
            stream_mix_down_batch_mma_prefused(
                &cuda,
                &mut d_pf_low,
                &mut d_pf_lxq,
                &mut d_pf_lxsc,
                &mut d_pf_inj,
                &mut d_pf_scratch,
                &d_down_q,
                &d_down_s,
                &d_pf_normed,
                &d_pf_xq,
                &d_pf_xsc,
                rank,
                n,
                hidden,
                streams,
                down_bpr,
            )
            .expect("pf down");
            let mut got_pf_inj = vec![0.0f32; n * streams];
            let mut got_pf_low = vec![0.0f32; n * rank];
            d_pf_inj
                .download(&cuda, &mut got_pf_inj)
                .expect("dl pf_inj");
            d_pf_low
                .download(&cuda, &mut got_pf_low)
                .expect("dl pf_low");
            assert!(
                max_diff(&got_pf_inj, &want_inj) < 1e-3,
                "n={n} prefused inj diff {}",
                max_diff(&got_pf_inj, &want_inj)
            );
            assert!(
                max_diff(&got_pf_low, &want_low) < 5e-3,
                "n={n} prefused low diff {}",
                max_diff(&got_pf_low, &want_low)
            );
        }
    }

    #[test]
    #[ignore]
    fn stream_mix_decode_timing() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // Qwen4-35B-A3B stream mixer shape: hidden=2048, streams=4, rank=256.
        // Rotate over 16 weight sets (~69 MiB) so weights stream cold from DRAM
        // rather than hitting L2, matching 81 distinct mixers per token.
        let hidden = 2048usize;
        let streams = 4usize;
        let width = hidden * streams;
        let rank = 256usize;
        let down_bpr = width / 32;
        let up_bpr = rank / 32;
        let blocks_h = hidden / 32;
        let slots = 16usize;

        let mut d_state = cuda.alloc_from(&vec![0.1f32; width]).expect("state");
        let d_wb_out = cuda.alloc_from(&vec![0.02f32; hidden]).expect("wb_out");
        let d_wb_inj = cuda.alloc_from(&[0.5f32; 4]).expect("wb_inj");
        let d_weight = cuda.alloc_from(&vec![1.0f32; width]).expect("weight");
        let mut d_normed = cuda.alloc_f32(width).expect("normed");
        let mut d_nxq = cuda.alloc_i8(down_bpr * 32).expect("nxq");
        let mut d_nxs = cuda.alloc_f32(down_bpr).expect("nxs");
        let mut d_low = cuda.alloc_f32(rank).expect("low");
        let mut d_inj_out = cuda.alloc_f32(streams).expect("inj_out");
        let mut d_mixed = cuda.alloc_f32(hidden).expect("mixed");
        let mut d_mxq = cuda.alloc_i8(blocks_h * 32).expect("mxq");
        let mut d_mxs = cuda.alloc_f32(blocks_h).expect("mxs");

        let mut down_qs = Vec::with_capacity(slots);
        let mut down_ss = Vec::with_capacity(slots);
        let mut up_qs = Vec::with_capacity(slots);
        let mut up_ss = Vec::with_capacity(slots);
        let mut inj_ws = Vec::with_capacity(slots);
        for _ in 0..slots {
            down_qs.push(cuda.alloc_i8(rank * down_bpr * 32).expect("down_q"));
            down_ss.push(cuda.alloc_f32(rank * down_bpr).expect("down_s"));
            up_qs.push(cuda.alloc_i8(width * up_bpr * 32).expect("up_q"));
            up_ss.push(cuda.alloc_f32(width * up_bpr).expect("up_s"));
            inj_ws.push(cuda.alloc_bf16(streams * width).expect("inj_w"));
        }

        fn measure_us(cuda: &Cuda, slots: usize, iters: usize, mut body: impl FnMut(usize)) -> f64 {
            let mut start: ffi::CudaEvent = std::ptr::null_mut();
            let mut stop: ffi::CudaEvent = std::ptr::null_mut();
            // SAFETY: valid event out-pointers on live CUDA context.
            unsafe {
                assert_eq!(ffi::cudaEventCreate(&mut start), ffi::CUDA_SUCCESS);
                assert_eq!(ffi::cudaEventCreate(&mut stop), ffi::CUDA_SUCCESS);
            }
            for i in 0..16 {
                body(i % slots);
            }
            cuda.synchronize().expect("warmup sync");
            // SAFETY: events and stream are live.
            unsafe {
                assert_eq!(ffi::cudaEventRecord(start, cuda.stream), ffi::CUDA_SUCCESS);
            }
            for i in 0..iters {
                body(i % slots);
            }
            // SAFETY: events and stream are live.
            unsafe {
                assert_eq!(ffi::cudaEventRecord(stop, cuda.stream), ffi::CUDA_SUCCESS);
            }
            cuda.synchronize().expect("measure sync");
            let mut ms = 0.0f32;
            // SAFETY: both events completed.
            unsafe {
                assert_eq!(
                    ffi::cudaEventElapsedTime(&mut ms, start, stop),
                    ffi::CUDA_SUCCESS
                );
                ffi::cudaEventDestroy(start);
                ffi::cudaEventDestroy(stop);
            }
            f64::from(ms) * 1e3 / iters as f64
        }

        // Wake GPU out of idle P8 clocks before sampling (~50 ms).
        for i in 0..3000 {
            let s = i % slots;
            stream_mix_up_reduce_quant_dp4a(
                &cuda,
                &mut d_mixed,
                &d_low,
                &d_normed,
                &up_qs[s],
                &up_ss[s],
                hidden,
                rank,
                up_bpr,
                streams,
                Some(QuantTarget {
                    xq: &mut d_mxq,
                    xs: &mut d_mxs,
                    cols: hidden,
                }),
            )
            .expect("warmup");
        }
        cuda.synchronize().expect("clock warmup");

        let iters = 256usize;
        let mut samples_norm = Vec::new();
        let mut samples_down = Vec::new();
        let mut samples_up = Vec::new();
        let mut samples_all = Vec::new();
        for _ in 0..5 {
            samples_norm.push(measure_us(&cuda, slots, iters, |_| {
                stream_write_back_rmsnorm_grouped_rows_quant(
                    &cuda,
                    &mut d_normed,
                    &mut d_state,
                    &d_wb_out,
                    &d_wb_inj,
                    &d_weight,
                    1e-6,
                    hidden,
                    streams,
                    1,
                    Some(QuantTarget {
                        xq: &mut d_nxq,
                        xs: &mut d_nxs,
                        cols: width,
                    }),
                )
                .expect("norm");
            }));
            samples_down.push(measure_us(&cuda, slots, iters, |s| {
                stream_mix_down_inject_dp4a(
                    &cuda,
                    &mut d_low,
                    Some((&inj_ws[s], &mut d_inj_out)),
                    &down_qs[s],
                    &down_ss[s],
                    &d_normed,
                    &d_nxq,
                    &d_nxs,
                    rank,
                    hidden,
                    streams,
                    down_bpr,
                )
                .expect("down");
            }));
            samples_up.push(measure_us(&cuda, slots, iters, |s| {
                stream_mix_up_reduce_quant_dp4a(
                    &cuda,
                    &mut d_mixed,
                    &d_low,
                    &d_normed,
                    &up_qs[s],
                    &up_ss[s],
                    hidden,
                    rank,
                    up_bpr,
                    streams,
                    Some(QuantTarget {
                        xq: &mut d_mxq,
                        xs: &mut d_mxs,
                        cols: hidden,
                    }),
                )
                .expect("up");
            }));
            samples_all.push(measure_us(&cuda, slots, iters, |s| {
                stream_write_back_rmsnorm_grouped_rows_quant(
                    &cuda,
                    &mut d_normed,
                    &mut d_state,
                    &d_wb_out,
                    &d_wb_inj,
                    &d_weight,
                    1e-6,
                    hidden,
                    streams,
                    1,
                    Some(QuantTarget {
                        xq: &mut d_nxq,
                        xs: &mut d_nxs,
                        cols: width,
                    }),
                )
                .expect("norm");
                stream_mix_down_inject_dp4a(
                    &cuda,
                    &mut d_low,
                    Some((&inj_ws[s], &mut d_inj_out)),
                    &down_qs[s],
                    &down_ss[s],
                    &d_normed,
                    &d_nxq,
                    &d_nxs,
                    rank,
                    hidden,
                    streams,
                    down_bpr,
                )
                .expect("down");
                stream_mix_up_reduce_quant_dp4a(
                    &cuda,
                    &mut d_mixed,
                    &d_low,
                    &d_normed,
                    &up_qs[s],
                    &up_ss[s],
                    hidden,
                    rank,
                    up_bpr,
                    streams,
                    Some(QuantTarget {
                        xq: &mut d_mxq,
                        xs: &mut d_mxs,
                        cols: hidden,
                    }),
                )
                .expect("up");
            }));
        }

        // Captured graph of 16 rotating slots (16 full stream_mix calls per replay).
        let graph = crate::graph::capture_graph_no_warmup(&cuda, &mut |c| {
            for s in 0..slots {
                stream_write_back_rmsnorm_grouped_rows_quant(
                    c,
                    &mut d_normed,
                    &mut d_state,
                    &d_wb_out,
                    &d_wb_inj,
                    &d_weight,
                    1e-6,
                    hidden,
                    streams,
                    1,
                    Some(QuantTarget {
                        xq: &mut d_nxq,
                        xs: &mut d_nxs,
                        cols: width,
                    }),
                )?;
                stream_mix_down_inject_dp4a(
                    c,
                    &mut d_low,
                    Some((&inj_ws[s], &mut d_inj_out)),
                    &down_qs[s],
                    &down_ss[s],
                    &d_normed,
                    &d_nxq,
                    &d_nxs,
                    rank,
                    hidden,
                    streams,
                    down_bpr,
                )?;
                stream_mix_up_reduce_quant_dp4a(
                    c,
                    &mut d_mixed,
                    &d_low,
                    &d_normed,
                    &up_qs[s],
                    &up_ss[s],
                    hidden,
                    rank,
                    up_bpr,
                    streams,
                    Some(QuantTarget {
                        xq: &mut d_mxq,
                        xs: &mut d_mxs,
                        cols: hidden,
                    }),
                )?;
            }
            Ok::<(), CudaError>(())
        })
        .expect("capture graph");

        let mut samples_graph = Vec::new();
        for _ in 0..5 {
            let per_replay = measure_us(&cuda, slots, 16, |_| {
                graph.launch(&cuda).expect("replay");
            });
            samples_graph.push(per_replay / slots as f64);
        }

        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let norm_us = median(&mut samples_norm);
        let down_us = median(&mut samples_down);
        let up_us = median(&mut samples_up);
        let all_us = median(&mut samples_all);
        let graph_us = median(&mut samples_graph);
        let total_bytes = (rank * down_bpr * 36 + width * up_bpr * 36 + streams * width * 2) as f64;
        eprintln!(
            "stream_mix (2048x4 r256): wb+norm={norm_us:.2}us  down+inj={down_us:.2}us  up+red={up_us:.2}us  host_all={all_us:.2}us ({:.1} GB/s)  graph_all={graph_us:.2}us ({:.1} GB/s)",
            total_bytes / (all_us * 1e3),
            total_bytes / (graph_us * 1e3),
        );
    }

    #[test]
    fn gather_engram_rows_f32_assembles_hits_misses_and_populates_cache() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        // Cover both float4-vectorized (128) and scalar-fallback (7) widths.
        for head_dim in [128usize, 7usize] {
            let cache_cap = 6usize;
            let mut host_cache = vec![0.0f32; cache_cap * head_dim];
            for s in 0..cache_cap {
                for j in 0..head_dim {
                    host_cache[s * head_dim + j] = (s as f32 + 1.0) * 10.0 + j as f32 * 0.125;
                }
            }
            let n_misses = 3usize;
            let mut host_misses = vec![0.0f32; n_misses * head_dim];
            for m in 0..n_misses {
                for j in 0..head_dim {
                    host_misses[m * head_dim + j] = -(m as f32 + 1.0) * 100.0 - j as f32 * 0.25;
                }
            }
            // Output rows: hit slot 1, miss 0, hit slot 4, duplicate miss 0, miss 1, miss 2.
            let gather_idx = [1i32, -1, 4, -1, -2, -3];
            // Miss 0 -> slot 0, miss 1 -> slot 2, miss 2 -> uncached (-1).
            // All dest slots {0, 2} are strictly disjoint from hit slots {1, 4}.
            let miss_dest = [0i32, 2, -1];
            let n_rows = gather_idx.len();

            let mut d_out = cuda.alloc_f32(n_rows * head_dim).expect("d_out");
            let mut d_cache = cuda.alloc_from(&host_cache).expect("d_cache");
            let d_miss = cuda.alloc_from(&host_misses).expect("d_miss");
            let d_gidx = cuda.alloc_i32(n_rows).expect("d_gidx");
            d_gidx.upload_i32(&cuda, &gather_idx).expect("up gidx");
            let d_dest = cuda.alloc_i32(n_misses).expect("d_dest");
            d_dest.upload_i32(&cuda, &miss_dest).expect("up dest");

            gather_engram_rows_f32(
                &cuda,
                Some(&mut d_out),
                Some(&mut d_cache),
                Some(&d_miss),
                Some(&d_gidx),
                Some(&d_dest),
                n_rows,
                n_misses,
                cache_cap,
                head_dim,
            )
            .expect("gather launch");

            let mut got_out = vec![0.0f32; n_rows * head_dim];
            d_out.download(&cuda, &mut got_out).expect("dl out");
            let mut got_cache = vec![0.0f32; cache_cap * head_dim];
            d_cache.download(&cuda, &mut got_cache).expect("dl cache");

            for (r, &idx) in gather_idx.iter().enumerate() {
                let want_slice = if idx >= 0 {
                    let s = idx as usize;
                    &host_cache[s * head_dim..(s + 1) * head_dim]
                } else {
                    let m = (-idx - 1) as usize;
                    &host_misses[m * head_dim..(m + 1) * head_dim]
                };
                let got_slice = &got_out[r * head_dim..(r + 1) * head_dim];
                for (j, (&a, &b)) in got_slice.iter().zip(want_slice).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "head_dim={head_dim} row={r} lane={j}: got={a} want={b}"
                    );
                }
            }

            // Cache slots 0 and 2 must hold miss 0 and miss 1; other slots unchanged.
            for j in 0..head_dim {
                assert_eq!(got_cache[j].to_bits(), host_misses[j].to_bits());
                assert_eq!(
                    got_cache[2 * head_dim + j].to_bits(),
                    host_misses[head_dim + j].to_bits()
                );
                assert_eq!(
                    got_cache[head_dim + j].to_bits(),
                    host_cache[head_dim + j].to_bits()
                );
            }

            // Cache-only draft prefetch (out: None, n_rows: 0) populates slot 5
            // and subsequent pure-hit gather reads it bit-for-bit.
            let prefetch_row: Vec<f32> = (0..head_dim).map(|j| 777.0 + j as f32).collect();
            let d_pf = cuda.alloc_from(&prefetch_row).expect("d_pf");
            let d_pf_dest = cuda.alloc_i32(1).expect("d_pf_dest");
            d_pf_dest.upload_i32(&cuda, &[5]).expect("up pf dest");
            gather_engram_rows_f32(
                &cuda,
                None,
                Some(&mut d_cache),
                Some(&d_pf),
                None,
                Some(&d_pf_dest),
                0,
                1,
                cache_cap,
                head_dim,
            )
            .expect("prefetch launch");

            let d_hit_idx = cuda.alloc_i32(1).expect("d_hit_idx");
            d_hit_idx.upload_i32(&cuda, &[5]).expect("up hit idx");
            let mut d_hit_out = cuda.alloc_f32(head_dim).expect("d_hit_out");
            gather_engram_rows_f32(
                &cuda,
                Some(&mut d_hit_out),
                Some(&mut d_cache),
                None,
                Some(&d_hit_idx),
                None,
                1,
                0,
                cache_cap,
                head_dim,
            )
            .expect("hit launch");
            let mut got_hit = vec![0.0f32; head_dim];
            d_hit_out.download(&cuda, &mut got_hit).expect("dl hit");
            for (j, (&a, &b)) in got_hit.iter().zip(&prefetch_row).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "prefetch hit head_dim={head_dim} lane={j}"
                );
            }
            // Discrimination check: slot 5 must differ from slot 1.
            assert!(
                max_diff(&got_hit, &host_cache[head_dim..2 * head_dim]) > 100.0,
                "cache slots did not discriminate"
            );
        }
    }

    #[test]
    fn fused_table_stream_mix_dp4a_matches_unfused_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let hidden = 128usize;
        let streams = 4usize;
        let width = hidden * streams;
        let down_bpr = width / 32;
        let eps = 1e-6f32;

        let mut rng = 0x57ea_1101u64;
        fn next_u64(state: &mut u64) -> u64 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *state
        }
        fn next_f32(state: &mut u64) -> f32 {
            ((next_u64(state) >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0
        }
        let f32_to_bf16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
            (round >> 16) as u16
        };

        let x_init: Vec<f32> = (0..width).map(|_| next_f32(&mut rng)).collect();
        let wb_out: Vec<f32> = (0..hidden).map(|_| next_f32(&mut rng) * 0.3).collect();
        let wb_inj: Vec<f32> = (0..streams).map(|i| 0.5 + 0.25 * i as f32).collect();
        let norm_w: Vec<f32> = (0..width)
            .map(|_| 0.8 + 0.4 * next_f32(&mut rng).abs())
            .collect();

        let d_wb_out = cuda.alloc_from(&wb_out).expect("wb_out");
        let d_wb_inj = cuda.alloc_from(&wb_inj).expect("wb_inj");
        let d_norm_w = cuda.alloc_from(&norm_w).expect("norm_w");

        let formats = [
            TableFormat::Q8,
            TableFormat::Nq4 { group: 32 },
            TableFormat::Tc { bits: 2, group: 64 },
            TableFormat::Tc { bits: 3, group: 64 },
        ];

        for rank in [128usize, 256usize] {
            let up_bpr = rank / 32;
            for fmt in formats {
                let down_groups = width.div_ceil(fmt.group());
                let up_groups = rank.div_ceil(fmt.group());
                let down_q_len = fmt.data_bytes(rank, down_bpr).expect("down_q_len");
                let inj_q_len = fmt.data_bytes(streams, down_bpr).expect("inj_q_len");
                let up_q_len = fmt.data_bytes(width, up_bpr).expect("up_q_len");

                let down_q: Vec<u8> = (0..down_q_len)
                    .map(|_| (next_u64(&mut rng) >> 56) as u8)
                    .collect();
                let inj_q: Vec<u8> = (0..inj_q_len)
                    .map(|_| (next_u64(&mut rng) >> 56) as u8)
                    .collect();
                let up_q: Vec<u8> = (0..up_q_len)
                    .map(|_| (next_u64(&mut rng) >> 56) as u8)
                    .collect();
                let encode_scale = |v: f32| -> u16 {
                    if matches!(fmt, TableFormat::Q8) {
                        let bits = v.to_bits();
                        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                        let mant = bits & 0x007f_ffff;
                        ((exp.clamp(1, 30) as u16) << 10) | ((mant >> 13) as u16)
                    } else {
                        f32_to_bf16(v)
                    }
                };
                let down_s: Vec<u16> = (0..rank * down_groups)
                    .map(|_| encode_scale(0.02 + 0.05 * next_f32(&mut rng).abs()))
                    .collect();
                let inj_s: Vec<u16> = (0..streams * down_groups)
                    .map(|_| encode_scale(0.02 + 0.05 * next_f32(&mut rng).abs()))
                    .collect();
                let up_s: Vec<u16> = (0..width * up_groups)
                    .map(|_| encode_scale(0.02 + 0.05 * next_f32(&mut rng).abs()))
                    .collect();

                let d_down_q = cuda.alloc_u8(down_q.len()).expect("down_q");
                d_down_q.upload_u8(&cuda, &down_q).expect("up");
                let d_inj_q = cuda.alloc_u8(inj_q.len()).expect("inj_q");
                d_inj_q.upload_u8(&cuda, &inj_q).expect("up");
                let d_up_q = cuda.alloc_u8(up_q.len()).expect("up_q");
                d_up_q.upload_u8(&cuda, &up_q).expect("up");
                let alloc_scales = |vals: &[u16]| {
                    let buf = cuda.alloc_f16(vals.len()).expect("scales");
                    buf.upload_u16(&cuda, vals).expect("up scales");
                    buf
                };
                let d_down_s = alloc_scales(&down_s);
                let d_inj_s = alloc_scales(&inj_s);
                let d_up_s = alloc_scales(&up_s);

                // --- Unfused reference ---
                let mut d_ref_state = cuda.alloc_from(&x_init).expect("ref_state");
                stream_write_back(
                    &cuda,
                    &mut d_ref_state,
                    &d_wb_out,
                    &d_wb_inj,
                    hidden,
                    streams,
                )
                .expect("ref wb");
                let mut d_ref_normed = cuda.alloc_f32(width).expect("ref_normed");
                rmsnorm_grouped_rows(
                    &cuda,
                    &mut d_ref_normed,
                    &d_ref_state,
                    &d_norm_w,
                    eps,
                    hidden,
                    streams,
                    1,
                )
                .expect("ref norm");
                let mut d_ref_nxq = cuda.alloc_i8(width).expect("ref_nxq");
                let mut d_ref_nxs = cuda.alloc_f32(down_bpr).expect("ref_nxs");
                if fmt.wants_rht64() {
                    crate::quant_decode_quantize_x_rht64(
                        &cuda,
                        &mut d_ref_nxq,
                        &mut d_ref_nxs,
                        &d_ref_normed,
                        width,
                        down_bpr,
                    )
                    .expect("ref rht64");
                } else {
                    crate::quant_decode_quantize_x(
                        &cuda,
                        &mut d_ref_nxq,
                        &mut d_ref_nxs,
                        &d_ref_normed,
                        width,
                        down_bpr,
                    )
                    .expect("ref qx");
                }
                let mut d_ref_low_raw = cuda.alloc_f32(rank).expect("ref_low_raw");
                let mut d_ref_inj_raw = cuda.alloc_f32(streams).expect("ref_inj_raw");
                {
                    let mut segs = [
                        crate::QuantTableSegment {
                            q: &d_down_q,
                            scales: &d_down_s,
                            y: &mut d_ref_low_raw,
                            rows: rank,
                            format: fmt,
                        },
                        crate::QuantTableSegment {
                            q: &d_inj_q,
                            scales: &d_inj_s,
                            y: &mut d_ref_inj_raw,
                            rows: streams,
                            format: fmt,
                        },
                    ];
                    crate::quant_decode_table_dp4a_multi(
                        &cuda, &mut segs, &d_ref_nxq, &d_ref_nxs, width, down_bpr,
                    )
                    .expect("ref down+inj");
                }
                let mut ref_low = vec![0.0f32; rank];
                let mut ref_inj = vec![0.0f32; streams];
                d_ref_low_raw.download(&cuda, &mut ref_low).expect("dl");
                d_ref_inj_raw.download(&cuda, &mut ref_inj).expect("dl");
                let inv_s = 1.0f32 / streams as f32;
                for v in &mut ref_low {
                    let s = *v * inv_s;
                    *v = s / (1.0 + (-s).exp());
                }
                for v in &mut ref_inj {
                    let s = *v * inv_s;
                    *v = 2.0 / (1.0 + (-s).exp());
                }
                let d_ref_low = cuda.alloc_from(&ref_low).expect("d_ref_low");
                let mut d_ref_lxq = cuda.alloc_i8(rank).expect("ref_lxq");
                let mut d_ref_lxs = cuda.alloc_f32(up_bpr).expect("ref_lxs");
                if fmt.wants_rht64() {
                    crate::quant_decode_quantize_x_rht64(
                        &cuda,
                        &mut d_ref_lxq,
                        &mut d_ref_lxs,
                        &d_ref_low,
                        rank,
                        up_bpr,
                    )
                    .expect("ref low rht64");
                } else {
                    crate::quant_decode_quantize_x(
                        &cuda,
                        &mut d_ref_lxq,
                        &mut d_ref_lxs,
                        &d_ref_low,
                        rank,
                        up_bpr,
                    )
                    .expect("ref low qx");
                }
                let mut d_ref_up = cuda.alloc_f32(width).expect("ref_up");
                {
                    let mut segs = [crate::QuantTableSegment {
                        q: &d_up_q,
                        scales: &d_up_s,
                        y: &mut d_ref_up,
                        rows: width,
                        format: fmt,
                    }];
                    crate::quant_decode_table_dp4a_multi(
                        &cuda, &mut segs, &d_ref_lxq, &d_ref_lxs, rank, up_bpr,
                    )
                    .expect("ref up");
                }
                let mut d_ref_mixed = cuda.alloc_f32(hidden).expect("ref_mixed");
                stream_mix_reduce_rows(
                    &cuda,
                    &mut d_ref_mixed,
                    &d_ref_up,
                    &d_ref_normed,
                    hidden,
                    streams,
                    1,
                )
                .expect("ref reduce");
                let mut ref_mixed = vec![0.0f32; hidden];
                d_ref_mixed.download(&cuda, &mut ref_mixed).expect("dl");

                // --- Fused path ---
                let mut d_fus_state = cuda.alloc_from(&x_init).expect("fus_state");
                let mut d_fus_normed = cuda.alloc_f32(width).expect("fus_normed");
                let mut d_fus_nxq = cuda.alloc_i8(width).expect("fus_nxq");
                let mut d_fus_nxs = cuda.alloc_f32(down_bpr).expect("fus_nxs");
                if fmt.wants_rht64() {
                    stream_rmsnorm_grouped_rows_quant_rht64(
                        &cuda,
                        &mut d_fus_normed,
                        &mut d_fus_state,
                        Some((&d_wb_out, &d_wb_inj)),
                        &d_norm_w,
                        eps,
                        hidden,
                        streams,
                        1,
                        QuantTarget {
                            xq: &mut d_fus_nxq,
                            xs: &mut d_fus_nxs,
                            cols: width,
                        },
                    )
                    .expect("fus rht64 norm");
                } else {
                    stream_write_back_rmsnorm_grouped_rows_quant(
                        &cuda,
                        &mut d_fus_normed,
                        &mut d_fus_state,
                        &d_wb_out,
                        &d_wb_inj,
                        &d_norm_w,
                        eps,
                        hidden,
                        streams,
                        1,
                        Some(QuantTarget {
                            xq: &mut d_fus_nxq,
                            xs: &mut d_fus_nxs,
                            cols: width,
                        }),
                    )
                    .expect("fus norm");
                }
                let mut d_fus_low = cuda.alloc_f32(rank).expect("fus_low");
                let mut d_fus_inj = cuda.alloc_f32(streams).expect("fus_inj");
                stream_mix_down_inject_table_dp4a(
                    &cuda,
                    &mut d_fus_low,
                    Some((&d_inj_q, &d_inj_s, &mut d_fus_inj)),
                    &d_down_q,
                    &d_down_s,
                    fmt,
                    &d_fus_nxq,
                    &d_fus_nxs,
                    rank,
                    hidden,
                    streams,
                    down_bpr,
                )
                .expect("fus down+inj");
                let mut d_fus_mixed = cuda.alloc_f32(hidden).expect("fus_mixed");
                let mut d_fus_mxq = cuda.alloc_i8(hidden).expect("fus_mxq");
                let mut d_fus_mxs = cuda.alloc_f32(hidden / 32).expect("fus_mxs");
                stream_mix_up_reduce_quant_table_dp4a(
                    &cuda,
                    &mut d_fus_mixed,
                    &d_fus_low,
                    &d_fus_normed,
                    &d_up_q,
                    &d_up_s,
                    fmt,
                    hidden,
                    rank,
                    up_bpr,
                    streams,
                    Some(QuantTarget {
                        xq: &mut d_fus_mxq,
                        xs: &mut d_fus_mxs,
                        cols: hidden,
                    }),
                    false,
                )
                .expect("fus up+reduce+quant");

                let mut got_low = vec![0.0f32; rank];
                let mut got_inj = vec![0.0f32; streams];
                let mut got_mixed = vec![0.0f32; hidden];
                d_fus_low.download(&cuda, &mut got_low).expect("dl");
                d_fus_inj.download(&cuda, &mut got_inj).expect("dl");
                d_fus_mixed.download(&cuda, &mut got_mixed).expect("dl");

                let low_err = max_diff(&got_low, &ref_low);
                let inj_err = max_diff(&got_inj, &ref_inj);
                let mix_err = max_diff(&got_mixed, &ref_mixed);
                // Wrong-input discrimination: negated mixed output must differ materially.
                let neg_ref: Vec<f32> = ref_mixed.iter().map(|v| -v).collect();
                let wrong_err = max_diff(&got_mixed, &neg_ref);
                assert!(
                    low_err < 2e-3 && inj_err < 2e-3 && mix_err < 2e-3,
                    "fused table stream mix {fmt:?}: low={low_err} inj={inj_err} mix={mix_err} (wrong={wrong_err})"
                );
                assert!(
                    wrong_err > 0.1,
                    "fused table stream mix {fmt:?} (rank={rank}) failed discrimination: wrong={wrong_err}"
                );
            }
        }
    }

    #[test]
    fn stream_mix_activation_rows_quant_multi_row_matches_unfused() {
        let _guard = mantle_testkit::gpu_lock();
        let cuda = Cuda::new().expect("cuda");
        let n_rows = 4usize;
        let rank = 64usize;
        let streams = 4usize;
        let total = n_rows * rank;
        let blocks = total / 32;
        let input: Vec<f32> = (0..total)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.12)
            .collect();

        let mut d_ref = cuda.alloc_f32(total).expect("alloc ref");
        d_ref.upload(&cuda, &input).expect("upload ref");
        stream_mix_activation_rows(&cuda, &mut d_ref, rank, streams, n_rows)
            .expect("unfused activation");
        let mut ref_xq = cuda.alloc_i8(total).expect("ref_xq");
        let mut ref_xs = cuda.alloc_f32(blocks).expect("ref_xs");
        crate::quant_decode_quantize_x_batch(
            &cuda,
            &mut ref_xq,
            &mut ref_xs,
            &d_ref,
            n_rows,
            rank,
            rank / 32,
        )
        .expect("unfused quant");

        let mut d_fus = cuda.alloc_f32(total).expect("alloc fus");
        d_fus.upload(&cuda, &input).expect("upload fus");
        let mut fus_xq = cuda.alloc_i8(total).expect("fus_xq");
        let mut fus_xs = cuda.alloc_f32(blocks).expect("fus_xs");
        stream_mix_activation_rows_quant(
            &cuda,
            &mut d_fus,
            rank,
            streams,
            n_rows,
            Some(QuantTarget {
                xq: &mut fus_xq,
                xs: &mut fus_xs,
                cols: total,
            }),
        )
        .expect("fused multi-row activation+quant");

        let mut got_down = vec![0.0f32; total];
        let mut exp_down = vec![0.0f32; total];
        let mut got_xq = vec![0i8; total];
        let mut exp_xq = vec![0i8; total];
        let mut got_xs = vec![0.0f32; blocks];
        let mut exp_xs = vec![0.0f32; blocks];
        d_fus.download(&cuda, &mut got_down).expect("dl fus");
        d_ref.download(&cuda, &mut exp_down).expect("dl ref");
        fus_xq.download_i8(&cuda, &mut got_xq).expect("dl xq");
        ref_xq.download_i8(&cuda, &mut exp_xq).expect("dl ref_xq");
        fus_xs.download(&cuda, &mut got_xs).expect("dl xs");
        ref_xs.download(&cuda, &mut exp_xs).expect("dl ref_xs");

        assert_eq!(
            got_down, exp_down,
            "down f32 outputs must match bit-for-bit"
        );
        assert_eq!(
            got_xq, exp_xq,
            "quantized int8 blocks must match bit-for-bit"
        );
        assert_eq!(
            got_xs, exp_xs,
            "quantized block scales must match bit-for-bit"
        );
        // Discrimination: row 0 and row 1 must not be identical.
        assert_ne!(got_xq[..rank], got_xq[rank..2 * rank]);

        // Unaligned rank with n_rows > 1 must still be rejected.
        let mut d_bad = cuda.alloc_f32(n_rows * 48).expect("bad down");
        let mut bad_xq = cuda.alloc_i8(n_rows * 48).expect("bad xq");
        let mut bad_xs = cuda.alloc_f32(n_rows * 2).expect("bad xs");
        assert!(
            stream_mix_activation_rows_quant(
                &cuda,
                &mut d_bad,
                48,
                streams,
                n_rows,
                Some(QuantTarget {
                    xq: &mut bad_xq,
                    xs: &mut bad_xs,
                    cols: n_rows * 48,
                }),
            )
            .is_err()
        );
    }
}
