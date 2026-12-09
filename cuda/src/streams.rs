//! Safe wrappers for hyper-connection residual stream and n-gram PLE kernels.

use crate::ffi;
use crate::fused::{QuantTarget, quant_target_ptrs};
use crate::{Cuda, CudaError, DeviceBuffer, check, dim};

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
    if quant.is_some() && (n_rows != 1 || (streams > 1 && !hidden.is_multiple_of(32))) {
        return Err(CudaError::invalid(
            op,
            format!(
                "quant requires n_rows == 1 and hidden % 32 == 0 when streams > 1 (got n_rows={n_rows}, hidden={hidden}, streams={streams})"
            ),
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(op, quant, Some(width))?;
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
    const OP: &str = "mantleCudaRMSNormGroupedQuantF32";
    let (hidden_c, streams_c, rows_c, xq_ptr, xs_ptr) =
        check_rmsnorm_grouped_args(OP, out, x, weight, hidden, streams, n_rows, quant)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: `x` and `out` cover `n_rows * width`, `weight` covers `width`, and any quant target covers `width`.
    check(
        unsafe {
            ffi::mantleCudaRMSNormGroupedQuantF32(
                out_ptr,
                x_ptr,
                weight_ptr,
                xq_ptr,
                xs_ptr,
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
    const OP: &str = "mantleCudaStreamWriteBackRmsNormGroupedQuantF32";
    let (hidden_c, streams_c, rows_c, xq_ptr, xs_ptr) =
        check_rmsnorm_grouped_args(OP, out, x, weight, hidden, streams, n_rows, quant)?;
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
            ffi::mantleCudaStreamWriteBackRmsNormGroupedQuantF32(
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
    if quant.is_some() && n_rows != 1 {
        return Err(CudaError::invalid(OP, "quantization requires n_rows == 1"));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(rank))?;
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
    const OP: &str = "mantleCudaStreamInjectWeightsF32";
    let total = n_rows
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * streams overflows"))?;
    logits.require_len(total, OP)?;
    let streams_c = dim(OP, "streams", streams)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let ptr = logits.f32_ptr(OP)?;
    // SAFETY: `logits` covers `n_rows * streams` f32 elements on a live stream.
    check(
        unsafe { ffi::mantleCudaStreamInjectWeightsF32(ptr, streams_c, rows_c, cuda.stream) },
        OP,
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
        let hidden = 128usize;
        let streams = 4usize;
        let width = hidden * streams;
        let rank = 64usize;
        let down_bpr = width / 32;
        let up_bpr = rank / 32;

        let x_init: Vec<f32> = (0..width)
            .map(|i| (((i * 19 + 3) % 47) as f32 - 23.0) * 0.04)
            .collect();
        let wb_out: Vec<f32> = (0..hidden)
            .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let wb_inj: Vec<f32> = vec![0.4, -0.7, 1.1, 0.25];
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
