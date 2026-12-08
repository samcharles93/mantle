//! Safe wrappers for hyper-connection residual stream and n-gram PLE kernels.

use crate::ffi;
use crate::{Cuda, CudaError, DeviceBuffer, check, dim};

pub fn repeat_streams(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    hidden: usize,
    streams: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRepeatStreamsF32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    src.require_len(hidden, OP)?;
    dst.require_len(width, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: `src` covers `hidden`, `dst` covers `hidden * streams`, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaRepeatStreamsF32(dst_ptr, src_ptr, hidden_c, streams_c, cuda.stream)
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
    const OP: &str = "mantleCudaRMSNormGroupedF32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    out.require_len(width, OP)?;
    x.require_len(width, OP)?;
    weight.require_len(width, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    // SAFETY: all buffers cover `hidden * streams` f32 elements on a live stream.
    check(
        unsafe {
            ffi::mantleCudaRMSNormGroupedF32(
                out_ptr,
                x_ptr,
                weight_ptr,
                eps,
                hidden_c,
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
    const OP: &str = "mantleCudaStreamMixActivationF32";
    down.require_len(rank, OP)?;
    let rank_c = dim(OP, "rank", rank)?;
    let streams_c = dim(OP, "streams", streams)?;
    let down_ptr = down.f32_ptr(OP)?;
    // SAFETY: `down` covers `rank` f32 elements on a live stream.
    check(
        unsafe { ffi::mantleCudaStreamMixActivationF32(down_ptr, rank_c, streams_c, cuda.stream) },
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
    const OP: &str = "mantleCudaStreamMixReduceF32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    mixed.require_len(hidden, OP)?;
    up.require_len(width, OP)?;
    normed.require_len(width, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let mixed_ptr = mixed.f32_ptr(OP)?;
    let up_ptr = up.f32_const(OP)?;
    let normed_ptr = normed.f32_const(OP)?;
    // SAFETY: `mixed` covers `hidden`, `up` and `normed` cover `hidden * streams`.
    check(
        unsafe {
            ffi::mantleCudaStreamMixReduceF32(
                mixed_ptr,
                up_ptr,
                normed_ptr,
                hidden_c,
                streams_c,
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
    const OP: &str = "mantleCudaStreamInjectWeightsF32";
    logits.require_len(streams, OP)?;
    let streams_c = dim(OP, "streams", streams)?;
    let ptr = logits.f32_ptr(OP)?;
    // SAFETY: `logits` covers `streams` f32 elements on a live stream.
    check(
        unsafe { ffi::mantleCudaStreamInjectWeightsF32(ptr, streams_c, cuda.stream) },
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
    const OP: &str = "mantleCudaStreamWriteBackF32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    state.require_len(width, OP)?;
    out.require_len(hidden, OP)?;
    inject.require_len(streams, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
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
    const OP: &str = "mantleCudaNgramGateValueF32";
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    gated.require_len(width, OP)?;
    key_normed.require_len(width, OP)?;
    query_normed.require_len(width, OP)?;
    value.require_len(hidden, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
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
    const OP: &str = "mantleCudaCausalConvDilatedStepF32";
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
    input.require_len(channels, OP)?;
    weight.require_len(weight_elems, OP)?;
    state.require_len(state_elems, OP)?;
    out.require_len(channels, OP)?;
    let channels_c = dim(OP, "channels", channels)?;
    let klen_c = dim(OP, "klen", klen)?;
    let dilation_c = dim(OP, "dilation", dilation)?;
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
    let width_c = dim(OP, "width", width)?;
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
                width_c,
                cuda.stream,
            )
        },
        OP,
    )
}
