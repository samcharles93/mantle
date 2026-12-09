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
    let width = hidden
        .checked_mul(streams)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * streams overflows"))?;
    let total = width
        .checked_mul(n_rows)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * width overflows"))?;
    out.require_len(total, OP)?;
    x.require_len(total, OP)?;
    weight.require_len(width, OP)?;
    if quant.is_some() && (n_rows != 1 || (streams > 1 && !hidden.is_multiple_of(32))) {
        return Err(CudaError::invalid(
            OP,
            format!(
                "quant requires n_rows == 1 and hidden % 32 == 0 when streams > 1 (got n_rows={n_rows}, hidden={hidden}, streams={streams})"
            ),
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(width))?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let streams_c = dim(OP, "streams", streams)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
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
}
