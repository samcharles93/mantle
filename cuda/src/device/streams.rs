//! Hyper-connection residual streams and n-gram PLE blocks on CUDA.

use std::collections::HashMap;

use mantle_engine::runtime::{HeadInput, Instance, NgramEmbedding, Residual, StreamMixer};

use super::{
    Blas, Cuda, DeviceBuffer, DeviceError, DeviceFfn, DeviceLayer, Int8Decode, PhaseScope,
    Resident, Scratch, WeightCache, check_weight_shape, host_embedding_row, matvec_selected,
    require_device_embedding, require_device_weight, run_attention, run_delta_net, run_ffn,
    run_shortconv, shape, unsupported, upload_values, upload_weight,
};
use crate::nvtx::{self, nvtx_range};
use crate::profile::{Op, span};
use crate::{
    CudaError, causal_conv_dilated_step, logit_softcap, ngram_gate_value, ngram_residual_silu_add,
    repeat_streams, rmsnorm_grouped, scale_f32_in_place, stream_inject_weights,
    stream_mix_activation, stream_mix_reduce, stream_write_back,
};

/// Device hyper-connection mixer over `streams` parallel residual copies.
pub(super) struct DeviceStreamMixer {
    pub(super) streams: usize,
    pub(super) rank: usize,
    pub(super) norm: DeviceBuffer,
    pub(super) down: Resident,
    pub(super) up: Resident,
    pub(super) inject: Option<Resident>,
}

impl DeviceStreamMixer {
    pub(super) fn aux_byte_len(&self) -> usize {
        self.norm.byte_len()
    }
}

/// How a layer reads and writes the residual stream(s).
pub(super) enum DeviceResidual {
    Single {
        attn_norm: DeviceBuffer,
        ffn_norm: DeviceBuffer,
    },
    Streams {
        attn: Box<DeviceStreamMixer>,
        ffn: Box<DeviceStreamMixer>,
    },
}

/// What the output head reads after the final decoder layer.
pub(super) enum DeviceHeadInput {
    Norm(DeviceBuffer),
    Streams(Box<DeviceStreamMixer>),
}

impl DeviceHeadInput {
    pub(super) fn norm(&self) -> Option<&DeviceBuffer> {
        match self {
            Self::Norm(norm) => Some(norm),
            Self::Streams(_) => None,
        }
    }

    pub(super) fn streams(&self) -> Option<&DeviceStreamMixer> {
        match self {
            Self::Norm(_) => None,
            Self::Streams(mixer) => Some(mixer),
        }
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        match self {
            Self::Norm(norm) => norm.byte_len(),
            Self::Streams(mixer) => mixer.aux_byte_len(),
        }
    }
}

/// Device-side n-gram PLE block. The sharded embedding table stays mapped on
/// storage/host; per-token row hashes and gathers run on the host, while the
/// projections, grouped norms, gate and dilated conv run on the device.
pub(super) struct DeviceNgramEmbedding {
    pub(super) inner: NgramEmbedding,
    pub(super) row_ids: Vec<i64>,
    pub(super) host_rows: Vec<f32>,
    pub(super) key_proj: Resident,
    pub(super) value_proj: Resident,
    pub(super) norm_key: DeviceBuffer,
    pub(super) norm_query: DeviceBuffer,
    pub(super) norm_conv: DeviceBuffer,
    pub(super) conv_kernel: DeviceBuffer,
    pub(super) conv_state: DeviceBuffer,
    pub(super) conv_klen: usize,
    pub(super) conv_dilation: usize,
    pub(super) streams: usize,
}

impl DeviceNgramEmbedding {
    pub(super) fn aux_byte_len(&self) -> usize {
        self.norm_key.byte_len()
            + self.norm_query.byte_len()
            + self.norm_conv.byte_len()
            + self.conv_kernel.byte_len()
            + self.conv_state.byte_len()
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.inner.history.fill(self.inner.eos_token);
        scale_f32_in_place(cuda, &mut self.conv_state, 0.0)?;
        Ok(())
    }
}

/// Device scratch buffers for stream models and optional n-gram PLE blocks.
pub(super) struct StreamScratch {
    pub(super) state: DeviceBuffer,
    pub(super) normed: DeviceBuffer,
    pub(super) low: DeviceBuffer,
    pub(super) up: DeviceBuffer,
    pub(super) inject: DeviceBuffer,
    pub(super) ngram_rows: Option<DeviceBuffer>,
    pub(super) ngram_key: Option<DeviceBuffer>,
    pub(super) ngram_key_normed: Option<DeviceBuffer>,
    pub(super) ngram_value: Option<DeviceBuffer>,
    pub(super) ngram_gated: Option<DeviceBuffer>,
    pub(super) ngram_normed: Option<DeviceBuffer>,
    pub(super) ngram_conv: Option<DeviceBuffer>,
}

impl StreamScratch {
    pub(super) fn new(
        cuda: &Cuda,
        hidden: usize,
        streams: usize,
        max_rank: usize,
        max_ngram_embed: usize,
    ) -> Result<Self, CudaError> {
        let width = streams * hidden;
        let (
            ngram_rows,
            ngram_key,
            ngram_key_normed,
            ngram_value,
            ngram_gated,
            ngram_normed,
            ngram_conv,
        ) = if max_ngram_embed > 0 {
            (
                Some(cuda.alloc_f32(max_ngram_embed)?),
                Some(cuda.alloc_f32(width)?),
                Some(cuda.alloc_f32(width)?),
                Some(cuda.alloc_f32(hidden)?),
                Some(cuda.alloc_f32(width)?),
                Some(cuda.alloc_f32(width)?),
                Some(cuda.alloc_f32(width)?),
            )
        } else {
            (None, None, None, None, None, None, None)
        };
        Ok(Self {
            state: cuda.alloc_f32(width)?,
            normed: cuda.alloc_f32(width)?,
            low: cuda.alloc_f32(max_rank)?,
            up: cuda.alloc_f32(width)?,
            inject: cuda.alloc_f32(streams)?,
            ngram_rows,
            ngram_key,
            ngram_key_normed,
            ngram_value,
            ngram_gated,
            ngram_normed,
            ngram_conv,
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        [
            Some(&self.state),
            Some(&self.normed),
            Some(&self.low),
            Some(&self.up),
            Some(&self.inject),
            self.ngram_rows.as_ref(),
            self.ngram_key.as_ref(),
            self.ngram_key_normed.as_ref(),
            self.ngram_value.as_ref(),
            self.ngram_gated.as_ref(),
            self.ngram_normed.as_ref(),
            self.ngram_conv.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(DeviceBuffer::byte_len)
        .sum()
    }

    pub(super) fn planned_f32_elems(
        hidden: usize,
        streams: usize,
        max_rank: usize,
        max_ngram_embed: usize,
    ) -> usize {
        if streams == 0 {
            return 0;
        }
        let width = streams * hidden;
        let base = 3 * width + max_rank + streams;
        let ngram = if max_ngram_embed > 0 {
            max_ngram_embed + 5 * width + hidden
        } else {
            0
        };
        base + ngram
    }
}

fn validate_mixer(
    mixer: &StreamMixer,
    streams: usize,
    hidden: usize,
    expect_inject: bool,
    what: &str,
) -> Result<(), DeviceError> {
    if mixer.streams != streams {
        return Err(shape(
            what,
            format!("mixer has {} streams, expected {streams}", mixer.streams),
        ));
    }
    let width = streams * hidden;
    let rank = mixer.down.rows();
    if rank == 0 {
        return Err(shape(what, "stream mixer low-rank width is zero"));
    }
    if mixer.norm.len() != width {
        return Err(shape(&mixer.norm.name, "stream norm width mismatch"));
    }
    check_weight_shape(&mixer.down, width, rank, "stream down")?;
    check_weight_shape(&mixer.up, rank, width, "stream up")?;
    require_device_weight(&mixer.down, &format!("{what} stream down"))?;
    require_device_weight(&mixer.up, &format!("{what} stream up"))?;
    match (&mixer.inject, expect_inject) {
        (Some(weight), true) => {
            check_weight_shape(weight, width, streams, "stream inject")?;
            require_device_weight(weight, &format!("{what} stream inject"))?;
        }
        (None, false) => {}
        (Some(_), false) => {
            return Err(shape(what, "head stream mixer cannot carry inject weights"));
        }
        (None, true) => {
            return Err(shape(
                what,
                "sublayer stream mixer is missing inject weights",
            ));
        }
    }
    Ok(())
}

fn validate_ngram(
    block: &NgramEmbedding,
    streams: usize,
    hidden: usize,
    what: &str,
) -> Result<(), DeviceError> {
    let width = streams * hidden;
    if block.ngram_size < 2 || block.heads_per_ngram == 0 || block.head_dim == 0 {
        return Err(shape(what, "invalid n-gram dimensions"));
    }
    let heads = (block.ngram_size - 1) * block.heads_per_ngram;
    let embed = heads * block.head_dim;
    if block.head_sizes.len() != heads
        || block.head_offsets.len() != heads
        || block.multipliers.len() != block.ngram_size
        || block.history.len() + 1 != block.ngram_size
        || block.shards.is_empty()
        || block.shard_rows == 0
    {
        return Err(shape(what, "n-gram hash metadata mismatch"));
    }
    for shard in &block.shards {
        require_device_embedding(shard)?;
        if shard.cols() != block.head_dim {
            return Err(shape(
                shard.name(),
                "n-gram shard width differs from head_dim",
            ));
        }
    }
    check_weight_shape(&block.key_proj, embed, width, "ngram key_proj")?;
    check_weight_shape(&block.value_proj, embed, hidden, "ngram value_proj")?;
    require_device_weight(&block.key_proj, &format!("{what} ngram key_proj"))?;
    require_device_weight(&block.value_proj, &format!("{what} ngram value_proj"))?;
    for (norm, label) in [
        (&block.norm_key, "ngram norm_key"),
        (&block.norm_query, "ngram norm_query"),
        (&block.norm_conv, "ngram norm_conv"),
    ] {
        if norm.len() != width {
            return Err(shape(&norm.name, format!("{label} width mismatch")));
        }
    }
    if block.conv.rows != width || block.conv.cols == 0 || block.conv_dilation == 0 {
        return Err(shape(what, "n-gram conv taps disagree with stream width"));
    }
    let want_state = (block.conv.cols - 1)
        .checked_mul(block.conv_dilation)
        .and_then(|t| t.checked_mul(width))
        .ok_or_else(|| shape(what, "n-gram conv state size overflows"))?;
    if block.conv_state.len() != want_state {
        return Err(shape(what, "n-gram conv state length mismatch"));
    }
    Ok(())
}

pub(super) fn validate_streams(instance: &Instance) -> Result<(), DeviceError> {
    let hidden = instance.config.embedding_length;
    let HeadInput::Streams(head) = &instance.head_input else {
        for (index, layer) in instance.layers.iter().enumerate() {
            if matches!(layer.residual, Residual::Streams { .. }) {
                return Err(unsupported(format!(
                    "layer {index}: stream layer in single-stream model"
                )));
            }
            if layer.ngram_embed.is_some() {
                return Err(unsupported(format!(
                    "layer {index}: n-gram PLE block in single-stream model"
                )));
            }
        }
        return Ok(());
    };
    let streams = head.streams;
    if streams < 2 {
        return Err(unsupported("stream model requires two or more streams"));
    }
    validate_mixer(head, streams, hidden, false, "head mixer")?;
    for (index, layer) in instance.layers.iter().enumerate() {
        let what = format!("layer {index}");
        let Residual::Streams { attn, ffn } = &layer.residual else {
            return Err(unsupported(format!(
                "layer {index}: single-stream layer in stream model"
            )));
        };
        validate_mixer(attn, streams, hidden, true, &format!("{what} attn"))?;
        validate_mixer(ffn, streams, hidden, true, &format!("{what} ffn"))?;
        if layer.post_attn_norm.is_some()
            || layer.post_ffn_norm.is_some()
            || layer.gemma4_ple.is_some()
            || layer.mamba.is_some()
            || layer.round_activations_bf16
            || (layer.layer_scale != 0.0 && layer.layer_scale != 1.0)
        {
            return Err(unsupported(format!(
                "layer {index}: post norms, layer scales and Mamba are unsupported with streams"
            )));
        }
        if let Some(block) = &layer.ngram_embed {
            validate_ngram(block, streams, hidden, &what)?;
        }
    }
    Ok(())
}

pub(super) fn stream_dims(instance: &Instance) -> (usize, usize, usize) {
    let HeadInput::Streams(head) = &instance.head_input else {
        return (0, 0, 0);
    };
    let mut max_rank = head.down.rows();
    let mut max_ngram_embed = 0usize;
    for layer in &instance.layers {
        if let Residual::Streams { attn, ffn } = &layer.residual {
            max_rank = max_rank.max(attn.down.rows()).max(ffn.down.rows());
        }
        if let Some(block) = &layer.ngram_embed {
            let heads = (block.ngram_size - 1) * block.heads_per_ngram;
            max_ngram_embed = max_ngram_embed.max(heads * block.head_dim);
        }
    }
    (head.streams, max_rank, max_ngram_embed)
}

pub(super) fn account_mixer_weights(
    mixer: &StreamMixer,
    seen: &mut HashMap<(usize, usize, u8), usize>,
    total: &mut usize,
) -> Result<(), DeviceError> {
    super::account_weight(&mixer.down, seen, total)?;
    super::account_weight(&mixer.up, seen, total)?;
    if let Some(inject) = &mixer.inject {
        super::account_weight(inject, seen, total)?;
    }
    Ok(())
}

pub(super) fn account_ngram_weights(
    block: &NgramEmbedding,
    seen: &mut HashMap<(usize, usize, u8), usize>,
    total: &mut usize,
) -> Result<(), DeviceError> {
    // Shards remain mapped on storage/host and are never uploaded.
    super::account_weight(&block.key_proj, seen, total)?;
    super::account_weight(&block.value_proj, seen, total)?;
    Ok(())
}

pub(super) fn planned_stream_aux_bytes(instance: &Instance) -> Result<(usize, usize), DeviceError> {
    let mut bytes = 0usize;
    let mut count = 0usize;
    let mut add = |elems: usize| -> Result<(), DeviceError> {
        bytes = bytes
            .checked_add(
                elems
                    .checked_mul(4)
                    .ok_or_else(|| shape("residency", "stream aux size overflows usize"))?,
            )
            .ok_or_else(|| shape("residency", "stream aux size overflows usize"))?;
        count += 1;
        Ok(())
    };
    if let HeadInput::Streams(head) = &instance.head_input {
        add(head.norm.len())?;
    }
    for layer in &instance.layers {
        if let Residual::Streams { attn, ffn } = &layer.residual {
            add(attn.norm.len())?;
            add(ffn.norm.len())?;
        }
        if let Some(block) = &layer.ngram_embed {
            add(block.norm_key.len())?;
            add(block.norm_query.len())?;
            add(block.norm_conv.len())?;
            add(block.conv.data.len())?;
            add(block.conv_state.len().max(1))?;
        }
    }
    Ok((bytes, count))
}

pub(super) fn upload_mixer(
    cuda: &Cuda,
    mixer: &StreamMixer,
    cache: &mut WeightCache,
) -> Result<DeviceStreamMixer, DeviceError> {
    let inject = match &mixer.inject {
        Some(w) => Some(upload_weight(cuda, w, cache)?),
        None => None,
    };
    Ok(DeviceStreamMixer {
        streams: mixer.streams,
        rank: mixer.down.rows(),
        norm: upload_values(cuda, &mixer.norm)?,
        down: upload_weight(cuda, &mixer.down, cache)?,
        up: upload_weight(cuda, &mixer.up, cache)?,
        inject,
    })
}

pub(super) fn upload_ngram(
    cuda: &Cuda,
    block: &NgramEmbedding,
    streams: usize,
    cache: &mut WeightCache,
) -> Result<DeviceNgramEmbedding, DeviceError> {
    let heads = (block.ngram_size - 1) * block.heads_per_ngram;
    let embed_width = heads * block.head_dim;
    let conv_state = if block.conv_state.is_empty() {
        cuda.alloc_from(&[0.0])?
    } else {
        cuda.alloc_from(&block.conv_state)?
    };
    Ok(DeviceNgramEmbedding {
        row_ids: Vec::with_capacity(heads),
        host_rows: vec![0.0; embed_width],
        key_proj: upload_weight(cuda, &block.key_proj, cache)?,
        value_proj: upload_weight(cuda, &block.value_proj, cache)?,
        norm_key: upload_values(cuda, &block.norm_key)?,
        norm_query: upload_values(cuda, &block.norm_query)?,
        norm_conv: upload_values(cuda, &block.norm_conv)?,
        conv_kernel: super::upload_conv_kernel(cuda, &block.conv)?,
        conv_state,
        conv_klen: block.conv.cols,
        conv_dilation: block.conv_dilation,
        streams,
        inner: block.clone(),
    })
}

#[allow(clippy::too_many_arguments)]
fn mix_read(
    cuda: &Cuda,
    blas: &Blas,
    mixer: &DeviceStreamMixer,
    ss: &mut StreamScratch,
    out: &mut DeviceBuffer,
    hidden: usize,
    eps: f32,
    mode: Int8Decode,
    bf16_act: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let streams = mixer.streams;
    rmsnorm_grouped(
        cuda,
        &mut ss.normed,
        &ss.state,
        &mixer.norm,
        eps,
        hidden,
        streams,
    )?;
    matvec_selected(
        cuda,
        blas,
        mode,
        &mixer.down,
        &mut ss.low,
        &ss.normed,
        bf16_act,
        x_quant,
        x_scale,
    )?;
    stream_mix_activation(cuda, &mut ss.low, mixer.rank, streams)?;
    matvec_selected(
        cuda, blas, mode, &mixer.up, &mut ss.up, &ss.low, bf16_act, x_quant, x_scale,
    )?;
    stream_mix_reduce(cuda, out, &ss.up, &ss.normed, hidden, streams)?;
    if let Some(inject_w) = &mixer.inject {
        matvec_selected(
            cuda,
            blas,
            mode,
            inject_w,
            &mut ss.inject,
            &ss.normed,
            bf16_act,
            x_quant,
            x_scale,
        )?;
        stream_inject_weights(cuda, &mut ss.inject, streams)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_ngram_embed(
    cuda: &Cuda,
    blas: &Blas,
    ngram: &mut DeviceNgramEmbedding,
    ss: &mut StreamScratch,
    token: u32,
    hidden: usize,
    eps: f32,
    mode: Int8Decode,
    bf16_act: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let streams = ngram.streams;
    let width = streams * hidden;
    let head_dim = ngram.inner.head_dim;
    let shard_rows = ngram.inner.shard_rows;
    ngram.inner.hash_rows(i64::from(token), &mut ngram.row_ids);
    let mut row_scratch = Vec::with_capacity(head_dim);
    for (head, &row) in ngram.row_ids.iter().enumerate() {
        let row = usize::try_from(row).map_err(|_| shape("ngram", "negative row"))?;
        let shard = ngram
            .inner
            .shards
            .get(row / shard_rows)
            .ok_or_else(|| shape("ngram", format!("row {row} is past the table")))?;
        host_embedding_row(shard, (row % shard_rows) as u32, &mut row_scratch)?;
        let dst = &mut ngram.host_rows[head * head_dim..(head + 1) * head_dim];
        dst.copy_from_slice(&row_scratch);
    }

    let (
        Some(ngram_rows),
        Some(ngram_key),
        Some(ngram_key_normed),
        Some(ngram_value),
        Some(ngram_gated),
        Some(ngram_normed),
        Some(ngram_conv),
    ) = (
        &mut ss.ngram_rows,
        &mut ss.ngram_key,
        &mut ss.ngram_key_normed,
        &mut ss.ngram_value,
        &mut ss.ngram_gated,
        &mut ss.ngram_normed,
        &mut ss.ngram_conv,
    )
    else {
        return Err(shape("ngram", "missing n-gram device scratch"));
    };

    ngram_rows.upload_f32_at(cuda, 0, &ngram.host_rows)?;
    matvec_selected(
        cuda,
        blas,
        mode,
        &ngram.key_proj,
        ngram_key,
        ngram_rows,
        bf16_act,
        x_quant,
        x_scale,
    )?;
    matvec_selected(
        cuda,
        blas,
        mode,
        &ngram.value_proj,
        ngram_value,
        ngram_rows,
        bf16_act,
        x_quant,
        x_scale,
    )?;
    rmsnorm_grouped(
        cuda,
        ngram_key_normed,
        ngram_key,
        &ngram.norm_key,
        eps,
        hidden,
        streams,
    )?;
    rmsnorm_grouped(
        cuda,
        &mut ss.normed,
        &ss.state,
        &ngram.norm_query,
        eps,
        hidden,
        streams,
    )?;
    ngram_gate_value(
        cuda,
        ngram_gated,
        ngram_key_normed,
        &ss.normed,
        ngram_value,
        hidden,
        streams,
    )?;
    rmsnorm_grouped(
        cuda,
        ngram_normed,
        ngram_gated,
        &ngram.norm_conv,
        eps,
        hidden,
        streams,
    )?;
    causal_conv_dilated_step(
        cuda,
        ngram_normed,
        &ngram.conv_kernel,
        &mut ngram.conv_state,
        ngram_conv,
        width,
        ngram.conv_klen,
        ngram.conv_dilation,
    )?;
    ngram_residual_silu_add(cuda, &mut ss.state, ngram_gated, ngram_conv, width)?;
    ngram.inner.advance_history(i64::from(token));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stream_decoder_layers(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    kv: &mut [Option<super::DeviceKv>],
    scratch: &mut Scratch,
    head_mixer: &DeviceStreamMixer,
    output: &Resident,
    token: u32,
    pos: usize,
    hidden: usize,
    vocab: usize,
    rms_epsilon: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    int8_decode: Int8Decode,
    mut taps: Option<&mut Vec<Vec<f32>>>,
) -> Result<(), DeviceError> {
    let streams = head_mixer.streams;
    let stream_width = streams * hidden;
    {
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        repeat_streams(cuda, &mut ss.state, &scratch.x, hidden, streams)?;
        if let Some(taps) = taps.as_deref_mut() {
            let mut row = vec![0.0; stream_width];
            ss.state.download(cuda, &mut row)?;
            taps.push(row);
        }
    }

    let _token = PhaseScope::new(cuda, super::Phase::Token);
    let _decode = nvtx_range!("decode token");

    for (index, layer) in layers.iter_mut().enumerate() {
        nvtx::set_layer(index);
        let _layer = nvtx_range!("L{index} stream layer [1 row]");
        let DeviceResidual::Streams {
            attn: attn_mixer,
            ffn: ffn_mixer,
        } = &layer.residual
        else {
            return Err(shape("streams", format!("layer {index}: missing streams")));
        };

        if let Some(ngram) = &mut layer.ngram_embed {
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing stream scratch"))?;
            run_ngram_embed(
                cuda,
                blas,
                ngram,
                ss,
                token,
                hidden,
                rms_epsilon,
                int8_decode,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }

        {
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing stream scratch"))?;
            mix_read(
                cuda,
                blas,
                attn_mixer,
                ss,
                &mut scratch.norm,
                hidden,
                rms_epsilon,
                int8_decode,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }

        if let Some(conv) = &mut layer.short_conv {
            run_shortconv(cuda, blas, scratch, conv, int8_decode, None)?;
        } else if let Some(dn) = &mut layer.delta_net {
            run_delta_net(cuda, blas, scratch, dn, rms_epsilon, int8_decode)?;
        } else {
            let attention = layer
                .attention
                .as_mut()
                .ok_or_else(|| unsupported(format!("layer {index}: no attention block")))?;
            let cache = kv[attention.kv_source]
                .as_mut()
                .ok_or_else(|| unsupported(format!("layer {index}: no KV cache")))?;
            run_attention(
                cuda,
                blas,
                scratch,
                attention,
                cache,
                pos,
                rms_epsilon,
                attn_logit_softcap,
                attention.head_count,
                int8_decode,
                None,
            )?;
        }

        {
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing stream scratch"))?;
            stream_write_back(
                cuda,
                &mut ss.state,
                &scratch.proj,
                &ss.inject,
                hidden,
                streams,
            )?;
            mix_read(
                cuda,
                blas,
                ffn_mixer,
                ss,
                &mut scratch.norm,
                hidden,
                rms_epsilon,
                int8_decode,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }

        let mut ran_routed = false;
        match &mut layer.ffn {
            DeviceFfn::HostRouted(routed) => {
                routed.run(cuda, &scratch.norm, &mut scratch.proj)?;
                ran_routed = true;
            }
            DeviceFfn::NativeRouted(routed) => {
                routed.run(cuda, blas, &scratch.norm, &mut scratch.proj)?;
                ran_routed = true;
            }
            DeviceFfn::Dense(_) => {}
        }
        if !ran_routed {
            run_ffn(cuda, blas, scratch, layer, hidden, int8_decode, None, None)?;
        }

        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        stream_write_back(
            cuda,
            &mut ss.state,
            &scratch.proj,
            &ss.inject,
            hidden,
            streams,
        )?;
        if let Some(taps) = taps.as_deref_mut() {
            let mut row = vec![0.0; stream_width];
            ss.state.download(cuda, &mut row)?;
            taps.push(row);
        }
    }

    {
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        mix_read(
            cuda,
            blas,
            head_mixer,
            ss,
            &mut scratch.norm,
            hidden,
            rms_epsilon,
            int8_decode,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
    }

    let _p = PhaseScope::new(cuda, super::Phase::LmHead);
    let _n = span!(
        cuda,
        Op::LmHead,
        super::cost::matvec(output),
        "lm_head [1x{hidden}->{vocab}]"
    );
    matvec_selected(
        cuda,
        blas,
        int8_decode,
        output,
        &mut scratch.logits,
        &scratch.norm,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    let scale = super::branch_scale(lm_head_multiplier);
    if scale != 1.0 {
        scale_f32_in_place(cuda, &mut scratch.logits, scale)?;
    }
    if final_logit_softcap > 0.0 {
        logit_softcap(cuda, &mut scratch.logits, final_logit_softcap)?;
    }
    Ok(())
}
