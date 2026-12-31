//! Hyper-connection residual streams and n-gram PLE blocks on CUDA.

use mantle_engine::runtime::{HeadInput, Instance, NgramEmbedding, Residual, StreamMixer};

use super::engram_cache::EngramTier;
use super::prefill::{Gemm, GemmScratch, NgramBufs, NgramRollback};
use super::{
    Blas, Cuda, DeviceBuffer, DeviceError, DeviceFfn, DeviceKv, DeviceLayer, DeviceSequenceState,
    GraphCache, Int8Decode, PhaseScope, Resident, Scratch, SegmentGraphKey, SpecacheShared,
    WeightCache, attention_chunk_counts, attn_stream_quant_spec, check_weight_shape,
    encode_rht64_ready, ffn_stream_quant_spec, layer_pre_ffn_graphable, layer_segment_graphable,
    lm_head_quantised_width_for_screen, matvec_selected, matvec_selected_ready,
    qsa_cap_blocks_for_layers, quantised_width, require_device_embedding, require_device_weight,
    run_attention, run_delta_net_graphed, run_ffn, run_lm_head, run_shortconv, shape,
    try_dp4a_group, unsupported, upload_step_meta, upload_values, upload_weight,
};
use crate::nvtx::{self, nvtx_range};
use crate::profile::{Cost, Op, span};
use crate::{
    CudaError, QuantTarget, causal_conv_dilated_batch, causal_conv_dilated_batch_ptrs,
    causal_conv_dilated_batch_snaps, ngram_gate_value_rows, ngram_residual_silu_add,
    repeat_streams, rmsnorm_grouped_rows, rmsnorm_grouped_rows_quant,
    rmsnorm_grouped_rows_quant_inject, scale_f32_in_place, stream_inject_weights_rows,
    stream_mix_activation_rows, stream_mix_activation_rows_quant, stream_mix_down_batch_k_split,
    stream_mix_down_batch_mma_prefused, stream_mix_down_inject_batch_mma,
    stream_mix_down_inject_bf16, stream_mix_down_inject_dp4a, stream_mix_down_inject_table_dp4a,
    stream_mix_reduce_rows, stream_mix_reduce_rows_quant, stream_mix_up_reduce_batch_mma,
    stream_mix_up_reduce_quant_bf16, stream_mix_up_reduce_quant_dp4a,
    stream_mix_up_reduce_quant_table_dp4a, stream_rmsnorm_grouped_rows_quant_rht64,
    stream_write_back_rmsnorm_grouped_rows_quant,
    stream_write_back_rmsnorm_grouped_rows_quant_inject, stream_write_back_rows,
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
/// storage/host; per-token row hashes, lookahead prefetching, pinned staging,
/// and the optional VRAM hot-row cache are managed by [`EngramTier`], while the
/// projections, grouped norms, gate and dilated conv run on the device.
pub(super) struct DeviceNgramEmbedding {
    pub(super) inner: NgramEmbedding,
    pub(super) tier: EngramTier,
    pub(super) device_row: DeviceBuffer,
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
        self.device_row.byte_len()
            + self.norm_key.byte_len()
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
        Self::new_rows(cuda, hidden, streams, max_rank, max_ngram_embed, 1)
    }

    pub(super) fn new_rows(
        cuda: &Cuda,
        hidden: usize,
        streams: usize,
        max_rank: usize,
        max_ngram_embed: usize,
        n_rows: usize,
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
                Some(cuda.alloc_f32(n_rows * max_ngram_embed)?),
                Some(cuda.alloc_f32(n_rows * width)?),
                Some(cuda.alloc_f32(n_rows * width)?),
                Some(cuda.alloc_f32(n_rows * hidden)?),
                Some(cuda.alloc_f32(n_rows * width)?),
                Some(cuda.alloc_f32(n_rows * width)?),
                Some(cuda.alloc_f32(n_rows * width)?),
            )
        } else {
            (None, None, None, None, None, None, None)
        };
        Ok(Self {
            state: cuda.alloc_f32(n_rows * width)?,
            normed: cuda.alloc_f32(n_rows * width)?,
            low: cuda.alloc_f32(n_rows * max_rank)?,
            up: cuda.alloc_f32(n_rows * width)?,
            inject: cuda.alloc_f32(n_rows * streams)?,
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

pub(super) fn validate_mixer(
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
            || layer.per_layer_input.is_some()
            || layer.mamba.is_some()
            || layer.cca.is_some()
            || layer.zaya_moe.is_some()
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
    let (head_streams, mut max_rank, mut max_ngram_embed) = match &instance.head_input {
        HeadInput::Streams(head) => (head.streams, head.down.rows(), 0usize),
        HeadInput::Norm(_) => return (0, 0, 0),
    };
    for layer in &instance.layers {
        if let Residual::Streams { attn, ffn } = &layer.residual {
            max_rank = max_rank.max(attn.down.rows()).max(ffn.down.rows());
        }
        if let Some(block) = &layer.ngram_embed {
            let heads = (block.ngram_size - 1) * block.heads_per_ngram;
            max_ngram_embed = max_ngram_embed.max(heads * block.head_dim);
        }
    }
    if let Some(nextn) = instance.nextn_mtp.as_deref() {
        max_rank = max_rank.max(nextn.head_mixer.down.rows());
        if let Residual::Streams { attn, ffn } = &nextn.layer.residual {
            max_rank = max_rank.max(attn.down.rows()).max(ffn.down.rows());
        }
    }
    (head_streams, max_rank, max_ngram_embed)
}

pub(super) fn account_mixer_weights(
    mixer: &StreamMixer,
    seen: &mut super::WeightSeen,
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
    seen: &mut super::WeightSeen,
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
    if let Some(nextn) = instance.nextn_mtp.as_deref() {
        add(nextn.head_mixer.norm.len())?;
        if let Residual::Streams { attn, ffn } = &nextn.layer.residual {
            add(attn.norm.len())?;
            add(ffn.norm.len())?;
        }
    }
    for layer in &instance.layers {
        if let Residual::Streams { attn, ffn } = &layer.residual {
            add(attn.norm.len())?;
            add(ffn.norm.len())?;
        }
        if let Some(block) = &layer.ngram_embed {
            let heads = (block.ngram_size - 1) * block.heads_per_ngram;
            add(heads * block.head_dim)?;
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
    let tier = EngramTier::new(cuda, block, heads, block.head_dim)?;
    Ok(DeviceNgramEmbedding {
        tier,
        device_row: cuda.alloc_f32(embed_width)?,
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
pub(super) fn mix_read(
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
    out_quant_cols: Option<usize>,
) -> Result<Option<usize>, DeviceError> {
    mix_read_maybe_wb(
        cuda,
        blas,
        mixer,
        ss,
        out,
        hidden,
        eps,
        mode,
        bf16_act,
        x_quant,
        x_scale,
        out_quant_cols,
        None,
        false,
    )
}

fn mixer_supports_table_rht64_out(
    mixer: &DeviceStreamMixer,
    hidden: usize,
    mode: Int8Decode,
) -> bool {
    if mode != Int8Decode::Fast
        || !hidden.is_multiple_of(64)
        || mixer.rank > 512
        || !mixer.rank.is_multiple_of(32)
        || mixer.streams > 8
    {
        return false;
    }
    let Some((_, _, down_bpr, down_fmt)) = mixer.down.raw_table() else {
        return false;
    };
    let Some((_, _, _, up_fmt)) = mixer.up.raw_table() else {
        return false;
    };
    if (down_fmt.wants_rht64() && hidden > 4096)
        || (up_fmt.wants_rht64() && !mixer.rank.is_multiple_of(64))
    {
        return false;
    }
    match &mixer.inject {
        None => true,
        Some(inj) => inj
            .raw_table()
            .is_some_and(|(_, _, bpr, fmt)| bpr == down_bpr && fmt == down_fmt),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mix_read_maybe_wb(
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
    out_quant_cols: Option<usize>,
    wb_out: Option<&DeviceBuffer>,
    out_rht64: bool,
) -> Result<Option<usize>, DeviceError> {
    let streams = mixer.streams;
    let normed_width = streams * hidden;

    if mode == Int8Decode::Fast
        && hidden.is_multiple_of(32)
        && mixer.rank <= 512
        && mixer.rank.is_multiple_of(32)
        && streams <= 8
        && let Some((down_q, down_s, down_bpr, down_fmt)) = mixer.down.raw_table()
        && let Some((up_q, up_s, up_bpr, up_fmt)) = mixer.up.raw_table()
        && (!down_fmt.wants_rht64() || (hidden.is_multiple_of(64) && hidden <= 4096))
        && (!up_fmt.wants_rht64() || mixer.rank.is_multiple_of(64))
        && let Some(inj_table) = match &mixer.inject {
            None => Some(None),
            Some(inj) => inj
                .raw_table()
                .filter(|&(_, _, bpr, fmt)| bpr == down_bpr && fmt == down_fmt)
                .map(|(q, s, _, _)| Some((q, s))),
        }
    {
        let normed_quant = QuantTarget {
            xq: x_quant,
            xs: x_scale,
            cols: normed_width,
        };
        if down_fmt.wants_rht64() {
            stream_rmsnorm_grouped_rows_quant_rht64(
                cuda,
                &mut ss.normed,
                &mut ss.state,
                wb_out.map(|wb| (wb, &ss.inject)),
                &mixer.norm,
                eps,
                hidden,
                streams,
                1,
                normed_quant,
            )?;
        } else if let Some(wb) = wb_out {
            stream_write_back_rmsnorm_grouped_rows_quant(
                cuda,
                &mut ss.normed,
                &mut ss.state,
                wb,
                &ss.inject,
                &mixer.norm,
                eps,
                hidden,
                streams,
                1,
                Some(normed_quant),
            )?;
        } else {
            rmsnorm_grouped_rows_quant(
                cuda,
                &mut ss.normed,
                &ss.state,
                &mixer.norm,
                eps,
                hidden,
                streams,
                1,
                Some(normed_quant),
            )?;
        }
        stream_mix_down_inject_table_dp4a(
            cuda,
            &mut ss.low,
            inj_table.map(|(iq, is)| (iq, is, &mut ss.inject)),
            down_q,
            down_s,
            down_fmt,
            x_quant,
            x_scale,
            mixer.rank,
            hidden,
            streams,
            down_bpr,
        )?;
        let quant_rht64 = out_rht64 && hidden.is_multiple_of(64);
        let out_quant = (mode == Int8Decode::Fast
            && out_quant_cols == Some(hidden)
            && (!out_rht64 || quant_rht64))
            .then_some(hidden);
        stream_mix_up_reduce_quant_table_dp4a(
            cuda,
            out,
            &ss.low,
            &ss.normed,
            up_q,
            up_s,
            up_fmt,
            hidden,
            mixer.rank,
            up_bpr,
            streams,
            out_quant.map(|cols| QuantTarget {
                xq: x_quant,
                xs: x_scale,
                cols,
            }),
            quant_rht64,
        )?;
        let out_ready = out_quant.map(|cols| {
            if quant_rht64 {
                encode_rht64_ready(cols)
            } else {
                cols
            }
        });
        return Ok(out_ready);
    }

    if hidden.is_multiple_of(32)
        && mixer.rank <= 512
        && mixer.rank.is_multiple_of(32)
        && streams <= 8
        && let Some((down_bf16, down_rows, down_cols)) = mixer.down.bf16_matrix()
        && down_rows == mixer.rank
        && down_cols == normed_width
        && let Some((up_bf16, up_rows, up_cols)) = mixer.up.bf16_matrix()
        && up_rows == normed_width
        && up_cols == mixer.rank
        && let Some(inject_bf16) = match &mixer.inject {
            None => Some(None),
            Some(inj) => inj
                .bf16_matrix()
                .filter(|&(_, rows, cols)| rows == streams && cols == normed_width)
                .map(|(buf, _, _)| Some(buf)),
        }
    {
        if let Some(wb) = wb_out {
            stream_write_back_rmsnorm_grouped_rows_quant(
                cuda,
                &mut ss.normed,
                &mut ss.state,
                wb,
                &ss.inject,
                &mixer.norm,
                eps,
                hidden,
                streams,
                1,
                None,
            )?;
        } else {
            rmsnorm_grouped_rows_quant(
                cuda,
                &mut ss.normed,
                &ss.state,
                &mixer.norm,
                eps,
                hidden,
                streams,
                1,
                None,
            )?;
        }
        stream_mix_down_inject_bf16(
            cuda,
            &mut ss.low,
            inject_bf16.map(|buf| (buf, &mut ss.inject)),
            down_bf16,
            &ss.normed,
            mixer.rank,
            hidden,
            streams,
        )?;
        let out_ready = (!out_rht64 && mode == Int8Decode::Fast && out_quant_cols == Some(hidden))
            .then_some(hidden);
        stream_mix_up_reduce_quant_bf16(
            cuda,
            out,
            &ss.low,
            &ss.normed,
            up_bf16,
            hidden,
            mixer.rank,
            streams,
            out_ready.map(|cols| QuantTarget {
                xq: x_quant,
                xs: x_scale,
                cols,
            }),
        )?;
        return Ok(out_ready);
    }

    let normed_ready = (mode == Int8Decode::Fast
        && (streams == 1 || hidden.is_multiple_of(32))
        && (quantised_width(&mixer.down) == Some(normed_width)
            || mixer
                .inject
                .as_ref()
                .is_some_and(|w| quantised_width(w) == Some(normed_width))))
    .then_some(normed_width);
    let normed_quant = normed_ready.map(|cols| QuantTarget {
        xq: x_quant,
        xs: x_scale,
        cols,
    });
    if let Some(wb) = wb_out {
        stream_write_back_rmsnorm_grouped_rows_quant(
            cuda,
            &mut ss.normed,
            &mut ss.state,
            wb,
            &ss.inject,
            &mixer.norm,
            eps,
            hidden,
            streams,
            1,
            normed_quant,
        )?;
    } else {
        rmsnorm_grouped_rows_quant(
            cuda,
            &mut ss.normed,
            &ss.state,
            &mixer.norm,
            eps,
            hidden,
            streams,
            1,
            normed_quant,
        )?;
    }

    if mode == Int8Decode::Fast
        && normed_ready.is_some()
        && hidden.is_multiple_of(32)
        && mixer.rank <= 512
        && mixer.rank.is_multiple_of(32)
        && streams <= 8
        && let Some((down_q, down_s, down_bpr)) = mixer.down.cached_int8()
        && let Some((up_q, up_s, up_bpr)) = mixer.up.cached_int8()
        && let Some(inject_bf16) = match &mixer.inject {
            None => Some(None),
            Some(inj) => inj.bf16_matrix().map(|(buf, _, _)| Some(buf)),
        }
    {
        let inject_arg = inject_bf16.map(|buf| (buf, &mut ss.inject));
        stream_mix_down_inject_dp4a(
            cuda,
            &mut ss.low,
            inject_arg,
            down_q,
            down_s,
            &ss.normed,
            x_quant,
            x_scale,
            mixer.rank,
            hidden,
            streams,
            down_bpr,
        )?;
        let out_ready = (!out_rht64 && mode == Int8Decode::Fast && out_quant_cols == Some(hidden))
            .then_some(hidden);
        stream_mix_up_reduce_quant_dp4a(
            cuda,
            out,
            &ss.low,
            &ss.normed,
            up_q,
            up_s,
            hidden,
            mixer.rank,
            up_bpr,
            streams,
            out_ready.map(|cols| QuantTarget {
                xq: x_quant,
                xs: x_scale,
                cols,
            }),
        )?;
        return Ok(out_ready);
    }

    if let Some(inject_w) = &mixer.inject {
        if !try_dp4a_group(
            cuda,
            mode,
            &mut [(&mixer.down, &mut ss.low), (inject_w, &mut ss.inject)],
            &ss.normed,
            x_quant,
            x_scale,
            normed_ready,
        )? {
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &mixer.down,
                &mut ss.low,
                &ss.normed,
                bf16_act,
                x_quant,
                x_scale,
                normed_ready,
            )?;
            let inject_ready = normed_ready.or_else(|| {
                (mode == Int8Decode::Fast && quantised_width(&mixer.down) == Some(normed_width))
                    .then_some(normed_width)
            });
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                inject_w,
                &mut ss.inject,
                &ss.normed,
                bf16_act,
                x_quant,
                x_scale,
                inject_ready,
            )?;
        }
        stream_inject_weights_rows(cuda, &mut ss.inject, streams, 1)?;
    } else {
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &mixer.down,
            &mut ss.low,
            &ss.normed,
            bf16_act,
            x_quant,
            x_scale,
            normed_ready,
        )?;
    }
    let low_ready = (mode == Int8Decode::Fast && quantised_width(&mixer.up) == Some(mixer.rank))
        .then_some(mixer.rank);
    stream_mix_activation_rows_quant(
        cuda,
        &mut ss.low,
        mixer.rank,
        streams,
        1,
        low_ready.map(|cols| QuantTarget {
            xq: x_quant,
            xs: x_scale,
            cols,
        }),
    )?;
    matvec_selected_ready(
        cuda, blas, mode, &mixer.up, &mut ss.up, &ss.low, bf16_act, x_quant, x_scale, low_ready,
    )?;
    let out_ready = (!out_rht64 && mode == Int8Decode::Fast && out_quant_cols == Some(hidden))
        .then_some(hidden);
    stream_mix_reduce_rows_quant(
        cuda,
        out,
        &ss.up,
        &ss.normed,
        hidden,
        streams,
        1,
        out_ready.map(|cols| QuantTarget {
            xq: x_quant,
            xs: x_scale,
            cols,
        }),
    )?;
    Ok(out_ready)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mix_read_batch_maybe_wb(
    gemm: &Gemm,
    gemm_scratch: &mut GemmScratch,
    mixer: &DeviceStreamMixer,
    ss: &mut StreamScratch,
    out: &mut DeviceBuffer,
    hidden: usize,
    eps: f32,
    n: usize,
    wb_out: Option<&DeviceBuffer>,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let streams = mixer.streams;
    let width = streams * hidden;
    let rank = mixer.rank;
    let fused_mma_weights = if gemm.single_term_mma()
        && n >= 2
        && hidden.is_multiple_of(32)
        && rank <= 256
        && rank.is_multiple_of(32)
        && streams <= 8
        && ((gemm_scratch.xq.address() | gemm_scratch.xq2.address()) & 15) == 0
        && let Some((down_q, down_s, down_bpr)) = mixer.down.cached_int8()
        && down_bpr == width / 32
        && (down_q.address() & 15) == 0
        && let Some((up_q, up_s, up_bpr)) = mixer.up.cached_int8()
        && up_bpr == rank / 32
        && (up_q.address() & 15) == 0
        && ss.up.len()
            >= stream_mix_down_batch_k_split(rank, n, down_bpr) * n * rank + streams * n * streams
        && let Some(inject_bf16) = match &mixer.inject {
            None => Some(None),
            Some(inj) => inj.bf16_matrix().map(|(buf, _, _)| Some(buf)),
        } {
        Some((down_q, down_s, down_bpr, up_q, up_s, up_bpr, inject_bf16))
    } else {
        None
    };

    let down_rht64 = matches!(
        mixer.down.layout,
        super::ResidentLayout::RawTable { format, .. } if format.wants_rht64()
    );
    let can_fuse_norm_quant = fused_mma_weights.is_some()
        || (gemm.can_reuse_single_term(&mixer.down, gemm_scratch, n)
            && hidden.is_multiple_of(32)
            && (!down_rht64 || (hidden.is_multiple_of(64) && hidden <= 4096)));

    let normed_quant = can_fuse_norm_quant.then_some(QuantTarget {
        xq: &mut gemm_scratch.xq,
        xs: &mut gemm_scratch.xsc,
        cols: n * width,
    });
    let prefused_inj = fused_mma_weights.and_then(|(_, _, down_bpr, _, _, _, inj)| {
        inj.map(|buf| {
            let inj_offset = stream_mix_down_batch_k_split(rank, n, down_bpr) * n * rank;
            (buf, &mut ss.up, inj_offset)
        })
    });
    let has_prefused_inj = prefused_inj.is_some();
    if down_rht64 && let Some(nq) = normed_quant {
        stream_rmsnorm_grouped_rows_quant_rht64(
            cuda,
            &mut ss.normed,
            &mut ss.state,
            wb_out.map(|wb| (wb, &ss.inject)),
            &mixer.norm,
            eps,
            hidden,
            streams,
            n,
            nq,
        )?;
    } else if let Some(wb) = wb_out {
        stream_write_back_rmsnorm_grouped_rows_quant_inject(
            cuda,
            &mut ss.normed,
            &mut ss.state,
            wb,
            &ss.inject,
            &mixer.norm,
            eps,
            hidden,
            streams,
            n,
            normed_quant,
            prefused_inj,
        )?;
    } else {
        rmsnorm_grouped_rows_quant_inject(
            cuda,
            &mut ss.normed,
            &ss.state,
            &mixer.norm,
            eps,
            hidden,
            streams,
            n,
            normed_quant,
            prefused_inj,
        )?;
    }

    if let Some((down_q, down_s, down_bpr, up_q, up_s, up_bpr, _)) = fused_mma_weights {
        if has_prefused_inj {
            stream_mix_down_batch_mma_prefused(
                cuda,
                &mut ss.low,
                &mut gemm_scratch.xq2,
                &mut gemm_scratch.xsc2,
                &mut ss.inject,
                &mut ss.up,
                down_q,
                down_s,
                &ss.normed,
                &gemm_scratch.xq,
                &gemm_scratch.xsc,
                rank,
                n,
                hidden,
                streams,
                down_bpr,
            )?;
        } else {
            stream_mix_down_inject_batch_mma(
                cuda,
                &mut ss.low,
                &mut gemm_scratch.xq2,
                &mut gemm_scratch.xsc2,
                None,
                &mut ss.up,
                down_q,
                down_s,
                &ss.normed,
                &gemm_scratch.xq,
                &gemm_scratch.xsc,
                rank,
                n,
                hidden,
                streams,
                down_bpr,
            )?;
        }
        stream_mix_up_reduce_batch_mma(
            cuda,
            out,
            up_q,
            up_s,
            &gemm_scratch.xq2,
            &gemm_scratch.xsc2,
            &ss.normed,
            hidden,
            n,
            rank,
            up_bpr,
            streams,
        )?;
        return Ok(());
    }

    // These projections are stream-mix matmuls, not RMSNorms; labelling them
    // `Op::RmsNorm` reported a DenseBf16 mixer as four times the norm work.
    if can_fuse_norm_quant {
        gemm_scratch.reuse.held = Some((ss.normed.address(), n, width, down_rht64));
        gemm.project_again(
            Op::StreamMix,
            gemm_scratch,
            &mixer.down,
            &ss.normed,
            &mut ss.low,
            n,
        )?;
    } else {
        gemm.project(
            Op::StreamMix,
            gemm_scratch,
            &mixer.down,
            &ss.normed,
            &mut ss.low,
            n,
        )?;
    }
    if let Some(inject_w) = &mixer.inject {
        gemm.project_again(
            Op::StreamMix,
            gemm_scratch,
            inject_w,
            &ss.normed,
            &mut ss.inject,
            n,
        )?;
        stream_inject_weights_rows(cuda, &mut ss.inject, streams, n)?;
    }
    let up_rht64 = matches!(
        mixer.up.layout,
        super::ResidentLayout::RawTable { format, .. } if format.wants_rht64()
    );
    let can_fuse_low_quant = !up_rht64
        && mixer.rank.is_multiple_of(32)
        && gemm.can_reuse_single_term(&mixer.up, gemm_scratch, n);
    if can_fuse_low_quant {
        stream_mix_activation_rows_quant(
            cuda,
            &mut ss.low,
            mixer.rank,
            streams,
            n,
            Some(QuantTarget {
                xq: &mut gemm_scratch.xq,
                xs: &mut gemm_scratch.xsc,
                cols: n * mixer.rank,
            }),
        )?;
        gemm_scratch.reuse.held = Some((ss.low.address(), n, mixer.rank, false));
        gemm.project_again(
            Op::StreamMix,
            gemm_scratch,
            &mixer.up,
            &ss.low,
            &mut ss.up,
            n,
        )?;
    } else {
        stream_mix_activation_rows(cuda, &mut ss.low, mixer.rank, streams, n)?;
        gemm.project(
            Op::StreamMix,
            gemm_scratch,
            &mixer.up,
            &ss.low,
            &mut ss.up,
            n,
        )?;
    }
    stream_mix_reduce_rows(cuda, out, &ss.up, &ss.normed, hidden, streams, n)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finish_ngram_embed(
    cuda: &Cuda,
    ngram: &mut DeviceNgramEmbedding,
    ss: &mut StreamScratch,
    hidden: usize,
    eps: f32,
    n: usize,
    decode_state_ptrs: Option<&DeviceBuffer>,
    ngram_rb: Option<&mut NgramRollback>,
) -> Result<(), DeviceError> {
    let DeviceNgramEmbedding {
        norm_key,
        norm_query,
        norm_conv,
        conv_kernel,
        conv_state,
        conv_klen,
        conv_dilation,
        streams,
        ..
    } = ngram;
    let streams = *streams;
    let width = streams * hidden;
    let (
        Some(ngram_key),
        Some(ngram_key_normed),
        Some(ngram_value),
        Some(ngram_gated),
        Some(ngram_normed),
        Some(ngram_conv),
    ) = (
        &ss.ngram_key,
        &mut ss.ngram_key_normed,
        &ss.ngram_value,
        &mut ss.ngram_gated,
        &mut ss.ngram_normed,
        &mut ss.ngram_conv,
    )
    else {
        return Err(shape("ngram", "missing n-gram device scratch"));
    };
    rmsnorm_grouped_rows(
        cuda,
        ngram_key_normed,
        ngram_key,
        norm_key,
        eps,
        hidden,
        streams,
        n,
    )?;
    rmsnorm_grouped_rows(
        cuda,
        &mut ss.normed,
        &ss.state,
        norm_query,
        eps,
        hidden,
        streams,
        n,
    )?;
    ngram_gate_value_rows(
        cuda,
        ngram_gated,
        ngram_key_normed,
        &ss.normed,
        ngram_value,
        hidden,
        streams,
        n,
    )?;
    rmsnorm_grouped_rows(
        cuda,
        ngram_normed,
        ngram_gated,
        norm_conv,
        eps,
        hidden,
        streams,
        n,
    )?;
    match decode_state_ptrs {
        Some(ptrs) => {
            // SAFETY: `ptrs` holds `n` valid per-sequence conv state pointers,
            // each sized for `(klen - 1) * dilation * width` floats.
            unsafe {
                causal_conv_dilated_batch_ptrs(
                    cuda,
                    ngram_normed,
                    conv_kernel,
                    ptrs,
                    ngram_conv,
                    width,
                    *conv_klen,
                    *conv_dilation,
                    n,
                )?
            }
        }
        None => {
            if let Some(rb) = ngram_rb.filter(|rb| rb.armed) {
                if n > rb.cap {
                    return Err(shape(
                        "prefill",
                        format!("{n}-row block over a {}-row ngram rollback buffer", rb.cap),
                    ));
                }
                match &mut rb.bufs {
                    NgramBufs::Replay { normed } => {
                        super::looped::copy_d2d(cuda, normed, 0, ngram_normed, 0, n * width)?;
                        causal_conv_dilated_batch(
                            cuda,
                            ngram_normed,
                            conv_kernel,
                            conv_state,
                            ngram_conv,
                            width,
                            *conv_klen,
                            *conv_dilation,
                            n,
                        )?;
                    }
                    NgramBufs::Snapshot { conv_snaps } => {
                        causal_conv_dilated_batch_snaps(
                            cuda,
                            ngram_normed,
                            conv_kernel,
                            conv_state,
                            ngram_conv,
                            conv_snaps,
                            width,
                            *conv_klen,
                            *conv_dilation,
                            n,
                        )?;
                    }
                }
                rb.rows = n;
                rb.armed = false;
            } else {
                causal_conv_dilated_batch(
                    cuda,
                    ngram_normed,
                    conv_kernel,
                    conv_state,
                    ngram_conv,
                    width,
                    *conv_klen,
                    *conv_dilation,
                    n,
                )?;
            }
        }
    }
    ngram_residual_silu_add(cuda, &mut ss.state, ngram_gated, ngram_conv, n * width)?;
    Ok(())
}

/// Gathers (from VRAM cache and/or pinned host staging) the per-layer n-gram
/// embedding rows for `token` across all stream layers before launching a
/// graphed or direct layer sequence.
pub(super) fn prepare_ngram_rows(
    cuda: &Cuda,
    layers: &mut [DeviceLayer],
    token: u32,
) -> Result<(), DeviceError> {
    for layer in layers {
        let Some(ngram) = &mut layer.ngram_embed else {
            continue;
        };
        ngram.tier.materialize_tokens(
            cuda,
            &mut ngram.inner,
            &[token],
            &mut ngram.device_row,
            true,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_ngram_embed(
    cuda: &Cuda,
    blas: &Blas,
    ngram: &mut DeviceNgramEmbedding,
    ss: &mut StreamScratch,
    hidden: usize,
    eps: f32,
    mode: Int8Decode,
    bf16_act: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let (Some(ngram_key), Some(ngram_value)) = (&mut ss.ngram_key, &mut ss.ngram_value) else {
        return Err(shape("ngram", "missing n-gram device scratch"));
    };
    // Key and value read the same row: one quantise and one launch when their
    // layouts allow it.
    if !try_dp4a_group(
        cuda,
        mode,
        &mut [
            (&ngram.key_proj, &mut *ngram_key),
            (&ngram.value_proj, &mut *ngram_value),
        ],
        &ngram.device_row,
        x_quant,
        x_scale,
        None,
    )? {
        matvec_selected(
            cuda,
            blas,
            mode,
            &ngram.key_proj,
            ngram_key,
            &ngram.device_row,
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
            &ngram.device_row,
            bf16_act,
            x_quant,
            x_scale,
        )?;
    }
    finish_ngram_embed(cuda, ngram, ss, hidden, eps, 1, None, None)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_ngram_embed_batch(
    gemm: &Gemm,
    gemm_scratch: &mut GemmScratch,
    ngram: &mut DeviceNgramEmbedding,
    ss: &mut StreamScratch,
    tokens: &[u32],
    hidden: usize,
    eps: f32,
    ngram_rb: Option<&mut NgramRollback>,
) -> Result<(), DeviceError> {
    let n = tokens.len();
    let (Some(ngram_rows), Some(ngram_key), Some(ngram_value)) =
        (&mut ss.ngram_rows, &mut ss.ngram_key, &mut ss.ngram_value)
    else {
        return Err(shape("ngram", "missing n-gram device scratch"));
    };
    ngram
        .tier
        .materialize_tokens(gemm.cuda, &mut ngram.inner, tokens, ngram_rows, false)?;
    gemm.project(
        Op::PerLayerInputs,
        gemm_scratch,
        &ngram.key_proj,
        ngram_rows,
        ngram_key,
        n,
    )?;
    gemm.project_again(
        Op::PerLayerInputs,
        gemm_scratch,
        &ngram.value_proj,
        ngram_rows,
        ngram_value,
        n,
    )?;
    finish_ngram_embed(gemm.cuda, ngram, ss, hidden, eps, n, None, ngram_rb)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_ngram_embed_batch_decode(
    gemm: &Gemm,
    gemm_scratch: &mut GemmScratch,
    ngram: &mut DeviceNgramEmbedding,
    ss: &mut StreamScratch,
    tokens: &[u32],
    seqs: &mut [&mut DeviceSequenceState],
    layer: usize,
    conv_state_ptrs: &DeviceBuffer,
    hidden: usize,
    eps: f32,
) -> Result<(), DeviceError> {
    let n = tokens.len();
    let (Some(ngram_rows), Some(ngram_key), Some(ngram_value)) =
        (&mut ss.ngram_rows, &mut ss.ngram_key, &mut ss.ngram_value)
    else {
        return Err(shape("ngram", "missing n-gram device scratch"));
    };
    ngram.tier.materialize_sequence_tokens(
        gemm.cuda,
        &ngram.inner,
        tokens,
        seqs,
        layer,
        ngram_rows,
        false,
    )?;
    gemm.project(
        Op::PerLayerInputs,
        gemm_scratch,
        &ngram.key_proj,
        ngram_rows,
        ngram_key,
        n,
    )?;
    gemm.project_again(
        Op::PerLayerInputs,
        gemm_scratch,
        &ngram.value_proj,
        ngram_rows,
        ngram_value,
        n,
    )?;
    finish_ngram_embed(
        gemm.cuda,
        ngram,
        ss,
        hidden,
        eps,
        n,
        Some(conv_state_ptrs),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stream_layer_pre_ffn(
    cuda: &Cuda,
    blas: &Blas,
    layer: &mut DeviceLayer,
    index: usize,
    kv: &mut [Option<DeviceKv>],
    specache: Option<&mut SpecacheShared>,
    scratch: &mut Scratch,
    pos: usize,
    rope_pos: usize,
    hidden: usize,
    streams: usize,
    rms_epsilon: f32,
    attn_logit_softcap: f32,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    graphs: Option<&mut GraphCache>,
    pending_wb: &mut bool,
    run_ffn_mix: bool,
) -> Result<Option<usize>, DeviceError> {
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
        let _n = span!(
            cuda,
            Op::PerLayerInputs,
            Cost::traffic(0),
            "L{index} ngram_embed [1 row]"
        );
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        if std::mem::take(pending_wb) {
            stream_write_back_rows(
                cuda,
                &mut ss.state,
                &scratch.proj,
                &ss.inject,
                hidden,
                streams,
                1,
            )?;
        }
        run_ngram_embed(
            cuda,
            blas,
            ngram,
            ss,
            hidden,
            rms_epsilon,
            int8_decode,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
    }

    let attn_ready = {
        let _m = span!(
            cuda,
            Op::StreamMix,
            super::cost::stream_mix(attn_mixer, hidden, *pending_wb),
            "L{index} stream_mix_attn"
        );
        let (attn_quant_cols, attn_out_rht64) = attn_stream_quant_spec(layer, int8_decode);
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        mix_read_maybe_wb(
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
            attn_quant_cols,
            std::mem::take(pending_wb).then_some(&scratch.proj),
            attn_out_rht64,
        )?
    };

    if let Some(conv) = &mut layer.short_conv {
        run_shortconv(cuda, blas, scratch, conv, int8_decode, attn_ready)?;
    } else if let Some(dn) = &mut layer.delta_net {
        let _r = span!(
            cuda,
            Op::Recurrent,
            Cost::traffic(0),
            "L{index} delta_net [1 row]"
        );
        run_delta_net_graphed(
            cuda,
            blas,
            scratch,
            dn,
            rms_epsilon,
            int8_decode,
            attn_ready,
            graphs,
        )?;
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
            specache,
            pos,
            rope_pos,
            dev_meta,
            rms_epsilon,
            attn_logit_softcap,
            attention.head_count,
            int8_decode,
            attn_ready,
        )?;
    }

    if !run_ffn_mix {
        return Ok(None);
    }

    let ffn_ready = {
        let _m = span!(
            cuda,
            Op::StreamMix,
            super::cost::stream_mix(ffn_mixer, hidden, true),
            "L{index} stream_mix_ffn"
        );
        let (ffn_quant_cols, ffn_out_rht64) = ffn_stream_quant_spec(layer, int8_decode);
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        mix_read_maybe_wb(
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
            ffn_quant_cols,
            Some(&scratch.proj),
            ffn_out_rht64,
        )?
    };
    Ok(ffn_ready)
}

#[allow(clippy::too_many_arguments)]
fn run_stream_layer_ffn(
    cuda: &Cuda,
    blas: &Blas,
    layer: &mut DeviceLayer,
    index: usize,
    scratch: &mut Scratch,
    hidden: usize,
    int8_decode: Int8Decode,
    ffn_ready: Option<usize>,
    mut graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let mut ran_routed = false;
    match &mut layer.ffn {
        DeviceFfn::HostRouted(routed) => {
            let _r = span!(
                cuda,
                Op::RoutedFfn,
                Cost::traffic(0),
                "L{index} routed_ffn [1 row]"
            );
            let pre_quant = ffn_ready
                .filter(|&cols| cols == hidden)
                .map(|_| (&scratch.x_quant, &scratch.x_scale));
            routed.run_with_shared_ready(
                cuda,
                blas,
                int8_decode,
                &scratch.norm,
                &mut scratch.proj,
                pre_quant,
                Some(&mut scratch.cold_stage),
            )?;
            ran_routed = true;
        }
        DeviceFfn::DeviceRouted(routed) => {
            let _r = span!(
                cuda,
                Op::RoutedFfn,
                Cost::traffic(0),
                "L{index} routed_ffn [1 row]"
            );
            let pre_quant_rht64 = ffn_ready == Some(super::decode::encode_rht64_ready(hidden));
            let pre_quant = (ffn_ready == Some(hidden) || pre_quant_rht64)
                .then_some((&scratch.x_quant, &scratch.x_scale));
            routed.run_graphed_with_rht64(
                cuda,
                blas,
                int8_decode,
                index,
                &scratch.norm,
                &mut scratch.proj,
                pre_quant,
                pre_quant_rht64,
                graphs.as_deref_mut(),
            )?;
            ran_routed = true;
        }
        DeviceFfn::Dense(_) | DeviceFfn::HostDense(_) => {}
    }
    if !ran_routed {
        run_ffn(
            cuda,
            blas,
            scratch,
            layer,
            hidden,
            int8_decode,
            ffn_ready,
            graphs,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stream_layer_range(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    start_index: usize,
    kv: &mut [Option<DeviceKv>],
    mut specache: Option<&mut SpecacheShared>,
    scratch: &mut Scratch,
    pos: usize,
    rope_pos: usize,
    hidden: usize,
    rms_epsilon: f32,
    attn_logit_softcap: f32,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    mut graphs: Option<&mut GraphCache>,
    mut taps: Option<&mut Vec<Vec<f32>>>,
    mut pending_wb: bool,
    defer_tail_wb: bool,
) -> Result<(), DeviceError> {
    let streams = scratch
        .streams
        .as_ref()
        .ok_or_else(|| shape("streams", "missing stream scratch"))?
        .state
        .len()
        / hidden;
    let stream_width = streams * hidden;

    for (offset, layer) in layers.iter_mut().enumerate() {
        let index = start_index + offset;
        let ffn_ready = run_stream_layer_pre_ffn(
            cuda,
            blas,
            layer,
            index,
            kv,
            specache.as_deref_mut(),
            scratch,
            pos,
            rope_pos,
            hidden,
            streams,
            rms_epsilon,
            attn_logit_softcap,
            int8_decode,
            dev_meta,
            graphs.as_deref_mut(),
            &mut pending_wb,
            true,
        )?;
        run_stream_layer_ffn(
            cuda,
            blas,
            layer,
            index,
            scratch,
            hidden,
            int8_decode,
            ffn_ready,
            graphs.as_deref_mut(),
        )?;

        if let Some(taps) = taps.as_deref_mut() {
            let _m = span!(
                cuda,
                Op::StreamMix,
                Cost::traffic(0),
                "L{index} stream_write_back_ffn"
            );
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing stream scratch"))?;
            stream_write_back_rows(
                cuda,
                &mut ss.state,
                &scratch.proj,
                &ss.inject,
                hidden,
                streams,
                1,
            )?;
            let mut row = vec![0.0; stream_width];
            ss.state.download(cuda, &mut row)?;
            taps.push(row);
        } else {
            pending_wb = true;
        }
    }
    if pending_wb && !defer_tail_wb {
        let _m = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic(0),
            "segment_write_back_ffn"
        );
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        stream_write_back_rows(
            cuda,
            &mut ss.state,
            &scratch.proj,
            &ss.inject,
            hidden,
            streams,
            1,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stream_decoder_layers_inner(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    kv: &mut [Option<DeviceKv>],
    mut specache: Option<&mut SpecacheShared>,
    scratch: &mut Scratch,
    step_meta: &DeviceBuffer,
    head_mixer: &DeviceStreamMixer,
    output: &Resident,
    lm_head_screen: Option<(&crate::LmHeadScreen, bool)>,
    token: u32,
    pos: usize,
    rope_pos: usize,
    hidden: usize,
    _vocab: usize,
    rms_epsilon: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    graphs: Option<&mut GraphCache>,
    prepared_ngram: bool,
    mut taps: Option<&mut Vec<Vec<f32>>>,
    skip_head: bool,
) -> Result<bool, DeviceError> {
    if !prepared_ngram {
        prepare_ngram_rows(cuda, layers, token)?;
    }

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

    let use_segments = dev_meta.is_none()
        && taps.is_none()
        && cuda.profile_handle().is_none()
        && !mantle_engine::profile::enabled()
        && graphs.as_deref().is_some_and(GraphCache::segment_enabled);

    let defer_tail_wb = !layers.is_empty() && taps.is_none() && !skip_head;
    if use_segments {
        upload_step_meta(cuda, step_meta, token, pos, rope_pos)?;

        let graphs_ref = graphs.expect("checked above");
        let mut idx = 0usize;
        let mut pending_wb = false;
        while idx < layers.len() {
            if layer_segment_graphable(&layers[idx], kv, pos) {
                let mut end = idx + 1;
                while end < layers.len() && layer_segment_graphable(&layers[end], kv, pos) {
                    end += 1;
                }
                let key = SegmentGraphKey {
                    start: idx,
                    end,
                    pre_ffn_only: false,
                    pending_wb_in: pending_wb,
                    mode: int8_decode,
                    chunk_counts: attention_chunk_counts(&layers[idx..end], pos, cuda.sm_count()),
                    qsa_cap_blocks: qsa_cap_blocks_for_layers(&layers[idx..end], kv, pos),
                };
                graphs_ref.run_segment(cuda, key, |cuda| {
                    run_stream_layer_range(
                        cuda,
                        blas,
                        &mut layers[idx..end],
                        idx,
                        kv,
                        None,
                        scratch,
                        pos,
                        rope_pos,
                        hidden,
                        rms_epsilon,
                        attn_logit_softcap,
                        int8_decode,
                        Some(step_meta),
                        None,
                        None,
                        pending_wb,
                        defer_tail_wb,
                    )
                })?;
                pending_wb = defer_tail_wb;
                idx = end;
            } else if layer_pre_ffn_graphable(&layers[idx], kv, pos) {
                let key = SegmentGraphKey {
                    start: idx,
                    end: idx + 1,
                    pre_ffn_only: true,
                    pending_wb_in: pending_wb,
                    mode: int8_decode,
                    chunk_counts: attention_chunk_counts(
                        &layers[idx..idx + 1],
                        pos,
                        cuda.sm_count(),
                    ),
                    qsa_cap_blocks: qsa_cap_blocks_for_layers(&layers[idx..idx + 1], kv, pos),
                };
                let ffn_ready = {
                    let (cols, out_rht64) = ffn_stream_quant_spec(&layers[idx], int8_decode);
                    match (cols, out_rht64) {
                        (Some(c), true) => match &layers[idx].residual {
                            DeviceResidual::Streams { ffn, .. }
                                if c == hidden
                                    && mixer_supports_table_rht64_out(ffn, hidden, int8_decode) =>
                            {
                                Some(encode_rht64_ready(c))
                            }
                            _ => None,
                        },
                        (Some(c), false) if c == hidden => Some(c),
                        _ => None,
                    }
                };
                graphs_ref.run_segment(cuda, key, |cuda| {
                    let mut pb = pending_wb;
                    let _ = run_stream_layer_pre_ffn(
                        cuda,
                        blas,
                        &mut layers[idx],
                        idx,
                        kv,
                        None,
                        scratch,
                        pos,
                        rope_pos,
                        hidden,
                        streams,
                        rms_epsilon,
                        attn_logit_softcap,
                        int8_decode,
                        Some(step_meta),
                        None,
                        &mut pb,
                        true,
                    )?;
                    Ok(())
                })?;
                run_stream_layer_ffn(
                    cuda,
                    blas,
                    &mut layers[idx],
                    idx,
                    scratch,
                    hidden,
                    int8_decode,
                    ffn_ready,
                    Some(graphs_ref),
                )?;
                if !defer_tail_wb {
                    let ss = scratch
                        .streams
                        .as_mut()
                        .ok_or_else(|| shape("streams", "missing stream scratch"))?;
                    stream_write_back_rows(
                        cuda,
                        &mut ss.state,
                        &scratch.proj,
                        &ss.inject,
                        hidden,
                        streams,
                        1,
                    )?;
                }
                pending_wb = defer_tail_wb;
                idx += 1;
            } else {
                run_stream_layer_range(
                    cuda,
                    blas,
                    &mut layers[idx..idx + 1],
                    idx,
                    kv,
                    specache.as_deref_mut(),
                    scratch,
                    pos,
                    rope_pos,
                    hidden,
                    rms_epsilon,
                    attn_logit_softcap,
                    int8_decode,
                    None,
                    Some(graphs_ref),
                    None,
                    pending_wb,
                    defer_tail_wb,
                )?;
                pending_wb = defer_tail_wb;
                idx += 1;
            }
        }
    } else {
        run_stream_layer_range(
            cuda,
            blas,
            layers,
            0,
            kv,
            specache,
            scratch,
            pos,
            rope_pos,
            hidden,
            rms_epsilon,
            attn_logit_softcap,
            int8_decode,
            dev_meta,
            graphs,
            taps,
            false,
            defer_tail_wb,
        )?;
    }

    if skip_head {
        return Ok(false);
    }

    let lm_ready = {
        let _m = span!(
            cuda,
            Op::StreamMix,
            super::cost::stream_mix(head_mixer, hidden, defer_tail_wb),
            "head_stream_mix"
        );
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        mix_read_maybe_wb(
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
            lm_head_quantised_width_for_screen(output, int8_decode, lm_head_screen),
            defer_tail_wb.then_some(&scratch.proj),
            false,
        )?
    };

    run_lm_head(
        cuda,
        blas,
        int8_decode,
        output,
        lm_head_screen,
        scratch,
        lm_ready,
        lm_head_multiplier,
        final_logit_softcap,
    )
}
