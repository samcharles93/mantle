//! Parallel residual streams (hyper-connections) in the shared decoder.
//!
//! A stream model keeps `streams` copies of the `hidden`-wide residual in
//! `StreamScratch::state`. Each sublayer reads a mix of the normalised streams
//! into `Scratch::norm`, exactly where a single-stream layer leaves its normed
//! input, and its output in `Scratch::attn_proj` or `Scratch::norm2` is
//! written back into every stream with a per-stream weight. The sublayers
//! themselves (DeltaNet, attention, the routed block) are the shared ones.
//! A hashed n-gram embedding block, when a layer has one, adds into the
//! streams before the layer reads them.

use mantle_ops::activations::{exact_sigmoid, exact_silu};
use mantle_ops::conv::causal_conv_step;
use mantle_ops::norm::rms_norm_grouped;
use mantle_ops::streams::{
    stream_inject_weights, stream_mix_activation, stream_mix_reduce, stream_write_back,
};

use super::{
    ForwardError, Model, Scratch, check_mat, check_vec, embed_row, matvec, quant_blocks_of,
    shape_error,
};
use crate::prefill::project_rows;
use crate::runtime::{HeadInput, Instance, NgramEmbedding, Residual, StreamMixer};

/// Widths of the stream buffers; all zero for a single-stream model.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StreamDims {
    pub(crate) streams: usize,
    pub(crate) rank: usize,
    /// Widest n-gram embedding (`heads * head_dim`), zero without one.
    pub(crate) ngram_embed: usize,
}

impl StreamDims {
    fn width(&self, hidden: usize) -> usize {
        self.streams * hidden
    }
}

/// Buffers for the stream path, empty for a single-stream model.
#[derive(Default)]
pub(crate) struct StreamScratch {
    /// The residual streams, `[streams * hidden]`.
    pub(crate) state: Vec<f32>,
    /// The grouped-normalised streams of the current mixer read.
    normed: Vec<f32>,
    /// The low-rank mix, `[rank]`.
    low: Vec<f32>,
    /// The per-stream gates, `[streams * hidden]`.
    up: Vec<f32>,
    /// The current sublayer's write-back weights, `[streams]`.
    inject: Vec<f32>,
    /// N-gram block buffers: the gathered rows, the per-stream keys, the
    /// value, the gated value, and its normalised and convolved copies.
    ngram_rows: Vec<f32>,
    ngram_key: Vec<f32>,
    ngram_value: Vec<f32>,
    ngram_gated: Vec<f32>,
    ngram_normed: Vec<f32>,
    ngram_conv: Vec<f32>,
}

impl StreamScratch {
    pub(crate) fn new(dims: &StreamDims, hidden: usize) -> Self {
        if dims.streams == 0 {
            return Self::default();
        }
        let width = dims.width(hidden);
        let ngram = |len: usize| {
            if dims.ngram_embed > 0 {
                vec![0.0; len]
            } else {
                Vec::new()
            }
        };
        Self {
            state: vec![0.0; width],
            normed: vec![0.0; width],
            low: vec![0.0; dims.rank],
            up: vec![0.0; width],
            inject: vec![0.0; dims.streams],
            ngram_rows: ngram(dims.ngram_embed),
            ngram_key: ngram(width),
            ngram_value: ngram(hidden),
            ngram_gated: ngram(width),
            ngram_normed: ngram(width),
            ngram_conv: ngram(width),
        }
    }
}

/// Which sublayer a mixer read or write-back belongs to.
#[derive(Clone, Copy)]
pub(crate) enum Sublayer {
    Attn,
    Ffn,
}

fn check_mixer(
    mixer: &StreamMixer,
    streams: usize,
    hidden: usize,
    inject: bool,
    what: &str,
    quant_blocks: &mut usize,
) -> Result<usize, ForwardError> {
    if mixer.streams != streams {
        return Err(shape_error(
            what,
            format!("mixer has {} streams, the model {streams}", mixer.streams),
        ));
    }
    let width = streams * hidden;
    let rank = mixer.down.rows();
    check_vec(&mixer.norm, width, what)?;
    check_mat(&mixer.down, rank, width, what)?;
    check_mat(&mixer.up, width, rank, what)?;
    match (&mixer.inject, inject) {
        (Some(weight), true) => check_mat(weight, streams, width, what)?,
        (None, false) => {}
        (Some(_), false) => {
            return Err(shape_error(what, "the head mixer writes nothing back"));
        }
        (None, true) => return Err(shape_error(what, "a sublayer mixer needs inject weights")),
    }
    for weight in [&mixer.down, &mixer.up]
        .into_iter()
        .chain(mixer.inject.as_ref())
    {
        *quant_blocks = (*quant_blocks).max(quant_blocks_of(weight)?);
    }
    Ok(rank)
}

fn check_ngram(
    block: &NgramEmbedding,
    width: usize,
    hidden: usize,
    what: &str,
    quant_blocks: &mut usize,
) -> Result<usize, ForwardError> {
    let heads = (block.ngram_size - 1) * block.heads_per_ngram;
    let embed = heads * block.head_dim;
    if block.head_sizes.len() != heads
        || block.head_offsets.len() != heads
        || block.multipliers.len() != block.ngram_size
        || block.history.len() + 1 != block.ngram_size
    {
        return Err(shape_error(
            what,
            "hash parameters disagree with the n-gram size",
        ));
    }
    check_mat(&block.key_proj, width, embed, what)?;
    check_mat(&block.value_proj, hidden, embed, what)?;
    for norm in [&block.norm_key, &block.norm_query, &block.norm_conv] {
        check_vec(norm, width, what)?;
    }
    if block.conv.rows != width || block.conv.cols == 0 {
        return Err(shape_error(
            what,
            "conv taps disagree with the stream width",
        ));
    }
    for weight in [&block.key_proj, &block.value_proj] {
        *quant_blocks = (*quant_blocks).max(quant_blocks_of(weight)?);
    }
    Ok(embed)
}

/// Validates the stream mixers and n-gram blocks, and refuses single-stream
/// features that have no meaning across streams.
pub(super) fn validate_streams(
    instance: &Instance,
    hidden: usize,
    quant_blocks: &mut usize,
) -> Result<StreamDims, ForwardError> {
    let HeadInput::Streams(head) = &instance.head_input else {
        if let Some(index) = instance
            .layers
            .iter()
            .position(|layer| matches!(layer.residual, Residual::Streams { .. }))
        {
            return Err(shape_error(
                &format!("layer {index}"),
                "a stream layer in a model whose head reads one stream",
            ));
        }
        return Ok(StreamDims::default());
    };
    let streams = head.streams;
    if streams < 2 {
        return Err(shape_error(
            "output head",
            "a stream model needs two or more streams",
        ));
    }
    let width = streams * hidden;
    let mut dims = StreamDims {
        streams,
        rank: check_mixer(head, streams, hidden, false, "head mixer", quant_blocks)?,
        ngram_embed: 0,
    };
    for (index, layer) in instance.layers.iter().enumerate() {
        let what = format!("layer {index}");
        let Residual::Streams { attn, ffn } = &layer.residual else {
            return Err(shape_error(
                &what,
                "a single-stream layer in a stream model",
            ));
        };
        for mixer in [attn, ffn] {
            dims.rank = dims.rank.max(check_mixer(
                mixer,
                streams,
                hidden,
                true,
                &what,
                quant_blocks,
            )?);
        }
        let single_only = layer.post_attn_norm.is_some()
            || layer.post_ffn_norm.is_some()
            || layer.per_layer_input.is_some()
            || layer.mamba.is_some()
            || layer.round_activations_bf16
            || (layer.layer_scale != 0.0 && layer.layer_scale != 1.0);
        if single_only {
            return Err(shape_error(
                &what,
                "post norms, layer scales, Mamba and per-layer inputs are single-stream only",
            ));
        }
        if let Some(block) = &layer.ngram_embed {
            dims.ngram_embed =
                dims.ngram_embed
                    .max(check_ngram(block, width, hidden, &what, quant_blocks)?);
        }
    }
    Ok(dims)
}

/// One mixer read: normalise the streams, mix them into `out` (`[hidden]`)
/// and, when the mixer writes back, leave the per-stream weights in
/// `scratch.inject`.
fn mix_read(
    mixer: &StreamMixer,
    streams: &mut StreamScratch,
    out: &mut [f32],
    hidden: usize,
    eps: f32,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let count = mixer.streams;
    let width = count * hidden;
    let rank = mixer.down.rows();
    let StreamScratch {
        state,
        normed,
        low,
        up,
        inject,
        ..
    } = streams;
    rms_norm_grouped(
        &mut normed[..width],
        &state[..width],
        &mixer.norm.values,
        hidden,
        eps,
    );
    matvec(
        &mut low[..rank],
        &mixer.down,
        &normed[..width],
        quant_q16,
        quant_scales,
    )?;
    stream_mix_activation(&mut low[..rank], count);
    matvec(
        &mut up[..width],
        &mixer.up,
        &low[..rank],
        quant_q16,
        quant_scales,
    )?;
    stream_mix_reduce(&mut out[..hidden], &up[..width], &normed[..width], count)
        .map_err(|message| shape_error(&mixer.norm.name, message))?;
    if let Some(weight) = &mixer.inject {
        matvec(
            &mut inject[..count],
            weight,
            &normed[..width],
            quant_q16,
            quant_scales,
        )?;
        stream_inject_weights(&mut inject[..count]);
    }
    Ok(())
}

/// Row-batched stream buffers: `rows` positions of the grouped-normalised
/// streams, the low-rank mix, the per-stream gates and the write-back weights.
pub(crate) struct MixRows<'a> {
    pub(crate) normed: &'a mut [f32],
    pub(crate) low: &'a mut [f32],
    pub(crate) up: &'a mut [f32],
    pub(crate) inject: &'a mut [f32],
}

/// [`mix_read`] for `rows` positions at once: the low-rank and inject
/// projections run over every row in one batched projection, the norms and
/// activations per row. `state` holds each row's streams and `out` receives
/// each row's sublayer input; the write-back weights land in `bufs.inject`,
/// `streams` per row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_read_rows(
    mixer: &StreamMixer,
    state: &[f32],
    out: &mut [f32],
    bufs: MixRows<'_>,
    rows: usize,
    hidden: usize,
    eps: f32,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let count = mixer.streams;
    let width = count * hidden;
    let rank = mixer.down.rows();
    let MixRows {
        normed,
        low,
        up,
        inject,
    } = bufs;
    if state.len() < rows * width
        || out.len() < rows * hidden
        || normed.len() < rows * width
        || low.len() < rows * rank
        || up.len() < rows * width
        || (mixer.inject.is_some() && inject.len() < rows * count)
    {
        return Err(shape_error(
            &mixer.norm.name,
            "stream batch scratch is too small",
        ));
    }
    for r in 0..rows {
        rms_norm_grouped(
            &mut normed[r * width..(r + 1) * width],
            &state[r * width..(r + 1) * width],
            &mixer.norm.values,
            hidden,
            eps,
        );
    }
    let normed = &normed[..rows * width];
    project_rows(
        &mut low[..rows * rank],
        &mixer.down,
        normed,
        rows,
        quant_q16,
        quant_scales,
    )?;
    for row in low[..rows * rank].chunks_exact_mut(rank) {
        stream_mix_activation(row, count);
    }
    project_rows(
        &mut up[..rows * width],
        &mixer.up,
        &low[..rows * rank],
        rows,
        quant_q16,
        quant_scales,
    )?;
    for r in 0..rows {
        stream_mix_reduce(
            &mut out[r * hidden..(r + 1) * hidden],
            &up[r * width..(r + 1) * width],
            &normed[r * width..(r + 1) * width],
            count,
        )
        .map_err(|message| shape_error(&mixer.norm.name, message))?;
    }
    if let Some(weight) = &mixer.inject {
        project_rows(
            &mut inject[..rows * count],
            weight,
            normed,
            rows,
            quant_q16,
            quant_scales,
        )?;
        for row in inject[..rows * count].chunks_exact_mut(count) {
            stream_inject_weights(row);
        }
    }
    Ok(())
}

impl Model {
    /// Every stream starts as the embedded token.
    pub(super) fn embed_streams(&mut self) {
        let hidden = self.dims.hidden;
        let Scratch { x, streams, .. } = &mut self.scratch;
        for stream in streams.state.chunks_exact_mut(hidden) {
            stream.copy_from_slice(&x[..hidden]);
        }
    }

    /// Whether the residual is held as parallel streams.
    pub(super) fn has_streams(&self) -> bool {
        self.dims.streams.streams > 0
    }

    /// The residual as the trace and taps see it: the streams, or `x`.
    pub(super) fn residual_view(&self) -> &[f32] {
        if self.has_streams() {
            &self.scratch.streams.state
        } else {
            &self.scratch.x
        }
    }

    /// Reads the sublayer input from the streams into `scratch.norm`.
    pub(super) fn stream_read(
        &mut self,
        index: usize,
        sublayer: Sublayer,
    ) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let eps = self.instance.rms_epsilon;
        let Residual::Streams { attn, ffn } = &self.instance.layers[index].residual else {
            return Err(shape_error(&format!("layer {index}"), "no streams to read"));
        };
        let mixer = match sublayer {
            Sublayer::Attn => attn,
            Sublayer::Ffn => ffn,
        };
        let Scratch {
            norm,
            streams,
            quant_q16,
            quant_scales,
            ..
        } = &mut self.scratch;
        mix_read(mixer, streams, norm, hidden, eps, quant_q16, quant_scales)
    }

    /// Writes the sublayer output (`attn_proj` after attention, `norm2`
    /// after the FFN) back into every stream.
    pub(super) fn stream_write(&mut self, sublayer: Sublayer) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let Scratch {
            attn_proj,
            norm2,
            streams,
            ..
        } = &mut self.scratch;
        let out = match sublayer {
            Sublayer::Attn => &attn_proj[..hidden],
            Sublayer::Ffn => &norm2[..hidden],
        };
        let count = self.dims.streams.streams;
        stream_write_back(&mut streams.state, out, &streams.inject[..count])
            .map_err(|message| shape_error("stream write-back", message))
    }

    /// Reduces the streams to the head's input in `scratch.norm`.
    pub(super) fn stream_head(&mut self) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let eps = self.instance.rms_epsilon;
        let HeadInput::Streams(mixer) = &self.instance.head_input else {
            return Err(shape_error("output head", "no head mixer"));
        };
        let Scratch {
            norm,
            streams,
            quant_q16,
            quant_scales,
            ..
        } = &mut self.scratch;
        mix_read(mixer, streams, norm, hidden, eps, quant_q16, quant_scales)
    }

    /// Adds layer `index`'s n-gram block into the streams for `token`, then
    /// advances the block's history and conv state.
    pub(super) fn ngram_inject(&mut self, index: usize, token: i64) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let eps = self.instance.rms_epsilon;
        let Model {
            instance, scratch, ..
        } = self;
        let Some(block) = instance.layers[index].ngram_embed.as_deref_mut() else {
            return Ok(());
        };
        let Scratch {
            streams,
            quant_q16,
            quant_scales,
            ..
        } = scratch;
        // The block reads and writes the streams beside the other stream
        // buffers, so the state is moved out for the call; no copy is made.
        let mut state = std::mem::take(&mut streams.state);
        let result = ngram_add(
            block,
            NgramInput {
                index,
                token,
                hidden,
                eps,
            },
            &mut state,
            streams,
            quant_q16,
            quant_scales,
        );
        streams.state = state;
        result
    }
}

/// Which position an n-gram block reads: its layer, its token, and the model
/// widths.
#[derive(Clone, Copy)]
pub(crate) struct NgramInput {
    pub(crate) index: usize,
    pub(crate) token: i64,
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
}

/// Adds an n-gram block into one position's streams (`state`,
/// `[streams * hidden]`), then advances the block's history and conv state.
/// `bufs` lends its n-gram and `normed` buffers; its own `state` is not read.
/// The token path and the batched prompt path both run it, one position at a
/// time, because the history and the conv are sequential in the token.
pub(crate) fn ngram_add(
    block: &mut NgramEmbedding,
    input: NgramInput,
    state: &mut [f32],
    bufs: &mut StreamScratch,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let NgramInput {
        index,
        token,
        hidden,
        eps,
    } = input;
    let what = format!("layer {index} n-gram");
    let count = block.norm_key.values.len() / hidden;
    let width = count * hidden;
    let heads = block.head_sizes.len();
    let embed = heads * block.head_dim;
    if state.len() < width {
        return Err(shape_error(
            &what,
            "stream state is narrower than the block",
        ));
    }
    let StreamScratch {
        normed,
        ngram_rows: rows_out,
        ngram_key,
        ngram_value,
        ngram_gated,
        ngram_normed,
        ngram_conv,
        ..
    } = bufs;

    let mut rows = Vec::with_capacity(heads);
    block.hash_rows(token, &mut rows);
    for (head, &row) in rows.iter().enumerate() {
        let row = usize::try_from(row).map_err(|_| shape_error(&what, "negative row"))?;
        let shard = block
            .shards
            .get(row / block.shard_rows)
            .ok_or_else(|| shape_error(&what, format!("row {row} is past the table")))?;
        let dst = &mut rows_out[head * block.head_dim..(head + 1) * block.head_dim];
        embed_row(shard, row % block.shard_rows, dst)?;
    }

    let emb = &rows_out[..embed];
    matvec(
        &mut ngram_key[..width],
        &block.key_proj,
        emb,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut ngram_value[..hidden],
        &block.value_proj,
        emb,
        quant_q16,
        quant_scales,
    )?;
    // Keys normalised in place through the conv buffer, which is free
    // until the convolution.
    ngram_conv[..width].copy_from_slice(&ngram_key[..width]);
    rms_norm_grouped(
        &mut ngram_key[..width],
        &ngram_conv[..width],
        &block.norm_key.values,
        hidden,
        eps,
    );
    rms_norm_grouped(
        &mut normed[..width],
        &state[..width],
        &block.norm_query.values,
        hidden,
        eps,
    );
    let scale = (hidden as f32).sqrt();
    for s in 0..count {
        let range = s * hidden..(s + 1) * hidden;
        let dot: f32 = ngram_key[range.clone()]
            .iter()
            .zip(&normed[range.clone()])
            .map(|(k, q)| k * q)
            .sum();
        let gate = dot / scale;
        // A signed square root that keeps the gate away from zero's
        // infinite slope; zero stays zero.
        let gate = gate.abs().max(1e-6).sqrt() * gate.signum() * f32::from(gate != 0.0);
        let weight = exact_sigmoid(gate);
        for (dst, &value) in ngram_gated[range].iter_mut().zip(&ngram_value[..hidden]) {
            *dst = weight * value;
        }
    }
    rms_norm_grouped(
        &mut ngram_normed[..width],
        &ngram_gated[..width],
        &block.norm_conv.values,
        hidden,
        eps,
    );
    causal_conv_step(
        &mut ngram_conv[..width],
        &ngram_normed[..width],
        &block.conv.data,
        &mut block.conv_state,
        width,
        block.conv.cols,
        block.conv_dilation,
    )
    .map_err(|message| shape_error(&what, message))?;
    for i in 0..width {
        state[i] += ngram_gated[i] + exact_silu(ngram_conv[i]);
    }

    block.advance_history(token);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(history: &[i64]) -> NgramEmbedding {
        NgramEmbedding {
            ngram_size: 3,
            heads_per_ngram: 2,
            eos_token: 1,
            multipliers: vec![3, 5, 7],
            head_offsets: vec![0, 97, 198, 301],
            head_sizes: vec![97, 101, 103, 107],
            shards: Vec::new(),
            shard_rows: 102,
            head_dim: 8,
            key_proj: crate::runtime::Weight::Dense {
                name: String::new(),
                mat: crate::model::Mat::from_owned(1, 1, mcf::DType::F32, vec![0; 4]).expect("mat"),
            },
            value_proj: crate::runtime::Weight::Dense {
                name: String::new(),
                mat: crate::model::Mat::from_owned(1, 1, mcf::DType::F32, vec![0; 4]).expect("mat"),
            },
            norm_key: crate::runtime::LoadedVec {
                name: String::new(),
                dtype: mcf::DType::F32,
                values: Vec::new(),
            },
            norm_query: crate::runtime::LoadedVec {
                name: String::new(),
                dtype: mcf::DType::F32,
                values: Vec::new(),
            },
            norm_conv: crate::runtime::LoadedVec {
                name: String::new(),
                dtype: mcf::DType::F32,
                values: Vec::new(),
            },
            conv: crate::runtime::ConvKernel {
                name: String::new(),
                dtype: mcf::DType::F32,
                rows: 0,
                cols: 0,
                data: Vec::new(),
            },
            conv_dilation: 3,
            history: history.to_vec(),
            conv_state: Vec::new(),
        }
    }

    fn expected(context: [i64; 3]) -> Vec<i64> {
        let bigram = (context[0] * 3) ^ (context[1] * 5);
        let trigram = bigram ^ (context[2] * 7);
        vec![
            bigram.rem_euclid(97),
            97 + bigram.rem_euclid(101),
            198 + trigram.rem_euclid(103),
            301 + trigram.rem_euclid(107),
        ]
    }

    #[test]
    fn rows_hash_the_current_token_and_its_history() {
        let mut rows = Vec::new();
        // History is oldest first: 40 two back, 20 one back.
        block(&[40, 20]).hash_rows(9, &mut rows);
        assert_eq!(rows, expected([9, 20, 40]));
    }

    #[test]
    fn an_eos_cuts_the_history_behind_it() {
        let mut rows = Vec::new();
        // EOS one back: the token two back belongs to the previous document.
        block(&[40, 1]).hash_rows(9, &mut rows);
        assert_eq!(rows, expected([9, 1, 1]));
        // EOS two back is itself kept; nothing lies behind it in the window.
        block(&[1, 20]).hash_rows(9, &mut rows);
        assert_eq!(rows, expected([9, 20, 1]));
        // Ignoring the cut would hash the stale token.
        assert_ne!(expected([9, 1, 40]), expected([9, 1, 1]));
    }
}
