//! Per-token forward entry points, embedding lookup, output head and decoder layer.

use super::{
    ForwardError, Model, ResidualTarget, STREAMS_REFUSED, Scratch, Sublayer, add_residual,
    apply_post_residual, attention, delta_net, embed_row, exact_gelu_tanh_f64, exact_silu_f64, ffn,
    finish_logits, gdp_layer, mamba, matvec, matvec_group, moe, residual_scale, round_bf16,
    round_bf16_in_place, scale_embeddings, shape_error, short_conv, streams, unsupported,
    validate_prompt_embeds, zaya_moe_layer,
};

use mantle_ops::cca::{affine_residual_mix, affine_scale_bias};
use mantle_ops::elementwise::add;
use mantle_ops::norm::rms_norm;

use crate::prefill::PrefillStats;
use crate::profile::{self, Phase};
use crate::runtime::TraceSink;

/// A loaded dense decoder plus its reusable per-token state.
impl Model {
    /// Run one autoregressive step and return an owned copy of the logits.
    pub fn forward_token(&mut self, tok: i32) -> Result<Vec<f32>, ForwardError> {
        self.run_token::<dyn TraceSink>(tok, None, None)
    }

    /// `forward_token` with the position's input row supplied instead of read
    /// from the token embedding, which is how a projected media row reaches the
    /// decoder.
    pub fn forward_token_with_embed(
        &mut self,
        tok: i32,
        input: &[f32],
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token::<dyn TraceSink>(tok, None, Some(input))
    }

    /// One autoregressive step without the output head: the residual stream,
    /// the caches and the position all advance exactly as [`Self::forward_token`]
    /// leaves them, and the vocabulary projection is not run.
    ///
    /// [`Self::prefill`] uses it for every prompt position whose logits are
    /// thrown away. `input` replaces the position's row when it is `Some`, the
    /// same contract as [`Self::forward_token_with_embed`].
    pub(crate) fn forward_token_no_logits(
        &mut self,
        tok: i32,
        input: Option<&[f32]>,
        prefetch_engram: bool,
    ) -> Result<(), ForwardError> {
        self.forward_token_no_logits_with_rope(tok, input, prefetch_engram, self.rope_delta, None)
    }

    /// One autoregressive step with optional pre-prefetched engram lookahead,
    /// used by the sequential `prefill` fallback on its final prompt token so
    /// a 64-token lookahead window does not re-issue a 1-token prefetch.
    pub(crate) fn forward_token_for_prefill(
        &mut self,
        tok: i32,
        input: Option<&[f32]>,
        prefetch_engram: bool,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
    ) -> Result<Vec<f32>, ForwardError> {
        let _token = profile::scope(Phase::Token);
        self.run_token_inner::<dyn TraceSink>(
            tok,
            None,
            input,
            true,
            prefetch_engram,
            rope_delta,
            pos_3d,
        )?;
        Ok(self.copy_logits())
    }

    pub(crate) fn forward_token_no_logits_with_rope(
        &mut self,
        tok: i32,
        input: Option<&[f32]>,
        prefetch_engram: bool,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
    ) -> Result<(), ForwardError> {
        let _token = profile::scope(Phase::Token);
        self.run_token_inner::<dyn TraceSink>(
            tok,
            None,
            input,
            false,
            prefetch_engram,
            rope_delta,
            pos_3d,
        )
    }

    /// Advance the model through a prompt and return the logits of the final
    /// position.
    ///
    /// Eligible dense and LFM2/LFM3-hybrid models run the prompt as chunks of
    /// at most [`Self::max_batch`] positions through the batched GEMM path.
    /// Everything the gate refuses, and any single token, falls through to the
    /// exact per-token path.
    ///
    /// The KV cache, the short-conv state and the position end where a
    /// token-by-token pass would leave them. On BF16 weights longer than the
    /// 16-row small-batch threshold the batched path is not bit-identical to
    /// the token-by-token path because the two projection kernels differ in
    /// summation order.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<Vec<f32>, ForwardError> {
        crate::prefill::prefill(self, tokens, None)
    }

    /// `prefill` with per-position input rows.
    ///
    /// `embeds` is parallel to `tokens`: `Some(row)` replaces the token
    /// embedding at that position and `None` keeps it, which is how the media
    /// rows a tower projects are spliced into the prompt. A row count or a row
    /// width that disagrees with the prompt is refused before any position
    /// runs, so a splice that lost a position cannot fall back to text.
    pub fn prefill_embeds(
        &mut self,
        tokens: &[i32],
        embeds: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, ForwardError> {
        validate_prompt_embeds(self.dims.hidden, tokens, embeds)?;
        crate::prefill::prefill(self, tokens, Some(embeds))
    }

    /// Prefill a pre-expanded multimodal prompt, applying 3D MRoPE positions
    /// when present and recording `rope_delta` for subsequent 1D decode steps.
    pub fn prefill_multimodal(
        &mut self,
        prompt: &crate::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, ForwardError> {
        validate_prompt_embeds(self.dims.hidden, &prompt.tokens, &prompt.embeds)?;
        if prompt.bidirectional_image_attn {
            return Err(unsupported(
                "prefill_multimodal",
                "bidirectional image attention is not supported by this decoder",
            ));
        }
        if let Some(pos3d) = &prompt.positions_3d {
            if pos3d.len() != prompt.tokens.len() {
                return Err(shape_error(
                    "prompt positions_3d",
                    format!(
                        "{} position(s) for {} token(s)",
                        pos3d.len(),
                        prompt.tokens.len()
                    ),
                ));
            }
            if self.instance.mrope.is_none() {
                return Err(unsupported(
                    "prefill_multimodal",
                    "prompt carries 3D MRoPE positions, but the loaded model has no mrope_section",
                ));
            }
            if self.pos != 0 {
                return Err(unsupported(
                    "prefill_multimodal",
                    "3D MRoPE multimodal prefill must start at position 0",
                ));
            }
        }
        let logits = crate::prefill::prefill_multimodal(self, prompt)?;
        if prompt.positions_3d.is_some() || prompt.rope_delta != 0 {
            self.rope_delta = prompt.rope_delta;
            self.multimodal_prefill_end = self.pos;
        }
        Ok(logits)
    }

    /// Whether a causal batch of `n` tokens would run the batched path.
    pub fn can_batch(&self, n: usize) -> bool {
        crate::prefill::can_batch(self, n)
    }

    /// Every position's logits, in order. Batched when eligible, otherwise the
    /// exact per-token loop.
    pub fn forward_tokens(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>, ForwardError> {
        crate::prefill::forward_tokens(self, tokens)
    }

    /// Describe the most recent [`Self::prefill`] call: whether it ran
    /// batched, how many chunks it used, and why it fell back when it did.
    pub fn prefill_stats(&self) -> &PrefillStats {
        &self.prefill_stats
    }

    /// Number of [`Self::prefill`] calls that took the per-token fallback.
    /// This is the non-silent report for unsupported layer kinds and dtypes.
    pub fn prefill_fallback_count(&self) -> u64 {
        self.prefill_fallbacks
    }

    /// Number of vocabulary projections this model has run. A prompt reports
    /// one per prefill, whatever its length, because only the final position's
    /// logits are kept.
    pub fn lm_head_runs(&self) -> u64 {
        self.lm_head_runs
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// `forward_token` plus a tap after the embedding output (`layer == -1`)
    /// and after every decoder layer.
    ///
    /// The tap reads the residual the layer already produced, so enabling it
    /// cannot change a numeric result.
    pub fn forward_token_with_taps(
        &mut self,
        tok: i32,
        tap: &mut dyn FnMut(i32, &[f32]),
    ) -> Result<Vec<f32>, ForwardError> {
        let mut sink = HiddenTapSink(tap);
        self.run_token(tok, Some(&mut sink), None)
    }

    /// `forward_token` plus per-token trace captures: hidden states, attention
    /// outputs, FFN outputs and post-FFN residuals.
    ///
    /// Same read-only contract as [`Self::forward_token_with_taps`]. A sink
    /// that records nothing leaves the arithmetic and the timing of the token
    /// path alone; see [`TraceSink`].
    pub fn forward_token_with_trace(
        &mut self,
        tok: i32,
        trace: &mut dyn TraceSink,
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token(tok, Some(trace), None)
    }

    fn copy_logits(&self) -> Vec<f32> {
        let _clone = profile::scope(Phase::LogitsClone);
        self.scratch.logits.clone()
    }

    pub(super) fn run_token_for_sampling(
        &mut self,
        tok: i32,
    ) -> Result<&mut Vec<f32>, ForwardError> {
        let _token = profile::scope(Phase::Token);
        self.run_token_inner::<dyn TraceSink>(tok, None, None, true, true, self.rope_delta, None)?;
        Ok(&mut self.scratch.logits)
    }

    /// The token loop with the output head. `trace` is `None` for the plain
    /// path and `input` replaces the position's input row when it is `Some`.
    fn run_token<T: TraceSink + ?Sized>(
        &mut self,
        tok: i32,
        trace: Option<&mut T>,
        input: Option<&[f32]>,
    ) -> Result<Vec<f32>, ForwardError> {
        let _token = profile::scope(Phase::Token);
        self.run_token_inner(tok, trace, input, true, true, self.rope_delta, None)?;
        Ok(self.copy_logits())
    }

    /// The token loop. `trace` is the only capture switch: `None` costs one
    /// test per capture site and no other work. `want_logits` false skips the
    /// output norm and the vocabulary projection.
    #[allow(clippy::too_many_arguments)]
    fn run_token_inner<T: TraceSink + ?Sized>(
        &mut self,
        tok: i32,
        mut trace: Option<&mut T>,
        input: Option<&[f32]>,
        want_logits: bool,
        prefetch_engram: bool,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
    ) -> Result<(), ForwardError> {
        if tok < 0 || tok as usize >= self.dims.vocab {
            return Err(ForwardError::TokenOutOfRange {
                token: tok,
                vocab: self.dims.vocab,
            });
        }
        let pos = self.pos;
        if pos >= self.instance.max_context {
            return Err(ForwardError::ContextExceeded {
                pos,
                max: self.instance.max_context,
            });
        }

        if prefetch_engram && self.config.engram_prefetch && self.dims.streams.ngram_embed > 0 {
            streams::prefetch_engram_rows_with_buf(
                &self.instance,
                &[tok],
                &mut self.scratch.streams,
            );
        }
        self.hidden_taps.reset_rows();
        {
            let _embed = profile::scope(Phase::Embed);
            self.embed(tok as usize, input)?;
            if self.has_streams() {
                self.embed_streams();
            }
        }
        self.store_tap(-1);
        if let Some(trace) = trace.as_deref_mut() {
            trace.hidden_state(-1, self.residual_view());
        }

        let eps = self.instance.rms_epsilon;
        if let Some(lp) = &mut self.latent_loop {
            let _layers = profile::scope(Phase::Layers);
            lp.run_stages(&self.instance, &mut self.scratch, pos, trace.as_deref_mut())?;
        } else if super::mistral5::is_mistral5_instance(&self.instance) {
            let _layers = profile::scope(Phase::Layers);
            super::mistral5::run_mistral5_layers(
                &mut self.instance,
                &mut self.scratch,
                pos,
                trace.as_deref_mut(),
            )?;
        } else {
            let _layers = profile::scope(Phase::Layers);
            for index in 0..self.instance.layers.len() {
                self.decoder_layer(
                    index,
                    tok,
                    pos,
                    rope_delta,
                    pos_3d,
                    eps,
                    trace.as_deref_mut(),
                )?;
                self.store_tap(index as i32);
                if let Some(trace) = trace.as_deref_mut() {
                    trace.hidden_state(index as i32, self.residual_view());
                }
            }
        }

        if want_logits {
            self.output_head()?;
        }
        self.pos += 1;
        Ok(())
    }

    /// Record the residual stream as row 0 of `layer`'s tap slot. Read-only: it
    /// cannot change a numeric result.
    fn store_tap(&mut self, layer: i32) {
        let Model {
            hidden_taps,
            scratch,
            ..
        } = self;
        let slot = hidden_taps.slot_for(layer);
        if slot >= 0 {
            hidden_taps.store_row(slot, 0, &scratch.x);
        }
    }

    fn embed(&mut self, tok: usize, input: Option<&[f32]>) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        {
            let Model {
                instance, scratch, ..
            } = self;
            match input {
                Some(row) => {
                    if row.len() != hidden {
                        return Err(shape_error(
                            "input embed",
                            format!("row is {} wide, want {hidden}", row.len()),
                        ));
                    }
                    scratch.x[..hidden].copy_from_slice(row);
                }
                None => {
                    embed_row(&instance.embeddings, tok, &mut scratch.x[..hidden])?;
                    if let Some(norm) = &instance.embedding_norm {
                        rms_norm(
                            &mut scratch.norm[..hidden],
                            &scratch.x[..hidden],
                            &norm.values,
                            instance.rms_epsilon,
                        );
                        scratch.x[..hidden].copy_from_slice(&scratch.norm[..hidden]);
                    }
                }
            }
        }
        scale_embeddings(
            &mut self.scratch.x[..hidden],
            &self.config,
            self.instance.mu_p_scale,
        );
        if let Some(affine) = &self.instance.input_affine {
            affine_scale_bias(
                &mut self.scratch.norm[..hidden],
                &self.scratch.x[..hidden],
                &affine.scale.values,
                &affine.bias.values,
            );
            self.scratch.x[..hidden].copy_from_slice(&self.scratch.norm[..hidden]);
        }
        if self.instance.per_layer_inputs.is_some() {
            self.prepare_per_layer_inputs(tok)?;
        }
        Ok(())
    }

    /// Project the scaled embedding into the per-layer input space, add the
    /// per-layer token embedding, and scale.
    fn prepare_per_layer_inputs(&mut self, tok: usize) -> Result<(), ForwardError> {
        let Model {
            instance, scratch, ..
        } = self;
        let Some(per_layer) = &instance.per_layer_inputs else {
            return Ok(());
        };
        let hidden = instance.config.embedding_length;
        let eps = instance.rms_epsilon;
        let total = per_layer.total_size();
        let per_layer_hidden = per_layer.hidden_size;
        let embedding_scale = per_layer.embedding_scale;
        let projection_scale = per_layer.projection_scale;
        let input_scale = per_layer.input_scale;
        let Scratch {
            x,
            quant_q16,
            quant_scales,
            per_layer_proj,
            per_layer_tok,
            per_layer_input,
            ..
        } = scratch;
        matvec(
            &mut per_layer_proj[..total],
            &per_layer.projection,
            &x[..hidden],
            quant_q16,
            quant_scales,
        )?;
        embed_row(&per_layer.embeddings, tok, &mut per_layer_tok[..total])?;
        if embedding_scale != 1.0 {
            for value in &mut per_layer_tok[..total] {
                *value *= embedding_scale;
            }
        }
        if projection_scale != 1.0 {
            for value in &mut per_layer_proj[..total] {
                *value *= projection_scale;
            }
        }
        for layer_index in 0..per_layer.layer_count {
            let start = layer_index * per_layer_hidden;
            let end = start + per_layer_hidden;
            rms_norm(
                &mut per_layer_input[start..end],
                &per_layer_proj[start..end],
                &per_layer.projection_norm.values,
                eps,
            );
            for i in start..end {
                per_layer_input[i] += per_layer_tok[i];
            }
            if input_scale != 1.0 {
                for value in &mut per_layer_input[start..end] {
                    *value *= input_scale;
                }
            }
        }
        Ok(())
    }

    /// Computes only the output head's normalized input and records it for an
    /// active activation capture session, without running the vocabulary matvec.
    pub(crate) fn record_output_head_tap(&mut self) -> Result<(), ForwardError> {
        let eps = self.instance.rms_epsilon;
        let hidden = self.dims.hidden;
        match self.instance.head_input.norm() {
            Some(output_norm) => {
                let Scratch { x, norm, .. } = &mut self.scratch;
                rms_norm(&mut norm[..hidden], &x[..hidden], &output_norm.values, eps);
            }
            None => self.stream_head()?,
        }
        crate::taps::record(self.instance.output.name(), &self.scratch.norm[..hidden]);
        Ok(())
    }

    pub(super) fn output_head(&mut self) -> Result<(), ForwardError> {
        self.lm_head_runs += 1;
        let eps = self.instance.rms_epsilon;
        let hidden = self.dims.hidden;
        let vocab = self.dims.vocab;
        {
            let _norm = profile::scope(Phase::OutputNorm);
            match self.instance.head_input.norm() {
                Some(output_norm) => {
                    let Scratch { x, norm, .. } = &mut self.scratch;
                    rms_norm(&mut norm[..hidden], &x[..hidden], &output_norm.values, eps);
                }
                None => self.stream_head()?,
            }
        }
        let Model {
            instance,
            scratch,
            config,
            ..
        } = self;
        {
            let _head = profile::scope(Phase::LmHead);
            let Scratch {
                norm,
                logits,
                quant_q16,
                quant_scales,
                ..
            } = scratch;
            matvec(
                &mut logits[..vocab],
                &instance.output,
                &norm[..hidden],
                quant_q16,
                quant_scales,
            )?;
            finish_logits(config, &mut logits[..vocab]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decoder_layer<T: TraceSink + ?Sized>(
        &mut self,
        index: usize,
        tok: i32,
        pos: usize,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
        eps: f32,
        mut trace: Option<&mut T>,
    ) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let scale = residual_scale(&self.config);
        let round_bf16 = self.instance.layers[index].round_activations_bf16;

        let streams = self.has_streams();
        if self.instance.layers[index].ngram_embed.is_some() {
            self.ngram_inject(index, i64::from(tok))?;
        }
        {
            let _norm = profile::scope(Phase::AttnNorm);
            if streams {
                self.stream_read(index, Sublayer::Attn)?;
            } else {
                let layer = &self.instance.layers[index];
                let (attn_norm, _) = layer
                    .single_norms()
                    .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
                let Scratch { x, norm, .. } = &mut self.scratch;
                rms_norm(&mut norm[..hidden], &x[..hidden], &attn_norm.values, eps);
            }
        }

        let attn_in_scale = self.instance.config.attention_in_multiplier;
        let attn_out_scale = self.instance.config.attention_out_multiplier;
        let scale_in = attn_in_scale != 0.0 && attn_in_scale != 1.0;
        let scale_out = attn_out_scale != 0.0 && attn_out_scale != 1.0;
        let has_mamba = self.instance.layers[index].mamba.is_some();
        let attn_timer = profile::scope(Phase::Attention);
        if has_mamba {
            // For a Falcon-H1 layer, the Mamba block reads the unscaled normed
            // state, while the attention block reads it through
            // `attention_in_multiplier`. The two outputs are scaled by
            // `attention_out_multiplier`, added, and the sum becomes the
            // residual branch.
            mamba(&mut self.instance, &mut self.scratch, index)?;
        }
        if scale_in {
            for value in &mut self.scratch.norm[..hidden] {
                *value *= attn_in_scale;
            }
        }
        if has_mamba {
            attention(
                &mut self.instance,
                &mut self.scratch,
                &self.config,
                self.specache.as_mut(),
                index,
                pos,
                rope_delta,
                pos_3d,
                trace.as_deref_mut(),
            )?;
        } else if self.instance.layers[index].delta_net.is_some() {
            delta_net(&mut self.instance, &mut self.scratch, index)?;
        } else if self.instance.layers[index].gdp.is_some() {
            gdp_layer(&mut self.instance, &mut self.scratch, index, eps)?;
        } else if self.instance.layers[index].is_recurrent {
            short_conv(&mut self.instance, &mut self.scratch, index)?;
        } else if self.instance.layers[index].single_sublayer
            && self.instance.layers[index].wq.is_none()
        {
            ffn(&self.instance, &mut self.scratch, index)?;
            let Scratch {
                norm2, attn_proj, ..
            } = &mut self.scratch;
            attn_proj[..hidden].copy_from_slice(&norm2[..hidden]);
        } else {
            attention(
                &mut self.instance,
                &mut self.scratch,
                &self.config,
                self.specache.as_mut(),
                index,
                pos,
                rope_delta,
                pos_3d,
                trace.as_deref_mut(),
            )?;
        }
        if scale_out {
            for value in &mut self.scratch.attn_proj[..hidden] {
                *value *= attn_out_scale;
            }
        }
        if has_mamba {
            let Scratch {
                attn_proj,
                mamba_out,
                ..
            } = &mut self.scratch;
            add(&mut attn_proj[..hidden], &mamba_out[..hidden]);
        }
        drop(attn_timer);

        let residual_timer = profile::scope(Phase::PostAttnResidual);
        if streams {
            if let Some(trace) = trace.as_deref_mut() {
                trace.attention_output(index, &self.scratch.attn_proj[..hidden]);
            }
            self.stream_write(Sublayer::Attn)?;
        } else if let Some(rs) = &self.instance.layers[index].post_attn_residual_scale {
            if let Some(trace) = trace.as_deref_mut() {
                trace.attention_output(index, &self.scratch.attn_proj[..hidden]);
            }
            affine_residual_mix(
                &mut self.scratch.norm2[..hidden],
                &self.scratch.attn_proj[..hidden],
                &rs.hidden.scale.values,
                &rs.hidden.bias.values,
                &self.scratch.x[..hidden],
                &rs.residual.scale.values,
                &rs.residual.bias.values,
            );
            self.scratch.x[..hidden].copy_from_slice(&self.scratch.norm2[..hidden]);
        } else {
            let Model {
                instance,
                scratch,
                config,
                ..
            } = self;
            let post_eps = if config.post_norm_eps > 0.0 {
                config.post_norm_eps
            } else {
                eps
            };
            let post_norm = instance.layers[index]
                .post_attn_norm
                .as_ref()
                .map(|n| n.values.as_slice());
            apply_post_residual(
                scratch,
                ResidualTarget::Attn,
                post_norm,
                hidden,
                post_eps,
                scale,
                round_bf16,
                |out| {
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.attention_output(index, out);
                    }
                },
            );
        }
        drop(residual_timer);
        if self.instance.layers[index].single_sublayer {
            return Ok(());
        }

        if streams {
            let _norm = profile::scope(Phase::FfnNorm);
            self.stream_read(index, Sublayer::Ffn)?;
        } else {
            let _norm = profile::scope(Phase::FfnNorm);
            let layer = &self.instance.layers[index];
            let (_, ffn_norm) = layer
                .single_norms()
                .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
            let Scratch { x, norm, .. } = &mut self.scratch;
            rms_norm(&mut norm[..hidden], &x[..hidden], &ffn_norm.values, eps);
        }
        if round_bf16 {
            round_bf16_in_place(&mut self.scratch.norm[..hidden]);
        }

        if round_bf16 {
            self.ffn_rounded(index)?;
        } else {
            let ffn_timer = profile::scope(Phase::Ffn);
            if self.instance.layers[index].zaya_moe.is_some() {
                zaya_moe_layer(&self.instance, &mut self.scratch, index, eps)?;
            } else if self.instance.layers[index].moe.is_some() {
                moe(
                    &self.instance,
                    &mut self.scratch,
                    index,
                    trace.as_deref_mut(),
                )?;
            } else {
                ffn(&self.instance, &mut self.scratch, index)?;
            }
            drop(ffn_timer);
        }

        let tail_timer = profile::scope(Phase::PostFfnResidual);
        if streams {
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &self.scratch.norm2[..hidden]);
            }
            self.stream_write(Sublayer::Ffn)?;
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &self.scratch.streams.state);
            }
            // Post norms, per-layer inputs and layer scales are refused for
            // stream models at validation.
            return Ok(());
        } else if let Some(rs) = &self.instance.layers[index].post_mlp_residual_scale {
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &self.scratch.norm2[..hidden]);
            }
            affine_residual_mix(
                &mut self.scratch.attn_proj[..hidden],
                &self.scratch.norm2[..hidden],
                &rs.hidden.scale.values,
                &rs.hidden.bias.values,
                &self.scratch.x[..hidden],
                &rs.residual.scale.values,
                &rs.residual.bias.values,
            );
            self.scratch.x[..hidden].copy_from_slice(&self.scratch.attn_proj[..hidden]);
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &self.scratch.x[..hidden]);
            }
        } else {
            let Model {
                instance,
                scratch,
                config,
                ..
            } = self;
            let post_eps = if config.post_norm_eps > 0.0 {
                config.post_norm_eps
            } else {
                eps
            };
            let post_norm = instance.layers[index]
                .post_ffn_norm
                .as_ref()
                .map(|n| n.values.as_slice());
            apply_post_residual(
                scratch,
                ResidualTarget::Ffn,
                post_norm,
                hidden,
                post_eps,
                scale,
                round_bf16,
                |out| {
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.ffn_output(index, out);
                    }
                },
            );
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &scratch.x[..hidden]);
            }
        }
        drop(tail_timer);

        if self.instance.layers[index].per_layer_input.is_some()
            && self.instance.per_layer_inputs.is_some()
        {
            self.ple_residual(index, eps)?;
        }

        let layer_scale = self.instance.layers[index].layer_scale;
        if layer_scale != 0.0 && layer_scale != 1.0 {
            for value in &mut self.scratch.x[..hidden] {
                *value *= layer_scale;
                if round_bf16 {
                    *value = self::round_bf16(*value);
                }
            }
        }
        Ok(())
    }

    /// Dense FFN with BF16 activation rounding and f64 exact activations.
    fn ffn_rounded(&mut self, index: usize) -> Result<(), ForwardError> {
        let Model {
            instance, scratch, ..
        } = self;
        let layer = &instance.layers[index];
        let hidden = instance.config.embedding_length;
        let (Some(up_weight), Some(gate_weight), Some(down_weight)) =
            (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down)
        else {
            return Err(shape_error("rounded ffn", "missing dense FFN"));
        };
        let ffn_len = up_weight.rows();
        let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");

        let Scratch {
            norm,
            norm2,
            ffn_up,
            ffn_gate,
            ffn_act,
            quant_q16,
            quant_scales,
            ..
        } = scratch;
        if ffn_len > ffn_up.len() || ffn_len > ffn_gate.len() || ffn_len > ffn_act.len() {
            return Err(shape_error(
                up_weight.name(),
                "FFN scratch shorter than the layer width",
            ));
        }
        let x = &norm[..hidden];
        matvec_group(
            [&mut ffn_up[..ffn_len], &mut ffn_gate[..ffn_len]],
            [up_weight, gate_weight],
            x,
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut ffn_up[..ffn_len]);
        round_bf16_in_place(&mut ffn_gate[..ffn_len]);
        for i in 0..ffn_len {
            let gate = ffn_gate[i];
            let act = if use_gelu {
                exact_gelu_tanh_f64(gate)
            } else {
                exact_silu_f64(gate)
            };
            ffn_act[i] = round_bf16(round_bf16(act) * ffn_up[i]);
        }
        matvec(
            &mut norm2[..hidden],
            down_weight,
            &ffn_act[..ffn_len],
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut norm2[..hidden]);
        Ok(())
    }

    /// Per-layer input (PLE) gated residual branch.
    fn ple_residual(&mut self, index: usize, eps: f32) -> Result<(), ForwardError> {
        let Model {
            instance, scratch, ..
        } = self;
        let layer = &instance.layers[index];
        let (Some(ple), Some(per_layer)) = (&layer.per_layer_input, &instance.per_layer_inputs)
        else {
            return Ok(());
        };
        let hidden = instance.config.embedding_length;
        let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");
        let per_layer_hidden = per_layer.hidden_size;
        let start = index * per_layer_hidden;
        let end = start + per_layer_hidden;
        let Scratch {
            x,
            norm,
            norm2,
            attn_proj,
            ffn_gate,
            ffn_act,
            per_layer_input,
            quant_q16,
            quant_scales,
            ..
        } = scratch;
        if per_layer_hidden > ffn_gate.len() || per_layer_hidden > ffn_act.len() {
            return Err(shape_error(
                per_layer.projection.name(),
                "per-layer scratch shorter than the per-layer width",
            ));
        }
        if end > per_layer_input.len() {
            return Err(shape_error(
                per_layer.embeddings.name(),
                "per-layer inputs shorter than this layer's segment",
            ));
        }
        for i in 0..hidden {
            attn_proj[i] = round_bf16(x[i]);
        }
        let rounded_x = &attn_proj[..hidden];
        matvec(
            &mut ffn_gate[..per_layer_hidden],
            &ple.input_gate,
            rounded_x,
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut ffn_gate[..per_layer_hidden]);
        for i in 0..per_layer_hidden {
            let gate = ffn_gate[i];
            let act = if use_gelu {
                exact_gelu_tanh_f64(gate)
            } else {
                exact_silu_f64(gate)
            };
            ffn_act[i] = round_bf16(round_bf16(act) * per_layer_input[start + i]);
        }
        matvec(
            &mut norm2[..hidden],
            &ple.projection,
            &ffn_act[..per_layer_hidden],
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut norm2[..hidden]);
        rms_norm(
            &mut norm[..hidden],
            &norm2[..hidden],
            &ple.post_norm.values,
            eps,
        );
        round_bf16_in_place(&mut norm[..hidden]);
        add_residual(x, norm, hidden, 1.0);
        round_bf16_in_place(&mut x[..hidden]);
        Ok(())
    }
}

/// The hidden-tap closure as a [`TraceSink`], so the token loop takes one sink
/// and the closure API keeps working without a second capture mechanism.
pub(super) struct HiddenTapSink<'a>(&'a mut dyn FnMut(i32, &[f32]));

impl TraceSink for HiddenTapSink<'_> {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        (self.0)(layer, values)
    }
}
