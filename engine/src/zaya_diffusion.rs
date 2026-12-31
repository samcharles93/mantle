//! Self-speculative masked diffusion decoding for ZAYA1.5 (`model_type: "zaya"`).
//!
//! ZAYA1.5-8B-Diffusion uses one set of backbone weights to both verify drafted
//! tokens autoregressively and predict a block of future tokens from a shared
//! canvas of mask tokens (`mask_token_id`, 16 positions in the published
//! checkpoint). A separate draft head (`diffusion_output_layer.weight`) and a
//! low-rank Markov head (`diffusion_markov_head.{w1,w2}`, rank 256) turn the
//! final-normed canvas hidden states into sequential draft proposals.
//!
//! Because every committed token is verified against the backbone's own causal
//! autoregressive distribution, greedy and probabilistic outputs match plain
//! autoregressive decoding.

use std::path::Path;

use mantle_model::{SingleForwardHFConfig, zaya_spec};
use mantle_ops::attn::simd::f16_to_f32;
use mantle_ops::cca::{affine_residual_mix, affine_scale_bias};
use mantle_ops::norm::rms_norm;
use mantle_ops::reduce::dot;
use mantle_ops::softmax::softmax;

use crate::forward::{
    ForwardError, Model as ForwardModel, ZayaScratch, apply_rope_checked, embed_row, matvec,
    zaya_cca_project_into, zaya_moe_step,
};
use crate::kv::AttnCache;
use crate::loader::{LoadError, LoadOptions, load_mat, load_model};
use crate::model::ModelFile;
use crate::runtime::{CcaState, Weight};

/// Decoding schedule for ZAYA self-speculative diffusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZayaDiffusionMode {
    /// Shared-canvas single-forward: the mask canvas runs anchored at the
    /// verification block's anchor token (before checking the current drafts)
    /// and serves every acceptance length `a` by slicing canvas rows
    /// `a + 1 .. a + 1 + K`.
    SingleForward,
    /// Double-forward: the mask canvas runs after committing the accepted
    /// prefix and newest anchor token, so canvas rows `0 .. K` directly
    /// propose the next `K` drafts.
    DoubleForward,
}

/// Validated runtime configuration for ZAYA self-speculative diffusion,
/// derived from the checkpoint's `single_forward` config block.
#[derive(Clone, Debug, PartialEq)]
pub struct ZayaDiffusionConfig {
    pub block_size: usize,
    pub draft_head_type: String,
    pub markov_rank: usize,
    pub mask_token_id: i32,
    pub draft_temperature_scale: f32,
    pub num_drafts: usize,
}

impl ZayaDiffusionConfig {
    /// Validate and derive diffusion parameters from the loaded HF
    /// `single_forward` config block.
    pub fn from_hf(
        sf: &SingleForwardHFConfig,
        vocab_size: usize,
        mode: ZayaDiffusionMode,
    ) -> Result<Self, LoadError> {
        if sf.block_size < 2 {
            return Err(LoadError::Shape {
                name: "single_forward.block_size".to_string(),
                message: format!("block_size {} must be at least 2", sf.block_size),
            });
        }
        if sf.draft_head_type != "dspark_markov" {
            return Err(LoadError::Unsupported(format!(
                "single_forward.draft_head_type {:?} is not supported (expected \"dspark_markov\")",
                sf.draft_head_type
            )));
        }
        if sf.markov_rank <= 0 {
            return Err(LoadError::Shape {
                name: "single_forward.markov_rank".to_string(),
                message: format!("markov_rank {} must be positive", sf.markov_rank),
            });
        }
        if sf.mask_token_id < 0 || (sf.mask_token_id as usize) >= vocab_size {
            return Err(LoadError::Shape {
                name: "single_forward.mask_token_id".to_string(),
                message: format!(
                    "mask_token_id {} outside vocab [0, {vocab_size})",
                    sf.mask_token_id
                ),
            });
        }
        let block_size = sf.block_size as usize;
        let default_drafts = match mode {
            ZayaDiffusionMode::SingleForward => 7.min(block_size - 1),
            ZayaDiffusionMode::DoubleForward => block_size - 1,
        };
        let default_temp = match mode {
            ZayaDiffusionMode::SingleForward => 0.6f32,
            ZayaDiffusionMode::DoubleForward => 0.8f32,
        };
        let draft_temperature_scale = if sf.draft_temperature_scale > 0.0 {
            sf.draft_temperature_scale as f32
        } else {
            default_temp
        };
        Ok(Self {
            block_size,
            draft_head_type: sf.draft_head_type.clone(),
            markov_rank: sf.markov_rank as usize,
            mask_token_id: sf.mask_token_id as i32,
            draft_temperature_scale,
            num_drafts: default_drafts,
        })
    }
}

/// Separate draft heads carried alongside ZAYA1.5-8B-Diffusion
/// (`draft-heads.safetensors` packed into the MCF container).
pub struct ZayaDraftHeads {
    /// `diffusion_output_layer.weight`, `[vocab, hidden]`.
    pub output_weight: Weight,
    /// `diffusion_markov_head.w1`, `[vocab, rank]`.
    pub markov_w1: Weight,
    /// `diffusion_markov_head.w2`, `[rank, vocab]`.
    pub markov_w2: Weight,
    pub vocab: usize,
    pub hidden: usize,
    pub rank: usize,
}

impl ZayaDraftHeads {
    /// Load and shape-check the diffusion output layer and low-rank Markov head
    /// using the tensor names declared in `zaya_spec()`.
    pub fn load(
        model: &ModelFile,
        hidden: usize,
        vocab: usize,
        rank: usize,
        opts: &LoadOptions,
    ) -> Result<Self, LoadError> {
        let spec = zaya_spec();
        let zaya =
            spec.names.zaya.as_ref().ok_or_else(|| {
                LoadError::Unsupported("zaya_spec missing zaya names".to_string())
            })?;

        let output_weight = load_mat(model, &zaya.diffusion_output_layer, false, opts)?;
        if output_weight.rows() != vocab || output_weight.cols() != hidden {
            return Err(LoadError::Shape {
                name: zaya.diffusion_output_layer.clone(),
                message: format!(
                    "[{},{}] is not [{vocab},{hidden}]",
                    output_weight.rows(),
                    output_weight.cols()
                ),
            });
        }
        let markov_w1 = load_mat(model, &zaya.diffusion_markov_w1, false, opts)?;
        if markov_w1.rows() != vocab || markov_w1.cols() != rank {
            return Err(LoadError::Shape {
                name: zaya.diffusion_markov_w1.clone(),
                message: format!(
                    "[{},{}] is not [{vocab},{rank}]",
                    markov_w1.rows(),
                    markov_w1.cols()
                ),
            });
        }
        let markov_w2 = load_mat(model, &zaya.diffusion_markov_w2, false, opts)?;
        if markov_w2.rows() != rank || markov_w2.cols() != vocab {
            return Err(LoadError::Shape {
                name: zaya.diffusion_markov_w2.clone(),
                message: format!(
                    "[{},{}] is not [{rank},{vocab}]",
                    markov_w2.rows(),
                    markov_w2.cols()
                ),
            });
        }
        Ok(Self {
            output_weight,
            markov_w1,
            markov_w2,
            vocab,
            hidden,
            rank,
        })
    }

    /// Project one final-normed canvas hidden row `[hidden]` to base draft
    /// logits `[vocab]`.
    pub fn draft_logits(
        &self,
        hidden_row: &[f32],
        out: &mut [f32],
        quant_q16: &mut [i16],
        quant_scales: &mut [f32],
    ) -> Result<(), ForwardError> {
        matvec(
            &mut out[..self.vocab],
            &self.output_weight,
            &hidden_row[..self.hidden],
            quant_q16,
            quant_scales,
        )
    }

    /// Add `markov_w1[prev_token] @ markov_w2` (`[rank] @ [rank, vocab]`) to
    /// `logits[..vocab]` in place.
    pub fn add_markov_bias(
        &self,
        logits: &mut [f32],
        prev_token: i32,
        w1_row: &mut [f32],
        w2_row: &mut [f32],
    ) -> Result<(), ForwardError> {
        if prev_token < 0 || (prev_token as usize) >= self.vocab {
            return Err(ForwardError::TokenOutOfRange {
                token: prev_token,
                vocab: self.vocab,
            });
        }
        embed_row(
            &self.markov_w1,
            prev_token as usize,
            &mut w1_row[..self.rank],
        )?;
        for (r, &coeff) in w1_row.iter().enumerate().take(self.rank) {
            if coeff == 0.0 {
                continue;
            }
            embed_row(&self.markov_w2, r, &mut w2_row[..self.vocab])?;
            for (dst, &val) in logits[..self.vocab].iter_mut().zip(&w2_row[..self.vocab]) {
                *dst += coeff * val;
            }
        }
        Ok(())
    }

    /// Propose `num_drafts` greedy tokens sequentially from `canvas_hidden`
    /// starting at `start_row` (clamping out-of-range rows to the last canvas
    /// row, matching vLLM's `SingleForwardSpeculator`).
    pub fn propose_greedy(
        &self,
        canvas_hidden: &[Vec<f32>],
        start_row: usize,
        prev_token: i32,
        num_drafts: usize,
        quant_q16: &mut [i16],
        quant_scales: &mut [f32],
    ) -> Result<Vec<i32>, ForwardError> {
        let mut drafts = Vec::with_capacity(num_drafts);
        let mut logits = vec![0.0f32; self.vocab];
        let mut w1_row = vec![0.0f32; self.rank];
        let mut w2_row = vec![0.0f32; self.vocab];
        let last_row = canvas_hidden.len().saturating_sub(1);
        let mut prev = prev_token;
        for i in 0..num_drafts {
            let row = (start_row + i).min(last_row);
            self.draft_logits(&canvas_hidden[row], &mut logits, quant_q16, quant_scales)?;
            self.add_markov_bias(&mut logits, prev, &mut w1_row, &mut w2_row)?;
            let next = argmax(&logits) as i32;
            drafts.push(next);
            prev = next;
        }
        Ok(drafts)
    }
}

/// Acceptance and pass counters from one ZAYA self-speculative generation run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZayaDiffusionStats {
    pub passes: usize,
    pub tokens_committed: usize,
    pub drafts_proposed: usize,
    pub drafts_accepted: usize,
}

/// A loaded ZAYA1.5-8B-Diffusion model: the ZAYA backbone plus its draft heads.
pub struct ZayaDiffusion {
    pub model: ForwardModel,
    pub config: ZayaDiffusionConfig,
    pub heads: ZayaDraftHeads,
}

impl ZayaDiffusion {
    /// Load a packed ZAYA1.5-8B-Diffusion MCF container with its draft heads.
    pub fn load(
        path: impl AsRef<Path>,
        max_context: usize,
        mode: ZayaDiffusionMode,
    ) -> Result<Self, LoadError> {
        let path = path.as_ref();
        let opts = LoadOptions::default();
        let instance = load_model(path, max_context, &opts)?;
        if instance.config.arch != "zaya" {
            return Err(LoadError::Unsupported(format!(
                "{} is {}, not zaya",
                path.display(),
                instance.config.arch
            )));
        }
        let sf = instance.config.single_forward.clone().ok_or_else(|| {
            LoadError::Unsupported(format!(
                "{}: config has no single_forward diffusion block",
                path.display()
            ))
        })?;
        let hidden = instance.config.embedding_length;
        let vocab = instance.config.vocab_size;
        let config = ZayaDiffusionConfig::from_hf(&sf, vocab, mode)?;
        let file = ModelFile::map(path)?;
        let heads = ZayaDraftHeads::load(&file, hidden, vocab, config.markov_rank, &opts)?;
        let model = ForwardModel::new(instance)
            .map_err(|err| LoadError::Unsupported(format!("zaya forward init: {err}")))?;
        Ok(Self {
            model,
            config,
            heads,
        })
    }

    /// Wrap an already-constructed backbone and draft heads (used by unit and
    /// parity tests).
    pub fn from_parts(
        model: ForwardModel,
        config: ZayaDiffusionConfig,
        heads: ZayaDraftHeads,
    ) -> Self {
        Self {
            model,
            config,
            heads,
        }
    }

    /// Evaluate `canvas_len` mask tokens at RoPE positions
    /// `model.pos .. model.pos + canvas_len`.
    ///
    /// Each layer continues CCA from the committed anchor state (without
    /// mutating the committed CCA state or KV cache), attends causally to the
    /// committed KV prefix `[window_start .. model.pos)` and bidirectionally
    /// across all `canvas_len` canvas positions, and returns the final-normed
    /// hidden rows `[canvas_len][hidden]`.
    pub fn forward_canvas(&mut self, canvas_len: usize) -> Result<Vec<Vec<f32>>, ForwardError> {
        let prefix_len = self.model.position();
        let max_ctx = self.model.max_context();
        if canvas_len == 0 || prefix_len + canvas_len > max_ctx {
            return Err(ForwardError::ContextExceeded {
                pos: prefix_len + canvas_len,
                max: max_ctx,
            });
        }
        let hidden = self.model.dims.hidden;
        let eps = self.model.instance.rms_epsilon;
        let n_head = self.model.instance.head_count;
        let router_hidden = self.model.dims.zaya.router_hidden;

        // 1. Embed `canvas_len` mask tokens and apply ZAYA's input affine scale/bias.
        let mut mask_embed = vec![0.0f32; hidden];
        embed_row(
            &self.model.instance.embeddings,
            self.config.mask_token_id as usize,
            &mut mask_embed,
        )?;
        if let Some(affine) = &self.model.instance.input_affine {
            let mut scaled = vec![0.0f32; hidden];
            affine_scale_bias(
                &mut scaled,
                &mask_embed,
                &affine.scale.values,
                &affine.bias.values,
            );
            mask_embed = scaled;
        }
        let mut h_rows: Vec<Vec<f32>> = (0..canvas_len).map(|_| mask_embed.clone()).collect();
        let mut router_states: Vec<Vec<f32>> = (0..canvas_len)
            .map(|_| vec![0.0f32; router_hidden])
            .collect();

        let num_layers = self.model.instance.layers.len();
        let mut norm_buf = vec![0.0f32; hidden];
        let mut sub_out = vec![0.0f32; hidden];
        let mut mix_tmp = vec![0.0f32; hidden];
        let mut attn_out = vec![0.0f32; self.model.dims.max_q_dim];

        for layer_idx in 0..num_layers {
            let head_dim = self.model.instance.layers[layer_idx].head_dim;
            let kv_heads = self.model.instance.layers[layer_idx].head_kv;
            let q_dim = n_head * head_dim;
            let kv_stride = kv_heads * head_dim;
            let window = self.model.instance.layers[layer_idx].attn_window;
            let scale = {
                let s = self.model.instance.layers[layer_idx].attn_scale;
                if s == 0.0 {
                    (1.0 / (head_dim as f64).sqrt()) as f32
                } else {
                    s
                }
            };
            let (inv_freq, rope_scale) = {
                let (f, s) = self.model.instance.layers[layer_idx].rope(&self.model.instance);
                (f.to_vec(), s)
            };
            let apply_rope = !self.model.instance.layers[layer_idx].no_rope && !inv_freq.is_empty();

            // Snapshot the committed CCA state so the canvas continues causally
            // from the anchor without mutating the committed state.
            let mut local_cca: Option<CcaState> = self.model.instance.layers[layer_idx]
                .cca
                .as_ref()
                .map(|c| c.snapshot());

            let mut canvas_q = vec![vec![0.0f32; q_dim]; canvas_len];
            let mut canvas_k = vec![vec![0.0f32; kv_stride]; canvas_len];
            let mut canvas_v = vec![vec![0.0f32; kv_stride]; canvas_len];

            // Project Q, K, V for every canvas token sequentially along CCA.
            for r in 0..canvas_len {
                let layer = &self.model.instance.layers[layer_idx];
                let Some((attn_norm, _)) = layer.single_norms() else {
                    return Err(ForwardError::Shape {
                        tensor: format!("layer {layer_idx}"),
                        message: "canvas requires single-stream layer".to_string(),
                    });
                };
                rms_norm(&mut norm_buf, &h_rows[r], &attn_norm.values, eps);
                let wq = layer.wq.as_ref().ok_or_else(|| ForwardError::Shape {
                    tensor: format!("layer {layer_idx} q_proj"),
                    message: "missing q_proj".to_string(),
                })?;
                let wk = layer.wk.as_ref().ok_or_else(|| ForwardError::Shape {
                    tensor: format!("layer {layer_idx} k_proj"),
                    message: "missing k_proj".to_string(),
                })?;
                let cca = layer.cca.as_ref().ok_or_else(|| ForwardError::Shape {
                    tensor: format!("layer {layer_idx} cca"),
                    message: "missing CCA block".to_string(),
                })?;
                let state = local_cca.as_mut().expect("cca state");
                let scratch = &mut self.model.scratch;
                zaya_cca_project_into(
                    &mut canvas_q[r],
                    &mut canvas_k[r],
                    &mut canvas_v[r],
                    wq,
                    wk,
                    cca,
                    &norm_buf,
                    n_head,
                    kv_heads,
                    head_dim,
                    &state.qk_history,
                    &state.delayed_v_state,
                    &mut scratch.zaya,
                    &mut scratch.quant_q16,
                    &mut scratch.quant_scales,
                )?;
                advance_cca_state(
                    state,
                    cca.conv_len(),
                    cca.qk_dim,
                    cca.delayed_v_dim,
                    &scratch.zaya.qk_raw,
                    &scratch.zaya.v_delayed,
                );
                if apply_rope {
                    let pos = prefix_len + r;
                    apply_rope_checked(
                        &mut canvas_q[r],
                        n_head,
                        head_dim,
                        pos,
                        &inv_freq,
                        rope_scale,
                    )?;
                    apply_rope_checked(
                        &mut canvas_k[r],
                        kv_heads,
                        head_dim,
                        pos,
                        &inv_freq,
                        rope_scale,
                    )?;
                }
            }

            // Bidirectional attention over `[prefix_start .. prefix_len)` + all
            // `canvas_len` canvas rows, then O-proj, post-attn residual, FFN
            // norm, EDA MoE, and post-MLP residual.
            for r in 0..canvas_len {
                let layer = &self.model.instance.layers[layer_idx];
                let pos = prefix_len + r;
                let prefix_start = if window > 0 {
                    pos.saturating_sub(window - 1).min(prefix_len)
                } else {
                    0
                };
                canvas_attend_row(
                    &mut attn_out[..q_dim],
                    &canvas_q[r],
                    &layer.attn_cache,
                    prefix_start,
                    prefix_len,
                    &canvas_k,
                    &canvas_v,
                    n_head,
                    kv_heads,
                    head_dim,
                    scale,
                );
                let wo = layer.wo.as_ref().ok_or_else(|| ForwardError::Shape {
                    tensor: format!("layer {layer_idx} o_proj"),
                    message: "missing o_proj".to_string(),
                })?;
                let scratch = &mut self.model.scratch;
                matvec(
                    &mut sub_out[..hidden],
                    wo,
                    &attn_out[..q_dim],
                    &mut scratch.quant_q16,
                    &mut scratch.quant_scales,
                )?;

                if let Some(rs) = &layer.post_attn_residual_scale {
                    affine_residual_mix(
                        &mut mix_tmp[..hidden],
                        &sub_out[..hidden],
                        &rs.hidden.scale.values,
                        &rs.hidden.bias.values,
                        &h_rows[r][..hidden],
                        &rs.residual.scale.values,
                        &rs.residual.bias.values,
                    );
                    h_rows[r].copy_from_slice(&mix_tmp[..hidden]);
                } else {
                    for (dst, &v) in h_rows[r].iter_mut().zip(&sub_out[..hidden]) {
                        *dst += v;
                    }
                }

                let (_, ffn_norm) = layer.single_norms().expect("single norms");
                rms_norm(&mut norm_buf, &h_rows[r], &ffn_norm.values, eps);
                let zmoe = layer.zaya_moe.as_ref().ok_or_else(|| ForwardError::Shape {
                    tensor: format!("layer {layer_idx} zaya_moe"),
                    message: "missing ZAYA MoE block".to_string(),
                })?;
                let ZayaScratch {
                    router_tmp1,
                    router_tmp2,
                    router_logits,
                    expert_gate_up,
                    ..
                } = &mut scratch.zaya;
                zaya_moe_step(
                    &mut sub_out[..hidden],
                    zmoe,
                    &norm_buf,
                    eps,
                    &mut router_states[r],
                    router_tmp1,
                    router_tmp2,
                    router_logits,
                    expert_gate_up,
                    &mut scratch.ffn_act,
                    &mut scratch.quant_q16,
                    &mut scratch.quant_scales,
                )?;

                if let Some(rs) = &layer.post_mlp_residual_scale {
                    affine_residual_mix(
                        &mut mix_tmp[..hidden],
                        &sub_out[..hidden],
                        &rs.hidden.scale.values,
                        &rs.hidden.bias.values,
                        &h_rows[r][..hidden],
                        &rs.residual.scale.values,
                        &rs.residual.bias.values,
                    );
                    h_rows[r].copy_from_slice(&mix_tmp[..hidden]);
                } else {
                    for (dst, &v) in h_rows[r].iter_mut().zip(&sub_out[..hidden]) {
                        *dst += v;
                    }
                }
            }
        }

        // Apply final output RMSNorm so canvas hidden rows match the exact input
        // expected by `diffusion_output_layer.weight`.
        let out_norm =
            self.model
                .instance
                .head_input
                .norm()
                .ok_or_else(|| ForwardError::Shape {
                    tensor: "output_norm".to_string(),
                    message: "zaya canvas requires a single-stream output norm".to_string(),
                })?;
        for row in &mut h_rows {
            rms_norm(&mut norm_buf, row, &out_norm.values, eps);
            row.copy_from_slice(&norm_buf);
        }
        Ok(h_rows)
    }

    /// Lossless greedy generation using either `SingleForward` or
    /// `DoubleForward` self-speculative diffusion.
    ///
    /// Every committed token is verified against the backbone's causal AR
    /// logits, so the returned token sequence is identical to plain greedy
    /// `Model::forward_token` decoding.
    pub fn generate_greedy(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        stop_tokens: &[i32],
        mode: ZayaDiffusionMode,
    ) -> Result<(Vec<i32>, ZayaDiffusionStats), ForwardError> {
        if prompt.is_empty() || max_new_tokens == 0 {
            return Ok((Vec::new(), ZayaDiffusionStats::default()));
        }
        self.model.reset();
        let mut stats = ZayaDiffusionStats::default();
        let mut generated = Vec::with_capacity(max_new_tokens);

        // Prefill prompt tokens `0..prompt.len()`.
        for &tok in &prompt[..prompt.len() - 1] {
            self.model.forward_token_no_logits(tok, None, false)?;
        }
        let first_logits = self.model.forward_token(prompt[prompt.len() - 1])?;
        let first_tok = argmax(&first_logits) as i32;
        generated.push(first_tok);
        stats.tokens_committed += 1;
        stats.passes += 1;
        if generated.len() >= max_new_tokens || stop_tokens.contains(&first_tok) {
            return Ok((generated, stats));
        }

        let block_size = self.config.block_size;
        let num_drafts = self.config.num_drafts.min(block_size - 1).max(1);

        let mut anchor = first_tok;
        let mut drafts = match mode {
            ZayaDiffusionMode::SingleForward => {
                let remaining_ctx = self
                    .model
                    .max_context()
                    .saturating_sub(self.model.position());
                let canvas_len = block_size.min(remaining_ctx);
                if canvas_len >= 2 {
                    let canvas = self.forward_canvas(canvas_len)?;
                    let k = num_drafts.min(canvas_len - 1);
                    self.heads.propose_greedy(
                        &canvas,
                        1,
                        anchor,
                        k,
                        &mut self.model.scratch.quant_q16,
                        &mut self.model.scratch.quant_scales,
                    )?
                } else {
                    Vec::new()
                }
            }
            ZayaDiffusionMode::DoubleForward => Vec::new(),
        };

        while generated.len() < max_new_tokens {
            if self.model.position() >= self.model.max_context() {
                break;
            }
            match mode {
                ZayaDiffusionMode::SingleForward => {
                    stats.passes += 1;
                    // Run anchor causally at `anchor_pos` -> commits anchor to KV & CCA.
                    let mut verify_logits = self.model.forward_token(anchor)?;
                    // Run shared canvas anchored at `anchor` before verifying drafts.
                    let remaining_ctx = self
                        .model
                        .max_context()
                        .saturating_sub(self.model.position());
                    let canvas_len = block_size.min(remaining_ctx);
                    let canvas = if canvas_len >= 2 {
                        Some(self.forward_canvas(canvas_len)?)
                    } else {
                        None
                    };

                    // Verify drafts causally; stop at first rejection so KV & CCA stay exact.
                    let mut accepted = 0usize;
                    let mut next_tok = argmax(&verify_logits) as i32;
                    let k = drafts
                        .len()
                        .min(
                            max_new_tokens
                                .saturating_sub(generated.len())
                                .saturating_sub(1),
                        )
                        .min(
                            self.model
                                .max_context()
                                .saturating_sub(self.model.position()),
                        );
                    stats.drafts_proposed += drafts.len();
                    for &draft in drafts.iter().take(k) {
                        if draft != next_tok {
                            break;
                        }
                        accepted += 1;
                        generated.push(draft);
                        stats.tokens_committed += 1;
                        stats.drafts_accepted += 1;
                        if generated.len() >= max_new_tokens || stop_tokens.contains(&draft) {
                            return Ok((generated, stats));
                        }
                        verify_logits = self.model.forward_token(draft)?;
                        next_tok = argmax(&verify_logits) as i32;
                    }
                    // Emit the verifier's correction or bonus token.
                    generated.push(next_tok);
                    stats.tokens_committed += 1;
                    if generated.len() >= max_new_tokens || stop_tokens.contains(&next_tok) {
                        return Ok((generated, stats));
                    }
                    anchor = next_tok;
                    drafts = if let Some(canvas) = canvas {
                        let start_row = accepted + 1;
                        let next_k = num_drafts.min(
                            self.model
                                .max_context()
                                .saturating_sub(self.model.position() + 1),
                        );
                        if next_k > 0 {
                            self.heads.propose_greedy(
                                &canvas,
                                start_row,
                                anchor,
                                next_k,
                                &mut self.model.scratch.quant_q16,
                                &mut self.model.scratch.quant_scales,
                            )?
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    };
                }
                ZayaDiffusionMode::DoubleForward => {
                    stats.passes += 1;
                    let mut verify_logits = self.model.forward_token(anchor)?;
                    let mut next_tok = argmax(&verify_logits) as i32;

                    if !drafts.is_empty() {
                        let k = drafts
                            .len()
                            .min(
                                max_new_tokens
                                    .saturating_sub(generated.len())
                                    .saturating_sub(1),
                            )
                            .min(
                                self.model
                                    .max_context()
                                    .saturating_sub(self.model.position()),
                            );
                        stats.drafts_proposed += drafts.len();
                        for &draft in drafts.iter().take(k) {
                            if draft != next_tok {
                                break;
                            }
                            generated.push(draft);
                            stats.tokens_committed += 1;
                            stats.drafts_accepted += 1;
                            if generated.len() >= max_new_tokens || stop_tokens.contains(&draft) {
                                return Ok((generated, stats));
                            }
                            verify_logits = self.model.forward_token(draft)?;
                            next_tok = argmax(&verify_logits) as i32;
                        }
                    }

                    // Emit the verifier's correction or bonus token, then run a
                    // fresh canvas anchored at `next_tok` by stepping it into
                    // KV/CCA or running the canvas right before the next pass.
                    generated.push(next_tok);
                    stats.tokens_committed += 1;
                    if generated.len() >= max_new_tokens || stop_tokens.contains(&next_tok) {
                        return Ok((generated, stats));
                    }
                    anchor = next_tok;

                    // Double-forward draft pass: commit `anchor` only on the
                    // next verify step, or run a non-mutating `[anchor, mask...]`
                    // pass. Stepping `anchor` now and proposing `drafts` from
                    // the post-anchor canvas matches AR-seeded double-forward
                    // without a redundant forward of `anchor`.
                    if self.model.position() >= self.model.max_context() {
                        break;
                    }
                    let anchor_logits = self.model.forward_token(anchor)?;
                    let seeded_first = argmax(&anchor_logits) as i32;
                    let remaining_ctx = self
                        .model
                        .max_context()
                        .saturating_sub(self.model.position());
                    let canvas_len = block_size.min(remaining_ctx);
                    if canvas_len >= 2 {
                        let canvas = self.forward_canvas(canvas_len)?;
                        let tail_k = (num_drafts - 1).min(canvas_len - 1);
                        let mut tail = self.heads.propose_greedy(
                            &canvas,
                            1,
                            seeded_first,
                            tail_k,
                            &mut self.model.scratch.quant_q16,
                            &mut self.model.scratch.quant_scales,
                        )?;
                        // `seeded_first` is already exact for `anchor`: emit it
                        // immediately and carry `tail` as drafts for the next pass.
                        generated.push(seeded_first);
                        stats.tokens_committed += 1;
                        if generated.len() >= max_new_tokens || stop_tokens.contains(&seeded_first)
                        {
                            return Ok((generated, stats));
                        }
                        anchor = seeded_first;
                        drafts = std::mem::take(&mut tail);
                    } else {
                        generated.push(seeded_first);
                        stats.tokens_committed += 1;
                        if generated.len() >= max_new_tokens || stop_tokens.contains(&seeded_first)
                        {
                            return Ok((generated, stats));
                        }
                        anchor = seeded_first;
                        drafts = Vec::new();
                    }
                }
            }
        }
        Ok((generated, stats))
    }
}

fn advance_cca_state(
    state: &mut CcaState,
    conv_len: usize,
    qk_dim: usize,
    delayed_v_dim: usize,
    curr_qk: &[f32],
    curr_delayed_v: &[f32],
) {
    if conv_len > 0 {
        if conv_len > 1 {
            state.qk_history.copy_within(qk_dim.., 0);
        }
        let tail = (conv_len - 1) * qk_dim;
        state.qk_history[tail..tail + qk_dim].copy_from_slice(&curr_qk[..qk_dim]);
    }
    state
        .delayed_v_state
        .copy_from_slice(&curr_delayed_v[..delayed_v_dim]);
}

/// Exact GQA attention for one canvas query over committed KV prefix
/// `[prefix_start .. prefix_len)` plus all `canvas_k`/`canvas_v` rows.
#[allow(clippy::too_many_arguments)]
fn canvas_attend_row(
    out: &mut [f32],
    q: &[f32],
    cache: &AttnCache,
    prefix_start: usize,
    prefix_len: usize,
    canvas_k: &[Vec<f32>],
    canvas_v: &[Vec<f32>],
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    let group = n_head / kv_heads;
    let prefix_count = prefix_len.saturating_sub(prefix_start);
    let total = prefix_count + canvas_k.len();
    let cache_len = cache.cache_len();
    let kv_stride = kv_heads * head_dim;
    let mut scores = vec![0.0f32; total];
    let mut k_tmp = vec![0.0f32; head_dim];
    let mut v_tmp = vec![0.0f32; head_dim];

    for h in 0..n_head {
        let kv_h = h / group;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let h_off = kv_h * head_dim;

        for (i, pos) in (prefix_start..prefix_len).enumerate() {
            let slot = pos % cache_len;
            read_cache_head(cache, slot, kv_stride, h_off, head_dim, true, &mut k_tmp);
            scores[i] = dot(q_head, &k_tmp) * scale;
        }
        for (j, ck) in canvas_k.iter().enumerate() {
            scores[prefix_count + j] = dot(q_head, &ck[h_off..h_off + head_dim]) * scale;
        }

        softmax(&mut scores);

        let dst = &mut out[h * head_dim..(h + 1) * head_dim];
        dst.fill(0.0);
        for (i, pos) in (prefix_start..prefix_len).enumerate() {
            let w = scores[i];
            if w == 0.0 {
                continue;
            }
            let slot = pos % cache_len;
            read_cache_head(cache, slot, kv_stride, h_off, head_dim, false, &mut v_tmp);
            for d in 0..head_dim {
                dst[d] += w * v_tmp[d];
            }
        }
        for (j, cv) in canvas_v.iter().enumerate() {
            let w = scores[prefix_count + j];
            if w == 0.0 {
                continue;
            }
            let vh = &cv[h_off..h_off + head_dim];
            for d in 0..head_dim {
                dst[d] += w * vh[d];
            }
        }
    }
}

fn read_cache_head(
    cache: &AttnCache,
    slot: usize,
    kv_stride: usize,
    h_off: usize,
    head_dim: usize,
    is_key: bool,
    dst: &mut [f32],
) {
    let base = slot * kv_stride + h_off;
    if let Some(buf) = if is_key { cache.k_f32() } else { cache.v_f32() } {
        dst[..head_dim].copy_from_slice(&buf[base..base + head_dim]);
        return;
    }
    if let Some(buf) = if is_key { cache.k_f16() } else { cache.v_f16() } {
        for d in 0..head_dim {
            dst[d] = f16_to_f32(buf[base + d]);
        }
        return;
    }
    if let Some((qs, scales)) = if is_key { cache.k_q8() } else { cache.v_q8() } {
        let row_scales = mantle_ops::attn::q8_row_scales(kv_stride);
        let scale_row = slot * row_scales;
        for d in 0..head_dim {
            let s = scales[scale_row + (h_off + d) / mantle_ops::attn::KV_Q8_BLOCK];
            dst[d] = f32::from(qs[base + d]) * s;
        }
        return;
    }
    dst[..head_dim].fill(0.0);
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}
