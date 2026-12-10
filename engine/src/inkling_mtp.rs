//! Inkling-2-Mini Multi-Token Prediction (MTP) speculative decoding on CPU.
//!
//! Inkling-2-Mini packs a 3-layer DFLARE / DSpark RNN-hidden drafter (`mtp.*`)
//! inside the target MCF container, sharing the target's `embed`, `embed_norm`,
//! and `unembed` tensors. Feature fusion happens per layer via row-wise
//! softmaxed `mtp.fuse_weight` over the 4 target hidden-state taps
//! (`target_layer_ids = [5, 23, 41, 48]`), projecting each committed target
//! position into per-layer context KV caches (`k_proj_ctx`/`v_proj_ctx`/
//! `k_norm_ctx` + NeoX RoPE) plus a Markov context vector `f_rnn`.
//!
//! Drafting runs a non-causal block `[embed_norm(embed[anchor]), mask_embed x n]`
//! through the 3 dense GQA + SwiGLU layers with block-uniform SWA on local
//! layers, followed by a sequential gated RNN Markov head (`markov_rank = 256`)
//! that adds a low-rank hidden adjustment before the target's `unembed` +
//! softcap.

use mantle_ops::{
    activations::{exact_sigmoid, silu, softcap_vec},
    elementwise::add,
    norm::rms_norm,
    rope::apply_rope,
    softmax::softmax,
};

use crate::forward::{embed_row, matvec, quant_blocks_of};
use crate::generate::{
    Model as GenerateModel, SpeculateNext, SpeculateOracle, SpeculativeDraft, Speculator,
    VerifyAction,
};
use crate::inkling::{InklingModel, InklingTaps, PREFILL_CHUNK};
use crate::kv::{AttnCache, KvDtype};
use crate::prefill::project_batch;
use crate::runtime::{InklingMtpWeights, Instance, MtpConfig, Weight};

/// Resolves the number of draft tokens per speculative round (excluding the
/// anchor) from the MTP config's `block_size` and an optional caller override.
///
/// Because `sample_from_anchor = false`, a block of length `B <= block_size`
/// holds 1 anchor plus `B - 1` drafted tokens. Passing `Some(block_size)` or
/// `None` / `Some(0)` selects the full `block_size - 1` draft tokens.
pub fn resolve_mtp_draft_tokens(
    block_size: usize,
    requested: Option<usize>,
) -> Result<usize, String> {
    if block_size < 2 {
        return Err(format!("inkling mtp: block_size {block_size} must be >= 2"));
    }
    let max_draft = block_size - 1;
    match requested {
        None | Some(0) => Ok(max_draft),
        Some(n) if n == block_size => Ok(max_draft),
        Some(n) if (1..=max_draft).contains(&n) => Ok(n),
        Some(n) => Err(format!(
            "inkling mtp: mtp-steps {n} outside 1..={block_size}"
        )),
    }
}

/// Callback used to sample each draft token from logit slice `[keep_vocab]`.
pub type DraftSampler<'a> = &'a mut dyn FnMut(&mut [f32]) -> i32;

struct MtpDraftCheckpoint {
    target_pos: usize,
    position: usize,
    f_rnn_ring: Vec<Vec<f32>>,
    local_caches: Vec<(usize, AttnCache)>,
}

/// CPU state and weights for the 3-layer Inkling MTP drafter.
pub struct InklingMtpDraft {
    weights: InklingMtpWeights,
    inv_freq: Vec<f64>,
    caches: Vec<AttnCache>,
    /// Ring buffer of `f_rnn[pos]` (`[hidden]`), indexed by `pos % f_rnn_ring.len()`.
    f_rnn_ring: Vec<Vec<f32>>,
    max_context: usize,
    position: usize,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
}

impl InklingMtpDraft {
    pub fn new(weights: InklingMtpWeights, max_context: usize) -> Result<Self, String> {
        let cfg = &weights.config;
        let hidden = cfg.hidden_size;
        let kv_dim = cfg.kv_dim();
        let block_size = cfg.block_size;
        let half = cfg.head_dim / 2;
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / cfg.head_dim as f64))
            .collect();

        let caches = weights
            .layers
            .iter()
            .map(|layer| {
                let len = if layer.is_local && layer.sliding_window > 0 {
                    (layer.sliding_window + block_size).min(max_context.max(block_size))
                } else {
                    max_context.max(block_size)
                };
                AttnCache::new(KvDtype::F32, kv_dim, len)
            })
            .collect();

        let mut quant_blocks = 0usize;
        let mut consider = |w: &Weight| -> Result<(), String> {
            quant_blocks = quant_blocks.max(quant_blocks_of(w).map_err(|e| e.to_string())?);
            Ok(())
        };
        for layer in &weights.layers {
            for w in [
                &layer.q_proj,
                &layer.k_proj,
                &layer.v_proj,
                &layer.k_proj_ctx,
                &layer.v_proj_ctx,
                &layer.o_proj,
                &layer.gate_proj,
                &layer.up_proj,
                &layer.down_proj,
            ] {
                consider(w)?;
            }
        }
        consider(&weights.markov.markov_w1)?;
        consider(&weights.markov.rnn_proj_weight)?;
        consider(&weights.markov.hidden_out_weight)?;
        // Ensure scratch also accommodates target `unembed` rows of width `hidden`.
        quant_blocks = quant_blocks.max(hidden.div_ceil(32));

        let f_rnn_ring = vec![vec![0.0f32; hidden]; block_size + 1];
        Ok(Self {
            weights,
            inv_freq,
            caches,
            f_rnn_ring,
            max_context,
            position: 0,
            quant_q16: vec![0; quant_blocks * 32],
            quant_scales: vec![0.0; quant_blocks],
        })
    }

    pub fn config(&self) -> &MtpConfig {
        &self.weights.config
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn reset(&mut self) {
        self.position = 0;
        let kv_dim = self.weights.config.kv_dim();
        let block_size = self.weights.config.block_size;
        for (layer, cache) in self.weights.layers.iter().zip(&mut self.caches) {
            let len = if layer.is_local && layer.sliding_window > 0 {
                (layer.sliding_window + block_size).min(self.max_context.max(block_size))
            } else {
                self.max_context.max(block_size)
            };
            *cache = AttnCache::new(KvDtype::F32, kv_dim, len);
        }
        for row in &mut self.f_rnn_ring {
            row.fill(0.0);
        }
    }

    pub fn truncate(&mut self, pos: usize) {
        if pos < self.position {
            self.position = pos;
        }
    }

    fn checkpoint(&self, target_pos: usize) -> MtpDraftCheckpoint {
        let local_caches = self
            .weights
            .layers
            .iter()
            .zip(&self.caches)
            .enumerate()
            .filter(|(_, (layer, _))| layer.is_local && layer.sliding_window > 0)
            .map(|(i, (_, cache))| (i, cache.clone()))
            .collect();
        MtpDraftCheckpoint {
            target_pos,
            position: self.position,
            f_rnn_ring: self.f_rnn_ring.clone(),
            local_caches,
        }
    }

    fn restore(&mut self, ckpt: &MtpDraftCheckpoint) {
        self.position = ckpt.position;
        self.f_rnn_ring = ckpt.f_rnn_ring.clone();
        for (i, cache) in &ckpt.local_caches {
            self.caches[*i] = cache.clone();
        }
    }

    /// Bytes held by the MTP KV caches at `context` positions.
    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        self.caches
            .iter()
            .try_fold(0usize, |acc, c| acc.checked_add(c.bytes_at(context)?))
    }

    /// Injects `n` committed target positions starting at `start_pos` using the
    /// target's captured hidden-state taps (`rows 0..n`).
    pub fn inject(&mut self, taps: &InklingTaps, start_pos: usize, n: usize) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        if start_pos != self.position {
            return Err(format!(
                "inkling mtp inject: expected start_pos {}, got {start_pos}",
                self.position
            ));
        }
        let cfg = &self.weights.config;
        let hidden = cfg.hidden_size;
        let kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let kv_dim = cfg.kv_dim();
        let eps = cfg.rms_norm_eps;
        let num_taps = cfg.target_layer_ids.len();
        if taps.num_taps() != num_taps || taps.rows() < n {
            return Err(format!(
                "inkling mtp inject: taps has {} slots x {} rows, need {num_taps} x {n}",
                taps.num_taps(),
                taps.rows()
            ));
        }

        let mut mix = vec![0.0f32; n * hidden];
        let mut ctx = vec![0.0f32; n * hidden];
        let mut k_all = vec![0.0f32; n * kv_dim];
        let mut v_all = vec![0.0f32; n * kv_dim];

        // 1. Markov head context feature f_rnn (row `num_layers` of fuse_alpha).
        let markov_alpha = &self.weights.fuse_alpha[cfg.num_hidden_layers];
        let ring_len = self.f_rnn_ring.len();
        for row in 0..n {
            let dst = &mut mix[row * hidden..(row + 1) * hidden];
            dst.fill(0.0);
            for (slot, &w) in markov_alpha.iter().enumerate() {
                let tap = taps
                    .row(slot, row)
                    .ok_or_else(|| format!("inkling mtp inject: missing tap ({slot}, {row})"))?;
                for (d, &v) in dst.iter_mut().zip(tap) {
                    *d += w * v;
                }
            }
            let pos = start_pos + row;
            rms_norm(
                &mut self.f_rnn_ring[pos % ring_len][..hidden],
                dst,
                &self.weights.markov.dflare_norm.values,
                eps,
            );
        }

        // 2. Per-layer fused context K/V projection -> k_norm_ctx -> RoPE -> store.
        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            let alpha = &self.weights.fuse_alpha[layer_idx];
            for row in 0..n {
                let m_dst = &mut mix[row * hidden..(row + 1) * hidden];
                m_dst.fill(0.0);
                for (slot, &w) in alpha.iter().enumerate() {
                    let tap = taps.row(slot, row).ok_or_else(|| {
                        format!("inkling mtp inject: missing tap ({slot}, {row})")
                    })?;
                    for (d, &v) in m_dst.iter_mut().zip(tap) {
                        *d += w * v;
                    }
                }
                rms_norm(
                    &mut ctx[row * hidden..(row + 1) * hidden],
                    m_dst,
                    &layer.dflare_norm.values,
                    eps,
                );
            }

            project_batch(
                &mut k_all,
                &layer.k_proj_ctx,
                &ctx,
                n,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            project_batch(
                &mut v_all,
                &layer.v_proj_ctx,
                &ctx,
                n,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;

            let cache = &mut self.caches[layer_idx];
            let cache_len = cache.cache_len();
            let mut head_tmp = vec![0.0f32; head_dim];
            for row in 0..n {
                let pos = start_pos + row;
                let k_row = &mut k_all[row * kv_dim..(row + 1) * kv_dim];
                for h in 0..kv_heads {
                    let hr = h * head_dim..(h + 1) * head_dim;
                    rms_norm(
                        &mut head_tmp,
                        &k_row[hr.clone()],
                        &layer.k_norm_ctx.values,
                        eps,
                    );
                    k_row[hr].copy_from_slice(&head_tmp);
                }
                apply_rope(k_row, kv_heads, head_dim, pos, &self.inv_freq, 1.0);

                let slot = pos % cache_len;
                cache.ensure_pos(slot);
                cache.store(slot, k_row, &v_all[row * kv_dim..(row + 1) * kv_dim]);
            }
        }

        self.position = start_pos + n;
        Ok(())
    }

    /// Drafts `n_draft` tokens (`1..=block_size - 1`) following `anchor` at the
    /// current draft position, returning the greedy drafted tokens and
    /// leaving `self.position` unchanged (block KV is ephemeral).
    pub fn draft_block(
        &mut self,
        anchor: i32,
        n_draft: usize,
        target: &Instance,
    ) -> Result<Vec<i32>, String> {
        let (drafted, _) = self.draft_block_with_logits(anchor, n_draft, target, false)?;
        Ok(drafted)
    }

    /// Same as [`Self::draft_block`], optionally returning the per-slot final
    /// logits `[n_draft][keep_vocab]` for numerical parity testing.
    pub fn draft_block_with_logits(
        &mut self,
        anchor: i32,
        n_draft: usize,
        target: &Instance,
        return_logits: bool,
    ) -> Result<(Vec<i32>, Vec<Vec<f32>>), String> {
        self.draft_block_with_sampler(anchor, n_draft, target, return_logits, None)
    }

    /// Drafts `n_draft` tokens, choosing each slot with `sample_draft` when
    /// provided (stochastic rejection sampling) or argmax otherwise.
    pub fn draft_block_with_sampler(
        &mut self,
        anchor: i32,
        n_draft: usize,
        target: &Instance,
        return_logits: bool,
        mut sample_draft: Option<DraftSampler<'_>>,
    ) -> Result<(Vec<i32>, Vec<Vec<f32>>), String> {
        let cfg = &self.weights.config;
        let max_draft = cfg.block_size.saturating_sub(1);
        if n_draft == 0 || n_draft > max_draft {
            return Err(format!(
                "inkling mtp draft: n_draft {n_draft} outside 1..={max_draft}"
            ));
        }
        let pos = self.position;
        if pos == 0 {
            return Err(
                "inkling mtp draft: cannot draft before any target token is injected".into(),
            );
        }
        let vocab = target.config.vocab_size;
        if anchor < 0 || anchor as usize >= vocab {
            return Err(format!("inkling mtp draft: anchor {anchor} outside vocab"));
        }

        let b = n_draft + 1;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;
        let group = heads / kv_heads;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        // 1. Build block inputs: slot 0 = embed_norm(embed[anchor]), slots 1..B = mask_embed.
        let mut h = vec![0.0f32; b * hidden];
        let mut anchor_raw = vec![0.0f32; hidden];
        embed_row(&target.embeddings, anchor as usize, &mut anchor_raw)
            .map_err(|e| e.to_string())?;
        if let Some(embed_norm) = &target.embedding_norm {
            rms_norm(
                &mut h[..hidden],
                &anchor_raw,
                &embed_norm.values,
                target.rms_epsilon,
            );
        } else {
            h[..hidden].copy_from_slice(&anchor_raw);
        }
        for s in 1..b {
            h[s * hidden..(s + 1) * hidden].copy_from_slice(&self.weights.mask_embed.values);
        }

        // 2. Run the 3 MTP layers with non-causal block attention.
        let mut normed = vec![0.0f32; b * hidden];
        let mut q_all = vec![0.0f32; b * q_dim];
        let mut k_blk = vec![0.0f32; b * kv_dim];
        let mut v_blk = vec![0.0f32; b * kv_dim];
        let mut attn_out = vec![0.0f32; b * q_dim];
        let mut o_out = vec![0.0f32; b * hidden];
        let mut gate_all = vec![0.0f32; b * inter];
        let mut up_all = vec![0.0f32; b * inter];
        let mut mlp_out = vec![0.0f32; b * hidden];
        let mut head_tmp = vec![0.0f32; head_dim];
        let mut scores = Vec::new();

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            for s in 0..b {
                rms_norm(
                    &mut normed[s * hidden..(s + 1) * hidden],
                    &h[s * hidden..(s + 1) * hidden],
                    &layer.input_layernorm.values,
                    eps,
                );
            }
            project_batch(
                &mut q_all,
                &layer.q_proj,
                &normed,
                b,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            project_batch(
                &mut k_blk,
                &layer.k_proj,
                &normed,
                b,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            project_batch(
                &mut v_blk,
                &layer.v_proj,
                &normed,
                b,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;

            for s in 0..b {
                let q_row = &mut q_all[s * q_dim..(s + 1) * q_dim];
                for head in 0..heads {
                    let hr = head * head_dim..(head + 1) * head_dim;
                    rms_norm(&mut head_tmp, &q_row[hr.clone()], &layer.q_norm.values, eps);
                    q_row[hr].copy_from_slice(&head_tmp);
                }
                apply_rope(q_row, heads, head_dim, pos + s, &self.inv_freq, 1.0);

                let k_row = &mut k_blk[s * kv_dim..(s + 1) * kv_dim];
                for head in 0..kv_heads {
                    let hr = head * head_dim..(head + 1) * head_dim;
                    rms_norm(&mut head_tmp, &k_row[hr.clone()], &layer.k_norm.values, eps);
                    k_row[hr].copy_from_slice(&head_tmp);
                }
                apply_rope(k_row, kv_heads, head_dim, pos + s, &self.inv_freq, 1.0);
            }

            // Block-uniform SWA window: every query slot in the block sees
            // [pos.saturating_sub(W), pos) from the context KV cache + all B block tokens.
            let ctx_start = if layer.is_local && layer.sliding_window > 0 {
                pos.saturating_sub(layer.sliding_window)
            } else {
                0
            };
            let n_ctx = pos - ctx_start;
            let n_total = n_ctx + b;
            scores.resize(n_total, 0.0);

            let cache = &self.caches[layer_idx];
            let cache_len = cache.cache_len();
            let k_cache = cache.k_f32().ok_or("inkling mtp: cache is not f32")?;
            let v_cache = cache.v_f32().ok_or("inkling mtp: cache is not f32")?;

            attn_out.fill(0.0);
            for s in 0..b {
                let q_row = &q_all[s * q_dim..(s + 1) * q_dim];
                let out_row = &mut attn_out[s * q_dim..(s + 1) * q_dim];
                for head in 0..heads {
                    let kv_head = head / group;
                    let q_h = &q_row[head * head_dim..(head + 1) * head_dim];
                    let kv_off = kv_head * head_dim;
                    for (t, score) in scores[..n_ctx].iter_mut().enumerate() {
                        let slot = (ctx_start + t) % cache_len;
                        let k_h =
                            &k_cache[slot * kv_dim + kv_off..slot * kv_dim + kv_off + head_dim];
                        *score = dot(q_h, k_h) * inv_sqrt_d;
                    }
                    for j in 0..b {
                        let k_h = &k_blk[j * kv_dim + kv_off..j * kv_dim + kv_off + head_dim];
                        scores[n_ctx + j] = dot(q_h, k_h) * inv_sqrt_d;
                    }
                    softmax(&mut scores[..n_total]);

                    let dst = &mut out_row[head * head_dim..(head + 1) * head_dim];
                    for (t, &w) in scores[..n_ctx].iter().enumerate() {
                        let slot = (ctx_start + t) % cache_len;
                        let v_h =
                            &v_cache[slot * kv_dim + kv_off..slot * kv_dim + kv_off + head_dim];
                        for (d, &v) in dst.iter_mut().zip(v_h) {
                            *d += w * v;
                        }
                    }
                    for (j, &w) in scores[n_ctx..n_total].iter().enumerate() {
                        let v_h = &v_blk[j * kv_dim + kv_off..j * kv_dim + kv_off + head_dim];
                        for (d, &v) in dst.iter_mut().zip(v_h) {
                            *d += w * v;
                        }
                    }
                }
            }

            project_batch(
                &mut o_out,
                &layer.o_proj,
                &attn_out,
                b,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            add(&mut h, &o_out);

            // Dense SwiGLU MLP.
            for s in 0..b {
                rms_norm(
                    &mut normed[s * hidden..(s + 1) * hidden],
                    &h[s * hidden..(s + 1) * hidden],
                    &layer.post_attention_layernorm.values,
                    eps,
                );
            }
            project_batch(
                &mut gate_all,
                &layer.gate_proj,
                &normed,
                b,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            project_batch(
                &mut up_all,
                &layer.up_proj,
                &normed,
                b,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            for (g, &u) in gate_all.iter_mut().zip(&up_all) {
                *g = silu(*g) * u;
            }
            project_batch(
                &mut mlp_out,
                &layer.down_proj,
                &gate_all,
                b,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            add(&mut h, &mlp_out);
        }

        // 3. Final MTP RMSNorm.
        let mut h_out = vec![0.0f32; b * hidden];
        for s in 0..b {
            rms_norm(
                &mut h_out[s * hidden..(s + 1) * hidden],
                &h[s * hidden..(s + 1) * hidden],
                &self.weights.norm.values,
                eps,
            );
        }

        // 4. Sequential RNN-hidden Markov head over slots i = 1..B.
        let rank = cfg.markov_rank;
        let mut state = vec![0.0f32; rank];
        let mut w1_prev = vec![0.0f32; rank];
        let mut joint_in = vec![0.0f32; 2 * rank + 2 * hidden];
        let mut joint = vec![0.0f32; 3 * rank];
        let mut markov_vec = vec![0.0f32; rank];
        let mut delta_h = vec![0.0f32; hidden];
        let mut h_adj = vec![0.0f32; hidden];
        let mut logits = vec![0.0f32; vocab];

        let ring_len = self.f_rnn_ring.len();
        let f_ctx = self.f_rnn_ring[(pos - 1) % ring_len].clone();
        let trim = target.config.unpadded_vocab_size;
        let keep = if trim > 0 && trim < vocab {
            trim
        } else {
            vocab
        };
        let softcap = target.config.final_logit_softcap;

        let mut prev_tok = anchor;
        let mut drafted = Vec::with_capacity(n_draft);
        let mut all_logits = Vec::with_capacity(if return_logits { n_draft } else { 0 });

        for i in 1..b {
            embed_row(
                &self.weights.markov.markov_w1,
                prev_tok as usize,
                &mut w1_prev,
            )
            .map_err(|e| e.to_string())?;

            joint_in[..rank].copy_from_slice(&state);
            joint_in[rank..2 * rank].copy_from_slice(&w1_prev);
            joint_in[2 * rank..2 * rank + hidden]
                .copy_from_slice(&h_out[i * hidden..(i + 1) * hidden]);
            joint_in[2 * rank + hidden..].copy_from_slice(&f_ctx);

            matvec(
                &mut joint,
                &self.weights.markov.rnn_proj_weight,
                &joint_in,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            for (v, &bias) in joint
                .iter_mut()
                .zip(&self.weights.markov.rnn_proj_bias.values)
            {
                *v += bias;
            }

            for r in 0..rank {
                let gate = exact_sigmoid(joint[r]);
                let cand = joint[rank + r].tanh();
                state[r] = gate * state[r] + (1.0 - gate) * cand;
                markov_vec[r] = joint[2 * rank + r].tanh();
            }

            matvec(
                &mut delta_h,
                &self.weights.markov.hidden_out_weight,
                &markov_vec,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            for d in 0..hidden {
                h_adj[d] = h_out[i * hidden + d]
                    + delta_h[d]
                    + self.weights.markov.hidden_out_bias.values[d];
            }

            matvec(
                &mut logits[..vocab],
                &target.output,
                &h_adj,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )
            .map_err(|e| e.to_string())?;
            if softcap != 0.0 {
                softcap_vec(&mut logits[..keep], softcap);
            }

            let next_tok = match sample_draft.as_deref_mut() {
                Some(sample) => {
                    if return_logits {
                        all_logits.push(logits[..keep].to_vec());
                    }
                    sample(&mut logits[..keep])
                }
                None => {
                    if return_logits {
                        all_logits.push(logits[..keep].to_vec());
                    }
                    argmax(&logits[..keep]) as i32
                }
            };
            drafted.push(next_tok);
            prev_tok = next_tok;
        }

        Ok((drafted, all_logits))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

/// CPU Inkling-2-Mini target paired with its integrated MTP drafter.
pub struct InklingMtpModel {
    target: InklingModel,
    draft: InklingMtpDraft,
    speculator: Speculator,
    speculation_enabled: bool,
    draft_checkpoints: Vec<MtpDraftCheckpoint>,
}

impl InklingMtpModel {
    /// Builds a speculative Inkling CPU driver from an [`Instance`] loaded with
    /// [`crate::loader::LoadOptions::load_mtp`] enabled.
    pub fn new(
        mut instance: Instance,
        passes: usize,
        mtp_steps: Option<usize>,
    ) -> Result<Self, String> {
        let weights = instance.inkling_mtp.take().ok_or_else(|| {
            "inkling mtp: instance has no loaded MTP weights (enable --mtp / LoadOptions::load_mtp)"
                .to_string()
        })?;
        Self::from_parts(instance, *weights, passes, mtp_steps)
    }

    /// Builds a speculative Inkling CPU driver from an instance and explicit MTP weights.
    pub fn from_parts(
        instance: Instance,
        weights: InklingMtpWeights,
        passes: usize,
        mtp_steps: Option<usize>,
    ) -> Result<Self, String> {
        let draft_tokens = resolve_mtp_draft_tokens(weights.config.block_size, mtp_steps)?;
        let tap_ids = weights.config.target_layer_ids.clone();
        let block_size = weights.config.block_size;

        let mut target = InklingModel::new(instance, passes)?;
        let total = target.total_visits();
        if let Some(&bad) = tap_ids.iter().find(|&&id| id > total) {
            return Err(format!(
                "inkling mtp: target_layer_id {bad} exceeds executed visits {total} for passes={passes}"
            ));
        }
        target.enable_taps(&tap_ids, PREFILL_CHUNK.max(block_size))?;
        let draft = InklingMtpDraft::new(weights, target.max_context())?;

        Ok(Self {
            target,
            draft,
            speculator: Speculator {
                tokens: draft_tokens,
                confidence: 0.0,
            },
            speculation_enabled: true,
            draft_checkpoints: Vec::new(),
        })
    }

    pub fn target(&self) -> &InklingModel {
        &self.target
    }

    pub fn draft(&self) -> &InklingMtpDraft {
        &self.draft
    }

    pub fn instance(&self) -> &Instance {
        self.target.instance()
    }

    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        let target = self.target.kv_cache_bytes(context)?;
        let draft = self.draft.kv_cache_bytes(context)?;
        target.checked_add(draft)
    }

    pub fn set_speculation_enabled(&mut self, enabled: bool) {
        self.speculation_enabled = enabled;
    }
}

impl GenerateModel for InklingMtpModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        let pos = self.target.position();
        let logits = self.target.forward_token(id)?;
        if self.speculation_enabled && self.target.taps().rows() > 0 {
            self.draft.inject(self.target.taps(), pos, 1)?;
        }
        Ok(logits)
    }

    fn reset(&mut self) {
        self.target.reset();
        self.draft.reset();
        self.draft_checkpoints.clear();
    }

    fn needs_checkpoint(&self) -> bool {
        true
    }

    fn checkpoint(&mut self) {
        self.target.checkpoint();
        let pos = self.target.position();
        let ckpt = self.draft.checkpoint(pos);
        self.draft_checkpoints.retain(|c| c.target_pos < pos);
        self.draft_checkpoints.push(ckpt);
        while self.draft_checkpoints.len() > 2 {
            self.draft_checkpoints.remove(0);
        }
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        let restored = self.target.rewind_to(pos)?;
        let idx = self
            .draft_checkpoints
            .iter()
            .rposition(|c| c.target_pos == restored)?;
        self.draft.restore(&self.draft_checkpoints[idx]);
        self.draft_checkpoints.truncate(idx + 1);
        Some(restored)
    }

    fn rewind(&mut self, pos: usize) -> bool {
        let Some(idx) = self
            .draft_checkpoints
            .iter()
            .rposition(|c| c.target_pos == pos)
        else {
            return false;
        };
        if !self.target.rewind(pos) {
            return false;
        }
        self.draft.restore(&self.draft_checkpoints[idx]);
        self.draft_checkpoints.truncate(idx + 1);
        true
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for chunk in ids.chunks(PREFILL_CHUNK) {
            let pos = self.target.position();
            logits = self.target.prefill_chunk_step(chunk)?;
            if self.speculation_enabled {
                self.draft.inject(self.target.taps(), pos, chunk.len())?;
            }
        }
        Ok(logits)
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        if self.speculation_enabled {
            Some(self)
        } else {
            None
        }
    }
}

impl SpeculativeDraft for InklingMtpModel {
    fn speculator(&self) -> Speculator {
        self.speculator
    }

    fn room(&self) -> usize {
        self.target
            .max_context()
            .saturating_sub(self.target.position())
            .saturating_sub(1)
    }

    fn truncate(&mut self, pos: usize) {
        self.draft.truncate(pos);
    }

    fn speculate(
        &mut self,
        anchor: i32,
        mut n: usize,
        oracle: &mut dyn SpeculateOracle,
    ) -> Result<(Vec<i32>, SpeculateNext), String> {
        let max_draft = self.draft.config().block_size.saturating_sub(1);
        n = n.min(max_draft).min(self.room());
        if n == 0 {
            return Err("inkling mtp: no room for a speculative round".into());
        }
        let pos = self.target.position();
        if self.draft.position() != pos {
            return Err(format!(
                "inkling mtp: draft holds {} positions, target holds {pos}",
                self.draft.position()
            ));
        }

        let (drafted, _) = if oracle.needs_draft_logits() {
            let mut sampler = |logits: &mut [f32]| oracle.sample_draft(logits);
            self.draft.draft_block_with_sampler(
                anchor,
                n,
                self.target.instance(),
                false,
                Some(&mut sampler),
            )?
        } else {
            (
                self.draft.draft_block(anchor, n, self.target.instance())?,
                Vec::new(),
            )
        };
        let mut batch = Vec::with_capacity(n + 1);
        batch.push(anchor);
        batch.extend_from_slice(&drafted);

        let rows = self.target.verify_tokens(&batch)?;
        if rows.len() != n + 1 {
            return Err(format!(
                "inkling mtp: verify returned {} rows, want {}",
                rows.len(),
                n + 1
            ));
        }

        let mut k = 0usize;
        let mut next: Option<SpeculateNext> = None;
        while k < n {
            let mut row = rows[k].clone();
            match oracle.verify(k, &mut row, drafted[k], 0.0) {
                VerifyAction::Accept => k += 1,
                VerifyAction::Reject(rep) => {
                    next = Some(SpeculateNext::Token(rep));
                    break;
                }
            }
        }
        let accepted_count = k + 1;
        let next = next.unwrap_or_else(|| SpeculateNext::Logits(rows[k].clone()));
        self.target.rollback_verify(accepted_count)?;
        self.draft.inject(self.target.taps(), pos, accepted_count)?;

        Ok((batch[..accepted_count].to_vec(), next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{Decoder, Generator};
    use crate::model::Mat;
    use crate::runtime::{InklingMtpLayerWeights, InklingMtpMarkovWeights, LoadedVec};
    use mantle_decoding::sampler::{Sampler, SamplerConfig};
    use mcf::DType;
    use std::path::PathBuf;

    fn det_vec(name: &str, len: usize, seed: u64, scale: f32) -> LoadedVec {
        let mut state = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            values.push(u * scale);
        }
        LoadedVec {
            name: name.to_string(),
            dtype: DType::F32,
            values,
        }
    }

    fn det_weight(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Weight {
        let vec = det_vec(name, rows * cols, seed, scale);
        let mut bytes = Vec::with_capacity(vec.values.len() * 4);
        for v in vec.values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Weight::Dense {
            name: name.to_string(),
            mat: Mat::from_owned(rows, cols, DType::F32, bytes).expect("mat"),
        }
    }

    fn synthetic_mtp_weights(
        hidden: usize,
        vocab: usize,
        total_visits: usize,
        sliding_window: usize,
    ) -> InklingMtpWeights {
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = hidden / heads;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let inter = hidden * 2;
        let rank = 16usize;
        let num_layers = 2usize;
        let tap_ids = vec![0, total_visits / 2, total_visits];

        let mut fuse_alpha = Vec::new();
        for r in 0..=num_layers {
            let raw: Vec<f32> = (0..tap_ids.len())
                .map(|k| ((r * 3 + k) as f32) * 0.25)
                .collect();
            let max_v = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = raw.iter().map(|&v| (v - max_v).exp()).collect();
            let sum: f32 = exps.iter().sum();
            fuse_alpha.push(exps.into_iter().map(|v| v / sum).collect());
        }

        let mut layers = Vec::new();
        for i in 0..num_layers {
            let is_local = i == 0 && sliding_window > 0;
            let s = (i as u64 + 1) * 100;
            layers.push(InklingMtpLayerWeights {
                index: i,
                is_local,
                sliding_window: if is_local { sliding_window } else { 0 },
                dflare_norm: det_vec("dflare_norm", hidden, s + 1, 1.0),
                input_layernorm: det_vec("input_layernorm", hidden, s + 2, 1.0),
                post_attention_layernorm: det_vec("post_attn_norm", hidden, s + 3, 1.0),
                q_proj: det_weight("q_proj", q_dim, hidden, s + 4, 0.2),
                q_norm: det_vec("q_norm", head_dim, s + 5, 1.0),
                k_proj: det_weight("k_proj", kv_dim, hidden, s + 6, 0.2),
                k_norm: det_vec("k_norm", head_dim, s + 7, 1.0),
                v_proj: det_weight("v_proj", kv_dim, hidden, s + 8, 0.2),
                k_proj_ctx: det_weight("k_proj_ctx", kv_dim, hidden, s + 9, 0.2),
                k_norm_ctx: det_vec("k_norm_ctx", head_dim, s + 10, 1.0),
                v_proj_ctx: det_weight("v_proj_ctx", kv_dim, hidden, s + 11, 0.2),
                o_proj: det_weight("o_proj", hidden, q_dim, s + 12, 0.2),
                gate_proj: det_weight("gate_proj", inter, hidden, s + 13, 0.2),
                up_proj: det_weight("up_proj", inter, hidden, s + 14, 0.2),
                down_proj: det_weight("down_proj", hidden, inter, s + 15, 0.2),
            });
        }

        InklingMtpWeights {
            config: MtpConfig {
                hidden_size: hidden,
                num_hidden_layers: num_layers,
                num_attention_heads: heads,
                num_key_value_heads: kv_heads,
                head_dim,
                intermediate_size: inter,
                max_position_embeddings: 4096,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                local_layer_ids: if sliding_window > 0 { vec![0] } else { vec![] },
                sliding_window_size: sliding_window,
                block_size: 4,
                markov_rank: rank,
                target_layer_ids: tap_ids,
            },
            fuse_alpha,
            mask_embed: det_vec("mask_embed", hidden, 777, 0.5),
            norm: det_vec("norm", hidden, 778, 1.0),
            layers,
            markov: InklingMtpMarkovWeights {
                dflare_norm: det_vec("markov_dflare", hidden, 900, 1.0),
                markov_w1: det_weight("markov_w1", vocab, rank, 901, 0.2),
                rnn_proj_weight: det_weight(
                    "rnn_proj_w",
                    3 * rank,
                    2 * rank + 2 * hidden,
                    902,
                    0.1,
                ),
                rnn_proj_bias: det_vec("rnn_proj_b", 3 * rank, 903, 0.1),
                hidden_out_weight: det_weight("hidden_out_w", hidden, rank, 904, 0.2),
                hidden_out_bias: det_vec("hidden_out_b", hidden, 905, 0.1),
            },
        }
    }

    fn load_tiny_instance(max_ctx: usize) -> Instance {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
        crate::loader::load_model(&path, max_ctx, &crate::loader::LoadOptions::default())
            .expect("load tiny inkling")
    }

    #[test]
    fn block_uniform_swa_attends_anchor_window_and_masks_older_positions() {
        let target = load_tiny_instance(64);
        let hidden = target.config.embedding_length;
        let vocab = target.config.vocab_size;
        let window = 4usize;

        // Build a 1-layer local MTP drafter with sliding_window = 4.
        let mut weights = synthetic_mtp_weights(hidden, vocab, 12, window);
        weights.config.num_hidden_layers = 1;
        weights.layers.truncate(1);
        weights.fuse_alpha = vec![weights.fuse_alpha[0].clone(), weights.fuse_alpha[2].clone()];

        let mut taps = InklingTaps::default();
        taps.configure(&weights.config.target_layer_ids, 12, hidden, 1)
            .expect("taps");

        let mut draft = InklingMtpDraft::new(weights, 64).expect("draft");
        // Inject 8 positions (0..8), so pos = 8; anchor window keeps [4, 5, 6, 7], masks [0..4).
        let mut tiny = InklingModel::new(load_tiny_instance(64), 1).expect("tiny");
        tiny.enable_taps(&draft.config().target_layer_ids, 8)
            .expect("enable");
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8];
        tiny.prefill_chunk_step(&prompt).expect("prefill");
        draft.inject(tiny.taps(), 0, prompt.len()).expect("inject");
        assert_eq!(draft.position(), 8);

        let (_, base_logits) = draft
            .draft_block_with_logits(9, 3, &target, true)
            .expect("base draft");

        // Perturb KV cache at position 3 (pos - window - 1 = 3, OUTSIDE window): must NOT move logits.
        let kv_dim = draft.config().kv_dim();
        let cache_len = draft.caches[0].cache_len();
        let huge = vec![100.0f32; kv_dim];
        draft.caches[0].store(3 % cache_len, &huge, &huge);
        let (_, after_outside) = draft
            .draft_block_with_logits(9, 3, &target, true)
            .expect("after outside");
        assert_eq!(
            base_logits, after_outside,
            "position pos - W - 1 must be masked for all block slots"
        );

        // Perturb KV cache at position 4 (pos - window = 4, INSIDE window): MUST move logits.
        draft.caches[0].store(4 % cache_len, &huge, &huge);
        let (_, after_inside) = draft
            .draft_block_with_logits(9, 3, &target, true)
            .expect("after inside");
        let diff = base_logits[2]
            .iter()
            .zip(&after_inside[2])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff > 1e-3,
            "position pos - W must be visible to the last block slot (block-uniform SWA), diff={diff}"
        );
    }

    #[test]
    fn unfolded_and_folded_markov_head_produce_matching_logits() {
        let target = load_tiny_instance(64);
        let hidden = target.config.embedding_length;
        let vocab = target.config.vocab_size;
        let weights = synthetic_mtp_weights(hidden, vocab, 12, 0);
        let rank = weights.config.markov_rank;
        let trim = target.config.unpadded_vocab_size;
        let keep = if trim > 0 && trim < vocab {
            trim
        } else {
            vocab
        };

        // Pick a synthetic H_out and markov vector, compare unfolded vs folded.
        let h_out = det_vec("h_out", hidden, 55, 0.5).values;
        let markov = det_vec("markov", rank, 56, 0.5).values;
        let mut q16 = vec![0i16; hidden.max(rank).div_ceil(32) * 32];
        let mut qs = vec![0.0f32; hidden.max(rank).div_ceil(32)];

        // Unfolded: unembed @ (H_out + hidden_out @ markov + bias)
        let mut delta_h = vec![0.0f32; hidden];
        matvec(
            &mut delta_h,
            &weights.markov.hidden_out_weight,
            &markov,
            &mut q16,
            &mut qs,
        )
        .unwrap();
        let h_adj: Vec<f32> = (0..hidden)
            .map(|d| h_out[d] + delta_h[d] + weights.markov.hidden_out_bias.values[d])
            .collect();
        let mut unfolded = vec![0.0f32; vocab];
        matvec(&mut unfolded, &target.output, &h_adj, &mut q16, &mut qs).unwrap();

        // Folded: unembed @ H_out + (unembed @ hidden_out) @ markov + (unembed @ bias)
        let mut base = vec![0.0f32; vocab];
        matvec(&mut base, &target.output, &h_out, &mut q16, &mut qs).unwrap();
        let mut bias_folded = vec![0.0f32; vocab];
        matvec(
            &mut bias_folded,
            &target.output,
            &weights.markov.hidden_out_bias.values,
            &mut q16,
            &mut qs,
        )
        .unwrap();
        // Column-wise unembed @ hidden_out @ markov
        let mut w2_markov = vec![0.0f32; vocab];
        let mut col_vec = vec![0.0f32; hidden];
        let mut col_out = vec![0.0f32; vocab];
        for (r, &m) in markov.iter().enumerate().take(rank) {
            // extract column r of hidden_out [hidden, rank]
            let raw = weights.markov.hidden_out_weight.raw();
            for (d, dst) in col_vec.iter_mut().enumerate().take(hidden) {
                let off = (d * rank + r) * 4;
                *dst = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            }
            matvec(&mut col_out, &target.output, &col_vec, &mut q16, &mut qs).unwrap();
            for v in 0..keep {
                w2_markov[v] += col_out[v] * m;
            }
        }
        let max_diff = (0..keep)
            .map(|v| (unfolded[v] - (base[v] + w2_markov[v] + bias_folded[v])).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "unfolded vs folded diff {max_diff:.3e}");
    }

    #[test]
    fn speculative_greedy_generation_matches_plain_inkling_bit_for_bit() {
        struct NoopDecoder;
        impl Decoder for NoopDecoder {
            fn decode(&self, _ids: &[i32]) -> Result<String, String> {
                Ok(String::new())
            }
        }

        let prompt = [3i32, 7, 11, 5, 2];
        let steps = 20i64;
        let greedy = || {
            Sampler::new(SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            })
        };

        // Baseline: plain InklingModel.
        let base_inst = load_tiny_instance(64);
        let passes = base_inst.config.loop_passes_max.max(1);
        let plain = InklingModel::new(base_inst, passes).expect("plain");
        let total_visits = plain.total_visits();
        let mut plain_gen = Generator::new(plain, greedy(), NoopDecoder, vec![]);
        let (plain_out, plain_stats) = plain_gen.run(&prompt, steps, None).expect("plain run");
        assert_eq!(plain_stats.tokens_generated, steps as usize);

        // Speculative: InklingMtpModel with synthetic MTP weights.
        let spec_inst = load_tiny_instance(64);
        let hidden = spec_inst.config.embedding_length;
        let vocab = spec_inst.config.vocab_size;
        let weights = synthetic_mtp_weights(hidden, vocab, total_visits, 4);
        let mtp_model =
            InklingMtpModel::from_parts(spec_inst, weights, passes, None).expect("mtp model");
        let mut spec_gen = Generator::new(mtp_model, greedy(), NoopDecoder, vec![]);
        let (spec_out, spec_stats) = spec_gen.run(&prompt, steps, None).expect("spec run");

        assert!(
            spec_stats.spec_rounds > 0,
            "speculative loop must have executed rounds"
        );
        assert_eq!(
            spec_out, plain_out,
            "greedy tokens under MTP must match plain decode identically"
        );
    }

    #[test]
    fn speculative_stochastic_sampling_runs_without_greedy_collapse() {
        struct NoopDecoder;
        impl Decoder for NoopDecoder {
            fn decode(&self, _ids: &[i32]) -> Result<String, String> {
                Ok(String::new())
            }
        }

        let prompt = [3i32, 7, 11, 5, 2];
        let spec_inst = load_tiny_instance(64);
        let passes = spec_inst.config.loop_passes_max.max(1);
        let total_visits = InklingModel::new(load_tiny_instance(64), passes)
            .expect("plain")
            .total_visits();
        let hidden = spec_inst.config.embedding_length;
        let vocab = spec_inst.config.vocab_size;
        let weights = synthetic_mtp_weights(hidden, vocab, total_visits, 4);
        let mtp_model =
            InklingMtpModel::from_parts(spec_inst, weights, passes, None).expect("mtp model");
        let sampler = Sampler::new(SamplerConfig {
            seed: 42,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            ..Default::default()
        });
        let mut spec_gen = Generator::new(mtp_model, sampler, NoopDecoder, vec![]);
        let (out, stats) = spec_gen.run(&prompt, 16, None).expect("stochastic run");
        assert_eq!(out.len(), prompt.len() + 16);
        assert!(stats.spec_rounds > 0);
        assert!(stats.spec_drafted > 0);
    }
}
