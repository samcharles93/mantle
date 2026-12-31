//! Tap drafter: a speculative drafter that reads the target's hidden states
//! at configured layer visits and drafts a block of tokens from them.
//!
//! The drafter ships inside the target container and shares the target's
//! `embed`, `embed_norm` and `unembed` tensors. A row-wise softmax over
//! `fuse_weight` fuses the tapped hidden states per drafter layer, projecting
//! each committed target position into per-layer context KV caches
//! (`k_proj_ctx`/`v_proj_ctx`/`k_norm_ctx` plus NeoX RoPE) and a Markov context
//! vector `f_rnn`.
//!
//! Drafting runs a non-causal block `[embed_norm(embed[anchor]), mask_embed x n]`
//! through the dense GQA + SwiGLU layers, with block-uniform SWA on local
//! layers, then a sequential gated RNN Markov head that adds a low-rank hidden
//! adjustment before the target's `unembed` and softcap. Inkling-2-Mini ships
//! a 3-layer drafter with four taps.

use mantle_ops::{
    activations::{exact_sigmoid, silu, softcap_vec},
    elementwise::add,
    norm::rms_norm,
    rope::apply_rope,
    softmax::softmax,
};

use crate::forward::{embed_row, matvec, quant_blocks_of};
use crate::kv::{AttnCache, KvDtype};
use crate::prefill::project_batch;
use crate::runtime::{Instance, MtpConfig, TapDrafterWeights, Weight};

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
        return Err(format!("tap drafter: block_size {block_size} must be >= 2"));
    }
    let max_draft = block_size - 1;
    match requested {
        None | Some(0) => Ok(max_draft),
        Some(n) if n == block_size => Ok(max_draft),
        Some(n) if (1..=max_draft).contains(&n) => Ok(n),
        Some(n) => Err(format!(
            "tap drafter: mtp-steps {n} outside 1..={block_size}"
        )),
    }
}

/// Callback used to sample each draft token from logit slice `[keep_vocab]`.
pub type DraftSampler<'a> = &'a mut dyn FnMut(&mut [f32]) -> i32;

pub(crate) struct TapDrafterCheckpoint {
    pub(crate) target_pos: usize,
    position: usize,
    f_rnn_ring: Vec<Vec<f32>>,
    local_caches: Vec<(usize, AttnCache)>,
}

/// CPU state and weights for a tap drafter.
pub struct TapDrafter {
    weights: TapDrafterWeights,
    inv_freq: Vec<f64>,
    caches: Vec<AttnCache>,
    /// Ring buffer of `f_rnn[pos]` (`[hidden]`), indexed by `pos % f_rnn_ring.len()`.
    f_rnn_ring: Vec<Vec<f32>>,
    max_context: usize,
    position: usize,
    cache_type: KvDtype,
    k_f32_tmp: Vec<f32>,
    v_f32_tmp: Vec<f32>,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
}

impl TapDrafter {
    pub fn new(weights: TapDrafterWeights, max_context: usize) -> Result<Self, String> {
        Self::new_with_kv(weights, max_context, KvDtype::F32)
    }

    pub fn new_with_kv(
        weights: TapDrafterWeights,
        max_context: usize,
        cache_type: KvDtype,
    ) -> Result<Self, String> {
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
                AttnCache::new(cache_type, kv_dim, len)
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
            cache_type,
            k_f32_tmp: Vec::new(),
            v_f32_tmp: Vec::new(),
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
            *cache = AttnCache::new(self.cache_type, kv_dim, len);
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

    pub(crate) fn checkpoint(&self, target_pos: usize) -> TapDrafterCheckpoint {
        let local_caches = self
            .weights
            .layers
            .iter()
            .zip(&self.caches)
            .enumerate()
            .filter(|(_, (layer, _))| layer.is_local && layer.sliding_window > 0)
            .map(|(i, (_, cache))| (i, cache.clone()))
            .collect();
        TapDrafterCheckpoint {
            target_pos,
            position: self.position,
            f_rnn_ring: self.f_rnn_ring.clone(),
            local_caches,
        }
    }

    pub(crate) fn restore(&mut self, ckpt: &TapDrafterCheckpoint) {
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
    pub fn inject(&mut self, taps: &VisitTaps, start_pos: usize, n: usize) -> Result<(), String> {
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
            let (k_cache, v_cache) =
                cache.materialize_f32(cache_len, &mut self.k_f32_tmp, &mut self.v_f32_tmp);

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

/// Captured target hidden states for tap drafting.
///
/// Records rows from the most recent forward/prefill/verify call for the
/// configured executed visit indices (`0..total_visits` capture the layer
/// input entering that executed visit; `total_visits` captures the final
/// post-`output_norm` vector).
#[derive(Clone, Debug, Default)]
pub struct VisitTaps {
    visit_ids: Vec<usize>,
    slots: Vec<usize>,
    hidden: usize,
    capacity: usize,
    rows: usize,
    data: Vec<f32>,
}

impl VisitTaps {
    pub fn configure(
        &mut self,
        visit_ids: &[usize],
        total_visits: usize,
        hidden: usize,
        capacity: usize,
    ) -> Result<(), String> {
        let mut slots = vec![usize::MAX; total_visits + 1];
        for (slot, &id) in visit_ids.iter().enumerate() {
            if id > total_visits {
                return Err(format!(
                    "visit taps: visit id {id} exceeds total visits {total_visits}"
                ));
            }
            if slots[id] != usize::MAX {
                return Err(format!("visit taps: duplicate visit id {id}"));
            }
            slots[id] = slot;
        }
        let cap = capacity.max(1);
        self.visit_ids = visit_ids.to_vec();
        self.slots = slots;
        self.hidden = hidden;
        self.capacity = cap;
        self.rows = 0;
        self.data.clear();
        self.data.resize(visit_ids.len() * cap * hidden, 0.0);
        Ok(())
    }

    pub fn is_enabled(&self) -> bool {
        !self.visit_ids.is_empty()
    }

    pub fn visit_ids(&self) -> &[usize] {
        &self.visit_ids
    }

    pub fn num_taps(&self) -> usize {
        self.visit_ids.len()
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn wants(&self, exec_visit: usize) -> bool {
        self.slots
            .get(exec_visit)
            .is_some_and(|&slot| slot != usize::MAX)
    }

    pub(crate) fn ensure_capacity(&mut self, rows: usize) {
        if rows <= self.capacity || self.visit_ids.is_empty() {
            return;
        }
        self.capacity = rows;
        self.data
            .resize(self.visit_ids.len() * self.capacity * self.hidden, 0.0);
    }

    pub(crate) fn reset_rows(&mut self) {
        self.rows = 0;
    }

    pub(crate) fn record_row(&mut self, exec_visit: usize, row: usize, x: &[f32]) {
        let Some(&slot) = self.slots.get(exec_visit) else {
            return;
        };
        if slot == usize::MAX || row >= self.capacity || x.len() < self.hidden {
            return;
        }
        let base = (slot * self.capacity + row) * self.hidden;
        self.data[base..base + self.hidden].copy_from_slice(&x[..self.hidden]);
        if row + 1 > self.rows {
            self.rows = row + 1;
        }
    }

    pub(crate) fn record_batch(&mut self, exec_visit: usize, n: usize, x_seq: &[f32]) {
        let Some(&slot) = self.slots.get(exec_visit) else {
            return;
        };
        if slot == usize::MAX || n == 0 || n > self.capacity || x_seq.len() < n * self.hidden {
            return;
        }
        let base = slot * self.capacity * self.hidden;
        self.data[base..base + n * self.hidden].copy_from_slice(&x_seq[..n * self.hidden]);
        if n > self.rows {
            self.rows = n;
        }
    }

    pub fn row(&self, slot: usize, row: usize) -> Option<&[f32]> {
        if slot >= self.visit_ids.len() || row >= self.rows || self.hidden == 0 {
            return None;
        }
        let base = (slot * self.capacity + row) * self.hidden;
        self.data.get(base..base + self.hidden)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::inkling::InklingModel;
    use crate::model::Mat;
    use crate::runtime::{LoadedVec, TapDrafterLayerWeights, TapDrafterMarkovWeights};
    use mcf::DType;
    use std::path::PathBuf;

    pub(crate) fn det_vec(name: &str, len: usize, seed: u64, scale: f32) -> LoadedVec {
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

    pub(crate) fn det_weight(
        name: &str,
        rows: usize,
        cols: usize,
        seed: u64,
        scale: f32,
    ) -> Weight {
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

    pub(crate) fn synthetic_mtp_weights(
        hidden: usize,
        vocab: usize,
        total_visits: usize,
        sliding_window: usize,
    ) -> TapDrafterWeights {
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
            layers.push(TapDrafterLayerWeights {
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

        TapDrafterWeights {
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
            markov: TapDrafterMarkovWeights {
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

    pub(crate) fn load_tiny_instance(max_ctx: usize) -> Instance {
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

        let mut taps = VisitTaps::default();
        taps.configure(&weights.config.target_layer_ids, 12, hidden, 1)
            .expect("taps");

        let mut draft = TapDrafter::new(weights, 64).expect("draft");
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
}
