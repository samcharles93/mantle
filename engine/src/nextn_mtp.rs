//! Qwen4 next-token prediction (`mtp.*`) speculative decoding driver on CPU.
//!
//! Runs the checkpoint's single full-attention QSA + MoE prediction block
//! inside a lightweight one-layer [`DenseModel`] sharing the target's token
//! tables (`embeddings` and `output`) through zero-copy `Weight` clones.
//!
//! The trunk's pre-head-mixer residual streams `h_{t}` (shape
//! `[streams * hidden]`) pair with the next token `token_{t + 1}` at position
//! `t`:
//!
//! ```text
//! h_norm = rms_norm(h, mtp.hidden_norm, eps)        // one RMS over all streams * hidden
//! e_norm = rms_norm(embed(token), mtp.embedding_norm, eps)
//! res_hc[s] = fc_embedding(e_norm) + fc_hidden(h_norm[s])
//! res_hc' = mtp.layer(res_hc, pos)
//! logits  = lm_head(head_mixer(res_hc'))
//! ```
//!
//! For `n_draft > 1`, draft step `j >= 1` feeds `(res_hc'_{j - 1}, draft_{j - 1})`
//! back into the block at `pos + j`. After target verification, steps `1..` are
//! discarded (restoring the QSA tail saved after step `0`), and any accepted
//! draft tokens `0..k` are re-fed with the trunk's own `h_{P + j}` so the
//! block's KV/QSA state always holds committed trunk hidden states.

use mantle_ops::norm::rms_norm;

use crate::forward::{
    ForwardError, Model as DenseModel, embed_row, finish_logits, matvec, quant_blocks_of,
    scale_embeddings,
};
use crate::generate::{
    Model as GenerateModel, SpeculateNext, SpeculateOracle, SpeculativeDraft, Speculator,
    accept_block,
};
use crate::runtime::{HeadInput, Instance, LoadedVec, NextnMtpWeights, Weight};

/// Maximum multi-step draft depth allowed for a single-block next-token head.
pub const MAX_NEXTN_MTP_STEPS: usize = 8;

/// Resolves draft steps per speculative round for Qwen4 `nextn_mtp`.
///
/// Unset or zero defaults to `1` (the single trained prediction step).
pub fn resolve_nextn_mtp_draft_tokens(requested: Option<usize>) -> Result<usize, String> {
    match requested {
        None | Some(0) => Ok(1),
        Some(n) if (1..=MAX_NEXTN_MTP_STEPS).contains(&n) => Ok(n),
        Some(n) => Err(format!(
            "nextn_mtp: mtp-steps {n} outside 1..={MAX_NEXTN_MTP_STEPS}"
        )),
    }
}

type DraftChain = (Vec<i32>, Vec<Vec<f32>>, Option<Vec<f32>>);

struct NextnMtpCheckpoint {
    pos: usize,
    last_trunk_h: Vec<f32>,
    has_last_h: bool,
    qsa_tail: Option<Vec<f32>>,
}

/// CPU speculative decoder pairing a Qwen4 target [`DenseModel`] with its
/// loaded [`NextnMtpWeights`] prediction block.
pub struct NextnMtpModel {
    target: DenseModel,
    mtp: DenseModel,
    embedding_norm: LoadedVec,
    hidden_norm: LoadedVec,
    embedding_proj: Weight,
    hidden_proj: Weight,
    streams: usize,
    hidden: usize,
    draft_tokens: usize,
    last_trunk_h: Vec<f32>,
    has_last_h: bool,
    checkpoints: Vec<NextnMtpCheckpoint>,
    // Reusable scratch for embedding/hidden fusion and single-row matvecs.
    e_raw: Vec<f32>,
    e_norm: Vec<f32>,
    e_proj: Vec<f32>,
    h_norm: Vec<f32>,
    h_proj: Vec<f32>,
    res_hc: Vec<f32>,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
}

impl NextnMtpModel {
    /// Consumes `instance` (which must carry `nextn_mtp`) and builds both the
    /// trunk driver and its one-layer prediction driver.
    pub fn new(mut instance: Instance, requested_steps: Option<usize>) -> Result<Self, String> {
        let mtp_weights = instance
            .nextn_mtp
            .take()
            .ok_or_else(|| "this model has no nextn MTP head".to_string())?;
        let draft_tokens = resolve_nextn_mtp_draft_tokens(requested_steps)?;
        Self::build(instance, *mtp_weights, draft_tokens)
    }

    fn build(
        target_instance: Instance,
        mtp_weights: NextnMtpWeights,
        draft_tokens: usize,
    ) -> Result<Self, String> {
        let hidden = target_instance.config.embedding_length;
        let streams = mtp_weights.head_mixer.streams;
        let stream_width = streams * hidden;
        if hidden == 0 || streams < 2 {
            return Err(format!(
                "nextn_mtp: invalid stream geometry streams={streams} hidden={hidden}"
            ));
        }
        if mtp_weights.embedding_norm.values.len() != hidden
            || mtp_weights.hidden_norm.values.len() != stream_width
        {
            return Err(
                "nextn_mtp: input norm width disagrees with hidden/stream dims".to_string(),
            );
        }
        if mtp_weights.embedding_proj.rows() != hidden
            || mtp_weights.embedding_proj.cols() != hidden
            || mtp_weights.hidden_proj.rows() != hidden
            || mtp_weights.hidden_proj.cols() != hidden
        {
            return Err("nextn_mtp: fc_embedding/fc_hidden must be [hidden, hidden]".to_string());
        }
        if mtp_weights.layer.ngram_embed.is_some() {
            return Err(
                "nextn_mtp: n-gram PLE inside the prediction block is unsupported".to_string(),
            );
        }

        let mut quant_blocks = 0usize;
        quant_blocks = quant_blocks
            .max(quant_blocks_of(&mtp_weights.embedding_proj).map_err(|e| e.to_string())?);
        quant_blocks =
            quant_blocks.max(quant_blocks_of(&mtp_weights.hidden_proj).map_err(|e| e.to_string())?);

        let mut mtp_layer = mtp_weights.layer;
        mtp_layer.index = 0;
        let head_dim = target_instance.head_dim.max(mtp_layer.head_dim);
        let head_count = target_instance.head_count;
        let max_head_kv = target_instance.max_head_kv.max(mtp_layer.head_kv);
        let max_q_dim = target_instance.max_q_dim.max(head_count * head_dim);
        let max_kv_stride = target_instance.max_kv_stride.max(mtp_layer.kv_stride());
        let mut mtp_cfg = target_instance.config.clone();
        mtp_cfg.block_count = 1;
        mtp_cfg.head_count_kv = vec![mtp_layer.head_kv];
        let mtp_instance = Instance {
            config: mtp_cfg,
            embeddings: target_instance.embeddings.clone(),
            embedding_norm: target_instance.embedding_norm.clone(),
            input_affine: None,
            attention_residual_output_query: None,
            message_queries: None,
            output: target_instance.output.clone(),
            head_input: HeadInput::Streams(Box::new(mtp_weights.head_mixer)),
            layers: vec![mtp_layer],
            rms_epsilon: target_instance.rms_epsilon,
            max_context: target_instance.max_context,
            head_dim,
            head_count,
            max_head_kv,
            max_q_dim,
            max_kv_stride,
            rope_inv_freq: target_instance.rope_inv_freq.clone(),
            rope_attn_scale: target_instance.rope_attn_scale,
            rope_inv_freq_local: target_instance.rope_inv_freq_local.clone(),
            rope_attn_scale_local: target_instance.rope_attn_scale_local,
            mu_p_scale: target_instance.mu_p_scale,
            rope_local_only: false,
            mrope: None,
            per_layer_inputs: None,
            audio: None,
            vision: None,
            declared_towers: Vec::new(),
            tap_drafter: None,
            nextn_mtp: None,
            latent_loop: None,
            mistral5: None,
        };
        let target = DenseModel::new(target_instance).map_err(|e| e.to_string())?;
        if !target.has_streams() {
            return Err("nextn_mtp: target decoder must use hyper-connection streams".to_string());
        }
        let mtp = DenseModel::new(mtp_instance).map_err(|e| e.to_string())?;

        Ok(Self {
            target,
            mtp,
            embedding_norm: mtp_weights.embedding_norm,
            hidden_norm: mtp_weights.hidden_norm,
            embedding_proj: mtp_weights.embedding_proj,
            hidden_proj: mtp_weights.hidden_proj,
            streams,
            hidden,
            draft_tokens,
            last_trunk_h: vec![0.0; stream_width],
            has_last_h: false,
            checkpoints: Vec::new(),
            e_raw: vec![0.0; hidden],
            e_norm: vec![0.0; hidden],
            e_proj: vec![0.0; hidden],
            h_norm: vec![0.0; stream_width],
            h_proj: vec![0.0; hidden],
            res_hc: vec![0.0; stream_width],
            quant_q16: vec![0i16; quant_blocks * 32],
            quant_scales: vec![0.0f32; quant_blocks],
        })
    }

    pub fn instance(&self) -> &Instance {
        self.target.instance()
    }

    pub fn draft_tokens(&self) -> usize {
        self.draft_tokens
    }

    /// Combined KV cache bytes across target and prediction block at `context`.
    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        let trunk = self.target.instance().kv_cache_bytes(context)?;
        let mtp = self.mtp.instance().kv_cache_bytes(context)?;
        trunk.checked_add(mtp)
    }

    /// Lowers the context limit on both trunk and prediction block.
    pub fn limit_context(&mut self, context: usize) {
        self.target.limit_context(context);
        self.mtp.limit_context(context);
    }

    fn fuse_input(&mut self, h_prev: &[f32], token: i32) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let eps = self.target.instance().rms_epsilon;
        let fwd_cfg = self.target.forward_config();
        let mu_p = self.target.instance().mu_p_scale;

        embed_row(
            &self.target.instance().embeddings,
            token as usize,
            &mut self.e_raw,
        )?;
        scale_embeddings(&mut self.e_raw, &fwd_cfg, mu_p);
        rms_norm(
            &mut self.e_norm,
            &self.e_raw,
            &self.embedding_norm.values,
            eps,
        );
        // One RMS over the full flattened stream residual, matching `pre_fc_norm_hidden`.
        rms_norm(&mut self.h_norm, h_prev, &self.hidden_norm.values, eps);

        matvec(
            &mut self.e_proj,
            &self.embedding_proj,
            &self.e_norm,
            &mut self.quant_q16,
            &mut self.quant_scales,
        )?;
        for s in 0..self.streams {
            let start = s * hidden;
            let end = start + hidden;
            matvec(
                &mut self.h_proj,
                &self.hidden_proj,
                &self.h_norm[start..end],
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
            let out = &mut self.res_hc[start..end];
            for i in 0..hidden {
                out[i] = self.e_proj[i] + self.h_proj[i];
            }
        }
        Ok(())
    }

    fn step_mtp(
        &mut self,
        h_prev: &[f32],
        token: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Vec<f32>, String> {
        self.fuse_input(h_prev, token).map_err(|e| e.to_string())?;
        let mut logits = self
            .mtp
            .forward_from_streams(&self.res_hc, pos, want_logits)
            .map_err(|e| e.to_string())?;
        if want_logits {
            finish_logits(&self.target.forward_config(), &mut logits);
        }
        Ok(logits)
    }

    fn sync_mtp_pos(&mut self, pos: usize, saved_tail: Option<&[f32]>) {
        self.mtp.truncate_qsa_layer(0, pos, saved_tail);
    }

    fn draft_chain(
        &mut self,
        anchor: i32,
        n_draft: usize,
        oracle: &mut dyn SpeculateOracle,
    ) -> Result<DraftChain, String> {
        let pos = self.target.pos();
        let width = self.streams * self.hidden;
        if pos == 0 || !self.has_last_h {
            return Err("nextn_mtp: cannot draft before any target token is processed".to_string());
        }
        let mut h_prev = self.last_trunk_h[..width].to_vec();
        let mut prev_tok = anchor;
        let mut drafted = Vec::with_capacity(n_draft);
        let mut draft_dists = Vec::with_capacity(if oracle.needs_draft_logits() {
            n_draft
        } else {
            0
        });
        let mut tail_after_step0 = None;

        for step in 0..n_draft {
            let mut logits = self.step_mtp(&h_prev, prev_tok, pos - 1 + step, true)?;
            if step == 0 && n_draft > 1 {
                tail_after_step0 = self.mtp.qsa_tail(0);
            }
            if step + 1 < n_draft {
                h_prev.copy_from_slice(self.mtp.stream_state());
            }
            let tok = if oracle.needs_draft_logits() {
                let sampled = oracle.sample_draft(&mut logits);
                draft_dists.push(logits);
                sampled
            } else {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(idx, _)| idx as i32)
            };
            drafted.push(tok);
            prev_tok = tok;
        }
        Ok((drafted, draft_dists, tail_after_step0))
    }
}

impl GenerateModel for NextnMtpModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        let prev_pos = self.target.pos();
        if prev_pos > 0 && self.has_last_h && self.mtp.pos() + 1 == prev_pos {
            let h_prev = self.last_trunk_h.clone();
            let _ = self.step_mtp(&h_prev, id, prev_pos - 1, false)?;
        }
        let logits = self.target.forward_token(id).map_err(|e| e.to_string())?;
        self.last_trunk_h
            .copy_from_slice(self.target.stream_state());
        self.has_last_h = true;
        Ok(logits)
    }

    fn reset(&mut self) {
        self.target.reset();
        self.mtp.reset();
        self.has_last_h = false;
        self.last_trunk_h.fill(0.0);
        self.checkpoints.clear();
    }

    fn rewind(&mut self, pos: usize) -> bool {
        if !self.target.rewind(pos) {
            return false;
        }
        if pos == 0 {
            self.mtp.reset();
            self.has_last_h = false;
            return true;
        }
        if let Some(ckpt) = self.checkpoints.iter().find(|c| c.pos == pos) {
            let tail = ckpt.qsa_tail.clone();
            self.last_trunk_h.copy_from_slice(&ckpt.last_trunk_h);
            self.has_last_h = ckpt.has_last_h;
            self.sync_mtp_pos(pos - 1, tail.as_deref());
            self.checkpoints.retain(|c| c.pos <= pos);
            return true;
        }
        false
    }

    fn needs_checkpoint(&self) -> bool {
        true
    }

    fn checkpoint(&mut self) {
        self.target.checkpoint();
        let pos = self.target.pos();
        self.checkpoints.retain(|c| c.pos < pos);
        self.checkpoints.push(NextnMtpCheckpoint {
            pos,
            last_trunk_h: self.last_trunk_h.clone(),
            has_last_h: self.has_last_h,
            qsa_tail: self.mtp.qsa_tail(0),
        });
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        let target_pos = self.target.rewind_to(pos)?;
        if target_pos == 0 {
            self.mtp.reset();
            self.has_last_h = false;
            self.checkpoints.clear();
            return Some(0);
        }
        if let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == target_pos) {
            let tail = self.checkpoints[idx].qsa_tail.clone();
            self.last_trunk_h
                .copy_from_slice(&self.checkpoints[idx].last_trunk_h);
            self.has_last_h = self.checkpoints[idx].has_last_h;
            self.sync_mtp_pos(target_pos - 1, tail.as_deref());
            self.checkpoints.truncate(idx + 1);
            return Some(target_pos);
        }
        None
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let width = self.streams * self.hidden;
        let (logits, streams_flat) = self
            .target
            .prefill_capturing_streams(ids)
            .map_err(|e| e.to_string())?;
        let n = ids.len();
        if streams_flat.len() != n * width {
            return Err(format!(
                "nextn_mtp: expected {} stream floats from prefill, got {}",
                n * width,
                streams_flat.len()
            ));
        }
        let base_pos = self.target.pos() - n;
        for j in 0..n {
            if j == 0 && base_pos > 0 && self.has_last_h && self.mtp.pos() + 1 == base_pos {
                let h_prev = self.last_trunk_h.clone();
                let _ = self.step_mtp(&h_prev, ids[0], base_pos - 1, false)?;
            }
            if j + 1 < n {
                let h_row = &streams_flat[j * width..(j + 1) * width];
                let _ = self.step_mtp(h_row, ids[j + 1], base_pos + j, false)?;
            }
        }
        self.last_trunk_h
            .copy_from_slice(&streams_flat[(n - 1) * width..n * width]);
        self.has_last_h = true;
        Ok(logits)
    }

    fn prefill_fallback(&self) -> Option<String> {
        self.target.prefill_stats().fallback_reason.clone()
    }

    fn forward_block(&mut self, _ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        None
    }

    fn commit_block(&mut self, _keep: usize) -> Result<(), String> {
        Err("nextn_mtp does not run external verify blocks".to_string())
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        Some(self)
    }
}

impl SpeculativeDraft for NextnMtpModel {
    fn speculator(&self) -> Speculator {
        Speculator {
            tokens: self.draft_tokens,
            confidence: 0.0,
        }
    }

    fn room(&self) -> usize {
        self.target
            .max_context()
            .saturating_sub(self.target.pos())
            .saturating_sub(1)
    }

    fn min_draft_tokens(&self) -> usize {
        1
    }

    fn truncate(&mut self, pos: usize) {
        if pos == 0 {
            self.reset();
        }
    }

    fn speculate(
        &mut self,
        anchor: i32,
        n: usize,
        oracle: &mut dyn SpeculateOracle,
    ) -> Result<(Vec<i32>, SpeculateNext), String> {
        let pos = self.target.pos();
        let n_draft = n.min(self.draft_tokens).min(self.room());
        if n_draft == 0 {
            return Err("nextn_mtp: no room for a speculative round".to_string());
        }
        let width = self.streams * self.hidden;
        let (drafted, _draft_dists, tail_after_step0) =
            self.draft_chain(anchor, n_draft, oracle)?;

        let mut block = Vec::with_capacity(n_draft + 1);
        block.push(anchor);
        block.extend_from_slice(&drafted);

        let (verify_logits, h_rows_flat) = self
            .target
            .forward_block_capturing_streams(&block)
            .ok_or_else(|| "nextn_mtp: target refused verify block".to_string())?
            .map_err(|e| e.to_string())?;
        if verify_logits.len() != block.len() || h_rows_flat.len() != block.len() * width {
            return Err("nextn_mtp: verify block returned unexpected row counts".to_string());
        }

        let (k, next) = accept_block(&verify_logits, &drafted, &[], oracle);
        let accepted_count = k + 1;
        self.target
            .commit_block(accepted_count)
            .map_err(|e| e.to_string())?;

        // Step 0 already wrote committed `(h_{pos - 1}, anchor)` at `pos - 1`,
        // so truncate only draft steps `1..` back to `pos`, then feed any
        // accepted draft tokens with the trunk's own hidden states.
        if n_draft > 1 {
            self.sync_mtp_pos(pos, tail_after_step0.as_deref());
        }
        for j in 0..k {
            let h_row = &h_rows_flat[j * width..(j + 1) * width];
            let _ = self.step_mtp(h_row, drafted[j], pos + j, false)?;
        }
        self.last_trunk_h
            .copy_from_slice(&h_rows_flat[k * width..(k + 1) * width]);
        self.has_last_h = true;

        Ok((block[..accepted_count].to_vec(), next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{Decoder, Generator};
    use crate::loader::{LoadOptions, load_model};
    use mantle_decoding::sampler::{Sampler, SamplerConfig};
    use std::path::PathBuf;

    struct DummyDecoder;

    impl Decoder for DummyDecoder {
        fn decode(&self, _ids: &[i32]) -> Result<String, String> {
            Ok(String::new())
        }
    }

    fn tiny_qwen4_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("oracle")
            .join("qwen4_moe")
            .join("tiny-model")
            .join("tiny.mcf")
    }

    fn greedy_sampler() -> Sampler {
        Sampler::new(SamplerConfig {
            temperature: 0.0,
            seed: 42,
            ..SamplerConfig::default()
        })
    }

    #[test]
    fn cpu_nextn_mtp_matches_plain_greedy_decode_across_steps() {
        let path = tiny_qwen4_path();
        let prompt = [5i32, 12, 3, 27, 8, 19];
        let limit = 16i64;

        let plain_inst = load_model(&path, 0, &LoadOptions::default()).expect("load plain");
        let plain_model = DenseModel::new(plain_inst).expect("plain model");
        let mut plain_gen = Generator::new(plain_model, greedy_sampler(), DummyDecoder, Vec::new());
        let (plain_ids, _) = plain_gen.run(&prompt, limit, None).expect("plain generate");

        for steps in [1usize, 3] {
            let opts = LoadOptions {
                load_mtp: true,
                ..LoadOptions::default()
            };
            let mtp_inst = load_model(&path, 0, &opts).expect("load mtp");
            let mtp_model = NextnMtpModel::new(mtp_inst, Some(steps)).expect("mtp model");
            let mut mtp_gen = Generator::new(mtp_model, greedy_sampler(), DummyDecoder, Vec::new());
            let (mtp_ids, stats) = mtp_gen.run(&prompt, limit, None).expect("mtp generate");
            assert_eq!(mtp_ids, plain_ids, "steps={steps} greedy mismatch");
            assert!(
                stats.spec_rounds > 0 && stats.spec_drafted > 0,
                "steps={steps} did not run speculative rounds: {stats:?}"
            );
            assert_eq!(
                mtp_gen.model().mtp.pos() + 1,
                mtp_gen.model().target.pos(),
                "mtp pos invariant broken for steps={steps}"
            );
        }
    }

    #[test]
    fn cpu_nextn_mtp_discriminates_wrong_pos_and_post_head_hidden() {
        let path = tiny_qwen4_path();
        let opts = LoadOptions {
            load_mtp: true,
            ..LoadOptions::default()
        };
        let inst = load_model(&path, 0, &opts).expect("load mtp");
        let mut model = NextnMtpModel::new(inst, Some(1)).expect("mtp model");
        let _ = model.prefill(&[5, 12, 3, 27]).expect("prefill");
        let h_ok = model.last_trunk_h.clone();
        let ok = model.step_mtp(&h_ok, 8, 3, true).expect("step ok");

        // Wrong position must change logits.
        model.sync_mtp_pos(3, None);
        let wrong_pos = model.step_mtp(&h_ok, 8, 4, true).expect("step wrong pos");
        let pos_diff = ok
            .iter()
            .zip(&wrong_pos)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pos_diff > 1e-4, "wrong pos did not move logits: {pos_diff}");

        // Wrong hidden state must change logits.
        model.sync_mtp_pos(3, None);
        let mut h_bad = h_ok.clone();
        for v in &mut h_bad {
            *v = -*v;
        }
        let wrong_h = model.step_mtp(&h_bad, 8, 3, true).expect("step wrong h");
        let h_diff = ok
            .iter()
            .zip(&wrong_h)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(h_diff > 1e-4, "wrong hidden did not move logits: {h_diff}");
    }
}
