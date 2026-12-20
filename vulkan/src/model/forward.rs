//! Single-submit decode and chunked batched prefill forward pass for `VulkanModel`.

use super::resident::DeviceWeight;
use super::{DECODE_MAX_SPLITS, FfnAct, MAX_VERIFY_BLOCK, PREFILL_CHUNK, VulkanModel};
use crate::as_bytes;
use crate::as_bytes_mut;
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::ops::attention::{attn_decode, attn_prefill, kv_store};
use crate::ops::elementwise::{
    add_bias, add_scaled, argmax, attn_gate_mul, gelu_mul, logit_softcap, round_bf16,
    scale_inplace, silu_mul, split_q_gate,
};
use crate::ops::matmul::{dispatch_gemm, dispatch_gemv, quantize_act_q8};
use crate::ops::norm_rope::{embed_gather, residual_add_rmsnorm, rmsnorm, rope};

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    None,
    LastRow,
    AllRows,
    GreedyArgmax,
}

impl VulkanModel {
    pub fn reset(&mut self) {
        self.pos = 0;
        self.block_start = None;
    }

    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos {
            return false;
        }
        for l in &self.layers {
            if l.shared_kv_source.is_none()
                && l.attn_window > 0
                && self.pos > l.attn_window
                && pos < self.pos - l.attn_window
            {
                return false;
            }
        }
        self.pos = pos;
        self.block_start = None;
        true
    }

    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>, VulkanError> {
        self.block_start = None;
        self.check_token(token)?;
        self.check_room(1)?;
        self.forward_chunk(&[token], LogitsMode::LastRow)
    }

    pub fn forward_token_greedy(&mut self, token: u32) -> Result<u32, VulkanError> {
        self.block_start = None;
        self.check_token(token)?;
        self.check_room(1)?;
        let out = self.forward_chunk(&[token], LogitsMode::GreedyArgmax)?;
        Ok(out[0].to_bits())
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VulkanError> {
        self.block_start = None;
        if tokens.is_empty() {
            return Err(VulkanError::Vulkan(
                "prefill requires at least 1 token".into(),
            ));
        }
        for &t in tokens {
            self.check_token(t)?;
        }
        self.check_room(tokens.len())?;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + PREFILL_CHUNK).min(tokens.len());
            let is_last = end == tokens.len();
            let mode = if is_last {
                LogitsMode::LastRow
            } else {
                LogitsMode::None
            };
            let res = self.forward_chunk(&tokens[offset..end], mode)?;
            if is_last {
                return Ok(res);
            }
            offset = end;
        }
        unreachable!()
    }

    pub fn forward_block(&mut self, tokens: &[u32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_BLOCK {
            return None;
        }
        if self.pos + tokens.len() > self.max_context {
            return None;
        }
        for &t in tokens {
            if let Err(e) = self.check_token(t) {
                return Some(Err(e.to_string()));
            }
        }
        let start = self.pos;
        match self.forward_chunk(tokens, LogitsMode::AllRows) {
            Ok(flat) => {
                self.block_start = Some(start);
                let keep_vocab = self.output_vocab_len();
                let mut rows = Vec::with_capacity(tokens.len());
                for b in 0..tokens.len() {
                    rows.push(flat[b * keep_vocab..(b + 1) * keep_vocab].to_vec());
                }
                Some(Ok(rows))
            }
            Err(e) => Some(Err(e.to_string())),
        }
    }

    pub fn commit_block(&mut self, keep: usize) -> Result<(), VulkanError> {
        let Some(start) = self.block_start.take() else {
            return Err(VulkanError::Vulkan(
                "commit_block without forward_block".into(),
            ));
        };
        let target = start + keep;
        if target > self.pos {
            return Err(VulkanError::Vulkan(format!(
                "commit_block keep={keep} past block end {}",
                self.pos - start
            )));
        }
        self.pos = target;
        Ok(())
    }

    fn check_token(&self, token: u32) -> Result<(), VulkanError> {
        if (token as usize) >= self.vocab_size {
            return Err(VulkanError::TokenOutOfRange {
                token,
                vocab: self.vocab_size,
            });
        }
        Ok(())
    }

    fn check_room(&self, n: usize) -> Result<(), VulkanError> {
        if self.pos + n > self.max_context {
            return Err(VulkanError::ContextExceeded {
                pos: self.pos + n - 1,
                max: self.max_context,
            });
        }
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        logits_mode: LogitsMode,
    ) -> Result<Vec<f32>, VulkanError> {
        let batch = tokens.len();
        let batch_u32 = batch as u32;
        let hidden_u32 = self.hidden as u32;
        let pos_start = self.pos as u32;

        self.staging.write(0, as_bytes(tokens))?;
        self.cmd.begin(&self.dev)?;
        let tok_bytes = (batch * 4) as u64;
        self.cmd.copy_buffer(
            &self.dev,
            self.staging.as_slice().subslice(0, tok_bytes)?,
            self.scratch.tokens.as_slice().subslice(0, tok_bytes)?,
        );
        self.cmd.transfer_to_compute_barrier(&self.dev);

        embed_gather(
            &self.dev,
            &self.reg,
            &mut self.cmd,
            self.embedding.slice,
            &self.embedding.meta,
            self.scratch.tokens.as_slice(),
            self.scratch.hidden.as_slice(),
            batch_u32,
            self.embedding_scale,
            Some("embed_gather"),
        )?;
        self.cmd.barrier(&self.dev);

        for idx in 0..self.layers.len() {
            let l = &self.layers[idx];
            let q_dim = l.head_count * l.head_dim;
            let kv_dim = l.head_kv * l.head_dim;
            let ffn_dim = l.ffn_up.meta.rows as usize;

            rmsnorm(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                self.scratch.hidden.as_slice(),
                Some(l.attn_norm),
                self.scratch.norm_buf.as_slice(),
                batch_u32,
                hidden_u32,
                self.rms_epsilon,
                Some("rmsnorm"),
            )?;
            self.cmd.barrier(&self.dev);

            // Quantize norm_buf once per layer if any Q/K/V/attn_gate weight is quantized in M=1.
            let any_qkv_quant = batch == 1
                && (l.wq.meta.is_quant()
                    || l.wk.meta.is_quant()
                    || l.wv.as_ref().is_some_and(|w| w.meta.is_quant())
                    || l.attn_gate.as_ref().is_some_and(|w| w.meta.is_quant()));
            if any_qkv_quant {
                quantize_act_q8(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    1,
                    hidden_u32,
                    0,
                    Some("quantize_act"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            // Q projection (or fused Q+gate)
            if l.fused_q_gate {
                project_linear(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    &l.wq,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    self.scratch.q_gate_tmp.as_slice(),
                    batch_u32,
                    Some("q_gate_proj"),
                )?;
                self.cmd.barrier(&self.dev);
                split_q_gate(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.q_gate_tmp.as_slice(),
                    self.scratch.q_buf.as_slice(),
                    self.scratch.attn_gate.as_slice(),
                    (batch * q_dim) as u32,
                    l.head_dim as u32,
                    Some("split_q_gate"),
                )?;
            } else {
                project_linear(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    &l.wq,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    self.scratch.q_buf.as_slice(),
                    batch_u32,
                    Some("q_proj"),
                )?;
                if let Some(ref gate_w) = l.attn_gate {
                    project_linear(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        gate_w,
                        self.scratch.norm_buf.as_slice(),
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        self.scratch.attn_gate.as_slice(),
                        batch_u32,
                        Some("attn_gate_proj"),
                    )?;
                }
            }

            // K projection
            project_linear(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                &l.wk,
                self.scratch.norm_buf.as_slice(),
                self.scratch.act_q.as_slice(),
                self.scratch.act_s.as_slice(),
                self.scratch.k_buf.as_slice(),
                batch_u32,
                Some("k_proj"),
            )?;

            // V projection (or value_from_key)
            if !l.value_from_key {
                let wv = l.wv.as_ref().expect("validated wv");
                project_linear(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    wv,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    self.scratch.v_buf.as_slice(),
                    batch_u32,
                    Some("v_proj"),
                )?;
            }
            self.cmd.barrier(&self.dev);

            if let Some(bias) = l.wq_bias {
                add_bias(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    bias,
                    (batch * q_dim) as u32,
                    q_dim as u32,
                    Some("bias"),
                )?;
            }
            if let Some(bias) = l.wk_bias {
                add_bias(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    bias,
                    (batch * kv_dim) as u32,
                    kv_dim as u32,
                    Some("bias"),
                )?;
            }
            if let Some(bias) = l.wv_bias {
                add_bias(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.v_buf.as_slice(),
                    bias,
                    (batch * kv_dim) as u32,
                    kv_dim as u32,
                    Some("bias"),
                )?;
            }
            if l.wq_bias.is_some() || l.wk_bias.is_some() || l.wv_bias.is_some() {
                self.cmd.barrier(&self.dev);
            }

            if let Some(q_norm) = l.attn_q_norm {
                rmsnorm(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    Some(q_norm),
                    self.scratch.q_buf.as_slice(),
                    (batch * l.head_count) as u32,
                    l.head_dim as u32,
                    self.rms_epsilon,
                    Some("qk_norm"),
                )?;
            }
            if let Some(k_norm) = l.attn_k_norm {
                rmsnorm(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    Some(k_norm),
                    self.scratch.k_buf.as_slice(),
                    (batch * l.head_kv) as u32,
                    l.head_dim as u32,
                    self.rms_epsilon,
                    Some("qk_norm"),
                )?;
            }
            if l.attn_q_norm.is_some() || l.attn_k_norm.is_some() {
                self.cmd.barrier(&self.dev);
            }

            if !l.no_rope && l.rope_half > 0 {
                rope(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    l.rope_inv_freq,
                    batch_u32,
                    l.head_count as u32,
                    l.head_dim as u32,
                    l.rope_half as u32,
                    pos_start,
                    l.rope_attn_scale,
                    Some("rope"),
                )?;
                rope(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    l.rope_inv_freq,
                    batch_u32,
                    l.head_kv as u32,
                    l.head_dim as u32,
                    l.rope_half as u32,
                    pos_start,
                    l.rope_attn_scale,
                    Some("rope"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            let v_src = if l.value_from_key {
                self.scratch.k_buf.as_slice()
            } else {
                self.scratch.v_buf.as_slice()
            };

            let kv_owner = l.shared_kv_source.unwrap_or(idx);
            let kv = self.kv_caches[kv_owner]
                .as_ref()
                .expect("kv owner has cache");
            if l.shared_kv_source.is_none() {
                kv_store(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    kv.k_data.as_slice(),
                    kv.k_scales.as_ref().map(|b| b.as_slice()),
                    batch_u32,
                    kv.kv_stride as u32,
                    pos_start,
                    kv.ring_len as u32,
                    kv.is_q8,
                    Some("kv_store"),
                )?;
                kv_store(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    v_src,
                    kv.v_data.as_slice(),
                    kv.v_scales.as_ref().map(|b| b.as_slice()),
                    batch_u32,
                    kv.kv_stride as u32,
                    pos_start,
                    kv.ring_len as u32,
                    kv.is_q8,
                    Some("kv_store"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            if batch == 1 {
                let seq_len = self.pos + 1;
                let start_pos = if l.attn_window > 0 && seq_len > l.attn_window {
                    seq_len - l.attn_window
                } else {
                    0
                };
                let span = seq_len - start_pos;
                let num_splits = if span >= 256 {
                    8
                } else if span >= 64 {
                    4
                } else {
                    1
                }
                .min(DECODE_MAX_SPLITS);
                attn_decode(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    kv.k_data.as_slice(),
                    kv.k_scales.as_ref().map(|b| b.as_slice()),
                    kv.v_data.as_slice(),
                    kv.v_scales.as_ref().map(|b| b.as_slice()),
                    self.scratch.attn_out.as_slice(),
                    self.scratch.attn_partial_ml.as_slice(),
                    self.scratch.attn_partial_acc.as_slice(),
                    l.head_count as u32,
                    l.head_kv as u32,
                    l.head_dim as u32,
                    seq_len as u32,
                    start_pos as u32,
                    kv.ring_len as u32,
                    num_splits as u32,
                    kv.is_q8,
                    l.attn_scale,
                    self.attn_logit_softcap,
                    Some("attn_decode"),
                )?;
            } else {
                attn_prefill(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    kv.k_data.as_slice(),
                    kv.k_scales.as_ref().map(|b| b.as_slice()),
                    kv.v_data.as_slice(),
                    kv.v_scales.as_ref().map(|b| b.as_slice()),
                    self.scratch.attn_out.as_slice(),
                    batch_u32,
                    l.head_count as u32,
                    l.head_kv as u32,
                    l.head_dim as u32,
                    pos_start,
                    l.attn_window as u32,
                    kv.ring_len as u32,
                    kv.is_q8,
                    l.attn_scale,
                    self.attn_logit_softcap,
                    Some("attn_prefill"),
                )?;
            }
            self.cmd.barrier(&self.dev);

            if l.fused_q_gate || l.attn_gate.is_some() {
                attn_gate_mul(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.attn_gate.as_slice(),
                    self.scratch.attn_out.as_slice(),
                    (batch * q_dim) as u32,
                    Some("attn_gate_mul"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            if batch == 1 && l.wo.meta.is_quant() {
                quantize_act_q8(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.attn_out.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    1,
                    q_dim as u32,
                    0,
                    Some("quantize_act"),
                )?;
                self.cmd.barrier(&self.dev);
            }
            project_linear(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                &l.wo,
                self.scratch.attn_out.as_slice(),
                self.scratch.act_q.as_slice(),
                self.scratch.act_s.as_slice(),
                self.scratch.ffn_down.as_slice(),
                batch_u32,
                Some("o_proj"),
            )?;
            self.cmd.barrier(&self.dev);

            if let Some(post_attn) = l.post_attn_norm {
                rmsnorm(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_down.as_slice(),
                    Some(post_attn),
                    self.scratch.ffn_down.as_slice(),
                    batch_u32,
                    hidden_u32,
                    self.post_norm_eps,
                    Some("post_norm"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            residual_add_rmsnorm(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                self.scratch.hidden.as_slice(),
                self.scratch.ffn_down.as_slice(),
                l.ffn_norm,
                self.scratch.norm_buf.as_slice(),
                batch_u32,
                hidden_u32,
                self.rms_epsilon,
                self.residual_scale,
                Some("res_rmsnorm"),
            )?;
            self.cmd.barrier(&self.dev);

            if batch == 1 && (l.ffn_gate.meta.is_quant() || l.ffn_up.meta.is_quant()) {
                quantize_act_q8(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    1,
                    hidden_u32,
                    0,
                    Some("quantize_act"),
                )?;
                self.cmd.barrier(&self.dev);
            }
            project_linear(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                &l.ffn_gate,
                self.scratch.norm_buf.as_slice(),
                self.scratch.act_q.as_slice(),
                self.scratch.act_s.as_slice(),
                self.scratch.ffn_gate.as_slice(),
                batch_u32,
                Some("ffn_gate"),
            )?;
            project_linear(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                &l.ffn_up,
                self.scratch.norm_buf.as_slice(),
                self.scratch.act_q.as_slice(),
                self.scratch.act_s.as_slice(),
                self.scratch.ffn_up.as_slice(),
                batch_u32,
                Some("ffn_up"),
            )?;
            self.cmd.barrier(&self.dev);

            let ffn_elems = (batch * ffn_dim) as u32;
            match l.ffn_activation {
                FfnAct::Silu => silu_mul(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_gate.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    self.scratch.ffn_gate.as_slice(),
                    ffn_elems,
                    Some("ffn_act"),
                )?,
                FfnAct::Gelu => gelu_mul(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_gate.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    self.scratch.ffn_gate.as_slice(),
                    ffn_elems,
                    Some("ffn_act"),
                )?,
            }
            if l.round_activations_bf16 {
                self.cmd.barrier(&self.dev);
                round_bf16(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_gate.as_slice(),
                    ffn_elems,
                    Some("round_bf16"),
                )?;
            }
            self.cmd.barrier(&self.dev);

            if batch == 1 && l.ffn_down.meta.is_quant() {
                quantize_act_q8(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_gate.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    1,
                    ffn_dim as u32,
                    0,
                    Some("quantize_act"),
                )?;
                self.cmd.barrier(&self.dev);
            }
            project_linear(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                &l.ffn_down,
                self.scratch.ffn_gate.as_slice(),
                self.scratch.act_q.as_slice(),
                self.scratch.act_s.as_slice(),
                self.scratch.ffn_down.as_slice(),
                batch_u32,
                Some("ffn_down"),
            )?;
            self.cmd.barrier(&self.dev);

            if let Some(post_ffn) = l.post_ffn_norm {
                rmsnorm(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_down.as_slice(),
                    Some(post_ffn),
                    self.scratch.ffn_down.as_slice(),
                    batch_u32,
                    hidden_u32,
                    self.post_norm_eps,
                    Some("post_norm"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            add_scaled(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                self.scratch.hidden.as_slice(),
                self.scratch.ffn_down.as_slice(),
                self.scratch.hidden.as_slice(),
                (batch * self.hidden) as u32,
                self.residual_scale,
                Some("res_add"),
            )?;
            if l.layer_scale != 0.0 && l.layer_scale != 1.0 {
                self.cmd.barrier(&self.dev);
                scale_inplace(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.hidden.as_slice(),
                    (batch * self.hidden) as u32,
                    l.layer_scale,
                    Some("layer_scale"),
                )?;
            }
            self.cmd.barrier(&self.dev);
        }

        let result = match logits_mode {
            LogitsMode::None => {
                self.cmd.submit_and_wait(&self.dev)?;
                Vec::new()
            }
            LogitsMode::LastRow | LogitsMode::AllRows | LogitsMode::GreedyArgmax => {
                let (out_rows, hidden_slice) = if logits_mode == LogitsMode::AllRows {
                    (
                        batch,
                        self.scratch
                            .hidden
                            .as_slice()
                            .subslice(0, (batch * self.hidden * 4) as u64)?,
                    )
                } else {
                    (
                        1,
                        self.scratch.hidden.as_slice().subslice(
                            ((batch - 1) * self.hidden * 4) as u64,
                            (self.hidden * 4) as u64,
                        )?,
                    )
                };

                rmsnorm(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    hidden_slice,
                    Some(self.output_norm),
                    self.scratch.norm_buf.as_slice(),
                    out_rows as u32,
                    hidden_u32,
                    self.rms_epsilon,
                    Some("output_norm"),
                )?;
                self.cmd.barrier(&self.dev);

                if out_rows == 1 && self.output_head.meta.is_quant() {
                    quantize_act_q8(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.norm_buf.as_slice(),
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        1,
                        hidden_u32,
                        0,
                        Some("quantize_act"),
                    )?;
                    self.cmd.barrier(&self.dev);
                }
                project_linear(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    &self.output_head,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    self.scratch.logits.as_slice(),
                    out_rows as u32,
                    Some("lm_head"),
                )?;

                let total_logits = (out_rows * self.vocab_size) as u32;
                if self.lm_head_multiplier != 1.0 {
                    self.cmd.barrier(&self.dev);
                    scale_inplace(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.logits.as_slice(),
                        total_logits,
                        self.lm_head_multiplier,
                        Some("lm_scale"),
                    )?;
                }
                if self.final_logit_softcap > 0.0 {
                    self.cmd.barrier(&self.dev);
                    logit_softcap(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.logits.as_slice(),
                        total_logits,
                        self.final_logit_softcap,
                        Some("softcap"),
                    )?;
                }

                let keep_vocab = self.output_vocab_len();
                if logits_mode == LogitsMode::GreedyArgmax {
                    self.cmd.barrier(&self.dev);
                    argmax(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.logits.as_slice(),
                        self.scratch.argmax_vals.as_slice(),
                        self.scratch.argmax_idx.as_slice(),
                        self.scratch.argmax_out.as_slice(),
                        keep_vocab as u32,
                        Some("argmax"),
                    )?;
                    self.cmd.compute_to_transfer_barrier(&self.dev);
                    self.cmd.copy_buffer(
                        &self.dev,
                        self.scratch.argmax_out.as_slice().subslice(0, 4)?,
                        self.staging.as_slice().subslice(0, 4)?,
                    );
                    self.cmd.submit_and_wait(&self.dev)?;
                    let mut idx = [0u32; 1];
                    self.staging.read(0, as_bytes_mut(&mut idx))?;
                    vec![f32::from_bits(idx[0])]
                } else {
                    self.cmd.compute_to_transfer_barrier(&self.dev);
                    let dl_elems = out_rows * self.vocab_size;
                    let dl_bytes = (dl_elems * 4) as u64;
                    if dl_bytes <= self.staging.capacity() as u64 {
                        self.cmd.copy_buffer(
                            &self.dev,
                            self.scratch.logits.as_slice().subslice(0, dl_bytes)?,
                            self.staging.as_slice().subslice(0, dl_bytes)?,
                        );
                        self.cmd.submit_and_wait(&self.dev)?;
                        let mut full = vec![0.0f32; dl_elems];
                        self.staging.read(0, as_bytes_mut(&mut full))?;
                        trim_vocab(full, out_rows, self.vocab_size, keep_vocab)
                    } else {
                        self.cmd.submit_and_wait(&self.dev)?;
                        let mut full = vec![0.0f32; dl_elems];
                        self.staging.download_bytes(
                            &self.dev,
                            &mut self.cmd,
                            self.scratch.logits.as_slice().subslice(0, dl_bytes)?,
                            as_bytes_mut(&mut full),
                        )?;
                        trim_vocab(full, out_rows, self.vocab_size, keep_vocab)
                    }
                }
            }
        };

        self.pos += batch;
        if let Some(ref handle) = self.profiler_handle
            && let Ok(mut guard) = handle.lock()
        {
            *guard = self.cmd.profiler().report();
        }
        Ok(result)
    }
}

fn trim_vocab(mut full: Vec<f32>, rows: usize, full_vocab: usize, keep_vocab: usize) -> Vec<f32> {
    if keep_vocab == full_vocab {
        return full;
    }
    if rows == 1 {
        full.truncate(keep_vocab);
        return full;
    }
    let mut out = Vec::with_capacity(rows * keep_vocab);
    for r in 0..rows {
        let start = r * full_vocab;
        out.extend_from_slice(&full[start..start + keep_vocab]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn project_linear(
    dev: &crate::context::VulkanDevice,
    reg: &crate::pipeline::PipelineRegistry,
    cmd: &mut crate::cmd::CommandRecorder,
    weight: &DeviceWeight,
    x: BufferSlice,
    act_q: BufferSlice,
    act_s: BufferSlice,
    dst: BufferSlice,
    batch: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    if batch == 1 {
        dispatch_gemv(
            dev,
            reg,
            cmd,
            weight.slice,
            &weight.meta,
            x,
            act_q,
            act_s,
            dst,
            false,
            label,
        )
    } else {
        dispatch_gemm(
            dev,
            reg,
            cmd,
            weight.slice,
            &weight.meta,
            x,
            dst,
            batch,
            false,
            label,
        )
    }
}
