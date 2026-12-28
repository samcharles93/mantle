//! Single-submit decode and chunked batched prefill forward pass for `VulkanModel`.

use super::media::Chunk;
use super::resident::DeviceWeight;
use super::{DECODE_MAX_SPLITS, FfnAct, LayerMixer, MAX_VERIFY_BLOCK, PREFILL_CHUNK, VulkanModel};
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::moe::{MoeCtx, run_moe};
use crate::ops::attention::{attn_decode, attn_prefill, kv_store, qk_prep_decode};
use crate::ops::elementwise::{
    add_bias, add_scaled, argmax, attn_gate_mul, ffn_act_quant_q8, gelu_mul, logit_softcap,
    round_bf16, rounded_add, rounded_gate, scale_inplace, silu_mul, split_q_gate,
};
use crate::ops::matmul::{
    can_fuse_gate_up_act, dispatch_gate_up_act, dispatch_gemm, dispatch_gemv, dispatch_tc_matmul,
    quantize_act_q8, tc_rht,
};
use crate::ops::norm_rope::{
    embed_gather, residual_add_rmsnorm, residual_add_rmsnorm_with_rounding, rmsnorm, rope,
};
use crate::ops::recurrent::{deltanet_conv, deltanet_norm, deltanet_step, shortconv};

enum LogitsMode<'a> {
    None,
    LastRow(&'a mut Vec<f32>),
    AllRows,
    GreedyArgmax,
}

enum ChunkOutput {
    None,
    Greedy(u32),
    Rows(Vec<Vec<f32>>),
}

impl ChunkOutput {
    fn into_greedy(self) -> u32 {
        match self {
            Self::Greedy(id) => id,
            _ => unreachable!("expected greedy token output"),
        }
    }
}

impl VulkanModel {
    pub fn reset(&mut self) {
        self.pos = 0;
        self.media.rope_delta = 0;
        self.media.prompt_end = 0;
        self.kv_high_water = 0;
        self.block_start = None;
        if self.has_recurrent && self.cmd.begin(&self.dev).is_ok() {
            for l in &self.layers {
                if let Some(mixer) = &l.mamba {
                    mixer.reset(&self.dev, &self.cmd);
                }
                match &l.mixer {
                    LayerMixer::Attention(_) | LayerMixer::MambaOnly => {}
                    LayerMixer::ShortConv(sc) => {
                        self.cmd.fill_buffer(&self.dev, sc.state.as_slice(), 0);
                    }
                    LayerMixer::DeltaNet(dn) => {
                        self.cmd.fill_buffer(&self.dev, dn.conv_state.as_slice(), 0);
                        self.cmd.fill_buffer(&self.dev, dn.rec_state.as_slice(), 0);
                    }
                }
            }
            let _ = self.cmd.submit_and_wait(&self.dev);
        }
    }

    pub fn rewind(&mut self, pos: usize) -> bool {
        if self.has_recurrent || pos > self.pos {
            return false;
        }
        if pos == 0 {
            self.reset();
            return true;
        }
        if pos < self.media.prompt_end {
            return false;
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            let LayerMixer::Attention(a) = &layer.mixer else {
                continue;
            };
            let owner = a.shared_kv_source.unwrap_or(idx);
            let Some(Some(kv)) = self.kv_caches.get(owner) else {
                return false;
            };
            if !super::kv_window::can_rewind(a.attn_window, kv.ring_len, self.kv_high_water, pos) {
                return false;
            }
        }
        self.pos = pos;
        self.block_start = None;
        true
    }

    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>, VulkanError> {
        let mut logits = Vec::new();
        self.decode_logits_into(token, &mut logits)?;
        Ok(logits)
    }

    pub(super) fn decode_logits_into(
        &mut self,
        token: u32,
        logits: &mut Vec<f32>,
    ) -> Result<(), VulkanError> {
        self.block_start = None;
        self.check_token(token)?;
        self.check_room(1)?;
        self.forward_chunk(&[token], LogitsMode::LastRow(logits))?;
        Ok(())
    }

    pub fn forward_token_greedy(&mut self, token: u32) -> Result<u32, VulkanError> {
        self.block_start = None;
        self.check_token(token)?;
        self.check_room(1)?;
        Ok(self
            .forward_chunk(&[token], LogitsMode::GreedyArgmax)?
            .into_greedy())
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VulkanError> {
        self.prefill_rows(tokens, Chunk::default())
    }

    pub(super) fn prefill_rows(
        &mut self,
        tokens: &[u32],
        rows: Chunk<'_>,
    ) -> Result<Vec<f32>, VulkanError> {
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

        let mut logits = Vec::new();
        let mut offset = 0usize;
        // Stream write-backs, QSA and Mamba update state one position at a time.
        let chunk = if self.extras.token_only() || self.layers.iter().any(|l| l.mamba.is_some()) {
            1
        } else {
            PREFILL_CHUNK
        };
        while offset < tokens.len() {
            let end = (offset + chunk).min(tokens.len());
            let mode = if end == tokens.len() {
                LogitsMode::LastRow(&mut logits)
            } else {
                LogitsMode::None
            };
            self.forward_rows(&tokens[offset..end], mode, rows.slice(offset..end))?;
            offset = end;
        }
        Ok(logits)
    }

    pub fn forward_block(&mut self, tokens: &[u32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        // A cursor move cannot undo ShortConv or DeltaNet state on rejection.
        if self.has_recurrent || tokens.is_empty() || tokens.len() > MAX_VERIFY_BLOCK {
            return None;
        }
        if tokens.len() > self.max_context.saturating_sub(self.pos) {
            return None;
        }
        for &t in tokens {
            if let Err(e) = self.check_token(t) {
                return Some(Err(e.to_string()));
            }
        }
        let start = self.pos;
        match self.forward_chunk(tokens, LogitsMode::AllRows) {
            Ok(ChunkOutput::Rows(rows)) => {
                self.block_start = Some(start);
                Some(Ok(rows))
            }
            Ok(_) => unreachable!("expected verify rows"),
            Err(e) => Some(Err(e.to_string())),
        }
    }

    pub fn commit_block(&mut self, keep: usize) -> Result<(), VulkanError> {
        let Some(start) = self.block_start.take() else {
            return Err(VulkanError::Vulkan(
                "commit_block without forward_block".into(),
            ));
        };
        if keep > self.pos - start {
            return Err(VulkanError::Vulkan(format!(
                "commit_block keep={keep} past block end {}",
                self.pos - start
            )));
        }
        self.pos = start + keep;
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
        if n > self.max_context.saturating_sub(self.pos) {
            return Err(VulkanError::ContextExceeded {
                pos: self.pos.saturating_add(n - 1),
                max: self.max_context,
            });
        }
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        logits_mode: LogitsMode<'_>,
    ) -> Result<ChunkOutput, VulkanError> {
        self.forward_rows(tokens, logits_mode, Chunk::default())
    }

    fn forward_rows(
        &mut self,
        tokens: &[u32],
        logits_mode: LogitsMode<'_>,
        rows: Chunk<'_>,
    ) -> Result<ChunkOutput, VulkanError> {
        let batch = tokens.len();
        let batch_u32 = batch as u32;
        let hidden_u32 = self.hidden as u32;
        let pos_start = self.pos as u32;

        let media = rows.stage(self, batch)?;
        self.staging
            .begin_tokens(&self.dev, &mut self.cmd, &self.scratch.tokens, tokens)?;

        // With an embedding norm the multiplier belongs after RMSNorm.
        let (embed_dst, gather_scale) = if self.embedding_norm.is_some() {
            (self.scratch.norm_buf.as_slice(), 1.0)
        } else {
            (self.scratch.hidden.as_slice(), self.embedding_scale)
        };
        embed_gather(
            &self.dev,
            &self.reg,
            &mut self.cmd,
            self.embedding.slice,
            &self.embedding.meta,
            self.scratch.tokens.as_slice(),
            embed_dst,
            batch_u32,
            gather_scale,
            Some("embed_gather"),
        )?;
        self.cmd.barrier(&self.dev);
        if let Some(norm) = self.embedding_norm {
            rmsnorm(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                embed_dst,
                Some(norm),
                self.scratch.hidden.as_slice(),
                batch_u32,
                hidden_u32,
                self.rms_epsilon,
                Some("embedding_norm"),
            )?;
            self.cmd.barrier(&self.dev);
            if self.embedding_scale != 1.0 {
                scale_inplace(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.hidden.as_slice(),
                    (batch * self.hidden) as u32,
                    self.embedding_scale,
                    Some("embedding_scale"),
                )?;
                self.cmd.barrier(&self.dev);
            }
        }

        media.splice(self)?;
        self.prepare_ple(tokens)?;
        macro_rules! step {
            () => {
                super::qwen4::Step {
                    dev: &self.dev,
                    reg: &self.reg,
                    scratch: &self.scratch,
                    eps: self.rms_epsilon,
                }
            };
        }
        if let Some(streams) = &mut self.extras.streams {
            streams.begin(&step!(), &mut self.cmd, tokens[0], pos_start)?;
        }
        let mut norm_precomputed = false;
        for idx in 0..self.layers.len() {
            let step = step!();
            let l = &self.layers[idx];
            let ffn_dim = l.ffn_up.as_ref().map_or(0, |w| w.meta.rows as usize);

            if let Some(streams) = &self.extras.streams {
                streams.attention(&step, &mut self.cmd, idx, l.attn_norm, pos_start)?;
            } else if !norm_precomputed {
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
            }
            norm_precomputed = false;

            if let Some(m) = &l.mamba {
                m.run(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    &self.scratch,
                    matches!(l.mixer, LayerMixer::Attention(_)),
                )?;
            }
            match &l.mixer {
                LayerMixer::MambaOnly => {}
                LayerMixer::ShortConv(sc) => {
                    if batch == 1 && sc.in_proj.meta.needs_q8() {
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
                        &sc.in_proj,
                        self.scratch.norm_buf.as_slice(),
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        self.scratch.rec_proj.as_slice(),
                        batch_u32,
                        Some("sc_in_proj"),
                    )?;
                    self.cmd.barrier(&self.dev);
                    shortconv(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.rec_proj.as_slice(),
                        sc.conv_w,
                        sc.state.as_slice(),
                        self.scratch.rec_out.as_slice(),
                        batch_u32,
                        sc.embd as u32,
                        sc.klen as u32,
                        Some("shortconv"),
                    )?;
                    self.cmd.barrier(&self.dev);
                    if batch == 1 && sc.out_proj.meta.needs_q8() {
                        quantize_act_q8(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.rec_out.as_slice(),
                            self.scratch.act_q.as_slice(),
                            self.scratch.act_s.as_slice(),
                            1,
                            sc.embd as u32,
                            0,
                            Some("quantize_act"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }
                    project_linear(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        &sc.out_proj,
                        self.scratch.rec_out.as_slice(),
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        self.scratch.ffn_down.as_slice(),
                        batch_u32,
                        Some("sc_out_proj"),
                    )?;
                }
                LayerMixer::DeltaNet(dn) => {
                    let any_q = batch == 1
                        && (dn.qkv_proj.meta.needs_q8()
                            || dn.a_proj.meta.needs_q8()
                            || dn.b_proj.meta.needs_q8()
                            || dn.z_proj.meta.needs_q8());
                    if any_q {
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
                    project_norm_group(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        &self.scratch,
                        batch_u32,
                        &[
                            (
                                Some(&dn.qkv_proj),
                                self.scratch.rec_proj.as_slice(),
                                "dn_qkv",
                            ),
                            (Some(&dn.a_proj), self.scratch.rec_a.as_slice(), "dn_a"),
                            (Some(&dn.b_proj), self.scratch.rec_b.as_slice(), "dn_b"),
                            (Some(&dn.z_proj), self.scratch.rec_z.as_slice(), "dn_z"),
                        ],
                    )?;
                    self.cmd.barrier(&self.dev);
                    deltanet_conv(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.rec_proj.as_slice(),
                        dn.conv_w,
                        dn.conv_state.as_slice(),
                        self.scratch.rec_out.as_slice(),
                        batch_u32,
                        dn.conv_dim as u32,
                        dn.conv_klen as u32,
                        Some("dn_conv"),
                    )?;
                    self.cmd.barrier(&self.dev);
                    let group_size =
                        if dn.num_key_heads > 0 && dn.num_value_heads > dn.num_key_heads {
                            dn.num_value_heads / dn.num_key_heads
                        } else {
                            1
                        };
                    let dn_scale = 1.0 / (dn.head_key_dim as f32).sqrt();
                    deltanet_step(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.rec_out.as_slice(),
                        dn.a_log,
                        self.scratch.rec_a.as_slice(),
                        self.scratch.rec_b.as_slice(),
                        dn.dt_bias,
                        dn.rec_state.as_slice(),
                        self.scratch.rec_y.as_slice(),
                        batch_u32,
                        dn.head_key_dim as u32,
                        dn.head_value_dim as u32,
                        dn.num_value_heads as u32,
                        dn.num_key_heads as u32,
                        group_size as u32,
                        dn_scale,
                        Some("dn_step"),
                    )?;
                    self.cmd.barrier(&self.dev);
                    deltanet_norm(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.rec_y.as_slice(),
                        self.scratch.rec_z.as_slice(),
                        dn.norm,
                        self.scratch.rec_out.as_slice(),
                        batch_u32 * dn.num_value_heads as u32,
                        dn.head_value_dim as u32,
                        self.rms_epsilon,
                        dn.is_sigmoid,
                        Some("dn_norm"),
                    )?;
                    self.cmd.barrier(&self.dev);
                    if batch == 1 && dn.out_proj.meta.needs_q8() {
                        quantize_act_q8(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.rec_out.as_slice(),
                            self.scratch.act_q.as_slice(),
                            self.scratch.act_s.as_slice(),
                            1,
                            dn.value_dim as u32,
                            0,
                            Some("quantize_act"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }
                    project_linear(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        &dn.out_proj,
                        self.scratch.rec_out.as_slice(),
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        self.scratch.ffn_down.as_slice(),
                        batch_u32,
                        Some("dn_out_proj"),
                    )?;
                }
                LayerMixer::Attention(attn) => {
                    let q_dim = attn.head_count * attn.head_dim;
                    let kv_dim = attn.head_kv * attn.head_dim;

                    let any_qkv_quant = batch == 1
                        && (attn.wq.meta.needs_q8()
                            || attn.wk.meta.needs_q8()
                            || attn.wv.as_ref().is_some_and(|w| w.meta.needs_q8())
                            || attn.attn_gate.as_ref().is_some_and(|w| w.meta.needs_q8()));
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

                    let (q_dst, q_label, gate) = if attn.fused_q_gate {
                        (self.scratch.q_gate_tmp.as_slice(), "q_gate_proj", None)
                    } else {
                        (
                            self.scratch.q_buf.as_slice(),
                            "q_proj",
                            attn.attn_gate.as_ref(),
                        )
                    };
                    let owner = attn.shared_kv_source.is_none();
                    project_norm_group(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        &self.scratch,
                        batch_u32,
                        &[
                            (Some(&attn.wq), q_dst, q_label),
                            (gate, self.scratch.attn_gate.as_slice(), "attn_gate_proj"),
                            (
                                owner.then_some(&attn.wk),
                                self.scratch.k_buf.as_slice(),
                                "k_proj",
                            ),
                            (
                                attn.wv.as_ref().filter(|_| owner),
                                self.scratch.v_buf.as_slice(),
                                "v_proj",
                            ),
                        ],
                    )?;
                    if attn.fused_q_gate {
                        self.cmd.barrier(&self.dev);
                        split_q_gate(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.q_gate_tmp.as_slice(),
                            self.scratch.q_buf.as_slice(),
                            self.scratch.attn_gate.as_slice(),
                            (batch * q_dim) as u32,
                            attn.head_dim as u32,
                            Some("split_q_gate"),
                        )?;
                    }
                    self.cmd.barrier(&self.dev);

                    // An explicit value projection takes precedence. Otherwise
                    // V starts from raw K, before either bias, K-norm or RoPE.
                    if owner && attn.value_from_key && attn.wv.is_none() {
                        let bytes = (batch * kv_dim * size_of::<f32>()) as u64;
                        self.cmd.compute_to_transfer_barrier(&self.dev);
                        self.cmd.copy_buffer(
                            &self.dev,
                            self.scratch.k_buf.as_slice().subslice(0, bytes)?,
                            self.scratch.v_buf.as_slice().subslice(0, bytes)?,
                        );
                        self.cmd.transfer_to_compute_barrier(&self.dev);
                    }
                    if let Some(bias) = attn.wq_bias {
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
                    if owner && let Some(bias) = attn.wk_bias {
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
                    if owner && let Some(bias) = attn.wv_bias {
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
                    if attn.wq_bias.is_some() || attn.wk_bias.is_some() || attn.wv_bias.is_some() {
                        self.cmd.barrier(&self.dev);
                    }
                    if owner && attn.apply_v_norm {
                        rmsnorm(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.v_buf.as_slice(),
                            None,
                            self.scratch.v_buf.as_slice(),
                            (batch * attn.head_kv) as u32,
                            attn.head_dim as u32,
                            self.rms_epsilon,
                            Some("v_norm"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }

                    if let Some(m) = &l.mamba
                        && m.key != 1.0
                    {
                        scale_inplace(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.k_buf.as_slice(),
                            kv_dim as u32,
                            m.key,
                            Some("mamba_key"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }
                    let kv_owner = attn.shared_kv_source.unwrap_or(idx);
                    let kv = self.kv_caches[kv_owner]
                        .as_ref()
                        .expect("kv owner has cache");

                    let can_fuse_qk_prep = batch == 1
                        && !media.mrope
                        && self.media.rope_delta == 0
                        && attn.shared_kv_source.is_none()
                        && !attn.value_from_key
                        && attn.head_dim <= 512
                        && attn.head_dim.is_multiple_of(2)
                        && (!kv.is_q8 || attn.head_dim.is_multiple_of(32));

                    if can_fuse_qk_prep {
                        let half_rotary = if attn.no_rope {
                            0
                        } else {
                            attn.rope_half as u32
                        };
                        qk_prep_decode(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.q_buf.as_slice(),
                            self.scratch.k_buf.as_slice(),
                            self.scratch.v_buf.as_slice(),
                            attn.attn_q_norm,
                            attn.attn_k_norm,
                            (half_rotary > 0).then_some(attn.rope_inv_freq),
                            kv.k_data.as_slice(),
                            kv.k_scales.as_ref().map(|b| b.as_slice()),
                            kv.v_data.as_slice(),
                            kv.v_scales.as_ref().map(|b| b.as_slice()),
                            attn.head_count as u32,
                            attn.head_kv as u32,
                            attn.head_dim as u32,
                            half_rotary,
                            pos_start,
                            kv.ring_len as u32,
                            kv.is_q8,
                            self.rms_epsilon,
                            attn.rope_attn_scale,
                            Some("qk_prep_decode"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    } else {
                        if let Some(q_norm) = attn.attn_q_norm {
                            rmsnorm(
                                &self.dev,
                                &self.reg,
                                &mut self.cmd,
                                self.scratch.q_buf.as_slice(),
                                Some(q_norm),
                                self.scratch.q_buf.as_slice(),
                                (batch * attn.head_count) as u32,
                                attn.head_dim as u32,
                                self.rms_epsilon,
                                Some("qk_norm"),
                            )?;
                        }
                        if owner && let Some(k_norm) = attn.attn_k_norm {
                            rmsnorm(
                                &self.dev,
                                &self.reg,
                                &mut self.cmd,
                                self.scratch.k_buf.as_slice(),
                                Some(k_norm),
                                self.scratch.k_buf.as_slice(),
                                (batch * attn.head_kv) as u32,
                                attn.head_dim as u32,
                                self.rms_epsilon,
                                Some("qk_norm"),
                            )?;
                        }
                        if attn.attn_q_norm.is_some() || attn.attn_k_norm.is_some() {
                            self.cmd.barrier(&self.dev);
                        }

                        if !attn.no_rope && attn.rope_half > 0 && media.mrope {
                            media.rotate(
                                &self.dev,
                                &self.reg,
                                &mut self.cmd,
                                &self.scratch,
                                attn,
                            )?;
                        } else if !attn.no_rope && attn.rope_half > 0 {
                            rope(
                                &self.dev,
                                &self.reg,
                                &mut self.cmd,
                                self.scratch.q_buf.as_slice(),
                                attn.rope_inv_freq,
                                batch_u32,
                                attn.head_count as u32,
                                attn.head_dim as u32,
                                attn.rope_half as u32,
                                media.rope_start,
                                attn.rope_attn_scale,
                                Some("rope"),
                            )?;
                            if owner {
                                rope(
                                    &self.dev,
                                    &self.reg,
                                    &mut self.cmd,
                                    self.scratch.k_buf.as_slice(),
                                    attn.rope_inv_freq,
                                    batch_u32,
                                    attn.head_kv as u32,
                                    attn.head_dim as u32,
                                    attn.rope_half as u32,
                                    media.rope_start,
                                    attn.rope_attn_scale,
                                    Some("rope"),
                                )?;
                            }
                            self.cmd.barrier(&self.dev);
                        }

                        if owner {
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
                                self.scratch.v_buf.as_slice(),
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
                    }

                    if batch == 1 {
                        let (kv, seq_len) = if let Some(indexer) = self.extras.indexer(idx) {
                            indexer.select(&step, &mut self.cmd, attn, kv, pos_start)?
                        } else {
                            (kv, self.pos + 1)
                        };
                        let start_pos = if attn.attn_window > 0 && seq_len > attn.attn_window {
                            seq_len - attn.attn_window
                        } else {
                            0
                        };
                        let span = seq_len - start_pos;
                        let num_splits = if span >= 256 {
                            (span / 128).clamp(2, DECODE_MAX_SPLITS)
                        } else {
                            1
                        };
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
                            attn.head_count as u32,
                            attn.head_kv as u32,
                            attn.head_dim as u32,
                            seq_len as u32,
                            start_pos as u32,
                            kv.ring_len as u32,
                            num_splits as u32,
                            kv.is_q8,
                            attn.attn_scale,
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
                            attn.head_count as u32,
                            attn.head_kv as u32,
                            attn.head_dim as u32,
                            pos_start,
                            attn.attn_window as u32,
                            kv.ring_len as u32,
                            kv.is_q8,
                            attn.attn_scale,
                            self.attn_logit_softcap,
                            Some("attn_prefill"),
                        )?;
                    }
                    self.cmd.barrier(&self.dev);

                    if attn.fused_q_gate || attn.attn_gate.is_some() {
                        let gate_broadcast = if !attn.fused_q_gate
                            && attn.attn_gate.as_ref().is_some_and(|w| {
                                w.meta.rows as usize == attn.head_count && attn.head_count != q_dim
                            }) {
                            attn.head_dim as u32
                        } else {
                            1
                        };
                        attn_gate_mul(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.attn_gate.as_slice(),
                            self.scratch.attn_out.as_slice(),
                            (batch * q_dim) as u32,
                            gate_broadcast,
                            Some("attn_gate_mul"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }

                    if batch == 1 && attn.wo.meta.needs_q8() {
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
                        &attn.wo,
                        self.scratch.attn_out.as_slice(),
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        self.scratch.ffn_down.as_slice(),
                        batch_u32,
                        Some("o_proj"),
                    )?;
                    if let Some(m) = &l.mamba {
                        m.merge(&self.dev, &self.reg, &mut self.cmd, &self.scratch)?;
                    }
                }
            }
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

            if let Some(streams) = &self.extras.streams {
                streams.ffn(&step, &mut self.cmd, idx, l.ffn_norm)?;
            } else {
                residual_add_rmsnorm_with_rounding(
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
                    l.round_activations_bf16,
                    Some("res_rmsnorm"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            if let Some(moe) = &l.moe {
                let mut ctx = MoeCtx {
                    dev: &self.dev,
                    reg: &self.reg,
                    cmd: &mut self.cmd,
                    staging: &self.staging,
                    scratch: self
                        .moe_scratch
                        .as_ref()
                        .expect("routed layer without scratch"),
                };
                run_moe(
                    &mut ctx,
                    moe,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.ffn_down.as_slice(),
                    batch,
                    self.hidden,
                )?;
                self.cmd.barrier(&self.dev);
            } else {
                let (Some(ffn_up), Some(ffn_gate), Some(ffn_down)) =
                    (&l.ffn_up, &l.ffn_gate, &l.ffn_down)
                else {
                    unreachable!("validated dense FFN");
                };
                let is_gelu = l.ffn_activation == FfnAct::Gelu;
                let fuse_gate_up = batch == 1
                    && !l.round_activations_bf16
                    && l.mamba.as_ref().is_none_or(|m| m.mlp_gate == 1.0)
                    && can_fuse_gate_up_act(&ffn_gate.meta, &ffn_up.meta);
                let fuse_act_quant =
                    batch == 1 && !l.round_activations_bf16 && ffn_down.meta.needs_q8();

                if batch == 1 && (ffn_gate.meta.needs_q8() || ffn_up.meta.needs_q8()) {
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

                if fuse_gate_up {
                    dispatch_gate_up_act(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        ffn_gate.slice,
                        &ffn_gate.meta,
                        ffn_up.slice,
                        &ffn_up.meta,
                        self.scratch.norm_buf.as_slice(),
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        self.scratch.ffn_gate.as_slice(),
                        is_gelu,
                        Some("ffn_gate_up_act"),
                    )?;
                    self.cmd.barrier(&self.dev);

                    if ffn_down.meta.needs_q8() {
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
                } else {
                    project_norm_group(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        &self.scratch,
                        batch_u32,
                        &[
                            (Some(ffn_gate), self.scratch.ffn_gate.as_slice(), "ffn_gate"),
                            (Some(ffn_up), self.scratch.ffn_up.as_slice(), "ffn_up"),
                        ],
                    )?;
                    self.cmd.barrier(&self.dev);

                    if let Some(m) = &l.mamba
                        && m.mlp_gate != 1.0
                    {
                        scale_inplace(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.ffn_gate.as_slice(),
                            ffn_dim as u32,
                            m.mlp_gate,
                            Some("mamba_mlp_gate"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }
                    if fuse_act_quant {
                        ffn_act_quant_q8(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.ffn_gate.as_slice(),
                            self.scratch.ffn_up.as_slice(),
                            self.scratch.act_q.as_slice(),
                            self.scratch.act_s.as_slice(),
                            ffn_dim as u32,
                            is_gelu,
                            Some("ffn_act_quant"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    } else {
                        let ffn_elems = (batch * ffn_dim) as u32;
                        if l.round_activations_bf16 {
                            rounded_gate(
                                &self.dev,
                                &self.reg,
                                &mut self.cmd,
                                self.scratch.ffn_gate.as_slice(),
                                self.scratch.ffn_up.as_slice(),
                                ffn_elems,
                                is_gelu,
                                None,
                            )?;
                        } else {
                            let activate = if is_gelu { gelu_mul } else { silu_mul };
                            activate(
                                &self.dev,
                                &self.reg,
                                &mut self.cmd,
                                self.scratch.ffn_gate.as_slice(),
                                self.scratch.ffn_up.as_slice(),
                                self.scratch.ffn_gate.as_slice(),
                                ffn_elems,
                                Some("ffn_act"),
                            )?;
                        }
                        self.cmd.barrier(&self.dev);

                        if batch == 1 && ffn_down.meta.needs_q8() {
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
                    }
                }
                project_linear(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    ffn_down,
                    self.scratch.ffn_gate.as_slice(),
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    self.scratch.ffn_down.as_slice(),
                    batch_u32,
                    Some("ffn_down"),
                )?;
                self.cmd.barrier(&self.dev);
            }

            if let Some(m) = &l.mamba
                && m.mlp_down != 1.0
            {
                scale_inplace(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_down.as_slice(),
                    hidden_u32,
                    m.mlp_down,
                    Some("mamba_mlp_down"),
                )?;
                self.cmd.barrier(&self.dev);
            }
            let round = l.round_activations_bf16;
            let layer_scale = l.layer_scale;
            let can_fuse_res = !round
                && self.ple.is_none()
                && l.post_ffn_norm.is_none()
                && (layer_scale == 0.0 || layer_scale == 1.0);
            if let Some(streams) = &self.extras.streams {
                streams.write_back(&step, &mut self.cmd)?;
            } else if can_fuse_res && idx + 1 < self.layers.len() {
                let next_attn_norm = self.layers[idx + 1].attn_norm;
                residual_add_rmsnorm(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.hidden.as_slice(),
                    self.scratch.ffn_down.as_slice(),
                    next_attn_norm,
                    self.scratch.norm_buf.as_slice(),
                    batch_u32,
                    hidden_u32,
                    self.rms_epsilon,
                    self.residual_scale,
                    Some("res_attn_norm"),
                )?;
                self.cmd.barrier(&self.dev);
                norm_precomputed = true;
            } else if can_fuse_res
                && idx + 1 == self.layers.len()
                && batch == 1
                && !matches!(logits_mode, LogitsMode::None)
            {
                residual_add_rmsnorm(
                    &self.dev,
                    &self.reg,
                    &mut self.cmd,
                    self.scratch.hidden.as_slice(),
                    self.scratch.ffn_down.as_slice(),
                    self.output_norm,
                    self.scratch.norm_buf.as_slice(),
                    1,
                    hidden_u32,
                    self.rms_epsilon,
                    self.residual_scale,
                    Some("res_output_norm"),
                )?;
                self.cmd.barrier(&self.dev);
                norm_precomputed = true;
            } else {
                if let Some(post_ffn) = l.post_ffn_norm {
                    if round {
                        round_bf16(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.ffn_down.as_slice(),
                            (batch * self.hidden) as u32,
                            Some("round_down"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }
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

                let hidden_elems = (batch * self.hidden) as u32;
                if round {
                    rounded_add(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.hidden.as_slice(),
                        self.scratch.ffn_down.as_slice(),
                        hidden_elems,
                        self.residual_scale,
                    )?;
                } else {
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
                }
                self.cmd.barrier(&self.dev);
                self.ple_residual(idx, batch_u32)?;
                if layer_scale != 0.0 && layer_scale != 1.0 {
                    scale_inplace(
                        &self.dev,
                        &self.reg,
                        &mut self.cmd,
                        self.scratch.hidden.as_slice(),
                        (batch * self.hidden) as u32,
                        layer_scale,
                        Some("layer_scale"),
                    )?;
                    self.cmd.barrier(&self.dev);
                    if round {
                        round_bf16(
                            &self.dev,
                            &self.reg,
                            &mut self.cmd,
                            self.scratch.hidden.as_slice(),
                            hidden_elems,
                            Some("round_layer_scale"),
                        )?;
                        self.cmd.barrier(&self.dev);
                    }
                }
            }
        }

        let result = match logits_mode {
            LogitsMode::None => {
                self.cmd.submit_and_wait(&self.dev)?;
                ChunkOutput::None
            }
            LogitsMode::LastRow(_) | LogitsMode::AllRows | LogitsMode::GreedyArgmax => {
                let all_rows = matches!(logits_mode, LogitsMode::AllRows);
                let out_rows = if all_rows { batch } else { 1 };
                if let Some(streams) = &self.extras.streams {
                    streams.head(&step!(), &mut self.cmd, self.output_norm)?;
                } else if !norm_precomputed {
                    let hidden_slice = if all_rows {
                        self.scratch
                            .hidden
                            .as_slice()
                            .subslice(0, (batch * self.hidden * 4) as u64)?
                    } else {
                        self.scratch.hidden.as_slice().subslice(
                            ((batch - 1) * self.hidden * 4) as u64,
                            (self.hidden * 4) as u64,
                        )?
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
                }

                if out_rows == 1 && self.output_head.meta.needs_q8() {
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
                if matches!(logits_mode, LogitsMode::GreedyArgmax) {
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
                    ChunkOutput::Greedy(self.staging.readback_argmax(
                        &self.dev,
                        &mut self.cmd,
                        &self.scratch.argmax_out,
                    )?)
                } else if let LogitsMode::LastRow(row) = logits_mode {
                    row.resize(keep_vocab, 0.0);
                    self.read_logits(std::slice::from_mut(row))?;
                    ChunkOutput::None
                } else {
                    let mut rows: Vec<_> = (0..out_rows).map(|_| vec![0.0; keep_vocab]).collect();
                    self.read_logits(&mut rows)?;
                    ChunkOutput::Rows(rows)
                }
            }
        };

        self.pos += batch;
        self.kv_high_water = self.kv_high_water.max(self.pos);
        if self.cmd.profiler().is_enabled()
            && self.cmd.profiler().has_spans()
            && let Some(ref handle) = self.profiler_handle
            && let Ok(mut guard) = handle.lock()
        {
            self.cmd.profiler().write_report(&mut guard);
        }
        Ok(result)
    }

    fn read_logits(&mut self, rows: &mut [Vec<f32>]) -> Result<(), VulkanError> {
        self.staging.readback_logits(
            &self.dev,
            &mut self.cmd,
            &self.scratch.logits,
            self.vocab_size,
            rows,
        )
    }
}

/// Only these independent projections read the same unchanged norm buffer.
/// TC formats share signs and block size; a new width replaces the workspace.
fn project_norm_group(
    dev: &crate::context::VulkanDevice,
    reg: &crate::pipeline::PipelineRegistry,
    cmd: &mut crate::cmd::CommandRecorder,
    scratch: &super::ScratchBuffers,
    batch: u32,
    projections: &[(Option<&DeviceWeight>, BufferSlice, &'static str)],
) -> Result<(), VulkanError> {
    let x = scratch.norm_buf.as_slice();
    let mut rht = None;
    for &(weight, dst, label) in projections {
        let Some(weight) = weight else { continue };
        if weight.meta.dtype.is_tc() {
            let cols = weight.meta.cols;
            let transformed = match rht {
                Some((width, buf)) if width == cols => buf,
                _ => {
                    let buf = tc_rht(dev, reg, cmd, x, cols, batch)?;
                    rht = Some((cols, buf));
                    buf
                }
            };
            dispatch_tc_matmul(
                dev,
                reg,
                cmd,
                weight.slice,
                &weight.meta,
                transformed,
                dst,
                batch,
                false,
                Some(label),
            )?;
        } else {
            project_linear(
                dev,
                reg,
                cmd,
                weight,
                x,
                scratch.act_q.as_slice(),
                scratch.act_s.as_slice(),
                dst,
                batch,
                Some(label),
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project_linear(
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
