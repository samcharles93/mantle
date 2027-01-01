//! Decode, prefill, greedy sampling, and media expansion for `MetalModel`.

use mantle_engine::multimodal::{ExpandedPrompt, MediaInput};
use mcf::DType;

use crate::as_bytes;
use crate::error::MetalError;
use crate::model::resident::DeviceWeight;
use crate::model::{DECODE_MAX_SPLITS, LayerMixer, MAX_VERIFY_BLOCK, MetalModel};
use crate::moe::{dispatch_moe_combine, dispatch_moe_router_topk};
use crate::ops::attention::{
    dispatch_attn_decode_f16, dispatch_attn_decode_q8, dispatch_kv_store_f16, dispatch_kv_store_q8,
};
use crate::ops::elementwise::{dispatch_argmax, dispatch_elementwise, dispatch_quantize_act_q8};
use crate::ops::matmul::{
    dispatch_k4_matvec, dispatch_k6_matvec, dispatch_matvec, dispatch_nq4_matvec,
    dispatch_q4_matvec, dispatch_q8_matvec,
};
use crate::ops::norm_rope::{
    dispatch_embed_gather, dispatch_residual_add_rmsnorm, dispatch_rmsnorm, dispatch_rope,
};
use crate::ops::recurrent::{
    dispatch_deltanet_conv, dispatch_deltanet_norm, dispatch_deltanet_step, dispatch_shortconv,
};
use crate::ops::{
    AttnDecodeParams, DeltaNetParams, ElemOp, EmbedParams, GateAct, KvStoreParams,
    MoeCombineParams, MoeRouterParams,
};

impl MetalModel {
    pub fn reset(&mut self) {
        self.pos = 0;
        self.kv_high_water = 0;
        self.block_start = None;
        for kv in self.kv_caches.iter().flatten() {
            kv.zero();
        }
        for layer in &self.layers {
            match &layer.mixer {
                LayerMixer::ShortConv(sc) => sc.state.zero(),
                LayerMixer::DeltaNet(dn) => {
                    dn.conv_state.zero();
                    dn.rec_state.zero();
                }
                LayerMixer::Attention(_) | LayerMixer::MambaOnly => {}
            }
        }
    }

    pub fn rewind(&mut self, pos: usize) -> bool {
        if self.has_recurrent || pos > self.kv_high_water || pos > self.pos {
            return false;
        }
        self.pos = pos;
        self.block_start = None;
        true
    }

    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>, MetalError> {
        let mut logits = vec![0.0f32; self.output_vocab_len()];
        self.decode_logits_into(token, &mut logits)?;
        Ok(logits)
    }

    pub fn decode_logits_into(
        &mut self,
        token: u32,
        logits: &mut Vec<f32>,
    ) -> Result<(), MetalError> {
        self.run_single_token(token)?;
        let out_len = self.output_vocab_len();
        logits.resize(out_len, 0.0);
        self.scratch.logits.read_f32(0, &mut logits[..out_len])?;
        Ok(())
    }

    pub fn forward_token_greedy(&mut self, token: u32) -> Result<u32, MetalError> {
        self.run_single_token(token)?;
        let out_len = self.output_vocab_len() as u32;
        dispatch_argmax(
            &self.dev,
            &mut self.reg,
            &mut self.cmd,
            self.scratch.logits.as_slice(),
            self.scratch.argmax_vals.as_slice(),
            self.scratch.argmax_idx.as_slice(),
            self.scratch.argmax_out.as_slice(),
            out_len,
            64,
        )?;
        self.cmd.submit_and_wait(&self.dev)?;
        self.sync_profiler_handle();
        self.scratch.argmax_out.read_u32_at(0)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, MetalError> {
        if tokens.is_empty() {
            return Ok(vec![0.0f32; self.output_vocab_len()]);
        }
        for &tok in tokens {
            self.run_single_token(tok)?;
        }
        let mut logits = vec![0.0f32; self.output_vocab_len()];
        self.scratch.logits.read_f32(0, &mut logits)?;
        Ok(logits)
    }

    pub fn prefill_media(
        &mut self,
        tokens: &[i32],
        _rows: &[Option<Vec<f32>>],
        _positions_3d: Option<&[[u32; 3]]>,
        _rope_delta: i32,
    ) -> Result<Vec<f32>, String> {
        let ids: Vec<u32> = tokens
            .iter()
            .copied()
            .map(mantle_engine::generate::token_id)
            .collect::<Result<_, _>>()?;
        self.prefill(&ids).map_err(|e| e.to_string())
    }

    pub fn expand_media_prompt(
        &self,
        _media: &MediaInput,
        _tokens: &[i32],
        _encode: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<ExpandedPrompt, String> {
        Err("Metal media encoder is not yet enabled on this build".into())
    }

    pub fn forward_block(&mut self, tokens: &[u32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        if self.has_recurrent || tokens.is_empty() || tokens.len() > MAX_VERIFY_BLOCK {
            return None;
        }
        let start = self.pos;
        if start + tokens.len() > self.max_context {
            return Some(Err(MetalError::ContextExceeded {
                pos: start + tokens.len(),
                max: self.max_context,
            }
            .to_string()));
        }
        self.block_start = Some(start);
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            match self.forward_token(tok) {
                Ok(l) => out.push(l),
                Err(e) => return Some(Err(e.to_string())),
            }
        }
        Some(Ok(out))
    }

    pub fn commit_block(&mut self, keep: usize) -> Result<(), MetalError> {
        let Some(start) = self.block_start.take() else {
            return Ok(());
        };
        let target = start.saturating_add(keep);
        if target > self.max_context {
            return Err(MetalError::ContextExceeded {
                pos: target,
                max: self.max_context,
            });
        }
        self.pos = target;
        Ok(())
    }

    fn run_single_token(&mut self, token: u32) -> Result<(), MetalError> {
        if token as usize >= self.vocab_size {
            return Err(MetalError::TokenOutOfRange {
                token,
                vocab: self.vocab_size,
            });
        }
        if self.pos >= self.max_context {
            return Err(MetalError::ContextExceeded {
                pos: self.pos,
                max: self.max_context,
            });
        }

        let cur_pos = self.pos;
        self.scratch.tokens.write_bytes(0, as_bytes(&[token]))?;

        let embed_dtype = match self.embedding.meta.dtype {
            DType::F32 => 0u32,
            DType::F16 => 1u32,
            DType::BF16 => 2u32,
            DType::Q8 => 3u32,
            _ => 4u32,
        };
        dispatch_embed_gather(
            &self.dev,
            &mut self.reg,
            &mut self.cmd,
            self.embedding.slice.clone(),
            self.scratch.tokens.as_slice(),
            self.scratch.hidden.as_slice(),
            EmbedParams {
                hidden: self.hidden as u32,
                vocab_size: self.vocab_size as u32,
                count: 1,
                dtype: embed_dtype,
                scale: if self.embedding_scale > 0.0 {
                    self.embedding_scale
                } else {
                    1.0
                },
            },
        )?;
        self.cmd.barrier();

        if let Some(en) = self.embedding_norm.clone() {
            dispatch_rmsnorm(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.hidden.as_slice(),
                en,
                self.scratch.hidden.as_slice(),
                self.hidden as u32,
                1,
                self.rms_epsilon,
                0.0,
            )?;
            self.cmd.barrier();
        }

        let num_layers = self.layers.len();
        for idx in 0..num_layers {
            self.run_layer(idx, cur_pos)?;
        }

        dispatch_rmsnorm(
            &self.dev,
            &mut self.reg,
            &mut self.cmd,
            self.scratch.hidden.as_slice(),
            self.output_norm.clone(),
            self.scratch.norm_buf.as_slice(),
            self.hidden as u32,
            1,
            self.rms_epsilon,
            0.0,
        )?;
        self.cmd.barrier();

        self.dispatch_linear(
            &self.output_head.clone(),
            self.scratch.norm_buf.as_slice(),
            self.scratch.logits.as_slice(),
        )?;
        self.cmd.barrier();

        if (self.lm_head_multiplier - 1.0).abs() > f32::EPSILON {
            dispatch_elementwise(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.logits.as_slice(),
                self.scratch.logits.as_slice(),
                self.scratch.logits.as_slice(),
                self.output_vocab_len() as u32,
                ElemOp::Scale,
                self.lm_head_multiplier,
            )?;
            self.cmd.barrier();
        }

        if self.final_logit_softcap > 0.0 {
            dispatch_elementwise(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.logits.as_slice(),
                self.scratch.logits.as_slice(),
                self.scratch.logits.as_slice(),
                self.output_vocab_len() as u32,
                ElemOp::Softcap,
                self.final_logit_softcap,
            )?;
            self.cmd.barrier();
        }

        self.cmd.submit_and_wait(&self.dev)?;
        self.sync_profiler_handle();
        self.pos = cur_pos + 1;
        self.kv_high_water = self.kv_high_water.max(self.pos);
        Ok(())
    }

    fn run_layer(&mut self, idx: usize, cur_pos: usize) -> Result<(), MetalError> {
        let attn_norm = self.layers[idx].attn_norm.clone();
        dispatch_rmsnorm(
            &self.dev,
            &mut self.reg,
            &mut self.cmd,
            self.scratch.hidden.as_slice(),
            attn_norm,
            self.scratch.norm_buf.as_slice(),
            self.hidden as u32,
            1,
            self.rms_epsilon,
            0.0,
        )?;
        self.cmd.barrier();

        if let LayerMixer::Attention(ref attn) = self.layers[idx].mixer {
            let wq = attn.wq.clone();
            let wk = attn.wk.clone();
            let wv = attn.wv.clone();
            let wo = attn.wo.clone();
            let q_norm = attn.attn_q_norm.clone();
            let k_norm = attn.attn_k_norm.clone();
            let inv_freq = attn.rope_inv_freq.clone();
            let head_count = attn.head_count;
            let head_kv = attn.head_kv;
            let head_dim = attn.head_dim;
            let rope_half = attn.rope_half;
            let attn_scale = attn.attn_scale;
            let attn_window = attn.attn_window;
            let no_rope = attn.no_rope;
            let rope_attn_scale = attn.rope_attn_scale;
            let kv_idx = attn.shared_kv_source.unwrap_or(idx);

            self.dispatch_linear(
                &wq,
                self.scratch.norm_buf.as_slice(),
                self.scratch.q_buf.as_slice(),
            )?;
            self.dispatch_linear(
                &wk,
                self.scratch.norm_buf.as_slice(),
                self.scratch.k_buf.as_slice(),
            )?;
            if let Some(wv_w) = &wv {
                self.dispatch_linear(
                    wv_w,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.v_buf.as_slice(),
                )?;
            }
            self.cmd.barrier();

            if let Some(qn) = q_norm {
                dispatch_rmsnorm(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    qn,
                    self.scratch.q_buf.as_slice(),
                    head_dim as u32,
                    head_count as u32,
                    self.rms_epsilon,
                    0.0,
                )?;
            }
            if let Some(kn) = k_norm {
                dispatch_rmsnorm(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    kn,
                    self.scratch.k_buf.as_slice(),
                    head_dim as u32,
                    head_kv as u32,
                    self.rms_epsilon,
                    0.0,
                )?;
            }
            self.cmd.barrier();

            if !no_rope && rope_half > 0 {
                dispatch_rope(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    inv_freq.clone(),
                    head_count as u32,
                    head_dim as u32,
                    rope_half as u32,
                    cur_pos as u32,
                    rope_attn_scale,
                )?;
                dispatch_rope(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    inv_freq,
                    head_kv as u32,
                    head_dim as u32,
                    rope_half as u32,
                    cur_pos as u32,
                    rope_attn_scale,
                )?;
                self.cmd.barrier();
            }

            let kv = self.kv_caches[kv_idx]
                .as_ref()
                .ok_or_else(|| MetalError::Metal(format!("layer {idx}: missing KV cache")))?;
            let ring_len = kv.ring_len;
            let is_q8 = kv.is_q8;
            let kv_k = kv.k_data.as_slice();
            let kv_v = kv.v_data.as_slice();
            let kv_ks = kv.k_scales.as_ref().map(|b| b.as_slice());
            let kv_vs = kv.v_scales.as_ref().map(|b| b.as_slice());

            if is_q8 {
                dispatch_kv_store_q8(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    self.scratch.v_buf.as_slice(),
                    kv_k.clone(),
                    kv_v.clone(),
                    kv_ks.clone().expect("q8 kv_ks"),
                    kv_vs.clone().expect("q8 kv_vs"),
                    KvStoreParams {
                        head_kv: head_kv as u32,
                        head_dim: head_dim as u32,
                        cache_len: ring_len as u32,
                        pos: cur_pos as u32,
                        count: 1,
                    },
                )?;
            } else {
                dispatch_kv_store_f16(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.k_buf.as_slice(),
                    self.scratch.v_buf.as_slice(),
                    kv_k.clone(),
                    kv_v.clone(),
                    KvStoreParams {
                        head_kv: head_kv as u32,
                        head_dim: head_dim as u32,
                        cache_len: ring_len as u32,
                        pos: cur_pos as u32,
                        count: 1,
                    },
                )?;
            }
            self.cmd.barrier();

            let seq_len = cur_pos + 1;
            let splits = seq_len.div_ceil(64).clamp(1, DECODE_MAX_SPLITS);
            let params = AttnDecodeParams {
                head_count: head_count as u32,
                head_kv: head_kv as u32,
                head_dim: head_dim as u32,
                cache_len: ring_len as u32,
                seq_len: seq_len as u32,
                window: attn_window as u32,
                splits: splits as u32,
                scale: attn_scale,
                softcap: self.attn_logit_softcap,
            };
            if is_q8 {
                dispatch_attn_decode_q8(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    kv_k,
                    kv_v,
                    kv_ks.expect("q8 kv_ks"),
                    kv_vs.expect("q8 kv_vs"),
                    self.scratch.attn_partial_ml.as_slice(),
                    self.scratch.attn_partial_acc.as_slice(),
                    self.scratch.attn_out.as_slice(),
                    params,
                )?;
            } else {
                dispatch_attn_decode_f16(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.q_buf.as_slice(),
                    kv_k,
                    kv_v,
                    self.scratch.attn_partial_ml.as_slice(),
                    self.scratch.attn_partial_acc.as_slice(),
                    self.scratch.attn_out.as_slice(),
                    params,
                )?;
            }
            self.cmd.barrier();

            self.dispatch_linear(
                &wo,
                self.scratch.attn_out.as_slice(),
                self.scratch.attn_gate.as_slice(),
            )?;
            self.cmd.barrier();
        } else if let LayerMixer::ShortConv(ref sc) = self.layers[idx].mixer {
            let in_proj = sc.in_proj.clone();
            let out_proj = sc.out_proj.clone();
            let conv_w = sc.conv_w.clone();
            let state = sc.state.as_slice();
            let embd = sc.embd as u32;
            let klen = sc.klen as u32;

            self.dispatch_linear(
                &in_proj,
                self.scratch.norm_buf.as_slice(),
                self.scratch.rec_proj.as_slice(),
            )?;
            self.cmd.barrier();
            dispatch_shortconv(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.rec_proj.as_slice(),
                conv_w,
                state,
                self.scratch.rec_out.as_slice(),
                embd,
                klen,
            )?;
            self.cmd.barrier();
            self.dispatch_linear(
                &out_proj,
                self.scratch.rec_out.as_slice(),
                self.scratch.attn_gate.as_slice(),
            )?;
            self.cmd.barrier();
        } else if let LayerMixer::DeltaNet(ref dn) = self.layers[idx].mixer {
            let qkv_proj = dn.qkv_proj.clone();
            let a_proj = dn.a_proj.clone();
            let b_proj = dn.b_proj.clone();
            let z_proj = dn.z_proj.clone();
            let out_proj = dn.out_proj.clone();
            let conv_w = dn.conv_w.clone();
            let norm_w = dn.norm.clone();
            let a_log = dn.a_log.clone();
            let dt_bias = dn.dt_bias.clone();
            let conv_state = dn.conv_state.as_slice();
            let rec_state = dn.rec_state.as_slice();
            let params = DeltaNetParams {
                conv_dim: dn.conv_dim as u32,
                conv_klen: dn.conv_klen as u32,
                num_k_heads: dn.num_key_heads as u32,
                num_v_heads: dn.num_value_heads as u32,
                head_k_dim: dn.head_key_dim as u32,
                head_v_dim: dn.head_value_dim as u32,
                is_sigmoid: u32::from(dn.is_sigmoid),
            };

            self.dispatch_linear(
                &qkv_proj,
                self.scratch.norm_buf.as_slice(),
                self.scratch.rec_proj.as_slice(),
            )?;
            self.dispatch_linear(
                &a_proj,
                self.scratch.norm_buf.as_slice(),
                self.scratch.q_buf.as_slice(),
            )?;
            self.dispatch_linear(
                &b_proj,
                self.scratch.norm_buf.as_slice(),
                self.scratch.k_buf.as_slice(),
            )?;
            self.dispatch_linear(
                &z_proj,
                self.scratch.norm_buf.as_slice(),
                self.scratch.v_buf.as_slice(),
            )?;
            self.cmd.barrier();

            dispatch_deltanet_conv(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.rec_proj.as_slice(),
                conv_w,
                conv_state,
                self.scratch.rec_out.as_slice(),
                params,
            )?;
            self.cmd.barrier();

            dispatch_deltanet_step(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.rec_out.as_slice(),
                self.scratch.q_buf.as_slice(),
                self.scratch.k_buf.as_slice(),
                a_log,
                dt_bias,
                rec_state,
                self.scratch.attn_out.as_slice(),
                params,
            )?;
            self.cmd.barrier();

            dispatch_deltanet_norm(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.attn_out.as_slice(),
                self.scratch.v_buf.as_slice(),
                norm_w,
                self.scratch.rec_out.as_slice(),
                params,
            )?;
            self.cmd.barrier();

            self.dispatch_linear(
                &out_proj,
                self.scratch.rec_out.as_slice(),
                self.scratch.attn_gate.as_slice(),
            )?;
            self.cmd.barrier();
        }

        if let Some(post_attn) = self.layers[idx].post_attn_norm.clone() {
            dispatch_rmsnorm(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.attn_gate.as_slice(),
                post_attn,
                self.scratch.attn_gate.as_slice(),
                self.hidden as u32,
                1,
                self.post_norm_eps,
                0.0,
            )?;
            self.cmd.barrier();
        }

        let ffn_norm = self.layers[idx].ffn_norm.clone();
        dispatch_residual_add_rmsnorm(
            &self.dev,
            &mut self.reg,
            &mut self.cmd,
            self.scratch.hidden.as_slice(),
            self.scratch.attn_gate.as_slice(),
            ffn_norm,
            self.scratch.norm_buf.as_slice(),
            self.hidden as u32,
            1,
            self.rms_epsilon,
            0.0,
        )?;
        self.cmd.barrier();

        let act_op = match self.layers[idx].ffn_activation {
            GateAct::Gelu | GateAct::GeluTanh => ElemOp::GeGlu,
            GateAct::Silu | GateAct::Identity => ElemOp::SwiGlu,
        };

        if let (Some(w_up), Some(w_down)) = (
            self.layers[idx].ffn_up.clone(),
            self.layers[idx].ffn_down.clone(),
        ) {
            let w_gate = self.layers[idx].ffn_gate.clone();
            let ffn_dim = w_up.meta.rows as u32;
            self.dispatch_linear(
                &w_up,
                self.scratch.norm_buf.as_slice(),
                self.scratch.ffn_up.as_slice(),
            )?;
            if let Some(wg) = w_gate {
                self.dispatch_linear(
                    &wg,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.ffn_gate.as_slice(),
                )?;
                self.cmd.barrier();
                dispatch_elementwise(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_gate.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    ffn_dim,
                    act_op,
                    0.0,
                )?;
            }
            self.cmd.barrier();
            self.dispatch_linear(
                &w_down,
                self.scratch.ffn_up.as_slice(),
                self.scratch.ffn_down.as_slice(),
            )?;
            self.cmd.barrier();
            if let Some(post_ffn) = self.layers[idx].post_ffn_norm.clone() {
                dispatch_rmsnorm(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_down.as_slice(),
                    post_ffn,
                    self.scratch.ffn_down.as_slice(),
                    self.hidden as u32,
                    1,
                    self.post_norm_eps,
                    0.0,
                )?;
                self.cmd.barrier();
            }
            dispatch_elementwise(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.hidden.as_slice(),
                self.scratch.ffn_down.as_slice(),
                self.scratch.hidden.as_slice(),
                self.hidden as u32,
                ElemOp::Add,
                0.0,
            )?;
            self.cmd.barrier();
        } else if self.layers[idx].moe.is_some() && self.moe_scratch.is_some() {
            let (router, bias, num_experts, top_k, use_sigmoid, renormalize, route_scale) = {
                let moe = self.layers[idx].moe.as_ref().expect("checked");
                (
                    moe.router.clone(),
                    moe.expert_bias.clone(),
                    moe.experts.len(),
                    moe.top_k,
                    moe.use_sigmoid,
                    moe.renormalize,
                    moe.route_scale,
                )
            };
            let router_logits = self
                .moe_scratch
                .as_ref()
                .expect("checked")
                .router_logits
                .as_slice();
            let indices_buf = self
                .moe_scratch
                .as_ref()
                .expect("checked")
                .indices
                .as_slice();
            let weights_buf = self
                .moe_scratch
                .as_ref()
                .expect("checked")
                .weights
                .as_slice();
            let expert_outs_buf = self
                .moe_scratch
                .as_ref()
                .expect("checked")
                .expert_outs
                .as_slice();
            let shared_out_buf = self
                .moe_scratch
                .as_ref()
                .expect("checked")
                .shared_out
                .as_slice();
            let shared_gate_buf = self
                .moe_scratch
                .as_ref()
                .expect("checked")
                .shared_gate
                .as_slice();

            self.dispatch_linear(
                &router,
                self.scratch.norm_buf.as_slice(),
                router_logits.clone(),
            )?;
            self.cmd.barrier();
            dispatch_moe_router_topk(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                router_logits,
                bias,
                indices_buf.clone(),
                weights_buf.clone(),
                MoeRouterParams {
                    num_experts: num_experts as u32,
                    top_k: top_k as u32,
                    use_sigmoid: u32::from(use_sigmoid),
                    renormalize: u32::from(renormalize),
                    route_scale,
                },
            )?;
            self.cmd.submit_and_wait(&self.dev)?;

            let mut idx_bytes = vec![0u8; top_k * 4];
            indices_buf.read_bytes(0, &mut idx_bytes)?;
            let selected: Vec<usize> = idx_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
                .collect();

            for (slot, &expert_idx) in selected.iter().enumerate() {
                let (e_gate, e_up, e_down) = {
                    let moe = self.layers[idx].moe.as_ref().expect("checked");
                    let e = &moe.experts[expert_idx];
                    (e.gate.clone(), e.up.clone(), e.down.clone())
                };
                let ffn_dim = e_up.meta.rows as u32;
                self.dispatch_linear(
                    &e_gate,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.ffn_gate.as_slice(),
                )?;
                self.dispatch_linear(
                    &e_up,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                )?;
                self.cmd.barrier();
                dispatch_elementwise(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_gate.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    ffn_dim,
                    act_op,
                    0.0,
                )?;
                self.cmd.barrier();
                let mut out_slice = expert_outs_buf.clone();
                out_slice.offset += (slot * self.hidden * 4) as u64;
                self.dispatch_linear(&e_down, self.scratch.ffn_up.as_slice(), out_slice)?;
                self.cmd.barrier();
            }

            let shared_info = self.layers[idx].moe.as_ref().and_then(|m| {
                m.shared.as_ref().map(|s| {
                    (
                        s.gate.clone(),
                        s.up.clone(),
                        s.down.clone(),
                        s.output_gate.clone(),
                    )
                })
            });
            let (has_shared, has_shared_gate) = if let Some((sg, su, sd, s_out_gate)) = shared_info
            {
                let ffn_dim = su.meta.rows as u32;
                self.dispatch_linear(
                    &sg,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.ffn_gate.as_slice(),
                )?;
                self.dispatch_linear(
                    &su,
                    self.scratch.norm_buf.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                )?;
                self.cmd.barrier();
                dispatch_elementwise(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    self.scratch.ffn_gate.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    self.scratch.ffn_up.as_slice(),
                    ffn_dim,
                    act_op,
                    0.0,
                )?;
                self.cmd.barrier();
                self.dispatch_linear(&sd, self.scratch.ffn_up.as_slice(), shared_out_buf.clone())?;
                if let Some(og) = s_out_gate {
                    self.dispatch_linear(
                        &og,
                        self.scratch.norm_buf.as_slice(),
                        shared_gate_buf.clone(),
                    )?;
                    self.cmd.barrier();
                    (1u32, 1u32)
                } else {
                    self.cmd.barrier();
                    (1u32, 0u32)
                }
            } else {
                (0u32, 0u32)
            };

            dispatch_moe_combine(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                expert_outs_buf,
                weights_buf,
                shared_out_buf,
                shared_gate_buf,
                self.scratch.ffn_down.as_slice(),
                MoeCombineParams {
                    hidden: self.hidden as u32,
                    top_k: top_k as u32,
                    has_shared,
                    has_shared_gate,
                },
            )?;
            self.cmd.barrier();
            dispatch_elementwise(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                self.scratch.hidden.as_slice(),
                self.scratch.ffn_down.as_slice(),
                self.scratch.hidden.as_slice(),
                self.hidden as u32,
                ElemOp::Add,
                0.0,
            )?;
            self.cmd.barrier();
        }
        Ok(())
    }

    fn dispatch_linear(
        &mut self,
        w: &DeviceWeight,
        x: crate::memory::BufferSlice,
        dst: crate::memory::BufferSlice,
    ) -> Result<(), MetalError> {
        let rows = w.meta.rows as u32;
        let cols = w.meta.cols as u32;
        let stride = w.meta.stride as u32;
        match w.meta.dtype {
            DType::F32 => dispatch_matvec(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                "f32_matvec",
                w.slice.clone(),
                x,
                dst,
                rows,
                cols,
                stride,
            ),
            DType::F16 => dispatch_matvec(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                "f16_matvec",
                w.slice.clone(),
                x,
                dst,
                rows,
                cols,
                stride,
            ),
            DType::BF16 => dispatch_matvec(
                &self.dev,
                &mut self.reg,
                &mut self.cmd,
                "bf16_matvec",
                w.slice.clone(),
                x,
                dst,
                rows,
                cols,
                stride,
            ),
            DType::Q8 | DType::Q4 | DType::K6 | DType::K4 => {
                let blocks = cols.div_ceil(32);
                dispatch_quantize_act_q8(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    x,
                    self.scratch.act_q.as_slice(),
                    self.scratch.act_s.as_slice(),
                    1,
                    blocks,
                )?;
                self.cmd.barrier();
                let data = w.slice.clone();
                let mut scales = w.slice.clone();
                scales.offset += w.meta.scale_off as u64;
                match w.meta.dtype {
                    DType::Q8 => dispatch_q8_matvec(
                        &self.dev,
                        &mut self.reg,
                        &mut self.cmd,
                        data,
                        scales,
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        dst,
                        rows,
                        cols,
                        blocks,
                    ),
                    DType::Q4 => dispatch_q4_matvec(
                        &self.dev,
                        &mut self.reg,
                        &mut self.cmd,
                        data,
                        scales,
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        dst,
                        rows,
                        cols,
                        blocks,
                    ),
                    DType::K6 => dispatch_k6_matvec(
                        &self.dev,
                        &mut self.reg,
                        &mut self.cmd,
                        data,
                        scales,
                        self.scratch.act_q.as_slice(),
                        self.scratch.act_s.as_slice(),
                        dst,
                        rows,
                        cols,
                        blocks,
                    ),
                    DType::K4 => {
                        let mut subs = w.slice.clone();
                        subs.offset += w.meta.sub_scale_off as u64;
                        dispatch_k4_matvec(
                            &self.dev,
                            &mut self.reg,
                            &mut self.cmd,
                            data,
                            subs,
                            scales,
                            self.scratch.act_q.as_slice(),
                            self.scratch.act_s.as_slice(),
                            dst,
                            rows,
                            blocks,
                        )
                    }
                    _ => unreachable!(),
                }
            }
            other if other.is_nq() => {
                let blocks = cols.div_ceil(32);
                let mut scales = w.slice.clone();
                scales.offset += w.meta.scale_off as u64;
                let mut mins = w.slice.clone();
                mins.offset += w.meta.sub_scale_off as u64;
                dispatch_nq4_matvec(
                    &self.dev,
                    &mut self.reg,
                    &mut self.cmd,
                    w.slice.clone(),
                    scales,
                    mins,
                    x,
                    dst,
                    rows,
                    cols,
                    blocks,
                )
            }
            other => Err(MetalError::Unsupported(format!(
                "linear dispatch for dtype {other}"
            ))),
        }
    }

    fn sync_profiler_handle(&self) {
        if let (Some(handle), Some(report)) = (&self.profiler_handle, self.profile_report())
            && let Ok(mut guard) = handle.lock()
        {
            *guard = report;
        }
    }
}
