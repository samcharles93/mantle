//! Per-token forward pass for the dense, LFM2/LFM3 hybrid and routed decoders.
//!
//! # Order of operations
//!
//! Per layer, with deterministic evaluation order and rounding:
//!
//! 1. RMSNorm of the residual stream. A recurrent (`conv`) layer then runs the
//!    short-conv block instead of steps 2-7; every layer continues at step 8.
//! 2. Q, K and V projections (a fused Q+gate tensor projects through all rows,
//!    then splits per head), then any biases.
//! 3. Per-head RMSNorm of Q and K (qwen3-style) and the optional V norm.
//! 4. RoPE for Q and K with the layer's inverse frequencies and scale.
//! 5. KV store through `engine::kv` at `pos % cache_len`.
//! 6. Decode attention over `[start, pos]` with `run_attn_heads`.
//! 7. Optional attention output gate, then the Wo projection.
//! 8. Residual add, optional post-attention norm.
//! 9. FFN norm, gate/up, SiLU (or GELU) times up, down, optional post-FFN
//!    norm, residual add.
//! 10. Output norm and LM head, then any head multiplier and logit softcap.
//!
//! Sums are never reassociated and `mul_add` is used only where FMA is
//! explicitly intended.
//!
//! # Weight variants
//!
//! Dense weights, cached int8 weights and packed Q4/K4/GQ4 weights are supported.
//! Other uncached quantized projections return [`ForwardError::Unsupported`].
//! Embedding lookup reads the original payload, not a matvec cache.
//!
//! # RoPE and batched prefill
//!
//! The per-token path computes each RoPE angle per call without reading
//! precomputed cos/sin tables. Batched prefill lives in `prefill`; the
//! per-token path here runs one token at a time through `forward_token`.

use std::sync::OnceLock;

pub(crate) type BlockWithStreams = (Vec<Vec<f32>>, Vec<f32>);

use mantle_kernels::gemm::layout::{Family, grouped_regions, is_packed4_dtype, quant_layout};
use mantle_kernels::gemm::quant::{
    Nq4ActBatch, Packed4x8Ref, QuantCacheRef, QuantMat, can_batch_quant, can_nq4_prequant,
    dequantize_row, matmat_nq4_prequant, matmat_quant_rows_serial, matvec_packed4,
    matvec_packed4_group,
};
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_kernels::quant::{
    Aq4Weights, BLOCK, DecodedWeights, K6Weights, Nq4Weights, QuantVec, TcWeights, TqWeights,
    WScales, fill_nq4_planes, nq4_planes_bytes, rht64_forward_into,
};
use mantle_kernels::{bf16, cpu, parallel};
use mantle_ops::activations::{
    exact_silu, fast_softcap, gelu_exact, sigmoid, silu, softcapped_swiglu, softplus,
};
use mantle_ops::attn::{AttnContext, SoftmaxOp, run_attn_heads, run_attn_heads_slice};
use mantle_ops::cca::{
    CcaConvParams, affine_residual_mix, affine_scale_bias, cca_qk_conv_step, cca_qk_residual,
    l2_qk_norm,
};
use mantle_ops::elementwise::add;
use mantle_ops::fastmath::{fast_exp, gelu_vec, sigmoid_vec, silu_vec};
use mantle_ops::norm::rms_norm;
use mantle_ops::rope::{apply_mrope, apply_rope};
use mantle_ops::routing::{select_routed_experts, select_top1_biased_softmax_with_skip};
use mcf::{DType, E2M1_VALUES, ExpertFormat, e4m3_to_f32, e8m0_to_f32};
use rayon::prelude::*;

use crate::kv::AttnCache;
use crate::model::{Mat, NativeExpertMat};
use crate::prefill::{BatchScratch, PrefillStats};
use crate::profile::{self, Phase};
use crate::runtime::{
    CcaLayer, ConvKernel, DeltaNetLayer, GateActivation, HiddenTaps, Instance, Layer, LinearBias,
    LoadedVec, LoopKvMode, MoEActivation, MoEExperts, MoELayer, MoEShared, StackedMat, StackedRows,
    TraceSink, Weight, ZayaMoeLayer,
};

/// Logit and residual multipliers passed from the runtime config rather than
/// derived from the container.
///
/// The dense llama/qwen3 fixtures set none of them, so [`Default`] is neutral:
/// no scaling, no softcaps. A caller loading a family that does set them passes
/// the values explicitly rather than having them guessed here.
#[derive(Clone, Copy, Debug)]
pub struct ForwardConfig {
    /// `lm_head_multiplier`; 0 and 1 both mean "unscaled".
    pub lm_head_multiplier: f32,
    /// `final_logit_softcapping`; 0 disables it.
    pub final_logit_softcap: f32,
    /// `attn_logit_softcapping`; 0 disables it.
    pub attn_logit_softcap: f32,
    /// `embedding_multiplier`; 0 and 1 both mean "unscaled".
    pub embedding_multiplier: f32,
    /// `residual_multiplier`; 0 is normalised to 1.
    pub residual_scale: f32,
    /// Optional epsilon for post-attention and post-FFN norms; 0 falls back to `rms_epsilon`.
    pub post_norm_eps: f32,
    /// Whether the batched prefill path may run. `MANTLE_CPU_BATCHED_PREFILL=0`
    /// forces the same fallback; this field also lets tests exercise the
    /// per-token path without touching the process environment.
    pub prefill_enabled: bool,
    /// Chunk size for batched prefill. 0 reads `MANTLE_CPU_MAX_BATCH` and then
    /// falls back to 64; any positive value is clamped to `[1, 4096]`.
    pub prefill_max_batch: usize,
    /// Whether tiled prefill attention splits across KV heads when row tiles
    /// alone do not saturate the worker pool. `MANTLE_PREFILL_KV_SPLIT=0`
    /// disables it globally; this field also lets tests and benchmarks toggle
    /// it without mutating the process environment.
    pub prefill_kv_split: bool,
    /// Lookahead page-cache prefetching for mmap'd [`NgramEmbedding`] tables.
    ///
    /// Enabled by default; `MANTLE_ENGRAM_PREFETCH=0` disables it. On Unix,
    /// [`Model`] advises `MADV_RANDOM` on the table shards to disable
    /// sequential readahead and issues page-coalesced `madvise(MADV_WILLNEED)`
    /// for the upcoming token or batch across all engram layers before layer 0
    /// runs.
    pub engram_prefetch: bool,
    /// Optional recurrent-stage pass count for latent-looped decoders (`None`
    /// uses the model config's default).
    pub loop_passes: Option<usize>,
    /// Optional KV-cache mode override for latent-looped decoders (`None` uses
    /// the mode declared in the model config).
    pub loop_kv_mode: Option<LoopKvMode>,
}

impl ForwardConfig {
    /// The multipliers and softcaps the loaded config declares. The dense
    /// fixtures set none, so this is [`Default`] for them; Gemma and Granite
    /// set one or more.
    pub fn from_instance(instance: &Instance) -> Self {
        let cfg = &instance.config;
        Self {
            lm_head_multiplier: cfg.lm_head_multiplier,
            final_logit_softcap: cfg.final_logit_softcap,
            attn_logit_softcap: cfg.attn_logit_softcap,
            embedding_multiplier: cfg.embedding_multiplier,
            residual_scale: cfg.residual_scale,
            post_norm_eps: cfg.post_norm_eps as f32,
            ..Self::default()
        }
    }
}

impl Default for ForwardConfig {
    fn default() -> Self {
        Self {
            lm_head_multiplier: 0.0,
            final_logit_softcap: 0.0,
            attn_logit_softcap: 0.0,
            embedding_multiplier: 0.0,
            residual_scale: 0.0,
            post_norm_eps: 0.0,
            prefill_enabled: true,
            prefill_max_batch: 0,
            prefill_kv_split: true,
            engram_prefetch: true,
            loop_passes: None,
            loop_kv_mode: None,
        }
    }
}

/// Errors from the forward pass.
///
/// Every shape or dtype problem names the tensor it came from. [`Model::new`]
/// validates all shapes once, so a per-token error is a caller mistake (token
/// id, context length) or an unsupported weight variant.
#[derive(Debug)]
pub enum ForwardError {
    ContextExceeded { pos: usize, max: usize },
    TokenOutOfRange { token: i32, vocab: usize },
    Shape { tensor: String, message: String },
    Unsupported { tensor: String, message: String },
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ContextExceeded { pos, max } => {
                write!(f, "context length exceeded: {pos} >= {max}")
            }
            Self::TokenOutOfRange { token, vocab } => {
                write!(f, "token id out of range: {token} (vocab {vocab})")
            }
            Self::Shape { tensor, message } => write!(f, "{tensor}: {message}"),
            Self::Unsupported { tensor, message } => write!(f, "{tensor}: unsupported: {message}"),
        }
    }
}

impl std::error::Error for ForwardError {}

/// Why the shared decoder refuses a multi-stream (hyper-connection) layer:
/// those run in their architecture's own forward driver.
pub(crate) const STREAMS_REFUSED: &str =
    "the shared decoder runs single-stream layers only; this one has residual streams";

pub(crate) fn shape_error(tensor: &str, message: impl Into<String>) -> ForwardError {
    ForwardError::Shape {
        tensor: tensor.to_string(),
        message: message.into(),
    }
}

fn unsupported(tensor: &str, message: impl Into<String>) -> ForwardError {
    ForwardError::Unsupported {
        tensor: tensor.to_string(),
        message: message.into(),
    }
}

/// Widest Mamba block dimensions across the decoder layers. All zero when the
/// model has no Mamba layers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MambaDims {
    /// `2 * inner + 2 * groups * d_state + heads`, the in-projection width.
    pub(crate) proj: usize,
    pub(crate) inner: usize,
    pub(crate) conv_channels: usize,
    pub(crate) groups_dstate: usize,
    pub(crate) heads: usize,
}

/// Widest ZAYA CCA and EDA-MoE dimensions across the decoder layers. All zero
/// when the model has no ZAYA blocks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ZayaDims {
    pub(crate) qk_dim: usize,
    pub(crate) conv_mid: usize,
    pub(crate) delayed_v_dim: usize,
    pub(crate) router_hidden: usize,
    pub(crate) router_classes: usize,
    pub(crate) expert_gate_up: usize,
}

pub(crate) struct ZayaScratch {
    pub(crate) qk_raw: Vec<f32>,
    pub(crate) qk_conv: Vec<f32>,
    pub(crate) q_res: Vec<f32>,
    pub(crate) k_res: Vec<f32>,
    pub(crate) conv_mid: Vec<f32>,
    pub(crate) v_delayed: Vec<f32>,
    pub(crate) router_state: Vec<f32>,
    pub(crate) router_tmp1: Vec<f32>,
    pub(crate) router_tmp2: Vec<f32>,
    pub(crate) router_logits: Vec<f32>,
    pub(crate) expert_gate_up: Vec<f32>,
}

impl ZayaScratch {
    fn new(d: &ZayaDims, max_q_dim: usize, max_kv_stride: usize) -> Self {
        let has_cca = d.qk_dim > 0;
        Self {
            qk_raw: vec![0.0; d.qk_dim],
            qk_conv: vec![0.0; d.qk_dim],
            q_res: vec![0.0; if has_cca { max_q_dim } else { 0 }],
            k_res: vec![0.0; if has_cca { max_kv_stride } else { 0 }],
            conv_mid: vec![0.0; d.conv_mid],
            v_delayed: vec![0.0; d.delayed_v_dim],
            router_state: vec![0.0; d.router_hidden],
            router_tmp1: vec![0.0; d.router_hidden],
            router_tmp2: vec![0.0; d.router_hidden],
            router_logits: vec![0.0; d.router_classes],
            expert_gate_up: vec![0.0; d.expert_gate_up],
        }
    }
}

/// Dimensions the scratch buffers are sized from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dims {
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) max_q_dim: usize,
    pub(crate) max_kv_stride: usize,
    pub(crate) ffn: usize,
    pub(crate) gate: usize,
    pub(crate) head_dim: usize,
    pub(crate) scores: usize,
    pub(crate) quant_blocks: usize,
    /// Gemma 4 per-layer input total width; zero when the model has no
    /// per-layer input model.
    pub(crate) per_layer_total: usize,
    /// Widest Gated DeltaNet `[Q|K|V]` projection, zero without delta layers.
    pub(crate) delta_conv: usize,
    /// Widest delta value width.
    pub(crate) delta_value: usize,
    /// Widest delta per-value-head width, also covering the per-head gate
    /// vectors `A_log`/`dt_bias`/`in_proj_a`/`in_proj_b`.
    pub(crate) delta_head: usize,
    pub(crate) mamba: MambaDims,
    /// Residual-stream widths; zero for a single-stream model.
    pub(crate) streams: StreamDims,
    /// ZAYA CCA and EDA-MoE widths; zero for non-ZAYA models.
    pub(crate) zaya: ZayaDims,
    /// Gated DeltaProduct (GDP) linear-attention widths; zero without GDP layers.
    pub(crate) gdp: GdpDims,
}

pub(crate) struct Scratch {
    pub(crate) x: Vec<f32>,
    /// The residual streams and mixer buffers of a stream model.
    pub(crate) streams: StreamScratch,
    pub(crate) norm: Vec<f32>,
    pub(crate) norm2: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) attn_proj: Vec<f32>,
    pub(crate) ffn_up: Vec<f32>,
    pub(crate) ffn_gate: Vec<f32>,
    pub(crate) ffn_act: Vec<f32>,
    /// Fused Q+gate rows; a standalone gate uses the prefix instead.
    pub(crate) gate: Vec<f32>,
    pub(crate) gate_sig: Vec<f32>,
    /// Short-conv scratch: in-projection output `[3*hidden]`, gated input
    /// `[hidden]`, convolution output (then the out-projection input) `[hidden]`.
    pub(crate) sc_proj: Vec<f32>,
    pub(crate) sc_bx: Vec<f32>,
    pub(crate) sc_conv: Vec<f32>,
    pub(crate) head_tmp: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    /// Sized for the largest GQA group so grouped attention stays engaged.
    pub(crate) scores: Vec<f32>,
    pub(crate) quant_q16: Vec<i16>,
    pub(crate) quant_scales: Vec<f32>,
    /// Gemma 4 per-layer input scratch: the projected residual, the scaled
    /// token embedding, and the combined per-layer inputs (all `[layer_count *
    /// hidden_per_layer]`). Empty when the model has no per-layer input model.
    pub(crate) per_layer_proj: Vec<f32>,
    pub(crate) per_layer_tok: Vec<f32>,
    pub(crate) per_layer_input: Vec<f32>,
    /// Gated DeltaNet scratch, sized from the widest delta layer.
    pub(crate) delta_qkv: Vec<f32>,
    pub(crate) delta_conv: Vec<f32>,
    pub(crate) delta_a: Vec<f32>,
    pub(crate) delta_b: Vec<f32>,
    pub(crate) delta_z: Vec<f32>,
    pub(crate) delta_out: Vec<f32>,
    pub(crate) delta_head: Vec<f32>,
    /// Falcon-H1 Mamba block scratch, sized from the widest Mamba layer.
    pub(crate) mamba_in: Vec<f32>,
    pub(crate) mamba_proj: Vec<f32>,
    pub(crate) mamba_conv: Vec<f32>,
    pub(crate) mamba_z: Vec<f32>,
    /// The conv input, then reused as the SiLU/gated-norm temporary.
    pub(crate) mamba_x: Vec<f32>,
    pub(crate) mamba_b: Vec<f32>,
    pub(crate) mamba_c: Vec<f32>,
    pub(crate) mamba_dt: Vec<f32>,
    pub(crate) mamba_y: Vec<f32>,
    pub(crate) mamba_out: Vec<f32>,
    /// ZAYA CCA and cross-layer EDA router scratch.
    pub(crate) zaya: ZayaScratch,
    /// Gated DeltaProduct (GDP) linear-attention scratch.
    pub(crate) gdp: GdpScratch,
}

impl Scratch {
    fn new(d: Dims) -> Self {
        Self {
            x: vec![0.0; d.hidden],
            streams: StreamScratch::new(&d.streams, d.hidden),
            norm: vec![0.0; d.hidden],
            norm2: vec![0.0; d.hidden],
            q: vec![0.0; d.max_q_dim],
            k: vec![0.0; d.max_kv_stride],
            v: vec![0.0; d.max_kv_stride],
            attn_out: vec![0.0; d.max_q_dim],
            attn_proj: vec![0.0; d.hidden],
            ffn_up: vec![0.0; d.ffn],
            ffn_gate: vec![0.0; d.ffn],
            ffn_act: vec![0.0; d.ffn],
            gate: vec![0.0; d.gate],
            gate_sig: vec![0.0; d.gate],
            sc_proj: vec![0.0; 3 * d.hidden],
            sc_bx: vec![0.0; d.hidden],
            sc_conv: vec![0.0; d.hidden],
            head_tmp: vec![0.0; d.head_dim],
            logits: vec![0.0; d.vocab],
            scores: vec![0.0; d.scores.max(1)],
            quant_q16: vec![0; d.quant_blocks * 32],
            quant_scales: vec![0.0; d.quant_blocks.max(1)],
            per_layer_proj: vec![0.0; d.per_layer_total],
            per_layer_tok: vec![0.0; d.per_layer_total],
            per_layer_input: vec![0.0; d.per_layer_total],
            delta_qkv: vec![0.0; d.delta_conv],
            delta_conv: vec![0.0; d.delta_conv],
            delta_a: vec![0.0; d.delta_head],
            delta_b: vec![0.0; d.delta_head],
            delta_z: vec![0.0; d.delta_value],
            delta_out: vec![0.0; d.delta_value],
            delta_head: vec![0.0; d.delta_head],
            mamba_in: vec![0.0; d.hidden],
            mamba_proj: vec![0.0; d.mamba.proj],
            mamba_conv: vec![0.0; d.mamba.conv_channels],
            mamba_z: vec![0.0; d.mamba.inner],
            mamba_x: vec![0.0; d.mamba.conv_channels.max(d.mamba.inner)],
            mamba_b: vec![0.0; d.mamba.groups_dstate],
            mamba_c: vec![0.0; d.mamba.groups_dstate],
            mamba_dt: vec![0.0; d.mamba.heads],
            mamba_y: vec![0.0; d.mamba.inner],
            mamba_out: vec![0.0; d.hidden],
            zaya: ZayaScratch::new(&d.zaya, d.max_q_dim, d.max_kv_stride),
            gdp: GdpScratch::new(&d.gdp),
        }
    }
}

/// Scalar parameters of one attention layer, read before any mutable borrow.
#[derive(Clone, Copy, Debug)]
struct AttnParams {
    head_dim: usize,
    kv_idx: usize,
    kv_heads: usize,
    window: usize,
    scale: f32,
    fused: bool,
    value_from_key: bool,
    apply_v_norm: bool,
    apply_rope: bool,
    gate_rows: usize,
}

const MAX_CPU_CHECKPOINTS: usize = 2;

pub(crate) struct CpuCheckpoint {
    pub(crate) pos: usize,
    pub(crate) rope_delta: isize,
    pub(crate) multimodal_prefill_end: usize,
    pub(crate) short_conv: Vec<(usize, Vec<f32>)>,
    delta_net: Vec<(usize, Vec<f32>, Vec<f32>)>,
    gdp: Vec<(usize, Vec<f32>, Vec<f32>)>,
    latent_loop_gdp: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
    mamba: Vec<(usize, Vec<f32>, Vec<f32>)>,
    cca: Vec<(usize, Vec<f32>, Vec<f32>)>,
    /// Layer, history, conv state, and the EOS a fresh history is filled
    /// with.
    ngram_embed: Vec<(usize, Vec<i64>, Vec<f32>, i64)>,
    qsa_tail: Vec<(usize, Vec<f32>)>,
    pub(crate) ring_kv: Vec<(usize, AttnCache)>,
}

impl CpuCheckpoint {
    /// Allocate a zero-initialized checkpoint for `instance` without touching
    /// live layer state (excluding `ring_kv`, which `SequenceState` owns in
    /// `caches`).
    pub(crate) fn zeroed_for(instance: &Instance) -> Self {
        let mut short_conv = Vec::new();
        let mut delta_net = Vec::new();
        let mut gdp = Vec::new();
        let mut mamba = Vec::new();
        let mut cca = Vec::new();
        let mut ngram_embed = Vec::new();
        let mut qsa_tail = Vec::new();

        for (i, layer) in instance.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                short_conv.push((i, vec![0.0; conv.state.len()]));
            }
            if let Some(delta) = &layer.delta_net {
                delta_net.push((
                    i,
                    vec![0.0; delta.conv_state.len()],
                    vec![0.0; delta.recurrent_state.len()],
                ));
            }
            if let Some(g) = &layer.gdp {
                gdp.push((
                    i,
                    vec![0.0; g.conv_state.len()],
                    vec![0.0; g.recurrent_state.len()],
                ));
            }
            if let Some(m) = &layer.mamba {
                mamba.push((
                    i,
                    vec![0.0; m.conv_state.len()],
                    vec![0.0; m.ssm_state.len()],
                ));
            }
            if let Some(c) = &layer.cca {
                cca.push((
                    i,
                    vec![0.0; c.qk_history.len()],
                    vec![0.0; c.delayed_v_state.len()],
                ));
            }
            if let Some(ngram) = &layer.ngram_embed {
                ngram_embed.push((
                    i,
                    vec![ngram.eos_token; ngram.history.len()],
                    vec![0.0; ngram.conv_state.len()],
                    ngram.eos_token,
                ));
            }
            if let Some(indexer) = &layer.qsa_indexer {
                qsa_tail.push((i, vec![0.0; indexer.tail.len()]));
            }
        }

        Self {
            pos: 0,
            rope_delta: 0,
            multimodal_prefill_end: 0,
            short_conv,
            delta_net,
            gdp,
            latent_loop_gdp: Vec::new(),
            mamba,
            cca,
            ngram_embed,
            qsa_tail,
            ring_kv: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.pos = 0;
        for (_, state) in &mut self.short_conv {
            state.fill(0.0);
        }
        for (_, conv, rec) in &mut self.delta_net {
            conv.fill(0.0);
            rec.fill(0.0);
        }
        for (_, conv, rec) in &mut self.gdp {
            conv.fill(0.0);
            rec.fill(0.0);
        }
        for (_, _, conv, rec) in &mut self.latent_loop_gdp {
            conv.fill(0.0);
            rec.fill(0.0);
        }
        for (_, conv, ssm) in &mut self.mamba {
            conv.fill(0.0);
            ssm.fill(0.0);
        }
        for (_, qk_hist, del_v) in &mut self.cca {
            qk_hist.fill(0.0);
            del_v.fill(0.0);
        }
        for (_, history, conv, eos) in &mut self.ngram_embed {
            history.fill(*eos);
            conv.fill(0.0);
        }
        for (_, tail) in &mut self.qsa_tail {
            tail.fill(0.0);
        }
        self.ring_kv.clear();
    }

    /// Whether any layer keeps state beyond its KV cache, so a position cannot
    /// simply move back.
    pub(crate) fn has_recurrent_state(&self) -> bool {
        !(self.short_conv.is_empty()
            && self.delta_net.is_empty()
            && self.gdp.is_empty()
            && self.latent_loop_gdp.is_empty()
            && self.mamba.is_empty()
            && self.cca.is_empty()
            && self.ngram_embed.is_empty()
            && self.qsa_tail.is_empty())
    }

    /// Layer `layer`'s DeltaNet conv and recurrent state.
    pub(crate) fn delta_net_state_mut(
        &mut self,
        layer: usize,
    ) -> Option<(&mut Vec<f32>, &mut Vec<f32>)> {
        self.delta_net
            .iter_mut()
            .find(|(idx, ..)| *idx == layer)
            .map(|(_, conv, recurrent)| (conv, recurrent))
    }

    /// Layer `layer`'s n-gram history, read-only.
    pub(crate) fn ngram_history(&self, layer: usize) -> Option<&[i64]> {
        self.ngram_embed
            .iter()
            .find(|(idx, ..)| *idx == layer)
            .map(|(_, history, ..)| history.as_slice())
    }

    /// Layer `layer`'s n-gram history and conv state.
    pub(crate) fn ngram_state_mut(
        &mut self,
        layer: usize,
    ) -> Option<(&mut Vec<i64>, &mut Vec<f32>)> {
        self.ngram_embed
            .iter_mut()
            .find(|(idx, ..)| *idx == layer)
            .map(|(_, history, conv, _)| (history, conv))
    }

    /// Layer `layer`'s QSA indexer tail.
    pub(crate) fn qsa_tail_mut(&mut self, layer: usize) -> Option<&mut Vec<f32>> {
        self.qsa_tail
            .iter_mut()
            .find(|(idx, _)| *idx == layer)
            .map(|(_, tail)| tail)
    }

    pub(crate) fn short_conv_state_mut(&mut self, layer: usize) -> Option<&mut [f32]> {
        self.short_conv
            .iter_mut()
            .find(|(idx, _)| *idx == layer)
            .map(|(_, state)| state.as_mut_slice())
    }
}

/// Copy a snapshot's recurrent and ring-KV state back into `layers` and
/// return the position it was taken at.
pub(crate) fn restore_layers(layers: &mut [Layer], ckpt: &CpuCheckpoint) -> usize {
    let pos = ckpt.pos;

    for (i, state) in &ckpt.short_conv {
        if let Some(conv) = &mut layers[*i].short_conv {
            conv.state.copy_from_slice(state);
        }
    }
    for (i, conv_state, rec_state) in &ckpt.delta_net {
        if let Some(delta) = &mut layers[*i].delta_net {
            delta.conv_state.copy_from_slice(conv_state);
            delta.recurrent_state.copy_from_slice(rec_state);
        }
    }
    for (i, conv_state, rec_state) in &ckpt.gdp {
        if let Some(g) = &mut layers[*i].gdp {
            g.conv_state.copy_from_slice(conv_state);
            g.recurrent_state.copy_from_slice(rec_state);
        }
    }
    for (i, conv_state, ssm_state) in &ckpt.mamba {
        if let Some(m) = &mut layers[*i].mamba {
            m.conv_state.copy_from_slice(conv_state);
            m.ssm_state.copy_from_slice(ssm_state);
        }
    }
    for (i, qk_hist, del_v) in &ckpt.cca {
        if let Some(c) = &mut layers[*i].cca {
            c.qk_history.copy_from_slice(qk_hist);
            c.delayed_v_state.copy_from_slice(del_v);
        }
    }
    for (i, history, conv_state, _) in &ckpt.ngram_embed {
        if let Some(ngram) = &mut layers[*i].ngram_embed {
            ngram.history.copy_from_slice(history);
            ngram.conv_state.copy_from_slice(conv_state);
        }
    }
    for (i, tail) in &ckpt.qsa_tail {
        if let Some(indexer) = &mut layers[*i].qsa_indexer {
            indexer.tail.copy_from_slice(tail);
            let complete = pos / indexer.compress_ratio;
            indexer.blocks.truncate(complete * indexer.head_dim);
            indexer.selection.clear();
        }
    }
    for (i, cache) in &ckpt.ring_kv {
        layers[*i].attn_cache = cache.clone();
    }
    pos
}

/// A loaded dense decoder plus its reusable per-token state.
pub struct Model {
    pub(crate) instance: Instance,
    pub(crate) config: ForwardConfig,
    pub(crate) dims: Dims,
    pub(crate) scratch: Scratch,
    pub(crate) pos: usize,
    /// Signed offset `next_rope_pos - kv_pos` applied to 1D decode RoPE after a
    /// 3D MRoPE prefill.
    pub(crate) rope_delta: isize,
    /// Exclusive KV end position of the most recent multimodal MRoPE prefill.
    pub(crate) multimodal_prefill_end: usize,
    checkpoints: Vec<CpuCheckpoint>,
    /// `[chunk,width]` buffers for the batched prefill path, sized once from
    /// the chunk capacity. `None` when batched prefill is disabled.
    pub(crate) batch: Option<BatchScratch>,
    pub(crate) max_batch: usize,
    pub(crate) prefill_stats: PrefillStats,
    pub(crate) prefill_fallbacks: u64,
    /// Output-head runs, which is how a caller counts vocabulary projections
    /// rather than timing them.
    pub(crate) lm_head_runs: u64,
    /// Opt-in hidden-tap capture for the current forward.
    pub(crate) hidden_taps: HiddenTaps,
    /// The last [`Self::forward_block`], held until [`Self::commit_block`]
    /// says how much of it to keep.
    pending_block: Option<PendingBlock>,
    /// Optional SpeCache 1-bit/2-bit key proxy + sparse exact-KV controller.
    /// `None` on the standard dense path.
    pub(crate) specache: Option<crate::specache::SpecacheState>,
    /// Reusable per-layer side caches for prefix-free and guided continuous
    /// blocks (`block_without_prefix`, `block_guided`), avoiding per-step
    /// allocations.
    pub(crate) isolated_caches: Vec<crate::kv::AttnCache>,
    /// Per-visit runtime state for latent-looped decoders (`None` on flat
    /// single-pass decoders).
    pub(crate) latent_loop: Option<LatentLoopState>,
}

/// What [`Model::commit_block`] needs to keep a prefix of a verify block.
struct PendingBlock {
    start: usize,
    tokens: Vec<i32>,
    /// Recurrent and ring-KV state before the block, taken only when moving
    /// the position back would leave that state wrong.
    before: Option<CpuCheckpoint>,
}

impl Model {
    /// Validate every weight the dense path reads and allocate the scratch
    /// buffers. The instance is consumed because the model owns the caches.
    pub fn new(instance: Instance) -> Result<Self, ForwardError> {
        let config = ForwardConfig::from_instance(&instance);
        Self::with_config(instance, config)
    }

    pub fn with_config(
        instance: Instance,
        mut config: ForwardConfig,
    ) -> Result<Self, ForwardError> {
        let dims = validate(&instance)?;
        let mut scratch = Scratch::new(dims);
        let latent_loop = if let Some(lp_cfg) = &instance.config.latent_loop {
            let passes = config.loop_passes.unwrap_or(lp_cfg.default_loops);
            let kv_mode = config.loop_kv_mode.unwrap_or(lp_cfg.kv_mode);
            Some(LatentLoopState::new(
                &instance,
                lp_cfg,
                passes,
                kv_mode,
                &mut scratch,
            )?)
        } else {
            None
        };
        let max_batch = if config.prefill_max_batch > 0 {
            config.prefill_max_batch.clamp(1, 4096)
        } else {
            crate::prefill::env_max_batch()
        };
        let batch = if config.prefill_enabled && crate::prefill::env_enabled() {
            BatchScratch::new(&instance, max_batch)
        } else {
            None
        };
        config.prefill_kv_split = config.prefill_kv_split && crate::prefill::env_prefill_kv_split();
        config.engram_prefetch = config.engram_prefetch && streams::engram_prefetch_enabled();
        if config.engram_prefetch && dims.streams.ngram_embed > 0 {
            streams::advise_engram_tables(&instance, true);
        }
        Ok(Self {
            instance,
            config,
            dims,
            scratch,
            pos: 0,
            rope_delta: 0,
            multimodal_prefill_end: 0,
            checkpoints: Vec::new(),
            batch,
            max_batch,
            prefill_stats: PrefillStats::default(),
            prefill_fallbacks: 0,
            lm_head_runs: 0,
            hidden_taps: HiddenTaps::default(),
            pending_block: None,
            specache: None,
            isolated_caches: Vec::new(),
            latent_loop,
        })
    }

    /// Enable capture of decoder-layer residual outputs. An empty list disables
    /// capture and releases the buffer.
    pub fn set_hidden_tap_layers(
        &mut self,
        layers: &[i32],
        capacity: usize,
    ) -> Result<(), ForwardError> {
        let layer_count = self.instance.layers.len();
        let hidden = self.dims.hidden;
        if self.has_streams() && !layers.is_empty() {
            return Err(shape_error(
                "hidden taps",
                "a stream model has no single hidden row to tap",
            ));
        }
        self.hidden_taps
            .configure(layers, capacity, layer_count, hidden)
            .map_err(|message| shape_error("hidden taps", message))
    }

    /// The most recent capture. `rows` is authoritative.
    pub fn hidden_taps(&self) -> &HiddenTaps {
        &self.hidden_taps
    }

    pub fn clear_hidden_taps(&mut self) {
        self.hidden_taps = HiddenTaps::default();
    }

    /// Enable or reconfigure SpeCache proxy-guided sparse attention on this
    /// model, preserving already-encoded prefix proxies up to the current
    /// position when compatible.
    pub fn enable_specache(&mut self, config: crate::specache::SpecacheConfig) {
        let pos = self.pos;
        if let Some(sc) = &mut self.specache {
            sc.reconfigure(pos, config);
        } else {
            let dims: Vec<(usize, usize)> = self
                .instance
                .layers
                .iter()
                .map(|l| (l.head_kv, l.attn_cache.kv_stride()))
                .collect();
            self.specache = Some(crate::specache::SpecacheState::for_layers(&dims, config));
        }
    }

    /// Disable SpeCache and return to standard dense attention.
    pub fn disable_specache(&mut self) {
        self.specache = None;
    }

    /// Accumulated SpeCache statistics since the last enable/reconfigure/rewind.
    pub fn specache_stats(&self) -> Option<&crate::specache::SpecacheStats> {
        self.specache.as_ref().map(|s| s.stats())
    }

    /// Rewind both the model position and any attached SpeCache proxy/prefetch
    /// state back to `pos`.
    pub fn rewind_with_specache(&mut self, pos: usize) -> bool {
        let ok = self.rewind(pos);
        if ok && let Some(sc) = &mut self.specache {
            sc.rewind(pos);
        }
        ok
    }

    /// Run a causal 1-token speculative probe for `draft_tok` at `self.pos` to
    /// populate each layer's drafted Top-K prefetch selection, then rewind the
    /// probe slot without advancing `self.pos` or polluting SpeCache metrics.
    pub fn specache_probe_draft(&mut self, draft_tok: i32) -> Result<(), ForwardError> {
        let saved_pos = self.pos;
        if let Some(sc) = &mut self.specache {
            sc.set_draft_probe(true);
        }
        let res = self.forward_token_no_logits(draft_tok, None, false);
        if let Some(sc) = &mut self.specache {
            sc.set_draft_probe(false);
            sc.rewind_probe_slot(saved_pos);
        }
        self.pos = saved_pos;
        res
    }

    /// Clear any pending drafted prefetch selection so the upcoming step falls
    /// back to previous-query (`q_{t-1}`) lookahead.
    pub fn specache_clear_draft(&mut self) {
        if let Some(sc) = &mut self.specache {
            sc.clear_drafted_prefetch();
        }
    }

    /// Move the position counter without touching the caches (used when a
    /// verification block is rolled back).
    pub fn set_position(&mut self, pos: usize) {
        self.pos = pos;
    }

    /// True when mid-history KV excision is supported on this model's caches.
    pub fn can_excise_kv(&self) -> bool {
        !self.needs_checkpoint() && self.specache.is_none() && self.rope_delta == 0
    }

    /// Excise KV rows `[cut_start, cut_end)` from every KV-owning attention layer
    /// without re-prefilling the surviving tail `[cut_end, self.pos)`.
    ///
    /// Preserves at least [`crate::kv::MIN_EXCISE_SINK_TOKENS`] leading sink
    /// tokens and rotates surviving tail keys by `R(-(cut_end - cut_start))`
    /// across layers in parallel. Refuses recurrent, QSA, or sliding-window
    /// ring caches so callers fall back to checkpoint rewind and re-prefill.
    pub fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> Result<usize, ForwardError> {
        use rayon::prelude::*;

        if self.rope_delta != 0 {
            return Err(ForwardError::Unsupported {
                tensor: "excise_kv".to_string(),
                message: "KV excision is not supported with non-zero MRoPE rope_delta".to_string(),
            });
        }
        if !self.can_excise_kv() {
            return Err(shape_error(
                "excise_kv",
                "excision requires unwrapped full-attention caches without recurrent state",
            ));
        }
        if cut_start < crate::kv::MIN_EXCISE_SINK_TOKENS {
            return Err(shape_error(
                "excise_kv",
                format!(
                    "cut_start ({cut_start}) must preserve at least {} attention-sink tokens",
                    crate::kv::MIN_EXCISE_SINK_TOKENS
                ),
            ));
        }
        if cut_start >= cut_end || cut_end > self.pos {
            return Err(shape_error(
                "excise_kv",
                format!(
                    "invalid range [{cut_start}, {cut_end}) for pos {}",
                    self.pos
                ),
            ));
        }
        let delta = cut_end - cut_start;
        let cur_len = self.pos;
        let plans: Vec<Option<(usize, usize, Vec<f64>)>> = (0..self.instance.layers.len())
            .map(|index| {
                let params = attn_params(&self.instance, index);
                if params.kv_idx != index {
                    return None;
                }
                let inv_freq = if params.apply_rope {
                    self.instance.layers[index].rope(&self.instance).0.to_vec()
                } else {
                    Vec::new()
                };
                Some((params.kv_heads, params.head_dim, inv_freq))
            })
            .collect();

        let err: Result<(), String> = self
            .instance
            .layers
            .par_iter_mut()
            .zip(plans.par_iter())
            .try_for_each(|(layer, plan)| {
                let Some((kv_heads, head_dim, inv_freq)) = plan else {
                    return Ok(());
                };
                let shift = if inv_freq.is_empty() {
                    None
                } else {
                    Some(crate::kv::RopeShift {
                        kv_heads: *kv_heads,
                        head_dim: *head_dim,
                        inv_freq,
                        delta: -(delta as isize),
                    })
                };
                layer.attn_cache.excise(cut_start, cut_end, cur_len, shift)
            });
        err.map_err(|msg| shape_error("excise_kv", msg))?;

        self.pos -= delta;
        self.checkpoints.clear();
        self.pending_block = None;
        Ok(delta)
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// Gives the instance back, for changing weights and building a new model
    /// over it: scratch and other derived state are sized from the weights.
    pub fn into_instance(self) -> Instance {
        self.instance
    }

    pub fn config(&self) -> &ForwardConfig {
        &self.config
    }

    /// Toggle lookahead `madvise` prefetching for mmap'd n-gram tables and
    /// update the shard `MADV_RANDOM` / `MADV_NORMAL` advice accordingly.
    pub fn set_engram_prefetch(&mut self, enabled: bool) {
        self.config.engram_prefetch = enabled;
        if self.dims.streams.ngram_embed > 0 {
            streams::advise_engram_tables(&self.instance, enabled);
        }
    }
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn max_context(&self) -> usize {
        self.instance.max_context
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn forward_config(&self) -> ForwardConfig {
        self.config
    }

    pub(crate) fn stream_state(&self) -> &[f32] {
        let width = self.dims.streams.streams * self.dims.hidden;
        &self.scratch.streams.state[..width]
    }

    pub(crate) fn qsa_tail(&self, layer_idx: usize) -> Option<Vec<f32>> {
        self.instance
            .layers
            .get(layer_idx)?
            .qsa_indexer
            .as_ref()
            .map(|q| q.tail.clone())
    }

    pub(crate) fn truncate_qsa_layer(
        &mut self,
        layer_idx: usize,
        pos: usize,
        saved_tail: Option<&[f32]>,
    ) {
        if let Some(indexer) = self
            .instance
            .layers
            .get_mut(layer_idx)
            .and_then(|l| l.qsa_indexer.as_deref_mut())
        {
            let keep_blocks = pos / indexer.compress_ratio;
            indexer.blocks.truncate(keep_blocks * indexer.head_dim);
            if let Some(tail) = saved_tail {
                indexer.tail.copy_from_slice(tail);
            }
            indexer.selection.clear();
        }
        self.pos = pos;
    }

    pub(crate) fn forward_from_streams(
        &mut self,
        state: &[f32],
        pos: usize,
        want_logits: bool,
    ) -> Result<Vec<f32>, ForwardError> {
        let width = self.dims.streams.streams * self.dims.hidden;
        if state.len() != width {
            return Err(shape_error(
                "mtp streams",
                format!("got {} elements, want {width}", state.len()),
            ));
        }
        if pos >= self.instance.max_context {
            return Err(ForwardError::ContextExceeded {
                pos,
                max: self.instance.max_context,
            });
        }
        self.pos = pos;
        self.scratch.streams.state[..width].copy_from_slice(state);
        let eps = self.instance.rms_epsilon;
        self.decoder_layer::<dyn TraceSink>(0, 0, pos, 0, None, eps, None)?;
        if !want_logits {
            self.pos = pos + 1;
            return Ok(Vec::new());
        }
        self.output_head()?;
        self.pos = pos + 1;
        Ok(self.scratch.logits.clone())
    }

    pub(crate) fn prefill_capturing_streams(
        &mut self,
        tokens: &[i32],
    ) -> Result<(Vec<f32>, Vec<f32>), ForwardError> {
        crate::prefill::prefill_capturing_streams(self, tokens)
    }

    pub(crate) fn forward_block_capturing_streams(
        &mut self,
        tokens: &[i32],
    ) -> Option<Result<BlockWithStreams, ForwardError>> {
        if tokens.is_empty() || tokens.len() > self.max_context().saturating_sub(self.pos) {
            return None;
        }
        self.pending_block = None;
        let before = self.needs_checkpoint().then(|| self.snapshot());
        let start = self.pos;
        let (rows, streams) = match crate::prefill::forward_tokens_capturing_streams(self, tokens) {
            Ok(pair) => pair,
            Err(err) => return Some(Err(err)),
        };
        self.pending_block = Some(PendingBlock {
            start,
            tokens: tokens.to_vec(),
            before,
        });
        Some(Ok((rows, streams)))
    }

    /// Lowers the context limit; never raises it. The caches grow in pages as
    /// positions arrive, so a lower limit bounds them without reallocating.
    pub(crate) fn limit_context(&mut self, context: usize) {
        self.instance.max_context = self.instance.max_context.min(context.max(1));
        if let Some(lp) = &mut self.latent_loop {
            lp.limit_context(&self.instance);
        }
    }

    /// Bytes of KV cache this model holds at `context` positions.
    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        if let Some(lp) = &self.latent_loop {
            return lp.kv_cache_bytes(context);
        }
        self.instance.kv_cache_bytes(context)
    }

    /// Whether SpeCache proxy-guided sparse attention is supported on this model.
    pub fn supports_specache(&self) -> bool {
        self.latent_loop.is_none()
    }

    /// Whether prompt-lookup draft-and-verify is supported on this model.
    pub fn supports_lookup(&self) -> bool {
        self.latent_loop.is_none()
    }

    /// Active recurrent-stage pass count (`1` for flat decoders).
    pub fn loop_passes(&self) -> usize {
        self.latent_loop.as_ref().map_or(1, LatentLoopState::passes)
    }

    /// Active recurrent KV-cache mode, or `None` for flat decoders.
    pub fn loop_kv_mode(&self) -> Option<LoopKvMode> {
        self.latent_loop.as_ref().map(LatentLoopState::kv_mode)
    }

    pub fn vocab_size(&self) -> usize {
        self.dims.vocab
    }

    /// Clear the position. The KV caches are not zeroed: attention only reads
    /// `[start, pos]` and every one of those positions is written by the store
    /// before it is read. The short-conv, DeltaNet and Mamba states *are*
    /// zeroed, because a recurrent block reads them before any store on the
    /// first token of a new sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.rope_delta = 0;
        self.multimodal_prefill_end = 0;
        self.checkpoints.clear();
        self.pending_block = None;
        if let Some(sc) = &mut self.specache {
            sc.rewind(0);
        }
        if let Some(lp) = &mut self.latent_loop {
            lp.reset();
        }
        for layer in &mut self.instance.layers {
            if let Some(conv) = &mut layer.short_conv {
                conv.state.fill(0.0);
            }
            if let Some(delta) = &mut layer.delta_net {
                delta.conv_state.fill(0.0);
                delta.recurrent_state.fill(0.0);
            }
            if let Some(gdp) = &mut layer.gdp {
                gdp.conv_state.fill(0.0);
                gdp.recurrent_state.fill(0.0);
            }
            if let Some(mamba) = &mut layer.mamba {
                mamba.conv_state.fill(0.0);
                mamba.ssm_state.fill(0.0);
            }
            if let Some(cca) = &mut layer.cca {
                cca.reset();
            }
            if let Some(ngram) = &mut layer.ngram_embed {
                ngram.reset();
            }
            if let Some(indexer) = &mut layer.qsa_indexer {
                indexer.reset();
            }
        }
    }

    fn has_non_kv_state(&self) -> bool {
        self.latent_loop.is_some()
            || self.instance.layers.iter().any(|l| {
                l.short_conv.is_some()
                    || l.delta_net.is_some()
                    || l.gdp.is_some()
                    || l.mamba.is_some()
                    || l.cca.is_some()
                    || l.ngram_embed.is_some()
                    || l.qsa_indexer.is_some()
            })
    }

    /// True when any layer carries recurrent, QSA, or sliding-window ring state
    /// that cannot rewind cleanly without a saved checkpoint.
    pub fn needs_checkpoint(&self) -> bool {
        self.has_non_kv_state()
            || self
                .instance
                .layers
                .iter()
                .any(|l| l.attn_window > 0 && l.attn_cache.cache_len() > 0)
    }

    fn has_wrapped_cache(&self) -> bool {
        self.instance.layers.iter().any(|l| {
            let len = l.attn_cache.cache_len();
            len > 0 && self.pos > len
        })
    }

    /// Snapshot mutable recurrent and ring-KV state at the current position.
    pub fn checkpoint(&mut self) {
        let ckpt = self.snapshot();
        let pos = ckpt.pos;
        self.checkpoints.retain(|c| c.pos < pos);
        self.checkpoints.push(ckpt);
        while self.checkpoints.len() > MAX_CPU_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
    }

    /// Copy the recurrent and ring-KV state at the current position.
    pub(crate) fn snapshot(&self) -> CpuCheckpoint {
        let mut short_conv = Vec::new();
        let mut delta_net = Vec::new();
        let mut gdp = Vec::new();
        let mut mamba = Vec::new();
        let mut cca = Vec::new();
        let mut ngram_embed = Vec::new();
        let mut qsa_tail = Vec::new();
        let mut ring_kv = Vec::new();

        for (i, layer) in self.instance.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                short_conv.push((i, conv.state.clone()));
            }
            if let Some(delta) = &layer.delta_net {
                delta_net.push((i, delta.conv_state.clone(), delta.recurrent_state.clone()));
            }
            if let Some(g) = &layer.gdp {
                gdp.push((i, g.conv_state.clone(), g.recurrent_state.clone()));
            }
            if let Some(m) = &layer.mamba {
                mamba.push((i, m.conv_state.clone(), m.ssm_state.clone()));
            }
            if let Some(c) = &layer.cca {
                cca.push((i, c.qk_history.clone(), c.delayed_v_state.clone()));
            }
            if let Some(ngram) = &layer.ngram_embed {
                ngram_embed.push((
                    i,
                    ngram.history.clone(),
                    ngram.conv_state.clone(),
                    ngram.eos_token,
                ));
            }
            if let Some(indexer) = &layer.qsa_indexer {
                qsa_tail.push((i, indexer.tail.clone()));
            }
            if layer.attn_window > 0 && layer.attn_cache.cache_len() > 0 {
                ring_kv.push((i, layer.attn_cache.clone()));
            }
        }

        let latent_loop_gdp = self
            .latent_loop
            .as_ref()
            .map_or_else(Vec::new, LatentLoopState::snapshot_gdp);

        CpuCheckpoint {
            pos: self.pos,
            rope_delta: self.rope_delta,
            multimodal_prefill_end: self.multimodal_prefill_end,
            short_conv,
            delta_net,
            gdp,
            latent_loop_gdp,
            mamba,
            cca,
            ngram_embed,
            qsa_tail,
            ring_kv,
        }
    }

    fn restore_checkpoint(&mut self, idx: usize) -> usize {
        let rope_delta = self.checkpoints[idx].rope_delta;
        let multimodal_prefill_end = self.checkpoints[idx].multimodal_prefill_end;
        let pos = restore_layers(&mut self.instance.layers, &self.checkpoints[idx]);
        if let Some(lp) = &mut self.latent_loop {
            lp.restore_gdp(&self.checkpoints[idx].latent_loop_gdp);
        }
        self.pos = pos;
        self.rope_delta = rope_delta;
        self.multimodal_prefill_end = multimodal_prefill_end;
        self.pending_block = None;
        self.checkpoints.truncate(idx + 1);
        if let Some(sc) = &mut self.specache {
            sc.rewind(pos);
        }
        pos
    }

    /// Moves back to `pos` when the KV rows before it are still intact.
    ///
    /// Checkpoints past `pos` belong to the abandoned continuation. Keeping
    /// them would let a later rewind, once a ring cache has wrapped, restore
    /// ring KV from that continuation instead of the current one.
    fn rewind_kv_only(&mut self, pos: usize) {
        self.pos = pos;
        if pos == 0 {
            self.rope_delta = 0;
            self.multimodal_prefill_end = 0;
        }
        self.pending_block = None;
        self.checkpoints.retain(|c| c.pos <= pos);
        if let Some(sc) = &mut self.specache {
            sc.rewind(pos);
        }
    }

    /// Rewind to the highest valid state at or before `pos`, restoring a saved
    /// checkpoint when the model holds recurrent, QSA, or wrapped ring-KV state.
    pub fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        if pos > self.pos {
            return None;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            if pos > 0 && self.rope_delta != 0 && pos < self.multimodal_prefill_end {
                return None;
            }
            self.rewind_kv_only(pos);
            return Some(pos);
        }
        let idx = self.checkpoints.iter().rposition(|c| {
            c.pos <= pos
                && (c.pos == 0 || self.rope_delta == 0 || c.pos >= self.multimodal_prefill_end)
        })?;
        Some(self.restore_checkpoint(idx))
    }

    /// Move back to `pos`, keeping the KV rows before it; the rows after are
    /// overwritten as new positions arrive. Returns `true` for non-recurrent
    /// unwrapped caches or when an exact checkpoint exists at `pos`.
    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos {
            return false;
        }
        if pos > 0 && self.rope_delta != 0 && pos < self.multimodal_prefill_end {
            return false;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            self.rewind_kv_only(pos);
            return true;
        }
        if let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos) {
            self.restore_checkpoint(idx);
            if pos == 0 {
                self.rope_delta = 0;
                self.multimodal_prefill_end = 0;
            }
            return true;
        }
        false
    }

    /// Run `tokens` from the current position and return every position's
    /// logits, keeping what [`Self::commit_block`] needs to keep any prefix.
    /// `None` when the block does not fit in the context.
    pub fn forward_block(&mut self, tokens: &[i32]) -> Option<Result<Vec<Vec<f32>>, ForwardError>> {
        if self.latent_loop.is_some()
            || tokens.is_empty()
            || tokens.len() > self.max_context().saturating_sub(self.pos)
        {
            return None;
        }
        self.pending_block = None;
        // Moving the position back undoes KV writes, because later stores
        // overwrite them. It cannot undo a recurrent update or a ring row
        // overwritten inside the window, so those are copied first.
        let before = self.needs_checkpoint().then(|| self.snapshot());
        let start = self.pos;
        let rows = match self.forward_tokens(tokens) {
            Ok(rows) => rows,
            Err(err) => return Some(Err(err)),
        };
        self.pending_block = Some(PendingBlock {
            start,
            tokens: tokens.to_vec(),
            before,
        });
        Some(Ok(rows))
    }

    /// Keep the first `keep` tokens of the last [`Self::forward_block`], so
    /// the next token runs at the block start plus `keep`.
    ///
    /// With recurrent or ring state the snapshot is restored and the kept
    /// tokens run again, since the state after a prefix was never stored.
    pub fn commit_block(&mut self, keep: usize) -> Result<(), ForwardError> {
        let block = self
            .pending_block
            .take()
            .ok_or_else(|| ForwardError::Unsupported {
                tensor: "verify block".to_string(),
                message: "commit without a pending block".to_string(),
            })?;
        if keep > block.tokens.len() || self.pos != block.start + block.tokens.len() {
            return Err(ForwardError::Unsupported {
                tensor: "verify block".to_string(),
                message: format!(
                    "keep {keep} of a {}-token block at {}, model now at {}",
                    block.tokens.len(),
                    block.start,
                    self.pos
                ),
            });
        }
        if keep == block.tokens.len() {
            return Ok(());
        }
        match &block.before {
            None => self.pos = block.start + keep,
            Some(before) => {
                self.pos = restore_layers(&mut self.instance.layers, before);
                if let Some(lp) = &mut self.latent_loop {
                    lp.restore_gdp(&before.latent_loop_gdp);
                }
                if keep > 0 {
                    self.prefill(&block.tokens[..keep])?;
                }
            }
        }
        Ok(())
    }

    /// Run one autoregressive step and return the logits.
    ///
    /// The vector is an owned copy of the logits buffer; the `generate::Model`
    /// trait requires ownership, so this is the one allocation the token loop
    /// cannot avoid.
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
        self.run_token_inner::<dyn TraceSink>(
            tok,
            None,
            input,
            true,
            prefetch_engram,
            rope_delta,
            pos_3d,
        )
    }

    pub(crate) fn forward_token_no_logits_with_rope(
        &mut self,
        tok: i32,
        input: Option<&[f32]>,
        prefetch_engram: bool,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
    ) -> Result<(), ForwardError> {
        self.run_token_inner::<dyn TraceSink>(
            tok,
            None,
            input,
            false,
            prefetch_engram,
            rope_delta,
            pos_3d,
        )?;
        Ok(())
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

    /// The token loop with the output head. `trace` is `None` for the plain
    /// path and `input` replaces the position's input row when it is `Some`.
    fn run_token<T: TraceSink + ?Sized>(
        &mut self,
        tok: i32,
        trace: Option<&mut T>,
        input: Option<&[f32]>,
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token_inner(tok, trace, input, true, true, self.rope_delta, None)
    }

    /// The token loop. `trace` is the only capture switch: `None` costs one
    /// test per capture site and no other work. `want_logits` false skips the
    /// output norm and the vocabulary projection and returns an empty vector.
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
    ) -> Result<Vec<f32>, ForwardError> {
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

        let _token = profile::scope(Phase::Token);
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

        if !want_logits {
            self.pos += 1;
            return Ok(Vec::new());
        }
        self.output_head()?;
        self.pos += 1;
        let logits = {
            let _clone = profile::scope(Phase::LogitsClone);
            self.scratch.logits.clone()
        };
        Ok(logits)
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

    fn output_head(&mut self) -> Result<(), ForwardError> {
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
    fn decoder_layer<T: TraceSink + ?Sized>(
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

impl crate::generate::Model for Model {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        self.run_token::<dyn TraceSink>(id, None, None)
            .map_err(|err| err.to_string())
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        Model::prefill(self, ids).map_err(|err| err.to_string())
    }

    fn prefill_embeds(
        &mut self,
        ids: &[i32],
        embeds: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, String> {
        Model::prefill_embeds(self, ids, embeds).map_err(|err| err.to_string())
    }

    fn prefill_multimodal(
        &mut self,
        prompt: &crate::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, String> {
        Model::prefill_multimodal(self, prompt).map_err(|err| err.to_string())
    }

    fn reset(&mut self) {
        Model::reset(self);
    }

    fn rewind(&mut self, pos: usize) -> bool {
        Model::rewind(self, pos)
    }

    fn forward_block(&mut self, ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        Model::forward_block(self, ids).map(|res| res.map_err(|err| err.to_string()))
    }

    fn commit_block(&mut self, keep: usize) -> Result<(), String> {
        Model::commit_block(self, keep).map_err(|err| err.to_string())
    }

    fn needs_checkpoint(&self) -> bool {
        Model::needs_checkpoint(self)
    }

    fn checkpoint(&mut self) {
        Model::checkpoint(self);
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        Model::rewind_to(self, pos)
    }

    fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> bool {
        Model::excise_kv(self, cut_start, cut_end).is_ok()
    }

    fn forward_slots(
        &mut self,
        ids: &[i32],
        mask: &crate::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<crate::d1::SlotReadout, String> {
        crate::prefill::forward_slots(self, ids, mask, code_slots, pointer_slots, state_width)
            .map_err(|err| err.to_string())
    }

    fn prefetch_tokens(&mut self, ids: &[i32]) {
        if self.config.engram_prefetch && self.dims.streams.ngram_embed > 0 && !ids.is_empty() {
            streams::prefetch_engram_rows_with_buf(&self.instance, ids, &mut self.scratch.streams);
        }
    }
}

/// The hidden-tap closure as a [`TraceSink`], so the token loop takes one sink
/// and the closure API keeps working without a second capture mechanism.
struct HiddenTapSink<'a>(&'a mut dyn FnMut(i32, &[f32]));

impl TraceSink for HiddenTapSink<'_> {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        (self.0)(layer, values)
    }
}

pub(crate) fn scale_embeddings(slice: &mut [f32], config: &ForwardConfig, mu_p_scale: f32) {
    let scale = config.embedding_multiplier;
    if scale != 0.0 && scale != 1.0 {
        for v in slice.iter_mut() {
            *v *= scale;
        }
    }
    if mu_p_scale != 1.0 {
        for v in slice.iter_mut() {
            *v *= mu_p_scale;
        }
    }
}

pub(crate) fn finish_logits(config: &ForwardConfig, logits: &mut [f32]) {
    let scale = config.lm_head_multiplier;
    if scale != 0.0 && scale != 1.0 {
        for v in logits.iter_mut() {
            *v *= scale;
        }
    }
    let softcap = config.final_logit_softcap;
    if softcap > 0.0 {
        for v in logits.iter_mut() {
            *v = fast_softcap(*v, softcap);
        }
    }
}

/// Round `f32` to BF16 using round-to-nearest-even on the high 16 bits.
pub(crate) fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let bias = 0x7FFF + lsb;
    f32::from_bits(bits.wrapping_add(bias) & 0xFFFF_0000)
}

pub(crate) fn round_bf16_in_place(values: &mut [f32]) {
    for value in values.iter_mut() {
        *value = round_bf16(*value);
    }
}

pub(crate) fn residual_scale(config: &ForwardConfig) -> f32 {
    if config.residual_scale == 0.0 {
        1.0
    } else {
        config.residual_scale
    }
}

#[derive(Clone, Copy)]
enum ResidualTarget {
    Attn,
    Ffn,
}

#[allow(clippy::too_many_arguments)]
fn apply_post_residual(
    scratch: &mut Scratch,
    target: ResidualTarget,
    post_norm: Option<&[f32]>,
    hidden: usize,
    eps: f32,
    scale: f32,
    round_bf16: bool,
    mut trace_out: impl FnMut(&[f32]),
) {
    match (target, post_norm) {
        (ResidualTarget::Attn, Some(weight)) => {
            rms_norm(
                &mut scratch.norm2[..hidden],
                &scratch.attn_proj[..hidden],
                weight,
                eps,
            );
            trace_out(&scratch.norm2[..hidden]);
            add_residual(&mut scratch.x, &scratch.norm2, hidden, scale);
        }
        (ResidualTarget::Attn, None) => {
            trace_out(&scratch.attn_proj[..hidden]);
            add_residual(&mut scratch.x, &scratch.attn_proj, hidden, scale);
        }
        (ResidualTarget::Ffn, Some(weight)) => {
            rms_norm(
                &mut scratch.norm[..hidden],
                &scratch.norm2[..hidden],
                weight,
                eps,
            );
            if round_bf16 {
                round_bf16_in_place(&mut scratch.norm[..hidden]);
            }
            trace_out(&scratch.norm[..hidden]);
            add_residual(&mut scratch.x, &scratch.norm, hidden, scale);
        }
        (ResidualTarget::Ffn, None) => {
            trace_out(&scratch.norm2[..hidden]);
            add_residual(&mut scratch.x, &scratch.norm2, hidden, scale);
        }
    }
    if round_bf16 {
        round_bf16_in_place(&mut scratch.x[..hidden]);
    }
}

/// `x / (1 + exp(-x))` in f64.
fn exact_silu_f64(x: f32) -> f32 {
    x / (1.0 + (-(x as f64)).exp()) as f32
}

/// GELU tanh approximation with f32 inner term and f64 `tanh`.
fn exact_gelu_tanh_f64(x: f32) -> f32 {
    #[allow(clippy::excessive_precision)]
    const SQRT_2_OVER_PI: f32 = 0.797_884_560_802_865_4;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715_f32 * x * x * x);
    0.5 * x * (1.0 + (inner as f64).tanh() as f32)
}

/// Scale the branch output first when requested, then add to `dst`.
pub(crate) fn add_residual(dst: &mut [f32], src: &[f32], hidden: usize, scale: f32) {
    if scale == 1.0 {
        add(&mut dst[..hidden], &src[..hidden]);
        return;
    }
    for i in 0..hidden {
        dst[i] += src[i] * scale;
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

fn validate(instance: &Instance) -> Result<Dims, ForwardError> {
    let cfg = &instance.config;
    let hidden = cfg.embedding_length;
    let vocab = cfg.vocab_size;
    if hidden == 0 || vocab == 0 {
        return Err(shape_error(
            "config",
            "hidden size and vocab size must be positive",
        ));
    }
    if instance.head_count == 0 || instance.head_dim == 0 {
        return Err(shape_error(
            "config",
            "head count and head dim must be positive",
        ));
    }
    if instance.max_context == 0 {
        return Err(shape_error("config", "max context must be positive"));
    }
    if instance.layers.is_empty() {
        return Err(shape_error("config", "model has no decoder layers"));
    }

    check_embedding(&instance.embeddings, vocab, hidden)?;
    if let Some(output_norm) = instance.head_input.norm()
        && output_norm.values.len() != hidden
    {
        return Err(shape_error(
            &output_norm.name,
            format!(
                "output norm has {} values, hidden is {hidden}",
                output_norm.values.len()
            ),
        ));
    }
    check_mat(&instance.output, vocab, hidden, "output projection")?;

    let mut max_ffn = 0usize;
    let mut max_head_dim = 0usize;
    let mut quant_blocks = 0usize;
    let mut delta_conv = 0usize;
    let mut delta_value = 0usize;
    let mut delta_head = 0usize;
    let mut mamba = MambaDims::default();
    let mut zaya = ZayaDims::default();
    let mut gdp_dims = GdpDims::default();
    let has_latent_loop = instance.config.latent_loop.is_some();

    if let Some(affine) = &instance.input_affine {
        check_vec(&affine.scale, hidden, "input_hidden_states_scale")?;
        check_vec(&affine.bias, hidden, "input_hidden_states_bias")?;
    }
    if let Some(lp_cfg) = &instance.config.latent_loop {
        let lp = instance
            .latent_loop
            .as_ref()
            .ok_or_else(|| shape_error("latent_loop", "missing model-level latent-loop weights"))?;
        let lc_dim = lp_cfg.cond_hidden_size;
        if lc_dim == 0 || !lc_dim.is_multiple_of(2) || lp_cfg.max_loops == 0 {
            return Err(shape_error(
                "latent_loop",
                "invalid latent-loop conditioning dimensions",
            ));
        }
        let split_sum = lp_cfg.n_input_layers + lp_cfg.n_recurrent_layers + lp_cfg.n_output_layers;
        if split_sum != instance.layers.len() {
            return Err(shape_error(
                "latent_loop",
                format!(
                    "stage split {split_sum} != layer count {}",
                    instance.layers.len()
                ),
            ));
        }
        check_linear_bias(
            &lp.conditioner.mlp_0,
            lc_dim,
            2 * lc_dim,
            "loop conditioner mlp_0",
            &mut quant_blocks,
        )?;
        check_linear_bias(
            &lp.conditioner.mlp_2,
            lc_dim,
            lc_dim,
            "loop conditioner mlp_2",
            &mut quant_blocks,
        )?;
        check_vec(&lp.seam.entry_norm, hidden, "loop seam entry_norm")?;
        check_linear_bias(
            &lp.seam.entry_gamma,
            hidden,
            lc_dim,
            "loop seam entry_gamma",
            &mut quant_blocks,
        )?;
        check_linear_bias(
            &lp.seam.entry_beta,
            hidden,
            lc_dim,
            "loop seam entry_beta",
            &mut quant_blocks,
        )?;
        if let Some(mix) = &lp.seam.input_mix {
            check_linear_bias(
                mix,
                hidden,
                lc_dim,
                "loop seam input_mix",
                &mut quant_blocks,
            )?;
        }
        check_linear_bias(
            &lp.seam.exit_gate,
            hidden,
            lc_dim,
            "loop seam exit_gate",
            &mut quant_blocks,
        )?;
        check_linear_bias(
            &lp.state_update.proj,
            hidden,
            hidden,
            "loop state_update proj",
            &mut quant_blocks,
        )?;
        check_vec(
            &lp.state_update.base_alpha_raw,
            hidden,
            "loop state_update base_alpha_raw",
        )?;
    }

    for (index, layer) in instance.layers.iter().enumerate() {
        let label = |what: &str| format!("layer {index} {what}");
        if layer.mamba.is_some() && layer.is_recurrent {
            return Err(shape_error(
                &label("mamba"),
                "Mamba block on a recurrent layer",
            ));
        }
        if layer.parallel_moe.is_some() {
            return Err(unsupported(
                &label("layer"),
                "gemma4 MoE block is not used by the text models in this unit",
            ));
        }
        if !layer.layer_scale.is_finite() {
            return Err(shape_error(&label("layer"), "layer_scale is not finite"));
        }
        if let Some(ple) = &layer.per_layer_input {
            let hidden_per_layer = instance
                .per_layer_inputs
                .as_ref()
                .map_or(0, |model| model.hidden_size);
            if hidden_per_layer == 0 {
                return Err(shape_error(
                    &label("per-layer input"),
                    "PLE layer without an instance per-layer input model",
                ));
            }
            check_mat(
                &ple.input_gate,
                hidden_per_layer,
                hidden,
                &label("per_layer_input_gate"),
            )?;
            check_mat(
                &ple.projection,
                hidden,
                hidden_per_layer,
                &label("per_layer_projection"),
            )?;
            check_vec(&ple.post_norm, hidden, "post per-layer input norm")?;
            for weight in [&ple.input_gate, &ple.projection] {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
        }
        let head_dim = layer.head_dim;
        if head_dim == 0 {
            return Err(shape_error(&label("layer"), "head_dim is zero"));
        }
        if let Some(indexer) = &layer.qsa_indexer {
            // The selection gathers from the layer's own cache.
            if layer.shared_kv_source.is_some() || layer.delta_net.is_some() || layer.is_recurrent {
                return Err(shape_error(
                    &label("qsa indexer"),
                    "an indexer needs an attention layer with its own KV cache",
                ));
            }
            check_mat(
                &indexer.qk_proj,
                (indexer.heads + 1) * indexer.head_dim,
                hidden,
                &label("qsa indexer"),
            )?;
            quant_blocks = quant_blocks.max(quant_blocks_of(&indexer.qk_proj)?);
        }
        max_head_dim = max_head_dim.max(head_dim);

        if let Some((attn_norm, ffn_norm)) = layer.single_norms() {
            check_vec(attn_norm, hidden, &label("attn norm"))?;
            if !layer.single_sublayer {
                check_vec(ffn_norm, hidden, &label("ffn norm"))?;
            }
        }
        if let Some(lc) = &layer.loop_conditioning {
            let lc_dim = instance
                .config
                .latent_loop
                .as_ref()
                .map_or(lc.gamma_head.weight.cols(), |c| c.cond_hidden_size);
            check_linear_bias(
                &lc.gamma_head,
                hidden,
                lc_dim,
                &label("loop gamma_head"),
                &mut quant_blocks,
            )?;
            check_linear_bias(
                &lc.beta_head,
                hidden,
                lc_dim,
                &label("loop beta_head"),
                &mut quant_blocks,
            )?;
            check_linear_bias(
                &lc.gate_head,
                hidden,
                lc_dim,
                &label("loop gate_head"),
                &mut quant_blocks,
            )?;
            if lc.rank > 0 {
                check_mat(&lc.down_proj, lc.rank, hidden, &label("loop down_proj"))?;
                check_mat(&lc.up_proj, hidden, lc.rank, &label("loop up_proj"))?;
                quant_blocks = quant_blocks
                    .max(quant_blocks_of(&lc.down_proj)?)
                    .max(quant_blocks_of(&lc.up_proj)?);
                check_linear_bias(
                    &lc.adapter_gate,
                    lc.rank,
                    lc_dim,
                    &label("loop adapter_gate"),
                    &mut quant_blocks,
                )?;
            }
        }
        for norm in [&layer.post_attn_norm, &layer.post_ffn_norm]
            .into_iter()
            .flatten()
        {
            check_vec(norm, hidden, "post norm")?;
        }

        if let Some(block) = &layer.moe {
            quant_blocks = quant_blocks.max(moe_quant_scratch(block)?.1);
        }
        // A layer has a dense SwiGLU FFN, a routed block, or both.
        match (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down) {
            (Some(up), Some(gate), Some(down)) => {
                let ffn_len = up.rows();
                if ffn_len == 0 {
                    return Err(shape_error(up.name(), "zero FFN width"));
                }
                check_mat(up, ffn_len, hidden, &label("ffn_up"))?;
                check_mat(gate, ffn_len, hidden, &label("ffn_gate"))?;
                check_mat(down, hidden, ffn_len, &label("ffn_down"))?;
                max_ffn = max_ffn.max(ffn_len);
                for weight in [up, gate, down] {
                    quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
                }
            }
            (Some(up), None, Some(down))
                if layer.ffn_activation.eq_ignore_ascii_case("relu2") || layer.single_sublayer =>
            {
                let ffn_len = up.rows();
                if ffn_len == 0 {
                    return Err(shape_error(up.name(), "zero FFN width"));
                }
                check_mat(up, ffn_len, hidden, &label("ffn_up"))?;
                check_mat(down, hidden, ffn_len, &label("ffn_down"))?;
                max_ffn = max_ffn.max(ffn_len);
                for weight in [up, down] {
                    quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
                }
            }
            (None, None, None)
                if layer.moe.is_some() || layer.zaya_moe.is_some() || layer.single_sublayer =>
            {
                // A model routed on every layer still sizes the FFN scratch.
                if let Some(block) = &layer.moe {
                    max_ffn = max_ffn.max(moe_scratch_widths(block).0);
                }
                if let Some(zmoe) = &layer.zaya_moe {
                    max_ffn = max_ffn.max(zmoe.experts.intermediate);
                }
            }
            _ => {
                return Err(shape_error(
                    &label("ffn"),
                    "dense FFN weights are incomplete",
                ));
            }
        }

        if let Some(gdp) = &layer.gdp {
            let h_k = gdp.num_key_heads;
            let h_v = gdp.num_value_heads;
            let d_k = gdp.head_key_dim;
            let d_v = gdp.head_value_dim;
            let m = gdp.num_householder;
            if h_k == 0 || h_v == 0 || d_k == 0 || d_v == 0 || m == 0 || !h_v.is_multiple_of(h_k) {
                return Err(shape_error(&label("gdp"), "invalid GDP head shape"));
            }
            let q_dim = gdp.q_dim();
            let k_dim = gdp.k_dim();
            let v_dim = gdp.v_dim();
            let v_proj_dim = gdp.v_proj_dim();
            let b_dim = gdp.b_dim();
            let conv_dim = gdp.conv_dim();
            check_mat(&gdp.q_proj, q_dim, hidden, &label("gdp q_proj"))?;
            check_mat(&gdp.k_proj, k_dim, hidden, &label("gdp k_proj"))?;
            check_mat(&gdp.v_proj, v_proj_dim, hidden, &label("gdp v_proj"))?;
            check_mat(&gdp.z_proj, v_dim, hidden, &label("gdp z_proj"))?;
            check_mat(&gdp.a_proj, h_v, hidden, &label("gdp a_proj"))?;
            check_mat(&gdp.b_proj, b_dim, hidden, &label("gdp b_proj"))?;
            check_mat(&gdp.out_proj, hidden, v_dim, &label("gdp out_proj"))?;
            if gdp.conv.rows != conv_dim || gdp.conv.cols == 0 {
                return Err(shape_error(
                    &gdp.conv.name,
                    format!(
                        "conv is [{} {}], want [{conv_dim}, kernel]",
                        gdp.conv.rows, gdp.conv.cols
                    ),
                ));
            }
            check_vec(&gdp.norm, v_dim, &label("gdp norm"))?;
            check_vec(&gdp.a_log, h_v, &label("gdp a_log"))?;
            check_vec(&gdp.dt_bias, h_v, &label("gdp dt_bias"))?;
            if !has_latent_loop {
                let conv_want = (gdp.conv.cols - 1)
                    .checked_mul(conv_dim)
                    .ok_or_else(|| shape_error(&gdp.conv.name, "conv state size overflow"))?;
                if gdp.conv_state.len() != conv_want {
                    return Err(shape_error(
                        &label("gdp"),
                        format!(
                            "conv state has {} values, want {conv_want}",
                            gdp.conv_state.len()
                        ),
                    ));
                }
                let state_want = h_v
                    .checked_mul(d_k)
                    .and_then(|n| n.checked_mul(d_v))
                    .ok_or_else(|| shape_error(&label("gdp"), "state size overflow"))?;
                if gdp.recurrent_state.len() != state_want {
                    return Err(shape_error(
                        &label("gdp"),
                        format!(
                            "recurrent state has {} values, want {state_want}",
                            gdp.recurrent_state.len()
                        ),
                    ));
                }
            }
            for weight in [
                &gdp.q_proj,
                &gdp.k_proj,
                &gdp.v_proj,
                &gdp.z_proj,
                &gdp.a_proj,
                &gdp.b_proj,
                &gdp.out_proj,
            ] {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
            gdp_dims.conv_dim = gdp_dims.conv_dim.max(conv_dim);
            gdp_dims.v_dim = gdp_dims.v_dim.max(v_dim);
            gdp_dims.v_heads = gdp_dims.v_heads.max(h_v);
            gdp_dims.b_dim = gdp_dims.b_dim.max(b_dim);
            continue;
        }
        if layer.single_sublayer && layer.wq.is_none() {
            continue;
        }

        if let Some(delta) = &layer.delta_net {
            if !layer.is_recurrent {
                return Err(shape_error(
                    &label("delta"),
                    "delta block on a non-recurrent layer",
                ));
            }
            if layer.short_conv.is_some() {
                return Err(shape_error(
                    &label("delta"),
                    "delta and short-conv blocks are both present",
                ));
            }
            if layer.head_kv != 0 {
                return Err(shape_error(
                    &label("delta"),
                    format!("head_kv {} on a delta layer", layer.head_kv),
                ));
            }
            let key_heads = delta.num_key_heads;
            let value_heads = delta.num_value_heads;
            let head_key = delta.head_key_dim;
            let head_value = delta.head_value_dim;
            if key_heads == 0
                || value_heads == 0
                || head_key == 0
                || head_value == 0
                || !value_heads.is_multiple_of(key_heads)
            {
                return Err(shape_error(&label("delta"), "invalid DeltaNet head shape"));
            }
            let key_dim = delta.key_dim;
            let value_dim = delta.value_dim;
            let conv_dim = 2 * key_dim + value_dim;
            if key_dim != key_heads * head_key || value_dim != value_heads * head_value {
                return Err(shape_error(
                    &label("delta"),
                    "DeltaNet key/value width does not match its heads",
                ));
            }
            check_mat(&delta.qkv_proj, conv_dim, hidden, &label("delta qkv_proj"))?;
            check_mat(&delta.a_proj, value_heads, hidden, &label("delta a_proj"))?;
            check_mat(&delta.b_proj, value_heads, hidden, &label("delta b_proj"))?;
            check_mat(&delta.z_proj, value_dim, hidden, &label("delta z_proj"))?;
            check_mat(&delta.out_proj, hidden, value_dim, &label("delta out_proj"))?;
            if delta.conv.rows != conv_dim || delta.conv.cols == 0 {
                return Err(shape_error(
                    &delta.conv.name,
                    format!(
                        "conv is [{} {}], want [{conv_dim}, kernel]",
                        delta.conv.rows, delta.conv.cols
                    ),
                ));
            }
            check_vec(&delta.norm, head_value, &label("delta norm"))?;
            check_vec(&delta.a_log, value_heads, &label("delta a_log"))?;
            check_vec(&delta.dt_bias, value_heads, &label("delta dt_bias"))?;
            let conv_state_want = (delta.conv.cols - 1)
                .checked_mul(conv_dim)
                .ok_or_else(|| shape_error(&delta.conv.name, "conv state size overflow"))?;
            if delta.conv_state.len() != conv_state_want {
                return Err(shape_error(
                    &label("delta"),
                    format!(
                        "conv state has {} values, want {conv_state_want}",
                        delta.conv_state.len()
                    ),
                ));
            }
            let state_want = value_heads
                .checked_mul(head_key)
                .and_then(|n| n.checked_mul(head_value))
                .ok_or_else(|| shape_error(&label("delta"), "state size overflow"))?;
            if delta.recurrent_state.len() != state_want {
                return Err(shape_error(
                    &label("delta"),
                    format!(
                        "recurrent state has {} values, want {state_want}",
                        delta.recurrent_state.len()
                    ),
                ));
            }
            for weight in [
                &delta.qkv_proj,
                &delta.a_proj,
                &delta.b_proj,
                &delta.z_proj,
                &delta.out_proj,
            ] {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
            delta_conv = delta_conv.max(conv_dim);
            delta_value = delta_value.max(value_dim);
            delta_head = delta_head.max(value_heads).max(head_value);
            continue;
        }

        if layer.is_recurrent {
            if layer.head_kv != 0 {
                return Err(shape_error(
                    &label("recurrent"),
                    format!("head_kv {} on a recurrent layer", layer.head_kv),
                ));
            }
            let Some(short_conv) = &layer.short_conv else {
                return Err(shape_error(
                    &label("recurrent"),
                    "recurrent layer has no short-conv weights",
                ));
            };
            if short_conv.kernel.cols == 0 {
                return Err(shape_error(
                    &short_conv.kernel.name,
                    "short-conv kernel length is zero",
                ));
            }
            if short_conv.kernel.rows != hidden {
                return Err(shape_error(
                    &short_conv.kernel.name,
                    format!(
                        "short-conv kernel has {} channels, hidden is {hidden}",
                        short_conv.kernel.rows
                    ),
                ));
            }
            let state_want = (short_conv.kernel.cols - 1)
                .checked_mul(hidden)
                .ok_or_else(|| shape_error(&short_conv.kernel.name, "state size overflow"))?;
            if short_conv.state.len() != state_want {
                return Err(shape_error(
                    &short_conv.kernel.name,
                    format!(
                        "short-conv state has {} values, want {state_want}",
                        short_conv.state.len()
                    ),
                ));
            }
            let in_rows = hidden
                .checked_mul(3)
                .ok_or_else(|| shape_error(&label("shortconv in_proj"), "3 * hidden overflow"))?;
            check_mat(
                &short_conv.in_proj,
                in_rows,
                hidden,
                &label("shortconv in_proj"),
            )?;
            check_mat(
                &short_conv.out_proj,
                hidden,
                hidden,
                &label("shortconv out_proj"),
            )?;
            for weight in [Some(&short_conv.in_proj), Some(&short_conv.out_proj)]
                .into_iter()
                .flatten()
            {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
            continue;
        }

        if layer.short_conv.is_some() {
            return Err(shape_error(
                &label("layer"),
                "attention layer also carries short-conv weights",
            ));
        }
        if layer.head_kv == 0 {
            return Err(shape_error(
                &label("attention"),
                "attention layer has zero KV heads",
            ));
        }
        let q_dim = instance.head_count * head_dim;
        let kv_stride = layer.head_kv * head_dim;

        if !has_latent_loop {
            if layer.attn_cache.kv_stride() != kv_stride {
                return Err(shape_error(
                    &label("attention cache"),
                    format!(
                        "cache stride {} differs from kv heads {} * head_dim {head_dim}",
                        layer.attn_cache.kv_stride(),
                        layer.head_kv
                    ),
                ));
            }
            if layer.attn_cache.cache_len() == 0 {
                return Err(shape_error(
                    &label("attention cache"),
                    "cache length is zero",
                ));
            }
        }
        if let Some(source) = layer.shared_kv_source
            && source >= instance.layers.len()
        {
            return Err(shape_error(
                &label("shared KV"),
                format!("source layer {source} is out of range"),
            ));
        }
        if let Some(freq) = &layer.rope_inv_freq
            && (freq.len() * 2 > head_dim || !head_dim.is_multiple_of(2))
        {
            return Err(shape_error(
                &label("rope"),
                format!(
                    "rotary half {} needs an even head_dim at least {}",
                    freq.len(),
                    freq.len() * 2
                ),
            ));
        }
        if !layer.no_rope && !head_dim.is_multiple_of(2) {
            return Err(shape_error(
                &label("rope"),
                format!("head_dim {head_dim} is odd"),
            ));
        }

        let wq = layer
            .wq
            .as_ref()
            .ok_or_else(|| shape_error(&label("q_proj"), "missing attention weights"))?;
        let wk = layer
            .wk
            .as_ref()
            .ok_or_else(|| shape_error(&label("k_proj"), "missing attention weights"))?;
        let wo = layer
            .wo
            .as_ref()
            .ok_or_else(|| shape_error(&label("o_proj"), "missing attention weights"))?;
        let want_q_rows = if layer.fused_q_gate { 2 * q_dim } else { q_dim };
        check_mat(wq, want_q_rows, hidden, &label("q_proj"))?;
        if layer.fused_q_gate && layer.attn_gate.is_some() {
            return Err(shape_error(
                &label("attn gate"),
                "fused q+gate and a standalone gate are both present",
            ));
        }
        check_mat(wk, kv_stride, hidden, &label("k_proj"))?;
        if let Some(wv) = &layer.wv {
            check_mat(wv, kv_stride, hidden, &label("v_proj"))?;
        } else if !layer.value_from_key && layer.cca.is_none() {
            return Err(shape_error(
                &label("v_proj"),
                "missing without value_from_key or CCA",
            ));
        }
        check_mat(wo, hidden, q_dim, &label("o_proj"))?;

        for (bias, want) in [
            (layer.wq_bias.as_ref(), q_dim),
            (layer.wk_bias.as_ref(), kv_stride),
            (layer.wv_bias.as_ref(), kv_stride),
        ] {
            if let Some(bias) = bias {
                check_vec(bias, want, "attention bias")?;
            }
        }

        for norm in [&layer.attn_q_norm, &layer.attn_k_norm]
            .into_iter()
            .flatten()
        {
            check_vec(norm, head_dim, "head norm")?;
        }

        if let Some(gate) = &layer.attn_gate
            && ((gate.rows() != q_dim && gate.rows() != instance.head_count)
                || gate.cols() != hidden)
        {
            return Err(shape_error(
                gate.name(),
                format!(
                    "gate shape [{} {}] is neither [{q_dim} {hidden}] nor [{} {hidden}]",
                    gate.rows(),
                    gate.cols(),
                    instance.head_count
                ),
            ));
        }

        for weight in [
            Some(wq),
            Some(wk),
            layer.wv.as_ref(),
            Some(wo),
            layer.attn_gate.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
        }

        if let Some(ml) = &layer.mamba {
            let mlabel = |what: &str| format!("layer {index} mamba {what}");
            let inner = ml.inner;
            let head_count = ml.head_count;
            let mamba_head_dim = ml.head_dim;
            let d_state = ml.d_state;
            let groups = ml.groups;
            let conv_channels = ml.conv_channels;
            if inner == 0 || head_count == 0 || mamba_head_dim == 0 || d_state == 0 || groups == 0 {
                return Err(shape_error(&mlabel("block"), "zero Mamba dimension"));
            }
            if inner != head_count * mamba_head_dim {
                return Err(shape_error(
                    &mlabel("block"),
                    "inner width does not match heads * head_dim",
                ));
            }
            if !head_count.is_multiple_of(groups) || ml.group_size != head_count / groups {
                return Err(shape_error(
                    &mlabel("block"),
                    "group size does not match heads and groups",
                ));
            }
            let groups_dstate = groups
                .checked_mul(d_state)
                .ok_or_else(|| shape_error(&mlabel("block"), "group state size overflow"))?;
            if conv_channels != inner + 2 * groups_dstate {
                return Err(shape_error(
                    &ml.conv.name,
                    format!(
                        "conv channels {conv_channels} do not match inner={inner} groups={groups} d_state={d_state}"
                    ),
                ));
            }
            if ml.conv.rows != conv_channels
                || ml.conv.cols != ml.conv_kernel
                || ml.conv_kernel == 0
            {
                return Err(shape_error(
                    &ml.conv.name,
                    format!(
                        "conv is [{} {}], want [{conv_channels}, {}]",
                        ml.conv.rows, ml.conv.cols, ml.conv_kernel
                    ),
                ));
            }
            let d_in_proj = inner
                .checked_mul(2)
                .and_then(|v| v.checked_add(2 * groups_dstate))
                .and_then(|v| v.checked_add(head_count))
                .ok_or_else(|| shape_error(&mlabel("block"), "in-projection size overflow"))?;
            check_mat(&ml.in_proj, d_in_proj, hidden, &mlabel("in_proj"))?;
            check_mat(&ml.out_proj, hidden, inner, &mlabel("out_proj"))?;
            if let Some(bias) = &ml.conv_bias {
                check_vec(bias, conv_channels, &mlabel("conv bias"))?;
            }
            check_vec(&ml.a_log, head_count, &mlabel("a_log"))?;
            check_vec(&ml.d, head_count, &mlabel("D"))?;
            check_vec(&ml.dt_bias, head_count, &mlabel("dt_bias"))?;
            if let Some(norm) = &ml.norm {
                check_vec(norm, inner, &mlabel("norm"))?;
            }
            let want_conv_state = (ml.conv_kernel - 1)
                .checked_mul(conv_channels)
                .ok_or_else(|| shape_error(&mlabel("block"), "conv state size overflow"))?;
            if ml.conv_state.len() != want_conv_state {
                return Err(shape_error(
                    &mlabel("block"),
                    format!(
                        "conv state has {} values, want {want_conv_state}",
                        ml.conv_state.len()
                    ),
                ));
            }
            let want_ssm_state = head_count
                .checked_mul(mamba_head_dim)
                .and_then(|n| n.checked_mul(d_state))
                .ok_or_else(|| shape_error(&mlabel("block"), "ssm state size overflow"))?;
            if ml.ssm_state.len() != want_ssm_state {
                return Err(shape_error(
                    &mlabel("block"),
                    format!(
                        "ssm state has {} values, want {want_ssm_state}",
                        ml.ssm_state.len()
                    ),
                ));
            }
            for weight in [&ml.in_proj, &ml.out_proj] {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
            mamba.proj = mamba.proj.max(d_in_proj);
            mamba.inner = mamba.inner.max(inner);
            mamba.conv_channels = mamba.conv_channels.max(conv_channels);
            mamba.groups_dstate = mamba.groups_dstate.max(groups_dstate);
            mamba.heads = mamba.heads.max(head_count);
        }

        if let Some(cca) = &layer.cca {
            let qk_dim = q_dim + kv_stride;
            let delayed_v_dim = kv_stride / 2;
            if cca.qk_dim != qk_dim
                || cca.delayed_v_dim != delayed_v_dim
                || !kv_stride.is_multiple_of(2)
                || cca.cca_time0 == 0
                || cca.cca_time1 == 0
            {
                return Err(shape_error(&label("cca"), "CCA geometry mismatch"));
            }
            check_mat(
                &cca.v_proj_current,
                delayed_v_dim,
                hidden,
                &label("v_proj_current"),
            )?;
            check_mat(
                &cca.v_proj_delayed,
                delayed_v_dim,
                hidden,
                &label("v_proj_delayed"),
            )?;
            check_vec(
                &cca.conv_qk_depthwise_bias,
                qk_dim,
                &label("conv_qk_depthwise.bias"),
            )?;
            check_vec(
                &cca.conv_qk_grouped_bias,
                qk_dim,
                &label("conv_qk_grouped.bias"),
            )?;
            check_vec(&cca.qk_norm_temp, layer.head_kv, &label("qk_norm.temp"))?;
            for weight in [&cca.v_proj_current, &cca.v_proj_delayed] {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
            zaya.qk_dim = zaya.qk_dim.max(qk_dim);
            zaya.conv_mid = zaya.conv_mid.max(cca.cca_time1 * qk_dim);
            zaya.delayed_v_dim = zaya.delayed_v_dim.max(delayed_v_dim);
        }
        for rs in [
            layer.post_attn_residual_scale.as_ref(),
            layer.post_mlp_residual_scale.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            check_vec(&rs.hidden.scale, hidden, &label("residual hidden_scale"))?;
            check_vec(&rs.hidden.bias, hidden, &label("residual hidden_bias"))?;
            check_vec(&rs.residual.scale, hidden, &label("residual scale"))?;
            check_vec(&rs.residual.bias, hidden, &label("residual bias"))?;
        }
        if let Some(zmoe) = &layer.zaya_moe {
            let r = &zmoe.router;
            let rh = r.router_hidden;
            let classes = zmoe.experts.experts + 1;
            check_mat(&r.down_proj, rh, hidden, &label("router.down_proj"))?;
            check_vec(&r.down_bias, rh, &label("router.down_proj.bias"))?;
            if let Some(scale) = &r.states_scale {
                check_vec(scale, rh, &label("router_states_scale"))?;
            }
            check_vec(&r.mlp_norm, rh, &label("router_mlp.norm"))?;
            check_mat(&r.fc1, rh, rh, &label("router_mlp.fc1"))?;
            check_vec(&r.fc1_bias, rh, &label("router_mlp.fc1.bias"))?;
            check_mat(&r.fc2, rh, rh, &label("router_mlp.fc2"))?;
            check_vec(&r.fc2_bias, rh, &label("router_mlp.fc2.bias"))?;
            check_mat(&r.out_proj, classes, rh, &label("router_mlp.out_proj"))?;
            check_vec(&r.balancing_biases, classes, &label("balancing_biases"))?;
            for weight in [&r.down_proj, &r.fc1, &r.fc2, &r.out_proj] {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
            quant_blocks = quant_blocks
                .max(stacked_quant_blocks(&zmoe.experts.gate_up)?)
                .max(stacked_quant_blocks(&zmoe.experts.down)?);
            zaya.router_hidden = zaya.router_hidden.max(rh);
            zaya.router_classes = zaya.router_classes.max(classes);
            zaya.expert_gate_up = zaya.expert_gate_up.max(2 * zmoe.experts.intermediate);
        }
    }
    let per_layer_total = match &instance.per_layer_inputs {
        Some(model) => {
            let total = model.total_size();
            if model.layer_count != instance.layers.len() || model.hidden_size == 0 {
                return Err(shape_error(
                    model.embeddings.name(),
                    "per-layer input model does not cover the decoder layers",
                ));
            }
            check_embedding(&model.embeddings, vocab, total)?;
            check_mat(
                &model.projection,
                total,
                hidden,
                "per-layer model projection",
            )?;
            check_vec(
                &model.projection_norm,
                model.hidden_size,
                "per-layer projection norm",
            )?;
            for weight in [&model.embeddings, &model.projection] {
                quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
            }
            total
        }
        None => 0,
    };
    quant_blocks = quant_blocks.max(quant_blocks_of(&instance.output)?);
    let streams = streams::validate_streams(instance, hidden, &mut quant_blocks)?;

    let max_q_dim = instance.head_count * max_head_dim;
    let max_kv_stride = instance
        .layers
        .iter()
        .map(|layer| layer.head_kv * layer.head_dim)
        .max()
        .unwrap_or(0);
    if (max_ffn == 0 && gdp_dims.conv_dim == 0)
        || (max_q_dim == 0 && gdp_dims.conv_dim == 0)
        || (max_kv_stride == 0 && gdp_dims.conv_dim == 0)
    {
        return Err(shape_error("config", "zero FFN, query or KV width"));
    }

    Ok(Dims {
        hidden,
        vocab,
        max_q_dim,
        max_kv_stride,
        ffn: max_ffn,
        gate: 2 * max_q_dim,
        head_dim: max_head_dim,
        // One window-long score row per head, not per group: the parallel
        // attention split gives every worker its own rows, and a buffer sized
        // for one group would make the split silently impossible above a
        // short window.
        scores: max_q_dim / max_head_dim.max(1) * instance.max_context,
        quant_blocks,
        per_layer_total,
        delta_conv,
        delta_value,
        delta_head,
        mamba,
        streams,
        zaya,
        gdp: gdp_dims,
    })
}

fn check_linear_bias(
    lb: &LinearBias,
    rows: usize,
    cols: usize,
    what: &str,
    quant_blocks: &mut usize,
) -> Result<(), ForwardError> {
    check_mat(&lb.weight, rows, cols, what)?;
    check_vec(&lb.bias, rows, what)?;
    *quant_blocks = (*quant_blocks).max(quant_blocks_of(&lb.weight)?);
    Ok(())
}

fn check_vec(vec: &LoadedVec, want: usize, what: &str) -> Result<(), ForwardError> {
    if vec.values.len() != want {
        return Err(shape_error(
            &vec.name,
            format!("{what} has {} values, want {want}", vec.values.len()),
        ));
    }
    Ok(())
}

fn check_embedding(weight: &Weight, vocab: usize, hidden: usize) -> Result<(), ForwardError> {
    let mat = weight.mat();
    if mat.rows < vocab || mat.cols != hidden {
        return Err(shape_error(
            weight.name(),
            format!(
                "embedding is [{} {}], want at least [{vocab} {hidden}]",
                mat.rows, mat.cols
            ),
        ));
    }
    match weight {
        Weight::Dense { .. } => validate_weight_payload(weight),
        _ if mat.dtype.is_uq() => Err(unsupported(
            weight.name(),
            "UQ embedding lookup is not ported",
        )),
        _ => quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
            .map(|_| ())
            .map_err(|message| shape_error(weight.name(), message)),
    }
}

fn check_mat(weight: &Weight, rows: usize, cols: usize, what: &str) -> Result<(), ForwardError> {
    if weight.rows() != rows || weight.cols() != cols {
        return Err(shape_error(
            weight.name(),
            format!(
                "{what} shape [{} {}], want [{rows} {cols}]",
                weight.rows(),
                weight.cols()
            ),
        ));
    }
    validate_weight_payload(weight)
}

fn validate_weight_payload(weight: &Weight) -> Result<(), ForwardError> {
    match weight {
        Weight::Dense { mat, .. } => {
            let elem = match mat.dtype {
                DType::F32 => 4,
                DType::BF16 | DType::F16 => 2,
                other => {
                    return Err(unsupported(weight.name(), format!("dense dtype {other}")));
                }
            };
            let want = mat
                .rows
                .checked_mul(mat.stride)
                .and_then(|n| n.checked_mul(elem))
                .ok_or_else(|| shape_error(weight.name(), "payload size overflow"))?;
            if mat.raw().len() < want {
                return Err(shape_error(
                    weight.name(),
                    format!("payload {} bytes, matrix needs {want}", mat.raw().len()),
                ));
            }
            Ok(())
        }
        Weight::Quant { cache, mat, .. } => {
            if !cpu::features().avx2 {
                return Err(unsupported(
                    weight.name(),
                    "quantized matvec needs AVX2; the uncached decode path is not ported",
                ));
            }
            let bpr = cache.blocks_per_row;
            if bpr == 0 || bpr * 32 != mat.cols {
                return Err(unsupported(
                    weight.name(),
                    format!(
                        "quant cache has {bpr} blocks per row for {} columns",
                        mat.cols
                    ),
                ));
            }
            let Some(q_len) = mat.rows.checked_mul(bpr).and_then(|n| n.checked_mul(32)) else {
                return Err(shape_error(weight.name(), "quant cache size overflow"));
            };
            let Some(scale_len) = mat.rows.checked_mul(bpr) else {
                return Err(shape_error(weight.name(), "quant scale size overflow"));
            };
            if cache.q.len() < q_len || cache.scales.len() < scale_len {
                return Err(shape_error(
                    weight.name(),
                    format!("quant cache shorter than {q_len} values"),
                ));
            }
            Ok(())
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. }
            if is_packed4_dtype(mat.dtype) =>
        {
            quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                .map(|_| ())
                .map_err(|message| shape_error(weight.name(), message))
        }
        // Read straight from the mapping, so the payload only has to describe a
        // layout the reader accepts.
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                .map(|_| ())
                .map_err(|message| shape_error(weight.name(), message))
        }
        Weight::Packed4 { .. } | Weight::QuantRaw { .. } => Err(unsupported(
            weight.name(),
            "uncached quantized matvec is not ported for this dtype",
        )),
    }
}

pub(crate) fn quant_blocks_of(weight: &Weight) -> Result<usize, ForwardError> {
    match weight {
        Weight::Quant { cache, .. } => Ok(cache.blocks_per_row),
        // Decoded straight from the mapping, which needs the same activation
        // scratch the cached path did.
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            Ok(mat.cols.div_ceil(32).max(1))
        }
        _ => Ok(0),
    }
}

// ---------------------------------------------------------------------------
// Attention block
// ---------------------------------------------------------------------------

fn attn_params(instance: &Instance, index: usize) -> AttnParams {
    let layer = &instance.layers[index];
    let mut kv_idx = index;
    if let Some(source) = layer.shared_kv_source {
        kv_idx = source;
    }
    let kv_heads = instance.layers[kv_idx].head_kv;
    AttnParams {
        head_dim: layer.head_dim,
        kv_idx,
        kv_heads,
        window: layer.attn_window,
        scale: layer.attn_scale,
        fused: layer.fused_q_gate,
        value_from_key: layer.value_from_key,
        apply_v_norm: layer.apply_v_norm,
        apply_rope: !layer.no_rope
            && (!instance.rope_local_only || layer.attn_type != "full_attention"),
        gate_rows: if layer.fused_q_gate {
            instance.head_count * layer.head_dim
        } else {
            layer.attn_gate.as_ref().map_or(0, |gate| gate.rows())
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn attention<T: TraceSink + ?Sized>(
    instance: &mut Instance,
    scratch: &mut Scratch,
    config: &ForwardConfig,
    specache: Option<&mut crate::specache::SpecacheState>,
    index: usize,
    pos: usize,
    rope_delta: isize,
    pos_3d: Option<[usize; 3]>,
    mut trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let n_head = instance.head_count;
    let hidden = instance.config.embedding_length;
    let eps = instance.rms_epsilon;
    let params = attn_params(instance, index);
    let q_dim = n_head * params.head_dim;
    let kv_stride = params.kv_heads * params.head_dim;

    let Scratch {
        norm,
        q,
        k,
        v,
        gate,
        head_tmp,
        attn_out,
        attn_proj,
        gate_sig,
        scores,
        quant_q16,
        quant_scales,
        zaya,
        ..
    } = scratch;

    if q_dim > q.len() || q_dim > attn_out.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "query scratch shorter than the layer width",
        ));
    }
    if hidden > attn_proj.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "projection scratch shorter than hidden",
        ));
    }
    if kv_stride > k.len() || kv_stride > v.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "key/value scratch shorter than the layer width",
        ));
    }
    if params.head_dim > head_tmp.len() {
        return Err(shape_error(
            &format!("layer {index} attention"),
            "head scratch shorter than head_dim",
        ));
    }
    if params.gate_rows > gate.len() || params.gate_rows > gate_sig.len() {
        return Err(shape_error(
            &format!("layer {index} attention gate"),
            "gate scratch shorter than the gate width",
        ));
    }
    if params.fused && 2 * q_dim > gate.len() {
        return Err(shape_error(
            &format!("layer {index} attention gate"),
            "fused q+gate scratch shorter than twice the query width",
        ));
    }

    {
        let layer: &Layer = &instance.layers[index];
        let x = &norm[..hidden];
        let wq = layer.wq.as_ref().ok_or_else(|| {
            shape_error(
                &format!("layer {index} q_proj"),
                "missing attention weights",
            )
        })?;
        let wk = layer.wk.as_ref().ok_or_else(|| {
            shape_error(
                &format!("layer {index} k_proj"),
                "missing attention weights",
            )
        })?;

        let qkv_timer = profile::scope(Phase::QkvProj);
        let used_cca = if let Some(cca) = &layer.cca {
            zaya_cca_project_into(
                &mut q[..q_dim],
                &mut k[..kv_stride],
                &mut v[..kv_stride],
                wq,
                wk,
                cca,
                x,
                n_head,
                params.kv_heads,
                params.head_dim,
                &cca.qk_history,
                &cca.delayed_v_state,
                zaya,
                quant_q16,
                quant_scales,
            )?;
            true
        } else {
            if params.kv_idx == index && !params.value_from_key {
                // q (or fused q+gate), k and v share one activation: one
                // quantisation, one dispatch.
                let q_dst = if params.fused {
                    &mut gate[..2 * q_dim]
                } else {
                    &mut q[..q_dim]
                };
                match &layer.wv {
                    Some(wv) => matvec_group(
                        [q_dst, &mut k[..kv_stride], &mut v[..kv_stride]],
                        [wq, wk, wv],
                        x,
                        quant_q16,
                        quant_scales,
                    )?,
                    None => {
                        matvec(q_dst, wq, x, quant_q16, quant_scales)?;
                        matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
                        return Err(shape_error(
                            &format!("layer {index} v_proj"),
                            "missing value projection",
                        ));
                    }
                }
                if params.fused {
                    split_fused_q_gate(gate, 2 * q_dim, &mut q[..q_dim], params.head_dim)?;
                }
            } else {
                if params.fused {
                    matvec(&mut gate[..2 * q_dim], wq, x, quant_q16, quant_scales)?;
                    split_fused_q_gate(gate, 2 * q_dim, &mut q[..q_dim], params.head_dim)?;
                } else {
                    matvec(&mut q[..q_dim], wq, x, quant_q16, quant_scales)?;
                }
                if params.kv_idx == index && params.value_from_key {
                    matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
                    v[..kv_stride].copy_from_slice(&k[..kv_stride]);
                    if let Some(wv) = &layer.wv {
                        matvec(&mut v[..kv_stride], wv, x, quant_q16, quant_scales)?;
                    }
                }
            }

            if let Some(bias) = &layer.wq_bias {
                add(&mut q[..q_dim], &bias.values);
            }
            if params.kv_idx == index {
                if let Some(bias) = &layer.wk_bias {
                    add(&mut k[..kv_stride], &bias.values);
                }
                if let Some(bias) = &layer.wv_bias {
                    add(&mut v[..kv_stride], &bias.values);
                }
            }
            false
        };

        drop(qkv_timer);
        let qk_timer = profile::scope(Phase::QkNormRope);
        if !used_cca {
            if let Some(weight) = &layer.attn_q_norm {
                head_norm(q, weight, params.head_dim, n_head, eps, head_tmp)?;
            }
            if params.kv_idx == index {
                if let Some(weight) = &layer.attn_k_norm {
                    head_norm(k, weight, params.head_dim, params.kv_heads, eps, head_tmp)?;
                }
                if params.apply_v_norm {
                    for h in 0..params.kv_heads {
                        let base = h * params.head_dim;
                        rms_norm_no_weight(&mut v[base..base + params.head_dim], eps);
                    }
                }
            }
        }

        if params.apply_rope {
            let (inv_freq, rope_scale) = layer.rope(instance);
            if !inv_freq.is_empty() {
                if let (Some(pos_thw), Some(spec)) = (pos_3d, instance.mrope.as_ref())
                    && inv_freq.len() == spec.axis_map.len()
                {
                    apply_mrope_checked(
                        &mut q[..q_dim],
                        n_head,
                        params.head_dim,
                        pos_thw,
                        inv_freq,
                        &spec.axis_map,
                        rope_scale,
                    )?;
                    if params.kv_idx == index {
                        apply_mrope_checked(
                            &mut k[..kv_stride],
                            params.kv_heads,
                            params.head_dim,
                            pos_thw,
                            inv_freq,
                            &spec.axis_map,
                            rope_scale,
                        )?;
                    }
                } else {
                    let rope_pos = effective_rope_pos(pos, rope_delta)?;
                    apply_rope_checked(
                        &mut q[..q_dim],
                        n_head,
                        params.head_dim,
                        rope_pos,
                        inv_freq,
                        rope_scale,
                    )?;
                    if params.kv_idx == index {
                        apply_rope_checked(
                            &mut k[..kv_stride],
                            params.kv_heads,
                            params.head_dim,
                            rope_pos,
                            inv_freq,
                            rope_scale,
                        )?;
                    }
                }
            }
        }
        // llama 4's long-context query scale, after RoPE at this position's
        // own angle, matching the reference. Identity below original_max.
        if let Some(query_scale) = layer.llama4_query_scale {
            let factor = query_scale.at(pos);
            for value in &mut q[..q_dim] {
                *value *= factor;
            }
        }

        drop(qk_timer);
        if !params.fused
            && let Some(gate_weight) = &layer.attn_gate
        {
            let _gate = profile::scope(Phase::QkvProj);
            let rows = gate_weight.rows();
            matvec(&mut gate[..rows], gate_weight, x, quant_q16, quant_scales)?;
        }
    }

    if let Some(cca) = &mut instance.layers[index].cca {
        cca.advance(&zaya.qk_raw, &zaya.v_delayed);
    }

    let mut scale = params.scale;
    if scale == 0.0 {
        scale = (1.0 / (params.head_dim as f64).sqrt()) as f32;
    }
    let start = if params.window > 0 {
        pos.saturating_sub(params.window - 1)
    } else {
        0
    };

    if params.kv_idx == index {
        let _store = profile::scope(Phase::KvStore);
        let cache = &mut instance.layers[index].attn_cache;
        let cache_len = cache.cache_len();
        let cache_pos = pos % cache_len;
        cache.ensure_pos(cache_pos);
        cache.store(cache_pos, &k[..kv_stride], &v[..kv_stride]);
    }

    // An indexer chooses the positions this query reads; while it keeps
    // them all, attention reads the cache window directly.
    let selecting = match instance.layers[index].qsa_indexer.take() {
        Some(mut indexer) => {
            let layer = &instance.layers[index];
            let selected = qsa::select(
                &mut indexer,
                &layer.attn_cache,
                &norm[..hidden],
                pos,
                eps,
                layer.rope(instance),
                quant_q16,
                quant_scales,
            );
            instance.layers[index].qsa_indexer = Some(indexer);
            selected?
        }
        None => false,
    };

    let layer = &instance.layers[index];
    if let Some(trace) = trace.as_deref_mut()
        && let Some(indexer) = &layer.qsa_indexer
        && !indexer.selection.is_empty()
    {
        trace.attention_selection(index, &indexer.selection);
    }
    let heads_timer = profile::scope(Phase::AttnHeads);
    let selection = layer
        .qsa_indexer
        .as_ref()
        .filter(|_| selecting)
        .and_then(|indexer| Some((indexer.selected.as_ref()?, indexer.selection.len())));
    let (cache, last, start) = match selection {
        Some((selected, rows)) => (selected, rows - 1, 0),
        None => (&instance.layers[params.kv_idx].attn_cache, pos, start),
    };
    if let Some(sc) = specache
        && selection.is_none()
        && params.kv_idx == index
    {
        sc.run_layer(
            index,
            cache,
            &q[..q_dim],
            &k[..kv_stride],
            &v[..kv_stride],
            &mut attn_out[..q_dim],
            last,
            start,
            params.head_dim,
            n_head,
            params.kv_heads,
            scale,
            config.attn_logit_softcap,
        );
    } else {
        let mut mean_weights = trace
            .as_deref()
            .is_some_and(TraceSink::wants_attention_weights)
            .then(Vec::new);
        run_attention(
            cache,
            &q[..q_dim],
            &mut attn_out[..q_dim],
            scores,
            last,
            start,
            params.head_dim,
            n_head,
            params.kv_heads,
            scale,
            config.attn_logit_softcap,
            mean_weights.as_mut(),
        )?;
        if let (Some(trace), Some(weights)) = (trace, mean_weights.as_deref()) {
            trace.attention_weights(index, start, weights);
        }
    }

    if params.gate_rows > 0 {
        let gate_values = if params.fused {
            &gate[q_dim..2 * q_dim]
        } else {
            &gate[..params.gate_rows]
        };
        apply_attn_output_gate(
            gate_values,
            gate_sig,
            &mut attn_out[..q_dim],
            n_head,
            params.head_dim,
        );
    }

    drop(heads_timer);
    let _oproj = profile::scope(Phase::OProj);
    matvec(
        &mut attn_proj[..hidden],
        layer.wo.as_ref().ok_or_else(|| {
            shape_error(
                &format!("layer {index} o_proj"),
                "missing attention weights",
            )
        })?,
        &attn_out[..q_dim],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

/// Softmax wrapper that records the head-averaged attention weights while
/// running the exact default softmax in place.
struct WeightCaptureSoftmax<'a> {
    sum: &'a mut Vec<f32>,
    heads: usize,
}

impl SoftmaxOp for WeightCaptureSoftmax<'_> {
    fn softmax(&mut self, x: &mut [f32]) {
        mantle_ops::softmax::softmax(x);
        if self.sum.len() != x.len() {
            self.sum.clear();
            self.sum.resize(x.len(), 0.0);
        }
        for (dst, &w) in self.sum.iter_mut().zip(x.iter()) {
            *dst += w;
        }
        self.heads += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_attention(
    cache: &AttnCache,
    q: &[f32],
    attn_out: &mut [f32],
    scores: &mut [f32],
    pos: usize,
    start: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
    mean_weights: Option<&mut Vec<f32>>,
) -> Result<(), ForwardError> {
    if start > pos {
        return Err(shape_error(
            "attention window",
            format!("start {start} is past position {pos}"),
        ));
    }
    let window = pos - start + 1;
    if scores.len() < window {
        return Err(shape_error(
            "attention scores",
            format!("buffer {} shorter than window {window}", scores.len()),
        ));
    }
    if let Some(weights_out) = mean_weights {
        profile::mark(Phase::AttnSerial);
        weights_out.clear();
        weights_out.resize(window, 0.0);
        let mut capture = WeightCaptureSoftmax {
            sum: weights_out,
            heads: 0,
        };
        let mut ctx = build_attn_ctx(
            cache, q, attn_out, pos, start, head_dim, n_head, kv_heads, scale, softcap,
        );
        ctx.ops = Some(&mut capture);
        run_attn_heads(&mut ctx, scores, 0, n_head);
        let heads = capture.heads.max(1) as f32;
        for w in weights_out.iter_mut() {
            *w /= heads;
        }
        return Ok(());
    }
    // Heads that share one KV head are the kernels' grouping unit, so a chunk
    // is a whole number of KV heads and each worker gets its own score rows.
    let per_unit = if kv_heads > 1 && n_head.is_multiple_of(kv_heads) {
        n_head / kv_heads
    } else {
        0
    };
    let window = pos - start + 1;
    if per_unit > 0 && window >= attention_min_window() {
        // Reaching here with buffers too small is a sizing bug, not a model
        // property, and in release the serial counter is what exposes it.
        debug_assert!(
            attn_out.len() >= n_head * head_dim && scores.len() >= n_head * window,
            "attention scratch {} / {} too small for the split at window {window}",
            attn_out.len(),
            scores.len()
        );
    }
    if per_unit > 0
        && window >= attention_min_window()
        && attn_out.len() >= n_head * head_dim
        && scores.len() >= n_head * window
    {
        profile::mark(Phase::AttnSplit);
        parallel::init();
        let workers = rayon::current_num_threads().min(kv_heads).max(1);
        let chunk_heads = kv_heads.div_ceil(workers) * per_unit;
        attn_out[..n_head * head_dim]
            .par_chunks_mut(chunk_heads * head_dim)
            .zip(scores[..n_head * window].par_chunks_mut(chunk_heads * window))
            .enumerate()
            .for_each(|(chunk, (out, sc))| {
                let heads = out.len() / head_dim;
                let q_base = chunk * chunk_heads * head_dim;
                let q_rows = &q[q_base..q_base + heads * head_dim];
                let mut ctx = build_attn_ctx(
                    cache, q_rows, out, pos, start, head_dim, n_head, kv_heads, scale, softcap,
                );
                run_attn_heads_slice(&mut ctx, sc, chunk * chunk_heads, heads);
            });
        return Ok(());
    }

    profile::mark(Phase::AttnSerial);
    let mut ctx = build_attn_ctx(
        cache, q, attn_out, pos, start, head_dim, n_head, kv_heads, scale, softcap,
    );
    run_attn_heads(&mut ctx, scores, 0, n_head);
    Ok(())
}

/// The attention context for one head range, over a cache shared by every
/// worker. `ops` stays `None`: the decode path has no softmax override, and one
/// `&mut` override could not be handed to several workers anyway.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_attn_ctx<'a>(
    cache: &'a AttnCache,
    q: &'a [f32],
    out: &'a mut [f32],
    pos: usize,
    start: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
) -> AttnContext<'a, 'a> {
    let (k8, k8s) = match cache.k_q8() {
        Some((k, s)) => (Some(k), Some(s)),
        None => (None, None),
    };
    let (v8, v8s) = match cache.v_q8() {
        Some((v, s)) => (Some(v), Some(s)),
        None => (None, None),
    };
    AttnContext {
        q,
        cache_k: cache.k_f32(),
        cache_v: cache.v_f32(),
        cache_k16: cache.k_f16(),
        cache_v16: cache.v_f16(),
        cache_kq8: k8,
        cache_vq8: v8,
        cache_kq8s: k8s,
        cache_vq8s: v8s,
        attn_out: out,
        ops: None,
        pos,
        start,
        kv_stride: cache.kv_stride(),
        head_dim,
        n_head,
        kv_heads,
        scale,
        softcap,
        cache_len: cache.cache_len(),
    }
}

/// Window length, in cached positions, at which decode attention goes to the
/// pool. Below it the handoff costs more than the split saves.
///
/// `attn heads` phase, Qwen3-0.6B.k4, 16 measured tokens after a prefix at the
/// stated window, minimum of five interleaved alternations, milliseconds per
/// token:
///
/// ```text
/// window      8     16     32     64    128    256   2048
/// f32 one  0.457  0.606  1.011  2.194  3.924  7.453  65.734
/// f32 pool 0.461  0.586  0.745  1.101  1.868  3.315  24.679
/// f16 one  0.353  0.482  0.766  1.265  2.520  4.996      -
/// f16 pool 0.361  0.505  0.626  0.891  1.384  2.351      -
/// q8  one  0.446  0.576  0.810  1.339  2.381  4.213      -
/// q8  pool 0.450  0.581  0.689  0.917  1.392  2.343      -
/// ```
///
/// At 8 and 16 the split is within 5% either way, which is the handoff against
/// the saving: one pool dispatch per layer, 28 per token. 32 is the first
/// window where all three dtypes win, by 1.18x (q8), 1.22x (f16) and 1.36x
/// (f32), rising to 1.8x, 2.1x and 2.25x at 256 and 2.8x for f32 at 2048.
///
/// Conditions: an i5-12500H with a background job holding several of the 16
/// logical cores for part of the run, which costs the pool more than the
/// single-threaded arm. Every absolute figure is therefore pessimistic and the
/// ratios, which are what the threshold depends on, are conservative. 32 is the
/// lowest window where the split wins for all three dtypes.
/// `MANTLE_ATTN_MIN_WINDOW` overrides it.
pub(crate) fn attention_min_window() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("MANTLE_ATTN_MIN_WINDOW")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(PARALLEL_MIN_WINDOW)
    })
}

/// The shipped threshold. `attention_min_window` returns this unless the
/// environment overrides it.
const PARALLEL_MIN_WINDOW: usize = 32;

/// Per-head RMSNorm. The norm writes through a temporary so the head slice can
/// be read immutably.
pub(crate) fn head_norm(
    x: &mut [f32],
    weight: &LoadedVec,
    head_dim: usize,
    heads: usize,
    eps: f32,
    tmp: &mut [f32],
) -> Result<(), ForwardError> {
    if tmp.len() < head_dim {
        return Err(shape_error(
            &weight.name,
            "norm scratch shorter than head_dim",
        ));
    }
    let need = heads * head_dim;
    if x.len() < need {
        return Err(shape_error(
            &weight.name,
            "query/key shorter than the head count",
        ));
    }
    for h in 0..heads {
        let base = h * head_dim;
        rms_norm(
            &mut tmp[..head_dim],
            &x[base..base + head_dim],
            &weight.values,
            eps,
        );
        x[base..base + head_dim].copy_from_slice(&tmp[..head_dim]);
    }
    Ok(())
}

fn validate_prompt_embeds(
    hidden: usize,
    tokens: &[i32],
    embeds: &[Option<Vec<f32>>],
) -> Result<(), ForwardError> {
    if embeds.len() != tokens.len() {
        return Err(shape_error(
            "prompt embeds",
            format!("{} row(s) for {} token(s)", embeds.len(), tokens.len()),
        ));
    }
    for (index, row) in embeds.iter().enumerate() {
        let Some(row) = row else { continue };
        if row.len() != hidden {
            return Err(shape_error(
                "prompt embeds",
                format!("row {index} is {} wide, want {hidden}", row.len()),
            ));
        }
    }
    Ok(())
}

pub(crate) fn effective_rope_pos(kv_pos: usize, rope_delta: isize) -> Result<usize, ForwardError> {
    if rope_delta == 0 {
        return Ok(kv_pos);
    }
    let pos = (kv_pos as i128) + (rope_delta as i128);
    usize::try_from(pos).map_err(|_| {
        shape_error(
            "rope",
            format!("effective rope position {kv_pos} + ({rope_delta}) is out of range"),
        )
    })
}

pub(crate) fn apply_rope_checked(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f64],
    scale: f32,
) -> Result<(), ForwardError> {
    validate_rope_args(x.len(), heads, head_dim, inv_freq.len())?;
    apply_rope(x, heads, head_dim, pos, inv_freq, scale);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_mrope_checked(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    pos_thw: [usize; 3],
    inv_freq: &[f64],
    axis_map: &[u8],
    scale: f32,
) -> Result<(), ForwardError> {
    validate_rope_args(x.len(), heads, head_dim, inv_freq.len())?;
    if axis_map.len() != inv_freq.len() {
        return Err(shape_error(
            "mrope",
            format!(
                "axis_map len {} does not match inv_freq len {}",
                axis_map.len(),
                inv_freq.len()
            ),
        ));
    }
    apply_mrope(x, heads, head_dim, pos_thw, inv_freq, axis_map, scale);
    Ok(())
}

fn validate_rope_args(
    x_len: usize,
    heads: usize,
    head_dim: usize,
    half: usize,
) -> Result<(), ForwardError> {
    if !head_dim.is_multiple_of(2) {
        return Err(shape_error("rope", format!("head_dim {head_dim} is odd")));
    }
    if half * 2 > head_dim {
        return Err(shape_error(
            "rope",
            format!("rotary half {half} exceeds head_dim {head_dim}"),
        ));
    }
    if x_len < heads * head_dim {
        return Err(shape_error("rope", "vector shorter than heads * head_dim"));
    }
    Ok(())
}

/// `splitFusedQGate` for the aliased layout `Attention` uses.
///
/// The fused tensor interleaves `[q_0 | gate_0 | q_1 | gate_1 ...]`, and the
/// gate destination is the second half of the same buffer. Queries are copied
/// out first, then gate blocks move in descending head order so a source is
/// never overwritten before it is read.
pub(crate) fn split_fused_q_gate(
    fused: &mut [f32],
    fused_len: usize,
    q: &mut [f32],
    head_dim: usize,
) -> Result<(), ForwardError> {
    if fused_len < 2 || head_dim == 0 || !fused_len.is_multiple_of(2 * head_dim) {
        return Err(shape_error(
            "fused q+gate",
            format!("{fused_len} rows are not a whole number of heads"),
        ));
    }
    let n_head = fused_len / (2 * head_dim);
    if q.len() < n_head * head_dim {
        return Err(shape_error(
            "q_proj",
            "query buffer shorter than head count",
        ));
    }
    if fused.len() < fused_len {
        return Err(shape_error(
            "fused q+gate",
            "buffer shorter than the fused row count",
        ));
    }
    for h in 0..n_head {
        let src = 2 * h * head_dim;
        q[h * head_dim..(h + 1) * head_dim].copy_from_slice(&fused[src..src + head_dim]);
    }
    for h in (0..n_head).rev() {
        let src = (2 * h + 1) * head_dim;
        let dst = n_head * head_dim + h * head_dim;
        if src != dst {
            fused.copy_within(src..src + head_dim, dst);
        }
    }
    Ok(())
}

/// `applyAttnOutputGate`: sigmoid of a per-element gate, or one gate value per
/// head when the gate has exactly `n_head` rows.
pub(crate) fn apply_attn_output_gate(
    gate: &[f32],
    sig: &mut [f32],
    attn_out: &mut [f32],
    n_head: usize,
    head_dim: usize,
) {
    let q_dim = n_head * head_dim;
    if gate.len() == n_head && n_head != q_dim {
        for h in 0..n_head {
            let s = mantle_ops::activations::sigmoid(gate[h]);
            for value in &mut attn_out[h * head_dim..(h + 1) * head_dim] {
                *value *= s;
            }
        }
        return;
    }
    let n = gate.len().min(attn_out.len()).min(sig.len());
    sigmoid_vec(&mut sig[..n], &gate[..n]);
    for i in 0..n {
        attn_out[i] *= sig[i];
    }
}

/// Scalar RMSNorm without a weight, `rmsNormNoWeightTo`.
fn rms_norm_no_weight(dst: &mut [f32], eps: f32) {
    let mut sum = 0.0f32;
    for &v in dst.iter() {
        sum += v * v;
    }
    let scale = (1.0f64 / ((sum / dst.len() as f32 + eps) as f64).sqrt()) as f32;
    for v in dst.iter_mut() {
        *v *= scale;
    }
}

// ---------------------------------------------------------------------------
// Short-conv block (LFM2/LFM3 recurrent layers)
// ---------------------------------------------------------------------------

/// One token of a layer's recurrent short-conv block, with the weights and
/// recurrent state passed through to [`short_conv_token`].
fn short_conv(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let layer = &mut instance.layers[index];
    let Some(conv) = layer.short_conv.as_mut() else {
        return Err(shape_error(
            &format!("layer {index}"),
            "recurrent layer has no short-conv weights",
        ));
    };
    let Scratch {
        norm,
        sc_proj,
        sc_bx,
        sc_conv,
        attn_proj,
        quant_q16,
        quant_scales,
        ..
    } = scratch;
    short_conv_token(
        &mut attn_proj[..hidden],
        &norm[..hidden],
        &conv.in_proj,
        &conv.out_proj,
        &conv.kernel,
        &mut conv.state,
        ShortConvScratch {
            proj: &mut sc_proj[..3 * hidden],
            gated: &mut sc_bx[..hidden],
            conv: &mut sc_conv[..hidden],
            quant_q16,
            quant_scales,
        },
    )
}

// ---------------------------------------------------------------------------
// FFN block
// ---------------------------------------------------------------------------

/// Qwen3.5 gated linear-attention (DeltaNet) block for one token step.
///
/// The recurrent state and the conv state live on the layer, so `reset` must
/// zero them for a new sequence.
fn delta_net(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let eps = instance.rms_epsilon;
    let label = format!("layer {index} delta");

    let dl = instance.layers[index]
        .delta_net
        .as_mut()
        .ok_or_else(|| shape_error(&label, "missing delta weights"))?;
    let value_heads = dl.num_value_heads;
    let value_dim = dl.value_dim;
    let conv_dim = 2 * dl.key_dim + value_dim;

    let Scratch {
        norm,
        delta_qkv,
        delta_conv,
        delta_a,
        delta_b,
        delta_z,
        delta_out,
        delta_head,
        attn_proj,
        quant_q16,
        quant_scales,
        ..
    } = scratch;

    if hidden > norm.len()
        || hidden > attn_proj.len()
        || conv_dim > delta_qkv.len()
        || value_heads > delta_a.len()
        || value_heads > delta_b.len()
        || value_dim > delta_z.len()
        || value_dim > delta_out.len()
    {
        return Err(shape_error(
            &label,
            "delta scratch shorter than the layer widths",
        ));
    }

    project_deltanet_inputs(
        &mut delta_qkv[..conv_dim],
        &mut delta_a[..value_heads],
        &mut delta_b[..value_heads],
        &mut delta_z[..value_dim],
        &dl.qkv_proj,
        &dl.a_proj,
        &dl.b_proj,
        &dl.z_proj,
        &norm[..hidden],
        quant_q16,
        quant_scales,
    )?;
    delta_net_mix(
        dl,
        eps,
        DeltaRow {
            qkv: &delta_qkv[..conv_dim],
            a: &delta_a[..value_heads],
            b: &delta_b[..value_heads],
            z: &delta_z[..value_dim],
        },
        delta_conv,
        delta_head,
        &mut delta_out[..value_dim],
    )
    .map_err(|message| shape_error(&label, message))?;

    // The out projection consumes the whole value vector.
    matvec(
        &mut attn_proj[..hidden],
        &dl.out_proj,
        &delta_out[..value_dim],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

/// One token's Gated DeltaNet input projections: `qkv` is the flat
/// `[Q_all | K_all | V_all]` row, `a` and `b` one value per value head, `z`
/// the output gate.
pub(crate) struct DeltaRow<'a> {
    pub(crate) qkv: &'a [f32],
    pub(crate) a: &'a [f32],
    pub(crate) b: &'a [f32],
    pub(crate) z: &'a [f32],
}

/// One token's Gated DeltaNet mix after its input projections: the causal
/// conv and SiLU, then each value head's decayed delta-rule update, read-out,
/// norm and gate into `out`, advancing the layer's conv and recurrent state.
/// The token and batched paths both run it, so a batch matches the token path
/// wherever their projections agree. `conv` needs the `[Q|K|V]` width and
/// `head` the value head width.
pub(crate) fn delta_net_mix(
    dl: &mut DeltaNetLayer,
    eps: f32,
    row: DeltaRow<'_>,
    conv: &mut [f32],
    head: &mut [f32],
    out: &mut [f32],
) -> Result<(), &'static str> {
    let key_heads = dl.num_key_heads;
    let value_heads = dl.num_value_heads;
    let head_key_dim = dl.head_key_dim;
    let head_value_dim = dl.head_value_dim;
    let key_dim = dl.key_dim;
    let value_dim = dl.value_dim;
    if head_key_dim == 0 || head_value_dim == 0 || key_heads == 0 || value_heads == 0 {
        return Err("zero delta head dimension");
    }
    let conv_dim = 2 * key_dim + value_dim;
    if row.qkv.len() < conv_dim
        || row.a.len() < value_heads
        || row.b.len() < value_heads
        || row.z.len() < value_dim
        || conv.len() < conv_dim
        || head.len() < head_value_dim
        || out.len() < value_dim
        || dl.recurrent_state.len() < value_heads * head_key_dim * head_value_dim
    {
        return Err("delta scratch shorter than the layer widths");
    }

    let conv = &mut conv[..conv_dim];
    depthwise_conv(
        conv,
        &row.qkv[..conv_dim],
        &dl.conv,
        None,
        &mut dl.conv_state,
    );
    for value in conv.iter_mut() {
        *value = silu(*value);
    }

    // Flat contiguous split `[Q_all | K_all | V_all]`. Normalised once per key
    // head, before the value heads that share it: the epsilon makes the
    // normalisation not quite idempotent, so a second pass moves a short key.
    let (qk, v_all) = conv.split_at_mut(2 * key_dim);
    for head in qk.chunks_exact_mut(head_key_dim) {
        l2_norm_in_place(head);
    }
    let (q_all, k_all) = qk.split_at(key_dim);

    let group = if value_heads > key_heads {
        value_heads / key_heads
    } else {
        1
    };
    let scale = (1.0f64 / (head_key_dim as f64).sqrt()) as f32;
    let state_per_head = head_key_dim * head_value_dim;
    let a_log = &dl.a_log.values;
    let dt_bias = &dl.dt_bias.values;
    let norm_values = &dl.norm.values;
    let output_gate = dl.output_gate;
    let run_head = |hv: usize, state: &mut [f32], out_head: &mut [f32], tmp: &mut [f32]| {
        let hk = if group > 1 { hv / group } else { hv };
        let q_head = &q_all[hk * head_key_dim..(hk + 1) * head_key_dim];
        let k_head = &k_all[hk * head_key_dim..(hk + 1) * head_key_dim];
        let v_head = &v_all[hv * head_value_dim..(hv + 1) * head_value_dim];
        let z_head = &row.z[hv * head_value_dim..(hv + 1) * head_value_dim];

        let g = -fast_exp(a_log[hv]) * softplus(row.a[hv] + dt_bias[hv]);
        let beta = sigmoid(row.b[hv]);
        let decay = fast_exp(g);
        mantle_kernels::f32::delta_net_head_step(
            state,
            q_head,
            k_head,
            v_head,
            out_head,
            head_key_dim,
            head_value_dim,
            decay,
            beta,
            scale,
        );
        norm_and_gate_head(out_head, tmp, z_head, norm_values, eps, output_gate);
    };

    if value_heads >= 4 && state_per_head >= 1024 {
        parallel::init();
        dl.recurrent_state[..value_heads * state_per_head]
            .par_chunks_exact_mut(state_per_head)
            .zip(out[..value_dim].par_chunks_exact_mut(head_value_dim))
            .enumerate()
            .for_each(|(hv, (state, out_head))| {
                let mut stack_tmp = [0.0f32; 256];
                let mut heap_tmp = Vec::new();
                let tmp = if head_value_dim <= stack_tmp.len() {
                    &mut stack_tmp[..head_value_dim]
                } else {
                    heap_tmp.resize(head_value_dim, 0.0);
                    &mut heap_tmp[..]
                };
                run_head(hv, state, out_head, tmp);
            });
    } else {
        for hv in 0..value_heads {
            let out_start = hv * head_value_dim;
            let state_start = hv * state_per_head;
            run_head(
                hv,
                &mut dl.recurrent_state[state_start..state_start + state_per_head],
                &mut out[out_start..out_start + head_value_dim],
                &mut head[..head_value_dim],
            );
        }
    }
    Ok(())
}

/// Batched prefill variant of [`delta_net_mix`]: runs causal conv + SiLU + L2
/// norm across tokens in place on `qkv`, then iterates heads in parallel with
/// tokens inside each head so every head's `head_key_dim x head_value_dim`
/// recurrent state stays hot in L2 across the whole batch. Bit-identical to
/// calling [`delta_net_mix`] for each token `0..n`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_net_mix_prefill_batch(
    dl: &mut DeltaNetLayer,
    eps: f32,
    qkv: &mut [f32],
    a: &[f32],
    b: &[f32],
    z: &[f32],
    conv_tmp: &mut [f32],
    out: &mut [f32],
    n: usize,
) -> Result<(), &'static str> {
    let key_heads = dl.num_key_heads;
    let value_heads = dl.num_value_heads;
    let head_key_dim = dl.head_key_dim;
    let head_value_dim = dl.head_value_dim;
    let key_dim = dl.key_dim;
    let value_dim = dl.value_dim;
    if head_key_dim == 0 || head_value_dim == 0 || key_heads == 0 || value_heads == 0 {
        return Err("zero delta head dimension");
    }
    let conv_dim = 2 * key_dim + value_dim;
    let state_per_head = head_key_dim * head_value_dim;
    if qkv.len() < n * conv_dim
        || a.len() < n * value_heads
        || b.len() < n * value_heads
        || z.len() < n * value_dim
        || conv_tmp.len() < conv_dim
        || out.len() < n * value_dim
        || dl.recurrent_state.len() < value_heads * state_per_head
    {
        return Err("delta scratch shorter than the layer widths");
    }

    // Sequential conv + SiLU + per-key-head L2 norm over rows, storing the
    // normalized `[Q | K | V]` back into `qkv` in place.
    let conv_buf = &mut conv_tmp[..conv_dim];
    for r in 0..n {
        let row_qkv = &mut qkv[r * conv_dim..(r + 1) * conv_dim];
        depthwise_conv(conv_buf, row_qkv, &dl.conv, None, &mut dl.conv_state);
        for value in conv_buf.iter_mut() {
            *value = silu(*value);
        }
        for head in conv_buf[..2 * key_dim].chunks_exact_mut(head_key_dim) {
            l2_norm_in_place(head);
        }
        row_qkv.copy_from_slice(conv_buf);
    }

    let group = if value_heads > key_heads {
        value_heads / key_heads
    } else {
        1
    };
    let scale = (1.0f64 / (head_key_dim as f64).sqrt()) as f32;
    let a_log = &dl.a_log.values;
    let dt_bias = &dl.dt_bias.values;
    let norm_values = &dl.norm.values;
    let output_gate = dl.output_gate;
    let qkv_ro: &[f32] = &qkv[..n * conv_dim];

    // Parallel over value heads, sequential over tokens inside each head so
    // each head's 64 KiB state stays L2-resident across all `n` tokens.
    parallel::init();
    let per_head_stride = n * head_value_dim;
    let mut head_major = vec![0.0f32; value_heads * per_head_stride];
    dl.recurrent_state[..value_heads * state_per_head]
        .par_chunks_exact_mut(state_per_head)
        .zip(head_major.par_chunks_exact_mut(per_head_stride))
        .enumerate()
        .for_each(|(hv, (state, hv_out))| {
            let hk = if group > 1 { hv / group } else { hv };
            let mut stack_tmp = [0.0f32; 256];
            let mut heap_tmp = Vec::new();
            let tmp = if head_value_dim <= stack_tmp.len() {
                &mut stack_tmp[..head_value_dim]
            } else {
                heap_tmp.resize(head_value_dim, 0.0);
                &mut heap_tmp[..]
            };
            let a_exp = fast_exp(a_log[hv]);
            let dt = dt_bias[hv];
            for r in 0..n {
                let qkv_r = &qkv_ro[r * conv_dim..(r + 1) * conv_dim];
                let q_head = &qkv_r[hk * head_key_dim..(hk + 1) * head_key_dim];
                let k_head = &qkv_r[key_dim + hk * head_key_dim..key_dim + (hk + 1) * head_key_dim];
                let v_head = &qkv_r
                    [2 * key_dim + hv * head_value_dim..2 * key_dim + (hv + 1) * head_value_dim];
                let z_head = &z[r * value_dim + hv * head_value_dim
                    ..r * value_dim + (hv + 1) * head_value_dim];
                let g = -a_exp * softplus(a[r * value_heads + hv] + dt);
                let beta = sigmoid(b[r * value_heads + hv]);
                let decay = fast_exp(g);
                let out_head = &mut hv_out[r * head_value_dim..(r + 1) * head_value_dim];
                mantle_kernels::f32::delta_net_head_step(
                    state,
                    q_head,
                    k_head,
                    v_head,
                    out_head,
                    head_key_dim,
                    head_value_dim,
                    decay,
                    beta,
                    scale,
                );
                norm_and_gate_head(out_head, tmp, z_head, norm_values, eps, output_gate);
            }
        });

    for r in 0..n {
        let row_out = &mut out[r * value_dim..(r + 1) * value_dim];
        for hv in 0..value_heads {
            let src = &head_major[hv * per_head_stride + r * head_value_dim
                ..hv * per_head_stride + (r + 1) * head_value_dim];
            row_out[hv * head_value_dim..(hv + 1) * head_value_dim].copy_from_slice(src);
        }
    }
    Ok(())
}

/// Clamp the Mamba time step using f64 bounds cast to f32 per comparison.
fn clamp_time_step(value: f32, min: f64, max: f64, floor: f64) -> f32 {
    let mut value = value;
    if floor > 0.0 && value < floor as f32 {
        value = floor as f32;
    }
    if min > 0.0 && value < min as f32 {
        value = min as f32;
    }
    if max > 0.0 && value > max as f32 {
        value = max as f32;
    }
    value
}

/// Gated RMSNorm for the `mamba_rms_norm` variant. Reads `dst` through `tmp`
/// because the norm's reduction runs before the scale is applied.
fn rms_norm_gated(
    dst: &mut [f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    norm_before_gate: bool,
    tmp: &mut [f32],
) {
    let n = dst.len().min(gate.len()).min(tmp.len());
    if norm_before_gate {
        tmp[..n].copy_from_slice(&dst[..n]);
        rms_norm(&mut dst[..n], &tmp[..n], weight, eps);
        for i in 0..n {
            dst[i] *= silu(gate[i]);
        }
    } else {
        for i in 0..n {
            tmp[i] = dst[i] * silu(gate[i]);
        }
        rms_norm(&mut dst[..n], &tmp[..n], weight, eps);
    }
}

/// One DeltaNet value head's output: RMS-normalised (through `tmp`, so source
/// and destination do not alias), then multiplied by the gate on `z`
/// (`norm_before_gate = true`).
fn norm_and_gate_head(
    out: &mut [f32],
    tmp: &mut [f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    gate: GateActivation,
) {
    tmp.copy_from_slice(out);
    rms_norm(out, tmp, norm, eps);
    for (value, &z) in out.iter_mut().zip(z) {
        *value *= gate.apply(z);
    }
}

/// Falcon-H1 Mamba block for one token step.
///
/// The block runs beside attention, not instead of it: input projection,
/// depthwise conv with state, SiLU, the SSM scan, the gate multiply (or gated
/// RMS norm), and the output projection. The scan's per-head, per-channel order
/// and its state layout are load-bearing for bit parity.
fn mamba(instance: &mut Instance, scratch: &mut Scratch, index: usize) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let eps = instance.rms_epsilon;
    let ssm_in = instance.config.ssm_in_multiplier;
    let ssm_out = instance.config.ssm_out_multiplier;
    let ts_min = instance.config.time_step_min;
    let ts_max = instance.config.time_step_max;
    let ts_floor = instance.config.time_step_floor;
    let rms_norm_enabled = instance.config.mamba_rms_norm;
    let norm_before_gate = instance.config.mamba_norm_before_gate;
    let label = format!("layer {index} mamba");

    let layer = &mut instance.layers[index];
    let ml = layer
        .mamba
        .as_mut()
        .ok_or_else(|| shape_error(&label, "missing Mamba weights"))?;
    let inner = ml.inner;
    let head_count = ml.head_count;
    let head_dim = ml.head_dim;
    let d_state = ml.d_state;
    let groups = ml.groups;
    let group_size = ml.group_size;
    let conv_channels = ml.conv_channels;
    let groups_dstate = groups
        .checked_mul(d_state)
        .ok_or_else(|| shape_error(&label, "group state size overflow"))?;
    let d_in_proj = inner
        .checked_mul(2)
        .and_then(|v| v.checked_add(2 * groups_dstate))
        .and_then(|v| v.checked_add(head_count))
        .ok_or_else(|| shape_error(&label, "in-projection size overflow"))?;

    // Split the immutable weights from the mutable recurrent state so one layer
    // can be read and advanced in the same scope.
    let in_proj = &ml.in_proj;
    let out_proj = &ml.out_proj;
    let conv = &ml.conv;
    let a_log = ml.a_log.values.as_slice();
    let d_vec = ml.d.values.as_slice();
    let dt_bias = ml.dt_bias.values.as_slice();
    let norm_values = ml.norm.as_ref().map(|norm| norm.values.as_slice());
    let conv_bias = ml.conv_bias.as_ref().map(|bias| bias.values.as_slice());
    let conv_state = &mut ml.conv_state;
    let ssm_state = &mut ml.ssm_state;

    let Scratch {
        norm,
        mamba_in,
        mamba_proj,
        mamba_conv,
        mamba_z,
        mamba_x,
        mamba_b,
        mamba_c,
        mamba_dt,
        mamba_y,
        mamba_out,
        quant_q16,
        quant_scales,
        ..
    } = scratch;

    if hidden > norm.len()
        || hidden > mamba_in.len()
        || hidden > mamba_out.len()
        || d_in_proj > mamba_proj.len()
        || conv_channels > mamba_conv.len()
        || conv_channels > mamba_x.len()
        || inner > mamba_x.len()
        || inner > mamba_z.len()
        || inner > mamba_y.len()
        || groups_dstate > mamba_b.len()
        || groups_dstate > mamba_c.len()
        || head_count > mamba_dt.len()
    {
        return Err(shape_error(
            &label,
            "scratch buffers are shorter than the block widths",
        ));
    }
    let want_conv_state = (conv.cols.saturating_sub(1))
        .checked_mul(conv_channels)
        .ok_or_else(|| shape_error(&label, "conv state size overflow"))?;
    if conv_state.len() < want_conv_state {
        return Err(shape_error(
            &label,
            format!(
                "conv state has {} values, want {want_conv_state}",
                conv_state.len()
            ),
        ));
    }
    let want_ssm_state = head_count
        .checked_mul(head_dim)
        .and_then(|n| n.checked_mul(d_state))
        .ok_or_else(|| shape_error(&label, "ssm state size overflow"))?;
    if ssm_state.len() < want_ssm_state {
        return Err(shape_error(
            &label,
            format!(
                "ssm state has {} values, want {want_ssm_state}",
                ssm_state.len()
            ),
        ));
    }

    let scale_in = ssm_in != 0.0 && ssm_in != 1.0;
    let input: &[f32] = if scale_in {
        for i in 0..hidden {
            mamba_in[i] = norm[i] * ssm_in;
        }
        &mamba_in[..hidden]
    } else {
        &norm[..hidden]
    };
    matvec(
        &mut mamba_proj[..d_in_proj],
        in_proj,
        input,
        quant_q16,
        quant_scales,
    )?;

    // `[z | conv_input | dt]`.
    mamba_z[..inner].copy_from_slice(&mamba_proj[..inner]);
    mamba_x[..conv_channels].copy_from_slice(&mamba_proj[inner..inner + conv_channels]);
    mamba_dt[..head_count]
        .copy_from_slice(&mamba_proj[inner + conv_channels..inner + conv_channels + head_count]);

    depthwise_conv(
        &mut mamba_conv[..conv_channels],
        &mamba_x[..conv_channels],
        conv,
        conv_bias,
        conv_state,
    );
    // SiLU over the conv output, vectorised in whole eight-lane chunks with a
    // scalar tail.
    silu_vec(&mut mamba_x[..conv_channels], &mamba_conv[..conv_channels]);

    // `[x | B | C]` from the activated conv output.
    mamba_b[..groups_dstate].copy_from_slice(&mamba_x[inner..inner + groups_dstate]);
    mamba_c[..groups_dstate]
        .copy_from_slice(&mamba_x[inner + groups_dstate..inner + 2 * groups_dstate]);

    for h in 0..head_count {
        let value = softplus(mamba_dt[h] + dt_bias[h]);
        mamba_dt[h] = clamp_time_step(value, ts_min, ts_max, ts_floor);
    }

    // `mambaScan`: the state layout is `(head * head_dim + channel) * d_state`.
    let x_inner = &mamba_x[..inner];
    for h in 0..head_count {
        let group = h / group_size;
        let a = -fast_exp(a_log[h]);
        let dt_h = mamba_dt[h];
        let d_a = fast_exp(a * dt_h);
        let b_group = &mamba_b[group * d_state..(group + 1) * d_state];
        let c_group = &mamba_c[group * d_state..(group + 1) * d_state];
        for p in 0..head_dim {
            let xhp = x_inner[h * head_dim + p];
            let state_base = (h * head_dim + p) * d_state;
            let mut sum = 0.0f32;
            for n in 0..d_state {
                let idx = state_base + n;
                // Evaluate `state * dA + dt * B[n] * x` without fusing the FMA.
                ssm_state[idx] = ssm_state[idx] * d_a + dt_h * b_group[n] * xhp;
                sum += c_group[n] * ssm_state[idx];
            }
            mamba_y[h * head_dim + p] = sum + d_vec[h] * xhp;
        }
    }

    if rms_norm_enabled && let Some(weight) = norm_values {
        rms_norm_gated(
            &mut mamba_y[..inner],
            &mamba_z[..inner],
            weight,
            eps,
            norm_before_gate,
            &mut mamba_x[..inner],
        );
    } else {
        // `y[i] *= silu(z[i])`, vectorised in 8-lane chunks.
        silu_vec(&mut mamba_x[..inner], &mamba_z[..inner]);
        for i in 0..inner {
            mamba_y[i] *= mamba_x[i];
        }
    }

    matvec(
        &mut mamba_out[..hidden],
        out_proj,
        &mamba_y[..inner],
        quant_q16,
        quant_scales,
    )?;
    if ssm_out != 0.0 && ssm_out != 1.0 {
        for value in &mut mamba_out[..hidden] {
            *value *= ssm_out;
        }
    }
    Ok(())
}

/// Shared depthwise convolution for Mamba, DeltaNet, and Dory 2.0 GDP.
pub(crate) fn depthwise_conv(
    out: &mut [f32],
    input: &[f32],
    kernel: &crate::runtime::ConvKernel,
    bias: Option<&[f32]>,
    state: &mut [f32],
) {
    let kernel_len = kernel.cols;
    let channels = kernel.rows;
    if kernel_len == 0 || channels == 0 || out.len() < channels || input.len() < channels {
        return;
    }
    for channel in 0..channels {
        let row = kernel.row(channel);
        let mut sum = bias
            .filter(|b| b.len() == channels)
            .map_or(0.0, |b| b[channel]);
        for k in 0..kernel_len - 1 {
            sum += row[k] * state[k * channels + channel];
        }
        sum += row[kernel_len - 1] * input[channel];
        out[channel] = sum;
    }
    if kernel_len > 1 {
        if kernel_len == 2 {
            state[..channels].copy_from_slice(&input[..channels]);
        } else {
            state.copy_within(channels..(kernel_len - 1) * channels, 0);
            state[(kernel_len - 2) * channels..(kernel_len - 1) * channels]
                .copy_from_slice(&input[..channels]);
        }
    }
}

/// In-place L2 normalisation for DeltaNet.
fn l2_norm_in_place(x: &mut [f32]) {
    let mut sum = 0.0f32;
    for value in x.iter() {
        sum += value * value;
    }
    let scale = (1.0f64 / ((sum + 1e-6) as f64).sqrt()) as f32;
    for value in x.iter_mut() {
        *value *= scale;
    }
}

/// Caller-owned buffers for one routed block.
pub struct MoeScratch<'a> {
    pub logits: &'a mut [f32],
    pub indices: &'a mut [usize],
    pub weights: &'a mut [f32],
    pub out: &'a mut [f32],
    pub gate_up: &'a mut [f32],
    pub act: &'a mut [f32],
    pub expert_out: &'a mut [f32],
    pub up: &'a mut [f32],
    pub gate: &'a mut [f32],
}

/// Scales the shared expert's output by `sigmoid(output_gate · x)` when the
/// block has that gate; the exact sigmoid, as the float32 reference.
fn gate_shared_output(
    out: &mut [f32],
    shared: &MoEShared,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let Some(gate) = &shared.output_gate else {
        return Ok(());
    };
    let mut logit = [0.0f32];
    matvec(&mut logit, gate, x, quant_q16, quant_scales)?;
    let scale = mantle_ops::exact_sigmoid(logit[0]);
    for value in out {
        *value *= scale;
    }
    Ok(())
}

/// The widest expert (and shared-expert) activation a block needs, and the
/// gate/up width the stacked layout writes.
pub fn moe_scratch_widths(block: &MoELayer) -> (usize, usize) {
    let shared = block
        .shared
        .as_ref()
        .map_or(0, |shared| shared.intermediate);
    match &block.experts {
        MoEExperts::Separate(experts) => {
            let intermediate = experts
                .iter()
                .map(|expert| expert.up.rows())
                .max()
                .unwrap_or(0);
            (intermediate.max(shared), 0)
        }
        MoEExperts::Stacked(stacked) => {
            (stacked.intermediate.max(shared), 2 * stacked.intermediate)
        }
    }
}

/// Runs one routed block for a single token.
///
/// The caller owns the buffers: `logits` is `[experts]`, `indices` and
/// `weights` are `[top_k]`, and `out` is `[hidden]`. The router matvec stays
/// in the engine; [`select_routed_experts`] owns the selection.
pub fn moe_block(
    block: &MoELayer,
    hidden: usize,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    scratch: &mut MoeScratch<'_>,
) -> Result<(), ForwardError> {
    moe_block_inner(block, hidden, x, quant_q16, quant_scales, scratch, false)
}

/// Runs one routed block when `scratch.indices[..top_k]` and
/// `scratch.weights[..top_k]` have already been populated (for example by an
/// on-device router). `scratch.logits` is unused.
pub fn moe_block_prerouted(
    block: &MoELayer,
    hidden: usize,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    scratch: &mut MoeScratch<'_>,
) -> Result<(), ForwardError> {
    moe_block_inner(block, hidden, x, quant_q16, quant_scales, scratch, true)
}

/// Reusable host scratch for evaluating a host-resident dense FFN layer
/// (used by CUDA dense-FFN offload to avoid per-token heap allocations).
pub struct DenseFfnHostScratch {
    pub(crate) up: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) act: Vec<f32>,
    pub(crate) quant_q16: Vec<i16>,
    pub(crate) quant_scales: Vec<f32>,
}

impl DenseFfnHostScratch {
    pub fn new(hidden: usize, intermediate: usize) -> Self {
        let blocks = hidden.max(intermediate).div_ceil(32).max(1);
        Self {
            up: vec![0.0; intermediate],
            gate: vec![0.0; intermediate],
            act: vec![0.0; intermediate],
            quant_q16: vec![0; blocks * 32],
            quant_scales: vec![0.0; blocks],
        }
    }

    pub(crate) fn ensure_rows(&mut self, rows: usize, hidden: usize, intermediate: usize) {
        let need = rows * intermediate;
        if self.up.len() < need {
            self.up.resize(need, 0.0);
        }
        if self.gate.len() < need {
            self.gate.resize(need, 0.0);
        }
        if self.act.len() < need {
            self.act.resize(need, 0.0);
        }
        let blocks = hidden.max(intermediate).div_ceil(32).max(1);
        if self.quant_q16.len() < blocks * 32 {
            self.quant_q16.resize(blocks * 32, 0);
        }
        if self.quant_scales.len() < blocks {
            self.quant_scales.resize(blocks, 0.0);
        }
    }
}

pub(crate) fn apply_gated_activation(
    act: &mut [f32],
    gate: &mut [f32],
    up: &mut [f32],
    use_gelu: bool,
    round_bf16_act: bool,
) {
    if round_bf16_act {
        round_bf16_in_place(up);
        round_bf16_in_place(gate);
        for i in 0..act.len() {
            let a = if use_gelu {
                exact_gelu_tanh_f64(gate[i])
            } else {
                exact_silu_f64(gate[i])
            };
            act[i] = round_bf16(round_bf16(a) * up[i]);
        }
    } else {
        if use_gelu {
            gelu_vec(act, gate);
        } else {
            silu_vec(act, gate);
        }
        for i in 0..act.len() {
            act[i] *= up[i];
        }
    }
}

/// Evaluates one host-resident dense gated FFN (`up`, `gate`, activation, `down`)
/// for a single `[hidden]` input vector.
#[allow(clippy::too_many_arguments)]
pub fn dense_ffn_host(
    out: &mut [f32],
    up_w: &Weight,
    gate_w: &Weight,
    down_w: &Weight,
    x: &[f32],
    use_gelu: bool,
    round_bf16_act: bool,
    scratch: &mut DenseFfnHostScratch,
) -> Result<(), ForwardError> {
    let ffn_len = up_w.rows();
    scratch.ensure_rows(1, x.len(), ffn_len);
    let up = &mut scratch.up[..ffn_len];
    let gate = &mut scratch.gate[..ffn_len];
    let act = &mut scratch.act[..ffn_len];
    matvec_group(
        [up, gate],
        [up_w, gate_w],
        x,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    apply_gated_activation(act, gate, up, use_gelu, round_bf16_act);
    matvec(
        out,
        down_w,
        act,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    if round_bf16_act {
        round_bf16_in_place(out);
    }
    Ok(())
}

fn moe_block_inner(
    block: &MoELayer,
    hidden: usize,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    scratch: &mut MoeScratch<'_>,
    prerouted: bool,
) -> Result<(), ForwardError> {
    let experts = block.experts.len();
    let top_k = block.top_k;
    let (intermediate, gate_up_len) = moe_scratch_widths(block);
    if experts == 0
        || hidden == 0
        || x.len() < hidden
        || (!prerouted && scratch.logits.len() < experts)
        || scratch.indices.len() < top_k
        || scratch.weights.len() < top_k
        || scratch.out.len() < hidden
        || scratch.act.len() < intermediate
        || scratch.expert_out.len() < hidden
        || scratch.up.len() < intermediate
        || scratch.gate.len() < intermediate
        || (gate_up_len > 0 && scratch.gate_up.len() < gate_up_len)
    {
        return Err(shape_error(
            "moe block",
            "scratch shorter than the block's shape",
        ));
    }
    let out = &mut scratch.out[..hidden];
    {
        let _t = profile::host_moe::scope(profile::host_moe::Phase::OutZero);
        out.fill(0.0);
    }

    if let Some(shared) = &block.shared {
        let _t = profile::host_moe::scope(profile::host_moe::Phase::CpuShared);
        let width = shared.intermediate;
        ffn_project(
            &mut scratch.expert_out[..hidden],
            &shared.up,
            &shared.gate,
            &shared.down,
            x,
            &mut scratch.up[..width],
            &mut scratch.gate[..width],
            &mut scratch.act[..width],
            block.activation,
            quant_q16,
            quant_scales,
        )?;
        gate_shared_output(
            &mut scratch.expert_out[..hidden],
            shared,
            x,
            quant_q16,
            quant_scales,
        )?;
        out.copy_from_slice(&scratch.expert_out[..hidden]);
    }

    if !prerouted {
        let _t = profile::host_moe::scope(profile::host_moe::Phase::Router);
        route_moe_token(
            block,
            &x[..hidden],
            &mut scratch.logits[..experts],
            &mut scratch.indices[..top_k],
            &mut scratch.weights[..top_k],
            quant_q16,
            quant_scales,
        )?;
    }

    match &block.experts {
        MoEExperts::Separate(expert_list) => {
            let limit = top_k.min(experts);
            if moe_separate_quant_batch(
                out,
                expert_list,
                &scratch.indices[..limit],
                &scratch.weights[..limit],
                &x[..hidden],
                block.activation,
                quant_q16,
                quant_scales,
            )? {
                return Ok(());
            }
            for slot in 0..limit {
                let expert_id = scratch.indices[slot];
                let weight = scratch.weights[slot];
                if weight == 0.0 || expert_id >= experts {
                    continue;
                }
                let expert = &expert_list[expert_id];
                let width = expert.up.rows();
                ffn_project(
                    &mut scratch.expert_out[..hidden],
                    &expert.up,
                    &expert.gate,
                    &expert.down,
                    x,
                    &mut scratch.up[..width],
                    &mut scratch.gate[..width],
                    &mut scratch.act[..width],
                    block.activation,
                    quant_q16,
                    quant_scales,
                )?;
                for (value, expert_value) in out.iter_mut().zip(&scratch.expert_out[..hidden]) {
                    *value += weight * expert_value;
                }
            }
            // A probe scores every expert, but the router can pass one over for
            // the whole sample text. Every expert in the layer reads this same
            // input, so an expert still missing rows runs here with its output
            // discarded and its matvec inputs kept as off-route rows. Outside a
            // capture `wants_off_route` is false and nothing runs.
            for expert in expert_list {
                if !(crate::taps::wants_off_route(expert.up.name())
                    || crate::taps::wants_off_route(expert.gate.name())
                    || crate::taps::wants_off_route(expert.down.name()))
                {
                    continue;
                }
                let _tier = crate::taps::OffRoute::begin();
                let width = expert.up.rows();
                ffn_project(
                    &mut scratch.expert_out[..hidden],
                    &expert.up,
                    &expert.gate,
                    &expert.down,
                    x,
                    &mut scratch.up[..width],
                    &mut scratch.gate[..width],
                    &mut scratch.act[..width],
                    block.activation,
                    quant_q16,
                    quant_scales,
                )?;
            }
        }
        MoEExperts::Stacked(stacked) => {
            let width = stacked.intermediate;
            let mut active: [(usize, f32); mantle_ops::MAX_TOP_K] =
                [(0, 0.0); mantle_ops::MAX_TOP_K];
            let mut active_len = 0usize;
            let limit = top_k.min(experts);
            let track_stacked = crate::taps::is_stacked_wanted(&stacked.gate_up_name)
                || crate::taps::is_stacked_wanted(&stacked.down_name);
            let batchable = !crate::taps::is_active()
                && matches!(
                    (&stacked.gate_up, &stacked.down),
                    (StackedMat::Native(_), StackedMat::Native(_))
                        | (StackedMat::Quant(_), StackedMat::Quant(_))
                );
            if limit <= active.len() && batchable {
                for slot in 0..limit {
                    let expert_id = scratch.indices[slot];
                    let weight = scratch.weights[slot];
                    if weight != 0.0 && expert_id < experts {
                        active[active_len] = (expert_id, weight);
                        active_len += 1;
                    }
                }
            }

            if active_len >= 2 {
                match (&stacked.gate_up, &stacked.down) {
                    (StackedMat::Native(gu_native), StackedMat::Native(dn_native)) => {
                        moe_stacked_native_batch(
                            out,
                            gu_native,
                            dn_native,
                            &active[..active_len],
                            &x[..hidden],
                            width,
                            hidden,
                            stacked.rows,
                            block.activation,
                        )?;
                        return Ok(());
                    }
                    (StackedMat::Quant(gu_quant), StackedMat::Quant(dn_quant)) => {
                        moe_stacked_quant_batch(
                            out,
                            gu_quant,
                            dn_quant,
                            &active[..active_len],
                            &x[..hidden],
                            width,
                            hidden,
                            stacked.rows,
                            block.activation,
                            quant_q16,
                            quant_scales,
                        )?;
                        return Ok(());
                    }
                    _ => {}
                }
            }

            let mut visited = if track_stacked {
                vec![false; experts]
            } else {
                Vec::new()
            };
            for slot in 0..limit {
                let expert_id = scratch.indices[slot];
                let weight = scratch.weights[slot];
                if weight == 0.0 || expert_id >= experts {
                    continue;
                }
                if track_stacked {
                    visited[expert_id] = true;
                }
                crate::taps::record_stacked(&stacked.gate_up_name, expert_id, &x[..hidden]);
                stacked_matvec(
                    &mut scratch.gate_up[..2 * width],
                    &stacked.gate_up,
                    expert_id,
                    &x[..hidden],
                    "moe gate/up",
                    quant_q16,
                    quant_scales,
                )?;
                for unit in 0..width {
                    let (g, u) = stacked.rows.gate_up_index(unit, width);
                    scratch.act[unit] =
                        activated(scratch.gate_up[g], scratch.gate_up[u], block.activation);
                }
                crate::taps::record_stacked(&stacked.down_name, expert_id, &scratch.act[..width]);
                stacked_matvec(
                    &mut scratch.expert_out[..hidden],
                    &stacked.down,
                    expert_id,
                    &scratch.act[..width],
                    "moe down",
                    quant_q16,
                    quant_scales,
                )?;
                for (value, expert_value) in out.iter_mut().zip(&scratch.expert_out[..hidden]) {
                    *value += weight * expert_value;
                }
            }
            if track_stacked {
                for (expert, seen) in visited.iter().enumerate() {
                    if *seen {
                        continue;
                    }
                    let wants_gu =
                        crate::taps::wants_stacked_off_route(&stacked.gate_up_name, expert);
                    let wants_dn = crate::taps::wants_stacked_off_route(&stacked.down_name, expert);
                    if !(wants_gu || wants_dn) {
                        continue;
                    }
                    let _tier = crate::taps::OffRoute::begin();
                    crate::taps::record_stacked(&stacked.gate_up_name, expert, &x[..hidden]);
                    if wants_dn {
                        stacked_matvec(
                            &mut scratch.gate_up[..2 * width],
                            &stacked.gate_up,
                            expert,
                            &x[..hidden],
                            "moe gate/up",
                            quant_q16,
                            quant_scales,
                        )?;
                        for unit in 0..width {
                            let (g, u) = stacked.rows.gate_up_index(unit, width);
                            scratch.act[unit] =
                                activated(scratch.gate_up[g], scratch.gate_up[u], block.activation);
                        }
                        crate::taps::record_stacked(
                            &stacked.down_name,
                            expert,
                            &scratch.act[..width],
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// `row · x` for the grouped prefill path.
///
/// This is [`mantle_ops::dot`], so a grouped row and a per-token row reduce in
/// the same order: the two paths differ only in how many times the weight row
/// is decoded.
fn dot_f32(row: &[f32], x: &[f32]) -> f32 {
    mantle_ops::dot(row, x)
}

/// Decodes one row of a native expert payload to `f32`, exactly: no block is
/// rounded on the way in.
///
/// `codes` and `scales` must be that row's slices from
/// [`NativeExpertMat::expert_slices`], so the block walk is whole.
fn decode_native_expert_row(
    format: ExpertFormat,
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    out: &mut [f32],
) {
    match format {
        ExpertFormat::NvFp4 => {
            for (block, &scale_byte) in scales.iter().enumerate() {
                let scale = e4m3_to_f32(scale_byte) * factor;
                let bytes = &codes[block * 8..block * 8 + 8];
                let values = &mut out[block * 16..block * 16 + 16];
                for (pair, &byte) in bytes.iter().enumerate() {
                    values[pair * 2] = E2M1_VALUES[usize::from(byte & 0x0F)] * scale;
                    values[pair * 2 + 1] = E2M1_VALUES[usize::from(byte >> 4)] * scale;
                }
            }
        }
        ExpertFormat::MxFp8 => {
            for (block, &scale_byte) in scales.iter().enumerate() {
                let scale = e8m0_to_f32(scale_byte);
                let bytes = &codes[block * 32..block * 32 + 32];
                for (value, &byte) in out[block * 32..block * 32 + 32].iter_mut().zip(bytes) {
                    *value = e4m3_to_f32(byte) * scale;
                }
            }
        }
    }
}

/// Computes CCA Q, K, and V for one token without mutating `cca`'s stored
/// history, writing raw `[q_proj, k_proj]` into `zaya.qk_raw` and the current
/// token's `v_proj_delayed` into `zaya.v_delayed` so the caller can advance or
/// discard state explicitly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zaya_cca_project_into(
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    wq: &Weight,
    wk: &Weight,
    cca: &CcaLayer,
    x: &[f32],
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    qk_history: &[f32],
    delayed_v_prev: &[f32],
    zaya: &mut ZayaScratch,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let q_dim = n_head * head_dim;
    let kv_stride = kv_heads * head_dim;
    let qk_dim = q_dim + kv_stride;
    let half_v = cca.delayed_v_dim;

    matvec(&mut q[..q_dim], wq, x, quant_q16, quant_scales)?;
    matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
    matvec(
        &mut v[..half_v],
        &cca.v_proj_current,
        x,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut zaya.v_delayed[..half_v],
        &cca.v_proj_delayed,
        x,
        quant_q16,
        quant_scales,
    )?;

    zaya.qk_raw[..q_dim].copy_from_slice(&q[..q_dim]);
    zaya.qk_raw[q_dim..qk_dim].copy_from_slice(&k[..kv_stride]);

    cca_qk_residual(
        &mut zaya.q_res[..q_dim],
        &mut zaya.k_res[..kv_stride],
        &q[..q_dim],
        &k[..kv_stride],
        n_head,
        kv_heads,
        head_dim,
    );

    let conv_params = CcaConvParams {
        num_heads: n_head + kv_heads,
        head_dim,
        depthwise_kernel: cca.cca_time0,
        grouped_kernel: cca.cca_time1,
        dw_weight: &cca.conv_qk_depthwise_weight,
        dw_bias: &cca.conv_qk_depthwise_bias.values,
        grp_weight: &cca.conv_qk_grouped_weight,
        grp_bias: &cca.conv_qk_grouped_bias.values,
    };
    cca_qk_conv_step(
        &mut zaya.qk_conv[..qk_dim],
        qk_history,
        &zaya.qk_raw[..qk_dim],
        &conv_params,
        &mut zaya.conv_mid[..cca.cca_time1 * qk_dim],
    );

    for i in 0..q_dim {
        q[i] = zaya.qk_conv[i] + zaya.q_res[i];
    }
    for i in 0..kv_stride {
        k[i] = zaya.qk_conv[q_dim + i] + zaya.k_res[i];
    }
    v[half_v..kv_stride].copy_from_slice(&delayed_v_prev[..half_v]);

    l2_qk_norm(
        &mut q[..q_dim],
        &mut k[..kv_stride],
        n_head,
        kv_heads,
        head_dim,
        &cca.qk_norm_temp.values,
        f32::EPSILON,
    );
    Ok(())
}

/// Evaluates one ZAYA cross-layer EDA router + top-1 skip-expert MoE block on
/// `x`, updating `prev_router_state` in place for the next layer and writing
/// the block output to `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zaya_moe_step(
    out: &mut [f32],
    block: &ZayaMoeLayer,
    x: &[f32],
    eps: f32,
    prev_router_state: &mut [f32],
    router_tmp1: &mut [f32],
    router_tmp2: &mut [f32],
    router_logits: &mut [f32],
    expert_gate_up: &mut [f32],
    ffn_act: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let hidden = x.len();
    let r = &block.router;
    let rh = r.router_hidden;
    let num_experts = block.experts.experts;
    let classes = num_experts + 1;

    matvec(
        &mut router_tmp1[..rh],
        &r.down_proj,
        x,
        quant_q16,
        quant_scales,
    )?;
    add(&mut router_tmp1[..rh], &r.down_bias.values);
    if let Some(scale) = &r.states_scale {
        for i in 0..rh {
            router_tmp1[i] += prev_router_state[i] * scale.values[i];
        }
    }
    prev_router_state[..rh].copy_from_slice(&router_tmp1[..rh]);

    rms_norm(
        &mut router_tmp2[..rh],
        &router_tmp1[..rh],
        &r.mlp_norm.values,
        eps,
    );
    matvec(
        &mut router_tmp1[..rh],
        &r.fc1,
        &router_tmp2[..rh],
        quant_q16,
        quant_scales,
    )?;
    for i in 0..rh {
        router_tmp1[i] = gelu_exact(router_tmp1[i] + r.fc1_bias.values[i]);
    }
    matvec(
        &mut router_tmp2[..rh],
        &r.fc2,
        &router_tmp1[..rh],
        quant_q16,
        quant_scales,
    )?;
    for i in 0..rh {
        router_tmp2[i] = gelu_exact(router_tmp2[i] + r.fc2_bias.values[i]);
    }
    matvec(
        &mut router_logits[..classes],
        &r.out_proj,
        &router_tmp2[..rh],
        quant_q16,
        quant_scales,
    )?;

    let (selected, weight) = select_top1_biased_softmax_with_skip(
        &router_logits[..classes],
        &r.balancing_biases.values,
        num_experts,
    )
    .map_err(|msg| shape_error(r.out_proj.name(), msg))?;

    let width = block.experts.intermediate;
    let selected_expert = selected;
    if let Some(expert_id) = selected_expert {
        crate::taps::record_stacked(&block.experts.gate_up_name, expert_id, x);
        stacked_matvec(
            &mut expert_gate_up[..2 * width],
            &block.experts.gate_up,
            expert_id,
            x,
            "zaya moe gate/up",
            quant_q16,
            quant_scales,
        )?;
        for (unit, dst) in ffn_act.iter_mut().enumerate().take(width) {
            let (g, u) = block.experts.rows.gate_up_index(unit, width);
            *dst = exact_silu(expert_gate_up[g]) * expert_gate_up[u];
        }
        crate::taps::record_stacked(&block.experts.down_name, expert_id, &ffn_act[..width]);
        stacked_matvec(
            &mut out[..hidden],
            &block.experts.down,
            expert_id,
            &ffn_act[..width],
            "zaya moe down",
            quant_q16,
            quant_scales,
        )?;
        for value in &mut out[..hidden] {
            *value *= weight;
        }
    } else {
        out[..hidden].fill(0.0);
    }
    let track_stacked = crate::taps::is_stacked_wanted(&block.experts.gate_up_name)
        || crate::taps::is_stacked_wanted(&block.experts.down_name);
    if track_stacked {
        for expert in 0..num_experts {
            if selected_expert == Some(expert) {
                continue;
            }
            let wants_gu =
                crate::taps::wants_stacked_off_route(&block.experts.gate_up_name, expert);
            let wants_dn = crate::taps::wants_stacked_off_route(&block.experts.down_name, expert);
            if !(wants_gu || wants_dn) {
                continue;
            }
            let _tier = crate::taps::OffRoute::begin();
            crate::taps::record_stacked(&block.experts.gate_up_name, expert, x);
            if wants_dn {
                stacked_matvec(
                    &mut expert_gate_up[..2 * width],
                    &block.experts.gate_up,
                    expert,
                    x,
                    "zaya moe gate/up",
                    quant_q16,
                    quant_scales,
                )?;
                for (unit, dst) in ffn_act.iter_mut().enumerate().take(width) {
                    let (g, u) = block.experts.rows.gate_up_index(unit, width);
                    *dst = exact_silu(expert_gate_up[g]) * expert_gate_up[u];
                }
                crate::taps::record_stacked(&block.experts.down_name, expert, &ffn_act[..width]);
            }
        }
    }
    Ok(())
}

fn zaya_moe_layer(
    instance: &Instance,
    scratch: &mut Scratch,
    index: usize,
    eps: f32,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let Some(block) = &instance.layers[index].zaya_moe else {
        return Err(shape_error(
            &format!("layer {index} zaya_moe"),
            "missing ZAYA MoE block",
        ));
    };
    let Scratch {
        norm,
        norm2,
        ffn_act,
        quant_q16,
        quant_scales,
        zaya,
        ..
    } = scratch;
    zaya_moe_step(
        &mut norm2[..hidden],
        block,
        &norm[..hidden],
        eps,
        &mut zaya.router_state,
        &mut zaya.router_tmp1,
        &mut zaya.router_tmp2,
        &mut zaya.router_logits,
        &mut zaya.expert_gate_up,
        ffn_act,
        quant_q16,
        quant_scales,
    )
}

fn stacked_quant_blocks(mat: &StackedMat) -> Result<usize, ForwardError> {
    Ok(match mat {
        StackedMat::Quant(quant) => quant.cols.div_ceil(32),
        StackedMat::Dense(_) | StackedMat::Native(_) => 0,
    })
}

/// The quantised-activation scratch the block's dense weights need, as
/// `(q16 length, scale count)`.
pub(crate) fn moe_quant_scratch(block: &MoELayer) -> Result<(usize, usize), ForwardError> {
    let mut blocks = quant_blocks_of(&block.router)?;
    if let Some(shared) = &block.shared {
        for weight in [&shared.up, &shared.gate, &shared.down]
            .into_iter()
            .chain(shared.output_gate.as_ref())
        {
            blocks = blocks.max(quant_blocks_of(weight)?);
        }
    }
    match &block.experts {
        MoEExperts::Stacked(stacked) => {
            for mat in [&stacked.gate_up, &stacked.down] {
                if let StackedMat::Quant(quant) = mat {
                    blocks = blocks.max(quant.cols.div_ceil(32));
                }
            }
        }
        MoEExperts::Separate(experts) => {
            for expert in experts {
                for weight in [&expert.up, &expert.gate, &expert.down] {
                    blocks = blocks.max(quant_blocks_of(weight)?);
                }
            }
        }
    }
    Ok((blocks * 32, blocks))
}

/// Runs a routed block over `seq` rows of `xs`, which is `seq * hidden`
/// row-major.
///
/// Router and selection stay per token, while routed experts execute once per
/// distinct active expert across all tokens in the chunk (per-expert parallel
/// over `MoEExperts::Separate`, stacked `BF16`/`F16`/`F32`, stacked quantized
/// `nq*`/`q*`, and stacked native `NVFP4`/`MXFP8`). When an activation capture
/// session is open (`taps::is_active()`), or for mixed/non-batchable stacked
/// expert layouts, falls back to the per-token [`moe_block`] loop so off-route
/// rows are preserved verbatim.
pub fn moe_block_seq(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
) -> Result<(), ForwardError> {
    if hidden == 0 || xs.is_empty() || !xs.len().is_multiple_of(hidden) || out.len() != xs.len() {
        return Err(shape_error(
            "moe block sequence",
            "input and output must be whole hidden rows",
        ));
    }
    let seq = xs.len() / hidden;
    let experts = block.experts.len();
    let top_k = block.top_k;
    let limit = top_k.min(experts);
    let (quant_q16_len, quant_scales_len) = moe_quant_scratch(block)?;
    let mut quant_q16 = vec![0i16; quant_q16_len];
    let mut quant_scales = vec![0.0f32; quant_scales_len];

    let grouped = moe_grouped_kind(block);

    let Some(grouped) = grouped else {
        let (intermediate, gate_up_len) = moe_scratch_widths(block);
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; limit.max(1)];
        let mut weights = vec![0.0f32; limit.max(1)];
        let mut expert_out = vec![0.0f32; hidden];
        let mut gate_up_buf = vec![0.0f32; gate_up_len.max(1)];
        let mut act = vec![0.0f32; intermediate.max(1)];
        let mut up = vec![0.0f32; intermediate.max(1)];
        let mut gate = vec![0.0f32; intermediate.max(1)];
        let mut row_out = vec![0.0f32; hidden];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut row_out,
            gate_up: &mut gate_up_buf,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        for position in 0..seq {
            let range = position * hidden..(position + 1) * hidden;
            moe_block(
                block,
                hidden,
                &xs[range.clone()],
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )?;
            out[range].copy_from_slice(&scratch.out[..hidden]);
        }
        return Ok(());
    };

    let selections = prepare_moe_seq(block, hidden, xs, out, &mut quant_q16, &mut quant_scales)?;
    run_moe_grouped(grouped, block, out, xs, hidden, &selections)
}

fn prepare_moe_seq(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<Vec<(usize, usize, f32)>, ForwardError> {
    if let Some(shared) = &block.shared {
        run_moe_shared_seq(
            shared,
            hidden,
            xs,
            out,
            block.activation,
            quant_q16,
            quant_scales,
        )?;
    } else {
        out.fill(0.0);
    }
    route_moe_seq(
        block,
        hidden,
        xs,
        block.top_k.min(block.experts.len()),
        quant_q16,
        quant_scales,
    )
}

/// Runs stacked calibration with backend projections over expert-grouped rows.
/// Each projection receives (expert, token, route weight) and contiguous input/output slabs.
pub fn capture_stacked_moe(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    gate_up: impl FnOnce(&[(usize, usize, f32)], &[f32], &mut [f32]) -> Result<(), String>,
    down: impl FnOnce(&[(usize, usize, f32)], &[f32], &mut [f32]) -> Result<(), String>,
) -> Result<(), ForwardError> {
    use crate::taps;
    let MoEExperts::Stacked(stack) = &block.experts else {
        return Err(shape_error("capture", "expected stacked experts"));
    };
    let width = stack.intermediate;
    if hidden == 0
        || width == 0
        || xs.is_empty()
        || !xs.len().is_multiple_of(hidden)
        || out.len() != xs.len()
    {
        return Err(shape_error(
            "capture",
            "invalid stacked projection dimensions",
        ));
    }
    let (q, s) = moe_quant_scratch(block)?;
    let mut slots = prepare_moe_seq(block, hidden, xs, out, &mut vec![0; q], &mut vec![0.0; s])?;
    let routed = slots.len();
    // Only experts missed by the whole batch need off-route inputs. Their
    // outputs never enter the down projection or the residual.
    for expert in 0..stack.experts {
        if slots[..routed]
            .binary_search_by_key(&expert, |s| s.0)
            .is_ok()
        {
            continue;
        }
        let need = taps::stacked_off_route_remaining(&stack.gate_up_name, expert)
            .max(taps::stacked_off_route_remaining(&stack.down_name, expert));
        slots.extend((0..need.min(xs.len() / hidden)).map(|pos| (expert, pos, 0.0)));
    }
    if slots.is_empty() {
        return Ok(());
    }
    let slab_len = |cols: usize| {
        slots
            .len()
            .checked_mul(cols)
            .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| shape_error("capture", "expert slab size overflow"))
    };
    let mut inputs = Vec::with_capacity(slab_len(hidden)?);
    gather_expert_rows(&mut inputs, xs, &slots, hidden);
    let mut gu = vec![0.0; slab_len(width.saturating_mul(2))?];
    gate_up(&slots, &inputs, &mut gu).map_err(|e| shape_error(&stack.gate_up_name, e))?;
    let mut act = vec![0.0; slots.len() * width];
    activate_stacked_gate_up(
        &mut act,
        &gu,
        stack.rows,
        width,
        slots.len(),
        block.activation,
    );
    for (i, &(expert, _, _)) in slots.iter().enumerate() {
        let _tier = (i >= routed).then(taps::OffRoute::begin);
        taps::record_stacked(
            &stack.gate_up_name,
            expert,
            &inputs[i * hidden..(i + 1) * hidden],
        );
        taps::record_stacked(&stack.down_name, expert, &act[i * width..(i + 1) * width]);
    }
    if routed > 0 {
        inputs.truncate(routed * hidden);
        down(&slots[..routed], &act[..routed * width], &mut inputs)
            .map_err(|e| shape_error(&stack.down_name, e))?;
        accumulate_expert_slab(out, &slots[..routed], &inputs, hidden);
    }
    Ok(())
}

/// Adds the routed experts' contributions for `selections` to `out`, which
/// holds `xs.len() / hidden` rows, without routing: each selection is
/// `(expert, row, weight)`, sorted by expert and then row. The shared expert
/// is not run.
///
/// This is the half of [`moe_block_seq`] after the router, for a caller that
/// routed elsewhere and evaluates only some experts here. Returns `Ok(false)`,
/// leaving `out` untouched, when the layer's expert layout has no grouped
/// kernel; such a caller must evaluate those experts another way.
pub fn moe_routed_rows(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    selections: &[(usize, usize, f32)],
) -> Result<bool, ForwardError> {
    if hidden == 0 || !xs.len().is_multiple_of(hidden) || out.len() != xs.len() {
        return Err(shape_error(
            "moe routed rows",
            "input and output must be whole hidden rows",
        ));
    }
    let rows = xs.len() / hidden;
    let experts = block.experts.len();
    if let Some(&(expert, row, _)) = selections
        .iter()
        .find(|&&(expert, row, _)| expert >= experts || row >= rows)
    {
        return Err(shape_error(
            "moe routed rows",
            format!(
                "selection (expert {expert}, row {row}) outside {experts} experts and {rows} rows"
            ),
        ));
    }
    if !selections.is_sorted_by_key(|&(expert, row, _)| (expert, row)) {
        return Err(shape_error(
            "moe routed rows",
            "selections must be sorted by expert, then row",
        ));
    }
    let Some(grouped) = moe_grouped_kind(block) else {
        return Ok(false);
    };
    run_moe_grouped(grouped, block, out, xs, hidden, selections)?;
    Ok(true)
}

/// Whether [`moe_routed_rows`] can evaluate `block`'s experts right now: the
/// layout has a grouped kernel and no activation capture is open.
pub fn moe_routed_rows_supported(block: &MoELayer) -> bool {
    moe_grouped_kind(block).is_some()
}

enum GroupedKind<'a> {
    Separate(&'a [crate::runtime::MoEExpert]),
    DenseStacked(&'a crate::runtime::StackedExperts, &'a Mat, &'a Mat),
    QuantStacked(&'a crate::runtime::StackedExperts, &'a Mat, &'a Mat),
    NativeStacked(
        &'a crate::runtime::StackedExperts,
        &'a NativeExpertMat,
        &'a NativeExpertMat,
    ),
}

/// The grouped kernel family for `block`'s experts, or `None` when an
/// activation capture is open or the stacked layout mixes dtypes the batched
/// kernels cannot take, in which case the per-token path must run.
fn moe_grouped_kind(block: &MoELayer) -> Option<GroupedKind<'_>> {
    if crate::taps::is_active() {
        None
    } else {
        match &block.experts {
            MoEExperts::Separate(expert_list) => Some(GroupedKind::Separate(expert_list)),
            MoEExperts::Stacked(stacked) => match (&stacked.gate_up, &stacked.down) {
                (StackedMat::Native(gate_up), StackedMat::Native(down)) => {
                    Some(GroupedKind::NativeStacked(stacked.as_ref(), gate_up, down))
                }
                (StackedMat::Dense(gate_up), StackedMat::Dense(down))
                    if matches!(gate_up.dtype, DType::F32 | DType::F16 | DType::BF16)
                        && matches!(down.dtype, DType::F32 | DType::F16 | DType::BF16) =>
                {
                    Some(GroupedKind::DenseStacked(stacked.as_ref(), gate_up, down))
                }
                (StackedMat::Quant(gate_up), StackedMat::Quant(down))
                    if can_batch_quant(&mat_quant_mat(gate_up))
                        && can_batch_quant(&mat_quant_mat(down)) =>
                {
                    Some(GroupedKind::QuantStacked(stacked.as_ref(), gate_up, down))
                }
                _ => None,
            },
        }
    }
}

fn run_moe_grouped(
    grouped: GroupedKind<'_>,
    block: &MoELayer,
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    let experts = block.experts.len();
    match grouped {
        GroupedKind::Separate(expert_list) => {
            run_moe_separate_grouped(out, xs, hidden, expert_list, block.activation, selections)
        }
        GroupedKind::DenseStacked(stacked, gate_up, down) => run_moe_dense_stacked_grouped(
            out,
            xs,
            hidden,
            experts,
            stacked,
            gate_up,
            down,
            block.activation,
            selections,
        ),
        GroupedKind::QuantStacked(stacked, gate_up_mat, down_mat) => run_moe_quant_grouped(
            out,
            xs,
            hidden,
            experts,
            stacked,
            gate_up_mat,
            down_mat,
            mat_quant_mat(gate_up_mat),
            mat_quant_mat(down_mat),
            block.activation,
            selections,
        ),
        GroupedKind::NativeStacked(stacked, gate_up, down) => run_moe_native_grouped(
            out,
            xs,
            hidden,
            stacked,
            gate_up,
            down,
            selections,
            block.activation,
        ),
    }
}

fn mat_quant_mat(mat: &Mat) -> QuantMat<'_> {
    QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: None,
        packed4x8: None,
    }
}

fn run_moe_shared_seq(
    shared: &MoEShared,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let seq = xs.len() / hidden;
    let sw = shared.intermediate;
    let mut up = vec![0.0f32; seq * sw];
    let mut gate = vec![0.0f32; seq * sw];
    let mut act = vec![0.0f32; seq * sw];
    crate::prefill::project_batch(&mut up, &shared.up, xs, seq, quant_q16, quant_scales)?;
    crate::prefill::project_batch(&mut gate, &shared.gate, xs, seq, quant_q16, quant_scales)?;
    for ((dst, &g), &u) in act.iter_mut().zip(&gate).zip(&up) {
        *dst = activated(g, u, activation);
    }
    crate::prefill::project_batch(out, &shared.down, &act, seq, quant_q16, quant_scales)?;
    if let Some(output_gate) = &shared.output_gate {
        let mut gate_logits = vec![0.0f32; seq * output_gate.rows()];
        crate::prefill::project_batch(
            &mut gate_logits,
            output_gate,
            xs,
            seq,
            quant_q16,
            quant_scales,
        )?;
        let rows = output_gate.rows();
        if rows == 0 {
            return Err(shape_error(output_gate.name(), "empty shared expert gate"));
        }
        for (pos, chunk) in out.chunks_exact_mut(hidden).enumerate() {
            let scale = mantle_ops::exact_sigmoid(gate_logits[pos * rows]);
            for value in chunk {
                *value *= scale;
            }
        }
    }
    Ok(())
}

fn route_moe_seq(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    limit: usize,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<Vec<(usize, usize, f32)>, ForwardError> {
    let seq = xs.len() / hidden;
    let experts = block.experts.len();
    let mut all_logits = vec![0.0f32; seq * experts];
    crate::prefill::project_batch(
        &mut all_logits,
        &block.router,
        xs,
        seq,
        quant_q16,
        quant_scales,
    )?;
    let mut indices = vec![0usize; limit.max(1)];
    let mut weights = vec![0.0f32; limit.max(1)];
    let mut selections: Vec<(usize, usize, f32)> = Vec::with_capacity(seq * limit);
    for (position, row_logits) in all_logits.chunks_exact_mut(experts).enumerate() {
        select_routed_experts(
            row_logits,
            &block.expert_bias.values,
            block.top_k,
            block.route_scale,
            block.norm_eps,
            block.router_score,
            &mut indices[..limit],
            &mut weights[..limit],
        )
        .map_err(|message| shape_error("moe router", &message))?;
        for slot in 0..limit {
            let (expert, weight) = (indices[slot], weights[slot]);
            if weight != 0.0 && expert < experts {
                selections.push((expert, position, weight));
            }
        }
    }
    // Visiting order, so the output does not depend on the router's tie order.
    selections.sort_unstable_by_key(|&(expert, position, _)| (expert, position));
    Ok(selections)
}

fn check_stacked_mat_shapes(
    gate_up: &Mat,
    down: &Mat,
    experts: usize,
    width: usize,
    hidden: usize,
) -> Result<(), ForwardError> {
    let gu_rows = 2 * width;
    if gate_up.cols != hidden || gate_up.rows < experts * gu_rows {
        return Err(shape_error(
            "moe gate/up",
            format!(
                "expected at least [{}, {hidden}], got [{}, {}]",
                experts * gu_rows,
                gate_up.rows,
                gate_up.cols
            ),
        ));
    }
    if down.cols != width || down.rows < experts * hidden {
        return Err(shape_error(
            "moe down",
            format!(
                "expected at least [{}, {width}], got [{}, {}]",
                experts * hidden,
                down.rows,
                down.cols
            ),
        ));
    }
    Ok(())
}

fn gather_expert_rows(
    dst: &mut Vec<f32>,
    xs: &[f32],
    group: &[(usize, usize, f32)],
    hidden: usize,
) {
    let need = group.len() * hidden;
    if dst.len() < need {
        dst.resize(need, 0.0);
    }
    for (slot, &(_, position, _)) in group.iter().enumerate() {
        dst[slot * hidden..(slot + 1) * hidden]
            .copy_from_slice(&xs[position * hidden..(position + 1) * hidden]);
    }
}

fn activate_stacked_gate_up(
    act: &mut [f32],
    gate_up: &[f32],
    rows_order: StackedRows,
    width: usize,
    slots: usize,
    activation: MoEActivation,
) {
    let gu_rows = 2 * width;
    for slot in 0..slots {
        let gu_row = &gate_up[slot * gu_rows..(slot + 1) * gu_rows];
        let act_row = &mut act[slot * width..(slot + 1) * width];
        for (unit, value) in act_row.iter_mut().enumerate() {
            let (g, u) = rows_order.gate_up_index(unit, width);
            *value = activated(gu_row[g], gu_row[u], activation);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_moe_quant_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    experts: usize,
    stacked: &crate::runtime::StackedExperts,
    gate_up_mat: &Mat,
    down_mat: &Mat,
    gu_qm: QuantMat<'_>,
    dn_qm: QuantMat<'_>,
    activation: MoEActivation,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    let width = stacked.intermediate;
    let gu_rows = 2 * width;
    check_stacked_mat_shapes(gate_up_mat, down_mat, experts, width, hidden)?;

    if selections.is_empty() {
        return Ok(());
    }
    struct QuantGroupScratch {
        x: Vec<f32>,
        gate_up: Vec<f32>,
        act: Vec<f32>,
        gu_act: Nq4ActBatch,
        dn_act: Nq4ActBatch,
    }
    thread_local! {
        #[allow(clippy::missing_const_for_thread_local)]
        static DOWN_SLAB: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        static XS_ACT_BATCH: std::cell::RefCell<Nq4ActBatch> =
            const { std::cell::RefCell::new(Nq4ActBatch::new()) };
        #[allow(clippy::missing_const_for_thread_local)]
        static QUANT_GROUP_SCRATCH: std::cell::RefCell<QuantGroupScratch> =
            const { std::cell::RefCell::new(QuantGroupScratch {
                x: Vec::new(),
                gate_up: Vec::new(),
                act: Vec::new(),
                gu_act: Nq4ActBatch::new(),
                dn_act: Nq4ActBatch::new(),
            }) };
    }
    let seq = xs.len() / hidden;
    let gu_prequant = can_nq4_prequant(&gu_qm);
    let dn_prequant = can_nq4_prequant(&dn_qm);
    let need_slab = selections.len() * hidden;
    DOWN_SLAB.with(|slab_cell| {
        let mut down_slab_vec = slab_cell.borrow_mut();
        if down_slab_vec.len() < need_slab {
            down_slab_vec.resize(need_slab, 0.0);
        }
        let down_slab = &mut down_slab_vec[..need_slab];
        let mut work = partition_expert_work(selections, down_slab, hidden);
        // Sort ascending so `pop()` hands the largest-batch experts to fast cores first (LPT).
        work.sort_unstable_by_key(|&(_, group, _)| group.len());
        let total_experts = work.len();

        parallel::init();
        let workers = rayon::current_num_threads().max(1).min(total_experts);
        let queue = std::sync::Mutex::new(work);
        XS_ACT_BATCH.with(|xs_cell| {
            let mut xs_batch = xs_cell.borrow_mut();
            if gu_prequant {
                xs_batch.quantize_rows(xs, seq, hidden, seq >= 4);
            }
            let xs_ref = &*xs_batch;
            (0..workers).into_par_iter().for_each(|_| {
                QUANT_GROUP_SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let buf = &mut *guard;
                    loop {
                        let item = queue.lock().expect("expert queue poisoned").pop();
                        let Some((expert, group, dst)) = item else {
                            break;
                        };
                        let rows = group.len();
                        if buf.gate_up.len() < rows * gu_rows {
                            buf.gate_up.resize(rows * gu_rows, 0.0);
                        }
                        if buf.act.len() < rows * width {
                            buf.act.resize(rows * width, 0.0);
                        }
                        if gu_prequant {
                            buf.gu_act.gather_from_selections(xs_ref, group);
                            let ok = matmat_nq4_prequant(
                                &mut buf.gate_up[..rows * gu_rows],
                                &gu_qm,
                                expert * gu_rows,
                                gu_rows,
                                &buf.gu_act,
                            );
                            debug_assert!(ok);
                        } else {
                            gather_expert_rows(&mut buf.x, xs, group, hidden);
                            matmat_quant_rows_serial(
                                &mut buf.gate_up[..rows * gu_rows],
                                &gu_qm,
                                expert * gu_rows,
                                gu_rows,
                                &buf.x[..rows * hidden],
                                rows,
                            );
                        }
                        activate_stacked_gate_up(
                            &mut buf.act[..rows * width],
                            &buf.gate_up[..rows * gu_rows],
                            stacked.rows,
                            width,
                            rows,
                            activation,
                        );
                        if dn_prequant {
                            buf.dn_act
                                .quantize_rows(&buf.act[..rows * width], rows, width, false);
                            let ok = matmat_nq4_prequant(
                                dst,
                                &dn_qm,
                                expert * hidden,
                                hidden,
                                &buf.dn_act,
                            );
                            debug_assert!(ok);
                        } else {
                            matmat_quant_rows_serial(
                                dst,
                                &dn_qm,
                                expert * hidden,
                                hidden,
                                &buf.act[..rows * width],
                                rows,
                            );
                        }
                    }
                });
            });
        });

        accumulate_expert_slab(out, selections, down_slab, hidden);
    });
    Ok(())
}

fn accumulate_expert_slab(
    out: &mut [f32],
    selections: &[(usize, usize, f32)],
    down_slab: &[f32],
    hidden: usize,
) {
    for (&(_, position, weight), src) in selections.iter().zip(down_slab.chunks_exact(hidden)) {
        let base = position * hidden;
        for (dst, &val) in out[base..base + hidden].iter_mut().zip(src) {
            *dst += weight * val;
        }
    }
}

type ExpertWorkGroup<'a> = (usize, &'a [(usize, usize, f32)], &'a mut [f32]);

fn partition_expert_work<'a>(
    selections: &'a [(usize, usize, f32)],
    down_slab: &'a mut [f32],
    hidden: usize,
) -> Vec<ExpertWorkGroup<'a>> {
    let mut work = Vec::new();
    let mut rem = down_slab;
    let mut start = 0usize;
    while start < selections.len() {
        let expert = selections[start].0;
        let mut end = start + 1;
        while end < selections.len() && selections[end].0 == expert {
            end += 1;
        }
        let (head, tail) = rem.split_at_mut((end - start) * hidden);
        work.push((expert, &selections[start..end], head));
        rem = tail;
        start = end;
    }
    work
}

fn run_moe_separate_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    expert_list: &[crate::runtime::MoEExpert],
    activation: MoEActivation,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    if selections.is_empty() {
        return Ok(());
    }
    let mut quant_blocks = hidden.div_ceil(32).max(1);
    for expert in expert_list {
        for weight in [&expert.up, &expert.gate, &expert.down] {
            quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
        }
    }
    struct SeparateScratch {
        x: Vec<f32>,
        up: Vec<f32>,
        gate: Vec<f32>,
        act: Vec<f32>,
        quant_q16: Vec<i16>,
        quant_scales: Vec<f32>,
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    let work = partition_expert_work(selections, &mut down_slab, hidden);

    parallel::init();
    work.into_par_iter().try_for_each_init(
        || SeparateScratch {
            x: Vec::new(),
            up: Vec::new(),
            gate: Vec::new(),
            act: Vec::new(),
            quant_q16: vec![0i16; quant_blocks * 32],
            quant_scales: vec![0.0f32; quant_blocks],
        },
        |buf, (expert_id, group, dst)| {
            let expert = expert_list.get(expert_id).ok_or_else(|| {
                shape_error(
                    "moe expert",
                    format!("expert {expert_id} out of range ({})", expert_list.len()),
                )
            })?;
            let width = expert.up.rows();
            if expert.up.cols() != hidden
                || expert.gate.rows() != width
                || expert.gate.cols() != hidden
                || expert.down.rows() != hidden
                || expert.down.cols() != width
            {
                return Err(shape_error(
                    expert.up.name(),
                    format!(
                        "expert {expert_id} shape mismatch against hidden={hidden} width={width}"
                    ),
                ));
            }
            let rows = group.len();
            gather_expert_rows(&mut buf.x, xs, group, hidden);
            if buf.up.len() < rows * width {
                buf.up.resize(rows * width, 0.0);
            }
            if buf.gate.len() < rows * width {
                buf.gate.resize(rows * width, 0.0);
            }
            if buf.act.len() < rows * width {
                buf.act.resize(rows * width, 0.0);
            }
            crate::prefill::project_weight_rows_serial(
                &mut buf.up[..rows * width],
                &expert.up,
                &buf.x[..rows * hidden],
                rows,
                &mut buf.quant_q16,
                &mut buf.quant_scales,
            )?;
            crate::prefill::project_weight_rows_serial(
                &mut buf.gate[..rows * width],
                &expert.gate,
                &buf.x[..rows * hidden],
                rows,
                &mut buf.quant_q16,
                &mut buf.quant_scales,
            )?;
            for ((dst_a, &g), &u) in buf.act[..rows * width]
                .iter_mut()
                .zip(&buf.gate[..rows * width])
                .zip(&buf.up[..rows * width])
            {
                *dst_a = activated(g, u, activation);
            }
            crate::prefill::project_weight_rows_serial(
                dst,
                &expert.down,
                &buf.act[..rows * width],
                rows,
                &mut buf.quant_q16,
                &mut buf.quant_scales,
            )
        },
    )?;

    accumulate_expert_slab(out, selections, &down_slab, hidden);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_moe_dense_stacked_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    experts: usize,
    stacked: &crate::runtime::StackedExperts,
    gate_up: &Mat,
    down: &Mat,
    activation: MoEActivation,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    let width = stacked.intermediate;
    let gu_rows = 2 * width;
    check_stacked_mat_shapes(gate_up, down, experts, width, hidden)?;
    if selections.is_empty() {
        return Ok(());
    }
    struct DenseGroupScratch {
        x: Vec<f32>,
        gate_up: Vec<f32>,
        act: Vec<f32>,
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    let work = partition_expert_work(selections, &mut down_slab, hidden);

    parallel::init();
    work.into_par_iter().try_for_each_init(
        || DenseGroupScratch {
            x: Vec::new(),
            gate_up: Vec::new(),
            act: Vec::new(),
        },
        |buf, (expert, group, dst)| {
            let rows = group.len();
            gather_expert_rows(&mut buf.x, xs, group, hidden);
            if buf.gate_up.len() < rows * gu_rows {
                buf.gate_up.resize(rows * gu_rows, 0.0);
            }
            if buf.act.len() < rows * width {
                buf.act.resize(rows * width, 0.0);
            }
            crate::prefill::project_dense_mat_rows_serial(
                "moe gate/up",
                &mut buf.gate_up[..rows * gu_rows],
                gate_up,
                expert * gu_rows,
                gu_rows,
                &buf.x[..rows * hidden],
                rows,
            )?;
            activate_stacked_gate_up(
                &mut buf.act[..rows * width],
                &buf.gate_up[..rows * gu_rows],
                stacked.rows,
                width,
                rows,
                activation,
            );
            crate::prefill::project_dense_mat_rows_serial(
                "moe down",
                dst,
                down,
                expert * hidden,
                hidden,
                &buf.act[..rows * width],
                rows,
            )
        },
    )?;

    accumulate_expert_slab(out, selections, &down_slab, hidden);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_moe_native_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    stacked: &crate::runtime::StackedExperts,
    gate_up: &NativeExpertMat,
    down: &NativeExpertMat,
    selections: &[(usize, usize, f32)],
    activation: MoEActivation,
) -> Result<(), ForwardError> {
    let width = stacked.intermediate;
    let gu_rows = 2 * width;
    check_native_moe_shapes(gate_up, down, width, hidden)?;
    if selections.is_empty() {
        return Ok(());
    }
    struct NativeGroupScratch {
        x: Vec<f32>,
        x_even: Vec<f32>,
        x_odd: Vec<f32>,
        gate_up: Vec<f32>,
        act: Vec<f32>,
        decoded: Vec<f32>,
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    let work = partition_expert_work(selections, &mut down_slab, hidden);

    parallel::init();
    work.into_par_iter().try_for_each_init(
        || NativeGroupScratch {
            x: Vec::new(),
            x_even: Vec::new(),
            x_odd: Vec::new(),
            gate_up: Vec::new(),
            act: Vec::new(),
            decoded: vec![0.0f32; hidden.max(width)],
        },
        |buf, (expert, group, dst)| {
            let (gu_codes, gu_scales, gu_factor) =
                gate_up.expert_slices(expert).ok_or_else(|| {
                    shape_error(
                        "moe gate/up",
                        format!("expert {expert} out of range ({})", gate_up.layout.experts),
                    )
                })?;
            let (dn_codes, dn_scales, dn_factor) = down.expert_slices(expert).ok_or_else(|| {
                shape_error(
                    "moe down",
                    format!("expert {expert} out of range ({})", down.layout.experts),
                )
            })?;
            let rows = group.len();
            gather_expert_rows(&mut buf.x, xs, group, hidden);
            if buf.gate_up.len() < rows * gu_rows {
                buf.gate_up.resize(rows * gu_rows, 0.0);
            }
            if buf.act.len() < rows * width {
                buf.act.resize(rows * width, 0.0);
            }
            let max_half = (rows * hidden.max(width)) / 2 + 16;
            if buf.x_even.len() < max_half {
                buf.x_even.resize(max_half, 0.0);
                buf.x_odd.resize(max_half, 0.0);
            }
            native_expert_matmat_rows(
                gate_up.layout.format,
                &mut buf.gate_up[..rows * gu_rows],
                gu_codes,
                gu_scales,
                gu_factor,
                gu_rows,
                hidden,
                &buf.x[..rows * hidden],
                rows,
                &mut buf.x_even,
                &mut buf.x_odd,
                &mut buf.decoded,
            );
            activate_stacked_gate_up(
                &mut buf.act[..rows * width],
                &buf.gate_up[..rows * gu_rows],
                stacked.rows,
                width,
                rows,
                activation,
            );
            native_expert_matmat_rows(
                down.layout.format,
                dst,
                dn_codes,
                dn_scales,
                dn_factor,
                hidden,
                width,
                &buf.act[..rows * width],
                rows,
                &mut buf.x_even,
                &mut buf.x_odd,
                &mut buf.decoded,
            );
            Ok(())
        },
    )?;

    accumulate_expert_slab(out, selections, &down_slab, hidden);
    Ok(())
}

/// MoE block: the shared expert, when present, plus the top-k routed experts.
fn moe<T: TraceSink + ?Sized>(
    instance: &Instance,
    scratch: &mut Scratch,
    index: usize,
    trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let layer = &instance.layers[index];
    let block = layer
        .moe
        .as_ref()
        .ok_or_else(|| shape_error(&format!("layer {index} moe"), "missing MoE block"))?;
    let hidden = instance.config.embedding_length;
    let Scratch {
        norm,
        norm2,
        quant_q16,
        quant_scales,
        ..
    } = scratch;
    if hidden > norm.len() || hidden > norm2.len() {
        return Err(shape_error(
            &format!("layer {index} moe"),
            "scratch shorter than hidden",
        ));
    }
    let (intermediate, gate_up_len) = moe_scratch_widths(block);
    let experts = block.experts.len().max(1);
    let top_k = block.top_k.max(1);
    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let mut gate_up = vec![0.0f32; gate_up_len.max(1)];
    let mut act = vec![0.0f32; intermediate.max(1)];
    let mut expert_out = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; intermediate.max(1)];
    let mut gate = vec![0.0f32; intermediate.max(1)];
    let mut moe_scratch = MoeScratch {
        logits: &mut logits,
        indices: &mut indices,
        weights: &mut weights,
        out: &mut norm2[..hidden],
        gate_up: &mut gate_up,
        act: &mut act,
        expert_out: &mut expert_out,
        up: &mut up,
        gate: &mut gate,
    };
    moe_block(
        block,
        hidden,
        &norm[..hidden],
        quant_q16,
        quant_scales,
        &mut moe_scratch,
    )?;
    if let Some(trace) = trace {
        trace.router_selection(index, &indices, &weights);
    }
    Ok(())
}

/// The routed-expert activation for one gate/up pair.
#[inline]
fn activated(gate: f32, up: f32, activation: MoEActivation) -> f32 {
    match activation {
        MoEActivation::Silu => silu(gate) * up,
        MoEActivation::SoftcappedSwiglu { gate_cap, up_cap } => {
            softcapped_swiglu(gate, up, gate_cap, up_cap)
        }
    }
}

/// Up and gate projections, the block's activation, then down.
#[allow(clippy::too_many_arguments)]
fn ffn_project(
    out: &mut [f32],
    up_w: &Weight,
    gate_w: &Weight,
    down_w: &Weight,
    x: &[f32],
    up: &mut [f32],
    gate: &mut [f32],
    act: &mut [f32],
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let intermediate = up_w.rows();
    if intermediate == 0
        || intermediate > up.len()
        || intermediate > gate.len()
        || intermediate > act.len()
    {
        return Err(shape_error(
            up_w.name(),
            "FFN scratch shorter than the projection",
        ));
    }
    matvec(&mut up[..intermediate], up_w, x, quant_q16, quant_scales)?;
    matvec(
        &mut gate[..intermediate],
        gate_w,
        x,
        quant_q16,
        quant_scales,
    )?;
    for i in 0..intermediate {
        act[i] = activated(gate[i], up[i], activation);
    }
    matvec(out, down_w, &act[..intermediate], quant_q16, quant_scales)?;
    Ok(())
}

fn gdp_layer(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
    eps: f32,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let gdp = instance.layers[index]
        .gdp
        .as_deref_mut()
        .ok_or_else(|| shape_error(&format!("layer {index} gdp"), "missing GDP block"))?;
    let mut conv_state = std::mem::take(&mut gdp.conv_state);
    let mut recurrent_state = std::mem::take(&mut gdp.recurrent_state);
    let res = gdp_step(
        gdp,
        &scratch.norm[..hidden],
        &mut scratch.attn_proj[..hidden],
        &mut conv_state,
        &mut recurrent_state,
        eps,
        &mut scratch.gdp,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    );
    gdp.conv_state = conv_state;
    gdp.recurrent_state = recurrent_state;
    res
}

fn ffn(instance: &Instance, scratch: &mut Scratch, index: usize) -> Result<(), ForwardError> {
    let layer = &instance.layers[index];
    let hidden = instance.config.embedding_length;
    if layer.ffn_gate.is_none()
        && (layer.ffn_activation.eq_ignore_ascii_case("relu2") || layer.single_sublayer)
    {
        let (Some(up_weight), Some(down_weight)) = (&layer.ffn_up, &layer.ffn_down) else {
            return Err(shape_error(
                &format!("layer {index} ffn"),
                "missing ReLU^2 FFN weights",
            ));
        };
        let Scratch {
            norm,
            norm2,
            ffn_up,
            quant_q16,
            quant_scales,
            ..
        } = scratch;
        return relu2_ffn_into(
            up_weight,
            down_weight,
            &norm[..hidden],
            &mut norm2[..hidden],
            ffn_up,
            quant_q16,
            quant_scales,
        );
    }
    let (Some(up_weight), Some(gate_weight), Some(down_weight)) =
        (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down)
    else {
        return Err(shape_error(
            &format!("layer {index} ffn"),
            "missing dense FFN",
        ));
    };
    let ffn_len = up_weight.rows();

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
    let gate_timer = profile::scope(Phase::GateUp);
    matvec_group(
        [&mut ffn_up[..ffn_len], &mut ffn_gate[..ffn_len]],
        [up_weight, gate_weight],
        x,
        quant_q16,
        quant_scales,
    )?;
    drop(gate_timer);

    let act_timer = profile::scope(Phase::FfnAct);
    let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");
    if use_gelu {
        gelu_vec(&mut ffn_act[..ffn_len], &ffn_gate[..ffn_len]);
    } else {
        silu_vec(&mut ffn_act[..ffn_len], &ffn_gate[..ffn_len]);
    }
    for i in 0..ffn_len {
        ffn_act[i] *= ffn_up[i];
    }
    drop(act_timer);

    let _down = profile::scope(Phase::Down);
    matvec(
        &mut norm2[..hidden],
        down_weight,
        &ffn_act[..ffn_len],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Matrix-vector products
// ---------------------------------------------------------------------------

/// Matvec activation scratch for the multimodal towers, sized once per encode
/// call rather than once per matvec.
///
/// The buffers only hold anything for a quantized weight; a dense one ignores
/// them. Both are sized from the widest activation the caller feeds a matvec.
pub(crate) struct MatvecScratch {
    pub(crate) q16: Vec<i16>,
    pub(crate) scales: Vec<f32>,
}

impl MatvecScratch {
    pub(crate) fn new(columns: usize) -> Self {
        Self {
            q16: vec![0i16; columns],
            scales: vec![0.0f32; columns / 32 + 1],
        }
    }
}

pub(crate) fn matvec(
    dst: &mut [f32],
    weight: &Weight,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let rows = weight.rows();
    let cols = weight.cols();
    if dst.len() < rows {
        return Err(shape_error(
            weight.name(),
            format!("destination {} shorter than {rows} rows", dst.len()),
        ));
    }
    if x.len() < cols {
        return Err(shape_error(
            weight.name(),
            format!("activation {} shorter than {cols} columns", x.len()),
        ));
    }
    let dst = &mut dst[..rows];
    let name = weight.name();
    profile::mark(Phase::Matvec);
    // A probe scores a candidate quantisation on the rows this matvec actually
    // consumes. With no session open this is one relaxed load.
    crate::taps::record(name, &x[..cols]);

    match weight {
        Weight::Dense { mat, .. } => dense_matvec(dst, mat, x, name),
        Weight::Quant { cache, .. } => {
            let bpr = cache.blocks_per_row;
            if !cpu::features().avx2 {
                return Err(unsupported(name, "quantized matvec needs AVX2"));
            }
            let qx = prepare_quant_vec(name, cols, bpr, x, quant_q16, quant_scales)?;
            parallel::quant_matvec(dst, &cache.q, WScales::F32(&cache.scales), bpr, &qx, cols);
            Ok(())
        }
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            // Raw in-place decode supports `q8`, `k6`, `nq4`, `tq` and `tc`
            // directly from the mapping with no resident int8 copy.
            let layout = quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                .map_err(|message| shape_error(name, message))?;
            let bpr = layout.blocks_per_row;
            if layout.family == Family::Q && layout.bits == 8 {
                let qx = prepare_quant_vec(name, cols, bpr, x, quant_q16, quant_scales)?;
                let (data, scales) = raw_q8_slices(name, mat.raw(), &layout)?;
                parallel::quant_matvec(dst, data, WScales::F16(scales), bpr, &qx, cols);
                Ok(())
            } else if decodes_in_matvec(mat.dtype) {
                let decoded = raw_decoded_weights(name, mat)?;
                let qx = if decoded.wants_rht64() {
                    prepare_quant_vec_rht64(name, cols, bpr, x, quant_q16, quant_scales)?
                } else {
                    prepare_quant_vec(name, cols, bpr, x, quant_q16, quant_scales)?
                };
                parallel::quant_matvec_decoded(dst, &decoded, bpr, &qx, cols);
                Ok(())
            } else {
                Err(unsupported(
                    name,
                    format!("on-disk decode for {} is not ported", mat.dtype),
                ))
            }
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. }
            if is_packed4_dtype(mat.dtype) =>
        {
            matvec_packed4(dst, &quant_mat(weight), x).map_err(|message| shape_error(name, message))
        }
        Weight::Packed4 { .. } | Weight::QuantRaw { .. } => Err(unsupported(
            name,
            "uncached quantized matvec is not ported for this dtype",
        )),
    }
}

fn prepare_quant_vec<'a>(
    name: &str,
    cols: usize,
    bpr: usize,
    x: &[f32],
    quant_q16: &'a mut [i16],
    quant_scales: &'a mut [f32],
) -> Result<QuantVec<'a>, ForwardError> {
    if bpr == 0 || bpr * BLOCK != cols {
        return Err(shape_error(
            name,
            format!("{bpr} blocks per row do not cover {cols} columns"),
        ));
    }
    let n16 = bpr * BLOCK;
    if quant_q16.len() < n16 || quant_scales.len() < bpr {
        return Err(shape_error(name, "activation quant scratch too small"));
    }
    let q16 = &mut quant_q16[..n16];
    let scales = &mut quant_scales[..bpr];
    quantize_activation_blocks(
        x,
        bpr,
        scales,
        QuantOutputs {
            q16: Some(q16),
            ..Default::default()
        },
    );
    Ok(QuantVec { q16, scales })
}

thread_local! {
    static TC_RHT_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Applies the forward block-64 RHT (`H_64 * D`) into thread-local scratch and
/// quantises the transformed activation blocks for `tc*` matvecs.
fn prepare_quant_vec_rht64<'a>(
    name: &str,
    cols: usize,
    bpr: usize,
    x: &[f32],
    quant_q16: &'a mut [i16],
    quant_scales: &'a mut [f32],
) -> Result<QuantVec<'a>, ForwardError> {
    TC_RHT_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < cols {
            buf.resize(cols, 0.0);
        }
        rht64_forward_into(&mut buf[..cols], x, cols);
        prepare_quant_vec(name, cols, bpr, &buf[..cols], quant_q16, quant_scales)
    })
}

/// Dtypes whose matvec decodes the packed payload on the fly.
fn decodes_in_matvec(dtype: DType) -> bool {
    dtype == DType::K6 || dtype.is_nq() || dtype.is_tq() || dtype.is_tc() || dtype.is_aq()
}

/// Dtypes whose stacked expert matvec decodes from the mapped payload on the fly.
fn decodes_in_stacked_matvec(dtype: DType) -> bool {
    dtype == DType::Q8 || decodes_in_matvec(dtype)
}

/// The packed `q8`, `k6`, `nq4`, `tq`, `tc` or `aq4` payload of `mat`, viewed in place.
fn raw_decoded_weights<'a>(
    name: &str,
    mat: &'a crate::model::Mat,
) -> Result<DecodedWeights<'a>, ForwardError> {
    let layout = quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
        .map_err(|message| shape_error(name, message))?;
    let raw = mat.raw();
    if layout.family == Family::Q && layout.bits == 8 {
        let (q, scales) = raw_q8_slices(name, raw, &layout)?;
        return Ok(DecodedWeights::Q8(mantle_kernels::quant::Q8Weights {
            q,
            scales,
        }));
    }
    if layout.family == Family::A {
        let form = mcf::aq_params(mat.dtype)
            .map(|(form, _)| form)
            .ok_or_else(|| shape_error(name, format!("unsupported aq4 dtype {}", mat.dtype)))?;
        let scale_bytes = mat
            .rows
            .checked_mul(layout.groups_per_row)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| shape_error(name, "aq4 scale size overflow"))?;
        let data_bytes_per_row = layout.blocks_per_row * mcf::AQ4_BLOCK_BYTES;
        let data_bytes = mat
            .rows
            .checked_mul(data_bytes_per_row)
            .ok_or_else(|| shape_error(name, "aq4 data size overflow"))?;
        let scales = raw
            .get(layout.scale_off..layout.scale_off + scale_bytes)
            .ok_or_else(|| shape_error(name, "aq4 scales out of range"))?;
        let bias = raw
            .get(layout.bias_off..layout.bias_off + scale_bytes)
            .ok_or_else(|| shape_error(name, "aq4 bias out of range"))?;
        let data = raw
            .get(layout.data_off..layout.data_off + data_bytes)
            .ok_or_else(|| shape_error(name, "aq4 data out of range"))?;
        return Ok(DecodedWeights::Aq4(Aq4Weights {
            data,
            scales,
            bias,
            form,
            group: layout.group,
            groups_per_row: layout.groups_per_row,
        }));
    }
    if matches!(layout.family, Family::N | Family::T | Family::C) {
        let supers_per_row = layout.blocks_per_row.div_ceil(8);
        let blocks64_per_row = layout.blocks_per_row.div_ceil(2);
        let data_bytes_per_row = match layout.family {
            Family::N => layout.blocks_per_row * 16,
            Family::T => supers_per_row * mcf::TQ_SUPER_BYTES,
            Family::C => blocks64_per_row * mcf::tc_block_bytes(layout.bits as u32),
            _ => unreachable!(),
        };
        let regions = grouped_regions(raw, &layout, mat.rows, data_bytes_per_row)
            .ok_or_else(|| shape_error(name, format!("{} regions out of range", mat.dtype)))?;
        let (data, scales, groups_per_row, blocks_per_group) = (
            regions.data,
            regions.scales,
            regions.groups_per_row,
            regions.blocks_per_group,
        );
        return Ok(match layout.family {
            Family::N => DecodedWeights::Nq4(Nq4Weights {
                data,
                scales,
                groups_per_row,
                blocks_per_group,
            }),
            Family::T => DecodedWeights::Tq(TqWeights {
                data,
                scales,
                groups_per_row,
                blocks_per_group,
                supers_per_row,
            }),
            Family::C => DecodedWeights::Tc(TcWeights {
                data,
                scales,
                bits: layout.bits as u32,
                blocks64_per_row,
                groups_per_row,
                blocks_per_group,
            }),
            _ => unreachable!(),
        });
    }
    if layout.family != Family::K || layout.bits != 6 {
        return Err(unsupported(
            name,
            format!("expected k6, nq4, tq or tc, got {}", mat.dtype),
        ));
    }
    let data = raw
        .get(layout.data_off..layout.data_off + layout.data_bytes)
        .ok_or_else(|| shape_error(name, "k6 packed data out of range"))?;
    let super_scales = raw
        .get(layout.scale_off..layout.scale_off + layout.scale_count * 2)
        .and_then(bytes_as_u16)
        .ok_or_else(|| shape_error(name, "k6 super scales out of range"))?;
    let sub_scales = raw
        .get(layout.sub_scale_off..layout.sub_scale_off + layout.sub_scale_count)
        .ok_or_else(|| shape_error(name, "k6 sub scales out of range"))?;
    Ok(DecodedWeights::K6(K6Weights {
        data,
        super_scales,
        sub_scales,
        super_blocks_per_row: layout.blocks_per_row.div_ceil(8),
    }))
}

/// One matvec through the shared kernel, with the scratch the towers size once
/// per encode call.
pub(crate) fn linear(
    dst: &mut [f32],
    weight: &Weight,
    x: &[f32],
    scratch: &mut MatvecScratch,
) -> Result<(), ForwardError> {
    matvec(dst, weight, x, &mut scratch.q16, &mut scratch.scales)
}

/// The working buffers one [`short_conv_token`] call writes into.
pub(crate) struct ShortConvScratch<'a> {
    /// The in-projection row, `[3 * channels]`.
    pub(crate) proj: &'a mut [f32],
    /// The gated convolution input, `[channels]`.
    pub(crate) gated: &'a mut [f32],
    /// The convolution output, reused as the out-projection input, `[channels]`.
    pub(crate) conv: &'a mut [f32],
    pub(crate) quant_q16: &'a mut [i16],
    pub(crate) quant_scales: &'a mut [f32],
}

/// One position of an LFM2/LFM3 short-conv block: the in-projection of an
/// already normed input, the gated causal depthwise convolution, the gate the
/// third chunk supplies, and the out-projection.
///
/// `state` is the recurrent gated-convolution input, `(kernel - 1) * channels`
/// oldest first, and it must be zero at the start of a sequence. A caller with
/// the whole sequence runs every token through it in order from a zeroed state,
/// which is the same arithmetic as holding the gated inputs.
///
/// The operation order is load-bearing: in-projection, `b * xg`, the
/// convolution accumulating taps in stored order with separate multiply and
/// add, the state shift-append, `c * conv`, then the out-projection.
pub(crate) fn short_conv_token(
    dst: &mut [f32],
    x: &[f32],
    in_proj: &Weight,
    out_proj: &Weight,
    kernel: &ConvKernel,
    state: &mut [f32],
    buffers: ShortConvScratch<'_>,
) -> Result<(), ForwardError> {
    let channels = kernel.rows;
    let kernel_len = kernel.cols;
    if kernel_len == 0 || channels == 0 {
        return Err(shape_error(
            &kernel.name,
            format!("short-conv kernel is [{channels}, {kernel_len}]"),
        ));
    }
    let state_len = (kernel_len - 1) * channels;
    if x.len() < channels || dst.len() < channels {
        return Err(shape_error(
            &kernel.name,
            format!(
                "short-conv input {} and output {} need {channels} channels",
                x.len(),
                dst.len()
            ),
        ));
    }
    if state.len() < state_len {
        return Err(shape_error(
            &kernel.name,
            format!(
                "short-conv state has {} values, want {state_len}",
                state.len()
            ),
        ));
    }
    let ShortConvScratch {
        proj,
        gated,
        conv,
        quant_q16,
        quant_scales,
    } = buffers;
    if proj.len() < 3 * channels || gated.len() < channels || conv.len() < channels {
        return Err(shape_error(
            &kernel.name,
            format!(
                "short-conv buffers hold {} / {} / {} values, want {} / {channels} / {channels}",
                proj.len(),
                gated.len(),
                conv.len(),
                3 * channels
            ),
        ));
    }
    let gated = &mut gated[..channels];
    let conv = &mut conv[..channels];
    let proj = &mut proj[..3 * channels];

    matvec(proj, in_proj, x, quant_q16, quant_scales)?;
    // The in-projection is [b | c | xg], each `channels` wide.
    for channel in 0..channels {
        gated[channel] = proj[channel] * proj[2 * channels + channel];
    }
    depthwise_conv(conv, gated, kernel, None, state);
    for channel in 0..channels {
        conv[channel] *= proj[channels + channel];
    }
    matvec(dst, out_proj, conv, quant_q16, quant_scales)
}

fn raw_q8_slices<'a>(
    name: &str,
    raw: &'a [u8],
    layout: &mantle_kernels::gemm::layout::QuantLayout,
) -> Result<(&'a [i8], &'a [u16]), ForwardError> {
    if !cpu::features().avx2 {
        return Err(unsupported(name, "quantized matvec needs AVX2"));
    }
    let data = raw
        .get(layout.data_off..layout.data_off + layout.data_bytes)
        .and_then(bytes_as_i8)
        .ok_or_else(|| shape_error(name, "int8 block data out of range"))?;
    let scales = raw
        .get(layout.scale_off..layout.scale_off + layout.scale_count * 2)
        .and_then(bytes_as_u16)
        .ok_or_else(|| shape_error(name, "block scales out of range"))?;
    Ok((data, scales))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupBackend {
    Packed4,
    RawDecoded,
    RawDecodedTc,
    RawQ8,
    QuantCached,
    DenseBf16,
}

fn weight_group_backend(weight: &Weight) -> Option<GroupBackend> {
    match weight {
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. }
            if is_packed4_dtype(mat.dtype) =>
        {
            Some(GroupBackend::Packed4)
        }
        Weight::QuantRaw { mat, .. } if mat.dtype.is_tc() => Some(GroupBackend::RawDecodedTc),
        Weight::QuantRaw { mat, .. } if decodes_in_matvec(mat.dtype) => {
            Some(GroupBackend::RawDecoded)
        }
        Weight::QuantRaw { mat, .. } if mat.dtype == DType::Q8 => Some(GroupBackend::RawQ8),
        Weight::Quant { .. } => Some(GroupBackend::QuantCached),
        Weight::Dense { mat, .. } if mat.dtype == DType::BF16 => Some(GroupBackend::DenseBf16),
        _ => None,
    }
}

fn weights_share_group_backend(weights: &[&Weight]) -> Option<GroupBackend> {
    let first = weight_group_backend(*weights.first()?)?;
    weights
        .iter()
        .skip(1)
        .all(|w| weight_group_backend(w) == Some(first))
        .then_some(first)
}

#[allow(clippy::too_many_arguments)]
fn project_deltanet_inputs(
    delta_qkv: &mut [f32],
    delta_a: &mut [f32],
    delta_b: &mut [f32],
    delta_z: &mut [f32],
    qkv_proj: &Weight,
    a_proj: &Weight,
    b_proj: &Weight,
    z_proj: &Weight,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    if weights_share_group_backend(&[qkv_proj, a_proj, b_proj, z_proj]).is_some() {
        matvec_group(
            [delta_qkv, delta_a, delta_b, delta_z],
            [qkv_proj, a_proj, b_proj, z_proj],
            x,
            quant_q16,
            quant_scales,
        )
    } else {
        matvec_group(
            [delta_qkv, delta_z],
            [qkv_proj, z_proj],
            x,
            quant_q16,
            quant_scales,
        )?;
        matvec_group(
            [delta_a, delta_b],
            [a_proj, b_proj],
            x,
            quant_q16,
            quant_scales,
        )
    }
}

/// `N` matvecs over one activation, with one activation quantisation and one
/// pool dispatch when every weight takes the same grouped path.
///
/// The value of the fusion is the per-call pool handoff, which the profile put
/// at about 8.5 us on this machine against row blocks of a few hundred
/// microseconds. Each row is still computed by the same kernel in the same
/// order, so the result is bit-identical to calling [`matvec`] `N` times.
fn matvec_group<const N: usize>(
    dst: [&mut [f32]; N],
    weight: [&Weight; N],
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    if N >= 2 {
        profile::mark(Phase::MatvecGroup);
    }
    let mut dst = Some(dst);
    // Move the destination slices out one branch only; a closure cannot hand
    // back reborrows with the right lifetime.
    macro_rules! take_dst {
        () => {{
            let mut it = dst.take().expect("taken once").into_iter();
            std::array::from_fn::<_, N, _>(|_| it.next().expect("N elements"))
        }};
    }

    if N >= 2 {
        match weights_share_group_backend(&weight) {
            Some(GroupBackend::Packed4) => {
                // Packed 4-bit path: the kernel owns the activation tables and
                // the row split, so the whole group goes in one call.
                let mats: [QuantMat<'_>; N] = std::array::from_fn(|i| quant_mat(weight[i]));
                let refs: [&QuantMat<'_>; N] = std::array::from_fn(|i| &mats[i]);
                crate::taps::record_group(&weight, x);
                let slices = take_dst!();
                return matvec_packed4_group(slices, refs, x)
                    .map_err(|message| shape_error(weight[0].name(), message));
            }
            Some(GroupBackend::RawDecoded) | Some(GroupBackend::RawDecodedTc) => {
                // Raw `k6`/`nq4`/`tq`/`tc` path: quantise the activation once
                // (in RHT-64 basis when the whole group is `tc*`) and decode
                // the packed payloads from the mapping.
                let cols = weight[0].cols();
                let bpr = cols / BLOCK;
                if bpr > 0 && bpr * BLOCK == cols && weight.iter().all(|w| w.cols() == cols) {
                    let mut decoded = Vec::with_capacity(N);
                    for w in &weight {
                        decoded.push(raw_decoded_weights(w.name(), w.mat())?);
                    }
                    let decoded: [DecodedWeights<'_>; N] = decoded.try_into().expect("N elements");
                    let qx = if decoded[0].wants_rht64() {
                        prepare_quant_vec_rht64(
                            weight[0].name(),
                            cols,
                            bpr,
                            x,
                            quant_q16,
                            quant_scales,
                        )?
                    } else {
                        prepare_quant_vec(weight[0].name(), cols, bpr, x, quant_q16, quant_scales)?
                    };
                    crate::taps::record_group(&weight, x);
                    let slices = take_dst!();
                    parallel::quant_matvec_decoded_group(slices, decoded, bpr, &qx, cols);
                    return Ok(());
                }
            }
            Some(GroupBackend::RawQ8) => {
                // Zero-copy on-disk `q8`: quantise the activation once, then one split.
                let cols = weight[0].cols();
                let bpr = cols / BLOCK;
                if x.len() >= cols
                    && bpr > 0
                    && bpr * BLOCK == cols
                    && weight.iter().all(|w| w.cols() == cols)
                    && dst
                        .as_ref()
                        .is_some_and(|s| s.iter().zip(&weight).all(|(d, w)| d.len() == w.rows()))
                {
                    let mut qs = Vec::with_capacity(N);
                    let mut ws = Vec::with_capacity(N);
                    for w in &weight {
                        let mat = w.mat();
                        let layout = quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                            .map_err(|message| shape_error(w.name(), message))?;
                        if layout.blocks_per_row != bpr {
                            return Err(shape_error(
                                w.name(),
                                format!("{} blocks per row != group {bpr}", layout.blocks_per_row),
                            ));
                        }
                        let (data, scales) = raw_q8_slices(w.name(), mat.raw(), &layout)?;
                        qs.push(data);
                        ws.push(WScales::F16(scales));
                    }
                    let q: [&[i8]; N] = qs.try_into().expect("N elements");
                    let scales: [WScales<'_>; N] = ws.try_into().expect("N elements");
                    let qx =
                        prepare_quant_vec(weight[0].name(), cols, bpr, x, quant_q16, quant_scales)?;
                    crate::taps::record_group(&weight, x);
                    let slices = take_dst!();
                    parallel::quant_matvec_group(slices, q, scales, bpr, &qx, cols);
                    return Ok(());
                }
            }
            Some(GroupBackend::QuantCached) => {
                // Load-time int8 cache path: quantise the activation once, then one split.
                let caches: [&_; N] = std::array::from_fn(|i| match &weight[i] {
                    Weight::Quant { cache, .. } => cache,
                    _ => unreachable!("filtered above"),
                });
                let bpr = caches[0].blocks_per_row;
                let cols = weight[0].cols();
                if bpr > 0 && bpr * BLOCK == cols && caches.iter().all(|c| c.blocks_per_row == bpr)
                {
                    let qx =
                        prepare_quant_vec(weight[0].name(), cols, bpr, x, quant_q16, quant_scales)?;
                    let q: [&[i8]; N] = std::array::from_fn(|i| caches[i].q.as_slice());
                    let scales: [WScales<'_>; N] =
                        std::array::from_fn(|i| WScales::F32(caches[i].scales.as_slice()));
                    crate::taps::record_group(&weight, x);
                    let slices = take_dst!();
                    parallel::quant_matvec_group(slices, q, scales, bpr, &qx, cols);
                    return Ok(());
                }
            }
            Some(GroupBackend::DenseBf16) => {
                // Dense BF16: only the row split is shared, so fuse the handoff.
                let mats: [&Mat; N] = std::array::from_fn(|i| weight[i].mat());
                let stride = mats[0].stride;
                let cols = mats[0].cols;
                let uniform = mats.iter().all(|m| m.stride == stride && m.cols == cols);
                if uniform {
                    let each: [Option<&[u16]>; N] =
                        std::array::from_fn(|i| bytes_as_u16(mats[i].raw()));
                    let words = each
                        .into_iter()
                        .collect::<Option<Vec<_>>>()
                        .and_then(|v| <[&[u16]; N]>::try_from(v).ok());
                    if let Some(words) = words {
                        crate::taps::record_group(&weight, x);
                        let slices = take_dst!();
                        parallel::bf16_matvec_group(slices, words, stride, cols, x);
                        return Ok(());
                    }
                }
            }
            None => {}
        }
    }

    let slices = dst.take().expect("not taken");
    for (out, w) in slices.into_iter().zip(weight) {
        matvec(out, w, x, quant_q16, quant_scales)?;
    }
    Ok(())
}

fn dense_matvec(dst: &mut [f32], mat: &Mat, x: &[f32], name: &str) -> Result<(), ForwardError> {
    let raw = mat.raw();
    match mat.dtype {
        DType::BF16 => {
            if let Some(words) = bytes_as_u16(raw) {
                let need = (mat.rows - 1) * mat.stride + mat.cols;
                if words.len() < need {
                    return Err(shape_error(
                        name,
                        format!("bf16 payload {} elements, need {need}", words.len()),
                    ));
                }
                parallel::bf16_matvec(dst, words, mat.stride, mat.cols, x);
                Ok(())
            } else {
                bf16_matvec_bytes(dst, raw, mat.stride, mat.cols, x, name)
            }
        }
        DType::F16 => {
            let (words, remainder) = raw.as_chunks::<2>();
            if !remainder.is_empty() {
                return Err(shape_error(name, "f16 payload has an odd byte length"));
            }
            f16_matvec(dst, words, mat.stride, mat.cols, x, name)
        }
        DType::F32 => {
            if let Some(w) = bytes_as_f32(raw) {
                let need = (mat.rows - 1) * mat.stride + mat.cols;
                if w.len() < need {
                    return Err(shape_error(
                        name,
                        format!("f32 payload {} elements, need {need}", w.len()),
                    ));
                }
                parallel::f32_matvec(dst, w, mat.stride, mat.cols, x);
                return Ok(());
            }
            let (words, remainder) = raw.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(shape_error(
                    name,
                    "f32 payload is not a multiple of 4 bytes",
                ));
            }
            f32_matvec(dst, words, mat.stride, mat.cols, x, name)
        }
        other => Err(unsupported(name, format!("dense matvec dtype {other}"))),
    }
}

#[derive(Default)]
struct MoeBatchScratch {
    gate_up: Vec<f32>,
    act: Vec<f32>,
    expert_out: Vec<f32>,
    down_q16: Vec<i16>,
    down_scales: Vec<f32>,
    planes: Vec<u8>,
}

thread_local! {
    #[allow(clippy::missing_const_for_thread_local)]
    static MOE_BATCH_SCRATCH: std::cell::RefCell<MoeBatchScratch> =
        std::cell::RefCell::new(MoeBatchScratch::default());
    /// `x` split into the even and odd column halves, per thread, so a native
    /// `NVFP4` matvec deinterleaves the activations once per call rather than
    /// once per weight row.
    #[allow(clippy::missing_const_for_thread_local)]
    static NVFP4_X_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn route_moe_token(
    block: &MoELayer,
    x: &[f32],
    logits: &mut [f32],
    indices: &mut [usize],
    weights: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    matvec(logits, &block.router, x, quant_q16, quant_scales)?;
    select_routed_experts(
        logits,
        &block.expert_bias.values,
        block.top_k,
        block.route_scale,
        block.norm_eps,
        block.router_score,
        indices,
        weights,
    )
    .map_err(|message| shape_error("moe router", &message))
}

fn check_native_moe_shapes(
    gate_up: &NativeExpertMat,
    down: &NativeExpertMat,
    width: usize,
    hidden: usize,
) -> Result<(), ForwardError> {
    let gu_rows = 2 * width;
    if gate_up.layout.rows != gu_rows || gate_up.layout.cols != hidden {
        return Err(shape_error(
            "moe gate/up",
            format!(
                "expected [{gu_rows}, {hidden}], got [{}, {}]",
                gate_up.layout.rows, gate_up.layout.cols
            ),
        ));
    }
    if down.layout.rows != hidden || down.layout.cols != width {
        return Err(shape_error(
            "moe down",
            format!(
                "expected [{hidden}, {width}], got [{}, {}]",
                down.layout.rows, down.layout.cols
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn moe_stacked_native_batch(
    out: &mut [f32],
    gate_up: &NativeExpertMat,
    down: &NativeExpertMat,
    active: &[(usize, f32)],
    x: &[f32],
    width: usize,
    hidden: usize,
    rows: StackedRows,
    activation: MoEActivation,
) -> Result<(), ForwardError> {
    let k = active.len();
    let gu_rows = 2 * width;
    check_native_moe_shapes(gate_up, down, width, hidden)?;

    MOE_BATCH_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.gate_up.len() < k * gu_rows {
            buf.gate_up.resize(k * gu_rows, 0.0);
        }
        if buf.act.len() < k * width {
            buf.act.resize(k * width, 0.0);
        }
        if buf.expert_out.len() < k * hidden {
            buf.expert_out.resize(k * hidden, 0.0);
        }
        let MoeBatchScratch {
            gate_up: gu_buf,
            act: act_buf,
            expert_out: out_buf,
            ..
        } = &mut *buf;

        native_expert_matvec_batch(
            &mut gu_buf[..k * gu_rows],
            gate_up,
            active,
            |_| x,
            "moe gate/up",
        )?;

        activate_slots(
            &mut act_buf[..k * width],
            &gu_buf[..k * gu_rows],
            width,
            rows,
            activation,
        );

        native_expert_matvec_batch(
            &mut out_buf[..k * hidden],
            down,
            active,
            |slot| &act_buf[slot * width..(slot + 1) * width],
            "moe down",
        )?;

        accumulate_weighted_slots(out, &out_buf[..k * hidden], active, hidden);
        Ok(())
    })
}

fn accumulate_weighted_slots(
    out: &mut [f32],
    expert_out: &[f32],
    active: &[(usize, f32)],
    hidden: usize,
) {
    for (slot, &(_, weight)) in active.iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        let slot_out = &expert_out[slot * hidden..(slot + 1) * hidden];
        for (value, &ev) in out.iter_mut().zip(slot_out) {
            *value += weight * ev;
        }
    }
}

fn prepare_stacked_quant<'a>(
    mat: &'a Mat,
    rows_per_expert: usize,
    x_len: usize,
    active: &[(usize, f32)],
    name: &str,
) -> Result<(DecodedWeights<'a>, usize, usize), ForwardError> {
    let cols = mat.cols;
    for &(expert, _) in active {
        (expert + 1)
            .checked_mul(rows_per_expert)
            .filter(|&end| end <= mat.rows)
            .ok_or_else(|| shape_error(name, format!("expert {expert} is past the stack")))?;
    }
    if x_len < cols || !decodes_in_stacked_matvec(mat.dtype) {
        return Err(shape_error(
            name,
            format!("{} stack over {x_len} activations", mat.dtype),
        ));
    }
    let layout = quant_layout(mat.rows, cols, mat.dtype, mat.raw().len())
        .map_err(|message| shape_error(name, message))?;
    let bpr = layout.blocks_per_row;
    if bpr == 0 || bpr * BLOCK != cols {
        return Err(shape_error(
            name,
            format!("{bpr} blocks per row do not cover {cols} columns"),
        ));
    }
    let decoded = raw_decoded_weights(name, mat)?;
    Ok((decoded, bpr, cols))
}

/// Runs a token's routed experts in one fused dispatch when every active one is
/// a `Separate` expert whose three matrices decode in place (`nq4`, `tq`,
/// `k6`) with one shape and dtype, returning `false` (touching nothing)
/// otherwise.
///
/// Each expert on its own costs three pool dispatches and three activation
/// quantisations, and at 16 experts per token those wake-ups, not the weight
/// reads, set the host's decode time. A capture session needs every matvec
/// recorded on its own, so it keeps the per-expert loop.
#[allow(clippy::too_many_arguments)]
fn moe_separate_quant_batch(
    out: &mut [f32],
    expert_list: &[crate::runtime::MoEExpert],
    indices: &[usize],
    weights: &[f32],
    x: &[f32],
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    if crate::taps::is_active() {
        return Ok(false);
    }
    let mut active: [(usize, f32); mantle_ops::MAX_TOP_K] = [(0, 0.0); mantle_ops::MAX_TOP_K];
    let mut k = 0usize;
    for (&expert, &weight) in indices.iter().zip(weights) {
        if weight == 0.0 || expert >= expert_list.len() {
            continue;
        }
        if k == active.len() {
            return Ok(false);
        }
        active[k] = (expert, weight);
        k += 1;
    }
    if k < 2 {
        return Ok(false);
    }
    let active = &active[..k];
    let first = &expert_list[active[0].0];
    let (width, hidden) = (first.up.rows(), x.len());
    let dtype = first.up.mat().dtype;
    let raw = |w: &Weight, rows: usize, cols: usize| {
        matches!(w, Weight::QuantRaw { mat, .. } if mat.dtype == dtype)
            && decodes_in_matvec(dtype)
            && w.rows() == rows
            && w.cols() == cols
    };
    if out.len() != hidden
        || !active.iter().all(|&(e, _)| {
            let expert = &expert_list[e];
            raw(&expert.gate, width, hidden)
                && raw(&expert.up, width, hidden)
                && raw(&expert.down, hidden, width)
        })
    {
        return Ok(false);
    }
    let bpr = |w: &Weight| {
        quant_layout(w.rows(), w.cols(), dtype, w.mat().raw().len())
            .map(|layout| layout.blocks_per_row)
            .map_err(|message| shape_error(w.name(), message))
    };
    let (gu_bpr, dn_bpr) = (bpr(&first.gate)?, bpr(&first.down)?);
    if gu_bpr * BLOCK != hidden || dn_bpr * BLOCK != width {
        return Ok(false);
    }
    let mut slots = Vec::with_capacity(k);
    for &(e, _) in active {
        let expert = &expert_list[e];
        slots.push(parallel::FusedMoeSlotWeights {
            gate_up: raw_decoded_weights(expert.gate.name(), expert.gate.mat())?,
            up: Some(raw_decoded_weights(expert.up.name(), expert.up.mat())?),
            down: raw_decoded_weights(expert.down.name(), expert.down.mat())?,
        });
    }
    let geometry = FusedGeometry {
        gu_bpr,
        gu_cols: hidden,
        dn_bpr,
        dn_cols: width,
        width,
        hidden,
        rows: StackedRows::Halves,
    };
    moe_fused_quant_slots(
        out,
        &slots,
        active,
        x,
        &geometry,
        activation,
        quant_q16,
        quant_scales,
    )?;
    Ok(true)
}

/// Evaluates `active.len()` stacked quantized experts (`nq4-*`, `tq-*`, `k6`)
/// in a single pipelined parallel dispatch (`gate_up` -> per-expert activation
/// and `down` input quantisation -> `down`) followed by deterministic
/// slot-order accumulation into `out`.
#[allow(clippy::too_many_arguments)]
fn moe_stacked_quant_batch(
    out: &mut [f32],
    gate_up: &Mat,
    down: &Mat,
    active: &[(usize, f32)],
    x: &[f32],
    width: usize,
    hidden: usize,
    rows: StackedRows,
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let k = active.len();
    if k == 0 {
        return Ok(());
    }
    if k > mantle_ops::MAX_TOP_K {
        return Err(shape_error(
            "moe block",
            format!("active expert count {k} exceeds {}", mantle_ops::MAX_TOP_K),
        ));
    }
    let prep_timer = profile::host_moe::scope(profile::host_moe::Phase::GateUpPrep);
    let gu_rows = 2 * width;
    let (gu_decoded, gu_bpr, gu_cols) =
        prepare_stacked_quant(gate_up, gu_rows, x.len(), active, "moe gate/up")?;
    let (dn_decoded, dn_bpr, dn_cols) =
        prepare_stacked_quant(down, hidden, width, active, "moe down")?;
    let mut slots = [parallel::FusedMoeSlotWeights {
        gate_up: gu_decoded,
        up: None,
        down: dn_decoded,
    }; mantle_ops::MAX_TOP_K];
    for (slot, &(expert, _)) in active.iter().enumerate() {
        slots[slot] = parallel::FusedMoeSlotWeights {
            gate_up: gu_decoded.slice_rows(expert * gu_rows, gu_bpr),
            up: None,
            down: dn_decoded.slice_rows(expert * hidden, dn_bpr),
        };
    }
    drop(prep_timer);
    let geometry = FusedGeometry {
        gu_bpr,
        gu_cols,
        dn_bpr,
        dn_cols,
        width,
        hidden,
        rows,
    };
    moe_fused_quant_slots(
        out,
        &slots[..k],
        active,
        x,
        &geometry,
        activation,
        quant_q16,
        quant_scales,
    )
}

/// Shapes shared by every slot of one fused routed-expert dispatch.
struct FusedGeometry {
    gu_bpr: usize,
    gu_cols: usize,
    dn_bpr: usize,
    dn_cols: usize,
    width: usize,
    hidden: usize,
    rows: StackedRows,
}

/// Runs prepared expert slots through [`parallel::moe_fused_decoded_batch`]
/// and accumulates them into `out` in slot order.
#[allow(clippy::too_many_arguments)]
fn moe_fused_quant_slots(
    out: &mut [f32],
    slots: &[parallel::FusedMoeSlotWeights<'_>],
    active: &[(usize, f32)],
    x: &[f32],
    geometry: &FusedGeometry,
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let FusedGeometry {
        gu_bpr,
        gu_cols,
        dn_bpr,
        dn_cols,
        width,
        hidden,
        rows,
    } = *geometry;
    let k = slots.len();
    let gu_rows = 2 * width;
    let gu_qx = if slots[0].gate_up.wants_rht64() {
        prepare_quant_vec_rht64("moe gate/up", gu_cols, gu_bpr, x, quant_q16, quant_scales)?
    } else {
        prepare_quant_vec("moe gate/up", gu_cols, gu_bpr, x, quant_q16, quant_scales)?
    };
    let dn_n16 = dn_bpr * BLOCK;
    let gu_plane_bytes = if slots[0].gate_up.wants_planes() {
        nq4_planes_bytes(gu_bpr)
    } else {
        0
    };
    let dn_plane_bytes = if slots[0].down.wants_planes() {
        nq4_planes_bytes(dn_bpr)
    } else {
        0
    };
    // `gu_planes` and per-expert `dn_planes` overlap in time inside the fused
    // dispatch, so each gets its own disjoint region in `planes_buf`.
    let need_planes = gu_plane_bytes + k * dn_plane_bytes;

    MOE_BATCH_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.gate_up.len() < k * gu_rows {
            buf.gate_up.resize(k * gu_rows, 0.0);
        }
        if buf.act.len() < k * width {
            buf.act.resize(k * width, 0.0);
        }
        if buf.expert_out.len() < k * hidden {
            buf.expert_out.resize(k * hidden, 0.0);
        }
        if buf.down_q16.len() < k * dn_n16 {
            buf.down_q16.resize(k * dn_n16, 0);
        }
        if buf.down_scales.len() < k * dn_bpr {
            buf.down_scales.resize(k * dn_bpr, 0.0);
        }
        if buf.planes.len() < need_planes {
            buf.planes.resize(need_planes, 0);
        }
        let MoeBatchScratch {
            gate_up: gu_buf,
            act: act_buf,
            expert_out: out_buf,
            down_q16,
            down_scales,
            planes: planes_buf,
        } = &mut *buf;

        let (gu_planes_buf, dn_planes_buf) = planes_buf[..need_planes].split_at_mut(gu_plane_bytes);
        let gu_planes = if gu_plane_bytes > 0 {
            fill_nq4_planes(gu_planes_buf, &gu_qx, gu_bpr)
        } else {
            None
        };
        let spec = parallel::FusedMoeSpec {
            gu_rows,
            gu_bpr,
            gu_cols,
            gu_qx,
            gu_planes,
            width,
            dn_rows: hidden,
            dn_bpr,
            dn_cols,
            dn_plane_bytes,
        };
        {
            let _fused = profile::host_moe::scope(profile::host_moe::Phase::FusedDispatch);
            parallel::moe_fused_decoded_batch(
                &spec,
                slots,
                parallel::FusedMoeBuffers {
                    gate_up: &mut gu_buf[..k * gu_rows],
                    act: &mut act_buf[..k * width],
                    down_q16: &mut down_q16[..k * dn_n16],
                    down_scales: &mut down_scales[..k * dn_bpr],
                    dn_planes: dn_planes_buf,
                    expert_out: &mut out_buf[..k * hidden],
                },
                |act_s, gu_s| activate_single_slot(act_s, gu_s, width, rows, activation),
            );
        }

        {
            let _red = profile::host_moe::scope(profile::host_moe::Phase::Reduce);
            accumulate_weighted_slots(out, &out_buf[..k * hidden], active, hidden);
        }
        Ok(())
    })
}

#[inline]
fn activate_single_slot(
    act: &mut [f32],
    gu: &[f32],
    width: usize,
    rows: StackedRows,
    activation: MoEActivation,
) {
    if rows == StackedRows::Halves {
        for (unit, value) in act.iter_mut().enumerate() {
            *value = activated(gu[unit], gu[width + unit], activation);
        }
    } else {
        for (unit, value) in act.iter_mut().enumerate() {
            *value = activated(gu[2 * unit], gu[2 * unit + 1], activation);
        }
    }
}

/// Units of interleaved gate/up rows one worker takes in [`activate_slots`].
const ACTIVATION_CHUNK: usize = 128;

/// Units below which the activation stays on the calling thread. One unit is
/// two `tanh` calls and a sigmoid, so the dispatch has to be amortised over
/// several thousand of them to pay for itself.
const ACTIVATION_MIN_PARALLEL: usize = 4096;

/// Applies the routed block's activation across every active slot at once.
///
/// `gate_up` holds `slots` blocks of `2 * width` values, slot `s` at
/// `s * 2 * width`, ordered within the slot by `rows`. With interleaved rows
/// the flat array is interleaved unit by unit across the whole block, so a
/// chunk of `act` and twice as long a chunk of `gate_up` describe the same
/// units and the work splits on any chunk boundary.
fn activate_slots(
    act: &mut [f32],
    gate_up: &[f32],
    width: usize,
    rows: StackedRows,
    activation: MoEActivation,
) {
    if rows == StackedRows::Halves {
        let activate = |(act, gu): (&mut [f32], &[f32])| {
            for (unit, value) in act.iter_mut().enumerate() {
                *value = activated(gu[unit], gu[width + unit], activation);
            }
        };
        if act.len() >= ACTIVATION_MIN_PARALLEL {
            parallel::init();
            act.par_chunks_mut(width)
                .zip(gate_up.par_chunks(2 * width))
                .for_each(activate);
        } else {
            act.chunks_mut(width)
                .zip(gate_up.chunks(2 * width))
                .for_each(activate);
        }
        return;
    }
    if act.len() >= ACTIVATION_MIN_PARALLEL {
        parallel::init();
        act.par_chunks_mut(ACTIVATION_CHUNK)
            .zip(gate_up.par_chunks(2 * ACTIVATION_CHUNK))
            .for_each(|(act, gate_up)| {
                for (unit, value) in act.iter_mut().enumerate() {
                    *value = activated(gate_up[2 * unit], gate_up[2 * unit + 1], activation);
                }
            });
        return;
    }
    for (slot, act) in act.chunks_mut(width).enumerate() {
        let gu = &gate_up[slot * 2 * width..(slot + 1) * 2 * width];
        for (unit, value) in act.iter_mut().enumerate() {
            *value = activated(gu[2 * unit], gu[2 * unit + 1], activation);
        }
    }
}

fn native_expert_matvec_batch<'a>(
    dst: &mut [f32],
    mat: &NativeExpertMat,
    active: &[(usize, f32)],
    x_for_slot: impl Fn(usize) -> &'a [f32] + Sync,
    name: &str,
) -> Result<(), ForwardError> {
    let k = active.len();
    let rows = mat.layout.rows;
    let cols = mat.layout.cols;
    let format = mat.layout.format;
    let packed_cols = mat.layout.packed_cols();
    let scale_cols = mat.layout.scale_cols();

    let mut slices = Vec::with_capacity(k);
    for &(expert, _) in active {
        let s = mat.expert_slices(expert).ok_or_else(|| {
            shape_error(
                name,
                format!("expert {expert} out of range ({})", mat.layout.experts),
            )
        })?;
        slices.push(s);
    }

    const MIN_PARALLEL_WORK: usize = 16_384;
    if k * rows * cols >= MIN_PARALLEL_WORK && rows >= 1 {
        parallel::init();
        let hw = rayon::current_num_threads().max(1);
        let chunks_per_expert = ((hw * 4) / k).max(1).min(rows);
        let per = rows.div_ceil(chunks_per_expert);
        let mut jobs: Vec<(usize, usize, &mut [f32])> = Vec::with_capacity(k * chunks_per_expert);
        for (slot, slot_dst) in dst.chunks_mut(rows).enumerate() {
            let mut r0 = 0usize;
            for chunk in slot_dst.chunks_mut(per) {
                let len = chunk.len();
                jobs.push((slot, r0, chunk));
                r0 += len;
            }
        }
        jobs.into_par_iter().for_each(|(slot, r0, out)| {
            let r1 = r0 + out.len();
            let (codes, scales, factor) = slices[slot];
            let x = x_for_slot(slot);
            let c_sub = &codes[r0 * packed_cols..r1 * packed_cols];
            let s_sub = &scales[r0 * scale_cols..r1 * scale_cols];
            run_native_expert_rows(format, out, c_sub, s_sub, factor, cols, x);
        });
    } else {
        for (slot, slot_dst) in dst.chunks_mut(rows).enumerate() {
            let (codes, scales, factor) = slices[slot];
            let x = x_for_slot(slot);
            run_native_expert_rows(format, slot_dst, codes, scales, factor, cols, x);
        }
    }
    Ok(())
}

fn stacked_matvec(
    dst: &mut [f32],
    mat: &StackedMat,
    expert: usize,
    x: &[f32],
    name: &str,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    match mat {
        StackedMat::Dense(dense) => {
            let rows = dst.len();
            let row = expert * rows;
            let view = dense
                .slice_rows(row, row + rows)
                .map_err(|err| shape_error(name, err.to_string()))?;
            dense_matvec(dst, &view, x, name)
        }
        StackedMat::Native(native) => native_expert_matvec(dst, native, expert, x, name),
        StackedMat::Quant(quant) => {
            let rows = dst.len();
            let cols = quant.cols;
            let end = (expert + 1)
                .checked_mul(rows)
                .filter(|&end| end <= quant.rows)
                .ok_or_else(|| shape_error(name, format!("expert {expert} is past the stack")))?;
            if x.len() < cols || !decodes_in_stacked_matvec(quant.dtype) {
                return Err(shape_error(
                    name,
                    format!("{} stack over {} activations", quant.dtype, x.len()),
                ));
            }
            let layout = quant_layout(quant.rows, cols, quant.dtype, quant.raw().len())
                .map_err(|message| shape_error(name, message))?;
            let bpr = layout.blocks_per_row;
            let decoded = raw_decoded_weights(name, quant)?.slice_rows(end - rows, bpr);
            let qx = if decoded.wants_rht64() {
                prepare_quant_vec_rht64(name, cols, bpr, x, quant_q16, quant_scales)?
            } else {
                prepare_quant_vec(name, cols, bpr, x, quant_q16, quant_scales)?
            };
            parallel::quant_matvec_decoded(dst, &decoded, bpr, &qx, cols);
            Ok(())
        }
    }
}

/// Evaluates `dst[r] = dot(W[expert, r, ..], x)` directly from a native
/// `NVFP4` or `MXFP8` stacked expert payload, decoding each block in `f32`
/// without materializing a decoded weight buffer.
fn native_expert_matvec(
    dst: &mut [f32],
    mat: &NativeExpertMat,
    expert: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    let rows = mat.layout.rows;
    let cols = mat.layout.cols;
    if dst.len() != rows {
        return Err(shape_error(
            name,
            format!("output len {} != expert rows {rows}", dst.len()),
        ));
    }
    if x.len() < cols {
        return Err(shape_error(
            name,
            format!("input len {} < expert cols {cols}", x.len()),
        ));
    }
    let x = &x[..cols];
    let (codes, scales, factor) = mat.expert_slices(expert).ok_or_else(|| {
        shape_error(
            name,
            format!("expert {expert} out of range ({})", mat.layout.experts),
        )
    })?;

    const MIN_PARALLEL_WORK: usize = 16_384;
    let format = mat.layout.format;
    if rows >= 2 && rows.saturating_mul(cols) >= MIN_PARALLEL_WORK {
        parallel::init();
        let hw = rayon::current_num_threads().max(1).min(rows);
        let per = rows.div_ceil(hw * 4);
        let packed_cols = mat.layout.packed_cols();
        let scale_cols = mat.layout.scale_cols();
        dst.par_chunks_mut(per)
            .enumerate()
            .for_each(|(chunk, out)| {
                let r0 = chunk * per;
                let r1 = r0 + out.len();
                let c_sub = &codes[r0 * packed_cols..r1 * packed_cols];
                let s_sub = &scales[r0 * scale_cols..r1 * scale_cols];
                run_native_expert_rows(format, out, c_sub, s_sub, factor, cols, x);
            });
    } else {
        run_native_expert_rows(format, dst, codes, scales, factor, cols, x);
    }
    Ok(())
}

fn run_native_expert_rows(
    format: ExpertFormat,
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    match format {
        ExpertFormat::NvFp4 => nvfp4_matvec_rows(dst, codes, scales, factor, cols, x),
        ExpertFormat::MxFp8 => mxfp8_matvec_rows(dst, codes, scales, cols, x),
    }
}

fn nvfp4_matvec_rows(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let features = cpu::features();
        if features.avx2 && features.fma {
            // SAFETY: runtime check confirmed AVX2 and FMA support.
            unsafe { nvfp4_matvec_rows_avx2(dst, codes, scales, factor, cols, x) };
            return;
        }
    }
    nvfp4_matvec_rows_scalar(dst, codes, scales, factor, cols, x);
}

fn nvfp4_matvec_rows_scalar(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    for (r, out) in dst.iter_mut().enumerate() {
        let prow = &codes[r * packed_cols..(r + 1) * packed_cols];
        let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
        let mut row_sum = 0.0f32;
        for (b, &scale_byte) in srow.iter().enumerate() {
            let scale = e4m3_to_f32(scale_byte) * factor;
            let pblock = &prow[b * 8..(b + 1) * 8];
            let xblock = &x[b * 16..(b + 1) * 16];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for j in 0..4 {
                let b0 = pblock[j * 2];
                let b1 = pblock[j * 2 + 1];
                s0 += E2M1_VALUES[usize::from(b0 & 0x0F)] * xblock[j * 4]
                    + E2M1_VALUES[usize::from(b0 >> 4)] * xblock[j * 4 + 1];
                s1 += E2M1_VALUES[usize::from(b1 & 0x0F)] * xblock[j * 4 + 2]
                    + E2M1_VALUES[usize::from(b1 >> 4)] * xblock[j * 4 + 3];
            }
            row_sum += scale * (s0 + s1);
        }
        *out = row_sum;
    }
}

fn mxfp8_matvec_rows(dst: &mut [f32], codes: &[u8], scales: &[u8], cols: usize, x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        let features = cpu::features();
        if features.avx2 && features.fma {
            // SAFETY: runtime check confirmed AVX2 and FMA support.
            unsafe { mxfp8_matvec_rows_avx2(dst, codes, scales, cols, x) };
            return;
        }
    }
    mxfp8_matvec_rows_scalar(dst, codes, scales, cols, x);
}

fn mxfp8_matvec_rows_scalar(dst: &mut [f32], codes: &[u8], scales: &[u8], cols: usize, x: &[f32]) {
    let scale_cols = cols / 32;
    for (r, out) in dst.iter_mut().enumerate() {
        let prow = &codes[r * cols..(r + 1) * cols];
        let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
        let mut row_sum = 0.0f32;
        for (b, &scale_byte) in srow.iter().enumerate() {
            let scale = e8m0_to_f32(scale_byte);
            let pblock = &prow[b * 32..(b + 1) * 32];
            let xblock = &x[b * 32..(b + 1) * 32];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for j in (0..32).step_by(4) {
                s0 += e4m3_to_f32(pblock[j]) * xblock[j];
                s1 += e4m3_to_f32(pblock[j + 1]) * xblock[j + 1];
                s2 += e4m3_to_f32(pblock[j + 2]) * xblock[j + 2];
                s3 += e4m3_to_f32(pblock[j + 3]) * xblock[j + 3];
            }
            row_sum += scale * ((s0 + s1) + (s2 + s3));
        }
        *out = row_sum;
    }
}

/// Horizontal sum of eight f32 lanes, reduced the way [`mantle_ops::dot`] reduces.
///
/// # Safety
///
/// Requires AVX2 and FMA, which every caller's `target_feature` already states.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    // SAFETY: AVX2 is active on this function.
    unsafe { mantle_ops::hsum_avx2(v) }
}

#[allow(clippy::too_many_arguments)]
fn native_expert_matmat_rows(
    format: ExpertFormat,
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    rows_out: usize,
    cols: usize,
    x: &[f32],
    n_tok: usize,
    x_even: &mut [f32],
    x_odd: &mut [f32],
    decoded: &mut [f32],
) {
    if rows_out == 0 || cols == 0 || n_tok == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let features = cpu::features();
        if features.avx2 && features.fma {
            // SAFETY: runtime check confirmed AVX2 and FMA support.
            unsafe {
                match format {
                    ExpertFormat::NvFp4 => nvfp4_matmat_rows_avx2(
                        dst, codes, scales, factor, rows_out, cols, x, n_tok, x_even, x_odd,
                    ),
                    ExpertFormat::MxFp8 => {
                        mxfp8_matmat_rows_avx2(dst, codes, scales, rows_out, cols, x, n_tok);
                    }
                }
            }
            return;
        }
    }
    let _ = (x_even, x_odd);
    let (packed_cols, scale_cols) = match format {
        ExpertFormat::NvFp4 => (cols / 2, cols / 16),
        ExpertFormat::MxFp8 => (cols, cols / 32),
    };
    for row in 0..rows_out {
        let rc = &codes[row * packed_cols..(row + 1) * packed_cols];
        let rs = &scales[row * scale_cols..(row + 1) * scale_cols];
        decode_native_expert_row(format, rc, rs, factor, &mut decoded[..cols]);
        for slot in 0..n_tok {
            dst[slot * rows_out + row] =
                dot_f32(&decoded[..cols], &x[slot * cols..(slot + 1) * cols]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Nvfp4ConstsAvx2 {
    mag: std::arch::x86_64::__m256,
    mask_lo: std::arch::x86_64::__m256i,
    mask_low3: std::arch::x86_64::__m256i,
    mask_sign: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl Nvfp4ConstsAvx2 {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            mag: _mm256_setr_ps(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
            mask_lo: _mm256_set1_epi32(0x0F),
            mask_low3: _mm256_set1_epi32(0x07),
            mask_sign: _mm256_set1_epi32(0x08),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_16(
        &self,
        p_ptr: *const u8,
    ) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `p_ptr` reads 8 valid bytes under AVX2+FMA.
        unsafe {
            let bytes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p_ptr.cast::<__m128i>()));
            let lo_codes = _mm256_and_si256(bytes, self.mask_lo);
            let hi_codes = _mm256_srli_epi32(bytes, 4);

            let lo_mag =
                _mm256_permutevar8x32_ps(self.mag, _mm256_and_si256(lo_codes, self.mask_low3));
            let lo_sgn = _mm256_slli_epi32(_mm256_and_si256(lo_codes, self.mask_sign), 28);
            let w_lo = _mm256_xor_ps(lo_mag, _mm256_castsi256_ps(lo_sgn));

            let hi_mag =
                _mm256_permutevar8x32_ps(self.mag, _mm256_and_si256(hi_codes, self.mask_low3));
            let hi_sgn = _mm256_slli_epi32(_mm256_and_si256(hi_codes, self.mask_sign), 28);
            let w_hi = _mm256_xor_ps(hi_mag, _mm256_castsi256_ps(hi_sgn));
            (w_lo, w_hi)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nvfp4_matvec_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    use std::arch::x86_64::*;
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    // SAFETY: AVX2+FMA are active on this function.
    let c = unsafe { Nvfp4ConstsAvx2::new() };
    let half = cols / 2;

    // `x` is read once per weight row, and NVFP4 interleaves the even and odd
    // columns into one accumulator pair, so the deinterleave is hoisted out of
    // the row loop: four shuffles per row become four per call.
    NVFP4_X_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < cols {
            buf.resize(cols, 0.0);
        }
        let (x_even, x_odd) = buf.split_at_mut(half);
        // SAFETY: AVX2 and FMA are active on this function, and
        // `deinterleave_x` reads `cols` and writes `half` values into each half.
        unsafe { deinterleave_x(&x[..cols], x_even, x_odd) };

        for (r, out) in dst.iter_mut().enumerate() {
            let prow = &codes[r * packed_cols..(r + 1) * packed_cols];
            let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
            let mut row_acc = _mm256_setzero_ps();
            for (b, &scale_byte) in srow.iter().enumerate() {
                let scale = _mm256_set1_ps(e4m3_to_f32(scale_byte) * factor);
                // SAFETY: `b * 8 + 8 <= packed_cols` and `b * 8 + 8 <= half`.
                unsafe {
                    let (w_lo, w_hi) = c.decode_16(prow.as_ptr().add(b * 8));
                    let ev = _mm256_loadu_ps(x_even.as_ptr().add(b * 8));
                    let od = _mm256_loadu_ps(x_odd.as_ptr().add(b * 8));

                    let dot = _mm256_fmadd_ps(w_lo, ev, _mm256_mul_ps(w_hi, od));
                    row_acc = _mm256_fmadd_ps(scale, dot, row_acc);
                }
            }
            // SAFETY: `hsum_avx2` requires AVX2+FMA, active on this function.
            *out = unsafe { hsum_avx2(row_acc) };
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn nvfp4_matmat_tile_avx2<const T: usize>(
    c: &Nvfp4ConstsAvx2,
    dst: *mut f32,
    codes: *const u8,
    scales: *const u8,
    factor: f32,
    rows_out: usize,
    packed_cols: usize,
    scale_cols: usize,
    ev_ptrs: [*const f32; T],
    od_ptrs: [*const f32; T],
) {
    use std::arch::x86_64::*;
    for r in 0..rows_out {
        // SAFETY: caller validated bounds for `rows_out`, `packed_cols`, `scale_cols`, and `ev_ptrs`/`od_ptrs`.
        unsafe {
            let prow = codes.add(r * packed_cols);
            let srow = scales.add(r * scale_cols);
            let mut acc = [_mm256_setzero_ps(); T];
            for b in 0..scale_cols {
                let scale = _mm256_set1_ps(e4m3_to_f32(*srow.add(b)) * factor);
                let (w_lo, w_hi) = c.decode_16(prow.add(b * 8));
                let ws_lo = _mm256_mul_ps(w_lo, scale);
                let ws_hi = _mm256_mul_ps(w_hi, scale);
                let off = b * 8;
                for t in 0..T {
                    let ev = _mm256_loadu_ps(ev_ptrs[t].add(off));
                    let od = _mm256_loadu_ps(od_ptrs[t].add(off));
                    acc[t] = _mm256_fmadd_ps(ws_lo, ev, _mm256_fmadd_ps(ws_hi, od, acc[t]));
                }
            }
            for (t, acc_t) in acc.into_iter().enumerate() {
                *dst.add(t * rows_out + r) = hsum_avx2(acc_t);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn nvfp4_matmat_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    rows_out: usize,
    cols: usize,
    x: &[f32],
    n_tok: usize,
    x_even: &mut [f32],
    x_odd: &mut [f32],
) {
    assert!(cols.is_multiple_of(16), "nvfp4 requires cols % 16 == 0");
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    let half = cols / 2;
    assert!(dst.len() >= n_tok * rows_out);
    assert!(codes.len() >= rows_out * packed_cols);
    assert!(scales.len() >= rows_out * scale_cols);
    assert!(x.len() >= n_tok * cols);
    assert!(x_even.len() >= n_tok * half && x_odd.len() >= n_tok * half);

    for slot in 0..n_tok {
        // SAFETY: AVX2+FMA active and bounds asserted above.
        unsafe {
            deinterleave_x(
                &x[slot * cols..(slot + 1) * cols],
                &mut x_even[slot * half..(slot + 1) * half],
                &mut x_odd[slot * half..(slot + 1) * half],
            );
        }
    }
    // SAFETY: AVX2+FMA active.
    let c = unsafe { Nvfp4ConstsAvx2::new() };
    let mut t0 = 0usize;
    while t0 + 4 <= n_tok {
        // SAFETY: `t0 + 4 <= n_tok` and bounds asserted above.
        unsafe {
            let ev = [
                x_even.as_ptr().add(t0 * half),
                x_even.as_ptr().add((t0 + 1) * half),
                x_even.as_ptr().add((t0 + 2) * half),
                x_even.as_ptr().add((t0 + 3) * half),
            ];
            let od = [
                x_odd.as_ptr().add(t0 * half),
                x_odd.as_ptr().add((t0 + 1) * half),
                x_odd.as_ptr().add((t0 + 2) * half),
                x_odd.as_ptr().add((t0 + 3) * half),
            ];
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                factor,
                rows_out,
                packed_cols,
                scale_cols,
                ev,
                od,
            );
        }
        t0 += 4;
    }
    if t0 + 2 <= n_tok {
        // SAFETY: `t0 + 2 <= n_tok` and bounds asserted above.
        unsafe {
            let ev = [
                x_even.as_ptr().add(t0 * half),
                x_even.as_ptr().add((t0 + 1) * half),
            ];
            let od = [
                x_odd.as_ptr().add(t0 * half),
                x_odd.as_ptr().add((t0 + 1) * half),
            ];
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                factor,
                rows_out,
                packed_cols,
                scale_cols,
                ev,
                od,
            );
        }
        t0 += 2;
    }
    if t0 < n_tok {
        // SAFETY: `t0 < n_tok` and bounds asserted above.
        unsafe {
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                factor,
                rows_out,
                packed_cols,
                scale_cols,
                [x_even.as_ptr().add(t0 * half)],
                [x_odd.as_ptr().add(t0 * half)],
            );
        }
    }
}

/// Splits `cols` activations into the even and odd column halves the NVFP4
/// accumulator pair consumes, eight at a time.
///
/// # Safety
///
/// Requires AVX2. `even` and `odd` must each hold `cols / 2` values and `x` must
/// hold `cols`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn deinterleave_x(x: &[f32], even: &mut [f32], odd: &mut [f32]) {
    use std::arch::x86_64::*;
    let half = even.len();
    let mut i = 0usize;
    while i + 8 <= half {
        // SAFETY: `2 * i + 16 <= 2 * half` and `i + 8 <= half`.
        unsafe {
            let x0 = _mm256_loadu_ps(x.as_ptr().add(2 * i));
            let x1 = _mm256_loadu_ps(x.as_ptr().add(2 * i + 8));
            let ev = _mm256_castpd_ps(_mm256_permute4x64_pd(
                _mm256_castps_pd(_mm256_shuffle_ps(x0, x1, 0x88)),
                0xD8,
            ));
            let od = _mm256_castpd_ps(_mm256_permute4x64_pd(
                _mm256_castps_pd(_mm256_shuffle_ps(x0, x1, 0xDD)),
                0xD8,
            ));
            _mm256_storeu_ps(even.as_mut_ptr().add(i), ev);
            _mm256_storeu_ps(odd.as_mut_ptr().add(i), od);
        }
        i += 8;
    }
    while i < half {
        even[i] = x[2 * i];
        odd[i] = x[2 * i + 1];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct E4m3ConstsAvx2 {
    mask_sign: std::arch::x86_64::__m256i,
    mask_abs: std::arch::x86_64::__m256i,
    exp_bias: std::arch::x86_64::__m256i,
    sub_thresh: std::arch::x86_64::__m256i,
    nan_code: std::arch::x86_64::__m256i,
    sub_scale: std::arch::x86_64::__m256,
    nan_val: std::arch::x86_64::__m256,
}

#[cfg(target_arch = "x86_64")]
impl E4m3ConstsAvx2 {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            mask_sign: _mm256_set1_epi32(0x80),
            mask_abs: _mm256_set1_epi32(0x7F),
            exp_bias: _mm256_set1_epi32(120 << 23),
            sub_thresh: _mm256_set1_epi32(8),
            nan_code: _mm256_set1_epi32(0x7F),
            sub_scale: _mm256_set1_ps(1.0 / 512.0),
            nan_val: _mm256_set1_ps(f32::NAN),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_8(&self, p_ptr: *const u8) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `p_ptr` reads 8 valid bytes under AVX2+FMA.
        unsafe {
            let bytes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p_ptr.cast()));
            let sign = _mm256_slli_epi32(_mm256_and_si256(bytes, self.mask_sign), 24);
            let abs = _mm256_and_si256(bytes, self.mask_abs);
            let norm_bits = _mm256_add_epi32(_mm256_slli_epi32(abs, 20), self.exp_bias);
            let sub_f = _mm256_mul_ps(_mm256_cvtepi32_ps(abs), self.sub_scale);
            let is_sub = _mm256_cmpgt_epi32(self.sub_thresh, abs);
            let mut mag_f = _mm256_blendv_ps(
                _mm256_castsi256_ps(norm_bits),
                sub_f,
                _mm256_castsi256_ps(is_sub),
            );
            let is_nan = _mm256_cmpeq_epi32(abs, self.nan_code);
            mag_f = _mm256_blendv_ps(mag_f, self.nan_val, _mm256_castsi256_ps(is_nan));
            _mm256_or_ps(mag_f, _mm256_castsi256_ps(sign))
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mxfp8_matvec_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    cols: usize,
    x: &[f32],
) {
    use std::arch::x86_64::*;
    let scale_cols = cols / 32;
    // SAFETY: AVX2+FMA active on this function.
    let c = unsafe { E4m3ConstsAvx2::new() };

    for (r, out) in dst.iter_mut().enumerate() {
        let prow = &codes[r * cols..(r + 1) * cols];
        let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
        let mut row_acc = _mm256_setzero_ps();
        for (b, &scale_byte) in srow.iter().enumerate() {
            let scale = _mm256_set1_ps(e8m0_to_f32(scale_byte));
            let mut block_acc = _mm256_setzero_ps();
            for chunk in 0..4 {
                let off = b * 32 + chunk * 8;
                // SAFETY: `off + 8 <= cols`.
                unsafe {
                    let w = c.decode_8(prow.as_ptr().add(off));
                    let xv = _mm256_loadu_ps(x.as_ptr().add(off));
                    block_acc = _mm256_fmadd_ps(w, xv, block_acc);
                }
            }
            row_acc = _mm256_fmadd_ps(scale, block_acc, row_acc);
        }
        // SAFETY: `hsum_avx2` requires AVX2+FMA, active on this function.
        *out = unsafe { hsum_avx2(row_acc) };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp8_matmat_tile_avx2<const T: usize>(
    c: &E4m3ConstsAvx2,
    dst: *mut f32,
    codes: *const u8,
    scales: *const u8,
    rows_out: usize,
    cols: usize,
    scale_cols: usize,
    x_ptrs: [*const f32; T],
) {
    use std::arch::x86_64::*;
    for r in 0..rows_out {
        // SAFETY: caller validated bounds for `rows_out`, `cols`, `scale_cols`, and `x_ptrs`.
        unsafe {
            let prow = codes.add(r * cols);
            let srow = scales.add(r * scale_cols);
            let mut acc = [_mm256_setzero_ps(); T];
            for b in 0..scale_cols {
                let scale = _mm256_set1_ps(e8m0_to_f32(*srow.add(b)));
                for chunk in 0..4 {
                    let off = b * 32 + chunk * 8;
                    let w = c.decode_8(prow.add(off));
                    let ws = _mm256_mul_ps(w, scale);
                    for t in 0..T {
                        let xv = _mm256_loadu_ps(x_ptrs[t].add(off));
                        acc[t] = _mm256_fmadd_ps(ws, xv, acc[t]);
                    }
                }
            }
            for (t, acc_t) in acc.into_iter().enumerate() {
                *dst.add(t * rows_out + r) = hsum_avx2(acc_t);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mxfp8_matmat_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    rows_out: usize,
    cols: usize,
    x: &[f32],
    n_tok: usize,
) {
    assert!(cols.is_multiple_of(32), "mxfp8 requires cols % 32 == 0");
    let scale_cols = cols / 32;
    assert!(dst.len() >= n_tok * rows_out);
    assert!(codes.len() >= rows_out * cols);
    assert!(scales.len() >= rows_out * scale_cols);
    assert!(x.len() >= n_tok * cols);

    // SAFETY: AVX2+FMA active on this function.
    let c = unsafe { E4m3ConstsAvx2::new() };
    let mut t0 = 0usize;
    while t0 + 4 <= n_tok {
        // SAFETY: `t0 + 4 <= n_tok` and bounds asserted above.
        unsafe {
            mxfp8_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                rows_out,
                cols,
                scale_cols,
                [
                    x.as_ptr().add(t0 * cols),
                    x.as_ptr().add((t0 + 1) * cols),
                    x.as_ptr().add((t0 + 2) * cols),
                    x.as_ptr().add((t0 + 3) * cols),
                ],
            );
        }
        t0 += 4;
    }
    if t0 + 2 <= n_tok {
        // SAFETY: `t0 + 2 <= n_tok` and bounds asserted above.
        unsafe {
            mxfp8_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                rows_out,
                cols,
                scale_cols,
                [x.as_ptr().add(t0 * cols), x.as_ptr().add((t0 + 1) * cols)],
            );
        }
        t0 += 2;
    }
    if t0 < n_tok {
        // SAFETY: `t0 < n_tok` and bounds asserted above.
        unsafe {
            mxfp8_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                rows_out,
                cols,
                scale_cols,
                [x.as_ptr().add(t0 * cols)],
            );
        }
    }
}

/// Borrow a u16 payload: even length and a two-byte-aligned
/// pointer. MCF aligns tensor payloads, so the byte-wise fallback below is
/// defensive rather than used.
fn bytes_as_u16(raw: &[u8]) -> Option<&[u16]> {
    if raw.is_empty() || !raw.len().is_multiple_of(2) {
        return None;
    }
    if !(raw.as_ptr() as usize).is_multiple_of(2) {
        return None;
    }
    // SAFETY: the length is a whole number of u16 and the pointer satisfies
    // u16's alignment. The shared result borrows the same immutable mapping for
    // the same lifetime, so no aliasing rule is broken.
    Some(unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u16>(), raw.len() / 2) })
}

/// Borrow an int8 payload. No alignment requirement, so this rejects only a
/// byte length that is not a whole number of elements (it always is).
fn bytes_as_i8(raw: &[u8]) -> Option<&[i8]> {
    if raw.is_empty() {
        return None;
    }
    // SAFETY: every byte pattern is a valid i8 and the pointer is aligned for
    // i8 by construction. The borrow is shared and lives as long as `raw`.
    Some(unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<i8>(), raw.len()) })
}

#[allow(clippy::too_many_arguments)]
fn fp16_matvec_words(
    dst: &mut [f32],
    words: &[[u8; 2]],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
    label: &str,
    convert: fn([u8; 2]) -> f32,
) -> Result<(), ForwardError> {
    for (r, out) in dst.iter_mut().enumerate() {
        let row = words
            .get(r * stride..r * stride + cols)
            .ok_or_else(|| shape_error(name, format!("{label} row out of range")))?;
        let mut sum = 0.0f32;
        let mut j = 0usize;
        while j + 8 <= cols {
            let mut group = convert(row[j]) * x[j];
            for k in 1..8 {
                group += convert(row[j + k]) * x[j + k];
            }
            sum += group;
            j += 8;
        }
        while j < cols {
            sum += convert(row[j]) * x[j];
            j += 1;
        }
        *out = sum;
    }
    Ok(())
}

/// BF16 matvec for an unaligned payload, reproducing `matVecRangeBF16Scalar`:
/// eight products summed left to right per group, then the scalar tail.
fn bf16_matvec_bytes(
    dst: &mut [f32],
    raw: &[u8],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    let (words, remainder) = raw.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(shape_error(name, "bf16 payload has an odd byte length"));
    }
    fp16_matvec_words(dst, words, stride, cols, x, name, "bf16", bf16_of)
}

fn bf16_of(chunk: [u8; 2]) -> f32 {
    bf16::bf16_to_f32(u16::from_le_bytes(chunk))
}

fn f16_of(chunk: [u8; 2]) -> f32 {
    mcf::fp16_to_f32(u16::from_le_bytes(chunk))
}

/// F16 matvec, reproducing `matVecRangeF16Scalar`.
fn f16_matvec(
    dst: &mut [f32],
    words: &[[u8; 2]],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    fp16_matvec_words(dst, words, stride, cols, x, name, "f16", f16_of)
}

/// F32 matvec: one eight-lane FMA accumulator fed in element order, lanes
/// summed left to right, then a scalar tail (or a plain left-to-right sum
/// without AVX2).
fn f32_matvec(
    dst: &mut [f32],
    words: &[[u8; 4]],
    stride: usize,
    cols: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    let f = cpu::features();
    let simd_order = f.avx2 && f.fma;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = words
            .get(r * stride..r * stride + cols)
            .ok_or_else(|| shape_error(name, "f32 row out of range"))?;
        let mut sum = 0.0f32;
        if simd_order {
            let mut acc = [0.0f32; 8];
            let mut j = 0usize;
            while j + 8 <= cols {
                for k in 0..8 {
                    let w = f32::from_le_bytes(row[j + k]);
                    acc[k] = w.mul_add(x[j + k], acc[k]);
                }
                j += 8;
            }
            let mut group = acc[0];
            for lane in &acc[1..] {
                group += *lane;
            }
            sum += group;
            while j < cols {
                sum += f32::from_le_bytes(row[j]) * x[j];
                j += 1;
            }
        } else {
            for (j, chunk) in row.iter().enumerate() {
                sum += f32::from_le_bytes(*chunk) * x[j];
            }
        }
        *out = sum;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Embedding row lookup
// ---------------------------------------------------------------------------

pub(crate) fn quant_mat(weight: &Weight) -> QuantMat<'_> {
    let mat = weight.mat();
    QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: None,
        packed4x8: weight.packed4().map(|packed| Packed4x8Ref {
            data: &packed.data,
            groups: packed.groups,
            blocks_per_row: packed.blocks_per_row,
        }),
    }
}

/// The quant view the batched GEMM dispatcher reads, including the load-time
/// int8 cache. `quant_mat` deliberately leaves the cache out for the packed-4
/// decode matvec, which must read the repacked payload instead.
pub(crate) fn quant_mat_for_batch(weight: &Weight) -> QuantMat<'_> {
    let mat = weight.mat();
    QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: weight.quant_cache().map(|cache| QuantCacheRef {
            q: &cache.q,
            scales: &cache.scales,
            blocks_per_row: cache.blocks_per_row,
        }),
        packed4x8: weight.packed4().map(|packed| Packed4x8Ref {
            data: &packed.data,
            groups: packed.groups,
            blocks_per_row: packed.blocks_per_row,
        }),
    }
}

/// Borrow a f32 payload, mirroring `bytes_as_u16`. MCF aligns
/// tensor payloads to at least four bytes, so the alignment check is
/// validation-first rather than an assumption.
pub(crate) fn bytes_as_f32(raw: &[u8]) -> Option<&[f32]> {
    if raw.is_empty() || !raw.len().is_multiple_of(4) {
        return None;
    }
    if !(raw.as_ptr() as usize).is_multiple_of(4) {
        return None;
    }
    // SAFETY: the length is a whole number of f32 and the pointer satisfies
    // f32's alignment. The shared result borrows the same immutable mapping for
    // the same lifetime, so no aliasing rule is broken.
    Some(unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<f32>(), raw.len() / 4) })
}

pub(crate) fn embed_row(weight: &Weight, tok: usize, out: &mut [f32]) -> Result<(), ForwardError> {
    let mat = weight.mat();
    if !matches!(weight, Weight::Dense { .. }) {
        return dequantize_row(out, &quant_mat(weight), tok)
            .map_err(|message| shape_error(weight.name(), message));
    }
    if tok >= mat.rows || out.len() < mat.cols {
        return Err(shape_error(
            weight.name(),
            format!(
                "token {tok} outside {} rows or output shorter than {}",
                mat.rows, mat.cols
            ),
        ));
    }
    let cols = mat.cols;
    let raw = mat.raw();
    let start = tok
        .checked_mul(mat.stride)
        .ok_or_else(|| shape_error(weight.name(), "row offset overflow"))?;
    match mat.dtype {
        DType::BF16 => {
            let (words, _) = raw.as_chunks::<2>();
            let row = words
                .get(start..start + cols)
                .ok_or_else(|| shape_error(weight.name(), "embedding row out of range"))?;
            for (dst, chunk) in out.iter_mut().zip(row) {
                *dst = bf16_of(*chunk);
            }
        }
        DType::F16 => {
            let (words, _) = raw.as_chunks::<2>();
            let row = words
                .get(start..start + cols)
                .ok_or_else(|| shape_error(weight.name(), "embedding row out of range"))?;
            for (dst, chunk) in out.iter_mut().zip(row) {
                *dst = f16_of(*chunk);
            }
        }
        DType::F32 => {
            let (words, _) = raw.as_chunks::<4>();
            let row = words
                .get(start..start + cols)
                .ok_or_else(|| shape_error(weight.name(), "embedding row out of range"))?;
            for (dst, chunk) in out.iter_mut().zip(row) {
                *dst = f32::from_le_bytes(*chunk);
            }
        }
        other => {
            return Err(unsupported(
                weight.name(),
                format!("embedding dtype {other}"),
            ));
        }
    }
    Ok(())
}

pub(crate) mod latent_loop;
pub(crate) mod qsa;
pub(crate) mod streams;
pub use streams::{
    advise_engram_shards, engram_prefetch_enabled, gather_engram_rows_into,
    prefetch_engram_block_rows,
};
#[cfg(test)]
mod tests;
use latent_loop::{GdpDims, GdpScratch, LatentLoopState, gdp_step, relu2_ffn_into};
use streams::{StreamDims, StreamScratch, Sublayer};
