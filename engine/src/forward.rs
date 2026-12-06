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

use mantle_kernels::gemm::layout::{Family, is_packed4_dtype, quant_layout};
use mantle_kernels::gemm::quant::{
    Packed4x8Ref, QuantCacheRef, QuantMat, dequantize_row, matvec_packed4, matvec_packed4_group,
};
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_kernels::quant::BLOCK;
use mantle_kernels::quant::{K6Weights, QuantVec, WScales};
use mantle_kernels::{bf16, cpu, parallel};
use mantle_ops::activations::{fast_softcap, sigmoid, silu, softcapped_swiglu, softplus};
use mantle_ops::attn::{AttnContext, run_attn_heads, run_attn_heads_slice};
use mantle_ops::elementwise::add;
use mantle_ops::fastmath::{fast_exp, gelu_vec, sigmoid_vec, silu_vec};
use mantle_ops::norm::rms_norm;
use mantle_ops::rope::apply_rope;
use mantle_ops::routing::select_routed_experts;
use mcf::{DType, E2M1_VALUES, ExpertFormat, e4m3_to_f32, e8m0_to_f32};
use rayon::prelude::*;

use crate::kv::AttnCache;
use crate::model::{Mat, NativeExpertMat};
use crate::prefill::{BatchScratch, PrefillStats};
use crate::profile::{self, Phase};
use crate::runtime::{
    ConvKernel, HiddenTaps, Instance, Layer, LoadedVec, MoEActivation, MoEExperts, MoELayer,
    StackedMat, TraceSink, Weight,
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
    /// Whether the batched prefill path may run. `MANTLE_CPU_BATCHED_PREFILL=0`
    /// forces the same fallback; this field also lets tests exercise the
    /// per-token path without touching the process environment.
    pub prefill_enabled: bool,
    /// Chunk size for batched prefill. 0 reads `MANTLE_CPU_MAX_BATCH` and then
    /// falls back to 64; any positive value is clamped to `[1, 4096]`.
    pub prefill_max_batch: usize,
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
            prefill_enabled: true,
            prefill_max_batch: 0,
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
    /// Widest delta key and value widths.
    pub(crate) delta_key: usize,
    pub(crate) delta_value: usize,
    /// Widest delta per-value-head width, also covering the per-head gate
    /// vectors `A_log`/`dt_bias`/`in_proj_a`/`in_proj_b`.
    pub(crate) delta_head: usize,
    pub(crate) mamba: MambaDims,
}

pub(crate) struct Scratch {
    pub(crate) x: Vec<f32>,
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
    pub(crate) delta_q: Vec<f32>,
    pub(crate) delta_k: Vec<f32>,
    pub(crate) delta_v: Vec<f32>,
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
}

impl Scratch {
    fn new(d: Dims) -> Self {
        Self {
            x: vec![0.0; d.hidden],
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
            delta_q: vec![0.0; d.delta_key],
            delta_k: vec![0.0; d.delta_key],
            delta_v: vec![0.0; d.delta_value],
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

/// A loaded dense decoder plus its reusable per-token state.
pub struct Model {
    pub(crate) instance: Instance,
    pub(crate) config: ForwardConfig,
    pub(crate) dims: Dims,
    pub(crate) scratch: Scratch,
    pub(crate) pos: usize,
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
}

impl Model {
    /// Validate every weight the dense path reads and allocate the scratch
    /// buffers. The instance is consumed because the model owns the caches.
    pub fn new(instance: Instance) -> Result<Self, ForwardError> {
        let config = ForwardConfig::from_instance(&instance);
        Self::with_config(instance, config)
    }

    pub fn with_config(instance: Instance, config: ForwardConfig) -> Result<Self, ForwardError> {
        let dims = validate(&instance)?;
        let scratch = Scratch::new(dims);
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
        Ok(Self {
            instance,
            config,
            dims,
            scratch,
            pos: 0,
            batch,
            max_batch,
            prefill_stats: PrefillStats::default(),
            prefill_fallbacks: 0,
            lm_head_runs: 0,
            hidden_taps: HiddenTaps::default(),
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

    /// Move the position counter without touching the caches (used when a
    /// verification block is rolled back).
    pub fn set_position(&mut self, pos: usize) {
        self.pos = pos;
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

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn max_context(&self) -> usize {
        self.instance.max_context
    }

    /// Lowers the context limit; never raises it. The caches grow in pages as
    /// positions arrive, so a lower limit bounds them without reallocating.
    pub(crate) fn limit_context(&mut self, context: usize) {
        self.instance.max_context = self.instance.max_context.min(context.max(1));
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
        for layer in &mut self.instance.layers {
            if let Some(conv) = &mut layer.short_conv {
                conv.state.fill(0.0);
            }
            if let Some(delta) = &mut layer.delta_net {
                delta.conv_state.fill(0.0);
                delta.recurrent_state.fill(0.0);
            }
            if let Some(mamba) = &mut layer.mamba {
                mamba.conv_state.fill(0.0);
                mamba.ssm_state.fill(0.0);
            }
        }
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
    ) -> Result<(), ForwardError> {
        self.run_token_inner::<dyn TraceSink>(tok, None, input, false)?;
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
        if embeds.len() != tokens.len() {
            return Err(shape_error(
                "prompt embeds",
                format!("{} row(s) for {} token(s)", embeds.len(), tokens.len()),
            ));
        }
        let hidden = self.dims.hidden;
        for (index, row) in embeds.iter().enumerate() {
            let Some(row) = row else { continue };
            if row.len() != hidden {
                return Err(shape_error(
                    "prompt embeds",
                    format!("row {index} is {} wide, want {hidden}", row.len()),
                ));
            }
        }
        crate::prefill::prefill(self, tokens, Some(embeds))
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
        self.run_token_inner(tok, trace, input, true)
    }

    /// The token loop. `trace` is the only capture switch: `None` costs one
    /// test per capture site and no other work. `want_logits` false skips the
    /// output norm and the vocabulary projection and returns an empty vector.
    fn run_token_inner<T: TraceSink + ?Sized>(
        &mut self,
        tok: i32,
        mut trace: Option<&mut T>,
        input: Option<&[f32]>,
        want_logits: bool,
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
        self.hidden_taps.reset_rows();
        {
            let _embed = profile::scope(Phase::Embed);
            self.embed(tok as usize, input)?;
        }
        self.store_tap(-1);
        if let Some(trace) = trace.as_deref_mut() {
            trace.hidden_state(-1, &self.scratch.x);
        }

        let eps = self.instance.rms_epsilon;
        {
            let _layers = profile::scope(Phase::Layers);
            for index in 0..self.instance.layers.len() {
                self.decoder_layer(index, pos, eps, trace.as_deref_mut())?;
                self.store_tap(index as i32);
                if let Some(trace) = trace.as_deref_mut() {
                    trace.hidden_state(index as i32, &self.scratch.x);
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
                None => embed_row(&instance.embeddings, tok, &mut scratch.x[..hidden])?,
            }
        }
        let scale = self.config.embedding_multiplier;
        if scale != 0.0 && scale != 1.0 {
            for v in self.scratch.x[..hidden].iter_mut() {
                *v *= scale;
            }
        }
        if self.instance.mu_p_scale != 1.0 {
            let scale = self.instance.mu_p_scale;
            for v in self.scratch.x[..hidden].iter_mut() {
                *v *= scale;
            }
        }
        if self.instance.gemma4_per_layer.is_some() {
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
        let Some(per_layer) = &instance.gemma4_per_layer else {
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

    fn output_head(&mut self) -> Result<(), ForwardError> {
        self.lm_head_runs += 1;
        let eps = self.instance.rms_epsilon;
        let hidden = self.dims.hidden;
        let vocab = self.dims.vocab;
        let Model {
            instance,
            scratch,
            config,
            ..
        } = self;
        {
            let _norm = profile::scope(Phase::OutputNorm);
            let Scratch { x, norm, .. } = scratch;
            rms_norm(
                &mut norm[..hidden],
                &x[..hidden],
                &instance.output_norm.values,
                eps,
            );
        }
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
            let scale = config.lm_head_multiplier;
            if scale != 0.0 && scale != 1.0 {
                for v in logits[..vocab].iter_mut() {
                    *v *= scale;
                }
            }
            let softcap = config.final_logit_softcap;
            if softcap > 0.0 {
                for v in logits[..vocab].iter_mut() {
                    *v = fast_softcap(*v, softcap);
                }
            }
        }
        Ok(())
    }

    fn decoder_layer<T: TraceSink + ?Sized>(
        &mut self,
        index: usize,
        pos: usize,
        eps: f32,
        mut trace: Option<&mut T>,
    ) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let scale = residual_scale(&self.config);
        let round_bf16 = uses_gemma4_bf16_rounding(&self.instance.layers[index]);
        let gemma4_block = {
            let layer = &self.instance.layers[index];
            layer.gemma4_ple.is_some() || layer.gemma4_moe.is_some() || layer.layer_scale != 1.0
        };

        {
            let _norm = profile::scope(Phase::AttnNorm);
            let layer = &self.instance.layers[index];
            let Scratch { x, norm, .. } = &mut self.scratch;
            rms_norm(
                &mut norm[..hidden],
                &x[..hidden],
                &layer.attn_norm.values,
                eps,
            );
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
                index,
                pos,
            )?;
        } else if self.instance.layers[index].delta_net.is_some() {
            delta_net(&mut self.instance, &mut self.scratch, index)?;
        } else if self.instance.layers[index].is_recurrent {
            short_conv(&mut self.instance, &mut self.scratch, index)?;
        } else {
            attention(
                &mut self.instance,
                &mut self.scratch,
                &self.config,
                index,
                pos,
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
        if self.instance.layers[index].post_attn_norm.is_some() {
            {
                let weight = self.instance.layers[index]
                    .post_attn_norm
                    .as_ref()
                    .map(|norm| norm.values.as_slice());
                if let Some(weight) = weight {
                    let Scratch {
                        attn_proj, norm2, ..
                    } = &mut self.scratch;
                    rms_norm(&mut norm2[..hidden], &attn_proj[..hidden], weight, eps);
                }
            }
            if let Some(trace) = trace.as_deref_mut() {
                trace.attention_output(index, &self.scratch.norm2[..hidden]);
            }
            let Scratch { x, norm2, .. } = &mut self.scratch;
            add_residual(x, norm2, hidden, scale);
        } else {
            if let Some(trace) = trace.as_deref_mut() {
                trace.attention_output(index, &self.scratch.attn_proj[..hidden]);
            }
            let Scratch { x, attn_proj, .. } = &mut self.scratch;
            add_residual(x, attn_proj, hidden, scale);
        }
        if round_bf16 {
            round_bf16_in_place(&mut self.scratch.x[..hidden]);
        }
        drop(residual_timer);

        {
            let _norm = profile::scope(Phase::FfnNorm);
            let layer = &self.instance.layers[index];
            let Scratch { x, norm, .. } = &mut self.scratch;
            rms_norm(
                &mut norm[..hidden],
                &x[..hidden],
                &layer.ffn_norm.values,
                eps,
            );
        }
        if round_bf16 {
            round_bf16_in_place(&mut self.scratch.norm[..hidden]);
        }

        if gemma4_block {
            self.gemma4_ffn_block(index, eps, trace)?;
            return Ok(());
        }

        let ffn_timer = profile::scope(Phase::Ffn);
        if self.instance.layers[index].moe.is_some() {
            moe(&self.instance, &mut self.scratch, index)?;
        } else {
            ffn(&self.instance, &mut self.scratch, index)?;
        }
        drop(ffn_timer);

        let tail_timer = profile::scope(Phase::PostFfnResidual);
        if self.instance.layers[index].post_ffn_norm.is_some() {
            {
                let weight = self.instance.layers[index]
                    .post_ffn_norm
                    .as_ref()
                    .map(|norm| norm.values.as_slice());
                if let Some(weight) = weight {
                    let Scratch { norm, norm2, .. } = &mut self.scratch;
                    rms_norm(&mut norm[..hidden], &norm2[..hidden], weight, eps);
                }
            }
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &self.scratch.norm[..hidden]);
            }
            let Scratch { x, norm, .. } = &mut self.scratch;
            add_residual(x, norm, hidden, scale);
        } else {
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &self.scratch.norm2[..hidden]);
            }
            let Scratch { x, norm2, .. } = &mut self.scratch;
            add_residual(x, norm2, hidden, scale);
        }
        if let Some(trace) = trace {
            trace.post_ffn_hidden(index, &self.scratch.x[..hidden]);
        }
        drop(tail_timer);
        Ok(())
    }

    /// Dense (non-MoE) Gemma 4 FFN block: the rounded dense FFN, the optional
    /// post-FFN norm, the per-layer input residual (PLE), and the layer scale.
    fn gemma4_ffn_block<T: TraceSink + ?Sized>(
        &mut self,
        index: usize,
        eps: f32,
        mut trace: Option<&mut T>,
    ) -> Result<(), ForwardError> {
        let Model {
            instance, scratch, ..
        } = self;
        let layer = &instance.layers[index];
        let hidden = instance.config.embedding_length;
        let (Some(up_weight), Some(gate_weight), Some(down_weight)) =
            (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down)
        else {
            return Err(shape_error("gemma4 ffn", "missing dense FFN"));
        };
        let ffn_len = up_weight.rows();
        let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");

        // `roundedDenseFFN`: gate/up, BF16 round both, exact activation,
        // rounded product, down, BF16 round.
        {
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
            matvec(
                &mut ffn_up[..ffn_len],
                up_weight,
                x,
                quant_q16,
                quant_scales,
            )?;
            matvec(
                &mut ffn_gate[..ffn_len],
                gate_weight,
                x,
                quant_q16,
                quant_scales,
            )?;
            round_bf16_in_place(&mut ffn_up[..ffn_len]);
            round_bf16_in_place(&mut ffn_gate[..ffn_len]);
            for i in 0..ffn_len {
                let gate = ffn_gate[i];
                let act = if use_gelu {
                    gemma4_gelu_tanh_exact(gate)
                } else {
                    gemma4_silu_exact(gate)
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
        }

        // Dense branch residual: optional post-FFN norm, round, add, round.
        if let Some(post_norm) = &layer.post_ffn_norm {
            {
                let Scratch { norm, norm2, .. } = scratch;
                rms_norm(
                    &mut norm[..hidden],
                    &norm2[..hidden],
                    &post_norm.values,
                    eps,
                );
                round_bf16_in_place(&mut norm[..hidden]);
            }
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &scratch.norm[..hidden]);
            }
            let Scratch { x, norm, .. } = scratch;
            add_residual(x, norm, hidden, 1.0);
            round_bf16_in_place(&mut x[..hidden]);
        } else {
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &scratch.norm2[..hidden]);
            }
            let Scratch { x, norm2, .. } = scratch;
            add_residual(x, norm2, hidden, 1.0);
            round_bf16_in_place(&mut x[..hidden]);
        }
        if let Some(trace) = trace {
            trace.post_ffn_hidden(index, &scratch.x[..hidden]);
        }

        // Per-layer input (PLE) residual.
        if let (Some(ple), Some(per_layer)) = (&layer.gemma4_ple, &instance.gemma4_per_layer) {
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
                    gemma4_gelu_tanh_exact(gate)
                } else {
                    gemma4_silu_exact(gate)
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
        }

        // Layer scale.
        if layer.layer_scale != 0.0 && layer.layer_scale != 1.0 {
            let Scratch { x, .. } = scratch;
            for value in &mut x[..hidden] {
                *value *= layer.layer_scale;
                *value = round_bf16(*value);
            }
        }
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

    fn reset(&mut self) {
        Model::reset(self);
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

pub(crate) fn residual_scale(config: &ForwardConfig) -> f32 {
    if config.residual_scale == 0.0 {
        1.0
    } else {
        config.residual_scale
    }
}

/// The block rounds activations to BF16 when it has a per-layer input, an MoE
/// block, or a non-unit layer scale.
fn uses_gemma4_bf16_rounding(layer: &Layer) -> bool {
    layer.gemma4_ple.is_some() || layer.gemma4_moe.is_some() || layer.layer_scale != 1.0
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

/// `x / (1 + exp(-x))` in f64.
fn gemma4_silu_exact(x: f32) -> f32 {
    x / (1.0 + (-(x as f64)).exp()) as f32
}

/// GELU tanh approximation with f32 inner term and f64 `tanh`.
fn gemma4_gelu_tanh_exact(x: f32) -> f32 {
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
    if instance.output_norm.values.len() != hidden {
        return Err(shape_error(
            &instance.output_norm.name,
            format!(
                "output norm has {} values, hidden is {hidden}",
                instance.output_norm.values.len()
            ),
        ));
    }
    check_mat(&instance.output, vocab, hidden, "output projection")?;

    let mut max_ffn = 0usize;
    let mut max_head_dim = 0usize;
    let mut quant_blocks = 0usize;
    let mut delta_conv = 0usize;
    let mut delta_key = 0usize;
    let mut delta_value = 0usize;
    let mut delta_head = 0usize;
    let mut mamba = MambaDims::default();

    for (index, layer) in instance.layers.iter().enumerate() {
        let label = |what: &str| format!("layer {index} {what}");
        if layer.mamba.is_some() && layer.is_recurrent {
            return Err(shape_error(
                &label("mamba"),
                "Mamba block on a recurrent layer",
            ));
        }
        if layer.gemma4_moe.is_some() {
            return Err(unsupported(
                &label("layer"),
                "gemma4 MoE block is not used by the text models in this unit",
            ));
        }
        if !layer.layer_scale.is_finite() {
            return Err(shape_error(&label("layer"), "layer_scale is not finite"));
        }
        if let Some(ple) = &layer.gemma4_ple {
            let hidden_per_layer = instance
                .gemma4_per_layer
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
        max_head_dim = max_head_dim.max(head_dim);

        check_vec(&layer.attn_norm, hidden, &label("attn norm"))?;
        check_vec(&layer.ffn_norm, hidden, &label("ffn norm"))?;
        for norm in [&layer.post_attn_norm, &layer.post_ffn_norm]
            .into_iter()
            .flatten()
        {
            check_vec(norm, hidden, "post norm")?;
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
            (None, None, None) if layer.moe.is_some() => {}
            _ => {
                return Err(shape_error(
                    &label("ffn"),
                    "dense FFN weights are incomplete",
                ));
            }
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
            delta_key = delta_key.max(key_dim);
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
        } else if !layer.value_from_key {
            return Err(shape_error(
                &label("v_proj"),
                "missing without value_from_key",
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
    }
    let per_layer_total = match &instance.gemma4_per_layer {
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

    let max_q_dim = instance.head_count * max_head_dim;
    let max_kv_stride = instance
        .layers
        .iter()
        .map(|layer| layer.head_kv * layer.head_dim)
        .max()
        .unwrap_or(0);
    if max_ffn == 0 || max_q_dim == 0 || max_kv_stride == 0 {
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
        delta_key,
        delta_value,
        delta_head,
        mamba,
    })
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

fn attention(
    instance: &mut Instance,
    scratch: &mut Scratch,
    config: &ForwardConfig,
    index: usize,
    pos: usize,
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
        if params.fused {
            matvec(&mut gate[..2 * q_dim], wq, x, quant_q16, quant_scales)?;
            split_fused_q_gate(gate, 2 * q_dim, &mut q[..q_dim], params.head_dim)?;
        } else if params.kv_idx == index && !params.value_from_key {
            // q, k and v share one activation: one quantisation, one dispatch.
            match &layer.wv {
                Some(wv) => matvec_group(
                    [&mut q[..q_dim], &mut k[..kv_stride], &mut v[..kv_stride]],
                    [wq, wk, wv],
                    x,
                    quant_q16,
                    quant_scales,
                )?,
                None => {
                    matvec(&mut q[..q_dim], wq, x, quant_q16, quant_scales)?;
                    matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
                    return Err(shape_error(
                        &format!("layer {index} v_proj"),
                        "missing value projection",
                    ));
                }
            }
        } else {
            matvec(&mut q[..q_dim], wq, x, quant_q16, quant_scales)?;
        }

        if params.kv_idx == index && (params.value_from_key || params.fused) {
            matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
            if params.value_from_key {
                v[..kv_stride].copy_from_slice(&k[..kv_stride]);
                if let Some(wv) = &layer.wv {
                    matvec(&mut v[..kv_stride], wv, x, quant_q16, quant_scales)?;
                }
            } else if let Some(wv) = &layer.wv {
                matvec(&mut v[..kv_stride], wv, x, quant_q16, quant_scales)?;
            } else {
                return Err(shape_error(
                    &format!("layer {index} v_proj"),
                    "missing value projection",
                ));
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

        drop(qkv_timer);
        let qk_timer = profile::scope(Phase::QkNormRope);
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

        if params.apply_rope {
            let (inv_freq, rope_scale) = layer.rope(instance);
            if !inv_freq.is_empty() {
                apply_rope_checked(
                    &mut q[..q_dim],
                    n_head,
                    params.head_dim,
                    pos,
                    inv_freq,
                    rope_scale,
                )?;
                if params.kv_idx == index {
                    apply_rope_checked(
                        &mut k[..kv_stride],
                        params.kv_heads,
                        params.head_dim,
                        pos,
                        inv_freq,
                        rope_scale,
                    )?;
                }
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

    let layer = &instance.layers[index];
    let cache: &AttnCache = &instance.layers[params.kv_idx].attn_cache;
    let heads_timer = profile::scope(Phase::AttnHeads);
    run_attention(
        cache,
        &q[..q_dim],
        &mut attn_out[..q_dim],
        scores,
        pos,
        start,
        params.head_dim,
        n_head,
        params.kv_heads,
        scale,
        config.attn_logit_softcap,
    )?;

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

#[allow(clippy::too_many_arguments)]
fn run_attention(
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
fn build_attn_ctx<'a>(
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

pub(crate) fn apply_rope_checked(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f64],
    scale: f32,
) -> Result<(), ForwardError> {
    if !head_dim.is_multiple_of(2) {
        return Err(shape_error("rope", format!("head_dim {head_dim} is odd")));
    }
    if inv_freq.len() * 2 > head_dim {
        return Err(shape_error(
            "rope",
            format!("rotary half {} exceeds head_dim {head_dim}", inv_freq.len()),
        ));
    }
    if x.len() < heads * head_dim {
        return Err(shape_error("rope", "vector shorter than heads * head_dim"));
    }
    apply_rope(x, heads, head_dim, pos, inv_freq, scale);
    Ok(())
}

/// `splitFusedQGate` for the aliased layout `Attention` uses.
///
/// The fused tensor interleaves `[q_0 | gate_0 | q_1 | gate_1 ...]`, and the
/// gate destination is the second half of the same buffer. Queries are copied
/// out first, then gate blocks move in descending head order so a source is
/// never overwritten before it is read.
fn split_fused_q_gate(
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

    let layer = &mut instance.layers[index];
    let dl = layer
        .delta_net
        .as_mut()
        .ok_or_else(|| shape_error(&label, "missing delta weights"))?;
    let key_heads = dl.num_key_heads;
    let value_heads = dl.num_value_heads;
    let head_key_dim = dl.head_key_dim;
    let head_value_dim = dl.head_value_dim;
    let key_dim = dl.key_dim;
    let value_dim = dl.value_dim;
    if head_key_dim == 0 || head_value_dim == 0 || key_heads == 0 || value_heads == 0 {
        return Err(shape_error(&label, "zero delta head dimension"));
    }
    let conv_dim = 2 * key_dim + value_dim;

    // Split the projections' immutable borrows from the mutable recurrent
    // state so one layer can be read and advanced in the same scope.
    let qkv_proj = &dl.qkv_proj;
    let a_proj = &dl.a_proj;
    let b_proj = &dl.b_proj;
    let z_proj = &dl.z_proj;
    let out_proj = &dl.out_proj;
    let conv = &dl.conv;
    let norm_values = &dl.norm.values;
    let a_log = &dl.a_log.values;
    let dt_bias = &dl.dt_bias.values;
    let conv_state = &mut dl.conv_state;
    let state_all = &mut dl.recurrent_state;

    let Scratch {
        norm,
        delta_qkv,
        delta_conv,
        delta_a,
        delta_b,
        delta_z,
        delta_q,
        delta_k,
        delta_v,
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
        || conv_dim > delta_conv.len()
        || value_heads > delta_a.len()
        || value_heads > delta_b.len()
        || value_dim > delta_z.len()
        || key_dim > delta_q.len()
        || key_dim > delta_k.len()
        || value_dim > delta_v.len()
        || value_dim > delta_out.len()
        || head_value_dim > delta_head.len()
    {
        return Err(shape_error(
            &label,
            "delta scratch shorter than the layer widths",
        ));
    }

    let x = &norm[..hidden];
    matvec(
        &mut delta_qkv[..conv_dim],
        qkv_proj,
        x,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut delta_a[..value_heads],
        a_proj,
        x,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut delta_b[..value_heads],
        b_proj,
        x,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut delta_z[..value_dim],
        z_proj,
        x,
        quant_q16,
        quant_scales,
    )?;

    depthwise_conv(
        &mut delta_conv[..conv_dim],
        &delta_qkv[..conv_dim],
        conv,
        None,
        conv_state,
    );
    for value in &mut delta_conv[..conv_dim] {
        *value = silu(*value);
    }

    // Flat contiguous split `[Q_all | K_all | V_all]`.
    delta_q[..key_dim].copy_from_slice(&delta_conv[..key_dim]);
    delta_k[..key_dim].copy_from_slice(&delta_conv[key_dim..2 * key_dim]);
    delta_v[..value_dim].copy_from_slice(&delta_conv[2 * key_dim..conv_dim]);

    delta_out[..value_dim].fill(0.0);

    let group = if key_heads > 0 && value_heads > key_heads {
        value_heads / key_heads
    } else {
        1
    };
    let scale = (1.0f64 / (head_key_dim as f64).sqrt()) as f32;
    let state_per_head = head_key_dim * head_value_dim;

    for hv in 0..value_heads {
        let hk = if group > 1 { hv / group } else { hv };
        l2_norm_in_place(&mut delta_q[hk * head_key_dim..(hk + 1) * head_key_dim]);
        l2_norm_in_place(&mut delta_k[hk * head_key_dim..(hk + 1) * head_key_dim]);
        let q_head = &delta_q[hk * head_key_dim..(hk + 1) * head_key_dim];
        let k_head = &delta_k[hk * head_key_dim..(hk + 1) * head_key_dim];
        let v_head = &delta_v[hv * head_value_dim..(hv + 1) * head_value_dim];
        let z_head = &delta_z[hv * head_value_dim..(hv + 1) * head_value_dim];
        let out_start = hv * head_value_dim;
        let state_start = hv * state_per_head;
        let state = &mut state_all[state_start..state_start + state_per_head];

        let g = -fast_exp(a_log[hv]) * softplus(delta_a[hv] + dt_bias[hv]);
        let beta = sigmoid(delta_b[hv]);
        let decay = fast_exp(g);
        for value in state.iter_mut() {
            *value *= decay;
        }

        let delta = &mut delta_head[..head_value_dim];
        for v in 0..head_value_dim {
            let mut kv_mem = 0.0f32;
            for k in 0..head_key_dim {
                kv_mem += state[k * head_value_dim + v] * k_head[k];
            }
            delta[v] = (v_head[v] - kv_mem) * beta;
        }
        for (k, &kk) in k_head.iter().enumerate() {
            let base = k * head_value_dim;
            for v in 0..head_value_dim {
                state[base + v] += kk * delta[v];
            }
        }
        for v in 0..head_value_dim {
            let mut sum = 0.0f32;
            for k in 0..head_key_dim {
                sum += state[k * head_value_dim + v] * (q_head[k] * scale);
            }
            delta_out[out_start + v] = sum;
        }

        // `norm_before_gate = true`: norm through a copy so source and
        // destination can alias cleanly.
        delta_head[..head_value_dim]
            .copy_from_slice(&delta_out[out_start..out_start + head_value_dim]);
        rms_norm(
            &mut delta_out[out_start..out_start + head_value_dim],
            &delta_head[..head_value_dim],
            norm_values,
            eps,
        );
        for v in 0..head_value_dim {
            delta_out[out_start + v] *= silu(z_head[v]);
        }
    }

    // The out projection consumes the whole value vector.
    matvec(
        &mut attn_proj[..hidden],
        out_proj,
        &delta_out[..value_dim],
        quant_q16,
        quant_scales,
    )?;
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

/// Shared depthwise convolution for Mamba and DeltaNet.
fn depthwise_conv(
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
        MoEExperts::Interleaved(stacked) => {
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
    let experts = block.experts.len();
    let top_k = block.top_k;
    let (intermediate, gate_up_len) = moe_scratch_widths(block);
    if experts == 0
        || hidden == 0
        || x.len() < hidden
        || scratch.logits.len() < experts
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
    out.fill(0.0);

    if let Some(shared) = &block.shared {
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
        out.copy_from_slice(&scratch.expert_out[..hidden]);
    }

    {
        let logits = &mut scratch.logits[..experts];
        matvec(logits, &block.router, &x[..hidden], quant_q16, quant_scales)?;
    }
    select_routed_experts(
        &scratch.logits[..experts],
        &block.expert_bias.values,
        top_k,
        block.route_scale,
        block.norm_eps,
        block.router_score,
        &mut scratch.indices[..top_k],
        &mut scratch.weights[..top_k],
    )
    .map_err(|message| shape_error("moe router", &message))?;

    match &block.experts {
        MoEExperts::Separate(expert_list) => {
            for slot in 0..top_k.min(experts) {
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
        MoEExperts::Interleaved(stacked) => {
            let width = stacked.intermediate;
            let mut active: [(usize, f32); mantle_ops::MAX_TOP_K] =
                [(0, 0.0); mantle_ops::MAX_TOP_K];
            let mut active_len = 0usize;
            let limit = top_k.min(experts);
            if limit <= active.len()
                && matches!(
                    (&stacked.gate_up, &stacked.down),
                    (StackedMat::Native(_), StackedMat::Native(_))
                )
            {
                for slot in 0..limit {
                    let expert_id = scratch.indices[slot];
                    let weight = scratch.weights[slot];
                    if weight != 0.0 && expert_id < experts {
                        active[active_len] = (expert_id, weight);
                        active_len += 1;
                    }
                }
            }

            if active_len >= 2
                && let (StackedMat::Native(gu_native), StackedMat::Native(dn_native)) =
                    (&stacked.gate_up, &stacked.down)
            {
                moe_interleaved_native_batch(
                    out,
                    gu_native,
                    dn_native,
                    &active[..active_len],
                    &x[..hidden],
                    width,
                    hidden,
                    block.activation,
                )?;
                return Ok(());
            }

            for slot in 0..limit {
                let expert_id = scratch.indices[slot];
                let weight = scratch.weights[slot];
                if weight == 0.0 || expert_id >= experts {
                    continue;
                }
                stacked_matvec(
                    &mut scratch.gate_up[..2 * width],
                    &stacked.gate_up,
                    expert_id,
                    &x[..hidden],
                    "moe gate/up",
                )?;
                for unit in 0..width {
                    scratch.act[unit] = activated(
                        scratch.gate_up[2 * unit],
                        scratch.gate_up[2 * unit + 1],
                        block.activation,
                    );
                }
                stacked_matvec(
                    &mut scratch.expert_out[..hidden],
                    &stacked.down,
                    expert_id,
                    &scratch.act[..width],
                    "moe down",
                )?;
                for (value, expert_value) in out.iter_mut().zip(&scratch.expert_out[..hidden]) {
                    *value += weight * expert_value;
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

/// The quantised-activation scratch the block's dense weights need, as
/// `(q16 length, scale count)`.
fn moe_quant_scratch(block: &MoELayer) -> Result<(usize, usize), ForwardError> {
    let mut blocks = quant_blocks_of(&block.router)?;
    if let Some(shared) = &block.shared {
        for weight in [&shared.up, &shared.gate, &shared.down] {
            blocks = blocks.max(quant_blocks_of(weight)?);
        }
    }
    Ok((blocks * 32, blocks))
}

/// Runs a routed block over `seq` rows of `xs`, which is `seq * hidden`
/// row-major.
///
/// Router and selection stay per token, but the routed experts are then
/// visited once per distinct expert for the whole chunk: a native `NVFP4` or
/// `MXFP8` payload is decoded once per group instead of once per token, which
/// is where a prefill chunk reads each active expert's weights once rather
/// than `top_k` times per position. Dense or quantised stacked experts fall
/// back to [`moe_block`] per token, because their weights carry no decode to
/// amortise.
///
/// Numerics: a row's dot is a different summation order from
/// [`native_expert_matvec`], so a chunk's result is equivalent rather than
/// bit-identical to the per-token path.
pub(crate) fn moe_block_seq(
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

    let native = match &block.experts {
        MoEExperts::Interleaved(stacked) => match (&stacked.gate_up, &stacked.down) {
            (StackedMat::Native(gate_up), StackedMat::Native(down)) => {
                Some((stacked.as_ref(), gate_up, down))
            }
            _ => None,
        },
        MoEExperts::Separate(_) => None,
    };

    let Some((stacked, gate_up, down)) = native else {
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

    let width = stacked.intermediate;
    let gate_up_rows = 2 * width;
    if gate_up.layout.rows != gate_up_rows || gate_up.layout.cols != hidden {
        return Err(shape_error(
            "moe gate/up",
            format!(
                "expected [{gate_up_rows}, {hidden}], got [{}, {}]",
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

    // A shared expert is one expert, so it keeps the per-token path.
    if let Some(shared) = &block.shared {
        let shared_width = shared.intermediate;
        let mut up = vec![0.0f32; shared_width];
        let mut gate = vec![0.0f32; shared_width];
        let mut act = vec![0.0f32; shared_width];
        let mut projected = vec![0.0f32; hidden];
        for position in 0..seq {
            let range = position * hidden..(position + 1) * hidden;
            ffn_project(
                &mut projected,
                &shared.up,
                &shared.gate,
                &shared.down,
                &xs[range.clone()],
                &mut up,
                &mut gate,
                &mut act,
                block.activation,
                &mut quant_q16,
                &mut quant_scales,
            )?;
            out[range].copy_from_slice(&projected);
        }
    } else {
        out.fill(0.0);
    }

    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; limit.max(1)];
    let mut weights = vec![0.0f32; limit.max(1)];
    let mut selections: Vec<(usize, usize, f32)> = Vec::with_capacity(seq * limit);
    for position in 0..seq {
        let range = position * hidden..(position + 1) * hidden;
        matvec(
            &mut logits,
            &block.router,
            &xs[range],
            &mut quant_q16,
            &mut quant_scales,
        )?;
        select_routed_experts(
            &logits,
            &block.expert_bias.values,
            top_k,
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

    // Sized once for the widest group so a chunk does not churn buffers per
    // expert.
    let mut gate_up_out = vec![0.0f32; gate_up_rows * seq];
    let mut act_out = vec![0.0f32; width * seq];
    let mut down_out = vec![0.0f32; hidden * seq];
    let gate_up_shape = (gate_up.layout.packed_cols(), gate_up.layout.scale_cols());
    let down_shape = (down.layout.packed_cols(), down.layout.scale_cols());

    let mut start = 0usize;
    while start < selections.len() {
        let expert = selections[start].0;
        let mut end = start + 1;
        while end < selections.len() && selections[end].0 == expert {
            end += 1;
        }
        let group = &selections[start..end];
        let rows = group.len();
        let (gu_codes, gu_scales, gu_factor) = gate_up.expert_slices(expert).ok_or_else(|| {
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

        // One decode per (row, expert) serves every token in the group.
        gate_up_out[..gate_up_rows * rows]
            .par_chunks_mut(rows)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; gate_up.layout.cols],
                |decoded, (row, dst)| {
                    let codes = &gu_codes[row * gate_up_shape.0..(row + 1) * gate_up_shape.0];
                    let scales = &gu_scales[row * gate_up_shape.1..(row + 1) * gate_up_shape.1];
                    decode_native_expert_row(
                        gate_up.layout.format,
                        codes,
                        scales,
                        gu_factor,
                        decoded,
                    );
                    for (slot, &(_, position, _)) in group.iter().enumerate() {
                        let x = &xs[position * hidden..position * hidden + gate_up.layout.cols];
                        dst[slot] = dot_f32(decoded, x);
                    }
                },
            );

        act_out[..width * rows]
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(slot, dst)| {
                for (unit, value) in dst.iter_mut().enumerate() {
                    *value = activated(
                        gate_up_out[2 * unit * rows + slot],
                        gate_up_out[(2 * unit + 1) * rows + slot],
                        block.activation,
                    );
                }
            });

        down_out[..hidden * rows]
            .par_chunks_mut(rows)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; down.layout.cols],
                |decoded, (row, dst)| {
                    let codes = &dn_codes[row * down_shape.0..(row + 1) * down_shape.0];
                    let scales = &dn_scales[row * down_shape.1..(row + 1) * down_shape.1];
                    decode_native_expert_row(down.layout.format, codes, scales, dn_factor, decoded);
                    for (slot, value) in dst.iter_mut().enumerate() {
                        *value = dot_f32(decoded, &act_out[slot * width..(slot + 1) * width]);
                    }
                },
            );

        for (slot, &(_, position, weight)) in group.iter().enumerate() {
            let base = position * hidden;
            for (offset, value) in out[base..base + hidden].iter_mut().enumerate() {
                *value += weight * down_out[offset * rows + slot];
            }
        }
        start = end;
    }
    Ok(())
}

/// MoE block: the shared expert, when present, plus the top-k routed experts.
fn moe(instance: &Instance, scratch: &mut Scratch, index: usize) -> Result<(), ForwardError> {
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
    )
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

fn ffn(instance: &Instance, scratch: &mut Scratch, index: usize) -> Result<(), ForwardError> {
    let layer = &instance.layers[index];
    let hidden = instance.config.embedding_length;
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
            if bpr == 0 || bpr * 32 != cols {
                return Err(unsupported(
                    name,
                    format!("quant cache blocks {bpr} do not cover {cols} columns"),
                ));
            }
            let n16 = bpr * 32;
            if quant_q16.len() < n16 || quant_scales.len() < bpr {
                return Err(shape_error(name, "activation quant scratch too small"));
            }
            let q16 = &mut quant_q16[..n16];
            let activation_scales = &mut quant_scales[..bpr];
            quantize_activation_blocks(
                x,
                bpr,
                activation_scales,
                QuantOutputs {
                    q16: Some(q16),
                    ..Default::default()
                },
            );
            let qx = QuantVec {
                q16,
                scales: activation_scales,
            };
            parallel::quant_matvec(dst, &cache.q, WScales::F32(&cache.scales), bpr, &qx, cols);
            Ok(())
        }
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            // Raw in-place decode supports `q8` and `k6` directly from the
            // mapping with no resident int8 copy.
            let layout = quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                .map_err(|message| shape_error(name, message))?;
            let bpr = layout.blocks_per_row;
            if bpr == 0 || bpr * 32 != cols {
                return Err(shape_error(
                    name,
                    format!("{bpr} blocks per row do not cover {cols} columns"),
                ));
            }
            let n16 = bpr * 32;
            if quant_q16.len() < n16 || quant_scales.len() < bpr {
                return Err(shape_error(name, "activation quant scratch too small"));
            }
            let q16 = &mut quant_q16[..n16];
            let activation_scales = &mut quant_scales[..bpr];
            quantize_activation_blocks(
                x,
                bpr,
                activation_scales,
                QuantOutputs {
                    q16: Some(q16),
                    ..Default::default()
                },
            );
            let qx = QuantVec {
                q16,
                scales: activation_scales,
            };
            if layout.family == Family::Q && layout.bits == 8 {
                if !cpu::features().avx2 {
                    return Err(unsupported(name, "quantized matvec needs AVX2"));
                }
                let raw = mat.raw();
                let data = raw
                    .get(layout.data_off..layout.data_off + layout.data_bytes)
                    .and_then(bytes_as_i8)
                    .ok_or_else(|| shape_error(name, "int8 block data out of range"))?;
                let scales = raw
                    .get(layout.scale_off..layout.scale_off + layout.scale_count * 2)
                    .and_then(bytes_as_u16)
                    .ok_or_else(|| shape_error(name, "block scales out of range"))?;
                parallel::quant_matvec(dst, data, WScales::F16(scales), bpr, &qx, cols);
                Ok(())
            } else if layout.family == Family::K && layout.bits == 6 {
                let k6 = raw_k6_weights(name, mat)?;
                parallel::quant_matvec_k6(dst, &k6, bpr, &qx, cols);
                Ok(())
            } else {
                Err(unsupported(
                    name,
                    format!("on-disk decode for {} is not ported", mat.dtype),
                ))
            }
        }
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            // Decoded straight from the mapping, so the payload only has to
            // describe a layout the reader accepts.
            quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                .map(|_| ())
                .map_err(|message| shape_error(weight.name(), message))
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

fn raw_k6_weights<'a>(
    name: &str,
    mat: &'a crate::model::Mat,
) -> Result<K6Weights<'a>, ForwardError> {
    let layout = quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
        .map_err(|message| shape_error(name, message))?;
    if layout.family != Family::K || layout.bits != 6 {
        return Err(unsupported(name, format!("expected k6, got {}", mat.dtype)));
    }
    let raw = mat.raw();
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
    Ok(K6Weights {
        data,
        super_scales,
        sub_scales,
        super_blocks_per_row: layout.blocks_per_row.div_ceil(8),
    })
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
    for channel in 0..channels {
        let row = kernel.row(channel);
        let mut sum = 0.0f32;
        for k in 0..kernel_len - 1 {
            sum += row[k] * state[k * channels + channel];
        }
        sum += row[kernel_len - 1] * gated[channel];
        conv[channel] = sum;
    }
    // Shift left and append the current gated input.
    if kernel_len > 1 {
        if kernel_len == 2 {
            state[..channels].copy_from_slice(gated);
        } else {
            state.copy_within(channels..state_len, 0);
            state[state_len - channels..state_len].copy_from_slice(gated);
        }
    }
    for channel in 0..channels {
        conv[channel] *= proj[channels + channel];
    }
    matvec(dst, out_proj, conv, quant_q16, quant_scales)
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

    // Packed 4-bit path: the kernel owns the activation tables and the row
    // split, so the whole group goes in one call.
    let packed4 = weight
        .iter()
        .all(|w| matches!(w, Weight::Packed4 { .. } | Weight::QuantRaw { .. }))
        && weight.iter().all(|w| is_packed4_dtype(w.mat().dtype));
    if N >= 2 && packed4 {
        let mats: [QuantMat<'_>; N] = std::array::from_fn(|i| quant_mat(weight[i]));
        let refs: [&QuantMat<'_>; N] = std::array::from_fn(|i| &mats[i]);
        crate::taps::record_group(&weight, x);
        let slices = take_dst!();
        return matvec_packed4_group(slices, refs, x)
            .map_err(|message| shape_error(weight[0].name(), message));
    }

    // Raw `k6` path: quantise activation once and read packed k6 from mapping.
    if N >= 2
        && weight
            .iter()
            .all(|w| matches!(w, Weight::QuantRaw { mat, .. } if mat.dtype == DType::K6))
    {
        let cols = weight[0].cols();
        let bpr = cols / BLOCK;
        if bpr > 0 && bpr * BLOCK == cols && weight.iter().all(|w| w.cols() == cols) {
            let n16 = bpr * BLOCK;
            if quant_q16.len() < n16 || quant_scales.len() < bpr {
                return Err(shape_error(
                    weight[0].name(),
                    "activation quant scratch too small",
                ));
            }
            let mut k6s = Vec::with_capacity(N);
            for w in &weight {
                k6s.push(raw_k6_weights(w.name(), w.mat())?);
            }
            let k6_arr: [K6Weights<'_>; N] = k6s.try_into().expect("N elements");
            let q16 = &mut quant_q16[..n16];
            let activation_scales = &mut quant_scales[..bpr];
            quantize_activation_blocks(
                x,
                bpr,
                activation_scales,
                QuantOutputs {
                    q16: Some(q16),
                    ..Default::default()
                },
            );
            let qx = QuantVec {
                q16,
                scales: activation_scales,
            };
            crate::taps::record_group(&weight, x);
            let slices = take_dst!();
            parallel::quant_matvec_k6_group(slices, k6_arr, bpr, &qx, cols);
            return Ok(());
        }
    }

    // Load-time int8 cache path: quantise the activation once, then one split.
    if N >= 2 && weight.iter().all(|w| matches!(w, Weight::Quant { .. })) {
        let caches: [&_; N] = std::array::from_fn(|i| match &weight[i] {
            Weight::Quant { cache, .. } => cache,
            _ => unreachable!("filtered above"),
        });
        let bpr = caches[0].blocks_per_row;
        let cols = weight[0].cols();
        if bpr > 0 && bpr * BLOCK == cols && caches.iter().all(|c| c.blocks_per_row == bpr) {
            let n16 = bpr * BLOCK;
            if quant_q16.len() < n16 || quant_scales.len() < bpr {
                return Err(shape_error(
                    weight[0].name(),
                    "activation quant scratch too small",
                ));
            }
            let q16 = &mut quant_q16[..n16];
            let activation_scales = &mut quant_scales[..bpr];
            quantize_activation_blocks(
                x,
                bpr,
                activation_scales,
                QuantOutputs {
                    q16: Some(q16),
                    ..Default::default()
                },
            );
            let qx = QuantVec {
                q16,
                scales: activation_scales,
            };
            let q: [&[i8]; N] = std::array::from_fn(|i| caches[i].q.as_slice());
            let scales: [WScales<'_>; N] =
                std::array::from_fn(|i| WScales::F32(caches[i].scales.as_slice()));
            crate::taps::record_group(&weight, x);
            let slices = take_dst!();
            parallel::quant_matvec_group(slices, q, scales, bpr, &qx, cols);
            return Ok(());
        }
    }

    // Dense BF16: only the row split is shared, so fuse the handoff.
    if N >= 2
        && weight
            .iter()
            .all(|w| matches!(w, Weight::Dense { mat, .. } if mat.dtype == DType::BF16))
    {
        let mats: [&Mat; N] = std::array::from_fn(|i| weight[i].mat());
        let stride = mats[0].stride;
        let cols = mats[0].cols;
        let uniform = mats.iter().all(|m| m.stride == stride && m.cols == cols);
        if uniform {
            let each: [Option<&[u16]>; N] = std::array::from_fn(|i| bytes_as_u16(mats[i].raw()));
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
}

thread_local! {
    static MOE_BATCH_SCRATCH: std::cell::RefCell<MoeBatchScratch> =
        std::cell::RefCell::new(MoeBatchScratch::default());
    /// `x` split into the even and odd column halves, per thread, so a native
    /// `NVFP4` matvec deinterleaves the activations once per call rather than
    /// once per weight row.
    static NVFP4_X_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[allow(clippy::too_many_arguments)]
fn moe_interleaved_native_batch(
    out: &mut [f32],
    gate_up: &NativeExpertMat,
    down: &NativeExpertMat,
    active: &[(usize, f32)],
    x: &[f32],
    width: usize,
    hidden: usize,
    activation: MoEActivation,
) -> Result<(), ForwardError> {
    let k = active.len();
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
            activation,
        );

        native_expert_matvec_batch(
            &mut out_buf[..k * hidden],
            down,
            active,
            |slot| &act_buf[slot * width..(slot + 1) * width],
            "moe down",
        )?;

        for (slot, &(_, weight)) in active.iter().enumerate() {
            let expert_out = &out_buf[slot * hidden..(slot + 1) * hidden];
            for (value, &ev) in out.iter_mut().zip(expert_out) {
                *value += weight * ev;
            }
        }
        Ok(())
    })
}

/// Units of interleaved gate/up rows one worker takes in [`activate_slots`].
const ACTIVATION_CHUNK: usize = 128;

/// Units below which the activation stays on the calling thread. One unit is
/// two `tanh` calls and a sigmoid, so the dispatch has to be amortised over
/// several thousand of them to pay for itself.
const ACTIVATION_MIN_PARALLEL: usize = 4096;

/// Applies the routed block's activation across every active slot at once.
///
/// `gate_up` holds `slots` interleaved `[gate, up]` pairs of `width` units, so
/// unit `u` of slot `s` reads `gate_up[s * 2 * width + 2 * u]` and the flat
/// array is interleaved unit by unit across the whole block: a chunk of `act`
/// and twice as long a chunk of `gate_up` describe the same units.
fn activate_slots(act: &mut [f32], gate_up: &[f32], width: usize, activation: MoEActivation) {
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
            match format {
                ExpertFormat::NvFp4 => nvfp4_matvec_rows(out, c_sub, s_sub, factor, cols, x),
                ExpertFormat::MxFp8 => mxfp8_matvec_rows(out, c_sub, s_sub, cols, x),
            }
        });
    } else {
        for (slot, slot_dst) in dst.chunks_mut(rows).enumerate() {
            let (codes, scales, factor) = slices[slot];
            let x = x_for_slot(slot);
            match format {
                ExpertFormat::NvFp4 => nvfp4_matvec_rows(slot_dst, codes, scales, factor, cols, x),
                ExpertFormat::MxFp8 => mxfp8_matvec_rows(slot_dst, codes, scales, cols, x),
            }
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
                match format {
                    ExpertFormat::NvFp4 => nvfp4_matvec_rows(out, c_sub, s_sub, factor, cols, x),
                    ExpertFormat::MxFp8 => mxfp8_matvec_rows(out, c_sub, s_sub, cols, x),
                }
            });
    } else {
        match format {
            ExpertFormat::NvFp4 => nvfp4_matvec_rows(dst, codes, scales, factor, cols, x),
            ExpertFormat::MxFp8 => mxfp8_matvec_rows(dst, codes, scales, cols, x),
        }
    }
    Ok(())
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
    let mag = _mm256_setr_ps(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
    let mask_lo = _mm256_set1_epi32(0x0F);
    let mask_low3 = _mm256_set1_epi32(0x07);
    let mask_sign = _mm256_set1_epi32(0x08);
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
                    let p_ptr = prow.as_ptr().add(b * 8).cast::<__m128i>();
                    let bytes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p_ptr));
                    let lo_codes = _mm256_and_si256(bytes, mask_lo);
                    let hi_codes = _mm256_srli_epi32(bytes, 4);

                    let lo_mag =
                        _mm256_permutevar8x32_ps(mag, _mm256_and_si256(lo_codes, mask_low3));
                    let lo_sgn = _mm256_slli_epi32(_mm256_and_si256(lo_codes, mask_sign), 28);
                    let w_lo = _mm256_xor_ps(lo_mag, _mm256_castsi256_ps(lo_sgn));

                    let hi_mag =
                        _mm256_permutevar8x32_ps(mag, _mm256_and_si256(hi_codes, mask_low3));
                    let hi_sgn = _mm256_slli_epi32(_mm256_and_si256(hi_codes, mask_sign), 28);
                    let w_hi = _mm256_xor_ps(hi_mag, _mm256_castsi256_ps(hi_sgn));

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
    let mask_sign = _mm256_set1_epi32(0x80);
    let mask_abs = _mm256_set1_epi32(0x7F);
    let exp_bias = _mm256_set1_epi32(120 << 23);
    let sub_thresh = _mm256_set1_epi32(8);
    let nan_code = _mm256_set1_epi32(0x7F);
    let sub_scale = _mm256_set1_ps(1.0 / 512.0);
    let nan_val = _mm256_set1_ps(f32::NAN);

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
                    let bytes =
                        _mm256_cvtepu8_epi32(_mm_loadl_epi64(prow.as_ptr().add(off).cast()));
                    let sign = _mm256_slli_epi32(_mm256_and_si256(bytes, mask_sign), 24);
                    let abs = _mm256_and_si256(bytes, mask_abs);
                    let norm_bits = _mm256_add_epi32(_mm256_slli_epi32(abs, 20), exp_bias);
                    let sub_f = _mm256_mul_ps(_mm256_cvtepi32_ps(abs), sub_scale);
                    let is_sub = _mm256_cmpgt_epi32(sub_thresh, abs);
                    let mut mag_f = _mm256_blendv_ps(
                        _mm256_castsi256_ps(norm_bits),
                        sub_f,
                        _mm256_castsi256_ps(is_sub),
                    );
                    let is_nan = _mm256_cmpeq_epi32(abs, nan_code);
                    mag_f = _mm256_blendv_ps(mag_f, nan_val, _mm256_castsi256_ps(is_nan));
                    let w = _mm256_or_ps(mag_f, _mm256_castsi256_ps(sign));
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

/// Borrow a little-endian u16 payload: even length and a two-byte-aligned
/// pointer. MCF aligns tensor payloads, so the byte-wise fallback below is
/// defensive rather than used.
fn bytes_as_u16(raw: &[u8]) -> Option<&[u16]> {
    if cfg!(target_endian = "big") || raw.is_empty() || !raw.len().is_multiple_of(2) {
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
    for (r, out) in dst.iter_mut().enumerate() {
        let row = words
            .get(r * stride..r * stride + cols)
            .ok_or_else(|| shape_error(name, "bf16 row out of range"))?;
        let mut sum = 0.0f32;
        let mut j = 0usize;
        while j + 8 <= cols {
            let mut group = bf16_of(row[j]) * x[j];
            for k in 1..8 {
                group += bf16_of(row[j + k]) * x[j + k];
            }
            sum += group;
            j += 8;
        }
        while j < cols {
            sum += bf16_of(row[j]) * x[j];
            j += 1;
        }
        *out = sum;
    }
    Ok(())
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
    for (r, out) in dst.iter_mut().enumerate() {
        let row = words
            .get(r * stride..r * stride + cols)
            .ok_or_else(|| shape_error(name, "f16 row out of range"))?;
        let mut sum = 0.0f32;
        let mut j = 0usize;
        while j + 8 <= cols {
            let mut group = f16_of(row[j]) * x[j];
            for k in 1..8 {
                group += f16_of(row[j + k]) * x[j + k];
            }
            sum += group;
            j += 8;
        }
        while j < cols {
            sum += f16_of(row[j]) * x[j];
            j += 1;
        }
        *out = sum;
    }
    Ok(())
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

/// Borrow a little-endian f32 payload, mirroring `bytes_as_u16`. MCF aligns
/// tensor payloads to at least four bytes, so the alignment check is
/// validation-first rather than an assumption.
pub(crate) fn bytes_as_f32(raw: &[u8]) -> Option<&[f32]> {
    if cfg!(target_endian = "big") || raw.is_empty() || !raw.len().is_multiple_of(4) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The routed block's activation is a pure per-unit map, so the threaded
    /// pass over the slots must land on the same bits the serial one does.
    /// `ACTIVATION_MIN_PARALLEL` splits the two paths, so the sizes straddle it.
    #[test]
    fn activate_slots_matches_the_per_unit_formula() {
        let activation = MoEActivation::SoftcappedSwiglu {
            gate_cap: 4.0,
            up_cap: 25.0,
        };
        for units in [
            1usize,
            7,
            ACTIVATION_MIN_PARALLEL - 1,
            ACTIVATION_MIN_PARALLEL,
            ACTIVATION_MIN_PARALLEL + 61,
        ] {
            for width in [1usize, units] {
                let gate_up: Vec<f32> = (0..2 * units)
                    .map(|index| ((index % 37) as f32 * 0.21 - 3.1).sin() * 6.0)
                    .collect();
                let want: Vec<f32> = (0..units)
                    .map(|unit| activated(gate_up[2 * unit], gate_up[2 * unit + 1], activation))
                    .collect();
                let mut act = vec![0.0f32; units];
                activate_slots(&mut act, &gate_up, width, activation);
                assert_eq!(
                    act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{units} units in slots of {width}"
                );
            }
        }
    }

    #[test]
    fn fused_q_gate_split_interleaves_per_head() {
        // Two heads of width 2: q0, g0, q1, g1.
        let mut fused = vec![1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
        let mut q = vec![0.0; 4];
        split_fused_q_gate(&mut fused, 8, &mut q, 2).unwrap();
        assert_eq!(q, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(fused[4..], [10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn fused_q_gate_split_rejects_partial_heads() {
        let mut fused = vec![0.0; 7];
        let mut q = vec![0.0; 4];
        assert!(split_fused_q_gate(&mut fused, 7, &mut q, 2).is_err());
    }

    #[test]
    fn round_bf16_rounds_to_nearest_even() {
        assert_eq!(round_bf16(1.0).to_bits(), 0x3f80_0000);
        assert_eq!(round_bf16(-1.0).to_bits(), 0xbf80_0000);
        // 0.1 (0x3dcc_cccd) rounds up to 0x3dcd_0000.
        assert_eq!(round_bf16(0.1).to_bits(), 0x3dcd_0000);
        // Midpoint with an even low mantissa bit rounds down, odd rounds up.
        assert_eq!(
            round_bf16(f32::from_bits(0x3f80_8000)).to_bits(),
            0x3f80_0000
        );
        assert_eq!(
            round_bf16(f32::from_bits(0x3f81_8000)).to_bits(),
            0x3f82_0000
        );
        assert_eq!(
            round_bf16(f32::from_bits(0xbf80_8000)).to_bits(),
            0xbf80_0000
        );
        assert_eq!(round_bf16(f32::INFINITY).to_bits(), 0x7f80_0000);
        assert_eq!(round_bf16(0.0).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn gemma4_exact_activations_match_the_f64_formula() {
        for x in [-3.0f32, -0.5, 0.0, 0.5, 1.0, 7.5] {
            let silu = x / (1.0 + (-(x as f64)).exp()) as f32;
            assert_eq!(gemma4_silu_exact(x).to_bits(), silu.to_bits());
            let inner = 0.797_884_6f32 * (x + 0.044_715f32 * x * x * x);
            let gelu = 0.5 * x * (1.0 + (inner as f64).tanh() as f32);
            assert_eq!(gemma4_gelu_tanh_exact(x).to_bits(), gelu.to_bits());
        }
    }

    #[test]
    fn f16_matvec_matches_grouped_scalar_order() {
        // Three columns exercise both the 8-wide group and the tail.
        let words: Vec<[u8; 2]> = [
            mcf::float32_to_fp16(1.0),
            mcf::float32_to_fp16(-2.0),
            mcf::float32_to_fp16(0.5),
        ]
        .into_iter()
        .map(u16::to_le_bytes)
        .collect();
        let x = [2.0f32, 3.0, -4.0];
        let mut dst = [0.0f32; 1];
        f16_matvec(&mut dst, &words, 3, 3, &x, "test").unwrap();
        assert_eq!(dst[0].to_bits(), (2.0f32 + -6.0 + -2.0).to_bits());
    }

    #[test]
    fn f32_matvec_matches_scalar_order_for_small_rows() {
        let words: Vec<[u8; 4]> = [0.25f32, -0.5, 1.5]
            .into_iter()
            .map(f32::to_le_bytes)
            .collect();
        let x = [2.0f32, 4.0, -1.0];
        let mut dst = [0.0f32; 1];
        f32_matvec(&mut dst, &words, 3, 3, &x, "test").unwrap();
        let want = 0.25f32 * 2.0 + -0.5 * 4.0 - 1.5;
        assert_eq!(dst[0].to_bits(), want.to_bits());
    }

    #[test]
    fn bytes_as_u16_requires_even_length() {
        let odd = [0u8; 3];
        assert!(bytes_as_u16(&odd).is_none());
        let even = [0u8; 4];
        assert_eq!(bytes_as_u16(&even).map(|s| s.len()), Some(2));
    }

    fn oracle_path(arch: &str, name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle")
            .join(arch)
            .join(name)
    }

    fn oracle_values(value: &serde_json::Value) -> Vec<f32> {
        fn walk(value: &serde_json::Value, out: &mut Vec<f32>) {
            match value {
                serde_json::Value::Array(items) => {
                    items.iter().for_each(|item| walk(item, out));
                }
                serde_json::Value::Number(number) => {
                    out.push(number.as_f64().unwrap_or_else(|| panic!("{number}")) as f32);
                }
                other => panic!("unexpected JSON leaf {other}"),
            }
        }
        let mut out = Vec::new();
        walk(value, &mut out);
        out
    }

    fn mechanism_output(pass: &serde_json::Value, name: &str) -> Vec<f32> {
        let entry = pass["mechanisms"]
            .as_array()
            .expect("mechanisms")
            .iter()
            .find(|entry| entry["name"] == name)
            .unwrap_or_else(|| panic!("missing mechanism {name}"));
        oracle_values(&entry["output"])
    }

    fn sorted_selection(indices: &[usize], weights: &[f32], top_k: usize) -> Vec<Vec<(u32, f32)>> {
        indices
            .chunks_exact(top_k)
            .zip(weights.chunks_exact(top_k))
            .map(|(row, row_weights)| {
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .zip(row_weights)
                    .map(|(&index, &weight)| (index as u32, weight))
                    .collect();
                pairs.sort_by_key(|pair| pair.0);
                pairs
            })
            .collect()
    }

    fn captured_selection(
        capture: &serde_json::Value,
        seq: usize,
        top_k: usize,
    ) -> Vec<Vec<(u32, f32)>> {
        let indices = capture["indices"].as_array().expect("indices");
        let weights = capture["weights"].as_array().expect("weights");
        assert_eq!(indices.len(), seq);
        assert_eq!(weights.len(), seq);
        (0..seq)
            .map(|token| {
                let row = indices[token].as_array().expect("index row");
                let row_weights = weights[token].as_array().expect("weight row");
                assert_eq!(row.len(), top_k);
                assert_eq!(row_weights.len(), top_k);
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .zip(row_weights)
                    .map(|(index, weight)| {
                        (
                            index.as_u64().expect("expert index") as u32,
                            weight.as_f64().expect("weight") as f32,
                        )
                    })
                    .collect();
                pairs.sort_by_key(|pair| pair.0);
                pairs
            })
            .collect()
    }

    /// Runs the production block over a whole sequence, returning the block
    /// outputs, the router logits and the selection.
    fn run_moe_seq(
        block: &MoELayer,
        input: &[f32],
        seq: usize,
        experts: usize,
        top_k: usize,
        hidden: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<f32>) {
        let mut quant_q16: Vec<i16> = Vec::new();
        let mut quant_scales: Vec<f32> = Vec::new();
        let (intermediate, gate_up_len) = moe_scratch_widths(block);
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut out = vec![0.0f32; hidden];
        let mut gate_up = vec![0.0f32; gate_up_len.max(1)];
        let mut act = vec![0.0f32; intermediate.max(1)];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; intermediate.max(1)];
        let mut gate = vec![0.0f32; intermediate.max(1)];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut out,
            gate_up: &mut gate_up,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        let mut seq_logits = vec![0.0f32; seq * experts];
        let mut seq_weights = vec![0.0f32; seq * top_k];
        let mut seq_indices = vec![0usize; seq * top_k];
        let mut seq_out = vec![0.0f32; seq * hidden];
        for position in 0..seq {
            let x = &input[position * hidden..(position + 1) * hidden];
            moe_block(
                block,
                hidden,
                x,
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )
            .expect("moe block");
            seq_logits[position * experts..(position + 1) * experts]
                .copy_from_slice(scratch.logits);
            seq_weights[position * top_k..(position + 1) * top_k].copy_from_slice(scratch.weights);
            seq_indices[position * top_k..(position + 1) * top_k].copy_from_slice(scratch.indices);
            seq_out[position * hidden..(position + 1) * hidden].copy_from_slice(scratch.out);
        }
        (seq_out, seq_logits, seq_indices, seq_weights)
    }

    /// The routed block against the tiny oracle through the production loader
    /// and forward: router matvec, shared selection, interleaved experts, then
    /// the post-MLP convolution.
    #[test]
    fn moe_block_matches_the_tiny_oracle() {
        let container = oracle_path("inkling", "tiny-model/tiny.mcf");
        assert!(
            container.exists(),
            "fixture missing: {}",
            container.display()
        );
        let reference = oracle_path("inkling", "tiny.json");
        let raw = std::fs::read(&reference)
            .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
        let pass = &doc["passes"][0];
        let opened = crate::loader::open_container(&container).expect("open container");
        let cfg = &opened.config;
        let model = &opened.model;
        let hidden = cfg.hidden_size as usize;
        let seq = doc["input_ids"][0].as_array().expect("input_ids").len();
        let experts = cfg.num_experts as usize;
        let top_k = cfg.num_experts_per_tok as usize;
        let moe = cfg.moe_intermediate_size as usize;
        let kernel = cfg.conv_kernel_size as usize;
        let opts = crate::loader::LoadOptions::default();
        const TOL: f32 = 1e-5;

        for layer in [0usize, 3, 5, 11] {
            let block = crate::loader::load_moe_layer(model, cfg, &opened.spec, layer, &opts)
                .expect("moe block");
            let raw_input = mechanism_output(pass, &format!("model.layers.{layer}.mlp_input"));
            let norm_weight = model
                .read_f32(&format!("model.llm.layers.{layer}.mlp_norm.weight"))
                .expect("mlp norm");
            let mut normed = vec![0.0f32; raw_input.len()];
            for position in 0..seq {
                let range = position * hidden..(position + 1) * hidden;
                rms_norm(
                    &mut normed[range.clone()],
                    &raw_input[range],
                    &norm_weight,
                    cfg.rms_norm_eps as f32,
                );
            }

            let (out, logits, indices, weights) =
                run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
            let capture = &pass["routers"][layer];
            let want_logits = oracle_values(&capture["logits"]);
            let logits_diff =
                mantle_testkit::max_abs_diff_checked(&logits, &want_logits, "router logits");
            let want_selection = captured_selection(capture, seq, top_k);
            let got_selection = sorted_selection(&indices, &weights, top_k);
            let mut selection_diff = 0.0f32;
            for (want, got) in want_selection.iter().zip(&got_selection) {
                let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
                let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
                assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
                for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                    selection_diff = selection_diff.max((want_weight - got_weight).abs());
                }
            }

            let conv_weight = model
                .read_f32(&format!("model.llm.layers.{layer}.mlp_sconv.weight"))
                .expect("post-MLP convolution");
            let mut conv = vec![0.0f32; seq * hidden];
            mantle_ops::conv::short_conv_static(&mut conv, &out, &conv_weight, seq, hidden, kernel)
                .expect("post-MLP convolution");
            let expected =
                mechanism_output(pass, &format!("model.layers.{layer}.post_mlp_convolution"));
            let conv_diff =
                mantle_testkit::max_abs_diff_checked(&conv, &expected, "post-MLP convolution");

            let (raw_out, ..) = run_moe_seq(&block, &raw_input, seq, experts, top_k, hidden);
            let mut raw_conv = vec![0.0f32; seq * hidden];
            mantle_ops::conv::short_conv_static(
                &mut raw_conv,
                &raw_out,
                &conv_weight,
                seq,
                hidden,
                kernel,
            )
            .expect("post-MLP convolution");
            let raw_error =
                mantle_testkit::max_abs_diff_checked(&raw_conv, &expected, "raw MLP input");

            let w13 = model
                .read_f32(&format!("model.llm.layers.{layer}.mlp.experts.w13_weight"))
                .expect("expert gate/up");
            let mut halves = vec![0.0f32; w13.len()];
            for expert in 0..experts {
                for unit in 0..moe {
                    let gate_src = (expert * 2 * moe + 2 * unit) * hidden;
                    let up_src = gate_src + hidden;
                    let gate_dst = (expert * 2 * moe + unit) * hidden;
                    let up_dst = gate_dst + moe * hidden;
                    halves[gate_dst..gate_dst + hidden]
                        .copy_from_slice(&w13[gate_src..gate_src + hidden]);
                    halves[up_dst..up_dst + hidden].copy_from_slice(&w13[up_src..up_src + hidden]);
                }
            }
            let bytes: Vec<u8> = halves
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let mat = crate::model::Mat::from_owned(experts * 2 * moe, hidden, DType::F32, bytes)
                .expect("halves matrix");
            let MoEExperts::Interleaved(stacked) = &block.experts else {
                panic!("the tiny experts are interleaved");
            };
            let halves_block = MoELayer {
                router: block.router.clone(),
                expert_bias: block.expert_bias.clone(),
                shared: None,
                experts: MoEExperts::Interleaved(Box::new(crate::runtime::StackedExperts {
                    gate_up: StackedMat::Dense(mat),
                    down: stacked.down.clone(),
                    experts,
                    intermediate: moe,
                })),
                activation: block.activation,
                router_score: block.router_score,
                top_k: block.top_k,
                route_scale: block.route_scale,
                norm_eps: block.norm_eps,
            };
            let (halves_out, ..) = run_moe_seq(&halves_block, &normed, seq, experts, top_k, hidden);
            let mut halves_conv = vec![0.0f32; seq * hidden];
            mantle_ops::conv::short_conv_static(
                &mut halves_conv,
                &halves_out,
                &conv_weight,
                seq,
                hidden,
                kernel,
            )
            .expect("post-MLP convolution");
            let layout_error =
                mantle_testkit::max_abs_diff_checked(&halves_conv, &expected, "halves layout");

            // Fast sigmoid against the exact sigmoid: the oracle is torch, whose
            // sigmoid is exact. This measures what the choice costs on the
            // fixture's logits.
            let mut fast_block = block.clone();
            fast_block.router_score = mantle_ops::routing::RouterScore::FastSigmoid;
            let (_, _, fast_indices, fast_weights) =
                run_moe_seq(&fast_block, &normed, seq, experts, top_k, hidden);
            let fast_selection = sorted_selection(&fast_indices, &fast_weights, top_k);
            let mut fast_diff = 0.0f32;
            for (exact, fast) in got_selection.iter().zip(&fast_selection) {
                for ((exact_id, exact_weight), (fast_id, fast_weight)) in exact.iter().zip(fast) {
                    if exact_id == fast_id {
                        fast_diff = fast_diff.max((exact_weight - fast_weight).abs());
                    }
                }
            }

            println!(
                "moe block layer {layer}: router logits {logits_diff:.3e}, selection \
                 {selection_diff:.3e}, post-MLP conv {conv_diff:.3e}, raw input \
                 {raw_error:.3e}, halves layout {layout_error:.3e}, fast sigmoid {fast_diff:.3e}"
            );
            assert!(
                logits_diff < TOL,
                "layer {layer} router logits {logits_diff:.3e}"
            );
            assert!(
                selection_diff < TOL,
                "layer {layer} routing weights {selection_diff:.3e}"
            );
            assert!(conv_diff < TOL, "layer {layer} MoE {conv_diff:.3e}");
            assert!(
                TOL < raw_error,
                "layer {layer} raw-input error {raw_error:.3e} is not above the tolerance"
            );
            assert!(
                TOL < layout_error,
                "layer {layer} halves-layout error {layout_error:.3e} is not above the tolerance"
            );
        }
    }

    /// Collects the residual stream after every decoder layer for one token.
    #[derive(Default)]
    struct ResidualSink {
        rows: Vec<Vec<f32>>,
    }

    impl TraceSink for ResidualSink {
        fn hidden_state(&mut self, layer: i32, values: &[f32]) {
            if layer >= 0 {
                self.rows.push(values.to_vec());
            }
        }
    }

    /// LFM2-MoE against the tiny reference: the per-expert gate/up/down layout,
    /// the exact-sigmoid router with its selection bias and scale, the dense
    /// FFN below `num_dense_layers` and the routed block above it, end to end
    /// through the production loader and token loop.
    #[test]
    fn lfm2_moe_matches_the_tiny_oracle() {
        let container = oracle_path("lfm2_moe", "tiny-model/tiny.mcf");
        assert!(
            container.exists(),
            "fixture missing: {}",
            container.display()
        );
        let reference = oracle_path("lfm2_moe", "tiny.json");
        let raw = std::fs::read(&reference)
            .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
        let cfg = &doc["config"];
        let hidden = cfg["hidden_size"].as_u64().expect("hidden") as usize;
        let experts = cfg["num_experts"].as_u64().expect("experts") as usize;
        let top_k = cfg["num_experts_per_tok"].as_u64().expect("top_k") as usize;
        let layers = cfg["num_hidden_layers"].as_u64().expect("layers") as usize;
        let dense_layers = cfg["num_dense_layers"].as_u64().expect("dense") as usize;
        let route_scale = cfg["routed_scaling_factor"].as_f64().expect("scale") as f32;
        let input_ids: Vec<i32> = doc["input_ids"][0]
            .as_array()
            .expect("input_ids")
            .iter()
            .map(|id| id.as_i64().expect("token") as i32)
            .collect();
        let seq = input_ids.len();
        const TOL: f32 = 1e-5;

        let opened = crate::loader::open_container(&container).expect("open container");
        let spec = &opened.spec;
        let model = &opened.model;
        assert_eq!(spec.name, "lfm2_moe", "arch dispatch");
        assert_eq!(
            spec.moe_router_score,
            mantle_model::RouterScoreKind::ExactSigmoid,
            "the reference router sigmoid is exact"
        );
        assert_eq!(
            spec.moe_expert_layout,
            mantle_model::MoEExpertLayout::Separate,
            "one gate/up/down tensor per expert"
        );
        assert_eq!(opened.config.num_dense_layers as usize, dense_layers);
        assert_eq!(opened.config.num_experts_per_tok as usize, top_k);
        assert!(
            (opened.config.route_scale as f32 - route_scale).abs() < 1e-6,
            "routed_scaling_factor must reach route_scale, got {}",
            opened.config.route_scale
        );

        // The routed layers carry no dense FFN and the dense ones carry no
        // routed block: the two are chosen by index, not by what is present.
        let opts = crate::loader::LoadOptions::default();
        let instance = crate::loader::load_model(&container, 0, &opts).expect("load model");
        for (layer, loaded) in instance.layers.iter().enumerate().take(layers) {
            assert_eq!(
                loaded.moe.is_some(),
                layer >= dense_layers,
                "layer {layer}: routed block presence"
            );
            assert_eq!(
                loaded.ffn_up.is_some(),
                layer < dense_layers,
                "layer {layer}: dense FFN presence"
            );
        }

        // The routed block on its own, fed the reference's normed block input.
        for (slot, layer) in (dense_layers..layers).enumerate() {
            let block = crate::loader::load_moe_layer(model, &opened.config, spec, layer, &opts)
                .expect("moe block");
            let normed = oracle_values(&doc["ffn"][layer]["input"]);
            let want_out = oracle_values(&doc["ffn"][layer]["output"]);
            let (out, logits, indices, weights) =
                run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
            let block_diff = mantle_testkit::max_abs_diff_checked(&out, &want_out, "block output");

            let router = &doc["routers"][slot];
            let logits_diff = mantle_testkit::max_abs_diff_checked(
                &logits,
                &oracle_values(&router["logits"]),
                "router logits",
            );
            let want_selection = captured_selection(router, seq, top_k);
            let got_selection = sorted_selection(&indices, &weights, top_k);
            let mut weight_diff = 0.0f32;
            for (want, got) in want_selection.iter().zip(&got_selection) {
                let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
                let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
                assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
                for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                    weight_diff = weight_diff.max((want_weight - got_weight).abs());
                }
            }
            println!(
                "lfm2_moe layer {layer}: logits {logits_diff:.3e}, weights {weight_diff:.3e}, \
                 block {block_diff:.3e}"
            );
            assert!(
                logits_diff < TOL,
                "layer {layer} router logits {logits_diff:.3e}"
            );
            assert!(
                weight_diff < TOL,
                "layer {layer} routing weights {weight_diff:.3e}"
            );
            assert!(
                block_diff < TOL,
                "layer {layer} block output {block_diff:.3e}"
            );

            // The fixture has to be able to see the choices it gates. Drop the
            // selection bias: the routed experts move by orders of magnitude
            // more than the tolerance if the bias is ignored. The exact sigmoid
            // is not in that class: the fast approximation is within ~2e-6
            // relative, which normalisation shrinks below f32 noise on a 6-expert
            // router, so it is printed rather than asserted here.
            let mut dropped = block.clone();
            dropped.expert_bias.values = vec![0.0; experts];
            let (no_bias, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
            let bias_error =
                mantle_testkit::max_abs_diff_checked(&no_bias, &want_out, "no selection bias");
            dropped = block.clone();
            dropped.router_score = mantle_ops::routing::RouterScore::FastSigmoid;
            let (fast, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
            let fast_error = mantle_testkit::max_abs_diff_checked(&fast, &want_out, "fast sigmoid");
            println!(
                "lfm2_moe layer {layer}: no bias {bias_error:.3e}, fast sigmoid {fast_error:.3e}"
            );
            assert!(
                TOL < bias_error,
                "layer {layer}: zeroing the bias moved the block by {bias_error:.3e}, so the \
                 fixture cannot gate the bias"
            );
        }

        // The whole decode loop: every layer's residual at every position.
        let mut model = Model::new(instance).expect("model");
        let mut worst = 0.0f32;
        let mut logits = Vec::new();
        for (position, &token) in input_ids.iter().enumerate() {
            let mut sink = ResidualSink::default();
            logits = model
                .forward_token_with_trace(token, &mut sink)
                .expect("forward token");
            assert_eq!(sink.rows.len(), layers, "position {position}: taps");
            for (layer, row) in sink.rows.iter().enumerate() {
                let want = oracle_values(&doc["layers"][layer]["output"][0][position]);
                let diff = mantle_testkit::max_abs_diff_checked(
                    row,
                    &want,
                    &format!("layer {layer} position {position}"),
                );
                worst = worst.max(diff);
                assert!(
                    diff < TOL,
                    "layer {layer} position {position}: residual {diff:.3e}"
                );
            }
        }
        let want_logits = oracle_values(&doc["logits"][0][seq - 1]);
        let logits_diff = mantle_testkit::max_abs_diff_checked(&logits, &want_logits, "logits");
        println!("lfm2_moe residual {worst:.3e}, final logits {logits_diff:.3e}");
        assert!(logits_diff < TOL, "final logits {logits_diff:.3e}");
    }

    /// MiniCPM5-MoE against the tiny reference: the gated grouped-query
    /// attention, the dense first layer, the DeepSeek-style router with its
    /// selection bias and scale, the shared expert beside the routed experts,
    /// end to end through the production loader and token loop.
    #[test]
    fn minicpm5_moe_matches_the_tiny_oracle() {
        let container = oracle_path("minicpm5_moe", "tiny-model/tiny.mcf");
        assert!(
            container.exists(),
            "fixture missing: {}",
            container.display()
        );
        let reference = oracle_path("minicpm5_moe", "tiny.json");
        let raw = std::fs::read(&reference)
            .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
        let cfg = &doc["config"];
        let hidden = cfg["hidden_size"].as_u64().expect("hidden") as usize;
        let experts = cfg["num_experts"].as_u64().expect("experts") as usize;
        let top_k = cfg["num_experts_per_tok"].as_u64().expect("top_k") as usize;
        let layers = cfg["num_hidden_layers"].as_u64().expect("layers") as usize;
        let dense_layers = cfg["num_dense_layers"].as_u64().expect("dense") as usize;
        let route_scale = cfg["routed_scaling_factor"].as_f64().expect("scale") as f32;
        let input_ids: Vec<i32> = doc["input_ids"][0]
            .as_array()
            .expect("input_ids")
            .iter()
            .map(|id| id.as_i64().expect("token") as i32)
            .collect();
        let seq = input_ids.len();
        const TOL: f32 = 1e-5;

        let opened = crate::loader::open_container(&container).expect("open container");
        let spec = &opened.spec;
        let model = &opened.model;
        assert_eq!(spec.name, "minicpm5_moe", "arch dispatch");
        assert_eq!(
            spec.moe_router_score,
            mantle_model::RouterScoreKind::ExactSigmoid,
            "the reference router sigmoid is exact"
        );
        assert_eq!(
            spec.moe_expert_layout,
            mantle_model::MoEExpertLayout::Separate,
            "one gate/up/down tensor per expert"
        );
        assert_eq!(opened.config.num_dense_layers as usize, dense_layers);
        assert_eq!(opened.config.num_experts as usize, experts);
        assert_eq!(opened.config.num_experts_per_tok as usize, top_k);
        assert!(
            (opened.config.route_scale as f32 - route_scale).abs() < 1e-6,
            "routed_scaling_factor must reach route_scale, got {}",
            opened.config.route_scale
        );
        assert!(
            opened.config.attn_output_gate,
            "use_gated_attention must reach attn_output_gate"
        );

        // A router wider than the shared selector holds has to be refused at
        // load: the block would otherwise run with its shared expert alone.
        let mut too_wide = opened.config.clone();
        too_wide.num_experts_per_tok = mantle_ops::MAX_TOP_K as i64 + 1;
        match crate::loader::load_moe_layer(
            model,
            &too_wide,
            spec,
            dense_layers,
            &crate::loader::LoadOptions::default(),
        ) {
            Err(error) => assert!(
                format!("{error}").contains("num_experts_per_tok"),
                "the refusal has to name the field: {error}"
            ),
            Ok(_) => panic!("a 17-way router has nowhere to go and must not load"),
        }

        let opts = crate::loader::LoadOptions::default();
        let instance = crate::loader::load_model(&container, 0, &opts).expect("load model");
        let q_dim = instance.head_count * instance.head_dim;
        for (layer, loaded) in instance.layers.iter().enumerate().take(layers) {
            assert_eq!(
                loaded.moe.is_some(),
                layer >= dense_layers,
                "layer {layer}: routed block presence"
            );
            assert_eq!(
                loaded.ffn_up.is_some(),
                layer < dense_layers,
                "layer {layer}: dense FFN presence"
            );
            // The fused `q_proj` splits into a query and a per-head gate, so a
            // loader that kept the fused width or dropped the gate fails here
            // before any number is compared.
            let gate = loaded.attn_gate.as_ref().expect("per-head output gate");
            assert_eq!(gate.rows(), q_dim, "layer {layer}: gate rows");
            assert!(
                loaded.wq.as_ref().is_some_and(|wq| wq.rows() == q_dim),
                "layer {layer}: query rows"
            );
            assert!(!loaded.fused_q_gate, "layer {layer}: dense payload splits");
        }
        // The shared width is `moe_intermediate_size * n_shared_experts`, and
        // the fixture sets that count to two so the multiply is not an identity.
        let shared_width = (cfg["moe_intermediate_size"].as_u64().expect("moe width")
            * cfg["num_shared_experts"].as_u64().expect("shared count"))
            as usize;
        assert_eq!(
            instance.layers[1]
                .moe
                .as_ref()
                .and_then(|block| block.shared.as_ref())
                .map(|shared| shared.intermediate),
            Some(shared_width),
            "layer 1: shared expert width"
        );

        // The routed block on its own, fed the reference's normed block input.
        for (slot, layer) in (dense_layers..layers).enumerate() {
            let block = crate::loader::load_moe_layer(model, &opened.config, spec, layer, &opts)
                .expect("moe block");
            let normed = oracle_values(&doc["ffn"][layer]["input"]);
            let want_out = oracle_values(&doc["ffn"][layer]["output"]);
            let (out, logits, indices, weights) =
                run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
            let block_diff = mantle_testkit::max_abs_diff_checked(&out, &want_out, "block output");

            let router = &doc["routers"][slot];
            let logits_diff = mantle_testkit::max_abs_diff_checked(
                &logits,
                &oracle_values(&router["logits"]),
                "router logits",
            );
            let want_selection = captured_selection(router, seq, top_k);
            let got_selection = sorted_selection(&indices, &weights, top_k);
            let mut weight_diff = 0.0f32;
            for (want, got) in want_selection.iter().zip(&got_selection) {
                let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
                let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
                assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
                for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                    weight_diff = weight_diff.max((want_weight - got_weight).abs());
                }
            }
            println!(
                "minicpm5_moe layer {layer}: logits {logits_diff:.3e}, weights {weight_diff:.3e}, \
                 block {block_diff:.3e}"
            );
            assert!(
                logits_diff < TOL,
                "layer {layer} router logits {logits_diff:.3e}"
            );
            assert!(
                weight_diff < TOL,
                "layer {layer} routing weights {weight_diff:.3e}"
            );
            assert!(
                block_diff < TOL,
                "layer {layer} block output {block_diff:.3e}"
            );

            // The fixture has to see the mechanisms it gates. Dropping the
            // shared expert removes a whole additive term; dropping the bias
            // changes which experts the router selects.
            let mut dropped = block.clone();
            dropped.shared = None;
            let (no_shared, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
            let shared_error =
                mantle_testkit::max_abs_diff_checked(&no_shared, &want_out, "no shared expert");
            dropped = block.clone();
            dropped.expert_bias.values = vec![0.0; experts];
            let (no_bias, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
            let bias_error =
                mantle_testkit::max_abs_diff_checked(&no_bias, &want_out, "no selection bias");
            println!(
                "minicpm5_moe layer {layer}: no shared {shared_error:.3e}, \
                 no bias {bias_error:.3e}"
            );
            assert!(
                TOL < shared_error,
                "layer {layer}: dropping the shared expert moved the block by {shared_error:.3e}, \
                 so the fixture cannot gate it"
            );
            assert!(
                TOL < bias_error,
                "layer {layer}: zeroing the bias moved the block by {bias_error:.3e}, so the \
                 fixture cannot gate the bias"
            );
        }

        // The whole decode loop: every layer's residual at every position.
        let mut model = Model::new(instance).expect("model");
        let mut worst = 0.0f32;
        let mut logits = Vec::new();
        for (position, &token) in input_ids.iter().enumerate() {
            let mut sink = ResidualSink::default();
            logits = model
                .forward_token_with_trace(token, &mut sink)
                .expect("forward token");
            assert_eq!(sink.rows.len(), layers, "position {position}: taps");
            for (layer, row) in sink.rows.iter().enumerate() {
                let want = oracle_values(&doc["layers"][layer]["output"][0][position]);
                let diff = mantle_testkit::max_abs_diff_checked(
                    row,
                    &want,
                    &format!("layer {layer} position {position}"),
                );
                worst = worst.max(diff);
                assert!(
                    diff < TOL,
                    "layer {layer} position {position}: residual {diff:.3e}"
                );
            }
        }
        let want_logits = oracle_values(&doc["logits"][0][seq - 1]);
        let logits_diff = mantle_testkit::max_abs_diff_checked(&logits, &want_logits, "logits");
        println!("minicpm5_moe residual {worst:.3e}, final logits {logits_diff:.3e}");
        assert!(logits_diff < TOL, "final logits {logits_diff:.3e}");
    }

    fn synthetic_f32(rows: usize, cols: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 4);
        for index in 0..rows * cols {
            let value = ((index as f32) * 0.001).sin() * 0.05;
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// Times the routed block at a published-model scale: 32 experts, top 8,
    /// hidden 512, expert width 256. Run with
    /// `cargo test -p mantle-engine --lib bench_moe_block -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing benchmark"]
    fn bench_moe_block() {
        let hidden = 512usize;
        let moe = 256usize;
        let experts = 32usize;
        let top_k = 8usize;
        let router = Weight::Dense {
            name: "router".to_string(),
            mat: crate::model::Mat::from_owned(
                experts,
                hidden,
                DType::F32,
                synthetic_f32(experts, hidden),
            )
            .expect("router"),
        };
        let gate_up = crate::model::Mat::from_owned(
            experts * 2 * moe,
            hidden,
            DType::F32,
            synthetic_f32(experts * 2 * moe, hidden),
        )
        .expect("gate_up");
        let down = crate::model::Mat::from_owned(
            experts * hidden,
            moe,
            DType::F32,
            synthetic_f32(experts * hidden, moe),
        )
        .expect("down");
        let block = MoELayer {
            router,
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Interleaved(Box::new(crate::runtime::StackedExperts {
                gate_up: StackedMat::Dense(gate_up),
                down: StackedMat::Dense(down),
                experts,
                intermediate: moe,
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::FastSigmoid,
            top_k,
            route_scale: 8.0,
            norm_eps: 0.0,
        };
        let x = vec![0.01f32; hidden];
        let mut quant_q16: Vec<i16> = Vec::new();
        let mut quant_scales: Vec<f32> = Vec::new();
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut out = vec![0.0f32; hidden];
        let mut gate_up_scratch = vec![0.0f32; 2 * moe];
        let mut act = vec![0.0f32; moe];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; moe];
        let mut gate = vec![0.0f32; moe];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut out,
            gate_up: &mut gate_up_scratch,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        for _ in 0..20 {
            moe_block(
                &block,
                hidden,
                &x,
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )
            .expect("moe block");
        }
        let iters = 200usize;
        let start = std::time::Instant::now();
        for _ in 0..iters {
            moe_block(
                &block,
                hidden,
                std::hint::black_box(&x),
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )
            .expect("moe block");
            std::hint::black_box(&scratch.out);
        }
        let elapsed = start.elapsed();
        println!(
            "moe block: {:.1} us/token ({experts} experts, top {top_k}, hidden {hidden}, \
             width {moe})",
            elapsed.as_secs_f64() * 1e6 / iters as f64
        );
    }

    /// One expert of a stacked payload as f32, through the crate's own decoder.
    fn dequant_native_expert_f32(
        format: ExpertFormat,
        codes: &[u8],
        scales: &[u8],
        factor: f32,
        shape: [usize; 2],
        expert: usize,
    ) -> Vec<f32> {
        let [rows, cols] = shape;
        let packed_cols = match format {
            ExpertFormat::NvFp4 => cols / 2,
            ExpertFormat::MxFp8 => cols,
        };
        let codes_per_expert = rows * packed_cols;
        let scales_per_expert = rows * (cols / format.block());
        let factor = [factor];
        let tensor = mcf::ExpertTensor {
            format,
            packed: &codes[expert * codes_per_expert..(expert + 1) * codes_per_expert],
            scale: &scales[expert * scales_per_expert..(expert + 1) * scales_per_expert],
            amax: match format {
                ExpertFormat::NvFp4 => Some(&factor[..]),
                ExpertFormat::MxFp8 => None,
            },
            denominator: 1.0,
            experts: 1,
            rows,
            packed_cols,
        };
        let mut out = vec![0.0f32; rows * cols];
        mcf::dequantize_experts_to_f32(&tensor, &mut out).expect("dequantise one expert");
        out
    }

    #[test]
    fn native_expert_matvec_matches_f32_dequant_for_nvfp4_and_mxfp8() {
        for &(rows, cols) in &[(3usize, 32usize), (512usize, 64usize)] {
            let experts = 2usize;
            let shape = [experts as u64, rows as u64, cols as u64];
            let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();

            for (format, dtype) in [
                (ExpertFormat::NvFp4, DType::NVFP4),
                (ExpertFormat::MxFp8, DType::MXFP8),
            ] {
                let (codes, scales, factors) = match format {
                    ExpertFormat::NvFp4 => (
                        (0..experts * rows * cols / 2)
                            .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 5 + 1) & 0x0F) as u8)
                            .collect::<Vec<u8>>(),
                        (0..experts * rows * cols / 16)
                            .map(|i| if i % 3 == 0 { 0x38 } else { 0x30 })
                            .collect::<Vec<u8>>(),
                        Some(vec![1.25f32, 0.375f32]),
                    ),
                    ExpertFormat::MxFp8 => (
                        (0..experts * rows * cols)
                            .map(|i| match i % 4 {
                                0 => 0x38,
                                1 => 0x40,
                                2 => 0xb8,
                                _ => 0x30,
                            })
                            .collect::<Vec<u8>>(),
                        (0..experts * rows * cols / 32)
                            .map(|i| 125 + (i % 5) as u8)
                            .collect::<Vec<u8>>(),
                        None,
                    ),
                };

                let payload =
                    mcf::encode_native_experts(format, &shape, &codes, &scales, factors.as_deref())
                        .expect("encode native experts");
                let native = NativeExpertMat::from_owned(dtype, [experts, rows, cols], payload)
                    .expect("native mat");

                for expert in 0..experts {
                    let mut got = vec![0.0f32; rows];
                    native_expert_matvec(&mut got, &native, expert, &x, "test")
                        .expect("native_expert_matvec");

                    let factor = factors.as_ref().map_or(1.0, |f| f[expert]);
                    let weights = dequant_native_expert_f32(
                        format,
                        &codes,
                        &scales,
                        factor,
                        [rows, cols],
                        expert,
                    );
                    for r in 0..rows {
                        let want: f32 = weights[r * cols..(r + 1) * cols]
                            .iter()
                            .zip(x.iter())
                            .map(|(&w, &xv)| w * xv)
                            .sum();
                        assert!(
                            (got[r] - want).abs() <= 1e-5,
                            "{format:?} ({rows}x{cols}) expert {expert} row {r}: got {}, want {want}",
                            got[r]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn native_expert_moe_block_matches_f32_dense() {
        let experts = 2usize;
        let top_k = 2usize;
        let hidden = 32usize;
        let moe = 32usize;

        let gu_codes: Vec<u8> = (0..experts * 2 * moe * hidden / 2)
            .map(|i| (((i * 3 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 2) & 0x0F) as u8)
            .collect();
        let gu_scales = vec![0x38u8; experts * 2 * moe * hidden / 16];
        let gu_factors = [1.0f32, 0.5f32];
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * moe) as u64, hidden as u64],
            &gu_codes,
            &gu_scales,
            Some(&gu_factors),
        )
        .expect("encode gate_up");
        let gu_native =
            NativeExpertMat::from_owned(DType::NVFP4, [experts, 2 * moe, hidden], gu_payload)
                .expect("native gate_up");

        let dn_codes: Vec<u8> = (0..experts * hidden * moe)
            .map(|i| if i % 2 == 0 { 0x38 } else { 0xb0 })
            .collect();
        let dn_scales = vec![127u8; experts * hidden * moe / 32];
        let dn_payload = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, hidden as u64, moe as u64],
            &dn_codes,
            &dn_scales,
            None,
        )
        .expect("encode down");
        let dn_native =
            NativeExpertMat::from_owned(DType::MXFP8, [experts, hidden, moe], dn_payload)
                .expect("native down");

        let mut gu_f32 = Vec::new();
        let mut dn_f32 = Vec::new();
        for (e, &factor) in gu_factors.iter().enumerate() {
            gu_f32.extend(dequant_native_expert_f32(
                ExpertFormat::NvFp4,
                &gu_codes,
                &gu_scales,
                factor,
                [2 * moe, hidden],
                e,
            ));
            dn_f32.extend(dequant_native_expert_f32(
                ExpertFormat::MxFp8,
                &dn_codes,
                &dn_scales,
                1.0,
                [hidden, moe],
                e,
            ));
        }
        let gu_dense = Mat::from_owned(
            experts * 2 * moe,
            hidden,
            DType::F32,
            gu_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .expect("dense gate_up");
        let dn_dense = Mat::from_owned(
            experts * hidden,
            moe,
            DType::F32,
            dn_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .expect("dense down");

        let router = Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
                .expect("router"),
        };
        let make_block = |gate_up: StackedMat, down: StackedMat| MoELayer {
            router: router.clone(),
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Interleaved(Box::new(crate::runtime::StackedExperts {
                gate_up,
                down,
                experts,
                intermediate: moe,
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::FastSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        let native_block = make_block(StackedMat::Native(gu_native), StackedMat::Native(dn_native));
        let dense_block = make_block(StackedMat::Dense(gu_dense), StackedMat::Dense(dn_dense));

        let x: Vec<f32> = (0..hidden).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let run = |block: &MoELayer| {
            let mut quant_q16 = Vec::new();
            let mut quant_scales = Vec::new();
            let mut logits = vec![0.0f32; experts];
            let mut indices = vec![0usize; top_k];
            let mut weights = vec![0.0f32; top_k];
            let mut out = vec![0.0f32; hidden];
            let mut gate_up = vec![0.0f32; 2 * moe];
            let mut act = vec![0.0f32; moe];
            let mut expert_out = vec![0.0f32; hidden];
            let mut up = vec![0.0f32; moe];
            let mut gate = vec![0.0f32; moe];
            let mut scratch = MoeScratch {
                logits: &mut logits,
                indices: &mut indices,
                weights: &mut weights,
                out: &mut out,
                gate_up: &mut gate_up,
                act: &mut act,
                expert_out: &mut expert_out,
                up: &mut up,
                gate: &mut gate,
            };
            moe_block(
                block,
                hidden,
                &x,
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )
            .expect("moe_block");
            out
        };

        let got = run(&native_block);
        let want = run(&dense_block);
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() <= 1e-5, "dim {i}: got {g}, want {w}");
        }
    }

    /// Times a routed block over a prefill chunk both ways: one token at a
    /// time, and grouped by expert. Run with
    /// `cargo test --release -p mantle-engine --lib bench_moe_block_seq -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing benchmark"]
    fn bench_moe_block_seq() {
        let experts = 32usize;
        let top_k = 8usize;
        let hidden = 512usize;
        let moe = 512usize;
        let seq = 64usize;

        let gu_codes = vec![0x31u8; experts * 2 * moe * hidden / 2];
        let gu_scales = vec![0x38u8; experts * 2 * moe * hidden / 16];
        let gu_factors = vec![0.5f32; experts];
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * moe) as u64, hidden as u64],
            &gu_codes,
            &gu_scales,
            Some(&gu_factors),
        )
        .expect("encode gate_up");
        let dn_codes = vec![0x38u8; experts * hidden * moe];
        let dn_scales = vec![127u8; experts * hidden * moe / 32];
        let dn_payload = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, hidden as u64, moe as u64],
            &dn_codes,
            &dn_scales,
            None,
        )
        .expect("encode down");
        let block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, DType::F32, synthetic_f32(experts, hidden))
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: DType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Interleaved(Box::new(crate::runtime::StackedExperts {
                gate_up: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        DType::NVFP4,
                        [experts, 2 * moe, hidden],
                        gu_payload,
                    )
                    .expect("native gate_up"),
                ),
                down: StackedMat::Native(
                    NativeExpertMat::from_owned(DType::MXFP8, [experts, hidden, moe], dn_payload)
                        .expect("native down"),
                ),
                experts,
                intermediate: moe,
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::FastSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        let mut x_seq = vec![0.0f32; seq * hidden];
        for (index, value) in x_seq.iter_mut().enumerate() {
            *value = ((index % 29) as f32 * 0.05 - 0.7).sin();
        }
        let mut grouped = vec![0.0f32; seq * hidden];

        let mut best_token = f64::MAX;
        let mut best_grouped = f64::MAX;
        for _ in 0..3 {
            let start = std::time::Instant::now();
            run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
            best_token = best_token.min(start.elapsed().as_secs_f64() * 1e3);

            let start = std::time::Instant::now();
            moe_block_seq(&block, hidden, &x_seq, &mut grouped).expect("grouped block");
            best_grouped = best_grouped.min(start.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "{seq} tokens, {top_k}/{experts} experts, hidden {hidden}, moe {moe}: \
             per token {best_token:.2} ms, grouped {best_grouped:.2} ms, \
             {:.2}x",
            best_token / best_grouped
        );
    }

    /// Grouped prefill against the per-token block on native experts: the same
    /// selection, and each row's dot only reassociated.
    #[test]
    fn moe_block_seq_matches_the_token_path_for_native_experts() {
        let experts = 4usize;
        let top_k = 2usize;
        let hidden = 32usize;
        let moe = 32usize;
        let seq = 6usize;

        let gu_codes: Vec<u8> = (0..experts * 2 * moe * hidden / 2)
            .map(|i| (((i * 3 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 2) & 0x0F) as u8)
            .collect();
        let gu_scales = vec![0x38u8; experts * 2 * moe * hidden / 16];
        let gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * moe) as u64, hidden as u64],
            &gu_codes,
            &gu_scales,
            Some(&gu_factors),
        )
        .expect("encode gate_up");

        // Positions 3 and 5 repeat earlier rows, so at least one expert is
        // visited for a group of three or more tokens.
        let mut x_seq = vec![0.0f32; seq * hidden];
        for position in 0..seq {
            let seed = position % 3;
            for col in 0..hidden {
                x_seq[position * hidden + col] =
                    (((seed * 7 + col * 5) % 23) as f32 * 0.037 - 0.4).sin();
            }
        }

        // The published container mixes formats across layers, so the down
        // projection is gated in both, and the shared expert (an always-on dense
        // expert the routed output accumulates onto) is gated as well.
        for (down_format, with_shared) in [
            (ExpertFormat::NvFp4, false),
            (ExpertFormat::MxFp8, false),
            (ExpertFormat::NvFp4, true),
        ] {
            let (dn_payload, dn_dtype) = match down_format {
                ExpertFormat::NvFp4 => (
                    {
                        let codes: Vec<u8> = (0..experts * hidden * moe / 2)
                            .map(|i| {
                                (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 11 + 1) & 0x0F) as u8
                            })
                            .collect();
                        let scales = vec![0x30u8; experts * hidden * moe / 16];
                        let factors: Vec<f32> =
                            (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
                        mcf::encode_native_experts(
                            ExpertFormat::NvFp4,
                            &[experts as u64, hidden as u64, moe as u64],
                            &codes,
                            &scales,
                            Some(&factors),
                        )
                        .expect("encode down")
                    },
                    DType::NVFP4,
                ),
                ExpertFormat::MxFp8 => (
                    {
                        let codes: Vec<u8> = (0..experts * hidden * moe)
                            .map(|i| match i % 4 {
                                0 => 0x38,
                                1 => 0x40,
                                2 => 0xb8,
                                _ => 0x30,
                            })
                            .collect();
                        let scales: Vec<u8> = (0..experts * hidden * moe / 32)
                            .map(|i| 125 + (i % 5) as u8)
                            .collect();
                        mcf::encode_native_experts(
                            ExpertFormat::MxFp8,
                            &[experts as u64, hidden as u64, moe as u64],
                            &codes,
                            &scales,
                            None,
                        )
                        .expect("encode down")
                    },
                    DType::MXFP8,
                ),
            };

            let shared = with_shared.then(|| {
                let dense = |name: &str, rows: usize, cols: usize| Weight::Dense {
                    name: name.to_string(),
                    mat: Mat::from_owned(rows, cols, DType::F32, synthetic_f32(rows, cols))
                        .expect("shared expert weight"),
                };
                crate::runtime::MoEShared {
                    up: dense("shared_up", moe, hidden),
                    gate: dense("shared_gate", moe, hidden),
                    down: dense("shared_down", hidden, moe),
                    intermediate: moe,
                }
            });

            let block = MoELayer {
                router: Weight::Dense {
                    name: "router".to_string(),
                    mat: Mat::from_owned(
                        experts,
                        hidden,
                        DType::F32,
                        synthetic_f32(experts, hidden),
                    )
                    .expect("router"),
                },
                expert_bias: LoadedVec {
                    name: "bias".to_string(),
                    dtype: DType::F32,
                    values: vec![0.0f32; experts],
                },
                shared,
                experts: MoEExperts::Interleaved(Box::new(crate::runtime::StackedExperts {
                    gate_up: StackedMat::Native(
                        NativeExpertMat::from_owned(
                            DType::NVFP4,
                            [experts, 2 * moe, hidden],
                            gu_payload.clone(),
                        )
                        .expect("native gate_up"),
                    ),
                    down: StackedMat::Native(
                        NativeExpertMat::from_owned(
                            dn_dtype,
                            [experts, hidden, moe],
                            dn_payload.clone(),
                        )
                        .expect("native down"),
                    ),
                    experts,
                    intermediate: moe,
                })),
                activation: MoEActivation::Silu,
                router_score: mantle_ops::routing::RouterScore::FastSigmoid,
                top_k,
                route_scale: 1.0,
                norm_eps: 0.0,
            };

            let (want, ..) = run_moe_seq(&block, &x_seq, seq, experts, top_k, hidden);
            let mut got = vec![0.0f32; seq * hidden];
            moe_block_seq(&block, hidden, &x_seq, &mut got).expect("grouped block");

            // Relative to the block's own magnitude: MXFP8 carries values up to
            // 448 * 2^scale, where f32 reassociation is larger in absolute terms
            // than it is for the NVFP4 fixture.
            let magnitude = want.iter().fold(1.0f32, |acc, value| acc.max(value.abs()));
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&want) {
                worst = worst.max((a - b).abs());
            }
            println!(
                "grouped vs token path ({down_format:?}, shared {with_shared}): \
                 {worst:e} over magnitude {magnitude:e}"
            );
            assert!(
                worst <= 1e-6 * magnitude,
                "grouped block diverges by {worst:e} over magnitude {magnitude:e} \
                 with {down_format:?} down, shared {with_shared}"
            );
        }
    }

    /// `cargo test --release -p mantle-engine --lib bench_native_expert_matvec -- --ignored --nocapture`
    #[test]
    #[ignore = "timing benchmark"]
    fn bench_native_expert_matvec() {
        let experts = 1usize;
        let rows = 2304usize;
        let cols = 1152usize;
        let x: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 * 0.05).collect();

        for (format, dtype) in [
            (ExpertFormat::NvFp4, DType::NVFP4),
            (ExpertFormat::MxFp8, DType::MXFP8),
        ] {
            let (codes, scales, factors) = match format {
                ExpertFormat::NvFp4 => (
                    vec![0x31u8; experts * rows * cols / 2],
                    vec![0x38u8; experts * rows * cols / 16],
                    Some(vec![1.0f32]),
                ),
                ExpertFormat::MxFp8 => (
                    vec![0x38u8; experts * rows * cols],
                    vec![127u8; experts * rows * cols / 32],
                    None,
                ),
            };
            let payload = mcf::encode_native_experts(
                format,
                &[experts as u64, rows as u64, cols as u64],
                &codes,
                &scales,
                factors.as_deref(),
            )
            .expect("encode");
            let mat =
                NativeExpertMat::from_owned(dtype, [experts, rows, cols], payload).expect("mat");
            let mut dst = vec![0.0f32; rows];
            for _ in 0..10 {
                native_expert_matvec(&mut dst, &mat, 0, &x, "bench").expect("warmup");
            }
            let iters = 100usize;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                native_expert_matvec(
                    std::hint::black_box(&mut dst),
                    &mat,
                    0,
                    std::hint::black_box(&x),
                    "bench",
                )
                .expect("bench");
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("{format:?} ({rows}x{cols}): {us:.1} us/call");
        }
    }
}
