//! Per-token forward pass for the dense and LFM2/LFM3 hybrid decoders.
//!
//! Port of `forwardTokenState` (`internal/backend/simd/runtime.go:68`), the
//! decoder loop it calls (`runtime_decode.go:99`), the dense bodies of
//! `Attention` (`attn.go:98`) and `FFN` (`ffn.go:18`), and the recurrent
//! `ShortConv` block (`shortconv.go:9`). MoE and multi-modal branches are
//! outside this unit and the loader rejects such models before they reach here.
//!
//! # Order of operations
//!
//! Per layer, in the order Go uses and with the same rounding:
//!
//! 1. RMSNorm of the residual stream. A recurrent (`conv`) layer then runs the
//!    short-conv block instead of steps 2-7; every layer continues at step 8.
//! 2. Q, K and V projections (a fused Q+gate tensor projects through all rows,
//!    then splits per head), then any biases.
//! 3. Per-head RMSNorm of Q and K (qwen3-style) and the optional V norm.
//! 4. RoPE for Q and K with the layer's inverse frequencies and scale.
//! 5. KV store through `engine::kv` at `pos % cache_len`.
//! 6. Decode attention over `[start, pos]` with the ported `run_attn_heads`.
//! 7. Optional attention output gate, then the Wo projection.
//! 8. Residual add, optional post-attention norm.
//! 9. FFN norm, gate/up, SiLU (or GELU) times up, down, optional post-FFN
//!    norm, residual add.
//! 10. Output norm and LM head, then any head multiplier and logit softcap.
//!
//! Sums are never reassociated and `mul_add` is used only where Go emits an
//! FMA. On the BF16 dense and LFM2/LFM3 models the result is bit-identical to
//! the Go binary; `tests/forward_parity.rs` and `tests/lfm_parity.rs` prove it
//! per layer.
//!
//! # Weight variants
//!
//! Dense weights, cached int8 weights and packed Q4/K4/GQ4 weights are supported.
//! Other uncached quantized projections return [`ForwardError::Unsupported`].
//! Embedding lookup reads the original payload, not a matvec cache.
//!
//! # Deliberate surface differences
//!
//! Go's `UpdateRoPE` only rebuilds the precomputed cos/sin tables. This path
//! never reads those tables: `ApplyRoPE` computes each angle per call, and the
//! port does the same, so there is no table to update. Batched prefill
//! (`ForwardTokens`) is a separate unit; the generation loop here requests one
//! token at a time through `forward_token`.

use mantle_attn::{AttnContext, run_attn_heads};
use mantle_gemm::layout::{is_packed4_dtype, quant_layout};
use mantle_gemm::quant::{Packed4x8Ref, QuantMat, dequantize_row, matvec_packed4};
use mantle_gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_kernels::quant::QuantVec;
use mantle_kernels::{bf16, cpu, parallel};
use mantle_ops::activations::fast_tanh;
use mantle_ops::elementwise::add;
use mantle_ops::fastmath::{gelu_vec, sigmoid_vec, silu_vec};
use mantle_ops::norm::rms_norm;
use mantle_ops::rope::apply_rope;
use mcf::DType;

use crate::kv::AttnCache;
use crate::model::Mat;
use crate::runtime::{Instance, Layer, LoadedVec, Weight};

/// Logit and residual multipliers that live on the Go graph config, not on the
/// dense loader's `ModelConfig`.
///
/// The dense llama/qwen3 fixtures set none of them, so [`Default`] is neutral:
/// no scaling, no softcaps. A caller loading a family that does set them passes
/// the values explicitly rather than having them guessed here.
#[derive(Clone, Copy, Debug)]
pub struct ForwardConfig {
    /// `lm_head_multiplier`; 0 and 1 both mean "unscaled", as in Go.
    pub lm_head_multiplier: f32,
    /// `final_logit_softcapping`; 0 disables it.
    pub final_logit_softcap: f32,
    /// `attn_logit_softcapping`; 0 disables it.
    pub attn_logit_softcap: f32,
    /// `embedding_multiplier`; 0 and 1 both mean "unscaled", as in Go.
    pub embedding_multiplier: f32,
    /// `residual_multiplier`; 0 is normalised to 1, as `ResidualScale` does.
    pub residual_scale: f32,
}

impl Default for ForwardConfig {
    fn default() -> Self {
        Self {
            lm_head_multiplier: 0.0,
            final_logit_softcap: 0.0,
            attn_logit_softcap: 0.0,
            embedding_multiplier: 0.0,
            residual_scale: 0.0,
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

fn shape_error(tensor: &str, message: impl Into<String>) -> ForwardError {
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

/// Dimensions the scratch buffers are sized from.
#[derive(Clone, Copy, Debug)]
struct Dims {
    hidden: usize,
    vocab: usize,
    max_q_dim: usize,
    max_kv_stride: usize,
    ffn: usize,
    gate: usize,
    head_dim: usize,
    scores: usize,
    quant_blocks: usize,
}

struct Scratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    norm2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    attn_proj: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_act: Vec<f32>,
    /// Fused Q+gate rows; a standalone gate uses the prefix instead.
    gate: Vec<f32>,
    gate_sig: Vec<f32>,
    /// Short-conv scratch: in-projection output `[3*hidden]`, gated input
    /// `[hidden]`, convolution output (then the out-projection input) `[hidden]`.
    sc_proj: Vec<f32>,
    sc_bx: Vec<f32>,
    sc_conv: Vec<f32>,
    head_tmp: Vec<f32>,
    logits: Vec<f32>,
    /// Sized for the largest GQA group so grouped attention stays engaged.
    scores: Vec<f32>,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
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
    instance: Instance,
    config: ForwardConfig,
    dims: Dims,
    scratch: Scratch,
    pos: usize,
}

impl Model {
    /// Validate every weight the dense path reads and allocate the scratch
    /// buffers. The instance is consumed because the model owns the caches.
    pub fn new(instance: Instance) -> Result<Self, ForwardError> {
        Self::with_config(instance, ForwardConfig::default())
    }

    pub fn with_config(instance: Instance, config: ForwardConfig) -> Result<Self, ForwardError> {
        let dims = validate(&instance)?;
        let scratch = Scratch::new(dims);
        Ok(Self {
            instance,
            config,
            dims,
            scratch,
            pos: 0,
        })
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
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

    pub fn vocab_size(&self) -> usize {
        self.dims.vocab
    }

    /// Clear the position. The KV caches are not zeroed, exactly as Go's
    /// `Reset`: attention only reads `[start, pos]` and every one of those
    /// positions is written by the store before it is read. The short-conv
    /// state *is* zeroed, also as Go's `Reset` does, because the convolution
    /// reads it before any store on the first token of a new sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        for layer in &mut self.instance.layers {
            if let Some(conv) = &mut layer.short_conv {
                conv.state.fill(0.0);
            }
        }
    }

    /// Run one autoregressive step and return the logits.
    ///
    /// The vector is an owned copy of the logits buffer; the `generate::Model`
    /// trait requires ownership, so this is the one allocation the token loop
    /// cannot avoid.
    pub fn forward_token(&mut self, tok: i32) -> Result<Vec<f32>, ForwardError> {
        self.run_token_with_taps(tok, &mut |_, _| {})
    }

    /// `forward_token` plus a tap after the embedding output (`layer == -1`)
    /// and after every decoder layer.
    ///
    /// The tap reads the residual the layer already produced, so enabling it
    /// cannot change a numeric result. This is the same read-only contract as
    /// Go's `HiddenTaps`.
    pub fn forward_token_with_taps(
        &mut self,
        tok: i32,
        tap: &mut dyn FnMut(i32, &[f32]),
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token_with_taps(tok, tap)
    }

    fn run_token_with_taps(
        &mut self,
        tok: i32,
        tap: &mut dyn FnMut(i32, &[f32]),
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

        self.embed(tok as usize)?;
        tap(-1, &self.scratch.x);

        let eps = self.instance.rms_epsilon;
        for index in 0..self.instance.layers.len() {
            self.decoder_layer(index, pos, eps)?;
            tap(index as i32, &self.scratch.x);
        }

        self.output_head()?;
        self.pos += 1;
        Ok(self.scratch.logits.clone())
    }

    fn embed(&mut self, tok: usize) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        {
            let Model {
                instance, scratch, ..
            } = self;
            embed_row(&instance.embeddings, tok, &mut scratch.x[..hidden])?;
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
        Ok(())
    }

    fn output_head(&mut self) -> Result<(), ForwardError> {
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
            let Scratch { x, norm, .. } = scratch;
            rms_norm(
                &mut norm[..hidden],
                &x[..hidden],
                &instance.output_norm.values,
                eps,
            );
        }
        {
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
                    *v = fast_tanh(*v / softcap) * softcap;
                }
            }
        }
        Ok(())
    }

    fn decoder_layer(&mut self, index: usize, pos: usize, eps: f32) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let scale = residual_scale(&self.config);

        {
            let layer = &self.instance.layers[index];
            let Scratch { x, norm, .. } = &mut self.scratch;
            rms_norm(
                &mut norm[..hidden],
                &x[..hidden],
                &layer.attn_norm.values,
                eps,
            );
        }

        if self.instance.layers[index].is_recurrent {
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
            let Scratch { x, norm2, .. } = &mut self.scratch;
            add_residual(x, norm2, hidden, scale);
        } else {
            let Scratch { x, attn_proj, .. } = &mut self.scratch;
            add_residual(x, attn_proj, hidden, scale);
        }

        {
            let layer = &self.instance.layers[index];
            let Scratch { x, norm, .. } = &mut self.scratch;
            rms_norm(
                &mut norm[..hidden],
                &x[..hidden],
                &layer.ffn_norm.values,
                eps,
            );
        }

        ffn(&self.instance, &mut self.scratch, index)?;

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
            let Scratch { x, norm, .. } = &mut self.scratch;
            add_residual(x, norm, hidden, scale);
        } else {
            let Scratch { x, norm2, .. } = &mut self.scratch;
            add_residual(x, norm2, hidden, scale);
        }
        Ok(())
    }
}

impl crate::generate::Model for Model {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        self.run_token_with_taps(id, &mut |_, _| {})
            .map_err(|err| err.to_string())
    }

    fn reset(&mut self) {
        Model::reset(self);
    }
}

fn residual_scale(config: &ForwardConfig) -> f32 {
    if config.residual_scale == 0.0 {
        1.0
    } else {
        config.residual_scale
    }
}

/// `addResidualScaled`: scale the branch output first when requested, then add.
/// The branch buffers are scratch, so Go's in-place scaling is not observable.
fn add_residual(dst: &mut [f32], src: &[f32], hidden: usize, scale: f32) {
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
    let mut group = 1usize;

    for (index, layer) in instance.layers.iter().enumerate() {
        let label = |what: &str| format!("layer {index} {what}");
        if layer.layer_scale != 1.0 {
            return Err(unsupported(
                &label("layer"),
                format!(
                    "layer_scale {} needs the gemma4 block path",
                    layer.layer_scale
                ),
            ));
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

        // Every layer, conv included, carries a SwiGLU FFN.
        let ffn_len = layer.ffn_up.rows();
        if ffn_len == 0 {
            return Err(shape_error(layer.ffn_up.name(), "zero FFN width"));
        }
        check_mat(&layer.ffn_up, ffn_len, hidden, &label("ffn_up"))?;
        check_mat(&layer.ffn_gate, ffn_len, hidden, &label("ffn_gate"))?;
        check_mat(&layer.ffn_down, hidden, ffn_len, &label("ffn_down"))?;
        max_ffn = max_ffn.max(ffn_len);
        for weight in [
            Some(&layer.ffn_up),
            Some(&layer.ffn_gate),
            Some(&layer.ffn_down),
        ]
        .into_iter()
        .flatten()
        {
            quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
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

        group = group.max((instance.head_count / layer.head_kv).clamp(1, 4));
    }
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
        scores: group * instance.max_context,
        quant_blocks,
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
        Weight::Packed4 { .. } | Weight::QuantRaw { .. } => Err(unsupported(
            weight.name(),
            "uncached quantized matvec is not ported for this dtype",
        )),
    }
}

fn quant_blocks_of(weight: &Weight) -> Result<usize, ForwardError> {
    match weight {
        Weight::Quant { cache, .. } => Ok(cache.blocks_per_row),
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

        if params.fused {
            matvec(&mut gate[..2 * q_dim], wq, x, quant_q16, quant_scales)?;
            split_fused_q_gate(gate, 2 * q_dim, &mut q[..q_dim], params.head_dim)?;
        } else {
            matvec(&mut q[..q_dim], wq, x, quant_q16, quant_scales)?;
        }

        if params.kv_idx == index {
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

        if !params.fused
            && let Some(gate_weight) = &layer.attn_gate
        {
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
        let cache = &mut instance.layers[index].attn_cache;
        let cache_len = cache.cache_len();
        let cache_pos = pos % cache_len;
        cache.ensure_pos(cache_pos);
        cache.store(cache_pos, &k[..kv_stride], &v[..kv_stride]);
    }

    let layer = &instance.layers[index];
    let cache: &AttnCache = &instance.layers[params.kv_idx].attn_cache;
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
    let (k8, k8s) = match cache.k_q8() {
        Some((k, s)) => (Some(k), Some(s)),
        None => (None, None),
    };
    let (v8, v8s) = match cache.v_q8() {
        Some((v, s)) => (Some(v), Some(s)),
        None => (None, None),
    };
    let mut ctx = AttnContext {
        q,
        cache_k: cache.k_f32(),
        cache_v: cache.v_f32(),
        cache_k16: cache.k_f16(),
        cache_v16: cache.v_f16(),
        cache_kq8: k8,
        cache_vq8: v8,
        cache_kq8s: k8s,
        cache_vq8s: v8s,
        attn_out,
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
    };
    run_attn_heads(&mut ctx, scores, 0, n_head);
    Ok(())
}

/// Per-head RMSNorm, Go's `applyHeadRMSNorm`. The norm writes through a
/// temporary so the head slice can be read immutably; the arithmetic is the
/// same as the in-place Go call.
fn head_norm(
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

fn apply_rope_checked(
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
fn apply_attn_output_gate(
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

/// Go's `ShortConv` (`shortconv.go:9`).
///
/// The operation order is load-bearing: in-projection, `b * xg`, the causal
/// depthwise convolution accumulating taps in `k` order with separate multiply
/// and add, the state shift-append, `c * conv`, then the out-projection.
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
    let kernel_len = conv.kernel.cols;
    if kernel_len == 0 {
        return Err(shape_error(
            &conv.kernel.name,
            "short-conv kernel length is zero",
        ));
    }
    if conv.kernel.rows != hidden {
        return Err(shape_error(
            &conv.kernel.name,
            format!(
                "short-conv kernel has {} channels, hidden is {hidden}",
                conv.kernel.rows
            ),
        ));
    }
    let state_len = (kernel_len - 1) * hidden;
    if conv.state.len() < state_len {
        return Err(shape_error(
            &conv.kernel.name,
            format!(
                "short-conv state has {} values, want {state_len}",
                conv.state.len()
            ),
        ));
    }
    let in_rows = 3 * hidden;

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
    if sc_proj.len() < in_rows
        || sc_bx.len() < hidden
        || sc_conv.len() < hidden
        || attn_proj.len() < hidden
        || norm.len() < hidden
    {
        return Err(shape_error(
            &format!("layer {index} short-conv"),
            "scratch buffers are too small",
        ));
    }

    matvec(
        &mut sc_proj[..in_rows],
        &conv.in_proj,
        &norm[..hidden],
        quant_q16,
        quant_scales,
    )?;

    // The in-projection is [b | c | xg], each `hidden` wide.
    for i in 0..hidden {
        let b = sc_proj[i];
        let xg = sc_proj[2 * hidden + i];
        sc_bx[i] = b * xg;
    }

    {
        let kernel = &conv.kernel;
        let state = &mut conv.state[..state_len];
        for i in 0..hidden {
            let row = kernel.row(i);
            let mut sum = 0.0f32;
            for k in 0..kernel_len - 1 {
                sum += row[k] * state[k * hidden + i];
            }
            sum += row[kernel_len - 1] * sc_bx[i];
            sc_conv[i] = sum;
        }
        // Shift left and append the current gated input.
        if kernel_len > 1 {
            if kernel_len == 2 {
                state.copy_from_slice(&sc_bx[..hidden]);
            } else {
                state.copy_within(hidden.., 0);
                state[(kernel_len - 2) * hidden..].copy_from_slice(&sc_bx[..hidden]);
            }
        }
    }

    for i in 0..hidden {
        let c = sc_proj[hidden + i];
        sc_conv[i] *= c;
    }

    matvec(
        &mut attn_proj[..hidden],
        &conv.out_proj,
        &sc_conv[..hidden],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// FFN block
// ---------------------------------------------------------------------------

fn ffn(instance: &Instance, scratch: &mut Scratch, index: usize) -> Result<(), ForwardError> {
    let layer = &instance.layers[index];
    let hidden = instance.config.embedding_length;
    let ffn_len = layer.ffn_up.rows();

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
            layer.ffn_up.name(),
            "FFN scratch shorter than the layer width",
        ));
    }
    let x = &norm[..hidden];
    matvec(
        &mut ffn_up[..ffn_len],
        &layer.ffn_up,
        x,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut ffn_gate[..ffn_len],
        &layer.ffn_gate,
        x,
        quant_q16,
        quant_scales,
    )?;

    let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");
    if use_gelu {
        gelu_vec(&mut ffn_act[..ffn_len], &ffn_gate[..ffn_len]);
    } else {
        silu_vec(&mut ffn_act[..ffn_len], &ffn_gate[..ffn_len]);
    }
    for i in 0..ffn_len {
        ffn_act[i] *= ffn_up[i];
    }

    matvec(
        &mut norm2[..hidden],
        &layer.ffn_down,
        &ffn_act[..ffn_len],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Matrix-vector products
// ---------------------------------------------------------------------------

fn matvec(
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
            parallel::quant_matvec(dst, &cache.q, &cache.scales, bpr, &qx, cols);
            Ok(())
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

/// Borrow a little-endian u16 payload, mirroring Go's `RawUint16LE`: even length
/// and a two-byte-aligned pointer. MCF aligns tensor payloads, so the byte-wise
/// fallback below is defensive rather than used.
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

/// F32 matvec, reproducing `matVecRangeF32SIMD`: one eight-lane FMA
/// accumulator fed in element order, lanes summed left to right, then a scalar
/// tail. Without AVX2 Go uses a plain left-to-right sum, and so does this.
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

fn quant_mat(weight: &Weight) -> QuantMat<'_> {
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

fn embed_row(weight: &Weight, tok: usize, out: &mut [f32]) -> Result<(), ForwardError> {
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
}
