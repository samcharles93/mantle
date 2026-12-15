//! DSpark speculative decoding.
//!
//! The draft decoder is an ordinary Qwen3 stack loaded from the draft MCF with
//! the paired target's embedding and LM head. Only three things are DSpark's
//! own: projecting the target's hidden taps into the draft KV cache, the
//! non-causal draft block, and the Markov/confidence heads applied to it.
//!
//! A draft cache row exists per target position. `DSparkDraft::position` counts
//! injected positions; a draft block runs at that position and leaves it
//! unchanged. Verification rolls both position counters back to the accepted
//! prefix; the next store at a rejected position replaces its cache row.

use std::path::Path;

use serde::Deserialize;

use mantle_ops::norm::rms_norm;

use crate::forward::{self, ForwardError, Model as ForwardModel};
use crate::generate::{
    Model as GenerateModel, SpeculateNext, SpeculateOracle, SpeculativeDraft, Speculator,
    accept_block,
};
use crate::loader::{self, LoadError, LoadOptions};
use crate::model::{ModelError, ModelFile};
use crate::prefill;
use crate::runtime::{HiddenTaps, Instance, LoadedVec, Weight};

/// `model.DSparkMaxBlockSize`: the small-batch kernels take at most 16 rows.
pub const DSPARK_MAX_BLOCK_SIZE: usize = 16;

/// Why DSpark could not be loaded or driven. Every shape error names a tensor.
#[derive(Debug)]
pub enum DSparkError {
    Config(String),
    Load(LoadError),
    Model(ModelError),
    Mcf(mcf::McfError),
    Forward(ForwardError),
    Shape { tensor: String, message: String },
    State(String),
}

impl std::fmt::Display for DSparkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(message) => write!(f, "{message}"),
            Self::Load(err) => write!(f, "{err}"),
            Self::Model(err) => write!(f, "{err}"),
            Self::Mcf(err) => write!(f, "{err}"),
            Self::Forward(err) => write!(f, "{err}"),
            Self::Shape { tensor, message } => write!(f, "{tensor}: {message}"),
            Self::State(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for DSparkError {}

impl From<LoadError> for DSparkError {
    fn from(err: LoadError) -> Self {
        Self::Load(err)
    }
}

impl From<ModelError> for DSparkError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<ForwardError> for DSparkError {
    fn from(err: ForwardError) -> Self {
        Self::Forward(err)
    }
}

impl From<mcf::McfError> for DSparkError {
    fn from(err: mcf::McfError) -> Self {
        Self::Mcf(err)
    }
}

fn config_error(message: impl Into<String>) -> DSparkError {
    DSparkError::Config(format!("dspark config: {}", message.into()))
}

fn shape_error(tensor: &str, message: impl Into<String>) -> DSparkError {
    DSparkError::Shape {
        tensor: tensor.to_string(),
        message: message.into(),
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct DSparkRopeParameters {
    #[serde(default)]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: String,
}

/// The shape of a DSpark draft checkpoint, read from its `config.json`
/// (`model.DSparkConfig`). These are training-time properties of the weights;
/// whether to speculate and how far is decided by the caller.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct DSparkConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub hidden_size: i64,
    #[serde(default)]
    pub intermediate_size: i64,
    #[serde(default)]
    pub num_hidden_layers: i64,
    #[serde(default)]
    pub num_attention_heads: i64,
    #[serde(default)]
    pub num_key_value_heads: i64,
    #[serde(default)]
    pub head_dim: i64,
    #[serde(default)]
    pub vocab_size: i64,
    #[serde(default)]
    pub draft_vocab_size: i64,
    #[serde(default)]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub block_size: i64,
    #[serde(default)]
    pub mask_token_id: i64,
    #[serde(default)]
    pub target_layer_ids: Vec<i64>,
    #[serde(default)]
    pub num_target_layers: i64,
    #[serde(default)]
    pub markov_rank: i64,
    #[serde(default)]
    pub markov_head_type: String,
    #[serde(default)]
    pub projector_type: String,
    #[serde(default)]
    pub enable_confidence_head: bool,
    #[serde(default)]
    pub hidden_act: String,
    #[serde(default)]
    pub rope_parameters: DSparkRopeParameters,
    #[serde(default)]
    pub sample_from_anchor: Option<bool>,
}

/// Decode and validate the one supported DSpark config variant.
pub fn parse_dspark_config(raw: &[u8]) -> Result<DSparkConfig, DSparkError> {
    let mut c: DSparkConfig =
        serde_json::from_slice(raw).map_err(|err| config_error(format!("decode: {err}")))?;
    if !c.architectures.iter().any(|a| a == "Qwen3DSparkModel") {
        return Err(config_error(format!(
            "architectures {:?} is not Qwen3DSparkModel",
            c.architectures
        )));
    }
    if c.hidden_size <= 0
        || c.intermediate_size <= 0
        || c.num_hidden_layers <= 0
        || c.num_attention_heads <= 0
        || c.num_key_value_heads <= 0
        || c.head_dim <= 0
        || c.vocab_size <= 0
        || c.markov_rank <= 0
    {
        return Err(config_error("non-positive model dimension"));
    }
    if c.num_attention_heads % c.num_key_value_heads != 0 {
        return Err(config_error(format!(
            "{} heads not divisible by {} kv heads",
            c.num_attention_heads, c.num_key_value_heads
        )));
    }
    if c.head_dim % 2 != 0 {
        return Err(config_error(format!("odd head_dim {}", c.head_dim)));
    }
    if c.block_size <= 0 || c.block_size as usize > DSPARK_MAX_BLOCK_SIZE {
        return Err(config_error(format!(
            "block_size {} outside [1,{}]",
            c.block_size, DSPARK_MAX_BLOCK_SIZE
        )));
    }
    if c.mask_token_id < 0 || c.mask_token_id >= c.vocab_size {
        return Err(config_error(format!(
            "mask_token_id {} outside vocab",
            c.mask_token_id
        )));
    }
    if c.target_layer_ids.is_empty() {
        return Err(config_error("no target_layer_ids"));
    }
    if c.draft_vocab_size != 0 && c.draft_vocab_size != c.vocab_size {
        return Err(config_error("reduced draft vocabulary is not supported"));
    }
    if !c.markov_head_type.is_empty() && c.markov_head_type != "vanilla" {
        return Err(config_error(format!(
            "markov_head_type {:?} is not supported",
            c.markov_head_type
        )));
    }
    if !c.projector_type.is_empty() && c.projector_type != "dspark" {
        return Err(config_error(format!(
            "projector_type {:?} is not supported",
            c.projector_type
        )));
    }
    if !c.hidden_act.is_empty() && c.hidden_act != "silu" {
        return Err(config_error(format!(
            "hidden_act {:?} is not supported",
            c.hidden_act
        )));
    }
    if !c.rope_parameters.rope_type.is_empty() && c.rope_parameters.rope_type != "default" {
        return Err(config_error(format!(
            "rope_type {:?} is not supported",
            c.rope_parameters.rope_type
        )));
    }
    if c.sample_from_anchor == Some(false) {
        return Err(config_error("bonus-anchor drafting is not supported"));
    }
    for pair in c.target_layer_ids.windows(2) {
        if pair[1] <= pair[0] {
            return Err(config_error(format!(
                "target_layer_ids {:?} must be strictly increasing",
                c.target_layer_ids
            )));
        }
    }
    if c.rms_norm_eps <= 0.0 {
        c.rms_norm_eps = 1e-6;
    }
    if c.rope_parameters.rope_theta <= 0.0 {
        c.rope_parameters.rope_theta = 10_000.0;
    }
    Ok(c)
}

/// One speculative round, recorded for parity fixtures.
#[derive(Clone, Debug, Default)]
pub struct RoundTrace {
    pub anchor: i32,
    /// Every token the draft proposed, anchor excluded.
    pub drafted: Vec<i32>,
    /// The accepted block, always starting with the anchor.
    pub accepted: Vec<i32>,
    /// Raw `f32` bits of each target row handed to the acceptance rule.
    pub row_logits: Vec<Vec<u32>>,
    /// Raw `f32` bits of the target distribution for the next position.
    pub next_logits: Vec<u32>,
    /// Raw bits of every tap row of the verification forward, slot-major.
    pub taps: Option<Vec<u32>>,
}

/// The draft decoder plus the DSpark-only heads. It does not own the target; a
/// [`DSparkModel`] pairs the two.
pub struct DSparkDraft {
    config: DSparkConfig,
    decoder: ForwardModel,
    fc: Weight,
    hidden_norm: LoadedVec,
    markov_w1: Weight,
    markov_w2: Weight,
    conf_w: Vec<f32>,
    conf_b: f32,

    feat: Vec<f32>,
    keys: Vec<f32>,
    vals: Vec<f32>,
    embd: Vec<f32>,
    bias: Vec<f32>,
    markov: Vec<f32>,
    norm_tmp: Vec<f32>,
    head_tmp: Vec<f32>,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
}

impl DSparkDraft {
    pub fn config(&self) -> &DSparkConfig {
        &self.config
    }

    pub fn decoder(&self) -> &ForwardModel {
        &self.decoder
    }

    /// Number of target positions injected so far.
    pub fn position(&self) -> usize {
        self.decoder.position()
    }

    /// Discard injected positions at and after `pos`. Only the counter moves:
    /// later stores replace the rows.
    pub fn truncate(&mut self, pos: usize) {
        let current = self.decoder.position();
        self.decoder.set_position(pos.min(current));
    }

    fn hidden(&self) -> usize {
        self.config.hidden_size as usize
    }

    fn vocab(&self) -> usize {
        self.config.vocab_size as usize
    }

    fn rank(&self) -> usize {
        self.config.markov_rank as usize
    }

    fn tap_count(&self) -> usize {
        self.config.target_layer_ids.len()
    }

    /// Project the first `rows` rows of the target's latest capture into the
    /// draft cache as positions `[pos, pos+rows)`. `pos` must equal
    /// [`Self::position`], so the cache always extends contiguously.
    pub fn inject(
        &mut self,
        taps: &HiddenTaps,
        pos: usize,
        rows: usize,
    ) -> Result<(), DSparkError> {
        let h = self.hidden();
        let n_taps = self.tap_count();
        if pos != self.position() {
            return Err(DSparkError::State(format!(
                "dspark: inject at {pos}, cache holds {} positions",
                self.position()
            )));
        }
        if rows == 0 || rows > taps.rows() {
            return Err(DSparkError::State(format!(
                "dspark: inject {rows} rows, target captured {}",
                taps.rows()
            )));
        }
        if pos + rows > self.decoder.max_context() {
            return Err(DSparkError::State(format!(
                "dspark: inject {rows} rows at {pos} exceeds context {}",
                self.decoder.max_context()
            )));
        }
        if taps.hidden() != h {
            return Err(shape_error(
                "hidden_tap",
                format!("tap width {} != draft hidden {h}", taps.hidden()),
            ));
        }
        if n_taps == 0 {
            return Err(config_error("no target_layer_ids"));
        }
        let capacity = taps.capacity();
        if capacity == 0 || taps.layers().len() != n_taps {
            return Err(shape_error(
                "hidden_tap",
                "target capture does not hold one slot per target layer",
            ));
        }
        let feature_width = n_taps * h;
        if self.feat.len() < DSPARK_MAX_BLOCK_SIZE * feature_width {
            return Err(shape_error("fc.weight", "feature scratch too small"));
        }

        let mut start = 0usize;
        while start < rows {
            let n = (rows - start).min(DSPARK_MAX_BLOCK_SIZE);
            for r in 0..n {
                for slot in 0..n_taps {
                    let src_base = (slot * capacity + start + r) * h;
                    let dst_base = (r * n_taps + slot) * h;
                    let src = taps
                        .host()
                        .get(src_base..src_base + h)
                        .ok_or_else(|| shape_error("hidden_tap", "capture row out of range"))?;
                    self.feat[dst_base..dst_base + h].copy_from_slice(src);
                }
            }
            let mut fused = vec![0.0f32; n * h];
            prefill::project_rows(
                &mut fused,
                &self.fc,
                &self.feat[..n * feature_width],
                n,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
            for r in 0..n {
                let src = &fused[r * h..(r + 1) * h];
                rms_norm(
                    &mut self.norm_tmp,
                    src,
                    &self.hidden_norm.values,
                    self.decoder.instance.rms_epsilon,
                );
                fused[r * h..(r + 1) * h].copy_from_slice(&self.norm_tmp);
            }
            for index in 0..self.decoder.instance.layers.len() {
                self.inject_layer(index, &fused, n, pos + start)?;
            }
            start += n;
        }
        self.decoder.set_position(pos + rows);
        Ok(())
    }

    /// Write K/V for `n` fused feature rows at `pos..`: the layer's own K/V
    /// projections, `k_norm` and RoPE, with no input norm and no V norm.
    fn inject_layer(
        &mut self,
        index: usize,
        fused: &[f32],
        n: usize,
        pos: usize,
    ) -> Result<(), DSparkError> {
        let eps = self.decoder.instance.rms_epsilon;
        let h = self.hidden();
        let (head_dim, head_kv, apply_rope, inv_freq, rope_scale) = {
            let instance = &self.decoder.instance;
            let layer = &instance.layers[index];
            let (inv_freq, rope_scale) = layer.rope(instance);
            (
                layer.head_dim,
                layer.head_kv,
                !layer.no_rope
                    && (!instance.rope_local_only || layer.attn_type != "full_attention"),
                inv_freq.to_vec(),
                rope_scale,
            )
        };
        let stride = head_kv * head_dim;
        if self.keys.len() < n * stride || self.vals.len() < n * stride {
            return Err(shape_error(
                &format!("layer {index} k_proj/v_proj"),
                "injection scratch too small",
            ));
        }
        {
            let layer = &self.decoder.instance.layers[index];
            let wk = layer
                .wk
                .as_ref()
                .ok_or_else(|| shape_error(&format!("layer {index} k_proj"), "missing weight"))?;
            let wv = layer
                .wv
                .as_ref()
                .ok_or_else(|| shape_error(&format!("layer {index} v_proj"), "missing weight"))?;
            if wk.cols() != h || wv.cols() != h {
                return Err(shape_error(
                    wk.name(),
                    format!("projection input {} is not draft hidden {h}", wk.cols()),
                ));
            }
            prefill::project_rows(
                &mut self.keys[..n * stride],
                wk,
                fused,
                n,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
            prefill::project_rows(
                &mut self.vals[..n * stride],
                wv,
                fused,
                n,
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
        }

        let cache_len = self.decoder.instance.layers[index].attn_cache.cache_len();
        if cache_len == 0 {
            return Err(shape_error(
                &format!("layer {index} attn_cache"),
                "draft layer has no KV cache",
            ));
        }
        for r in 0..n {
            let key_start = r * stride;
            let val_start = r * stride;
            if let Some(norm) = &self.decoder.instance.layers[index].attn_k_norm {
                forward::head_norm(
                    &mut self.keys[key_start..key_start + stride],
                    norm,
                    head_dim,
                    head_kv,
                    eps,
                    &mut self.head_tmp,
                )?;
            }
            if apply_rope && !inv_freq.is_empty() {
                forward::apply_rope_checked(
                    &mut self.keys[key_start..key_start + stride],
                    head_kv,
                    head_dim,
                    pos + r,
                    &inv_freq,
                    rope_scale,
                )?;
            }
            let cache_pos = (pos + r) % cache_len;
            let cache = &mut self.decoder.instance.layers[index].attn_cache;
            cache.ensure_pos(cache_pos);
            cache.store(
                cache_pos,
                &self.keys[key_start..key_start + stride],
                &self.vals[val_start..val_start + stride],
            );
        }
        Ok(())
    }

    /// Greedy draft of `n` tokens after `anchor`, plus the confidence head's
    /// acceptance probabilities when the checkpoint has one.
    pub fn draft_block(
        &mut self,
        anchor: i32,
        n: usize,
    ) -> Result<(Vec<i32>, Vec<f32>), DSparkError> {
        let block_size = self.config.block_size as usize;
        if n < 2 || n > block_size {
            return Err(DSparkError::State(format!(
                "dspark: draft length {n} outside [2,{block_size}]"
            )));
        }
        if anchor < 0 || anchor as usize >= self.vocab() {
            return Err(DSparkError::State(format!(
                "dspark: anchor token {anchor} outside vocab"
            )));
        }
        let mut block = vec![self.config.mask_token_id as i32; n];
        block[0] = anchor;
        let rows = prefill::block_non_causal(&mut self.decoder, &block)?;

        let h = self.hidden();
        let vocab = self.vocab();
        let rank = self.rank();
        let eps = self.decoder.instance.rms_epsilon;
        let has_conf = self.config.enable_confidence_head;
        let mut conf_in = vec![0.0f32; n];
        if has_conf {
            let output_norm = self.decoder.instance.head_input.norm().ok_or_else(|| {
                DSparkError::Forward(crate::forward::shape_error(
                    "output head",
                    crate::forward::STREAMS_REFUSED,
                ))
            })?;
            for (i, (_, hidden)) in rows.iter().enumerate() {
                rms_norm(&mut self.embd[..h], &hidden[..h], &output_norm.values, eps);
                conf_in[i] = dot(&self.conf_w[..h], &self.embd[..h]) + self.conf_b;
            }
        }

        let mut tokens = vec![0i32; n];
        let mut conf = if has_conf {
            vec![0.0f32; n]
        } else {
            Vec::new()
        };
        let mut previous = anchor;
        for i in 0..n {
            forward::embed_row(&self.markov_w1, previous as usize, &mut self.markov[..rank])?;
            forward::matvec(
                &mut self.bias[..vocab],
                &self.markov_w2,
                &self.markov[..rank],
                &mut self.quant_q16,
                &mut self.quant_scales,
            )?;
            let mut column = rows[i].0.clone();
            if column.len() != vocab {
                return Err(shape_error(
                    "draft logits",
                    format!("row has {} logits, want {vocab}", column.len()),
                ));
            }
            for (value, bias) in column.iter_mut().zip(&self.bias[..vocab]) {
                *value += *bias;
            }
            tokens[i] = argmax(&column) as i32;
            if has_conf {
                let z = conf_in[i]
                    + dot(
                        &self.conf_w[h..h + self.rank()],
                        &self.markov[..self.rank()],
                    );
                conf[i] = (1.0 / (1.0 + (-(z as f64)).exp())) as f32;
            }
            previous = tokens[i];
        }
        Ok((tokens, conf))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

/// Index of the maximum, keeping the earlier index on ties.
/// The caller guarantees a non-empty slice.
fn argmax(x: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = x[0];
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// A paired target and DSpark draft. It is both a [`GenerateModel`] (the
/// speculative loop drives it) and a [`SpeculativeDraft`].
pub struct DSparkModel {
    target: ForwardModel,
    draft: DSparkDraft,
    speculator: Speculator,
    rounds: Option<Vec<RoundTrace>>,
    speculation_enabled: bool,
}

impl DSparkModel {
    /// Pair a loaded target with a loaded draft. This enables the target's
    /// hidden-tap capture on exactly the draft's `target_layer_ids`.
    pub fn new(
        mut target: ForwardModel,
        draft: DSparkDraft,
        speculator: Speculator,
    ) -> Result<Self, DSparkError> {
        let layers: Vec<i32> = draft
            .config
            .target_layer_ids
            .iter()
            .map(|&layer| layer as i32)
            .collect();
        let block_size = draft.config.block_size as usize;
        if speculator.tokens < 2 || speculator.tokens > block_size {
            return Err(DSparkError::Config(format!(
                "dspark draft length {} outside [2,{block_size}]",
                speculator.tokens
            )));
        }
        if !(0.0..=1.0).contains(&speculator.confidence) {
            return Err(DSparkError::Config(format!(
                "draft confidence {} outside [0,1]",
                speculator.confidence
            )));
        }
        let capacity = target.max_batch().max(1);
        target.set_hidden_tap_layers(&layers, capacity)?;
        if target.hidden_taps().layers() != layers.as_slice() {
            return Err(DSparkError::State(
                "dspark: target taps do not match target_layer_ids".to_string(),
            ));
        }
        Ok(Self {
            target,
            draft,
            speculator,
            rounds: None,
            speculation_enabled: true,
        })
    }

    pub fn target(&self) -> &ForwardModel {
        &self.target
    }

    pub fn draft(&self) -> &DSparkDraft {
        &self.draft
    }

    /// Record every speculative round, for parity fixtures.
    pub fn enable_round_trace(&mut self) {
        self.rounds = Some(Vec::new());
    }

    pub fn rounds(&self) -> &[RoundTrace] {
        self.rounds.as_deref().unwrap_or(&[])
    }

    /// Turn speculation off so the same model can run the plain loop, which is
    /// how the parity test measures greedy equality.
    pub fn set_speculation_enabled(&mut self, enabled: bool) {
        self.speculation_enabled = enabled;
    }

    fn inject_taps(&mut self, pos: usize, rows: usize) -> Result<(), DSparkError> {
        self.draft.inject(self.target.hidden_taps(), pos, rows)
    }
}

impl GenerateModel for DSparkModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        let pos = self.target.position();
        let logits = self
            .target
            .forward_token(id)
            .map_err(|err| err.to_string())?;
        if self.speculation_enabled {
            let rows = self.target.hidden_taps().rows();
            if rows > 0 {
                self.inject_taps(pos, rows).map_err(|err| err.to_string())?;
            }
        }
        Ok(logits)
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        // Evaluate the batch gate against the whole prompt before the first
        // chunk, and fall back to token-by-token for all of it.
        if ids.len() <= 1 || !self.target.can_batch(ids.len()) {
            let mut logits = Vec::new();
            for &tok in ids {
                logits = self.forward_token(tok)?;
            }
            return Ok(logits);
        }
        let mut logits = Vec::new();
        let max_batch = self.target.max_batch();
        let mut start = 0usize;
        while start < ids.len() {
            let end = (start + max_batch).min(ids.len());
            let pos = self.target.position();
            logits = self
                .target
                .prefill(&ids[start..end])
                .map_err(|err| err.to_string())?;
            if self.speculation_enabled {
                let rows = self.target.hidden_taps().rows();
                self.inject_taps(pos, rows).map_err(|err| err.to_string())?;
            }
            start = end;
        }
        Ok(logits)
    }

    fn reset(&mut self) {
        self.target.reset();
        self.draft.truncate(0);
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        if self.speculation_enabled {
            Some(self)
        } else {
            None
        }
    }
}

/// Speculative rounds that fit both caches: the verification batch needs
/// `n + 1` rows on the target, and the draft holds the `n` drafted positions
/// in its own cache, so the smaller of the two contexts bounds `n`.
fn draft_room(target_context: usize, draft_context: usize, pos: usize) -> usize {
    target_context
        .min(draft_context)
        .saturating_sub(pos)
        .saturating_sub(1)
}

impl SpeculativeDraft for DSparkModel {
    fn speculator(&self) -> Speculator {
        self.speculator
    }

    fn room(&self) -> usize {
        draft_room(
            self.target.max_context(),
            self.draft.decoder().max_context(),
            self.target.position(),
        )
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
        let block_size = self.draft.config.block_size as usize;
        if !(2..=block_size).contains(&n) {
            return Err(format!("dspark: draft length {n} outside [2,{block_size}]"));
        }
        if anchor < 0 || anchor as usize >= self.draft.vocab() {
            return Err(format!("dspark: anchor token {anchor} outside vocab"));
        }
        let room = self.room();
        if n > room {
            n = room;
        }
        if n < 2 {
            return Err(format!(
                "dspark: context has room for {} more position(s)",
                n + 1
            ));
        }
        let pos = self.target.position();
        if self.draft.position() != pos {
            return Err(format!(
                "dspark: draft holds {} positions, target {pos}",
                self.draft.position()
            ));
        }
        let (drafted, conf) = self
            .draft
            .draft_block(anchor, n)
            .map_err(|err| err.to_string())?;
        let mut batch = Vec::with_capacity(n + 1);
        batch.push(anchor);
        batch.extend_from_slice(&drafted);

        let rows = self.verify_rows(&batch)?;
        if rows.len() != n + 1 {
            return Err(format!(
                "dspark: verify returned {} rows, want {}",
                rows.len(),
                n + 1
            ));
        }

        let (k, next) = accept_block(&rows, &drafted, &conf, oracle);
        // The verification forward published all n+1 rows to both caches. Roll
        // both back to the accepted prefix.
        self.target.set_position(pos + k + 1);
        self.draft.truncate(pos + k + 1);

        if let Some(rounds) = &mut self.rounds {
            let taps = if rounds.len() < 2 && self.target.hidden_taps().rows() > 0 {
                Some(tap_bits(
                    self.target.hidden_taps(),
                    self.target.hidden_taps().rows(),
                ))
            } else {
                None
            };
            rounds.push(RoundTrace {
                anchor,
                drafted,
                accepted: batch[..k + 1].to_vec(),
                // Every row the oracle saw: through the rejected one, or all
                // drafted rows when none was rejected.
                row_logits: rows[..(k + 1).min(n)]
                    .iter()
                    .map(|row| row.iter().map(|value| value.to_bits()).collect())
                    .collect(),
                next_logits: rows[k].iter().map(|value| value.to_bits()).collect(),
                taps,
            });
        }
        Ok((batch[..k + 1].to_vec(), next))
    }
}

impl DSparkModel {
    /// Target logits for every row of `batch`, and the taps injected into the
    /// draft. Batched when the target supports it, token-by-token otherwise,
    /// draining taps per forward chunk.
    fn verify_rows(&mut self, batch: &[i32]) -> Result<Vec<Vec<f32>>, String> {
        if batch.len() > 1 && self.target.can_batch(batch.len()) {
            // A verification block is at most DSPARK_MAX_BLOCK_SIZE+1 tokens,
            // so this is normally one chunk. Chunk by the target's own batch
            // width anyway so taps drain per chunk.
            let mut rows = Vec::with_capacity(batch.len());
            let max_batch = self.target.max_batch();
            let mut start = 0usize;
            while start < batch.len() {
                let end = (start + max_batch).min(batch.len());
                let pos = self.target.position();
                let chunk = self
                    .target
                    .forward_tokens(&batch[start..end])
                    .map_err(|err| err.to_string())?;
                let tap_rows = self.target.hidden_taps().rows();
                self.inject_taps(pos, tap_rows)
                    .map_err(|err| err.to_string())?;
                rows.extend(chunk);
                start = end;
            }
            return Ok(rows);
        }
        let mut rows = Vec::with_capacity(batch.len());
        for &tok in batch {
            let pos = self.target.position();
            let logits = self
                .target
                .forward_token(tok)
                .map_err(|err| err.to_string())?;
            let tap_rows = self.target.hidden_taps().rows();
            if tap_rows > 0 {
                self.inject_taps(pos, tap_rows)
                    .map_err(|err| err.to_string())?;
            }
            rows.push(logits);
        }
        Ok(rows)
    }
}

fn tap_bits(taps: &HiddenTaps, rows: usize) -> Vec<u32> {
    let mut bits = Vec::with_capacity(taps.layers().len() * rows * taps.hidden());
    for slot in 0..taps.layers().len() {
        for row in 0..rows {
            if let Some(values) = taps.row(slot, row) {
                bits.extend(values.iter().map(|value| value.to_bits()));
            }
        }
    }
    bits
}

/// Load the decoder half of a draft against an already loaded target. The
/// target must have the draft's `target_layer_ids` as hidden taps; pairing
/// ([`DSparkModel::new`]) enables that.
pub fn load_draft(
    draft_model: &ModelFile,
    config_json: &[u8],
    config: &DSparkConfig,
    target: &Instance,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<DSparkDraft, DSparkError> {
    check_target(config, target)?;
    let decoder_instance =
        loader::load_dspark_draft_instance(draft_model, config_json, target, max_context, opts)?;
    if decoder_instance.config.rope_freq_base != config.rope_parameters.rope_theta {
        return Err(DSparkError::State(format!(
            "dspark: loaded rope base {}, config says {}",
            decoder_instance.config.rope_freq_base, config.rope_parameters.rope_theta
        )));
    }
    let hidden = config.hidden_size as usize;
    let vocab = config.vocab_size as usize;
    let rank = config.markov_rank as usize;
    let taps = config.target_layer_ids.len();

    let fc = loader::load_mat(draft_model, "fc.weight", false, opts)?;
    expect_shape(&fc, hidden, taps * hidden)?;
    let hidden_norm = loader::load_vec(draft_model, "hidden_norm.weight")?;
    expect_len(&hidden_norm, hidden)?;
    let markov_w1 = loader::load_mat(draft_model, "markov_head.markov_w1.weight", false, opts)?;
    expect_shape(&markov_w1, vocab, rank)?;
    let markov_w2 = loader::load_mat(draft_model, "markov_head.markov_w2.weight", false, opts)?;
    expect_shape(&markov_w2, vocab, rank)?;
    let mut conf_w = Vec::new();
    let mut conf_b = 0.0f32;
    if config.enable_confidence_head {
        let weight = loader::load_mat(draft_model, "confidence_head.proj.weight", false, opts)?;
        expect_shape(&weight, 1, hidden + rank)?;
        conf_w = vec![0.0f32; hidden + rank];
        forward::embed_row(&weight, 0, &mut conf_w)?;
        let bias = loader::load_vec(draft_model, "confidence_head.proj.bias")?;
        expect_len(&bias, 1)?;
        conf_b = bias.values[0];
    }

    let mut decoder = ForwardModel::new(decoder_instance)?;
    if let Some(reason) = prefill::block_non_causal_ineligible(&decoder, config.block_size as usize)
    {
        return Err(DSparkError::State(format!(
            "dspark: draft decoder cannot run batched blocks: {reason}"
        )));
    }
    // The draft never uses the capture itself.
    decoder.clear_hidden_taps();

    let rows = DSPARK_MAX_BLOCK_SIZE;
    let max_kv_stride = decoder.instance.max_kv_stride;
    let head_dim = decoder.instance.head_dim;
    let max_input = (taps * hidden).max(hidden).max(rank);
    let blocks = max_input.div_ceil(32);
    Ok(DSparkDraft {
        config: config.clone(),
        decoder,
        fc,
        hidden_norm,
        markov_w1,
        markov_w2,
        conf_w,
        conf_b,
        feat: vec![0.0; rows * taps * hidden],
        keys: vec![0.0; rows * max_kv_stride],
        vals: vec![0.0; rows * max_kv_stride],
        embd: vec![0.0; hidden],
        bias: vec![0.0; vocab],
        markov: vec![0.0; rank],
        norm_tmp: vec![0.0; hidden],
        head_tmp: vec![0.0; head_dim],
        quant_q16: vec![0; blocks * 32],
        quant_scales: vec![0.0; blocks.max(1)],
    })
}

fn expect_shape(weight: &Weight, rows: usize, cols: usize) -> Result<(), DSparkError> {
    if weight.rows() != rows || weight.cols() != cols {
        return Err(shape_error(
            weight.name(),
            format!(
                "shape [{} {}], want [{rows} {cols}]",
                weight.rows(),
                weight.cols()
            ),
        ));
    }
    Ok(())
}

fn expect_len(vector: &LoadedVec, want: usize) -> Result<(), DSparkError> {
    if vector.len() != want {
        return Err(shape_error(
            &vector.name,
            format!("length {}, want {want}", vector.len()),
        ));
    }
    Ok(())
}

/// Validate that the target model's dimensions and layer count match the draft.
fn check_target(config: &DSparkConfig, target: &Instance) -> Result<(), DSparkError> {
    let hidden = config.hidden_size as usize;
    let vocab = config.vocab_size as usize;
    if target.config.embedding_length != hidden {
        return Err(DSparkError::State(format!(
            "dspark: target hidden {} != draft hidden {hidden}",
            target.config.embedding_length
        )));
    }
    if target.embeddings.rows() != vocab || target.embeddings.cols() != hidden {
        return Err(DSparkError::State(format!(
            "dspark: target embeddings do not match draft vocab {vocab} x {hidden}"
        )));
    }
    if target.output.rows() != vocab || target.output.cols() != hidden {
        return Err(DSparkError::State(format!(
            "dspark: target LM head does not match draft vocab {vocab} x {hidden}"
        )));
    }
    if config.num_target_layers != 0 && config.num_target_layers as usize != target.layers.len() {
        return Err(DSparkError::State(format!(
            "dspark: draft trained for {} target layers, target has {}",
            config.num_target_layers,
            target.layers.len()
        )));
    }
    // Speculative verification rolls the target's KV cache back; a recurrent
    // or Mamba layer keeps state outside the cache that a rollback cannot
    // restore.
    for (index, layer) in target.layers.iter().enumerate() {
        if layer.is_recurrent
            || layer.delta_net.is_some()
            || layer.short_conv.is_some()
            || layer.mamba.is_some()
        {
            return Err(DSparkError::State(format!(
                "dspark: target layer {index} keeps state outside the KV cache; speculative rollback is unsupported"
            )));
        }
    }
    Ok(())
}

fn read_config_bytes(path: &Path) -> Result<Vec<u8>, DSparkError> {
    let file = mcf::File::map(path)?;
    let section = file
        .section(mcf::SectionType::HF_CONFIG_JSON)
        .ok_or_else(|| {
            DSparkError::Config(format!(
                "{}: missing hf config.json section",
                path.display()
            ))
        })?;
    Ok(file.section_data(section)?.to_vec())
}

fn finish_pair(
    target: ForwardModel,
    draft: DSparkDraft,
    config: &DSparkConfig,
    draft_tokens: usize,
    draft_confidence: f64,
) -> Result<DSparkModel, DSparkError> {
    let mut tokens = draft_tokens;
    if tokens == 0 {
        tokens = config.block_size as usize;
    }
    tokens = tokens.min(config.block_size as usize);
    if tokens < 2 {
        return Err(DSparkError::Config(format!(
            "dspark draft length {tokens} is below the minimum 2"
        )));
    }
    DSparkModel::new(
        target,
        draft,
        Speculator {
            tokens,
            confidence: draft_confidence,
        },
    )
}

/// Pair an already-loaded target with a draft MCF.
///
/// The draft decoder shares the target's embedding and LM head, and the target
/// gets hidden-tap capture on the draft's `target_layer_ids`. The target's
/// `max_context` is also the draft's context, so a caller that bounds the
/// target's context for a short run bounds the draft with it.
pub fn load_dspark_for_target(
    target: Instance,
    draft_path: impl AsRef<Path>,
    opts: &LoadOptions,
    draft_tokens: usize,
    draft_confidence: f64,
) -> Result<DSparkModel, DSparkError> {
    if !(0.0..=1.0).contains(&draft_confidence) {
        return Err(DSparkError::Config(format!(
            "draft confidence {draft_confidence} outside [0,1]"
        )));
    }
    let draft_path = draft_path.as_ref();
    let draft_config_json = read_config_bytes(draft_path)?;
    let config = parse_dspark_config(&draft_config_json)?;
    let draft_file = ModelFile::map(draft_path)?;
    let max_context = target.max_context;
    let draft = load_draft(
        &draft_file,
        &draft_config_json,
        &config,
        &target,
        max_context,
        opts,
    )?;
    let target = ForwardModel::new(target)?;
    finish_pair(target, draft, &config, draft_tokens, draft_confidence)
}

/// Load a target model and its DSpark draft from MCF paths.
///
/// `draft_tokens == 0` uses the draft config's `block_size`; a positive value
/// is clamped to it. `draft_confidence` must be in `[0,1]`.
pub fn load_dspark_model(
    target_path: impl AsRef<Path>,
    draft_path: impl AsRef<Path>,
    max_context: usize,
    opts: &LoadOptions,
    draft_tokens: usize,
    draft_confidence: f64,
) -> Result<DSparkModel, DSparkError> {
    let target_path = target_path.as_ref();
    let target_config = read_config_bytes(target_path)?;
    let target_file = ModelFile::map(target_path)?;
    let target_instance =
        loader::load_model_with_config(&target_file, &target_config, max_context, opts)?;
    load_dspark_for_target(
        target_instance,
        draft_path,
        opts,
        draft_tokens,
        draft_confidence,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;

    use mcf::DType;

    use crate::loader::load_model;
    use crate::model::Mat;
    use crate::runtime::{ConvKernel, MambaLayer};

    const TEST_CONFIG: &str = r#"{
      "architectures": ["Qwen3DSparkModel"],
      "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 5,
      "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
      "vocab_size": 130560, "draft_vocab_size": 130560, "rms_norm_eps": 1e-6,
      "block_size": 7, "mask_token_id": 75982, "target_layer_ids": [1, 10, 20, 30, 39],
      "num_target_layers": 42, "markov_rank": 256, "markov_head_type": "vanilla",
      "projector_type": "dspark", "enable_confidence_head": true, "hidden_act": "silu",
      "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"}
    }"#;

    fn replace(raw: &str, old: &str, new: &str) -> String {
        raw.replacen(old, new, 1)
    }

    #[test]
    fn parses_the_supported_variant() {
        let c = parse_dspark_config(TEST_CONFIG.as_bytes()).expect("parse");
        assert_eq!(c.block_size, 7);
        assert_eq!(c.mask_token_id, 75982);
        assert_eq!(c.markov_rank, 256);
        assert!(c.enable_confidence_head);
        assert_eq!(c.rope_parameters.rope_theta, 5e6);
        assert_eq!(c.target_layer_ids, vec![1, 10, 20, 30, 39]);
    }

    #[test]
    fn rejects_unsupported_variants() {
        let bad = [
            (
                "not dspark",
                r#"{"architectures":["LlamaForCausalLM"]}"#.to_string(),
            ),
            (
                "rnn markov",
                replace(TEST_CONFIG, r#""vanilla""#, r#""rnn""#),
            ),
            (
                "reduced vocab",
                replace(
                    TEST_CONFIG,
                    r#""draft_vocab_size": 130560"#,
                    r#""draft_vocab_size": 32000"#,
                ),
            ),
            (
                "unsorted taps",
                replace(TEST_CONFIG, "[1, 10, 20, 30, 39]", "[1, 20, 10, 30, 39]"),
            ),
            (
                "oversize block",
                replace(TEST_CONFIG, r#""block_size": 7"#, r#""block_size": 64"#),
            ),
            (
                "bonus anchor",
                replace(
                    TEST_CONFIG,
                    r#""hidden_act": "silu""#,
                    r#""hidden_act": "silu", "sample_from_anchor": false"#,
                ),
            ),
            (
                "odd head dim",
                replace(TEST_CONFIG, r#""head_dim": 128"#, r#""head_dim": 127"#),
            ),
        ];
        for (name, raw) in bad {
            assert!(
                parse_dspark_config(raw.as_bytes()).is_err(),
                "{name}: expected an error"
            );
        }
    }

    #[test]
    fn draft_room_is_bounded_by_the_smaller_context() {
        assert_eq!(draft_room(4096, 512, 0), 511);
        assert_eq!(draft_room(512, 4096, 100), 411);
        assert_eq!(draft_room(512, 512, 510), 1);
        assert_eq!(draft_room(512, 512, 511), 0);
        assert_eq!(draft_room(512, 512, 600), 0);
    }

    #[test]
    fn defaults_fill_missing_epsilon_and_theta() {
        let raw = TEST_CONFIG
            .replace(r#""rms_norm_eps": 1e-6, "#, "")
            .replace(
                r#""rope_parameters": {"rope_theta": 5000000, "rope_type": "default"}"#,
                r#""rope_parameters": {"rope_type": "default"}"#,
            );
        let c = parse_dspark_config(raw.as_bytes()).expect("parse");
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert_eq!(c.rope_parameters.rope_theta, 10_000.0);
    }

    fn tiny_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle")
            .join(name)
            .join("tiny-model")
            .join("tiny.mcf")
    }

    /// A draft config whose dimensions match `target`, with the target layer
    /// count left unchecked so the fixture's own depth does not decide the run.
    fn config_for(target: &Instance) -> DSparkConfig {
        let mut config = parse_dspark_config(TEST_CONFIG.as_bytes()).expect("parse");
        config.hidden_size = target.config.embedding_length as i64;
        config.vocab_size = target.config.vocab_size as i64;
        config.num_target_layers = 0;
        config
    }

    fn dense_weight(name: &str, rows: usize, cols: usize) -> Weight {
        Weight::Dense {
            name: name.to_string(),
            mat: Mat::from_owned_raw(rows, cols, DType::BF16, vec![0u8; rows * cols * 2])
                .expect("bf16 mat"),
        }
    }

    fn f32_vec(name: &str, len: usize) -> LoadedVec {
        LoadedVec {
            name: name.to_string(),
            dtype: DType::F32,
            values: vec![0.0; len],
        }
    }

    /// A Mamba block sized for a `hidden`-wide target. Only the presence of the
    /// block matters to `check_target`, never its weights.
    fn mamba_block(hidden: usize) -> MambaLayer {
        let head_dim = 8;
        let d_state = 4;
        MambaLayer {
            in_proj: dense_weight("mamba_in", 2 * hidden, hidden),
            out_proj: dense_weight("mamba_out", hidden, hidden),
            conv: ConvKernel {
                name: "mamba_conv".into(),
                dtype: DType::F32,
                rows: hidden,
                cols: 4,
                data: vec![0.0; hidden * 4],
            },
            conv_bias: None,
            a_log: f32_vec("mamba_a_log", 2),
            d: f32_vec("mamba_d", 2),
            dt_bias: f32_vec("mamba_dt_bias", 2),
            norm: None,
            inner: hidden,
            head_count: 1,
            head_dim,
            d_state,
            groups: 1,
            group_size: 1,
            conv_kernel: 4,
            conv_channels: hidden,
            conv_state: vec![0.0; 3 * hidden],
            ssm_state: vec![0.0; head_dim * d_state],
        }
    }

    #[test]
    fn rejects_a_target_that_keeps_state_outside_the_kv_cache() {
        let opts = LoadOptions::default();
        let recurrent = load_model(tiny_path("lfm2_moe"), 64, &opts).expect("load lfm2 tiny");
        let config = config_for(&recurrent);
        let err = check_target(&config, &recurrent).expect_err("recurrent target is rejected");
        assert!(
            err.to_string().contains("state outside the KV cache"),
            "{err}"
        );

        // A Falcon-H1 hybrid Mamba block loads with is_recurrent false, so the
        // block itself has to be named for the target to be refused.
        let mut target =
            load_model(tiny_path("minicpm5_moe"), 64, &opts).expect("load minicpm5 tiny");
        let config = config_for(&target);
        check_target(&config, &target).expect("attention-only target is accepted");
        let hidden = target.config.embedding_length;
        target.layers[0].mamba = Some(mamba_block(hidden));
        let err = check_target(&config, &target).expect_err("mamba target is rejected");
        assert!(
            err.to_string().contains("state outside the KV cache"),
            "{err}"
        );
    }
}
