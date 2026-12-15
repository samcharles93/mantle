//! RoPE inverse frequencies, scaling modes and the load-time cos/sin tables.
//!
//! Frequencies and tables are built in `f64` with `std` transcendentals and
//! narrowed to `f32` per entry. The operation order is fixed: the tables are
//! pinned bit for bit by the self-baseline, so reordering moves its hashes.

use std::f64::consts::PI;

use crate::arch::{HFConfig, RopeParams};
use crate::error::ModelError;

/// A resolved rotary scaling profile.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RopeScaling {
    /// `"linear"`, `"llama3"` or `"yarn"`.
    pub type_field: String,
    pub factor: f64,
    pub orig_max_ctx: i64,
    pub low_factor: f64,
    pub high_factor: f64,
    pub attention_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
    pub truncate: bool,
    pub has_truncate: bool,
}

/// Dimensions to rotate out of `head_dim`.
pub fn rotary_dim_for_config(cfg: &HFConfig) -> i64 {
    let mut head_dim = cfg.head_dim;
    if head_dim <= 0 && cfg.hidden_size > 0 && cfg.num_attention_heads > 0 {
        head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }
    if head_dim <= 0 {
        return 0;
    }
    let mut factor = 1.0;
    if let Some(params) = &cfg.rope_parameters
        && params.partial_rotary_factor > 0.0
    {
        factor = params.partial_rotary_factor;
    } else if let Some(scaling) = &cfg.rope_scaling
        && scaling.partial_rotary_factor > 0.0
    {
        factor = scaling.partial_rotary_factor;
    }

    let mut rotary_dim = (head_dim as f64 * factor) as i64;
    if rotary_dim <= 0 || rotary_dim > head_dim {
        rotary_dim = head_dim;
    }
    if rotary_dim % 2 != 0 {
        rotary_dim -= 1;
    }
    if rotary_dim <= 0 {
        return head_dim;
    }
    rotary_dim
}

/// Resolves `rope_scaling`/`rope_parameters` into a scaling profile.
///
/// Fails on a declared scaling this runtime does not implement, so a model
/// trained for long context never loads with unscaled frequencies.
pub fn rope_scaling_for_config(cfg: &HFConfig) -> Result<Option<RopeScaling>, ModelError> {
    reject_llama4_scaling_beta(cfg)?;
    if let Some(scaling) = &cfg.rope_scaling {
        let resolved = rope_scaling_from_values(
            cfg.max_position_embeddings,
            &scaling.rope_type,
            &scaling.type_field,
            scaling.factor,
            scaling.original_max_position_embeddings,
            scaling.low_freq_factor,
            scaling.high_freq_factor,
            scaling.attention_factor,
            scaling.beta_fast,
            scaling.beta_slow,
            scaling.mscale,
            scaling.mscale_all_dim,
            scaling.truncate,
        )?;
        if resolved.is_some() {
            return Ok(resolved);
        }
    }

    let Some(params) = cfg.rope_parameters.as_ref() else {
        return Ok(None);
    };
    rope_scaling_from_values(
        cfg.max_position_embeddings,
        &params.rope_type,
        &params.type_field,
        params.factor,
        params.original_max_position_embeddings,
        params.low_freq_factor,
        params.high_freq_factor,
        params.attention_factor,
        params.beta_fast,
        params.beta_slow,
        params.mscale,
        params.mscale_all_dim,
        params.truncate,
    )
}

/// Rejects a non-zero `llama_4_scaling_beta` in any RoPE profile.
///
/// The beta multiplies queries by `1 + beta * ln(1 + floor(pos / original_max))`.
/// No attention path applies that position-dependent query scale, so a model
/// that sets it would score keys wrongly past `original_max_position_embeddings`.
fn reject_llama4_scaling_beta(cfg: &HFConfig) -> Result<(), ModelError> {
    let legacy = cfg.rope_scaling.iter().map(|s| s.llama_4_scaling_beta);
    let flat = cfg.rope_parameters.iter().map(|p| p.llama_4_scaling_beta);
    let by_type = cfg
        .rope_parameters_by_type
        .iter()
        .flat_map(|m| m.values().map(|p| p.llama_4_scaling_beta));
    match legacy.chain(flat).chain(by_type).find(|beta| *beta != 0.0) {
        Some(beta) => Err(ModelError::UnsupportedRopeField {
            field: "llama_4_scaling_beta",
            value: beta.to_string(),
        }),
        None => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
fn rope_scaling_from_values(
    max_position: i64,
    rope_type_field: &str,
    type_field: &str,
    factor: f64,
    orig_max_ctx: i64,
    low_factor: f64,
    high_factor: f64,
    attention_factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    mscale: f64,
    mscale_all_dim: f64,
    truncate: Option<bool>,
) -> Result<Option<RopeScaling>, ModelError> {
    let mut rope_type = rope_type_field.trim();
    if rope_type.is_empty() {
        rope_type = type_field.trim();
    }
    let rope_type = rope_type.to_lowercase();

    // HF's default RoPE reads no `factor`: the key draws a warning and stays
    // unapplied, so a stray one never turns the profile linear.
    if rope_type.is_empty() || rope_type == "default" {
        return Ok(None);
    }

    // `dynamic` rescales the base from the live sequence length and
    // `longrope` needs per-dimension factor lists; the load-time tables can
    // express neither, so they fail rather than run unscaled.
    match rope_type.as_str() {
        "linear" | "llama3" | "yarn" => {}
        _ => return Err(ModelError::UnsupportedRopeType(rope_type)),
    }

    let mut scaling = RopeScaling {
        type_field: rope_type,
        factor,
        orig_max_ctx,
        low_factor,
        high_factor,
        attention_factor,
        beta_fast,
        beta_slow,
        mscale,
        mscale_all_dim,
        truncate: false,
        has_truncate: false,
    };
    if let Some(truncate) = truncate {
        scaling.truncate = truncate;
        scaling.has_truncate = true;
    }

    if scaling.orig_max_ctx <= 0 {
        scaling.orig_max_ctx = max_position;
    }
    if scaling.low_factor <= 0.0 {
        scaling.low_factor = 1.0;
    }
    if scaling.high_factor <= 0.0 {
        scaling.high_factor = scaling.low_factor;
    }
    if scaling.beta_fast <= 0.0 {
        scaling.beta_fast = 32.0;
    }
    if scaling.beta_slow <= 0.0 {
        scaling.beta_slow = 1.0;
    }

    if scaling.factor <= 0.0
        && scaling.orig_max_ctx > 0
        && max_position > 0
        && max_position != scaling.orig_max_ctx
    {
        scaling.factor = max_position as f64 / scaling.orig_max_ctx as f64;
    }
    if scaling.factor <= 0.0 {
        scaling.factor = 1.0;
    }
    if scaling.type_field == "yarn" && scaling.attention_factor <= 0.0 {
        scaling.attention_factor =
            yarn_attention_factor(scaling.factor, scaling.mscale, scaling.mscale_all_dim);
    } else if scaling.attention_factor <= 0.0 {
        scaling.attention_factor = 1.0;
    }

    Ok(Some(scaling))
}

/// Applies a scaling profile to `inv_freq` in place and returns the attention
/// scale factor.
pub fn apply_rope_scaling(
    inv_freq: &mut [f64],
    base: f64,
    ctx_len: i64,
    scaling: Option<&RopeScaling>,
) -> f64 {
    let Some(scaling) = scaling else {
        return 1.0;
    };
    if inv_freq.is_empty() {
        return 1.0;
    }
    let base = if base <= 0.0 { 10_000.0 } else { base };
    let mut orig_ctx = scaling.orig_max_ctx;
    if orig_ctx <= 0 {
        orig_ctx = ctx_len;
    }
    if orig_ctx <= 0 {
        orig_ctx = 1;
    }

    let mut factor = scaling.factor;
    if factor <= 0.0 && ctx_len > 0 && orig_ctx > 0 {
        factor = ctx_len as f64 / orig_ctx as f64;
    }
    if factor <= 0.0 {
        factor = 1.0;
    }

    let mut attention_factor = scaling.attention_factor;
    if attention_factor <= 0.0 {
        attention_factor = 1.0;
    }

    match scaling.type_field.as_str() {
        "llama3" => apply_llama3_scaling(
            inv_freq,
            factor,
            orig_ctx as f64,
            scaling.low_factor,
            scaling.high_factor,
        ),
        "yarn" => {
            if scaling.attention_factor <= 0.0 {
                attention_factor =
                    yarn_attention_factor(factor, scaling.mscale, scaling.mscale_all_dim);
            }
            let truncate = if scaling.has_truncate {
                scaling.truncate
            } else {
                true
            };
            apply_yarn_scaling(
                inv_freq,
                base,
                factor,
                orig_ctx as f64,
                scaling.beta_fast,
                scaling.beta_slow,
                truncate,
            );
        }
        _ => {
            if factor != 1.0 {
                for value in inv_freq.iter_mut() {
                    *value /= factor;
                }
            }
        }
    }

    attention_factor
}

/// Inverse frequencies for one layer type.
pub fn layer_rope_for_config(
    cfg: &HFConfig,
    layer_type: &str,
    head_dim: i64,
) -> Result<(Vec<f64>, f32), ModelError> {
    if head_dim <= 0 {
        return Err(ModelError::InvalidHeadDim(head_dim));
    }
    if head_dim % 2 != 0 {
        return Err(ModelError::OddHeadDim(head_dim));
    }

    let params = rope_params_for_layer_type(cfg, layer_type);
    let mut base = cfg.rope_theta;
    if let Some(params) = params
        && params.rope_theta > 0.0
    {
        base = params.rope_theta;
    }
    if base <= 0.0 {
        base = 10_000.0;
    }

    let mut rope_type = "default".to_string();
    if let Some(params) = params {
        rope_type = params.rope_type.trim().to_lowercase();
        if rope_type.is_empty() {
            rope_type = params.type_field.trim().to_lowercase();
        }
    }

    match rope_type.as_str() {
        // HF's default RoPE reads no `factor`, so a stray one stays unapplied.
        "" | "default" => {
            let rotary_dim = rotary_dim_for_head_dim(head_dim, partial_rotary_factor(cfg, params));
            Ok((make_default_inv_freq(base, rotary_dim), 1.0))
        }
        // HF's proportional RoPE divides every frequency by `factor`
        // (default 1), zero tail included.
        "proportional" => {
            let mut inv_freq =
                make_proportional_inv_freq(base, head_dim, partial_rotary_factor(cfg, params));
            let factor = params.map_or(0.0, |p| p.factor);
            if factor > 0.0 && factor != 1.0 {
                for value in inv_freq.iter_mut() {
                    *value /= factor;
                }
            }
            Ok((inv_freq, 1.0))
        }
        _ => {
            let rotary_dim = rotary_dim_for_head_dim(head_dim, partial_rotary_factor(cfg, params));
            let mut inv_freq = make_default_inv_freq(base, rotary_dim);
            let mut attention_scale = 1.0_f32;
            if let Some(scaling) = rope_scaling_for_layer_type(cfg, params)? {
                attention_scale = apply_rope_scaling(
                    &mut inv_freq,
                    base,
                    cfg.max_position_embeddings,
                    Some(&scaling),
                ) as f32;
            }
            Ok((inv_freq, attention_scale))
        }
    }
}

/// Inverse frequencies under zero-tail partial rotation (LFM3).
pub fn layer_zero_tail_rope_for_config(
    cfg: &HFConfig,
    layer_type: &str,
    head_dim: i64,
) -> Result<(Vec<f64>, f32), ModelError> {
    if head_dim <= 0 || head_dim % 2 != 0 {
        return Err(ModelError::InvalidHeadDim(head_dim));
    }
    let params = rope_params_for_layer_type(cfg, layer_type);
    let mut base = cfg.rope_theta;
    if let Some(params) = params {
        if params.rope_theta > 0.0 {
            base = params.rope_theta;
        }
        let rope_type = params.rope_type.trim().to_lowercase();
        if !rope_type.is_empty() && rope_type != "default" {
            return Err(ModelError::ZeroTailRopeType(rope_type));
        }
    }
    Ok((
        make_proportional_inv_freq(base, head_dim, partial_rotary_factor(cfg, params)),
        1.0,
    ))
}

/// llama 4's long-context query scale:
/// `q *= 1 + beta * ln(1 + floor(pos / original_max))`.
///
/// The factor is exactly 1 while `pos < original_max`, so it only moves
/// scores past the context the model was originally trained on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama4QueryScale {
    pub beta: f64,
    pub original_max: i64,
}

impl Llama4QueryScale {
    /// The factor a query at `pos` is multiplied by, in the reference's f32.
    pub fn at(&self, pos: usize) -> f32 {
        let blocks = (pos as f64 / self.original_max as f64).floor();
        (1.0 + self.beta * (1.0 + blocks).ln()) as f32
    }
}

/// The `llama_4_scaling_beta` query scale of a layer's rope profile, when one
/// is set. `original_max_position_embeddings` comes from the same profile, as
/// the reference reads both from `rope_parameters`; the legacy `rope_scaling`
/// object is read too, so a config that carries the beta only there is scaled
/// rather than silently left alone.
pub fn llama4_query_scale_for_config(cfg: &HFConfig, layer_type: &str) -> Option<Llama4QueryScale> {
    let from_params = rope_params_for_layer_type(cfg, layer_type).and_then(|params| {
        (params.llama_4_scaling_beta != 0.0).then_some((
            params.llama_4_scaling_beta,
            params.original_max_position_embeddings,
        ))
    });
    let from_scaling = cfg.rope_scaling.as_ref().and_then(|scaling| {
        (scaling.llama_4_scaling_beta != 0.0).then_some((
            scaling.llama_4_scaling_beta,
            scaling.original_max_position_embeddings,
        ))
    });
    let (beta, original_max) = from_params.or(from_scaling)?;
    let original_max = if original_max > 0 {
        original_max
    } else {
        cfg.max_position_embeddings
    };
    (original_max > 0).then_some(Llama4QueryScale { beta, original_max })
}

fn rope_params_for_layer_type<'a>(cfg: &'a HFConfig, layer_type: &str) -> Option<&'a RopeParams> {
    if let Some(by_type) = &cfg.rope_parameters_by_type
        && !by_type.is_empty()
        && let Some(params) = by_type.get(&layer_type.trim().to_lowercase())
    {
        return Some(params);
    }
    cfg.rope_parameters.as_ref()
}

fn rope_scaling_for_layer_type(
    cfg: &HFConfig,
    params: Option<&RopeParams>,
) -> Result<Option<RopeScaling>, ModelError> {
    let Some(params) = params else {
        return rope_scaling_for_config(cfg);
    };
    rope_scaling_from_values(
        cfg.max_position_embeddings,
        &params.rope_type,
        &params.type_field,
        params.factor,
        params.original_max_position_embeddings,
        params.low_freq_factor,
        params.high_freq_factor,
        params.attention_factor,
        params.beta_fast,
        params.beta_slow,
        params.mscale,
        params.mscale_all_dim,
        params.truncate,
    )
}

fn partial_rotary_factor(cfg: &HFConfig, params: Option<&RopeParams>) -> f64 {
    if let Some(params) = params
        && params.partial_rotary_factor > 0.0
    {
        return params.partial_rotary_factor;
    }
    if let Some(params) = &cfg.rope_parameters
        && params.partial_rotary_factor > 0.0
    {
        return params.partial_rotary_factor;
    }
    if let Some(scaling) = &cfg.rope_scaling
        && scaling.partial_rotary_factor > 0.0
    {
        return scaling.partial_rotary_factor;
    }
    1.0
}

fn rotary_dim_for_head_dim(head_dim: i64, factor: f64) -> i64 {
    let mut rotary_dim = (head_dim as f64 * factor) as i64;
    if rotary_dim <= 0 || rotary_dim > head_dim {
        rotary_dim = head_dim;
    }
    if rotary_dim % 2 != 0 {
        rotary_dim -= 1;
    }
    if rotary_dim <= 0 {
        rotary_dim = head_dim;
    }
    rotary_dim
}

fn make_default_inv_freq(base: f64, rotary_dim: i64) -> Vec<f64> {
    let base = if base <= 0.0 { 10_000.0 } else { base };
    if rotary_dim <= 0 {
        return Vec::new();
    }
    let mut inv_freq = vec![0.0; (rotary_dim / 2) as usize];
    for (i, value) in inv_freq.iter_mut().enumerate() {
        let power = (2 * i) as f64 / rotary_dim as f64;
        *value = 1.0 / base.powf(power);
    }
    inv_freq
}

fn make_proportional_inv_freq(base: f64, head_dim: i64, factor: f64) -> Vec<f64> {
    let base = if base <= 0.0 { 10_000.0 } else { base };
    if head_dim <= 0 {
        return Vec::new();
    }
    let rotary_dim = rotary_dim_for_head_dim(head_dim, factor);
    let rope_angles = rotary_dim / 2;
    let mut inv_freq = vec![0.0; (head_dim / 2) as usize];
    for (i, value) in inv_freq.iter_mut().enumerate().take(rope_angles as usize) {
        let power = (2 * i) as f64 / head_dim as f64;
        *value = 1.0 / base.powf(power);
    }
    inv_freq
}

fn apply_llama3_scaling(
    inv_freq: &mut [f64],
    factor: f64,
    orig_ctx: f64,
    low_factor: f64,
    high_factor: f64,
) {
    if factor == 0.0 || factor == 1.0 || inv_freq.is_empty() {
        return;
    }
    if orig_ctx <= 0.0 {
        return;
    }
    let mut low_factor = low_factor;
    let mut high_factor = high_factor;
    if low_factor <= 0.0 {
        low_factor = 1.0;
    }
    if high_factor <= 0.0 {
        high_factor = low_factor;
    }
    if high_factor <= low_factor {
        for value in inv_freq.iter_mut() {
            *value /= factor;
        }
        return;
    }

    let low_freq_wavelen = orig_ctx / low_factor;
    let high_freq_wavelen = orig_ctx / high_factor;

    for value in inv_freq.iter_mut() {
        let f = *value;
        if f == 0.0 {
            continue;
        }
        let wave_len = (2.0 * PI) / f;

        if wave_len > low_freq_wavelen {
            *value = f / factor;
            continue;
        }
        if wave_len < high_freq_wavelen {
            *value = f;
            continue;
        }

        let smooth_denom = high_factor - low_factor;
        if smooth_denom == 0.0 {
            *value = f / factor;
            continue;
        }
        let smooth_factor = (orig_ctx / wave_len - low_factor) / smooth_denom;
        let inv_scaled = f / factor;
        *value = (1.0 - smooth_factor) * inv_scaled + smooth_factor * f;
    }
}

fn yarn_attention_factor(factor: f64, mscale: f64, mscale_all_dim: f64) -> f64 {
    fn get_m_scale(scale: f64, mul: f64) -> f64 {
        if scale <= 1.0 {
            return 1.0;
        }
        let mul = if mul <= 0.0 { 1.0 } else { mul };
        0.1 * mul * scale.ln() + 1.0
    }

    if mscale > 0.0 && mscale_all_dim > 0.0 {
        let numerator = get_m_scale(factor, mscale);
        let denominator = get_m_scale(factor, mscale_all_dim);
        if denominator == 0.0 {
            return 1.0;
        }
        return numerator / denominator;
    }

    let mul = if mscale <= 0.0 { 1.0 } else { mscale };
    get_m_scale(factor, mul)
}

fn apply_yarn_scaling(
    inv_freq: &mut [f64],
    base: f64,
    factor: f64,
    orig_ctx: f64,
    beta_fast: f64,
    beta_slow: f64,
    truncate: bool,
) {
    if inv_freq.is_empty() || factor == 0.0 || factor == 1.0 {
        return;
    }
    if base <= 1.0 || orig_ctx <= 0.0 {
        for value in inv_freq.iter_mut() {
            *value /= factor;
        }
        return;
    }
    let beta_fast = if beta_fast <= 0.0 { 32.0 } else { beta_fast };
    let beta_slow = if beta_slow <= 0.0 { 1.0 } else { beta_slow };

    let dim_half = inv_freq.len();
    let dim = (dim_half * 2) as f64;

    let find_correction_dim = |num_rotations: f64| -> f64 {
        let numer = orig_ctx / (num_rotations * 2.0 * PI);
        if numer <= 0.0 {
            return 0.0;
        }
        let denom = 2.0 * base.ln();
        if denom == 0.0 {
            return 0.0;
        }
        (dim * numer.ln()) / denom
    };
    let find_correction_range = |low_rot: f64, high_rot: f64| -> (f64, f64) {
        let mut low = find_correction_dim(low_rot);
        let mut high = find_correction_dim(high_rot);
        if truncate {
            low = low.floor();
            high = high.ceil();
        }
        if low < 0.0 {
            low = 0.0;
        }
        let max_dim = dim - 1.0;
        if high > max_dim {
            high = max_dim;
        }
        (low, high)
    };
    let linear_ramp = |min: f64, max: f64, i: usize| -> f64 {
        let max = if min == max { max + 0.001 } else { max };
        let value = (i as f64 - min) / (max - min);
        if value < 0.0 {
            return 0.0;
        }
        if value > 1.0 {
            return 1.0;
        }
        value
    };

    let (low, high) = find_correction_range(beta_fast, beta_slow);

    for (i, value) in inv_freq.iter_mut().enumerate() {
        let ramp = linear_ramp(low, high, i);
        let inv_extrap = *value;
        let inv_interp = *value / factor;
        *value = inv_interp * ramp + inv_extrap * (1.0 - ramp);
    }
}

/// Precomputed cos/sin tables over positions `0..max_context`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RopeTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub half: usize,
    pub max_context: usize,
}

impl RopeTables {
    /// Builds the full table with `f32` multipliers.
    pub fn precompute(inv_freq: &[f64], max_context: usize, attn_scale: f32) -> Self {
        let half = inv_freq.len();
        if half == 0 {
            return Self {
                cos: Vec::new(),
                sin: Vec::new(),
                half,
                max_context,
            };
        }
        let mut cos = vec![0.0_f32; max_context * half];
        let mut sin = vec![0.0_f32; max_context * half];
        for position in 0..max_context {
            for (i, inv) in inv_freq.iter().enumerate() {
                let angle = position as f64 * *inv;
                let index = position * half + i;
                let (s, c) = angle.sin_cos();
                cos[index] = (c as f32) * attn_scale;
                sin[index] = (s as f32) * attn_scale;
            }
        }
        Self {
            cos,
            sin,
            half,
            max_context,
        }
    }

    /// Recomputes the tables in place for the stored context length.
    pub fn update(&mut self, inv_freq: &[f64], attn_scale: f32) {
        *self = Self::precompute(inv_freq, self.max_context, attn_scale);
    }

    /// Returns the cos and sin rows for one position, or `None` when the
    /// position is outside the precomputed context.
    pub fn row(&self, position: usize) -> Option<(&[f32], &[f32])> {
        if position >= self.max_context || self.half == 0 {
            return None;
        }
        let start = position * self.half;
        let end = start + self.half;
        Some((&self.cos[start..end], &self.sin[start..end]))
    }
}

/// Table values for a single position, with the same arithmetic as
/// `RopeTables::precompute`.
pub fn rope_table_row(inv_freq: &[f64], position: usize, attn_scale: f32) -> (Vec<f32>, Vec<f32>) {
    let mut cos = Vec::with_capacity(inv_freq.len());
    let mut sin = Vec::with_capacity(inv_freq.len());
    for inv in inv_freq {
        let angle = position as f64 * *inv;
        let (s, c) = angle.sin_cos();
        cos.push((c as f32) * attn_scale);
        sin.push((s as f32) * attn_scale);
    }
    (cos, sin)
}

/// Builds the full cos/sin table for `max_context` positions.
pub fn precompute_rope_tables(inv_freq: &[f64], max_context: usize, attn_scale: f32) -> RopeTables {
    RopeTables::precompute(inv_freq, max_context, attn_scale)
}
