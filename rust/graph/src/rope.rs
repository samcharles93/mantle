//! Rotary-embedding derivation, mirroring `internal/model/rope.go`.
//!
//! `pow` is not required to be correctly rounded and the Go and Rust
//! implementations may differ in the last ulp. No fixture in this unit
//! exercises a non-empty per-layer inverse-frequency table (llama, mistral and
//! qwen3 leave it empty unless a zero-tail or Gemma spec is selected), so the
//! ported unit tests use the same 1e-12 tolerance as the Go tests.

use std::f64::consts::PI;

use crate::hf_config::{HfConfig, RopeParams};

/// Resolved rotary scaling description (`model.RopeScaling`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RopeScaling {
    pub r#type: String,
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

/// Number of rotated dimensions for the config's default head dimension.
pub fn rotary_dim_for_config(cfg: &HfConfig) -> i64 {
    let mut head_dim = cfg.head_dim;
    if head_dim <= 0 && cfg.hidden_size > 0 && cfg.num_attention_heads > 0 {
        head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }
    if head_dim <= 0 {
        return 0;
    }
    let factor = if let Some(rp) = &cfg.rope_parameters {
        if rp.partial_rotary_factor > 0.0 {
            rp.partial_rotary_factor
        } else {
            default_partial(cfg)
        }
    } else {
        default_partial(cfg)
    };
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

fn default_partial(cfg: &HfConfig) -> f64 {
    if let Some(rs) = &cfg.rope_scaling
        && rs.partial_rotary_factor > 0.0
    {
        return rs.partial_rotary_factor;
    }
    1.0
}

/// Resolves the config-level rope scaling, or `None` when the type is
/// unrecognised (Go returns a nil pointer).
pub fn rope_scaling_for_config(cfg: &HfConfig) -> Option<RopeScaling> {
    if let Some(rs) = &cfg.rope_scaling
        && let Some(out) = rope_scaling_from_values(
            cfg.max_position_embeddings,
            &rs.rope_type,
            &rs.r#type,
            rs.factor,
            rs.original_max_position_embeddings,
            rs.low_freq_factor,
            rs.high_freq_factor,
            rs.attention_factor,
            rs.beta_fast,
            rs.beta_slow,
            rs.mscale,
            rs.mscale_all_dim,
            rs.truncate,
        )
    {
        return Some(out);
    }

    let rp = cfg.rope_parameters.as_ref()?;
    rope_scaling_from_values(
        cfg.max_position_embeddings,
        &rp.rope_type,
        &rp.type_field,
        rp.factor,
        rp.original_max_position_embeddings,
        rp.low_freq_factor,
        rp.high_freq_factor,
        rp.attention_factor,
        rp.beta_fast,
        rp.beta_slow,
        rp.mscale,
        rp.mscale_all_dim,
        rp.truncate,
    )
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
) -> Option<RopeScaling> {
    let mut rope_type = rope_type_field.trim().to_owned();
    if rope_type.is_empty() {
        rope_type = type_field.trim().to_owned();
    }
    let rope_type = rope_type.to_lowercase();

    let rope_type = if rope_type.is_empty() || rope_type == "default" {
        if factor > 0.0 {
            "linear".to_owned()
        } else {
            return None;
        }
    } else {
        rope_type
    };

    match rope_type.as_str() {
        "linear" | "llama3" | "yarn" => {}
        _ => return None,
    }

    let mut out = RopeScaling {
        r#type: rope_type,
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
        out.truncate = truncate;
        out.has_truncate = true;
    }

    if out.orig_max_ctx <= 0 {
        out.orig_max_ctx = max_position;
    }
    if out.low_factor <= 0.0 {
        out.low_factor = 1.0;
    }
    if out.high_factor <= 0.0 {
        out.high_factor = out.low_factor;
    }
    if out.beta_fast <= 0.0 {
        out.beta_fast = 32.0;
    }
    if out.beta_slow <= 0.0 {
        out.beta_slow = 1.0;
    }

    if out.factor <= 0.0
        && out.orig_max_ctx > 0
        && max_position > 0
        && max_position != out.orig_max_ctx
    {
        out.factor = max_position as f64 / out.orig_max_ctx as f64;
    }
    if out.factor <= 0.0 {
        out.factor = 1.0;
    }
    if out.r#type == "yarn" && out.attention_factor <= 0.0 {
        out.attention_factor = yarn_attention_factor(out.factor, out.mscale, out.mscale_all_dim);
    } else if out.attention_factor <= 0.0 {
        out.attention_factor = 1.0;
    }

    Some(out)
}

/// Applies a resolved scaling to an inverse-frequency table and returns the
/// attention scale factor.
pub fn apply_rope_scaling(
    inv_freq: &mut [f64],
    base: f64,
    ctx_len: i64,
    scaling: Option<&RopeScaling>,
) -> f64 {
    let Some(rs) = scaling else {
        return 1.0;
    };
    if inv_freq.is_empty() {
        return 1.0;
    }
    let base = if base <= 0.0 { 10_000.0 } else { base };
    let mut orig_ctx = rs.orig_max_ctx;
    if orig_ctx <= 0 {
        orig_ctx = ctx_len;
    }
    if orig_ctx <= 0 {
        orig_ctx = 1;
    }

    let mut factor = rs.factor;
    if factor <= 0.0 && ctx_len > 0 && orig_ctx > 0 {
        factor = ctx_len as f64 / orig_ctx as f64;
    }
    if factor <= 0.0 {
        factor = 1.0;
    }

    let mut attn_factor = rs.attention_factor;
    if attn_factor <= 0.0 {
        attn_factor = 1.0;
    }

    match rs.r#type.as_str() {
        "llama3" => apply_llama3_scaling(
            inv_freq,
            factor,
            orig_ctx as f64,
            rs.low_factor,
            rs.high_factor,
        ),
        "yarn" => {
            if rs.attention_factor <= 0.0 {
                attn_factor = yarn_attention_factor(factor, rs.mscale, rs.mscale_all_dim);
            }
            let truncate = if rs.has_truncate { rs.truncate } else { true };
            apply_yarn_scaling(
                inv_freq,
                base,
                factor,
                orig_ctx as f64,
                rs.beta_fast,
                rs.beta_slow,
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

    attn_factor
}

/// Per-layer rope table. `layer_type` selects a `rope_parameters` profile.
pub fn layer_rope_for_config(
    cfg: &HfConfig,
    layer_type: &str,
    head_dim: i64,
) -> Result<(Vec<f64>, f32), String> {
    if head_dim <= 0 {
        return Err(format!("invalid head_dim {head_dim}"));
    }
    if head_dim % 2 != 0 {
        return Err(format!("head_dim must be even, got {head_dim}"));
    }

    let rp = rope_params_for_layer_type(cfg, layer_type);
    let mut base = cfg.rope_theta;
    if let Some(rp) = rp
        && rp.rope_theta > 0.0
    {
        base = rp.rope_theta;
    }
    if base <= 0.0 {
        base = 10_000.0;
    }

    let mut rope_type = "default".to_owned();
    if let Some(rp) = rp {
        rope_type = rp.rope_type.trim().to_lowercase();
        if rope_type.is_empty() {
            rope_type = rp.type_field.trim().to_lowercase();
        }
    }

    match rope_type.as_str() {
        "" | "default" => {
            let rotary_dim = rotary_dim_for_head_dim(head_dim, partial_rotary_factor(cfg, rp));
            Ok((make_default_inv_freq(base, rotary_dim), 1.0))
        }
        "proportional" => Ok((
            make_proportional_inv_freq(base, head_dim, partial_rotary_factor(cfg, rp)),
            1.0,
        )),
        _ => {
            let rotary_dim = rotary_dim_for_head_dim(head_dim, partial_rotary_factor(cfg, rp));
            let mut inv_freq = make_default_inv_freq(base, rotary_dim);
            let scaling = rope_scaling_for_layer_type(cfg, rp);
            let attn_scale = apply_rope_scaling(
                &mut inv_freq,
                base,
                cfg.max_position_embeddings,
                scaling.as_ref(),
            );
            Ok((inv_freq, attn_scale as f32))
        }
    }
}

/// Zero-tail partial rotation (`ArchSpec.ZeroTailPartialRoPE`).
pub fn layer_zero_tail_rope_for_config(
    cfg: &HfConfig,
    layer_type: &str,
    head_dim: i64,
) -> Result<(Vec<f64>, f32), String> {
    if head_dim <= 0 || head_dim % 2 != 0 {
        return Err(format!("invalid head_dim {head_dim}"));
    }
    let rp = rope_params_for_layer_type(cfg, layer_type);
    let mut base = cfg.rope_theta;
    if let Some(rp) = rp {
        if rp.rope_theta > 0.0 {
            base = rp.rope_theta;
        }
        let rope_type = rp.rope_type.trim().to_lowercase();
        if !rope_type.is_empty() && rope_type != "default" {
            return Err(format!(
                "zero-tail rope does not support rope_type {rope_type:?}"
            ));
        }
    }
    Ok((
        make_proportional_inv_freq(base, head_dim, partial_rotary_factor(cfg, rp)),
        1.0,
    ))
}

/// Selects the rope profile for a layer type, falling back to the flat profile.
pub fn rope_params_for_layer_type<'a>(
    cfg: &'a HfConfig,
    layer_type: &str,
) -> Option<&'a RopeParams> {
    let key = layer_type.trim().to_lowercase();
    if let Some(rp) = cfg.rope_parameters_by_type.get(&key) {
        return Some(rp);
    }
    cfg.rope_parameters.as_ref()
}

fn rope_scaling_for_layer_type(cfg: &HfConfig, rp: Option<&RopeParams>) -> Option<RopeScaling> {
    let Some(rp) = rp else {
        return rope_scaling_for_config(cfg);
    };
    rope_scaling_from_values(
        cfg.max_position_embeddings,
        &rp.rope_type,
        &rp.type_field,
        rp.factor,
        rp.original_max_position_embeddings,
        rp.low_freq_factor,
        rp.high_freq_factor,
        rp.attention_factor,
        rp.beta_fast,
        rp.beta_slow,
        rp.mscale,
        rp.mscale_all_dim,
        rp.truncate,
    )
}

fn partial_rotary_factor(cfg: &HfConfig, rp: Option<&RopeParams>) -> f64 {
    if let Some(rp) = rp
        && rp.partial_rotary_factor > 0.0
    {
        return rp.partial_rotary_factor;
    }
    if let Some(flat) = &cfg.rope_parameters
        && flat.partial_rotary_factor > 0.0
    {
        return flat.partial_rotary_factor;
    }
    if let Some(rs) = &cfg.rope_scaling
        && rs.partial_rotary_factor > 0.0
    {
        return rs.partial_rotary_factor;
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
    let count = (rotary_dim / 2) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let power = (2 * i) as f64 / rotary_dim as f64;
        out.push(1.0 / base.powf(power));
    }
    out
}

fn make_proportional_inv_freq(base: f64, head_dim: i64, factor: f64) -> Vec<f64> {
    let base = if base <= 0.0 { 10_000.0 } else { base };
    if head_dim <= 0 {
        return Vec::new();
    }
    let rotary_dim = rotary_dim_for_head_dim(head_dim, factor);
    let rope_angles = rotary_dim / 2;
    let count = (head_dim / 2) as usize;
    let mut out = vec![0.0f64; count];
    for (i, slot) in out.iter_mut().enumerate().take(rope_angles as usize) {
        let power = (2 * i) as f64 / head_dim as f64;
        *slot = 1.0 / base.powf(power);
    }
    out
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
    let low_factor = if low_factor <= 0.0 { 1.0 } else { low_factor };
    let high_factor = if high_factor <= 0.0 {
        low_factor
    } else {
        high_factor
    };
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
    let get_mscale = |scale: f64, mul: f64| {
        if scale <= 1.0 {
            return 1.0;
        }
        let mul = if mul <= 0.0 { 1.0 } else { mul };
        0.1 * mul * scale.ln() + 1.0
    };

    if mscale > 0.0 && mscale_all_dim > 0.0 {
        let num = get_mscale(factor, mscale);
        let den = get_mscale(factor, mscale_all_dim);
        if den == 0.0 {
            return 1.0;
        }
        return num / den;
    }

    let mul = if mscale <= 0.0 { 1.0 } else { mscale };
    get_mscale(factor, mul)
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
    let linear_ramp = |min: f64, mut max: f64, i: usize| -> f64 {
        if min == max {
            max += 0.001;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_config::load_hf_config_bytes;

    #[test]
    fn rotary_dim_defaults_to_head_dim() {
        let cfg = load_hf_config_bytes(
            br#"{"hidden_size":2048,"num_attention_heads":16,"head_dim":128}"#,
        )
        .expect("parse");
        assert_eq!(rotary_dim_for_config(&cfg), 128);
    }

    #[test]
    fn rotary_dim_applies_partial_factor_and_rounds_even() {
        let cfg = load_hf_config_bytes(
            br#"{"head_dim":128,"rope_parameters":{"partial_rotary_factor":0.5}}"#,
        )
        .expect("parse");
        assert_eq!(rotary_dim_for_config(&cfg), 64);
    }

    #[test]
    fn zero_tail_matches_go_table() {
        let cfg = load_hf_config_bytes(
            br#"{
                "model_type": "lfm3", "hidden_size": 2048, "num_attention_heads": 16, "head_dim": 128,
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                    "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
                }
            }"#,
        )
        .expect("parse");
        let (full, scale) =
            layer_zero_tail_rope_for_config(&cfg, "full_attention", 128).expect("full");
        assert_eq!(scale, 1.0);
        let (sliding, _) =
            layer_zero_tail_rope_for_config(&cfg, "sliding_attention", 128).expect("sliding");
        assert_eq!(full.len(), 64);
        assert_eq!(sliding.len(), 64);
        for i in 0..64 {
            let want_full = if i < 32 {
                1.0 / 1_000_000f64.powf((2 * i) as f64 / 128.0)
            } else {
                0.0
            };
            let want_sliding = 1.0 / 10_000f64.powf((2 * i) as f64 / 128.0);
            assert!(
                (full[i] - want_full).abs() <= 1e-12,
                "full[{i}]={}",
                full[i]
            );
            assert!(
                (sliding[i] - want_sliding).abs() <= 1e-12,
                "sliding[{i}]={}",
                sliding[i]
            );
        }
    }

    #[test]
    fn default_rope_table_is_scaled_inverse_frequencies() {
        let cfg = load_hf_config_bytes(br#"{"head_dim":8,"rope_theta":10000}"#).expect("parse");
        let (inv_freq, scale) = layer_rope_for_config(&cfg, "full_attention", 8).expect("rope");
        assert_eq!(scale, 1.0);
        assert_eq!(inv_freq.len(), 4);
        for (i, value) in inv_freq.iter().enumerate() {
            let want = 1.0 / 10_000f64.powf((2 * i) as f64 / 8.0);
            assert!((value - want).abs() <= 1e-12);
        }
    }

    #[test]
    fn rope_scaling_linear_defaults() {
        let cfg = load_hf_config_bytes(
            br#"{"max_position_embeddings":4096,"rope_scaling":{"type":"linear","factor":2.0}}"#,
        )
        .expect("parse");
        let rs = rope_scaling_for_config(&cfg).expect("scaling");
        assert_eq!(rs.r#type, "linear");
        assert_eq!(rs.factor, 2.0);
        assert_eq!(rs.attention_factor, 1.0);
    }
}
