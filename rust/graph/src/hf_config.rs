//! Hugging Face model config parsing, mirroring the parts of
//! `internal/model/arch.go` that feed the graph layer.
//!
//! Scope note: vision, audio and processor configs are not represented here.
//! They are not read by any builder in this unit. Every numeric/bool/vec field
//! tolerates JSON `null` the way Go's `encoding/json` does (leaving the zero
//! value); missing fields also default.

use std::collections::BTreeMap;

use serde::Deserialize as DeriveDeserialize;
use serde::de::{self, Deserialize, Deserializer};
use serde_json::Value;

use crate::error::GraphError;

fn null_or<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Integer that accepts either a JSON number or an array of numbers; an array
/// stores its maximum value (Go's `FlexInt`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct FlexInt(pub i64);

impl FlexInt {
    pub fn value(self) -> i64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for FlexInt {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::Number(number) => number
                .as_i64()
                .map(Self)
                .ok_or_else(|| de::Error::custom("integer out of range")),
            Value::Array(items) => {
                let mut max_value = 0i64;
                for item in items {
                    let number = item
                        .as_i64()
                        .ok_or_else(|| de::Error::custom("array item is not an integer"))?;
                    max_value = max_value.max(number);
                }
                Ok(Self(max_value))
            }
            other => Err(de::Error::custom(format!(
                "intermediate_size must be int or int array, got {other}"
            ))),
        }
    }
}

/// `sliding_window_pattern` accepts an integer period or a boolean mask.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlidingWindowPatternConfig {
    pub every_n: i64,
    pub pattern: Vec<bool>,
}

impl<'de> Deserialize<'de> for SlidingWindowPatternConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::Null => Ok(Self::default()),
            Value::Number(number) => {
                let every_n = number
                    .as_i64()
                    .ok_or_else(|| de::Error::custom("sliding_window_pattern is not an integer"))?;
                Ok(Self {
                    every_n,
                    pattern: Vec::new(),
                })
            }
            Value::Array(items) => {
                let mut pattern = Vec::with_capacity(items.len());
                for item in items {
                    pattern.push(item.as_bool().ok_or_else(|| {
                        de::Error::custom("sliding_window_pattern item is not bool")
                    })?);
                }
                Ok(Self {
                    every_n: 0,
                    pattern,
                })
            }
            _ => Err(de::Error::custom(
                "sliding_window_pattern must be int or bool array",
            )),
        }
    }
}

/// Config-level rotary scaling description (`model.RopeScaling`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize)]
pub struct RopeScalingConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub r#type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub original_max_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub partial_rotary_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub low_freq_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub high_freq_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub beta_fast: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub beta_slow: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub mscale: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub mscale_all_dim: f64,
    #[serde(default)]
    pub truncate: Option<bool>,
}

/// One `rope_parameters` profile (`ropeParams`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize)]
pub struct RopeParams {
    #[serde(default, deserialize_with = "null_or", rename = "type")]
    pub type_field: String,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub original_max_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_theta: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub partial_rotary_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub low_freq_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub high_freq_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub beta_fast: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub beta_slow: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub mscale: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub mscale_all_dim: f64,
    #[serde(default)]
    pub truncate: Option<bool>,
    #[serde(default, deserialize_with = "null_or")]
    pub llama_4_scaling_beta: f64,
}

/// The HF `config.json` fields consumed by detection, layer derivation and
/// rope derivation. Field defaults match Go's zero values.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize)]
pub struct HfConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub architectures: Vec<String>,

    #[serde(default, deserialize_with = "null_or")]
    pub block_dim: i64,
    #[serde(default, deserialize_with = "null_or", rename = "conv_L_cache")]
    pub conv_l_cache: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_types: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub max_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_global_key_value_heads: i64,
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    /// Parsed separately from the raw JSON, because the schema is flat or keyed.
    #[serde(skip)]
    pub rope_parameters: Option<RopeParams>,
    #[serde(skip)]
    pub rope_parameters_by_type: BTreeMap<String, RopeParams>,
    #[serde(default, deserialize_with = "null_or")]
    pub no_rope_layer_interval: i64,

    #[serde(default, deserialize_with = "null_or")]
    pub moe_intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_dense_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_shared_experts: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub route_scale: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub sliding_window: i64,
    #[serde(default)]
    pub sliding_window_pattern: SlidingWindowPatternConfig,
    #[serde(default, deserialize_with = "null_or")]
    pub shared_kv_layers: i64,
    #[serde(
        default,
        deserialize_with = "null_or",
        rename = "attention.shared_kv_layers"
    )]
    pub shared_kv_layers_alt: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_kv_shared_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub global_attn_every_n_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub attn_output_gate: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_k_eq_v: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub mup_enabled: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub enable_moe_block: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub top_k_experts: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub use_double_wide_mlp: bool,

    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub global_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size_per_layer_input: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub vocab_size_per_layer_input: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub activation_sparsity_pattern: Vec<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub altup_active_idx: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub altup_coef_clip: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub altup_correct_scale: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub altup_num_inputs: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub laurel_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub intermediate_size: FlexInt,
    #[serde(default, deserialize_with = "null_or")]
    pub feed_forward_length: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub linear_conv_kernel_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub linear_key_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub linear_value_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub linear_num_key_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub linear_num_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rms_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_theta: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_local_base_freq: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_activation: String,

    #[serde(default, deserialize_with = "null_or")]
    pub attn_logit_softcapping: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub final_logit_softcapping: f64,

    #[serde(default, deserialize_with = "null_or")]
    pub embedding_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub lm_head_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub logits_scaling: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub residual_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_in_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_out_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub ssm_in_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub ssm_out_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub ssm_multipliers: Vec<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_chunk_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_conv_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_d_conv: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_d_head: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_d_ssm: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_d_state: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_expand: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_n_groups: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_n_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_norm_before_gate: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_proj_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_rms_norm: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub mamba_use_mlp: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub time_step_floor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub time_step_max: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub time_step_min: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub time_step_rank: String,

    #[serde(default, deserialize_with = "null_or")]
    pub num_local_experts: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_experts: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_expert: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_experts_per_tok: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub moe_num_experts: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub moe_num_experts_used: i64,
}

/// Parses a `config.json` blob the way `LoadHFConfigBytes` does.
pub fn load_hf_config_bytes(raw: &[u8]) -> Result<HfConfig, GraphError> {
    let mut cfg: HfConfig =
        serde_json::from_slice(raw).map_err(|err| GraphError::ConfigJson(err.to_string()))?;

    merge_text_config_missing(&mut cfg, raw)?;
    parse_rope_parameters(&mut cfg, raw)?;
    synthesize_gemma3n_rope_parameters(&mut cfg);

    if cfg.global_attn_every_n_layers == 0 && cfg.sliding_window_pattern.every_n > 0 {
        cfg.global_attn_every_n_layers = cfg.sliding_window_pattern.every_n;
    }
    if cfg.shared_kv_layers == 0 && cfg.shared_kv_layers_alt > 0 {
        cfg.shared_kv_layers = cfg.shared_kv_layers_alt;
    }
    if cfg.shared_kv_layers == 0 && cfg.num_kv_shared_layers > 0 {
        cfg.shared_kv_layers = cfg.num_kv_shared_layers;
    }
    if cfg.hidden_size == 0 && cfg.block_dim > 0 {
        cfg.hidden_size = cfg.block_dim;
    }
    Ok(cfg)
}

fn top_object(raw: &[u8]) -> Result<BTreeMap<String, Value>, GraphError> {
    serde_json::from_slice(raw).map_err(|err| GraphError::ConfigJson(err.to_string()))
}

fn merge_text_config_missing(dst: &mut HfConfig, raw: &[u8]) -> Result<(), GraphError> {
    let top = top_object(raw)?;
    let Some(text_raw) = top.get("text_config") else {
        return Ok(());
    };
    if text_raw.is_null() {
        return Ok(());
    }
    let text: HfConfig = serde_json::from_value(text_raw.clone())
        .map_err(|err| GraphError::ConfigJson(err.to_string()))?;

    macro_rules! fill_gt {
        ($field:ident, $zero:expr) => {
            if dst.$field == $zero && text.$field > $zero {
                dst.$field = text.$field;
            }
        };
    }
    macro_rules! fill_arr {
        ($field:ident) => {
            if dst.$field.is_empty() && !text.$field.is_empty() {
                dst.$field = text.$field.clone();
            }
        };
    }

    fill_gt!(block_dim, 0);
    fill_gt!(conv_l_cache, 0);
    fill_arr!(layer_types);
    fill_gt!(norm_eps, 0.0);
    fill_gt!(max_position_embeddings, 0);
    fill_gt!(num_attention_heads, 0);
    fill_gt!(num_key_value_heads, 0);
    fill_gt!(num_global_key_value_heads, 0);
    if dst.rope_scaling.is_none() && text.rope_scaling.is_some() {
        dst.rope_scaling = text.rope_scaling.clone();
    }
    fill_gt!(hidden_size, 0);
    fill_gt!(global_head_dim, 0);
    fill_gt!(hidden_size_per_layer_input, 0);
    fill_gt!(vocab_size_per_layer_input, 0);
    fill_arr!(activation_sparsity_pattern);
    fill_gt!(altup_active_idx, 0);
    fill_gt!(altup_coef_clip, 0.0);
    if !dst.altup_correct_scale && text.altup_correct_scale {
        dst.altup_correct_scale = true;
    }
    fill_gt!(altup_num_inputs, 0);
    fill_gt!(laurel_rank, 0);
    if dst.intermediate_size.value() == 0 && text.intermediate_size.value() > 0 {
        dst.intermediate_size = text.intermediate_size;
    }
    fill_arr!(feed_forward_length);
    fill_gt!(num_hidden_layers, 0);
    fill_gt!(head_dim, 0);
    fill_gt!(linear_conv_kernel_dim, 0);
    fill_gt!(linear_key_head_dim, 0);
    fill_gt!(linear_value_head_dim, 0);
    fill_gt!(linear_num_key_heads, 0);
    fill_gt!(linear_num_value_heads, 0);
    fill_gt!(rms_norm_eps, 0.0);
    fill_gt!(layer_norm_eps, 0.0);
    fill_gt!(vocab_size, 0);
    fill_gt!(rope_theta, 0.0);
    if dst.rope_theta == 0.0
        && let Some(rp) = &text.rope_parameters
        && rp.rope_theta > 0.0
    {
        dst.rope_theta = rp.rope_theta;
    }
    fill_gt!(rope_local_base_freq, 0.0);

    fill_gt!(attn_logit_softcapping, 0.0);
    fill_gt!(final_logit_softcapping, 0.0);

    fill_gt!(moe_intermediate_size, 0);
    fill_gt!(num_dense_layers, 0);
    fill_gt!(num_shared_experts, 0);
    fill_gt!(route_scale, 0.0);
    fill_gt!(sliding_window, 0);
    if dst.sliding_window_pattern.every_n == 0 && text.sliding_window_pattern.every_n > 0 {
        dst.sliding_window_pattern.every_n = text.sliding_window_pattern.every_n;
    }
    if dst.sliding_window_pattern.pattern.is_empty()
        && !text.sliding_window_pattern.pattern.is_empty()
    {
        dst.sliding_window_pattern.pattern = text.sliding_window_pattern.pattern.clone();
    }
    fill_gt!(shared_kv_layers, 0);
    fill_gt!(shared_kv_layers_alt, 0);
    fill_gt!(num_kv_shared_layers, 0);
    fill_gt!(global_attn_every_n_layers, 0);
    if !dst.attention_bias && text.attention_bias {
        dst.attention_bias = true;
    }
    if !dst.attn_output_gate && text.attn_output_gate {
        dst.attn_output_gate = true;
    }
    if !dst.attention_k_eq_v && text.attention_k_eq_v {
        dst.attention_k_eq_v = true;
    }
    if !dst.mup_enabled && text.mup_enabled {
        dst.mup_enabled = true;
    }
    if !dst.enable_moe_block && text.enable_moe_block {
        dst.enable_moe_block = true;
    }
    fill_gt!(top_k_experts, 0);
    if !dst.use_double_wide_mlp && text.use_double_wide_mlp {
        dst.use_double_wide_mlp = true;
    }

    fill_gt!(num_local_experts, 0);
    fill_gt!(num_experts, 0);
    fill_gt!(n_expert, 0);
    fill_gt!(num_experts_per_tok, 0);
    fill_gt!(moe_num_experts, 0);
    fill_gt!(moe_num_experts_used, 0);
    Ok(())
}

fn parse_rope_parameters(dst: &mut HfConfig, raw: &[u8]) -> Result<(), GraphError> {
    let top = top_object(raw)?;
    if let Some(value) = top.get("rope_parameters") {
        parse_into(dst, value)?;
    }
    if let Some(text_raw) = top.get("text_config")
        && !text_raw.is_null()
    {
        let text_top: BTreeMap<String, Value> = serde_json::from_value(text_raw.clone())
            .map_err(|err| GraphError::ConfigJson(err.to_string()))?;
        if let Some(value) = text_top.get("rope_parameters") {
            parse_into(dst, value)?;
        }
    }
    Ok(())
}

fn parse_into(dst: &mut HfConfig, value: &Value) -> Result<(), GraphError> {
    if value.is_null() {
        return Ok(());
    }
    let (flat, by_type) = decode_rope_parameters(value)?;
    if dst.rope_parameters.is_none()
        && let Some(flat) = flat
    {
        dst.rope_parameters = Some(flat);
    }
    if dst.rope_parameters_by_type.is_empty() && !by_type.is_empty() {
        dst.rope_parameters_by_type = by_type;
    }
    Ok(())
}

fn decode_rope_parameters(
    value: &Value,
) -> Result<(Option<RopeParams>, BTreeMap<String, RopeParams>), GraphError> {
    let Value::Object(object) = value else {
        return Err(GraphError::ConfigJson(
            "rope_parameters must be an object".to_owned(),
        ));
    };

    const FLAT_KEYS: [&str; 6] = [
        "type",
        "rope_type",
        "factor",
        "original_max_position_embeddings",
        "rope_theta",
        "partial_rotary_factor",
    ];
    if FLAT_KEYS.iter().any(|key| object.contains_key(*key)) {
        let flat: RopeParams = serde_json::from_value(value.clone())
            .map_err(|err| GraphError::ConfigJson(err.to_string()))?;
        return Ok((Some(flat), BTreeMap::new()));
    }

    let mut by_type = BTreeMap::new();
    for (key, entry) in object {
        if entry.is_null() {
            continue;
        }
        let params: RopeParams = serde_json::from_value(entry.clone())
            .map_err(|err| GraphError::ConfigJson(err.to_string()))?;
        by_type.insert(key.trim().to_lowercase(), params);
    }
    if by_type.is_empty() {
        return Ok((None, BTreeMap::new()));
    }
    Ok((None, by_type))
}

fn is_gemma3n_config(cfg: &HfConfig) -> bool {
    if cfg.model_type.trim().to_lowercase().contains("gemma3n") {
        return true;
    }
    cfg.architectures
        .iter()
        .any(|arch| arch.trim().to_lowercase().contains("gemma3n"))
}

fn synthesize_gemma3n_rope_parameters(cfg: &mut HfConfig) {
    if !is_gemma3n_config(cfg) {
        return;
    }
    if cfg.rope_parameters.is_none() {
        cfg.rope_parameters = Some(RopeParams {
            rope_type: "default".to_owned(),
            rope_theta: cfg.rope_theta.max(1_000_000.0),
            ..RopeParams::default()
        });
    }
    cfg.rope_parameters_by_type
        .entry("full_attention".to_owned())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_owned(),
            rope_theta: cfg.rope_theta.max(1_000_000.0),
            ..RopeParams::default()
        });
    cfg.rope_parameters_by_type
        .entry("sliding_attention".to_owned())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_owned(),
            rope_theta: cfg.rope_local_base_freq.max(10_000.0),
            ..RopeParams::default()
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nulls_are_tolerated_like_go() {
        let cfg = load_hf_config_bytes(
            br#"{"model_type":"qwen3","hidden_size":null,"num_hidden_layers":4,
                 "architectures":null,"sliding_window":null,"rope_scaling":null,
                 "intermediate_size":null}"#,
        )
        .expect("parse");
        assert_eq!(cfg.hidden_size, 0);
        assert_eq!(cfg.num_hidden_layers, 4);
        assert!(cfg.architectures.is_empty());
        assert_eq!(cfg.sliding_window, 0);
        assert_eq!(cfg.intermediate_size.value(), 0);
    }

    #[test]
    fn flex_int_accepts_array_max() {
        let cfg =
            load_hf_config_bytes(br#"{"intermediate_size":[2048,6144,1024]}"#).expect("parse");
        assert_eq!(cfg.intermediate_size.value(), 6144);
    }

    #[test]
    fn sliding_window_pattern_accepts_int_or_array() {
        let flat = load_hf_config_bytes(br#"{"sliding_window_pattern":4}"#).expect("parse");
        assert_eq!(flat.sliding_window_pattern.every_n, 4);
        assert_eq!(flat.global_attn_every_n_layers, 4);
        let mask = load_hf_config_bytes(br#"{"sliding_window_pattern":[true,false,true]}"#)
            .expect("parse");
        assert_eq!(mask.sliding_window_pattern.pattern, vec![true, false, true]);
    }

    #[test]
    fn text_config_merge_matches_go() {
        let raw = br#"{
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {
                "hidden_size": 2048,
                "num_attention_heads": 8,
                "attn_output_gate": true
            }
        }"#;
        let cfg = load_hf_config_bytes(raw).expect("parse");
        assert!(cfg.attn_output_gate);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_attention_heads, 8);
    }

    #[test]
    fn gemma4_text_config_rope_profiles() {
        let raw = br#"{
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
                "hidden_size": 2560,
                "global_head_dim": 512,
                "hidden_size_per_layer_input": 256,
                "vocab_size_per_layer_input": 262144,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 2,
                "num_hidden_layers": 4,
                "num_kv_shared_layers": 2,
                "attention_k_eq_v": true,
                "enable_moe_block": true,
                "top_k_experts": 8,
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "proportional",
                        "rope_theta": 1000000.0,
                        "partial_rotary_factor": 0.25
                    },
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 10000.0
                    }
                }
            }
        }"#;
        let cfg = load_hf_config_bytes(raw).expect("parse");
        assert_eq!(cfg.global_head_dim, 512);
        assert_eq!(cfg.hidden_size_per_layer_input, 256);
        assert_eq!(cfg.vocab_size_per_layer_input, 262144);
        assert_eq!(cfg.num_kv_shared_layers, 2);
        assert_eq!(cfg.shared_kv_layers, 2);
        assert!(cfg.attention_k_eq_v);
        assert!(cfg.enable_moe_block);
        assert_eq!(cfg.top_k_experts, 8);
        assert_eq!(cfg.rope_parameters_by_type.len(), 2);
        let full = cfg
            .rope_parameters_by_type
            .get("full_attention")
            .expect("full");
        assert_eq!(full.rope_type, "proportional");
        assert_eq!(full.rope_theta, 1_000_000.0);
        assert_eq!(full.partial_rotary_factor, 0.25);
        let sliding = cfg
            .rope_parameters_by_type
            .get("sliding_attention")
            .expect("sliding");
        assert_eq!(sliding.rope_type, "default");
        assert_eq!(sliding.rope_theta, 10_000.0);
    }

    #[test]
    fn gemma3n_rope_profiles_are_synthesized() {
        let raw = br#"{
            "model_type": "gemma3n",
            "architectures": ["Gemma3nForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma3n_text",
                "hidden_size": 2048,
                "hidden_size_per_layer_input": 256,
                "vocab_size_per_layer_input": 262144,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_hidden_layers": 4,
                "num_kv_shared_layers": 2,
                "head_dim": 256,
                "sliding_window": 512,
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                "rope_theta": 1000000.0,
                "rope_local_base_freq": 10000.0,
                "activation_sparsity_pattern": [0.95, 0.95, 0.0, 0.0],
                "altup_active_idx": 0,
                "altup_coef_clip": 120.0,
                "altup_correct_scale": true,
                "altup_num_inputs": 4,
                "laurel_rank": 64
            }
        }"#;
        let cfg = load_hf_config_bytes(raw).expect("parse");
        assert_eq!(cfg.hidden_size_per_layer_input, 256);
        assert_eq!(cfg.vocab_size_per_layer_input, 262144);
        assert_eq!(cfg.activation_sparsity_pattern.len(), 4);
        assert_eq!(cfg.altup_coef_clip, 120.0);
        assert!(cfg.altup_correct_scale);
        assert_eq!(cfg.altup_num_inputs, 4);
        assert_eq!(cfg.laurel_rank, 64);
        assert_eq!(cfg.num_kv_shared_layers, 2);
        let full = cfg
            .rope_parameters_by_type
            .get("full_attention")
            .expect("full");
        assert_eq!(full.rope_type, "default");
        assert_eq!(full.rope_theta, 1_000_000.0);
        let sliding = cfg
            .rope_parameters_by_type
            .get("sliding_attention")
            .expect("sliding");
        assert_eq!(sliding.rope_type, "default");
        assert_eq!(sliding.rope_theta, 10_000.0);
    }
}
