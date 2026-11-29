//! HF `config.json` parsing, config merging, and architecture detection.
//!
//! Mirrors `internal/model/arch.go` field for field. Go's `encoding/json`
//! tolerates JSON `null` for any field and ignores unknown keys; `null_or`
//! below reproduces the first, serde's default behaviour the second.
//!
//! The nested `rope_parameters` schema is parsed separately because it can be
//! either a flat object or an object keyed by attention layer type.

use std::collections::BTreeMap;

use serde::de::{self, Deserialize, Deserializer};
use serde::{Deserialize as DeriveDeserialize, Serialize};
use serde_json::Value;

use crate::error::ModelError;
use crate::modelspec::{
    ArchSpec, afmoe_spec, falcon_h1_spec, gemma_spec, gemma3_conditional_spec, gemma3_spec,
    gemma3n_spec, gemma4_spec, granite_moe_hybrid_spec, granite_spec, lfm2_spec, lfm3_omni_spec,
    lfm3_spec, lfm3_vl_spec, llama_spec, mistral_spec, mistral3_spec, nemotron_labs_sigma_spec,
    qwen3_spec, qwen35_spec, smol_lm3_spec,
};

/// Deserializes `T`, turning JSON `null` into `T::default()` like Go does.
fn null_or<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Integer that accepts a JSON number or an array of numbers. An array stores
/// its maximum value (Go's `FlexInt`). Negative entries cannot raise the
/// maximum above zero, matching the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct FlexInt(pub i64);

impl FlexInt {
    /// The stored integer.
    pub fn value(self) -> i64 {
        self.0
    }
}

impl Serialize for FlexInt {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_i64(self.0)
    }
}

impl<'de> Deserialize<'de> for FlexInt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::Null => Ok(Self(0)),
            Value::Number(number) => number
                .as_i64()
                .map(Self)
                .ok_or_else(|| de::Error::custom("intermediate_size must be int or int array")),
            Value::Array(items) => {
                let mut maximum = 0i64;
                for item in items {
                    let entry = item.as_i64().ok_or_else(|| {
                        de::Error::custom("intermediate_size must be int or int array")
                    })?;
                    if entry > maximum {
                        maximum = entry;
                    }
                }
                Ok(Self(maximum))
            }
            _ => Err(de::Error::custom(
                "intermediate_size must be int or int array",
            )),
        }
    }
}

/// `sliding_window_pattern`: an integer period or a boolean mask.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SlidingWindowPatternConfig {
    #[serde(rename = "EveryN")]
    pub every_n: i64,
    #[serde(rename = "Pattern")]
    pub pattern: Vec<bool>,
}

impl<'de> Deserialize<'de> for SlidingWindowPatternConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::Null => Ok(Self::default()),
            Value::Number(number) => {
                let every_n = number.as_i64().ok_or_else(|| {
                    de::Error::custom("sliding_window_pattern must be int or bool array")
                })?;
                Ok(Self {
                    every_n,
                    pattern: Vec::new(),
                })
            }
            Value::Array(items) => {
                let mut pattern = Vec::with_capacity(items.len());
                for item in items {
                    // Go leaves a bool false when the JSON element is null.
                    pattern.push(match item {
                        Value::Null => false,
                        Value::Bool(flag) => flag,
                        _ => {
                            return Err(de::Error::custom(
                                "sliding_window_pattern must be int or bool array",
                            ));
                        }
                    });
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

/// The legacy `rope_scaling` object (Go's unexported `ropeScaling`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct RopeScalingConfig {
    #[serde(default, deserialize_with = "null_or", rename = "type")]
    pub type_field: String,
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

/// One `rope_parameters` profile (Go's unexported `ropeParams`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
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

/// Vision encoder half of a multimodal config (`vision_config`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct VisionHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub in_channels: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub patch_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_kernel_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_types: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub spatial_merge_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub temporal_patch_size: i64,
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
}

/// Audio tower half of an `lfm3_omni` config (`audio_encoder_config`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct AudioEncoderHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_channels: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_mel_bins: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub sliding_window: i64,
    #[serde(default)]
    pub text_config: Option<AudioTowerHFConfig>,
}

/// The LFM2 stack nested under `audio_encoder_config.text_config`.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct AudioTowerHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub block_auto_adjust_ff_dim: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub block_ffn_dim_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub block_multiple_of: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or", rename = "conv_L_cache")]
    pub conv_l_cache: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
}

/// The complete HF config, every exported field of Go's `HFConfig`.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize)]
pub struct HFConfig {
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
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
    /// Never read from JSON (Go tags it `json:"-"`); filled by
    /// `parse_rope_parameters`.
    #[serde(skip)]
    pub rope_parameters_by_type: Option<BTreeMap<String, RopeParams>>,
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

    #[serde(default)]
    pub vision_config: Option<VisionHFConfig>,
    #[serde(default, deserialize_with = "null_or")]
    pub image_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub video_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub vision_start_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub vision_end_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub downsample_factor: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub projector_hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub projector_hidden_act: String,
    #[serde(default, deserialize_with = "null_or")]
    pub projector_layer_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub projector_bias: bool,

    #[serde(default)]
    pub audio_encoder_config: Option<AudioEncoderHFConfig>,
    #[serde(default, deserialize_with = "null_or")]
    pub audio_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub audio_start_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub audio_out_token_id: i64,
}

/// Rounds `f` to the nearest value representable in BF16.
pub fn round_float32_to_bf16(f: f32) -> f32 {
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    let bias = 0x7FFF_u32.wrapping_add(lsb);
    f32::from_bits(bits.wrapping_add(bias) & 0xFFFF_0000)
}

/// Parses a `config.json` blob, applying the same merge, synthesis and
/// defaulting steps as Go's `LoadHFConfigBytes`.
pub fn load_hf_config_bytes(raw: &[u8]) -> Result<HFConfig, ModelError> {
    let root: Value = serde_json::from_slice(raw)?;
    let mut cfg: HFConfig = if root.is_null() {
        HFConfig::default()
    } else {
        serde_json::from_value(root.clone())?
    };

    merge_text_config_missing(&mut cfg, &root)?;
    parse_rope_parameters(&mut cfg, &root)?;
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

/// Fills missing numeric and structural fields from a nested `text_config`.
fn merge_text_config_missing(cfg: &mut HFConfig, root: &Value) -> Result<(), ModelError> {
    if root.is_null() {
        return Ok(());
    }
    let top = root
        .as_object()
        .ok_or_else(|| ModelError::Json("config must be a JSON object".to_string()))?;
    let Some(text_raw) = top.get("text_config") else {
        return Ok(());
    };
    if text_raw.is_null() {
        return Ok(());
    }
    let text: HFConfig = serde_json::from_value(text_raw.clone())?;

    macro_rules! fill_int {
        ($field:ident) => {
            if cfg.$field == 0 && text.$field > 0 {
                cfg.$field = text.$field;
            }
        };
    }
    macro_rules! fill_positive_float {
        ($field:ident) => {
            if cfg.$field == 0.0 && text.$field > 0.0 {
                cfg.$field = text.$field;
            }
        };
    }
    macro_rules! fill_true {
        ($field:ident) => {
            if !cfg.$field && text.$field {
                cfg.$field = true;
            }
        };
    }
    macro_rules! fill_vec {
        ($field:ident) => {
            if cfg.$field.is_empty() && !text.$field.is_empty() {
                cfg.$field = text.$field.clone();
            }
        };
    }

    fill_int!(block_dim);
    fill_int!(conv_l_cache);
    fill_vec!(layer_types);
    fill_positive_float!(norm_eps);
    fill_int!(max_position_embeddings);
    fill_int!(num_attention_heads);
    fill_int!(num_key_value_heads);
    fill_int!(num_global_key_value_heads);
    if cfg.rope_scaling.is_none() && text.rope_scaling.is_some() {
        cfg.rope_scaling = text.rope_scaling.clone();
    }
    if cfg.rope_parameters.is_none() && text.rope_parameters.is_some() {
        cfg.rope_parameters = text.rope_parameters.clone();
    }
    fill_int!(hidden_size);
    fill_int!(global_head_dim);
    fill_int!(hidden_size_per_layer_input);
    fill_int!(vocab_size_per_layer_input);
    if cfg.activation_sparsity_pattern.is_empty() && !text.activation_sparsity_pattern.is_empty() {
        cfg.activation_sparsity_pattern = text.activation_sparsity_pattern.clone();
    }
    fill_int!(altup_active_idx);
    fill_positive_float!(altup_coef_clip);
    fill_true!(altup_correct_scale);
    fill_int!(altup_num_inputs);
    fill_int!(laurel_rank);
    if cfg.intermediate_size.0 == 0 && text.intermediate_size.0 > 0 {
        cfg.intermediate_size = text.intermediate_size;
    }
    fill_vec!(feed_forward_length);
    fill_int!(num_hidden_layers);
    fill_int!(head_dim);
    fill_int!(linear_conv_kernel_dim);
    fill_int!(linear_key_head_dim);
    fill_int!(linear_value_head_dim);
    fill_int!(linear_num_key_heads);
    fill_int!(linear_num_value_heads);
    fill_positive_float!(rms_norm_eps);
    fill_positive_float!(layer_norm_eps);
    fill_int!(vocab_size);
    fill_positive_float!(rope_theta);
    if cfg.rope_theta == 0.0
        && let Some(params) = &text.rope_parameters
        && params.rope_theta > 0.0
    {
        cfg.rope_theta = params.rope_theta;
    }
    fill_positive_float!(rope_local_base_freq);

    fill_positive_float!(attn_logit_softcapping);
    fill_positive_float!(final_logit_softcapping);

    fill_int!(moe_intermediate_size);
    fill_int!(num_dense_layers);
    fill_int!(num_shared_experts);
    fill_positive_float!(route_scale);
    fill_int!(sliding_window);
    if cfg.sliding_window_pattern.every_n == 0 && text.sliding_window_pattern.every_n > 0 {
        cfg.sliding_window_pattern.every_n = text.sliding_window_pattern.every_n;
    }
    if cfg.sliding_window_pattern.pattern.is_empty()
        && !text.sliding_window_pattern.pattern.is_empty()
    {
        cfg.sliding_window_pattern.pattern = text.sliding_window_pattern.pattern.clone();
    }
    fill_int!(shared_kv_layers);
    fill_int!(shared_kv_layers_alt);
    fill_int!(num_kv_shared_layers);
    fill_int!(global_attn_every_n_layers);
    fill_true!(attention_bias);
    fill_true!(attn_output_gate);
    fill_true!(attention_k_eq_v);
    fill_true!(mup_enabled);
    fill_true!(enable_moe_block);
    fill_int!(top_k_experts);
    fill_true!(use_double_wide_mlp);

    fill_int!(num_local_experts);
    fill_int!(num_experts);
    fill_int!(n_expert);
    fill_int!(num_experts_per_tok);
    fill_int!(moe_num_experts);
    fill_int!(moe_num_experts_used);

    Ok(())
}

/// Parses the flat or layer-keyed `rope_parameters` object at the top level and
/// under `text_config`.
fn parse_rope_parameters(cfg: &mut HFConfig, root: &Value) -> Result<(), ModelError> {
    if root.is_null() {
        return Ok(());
    }
    let top = root
        .as_object()
        .ok_or_else(|| ModelError::Json("config must be a JSON object".to_string()))?;

    parse_rope_into(cfg, top.get("rope_parameters"))?;
    if let Some(text_raw) = top.get("text_config")
        && !text_raw.is_null()
    {
        let text_top = text_raw
            .as_object()
            .ok_or_else(|| ModelError::Json("text_config must be a JSON object".to_string()))?;
        parse_rope_into(cfg, text_top.get("rope_parameters"))?;
    }
    Ok(())
}

fn parse_rope_into(cfg: &mut HFConfig, message: Option<&Value>) -> Result<(), ModelError> {
    let Some(message) = message else {
        return Ok(());
    };
    let (flat, by_type) = decode_rope_parameters(message)?;
    if cfg.rope_parameters.is_none()
        && let Some(flat) = flat
    {
        cfg.rope_parameters = Some(flat);
    }
    let by_type_empty = cfg
        .rope_parameters_by_type
        .as_ref()
        .is_none_or(BTreeMap::is_empty);
    if by_type_empty && let Some(by_type) = by_type {
        cfg.rope_parameters_by_type = Some(by_type);
    }
    Ok(())
}

/// The flat profile and the keyed profiles decoded from `rope_parameters`.
type DecodedRopeParameters = (Option<RopeParams>, Option<BTreeMap<String, RopeParams>>);

/// Splits `rope_parameters` into the flat profile or the keyed profiles.
fn decode_rope_parameters(raw: &Value) -> Result<DecodedRopeParameters, ModelError> {
    if raw.is_null() {
        return Ok((None, None));
    }
    let object = raw
        .as_object()
        .ok_or_else(|| ModelError::Json("rope_parameters must be a JSON object".to_string()))?;

    let flat_keys = [
        "type",
        "rope_type",
        "factor",
        "original_max_position_embeddings",
        "rope_theta",
        "partial_rotary_factor",
    ];
    if flat_keys.iter().any(|key| object.contains_key(*key)) {
        let flat: RopeParams = serde_json::from_value(raw.clone())?;
        return Ok((Some(flat), None));
    }

    let mut by_type = BTreeMap::new();
    for (key, value) in object {
        if value.is_null() {
            continue;
        }
        let params: RopeParams = serde_json::from_value(value.clone())?;
        by_type.insert(key.trim().to_lowercase(), params);
    }
    if by_type.is_empty() {
        return Ok((None, None));
    }
    Ok((None, Some(by_type)))
}

/// Fills Gemma 3n's missing rope profiles with its default bases.
fn synthesize_gemma3n_rope_parameters(cfg: &mut HFConfig) {
    if !is_gemma3n_config(cfg) {
        return;
    }
    let by_type = cfg
        .rope_parameters_by_type
        .get_or_insert_with(BTreeMap::new);
    if cfg.rope_parameters.is_none() {
        cfg.rope_parameters = Some(RopeParams {
            rope_type: "default".to_string(),
            rope_theta: go_max_float(cfg.rope_theta, 1_000_000.0),
            ..RopeParams::default()
        });
    }
    let fallback_theta = cfg.rope_theta;
    let fallback_local = cfg.rope_local_base_freq;
    by_type
        .entry("full_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            rope_theta: go_max_float(fallback_theta, 1_000_000.0),
            ..RopeParams::default()
        });
    by_type
        .entry("sliding_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            rope_theta: go_max_float(fallback_local, 10_000.0),
            ..RopeParams::default()
        });
}

/// Go's builtin `max` for two float64 values (NaN propagates).
fn go_max_float(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

fn is_gemma3n_config(cfg: &HFConfig) -> bool {
    let model_type = cfg.model_type.trim().to_lowercase();
    if model_type.contains("gemma3n") {
        return true;
    }
    cfg.architectures
        .iter()
        .any(|arch| arch.trim().to_lowercase().contains("gemma3n"))
}

/// Detects the architecture spec, applying the Gemma embedding-multiplier and
/// LFM3-Omni token-id defaults the way Go's `DetectArch` does. Mutating `cfg`
/// is deliberate: the reference mutates the config it is handed.
pub fn detect_arch(cfg: &mut HFConfig) -> Result<ArchSpec, ModelError> {
    let model_type = cfg.model_type.trim().to_lowercase();
    let archs: Vec<String> = cfg
        .architectures
        .iter()
        .map(|arch| arch.to_lowercase())
        .collect();

    let has_arch = |needle: &str| {
        model_type.contains(needle) || archs.iter().any(|arch| arch.contains(needle))
    };

    // Most MoE models are not supported yet. AFMoE and Gemma4 are explicit.
    if has_moe(cfg) && !has_arch("afmoe") && !has_arch("gemma4") {
        return Err(ModelError::MoeUnsupported);
    }

    if has_arch("dspark") {
        return Err(ModelError::Dspark);
    }
    if has_arch("nemotron_labs_sigma") || has_arch("nemotronslabsigma") {
        apply_sigma_rope_geometry(cfg);
        return Ok(nemotron_labs_sigma_spec());
    }
    if has_arch("falcon_h1") {
        return Ok(falcon_h1_spec());
    }
    if has_arch("lfm3_omni") || has_arch("lfm3omni") {
        // Must precede lfm3_vl and plain lfm3: "lfm3_omni" contains "lfm3".
        return Ok(lfm3_omni_spec(cfg));
    }
    if has_arch("lfm3_vl") || has_arch("lfm3vl") {
        return Ok(lfm3_vl_spec());
    }
    if has_arch("lfm3") {
        return Ok(lfm3_spec());
    }
    if has_arch("lfm") {
        return Ok(lfm2_spec());
    }
    if has_arch("qwen3_5") {
        return Ok(qwen35_spec());
    }
    if has_arch("qwen3") {
        return Ok(qwen3_spec());
    }
    if has_arch("afmoe") {
        return Ok(afmoe_spec());
    }
    if has_arch("gemma4") {
        if cfg.embedding_multiplier == 0.0 && cfg.hidden_size > 0 {
            cfg.embedding_multiplier = gemma_bf16_multiplier(cfg.hidden_size);
        }
        return Ok(gemma4_spec());
    }
    if has_arch("gemma3n") {
        if cfg.embedding_multiplier == 0.0 && cfg.hidden_size > 0 {
            cfg.embedding_multiplier = gemma_bf16_multiplier(cfg.hidden_size);
        }
        return Ok(gemma3n_spec());
    }
    if has_arch("gemma3forconditionalgeneration") {
        if cfg.embedding_multiplier == 0.0 && cfg.hidden_size > 0 {
            cfg.embedding_multiplier = (cfg.hidden_size as f64).sqrt();
        }
        if cfg.max_position_embeddings == 0 {
            cfg.max_position_embeddings = 131_072;
        }
        if cfg.rms_norm_eps == 0.0 && cfg.layer_norm_eps == 0.0 && cfg.norm_eps == 0.0 {
            cfg.rms_norm_eps = 1e-6;
        }
        return Ok(gemma3_conditional_spec());
    }
    if has_arch("gemma3") {
        if cfg.embedding_multiplier == 0.0 && cfg.hidden_size > 0 {
            cfg.embedding_multiplier = (cfg.hidden_size as f64).sqrt();
        }
        return Ok(gemma3_spec());
    }
    if has_arch("gemma") {
        if cfg.embedding_multiplier == 0.0 && cfg.hidden_size > 0 {
            cfg.embedding_multiplier = (cfg.hidden_size as f64).sqrt();
        }
        return Ok(gemma_spec());
    }
    if has_arch("granitemoehybrid") {
        return Ok(granite_moe_hybrid_spec());
    }
    if has_arch("granite") {
        return Ok(granite_spec());
    }
    if has_arch("mistral3") {
        return Ok(mistral3_spec());
    }
    if has_arch("mistral") {
        return Ok(mistral_spec());
    }
    if has_arch("smollm3") {
        return Ok(smol_lm3_spec());
    }
    if has_arch("llama") {
        return Ok(llama_spec());
    }
    Err(ModelError::UnsupportedArchitecture {
        model_type: cfg.model_type.clone(),
        architectures: cfg.architectures.clone(),
    })
}

/// The YaRN factor of a `nemotron_labs_sigma` config.
///
/// `_yarn_inv_freq` ignores the nominal `factor` and uses
/// `max_position_embeddings / original_max_position_embeddings` (0.25 at 4096
/// context, 0.5 at 8192), which is the geometry the model was trained with.
/// Taking the config's explicit 16.0 would be silently wrong, so both rope
/// objects are rewritten here, where detection already mutates the config.
fn apply_sigma_rope_geometry(cfg: &mut HFConfig) {
    let original = cfg
        .rope_parameters
        .as_ref()
        .map(|params| params.original_max_position_embeddings)
        .or_else(|| {
            cfg.rope_scaling
                .as_ref()
                .map(|scaling| scaling.original_max_position_embeddings)
        })
        .unwrap_or(0);
    if original <= 0 || cfg.max_position_embeddings <= 0 {
        return;
    }
    let factor = cfg.max_position_embeddings as f64 / original as f64;
    if let Some(params) = cfg.rope_parameters.as_mut() {
        params.factor = factor;
    }
    if let Some(scaling) = cfg.rope_scaling.as_mut() {
        scaling.factor = factor;
    }
}

fn gemma_bf16_multiplier(hidden_size: i64) -> f64 {
    f64::from(round_float32_to_bf16((hidden_size as f64).sqrt() as f32))
}

/// Reports whether the config carries any MoE marker.
pub fn has_moe(cfg: &HFConfig) -> bool {
    if cfg.num_local_experts > 0 || cfg.num_experts > 0 || cfg.n_expert > 0 {
        return true;
    }
    if cfg.num_experts_per_tok > 0 || cfg.moe_num_experts > 0 || cfg.moe_num_experts_used > 0 {
        return true;
    }
    if cfg.enable_moe_block || cfg.top_k_experts > 0 {
        return true;
    }
    cfg.layer_types
        .iter()
        .any(|layer_type| layer_type.to_lowercase().contains("moe"))
}
