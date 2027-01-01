//! HF `config.json` parsing, config merging, and architecture detection.
//!
//! `null_or` turns JSON `null` into `T::default()`, and unknown keys are
//! ignored by serde's default behaviour.
//!
//! The nested `rope_parameters` schema is parsed separately because it can be
//! either a flat object or an object keyed by attention layer type.

use std::collections::BTreeMap;

use serde::de::{self, Deserialize, Deserializer};
use serde::{Deserialize as DeriveDeserialize, Serialize};
use serde_json::Value;

use crate::error::ModelError;
use crate::modelspec::{
    ArchSpec, afmoe_spec, agnes_moe_spec, dory2_spec, falcon_h1_spec, gemma_spec,
    gemma3_conditional_spec, gemma3_spec, gemma3n_spec, gemma4_spec, granite_moe_hybrid_spec,
    granite_spec, inkling2_spec, lfm2_moe_spec, lfm2_spec, lfm3_omni_spec, lfm3_spec, lfm3_vl_spec,
    llama_spec, minicpm5_moe_spec, minicpmo_spec, mistral_spec, mistral3_spec, mistral5_spec,
    muse_glimmer_spec, nemotron_labs_sigma_spec, qwen3_spec, qwen4_moe_spec, qwen35_moe_spec,
    qwen35_moe_spec_prefixed, qwen35_spec, smol_lm3_spec, zaya_spec,
};

/// Deserializes `T`, turning JSON `null` into `T::default()`.
pub(crate) fn null_or<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// A token id written as a number or a list of numbers; a list yields its first
/// entry, and `null` or an empty list yields `None`.
fn first_token_id<'de, D>(deserializer: D) -> Result<Option<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(DeriveDeserialize)]
    #[serde(untagged)]
    enum Ids {
        One(i64),
        Many(Vec<i64>),
    }
    Ok(match Option::<Ids>::deserialize(deserializer)? {
        Some(Ids::One(id)) => Some(id),
        Some(Ids::Many(ids)) => ids.first().copied(),
        None => None,
    })
}

/// Integer that accepts a JSON number or an array of numbers. An array stores
/// its maximum value. Negative entries cannot raise the maximum above zero.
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
                    // JSON null elements default to false.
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

/// The legacy `rope_scaling` object.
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
    #[serde(default, deserialize_with = "null_or")]
    pub llama_4_scaling_beta: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub mrope_interleaved: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub mrope_section: Vec<i64>,
}

/// One `rope_parameters` profile.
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
    #[serde(default, deserialize_with = "null_or")]
    pub mrope_section: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub mrope_interleaved: bool,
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
    pub depth: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub out_hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_act: String,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_activation: String,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub rms_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub image_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_channels: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub pooling_kernel_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub default_output_length: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub position_embedding_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_types: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub spatial_merge_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub temporal_patch_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub window_kernel_size: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub insert_layer_id: i64,
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
}

/// MiniCPM-o's slicing half of a multimodal config (`slice_config`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct SliceHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub patch_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub max_slice_nums: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub scale_resolution: i64,
}

/// MiniCPM-o's Whisper encoder half of a multimodal config (`audio_config`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct WhisperAudioHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub d_model: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub encoder_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub encoder_ffn_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub encoder_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub max_source_positions: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_mel_bins: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub activation_function: String,
    #[serde(default, deserialize_with = "null_or")]
    pub scale_embedding: bool,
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

/// The complete HF config.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize)]
pub struct HFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub architectures: Vec<String>,
    /// The wrapped text decoder's model type when the top-level config is a
    /// multimodal wrapper (MiniCPM-o's `text_model_type`).
    #[serde(default, deserialize_with = "null_or")]
    pub text_model_type: String,

    #[serde(default, deserialize_with = "null_or")]
    pub block_dim: i64,
    #[serde(default, deserialize_with = "null_or", rename = "conv_L_cache")]
    pub conv_l_cache: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_types: Vec<String>,
    /// Per-decoder-block FFN kinds for architectures whose mixer and FFN are
    /// independent (NemoChonk `mistral_large5`: `none`, `dense` or `moe`).
    #[serde(default, deserialize_with = "null_or")]
    pub ffn_layer_types: Vec<String>,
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
    /// Never read from JSON; filled by `parse_rope_parameters`.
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
    /// The routed weights' scale after normalisation. The HF alias is
    /// `routed_scaling_factor`, folded in by `normalize_config_aliases`.
    #[serde(default, deserialize_with = "null_or")]
    pub route_scale: f64,
    /// Whether the router renormalises its top-k weights to sum one. Every
    /// reference normalises; the flag exists so a checkpoint that asks for
    /// unnormalised weights is refused rather than silently normalised.
    #[serde(default = "default_true", deserialize_with = "null_or")]
    pub norm_topk_prob: bool,
    /// Whether the router carries a selection-only bias tensor. When a config
    /// turns this on, the bias tensor is required: a missing one would change
    /// which experts are selected.
    #[serde(default, deserialize_with = "null_or")]
    pub use_expert_bias: bool,
    /// Group-limited routing: experts are split into `n_group` groups and only
    /// the best `topk_group` groups are eligible. The shared router has no
    /// groups, so the loader refuses a config that asks for more than one
    /// rather than selecting from every expert.
    #[serde(default, deserialize_with = "null_or")]
    pub n_group: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub topk_group: i64,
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
    /// Whether the output projection is the embedding matrix. `None` when
    /// the config does not say.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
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
    /// Number of Householder reflections per step in Gated DeltaProduct (GDP)
    /// linear-attention layers (`dory2`).
    #[serde(default, deserialize_with = "null_or")]
    pub linear_num_householder: i64,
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
    pub post_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub qk_scale_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub output_multiplier: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_rope_theta: Vec<f64>,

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
    pub mlp_multipliers: Vec<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub key_multiplier: Option<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub position_embedding_type: String,
    #[serde(skip)]
    pub mamba_controls: crate::mamba::MixerControls,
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

    // Inkling-2-Mini (`inkling2_loop`). The published config nests these under
    // `text_config`, uses the HF aliases for `max_position_embeddings`,
    // `conv_kernel_size`, `moe_intermediate_size`, `sliding_window` and
    // `hidden_activation`, and keeps the loop topology in `loop_config`;
    // `load_hf_config_bytes` folds all of that into these fields before
    // deserialising, and normalises the layer types to the generic
    // `full_attention` / `sliding_attention`.
    #[serde(default, deserialize_with = "null_or")]
    pub swa_num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub swa_num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub swa_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub is_varloop: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub d_rel: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rel_extent: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub log_scaling_n_floor: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub log_scaling_alpha: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_layers_per_attn_res_block: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_kernel_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_layer_index_start: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_layer_index_end: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_num_passes: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_gate_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub unpadded_vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mlp_gate_softcap: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub mlp_up_softcap: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub qk_l2_clip_threshold: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub rel_l2_clip_threshold: f64,
    #[serde(default = "default_scoring_func", deserialize_with = "null_or")]
    pub scoring_func: String,

    // Hyper-connections: `hc_count` parallel residual streams, mixed through a
    // rank-`hc_lowrank` projection before each sublayer (Qwen4).
    #[serde(default, deserialize_with = "null_or")]
    pub hc_count: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hc_lowrank: i64,
    /// The activation on the DeltaNet output gate, `silu` or `sigmoid`. Absent
    /// in the Qwen3.5 configs, whose gate is SiLU.
    #[serde(default, deserialize_with = "null_or")]
    pub output_gate_type: String,
    /// The shared expert's width when it is not `moe_intermediate_size *
    /// num_shared_experts`.
    #[serde(default, deserialize_with = "null_or")]
    pub shared_expert_intermediate_size: i64,
    /// The first end-of-sequence id when the config lists several. The n-gram
    /// embedding uses it as the history's boundary and padding token.
    #[serde(default, deserialize_with = "first_token_id")]
    pub eos_token_id: Option<i64>,

    // Hashed n-gram embeddings injected into the residual streams at the
    // one-indexed `ple_layer_ids`.
    #[serde(default, deserialize_with = "null_or")]
    pub ple_layer_ids: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub ple_embed_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub ple_conv_kernel_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub ngram_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub heads_per_ngram: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub ngram_vocab_size_base: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub make_ngram_vocab_size_divisible_by: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub split_ngram_parts: i64,

    // Query-selected attention: a lightweight indexer picks the key blocks
    // each query attends past the dense window.
    #[serde(default, deserialize_with = "null_or")]
    pub indexer_n_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub indexer_kv_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub indexer_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub indexer_budget: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub indexer_compress_ratio: i64,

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

    // MiniCPM-o multimodal wrapper fields. The published checkpoint carries
    // these at the top level; the reference defaults omitted fields and are
    // applied by `finish_minicpmo_config`.
    #[serde(default)]
    pub slice_config: Option<SliceHFConfig>,
    #[serde(default = "default_true", deserialize_with = "null_or")]
    pub slice_mode: bool,
    #[serde(default = "default_true", deserialize_with = "null_or")]
    pub use_image_id: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub image_feature_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub insert_layer_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub downsample_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    pub merge_kernel_size: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub merger_times: i64,
    #[serde(default = "default_true", deserialize_with = "null_or")]
    pub drop_vision_last_layer: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub mrope_mode: String,
    #[serde(default)]
    pub audio_config: Option<WhisperAudioHFConfig>,
    #[serde(default = "default_audio_pool_step", deserialize_with = "null_or")]
    pub audio_pool_step: i64,
    #[serde(default = "default_audio_chunk_length", deserialize_with = "null_or")]
    pub audio_chunk_length: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub stream_input: bool,

    #[serde(default)]
    pub audio_encoder_config: Option<AudioEncoderHFConfig>,
    #[serde(default, deserialize_with = "null_or")]
    pub audio_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub audio_start_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub audio_out_token_id: i64,

    /// Multi-Token Prediction (MTP) drafter config (`mtp_config`), when present.
    #[serde(default)]
    pub mtp_config: Option<MtpHFConfig>,

    // Qwen4's prediction block: `num_mtp_layers` extra decoder blocks sharing
    // the target's token tables, stored under the `mtp.` tensor prefix. The
    // checkpoint spells the count `mtp_num_hidden_layers` and leaves the field
    // unnamed on the dataclass; both names are accepted.
    #[serde(default, deserialize_with = "null_or")]
    pub num_mtp_layers: i64,
    /// The nested `mtp` object of a Qwen4 config.
    #[serde(default)]
    pub mtp: Option<Qwen4MtpHFConfig>,
    /// The prediction block's attention types as the config dataclass spells
    /// them, a sibling of `num_mtp_layers` rather than the published file's
    /// nested object.
    #[serde(default, deserialize_with = "null_or")]
    pub mtp_layer_types: Vec<String>,
    /// Whether the prediction block carries its own token tables. Sharing the
    /// target's is the only form the loader implements.
    #[serde(default, deserialize_with = "null_or")]
    pub mtp_use_dedicated_embeddings: bool,

    // System One / D1 decision model metadata (`LiquidAI/d1-*`).
    // Absent on generative checkpoints; runtime uses these only when invoked
    // through the decision execution path.
    #[serde(default, deserialize_with = "null_or")]
    pub d1_attention: String,
    #[serde(default, deserialize_with = "null_or")]
    pub d1_codes: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub d1_numbers: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub d1_set_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub d1_prompt: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub d1_box_edges: String,
    #[serde(default, deserialize_with = "null_or")]
    pub d1_vision_max_pixels: i64,

    // ZAYA (`model_type: "zaya"`): partial RoPE fallback, CCA conv kernel sizes,
    // cross-layer EDA router width, and optional self-speculative diffusion block.
    #[serde(default, deserialize_with = "null_or")]
    pub partial_rotary_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub router_hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub cca_time0: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub cca_time1: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub lm_head_bias: bool,
    #[serde(default)]
    pub single_forward: Option<SingleForwardHFConfig>,

    /// NemoChonk / Mistral 5 (`mistral_large5`) params the generic fields do
    /// not carry: wide residual streams, GDP decoding, the DSA sharing map,
    /// the latent shortcut MoE widths and the published `params.json` pattern.
    /// Filled by `crate::mistral5::params_to_config`.
    #[serde(default)]
    pub mistral5: Option<Mistral5HFConfig>,

    /// NVIDIA Nemotron Labs Dory 2.0 (`dory2`) loop topology, conditioning
    /// widths and optional per-tensor mixed-quantization metadata. Filled by
    /// `crate::dory2::finish_dory2_config`.
    #[serde(default)]
    pub dory2: Option<Dory2HFConfig>,
}

/// Generic latent-loop parameters extracted from a parsed HF config.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LatentLoopParams {
    pub n_input_layers: i64,
    pub n_recurrent_layers: i64,
    pub n_output_layers: i64,
    pub default_loops: i64,
    pub max_loops: i64,
    pub cond_hidden_size: i64,
    pub adapter_rank: i64,
    pub input_mixing: bool,
    pub kv_cache_mode: String,
}

impl HFConfig {
    /// Returns the generic latent-loop stage split and conditioning parameters
    /// when the checkpoint declares a latent-looped decoder.
    pub fn latent_loop_params(&self) -> Option<LatentLoopParams> {
        self.dory2.as_ref().map(|d2| LatentLoopParams {
            n_input_layers: d2.n_input_layers,
            n_recurrent_layers: d2.n_recurrent_layers,
            n_output_layers: d2.n_output_layers,
            default_loops: d2.n_recurrent_loops,
            max_loops: d2.loop_conditioning_max_loops,
            cond_hidden_size: d2.loop_conditioning_hidden_size,
            adapter_rank: d2.loop_adapter_rank,
            input_mixing: d2.loop_input_mixing,
            kv_cache_mode: d2.recurrent_kv_cache_mode.clone(),
        })
    }
}

/// Dory 2.0 (`dory2`) model-specific configuration.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct Dory2HFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub n_input_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_recurrent_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_output_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_recurrent_loops: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_conditioning_hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_conditioning_max_loops: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_adapter_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub loop_input_mixing: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub recurrent_kv_cache_mode: String,
    #[serde(default)]
    pub per_tensor_quantization: Option<Dory2PerTensorQuantConfig>,
}

/// Per-tensor mixed-precision metadata (`per_tensor_quantization`) on a Dory 2.0
/// quantized checkpoint.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct Dory2PerTensorQuantConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub version: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub recipe: String,
    #[serde(default, deserialize_with = "null_or")]
    pub allocation: String,
    #[serde(default, deserialize_with = "null_or")]
    pub activations: String,
    #[serde(default, deserialize_with = "null_or")]
    pub execution: String,
}

/// NemoChonk / Mistral 5 model-specific configuration.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct Mistral5HFConfig {
    /// `hybrid_layer_pattern`: one character per sublayer (`M`, `*`, `-`, `E`).
    #[serde(default, deserialize_with = "null_or")]
    pub hybrid_layer_pattern: String,
    #[serde(default, deserialize_with = "null_or")]
    pub num_residual_streams: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub wide_residual_max_forget: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub wide_residual_retention_init: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub linear_num_householder: i64,
    #[serde(default)]
    pub linear_decay_lower_bound: Option<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub moe_latent_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub moe_shortcut_pos1: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub moe_expert_latent_rms_norm: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub moe_router_bias_space: String,
    #[serde(default, deserialize_with = "null_or")]
    pub moe_renorm_strategy: String,
    #[serde(default, deserialize_with = "null_or")]
    pub activ_tanh_clamp_scale: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub unemb_logits_in_fp32: bool,
    /// The checkpoint carries per-32-block `qscale_weight` companions for the
    /// DSA projections, dense FFN and shared experts (the `quantization`
    /// block of `params.json`). Flash stores those tensors in BF16 without a
    /// scale; Nano stores both.
    #[serde(default, deserialize_with = "null_or")]
    pub mxfp8_linears: bool,
    #[serde(default)]
    pub dsa: Option<Mistral5DsaConfig>,
    /// Per decoder block: `F` (full indexer), `S` (shared) or `D` (off).
    #[serde(default, deserialize_with = "null_or")]
    pub index_topk_pattern: Vec<String>,
    #[serde(default)]
    pub vision: Option<Mistral5VisionConfig>,
    #[serde(default)]
    pub mtp: Option<Mistral5MtpConfig>,
}

/// The DSA sparse-MQA indexer block of a `mistral_large5` config.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct Mistral5DsaConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub topk: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub match_nope: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub ssmax_scaling: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub fp8_indexer: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub fp8_kv_cache: bool,
}

/// NemoChonk's Pixtral-style vision tower parameters.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct Mistral5VisionConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub image_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub image_break_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub image_end_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_channels: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub image_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub max_image_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub patch_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub spatial_merge_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_theta: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub add_pre_mm_projector_layer_norm: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub adapter_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub projector_gelu_tanh_approximate: bool,
}

/// NemoChonk's built-in multi-token-prediction block.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct Mistral5MtpConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub n_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub depth: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub target_activation_layers: String,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_strategy: String,
    #[serde(default, deserialize_with = "null_or")]
    pub is_moe: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub shortcut_moe: bool,
    #[serde(default)]
    pub dsa: Option<Mistral5DsaConfig>,
}

/// Self-speculative diffusion decoding metadata (`single_forward` block in
/// ZAYA1.5-8B-Diffusion's `config.json`).
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct SingleForwardHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub block_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub draft_head_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub markov_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub mask_token_id: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub draft_temperature_scale: f64,
}

impl HFConfig {
    /// Whether this config declares a D1 System One decision model (`D1Model`
    /// architecture or explicit `d1_*` configuration fields).
    pub fn is_d1_model(&self) -> bool {
        self.architectures.iter().any(|a| a == "D1Model")
            || !self.d1_attention.is_empty()
            || self.d1_codes > 0
            || self.d1_set_size > 0
    }

    /// Configured D1 full-attention mode (`"causal"`, `"state"`, `"prompt"`, or
    /// `"set"`), defaulting to `"causal"` when omitted.
    pub fn d1_attention_mode(&self) -> &str {
        if self.d1_attention.is_empty() {
            "causal"
        } else {
            self.d1_attention.as_str()
        }
    }

    /// Option-code scheme (`1` = `00..`, `2` = `A..Z, AA..`), defaulting to `1`.
    pub fn d1_effective_codes(&self) -> usize {
        if self.d1_codes > 0 {
            self.d1_codes as usize
        } else {
            1
        }
    }

    /// Maximum questions packed after one state under `set` attention.
    pub fn d1_effective_set_size(&self) -> usize {
        if self.d1_set_size >= 1 {
            self.d1_set_size as usize
        } else {
            16
        }
    }
}

/// Qwen4's nested `mtp` config object.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct Qwen4MtpHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    /// Attention type per prediction block. The reference spells a QSA block
    /// `full_attention` here and `indexed_attention` in the dataclass default.
    #[serde(default, deserialize_with = "null_or")]
    pub layer_types: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub hybrid: bool,
    /// Which trunk hidden state feeds the block. Absent means the last one.
    #[serde(default, deserialize_with = "null_or")]
    pub mtp_use_hidden_state_from_layer: Option<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_theta: f64,
}

/// Multi-Token Prediction (MTP) drafter configuration (`mtp_config`).
///
/// The container may declare this section alongside the text decoder; whether
/// MTP speculative decoding runs is always an explicit runtime choice.
#[derive(Clone, Debug, Default, PartialEq, DeriveDeserialize, Serialize)]
pub struct MtpHFConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub max_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub torch_dtype: String,
    #[serde(default, deserialize_with = "null_or")]
    pub q_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub o_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub rms_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_theta: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub local_layer_ids: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub sliding_window_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub block_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub markov_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub markov_head_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub target_layer_ids: Vec<i64>,
}

/// Rounds `f` to the nearest value representable in BF16.
pub fn round_float32_to_bf16(f: f32) -> f32 {
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    let bias = 0x7FFF_u32.wrapping_add(lsb);
    f32::from_bits(bits.wrapping_add(bias) & 0xFFFF_0000)
}

fn default_scoring_func() -> String {
    "sigmoid".to_string()
}

fn default_true() -> bool {
    true
}

fn default_audio_pool_step() -> i64 {
    5
}

fn default_audio_chunk_length() -> f64 {
    1.0
}

/// Parses a `config.json` blob, applying config merging, RoPE profile
/// synthesis, and field defaulting.
pub fn load_hf_config_bytes(raw: &[u8]) -> Result<HFConfig, ModelError> {
    let mut root: Value = serde_json::from_slice(raw)?;
    crate::mistral5::params_to_config(&mut root)?;
    normalize_config_aliases(&mut root);
    let mut cfg: HFConfig = if root.is_null() {
        HFConfig::default()
    } else {
        serde_json::from_value(root.clone())?
    };

    merge_text_config_missing(&mut cfg, &root)?;
    parse_rope_parameters(&mut cfg, &root)?;
    synthesize_gemma3n_rope_parameters(&mut cfg);
    synthesize_gemma3_rope_parameters(&mut cfg);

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
    finish_inkling_config(&mut cfg)?;
    finish_qwen4_config(&mut cfg)?;
    finish_qwen35_moe_config(&mut cfg)?;
    finish_minicpmo_config(&mut cfg);
    finish_zaya_config(&mut cfg)?;
    crate::mamba::finish_config(&mut cfg, &root)?;
    crate::dory2::finish_dory2_config(&mut cfg, &root)?;
    fold_mlp_layer_types(&mut cfg, &root)?;
    Ok(cfg)
}

/// Fills `num_dense_layers` from a per-layer `mlp_layer_types` list.
///
/// MiniCPM5's HF config class declares the feed-forward layout as a list and
/// derives it from `first_k_dense_replace`; a re-saved checkpoint carries the
/// list and drops the scalar. The loader chooses the routed block by index, so
/// only a leading run of dense layers is expressible: a dense layer after a
/// sparse one is refused rather than silently routed.
fn fold_mlp_layer_types(cfg: &mut HFConfig, root: &Value) -> Result<(), ModelError> {
    if cfg.num_dense_layers != 0 {
        return Ok(());
    }
    let entries = |object: &Value| {
        object
            .get("mlp_layer_types")
            .and_then(Value::as_array)
            .cloned()
    };
    let Some(list) = entries(root).or_else(|| root.get("text_config").and_then(entries)) else {
        return Ok(());
    };
    let mut dense = 0usize;
    let mut sparse_seen = false;
    for (layer, entry) in list.iter().enumerate() {
        match entry.as_str() {
            Some("dense") => {
                if sparse_seen {
                    return Err(ModelError::Json(format!(
                        "mlp_layer_types[{layer}] is dense after a sparse layer; the loader \
                         chooses the routed block by layer index and cannot express that layout"
                    )));
                }
                dense += 1;
            }
            Some("sparse") => sparse_seen = true,
            _ => {}
        }
    }
    cfg.num_dense_layers = dense as i64;
    Ok(())
}

/// True when the config names a Qwen4 hybrid (`qwen4_moe`, its text config, or
/// the `qwen4_exp` base it derives from).
pub fn is_qwen4_config(cfg: &HFConfig) -> bool {
    let text = |value: &str| {
        let value = value.to_ascii_lowercase();
        value.contains("qwen4_moe") || value.contains("qwen4_exp") || value.contains("qwen4moe")
    };
    text(&cfg.model_type) || cfg.architectures.iter().any(|arch| text(arch))
}

/// True when the config names an Agnes-MoE hybrid (`agnes_moe`, its text
/// config, or `AgnesMoeForConditionalGeneration` / `AgnesMoeForCausalLM`).
pub fn is_agnes_moe_config(cfg: &HFConfig) -> bool {
    let text = |value: &str| {
        let value = value.to_ascii_lowercase();
        value.contains("agnes_moe") || value.contains("agnesmoe")
    };
    text(&cfg.model_type) || cfg.architectures.iter().any(|arch| text(arch))
}

/// Normalises Qwen4 and Agnes-MoE layer types to the generic names.
///
/// Every attention layer carries a QSA indexer, and checkpoints spell those
/// layers as `full_attention`, `indexed_attention`, or `agnes_global_attention`
/// while DeltaNet layers are `linear_attention` or `agnes_delta_attention`. All
/// collapse to `full_attention` / `linear_attention`; the indexer is the
/// spec's, not the layer type's.
fn finish_qwen4_config(cfg: &mut HFConfig) -> Result<(), ModelError> {
    if !is_qwen4_config(cfg) && !is_agnes_moe_config(cfg) {
        return Ok(());
    }
    // Every Qwen4/Agnes attention layer gates its output from the query
    // projection; the config has no switch for it.
    cfg.attn_output_gate = true;
    if cfg.ple_embed_dim == 0 && !cfg.ple_layer_ids.is_empty() && cfg.hidden_size > 0 {
        cfg.ple_embed_dim = cfg.hidden_size;
    }
    for (layer, kind) in cfg.layer_types.iter_mut().enumerate() {
        match kind.as_str() {
            "linear_attention" | "full_attention" => {}
            "indexed_attention" | "agnes_global_attention" => *kind = "full_attention".to_string(),
            "agnes_delta_attention" => *kind = "linear_attention".to_string(),
            other => {
                return Err(ModelError::UnsupportedLayerType {
                    layer,
                    value: other.to_string(),
                });
            }
        }
    }
    // The nested `mtp` block spells its own types the same ways. A config
    // that only carries the flat `mtp_layer_types` list gets the nested object
    // built from it, so everything downstream reads one shape.
    if cfg.mtp.is_none() && !cfg.mtp_layer_types.is_empty() {
        cfg.mtp = Some(Qwen4MtpHFConfig {
            num_hidden_layers: cfg.num_mtp_layers,
            layer_types: std::mem::take(&mut cfg.mtp_layer_types),
            ..Qwen4MtpHFConfig::default()
        });
    }
    if let Some(mtp) = &mut cfg.mtp {
        for kind in &mut mtp.layer_types {
            match kind.as_str() {
                "indexed_attention" | "agnes_global_attention" => {
                    *kind = "full_attention".to_string();
                }
                "agnes_delta_attention" => *kind = "linear_attention".to_string(),
                _ => {}
            }
        }
    }
    Ok(())
}

/// True when the config names a MiniCPM-o wrapper whose text decoder is the
/// Qwen3.5-MoE stack (`model_type: "minicpmo"` / `MiniCPMO` or
/// `text_model_type: "qwen3_5_moe_text"`).
pub fn is_minicpmo_config(cfg: &HFConfig) -> bool {
    let matches = |value: &str| {
        let lower = value.trim().to_ascii_lowercase();
        lower.contains("minicpmo") || lower.contains("minicpm_o")
    };
    matches(&cfg.model_type)
        || cfg.architectures.iter().any(|arch| matches(arch))
        || matches(&cfg.text_model_type)
}

/// True when the config names a Qwen3.5-MoE architecture
/// (`model_type: "qwen3_5_moe"` / `"qwen3_5_moe_text"` or
/// `Qwen3_5MoeForConditionalGeneration` / `Qwen3_5MoeForCausalLM`). A
/// MiniCPM-o text wrapper carries the same decoder and defaults.
pub fn is_qwen35_moe_config(cfg: &HFConfig) -> bool {
    let matches = |value: &str| {
        let lower = value.trim().to_ascii_lowercase();
        lower.contains("qwen3_5_moe")
            || lower.contains("qwen35_moe")
            || lower.contains("qwen3_5moe")
    };
    is_minicpmo_config(cfg)
        || matches(&cfg.model_type)
        || cfg.architectures.iter().any(|arch| matches(arch))
        || matches(&cfg.text_model_type)
}

/// Applies the HF `Qwen3_5MoeTextConfig` defaults omitted from `config.json`.
fn finish_qwen35_moe_config(cfg: &mut HFConfig) -> Result<(), ModelError> {
    if !is_qwen35_moe_config(cfg) {
        return Ok(());
    }
    // Qwen3.5-MoE attention projections always emit `[query, gate]`; the
    // config has no `attn_output_gate` switch.
    cfg.attn_output_gate = true;
    if cfg.partial_rotary_factor == 0.0 {
        cfg.partial_rotary_factor = 0.25;
    }
    if cfg.layer_types.is_empty() && cfg.num_hidden_layers > 0 {
        let interval = if cfg.global_attn_every_n_layers > 0 {
            cfg.global_attn_every_n_layers
        } else {
            4
        };
        cfg.layer_types = (0..cfg.num_hidden_layers)
            .map(|layer| {
                if (layer + 1) % interval == 0 {
                    "full_attention".to_string()
                } else {
                    "linear_attention".to_string()
                }
            })
            .collect();
    }
    Ok(())
}

/// Applies the `MiniCPMOConfig` defaults omitted from the published
/// `config.json` and fills the absent `slice_config` block.
fn finish_minicpmo_config(cfg: &mut HFConfig) {
    if !is_minicpmo_config(cfg) {
        return;
    }
    if cfg.insert_layer_id == 0 {
        cfg.insert_layer_id = 6;
    }
    if cfg.downsample_mode.is_empty() {
        cfg.downsample_mode = "16x".to_string();
    }
    if cfg.merge_kernel_size.is_empty() {
        cfg.merge_kernel_size = vec![2, 2];
    }
    if cfg.merger_times == 0 {
        cfg.merger_times = 1;
    }
    if cfg.audio_pool_step == 0 {
        cfg.audio_pool_step = 5;
    }
    if cfg.audio_chunk_length == 0.0 {
        cfg.audio_chunk_length = 1.0;
    }
    if cfg.image_feature_size == 0 {
        cfg.image_feature_size = 64;
    }
    if cfg.mrope_mode.is_empty() {
        cfg.mrope_mode = "disabled".to_string();
    }
    if cfg.slice_config.is_none() {
        let patch_size = cfg
            .vision_config
            .as_ref()
            .map(|vision| vision.patch_size)
            .filter(|size| *size > 0)
            .unwrap_or(14);
        cfg.slice_config = Some(SliceHFConfig {
            patch_size,
            max_slice_nums: 1,
            scale_resolution: 448,
        });
    }
}

/// True when the config names a ZAYA architecture (`model_type: "zaya"` or
/// `ZayaForCausalLM`).
pub fn is_zaya_config(cfg: &HFConfig) -> bool {
    let text = |value: &str| value.to_ascii_lowercase().contains("zaya");
    text(&cfg.model_type) || cfg.architectures.iter().any(|arch| text(arch))
}

/// Normalises ZAYA's layer types (`hybrid` / `hybrid_sliding`), maps its
/// per-type RoPE profiles to the generic attention names, and applies the HF
/// `ZayaConfig` defaults for omitted fields.
fn finish_zaya_config(cfg: &mut HFConfig) -> Result<(), ModelError> {
    if !is_zaya_config(cfg) {
        return Ok(());
    }
    if cfg.router_hidden_size == 0 {
        cfg.router_hidden_size = 256;
    }
    if cfg.cca_time0 == 0 {
        cfg.cca_time0 = 2;
    }
    if cfg.cca_time1 == 0 {
        cfg.cca_time1 = 2;
    }
    if cfg.num_experts_per_tok == 0 {
        cfg.num_experts_per_tok = 1;
    }
    if cfg.partial_rotary_factor == 0.0 {
        cfg.partial_rotary_factor = 0.5;
    }
    if cfg.layer_types.is_empty() {
        cfg.layer_types = vec!["full_attention".to_string(); cfg.num_hidden_layers.max(0) as usize];
    } else {
        for (layer, kind) in cfg.layer_types.iter_mut().enumerate() {
            *kind = match kind.trim().to_ascii_lowercase().as_str() {
                "hybrid" | "full_attention" => "full_attention".to_string(),
                "hybrid_sliding" | "sliding_attention" => "sliding_attention".to_string(),
                other => {
                    return Err(ModelError::UnsupportedLayerType {
                        layer,
                        value: other.to_string(),
                    });
                }
            };
        }
    }

    let partial = cfg.partial_rotary_factor;
    let hybrid_theta = if cfg.rope_theta > 0.0 {
        cfg.rope_theta
    } else {
        5_000_000.0
    };
    let by_type = cfg
        .rope_parameters_by_type
        .get_or_insert_with(BTreeMap::new);
    if let Some(params) = by_type.remove("hybrid") {
        by_type
            .entry("full_attention".to_string())
            .or_insert(params);
    }
    if let Some(params) = by_type.remove("hybrid_sliding") {
        by_type
            .entry("sliding_attention".to_string())
            .or_insert(params);
    }
    let full = by_type
        .entry("full_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            rope_theta: hybrid_theta,
            partial_rotary_factor: partial,
            ..RopeParams::default()
        });
    if full.rope_theta <= 0.0 {
        full.rope_theta = hybrid_theta;
    }
    if full.partial_rotary_factor <= 0.0 {
        full.partial_rotary_factor = partial;
    }
    let sliding = by_type
        .entry("sliding_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            rope_theta: 10_000.0,
            partial_rotary_factor: partial,
            ..RopeParams::default()
        });
    if sliding.rope_theta <= 0.0 {
        sliding.rope_theta = 10_000.0;
    }
    if sliding.partial_rotary_factor <= 0.0 {
        sliding.partial_rotary_factor = partial;
    }
    Ok(())
}

/// True when the config names the Inkling-2 looped architecture.
pub fn is_inkling2_loop_config(cfg: &HFConfig) -> bool {
    let text = |value: &str| value.to_ascii_lowercase().contains("inkling2_loop");
    text(&cfg.model_type) || cfg.architectures.iter().any(|arch| text(arch))
}

/// True when `layer` names full attention in a normalized layer-type list.
pub fn is_full_attention_layer_type(layer_types: &[String], layer: usize) -> bool {
    layer_types
        .get(layer)
        .is_some_and(|kind| kind == "full_attention")
}

impl HFConfig {
    fn as_usize(value: i64) -> usize {
        usize::try_from(value).unwrap_or(0)
    }

    /// Number of looped decoder layers, `core_end - core_start`.
    pub fn loop_layers(&self) -> usize {
        Self::as_usize(self.loop_layer_index_end)
            .saturating_sub(Self::as_usize(self.loop_layer_index_start))
    }

    /// True when `layer` is inside the loop range.
    pub fn is_loop_layer(&self, layer: usize) -> bool {
        layer >= Self::as_usize(self.loop_layer_index_start)
            && layer < Self::as_usize(self.loop_layer_index_end)
    }

    /// True when the layer type is full attention. Configs that spell their
    /// types differently are normalised to `full_attention` and
    /// `sliding_attention` at load.
    pub fn is_full_attention_layer(&self, layer: usize) -> bool {
        is_full_attention_layer_type(&self.layer_types, layer)
    }
}

/// Check architecture aliases in both the root and nested `text_config`.
fn json_mentions_arch(root: &Value, needle: &str) -> bool {
    let mentions = |object: &serde_json::Map<String, Value>| {
        let names = |value: &Value| {
            value
                .as_str()
                .is_some_and(|text| text.to_ascii_lowercase().contains(needle))
        };
        object.get("model_type").is_some_and(names)
            || object
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|archs| archs.iter().any(names))
    };
    let Some(top) = root.as_object() else {
        return false;
    };
    if mentions(top) {
        return true;
    }
    top.get("text_config")
        .and_then(Value::as_object)
        .is_some_and(mentions)
}

/// Copies `from` to `to` when `to` is absent, leaving both when it is set.
fn json_alias(object: &mut serde_json::Map<String, Value>, from: &str, to: &str) {
    if object.contains_key(to) {
        return;
    }
    if let Some(value) = object.get(from).cloned() {
        object.insert(to.to_string(), value);
    }
}

/// Folds a nested `loop_config` into the flat loop fields.
fn fold_loop_config(object: &mut serde_json::Map<String, Value>) {
    let Some(Value::Object(loop_config)) = object.get("loop_config").cloned() else {
        return;
    };
    for (from, to) in [
        ("core_start", "loop_layer_index_start"),
        ("core_end", "loop_layer_index_end"),
        ("num_passes", "loop_num_passes"),
        ("gate_rank", "loop_gate_rank"),
        ("is_varloop", "is_varloop"),
    ] {
        if let Some(entry) = loop_config.get(from) {
            object
                .entry(to.to_string())
                .or_insert_with(|| entry.clone());
        }
    }
}

/// Applies the config aliases to the raw JSON, on the top level and inside
/// `text_config`.
///
/// The first group renames a field that every architecture using that spelling
/// means the same thing by. The rest are Inkling's, scoped to configs that name
/// that architecture, so no other model's `intermediate_size` or
/// `model_max_length` is reinterpreted.
fn normalize_config_aliases(root: &mut Value) {
    let inkling = json_mentions_arch(root, "inkling2_loop");
    let granite = json_mentions_arch(root, "granitemoehybrid");
    let afmoe = json_mentions_arch(root, "afmoe");
    let Some(top) = root.as_object_mut() else {
        return;
    };
    let mut text = top.get("text_config").and_then(Value::as_object).cloned();
    for object in std::iter::once(&mut *top).chain(text.as_mut()) {
        if object.get("mamba_d_head").and_then(Value::as_str) == Some("auto") {
            object.remove("mamba_d_head");
        }
        if granite {
            json_alias(object, "layers_block_type", "layer_types");
            json_alias(
                object,
                "shared_intermediate_size",
                "shared_expert_intermediate_size",
            );
        }
        json_alias(object, "routed_scaling_factor", "route_scale");
        json_alias(object, "n_routed_experts", "num_experts");
        json_alias(object, "n_shared_experts", "num_shared_experts");
        json_alias(object, "first_k_dense_replace", "num_dense_layers");
        json_alias(object, "use_gated_attention", "attn_output_gate");
        json_alias(object, "mtp_num_hidden_layers", "num_mtp_layers");
        json_alias(
            object,
            "full_attention_interval",
            "global_attn_every_n_layers",
        );
        if afmoe || inkling {
            json_alias(object, "hidden_act", "hidden_activation");
        }
        if !inkling {
            continue;
        }
        json_alias(object, "model_max_length", "max_position_embeddings");
        json_alias(object, "sconv_kernel_size", "conv_kernel_size");
        json_alias(object, "intermediate_size", "moe_intermediate_size");
        json_alias(object, "sliding_window_size", "sliding_window");
        fold_loop_config(object);
    }
    if let Some(text) = text {
        top.insert("text_config".to_string(), Value::Object(text));
    }
}

/// Fills the Inkling fields a config may omit and normalises its layer types.
fn finish_inkling_config(cfg: &mut HFConfig) -> Result<(), ModelError> {
    if !is_inkling2_loop_config(cfg) {
        return Ok(());
    }
    if cfg.layer_types.is_empty() {
        // The reference derives the list from the layer index, not from
        // `n_layers_per_attn_res_block`: every sixth layer is full.
        cfg.layer_types = (0..cfg.num_hidden_layers.max(0))
            .map(|layer| {
                if (layer + 1) % 6 == 0 {
                    "full_attention".to_string()
                } else {
                    "sliding_attention".to_string()
                }
            })
            .collect();
    } else {
        // The checkpoint spells its layer types `hybrid` / `hybrid_sliding`.
        // Everything downstream works with the generic names; any other
        // spelling is an architecture this build does not know.
        for (layer, kind) in cfg.layer_types.iter_mut().enumerate() {
            *kind = match kind.as_str() {
                "hybrid" => "full_attention".to_string(),
                "hybrid_sliding" => "sliding_attention".to_string(),
                other => {
                    return Err(ModelError::UnsupportedLayerType {
                        layer,
                        value: other.to_string(),
                    });
                }
            };
        }
    }
    if cfg.hidden_activation.is_empty() {
        cfg.hidden_activation = "silu".to_string();
    }
    Ok(())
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
    if cfg.tie_word_embeddings.is_none() {
        cfg.tie_word_embeddings = text.tie_word_embeddings;
    }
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
    fill_positive_float!(post_norm_eps);
    fill_positive_float!(qk_scale_factor);
    fill_positive_float!(output_multiplier);
    if crate::mamba::is_hybrid(cfg) {
        fill_positive_float!(embedding_multiplier);
        fill_positive_float!(lm_head_multiplier);
        fill_positive_float!(logits_scaling);
        fill_positive_float!(residual_multiplier);
        fill_positive_float!(attention_multiplier);
        fill_positive_float!(attention_in_multiplier);
        fill_positive_float!(attention_out_multiplier);
        fill_positive_float!(ssm_in_multiplier);
        fill_positive_float!(ssm_out_multiplier);
        fill_vec!(ssm_multipliers);
        fill_vec!(mlp_multipliers);
        cfg.key_multiplier = cfg.key_multiplier.or(text.key_multiplier);
        if cfg.position_embedding_type.is_empty() {
            cfg.position_embedding_type
                .clone_from(&text.position_embedding_type);
        }
        fill_positive_float!(mamba_expand);
        fill_int!(mamba_n_groups);
        fill_int!(mamba_n_heads);
        fill_int!(mamba_d_head);
        fill_int!(mamba_d_state);
        fill_int!(mamba_d_ssm);
        fill_int!(mamba_d_conv);
        fill_true!(mamba_conv_bias);
        fill_true!(mamba_proj_bias);
        fill_true!(mamba_norm_before_gate);
        fill_true!(mamba_rms_norm);
        fill_true!(mamba_use_mlp);
    }
    if cfg.layer_rope_theta.is_empty() && !text.layer_rope_theta.is_empty() {
        cfg.layer_rope_theta = text.layer_rope_theta.clone();
    }
    // Gemma 3 and Gemma 4 keep `hidden_activation` under `text_config`; missing
    // the merge left them on the SiLU default instead of gelu_pytorch_tanh.
    if cfg.hidden_activation.is_empty() && !text.hidden_activation.is_empty() {
        cfg.hidden_activation = text.hidden_activation.clone();
    }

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
    fill_int!(n_group);
    fill_int!(topk_group);
    fill_int!(n_expert);
    fill_int!(num_experts_per_tok);
    fill_int!(moe_num_experts);
    fill_int!(moe_num_experts_used);

    fill_int!(swa_num_attention_heads);
    fill_int!(swa_num_key_value_heads);
    fill_int!(swa_head_dim);
    fill_true!(is_varloop);
    fill_int!(d_rel);
    fill_int!(rel_extent);
    fill_int!(log_scaling_n_floor);
    fill_positive_float!(log_scaling_alpha);
    fill_int!(n_layers_per_attn_res_block);
    fill_int!(conv_kernel_size);
    fill_int!(loop_layer_index_start);
    fill_int!(loop_layer_index_end);
    fill_int!(loop_num_passes);
    fill_int!(loop_gate_rank);
    fill_int!(unpadded_vocab_size);
    fill_positive_float!(mlp_gate_softcap);
    fill_positive_float!(mlp_up_softcap);
    fill_positive_float!(qk_l2_clip_threshold);
    fill_positive_float!(rel_l2_clip_threshold);

    fill_int!(hc_count);
    fill_int!(hc_lowrank);
    fill_int!(num_mtp_layers);
    fill_vec!(mtp_layer_types);
    if cfg.mtp.is_none() && text.mtp.is_some() {
        cfg.mtp = text.mtp.clone();
    }
    fill_true!(mtp_use_dedicated_embeddings);
    if cfg.output_gate_type.is_empty() {
        cfg.output_gate_type = text.output_gate_type.clone();
    }
    fill_int!(shared_expert_intermediate_size);
    if cfg.eos_token_id.is_none() {
        cfg.eos_token_id = text.eos_token_id;
    }
    fill_vec!(ple_layer_ids);
    fill_int!(ple_embed_dim);
    fill_int!(ple_conv_kernel_size);
    fill_int!(ngram_size);
    fill_int!(heads_per_ngram);
    fill_int!(ngram_vocab_size_base);
    fill_int!(make_ngram_vocab_size_divisible_by);
    fill_int!(split_ngram_parts);
    fill_int!(indexer_n_heads);
    fill_int!(indexer_kv_heads);
    fill_int!(indexer_head_dim);
    fill_int!(indexer_budget);
    fill_int!(indexer_compress_ratio);
    fill_positive_float!(partial_rotary_factor);
    fill_int!(router_hidden_size);
    fill_int!(cca_time0);
    fill_int!(cca_time1);
    fill_true!(lm_head_bias);
    if cfg.single_forward.is_none() && text.single_forward.is_some() {
        cfg.single_forward = text.single_forward.clone();
    }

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
        "mrope_section",
        "mrope_interleaved",
    ];
    // When layer-type sub-objects are present, parse them into `by_type` even
    // if a stray top-level flat key such as `"rope_type": "default"` sits beside
    // them (published ZAYA checkpoints emit both).
    if object.values().any(Value::is_object) {
        let mut by_type = BTreeMap::new();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            if !value.is_object() && flat_keys.contains(&key.as_str()) {
                continue;
            }
            let params: RopeParams = serde_json::from_value(value.clone())?;
            by_type.insert(key.trim().to_lowercase(), params);
        }
        if by_type.is_empty() {
            return Ok((None, None));
        }
        return Ok((None, Some(by_type)));
    }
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
            rope_theta: max_nan_propagating(cfg.rope_theta, 1_000_000.0),
            ..RopeParams::default()
        });
    }
    let fallback_theta = cfg.rope_theta;
    let fallback_local = cfg.rope_local_base_freq;
    by_type
        .entry("full_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            rope_theta: max_nan_propagating(fallback_theta, 1_000_000.0),
            ..RopeParams::default()
        });
    by_type
        .entry("sliding_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            rope_theta: max_nan_propagating(fallback_local, 10_000.0),
            ..RopeParams::default()
        });
}

/// Fills Gemma 3's per-layer-type rope profiles the way HF's `Gemma3Config`
/// does: a legacy `rope_scaling` merges into `full_attention` only, and each
/// profile without a `rope_theta` takes the global or local base. Sliding
/// layers therefore never inherit the long-context scaling.
fn synthesize_gemma3_rope_parameters(cfg: &mut HFConfig) {
    if !is_gemma3_config(cfg) {
        return;
    }
    let global_theta = if cfg.rope_theta > 0.0 {
        cfg.rope_theta
    } else {
        1_000_000.0
    };
    let local_theta = if cfg.rope_local_base_freq > 0.0 {
        cfg.rope_local_base_freq
    } else {
        10_000.0
    };
    let legacy = cfg.rope_scaling.clone();
    let by_type = cfg
        .rope_parameters_by_type
        .get_or_insert_with(BTreeMap::new);
    let full = by_type
        .entry("full_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            ..RopeParams::default()
        });
    if let Some(legacy) = &legacy {
        merge_legacy_rope_scaling(full, legacy);
    }
    if full.rope_theta <= 0.0 {
        full.rope_theta = global_theta;
    }
    let sliding = by_type
        .entry("sliding_attention".to_string())
        .or_insert_with(|| RopeParams {
            rope_type: "default".to_string(),
            ..RopeParams::default()
        });
    if sliding.rope_theta <= 0.0 {
        sliding.rope_theta = local_theta;
    }
}

/// Overwrites each field `legacy` sets, as a Python `dict.update` would.
fn merge_legacy_rope_scaling(params: &mut RopeParams, legacy: &RopeScalingConfig) {
    fn set_str(dst: &mut String, src: &str) {
        if !src.is_empty() {
            *dst = src.to_string();
        }
    }
    fn set_f64(dst: &mut f64, src: f64) {
        if src != 0.0 {
            *dst = src;
        }
    }
    set_str(&mut params.type_field, &legacy.type_field);
    set_str(&mut params.rope_type, &legacy.rope_type);
    set_f64(&mut params.factor, legacy.factor);
    if legacy.original_max_position_embeddings != 0 {
        params.original_max_position_embeddings = legacy.original_max_position_embeddings;
    }
    set_f64(
        &mut params.partial_rotary_factor,
        legacy.partial_rotary_factor,
    );
    set_f64(&mut params.low_freq_factor, legacy.low_freq_factor);
    set_f64(&mut params.high_freq_factor, legacy.high_freq_factor);
    set_f64(&mut params.attention_factor, legacy.attention_factor);
    set_f64(&mut params.beta_fast, legacy.beta_fast);
    set_f64(&mut params.beta_slow, legacy.beta_slow);
    set_f64(&mut params.mscale, legacy.mscale);
    set_f64(&mut params.mscale_all_dim, legacy.mscale_all_dim);
    if legacy.truncate.is_some() {
        params.truncate = legacy.truncate;
    }
    set_f64(
        &mut params.llama_4_scaling_beta,
        legacy.llama_4_scaling_beta,
    );
}

/// Gemma 3 (text or multimodal), excluding Gemma 3n.
fn is_gemma3_config(cfg: &HFConfig) -> bool {
    if is_gemma3n_config(cfg) {
        return false;
    }
    let model_type = cfg.model_type.trim().to_lowercase();
    if model_type == "gemma3" || model_type == "gemma3_text" {
        return true;
    }
    cfg.architectures
        .iter()
        .any(|arch| arch.trim().to_lowercase().starts_with("gemma3for"))
}

/// Maximum of two `f64` values, propagating NaN.
fn max_nan_propagating(a: f64, b: f64) -> f64 {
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

/// Detects the architecture spec, applying Gemma embedding-multiplier and
/// LFM3-Omni token-id defaults to `cfg` in place.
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

    // Most MoE models are rejected. AFMoE, Agnes-MoE, Gemma4, Inkling,
    // LFM2-MoE, MiniCPM5-MoE, Qwen3.5-MoE, Qwen4 and ZAYA are explicit.
    if has_moe(cfg)
        && !is_agnes_moe_config(cfg)
        && !is_qwen4_config(cfg)
        && !is_qwen35_moe_config(cfg)
        && !crate::mistral5::is_mistral5_config(cfg)
        && !has_arch("afmoe")
        && !has_arch("gemma4")
        && !has_arch("granitemoehybrid")
        && !has_arch("inkling2_loop")
        && !has_arch("lfm2_moe")
        && !has_arch("lfm2moe")
        && !has_arch("minicpm5")
        && !is_minicpmo_config(cfg)
        && !has_arch("zaya")
    {
        return Err(ModelError::MoeUnsupported);
    }

    if has_arch("dspark") {
        return Err(ModelError::Dspark);
    }
    if has_arch("zaya") {
        return Ok(zaya_spec());
    }
    if has_arch("nemotron_labs_sigma") || has_arch("nemotronslabsigma") {
        apply_sigma_rope_geometry(cfg);
        return Ok(nemotron_labs_sigma_spec());
    }
    if has_arch("inkling2_loop") {
        // The spec names and inventories the tensors; `ensure_supported_arch`
        // rejects the architecture because this build has no forward for it.
        return Ok(inkling2_spec());
    }
    if has_arch("falcon_h1") || has_arch("falconh1") {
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
    if has_arch("lfm2_moe") || has_arch("lfm2moe") {
        // Must precede plain lfm: "lfm2_moe" contains "lfm".
        return Ok(lfm2_moe_spec());
    }
    if has_arch("lfm") {
        return Ok(lfm2_spec());
    }
    if has_arch("minicpm5") {
        // Covers `minicpm5_moe` and both spellings of the HF class name.
        return Ok(minicpm5_moe_spec());
    }
    if is_agnes_moe_config(cfg) {
        return Ok(agnes_moe_spec());
    }
    if is_minicpmo_config(cfg) {
        // Must precede the qwen3_5_moe arm: the wrapper's text model type is
        // `qwen3_5_moe_text`, but its tensor names live under `llm.model.`.
        return Ok(minicpmo_spec());
    }
    if is_qwen4_config(cfg) {
        return Ok(qwen4_moe_spec());
    }
    if crate::mistral5::is_mistral5_config(cfg) {
        return Ok(mistral5_spec(cfg));
    }
    if crate::dory2::is_dory2_config(cfg) {
        return Ok(dory2_spec());
    }
    if is_qwen35_moe_config(cfg) {
        // Check text-only causal-LM variant before generic `qwen3_5`.
        let text_only = model_type == "qwen3_5_moe_text"
            || (has_arch("forcausallm") && !has_arch("forconditionalgeneration"));
        return Ok(if text_only {
            qwen35_moe_spec_prefixed("model.")
        } else {
            qwen35_moe_spec()
        });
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
    if has_arch("muse_glimmer") || has_arch("museglimmer") {
        return Ok(muse_glimmer_spec());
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
        let mut spec = granite_moe_hybrid_spec();
        spec.no_rope = cfg.position_embedding_type != "rope";
        return Ok(spec);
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
