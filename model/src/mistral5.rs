//! NemoChonk / Mistral 5 (`mistral_large5`) params and tensor inventory.
//!
//! The published checkpoints ship `params.json` rather than `config.json`:
//! `dim`, `n_layers`, a `hybrid_layer_pattern` of *sublayers* and the GDP, DSA,
//! wide-residual and latent-MoE tuning in nested objects. `params_to_config`
//! folds that into the canonical `HFConfig` fields and keeps the model-specific
//! knobs in `Mistral5HFConfig`.
//!
//! A pattern character is one sublayer: `M` opens a Gated DeltaProduct block,
//! `*` opens a sparse-MQA (DSA) block, `-` attaches a dense FFN to the block
//! above it and `E` attaches a latent shortcut MoE. A block whose next
//! character is another mixer has no FFN. The consolidated checkpoint names
//! tensors by **sublayer** index (`layers.5.attention.*`), not block index, and
//! — for MoE blocks — stores the FFN on the mixer's sublayer; a dense FFN keeps
//! its own `-` sublayer. The helpers below own that mapping so the naming table
//! and the inventory cannot drift apart.

use std::borrow::Cow;

use serde_json::{Map, Value, json};

use crate::arch::HFConfig;
use crate::error::ModelError;
use crate::inventory::{LayerGeometry, TensorInventory, TensorWidth, checked_dim_mul};

/// The canonical `model_type` the converted config carries.
pub const MODEL_TYPE: &str = "mistral_large5";

/// Upper bound on routed experts accepted in config validation and inventory
/// enumeration, preventing OOM from untrusted configs.
const MAX_EXPERTS: i64 = 4096;

/// Upper bound on total enumerated expert tensors (`moe_blocks * num_experts * 4`).
const MAX_EXPERT_TENSORS: u64 = 2_000_000;

/// Which mixer a decoder block runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    /// GDP linear attention (`M`).
    LinearAttention,
    /// Sparse MQA with the DSA indexer (`*`).
    FullAttention,
}

/// Which feed-forward a decoder block carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    /// No FFN sublayer before the next mixer.
    None,
    /// Clamped squared-ReLU dense FFN (`-`).
    Dense,
    /// Latent shortcut MoE (`E`).
    Moe,
}

/// A parsed `hybrid_layer_pattern`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerPattern {
    /// One entry per decoder block.
    pub mixers: Vec<MixerKind>,
    /// One entry per decoder block.
    pub ffn: Vec<FfnKind>,
    /// The pattern position (sublayer index) of each block's mixer.
    pub mixer_sublayer: Vec<usize>,
    /// The sublayer whose tensor namespace holds the block's FFN: the `-`
    /// position for a dense FFN, the mixer position for a MoE, `None` when the
    /// block has no FFN.
    pub ffn_sublayer: Vec<Option<usize>>,
}

impl LayerPattern {
    pub fn blocks(&self) -> usize {
        self.mixers.len()
    }
}

/// Parses the sublayer string into blocks.
///
/// `n_layers` is the number of *sublayers* (`params.json`'s `n_layers`), which
/// must equal the pattern's character count; a negative value skips the check.
pub fn parse_layer_pattern(pattern: &str, n_layers: i64) -> Result<LayerPattern, ModelError> {
    let mut out = LayerPattern::default();
    let chars: Vec<char> = pattern.chars().collect();
    if n_layers >= 0 && chars.len() as i64 != n_layers {
        return Err(ModelError::Json(format!(
            "mistral5: hybrid_layer_pattern has {} sublayers but n_layers is {n_layers}",
            chars.len()
        )));
    }
    for (position, ch) in chars.iter().copied().enumerate() {
        match ch {
            'M' | '*' => {
                out.mixers.push(if ch == 'M' {
                    MixerKind::LinearAttention
                } else {
                    MixerKind::FullAttention
                });
                out.ffn.push(FfnKind::None);
                out.mixer_sublayer.push(position);
                out.ffn_sublayer.push(None);
            }
            '-' | 'E' => {
                let Some(block) = out.ffn.len().checked_sub(1) else {
                    return Err(ModelError::Json(format!(
                        "mistral5: hybrid_layer_pattern starts with a feed-forward at position {position}"
                    )));
                };
                if out.ffn[block] != FfnKind::None {
                    return Err(ModelError::Json(format!(
                        "mistral5: hybrid_layer_pattern has two feed-forwards for block {block} (position {position})"
                    )));
                }
                if ch == '-' {
                    out.ffn[block] = FfnKind::Dense;
                    out.ffn_sublayer[block] = Some(position);
                } else {
                    out.ffn[block] = FfnKind::Moe;
                    // A MoE's tensors share the mixer's sublayer namespace.
                    out.ffn_sublayer[block] = Some(out.mixer_sublayer[block]);
                }
            }
            other => {
                return Err(ModelError::Json(format!(
                    "mistral5: unexpected {other:?} at position {position} of hybrid_layer_pattern"
                )));
            }
        }
    }
    if out.mixers.is_empty() {
        return Err(ModelError::Json(
            "mistral5: hybrid_layer_pattern has no mixer".to_string(),
        ));
    }
    Ok(out)
}

/// True when a raw JSON object is a NemoChonk / Mistral 5 `params.json` (or an
/// already-converted config that names the architecture).
pub(crate) fn is_mistral5_params(root: &Value) -> bool {
    let Some(object) = root.as_object() else {
        return false;
    };
    if object
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|model_type| model_type == MODEL_TYPE)
    {
        return true;
    }
    object.get("gdp").is_some_and(Value::is_object)
        && object
            .get("hybrid_layer_pattern")
            .and_then(Value::as_str)
            .is_some_and(|pattern| !pattern.is_empty())
        && object
            .get("residual")
            .and_then(|residual| residual.get("wide_residual"))
            .is_some_and(Value::is_object)
}

/// True when a parsed config names the NemoChonk / Mistral 5 architecture.
pub fn is_mistral5_config(cfg: &HFConfig) -> bool {
    let lowered = cfg.model_type.trim().to_ascii_lowercase();
    lowered == MODEL_TYPE
        || lowered.contains("nemochonk")
        || cfg
            .architectures
            .iter()
            .any(|arch| arch.to_ascii_lowercase().contains("mistrallarge5"))
}

/// Reads a required integer from a JSON object.
fn int(object: &Map<String, Value>, key: &str) -> Result<i64, ModelError> {
    object
        .get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| ModelError::Json(format!("mistral5 params: missing integer {key:?}")))
}

/// Reads a required number from a JSON object.
fn number(object: &Map<String, Value>, key: &str) -> Result<f64, ModelError> {
    object
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| ModelError::Json(format!("mistral5 params: missing number {key:?}")))
}

/// Reads a required string from a JSON object.
fn text(object: &Map<String, Value>, key: &str) -> Result<String, ModelError> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| ModelError::Json(format!("mistral5 params: missing string {key:?}")))
}

/// Reads a nested object under `key`.
fn nested<'a>(
    parent: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a Map<String, Value>, ModelError> {
    parent
        .get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| ModelError::Json(format!("mistral5 params: missing object {key:?}")))
}

/// Expands a per-sublayer list to the full sublayer count, the way the
/// reference config accepts a repeated or comma-separated list.
fn expand_pattern(values: &[String], target: usize) -> Result<Vec<String>, ModelError> {
    if values.len() == target {
        return Ok(values.to_vec());
    }
    if values.len() == 1 {
        return Ok(vec![values[0].clone(); target]);
    }
    if target.is_multiple_of(values.len()) {
        let mut out = Vec::with_capacity(target);
        while out.len() < target {
            out.extend(values.iter().cloned());
        }
        return Ok(out);
    }
    Err(ModelError::Json(format!(
        "mistral5: pattern of {} entries cannot expand to {target} sublayers",
        values.len()
    )))
}

/// Maps the DSA `sharing` string (one entry per sublayer) to per-block modes:
/// `"F"` full indexer, `"S"` shared indexer, `"D"` indexer disabled.
pub(crate) fn index_topk_pattern(
    pattern: &LayerPattern,
    sharing: Option<&str>,
    sublayers: usize,
) -> Result<Vec<String>, ModelError> {
    if let Some(sharing) = sharing {
        let values: Vec<String> = sharing.split(',').map(str::to_string).collect();
        let expanded = expand_pattern(&values, sublayers)?;
        let mut out = Vec::with_capacity(pattern.blocks());
        for &sublayer in &pattern.mixer_sublayer {
            let mode = expanded.get(sublayer).map(String::as_str).unwrap_or("off");
            out.push(
                match mode {
                    "full" => "F",
                    "shared" => "S",
                    "off" => "D",
                    other => {
                        return Err(ModelError::Json(format!(
                            "mistral5: unknown dsa sharing mode {other:?}"
                        )));
                    }
                }
                .to_string(),
            );
        }
        return Ok(out);
    }
    Ok(pattern
        .mixers
        .iter()
        .map(|mixer| {
            match mixer {
                MixerKind::FullAttention => "F",
                MixerKind::LinearAttention => "D",
            }
            .to_string()
        })
        .collect())
}

/// Converts a raw Mistral `params.json` object into the canonical config
/// fields `HFConfig` deserialises, in place. A config that is already canonical
/// is left alone.
pub fn params_to_config(root: &mut Value) -> Result<(), ModelError> {
    if !is_mistral5_params(root) {
        return Ok(());
    }
    let Some(object) = root.as_object() else {
        return Err(ModelError::Json(
            "mistral5 params: root is not an object".to_string(),
        ));
    };
    if object.get("model_type").and_then(Value::as_str) == Some(MODEL_TYPE) {
        return Ok(());
    }

    let dim = int(object, "dim")?;
    let hidden_dim = int(object, "hidden_dim")?;
    let n_layers = int(object, "n_layers")?;
    let n_heads = int(object, "n_heads")?;
    let n_kv_heads = int(object, "n_kv_heads")?;
    let rope_theta = number(object, "rope_theta")?;
    let norm_eps = number(object, "norm_eps")?;
    let vocab_size = int(object, "vocab_size")?;
    let max_position_embeddings = int(object, "max_position_embeddings")?;
    let pattern_string = text(object, "hybrid_layer_pattern")?;

    let pattern = parse_layer_pattern(&pattern_string, n_layers)?;
    let blocks = pattern.blocks();
    let sublayers = pattern_string.chars().count();

    let gdp = nested(object, "gdp")?;
    let n_qk_heads = int(gdp, "n_qk_heads")?;
    let n_v_heads = int(gdp, "n_v_heads")?;
    let qk_head_dim = int(gdp, "qk_head_dim")?;
    let v_head_dim = int(gdp, "v_head_dim")?;
    let conv_kernel_size = int(gdp, "conv_kernel_size")?;
    let output_gate = text(gdp, "output_gate")?;
    let num_householder = int(gdp, "num_householder")?;
    let decay = nested(gdp, "decay")?;
    let decay_activation = text(decay, "activation")?;
    let decay_lower_bound = decay.get("lower_bound").and_then(Value::as_f64);

    let residual = nested(object, "residual")?;
    let wide = nested(residual, "wide_residual")?;
    let num_residuals = int(wide, "num_residuals")?;
    let retention = nested(wide, "retention")?;
    let retention_init = number(retention, "init")?;
    let max_forget = number(retention, "max_forget")?;

    let moe = nested(object, "moe")?;
    let num_experts = int(moe, "num_experts")?;
    let num_experts_per_tok = int(moe, "num_experts_per_tok")?;
    let routed_scale = number(moe, "routed_scale")?;
    let expert_hidden_dim = int(moe, "expert_hidden_dim")?;
    let num_shared_experts = int(moe, "num_shared_experts")?;
    let expert_latent_dim = int(moe, "expert_latent_dim")?;
    let shortcut_moe_pos1 = moe
        .get("shortcut_moe_pos1")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let expert_latent_rms_norm = moe
        .get("expert_latent_rms_norm")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let renorm_strategy = text(moe, "renorm_strategy")?;
    let use_load_balancing_bias = moe
        .get("use_load_balancing_bias")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let router_bias_space = text(moe, "router_bias_space")?;
    let n_group = moe
        .get("num_expert_groups")
        .and_then(Value::as_i64)
        .unwrap_or(1);
    let topk_group = moe
        .get("num_expert_groups_per_tok")
        .and_then(Value::as_i64)
        .unwrap_or(1);

    let dsa = object.get("dsa").and_then(Value::as_object);
    if let Some(d) = dsa {
        int(d, "topk")?;
        int(d, "n_heads")?;
        int(d, "head_dim")?;
    }
    let dsa_sharing = dsa
        .and_then(|d| d.get("sharing"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let index_pattern = index_topk_pattern(&pattern, dsa_sharing.as_deref(), sublayers)?;

    let mxfp8_linears = object.get("quantization").is_some_and(Value::is_object);
    let clamp_scale = number(object, "squared_relu_tanh_clamp_scale")?;
    let unemb_logits_in_fp32 = object
        .get("unemb_logits_in_fp32")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tied = object
        .get("tied_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if tied {
        return Err(ModelError::Json(
            "mistral5: tied_embeddings=true is not supported".to_string(),
        ));
    }
    if n_qk_heads != n_v_heads || output_gate != "mamba2" || decay_activation != "softplus" {
        return Err(ModelError::Json(format!(
            "mistral5: GDP requires n_qk_heads == n_v_heads, output_gate=\"mamba2\" and softplus decay, got qk={n_qk_heads} v={n_v_heads} gate={output_gate:?} decay={decay_activation:?}"
        )));
    }
    if dsa.is_some_and(|d| d.get("rope_head_dim").and_then(Value::as_i64).unwrap_or(0) != 0) {
        return Err(ModelError::Json(
            "mistral5: DSA rope_head_dim must be 0".to_string(),
        ));
    }

    let layer_types: Vec<String> = pattern
        .mixers
        .iter()
        .map(|mixer| match mixer {
            MixerKind::LinearAttention => "linear_attention".to_string(),
            MixerKind::FullAttention => "full_attention".to_string(),
        })
        .collect();
    let ffn_types: Vec<String> = pattern
        .ffn
        .iter()
        .map(|ffn| match ffn {
            FfnKind::None => "none".to_string(),
            FfnKind::Dense => "dense".to_string(),
            FfnKind::Moe => "moe".to_string(),
        })
        .collect();

    let vision = object
        .get("vision_encoder")
        .and_then(Value::as_object)
        .cloned();
    let mtp = object.get("mtp").and_then(Value::as_object).cloned();

    let converted_vision = vision.as_ref().map(|vision| {
        json!({
            "hidden_size": vision.get("hidden_size").cloned().unwrap_or(Value::Null),
            "intermediate_size": vision.get("intermediate_size").cloned().unwrap_or(Value::Null),
            "num_hidden_layers": vision.get("num_hidden_layers").cloned().unwrap_or(Value::Null),
            "num_attention_heads": vision.get("num_attention_heads").cloned().unwrap_or(Value::Null),
            "num_channels": vision.get("num_channels").cloned().unwrap_or(Value::Null),
            "patch_size": vision.get("patch_size").cloned().unwrap_or(Value::Null),
            "image_size": vision.get("image_size").cloned().unwrap_or(Value::Null),
            "spatial_merge_size": vision.get("spatial_merge_size").cloned().unwrap_or(Value::Null),
            "image_token_id": vision.get("image_token_id").cloned().unwrap_or(Value::Null),
            "image_break_token_id": vision.get("image_break_token_id").cloned().unwrap_or(Value::Null),
            "image_end_token_id": vision.get("image_end_token_id").cloned().unwrap_or(Value::Null),
            "rope_theta": vision.get("rope_theta").cloned().unwrap_or(Value::Null),
            "add_pre_mm_projector_layer_norm": vision.get("add_pre_mm_projector_layer_norm").cloned().unwrap_or(Value::Null),
            "adapter_bias": vision.get("adapter_bias").cloned().unwrap_or(Value::Null),
            "projector_gelu_tanh_approximate": vision.get("projector_gelu_tanh_approximate").cloned().unwrap_or(Value::Null),
            "max_image_size": vision.get("max_image_size").cloned().unwrap_or(Value::Null),
            "rope_parameters": {"rope_type": "default", "rope_theta": vision.get("rope_theta").cloned().unwrap_or(Value::Null)},
        })
    });
    let converted_mtp = mtp.as_ref().map(|mtp| {
        json!({
            "n_layers": mtp.get("n_layers").cloned().unwrap_or(Value::Null),
            "depth": mtp.get("depth").cloned().unwrap_or(Value::Null),
            "target_activation_layers": mtp.get("target_activation_layers").cloned().unwrap_or(Value::Null),
            "norm_strategy": mtp.get("norm_strategy").cloned().unwrap_or(Value::Null),
            "is_moe": mtp.get("is_moe").cloned().unwrap_or(Value::Null),
            "shortcut_moe": mtp.get("shortcut_moe").cloned().unwrap_or(Value::Null),
            "dsa": mtp.get("dsa").cloned().unwrap_or(Value::Null),
        })
    });
    let converted_dsa = dsa.map(|d| {
        json!({
            "topk": d.get("topk").cloned().unwrap_or(Value::Null),
            "n_heads": d.get("n_heads").cloned().unwrap_or(Value::Null),
            "head_dim": d.get("head_dim").cloned().unwrap_or(Value::Null),
            "rope_head_dim": d.get("rope_head_dim").cloned().unwrap_or(Value::Null),
            "match_nope": d.get("match_nope").cloned().unwrap_or(Value::Null),
            "ssmax_scaling": d.get("ssmax_scaling").cloned().unwrap_or(Value::Null),
            "norm_eps": d.get("norm_eps").cloned().unwrap_or(Value::Null),
            "fp8_indexer": d.get("fp8_indexer").cloned().unwrap_or(Value::Null),
            "fp8_kv_cache": d.get("fp8_kv_cache").cloned().unwrap_or(Value::Null),
            "sharing": d.get("sharing").cloned().unwrap_or(Value::Null),
        })
    });

    let Some(object) = root.as_object_mut() else {
        return Err(ModelError::Json(
            "mistral5 params: root is not an object".to_string(),
        ));
    };
    object.insert("model_type".to_string(), json!(MODEL_TYPE));
    object.insert(
        "architectures".to_string(),
        json!(["MistralLarge5ForConditionalGeneration"]),
    );
    object.insert("hidden_size".to_string(), json!(dim));
    object.insert("intermediate_size".to_string(), json!(hidden_dim));
    object.insert("num_attention_heads".to_string(), json!(n_heads));
    object.insert("num_key_value_heads".to_string(), json!(n_kv_heads));
    object.insert("rms_norm_eps".to_string(), json!(norm_eps));
    object.insert("tie_word_embeddings".to_string(), json!(false));
    object.insert("hidden_activation".to_string(), json!("clamped_relu2"));
    object.insert("num_hidden_layers".to_string(), json!(blocks));
    object.insert("layer_types".to_string(), json!(layer_types));
    object.insert("ffn_layer_types".to_string(), json!(ffn_types));
    object.insert("num_experts".to_string(), json!(num_experts));
    object.insert(
        "num_experts_per_tok".to_string(),
        json!(num_experts_per_tok),
    );
    object.insert(
        "moe_intermediate_size".to_string(),
        json!(expert_hidden_dim),
    );
    object.insert("num_shared_experts".to_string(), json!(num_shared_experts));
    object.insert("route_scale".to_string(), json!(routed_scale));
    object.insert("n_group".to_string(), json!(n_group));
    object.insert("topk_group".to_string(), json!(topk_group));
    object.insert(
        "use_expert_bias".to_string(),
        json!(use_load_balancing_bias),
    );
    object.insert("norm_topk_prob".to_string(), json!(true));
    object.insert("scoring_func".to_string(), json!("sigmoid"));
    object.insert("rope_theta".to_string(), json!(rope_theta));
    object.insert("vocab_size".to_string(), json!(vocab_size));
    object.insert(
        "max_position_embeddings".to_string(),
        json!(max_position_embeddings),
    );
    object.insert("linear_num_key_heads".to_string(), json!(n_qk_heads));
    object.insert("linear_num_value_heads".to_string(), json!(n_v_heads));
    object.insert("linear_key_head_dim".to_string(), json!(qk_head_dim));
    object.insert("linear_value_head_dim".to_string(), json!(v_head_dim));
    object.insert("linear_num_householder".to_string(), json!(num_householder));
    object.insert(
        "linear_conv_kernel_dim".to_string(),
        json!(conv_kernel_size),
    );
    if let Some(converted_vision) = &converted_vision {
        object.insert("vision_config".to_string(), converted_vision.clone());
        if let Some(image_token_id) = vision
            .as_ref()
            .and_then(|v| v.get("image_token_id"))
            .cloned()
        {
            object.insert("image_token_id".to_string(), image_token_id);
        }
        let downsample_factor = vision
            .as_ref()
            .and_then(|v| v.get("spatial_merge_size"))
            .and_then(Value::as_i64)
            .unwrap_or(2);
        object.insert("downsample_factor".to_string(), json!(downsample_factor));
    }

    let mut mistral5 = Map::new();
    mistral5.insert("hybrid_layer_pattern".to_string(), json!(pattern_string));
    mistral5.insert("num_residual_streams".to_string(), json!(num_residuals));
    mistral5.insert("wide_residual_max_forget".to_string(), json!(max_forget));
    mistral5.insert(
        "wide_residual_retention_init".to_string(),
        json!(retention_init),
    );
    mistral5.insert("linear_num_householder".to_string(), json!(num_householder));
    mistral5.insert(
        "linear_decay_lower_bound".to_string(),
        json!(decay_lower_bound),
    );
    mistral5.insert("moe_latent_size".to_string(), json!(expert_latent_dim));
    mistral5.insert("moe_shortcut_pos1".to_string(), json!(shortcut_moe_pos1));
    mistral5.insert(
        "moe_expert_latent_rms_norm".to_string(),
        json!(expert_latent_rms_norm),
    );
    mistral5.insert(
        "moe_router_bias_space".to_string(),
        json!(router_bias_space),
    );
    mistral5.insert("moe_renorm_strategy".to_string(), json!(renorm_strategy));
    mistral5.insert("activ_tanh_clamp_scale".to_string(), json!(clamp_scale));
    mistral5.insert(
        "unemb_logits_in_fp32".to_string(),
        json!(unemb_logits_in_fp32),
    );
    mistral5.insert("mxfp8_linears".to_string(), json!(mxfp8_linears));
    mistral5.insert("dsa".to_string(), converted_dsa.unwrap_or(Value::Null));
    mistral5.insert("index_topk_pattern".to_string(), json!(index_pattern));
    mistral5.insert(
        "vision".to_string(),
        converted_vision.unwrap_or(Value::Null),
    );
    mistral5.insert("mtp".to_string(), converted_mtp.unwrap_or(Value::Null));
    object.insert("mistral5".to_string(), Value::Object(mistral5));
    Ok(())
}

/// The per-block sublayer indices the naming table's closures need.
pub(crate) fn sublayer_map(cfg: &HFConfig) -> (Vec<usize>, Vec<Option<usize>>) {
    match ParsedTower::open(cfg) {
        Ok(parsed) => (parsed.pattern.mixer_sublayer, parsed.pattern.ffn_sublayer),
        Err(_) => (Vec::new(), Vec::new()),
    }
}

/// Precomputed pattern and O(1) sublayer-to-block lookup tables.
#[derive(Clone, Debug)]
struct ParsedTower {
    hybrid_layer_pattern: String,
    num_hidden_layers: i64,
    pattern: LayerPattern,
    mixer_block_by_sublayer: Vec<Option<usize>>,
    dense_block_by_sublayer: Vec<Option<usize>>,
}

impl ParsedTower {
    fn open(cfg: &HFConfig) -> Result<Self, String> {
        let mistral5 = cfg
            .mistral5
            .as_ref()
            .ok_or_else(|| "mistral5: config has no mistral5 block".to_string())?;
        let pattern = parse_layer_pattern(&mistral5.hybrid_layer_pattern, -1)
            .map_err(|err| err.to_string())?;
        if cfg.num_hidden_layers < 0 || pattern.blocks() != cfg.num_hidden_layers as usize {
            return Err(format!(
                "mistral5: pattern has {} blocks but num_hidden_layers is {}",
                pattern.blocks(),
                cfg.num_hidden_layers
            ));
        }
        if cfg.ffn_layer_types.len() != pattern.blocks() {
            return Err(format!(
                "mistral5: {} ffn_layer_types for {} blocks",
                cfg.ffn_layer_types.len(),
                pattern.blocks()
            ));
        }
        let sublayers = mistral5.hybrid_layer_pattern.chars().count();
        let mut mixer_block_by_sublayer = vec![None; sublayers];
        for (block, &sublayer) in pattern.mixer_sublayer.iter().enumerate() {
            mixer_block_by_sublayer[sublayer] = Some(block);
        }
        let mut dense_block_by_sublayer = vec![None; sublayers];
        for (block, sublayer) in pattern.ffn_sublayer.iter().enumerate() {
            if pattern.ffn[block] == FfnKind::Dense
                && let Some(sub) = *sublayer
            {
                dense_block_by_sublayer[sub] = Some(block);
            }
        }
        Ok(Self {
            hybrid_layer_pattern: mistral5.hybrid_layer_pattern.clone(),
            num_hidden_layers: cfg.num_hidden_layers,
            pattern,
            mixer_block_by_sublayer,
            dense_block_by_sublayer,
        })
    }

    fn matches(&self, cfg: &HFConfig) -> bool {
        cfg.mistral5.as_ref().is_some_and(|m| {
            m.hybrid_layer_pattern == self.hybrid_layer_pattern
                && cfg.num_hidden_layers == self.num_hidden_layers
                && cfg.ffn_layer_types.len() == self.pattern.blocks()
        })
    }
}

/// A view of a NemoChonk text tower: the resolved pattern plus the config.
pub(crate) struct Tower<'a> {
    pub(crate) cfg: &'a HFConfig,
    parsed: &'a ParsedTower,
}

impl<'a> Tower<'a> {
    fn new(cfg: &'a HFConfig, parsed: &'a ParsedTower) -> Self {
        Self { cfg, parsed }
    }

    fn pattern(&self) -> &LayerPattern {
        &self.parsed.pattern
    }

    fn mistral5(&self) -> &crate::arch::Mistral5HFConfig {
        // `ParsedTower::open` / `matches` proved the block exists.
        self.cfg
            .mistral5
            .as_ref()
            .expect("mistral5 block was checked before constructing Tower")
    }

    /// Whether the linear weights carry `qscale_weight` companions.
    fn has_qscale(&self) -> bool {
        self.mistral5().mxfp8_linears
    }

    /// Whether the block's DSA layer has an indexer (`F` or `S`).
    fn has_indexer(&self, block: usize) -> bool {
        self.mistral5()
            .index_topk_pattern
            .get(block)
            .is_some_and(|mode| mode == "F" || mode == "S")
    }

    /// The block whose mixer lives on `sublayer`.
    fn block_for_mixer(&self, sublayer: usize) -> Option<usize> {
        self.parsed
            .mixer_block_by_sublayer
            .get(sublayer)
            .copied()
            .flatten()
    }

    /// The block whose dense FFN lives on `sublayer`.
    fn block_for_dense(&self, sublayer: usize) -> Option<usize> {
        self.parsed
            .dense_block_by_sublayer
            .get(sublayer)
            .copied()
            .flatten()
    }
}

fn u64_of(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64, String> {
    checked_dim_mul("mistral5", a, b, what)
}

fn h(cfg: &HFConfig) -> u64 {
    u64_of(cfg.hidden_size)
}

fn streams(cfg: &HFConfig) -> u64 {
    cfg.mistral5
        .as_ref()
        .map(|m| u64_of(m.num_residual_streams))
        .unwrap_or(0)
}

fn qscale(rows: u64, cols: u64) -> Vec<u64> {
    vec![rows, cols.div_ceil(32)]
}

/// GDP weight widths derived from the config.
struct GdpDims {
    q_rows: u64,
    k_rows: u64,
    v_rows: u64,
    out: u64,
    heads: u64,
    beta_rows: u64,
    conv: u64,
}

impl GdpDims {
    fn of(cfg: &HFConfig) -> Result<Self, String> {
        let heads = u64_of(cfg.linear_num_key_heads);
        let qk_dim = u64_of(cfg.linear_key_head_dim);
        let v_dim = u64_of(cfg.linear_value_head_dim);
        let v_heads = u64_of(cfg.linear_num_value_heads);
        let householder = cfg
            .mistral5
            .as_ref()
            .map(|m| u64_of(m.linear_num_householder))
            .unwrap_or(0);
        let conv = u64_of(cfg.linear_conv_kernel_dim);
        let q_rows = checked_mul(heads, qk_dim, "gdp q_rows")?;
        let k_rows = checked_mul(q_rows, householder, "gdp k_rows")?;
        let out = checked_mul(v_heads, v_dim, "gdp out")?;
        let v_rows = checked_mul(out, householder, "gdp v_rows")?;
        let beta_rows = checked_mul(heads, householder, "gdp w_beta")?;
        Ok(Self {
            q_rows,
            k_rows,
            v_rows,
            out,
            heads,
            beta_rows,
            conv,
        })
    }
}

/// DSA widths derived from the config (or resolved `LayerGeometry` when present).
struct DsaDims {
    q_rows: u64,
    kv_rows: u64,
    idx_heads: u64,
    idx_dim: u64,
    idx_q_rows: u64,
}

impl DsaDims {
    fn of(cfg: &HFConfig, layer: Option<&LayerGeometry>) -> Result<Self, String> {
        let (heads, kv_heads, head_dim) = match layer {
            Some(g) => (
                g.heads as u64,
                (g.kv_heads as u64).max(1),
                g.head_dim as u64,
            ),
            None => (
                u64_of(cfg.num_attention_heads),
                u64_of(cfg.num_key_value_heads.max(1)),
                u64_of(cfg.head_dim),
            ),
        };
        let q_rows = checked_mul(heads, head_dim, "dsa q_rows")?;
        let kv_rows = checked_mul(kv_heads, head_dim, "dsa kv_rows")?;
        let dsa = cfg.mistral5.as_ref().and_then(|m| m.dsa.as_ref());
        let idx_heads = u64_of(dsa.map(|d| d.n_heads).unwrap_or(0));
        let idx_dim = u64_of(dsa.map(|d| d.head_dim).unwrap_or(0));
        let idx_q_rows = checked_mul(idx_heads, idx_dim, "dsa indexer wq_b")?;
        Ok(Self {
            q_rows,
            kv_rows,
            idx_heads,
            idx_dim,
            idx_q_rows,
        })
    }
}

fn ffn_widths(cfg: &HFConfig) -> (u64, u64) {
    let expert_hidden = u64_of(cfg.moe_intermediate_size);
    let intermediate = u64_of(cfg.intermediate_size.value());
    (intermediate, expert_hidden)
}

fn latent_size(cfg: &HFConfig) -> u64 {
    cfg.mistral5
        .as_ref()
        .map(|m| u64_of(m.moe_latent_size))
        .unwrap_or(0)
}

fn check_expert_bounds(pattern: &LayerPattern, num_experts: i64) -> Result<(), String> {
    if num_experts <= 0 {
        return Err("mistral5: config has no routed experts".to_string());
    }
    if num_experts > MAX_EXPERTS {
        return Err(format!(
            "mistral5: num_experts {num_experts} exceeds maximum {MAX_EXPERTS}"
        ));
    }
    let moe_blocks = pattern
        .ffn
        .iter()
        .filter(|kind| **kind == FfnKind::Moe)
        .count() as u64;
    let total = moe_blocks
        .checked_mul(num_experts as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "mistral5: expert tensor count overflow".to_string())?;
    if total > MAX_EXPERT_TENSORS {
        return Err(format!(
            "mistral5: {total} expert tensors exceeds maximum {MAX_EXPERT_TENSORS}"
        ));
    }
    Ok(())
}

/// Text-tower tensor inventory for NemoChonk / Mistral 5.
#[derive(Clone, Debug, Default)]
pub struct Mistral5Inventory {
    cached: Option<ParsedTower>,
}

impl Mistral5Inventory {
    /// Precomputes the parsed pattern and sublayer lookup tables for `cfg`.
    pub fn from_config(cfg: &HFConfig) -> Self {
        Self {
            cached: ParsedTower::open(cfg).ok(),
        }
    }

    fn resolve<'a>(&'a self, cfg: &HFConfig) -> Result<Cow<'a, ParsedTower>, String> {
        if let Some(cached) = &self.cached
            && cached.matches(cfg)
        {
            return Ok(Cow::Borrowed(cached));
        }
        ParsedTower::open(cfg).map(Cow::Owned)
    }
}

impl TensorInventory for Mistral5Inventory {
    fn tensor_names(&self, cfg: &HFConfig) -> Vec<String> {
        let Ok(parsed) = self.resolve(cfg) else {
            return Vec::new();
        };
        let tower = Tower::new(cfg, &parsed);
        collect_text_names(&tower, None).unwrap_or_default()
    }

    fn container_tensor_names(
        &self,
        cfg: &HFConfig,
        has_tensor: &dyn Fn(&str) -> bool,
    ) -> Vec<String> {
        let Ok(parsed) = self.resolve(cfg) else {
            return Vec::new();
        };
        let tower = Tower::new(cfg, &parsed);
        collect_text_names(&tower, Some(has_tensor)).unwrap_or_default()
    }

    fn expected_shape(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
        name: &str,
        width: TensorWidth,
    ) -> Result<Vec<u64>, String> {
        let parsed = self.resolve(cfg)?;
        let tower = Tower::new(cfg, &parsed);
        shape_of(&tower, layers, name, width)
    }

    fn validate_config(&self, cfg: &HFConfig) -> Result<(), String> {
        let mistral5 = cfg
            .mistral5
            .as_ref()
            .ok_or_else(|| "mistral5: config has no mistral5 block".to_string())?;
        let parsed = self.resolve(cfg)?;
        let tower = Tower::new(cfg, &parsed);
        check_expert_bounds(tower.pattern(), cfg.num_experts)?;
        if cfg.hidden_size <= 0 {
            return Err("mistral5: hidden_size must be positive".to_string());
        }
        if cfg.vocab_size <= 0 {
            return Err("mistral5: vocab_size must be positive".to_string());
        }
        if cfg.moe_intermediate_size <= 0 {
            return Err("mistral5: moe_intermediate_size must be positive".to_string());
        }
        if cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 {
            return Err(
                "mistral5: num_attention_heads and num_key_value_heads must be positive"
                    .to_string(),
            );
        }
        if cfg.num_shared_experts < 0 || cfg.num_shared_experts > 1 {
            return Err(format!(
                "mistral5: num_shared_experts must be 0 or 1, got {}",
                cfg.num_shared_experts
            ));
        }
        if mistral5.num_residual_streams <= 0 {
            return Err("mistral5: num_residual_streams must be positive".to_string());
        }
        if mistral5
            .linear_decay_lower_bound
            .is_some_and(|v| !((v as f32).is_finite() && v <= 0.0))
        {
            return Err(
                "mistral5: GDP log decay lower bound must be finite and non-positive".to_string(),
            );
        }
        if mistral5.moe_latent_size <= 0 {
            return Err("mistral5: moe_latent_size must be positive".to_string());
        }
        if mistral5.moe_latent_size % 2 != 0 || cfg.moe_intermediate_size % 2 != 0 {
            return Err(
                "mistral5: moe_latent_size and moe_intermediate_size must be even for MXFP4"
                    .to_string(),
            );
        }
        if cfg.linear_num_key_heads <= 0
            || cfg.linear_num_value_heads <= 0
            || cfg.linear_key_head_dim <= 0
            || cfg.linear_value_head_dim <= 0
            || cfg.linear_conv_kernel_dim <= 0
            || mistral5.linear_num_householder <= 0
        {
            return Err("mistral5: GDP dimensions must be positive".to_string());
        }
        let dsa = mistral5
            .dsa
            .as_ref()
            .ok_or_else(|| "mistral5: config has no dsa block".to_string())?;
        if (0..tower.pattern().blocks()).any(|block| tower.has_indexer(block))
            && (dsa.n_heads <= 0 || dsa.head_dim <= 0)
        {
            return Err(
                "mistral5: DSA indexer n_heads and head_dim must be positive when enabled"
                    .to_string(),
            );
        }
        if !cfg.rope_theta.is_finite()
            || cfg.rope_theta <= 0.0
            || cfg.head_dim <= 0
            || cfg.intermediate_size.value() <= 0
        {
            return Err(
                "mistral5: rope_theta, head_dim and intermediate_size must be set".to_string(),
            );
        }
        GdpDims::of(cfg)?;
        DsaDims::of(cfg, None)?;
        Ok(())
    }

    fn refuses_unlisted(&self, _cfg: &HFConfig, name: &str) -> bool {
        name.starts_with("layers.")
            || name == "tok_embeddings.weight"
            || name == "norm.weight"
            || name == "output.weight"
            || name == "wide_residual_readout.read_logit"
    }

    fn is_expert_tensor(&self, _cfg: &HFConfig, name: &str) -> bool {
        name.contains(".experts.") && (name.ends_with(".w1.weight") || name.ends_with(".w2.weight"))
    }
}

/// The complete list of text-tower tensor names a checkpoint or packed MCF
/// container stores. When `has_tensor` is `Some`, stacked `experts.w{1,2}.weight`
/// replace unstacked per-expert shards when present, and `.qscale_weight` /
/// `.weight_scale` companions are included only if present in the container.
fn collect_text_names(
    tower: &Tower,
    has_tensor: Option<&dyn Fn(&str) -> bool>,
) -> Result<Vec<String>, String> {
    let cfg = tower.cfg;
    let pattern = tower.pattern();
    let push_optional = |names: &mut Vec<String>, name: String| {
        if has_tensor.is_none_or(|has| has(&name)) {
            names.push(name);
        }
    };
    check_expert_bounds(pattern, cfg.num_experts)?;
    if cfg.num_shared_experts < 0 || cfg.num_shared_experts > 1 {
        return Err(format!(
            "mistral5: num_shared_experts must be 0 or 1, got {}",
            cfg.num_shared_experts
        ));
    }
    let mut names = vec![
        "norm.weight".to_string(),
        "output.weight".to_string(),
        "tok_embeddings.weight".to_string(),
        "wide_residual_readout.read_logit".to_string(),
    ];
    for block in 0..pattern.blocks() {
        let mixer_sub = pattern.mixer_sublayer[block];
        let base = format!("layers.{mixer_sub}");
        names.push(format!("{base}.attention_norm.weight"));
        for leaf in [
            "attention_connection.reader.read_logit",
            "attention_connection.writer.write_logit",
            "attention_connection.writer.discount.retention_logit",
        ] {
            names.push(format!("{base}.{leaf}"));
        }
        match pattern.mixers[block] {
            MixerKind::LinearAttention => {
                for leaf in [
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                    "attention.wo.weight",
                    "attention.wo_gate.weight",
                    "attention.w_beta.weight",
                    "attention.w_decay.weight",
                    "attention.decay.A_log",
                    "attention.decay.dt_bias",
                    "attention.q_conv1d.weight",
                    "attention.k_conv1d.weight",
                    "attention.v_conv1d.weight",
                    "attention.o_norm.weight",
                ] {
                    names.push(format!("{base}.{leaf}"));
                }
            }
            MixerKind::FullAttention => {
                for leaf in [
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                    "attention.wo.weight",
                ] {
                    names.push(format!("{base}.{leaf}"));
                }
                if tower.has_qscale() {
                    for leaf in [
                        "attention.wq.qscale_weight",
                        "attention.wk.qscale_weight",
                        "attention.wv.qscale_weight",
                        "attention.wo.qscale_weight",
                    ] {
                        push_optional(&mut names, format!("{base}.{leaf}"));
                    }
                }
                if tower.has_indexer(block) {
                    for leaf in [
                        "attention.indexer.wq_b.weight",
                        "attention.indexer.wk.weight",
                        "attention.indexer.k_norm.weight",
                        "attention.indexer.k_norm.bias",
                        "attention.indexer.q_input_norm.weight",
                        "attention.indexer.q_input_norm.bias",
                        "attention.indexer.weights_proj.weight",
                    ] {
                        names.push(format!("{base}.{leaf}"));
                    }
                    if tower.has_qscale() {
                        push_optional(
                            &mut names,
                            format!("{base}.attention.indexer.wq_b.qscale_weight"),
                        );
                    }
                }
            }
        }
        let Some(ffn_sub) = pattern.ffn_sublayer[block] else {
            continue;
        };
        let ffn_base = format!("layers.{ffn_sub}");
        names.push(format!("{ffn_base}.ffn_norm.weight"));
        for leaf in [
            "ffn_connection.reader.read_logit",
            "ffn_connection.writer.write_logit",
            "ffn_connection.writer.discount.retention_logit",
        ] {
            names.push(format!("{ffn_base}.{leaf}"));
        }
        match pattern.ffn[block] {
            FfnKind::Dense => {
                for leaf in ["ffn.ffn.w1.weight", "ffn.ffn.w2.weight"] {
                    names.push(format!("{ffn_base}.{leaf}"));
                }
                if tower.has_qscale() {
                    for leaf in ["ffn.ffn.w1.qscale_weight", "ffn.ffn.w2.qscale_weight"] {
                        push_optional(&mut names, format!("{ffn_base}.{leaf}"));
                    }
                }
            }
            FfnKind::Moe => {
                for leaf in [
                    "gate.weight",
                    "router_biases",
                    "routed_expert_down_proj.weight",
                    "routed_expert_up_proj.weight",
                    "routed_expert_norm.weight",
                    "shortcut_moe_pre_norm.weight",
                    "shortcut_moe_reader.read_logit",
                ] {
                    names.push(format!("{ffn_base}.{leaf}"));
                }
                if cfg.num_shared_experts == 1 {
                    for leaf in ["shared_experts.w1.weight", "shared_experts.w2.weight"] {
                        names.push(format!("{ffn_base}.{leaf}"));
                    }
                    if tower.has_qscale() {
                        for leaf in [
                            "shared_experts.w1.qscale_weight",
                            "shared_experts.w2.qscale_weight",
                        ] {
                            push_optional(&mut names, format!("{ffn_base}.{leaf}"));
                        }
                    }
                }
                let stacked_w1 = format!("{ffn_base}.experts.w1.weight");
                let stacked_w2 = format!("{ffn_base}.experts.w2.weight");
                if has_tensor.is_some_and(|has| has(&stacked_w1) || has(&stacked_w2)) {
                    names.push(stacked_w1);
                    names.push(stacked_w2);
                } else {
                    for expert in 0..cfg.num_experts {
                        names.push(format!("{ffn_base}.experts.{expert}.w1.weight"));
                        push_optional(
                            &mut names,
                            format!("{ffn_base}.experts.{expert}.w1.weight_scale"),
                        );
                        names.push(format!("{ffn_base}.experts.{expert}.w2.weight"));
                        push_optional(
                            &mut names,
                            format!("{ffn_base}.experts.{expert}.w2.weight_scale"),
                        );
                    }
                }
            }
            FfnKind::None => {}
        }
    }
    names.sort();
    names.dedup();
    Ok(names)
}

/// Validates and expands one pipeline tensor's shape.
fn shape_of(
    tower: &Tower,
    layers: &[LayerGeometry],
    name: &str,
    width: TensorWidth,
) -> Result<Vec<u64>, String> {
    let cfg = tower.cfg;
    let hidden = h(cfg);
    let s = streams(cfg);
    let (intermediate, _) = ffn_widths(cfg);
    let vocab = u64_of(cfg.vocab_size);

    match name {
        "tok_embeddings.weight" | "output.weight" => return Ok(vec![vocab, hidden]),
        "norm.weight" => return Ok(vec![hidden]),
        "wide_residual_readout.read_logit" => return Ok(vec![s]),
        _ => {}
    }

    let rest = name
        .strip_prefix("layers.")
        .ok_or_else(|| format!("mistral5: unknown tensor {name}"))?;
    let (sub_text, tail) = rest
        .split_once('.')
        .ok_or_else(|| format!("mistral5: malformed layer tensor {name}"))?;
    let sublayer: usize = sub_text
        .parse()
        .map_err(|_| format!("mistral5: malformed sublayer index in {name}"))?;
    if tail.ends_with("qscale_weight") && !tower.has_qscale() {
        return Err(format!(
            "mistral5: {name} has no qscale_weight in this checkpoint"
        ));
    }

    // The mixer namespace takes priority: a MoE block reuses the same sublayer.
    if let Some(block) = tower.block_for_mixer(sublayer) {
        let hidden_shape = vec![hidden];
        let shape = match tail {
            "attention_norm.weight" => hidden_shape,
            "attention_connection.reader.read_logit"
            | "attention_connection.writer.write_logit"
            | "attention_connection.writer.discount.retention_logit" => vec![s],
            _ => match tower.pattern().mixers[block] {
                MixerKind::LinearAttention => {
                    let gdp = GdpDims::of(cfg)?;
                    match tail {
                        "attention.wq.weight" => vec![gdp.q_rows, hidden],
                        "attention.wk.weight" => vec![gdp.k_rows, hidden],
                        "attention.wv.weight" => vec![gdp.v_rows, hidden],
                        "attention.wo.weight" => vec![hidden, gdp.out],
                        "attention.wo_gate.weight" => vec![gdp.out, hidden],
                        "attention.w_beta.weight" => vec![gdp.beta_rows, hidden],
                        "attention.w_decay.weight" => vec![gdp.heads, hidden],
                        "attention.decay.A_log" | "attention.decay.dt_bias" => vec![gdp.heads],
                        "attention.q_conv1d.weight" => vec![gdp.q_rows, gdp.conv],
                        "attention.k_conv1d.weight" => vec![gdp.k_rows, gdp.conv],
                        "attention.v_conv1d.weight" => vec![gdp.v_rows, gdp.conv],
                        "attention.o_norm.weight" => vec![gdp.out],
                        other => {
                            return moe_or_error(tower, block, other, name, width);
                        }
                    }
                }
                MixerKind::FullAttention => {
                    let dsa = DsaDims::of(cfg, layers.get(block))?;
                    match tail {
                        "attention.wq.weight" => vec![dsa.q_rows, hidden],
                        "attention.wk.weight" | "attention.wv.weight" => vec![dsa.kv_rows, hidden],
                        "attention.wo.weight" => vec![hidden, dsa.q_rows],
                        "attention.wq.qscale_weight" => qscale(dsa.q_rows, hidden),
                        "attention.wk.qscale_weight" | "attention.wv.qscale_weight" => {
                            qscale(dsa.kv_rows, hidden)
                        }
                        "attention.wo.qscale_weight" => qscale(hidden, dsa.q_rows),
                        "attention.indexer.wq_b.weight" if tower.has_indexer(block) => {
                            vec![dsa.idx_q_rows, hidden]
                        }
                        "attention.indexer.wq_b.qscale_weight" if tower.has_indexer(block) => {
                            qscale(dsa.idx_q_rows, hidden)
                        }
                        "attention.indexer.wk.weight" if tower.has_indexer(block) => {
                            vec![dsa.idx_dim, hidden]
                        }
                        "attention.indexer.k_norm.weight" | "attention.indexer.k_norm.bias"
                            if tower.has_indexer(block) =>
                        {
                            vec![dsa.idx_dim]
                        }
                        "attention.indexer.q_input_norm.weight"
                        | "attention.indexer.q_input_norm.bias"
                            if tower.has_indexer(block) =>
                        {
                            vec![hidden]
                        }
                        "attention.indexer.weights_proj.weight" if tower.has_indexer(block) => {
                            vec![dsa.idx_heads, hidden]
                        }
                        other => {
                            return moe_or_error(tower, block, other, name, width);
                        }
                    }
                }
            },
        };
        return Ok(shape);
    }

    if tower.block_for_dense(sublayer).is_some() {
        let shape = match tail {
            "ffn_norm.weight" => vec![hidden],
            "ffn_connection.reader.read_logit"
            | "ffn_connection.writer.write_logit"
            | "ffn_connection.writer.discount.retention_logit" => vec![s],
            "ffn.ffn.w1.weight" => vec![intermediate, hidden],
            "ffn.ffn.w1.qscale_weight" => qscale(intermediate, hidden),
            "ffn.ffn.w2.weight" => vec![hidden, intermediate],
            "ffn.ffn.w2.qscale_weight" => qscale(hidden, intermediate),
            _ => return Err(format!("mistral5: unknown dense-FFN tensor {name}")),
        };
        return Ok(shape);
    }

    Err(format!("mistral5: unknown tensor {name}"))
}

/// Shapes the MoE FFN tensors that share a mixer sublayer, or reports an
/// unknown tensor.
fn moe_or_error(
    tower: &Tower,
    block: usize,
    tail: &str,
    full_name: &str,
    width: TensorWidth,
) -> Result<Vec<u64>, String> {
    if tower.pattern().ffn.get(block) != Some(&FfnKind::Moe) {
        return Err(format!("mistral5: unknown tensor {full_name}"));
    }
    let cfg = tower.cfg;
    let hidden = h(cfg);
    let s = streams(cfg);
    let (_, expert_hidden) = ffn_widths(cfg);
    let latent = latent_size(cfg);
    let has_shared = cfg.num_shared_experts == 1;
    let shape = match tail {
        "ffn_norm.weight" => vec![hidden],
        "ffn_connection.reader.read_logit"
        | "ffn_connection.writer.write_logit"
        | "ffn_connection.writer.discount.retention_logit" => vec![s],
        "gate.weight" => vec![u64_of(cfg.num_experts), hidden],
        "router_biases" => vec![u64_of(cfg.num_experts)],
        "routed_expert_down_proj.weight" => vec![latent, hidden],
        "routed_expert_up_proj.weight" => vec![hidden, latent],
        "routed_expert_norm.weight" => vec![latent],
        "shortcut_moe_pre_norm.weight" => vec![hidden],
        "shortcut_moe_reader.read_logit" => vec![s],
        "shared_experts.w1.weight" if has_shared => vec![expert_hidden, hidden],
        "shared_experts.w1.qscale_weight" if has_shared => qscale(expert_hidden, hidden),
        "shared_experts.w2.weight" if has_shared => vec![hidden, expert_hidden],
        "shared_experts.w2.qscale_weight" if has_shared => qscale(hidden, expert_hidden),
        other => {
            if let Some((rows, cols)) = stacked_expert_dims(other, cfg) {
                if width == TensorWidth::Mxfp4Packed {
                    if !cols.is_multiple_of(2) {
                        return Err(format!(
                            "mistral5: {full_name} MXFP4 width {cols} must be even"
                        ));
                    }
                    return Ok(vec![u64_of(cfg.num_experts), rows, cols / 2]);
                }
                return Ok(vec![u64_of(cfg.num_experts), rows, cols]);
            }
            let Some((rows, cols, scale)) = expert_dims(other, cfg) else {
                return Err(format!("mistral5: unknown tensor {full_name}"));
            };
            return if scale {
                Ok(qscale(rows, cols))
            } else if width == TensorWidth::Mxfp4Packed {
                if !cols.is_multiple_of(2) {
                    return Err(format!(
                        "mistral5: {full_name} MXFP4 width {cols} must be even"
                    ));
                }
                Ok(vec![rows, cols / 2])
            } else {
                Ok(vec![rows, cols])
            };
        }
    };
    Ok(shape)
}

/// Logical `(rows, cols)` of an `experts.{e}.w1.weight` / `w2.weight` tensor,
/// or `None` when the suffix is not an expert weight.
fn expert_dims(tail: &str, cfg: &HFConfig) -> Option<(u64, u64, bool)> {
    let rest = tail.strip_prefix("experts.")?;
    let (expert, leaf) = rest.split_once('.')?;
    let expert_idx = expert.parse::<u64>().ok()?;
    let num_experts = u64::try_from(cfg.num_experts).ok()?;
    if expert_idx >= num_experts {
        return None;
    }
    let (_, expert_hidden) = ffn_widths(cfg);
    let latent = latent_size(cfg);
    // The experts operate in the latent space: `routed_expert_down_proj`
    // projects hidden -> latent before w1 and `routed_expert_up_proj` maps
    // latent -> hidden after w2. The UE8M0 scale is one value per 32 weights.
    match leaf {
        "w1.weight" => Some((expert_hidden, latent, false)),
        "w2.weight" => Some((latent, expert_hidden, false)),
        "w1.weight_scale" => Some((expert_hidden, latent, true)),
        "w2.weight_scale" => Some((latent, expert_hidden, true)),
        _ => None,
    }
}

/// Logical `(rows_per_expert, cols)` of a stacked `experts.w1.weight` /
/// `experts.w2.weight` tensor.
fn stacked_expert_dims(tail: &str, cfg: &HFConfig) -> Option<(u64, u64)> {
    let (_, expert_hidden) = ffn_widths(cfg);
    let latent = latent_size(cfg);
    match tail {
        "experts.w1.weight" => Some((expert_hidden, latent)),
        "experts.w2.weight" => Some((latent, expert_hidden)),
        _ => None,
    }
}
