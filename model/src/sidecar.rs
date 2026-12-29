//! Sidecar block-drafter configuration parsing (`DFlash 2` and `DSpine2`).
//!
//! Sidecar drafters ship as standalone checkpoints (`DFlash2DraftModel` or
//! `Qwen4DSpine2DraftModel`) whose `config.json` splits architecture fields
//! between top-level keys and nested `dflash_config` / `dspine2_config`
//! blocks. Parsing merges those layers into typed configs and validates every
//! cross-model tap, QSA, and GDN dependency against the loaded target
//! [`HFConfig`] before any device buffers are allocated.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::arch::{HFConfig, RopeParams, RopeScalingConfig, null_or};
use crate::rope::rotary_dim_for_config;

/// HF `architectures` tag for DFlash 2 block-diffusion drafters.
pub const DFLASH2_ARCH: &str = "DFlash2DraftModel";

/// HF `architectures` tag for DSpine2 zero-KV drafters.
pub const DSPINE2_ARCH: &str = "Qwen4DSpine2DraftModel";

/// Supported sidecar drafter architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SidecarArch {
    DFlash2,
    DSpine2,
}

/// Per-layer DeltaNet reader mode inside DSpine2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GdnReaderMode {
    #[default]
    #[serde(rename = "none")]
    None,
    #[serde(rename = "readonly")]
    Readonly,
    #[serde(rename = "inblock_wy")]
    InblockWy,
}

/// Where DFlash 2 applies `final_logit_softcapping` in the candidate selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectorSoftcapMode {
    #[default]
    BeforeCorrection,
    AfterCorrection,
}

/// Parsed configuration for a `DFlash2DraftModel` sidecar drafter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DFlash2Config {
    #[serde(default, deserialize_with = "null_or")]
    pub architectures: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub draft_vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub max_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_act: String,
    #[serde(default, deserialize_with = "null_or")]
    pub rms_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub use_gemma_norm: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub is_causal: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub layer_types: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub sliding_window: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub use_sliding_window: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub max_window_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_theta: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_is_neox_style: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_sink_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub tie_word_embeddings: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub has_embed_tokens: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub block_size: i64,
    #[serde(default)]
    pub num_target_layers: Option<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub target_layer_ids: Vec<i64>,
    #[serde(default)]
    pub mask_token_id: i64,
    #[serde(default)]
    pub mask_token: Option<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_kernel_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_group_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub selector_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub selector_top_k: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub output_multiplier: f64,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub selector_softcap_mode: SelectorSoftcapMode,
    #[serde(default)]
    pub projector_type: Option<String>,
    #[serde(default)]
    pub attention_value_scale: Option<f64>,
}

/// Parsed configuration for a `Qwen4DSpine2DraftModel` sidecar drafter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DSpine2Config {
    #[serde(default, deserialize_with = "null_or")]
    pub architectures: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    pub base_model_name_or_path: String,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub draft_vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub max_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hidden_act: String,
    #[serde(default, deserialize_with = "null_or")]
    pub rms_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub tie_word_embeddings: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub has_embed_tokens: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub rope_theta: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
    #[serde(default, deserialize_with = "null_or")]
    pub is_causal: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub block_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub num_proposals: i64,
    #[serde(default)]
    pub num_target_layers: Option<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub target_layer_ids: Vec<i64>,
    #[serde(default)]
    pub mask_token_id: i64,
    #[serde(default)]
    pub mask_token: Option<String>,
    #[serde(default, deserialize_with = "null_or")]
    pub attention_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    pub zero_draft_kv: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub version: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsa_target_layers: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub qsa_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsa_rotary_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsa_num_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsa_num_kv_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsa_use_qo_adapter: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub lexval_layers: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub use_sublayer_conv: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_kernel_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub conv_group_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub aux_fusion_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub ctx_slot_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub use_per_layer_ctx_inject: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub enable_clsm_gdn: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub gdn_layer_map: Vec<Option<i64>>,
    #[serde(default, deserialize_with = "null_or")]
    pub gdn_modes: Vec<GdnReaderMode>,
    #[serde(default, deserialize_with = "null_or")]
    pub gdn_use_conv_silu: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub clsm_gate_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    pub clsm_gate_base_init: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub enable_qsp_bridge: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_core_k: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_top_m: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_inject_pos: String,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_hop_layers: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_translator_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_spine_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_num_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub qsp_minimal_spine: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub tail_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    pub tail_intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub tail_num_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub tail_use_self_attn: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub tail_use_lm_head_emb: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub k_sel: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub w_loc: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub pass1_topk_cand: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub use_fp8_weights: bool,
}

/// Unified parsed sidecar drafter configuration.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SidecarConfig {
    DFlash2(DFlash2Config),
    DSpine2(DSpine2Config),
}

#[derive(Default, Deserialize)]
struct RawDFlashSection {
    #[serde(default)]
    block_size: Option<i64>,
    #[serde(default, deserialize_with = "null_or")]
    target_layer_ids: Vec<i64>,
    #[serde(default)]
    num_target_layers: Option<i64>,
    #[serde(default)]
    mask_token_id: Option<i64>,
    #[serde(default)]
    mask_token: Option<String>,
    #[serde(default, deserialize_with = "null_or")]
    attention_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    conv_kernel_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    conv_group_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    selector_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    selector_top_k: i64,
    #[serde(default, deserialize_with = "null_or")]
    output_multiplier: f64,
    #[serde(default)]
    final_logit_softcapping: Option<f64>,
    #[serde(default)]
    selector_softcap_mode: Option<String>,
    #[serde(default)]
    is_causal: Option<bool>,
    #[serde(default)]
    projector_type: Option<String>,
    #[serde(default)]
    attention_sink_bias: Option<bool>,
    #[serde(default)]
    attention_value_scale: Option<f64>,
    #[serde(default, deserialize_with = "null_or")]
    zero_draft_kv: bool,
}

#[derive(Default, Deserialize)]
struct RawDSpine2Section {
    #[serde(default, deserialize_with = "null_or")]
    version: i64,
    #[serde(default)]
    block_size: Option<i64>,
    #[serde(default)]
    num_proposals: Option<i64>,
    #[serde(default, deserialize_with = "null_or")]
    target_layer_ids: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    qsa_target_layers: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    qsa_head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsa_rotary_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsa_num_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsa_num_kv_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsa_use_qo_adapter: bool,
    #[serde(default, deserialize_with = "null_or")]
    lexval_layers: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    use_sublayer_conv: bool,
    #[serde(default)]
    conv_kernel_size: Option<i64>,
    #[serde(default)]
    conv_group_size: Option<i64>,
    #[serde(default, deserialize_with = "null_or")]
    aux_fusion_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    ctx_slot_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    use_per_layer_ctx_inject: bool,
    #[serde(default, deserialize_with = "null_or")]
    enable_clsm_gdn: bool,
    #[serde(default, deserialize_with = "null_or")]
    gdn_layer_map: Vec<Option<i64>>,
    #[serde(default, deserialize_with = "null_or")]
    gdn_modes: Vec<GdnReaderMode>,
    #[serde(default, deserialize_with = "null_or")]
    gdn_use_conv_silu: bool,
    #[serde(default, deserialize_with = "null_or")]
    clsm_gate_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    clsm_gate_base_init: f64,
    #[serde(default, deserialize_with = "null_or")]
    enable_qsp_bridge: bool,
    #[serde(default, deserialize_with = "null_or")]
    qsp_core_k: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsp_top_m: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsp_inject_pos: String,
    #[serde(default, deserialize_with = "null_or")]
    qsp_hop_layers: Vec<i64>,
    #[serde(default, deserialize_with = "null_or")]
    qsp_translator_rank: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsp_spine_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsp_num_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    qsp_minimal_spine: bool,
    #[serde(default, deserialize_with = "null_or")]
    tail_mode: String,
    #[serde(default, deserialize_with = "null_or")]
    tail_intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    tail_num_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    tail_use_self_attn: bool,
    #[serde(default, deserialize_with = "null_or")]
    tail_use_lm_head_emb: bool,
    #[serde(default, deserialize_with = "null_or")]
    k_sel: i64,
    #[serde(default, deserialize_with = "null_or")]
    w_loc: i64,
    #[serde(default, deserialize_with = "null_or")]
    pass1_topk_cand: i64,
    #[serde(default, deserialize_with = "null_or")]
    use_fp8_weights: bool,
}

#[derive(Default, Deserialize)]
struct RawSidecarTop {
    #[serde(default, deserialize_with = "null_or")]
    architectures: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    model_type: String,
    #[serde(default, deserialize_with = "null_or")]
    base_model_name_or_path: String,
    #[serde(default, deserialize_with = "null_or")]
    hidden_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    draft_vocab_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    max_position_embeddings: i64,
    #[serde(default, deserialize_with = "null_or")]
    num_hidden_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    intermediate_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    hidden_act: String,
    #[serde(default, deserialize_with = "null_or")]
    rms_norm_eps: f64,
    #[serde(default, deserialize_with = "null_or")]
    use_gemma_norm: bool,
    #[serde(default, deserialize_with = "null_or")]
    num_attention_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    num_key_value_heads: i64,
    #[serde(default, deserialize_with = "null_or")]
    head_dim: i64,
    #[serde(default, deserialize_with = "null_or")]
    attention_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    is_causal: bool,
    #[serde(default, deserialize_with = "null_or")]
    layer_types: Vec<String>,
    #[serde(default, deserialize_with = "null_or")]
    sliding_window: i64,
    #[serde(default, deserialize_with = "null_or")]
    use_sliding_window: bool,
    #[serde(default, deserialize_with = "null_or")]
    max_window_layers: i64,
    #[serde(default, deserialize_with = "null_or")]
    rope_theta: f64,
    #[serde(default, deserialize_with = "null_or")]
    partial_rotary_factor: f64,
    #[serde(default)]
    rope_scaling: Option<RopeScalingConfig>,
    #[serde(default)]
    rope_parameters: Option<RopeParams>,
    #[serde(default)]
    rope_is_neox_style: Option<bool>,
    #[serde(default)]
    is_neox_style: Option<bool>,
    #[serde(default, deserialize_with = "null_or")]
    attention_sink_bias: bool,
    #[serde(default, deserialize_with = "null_or")]
    tie_word_embeddings: bool,
    #[serde(default, deserialize_with = "null_or")]
    has_embed_tokens: bool,
    #[serde(default, deserialize_with = "null_or")]
    block_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    num_proposals: i64,
    #[serde(default)]
    num_target_layers: Option<i64>,
    #[serde(default)]
    mask_token_id: Option<i64>,
    #[serde(default)]
    dflash_config: Option<RawDFlashSection>,
    #[serde(default)]
    dspine2_config: Option<RawDSpine2Section>,
}

fn detect_sidecar_arch(root: &Value) -> Result<Option<SidecarArch>, String> {
    let Some(archs) = root.get("architectures").and_then(Value::as_array) else {
        return Ok(None);
    };
    let mut is_dflash2 = false;
    let mut is_dspine2 = false;
    for entry in archs {
        match entry.as_str() {
            Some(DFLASH2_ARCH) => is_dflash2 = true,
            Some(DSPINE2_ARCH) => is_dspine2 = true,
            _ => {}
        }
    }
    match (is_dflash2, is_dspine2) {
        (true, true) => Err(format!(
            "config.json declares both {DFLASH2_ARCH} and {DSPINE2_ARCH}"
        )),
        (true, false) => Ok(Some(SidecarArch::DFlash2)),
        (false, true) => Ok(Some(SidecarArch::DSpine2)),
        (false, false) => Ok(None),
    }
}

fn reject_superseded_dspine2_keys(root: &Value) -> Result<(), String> {
    const SUPERSEDED: &[&str] = &["qsp_num_clusters", "qsp_cluster_cap"];
    let check_obj = |obj: &serde_json::Map<String, Value>| {
        for key in SUPERSEDED {
            if obj.contains_key(*key) {
                return Err(format!(
                    "superseded DSpine2 checkpoint detected (contains '{key}' from the 17 Dec 2026 release); upgrade to a v2 DSpine2 checkpoint (for example Qwen4-35B-A3B-DSpine2-b8) that omits qsp_num_clusters and qsp_cluster_cap"
                ));
            }
        }
        Ok(())
    };
    if let Some(top) = root.as_object() {
        check_obj(top)?;
        if let Some(sub) = top.get("dspine2_config").and_then(Value::as_object) {
            check_obj(sub)?;
        }
        if let Some(sub) = top.get("dflash_config").and_then(Value::as_object) {
            check_obj(sub)?;
        }
    }
    Ok(())
}

/// Parses a sidecar drafter `config.json` from raw JSON bytes.
///
/// Returns `Ok(None)` when `architectures` does not name `DFlash2DraftModel`
/// or `Qwen4DSpine2DraftModel`. Rejects superseded DSpine2 checkpoints carrying
/// `qsp_num_clusters` or `qsp_cluster_cap`.
pub fn parse_sidecar_config(raw: &[u8]) -> Result<Option<SidecarConfig>, String> {
    let root: Value = serde_json::from_slice(raw)
        .map_err(|err| format!("failed to parse sidecar config.json: {err}"))?;
    if !root.is_object() {
        return Err("sidecar config.json must be a JSON object".to_string());
    }
    let Some(arch) = detect_sidecar_arch(&root)? else {
        return Ok(None);
    };
    if arch == SidecarArch::DSpine2 {
        reject_superseded_dspine2_keys(&root)?;
    }
    let top: RawSidecarTop = serde_json::from_value(root)
        .map_err(|err| format!("failed to decode sidecar config fields: {err}"))?;
    let df = top.dflash_config.unwrap_or_default();

    match arch {
        SidecarArch::DFlash2 => {
            let selector_softcap_mode = match df.selector_softcap_mode.as_deref() {
                None | Some("before_correction") => SelectorSoftcapMode::BeforeCorrection,
                Some("after_correction") => SelectorSoftcapMode::AfterCorrection,
                Some(other) => {
                    return Err(format!(
                        "unknown dflash_config.selector_softcap_mode {other:?} (expected \"before_correction\" or \"after_correction\")"
                    ));
                }
            };
            Ok(Some(SidecarConfig::DFlash2(DFlash2Config {
                architectures: top.architectures,
                model_type: top.model_type,
                hidden_size: top.hidden_size,
                vocab_size: top.vocab_size,
                draft_vocab_size: top.draft_vocab_size,
                max_position_embeddings: top.max_position_embeddings,
                num_hidden_layers: top.num_hidden_layers,
                intermediate_size: top.intermediate_size,
                hidden_act: top.hidden_act,
                rms_norm_eps: top.rms_norm_eps,
                use_gemma_norm: top.use_gemma_norm,
                num_attention_heads: top.num_attention_heads,
                num_key_value_heads: top.num_key_value_heads,
                head_dim: top.head_dim,
                attention_bias: top.attention_bias,
                is_causal: df.is_causal.unwrap_or(top.is_causal),
                layer_types: top.layer_types,
                sliding_window: top.sliding_window,
                use_sliding_window: top.use_sliding_window,
                max_window_layers: top.max_window_layers,
                rope_theta: top.rope_theta,
                partial_rotary_factor: top.partial_rotary_factor,
                rope_scaling: top.rope_scaling,
                rope_parameters: top.rope_parameters,
                rope_is_neox_style: top
                    .rope_is_neox_style
                    .or(top.is_neox_style)
                    .unwrap_or(false),
                attention_sink_bias: df.attention_sink_bias.unwrap_or(top.attention_sink_bias),
                tie_word_embeddings: top.tie_word_embeddings,
                has_embed_tokens: top.has_embed_tokens,
                block_size: df.block_size.unwrap_or(top.block_size),
                num_target_layers: df.num_target_layers.or(top.num_target_layers),
                target_layer_ids: df.target_layer_ids,
                // Sentinel -1 triggers out-of-range failure during validation if omitted.
                mask_token_id: df.mask_token_id.or(top.mask_token_id).unwrap_or(-1),
                mask_token: df.mask_token,
                attention_mode: df.attention_mode,
                conv_kernel_size: df.conv_kernel_size,
                conv_group_size: df.conv_group_size,
                selector_rank: df.selector_rank,
                selector_top_k: df.selector_top_k,
                output_multiplier: df.output_multiplier,
                final_logit_softcapping: df.final_logit_softcapping,
                selector_softcap_mode,
                projector_type: df.projector_type,
                attention_value_scale: df.attention_value_scale,
            })))
        }
        SidecarArch::DSpine2 => {
            let ds = top.dspine2_config.unwrap_or_default();
            let target_layer_ids = if ds.target_layer_ids.is_empty() {
                df.target_layer_ids
            } else {
                ds.target_layer_ids
            };
            Ok(Some(SidecarConfig::DSpine2(DSpine2Config {
                architectures: top.architectures,
                model_type: top.model_type,
                base_model_name_or_path: top.base_model_name_or_path,
                hidden_size: top.hidden_size,
                vocab_size: top.vocab_size,
                draft_vocab_size: top.draft_vocab_size,
                max_position_embeddings: top.max_position_embeddings,
                num_hidden_layers: top.num_hidden_layers,
                intermediate_size: top.intermediate_size,
                hidden_act: top.hidden_act,
                rms_norm_eps: top.rms_norm_eps,
                tie_word_embeddings: top.tie_word_embeddings,
                has_embed_tokens: top.has_embed_tokens,
                num_attention_heads: top.num_attention_heads,
                num_key_value_heads: top.num_key_value_heads,
                head_dim: top.head_dim,
                rope_theta: top.rope_theta,
                partial_rotary_factor: top.partial_rotary_factor,
                rope_scaling: top.rope_scaling,
                rope_parameters: top.rope_parameters,
                is_causal: top.is_causal,
                block_size: ds.block_size.or(df.block_size).unwrap_or(top.block_size),
                num_proposals: ds.num_proposals.unwrap_or(top.num_proposals),
                num_target_layers: df.num_target_layers.or(top.num_target_layers),
                target_layer_ids,
                mask_token_id: df.mask_token_id.or(top.mask_token_id).unwrap_or(-1),
                mask_token: df.mask_token,
                attention_mode: df.attention_mode,
                zero_draft_kv: df.zero_draft_kv,
                version: ds.version,
                qsa_target_layers: ds.qsa_target_layers,
                qsa_head_dim: ds.qsa_head_dim,
                qsa_rotary_dim: ds.qsa_rotary_dim,
                qsa_num_heads: ds.qsa_num_heads,
                qsa_num_kv_heads: ds.qsa_num_kv_heads,
                qsa_use_qo_adapter: ds.qsa_use_qo_adapter,
                lexval_layers: ds.lexval_layers,
                use_sublayer_conv: ds.use_sublayer_conv,
                conv_kernel_size: ds.conv_kernel_size.unwrap_or(df.conv_kernel_size),
                conv_group_size: ds.conv_group_size.unwrap_or(df.conv_group_size),
                aux_fusion_rank: ds.aux_fusion_rank,
                ctx_slot_rank: ds.ctx_slot_rank,
                use_per_layer_ctx_inject: ds.use_per_layer_ctx_inject,
                enable_clsm_gdn: ds.enable_clsm_gdn,
                gdn_layer_map: ds.gdn_layer_map,
                gdn_modes: ds.gdn_modes,
                gdn_use_conv_silu: ds.gdn_use_conv_silu,
                clsm_gate_mode: ds.clsm_gate_mode,
                clsm_gate_base_init: ds.clsm_gate_base_init,
                enable_qsp_bridge: ds.enable_qsp_bridge,
                qsp_core_k: ds.qsp_core_k,
                qsp_top_m: ds.qsp_top_m,
                qsp_inject_pos: ds.qsp_inject_pos,
                qsp_hop_layers: ds.qsp_hop_layers,
                qsp_translator_rank: ds.qsp_translator_rank,
                qsp_spine_dim: ds.qsp_spine_dim,
                qsp_num_heads: ds.qsp_num_heads,
                qsp_minimal_spine: ds.qsp_minimal_spine,
                tail_mode: ds.tail_mode,
                tail_intermediate_size: ds.tail_intermediate_size,
                tail_num_heads: ds.tail_num_heads,
                tail_use_self_attn: ds.tail_use_self_attn,
                tail_use_lm_head_emb: ds.tail_use_lm_head_emb,
                k_sel: ds.k_sel,
                w_loc: ds.w_loc,
                pass1_topk_cand: ds.pass1_topk_cand,
                use_fp8_weights: ds.use_fp8_weights,
            })))
        }
    }
}

struct CommonValidation<'a> {
    vocab_size: i64,
    draft_vocab_size: i64,
    hidden_size: i64,
    mask_token_id: i64,
    num_target_layers: Option<i64>,
    target_layer_ids: &'a [i64],
    allow_final_tap: bool,
}

/// Computes the total executed target layers, expanding looped core passes
/// when `loop_num_passes > 1` and `loop_layer_index_end > loop_layer_index_start`.
fn effective_target_layers(target: &HFConfig) -> i64 {
    if target.loop_num_passes > 1 && target.loop_layer_index_end > target.loop_layer_index_start {
        target.num_hidden_layers
            + (target.loop_num_passes - 1)
                * (target.loop_layer_index_end - target.loop_layer_index_start)
    } else {
        target.num_hidden_layers
    }
}

fn validate_common(common: CommonValidation<'_>, target: &HFConfig) -> Result<(), String> {
    if common.vocab_size <= 0 {
        return Err(format!(
            "sidecar vocab_size ({}) must be positive",
            common.vocab_size
        ));
    }
    if target.vocab_size <= 0 {
        return Err(format!(
            "target vocab_size ({}) must be positive",
            target.vocab_size
        ));
    }
    if common.vocab_size != target.vocab_size {
        return Err(format!(
            "sidecar vocab_size ({}) does not match target vocab_size ({})",
            common.vocab_size, target.vocab_size
        ));
    }
    if common.draft_vocab_size != 0 && common.draft_vocab_size != common.vocab_size {
        return Err(format!(
            "sidecar draft_vocab_size ({}) must equal vocab_size ({})",
            common.draft_vocab_size, common.vocab_size
        ));
    }
    if common.hidden_size <= 0 {
        return Err(format!(
            "sidecar hidden_size ({}) must be positive",
            common.hidden_size
        ));
    }
    if target.hidden_size <= 0 {
        return Err(format!(
            "target hidden_size ({}) must be positive",
            target.hidden_size
        ));
    }
    if common.hidden_size != target.hidden_size {
        return Err(format!(
            "sidecar hidden_size ({}) does not match target hidden_size ({})",
            common.hidden_size, target.hidden_size
        ));
    }
    if common.mask_token_id < 0 || common.mask_token_id >= common.vocab_size {
        return Err(format!(
            "sidecar mask_token_id ({}) is out of range [0, {})",
            common.mask_token_id, common.vocab_size
        ));
    }
    if target.num_hidden_layers <= 0 {
        return Err(format!(
            "target num_hidden_layers ({}) must be positive",
            target.num_hidden_layers
        ));
    }
    let effective_layers = effective_target_layers(target);
    if let Some(expected_layers) = common.num_target_layers
        && expected_layers != effective_layers
    {
        return Err(format!(
            "sidecar num_target_layers ({expected_layers}) does not match target effective_layers ({effective_layers})"
        ));
    }
    if common.target_layer_ids.is_empty() {
        return Err("sidecar target_layer_ids must not be empty".to_string());
    }
    for &id in common.target_layer_ids {
        let valid = if common.allow_final_tap {
            id >= 0 && id <= effective_layers
        } else {
            id >= 0 && id < effective_layers
        };
        if !valid {
            return Err(format!(
                "sidecar target_layer_ids entry {id} is out of range for target effective_layers {effective_layers}"
            ));
        }
    }
    Ok(())
}

fn validate_dspine2_against_target(cfg: &DSpine2Config, target: &HFConfig) -> Result<(), String> {
    // DSpine2 captures aux_prev from layer `id + 1` at target entry.
    for &id in &cfg.target_layer_ids {
        if id + 1 >= target.num_hidden_layers {
            return Err(format!(
                "DSpine2 target_layer_ids entry {id} requires aux_prev tap at layer {}, which exceeds target num_hidden_layers {}",
                id + 1,
                target.num_hidden_layers
            ));
        }
    }

    for &layer in &cfg.qsa_target_layers {
        if layer < 0 || layer >= target.num_hidden_layers {
            return Err(format!(
                "DSpine2 qsa_target_layers entry {layer} is out of range for target num_hidden_layers {}",
                target.num_hidden_layers
            ));
        }
        if !target.layer_types.is_empty() {
            let Some(kind) = usize::try_from(layer)
                .ok()
                .and_then(|idx| target.layer_types.get(idx))
                .map(String::as_str)
            else {
                return Err(format!(
                    "DSpine2 qsa_target_layers entry {layer} missing from target layer_types (len={})",
                    target.layer_types.len()
                ));
            };
            if kind != "full_attention" && kind != "indexed_attention" {
                return Err(format!(
                    "DSpine2 qsa_target_layers entry {layer} points to target layer_type {kind:?}, expected full_attention or indexed_attention"
                ));
            }
        }
    }

    if !cfg.gdn_modes.is_empty()
        && !cfg.gdn_layer_map.is_empty()
        && cfg.gdn_modes.len() != cfg.gdn_layer_map.len()
    {
        return Err(format!(
            "DSpine2 gdn_modes length ({}) does not match gdn_layer_map length ({})",
            cfg.gdn_modes.len(),
            cfg.gdn_layer_map.len()
        ));
    }

    for (draft_layer, &target_layer) in cfg.gdn_layer_map.iter().enumerate() {
        let mode = cfg.gdn_modes.get(draft_layer).copied();
        match target_layer {
            Some(layer) => {
                if layer < 0 || layer >= target.num_hidden_layers {
                    return Err(format!(
                        "DSpine2 gdn_layer_map[{draft_layer}]={layer} is out of range for target num_hidden_layers {}",
                        target.num_hidden_layers
                    ));
                }
                if !target.layer_types.is_empty() {
                    let Some(kind) = usize::try_from(layer)
                        .ok()
                        .and_then(|idx| target.layer_types.get(idx))
                        .map(String::as_str)
                    else {
                        return Err(format!(
                            "DSpine2 gdn_layer_map[{draft_layer}]={layer} missing from target layer_types (len={})",
                            target.layer_types.len()
                        ));
                    };
                    if kind != "linear_attention" {
                        return Err(format!(
                            "DSpine2 gdn_layer_map[{draft_layer}]={layer} points to target layer_type {kind:?}, expected linear_attention"
                        ));
                    }
                }
                if mode == Some(GdnReaderMode::None) {
                    return Err(format!(
                        "DSpine2 gdn_layer_map[{draft_layer}] maps to layer {layer} while gdn_modes[{draft_layer}] is none"
                    ));
                }
            }
            None => {
                if matches!(
                    mode,
                    Some(GdnReaderMode::Readonly | GdnReaderMode::InblockWy)
                ) {
                    return Err(format!(
                        "DSpine2 gdn_layer_map[{draft_layer}] is null while gdn_modes[{draft_layer}] is {:?}",
                        mode
                    ));
                }
            }
        }
    }

    let target_head_dim = if target.head_dim > 0 {
        target.head_dim
    } else if target.num_attention_heads > 0 {
        target.hidden_size / target.num_attention_heads
    } else {
        0
    };
    if cfg.qsa_head_dim <= 0 || target_head_dim <= 0 || cfg.qsa_head_dim != target_head_dim {
        return Err(format!(
            "DSpine2 qsa_head_dim ({}) does not match target head_dim ({target_head_dim})",
            cfg.qsa_head_dim
        ));
    }
    if cfg.qsa_num_kv_heads <= 0
        || target.num_key_value_heads <= 0
        || cfg.qsa_num_kv_heads != target.num_key_value_heads
    {
        return Err(format!(
            "DSpine2 qsa_num_kv_heads ({}) does not match target num_key_value_heads ({})",
            cfg.qsa_num_kv_heads, target.num_key_value_heads
        ));
    }
    if cfg.qsa_num_heads > 0 {
        let heads = u64::try_from(cfg.qsa_num_heads).unwrap_or(0);
        let kv_heads = u64::try_from(cfg.qsa_num_kv_heads).unwrap_or(0);
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "DSpine2 qsa_num_heads ({}) must be a positive multiple of qsa_num_kv_heads ({})",
                cfg.qsa_num_heads, cfg.qsa_num_kv_heads
            ));
        }
    }
    let rotary_u64 = u64::try_from(cfg.qsa_rotary_dim).unwrap_or(0);
    if cfg.qsa_rotary_dim <= 0
        || cfg.qsa_rotary_dim > cfg.qsa_head_dim
        || !rotary_u64.is_multiple_of(2)
    {
        return Err(format!(
            "DSpine2 qsa_rotary_dim ({}) must be a positive even integer <= qsa_head_dim ({})",
            cfg.qsa_rotary_dim, cfg.qsa_head_dim
        ));
    }
    let target_rotary_dim = rotary_dim_for_config(target);
    if target_rotary_dim > 0 && cfg.qsa_rotary_dim != target_rotary_dim {
        return Err(format!(
            "DSpine2 qsa_rotary_dim ({}) does not match target rotary_dim ({target_rotary_dim})",
            cfg.qsa_rotary_dim
        ));
    }
    Ok(())
}

impl SidecarConfig {
    /// Returns the sidecar architecture variant.
    pub fn arch(&self) -> SidecarArch {
        match self {
            Self::DFlash2(_) => SidecarArch::DFlash2,
            Self::DSpine2(_) => SidecarArch::DSpine2,
        }
    }

    /// Validates this sidecar configuration against the loaded target `HFConfig`.
    pub fn validate_against_target(&self, target: &HFConfig) -> Result<(), String> {
        match self {
            Self::DFlash2(cfg) => {
                let allow_final_tap = crate::arch::is_inkling2_loop_config(target)
                    || effective_target_layers(target) > target.num_hidden_layers;
                validate_common(
                    CommonValidation {
                        vocab_size: cfg.vocab_size,
                        draft_vocab_size: cfg.draft_vocab_size,
                        hidden_size: cfg.hidden_size,
                        mask_token_id: cfg.mask_token_id,
                        num_target_layers: cfg.num_target_layers,
                        target_layer_ids: &cfg.target_layer_ids,
                        allow_final_tap,
                    },
                    target,
                )
            }
            Self::DSpine2(cfg) => {
                validate_common(
                    CommonValidation {
                        vocab_size: cfg.vocab_size,
                        draft_vocab_size: cfg.draft_vocab_size,
                        hidden_size: cfg.hidden_size,
                        mask_token_id: cfg.mask_token_id,
                        num_target_layers: cfg.num_target_layers,
                        target_layer_ids: &cfg.target_layer_ids,
                        allow_final_tap: false,
                    },
                    target,
                )?;
                validate_dspine2_against_target(cfg, target)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::load_hf_config_bytes;

    const DFLASH2_CONFIG_JSON: &str = r#"{
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": [
    "DFlash2DraftModel"
  ],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {
    "format": "sglang",
    "version": 1,
    "converter_version": 1,
    "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"
  },
  "dtype": "bfloat16"
}"#;

    const DSPINE2_CONFIG_JSON: &str = r#"{
  "architectures": [
    "Qwen4DSpine2DraftModel"
  ],
  "model_type": "qwen3",
  "base_model_name_or_path": "Qwen/Qwen4-35B-A3B-FP8",
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "tie_word_embeddings": false,
  "has_embed_tokens": false,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "head_dim": 256,
  "rope_theta": 10000000,
  "partial_rotary_factor": 0.25,
  "rope_scaling": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "rope_type": "default"
  },
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "rope_type": "default"
  },
  "is_causal": true,
  "block_size": 8,
  "num_proposals": 7,
  "torch_dtype": "bfloat16",
  "dtype": "bfloat16",
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "num_target_layers": 40,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "zero_draft_kv": true
  },
  "dspine2_config": {
    "version": 2,
    "block_size": 8,
    "num_proposals": 7,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "qsa_target_layers": [
      23,
      27,
      31,
      35,
      39
    ],
    "qsa_head_dim": 256,
    "qsa_rotary_dim": 64,
    "qsa_num_heads": 16,
    "qsa_num_kv_heads": 2,
    "qsa_use_qo_adapter": true,
    "lexval_layers": [],
    "use_sublayer_conv": true,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "aux_fusion_rank": 512,
    "ctx_slot_rank": 512,
    "use_per_layer_ctx_inject": true,
    "enable_clsm_gdn": true,
    "gdn_layer_map": [
      null,
      null,
      34,
      34,
      38
    ],
    "gdn_modes": [
      "none",
      "none",
      "readonly",
      "inblock_wy",
      "inblock_wy"
    ],
    "gdn_use_conv_silu": true,
    "clsm_gate_mode": "static",
    "clsm_gate_base_init": 0.15,
    "enable_qsp_bridge": true,
    "qsp_core_k": 8192,
    "qsp_top_m": 16,
    "qsp_inject_pos": "pre_mlp",
    "qsp_hop_layers": [
      3,
      4
    ],
    "qsp_translator_rank": 384,
    "qsp_spine_dim": 512,
    "qsp_num_heads": 8,
    "qsp_minimal_spine": true,
    "tail_mode": "causal_dual",
    "tail_intermediate_size": 4096,
    "tail_num_heads": 16,
    "tail_use_self_attn": false,
    "tail_use_lm_head_emb": false,
    "k_sel": 2048,
    "w_loc": 512,
    "pass1_topk_cand": 1024,
    "use_fp8_weights": true
  }
}"#;

    fn qwen4_35b_target() -> HFConfig {
        let mut layer_types = Vec::with_capacity(40);
        for layer in 0..40_usize {
            if (layer + 1).is_multiple_of(4) {
                layer_types.push("indexed_attention".to_string());
            } else {
                layer_types.push("linear_attention".to_string());
            }
        }
        let raw = serde_json::json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "layer_types": layer_types
        });
        load_hf_config_bytes(raw.to_string().as_bytes()).expect("target HFConfig")
    }

    #[test]
    fn parses_exact_dflash2_hf_config() {
        let parsed = parse_sidecar_config(DFLASH2_CONFIG_JSON.as_bytes())
            .expect("dflash2 parse")
            .expect("dflash2 arch");
        assert_eq!(parsed.arch(), SidecarArch::DFlash2);
        let SidecarConfig::DFlash2(cfg) = &parsed else {
            panic!("expected DFlash2Config");
        };
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.draft_vocab_size, 248_320);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.intermediate_size, 6144);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.sliding_window, 2048);
        assert!(cfg.is_causal);
        assert!(cfg.rope_is_neox_style);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.mask_token_id, 248_077);
        assert_eq!(cfg.mask_token.as_deref(), Some("<|MASK|>"));
        assert_eq!(cfg.attention_mode, "gqa");
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert!((cfg.output_multiplier - 1.0).abs() < f64::EPSILON);
        assert_eq!(cfg.layer_types.len(), 5);

        let target = qwen4_35b_target();
        assert!(parsed.validate_against_target(&target).is_ok());
    }

    #[test]
    fn parses_exact_dspine2_hf_config() {
        let parsed = parse_sidecar_config(DSPINE2_CONFIG_JSON.as_bytes())
            .expect("dspine2 parse")
            .expect("dspine2 arch");
        assert_eq!(parsed.arch(), SidecarArch::DSpine2);
        let SidecarConfig::DSpine2(cfg) = &parsed else {
            panic!("expected DSpine2Config");
        };
        assert_eq!(cfg.version, 2);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.draft_vocab_size, 248_320);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.num_proposals, 7);
        assert_eq!(cfg.num_target_layers, Some(40));
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.qsa_target_layers, vec![23, 27, 31, 35, 39]);
        assert_eq!(cfg.qsa_head_dim, 256);
        assert_eq!(cfg.qsa_rotary_dim, 64);
        assert_eq!(cfg.qsa_num_heads, 16);
        assert_eq!(cfg.qsa_num_kv_heads, 2);
        assert!(cfg.qsa_use_qo_adapter);
        assert!(cfg.zero_draft_kv);
        assert!(cfg.enable_clsm_gdn);
        assert_eq!(
            cfg.gdn_layer_map,
            vec![None, None, Some(34), Some(34), Some(38)]
        );
        assert_eq!(
            cfg.gdn_modes,
            vec![
                GdnReaderMode::None,
                GdnReaderMode::None,
                GdnReaderMode::Readonly,
                GdnReaderMode::InblockWy,
                GdnReaderMode::InblockWy,
            ]
        );
        assert!(cfg.enable_qsp_bridge);
        assert_eq!(cfg.qsp_core_k, 8192);
        assert_eq!(cfg.qsp_top_m, 16);
        assert_eq!(cfg.qsp_hop_layers, vec![3, 4]);
        assert_eq!(cfg.tail_intermediate_size, 4096);
        assert_eq!(cfg.k_sel, 2048);
        assert_eq!(cfg.w_loc, 512);
        assert_eq!(cfg.pass1_topk_cand, 1024);

        let target = qwen4_35b_target();
        assert!(parsed.validate_against_target(&target).is_ok());
    }

    #[test]
    fn non_sidecar_config_returns_none() {
        let non_sidecar = br#"{"architectures":["Qwen3ForCausalLM"],"hidden_size":2048}"#;
        assert_eq!(parse_sidecar_config(non_sidecar).unwrap(), None);
    }

    #[test]
    fn rejects_superseded_dspine2_cluster_keys() {
        for key in ["qsp_num_clusters", "qsp_cluster_cap"] {
            let mut val: Value = serde_json::from_str(DSPINE2_CONFIG_JSON).unwrap();
            val["dspine2_config"][key] = serde_json::json!(64);
            let err = parse_sidecar_config(val.to_string().as_bytes())
                .expect_err("must reject superseded cluster key");
            assert!(err.contains(key), "err={err}");
            assert!(err.contains("upgrade"), "err={err}");

            let mut top_val: Value = serde_json::from_str(DSPINE2_CONFIG_JSON).unwrap();
            top_val[key] = serde_json::json!(64);
            let top_err = parse_sidecar_config(top_val.to_string().as_bytes())
                .expect_err("must reject top-level superseded cluster key");
            assert!(top_err.contains(key), "err={top_err}");
        }
    }

    #[test]
    fn validation_rejects_target_mismatches() {
        let target = qwen4_35b_target();
        let SidecarConfig::DFlash2(base_df) = parse_sidecar_config(DFLASH2_CONFIG_JSON.as_bytes())
            .unwrap()
            .unwrap()
        else {
            unreachable!()
        };
        let SidecarConfig::DSpine2(base_ds) = parse_sidecar_config(DSPINE2_CONFIG_JSON.as_bytes())
            .unwrap()
            .unwrap()
        else {
            unreachable!()
        };

        // Common validation failures on DFlash2.
        let mut df = base_df.clone();
        df.vocab_size = 100;
        df.draft_vocab_size = 100;
        df.mask_token_id = 10;
        assert!(
            SidecarConfig::DFlash2(df)
                .validate_against_target(&target)
                .is_err()
        );

        let mut df = base_df.clone();
        df.draft_vocab_size = 123;
        assert!(
            SidecarConfig::DFlash2(df)
                .validate_against_target(&target)
                .is_err()
        );

        let mut df = base_df.clone();
        df.hidden_size = 1024;
        assert!(
            SidecarConfig::DFlash2(df)
                .validate_against_target(&target)
                .is_err()
        );

        let mut df = base_df.clone();
        df.mask_token_id = df.vocab_size;
        assert!(
            SidecarConfig::DFlash2(df)
                .validate_against_target(&target)
                .is_err()
        );

        let mut df = base_df;
        df.target_layer_ids[0] = 40;
        assert!(
            SidecarConfig::DFlash2(df)
                .validate_against_target(&target)
                .is_err()
        );

        // DSpine2 aux_prev `id + 1 < num_hidden_layers`.
        let mut ds = base_ds.clone();
        ds.target_layer_ids[4] = 39;
        let err = SidecarConfig::DSpine2(ds)
            .validate_against_target(&target)
            .expect_err("id + 1 == 40 must fail");
        assert!(err.contains("aux_prev"), "err={err}");

        // QSA layer pointing to a linear_attention layer.
        let mut ds = base_ds.clone();
        ds.qsa_target_layers[0] = 38;
        let err = SidecarConfig::DSpine2(ds)
            .validate_against_target(&target)
            .expect_err("linear_attention layer in qsa_target_layers must fail");
        assert!(err.contains("qsa_target_layers"), "err={err}");

        // QSA layer out of bounds.
        let mut ds = base_ds.clone();
        ds.qsa_target_layers[0] = 40;
        assert!(
            SidecarConfig::DSpine2(ds)
                .validate_against_target(&target)
                .is_err()
        );

        // GDN layer pointing to a full_attention layer.
        let mut ds = base_ds.clone();
        ds.gdn_layer_map[2] = Some(35);
        let err = SidecarConfig::DSpine2(ds)
            .validate_against_target(&target)
            .expect_err("full_attention layer in gdn_layer_map must fail");
        assert!(err.contains("gdn_layer_map"), "err={err}");

        // GDN layer out of bounds.
        let mut ds = base_ds.clone();
        ds.gdn_layer_map[2] = Some(40);
        assert!(
            SidecarConfig::DSpine2(ds)
                .validate_against_target(&target)
                .is_err()
        );

        // QSA geometry mismatches.
        let mut ds = base_ds.clone();
        ds.qsa_head_dim = 128;
        assert!(
            SidecarConfig::DSpine2(ds)
                .validate_against_target(&target)
                .is_err()
        );

        let mut ds = base_ds.clone();
        ds.qsa_num_kv_heads = 4;
        assert!(
            SidecarConfig::DSpine2(ds)
                .validate_against_target(&target)
                .is_err()
        );

        let mut ds = base_ds;
        ds.qsa_rotary_dim = 128;
        assert!(
            SidecarConfig::DSpine2(ds)
                .validate_against_target(&target)
                .is_err()
        );
    }

    #[test]
    fn parses_selector_softcap_mode_variants_and_rejects_unknown() {
        let mut base: Value = serde_json::from_str(DFLASH2_CONFIG_JSON).unwrap();
        let SidecarConfig::DFlash2(default_cfg) = parse_sidecar_config(base.to_string().as_bytes())
            .unwrap()
            .unwrap()
        else {
            panic!("expected DFlash2Config");
        };
        assert_eq!(
            default_cfg.selector_softcap_mode,
            SelectorSoftcapMode::BeforeCorrection
        );

        base["dflash_config"]["selector_softcap_mode"] = serde_json::json!("before_correction");
        let SidecarConfig::DFlash2(before_cfg) = parse_sidecar_config(base.to_string().as_bytes())
            .unwrap()
            .unwrap()
        else {
            panic!("expected DFlash2Config");
        };
        assert_eq!(
            before_cfg.selector_softcap_mode,
            SelectorSoftcapMode::BeforeCorrection
        );

        base["dflash_config"]["selector_softcap_mode"] = serde_json::json!("after_correction");
        let SidecarConfig::DFlash2(after_cfg) = parse_sidecar_config(base.to_string().as_bytes())
            .unwrap()
            .unwrap()
        else {
            panic!("expected DFlash2Config");
        };
        assert_eq!(
            after_cfg.selector_softcap_mode,
            SelectorSoftcapMode::AfterCorrection
        );

        base["dflash_config"]["selector_softcap_mode"] = serde_json::json!("invalid_mode");
        let err = parse_sidecar_config(base.to_string().as_bytes())
            .expect_err("unknown selector_softcap_mode must fail");
        assert!(err.contains("selector_softcap_mode"), "err={err}");
    }

    #[test]
    fn validates_inkling2_looped_dflash2_config() {
        let raw_drafter = r#"{
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "final_logit_softcapping": 30.0,
    "mask_token_id": 200056,
    "selector_rank": 256,
    "selector_softcap_mode": "after_correction",
    "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]
  },
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 6912,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "max_position_embeddings": 1048576,
  "model_type": "qwen3",
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 48,
  "rms_norm_eps": 1e-06,
  "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
  "sliding_window": 2048,
  "use_sliding_window": true,
  "vocab_size": 201024
}"#;
        let parsed = parse_sidecar_config(raw_drafter.as_bytes())
            .expect("inkling dflash2 parse")
            .expect("inkling dflash2 arch");
        let SidecarConfig::DFlash2(cfg) = &parsed else {
            panic!("expected DFlash2Config");
        };
        assert!(!cfg.is_causal);
        assert_eq!(
            cfg.selector_softcap_mode,
            SelectorSoftcapMode::AfterCorrection
        );
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));
        assert_eq!(cfg.num_target_layers, Some(48));
        assert_eq!(cfg.target_layer_ids, vec![5, 23, 41, 48]);

        let target_raw = serde_json::json!({
            "architectures": ["Inkling2LoopForCausalLM"],
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "vocab_size": 201024,
            "num_hidden_layers": 24,
            "loop_layer_index_start": 6,
            "loop_layer_index_end": 18,
            "loop_num_passes": 3,
            "num_attention_heads": 18,
            "num_key_value_heads": 2,
            "head_dim": 128
        });
        let target =
            load_hf_config_bytes(target_raw.to_string().as_bytes()).expect("inkling target");
        assert_eq!(effective_target_layers(&target), 48);
        assert!(parsed.validate_against_target(&target).is_ok());

        let mut bad_tap = cfg.clone();
        bad_tap.target_layer_ids[3] = 49;
        assert!(
            SidecarConfig::DFlash2(bad_tap)
                .validate_against_target(&target)
                .is_err()
        );

        let mut bad_layers = cfg.clone();
        bad_layers.num_target_layers = Some(24);
        assert!(
            SidecarConfig::DFlash2(bad_layers)
                .validate_against_target(&target)
                .is_err()
        );
    }

    #[test]
    fn validates_glimmer_1_5_dflash2_and_int4_configs() {
        let bf16_json = r#"{
  "architectures": ["DFlash2DraftModel"],
  "model_type": "qwen3",
  "hidden_size": 6656,
  "intermediate_size": 19968,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-05,
  "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
  "vocab_size": 202048,
  "max_position_embeddings": 1048576,
  "hidden_act": "silu",
  "attention_bias": false,
  "tie_word_embeddings": false,
  "is_causal": false,
  "num_target_layers": 52,
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 201818,
    "target_layer_ids": [1, 13, 25, 37, 49],
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16
  },
  "sliding_window": 2048,
  "use_sliding_window": true
}"#;
        let int4_json = r#"{
  "architectures": ["DFlash2DraftModel"],
  "model_type": "qwen3",
  "hidden_size": 6656,
  "intermediate_size": 19968,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-05,
  "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
  "vocab_size": 202048,
  "max_position_embeddings": 1048576,
  "hidden_act": "silu",
  "attention_bias": false,
  "tie_word_embeddings": false,
  "is_causal": false,
  "num_target_layers": 52,
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 201818,
    "target_layer_ids": [1, 13, 25, 37, 49],
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16
  },
  "sliding_window": 2048,
  "use_sliding_window": true,
  "quantization_config": {
    "quant_method": "fractional_q4",
    "bits": 4,
    "group_size": 256,
    "format": "packed",
    "packed_layout": "see packed_quant_config.json"
  }
}"#;
        let target_raw = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "vocab_size": 202048,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128
            }
        });
        let target =
            load_hf_config_bytes(target_raw.to_string().as_bytes()).expect("glimmer target");

        for raw in [bf16_json, int4_json] {
            let parsed = parse_sidecar_config(raw.as_bytes())
                .expect("glimmer dflash2 parse")
                .expect("glimmer dflash2 arch");
            let SidecarConfig::DFlash2(cfg) = &parsed else {
                panic!("expected DFlash2Config");
            };
            assert!(!cfg.is_causal);
            assert_eq!(cfg.block_size, 16);
            assert_eq!(cfg.num_target_layers, Some(52));
            assert_eq!(cfg.target_layer_ids, vec![1, 13, 25, 37, 49]);
            assert_eq!(
                cfg.selector_softcap_mode,
                SelectorSoftcapMode::BeforeCorrection
            );
            assert!(parsed.validate_against_target(&target).is_ok());
        }
    }
}
