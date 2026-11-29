//! Parity tests against fixtures dumped from the frozen Go reference.
//!
//! Every model fixture carries the raw HF config bytes, every exported
//! `HFConfig` field, the detected spec and every `ArchNames` field (with the
//! same layer/expert slots the Go tool uses), plus the RoPE inverse frequencies
//! and cos/sin tables as raw bits.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use mantle_model::{
    ArchNames, ArchSpec, ExpertFn, HFConfig, ModelError, NameFn, NameListFn, OutputFn, detect_arch,
    layer_rope_for_config, layer_zero_tail_rope_for_config, precompute_rope_tables, rope_table_row,
};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

/// Fixture presence, with the reason printed once when the generated set is
/// absent.
fn have_fixtures() -> bool {
    let dir = fixtures_dir();
    if dir.join("report.json").exists() {
        return true;
    }
    eprintln!(
        "skip: {} absent; generate with tools/model-fixtures in the Go reference",
        dir.display()
    );
    false
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|err| panic!("parse {}: {err}", path.display()))
}

fn hex_value(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        b'A'..=b'F' => c - b'A' + 10,
        _ => panic!("invalid hex digit {c}"),
    }
}

fn hex_decode(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "odd hex length");
    let bytes = text.as_bytes();
    (0..bytes.len() / 2)
        .map(|index| (hex_value(bytes[2 * index]) << 4) | hex_value(bytes[2 * index + 1]))
        .collect()
}

fn hex_u64(value: &Value) -> u64 {
    let text = value.as_str().expect("hex string");
    assert!(text.len() == 16, "expected 16 hex digits, got {text}");
    let bytes = hex_decode(text);
    u64::from_be_bytes(bytes.try_into().expect("8 bytes"))
}

fn hex_u32(value: &Value) -> u32 {
    let text = value.as_str().expect("hex string");
    assert!(text.len() == 8, "expected 8 hex digits, got {text}");
    let bytes = hex_decode(text);
    u32::from_be_bytes(bytes.try_into().expect("4 bytes"))
}

/// Recursively compares JSON. Numbers are compared as f64 bits (Go emits an
/// integer for a float whose value is integral), and JSON `null` is treated as
/// an empty array because the port cannot distinguish a nil slice from an
/// empty one.
fn assert_json_eq(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Null, Value::Null) => {}
        (Value::Null, Value::Array(items)) if items.is_empty() => {}
        (Value::Array(items), Value::Null) if items.is_empty() => {}
        (Value::Array(left), Value::Array(right)) => {
            assert_eq!(left.len(), right.len(), "{path}: array length");
            for (index, (l, r)) in left.iter().zip(right.iter()).enumerate() {
                assert_json_eq(l, r, &format!("{path}[{index}]"));
            }
        }
        (Value::Object(left), Value::Object(right)) => {
            let left_keys: BTreeSet<&String> = left.keys().collect();
            let right_keys: BTreeSet<&String> = right.keys().collect();
            assert_eq!(left_keys, right_keys, "{path}: object keys");
            for key in left_keys {
                assert_json_eq(&left[key], &right[key], &format!("{path}.{key}"));
            }
        }
        (Value::Number(left), Value::Number(right)) => {
            let left = left.as_f64().expect("number");
            let right = right.as_f64().expect("number");
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "{path}: number {left} vs {right}"
            );
        }
        (Value::String(left), Value::String(right)) => assert_eq!(left, right, "{path}"),
        (Value::Bool(left), Value::Bool(right)) => assert_eq!(left, right, "{path}"),
        _ => panic!("{path}: type mismatch: {actual} vs {expected}"),
    }
}

fn to_value<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

/// Rebuilds the Go tool's reflection dump of every exported HFConfig field.
fn config_to_json(cfg: &HFConfig) -> Value {
    let mut map = Map::new();
    macro_rules! field {
        ($name:literal, $value:expr) => {
            map.insert($name.to_string(), $value);
        };
    }
    field!("ModelType", to_value(&cfg.model_type));
    field!("Architectures", to_value(&cfg.architectures));
    field!("BlockDim", json!(cfg.block_dim));
    field!("ConvLCache", json!(cfg.conv_l_cache));
    field!("LayerTypes", to_value(&cfg.layer_types));
    field!("NormEps", json!(cfg.norm_eps));
    field!("MaxPosition", json!(cfg.max_position_embeddings));
    field!("NumAttentionHeads", json!(cfg.num_attention_heads));
    field!("NumKeyValueHeads", json!(cfg.num_key_value_heads));
    field!(
        "NumGlobalKeyValueHeads",
        json!(cfg.num_global_key_value_heads)
    );
    field!("RopeScaling", to_value(&cfg.rope_scaling));
    field!("RopeParameters", to_value(&cfg.rope_parameters));
    field!(
        "RopeParametersByType",
        to_value(&cfg.rope_parameters_by_type)
    );
    field!("NoRopeLayerInterval", json!(cfg.no_rope_layer_interval));
    field!("MoEIntermediateSize", json!(cfg.moe_intermediate_size));
    field!("NumDenseLayers", json!(cfg.num_dense_layers));
    field!("NumSharedExperts", json!(cfg.num_shared_experts));
    field!("RouteScale", json!(cfg.route_scale));
    field!("SlidingWindow", json!(cfg.sliding_window));
    field!(
        "SlidingWindowPattern",
        to_value(&cfg.sliding_window_pattern)
    );
    field!("SharedKVLayers", json!(cfg.shared_kv_layers));
    field!("SharedKVLayersAlt", json!(cfg.shared_kv_layers_alt));
    field!("NumKVSharedLayers", json!(cfg.num_kv_shared_layers));
    field!("GlobalAttnEveryN", json!(cfg.global_attn_every_n_layers));
    field!("AttentionBias", json!(cfg.attention_bias));
    field!("AttnOutputGate", json!(cfg.attn_output_gate));
    field!("AttentionKEqualV", json!(cfg.attention_k_eq_v));
    field!("MuPEnabled", json!(cfg.mup_enabled));
    field!("EnableMoEBlock", json!(cfg.enable_moe_block));
    field!("TopKExperts", json!(cfg.top_k_experts));
    field!("UseDoubleWideMLP", json!(cfg.use_double_wide_mlp));
    field!("HiddenSize", json!(cfg.hidden_size));
    field!("GlobalHeadDim", json!(cfg.global_head_dim));
    field!(
        "HiddenSizePerLayerInput",
        json!(cfg.hidden_size_per_layer_input)
    );
    field!(
        "VocabSizePerLayerInput",
        json!(cfg.vocab_size_per_layer_input)
    );
    field!(
        "ActivationSparsity",
        to_value(&cfg.activation_sparsity_pattern)
    );
    field!("AltUpActiveIdx", json!(cfg.altup_active_idx));
    field!("AltUpCoefClip", json!(cfg.altup_coef_clip));
    field!("AltUpCorrectScale", json!(cfg.altup_correct_scale));
    field!("AltUpNumInputs", json!(cfg.altup_num_inputs));
    field!("LaurelRank", json!(cfg.laurel_rank));
    field!("IntermediateSize", json!(cfg.intermediate_size.0));
    field!("FeedForwardLength", to_value(&cfg.feed_forward_length));
    field!("NumHiddenLayers", json!(cfg.num_hidden_layers));
    field!("HeadDim", json!(cfg.head_dim));
    field!("LinearConvKernel", json!(cfg.linear_conv_kernel_dim));
    field!("LinearKeyHeadDim", json!(cfg.linear_key_head_dim));
    field!("LinearValueHeadDim", json!(cfg.linear_value_head_dim));
    field!("LinearNumKeyHeads", json!(cfg.linear_num_key_heads));
    field!("LinearNumValueHeads", json!(cfg.linear_num_value_heads));
    field!("RMSNormEps", json!(cfg.rms_norm_eps));
    field!("LayerNormEps", json!(cfg.layer_norm_eps));
    field!("VocabSize", json!(cfg.vocab_size));
    field!("RopeTheta", json!(cfg.rope_theta));
    field!("RopeLocalBaseFreq", json!(cfg.rope_local_base_freq));
    field!("HiddenActivation", to_value(&cfg.hidden_activation));
    field!("AttnLogitSoftcapping", json!(cfg.attn_logit_softcapping));
    field!("FinalLogitSoftcapping", json!(cfg.final_logit_softcapping));
    field!("EmbeddingMultiplier", json!(cfg.embedding_multiplier));
    field!("LMHeadMultiplier", json!(cfg.lm_head_multiplier));
    field!("AttentionMultiplier", json!(cfg.attention_multiplier));
    field!("LogitsScaling", json!(cfg.logits_scaling));
    field!("ResidualMultiplier", json!(cfg.residual_multiplier));
    field!("AttentionInMultiplier", json!(cfg.attention_in_multiplier));
    field!(
        "AttentionOutMultiplier",
        json!(cfg.attention_out_multiplier)
    );
    field!("SSMInMultiplier", json!(cfg.ssm_in_multiplier));
    field!("SSMOutMultiplier", json!(cfg.ssm_out_multiplier));
    field!("SSMMultipliers", to_value(&cfg.ssm_multipliers));
    field!("MambaChunkSize", json!(cfg.mamba_chunk_size));
    field!("MambaConvBias", json!(cfg.mamba_conv_bias));
    field!("MambaDConv", json!(cfg.mamba_d_conv));
    field!("MambaDHead", json!(cfg.mamba_d_head));
    field!("MambaDSSM", json!(cfg.mamba_d_ssm));
    field!("MambaDState", json!(cfg.mamba_d_state));
    field!("MambaExpand", json!(cfg.mamba_expand));
    field!("MambaNGroups", json!(cfg.mamba_n_groups));
    field!("MambaNHeads", json!(cfg.mamba_n_heads));
    field!("MambaNormBeforeGate", json!(cfg.mamba_norm_before_gate));
    field!("MambaProjBias", json!(cfg.mamba_proj_bias));
    field!("MambaRMSNorm", json!(cfg.mamba_rms_norm));
    field!("MambaUseMLP", json!(cfg.mamba_use_mlp));
    field!("TimeStepFloor", json!(cfg.time_step_floor));
    field!("TimeStepMax", json!(cfg.time_step_max));
    field!("TimeStepMin", json!(cfg.time_step_min));
    field!("TimeStepRank", to_value(&cfg.time_step_rank));
    field!("NumLocalExperts", json!(cfg.num_local_experts));
    field!("NumExperts", json!(cfg.num_experts));
    field!("NExpert", json!(cfg.n_expert));
    field!("NumExpertsPerTok", json!(cfg.num_experts_per_tok));
    field!("MoENumExperts", json!(cfg.moe_num_experts));
    field!("MoENumExpertsUsed", json!(cfg.moe_num_experts_used));
    field!("VisionConfig", to_value(&cfg.vision_config));
    field!("ImageTokenID", json!(cfg.image_token_id));
    field!("VideoTokenID", json!(cfg.video_token_id));
    field!("VisionStartTokenID", json!(cfg.vision_start_token_id));
    field!("VisionEndTokenID", json!(cfg.vision_end_token_id));
    field!("DownsampleFactor", json!(cfg.downsample_factor));
    field!("ProjectorHiddenSize", json!(cfg.projector_hidden_size));
    field!("ProjectorHiddenAct", to_value(&cfg.projector_hidden_act));
    field!("ProjectorLayerNormEps", json!(cfg.projector_layer_norm_eps));
    field!("ProjectorBias", json!(cfg.projector_bias));
    field!("AudioEncoderConfig", to_value(&cfg.audio_encoder_config));
    field!("AudioTokenID", json!(cfg.audio_token_id));
    field!("AudioStartTokenID", json!(cfg.audio_start_token_id));
    field!("AudioOutTokenID", json!(cfg.audio_out_token_id));
    Value::Object(map)
}

fn name_string(value: &str) -> Value {
    Value::String(value.to_string())
}

fn name_list(value: Vec<String>) -> Value {
    if value.is_empty() {
        Value::Null
    } else {
        json!(value)
    }
}

fn name_fn(value: &Option<NameFn>) -> Value {
    match value {
        None => json!({"set": false}),
        Some(function) => {
            let mut layers = Map::new();
            for layer in [0i64, 1, 2] {
                layers.insert(layer.to_string(), name_string(&function(layer)));
            }
            json!({"set": true, "value": layers})
        }
    }
}

fn name_list_fn(value: &Option<NameListFn>) -> Value {
    match value {
        None => json!({"set": false}),
        Some(function) => {
            let mut layers = Map::new();
            for layer in [0i64, 1, 2] {
                layers.insert(layer.to_string(), name_list(function(layer)));
            }
            json!({"set": true, "value": layers})
        }
    }
}

fn output_fn(value: &Option<OutputFn>) -> Value {
    match value {
        None => json!({"set": false}),
        Some(function) => json!({"set": true, "value": name_list(function())}),
    }
}

fn expert_fn(value: &Option<ExpertFn>) -> Value {
    match value {
        None => json!({"set": false}),
        Some(function) => {
            let mut calls = Map::new();
            for (layer, expert) in [(0i64, 0i64), (1, 2), (3, 4)] {
                calls.insert(
                    format!("{layer},{expert}"),
                    name_string(&function(layer, expert)),
                );
            }
            json!({"set": true, "value": calls})
        }
    }
}

macro_rules! names_map {
    ($names:expr; $($key:literal => $field:ident : $kind:ident),+ $(,)?) => {{
        let mut map = Map::new();
        $(
            map.insert($key.to_string(), $kind(&$names.$field));
        )+
        Value::Object(map)
    }};
}

fn names_to_json(names: &ArchNames) -> Value {
    names_map!(names;
        "Embedding" => embedding : name_string,
        "OutputNorm" => output_norm : name_string,
        "OutputCandidates" => output_candidates : output_fn,
        "AttnNorm" => attn_norm : name_fn,
        "FfnNorm" => ffn_norm : name_fn,
        "AttnNormCandidates" => attn_norm_candidates : name_list_fn,
        "FfnNormCandidates" => ffn_norm_candidates : name_list_fn,
        "PostAttnNormCandidates" => post_attn_norm_candidates : name_list_fn,
        "PostFfnNormCandidates" => post_ffn_norm_candidates : name_list_fn,
        "QNormCandidates" => q_norm_candidates : name_list_fn,
        "KNormCandidates" => k_norm_candidates : name_list_fn,
        "Wq" => wq : name_fn,
        "Wk" => wk : name_fn,
        "Wv" => wv : name_fn,
        "Wo" => wo : name_fn,
        "AttnGate" => attn_gate : name_fn,
        "WqBias" => wq_bias : name_fn,
        "WkBias" => wk_bias : name_fn,
        "WvBias" => wv_bias : name_fn,
        "FfnUp" => ffn_up : name_fn,
        "FfnGate" => ffn_gate : name_fn,
        "FfnDown" => ffn_down : name_fn,
        "FfnGateUp" => ffn_gate_up : name_fn,
        "PerLayerEmbedding" => per_layer_embedding : name_string,
        "PerLayerModelProjection" => per_layer_model_projection : name_string,
        "PerLayerProjectionNorm" => per_layer_projection_norm : name_string,
        "PerLayerInputGate" => per_layer_input_gate : name_fn,
        "PerLayerInputProj" => per_layer_input_proj : name_fn,
        "PostPerLayerInputNorm" => post_per_layer_input_norm : name_fn,
        "LayerScalar" => layer_scalar : name_fn,
        "AltUpProjection" => altup_projection : name_fn,
        "AltUpUnembedProjection" => altup_unembed_projection : name_fn,
        "AltUpCorrectOutputScale" => altup_correct_output_scale : name_fn,
        "AltUpCorrectionCoefs" => altup_correction_coefs : name_fn,
        "AltUpPredictionCoefs" => altup_prediction_coefs : name_fn,
        "AltUpModalityRouter" => altup_modality_router : name_fn,
        "AltUpRouterNorm" => altup_router_norm : name_fn,
        "LaurelLeft" => laurel_left : name_fn,
        "LaurelRight" => laurel_right : name_fn,
        "LaurelPostNorm" => laurel_post_norm : name_fn,
        "Gemma4RouterProj" => gemma4_router_proj : name_fn,
        "Gemma4RouterScale" => gemma4_router_scale : name_fn,
        "Gemma4RouterPerExpertScale" => gemma4_router_per_expert_scale : name_fn,
        "Gemma4ExpertsGateUp" => gemma4_experts_gate_up : name_fn,
        "Gemma4ExpertsDown" => gemma4_experts_down : name_fn,
        "Gemma4PreFfnNorm2" => gemma4_pre_ffn_norm2 : name_fn,
        "Gemma4PostFfnNorm1" => gemma4_post_ffn_norm1 : name_fn,
        "Gemma4PostFfnNorm2" => gemma4_post_ffn_norm2 : name_fn,
        "MoERouter" => moe_router : name_fn,
        "MoEExpertBias" => moe_expert_bias : name_fn,
        "MoESharedUp" => moe_shared_up : name_fn,
        "MoESharedGate" => moe_shared_gate : name_fn,
        "MoESharedDown" => moe_shared_down : name_fn,
        "MoEExpertUp" => moe_expert_up : expert_fn,
        "MoEExpertGate" => moe_expert_gate : expert_fn,
        "MoEExpertDown" => moe_expert_down : expert_fn,
        "ShortConvKernel" => short_conv_kernel : name_fn,
        "ShortConvInProj" => short_conv_in_proj : name_fn,
        "ShortConvOutProj" => short_conv_out_proj : name_fn,
        "DeltaQKVProj" => delta_qkv_proj : name_fn,
        "DeltaAProj" => delta_a_proj : name_fn,
        "DeltaBProj" => delta_b_proj : name_fn,
        "DeltaZProj" => delta_z_proj : name_fn,
        "DeltaOutProj" => delta_out_proj : name_fn,
        "DeltaConv" => delta_conv : name_fn,
        "DeltaNorm" => delta_norm : name_fn,
        "DeltaALog" => delta_a_log : name_fn,
        "DeltaDTBias" => delta_dt_bias : name_fn,
        "MambaInProj" => mamba_in_proj : name_fn,
        "MambaOutProj" => mamba_out_proj : name_fn,
        "MambaConv" => mamba_conv : name_fn,
        "MambaConvBias" => mamba_conv_bias : name_fn,
        "MambaALog" => mamba_a_log : name_fn,
        "MambaD" => mamba_d : name_fn,
        "MambaDTBias" => mamba_dt_bias : name_fn,
        "MambaNorm" => mamba_norm : name_fn,
    )
}

fn spec_to_json(spec: &ArchSpec) -> Value {
    json!({
        "name": to_value(&spec.name),
        "has_qk_norm": spec.has_qk_norm,
        "use_layer_types": spec.use_layer_types,
        "rope_local_only": spec.rope_local_only,
        "zero_tail_partial_rope": spec.zero_tail_partial_rope,
        "names": names_to_json(&spec.names),
    })
}

fn classify_error(error: &ModelError) -> &'static str {
    match error {
        ModelError::Dspark => "dspark",
        ModelError::MoeUnsupported => "moe_unsupported",
        ModelError::UnsupportedArchitecture { .. } => "unsupported",
        _ => "other",
    }
}

fn head_dim_for(cfg: &HFConfig) -> Option<i64> {
    let head_dim = if cfg.head_dim > 0 {
        cfg.head_dim
    } else if cfg.num_attention_heads > 0 && cfg.hidden_size > 0 {
        cfg.hidden_size / cfg.num_attention_heads
    } else {
        0
    };
    (head_dim > 0).then_some(head_dim)
}

fn rope_base_for_layer_type(cfg: &HFConfig, layer_type: &str) -> f64 {
    let mut params = cfg.rope_parameters.as_ref();
    if let Some(by_type) = &cfg.rope_parameters_by_type
        && let Some(candidate) = by_type.get(layer_type)
    {
        params = Some(candidate);
    }
    let mut base = cfg.rope_theta;
    if let Some(params) = params
        && params.rope_theta > 0.0
    {
        base = params.rope_theta;
    }
    if base <= 0.0 {
        base = 10_000.0;
    }
    base
}

fn candidate_layer_types(cfg: &HFConfig) -> Vec<String> {
    let mut types = BTreeSet::new();
    types.insert("full_attention".to_string());
    if let Some(by_type) = &cfg.rope_parameters_by_type {
        for key in by_type.keys() {
            types.insert(key.clone());
        }
    }
    if cfg.layer_types.iter().any(|t| t == "sliding_attention") {
        types.insert("sliding_attention".to_string());
    }
    types.into_iter().collect()
}

fn assert_bits_f64(actual: f64, expected: &Value, path: &str) {
    assert_eq!(actual.to_bits(), hex_u64(expected), "{path}");
}

fn assert_bits_f32(actual: f32, expected: &Value, path: &str) {
    assert_eq!(actual.to_bits(), hex_u32(expected), "{path}");
}

fn assert_bits_slice_f32(actual: &[f32], expected: &Value, path: &str) {
    let expected = expected.as_array().expect("bit array");
    assert_eq!(actual.len(), expected.len(), "{path}: length");
    for (index, value) in actual.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            hex_u32(&expected[index]),
            "{path}[{index}]"
        );
    }
}

/// Recomputes one rope profile and compares it with the fixture entry.
fn check_profile(
    cfg: &HFConfig,
    zero_tail: bool,
    layer_type: &str,
    head_dim: i64,
    profile: &Value,
) {
    let path = format!("profile {layer_type}");
    assert_eq!(
        rope_base_for_layer_type(cfg, layer_type).to_bits(),
        profile["base"].as_f64().expect("base").to_bits(),
        "{path}: base"
    );

    let computed = if zero_tail {
        layer_zero_tail_rope_for_config(cfg, layer_type, head_dim)
    } else {
        layer_rope_for_config(cfg, layer_type, head_dim)
    };
    let (inv_freq, scale) = match computed {
        Ok(value) => value,
        Err(error) => panic!("{path}: {error}"),
    };

    let inv_bits = profile["inv_freq_bits"].as_array().expect("inv freq bits");
    assert_eq!(inv_freq.len(), inv_bits.len(), "{path}: inv freq length");
    for (index, value) in inv_freq.iter().enumerate() {
        assert_bits_f64(*value, &inv_bits[index], &format!("{path}.inv[{index}]"));
    }
    assert_bits_f32(
        scale,
        &profile["attn_scale_bits"],
        &format!("{path}.attn_scale"),
    );

    let positions = profile["positions"].as_array().expect("positions");
    let cos_bits = profile["cos_bits"].as_array().expect("cos bits");
    let sin_bits = profile["sin_bits"].as_array().expect("sin bits");
    for (row, position) in positions.iter().enumerate() {
        let position = position.as_u64().expect("position") as usize;
        let (cos, sin) = rope_table_row(&inv_freq, position, scale);
        assert_bits_slice_f32(&cos, &cos_bits[row], &format!("{path}.cos[{position}]"));
        assert_bits_slice_f32(&sin, &sin_bits[row], &format!("{path}.sin[{position}]"));
    }

    let full_context = profile["full_max_context"].as_u64().expect("full max ctx") as usize;
    let full = precompute_rope_tables(&inv_freq, full_context, scale);
    assert_bits_slice_f32(
        &full.cos,
        &profile["full_cos_bits"],
        &format!("{path}.full_cos"),
    );
    assert_bits_slice_f32(
        &full.sin,
        &profile["full_sin_bits"],
        &format!("{path}.full_sin"),
    );
}

fn check_model_fixture(fixture: &Value, file: &str) {
    let raw = hex_decode(fixture["config_raw_hex"].as_str().expect("raw config hex"));
    let mut cfg = mantle_model::load_hf_config_bytes(&raw)
        .unwrap_or_else(|err| panic!("{file}: load config: {err}"));
    let detected = detect_arch(&mut cfg);

    assert_json_eq(
        &config_to_json(&cfg),
        &fixture["config"],
        &format!("{file}.config"),
    );

    match detected {
        Ok(spec) => {
            assert_eq!(
                spec.name,
                fixture["arch"].as_str().expect("arch"),
                "{file}: arch"
            );
            assert_json_eq(
                &spec_to_json(&spec),
                &fixture["spec"],
                &format!("{file}.spec"),
            );

            let head_dim = head_dim_for(&cfg).expect("head dim");
            let profiles = fixture["rope_profiles"].as_array().expect("profiles");
            let expected_types: Vec<&str> = profiles
                .iter()
                .map(|profile| profile["layer_type"].as_str().expect("layer type"))
                .collect();
            let computed_types = candidate_layer_types(&cfg);
            assert_eq!(
                computed_types
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                expected_types,
                "{file}: rope profile layer types"
            );
            for profile in profiles {
                let layer_type = profile["layer_type"].as_str().expect("layer type");
                check_profile(
                    &cfg,
                    spec.zero_tail_partial_rope,
                    layer_type,
                    head_dim,
                    profile,
                );
            }
        }
        Err(error) => {
            assert_eq!(
                classify_error(&error),
                fixture["detect_error"].as_str().expect("detect_error"),
                "{file}: detect error"
            );
        }
    }
}

#[test]
fn every_model_fixture_parses_and_matches() {
    if !have_fixtures() {
        return;
    }
    let dir = fixtures_dir();
    let mut checked = 0usize;
    let entries = std::fs::read_dir(&dir).expect("read fixtures");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !name.ends_with(".json") || name == "report.json" || name.starts_with("synthetic") {
            continue;
        }
        let fixture = read_json(&path);
        check_model_fixture(&fixture, name);
        checked += 1;
    }
    assert!(
        checked >= 33,
        "expected at least 33 model fixtures, got {checked}"
    );
}

#[test]
fn report_lists_invalid_magic_and_valid_models() {
    if !have_fixtures() {
        return;
    }
    let report = read_json(&fixtures_dir().join("report.json"));
    let entries = report["entries"].as_array().expect("entries");
    assert_eq!(entries.len(), 34, "corpus size");

    let invalid = entries
        .iter()
        .find(|entry| entry["file"] == "gemma-3-270m-it.uq8.mcf")
        .expect("invalid file entry");
    assert_eq!(invalid["status"], "invalid_magic");
    assert!(
        invalid["reason"]
            .as_str()
            .expect("reason")
            .contains("magic"),
        "invalid-magic reason should name the magic: {}",
        invalid["reason"]
    );

    let valid: Vec<&Value> = entries
        .iter()
        .filter(|entry| entry["status"] != "invalid_magic")
        .collect();
    assert_eq!(valid.len(), 33, "valid models");
    for entry in valid {
        let name = entry["file"].as_str().expect("file");
        let fixture_name = name.strip_suffix(".mcf").expect("mcf suffix");
        assert!(
            fixtures_dir().join(format!("{fixture_name}.json")).exists(),
            "missing fixture for {name}"
        );
    }
}

#[test]
fn synthetic_all_fields_configs_match() {
    if !have_fixtures() {
        return;
    }
    let root = read_json(&fixtures_dir().join("synthetic_configs.json"));
    let cases = root["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 2, "synthetic config case count");
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let raw = hex_decode(case["config_raw_hex"].as_str().expect("raw config hex"));
        let cfg = mantle_model::load_hf_config_bytes(&raw)
            .unwrap_or_else(|err| panic!("{name}: load: {err}"));
        assert_json_eq(&config_to_json(&cfg), &case["config"], name);
    }
}

#[test]
fn synthetic_specs_match() {
    if !have_fixtures() {
        return;
    }
    let root = read_json(&fixtures_dir().join("synthetic_specs.json"));
    let cases = root["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 8, "synthetic spec case count");
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let raw = hex_decode(case["config_raw_hex"].as_str().expect("raw config hex"));
        let mut cfg = mantle_model::load_hf_config_bytes(&raw)
            .unwrap_or_else(|err| panic!("{name}: load: {err}"));
        let spec = detect_arch(&mut cfg).unwrap_or_else(|err| panic!("{name}: detect: {err}"));
        assert_eq!(spec.name, case["arch"].as_str().expect("arch"), "{name}");
        assert_json_eq(&spec_to_json(&spec), &case["spec"], name);
    }
}

#[test]
fn synthetic_scaling_modes_match() {
    if !have_fixtures() {
        return;
    }
    let root = read_json(&fixtures_dir().join("synthetic_rope.json"));
    let cases = root["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 9, "synthetic case count");
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let raw = hex_decode(case["config_raw_hex"].as_str().expect("raw config hex"));
        let mut cfg = mantle_model::load_hf_config_bytes(&raw)
            .unwrap_or_else(|err| panic!("{name}: load: {err}"));
        let spec = detect_arch(&mut cfg).unwrap_or_else(|err| panic!("{name}: detect: {err}"));
        assert_eq!(spec.name, case["spec_name"].as_str().expect("spec name"));
        assert_eq!(
            spec.zero_tail_partial_rope,
            case["zero_tail_partial_rope"].as_bool().expect("zero tail")
        );
        let head_dim = case["head_dim"].as_i64().expect("head dim");
        let layer_type = case["layer_type"].as_str().expect("layer type");
        check_profile(
            &cfg,
            spec.zero_tail_partial_rope,
            layer_type,
            head_dim,
            &case["profile"],
        );
    }
}
