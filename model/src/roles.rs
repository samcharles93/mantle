//! Architecture-derived tensor roles and quantisation protection policy.
//!
//! The quantisation tools need to know what a tensor is (embedding, router,
//! routed expert, tower) without hand-maintained per-model globs. Roles are
//! classified from the architecture spec's own tensor naming tables, with leaf
//! name fallbacks when no spec is available.

use crate::arch::HFConfig;
use crate::modelspec::{ArchNames, ArchSpec, NameFn};

/// What a tensor is in the model, for quantisation policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TensorRole {
    DiffusionControl,
    Router,
    ControlGate,
    VisionTower,
    AudioTower,
    PredictionHead,
    Embedding,
    PerLayerInput,
    CoreMatrix,
    RoutedExpert,
    NonMatrix,
}

/// What allocation should do with a tensor by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleAction {
    /// Cannot safely be quantized (structural/float-read control tensors).
    MandatoryKeep,
    /// Kept unquantized by default policy unless explicitly pinned/overridden.
    DefaultKeep,
    /// Floored at the named method when it is present in the candidates.
    DefaultFloor(&'static str),
    /// Quantizable matrix optimized by probe/allocate or --method.
    Quantizable,
}

/// A tensor's classified role and default policy action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorClassification {
    pub role: TensorRole,
    pub default_action: RoleAction,
}

/// Parses a role name from the CLI (snake_case, kebab-case or camel no-case).
pub fn parse_role(raw: &str) -> Result<TensorRole, String> {
    let compact: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match compact.as_str() {
        "diffusioncontrol" => Ok(TensorRole::DiffusionControl),
        "router" => Ok(TensorRole::Router),
        "controlgate" | "gate" => Ok(TensorRole::ControlGate),
        "visiontower" | "vision" => Ok(TensorRole::VisionTower),
        "audiotower" | "audio" => Ok(TensorRole::AudioTower),
        "predictionhead" | "prediction" | "mtp" => Ok(TensorRole::PredictionHead),
        "embedding" | "embed" => Ok(TensorRole::Embedding),
        "perlayerinput" | "perlayer" => Ok(TensorRole::PerLayerInput),
        "corematrix" | "core" => Ok(TensorRole::CoreMatrix),
        "routedexpert" | "expert" | "routed" => Ok(TensorRole::RoutedExpert),
        "nonmatrix" => Ok(TensorRole::NonMatrix),
        _ => Err(format!("unknown tensor role {raw:?}")),
    }
}

const VISION_PREFIXES: &[&str] = &[
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "vision_tower.",
    "model.vision_adapter.",
    "vision_adapter.",
    "model.vision_projection.",
    "vision_projection.",
    "model.vision_model.",
    "vision_model.",
    "model.multi_modal_projector.",
    "multi_modal_projector.",
    "embed_vision.",
    "model.embed_vision.",
];

const AUDIO_PREFIXES: &[&str] = &[
    "model.audio_encoder.",
    "audio_encoder.",
    "model.audio_projector.",
    "audio_projector.",
    "model.audio_tower.",
    "audio_tower.",
    "embed_audio.",
    "model.embed_audio.",
];

fn classification(role: TensorRole, action: RoleAction) -> TensorClassification {
    TensorClassification {
        role,
        default_action: action,
    }
}

fn is_diffusion_control(name: &str) -> bool {
    let marker = |part: &str| {
        name.starts_with(part)
            || name.contains(&format!(".{part}"))
            || name.contains(&format!("_{part}_"))
            || name.contains(&format!("/{part}/"))
    };
    marker("replaid_")
        || name.contains("replaid")
            && (name.contains("gamma_bounds") || name.contains("noise_schedule"))
        || name.contains(".replaid")
        || name.contains(".gamma_bounds")
        || name.starts_with("gamma_bounds")
        || name.contains(".noise_schedule")
        || name.starts_with("noise_schedule")
}

fn matches_name_fn(field: &Option<NameFn>, name: &str, layers: &[i64]) -> bool {
    let Some(field) = field else {
        return false;
    };
    layers.iter().any(|&layer| field(layer) == name)
}

fn matches_output_candidates(names: &ArchNames, name: &str) -> bool {
    names
        .output_candidates
        .as_ref()
        .is_some_and(|outputs| outputs().iter().any(|candidate| candidate == name))
}

fn layer_range(cfg: Option<&HFConfig>) -> Vec<i64> {
    let Some(cfg) = cfg else {
        return Vec::new();
    };
    let n = cfg.num_hidden_layers.clamp(0, 4096);
    (0..n).collect()
}

fn is_float_read_control(name: &str) -> bool {
    name.contains(".attn_res.attn_queries.")
        || name.ends_with("middle_cycle_cross_pass_queries")
        || name.ends_with("middle_cycle_cross_pass_kv_queries")
        || name.ends_with("k_sconv.static_w")
        || name.ends_with("v_sconv.static_w")
        || name.ends_with("q_l2_clip.scale")
        || name.ends_with("rel_l2_clip.scale")
        || name.ends_with("rel_logits_proj.proj")
        || name == "mtp.fuse_weight"
        || name.ends_with(".mtp.fuse_weight")
        || name.ends_with(".pos_embed.weight")
        || name == "pos_embed.weight"
        || name.ends_with(".position_embedding.weight")
        || name.ends_with(".position_embedding")
        || name.ends_with(".position_embedding_table")
        || name.ends_with(".position_embedding_table.weight")
        || name.ends_with(".class_embedding")
        || name.ends_with(".cls_position_embedding")
}

fn is_router(spec: &ArchSpec, name: &str, layers: &[i64]) -> bool {
    let n = &spec.names;
    if matches_name_fn(&n.moe_router, name, layers)
        || matches_name_fn(&n.gemma4_router_proj, name, layers)
    {
        return true;
    }
    if let Some(zaya) = &n.zaya
        && (matches_name_fn(&zaya.router_down_weight, name, layers)
            || matches_name_fn(&zaya.router_mlp_fc1_weight, name, layers)
            || matches_name_fn(&zaya.router_mlp_fc2_weight, name, layers)
            || matches_name_fn(&zaya.router_mlp_out_proj, name, layers))
    {
        return true;
    }
    const SUFFIXES: &[&str] = &[
        ".mlp.gate.weight",
        ".feed_forward.gate.weight",
        ".router.proj.weight",
        ".router.gate.weight",
        ".router.down_proj.weight",
        ".mlp.gate.down_proj.weight",
        ".router_mlp.fc1.weight",
        ".router_mlp.fc2.weight",
        ".router_mlp.out_proj.weight",
    ];
    SUFFIXES.iter().any(|suffix| name.ends_with(suffix))
}

fn is_control_gate(spec: &ArchSpec, name: &str, layers: &[i64]) -> bool {
    let n = &spec.names;
    if matches_name_fn(&n.moe_shared_output_gate, name, layers)
        || matches_name_fn(&n.delta_a_proj, name, layers)
        || matches_name_fn(&n.delta_b_proj, name, layers)
    {
        return true;
    }
    if let Some(streams) = &n.streams {
        for mixer in [&streams.attn, &streams.ffn, &streams.head] {
            if matches_name_fn(&Some(mixer.down.clone()), name, layers)
                || matches_name_fn(&Some(mixer.up.clone()), name, layers)
                || matches_name_fn(&mixer.inject, name, layers)
            {
                return true;
            }
        }
    }
    if let Some(indexer) = &n.qsa_indexer
        && matches_name_fn(&Some(indexer.qk_proj.clone()), name, layers)
    {
        return true;
    }
    if let Some(ink) = &n.inkling {
        if !ink.attention_residual_output.is_empty() && name == ink.attention_residual_output {
            return true;
        }
        if matches_name_fn(&ink.rel_bias_proj, name, layers) {
            return true;
        }
        for &(field, gate_names) in &[
            (&ink.controller_down, &["attn", "key", "value", "mlp"][..]),
            (&ink.controller_forget, &["attn", "key", "value", "mlp"][..]),
            (&ink.controller_gain, &["attn", "key", "value", "mlp"][..]),
        ] {
            if let Some(field) = field
                && layers
                    .iter()
                    .any(|&layer| gate_names.iter().any(|&gate| field(layer, gate) == name))
            {
                return true;
            }
        }
    }
    const SUFFIXES: &[&str] = &[
        ".shared_expert_gate.weight",
        ".linear_attn.in_proj_a.weight",
        ".linear_attn.in_proj_b.weight",
        ".qsa_indexer.qk_proj.weight",
        ".indexer.index_qk_proj.weight",
        ".rel_logits_proj.proj",
        ".down_weight",
        ".forget_weight",
        ".gain_weight",
    ];
    SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) || name.contains(".controllers.")
}

fn is_embedding(spec: &ArchSpec, name: &str) -> bool {
    let n = &spec.names;
    if name == n.embedding || matches_output_candidates(n, name) {
        return true;
    }
    name.ends_with("embed_tokens.weight") || name.ends_with("lm_head.weight")
}

fn is_per_layer_input(spec: &ArchSpec, name: &str, layers: &[i64]) -> bool {
    let n = &spec.names;
    if name == n.per_layer_embedding || name == n.per_layer_model_projection {
        return true;
    }
    if name.contains(".per_layer_")
        || name.starts_with("per_layer_")
        || name.contains("per_layer")
        || name.contains("ngram_embed")
        || name.contains(".ple.")
    {
        return true;
    }
    if let Some(ple) = &n.per_layer_input_gate
        && matches_name_fn(&Some(ple.clone()), name, layers)
    {
        return true;
    }
    false
}

fn is_routed_expert(spec: &ArchSpec, name: &str, layers: &[i64]) -> bool {
    let n = &spec.names;
    if matches_name_fn(&n.moe_experts_gate_up, name, layers)
        || matches_name_fn(&n.moe_experts_down, name, layers)
        || matches_name_fn(&n.gemma4_experts_gate_up, name, layers)
        || matches_name_fn(&n.gemma4_experts_down, name, layers)
    {
        return true;
    }
    name.contains(".experts.") || name.contains("moe_expert")
}

fn is_prediction_head(spec: &ArchSpec, name: &str) -> bool {
    name.starts_with("mtp.")
        || name.contains(".mtp.")
        || name.starts_with("dspark.")
        || name.contains(".dspark.")
        || spec.names.zaya.as_ref().is_some_and(|zaya| {
            name == zaya.diffusion_output_layer
                || name == zaya.diffusion_markov_w1
                || name == zaya.diffusion_markov_w2
        })
        || name.starts_with("diffusion_output_layer")
        || name.starts_with("diffusion_markov_head")
        || name.contains(".diffusion_output_layer")
        || name.contains(".diffusion_markov_head")
}

/// Classifies a tensor from its architecture config/spec and shape.
pub fn classify_tensor_role_shape(
    cfg: Option<&HFConfig>,
    spec: Option<&ArchSpec>,
    name: &str,
    shape: &[usize],
) -> TensorClassification {
    if is_diffusion_control(name) {
        return classification(TensorRole::DiffusionControl, RoleAction::MandatoryKeep);
    }
    if is_float_read_control(name) {
        return classification(TensorRole::ControlGate, RoleAction::MandatoryKeep);
    }
    let rank = shape.len();
    let cols = shape.last().copied().unwrap_or(0);
    let is_non_matrix = !(2..=3).contains(&rank) || (rank == 3 && (shape[1] <= 1 || cols < 32));
    if is_non_matrix {
        return classification(TensorRole::NonMatrix, RoleAction::MandatoryKeep);
    }
    if VISION_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return classification(TensorRole::VisionTower, RoleAction::DefaultKeep);
    }
    if AUDIO_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return classification(TensorRole::AudioTower, RoleAction::DefaultKeep);
    }
    let spec_ref;
    let spec = match spec {
        Some(spec) => spec,
        None => {
            spec_ref = ArchSpec::default();
            &spec_ref
        }
    };
    if is_prediction_head(spec, name) {
        return classification(TensorRole::PredictionHead, RoleAction::DefaultKeep);
    }
    let layers = layer_range(cfg);
    if is_router(spec, name, &layers) {
        return classification(TensorRole::Router, RoleAction::DefaultKeep);
    }
    if is_control_gate(spec, name, &layers) {
        return classification(TensorRole::ControlGate, RoleAction::DefaultKeep);
    }
    if is_embedding(spec, name) {
        return classification(TensorRole::Embedding, RoleAction::DefaultFloor("q8"));
    }
    if is_per_layer_input(spec, name, &layers) {
        return classification(TensorRole::PerLayerInput, RoleAction::Quantizable);
    }
    if is_routed_expert(spec, name, &layers) {
        return classification(TensorRole::RoutedExpert, RoleAction::Quantizable);
    }
    classification(TensorRole::CoreMatrix, RoleAction::Quantizable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::detect_arch;
    use crate::arch::load_hf_config_bytes;
    use crate::modelspec::{
        afmoe_spec, gemma4_spec, lfm3_spec, lfm3_vl_spec, nemotron_labs_sigma_spec,
        qwen35_moe_spec, zaya_spec,
    };

    fn role_for(raw: &str, name: &str, shape: &[usize]) -> TensorClassification {
        let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("config");
        let spec = detect_arch(&mut cfg).expect("arch");
        classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape)
    }

    fn role_with(
        spec: &ArchSpec,
        layers: i64,
        name: &str,
        shape: &[usize],
    ) -> TensorClassification {
        let raw = format!("{{\"model_type\":\"test\",\"num_hidden_layers\":{layers}}}");
        let cfg = load_hf_config_bytes(raw.as_bytes()).expect("config");
        classify_tensor_role_shape(Some(&cfg), Some(spec), name, shape)
    }

    #[test]
    fn diffusion_guards_are_mandatory_keep() {
        for name in [
            "replaid_gate.weight",
            "model.layers.0.replaid_head.weight",
            "gamma_bounds.min.weight",
            "noise_schedule.weight",
        ] {
            let c = classify_tensor_role_shape(None, None, name, &[64, 64]);
            assert_eq!(c.role, TensorRole::DiffusionControl);
            assert_eq!(c.default_action, RoleAction::MandatoryKeep);
        }
    }

    #[test]
    fn non_matrices_and_convs_are_kept() {
        assert_eq!(
            classify_tensor_role_shape(None, None, "norm.weight", &[64]).role,
            TensorRole::NonMatrix
        );
        assert_eq!(
            classify_tensor_role_shape(None, None, "conv.weight", &[1, 1, 3]).default_action,
            RoleAction::MandatoryKeep
        );
        assert_eq!(
            classify_tensor_role_shape(None, None, "conv.weight", &[64, 1, 4]).role,
            TensorRole::NonMatrix
        );
        assert_eq!(
            classify_tensor_role_shape(
                None,
                None,
                "model.layers.0.mlp.experts.0.down_proj.weight",
                &[4, 64, 64],
            )
            .role,
            TensorRole::RoutedExpert
        );
    }

    #[test]
    fn qwen4_roles_cover_routers_gates_streams_embeddings_and_experts() {
        let raw = r#"{"model_type":"qwen4_moe","hidden_size":64,"num_hidden_layers":2,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":128}"#;
        let router = role_for(
            raw,
            "model.language_model.layers.0.mlp.gate.weight",
            &[8, 64],
        );
        assert_eq!(router.role, TensorRole::Router);
        assert_eq!(router.default_action, RoleAction::DefaultKeep);
        let gate = role_for(
            raw,
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            &[1, 64],
        );
        assert_eq!(gate.role, TensorRole::ControlGate);
        let delta = role_for(
            raw,
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            &[2, 64],
        );
        assert_eq!(delta.role, TensorRole::ControlGate);
        let mixer = role_for(
            raw,
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            &[8, 64],
        );
        assert_eq!(mixer.role, TensorRole::ControlGate);
        let embed = role_for(raw, "model.language_model.embed_tokens.weight", &[128, 64]);
        assert_eq!(embed.role, TensorRole::Embedding);
        assert_eq!(embed.default_action, RoleAction::DefaultFloor("q8"));
        let expert = role_for(
            raw,
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            &[4, 256, 64],
        );
        assert_eq!(expert.role, TensorRole::RoutedExpert);
        assert_eq!(expert.default_action, RoleAction::Quantizable);
    }

    #[test]
    fn towers_and_prediction_heads_are_default_kept() {
        let vision = classify_tensor_role_shape(
            None,
            None,
            "model.visual.patch_embed.proj.weight",
            &[64, 64],
        );
        assert_eq!(vision.role, TensorRole::VisionTower);
        assert_eq!(vision.default_action, RoleAction::DefaultKeep);
        let audio = classify_tensor_role_shape(
            None,
            None,
            "model.audio_encoder.layers.0.linear.weight",
            &[64, 64],
        );
        assert_eq!(audio.role, TensorRole::AudioTower);
        let mtp = classify_tensor_role_shape(
            None,
            None,
            "mtp.layers.0.self_attn.q_proj.weight",
            &[64, 64],
        );
        assert_eq!(mtp.role, TensorRole::PredictionHead);
        assert_eq!(mtp.default_action, RoleAction::DefaultKeep);
        let vl = lfm3_vl_spec();
        let projector = role_with(
            &vl,
            2,
            "model.multi_modal_projector.linear_1.weight",
            &[64, 64],
        );
        assert_eq!(projector.role, TensorRole::VisionTower);
        for glimmer_vis in [
            "model.vision_adapter.fc1.weight",
            "model.vision_projection.weight",
        ] {
            let cls = classify_tensor_role_shape(None, None, glimmer_vis, &[64, 64]);
            assert_eq!(cls.role, TensorRole::VisionTower, "{glimmer_vis}");
            assert_eq!(cls.default_action, RoleAction::DefaultKeep, "{glimmer_vis}");
        }
    }

    #[test]
    fn multi_arch_roles_separate_dense_shared_and_expert_weights() {
        let gemma = gemma4_spec();
        assert_eq!(
            role_with(
                &gemma,
                2,
                "model.language_model.layers.0.router.proj.weight",
                &[4, 64]
            )
            .role,
            TensorRole::Router
        );
        assert_eq!(
            role_with(
                &gemma,
                2,
                "model.language_model.layers.0.experts.gate_up_proj",
                &[4, 64, 64]
            )
            .role,
            TensorRole::RoutedExpert
        );
        assert_eq!(
            role_with(
                &gemma,
                2,
                "model.language_model.layers.0.mlp.down_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::CoreMatrix
        );
        assert_eq!(
            role_with(
                &gemma,
                2,
                "model.language_model.layers.0.per_layer_input_gate.weight",
                &[64, 64]
            )
            .role,
            TensorRole::PerLayerInput
        );

        let qwen = qwen35_moe_spec();
        assert_eq!(
            role_with(
                &qwen,
                2,
                "model.language_model.layers.0.mlp.shared_expert_gate.weight",
                &[1, 64]
            )
            .role,
            TensorRole::ControlGate
        );
        assert_eq!(
            role_with(
                &qwen,
                2,
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::CoreMatrix
        );
        assert_eq!(
            role_with(
                &qwen,
                2,
                "model.language_model.layers.0.mlp.experts.down_proj",
                &[4, 64, 32]
            )
            .role,
            TensorRole::RoutedExpert
        );

        let lfm = lfm3_spec();
        for name in [
            "model.layers.0.self_attn.gate_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ] {
            assert_eq!(
                role_with(&lfm, 2, name, &[64, 64]).role,
                TensorRole::CoreMatrix,
                "{name}"
            );
        }
        let afmoe = afmoe_spec();
        assert_eq!(
            role_with(
                &afmoe,
                2,
                "model.layers.0.mlp.experts.3.down_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::RoutedExpert
        );
        assert_eq!(
            role_with(
                &afmoe,
                2,
                "model.layers.0.mlp.shared_experts.down_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::CoreMatrix
        );
        assert_eq!(
            role_with(
                &afmoe,
                2,
                "model.layers.0.self_attn.gate_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::CoreMatrix
        );
        assert_eq!(
            role_with(&afmoe, 2, "model.layers.0.mlp.router.gate.weight", &[4, 64]).role,
            TensorRole::Router
        );

        let zaya = zaya_spec();
        assert_eq!(
            role_with(
                &zaya,
                2,
                "model.layers.0.mlp.gate.down_proj.weight",
                &[8, 64]
            )
            .role,
            TensorRole::Router
        );
        for name in [
            "diffusion_output_layer.weight",
            "diffusion_markov_head.w1",
            "diffusion_markov_head.w2",
        ] {
            let c = role_with(&zaya, 2, name, &[64, 64]);
            assert_eq!(c.role, TensorRole::PredictionHead, "{name}");
            assert_eq!(c.default_action, RoleAction::DefaultKeep, "{name}");
        }
        let configless = classify_tensor_role_shape(
            None,
            None,
            "model.layers.0.mlp.gate.down_proj.weight",
            &[8, 64],
        );
        assert_eq!(configless.role, TensorRole::Router);

        let sigma = nemotron_labs_sigma_spec();
        let head = role_with(&sigma, 2, "diffusion_head.weight", &[128, 64]);
        assert_eq!(head.role, TensorRole::Embedding);
        assert_eq!(head.default_action, RoleAction::DefaultFloor("q8"));
        let ar = role_with(&sigma, 2, "ar_head.weight", &[128, 64]);
        assert_eq!(ar.role, TensorRole::Embedding);
    }

    #[test]
    fn inkling_float_read_controls_are_mandatory_keep() {
        for name in [
            "model.llm.attn_res.attn_queries.4",
            "model.llm.middle_cycle_cross_pass_queries",
            "model.llm.middle_cycle_cross_pass_kv_queries",
            "model.llm.layers.5.attn.k_sconv.static_w",
            "model.llm.layers.5.attn.v_sconv.static_w",
            "model.llm.layers.5.attn.q_l2_clip.scale",
            "model.llm.layers.5.attn.rel_l2_clip.scale",
            "model.llm.layers.5.attn.rel_logits_proj.proj",
            "mtp.fuse_weight",
        ] {
            let c = classify_tensor_role_shape(None, None, name, &[4, 32]);
            assert_eq!(c.default_action, RoleAction::MandatoryKeep, "{name}");
        }
        let ordinary = classify_tensor_role_shape(
            None,
            None,
            "model.llm.layers.0.attn.q_proj.weight",
            &[64, 64],
        );
        assert_eq!(ordinary.default_action, RoleAction::Quantizable);
    }

    #[test]
    fn detect_arch_roles_cover_remaining_specs_and_mtp() {
        let raw_qwen4 = include_str!("../../oracle/qwen4_moe/tiny-model/config.json");
        let mut qwen4_cfg = load_hf_config_bytes(raw_qwen4.as_bytes()).expect("qwen4 config");
        let qwen4_spec = detect_arch(&mut qwen4_cfg).expect("qwen4 arch");
        let mtp = classify_tensor_role_shape(
            Some(&qwen4_cfg),
            Some(&qwen4_spec),
            "mtp.layers.0.mlp.experts.gate_up_proj",
            &[8, 32, 64],
        );
        assert_eq!(mtp.role, TensorRole::PredictionHead);
        assert_eq!(mtp.default_action, RoleAction::DefaultKeep);
        let qwen4_router = classify_tensor_role_shape(
            Some(&qwen4_cfg),
            Some(&qwen4_spec),
            "model.language_model.layers.0.mlp.gate.weight",
            &[8, 64],
        );
        assert_eq!(qwen4_router.role, TensorRole::Router);

        let lfm3_omni = r#"{
            "model_type": "lfm3_omni",
            "architectures": ["Lfm3OmniForConditionalGeneration"],
            "text_config": {"hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 128}
        }"#;
        let omni_embed = role_for(
            lfm3_omni,
            "model.language_model.embed_tokens.weight",
            &[128, 64],
        );
        assert_eq!(omni_embed.role, TensorRole::Embedding);
        assert_eq!(omni_embed.default_action, RoleAction::DefaultFloor("q8"));

        let minicpm = r#"{"model_type":"minicpm5_moe","hidden_size":64,"num_hidden_layers":2,"vocab_size":128}"#;
        assert_eq!(
            role_for(
                minicpm,
                "model.layers.0.mlp.experts.3.up_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::RoutedExpert
        );
        assert_eq!(
            role_for(minicpm, "model.layers.0.mlp.gate.weight", &[4, 64]).role,
            TensorRole::Router
        );
        assert_eq!(
            role_for(
                minicpm,
                "model.layers.0.mlp.shared_experts.down_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::CoreMatrix
        );

        let falcon =
            r#"{"model_type":"falcon_h1","hidden_size":64,"num_hidden_layers":2,"vocab_size":128}"#;
        let mamba = role_for(falcon, "model.layers.0.mamba.in_proj.weight", &[64, 64]);
        assert_eq!(mamba.role, TensorRole::CoreMatrix);
        assert_eq!(mamba.default_action, RoleAction::Quantizable);
        assert_eq!(
            role_for(falcon, "model.embed_tokens.weight", &[128, 64]).role,
            TensorRole::Embedding
        );

        let qwen35 = r#"{"model_type":"qwen3_5_moe","num_experts":4,"text_config":{"hidden_size":64,"num_hidden_layers":2,"num_experts":4}}"#;
        assert_eq!(
            role_for(
                qwen35,
                "model.language_model.layers.0.mlp.experts.down_proj",
                &[4, 64, 32]
            )
            .role,
            TensorRole::RoutedExpert
        );
        assert_eq!(
            role_for(
                qwen35,
                "model.language_model.layers.0.mlp.shared_expert_gate.weight",
                &[1, 64]
            )
            .role,
            TensorRole::ControlGate
        );

        let gemma =
            r#"{"model_type":"gemma4","num_hidden_layers":2,"hidden_size":64,"vocab_size":128}"#;
        assert_eq!(
            role_for(
                gemma,
                "model.language_model.layers.0.mlp.down_proj.weight",
                &[64, 64]
            )
            .role,
            TensorRole::CoreMatrix
        );

        let zaya = r#"{"model_type":"zaya"}"#;
        let zaya_head = role_for(zaya, "diffusion_output_layer.weight", &[64, 64]);
        assert_eq!(zaya_head.role, TensorRole::PredictionHead);
        assert_eq!(zaya_head.default_action, RoleAction::DefaultKeep);

        let sigma = r#"{"model_type":"nemotron_labs_sigma"}"#;
        let sigma_head = role_for(sigma, "diffusion_head.weight", &[128, 64]);
        assert_eq!(sigma_head.role, TensorRole::Embedding);
        assert_eq!(sigma_head.default_action, RoleAction::DefaultFloor("q8"));
    }

    #[test]
    fn parse_role_accepts_cli_spellings() {
        assert_eq!(parse_role("control_gate").unwrap(), TensorRole::ControlGate);
        assert_eq!(parse_role("VisionTower").unwrap(), TensorRole::VisionTower);
        assert_eq!(
            parse_role("routed-expert").unwrap(),
            TensorRole::RoutedExpert
        );
        assert_eq!(parse_role("core_matrix").unwrap(), TensorRole::CoreMatrix);
        assert_eq!(parse_role("CoreMatrix").unwrap(), TensorRole::CoreMatrix);
        assert_eq!(parse_role("core-matrix").unwrap(), TensorRole::CoreMatrix);
        assert!(parse_role("bogus").is_err());
    }

    #[test]
    fn vision_position_and_class_tables_are_mandatory_keep() {
        for (name, shape) in [
            ("model.visual.pos_embed.weight", &[2304, 1024][..]),
            ("pos_embed.weight", &[2304, 1024][..]),
            (
                "vision_tower.vision_model.embeddings.position_embedding.weight",
                &[4096, 1152][..],
            ),
            (
                "vision_tower.vision_model.embeddings.position_embedding",
                &[4096, 1152][..],
            ),
            (
                "model.vision_tower.patch_embedder.position_embedding_table",
                &[2, 10240, 768][..],
            ),
            (
                "model.vision_tower.patch_embedder.position_embedding_table.weight",
                &[2, 10240, 768][..],
            ),
            ("model.vision_tower.class_embedding", &[1, 1024][..]),
            ("model.vision_tower.cls_position_embedding", &[1, 1024][..]),
        ] {
            let c = classify_tensor_role_shape(None, None, name, shape);
            assert_eq!(c.default_action, RoleAction::MandatoryKeep, "{name}");
        }

        let patch_conv = classify_tensor_role_shape(
            None,
            None,
            "model.visual.patch_embed.proj.weight",
            &[1024, 3, 2, 16, 16],
        );
        assert_eq!(patch_conv.role, TensorRole::NonMatrix);
        assert_eq!(patch_conv.default_action, RoleAction::MandatoryKeep);

        for (name, shape) in [
            ("model.visual.blocks.0.attn.qkv.weight", &[3072, 1024][..]),
            ("model.visual.merger.linear_fc1.weight", &[4096, 4096][..]),
        ] {
            let c = classify_tensor_role_shape(None, None, name, shape);
            assert_eq!(c.role, TensorRole::VisionTower, "{name}");
            assert_eq!(c.default_action, RoleAction::DefaultKeep, "{name}");
        }

        for (name, shape) in [
            ("model.layers.0.self_attn.q_proj.weight", &[1024, 1024][..]),
            ("model.layers.0.my_pos_embed.weight", &[1024, 1024][..]),
            ("model.embed_positions.weight", &[1024, 1024][..]),
        ] {
            let c = classify_tensor_role_shape(None, None, name, shape);
            assert_eq!(c.role, TensorRole::CoreMatrix, "{name}");
            assert_eq!(c.default_action, RoleAction::Quantizable, "{name}");
        }
    }
}
