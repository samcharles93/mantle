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

impl RoleAction {
    pub fn name(self) -> &'static str {
        match self {
            Self::MandatoryKeep => "mandatory_keep",
            Self::DefaultKeep => "default_keep",
            Self::DefaultFloor(_) => "default_floor",
            Self::Quantizable => "quantizable",
        }
    }
}

/// A tensor's classified role and default policy action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorClassification {
    pub role: TensorRole,
    pub default_action: RoleAction,
    pub reason: &'static str,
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

fn classification(
    role: TensorRole,
    action: RoleAction,
    reason: &'static str,
) -> TensorClassification {
    TensorClassification {
        role,
        default_action: action,
        reason,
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

fn is_router(cfg: Option<&HFConfig>, spec: &ArchSpec, name: &str, layers: &[i64]) -> bool {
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
    let _ = cfg;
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
    let _ = layers;
    name.contains(".experts.") || name.contains("moe_expert")
}

fn is_prediction_head(cfg: Option<&HFConfig>, spec: &ArchSpec, name: &str) -> bool {
    if name.starts_with("mtp.")
        || name.contains(".mtp.")
        || name.starts_with("dspark.")
        || name.contains(".dspark.")
    {
        return true;
    }
    if let Some(zaya) = &spec.names.zaya
        && (name == zaya.diffusion_output_layer
            || name == zaya.diffusion_markov_w1
            || name == zaya.diffusion_markov_w2)
    {
        return true;
    }
    if name.starts_with("diffusion_output_layer")
        || name.starts_with("diffusion_markov_head")
        || name.contains(".diffusion_output_layer")
        || name.contains(".diffusion_markov_head")
    {
        return true;
    }
    if let Some(cfg) = cfg
        && (cfg.mtp_config.is_some() || cfg.num_mtp_layers > 0 || cfg.mtp.is_some())
        && (name.starts_with("mtp.") || name.contains(".mtp."))
    {
        return true;
    }
    false
}

/// Classifies a tensor from its architecture config/spec and shape.
pub fn classify_tensor_role_shape(
    cfg: Option<&HFConfig>,
    spec: Option<&ArchSpec>,
    name: &str,
    shape: &[usize],
) -> TensorClassification {
    if is_diffusion_control(name) {
        return classification(
            TensorRole::DiffusionControl,
            RoleAction::MandatoryKeep,
            "diffusion control tensor",
        );
    }
    let rank = shape.len();
    let cols = shape.last().copied().unwrap_or(0);
    let is_non_matrix = !(2..=3).contains(&rank) || (rank == 3 && (shape[1] <= 1 || cols < 32));
    if is_non_matrix {
        return classification(
            TensorRole::NonMatrix,
            RoleAction::MandatoryKeep,
            "non-matrix or singleton weight",
        );
    }
    if VISION_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return classification(
            TensorRole::VisionTower,
            RoleAction::DefaultKeep,
            "vision tower",
        );
    }
    if AUDIO_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return classification(
            TensorRole::AudioTower,
            RoleAction::DefaultKeep,
            "audio tower",
        );
    }
    let spec_ref;
    let spec = match spec {
        Some(spec) => spec,
        None => {
            spec_ref = ArchSpec::default();
            &spec_ref
        }
    };
    if is_prediction_head(cfg, spec, name) {
        return classification(
            TensorRole::PredictionHead,
            RoleAction::DefaultKeep,
            "prediction or speculative head",
        );
    }
    let layers = layer_range(cfg);
    if is_router(cfg, spec, name, &layers) {
        return classification(TensorRole::Router, RoleAction::DefaultKeep, "MoE router");
    }
    if is_control_gate(spec, name, &layers) {
        return classification(
            TensorRole::ControlGate,
            RoleAction::DefaultKeep,
            "routing or state control gate",
        );
    }
    if is_embedding(spec, name) {
        return classification(
            TensorRole::Embedding,
            RoleAction::DefaultFloor("q8"),
            "token embedding / lm_head",
        );
    }
    if is_per_layer_input(spec, name, &layers) {
        return classification(
            TensorRole::PerLayerInput,
            RoleAction::Quantizable,
            "per-layer input projection / shard",
        );
    }
    if is_routed_expert(spec, name, &layers) {
        return classification(
            TensorRole::RoutedExpert,
            RoleAction::Quantizable,
            "routed MoE expert",
        );
    }
    classification(
        TensorRole::CoreMatrix,
        RoleAction::Quantizable,
        "core matrix",
    )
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
}
