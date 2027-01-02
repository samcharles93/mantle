//! Architecture-derived tensor roles and quantisation protection policy.
//!
//! The quantisation tools need to know what a tensor is (embedding, router,
//! routed expert, tower) without hand-maintained per-model globs. Roles are
//! classified from the architecture spec's own tensor naming tables, with leaf
//! name fallbacks when no spec is available.

use crate::arch::HFConfig;
use crate::modelspec::{ArchNames, ArchSpec, NameFn};
use crate::sidecar::{DFLASH2_ARCH, DSPINE2_ARCH};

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
    /// True when the text forward pass runs a matvec against this tensor, so an
    /// input activation vector `x` exists and column importance or a Hessian
    /// `X^T X` can be captured for it. False for row-lookup tables (token,
    /// per-layer and n-gram embeddings), non-matrices and sub-models the text
    /// forward pass never executes.
    ///
    /// A tied embedding (`tie_word_embeddings` not `false`) is also the output
    /// head's matvec weight, so it stays calibratable; an untied one is only a
    /// lookup table. The static answer is conservative when the config leaves
    /// tying unstated: `Instance::calibratable_weight_names` in `mantle-engine`
    /// is the exact runtime inventory.
    pub calibratable: bool,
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
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "model.multi_modal_projector.",
    "multi_modal_projector.",
    "embed_vision.",
    "model.embed_vision.",
    // MiniCPM-o: SigLIP tower, merger and resampler under the checkpoint names.
    "vpm.",
    "vit_merger.",
    "resampler.",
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
    // MiniCPM-o: Whisper encoder, projector and TTS stack.
    "apm.",
    "audio_projection_layer.",
    "tts.",
];

fn classification(role: TensorRole, action: RoleAction) -> TensorClassification {
    let calibratable = !matches!(
        role,
        TensorRole::NonMatrix
            | TensorRole::VisionTower
            | TensorRole::AudioTower
            | TensorRole::PredictionHead
            | TensorRole::DiffusionControl
    );
    TensorClassification {
        role,
        default_action: action,
        calibratable,
    }
}

/// Highest n-gram shard index probed when matching `names.ngram_embed`.
const MAX_NGRAM_SHARDS: i64 = 256;

/// True for per-layer and n-gram row-lookup tables, which no matvec reads.
fn is_row_lookup_table(spec: &ArchSpec, name: &str, layers: &[i64]) -> bool {
    let n = &spec.names;
    if name == n.per_layer_embedding
        || name.contains("embed_tokens_per_layer")
        || name.contains("ngram_embedding.shard_")
    {
        return true;
    }
    if let Some(ngram) = &n.ngram_embed
        && name.contains("ngram_embed")
    {
        return layers.iter().any(|&layer| {
            (0..MAX_NGRAM_SHARDS).any(|shard| (ngram.table_shard)(layer, shard) == name)
        });
    }
    false
}

/// True for the token embedding lookup table, which is also a matvec weight
/// only when the output head is tied to it.
fn is_token_lookup_table(spec: &ArchSpec, name: &str) -> bool {
    name == spec.names.embedding
        || name == "tok_embeddings.weight"
        || name.ends_with("embed_tokens.weight")
}

fn refine_calibratable(
    cfg: Option<&HFConfig>,
    spec: &ArchSpec,
    name: &str,
    layers: &[i64],
    mut c: TensorClassification,
) -> TensorClassification {
    if !c.calibratable {
        return c;
    }
    if is_row_lookup_table(spec, name, layers) {
        c.calibratable = false;
    } else if c.role == TensorRole::Embedding && is_token_lookup_table(spec, name) {
        // Only a tied head runs a matvec against the embedding matrix.
        c.calibratable = cfg.is_some_and(|hf| hf.tie_word_embeddings != Some(false));
    }
    c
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
    if SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
        return true;
    }
    if let Some(rest) = name.strip_prefix("layers.")
        && let Some(sub) = rest.strip_suffix(".gate.weight")
    {
        return !sub.is_empty() && sub.bytes().all(|b| b.is_ascii_digit());
    }
    false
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
    if let Some(m5) = &n.mistral5
        && (matches_name_fn(&m5.dsa_indexer_weights_proj, name, layers)
            || matches_name_fn(&m5.dsa_indexer_wq_b, name, layers)
            || matches_name_fn(&m5.dsa_indexer_wk, name, layers))
    {
        return true;
    }
    const SUFFIXES: &[&str] = &[
        ".shared_expert_gate.weight",
        ".linear_attn.in_proj_a.weight",
        ".linear_attn.in_proj_b.weight",
        ".qsa_indexer.qk_proj.weight",
        ".indexer.index_qk_proj.weight",
        ".attention.w_decay.weight",
        ".attention.w_beta.weight",
        ".attention.indexer.weights_proj.weight",
        ".attention.indexer.wq_b.weight",
        ".attention.indexer.wk.weight",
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
    name == "tok_embeddings.weight"
        || name == "output.weight"
        || name.ends_with("embed_tokens.weight")
        || name.ends_with("lm_head.weight")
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
        || name.starts_with("mtp_layers.")
        || name.starts_with("mtp_linear.")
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

fn is_sidecar_arch(cfg: Option<&HFConfig>) -> bool {
    cfg.is_some_and(|hf| {
        hf.architectures
            .iter()
            .any(|arch| arch == DFLASH2_ARCH || arch == DSPINE2_ARCH)
    })
}

fn is_sidecar_norm(stem: &str) -> bool {
    stem == "norm"
        || stem.contains(".norm")
        || stem.contains("_norm")
        || stem.ends_with("layernorm")
        || stem.ends_with(".enorm")
        || stem.ends_with(".hnorm")
}

fn is_sidecar_control(stem: &str) -> bool {
    stem.ends_with(".base_kernel")
        || stem == "base_kernel"
        || is_sidecar_norm(stem)
        || stem.ends_with(".q_scale")
        || stem.ends_with(".sink_logits")
        || stem.ends_with(".clsm_gate.base_scale")
        || stem.ends_with(".ctx_inject_gate")
        || stem == "mtp_slot0.gate"
        || stem == "layer_fusion_weights"
        || stem == "slot_init.slot_embed"
        || stem == "bridge.core_ids"
        || stem == "bridge.raw_inv_temp"
        || stem == "bridge.read_res_scales"
        || stem == "bridge.write_scales"
        || (stem.contains("gdn_reader.conv_") && stem.ends_with("_weight"))
        || stem.ends_with("gdn_reader.A_log")
        || stem.ends_with("gdn_reader.dt_bias")
        || stem.ends_with("gdn_reader.in_proj_a")
        || stem.ends_with("gdn_reader.in_proj_b")
}

fn is_sidecar_codebook(stem: &str) -> bool {
    stem.starts_with("candidate_selector.") && stem.ends_with("_codebook")
}

fn classify_sidecar_tensor(name: &str) -> TensorClassification {
    let sidecar_name = name.strip_prefix("draft.").unwrap_or(name);
    let stem = sidecar_name.strip_suffix(".weight").unwrap_or(sidecar_name);
    if is_sidecar_control(stem) {
        return classification(TensorRole::ControlGate, RoleAction::MandatoryKeep);
    }
    if is_sidecar_codebook(stem) {
        return classification(TensorRole::Embedding, RoleAction::DefaultFloor("q8"));
    }
    classification(TensorRole::CoreMatrix, RoleAction::Quantizable)
}

/// Classifies a tensor from its architecture config/spec and shape.
pub fn classify_tensor_role_shape(
    cfg: Option<&HFConfig>,
    spec: Option<&ArchSpec>,
    name: &str,
    shape: &[usize],
) -> TensorClassification {
    let c = classify_role_shape(cfg, spec, name, shape);
    let default_spec;
    let spec = match spec {
        Some(spec) => spec,
        None => {
            default_spec = ArchSpec::default();
            &default_spec
        }
    };
    refine_calibratable(cfg, spec, name, &layer_range(cfg), c)
}

fn classify_role_shape(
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
    let is_non_matrix = !(2..=3).contains(&rank)
        || (rank == 3 && (shape[1] <= 1 || cols < 32))
        || name.ends_with("conv1d.weight");
    if is_non_matrix {
        return classification(TensorRole::NonMatrix, RoleAction::MandatoryKeep);
    }
    if VISION_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return classification(TensorRole::VisionTower, RoleAction::DefaultKeep);
    }
    if AUDIO_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return classification(TensorRole::AudioTower, RoleAction::DefaultKeep);
    }
    if is_sidecar_arch(cfg) {
        return classify_sidecar_tensor(name);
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
    fn agnes_moe_roles_match_qwen4_classifications() {
        let raw = r#"{"model_type":"agnes_moe","architectures":["AgnesMoeForConditionalGeneration"],"hidden_size":64,"num_hidden_layers":2,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":128}"#;
        let router = role_for(
            raw,
            "model.language_model.layers.0.mlp.gate.weight",
            &[8, 64],
        );
        assert_eq!(router.role, TensorRole::Router);
        assert_eq!(router.default_action, RoleAction::DefaultKeep);
        let mtp = role_for(raw, "mtp.layers.0.mlp.experts.gate_up_proj", &[8, 32, 64]);
        assert_eq!(mtp.role, TensorRole::PredictionHead);
        assert_eq!(mtp.default_action, RoleAction::DefaultKeep);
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

    #[test]
    fn dflash2_roles_protect_controls_codebooks_and_allow_projections() {
        let raw = r#"{
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048,
            "num_hidden_layers": 5,
            "vocab_size": 248320
        }"#;
        let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("dflash2 config");
        let spec = detect_arch(&mut cfg).expect("qwen3 base spec");

        for (name, shape) in [
            ("hidden_norm.weight", &[2048][..]),
            ("norm.weight", &[2048][..]),
            ("layers.0.input_layernorm.weight", &[2048][..]),
            ("layers.0.post_attention_layernorm.weight", &[2048][..]),
            ("layers.0.self_attn.q_norm.weight", &[128][..]),
            ("layers.0.self_attn.k_norm.weight", &[128][..]),
            ("layers.0.attention_conv.base_kernel", &[2, 2, 2048][..]),
            ("layers.0.mlp_conv.base_kernel", &[2, 2, 2048][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.default_action, RoleAction::MandatoryKeep, "{name}");
        }

        for name in [
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, &[248320, 256]);
            assert_eq!(c.role, TensorRole::Embedding, "{name}");
            assert_eq!(c.default_action, RoleAction::DefaultFloor("q8"), "{name}");
        }

        for (name, shape) in [
            ("fc.weight", &[2048, 10240][..]),
            (
                "layers.0.attention_conv.kernel_projection.weight",
                &[512, 2048][..],
            ),
            (
                "layers.0.mlp_conv.kernel_projection.weight",
                &[512, 2048][..],
            ),
            ("layers.0.self_attn.q_proj.weight", &[2048, 2048][..]),
            ("layers.0.self_attn.k_proj.weight", &[256, 2048][..]),
            ("layers.0.mlp.gate_proj.weight", &[6144, 2048][..]),
            ("layers.0.mlp.down_proj.weight", &[2048, 6144][..]),
            (
                "candidate_selector.hidden_projection.weight",
                &[256, 2048][..],
            ),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::CoreMatrix, "{name}");
            assert_eq!(c.default_action, RoleAction::Quantizable, "{name}");
        }
    }

    #[test]
    fn dspine2_roles_protect_all_control_tensors_and_allow_projections() {
        let raw = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen4DSpine2DraftModel"],
            "hidden_size": 2048,
            "num_hidden_layers": 5,
            "vocab_size": 248320
        }"#;
        let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("dspine2 config");
        let spec = detect_arch(&mut cfg).expect("qwen3 base spec");

        for (name, shape) in [
            ("layers.0.attn_conv.base_kernel", &[2, 2, 2048][..]),
            ("layers.0.mlp_conv.base_kernel", &[2, 2, 2048][..]),
            ("aux_fusion.norms.0", &[2048][..]),
            ("mtp_slot0.enorm.weight", &[2048][..]),
            ("mtp_slot0.hnorm.weight", &[2048][..]),
            ("slot_init.enorm.weight", &[2048][..]),
            ("slot_init.hnorm.weight", &[2048][..]),
            ("context_norm.weight", &[2048][..]),
            ("layers.0.input_layernorm.weight", &[2048][..]),
            ("layers.0.post_attention_layernorm.weight", &[2048][..]),
            ("layers.0.qsa_reader.q_norm.weight", &[256][..]),
            ("layers.0.qsa_reader.k_norm.weight", &[256][..]),
            ("layers.2.gdn_reader.norm.weight", &[128][..]),
            ("bridge.emb_norms.0", &[2048][..]),
            ("bridge.read_norms.0", &[2048][..]),
            ("bridge.state_norms.0", &[2048][..]),
            ("tail_corrector.h_norm.weight", &[2048][..]),
            ("tail_corrector.embed_norm.weight", &[2048][..]),
            ("norm.weight", &[2048][..]),
            ("layers.0.qsa_reader.q_scale", &[16, 256][..]),
            ("layers.0.qsa_reader.sink_logits", &[16][..]),
            ("layers.2.clsm_gate.base_scale", &[2048][..]),
            ("layers.0.ctx_inject_gate", &[2048][..]),
            ("mtp_slot0.gate", &[2048][..]),
            ("layer_fusion_weights", &[5, 6][..]),
            ("slot_init.slot_embed", &[6, 2048][..]),
            ("bridge.core_ids", &[8192][..]),
            ("bridge.raw_inv_temp", &[2][..]),
            ("bridge.read_res_scales", &[2][..]),
            ("bridge.write_scales", &[2][..]),
            ("layers.2.gdn_reader.conv_q_weight", &[2048, 4][..]),
            ("layers.3.gdn_reader.conv_kv_weight", &[6144, 4][..]),
            ("layers.3.gdn_reader.A_log", &[32][..]),
            ("layers.3.gdn_reader.dt_bias", &[32][..]),
            ("layers.3.gdn_reader.in_proj_a", &[32, 2048][..]),
            ("layers.3.gdn_reader.in_proj_b", &[32, 2048][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.default_action, RoleAction::MandatoryKeep, "{name}");
        }

        for (name, shape) in [
            ("context_proj.weight", &[2048, 12288][..]),
            ("aux_fusion.down", &[512, 10240][..]),
            ("aux_fusion.up", &[2048, 512][..]),
            ("slot_init.down", &[3072, 4096][..]),
            ("slot_init.up", &[6, 512, 2048][..]),
            ("mtp_slot0.eh_proj", &[2048, 4096][..]),
            ("layers.0.ctx_inject_proj", &[2048, 2048][..]),
            ("layers.0.qsa_reader.q_proj", &[8192, 2048][..]),
            ("layers.0.qsa_reader.k_proj", &[512, 2048][..]),
            ("layers.0.qsa_reader.v_proj", &[512, 2048][..]),
            ("layers.0.qsa_reader.o_proj", &[2048, 4096][..]),
            ("layers.0.qsa_reader.o_adapt_down", &[256, 2048][..]),
            ("layers.0.qsa_reader.o_adapt_up", &[2048, 256][..]),
            ("layers.2.gdn_reader.q_proj", &[2048, 2048][..]),
            ("layers.3.gdn_reader.kv_proj", &[6144, 2048][..]),
            ("layers.3.gdn_reader.in_proj_z", &[4096, 2048][..]),
            ("layers.3.gdn_reader.out_proj", &[2048, 4096][..]),
            ("layers.0.mlp.gate_proj", &[6144, 2048][..]),
            ("layers.0.mlp.up_proj", &[6144, 2048][..]),
            ("layers.0.mlp.down_proj", &[2048, 6144][..]),
            (
                "layers.0.attn_conv.kernel_projection.weight",
                &[512, 2048][..],
            ),
            (
                "layers.0.mlp_conv.kernel_projection.weight",
                &[512, 2048][..],
            ),
            ("bridge.pfx_q", &[512, 2048][..]),
            ("bridge.pfx_k", &[512, 2048][..]),
            ("bridge.pfx_v", &[512, 2048][..]),
            ("bridge.read_down.0", &[384, 2048][..]),
            ("bridge.read_gate.0", &[384, 2048][..]),
            ("bridge.read_up.0", &[2048, 384][..]),
            ("bridge.write_projs.0", &[2048, 512][..]),
            ("tail_corrector.gate_proj", &[4096, 4096][..]),
            ("tail_corrector.up_proj", &[4096, 4096][..]),
            ("tail_corrector.down_proj", &[2048, 4096][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::CoreMatrix, "{name}");
            assert_eq!(c.default_action, RoleAction::Quantizable, "{name}");
        }
    }

    #[test]
    fn mistral5_nano_roles_classify_convs_gates_towers_mtp_and_stacked_experts() {
        let raw = include_str!("../../testdata/mistral5/params-nano.json");
        let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("nano config");
        let spec = detect_arch(&mut cfg).expect("mistral5 spec");

        for (name, shape) in [
            ("layers.0.attention.q_conv1d.weight", &[3072, 4][..]),
            ("layers.0.attention.k_conv1d.weight", &[9216, 4][..]),
            ("layers.0.attention.v_conv1d.weight", &[4608, 4][..]),
            ("layers.0.attention.decay.A_log", &[24][..]),
            ("wide_residual_readout.read_logit", &[3][..]),
            ("layers.5.router_biases", &[512][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::NonMatrix, "{name}");
            assert_eq!(c.default_action, RoleAction::MandatoryKeep, "{name}");
        }

        for (name, shape) in [
            ("layers.0.attention.w_decay.weight", &[24, 3072][..]),
            ("layers.0.attention.w_beta.weight", &[72, 3072][..]),
            (
                "layers.5.attention.indexer.weights_proj.weight",
                &[4, 3072][..],
            ),
            ("layers.5.attention.indexer.wq_b.weight", &[512, 3072][..]),
            ("layers.5.attention.indexer.wk.weight", &[128, 3072][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::ControlGate, "{name}");
            assert_eq!(c.default_action, RoleAction::DefaultKeep, "{name}");
        }

        let router = classify_tensor_role_shape(
            Some(&cfg),
            Some(&spec),
            "layers.5.gate.weight",
            &[512, 3072],
        );
        assert_eq!(router.role, TensorRole::Router);
        assert_eq!(router.default_action, RoleAction::DefaultKeep);

        for (name, shape) in [
            (
                "vision_encoder.transformer.layers.0.attention.wq.weight",
                &[2048, 2048][..],
            ),
            ("vision_language_adapter.w_in.weight", &[3072, 2048][..]),
            ("patch_merger.merging_layer.weight", &[2048, 8192][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::VisionTower, "{name}");
            assert_eq!(c.default_action, RoleAction::DefaultKeep, "{name}");
        }

        for (name, shape) in [
            ("mtp_layers.0.attention.wq.weight", &[4096, 3072][..]),
            ("mtp_linear.weight", &[3072, 6144][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::PredictionHead, "{name}");
            assert_eq!(c.default_action, RoleAction::DefaultKeep, "{name}");
        }

        for (name, shape) in [
            ("tok_embeddings.weight", &[262144, 3072][..]),
            ("output.weight", &[262144, 3072][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::Embedding, "{name}");
            assert_eq!(c.default_action, RoleAction::DefaultFloor("q8"), "{name}");
        }

        for (name, shape) in [
            ("layers.5.experts.w1.weight", &[512, 4096, 768][..]),
            ("layers.5.experts.w2.weight", &[512, 768, 4096][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::RoutedExpert, "{name}");
            assert_eq!(c.default_action, RoleAction::Quantizable, "{name}");
        }

        for (name, shape) in [
            ("layers.1.ffn.ffn.w1.weight", &[12288, 3072][..]),
            ("layers.5.routed_expert_down_proj.weight", &[768, 3072][..]),
            ("layers.5.routed_expert_up_proj.weight", &[3072, 768][..]),
            ("layers.5.shared_experts.w1.weight", &[4096, 3072][..]),
            ("layers.5.attention.wq.weight", &[4096, 3072][..]),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.role, TensorRole::CoreMatrix, "{name}");
            assert_eq!(c.default_action, RoleAction::Quantizable, "{name}");
        }
    }

    fn calibratable_for(spec: &ArchSpec, tie: Option<bool>, name: &str, shape: &[usize]) -> bool {
        let tie = tie.map_or(String::new(), |t| format!(",\"tie_word_embeddings\":{t}"));
        let raw = format!("{{\"model_type\":\"test\",\"num_hidden_layers\":4{tie}}}");
        let cfg = load_hf_config_bytes(raw.as_bytes()).expect("config");
        classify_tensor_role_shape(Some(&cfg), Some(spec), name, shape).calibratable
    }

    #[test]
    fn qwen4_lookup_tables_are_not_calibratable_but_projections_are() {
        let spec = crate::modelspec::qwen4_moe_spec();
        let p = "model.language_model.";
        let shard = format!("{p}layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight");
        let untied = Some(false);
        for (name, shape, want) in [
            (shard.as_str(), &[128usize, 16][..], false),
            (
                "model.language_model.embed_tokens.weight",
                &[128, 64][..],
                false,
            ),
            ("lm_head.weight", &[128, 64][..], true),
            (
                "model.language_model.layers.0.ple.key_proj.weight",
                &[64, 64][..],
                true,
            ),
            (
                "model.language_model.layers.0.ple.value_proj.weight",
                &[64, 64][..],
                true,
            ),
            (
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                &[4, 256, 64][..],
                true,
            ),
            (
                "model.language_model.layers.0.mlp.gate.weight",
                &[8, 64][..],
                true,
            ),
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                &[64, 64][..],
                true,
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                &[96, 64][..],
                true,
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                &[2, 64][..],
                true,
            ),
            (
                "model.language_model.layers.0.input_layernorm.weight",
                &[64][..],
                false,
            ),
        ] {
            assert_eq!(calibratable_for(&spec, untied, name, shape), want, "{name}");
        }
    }

    #[test]
    fn tied_embeddings_stay_calibratable_as_the_head_matvec() {
        let spec = crate::modelspec::lfm2_moe_spec();
        let name = "model.embed_tokens.weight";
        assert!(calibratable_for(&spec, Some(true), name, &[128, 64]));
        assert!(calibratable_for(&spec, None, name, &[128, 64]));
        assert!(!calibratable_for(&spec, Some(false), name, &[128, 64]));
        assert!(calibratable_for(
            &spec,
            Some(false),
            "lm_head.weight",
            &[128, 64]
        ));
        // Without a config there is no evidence of tying.
        assert!(
            !classify_tensor_role_shape(None, None, "embed_tokens.weight", &[128, 64]).calibratable
        );
    }

    #[test]
    fn gemma_per_layer_lookup_is_not_calibratable_but_its_projections_are() {
        for spec in [gemma4_spec(), crate::modelspec::gemma3n_spec()] {
            let p = "model.language_model.";
            let lookup = format!("{p}embed_tokens_per_layer.weight");
            assert!(
                !calibratable_for(&spec, Some(true), &lookup, &[128, 256]),
                "{}",
                spec.name
            );
            for leaf in [
                "per_layer_model_projection.weight",
                "layers.0.per_layer_input_gate.weight",
                "layers.0.per_layer_projection.weight",
            ] {
                let name = format!("{p}{leaf}");
                assert!(
                    calibratable_for(&spec, Some(true), &name, &[64, 64]),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn vision_tower_and_prediction_heads_are_not_calibratable() {
        let spec = lfm3_vl_spec();
        for name in [
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.proj.weight",
        ] {
            let c = classify_tensor_role_shape(None, Some(&spec), name, &[64, 64]);
            assert!(!c.calibratable, "{name}: {:?}", c.role);
        }
        assert!(calibratable_for(
            &spec,
            Some(true),
            "model.language_model.layers.0.conv.in_proj.weight",
            &[192, 64]
        ));
    }

    #[test]
    fn mistral_large5_head_and_experts_are_calibratable() {
        let raw = include_str!("../../testdata/mistral5/params-nano.json");
        let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("config");
        let spec = detect_arch(&mut cfg).expect("mistral5 spec");
        for (name, shape, want) in [
            ("output.weight", &[262144usize, 3072][..], true),
            ("layers.5.experts.w1.weight", &[512, 4096, 768][..], true),
            ("layers.5.attention.wq.weight", &[4096, 3072][..], true),
            ("layers.5.shared_experts.w1.weight", &[4096, 3072][..], true),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape);
            assert_eq!(c.calibratable, want, "{name}");
        }
    }

    #[test]
    fn minicpmo_roles_protect_towers_and_keep_router_and_shared_gate() {
        let raw = br#"{
            "model_type": "minicpmo",
            "architectures": ["MiniCPMO"],
            "text_model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "vocab_size": 248168
        }"#;
        let mut cfg = load_hf_config_bytes(raw).expect("config");
        let spec = detect_arch(&mut cfg).expect("minicpmo spec");
        for (name, role) in [
            ("llm.model.layers.0.mlp.gate.weight", TensorRole::Router),
            (
                "llm.model.layers.0.mlp.shared_expert_gate.weight",
                TensorRole::ControlGate,
            ),
            (
                "llm.model.layers.0.mlp.experts.7.gate_proj.weight",
                TensorRole::RoutedExpert,
            ),
            ("llm.lm_head.weight", TensorRole::Embedding),
            (
                "vpm.encoder.layers.0.mlp.fc1.weight",
                TensorRole::VisionTower,
            ),
            ("resampler.mlp.0.linear_1.weight", TensorRole::VisionTower),
            ("apm.layers.0.fc1.weight", TensorRole::AudioTower),
            (
                "tts.model.layers.0.mlp.up_proj.weight",
                TensorRole::AudioTower,
            ),
        ] {
            let c = classify_tensor_role_shape(Some(&cfg), Some(&spec), name, &[512, 2048]);
            assert_eq!(c.role, role, "{name}");
        }
    }
}
