//! HF Mamba-2 hybrids. Falcon runs both mixers in parallel, whereas Granite
//! selects one per layer and routes the FFN independently of that choice.

use crate::{HFConfig, ModelError};
use serde_json::Value;

/// Projection multipliers and normalization geometry at a hybrid layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixerControls {
    /// Applied to contiguous [z, x, B, C, dt] segments before convolution.
    pub projection: [f32; 5],
    pub norm_groups: usize,
    pub key: f32,
    pub mlp_gate: f32,
    pub mlp_down: f32,
}

impl Default for MixerControls {
    fn default() -> Self {
        Self {
            projection: [1.0; 5],
            norm_groups: 1,
            key: 1.0,
            mlp_gate: 1.0,
            mlp_down: 1.0,
        }
    }
}

pub(crate) fn is_hybrid(cfg: &HFConfig) -> bool {
    std::iter::once(&cfg.model_type)
        .chain(&cfg.architectures)
        .any(|s| {
            let name = s.to_ascii_lowercase();
            name.contains("falcon_h1")
                || name.contains("falconh1")
                || name.contains("granitemoehybrid")
        })
}

pub(crate) fn finish_config(cfg: &mut HFConfig, root: &Value) -> Result<(), ModelError> {
    if !is_hybrid(cfg) {
        return Ok(());
    }
    let granite = std::iter::once(&cfg.model_type)
        .chain(&cfg.architectures)
        .any(|s| s.to_ascii_lowercase().contains("granitemoehybrid"));
    let field = |key: &str| root.get(key).or_else(|| root.get("text_config")?.get(key));
    let absent = |key: &str| field(key).is_none_or(Value::is_null);
    let invalid = |message: &str| ModelError::Json(format!("Mamba: {message}"));
    for key in [
        "embedding_multiplier",
        "lm_head_multiplier",
        "ssm_in_multiplier",
        "ssm_out_multiplier",
        "attention_in_multiplier",
        "attention_out_multiplier",
        "residual_multiplier",
        "attention_multiplier",
        "logits_scaling",
    ] {
        if let Some(value) = field(key).and_then(Value::as_f64)
            && (!(value as f32).is_finite()
                || value as f32 == 0.0
                || key == "logits_scaling" && value < 0.0)
        {
            return Err(invalid(&format!("unsupported {key}: {value}")));
        }
    }
    if cfg.mamba_proj_bias
        || cfg.attention_bias
        || ["mlp_bias", "projectors_bias"]
            .iter()
            .any(|key| field(key).and_then(Value::as_bool) == Some(true))
    {
        return Err(invalid("biased projections are unsupported"));
    }
    if cfg.mamba_use_mlp {
        return Err(invalid(
            "additional MLP channels in the mixer are unsupported",
        ));
    }
    if cfg.hidden_activation.is_empty()
        && let Some(act) = field("hidden_act").and_then(Value::as_str)
    {
        cfg.hidden_activation = act.to_string();
    }
    if !matches!(cfg.hidden_activation.as_str(), "" | "silu" | "swish") {
        return Err(invalid("expected a SiLU mixer and SwiGLU FFN"));
    }
    if absent("mamba_conv_bias") {
        cfg.mamba_conv_bias = true;
    }
    if absent("mamba_n_groups") {
        cfg.mamba_n_groups = 1;
    }
    if cfg.mamba_n_groups < 1
        || cfg.mamba_n_heads < 0
        || cfg.mamba_d_head < 0
        || cfg.mamba_d_conv < 0
        || cfg.mamba_d_ssm < 0
        || cfg.mamba_d_state < 0
        || cfg.mamba_expand < 0.0
    {
        return Err(invalid("invalid mixer geometry"));
    }
    if absent("rms_norm_eps") && cfg.layer_norm_eps == 0.0 && cfg.norm_eps == 0.0 {
        cfg.rms_norm_eps = if granite { 1e-6 } else { 1e-5 };
    }
    if !cfg.layer_types.is_empty()
        && cfg.num_hidden_layers > 0
        && cfg.layer_types.len() as i64 != cfg.num_hidden_layers
    {
        return Err(invalid(
            "layer_types length does not match num_hidden_layers",
        ));
    }
    if granite {
        if cfg.layer_types.is_empty() {
            return Err(invalid("Granite needs an explicit layer_types schedule"));
        }
        for (layer, kind) in cfg.layer_types.iter_mut().enumerate() {
            match kind.as_str() {
                "mamba" | "full_attention" => {}
                "attention" => *kind = "full_attention".to_owned(),
                _ => {
                    return Err(ModelError::UnsupportedLayerType {
                        layer,
                        value: kind.clone(),
                    });
                }
            }
        }
        if !matches!(cfg.position_embedding_type.as_str(), "" | "rope") {
            return Err(invalid("position_embedding_type must be null or rope"));
        }
        cfg.mamba_rms_norm = true;
        cfg.mamba_norm_before_gate = false;
        if absent("attention_multiplier") {
            cfg.attention_multiplier = 1.0;
        }
        if absent("num_local_experts") {
            cfg.num_local_experts = if absent("num_experts") {
                8
            } else {
                cfg.num_experts
            };
        }
        if cfg.num_local_experts < 0
            || (!absent("num_experts") && cfg.num_experts != cfg.num_local_experts)
            || cfg.num_dense_layers != 0
        {
            return Err(invalid("inconsistent Granite expert configuration"));
        }
        cfg.num_experts = cfg.num_local_experts;
        if absent("shared_intermediate_size") && absent("shared_expert_intermediate_size") {
            cfg.shared_expert_intermediate_size = 1024;
        }
        if cfg.shared_expert_intermediate_size <= 0 {
            return Err(invalid("shared_intermediate_size must be positive"));
        }
        if cfg.num_experts > 0 {
            if absent("num_experts_per_tok") {
                cfg.num_experts_per_tok = 2;
            }
            if cfg.num_experts_per_tok < 1 || cfg.num_experts_per_tok > cfg.num_experts {
                return Err(invalid("invalid num_experts_per_tok"));
            }
            cfg.moe_intermediate_size = cfg.intermediate_size.value();
        } else {
            cfg.intermediate_size.0 = cfg.shared_expert_intermediate_size;
        }
    } else {
        if absent("mamba_norm_before_gate") {
            cfg.mamba_norm_before_gate = true;
        }
        if absent("rope_theta") && cfg.rope_parameters.is_none() {
            cfg.rope_theta = 100_000.0;
        }
        if !matches!(cfg.ssm_multipliers.len(), 0 | 5)
            || !matches!(cfg.mlp_multipliers.len(), 0 | 2)
        {
            return Err(invalid(
                "expected five ssm_multipliers and two mlp_multipliers",
            ));
        }
        let controls = &mut cfg.mamba_controls;
        controls.norm_groups = cfg.mamba_n_groups as usize;
        controls.key = cfg.key_multiplier.unwrap_or(1.0) as f32;
        if let [gate, down] = cfg.mlp_multipliers.as_slice() {
            controls.mlp_gate = *gate as f32;
            controls.mlp_down = *down as f32;
        }
        for (value, scale) in controls.projection.iter_mut().zip(&cfg.ssm_multipliers) {
            *value = *scale as f32;
        }
        if !controls
            .projection
            .iter()
            .chain([&controls.mlp_gate, &controls.mlp_down, &controls.key])
            .all(|x| x.is_finite())
        {
            return Err(invalid("non-finite projection multiplier"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{detect_arch, load_hf_config_bytes};

    #[test]
    fn granite_aliases_apply_to_text_config_and_rope_is_opt_in() {
        let mut cfg = load_hf_config_bytes(
            br#"{
            "architectures":["GraniteMoeHybridForCausalLM"],
            "text_config":{"layers_block_type":["mamba","attention"],"num_local_experts":0,
                "shared_intermediate_size":512,"mamba_d_head":"auto","mamba_n_groups":2}
        }"#,
        )
        .unwrap();
        assert!(detect_arch(&mut cfg).unwrap().no_rope);
        assert_eq!(cfg.layer_types, ["mamba", "full_attention"]);
        assert_eq!(cfg.intermediate_size.value(), 512);
        assert!(cfg.mamba_rms_norm && !cfg.mamba_norm_before_gate);
        assert_eq!(cfg.mamba_controls.norm_groups, 1);
        cfg.position_embedding_type = "rope".into();
        assert!(!detect_arch(&mut cfg).unwrap().no_rope);
    }

    #[test]
    fn falcon_class_name_resolves_parallel_mixer_controls() {
        let mut cfg = load_hf_config_bytes(
            br#"{
            "architectures":["FalconH1ForCausalLM"],
            "mamba_n_groups":4,"mamba_rms_norm":true,"mamba_conv_bias":false,
            "ssm_multipliers":[1,0.5,0.75,1.25,2],"mlp_multipliers":[3,4],"key_multiplier":0.25
        }"#,
        )
        .unwrap();
        let spec = detect_arch(&mut cfg).unwrap();
        assert_eq!(spec.name, "falcon_h1");
        assert!(!spec.use_layer_types && !cfg.mamba_conv_bias && cfg.mamba_norm_before_gate);
        assert_eq!(cfg.mamba_controls.norm_groups, 4);
        assert_eq!(cfg.mamba_controls.projection, [1.0, 0.5, 0.75, 1.25, 2.0]);
        assert_eq!(cfg.mamba_controls.key, 0.25);
    }
}
