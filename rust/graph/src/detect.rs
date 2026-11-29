//! Architecture detection, mirroring the decision tree of
//! `internal/model/arch.go:DetectArch`.
//!
//! Only the model-identity outcome is represented: the Go `ArchNames` tensor
//! name table belongs to the model-loading unit, not to graph construction.
//! The target builders consume `name`, `use_layer_types` and
//! `zero_tail_partial_rope`; `has_qk_norm` is carried for completeness.

use crate::error::DetectError;
use crate::hf_config::HfConfig;

/// Identity and flags of a detected architecture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchSpec {
    pub name: String,
    pub has_qk_norm: bool,
    pub use_layer_types: bool,
    pub zero_tail_partial_rope: bool,
}

impl ArchSpec {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            has_qk_norm: false,
            use_layer_types: false,
            zero_tail_partial_rope: false,
        }
    }

    fn qwen(name: &str, use_layer_types: bool) -> Self {
        Self {
            name: name.to_owned(),
            has_qk_norm: true,
            use_layer_types,
            zero_tail_partial_rope: false,
        }
    }
}

fn has_arch(cfg: &HfConfig, needle: &str) -> bool {
    let model_type = cfg.model_type.trim().to_lowercase();
    if model_type.contains(needle) {
        return true;
    }
    cfg.architectures
        .iter()
        .any(|arch| arch.to_lowercase().contains(needle))
}

/// Go's `hasMoE` predicate.
pub fn has_moe(cfg: &HfConfig) -> bool {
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

/// Detects the architecture using Go's precedence order.
pub fn detect_arch(cfg: &HfConfig) -> Result<ArchSpec, DetectError> {
    if has_moe(cfg) && !has_arch(cfg, "afmoe") && !has_arch(cfg, "gemma4") {
        return Err(DetectError::MoeUnsupported);
    }

    if has_arch(cfg, "dspark") {
        return Err(DetectError::Dspark);
    }
    if has_arch(cfg, "falcon_h1") {
        return Ok(ArchSpec::new("falcon_h1"));
    }
    if has_arch(cfg, "lfm3_omni") || has_arch(cfg, "lfm3omni") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            use_layer_types: true,
            zero_tail_partial_rope: true,
            ..ArchSpec::new("lfm3_omni")
        });
    }
    if has_arch(cfg, "lfm3_vl") || has_arch(cfg, "lfm3vl") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            use_layer_types: true,
            zero_tail_partial_rope: true,
            ..ArchSpec::new("lfm3_vl")
        });
    }
    if has_arch(cfg, "lfm3") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            use_layer_types: true,
            zero_tail_partial_rope: true,
            ..ArchSpec::new("lfm3")
        });
    }
    if has_arch(cfg, "lfm") {
        return Ok(ArchSpec::qwen("lfm2", true));
    }
    if has_arch(cfg, "qwen3_5") {
        return Ok(ArchSpec::qwen("qwen3_5", true));
    }
    if has_arch(cfg, "qwen3") {
        return Ok(ArchSpec::qwen("qwen3", false));
    }
    if has_arch(cfg, "afmoe") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            ..ArchSpec::new("afmoe")
        });
    }
    if has_arch(cfg, "gemma4") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            use_layer_types: true,
            ..ArchSpec::new("gemma4")
        });
    }
    if has_arch(cfg, "gemma3n") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            use_layer_types: true,
            ..ArchSpec::new("gemma3n_text")
        });
    }
    if has_arch(cfg, "gemma3forconditionalgeneration") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            ..ArchSpec::new("gemma3_text")
        });
    }
    if has_arch(cfg, "gemma3") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            ..ArchSpec::new("gemma3_text")
        });
    }
    if has_arch(cfg, "gemma") {
        return Ok(ArchSpec {
            has_qk_norm: true,
            ..ArchSpec::new("gemma")
        });
    }
    if has_arch(cfg, "granitemoehybrid") {
        return Ok(ArchSpec::new("granitemoehybrid"));
    }
    if has_arch(cfg, "granite") {
        return Ok(ArchSpec::new("granite"));
    }
    if has_arch(cfg, "mistral3") {
        return Ok(ArchSpec::new("mistral3"));
    }
    if has_arch(cfg, "mistral") {
        return Ok(ArchSpec::new("mistral"));
    }
    if has_arch(cfg, "smollm3") {
        return Ok(ArchSpec::new("smollm3"));
    }
    if has_arch(cfg, "llama") {
        return Ok(ArchSpec::new("llama"));
    }

    Err(DetectError::Unsupported {
        model_type: cfg.model_type.clone(),
        architectures: cfg.architectures.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_config::load_hf_config_bytes;

    fn detect(json: &str) -> Result<ArchSpec, DetectError> {
        let cfg = load_hf_config_bytes(json.as_bytes()).expect("config");
        detect_arch(&cfg)
    }

    #[test]
    fn detection_precedence_table() {
        let cases: &[(&str, &str)] = &[
            (r#"{"model_type":"llama"}"#, "llama"),
            (r#"{"model_type":"mistral"}"#, "mistral"),
            (r#"{"model_type":"mistral3"}"#, "mistral3"),
            (r#"{"model_type":"qwen3"}"#, "qwen3"),
            (r#"{"model_type":"qwen3_5"}"#, "qwen3_5"),
            (r#"{"model_type":"lfm2"}"#, "lfm2"),
            (r#"{"model_type":"lfm3"}"#, "lfm3"),
            (r#"{"model_type":"lfm3_vl"}"#, "lfm3_vl"),
            (r#"{"model_type":"lfm3_omni"}"#, "lfm3_omni"),
            (r#"{"model_type":"falcon_h1"}"#, "falcon_h1"),
            (r#"{"model_type":"gemma"}"#, "gemma"),
            (r#"{"model_type":"gemma3"}"#, "gemma3_text"),
            (r#"{"model_type":"gemma3_text"}"#, "gemma3_text"),
            (r#"{"model_type":"gemma3n"}"#, "gemma3n_text"),
            (r#"{"model_type":"gemma4"}"#, "gemma4"),
            (r#"{"model_type":"granite"}"#, "granite"),
            (r#"{"model_type":"granitemoehybrid"}"#, "granitemoehybrid"),
            (r#"{"model_type":"smollm3"}"#, "smollm3"),
            (r#"{"model_type":"afmoe"}"#, "afmoe"),
        ];
        for (json, want) in cases {
            assert_eq!(detect(json).expect("detect").name, *want, "{json}");
        }
    }

    #[test]
    fn lfm3_and_omni_precede_plain_lfm() {
        assert_eq!(
            detect(r#"{"model_type":"lfm3"}"#).expect("lfm3").name,
            "lfm3"
        );
        assert_eq!(
            detect(r#"{"model_type":"lfm3_omni"}"#).expect("omni").name,
            "lfm3_omni"
        );
        assert_eq!(
            detect(r#"{"model_type":"lfm2"}"#).expect("lfm2").name,
            "lfm2"
        );
        assert!(
            detect(r#"{"model_type":"lfm3"}"#)
                .expect("lfm3")
                .zero_tail_partial_rope
        );
    }

    #[test]
    fn dspark_is_rejected_before_qwen3() {
        let err = detect(r#"{"model_type":"qwen3","architectures":["Qwen3DSparkModel"]}"#)
            .expect_err("dspark");
        assert_eq!(err.kind(), "dspark");
    }

    #[test]
    fn moe_is_rejected_unless_afmoe_or_gemma4() {
        let err = detect(r#"{"model_type":"llama","num_experts":8}"#).expect_err("moe");
        assert_eq!(err.kind(), "moe_unsupported");
        assert_eq!(
            detect(r#"{"model_type":"gemma4","num_experts":128}"#)
                .expect("gemma4")
                .name,
            "gemma4"
        );
        assert_eq!(
            detect(r#"{"model_type":"afmoe","num_experts":8}"#)
                .expect("afmoe")
                .name,
            "afmoe"
        );
    }

    #[test]
    fn unsupported_model_type() {
        let err = detect(r#"{"model_type":"nope","architectures":["NopeForCausalLM"]}"#)
            .expect_err("unsupported");
        assert_eq!(err.kind(), "unsupported");
    }

    #[test]
    fn architecture_names_are_scanned_case_insensitively() {
        assert_eq!(
            detect(r#"{"architectures":["LlamaForCausalLM"]}"#)
                .expect("llama")
                .name,
            "llama"
        );
    }
}
