//! `inkling2_loop` detection and tensor-name mapping.
//!
//! These tests pin the recognition path and every name the current `ArchNames`
//! shape can express. The checkpoint test skips when the published config is
//! absent.

#[cfg(feature = "full-parity")]
use std::path::PathBuf;

#[cfg(feature = "full-parity")]
use mantle_model::load_hf_config_bytes;
use mantle_model::{HFConfig, detect_arch};

#[cfg(feature = "full-parity")]
fn checkpoint() -> PathBuf {
    std::env::var_os("MANTLE_INKLING_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/hf_repos/Inkling-2-Mini"))
}

#[test]
fn detection_exempts_inkling_from_the_moe_gate() {
    let mut cfg = HFConfig {
        model_type: "inkling2_loop".to_string(),
        num_experts: 128,
        num_experts_per_tok: 8,
        ..HFConfig::default()
    };
    let spec = detect_arch(&mut cfg).expect("inkling2_loop must be recognised");
    assert_eq!(spec.name, "inkling2_loop");
    assert!(spec.use_layer_types);
    assert!(
        spec.names.ffn_up.is_none(),
        "experts are stacked, not per-FFN"
    );
    assert_eq!(spec.names.embedding, "model.llm.embed.weight");
    assert_eq!(
        spec.names.wq.expect("wq")(7),
        "model.llm.layers.7.attn.wq_du.weight"
    );
    assert_eq!(
        spec.names.moe_router.expect("router")(3),
        "model.llm.layers.3.mlp.gate.weight"
    );
    assert_eq!(
        spec.names.moe_expert_bias.expect("router bias")(3),
        "model.llm.layers.3.mlp.gate.bias"
    );
}

#[cfg(feature = "full-parity")]
#[test]
fn published_config_detects_and_parses() {
    let path = checkpoint().join("config.json");
    let Ok(raw) = std::fs::read(&path) else {
        mantle_testkit::skip!("skip: {} not present", path.display());
        return;
    };
    let mut cfg: HFConfig = load_hf_config_bytes(&raw).expect("parse config.json");
    let spec = detect_arch(&mut cfg).expect("detect");
    assert_eq!(spec.name, "inkling2_loop");
    assert_eq!(cfg.hidden_size, 2304);
    assert_eq!(cfg.num_hidden_layers, 24);
    assert_eq!(cfg.num_attention_heads, 24);
    assert_eq!(cfg.num_key_value_heads, 8);
    assert_eq!(cfg.vocab_size, 201024);
    // Full attention every sixth layer; the rest are sliding. The published
    // config has no `layer_types`, so this also covers the derived list.
    let full: Vec<usize> = cfg
        .layer_types
        .iter()
        .enumerate()
        .filter(|(_, kind)| kind.as_str() == "full_attention")
        .map(|(layer, _)| layer)
        .collect();
    assert_eq!(full, [5, 11, 17, 23]);
}
