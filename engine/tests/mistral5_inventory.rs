//! NemoChonk / Mistral 5 configs resolve through the shared loader.
//!
//! Both checkpoints are config-only at this stage: the architecture is
//! detected, its per-block mixer/FFN pattern resolves to layer configs and the
//! inventory validates. The loader's architecture gate still refuses
//! `mistral_large5` until a forward exists, so these tests pin the layer
//! geometry the forward will be built against.

use mantle_engine::loader::resolve_layer_configs;
use mantle_model::{detect_arch, load_hf_config_bytes};

const NANO: &str = include_str!("../../testdata/mistral5/params-nano.json");
const FLASH: &str = include_str!("../../testdata/mistral5/params-flash.json");

fn resolved(
    raw: &str,
) -> (
    Vec<mantle_engine::loader::LayerLoadConfig>,
    mantle_model::HFConfig,
) {
    let mut cfg = load_hf_config_bytes(raw.as_bytes()).expect("params");
    let spec = detect_arch(&mut cfg).expect("arch");
    assert_eq!(spec.name, "mistral_large5");
    assert!(spec.use_layer_types);
    let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
    (configs, cfg)
}

#[test]
fn nano_layers_resolve_to_mixers() {
    let (configs, cfg) = resolved(NANO);
    assert_eq!(configs.len(), 40);
    let full: Vec<usize> = configs
        .iter()
        .enumerate()
        .filter(|(_, lc)| lc.attn_type == "full_attention")
        .map(|(index, _)| index)
        .collect();
    assert_eq!(full, vec![3, 7, 12, 17, 22, 27, 32, 36]);
    for (index, lc) in configs.iter().enumerate() {
        if lc.attn_type == "full_attention" {
            assert_eq!(lc.head_count, 16, "block {index}");
            assert_eq!(lc.head_kv, 1, "block {index} sparse MQA");
            assert_eq!(lc.head_dim, 256, "block {index}");
        } else {
            assert_eq!(lc.attn_type, "linear_attention", "block {index}");
            assert_eq!(lc.head_kv, 0, "block {index} linear attention");
        }
    }
    let spec = detect_arch(&mut cfg.clone()).expect("arch");
    spec.inventory
        .as_ref()
        .expect("inventory")
        .validate_config(&cfg)
        .expect("config accepted");
    assert_eq!(spec.names.embedding, "tok_embeddings.weight");
    assert_eq!(spec.names.output_norm, "norm.weight");
}

#[test]
fn flash_layers_resolve_to_mixers() {
    let (configs, cfg) = resolved(FLASH);
    assert_eq!(configs.len(), 52);
    assert_eq!(
        configs
            .iter()
            .filter(|lc| lc.attn_type == "full_attention")
            .count(),
        12
    );
    assert_eq!(
        configs
            .iter()
            .filter(|lc| lc.attn_type == "linear_attention")
            .count(),
        40
    );
    let spec = detect_arch(&mut cfg.clone()).expect("arch");
    spec.inventory
        .as_ref()
        .expect("inventory")
        .validate_config(&cfg)
        .expect("config accepted");
}
