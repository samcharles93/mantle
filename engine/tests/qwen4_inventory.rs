//! The Qwen4 inventory against the tiny reference checkpoint and the
//! published one.
//!
//! `oracle/qwen4_moe/tiny-model` is in the published naming (stacked experts,
//! a sharded n-gram table), so an exact comparison of the text tensors pins
//! every naming rule: the mixers on each sublayer and before the head, the
//! indexer on attention layers only, the n-gram block on the `ple_layer_ids`
//! layer only, and the shard count. The vision tower and the MTP block sit
//! outside the text namespace and are left out. Skips when a checkpoint is
//! absent.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mantle_engine::loader::{LayerLoadConfig, resolve_layer_configs};
use mantle_model::{HFConfig, LayerGeometry, TensorWidth, detect_arch, load_hf_config_bytes};

fn is_text_tensor(name: &str) -> bool {
    name.starts_with("model.language_model.") || name == "lm_head.weight"
}

/// Detects the architecture, resolves the layer geometry through the shared
/// loader, and checks the checkpoint's text tensors against the inventory by
/// name and shape. Returns the number of tensors checked.
fn check_checkpoint(dir: &Path, cfg: &HFConfig) -> usize {
    let mut detected = cfg.clone();
    let spec = detect_arch(&mut detected).expect("architecture");
    assert_eq!(spec.name, "qwen4_moe");
    let configs = resolve_layer_configs(cfg, &spec).expect("layer configs");
    let geometry: Vec<LayerGeometry> = configs.iter().map(LayerLoadConfig::geometry).collect();
    let inventory = spec.inventory.as_ref().expect("inventory");
    inventory.validate_config(cfg).expect("config accepted");

    let model = mcf::SafetensorsModel::open(dir).expect("safetensors");
    let available: BTreeSet<String> = model
        .sorted_names()
        .into_iter()
        .filter(|name| is_text_tensor(name))
        .collect();
    let expected: BTreeSet<String> = inventory.tensor_names(cfg).into_iter().collect();
    let missing: Vec<&String> = expected.difference(&available).collect();
    let extra: Vec<&String> = available.difference(&expected).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "inventory differs:\n  missing: {missing:#?}\n  extra: {extra:#?}"
    );
    for name in &available {
        let tensor = model.tensor(name).unwrap_or_else(|| panic!("{name}"));
        let want = inventory
            .expected_shape(cfg, &geometry, name, TensorWidth::Logical)
            .unwrap_or_else(|err| panic!("{err}"));
        let got: Vec<u64> = tensor.info.shape.iter().map(|&dim| dim as u64).collect();
        assert_eq!(got, want, "{name} shape");
    }
    available.len()
}

fn load_config(dir: &Path) -> Option<HFConfig> {
    let bytes = std::fs::read(dir.join("config.json")).ok()?;
    Some(load_hf_config_bytes(&bytes).expect("parse config"))
}

#[test]
fn tiny_checkpoint_matches_the_inventory_exactly() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("qwen4_moe")
        .join("tiny-model");
    let Some(cfg) = load_config(&dir).filter(|_| dir.join("model.safetensors").exists()) else {
        mantle_testkit::skip!(
            "skip: {} not present; run oracle/qwen4_moe/gen_tiny.py",
            dir.display()
        );
        return;
    };
    // The nested text config folded in, and the indexed layers renamed.
    assert_eq!((cfg.hc_count, cfg.hc_lowrank), (4, 16));
    assert_eq!(cfg.ple_layer_ids, [2]);
    assert_eq!(cfg.eos_token_id, Some(1));
    assert_eq!(cfg.output_gate_type, "sigmoid");
    assert_eq!(cfg.shared_expert_intermediate_size, 24);
    assert!(cfg.is_full_attention_layer(3) && cfg.is_full_attention_layer(7));
    assert!(!cfg.is_full_attention_layer(1));

    // 1 embedding + 1 head + 3 head-mixer tensors; per layer 8 mixer
    // tensors and 7 MoE tensors; 9 DeltaNet tensors on each of 6 linear
    // layers, 9 attention and indexer tensors on each of 2 attention layers;
    // the n-gram block's 9 tensors and 4 shards on one layer.
    let checked = check_checkpoint(&dir, &cfg);
    assert_eq!(checked, 5 + 8 * 15 + 6 * 9 + 2 * 9 + 13);
}

/// The published checkpoint: its config writes the attention layers as
/// `full_attention`, carries `eos_token_id` as a number and leaves `seed` out.
/// Opening the directory reads only the shard headers.
#[cfg(feature = "full-parity")]
#[test]
fn published_checkpoint_matches_the_inventory_exactly() {
    let dir = std::env::var_os("MANTLE_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/hf_repos/Qwen4-35B-A3B"));
    let sharded = dir.join("model.safetensors.index.json").exists();
    let Some(cfg) = load_config(&dir).filter(|_| sharded) else {
        assert!(
            std::env::var_os("MANTLE_QWEN4_DIR").is_none(),
            "MANTLE_QWEN4_DIR is set but {} has no config.json or shard index",
            dir.display()
        );
        mantle_testkit::skip!("skip: {} not present", dir.display());
        return;
    };
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!((cfg.hc_count, cfg.hc_lowrank), (4, 256));
    assert_eq!(cfg.eos_token_id, Some(248044));
    assert_eq!(
        (0..40)
            .filter(|&layer| cfg.is_full_attention_layer(layer))
            .count(),
        10,
        "one attention layer in four"
    );
    let checked = check_checkpoint(&dir, &cfg);
    assert_eq!(checked, 5 + 40 * 15 + 30 * 9 + 10 * 9 + 9 + 128);
}
