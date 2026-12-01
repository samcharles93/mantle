//! The Inkling inventory against the tiny reference checkpoint.
//!
//! `rust/oracle/inkling/tiny-model` was written by `save_pretrained` in the
//! published checkpoint's naming, so an exact set comparison here pins every
//! naming rule (attention-residual queries, full versus sliding layers, looped
//! controllers, convolutions, stacked experts) before any forward code exists.
//! Skips when the oracle has not been generated.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantle_engine::inkling::InklingConfig;

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("inkling")
        .join("tiny-model")
}

#[test]
fn tiny_checkpoint_matches_the_inventory_exactly() {
    let dir = model_dir();
    let config_path = dir.join("config.json");
    let weights_path = dir.join("model.safetensors");
    if !config_path.exists() || !weights_path.exists() {
        eprintln!(
            "skip: {} not present; run rust/oracle/inkling/gen_tiny.py",
            dir.display()
        );
        return;
    }
    let config =
        InklingConfig::parse(&std::fs::read(&config_path).expect("config")).expect("parse");
    assert_eq!(config.num_hidden_layers, 12);
    assert_eq!(config.loop_layers(), 6);

    let model = mcf::SafetensorsModel::open(&weights_path).expect("safetensors");
    let available: BTreeMap<String, ()> = model
        .sorted_names()
        .into_iter()
        .map(|name| (name, ()))
        .collect();
    let (missing, extra) = config.inventory_diff(&available);
    assert!(
        missing.is_empty() && extra.is_empty(),
        "inventory differs:\n  missing: {missing:#?}\n  extra: {extra:#?}"
    );
    assert_eq!(available.len(), 350, "the reference checkpoint's tensors");
}
