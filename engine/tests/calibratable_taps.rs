//! The static `calibratable` classification and the runtime tap inventory agree.
//!
//! For each tiny oracle fixture this loads the instance, taps every dense
//! weight the loader holds (lookup tables included), runs a few tokens and
//! checks that:
//!
//! 1. every tensor a tap recorded is in `Instance::calibratable_weight_names`
//!    and classifies as `calibratable`;
//! 2. no row-lookup table (an untied token embedding, the per-layer embedding,
//!    the n-gram shards) is in the inventory.
//!
//! A new architecture whose forward pass taps a tensor the spec classifies as a
//! lookup table, or the reverse, fails here rather than silently dropping
//! calibration.

use std::collections::BTreeSet;
use std::path::Path;

use mantle_engine::generate::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;
use mantle_engine::{classify_tensor_role_shape, detect_arch, load_hf_config_bytes, taps};

const FIXTURES: &[&str] = &["qwen4_moe", "lfm2_moe", "minicpm5_moe", "qwen3_5_moe"];

fn check(fixture: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(fixture)
        .join("tiny-model");
    let raw = std::fs::read(dir.join("config.json")).expect("config.json");
    let mut cfg = load_hf_config_bytes(&raw).expect("hf config");
    let spec = detect_arch(&mut cfg).expect("arch spec");
    let tied = cfg.tie_word_embeddings != Some(false);

    let mut instance = load_model(dir.join("tiny.mcf"), 16, &LoadOptions::default()).expect("load");
    let calibratable = instance.calibratable_weight_names();
    assert!(!calibratable.is_empty(), "{fixture}: empty inventory");

    let head = instance.output.name().to_string();
    let mut lookups: BTreeSet<String> = BTreeSet::new();
    lookups.insert(instance.embeddings.name().to_string());
    if let Some(ple) = &instance.per_layer_inputs {
        lookups.insert(ple.embeddings.name().to_string());
    }
    for layer in &instance.layers {
        if let Some(ngram) = &layer.ngram_embed {
            lookups.extend(ngram.shards.iter().map(|w| w.name().to_string()));
        }
    }
    for lookup in &lookups {
        if *lookup != head {
            assert!(
                !calibratable.contains(lookup),
                "{fixture}: lookup table {lookup} is in the inventory"
            );
        }
    }
    if !tied {
        assert!(
            !calibratable.contains(instance.embeddings.name()),
            "{fixture}: untied embedding is in the inventory"
        );
    }

    let mut shapes: Vec<(String, Vec<usize>)> = instance
        .weight_slots()
        .iter()
        .map(|slot| {
            let mat = slot.weight.mat();
            (slot.weight.name().to_string(), vec![mat.rows, mat.cols])
        })
        .collect();
    shapes.extend(lookups.iter().map(|name| (name.clone(), vec![1, 1])));
    let tapped: Vec<String> = shapes.iter().map(|(name, _)| name.clone()).collect();

    let mut runner = Runner::load(instance).expect("runner");
    let session = taps::begin(&tapped, 4);
    for token in [1, 2, 3] {
        runner.forward_token(token).expect("token");
    }
    let captured = session.finish();
    let recorded = captured.names();
    assert!(!recorded.is_empty(), "{fixture}: nothing was tapped");
    for name in recorded {
        assert!(
            calibratable.contains(name),
            "{fixture}: {name} was tapped but is not in the inventory"
        );
        let shape = &shapes.iter().find(|(n, _)| n == name).expect("shape").1;
        assert!(
            classify_tensor_role_shape(Some(&cfg), Some(&spec), name, shape).calibratable,
            "{fixture}: {name} was tapped but classifies as not calibratable"
        );
    }
}

#[test]
fn qwen4_moe_taps_match_the_inventory() {
    check(FIXTURES[0]);
}

#[test]
fn lfm2_moe_taps_match_the_inventory() {
    check(FIXTURES[1]);
}

#[test]
fn minicpm5_moe_taps_match_the_inventory() {
    check(FIXTURES[2]);
}

#[test]
fn qwen3_5_moe_taps_match_the_inventory() {
    check(FIXTURES[3]);
}
