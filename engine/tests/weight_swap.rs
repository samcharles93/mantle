//! Swapping a weight in a loaded model, the path `mantle probe --score kl`
//! scores candidates on.
//!
//! The tiny LFM2-MoE checkpoint stores every expert separately and has
//! attention, short-conv and MoE layers, so it covers most slot kinds.

use std::path::{Path, PathBuf};

use mantle_engine::generate::Model;
use mantle_engine::loader::{LoadOptions, load_model, weight_from_mat};
use mantle_engine::model::{Mat, ModelFile};
use mantle_engine::runner::Runner;
use mantle_engine::runtime::StackedMat;
use mcf::DType;

const TOKENS: [i32; 3] = [5, 9, 2];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/lfm2_moe/tiny-model/tiny.mcf")
}

fn runner() -> Runner {
    let instance = load_model(fixture(), 16, &LoadOptions::default()).expect("load");
    Runner::load(instance).expect("runner")
}

fn logits(runner: &mut Runner) -> Vec<f32> {
    runner.reset();
    let mut last = Vec::new();
    for token in TOKENS {
        last = runner.forward_token(token).expect("forward");
    }
    last
}

#[test]
fn every_matrix_in_the_container_has_a_slot() {
    let file = ModelFile::map(fixture()).expect("map");
    let mut instance = runner().into_instance();
    let slots: Vec<String> = instance
        .weight_slots()
        .iter()
        .map(|slot| slot.weight.name().to_string())
        .collect();
    let matrices: Vec<&str> = file
        .tensors()
        .iter()
        .filter(|entry| entry.shape.len() == 2 && !entry.name.contains("norm"))
        .map(|entry| entry.name.as_str())
        .collect();
    assert!(matrices.len() > 40, "the fixture has its experts");
    let missing: Vec<&&str> = matrices
        .iter()
        .filter(|name| !slots.iter().any(|slot| slot == *name))
        .collect();
    assert!(missing.is_empty(), "matrices without a slot: {missing:?}");
    // Only a tied head shares a name, with the embedding; a swap by name
    // has to cover both.
    let mut sorted = slots.clone();
    sorted.sort();
    let mut shared: Vec<&String> = sorted
        .windows(2)
        .filter(|pair| pair[0] == pair[1])
        .map(|pair| &pair[0])
        .collect();
    shared.dedup();
    assert_eq!(
        shared,
        vec!["model.embed_tokens.weight"],
        "names with two slots"
    );
    assert_eq!(
        instance
            .weight_slots_named("model.embed_tokens.weight")
            .len(),
        2
    );
}

#[test]
fn the_embedding_and_head_keep_the_loaders_no_repack_choice() {
    let mut instance = runner().into_instance();
    for (name, repack) in [
        ("model.embed_tokens.weight", false),
        ("model.layers.1.feed_forward.experts.0.w1.weight", true),
        ("model.layers.1.self_attn.q_proj.weight", true),
    ] {
        let slots = instance.weight_slots_named(name);
        assert!(!slots.is_empty(), "{name} has no slot");
        assert!(
            slots.iter().all(|slot| slot.allow_repack == repack),
            "{name}"
        );
    }
    assert!(
        instance
            .weight_slots_named("model.layers.0.nope.weight")
            .is_empty()
    );
}

#[test]
fn a_swapped_weight_changes_the_logits_and_restoring_it_undoes_that() {
    let mut plain = runner();
    let want = logits(&mut plain);

    // Zero the attention output projection, which every token passes through.
    let name = "model.layers.1.self_attn.out_proj.weight";
    let mut instance = plain.into_instance();
    let slot = instance.weight_slots_named(name).pop().expect("slot");
    let (rows, cols) = (slot.weight.rows(), slot.weight.cols());
    let zeros =
        Mat::from_owned_raw(rows, cols, DType::F32, vec![0u8; rows * cols * 4]).expect("mat");
    let replacement =
        weight_from_mat(name, zeros, slot.allow_repack, &LoadOptions::default()).expect("weight");
    let original = std::mem::replace(slot.weight, replacement);

    let mut swapped = Runner::load(instance).expect("swapped runner");
    let got = logits(&mut swapped);
    assert_ne!(got, want, "zeroing {name} left the logits unchanged");

    let mut instance = swapped.into_instance();
    *instance
        .weight_slots_named(name)
        .pop()
        .expect("slot")
        .weight = original;
    let mut restored = Runner::load(instance).expect("restored runner");
    assert_eq!(
        logits(&mut restored),
        want,
        "restoring {name} did not undo it"
    );
}

fn qwen4_fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf")
}

fn qwen4_runner() -> Runner {
    let instance = load_model(qwen4_fixture(), 16, &LoadOptions::default()).expect("load");
    Runner::load(instance).expect("runner")
}

fn qwen4_logits(runner: &mut Runner) -> Vec<f32> {
    runner.reset();
    let mut last = Vec::new();
    for token in [1, 2, 3] {
        last = runner.forward_token(token).expect("forward");
    }
    last
}

#[test]
fn a_stacked_weight_swap_changes_logits_and_restoring_undoes_it() {
    let mut plain = qwen4_runner();
    let want = qwen4_logits(&mut plain);
    let name = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    let mut instance = plain.into_instance();
    let slot = instance
        .stacked_slots_named(name)
        .pop()
        .expect("stacked slot");
    let rows = slot.experts * slot.rows_per_expert;
    let cols = slot.cols;
    let zeros = Mat::from_owned_raw(rows, cols, DType::F32, vec![0u8; rows * cols * 4])
        .expect("zero stack");
    let original = std::mem::replace(slot.weight, StackedMat::Dense(zeros));
    let mut swapped = Runner::load(instance).expect("swapped runner");
    let got = qwen4_logits(&mut swapped);
    assert_ne!(got, want, "zeroing {name} left logits unchanged");

    let mut instance = swapped.into_instance();
    *instance
        .stacked_slots_named(name)
        .pop()
        .expect("stacked slot")
        .weight = original;
    let mut restored = Runner::load(instance).expect("restored runner");
    assert_eq!(
        qwen4_logits(&mut restored),
        want,
        "restoring {name} did not undo it"
    );
}
