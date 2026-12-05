//! Whole-model parity for the published LFM2.5-8B-A1B checkpoint.
//!
//! The reference is `oracle/lfm2_moe/real_greedy.json`, produced by
//! `oracle/lfm2_moe/real_parity.py` from the HF implementation in float32 on CPU:
//! the prompt's literal token ids, the greedy continuation, and the top of each
//! step's logits. The ids are recorded rather than re-tokenised, so this gate
//! never needs a tokenizer.
//!
//! Float32, not the checkpoint's own bfloat16: bfloat16 output rounding moves the
//! residual stream ~0.4% per layer and the model amplifies that, so a bfloat16
//! reference disagrees with any other implementation in the tens of a logit by
//! layer 18 and reorders ranks 2..8. In float32 the same comparison lands within
//! 1.1e-5 per layer.
//!
//! Run with `--features full-parity`, which is the tier that has the model:
//!
//! ```sh
//! cargo test -p mantle-engine --features full-parity --test lfm2_moe_parity
//! ```
//!
//! The container is built from the HF checkpoint with
//! `mantle pack --input /work/models/hf_repos/LFM2.5-8B-A1B`. Every greedy step
//! is a routed block on a conv or attention layer, so the tokens agree only if
//! the router, the per-expert weights and both mixing layers do.

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_testkit::{argmax_i32, model_dir};
use serde::Deserialize;

const MODEL: &str = "LFM2.5-8B-A1B.mcf";

#[derive(Deserialize)]
struct Step {
    argmax: i32,
    top_indices: Vec<i32>,
    top_logits: Vec<f32>,
}

#[derive(Deserialize)]
struct Reference {
    prompt_ids: Vec<i32>,
    greedy: Vec<i32>,
    steps: Vec<Step>,
}

fn reference_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/lfm2_moe/real_greedy.json")
}

#[test]
fn greedy_matches_the_published_checkpoint() {
    let path = model_dir().join(MODEL);
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(reference_path()).expect("real_greedy.json"))
            .expect("real_greedy.json");
    if !path.exists() {
        mantle_testkit::skip!("skip: {} not present", path.display());
        return;
    }
    let instance = load_model(&path, 0, &LoadOptions::default()).expect("load");
    let mut model = Model::new(instance).expect("model");

    let mut logits = model
        .prefill(&reference.prompt_ids)
        .expect("prefill the prompt");
    let mut greedy = Vec::with_capacity(reference.steps.len());
    let mut worst_logits = 0.0f32;
    for (index, step) in reference.steps.iter().enumerate() {
        let choice = argmax_i32(&logits);
        assert_eq!(
            choice,
            step.argmax,
            "step {index}: greedy token, reference {:?}",
            &reference.greedy[..=index]
        );
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        for (slot, &want) in step.top_indices.iter().enumerate() {
            let got = order[slot] as i32;
            assert_eq!(got, want, "step {index}: token {want} is not ranked {slot}");
            let diff = (logits[order[slot]] - step.top_logits[slot]).abs();
            worst_logits = worst_logits.max(diff);
        }
        greedy.push(choice);
        logits = model.forward_token(choice).expect("forward token");
    }
    println!("greedy {greedy:?}, worst top-8 logit diff {worst_logits:.3e}");
    assert_eq!(greedy, reference.greedy);
    // Both sides are float32 over the same bf16 weights: measured 5.7e-5.
    assert!(
        worst_logits < 1e-3,
        "top-8 logits differ by {worst_logits:.3e}"
    );
}
