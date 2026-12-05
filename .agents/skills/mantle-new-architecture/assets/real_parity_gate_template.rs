// Template: the full-parity gate for a published checkpoint.
//
// `engine/tests/<arch>_parity.rs`, gated on the `full-parity` feature because that is
// the tier with the model corpus. The fixture comes from
// `scripts/hf_greedy_fixture.py` and is committed; the container is not, so the test
// skips when it is absent (`MANTLE_MCF_DIR` or `/work/models/mcf`).
//
// Three assertions, weakest first: the greedy ids, the top-k order, and the logits
// within a tolerance taken from a measurement.
//
// ```sh
// just test-full                       # or:
// cargo test --release -p mantle-engine --features full-parity --test <arch>_parity -- --nocapture
// ```
//
// Placeholders are marked `FILL(`, not the repo's placeholder marker, because
// `scripts/check_todos.py` rejects that marker in tracked source. `scripts/dupcheck.py`
// scans every `.rs` in the tree, so this file stays a skeleton.

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_testkit::{argmax_i32, model_dir};
use serde::Deserialize;

const MODEL: &str = "<name>.mcf"; // FILL(<arch>)

#[derive(Deserialize)]
struct Step {
    argmax: i32,
    top_indices: Vec<i32>,
    top_logits: Vec<f32>,
    // Recorded by `hf_greedy_fixture.py`: how far top-1 sat above top-2. A step under
    // ~0.05 logits is a coin flip between two correct implementations.
    #[serde(default)]
    margin: f32,
}

#[derive(Deserialize)]
struct Reference {
    prompt_ids: Vec<i32>,
    greedy: Vec<i32>,
    steps: Vec<Step>,
    #[serde(default)]
    dtype: String,
}

fn reference_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/<arch>/real_greedy.json") // FILL(<arch>)
}

#[test]
fn greedy_matches_the_published_checkpoint() {
    let path = model_dir().join(MODEL);
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(reference_path()).expect("the fixture")).expect("json");
    assert_eq!(
        reference.dtype, "float32",
        "a bf16 reference cannot gate a ranking: see references/parity-in-practice.md"
    );
    if !path.exists() {
        mantle_testkit::skip!("skip: {} not present", path.display());
        return;
    }
    let instance = load_model(&path, 0, &LoadOptions::default()).expect("load");
    let mut model = Model::new(instance).expect("model");

    let mut logits = model.prefill(&reference.prompt_ids).expect("prefill the prompt");
    let mut greedy = Vec::with_capacity(reference.steps.len());
    let mut worst = 0.0f32;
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
            assert_eq!(
                order[slot] as i32, want,
                "step {index}: token {want} is not ranked {slot}"
            );
            worst = worst.max((logits[order[slot]] - step.top_logits[slot]).abs());
        }
        greedy.push(choice);
        logits = model.forward_token(choice).expect("forward token");
    }
    let thinnest = reference
        .steps
        .iter()
        .map(|step| step.margin)
        .fold(f32::MAX, f32::min);
    println!("greedy {greedy:?}, worst top-k logit diff {worst:.3e}, thinnest margin {thinnest:.3}");
    assert_eq!(greedy, reference.greedy);
    // Set this from the measurement, not from hope: LFM2-MoE measured 3.5e-5.
    assert!(worst < 1e-3, "top-k logits differ by {worst:.3e}");
}
