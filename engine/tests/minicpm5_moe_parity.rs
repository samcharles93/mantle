//! Whole-model parity for the published MiniCPM5-15B-A2.5B checkpoint.
//!
//! The reference is `oracle/minicpm5_moe/real_greedy.json`, produced by
//! `oracle/minicpm5_moe/real_parity.py` from the HF implementation on CPU: the
//! prompt's literal token ids, the last position's residual after every decoder
//! layer, and the greedy continuation with the top of each step's logits and the
//! top-1 margin. The ids are recorded rather than re-tokenised, so this gate
//! never needs a tokenizer.
//!
//! The reference is bfloat16, not float32: this checkpoint's float32 weights are
//! 60 GB and the host does not have them. bfloat16 output rounding moves the
//! residual stream ~0.4% per layer and the model amplifies that, so two correct
//! implementations disagree in the tenths of a logit by mid-depth. Two
//! consequences for what this gate can assert:
//!
//! - The per-layer comparison is relative to the layer's own L2 norm. Measured
//!   against the reference, bfloat16 lands at 1e-3 to 2e-2; a structural error
//!   moves a layer by tens of percent.
//! - A greedy token can be compared only where the reference's own top-1 margin
//!   is wider than the distance measured between the two implementations. Four
//!   of the sixteen steps are outside that (margins of 0.375, 0.0, 0.0 and
//!   0.125 against drifts of 0.89, 0.30, 0.25 and 0.30); they are reported and
//!   not asserted, and the number that was gated is asserted, so a prompt that
//!   gates nothing fails instead of passing quietly. The other twelve agree.
//!
//! What this tier cannot see, and the tiny float32 fixture can: anything that
//! changes routing or a scale by a few percent. `real_greedy.json` records no
//! router logits, so a different expert among equally scored candidates, or a
//! route scale wrong by 1%, moves a layer by less than the bfloat16 floor.
//! `minicpm5_moe_matches_the_tiny_oracle` and the `ops/src/routing.rs` tests are
//! the gates for those.
//!
//! Run with `--features full-parity`, which is the tier that has the model:
//!
//! ```sh
//! cargo test -p mantle-engine --features full-parity --test minicpm5_moe_parity
//! ```
//!
//! The container is built from the HF checkpoint with
//! `mantle pack --input /work/models/hf_repos/MiniCPM5-15B-A2.5B`. Every layer is
//! gated grouped-query attention, and 27 of them route to 16 of 160 experts with
//! a shared expert and a 3.66 route scale, so a per-layer match needs all of it.

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::TraceSink;
use mantle_testkit::{argmax_i32, model_dir};
use serde::Deserialize;

const MODEL: &str = "MiniCPM5-15B-A2.5B.mcf";

/// Relative L2 error per layer's residual. Measured against the reference:
/// 5.5e-3 at layer 0, 1.4e-2 at layer 15, 8.1e-2 at layer 27. A dropped
/// mechanism moves a layer by tens of percent, so the bound separates the
/// bfloat16 floor from a structural error by an order of magnitude.
const LAYER_TOL: f32 = 0.2;

/// Steps the token comparison has to reach. Measured: twelve of sixteen.
const GATED_FLOOR: usize = 8;

#[derive(Deserialize)]
struct Step {
    argmax: i32,
    top_indices: Vec<i32>,
    top_logits: Vec<f32>,
    margin: f32,
}

#[derive(Deserialize)]
struct Reference {
    prompt_ids: Vec<i32>,
    /// `[layer][hidden]`, the last position's residual after each decoder layer.
    layers: Vec<Vec<f32>>,
    greedy: Vec<i32>,
    steps: Vec<Step>,
}

fn reference_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/minicpm5_moe/real_greedy.json")
}

fn l2(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum::<f32>().sqrt()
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

    // The prompt's residuals: the shape that a structural error breaks.
    let prompt = &reference.prompt_ids[..reference.prompt_ids.len() - 1];
    model.prefill(prompt).expect("prefill the prompt prefix");
    let last = *reference.prompt_ids.last().expect("prompt");
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut logits = {
        let mut sink = Collector(&mut rows);
        model
            .forward_token_with_trace(last, &mut sink)
            .expect("forward the last prompt token")
    };
    assert_eq!(rows.len(), reference.layers.len(), "layer count");

    let mut worst_layer = 0.0f32;
    let mut worst_at = 0usize;
    for (layer, (got, want)) in rows.iter().zip(&reference.layers).enumerate() {
        let error = l2(&got
            .iter()
            .zip(want)
            .map(|(a, b)| a - b)
            .collect::<Vec<f32>>());
        let scale = l2(want);
        let relative = if scale > 0.0 { error / scale } else { error };
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = got
            .iter()
            .zip(want)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "layer {layer:2}: l2 {scale:9.3}, diff {diff:8.3e} of peak {peak:8.3}, relative \
             {relative:9.3e}"
        );
        assert!(
            relative < LAYER_TOL,
            "layer {layer}: residual differs by {relative:.3e} of the layer's L2 norm {scale:.3}, \
             bound {LAYER_TOL}"
        );
        if relative > worst_layer {
            worst_layer = relative;
            worst_at = layer;
        }
    }

    // The greedy continuation. The sequence follows the reference's tokens, so
    // every step yields a drift measurement whether or not the two agreed, and
    // a step is gated only where that drift was inside the reference's own
    // top-1 margin. A step outside it proves nothing and is reported, not
    // tolerated.
    let mut worst_logits = 0.0f32;
    let mut gated = 0usize;
    let mut ungated = Vec::new();
    for (index, step) in reference.steps.iter().enumerate() {
        assert_eq!(
            step.argmax, reference.greedy[index],
            "step {index}: the fixture's greedy list and its own steps disagree"
        );
        let choice = argmax_i32(&logits);
        let switched = (logits[choice as usize] - logits[step.argmax as usize]).abs();
        let mut drift = 0.0f32;
        for (&want, &want_logit) in step.top_indices.iter().zip(&step.top_logits) {
            drift = drift.max((logits[want as usize] - want_logit).abs());
        }
        let agreed = choice == step.argmax;
        if drift < step.margin {
            println!(
                "step {index}: token {choice}, margin {:.3}, logit drift {drift:.3e}, gated",
                step.margin
            );
            assert!(
                agreed,
                "step {index}: mantle picked {choice} over the reference's {} at a switch distance \
                 of {switched:.3}, with only {drift:.3e} of drift inside a {:.3} margin, so this is \
                 a real difference",
                step.argmax, step.margin
            );
            worst_logits = worst_logits.max(drift);
            gated += 1;
        } else {
            println!(
                "step {index}: token {choice}, margin {:.3}, logit drift {drift:.3e}, ungated \
                 (drift exceeds margin), switch distance {switched:.3}",
                step.margin
            );
            ungated.push(index);
        }
        logits = model.forward_token(step.argmax).expect("forward token");
    }
    println!(
        "gated {gated}/{} greedy steps, {ungated:?} ungated, worst layer {worst_at} at \
         {worst_layer:.3e}, worst gated logit drift {worst_logits:.3e}",
        reference.steps.len()
    );
    assert!(
        gated >= GATED_FLOOR,
        "only {gated} steps had a margin wider than the drift, floor {GATED_FLOOR}"
    );
}

/// Collects the residual stream after every decoder layer for one token.
struct Collector<'a>(&'a mut Vec<Vec<f32>>);

impl TraceSink for Collector<'_> {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if layer >= 0 {
            self.0.push(values.to_vec());
        }
    }
}
