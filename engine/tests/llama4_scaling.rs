//! `llama_4_scaling_beta`: the per-position query scale a `nemotron_labs_sigma`
//! config declares (`1 + beta * ln(1 + floor(pos / original_max))`).
//!
//! Both shipped Sigma checkpoints have a context below `original_max`, where the
//! factor is exactly 1, so no checkpoint fixture can see this scale. This test
//! crafts the parameters so the scale is active inside a tiny fixture instead:
//! it must be identity below `original_max`, move the output past it, and be
//! applied identically by the batched prefill and the per-token path.

use std::path::Path;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_model::Llama4QueryScale;

const FIXTURE: &str = "../oracle/minicpm5_moe/tiny-model/tiny.mcf";
const PROMPT: [i32; 4] = [3, 5, 1, 2];

fn load(scale: Option<Llama4QueryScale>) -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let mut instance = load_model(&path, 0, &LoadOptions::default()).expect("load fixture");
    assert!(instance.max_context >= PROMPT.len());
    for layer in &mut instance.layers {
        layer.llama4_query_scale = scale;
    }
    Model::new(instance).expect("forward model")
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn last_logits(scale: Option<Llama4QueryScale>, prompt: &[i32]) -> Vec<f32> {
    let mut model = load(scale);
    model.prefill(prompt).expect("prefill")
}

#[test]
fn the_scale_is_identity_below_original_max() {
    // Positions 0 and 1 sit below original_max 2, so the factor is exactly 1
    // and the prompt must produce bit-identical logits.
    let scale = Some(Llama4QueryScale {
        beta: 0.5,
        original_max: 2,
    });
    let unscaled = last_logits(None, &PROMPT[..2]);
    let scaled = last_logits(scale, &PROMPT[..2]);
    assert_eq!(max_diff(&unscaled, &scaled), 0.0);
}

#[test]
fn the_scale_moves_the_output_past_original_max() {
    let scale = Some(Llama4QueryScale {
        beta: 0.5,
        original_max: 2,
    });
    let unscaled = last_logits(None, &PROMPT);
    let scaled = last_logits(scale, &PROMPT);
    let reference = unscaled.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
    let moved = max_diff(&unscaled, &scaled) / reference;
    assert!(
        moved > 1e-3,
        "the scale did not reach attention: relative move {moved:e}"
    );
}

#[test]
fn batched_prefill_and_the_token_path_agree_with_the_scale() {
    let scale = Some(Llama4QueryScale {
        beta: 0.5,
        original_max: 2,
    });
    let batched = last_logits(scale, &PROMPT);
    let mut model = load(scale);
    let mut token = Vec::new();
    for &tok in &PROMPT {
        token = model.forward_token(tok).expect("forward");
    }
    let reference = token.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
    let rel = max_diff(&batched, &token) / reference;
    assert!(rel < 1e-4, "batched and token paths differ: rel {rel:e}");

    // The token path must apply the scale too, not just the batched one.
    let mut unscaled_model = load(None);
    let mut unscaled = Vec::new();
    for &tok in &PROMPT {
        unscaled = unscaled_model.forward_token(tok).expect("forward");
    }
    let moved = max_diff(&token, &unscaled) / reference;
    assert!(
        moved > 1e-3,
        "the token path ignored the scale: relative move {moved:e}"
    );
}
