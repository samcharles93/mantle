//! Whole-model parity for the published Qwen4-35B-A3B checkpoint.
//!
//! The reference is `oracle/qwen4_moe/real_greedy.json`, produced by
//! `oracle/qwen4_moe/real_parity.py` in float32 (one decoder layer materialized
//! at a time on CPU with the 38 GiB PLE table mmap-ed on storage): the literal
//! teacher-forced token ids, the last position's `4 x 2048` stream state after
//! every layer, the last position's router top-8 selections and 8th-vs-9th
//! softmax probability gaps, and every position's top-16 logits with top-1
//! margin.
//!
//! Run with `--features full-parity`:
//!
//! ```sh
//! cargo test --release -p mantle-engine --features full-parity --test qwen4_real_parity -- --nocapture
//! ```

#![cfg(feature = "full-parity")]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::TraceSink;
use mantle_testkit::{argmax_i32, model_dir};
use serde::Deserialize;

const MODEL: &str = "Qwen4-35B-A3B.mcf";

/// Tightened bound on relative L2 error per layer's stream state for BF16
/// weights evaluated in float32 (~3.8x measured ceiling).
///
/// First measured run against `oracle/qwen4_moe/real_greedy.json` (37 tokens):
/// - Worst layer rel_l2: `7.877e-6` (layer 39; vs `7.137e-1` wrong position,
///   `2.598e-1` skipped layer)
/// - Routers gated: 40/40 layers (`max weight drift 1.982e-6`)
/// - Logits gated: 37/37 positions (`worst top-16 drift 3.223e-4`,
///   `wrong-pos min drift 4.032e0`)
const LAYER_TOL: f32 = 3e-5;

/// Minimum router drift floor when comparing the 8th-vs-9th softmax weight gap.
const ROUTER_DRIFT_FLOOR: f32 = 1e-6;

#[derive(Deserialize)]
struct PositionCapture {
    argmax: i32,
    top_indices: Vec<i32>,
    top_logits: Vec<f32>,
    margin: f32,
}

#[derive(Deserialize)]
struct RouterCapture {
    indices: Vec<usize>,
    weights: Vec<f32>,
    gap: f32,
}

#[derive(Deserialize)]
struct Reference {
    dtype: String,
    prompt_ids: Vec<i32>,
    /// `[layer][hc_count * hidden]`, last position's streams leaving each layer.
    layers: Vec<Vec<f32>>,
    /// `[layer]`, last position's router selection and 8th-vs-9th gap.
    routers: Vec<RouterCapture>,
    /// `[pos]`, top-16 logits and top-1 margin per input position.
    positions: Vec<PositionCapture>,
}

fn reference_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/real_greedy.json")
}

fn l2(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let err: f32 = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    let scale = l2(want);
    if scale > 0.0 { err / scale } else { err }
}

#[derive(Default)]
struct Collector {
    /// `[pos][layer][stream_width]`
    layers: Vec<Vec<Vec<f32>>>,
    /// `[pos][layer](indices, weights)`
    routers: Vec<Vec<(Vec<usize>, Vec<f32>)>>,
    current_layers: Vec<Vec<f32>>,
    current_routers: Vec<(Vec<usize>, Vec<f32>)>,
}

impl Collector {
    fn finish_token(&mut self) {
        self.layers.push(std::mem::take(&mut self.current_layers));
        self.routers.push(std::mem::take(&mut self.current_routers));
    }
}

impl TraceSink for Collector {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if layer >= 0 {
            self.current_layers.push(values.to_vec());
        }
    }

    fn router_selection(&mut self, _layer: usize, indices: &[usize], weights: &[f32]) {
        self.current_routers
            .push((indices.to_vec(), weights.to_vec()));
    }
}

#[test]
fn real_checkpoint_matches_float32_reference() {
    let ref_path = reference_path();
    if !ref_path.exists() {
        mantle_testkit::skip!("skip: {} not present", ref_path.display());
        return;
    }
    let path = model_dir().join(MODEL);
    if !path.exists() {
        mantle_testkit::skip!("skip: {} not present", path.display());
        return;
    }

    let reference: Reference =
        serde_json::from_slice(&std::fs::read(&ref_path).expect("read real_greedy.json"))
            .expect("parse real_greedy.json");
    assert_eq!(reference.dtype, "float32", "reference must be float32");
    assert!(
        reference.prompt_ids.len() >= 2,
        "need at least two positions for wrong-position discrimination"
    );
    assert_eq!(
        reference.positions.len(),
        reference.prompt_ids.len(),
        "position count"
    );

    let instance = load_model(&path, 0, &LoadOptions::default()).expect("load");
    let mut model = Model::new(instance).expect("model");

    let mut collector = Collector::default();
    let mut all_logits = Vec::with_capacity(reference.prompt_ids.len());
    for &id in &reference.prompt_ids {
        let logits = model
            .forward_token_with_trace(id, &mut collector)
            .expect("forward token");
        collector.finish_token();
        all_logits.push(logits);
    }

    let last_pos = reference.prompt_ids.len() - 1;
    let last_layers = &collector.layers[last_pos];
    let prev_layers = &collector.layers[last_pos - 1];
    assert_eq!(last_layers.len(), reference.layers.len(), "layer count");

    let mut worst_layer = 0.0f32;
    let mut worst_at = 0usize;
    let mut min_wrong_pos = f32::INFINITY;
    let mut min_skipped_layer = f32::INFINITY;
    for (layer, (got, want)) in last_layers.iter().zip(&reference.layers).enumerate() {
        let relative = rel_l2(got, want);
        let wrong_pos = rel_l2(&prev_layers[layer], want);
        let skipped = if layer > 0 {
            rel_l2(&last_layers[layer - 1], want)
        } else {
            rel_l2(&last_layers[1], want)
        };
        min_wrong_pos = min_wrong_pos.min(wrong_pos);
        min_skipped_layer = min_skipped_layer.min(skipped);
        println!(
            "layer {layer:2}: rel_l2 {relative:.3e} | wrong_pos {wrong_pos:.3e} | skipped_layer \
             {skipped:.3e}"
        );
        assert!(
            relative < LAYER_TOL,
            "layer {layer}: rel_l2 {relative:.3e} exceeds bound {LAYER_TOL:.3e}"
        );
        if relative > worst_layer {
            worst_layer = relative;
            worst_at = layer;
        }
    }
    assert!(
        min_wrong_pos > 10.0 * worst_layer.max(1e-6),
        "layer streams do not discriminate neighbouring position: {worst_layer:.3e} vs {min_wrong_pos:.3e}"
    );
    assert!(
        min_skipped_layer > 10.0 * worst_layer.max(1e-6),
        "layer streams do not discriminate skipped layer: {worst_layer:.3e} vs {min_skipped_layer:.3e}"
    );

    // Router top-8 check at the last position.
    let last_routers = &collector.routers[last_pos];
    assert_eq!(last_routers.len(), reference.routers.len(), "router count");
    let mut router_drift = ROUTER_DRIFT_FLOOR;
    for ((got_idx, got_w), want) in last_routers.iter().zip(&reference.routers) {
        for (&idx, &w) in got_idx.iter().zip(got_w) {
            if let Some(pos) = want.indices.iter().position(|&x| x == idx) {
                router_drift = router_drift.max((w - want.weights[pos]).abs());
            }
        }
    }
    let mut router_gated = 0usize;
    for (layer, ((got_idx, _), want)) in last_routers.iter().zip(&reference.routers).enumerate() {
        let got_set: BTreeSet<usize> = got_idx.iter().copied().collect();
        let want_set: BTreeSet<usize> = want.indices.iter().copied().collect();
        if want.gap > router_drift {
            assert_eq!(
                got_set, want_set,
                "layer {layer}: top-8 router set mismatch despite gap {:.3e} > drift {router_drift:.3e}",
                want.gap
            );
            router_gated += 1;
        }
    }
    println!(
        "routers: gated {router_gated}/{} layers (max weight drift {router_drift:.3e})",
        reference.routers.len()
    );
    assert!(
        router_gated >= reference.routers.len() / 2,
        "too few router layers exceeded drift {router_drift:.3e}"
    );

    // Per-position logit drift and next-token argmax check.
    let mut worst_logit_drift = 0.0f32;
    let mut min_wrong_logit_pos = f32::INFINITY;
    for (pos, (logits, want)) in all_logits.iter().zip(&reference.positions).enumerate() {
        let mut drift = 0.0f32;
        for (&idx, &want_val) in want.top_indices.iter().zip(&want.top_logits) {
            drift = drift.max((logits[idx as usize] - want_val).abs());
        }
        worst_logit_drift = worst_logit_drift.max(drift);
        if let Some(next_want) = reference.positions.get(pos + 1) {
            let mut wrong_drift = 0.0f32;
            for (&idx, &want_val) in next_want.top_indices.iter().zip(&next_want.top_logits) {
                wrong_drift = wrong_drift.max((logits[idx as usize] - want_val).abs());
            }
            min_wrong_logit_pos = min_wrong_logit_pos.min(wrong_drift);
        }
    }

    let mut gated = 0usize;
    let mut ungated = Vec::new();
    for (pos, (logits, want)) in all_logits.iter().zip(&reference.positions).enumerate() {
        let choice = argmax_i32(logits);
        if want.margin > worst_logit_drift {
            assert_eq!(
                choice, want.argmax,
                "pos {pos}: argmax {choice} != reference {} (margin {:.3e} > drift {worst_logit_drift:.3e})",
                want.argmax, want.margin
            );
            gated += 1;
        } else {
            ungated.push((pos, want.margin));
        }
    }
    println!(
        "logits: worst layer {worst_at} ({worst_layer:.3e}), gated {gated}/{} positions \
         (ungated {ungated:?}), worst top-16 drift {worst_logit_drift:.3e}, \
         wrong-pos min drift {min_wrong_logit_pos:.3e}",
        reference.positions.len()
    );
    assert!(
        gated >= reference.positions.len() / 2,
        "only {gated}/{} positions had margin wider than drift {worst_logit_drift:.3e}",
        reference.positions.len()
    );
    assert!(
        min_wrong_logit_pos > 10.0 * worst_logit_drift.max(1e-6),
        "logits do not discriminate neighbouring position: {worst_logit_drift:.3e} vs {min_wrong_logit_pos:.3e}"
    );
}
