//! Real-checkpoint parity gate for Agnes-3.1-Flash (`agnes_moe`).
//!
//! Compares `Agnes-3.1-Flash.mcf` (or `MANTLE_AGNES_MCF`) in `MANTLE_MCF_DIR`
//! against `Agnes-3.1-Flash.real_greedy.json` generated in float32 by
//! `oracle/agnes_moe/real_parity.py`. Skips cleanly when either file is absent.

#![cfg(feature = "full-parity")]

use std::collections::BTreeSet;
use std::path::PathBuf;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::TraceSink;
use mantle_testkit::{argmax_i32, model_dir};
use serde::Deserialize;

const MODEL_NAME: &str = "Agnes-3.1-Flash.mcf";
const REF_NAME: &str = "Agnes-3.1-Flash.real_greedy.json";
const MAX_LAYER_REL_L2: f32 = 5e-5;
const MAX_LOGIT_ERR: f32 = 1e-3;

#[derive(Deserialize)]
struct StepLogits {
    argmax: i32,
    top_indices: Vec<i32>,
    top_logits: Vec<f32>,
    margin: f32,
}

#[derive(Deserialize)]
struct LayerRouter {
    indices: Vec<usize>,
    weights: Vec<f32>,
    gap: f32,
}

#[derive(Deserialize)]
struct AgnesReference {
    dtype: String,
    prompt_ids: Vec<i32>,
    layers: Vec<Vec<f32>>,
    routers: Vec<LayerRouter>,
    positions: Vec<StepLogits>,
}

#[derive(Default)]
struct LastTokenSink {
    layers: Vec<Vec<f32>>,
    routers: Vec<(Vec<usize>, Vec<f32>)>,
}

impl TraceSink for LastTokenSink {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if layer >= 0 {
            self.layers.push(values.to_vec());
        }
    }

    fn router_selection(&mut self, _layer: usize, indices: &[usize], weights: &[f32]) {
        self.routers.push((indices.to_vec(), weights.to_vec()));
    }
}

fn rel_l2_err(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt();
    let den: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    if den > 0.0 { num / den } else { num }
}

#[test]
fn agnes_published_mcf_matches_float32_reference() {
    let mcf_path = std::env::var_os("MANTLE_AGNES_MCF")
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir().join(MODEL_NAME));
    let ref_path = model_dir().join(REF_NAME);
    if !mcf_path.exists() || !ref_path.exists() {
        mantle_testkit::skip!(
            "skip: need {} and {} (run oracle/agnes_moe/real_parity.py)",
            mcf_path.display(),
            ref_path.display()
        );
        return;
    }

    let reference: AgnesReference =
        serde_json::from_slice(&std::fs::read(&ref_path).expect("read reference"))
            .expect("parse reference");
    assert_eq!(reference.dtype, "float32");

    let instance = load_model(
        &mcf_path,
        reference.prompt_ids.len() + 16,
        &LoadOptions::default(),
    )
    .expect("load Agnes-3.1-Flash MCF");
    assert_eq!(instance.config.arch, "agnes_moe");
    assert_eq!(instance.layers.len(), reference.layers.len());

    let mut model = Model::new(instance).expect("build model");
    let mut final_sink = LastTokenSink::default();
    let mut worst_logit = 0.0f32;
    let last_pos = reference.prompt_ids.len() - 1;

    for (pos, &tok) in reference.prompt_ids.iter().enumerate() {
        let logits = if pos == last_pos {
            model
                .forward_token_with_trace(tok, &mut final_sink)
                .expect("forward last")
        } else {
            model.forward_token(tok).expect("forward")
        };
        let want = &reference.positions[pos];
        let got_top = argmax_i32(&logits);
        if want.margin > MAX_LOGIT_ERR {
            assert_eq!(got_top, want.argmax, "pos {pos} greedy token mismatch");
        }
        for (&id, &want_val) in want.top_indices.iter().zip(&want.top_logits) {
            let err = (logits[id as usize] - want_val).abs();
            worst_logit = worst_logit.max(err);
            assert!(
                err <= MAX_LOGIT_ERR,
                "pos {pos} token {id} logit diff {err:.3e} > {MAX_LOGIT_ERR:.1e}"
            );
        }
    }

    let mut worst_layer = 0.0f32;
    for (idx, (got, want)) in final_sink.layers.iter().zip(&reference.layers).enumerate() {
        let err = rel_l2_err(got, want);
        worst_layer = worst_layer.max(err);
        assert!(
            err <= MAX_LAYER_REL_L2,
            "layer {idx} rel_l2 {err:.3e} > {MAX_LAYER_REL_L2:.1e}"
        );
    }

    let mut routers_checked = 0usize;
    let mut worst_router_w = 0.0f32;
    for (idx, ((got_ids, got_w), want)) in final_sink
        .routers
        .iter()
        .zip(&reference.routers)
        .enumerate()
    {
        if want.gap > 1e-5 {
            let got_set: BTreeSet<usize> = got_ids.iter().copied().collect();
            let want_set: BTreeSet<usize> = want.indices.iter().copied().collect();
            assert_eq!(got_set, want_set, "layer {idx} router top-k set mismatch");
            for (&id, &want_wt) in want.indices.iter().zip(&want.weights) {
                let pos = got_ids.iter().position(|&g| g == id).expect("expert id");
                let drift = (got_w[pos] - want_wt).abs();
                worst_router_w = worst_router_w.max(drift);
                assert!(
                    drift <= 1e-4,
                    "layer {idx} expert {id} router weight drift {drift:.3e}"
                );
            }
            routers_checked += 1;
        }
    }
    assert!(
        routers_checked > 0,
        "expected at least one gated router layer"
    );
    eprintln!(
        "agnes_moe real parity: worst_layer_rel_l2 {worst_layer:.3e}, \
         worst_top16_logit {worst_logit:.3e}, worst_router_weight {worst_router_w:.3e}, \
         routers_gated {routers_checked}/{}",
        reference.routers.len()
    );
}
