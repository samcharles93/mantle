//! Tiny-model parity, discrimination, checkpoint/rewind, and self-speculative
//! diffusion gates for ZAYA (`model_type: "zaya"` / `ZAYA1.5-8B-Diffusion`).
//!
//! Reference: `oracle/zaya/tiny.json`, produced by `oracle/zaya/gen_tiny.py`
//! from Hugging Face `ZayaForCausalLM` in float32 on CPU.

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::TraceSink;
use mantle_engine::zaya_diffusion::{ZayaDiffusion, ZayaDiffusionMode};
use mantle_testkit::argmax_i32;
use serde::Deserialize;

#[derive(Deserialize)]
struct TinyFixture {
    prompt_ids: Vec<i32>,
    greedy: Vec<i32>,
    skip_hits: usize,
    logits: Vec<Vec<f32>>,
    layers: Vec<Vec<Vec<f32>>>,
    canvas_hidden: Vec<Vec<f32>>,
    canvas_draft_tokens: Vec<i32>,
    canvas_draft_logits_row1: Vec<f32>,
}

fn oracle_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/zaya")
}

fn load_fixture() -> TinyFixture {
    let raw = std::fs::read(oracle_dir().join("tiny.json")).expect("read oracle/zaya/tiny.json");
    serde_json::from_slice(&raw).expect("parse oracle/zaya/tiny.json")
}

fn tiny_mcf() -> PathBuf {
    oracle_dir().join("tiny-model/tiny.mcf")
}

struct LayerCapture {
    hidden: Vec<Vec<f32>>,
}

impl TraceSink for LayerCapture {
    fn hidden_state(&mut self, layer: i32, x: &[f32]) {
        if layer >= 0 {
            let idx = layer as usize;
            if self.hidden.len() <= idx {
                self.hidden.resize(idx + 1, Vec::new());
            }
            self.hidden[idx] = x.to_vec();
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn zaya_tiny_ar_matches_hf_reference_and_discriminates() {
    let fixture = load_fixture();
    assert!(
        fixture.skip_hits >= 1,
        "fixture must cover the skip-expert branch"
    );

    let instance = load_model(tiny_mcf(), 64, &LoadOptions::default()).expect("load tiny zaya");
    assert_eq!(instance.config.arch, "zaya");
    assert_eq!(
        instance.config.layer_types,
        vec!["full_attention", "sliding_attention", "full_attention"]
    );
    let mut model = Model::new(instance).expect("build model");

    let mut worst_layer = 0.0f32;
    let mut worst_logits = 0.0f32;
    let mut last_logits = Vec::new();
    for (pos, &tok) in fixture.prompt_ids.iter().enumerate() {
        let mut cap = LayerCapture { hidden: Vec::new() };
        let logits = model
            .forward_token_with_trace(tok, &mut cap)
            .expect("forward_token_with_trace");
        assert_eq!(cap.hidden.len(), fixture.layers.len());
        for (l, got) in cap.hidden.iter().enumerate() {
            let diff = max_abs_diff(got, &fixture.layers[l][pos]);
            worst_layer = worst_layer.max(diff);
        }
        let logit_diff = max_abs_diff(&logits, &fixture.logits[pos]);
        worst_logits = worst_logits.max(logit_diff);
        last_logits = logits;
    }
    println!("zaya tiny AR: worst_layer={worst_layer:.3e}, worst_logits={worst_logits:.3e}");
    assert!(
        worst_layer < 1e-5,
        "per-layer hidden diff {worst_layer:.3e} >= 1e-5"
    );
    assert!(
        worst_logits < 1e-5,
        "logits diff {worst_logits:.3e} >= 1e-5"
    );

    // Greedy continuation matches HF reference token-for-token.
    let mut greedy = Vec::with_capacity(fixture.greedy.len());
    let mut next = argmax_i32(&last_logits);
    greedy.push(next);
    for _ in 1..fixture.greedy.len() {
        let logits = model.forward_token(next).expect("greedy step");
        next = argmax_i32(&logits);
        greedy.push(next);
    }
    assert_eq!(greedy, fixture.greedy);

    // Discrimination checks: breaking each ZAYA-specific mechanism must move
    // the final logits far past the 1e-5 gate.
    let run_final_logits = |mutate: &dyn Fn(&mut mantle_engine::runtime::Instance)| -> f32 {
        let mut inst = load_model(tiny_mcf(), 64, &LoadOptions::default()).expect("reload");
        mutate(&mut inst);
        let mut m = Model::new(inst).expect("build mutated");
        let mut out = Vec::new();
        for &tok in &fixture.prompt_ids {
            out = m.forward_token(tok).expect("mutated forward");
        }
        max_abs_diff(&out, fixture.logits.last().unwrap())
    };

    let err_no_temp = run_final_logits(&|inst| {
        inst.layers[0]
            .cca
            .as_mut()
            .unwrap()
            .qk_norm_temp
            .values
            .fill(1.0);
    });
    let err_no_eda = run_final_logits(&|inst| {
        inst.layers[1]
            .zaya_moe
            .as_mut()
            .unwrap()
            .router
            .states_scale
            .as_mut()
            .unwrap()
            .values
            .fill(0.0);
    });
    let err_no_bias = run_final_logits(&|inst| {
        inst.layers[1]
            .zaya_moe
            .as_mut()
            .unwrap()
            .router
            .balancing_biases
            .values
            .fill(0.0);
    });
    let err_no_res_scale = run_final_logits(&|inst| {
        let rs = inst.layers[0].post_attn_residual_scale.as_mut().unwrap();
        rs.hidden.scale.values.fill(1.0);
        rs.hidden.bias.values.fill(0.0);
        rs.residual.scale.values.fill(1.0);
        rs.residual.bias.values.fill(0.0);
    });
    println!(
        "discrimination: no_temp={err_no_temp:.3e}, no_eda={err_no_eda:.3e}, \
         no_bias={err_no_bias:.3e}, no_res_scale={err_no_res_scale:.3e}"
    );
    assert!(err_no_temp > 1e-3, "qk_norm.temp not discriminated");
    assert!(
        err_no_eda > 1e-3,
        "EDA router_states_scale not discriminated"
    );
    assert!(err_no_bias > 1e-3, "balancing_biases not discriminated");
    assert!(
        err_no_res_scale > 1e-2,
        "residual scaling not discriminated"
    );
}

#[test]
fn zaya_checkpoint_and_rewind_restores_cca_history() {
    let fixture = load_fixture();
    let instance = load_model(tiny_mcf(), 64, &LoadOptions::default()).expect("load");
    let mut model = Model::new(instance).expect("model");
    assert!(
        model.needs_checkpoint(),
        "CCA layers carry recurrent conv/delayed-V state"
    );

    let split = 4;
    for &tok in &fixture.prompt_ids[..split] {
        model.forward_token(tok).expect("prefix");
    }
    model.checkpoint();

    let mut first_pass = Vec::new();
    for &tok in &fixture.prompt_ids[split..] {
        first_pass.push(model.forward_token(tok).expect("pass 1"));
    }

    assert_eq!(model.rewind_to(split), Some(split));
    for (i, &tok) in fixture.prompt_ids[split..].iter().enumerate() {
        let second = model.forward_token(tok).expect("pass 2");
        let diff = max_abs_diff(&second, &first_pass[i]);
        assert_eq!(
            diff,
            0.0,
            "rewound position {} diverged by {diff:.3e}",
            split + i
        );
    }
}

#[test]
fn zaya_diffusion_canvas_markov_and_lossless_greedy_match_reference() {
    let fixture = load_fixture();
    let mut zaya =
        ZayaDiffusion::load(tiny_mcf(), 64, ZayaDiffusionMode::SingleForward).expect("load zaya");

    // Prefill prompt and check bidirectional canvas hidden states against PyTorch.
    for &tok in &fixture.prompt_ids {
        zaya.model.forward_token(tok).expect("prefill");
    }
    let pos_before = zaya.model.position();
    let canvas = zaya
        .forward_canvas(fixture.canvas_hidden.len())
        .expect("forward_canvas");
    assert_eq!(
        zaya.model.position(),
        pos_before,
        "canvas pass must not advance committed position"
    );
    let mut worst_canvas = 0.0f32;
    for (r, (got, want)) in canvas.iter().zip(&fixture.canvas_hidden).enumerate() {
        let diff = max_abs_diff(got, want);
        worst_canvas = worst_canvas.max(diff);
        assert!(diff < 1e-5, "canvas row {r} diff {diff:.3e} >= 1e-5");
    }

    // Verify Markov-biased draft logits & greedy draft proposal match reference.
    let mut row1_logits = vec![0.0f32; zaya.heads.vocab];
    let mut w1_row = vec![0.0f32; zaya.heads.rank];
    let mut w2_row = vec![0.0f32; zaya.heads.vocab];
    let mut q16 = vec![0i16; 64];
    let mut scales = vec![0.0f32; 2];
    zaya.heads
        .draft_logits(&canvas[1], &mut row1_logits, &mut q16, &mut scales)
        .expect("draft_logits");
    let base_diff = max_abs_diff(&row1_logits, &fixture.canvas_draft_logits_row1);
    zaya.heads
        .add_markov_bias(
            &mut row1_logits,
            fixture.greedy[0],
            &mut w1_row,
            &mut w2_row,
        )
        .expect("add_markov_bias");
    let markov_diff = max_abs_diff(&row1_logits, &fixture.canvas_draft_logits_row1);
    println!(
        "zaya canvas: worst_hidden={worst_canvas:.3e}, markov_diff={markov_diff:.3e}, \
         without_markov={base_diff:.3e}"
    );
    assert!(
        markov_diff < 1e-5,
        "Markov draft logits diff {markov_diff:.3e}"
    );
    assert!(
        base_diff > 1e-2,
        "Markov bias discrimination failed: diff without bias was only {base_diff:.3e}"
    );

    let drafts = zaya
        .heads
        .propose_greedy(
            &canvas,
            1,
            fixture.greedy[0],
            fixture.canvas_draft_tokens.len(),
            &mut q16,
            &mut scales,
        )
        .expect("propose_greedy");
    assert_eq!(drafts, fixture.canvas_draft_tokens);

    // Continuing AR after `forward_canvas` must still produce the exact next
    // greedy token (proving committed KV and CCA state were untouched).
    let next_logits = zaya
        .model
        .forward_token(fixture.greedy[0])
        .expect("post-canvas AR");
    assert_eq!(argmax_i32(&next_logits), fixture.greedy[1]);

    // Both SingleForward and DoubleForward lossless greedy decoding must match
    // the AR reference sequence identically.
    for mode in [
        ZayaDiffusionMode::SingleForward,
        ZayaDiffusionMode::DoubleForward,
    ] {
        let (tokens, stats) = zaya
            .generate_greedy(&fixture.prompt_ids, fixture.greedy.len(), &[], mode)
            .expect("generate_greedy");
        println!(
            "zaya {mode:?}: tokens={tokens:?}, passes={}, committed={}, proposed={}, accepted={}",
            stats.passes, stats.tokens_committed, stats.drafts_proposed, stats.drafts_accepted
        );
        assert_eq!(tokens, fixture.greedy, "{mode:?} diverged from AR greedy");
        assert_eq!(stats.tokens_committed, fixture.greedy.len());
    }
}
