//! End-to-end oracle parity, discrimination, checkpoint/rewind, KV dtype, and
//! activation-capture tests for Dory 2.0 (`dory2`) through the shared
//! `Model` / `Runner` path.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantle_engine::forward::{ForwardConfig, Model};
use mantle_engine::generate::Model as GenerateModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;
use mantle_engine::runtime::{LoopKvMode, TraceSink};

fn tiny_mcf_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/dory2/tiny-model/tiny.mcf")
}

fn tiny_oracle_json() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/dory2/tiny.json");
    let raw = std::fs::read_to_string(&path).expect("read oracle/dory2/tiny.json");
    serde_json::from_str(&raw).expect("parse oracle/dory2/tiny.json")
}

fn as_f32_vec(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .expect("json array")
        .iter()
        .map(|x| x.as_f64().expect("json float") as f32)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn parse_kv_mode(raw: &str) -> LoopKvMode {
    match raw {
        "per_loop" => LoopKvMode::PerLoop,
        "last_loop" => LoopKvMode::LastLoop,
        other => panic!("unexpected kv mode {other:?}"),
    }
}

fn load_dory2_model(passes: usize, kv_mode: LoopKvMode, opts: &LoadOptions) -> Model {
    let instance = load_model(tiny_mcf_path(), 64, opts).expect("load tiny.mcf");
    let config = ForwardConfig {
        loop_passes: Some(passes),
        loop_kv_mode: Some(kv_mode),
        ..ForwardConfig::from_instance(&instance)
    };
    Model::with_config(instance, config).expect("build Model")
}

#[derive(Default)]
struct StepTrace {
    mixer_outs: Vec<Vec<f32>>,
    step_outputs: Vec<Vec<f32>>,
}

impl TraceSink for StepTrace {
    fn attention_output(&mut self, _layer: usize, values: &[f32]) {
        self.mixer_outs.push(values.to_vec());
    }

    fn ffn_output(&mut self, _layer: usize, values: &[f32]) {
        self.mixer_outs.push(values.to_vec());
    }

    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if layer >= 0 {
            self.step_outputs.push(values.to_vec());
        }
    }
}

#[test]
fn tiny_oracle_all_runs_match_taps_and_logits() {
    let doc = tiny_oracle_json();
    let prompt: Vec<i32> = doc["input_ids"]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|x| x.as_i64().expect("tok") as i32)
        .collect();
    let runs = doc["runs"].as_array().expect("runs");
    assert_eq!(runs.len(), 5, "expected 5 oracle runs");

    let mut logits_by_key: BTreeMap<(usize, &str), Vec<Vec<f32>>> = BTreeMap::new();

    for run in runs {
        let k = run["num_loops"].as_u64().expect("num_loops") as usize;
        let mode_str = run["recurrent_kv_cache_mode"]
            .as_str()
            .expect("recurrent_kv_cache_mode");
        let kv_mode = parse_kv_mode(mode_str);
        let mut model = load_dory2_model(k, kv_mode, &LoadOptions::default());
        assert_eq!(model.loop_passes(), k);
        assert_eq!(model.loop_kv_mode(), Some(kv_mode));

        let want_steps = run["steps"].as_array().expect("steps");
        let want_logits = run["logits"].as_array().expect("logits");

        let mut max_step_diff = 0.0f32;
        let mut max_logit_diff = 0.0f32;
        let mut got_logits_seq = Vec::with_capacity(prompt.len());

        for (pos, &tok) in prompt.iter().enumerate() {
            let mut trace = StepTrace::default();
            let logits = model
                .forward_token_with_trace(tok, &mut trace)
                .expect("forward_token_with_trace");

            assert_eq!(trace.mixer_outs.len(), want_steps.len());
            assert_eq!(trace.step_outputs.len(), want_steps.len());
            for (s, want_step) in want_steps.iter().enumerate() {
                let d_mix = max_abs_diff(
                    &trace.mixer_outs[s],
                    &as_f32_vec(&want_step["mixer_out"][pos]),
                );
                let d_out = max_abs_diff(
                    &trace.step_outputs[s],
                    &as_f32_vec(&want_step["output"][pos]),
                );
                let step_max = d_mix.max(d_out);
                max_step_diff = max_step_diff.max(step_max);
                assert!(
                    step_max < 2e-5,
                    "k={k} {mode_str} pos={pos} step={s} ({:?}) diffs: mix={d_mix:.3e} out={d_out:.3e}",
                    want_step["layer_type"]
                );
            }

            let d_log = max_abs_diff(&logits, &as_f32_vec(&want_logits[pos]));
            max_logit_diff = max_logit_diff.max(d_log);
            assert!(
                d_log < 2e-5,
                "k={k} {mode_str} pos={pos} logits diff={d_log:.3e}"
            );
            got_logits_seq.push(logits);
        }
        println!(
            "dory2 tiny oracle k={k} {mode_str:9}: max_step_diff={max_step_diff:.3e}, max_logit_diff={max_logit_diff:.3e}"
        );
        logits_by_key.insert((k, mode_str), got_logits_seq);
    }

    // Discrimination checks: wrong loop count, wrong KV mode, and wrong token
    // position must diverge by orders of magnitude above the parity tolerance.
    let seq_max_diff = |a: &[Vec<f32>], b: &[Vec<f32>]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| max_abs_diff(x, y))
            .fold(0.0f32, f32::max)
    };
    let d_k1_k2 = seq_max_diff(
        &logits_by_key[&(1, "per_loop")],
        &logits_by_key[&(2, "per_loop")],
    );
    let d_k2_k3 = seq_max_diff(
        &logits_by_key[&(2, "per_loop")],
        &logits_by_key[&(3, "per_loop")],
    );
    let d_k2_mode = seq_max_diff(
        &logits_by_key[&(2, "per_loop")],
        &logits_by_key[&(2, "last_loop")],
    );
    let d_k3_mode = seq_max_diff(
        &logits_by_key[&(3, "per_loop")],
        &logits_by_key[&(3, "last_loop")],
    );
    let d_pos = max_abs_diff(
        &logits_by_key[&(2, "per_loop")][3],
        &logits_by_key[&(2, "per_loop")][7],
    );
    println!(
        "dory2 discrimination: k1_vs_k2={d_k1_k2:.4} k2_vs_k3={d_k2_k3:.4} k2_mode={d_k2_mode:.4} k3_mode={d_k3_mode:.4} pos3_vs_7={d_pos:.4}"
    );
    assert!(
        d_k1_k2 > 0.05,
        "k=1 vs k=2 discrimination too weak: {d_k1_k2}"
    );
    assert!(
        d_k2_k3 > 0.04,
        "k=2 vs k=3 discrimination too weak: {d_k2_k3}"
    );
    assert!(
        d_k2_mode > 0.01,
        "k=2 per_loop vs last_loop discrimination too weak: {d_k2_mode}"
    );
    assert!(
        d_k3_mode > 0.01,
        "k=3 per_loop vs last_loop discrimination too weak: {d_k3_mode}"
    );
    assert!(
        d_pos > 0.1,
        "wrong-position discrimination too weak: {d_pos}"
    );
}

#[test]
fn prefill_reset_checkpoint_rewind_and_runner_match_token_by_token() {
    let doc = tiny_oracle_json();
    let prompt: Vec<i32> = doc["input_ids"]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|x| x.as_i64().expect("tok") as i32)
        .collect();

    for (k, mode) in [(2, LoopKvMode::PerLoop), (3, LoopKvMode::LastLoop)] {
        let mut tok_model = load_dory2_model(k, mode, &LoadOptions::default());
        let mut expected = Vec::new();
        for &id in &prompt {
            expected.push(tok_model.forward_token(id).expect("tok"));
        }

        // Prefill must match the last token bit-for-bit.
        let mut pf_model = load_dory2_model(k, mode, &LoadOptions::default());
        let got_prefill = pf_model.prefill(&prompt).expect("prefill");
        assert_eq!(got_prefill, *expected.last().unwrap());

        // Checkpoint at pos=4, advance with wrong tokens, rewind to pos=4,
        // then replay the real tail and verify bit-identical logits.
        pf_model.reset();
        let _ = pf_model.prefill(&prompt[..4]).expect("prefix");
        pf_model.checkpoint();
        let _ = pf_model.forward_token(1).expect("diverge 1");
        let _ = pf_model.forward_token(2).expect("diverge 2");
        assert!(pf_model.rewind(4));
        assert_eq!(pf_model.position(), 4);
        for (offset, &id) in prompt[4..].iter().enumerate() {
            let got = pf_model.forward_token(id).expect("replay");
            assert_eq!(
                got,
                expected[4 + offset],
                "k={k} mode={mode:?} rewind mismatch at pos {}",
                4 + offset
            );
        }
    }

    // Runner::load defaults to config's default_loops (3) and matches k=3 per_loop.
    let inst = load_model(tiny_mcf_path(), 64, &LoadOptions::default()).expect("load tiny");
    let mut runner = Runner::load(inst).expect("Runner::load");
    assert!(!runner.supports_specache());
    assert!(!runner.supports_lookup());
    let got = GenerateModel::prefill(&mut runner, &prompt).expect("runner prefill");
    let want_k3 = doc["runs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["num_loops"] == 3 && r["recurrent_kv_cache_mode"] == "per_loop")
        .expect("k=3 per_loop run");
    let want_last = as_f32_vec(&want_k3["logits"][prompt.len() - 1]);
    let diff = max_abs_diff(&got, &want_last);
    assert!(diff < 2e-5, "Runner::load default k=3 diff {diff:.3e}");
}

#[test]
fn taps_capture_all_quantizable_dory2_weights() {
    let mut inst = load_model(tiny_mcf_path(), 64, &LoadOptions::default()).expect("load tiny");
    let wanted: Vec<String> = inst
        .weight_slots()
        .iter()
        .map(|s| s.weight.name().to_string())
        .filter(|name| name != "model.embed_tokens.weight")
        .collect();
    let mut runner = Runner::load(inst).expect("Runner::load");
    let session = mantle_engine::taps::begin_with_moments(&wanted, 8);
    let _ = GenerateModel::prefill(&mut runner, &[3, 7, 12, 19, 25]).expect("prefill");
    let captured = session.finish();
    for name in &wanted {
        let tensor = captured
            .get(name)
            .unwrap_or_else(|| panic!("missing captured activations for {name}"));
        assert!(tensor.rows > 0, "{name} captured 0 rows");
        assert!(
            captured.moments(name).is_some(),
            "missing captured Hessian moment for {name}"
        );
    }
}

#[test]
fn edge_cases_and_kv_dtypes_and_validation() {
    // Invalid loop counts rejected.
    let inst0 = load_model(tiny_mcf_path(), 64, &LoadOptions::default()).expect("load");
    assert!(Runner::load_with_passes(inst0, 0).is_err());
    let inst5 = load_model(tiny_mcf_path(), 64, &LoadOptions::default()).expect("load");
    assert!(Runner::load_with_passes(inst5, 5).is_err());

    // F16 and Q8 KV caches work and stay close to F32 on the tiny oracle.
    let prompt = [3i32, 7, 12, 19, 25, 31, 42, 55];
    let f32_logits = load_dory2_model(2, LoopKvMode::PerLoop, &LoadOptions::default())
        .prefill(&prompt)
        .unwrap();
    for cache_type in [KvDtype::F16, KvDtype::Q8] {
        let opts = LoadOptions {
            cache_type,
            ..LoadOptions::default()
        };
        let mut model = load_dory2_model(2, LoopKvMode::PerLoop, &opts);
        let got = model.prefill(&prompt).expect("prefill");
        let diff = max_abs_diff(&got, &f32_logits);
        assert!(
            diff < 5e-3,
            "cache_type={cache_type:?} diverged too far from F32: {diff:.3e}"
        );
        assert!(model.kv_cache_bytes(32).unwrap() > 0);
    }

    // PerLoop KV cache bytes exceed LastLoop for k > 1.
    let per_bytes = load_dory2_model(3, LoopKvMode::PerLoop, &LoadOptions::default())
        .kv_cache_bytes(64)
        .unwrap();
    let last_bytes = load_dory2_model(3, LoopKvMode::LastLoop, &LoadOptions::default())
        .kv_cache_bytes(64)
        .unwrap();
    assert!(
        per_bytes > last_bytes,
        "per_loop ({per_bytes}) must hold more KV cache than last_loop ({last_bytes})"
    );

    // `input_mixing = false` and `adapter_rank = 0` paths run cleanly and
    // produce measurably different logits from the enabled config.
    let mut inst_no_mix = load_model(tiny_mcf_path(), 64, &LoadOptions::default()).expect("load");
    inst_no_mix
        .config
        .latent_loop
        .as_mut()
        .unwrap()
        .input_mixing = false;
    inst_no_mix.latent_loop.as_mut().unwrap().seam.input_mix = None;
    let cfg_no_mix = ForwardConfig {
        loop_passes: Some(2),
        ..ForwardConfig::from_instance(&inst_no_mix)
    };
    let logits_no_mix = Model::with_config(inst_no_mix, cfg_no_mix)
        .unwrap()
        .prefill(&prompt)
        .unwrap();
    let d_mix = max_abs_diff(&logits_no_mix, &f32_logits);
    assert!(
        d_mix > 0.005,
        "disabling input_mixing must visibly change logits, got {d_mix:.4}"
    );

    let mut inst_no_adapter =
        load_model(tiny_mcf_path(), 64, &LoadOptions::default()).expect("load");
    inst_no_adapter
        .config
        .latent_loop
        .as_mut()
        .unwrap()
        .adapter_rank = 0;
    for layer in &mut inst_no_adapter.layers {
        if let Some(lc) = layer.loop_conditioning.as_mut() {
            lc.rank = 0;
        }
    }
    let cfg_no_adapter = ForwardConfig {
        loop_passes: Some(2),
        ..ForwardConfig::from_instance(&inst_no_adapter)
    };
    let logits_no_adapter = Model::with_config(inst_no_adapter, cfg_no_adapter)
        .unwrap()
        .prefill(&prompt)
        .unwrap();
    let d_adapter = max_abs_diff(&logits_no_adapter, &f32_logits);
    assert!(
        d_adapter > 0.005,
        "disabling loop adapter must visibly change logits, got {d_adapter:.4}"
    );
}
