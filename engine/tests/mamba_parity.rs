//! Full-sequence SSD versus the production token recurrence, including restart
//! and checkpoint replay across the prompt/decode boundary.

use std::path::PathBuf;

use mantle_engine::batch_decode::ContinuousBatcher;
use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadError, LoadOptions, load_model, load_model_with_config};
use mantle_engine::model::ModelFile;
use mantle_engine::runtime::{Instance, TraceSink};
use mantle_testkit::{argmax, max_abs_diff_checked};
use serde::Deserialize;
use serde_json::{Value, json};

const FALCON: &str = "falcon_h1";
const GRANITE: &str = "granitemoehybrid";
const TOL: f32 = 1e-5;

#[derive(Deserialize)]
struct Reference {
    tokens: Vec<i32>,
    hidden: Vec<Vec<Vec<f32>>>,
    logits: Vec<Vec<f32>>,
    variant_logits: Vec<Vec<f32>>,
}

fn fixture(arch: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle/mamba")
        .join(format!("{arch}.mcf"))
}

fn modified(arch: &str, updates: Value) -> Result<Instance, LoadError> {
    let file = mcf::File::map(fixture(arch))?;
    let section = file.section(mcf::SectionType::HF_CONFIG_JSON).unwrap();
    let mut cfg: Value = serde_json::from_slice(file.section_data(section)?).unwrap();
    cfg.as_object_mut()
        .unwrap()
        .extend(updates.as_object().unwrap().clone());
    load_model_with_config(
        &ModelFile::from_mcf(&file)?,
        &serde_json::to_vec(&cfg).unwrap(),
        64,
        &LoadOptions::default(),
    )
}

#[derive(Default)]
struct Trace(Vec<Vec<f32>>);

impl TraceSink for Trace {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        if layer >= 0 {
            self.0.push(values.to_vec());
        }
    }
}

fn parity(arch: &str, variant: Value) {
    let path = fixture(arch);
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path.with_extension("json")).unwrap()).unwrap();
    let ids = &reference.tokens;
    let instance = load_model(&path, 64, &LoadOptions::default()).unwrap();
    let mut model = Model::new(instance).unwrap();
    assert!(!model.can_batch(ids.len()));
    assert!(!ContinuousBatcher::supports(&model));
    assert!(model.needs_checkpoint());
    let mut other = Model::new(modified(arch, variant).unwrap()).unwrap();
    let mut worst_hidden = 0.0f32;
    let mut worst = 0.0f32;
    let mut wrong = 0.0f32;
    let mut greedy = 0;
    let mut rows = Vec::new();
    for (t, &id) in ids.iter().enumerate() {
        let mut trace = Trace::default();
        let row = model.forward_token_with_trace(id, &mut trace).unwrap();
        assert_eq!(trace.0.len(), reference.hidden.len());
        for (actual, layer) in trace.0.iter().zip(&reference.hidden) {
            worst_hidden = worst_hidden.max(max_abs_diff_checked(actual, &layer[t], "residual"));
        }
        worst = worst.max(max_abs_diff_checked(&row, &reference.logits[t], "logits"));
        greedy += usize::from(argmax(&row) == argmax(&reference.logits[t]));
        let alternate = other.forward_token(id).unwrap();
        worst = worst.max(max_abs_diff_checked(
            &alternate,
            &reference.variant_logits[t],
            "variant",
        ));
        wrong = wrong.max(max_abs_diff_checked(
            &alternate,
            &reference.logits[t],
            "wrong form",
        ));
        rows.push(row);
    }
    eprintln!(
        "{arch}: hidden={worst_hidden:.3e}, logits={worst:.3e}, greedy={greedy}/{}, wrong form={wrong:.3e}",
        ids.len()
    );
    assert!(worst_hidden < TOL && worst < TOL && wrong > 100.0 * TOL);
    assert_eq!(greedy, ids.len());

    model.reset();
    let prompt = 4;
    assert_eq!(model.prefill(&ids[..prompt]).unwrap(), rows[prompt - 1]);
    model.checkpoint();
    for t in prompt..ids.len() {
        assert_eq!(model.forward_token(ids[t]).unwrap(), rows[t]);
    }
    assert!(!model.rewind(prompt + 1));
    assert!(model.rewind(prompt));
    assert_eq!(
        model.forward_block(&ids[prompt..]).unwrap().unwrap(),
        rows[prompt..]
    );
    model.commit_block(1).unwrap();
    assert_eq!(
        model.prefill(&ids[prompt + 1..]).unwrap(),
        rows[ids.len() - 1]
    );
    model.reset();
    assert!(!model.rewind(prompt));
    assert_eq!(model.prefill(ids).unwrap(), rows[ids.len() - 1]);
}

#[test]
fn falcon_parallel_grouped_norm_and_gate_only() {
    parity(FALCON, json!({"mamba_rms_norm": false}));
}

#[test]
fn granite_alternating_routed_plus_shared_and_shared_only() {
    parity(GRANITE, json!({"num_local_experts": 0}));
}

#[test]
fn inconsistent_mixer_configs_fail_closed() {
    for (arch, updates, expected) in [
        (
            GRANITE,
            json!({"layer_types": ["mamba", "attention"]}),
            "layer_types",
        ),
        (
            GRANITE,
            json!({"layer_types": ["mamba", "conv", "mamba"]}),
            "conv",
        ),
        (
            GRANITE,
            json!({"layer_types": ["attention", "mamba", "mamba"]}),
            "self_attn",
        ),
        (
            GRANITE,
            json!({"shared_intermediate_size": 4}),
            "shared_mlp",
        ),
        (FALCON, json!({"mamba_proj_bias": true}), "biased"),
        (FALCON, json!({"mamba_d_conv": 1}), "mamba_d_conv"),
        (
            FALCON,
            json!({"ssm_multipliers": [1, 2]}),
            "ssm_multipliers",
        ),
    ] {
        let error = modified(arch, updates)
            .err()
            .expect("must reject")
            .to_string();
        assert!(error.contains(expected), "wanted {expected}: {error}");
    }
}
