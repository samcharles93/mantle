//! nq4 routed experts from `mantle quantize` through the shared loader and
//! decoder.
//!
//! The tiny Qwen4 container's stacked `gate_up_proj` tensors (`[8, 32, 64]`)
//! are quantised to nq4-32 and everything else is kept; the `down_proj`
//! stacks are 16 columns wide, under nq4's 32. The loader must take the
//! rank-3 nq4 payloads as quantised stacks, and the 24-token run must stay
//! close to the float32 reference while visibly differing from it.

use std::path::{Path, PathBuf};
use std::process::Command;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{MoEExperts, StackedMat};

/// 4-bit gate/up projections on random weights; measured 1.6e-4 against
/// logits up to 0.19.
const BOUND: f32 = 1e-3;

fn oracle(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle/qwen4_moe")
        .join(name)
}

fn quantize(input: &Path, output: &Path, assignments: &Path) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantle"));
    command
        .args(["quantize", "--method", "keep", "--input"])
        .arg(input)
        .arg("--output")
        .arg(output)
        .arg("--assignments")
        .arg(assignments);
    // `just` loads `.env`; nothing here may depend on it.
    for (key, _) in std::env::vars() {
        if key.starts_with("MANTLE_") {
            command.env_remove(key);
        }
    }
    let result = command.output().expect("run mantle");
    assert!(
        result.status.success(),
        "mantle quantize failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}

/// Largest logit error over the prompt.
fn logit_error(path: &Path, ids: &[i32], want: &[f32]) -> (usize, f32) {
    let instance = load_model(path, 0, &LoadOptions::default()).expect("load");
    let quantised = instance
        .layers
        .iter()
        .filter(
            |layer| match layer.moe.as_ref().map(|block| &block.experts) {
                Some(MoEExperts::Stacked(stacked)) => {
                    matches!(stacked.gate_up, StackedMat::Quant(_))
                }
                _ => false,
            },
        )
        .count();
    let vocab = instance.config.vocab_size;
    let mut model = Model::new(instance).expect("model");
    let mut worst = 0.0f32;
    for (pos, &id) in ids.iter().enumerate() {
        let logits = model.forward_token(id).expect("forward");
        for (got, want) in logits.iter().zip(&want[pos * vocab..(pos + 1) * vocab]) {
            worst = worst.max((got - want).abs());
        }
    }
    (quantised, worst)
}

#[test]
fn nq4_stacked_experts_load_and_run() {
    let fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(oracle("tiny.json")).expect("tiny.json"))
            .expect("json");
    let ids: Vec<i32> = fixture["input_ids"]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|v| v.as_i64().expect("id") as i32)
        .collect();
    let want: Vec<f32> = fixture["logits"]
        .as_array()
        .expect("logits")
        .iter()
        .map(|v| v.as_f64().expect("logit") as f32)
        .collect();
    let layers = fixture["config"]["num_hidden_layers"]
        .as_u64()
        .expect("num_hidden_layers") as usize;

    let dir = std::env::temp_dir().join(format!("mantle-qwen4-nq4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let tensors: serde_json::Map<String, serde_json::Value> = (0..layers)
        .map(|layer| {
            (
                format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
                "nq4-32".into(),
            )
        })
        .collect();
    let assignments = dir.join("assignments.json");
    std::fs::write(
        &assignments,
        serde_json::json!({"default": "keep", "tensors": tensors}).to_string(),
    )
    .expect("assignments");
    let quantised_path = dir.join("tiny-nq4.mcf");
    quantize(
        &oracle("tiny-model/tiny.mcf"),
        &quantised_path,
        &assignments,
    );

    let (float_stacks, float_error) = logit_error(&oracle("tiny-model/tiny.mcf"), &ids, &want);
    let (nq4_stacks, nq4_error) = logit_error(&quantised_path, &ids, &want);
    eprintln!("logit error: float32 {float_error:.3e}, nq4-32 gate/up {nq4_error:.3e}");
    assert_eq!((float_stacks, nq4_stacks), (0, layers));
    assert!(
        nq4_error <= BOUND,
        "nq4 experts {nq4_error:.3e} past {BOUND:.0e}"
    );
    // The quantised run is not the float one under another name.
    assert!(nq4_error > 100.0 * float_error.max(1e-8));
    std::fs::remove_dir_all(&dir).ok();
}
