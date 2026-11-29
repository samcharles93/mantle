//! Rust self-baseline: the greedy tokens and logits hashes of the small model.
//!
//! This pins the forward pass against the last committed Rust run rather than
//! against Go. Same prompt, same greedy continuation, same `f32` bits on every
//! logits row. A change to floating-point order, a weight layout change or a
//! widened decode path moves a hash; a change that keeps the arithmetic moves
//! nothing. Comparison with Go lives behind `--features full-parity`.
//!
//! The baseline is [`BASELINE`], and regenerating it is a deliberate step:
//!
//! ```sh
//! cargo test -p mantle-engine --test self_baseline -- --ignored
//! ```
//!
//! Then read the diff: a hash change belongs in the same commit as the change
//! that caused it, with the numeric contract stated in `DECISIONS.md`.

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use serde::{Deserialize, Serialize};

/// The smallest model in the corpus: `k4`, so the quantized decode path is in
/// the loop, and 421 MB, so the default tier stays inside its time budget.
const MODEL: &str = "Qwen3-0.6B.k4.mcf";
const BASELINE: &str = "../testdata/greedy_qwen3-0.6b-k4.json";

/// Literal ids, so no tokenizer is involved in the baseline.
const PROMPT: [i32; 8] = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000];
const STEPS: usize = 8;

#[derive(Deserialize, Serialize)]
struct Baseline {
    model: String,
    kv_cache: String,
    prompt: Vec<i32>,
    /// Greedy continuation, one id per step.
    greedy: Vec<i32>,
    /// One entry per forwarded token: the prompt, then each greedy step.
    logits_fnv64: Vec<String>,
}

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string()),
    )
}

fn baseline_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(BASELINE)
}

fn argmax(values: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as i32
}

/// FNV-1a over the little-endian bytes of every logit's bits. Order-sensitive
/// and cheap, which is all a change detector needs.
fn logits_hash(values: &[f32]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

fn run() -> Baseline {
    let path = model_dir().join(MODEL);
    assert!(path.exists(), "{} not present", path.display());
    let instance = load_model(
        &path,
        0,
        &LoadOptions {
            build_quant_cache: true,
            cache_q8: false,
            cache_type: KvDtype::F32,
        },
    )
    .expect("load model");
    let mut model = Model::new(instance).expect("build forward model");

    let mut hashes = Vec::with_capacity(PROMPT.len() + STEPS);
    let mut logits = Vec::new();
    for &token in &PROMPT {
        logits = model.forward_token(token).expect("forward prompt token");
        hashes.push(logits_hash(&logits));
    }
    let mut greedy = Vec::with_capacity(STEPS);
    for _ in 0..STEPS {
        let token = argmax(&logits);
        greedy.push(token);
        logits = model.forward_token(token).expect("forward greedy step");
        hashes.push(logits_hash(&logits));
    }
    Baseline {
        model: MODEL.to_string(),
        kv_cache: "f32".to_string(),
        prompt: PROMPT.to_vec(),
        greedy,
        logits_fnv64: hashes,
    }
}

#[test]
fn greedy_tokens_and_logits_hashes_match_the_baseline() {
    let path = model_dir().join(MODEL);
    if !path.exists() {
        eprintln!(
            "skip: {} not present; set MANTLE_MCF_DIR to the model corpus",
            path.display()
        );
        return;
    }
    let file = baseline_path();
    let Ok(bytes) = std::fs::read(&file) else {
        eprintln!(
            "skip: {} absent; regenerate with cargo test -p mantle-engine --test self_baseline -- --ignored",
            file.display()
        );
        return;
    };
    let want: Baseline = serde_json::from_slice(&bytes).expect("parse baseline");

    let got = run();
    assert_eq!(got.prompt, want.prompt, "prompt ids");
    assert_eq!(got.greedy, want.greedy, "greedy continuation");

    let differing: Vec<usize> = got
        .logits_fnv64
        .iter()
        .zip(&want.logits_fnv64)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(row, _)| row)
        .collect();
    assert!(
        differing.is_empty(),
        "{} of {} logits rows changed (rows {:?}); the first is hash {} against {}",
        differing.len(),
        want.logits_fnv64.len(),
        &differing[..differing.len().min(8)],
        got.logits_fnv64[differing[0]],
        want.logits_fnv64[differing[0]],
    );
}

/// Rewrites the baseline. Never runs by default: `cargo test` skips ignored
/// tests, so landing a silent arithmetic change is not possible.
#[test]
#[ignore = "rewrites rust/testdata; run deliberately"]
fn regenerate_baseline() {
    let got = run();
    let mut text = serde_json::to_string_pretty(&got).expect("serialise baseline");
    text.push('\n');
    std::fs::write(baseline_path(), text).expect("write baseline");
    println!("wrote {} with {:?}", BASELINE, got.greedy);
}
