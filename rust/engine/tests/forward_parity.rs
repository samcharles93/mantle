//! End-to-end parity for the dense per-token forward.
//!
//! Fixtures come from `/work/apps/mantle-go/tools/forward-fixtures`, which runs
//! the Go reference's `ForwardToken` for a fixed eight-token prompt and dumps
//! the post-residual hidden state after the embedding output and every decoder
//! layer, plus the logits for every prompt token and a sixteen-token greedy
//! continuation.
//!
//! Regenerate with:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/forward-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures/forward
//! ```
//!
//! The tests skip when the fixtures or models are absent, like the other
//! fixture-driven suites in this workspace.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use serde::Deserialize;

const HIDDEN_TOLERANCE: f32 = 1e-3;
/// STATUS.md documents BF16 logit divergence at near-ties as roughly 0.02. The
/// port is expected to be far closer; the measured figure is printed.
const LOGIT_TOLERANCE: f32 = 0.02;

#[derive(Deserialize)]
struct Meta {
    model: String,
    arch: String,
    prompt: Vec<i32>,
    layer_count: usize,
    tap_layers: Vec<i32>,
    hidden: usize,
    vocab: usize,
    greedy: Vec<i32>,
    hidden_file: String,
    logits_file: String,
}

struct Fixture {
    meta: Meta,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}

impl Fixture {
    fn load(dir: &Path) -> Option<Self> {
        let meta_path = dir.join("meta.json");
        if !meta_path.exists() {
            eprintln!(
                "skip: {} absent; generate with tools/forward-fixtures in the Go reference",
                meta_path.display()
            );
            return None;
        }
        let meta: Meta =
            serde_json::from_slice(&std::fs::read(&meta_path).expect("read meta.json"))
                .expect("parse meta.json");
        let hidden = read_f32(&dir.join(&meta.hidden_file));
        let logits = read_f32(&dir.join(&meta.logits_file));
        Some(Self {
            meta,
            hidden,
            logits,
        })
    }
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read fixture");
    let (words, remainder) = bytes.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "{}: not whole f32 words",
        path.display()
    );
    words
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn fixture_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("forward")
        .join(name)
}

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string()),
    )
}

fn max_abs_diff(got: &[f32], want: &[f32], what: &str) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        let diff = (a - b).abs();
        if diff > worst {
            worst = diff;
        }
    }
    worst
}

fn argmax(x: &[f32]) -> i32 {
    let mut best = 0usize;
    let mut best_v = x[0];
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as i32
}

/// Load one model and replay the fixture: per-layer hidden states, per-token
/// logits, and the greedy continuation. Prints the parity table and returns it.
fn run_case(name: &str, exact: bool) -> Option<String> {
    let fixture = Fixture::load(&fixture_dir(name))?;
    let model_path = model_dir().join(&fixture.meta.model);
    if !model_path.exists() {
        eprintln!("skip {name}: {} not present", model_path.display());
        return None;
    }
    let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let mut model = Model::new(instance).expect("build forward model");

    let hidden = fixture.meta.hidden;
    let taps = fixture.meta.tap_layers.len();
    let prompt = &fixture.meta.prompt;
    let mut got_hidden = Vec::with_capacity(prompt.len() * taps * hidden);
    let mut got_logits = Vec::with_capacity(prompt.len() * fixture.meta.vocab);

    for &tok in prompt {
        let logits = model
            .forward_token_with_taps(tok, &mut |_, row| {
                got_hidden.extend_from_slice(&row[..hidden]);
            })
            .expect("forward prompt token");
        got_logits.extend_from_slice(&logits);
    }

    // Per-layer, per-token maximum absolute difference. The fixture is
    // token-major, then tap-major, then hidden.
    assert_eq!(
        got_hidden.len(),
        fixture.hidden.len(),
        "hidden fixture length"
    );
    let mut per_tap = vec![0.0f32; taps];
    for (index, (a, b)) in got_hidden.iter().zip(&fixture.hidden).enumerate() {
        let tap = (index / hidden) % taps;
        let diff = (a - b).abs();
        if diff > per_tap[tap] {
            per_tap[tap] = diff;
        }
    }
    let mut first_divergent = None;
    for (slot, &diff) in per_tap.iter().enumerate() {
        if diff > HIDDEN_TOLERANCE && first_divergent.is_none() {
            first_divergent = Some((fixture.meta.tap_layers[slot], diff));
        }
    }

    let logits_diff = max_abs_diff(&got_logits, &fixture.logits, "logits");
    if exact {
        for (label, got, want) in [
            ("hidden", &got_hidden, &fixture.hidden),
            ("logits", &got_logits, &fixture.logits),
        ] {
            for (i, (a, b)) in got.iter().zip(want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{name} {label}[{i}]: {a} != {b}");
            }
        }
    }

    // Greedy continuation from the last prompt-token logits.
    let mut cur = got_logits[(prompt.len() - 1) * fixture.meta.vocab..].to_vec();
    let mut greedy = Vec::with_capacity(fixture.meta.greedy.len());
    for _ in 0..fixture.meta.greedy.len() {
        let id = argmax(&cur);
        greedy.push(id);
        cur = model.forward_token(id).expect("greedy forward");
    }
    let greedy_match = greedy == fixture.meta.greedy;

    let worst_hidden = per_tap.iter().copied().fold(0.0f32, f32::max);
    let mut report = format!(
        "{name} ({}): worst hidden {worst_hidden:.3e}, logits {:.3e}, greedy {}",
        fixture.meta.arch,
        logits_diff,
        if greedy_match { "match" } else { "MISMATCH" }
    );
    if let Some((layer, diff)) = first_divergent {
        report.push_str(&format!(
            "; first hidden div > {HIDDEN_TOLERANCE:.0e} at tap layer {layer}: {diff:.3e}"
        ));
    } else {
        report.push_str("; no hidden tap exceeds 1e-3");
    }
    println!("{report}");

    if !greedy_match {
        println!("  go   {:?}", fixture.meta.greedy);
        println!("  rust {greedy:?}");
    }

    assert!(
        worst_hidden <= HIDDEN_TOLERANCE,
        "{name}: worst hidden difference {worst_hidden:.3e} exceeds {HIDDEN_TOLERANCE:.0e}"
    );
    assert!(
        logits_diff <= LOGIT_TOLERANCE,
        "{name}: logits difference {logits_diff:.3e} exceeds {LOGIT_TOLERANCE:.0e}"
    );
    assert!(greedy_match, "{name}: greedy continuation differs");
    assert_eq!(fixture.meta.layer_count + 1, taps, "tap count");
    Some(report)
}

#[test]
fn qwen3_dense_forward_matches_go() {
    run_case("Qwen3-0.6B", false);
}

#[test]
fn minicpm5_dense_forward_matches_go() {
    run_case("MiniCPM5-2B", false);
}

#[test]
fn packed4_dense_forward_matches_go() {
    run_case("Qwen3-0.6B.k4", true);
    run_case("MiniCPM5-2B.k4m", true);
}

#[test]
fn model_drives_the_generation_loop() {
    struct Silent;
    impl mantle_engine::generate::Decoder for Silent {
        fn decode(&self, _ids: &[i32]) -> Result<String, String> {
            Ok(String::new())
        }
    }

    let dir = fixture_dir("Qwen3-0.6B");
    let Some(fixture) = Fixture::load(&dir) else {
        return;
    };
    let model_path = model_dir().join(&fixture.meta.model);
    if !model_path.exists() {
        eprintln!("skip: {} not present", model_path.display());
        return;
    }
    let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let model = Model::new(instance).expect("build forward model");
    let sampler = mantle_decoding::sampler::Sampler::new(mantle_decoding::sampler::SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut generator = mantle_engine::generate::Generator::new(model, sampler, Silent, Vec::new());
    let (out, stats) = generator
        .run(&fixture.meta.prompt, 2, None)
        .expect("generation loop");
    assert_eq!(stats.prompt_tokens, fixture.meta.prompt.len());
    assert_eq!(stats.tokens_generated, 2);
    assert_eq!(out.len(), fixture.meta.prompt.len() + 2);
    // The first generated token is the fixture's greedy token by construction.
    assert_eq!(out[fixture.meta.prompt.len()], fixture.meta.greedy[0]);
}

#[test]
fn rejects_tokens_outside_the_vocabulary() {
    let dir = fixture_dir("Qwen3-0.6B");
    let Some(fixture) = Fixture::load(&dir) else {
        return;
    };
    let model_path = model_dir().join(&fixture.meta.model);
    if !model_path.exists() {
        eprintln!("skip: {} not present", model_path.display());
        return;
    }
    let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let mut model = Model::new(instance).expect("build forward model");
    let vocab = model.vocab_size() as i32;
    for tok in [-1, vocab, vocab + 7] {
        let err = model
            .forward_token(tok)
            .expect_err("token should be rejected");
        assert!(
            matches!(
                err,
                mantle_engine::forward::ForwardError::TokenOutOfRange { .. }
            ),
            "unexpected error for token {tok}: {err}"
        );
    }
    assert_eq!(model.position(), 0, "a rejected token must not advance");
}

#[test]
fn rejects_positions_past_the_context() {
    let dir = fixture_dir("Qwen3-0.6B");
    let Some(fixture) = Fixture::load(&dir) else {
        return;
    };
    let model_path = model_dir().join(&fixture.meta.model);
    if !model_path.exists() {
        eprintln!("skip: {} not present", model_path.display());
        return;
    }
    let instance = load_model(&model_path, 1, &LoadOptions::default()).expect("load model");
    let mut model = Model::new(instance).expect("build forward model");
    model
        .forward_token(fixture.meta.prompt[0])
        .expect("first token");
    let err = model
        .forward_token(fixture.meta.prompt[1])
        .expect_err("second token should overflow the context");
    assert!(
        matches!(
            err,
            mantle_engine::forward::ForwardError::ContextExceeded { .. }
        ),
        "unexpected error: {err}"
    );
}

#[test]
#[ignore = "timing test, run with --ignored --nocapture"]
fn qwen3_decode_tokens_per_second() {
    let dir = fixture_dir("Qwen3-0.6B");
    let Some(fixture) = Fixture::load(&dir) else {
        return;
    };
    let model_path = model_dir().join(&fixture.meta.model);
    if !model_path.exists() {
        eprintln!("skip: {} not present", model_path.display());
        return;
    }
    let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let mut model = Model::new(instance).expect("build forward model");
    let token = fixture.meta.prompt[0];
    // Warm the caches and the rayon pool.
    for _ in 0..2 {
        model.forward_token(token).expect("warmup");
    }
    const STEPS: usize = 16;
    let start = std::time::Instant::now();
    for _ in 0..STEPS {
        model.forward_token(token).expect("forward");
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "Qwen3-0.6B decode: {:.2} tok/s ({:.2} ms/token)",
        STEPS as f64 / elapsed,
        elapsed * 1000.0 / STEPS as f64
    );
}
