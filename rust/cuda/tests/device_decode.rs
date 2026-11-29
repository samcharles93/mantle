//! Parity gate for the first device-resident decode path.
//!
//! The Go CUDA fixture (`tools/cuda-fixtures -only device_decode`) records, for
//! a fixed eight-token prompt on Qwen3-0.6B: the residual after the embedding
//! and every decoder layer for the final prompt token, the prompt logits, a
//! sixteen-token greedy continuation and the logits after each of those
//! forwards. This test runs the same sequence through [`DeviceModel`] and
//! reports the per-layer divergence before asserting the gate.
//!
//! Without a CUDA device or the generated fixture the test prints why it
//! skipped. The model is `/work/models/mcf/Qwen3-0.6B.mcf` unless
//! `MANTLE_DEVICE_MODEL` points elsewhere.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions, Int8Decode};

const MODEL_PATH: &str = "/work/models/mcf/Qwen3-0.6B.mcf";
/// A hidden-state divergence above this is a bug, per the milestone gate.
const LAYER_TOLERANCE: f32 = 1e-2;
/// The tolerance the Go CPU and CUDA paths already accept for BF16 near ties.
const LOGIT_TOLERANCE: f32 = 2e-2;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("device_decode")
        .join("qwen3_0_6b")
}

fn model_path() -> PathBuf {
    PathBuf::from(std::env::var("MANTLE_DEVICE_MODEL").unwrap_or_else(|_| MODEL_PATH.to_string()))
}

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            eprintln!("skipping device decode parity: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn read_i32(path: &Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

fn read_meta(path: &Path) -> HashMap<String, String> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut meta = HashMap::new();
    for line in text.lines() {
        if let Some((key, value)) = line.split_once('=') {
            meta.insert(key.to_string(), value.to_string());
        }
    }
    meta
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "compared vectors differ in length");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn qwen3_device_decode_matches_go_cuda() {
    let dir = fixture_dir();
    if !dir.join("meta.txt").exists() {
        eprintln!(
            "skipping device decode parity: no fixture at {}",
            dir.display()
        );
        return;
    }
    let model = model_path();
    if !model.exists() {
        eprintln!(
            "skipping device decode parity: model {} does not exist",
            model.display()
        );
        return;
    }
    let Some(cuda) = device_or_skip() else {
        return;
    };

    let meta = read_meta(&dir.join("meta.txt"));
    let context: usize = meta["context"].parse().expect("context");
    let prompt: Vec<u32> = meta["prompt_tokens"]
        .split(',')
        .map(|token| token.parse().expect("prompt token"))
        .collect();
    let expected_greedy: Vec<i32> = read_i32(&dir.join("greedy.i32"));
    let expected_logits = read_f32(&dir.join("logits.f32"));
    let expected_steps = read_f32(&dir.join("step_logits.f32"));
    let expected_greedy_count: usize = meta["greedy_count"].parse().expect("greedy_count");
    let vocab = expected_logits.len();
    assert_eq!(expected_greedy.len(), expected_greedy_count);

    let options = DeviceOptions {
        max_context: context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
    };
    let mut model = DeviceModel::load(cuda, &model, &options).expect("load device model");
    let residency = *model.residency();
    eprintln!(
        "device residency: {} tensors, {:.1} MiB weights, {:.1} MiB KV, {:.1} MiB scratch, \
         {:.0} MiB free of {:.0} MiB",
        residency.weight_tensors,
        residency.weight_bytes as f64 / 1048576.0,
        residency.kv_bytes as f64 / 1048576.0,
        residency.scratch_bytes as f64 / 1048576.0,
        residency.free_before as f64 / 1048576.0,
        residency.total_vram as f64 / 1048576.0,
    );
    assert_eq!(model.vocab_size(), vocab);

    // Prompt, keeping the per-layer residuals of the final token.
    let mut prompt_logits = Vec::new();
    let mut taps = Vec::new();
    for (index, token) in prompt.iter().enumerate() {
        if index + 1 == prompt.len() {
            let (logits, captured) = model
                .forward_token_with_taps(*token)
                .unwrap_or_else(|error| panic!("prompt token {token}: {error}"));
            prompt_logits = logits;
            taps = captured;
        } else {
            prompt_logits = model
                .forward_token(*token)
                .unwrap_or_else(|error| panic!("prompt token {token}: {error}"));
        }
    }
    assert_eq!(
        taps.len(),
        meta["layers"].parse::<usize>().expect("layers") + 1,
        "one embedding tap plus one tap per layer"
    );

    // Per-layer divergence, with the first offending layer named.
    let mut first_divergence: Option<(usize, f32)> = None;
    for (slot, actual) in taps.iter().enumerate() {
        let name = if slot == 0 {
            "embedding.f32".to_string()
        } else {
            format!("layer_{:02}.f32", slot - 1)
        };
        let expected = read_f32(&dir.join(&name));
        let diff = max_abs_diff(actual, &expected);
        let label = if slot == 0 {
            "embedding".to_string()
        } else {
            format!("layer {}", slot - 1)
        };
        eprintln!("tap {label:>9}: max |diff| = {diff:.6e}");
        if diff > LAYER_TOLERANCE && first_divergence.is_none() {
            first_divergence = Some((slot, diff));
        }
    }
    if let Some((slot, diff)) = first_divergence {
        let label = if slot == 0 {
            "embedding".to_string()
        } else {
            format!("layer {}", slot - 1)
        };
        panic!("first divergence at {label}: max |diff| {diff:.6e} > {LAYER_TOLERANCE:.0e}");
    }

    let prompt_diff = max_abs_diff(&prompt_logits, &expected_logits);
    let prompt_argmax = argmax(&prompt_logits);
    let expected_argmax = argmax(&expected_logits);
    eprintln!(
        "prompt logits: max |diff| = {prompt_diff:.6e}, argmax {prompt_argmax} vs {expected_argmax}"
    );
    assert_eq!(prompt_argmax, expected_argmax, "prompt argmax differs");
    assert!(
        prompt_diff <= LOGIT_TOLERANCE,
        "prompt logits diverge by {prompt_diff:.6e} > {LOGIT_TOLERANCE:.0e}"
    );

    // Greedy continuation, timed the same way the Go fixture times it.
    let mut greedy = Vec::with_capacity(expected_greedy_count);
    let mut current = prompt_logits;
    let mut step_logits = Vec::with_capacity(expected_steps.len());
    let start = Instant::now();
    for _ in 0..expected_greedy_count {
        let token = argmax(&current);
        greedy.push(token as i32);
        current = model.forward_token(token as u32).expect("greedy forward");
        step_logits.extend_from_slice(&current);
    }
    let elapsed = start.elapsed();

    let matching = greedy
        .iter()
        .zip(&expected_greedy)
        .filter(|(actual, expected)| actual == expected)
        .count();
    eprintln!(
        "greedy: {matching}/{} tokens identical",
        expected_greedy.len()
    );
    if matching != expected_greedy.len() {
        panic!("greedy mismatch:\n  rust {greedy:?}\n  go   {expected_greedy:?}");
    }

    let step_diff = max_abs_diff(&step_logits, &expected_steps);
    eprintln!(
        "greedy logits: worst |diff| over {} steps = {step_diff:.6e}",
        expected_greedy_count
    );
    assert!(
        step_diff <= LOGIT_TOLERANCE,
        "greedy logits diverge by {step_diff:.6e} > {LOGIT_TOLERANCE:.0e}"
    );

    let tps = expected_greedy_count as f64 / elapsed.as_secs_f64();
    let go_tps: f64 = meta
        .get("decode_tps")
        .and_then(|value| value.parse().ok())
        .unwrap_or(f64::NAN);
    eprintln!(
        "device decode: {tps:.2} tok/s ({} tokens in {:.3} s); Go CUDA {go_tps:.2} tok/s",
        expected_greedy_count,
        elapsed.as_secs_f64()
    );
}

#[test]
fn unsupported_option_is_typed() {
    // A zero context is rejected before any device work, so this needs no
    // device and proves the error path is typed rather than a panic.
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let model = model_path();
    if !model.exists() {
        eprintln!("skip: {} does not exist", model.display());
        return;
    }
    let result = DeviceModel::load(
        cuda,
        &model,
        &DeviceOptions {
            max_context: 0,
            vram_budget: None,
            int8_decode: Int8Decode::Exact,
        },
    );
    match result {
        Err(DeviceError::Unsupported(message)) => {
            assert!(message.contains("max_context"), "{message}");
        }
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("zero context should be rejected"),
    }
}
