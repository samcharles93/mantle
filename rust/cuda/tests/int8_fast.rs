//! ADR-010 gate for the fast int8 decode kernel.
//!
//! [`Int8Decode::Fast`] quantizes activations per 32-element block, so its
//! logits differ from the [`Int8Decode::Exact`] kernel. The gate bounds that
//! difference: over the steps both kernels are fed identical tokens, the largest
//! |logit delta| must stay within [`MAX_REL_DELTA`] of the largest |logit|.
//! Greedy agreement, the split margin and decode speed are printed for the record.
//!
//! Without a CUDA device or the model the test prints why it skipped.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::PathBuf;
use std::time::Instant;

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, Int8Decode};

/// Prompt shared with the `lfm3_device` fixture ("Explain why the sky is blue.").
const PROMPT: [u32; 7] = [89509, 3420, 278, 11622, 355, 6542, 22];
const STEPS: usize = 128;
const CONTEXT: usize = 256;
/// Bound on max |logit delta| / max |logit| (ADR-010). Measured 4.3% on LFM3 q8.
const MAX_REL_DELTA: f32 = 0.08;

struct Run {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
    tps: f64,
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u32
}

fn run(cuda: Cuda, path: &PathBuf, kernel: Int8Decode) -> Run {
    let options = DeviceOptions {
        max_context: CONTEXT,
        vram_budget: None,
        int8_decode: kernel,
    };
    let mut model = DeviceModel::load(cuda, path, &options).expect("load device model");

    // Warm-up pass so the timed pass excludes first-launch and allocator costs.
    for &token in &PROMPT {
        model.forward_token(token).expect("warm-up forward");
    }
    model.reset().expect("reset");

    let mut current = Vec::new();
    for &token in &PROMPT {
        current = model.forward_token(token).expect("prompt forward");
    }
    let mut tokens = Vec::with_capacity(STEPS);
    let mut logits = Vec::with_capacity(STEPS);
    let started = Instant::now();
    for _ in 0..STEPS {
        let next = argmax(&current);
        tokens.push(next);
        logits.push(std::mem::take(&mut current));
        current = model.forward_token(next).expect("decode forward");
    }
    let tps = STEPS as f64 / started.elapsed().as_secs_f64();
    Run {
        tokens,
        logits,
        tps,
    }
}

fn gate(env_key: &str, fallback: &str) {
    let path = PathBuf::from(std::env::var(env_key).unwrap_or_else(|_| fallback.to_string()));
    if !path.exists() {
        eprintln!(
            "skipping int8 gate: model {} does not exist",
            path.display()
        );
        return;
    }
    match Cuda::new() {
        Ok(_) => {}
        Err(error) if error.is_unavailable() => {
            eprintln!("skipping int8 gate: {error}");
            return;
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }

    let exact = run(Cuda::new().expect("cuda"), &path, Int8Decode::Exact);
    let fast = run(Cuda::new().expect("cuda"), &path, Int8Decode::Fast);

    let agree = exact
        .tokens
        .iter()
        .zip(&fast.tokens)
        .take_while(|(a, b)| a == b)
        .count();
    // Only steps fed identical tokens are comparable; past a split the inputs differ.
    let compared = (agree + 1).min(STEPS);
    let mut max_delta = 0f32;
    let mut max_rel = 0f32;
    for (a, b) in exact.logits[..compared]
        .iter()
        .zip(&fast.logits[..compared])
    {
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(b) {
            let d = (x - y).abs();
            max_delta = max_delta.max(d);
            if scale > 0.0 {
                max_rel = max_rel.max(d / scale);
            }
        }
    }
    if agree < STEPS {
        let margin = |l: &[f32]| {
            let mut v: Vec<f32> = l.to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            v[0] - v[1]
        };
        eprintln!(
            "  split at step {agree}: exact top-2 margin {:.3e}, fast top-2 margin {:.3e}",
            margin(&exact.logits[agree]),
            margin(&fast.logits[agree]),
        );
    }
    eprintln!(
        "{}: greedy {agree}/{STEPS} identical, max |logit delta| {max_delta:.3e} \
         ({max_rel:.3e} of max |logit|), exact {:.2} tok/s, fast {:.2} tok/s",
        path.file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default(),
        exact.tps,
        fast.tps,
    );
    assert!(
        max_rel <= MAX_REL_DELTA,
        "fast int8 logit delta {max_rel:.3e} of max |logit| exceeds {MAX_REL_DELTA}"
    );
}

#[test]
fn lfm3_q8_fast_within_tolerance() {
    gate("MANTLE_LFM3_Q8_MODEL", "/work/models/mcf/LFM3-1.7B.q8.mcf");
}

#[test]
fn lfm3_k4_fast_within_tolerance() {
    gate("MANTLE_LFM3_K4_MODEL", "/work/models/mcf/LFM3-1.7B.k4.mcf");
}
