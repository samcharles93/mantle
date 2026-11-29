//! Gemma 3 batched prefill against the per-token forward.
//!
//! Go batches Gemma 3 too, but there are no Go prefill fixtures for it, so the
//! oracle is Mantle's own per-token path (ADR-010): the batched logits must stay
//! within a measured bound of it, agree on the first greedy token, and the
//! batched path must actually run. Lengths cross the 512-position sliding
//! window so the ring-wrapping chunks are exercised.

// Model-loading parity: run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::PathBuf;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};

/// `max |logit delta| / max |logit|` between batched and per-token prefill.
/// Measured 2026-11-30: k4 is bit-exact at every length; bf16 peaks at
/// 4.27e-5 (functiongemma-270m-it, 700 tokens), all from the BF16 GEMM above
/// 16 rows. 1e-3 leaves headroom without hiding a real defect.
const MAX_REL_LOGIT_DELTA: f32 = 1e-3;

fn model_dir() -> PathBuf {
    std::env::var("MANTLE_MCF_DIR")
        .unwrap_or_else(|_| "/work/models/mcf".into())
        .into()
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0
}

fn prompt(length: usize) -> Vec<i32> {
    // Deterministic ids inside every Gemma 3 vocabulary, skipping the
    // low special-token range.
    (0..length)
        .map(|i| 1000 + ((i as u64 * 2_654_435_761) % 200_000) as i32)
        .collect()
}

#[test]
fn gemma3_batched_prefill_tracks_token_by_token() {
    let mut checked = 0usize;
    for name in [
        "gemma-3-270m-it.mcf",
        "gemma-3-270m-it.k4.mcf",
        "functiongemma-270m-it.mcf",
    ] {
        let path = model_dir().join(name);
        if !path.exists() {
            eprintln!("skip: {} not present", path.display());
            continue;
        }
        for length in [7usize, 17, 64, 257, 700] {
            let tokens = prompt(length);
            let mut batched =
                Model::new(load_model(&path, 1024, &LoadOptions::default()).expect("load"))
                    .expect("model");
            let mut per_token =
                Model::new(load_model(&path, 1024, &LoadOptions::default()).expect("load"))
                    .expect("model");

            let a = batched.prefill(&tokens).expect("prefill");
            let stats = batched.prefill_stats();
            assert!(
                stats.batched,
                "{name} len {length}: fell back: {:?}",
                stats.fallback_reason
            );
            let mut b = Vec::new();
            for &tok in &tokens {
                b = per_token.forward_token(tok).expect("forward");
            }
            let peak = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let delta = a
                .iter()
                .zip(&b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
            let rel = delta / peak.max(f32::MIN_POSITIVE);

            // Greedy continuation agreement, for information.
            let (mut ta, mut tb) = (argmax(&a), argmax(&b));
            let first_equal = ta == tb;
            let mut agree = 0usize;
            for _ in 0..16 {
                if ta != tb {
                    break;
                }
                agree += 1;
                ta = argmax(&batched.forward_token(ta as i32).expect("decode"));
                tb = argmax(&per_token.forward_token(tb as i32).expect("decode"));
            }
            println!(
                "{name} len {length}: rel logit delta {rel:.3e} (max|d| {delta:.3e}), greedy agree {agree}/16"
            );
            assert!(
                first_equal,
                "{name} len {length}: first greedy token differs"
            );
            assert!(
                rel <= MAX_REL_LOGIT_DELTA,
                "{name} len {length}: rel logit delta {rel:.3e} over {MAX_REL_LOGIT_DELTA}"
            );
            checked += 1;
        }
    }
    if checked == 0 {
        println!("no Gemma 3 model present; skipping");
    }
}
