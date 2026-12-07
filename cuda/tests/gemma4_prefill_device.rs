//! Batched prefill of Gemma 4 (per-layer inputs, shared KV, BF16 rounding,
//! GELU FFN, per-layer widths) against the token-by-token path.
//!
//! Without a CUDA device or a container the tests print why they skipped.

// Model-loading tests: run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::Path;

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions, Int8Decode, MmaTerms};
use mantle_testkit::{argmax, max_abs_diff};

const MODEL_DIR: &str = "/work/models/mcf";

/// Bound on max |logit delta| / max |logit| between the batched prefill and the
/// token-by-token path. The batched projections run as GEMMs whose reduction
/// order differs from the per-token matvecs, and the BF16 rounding after each
/// stage can flip a rounding step on that difference.
const MAX_LOGIT_REL_DELTA: f32 = 2e-2;
/// Bound on the same ratio over the f16 KV cache rows of the owning layers.
const MAX_KV_REL_DELTA: f32 = 6e-2;

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let frac = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

fn load(model_file: &str, max_context: usize) -> Option<DeviceModel> {
    load_with(model_file, max_context, MmaTerms::Two)
}

fn load_with(model_file: &str, max_context: usize, terms: MmaTerms) -> Option<DeviceModel> {
    let path = Path::new(MODEL_DIR).join(model_file);
    if !path.exists() {
        mantle_testkit::skip!("skipping {model_file}: {} does not exist", path.display());
        return None;
    }
    let cuda = match Cuda::new() {
        Ok(cuda) => cuda,
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping gemma4 prefill tests: {error}");
            return None;
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    };
    let options = DeviceOptions {
        max_context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
        // Ambient `MANTLE_CUDA_GRAPHS` must not decide what this compares.
        graph_replay: false,
        // The path-agreement tests pin the exact activation split; the
        // single-term test bounds the default against it.
        mma_terms: terms,
        ..DeviceOptions::default()
    };
    match DeviceModel::load(cuda, &path, &options) {
        Ok(model) => Some(model),
        Err(DeviceError::InsufficientVram { needed, free, .. }) => {
            eprintln!(
                "{model_file}: DEFERRED, needs {} MiB and {} MiB are free",
                needed / 1048576,
                free / 1048576,
            );
            None
        }
        Err(other) => panic!("load {model_file}: {other}"),
    }
}

fn rel_delta(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    max_abs_diff(a, b) / scale
}

/// The f16 K and V rows of every owning layer, as f32.
fn owning_kv(model: &DeviceModel, rows: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    for layer in 0.. {
        let Ok((k, v)) = model.kv_snapshot(layer, rows) else {
            break;
        };
        out.push(k.iter().chain(&v).map(|&bits| f16_to_f32(bits)).collect());
    }
    out
}

fn prompt(len: usize, shift: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| 1000 + shift + (i * 37) % 5000)
        .collect()
}

/// `kv_rows` cache slots are compared per layer; a prompt longer than a sliding
/// layer's ring has wrapped it, and the slots are then the ring's.
fn check(model_file: &str, len: usize, kv_rows: usize) {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let Some(mut model) = load(model_file, 1024) else {
        return;
    };
    let tokens = prompt(len, 0);
    let shifted = prompt(len, 1);

    // Reference: the same prompt token by token, forced by a failed scratch
    // allocation.
    model.inject_batch_alloc_failure(true);
    let reference = model.prefill(&tokens).expect("token-by-token prefill");
    assert!(!model.last_prefill().batched, "reference must fall back");
    let reference_kv = owning_kv(&model, kv_rows);
    model.reset().expect("reset");
    let wrong = model
        .prefill(&shifted)
        .expect("shifted token-by-token prefill");
    let wrong_kv = owning_kv(&model, kv_rows);
    model.reset().expect("reset");
    model.inject_batch_alloc_failure(false);

    let batched = model.prefill(&tokens).expect("batched prefill");
    let stats = model.last_prefill().clone();
    assert!(
        stats.batched,
        "{model_file}: gemma4 must batch, reason {:?}",
        stats.fallback_reason
    );
    let batched_kv = owning_kv(&model, kv_rows);

    let logit_rel = rel_delta(&reference, &batched);
    let wrong_rel = rel_delta(&reference, &wrong);
    assert!(
        !reference_kv.is_empty(),
        "no owning layer exposed a KV cache"
    );
    assert_eq!(reference_kv.len(), batched_kv.len());
    let kv_rel = reference_kv
        .iter()
        .zip(&batched_kv)
        .map(|(a, b)| rel_delta(a, b))
        .fold(0f32, f32::max);
    let wrong_kv_rel = reference_kv
        .iter()
        .zip(&wrong_kv)
        .map(|(a, b)| rel_delta(a, b))
        .fold(0f32, f32::max);
    eprintln!(
        "{model_file}: {len} rows, {} chunk(s): logits rel delta {logit_rel:.3e} (shifted-prompt \
         control {wrong_rel:.3e}), argmax {} vs {}, KV rel delta over {} owning layers {kv_rel:.3e}",
        stats.chunks,
        argmax(&reference),
        argmax(&batched),
        reference_kv.len(),
    );
    eprintln!("{model_file}: KV shifted-prompt control {wrong_kv_rel:.3e}");
    assert_eq!(argmax(&reference), argmax(&batched), "{model_file}: argmax");
    assert!(
        logit_rel <= MAX_LOGIT_REL_DELTA,
        "{model_file}: logits drifted by {logit_rel:.3e}, bound {MAX_LOGIT_REL_DELTA}"
    );
    assert!(
        kv_rel <= MAX_KV_REL_DELTA,
        "{model_file}: KV drifted by {kv_rel:.3e}, bound {MAX_KV_REL_DELTA}"
    );
    assert!(
        wrong_kv_rel > 3.0 * kv_rel,
        "{model_file}: the shifted KV ({wrong_kv_rel:.3e}) must sit above the batched KV residual \
         ({kv_rel:.3e})"
    );
    assert!(
        wrong_rel > 10.0 * logit_rel,
        "{model_file}: the shifted prompt ({wrong_rel:.3e}) must sit well above the batched \
         residual ({logit_rel:.3e}), or the gate cannot fail"
    );
    // The batched cache continues into decoding.
    let next = model
        .forward_token(argmax(&batched) as u32)
        .expect("decode after prefill");
    assert_eq!(model.position(), len + 1);
    assert!(next.iter().all(|v| v.is_finite()));
}

#[test]
fn gemma4_e2b_batched_prefill_matches_per_token() {
    check("gemma-4-E2B-it.mcf", 200, 200);
}

#[test]
fn gemma4_e2b_k4_batched_prefill_matches_per_token() {
    check("gemma-4-E2B-it.k4.mcf", 200, 200);
}

#[test]
fn gemma4_e2b_q8_batched_prefill_matches_per_token() {
    check("gemma-4-E2B-it.q8.mcf", 200, 200);
}

/// A prompt past the sliding layers' window wraps their rings during the batch;
/// the shared layers then read the wrapped cache.
#[test]
fn gemma4_e2b_k4_batched_prefill_past_the_sliding_window() {
    check("gemma-4-E2B-it.k4.mcf", 700, 512);
}

/// Chunks fill the owning layers' caches in turn and only the last one runs the
/// shared layers, so a chunked prompt must land where the single batch does.
#[test]
fn gemma4_e2b_k4_chunked_prefill_matches_single_batch() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let Some(mut model) = load("gemma-4-E2B-it.k4.mcf", 1024) else {
        return;
    };
    let tokens = prompt(200, 0);
    let single = model.prefill(&tokens).expect("single batch");
    model.reset().expect("reset");
    model.cap_prefill_batch_rows(64);
    let chunked = model.prefill(&tokens).expect("chunked");
    let stats = model.last_prefill().clone();
    model.cap_prefill_batch_rows(0);
    assert!(stats.batched && stats.chunks == 4, "{stats:?}");
    let rel = rel_delta(&single, &chunked);
    eprintln!(
        "gemma4 k4: 200 rows in {} chunks vs one batch: logits rel delta {rel:.3e}",
        stats.chunks
    );
    assert_eq!(argmax(&single), argmax(&chunked));
    assert!(rel <= MAX_LOGIT_REL_DELTA, "chunked drifted by {rel:.3e}");
}

/// Indices of the `k` largest logits, best first.
fn top_k(logits: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(k);
    order
}

/// The default single-term GEMM against the exact two-term split on the same
/// batched path. Measured as max |logit delta| / max |logit| on this device,
/// release, with the prompts below:
///
///   k4 700 rows 3.84e-2, k4 200 rows 2.90e-2, q8 200 rows 2.46e-2
///
/// The bound adds about a third on the largest, which is the noise of the
/// block-wise Q8 activation rounding compounding over the layers, so a kernel
/// that drops or misplaces a term lands well above it (the shifted-prompt
/// control measures 0.56 to 0.68).
const MAX_SINGLE_TERM_REL_DELTA: f32 = 5e-2;

/// These prompts are arbitrary token ids, so the logits are nearly flat and the
/// argmax can swap between tokens a fraction of a logit apart. The test prints
/// both modes' top two and the gap, and requires the single-term choice to stay
/// among the exact path's five best rather than requiring the same argmax.
fn single_term_check(model_file: &str, len: usize) {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let tokens = prompt(len, 0);
    let shifted = prompt(len, 1);
    let (exact, wrong) = {
        let Some(mut model) = load_with(model_file, 1024, MmaTerms::Two) else {
            return;
        };
        let exact = model.prefill(&tokens).expect("two-term prefill");
        model.reset().expect("reset");
        let wrong = model.prefill(&shifted).expect("shifted two-term prefill");
        (exact, wrong)
    };
    let Some(mut model) = load_with(model_file, 1024, MmaTerms::One) else {
        return;
    };
    let single = model.prefill(&tokens).expect("single-term prefill");
    assert!(
        model.last_prefill().batched,
        "{model_file}: the prompt must run batched"
    );
    let rel = rel_delta(&exact, &single);
    let wrong_rel = rel_delta(&exact, &wrong);
    let describe = |logits: &[f32]| {
        let top = top_k(logits, 2);
        format!(
            "{} ({:.3}) over {} ({:.3}), gap {:.3}",
            top[0],
            logits[top[0]],
            top[1],
            logits[top[1]],
            logits[top[0]] - logits[top[1]]
        )
    };
    eprintln!(
        "{model_file}: {len} rows, single vs two-term logits rel delta {rel:.3e} (shifted-prompt \
         control {wrong_rel:.3e})\n  two-term top: {}\n  single-term top: {}",
        describe(&exact),
        describe(&single),
    );
    let exact_best = argmax(&exact);
    let single_best = argmax(&single);
    if exact_best != single_best {
        eprintln!(
            "{model_file}: argmax differs, two-term {exact_best} scores {:.3} under single-term \
             against {:.3} for {single_best}",
            single[exact_best], single[single_best]
        );
    }
    assert!(
        top_k(&exact, 5).contains(&single_best),
        "{model_file}: single-term argmax {single_best} is outside the exact path's top five"
    );
    assert!(
        rel <= MAX_SINGLE_TERM_REL_DELTA,
        "{model_file}: single-term logits drifted by {rel:.3e}, bound {MAX_SINGLE_TERM_REL_DELTA}"
    );
    assert!(
        wrong_rel > 10.0 * rel,
        "{model_file}: the shifted prompt ({wrong_rel:.3e}) must sit well above the single-term \
         residual ({rel:.3e}), or the gate cannot fail"
    );
}

#[test]
fn gemma4_e2b_k4_single_term_prefill_stays_near_two_term() {
    single_term_check("gemma-4-E2B-it.k4.mcf", 200);
}

#[test]
fn gemma4_e2b_q8_single_term_prefill_stays_near_two_term() {
    single_term_check("gemma-4-E2B-it.q8.mcf", 200);
}

/// Past the sliding window the shared layers read wrapped rings, and this is
/// the prompt on which the single-term argmax swaps with a near-by token.
#[test]
fn gemma4_e2b_k4_single_term_past_the_sliding_window() {
    single_term_check("gemma-4-E2B-it.k4.mcf", 700);
}
