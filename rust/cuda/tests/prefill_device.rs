//! Milestone 4 parity gate: batched prefill on the device model.
//!
//! The Go CUDA fixture (`tools/cuda-prefill-fixtures`) runs the reference's
//! batched prefill (`GraphRuntime.PrefillTokens`) on four containers and records,
//! per case, the logits after the whole prompt and sixteen greedy tokens that
//! continue from it:
//!
//! - `multi`: a 100-token prompt in one call;
//! - `split`: the same prompt in two calls, so the second batch starts at a
//!   non-zero position and reads the first one's KV from the cache;
//! - `ring` (LFM3 only): 328 tokens, past the 256-slot sliding-window ring of
//!   the sliding layers, so the tiled kernel stores only the last 256 rows;
//! - `single`: one token, which the reference's gate refuses.
//!
//! The test asserts raw-bit equality of the logits (and of the logits after the
//! first call of a split case), 16/16 greedy tokens, and that the batched or
//! fallback path matches the one the reference took. Every model runs with
//! `Int8Decode::Exact`. Prompt tokens per second are printed for both sides.
//!
//! Without a CUDA device, a container or the fixtures the test prints why it
//! skipped.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions, Int8Decode};
use mantle_testkit::{argmax, max_abs_diff, read_f32, read_i32, read_meta};

const MODEL_DIR: &str = "/work/models/mcf";
const GREEDY: usize = 16;
/// Bound on max |logit delta| / max |logit| between the tiled prefill attention
/// and the per-row fallbacks. Measured 5.8e-5 (max |delta| 1.47e-3 against max
/// |logit| 25.3, 127975 of 151936 logits differing in bits) on the ring prompt,
/// LFM3-1.7B.q8, RTX 3050 Laptop, release.
const MAX_FALLBACK_REL_DELTA: f32 = 1e-3;

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("prefill_device")
}

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping prefill device parity: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

fn parse_list<T: std::str::FromStr>(text: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    text.split(',')
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().expect("list element"))
        .collect()
}

fn bit_mismatches(a: &[f32], b: &[f32]) -> (usize, Option<usize>) {
    assert_eq!(a.len(), b.len(), "compared vectors differ in length");
    let mut count = 0;
    let mut first = None;
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        if x.to_bits() != y.to_bits() {
            count += 1;
            first.get_or_insert(index);
        }
    }
    (count, first)
}

/// The containers do not fit together on a 4 GB card.
static GPU_LOCK: Mutex<()> = Mutex::new(());

struct Case {
    name: String,
    dir: PathBuf,
    meta: HashMap<String, String>,
}

/// Cases recorded for one container, in name order.
fn cases_for(model_file: &str) -> Vec<Case> {
    let Ok(tags) = fs::read_dir(fixture_root()) else {
        return Vec::new();
    };
    let mut cases = Vec::new();
    for tag in tags.flatten() {
        let Ok(entries) = fs::read_dir(tag.path()) else {
            continue;
        };
        for entry in entries.flatten() {
            let meta_path = entry.path().join("meta.txt");
            if !meta_path.exists() {
                continue;
            }
            let meta = read_meta(&meta_path);
            if meta.get("model").map(String::as_str) == Some(model_file) {
                cases.push(Case {
                    name: entry.file_name().to_string_lossy().into_owned(),
                    dir: entry.path(),
                    meta,
                });
            }
        }
    }
    cases.sort_by(|a, b| a.name.cmp(&b.name));
    cases
}

fn model_path(model_file: &str) -> PathBuf {
    let dir = std::env::var("MANTLE_MODEL_DIR").unwrap_or_else(|_| MODEL_DIR.to_string());
    Path::new(&dir).join(model_file)
}

/// Loads `model_file` with the fixtures' context and exact int8 decode.
/// `None` when something needed is absent, after saying why.
fn load(model_file: &str, cases: &[Case]) -> Option<DeviceModel> {
    if cases.is_empty() {
        mantle_testkit::skip!(
            "skipping {model_file}: no fixtures under {}",
            fixture_root().display()
        );
        return None;
    }
    let path = model_path(model_file);
    if !path.exists() {
        mantle_testkit::skip!("skipping {model_file}: {} does not exist", path.display());
        return None;
    }
    let cuda = device_or_skip()?;
    let context: usize = cases[0].meta["context"].parse().expect("context");
    let options = DeviceOptions {
        max_context: context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
        ..DeviceOptions::default()
    };
    match DeviceModel::load(cuda, &path, &options) {
        Ok(model) => Some(model),
        Err(DeviceError::InsufficientVram { needed, free }) => {
            eprintln!(
                "{model_file}: DEFERRED, needs {} MiB and {} MiB are free (no silent degradation)",
                needed / 1048576,
                free / 1048576,
            );
            None
        }
        Err(other) => panic!("load {model_file}: {other}"),
    }
}

struct Run {
    logits: Vec<f32>,
    first_call_logits: Vec<f32>,
    seconds: f64,
}

/// Feeds the prompt through `prefill` in the recorded calls.
fn run_prefill(model: &mut DeviceModel, prompt: &[u32], call_lens: &[usize]) -> Run {
    assert_eq!(call_lens.iter().sum::<usize>(), prompt.len());
    let start = Instant::now();
    let mut logits = Vec::new();
    let mut first_call_logits = Vec::new();
    let mut offset = 0;
    for (call, &len) in call_lens.iter().enumerate() {
        logits = model
            .prefill(&prompt[offset..offset + len])
            .unwrap_or_else(|error| panic!("prefill call {call}: {error}"));
        if call == 0 {
            first_call_logits = logits.clone();
        }
        offset += len;
    }
    Run {
        logits,
        first_call_logits,
        seconds: start.elapsed().as_secs_f64(),
    }
}

fn check_case(model: &mut DeviceModel, case: &Case) -> usize {
    let meta = &case.meta;
    assert_eq!(meta.get("backend").map(String::as_str), Some("cuda"));
    let prompt: Vec<u32> = parse_list(&meta["prompt_tokens"]);
    let call_lens: Vec<usize> = parse_list(&meta["call_lens"]);
    let expected_logits = read_f32(&case.dir.join("logits.f32"));
    let expected_greedy = read_i32(&case.dir.join("greedy.i32"));
    assert_eq!(expected_greedy.len(), GREEDY);
    assert_eq!(model.vocab_size(), expected_logits.len());
    let go_batched = match meta["go_path"].as_str() {
        "batched" => true,
        "token-by-token" => false,
        other => panic!("{}: unknown go_path {other}", case.name),
    };
    let label = format!("{}/{}", meta["model"], case.name);

    // Warm-up, then a reset, so the timed run does not pay first-use costs
    // (the fixture's Go figures are taken the same way).
    model.reset().expect("reset");
    let cold = run_prefill(model, &prompt, &call_lens);
    model.reset().expect("reset");
    let warm = run_prefill(model, &prompt, &call_lens);
    let repeat = bit_mismatches(&cold.logits, &warm.logits);
    assert_eq!(
        repeat.0, 0,
        "{label}: prefill after a reset is not repeatable"
    );
    let stats = model.last_prefill().clone();
    eprintln!(
        "{label}: rust path {} ({} batch(es), reason {:?}); go path {}",
        if stats.batched {
            "batched"
        } else {
            "token-by-token"
        },
        stats.chunks,
        stats.fallback_reason,
        meta["go_path"],
    );
    let total = prompt.len() as f64;
    let go_cold: f64 = meta["cold_prefill_tps"].parse().expect("cold tps");
    let go_warm: f64 = meta["warm_prefill_tps"].parse().expect("warm tps");
    eprintln!(
        "{label}: prompt tok/s rust {:.1} warm ({:.1} cold), go {:.1} warm ({:.1} cold)",
        total / warm.seconds,
        total / cold.seconds,
        go_warm,
        go_cold,
    );
    assert_eq!(
        stats.batched, go_batched,
        "{label}: batched/fallback decision differs from the reference ({:?})",
        stats.fallback_reason
    );
    if !stats.batched {
        assert!(
            stats.fallback_reason.is_some(),
            "{label}: a fallback must say why"
        );
    }

    let mut failures = 0;
    let logits = bit_mismatches(&warm.logits, &expected_logits);
    eprintln!(
        "{label}: prompt logits {} bit mismatches (first {:?}), max |diff| {:.6e}, argmax {} vs {}",
        logits.0,
        logits.1,
        max_abs_diff(&warm.logits, &expected_logits),
        argmax(&warm.logits),
        argmax(&expected_logits),
    );
    if logits.0 != 0 {
        failures += 1;
    }
    let first_path = case.dir.join("logits_first.f32");
    if first_path.exists() {
        let first = bit_mismatches(&warm.first_call_logits, &read_f32(&first_path));
        eprintln!("{label}: first-call logits {} bit mismatches", first.0);
        if first.0 != 0 {
            failures += 1;
        }
    }

    let mut current = warm.logits;
    let mut matched = 0;
    for expected in &expected_greedy {
        let token = argmax(&current);
        if token as i32 == *expected {
            matched += 1;
        }
        current = model
            .forward_token(token as u32)
            .unwrap_or_else(|error| panic!("{label}: greedy token {token}: {error}"));
    }
    eprintln!("{label}: greedy {matched}/{GREEDY}");
    if matched != GREEDY {
        failures += 1;
    }
    failures
}

fn run_model(model_file: &str) {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let cases = cases_for(model_file);
    let Some(mut model) = load(model_file, &cases) else {
        return;
    };
    let mut failures = 0;
    for case in &cases {
        failures += check_case(&mut model, case);
    }
    assert_eq!(
        failures, 0,
        "{model_file}: {failures} case failure(s), see above"
    );
}

#[test]
fn qwen3_bf16_prefill_matches_go_cuda() {
    run_model("Qwen3-0.6B.mcf");
}

#[test]
fn qwen3_k4_prefill_matches_go_cuda() {
    run_model("Qwen3-0.6B.k4.mcf");
}

#[test]
fn lfm3_q8_prefill_matches_go_cuda() {
    run_model("LFM3-1.7B.q8.mcf");
}

#[test]
fn lfm3_k4_prefill_matches_go_cuda() {
    run_model("LFM3-1.7B.k4.mcf");
}

/// The per-row attention fallbacks (`BatchRows` and `PerRow`) are the
/// reference's answer when the tiled kernel is unavailable. No fixture covers
/// them, so they are held to the tiled result: the same argmax and logits
/// within [`MAX_FALLBACK_REL_DELTA`], the f32 reassociation the two kernels
/// differ by.
#[test]
fn untiled_attention_fallbacks_agree_with_tiled() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let model_file = "LFM3-1.7B.q8.mcf";
    let cases = cases_for(model_file);
    let Some(mut model) = load(model_file, &cases) else {
        return;
    };
    let Some(ring) = cases.iter().find(|case| case.name == "ring") else {
        mantle_testkit::skip!("skipping untiled fallback check: no ring fixture");
        return;
    };
    let prompt: Vec<u32> = parse_list(&ring.meta["prompt_tokens"]);
    let tiled = {
        model.reset().expect("reset");
        model.prefill(&prompt).expect("tiled prefill")
    };
    model.force_untiled_prefill_attention(true);
    model.reset().expect("reset");
    let untiled = model.prefill(&prompt).expect("untiled prefill");
    model.force_untiled_prefill_attention(false);
    let (count, _) = bit_mismatches(&tiled, &untiled);
    let diff = max_abs_diff(&tiled, &untiled);
    let scale = untiled.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel = diff / scale;
    eprintln!(
        "ring prompt, tiled vs per-row fallbacks: {count} bit mismatches, max |diff| {diff:.3e} \
         ({rel:.3e} of max |logit|), argmax {} vs {}",
        argmax(&tiled),
        argmax(&untiled)
    );
    assert_eq!(argmax(&tiled), argmax(&untiled));
    assert!(
        rel <= MAX_FALLBACK_REL_DELTA,
        "fallback attention drifted by {rel:.3e} of max |logit|, bound {MAX_FALLBACK_REL_DELTA}"
    );
}

/// Loads `model_file` for a test that needs no fixtures, with `max_context`.
/// `None` when the model or the device is absent, or when it does not fit.
fn load_direct(model_file: &str, max_context: usize) -> Option<DeviceModel> {
    let path = model_path(model_file);
    if !path.exists() {
        mantle_testkit::skip!("skipping {model_file}: {} does not exist", path.display());
        return None;
    }
    let cuda = device_or_skip()?;
    let options = DeviceOptions {
        max_context,
        vram_budget: None,
        int8_decode: Int8Decode::Exact,
        // Ambient `MANTLE_CUDA_GRAPHS` must not decide what this compares.
        graph_replay: false,
        ..DeviceOptions::default()
    };
    match DeviceModel::load(cuda, &path, &options) {
        Ok(model) => Some(model),
        Err(DeviceError::InsufficientVram { needed, free }) => {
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

/// The attention tile is 32 query vectors, so a KV group of 5 (granite-4.2-3b:
/// 40 query heads over 8 KV heads) does not divide it. That layout used to be
/// refused and took the row-at-a-time attention; it now takes the tile, and the
/// logits agree with the fallback within [`MAX_FALLBACK_REL_DELTA`]. The
/// divisible group (qwen3: 16 over 8, group 2) is the control.
fn tiled_versus_untiled(model_file: &str, prompt: &[u32]) {
    let Some(mut model) = load_direct(model_file, 256) else {
        return;
    };
    let tiled = model.prefill(prompt).expect("tiled prefill");
    let stats = model.last_prefill().clone();
    assert!(
        stats.batched,
        "{model_file}: the prompt must run batched, reason {:?}",
        stats.fallback_reason
    );
    model.force_untiled_prefill_attention(true);
    model.reset().expect("reset");
    let untiled = model.prefill(prompt).expect("untiled prefill");
    model.force_untiled_prefill_attention(false);
    let (count, _) = bit_mismatches(&tiled, &untiled);
    let diff = max_abs_diff(&tiled, &untiled);
    let scale = untiled.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel = diff / scale;
    eprintln!(
        "{model_file}: tiled vs per-row attention: {count} bit mismatches, max |diff| {diff:.3e} \
         ({rel:.3e} of max |logit|), argmax {} vs {}",
        argmax(&tiled),
        argmax(&untiled)
    );
    assert_eq!(argmax(&tiled), argmax(&untiled), "{model_file}: argmax");
    assert!(
        rel <= MAX_FALLBACK_REL_DELTA,
        "{model_file}: tiled attention drifted by {rel:.3e} of max |logit|, bound \
         {MAX_FALLBACK_REL_DELTA}"
    );
}

#[test]
fn non_power_of_two_gqa_group_matches_untiled() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let prompt: Vec<u32> = (100..196).collect();
    // group 5, which does not divide the 32-vector tile, then group 2, which does.
    tiled_versus_untiled("granite-4.2-3b.k4.mcf", &prompt);
    tiled_versus_untiled("Qwen3-0.6B.k4.mcf", &prompt);
}

#[test]
fn prefill_rejects_what_it_cannot_run_without_touching_state() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let model_file = "Qwen3-0.6B.mcf";
    let cases = cases_for(model_file);
    let Some(mut model) = load(model_file, &cases) else {
        return;
    };
    assert!(model.prefill(&[]).is_err(), "an empty prompt is an error");
    let too_long = vec![1u32; model.max_context() + 1];
    match model.prefill(&too_long) {
        Err(DeviceError::ContextExceeded { .. }) => {}
        other => panic!("expected ContextExceeded, got {:?}", other.map(|v| v.len())),
    }
    let vocab = u32::try_from(model.vocab_size()).expect("vocab fits u32");
    match model.prefill(&[1, vocab]) {
        Err(DeviceError::TokenOutOfRange { token, .. }) => assert_eq!(token, vocab),
        other => panic!("expected TokenOutOfRange, got {:?}", other.map(|v| v.len())),
    }
    assert_eq!(model.position(), 0, "a rejected prefill must not advance");
}

/// A prompt whose batch scratch does not fit is prefilled in chunks of the rows
/// that do. Every chunk is one batch starting where the previous one ended, so
/// the KV cache and RoPE carry across; only the kernel shapes change with the
/// row count, which is why the logits are held to [`MAX_FALLBACK_REL_DELTA`]
/// rather than to bit equality.
#[test]
fn chunked_prefill_matches_single_shot() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let model_file = "Qwen3-0.6B.k4.mcf";
    let Some(mut model) = load_direct(model_file, 256) else {
        return;
    };
    // 112 rows in chunks of 32: three full chunks and a 16-row tail, which is
    // still enough rows for the tensor-core quant GEMM.
    let rows = 32;
    let prompt: Vec<u32> = (100..212).collect();

    let single = model.prefill(&prompt).expect("single-shot prefill");
    let stats = model.last_prefill().clone();
    assert!(
        stats.batched && stats.chunks == 1 && stats.chunk_rows == prompt.len(),
        "{model_file}: the whole prompt must run as one batch, got {stats:?}"
    );
    let single_next = model
        .forward_token(argmax(&single) as u32)
        .expect("forward after single-shot prefill");

    model.reset().expect("reset");
    model.cap_prefill_batch_rows(rows);
    let chunked = model.prefill(&prompt).expect("chunked prefill");
    let stats = model.last_prefill().clone();
    model.cap_prefill_batch_rows(0);
    assert!(
        stats.batched,
        "{model_file}: the chunk loop must keep the batched path, reason {:?}",
        stats.fallback_reason
    );
    assert_eq!(stats.chunk_rows, rows, "{model_file}: chunk row count");
    assert_eq!(
        stats.chunks,
        prompt.len().div_ceil(rows),
        "{model_file}: chunk count"
    );
    assert_eq!(model.position(), prompt.len(), "a chunked prefill advances");

    let (count, _) = bit_mismatches(&single, &chunked);
    let diff = max_abs_diff(&single, &chunked);
    let scale = single.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel = diff / scale;
    eprintln!(
        "{model_file}: {} rows in {} chunk(s) of {rows} vs single shot: {count} bit mismatches, \
         max |diff| {diff:.3e} ({rel:.3e} of max |logit|), argmax {} vs {}",
        prompt.len(),
        stats.chunks,
        argmax(&single),
        argmax(&chunked)
    );
    assert_eq!(argmax(&single), argmax(&chunked), "{model_file}: argmax");
    assert!(
        rel <= MAX_FALLBACK_REL_DELTA,
        "{model_file}: chunked prefill drifted by {rel:.3e} of max |logit|, bound \
         {MAX_FALLBACK_REL_DELTA}"
    );
    assert_eq!(
        argmax(&single_next),
        argmax(
            &model
                .forward_token(argmax(&chunked) as u32)
                .expect("forward after chunked prefill")
        ),
        "{model_file}: the chunked cache continues into the next forward"
    );
}

/// An allocation failure for the batch scratch hands the prompt to the
/// token-by-token path. The `cudaMalloc` that failed leaves its error in the
/// runtime's last-error slot, and every kernel wrapper returns
/// `cudaGetLastError()`, so without a clear the fallback's first launch
/// reported the allocation's failure and prefill returned that error instead of
/// the prompt's logits. The hook injects a request no device can satisfy, which
/// is the same failure an oversized scratch raises.
#[test]
fn allocation_failure_falls_back_without_a_stale_cuda_error() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let model_file = "Qwen3-0.6B.k4.mcf";
    let Some(mut model) = load_direct(model_file, 256) else {
        return;
    };
    let prompt: Vec<u32> = (100..132).collect();
    let batched = model.prefill(&prompt).expect("batched prefill");
    assert_eq!(model.last_prefill().chunks, 1);

    model.reset().expect("reset");
    model.inject_batch_alloc_failure(true);
    let fallback = model
        .prefill(&prompt)
        .expect("the fallback must run, not report the allocation's error");
    model.inject_batch_alloc_failure(false);
    let stats = model.last_prefill().clone();
    assert!(
        !stats.batched,
        "{model_file}: the injected failure must take the fallback"
    );
    assert_eq!(stats.chunks, 0, "{model_file}: a fallback runs no batch");
    assert_eq!(
        stats.chunk_rows, 0,
        "{model_file}: a fallback sizes no batch"
    );
    let reason = stats
        .fallback_reason
        .clone()
        .expect("a fallback must say why");
    assert!(
        reason.contains("cudaMalloc failed"),
        "{model_file}: the reason must be the allocation's own, got {reason:?}"
    );
    assert_eq!(model.position(), prompt.len(), "the fallback advances");

    let diff = max_abs_diff(&batched, &fallback);
    let scale = batched.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel = diff / scale;
    eprintln!(
        "{model_file}: injected allocation failure, logits vs batched: max |diff| {diff:.3e} \
         ({rel:.3e} of max |logit|), argmax {} vs {}",
        argmax(&batched),
        argmax(&fallback)
    );
    assert_eq!(argmax(&batched), argmax(&fallback), "{model_file}: argmax");
    assert!(
        rel <= MAX_FALLBACK_REL_DELTA,
        "{model_file}: the token-by-token path drifted by {rel:.3e} of max |logit|, bound \
         {MAX_FALLBACK_REL_DELTA}"
    );
}
