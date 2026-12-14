//! Batched prefill gates on the device model.
//!
//! Without a CUDA device or a container the tests print why they skipped.

// Model-loading tests: run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use mantle_cuda::{
    Cuda, DeviceError, DeviceKvType, DeviceModel, DeviceOptions, Int8Decode, MmaTerms,
};
use mantle_testkit::{argmax, max_abs_diff};

const MODEL_DIR: &str = "/work/models/mcf";
/// Bound on max |logit delta| / max |logit| between the tiled prefill attention
/// and the per-row fallbacks. Measured 5.8e-5 (max |delta| 1.47e-3 against max
/// |logit| 25.3, 127975 of 151936 logits differing in bits) on the ring prompt,
/// LFM3-1.7B.q8, RTX 3050 Laptop, release.
const MAX_FALLBACK_REL_DELTA: f32 = 1e-3;

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping prefill device tests: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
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

fn model_path(model_file: &str) -> PathBuf {
    let dir = std::env::var("MANTLE_MODEL_DIR").unwrap_or_else(|_| MODEL_DIR.to_string());
    Path::new(&dir).join(model_file)
}

/// The per-row attention fallbacks (`BatchRows` and `PerRow`) are held to the
/// tiled result: the same argmax and logits within [`MAX_FALLBACK_REL_DELTA`],
/// the f32 reassociation the two kernels differ by.
#[test]
fn untiled_attention_fallbacks_agree_with_tiled() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let model_file = "LFM3-1.7B.q8.mcf";
    let Some(mut model) = load_direct(model_file, 512) else {
        return;
    };
    // 328 tokens cross LFM3's 256-slot sliding-window ring.
    let prompt: Vec<u32> = (100..428).collect();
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
    load_direct_with(model_file, max_context, MmaTerms::Two)
}

fn load_direct_with(model_file: &str, max_context: usize, terms: MmaTerms) -> Option<DeviceModel> {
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
    let Some(mut model) = load_direct(model_file, 256) else {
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

/// Bound on max |logit delta| / max |logit| between the default single-term
/// GEMM and the exact two-term split on the same batched path. Measured
/// 1.68e-2 on Qwen3-0.6B.k4 with a 200-token prompt, RTX 3050 Laptop, release;
/// the bound adds about half for other prompts. The shifted-prompt control,
/// which must sit far above it, measures 5.1e-1.
const MAX_SINGLE_TERM_REL_DELTA: f32 = 2.5e-2;

#[test]
fn single_term_prefill_stays_near_two_term() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let model_file = "Qwen3-0.6B.k4.mcf";
    let prompt: Vec<u32> = (100..300).collect();
    let shifted: Vec<u32> = (101..301).collect();
    let (exact, wrong) = {
        let Some(mut model) = load_direct_with(model_file, 512, MmaTerms::Two) else {
            return;
        };
        let exact = model.prefill(&prompt).expect("two-term prefill");
        model.reset().expect("reset");
        (exact, model.prefill(&shifted).expect("shifted prefill"))
    };
    let Some(mut model) = load_direct_with(model_file, 512, MmaTerms::One) else {
        return;
    };
    let single = model.prefill(&prompt).expect("single-term prefill");
    assert!(
        model.last_prefill().batched,
        "{model_file}: the prompt must run batched"
    );
    let scale = exact.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel = max_abs_diff(&exact, &single) / scale;
    let wrong_rel = max_abs_diff(&exact, &wrong) / scale;
    eprintln!(
        "{model_file}: single vs two-term logits {rel:.3e} of max |logit| (shifted-prompt control \
         {wrong_rel:.3e}), argmax {} vs {}",
        argmax(&exact),
        argmax(&single)
    );
    assert_eq!(argmax(&exact), argmax(&single), "{model_file}: argmax");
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

/// Inkling's attention adds per-row sinks and a relative-position bias, and
/// its looped prefill takes the tiled kernels for it (head_dim 128, 24 heads
/// over 8 KV heads). The tiny Inkling fixture's head_dim of 16 is below every
/// tiled kernel, so only the real container reaches this path.
///
/// Inkling's looped stack amplifies a reassociation far more than LFM3's: the
/// per-row batch kernel and token-by-token decode already differ by about
/// 1.3e-2 of max |logit|. So the tiled logits are held to that gap rather than
/// to [`MAX_FALLBACK_REL_DELTA`]: no farther from decode than the per-row path
/// is, with the same argmax, on both caches and over two chunks so the second
/// reads the first from the cache. They must not be bit-identical to the
/// per-row logits, which shows the tile ran, and a prompt one token shorter
/// misses by far more.
#[test]
fn inkling_biased_attention_takes_the_tile_and_agrees_with_per_row() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let model_file = "Inkling-2-Mini.nvfp4-tq64-q8.mcf";
    let path = model_path(model_file);
    if !path.exists() {
        mantle_testkit::skip!("skipping {model_file}: {} does not exist", path.display());
        return;
    }
    // 300 tokens: a 256-row chunk, then 44 rows over it.
    let prompt: Vec<u32> = (1000..1300).collect();
    for kv_type in [DeviceKvType::F16, DeviceKvType::Q8] {
        let Some(cuda) = device_or_skip() else { return };
        let options = DeviceOptions {
            max_context: 512,
            kv_type,
            host_routed_experts: true,
            graph_replay: false,
            ..DeviceOptions::default()
        };
        let mut model = match DeviceModel::load(cuda, &path, &options) {
            Ok(model) => model,
            Err(DeviceError::InsufficientVram { needed, free, .. }) => {
                eprintln!(
                    "{model_file}: DEFERRED, needs {} MiB and {} MiB are free",
                    needed / 1048576,
                    free / 1048576,
                );
                return;
            }
            Err(other) => panic!("load {model_file}: {other}"),
        };
        let tiled = model.prefill(&prompt).expect("tiled prefill");
        assert_eq!(model.last_prefill().chunks, 2, "{kv_type:?}: two chunks");
        model.reset().expect("reset");
        let shorter = model
            .prefill(&prompt[..prompt.len() - 1])
            .expect("shorter prefill");
        model.reset().expect("reset");
        let mut decoded = Vec::new();
        for &token in &prompt {
            decoded = model.forward_token(token).expect("decode");
        }
        model.force_untiled_prefill_attention(true);
        model.reset().expect("reset");
        let untiled = model.prefill(&prompt).expect("untiled prefill");

        let scale = decoded.iter().fold(0f32, |m, v| m.max(v.abs()));
        let tiled_gap = max_abs_diff(&tiled, &decoded) / scale;
        let untiled_gap = max_abs_diff(&untiled, &decoded) / scale;
        let wrong = max_abs_diff(&shorter, &decoded) / scale;
        let (count, _) = bit_mismatches(&tiled, &untiled);
        eprintln!(
            "Inkling {kv_type:?}: from decode, tiled {tiled_gap:.3e} and per-row \
             {untiled_gap:.3e} of max |logit| ({count} tiled/per-row bit mismatches); one \
             token shorter {wrong:.3e}; argmax {} {} {}",
            argmax(&tiled),
            argmax(&untiled),
            argmax(&decoded)
        );
        assert!(count > 0, "{kv_type:?}: the tiled path did not run");
        assert_eq!(
            argmax(&tiled),
            argmax(&decoded),
            "{kv_type:?}: tiled argmax"
        );
        assert_eq!(
            argmax(&untiled),
            argmax(&decoded),
            "{kv_type:?}: per-row argmax"
        );
        assert!(
            tiled_gap <= 1.25 * untiled_gap,
            "{kv_type:?}: tiled {tiled_gap:.3e} from decode, per-row {untiled_gap:.3e}"
        );
        assert!(
            wrong > 10.0 * untiled_gap,
            "{kv_type:?}: a shorter prompt moved the logits only {wrong:.3e}"
        );
    }
}
