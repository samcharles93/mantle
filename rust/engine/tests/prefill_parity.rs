//! Bit-exact parity for the batched prefill path.
//!
//! Fixtures come from `/work/apps/mantle-go/tools/prefill-fixtures`, which runs
//! the Go reference's `PrefillTokens` for Qwen3-0.6B (bf16 and k4),
//! MiniCPM5-2B and LFM3-1.7B at prompt lengths 1, 2, 7, 17, 64 and 257. Every
//! case dumps the final logits, the K/V rows at one decoy position and the last
//! position, and a sixteen-token greedy continuation.
//!
//! Regenerate with:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/prefill-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures/prefill
//! ```
//!
//! The tests skip when the fixtures or models are absent, like the other
//! fixture-driven suites in this workspace.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::{ForwardConfig, Model};
use mantle_engine::loader::{LoadOptions, load_model};
use serde::Deserialize;

#[derive(Deserialize)]
struct Root {
    models: Vec<String>,
    lengths: Vec<usize>,
}

#[derive(Deserialize)]
struct Meta {
    model: String,
    arch: String,
    prompt: Vec<i32>,
    vocab: usize,
    hidden: usize,
    layer_count: usize,
    decoy_pos: usize,
    last_pos: usize,
    kv_stride: Vec<usize>,
    cache_len: Vec<usize>,
    batch_matches_sequential: bool,
    greedy: Vec<i32>,
    logits_file: String,
    kv_file: String,
}

struct Fixture {
    meta: Meta,
    logits: Vec<f32>,
    kv: Vec<f32>,
}

impl Fixture {
    fn load(dir: &Path) -> Option<Self> {
        let meta_path = dir.join("meta.json");
        if !meta_path.exists() {
            eprintln!(
                "skip: {} absent; generate with tools/prefill-fixtures in the Go reference",
                meta_path.display()
            );
            return None;
        }
        let meta: Meta =
            serde_json::from_slice(&std::fs::read(&meta_path).expect("read meta.json"))
                .expect("parse meta.json");
        let logits = read_f32(&dir.join(&meta.logits_file));
        let kv = read_f32(&dir.join(&meta.kv_file));
        Some(Self { meta, logits, kv })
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

/// Corpus metadata for the prefill fixtures, or a printed reason when the
/// generated set is absent.
fn load_root() -> Option<Root> {
    let root_path = fixture_root().join("meta.json");
    if !root_path.exists() {
        eprintln!(
            "skip: {} absent; generate with tools/prefill-fixtures in the Go reference",
            root_path.display()
        );
        return None;
    }
    Some(
        serde_json::from_slice(&std::fs::read(&root_path).expect("read root meta"))
            .expect("root meta"),
    )
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/prefill")
}

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string()),
    )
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

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}[{i}]: {a} != {b}");
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "max_abs_diff length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// The K/V rows at both captured positions, in the fixture's layer order.
fn capture_kv(model: &Model, meta: &Meta) -> Vec<f32> {
    let mut out = Vec::new();
    for (index, layer) in model.instance().layers.iter().enumerate() {
        let cache = &layer.attn_cache;
        if cache.kv_stride() == 0 || cache.cache_len() == 0 {
            continue;
        }
        assert_eq!(
            cache.kv_stride(),
            meta.kv_stride[index],
            "kv stride layer {index}"
        );
        assert_eq!(
            cache.cache_len(),
            meta.cache_len[index],
            "cache len layer {index}"
        );
        let k = cache.k_f32().expect("f32 cache");
        let v = cache.v_f32().expect("f32 cache");
        for &pos in &[meta.decoy_pos, meta.last_pos] {
            let slot = (pos % cache.cache_len()) * cache.kv_stride();
            out.extend_from_slice(&k[slot..slot + cache.kv_stride()]);
            out.extend_from_slice(&v[slot..slot + cache.kv_stride()]);
        }
    }
    out
}

fn run_case(model: &mut Model, fixture: &Fixture, label: &str) {
    let meta = &fixture.meta;
    let logits = model.prefill(&meta.prompt).expect("prefill");
    assert_bits(&logits, &fixture.logits, &format!("{label} logits"));
    assert_bits(
        &capture_kv(model, meta),
        &fixture.kv,
        &format!("{label} kv"),
    );

    let mut cur = logits;
    let mut greedy = Vec::with_capacity(meta.greedy.len());
    for _ in 0..meta.greedy.len() {
        let id = argmax(&cur);
        greedy.push(id);
        cur = model.forward_token(id).expect("greedy forward");
    }
    assert_eq!(greedy, meta.greedy, "{label} greedy continuation");
}

/// Load each model once and replay every generated case, printing one line per
/// prompt length. Returns the number of cases checked.
fn replay_all() -> usize {
    let Some(root) = load_root() else {
        return 0;
    };
    let mut checked = 0usize;
    for name in &root.models {
        let stem = name.trim_end_matches(".mcf");
        let model_path = model_dir().join(name);
        if !model_path.exists() {
            eprintln!("skip {name}: {} not present", model_path.display());
            continue;
        }
        let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
        let mut model = Model::new(instance).expect("build forward model");
        for &length in &root.lengths {
            let dir = fixture_root().join(stem).join(length.to_string());
            let Some(fixture) = Fixture::load(&dir) else {
                continue;
            };
            model.reset();
            let label = format!("{stem} len {length}");
            run_case(&mut model, &fixture, &label);
            let stats = model.prefill_stats();
            println!(
                "{label} ({}): logits+kv+greedy match; batched={} chunks={} go_batch_matches_sequential={}",
                fixture.meta.arch,
                stats.batched,
                stats.chunks,
                fixture.meta.batch_matches_sequential
            );
            assert_eq!(fixture.meta.model, *name);
            assert_eq!(fixture.meta.vocab, model.vocab_size());
            assert_eq!(fixture.meta.layer_count, model.instance().layers.len());
            assert_eq!(
                fixture.meta.hidden,
                model.instance().config.embedding_length
            );
            checked += 1;
        }
    }
    checked
}

#[test]
fn prefill_matches_go_bit_for_bit() {
    let checked = replay_all();
    if checked == 0 {
        println!("prefill fixtures absent; skipping");
    }
}

/// A prefill must leave the model structurally where the per-token loop
/// would: same position, same cache lengths and same short-conv state. The
/// numeric contents are bit-exact wherever the batched kernels are exact; on
/// BF16 weights longer than the 16-row small-batch threshold, Go's own batched
/// path already differs from its token-by-token path in the last bits (see the
/// report), so the port keeps that difference and this test pins it below the
/// documented BF16 noise floor.
#[test]
fn prefill_state_equals_token_by_token() {
    let Some(root) = load_root() else {
        return;
    };
    let mut checked = 0usize;
    for name in &root.models {
        let stem = name.trim_end_matches(".mcf");
        let model_path = model_dir().join(name);
        if !model_path.exists() {
            eprintln!("skip {name}: {} not present", model_path.display());
            continue;
        }
        for &length in &[7usize, 17, 64, 257] {
            let dir = fixture_root().join(stem).join(length.to_string());
            let Some(fixture) = Fixture::load(&dir) else {
                continue;
            };
            let batched_instance =
                load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
            let mut batched = Model::new(batched_instance).expect("model");
            let token_instance =
                load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
            let mut per_token = Model::new(token_instance).expect("model");

            let a = batched.prefill(&fixture.meta.prompt).expect("prefill");
            let mut b = Vec::new();
            for &tok in &fixture.meta.prompt {
                b = per_token.forward_token(tok).expect("forward");
            }
            let logits_diff = max_abs_diff(&a, &b);
            assert_eq!(batched.position(), per_token.position());
            assert_eq!(argmax(&a), argmax(&b), "first greedy token");
            let mut kv_diff = 0.0f32;
            for (index, (la, lb)) in batched
                .instance()
                .layers
                .iter()
                .zip(&per_token.instance().layers)
                .enumerate()
            {
                assert_eq!(
                    la.attn_cache.k_f32().map(<[f32]>::len),
                    lb.attn_cache.k_f32().map(<[f32]>::len),
                    "{stem} len {length} layer {index} cache length"
                );
                kv_diff = kv_diff.max(max_abs_diff(
                    la.attn_cache.k_f32().unwrap_or(&[]),
                    lb.attn_cache.k_f32().unwrap_or(&[]),
                ));
                kv_diff = kv_diff.max(max_abs_diff(
                    la.attn_cache.v_f32().unwrap_or(&[]),
                    lb.attn_cache.v_f32().unwrap_or(&[]),
                ));
                match (&la.short_conv, &lb.short_conv) {
                    (Some(ca), Some(cb)) => {
                        assert_eq!(ca.state.len(), cb.state.len());
                        kv_diff = kv_diff.max(max_abs_diff(&ca.state, &cb.state));
                    }
                    (None, None) => {}
                    _ => panic!("{stem} len {length} layer {index} shortconv presence"),
                }
            }
            println!(
                "{stem} len {length}: logits max|diff| {logits_diff:.3e}, state max|diff| {kv_diff:.3e}"
            );
            // The only accepted difference is Go's own BF16 kernel-threshold
            // noise. Quantized kernels and short prompts are bit-exact.
            assert!(
                logits_diff <= 0.02 && kv_diff <= 0.02,
                "{stem} len {length}: batched state differs from token-by-token by {logits_diff:.3e}/{kv_diff:.3e}"
            );
            checked += 1;
        }
    }
    if checked == 0 {
        println!("prefill fixtures absent; skipping");
    }
}

/// Chunking follows Go's kernel threshold: every chunk above 16 rows takes the
/// same tiled GEMM, so chunks that stay above the threshold agree bit for bit;
/// quantized weights are chunk-invariant at every size. The 16-row BF16
/// threshold is Go's own non-invariance, reported rather than hidden.
#[test]
fn chunk_size_invariance_follows_the_go_kernel_threshold() {
    let Some(root) = load_root() else {
        return;
    };
    // The 2B model is not needed to prove chunk independence of the dispatcher.
    let models: Vec<&String> = root
        .models
        .iter()
        .filter(|name| !name.contains("MiniCPM5-2B.mcf"))
        .collect();
    let mut checked = 0usize;
    for name in models {
        let stem = name.trim_end_matches(".mcf");
        let model_path = model_dir().join(name);
        if !model_path.exists() {
            eprintln!("skip {name}: {} not present", model_path.display());
            continue;
        }
        let quantized = stem.contains(".k4") || stem.contains(".q8");
        for &length in &[17usize, 64, 257] {
            let dir = fixture_root().join(stem).join(length.to_string());
            let Some(fixture) = Fixture::load(&dir) else {
                continue;
            };
            let mut sizes: Vec<usize> = if quantized {
                vec![1, 2, 7, 16, 64, 4096]
            } else {
                // Every chunk stays above SMALL_BATCH_MAX_ROWS.
                let all_gemm = match length {
                    17 => 17,
                    64 => 32,
                    257 => 86,
                    _ => length,
                };
                vec![all_gemm, 4096]
            };
            sizes.sort_unstable();
            sizes.dedup();
            let mut results = Vec::new();
            for &chunk in &sizes {
                let instance =
                    load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
                let config = ForwardConfig {
                    prefill_max_batch: chunk,
                    ..ForwardConfig::default()
                };
                let mut model = Model::with_config(instance, config).expect("model");
                let logits = model.prefill(&fixture.meta.prompt).expect("prefill");
                let kv = capture_kv(&model, &fixture.meta);
                results.push((chunk, logits, kv));
            }
            let (_, want_logits, want_kv) = &results[0];
            for (chunk, got_logits, got_kv) in &results[1..] {
                assert_bits(
                    got_logits,
                    want_logits,
                    &format!("{stem} len {length} chunk {chunk} logits"),
                );
                assert_bits(
                    got_kv,
                    want_kv,
                    &format!("{stem} len {length} chunk {chunk} kv"),
                );
            }

            // Same chunking twice is deterministic.
            let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
            let mut model = Model::new(instance).expect("model");
            let first = model.prefill(&fixture.meta.prompt).expect("prefill");
            model.reset();
            let second = model.prefill(&fixture.meta.prompt).expect("prefill");
            assert_bits(&first, &second, &format!("{stem} len {length} repeat"));

            // Report the BF16 threshold's effect, which is Go's, not a port
            // artefact. Quantized kernels are expected to be identical.
            if !quantized && length == 17 {
                let instance =
                    load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
                let config = ForwardConfig {
                    prefill_max_batch: 1,
                    ..ForwardConfig::default()
                };
                let mut small = Model::with_config(instance, config).expect("model");
                let small_logits = small.prefill(&fixture.meta.prompt).expect("prefill");
                let diff = max_abs_diff(&small_logits, &results[0].1);
                println!(
                    "{stem}: chunk 1 vs 17 at len 17, max|diff| {diff:.3e} (Go's 16-row BF16 threshold)"
                );
                assert_eq!(argmax(&small_logits), argmax(&results[0].1));
            }
            checked += 1;
        }
    }
    if checked == 0 {
        println!("prefill fixtures absent; skipping");
    }
}

/// The gate must fall back to the exact per-token path and report it.
#[test]
fn disabled_batch_falls_back_exactly() {
    let Some(root) = load_root() else {
        return;
    };
    let Some(name) = root.models.first() else {
        return;
    };
    let model_path = model_dir().join(name);
    if !model_path.exists() {
        eprintln!("skip {name}: {} not present", model_path.display());
        return;
    }
    let dir = fixture_root()
        .join(name.trim_end_matches(".mcf"))
        .join("17");
    let Some(fixture) = Fixture::load(&dir) else {
        return;
    };

    let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let config = ForwardConfig {
        prefill_enabled: false,
        ..ForwardConfig::default()
    };
    let mut model = Model::with_config(instance, config).expect("model");
    let logits = model.prefill(&fixture.meta.prompt).expect("prefill");
    assert!(!model.prefill_stats().batched);
    assert!(model.prefill_stats().fallback_reason.is_some());
    assert_eq!(model.prefill_fallback_count(), 1);

    let reference_instance =
        load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let mut reference = Model::new(reference_instance).expect("model");
    let mut want = Vec::new();
    for &tok in &fixture.meta.prompt {
        want = reference.forward_token(tok).expect("forward");
    }
    assert_bits(&logits, &want, "fallback logits");
    assert_bits(
        &capture_kv(&model, &fixture.meta),
        &capture_kv(&reference, &fixture.meta),
        "fallback kv",
    );

    // One token never needs a batch and must take the same fallback.
    let instance = load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let mut model = Model::new(instance).expect("model");
    let logits = model.prefill(&fixture.meta.prompt[..1]).expect("prefill");
    let reference_instance =
        load_model(&model_path, 0, &LoadOptions::default()).expect("load model");
    let mut reference = Model::new(reference_instance).expect("model");
    let want = reference
        .forward_token(fixture.meta.prompt[0])
        .expect("forward");
    assert_bits(&logits, &want, "single-token prefill");
    assert!(!model.prefill_stats().batched);
    assert_eq!(logits.len(), fixture.meta.vocab);
    assert_eq!(model.prefill_fallback_count(), 1);
}

#[test]
#[ignore = "timing test, run with --ignored --nocapture"]
fn prompt_tokens_per_second() {
    let models = ["Qwen3-0.6B.mcf", "LFM3-1.7B.mcf"];
    for name in models {
        let path = model_dir().join(name);
        if !path.exists() {
            eprintln!("skip {name}: {} not present", path.display());
            continue;
        }
        let dir = fixture_root()
            .join(name.trim_end_matches(".mcf"))
            .join("257");
        let Some(fixture) = Fixture::load(&dir) else {
            continue;
        };
        for (label, config) in [
            (
                "token-by-token",
                ForwardConfig {
                    prefill_enabled: false,
                    ..ForwardConfig::default()
                },
            ),
            ("batched", ForwardConfig::default()),
        ] {
            let instance = load_model(&path, 0, &LoadOptions::default()).expect("load model");
            let mut model = Model::with_config(instance, config).expect("model");
            // Warm the caches and the rayon pool.
            model.prefill(&fixture.meta.prompt).expect("warmup");
            model.reset();
            const TRIES: usize = 3;
            let mut best = f64::MAX;
            for _ in 0..TRIES {
                model.reset();
                let start = std::time::Instant::now();
                model.prefill(&fixture.meta.prompt).expect("prefill");
                best = best.min(start.elapsed().as_secs_f64());
            }
            let tps = fixture.meta.prompt.len() as f64 / best;
            println!(
                "{name} {label}: {} tokens in {:.3}s = {tps:.2} tok/s",
                fixture.meta.prompt.len(),
                best
            );
        }
    }
}
