//! Parity for the LFM2/LFM3 hybrid (short-conv plus attention) text path.
//!
//! Fixtures come from `/work/apps/mantle-go/tools/lfm-fixtures`, which runs the
//! Go reference's `ForwardToken` for a fixed eight-token prompt and dumps, per
//! model:
//!
//! - `meta.json` plus `hidden.bin`/`logits.bin`: the post-residual hidden state
//!   after the embedding output and every decoder layer, the logits for every
//!   prompt token, and a sixteen-token greedy continuation;
//! - `loader.json`: every tensor the Go loader resolves for every layer.
//!
//! Regenerate with:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/lfm-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures/lfm
//! ```
//!
//! The tests skip when the fixtures or models are absent.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{Instance, Layer};
use serde::Deserialize;

/// A hidden-tap difference above this is a bug, per the port's parity gate.
const HIDDEN_TOLERANCE: f32 = 1e-3;
/// BF16 near-tie logit divergence accepted by STATUS.md. The port is expected
/// to be far closer; the measured figure is printed.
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

#[derive(Deserialize)]
struct LoaderFixture {
    file: String,
    arch: String,
    layer_count: usize,
    hidden_size: usize,
    head_count: usize,
    head_dim: usize,
    max_head_kv: usize,
    max_q_dim: usize,
    max_kv_stride: usize,
    vocab_size: usize,
    reference_count: usize,
    layers: Vec<LayerFixture>,
}

#[derive(Deserialize)]
struct LayerFixture {
    index: usize,
    is_recurrent: bool,
    head_kv: usize,
    head_dim: usize,
    attn_type: String,
    attn_window: usize,
    kv_stride: usize,
    cache_len: usize,
    tensors: Vec<TensorRef>,
}

#[derive(Deserialize, PartialEq, Eq, Debug)]
struct TensorRef {
    field: String,
    name: String,
    dtype: String,
    rows: usize,
    cols: usize,
    stride: usize,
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
                "skip: {} absent; generate with tools/lfm-fixtures in the Go reference",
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
        .join("lfm")
        .join(name)
}

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string()),
    )
}

fn load_instance(name: &str) -> Option<Instance> {
    let meta_path = fixture_dir(name).join("meta.json");
    if !meta_path.exists() {
        eprintln!(
            "skip {name}: {} absent; generate with tools/lfm-fixtures in the Go reference",
            meta_path.display()
        );
        return None;
    }
    let meta: Meta =
        serde_json::from_slice(&std::fs::read(&meta_path).expect("read meta.json")).expect("meta");
    let path = model_dir().join(&meta.model);
    if !path.exists() {
        eprintln!("skip {name}: {} not present", path.display());
        return None;
    }
    Some(load_model(&path, 0, &LoadOptions::default()).expect("load model"))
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

fn run_forward(name: &str, require_exact: bool) {
    let Some(fixture) = Fixture::load(&fixture_dir(name)) else {
        eprintln!("skip: no fixture for {name}");
        return;
    };
    let Some(instance) = load_instance(name) else {
        eprintln!("skip: model for {name} not present");
        return;
    };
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

    assert_eq!(
        got_hidden.len(),
        fixture.hidden.len(),
        "{name}: hidden fixture length"
    );
    let mut per_tap = vec![0.0f32; taps];
    let mut exact = true;
    for (index, (a, b)) in got_hidden.iter().zip(&fixture.hidden).enumerate() {
        let tap = (index / hidden) % taps;
        if a.to_bits() != b.to_bits() {
            exact = false;
        }
        let diff = (a - b).abs();
        if diff > per_tap[tap] {
            per_tap[tap] = diff;
        }
    }
    let mut first_divergent = None;
    for (slot, &diff) in per_tap.iter().enumerate() {
        if diff > 0.0 && first_divergent.is_none() {
            first_divergent = Some((fixture.meta.tap_layers[slot], diff));
        }
    }

    let logits_diff = max_abs_diff(&got_logits, &fixture.logits, "logits");
    if require_exact {
        assert!(
            exact,
            "{name}: hidden states aren't bit-exact: {first_divergent:?}"
        );
        for (i, (a, b)) in got_logits.iter().zip(&fixture.logits).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name} logits[{i}]: {a} != {b}");
        }
    }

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
        "{name} ({}): hidden {}, worst {worst_hidden:.3e}, logits {logits_diff:.3e}, greedy {}",
        fixture.meta.arch,
        if exact { "bit-identical" } else { "differs" },
        if greedy_match { "16/16" } else { "MISMATCH" }
    );
    if let Some((layer, diff)) = first_divergent {
        report.push_str(&format!("; first tap diff at layer {layer}: {diff:.3e}"));
    }
    println!("{report}");
    if !greedy_match {
        println!("  go   {:?}", fixture.meta.greedy);
        println!("  rust {greedy:?}");
    }

    assert_eq!(fixture.meta.layer_count + 1, taps, "{name}: tap count");
    assert!(
        worst_hidden <= HIDDEN_TOLERANCE,
        "{name}: worst hidden difference {worst_hidden:.3e} exceeds {HIDDEN_TOLERANCE:.0e}"
    );
    assert!(
        logits_diff <= LOGIT_TOLERANCE,
        "{name}: logits difference {logits_diff:.3e} exceeds {LOGIT_TOLERANCE:.0e}"
    );
    assert!(greedy_match, "{name}: greedy continuation differs");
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

// ---------------------------------------------------------------------------
// Loader manifest
// ---------------------------------------------------------------------------

fn vec_ref(field: String, vector: &mantle_engine::runtime::LoadedVec) -> TensorRef {
    TensorRef {
        field,
        name: vector.name.clone(),
        dtype: format!("{}", vector.dtype),
        rows: 1,
        cols: vector.values.len(),
        stride: vector.values.len(),
    }
}

fn weight_ref(field: String, weight: &mantle_engine::runtime::Weight) -> TensorRef {
    TensorRef {
        field,
        name: weight.name().to_string(),
        dtype: format!("{}", weight.mat().dtype),
        rows: weight.rows(),
        cols: weight.cols(),
        stride: weight.stride(),
    }
}

fn layer_tensors(layer: &Layer) -> Vec<TensorRef> {
    let index = layer.index;
    let field = |name: &str| format!("layers.{index}.{name}");
    let mut out = Vec::new();
    out.push(vec_ref(field("attn_norm"), &layer.attn_norm));
    if let Some(norm) = &layer.post_attn_norm {
        out.push(vec_ref(field("post_attn_norm"), norm));
    }
    out.push(vec_ref(field("ffn_norm"), &layer.ffn_norm));
    if let Some(norm) = &layer.post_ffn_norm {
        out.push(vec_ref(field("post_ffn_norm"), norm));
    }
    if !layer.is_recurrent {
        if let Some(norm) = &layer.attn_q_norm {
            out.push(vec_ref(field("attn_q_norm"), norm));
        }
        if let Some(norm) = &layer.attn_k_norm {
            out.push(vec_ref(field("attn_k_norm"), norm));
        }
        if let Some(wq) = &layer.wq {
            out.push(weight_ref(field("wq"), wq));
        }
        if let Some(wk) = &layer.wk {
            out.push(weight_ref(field("wk"), wk));
        }
        if let Some(wv) = &layer.wv {
            out.push(weight_ref(field("wv"), wv));
        }
        if let Some(wo) = &layer.wo {
            out.push(weight_ref(field("wo"), wo));
        }
        for (name, bias) in [
            ("wq_bias", layer.wq_bias.as_ref()),
            ("wk_bias", layer.wk_bias.as_ref()),
            ("wv_bias", layer.wv_bias.as_ref()),
        ] {
            if let Some(bias) = bias {
                out.push(vec_ref(field(name), bias));
            }
        }
        if let Some(gate) = &layer.attn_gate {
            out.push(weight_ref(field("attn_gate"), gate));
        }
    }
    out.push(weight_ref(field("ffn_gate"), &layer.ffn_gate));
    out.push(weight_ref(field("ffn_down"), &layer.ffn_down));
    out.push(weight_ref(field("ffn_up"), &layer.ffn_up));
    if layer.is_recurrent {
        let conv = layer.short_conv.as_ref().expect("recurrent short-conv");
        out.push(TensorRef {
            field: field("short_conv_kernel"),
            name: conv.kernel.name.clone(),
            dtype: "f32".to_string(),
            rows: conv.kernel.rows,
            cols: conv.kernel.cols,
            stride: conv.kernel.cols,
        });
        out.push(weight_ref(field("short_conv_in_proj"), &conv.in_proj));
        out.push(weight_ref(field("short_conv_out_proj"), &conv.out_proj));
    }
    out
}

fn compare_loader(name: &str) {
    let dir = fixture_dir(name);
    let Some(text) = std::fs::read_to_string(dir.join("loader.json")).ok() else {
        eprintln!("skip: no loader fixture for {name}");
        return;
    };
    let expected: LoaderFixture = serde_json::from_str(&text).expect("parse loader.json");
    let Some(instance) = load_instance(name) else {
        eprintln!("skip: model for {name} not present");
        return;
    };

    let cfg = &instance.config;
    assert_eq!(expected.file, format!("{name}.mcf"), "{name}: file");
    assert_eq!(expected.arch, cfg.arch, "{name}: arch");
    assert_eq!(
        expected.layer_count,
        instance.layers.len(),
        "{name}: layer count"
    );
    assert_eq!(
        expected.hidden_size, cfg.embedding_length,
        "{name}: hidden size"
    );
    assert_eq!(expected.head_count, cfg.head_count, "{name}: head count");
    assert_eq!(expected.head_dim, cfg.head_dim, "{name}: head dim");
    assert_eq!(expected.max_head_kv, instance.max_head_kv, "{name}: max kv");
    assert_eq!(expected.max_q_dim, instance.max_q_dim, "{name}: max q dim");
    assert_eq!(
        expected.max_kv_stride, instance.max_kv_stride,
        "{name}: max kv stride"
    );
    assert_eq!(expected.vocab_size, cfg.vocab_size, "{name}: vocab");

    let mut references = 0usize;
    for (index, want) in expected.layers.iter().enumerate() {
        let got = &instance.layers[index];
        assert_eq!(want.index, got.index, "{name}: layer {index} index");
        assert_eq!(
            want.is_recurrent, got.is_recurrent,
            "{name}: layer {index} recurrent"
        );
        assert_eq!(want.head_kv, got.head_kv, "{name}: layer {index} head_kv");
        assert_eq!(
            want.head_dim, got.head_dim,
            "{name}: layer {index} head_dim"
        );
        assert_eq!(
            want.attn_type, got.attn_type,
            "{name}: layer {index} attn_type"
        );
        assert_eq!(
            want.attn_window, got.attn_window,
            "{name}: layer {index} attn_window"
        );
        assert_eq!(
            want.kv_stride,
            got.attn_cache.kv_stride(),
            "{name}: layer {index} kv_stride"
        );
        assert_eq!(
            want.cache_len,
            got.attn_cache.cache_len(),
            "{name}: layer {index} cache_len"
        );

        let tensors = layer_tensors(got);
        assert_eq!(
            want.tensors.len(),
            tensors.len(),
            "{name}: layer {index} tensor count"
        );
        for (slot, (a, b)) in want.tensors.iter().zip(&tensors).enumerate() {
            assert_eq!(
                a, b,
                "{name}: layer {index} tensor {slot} ({}) differs",
                a.field
            );
        }
        references += tensors.len();
    }
    assert_eq!(
        expected.reference_count, references,
        "{name}: reference count"
    );
    println!("{name} loader: {references} tensor references match");
}

/// Go's `Reset` zeroes the short-conv state (it reads it before any store on a
/// new sequence) but leaves the KV caches alone. The port must do the same.
#[test]
fn reset_zeroes_shortconv_state() {
    let Some(fixture) = Fixture::load(&fixture_dir("LFM3-1.7B")) else {
        return;
    };
    let Some(instance) = load_instance("LFM3-1.7B") else {
        return;
    };
    let mut model = Model::new(instance).expect("build forward model");
    for &tok in fixture.meta.prompt.iter().take(4) {
        model.forward_token(tok).expect("forward prompt token");
    }
    let dirtied = model.instance().layers.iter().any(|layer| {
        layer
            .short_conv
            .as_ref()
            .is_some_and(|conv| conv.state.iter().any(|&value| value != 0.0))
    });
    assert!(
        dirtied,
        "short-conv state should be non-zero after forwarding"
    );

    model.reset();
    assert_eq!(model.position(), 0);
    for layer in &model.instance().layers {
        if let Some(conv) = &layer.short_conv {
            assert!(
                conv.state.iter().all(|&value| value == 0.0),
                "layer {} short-conv state was not zeroed",
                layer.index
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn lfm3_loader_matches_go() {
    compare_loader("LFM3-1.7B");
}

#[test]
fn lfm2_loader_matches_go() {
    compare_loader("LFM2.5-1.2B-Instruct");
}

#[test]
fn lfm3_forward_matches_go() {
    run_forward("LFM3-1.7B", false);
}

#[test]
fn lfm2_forward_matches_go() {
    run_forward("LFM2.5-1.2B-Instruct", false);
}

#[test]
fn packed4_lfm_forward_matches_go() {
    run_forward("LFM3-1.7B.k4", true);
    run_forward("LFM2.5-1.2B-Instruct.k4", true);
}

#[test]
#[ignore = "timing test, run with --ignored --nocapture"]
fn lfm3_decode_tokens_per_second() {
    let Some(fixture) = Fixture::load(&fixture_dir("LFM3-1.7B")) else {
        return;
    };
    let Some(instance) = load_instance("LFM3-1.7B") else {
        return;
    };
    let mut model = Model::new(instance).expect("build forward model");
    let token = fixture.meta.prompt[0];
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
        "LFM3-1.7B decode: {:.2} tok/s ({:.2} ms/token)",
        STEPS as f64 / elapsed,
        elapsed * 1000.0 / STEPS as f64
    );
}
