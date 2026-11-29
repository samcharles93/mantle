//! End-to-end parity for the Gemma 3 and Gemma 4 text decoders.
//!
//! Fixtures come from `/work/apps/mantle-go/tools/gemma-fixtures`, which:
//!
//! - writes `loader.json`: every tensor the Go loader attaches, the per-layer
//!   attention configuration, and the Gemma 4 per-layer input model;
//! - runs the Go `ForwardToken` for a fixed eight-token prompt and dumps the
//!   post-residual hidden state after the embedding output and every decoder
//!   layer, the logits for every prompt token, the f32 KV cache at positions 0
//!   and 1 for every layer, and a sixteen-token greedy continuation.
//!
//! Regenerate with:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/gemma-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures/gemma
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
use mantle_engine::runtime::{Instance, Layer, LoadedVec, Weight};
use serde::Deserialize;

const MODELS: &[&str] = &[
    "gemma-3-270m-it",
    "functiongemma-270m-it",
    "gemma-4-E2B-it",
    "gemma-4-E4B-it",
    "gemma-3-270m-it.k4",
    "gemma-4-E2B-it.q8",
    "gemma-4-E2B-it.k4",
];

const GEMMA3: &[&str] = &["gemma-3-270m-it", "functiongemma-270m-it"];
const GEMMA3_QUANT: &[&str] = &["gemma-3-270m-it.k4"];
const GEMMA4: &[&str] = &["gemma-4-E2B-it", "gemma-4-E4B-it"];
const GEMMA4_QUANT: &[&str] = &["gemma-4-E2B-it.q8", "gemma-4-E2B-it.k4"];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/gemma")
}

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string()),
    )
}

fn load_instance(name: &str) -> Option<Instance> {
    let path = model_dir().join(format!("{name}.mcf"));
    if !path.exists() {
        eprintln!("skip {name}: {} not present", path.display());
        return None;
    }
    Some(load_model(&path, 0, &LoadOptions::default()).expect("load model"))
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

// ---------------------------------------------------------------------------
// Forward fixtures
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Meta {
    arch: String,
    prompt: Vec<i32>,
    layer_count: usize,
    tap_layers: Vec<i32>,
    hidden: usize,
    vocab: usize,
    greedy: Vec<i32>,
    hidden_file: String,
    logits_file: String,
    kv_file: String,
    kv: Vec<KvMeta>,
}

#[derive(Deserialize)]
struct KvMeta {
    layer: usize,
    stride: usize,
    cache_len: usize,
    present: bool,
    offset: i64,
    float32s: usize,
}

struct Fixture {
    meta: Meta,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    kv: Vec<f32>,
}

impl Fixture {
    fn load(dir: &Path) -> Option<Self> {
        let meta_path = dir.join("meta.json");
        if !meta_path.exists() {
            eprintln!(
                "skip: {} absent; generate with tools/gemma-fixtures in the Go reference",
                meta_path.display()
            );
            return None;
        }
        let meta: Meta =
            serde_json::from_slice(&std::fs::read(&meta_path).expect("read meta.json"))
                .expect("parse meta.json");
        let hidden = read_f32(&dir.join(&meta.hidden_file));
        let logits = read_f32(&dir.join(&meta.logits_file));
        let kv = read_f32(&dir.join(&meta.kv_file));
        Some(Self {
            meta,
            hidden,
            logits,
            kv,
        })
    }
}

fn run_forward(name: &str) {
    let Some(fixture) = Fixture::load(&fixture_root().join(name)) else {
        eprintln!("skip: no forward fixture for {name}");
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
    assert_eq!(
        fixture.logits.len(),
        prompt.len() * fixture.meta.vocab,
        "{name}: logits fixture length"
    );

    // Compare bit for bit, reporting the first tap that differs and its
    // maximum absolute difference.
    let mut per_tap = vec![0.0f32; taps];
    let mut first_mismatch: Option<(usize, usize)> = None;
    for (index, (a, b)) in got_hidden.iter().zip(&fixture.hidden).enumerate() {
        let slot = (index / hidden) % taps;
        let diff = (a - b).abs();
        if diff > per_tap[slot] {
            per_tap[slot] = diff;
        }
        if a.to_bits() != b.to_bits() && first_mismatch.is_none() {
            first_mismatch = Some((slot, index));
        }
    }
    let mut first_logit_mismatch: Option<usize> = None;
    let mut logits_diff = 0.0f32;
    for (index, (a, b)) in got_logits.iter().zip(&fixture.logits).enumerate() {
        let diff = (a - b).abs();
        if diff > logits_diff {
            logits_diff = diff;
        }
        if a.to_bits() != b.to_bits() && first_logit_mismatch.is_none() {
            first_logit_mismatch = Some(index);
        }
    }

    // KV cache at positions 0 and 1, for every layer.
    let mut kv_mismatch: Option<(usize, usize, f32)> = None;
    for entry in &fixture.meta.kv {
        let cache = &model.instance().layers[entry.layer].attn_cache;
        assert_eq!(
            entry.stride,
            cache.kv_stride(),
            "{name}: layer {} kv stride",
            entry.layer
        );
        assert_eq!(
            entry.cache_len,
            cache.cache_len(),
            "{name}: layer {} cache length",
            entry.layer
        );
        let k = cache.k_f32().expect("f32 KV cache");
        let v = cache.v_f32().expect("f32 KV cache");
        let present = !k.is_empty() || !v.is_empty();
        assert_eq!(
            present, entry.present,
            "{name}: layer {} KV cache materialisation",
            entry.layer
        );
        if !entry.present {
            continue;
        }
        let offset = usize::try_from(entry.offset).expect("kv offset");
        let base = &fixture.kv[offset..offset + entry.float32s];
        let stride = entry.stride;
        for pos in 0..2usize {
            let want_k = &base[pos * 2 * stride..pos * 2 * stride + stride];
            let want_v = &base[pos * 2 * stride + stride..pos * 2 * stride + 2 * stride];
            let start = pos * stride;
            let got_k = &k[start..start + stride];
            let got_v = &v[start..start + stride];
            for (i, (a, b)) in got_k
                .iter()
                .chain(got_v.iter())
                .zip(want_k.iter().chain(want_v.iter()))
                .enumerate()
            {
                if a.to_bits() != b.to_bits() && kv_mismatch.is_none() {
                    kv_mismatch = Some((entry.layer, i, (a - b).abs()));
                }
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
        "{name} ({}): hidden {}, worst {worst_hidden:.3e}, logits {}, worst {logits_diff:.3e}, kv {}, greedy {}",
        fixture.meta.arch,
        if first_mismatch.is_some() {
            "differs"
        } else {
            "bit-identical"
        },
        if first_logit_mismatch.is_some() {
            "differs"
        } else {
            "bit-identical"
        },
        if kv_mismatch.is_some() {
            "differs"
        } else {
            "bit-identical"
        },
        if greedy_match { "16/16" } else { "MISMATCH" },
    );
    if let Some((slot, index)) = first_mismatch {
        let tap = fixture.meta.tap_layers[slot];
        let token = index / (taps * hidden);
        report.push_str(&format!(
            "; first hidden mismatch at tap layer {tap}, token {token}: {:.3e}",
            per_tap[slot]
        ));
    }
    println!("{report}");
    if !greedy_match {
        println!("  go   {:?}", fixture.meta.greedy);
        println!("  rust {greedy:?}");
    }
    if let Some((layer, index, diff)) = kv_mismatch {
        println!("  first KV mismatch at layer {layer}, float {index}: {diff:.3e}");
    }

    assert_eq!(fixture.meta.layer_count + 1, taps, "{name}: tap count");
    assert!(
        first_mismatch.is_none(),
        "{name}: hidden states are not bit-identical"
    );
    assert!(
        first_logit_mismatch.is_none(),
        "{name}: logits are not bit-identical"
    );
    assert!(
        kv_mismatch.is_none(),
        "{name}: KV cache is not bit-identical"
    );
    assert!(greedy_match, "{name}: greedy continuation differs");
}

#[test]
fn gemma3_forward_matches_go() {
    for name in GEMMA3 {
        run_forward(name);
    }
}

#[test]
fn gemma3_quant_forward_matches_go() {
    for name in GEMMA3_QUANT {
        run_forward(name);
    }
}

#[test]
fn gemma4_forward_matches_go() {
    for name in GEMMA4 {
        run_forward(name);
    }
}

#[test]
fn gemma4_quant_forward_matches_go() {
    for name in GEMMA4_QUANT {
        run_forward(name);
    }
}

#[test]
fn gemma4_prefill_falls_back_and_matches() {
    // E4B is left out only to keep the suite's runtime down; the gate is the
    // same architecture string, exercised by E2B.
    for name in ["gemma-4-E2B-it"] {
        let Some(fixture) = Fixture::load(&fixture_root().join(name)) else {
            continue;
        };
        let Some(instance) = load_instance(name) else {
            continue;
        };
        let mut model = Model::new(instance).expect("build forward model");
        let logits = model.prefill(&fixture.meta.prompt).expect("prefill");
        let stats = model.prefill_stats();
        assert!(!stats.batched, "{name}: Gemma 4 prefill must fall back");
        assert!(
            stats.fallback_reason.is_some(),
            "{name}: the fallback must be reported"
        );
        assert_eq!(model.prefill_fallback_count(), 1, "{name}: fallback count");
        let want = &fixture.logits[(fixture.meta.prompt.len() - 1) * fixture.meta.vocab..];
        assert_eq!(
            logits.len(),
            fixture.meta.vocab,
            "{name}: prefill logits length"
        );
        for (i, (a, b)) in logits.iter().zip(want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name} prefill logits[{i}]");
        }
    }
}

/// Gemma 3 prefill batches. Against Go's token-by-token logits it holds the
/// bound `gemma_prefill.rs` measured against Mantle's own per-token path
/// (ADR-010): quantized weights are bit-exact, BF16 differs only by the GEMM's
/// above-16-row rounding.
#[test]
fn gemma3_prefill_batches_within_bound() {
    const MAX_REL_LOGIT_DELTA: f32 = 1e-3;
    for name in GEMMA3 {
        let Some(fixture) = Fixture::load(&fixture_root().join(name)) else {
            continue;
        };
        let Some(instance) = load_instance(name) else {
            continue;
        };
        let mut model = Model::new(instance).expect("build forward model");
        let logits = model.prefill(&fixture.meta.prompt).expect("prefill");
        let stats = model.prefill_stats();
        let n = fixture.meta.prompt.len();
        if n >= 2 {
            assert!(
                stats.batched,
                "{name}: Gemma 3 prefill fell back: {:?}",
                stats.fallback_reason
            );
        }
        let want = &fixture.logits[(n - 1) * fixture.meta.vocab..n * fixture.meta.vocab];
        assert_eq!(logits.len(), want.len(), "{name}: prefill logits length");
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let delta = logits
            .iter()
            .zip(want)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let rel = delta / peak.max(f32::MIN_POSITIVE);
        println!("{name}: {n} tokens, rel logit delta {rel:.3e}");
        assert!(
            rel <= MAX_REL_LOGIT_DELTA,
            "{name}: rel logit delta {rel:.3e} over {MAX_REL_LOGIT_DELTA}"
        );
    }
}

// ---------------------------------------------------------------------------
// Loader manifest
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, PartialEq)]
struct TensorRef {
    field: String,
    name: String,
    dtype: String,
    rows: usize,
    cols: usize,
    stride: usize,
}

#[derive(Deserialize)]
struct PerLayerRef {
    embeddings: Option<TensorRef>,
    projection: Option<TensorRef>,
    projection_norm: Option<TensorRef>,
    hidden_size: usize,
    layer_count: usize,
    embedding_scale_bits: String,
    projection_scale_bits: String,
    input_scale_bits: String,
}

#[derive(Deserialize)]
struct LayerFixture {
    index: usize,
    head_kv: usize,
    head_dim: usize,
    kv_head_dim: usize,
    attn_type: String,
    attn_window: usize,
    attn_scale_bits: String,
    no_rope: bool,
    fused_q_gate: bool,
    value_from_key: bool,
    apply_v_norm: bool,
    shared_kv_source: i64,
    store_full_kv: bool,
    rope_inv_freq_bits: Vec<String>,
    rope_attn_scale_bits: String,
    layer_scale_bits: String,
    ffn_activation: String,
    kv_stride: usize,
    cache_len: usize,
    cache_k: String,
    cache_v: String,
    tensors: Vec<TensorRef>,
}

#[derive(Deserialize)]
struct ModelFixture {
    file: String,
    arch: String,
    layer_count: usize,
    max_context: usize,
    hidden_size: usize,
    ffn_length: usize,
    head_count: usize,
    head_dim: usize,
    rotary_dim: usize,
    max_head_kv: usize,
    max_q_dim: usize,
    max_kv_stride: usize,
    vocab_size: usize,
    rms_epsilon_bits: String,
    rope_freq_base_bits: String,
    rope_freq_base_local_bits: String,
    rope_inv_freq_bits: Vec<String>,
    rope_attn_scale_bits: String,
    rope_inv_freq_local_bits: Vec<String>,
    rope_attn_scale_local_bits: String,
    mup_scale_bits: String,
    rope_local_only: bool,
    layer_types: Vec<String>,
    embeddings: Option<TensorRef>,
    output_norm: Option<TensorRef>,
    output: Option<TensorRef>,
    #[serde(default)]
    per_layer: Option<PerLayerRef>,
    layers: Vec<LayerFixture>,
    reference_count: usize,
}

#[derive(Deserialize)]
struct LoaderFixture {
    models: Vec<ModelFixture>,
}

fn bits32(value: f32) -> String {
    format!("0x{:08x}", value.to_bits())
}

fn bits64(value: f64) -> String {
    format!("0x{:016x}", value.to_bits())
}

fn f64_bits(values: &Option<Vec<f64>>) -> Vec<String> {
    values
        .as_ref()
        .map(|values| values.iter().map(|&v| bits64(v)).collect())
        .unwrap_or_default()
}

fn weight_ref(field: &str, weight: &Weight) -> TensorRef {
    TensorRef {
        field: field.to_string(),
        name: weight.name().to_string(),
        dtype: format!("{}", weight.mat().dtype),
        rows: weight.rows(),
        cols: weight.cols(),
        stride: weight.stride(),
    }
}

fn vec_ref(field: &str, vector: &LoadedVec) -> TensorRef {
    TensorRef {
        field: field.to_string(),
        name: vector.name.clone(),
        dtype: format!("{}", vector.dtype),
        rows: 1,
        cols: vector.values.len(),
        stride: vector.values.len(),
    }
}

fn layer_tensors(layer: &Layer) -> Vec<TensorRef> {
    let index = layer.index;
    let field = |name: &str| format!("layers.{index}.{name}");
    let mut out = Vec::new();
    out.push(vec_ref(&field("attn_norm"), &layer.attn_norm));
    if let Some(norm) = &layer.post_attn_norm {
        out.push(vec_ref(&field("post_attn_norm"), norm));
    }
    out.push(vec_ref(&field("ffn_norm"), &layer.ffn_norm));
    if let Some(norm) = &layer.post_ffn_norm {
        out.push(vec_ref(&field("post_ffn_norm"), norm));
    }
    if let Some(norm) = &layer.attn_q_norm {
        out.push(vec_ref(&field("attn_q_norm"), norm));
    }
    if let Some(norm) = &layer.attn_k_norm {
        out.push(vec_ref(&field("attn_k_norm"), norm));
    }
    if let Some(wq) = &layer.wq {
        out.push(weight_ref(&field("wq"), wq));
    }
    if let Some(wk) = &layer.wk {
        out.push(weight_ref(&field("wk"), wk));
    }
    if let Some(wv) = &layer.wv {
        out.push(weight_ref(&field("wv"), wv));
    }
    if let Some(wo) = &layer.wo {
        out.push(weight_ref(&field("wo"), wo));
    }
    for (name, bias) in [
        ("wq_bias", layer.wq_bias.as_ref()),
        ("wk_bias", layer.wk_bias.as_ref()),
        ("wv_bias", layer.wv_bias.as_ref()),
    ] {
        if let Some(bias) = bias {
            out.push(vec_ref(&field(name), bias));
        }
    }
    if let Some(gate) = &layer.attn_gate {
        out.push(weight_ref(&field("attn_gate"), gate));
    }
    out.push(weight_ref(&field("ffn_gate"), &layer.ffn_gate));
    out.push(weight_ref(&field("ffn_up"), &layer.ffn_up));
    out.push(weight_ref(&field("ffn_down"), &layer.ffn_down));
    if let Some(ple) = &layer.gemma4_ple {
        out.push(weight_ref(&field("per_layer_input_gate"), &ple.input_gate));
        out.push(weight_ref(&field("per_layer_projection"), &ple.projection));
        out.push(vec_ref(&field("post_per_layer_input_norm"), &ple.post_norm));
    }
    if let Some(scalar) = &layer.layer_scalar {
        out.push(vec_ref(&field("layer_scalar"), scalar));
    }
    out
}

fn compare_loader(name: &str) {
    let text = match std::fs::read_to_string(fixture_root().join("loader.json")) {
        Ok(text) => text,
        Err(_) => {
            eprintln!("skip: no loader manifest");
            return;
        }
    };
    let fixture: LoaderFixture = serde_json::from_str(&text).expect("parse loader.json");
    let Some(expected) = fixture
        .models
        .iter()
        .find(|m| m.file == format!("{name}.mcf"))
    else {
        eprintln!("skip: {name} not in loader manifest");
        return;
    };
    let Some(instance) = load_instance(name) else {
        eprintln!("skip: model for {name} not present");
        return;
    };
    let cfg = &instance.config;

    assert_eq!(expected.arch, cfg.arch, "{name}: arch");
    assert_eq!(
        expected.layer_count,
        instance.layers.len(),
        "{name}: layers"
    );
    assert_eq!(
        expected.max_context, instance.max_context,
        "{name}: context"
    );
    assert_eq!(expected.hidden_size, cfg.embedding_length, "{name}: hidden");
    assert_eq!(expected.ffn_length, cfg.ffn_length, "{name}: ffn");
    assert_eq!(expected.head_count, cfg.head_count, "{name}: heads");
    assert_eq!(expected.head_dim, cfg.head_dim, "{name}: head dim");
    assert_eq!(expected.rotary_dim, cfg.rotary_dim, "{name}: rotary dim");
    assert_eq!(expected.max_head_kv, instance.max_head_kv, "{name}: max kv");
    assert_eq!(expected.max_q_dim, instance.max_q_dim, "{name}: max q dim");
    assert_eq!(
        expected.max_kv_stride, instance.max_kv_stride,
        "{name}: max kv stride"
    );
    assert_eq!(expected.vocab_size, cfg.vocab_size, "{name}: vocab");
    assert_eq!(
        expected.rms_epsilon_bits,
        bits32(instance.rms_epsilon),
        "{name}: rms epsilon"
    );
    assert_eq!(
        expected.rope_freq_base_bits,
        bits64(cfg.rope_freq_base),
        "{name}: rope base"
    );
    assert_eq!(
        expected.rope_freq_base_local_bits,
        bits64(cfg.rope_freq_base_local),
        "{name}: rope local base"
    );
    assert_eq!(
        expected.rope_inv_freq_bits,
        f64_bits(&Some(instance.rope_inv_freq.clone())),
        "{name}: rope inv freq"
    );
    assert_eq!(
        expected.rope_attn_scale_bits,
        bits32(instance.rope_attn_scale),
        "{name}: rope attn scale"
    );
    assert_eq!(
        expected.rope_inv_freq_local_bits,
        f64_bits(&instance.rope_inv_freq_local),
        "{name}: rope local inv freq"
    );
    assert_eq!(
        expected.rope_attn_scale_local_bits,
        bits32(instance.rope_attn_scale_local),
        "{name}: rope local attn scale"
    );
    assert_eq!(
        expected.mup_scale_bits,
        bits32(instance.mu_p_scale),
        "{name}: mup scale"
    );
    assert_eq!(
        expected.rope_local_only, instance.rope_local_only,
        "{name}: rope local only"
    );
    assert_eq!(expected.layer_types, cfg.layer_types, "{name}: layer types");

    assert_eq!(
        Some(weight_ref("embeddings", &instance.embeddings)),
        expected.embeddings,
        "{name}: embeddings"
    );
    assert_eq!(
        Some(vec_ref("output_norm", &instance.output_norm)),
        expected.output_norm,
        "{name}: output norm"
    );
    assert_eq!(
        Some(weight_ref("output", &instance.output)),
        expected.output,
        "{name}: output"
    );

    match (&expected.per_layer, &instance.gemma4_per_layer) {
        (None, None) => {}
        (Some(want), Some(got)) => {
            assert_eq!(
                want.embeddings.as_ref(),
                Some(&weight_ref("per_layer.embeddings", &got.embeddings)),
                "{name}: per-layer embeddings"
            );
            assert_eq!(
                want.projection.as_ref(),
                Some(&weight_ref("per_layer.projection", &got.projection)),
                "{name}: per-layer projection"
            );
            assert_eq!(
                want.projection_norm.as_ref(),
                Some(&vec_ref("per_layer.projection_norm", &got.projection_norm)),
                "{name}: per-layer projection norm"
            );
            assert_eq!(
                want.hidden_size, got.hidden_size,
                "{name}: per-layer hidden"
            );
            assert_eq!(
                want.layer_count, got.layer_count,
                "{name}: per-layer layers"
            );
            assert_eq!(
                want.embedding_scale_bits,
                bits32(got.embedding_scale),
                "{name}: per-layer embedding scale"
            );
            assert_eq!(
                want.projection_scale_bits,
                bits32(got.projection_scale),
                "{name}: per-layer projection scale"
            );
            assert_eq!(
                want.input_scale_bits,
                bits32(got.input_scale),
                "{name}: per-layer input scale"
            );
        }
        (None, Some(_)) | (Some(_), None) => {
            panic!("{name}: per-layer input model presence differs")
        }
    }

    let mut references = 0usize;
    if expected.embeddings.is_some() {
        references += 1;
    }
    if expected.output_norm.is_some() {
        references += 1;
    }
    if expected.output.is_some() {
        references += 1;
    }
    if expected.per_layer.is_some() {
        references += 3;
    }

    for (index, want) in expected.layers.iter().enumerate() {
        let got = &instance.layers[index];
        assert_eq!(want.index, got.index, "{name}: layer {index} index");
        assert_eq!(want.head_kv, got.head_kv, "{name}: layer {index} head_kv");
        assert_eq!(
            want.head_dim, got.head_dim,
            "{name}: layer {index} head_dim"
        );
        assert_eq!(
            want.kv_head_dim, got.kv_head_dim,
            "{name}: layer {index} kv_head_dim"
        );
        assert_eq!(want.attn_type, got.attn_type, "{name}: layer {index} type");
        assert_eq!(
            want.attn_window, got.attn_window,
            "{name}: layer {index} window"
        );
        assert_eq!(
            want.attn_scale_bits,
            bits32(got.attn_scale),
            "{name}: layer {index} attn scale"
        );
        assert_eq!(want.no_rope, got.no_rope, "{name}: layer {index} no_rope");
        assert_eq!(
            want.fused_q_gate, got.fused_q_gate,
            "{name}: layer {index} fused q gate"
        );
        assert_eq!(
            want.value_from_key, got.value_from_key,
            "{name}: layer {index} value_from_key"
        );
        assert_eq!(
            want.apply_v_norm, got.apply_v_norm,
            "{name}: layer {index} apply_v_norm"
        );
        assert_eq!(
            want.shared_kv_source,
            got.shared_kv_source.map_or(-1, |source| source as i64),
            "{name}: layer {index} shared kv source"
        );
        assert_eq!(
            want.store_full_kv, got.store_full_kv,
            "{name}: layer {index} store_full_kv"
        );
        assert_eq!(
            want.rope_inv_freq_bits,
            f64_bits(&got.rope_inv_freq.clone()),
            "{name}: layer {index} rope inv freq"
        );
        assert_eq!(
            want.rope_attn_scale_bits,
            bits32(got.rope_attn_scale),
            "{name}: layer {index} rope attn scale"
        );
        assert_eq!(
            want.layer_scale_bits,
            bits32(got.layer_scale),
            "{name}: layer {index} layer scale"
        );
        assert_eq!(
            want.ffn_activation, got.ffn_activation,
            "{name}: layer {index} ffn activation"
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
        assert_eq!(
            want.cache_k,
            cache_kind(got.attn_cache.dtype()),
            "{name}: layer {index} cache_k"
        );
        assert_eq!(
            want.cache_v,
            cache_kind(got.attn_cache.dtype()),
            "{name}: layer {index} cache_v"
        );

        // Compare tensors in the same order the Go manifest records them.
        let got_tensors = layer_tensors(got);
        assert_eq!(
            want.tensors.len(),
            got_tensors.len(),
            "{name}: layer {index} tensor count"
        );
        for (slot, (a, b)) in want.tensors.iter().zip(&got_tensors).enumerate() {
            assert_eq!(
                a, b,
                "{name}: layer {index} tensor {slot} ({}) differs",
                a.field
            );
        }
        references += got_tensors.len();
    }
    assert_eq!(
        expected.reference_count, references,
        "{name}: reference count"
    );
    println!("{name} loader: {references} tensor references match");
}

fn cache_kind(dtype: mantle_engine::kv::KvDtype) -> String {
    match dtype {
        mantle_engine::kv::KvDtype::F32 => "f32",
        mantle_engine::kv::KvDtype::F16 => "f16",
        mantle_engine::kv::KvDtype::Q8 => "q8",
    }
    .to_string()
}

#[test]
fn gemma_loader_matches_go() {
    for name in MODELS {
        compare_loader(name);
    }
}
