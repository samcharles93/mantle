//! End-to-end parity for the Qwen3.5 and Granite text decoders.
//!
//! Fixtures come from `/work/apps/mantle-go/tools/qwen35-granite-fixtures`,
//! which:
//!
//! - writes `loader.json`: every tensor the Go loader attaches, the per-layer
//!   attention configuration, the Gated DeltaNet block and any MoE block;
//! - runs the Go `ForwardToken` for a fixed eight-token prompt and dumps the
//!   post-residual hidden state after the embedding output and every decoder
//!   layer, the logits for every prompt token, the f32 KV cache at positions 0
//!   and 1 for every layer, and a sixteen-token greedy continuation.
//!
//! Regenerate with:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/qwen35-granite-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures/qwen35-granite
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
use mantle_engine::runtime::{Layer, LoadedVec, Weight};
use serde::Deserialize;

const QWEN35: &[&str] = &["Qwen3.5-0.8B", "Qwen3.5-2B"];
const QWEN35_QUANT: &[&str] = &["Qwen3.5-2B.k4"];
const GRANITE: &[&str] = &["granite-4.0-350M"];
const MODELS: &[&str] = &[
    "Qwen3.5-0.8B",
    "Qwen3.5-2B",
    "Qwen3.5-2B.k4",
    "granite-4.0-350M",
];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/qwen35-granite")
}

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string()),
    )
}

fn load_instance(name: &str) -> Option<mantle_engine::runtime::Instance> {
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
                "skip: {} absent; generate with tools/qwen35-granite-fixtures in the Go reference",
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
        let k = cache.k_f32().unwrap_or(&[]);
        let v = cache.v_f32().unwrap_or(&[]);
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
fn qwen35_forward_matches_go() {
    for name in QWEN35 {
        run_forward(name);
    }
}

#[test]
fn qwen35_quant_forward_matches_go() {
    for name in QWEN35_QUANT {
        run_forward(name);
    }
}

#[test]
fn granite_forward_matches_go() {
    for name in GRANITE {
        run_forward(name);
    }
}

#[test]
fn qwen35_granite_prefill_falls_back_and_matches() {
    // Both architectures fall back to the exact token-by-token path: Qwen3.5's
    // delta layers are recurrent without a short-conv block, and Granite's
    // layer type is "attention", which the Go batch gate also refuses.
    for name in MODELS {
        let Some(fixture) = Fixture::load(&fixture_root().join(name)) else {
            continue;
        };
        let Some(instance) = load_instance(name) else {
            continue;
        };
        let mut model = Model::new(instance).expect("build forward model");
        let logits = model.prefill(&fixture.meta.prompt).expect("prefill");
        let stats = model.prefill_stats();
        assert!(!stats.batched, "{name}: prefill must fall back");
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
struct DeltaFixture {
    num_key_heads: usize,
    num_value_heads: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_kernel: usize,
    conv_state: usize,
    state_len: usize,
    tensors: Vec<TensorRef>,
}

#[derive(Deserialize)]
struct MoeFixture {
    top_k: usize,
    route_scale_bits: String,
    expert_count: usize,
    tensors: Vec<TensorRef>,
}

#[derive(Deserialize)]
struct LayerFixture {
    index: usize,
    is_recurrent: bool,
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
    #[serde(default)]
    delta: Option<DeltaFixture>,
    #[serde(default)]
    moe: Option<MoeFixture>,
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
    if !layer.is_recurrent {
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
            // Go's manifest records a standalone gate only when the
            // architecture names one. Qwen3.5's load-time split keeps the
            // q_proj name for both halves, which is exactly the case Go omits.
            let shares_q_name = layer.wq.as_ref().is_some_and(|wq| wq.name() == gate.name());
            if !shares_q_name {
                out.push(weight_ref(&field("attn_gate"), gate));
            }
        }
        out.push(weight_ref(&field("ffn_gate"), &layer.ffn_gate));
        out.push(weight_ref(&field("ffn_up"), &layer.ffn_up));
        out.push(weight_ref(&field("ffn_down"), &layer.ffn_down));
    }
    out
}

fn delta_tensors(layer: &Layer) -> Option<Vec<TensorRef>> {
    let delta = layer.delta_net.as_ref()?;
    let index = layer.index;
    let field = |name: &str| format!("layers.{index}.delta.{name}");
    let mut out = vec![
        weight_ref(&field("qkv_proj"), &delta.qkv_proj),
        weight_ref(&field("a_proj"), &delta.a_proj),
        weight_ref(&field("b_proj"), &delta.b_proj),
        weight_ref(&field("z_proj"), &delta.z_proj),
        weight_ref(&field("out_proj"), &delta.out_proj),
        TensorRef {
            field: field("conv"),
            name: delta.conv.name.clone(),
            // `loadConvKernel` decodes to f32 regardless of the on-disk dtype,
            // and Go's manifest records the decoded matrix as f32.
            dtype: "f32".to_string(),
            rows: delta.conv.rows,
            cols: delta.conv.cols,
            stride: delta.conv.cols,
        },
        vec_ref(&field("norm"), &delta.norm),
        vec_ref(&field("a_log"), &delta.a_log),
        vec_ref(&field("dt_bias"), &delta.dt_bias),
    ];
    out.sort_by(|a, b| a.field.cmp(&b.field));
    Some(out)
}

fn moe_tensors(layer: &Layer) -> Option<Vec<TensorRef>> {
    let moe = layer.moe.as_ref()?;
    let index = layer.index;
    let field = |name: &str| format!("layers.{index}.moe.{name}");
    let mut out = vec![
        weight_ref(&field("router"), &moe.router),
        weight_ref(&field("shared_up"), &moe.shared.up),
        weight_ref(&field("shared_gate"), &moe.shared.gate),
        weight_ref(&field("shared_down"), &moe.shared.down),
    ];
    if !moe.expert_bias.name.is_empty() {
        out.push(vec_ref(&field("expert_bias"), &moe.expert_bias));
    }
    for (expert, e) in moe.experts.iter().enumerate() {
        out.push(weight_ref(&field(&format!("expert.{expert}.up")), &e.up));
        out.push(weight_ref(
            &field(&format!("expert.{expert}.gate")),
            &e.gate,
        ));
        out.push(weight_ref(
            &field(&format!("expert.{expert}.down")),
            &e.down,
        ));
    }
    out.sort_by(|a, b| a.field.cmp(&b.field));
    Some(out)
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
        if got.attn_cache.cache_len() == 0 {
            assert_eq!(want.cache_k, "", "{name}: layer {index} cache_k");
            assert_eq!(want.cache_v, "", "{name}: layer {index} cache_v");
        } else {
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
        }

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

        match (&want.delta, &got.delta_net) {
            (None, None) => {}
            (Some(want_delta), Some(got_delta)) => {
                assert_eq!(
                    want_delta.num_key_heads, got_delta.num_key_heads,
                    "{name}: layer {index} delta key heads"
                );
                assert_eq!(
                    want_delta.num_value_heads, got_delta.num_value_heads,
                    "{name}: layer {index} delta value heads"
                );
                assert_eq!(
                    want_delta.head_key_dim, got_delta.head_key_dim,
                    "{name}: layer {index} delta head key dim"
                );
                assert_eq!(
                    want_delta.head_value_dim, got_delta.head_value_dim,
                    "{name}: layer {index} delta head value dim"
                );
                assert_eq!(
                    want_delta.key_dim, got_delta.key_dim,
                    "{name}: layer {index} delta key dim"
                );
                assert_eq!(
                    want_delta.value_dim, got_delta.value_dim,
                    "{name}: layer {index} delta value dim"
                );
                assert_eq!(
                    want_delta.conv_kernel, got_delta.conv.cols,
                    "{name}: layer {index} delta conv kernel"
                );
                assert_eq!(
                    want_delta.conv_state,
                    got_delta.conv_state.len(),
                    "{name}: layer {index} delta conv state"
                );
                assert_eq!(
                    want_delta.state_len,
                    got_delta.recurrent_state.len(),
                    "{name}: layer {index} delta state"
                );
                assert_eq!(
                    want_delta.tensors,
                    delta_tensors(got).unwrap_or_default(),
                    "{name}: layer {index} delta tensor references"
                );
            }
            (None, Some(_)) | (Some(_), None) => {
                panic!("{name}: layer {index} delta block presence differs")
            }
        }

        match (&want.moe, &got.moe) {
            (None, None) => {}
            (Some(want_moe), Some(got_moe)) => {
                assert_eq!(
                    want_moe.top_k, got_moe.top_k,
                    "{name}: layer {index} moe top_k"
                );
                assert_eq!(
                    want_moe.route_scale_bits,
                    bits32(got_moe.route_scale),
                    "{name}: layer {index} moe route scale"
                );
                assert_eq!(
                    want_moe.expert_count,
                    got_moe.experts.len(),
                    "{name}: layer {index} moe experts"
                );
                // The expert-bias TensorRef is recorded without a name by the
                // Go tool; compare everything else position by position.
                let got_refs = moe_tensors(got).unwrap_or_default();
                assert_eq!(
                    want_moe.tensors.len(),
                    got_refs.len(),
                    "{name}: layer {index} moe tensor count"
                );
                for (a, b) in want_moe.tensors.iter().zip(&got_refs) {
                    assert_eq!(a.field, b.field, "{name}: layer {index} moe field");
                    assert_eq!(a.rows, b.rows, "{name}: layer {index} moe rows");
                    assert_eq!(a.cols, b.cols, "{name}: layer {index} moe cols");
                    assert_eq!(a.dtype, b.dtype, "{name}: layer {index} moe dtype");
                }
            }
            (None, Some(_)) | (Some(_), None) => {
                panic!("{name}: layer {index} moe presence differs")
            }
        }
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
fn qwen35_granite_loader_matches_go() {
    for name in MODELS {
        compare_loader(name);
    }
}
