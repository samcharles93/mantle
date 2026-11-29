//! End-to-end parity for the Falcon-H1 hybrid (Mamba plus attention) decoder.
//!
//! Fixtures come from `/work/apps/mantle-go/tools/falcon-fixtures`, which:
//!
//! - writes `loader.json`: every tensor the Go loader attaches (attention, FFN
//!   and Mamba), the Mamba geometry and the exact recurrent state lengths;
//! - runs the Go `ForwardToken` for a fixed eight-token prompt and dumps the
//!   post-residual hidden state after the embedding output and every decoder
//!   layer, the logits for every prompt token, the f32 attention KV cache at
//!   positions 0 and 1, the Mamba conv and SSM state after the first two prompt
//!   tokens, and a sixteen-token greedy continuation.
//!
//! Regenerate with:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/falcon-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures/falcon
//! ```
//!
//! The tests skip when the fixtures or model are absent, like the other
//! fixture-driven suites in this workspace.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{Instance, Layer, LoadedVec, Weight};
use serde::Deserialize;

const MODEL: &str = "Falcon-H1-Tiny-90M-Instruct";

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/falcon")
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
    mamba_file: String,
    kv: Vec<KvMeta>,
    mamba_states: Vec<MambaStateMeta>,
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

#[derive(Deserialize)]
struct MambaStateMeta {
    position: usize,
    layer: usize,
    offset: usize,
    conv_len: usize,
    ssm_len: usize,
}

struct Fixture {
    meta: Meta,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    kv: Vec<f32>,
    mamba: Vec<f32>,
}

impl Fixture {
    fn load(dir: &Path) -> Option<Self> {
        let meta_path = dir.join("meta.json");
        if !meta_path.exists() {
            eprintln!(
                "skip: {} absent; generate with tools/falcon-fixtures in the Go reference",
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
        let mamba = read_f32(&dir.join(&meta.mamba_file));
        Some(Self {
            meta,
            hidden,
            logits,
            kv,
            mamba,
        })
    }
}

/// Captured `(conv state, ssm state)` per `(prompt position, layer)`.
type MambaCapture = BTreeMap<(usize, usize), (Vec<f32>, Vec<f32>)>;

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
    let mut captured_mamba: MambaCapture = BTreeMap::new();

    for (step, &tok) in prompt.iter().enumerate() {
        let logits = model
            .forward_token_with_taps(tok, &mut |_, row| {
                got_hidden.extend_from_slice(&row[..hidden]);
            })
            .expect("forward prompt token");
        got_logits.extend_from_slice(&logits);
        if step < 2 {
            for (layer, layer_state) in model.instance().layers.iter().enumerate() {
                if let Some(mamba) = &layer_state.mamba {
                    captured_mamba.insert(
                        (step, layer),
                        (mamba.conv_state.clone(), mamba.ssm_state.clone()),
                    );
                }
            }
        }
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

    // Attention KV at positions 0 and 1, for every layer.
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

    // Mamba conv and SSM state after the first two positions, for every layer.
    let mut mamba_mismatch: Option<(usize, usize, usize, f32)> = None;
    for entry in &fixture.meta.mamba_states {
        let Some((conv, ssm)) = captured_mamba.get(&(entry.position, entry.layer)) else {
            panic!(
                "{name}: no captured Mamba state for position {} layer {}",
                entry.position, entry.layer
            );
        };
        let base = &fixture.mamba[entry.offset..entry.offset + entry.conv_len + entry.ssm_len];
        let want_conv = &base[..entry.conv_len];
        let want_ssm = &base[entry.conv_len..];
        assert_eq!(conv.len(), want_conv.len(), "{name}: conv state length");
        assert_eq!(ssm.len(), want_ssm.len(), "{name}: ssm state length");
        for (i, (a, b)) in conv
            .iter()
            .chain(ssm.iter())
            .zip(want_conv.iter().chain(want_ssm.iter()))
            .enumerate()
        {
            if a.to_bits() != b.to_bits() && mamba_mismatch.is_none() {
                mamba_mismatch = Some((entry.position, entry.layer, i, (a - b).abs()));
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
        "{name} ({}): hidden {}, worst {worst_hidden:.3e}, logits {}, worst {logits_diff:.3e}, kv {}, mamba {}, greedy {}",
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
        if mamba_mismatch.is_some() {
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
    if let Some((position, layer, index, diff)) = mamba_mismatch {
        println!(
            "  first Mamba state mismatch at position {position}, layer {layer}, float {index}: {diff:.3e}"
        );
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
    assert!(
        mamba_mismatch.is_none(),
        "{name}: Mamba state is not bit-identical"
    );
    assert!(greedy_match, "{name}: greedy continuation differs");
}

#[test]
fn falcon_forward_matches_go() {
    run_forward(MODEL);
}

#[test]
fn falcon_prefill_falls_back_and_matches() {
    let Some(fixture) = Fixture::load(&fixture_root().join(MODEL)) else {
        eprintln!("skip: no forward fixture for {MODEL}");
        return;
    };
    let Some(instance) = load_instance(MODEL) else {
        eprintln!("skip: model for {MODEL} not present");
        return;
    };
    let mut model = Model::new(instance).expect("build forward model");
    let logits = model.prefill(&fixture.meta.prompt).expect("prefill");
    let stats = model.prefill_stats();
    assert!(!stats.batched, "{MODEL}: Falcon-H1 prefill must fall back");
    assert!(
        stats
            .fallback_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("mamba block")),
        "{MODEL}: the Mamba fallback must be reported, got {:?}",
        stats.fallback_reason
    );
    assert_eq!(model.prefill_fallback_count(), 1, "{MODEL}: fallback count");
    let want = &fixture.logits[(fixture.meta.prompt.len() - 1) * fixture.meta.vocab..];
    assert_eq!(
        logits.len(),
        fixture.meta.vocab,
        "{MODEL}: prefill logits length"
    );
    for (i, (a, b)) in logits.iter().zip(want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{MODEL} prefill logits[{i}]");
    }
}

#[test]
fn reset_zeroes_mamba_state() {
    let Some(instance) = load_instance(MODEL) else {
        eprintln!("skip: model for {MODEL} not present");
        return;
    };
    let mut model = Model::new(instance).expect("build forward model");
    model.forward_token(1243).expect("forward token");
    let has_mamba = model.instance().layers.iter().any(|layer| {
        layer
            .mamba
            .as_ref()
            .is_some_and(|ml| ml.ssm_state.iter().any(|&value| value != 0.0))
    });
    assert!(has_mamba, "Mamba state should be non-zero after forwarding");
    model.reset();
    for layer in &model.instance().layers {
        if let Some(mamba) = &layer.mamba {
            assert!(
                mamba.conv_state.iter().all(|&value| value == 0.0),
                "layer {} Mamba conv state was not zeroed",
                layer.index
            );
            assert!(
                mamba.ssm_state.iter().all(|&value| value == 0.0),
                "layer {} Mamba SSM state was not zeroed",
                layer.index
            );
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

#[derive(Debug, Deserialize, PartialEq)]
struct MambaRef {
    inner: usize,
    head_count: usize,
    head_dim: usize,
    d_state: usize,
    groups: usize,
    group_size: usize,
    conv_kernel: usize,
    conv_channels: usize,
    conv_state_len: usize,
    ssm_state_len: usize,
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
    tensors: Vec<TensorRef>,
    mamba: Option<MambaRef>,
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
    attention_in_multiplier_bits: String,
    attention_out_multiplier_bits: String,
    ssm_in_multiplier_bits: String,
    ssm_out_multiplier_bits: String,
    mamba_rms_norm: bool,
    mamba_norm_before_gate: bool,
    time_step_min_bits: String,
    time_step_max_bits: String,
    time_step_floor_bits: String,
    mamba_inner: usize,
    mamba_head_count: usize,
    mamba_head_dim: usize,
    mamba_d_state: usize,
    mamba_groups: usize,
    mamba_conv_channels: usize,
    mamba_conv_kernel: usize,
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
    out.push(vec_ref(&field("ffn_norm"), &layer.ffn_norm));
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
    out.push(weight_ref(&field("ffn_gate"), &layer.ffn_gate));
    out.push(weight_ref(&field("ffn_up"), &layer.ffn_up));
    out.push(weight_ref(&field("ffn_down"), &layer.ffn_down));
    if let Some(mamba) = &layer.mamba {
        out.push(weight_ref(&field("mamba_in_proj"), &mamba.in_proj));
        out.push(weight_ref(&field("mamba_out_proj"), &mamba.out_proj));
        out.push(TensorRef {
            field: field("mamba_conv"),
            name: mamba.conv.name.clone(),
            dtype: "f32".to_string(),
            rows: mamba.conv.rows,
            cols: mamba.conv.cols,
            stride: mamba.conv.cols,
        });
        if let Some(bias) = &mamba.conv_bias {
            out.push(vec_ref(&field("mamba_conv_bias"), bias));
        }
        out.push(vec_ref(&field("mamba_a_log"), &mamba.a_log));
        out.push(vec_ref(&field("mamba_d"), &mamba.d));
        out.push(vec_ref(&field("mamba_dt_bias"), &mamba.dt_bias));
        if let Some(norm) = &mamba.norm {
            out.push(vec_ref(&field("mamba_norm"), norm));
        }
    }
    out
}

fn mamba_ref(layer: &Layer) -> Option<MambaRef> {
    layer.mamba.as_ref().map(|ml| MambaRef {
        inner: ml.inner,
        head_count: ml.head_count,
        head_dim: ml.head_dim,
        d_state: ml.d_state,
        groups: ml.groups,
        group_size: ml.group_size,
        conv_kernel: ml.conv_kernel,
        conv_channels: ml.conv_channels,
        conv_state_len: ml.conv_state.len(),
        ssm_state_len: ml.ssm_state.len(),
    })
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

    // Mamba runtime parameters and geometry.
    assert_eq!(
        expected.attention_in_multiplier_bits,
        bits32(cfg.attention_in_multiplier),
        "{name}: attention in multiplier"
    );
    assert_eq!(
        expected.attention_out_multiplier_bits,
        bits32(cfg.attention_out_multiplier),
        "{name}: attention out multiplier"
    );
    assert_eq!(
        expected.ssm_in_multiplier_bits,
        bits32(cfg.ssm_in_multiplier),
        "{name}: ssm in multiplier"
    );
    assert_eq!(
        expected.ssm_out_multiplier_bits,
        bits32(cfg.ssm_out_multiplier),
        "{name}: ssm out multiplier"
    );
    assert_eq!(
        expected.mamba_rms_norm, cfg.mamba_rms_norm,
        "{name}: mamba rms norm"
    );
    assert_eq!(
        expected.mamba_norm_before_gate, cfg.mamba_norm_before_gate,
        "{name}: mamba norm before gate"
    );
    assert_eq!(
        expected.time_step_min_bits,
        bits64(cfg.time_step_min),
        "{name}: time step min"
    );
    assert_eq!(
        expected.time_step_max_bits,
        bits64(cfg.time_step_max),
        "{name}: time step max"
    );
    assert_eq!(
        expected.time_step_floor_bits,
        bits64(cfg.time_step_floor),
        "{name}: time step floor"
    );
    assert_eq!(expected.mamba_inner, cfg.mamba_inner, "{name}: mamba inner");
    assert_eq!(
        expected.mamba_head_count, cfg.mamba_head_count,
        "{name}: mamba head count"
    );
    assert_eq!(
        expected.mamba_head_dim, cfg.mamba_head_dim,
        "{name}: mamba head dim"
    );
    assert_eq!(
        expected.mamba_d_state, cfg.mamba_d_state,
        "{name}: mamba d_state"
    );
    assert_eq!(
        expected.mamba_groups, cfg.mamba_groups,
        "{name}: mamba groups"
    );
    assert_eq!(
        expected.mamba_conv_channels, cfg.mamba_conv_channels,
        "{name}: mamba conv channels"
    );
    assert_eq!(
        expected.mamba_conv_kernel, cfg.mamba_conv_kernel,
        "{name}: mamba conv kernel"
    );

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
            "{name}: layer {index} is_recurrent"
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

        assert_eq!(
            want.mamba,
            mamba_ref(got),
            "{name}: layer {index} mamba geometry"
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
fn falcon_loader_matches_go() {
    compare_loader(MODEL);
}
