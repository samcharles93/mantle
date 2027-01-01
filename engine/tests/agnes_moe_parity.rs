//! Agnes-MoE (`agnes_moe`) inventory, loader, MTP, and forward parity gates.
//!
//! Exercises the published Agnes-MoE checkpoint conventions:
//! - `model_type: "agnes_moe"` / `"agnes_moe_text"` with `agnes_delta_attention`
//!   and `agnes_global_attention` in both `layer_types` and `mtp.layer_types`.
//! - `indexer_head_dim` (16) narrower than `head_dim` (32) with partial RoPE
//!   (`rotary_dim = 8`), mirroring Agnes-3.1-Flash's 128 < 256 geometry.
//! - One-centred RMSNorm weights (checked both at load time and via a
//!   discrimination check that strips the `+1` offset).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model, open_container, resolve_layer_configs};
use mantle_engine::runtime::{
    GateActivation, HeadInput, MoEExperts, Residual, StackedRows, TraceSink,
};
use mantle_model::{LayerGeometry, TensorWidth, detect_arch, load_hf_config_bytes};
use serde::Deserialize;

const TOL: f32 = 1e-5;

#[derive(Deserialize)]
struct IndexerCapture {
    layer: usize,
    indices: Vec<i64>,
}

#[derive(Deserialize)]
struct TinyFixture {
    dense_positions: usize,
    input_ids: Vec<i32>,
    embedding_streams: Vec<f32>,
    layers: Vec<Vec<f32>>,
    indexer: Vec<IndexerCapture>,
    logits: Vec<f32>,
}

#[derive(Default)]
struct StepTrace {
    streams: Vec<Vec<Vec<f32>>>,
    selections: Vec<(usize, Vec<usize>)>,
}

impl TraceSink for StepTrace {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        let idx = (layer + 1) as usize;
        if self.streams.len() <= idx {
            self.streams.resize(idx + 1, Vec::new());
        }
        self.streams[idx].push(values.to_vec());
    }

    fn attention_selection(&mut self, layer: usize, positions: &[usize]) {
        self.selections.push((layer, positions.to_vec()));
    }
}

fn agnes_oracle(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle/agnes_moe")
        .join(rel)
}

fn verify_safetensors_inventory(dir: &Path, expected_text: usize) {
    let raw = std::fs::read(dir.join("config.json")).expect("read config.json");
    let mut cfg = load_hf_config_bytes(&raw).expect("parse agnes_moe config");
    let spec = detect_arch(&mut cfg).expect("detect agnes_moe");
    assert_eq!(spec.name, "agnes_moe");

    let layer_cfgs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
    let geom: Vec<LayerGeometry> = layer_cfgs.iter().map(|c| c.geometry()).collect();
    let inv = spec.inventory.as_ref().expect("decoder inventory");
    inv.validate_config(&cfg).expect("decoder config valid");

    let st = mcf::SafetensorsModel::open(dir).expect("open safetensors");
    let all_names = st.sorted_names();

    let text_actual: BTreeSet<String> = all_names
        .iter()
        .filter(|n| n.starts_with("model.language_model.") || n.as_str() == "lm_head.weight")
        .cloned()
        .collect();
    let text_want: BTreeSet<String> = inv.tensor_names(&cfg).into_iter().collect();
    assert_eq!(text_actual, text_want, "text tensor name set mismatch");
    assert_eq!(text_actual.len(), expected_text);
    for name in &text_actual {
        let got: Vec<u64> = st
            .tensor(name)
            .expect(name)
            .info
            .shape
            .iter()
            .map(|&d| d as u64)
            .collect();
        let want = inv
            .expected_shape(&cfg, &geom, name, TensorWidth::Logical)
            .expect(name);
        assert_eq!(got, want, "shape mismatch for {name}");
    }

    let mtp_spec = (spec.prediction.expect("prediction spec"))();
    let mtp_inv = mtp_spec.inventory.as_ref().expect("mtp inventory");
    mtp_inv.validate_config(&cfg).expect("mtp config valid");
    let mtp_geom: Vec<LayerGeometry> = resolve_layer_configs(&cfg, &mtp_spec)
        .expect("mtp layer configs")
        .iter()
        .map(|c| c.geometry())
        .collect();
    let mtp_actual: BTreeSet<String> = all_names
        .iter()
        .filter(|n| n.starts_with("mtp."))
        .cloned()
        .collect();
    let mtp_want: BTreeSet<String> = mtp_inv.tensor_names(&cfg).into_iter().collect();
    assert_eq!(mtp_actual, mtp_want, "mtp tensor name set mismatch");
    assert_eq!(mtp_actual.len(), 31);
    for name in &mtp_actual {
        let got: Vec<u64> = st
            .tensor(name)
            .expect(name)
            .info
            .shape
            .iter()
            .map(|&d| d as u64)
            .collect();
        let want = mtp_inv
            .expected_shape(&cfg, &mtp_geom, name, TensorWidth::Logical)
            .expect(name);
        assert_eq!(got, want, "mtp shape mismatch for {name}");
    }
}

#[test]
fn agnes_tiny_inventory_load_mtp_and_forward_parity() {
    let dir = agnes_oracle("tiny-model");
    let mcf_path = dir.join("tiny.mcf");
    assert!(mcf_path.exists(), "missing fixture {}", mcf_path.display());

    // 5 root/head-mixer + 4*15 layer mixers/MoE + 3*9 DeltaNet + 1*9 attn/indexer + 9 PLE + 4 shards
    verify_safetensors_inventory(&dir, 5 + 4 * 15 + 3 * 9 + 9 + 13);

    let opened = open_container(&mcf_path).expect("open tiny.mcf");
    assert_eq!(opened.spec.name, "agnes_moe");
    assert_eq!(opened.config.head_dim, 32);
    assert_eq!(opened.config.indexer_head_dim, 16);
    assert_eq!(opened.config.output_gate_type, "sigmoid");
    assert_eq!(
        opened.config.layer_types,
        vec![
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention"
        ]
    );
    assert_eq!(
        opened.config.mtp.as_ref().expect("mtp").layer_types,
        vec!["full_attention"]
    );

    let mtp_opts = LoadOptions {
        load_mtp: true,
        ..LoadOptions::default()
    };
    let instance = load_model(&mcf_path, 0, &mtp_opts).expect("load with mtp");
    assert_eq!(instance.layers.len(), 4);
    assert!(
        instance.nextn_mtp.is_some(),
        "MTP block must load on request"
    );

    // Verify one-centred RMSNorm on head mixer and plain norm on DeltaNet.
    let HeadInput::Streams(head) = &instance.head_input else {
        panic!("expected stream head mixer");
    };
    let raw_head_norm = opened
        .model
        .read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight")
        .expect("head hc_norm");
    assert!(
        head.norm
            .values
            .iter()
            .zip(&raw_head_norm)
            .all(|(got, raw)| (*got - (raw + 1.0)).abs() == 0.0),
        "agnes_moe head mixer norm must be one-centred"
    );
    let delta0 = instance.layers[0]
        .delta_net
        .as_ref()
        .expect("layer 0 DeltaNet");
    assert_eq!(delta0.output_gate, GateActivation::Sigmoid);
    let raw_delta_norm = opened
        .model
        .read_f32("model.language_model.layers.0.linear_attn.norm.weight")
        .expect("delta norm");
    assert_eq!(delta0.norm.values, raw_delta_norm);
    assert!(instance.layers[1].ngram_embed.is_some());
    let qsa = instance.layers[3]
        .qsa_indexer
        .as_ref()
        .expect("layer 3 QSA");
    assert_eq!((qsa.heads, qsa.head_dim), (8, 16));
    assert_eq!(instance.layers[3].head_dim, 32);
    let moe = instance.layers[3].moe.as_ref().expect("layer 3 MoE");
    assert!(matches!(
        &moe.experts,
        MoEExperts::Stacked(s) if s.rows == StackedRows::Halves && s.experts == 8
    ));
    assert!(matches!(
        instance.layers[3].residual,
        Residual::Streams { .. }
    ));

    // Whole-model forward parity against the Agnes remote-code reference.
    let fixture: TinyFixture =
        serde_json::from_slice(&std::fs::read(agnes_oracle("tiny.json")).expect("read tiny.json"))
            .expect("parse tiny.json");
    let seq = fixture.input_ids.len();
    let width = 4 * instance.config.embedding_length;
    let vocab = instance.config.vocab_size;

    let mut model = Model::new(instance).expect("build model");
    let mut trace = StepTrace::default();
    let mut got_logits = Vec::with_capacity(seq * vocab);
    for &tok in &fixture.input_ids {
        let row = model
            .forward_token_with_trace(tok, &mut trace)
            .expect("forward token");
        got_logits.extend_from_slice(&row);
    }

    let embed_flat: Vec<f32> = trace.streams[0].iter().flatten().copied().collect();
    let embed_err =
        mantle_testkit::max_abs_diff_checked(&embed_flat, &fixture.embedding_streams, "embed");
    assert!(embed_err <= TOL, "embed_streams diff {embed_err:.3e}");

    let mut worst_layer = 0.0f32;
    for (layer_idx, want_layer) in fixture.layers.iter().enumerate() {
        let got_layer: Vec<f32> = trace.streams[layer_idx + 1]
            .iter()
            .flatten()
            .copied()
            .collect();
        assert_eq!(got_layer.len(), seq * width);
        let err = mantle_testkit::max_abs_diff_checked(
            &got_layer,
            want_layer,
            &format!("layer {layer_idx}"),
        );
        worst_layer = worst_layer.max(err);
        assert!(
            err <= TOL,
            "layer {layer_idx} stream diff {err:.3e} > {TOL:.1e}"
        );
    }

    // Verify QSA indexer sparse selection matches the reference exactly for every
    // position past `dense_positions` (the engine only calls `attention_selection`
    // once the indexer trims causal history).
    let idx_cap = &fixture.indexer[0];
    let stride = idx_cap.indices.len() / seq;
    let sparse_positions = seq - fixture.dense_positions;
    assert_eq!(
        trace.selections.len(),
        sparse_positions,
        "expected one sparse selection per post-dense position"
    );
    for (slot, pos) in (fixture.dense_positions..seq).enumerate() {
        let want_set: BTreeSet<usize> = idx_cap.indices[pos * stride..(pos + 1) * stride]
            .iter()
            .filter(|&&v| v >= 0)
            .map(|&v| v as usize)
            .collect();
        let (sel_layer, sel_pos) = &trace.selections[slot];
        assert_eq!(*sel_layer, idx_cap.layer);
        let got_set: BTreeSet<usize> = sel_pos.iter().copied().collect();
        assert_eq!(got_set, want_set, "indexer selection mismatch at pos {pos}");
        assert!(
            got_set.len() <= pos,
            "expected sparse selection at pos {pos}"
        );
    }

    let logit_err =
        mantle_testkit::max_abs_diff_checked(&got_logits, &fixture.logits, "final logits");
    assert!(logit_err <= TOL, "final logits diff {logit_err:.3e}");

    // Discrimination check: stripping the +1 offset on head_input.norm must fail cleanly.
    let mut uncentred = load_model(&mcf_path, 0, &LoadOptions::default()).expect("reload");
    if let HeadInput::Streams(ref mut h) = uncentred.head_input {
        for v in &mut h.norm.values {
            *v -= 1.0;
        }
    }
    let mut bad_model = Model::new(uncentred).expect("bad model");
    let mut bad_logits = Vec::with_capacity(seq * vocab);
    for &tok in &fixture.input_ids {
        bad_logits.extend_from_slice(&bad_model.forward_token(tok).expect("bad forward"));
    }
    let disc_err =
        mantle_testkit::max_abs_diff_checked(&bad_logits, &fixture.logits, "uncentred norm");
    assert!(
        disc_err > 1e-2,
        "gate failed to discriminate stripped one-centred norm: {disc_err:.3e}"
    );
    eprintln!(
        "agnes_moe tiny parity: embed {embed_err:.3e}, worst_layer {worst_layer:.3e}, \
         logits {logit_err:.3e}, uncentred_norm_disc {disc_err:.3e}"
    );
}

#[cfg(feature = "full-parity")]
#[test]
fn agnes_published_inventory_matches_exact_set() {
    let dir = std::env::var_os("MANTLE_AGNES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/hf_repos/Agnes-3.1-Flash"));
    if !dir.join("model.safetensors.index.json").exists() {
        mantle_testkit::skip!("skip: {} not present", dir.display());
        return;
    }
    // 5 root/head-mixer + 48*15 layer mixers/MoE + 36*9 DeltaNet + 12*9 attn/indexer + 9 PLE + 128 shards
    verify_safetensors_inventory(&dir, 5 + 48 * 15 + 36 * 9 + 12 * 9 + 9 + 128);
}
