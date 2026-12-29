//! Qwen4's prediction block (`mtp.*`) through the shared loader.
//!
//! The block ships inside the published checkpoint under its own prefix and
//! shares the target's token tables. Until it is named in a spec, nothing
//! validates it: a container can carry a mis-shaped head and load clean. These
//! tests pin the names and shapes against the fixture, gate the config forms
//! the reference does not implement, and check that the production loader
//! builds the block only when the caller asks for it.

use std::path::PathBuf;

use mantle_engine::loader::{LoadOptions, load_model, open_container};
use mantle_engine::runtime::Residual;
use mantle_model::{HFConfig, LayerGeometry, TensorWidth, detect_arch, load_hf_config_bytes};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("qwen4_moe")
        .join("tiny-model")
}

fn tiny_config() -> HFConfig {
    let bytes = std::fs::read(fixture_dir().join("config.json")).expect("fixture config");
    load_hf_config_bytes(&bytes).expect("parse config")
}

#[test]
fn the_prediction_block_is_named_and_shaped_by_its_own_spec() {
    let cfg = tiny_config();
    let mut detected = cfg.clone();
    let decoder = detect_arch(&mut detected).expect("architecture");
    assert_eq!(decoder.name, "qwen4_moe");
    let prediction = (decoder
        .prediction
        .expect("qwen4 declares a prediction block"))();
    assert_eq!(prediction.name, "qwen4_mtp");

    let model = mcf::SafetensorsModel::open(fixture_dir()).expect("safetensors");
    let available: Vec<String> = model
        .sorted_names()
        .into_iter()
        .filter(|name| name.starts_with("mtp."))
        .collect();
    assert_eq!(available.len(), 31, "the fixture carries the reference set");

    let inventory = prediction.inventory.as_ref().expect("inventory");
    inventory.validate_config(&cfg).expect("config accepted");
    let geometry: Vec<LayerGeometry> =
        mantle_engine::loader::resolve_layer_configs(&cfg, &prediction)
            .expect("block configs")
            .iter()
            .map(mantle_engine::loader::LayerLoadConfig::geometry)
            .collect();
    let expected = inventory.tensor_names(&cfg);
    let missing: Vec<&String> = expected.iter().filter(|n| !available.contains(n)).collect();
    let extra: Vec<&String> = available.iter().filter(|n| !expected.contains(n)).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "prediction inventory differs:\n  missing: {missing:#?}\n  extra: {extra:#?}"
    );
    for name in &available {
        let tensor = model.tensor(name).unwrap_or_else(|| panic!("{name}"));
        let want = inventory
            .expected_shape(&cfg, &geometry, name, TensorWidth::Logical)
            .unwrap_or_else(|err| panic!("{err}"));
        let got: Vec<u64> = tensor.info.shape.iter().map(|&dim| dim as u64).collect();
        assert_eq!(got, want, "{name} shape");
    }
    // The block's namespace is the spec's to police: a prefix tensor the spec
    // does not name is refused rather than ignored.
    assert!(inventory.refuses_unlisted(&cfg, "mtp.layers.0.mlp.gate.weight"));
    assert!(!inventory.refuses_unlisted(&cfg, "model.language_model.embed_tokens.weight"));
}

#[test]
fn a_block_count_the_reference_does_not_implement_is_refused() {
    let mut detected = tiny_config();
    let decoder = detect_arch(&mut detected).expect("architecture");
    let prediction = (decoder.prediction.expect("prediction block"))();
    let inventory = prediction.inventory.as_ref().expect("inventory");

    let mut two = tiny_config();
    two.num_mtp_layers = 2;
    let error = inventory
        .validate_config(&two)
        .expect_err("two prediction blocks");
    assert!(error.contains("num_mtp_layers 2"), "{error}");

    let mut dedicated = tiny_config();
    dedicated.mtp_use_dedicated_embeddings = true;
    let error = inventory
        .validate_config(&dedicated)
        .expect_err("dedicated embeddings");
    assert!(error.contains("share"), "{error}");
}

#[test]
fn the_loader_builds_the_block_only_when_asked() {
    let path = fixture_dir().join("tiny.mcf");
    let plain = load_model(&path, 0, &LoadOptions::default()).expect("load without mtp");
    assert!(
        plain.nextn_mtp.is_none(),
        "the block is never inferred from the container"
    );

    let options = LoadOptions {
        load_mtp: true,
        ..LoadOptions::default()
    };
    let instance = load_model(&path, 0, &options).expect("load with mtp");
    let mtp = instance.nextn_mtp.as_deref().expect("loaded block");
    let cfg = tiny_config();
    let hidden = usize::try_from(cfg.hidden_size).expect("hidden");
    let streams = usize::try_from(cfg.hc_count).expect("streams");
    let rank = usize::try_from(cfg.hc_lowrank).expect("rank");

    assert_eq!(mtp.embedding_norm.values.len(), hidden);
    // One RMS over the whole trunk residual, not one per stream.
    assert_eq!(mtp.hidden_norm.values.len(), streams * hidden);
    assert_eq!(
        (mtp.embedding_proj.rows(), mtp.embedding_proj.cols()),
        (hidden, hidden)
    );
    assert_eq!(
        (mtp.hidden_proj.rows(), mtp.hidden_proj.cols()),
        (hidden, hidden)
    );

    let layer = &mtp.layer;
    // The block's tensors are `mtp.layers.0.*`; its runtime address is one past
    // the decoder so nothing aliases a decoder layer's cache.
    assert_eq!(layer.index, instance.layers.len());
    assert!(
        !layer.is_recurrent,
        "the prediction block is full attention"
    );
    assert!(
        layer.qsa_indexer.is_some(),
        "the block carries its own indexer"
    );
    assert!(layer.moe.is_some(), "the block is routed");
    let Residual::Streams { attn, ffn } = &layer.residual else {
        panic!("the block runs on residual streams");
    };
    assert_eq!(
        (attn.down.rows(), attn.down.cols()),
        (rank, streams * hidden)
    );
    assert_eq!((ffn.up.rows(), ffn.up.cols()), (streams * hidden, rank));

    let head = &mtp.head_mixer;
    assert_eq!(head.streams, streams);
    assert!(head.inject.is_none(), "the head mixer writes nothing back");
    assert_eq!(
        (head.down.rows(), head.down.cols()),
        (rank, streams * hidden)
    );

    // The one-centred norms gain exactly one at load, as the decoder's do.
    let raw = open_container(&path).expect("open").model;
    let stored = raw
        .read_f32("mtp.pre_fc_norm_embedding.weight")
        .expect("stored norm");
    assert!(
        mtp.embedding_norm
            .values
            .iter()
            .zip(&stored)
            .all(|(got, raw)| *got == raw + 1.0)
    );
}

/// The published container's own prediction block, checked by name and shape
/// against the spec. This is the only gate that sees the real geometry (four
/// streams of `4 x 2048`, a rank-256 mixer, 256 experts), so a shape rule that
/// only holds at the fixture's scale fails here. Skips when the checkpoint is
/// absent.
#[cfg(feature = "full-parity")]
#[test]
fn the_published_container_carries_the_block_the_spec_describes() {
    let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string());
    let path = PathBuf::from(dir).join("Qwen4-35B-A3B.nq4-32-q8.mcf");
    if !path.exists() {
        eprintln!("skipping: {} is absent", path.display());
        return;
    }
    let container = open_container(&path).expect("open");
    let cfg = container.config.clone();
    assert_eq!(
        cfg.num_mtp_layers, 1,
        "the published config declares one block"
    );

    let mut detected = cfg.clone();
    let decoder = detect_arch(&mut detected).expect("architecture");
    let prediction = (decoder.prediction.expect("prediction block"))();
    let inventory = prediction.inventory.as_ref().expect("inventory");
    inventory.validate_config(&cfg).expect("config accepted");
    let geometry: Vec<LayerGeometry> =
        mantle_engine::loader::resolve_layer_configs(&cfg, &prediction)
            .expect("block configs")
            .iter()
            .map(mantle_engine::loader::LayerLoadConfig::geometry)
            .collect();
    let expected = inventory.tensor_names(&cfg);
    assert_eq!(expected.len(), 31, "the reference block's tensor set");
    for name in &expected {
        let entry = container
            .model
            .tensor(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let want = inventory
            .expected_shape(&cfg, &geometry, name, TensorWidth::Logical)
            .unwrap_or_else(|err| panic!("{err}"));
        let got: Vec<u64> = entry.shape.iter().map(|&dim| dim as u64).collect();
        assert_eq!(got, want, "{name} shape");
    }

    // The same tensors through the production loader: the real 1.72 GiB block,
    // built the way `--mtp` builds it.
    let options = LoadOptions::default();
    let mtp = mantle_engine::loader::load_nextn_mtp_weights(
        &container.model,
        &cfg,
        &container.spec,
        &options,
    )
    .expect("load the published prediction block");
    let hidden = usize::try_from(cfg.hidden_size).expect("hidden");
    let streams = usize::try_from(cfg.hc_count).expect("streams");
    assert_eq!(mtp.embedding_norm.values.len(), hidden);
    assert_eq!(mtp.hidden_norm.values.len(), streams * hidden);
    assert_eq!(
        mtp.layer.index,
        usize::try_from(cfg.num_hidden_layers).expect("layers")
    );
    assert!(mtp.layer.qsa_indexer.is_some());
    assert!(mtp.head_mixer.inject.is_none());
    // The published block is a full Qwen4 layer: 256 experts, top-8, 512 wide.
    let moe = mtp.layer.moe.as_ref().expect("routed block");
    assert_eq!(moe.experts.len(), 256);
}
