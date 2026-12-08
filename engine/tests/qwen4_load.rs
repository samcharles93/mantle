//! The tiny Qwen4 container through the shared loader.
//!
//! `oracle/qwen4_moe/tiny-model/tiny.mcf` is `mantle pack` of the tiny
//! checkpoint. The loader must build every mechanism where the config puts it
//! and nowhere else: streams on every layer and before the head, the n-gram
//! block on the one `ple_layer_ids` layer, an indexer on each attention layer,
//! and the routed block with halves-ordered experts, softmax routing, and a
//! gated shared expert. One-centred norms gain exactly one at load; the gated
//! DeltaNet norm is plain and must not.

use std::path::PathBuf;

use mantle_engine::loader::{LoadOptions, load_model, open_container};
use mantle_engine::runtime::{GateActivation, HeadInput, MoEExperts, Residual, StackedRows};

fn tiny_container() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("qwen4_moe")
        .join("tiny-model")
        .join("tiny.mcf")
}

#[test]
fn tiny_container_builds_every_mechanism_in_place() {
    let path = tiny_container();
    assert!(path.exists(), "fixture missing: {}", path.display());
    let raw = open_container(&path).expect("open");
    let read = |name: &str| raw.model.read_f32(name).expect(name);
    let instance = load_model(&path, 0, &LoadOptions::default()).expect("load");
    assert_eq!(instance.layers.len(), 8);

    let HeadInput::Streams(head) = &instance.head_input else {
        panic!("the head reads the streams through a mixer");
    };
    assert!(head.inject.is_none(), "the head mixer writes nothing back");
    let p = "model.language_model.";
    let head_norm = read(&format!("{p}hyper_connection_mixer.hc_norm.weight"));
    assert!(
        head.norm
            .values
            .iter()
            .zip(&head_norm)
            .all(|(got, raw)| *got == raw + 1.0),
        "the head mixer norm is one-centred"
    );

    for (index, layer) in instance.layers.iter().enumerate() {
        let attention = index == 3 || index == 7;
        let Residual::Streams { attn, ffn } = &layer.residual else {
            panic!("layer {index} has no streams");
        };
        assert_eq!((attn.streams, ffn.streams), (4, 4));
        assert!(attn.inject.is_some() && ffn.inject.is_some());
        let raw_norm = read(&format!(
            "{p}layers.{index}.attn_hyper_connection.hc_norm.weight"
        ));
        assert!(
            attn.norm
                .values
                .iter()
                .zip(&raw_norm)
                .all(|(got, raw)| *got == raw + 1.0),
            "layer {index} attention mixer norm is one-centred"
        );

        assert_eq!(
            layer.ngram_embed.is_some(),
            index == 1,
            "n-gram block on layer {index}"
        );
        assert_eq!(
            layer.qsa_indexer.is_some(),
            attention,
            "indexer on layer {index}"
        );
        assert_eq!(
            layer.delta_net.is_some(),
            !attention,
            "DeltaNet on layer {index}"
        );
        if let Some(delta) = &layer.delta_net {
            assert_eq!(delta.output_gate, GateActivation::Sigmoid);
            let raw_norm = read(&format!("{p}layers.{index}.linear_attn.norm.weight"));
            assert_eq!(
                delta.norm.values, raw_norm,
                "the gated DeltaNet norm stays plain"
            );
        }

        let moe = layer
            .moe
            .as_ref()
            .unwrap_or_else(|| panic!("layer {index} routes"));
        assert_eq!(moe.top_k, 2);
        assert_eq!(moe.router_score, mantle_ops::RouterScore::Softmax);
        let MoEExperts::Stacked(stacked) = &moe.experts else {
            panic!("layer {index} experts are stacked");
        };
        assert_eq!(stacked.rows, StackedRows::Halves);
        assert_eq!((stacked.experts, stacked.intermediate), (8, 16));
        let shared = moe.shared.as_ref().expect("shared expert");
        assert_eq!(shared.intermediate, 24);
        assert!(shared.output_gate.is_some());
    }

    let ngram = instance.layers[1]
        .ngram_embed
        .as_ref()
        .expect("n-gram block");
    assert_eq!(ngram.head_sizes, [97, 101, 103, 107]);
    assert_eq!(ngram.head_offsets, [0, 97, 198, 301]);
    assert_eq!(
        (ngram.shards.len(), ngram.shard_rows, ngram.head_dim),
        (4, 102, 8)
    );
    assert_eq!((ngram.eos_token, ngram.conv_dilation), (1, 3));

    let indexer = instance.layers[3].qsa_indexer.as_ref().expect("indexer");
    assert_eq!((indexer.heads, indexer.head_dim), (8, 16));
    assert_eq!((indexer.budget, indexer.compress_ratio), (8, 4));
}
