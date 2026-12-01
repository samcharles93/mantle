//! The first mechanism-level gate: the attention sink projection.
//!
//! Sink logits are `W_sink x` where `x` is layer 0's attention input, which is
//! the raw embedding (layer 0 has no attention query, so no block residual).
//! The weights come from the committed container, the input from the captured
//! step, and the expected output from the captured `sink_proj` entry, so this
//! ties fixture, container and primitive together for one mechanism.

use std::path::PathBuf;

use mantle_engine::inkling::{InklingWeights, dense_matvec_f32, rms0};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("inkling")
        .join(name)
}

fn flatten(value: &serde_json::Value, out: &mut Vec<f32>) {
    match value {
        serde_json::Value::Array(items) => items.iter().for_each(|item| flatten(item, out)),
        serde_json::Value::Number(number) => out.push(number.as_f64().unwrap_or(0.0) as f32),
        _ => panic!("unexpected JSON leaf"),
    }
}

#[test]
fn layer0_sink_matches_the_reference() {
    let container = fixture("tiny-model").join("tiny.mcf");
    let reference = fixture("tiny.json");
    assert!(container.exists(), "missing {}", container.display());
    assert!(reference.exists(), "missing {}", reference.display());

    let weights = InklingWeights::open(&container).expect("load container");
    let sink = weights
        .tensor("model.llm.layers.0.attn.attn_sink_proj.weight")
        .expect("sink weights");
    assert_eq!(sink.shape, vec![4, 64]);
    let w = weights
        .bytes("model.llm.layers.0.attn.attn_sink_proj.weight")
        .expect("bytes");
    let norm = weights
        .tensor("model.llm.layers.0.attn_norm.weight")
        .expect("attn norm");
    assert_eq!(norm.shape, vec![64]);
    let norm_bytes = weights
        .bytes("model.llm.layers.0.attn_norm.weight")
        .expect("norm bytes");
    let norm_weight: Vec<f32> = norm_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();

    let raw = std::fs::read(&reference).expect("reference");
    let doc: serde_json::Value = serde_json::from_slice(&raw).expect("json");
    let pass = &doc["passes"][0];
    let mut input = Vec::new();
    flatten(&pass["steps"][0]["input"], &mut input);
    let expected: Vec<f32> = {
        let entry = pass["mechanisms"]
            .as_array()
            .expect("mechanisms")
            .iter()
            .find(|m| m["name"] == "model.layers.0.self_attn.sink_proj")
            .expect("sink entry");
        let mut values = Vec::new();
        flatten(&entry["output"], &mut values);
        values
    };
    let seq = input.len() / 64;
    assert_eq!(seq, 7);
    assert_eq!(expected.len(), seq * 4);

    let mut diff = 0.0f32;
    let mut normed = vec![0.0f32; 64];
    for position in 0..seq {
        // The sink reads the attention input through `rms(x; attn_norm)`.
        rms0(
            &mut normed,
            &input[position * 64..(position + 1) * 64],
            1e-6,
        );
        for (value, weight) in normed.iter_mut().zip(&norm_weight) {
            *value *= weight;
        }
        let mut logits = [0.0f32; 4];
        dense_matvec_f32(w, 4, 64, &normed, &mut logits).expect("matvec");
        for head in 0..4 {
            diff = diff.max((logits[head] - expected[position * 4 + head]).abs());
        }
    }
    assert!(diff < 1e-5, "sink max |diff| {diff:.3e}");
    println!("layer 0 sink: max |diff| {diff:.3e}");
}
