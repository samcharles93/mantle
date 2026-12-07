//! The tiny Qwen4 model through the shared decoder, against the reference.
//!
//! `oracle/qwen4_moe/tiny.json` holds the reference's streams after every
//! layer, each routed block's output, and the logits, for a 24-token prompt
//! with an EOS at position 9. The decoder attends densely, which is what the
//! reference's indexer selects up to `dense_positions`; the context stops
//! there, and every capture before it must match.

use std::path::PathBuf;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::TraceSink;
use serde_json::Value;

/// Both sides run in f32; the residual is summation order and the fixture's
/// eight significant digits.
const TOLERANCE: f32 = 2e-6;

fn oracle(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle/qwen4_moe")
        .join(name)
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_f64().expect("number") as f32)
        .collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Per-position captures: `streams[layer + 1]` (index 0 is the embedding),
/// and `moe[layer]`, each a list of rows in position order.
#[derive(Default)]
struct Capture {
    streams: Vec<Vec<Vec<f32>>>,
    moe: Vec<Vec<Vec<f32>>>,
}

impl TraceSink for Capture {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        let slot = (layer + 1) as usize;
        if self.streams.len() <= slot {
            self.streams.resize(slot + 1, Vec::new());
        }
        self.streams[slot].push(values.to_vec());
    }

    fn ffn_output(&mut self, layer: usize, values: &[f32]) {
        if self.moe.len() <= layer {
            self.moe.resize(layer + 1, Vec::new());
        }
        self.moe[layer].push(values.to_vec());
    }
}

#[test]
fn tiny_decoder_matches_the_reference_where_attention_is_dense() {
    let fixture: Value =
        serde_json::from_slice(&std::fs::read(oracle("tiny.json")).expect("tiny.json"))
            .expect("json");
    let instance =
        load_model(oracle("tiny-model/tiny.mcf"), 0, &LoadOptions::default()).expect("load");
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let layer_count = instance.layers.len();
    let dense = fixture["dense_positions"]
        .as_u64()
        .expect("dense_positions") as usize;
    let ids: Vec<i32> = fixture["input_ids"]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|v| v.as_i64().expect("id") as i32)
        .collect();
    let width = 4 * hidden;

    let mut model = Model::new(instance).expect("model");
    assert_eq!(
        model.max_context(),
        dense,
        "the context stops where dense is exact"
    );
    let mut capture = Capture::default();
    let mut logits = Vec::new();
    for &id in &ids[..dense] {
        logits.push(
            model
                .forward_token_with_trace(id, &mut capture)
                .expect("forward"),
        );
    }
    assert!(
        model.forward_token(ids[dense]).is_err(),
        "a position the indexer would thin out is refused"
    );

    let rows = |value: &Value, row: usize| -> Vec<Vec<f32>> {
        floats(value).chunks(row).map(<[f32]>::to_vec).collect()
    };
    let embedding = rows(&fixture["embedding_streams"], width);
    let layers: Vec<Vec<Vec<f32>>> = fixture["layers"]
        .as_array()
        .expect("layers")
        .iter()
        .map(|layer| rows(layer, width))
        .collect();
    let moe: Vec<Vec<Vec<f32>>> = fixture["mlp"]
        .as_array()
        .expect("mlp")
        .iter()
        .map(|layer| rows(layer, hidden))
        .collect();
    let want_logits = rows(&fixture["logits"], vocab);
    assert_eq!(layers.len(), layer_count);

    let mut worst = 0.0f32;
    let mut check = |what: String, got: &[f32], want: &[f32]| {
        let diff = max_abs(got, want);
        assert!(diff <= TOLERANCE, "{what}: max |diff| {diff:.3e}");
        worst = worst.max(diff);
    };
    for pos in 0..dense {
        check(
            format!("embedding @{pos}"),
            &capture.streams[0][pos],
            &embedding[pos],
        );
        for layer in 0..layer_count {
            check(
                format!("layer {layer} streams @{pos}"),
                &capture.streams[layer + 1][pos],
                &layers[layer][pos],
            );
            check(
                format!("layer {layer} moe @{pos}"),
                &capture.moe[layer][pos],
                &moe[layer][pos],
            );
        }
        check(format!("logits @{pos}"), &logits[pos], &want_logits[pos]);
    }

    // Discrimination: the same comparisons against the wrong row. The
    // neighbouring position stands for an off-by-one in the n-gram history
    // or the cache, the previous layer for a dropped write-back.
    let shifted = (0..dense - 1)
        .map(|pos| max_abs(&logits[pos], &want_logits[pos + 1]))
        .fold(f32::INFINITY, f32::min);
    let skipped = (1..layer_count)
        .flat_map(|layer| (0..dense).map(move |pos| (layer, pos)))
        .map(|(layer, pos)| max_abs(&capture.streams[layer + 1][pos], &layers[layer - 1][pos]))
        .fold(f32::INFINITY, f32::min);
    eprintln!(
        "worst residual {worst:.3e}; wrong position {shifted:.3e}, skipped layer {skipped:.3e}"
    );
    assert!(shifted > 100.0 * TOLERANCE && skipped > 100.0 * TOLERANCE);

    // The production prefill after a reset, which must also clear the
    // n-gram history and conv state, lands on the same logits.
    model.reset();
    let prefilled = model.prefill(&ids[..dense]).expect("prefill");
    let diff = max_abs(&prefilled, &want_logits[dense - 1]);
    assert!(diff <= TOLERANCE, "prefill logits: max |diff| {diff:.3e}");
}
