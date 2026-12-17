//! The tiny Qwen4 model through the shared decoder, against the reference.
//!
//! `oracle/qwen4_moe/tiny.json` holds the reference's streams after every
//! layer, each routed block's output, the indexer's selected positions, and
//! the logits, for a 24-token prompt with an EOS at position 9. Up to
//! `dense_positions` the indexer keeps every position; past it, attention
//! reads a selection, so those positions gate the indexer.

use std::collections::BTreeSet;
use std::path::PathBuf;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::{Instance, TraceSink};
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

/// Per-position captures: `streams[layer + 1]` (index 0 is the embedding)
/// and `moe[layer]`, each a list of rows in position order, and every
/// selection as `(layer, positions)` in call order.
#[derive(Default)]
struct Capture {
    streams: Vec<Vec<Vec<f32>>>,
    moe: Vec<Vec<Vec<f32>>>,
    selections: Vec<(usize, Vec<usize>)>,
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

    fn attention_selection(&mut self, layer: usize, positions: &[usize]) {
        self.selections.push((layer, positions.to_vec()));
    }
}

fn load() -> Instance {
    load_model(oracle("tiny-model/tiny.mcf"), 0, &LoadOptions::default()).expect("load")
}

fn ids(fixture: &Value) -> Vec<i32> {
    fixture["input_ids"]
        .as_array()
        .expect("input_ids")
        .iter()
        .map(|v| v.as_i64().expect("id") as i32)
        .collect()
}

fn read_fixture() -> Value {
    serde_json::from_slice(&std::fs::read(oracle("tiny.json")).expect("tiny.json")).expect("json")
}

#[test]
fn tiny_decoder_matches_the_reference_at_every_position() {
    let fixture = read_fixture();
    let instance = load();
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let layer_count = instance.layers.len();
    let dense = fixture["dense_positions"]
        .as_u64()
        .expect("dense_positions") as usize;
    let ids = ids(&fixture);
    let width = 4 * hidden;

    let mut model = Model::new(instance).expect("model");
    let mut capture = Capture::default();
    let mut logits = Vec::new();
    for &id in &ids {
        logits.push(
            model
                .forward_token_with_trace(id, &mut capture)
                .expect("forward"),
        );
    }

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

    // The selections, position by position, as sets: the reference pads
    // with -1 and does not order them.
    for entry in fixture["indexer"].as_array().expect("indexer") {
        let layer = entry["layer"].as_u64().expect("layer") as usize;
        let flat: Vec<i64> = entry["indices"]
            .as_array()
            .expect("indices")
            .iter()
            .map(|v| v.as_i64().expect("index"))
            .collect();
        let per_position = flat.len() / ids.len();
        let ours: Vec<&Vec<usize>> = capture
            .selections
            .iter()
            .filter(|(l, _)| *l == layer)
            .map(|(_, positions)| positions)
            .collect();
        assert_eq!(
            ours.len(),
            ids.len() - dense,
            "layer {layer}: one selection per sparse position"
        );
        for (pos, row) in flat.chunks(per_position).enumerate() {
            let want: BTreeSet<usize> = row
                .iter()
                .filter(|&&i| i >= 0)
                .map(|&i| i as usize)
                .collect();
            if pos < dense {
                assert_eq!(want, (0..=pos).collect(), "layer {layer} @{pos} is dense");
                continue;
            }
            let got: BTreeSet<usize> = ours[pos - dense].iter().copied().collect();
            assert_eq!(got, want, "layer {layer} selection @{pos}");
        }
    }

    let mut worst = 0.0f32;
    let mut check = |what: String, got: &[f32], want: &[f32]| {
        let diff = max_abs(got, want);
        assert!(diff <= TOLERANCE, "{what}: max |diff| {diff:.3e}");
        worst = worst.max(diff);
    };
    for pos in 0..ids.len() {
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
    let shifted = (0..ids.len() - 1)
        .map(|pos| max_abs(&logits[pos], &want_logits[pos + 1]))
        .fold(f32::INFINITY, f32::min);
    let skipped = (1..layer_count)
        .flat_map(|layer| (0..ids.len()).map(move |pos| (layer, pos)))
        .map(|(layer, pos)| max_abs(&capture.streams[layer + 1][pos], &layers[layer - 1][pos]))
        .fold(f32::INFINITY, f32::min);

    // And the indexer's: the same weights with a budget that keeps every
    // block attend densely, which must miss the sparse positions.
    let mut unbounded = load();
    for indexer in unbounded
        .layers
        .iter_mut()
        .filter_map(|l| l.qsa_indexer.as_mut())
    {
        indexer.budget = 4 * ids.len();
    }
    let mut dense_model = Model::new(unbounded).expect("model");
    let mut dense_late = 0.0f32;
    for (pos, &id) in ids.iter().enumerate() {
        let row = dense_model.forward_token(id).expect("forward");
        let diff = max_abs(&row, &want_logits[pos]);
        if pos < dense {
            assert!(diff <= TOLERANCE, "unbounded budget @{pos}: {diff:.3e}");
        } else {
            dense_late = dense_late.max(diff);
        }
    }
    eprintln!(
        "worst residual {worst:.3e}; wrong position {shifted:.3e}, skipped layer \
         {skipped:.3e}, dense past the threshold {dense_late:.3e}"
    );
    assert!(
        shifted > 100.0 * TOLERANCE
            && skipped > 100.0 * TOLERANCE
            && dense_late > 100.0 * TOLERANCE
    );

    // The production prefill after a reset, which must also clear the
    // n-gram history, conv state and compressed keys, lands on the same
    // logits.
    model.reset();
    let prefilled = model.prefill(&ids).expect("prefill");
    let diff = max_abs(&prefilled, &want_logits[ids.len() - 1]);
    assert!(diff <= TOLERANCE, "prefill logits: max |diff| {diff:.3e}");
}

#[test]
fn attention_weights_capture_is_bit_identical_and_normalized() {
    #[derive(Default)]
    struct WeightSink {
        selections: Vec<(usize, Vec<usize>)>,
        weights: Vec<(usize, usize, Vec<f32>)>,
    }

    impl TraceSink for WeightSink {
        fn wants_attention_weights(&self) -> bool {
            true
        }

        fn attention_selection(&mut self, layer: usize, positions: &[usize]) {
            self.selections.push((layer, positions.to_vec()));
        }

        fn attention_weights(&mut self, layer: usize, start: usize, weights: &[f32]) {
            self.weights.push((layer, start, weights.to_vec()));
        }
    }

    let fixture = read_fixture();
    let ids = ids(&fixture);
    let dense = fixture["dense_positions"]
        .as_u64()
        .expect("dense_positions") as usize;

    let mut plain = Model::new(load()).expect("plain model");
    let mut traced = Model::new(load()).expect("traced model");
    let mut sink = WeightSink::default();

    for (pos, &id) in ids.iter().enumerate() {
        let a = plain.forward_token(id).expect("plain");
        let sel_before = sink.selections.len();
        let w_before = sink.weights.len();
        let b = traced
            .forward_token_with_trace(id, &mut sink)
            .expect("traced");
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "pos {pos}: capturing attention weights must be bit-identical"
        );
        let new_w = &sink.weights[w_before..];
        let new_sel = &sink.selections[sel_before..];
        assert_eq!(new_w.len(), 2, "pos {pos}: two QSA attention layers");
        if pos < dense {
            assert!(new_sel.is_empty());
            for (_, start, w) in new_w {
                assert_eq!(*start, 0);
                assert_eq!(w.len(), pos + 1);
                let sum: f32 = w.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "pos {pos} weight sum {sum}");
                assert!(w.iter().all(|&p| p >= 0.0));
            }
        } else {
            assert_eq!(new_sel.len(), 2);
            for ((sel_layer, sel_pos), (w_layer, start, w)) in new_sel.iter().zip(new_w) {
                assert_eq!(sel_layer, w_layer);
                assert_eq!(*start, 0);
                assert_eq!(w.len(), sel_pos.len());
                let sum: f32 = w.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-5,
                    "pos {pos} sparse weight sum {sum}"
                );
                assert!(w.iter().all(|&p| p >= 0.0));
            }
        }
    }

    struct OptOutSink;
    impl TraceSink for OptOutSink {
        fn attention_weights(&mut self, _layer: usize, _start: usize, _weights: &[f32]) {
            panic!("attention_weights must not be called when wants_attention_weights is false");
        }
    }
    traced.reset();
    let _ = traced
        .forward_token_with_trace(ids[0], &mut OptOutSink)
        .expect("opt-out trace");
}
