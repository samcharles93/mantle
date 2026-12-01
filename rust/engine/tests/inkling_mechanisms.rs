//! Mechanism-level gates for the Inkling-2-Mini attention pre-processing.
//!
//! Each gate ties three sources: weights from `tiny.mcf`, input from
//! `tiny.json`, expected output from a captured mechanism entry. The sink
//! projection was the first; the rest follow in forward order.

mod common;

use mantle_engine::inkling::{InklingWeights, rms_norm};

/// Largest accepted deviation for gates that run a dense projection. A 64-term
/// f32 dot product against torch's CPU linear lands around 1e-7.
const PROJECTION_TOL: f32 = 1e-5;

fn weights() -> InklingWeights {
    InklingWeights::open(common::tiny_container()).expect("load tiny container")
}

#[test]
fn layer0_sink_matches_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);

    let hidden = weights.config.hidden_size;
    let input = common::step_input(pass, 0);
    let expected = common::mechanism_values(pass, "model.layers.0.self_attn.sink_proj");
    let norm = weights
        .f32_tensor("model.llm.layers.0.attn_norm.weight")
        .expect("attn norm");
    let sink = weights
        .f32_tensor("model.llm.layers.0.attn.attn_sink_proj.weight")
        .expect("sink weights");
    let (sink_rows, sink_cols) = sink.rows_cols().expect("sink shape");
    assert_eq!(sink_cols, hidden);

    let seq = input.len() / hidden;
    assert_eq!(seq, 7);
    assert_eq!(expected.len(), seq * sink_rows);

    let eps = weights.config.rms_norm_eps as f32;
    let mut diff = 0.0f32;
    let mut wrong = 0.0f32;
    let mut normed = vec![0.0f32; hidden];
    for position in 0..seq {
        let x = &input[position * hidden..(position + 1) * hidden];
        // The sink reads the normed attention input, `rms(x) * attn_norm`, not
        // the raw input. Layer 0 has no attention query, so the step input is
        // the attention input.
        rms_norm(&mut normed, x, &norm.values, eps).expect("rms_norm");
        let mut logits = vec![0.0f32; sink_rows];
        sink.matvec(&normed, &mut logits).expect("matvec");
        let mut raw_logits = vec![0.0f32; sink_rows];
        sink.matvec(x, &mut raw_logits).expect("matvec");
        for head in 0..sink_rows {
            diff = diff.max((logits[head] - expected[position * sink_rows + head]).abs());
            wrong = wrong.max((raw_logits[head] - expected[position * sink_rows + head]).abs());
        }
    }
    println!("layer 0 sink: max |diff| {diff:.3e}, wrong input {wrong:.3e}");
    assert!(diff < PROJECTION_TOL, "sink max |diff| {diff:.3e}");
    assert!(
        PROJECTION_TOL < wrong,
        "wrong-input error {wrong:.3e} does not exceed the {PROJECTION_TOL:.0e} tolerance"
    );
}
