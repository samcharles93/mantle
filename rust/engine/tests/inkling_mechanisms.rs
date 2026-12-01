//! Mechanism-level gates for the Inkling-2-Mini attention pre-processing.
//!
//! Each gate ties three sources: weights from `tiny.mcf`, input from
//! `tiny.json`, expected output from a captured mechanism entry. The sink
//! projection was the first; the rest follow in forward order.

mod common;

use mantle_engine::inkling::{InklingWeights, rms_norm, rms0};
use mantle_testkit::max_abs_diff_checked;

/// Largest accepted deviation for gates that run a dense projection. A 64-term
/// f32 dot product against torch's CPU linear lands around 1e-7.
const PROJECTION_TOL: f32 = 1e-5;

/// Largest accepted deviation for gates that apply an elementwise norm or clip
/// to a captured tensor.
const ELEMENTWISE_TOL: f32 = 1e-6;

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

/// The unweighted value norm after the value convolution, `rms0(v; rms_norm_eps)`.
///
/// The convolution is the next unit, so this gate starts from the captured
/// `v_proj.sconv` output and checks the norm alone. Sliding and full layers
/// both use the config epsilon here; the block stack's literal 1e-6 is a
/// different call site.
#[test]
fn value_norm_matches_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let eps = weights.config.rms_norm_eps as f32;
    for layer in [0usize, 3, 5, 11] {
        let kv_heads = weights.config.kv_heads_for(layer);
        let head_dim = weights.config.head_dim_for(layer);
        let conv = common::mechanism_values(
            pass,
            &format!("model.layers.{layer}.self_attn.v_proj.sconv"),
        );
        let expected =
            common::mechanism_values(pass, &format!("model.layers.{layer}.self_attn.v_proj.norm"));
        let other = common::mechanism_values(
            pass,
            &format!("model.layers.{layer}.self_attn.k_proj.sconv"),
        );
        assert_eq!(conv.len(), 7 * kv_heads * head_dim);
        assert_eq!(conv.len(), expected.len());
        assert_eq!(conv.len(), other.len());

        let mut got = vec![0.0f32; conv.len()];
        let mut wrong_source = vec![0.0f32; conv.len()];
        let mut wrong_form = vec![0.0f32; conv.len()];
        for head in 0..conv.len() / head_dim {
            let range = head * head_dim..(head + 1) * head_dim;
            rms0(&mut got[range.clone()], &conv[range.clone()], eps);
            rms0(&mut wrong_source[range.clone()], &other[range.clone()], eps);
            // The L2 form normalises by the sum with a fixed 1e-6, not the
            // mean square with the config epsilon.
            let scale =
                1.0 / (conv[range.clone()].iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for (slot, value) in wrong_form[range.clone()]
                .iter_mut()
                .zip(&conv[range.clone()])
            {
                *slot = value * scale;
            }
        }
        let diff = max_abs_diff_checked(&got, &expected, "value norm");
        let source = max_abs_diff_checked(&wrong_source, &expected, "wrong source");
        let form = max_abs_diff_checked(&wrong_form, &expected, "l2 form");
        println!(
            "value norm layer {layer}: max |diff| {diff:.3e}, wrong source {source:.3e}, \
             l2 form {form:.3e}"
        );
        assert!(
            diff < ELEMENTWISE_TOL,
            "layer {layer} value norm {diff:.3e}"
        );
        assert!(
            ELEMENTWISE_TOL < source,
            "layer {layer} wrong-source error {source:.3e} is not above the tolerance"
        );
        assert!(
            ELEMENTWISE_TOL < form,
            "layer {layer} L2-form error {form:.3e} is not above the tolerance"
        );
    }
}
