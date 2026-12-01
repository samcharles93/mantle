//! Mechanism-level gates for the Inkling-2-Mini attention pre-processing.
//!
//! Each gate ties three sources: weights from `tiny.mcf`, input from
//! `tiny.json`, expected output from a captured mechanism entry. The sink
//! projection was the first; the rest follow in forward order.

mod common;

use mantle_engine::inkling::{F32Tensor, InklingWeights};
use mantle_ops::{
    DynamicConvGeometry, MoeGeometry, RelativeBiasGeometry, RouterGeometry,
    block_attention_residual, l2_clip_headwise, log_scale_positions, relative_position_bias,
    rms_norm, rms0, routed_experts, scaled_l2_clip_headwise, short_conv_dynamic, short_conv_static,
    softcap, topk_router,
};
use mantle_testkit::max_abs_diff_checked;
use serde_json::Value;

/// Largest accepted deviation for gates that run a dense projection. A 64-term
/// f32 dot product against torch's CPU linear lands around 1e-7.
const PROJECTION_TOL: f32 = 1e-5;

/// Largest accepted deviation for gates that apply an elementwise norm or clip
/// to a captured tensor. The 24-token value norm measures 4.8e-7, a few ulps;
/// the smallest wrong-source error any such gate asserts against is 0.18.
const ELEMENTWISE_TOL: f32 = 1e-5;

/// Largest accepted deviation for the final attention, output norm, head and
/// logit softcap. The softcap changes the fixture's logits by at most 4.8e-5,
/// so this gate uses 1e-6 to keep a dropped softcap visible.
const FINAL_TOL: f32 = 1e-6;

/// Largest accepted deviation for the relative-bias contraction. Its four-term
/// dot products land within 6e-9, while the smallest wrong-input error is
/// 2.4e-5, so the bias gate can hold a tighter bound than the projections.
const BIAS_TOL: f32 = 1e-7;

fn weights() -> InklingWeights {
    InklingWeights::open(common::tiny_container()).expect("load tiny container")
}

/// The normed attention input for one block-residual query: `rms(raw) *
/// input_norm`, with the config epsilon. Sliding layers have a single query
/// and one `attn_norm`; full layers have distinct q, k and v queries, and the
/// k/v convolutions read queries 1 and 2 through their own input norms.
fn normed_attention_query(
    weights: &InklingWeights,
    pass: &Value,
    layer: usize,
    query: usize,
    norm: &str,
) -> Vec<f32> {
    let raw = if layer == 0 {
        assert_eq!(query, 0, "layer 0 has a single attention input");
        common::step_input(pass, 0)
    } else {
        common::mechanism_query_values(
            pass,
            &format!("model.layers.{layer}.attention_input"),
            query,
        )
    };
    let weight = weights
        .f32_tensor(&format!("model.llm.layers.{layer}.{norm}.weight"))
        .expect("input norm weight");
    norm_flat(weights, &weight, &raw)
}

/// The normed q input for `layer`: `q_input_norm` on full layers, `attn_norm`
/// on sliding ones.
fn normed_attention_input(weights: &InklingWeights, pass: &Value, layer: usize) -> Vec<f32> {
    let norm = if weights.config.is_full(layer) {
        "q_input_norm"
    } else {
        "attn_norm"
    };
    normed_attention_query(weights, pass, layer, 0, norm)
}

/// The wrong norm: RMS-normalise each position but drop the learned weight.
fn norm_flat_unweighted(weights: &InklingWeights, raw: &[f32]) -> Vec<f32> {
    let hidden = weights.config.hidden_size;
    assert!(hidden > 0 && raw.len().is_multiple_of(hidden));
    let mut normed = vec![0.0f32; raw.len()];
    for position in 0..raw.len() / hidden {
        let range = position * hidden..(position + 1) * hidden;
        rms0(
            &mut normed[range.clone()],
            &raw[range],
            weights.config.rms_norm_eps as f32,
        );
    }
    normed
}

/// Applies a weighted RMSNorm to every position of a flat `[seq, hidden]`
/// tensor.
fn norm_flat(weights: &InklingWeights, weight: &F32Tensor, raw: &[f32]) -> Vec<f32> {
    let hidden = weights.config.hidden_size;
    assert!(hidden > 0 && raw.len().is_multiple_of(hidden));
    let mut normed = vec![0.0f32; raw.len()];
    for position in 0..raw.len() / hidden {
        let range = position * hidden..(position + 1) * hidden;
        rms_norm(
            &mut normed[range.clone()],
            &raw[range],
            &weight.values,
            weights.config.rms_norm_eps as f32,
        );
    }
    normed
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
    assert_eq!(seq, common::seq_len(&doc));
    assert_eq!(expected.len(), seq * sink_rows);

    let eps = weights.config.rms_norm_eps as f32;
    let mut diff = 0.0f32;
    let mut wrong = 0.0f32;
    let mut dropped = 0.0f32;
    let mut normed = vec![0.0f32; hidden];
    for position in 0..seq {
        let x = &input[position * hidden..(position + 1) * hidden];
        // The sink reads the normed attention input, `rms(x) * attn_norm`, not
        // the raw input. Layer 0 has no attention query, so the step input is
        // the attention input.
        rms_norm(&mut normed, x, &norm.values, eps);
        let mut logits = vec![0.0f32; sink_rows];
        sink.matvec(&normed, &mut logits).expect("matvec");
        let mut raw_logits = vec![0.0f32; sink_rows];
        sink.matvec(x, &mut raw_logits).expect("matvec");
        let mut unweighted = vec![0.0f32; hidden];
        rms0(&mut unweighted, x, eps);
        let mut weight_logits = vec![0.0f32; sink_rows];
        sink.matvec(&unweighted, &mut weight_logits)
            .expect("matvec");
        for head in 0..sink_rows {
            diff = diff.max((logits[head] - expected[position * sink_rows + head]).abs());
            wrong = wrong.max((raw_logits[head] - expected[position * sink_rows + head]).abs());
            dropped =
                dropped.max((weight_logits[head] - expected[position * sink_rows + head]).abs());
        }
    }
    println!(
        "layer 0 sink: max |diff| {diff:.3e}, raw input {wrong:.3e}, dropped norm weight \
         {dropped:.3e}"
    );
    assert!(diff < PROJECTION_TOL, "sink max |diff| {diff:.3e}");
    assert!(
        PROJECTION_TOL < wrong,
        "wrong-input error {wrong:.3e} does not exceed the {PROJECTION_TOL:.0e} tolerance"
    );
    assert!(
        PROJECTION_TOL < dropped,
        "dropped-weight error {dropped:.3e} does not exceed the {PROJECTION_TOL:.0e} tolerance"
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
    let seq = common::seq_len(&doc);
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
        assert_eq!(conv.len(), seq * kv_heads * head_dim);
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

/// Runs `wq * x` per position, then the scaled L2 clip, over a flat input.
fn q_clip(
    wq: &F32Tensor,
    scale: &[f32],
    x: &[f32],
    seq: usize,
    head_dim: usize,
    threshold: f32,
) -> Vec<f32> {
    let projected = common::project_seq(wq, x, seq);
    let q_dim = projected.len() / seq;
    let mut out = vec![0.0f32; projected.len()];
    for position in 0..seq {
        let range = position * q_dim..(position + 1) * q_dim;
        scaled_l2_clip_headwise(
            &mut out[range.clone()],
            &projected[range],
            scale,
            head_dim,
            threshold,
        )
        .expect("q clip");
    }
    out
}

/// Splits the difference between a pre-log-scale stage and a scaled stage into
/// the rows where the log factor is 1 (`position + 1 <= floor`) and the rows
/// above it.
fn stage_split(
    unscaled: &[f32],
    scaled: &[f32],
    seq: usize,
    width: usize,
    floor: usize,
) -> (f32, f32) {
    assert_eq!(unscaled.len(), seq * width);
    assert_eq!(scaled.len(), seq * width);
    let mut identity = 0.0f32;
    let mut above = 0.0f32;
    for position in 0..seq {
        let range = position * width..(position + 1) * width;
        let diff = max_abs_diff_checked(&unscaled[range.clone()], &scaled[range], "log stage");
        if position < floor {
            identity = identity.max(diff);
        } else {
            above = above.max(diff);
        }
    }
    (identity, above)
}

/// The scaled L2 clip on sliding layers' query projection.
///
/// The input is the normed attention input, `rms(attention_input) * attn_norm`.
/// The perturbed fixture has a non-unit clip scale and a non-uniform norm
/// weight, so dropping either multiplication is visible and both are asserted.
/// No per-head norm reaches the clip threshold, so the clamp branch itself is
/// still covered only by the unit test.
#[test]
fn sliding_q_clip_matches_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let threshold = weights.config.qk_l2_clip_threshold as f32;
    let seq = common::seq_len(&doc);
    for layer in [0usize, 3] {
        assert!(
            !weights.config.is_full(layer),
            "layer {layer} is not sliding"
        );
        let head_dim = weights.config.head_dim_for(layer);
        let x = normed_attention_input(&weights, pass, layer);
        let raw = common::attention_input(pass, layer);
        let wq = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.wq_du.weight"))
            .expect("wq");
        let scale = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.q_l2_clip.scale"))
            .expect("q clip scale");
        assert_eq!(scale.values.len(), weights.config.q_dim_for(layer));
        let expected =
            common::mechanism_values(pass, &format!("model.layers.{layer}.self_attn.q_proj.norm"));

        let got = q_clip(&wq, &scale.values, &x, seq, head_dim, threshold);
        let wrong_input = q_clip(&wq, &scale.values, &raw, seq, head_dim, threshold);
        let unweighted = norm_flat_unweighted(&weights, &raw);
        let wrong_weight = q_clip(&wq, &scale.values, &unweighted, seq, head_dim, threshold);
        let diff = max_abs_diff_checked(&got, &expected, "sliding q clip");
        let wrong = max_abs_diff_checked(&wrong_input, &expected, "raw attention input");
        let dropped = max_abs_diff_checked(&wrong_weight, &expected, "unweighted norm");

        // For N > 0 the layer input is the captured attention input, not the
        // step input; normalising the step input is the wrong reconstruction.
        let mut wrong_step = 0.0f32;
        if layer > 0 {
            let step = common::step_input(pass, layer);
            let norm_weight = weights
                .f32_tensor(&format!("model.llm.layers.{layer}.attn_norm.weight"))
                .expect("attn norm");
            let normed_step = norm_flat(&weights, &norm_weight, &step);
            let got_step = q_clip(&wq, &scale.values, &normed_step, seq, head_dim, threshold);
            wrong_step = max_abs_diff_checked(&got_step, &expected, "step input");
        }
        println!(
            "sliding q clip layer {layer}: max |diff| {diff:.3e}, raw input {wrong:.3e}, \
             dropped norm weight {dropped:.3e}, step input {wrong_step:.3e}"
        );
        assert!(diff < PROJECTION_TOL, "layer {layer} q clip {diff:.3e}");
        assert!(
            PROJECTION_TOL < wrong,
            "layer {layer} raw-input error {wrong:.3e} is not above the tolerance"
        );
        assert!(
            PROJECTION_TOL < dropped,
            "layer {layer} dropped-weight error {dropped:.3e} is not above the tolerance"
        );
        if layer > 0 {
            assert!(
                PROJECTION_TOL < wrong_step,
                "layer {layer} step-input error {wrong_step:.3e} is not above the tolerance"
            );
        }
    }
}

/// The log-scaled query clip on full layers: scaled clip then per-position
/// log scale.
///
/// The log scale is the identity while `(position + 1) <= floor` and strictly
/// positive above it. The fixture has 24 positions against a floor of 8, so
/// the gate asserts that boundary against the two captured stages, then
/// compares its own clip and log-scale outputs to each stage separately.
#[test]
fn full_q_clip_and_log_scale_match_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let threshold = weights.config.qk_l2_clip_threshold as f32;
    let alpha = weights.config.log_scaling_alpha as f32;
    let floor = weights.config.log_scaling_n_floor;
    let seq = common::seq_len(&doc);
    let positions: Vec<usize> = (0..seq).collect();
    for layer in [5usize, 11] {
        assert!(weights.config.is_full(layer), "layer {layer} is not full");
        let head_dim = weights.config.head_dim_for(layer);
        let q_dim = weights.config.q_dim_for(layer);
        let wq = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.wq_du.weight"))
            .expect("wq");
        let scale = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.q_l2_clip.scale"))
            .expect("q clip scale");
        let x = normed_attention_input(&weights, pass, layer);
        let raw = common::attention_input(pass, layer);

        let clipped = q_clip(&wq, &scale.values, &x, seq, head_dim, threshold);
        let mut scaled = vec![0.0f32; clipped.len()];
        log_scale_positions(&mut scaled, &clipped, q_dim, &positions, alpha, floor)
            .expect("log scale");

        let base = format!("model.layers.{layer}.self_attn.q_proj.norm");
        let want_clip = common::mechanism_values(pass, &format!("{base}.l2_clip"));
        let want_log = common::mechanism_values(pass, &format!("{base}.log_scale"));
        let want = common::mechanism_values(pass, &base);
        // The captured stages must agree up to the floor and differ above it.
        let (identity, scaled_suffix) = stage_split(&want_clip, &want_log, seq, q_dim, floor);
        assert_eq!(
            identity, 0.0,
            "layer {layer}: the fixture log scale is not the identity up to position {floor}"
        );
        assert!(
            scaled_suffix > 0.0,
            "layer {layer}: the fixture log scale never leaves the identity"
        );

        let diff_clip = max_abs_diff_checked(&clipped, &want_clip, "full q clip stage");
        let diff_log = max_abs_diff_checked(&scaled, &want_log, "full q log scale stage");
        let diff = max_abs_diff_checked(&scaled, &want, "full q clip and log scale");

        let wrong_clipped = q_clip(&wq, &scale.values, &raw, seq, head_dim, threshold);
        let mut wrong = vec![0.0f32; wrong_clipped.len()];
        log_scale_positions(&mut wrong, &wrong_clipped, q_dim, &positions, alpha, floor)
            .expect("log scale");
        let wrong_input = max_abs_diff_checked(&wrong, &want, "raw attention input");

        let swapped = normed_attention_query(&weights, pass, layer, 1, "q_input_norm");
        let swapped_clipped = q_clip(&wq, &scale.values, &swapped, seq, head_dim, threshold);
        let mut swapped_scaled = vec![0.0f32; swapped_clipped.len()];
        log_scale_positions(
            &mut swapped_scaled,
            &swapped_clipped,
            q_dim,
            &positions,
            alpha,
            floor,
        )
        .expect("log scale");
        let swapped_query = max_abs_diff_checked(&swapped_scaled, &want, "swapped query");

        let unweighted = norm_flat_unweighted(&weights, &raw);
        let weight_clipped = q_clip(&wq, &scale.values, &unweighted, seq, head_dim, threshold);
        let mut weight_scaled = vec![0.0f32; weight_clipped.len()];
        log_scale_positions(
            &mut weight_scaled,
            &weight_clipped,
            q_dim,
            &positions,
            alpha,
            floor,
        )
        .expect("log scale");
        let dropped = max_abs_diff_checked(&weight_scaled, &want, "unweighted norm");

        println!(
            "full q clip layer {layer}: clip {diff_clip:.3e}, log scale {diff_log:.3e}, \
             combined {diff:.3e}, raw input {wrong_input:.3e}, swapped query {swapped_query:.3e}, \
             dropped norm weight {dropped:.3e}, log factor up to {scaled_suffix:.3e}"
        );
        assert!(
            diff_clip < PROJECTION_TOL,
            "layer {layer} clip {diff_clip:.3e}"
        );
        assert!(
            diff_log < PROJECTION_TOL,
            "layer {layer} log {diff_log:.3e}"
        );
        assert!(diff < PROJECTION_TOL, "layer {layer} combined {diff:.3e}");
        assert!(
            PROJECTION_TOL < wrong_input,
            "layer {layer} raw-input error {wrong_input:.3e} is not above the tolerance"
        );
        assert!(
            PROJECTION_TOL < swapped_query,
            "layer {layer} swapped-query error {swapped_query:.3e} is not above the tolerance"
        );
        assert!(
            PROJECTION_TOL < dropped,
            "layer {layer} dropped-weight error {dropped:.3e} is not above the tolerance"
        );
    }
}

/// The plain L2 clip on the key projection, after the key convolution.
///
/// Both layer types use the unscaled form and the config's
/// `qk_l2_clip_threshold`. As with the value norm, the gate starts from the
/// captured convolution output; the convolution gate closes the normed-input
/// rule for k. No per-head norm here reaches the threshold, so this pins the
/// identity branch.
#[test]
fn key_clip_matches_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let threshold = weights.config.qk_l2_clip_threshold as f32;
    let seq = common::seq_len(&doc);
    for layer in [0usize, 3, 5, 11] {
        let kv_heads = weights.config.kv_heads_for(layer);
        let head_dim = weights.config.head_dim_for(layer);
        let conv = common::mechanism_values(
            pass,
            &format!("model.layers.{layer}.self_attn.k_proj.sconv"),
        );
        let expected =
            common::mechanism_values(pass, &format!("model.layers.{layer}.self_attn.k_proj.norm"));
        let other = common::mechanism_values(
            pass,
            &format!("model.layers.{layer}.self_attn.v_proj.sconv"),
        );
        assert_eq!(conv.len(), seq * kv_heads * head_dim);
        assert_eq!(conv.len(), expected.len());
        assert_eq!(conv.len(), other.len());

        let mut got = vec![0.0f32; conv.len()];
        l2_clip_headwise(&mut got, &conv, head_dim, threshold).expect("k clip");
        let mut wrong = vec![0.0f32; conv.len()];
        l2_clip_headwise(&mut wrong, &other, head_dim, threshold).expect("k clip");
        let diff = max_abs_diff_checked(&got, &expected, "key clip");
        let wrong_input = max_abs_diff_checked(&wrong, &expected, "value conv input");
        println!(
            "key clip layer {layer}: max |diff| {diff:.3e}, wrong conv source {wrong_input:.3e}"
        );
        assert!(diff < ELEMENTWISE_TOL, "layer {layer} key clip {diff:.3e}");
        assert!(
            ELEMENTWISE_TOL < wrong_input,
            "layer {layer} wrong-source error {wrong_input:.3e} is not above the tolerance"
        );
    }
}

/// Runs `wr * x` per position, then the scaled L2 clip at `d_rel` width.
fn rel_clip(
    wr: &F32Tensor,
    scale: &[f32],
    x: &[f32],
    seq: usize,
    d_rel: usize,
    threshold: f32,
) -> Vec<f32> {
    let projected = common::project_seq(wr, x, seq);
    let rel_dim = projected.len() / seq;
    let mut out = vec![0.0f32; projected.len()];
    for position in 0..seq {
        let range = position * rel_dim..(position + 1) * rel_dim;
        scaled_l2_clip_headwise(
            &mut out[range.clone()],
            &projected[range],
            scale,
            d_rel,
            threshold,
        )
        .expect("rel clip");
    }
    out
}

/// The scaled L2 clip on the relative-position states, plus the log scale on
/// full layers. The clip width is `d_rel`, one vector per head. The perturbed
/// fixture makes the clip scale and the norm weight matter, so dropping either
/// is asserted; the clip threshold remains out of reach.
#[test]
fn relative_clip_matches_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let threshold = weights.config.rel_l2_clip_threshold as f32;
    let alpha = weights.config.log_scaling_alpha as f32;
    let floor = weights.config.log_scaling_n_floor;
    let d_rel = weights.config.d_rel;
    let seq = common::seq_len(&doc);
    let positions: Vec<usize> = (0..seq).collect();
    for layer in [0usize, 3, 5, 11] {
        let heads = weights.config.heads_for(layer);
        let wr = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.wr_du.weight"))
            .expect("wr");
        let scale = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.rel_l2_clip.scale"))
            .expect("rel clip scale");
        assert_eq!(scale.values.len(), heads * d_rel);
        let x = normed_attention_input(&weights, pass, layer);
        let raw = common::attention_input(pass, layer);
        let base = format!("model.layers.{layer}.self_attn.relative_position_bias.norm");

        let clipped = rel_clip(&wr, &scale.values, &x, seq, d_rel, threshold);
        let wrong_clipped = rel_clip(&wr, &scale.values, &raw, seq, d_rel, threshold);
        let unweighted = norm_flat_unweighted(&weights, &raw);
        let weight_clipped = rel_clip(&wr, &scale.values, &unweighted, seq, d_rel, threshold);

        if weights.config.is_full(layer) {
            let want_clip = common::mechanism_values(pass, &format!("{base}.l2_clip"));
            let want_log = common::mechanism_values(pass, &format!("{base}.log_scale"));
            let want = common::mechanism_values(pass, &base);
            let (identity, scaled_suffix) =
                stage_split(&want_clip, &want_log, seq, heads * d_rel, floor);
            assert_eq!(
                identity, 0.0,
                "layer {layer}: the fixture log scale is not the identity up to position {floor}"
            );
            assert!(
                scaled_suffix > 0.0,
                "layer {layer}: the fixture log scale never leaves the identity"
            );
            let mut scaled = vec![0.0f32; clipped.len()];
            log_scale_positions(
                &mut scaled,
                &clipped,
                heads * d_rel,
                &positions,
                alpha,
                floor,
            )
            .expect("log scale");
            let mut wrong = vec![0.0f32; wrong_clipped.len()];
            log_scale_positions(
                &mut wrong,
                &wrong_clipped,
                heads * d_rel,
                &positions,
                alpha,
                floor,
            )
            .expect("log scale");
            let mut weight_scaled = vec![0.0f32; weight_clipped.len()];
            log_scale_positions(
                &mut weight_scaled,
                &weight_clipped,
                heads * d_rel,
                &positions,
                alpha,
                floor,
            )
            .expect("log scale");
            let diff_clip = max_abs_diff_checked(&clipped, &want_clip, "rel clip stage");
            let diff = max_abs_diff_checked(&scaled, &want, "rel clip and log scale");
            let wrong_input = max_abs_diff_checked(&wrong, &want, "raw attention input");
            let dropped = max_abs_diff_checked(&weight_scaled, &want, "unweighted norm");
            println!(
                "relative clip layer {layer} (full): clip {diff_clip:.3e}, combined {diff:.3e}, \
                 raw input {wrong_input:.3e}, dropped norm weight {dropped:.3e}, log factor up \
                 to {scaled_suffix:.3e}"
            );
            assert!(
                diff_clip < PROJECTION_TOL,
                "layer {layer} clip {diff_clip:.3e}"
            );
            assert!(diff < PROJECTION_TOL, "layer {layer} combined {diff:.3e}");
            assert!(
                PROJECTION_TOL < wrong_input,
                "layer {layer} raw-input error {wrong_input:.3e} is not above the tolerance"
            );
            assert!(
                PROJECTION_TOL < dropped,
                "layer {layer} dropped-weight error {dropped:.3e} is not above the tolerance"
            );
        } else {
            let want = common::mechanism_values(pass, &base);
            let diff = max_abs_diff_checked(&clipped, &want, "rel clip");
            let wrong_input = max_abs_diff_checked(&wrong_clipped, &want, "raw attention input");
            let dropped = max_abs_diff_checked(&weight_clipped, &want, "unweighted norm");
            println!(
                "relative clip layer {layer} (sliding): max |diff| {diff:.3e}, \
                 raw input {wrong_input:.3e}, dropped norm weight {dropped:.3e}"
            );
            assert!(diff < PROJECTION_TOL, "layer {layer} rel clip {diff:.3e}");
            assert!(
                PROJECTION_TOL < wrong_input,
                "layer {layer} raw-input error {wrong_input:.3e} is not above the tolerance"
            );
            assert!(
                PROJECTION_TOL < dropped,
                "layer {layer} dropped-weight error {dropped:.3e} is not above the tolerance"
            );
        }
    }
}

/// The relative contraction with the reference's distance clamp but without
/// the out-of-range mask. The gate uses it to show that dropping the mask
/// changes the output.
fn bias_without_mask(
    states: &[f32],
    proj: &F32Tensor,
    heads: usize,
    seq: usize,
    kv_len: usize,
    d_rel: usize,
    distances: &[i64],
) -> Vec<f32> {
    let (rows, extent) = proj.rows_cols().expect("proj shape");
    assert_eq!(rows, d_rel);
    let mut out = vec![0.0f32; heads * seq * kv_len];
    for head in 0..heads {
        for query in 0..seq {
            let state = &states[(query * heads + head) * d_rel..][..d_rel];
            for key in 0..kv_len {
                let column = distances[query * kv_len + key].clamp(0, extent as i64 - 1) as usize;
                out[(head * seq + query) * kv_len + key] = state
                    .iter()
                    .enumerate()
                    .map(|(row, value)| value * proj.values[row * extent + column])
                    .sum();
            }
        }
    }
    out
}

/// The relative-position bias on sliding and full layers.
///
/// The 24-token prompt reaches distances past both extents (8 sliding, 16
/// full), so this gate covers the extent mask and the clamp, not only the
/// negative-distance half. It asserts the masked region is exactly zero,
/// compares the full bias against the capture, and checks that dropping the
/// mask moves the output above the tolerance.
#[test]
fn relative_bias_matches_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let seq = common::seq_len(&doc);
    let d_rel = weights.config.d_rel;
    let threshold = weights.config.rel_l2_clip_threshold as f32;
    let alpha = weights.config.log_scaling_alpha as f32;
    let floor = weights.config.log_scaling_n_floor;
    let positions: Vec<usize> = (0..seq).collect();
    let distances: Vec<i64> = (0..seq)
        .flat_map(|query| (0..seq).map(move |key| query as i64 - key as i64))
        .collect();
    for layer in [0usize, 3, 5, 11] {
        let heads = weights.config.heads_for(layer);
        let extent = weights.config.rel_logits_width(layer);
        let wr = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.wr_du.weight"))
            .expect("wr");
        let scale = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.attn.rel_l2_clip.scale"))
            .expect("rel clip scale");
        let proj = weights
            .f32_tensor(&format!(
                "model.llm.layers.{layer}.attn.rel_logits_proj.proj"
            ))
            .expect("rel proj");
        assert_eq!(proj.shape, vec![d_rel as u64, extent as u64]);
        let x = normed_attention_input(&weights, pass, layer);
        let raw = common::attention_input(pass, layer);
        let expected = common::mechanism_values(
            pass,
            &format!("model.layers.{layer}.self_attn.relative_position_bias"),
        );

        let mut states = rel_clip(&wr, &scale.values, &x, seq, d_rel, threshold);
        let mut wrong_states = rel_clip(&wr, &scale.values, &raw, seq, d_rel, threshold);
        if weights.config.is_full(layer) {
            let mut scaled = vec![0.0f32; states.len()];
            log_scale_positions(
                &mut scaled,
                &states,
                heads * d_rel,
                &positions,
                alpha,
                floor,
            )
            .expect("log scale");
            states = scaled;
            let mut wrong = vec![0.0f32; wrong_states.len()];
            log_scale_positions(
                &mut wrong,
                &wrong_states,
                heads * d_rel,
                &positions,
                alpha,
                floor,
            )
            .expect("log scale");
            wrong_states = wrong;
        }

        let geometry = RelativeBiasGeometry {
            heads,
            seq,
            kv_len: seq,
            d_rel,
        };
        let mut got = vec![0.0f32; heads * seq * seq];
        relative_position_bias(&mut got, &states, &proj.values, geometry, &distances)
            .expect("relative bias");
        let mut wrong = vec![0.0f32; heads * seq * seq];
        relative_position_bias(
            &mut wrong,
            &wrong_states,
            &proj.values,
            geometry,
            &distances,
        )
        .expect("relative bias");

        // The capture's zeros must be exactly the masked distances, and the
        // gate's own masked entries must be exactly zero.
        let mut masked = 0usize;
        for head in 0..heads {
            for query in 0..seq {
                for key in 0..seq {
                    let distance = distances[query * seq + key];
                    if distance < 0 || distance as usize >= extent {
                        let slot = (head * seq + query) * seq + key;
                        assert_eq!(got[slot], 0.0, "layer {layer} masked bias is not zero");
                        assert_eq!(expected[slot], 0.0, "layer {layer} capture is not zero");
                        masked += 1;
                    }
                }
            }
        }
        assert!(masked > 0, "layer {layer} has no masked distances");

        let diff = max_abs_diff_checked(&got, &expected, "relative bias");
        let without_mask = bias_without_mask(&states, &proj, heads, seq, seq, d_rel, &distances);
        let dropped = max_abs_diff_checked(&without_mask, &expected, "mask dropped");
        let wrong_input = max_abs_diff_checked(&wrong, &expected, "raw attention input");
        println!(
            "relative bias layer {layer} (extent {extent}): max |diff| {diff:.3e}, \
             mask dropped {dropped:.3e}, raw input {wrong_input:.3e}, masked slots {masked}"
        );
        assert!(diff < BIAS_TOL, "layer {layer} bias {diff:.3e}");
        assert!(
            BIAS_TOL < dropped,
            "layer {layer} dropped-mask error {dropped:.3e} is not above the tolerance"
        );
        assert!(
            BIAS_TOL < wrong_input,
            "layer {layer} raw-input error {wrong_input:.3e} is not above the tolerance"
        );
    }
}

/// The static short convolutions on sliding layers' key and value paths.
///
/// The first gate that closes the normed-attention-input rule for k and v: it
/// projects the normed input itself, runs the container's depthwise kernel,
/// and compares against the captured convolution output that the value-norm
/// and key-clip gates start from. The orientation check reverses each stored
/// kernel, which is the mistake the reference's PyTorch convolution layout
/// invites, and the perturbed fixture makes the input norm weight matter, so
/// dropping it is asserted too.
#[test]
fn sliding_short_convs_match_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let seq = common::seq_len(&doc);
    let kernel = weights.config.conv_kernel_size;
    for layer in [0usize, 3] {
        assert!(!weights.config.is_full(layer));
        let kv_dim = weights.config.kv_dim_for(layer);
        let normed = normed_attention_input(&weights, pass, layer);
        let raw = common::attention_input(pass, layer);
        for (name, projection, conv) in [
            ("k", "attn.wk_dv.weight", "attn.k_sconv.weight"),
            ("v", "attn.wv_dv.weight", "attn.v_sconv.weight"),
        ] {
            let proj = weights
                .f32_tensor(&format!("model.llm.layers.{layer}.{projection}"))
                .expect("kv projection");
            let weight = weights
                .f32_tensor(&format!("model.llm.layers.{layer}.{conv}"))
                .expect("static conv");
            assert_eq!(weight.shape, vec![kv_dim as u64, 1, kernel as u64]);
            let expected = common::mechanism_values(
                pass,
                &format!("model.layers.{layer}.self_attn.{name}_proj.sconv"),
            );

            let states = common::project_seq(&proj, &normed, seq);
            let mut got = vec![0.0f32; states.len()];
            short_conv_static(&mut got, &states, &weight.values, seq, kv_dim, kernel)
                .expect("static conv");

            let raw_states = common::project_seq(&proj, &raw, seq);
            let mut wrong_input = vec![0.0f32; raw_states.len()];
            short_conv_static(
                &mut wrong_input,
                &raw_states,
                &weight.values,
                seq,
                kv_dim,
                kernel,
            )
            .expect("static conv");

            let unweighted = norm_flat_unweighted(&weights, &raw);
            let unweighted_states = common::project_seq(&proj, &unweighted, seq);
            let mut wrong_weight = vec![0.0f32; unweighted_states.len()];
            short_conv_static(
                &mut wrong_weight,
                &unweighted_states,
                &weight.values,
                seq,
                kv_dim,
                kernel,
            )
            .expect("static conv");

            let values = &weight.values;
            let reversed: Vec<f32> = (0..kv_dim)
                .flat_map(|channel| {
                    (0..kernel).map(move |tap| values[channel * kernel + (kernel - 1 - tap)])
                })
                .collect();
            let mut wrong_orientation = vec![0.0f32; states.len()];
            short_conv_static(
                &mut wrong_orientation,
                &states,
                &reversed,
                seq,
                kv_dim,
                kernel,
            )
            .expect("static conv");

            let diff = max_abs_diff_checked(&got, &expected, "static short conv");
            let raw_error = max_abs_diff_checked(&wrong_input, &expected, "raw attention input");
            let dropped = max_abs_diff_checked(&wrong_weight, &expected, "unweighted norm");
            let orientation =
                max_abs_diff_checked(&wrong_orientation, &expected, "reversed kernel");
            println!(
                "static conv layer {layer} {name}: max |diff| {diff:.3e}, raw input \
                 {raw_error:.3e}, dropped norm weight {dropped:.3e}, reversed kernel \
                 {orientation:.3e}"
            );
            assert!(
                diff < PROJECTION_TOL,
                "layer {layer} {name} conv {diff:.3e}"
            );
            assert!(
                PROJECTION_TOL < raw_error,
                "layer {layer} {name} raw-input error {raw_error:.3e} is not above the tolerance"
            );
            assert!(
                PROJECTION_TOL < dropped,
                "layer {layer} {name} dropped-weight error {dropped:.3e} is not above the \
                 tolerance"
            );
            assert!(
                PROJECTION_TOL < orientation,
                "layer {layer} {name} reversed-kernel error {orientation:.3e} is not above \
                 the tolerance"
            );
        }
    }
}

/// The dynamic short convolutions on full layers' key and value paths.
///
/// Full layers take distinct block-residual queries: k reads query 1 through
/// `k_input_norm`, v reads query 2 through `v_input_norm`, and the same normed
/// tensor feeds both the projection and the per-token taps. The perturbed
/// fixture has nonzero queries and non-uniform input norms, so a swapped query
/// and a dropped norm weight are both visible and both are asserted here. The
/// fixture's dynamic `static_w` is still all zeros, so the static part of the
/// taps is covered by the crafted `ops::conv` test; the `weight_proj` taps are
/// fully exercised.
#[test]
fn full_dynamic_convs_match_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let seq = common::seq_len(&doc);
    let kernel = weights.config.conv_kernel_size;
    let hidden = weights.config.hidden_size;
    for layer in [5usize, 11] {
        assert!(weights.config.is_full(layer));
        let kv_heads = weights.config.kv_heads_for(layer);
        let head_dim = weights.config.head_dim_for(layer);
        let kv_dim = weights.config.kv_dim_for(layer);
        for (name, query, norm, projection, conv) in [
            ("k", 1, "k_input_norm", "attn.wk_dv.weight", "attn.k_sconv"),
            ("v", 2, "v_input_norm", "attn.wv_dv.weight", "attn.v_sconv"),
        ] {
            let proj = weights
                .f32_tensor(&format!("model.llm.layers.{layer}.{projection}"))
                .expect("kv projection");
            let static_weight = weights
                .f32_tensor(&format!("model.llm.layers.{layer}.{conv}.static_w"))
                .expect("dynamic static taps");
            let weight_proj = weights
                .f32_tensor(&format!("model.llm.layers.{layer}.{conv}.weight_proj"))
                .expect("dynamic tap projection");
            assert_eq!(static_weight.shape, vec![kernel as u64, kv_dim as u64]);
            assert_eq!(
                weight_proj.shape,
                vec![(kv_heads * kernel) as u64, hidden as u64]
            );
            let expected = common::mechanism_values(
                pass,
                &format!("model.layers.{layer}.self_attn.{name}_proj.sconv"),
            );
            let geometry = DynamicConvGeometry {
                seq,
                heads: kv_heads,
                head_dim,
                kernel,
            };

            let normed = normed_attention_query(&weights, pass, layer, query, norm);
            let states = common::project_seq(&proj, &normed, seq);
            let dynamic = common::project_seq(&weight_proj, &normed, seq);
            let mut got = vec![0.0f32; states.len()];
            short_conv_dynamic(&mut got, &states, &static_weight.values, &dynamic, geometry)
                .expect("dynamic conv");

            // A swapped query (the q input) and a dropped input norm are the
            // two wiring mistakes the full path invites; the perturbed
            // checkpoint makes both visible.
            let swapped = normed_attention_query(&weights, pass, layer, 0, norm);
            let swapped_states = common::project_seq(&proj, &swapped, seq);
            let swapped_dynamic = common::project_seq(&weight_proj, &swapped, seq);
            let mut query_error = vec![0.0f32; states.len()];
            short_conv_dynamic(
                &mut query_error,
                &swapped_states,
                &static_weight.values,
                &swapped_dynamic,
                geometry,
            )
            .expect("dynamic conv");

            let raw = common::mechanism_query_values(
                pass,
                &format!("model.layers.{layer}.attention_input"),
                query,
            );
            let unweighted = norm_flat_unweighted(&weights, &raw);
            let unweighted_states = common::project_seq(&proj, &unweighted, seq);
            let unweighted_dynamic = common::project_seq(&weight_proj, &unweighted, seq);
            let mut weight_error = vec![0.0f32; states.len()];
            short_conv_dynamic(
                &mut weight_error,
                &unweighted_states,
                &static_weight.values,
                &unweighted_dynamic,
                geometry,
            )
            .expect("dynamic conv");

            // The raw query, without any input norm, is the older mistake.
            let raw_states = common::project_seq(&proj, &raw, seq);
            let raw_dynamic = common::project_seq(&weight_proj, &raw, seq);
            let mut raw_error = vec![0.0f32; states.len()];
            short_conv_dynamic(
                &mut raw_error,
                &raw_states,
                &static_weight.values,
                &raw_dynamic,
                geometry,
            )
            .expect("dynamic conv");

            let diff = max_abs_diff_checked(&got, &expected, "dynamic short conv");
            let swapped_query = max_abs_diff_checked(&query_error, &expected, "swapped query");
            let dropped_weight = max_abs_diff_checked(&weight_error, &expected, "unweighted norm");
            let raw_input = max_abs_diff_checked(&raw_error, &expected, "raw attention input");
            println!(
                "dynamic conv layer {layer} {name}: max |diff| {diff:.3e}, swapped query \
                 {swapped_query:.3e}, dropped norm weight {dropped_weight:.3e}, raw input \
                 {raw_input:.3e}"
            );
            assert!(
                diff < PROJECTION_TOL,
                "layer {layer} {name} conv {diff:.3e}"
            );
            assert!(
                PROJECTION_TOL < swapped_query,
                "layer {layer} {name} swapped-query error {swapped_query:.3e} is not above \
                 the tolerance"
            );
            assert!(
                PROJECTION_TOL < dropped_weight,
                "layer {layer} {name} dropped-weight error {dropped_weight:.3e} is not above \
                 the tolerance"
            );
            assert!(
                PROJECTION_TOL < raw_input,
                "layer {layer} {name} raw-input error {raw_input:.3e} is not above the tolerance"
            );
        }
    }
}

/// Captured router selection as per-token `(expert, weight)` pairs sorted by
/// expert: the reference's `topk(sorted=False)` order is unspecified.
fn captured_selection(capture: &Value, seq: usize, top_k: usize) -> Vec<Vec<(u32, f32)>> {
    let indices = capture["indices"].as_array().expect("indices");
    let weights = capture["weights"].as_array().expect("weights");
    assert_eq!(indices.len(), seq);
    assert_eq!(weights.len(), seq);
    (0..seq)
        .map(|token| {
            let row = indices[token].as_array().expect("index row");
            let row_weights = weights[token].as_array().expect("weight row");
            assert_eq!(row.len(), top_k);
            assert_eq!(row_weights.len(), top_k);
            let mut pairs: Vec<(u32, f32)> = row
                .iter()
                .zip(row_weights)
                .map(|(index, weight)| {
                    (
                        index.as_u64().expect("expert index") as u32,
                        weight.as_f64().expect("routing weight") as f32,
                    )
                })
                .collect();
            pairs.sort_by_key(|pair| pair.0);
            pairs
        })
        .collect()
}

/// Our selection in the same per-token, sorted-by-expert form.
fn our_selection(
    indices: &[u32],
    weights: &[f32],
    seq: usize,
    top_k: usize,
) -> Vec<Vec<(u32, f32)>> {
    (0..seq)
        .map(|token| {
            let mut pairs: Vec<(u32, f32)> = (0..top_k)
                .map(|slot| (indices[token * top_k + slot], weights[token * top_k + slot]))
                .collect();
            pairs.sort_by_key(|pair| pair.0);
            pairs
        })
        .collect()
}

/// Reorder an interleaved `w13` into the contiguous-halves reading, so feeding
/// it to the interleaved op computes the wrong layout.
fn halves_gate_up(gate_up: &[f32], experts: usize, moe: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; gate_up.len()];
    for expert in 0..experts {
        let base = expert * 2 * moe * hidden;
        for unit in 0..moe {
            let gate_src = base + unit * hidden;
            let up_src = base + (moe + unit) * hidden;
            let gate_dst = base + 2 * unit * hidden;
            let up_dst = base + (2 * unit + 1) * hidden;
            out[gate_dst..gate_dst + hidden].copy_from_slice(&gate_up[gate_src..gate_src + hidden]);
            out[up_dst..up_dst + hidden].copy_from_slice(&gate_up[up_src..up_src + hidden]);
        }
    }
    out
}

/// The softcapped MoE end to end: MLP input, MLP norm, router, experts and the
/// post-MLP convolution.
///
/// The router captures pin the gate matrix, the sigmoid scores, the selected
/// experts, the renormalised weights and `route_scale`. The post-MLP
/// convolution capture pins the expert maths: the interleaved `w13` gate/up
/// rows, the softcapped SwiGLU activation, the down projection and the
/// weighted sum. The fixture's routing bias is all zeros, so the
/// "bias selects only, it does not weight" rule is covered by the ops unit
/// test; the wrong-layout check is the contiguous-halves reading of `w13`.
#[test]
fn softcapped_moe_matches_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let seq = common::seq_len(&doc);
    let config = &weights.config;
    let hidden = config.hidden_size;
    let experts = config.n_routed_experts;
    let moe = config.moe_intermediate_size;
    let top_k = config.num_experts_per_tok;
    let kernel = config.conv_kernel_size;
    let route_scale = config.route_scale as f32;
    let gate_cap = config.mlp_gate_softcap as f32;
    let up_cap = config.mlp_up_softcap as f32;
    for layer in [0usize, 3, 5, 11] {
        let raw = common::mechanism_values(pass, &format!("model.layers.{layer}.mlp_input"));
        let norm = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.mlp_norm.weight"))
            .expect("mlp norm");
        let router_weight = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.mlp.gate.weight"))
            .expect("router weight");
        let bias = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.mlp.gate.bias"))
            .expect("router bias");
        let w13 = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.mlp.experts.w13_weight"))
            .expect("expert gate/up");
        let w2 = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.mlp.experts.w2_weight"))
            .expect("expert down");
        let conv_weight = weights
            .f32_tensor(&format!("model.llm.layers.{layer}.mlp_sconv.weight"))
            .expect("post-MLP convolution");
        assert_eq!(router_weight.shape, vec![experts as u64, hidden as u64]);
        assert_eq!(bias.shape, vec![experts as u64]);
        assert_eq!(
            w13.shape,
            vec![experts as u64, (2 * moe) as u64, hidden as u64]
        );
        assert_eq!(w2.shape, vec![experts as u64, hidden as u64, moe as u64]);
        assert_eq!(conv_weight.shape, vec![hidden as u64, 1, kernel as u64]);

        let x = norm_flat(&weights, &norm, &raw);
        let capture = common::router(pass, layer);
        let want_logits = common::json_values(&capture["logits"]);
        let want_selection = captured_selection(capture, seq, top_k);

        let mut logits = vec![0.0f32; seq * experts];
        let mut route_weights = vec![0.0f32; seq * top_k];
        let mut indices = vec![0u32; seq * top_k];
        topk_router(
            &mut logits,
            &mut route_weights,
            &mut indices,
            &x,
            &router_weight.values,
            &bias.values,
            RouterGeometry {
                seq,
                hidden,
                experts,
                top_k,
                route_scale,
            },
        )
        .expect("router");
        let logits_diff = max_abs_diff_checked(&logits, &want_logits, "router logits");
        let selection = our_selection(&indices, &route_weights, seq, top_k);
        let mut selection_diff = 0.0f32;
        for (want, got) in want_selection.iter().zip(&selection) {
            let want_indices: Vec<u32> = want.iter().map(|pair| pair.0).collect();
            let got_indices: Vec<u32> = got.iter().map(|pair| pair.0).collect();
            assert_eq!(want_indices, got_indices, "layer {layer} selected experts");
            for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                selection_diff = selection_diff.max((want_weight - got_weight).abs());
            }
        }

        let moe_geometry = MoeGeometry {
            seq,
            hidden,
            experts,
            moe,
            top_k,
            gate_cap,
            up_cap,
        };
        let mut moe_out = vec![0.0f32; seq * hidden];
        routed_experts(
            &mut moe_out,
            &x,
            &w13.values,
            &w2.values,
            &indices,
            &route_weights,
            moe_geometry,
        )
        .expect("experts");
        let mut conv = vec![0.0f32; seq * hidden];
        short_conv_static(
            &mut conv,
            &moe_out,
            &conv_weight.values,
            seq,
            hidden,
            kernel,
        )
        .expect("post-MLP convolution");
        let expected =
            common::mechanism_values(pass, &format!("model.layers.{layer}.post_mlp_convolution"));
        let diff = max_abs_diff_checked(&conv, &expected, "post-MLP convolution");

        // The raw MLP input, without `mlp_norm`, through the same chain.
        let mut raw_logits = vec![0.0f32; seq * experts];
        let mut raw_weights = vec![0.0f32; seq * top_k];
        let mut raw_indices = vec![0u32; seq * top_k];
        topk_router(
            &mut raw_logits,
            &mut raw_weights,
            &mut raw_indices,
            &raw,
            &router_weight.values,
            &bias.values,
            RouterGeometry {
                seq,
                hidden,
                experts,
                top_k,
                route_scale,
            },
        )
        .expect("router");
        let mut raw_moe = vec![0.0f32; seq * hidden];
        routed_experts(
            &mut raw_moe,
            &raw,
            &w13.values,
            &w2.values,
            &raw_indices,
            &raw_weights,
            moe_geometry,
        )
        .expect("experts");
        let mut raw_conv = vec![0.0f32; seq * hidden];
        short_conv_static(
            &mut raw_conv,
            &raw_moe,
            &conv_weight.values,
            seq,
            hidden,
            kernel,
        )
        .expect("post-MLP convolution");
        let raw_error = max_abs_diff_checked(&raw_conv, &expected, "raw MLP input");

        // The contiguous-halves reading of the interleaved w13.
        let halves = halves_gate_up(&w13.values, experts, moe, hidden);
        let mut halves_out = vec![0.0f32; seq * hidden];
        routed_experts(
            &mut halves_out,
            &x,
            &halves,
            &w2.values,
            &indices,
            &route_weights,
            moe_geometry,
        )
        .expect("experts");
        let mut halves_conv = vec![0.0f32; seq * hidden];
        short_conv_static(
            &mut halves_conv,
            &halves_out,
            &conv_weight.values,
            seq,
            hidden,
            kernel,
        )
        .expect("post-MLP convolution");
        let layout_error = max_abs_diff_checked(&halves_conv, &expected, "halves w13 layout");

        println!(
            "moe layer {layer}: router logits {logits_diff:.3e}, selection {selection_diff:.3e}, \
             post-MLP conv {diff:.3e}, raw input {raw_error:.3e}, halves layout {layout_error:.3e}"
        );
        assert!(
            logits_diff < PROJECTION_TOL,
            "layer {layer} router logits {logits_diff:.3e}"
        );
        assert!(
            selection_diff < PROJECTION_TOL,
            "layer {layer} routing weights {selection_diff:.3e}"
        );
        assert!(diff < PROJECTION_TOL, "layer {layer} MoE {diff:.3e}");
        assert!(
            PROJECTION_TOL < raw_error,
            "layer {layer} raw-input error {raw_error:.3e} is not above the tolerance"
        );
        assert!(
            PROJECTION_TOL < layout_error,
            "layer {layer} halves-layout error {layout_error:.3e} is not above the tolerance"
        );
    }
}

/// Runs the block attention residual over a `[rows, seq, hidden]` stack, one
/// position at a time: the residual attends over the rows at each position.
/// The stack rows are full-sequence tensors, and the epsilon is the block
/// class's default 1e-6, not the config's `rms_norm_eps`.
fn block_residual_seq(
    weights: &InklingWeights,
    stack: &[Vec<f32>],
    query: &[f32],
    seq: usize,
) -> Vec<f32> {
    let hidden = weights.config.hidden_size;
    let mut out = vec![0.0f32; seq * hidden];
    for position in 0..seq {
        let range = position * hidden..(position + 1) * hidden;
        let rows: Vec<&[f32]> = stack.iter().map(|row| &row[range.clone()]).collect();
        let mut slot = vec![0.0f32; hidden];
        block_attention_residual(&rows, query, 1e-6, &mut slot).expect("block residual");
        out[range].copy_from_slice(&slot);
    }
    out
}

/// The final input attention, the output norm, the head and the logit softcap.
///
/// The final block attention reads the block states appended during the model
/// loop. Those are the layer **inputs** at the block-boundary layers, not
/// their outputs: the reference appends `hidden_states` before reassigning it
/// to the layer's output. The last layer's output is the partial state. The
/// gate reconstructs that stack, runs the final query, normalises with the
/// output norm, projects through `unembed` and applies the logit softcap,
/// then compares against the captured `model.final_input` and the final
/// logits. The tiny head is 64 rows, so the published 200,058 trim boundary
/// is not exercised.
#[test]
fn final_input_and_logits_match_the_reference() {
    let weights = weights();
    let doc = common::tiny_reference();
    let pass = common::tiny_pass(&doc, 0);
    let seq = common::seq_len(&doc);
    let config = &weights.config;
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let last_layer = config.num_hidden_layers - 1;
    let stride = config.n_layers_per_attn_res_block;
    assert!(stride > 0 && vocab > 0);
    assert_eq!(
        config.vocab_size, config.unpadded_vocab_size,
        "the tiny head is untrimmed, so the trim boundary is unexercised"
    );
    let block_layers: Vec<usize> = (0..config.num_hidden_layers)
        .filter(|layer| layer % stride == 0)
        .collect();

    let query = weights
        .f32_tensor("model.llm.attn_res.output_query")
        .expect("final input query");
    assert_eq!(query.shape, vec![hidden as u64]);
    let norm = weights
        .f32_tensor("model.llm.norm.weight")
        .expect("output norm");
    let unembed = weights
        .f32_tensor("model.llm.unembed.weight")
        .expect("unembed");
    assert_eq!(unembed.shape, vec![vocab as u64, hidden as u64]);
    let cap = config.final_logit_softcapping as f32;

    // The appended states are the inputs of the boundary layers.
    let mut stack: Vec<Vec<f32>> = block_layers
        .iter()
        .map(|&layer| common::step_input(pass, layer))
        .collect();
    stack.push(common::json_values(&pass["steps"][last_layer]["output"]));
    let rows = stack.len();
    let final_out = block_residual_seq(&weights, &stack, &query.values, seq);
    let expected_final = common::mechanism_values(pass, "model.final_input");
    let final_diff = max_abs_diff_checked(&final_out, &expected_final, "final input");

    let normed = norm_flat(&weights, &norm, &final_out);
    let mut logits = common::project_seq(&unembed, &normed, seq);
    for value in &mut logits {
        *value = softcap(*value, cap);
    }
    let expected_logits = common::json_values(&pass["logits"]);
    let logits_diff = max_abs_diff_checked(&logits, &expected_logits, "logits");

    // The boundary layers' outputs are the wrong block states.
    let mut wrong_stack: Vec<Vec<f32>> = block_layers
        .iter()
        .map(|&layer| common::json_values(&pass["steps"][layer]["output"]))
        .collect();
    wrong_stack.push(common::json_values(&pass["steps"][last_layer]["output"]));
    let wrong_final = block_residual_seq(&weights, &wrong_stack, &query.values, seq);
    let wrong_normed = norm_flat(&weights, &norm, &wrong_final);
    let mut wrong_logits = common::project_seq(&unembed, &wrong_normed, seq);
    for value in &mut wrong_logits {
        *value = softcap(*value, cap);
    }
    let boundary_outputs =
        max_abs_diff_checked(&wrong_logits, &expected_logits, "boundary outputs");

    // Only the partial state, dropping the block stack.
    let partial_stack = vec![stack.last().expect("partial state").clone()];
    let partial_only = block_residual_seq(&weights, &partial_stack, &query.values, seq);
    let partial_normed = norm_flat(&weights, &norm, &partial_only);
    let mut partial_logits = common::project_seq(&unembed, &partial_normed, seq);
    for value in &mut partial_logits {
        *value = softcap(*value, cap);
    }
    let dropped_stack = max_abs_diff_checked(&partial_logits, &expected_logits, "partial only");

    // The final norm without its learned weight.
    let unweighted = norm_flat_unweighted(&weights, &final_out);
    let mut weight_logits = common::project_seq(&unembed, &unweighted, seq);
    for value in &mut weight_logits {
        *value = softcap(*value, cap);
    }
    let dropped_weight = max_abs_diff_checked(&weight_logits, &expected_logits, "unweighted norm");

    // Logits without the softcap.
    let raw_logits = common::project_seq(&unembed, &normed, seq);
    let no_softcap = max_abs_diff_checked(&raw_logits, &expected_logits, "no softcap");

    println!(
        "final input: rows {rows}, final {final_diff:.3e}, logits {logits_diff:.3e}, boundary \
         outputs {boundary_outputs:.3e}, partial only {dropped_stack:.3e}, dropped norm weight \
         {dropped_weight:.3e}, no softcap {no_softcap:.3e}, cap {cap}"
    );
    assert!(final_diff < FINAL_TOL, "final input {final_diff:.3e}");
    assert!(logits_diff < FINAL_TOL, "logits {logits_diff:.3e}");
    assert!(
        FINAL_TOL < boundary_outputs,
        "boundary-output error {boundary_outputs:.3e} is not above the tolerance"
    );
    assert!(
        FINAL_TOL < dropped_stack,
        "partial-only error {dropped_stack:.3e} is not above the tolerance"
    );
    assert!(
        FINAL_TOL < dropped_weight,
        "dropped-weight error {dropped_weight:.3e} is not above the tolerance"
    );
    assert!(
        FINAL_TOL < no_softcap,
        "no-softcap error {no_softcap:.3e} is not above the tolerance"
    );
}
