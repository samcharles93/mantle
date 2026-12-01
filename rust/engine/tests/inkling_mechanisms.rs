//! Mechanism-level gates for the Inkling-2-Mini attention pre-processing.
//!
//! Each gate ties three sources: weights from `tiny.mcf`, input from
//! `tiny.json`, expected output from a captured mechanism entry. The sink
//! projection was the first; the rest follow in forward order.

mod common;

use mantle_engine::inkling::{
    F32Tensor, InklingWeights, l2_clip_headwise, log_scale_positions, rms_norm, rms0,
    scaled_l2_clip_headwise,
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

fn weights() -> InklingWeights {
    InklingWeights::open(common::tiny_container()).expect("load tiny container")
}

/// The normed attention input for `layer`: `rms(raw) * input_norm`, with the
/// config epsilon. The raw tensor comes from [`common::attention_input`],
/// which encodes the layer 0 rule; on full layers the q input norm is
/// `q_input_norm`, on sliding layers `attn_norm`.
fn normed_attention_input(weights: &InklingWeights, pass: &Value, layer: usize) -> Vec<f32> {
    let raw = common::attention_input(pass, layer);
    let name = if weights.config.is_full(layer) {
        format!("model.llm.layers.{layer}.q_input_norm.weight")
    } else {
        format!("model.llm.layers.{layer}.attn_norm.weight")
    };
    let weight = weights.f32_tensor(&name).expect("input norm weight");
    norm_flat(weights, &weight, &raw)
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
        )
        .expect("rms_norm");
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
    let (q_dim, hidden) = wq.rows_cols().expect("wq shape");
    assert_eq!(x.len(), seq * hidden);
    let mut out = vec![0.0f32; seq * q_dim];
    let mut q = vec![0.0f32; q_dim];
    for position in 0..seq {
        wq.matvec(&x[position * hidden..(position + 1) * hidden], &mut q)
            .expect("q matvec");
        scaled_l2_clip_headwise(
            &mut out[position * q_dim..(position + 1) * q_dim],
            &q,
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
/// On this fixture the learned clip scale is all ones and every per-head norm
/// is far below the clip threshold, so the gate pins the projection and the
/// identity branch only: see the fixture coverage traps in INKLING-PLAN.md.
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
        let diff = max_abs_diff_checked(&got, &expected, "sliding q clip");
        let wrong = max_abs_diff_checked(&wrong_input, &expected, "raw attention input");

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
             step input {wrong_step:.3e}"
        );
        assert!(diff < PROJECTION_TOL, "layer {layer} q clip {diff:.3e}");
        assert!(
            PROJECTION_TOL < wrong,
            "layer {layer} raw-input error {wrong:.3e} is not above the tolerance"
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

        println!(
            "full q clip layer {layer}: clip {diff_clip:.3e}, log scale {diff_log:.3e}, \
             combined {diff:.3e}, raw input {wrong_input:.3e}, log factor up to {scaled_suffix:.3e}"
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
    let (rel_dim, hidden) = wr.rows_cols().expect("wr shape");
    assert_eq!(x.len(), seq * hidden);
    let mut out = vec![0.0f32; seq * rel_dim];
    let mut states = vec![0.0f32; rel_dim];
    for position in 0..seq {
        wr.matvec(&x[position * hidden..(position + 1) * hidden], &mut states)
            .expect("rel matvec");
        scaled_l2_clip_headwise(
            &mut out[position * rel_dim..(position + 1) * rel_dim],
            &states,
            scale,
            d_rel,
            threshold,
        )
        .expect("rel clip");
    }
    out
}

/// The scaled L2 clip on the relative-position states, plus the log scale on
/// full layers. The clip width is `d_rel`, one vector per head.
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
            let diff_clip = max_abs_diff_checked(&clipped, &want_clip, "rel clip stage");
            let diff = max_abs_diff_checked(&scaled, &want, "rel clip and log scale");
            let wrong_input = max_abs_diff_checked(&wrong, &want, "raw attention input");
            println!(
                "relative clip layer {layer} (full): clip {diff_clip:.3e}, combined {diff:.3e}, \
                 raw input {wrong_input:.3e}, log factor up to {scaled_suffix:.3e}"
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
        } else {
            let want = common::mechanism_values(pass, &base);
            let diff = max_abs_diff_checked(&clipped, &want, "rel clip");
            let wrong_input = max_abs_diff_checked(&wrong_clipped, &want, "raw attention input");
            println!(
                "relative clip layer {layer} (sliding): max |diff| {diff:.3e}, \
                 raw input {wrong_input:.3e}"
            );
            assert!(diff < PROJECTION_TOL, "layer {layer} rel clip {diff:.3e}");
            assert!(
                PROJECTION_TOL < wrong_input,
                "layer {layer} raw-input error {wrong_input:.3e} is not above the tolerance"
            );
        }
    }
}
