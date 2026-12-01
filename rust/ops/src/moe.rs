//! Routed mixture-of-experts: sigmoid top-k routing and per-expert MLPs.
//!
//! The router reproduces the reference's `Inkling2TopKRouter`: sigmoid scores,
//! a selection bias added only to choose the experts, then the raw scores of
//! the chosen experts renormalised to sum 1 and scaled by `route_scale`.
//! `routed_experts` reproduces `Inkling2Experts` with the checkpoint's
//! interleaved `w13` rows (even row gate, odd row up) and the softcapped
//! SwiGLU activation. The arithmetic is generic to routed MoE blocks.

use crate::activations::{exact_sigmoid, softcapped_swiglu};

/// Shape of one router call.
#[derive(Clone, Copy, Debug)]
pub struct RouterGeometry {
    pub seq: usize,
    pub hidden: usize,
    pub experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
}

/// Shape of one routed-expert call.
#[derive(Clone, Copy, Debug)]
pub struct MoeGeometry {
    pub seq: usize,
    pub hidden: usize,
    pub experts: usize,
    pub moe: usize,
    pub top_k: usize,
    pub gate_cap: f32,
    pub up_cap: f32,
}

/// Sigmoid top-k router.
///
/// `logits` is `[seq, experts]`, the pre-sigmoid scores. `weights` is
/// `[seq, top_k]` and `indices` is `[seq, top_k]`; the indices are descending
/// by `sigmoid(logit) + bias`, with a lower-index tie-break (the reference
/// uses `topk(sorted=False)`, whose order is unspecified, so callers comparing
/// against a capture must sort by index). The bias affects only the selection:
/// the weights are the raw sigmoid scores of the chosen experts, renormalised
/// and scaled by `route_scale`.
pub fn topk_router(
    logits: &mut [f32],
    weights: &mut [f32],
    indices: &mut [u32],
    x: &[f32],
    router: &[f32],
    bias: &[f32],
    geometry: RouterGeometry,
) -> Result<(), String> {
    let RouterGeometry {
        seq,
        hidden,
        experts,
        top_k,
        route_scale,
    } = geometry;
    if seq == 0
        || hidden == 0
        || experts == 0
        || top_k == 0
        || top_k > experts
        || x.len() != seq * hidden
        || router.len() != experts * hidden
        || bias.len() != experts
        || logits.len() != seq * experts
        || weights.len() != seq * top_k
        || indices.len() != seq * top_k
    {
        return Err(format!(
            "ops: router shape mismatch: seq {seq}, hidden {hidden}, experts \
             {experts}, top_k {top_k}, x {}, router {}, bias {}, logits {}, \
             weights {}, indices {}",
            x.len(),
            router.len(),
            bias.len(),
            logits.len(),
            weights.len(),
            indices.len()
        ));
    }
    let mut scores = vec![0.0f32; experts];
    let mut selection = vec![0.0f32; experts];
    let mut order: Vec<usize> = (0..experts).collect();
    for token in 0..seq {
        let state = &x[token * hidden..(token + 1) * hidden];
        for expert in 0..experts {
            let row = &router[expert * hidden..(expert + 1) * hidden];
            let logit: f32 = row.iter().zip(state).map(|(w, v)| w * v).sum();
            logits[token * experts + expert] = logit;
            scores[expert] = exact_sigmoid(logit);
            selection[expert] = scores[expert] + bias[expert];
        }
        order.sort_by(|&a, &b| selection[b].total_cmp(&selection[a]).then(a.cmp(&b)));
        let chosen = &order[..top_k];
        let mut total = 1e-20f32;
        for &expert in chosen {
            total += scores[expert];
        }
        for (slot, &expert) in chosen.iter().enumerate() {
            indices[token * top_k + slot] = expert as u32;
            weights[token * top_k + slot] = scores[expert] / total * route_scale;
        }
    }
    Ok(())
}

/// Routed experts over a batch of tokens.
///
/// `gate_up` is `[experts, 2 * moe, hidden]` with interleaved rows: even rows
/// are the gate half and odd rows the up half. `down` is
/// `[experts, hidden, moe]`. `indices` and `weights` are `[seq, top_k]` from
/// [`topk_router`]. Each selected expert contributes
/// `down_e * softcapped_swiglu(gate, up) * weight`, accumulated in f32.
///
/// The reference accumulates per expert across tokens; this accumulates per
/// token across experts. Both are f32 and differ only in summation order.
pub fn routed_experts(
    dst: &mut [f32],
    x: &[f32],
    gate_up: &[f32],
    down: &[f32],
    indices: &[u32],
    weights: &[f32],
    geometry: MoeGeometry,
) -> Result<(), String> {
    let MoeGeometry {
        seq,
        hidden,
        experts,
        moe,
        top_k,
        gate_cap,
        up_cap,
    } = geometry;
    if seq == 0
        || hidden == 0
        || experts == 0
        || moe == 0
        || top_k == 0
        || top_k > experts
        || !gate_cap.is_finite()
        || !up_cap.is_finite()
        || gate_cap == 0.0
        || up_cap == 0.0
        || x.len() != seq * hidden
        || dst.len() != x.len()
        || gate_up.len() != experts * 2 * moe * hidden
        || down.len() != experts * hidden * moe
        || indices.len() != seq * top_k
        || weights.len() != seq * top_k
    {
        return Err(format!(
            "ops: MoE shape mismatch: seq {seq}, hidden {hidden}, experts \
             {experts}, moe {moe}, top_k {top_k}, x {}, gate_up {}, down {}, \
             indices {}, weights {}, outputs {}",
            x.len(),
            gate_up.len(),
            down.len(),
            indices.len(),
            weights.len(),
            dst.len()
        ));
    }
    if indices.iter().any(|&expert| expert as usize >= experts) {
        return Err("ops: MoE expert index out of range".into());
    }
    dst.fill(0.0);
    let mut gate_up_out = vec![0.0f32; 2 * moe];
    let mut activated = vec![0.0f32; moe];
    for token in 0..seq {
        let state = &x[token * hidden..(token + 1) * hidden];
        for slot in 0..top_k {
            let expert = indices[token * top_k + slot] as usize;
            let expert_base = expert * 2 * moe * hidden;
            for (row, slot) in gate_up_out.iter_mut().enumerate() {
                let start = expert_base + row * hidden;
                let weights = &gate_up[start..start + hidden];
                *slot = weights.iter().zip(state).map(|(w, v)| w * v).sum();
            }
            for unit in 0..moe {
                activated[unit] = softcapped_swiglu(
                    gate_up_out[2 * unit],
                    gate_up_out[2 * unit + 1],
                    gate_cap,
                    up_cap,
                );
            }
            let down_base = expert * hidden * moe;
            let weight = weights[token * top_k + slot];
            for row in 0..hidden {
                let start = down_base + row * moe;
                let row_weights = &down[start..start + moe];
                let value: f32 = row_weights.iter().zip(&activated).map(|(w, v)| w * v).sum();
                dst[token * hidden + row] += value * weight;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_uses_the_bias_for_selection_only() {
        // Raw scores pick expert 1 (logit 2); the bias pushes expert 0 first.
        let mut logits = [0.0f32; 3];
        let mut weights = [0.0f32; 1];
        let mut indices = [0u32; 1];
        let geometry = RouterGeometry {
            seq: 1,
            hidden: 1,
            experts: 3,
            top_k: 1,
            route_scale: 8.0,
        };
        topk_router(
            &mut logits,
            &mut weights,
            &mut indices,
            &[1.0],
            &[1.0, 2.0, 0.0],
            &[10.0, 0.0, 0.0],
            geometry,
        )
        .expect("router");
        assert_eq!(indices, [0], "selection must use the bias");
        assert!((logits[1] - 2.0).abs() < 1e-6);
        let score = exact_sigmoid(1.0);
        assert!(
            (weights[0] - score / score * 8.0).abs() < 1e-6,
            "the weight is the raw score, not the biased one"
        );
    }

    #[test]
    fn routed_experts_reads_even_rows_as_gate_and_odd_as_up() {
        // moe = 2 distinguishes the interleaved layout from contiguous halves.
        let geometry = MoeGeometry {
            seq: 1,
            hidden: 1,
            experts: 1,
            moe: 2,
            top_k: 1,
            gate_cap: 4.0,
            up_cap: 25.0,
        };
        let mut out = [0.0f32; 1];
        routed_experts(
            &mut out,
            &[1.0],
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 1.0],
            &[0],
            &[1.0],
            geometry,
        )
        .expect("experts");
        let interleaved =
            softcapped_swiglu(1.0, 2.0, 4.0, 25.0) + softcapped_swiglu(3.0, 4.0, 4.0, 25.0);
        assert!((out[0] - interleaved).abs() < 1e-6, "{out:?}");
        let halves =
            softcapped_swiglu(1.0, 3.0, 4.0, 25.0) + softcapped_swiglu(2.0, 4.0, 4.0, 25.0);
        assert!(
            (out[0] - halves).abs() > 1e-3,
            "layout is not discriminated"
        );

        let mut out = [0.0f32; 1];
        let error = routed_experts(
            &mut out,
            &[1.0],
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 1.0],
            &[1],
            &[1.0],
            geometry,
        );
        assert!(error.is_err(), "an out-of-range expert index must fail");
    }
}
