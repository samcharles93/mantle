//! Routed mixture-of-experts selection.
//!
//! One implementation of the router contract: per-expert scores (a sigmoid of
//! each logit, or a softmax over all of them), a selection bias that changes
//! only the ranking, the chosen experts' raw scores renormalised to sum one,
//! then `route_scale`. The caller computes the router logits; this module turns
//! them into the selection, so every architecture shares the same top-k order
//! and tie-break.

use crate::activations::{exact_sigmoid, sigmoid};

/// How the router turns its logits into scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterScore {
    /// The fast sigmoid approximation used by the decoder architectures.
    FastSigmoid,
    /// The exact exponential sigmoid the reference comparisons use.
    ExactSigmoid,
    /// A float32 softmax over every expert's logit, `exp(l - max) / sum`. The
    /// bias, when present, is added to the probability, not the logit.
    Softmax,
}

/// A [`RouterScore`] bound to one token's logits: the softmax needs the
/// maximum and the normaliser over every expert before any one score exists.
#[derive(Clone, Copy)]
struct Scorer {
    kind: RouterScore,
    max: f32,
    sum: f32,
}

impl Scorer {
    fn new(kind: RouterScore, logits: &[f32]) -> Self {
        let (mut max, mut sum) = (0.0, 1.0);
        if kind == RouterScore::Softmax {
            max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            sum = logits.iter().map(|&logit| (logit - max).exp()).sum();
        }
        Self { kind, max, sum }
    }

    #[inline]
    fn score(self, logit: f32) -> f32 {
        match self.kind {
            RouterScore::FastSigmoid => sigmoid(logit),
            RouterScore::ExactSigmoid => exact_sigmoid(logit),
            RouterScore::Softmax => (logit - self.max).exp() / self.sum,
        }
    }
}

/// The most experts one token can select. The loader refuses a config above
/// it, so a wider router fails at load rather than routing to nothing.
pub const MAX_TOP_K: usize = 16;

/// Ranking space of a load-balancing bias. Mixture weights always use
/// unbiased scores, even when the ranking operates on logits.
#[derive(Clone, Copy)]
pub enum SelectionBias<'a> {
    Score(&'a [f32]),
    Logit(&'a [f32]),
}

/// Selects up to `top_k` experts for one token.
///
/// The slot order is the reference runtime's insertion sort: descending by
/// `score + bias`, the earlier expert first on a tie. A `top_k` above
/// [`MAX_TOP_K`] is an error: leaving the outputs untouched would route the
/// token through its shared expert alone, which is silent nonsense.
///
/// `norm_eps` is added to the denominator before the weights are normalised.
/// Some architectures' HF references divide by `sum + 1e-6`; the rest divide by
/// the sum alone, which is `norm_eps` 0.
#[allow(clippy::too_many_arguments)]
pub fn select_routed_experts(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    score: RouterScore,
    indices: &mut [usize],
    weights: &mut [f32],
) -> Result<(), String> {
    select_with_bias(
        logits,
        SelectionBias::Score(bias),
        top_k,
        route_scale,
        norm_eps,
        score,
        indices,
        weights,
    )
}

/// [`select_routed_experts`] with an explicit bias space for the ranking.
#[allow(clippy::too_many_arguments)]
pub fn select_with_bias(
    logits: &[f32],
    selection: SelectionBias<'_>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    score: RouterScore,
    indices: &mut [usize],
    weights: &mut [f32],
) -> Result<(), String> {
    let (bias, on_logits) = match selection {
        SelectionBias::Score(bias) => (bias, false),
        SelectionBias::Logit(bias) => (bias, true),
    };
    let experts = logits.len();
    if experts == 0
        || bias.len() != experts
        || top_k == 0
        || top_k > experts
        || indices.len() < top_k
        || weights.len() < top_k
    {
        return Err(format!(
            "ops: router shape mismatch: experts {experts}, top_k {top_k}, bias {}, \
             indices {}, weights {}",
            bias.len(),
            indices.len(),
            weights.len()
        ));
    }
    if top_k > MAX_TOP_K {
        return Err(format!(
            "ops: router selects {top_k} experts, above the {MAX_TOP_K} this selector holds"
        ));
    }
    let scorer = Scorer::new(score, logits);
    let mut best_idx = [usize::MAX; MAX_TOP_K];
    let mut best_score = [-f32::MAX; MAX_TOP_K];
    for (i, &logit) in logits.iter().enumerate() {
        let rank = if on_logits {
            logit
        } else {
            scorer.score(logit)
        };
        let candidate = rank + bias[i];
        let mut pos = top_k;
        for (j, &best) in best_score.iter().enumerate().take(top_k) {
            if candidate > best {
                pos = j;
                break;
            }
        }
        if pos == top_k {
            continue;
        }
        for j in (pos + 1..top_k).rev() {
            best_idx[j] = best_idx[j - 1];
            best_score[j] = best_score[j - 1];
        }
        best_idx[pos] = i;
        best_score[pos] = candidate;
    }
    indices[..top_k].copy_from_slice(&best_idx[..top_k]);
    let mut denom = 0.0f32;
    for &id in indices.iter().take(top_k) {
        if id < experts {
            denom += scorer.score(logits[id]);
        }
    }
    if denom + norm_eps == 0.0 {
        denom = 1.0;
    } else {
        denom += norm_eps;
    }
    for slot in 0..top_k {
        let id = indices[slot];
        weights[slot] = if id < experts {
            (scorer.score(logits[id]) / denom) * route_scale
        } else {
            0.0
        };
    }
    Ok(())
}

/// Top-1 softmax routing with a selection-only balancing bias and an extra
/// skip-expert class at index `num_experts` (ZAYA's `ZayaRouter`).
///
/// `logits` and `bias` both have length `num_experts + 1`. Softmax runs over
/// all `num_experts + 1` logits, top-1 selection ranks by `prob + bias` (earlier
/// index wins ties), and the returned weight is the unnormalised raw softmax
/// probability of the chosen class — or `(None, 0.0)` when the skip class
/// (`num_experts`) wins.
pub fn select_top1_biased_softmax_with_skip(
    logits: &[f32],
    bias: &[f32],
    num_experts: usize,
) -> Result<(Option<usize>, f32), String> {
    let classes = num_experts + 1;
    if num_experts == 0 || logits.len() != classes || bias.len() != classes {
        return Err(format!(
            "ops: skip-router shape mismatch: num_experts {num_experts}, logits {}, bias {}",
            logits.len(),
            bias.len()
        ));
    }
    let scorer = Scorer::new(RouterScore::Softmax, logits);
    let mut best_idx = 0usize;
    let mut best_biased = f32::NEG_INFINITY;
    for i in 0..classes {
        let candidate = scorer.score(logits[i]) + bias[i];
        if candidate > best_biased {
            best_biased = candidate;
            best_idx = i;
        }
    }
    if best_idx == num_experts {
        Ok((None, 0.0))
    } else {
        Ok((Some(best_idx), scorer.score(logits[best_idx])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(logit: f32) -> f32 {
        exact_sigmoid(logit)
    }

    #[test]
    fn sigmoid_bias_space_changes_ids_but_never_seeds_the_weights() {
        let logits = [3.0f32.ln(), 0.0, -3.0f32.ln()];
        let bias = [0.0, 0.0, 0.4];
        let run = |space| {
            let mut ids = [0; 2];
            let mut weights = [0.0; 2];
            select_with_bias(
                &logits,
                space,
                2,
                2.0,
                0.0,
                RouterScore::ExactSigmoid,
                &mut ids,
                &mut weights,
            )
            .unwrap();
            (ids, weights)
        };
        let (score_ids, score_weights) = run(SelectionBias::Score(&bias));
        let (logit_ids, logit_weights) = run(SelectionBias::Logit(&bias));
        assert_eq!(score_ids, [0, 2]);
        assert_eq!(logit_ids, [0, 1]);
        let error = (score_weights[0] - 1.5)
            .abs()
            .max((score_weights[1] - 0.5).abs())
            .max((logit_weights[0] - 1.2).abs())
            .max((logit_weights[1] - 0.8).abs());
        let wrong = (logit_weights[1] - 0.5).abs();
        eprintln!("sigmoid top-k: max error {error:e}, swapped bias space {wrong:e}");
        assert!(error < 1e-6 && wrong > 0.2);
    }

    #[test]
    fn bias_changes_selection_not_weights() {
        // Raw scores pick expert 1 (logit 2); the bias pushes expert 0 first.
        let mut indices = [usize::MAX; 1];
        let mut weights = [0.0f32; 1];
        select_routed_experts(
            &[1.0, 2.0, 0.0],
            &[10.0, 0.0, 0.0],
            1,
            8.0,
            0.0,
            RouterScore::ExactSigmoid,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert_eq!(indices, [0], "selection must use the bias");
        assert!(
            (weights[0] - 8.0).abs() < 1e-6,
            "the weight is the raw score"
        );
    }

    #[test]
    fn ties_prefer_the_lower_index_and_slots_sort_descending() {
        let mut indices = [usize::MAX; 3];
        let mut weights = [0.0f32; 3];
        select_routed_experts(
            &[1.0, 1.0, 2.0],
            &[0.0, 0.0, 0.0],
            3,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert_eq!(indices, [2, 0, 1], "descending, lower index first on a tie");
        let total: f32 = weights.iter().sum();
        assert!((total - 1.0).abs() < 1e-6, "weights renormalise to one");
        assert!((weights[0] - score(2.0) / (2.0 * score(1.0) + score(2.0))).abs() < 1e-6);
    }

    #[test]
    fn the_two_sigmoids_separate_only_where_the_fast_one_clamps() {
        // Above |10| the fast approximation returns exactly 1 while the exact
        // exponential returns 0.99999386, so the normalised weight differs by
        // 5e-6. Fixtures with in-range logits cannot see this choice: there the
        // two agree to f32.
        let mut indices = [usize::MAX; 2];
        let mut weights = [0.0f32; 2];
        let want = exact_sigmoid(12.0) / (exact_sigmoid(12.0) + 0.5);
        select_routed_experts(
            &[12.0, 0.0],
            &[0.0, 0.0],
            2,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert_eq!(indices, [0, 1]);
        assert!(
            (weights[0] - want).abs() < 1e-7,
            "exact weight {} want {want}",
            weights[0]
        );

        select_routed_experts(
            &[12.0, 0.0],
            &[0.0, 0.0],
            2,
            1.0,
            0.0,
            RouterScore::FastSigmoid,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert!(
            (weights[0] - want).abs() > 1e-6,
            "the fast path has to be distinguishable here, got {}",
            weights[0]
        );
    }

    #[test]
    fn top_k_above_the_cap_is_refused() {
        let mut indices = [7usize; 17];
        let mut weights = [0.5f32; 17];
        let error = select_routed_experts(
            &[0.0; 18],
            &[0.0; 18],
            17,
            8.0,
            0.0,
            RouterScore::FastSigmoid,
            &mut indices,
            &mut weights,
        )
        .expect_err("a 17-way selection has nowhere to go");
        assert!(error.contains("17"), "{error}");
        // The outputs must not have been half-written on the way out.
        assert_eq!(indices, [7usize; 17]);
        assert_eq!(weights, [0.5f32; 17]);
    }

    #[test]
    fn sixteen_way_selection_fills_every_slot() {
        // MiniCPM5 selects 16 of 160. A cap of eight would leave all sixteen
        // slots at their pre-filled sentinel and the block would contribute
        // nothing.
        let logits: Vec<f32> = (0..160).map(|i| i as f32 * 0.01).collect();
        let mut indices = [usize::MAX; 16];
        let mut weights = [0.0f32; 16];
        select_routed_experts(
            &logits,
            &[0.0; 160],
            16,
            3.66,
            0.0,
            RouterScore::ExactSigmoid,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert_eq!(
            indices,
            [
                159, 158, 157, 156, 155, 154, 153, 152, 151, 150, 149, 148, 147, 146, 145, 144
            ],
            "the sixteen highest logits, descending"
        );
        let total: f32 = weights.iter().sum();
        assert!(
            (total - 3.66).abs() < 1e-4,
            "the renormalised weights scale by the route factor, got {total}"
        );
    }

    #[test]
    fn norm_eps_enters_the_denominator_like_the_reference() {
        // HF divides by `sum + 1e-6`; the fixture's scores are large enough
        // that the shift is well above f32 noise.
        let logits = [0.5f32, 1.5];
        let mut indices = [usize::MAX; 2];
        let mut weights = [0.0f32; 2];
        select_routed_experts(
            &logits,
            &[0.0, 0.0],
            2,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        let sum = score(0.5) + score(1.5);
        assert!((weights[0] - score(1.5) / (sum + 1e-6)).abs() < 1e-9);
        assert!((weights[1] - score(0.5) / (sum + 1e-6)).abs() < 1e-9);
    }

    /// The reference's float32 softmax over every logit, then the top-k
    /// renormalised: `softmax -> topk -> / sum(topk)`.
    fn reference_softmax_weights(logits: &[f32], chosen: &[usize]) -> Vec<f32> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&e| e / total).collect();
        let kept: f32 = chosen.iter().map(|&i| probs[i]).sum();
        chosen.iter().map(|&i| probs[i] / kept).collect()
    }

    #[test]
    fn softmax_selects_and_renormalises_like_the_reference() {
        let logits = [0.3f32, -1.2, 2.1, 0.9, 2.0, -0.4, 1.7, 0.0];
        let mut indices = [usize::MAX; 3];
        let mut weights = [0.0f32; 3];
        select_routed_experts(
            &logits,
            &[0.0; 8],
            3,
            1.0,
            0.0,
            RouterScore::Softmax,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert_eq!(indices, [2, 4, 6], "the three largest logits, descending");
        let want = reference_softmax_weights(&logits, &indices);
        for (got, want) in weights.iter().zip(&want) {
            assert!((got - want).abs() < 1e-7, "weight {got} want {want}");
        }

        // The same logits through a sigmoid score select the same experts but
        // weigh them far apart, so a port that keeps the sigmoid fails here.
        let mut sigmoid_weights = [0.0f32; 3];
        select_routed_experts(
            &logits,
            &[0.0; 8],
            3,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            &mut indices,
            &mut sigmoid_weights,
        )
        .expect("router");
        let gap = (sigmoid_weights[0] - weights[0]).abs();
        assert!(gap > 1e-2, "softmax and sigmoid weights only {gap} apart");
    }

    #[test]
    fn softmax_bias_is_added_to_the_probability() {
        // Probabilities 0.9526 and 0.0474. A bias of 0.95 on expert 1 lifts it
        // to 0.9974 and past expert 0; added to the logit instead (0.95 against
        // 3.0) it would not.
        let mut indices = [usize::MAX; 1];
        let mut weights = [0.0f32; 1];
        select_routed_experts(
            &[3.0, 0.0],
            &[0.0, 0.95],
            1,
            1.0,
            0.0,
            RouterScore::Softmax,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert_eq!(indices, [1]);
        assert!(
            (weights[0] - 1.0).abs() < 1e-7,
            "one expert keeps all the weight"
        );
    }

    #[test]
    fn softmax_survives_logits_that_overflow_exp() {
        let mut indices = [usize::MAX; 2];
        let mut weights = [0.0f32; 2];
        select_routed_experts(
            &[1000.0, 999.0, -1000.0],
            &[0.0; 3],
            2,
            1.0,
            0.0,
            RouterScore::Softmax,
            &mut indices,
            &mut weights,
        )
        .expect("router");
        assert_eq!(indices, [0, 1]);
        let want = 1.0 / (1.0 + (-1.0f32).exp());
        assert!(
            (weights[0] - want).abs() < 1e-6,
            "weight {} want {want}",
            weights[0]
        );
        assert!(weights.iter().all(|w| w.is_finite()));
    }

    #[test]
    fn shape_mismatches_are_refused() {
        let mut indices = [0usize; 1];
        let mut weights = [0.0f32; 1];
        let error = select_routed_experts(
            &[0.0, 1.0],
            &[0.0],
            1,
            1.0,
            0.0,
            RouterScore::FastSigmoid,
            &mut indices,
            &mut weights,
        );
        assert!(error.is_err());
    }

    #[test]
    fn skip_router_picks_biased_top1_returns_raw_prob_and_skips_last_class() {
        // 2 real experts + 1 skip class (index 2).
        // Logits [1.0, 2.0, 0.5]: raw softmax favours index 1.
        let logits = [1.0f32, 2.0, 0.5];
        let max = 2.0f32;
        let exps = [(1.0 - max).exp(), 1.0, (0.5 - max).exp()];
        let sum: f32 = exps.iter().sum();

        // Bias pushes index 0 above index 1, but weight MUST stay raw prob[0].
        let (idx, w) =
            select_top1_biased_softmax_with_skip(&logits, &[0.5, 0.0, -1.0], 2).expect("route");
        assert_eq!(idx, Some(0));
        assert!(
            (w - exps[0] / sum).abs() < 1e-6,
            "weight must be unnormalised raw softmax prob, got {w}"
        );

        // Bias pushing the skip class (index 2) to the top returns (None, 0.0).
        let (skip_idx, skip_w) =
            select_top1_biased_softmax_with_skip(&logits, &[0.0, 0.0, 2.0], 2).expect("skip");
        assert_eq!(skip_idx, None);
        assert_eq!(skip_w, 0.0);

        // Shape mismatch is refused.
        assert!(select_top1_biased_softmax_with_skip(&logits, &[0.0, 0.0], 2).is_err());
    }
}
