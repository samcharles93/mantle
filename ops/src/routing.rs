//! Routed mixture-of-experts selection.
//!
//! One implementation of the router contract: sigmoid scores, a selection
//! bias that changes only the ranking, the chosen experts' raw scores
//! renormalised to sum one, then `route_scale`. The caller computes the router
//! logits; this module turns them into the selection, so every architecture
//! shares the same top-k order and tie-break.

use crate::activations::{exact_sigmoid, sigmoid};

/// Which sigmoid the router applies to its logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterScore {
    /// The fast approximation used by the decoder architectures.
    FastSigmoid,
    /// The exact exponential the reference comparisons use.
    ExactSigmoid,
}

impl RouterScore {
    #[inline]
    pub fn apply(self, logit: f32) -> f32 {
        match self {
            Self::FastSigmoid => sigmoid(logit),
            Self::ExactSigmoid => exact_sigmoid(logit),
        }
    }
}

/// The most experts one token can select. The loader refuses a config above
/// it, so a wider router fails at load rather than routing to nothing.
pub const MAX_TOP_K: usize = 16;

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
    let mut best_idx = [usize::MAX; MAX_TOP_K];
    let mut best_score = [-f32::MAX; MAX_TOP_K];
    for (i, &logit) in logits.iter().enumerate() {
        let candidate = score.apply(logit) + bias[i];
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
            denom += score.apply(logits[id]);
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
            (score.apply(logits[id]) / denom) * route_scale
        } else {
            0.0
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(logit: f32) -> f32 {
        exact_sigmoid(logit)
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
}
