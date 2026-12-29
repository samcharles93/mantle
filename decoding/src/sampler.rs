//! Token sampler.
//!
//! Next-token selection: repetition penalty, greedy and temperature
//! sampling, top-k, min-p, top-p, and the final draw.
//!
//! The selection logic takes an injected [`Rng`], so tests can replay exact
//! `[0, 1)` sequences and assert on resulting indices. With the default
//! [`SplitMix64`] and a fixed seed, sampling is fully deterministic.

use mantle_ops::fast_exp;

use crate::constraint::LogitConstraint;

/// Source of uniform values in `[0, 1)`.
pub trait Rng {
    fn next_f64(&mut self) -> f64;
}

/// SplitMix64, used as the default seeded generator.
///
/// Small, dependency-free and deterministic.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: i64) -> Self {
        Self { state: seed as u64 }
    }
}

impl Rng for SplitMix64 {
    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Normalized sparse candidate probability distribution produced by [`Sampler::distribution`].
#[derive(Clone, Debug, PartialEq)]
pub struct SampleDist {
    indices: Vec<usize>,
    probs: Vec<f64>,
}

impl SampleDist {
    /// Constructs a normalized distribution from aligned `(token_ids, probs)` slices.
    pub fn from_parts(indices: Vec<usize>, probs: Vec<f64>) -> Self {
        assert_eq!(indices.len(), probs.len(), "SampleDist length mismatch");
        Self { indices, probs }
    }

    /// Candidate token indices in this distribution.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Probability masses matching [`Self::indices`].
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    /// Probability assigned to `token` under this filtered distribution (`0.0` if pruned).
    pub fn prob(&self, token: usize) -> f64 {
        self.indices
            .iter()
            .zip(&self.probs)
            .find_map(|(&idx, &p)| (idx == token).then_some(p))
            .unwrap_or(0.0)
    }
}

/// Result of verifying a drafted token against a target distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeDecision {
    /// Keep the drafted token and advance to the next slot.
    Accept,
    /// Reject the drafted token and emit this replacement sampled from the
    /// residual distribution `norm(max(0, p_target - p_draft))`.
    Reject(usize),
}

/// Sampler configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplerConfig {
    pub seed: i64,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
}

/// Sampler state. Owned, reusable across calls.
pub struct Sampler {
    rng: Box<dyn Rng>,
    cfg: SamplerConfig,
    greedy: bool,
    seen_mark: Vec<u32>,
    seen_epoch: u32,
    seen_list: Vec<i32>,
    constraint: Option<Box<dyn LogitConstraint>>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        Self::with_rng(cfg, Box::new(SplitMix64::new(cfg.seed)))
    }

    /// Build with an injected generator. Used by tests to drive the
    /// sampler with a scripted sequence.
    pub fn with_rng(mut cfg: SamplerConfig, rng: Box<dyn Rng>) -> Self {
        let greedy = cfg.temperature <= 0.0;
        if greedy {
            cfg.temperature = 1.0;
        }
        if cfg.top_k <= 0 {
            cfg.top_k = 40;
        }
        if cfg.top_p <= 0.0 || cfg.top_p > 1.0 {
            cfg.top_p = 1.0;
        }
        if cfg.min_p <= 0.0 || cfg.min_p > 1.0 {
            cfg.min_p = 0.0;
        }
        // Values in (0, 1] are no-ops: the penalty block only runs when
        // `repeat_penalty > 1.0`. `can_use_device_greedy` relies on this
        // (`repeat_penalty <= 1.0` means "no penalty to apply").
        if cfg.repeat_penalty <= 0.0 {
            cfg.repeat_penalty = 1.0;
        }
        if cfg.repeat_last_n <= 0 {
            cfg.repeat_last_n = 64;
        }
        Self {
            rng,
            cfg,
            greedy,
            seen_mark: Vec::new(),
            seen_epoch: 0,
            seen_list: Vec::new(),
            constraint: None,
        }
    }

    /// Attach a [`LogitConstraint`] to this sampler (builder style).
    pub fn with_constraint(mut self, constraint: Box<dyn LogitConstraint>) -> Self {
        self.constraint = Some(constraint);
        self
    }

    /// Set or clear the active [`LogitConstraint`].
    pub fn set_constraint(&mut self, constraint: Option<Box<dyn LogitConstraint>>) {
        self.constraint = constraint;
    }

    /// Whether a [`LogitConstraint`] is currently attached.
    pub fn has_constraint(&self) -> bool {
        self.constraint.is_some()
    }

    pub fn config(&self) -> SamplerConfig {
        self.cfg
    }

    pub fn is_greedy(&self) -> bool {
        self.greedy || self.cfg.top_k == 1
    }

    pub fn can_use_device_greedy(&self) -> bool {
        self.is_greedy() && self.cfg.repeat_penalty <= 1.0 && self.constraint.is_none()
    }

    /// Whether a sparse set of the top `max_candidates` exact logits suffices
    /// to reproduce this sampler's distribution without downloading the whole
    /// vocabulary. Requires no logit constraint, bounded temperature (`<= 1.5`)
    /// and repetition penalty (`<= 1.3`), and enough candidates to retain all
    /// `top_k` slots even if every token in `repeat_last_n` is penalised.
    pub fn can_use_screened_candidates(&self, max_candidates: usize) -> bool {
        if self.constraint.is_some() || max_candidates == 0 {
            return false;
        }
        if !self.is_greedy() && self.cfg.temperature > 1.5 {
            return false;
        }
        if self.cfg.repeat_penalty > 1.3 {
            return false;
        }
        let need_k = if self.is_greedy() {
            1
        } else {
            self.cfg.top_k as usize
        };
        let penalty_margin = if self.cfg.repeat_penalty > 1.0 {
            self.cfg.repeat_last_n as usize
        } else {
            0
        };
        need_k.saturating_add(penalty_margin) <= max_candidates
    }

    fn finalize_top_k_distribution(
        &self,
        mut top_idx: Vec<usize>,
        top_val: Vec<f32>,
    ) -> SampleDist {
        if top_val.is_empty() {
            return SampleDist {
                indices: vec![0],
                probs: vec![1.0],
            };
        }

        let mut maxv = top_val[0];
        for &v in &top_val[1..] {
            if v > maxv {
                maxv = v;
            }
        }

        let mut prob: Vec<f64> = top_val.iter().map(|&v| fast_exp(v - maxv) as f64).collect();
        let mut sum = 0.0f64;
        for &p in &prob {
            sum += p;
        }
        if sum == 0.0 {
            return SampleDist {
                indices: vec![top_idx[0]],
                probs: vec![1.0],
            };
        }
        let inv_sum = 1.0 / sum;
        for p in &mut prob {
            *p *= inv_sum;
        }

        // Min-p filtering, then renormalise if anything was removed.
        if self.cfg.min_p > 0.0 {
            let max_prob = prob[0];
            let threshold = max_prob * self.cfg.min_p as f64;
            let mut new_len = 0usize;
            let mut new_sum = 0.0f64;
            for i in 0..prob.len() {
                if prob[i] >= threshold {
                    prob[new_len] = prob[i];
                    top_idx[new_len] = top_idx[i];
                    new_sum += prob[i];
                    new_len += 1;
                }
            }
            if new_len < prob.len() {
                prob.truncate(new_len);
                top_idx.truncate(new_len);
                if new_sum > 0.0 {
                    let scale = 1.0 / new_sum;
                    for p in &mut prob {
                        *p *= scale;
                    }
                }
            }
        }

        let mut cut = prob.len();
        if self.cfg.top_p < 1.0 {
            let mut c = 0.0f64;
            for (i, &p) in prob.iter().enumerate() {
                c += p;
                if (c as f32) >= self.cfg.top_p {
                    cut = i + 1;
                    break;
                }
            }
            if cut < prob.len() {
                // Renormalise the kept prefix. Without this, the tail mass
                // (1 - c) is silently assigned to the last surviving
                // candidate during sampling, which over-samples it.
                let inv = 1.0 / c;
                for p in &mut prob[..cut] {
                    *p *= inv;
                }
            }
        }
        prob.truncate(cut);
        top_idx.truncate(cut);

        SampleDist {
            indices: top_idx,
            probs: prob,
        }
    }

    fn scored_candidates(
        &self,
        candidates: &[(usize, f32)],
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> impl Iterator<Item = (usize, f32)> {
        let window = if self.cfg.repeat_penalty > 1.0 && !recent.is_empty() {
            let start = recent.len().saturating_sub(self.cfg.repeat_last_n as usize);
            &recent[start..]
        } else {
            &[]
        };

        candidates.iter().map(move |&(idx, mut logit)| {
            if !window.is_empty()
                && let Ok(id_i32) = i32::try_from(idx)
                && window.contains(&id_i32)
                && !exclude_penalty.contains(&id_i32)
            {
                if logit > 0.0 {
                    logit /= self.cfg.repeat_penalty;
                } else {
                    logit *= self.cfg.repeat_penalty;
                }
            }
            (idx, logit)
        })
    }

    fn greedy_candidate(
        &self,
        candidates: &[(usize, f32)],
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> usize {
        self.scored_candidates(candidates, recent, exclude_penalty)
            .reduce(|best, next| {
                if next.1 > best.1 || (next.1 == best.1 && next.0 < best.0) {
                    next
                } else {
                    best
                }
            })
            .map_or(0, |(idx, _)| idx)
    }

    fn finalize_scored_candidates(&self, mut scored: Vec<(usize, f32)>) -> SampleDist {
        // Largest value first; lower token index breaks ties, matching `top_k`.
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let k = (self.cfg.top_k as usize).min(scored.len());
        scored.truncate(k);
        let (top_idx, top_val): (Vec<usize>, Vec<f32>) = scored.into_iter().unzip();
        self.finalize_top_k_distribution(top_idx, top_val)
    }

    /// Compute the normalized candidate distribution from a sparse list of
    /// `(token_id, exact_logit)` candidates (as produced by two-stage LM head
    /// screening), matching [`Self::distribution`] on the same top-k set.
    pub fn distribution_candidates(
        &mut self,
        candidates: &[(usize, f32)],
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> SampleDist {
        if candidates.is_empty() {
            return SampleDist {
                indices: vec![0],
                probs: vec![1.0],
            };
        }

        if self.constraint.is_some() {
            let max_idx = candidates.iter().map(|&(idx, _)| idx).max().unwrap_or(0);
            let mut dense = vec![f32::NEG_INFINITY; max_idx + 1];
            for (idx, val) in self.scored_candidates(candidates, recent, exclude_penalty) {
                dense[idx] = val;
            }
            if let Some(constraint) = self.constraint.as_deref_mut() {
                constraint.mask_logits(&mut dense);
            }
            if self.is_greedy() {
                return SampleDist {
                    indices: vec![argmax(&dense)],
                    probs: vec![1.0],
                };
            }
            let inv_temp = 1.0f32 / self.cfg.temperature;
            let scored: Vec<(usize, f32)> = candidates
                .iter()
                .filter_map(|&(idx, _)| {
                    let v = dense[idx];
                    (v > f32::NEG_INFINITY).then_some((idx, v * inv_temp))
                })
                .collect();
            if scored.is_empty() {
                return SampleDist {
                    indices: vec![argmax(&dense)],
                    probs: vec![1.0],
                };
            }
            return self.finalize_scored_candidates(scored);
        }

        if self.is_greedy() {
            return SampleDist {
                indices: vec![self.greedy_candidate(candidates, recent, exclude_penalty)],
                probs: vec![1.0],
            };
        }

        let inv_temp = 1.0f32 / self.cfg.temperature;
        let scored: Vec<_> = self
            .scored_candidates(candidates, recent, exclude_penalty)
            .map(|(idx, val)| (idx, val * inv_temp))
            .collect();
        self.finalize_scored_candidates(scored)
    }

    /// Draw one token index from a sparse `(token_id, exact_logit)` candidate
    /// list, applying `recent` repetition penalties.
    pub fn sample_candidates(
        &mut self,
        candidates: &[(usize, f32)],
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> usize {
        self.sample_candidates_with_dist(candidates, recent, exclude_penalty)
            .0
    }

    /// Draw one token index from a sparse `(token_id, exact_logit)` candidate
    /// list and return the filtered distribution used.
    pub fn sample_candidates_with_dist(
        &mut self,
        candidates: &[(usize, f32)],
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> (usize, SampleDist) {
        let dist = self.distribution_candidates(candidates, recent, exclude_penalty);
        let tok = self.draw_from_dist(&dist);
        if let Some(constraint) = self.constraint.as_deref_mut() {
            constraint.advance(tok);
        }
        (tok, dist)
    }

    fn prepare_logits(&mut self, logits: &mut [f32], recent: &[i32], exclude_penalty: &[i32]) {
        if self.cfg.repeat_penalty > 1.0 && !recent.is_empty() {
            let start = recent.len().saturating_sub(self.cfg.repeat_last_n as usize);
            let window = &recent[start..];

            if self.seen_mark.len() < logits.len() {
                self.seen_mark = vec![0; logits.len()];
            }
            self.seen_epoch = self.seen_epoch.wrapping_add(1);
            if self.seen_epoch == 0 {
                self.seen_mark.fill(0);
                self.seen_epoch = 1;
            }
            self.seen_list.clear();

            for &id in window {
                let Ok(idx) = usize::try_from(id) else {
                    continue;
                };
                if idx < logits.len() && self.seen_mark[idx] != self.seen_epoch {
                    self.seen_mark[idx] = self.seen_epoch;
                    self.seen_list.push(id);
                }
            }

            for &id in exclude_penalty {
                if let Ok(idx) = usize::try_from(id)
                    && idx < logits.len()
                {
                    self.seen_mark[idx] = 0;
                }
            }

            for &id in &self.seen_list {
                let Ok(idx) = usize::try_from(id) else {
                    continue;
                };
                if self.seen_mark[idx] != self.seen_epoch {
                    continue;
                }
                if logits[idx] > 0.0 {
                    logits[idx] /= self.cfg.repeat_penalty;
                } else {
                    logits[idx] *= self.cfg.repeat_penalty;
                }
            }
        }

        if let Some(constraint) = self.constraint.as_deref_mut() {
            constraint.mask_logits(logits);
        }
    }

    /// Apply repetition penalties in place and compute the normalized candidate
    /// distribution for the current logits.
    pub fn distribution(
        &mut self,
        logits: &mut [f32],
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> SampleDist {
        self.prepare_logits(logits, recent, exclude_penalty);

        // `top_k == 1` already resolves to argmax in the general path:
        // penalty is applied above, temperature is a monotone positive
        // scale so it can't change the argmax, and `top_p` with a single
        // candidate always keeps it. Handle it directly to skip the top-k
        // scan and softmax machinery.
        if self.is_greedy() {
            return SampleDist {
                indices: vec![argmax(logits)],
                probs: vec![1.0],
            };
        }

        let inv_temp = 1.0f32 / self.cfg.temperature;
        let k = (self.cfg.top_k as usize).min(logits.len());
        let (top_idx, top_val) = top_k(logits, k, inv_temp);
        self.finalize_top_k_distribution(top_idx, top_val)
    }

    /// Draw a token index from a [`SampleDist`] without consuming RNG when the
    /// distribution is a 1-element point mass (greedy / `top_k == 1`).
    pub fn draw_from_dist(&mut self, dist: &SampleDist) -> usize {
        if dist.indices.len() == 1 {
            return dist.indices[0];
        }
        let r = self.rng.next_f64();
        let mut c = 0.0f64;
        for (&idx, &p) in dist.indices.iter().zip(&dist.probs) {
            c += p;
            if r <= c {
                return idx;
            }
        }
        // Numerical safety: `r` slightly above the accumulated prefix sum
        // due to float rounding. Return the last kept candidate.
        *dist.indices.last().unwrap_or(&0)
    }

    /// Draw one index from `logits`, applying `recent` penalties in place.
    ///
    /// Panics on empty `logits` (via [`argmax`]).
    pub fn sample(&mut self, logits: &mut [f32], recent: &[i32], exclude_penalty: &[i32]) -> usize {
        let tok = if self.is_greedy() {
            self.prepare_logits(logits, recent, exclude_penalty);
            argmax(logits)
        } else {
            let dist = self.distribution(logits, recent, exclude_penalty);
            self.draw_from_dist(&dist)
        };
        if let Some(constraint) = self.constraint.as_deref_mut() {
            constraint.advance(tok);
        }
        tok
    }

    /// Draw one index from `logits` and return the normalized distribution used.
    pub fn sample_with_dist(
        &mut self,
        logits: &mut [f32],
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> (usize, SampleDist) {
        let dist = self.distribution(logits, recent, exclude_penalty);
        let tok = self.draw_from_dist(&dist);
        if let Some(constraint) = self.constraint.as_deref_mut() {
            constraint.advance(tok);
        }
        (tok, dist)
    }

    /// Verify a `drafted` token using exact speculative rejection sampling
    /// against `target`, preserving `target`'s exact output distribution.
    ///
    /// When `draft` is `None`, the drafter is treated as a deterministic point
    /// mass on `drafted`.
    pub fn verify_speculative(
        &mut self,
        target: &SampleDist,
        draft: Option<&SampleDist>,
        drafted: usize,
    ) -> SpeculativeDecision {
        if self.is_greedy() {
            let best = target.indices[0];
            return if best == drafted {
                SpeculativeDecision::Accept
            } else {
                SpeculativeDecision::Reject(best)
            };
        }

        let p_x = target.prob(drafted);
        let q_x = match draft {
            Some(q) => q.prob(drafted),
            None => 1.0,
        };
        let accept = if q_x == 0.0 {
            p_x > 0.0
        } else if p_x >= q_x {
            true
        } else {
            self.rng.next_f64() < (p_x / q_x)
        };
        if accept {
            return SpeculativeDecision::Accept;
        }

        let mut res_idx = Vec::with_capacity(target.indices.len());
        let mut res_w = Vec::with_capacity(target.indices.len());
        let mut res_sum = 0.0f64;
        for (&idx, &p_v) in target.indices.iter().zip(&target.probs) {
            let q_v = match draft {
                Some(q) => q.prob(idx),
                None => {
                    if idx == drafted {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            let r = (p_v - q_v).max(0.0);
            if r > 0.0 {
                res_sum += r;
                res_idx.push(idx);
                res_w.push(r);
            }
        }
        if res_sum > 0.0 {
            let u = self.rng.next_f64() * res_sum;
            let mut c = 0.0f64;
            for (&idx, &w) in res_idx.iter().zip(&res_w) {
                c += w;
                if u <= c {
                    return SpeculativeDecision::Reject(idx);
                }
            }
            return SpeculativeDecision::Reject(*res_idx.last().expect("res_sum > 0"));
        }
        SpeculativeDecision::Reject(self.draw_from_dist(target))
    }
}

/// Index of the maximum value; panics on empty input.
pub fn argmax(x: &[f32]) -> usize {
    assert!(!x.is_empty(), "argmax: empty slice");
    let mut best_i = 0usize;
    let mut best_v = x[0];
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Indices and values of the `k` largest logits scaled by `inv_temp`,
/// ordered largest first. Stable: equal values keep the earlier index
/// ahead.
fn top_k(logits: &[f32], k: usize, inv_temp: f32) -> (Vec<usize>, Vec<f32>) {
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut top_idx: Vec<usize> = Vec::with_capacity(k + 1);
    let mut top_val: Vec<f32> = Vec::with_capacity(k + 1);

    for (i, &l) in logits.iter().enumerate() {
        let v = l * inv_temp;
        let mut pos = top_val.len();
        while pos > 0 && top_val[pos - 1] < v {
            pos -= 1;
        }
        if pos >= k {
            continue;
        }
        top_idx.push(0);
        top_val.push(0.0);
        let len = top_idx.len();
        top_idx.copy_within(pos..len - 1, pos + 1);
        top_val.copy_within(pos..len - 1, pos + 1);
        top_idx[pos] = i;
        top_val[pos] = v;
        if top_val.len() > k {
            top_idx.truncate(k);
            top_val.truncate(k);
        }
    }

    if top_idx.is_empty() {
        return (vec![0], vec![0.0]);
    }
    (top_idx, top_val)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Yields a fixed sequence, for deterministic selection tests.
    struct Seq(std::vec::IntoIter<f64>);
    impl Rng for Seq {
        fn next_f64(&mut self) -> f64 {
            self.0
                .next()
                .expect("Seq exhausted: test scripted fewer draws than sampler consumed")
        }
    }

    #[test]
    fn greedy_returns_argmax() {
        let mut logs = vec![-1.0, 5.0, 3.0, 7.0, 2.0];
        let mut s = Sampler::new(SamplerConfig {
            seed: 99,
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            ..Default::default()
        });
        assert_eq!(s.sample(&mut logs, &[], &[]), 3);
    }

    #[test]
    fn temperature_zero_is_greedy() {
        let mut logs = vec![-1.0, 5.0, 3.0, 7.0, 2.0];
        let mut s = Sampler::new(SamplerConfig {
            seed: 99,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            ..Default::default()
        });
        assert_eq!(s.sample(&mut logs, &[], &[]), 3);
    }

    #[test]
    fn top_k_one_takes_fast_path_regardless_of_other_params() {
        // Regression: the fast path used to require
        // `top_p >= 1.0 && temperature == 1.0`, missing this case even
        // though `top_k == 1` alone resolves to argmax.
        let mut logs = vec![-1.0, 5.0, 3.0, 7.0, 2.0];
        let mut s = Sampler::new(SamplerConfig {
            seed: 99,
            temperature: 0.5,
            top_k: 1,
            top_p: 0.9,
            ..Default::default()
        });
        assert_eq!(s.sample(&mut logs, &[], &[]), 3);
    }

    #[test]
    fn top_p_keeps_only_the_dominant_candidate() {
        let mut s = Sampler::new(SamplerConfig {
            seed: 7,
            temperature: 1.0,
            top_k: 5,
            top_p: 0.5,
            ..Default::default()
        });
        for _ in 0..10 {
            let mut logs = vec![10.0, 0.0, 0.0, 0.0, 0.0];
            assert_eq!(s.sample(&mut logs, &[], &[]), 0);
        }
    }

    #[test]
    fn top_p_renormalises_the_kept_prefix() {
        // logits all equal -> uniform probs [0.2; 5].
        // top_p = 0.5 -> cut = 3 (c = 0.6).
        // Renormalised: [1/3, 1/3, 1/3].
        // r = 0.5 -> idx 1 (with renormalisation) or idx 2 (without).
        let mut s = Sampler::with_rng(
            SamplerConfig {
                temperature: 1.0,
                top_k: 5,
                top_p: 0.5,
                ..Default::default()
            },
            Box::new(Seq(vec![0.5].into_iter())),
        );
        let mut logs = vec![0.0f32; 5];
        assert_eq!(s.sample(&mut logs, &[], &[]), 1);
    }

    #[test]
    fn determinism_for_a_seed() {
        let cfg = SamplerConfig {
            seed: 42,
            temperature: 0.9,
            top_k: 4,
            top_p: 0.95,
            ..Default::default()
        };
        let logs = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let mut a = Sampler::new(cfg);
        let mut b = Sampler::new(cfg);
        for _ in 0..16 {
            let mut la = logs;
            let mut lb = logs;
            assert_eq!(a.sample(&mut la, &[], &[]), b.sample(&mut lb, &[], &[]));
        }
    }

    #[test]
    fn repeat_penalty_divides_positive_and_multiplies_negative() {
        let mut s = Sampler::with_rng(
            SamplerConfig {
                temperature: 1.0,
                top_k: 5,
                top_p: 1.0,
                repeat_penalty: 2.0,
                repeat_last_n: 8,
                ..Default::default()
            },
            Box::new(Seq(vec![0.0].into_iter())),
        );
        let mut logs = vec![4.0f32, -4.0, 0.0];
        s.sample(&mut logs, &[0, 1], &[]);
        assert_eq!(logs[0], 2.0);
        assert_eq!(logs[1], -8.0);
        assert_eq!(logs[2], 0.0);
    }

    #[test]
    fn exclude_penalty_skips_those_ids() {
        let mut s = Sampler::with_rng(
            SamplerConfig {
                temperature: 1.0,
                top_k: 1,
                top_p: 1.0,
                repeat_penalty: 2.0,
                repeat_last_n: 8,
                ..Default::default()
            },
            Box::new(Seq(vec![0.0].into_iter())),
        );
        let mut logs = vec![4.0f32, 6.0];
        // top_k 1 -> greedy branch, which applies the penalty first. Id 0
        // is excluded, so it keeps 4.0 while id 1 drops to 3.0, and id 0
        // wins.
        assert_eq!(s.sample(&mut logs, &[0, 1], &[0]), 0);
        assert_eq!(logs[0], 4.0);
    }

    #[test]
    fn top_k_matches_reference_order() {
        let logs = [0.5f32, 0.5, 0.9, 0.1, 0.9];
        let (idx, val) = top_k(&logs, 3, 1.0);
        assert_eq!(idx, vec![2, 4, 0]);
        assert_eq!(val, vec![0.9, 0.9, 0.5]);
    }

    #[test]
    fn min_p_above_one_is_clamped_not_panicked() {
        // Before the clamp this walked into `top_idx[cut - 1]` with
        // `cut == 0` after min-p truncated everything, i.e. an OOB panic.
        // The clamp treats an out-of-range min_p the same as the top_p
        // clamp treats an out-of-range top_p: disable the filter.
        let mut s = Sampler::with_rng(
            SamplerConfig {
                temperature: 1.0,
                top_k: 5,
                top_p: 1.0,
                min_p: 1.5,
                ..Default::default()
            },
            Box::new(Seq(vec![0.5].into_iter())),
        );
        let mut logs = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        let idx = s.sample(&mut logs, &[], &[]);
        assert!(idx < logs.len());
    }

    #[test]
    fn speculative_rejection_sampling_preserves_target_distribution() {
        let cfg = SamplerConfig {
            seed: 123,
            temperature: 0.8,
            top_k: 4,
            top_p: 1.0,
            ..Default::default()
        };
        let mut s = Sampler::new(cfg);
        let mut target_logits = [1.5f32, 0.8, -0.2, -1.0];
        let mut draft_logits = [0.4f32, 1.4, 0.3, -0.5];
        let target_dist = s.distribution(&mut target_logits, &[], &[]);
        let draft_dist = s.distribution(&mut draft_logits, &[], &[]);

        let trials = 24_000usize;
        let mut counts = [0usize; 4];
        for _ in 0..trials {
            let drafted = s.draw_from_dist(&draft_dist);
            let emitted = match s.verify_speculative(&target_dist, Some(&draft_dist), drafted) {
                SpeculativeDecision::Accept => drafted,
                SpeculativeDecision::Reject(rep) => rep,
            };
            counts[emitted] += 1;
        }
        for (i, &count) in counts.iter().enumerate() {
            let empirical = count as f64 / trials as f64;
            let expected = target_dist.prob(i);
            assert!(
                (empirical - expected).abs() < 0.015,
                "token {i}: empirical {empirical:.4} != expected {expected:.4}"
            );
        }

        // Deterministic (no draft distribution) case also matches exact target p.
        let mut point_counts = [0usize; 4];
        for _ in 0..trials {
            let drafted = 1usize;
            let emitted = match s.verify_speculative(&target_dist, None, drafted) {
                SpeculativeDecision::Accept => drafted,
                SpeculativeDecision::Reject(rep) => rep,
            };
            point_counts[emitted] += 1;
        }
        for (i, &count) in point_counts.iter().enumerate() {
            let empirical = count as f64 / trials as f64;
            let expected = target_dist.prob(i);
            assert!(
                (empirical - expected).abs() < 0.015,
                "point draft token {i}: empirical {empirical:.4} != expected {expected:.4}"
            );
        }
    }

    #[test]
    fn speculative_rejection_accepts_all_when_draft_matches_target() {
        let cfg = SamplerConfig {
            seed: 77,
            temperature: 0.8,
            top_k: 4,
            top_p: 0.95,
            ..Default::default()
        };
        let mut s = Sampler::new(cfg);
        let mut logits_a = [2.0f32, 1.0, 0.5, -0.5];
        let mut logits_b = logits_a;
        let target_dist = s.distribution(&mut logits_a, &[], &[]);
        let draft_dist = s.distribution(&mut logits_b, &[], &[]);
        for _ in 0..500 {
            let drafted = s.draw_from_dist(&draft_dist);
            assert_eq!(
                s.verify_speculative(&target_dist, Some(&draft_dist), drafted),
                SpeculativeDecision::Accept
            );
        }
    }

    #[test]
    fn speculative_greedy_accepts_argmax_and_rejects_mismatch() {
        let mut s = Sampler::with_rng(
            SamplerConfig {
                temperature: 0.0,
                ..Default::default()
            },
            Box::new(Seq(Vec::new().into_iter())),
        );
        let mut logs = [0.1f32, 3.0, 1.0];
        let target_dist = s.distribution(&mut logs, &[], &[]);
        assert_eq!(
            s.verify_speculative(&target_dist, None, 1),
            SpeculativeDecision::Accept
        );
        assert_eq!(
            s.verify_speculative(&target_dist, None, 2),
            SpeculativeDecision::Reject(1)
        );
    }

    #[test]
    fn can_use_device_greedy_is_false_when_constrained() {
        use crate::constraint::{JsonConstraint, VocabTable};

        let vocab = VocabTable::from_slices(
            &[b"<eos>".as_slice(), b"{".as_slice(), b"}".as_slice()],
            &[0],
        );
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        assert!(s.can_use_device_greedy());
        assert!(!s.has_constraint());

        s.set_constraint(Some(Box::new(JsonConstraint::json_object(vocab.clone()))));
        assert!(s.has_constraint());
        assert!(!s.can_use_device_greedy());

        s.set_constraint(None);
        assert!(!s.has_constraint());
        assert!(s.can_use_device_greedy());

        let s2 = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        })
        .with_constraint(Box::new(JsonConstraint::json_object(vocab)));
        assert!(!s2.can_use_device_greedy());
    }

    #[test]
    fn constrained_sampler_masks_and_advances_without_nan() {
        use crate::constraint::{JsonConstraint, JsonValue, VocabTable};

        let vocab = VocabTable::from_slices(
            &[
                b"<eos>".as_slice(),
                b"bad".as_slice(),
                b"{".as_slice(),
                b"}".as_slice(),
                b"\"ok\"".as_slice(),
                b":".as_slice(),
                b"true".as_slice(),
            ],
            &[0],
        );
        let schema = r#"{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}},"additionalProperties":false}"#;
        let constraint = JsonConstraint::json_schema(vocab.clone(), schema).unwrap();
        let mut s = Sampler::new(SamplerConfig {
            seed: 5,
            temperature: 0.7,
            top_k: 7,
            top_p: 1.0,
            ..Default::default()
        })
        .with_constraint(Box::new(constraint));

        let mut text = String::new();
        for _ in 0..16 {
            let mut logits = vec![10.0, 20.0, 1.0, 15.0, 2.0, 1.0, 1.0];
            let tok = s.sample(&mut logits, &[], &[]);
            assert!(!logits.iter().any(|x| x.is_nan()));
            if vocab.is_eos(tok) {
                break;
            }
            text.push_str(std::str::from_utf8(vocab.piece(tok).unwrap()).unwrap());
        }
        let parsed = JsonValue::parse(&text).expect("valid JSON output");
        let JsonValue::Object(map) = parsed else {
            panic!("expected object");
        };
        assert_eq!(map.get("ok"), Some(&JsonValue::Bool(true)));
    }

    #[test]
    fn greedy_candidates_match_dense_without_rng() {
        let recent = [1, 2, 3, 3];
        let exclude = [2];
        for (temperature, top_k) in [(0.0, 40), (0.7, 1)] {
            let cfg = SamplerConfig {
                temperature,
                top_k,
                repeat_penalty: 1.25,
                repeat_last_n: 3,
                ..Default::default()
            };
            let mut s = Sampler::with_rng(cfg, Box::new(Seq(Vec::new().into_iter())));
            // Token 1 has left the window, 2 is exempt, and 3 is penalised only once.
            for (scores, expected) in [
                ([4.0, 4.0, 5.0], 1),
                ([3.0, 4.0, 5.0], 2),
                ([3.0, 3.5, 5.0], 3),
                ([-3.0, -2.25, -2.0], 2),
            ] {
                let mut logits = [f32::NEG_INFINITY, scores[0], scores[1], scores[2]];
                let candidates = [
                    (3, logits[3]),
                    (2, logits[2]),
                    (1, logits[1]),
                    (0, logits[0]),
                ];
                let dense = s.distribution(&mut logits, &recent, &exclude);
                assert_eq!(
                    s.distribution_candidates(&candidates, &recent, &exclude),
                    dense
                );
                assert_eq!(
                    s.sample_candidates(&candidates, &recent, &exclude),
                    expected
                );
                assert_eq!(dense.prob(expected), 1.0);
            }
            assert_eq!(s.sample_candidates(&[], &recent, &exclude), 0);
        }
    }

    #[test]
    fn greedy_candidates_advance_constraint_once() {
        use crate::constraint::{JsonConstraint, VocabTable};

        // Repeating the opener would nest another object, leaving the JSON incomplete.
        let vocab = VocabTable::from_slices(&[b"<eos>".as_slice(), b"{\"a\":", b"true}"], &[0]);
        let mut s = Sampler::with_rng(
            SamplerConfig::default(),
            Box::new(Seq(Vec::new().into_iter())),
        )
        .with_constraint(Box::new(JsonConstraint::json_object(vocab)));
        assert_eq!(s.sample_candidates(&[(1, 2.0)], &[], &[]), 1);
        assert_eq!(s.sample(&mut [1.0, 2.0, 3.0], &[], &[]), 2);
        assert!(s.constraint.as_ref().unwrap().is_complete());
    }

    #[test]
    fn constrained_candidates_mask_disallowed_tokens_greedy_and_stochastic() {
        use crate::constraint::{JsonConstraint, VocabTable};

        let vocab = VocabTable::from_slices(
            &[
                b"<eos>".as_slice(),
                b"bad".as_slice(),
                b"{".as_slice(),
                b"}".as_slice(),
            ],
            &[0],
        );

        // Greedy candidate path masks out higher-scoring disallowed tokens.
        let mut greedy = Sampler::with_rng(
            SamplerConfig::default(),
            Box::new(Seq(Vec::new().into_iter())),
        )
        .with_constraint(Box::new(JsonConstraint::json_object(vocab.clone())));
        let dist = greedy.distribution_candidates(&[(0, 15.0), (1, 20.0), (2, 1.0)], &[], &[]);
        assert_eq!(dist.indices(), &[2]);
        assert_eq!(dist.probs(), &[1.0]);
        assert_eq!(
            greedy.sample_candidates(&[(0, 15.0), (1, 20.0), (2, 1.0)], &[], &[]),
            2
        );
        // After `{`, `}` (3) is legal while `bad` (1) and `<eos>` (0) remain disallowed.
        assert_eq!(
            greedy.sample_candidates(&[(0, 15.0), (1, 20.0), (3, 1.0)], &[], &[]),
            3
        );
        assert!(greedy.constraint.as_ref().unwrap().is_complete());
        // Once complete, `<eos>` (0) is chosen even when `0` is absent from candidates.
        let eos_dist = greedy.distribution_candidates(&[(1, 10.0), (2, 5.0)], &[], &[]);
        assert_eq!(eos_dist.indices(), &[0]);

        // Stochastic candidate path masks disallowed tokens before softmax/top-k.
        let mut stoch = Sampler::with_rng(
            SamplerConfig {
                temperature: 0.8,
                top_k: 4,
                top_p: 1.0,
                ..Default::default()
            },
            Box::new(Seq(vec![0.5].into_iter())),
        )
        .with_constraint(Box::new(JsonConstraint::json_object(vocab)));
        let (tok, sdist) =
            stoch.sample_candidates_with_dist(&[(0, 15.0), (1, 20.0), (2, 1.0)], &[], &[]);
        assert_eq!(tok, 2);
        assert_eq!(sdist.indices(), &[2]);
        assert_eq!(sdist.probs(), &[1.0]);
    }

    #[test]
    fn sample_candidates_matches_full_vocab_distribution_and_rng() {
        let cfg = SamplerConfig {
            seed: 42,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.15,
            repeat_last_n: 64,
        };
        let mut full_sampler = Sampler::new(cfg);
        let mut cand_sampler = Sampler::new(cfg);
        assert!(cand_sampler.can_use_screened_candidates(128));
        assert!(!cand_sampler.can_use_screened_candidates(64));

        let mut full_logits = vec![-20.0f32; 512];
        for (i, v) in full_logits.iter_mut().enumerate().take(128) {
            // Mix positive, negative, and tied values across the top 128.
            *v = if i % 7 == 0 {
                4.5 - (i as f32) * 0.05
            } else {
                12.0 - (i as f32) * 0.1
            };
        }
        full_logits[11] = full_logits[3]; // exact tie
        full_logits[200] = -1.5; // negative value inside top 128

        let mut ranked: Vec<(usize, f32)> = full_logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let cands: Vec<(usize, f32)> = ranked[..128].to_vec();

        let recent: Vec<i32> = vec![0, 1, 2, 3, 11, 200, 5];
        let exclude: Vec<i32> = vec![2];

        let mut logits_copy = full_logits.clone();
        let d_full = full_sampler.distribution(&mut logits_copy, &recent, &exclude);
        let d_cand = cand_sampler.distribution_candidates(&cands, &recent, &exclude);
        assert_eq!(d_cand, d_full);

        for _ in 0..8 {
            let mut l = full_logits.clone();
            let t_full = full_sampler.sample(&mut l, &recent, &exclude);
            let t_cand = cand_sampler.sample_candidates(&cands, &recent, &exclude);
            assert_eq!(t_cand, t_full);
        }
    }

    #[test]
    fn can_use_screened_candidates_respects_bounds() {
        let base = SamplerConfig {
            temperature: 0.7,
            top_k: 40,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            ..Default::default()
        };
        assert!(Sampler::new(base).can_use_screened_candidates(128));
        assert!(
            !Sampler::new(SamplerConfig {
                temperature: 2.0,
                ..base
            })
            .can_use_screened_candidates(128)
        );
        assert!(
            !Sampler::new(SamplerConfig {
                repeat_penalty: 1.5,
                ..base
            })
            .can_use_screened_candidates(128)
        );
        assert!(
            !Sampler::new(SamplerConfig { top_k: 80, ..base }).can_use_screened_candidates(128)
        );
        // Without repeat penalty, top_k=128 fits in 128 candidates.
        assert!(
            Sampler::new(SamplerConfig {
                top_k: 128,
                repeat_penalty: 1.0,
                ..base
            })
            .can_use_screened_candidates(128)
        );
    }
}
