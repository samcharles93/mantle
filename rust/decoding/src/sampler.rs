//! Token sampler.
//!
//! Port of `internal/logits/sampler.go`: repetition penalty, greedy and
//! temperature sampling, top-k, min-p, top-p, and the final draw.
//!
//! Deviation: Go uses `math/rand`'s lagged-Fibonacci source. That generator is
//! not reproduced here; the selection logic takes an injected [`Rng`], so the
//! fixtures replay the exact `Float64` sequence Go consumed and the resulting
//! indices are compared. Seeded production sampling is therefore deterministic
//! in Rust but does not reproduce Go's sequence. Greedy sampling is identical,
//! and that is the parity bar in `DECISIONS.md`.

use mantle_ops::fast_exp;

/// Source of uniform values in `[0, 1)`.
pub trait Rng {
    fn next_f64(&mut self) -> f64;
}

/// SplitMix64, used as the default seeded generator.
///
/// Small, dependency-free and deterministic. It is not Go's `math/rand`; see the
/// module note.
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

/// Sampler configuration. Field names and defaults match Go.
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

/// Stateless-per-call sampler state.
pub struct Sampler {
    rng: Box<dyn Rng>,
    cfg: SamplerConfig,
    greedy: bool,
    seen_mark: Vec<u32>,
    seen_epoch: u32,
    seen_list: Vec<i32>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        Self::with_rng(cfg, Box::new(SplitMix64::new(cfg.seed)))
    }

    /// Build with an injected generator. Used by tests to replay Go's draws.
    pub fn with_rng(mut cfg: SamplerConfig, rng: Box<dyn Rng>) -> Self {
        let greedy = cfg.temperature <= 0.0;
        if cfg.temperature <= 0.0 {
            cfg.temperature = 1.0;
        }
        if cfg.top_k <= 0 {
            cfg.top_k = 40;
        }
        if cfg.top_p <= 0.0 || cfg.top_p > 1.0 {
            cfg.top_p = 1.0;
        }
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
        }
    }

    pub fn config(&self) -> SamplerConfig {
        self.cfg
    }

    pub fn can_use_device_greedy(&self) -> bool {
        self.greedy && self.cfg.repeat_penalty <= 1.0
    }

    /// Draw one index from `logits`, applying `recent` penalties in place.
    ///
    /// Returns the selected index. Panics only where Go panics: `argmax` on an
    /// empty vector.
    pub fn sample(&mut self, logits: &mut [f32], recent: &[i32], exclude_penalty: &[i32]) -> usize {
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

        if self.greedy
            || (self.cfg.top_k == 1 && self.cfg.top_p >= 1.0 && self.cfg.temperature == 1.0)
        {
            return argmax(logits);
        }

        let inv_temp = 1.0f32 / self.cfg.temperature;
        let k = (self.cfg.top_k as usize).min(logits.len());
        let (mut top_idx, top_val) = top_k(logits, k, inv_temp);
        if top_val.is_empty() {
            return 0;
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
            return top_idx[0];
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
        }

        let r = self.rng.next_f64();
        let mut c = 0.0f64;
        for i in 0..cut {
            c += prob[i];
            if r <= c {
                return top_idx[i];
            }
        }

        top_idx[cut - 1]
    }
}

/// Index of the maximum value; panics on an empty slice, as Go does.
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

/// Indices and values of the `k` largest logits scaled by `inv_temp`, ordered
/// largest first. Equal values keep the earlier index ahead, as in Go.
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
            self.0.next().unwrap_or(0.0)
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
        // With top_k 1 and temperature 1 this is the greedy branch, which
        // applies the penalty first. Id 0 is excluded from the penalty, so it
        // keeps 4.0 while id 1 drops to 3.0 and id 0 wins.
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
}
