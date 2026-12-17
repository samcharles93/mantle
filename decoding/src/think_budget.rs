//! Generation-time thinking budget controller and pre-sampling logit hook.
//!
//! Unlike [`crate::reasoning::Splitter::set_reasoning_budget`], which discards
//! reasoning characters post-hoc after paying full decode compute, a
//! [`LogitProcessor`] runs before token selection on each decode step.
//! [`ThinkBudgetController`] uses this hook to bias or force the architecture's
//! closing thinking tag (e.g. `</think>`) via hard cutoffs, adaptive/boundary-aware
//! soft ramps, or dynamic rumination detection (n-gram repetition and rolling entropy).

use std::collections::{HashMap, HashSet, VecDeque};

use mantle_ops::fast_exp;

/// Pre-sampling logit processor hook invoked on each decode step.
///
/// Implementations inspect or mutate `logits` before the sampler draws the
/// next token, and receive [`Self::observe_token`] once a token is committed.
pub trait LogitProcessor {
    /// True when the processor may inspect or modify logits on the next decode
    /// step. Returning `false` lets drivers use device-side greedy fast paths
    /// once no further intervention is needed.
    fn is_active(&self) -> bool {
        true
    }

    /// Inspect or transform `logits` in place prior to sampling.
    fn process(&mut self, logits: &mut [f32], context: &[i32]);

    /// Notify the processor of a newly committed token.
    fn observe_token(&mut self, _token: i32) {}

    /// Reset per-turn internal state for a new generation turn.
    fn reset(&mut self) {}
}

/// Termination policy inside a thinking block.
#[derive(Clone, Debug, PartialEq)]
pub enum ThinkBudgetPolicy {
    /// Passive observation only: tracks thinking tokens, entropy, close-tag
    /// logit gaps, and repetition without altering logits.
    Unlimited,
    /// Force the closing tag once `budget` thinking tokens have been emitted.
    HardCutoff { budget: usize },
    /// Smoothly add a ramping logit bias to the closing tag over
    /// `[budget * ramp_start_frac, budget)` so the model closes preferentially
    /// at a natural clause or sentence boundary, with a hard cutoff at `budget`.
    ///
    /// When `adaptive_scale` is true, the bias magnitude is automatically
    /// calibrated from the model's observed median `max_logit - logits[close]`
    /// gap over `0..ramp_start`, ramping from `start_mult * median_gap` to
    /// `end_mult * median_gap`. This handles models with different logit scales
    /// (e.g. LFM2.5 median gap ~25 vs Qwen3 median gap ~45) without per-model
    /// tuning.
    ///
    /// When `boundary_close` is true and `ThinkBudgetConfig::boundary_tokens`
    /// is populated, reaching a sentence-ending token inside the ramp window
    /// adds enough bias to close cleanly on that boundary rather than mid-clause.
    SoftRamp {
        budget: usize,
        /// Fraction of `budget` at which the logit ramp begins (typically `0.75`).
        ramp_start_frac: f32,
        /// Fallback maximum additive logit bias when `adaptive_scale` is false
        /// or too few tokens were observed before `ramp_start`.
        max_bias: f32,
        /// Calibrate bias against the model's observed median close-tag gap.
        adaptive_scale: bool,
        /// Starting multiplier of median close gap at `ramp_start` (e.g. `0.70`).
        start_mult: f32,
        /// Ending multiplier of median close gap near `budget` (e.g. `1.15`).
        end_mult: f32,
        /// Shape exponent for the ramp (`1.0` = linear, `2.0` = quadratic).
        power: f32,
        /// Close preferentially immediately after a sentence-boundary token
        /// inside the ramp window.
        boundary_close: bool,
    },
    /// Dynamically detect circular rumination inside `<think>` via exact n-gram
    /// self-repetition and/or rolling logit entropy, then close either
    /// immediately or via a short boundary-aware soft-ramp wind-down.
    DynamicRumination {
        /// Minimum thinking tokens before dynamic triggers can fire.
        min_think_tokens: usize,
        /// Optional safety ceiling on thinking tokens (`None` = no hard ceiling).
        max_budget: Option<usize>,
        /// Length of token n-grams tracked for self-repetition (`0` disables).
        ngram_len: usize,
        /// Number of occurrences of an `ngram_len` sequence that triggers
        /// repetition closing (e.g. `2` = first exact repeat).
        ngram_max_occurrences: usize,
        /// Rolling window size for Shannon entropy monitoring (`0` disables).
        entropy_window: usize,
        /// If `Some(h)`, trigger when rolling mean entropy stays `< h` (nats)
        /// for `entropy_patience` consecutive tokens.
        low_entropy_threshold: Option<f32>,
        /// If `Some(h)`, trigger when rolling mean entropy stays `> h` (nats)
        /// for `entropy_patience` consecutive tokens.
        high_entropy_threshold: Option<f32>,
        /// If `Some(r)`, trigger when rolling mean entropy drops below
        /// `r * warmup_mean_entropy` (model-scale invariant collapse detector).
        low_entropy_ratio: Option<f32>,
        /// If `Some(r)`, trigger when rolling mean entropy rises above
        /// `r * warmup_mean_entropy` (model-scale invariant flailing detector).
        high_entropy_ratio: Option<f32>,
        /// Consecutive tokens an entropy threshold must be crossed to trigger.
        entropy_patience: usize,
        /// Grace window of soft-ramp tokens after a dynamic trigger fires
        /// (`0` = immediate hard close on the next token).
        grace_tokens: usize,
        /// Close at the first sentence-boundary token inside the grace window.
        boundary_grace: bool,
    },
}

/// Configuration for [`ThinkBudgetController`].
#[derive(Clone, Debug, PartialEq)]
pub struct ThinkBudgetConfig {
    /// Token sequence opening a thinking block (e.g. `<think>`). Empty when
    /// the prompt always opens the block and re-opening cannot occur.
    pub open_tokens: Vec<i32>,
    /// Token sequence closing a thinking block (e.g. `</think>`). Must be
    /// non-empty for budget enforcement to take effect.
    pub close_tokens: Vec<i32>,
    /// Optional set of token IDs whose decoded text ends a sentence or paragraph
    /// (e.g. `.`, `!`, `?`, `\n`). Used by boundary-aware soft ramp / grace.
    pub boundary_tokens: Vec<i32>,
    /// True when the prompt itself ended inside an open thinking block.
    pub starts_inside_thinking: bool,
    /// Suppress re-opening `<think>` after a thinking block has been closed.
    pub suppress_reopen: bool,
    /// Active budget policy.
    pub policy: ThinkBudgetPolicy,
}

/// How the thinking block terminated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloseReason {
    /// Thinking never closed before generation ended (or never opened).
    #[default]
    None,
    /// The model emitted the close tag before any bias or trigger fired.
    Natural,
    /// The model emitted the close tag during the soft-ramp window before the
    /// hard ceiling was reached.
    SoftRamp,
    /// The hard token budget ceiling forced the close tag.
    HardCap,
    /// Dynamic n-gram self-repetition triggered closing.
    Repetition,
    /// Dynamic rolling entropy triggered closing.
    Entropy,
}

/// Per-turn telemetry collected by [`ThinkBudgetController`].
#[derive(Clone, Debug, Default)]
pub struct ThinkBudgetStats {
    pub entered_thinking: bool,
    pub think_tokens: usize,
    pub answer_tokens: usize,
    pub close_reason: CloseReason,
    /// Thinking token index at which dynamic rumination triggered (if any).
    pub trigger_step: Option<usize>,
    /// Number of times re-opening `<think>` was suppressed after closing.
    pub reopen_suppressed_steps: usize,
    /// Mean per-token Shannon entropy (nats) observed inside `<think>`.
    pub mean_think_entropy: f32,
    /// Raw (unbiased) `max_logit - logits[close_tok]` at the token where
    /// thinking closed.
    pub raw_close_gap_at_close: Option<f32>,
    /// Minimum raw `max_logit - logits[close_tok]` seen during the soft-ramp
    /// window.
    pub min_ramp_close_gap: Option<f32>,
    /// Bias applied on the exact step where closing occurred (`0.0` if natural
    /// or hard-forced).
    pub bias_at_close: f32,
    /// Per-step raw entropy samples inside `<think>` (for offline analysis).
    pub entropy_trace: Vec<f32>,
    /// Per-step raw `max_logit - logits[close_tok]` inside `<think>`.
    pub close_gap_trace: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    BeforeThink,
    InThink,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingTrigger {
    None,
    Repetition { start_step: usize, grace_end: usize },
    Entropy { start_step: usize, grace_end: usize },
}

/// Generation-time thinking budget controller implementing [`LogitProcessor`].
#[derive(Clone, Debug)]
pub struct ThinkBudgetController {
    cfg: ThinkBudgetConfig,
    boundary_set: HashSet<i32>,
    phase: Phase,
    think_tokens: usize,
    answer_tokens: usize,
    last_think_token: Option<i32>,
    recent_tail: Vec<i32>,
    think_history: Vec<i32>,
    ngram_counts: HashMap<Vec<i32>, usize>,
    entropy_window: VecDeque<f32>,
    entropy_sum: f64,
    entropy_total_sum: f64,
    entropy_samples: usize,
    warmup_entropy_baseline: Option<f32>,
    calibrated_median_gap: Option<f32>,
    low_entropy_streak: usize,
    high_entropy_streak: usize,
    forcing_close_idx: Option<usize>,
    pending_trigger: PendingTrigger,
    last_step_bias: f32,
    last_step_forced: bool,
    last_raw_close_gap: Option<f32>,
    stats: ThinkBudgetStats,
}

impl ThinkBudgetController {
    pub fn new(cfg: ThinkBudgetConfig) -> Self {
        let phase = if cfg.starts_inside_thinking {
            Phase::InThink
        } else {
            Phase::BeforeThink
        };
        let boundary_set: HashSet<i32> = cfg.boundary_tokens.iter().copied().collect();
        let stats = ThinkBudgetStats {
            entered_thinking: cfg.starts_inside_thinking,
            ..Default::default()
        };
        Self {
            cfg,
            boundary_set,
            phase,
            think_tokens: 0,
            answer_tokens: 0,
            last_think_token: None,
            recent_tail: Vec::new(),
            think_history: Vec::new(),
            ngram_counts: HashMap::new(),
            entropy_window: VecDeque::new(),
            entropy_sum: 0.0,
            entropy_total_sum: 0.0,
            entropy_samples: 0,
            warmup_entropy_baseline: None,
            calibrated_median_gap: None,
            low_entropy_streak: 0,
            high_entropy_streak: 0,
            forcing_close_idx: None,
            pending_trigger: PendingTrigger::None,
            last_step_bias: 0.0,
            last_step_forced: false,
            last_raw_close_gap: None,
            stats,
        }
    }

    pub fn stats(&self) -> &ThinkBudgetStats {
        &self.stats
    }

    pub fn config(&self) -> &ThinkBudgetConfig {
        &self.cfg
    }

    fn close_first(&self) -> Option<usize> {
        self.cfg
            .close_tokens
            .first()
            .copied()
            .and_then(|id| usize::try_from(id).ok())
    }

    fn force_token(logits: &mut [f32], target: i32) {
        if let Ok(idx) = usize::try_from(target)
            && idx < logits.len()
        {
            logits.fill(f32::NEG_INFINITY);
            logits[idx] = 0.0;
        }
    }

    fn last_token_was_boundary(&self) -> bool {
        self.last_think_token
            .is_some_and(|tok| self.boundary_set.contains(&tok))
    }

    fn median_observed_gap(&mut self, fallback: f32) -> f32 {
        if let Some(m) = self.calibrated_median_gap {
            return m;
        }
        if self.stats.close_gap_trace.len() < 4 {
            return fallback;
        }
        let mut sorted = self.stats.close_gap_trace.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let m = sorted[sorted.len() / 2].max(1.0);
        self.calibrated_median_gap = Some(m);
        m
    }

    fn record_step_metrics(&mut self, logits: &[f32]) -> (f32, Option<f32>) {
        let h = shannon_entropy_nats(logits);
        self.entropy_total_sum += f64::from(h);
        self.entropy_samples += 1;
        self.stats.mean_think_entropy =
            (self.entropy_total_sum / self.entropy_samples as f64) as f32;
        self.stats.entropy_trace.push(h);

        let close_gap = self.close_first().and_then(|close_idx| {
            if close_idx < logits.len() {
                let max_l = max_logit(logits);
                Some(max_l - logits[close_idx])
            } else {
                None
            }
        });
        if let Some(gap) = close_gap {
            self.stats.close_gap_trace.push(gap);
        }
        self.last_raw_close_gap = close_gap;
        (h, close_gap)
    }

    fn apply_additive_bias(&mut self, logits: &mut [f32], bias: f32, raw_gap: Option<f32>) {
        let Some(close_idx) = self.close_first() else {
            return;
        };
        if close_idx >= logits.len() {
            return;
        }
        logits[close_idx] += bias;
        self.last_step_bias = bias;
        if let Some(gap) = raw_gap {
            self.stats.min_ramp_close_gap = Some(match self.stats.min_ramp_close_gap {
                Some(prev) => prev.min(gap),
                None => gap,
            });
        }
    }

    fn update_entropy_window(&mut self, h: f32, window_size: usize) -> Option<f32> {
        if window_size == 0 {
            return None;
        }
        self.entropy_window.push_back(h);
        self.entropy_sum += f64::from(h);
        if self.entropy_window.len() > window_size
            && let Some(old) = self.entropy_window.pop_front()
        {
            self.entropy_sum -= f64::from(old);
        }
        if self.entropy_window.len() == window_size {
            Some((self.entropy_sum / window_size as f64) as f32)
        } else {
            None
        }
    }

    fn finish_thinking(&mut self, reason: CloseReason) {
        self.phase = Phase::Closed;
        self.forcing_close_idx = None;
        self.stats.think_tokens = self.think_tokens;
        self.stats.close_reason = reason;
        self.stats.raw_close_gap_at_close = self.last_raw_close_gap;
        self.stats.bias_at_close = self.last_step_bias;
    }

    fn close_reason_for_commit(&self) -> CloseReason {
        match self.pending_trigger {
            PendingTrigger::Repetition { .. } => CloseReason::Repetition,
            PendingTrigger::Entropy { .. } => CloseReason::Entropy,
            PendingTrigger::None => {
                if self.last_step_forced {
                    CloseReason::HardCap
                } else if self.last_step_bias > 0.0 {
                    CloseReason::SoftRamp
                } else {
                    CloseReason::Natural
                }
            }
        }
    }
}

impl LogitProcessor for ThinkBudgetController {
    fn is_active(&self) -> bool {
        match self.phase {
            Phase::BeforeThink | Phase::InThink => true,
            Phase::Closed => self.cfg.suppress_reopen && !self.cfg.open_tokens.is_empty(),
        }
    }

    fn process(&mut self, logits: &mut [f32], _context: &[i32]) {
        self.last_step_bias = 0.0;
        self.last_step_forced = false;

        if self.phase == Phase::Closed {
            if self.cfg.suppress_reopen
                && self.cfg.open_tokens.len() == 1
                && let Ok(open_idx) = usize::try_from(self.cfg.open_tokens[0])
                && open_idx < logits.len()
            {
                logits[open_idx] = f32::NEG_INFINITY;
                self.stats.reopen_suppressed_steps += 1;
            }
            return;
        }

        if self.phase != Phase::InThink || self.cfg.close_tokens.is_empty() {
            return;
        }

        // If we are partway through emitting a multi-token close tag, finish it.
        if let Some(idx) = self.forcing_close_idx {
            if let Some(&tok) = self.cfg.close_tokens.get(idx) {
                Self::force_token(logits, tok);
                self.last_step_forced = true;
            }
            return;
        }

        let (h, raw_gap) = self.record_step_metrics(logits);

        match self.cfg.policy.clone() {
            ThinkBudgetPolicy::Unlimited => {}
            ThinkBudgetPolicy::HardCutoff { budget } => {
                if self.think_tokens >= budget {
                    self.forcing_close_idx = Some(0);
                    Self::force_token(logits, self.cfg.close_tokens[0]);
                    self.last_step_forced = true;
                }
            }
            ThinkBudgetPolicy::SoftRamp {
                budget,
                ramp_start_frac,
                max_bias,
                adaptive_scale,
                start_mult,
                end_mult,
                power,
                boundary_close,
            } => {
                if self.think_tokens >= budget {
                    self.forcing_close_idx = Some(0);
                    Self::force_token(logits, self.cfg.close_tokens[0]);
                    self.last_step_forced = true;
                    return;
                }
                let ramp_start =
                    ((budget as f32) * ramp_start_frac.clamp(0.0, 1.0)).floor() as usize;
                let ramp_start = ramp_start.min(budget);
                if self.think_tokens >= ramp_start {
                    if boundary_close
                        && !self.boundary_set.is_empty()
                        && self.last_token_was_boundary()
                        && let Some(gap) = raw_gap
                    {
                        // Nudge `close_tok` cleanly past the top candidate at a
                        // sentence boundary so the model completes its clause
                        // before closing.
                        self.apply_additive_bias(logits, gap + 4.0, raw_gap);
                        return;
                    }
                    let span = (budget - ramp_start).max(1) as f32;
                    let progress = ((self.think_tokens - ramp_start + 1) as f32 / span)
                        .clamp(0.0, 1.0)
                        .powf(power.max(0.01));
                    let bias = if adaptive_scale {
                        let med = self.median_observed_gap(max_bias);
                        let mult = start_mult + (end_mult - start_mult) * progress;
                        (med * mult).max(0.0)
                    } else {
                        max_bias * progress
                    };
                    self.apply_additive_bias(logits, bias, raw_gap);
                }
            }
            ThinkBudgetPolicy::DynamicRumination {
                min_think_tokens,
                max_budget,
                ngram_len: _,
                ngram_max_occurrences: _,
                entropy_window,
                low_entropy_threshold,
                high_entropy_threshold,
                low_entropy_ratio,
                high_entropy_ratio,
                entropy_patience,
                grace_tokens,
                boundary_grace,
            } => {
                // Hard safety ceiling always takes precedence.
                if let Some(cap) = max_budget
                    && self.think_tokens >= cap
                {
                    self.forcing_close_idx = Some(0);
                    Self::force_token(logits, self.cfg.close_tokens[0]);
                    self.last_step_forced = true;
                    return;
                }

                // Capture baseline mean entropy once warmup completes.
                if self.warmup_entropy_baseline.is_none()
                    && self.think_tokens >= min_think_tokens
                    && self.entropy_samples > 0
                {
                    self.warmup_entropy_baseline = Some(self.stats.mean_think_entropy.max(0.05));
                }

                // Update rolling entropy trigger if not already winding down.
                if self.pending_trigger == PendingTrigger::None
                    && let Some(mean_h) = self.update_entropy_window(h, entropy_window)
                    && self.think_tokens >= min_think_tokens
                {
                    let patience = entropy_patience.max(1);
                    let base = self.warmup_entropy_baseline.unwrap_or(0.3);
                    let low_hit = low_entropy_threshold.is_some_and(|lo| mean_h < lo)
                        || low_entropy_ratio.is_some_and(|r| mean_h < base * r);
                    // Floor the baseline at 0.30 nats for high-entropy spikes so
                    // very confident early reasoning (e.g. H=0.14) does not treat
                    // normal mid-thought entropy (~0.35) as flailing.
                    let high_base = base.max(0.30);
                    let high_hit = high_entropy_threshold.is_some_and(|hi| mean_h > hi)
                        || high_entropy_ratio.is_some_and(|r| mean_h > high_base * r);

                    if low_hit {
                        self.low_entropy_streak += 1;
                    } else {
                        self.low_entropy_streak = 0;
                    }
                    if high_hit {
                        self.high_entropy_streak += 1;
                    } else {
                        self.high_entropy_streak = 0;
                    }

                    if self.low_entropy_streak >= patience || self.high_entropy_streak >= patience {
                        self.pending_trigger = PendingTrigger::Entropy {
                            start_step: self.think_tokens,
                            grace_end: self.think_tokens.saturating_add(grace_tokens),
                        };
                        self.stats.trigger_step = Some(self.think_tokens);
                    }
                }

                match self.pending_trigger {
                    PendingTrigger::None => {}
                    PendingTrigger::Repetition {
                        start_step,
                        grace_end,
                    }
                    | PendingTrigger::Entropy {
                        start_step,
                        grace_end,
                    } => {
                        if self.think_tokens >= grace_end {
                            self.forcing_close_idx = Some(0);
                            Self::force_token(logits, self.cfg.close_tokens[0]);
                            self.last_step_forced = true;
                        } else if boundary_grace
                            && !self.boundary_set.is_empty()
                            && self.last_token_was_boundary()
                            && let Some(gap) = raw_gap
                        {
                            self.apply_additive_bias(logits, gap + 4.0, raw_gap);
                        } else {
                            let span = (grace_end - start_step).max(1) as f32;
                            let progress = ((self.think_tokens - start_step + 1) as f32 / span)
                                .clamp(0.0, 1.0);
                            let med = self.median_observed_gap(25.0);
                            let bias = med * (0.75 + 0.40 * progress);
                            self.apply_additive_bias(logits, bias, raw_gap);
                        }
                    }
                }
            }
        }
    }

    fn observe_token(&mut self, token: i32) {
        let max_tag = self
            .cfg
            .open_tokens
            .len()
            .max(self.cfg.close_tokens.len())
            .max(1);
        self.recent_tail.push(token);
        if self.recent_tail.len() > max_tag {
            let drain = self.recent_tail.len() - max_tag;
            self.recent_tail.drain(..drain);
        }

        match self.phase {
            Phase::BeforeThink => {
                if !self.cfg.open_tokens.is_empty()
                    && self.recent_tail.ends_with(&self.cfg.open_tokens)
                {
                    self.phase = Phase::InThink;
                    self.stats.entered_thinking = true;
                    self.think_tokens = 0;
                    self.last_think_token = None;
                    self.think_history.clear();
                    self.ngram_counts.clear();
                    self.entropy_window.clear();
                    self.entropy_sum = 0.0;
                    self.warmup_entropy_baseline = None;
                    self.calibrated_median_gap = None;
                    self.low_entropy_streak = 0;
                    self.high_entropy_streak = 0;
                    self.pending_trigger = PendingTrigger::None;
                } else {
                    self.answer_tokens += 1;
                    self.stats.answer_tokens = self.answer_tokens;
                }
            }
            Phase::InThink => {
                if let Some(idx) = self.forcing_close_idx {
                    let next_idx = idx + 1;
                    if next_idx >= self.cfg.close_tokens.len() {
                        let reason = self.close_reason_for_commit();
                        self.finish_thinking(reason);
                    } else {
                        self.forcing_close_idx = Some(next_idx);
                    }
                    return;
                }

                if !self.cfg.close_tokens.is_empty()
                    && self.recent_tail.ends_with(&self.cfg.close_tokens)
                {
                    // Multi-token close sequences emitted naturally already
                    // counted their prefix tokens; remove those from think_tokens.
                    let prefix_len = self.cfg.close_tokens.len().saturating_sub(1);
                    self.think_tokens = self.think_tokens.saturating_sub(prefix_len);
                    let reason = self.close_reason_for_commit();
                    self.finish_thinking(reason);
                    return;
                }

                // If soft-ramp nudged the first token of a multi-token close
                // tag, force the remaining tokens so the tag completes cleanly.
                if self.last_step_bias > 0.0
                    && self.cfg.close_tokens.len() > 1
                    && token == self.cfg.close_tokens[0]
                {
                    self.forcing_close_idx = Some(1);
                    return;
                }

                self.think_tokens += 1;
                self.last_think_token = Some(token);
                self.stats.think_tokens = self.think_tokens;
                self.think_history.push(token);

                // Check n-gram self-repetition for DynamicRumination.
                if let ThinkBudgetPolicy::DynamicRumination {
                    min_think_tokens,
                    ngram_len,
                    ngram_max_occurrences,
                    grace_tokens,
                    ..
                } = self.cfg.policy
                    && self.pending_trigger == PendingTrigger::None
                    && ngram_len > 0
                    && ngram_max_occurrences > 1
                    && self.think_history.len() >= ngram_len
                {
                    let start = self.think_history.len() - ngram_len;
                    let key = self.think_history[start..].to_vec();
                    let count = self.ngram_counts.entry(key).or_insert(0);
                    *count += 1;
                    if self.think_tokens >= min_think_tokens && *count >= ngram_max_occurrences {
                        self.pending_trigger = PendingTrigger::Repetition {
                            start_step: self.think_tokens,
                            grace_end: self.think_tokens.saturating_add(grace_tokens),
                        };
                        self.stats.trigger_step = Some(self.think_tokens);
                    }
                }
            }
            Phase::Closed => {
                self.answer_tokens += 1;
                self.stats.answer_tokens = self.answer_tokens;
            }
        }
    }

    fn reset(&mut self) {
        self.phase = if self.cfg.starts_inside_thinking {
            Phase::InThink
        } else {
            Phase::BeforeThink
        };
        self.think_tokens = 0;
        self.answer_tokens = 0;
        self.last_think_token = None;
        self.recent_tail.clear();
        self.think_history.clear();
        self.ngram_counts.clear();
        self.entropy_window.clear();
        self.entropy_sum = 0.0;
        self.entropy_total_sum = 0.0;
        self.entropy_samples = 0;
        self.warmup_entropy_baseline = None;
        self.calibrated_median_gap = None;
        self.low_entropy_streak = 0;
        self.high_entropy_streak = 0;
        self.forcing_close_idx = None;
        self.pending_trigger = PendingTrigger::None;
        self.last_step_bias = 0.0;
        self.last_step_forced = false;
        self.last_raw_close_gap = None;
        self.stats = ThinkBudgetStats {
            entered_thinking: self.cfg.starts_inside_thinking,
            ..ThinkBudgetStats::default()
        };
    }
}

fn max_logit(logits: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for &v in logits {
        if v > best {
            best = v;
        }
    }
    best
}

/// Shannon entropy `H(p) = -sum_i p_i ln(p_i)` in nats over the full softmax
/// distribution of `logits`, computed in a numerically stable two-pass scan.
fn shannon_entropy_nats(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    let max_v = max_logit(logits);
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut sum_w = 0.0f64;
    let mut sum_w_dx = 0.0f64;
    for &v in logits {
        let dx = v - max_v;
        if dx < -30.0 {
            continue;
        }
        let w = f64::from(fast_exp(dx));
        sum_w += w;
        sum_w_dx += w * f64::from(dx);
    }
    if sum_w <= 0.0 {
        return 0.0;
    }
    // H = ln(sum_w) - (sum_i w_i * dx_i) / sum_w
    let h = sum_w.ln() - (sum_w_dx / sum_w);
    (h.max(0.0)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::argmax;

    #[test]
    fn hard_cutoff_forces_exact_budget_from_open_prompt() {
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![10],
            close_tokens: vec![11],
            boundary_tokens: vec![],
            starts_inside_thinking: true,
            suppress_reopen: true,
            policy: ThinkBudgetPolicy::HardCutoff { budget: 3 },
        });
        let mut emitted = Vec::new();
        for step in 0..6 {
            let mut logits = vec![0.0f32; 16];
            logits[2 + (step % 5)] = 8.0;
            logits[11] = -2.0;
            ctrl.process(&mut logits, &emitted);
            let tok = argmax(&logits) as i32;
            emitted.push(tok);
            ctrl.observe_token(tok);
        }
        assert_eq!(
            emitted[3], 11,
            "close tag forced right after 3 think tokens"
        );
        assert_eq!(ctrl.stats().think_tokens, 3);
        assert_eq!(ctrl.stats().answer_tokens, 2);
        assert_eq!(ctrl.stats().close_reason, CloseReason::HardCap);
    }

    #[test]
    fn hard_cutoff_waits_for_open_token_when_not_started_inside() {
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![10],
            close_tokens: vec![11],
            boundary_tokens: vec![],
            starts_inside_thinking: false,
            suppress_reopen: true,
            policy: ThinkBudgetPolicy::HardCutoff { budget: 2 },
        });
        let mut emitted = Vec::new();
        let scripted = [10, 3, 4, 5, 6];
        for &pref in &scripted {
            let mut logits = vec![0.0f32; 16];
            logits[pref as usize] = 9.0;
            ctrl.process(&mut logits, &emitted);
            let tok = argmax(&logits) as i32;
            emitted.push(tok);
            ctrl.observe_token(tok);
        }
        assert_eq!(emitted, vec![10, 3, 4, 11, 6]);
        assert_eq!(ctrl.stats().think_tokens, 2);
        assert_eq!(ctrl.stats().answer_tokens, 1);
        assert_eq!(ctrl.stats().close_reason, CloseReason::HardCap);
    }

    #[test]
    fn adaptive_soft_ramp_calibrates_to_large_logit_gap() {
        // Simulate Qwen3-like gap of 45.0 with a dip to 36.0 at step 7.
        // Budget 8, ramp_start = 6 (0.75 * 8).
        // Median gap observed over steps 0..6 is 45.0.
        // At step 6 (progress=0.5): bias = 45.0 * (0.70 + 0.45 * 0.5) = 41.625 < 45.0 -> stays open.
        // At step 7 (gap=36.0): bias = 45.0 * 1.15 = 51.75 > 36.0 -> closes cleanly via SoftRamp!
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![10],
            close_tokens: vec![11],
            boundary_tokens: vec![],
            starts_inside_thinking: true,
            suppress_reopen: false,
            policy: ThinkBudgetPolicy::SoftRamp {
                budget: 8,
                ramp_start_frac: 0.75,
                max_bias: 12.0,
                adaptive_scale: true,
                start_mult: 0.70,
                end_mult: 1.15,
                power: 1.0,
                boundary_close: false,
            },
        });
        let mut emitted = Vec::new();
        for step in 0..9 {
            let mut logits = vec![-20.0f32; 16];
            logits[3] = 25.0;
            logits[11] = if step == 7 { -11.0 } else { -20.0 };
            ctrl.process(&mut logits, &emitted);
            let tok = argmax(&logits) as i32;
            emitted.push(tok);
            ctrl.observe_token(tok);
        }
        assert_eq!(emitted[7], 11);
        assert_eq!(ctrl.stats().think_tokens, 7);
        assert_eq!(ctrl.stats().close_reason, CloseReason::SoftRamp);
        assert!(!ctrl.is_active());
    }

    #[test]
    fn boundary_soft_ramp_waits_for_sentence_end_in_ramp_window() {
        // Token 9 is a sentence boundary (`.`). Inside [6, 8), step 6 emits token 9,
        // so step 7 closes immediately after the sentence terminator.
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![10],
            close_tokens: vec![11],
            boundary_tokens: vec![9],
            starts_inside_thinking: true,
            suppress_reopen: false,
            policy: ThinkBudgetPolicy::SoftRamp {
                budget: 8,
                ramp_start_frac: 0.75,
                max_bias: 12.0,
                adaptive_scale: true,
                start_mult: 0.50,
                end_mult: 0.90,
                power: 1.0,
                boundary_close: true,
            },
        });
        let mut emitted = Vec::new();
        for step in 0..9 {
            let mut logits = vec![-20.0f32; 16];
            logits[if step == 6 { 9 } else { 3 }] = 25.0;
            logits[11] = -20.0;
            ctrl.process(&mut logits, &emitted);
            let tok = argmax(&logits) as i32;
            emitted.push(tok);
            ctrl.observe_token(tok);
        }
        assert_eq!(emitted[6], 9, "finishes sentence with period token");
        assert_eq!(emitted[7], 11, "closes right after boundary token");
        assert_eq!(ctrl.stats().close_reason, CloseReason::SoftRamp);
    }

    #[test]
    fn dynamic_repetition_triggers_early_close_with_grace() {
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![10],
            close_tokens: vec![11],
            boundary_tokens: vec![],
            starts_inside_thinking: true,
            suppress_reopen: true,
            policy: ThinkBudgetPolicy::DynamicRumination {
                min_think_tokens: 4,
                max_budget: Some(64),
                ngram_len: 3,
                ngram_max_occurrences: 2,
                entropy_window: 0,
                low_entropy_threshold: None,
                high_entropy_threshold: None,
                low_entropy_ratio: None,
                high_entropy_ratio: None,
                entropy_patience: 1,
                grace_tokens: 2,
                boundary_grace: false,
            },
        });
        let loop_toks = [1, 2, 3, 1, 2, 3, 4, 5, 6, 7];
        let mut emitted = Vec::new();
        for &pref in &loop_toks {
            let mut logits = vec![-5.0f32; 16];
            logits[pref] = 10.0;
            logits[11] = -20.0;
            ctrl.process(&mut logits, &emitted);
            let tok = argmax(&logits) as i32;
            emitted.push(tok);
            ctrl.observe_token(tok);
        }
        assert_eq!(ctrl.stats().trigger_step, Some(6));
        assert!(
            (6..=8).contains(&ctrl.stats().think_tokens),
            "expected close within grace window [6, 8], got {}",
            ctrl.stats().think_tokens
        );
        assert_eq!(emitted[ctrl.stats().think_tokens], 11);
        assert_eq!(ctrl.stats().close_reason, CloseReason::Repetition);
    }

    #[test]
    fn suppress_reopen_blocks_second_think_tag() {
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![10],
            close_tokens: vec![11],
            boundary_tokens: vec![],
            starts_inside_thinking: true,
            suppress_reopen: true,
            policy: ThinkBudgetPolicy::HardCutoff { budget: 1 },
        });
        let mut l0 = vec![0.0; 16];
        l0[2] = 5.0;
        ctrl.process(&mut l0, &[]);
        ctrl.observe_token(argmax(&l0) as i32);

        let mut l1 = vec![0.0; 16];
        l1[2] = 5.0;
        ctrl.process(&mut l1, &[2]);
        let t1 = argmax(&l1) as i32;
        assert_eq!(t1, 11);
        ctrl.observe_token(t1);

        let mut l2 = vec![0.0; 16];
        l2[10] = 20.0;
        l2[7] = 5.0;
        ctrl.process(&mut l2, &[2, 11]);
        assert_eq!(argmax(&l2), 7);
        assert_eq!(ctrl.stats().reopen_suppressed_steps, 1);
    }

    #[test]
    fn entropy_matches_analytic_uniform_and_peaked() {
        let uniform = vec![0.0f32; 8];
        let h_uni = shannon_entropy_nats(&uniform);
        assert!((h_uni - (8.0f32).ln()).abs() < 1e-3, "h_uni={h_uni}");

        let mut peaked = vec![-40.0f32; 8];
        peaked[3] = 10.0;
        let h_peak = shannon_entropy_nats(&peaked);
        assert!(h_peak < 1e-5, "h_peak={h_peak}");
    }

    #[test]
    fn dynamic_entropy_triggers_close_and_reset_clears_state() {
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![10],
            close_tokens: vec![11],
            boundary_tokens: vec![],
            starts_inside_thinking: true,
            suppress_reopen: false,
            policy: ThinkBudgetPolicy::DynamicRumination {
                min_think_tokens: 2,
                max_budget: Some(32),
                ngram_len: 0,
                ngram_max_occurrences: 0,
                entropy_window: 2,
                low_entropy_threshold: Some(0.05),
                high_entropy_threshold: None,
                low_entropy_ratio: None,
                high_entropy_ratio: None,
                entropy_patience: 1,
                grace_tokens: 0,
                boundary_grace: false,
            },
        });
        let mut emitted = Vec::new();
        for _ in 0..5 {
            let mut logits = vec![-40.0f32; 16];
            logits[3] = 10.0;
            ctrl.process(&mut logits, &emitted);
            let tok = argmax(&logits) as i32;
            emitted.push(tok);
            ctrl.observe_token(tok);
        }
        assert_eq!(ctrl.stats().trigger_step, Some(2));
        assert_eq!(ctrl.stats().think_tokens, 2);
        assert_eq!(ctrl.stats().close_reason, CloseReason::Entropy);
        assert_eq!(emitted[2], 11);
        assert!(!ctrl.is_active());

        ctrl.reset();
        assert!(ctrl.is_active());
        assert_eq!(ctrl.stats().think_tokens, 0);
        assert_eq!(ctrl.stats().answer_tokens, 0);
        assert_eq!(ctrl.stats().close_reason, CloseReason::None);
        assert_eq!(ctrl.stats().trigger_step, None);
    }
}
