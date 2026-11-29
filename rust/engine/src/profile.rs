//! Opt-in phase timing for one decode token.
//!
//! `MANTLE_PROFILE=1` turns on `Instant` scopes around the phases of the
//! per-token forward pass; nothing is timed otherwise, and the guards are a
//! single branch when disabled. Totals accumulate in atomics so the counters
//! survive the rayon pool inside the matvecs; the forward pass itself is
//! single-threaded, so the numbers are additive.
//!
//! Read-only with respect to every value the forward pass computes: a guard
//! cannot change a numeric result, the same contract as the hidden taps.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// One slot per phase. Keep `NAMES` in the same order.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Phase {
    Token = 0,
    Embed,
    Layers,
    AttnNorm,
    Attention,
    PostAttnResidual,
    FfnNorm,
    Ffn,
    PostFfnResidual,
    QkvProj,
    QkNormRope,
    KvStore,
    AttnHeads,
    OProj,
    GateUp,
    FfnAct,
    Down,
    OutputNorm,
    LmHead,
    LogitsClone,
    /// Marker, not a duration: how often the split attention path ran.
    AttnSplit,
    /// Marker, not a duration: how often attention fell back to one thread.
    AttnSerial,
    /// Marker: matvecs dispatched on their own.
    Matvec,
    /// Marker: matvecs issued through a fused group dispatch.
    MatvecGroup,
}

const PHASES: usize = 24;

const NAMES: [&str; PHASES] = [
    "token (whole step)",
    "  embed",
    "  layers",
    "    attn norm",
    "    attention block",
    "    post-attn residual",
    "    ffn norm",
    "    ffn block",
    "    post-ffn residual",
    "      q|k|v matvecs",
    "      q/k norm + rope",
    "      kv store",
    "      attn heads",
    "      o_proj matvec",
    "      gate|up matvecs",
    "      silu + mul",
    "      down matvec",
    "  output norm",
    "  lm_head matvec",
    "  logits clone",
    "    attn split (count)",
    "    attn serial (count)",
    "    matvec calls (count)",
    "    matvec groups (count)",
];

static ENABLED: OnceLock<bool> = OnceLock::new();
static NANOS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static CALLS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];

/// Whether timing is on for this process.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var("MANTLE_PROFILE").is_ok_and(|value| value != "0" && !value.is_empty())
    })
}

/// A running phase. Does nothing and costs one branch when timing is off.
pub struct Guard(usize, Instant);

impl Drop for Guard {
    fn drop(&mut self) {
        NANOS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CALLS[self.0].fetch_add(1, Ordering::Relaxed);
    }
}

/// Count a phase without timing it, for paths whose frequency matters more
/// than their duration.
#[inline]
pub fn mark(phase: Phase) {
    if enabled() {
        CALLS[phase as usize].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn scope(phase: Phase) -> Option<Guard> {
    enabled().then(|| Guard(phase as usize, Instant::now()))
}

/// Zero every counter, so a run can measure only the tokens it cares about.
pub fn reset() {
    for i in 0..PHASES {
        NANOS[i].store(0, Ordering::Relaxed);
        CALLS[i].store(0, Ordering::Relaxed);
    }
}

/// Print the accumulated table, per token where a token count is given.
pub fn dump(tokens: u64) {
    if !enabled() {
        println!("profile off: set MANTLE_PROFILE=1");
        return;
    }
    let token_nanos = NANOS[Phase::Token as usize].load(Ordering::Relaxed) as f64;
    println!(
        "{:<24} {:>10} {:>10} {:>9} {:>8}",
        "phase", "total ms", "per token", "calls/tok", "of step"
    );
    for (i, name) in NAMES.iter().enumerate() {
        let nanos = NANOS[i].load(Ordering::Relaxed) as f64;
        let calls = CALLS[i].load(Ordering::Relaxed) as f64;
        if nanos == 0.0 && calls == 0.0 {
            continue;
        }
        println!(
            "{:<24} {:>10.2} {:>10.3} {:>9.1} {:>7.1}%",
            name,
            nanos / 1e6,
            nanos / 1e6 / tokens as f64,
            calls / tokens as f64,
            100.0 * nanos / token_nanos,
        );
    }
}
