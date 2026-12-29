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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

static PROGRAMMATIC: AtomicBool = AtomicBool::new(false);
static ENABLED: OnceLock<bool> = OnceLock::new();
static NANOS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static CALLS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];

/// Turns on phase timing for this process (equivalent to `MANTLE_PROFILE=1`).
pub fn enable() {
    PROGRAMMATIC.store(true, Ordering::Relaxed);
}

/// Sets the programmatic phase-timing override. `MANTLE_PROFILE=1` still keeps
/// timing enabled regardless of this flag.
pub fn set_enabled(on: bool) {
    PROGRAMMATIC.store(on, Ordering::Relaxed);
}

/// Whether timing is on for this process.
pub fn enabled() -> bool {
    PROGRAMMATIC.load(Ordering::Relaxed)
        || *ENABLED.get_or_init(|| {
            std::env::var("MANTLE_PROFILE").is_ok_and(|value| value != "0" && !value.is_empty())
        })
}

/// Whether any main CPU phase counter has recorded time or calls since the last reset.
pub fn has_phase_samples() -> bool {
    (0..PHASES)
        .any(|i| NANOS[i].load(Ordering::Relaxed) != 0 || CALLS[i].load(Ordering::Relaxed) != 0)
}

/// Whether any phase or host-MoE counter has recorded time or calls since the last reset.
pub fn has_samples() -> bool {
    has_phase_samples() || host_moe::has_samples()
}

/// A running phase. Does nothing and costs one branch when timing is off.
///
/// Bound to one profiler's arrays rather than to a module, so the engine phases
/// and the host-MoE phases share the accounting without sharing a phase space.
pub struct Guard(&'static [AtomicU64], &'static [AtomicU64], usize, Instant);

impl Guard {
    pub fn new(nanos: &'static [AtomicU64], calls: &'static [AtomicU64], phase: usize) -> Self {
        Self(nanos, calls, phase, Instant::now())
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.0[self.2].fetch_add(self.3.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.1[self.2].fetch_add(1, Ordering::Relaxed);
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
    enabled().then(|| Guard::new(&NANOS, &CALLS, phase as usize))
}

/// Zero every counter in both the main phase table and the host-MoE breakdown,
/// so a run or chat turn measures only its own work.
pub fn reset() {
    for i in 0..PHASES {
        NANOS[i].store(0, Ordering::Relaxed);
        CALLS[i].store(0, Ordering::Relaxed);
    }
    host_moe::reset();
}

/// Print the accumulated table, per token where a token count is given.
pub fn dump(tokens: u64) {
    if !enabled() && !host_moe::enabled() {
        println!("profile off: set MANTLE_PROFILE=1");
        return;
    }
    let has_phases = has_phase_samples();
    let has_host = host_moe::has_samples();
    if has_phases || (!has_host && enabled()) {
        let token_nanos = NANOS[Phase::Token as usize].load(Ordering::Relaxed) as f64;
        let denom_tokens = tokens.max(1) as f64;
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
            let pct = if token_nanos > 0.0 {
                100.0 * nanos / token_nanos
            } else {
                0.0
            };
            println!(
                "{:<24} {:>10.2} {:>10.3} {:>9.1} {:>7.1}%",
                name,
                nanos / 1e6,
                nanos / 1e6 / denom_tokens,
                calls / denom_tokens,
                pct,
            );
        }
    }
    if has_host {
        host_moe::dump();
    }
}

/// Opt-in host-routed MoE per-layer phase timing (`MANTLE_HOST_MOE_PROFILE=1`).
///
/// Kept independent of `MANTLE_PROFILE` so CUDA graph segment replay stays on
/// and no device stream syncs are injected into the decode loop.
pub mod host_moe {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    #[derive(Clone, Copy, Debug)]
    #[repr(usize)]
    pub enum Phase {
        D2hEnqueue = 0,
        D2hWait,
        HostTotal,
        OutZero,
        CpuShared,
        Router,
        GateUpPrep,
        GateUpMatvec,
        Activate,
        DownPrep,
        DownMatvec,
        FusedDispatch,
        Reduce,
        H2dEnqueue,
    }

    const PHASES: usize = 14;

    const NAMES: [&str; PHASES] = [
        "d2h enqueue + shared",
        "d2h wait (gpu gap + copy)",
        "host critical path",
        "  out zero",
        "  shared expert (cpu)",
        "  router (cpu)",
        "  gate/up prep",
        "  gate/up matvec",
        "  activate",
        "  down prep",
        "  down matvec",
        "  fused dispatch",
        "  weighted reduce",
        "  h2d enqueue",
    ];

    pub(super) static PROGRAMMATIC: AtomicBool = AtomicBool::new(false);
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static NANOS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
    static CALLS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];

    /// Turns on host-MoE per-layer timing for this process (equivalent to
    /// `MANTLE_HOST_MOE_PROFILE=1`).
    pub fn enable() {
        if !PROGRAMMATIC.swap(true, Ordering::Relaxed) {
            mantle_kernels::parallel::set_batch_worker_timing(true);
        }
    }

    #[inline]
    pub fn enabled() -> bool {
        PROGRAMMATIC.load(Ordering::Relaxed)
            || *ENABLED.get_or_init(|| {
                let on = std::env::var("MANTLE_HOST_MOE_PROFILE")
                    .is_ok_and(|value| value != "0" && !value.is_empty());
                if on {
                    mantle_kernels::parallel::set_batch_worker_timing(true);
                }
                on
            })
    }

    /// Whether any host-MoE counter has recorded time or calls since the last reset.
    pub fn has_samples() -> bool {
        (0..PHASES)
            .any(|i| NANOS[i].load(Ordering::Relaxed) != 0 || CALLS[i].load(Ordering::Relaxed) != 0)
    }

    #[inline]
    pub fn scope(phase: Phase) -> Option<super::Guard> {
        enabled().then(|| super::Guard::new(&NANOS, &CALLS, phase as usize))
    }

    pub fn reset() {
        for i in 0..PHASES {
            NANOS[i].store(0, Ordering::Relaxed);
            CALLS[i].store(0, Ordering::Relaxed);
        }
        let _ = mantle_kernels::parallel::take_batch_worker_nanos();
    }

    pub fn dump() {
        if !enabled() {
            return;
        }
        let host_calls = CALLS[Phase::HostTotal as usize].load(Ordering::Relaxed);
        let base_calls = if host_calls > 0 {
            host_calls
        } else {
            let out_zero = CALLS[Phase::OutZero as usize].load(Ordering::Relaxed);
            if out_zero > 0 {
                out_zero
            } else {
                (0..PHASES)
                    .map(|i| CALLS[i].load(Ordering::Relaxed))
                    .max()
                    .unwrap_or(0)
            }
        };
        if base_calls == 0 {
            return;
        }
        let host_nanos = NANOS[Phase::HostTotal as usize]
            .load(Ordering::Relaxed)
            .max(1) as f64;
        println!();
        println!(
            "Host MoE per-layer breakdown ({base_calls} calls):\n{:<26} {:>9} {:>9} {:>8}",
            "phase", "total ms", "mean us", "% host"
        );
        for (i, name) in NAMES.iter().enumerate() {
            let nanos = NANOS[i].load(Ordering::Relaxed);
            let calls = CALLS[i].load(Ordering::Relaxed);
            if nanos == 0 && calls == 0 {
                continue;
            }
            let mean_us = (nanos as f64 / 1e3) / (calls.max(1) as f64);
            let pct = 100.0 * (nanos as f64) / host_nanos;
            println!(
                "{:<26} {:>9.2} {:>9.1} {:>7.1}%",
                name,
                nanos as f64 / 1e6,
                mean_us,
                pct
            );
        }
        let (worker_nanos, threads) = mantle_kernels::parallel::take_batch_worker_nanos();
        if worker_nanos > 0 {
            let per_thread_ns = worker_nanos as f64 / (threads as f64);
            let mean_us = (per_thread_ns / 1e3) / (base_calls as f64);
            println!(
                "{:<26} {:>9.2} {:>9.1} {:>7.1}%  ({threads} threads)",
                "  worker kernel mean/thr",
                per_thread_ns / 1e6,
                mean_us,
                100.0 * per_thread_ns / host_nanos
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enable_has_samples_and_reset_track_phase_and_host_moe_counters() {
        let prev_main = PROGRAMMATIC.load(Ordering::Relaxed);
        let prev_host = host_moe::PROGRAMMATIC.load(Ordering::Relaxed);

        reset();
        assert!(!has_samples());
        assert!(!has_phase_samples());
        assert!(!host_moe::has_samples());

        enable();
        assert!(enabled());

        {
            let _guard = scope(Phase::Token).expect("scope enabled after enable()");
            mark(Phase::Matvec);
        }
        assert!(has_phase_samples());
        assert!(has_samples());
        assert!(!host_moe::has_samples());

        reset();
        assert!(!has_phase_samples());
        assert!(!has_samples());

        host_moe::enable();
        assert!(host_moe::enabled());
        {
            let _guard = host_moe::scope(host_moe::Phase::Router)
                .expect("host_moe scope enabled after host_moe::enable()");
        }
        assert!(!has_phase_samples());
        assert!(host_moe::has_samples());
        assert!(has_samples());

        // Top-level reset clears both main phases and host_moe counters.
        reset();
        assert!(!host_moe::has_samples());
        assert!(!has_samples());

        PROGRAMMATIC.store(prev_main, Ordering::Relaxed);
        host_moe::PROGRAMMATIC.store(prev_host, Ordering::Relaxed);
    }
}
