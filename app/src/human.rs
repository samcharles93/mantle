//! One place that formats numbers for a human.
//!
//! Byte counts, durations, rates and large counts all come from `human-repr` with
//! the `iec` feature, so a size reads `906.4MiB` whether it appears in `inspect`,
//! `list-models`, a pack progress line or a memory report, and a duration reads
//! `1.5s` or `5:57.2` in every command.

use std::time::Duration;

use human_repr::{HumanCount, HumanDuration};

/// A byte count: `906.4MiB`, `18.8GiB`.
pub fn bytes(count: u64) -> String {
    count.human_count_bytes().to_string()
}

/// A token count: exact below ten thousand, abbreviated above it.
///
/// `human_count_bare` is not used here because the crate is built with `iec` for
/// byte units, which makes it render `1664` as `1.6Ki` — a binary prefix on a
/// count of tokens reads as a mistake.
pub fn count(count: usize) -> String {
    match count {
        n if n < 10_000 => n.to_string(),
        n => format!("{:.1}k", n as f64 / 1000.0),
    }
}

/// A duration from seconds: `102ms`, `1.5s`, `5:57.2`.
pub fn duration(seconds: f64) -> String {
    Duration::from_secs_f64(seconds.max(0.0))
        .human_duration()
        .to_string()
}

/// A rate in the canonical form used by every command: `61.7 tok/s`.
///
/// `human-repr` renders zero as `0tok/d`, which is not a rate anything here
/// produces, so zero is spelled out.
pub fn rate(per_second: f64) -> String {
    match per_second > 0.0 {
        true => format!("{} tok/s", trim(per_second)),
        false => "0 tok/s".to_string(),
    }
}

/// A rate without the unit, for a column that carries its own header.
pub fn rate_bare(per_second: f64) -> String {
    match per_second > 0.0 {
        true => trim(per_second),
        false => "0".to_string(),
    }
}

/// `61.7` from `61.70`; two significant decimals until the value is large.
fn trim(value: f64) -> String {
    match value {
        v if v < 10.0 => format!("{v:.2}"),
        v if v < 1000.0 => format!("{v:.1}"),
        v => format!("{v:.0}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_use_binary_units() {
        assert_eq!(bytes(906_420_000), "864.4MiB");
        assert_eq!(bytes(20_188_000_000), "18.8GiB");
    }

    #[test]
    fn durations_scale_with_the_value() {
        assert_eq!(duration(0.102), "102ms");
        assert_eq!(duration(1.5), "1.5s");
        assert_eq!(duration(357.2), "5:57.2");
    }

    #[test]
    fn counts_stay_exact_until_they_get_long() {
        assert_eq!(count(148), "148");
        assert_eq!(count(9216), "9216");
        assert_eq!(count(20480), "20.5k");
    }

    #[test]
    fn rates_carry_their_unit_and_zero_is_spelled_out() {
        assert_eq!(rate(61.7), "61.7 tok/s");
        assert_eq!(rate(147.61), "147.6 tok/s");
        assert_eq!(rate(0.0), "0 tok/s");
    }
}
