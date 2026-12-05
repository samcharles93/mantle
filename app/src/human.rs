//! Number formatting for humans.
//!
//! Sizes, durations and rates come from `human-repr` with the `iec` feature,
//! so every command prints them the same way (`906.4MiB`, `1.5s`, `5:57.2`).

use std::time::Duration;

use human_repr::{HumanCount, HumanDuration};

/// A byte count: `906.4MiB`, `18.8GiB`.
pub fn bytes(count: u64) -> String {
    count.human_count_bytes().to_string()
}

/// A token count: exact below ten thousand, abbreviated above it.
///
/// Not `human_count_bare`: with `iec` it prints `1664` as `1.6Ki`.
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

/// A rate: `61.7 tok/s`. Zero is spelled out; `human-repr` would print
/// `0tok/d`.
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

/// Two decimals below 10, one below 1000, none above.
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
