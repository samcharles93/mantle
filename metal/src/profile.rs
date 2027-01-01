//! Lightweight per-kernel timing collector for Metal command buffers.

use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, Default)]
struct Bucket {
    calls: u64,
    total_ns: u64,
}

/// Accumulates host-observed or GPU-observed dispatch timings grouped by kernel name.
#[derive(Debug, Default)]
pub struct MetalProfiler {
    enabled: bool,
    buckets: BTreeMap<String, Bucket>,
    pending: Vec<(String, u64)>,
}

impl MetalProfiler {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            buckets: BTreeMap::new(),
            pending: Vec::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn reset(&mut self) {
        self.buckets.clear();
        self.pending.clear();
    }

    pub fn record(&mut self, label: &str, elapsed_ns: u64) {
        if !self.enabled {
            return;
        }
        let entry = self.buckets.entry(label.to_string()).or_default();
        entry.calls += 1;
        entry.total_ns += elapsed_ns;
    }

    pub fn record_dispatch(&mut self, label: &str) {
        if !self.enabled {
            return;
        }
        self.pending.push((label.to_string(), 0));
    }

    pub fn flush_batch(&mut self, total_ns: u64) {
        if !self.enabled || self.pending.is_empty() {
            return;
        }
        let count = self.pending.len() as u64;
        let per_call = total_ns / count.max(1);
        for (label, _) in self.pending.drain(..) {
            let entry = self.buckets.entry(label).or_default();
            entry.calls += 1;
            entry.total_ns += per_call;
        }
    }

    pub fn report(&self) -> String {
        if !self.enabled || self.buckets.is_empty() {
            return String::new();
        }
        let mut rows: Vec<(&str, Bucket)> =
            self.buckets.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        rows.sort_by(|a, b| b.1.total_ns.cmp(&a.1.total_ns).then_with(|| a.0.cmp(b.0)));

        let total_ns: u64 = rows.iter().map(|(_, b)| b.total_ns).sum();
        let mut out = String::new();
        let _ = writeln!(
            out,
            "metal profile: {:.3} ms total across {} kernels",
            total_ns as f64 / 1e6,
            rows.len()
        );
        for (name, b) in rows {
            let ms = b.total_ns as f64 / 1e6;
            let pct = if total_ns > 0 {
                (b.total_ns as f64 * 100.0) / total_ns as f64
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "  {name:32} {:>8.3} ms ({:>5.1}%)  x{}",
                ms, pct, b.calls
            );
        }
        out
    }
}
