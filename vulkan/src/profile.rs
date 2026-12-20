//! GPU timestamp profiler backed by `vk::QueryPool`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use ash::vk;

use crate::context::VulkanDevice;
use crate::error::VulkanError;

const MAX_SPANS_PER_BATCH: u32 = 2048;

#[derive(Clone, Debug, Default)]
struct OpStats {
    calls: u64,
    total_ns: f64,
}

/// Collects per-op GPU execution timestamps across command buffer submissions.
pub struct GpuProfiler {
    query_pool: vk::QueryPool,
    capacity_queries: u32,
    next_query: u32,
    pending_spans: Vec<(&'static str, u32, u32)>,
    results: Vec<u64>,
    totals: BTreeMap<&'static str, OpStats>,
    enabled: bool,
}

impl GpuProfiler {
    pub fn new(dev: &VulkanDevice, enabled: bool) -> Result<Self, VulkanError> {
        if !enabled || dev.caps.timestamp_valid_bits == 0 || dev.caps.timestamp_period_ns <= 0.0 {
            return Ok(Self {
                query_pool: vk::QueryPool::null(),
                capacity_queries: 0,
                next_query: 0,
                pending_spans: Vec::new(),
                results: Vec::new(),
                totals: BTreeMap::new(),
                enabled: false,
            });
        }
        let capacity_queries = MAX_SPANS_PER_BATCH * 2;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(capacity_queries);
        let query_pool = unsafe { dev.device.create_query_pool(&info, None) }
            .map_err(|e| VulkanError::Vulkan(format!("create_query_pool: {e}")))?;

        Ok(Self {
            query_pool,
            capacity_queries,
            next_query: 0,
            pending_spans: Vec::with_capacity(MAX_SPANS_PER_BATCH as usize),
            results: Vec::with_capacity(capacity_queries as usize),
            totals: BTreeMap::new(),
            enabled: true,
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn has_spans(&self) -> bool {
        !self.totals.is_empty()
    }

    /// Resets the query pool at the start of a command buffer recording.
    pub fn begin_batch(&mut self, dev: &VulkanDevice, cb: vk::CommandBuffer) {
        if !self.enabled {
            return;
        }
        self.next_query = 0;
        self.pending_spans.clear();
        unsafe {
            dev.device
                .cmd_reset_query_pool(cb, self.query_pool, 0, self.capacity_queries);
        }
    }

    /// Writes a start timestamp and returns the span token if capacity remains.
    pub fn begin_span(&mut self, dev: &VulkanDevice, cb: vk::CommandBuffer) -> Option<u32> {
        if !self.enabled || self.next_query + 2 > self.capacity_queries {
            return None;
        }
        let q = self.next_query;
        self.next_query += 2;
        unsafe {
            dev.device.cmd_write_timestamp(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                self.query_pool,
                q,
            );
        }
        Some(q)
    }

    /// Writes the end timestamp for a span started by [`Self::begin_span`].
    pub fn end_span(
        &mut self,
        dev: &VulkanDevice,
        cb: vk::CommandBuffer,
        label: &'static str,
        start_q: Option<u32>,
    ) {
        let Some(start) = start_q else {
            return;
        };
        let end = start + 1;
        unsafe {
            dev.device.cmd_write_timestamp(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                self.query_pool,
                end,
            );
        }
        self.pending_spans.push((label, start, end));
    }

    /// Reads completed timestamps after `wait_for_fences` and accumulates totals.
    pub fn collect(&mut self, dev: &VulkanDevice) -> Result<(), VulkanError> {
        if !self.enabled || self.pending_spans.is_empty() {
            return Ok(());
        }
        let count = self.next_query as usize;
        self.results.resize(count, 0);
        unsafe {
            dev.device.get_query_pool_results(
                self.query_pool,
                0,
                &mut self.results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| VulkanError::Vulkan(format!("get_query_pool_results: {e}")))?;

        let period = f64::from(dev.caps.timestamp_period_ns);
        let mask = if dev.caps.timestamp_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << dev.caps.timestamp_valid_bits) - 1
        };

        for (label, s_idx, e_idx) in self.pending_spans.drain(..) {
            let t0 = self.results[s_idx as usize] & mask;
            let t1 = self.results[e_idx as usize] & mask;
            let ticks = t1.wrapping_sub(t0) & mask;
            let ns = (ticks as f64) * period;
            let entry = self.totals.entry(label).or_default();
            entry.calls += 1;
            entry.total_ns += ns;
        }
        Ok(())
    }

    pub fn clear_totals(&mut self) {
        self.totals.clear();
    }

    /// Formats a human-readable summary sorted by descending total GPU time into `out`,
    /// reusing its existing buffer capacity.
    pub fn write_report(&self, out: &mut String) {
        out.clear();
        if !self.enabled || self.totals.is_empty() {
            out.push_str("Vulkan GPU profile: no recorded spans");
            return;
        }
        let total_ns: f64 = self.totals.values().map(|s| s.total_ns).sum();
        let mut rows: Vec<(&'static str, &OpStats)> =
            self.totals.iter().map(|(&k, v)| (k, v)).collect();
        rows.sort_by(|a, b| b.1.total_ns.total_cmp(&a.1.total_ns));

        out.reserve(128 + rows.len() * 72);
        out.push_str("Vulkan GPU Profile (device timestamps):\n");
        let _ = writeln!(
            out,
            "  {:<28} {:>8} {:>12} {:>10} {:>7}",
            "op", "calls", "total (ms)", "avg (us)", "share"
        );
        for (label, stats) in rows {
            let total_ms = stats.total_ns / 1e6;
            let avg_us = (stats.total_ns / stats.calls as f64) / 1e3;
            let share = if total_ns > 0.0 {
                (stats.total_ns / total_ns) * 100.0
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "  {:<28} {:>8} {:>12.3} {:>10.2} {:>6.1}%",
                label, stats.calls, total_ms, avg_us, share
            );
        }
        let _ = write!(out, "  total GPU kernel time: {:.3} ms", total_ns / 1e6);
    }

    /// Formats a human-readable summary sorted by descending total GPU time.
    pub fn report(&self) -> String {
        if !self.enabled || self.totals.is_empty() {
            return String::from("Vulkan GPU profile: no recorded spans");
        }
        let mut out = String::new();
        self.write_report(&mut out);
        out
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        if self.query_pool != vk::QueryPool::null() {
            unsafe { dev.device.destroy_query_pool(self.query_pool, None) };
            self.query_pool = vk::QueryPool::null();
        }
    }
}
