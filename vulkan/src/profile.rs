//! GPU timestamp profiler backed by `vk::QueryPool`.

use std::collections::BTreeMap;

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
            pending_spans: Vec::with_capacity(256),
            totals: BTreeMap::new(),
            enabled: true,
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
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
        let mut results = vec![0u64; count];
        unsafe {
            dev.device.get_query_pool_results(
                self.query_pool,
                0,
                &mut results,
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
            let t0 = results[s_idx as usize] & mask;
            let t1 = results[e_idx as usize] & mask;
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

    /// Formats a human-readable summary sorted by descending total GPU time.
    pub fn report(&self) -> String {
        if self.totals.is_empty() {
            return "Vulkan GPU profile: no recorded spans".to_string();
        }
        let total_ns: f64 = self.totals.values().map(|s| s.total_ns).sum();
        let mut rows: Vec<(&'static str, &OpStats)> =
            self.totals.iter().map(|(&k, v)| (k, v)).collect();
        rows.sort_by(|a, b| b.1.total_ns.total_cmp(&a.1.total_ns));

        let mut out = String::from("Vulkan GPU Profile (device timestamps):\n");
        out.push_str(&format!(
            "  {:<28} {:>8} {:>12} {:>10} {:>7}\n",
            "op", "calls", "total (ms)", "avg (us)", "share"
        ));
        for (label, stats) in rows {
            let total_ms = stats.total_ns / 1e6;
            let avg_us = (stats.total_ns / stats.calls as f64) / 1e3;
            let share = if total_ns > 0.0 {
                (stats.total_ns / total_ns) * 100.0
            } else {
                0.0
            };
            out.push_str(&format!(
                "  {:<28} {:>8} {:>12.3} {:>10.2} {:>6.1}%\n",
                label, stats.calls, total_ms, avg_us, share
            ));
        }
        out.push_str(&format!(
            "  total GPU kernel time: {:.3} ms",
            total_ns / 1e6
        ));
        out
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        if self.query_pool != vk::QueryPool::null() {
            unsafe { dev.device.destroy_query_pool(self.query_pool, None) };
            self.query_pool = vk::QueryPool::null();
        }
    }
}
