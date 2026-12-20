//! SpeCache-style 1-bit / 2-bit key proxy quantization, sparse exact-KV fetch,
//! and speculative host-RAM prefetch simulation.
//!
//! Full-precision (F16 / Q8 / F32) keys and values stay in host RAM
//! (`AttnCache`), while a compact 1-bit or 2-bit key proxy lives in VRAM to
//! score historical positions and select `Top-K` (+ attention sinks + recent
//! local window) rows to fetch at full precision.
//!
//! Also provides:
//! - A pure 1-bit / 2-bit quantized KV control path (no exact host fetch) to
//!   demonstrate the accuracy collapse avoided by proxy-guided exact fetch.
//! - Speculative lookahead modes (`q_{t-1}` previous-query lookahead and
//!   externally drafted `q_{t+1}` lookahead, e.g. from [`crate::lookup::LookupDrafter`])
//!   with exact prefetch hit-rate, attention-mass recall, and persistent VRAM
//!   hot-cache hit-rate accounting.
//! - Exact VRAM footprint and PCIe transfer budget calculations.

use std::collections::VecDeque;

use mantle_ops::attn::simd::{
    accumulate_scaled_f16, accumulate_scaled_f32, accumulate_scaled_q8, dot_f16, dot_f32, dot_q8,
    f16_to_f32,
};
use mantle_ops::attn::{KV_Q8_BLOCK, fast_tanh, q8_head_blocks, q8_row_scales};
use mantle_ops::softmax::softmax;
use rayon::prelude::*;

use crate::kv::{AttnCache, KvDtype, f32_to_f16_trunc};

/// Elements per proxy quantization block. Matches [`KV_Q8_BLOCK`] so every
/// standard attention `head_dim` (64, 128, 256) divides cleanly into blocks
/// without crossing KV-head boundaries.
pub const PROXY_BLOCK: usize = 32;

/// Bit width of the VRAM key proxy (and of both K and V in `PureQuant` mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyBits {
    /// 1-bit sign + per-block-32 MSE-optimal `absmean` f16 scale (`1.5 bits/elem`).
    OneBit,
    /// 2-bit asymmetric uniform 4-level + per-block-32 f16 scale and f16 zero-point
    /// (`3.0 bits/elem`).
    TwoBit,
}

impl ProxyBits {
    /// Storage bytes per `PROXY_BLOCK` (32) elements in VRAM.
    pub const fn bytes_per_block(self) -> usize {
        match self {
            // 4 bytes (32 sign bits) + 2 bytes (f16 scale) = 6 bytes / 32 elems.
            Self::OneBit => 6,
            // 8 bytes (32 * 2 bits) + 2 bytes (f16 scale) + 2 bytes (f16 zp) = 12 bytes / 32 elems.
            Self::TwoBit => 12,
        }
    }

    /// Effective bits per element including block metadata.
    pub const fn effective_bits(self) -> f64 {
        (self.bytes_per_block() * 8) as f64 / PROXY_BLOCK as f64
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::OneBit => "1-bit",
            Self::TwoBit => "2-bit",
        }
    }
}

/// Execution mode for SpeCache attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecacheMode {
    /// Full dense attention over the exact `AttnCache` (reference baseline).
    Dense,
    /// Dense attention over pure quantized K and V (no exact host fetch).
    PureQuant { bits: ProxyBits },
    /// Exact scores over `AttnCache`, then sparse exact-KV attention over
    /// `Top-K + sinks + recent`.
    OracleTopK,
    /// Score all positions using the low-bit key proxy with live `q_t`, then
    /// attend over exact host KV for `Top-K + sinks + recent`.
    ProxyLive { bits: ProxyBits },
    /// Speculative `q_{t-1}` lookahead: use the previous step's proxy Top-K
    /// selection (plus sinks + current recent window). When `fetch_misses` is
    /// false, runs zero-stall strictly on the prefetched set; when true, falls
    /// back to fetching misses synchronously (matching `ProxyLive` outputs while
    /// recording prefetch hit rate).
    SpeculativePrevQuery { bits: ProxyBits, fetch_misses: bool },
    /// Speculative drafted `q_{t+1}` lookahead (from an external draft probe
    /// such as `LookupDrafter`), falling back to `q_{t-1}` when no draft was
    /// proposed for the step.
    SpeculativeDrafted { bits: ProxyBits, fetch_misses: bool },
}

impl SpecacheMode {
    /// Proxy bit width required by this mode, if any.
    pub const fn proxy_bits(self) -> Option<ProxyBits> {
        match self {
            Self::Dense | Self::OracleTopK => None,
            Self::PureQuant { bits }
            | Self::ProxyLive { bits }
            | Self::SpeculativePrevQuery { bits, .. }
            | Self::SpeculativeDrafted { bits, .. } => Some(bits),
        }
    }

    /// Whether this mode needs quantized values in addition to quantized keys.
    pub const fn needs_v_proxy(self) -> bool {
        matches!(self, Self::PureQuant { .. })
    }
}

/// Runtime parameters for a SpeCache experiment or run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecacheConfig {
    pub mode: SpecacheMode,
    /// Number of historical (middle) positions selected per KV head outside the
    /// pinned sinks and recent window.
    pub top_k: usize,
    /// Number of initial attention-sink tokens pinned in VRAM (typically 4).
    pub sinks: usize,
    /// Number of most-recent local tokens pinned in VRAM (typically 32..64).
    pub recent: usize,
    /// Apply per-channel centering and RMS scaling (calibrated once on prefill
    /// keys, 0 bytes/token overhead) before 1-bit / 2-bit key quantization.
    pub calibrate_channels: bool,
    /// Capacity multiplier for the simulated persistent VRAM LRU hot-cache
    /// (`hot_cache_slots = top_k * hot_cache_mult`, e.g. `2`). Set to 0 to
    /// disable LRU caching and count every middle row as a fresh DMA transfer.
    pub hot_cache_mult: usize,
    /// Compute exact dense softmax probabilities alongside sparse attention to
    /// report exact attention-mass recall and oracle Top-K overlap.
    pub track_exact_metrics: bool,
}

impl SpecacheConfig {
    pub fn dense() -> Self {
        Self {
            mode: SpecacheMode::Dense,
            top_k: 0,
            sinks: 4,
            recent: 32,
            calibrate_channels: true,
            hot_cache_mult: 2,
            track_exact_metrics: false,
        }
    }
}

/// Aggregated statistics across all layers and decode steps.
#[derive(Clone, Debug, Default)]
pub struct SpecacheStats {
    /// Number of `(layer, kv_head, step)` attention evaluations recorded.
    pub head_steps: u64,
    /// Sum of attention-mass recall across query heads (`[0, 1]` per head).
    pub mass_recall_sum: f64,
    /// Number of query-head evaluations contributing to `mass_recall_sum`.
    pub mass_recall_count: u64,
    /// Overlap `|S_used_mid ∩ S_oracle_mid| / |S_oracle_mid|`.
    pub oracle_overlap_sum: f64,
    pub oracle_overlap_count: u64,
    /// Prefetch hit rate `|S_live_mid ∩ S_prefetched_mid| / |S_live_mid|`
    /// (steady-state steps where a prior prefetch existed).
    pub prefetch_hits: u64,
    pub prefetch_total: u64,
    /// Same prefetch hit rate broken down when a lookup draft supplied `S_prefetch`.
    pub drafted_prefetch_hits: u64,
    pub drafted_prefetch_total: u64,
    /// Same prefetch hit rate on fallback (`q_{t-1}`) steps.
    pub fallback_prefetch_hits: u64,
    pub fallback_prefetch_total: u64,
    /// Persistent VRAM LRU hot-cache hits for actually attended middle rows.
    pub vram_cache_hits: u64,
    pub vram_cache_total: u64,
    /// Total middle rows attended (sum across all layers, kv_heads, steps).
    pub middle_rows_attended: u64,
    /// Total attended rows (sinks + middle + recent).
    pub total_rows_attended: u64,
}

impl SpecacheStats {
    pub fn mean_mass_recall(&self) -> f64 {
        if self.mass_recall_count == 0 {
            1.0
        } else {
            self.mass_recall_sum / self.mass_recall_count as f64
        }
    }

    pub fn mean_oracle_overlap(&self) -> f64 {
        if self.oracle_overlap_count == 0 {
            1.0
        } else {
            self.oracle_overlap_sum / self.oracle_overlap_count as f64
        }
    }

    pub fn prefetch_hit_rate(&self) -> f64 {
        if self.prefetch_total == 0 {
            0.0
        } else {
            self.prefetch_hits as f64 / self.prefetch_total as f64
        }
    }

    pub fn drafted_prefetch_hit_rate(&self) -> f64 {
        if self.drafted_prefetch_total == 0 {
            0.0
        } else {
            self.drafted_prefetch_hits as f64 / self.drafted_prefetch_total as f64
        }
    }

    pub fn fallback_prefetch_hit_rate(&self) -> f64 {
        if self.fallback_prefetch_total == 0 {
            0.0
        } else {
            self.fallback_prefetch_hits as f64 / self.fallback_prefetch_total as f64
        }
    }

    pub fn vram_cache_hit_rate(&self) -> f64 {
        if self.vram_cache_total == 0 {
            0.0
        } else {
            self.vram_cache_hits as f64 / self.vram_cache_total as f64
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.head_steps += other.head_steps;
        self.mass_recall_sum += other.mass_recall_sum;
        self.mass_recall_count += other.mass_recall_count;
        self.oracle_overlap_sum += other.oracle_overlap_sum;
        self.oracle_overlap_count += other.oracle_overlap_count;
        self.prefetch_hits += other.prefetch_hits;
        self.prefetch_total += other.prefetch_total;
        self.drafted_prefetch_hits += other.drafted_prefetch_hits;
        self.drafted_prefetch_total += other.drafted_prefetch_total;
        self.fallback_prefetch_hits += other.fallback_prefetch_hits;
        self.fallback_prefetch_total += other.fallback_prefetch_total;
        self.vram_cache_hits += other.vram_cache_hits;
        self.vram_cache_total += other.vram_cache_total;
        self.middle_rows_attended += other.middle_rows_attended;
        self.total_rows_attended += other.total_rows_attended;
    }
}

/// Packed low-bit storage for one tensor stream (keys or values) across positions.
#[derive(Clone, Debug)]
enum PackedProxy {
    /// 1-bit sign mask (`u32` per 32 elements) + f16 absmean scale (`u16` per block).
    OneBit { bits: Vec<u32>, scales: Vec<u16> },
    /// 2-bit asymmetric codes (`2 * u32` per 32 elements) + f16 scale + f16 zero-point.
    TwoBit {
        codes: Vec<u32>,
        scales: Vec<u16>,
        zps: Vec<u16>,
    },
}

impl PackedProxy {
    fn new(bits: ProxyBits) -> Self {
        match bits {
            ProxyBits::OneBit => Self::OneBit {
                bits: Vec::new(),
                scales: Vec::new(),
            },
            ProxyBits::TwoBit => Self::TwoBit {
                codes: Vec::new(),
                scales: Vec::new(),
                zps: Vec::new(),
            },
        }
    }

    fn ensure_len(&mut self, positions: usize, blocks_per_row: usize) {
        let total_blocks = positions * blocks_per_row;
        match self {
            Self::OneBit { bits, scales } => {
                if bits.len() < total_blocks {
                    bits.resize(total_blocks, 0);
                    scales.resize(total_blocks, 0);
                }
            }
            Self::TwoBit { codes, scales, zps } => {
                if scales.len() < total_blocks {
                    codes.resize(total_blocks * 2, 0);
                    scales.resize(total_blocks, 0);
                    zps.resize(total_blocks, 0);
                }
            }
        }
    }

    fn truncate(&mut self, positions: usize, blocks_per_row: usize) {
        let total_blocks = positions * blocks_per_row;
        match self {
            Self::OneBit { bits, scales } => {
                bits.truncate(total_blocks);
                scales.truncate(total_blocks);
            }
            Self::TwoBit { codes, scales, zps } => {
                codes.truncate(total_blocks * 2);
                scales.truncate(total_blocks);
                zps.truncate(total_blocks);
            }
        }
    }

    /// Quantize and write one full row (`kv_stride` floats) at slot `pos`.
    fn write_row(
        &mut self,
        pos: usize,
        row: &[f32],
        mean: Option<&[f32]>,
        inv_rms: Option<&[f32]>,
    ) {
        let blocks = row.len().div_ceil(PROXY_BLOCK);
        self.ensure_len(pos + 1, blocks);
        let base_blk = pos * blocks;
        let mut buf = [0.0f32; PROXY_BLOCK];

        for b in 0..blocks {
            let start = b * PROXY_BLOCK;
            let len = (row.len() - start).min(PROXY_BLOCK);
            buf.fill(0.0);
            if let (Some(m), Some(ir)) = (mean, inv_rms) {
                for i in 0..len {
                    buf[i] = (row[start + i] - m[start + i]) * ir[start + i];
                }
            } else {
                buf[..len].copy_from_slice(&row[start..start + len]);
            }

            let blk_idx = base_blk + b;
            match self {
                Self::OneBit { bits, scales } => {
                    let mut mask = 0u32;
                    let mut abs_sum = 0.0f32;
                    for (i, &val) in buf.iter().take(len).enumerate() {
                        if val >= 0.0 {
                            mask |= 1u32 << i;
                            abs_sum += val;
                        } else {
                            abs_sum -= val;
                        }
                    }
                    // MSE-optimal scale for x ≈ s * sign(x) is mean(|x|).
                    let scale = if len > 0 { abs_sum / len as f32 } else { 0.0 };
                    bits[blk_idx] = mask;
                    scales[blk_idx] = f32_to_f16_trunc(scale.clamp(0.0, 65504.0));
                }
                Self::TwoBit { codes, scales, zps } => {
                    let mut lo = f32::INFINITY;
                    let mut hi = f32::NEG_INFINITY;
                    for &val in buf.iter().take(len) {
                        if val < lo {
                            lo = val;
                        }
                        if val > hi {
                            hi = val;
                        }
                    }
                    if !lo.is_finite() || !hi.is_finite() {
                        lo = 0.0;
                        hi = 0.0;
                    }
                    let range = hi - lo;
                    let zp_h = f32_to_f16_trunc(lo.clamp(-65504.0, 65504.0));
                    let zp_f = f16_to_f32(zp_h);
                    let (scale_h, inv_scale) = if range <= 1e-12 {
                        (0u16, 0.0f32)
                    } else {
                        let sh = f32_to_f16_trunc((range / 3.0).clamp(0.0, 65504.0));
                        let sf = f16_to_f32(sh);
                        if sf == 0.0 {
                            (0u16, 0.0)
                        } else {
                            (sh, 1.0 / sf)
                        }
                    };
                    let mut w0 = 0u32;
                    let mut w1 = 0u32;
                    for (i, &val) in buf.iter().take(len).enumerate() {
                        let q = if inv_scale == 0.0 {
                            0u32
                        } else {
                            ((val - zp_f) * inv_scale).round().clamp(0.0, 3.0) as u32
                        };
                        if i < 16 {
                            w0 |= q << (i * 2);
                        } else {
                            w1 |= q << ((i - 16) * 2);
                        }
                    }
                    codes[blk_idx * 2] = w0;
                    codes[blk_idx * 2 + 1] = w1;
                    scales[blk_idx] = scale_h;
                    zps[blk_idx] = zp_h;
                }
            }
        }
    }

    /// Dot product between a (possibly channel-scaled) query head `q` and the
    /// proxy key for `(pos, kv_head)` of width `head_dim`.
    #[inline]
    fn dot_head(
        &self,
        pos: usize,
        blocks_per_row: usize,
        head_block_start: usize,
        head_blocks: usize,
        q: &[f32],
    ) -> f32 {
        let row_base = pos * blocks_per_row + head_block_start;
        let mut total = 0.0f32;
        match self {
            Self::OneBit { bits, scales } => {
                for b in 0..head_blocks {
                    let blk_idx = row_base + b;
                    let scale = f16_to_f32(scales[blk_idx]);
                    if scale == 0.0 {
                        continue;
                    }
                    let mask = bits[blk_idx];
                    let qb = &q[b * PROXY_BLOCK..];
                    let len = qb.len().min(PROXY_BLOCK);
                    let mut acc = 0.0f32;
                    for (i, &qv) in qb.iter().take(len).enumerate() {
                        if (mask >> i) & 1 != 0 {
                            acc += qv;
                        } else {
                            acc -= qv;
                        }
                    }
                    total += acc * scale;
                }
            }
            Self::TwoBit { codes, scales, zps } => {
                for b in 0..head_blocks {
                    let blk_idx = row_base + b;
                    let scale = f16_to_f32(scales[blk_idx]);
                    let zp = f16_to_f32(zps[blk_idx]);
                    let w0 = codes[blk_idx * 2];
                    let w1 = codes[blk_idx * 2 + 1];
                    let qb = &q[b * PROXY_BLOCK..];
                    let len = qb.len().min(PROXY_BLOCK);
                    let mut q_sum = 0.0f32;
                    let mut q_dot = 0.0f32;
                    for (i, &qv) in qb.iter().take(len).enumerate() {
                        let code = if i < 16 {
                            (w0 >> (i * 2)) & 3
                        } else {
                            (w1 >> ((i - 16) * 2)) & 3
                        };
                        q_sum += qv;
                        q_dot += qv * (code as f32);
                    }
                    total += zp * q_sum + scale * q_dot;
                }
            }
        }
        total
    }

    /// Accumulate `prob * dequant(proxy[pos, kv_head])` into `out` (used by
    /// `PureQuant` discrimination control).
    #[inline]
    fn accumulate_head(
        &self,
        pos: usize,
        blocks_per_row: usize,
        head_block_start: usize,
        head_blocks: usize,
        prob: f32,
        out: &mut [f32],
    ) {
        let row_base = pos * blocks_per_row + head_block_start;
        match self {
            Self::OneBit { bits, scales } => {
                for b in 0..head_blocks {
                    let blk_idx = row_base + b;
                    let ps = prob * f16_to_f32(scales[blk_idx]);
                    if ps == 0.0 {
                        continue;
                    }
                    let mask = bits[blk_idx];
                    let dst = &mut out[b * PROXY_BLOCK..];
                    let len = dst.len().min(PROXY_BLOCK);
                    for (i, slot) in dst.iter_mut().take(len).enumerate() {
                        if (mask >> i) & 1 != 0 {
                            *slot += ps;
                        } else {
                            *slot -= ps;
                        }
                    }
                }
            }
            Self::TwoBit { codes, scales, zps } => {
                for b in 0..head_blocks {
                    let blk_idx = row_base + b;
                    let p_scale = prob * f16_to_f32(scales[blk_idx]);
                    let p_zp = prob * f16_to_f32(zps[blk_idx]);
                    let w0 = codes[blk_idx * 2];
                    let w1 = codes[blk_idx * 2 + 1];
                    let dst = &mut out[b * PROXY_BLOCK..];
                    let len = dst.len().min(PROXY_BLOCK);
                    for (i, slot) in dst.iter_mut().take(len).enumerate() {
                        let code = if i < 16 {
                            (w0 >> (i * 2)) & 3
                        } else {
                            (w1 >> ((i - 16) * 2)) & 3
                        };
                        *slot += p_zp + p_scale * (code as f32);
                    }
                }
            }
        }
    }
}

/// Per-channel mean and RMS scale calibrated from prefill keys.
#[derive(Clone, Debug)]
struct ChannelStats {
    mean: Vec<f32>,
    rms: Vec<f32>,
    inv_rms: Vec<f32>,
}

/// Logical prefix range `< pos` whose KV rows are still resident in `cache`
/// (excluding `pos % cache_len`, which belongs to the current token).
fn prefix_range(pos: usize, cache_len: usize, use_ring: bool) -> std::ops::Range<usize> {
    let start = if use_ring {
        (pos + 1).saturating_sub(cache_len)
    } else {
        0
    };
    start..pos
}

impl ChannelStats {
    fn from_cache(
        cache: &AttnCache,
        range: std::ops::Range<usize>,
        cache_len: usize,
        use_ring: bool,
    ) -> Self {
        let stride = cache.kv_stride();
        let count = range.len();
        if count == 0 || stride == 0 {
            return Self {
                mean: vec![0.0; stride],
                rms: vec![1.0; stride],
                inv_rms: vec![1.0; stride],
            };
        }
        let mut sum = vec![0.0f64; stride];
        let mut row = vec![0.0f32; stride];
        for t in range.clone() {
            let slot = if use_ring { t % cache_len } else { t };
            read_cache_row(cache, slot, false, &mut row);
            for (s, &v) in sum.iter_mut().zip(&row) {
                *s += f64::from(v);
            }
        }
        let inv_n = 1.0 / count as f64;
        let mean: Vec<f32> = sum.iter().map(|&s| (s * inv_n) as f32).collect();

        let mut var = vec![0.0f64; stride];
        for t in range {
            let slot = if use_ring { t % cache_len } else { t };
            read_cache_row(cache, slot, false, &mut row);
            for ((v_acc, &x), &m) in var.iter_mut().zip(&row).zip(&mean) {
                let d = f64::from(x - m);
                *v_acc += d * d;
            }
        }
        let mut rms = Vec::with_capacity(stride);
        let mut inv_rms = Vec::with_capacity(stride);
        for &v_acc in &var {
            let r = (v_acc * inv_n).sqrt() as f32;
            let clamped = if r.is_finite() && r > 1e-5 { r } else { 1.0 };
            rms.push(clamped);
            inv_rms.push(1.0 / clamped);
        }
        Self { mean, rms, inv_rms }
    }
}

/// Simple bounded LRU cache of middle positions currently resident in VRAM for
/// one KV head.
#[derive(Clone, Debug, Default)]
struct LruHotCache {
    cap: usize,
    entries: VecDeque<usize>,
}

impl LruHotCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            entries: VecDeque::with_capacity(cap),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    /// Access `pos`, returning `true` on a VRAM hit and `false` on a PCIe miss.
    fn access(&mut self, pos: usize) -> bool {
        if self.cap == 0 {
            return false;
        }
        if let Some(idx) = self.entries.iter().position(|&p| p == pos) {
            self.entries.remove(idx);
            self.entries.push_back(pos);
            true
        } else {
            if self.entries.len() == self.cap {
                self.entries.pop_front();
            }
            self.entries.push_back(pos);
            false
        }
    }
}

/// Per-layer SpeCache state: proxy tensors, calibration stats, and speculative
/// prefetch buffers.
#[derive(Clone, Debug)]
struct SpecacheLayer {
    kv_heads: usize,
    kv_stride: usize,
    blocks_per_row: usize,
    /// Number of logical positions currently encoded in `k_proxy` (and `v_proxy`).
    synced_len: usize,
    /// True once ring wrapping has overwritten earlier proxy slots, so a rewind
    /// below `synced_len` cannot trust existing rows and must re-sync from cache.
    wrapped: bool,
    channel_stats: Option<ChannelStats>,
    k_proxy: Option<PackedProxy>,
    v_proxy: Option<PackedProxy>,
    /// Previous step's live proxy middle Top-K selection per KV head (`q_{t-1}`).
    prev_middle: Vec<Vec<usize>>,
    /// Drafted next-step middle Top-K selection per KV head (`q̂_{t+1}`), set
    /// during a speculative draft probe and consumed on the next real step.
    drafted_middle: Option<Vec<Vec<usize>>>,
    /// Persistent VRAM LRU hot-cache per KV head.
    hot_caches: Vec<LruHotCache>,
}

impl SpecacheLayer {
    fn new(kv_heads: usize, kv_stride: usize, cfg: SpecacheConfig) -> Self {
        let blocks_per_row = kv_stride.div_ceil(PROXY_BLOCK);
        let k_proxy = cfg.mode.proxy_bits().map(PackedProxy::new);
        let v_proxy = if cfg.mode.needs_v_proxy() {
            cfg.mode.proxy_bits().map(PackedProxy::new)
        } else {
            None
        };
        let hot_cap = cfg.top_k.saturating_mul(cfg.hot_cache_mult);
        Self {
            kv_heads,
            kv_stride,
            blocks_per_row,
            synced_len: 0,
            wrapped: false,
            channel_stats: None,
            k_proxy,
            v_proxy,
            prev_middle: vec![Vec::new(); kv_heads],
            drafted_middle: None,
            hot_caches: (0..kv_heads).map(|_| LruHotCache::new(hot_cap)).collect(),
        }
    }

    fn reset_decode_state(&mut self, keep_len: usize, cfg: SpecacheConfig) {
        if keep_len == 0 {
            self.channel_stats = None;
            self.wrapped = false;
        }
        if self.synced_len > keep_len {
            let truncate_to = if self.wrapped {
                self.wrapped = false;
                self.channel_stats = None;
                0
            } else {
                keep_len
            };
            self.synced_len = truncate_to;
            if let Some(kp) = &mut self.k_proxy {
                kp.truncate(truncate_to, self.blocks_per_row);
            }
            if let Some(vp) = &mut self.v_proxy {
                vp.truncate(truncate_to, self.blocks_per_row);
            }
        }
        for prev in &mut self.prev_middle {
            prev.clear();
        }
        self.drafted_middle = None;
        let hot_cap = cfg.top_k.saturating_mul(cfg.hot_cache_mult);
        for hc in &mut self.hot_caches {
            hc.cap = hot_cap;
            hc.clear();
        }
    }

    fn sync_up_to(
        &mut self,
        cache: &AttnCache,
        target_len: usize,
        cache_len: usize,
        use_ring: bool,
        cfg: SpecacheConfig,
    ) {
        if self.k_proxy.is_none() || self.synced_len >= target_len {
            return;
        }
        let prefix = prefix_range(target_len, cache_len, use_ring);
        if cfg.calibrate_channels && self.channel_stats.is_none() && !prefix.is_empty() {
            self.channel_stats = Some(ChannelStats::from_cache(
                cache,
                prefix.clone(),
                cache_len,
                use_ring,
            ));
        }
        let sync_start = self.synced_len.max(prefix.start);
        let mut k_row = vec![0.0f32; self.kv_stride];
        let mut v_row = if self.v_proxy.is_some() {
            vec![0.0f32; self.kv_stride]
        } else {
            Vec::new()
        };
        let (mean, inv_rms) = match &self.channel_stats {
            Some(cs) => (Some(cs.mean.as_slice()), Some(cs.inv_rms.as_slice())),
            None => (None, None),
        };
        for t in sync_start..target_len {
            let slot = if use_ring { t % cache_len } else { t };
            read_cache_row(cache, slot, false, &mut k_row);
            if let Some(kp) = &mut self.k_proxy {
                kp.write_row(slot, &k_row, mean, inv_rms);
            }
            if let Some(vp) = &mut self.v_proxy {
                read_cache_row(cache, slot, true, &mut v_row);
                vp.write_row(slot, &v_row, None, None);
            }
        }
        if use_ring {
            self.wrapped = true;
        }
        self.synced_len = target_len;
    }

    fn update_single(&mut self, pos: usize, slot: usize, use_ring: bool, k: &[f32], v: &[f32]) {
        if let Some(kp) = &mut self.k_proxy {
            let (mean, inv_rms) = match &self.channel_stats {
                Some(cs) => (Some(cs.mean.as_slice()), Some(cs.inv_rms.as_slice())),
                None => (None, None),
            };
            kp.write_row(slot, &k[..self.kv_stride], mean, inv_rms);
        }
        if let Some(vp) = &mut self.v_proxy {
            vp.write_row(slot, &v[..self.kv_stride], None, None);
        }
        if use_ring {
            self.wrapped = true;
        }
        if pos + 1 > self.synced_len {
            self.synced_len = pos + 1;
        }
    }
}

/// Model-wide SpeCache state attached to [`crate::forward::Model`].
#[derive(Clone, Debug)]
pub struct SpecacheState {
    config: SpecacheConfig,
    layers: Vec<SpecacheLayer>,
    stats: SpecacheStats,
    /// When true, the current forward step is a causal draft probe for `t+1`:
    /// it records each layer's proxy Top-K into `drafted_middle` without
    /// mutating stats, hot-caches, or `prev_middle`.
    draft_probe: bool,
}

impl SpecacheState {
    /// Allocate SpeCache state matching every layer of `layers`.
    pub fn for_layers(layers: &[(usize, usize)], config: SpecacheConfig) -> Self {
        let spec_layers = layers
            .iter()
            .map(|&(kv_heads, kv_stride)| SpecacheLayer::new(kv_heads, kv_stride, config))
            .collect();
        Self {
            config,
            layers: spec_layers,
            stats: SpecacheStats::default(),
            draft_probe: false,
        }
    }

    pub fn config(&self) -> SpecacheConfig {
        self.config
    }

    pub fn stats(&self) -> &SpecacheStats {
        &self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = SpecacheStats::default();
    }

    /// Reconfigure mode/budget while reusing the encoded prefix proxy whenever
    /// bit-width, channel calibration, and value-proxy requirements match.
    pub fn reconfigure(&mut self, keep_len: usize, next: SpecacheConfig) {
        let same_proxy = self.config.mode.proxy_bits() == next.mode.proxy_bits()
            && self.config.calibrate_channels == next.calibrate_channels
            && self.config.mode.needs_v_proxy() == next.mode.needs_v_proxy();
        self.config = next;
        self.stats = SpecacheStats::default();
        self.draft_probe = false;
        if same_proxy {
            for layer in &mut self.layers {
                layer.reset_decode_state(keep_len, next);
            }
        } else {
            for layer in &mut self.layers {
                *layer = SpecacheLayer::new(layer.kv_heads, layer.kv_stride, next);
            }
        }
    }

    /// Truncate proxies back to `keep_len` and clear speculative decode state
    /// (called after rewinding `Model` back to the end of a shared prefill).
    pub fn rewind(&mut self, keep_len: usize) {
        self.stats = SpecacheStats::default();
        self.draft_probe = false;
        for layer in &mut self.layers {
            layer.reset_decode_state(keep_len, self.config);
        }
    }

    /// Enter or exit causal draft-probe mode for `SpeculativeDrafted`.
    pub fn set_draft_probe(&mut self, active: bool) {
        self.draft_probe = active;
    }

    /// Clear any pending drafted prefetch selection (used when `LookupDrafter`
    /// proposes no draft token for the upcoming step).
    pub fn clear_drafted_prefetch(&mut self) {
        for layer in &mut self.layers {
            layer.drafted_middle = None;
        }
    }

    /// Truncate proxy length back to `keep_len` without clearing `drafted_middle`
    /// or accumulated stats (used right after finishing a 1-token draft probe).
    pub fn rewind_probe_slot(&mut self, keep_len: usize) {
        for layer in &mut self.layers {
            if layer.synced_len > keep_len {
                layer.synced_len = keep_len;
                if !layer.wrapped {
                    if let Some(kp) = &mut layer.k_proxy {
                        kp.truncate(keep_len, layer.blocks_per_row);
                    }
                    if let Some(vp) = &mut layer.v_proxy {
                        vp.truncate(keep_len, layer.blocks_per_row);
                    }
                }
            }
        }
    }

    /// Run one attention layer under the active SpeCache mode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_layer(
        &mut self,
        layer_idx: usize,
        cache: &AttnCache,
        q: &[f32],
        k_new: &[f32],
        v_new: &[f32],
        attn_out: &mut [f32],
        pos: usize,
        start: usize,
        head_dim: usize,
        n_head: usize,
        kv_heads: usize,
        scale: f32,
        softcap: f32,
    ) {
        let cfg = self.config;
        let layer = &mut self.layers[layer_idx];
        let cache_len = cache.cache_len();
        let use_ring = cache_len > 0 && cache_len < pos + 1;

        // Sync prefix positions (e.g. from batched prefill) and write current token.
        if layer.k_proxy.is_some() {
            if layer.synced_len < pos {
                layer.sync_up_to(cache, pos, cache_len, use_ring, cfg);
            }
            if cfg.calibrate_channels && layer.channel_stats.is_none() && pos > 0 {
                let prefix = prefix_range(pos, cache_len, use_ring);
                if !prefix.is_empty() {
                    layer.channel_stats =
                        Some(ChannelStats::from_cache(cache, prefix, cache_len, use_ring));
                }
            }
            let slot = if use_ring { pos % cache_len } else { pos };
            layer.update_single(pos, slot, use_ring, k_new, v_new);
        }

        let per_kv = n_head / kv_heads;
        let win_len = pos - start + 1;
        let sink_end = (start + cfg.sinks).min(pos + 1);
        let recent_start = (pos + 1).saturating_sub(cfg.recent).max(sink_end);
        let mid_start = sink_end;
        let mid_end = recent_start;
        let mid_len = mid_end - mid_start;

        // If we are in draft-probe mode, compute proxy Top-K for the drafted
        // query over the middle pool and run sparse attention using it so deeper
        // layers see realistic drafted hidden states.
        if self.draft_probe {
            let mut drafted_all = Vec::with_capacity(kv_heads);
            let k_proxy = layer.k_proxy.as_ref();
            let rms = layer.channel_stats.as_ref().map(|c| c.rms.as_slice());
            let blocks_per_row = layer.blocks_per_row;
            let head_blocks = head_dim / PROXY_BLOCK;

            let results: Vec<(Vec<usize>, Vec<f32>)> = (0..kv_heads)
                .into_par_iter()
                .map(|kv_h| {
                    let h0 = kv_h * per_kv;
                    let middle = if mid_len <= cfg.top_k {
                        (mid_start..mid_end).collect()
                    } else if let Some(kp) = k_proxy {
                        let proxy_scores = score_proxy_group(
                            kp,
                            rms,
                            q,
                            h0,
                            per_kv,
                            kv_h,
                            head_dim,
                            blocks_per_row,
                            head_blocks,
                            start,
                            pos,
                            cache_len,
                            use_ring,
                            scale,
                            softcap,
                        );
                        select_top_k_middle(
                            &proxy_scores,
                            win_len,
                            start,
                            mid_start,
                            mid_end,
                            cfg.top_k,
                        )
                    } else {
                        let exact_scores = score_exact_group(
                            cache, q, h0, per_kv, kv_h, head_dim, start, pos, cache_len, use_ring,
                            scale, softcap,
                        );
                        select_top_k_middle(
                            &exact_scores,
                            win_len,
                            start,
                            mid_start,
                            mid_end,
                            cfg.top_k,
                        )
                    };
                    let attended =
                        build_attended_positions(start, sink_end, &middle, recent_start, pos);
                    let head_out = exact_sparse_attention_group(
                        cache, &attended, q, h0, per_kv, kv_h, head_dim, cache_len, use_ring,
                        scale, softcap,
                    );
                    (middle, head_out)
                })
                .collect();

            for (kv_h, (mid, head_out)) in results.into_iter().enumerate() {
                drafted_all.push(mid);
                let out_base = kv_h * per_kv * head_dim;
                attn_out[out_base..out_base + per_kv * head_dim].copy_from_slice(&head_out);
            }
            layer.drafted_middle = Some(drafted_all);
            return;
        }

        let k_proxy = layer.k_proxy.as_ref();
        let v_proxy = layer.v_proxy.as_ref();
        let rms = layer.channel_stats.as_ref().map(|c| c.rms.as_slice());
        let blocks_per_row = layer.blocks_per_row;
        let head_blocks = head_dim / PROXY_BLOCK;
        let drafted_layer = layer.drafted_middle.take();
        let prev_layer = &layer.prev_middle;

        // Per-KV-head parallel execution (deterministic: each KV head owns its
        // disjoint output slice and local stats, merged in ascending kv_h order).
        struct KvHeadOutput {
            out: Vec<f32>,
            live_middle: Vec<usize>,
            used_middle: Vec<usize>,
            stats: SpecacheStats,
        }

        let head_results: Vec<KvHeadOutput> = (0..kv_heads)
            .into_par_iter()
            .map(|kv_h| {
                let h0 = kv_h * per_kv;
                let mut local_stats = SpecacheStats {
                    head_steps: 1,
                    ..SpecacheStats::default()
                };

                // PureQuant discrimination control: dense attention over low-bit K & V.
                if let SpecacheMode::PureQuant { .. } = cfg.mode {
                    let kp = k_proxy.expect("PureQuant requires k_proxy");
                    let vp = v_proxy.expect("PureQuant requires v_proxy");
                    let out = pure_quant_attention_group(
                        kp,
                        vp,
                        rms,
                        q,
                        h0,
                        per_kv,
                        kv_h,
                        head_dim,
                        blocks_per_row,
                        head_blocks,
                        start,
                        pos,
                        cache_len,
                        use_ring,
                        scale,
                        softcap,
                    );
                    local_stats.total_rows_attended = win_len as u64;
                    return KvHeadOutput {
                        out,
                        live_middle: Vec::new(),
                        used_middle: Vec::new(),
                        stats: local_stats,
                    };
                }

                // Dense baseline: exact attention over the full window.
                if matches!(cfg.mode, SpecacheMode::Dense) {
                    let all: Vec<usize> = (start..=pos).collect();
                    let out = exact_sparse_attention_group(
                        cache, &all, q, h0, per_kv, kv_h, head_dim, cache_len, use_ring, scale,
                        softcap,
                    );
                    local_stats.total_rows_attended = win_len as u64;
                    local_stats.mass_recall_sum = per_kv as f64;
                    local_stats.mass_recall_count = per_kv as u64;
                    return KvHeadOutput {
                        out,
                        live_middle: Vec::new(),
                        used_middle: Vec::new(),
                        stats: local_stats,
                    };
                }

                // Exact dense softmax probabilities (computed for OracleTopK or when
                // tracking exact attention-mass recall / oracle overlap).
                let need_exact =
                    matches!(cfg.mode, SpecacheMode::OracleTopK) || cfg.track_exact_metrics;
                let exact_probs = if need_exact {
                    Some(score_exact_group(
                        cache, q, h0, per_kv, kv_h, head_dim, start, pos, cache_len, use_ring,
                        scale, softcap,
                    ))
                } else {
                    None
                };

                let oracle_middle = exact_probs.as_ref().map(|ep| {
                    if mid_len <= cfg.top_k {
                        (mid_start..mid_end).collect()
                    } else {
                        select_top_k_middle(ep, win_len, start, mid_start, mid_end, cfg.top_k)
                    }
                });

                // Live proxy Top-K selection for this step.
                let live_middle = if matches!(cfg.mode, SpecacheMode::OracleTopK) {
                    oracle_middle.clone().unwrap_or_default()
                } else if mid_len <= cfg.top_k {
                    (mid_start..mid_end).collect()
                } else {
                    let kp = k_proxy.expect("proxy mode requires k_proxy");
                    let proxy_probs = score_proxy_group(
                        kp,
                        rms,
                        q,
                        h0,
                        per_kv,
                        kv_h,
                        head_dim,
                        blocks_per_row,
                        head_blocks,
                        start,
                        pos,
                        cache_len,
                        use_ring,
                        scale,
                        softcap,
                    );
                    select_top_k_middle(&proxy_probs, win_len, start, mid_start, mid_end, cfg.top_k)
                };

                // Determine which middle positions are actually attended.
                let (used_middle, prefetched_src, used_draft) = match cfg.mode {
                    SpecacheMode::OracleTopK | SpecacheMode::ProxyLive { .. } => {
                        (live_middle.clone(), None, false)
                    }
                    SpecacheMode::SpeculativePrevQuery { fetch_misses, .. } => {
                        let prev = &prev_layer[kv_h];
                        if prev.is_empty() || mid_len <= cfg.top_k {
                            (live_middle.clone(), None, false)
                        } else {
                            let filtered = filter_to_middle(prev, mid_start, mid_end);
                            let used = if fetch_misses {
                                live_middle.clone()
                            } else {
                                filtered.clone()
                            };
                            (used, Some(filtered), false)
                        }
                    }
                    SpecacheMode::SpeculativeDrafted { fetch_misses, .. } => {
                        let (candidate, is_draft) = match drafted_layer.as_ref() {
                            Some(drafts) if !drafts[kv_h].is_empty() => (&drafts[kv_h], true),
                            _ => (&prev_layer[kv_h], false),
                        };
                        if candidate.is_empty() || mid_len <= cfg.top_k {
                            (live_middle.clone(), None, false)
                        } else {
                            let filtered = filter_to_middle(candidate, mid_start, mid_end);
                            let used = if fetch_misses {
                                live_middle.clone()
                            } else {
                                filtered.clone()
                            };
                            (used, Some(filtered), is_draft)
                        }
                    }
                    SpecacheMode::Dense | SpecacheMode::PureQuant { .. } => unreachable!(),
                };

                // Prefetch hit rate against live Top-K.
                if let Some(prefetched) = prefetched_src.as_ref()
                    && !live_middle.is_empty()
                {
                    let hits = count_sorted_intersection(&live_middle, prefetched) as u64;
                    let total = live_middle.len() as u64;
                    local_stats.prefetch_hits += hits;
                    local_stats.prefetch_total += total;
                    if used_draft {
                        local_stats.drafted_prefetch_hits += hits;
                        local_stats.drafted_prefetch_total += total;
                    } else {
                        local_stats.fallback_prefetch_hits += hits;
                        local_stats.fallback_prefetch_total += total;
                    }
                }

                // Oracle overlap.
                if let Some(oracle) = oracle_middle.as_ref()
                    && !oracle.is_empty()
                {
                    let overlap = count_sorted_intersection(&used_middle, oracle) as f64
                        / oracle.len() as f64;
                    local_stats.oracle_overlap_sum += overlap;
                    local_stats.oracle_overlap_count += 1;
                }

                let attended =
                    build_attended_positions(start, sink_end, &used_middle, recent_start, pos);
                local_stats.middle_rows_attended = used_middle.len() as u64;
                local_stats.total_rows_attended = attended.len() as u64;

                // Exact attention-mass recall across all query heads in this GQA group.
                if let Some(ep) = exact_probs.as_ref() {
                    for head_probs in ep.chunks_exact(win_len) {
                        let mut mass = 0.0f64;
                        for &t in &attended {
                            mass += f64::from(head_probs[t - start]);
                        }
                        local_stats.mass_recall_sum += mass;
                        local_stats.mass_recall_count += 1;
                    }
                }

                let out = exact_sparse_attention_group(
                    cache, &attended, q, h0, per_kv, kv_h, head_dim, cache_len, use_ring, scale,
                    softcap,
                );

                KvHeadOutput {
                    out,
                    live_middle,
                    used_middle,
                    stats: local_stats,
                }
            })
            .collect();

        // Write outputs, update LRU hot-caches and previous-query prefetch state,
        // and merge stats deterministically.
        for (kv_h, res) in head_results.into_iter().enumerate() {
            let out_base = kv_h * per_kv * head_dim;
            attn_out[out_base..out_base + per_kv * head_dim].copy_from_slice(&res.out);
            self.stats.merge(&res.stats);

            if !res.used_middle.is_empty() {
                let hc = &mut layer.hot_caches[kv_h];
                let mut hits = 0u64;
                for &p in &res.used_middle {
                    if hc.access(p) {
                        hits += 1;
                    }
                }
                self.stats.vram_cache_hits += hits;
                self.stats.vram_cache_total += res.used_middle.len() as u64;
            }
            layer.prev_middle[kv_h] = res.live_middle;
        }
    }
}

/// Hardware VRAM and PCIe transfer budget summary for a concrete model and GPU.
#[derive(Clone, Copy, Debug)]
pub struct HardwareBudget {
    /// Bytes per token across all layers for dense full KV (K + V) in `host_dtype`.
    pub dense_kv_bytes_per_tok: usize,
    /// Bytes per token across all layers for the SpeCache key proxy in VRAM.
    pub proxy_bytes_per_tok: usize,
    /// Full dense KV cache size at `seq_len` (MiB).
    pub dense_kv_mib: f64,
    /// Total SpeCache VRAM footprint at `seq_len` (proxy + calibration + sinks +
    /// recent + hot-cache staging) (MiB).
    pub specache_vram_mib: f64,
    /// Compression ratio `dense_kv_mib / specache_vram_mib` at `seq_len`.
    pub vram_compression: f64,
    /// Maximum context length fitting in `kv_vram_budget_mib` under dense KV.
    pub dense_max_ctx: usize,
    /// Maximum context length fitting in `kv_vram_budget_mib` under SpeCache.
    pub specache_max_ctx: usize,
    /// Raw PCIe H2D transfer per decode token if all `top_k` rows were fetched (MB).
    pub raw_dma_mb_per_tok: f64,
    /// Effective PCIe H2D transfer per decode token after VRAM hot-cache hits (MB).
    pub effective_dma_mb_per_tok: f64,
    /// Effective PCIe H2D time per token at `pcie_gbps` (ms).
    pub effective_dma_ms: f64,
    /// Synchronous stall time per token if misses are fetched on demand using
    /// `prefetch_hit_rate` (ms).
    pub sync_miss_stall_ms: f64,
}

/// Compute exact VRAM footprint and PCIe transfer budgets for a model configuration.
#[allow(clippy::too_many_arguments)]
pub fn compute_hardware_budget(
    num_layers: usize,
    kv_heads: usize,
    head_dim: usize,
    host_dtype: KvDtype,
    proxy_bits: ProxyBits,
    seq_len: usize,
    top_k: usize,
    sinks: usize,
    recent: usize,
    hot_cache_mult: usize,
    kv_vram_budget_mib: f64,
    pcie_gbps: f64,
    hot_cache_hit_rate: f64,
    prefetch_hit_rate: f64,
) -> HardwareBudget {
    let kv_stride = kv_heads * head_dim;
    let one_tensor_row_bytes = match host_dtype {
        KvDtype::F32 => kv_stride * 4,
        KvDtype::F16 => kv_stride * 2,
        KvDtype::Q8 => kv_stride + q8_row_scales(kv_stride) * 4,
    };
    let dense_kv_bytes_per_tok = num_layers * 2 * one_tensor_row_bytes;
    let proxy_blocks = kv_stride.div_ceil(PROXY_BLOCK);
    let proxy_bytes_per_tok = num_layers * proxy_blocks * proxy_bits.bytes_per_block();

    // Fixed per-model VRAM structures: channel calibration stats (mu + rms in f32)
    // + pinned sinks + pinned recent window + VRAM hot-cache staging slots.
    let calib_bytes = num_layers * 2 * kv_stride * 4;
    let pinned_tokens = sinks + recent + top_k.saturating_mul(hot_cache_mult.max(1));
    let fixed_vram_bytes = calib_bytes + pinned_tokens * dense_kv_bytes_per_tok;

    let dense_total_bytes = seq_len * dense_kv_bytes_per_tok;
    let specache_total_bytes = fixed_vram_bytes + seq_len * proxy_bytes_per_tok;

    let mib = 1024.0 * 1024.0;
    let dense_kv_mib = dense_total_bytes as f64 / mib;
    let specache_vram_mib = specache_total_bytes as f64 / mib;
    let vram_compression = if specache_vram_mib > 0.0 {
        dense_kv_mib / specache_vram_mib
    } else {
        0.0
    };

    let budget_bytes = (kv_vram_budget_mib * mib).max(0.0);
    let dense_max_ctx = if dense_kv_bytes_per_tok > 0 {
        (budget_bytes / dense_kv_bytes_per_tok as f64) as usize
    } else {
        0
    };
    let specache_max_ctx = if proxy_bytes_per_tok > 0 && budget_bytes > fixed_vram_bytes as f64 {
        ((budget_bytes - fixed_vram_bytes as f64) / proxy_bytes_per_tok as f64) as usize
    } else {
        0
    };

    let raw_dma_bytes = (top_k * dense_kv_bytes_per_tok) as f64;
    let effective_dma_bytes = raw_dma_bytes * (1.0 - hot_cache_hit_rate.clamp(0.0, 1.0));
    let sync_miss_bytes = raw_dma_bytes * (1.0 - prefetch_hit_rate.clamp(0.0, 1.0));
    let bytes_per_ms = (pcie_gbps * 1e9) / 1000.0;

    HardwareBudget {
        dense_kv_bytes_per_tok,
        proxy_bytes_per_tok,
        dense_kv_mib,
        specache_vram_mib,
        vram_compression,
        dense_max_ctx,
        specache_max_ctx,
        raw_dma_mb_per_tok: raw_dma_bytes / 1e6,
        effective_dma_mb_per_tok: effective_dma_bytes / 1e6,
        effective_dma_ms: if bytes_per_ms > 0.0 {
            effective_dma_bytes / bytes_per_ms
        } else {
            0.0
        },
        sync_miss_stall_ms: if bytes_per_ms > 0.0 {
            sync_miss_bytes / bytes_per_ms
        } else {
            0.0
        },
    }
}

// ---------------------------------------------------------------------------
// Internal scoring & attention helpers
// ---------------------------------------------------------------------------

fn read_cache_row(cache: &AttnCache, cache_pos: usize, is_v: bool, out: &mut [f32]) {
    let stride = cache.kv_stride();
    let off = cache_pos * stride;
    let q8 = if is_v { cache.v_q8() } else { cache.k_q8() };
    let f16 = if is_v { cache.v_f16() } else { cache.k_f16() };
    let f32_buf = if is_v { cache.v_f32() } else { cache.k_f32() };
    if let Some((q8_vals, scales)) = q8 {
        let blocks = q8_row_scales(stride);
        let slot = cache_pos * blocks;
        for b in 0..blocks {
            let s = scales[slot + b];
            let lo = b * KV_Q8_BLOCK;
            let hi = (lo + KV_Q8_BLOCK).min(stride);
            for i in lo..hi {
                out[i] = f32::from(q8_vals[off + i]) * s;
            }
        }
    } else if let Some(h16) = f16 {
        for (dst, &h) in out.iter_mut().zip(&h16[off..off + stride]) {
            *dst = f16_to_f32(h);
        }
    } else if let Some(vals) = f32_buf {
        out.copy_from_slice(&vals[off..off + stride]);
    }
}

#[inline]
fn dot_exact_kv(
    cache: &AttnCache,
    cache_pos: usize,
    kv_head: usize,
    head_dim: usize,
    qh: &[f32],
) -> f32 {
    let stride = cache.kv_stride();
    let base = cache_pos * stride + kv_head * head_dim;
    if let Some((kq8, k_scales)) = cache.k_q8() {
        let blocks = q8_row_scales(stride);
        let slot = cache_pos * blocks;
        let mut sum = 0.0f32;
        for blk in q8_head_blocks(kv_head, head_dim) {
            sum += dot_q8(
                &qh[blk.lo..blk.hi],
                &kq8[base + blk.lo..base + blk.hi],
                k_scales[slot + blk.block],
            );
        }
        sum
    } else if let Some(k16) = cache.k_f16() {
        dot_f16(qh, &k16[base..base + head_dim])
    } else if let Some(k32) = cache.k_f32() {
        dot_f32(qh, &k32[base..base + head_dim])
    } else {
        0.0
    }
}

#[inline]
fn accumulate_exact_v(
    cache: &AttnCache,
    cache_pos: usize,
    kv_head: usize,
    head_dim: usize,
    prob: f32,
    out: &mut [f32],
) {
    let stride = cache.kv_stride();
    let base = cache_pos * stride + kv_head * head_dim;
    if let Some((vq8, v_scales)) = cache.v_q8() {
        let blocks = q8_row_scales(stride);
        let slot = cache_pos * blocks;
        for blk in q8_head_blocks(kv_head, head_dim) {
            accumulate_scaled_q8(
                &mut out[blk.lo..blk.hi],
                prob,
                v_scales[slot + blk.block],
                &vq8[base + blk.lo..base + blk.hi],
            );
        }
    } else if let Some(v16) = cache.v_f16() {
        accumulate_scaled_f16(out, prob, &v16[base..base + head_dim]);
    } else if let Some(v32) = cache.v_f32() {
        accumulate_scaled_f32(out, prob, &v32[base..base + head_dim]);
    }
}

/// Exact softmax attention probabilities `[per_kv, win_len]` over `start..=pos`.
#[allow(clippy::too_many_arguments)]
fn score_exact_group(
    cache: &AttnCache,
    q: &[f32],
    h0: usize,
    per_kv: usize,
    kv_head: usize,
    head_dim: usize,
    start: usize,
    pos: usize,
    cache_len: usize,
    use_ring: bool,
    scale: f32,
    softcap: f32,
) -> Vec<f32> {
    let win_len = pos - start + 1;
    let mut probs = vec![0.0f32; per_kv * win_len];
    for g in 0..per_kv {
        let qh = &q[(h0 + g) * head_dim..(h0 + g + 1) * head_dim];
        let row = &mut probs[g * win_len..(g + 1) * win_len];
        for (idx, t) in (start..=pos).enumerate() {
            let cp = if use_ring { t % cache_len } else { t };
            let mut s = dot_exact_kv(cache, cp, kv_head, head_dim, qh) * scale;
            if softcap > 0.0 {
                s = fast_tanh(s / softcap) * softcap;
            }
            row[idx] = s;
        }
        softmax(row);
    }
    probs
}

/// Proxy softmax attention probabilities `[per_kv, win_len]` over `start..=pos`.
#[allow(clippy::too_many_arguments)]
fn score_proxy_group(
    k_proxy: &PackedProxy,
    rms: Option<&[f32]>,
    q: &[f32],
    h0: usize,
    per_kv: usize,
    kv_head: usize,
    head_dim: usize,
    blocks_per_row: usize,
    head_blocks: usize,
    start: usize,
    pos: usize,
    cache_len: usize,
    use_ring: bool,
    scale: f32,
    softcap: f32,
) -> Vec<f32> {
    let win_len = pos - start + 1;
    let head_block_start = kv_head * head_blocks;
    let mut probs = vec![0.0f32; per_kv * win_len];
    let mut q_scaled = vec![0.0f32; head_dim];
    let rms_head = rms.map(|r| &r[kv_head * head_dim..(kv_head + 1) * head_dim]);

    for g in 0..per_kv {
        let qh = &q[(h0 + g) * head_dim..(h0 + g + 1) * head_dim];
        let q_eff: &[f32] = if let Some(rh) = rms_head {
            for ((dst, &qv), &rv) in q_scaled.iter_mut().zip(qh).zip(rh) {
                *dst = qv * rv;
            }
            &q_scaled
        } else {
            qh
        };
        let row = &mut probs[g * win_len..(g + 1) * win_len];
        for (idx, t) in (start..=pos).enumerate() {
            let cp = if use_ring { t % cache_len } else { t };
            let mut s =
                k_proxy.dot_head(cp, blocks_per_row, head_block_start, head_blocks, q_eff) * scale;
            if softcap > 0.0 {
                s = fast_tanh(s / softcap) * softcap;
            }
            row[idx] = s;
        }
        softmax(row);
    }
    probs
}

/// Select the Top-K middle positions in `mid_start..mid_end` maximizing total
/// GQA attention probability mass across the `per_kv` query heads. Returned
/// positions are sorted ascending for cache locality and deterministic order.
fn select_top_k_middle(
    group_probs: &[f32],
    win_len: usize,
    start: usize,
    mid_start: usize,
    mid_end: usize,
    top_k: usize,
) -> Vec<usize> {
    let mid_len = mid_end.saturating_sub(mid_start);
    if mid_len == 0 || top_k == 0 {
        return Vec::new();
    }
    if mid_len <= top_k {
        return (mid_start..mid_end).collect();
    }
    let off = mid_start - start;
    let mut agg = vec![0.0f32; mid_len];
    for head_probs in group_probs.chunks_exact(win_len) {
        let slice = &head_probs[off..off + mid_len];
        for (dst, &p) in agg.iter_mut().zip(slice) {
            *dst += p;
        }
    }
    let mut scored: Vec<(f32, usize)> = agg
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, mid_start + i))
        .collect();
    let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    scored.select_nth_unstable_by(top_k - 1, cmp);
    let mut picked: Vec<usize> = scored[..top_k].iter().map(|&(_, pos)| pos).collect();
    picked.sort_unstable();
    picked
}

fn build_attended_positions(
    start: usize,
    sink_end: usize,
    middle: &[usize],
    recent_start: usize,
    pos: usize,
) -> Vec<usize> {
    let mut out = Vec::with_capacity((sink_end - start) + middle.len() + (pos + 1 - recent_start));
    out.extend(start..sink_end);
    out.extend_from_slice(middle);
    out.extend(recent_start..=pos);
    out
}

fn filter_to_middle(sorted_positions: &[usize], mid_start: usize, mid_end: usize) -> Vec<usize> {
    sorted_positions
        .iter()
        .copied()
        .filter(|&p| p >= mid_start && p < mid_end)
        .collect()
}

fn count_sorted_intersection(a: &[usize], b: &[usize]) -> usize {
    let (mut i, mut j, mut hits) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                hits += 1;
                i += 1;
                j += 1;
            }
        }
    }
    hits
}

/// Exact attention over a sparse ascending list of positions `attended`,
/// reading full-precision K and V rows from `cache`.
#[allow(clippy::too_many_arguments)]
fn exact_sparse_attention_group(
    cache: &AttnCache,
    attended: &[usize],
    q: &[f32],
    h0: usize,
    per_kv: usize,
    kv_head: usize,
    head_dim: usize,
    cache_len: usize,
    use_ring: bool,
    scale: f32,
    softcap: f32,
) -> Vec<f32> {
    let sel_len = attended.len();
    let mut out = vec![0.0f32; per_kv * head_dim];
    let mut scores = vec![0.0f32; sel_len];
    for g in 0..per_kv {
        let qh = &q[(h0 + g) * head_dim..(h0 + g + 1) * head_dim];
        for (idx, &t) in attended.iter().enumerate() {
            let cp = if use_ring { t % cache_len } else { t };
            let mut s = dot_exact_kv(cache, cp, kv_head, head_dim, qh) * scale;
            if softcap > 0.0 {
                s = fast_tanh(s / softcap) * softcap;
            }
            scores[idx] = s;
        }
        softmax(&mut scores);
        let head_out = &mut out[g * head_dim..(g + 1) * head_dim];
        for (&prob, &t) in scores.iter().zip(attended) {
            let cp = if use_ring { t % cache_len } else { t };
            accumulate_exact_v(cache, cp, kv_head, head_dim, prob, head_out);
        }
    }
    out
}

/// Dense attention using ONLY the low-bit quantized K and V proxies (no exact
/// host KV fetch). Discrimination control for SpeCache.
#[allow(clippy::too_many_arguments)]
fn pure_quant_attention_group(
    k_proxy: &PackedProxy,
    v_proxy: &PackedProxy,
    rms: Option<&[f32]>,
    q: &[f32],
    h0: usize,
    per_kv: usize,
    kv_head: usize,
    head_dim: usize,
    blocks_per_row: usize,
    head_blocks: usize,
    start: usize,
    pos: usize,
    cache_len: usize,
    use_ring: bool,
    scale: f32,
    softcap: f32,
) -> Vec<f32> {
    let win_len = pos - start + 1;
    let head_block_start = kv_head * head_blocks;
    let probs = score_proxy_group(
        k_proxy,
        rms,
        q,
        h0,
        per_kv,
        kv_head,
        head_dim,
        blocks_per_row,
        head_blocks,
        start,
        pos,
        cache_len,
        use_ring,
        scale,
        softcap,
    );
    let mut out = vec![0.0f32; per_kv * head_dim];
    for g in 0..per_kv {
        let row = &probs[g * win_len..(g + 1) * win_len];
        let head_out = &mut out[g * head_dim..(g + 1) * head_dim];
        for (idx, t) in (start..=pos).enumerate() {
            let cp = if use_ring { t % cache_len } else { t };
            v_proxy.accumulate_head(
                cp,
                blocks_per_row,
                head_block_start,
                head_blocks,
                row[idx],
                head_out,
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_ops::attn::{AttnContext, run_attn_heads};

    fn make_synthetic_kv(
        positions: usize,
        kv_heads: usize,
        head_dim: usize,
        dtype: KvDtype,
    ) -> AttnCache {
        let stride = kv_heads * head_dim;
        let mut cache = AttnCache::new(dtype, stride, positions + 8);
        cache.ensure_pos(positions - 1);
        for p in 0..positions {
            let mut k = vec![0.0f32; stride];
            let mut v = vec![0.0f32; stride];
            for i in 0..stride {
                let phase = (p * 17 + i * 31) as f32 * 0.13;
                // Add realistic channel-scale variation (outlier channels) and
                // needle spikes on positions 12 and 47.
                let ch_scale = if i % 16 == 0 { 6.0 } else { 0.8 };
                let ch_bias = if i % 8 == 1 { 2.5 } else { 0.0 };
                let needle = if p == 12 || p == 47 { 2.5 } else { 1.0 };
                k[i] = ch_bias + ch_scale * needle * phase.sin();
                v[i] = ((p * 23 + i * 11) as f32 * 0.19).cos() * 1.5;
            }
            cache.store(p, &k, &v);
        }
        cache
    }

    const RING_KV_HEADS: usize = 1;
    const RING_HEAD_DIM: usize = 32;
    const RING_N_HEAD: usize = 1;

    fn ring_cache_at(window: usize, pos: usize, needle: Option<usize>) -> AttnCache {
        let stride = RING_KV_HEADS * RING_HEAD_DIM;
        let mut cache = AttnCache::new(KvDtype::F32, stride, window);
        cache.ensure_pos(window - 1);
        for p in 0..=pos {
            let mut k = vec![0.0f32; stride];
            for (i, value) in k.iter_mut().enumerate() {
                *value = (((p * 7 + i * 3) % 17) as f32 - 8.0) * 0.01;
            }
            if needle == Some(p) {
                for (i, value) in k.iter_mut().enumerate() {
                    *value = 1.0 + i as f32 * 0.01;
                }
            }
            let v: Vec<f32> = (0..stride).map(|i| p as f32 + i as f32 * 0.001).collect();
            cache.store(p % window, &k, &v);
        }
        cache
    }

    fn ring_cfg(mode: SpecacheMode, calibrate_channels: bool, top_k: usize) -> SpecacheConfig {
        SpecacheConfig {
            mode,
            top_k,
            sinks: 2,
            recent: 4,
            calibrate_channels,
            hot_cache_mult: 1,
            track_exact_metrics: false,
        }
    }

    fn run_ring_layer(
        cfg: SpecacheConfig,
        cache: &AttnCache,
        q: &[f32],
        pos: usize,
        window: usize,
    ) -> (Vec<f32>, SpecacheState) {
        let stride = RING_KV_HEADS * RING_HEAD_DIM;
        let k_last = vec![0.25f32; stride];
        let v_last = vec![0.5f32; stride];
        let mut out = vec![0.0f32; RING_N_HEAD * RING_HEAD_DIM];
        let mut state = SpecacheState::for_layers(&[(RING_KV_HEADS, stride)], cfg);
        let start = pos.saturating_sub(window - 1);
        state.run_layer(
            0,
            cache,
            q,
            &k_last,
            &v_last,
            &mut out,
            pos,
            start,
            RING_HEAD_DIM,
            RING_N_HEAD,
            RING_KV_HEADS,
            1.0 / (RING_HEAD_DIM as f32).sqrt(),
            0.0,
        );
        (out, state)
    }

    #[test]
    fn ring_cache_prefix_sync_matches_dense_attention() {
        const WINDOW: usize = 8;
        const POS: usize = 9;
        let q: Vec<f32> = (0..RING_HEAD_DIM)
            .map(|i| ((i * 5 + 1) as f32 * 0.37).sin())
            .collect();
        for calibrate in [true, false] {
            let cache = ring_cache_at(WINDOW, POS, None);
            let (want, _) = run_ring_layer(
                ring_cfg(SpecacheMode::Dense, calibrate, 4),
                &cache,
                &q,
                POS,
                WINDOW,
            );
            let (got, _) = run_ring_layer(
                ring_cfg(
                    SpecacheMode::ProxyLive {
                        bits: ProxyBits::TwoBit,
                    },
                    calibrate,
                    4,
                ),
                &cache,
                &q,
                POS,
                WINDOW,
            );
            let diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff <= 1e-5,
                "calibrate={calibrate}: ring prefix sync diverged from dense by {diff}"
            );
        }
    }

    #[test]
    fn ring_cache_prefix_sync_proxy_selection_matches_oracle_topk() {
        const WINDOW: usize = 16;
        const POS: usize = 17;
        const NEEDLE: usize = 9;
        let cache = ring_cache_at(WINDOW, POS, Some(NEEDLE));
        let q: Vec<f32> = (0..RING_HEAD_DIM).map(|i| 1.0 + i as f32 * 0.01).collect();
        let (want, _) = run_ring_layer(
            ring_cfg(SpecacheMode::OracleTopK, false, 1),
            &cache,
            &q,
            POS,
            WINDOW,
        );
        let (got, state) = run_ring_layer(
            ring_cfg(
                SpecacheMode::ProxyLive {
                    bits: ProxyBits::TwoBit,
                },
                false,
                1,
            ),
            &cache,
            &q,
            POS,
            WINDOW,
        );
        assert_eq!(state.layers[0].prev_middle[0], vec![NEEDLE]);
        let diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff <= 1e-5,
            "ring proxy selection diverged from oracle by {diff}"
        );
    }

    #[test]
    fn ring_cache_incremental_decode_and_rewind_match_oracle_topk() {
        const WINDOW: usize = 16;
        const NEEDLE_WRAPPED: usize = 16; // slot 0 after wrap
        const DECOY_AFTER_WRAP: usize = 26; // overwrites slot 10
        const NEEDLE_REWIND: usize = 9; // slot 9, overwritten at pos 25
        let stride = RING_KV_HEADS * RING_HEAD_DIM;
        let scale = 1.0 / (RING_HEAD_DIM as f32).sqrt();
        let q: Vec<f32> = (0..RING_HEAD_DIM).map(|i| 1.0 + i as f32 * 0.01).collect();

        let mut cache = AttnCache::new(KvDtype::F32, stride, WINDOW);
        cache.ensure_pos(WINDOW - 1);
        let mut state = SpecacheState::for_layers(
            &[(RING_KV_HEADS, stride)],
            ring_cfg(
                SpecacheMode::ProxyLive {
                    bits: ProxyBits::TwoBit,
                },
                true,
                1,
            ),
        );
        let mut out = vec![0.0f32; RING_N_HEAD * RING_HEAD_DIM];
        let mut out_at_24 = Vec::new();

        // Step token-by-token past WINDOW and WINDOW + 1 to verify ring wrap
        // keeps logical synced_len advancing without re-sync panics.
        for p in 0..=DECOY_AFTER_WRAP {
            let mut k = vec![0.0f32; stride];
            for (i, value) in k.iter_mut().enumerate() {
                *value = (((p * 7 + i * 3) % 17) as f32 - 8.0) * 0.01;
            }
            if p == NEEDLE_WRAPPED || p == DECOY_AFTER_WRAP {
                for (i, value) in k.iter_mut().enumerate() {
                    *value = 1.0 + i as f32 * 0.01;
                }
            }
            let v: Vec<f32> = (0..stride).map(|i| p as f32 + i as f32 * 0.001).collect();
            cache.store(p % WINDOW, &k, &v);
            let start = p.saturating_sub(WINDOW - 1);
            state.run_layer(
                0,
                &cache,
                &q,
                &k,
                &v,
                &mut out,
                p,
                start,
                RING_HEAD_DIM,
                RING_N_HEAD,
                RING_KV_HEADS,
                scale,
                0.0,
            );
            if p == 24 {
                assert_eq!(state.layers[0].prev_middle[0], vec![NEEDLE_WRAPPED]);
                out_at_24 = out.clone();
            }
        }
        let cache_at_24 = ring_cache_at(WINDOW, 24, Some(NEEDLE_WRAPPED));
        let (want_24, _) = run_ring_layer(
            ring_cfg(SpecacheMode::OracleTopK, false, 1),
            &cache_at_24,
            &q,
            24,
            WINDOW,
        );
        let diff_24 = out_at_24
            .iter()
            .zip(&want_24)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_24 <= 1e-5,
            "wrapped incremental decode diverged from oracle by {diff_24}"
        );

        // Simulate restoring a checkpoint at pos 17 where slot 9 holds the real
        // needle and slot 10 is background (overwritten by DECOY_AFTER_WRAP above).
        let restored = ring_cache_at(WINDOW, 17, Some(NEEDLE_REWIND));
        state.rewind(17);
        let mut k_17 = vec![0.0f32; stride];
        let mut v_17 = vec![0.0f32; stride];
        read_cache_row(&restored, 17 % WINDOW, false, &mut k_17);
        read_cache_row(&restored, 17 % WINDOW, true, &mut v_17);
        state.run_layer(
            0,
            &restored,
            &q,
            &k_17,
            &v_17,
            &mut out,
            17,
            17 - (WINDOW - 1),
            RING_HEAD_DIM,
            RING_N_HEAD,
            RING_KV_HEADS,
            scale,
            0.0,
        );
        assert_eq!(state.layers[0].prev_middle[0], vec![NEEDLE_REWIND]);
        let (want_17, _) = run_ring_layer(
            ring_cfg(SpecacheMode::OracleTopK, false, 1),
            &restored,
            &q,
            17,
            WINDOW,
        );
        let diff_17 = out
            .iter()
            .zip(&want_17)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_17 <= 1e-5,
            "rewound ring cache diverged from oracle by {diff_17}"
        );
    }

    #[test]
    fn dense_specache_matches_run_attn_heads_across_dtypes() {
        const N_HEAD: usize = 8;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 64;
        const POS: usize = 40;
        let stride = KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let q: Vec<f32> = (0..N_HEAD * HEAD_DIM)
            .map(|i| ((i as f32 * 0.27).sin()) * 0.5)
            .collect();

        for dtype in [KvDtype::F32, KvDtype::F16, KvDtype::Q8] {
            let cache = make_synthetic_kv(POS + 1, KV_HEADS, HEAD_DIM, dtype);
            let mut want = vec![0.0f32; N_HEAD * HEAD_DIM];
            let (k8, k8s) = cache
                .k_q8()
                .map_or((None, None), |(k, s)| (Some(k), Some(s)));
            let (v8, v8s) = cache
                .v_q8()
                .map_or((None, None), |(v, s)| (Some(v), Some(s)));
            let mut ctx = AttnContext {
                q: &q,
                cache_k: cache.k_f32(),
                cache_v: cache.v_f32(),
                cache_k16: cache.k_f16(),
                cache_v16: cache.v_f16(),
                cache_kq8: k8,
                cache_vq8: v8,
                cache_kq8s: k8s,
                cache_vq8s: v8s,
                attn_out: &mut want,
                ops: None,
                pos: POS,
                start: 0,
                kv_stride: stride,
                head_dim: HEAD_DIM,
                n_head: N_HEAD,
                kv_heads: KV_HEADS,
                scale,
                softcap: 0.0,
                cache_len: cache.cache_len(),
            };
            let mut scores = vec![0.0f32; N_HEAD * (POS + 1)];
            run_attn_heads(&mut ctx, &mut scores, 0, N_HEAD);

            let mut state =
                SpecacheState::for_layers(&[(KV_HEADS, stride)], SpecacheConfig::dense());
            let mut got = vec![0.0f32; N_HEAD * HEAD_DIM];
            let k_last = vec![0.0f32; stride];
            let v_last = vec![0.0f32; stride];
            state.run_layer(
                0, &cache, &q, &k_last, &v_last, &mut got, POS, 0, HEAD_DIM, N_HEAD, KV_HEADS,
                scale, 0.0,
            );
            let max_diff = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "dtype={dtype:?}: dense specache diverged from run_attn_heads by {max_diff}"
            );
        }
    }

    #[test]
    fn proxy_exact_fetch_outperforms_pure_lowbit_quant_control() {
        const N_HEAD: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 64;
        const POS: usize = 127;
        let stride = KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let cache = make_synthetic_kv(POS + 1, KV_HEADS, HEAD_DIM, KvDtype::F16);

        // Construct a query aligned with needle position 12.
        let mut needle_k = vec![0.0f32; stride];
        read_cache_row(&cache, 12, false, &mut needle_k);
        let mut q = vec![0.0f32; N_HEAD * HEAD_DIM];
        for h in 0..N_HEAD {
            let kv_h = h * KV_HEADS / N_HEAD;
            for d in 0..HEAD_DIM {
                q[h * HEAD_DIM + d] = needle_k[kv_h * HEAD_DIM + d] * 0.25;
            }
        }
        let mut k_last = vec![0.0f32; stride];
        let mut v_last = vec![0.0f32; stride];
        read_cache_row(&cache, POS, false, &mut k_last);
        read_cache_row(&cache, POS, true, &mut v_last);

        let run = |cfg: SpecacheConfig| -> (Vec<f32>, SpecacheStats) {
            let mut st = SpecacheState::for_layers(&[(KV_HEADS, stride)], cfg);
            let mut out = vec![0.0f32; N_HEAD * HEAD_DIM];
            st.run_layer(
                0, &cache, &q, &k_last, &v_last, &mut out, POS, 0, HEAD_DIM, N_HEAD, KV_HEADS,
                scale, 0.0,
            );
            (out, st.stats().clone())
        };

        let (dense_out, _) = run(SpecacheConfig::dense());
        let l2_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt()
        };

        for bits in [ProxyBits::OneBit, ProxyBits::TwoBit] {
            let (pure_out, _) = run(SpecacheConfig {
                mode: SpecacheMode::PureQuant { bits },
                top_k: 16,
                sinks: 4,
                recent: 16,
                calibrate_channels: true,
                hot_cache_mult: 2,
                track_exact_metrics: false,
            });
            let (proxy_out, stats) = run(SpecacheConfig {
                mode: SpecacheMode::ProxyLive { bits },
                top_k: 16,
                sinks: 4,
                recent: 16,
                calibrate_channels: true,
                hot_cache_mult: 2,
                track_exact_metrics: true,
            });
            let pure_err = l2_err(&dense_out, &pure_out);
            let proxy_err = l2_err(&dense_out, &proxy_out);
            assert!(
                proxy_err * 5.0 < pure_err,
                "{bits:?}: expected proxy+exact ({proxy_err:.4e}) << pure quant ({pure_err:.4e})"
            );
            assert!(
                stats.mean_mass_recall() > 0.90,
                "{bits:?}: expected high mass recall, got {:.4}",
                stats.mean_mass_recall()
            );
        }
    }

    #[test]
    fn speculative_prefetch_and_lru_cache_track_hits_accurately() {
        const N_HEAD: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 64;
        let stride = KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let cache = make_synthetic_kv(130, KV_HEADS, HEAD_DIM, KvDtype::F16);

        let mut needle_k = vec![0.0f32; stride];
        read_cache_row(&cache, 47, false, &mut needle_k);
        let mut q = vec![0.0f32; N_HEAD * HEAD_DIM];
        for h in 0..N_HEAD {
            let kv_h = h * KV_HEADS / N_HEAD;
            for d in 0..HEAD_DIM {
                q[h * HEAD_DIM + d] = needle_k[kv_h * HEAD_DIM + d] * 0.2;
            }
        }

        let cfg = SpecacheConfig {
            mode: SpecacheMode::SpeculativePrevQuery {
                bits: ProxyBits::TwoBit,
                fetch_misses: false,
            },
            top_k: 16,
            sinks: 4,
            recent: 16,
            calibrate_channels: true,
            hot_cache_mult: 2,
            track_exact_metrics: true,
        };
        let mut st = SpecacheState::for_layers(&[(KV_HEADS, stride)], cfg);
        let mut out = vec![0.0f32; N_HEAD * HEAD_DIM];
        let mut k_row = vec![0.0f32; stride];
        let mut v_row = vec![0.0f32; stride];

        // Step 0 at pos=127 populates prev_middle; step 1 at pos=128 with the
        // same query should get near-100% prefetch hit rate and high VRAM cache hits.
        for pos in [127usize, 128] {
            read_cache_row(&cache, pos, false, &mut k_row);
            read_cache_row(&cache, pos, true, &mut v_row);
            st.run_layer(
                0, &cache, &q, &k_row, &v_row, &mut out, pos, 0, HEAD_DIM, N_HEAD, KV_HEADS, scale,
                0.0,
            );
        }
        assert!(
            st.stats().prefetch_hit_rate() >= 0.9,
            "identical consecutive query should yield >=90% prefetch hit rate, got {:.3}",
            st.stats().prefetch_hit_rate()
        );
        assert!(
            st.stats().vram_cache_hit_rate() >= 0.4,
            "second step should reuse hot-cached rows, got {:.3}",
            st.stats().vram_cache_hit_rate()
        );
    }

    #[test]
    fn hardware_budget_matches_exact_qwen3_byte_counts() {
        // Qwen3-1.7B: 28 layers, 8 kv_heads, head_dim=128 -> kv_stride=1024.
        // F16 K+V: 28 * 2 * 1024 * 2 = 114,688 bytes/tok.
        // 1-bit proxy (block 32, 6 B/block): 28 * 32 * 6 = 5,376 bytes/tok (21.33x smaller).
        let b1 = compute_hardware_budget(
            28,
            8,
            128,
            KvDtype::F16,
            ProxyBits::OneBit,
            16384,
            128,
            4,
            32,
            2,
            2500.0,
            12.0,
            0.75,
            0.80,
        );
        assert_eq!(b1.dense_kv_bytes_per_tok, 114_688);
        assert_eq!(b1.proxy_bytes_per_tok, 5_376);
        assert!(b1.specache_max_ctx > b1.dense_max_ctx * 15);
        assert!(b1.effective_dma_ms < 0.5);
    }
}
