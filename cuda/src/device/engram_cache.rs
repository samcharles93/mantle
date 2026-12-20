//! Three-tier (storage -> host RAM -> VRAM) n-gram PLE cache and staging.
//!
//! Qwen4-style n-gram tables live mapped on storage/host (`NgramEmbedding`).
//! [`EngramTier`] combines:
//! 1. Storage -> host RAM: `MADV_RANDOM` on mapped shards at load plus
//!    page-coalesced `madvise(MADV_WILLNEED)` lookahead before gather.
//! 2. Host RAM -> VRAM: page-locked [`PinnedBuffer`] staging with event-tracked
//!    asynchronous H2D transfers, parallel host miss decoding via
//!    [`mantle_engine::forward::gather_engram_rows_into`], intra-batch miss
//!    deduplication, and an optional CLOCK-managed VRAM row cache assembled in
//!    one [`crate::gather_engram_rows_f32`] launch.
//! 3. Draft / chunk lookahead: read-only prefetch of upcoming tokens from SSD
//!    to RAM (and into the VRAM cache when active) without mutating history.

use std::collections::HashMap;

use mantle_engine::forward::{
    advise_engram_shards, engram_prefetch_enabled, gather_engram_rows_into,
    prefetch_engram_block_rows,
};
use mantle_engine::runtime::NgramEmbedding;

use super::{DeviceError, DeviceLayer, DeviceSequenceState, shape};
use crate::{Cuda, DeviceBuffer, PinnedBuffer, StreamEvent, gather_engram_rows_f32};

const ENGRAM_VRAM_MB_ENV: &str = "MANTLE_ENGRAM_VRAM_MB";
/// Default upper cap for the auto-sized VRAM engram cache across all layers.
const DEFAULT_MAX_VRAM_BYTES: usize = 64 * 1024 * 1024;
/// Free VRAM kept unallocated for dynamic prefill `Batch::new` scratch and
/// CUDA graph capture before growing the auto-sized cache above the compact
/// tier; taking too much here can force `Batch::new` to halve `chunk_rows`.
const AUTO_VRAM_RESERVE_BYTES: usize = 512 * 1024 * 1024;
/// Minimum headroom kept free when `MANTLE_ENGRAM_VRAM_MB` is set explicitly.
const EXPLICIT_VRAM_RESERVE_BYTES: usize = 64 * 1024 * 1024;
/// Compact cache tier when free VRAM sits between 192 and 512 MiB (e.g. a
/// tightly packed 4 GiB or 12 GiB card): 8 MiB holds 16,384 f32 rows at
/// `head_dim=128` without reducing prefill `chunk_rows`.
const COMPACT_TIER_FREE_BYTES: usize = 192 * 1024 * 1024;
const COMPACT_TIER_CACHE_BYTES: usize = 8 * 1024 * 1024;
/// Minimal cache tier when free VRAM sits between 96 and 192 MiB.
const MINIMAL_TIER_FREE_BYTES: usize = 96 * 1024 * 1024;
const MINIMAL_TIER_CACHE_BYTES: usize = 4 * 1024 * 1024;
const MIN_CACHE_ROWS: usize = 64;
const EMPTY_SLOT_ROW: usize = usize::MAX;

/// Cumulative counters and footprint for the device-side engram VRAM cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramCacheStats {
    /// Resident row capacity across all engram layers (`0` when disabled).
    pub capacity_rows: usize,
    /// Resident VRAM bytes held by the engram row cache(s).
    pub vram_bytes: usize,
    /// Row lookups served directly from VRAM without host gather or H2D copy.
    pub hits: u64,
    /// Unique missing rows fetched from host storage/RAM.
    pub misses: u64,
    /// Repeated missing rows coalesced within the same prefill/decode batch.
    pub dedup_hits: u64,
    /// Rows pre-inserted into VRAM via lookahead draft prefetch.
    pub prefetch_inserts: u64,
    /// Resident rows evicted by the CLOCK replacement hand.
    pub evictions: u64,
}

impl EngramCacheStats {
    pub(super) fn accumulate(&mut self, other: Self) {
        self.capacity_rows += other.capacity_rows;
        self.vram_bytes += other.vram_bytes;
        self.hits += other.hits;
        self.misses += other.misses;
        self.dedup_hits += other.dedup_hits;
        self.prefetch_inserts += other.prefetch_inserts;
        self.evictions += other.evictions;
    }
}

struct VramRowCache {
    capacity: usize,
    head_dim: usize,
    slots_dev: DeviceBuffer,
    dev_miss_rows: DeviceBuffer,
    pinned_meta: PinnedBuffer,
    dev_gather_idx: DeviceBuffer,
    dev_miss_dest: DeviceBuffer,
    row_to_slot: HashMap<usize, u32>,
    slot_to_row: Vec<usize>,
    slot_epoch: Vec<u64>,
    slot_refbit: Vec<u8>,
    clock_hand: usize,
    epoch: u64,
}

impl VramRowCache {
    fn new(
        cuda: &Cuda,
        capacity: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, DeviceError> {
        let elems = capacity
            .checked_mul(head_dim)
            .ok_or_else(|| shape("engram cache", "cache slot buffer overflows usize"))?;
        let initial_rows = heads.max(1);
        let initial_elems = initial_rows
            .checked_mul(head_dim)
            .ok_or_else(|| shape("engram cache", "miss staging buffer overflows usize"))?;
        let slots_dev = cuda.alloc_f32(elems)?;
        let dev_miss_rows = cuda.alloc_f32(initial_elems)?;
        // Meta stores `gather_idx[0..n_rows]` followed by `miss_dest[0..n_misses]`.
        let pinned_meta = PinnedBuffer::new(cuda, initial_rows * 2)?;
        let dev_gather_idx = cuda.alloc_i32(initial_rows)?;
        let dev_miss_dest = cuda.alloc_i32(initial_rows)?;
        Ok(Self {
            capacity,
            head_dim,
            slots_dev,
            dev_miss_rows,
            pinned_meta,
            dev_gather_idx,
            dev_miss_dest,
            row_to_slot: HashMap::with_capacity(capacity),
            slot_to_row: vec![EMPTY_SLOT_ROW; capacity],
            slot_epoch: vec![0; capacity],
            slot_refbit: vec![0; capacity],
            clock_hand: 0,
            epoch: 0,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.slots_dev.byte_len()
    }

    fn ensure_miss_dev(&mut self, cuda: &Cuda, n_misses: usize) -> Result<(), DeviceError> {
        let needed = n_misses
            .checked_mul(self.head_dim)
            .ok_or_else(|| shape("engram cache", "miss staging length overflows usize"))?;
        if needed > 0 && self.dev_miss_rows.len() < needed {
            self.dev_miss_rows = cuda.alloc_f32(needed.next_power_of_two())?;
        }
        Ok(())
    }

    fn ensure_meta(
        &mut self,
        cuda: &Cuda,
        n_rows: usize,
        n_misses: usize,
    ) -> Result<(), DeviceError> {
        let total = n_rows
            .checked_add(n_misses)
            .ok_or_else(|| shape("engram cache", "meta staging length overflows usize"))?;
        if total == 0 {
            return Ok(());
        }
        if self.pinned_meta.len() < total {
            self.pinned_meta = PinnedBuffer::new(cuda, total.next_power_of_two())?;
        }
        if n_rows > 0 && self.dev_gather_idx.len() < n_rows {
            self.dev_gather_idx = cuda.alloc_i32(n_rows.next_power_of_two())?;
        }
        if n_misses > 0 && self.dev_miss_dest.len() < n_misses {
            self.dev_miss_dest = cuda.alloc_i32(n_misses.next_power_of_two())?;
        }
        Ok(())
    }

    /// Claim one slot not pinned by `self.epoch` via CLOCK second-chance scan.
    ///
    /// Returns `None` only when every slot in the cache was already touched in
    /// the current batch (impossible unless a single batch exceeds `capacity`).
    fn claim_slot(&mut self, row_id: usize, evictions: &mut u64) -> Option<usize> {
        let cap = self.capacity;
        if cap == 0 {
            return None;
        }
        let max_steps = cap.saturating_mul(2);
        for _ in 0..max_steps {
            let s = self.clock_hand;
            self.clock_hand = if s + 1 == cap { 0 } else { s + 1 };
            if self.slot_epoch[s] == self.epoch {
                continue;
            }
            let old_row = self.slot_to_row[s];
            if old_row != EMPTY_SLOT_ROW && self.slot_refbit[s] != 0 {
                self.slot_refbit[s] = 0;
                continue;
            }
            if old_row != EMPTY_SLOT_ROW {
                self.row_to_slot.remove(&old_row);
                *evictions += 1;
            }
            self.slot_to_row[s] = row_id;
            self.slot_epoch[s] = self.epoch;
            self.slot_refbit[s] = 1;
            self.row_to_slot.insert(row_id, s as u32);
            return Some(s);
        }
        None
    }
}

/// Host staging, `madvise` lookahead, and optional VRAM row cache for one
/// `DeviceNgramEmbedding`.
pub(super) struct EngramTier {
    heads: usize,
    head_dim: usize,
    prefetch_enabled: bool,
    pinned_rows: PinnedBuffer,
    h2d_done: StreamEvent,
    h2d_pending: bool,
    vram: Option<VramRowCache>,
    stats: EngramCacheStats,
    // Reusable scratch buffers to keep decode allocation-free.
    row_ids_usize: Vec<usize>,
    unique_misses: Vec<usize>,
    batch_miss_map: HashMap<usize, i32>,
    prefetch_row_tmp: Vec<i64>,
    prefetch_tokens_i32: Vec<i32>,
    prefetch_rows_usize: Vec<usize>,
    prefetch_ranges: Vec<(usize, usize, usize)>,
}

impl EngramTier {
    pub(super) fn new(
        cuda: &Cuda,
        block: &NgramEmbedding,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, DeviceError> {
        let prefetch_enabled = engram_prefetch_enabled();
        if prefetch_enabled {
            advise_engram_shards(block, true);
        }
        let initial_rows = heads.max(1);
        let initial_elems = initial_rows
            .checked_mul(head_dim)
            .ok_or_else(|| shape("engram tier", "staging size overflows usize"))?;
        let pinned_rows = PinnedBuffer::new(cuda, initial_elems)?;
        let h2d_done = StreamEvent::new(cuda)?;
        Ok(Self {
            heads,
            head_dim,
            prefetch_enabled,
            pinned_rows,
            h2d_done,
            h2d_pending: false,
            vram: None,
            stats: EngramCacheStats::default(),
            row_ids_usize: Vec::with_capacity(initial_rows),
            unique_misses: Vec::with_capacity(initial_rows),
            batch_miss_map: HashMap::new(),
            prefetch_row_tmp: Vec::with_capacity(heads),
            prefetch_tokens_i32: Vec::new(),
            prefetch_rows_usize: Vec::new(),
            prefetch_ranges: Vec::new(),
        })
    }

    pub(super) fn attach_vram_cache(
        &mut self,
        cuda: &Cuda,
        capacity_rows: usize,
    ) -> Result<(), DeviceError> {
        self.sync_pinned()?;
        if capacity_rows == 0 {
            self.vram = None;
            self.stats = EngramCacheStats::default();
            return Ok(());
        }
        let cache = VramRowCache::new(cuda, capacity_rows, self.heads, self.head_dim)?;
        self.stats = EngramCacheStats {
            capacity_rows,
            vram_bytes: cache.vram_bytes(),
            ..EngramCacheStats::default()
        };
        self.vram = Some(cache);
        Ok(())
    }

    pub(super) fn stats(&self) -> EngramCacheStats {
        self.stats
    }

    fn sync_pinned(&mut self) -> Result<(), DeviceError> {
        if self.h2d_pending {
            self.h2d_done.synchronize()?;
            self.h2d_pending = false;
        }
        Ok(())
    }

    fn ensure_pinned_rows(&mut self, cuda: &Cuda, rows: usize) -> Result<(), DeviceError> {
        let needed = rows
            .checked_mul(self.head_dim)
            .ok_or_else(|| shape("engram staging", "row staging length overflows usize"))?;
        if needed > 0 && self.pinned_rows.len() < needed {
            self.sync_pinned()?;
            self.pinned_rows = PinnedBuffer::new(cuda, needed.next_power_of_two())?;
        }
        Ok(())
    }

    /// Hash `tokens`, advance `block.history`, and materialize all
    /// `tokens.len() * heads` rows into `out` (VRAM hits copied on-device,
    /// misses decoded on host in parallel, staged through pinned memory, and
    /// inserted into disjoint VRAM cache slots in the same kernel launch).
    pub(super) fn materialize_tokens(
        &mut self,
        cuda: &Cuda,
        block: &mut NgramEmbedding,
        tokens: &[u32],
        out: &mut DeviceBuffer,
        madvise_misses: bool,
    ) -> Result<(), DeviceError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.row_ids_usize.clear();
        for &token in tokens {
            block.hash_rows(i64::from(token), &mut self.prefetch_row_tmp);
            for &row in &self.prefetch_row_tmp {
                let row = usize::try_from(row).map_err(|_| shape("ngram", "negative row"))?;
                self.row_ids_usize.push(row);
            }
            block.advance_history(i64::from(token));
        }
        let n_rows = self.row_ids_usize.len();
        if self.vram.is_none() {
            return self.materialize_uncached(cuda, block, n_rows, out, madvise_misses);
        }
        self.materialize_cached(cuda, block, n_rows, out, madvise_misses)
    }

    /// Hash one token per sequence against its own n-gram history, advance
    /// each sequence's history, and materialize all `tokens.len() * heads` rows
    /// into `out` using the tier's reusable staging buffers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn materialize_sequence_tokens(
        &mut self,
        cuda: &Cuda,
        block: &NgramEmbedding,
        tokens: &[u32],
        seqs: &mut [&mut DeviceSequenceState],
        layer: usize,
        out: &mut DeviceBuffer,
        madvise_misses: bool,
    ) -> Result<(), DeviceError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.row_ids_usize.clear();
        for (row, seq) in seqs.iter_mut().enumerate() {
            let state = seq.ngram[layer]
                .as_mut()
                .ok_or_else(|| shape("ngram", format!("layer {layer}: missing n-gram state")))?;
            let token = i64::from(tokens[row]);
            block.hash_rows_with_history(&state.history, token, &mut self.prefetch_row_tmp);
            for &id in &self.prefetch_row_tmp {
                let id = usize::try_from(id).map_err(|_| shape("ngram", "negative row"))?;
                self.row_ids_usize.push(id);
            }
            if !state.history.is_empty() {
                state.history.rotate_left(1);
                if let Some(newest) = state.history.last_mut() {
                    *newest = token;
                }
            }
        }
        let n_rows = self.row_ids_usize.len();
        if self.vram.is_none() {
            return self.materialize_uncached(cuda, block, n_rows, out, madvise_misses);
        }
        self.materialize_cached(cuda, block, n_rows, out, madvise_misses)
    }

    fn materialize_uncached(
        &mut self,
        cuda: &Cuda,
        block: &NgramEmbedding,
        n_rows: usize,
        out: &mut DeviceBuffer,
        madvise_misses: bool,
    ) -> Result<(), DeviceError> {
        if madvise_misses && self.prefetch_enabled {
            prefetch_engram_block_rows(block, &self.row_ids_usize, &mut self.prefetch_ranges);
        }
        self.sync_pinned()?;
        self.ensure_pinned_rows(cuda, n_rows)?;
        let needed = n_rows * self.head_dim;
        gather_engram_rows_into(
            block,
            &self.row_ids_usize,
            &mut self.pinned_rows.as_mut_slice()[..needed],
        )
        .map_err(|e| shape("ngram", e.to_string()))?;
        out.upload_f32_from_pinned(cuda, &self.pinned_rows, needed)?;
        self.h2d_done.record(cuda)?;
        self.h2d_pending = true;
        self.stats.misses += n_rows as u64;
        Ok(())
    }

    fn materialize_cached(
        &mut self,
        cuda: &Cuda,
        block: &NgramEmbedding,
        n_rows: usize,
        out: &mut DeviceBuffer,
        madvise_misses: bool,
    ) -> Result<(), DeviceError> {
        self.sync_pinned()?;
        let use_map = n_rows > 32;
        if use_map {
            self.batch_miss_map.clear();
        }
        self.unique_misses.clear();

        let (n_misses, evictions_after) = {
            let cache = self.vram.as_mut().expect("checked above");
            // Reserve worst-case meta staging (`n_rows` gather + `n_rows` dest)
            // so Pass 1 can write `gather_idx` directly into pinned memory.
            cache.ensure_meta(cuda, n_rows, n_rows)?;
            cache.epoch = cache.epoch.wrapping_add(1).max(1);
            let epoch = cache.epoch;
            let meta = cache.pinned_meta.as_i32_mut_slice();

            for (i, &row_id) in self.row_ids_usize.iter().enumerate() {
                if let Some(&slot_u32) = cache.row_to_slot.get(&row_id) {
                    let slot = slot_u32 as usize;
                    cache.slot_epoch[slot] = epoch;
                    cache.slot_refbit[slot] = 1;
                    meta[i] = slot as i32;
                    self.stats.hits += 1;
                } else if use_map {
                    if let Some(&neg_idx) = self.batch_miss_map.get(&row_id) {
                        meta[i] = neg_idx;
                        self.stats.dedup_hits += 1;
                    } else {
                        let m = self.unique_misses.len();
                        let neg_idx = -(m as i32) - 1;
                        self.unique_misses.push(row_id);
                        self.batch_miss_map.insert(row_id, neg_idx);
                        meta[i] = neg_idx;
                        self.stats.misses += 1;
                    }
                } else if let Some(m) = self.unique_misses.iter().position(|&r| r == row_id) {
                    meta[i] = -(m as i32) - 1;
                    self.stats.dedup_hits += 1;
                } else {
                    let m = self.unique_misses.len();
                    self.unique_misses.push(row_id);
                    meta[i] = -(m as i32) - 1;
                    self.stats.misses += 1;
                }
            }

            let n_misses = self.unique_misses.len();
            let mut evictions = self.stats.evictions;
            for (m, &row_id) in self.unique_misses.iter().enumerate() {
                let dest = cache
                    .claim_slot(row_id, &mut evictions)
                    .map_or(-1i32, |s| s as i32);
                cache.pinned_meta.as_i32_mut_slice()[n_rows + m] = dest;
            }
            (n_misses, evictions)
        };
        self.stats.evictions = evictions_after;

        if n_misses > 0 {
            if madvise_misses && self.prefetch_enabled {
                prefetch_engram_block_rows(block, &self.unique_misses, &mut self.prefetch_ranges);
            }
            self.ensure_pinned_rows(cuda, n_misses)?;
            let needed = n_misses * self.head_dim;
            gather_engram_rows_into(
                block,
                &self.unique_misses,
                &mut self.pinned_rows.as_mut_slice()[..needed],
            )
            .map_err(|e| shape("ngram", e.to_string()))?;

            let cache = self.vram.as_mut().expect("checked above");
            cache.ensure_miss_dev(cuda, n_misses)?;
            cache
                .dev_miss_rows
                .upload_f32_from_pinned(cuda, &self.pinned_rows, needed)?;
            cache.dev_miss_dest.upload_i32_from_pinned_at(
                cuda,
                &cache.pinned_meta,
                n_rows,
                n_misses,
            )?;
        }

        let cache = self.vram.as_mut().expect("checked above");
        cache
            .dev_gather_idx
            .upload_i32_from_pinned_at(cuda, &cache.pinned_meta, 0, n_rows)?;
        self.h2d_done.record(cuda)?;
        self.h2d_pending = true;

        gather_engram_rows_f32(
            cuda,
            Some(out),
            Some(&mut cache.slots_dev),
            (n_misses > 0).then_some(&cache.dev_miss_rows),
            Some(&cache.dev_gather_idx),
            (n_misses > 0).then_some(&cache.dev_miss_dest),
            n_rows,
            n_misses,
            cache.capacity,
            self.head_dim,
        )?;
        Ok(())
    }

    /// Read-only storage -> host RAM `madvise(MADV_WILLNEED)` lookahead for
    /// `all_tokens[slice_start..slice_end]` (skips rows already resident in the
    /// VRAM cache). Derives the exact n-gram predecessor history at
    /// `slice_start` from `all_tokens[..slice_start]` and `block.history`.
    pub(super) fn prefetch_madvise_slice(
        &mut self,
        block: &NgramEmbedding,
        all_tokens: &[u32],
        slice_start: usize,
        slice_end: usize,
    ) {
        if !self.prefetch_enabled || slice_start >= slice_end || slice_end > all_tokens.len() {
            return;
        }
        let hlen = block.history.len();
        let mut hist_buf = [0i64; 8];
        let mut hist_vec = Vec::new();
        let hist: &mut [i64] = if hlen <= hist_buf.len() {
            &mut hist_buf[..hlen]
        } else {
            hist_vec.resize(hlen, 0);
            &mut hist_vec
        };
        if slice_start >= hlen {
            for (dst, &tok) in hist
                .iter_mut()
                .zip(&all_tokens[slice_start - hlen..slice_start])
            {
                *dst = i64::from(tok);
            }
        } else {
            let from_block = hlen - slice_start;
            hist[..from_block].copy_from_slice(&block.history[hlen - from_block..]);
            for (dst, &tok) in hist[from_block..]
                .iter_mut()
                .zip(&all_tokens[..slice_start])
            {
                *dst = i64::from(tok);
            }
        }
        self.prefetch_tokens_i32.clear();
        self.prefetch_tokens_i32
            .extend(all_tokens[slice_start..slice_end].iter().map(|&t| t as i32));
        self.prefetch_rows_usize.clear();
        block.collect_batch_rows_with_buf(
            hist,
            &self.prefetch_tokens_i32,
            &mut self.prefetch_row_tmp,
            &mut self.prefetch_rows_usize,
        );
        if let Some(cache) = &self.vram {
            self.prefetch_rows_usize
                .retain(|row_id| !cache.row_to_slot.contains_key(row_id));
        }
        prefetch_engram_block_rows(block, &self.prefetch_rows_usize, &mut self.prefetch_ranges);
    }

    /// Read-only SSD -> host RAM -> VRAM lookahead prefetch for upcoming draft
    /// tokens. Does not mutate `block.history`.
    pub(super) fn prefetch_tokens_to_vram(
        &mut self,
        cuda: &Cuda,
        block: &NgramEmbedding,
        tokens: &[u32],
    ) -> Result<(), DeviceError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.collect_readonly_rows(block, tokens);
        if self.vram.is_none() {
            if self.prefetch_enabled {
                prefetch_engram_block_rows(
                    block,
                    &self.prefetch_rows_usize,
                    &mut self.prefetch_ranges,
                );
            }
            return Ok(());
        }

        self.unique_misses.clear();
        let cap = self.vram.as_ref().expect("checked above").capacity;
        // Cap one draft prefetch so a long speculative proposal cannot evict
        // more than a quarter of the resident working set.
        let max_insert = (cap / 4).clamp(1, 256);
        {
            let cache = self.vram.as_ref().expect("checked above");
            for &row_id in &self.prefetch_rows_usize {
                if self.unique_misses.len() >= max_insert {
                    break;
                }
                if !cache.row_to_slot.contains_key(&row_id) && !self.unique_misses.contains(&row_id)
                {
                    self.unique_misses.push(row_id);
                }
            }
        }
        let n_misses = self.unique_misses.len();
        if n_misses == 0 {
            return Ok(());
        }
        if self.prefetch_enabled {
            prefetch_engram_block_rows(block, &self.unique_misses, &mut self.prefetch_ranges);
        }
        self.sync_pinned()?;
        self.ensure_pinned_rows(cuda, n_misses)?;

        let needed = n_misses * self.head_dim;
        gather_engram_rows_into(
            block,
            &self.unique_misses,
            &mut self.pinned_rows.as_mut_slice()[..needed],
        )
        .map_err(|e| shape("ngram prefetch", e.to_string()))?;

        let cache = self.vram.as_mut().expect("checked above");
        cache.ensure_miss_dev(cuda, n_misses)?;
        cache.ensure_meta(cuda, 0, n_misses)?;
        cache.epoch = cache.epoch.wrapping_add(1).max(1);
        let mut evictions = self.stats.evictions;
        let mut inserted = 0u64;
        for (m, &row_id) in self.unique_misses.iter().enumerate() {
            let dest = cache
                .claim_slot(row_id, &mut evictions)
                .map_or(-1i32, |s| s as i32);
            if dest >= 0 {
                inserted += 1;
            }
            cache.pinned_meta.as_i32_mut_slice()[m] = dest;
        }
        self.stats.evictions = evictions;
        self.stats.prefetch_inserts += inserted;

        cache
            .dev_miss_rows
            .upload_f32_from_pinned(cuda, &self.pinned_rows, needed)?;
        cache
            .dev_miss_dest
            .upload_i32_from_pinned_at(cuda, &cache.pinned_meta, 0, n_misses)?;
        self.h2d_done.record(cuda)?;
        self.h2d_pending = true;

        gather_engram_rows_f32(
            cuda,
            None,
            Some(&mut cache.slots_dev),
            Some(&cache.dev_miss_rows),
            None,
            Some(&cache.dev_miss_dest),
            0,
            n_misses,
            cache.capacity,
            self.head_dim,
        )?;
        Ok(())
    }

    fn collect_readonly_rows(&mut self, block: &NgramEmbedding, tokens: &[u32]) {
        self.prefetch_tokens_i32.clear();
        self.prefetch_tokens_i32
            .extend(tokens.iter().map(|&t| t as i32));
        self.prefetch_rows_usize.clear();
        block.collect_batch_rows_with_buf(
            &block.history,
            &self.prefetch_tokens_i32,
            &mut self.prefetch_row_tmp,
            &mut self.prefetch_rows_usize,
        );
    }
}

/// Choose total VRAM bytes to dedicate to engram row caching across all
/// `NgramEmbedding` layers from `free_after` (VRAM still free after weights,
/// scratch, and KV allocation).
pub(super) fn plan_engram_vram_total_bytes(free_after: usize) -> usize {
    if let Ok(raw) = std::env::var(ENGRAM_VRAM_MB_ENV) {
        let trimmed = raw.trim().to_ascii_lowercase();
        if matches!(trimmed.as_str(), "0" | "f" | "false" | "off" | "no" | "n") {
            return 0;
        }
        if let Ok(mb) = trimmed.parse::<usize>() {
            let requested = mb.saturating_mul(1024 * 1024);
            let avail = free_after.saturating_sub(EXPLICIT_VRAM_RESERVE_BYTES);
            return requested.min(avail);
        }
    }
    if free_after > AUTO_VRAM_RESERVE_BYTES {
        ((free_after - AUTO_VRAM_RESERVE_BYTES) / 4)
            .clamp(COMPACT_TIER_CACHE_BYTES, DEFAULT_MAX_VRAM_BYTES)
    } else if free_after >= COMPACT_TIER_FREE_BYTES {
        COMPACT_TIER_CACHE_BYTES
    } else if free_after >= MINIMAL_TIER_FREE_BYTES {
        MINIMAL_TIER_CACHE_BYTES
    } else {
        0
    }
}

/// Opportunistically attach VRAM row caches to every engram layer in `layers`
/// using `free_after` headroom. Never fails model loading on tight VRAM: if
/// allocation fails, the layer keeps pinned staging + `madvise` lookahead.
pub(super) fn attach_engram_vram_caches(
    cuda: &Cuda,
    layers: &mut [DeviceLayer],
    free_after: usize,
) {
    let n_layers = layers
        .iter()
        .filter(|layer| layer.ngram_embed.is_some())
        .count();
    if n_layers == 0 {
        return;
    }
    let total_bytes = plan_engram_vram_total_bytes(free_after);
    if total_bytes == 0 {
        return;
    }
    let per_layer_bytes = total_bytes / n_layers;
    for layer in layers {
        let Some(ngram) = layer.ngram_embed.as_deref_mut() else {
            continue;
        };
        let row_bytes = ngram.inner.head_dim.saturating_mul(4);
        if row_bytes == 0 {
            continue;
        }
        let table_rows: usize = ngram.inner.shards.iter().map(|s| s.rows()).sum();
        let cap = (per_layer_bytes / row_bytes).min(table_rows);
        if cap < MIN_CACHE_ROWS.min(table_rows) || cap == 0 {
            continue;
        }
        let _ = ngram.tier.attach_vram_cache(cuda, cap);
    }
}

/// Issue storage -> host RAM `madvise(MADV_WILLNEED)` lookahead across all
/// engram layers for `all_tokens[slice_start..slice_end]` ahead of layer 0.
pub(super) fn prefetch_ngram_layers_madvise(
    layers: &mut [DeviceLayer],
    all_tokens: &[u32],
    slice_start: usize,
    slice_end: usize,
) {
    if slice_start >= slice_end {
        return;
    }
    for layer in layers {
        if let Some(ngram) = layer.ngram_embed.as_deref_mut() {
            ngram
                .tier
                .prefetch_madvise_slice(&ngram.inner, all_tokens, slice_start, slice_end);
        }
    }
}

/// Issue SSD -> host RAM -> VRAM lookahead prefetch across all engram layers
/// for `tokens` without mutating history.
pub(super) fn prefetch_ngram_layers_to_vram(
    cuda: &Cuda,
    layers: &mut [DeviceLayer],
    tokens: &[u32],
) -> Result<(), DeviceError> {
    if tokens.is_empty() {
        return Ok(());
    }
    for layer in layers {
        if let Some(ngram) = layer.ngram_embed.as_deref_mut() {
            ngram
                .tier
                .prefetch_tokens_to_vram(cuda, &ngram.inner, tokens)?;
        }
    }
    Ok(())
}

/// Aggregate engram VRAM cache statistics across all layers.
pub(super) fn aggregate_engram_cache_stats(layers: &[DeviceLayer]) -> EngramCacheStats {
    let mut out = EngramCacheStats::default();
    for layer in layers {
        if let Some(ngram) = layer.ngram_embed.as_deref() {
            out.accumulate(ngram.tier.stats());
        }
    }
    out
}
