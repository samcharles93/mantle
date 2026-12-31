//! Routed MoE FFNs whose experts run on the host, overlapped with device work.

use super::*;
use crate::moe::{
    ArenaSource, DEFAULT_ARENA_BANK_BYTES, DEFAULT_NATIVE_DECODE_STAGE_BYTES, HostExpertSplit,
    NativeExpertStage, PinnedStackedExperts, SMALL_BATCH_DIRECT_MAX, SplitRates, TableExpertPool,
    TableGateUpLayout, TableRoutedScratch, native_single_expert_bytes,
    route_host_batch_into_pinned, route_single_token, route_table_batch_into_pinned,
    routed_native_host_batch_streamed, routed_table_ffn_batch_arena, routed_table_ffn_batch_masked,
    routed_table_ffn_prerouted, should_prefer_host_only_batch, table_mat_regions,
};
use mantle_engine::forward::moe_routed_rows_supported;
use mantle_engine::runtime::{MoEExperts, StackedMat, StackedRows};

const EMA_ALPHA: f32 = 0.9;
const MIGRATION_COOLDOWN_STEPS: usize = 16;
const MIGRATION_HEAT_RATIO: f32 = 1.25;
const MIGRATION_MIN_EMA: f32 = 1.0;

/// Online EMA heat and hysteresis-gated hot-set policy for [`HostExpertPool`].
#[derive(Clone, Debug)]
pub(super) struct HotSetTracker {
    pub(super) ema: Vec<f32>,
    pub(super) ema_seeded: bool,
    pub(super) resident_hot: Vec<usize>,
    pub(super) cooldown_remaining: usize,
    pub(super) migrations: usize,
    cap: usize,
}

impl HotSetTracker {
    pub(super) fn new(experts: usize, cap: usize) -> Self {
        Self {
            ema: vec![0.0; experts],
            ema_seeded: false,
            resident_hot: Vec::with_capacity(cap),
            cooldown_remaining: 0,
            migrations: 0,
            cap,
        }
    }

    pub(super) fn seed_from_counts(&mut self, counts: &[u64]) {
        for (dst, &src) in self.ema.iter_mut().zip(counts) {
            *dst = src as f32;
        }
        self.ema_seeded = true;
    }

    pub(super) fn clear_resident(&mut self) {
        self.resident_hot.clear();
        self.cooldown_remaining = 0;
    }

    /// Updates per-expert EMA from a routed batch of `tokens` tokens and
    /// advances the migration cooldown by `tokens` steps.
    pub(super) fn record_batch(&mut self, batch_counts: &[u64], tokens: usize) {
        if tokens == 0 {
            return;
        }
        let decay = EMA_ALPHA.powi(i32::try_from(tokens).unwrap_or(i32::MAX));
        for (dst, &count) in self.ema.iter_mut().zip(batch_counts) {
            *dst = *dst * decay + count as f32;
        }
        self.ema_seeded = true;
        self.cooldown_remaining = self.cooldown_remaining.saturating_sub(tokens);
    }

    /// Updates per-expert EMA (`ema = alpha * ema + routed_hit`) and advances
    /// the migration cooldown by one decode step.
    pub(super) fn record_decode_step(&mut self, routed_experts: &[usize], counts: &mut [u64]) {
        for value in &mut self.ema {
            *value *= EMA_ALPHA;
        }
        for (i, &expert) in routed_experts.iter().enumerate() {
            if expert < self.ema.len() && !routed_experts[..i].contains(&expert) {
                self.ema[expert] += 1.0;
                counts[expert] += 1;
            }
        }
        self.cooldown_remaining = self.cooldown_remaining.saturating_sub(1);
    }

    /// Selects up to `cap` hottest experts by EMA (ties broken by lower id).
    pub(super) fn select_hot(&self) -> Vec<usize> {
        let mut ranked: Vec<(f32, usize)> = self
            .ema
            .iter()
            .enumerate()
            .filter(|&(_, &heat)| heat > 0.0)
            .map(|(expert, &heat)| (heat, expert))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        ranked
            .into_iter()
            .take(self.cap)
            .map(|(_, expert)| expert)
            .collect()
    }

    /// Returns a replacement hot set if a rising host expert should be promoted
    /// into an empty slot or over the coldest resident slot.
    pub(super) fn plan_migration(
        &self,
        routed_experts: &[usize],
        is_hot: bool,
    ) -> Option<Vec<usize>> {
        if !is_hot {
            let hot = self.select_hot();
            return (!hot.is_empty()).then_some(hot);
        }
        if self.cap == 0 {
            return None;
        }
        // Empty pool slots need no eviction and cannot thrash: fill them
        // immediately from newly routed experts without waiting on cooldown.
        if self.resident_hot.len() < self.cap {
            let mut next = self.resident_hot.clone();
            let mut added = false;
            for &expert in routed_experts {
                if next.len() >= self.cap {
                    break;
                }
                if expert < self.ema.len() && !next.contains(&expert) {
                    next.push(expert);
                    added = true;
                }
            }
            return added.then_some(next);
        }
        // Tiny pools covering <6.25% of experts (e.g. cap=2 on 128 experts)
        // cannot hold a stable decode working set; once the initial slots are
        // filled, skip eviction migrations to avoid stalling the stream over PCIe.
        if self.cap.saturating_mul(16) < self.ema.len() {
            return None;
        }
        if self.cooldown_remaining > 0 {
            return None;
        }
        let candidate = routed_experts
            .iter()
            .copied()
            .filter(|e| *e < self.ema.len() && !self.resident_hot.contains(e))
            .max_by(|&a, &b| self.ema[a].total_cmp(&self.ema[b]).then(b.cmp(&a)))?;
        let cand_heat = self.ema[candidate];
        if cand_heat < MIGRATION_MIN_EMA {
            return None;
        }
        let (coldest_slot, &coldest_expert) = self
            .resident_hot
            .iter()
            .enumerate()
            .min_by(|&(_, &a), &(_, &b)| self.ema[a].total_cmp(&self.ema[b]).then(b.cmp(&a)))?;
        let cold_heat = self.ema[coldest_expert];
        if cand_heat >= MIGRATION_HEAT_RATIO * cold_heat {
            let mut next = self.resident_hot.clone();
            next[coldest_slot] = candidate;
            Some(next)
        } else {
            None
        }
    }

    pub(super) fn mark_uploaded(&mut self, hot: &[usize], is_migration: bool) {
        self.resident_hot.clear();
        self.resident_hot.extend_from_slice(hot);
        self.cooldown_remaining = if self.resident_hot.len() >= self.cap {
            MIGRATION_COOLDOWN_STEPS
        } else {
            0
        };
        if is_migration {
            self.migrations += 1;
        }
    }

    /// Scores lookahead `hint_experts` alongside current EMA heat and returns
    /// an updated hot set when rising missing experts cross the promotion
    /// threshold, respecting pool capacity and cooldown anti-thrashing.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn plan_prefetch(&self, hint_experts: &[usize], is_hot: bool) -> Option<Vec<usize>> {
        if self.cap == 0 || hint_experts.is_empty() {
            return None;
        }
        if is_hot && self.cooldown_remaining > 0 {
            return None;
        }
        let mut hint_counts = vec![0u32; self.ema.len()];
        for &expert in hint_experts {
            if let Some(slot) = hint_counts.get_mut(expert) {
                *slot += 1;
            }
        }
        let score = |e: usize| self.ema[e] + hint_counts[e] as f32;
        if !is_hot {
            let mut ranked: Vec<(f32, usize)> = (0..self.ema.len())
                .filter_map(|e| {
                    let s = score(e);
                    (s >= MIGRATION_MIN_EMA).then_some((s, e))
                })
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let hot: Vec<usize> = ranked.into_iter().take(self.cap).map(|(_, e)| e).collect();
            return (!hot.is_empty()).then_some(hot);
        }

        let mut candidates: Vec<(f32, usize)> = hint_counts
            .iter()
            .enumerate()
            .filter_map(|(e, &hits)| {
                if hits == 0 || self.resident_hot.contains(&e) {
                    return None;
                }
                let s = score(e);
                (s >= MIGRATION_MIN_EMA).then_some((s, e))
            })
            .collect();
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        if candidates.is_empty() {
            return None;
        }

        let mut next = self.resident_hot.clone();
        let mut changed = false;
        for (cand_score, cand) in candidates {
            if next.len() < self.cap {
                next.push(cand);
                changed = true;
                continue;
            }
            let Some((coldest_slot, &coldest_expert)) = next
                .iter()
                .enumerate()
                .min_by(|&(_, &a), &(_, &b)| score(a).total_cmp(&score(b)).then(b.cmp(&a)))
            else {
                break;
            };
            if cand_score >= MIGRATION_HEAT_RATIO * score(coldest_expert) {
                next[coldest_slot] = cand;
                changed = true;
            } else {
                break;
            }
        }
        changed.then_some(next)
    }
}

/// Device-resident decode hot-expert pool for a host-routed level-table MoE
/// layer: the router plus a bounded slice of the layer's hottest experts so
/// decode serves them directly on the GPU. Multi-token prefill streams through
/// the shared ping-pong arena without touching or evicting this pool.
pub(super) struct HostExpertPool {
    pub(super) table: TableExpertPool,
    pub(super) router: DeviceBuffer,
    pub(super) bias: Option<DeviceBuffer>,
    pub(super) bias_len: usize,
    pub(super) scratch: TableRoutedScratch,
    /// Route slots served per expert so far, the input to the decode hot set.
    pub(super) counts: Vec<u64>,
    pub(super) tracker: HotSetTracker,
    /// Decode route slots served on the device and on the host.
    pub(super) gpu_slots: usize,
    pub(super) cpu_slots: usize,
    /// Preallocated single-token and small-batch routing scratch (avoids
    /// per-layer heap allocations on the hot path).
    routed_hits: Vec<usize>,
    batch_counts: Vec<u64>,
    batch_cpu_indices: Vec<usize>,
    batch_cpu_weights: Vec<f32>,
    batch_cold_selections: Vec<(usize, usize, f32)>,
    /// Whether the most recent decode step executed any CPU cold experts, used
    /// to avoid pre-waking rayon workers on 100% GPU-hit layers.
    last_had_cpu: bool,
}

impl HostExpertPool {
    fn new(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
        shared_on_device: bool,
        cap: usize,
    ) -> Result<Option<Self>, DeviceError> {
        if cap == 0 || !supports_expert_pool(moe, hidden, shared_on_device) {
            return Ok(None);
        }
        let (table, experts, width) = match pool_table_mats(moe, hidden)? {
            PoolTableMats::Stacked {
                gate_up,
                down,
                experts,
                width,
                layout,
            } => (
                TableExpertPool::new_stacked(
                    cuda, gate_up, down, experts, width, hidden, layout, cap,
                )?,
                experts,
                width,
            ),
            PoolTableMats::Separate {
                gates,
                ups,
                downs,
                width,
            } => {
                let experts = gates.len();
                (
                    TableExpertPool::new_separate(cuda, &gates, &ups, &downs, width, hidden, cap)?,
                    experts,
                    width,
                )
            }
        };
        let (router, bias, bias_len) = upload_router_and_bias(cuda, moe, experts, hidden)?;
        let scratch = TableRoutedScratch::new(cuda, experts, moe.top_k, width, hidden)?;
        Ok(Some(Self {
            table,
            router,
            bias,
            bias_len,
            scratch,
            counts: vec![0; experts],
            tracker: HotSetTracker::new(experts, cap),
            gpu_slots: 0,
            cpu_slots: 0,
            routed_hits: Vec::with_capacity(moe.top_k),
            batch_counts: vec![0; experts],
            batch_cpu_indices: vec![0; SMALL_BATCH_DIRECT_MAX * moe.top_k],
            batch_cpu_weights: vec![0.0; SMALL_BATCH_DIRECT_MAX * moe.top_k],
            batch_cold_selections: Vec::with_capacity(SMALL_BATCH_DIRECT_MAX * moe.top_k),
            last_had_cpu: true,
        }))
    }

    pub(super) fn byte_len(&self) -> usize {
        self.table.byte_len()
            + self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.scratch.byte_len()
    }

    /// Pre-stages rising missing experts from a lookahead hint list into GPU
    /// pool slots asynchronously on `cuda.stream`, respecting pool capacity and
    /// migration cooldown. Returns `true` when an upload is enqueued.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn prefetch_experts(
        &mut self,
        cuda: &Cuda,
        block: &MoELayer,
        hidden: usize,
        hint_experts: &[usize],
    ) -> Result<bool, DeviceError> {
        let was_hot = self.table.is_hot();
        if !was_hot {
            self.tracker.clear_resident();
        }
        let Some(next_hot) = self.tracker.plan_prefetch(hint_experts, was_hot) else {
            return Ok(false);
        };
        upload_hot_set(cuda, block, hidden, self, &next_hot, was_hot)?;
        Ok(true)
    }

    /// Updates `HotSetTracker` from a routed batch's per-expert slot counts and
    /// asynchronously pre-stages hot experts when a multi-token batch crosses
    /// the promotion threshold. Returns `true` when an upload is enqueued.
    #[allow(dead_code)]
    pub(super) fn prefetch_for_batch(
        &mut self,
        cuda: &Cuda,
        block: &MoELayer,
        hidden: usize,
        batch_counts: &[u64],
        batch_tokens: usize,
    ) -> Result<bool, DeviceError> {
        let was_hot = self.table.is_hot();
        if !was_hot {
            self.tracker.clear_resident();
        }
        self.tracker.record_batch(batch_counts, batch_tokens);
        if batch_tokens <= 1 {
            return Ok(false);
        }
        let next_hot = if !was_hot {
            let hot = self.tracker.select_hot();
            hot.first()
                .is_some_and(|&e| self.tracker.ema[e] >= MIGRATION_MIN_EMA)
                .then_some(hot)
        } else {
            let active: Vec<usize> = batch_counts
                .iter()
                .enumerate()
                .filter_map(|(e, &c)| (c > 0).then_some(e))
                .collect();
            self.tracker.plan_migration(&active, true)
        };
        let Some(next_hot) = next_hot else {
            return Ok(false);
        };
        upload_hot_set(cuda, block, hidden, self, &next_hot, was_hot)?;
        Ok(true)
    }
}

fn seed_hot_set_if_needed(
    cuda: &Cuda,
    block: &MoELayer,
    hidden: usize,
    pool: &mut HostExpertPool,
) -> Result<bool, DeviceError> {
    if !pool.table.is_hot() {
        pool.tracker.clear_resident();
        if !pool.tracker.ema_seeded {
            pool.tracker.seed_from_counts(&pool.counts);
        }
        let hot = pool.tracker.select_hot();
        if !hot.is_empty() {
            upload_hot_set(cuda, block, hidden, pool, &hot, false)?;
        }
    }
    Ok(pool.table.is_hot())
}

fn upload_hot_set(
    cuda: &Cuda,
    block: &MoELayer,
    hidden: usize,
    pool: &mut HostExpertPool,
    hot: &[usize],
    is_migration: bool,
) -> Result<(), DeviceError> {
    match pool_table_mats(block, hidden)? {
        PoolTableMats::Stacked { gate_up, down, .. } => {
            pool.table.upload_set(cuda, gate_up, down, hot)?;
        }
        PoolTableMats::Separate {
            gates, ups, downs, ..
        } => {
            pool.table
                .upload_set_separate(cuda, &gates, &ups, &downs, hot)?;
        }
    }
    pool.tracker.mark_uploaded(hot, is_migration);
    Ok(())
}

/// Extracted level-table expert matrices eligible for device pooling.
enum PoolTableMats<'a> {
    Stacked {
        gate_up: &'a Mat,
        down: &'a Mat,
        experts: usize,
        width: usize,
        layout: TableGateUpLayout,
    },
    Separate {
        gates: Vec<&'a Mat>,
        ups: Vec<&'a Mat>,
        downs: Vec<&'a Mat>,
        width: usize,
    },
}

impl PoolTableMats<'_> {
    fn as_arena_source<'a>(
        &'a self,
        hidden: usize,
        pinned: Option<&'a PinnedStackedExperts>,
    ) -> ArenaSource<'a> {
        match self {
            Self::Stacked {
                gate_up,
                down,
                experts,
                width,
                layout,
            } => ArenaSource::Stacked {
                gate_up,
                down,
                experts: *experts,
                intermediate: *width,
                hidden,
                layout: *layout,
                pinned,
            },
            Self::Separate {
                gates,
                ups,
                downs,
                width,
            } => ArenaSource::Separate {
                gates,
                ups,
                downs,
                intermediate: *width,
                hidden,
            },
        }
    }
}

/// Pulls the level-table expert matrices (stacked or separate) out of a host
/// MoE layer, rejecting anything the device pool cannot stream.
fn pool_table_mats(moe: &MoELayer, hidden: usize) -> Result<PoolTableMats<'_>, DeviceError> {
    if hidden == 0 {
        return Err(shape("expert pool", "empty hidden dimension"));
    }
    match &moe.experts {
        MoEExperts::Stacked(stacked) => {
            let (StackedMat::Quant(gate_up), StackedMat::Quant(down)) =
                (&stacked.gate_up, &stacked.down)
            else {
                return Err(shape("expert pool", "requires level-table experts"));
            };
            let experts = stacked.experts;
            let width = stacked.intermediate;
            if experts == 0
                || width == 0
                || gate_up.rows != experts * 2 * width
                || gate_up.cols != hidden
                || down.rows != experts * hidden
                || down.cols != width
                || table_mat_regions(gate_up).is_err()
                || table_mat_regions(down).is_err()
            {
                return Err(shape("expert pool", "unexpected expert matrix shape"));
            }
            let layout = match stacked.rows {
                StackedRows::Interleaved => TableGateUpLayout::Interleaved,
                StackedRows::Halves => TableGateUpLayout::Halves,
            };
            Ok(PoolTableMats::Stacked {
                gate_up,
                down,
                experts,
                width,
                layout,
            })
        }
        MoEExperts::Separate(list) => {
            let experts = list.len();
            if experts == 0 {
                return Err(shape("expert pool", "empty separate expert list"));
            }
            let width = list[0].up.rows();
            if width == 0 {
                return Err(shape("expert pool", "empty separate expert width"));
            }
            let mut gates = Vec::with_capacity(experts);
            let mut ups = Vec::with_capacity(experts);
            let mut downs = Vec::with_capacity(experts);
            let mut gu_rht64: Option<bool> = None;
            let mut dn_rht64: Option<bool> = None;
            for expert in list {
                let gate = raw_table_mat(&expert.gate)?;
                let up = raw_table_mat(&expert.up)?;
                let down = raw_table_mat(&expert.down)?;
                if gate.rows != width
                    || gate.cols != hidden
                    || up.rows != width
                    || up.cols != hidden
                    || down.rows != hidden
                    || down.cols != width
                {
                    return Err(shape(
                        "expert pool",
                        "unexpected separate expert matrix shape",
                    ));
                }
                let g_reg = table_mat_regions(gate)?;
                let u_reg = table_mat_regions(up)?;
                let d_reg = table_mat_regions(down)?;
                if g_reg.format.wants_rht64() != u_reg.format.wants_rht64() {
                    return Err(shape("expert pool", "gate and up RHT-64 basis mismatch"));
                }
                if *gu_rht64.get_or_insert(g_reg.format.wants_rht64()) != g_reg.format.wants_rht64()
                    || *dn_rht64.get_or_insert(d_reg.format.wants_rht64())
                        != d_reg.format.wants_rht64()
                {
                    return Err(shape("expert pool", "mixed RHT-64 and spatial experts"));
                }
                gates.push(gate);
                ups.push(up);
                downs.push(down);
            }
            Ok(PoolTableMats::Separate {
                gates,
                ups,
                downs,
                width,
            })
        }
    }
}

fn finish_cold_cpu_probe(
    cold_stage: Option<&mut ColdExpertStageSlot>,
    action: ColdStageAction,
    can_try_cold_table: bool,
    probe_t0: Option<std::time::Instant>,
) {
    if can_try_cold_table
        && matches!(action, ColdStageAction::Cpu | ColdStageAction::CpuProbe)
        && let Some(slot) = cold_stage
    {
        let elapsed_ns = probe_t0.map_or(0, |t0| {
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
        });
        slot.record_cpu(elapsed_ns);
    }
}

/// Attempts to stage and execute non-zero stacked routed experts on the GPU
/// via `cold_stage`, returning `(executed, action)` where `executed` is `true`
/// if the GPU kernel wrote (or accumulated) their outputs into `proj`.
#[allow(clippy::too_many_arguments)]
fn try_run_cold_stage_stacked(
    cuda: &Cuda,
    block: &MoELayer,
    hidden: usize,
    top_k: usize,
    indices: &[usize],
    weights: &[f32],
    norm: &DeviceBuffer,
    proj: &mut DeviceBuffer,
    accumulate: bool,
    pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    cold_stage: Option<&mut ColdExpertStageSlot>,
    pool_scratch: Option<&mut TableRoutedScratch>,
    lazy_scratch: Option<&mut Option<TableRoutedScratch>>,
) -> Result<(bool, ColdStageAction), DeviceError> {
    let Some(slot) = cold_stage else {
        return Ok((false, ColdStageAction::Cpu));
    };
    let action = slot.next_action();
    if matches!(action, ColdStageAction::Cpu | ColdStageAction::CpuProbe) {
        return Ok((false, action));
    }
    let Ok(PoolTableMats::Stacked {
        gate_up: gu_mat,
        down: dn_mat,
        experts: stacked_experts,
        width,
        layout,
    }) = pool_table_mats(block, hidden)
    else {
        return Ok((false, action));
    };
    let mut cold_ids = [0usize; MAX_ROUTED_TOP_K];
    let mut cold_ws = [0.0f32; MAX_ROUTED_TOP_K];
    let mut cold_len = 0usize;
    for s in 0..top_k {
        if weights[s] != 0.0 && cold_len < MAX_ROUTED_TOP_K {
            cold_ids[cold_len] = indices[s];
            cold_ws[cold_len] = weights[s];
            cold_len += 1;
        }
    }
    if cold_len == 0 || top_k > stacked_experts {
        return Ok((false, action));
    }
    let need_new = slot.stage.as_ref().is_none_or(|st| {
        !st.matches_stacked(
            gu_mat,
            dn_mat,
            stacked_experts,
            width,
            hidden,
            layout,
            top_k,
        )
    });
    if need_new {
        match crate::moe::TableColdExpertStage::new_stacked(
            cuda,
            gu_mat,
            dn_mat,
            stacked_experts,
            width,
            hidden,
            layout,
            top_k,
        ) {
            Ok(st) => slot.stage = Some(st),
            Err(_) => {
                slot.record_gpu_failed();
                return Ok((false, ColdStageAction::Cpu));
            }
        }
    }
    let Some(st) = slot.stage.as_mut() else {
        return Ok((false, action));
    };
    let scratch = if let Some(scratch) = pool_scratch {
        scratch
    } else if let Some(slot_scratch) = lazy_scratch {
        if slot_scratch.is_none() {
            *slot_scratch = Some(TableRoutedScratch::new(
                cuda,
                stacked_experts,
                top_k,
                width,
                hidden,
            )?);
        }
        slot_scratch.as_mut().expect("cold_scratch initialized")
    } else {
        return Ok((false, action));
    };
    let elapsed_ns = if action == ColdStageAction::GpuProbe {
        // Sync before and after the call so the probe measures true PCIe
        // staging plus GPU kernel execution, not async enqueue latency.
        cuda.synchronize()?;
        let t0 = std::time::Instant::now();
        st.run_cold_stacked(
            cuda,
            gu_mat,
            dn_mat,
            &cold_ids[..cold_len],
            &cold_ws[..cold_len],
            top_k,
            norm,
            routed_activation(block.activation),
            scratch,
            proj,
            accumulate,
            pre_quant,
        )?;
        cuda.synchronize()?;
        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    } else {
        st.run_cold_stacked(
            cuda,
            gu_mat,
            dn_mat,
            &cold_ids[..cold_len],
            &cold_ws[..cold_len],
            top_k,
            norm,
            routed_activation(block.activation),
            scratch,
            proj,
            accumulate,
            pre_quant,
        )?;
        0
    };
    slot.record_gpu(elapsed_ns);
    Ok((true, action))
}

fn native_cold_stage_env_enabled() -> bool {
    std::env::var("MANTLE_CUDA_NATIVE_COLD_STAGE")
        .ok()
        .is_some_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
        })
}

/// Extracted stacked native (`NVFP4` / `MXFP8`) expert matrices eligible for
/// wave-staged GPU execution.
struct PoolNativeMats<'a> {
    gate_up: &'a mantle_engine::model::NativeExpertMat,
    down: &'a mantle_engine::model::NativeExpertMat,
    experts: usize,
    width: usize,
    layout: TableGateUpLayout,
}

/// Pulls stacked native expert matrices supported by the GPU routed/grouped
/// kernels (`NVFP4` and `MXFP8`), rejecting unsupported formats (such as
/// `MXFP4`) so callers fall back cleanly to CPU.
fn pool_native_mats(moe: &MoELayer, hidden: usize) -> Result<PoolNativeMats<'_>, DeviceError> {
    if hidden == 0 {
        return Err(shape("native expert pool", "empty hidden dimension"));
    }
    let MoEExperts::Stacked(stacked) = &moe.experts else {
        return Err(shape(
            "native expert pool",
            "requires stacked native experts",
        ));
    };
    let (StackedMat::Native(gate_up), StackedMat::Native(down)) = (&stacked.gate_up, &stacked.down)
    else {
        return Err(shape(
            "native expert pool",
            "requires native stacked experts",
        ));
    };
    let format = gate_up.layout.format;
    if format != down.layout.format {
        return Err(shape(
            "native expert pool",
            "gate_up and down format mismatch",
        ));
    }
    if !matches!(format, mcf::ExpertFormat::NvFp4 | mcf::ExpertFormat::MxFp8) {
        return Err(shape(
            "native expert pool",
            "format not supported by GPU routed native kernels",
        ));
    }
    let experts = stacked.experts;
    let width = stacked.intermediate;
    if experts == 0
        || width == 0
        || gate_up.layout.experts != experts
        || down.layout.experts != experts
        || gate_up.layout.rows != 2 * width
        || gate_up.layout.cols != hidden
        || down.layout.rows != hidden
        || down.layout.cols != width
    {
        return Err(shape(
            "native expert pool",
            "unexpected native expert shape",
        ));
    }
    let layout = match stacked.rows {
        StackedRows::Interleaved => TableGateUpLayout::Interleaved,
        StackedRows::Halves => TableGateUpLayout::Halves,
    };
    Ok(PoolNativeMats {
        gate_up,
        down,
        experts,
        width,
        layout,
    })
}

/// Attempts to stage and execute non-zero stacked native (`NVFP4` / `MXFP8`)
/// routed experts on the GPU during single-token decode.
#[allow(clippy::too_many_arguments)]
fn try_run_native_cold_stage_decode(
    cuda: &Cuda,
    block: &MoELayer,
    hidden: usize,
    top_k: usize,
    indices: &[usize],
    weights: &[f32],
    norm: &DeviceBuffer,
    proj: &mut DeviceBuffer,
    accumulate: bool,
    enabled: bool,
    failed: &mut bool,
    stage: &mut Option<NativeExpertStage>,
) -> Result<bool, DeviceError> {
    if !enabled || *failed {
        return Ok(false);
    }
    let Ok(mats) = pool_native_mats(block, hidden) else {
        return Ok(false);
    };
    let mut cold_ids = [0usize; MAX_ROUTED_TOP_K];
    let mut cold_ws = [0.0f32; MAX_ROUTED_TOP_K];
    let mut cold_len = 0usize;
    for s in 0..top_k {
        if weights[s] != 0.0 && cold_len < MAX_ROUTED_TOP_K {
            cold_ids[cold_len] = indices[s];
            cold_ws[cold_len] = weights[s];
            cold_len += 1;
        }
    }
    if cold_len == 0 || top_k > mats.experts {
        return Ok(false);
    }
    let single_bytes = native_single_expert_bytes(&mats.gate_up.layout, &mats.down.layout);
    let cap = (DEFAULT_NATIVE_DECODE_STAGE_BYTES / single_bytes.max(1)).clamp(1, top_k);
    let need_new = stage
        .as_ref()
        .is_none_or(|st| !st.matches(&mats.gate_up.layout, &mats.down.layout, cap));
    if need_new {
        match NativeExpertStage::new(cuda, &mats.gate_up.layout, &mats.down.layout, cap) {
            Ok(st) => *stage = Some(st),
            Err(_) => {
                *failed = true;
                *stage = None;
                return Ok(false);
            }
        }
    }
    let st = stage.as_mut().expect("native cold stage allocated");
    st.run_cold_decode(
        cuda,
        mats.gate_up,
        mats.down,
        &cold_ids[..cold_len],
        &cold_ws[..cold_len],
        norm,
        mats.width,
        mats.layout,
        routed_activation(block.activation),
        proj,
        accumulate,
    )?;
    Ok(true)
}

/// Whether a host-routed layer can stream its experts through a device pool.
/// Layers with a shared expert are eligible once the shared expert is resident
/// on the device so the GPU stream can accumulate routed outputs onto it.
pub(super) fn supports_expert_pool(moe: &MoELayer, hidden: usize, shared_on_device: bool) -> bool {
    (moe.shared.is_none() || shared_on_device)
        && supports_device_host_router(moe, hidden)
        && pool_table_mats(moe, hidden).is_ok()
}

/// Planned device bytes and tensor count of a pooled host-routed layer.
pub(super) fn planned_host_pool_bytes(
    moe: &MoELayer,
    hidden: usize,
    shared_on_device: bool,
    cap: usize,
) -> Result<(usize, usize), DeviceError> {
    if !supports_expert_pool(moe, hidden, shared_on_device) {
        return Ok((0, 0));
    }
    let (table, table_tensors, experts, width) = match pool_table_mats(moe, hidden)? {
        PoolTableMats::Stacked {
            gate_up,
            down,
            experts,
            width,
            ..
        } => (
            TableExpertPool::planned_bytes(gate_up, down, experts, width, hidden, cap)?,
            6,
            experts,
            width,
        ),
        PoolTableMats::Separate {
            gates,
            ups,
            downs,
            width,
        } => {
            let experts = gates.len();
            (
                TableExpertPool::planned_separate_bytes(&gates, &ups, &downs, width, hidden, cap)?,
                9,
                experts,
                width,
            )
        }
    };
    let router = router_planned_bytes(moe, experts, hidden);
    let bias = if moe.expert_bias.is_empty() {
        0
    } else {
        moe.expert_bias.len() * 4
    };
    let scratch = TableRoutedScratch::planned_bytes(experts, moe.top_k, width, hidden);
    let tensors = table_tensors + 1 + usize::from(!moe.expert_bias.is_empty()) + 8;
    Ok((table + router + bias + scratch, tensors))
}

pub(super) fn ensure_pinned_batch_buffers(
    cuda: &Cuda,
    xs: &mut Option<PinnedBuffer>,
    ys: &mut Option<PinnedBuffer>,
    h2d_event: Option<&StreamEvent>,
    h2d_pending: &mut bool,
    elems: usize,
) -> Result<(), CudaError> {
    let need_grow =
        xs.as_ref().is_none_or(|b| b.len() < elems) || ys.as_ref().is_none_or(|b| b.len() < elems);
    if need_grow {
        if *h2d_pending {
            if let Some(event) = h2d_event {
                event.synchronize()?;
            }
            *h2d_pending = false;
        }
        *xs = Some(cuda.alloc_pinned_f32(elems)?);
        *ys = Some(cuda.alloc_pinned_f32(elems)?);
    }
    Ok(())
}

/// A routed (mixture-of-experts) FFN whose router and experts stay in host
/// memory, mapped from the container, and run through the engine's
/// [`moe_block`] on the CPU.
///
/// Transfers stage through page-locked host memory ([`PinnedBuffer`]). When the
/// layer has an eligible shared expert that fits the VRAM budget, the shared
/// expert stays resident on the device (`gpu_shared`) and executes concurrently
/// on the GPU stream while the CPU evaluates the routed experts, then the two
/// outputs are summed on the device.
pub(super) struct HostRoutedFfn {
    pub(super) block: MoELayer,
    pub(super) hidden: usize,
    pub(super) gpu_router: Option<DeviceHostRouter>,
    pub(super) gpu_shared: Option<DeviceSharedFfn>,
    pub(super) pool: Option<HostExpertPool>,
    /// Lazily allocated scratch for running stacked cold experts on the GPU
    /// when `pool` is absent (unpooled host-routed layers).
    pub(super) cold_scratch: Option<TableRoutedScratch>,
    /// Lazily allocated wave staging bank for single-token native (`NVFP4` /
    /// `MXFP8`) cold-expert GPU execution.
    pub(super) native_cold_stage: Option<NativeExpertStage>,
    pub(super) native_cold_stage_enabled: bool,
    pub(super) native_cold_stage_failed: bool,
    pub(super) pinned_experts: Option<PinnedStackedExperts>,
    /// Rates a streamed batch splits its experts between the CPU and the
    /// shared arena when experts are unpinned.
    pub(super) split_rates: SplitRates,
    /// Rates a streamed batch splits its experts when direct page-locked DMA
    /// is active.
    pub(super) pinned_split_rates: SplitRates,
    pub(super) q8_capture: Option<q8_capture::Experts>,
    pub(super) routed_out: Option<DeviceBuffer>,
    pub(super) pinned_in: PinnedBuffer,
    pub(super) pinned_out: PinnedBuffer,
    pub(super) batch_xs: Option<PinnedBuffer>,
    pub(super) batch_ys: Option<PinnedBuffer>,
    pub(super) d2h_event: StreamEvent,
    pub(super) h2d_event: StreamEvent,
    pub(super) h2d_pending: bool,
    pub(super) logits: Vec<f32>,
    pub(super) indices: Vec<usize>,
    pub(super) weights: Vec<f32>,
    pub(super) gate_up: Vec<f32>,
    pub(super) act: Vec<f32>,
    pub(super) expert_out: Vec<f32>,
    pub(super) up: Vec<f32>,
    pub(super) gate: Vec<f32>,
    pub(super) quant_q16: Vec<i16>,
    pub(super) quant_scales: Vec<f32>,
    /// Reusable `(expert, row, weight)` buffer for GPU-prerouted host batches.
    batch_selections: Vec<(usize, usize, f32)>,
}

impl Drop for HostRoutedFfn {
    fn drop(&mut self) {
        drop_pending_h2d(Some(&self.h2d_event), &mut self.h2d_pending);
    }
}

impl HostRoutedFfn {
    pub(super) fn new(
        cuda: &Cuda,
        mut block: MoELayer,
        hidden: usize,
        router_on_device: bool,
        shared_on_device: bool,
        pool_experts: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let pool = HostExpertPool::new(cuda, &block, hidden, shared_on_device, pool_experts)?;
        let gpu_router = if router_on_device && pool.is_none() {
            Some(DeviceHostRouter::from_moe(cuda, &block, hidden)?)
        } else {
            None
        };
        let pinned_experts = if (pool.is_some() || gpu_router.is_some())
            && (block.shared.is_none() || shared_on_device)
            && let Ok(PoolTableMats::Stacked {
                gate_up,
                down,
                experts,
                width,
                ..
            }) = pool_table_mats(&block, hidden)
        {
            PinnedStackedExperts::try_new(gate_up, down, experts, width, hidden)
        } else {
            None
        };
        let gpu_shared = if shared_on_device {
            let shared = block.shared.take().ok_or_else(|| {
                shape(
                    "host routed FFN",
                    "shared expert requested on device but absent from layer",
                )
            })?;
            Some(DeviceSharedFfn::from_shared(cuda, &shared, hidden, cache)?)
        } else {
            None
        };
        let routed_out = if shared_on_device || pool.is_some() {
            Some(cuda.alloc_f32(hidden)?)
        } else {
            None
        };
        let (intermediate, gate_up_len) = moe_scratch_widths(&block);
        // Every matrix the block reads has `hidden` or `intermediate` columns,
        // so this many 32-element activation blocks covers the widest.
        let quant_blocks = hidden.max(intermediate).div_ceil(32).max(1);
        let experts = block.experts.len();
        let top_k = block.top_k;
        let pinned_in_words = if gpu_router.is_some() || pool.is_some() {
            hidden + 2 * top_k
        } else {
            hidden
        };
        Ok(Self {
            hidden,
            gpu_router,
            gpu_shared,
            pool,
            cold_scratch: None,
            native_cold_stage: None,
            native_cold_stage_enabled: native_cold_stage_env_enabled(),
            native_cold_stage_failed: false,
            pinned_experts,
            split_rates: SplitRates::for_current_host(),
            pinned_split_rates: SplitRates::for_current_host_pinned(),
            q8_capture: None,
            routed_out,
            pinned_in: cuda.alloc_pinned_f32(pinned_in_words)?,
            pinned_out: cuda.alloc_pinned_f32(hidden)?,
            batch_xs: None,
            batch_ys: None,
            d2h_event: StreamEvent::new(cuda)?,
            h2d_event: StreamEvent::new(cuda)?,
            h2d_pending: false,
            logits: vec![0.0; experts],
            indices: vec![0; top_k],
            weights: vec![0.0; top_k],
            gate_up: vec![0.0; gate_up_len],
            act: vec![0.0; intermediate],
            expert_out: vec![0.0; hidden],
            up: vec![0.0; intermediate],
            gate: vec![0.0; intermediate],
            quant_q16: vec![0; quant_blocks * 32],
            quant_scales: vec![0.0; quant_blocks],
            batch_selections: Vec::new(),
            block,
        })
    }

    /// True when this host-routed layer can stream its experts through the
    /// shared ping-pong prefill arena (device router present, no host-only
    /// shared expert, and level-table expert weights).
    pub(super) fn can_stream_arena(&self) -> bool {
        self.q8_capture.is_none()
            && self.block.shared.is_none()
            && (self.pool.is_some() || self.gpu_router.is_some())
            && pool_table_mats(&self.block, self.hidden).is_ok()
    }

    /// Returns `(experts, top_k, intermediate, hidden, single_expert_bytes)`
    /// for layers eligible to stream through the shared prefill arena.
    pub(super) fn arena_stream_info(&self) -> Option<(usize, usize, usize, usize, usize)> {
        if !self.can_stream_arena() {
            return None;
        }
        let mats = pool_table_mats(&self.block, self.hidden).ok()?;
        let source = mats.as_arena_source(self.hidden, None);
        let single_expert_bytes = source.single_expert_bytes().ok()?;
        Some((
            source.experts(),
            self.block.top_k,
            source.intermediate(),
            source.hidden(),
            single_expert_bytes,
        ))
    }

    /// True when a batch of `n` rows should skip shared-arena PCIe streaming
    /// and run purely on the host (using the resident GPU router when present).
    pub(super) fn prefers_host_only_batch(&self, n: usize, bank_bytes: usize) -> bool {
        let Some(info) = self.arena_stream_info() else {
            return false;
        };
        self.prefers_host_only_for_info(n, bank_bytes, info)
    }

    fn prefers_host_only_for_info(
        &self,
        n: usize,
        bank_bytes: usize,
        info: (usize, usize, usize, usize, usize),
    ) -> bool {
        if !moe_routed_rows_supported(&self.block) {
            return false;
        }
        let (experts, top_k, width, hidden, expert_bytes) = info;
        let active_rates = if self.pinned_experts.is_some() {
            self.pinned_split_rates
        } else {
            self.split_rates
        };
        let check_cap = (bank_bytes / expert_bytes.max(1)).clamp(1, experts);
        should_prefer_host_only_batch(
            n,
            experts,
            top_k,
            expert_bytes,
            3 * hidden * width,
            check_cap,
            &active_rates,
        )
    }

    pub(super) fn pinned_byte_len(&self) -> usize {
        self.pinned_experts
            .as_ref()
            .map_or(0, |p| p.layout().total_bytes)
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.gpu_router
            .as_ref()
            .map_or(0, DeviceHostRouter::aux_byte_len)
            + self
                .gpu_shared
                .as_ref()
                .map_or(0, DeviceSharedFfn::aux_byte_len)
            + self.pool.as_ref().map_or(0, HostExpertPool::byte_len)
            + self
                .cold_scratch
                .as_ref()
                .map_or(0, TableRoutedScratch::byte_len)
            + self
                .native_cold_stage
                .as_ref()
                .map_or(0, NativeExpertStage::byte_len)
            + self.routed_out.as_ref().map_or(0, DeviceBuffer::byte_len)
    }

    /// Runs the block on `norm` and writes its output into `proj`, overlapping
    /// the GPU-resident shared expert with CPU routed experts when resident.
    #[cfg(test)]
    pub(super) fn run_with_shared(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.run_inner(cuda, Some((blas, mode)), norm, proj, None, None)
    }

    /// Runs the block on `norm`, reusing pre-quantized `int8` blocks from the
    /// preceding fused norm for the GPU shared expert and pooled GPU experts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_shared_ready(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        cold_stage: Option<&mut ColdExpertStageSlot>,
    ) -> Result<(), DeviceError> {
        self.run_inner(cuda, Some((blas, mode)), norm, proj, pre_quant, cold_stage)
    }

    pub(super) fn run_inner(
        &mut self,
        cuda: &Cuda,
        shared_ctx: Option<(&Blas, Int8Decode)>,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        mut cold_stage: Option<&mut ColdExpertStageSlot>,
    ) -> Result<(), DeviceError> {
        if self.pool.is_some() {
            return self.run_pooled(cuda, shared_ctx, norm, proj, pre_quant, cold_stage);
        }
        use mantle_engine::profile::host_moe;
        let d2h_enq = host_moe::scope(host_moe::Phase::D2hEnqueue);
        norm.download_f32_into_pinned(cuda, &mut self.pinned_in, self.hidden)?;
        let blas_opt = shared_ctx.map(|(blas, _)| blas);
        let routed_on_gpu = if self.q8_capture.is_none()
            && let Some(router) = &mut self.gpu_router
            && router.can_run(blas_opt)
        {
            router.run_and_stage(cuda, blas_opt, norm, &mut self.pinned_in, self.hidden)?;
            true
        } else {
            false
        };
        self.d2h_event.record(cuda)?;
        let has_gpu_shared = if let Some(shared) = &mut self.gpu_shared {
            let (blas, mode) = shared_ctx.ok_or_else(|| {
                shape(
                    "host routed FFN",
                    "GPU shared expert requires cuBLAS context",
                )
            })?;
            shared.run(cuda, blas, mode, norm, proj, pre_quant)?;
            true
        } else {
            false
        };
        drop(d2h_enq);
        mantle_kernels::parallel::prewake_moe_pool();
        // Wait only for the D2H copies (`norm` + device routing selection); GPU
        // shared expert continues concurrently on the stream while CPU computes
        // routed experts.
        {
            let _wait = host_moe::scope(host_moe::Phase::D2hWait);
            self.d2h_event.synchronize()?;
        }
        let _host_total = host_moe::scope(host_moe::Phase::HostTotal);
        let pinned_in = self.pinned_in.as_slice();
        if let Some((name, _)) = self
            .gpu_shared
            .as_ref()
            .and_then(|s| s.output_gate.as_ref())
        {
            mantle_engine::taps::record_batch(name, pinned_in, 1, self.hidden);
        }
        if routed_on_gpu {
            mantle_engine::taps::record_batch(self.block.router.name(), pinned_in, 1, self.hidden);
            let top_k = self.block.top_k;
            let experts = self.block.experts.len();
            let staged_weights = &pinned_in[self.hidden..self.hidden + top_k];
            let staged_indices = &pinned_in[self.hidden + top_k..self.hidden + 2 * top_k];
            for slot in 0..top_k {
                let raw_idx = staged_indices[slot].to_bits() as i32;
                let w = staged_weights[slot];
                if raw_idx >= 0 && (raw_idx as usize) < experts && w != 0.0 {
                    self.indices[slot] = raw_idx as usize;
                    self.weights[slot] = w;
                } else {
                    self.indices[slot] = 0;
                    self.weights[slot] = 0.0;
                }
            }
        }
        let mut cold_action = ColdStageAction::Cpu;
        let can_try_cold_table = self.q8_capture.is_none()
            && routed_on_gpu
            && matches!(
                pool_table_mats(&self.block, self.hidden),
                Ok(PoolTableMats::Stacked { .. })
            );
        let ran_cold_on_gpu = if self.q8_capture.is_none() && routed_on_gpu {
            let top_k = self.block.top_k;
            let (ran_table, action) = try_run_cold_stage_stacked(
                cuda,
                &self.block,
                self.hidden,
                top_k,
                &self.indices,
                &self.weights,
                norm,
                proj,
                has_gpu_shared,
                pre_quant,
                cold_stage.as_deref_mut(),
                None,
                Some(&mut self.cold_scratch),
            )?;
            cold_action = action;
            if ran_table {
                true
            } else {
                try_run_native_cold_stage_decode(
                    cuda,
                    &self.block,
                    self.hidden,
                    top_k,
                    &self.indices,
                    &self.weights,
                    norm,
                    proj,
                    has_gpu_shared,
                    self.native_cold_stage_enabled,
                    &mut self.native_cold_stage_failed,
                    &mut self.native_cold_stage,
                )?
            }
        } else {
            false
        };
        if !ran_cold_on_gpu {
            let mut scratch = MoeScratch {
                logits: &mut self.logits,
                indices: &mut self.indices,
                weights: &mut self.weights,
                out: self.pinned_out.as_mut_slice(),
                gate_up: &mut self.gate_up,
                act: &mut self.act,
                expert_out: &mut self.expert_out,
                up: &mut self.up,
                gate: &mut self.gate,
            };
            let x = &pinned_in[..self.hidden];
            let probe_t0 = (can_try_cold_table && cold_action == ColdStageAction::CpuProbe)
                .then(std::time::Instant::now);
            let res = if let Some(q8) = &self.q8_capture {
                q8.run(cuda, &self.block, x, scratch.out)
            } else if routed_on_gpu {
                moe_block_prerouted(
                    &self.block,
                    self.hidden,
                    x,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                    &mut scratch,
                )
            } else {
                moe_block(
                    &self.block,
                    self.hidden,
                    x,
                    &mut self.quant_q16,
                    &mut self.quant_scales,
                    &mut scratch,
                )
            };
            res.map_err(|error| DeviceError::Shape {
                tensor: "host routed FFN".to_string(),
                message: error.to_string(),
            })?;
            finish_cold_cpu_probe(cold_stage, cold_action, can_try_cold_table, probe_t0);
            let _h2d = host_moe::scope(host_moe::Phase::H2dEnqueue);
            if has_gpu_shared {
                let routed_out = self
                    .routed_out
                    .as_ref()
                    .ok_or_else(|| shape("host routed FFN", "missing device routed_out buffer"))?;
                routed_out.upload_f32_from_pinned(cuda, &self.pinned_out, self.hidden)?;
                self.h2d_event.record(cuda)?;
                self.h2d_pending = true;
                add_vectors_n(cuda, proj, routed_out, self.hidden)?;
            } else {
                proj.upload_f32_from_pinned(cuda, &self.pinned_out, self.hidden)?;
                self.h2d_event.record(cuda)?;
                self.h2d_pending = true;
            }
        }
        Ok(())
    }

    /// Runs one token with the expert pool: route on the device, mask cold
    /// experts on the GPU and launch resident hot experts immediately (before
    /// CPU sync so GPU work overlaps CPU dispatch), run any cold misses on CPU,
    /// and add the partial result.
    fn run_pooled(
        &mut self,
        cuda: &Cuda,
        shared_ctx: Option<(&Blas, Int8Decode)>,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        mut cold_stage: Option<&mut ColdExpertStageSlot>,
    ) -> Result<(), DeviceError> {
        use mantle_engine::profile::host_moe;
        let hidden = self.hidden;
        let Self {
            block,
            gpu_shared,
            pool,
            pinned_in,
            pinned_out,
            d2h_event,
            h2d_event,
            h2d_pending,
            routed_out,
            logits,
            indices,
            weights,
            gate_up,
            act,
            expert_out,
            up,
            gate,
            quant_q16,
            quant_scales,
            ..
        } = self;
        let pool = pool.as_mut().expect("pooled run requires a pool");
        let top_k = block.top_k;
        let experts = block.experts.len();
        let run_gpu = seed_hot_set_if_needed(cuda, block, hidden, pool)?;
        let d2h_enq = host_moe::scope(host_moe::Phase::D2hEnqueue);
        norm.download_f32_into_pinned(cuda, pinned_in, hidden)?;
        let blas_opt = shared_ctx.map(|(blas, _)| blas);
        let (scratch_logits, scratch_indices, scratch_weights) = pool.scratch.routing_buffers();
        route_single_token(
            cuda,
            blas_opt,
            norm,
            &pool.router,
            pool.bias.as_ref(),
            pool.bias_len,
            experts,
            hidden,
            top_k,
            block.route_scale,
            block.norm_eps,
            block.router_score,
            scratch_logits,
            scratch_indices,
            scratch_weights,
        )?;
        scratch_weights.download_words_into_pinned_at(cuda, pinned_in, hidden, top_k)?;
        scratch_indices.download_words_into_pinned_at(cuda, pinned_in, hidden + top_k, top_k)?;
        d2h_event.record(cuda)?;
        let has_gpu_shared = if let Some(shared) = gpu_shared {
            let (blas, mode) = shared_ctx.ok_or_else(|| {
                shape(
                    "host routed FFN",
                    "GPU shared expert requires cuBLAS context",
                )
            })?;
            shared.run(cuda, blas, mode, norm, proj, pre_quant)?;
            true
        } else {
            false
        };
        if run_gpu {
            let (_, scratch_indices, scratch_weights) = pool.scratch.routing_buffers();
            pool.table
                .mask_resident_routing(cuda, scratch_indices, scratch_weights, top_k)?;
            routed_table_ffn_prerouted(
                cuda,
                norm,
                pool.table.layout(),
                top_k,
                routed_activation(block.activation),
                &mut pool.scratch,
                proj,
                has_gpu_shared,
                pre_quant,
            )?;
        }
        drop(d2h_enq);
        if !run_gpu || pool.last_had_cpu {
            mantle_kernels::parallel::prewake_moe_pool();
        }
        {
            let _wait = host_moe::scope(host_moe::Phase::D2hWait);
            d2h_event.synchronize()?;
        }
        let _host_total = host_moe::scope(host_moe::Phase::HostTotal);
        let staged = pinned_in.as_slice();
        pool.routed_hits.clear();
        let mut any_cpu = false;
        for slot in 0..top_k {
            let raw_idx = staged[hidden + top_k + slot].to_bits() as i32;
            let weight = staged[hidden + slot];
            let valid = raw_idx >= 0 && (raw_idx as usize) < experts && weight != 0.0;
            let expert = usize::try_from(raw_idx).unwrap_or(0);
            if valid {
                pool.routed_hits.push(expert);
            }
            if valid && run_gpu && pool.table.is_resident(expert) {
                indices[slot] = 0;
                weights[slot] = 0.0;
                pool.gpu_slots += 1;
            } else {
                indices[slot] = if valid { expert } else { 0 };
                weights[slot] = if valid { weight } else { 0.0 };
                any_cpu |= valid;
                if valid {
                    pool.cpu_slots += 1;
                }
            }
        }
        pool.last_had_cpu = any_cpu;
        let has_gpu_partial = run_gpu || has_gpu_shared;
        let mut cold_action = ColdStageAction::Cpu;
        let can_try_cold_table = any_cpu
            && matches!(
                pool_table_mats(block, hidden),
                Ok(PoolTableMats::Stacked { .. })
            );
        let ran_cold_on_gpu = if any_cpu {
            let (ran, action) = try_run_cold_stage_stacked(
                cuda,
                block,
                hidden,
                top_k,
                indices,
                weights,
                norm,
                proj,
                has_gpu_partial,
                pre_quant,
                cold_stage.as_deref_mut(),
                Some(&mut pool.scratch),
                None,
            )?;
            cold_action = action;
            ran
        } else {
            false
        };
        let run_cpu = !ran_cold_on_gpu && (!has_gpu_partial || any_cpu);
        if run_cpu {
            let probe_t0 = (can_try_cold_table && cold_action == ColdStageAction::CpuProbe)
                .then(std::time::Instant::now);
            let mut scratch = MoeScratch {
                logits,
                indices,
                weights,
                out: pinned_out.as_mut_slice(),
                gate_up,
                act,
                expert_out,
                up,
                gate,
            };
            moe_block_prerouted(
                block,
                hidden,
                &staged[..hidden],
                quant_q16,
                quant_scales,
                &mut scratch,
            )
            .map_err(|error| DeviceError::Shape {
                tensor: "host routed FFN".to_string(),
                message: error.to_string(),
            })?;
            finish_cold_cpu_probe(cold_stage, cold_action, can_try_cold_table, probe_t0);
        }
        if !ran_cold_on_gpu {
            let _h2d = host_moe::scope(host_moe::Phase::H2dEnqueue);
            if has_gpu_partial && any_cpu {
                let routed_out = routed_out
                    .as_ref()
                    .ok_or_else(|| shape("host routed FFN", "missing device routed_out buffer"))?;
                routed_out.upload_f32_from_pinned(cuda, pinned_out, hidden)?;
                h2d_event.record(cuda)?;
                *h2d_pending = true;
                add_vectors_n(cuda, proj, routed_out, hidden)?;
            } else if !has_gpu_partial {
                proj.upload_f32_from_pinned(cuda, pinned_out, hidden)?;
                h2d_event.record(cuda)?;
                *h2d_pending = true;
            }
        }
        let was_hot = pool.table.is_hot();
        pool.tracker
            .record_decode_step(&pool.routed_hits, &mut pool.counts);
        if let Some(next_hot) = pool.tracker.plan_migration(&pool.routed_hits, was_hot) {
            upload_hot_set(cuda, block, hidden, pool, &next_hot, was_hot)?;
        }
        Ok(())
    }

    /// Runs the routed block across `n` rows, streaming experts through the
    /// shared ping-pong prefill arena when `stream` is set and a device router
    /// is available (both pooled and router-only host-table layers), leaving
    /// any warm decode hot pool untouched; on small non-stream verify blocks
    /// (`--mtp` / `--lookup`) serves hot experts from the device pool without
    /// evicting it; otherwise falls back to the CPU path.
    pub(super) fn run_batch_streamed(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
        stream: bool,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        let Some(info) = self.arena_stream_info() else {
            return self.run_batch_with_shared(gemm, moe_scratch, norm, proj, n);
        };
        let mut is_hot = self.pool.as_ref().is_some_and(|p| p.table.is_hot());
        // Seed the hot expert pool before the first small non-stream batch
        // (such as `--mtp` or `--lookup` verification after a multi-token
        // prefill), because speculative rollback no longer routes `keep == 1`
        // through single-token `HostRoutedFfn::run`.
        if !stream
            && !is_hot
            && n <= SMALL_BATCH_DIRECT_MAX
            && let Some(pool) = self.pool.as_mut()
        {
            is_hot = seed_hot_set_if_needed(gemm.cuda, &self.block, self.hidden, pool)?;
        }
        // Serve small hot-pool batches (`n <= SMALL_BATCH_DIRECT_MAX`, e.g.
        // `--mtp` / `--lookup` verify and partial-accept replays) from the
        // resident pool without evicting it. Larger non-stream batches keep
        // the batched CPU path (`run_batch_with_shared`).
        if is_hot && n <= SMALL_BATCH_DIRECT_MAX {
            return self.run_batch_pooled_hot(gemm, moe_scratch, norm, proj, n);
        }
        if !stream {
            return self.run_batch_with_shared(gemm, moe_scratch, norm, proj, n);
        }
        let active_rates = if self.pinned_experts.is_some() {
            self.pinned_split_rates
        } else {
            self.split_rates
        };
        let bank_bytes = moe_scratch
            .table
            .arena_bank_bytes()
            .unwrap_or(DEFAULT_ARENA_BANK_BYTES);
        if self.prefers_host_only_for_info(n, bank_bytes, info) {
            return self.run_batch_with_shared(gemm, moe_scratch, norm, proj, n);
        }
        let hidden = self.hidden;
        let cuda = gemm.cuda;
        let Self {
            block,
            gpu_router,
            gpu_shared,
            pool,
            pinned_experts,
            ..
        } = self;
        let (router, bias, bias_len) = if let Some(pool) = pool.as_ref() {
            (&pool.router, pool.bias.as_ref(), pool.bias_len)
        } else if let Some(gpu_router) = gpu_router.as_ref() {
            (
                &gpu_router.router,
                gpu_router.bias.as_ref(),
                gpu_router.bias_len,
            )
        } else {
            return Err(shape("host routed FFN", "missing device router for arena"));
        };
        let accumulate = if let Some(shared) = gpu_shared {
            shared.run_batch(gemm, &mut moe_scratch.shared, norm, proj, n)?;
            true
        } else {
            false
        };
        let mats = pool_table_mats(block, hidden)?;
        let source = mats.as_arena_source(hidden, pinned_experts.as_ref());
        let host_split = Some(HostExpertSplit {
            block: &*block,
            rates: active_rates,
        });
        let counted = routed_table_ffn_batch_arena(
            cuda,
            gemm.blas,
            norm,
            router,
            bias,
            bias_len,
            &source,
            block.top_k,
            block.route_scale,
            block.norm_eps,
            block.router_score,
            routed_activation(block.activation),
            &mut moe_scratch.table,
            proj,
            n,
            accumulate,
            host_split,
        )?;
        if let Some(pool) = pool.as_mut() {
            for (total, &served) in pool.counts.iter_mut().zip(&counted) {
                *total += served;
            }
            // Shared-arena prefill never touches `pool.table`, so any already-warm
            // decode hot set stays resident while EMA heat tracks the new batch.
            pool.tracker.record_batch(&counted, n);
        }
        Ok(())
    }

    /// Runs a small batch (`n <= SMALL_BATCH_DIRECT_MAX`) against a hot
    /// resident expert pool without evicting or migrating it. Chunks down to
    /// the scratch buffer's usable direct capacity, running one batched GPU
    /// route + async D2H + GPU shared/hot launch overlapped with CPU cold
    /// misses (one event sync per chunk, zero per-chunk heap allocations).
    fn run_batch_pooled_hot(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let hidden = self.hidden;
        let experts = self.block.experts.len();
        let top_k = self.block.top_k;
        let width = self
            .pool
            .as_ref()
            .expect("pooled batch requires a pool")
            .table
            .layout()
            .intermediate();
        let chunk_cap = moe_scratch
            .table
            .direct_cap(gemm.cuda, n, experts, top_k, width, hidden)?
            .max(1);
        let mut offset = 0usize;
        while offset < n {
            let chunk = (n - offset).min(chunk_cap);
            let norm_c = norm.view(offset * hidden, chunk * hidden)?;
            let mut proj_c = proj.view(offset * hidden, chunk * hidden)?;
            self.run_batch_pooled_hot_chunk(gemm, moe_scratch, &norm_c, &mut proj_c, chunk)?;
            offset += chunk;
        }
        Ok(())
    }

    fn run_batch_pooled_hot_chunk(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        use mantle_engine::profile::host_moe;
        let hidden = self.hidden;
        let cuda = gemm.cuda;
        let top_k = self.block.top_k;
        let elems = n * hidden;
        let total_slots = n * top_k;
        let staged_words = elems + 2 * total_slots;
        if moe_scratch.host_h2d_event.is_none() {
            moe_scratch.host_h2d_event = Some(StreamEvent::new(cuda)?);
        }
        ensure_pinned_batch_buffers(
            cuda,
            &mut moe_scratch.host_batch_xs,
            &mut moe_scratch.host_batch_ys,
            moe_scratch.host_h2d_event.as_ref(),
            &mut moe_scratch.host_h2d_pending,
            staged_words,
        )?;
        let Self {
            block,
            gpu_shared,
            pool,
            d2h_event,
            routed_out,
            logits,
            indices,
            weights,
            gate_up,
            act,
            expert_out,
            up,
            gate,
            quant_q16,
            quant_scales,
            ..
        } = self;
        let pool = pool.as_mut().expect("pooled batch requires a pool");
        let experts = block.experts.len();
        let weights_offset = elems;
        let indices_offset = elems + total_slots;

        let d2h_enq = host_moe::scope(host_moe::Phase::D2hEnqueue);
        let xs_buf = moe_scratch
            .host_batch_xs
            .as_mut()
            .expect("host_batch_xs allocated");
        norm.download_f32_into_pinned(cuda, xs_buf, elems)?;
        route_table_batch_into_pinned(
            cuda,
            gemm.blas,
            norm,
            &pool.router,
            pool.bias.as_ref(),
            pool.bias_len,
            pool.table.layout(),
            top_k,
            block.route_scale,
            block.norm_eps,
            block.router_score,
            &mut moe_scratch.table,
            n,
            xs_buf,
            weights_offset,
            indices_offset,
        )?;
        d2h_event.record(cuda)?;
        let has_gpu_shared = if let Some(shared) = gpu_shared {
            shared.run_batch(gemm, &mut moe_scratch.shared, norm, proj, n)?;
            true
        } else {
            false
        };
        routed_table_ffn_batch_masked(
            cuda,
            norm,
            &pool.table,
            top_k,
            routed_activation(block.activation),
            &mut moe_scratch.table,
            proj,
            n,
            has_gpu_shared,
        )?;
        drop(d2h_enq);
        {
            let _wait = host_moe::scope(host_moe::Phase::D2hWait);
            d2h_event.synchronize()?;
        }
        let _host_total = host_moe::scope(host_moe::Phase::HostTotal);
        let staged = moe_scratch
            .host_batch_xs
            .as_ref()
            .expect("host_batch_xs allocated")
            .as_slice();
        pool.batch_counts.fill(0);
        pool.batch_cold_selections.clear();
        let mut row_any_cpu = [false; SMALL_BATCH_DIRECT_MAX];
        let mut any_cpu = false;
        for (r, row_cpu) in row_any_cpu.iter_mut().enumerate().take(n) {
            for s in 0..top_k {
                let idx = r * top_k + s;
                let raw_idx = staged[indices_offset + idx].to_bits() as i32;
                let weight = staged[weights_offset + idx];
                let valid = raw_idx >= 0 && (raw_idx as usize) < experts && weight != 0.0;
                let expert = usize::try_from(raw_idx).unwrap_or(0);
                if valid {
                    pool.batch_counts[expert] += 1;
                }
                if valid && pool.table.is_resident(expert) {
                    pool.batch_cpu_indices[idx] = 0;
                    pool.batch_cpu_weights[idx] = 0.0;
                    pool.gpu_slots += 1;
                } else {
                    pool.batch_cpu_indices[idx] = if valid { expert } else { 0 };
                    pool.batch_cpu_weights[idx] = if valid { weight } else { 0.0 };
                    if valid {
                        pool.batch_cold_selections.push((expert, r, weight));
                        *row_cpu = true;
                        any_cpu = true;
                        pool.cpu_slots += 1;
                    }
                }
            }
        }
        let ys_buf = moe_scratch
            .host_batch_ys
            .as_mut()
            .expect("host_batch_ys allocated");
        let ys = &mut ys_buf.as_mut_slice()[..elems];
        if any_cpu {
            // Group cold misses by expert across all rows in the verify batch
            // so shared cold experts are read from host RAM once instead of
            // once per token.
            pool.batch_cold_selections
                .sort_unstable_by_key(|&(expert, row, _)| (expert, row));
            ys.fill(0.0);
            let used_grouped = moe_routed_rows(
                block,
                hidden,
                &staged[..elems],
                ys,
                &pool.batch_cold_selections,
            )
            .map_err(|error| DeviceError::Shape {
                tensor: "host routed FFN".to_string(),
                message: error.to_string(),
            })?;
            if !used_grouped {
                for (r, &has_cpu) in row_any_cpu.iter().enumerate().take(n) {
                    if !has_cpu {
                        continue;
                    }
                    let base = r * top_k;
                    indices[..top_k].copy_from_slice(&pool.batch_cpu_indices[base..base + top_k]);
                    weights[..top_k].copy_from_slice(&pool.batch_cpu_weights[base..base + top_k]);
                    let mut scratch = MoeScratch {
                        logits,
                        indices,
                        weights,
                        out: &mut ys[r * hidden..(r + 1) * hidden],
                        gate_up,
                        act,
                        expert_out,
                        up,
                        gate,
                    };
                    moe_block_prerouted(
                        block,
                        hidden,
                        &staged[r * hidden..(r + 1) * hidden],
                        quant_q16,
                        quant_scales,
                        &mut scratch,
                    )
                    .map_err(|error| DeviceError::Shape {
                        tensor: "host routed FFN".to_string(),
                        message: error.to_string(),
                    })?;
                }
            }
        }
        if any_cpu {
            let _h2d = host_moe::scope(host_moe::Phase::H2dEnqueue);
            let h2d_event = moe_scratch
                .host_h2d_event
                .as_ref()
                .expect("host_h2d_event allocated");
            let ys_ref = moe_scratch
                .host_batch_ys
                .as_ref()
                .expect("host_batch_ys allocated");
            let routed_out = routed_out
                .as_ref()
                .ok_or_else(|| shape("host routed FFN", "missing device routed_out buffer"))?;
            for (r, &has_cpu) in row_any_cpu.iter().enumerate().take(n) {
                if !has_cpu {
                    continue;
                }
                let mut proj_r = proj.view(r * hidden, hidden)?;
                routed_out.upload_f32_from_pinned_at(cuda, 0, ys_ref, r * hidden, hidden)?;
                h2d_event.record(cuda)?;
                moe_scratch.host_h2d_pending = true;
                add_vectors_n(cuda, &mut proj_r, routed_out, hidden)?;
            }
        }
        for (total, &served) in pool.counts.iter_mut().zip(&pool.batch_counts) {
            *total += served;
        }
        pool.tracker.record_batch(&pool.batch_counts, n);
        // Fill empty pool slots only (never evict during a verify block) so
        // `--mtp` and `--lookup` reach the same hot-pool coverage as decode.
        if pool.tracker.resident_hot.len() < pool.table.cap() {
            let mut next = pool.tracker.resident_hot.clone();
            let mut added = false;
            for (expert, &hits) in pool.batch_counts.iter().enumerate() {
                if next.len() >= pool.table.cap() {
                    break;
                }
                if hits > 0 && !next.contains(&expert) {
                    next.push(expert);
                    added = true;
                }
            }
            if added {
                upload_hot_set(cuda, block, hidden, pool, &next, true)?;
            }
        }
        Ok(())
    }

    /// Runs the routed block across `n` rows, streaming native (`NVFP4` /
    /// `MXFP8`) stacked experts in waves on the GPU when available, otherwise
    /// overlapping the batched GPU shared expert with CPU `moe_block_seq`.
    pub(super) fn run_batch_with_shared(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        if n > 1
            && self.q8_capture.is_none()
            && self.block.shared.is_none()
            && self
                .gpu_router
                .as_ref()
                .is_some_and(|r| r.can_run(Some(gemm.blas)))
            && let Ok(mats) = pool_native_mats(&self.block, self.hidden)
            && moe_scratch
                .native
                .ensure_stage(gemm.cuda, mats.gate_up, mats.down, mats.experts)
                .is_ok()
        {
            let _span = span!(
                gemm.cuda,
                Op::MoeStream,
                Cost::traffic(0),
                "moe_native_stream_batch"
            );
            let accumulate = if let Some(shared) = &mut self.gpu_shared {
                shared.run_batch(gemm, &mut moe_scratch.shared, norm, proj, n)?;
                true
            } else {
                false
            };
            let router = self.gpu_router.as_ref().expect("gpu_router checked above");
            routed_native_host_batch_streamed(
                gemm.cuda,
                gemm.blas,
                norm,
                &router.router,
                router.bias.as_ref(),
                router.bias_len,
                mats.gate_up,
                mats.down,
                self.block.top_k,
                self.block.route_scale,
                self.block.norm_eps,
                self.block.router_score,
                mats.layout,
                routed_activation(self.block.activation),
                &mut moe_scratch.native,
                proj,
                n,
                accumulate,
            )?;
            return Ok(());
        }
        let _span = span!(
            gemm.cuda,
            Op::MoeHostSplit,
            Cost::traffic(0),
            "moe_host_only_batch"
        );
        self.run_batch_inner(gemm.cuda, Some((gemm, moe_scratch)), norm, proj, n)
    }

    pub(super) fn run_batch_inner(
        &mut self,
        cuda: &Cuda,
        mut shared_ctx: Option<(&prefill::Gemm, &mut MoeBatchScratch)>,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        use mantle_engine::profile::host_moe;
        let hidden = self.hidden;
        let elems = n * hidden;
        let top_k = self.block.top_k;
        let experts = self.block.experts.len();
        let total_slots = n * top_k;
        if self.gpu_shared.is_some() && shared_ctx.is_none() {
            return Err(shape(
                "host routed FFN",
                "GPU shared expert batch requires GEMM context",
            ));
        }
        let can_gpu_route = self.q8_capture.is_none()
            && self.block.shared.is_none()
            && moe_routed_rows_supported(&self.block)
            && shared_ctx.is_some()
            && (self.pool.is_some() || self.gpu_router.is_some());
        let staged_words = if can_gpu_route {
            elems + 2 * total_slots
        } else {
            elems
        };
        let (batch_xs, batch_ys, h2d_event, h2d_pending, shared_runner, table_scratch) =
            match &mut shared_ctx {
                Some((gemm, moe_scratch)) => {
                    if moe_scratch.host_h2d_event.is_none() {
                        moe_scratch.host_h2d_event = Some(StreamEvent::new(cuda)?);
                    }
                    if self.gpu_shared.is_some()
                        && moe_scratch
                            .host_routed_out
                            .as_ref()
                            .is_none_or(|b| b.len() < elems)
                    {
                        if moe_scratch.host_h2d_pending {
                            if let Some(event) = &moe_scratch.host_h2d_event {
                                event.synchronize()?;
                            }
                            moe_scratch.host_h2d_pending = false;
                        }
                        moe_scratch.host_routed_out = Some(cuda.alloc_f32(elems)?);
                    }
                    (
                        &mut moe_scratch.host_batch_xs,
                        &mut moe_scratch.host_batch_ys,
                        moe_scratch
                            .host_h2d_event
                            .as_ref()
                            .expect("host_h2d_event allocated"),
                        &mut moe_scratch.host_h2d_pending,
                        Some((*gemm, &mut moe_scratch.shared, &moe_scratch.host_routed_out)),
                        Some((*gemm, &mut moe_scratch.table)),
                    )
                }
                None => (
                    &mut self.batch_xs,
                    &mut self.batch_ys,
                    &self.h2d_event,
                    &mut self.h2d_pending,
                    None,
                    None,
                ),
            };
        ensure_pinned_batch_buffers(
            cuda,
            batch_xs,
            batch_ys,
            Some(h2d_event),
            h2d_pending,
            staged_words,
        )?;

        let d2h_enq = host_moe::scope(host_moe::Phase::D2hEnqueue);
        let xs_buf = batch_xs.as_mut().expect("batch_xs allocated");
        norm.download_f32_into_pinned(cuda, xs_buf, elems)?;
        let routed_on_gpu = if can_gpu_route && let Some((gemm, table)) = table_scratch {
            let (router, bias, bias_len) = if let Some(pool) = self.pool.as_ref() {
                (&pool.router, pool.bias.as_ref(), pool.bias_len)
            } else {
                let r = self
                    .gpu_router
                    .as_ref()
                    .expect("gpu_router present when can_gpu_route");
                (&r.router, r.bias.as_ref(), r.bias_len)
            };
            route_host_batch_into_pinned(
                cuda,
                gemm.blas,
                norm,
                router,
                bias,
                bias_len,
                experts,
                hidden,
                top_k,
                self.block.route_scale,
                self.block.norm_eps,
                self.block.router_score,
                table,
                n,
                xs_buf,
                elems,
                elems + total_slots,
            )?;
            true
        } else {
            false
        };
        self.d2h_event.record(cuda)?;
        let mut routed_out_dev: Option<&DeviceBuffer> = None;
        if let (Some(shared), Some((gemm, shared_scratch, host_routed_out))) =
            (&mut self.gpu_shared, shared_runner)
        {
            shared.run_batch(gemm, shared_scratch, norm, proj, n)?;
            routed_out_dev = host_routed_out.as_ref();
        }
        drop(d2h_enq);
        mantle_kernels::parallel::prewake_moe_pool();
        // Wait only for the D2H copies (`norm` + optional GPU routing); GPU
        // shared expert continues concurrently on the stream while CPU computes
        // routed experts.
        {
            let _wait = host_moe::scope(host_moe::Phase::D2hWait);
            self.d2h_event.synchronize()?;
        }
        // Synchronizing on the FIFO compute stream confirms any prior layer's
        // async H2D from `batch_ys` on the same stream has already finished.
        *h2d_pending = false;

        let _host_total = host_moe::scope(host_moe::Phase::HostTotal);
        let staged = batch_xs.as_ref().expect("batch_xs allocated").as_slice();
        let xs = &staged[..elems];
        let ys = &mut batch_ys
            .as_mut()
            .expect("batch_ys allocated")
            .as_mut_slice()[..elems];
        if let Some((name, _)) = self
            .gpu_shared
            .as_ref()
            .and_then(|s| s.output_gate.as_ref())
        {
            mantle_engine::taps::record_batch(name, xs, n, hidden);
        }
        if let Some(q8) = &self.q8_capture {
            q8.run(cuda, &self.block, xs, ys)
        } else if routed_on_gpu {
            self.batch_selections.clear();
            if let Some(pool) = self.pool.as_mut() {
                pool.batch_counts.fill(0);
            }
            for r in 0..n {
                for s in 0..top_k {
                    let slot = r * top_k + s;
                    let raw_idx = staged[elems + total_slots + slot].to_bits() as i32;
                    let weight = staged[elems + slot];
                    if raw_idx >= 0 && (raw_idx as usize) < experts && weight != 0.0 {
                        let expert = raw_idx as usize;
                        self.batch_selections.push((expert, r, weight));
                        if let Some(pool) = self.pool.as_mut() {
                            pool.batch_counts[expert] += 1;
                        }
                    }
                }
            }
            if let Some(pool) = self.pool.as_mut() {
                for (total, &served) in pool.counts.iter_mut().zip(&pool.batch_counts) {
                    *total += served;
                }
                pool.tracker.record_batch(&pool.batch_counts, n);
            }
            self.batch_selections
                .sort_unstable_by_key(|&(expert, row, _)| (expert, row));
            ys.fill(0.0);
            match moe_routed_rows(&self.block, hidden, xs, ys, &self.batch_selections) {
                Ok(true) => Ok(()),
                Ok(false) => moe_block_seq(&self.block, hidden, xs, ys),
                Err(error) => Err(error),
            }
        } else {
            moe_block_seq(&self.block, hidden, xs, ys)
        }
        .map_err(|error| DeviceError::Shape {
            tensor: "host routed FFN".to_string(),
            message: error.to_string(),
        })?;
        let _h2d = host_moe::scope(host_moe::Phase::H2dEnqueue);
        let ys_buf = batch_ys.as_ref().expect("batch_ys allocated");
        if let Some(routed_out) = routed_out_dev {
            routed_out.upload_f32_from_pinned(cuda, ys_buf, elems)?;
            h2d_event.record(cuda)?;
            *h2d_pending = true;
            add_vectors_n(cuda, proj, routed_out, elems)?;
        } else {
            proj.upload_f32_from_pinned(cuda, ys_buf, elems)?;
            h2d_event.record(cuda)?;
            *h2d_pending = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ema_seeds_from_counts_and_decays_exponentially() {
        let mut counts = vec![10, 2, 0, 0];
        let mut tracker = HotSetTracker::new(4, 2);
        tracker.seed_from_counts(&counts);
        assert_eq!(tracker.select_hot(), vec![0, 1]);

        tracker.record_decode_step(&[2, 2], &mut counts);
        assert!((tracker.ema[0] - 9.0).abs() < 1e-6);
        assert!((tracker.ema[1] - 1.8).abs() < 1e-6);
        assert!((tracker.ema[2] - 1.0).abs() < 1e-6);
        assert_eq!(tracker.ema[3], 0.0);
        assert_eq!(counts[2], 1, "duplicate routed slot counts once per step");
    }

    #[test]
    fn migration_respects_hysteresis_cooldown_and_coldest_eviction() {
        let mut counts = vec![5, 2, 0, 0];
        let mut tracker = HotSetTracker::new(4, 2);
        tracker.seed_from_counts(&counts);
        let initial = tracker.plan_migration(&[], false).expect("initial hot set");
        assert_eq!(initial, vec![0, 1]);
        tracker.mark_uploaded(&initial, false);
        assert_eq!(tracker.cooldown_remaining, MIGRATION_COOLDOWN_STEPS);

        // Even when expert 2 exceeds expert 1's heat, cooldown blocks migration.
        for _ in 0..(MIGRATION_COOLDOWN_STEPS - 1) {
            tracker.record_decode_step(&[0, 2], &mut counts);
            assert_eq!(tracker.plan_migration(&[0, 2], true), None);
        }

        // Cooldown expires on step MIGRATION_COOLDOWN_STEPS; expert 2 evicts
        // the coldest resident slot (expert 1, not hotter expert 0).
        tracker.record_decode_step(&[0, 2], &mut counts);
        assert_eq!(tracker.cooldown_remaining, 0);
        let next = tracker
            .plan_migration(&[0, 2], true)
            .expect("migration after cooldown");
        assert_eq!(next, vec![0, 2]);
        tracker.mark_uploaded(&next, true);
        assert_eq!(tracker.migrations, 1);

        // Once cooldown expires again, a cold expert below the hysteresis
        // ratio cannot thrash an existing slot.
        for _ in 0..MIGRATION_COOLDOWN_STEPS {
            tracker.record_decode_step(&[0, 2], &mut counts);
        }
        tracker.record_decode_step(&[3], &mut counts);
        assert!(tracker.ema[3] < MIGRATION_HEAT_RATIO * tracker.ema[2]);
        assert_eq!(tracker.plan_migration(&[3], true), None);
    }

    #[test]
    fn record_batch_updates_ema_and_advances_cooldown() {
        let mut tracker = HotSetTracker::new(4, 2);
        tracker.seed_from_counts(&[4, 2, 0, 0]);
        tracker.mark_uploaded(&[0, 1], false);
        assert_eq!(tracker.cooldown_remaining, MIGRATION_COOLDOWN_STEPS);

        tracker.record_batch(&[0, 1, 5, 0], 4);
        let decay = EMA_ALPHA.powi(4);
        assert!((tracker.ema[0] - 4.0 * decay).abs() < 1e-5);
        assert!((tracker.ema[1] - (2.0 * decay + 1.0)).abs() < 1e-5);
        assert!((tracker.ema[2] - 5.0).abs() < 1e-5);
        assert_eq!(tracker.cooldown_remaining, MIGRATION_COOLDOWN_STEPS - 4);
    }

    #[test]
    fn plan_prefetch_respects_capacity_cooldown_and_hysteresis() {
        let mut tracker = HotSetTracker::new(5, 2);
        assert_eq!(tracker.plan_prefetch(&[], false), None);

        // Cold pool fills up to `cap` from lookahead hints without mutating EMA.
        let initial = tracker
            .plan_prefetch(&[2, 2, 4, 4, 1, 2], false)
            .expect("initial prefetch");
        assert_eq!(initial, vec![2, 4]);
        assert_eq!(tracker.ema, vec![0.0; 5]);

        tracker.seed_from_counts(&[2, 0, 5, 0, 5]);
        tracker.mark_uploaded(&[2, 4], false);
        // Cooldown blocks immediate replacement.
        assert_eq!(tracker.plan_prefetch(&[3, 3, 3, 3], true), None);

        // Advance past cooldown and verify a single-hit hint below the
        // hysteresis ratio does not thrash resident slot 4 (~0.93 EMA).
        tracker.record_batch(&[0, 0, 0, 0, 0], MIGRATION_COOLDOWN_STEPS);
        assert_eq!(tracker.cooldown_remaining, 0);
        assert_eq!(tracker.plan_prefetch(&[3], true), None);

        // A draft-block hint with multiple hits on expert 3 beats coldest
        // resident slot 4 (while preserving resident expert 2).
        let promoted = tracker
            .plan_prefetch(&[3, 3, 2], true)
            .expect("promoted prefetch");
        assert_eq!(promoted, vec![2, 3]);
    }

    #[test]
    fn empty_slots_fill_immediately_without_cooldown_then_gate_evictions() {
        let mut counts = vec![0u64; 8];
        let mut tracker = HotSetTracker::new(8, 4);
        tracker.record_decode_step(&[0], &mut counts);
        let first = tracker.plan_migration(&[0], false).expect("initial slot");
        assert_eq!(first, vec![0]);
        tracker.mark_uploaded(&first, false);
        assert_eq!(
            tracker.cooldown_remaining, 0,
            "partial pool must not enter cooldown while empty slots remain"
        );

        // Multiple newly routed experts fill remaining empty slots in one step.
        tracker.record_decode_step(&[1, 2, 2, 3, 4], &mut counts);
        let filled = tracker
            .plan_migration(&[1, 2, 2, 3, 4], true)
            .expect("bulk empty-slot fill");
        assert_eq!(filled, vec![0, 1, 2, 3]);
        tracker.mark_uploaded(&filled, true);
        assert_eq!(
            tracker.cooldown_remaining, MIGRATION_COOLDOWN_STEPS,
            "full pool must engage eviction cooldown"
        );

        // Once full, cooldown blocks immediate eviction.
        tracker.record_decode_step(&[5, 6], &mut counts);
        assert_eq!(tracker.plan_migration(&[5, 6], true), None);
    }

    #[test]
    fn tiny_pool_fills_empty_slots_then_skips_decode_migrations() {
        let mut counts = vec![0u64; 128];
        let mut tracker = HotSetTracker::new(128, 2);

        // Initial seed and empty-slot fills still populate the cap=2 pool.
        tracker.record_decode_step(&[5], &mut counts);
        let first = tracker.plan_migration(&[5], false).expect("initial slot");
        assert_eq!(first, vec![5]);
        tracker.mark_uploaded(&first, false);

        tracker.record_decode_step(&[17], &mut counts);
        let filled = tracker.plan_migration(&[17], true).expect("fill slot 2");
        assert_eq!(filled, vec![5, 17]);
        tracker.mark_uploaded(&filled, true);
        assert_eq!(tracker.resident_hot.len(), 2);

        // Even after cooldown expires and a new expert becomes much hotter than
        // resident slots, a tiny pool (cap * 16 < experts) skips eviction churn.
        for _ in 0..(MIGRATION_COOLDOWN_STEPS + 5) {
            tracker.record_decode_step(&[42], &mut counts);
            assert_eq!(tracker.plan_migration(&[42], true), None);
        }
        assert_eq!(tracker.cooldown_remaining, 0);
        assert!(tracker.ema[42] > MIGRATION_HEAT_RATIO * tracker.ema[5]);
        assert_eq!(tracker.plan_migration(&[42], true), None);
    }

    fn make_synthetic_stacked_moe(
        experts: usize,
        top_k: usize,
        hidden: usize,
        intermediate: usize,
    ) -> MoELayer {
        let router_vals: Vec<f32> = (0..experts * hidden)
            .map(|i| (((i * 19 + 7) % 53) as f32 * 0.04 - 1.0).sin() * 0.5)
            .collect();
        let router_bytes: Vec<u8> = router_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let router = Weight::Dense {
            name: "test.router".to_string(),
            mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes).expect("router"),
        };
        let gu_vals: Vec<f32> = (0..experts * 2 * intermediate * hidden)
            .map(|i| (((i * 13 + 5) % 41) as f32 * 0.05 - 1.0) * 0.25)
            .collect();
        let (gu_dtype, gu_payload) =
            mcf::encode_nq_tensor(&gu_vals, experts * 2 * intermediate, hidden, 32).expect("gu");
        let dn_vals: Vec<f32> = (0..experts * hidden * intermediate)
            .map(|i| (((i * 23 + 11) % 47) as f32 * 0.04 - 0.9) * 0.25)
            .collect();
        let (dn_dtype, dn_payload) =
            mcf::encode_nq_tensor(&dn_vals, experts * hidden, intermediate, 32).expect("dn");
        let stacked = mantle_engine::runtime::StackedExperts {
            gate_up_name: "test.gate_up".to_string(),
            down_name: "test.down".to_string(),
            experts,
            intermediate,
            rows: StackedRows::Interleaved,
            gate_up: StackedMat::Quant(
                Mat::from_owned_raw(experts * 2 * intermediate, hidden, gu_dtype, gu_payload)
                    .expect("gu mat"),
            ),
            down: StackedMat::Quant(
                Mat::from_owned_raw(experts * hidden, intermediate, dn_dtype, dn_payload)
                    .expect("dn mat"),
            ),
        };
        MoELayer {
            router,
            expert_bias: LoadedVec {
                name: String::new(),
                dtype: ModelDType::F32,
                values: vec![0.0; experts],
            },
            experts: MoEExperts::Stacked(Box::new(stacked)),
            shared: None,
            top_k,
            route_scale: 1.0,
            norm_eps: 1e-6,
            router_score: mantle_engine::RouterScore::ExactSigmoid,
            activation: MoEActivation::Silu,
        }
    }

    #[test]
    fn run_batch_inner_gpu_router_matches_cpu_and_skips_arena() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");
        let (experts, top_k, hidden, inter) = (8, 2, 64, 32);
        let moe = make_synthetic_stacked_moe(experts, top_k, hidden, inter);
        let mut cache = WeightCache::new();
        let mut gpu_routed =
            HostRoutedFfn::new(&cuda, moe.clone(), hidden, true, false, 0, &mut cache)
                .expect("gpu router host ffn");
        let mut cpu_routed =
            HostRoutedFfn::new(&cuda, moe, hidden, false, false, 0, &mut cache).expect("cpu ffn");
        let gemm = prefill::Gemm::new(&cuda, &blas, MmaTerms::One);

        for &n in &[8usize, 16usize] {
            let xs: Vec<f32> = (0..n * hidden)
                .map(|i| (((i * 17 + 3) % 37) as f32 * 0.08 - 1.4).sin())
                .collect();
            let d_in = cuda.alloc_from(&xs).expect("d_in");
            let mut d_gpu_out = cuda.alloc_f32(n * hidden).expect("d_gpu_out");
            let mut d_cpu_out = cuda.alloc_f32(n * hidden).expect("d_cpu_out");
            let mut scratch = MoeBatchScratch::default();

            gpu_routed
                .run_batch_with_shared(&gemm, &mut scratch, &d_in, &mut d_gpu_out, n)
                .expect("gpu routed host batch");
            assert!(
                !scratch.table.has_arena(),
                "host-only verify batch must not allocate TablePrefillArena"
            );
            cpu_routed
                .run_batch_with_shared(
                    &gemm,
                    &mut MoeBatchScratch::default(),
                    &d_in,
                    &mut d_cpu_out,
                    n,
                )
                .expect("cpu routed host batch");

            let mut got = vec![0.0f32; n * hidden];
            let mut want = vec![0.0f32; n * hidden];
            d_gpu_out.download(&cuda, &mut got).expect("dl got");
            d_cpu_out.download(&cuda, &mut want).expect("dl want");
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "n={n}: gpu-routed run_batch_inner diverged from cpu reference: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn run_batch_streamed_pinned_split_and_merge_matches_cpu() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");
        let (experts, top_k, hidden, inter) = (8, 2, 64, 32);
        let moe = make_synthetic_stacked_moe(experts, top_k, hidden, inter);
        let mut cache = WeightCache::new();
        let mut streamed =
            HostRoutedFfn::new(&cuda, moe.clone(), hidden, true, false, 0, &mut cache)
                .expect("streamed host ffn");
        // Force an active CPU/GPU split so pinned D2H split + pinned H2D merge
        // run alongside the GPU arena path.
        let force_split = SplitRates {
            stream_bytes_per_sec: 1.0e7,
            host_expert_bytes_per_sec: 1.0e9,
            host_slot_macs_per_sec: 1.0e11,
            host_fixed_secs: 0.0,
        };
        streamed.split_rates = force_split;
        streamed.pinned_split_rates = force_split;
        let gemm = prefill::Gemm::new(&cuda, &blas, MmaTerms::One);

        let n = 32usize;
        let xs: Vec<f32> = (0..n * hidden)
            .map(|i| (((i * 29 + 5) % 43) as f32 * 0.07 - 1.5).sin())
            .collect();
        let d_in = cuda.alloc_from(&xs).expect("d_in");
        let mut d_out = cuda.alloc_f32(n * hidden).expect("d_out");
        let mut scratch = MoeBatchScratch::default();

        // Run twice back-to-back to exercise pinned buffer reuse across layers.
        for _ in 0..2 {
            streamed
                .run_batch_streamed(&gemm, &mut scratch, &d_in, &mut d_out, n, true)
                .expect("streamed split batch");
        }
        let mut got = vec![0.0f32; n * hidden];
        d_out.download(&cuda, &mut got).expect("dl streamed");

        let mut want = vec![0.0f32; n * hidden];
        moe_block_seq(&moe, hidden, &xs, &mut want).expect("cpu ref");

        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "pinned split+merge streamed batch diverged from cpu reference: max_diff={max_diff}"
        );
    }
}
