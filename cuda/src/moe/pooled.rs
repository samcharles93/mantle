//! Shared-arena and host-split routed FFN batch paths.

use super::{
    ArenaLayerPlan, ArenaSource, GroupedPlan, HostGroupScratch, MOE_BATCH_TILE_M, RoutedActivation,
    TABLE_MMA_TILE_M, TableBatchBufs, TableLayoutPtrs, TablePrefillArena, TableRoutedBatchScratch,
    activate_and_quantize, build_expert_groups_tiled, launch_table_grouped_down,
    launch_table_grouped_gate_up, plan_ptrs, quantize_x_batch, route_batch, run_batch_chunks,
    table_grouped_use_mma_for_ptrs, validate_routed_batch_io, validate_routed_shape,
    weighted_reduce_batch,
};
use crate::host_transfer::StreamTransfer;
use crate::profile::{Cost, Op, span};
use crate::{Blas, Cuda, CudaError, DeviceBuffer, dim};
use mantle_engine::RouterScore;
use mantle_engine::forward::{moe_routed_rows, moe_routed_rows_supported};
use mantle_engine::runtime::MoELayer;

pub(super) struct PooledChunkWork {
    pub(super) ids: Vec<usize>,
    pub(super) tile_off: usize,
    pub(super) tiles: usize,
    pub(super) row_off: usize,
    pub(super) rows: usize,
    pub(super) bank: usize,
}

/// A host-resident routed layer whose experts may be split between the CPU
/// and the streamed device pool within one batch.
#[derive(Clone, Copy)]
pub struct HostExpertSplit<'a> {
    /// The layer as the CPU evaluates it, sharing the pool's expert weights.
    pub block: &'a MoELayer,
    pub rates: SplitRates,
}

/// The throughputs [`choose_host_experts`] balances the two sides with.
///
/// shortcut: the split uses fixed rates measured on one machine, so the same
/// routing always splits the same way and output does not depend on timing.
/// A host with different PCIe or memory bandwidth gets a split that is
/// correct but not balanced until its rates are measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitRates {
    /// Expert bytes per second the streamed pool moves, staging copy and DMA
    /// together, while the host kernels run beside it.
    pub stream_bytes_per_sec: f64,
    /// Bytes per second the CPU grouped kernels read an expert at.
    pub host_expert_bytes_per_sec: f64,
    /// Multiply-accumulates per second of the CPU grouped kernels for routed
    /// rows (gate, up and down).
    pub host_slot_macs_per_sec: f64,
    /// Seconds of fixed cost for taking any experts to the host: downloading
    /// the activations and weights, the thread, and adding the rows back.
    pub host_fixed_secs: f64,
}

impl SplitRates {
    /// Measured with Qwen4-35B-A3B on an i5-12500H (DDR4-3200, 12 threads)
    /// and an RTX 3050 Laptop at PCIe 4.0 x8. Alone the pool streams about
    /// 9.3 GB/s (1.77 MB of expert every 0.19 ms), but its staging copy runs
    /// on the thread that drives the device and slows to about a third of that
    /// while the CPU kernels saturate memory; a sweep of 0.7x to 7x around the
    /// stand-alone rate put the shortest prefill at 3.1 GB/s for prompts of
    /// 18 to 3,067 tokens. The CPU rates are 18.4 us per `3 * 2048 * 512`
    /// slot and a 1.77 MB expert read at about 30 GB/s.
    pub const MEASURED: Self = Self {
        stream_bytes_per_sec: 3.1e9,
        host_expert_bytes_per_sec: 30e9,
        host_slot_macs_per_sec: 1.71e11,
        host_fixed_secs: 0.5e-3,
    };

    /// Measured throughput when experts live in page-locked host memory and
    /// stream via direct PCIe DMA without CPU staging `memcpy`, so concurrent
    /// host rayon threads do not throttle transfers down to [`Self::MEASURED`].
    pub const MEASURED_PINNED: Self = Self {
        stream_bytes_per_sec: 8.5e9,
        host_expert_bytes_per_sec: 30e9,
        host_slot_macs_per_sec: 1.71e11,
        host_fixed_secs: 0.5e-3,
    };

    fn current_host_caps() -> (usize, bool) {
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        let has_avxvnni = {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                std::is_x86_feature_detected!("avxvnni")
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                false
            }
        };
        (threads, has_avxvnni)
    }

    /// Scales [`Self::MEASURED`] (recorded on a 12-core/16-thread AVX-VNNI
    /// laptop) to the current host's thread count and SIMD width so weaker
    /// non-VNNI CPUs don't take too many cold experts during prefill.
    pub fn for_current_host() -> Self {
        let (threads, has_avxvnni) = Self::current_host_caps();
        Self::scaled_for_host(threads, has_avxvnni)
    }

    /// Scales [`Self::MEASURED_PINNED`] to the current host's thread count and
    /// SIMD width for pools backed by direct page-locked DMA.
    pub fn for_current_host_pinned() -> Self {
        let (threads, has_avxvnni) = Self::current_host_caps();
        Self::scaled_for_host_with_stream(
            threads,
            has_avxvnni,
            Self::MEASURED_PINNED.stream_bytes_per_sec,
        )
    }

    pub(crate) fn scaled_for_host(threads: usize, has_avxvnni: bool) -> Self {
        Self::scaled_for_host_with_stream(threads, has_avxvnni, Self::MEASURED.stream_bytes_per_sec)
    }

    pub(crate) fn scaled_for_host_with_stream(
        threads: usize,
        has_avxvnni: bool,
        stream_bytes_per_sec: f64,
    ) -> Self {
        let thread_ratio = (threads.max(1) as f64 / 16.0).clamp(0.25, 1.5);
        let vnni_factor = if has_avxvnni { 1.0 } else { 0.45 };
        Self {
            stream_bytes_per_sec,
            host_expert_bytes_per_sec: Self::MEASURED.host_expert_bytes_per_sec
                * thread_ratio.max(0.5),
            host_slot_macs_per_sec: Self::MEASURED.host_slot_macs_per_sec
                * thread_ratio
                * vnni_factor,
            host_fixed_secs: Self::MEASURED.host_fixed_secs,
        }
    }
}

/// Returns `true` when a short prompt (`n <= 48`) on a tiny streaming pool
/// (`pool_cap <= 4`, not full-layer resident) is faster evaluated purely on the
/// CPU than streamed over PCIe, avoiding per-expert syncs and pool eviction.
pub(crate) fn should_prefer_host_only_batch(
    n: usize,
    experts: usize,
    top_k: usize,
    expert_bytes: usize,
    slot_macs: usize,
    pool_cap: usize,
    rates: &SplitRates,
) -> bool {
    if n == 0 || experts == 0 || top_k == 0 || pool_cap >= experts || n > 48 || pool_cap > 4 {
        return false;
    }
    let total_slots = n.saturating_mul(top_k);
    let active = (experts as f64)
        * (1.0 - (1.0 - 1.0 / experts as f64).powi(total_slots.min(i32::MAX as usize) as i32));
    let pure_cpu = rates.host_fixed_secs
        + active * (expert_bytes as f64 / rates.host_expert_bytes_per_sec)
        + (total_slots as f64) * (slot_macs as f64 / rates.host_slot_macs_per_sec);
    let gpu_stream = active * (expert_bytes as f64 / rates.stream_bytes_per_sec);
    pure_cpu * 1.15 < gpu_stream
}

/// Picks the experts the CPU evaluates while the device streams the rest.
///
/// A streamed expert costs its transfer whatever its row count; a host expert
/// costs one read of its weights plus compute per routed row. The CPU takes
/// the least-routed experts, in `(count, id)` order, for as long as that
/// shortens the slower of the two sides, since both run at once. The result
/// depends only on its arguments, so the same routing always splits the same
/// way.
pub(super) fn choose_host_experts(
    counts: &[usize],
    expert_bytes: usize,
    slot_macs: usize,
    rates: &SplitRates,
) -> Vec<bool> {
    let stream = expert_bytes as f64 / rates.stream_bytes_per_sec;
    let read = expert_bytes as f64 / rates.host_expert_bytes_per_sec;
    let per_row = slot_macs as f64 / rates.host_slot_macs_per_sec;
    let mut order: Vec<usize> = (0..counts.len()).filter(|&e| counts[e] > 0).collect();
    order.sort_unstable_by_key(|&e| (counts[e], e));
    let mut on_host = vec![false; counts.len()];
    let mut device = stream * order.len() as f64;
    let mut host = rates.host_fixed_secs;
    for e in order {
        let next_host = host + read + per_row * counts[e] as f64;
        let next_device = device - stream;
        if next_host.max(next_device) >= host.max(device) {
            break;
        }
        on_host[e] = true;
        host = next_host;
        device = next_device;
    }
    on_host
}

/// The host share of a split batch: the batch's activations and the
/// `(expert, row, weight)` selections the CPU evaluates.
pub(super) struct HostExpertWork<'a> {
    pub(super) block: &'a MoELayer,
    pub(super) xs: Vec<f32>,
    pub(super) selections: Vec<(usize, usize, f32)>,
}

impl HostExpertWork<'_> {
    /// The selected experts' weighted rows, `xs.len()` values, zero where no
    /// host expert was routed.
    pub(super) fn run(&self, hidden: usize) -> Result<Vec<f32>, CudaError> {
        const OP: &str = "host expert split";
        let mut rows = vec![0.0f32; self.xs.len()];
        match moe_routed_rows(self.block, hidden, &self.xs, &mut rows, &self.selections) {
            Ok(true) => Ok(rows),
            Ok(false) => Err(CudaError::invalid(
                OP,
                "expert layout lost its grouped kernel mid-batch",
            )),
            Err(error) => Err(CudaError::invalid(OP, error.to_string())),
        }
    }
}

/// Layer geometry needed by [`take_host_experts`] to balance CPU and streamed
/// device work for [`ArenaSource`].
#[derive(Clone, Copy)]
pub(super) struct ExpertStreamGeometry {
    pub(super) experts: usize,
    pub(super) hidden: usize,
    pub(super) intermediate: usize,
    pub(super) expert_bytes: usize,
}

/// Splits the routed batch whose indices are in `host.indices`: experts the
/// CPU should take are removed from the device's routing (their slots become
/// `-1`, which the grouping and the weighted reduce both skip) and returned
/// as host work. `None` leaves every expert on the device.
#[allow(clippy::too_many_arguments)]
pub(super) fn take_host_experts<'a>(
    cuda: &Cuda,
    split: HostExpertSplit<'a>,
    geo: ExpertStreamGeometry,
    x: &DeviceBuffer,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    n: usize,
    top_k: usize,
) -> Result<Option<HostExpertWork<'a>>, CudaError> {
    let experts = geo.experts;
    let hidden = geo.hidden;
    if !moe_routed_rows_supported(split.block) || split.block.experts.len() != experts {
        return Ok(None);
    }
    let mut routed = vec![0usize; experts];
    for &eid in &host.indices {
        if let Ok(e) = usize::try_from(eid)
            && e < experts
        {
            routed[e] += 1;
        }
    }
    let on_host = choose_host_experts(
        &routed,
        geo.expert_bytes,
        3 * hidden * geo.intermediate,
        &split.rates,
    );
    if !on_host.contains(&true) {
        return Ok(None);
    }
    let mut weights = vec![0.0f32; n * top_k];
    bufs.weights.download_f32_prefix(cuda, &mut weights)?;
    let mut xs = vec![0.0f32; n * hidden];
    x.download_f32_prefix(cuda, &mut xs)?;
    let mut selections = Vec::new();
    for (slot, eid) in host.indices.iter_mut().enumerate() {
        let Ok(e) = usize::try_from(*eid) else {
            continue;
        };
        if e < experts && on_host[e] {
            if weights[slot] != 0.0 {
                selections.push((e, slot / top_k, weights[slot]));
            }
            *eid = -1;
        }
    }
    selections.sort_unstable_by_key(|&(expert, row, _)| (expert, row));
    bufs.indices.upload_i32_prefix(cuda, &host.indices)?;
    Ok(Some(HostExpertWork {
        block: split.block,
        xs,
        selections,
    }))
}

/// Runs routing, optional CPU/GPU host-split partitioning, overlapped execution
/// of `device_part` beside any CPU host experts, and host-row merge back onto
/// `out`.
#[allow(clippy::too_many_arguments)]
fn run_streamed_chunk_with_host(
    cuda: &Cuda,
    blas: &Blas,
    op: &'static str,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    geo: ExpertStreamGeometry,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    out: &mut DeviceBuffer,
    n: usize,
    counts: &mut [u64],
    host_split: Option<HostExpertSplit<'_>>,
    device_part: impl FnOnce(
        &mut TableBatchBufs,
        &mut HostGroupScratch,
        &mut DeviceBuffer,
    ) -> Result<(), CudaError>,
) -> Result<(), CudaError> {
    let experts = geo.experts;
    let hidden = geo.hidden;
    {
        let _span = span!(cuda, Op::MoeRoute, Cost::traffic(0), "moe_route");
        route_batch(
            cuda,
            blas,
            router,
            bias,
            bias_len,
            x,
            n,
            experts,
            hidden,
            top_k,
            route_scale,
            norm_eps,
            router_score,
            &mut bufs.logits,
            &mut bufs.x_bf16,
            &mut bufs.indices,
            &mut bufs.weights,
        )?;

        host.indices.resize(n * top_k, 0);
        bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
    }
    for &eid in &host.indices {
        if let Ok(e) = usize::try_from(eid)
            && e < experts
        {
            counts[e] += 1;
        }
    }
    let host_work = match host_split {
        Some(split) => {
            let _span = span!(cuda, Op::MoeHostSplit, Cost::traffic(0), "moe_host_split");
            take_host_experts(cuda, split, geo, x, bufs, host, n, top_k)?
        }
        None => None,
    };
    let Some(work) = host_work else {
        let _span = span!(cuda, Op::MoeStream, Cost::traffic(0), "moe_stream");
        return device_part(bufs, host, out);
    };
    // The host experts run on their own thread while this one drives the
    // device stream, so the two overlap. Their rows are added after the
    // device reduce, which has already skipped their masked slots.
    let host_rows = {
        let _span = span!(cuda, Op::MoeStream, Cost::traffic(0), "moe_stream");
        std::thread::scope(|scope| {
            let host_thread = scope.spawn(|| work.run(hidden));
            let device = device_part(bufs, host, out);
            let host_rows = host_thread
                .join()
                .unwrap_or_else(|_| Err(CudaError::invalid(op, "host expert thread panicked")));
            device.and(host_rows)
        })?
    };
    let _span = span!(cuda, Op::MoeHostMerge, Cost::traffic(0), "moe_host_merge");
    bufs.expert_out.upload_f32_at(cuda, 0, &host_rows)?;
    crate::add_vectors_n(cuda, out, &bufs.expert_out, n * hidden)
}

/// Launches gate/up, fused activation+quantisation, and down for one chunk of
/// grouped tiles using borrowed `layout_ptrs`.
#[allow(clippy::too_many_arguments)]
fn launch_grouped_chunk_step(
    cuda: &Cuda,
    op: &'static str,
    layout_ptrs: TableLayoutPtrs,
    bufs: &TableBatchBufs,
    grouped: GroupedPlan,
    chunk: &PooledChunkWork,
    xq: *const i8,
    xs: *const f32,
    width: usize,
    experts_c: i32,
    hidden_c: i32,
    width_c: i32,
    x_bpr_c: i32,
    act_bpr_c: i32,
    use_mma: bool,
    activation: RoutedActivation,
) -> Result<(), CudaError> {
    let ptrs = plan_ptrs(
        &bufs.plan,
        grouped,
        chunk.tile_off,
        chunk.tiles,
        chunk.row_off,
        chunk.rows,
        op,
    )?;
    let num_tiles_c = dim(op, "num_tiles", chunk.tiles)?;
    let gate_out = bufs.gate_up.f32_ptr(op)?;
    let (down, gu_layout) = launch_table_grouped_gate_up(
        cuda,
        op,
        layout_ptrs,
        &ptrs,
        xq,
        xs,
        gate_out,
        width,
        num_tiles_c,
        experts_c,
        hidden_c,
        x_bpr_c,
        use_mma,
    )?;
    let act_xq = bufs.act_xq.i8_ptr(op)?;
    let act_xs = bufs.act_xs.f32_ptr(op)?;
    let rows_c = dim(op, "active_rows", chunk.rows)?;
    activate_and_quantize(
        cuda,
        op,
        down.wants_rht64,
        gate_out,
        act_xq,
        act_xs,
        width_c,
        act_bpr_c,
        rows_c,
        gu_layout,
        activation,
    )?;
    launch_table_grouped_down(
        cuda,
        op,
        down,
        &ptrs,
        act_xq,
        act_xs,
        bufs.expert_out.f32_ptr(op)?,
        hidden_c,
        num_tiles_c,
        experts_c,
        width_c,
        act_bpr_c,
        use_mma,
    )
}

/// Packs only active experts (`host.counts[e] > 0`) into chunks of at most
/// `bank_cap` experts assigned to strictly alternating banks (`chunks.len() & 1`),
/// rebasing tile offsets in `host.plan` per chunk and returning
/// `(chunks, expert_slots, max_chunk_rows)`.
fn pack_arena_chunks(
    host: &mut HostGroupScratch,
    num_tiles: usize,
    experts: usize,
    bank_cap: usize,
    tile_m: usize,
    op: &'static str,
) -> Result<(Vec<PooledChunkWork>, Vec<usize>, usize), CudaError> {
    let mut chunks: Vec<PooledChunkWork> = Vec::new();
    let mut expert_slots = vec![0usize; experts];
    let mut cur_ids: Vec<usize> = Vec::with_capacity(bank_cap);
    let mut cur_tile_off = 0usize;
    let mut cur_tiles = 0usize;
    let mut cur_row_off = 0usize;
    let mut cur_rows = 0usize;
    let mut tile0 = 0usize;
    let mut row0 = 0usize;
    let mut max_chunk_rows = 0usize;

    let mut flush = |cur_ids: &mut Vec<usize>,
                     cur_tile_off: usize,
                     cur_tiles: usize,
                     cur_row_off: usize,
                     cur_rows: usize,
                     plan_vec: &mut [i32]|
     -> Result<(), CudaError> {
        if cur_tiles == 0 {
            return Ok(());
        }
        let row_off_i32 = i32::try_from(cur_row_off)
            .map_err(|_| CudaError::invalid(op, "chunk row offset overflows i32"))?;
        for slot in &mut plan_vec[num_tiles + cur_tile_off..num_tiles + cur_tile_off + cur_tiles] {
            *slot -= row_off_i32;
        }
        max_chunk_rows = max_chunk_rows.max(cur_rows);
        let bank = chunks.len() & 1;
        chunks.push(PooledChunkWork {
            ids: std::mem::take(cur_ids),
            tile_off: cur_tile_off,
            tiles: cur_tiles,
            row_off: cur_row_off,
            rows: cur_rows,
            bank,
        });
        Ok(())
    };

    for (e, &c) in host.counts.iter().enumerate().take(experts) {
        if c == 0 {
            continue;
        }
        if cur_ids.len() == bank_cap {
            flush(
                &mut cur_ids,
                cur_tile_off,
                cur_tiles,
                cur_row_off,
                cur_rows,
                &mut host.plan,
            )?;
            cur_tile_off = tile0;
            cur_tiles = 0;
            cur_row_off = row0;
            cur_rows = 0;
        }
        expert_slots[e] = cur_ids.len();
        cur_ids.push(e);
        let tiles = c.div_ceil(tile_m);
        cur_tiles += tiles;
        cur_rows += c;
        tile0 += tiles;
        row0 += c;
    }
    flush(
        &mut cur_ids,
        cur_tile_off,
        cur_tiles,
        cur_row_off,
        cur_rows,
        &mut host.plan,
    )?;
    Ok((chunks, expert_slots, max_chunk_rows))
}

#[allow(clippy::too_many_arguments)]
fn routed_table_arena_chunk(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    source: &ArenaSource<'_>,
    plan: &ArenaLayerPlan,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    transfer_slot: &mut Option<StreamTransfer>,
    arena: &mut TablePrefillArena,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
    counts: &mut [u64],
    host_split: Option<HostExpertSplit<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch_arena";
    let hidden = plan.hidden;
    let experts = plan.experts;
    let width = plan.intermediate;
    let x_bpr = hidden.div_ceil(32);
    let act_bpr = width.div_ceil(32);
    let geo = ExpertStreamGeometry {
        experts,
        hidden,
        intermediate: width,
        expert_bytes: plan.single_expert_bytes,
    };
    run_streamed_chunk_with_host(
        cuda,
        blas,
        OP,
        x,
        router,
        bias,
        bias_len,
        geo,
        top_k,
        route_scale,
        norm_eps,
        router_score,
        bufs,
        host,
        out,
        n,
        counts,
        host_split,
        |bufs, host, out| {
            let bank_ptrs = [arena.bank_ptrs(0, plan, OP)?, arena.bank_ptrs(1, plan, OP)?];
            let use_mma = table_grouped_use_mma_for_ptrs(
                cuda,
                &bank_ptrs[0],
                width,
                hidden,
                n,
                top_k,
                experts,
            );
            let tile_m = if use_mma {
                TABLE_MMA_TILE_M
            } else {
                MOE_BATCH_TILE_M
            };
            let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);
            if grouped.num_tiles == 0 {
                return weighted_reduce_batch(
                    cuda,
                    out,
                    &bufs.expert_out,
                    Some(&bufs.indices),
                    &bufs.weights,
                    n,
                    top_k,
                    experts,
                    hidden,
                    accumulate,
                );
            }

            let (chunks, expert_slots, max_chunk_rows) =
                pack_arena_chunks(host, grouped.num_tiles, experts, plan.bank_cap, tile_m, OP)?;
            bufs.ensure_gate_up_rows(cuda, max_chunk_rows, width)?;
            if transfer_slot.is_none() {
                *transfer_slot = Some(StreamTransfer::new()?);
            }
            let transfer = transfer_slot.as_mut().expect("stream transfer initialised");
            // Upload the immutable per-layer descriptor table once on `cuda.stream`,
            // then upload the grouped plan. Do not re-record `compute_done[0/1]` here
            // so chunk 0/1 H2D waits only on the previous layer's real compute events.
            arena.upload_layer_descs(cuda, plan, &expert_slots)?;
            bufs.plan.upload_i32_prefix(cuda, &host.plan)?;

            // Prime chunk 0 DMA into bank 0 so it overlaps with `quantize_x_batch`.
            arena.upload_chunk_to_bank(transfer, chunks[0].bank, source, plan, &chunks[0].ids)?;

            quantize_x_batch(
                cuda,
                plan.gate_up_wants_rht64(),
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;

            let experts_c = dim(OP, "experts", experts)?;
            let hidden_c = dim(OP, "hidden", hidden)?;
            let width_c = dim(OP, "width", width)?;
            let x_bpr_c = dim(OP, "x_bpr", x_bpr)?;
            let act_bpr_c = dim(OP, "act_bpr", act_bpr)?;
            let xq = bufs.x_xq.i8_const(OP)?;
            let xs = bufs.x_xs.f32_const(OP)?;

            for (idx, chunk) in chunks.iter().enumerate() {
                transfer.wait_h2d_on_compute(chunk.bank, cuda.stream)?;
                launch_grouped_chunk_step(
                    cuda,
                    OP,
                    bank_ptrs[chunk.bank],
                    bufs,
                    grouped,
                    chunk,
                    xq,
                    xs,
                    width,
                    experts_c,
                    hidden_c,
                    width_c,
                    x_bpr_c,
                    act_bpr_c,
                    use_mma,
                    activation,
                )?;
                transfer.record_compute_done(chunk.bank, cuda.stream)?;
                if idx + 1 < chunks.len() {
                    let next = &chunks[idx + 1];
                    arena.upload_chunk_to_bank(transfer, next.bank, source, plan, &next.ids)?;
                }
            }
            weighted_reduce_batch(
                cuda,
                out,
                &bufs.expert_out,
                Some(&bufs.indices),
                &bufs.weights,
                n,
                top_k,
                experts,
                hidden,
                accumulate,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_streamed_batch_driver(
    cuda: &Cuda,
    op: &'static str,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias_len: usize,
    out: &mut DeviceBuffer,
    n: usize,
    experts: usize,
    top_k: usize,
    width: usize,
    hidden: usize,
    pool_step: usize,
    accumulate: bool,
    scratch: &mut TableRoutedBatchScratch,
    mut run_chunk: impl FnMut(
        &mut TableBatchBufs,
        &mut HostGroupScratch,
        &mut Option<StreamTransfer>,
        &mut Option<TablePrefillArena>,
        &DeviceBuffer,
        &mut DeviceBuffer,
        usize,
        &mut [u64],
    ) -> Result<(), CudaError>,
) -> Result<Vec<u64>, CudaError> {
    let mut counts = vec![0u64; experts];
    if n == 0 {
        return Ok(counts);
    }
    validate_routed_shape(op, hidden, top_k, experts)?;
    validate_routed_batch_io(op, x, out, router, bias_len, n, hidden, experts)?;
    let cap = scratch
        .ensure_pooled(cuda, n, experts, top_k, width, hidden, pool_step)?
        .cap_tokens;
    let TableRoutedBatchScratch {
        bufs,
        host,
        transfer,
        arena,
    } = scratch;
    let bufs = bufs.as_mut().expect("table batch bufs allocated");
    if n <= cap {
        run_chunk(bufs, host, transfer, arena, x, out, n, &mut counts)?;
        return Ok(counts);
    }
    run_batch_chunks(
        cuda,
        bufs,
        x,
        out,
        n,
        cap,
        hidden,
        accumulate,
        |bufs, chunk_in, chunk_out, cur| {
            run_chunk(
                bufs,
                host,
                transfer,
                arena,
                chunk_in,
                chunk_out,
                cur,
                &mut counts,
            )
        },
    )?;
    Ok(counts)
}

/// Runs `n` tokens through a host-resident level-table MoE layer by streaming
/// active-only expert chunks through the shared two-bank [`TablePrefillArena`]
/// owned by `scratch`, overlapping H2D DMA with grouped GPU compute and any
/// optional CPU host split.
#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_table_ffn_batch_arena(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    source: &ArenaSource<'_>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    scratch: &mut TableRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
    host_split: Option<HostExpertSplit<'_>>,
) -> Result<Vec<u64>, CudaError> {
    const OP: &str = "routed_table_ffn_batch_arena";
    let experts = source.experts();
    if n == 0 {
        return Ok(vec![0u64; experts]);
    }
    let width = source.intermediate();
    let hidden = source.hidden();
    let single_expert_bytes = source.single_expert_bytes()?;
    let bank_bytes = scratch.ensure_arena(cuda, experts, single_expert_bytes)?;
    let plan = ArenaLayerPlan::from_source(source, bank_bytes)?;
    run_streamed_batch_driver(
        cuda,
        OP,
        x,
        router,
        bias_len,
        out,
        n,
        experts,
        top_k,
        width,
        hidden,
        plan.bank_cap,
        accumulate,
        scratch,
        |bufs, host, transfer, arena_slot, chunk_in, chunk_out, cur, counts| {
            let arena = arena_slot.as_mut().expect("prefill arena allocated");
            routed_table_arena_chunk(
                cuda,
                blas,
                chunk_in,
                router,
                bias,
                bias_len,
                source,
                &plan,
                top_k,
                route_scale,
                norm_eps,
                router_score,
                activation,
                bufs,
                host,
                transfer,
                arena,
                chunk_out,
                cur,
                accumulate,
                counts,
                host_split,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_transfer::{
        MIN_UNPINNED_HOST_BYTES, can_pin_host_bytes, parse_meminfo_available_bytes,
        pin_experts_env_enabled,
    };
    use crate::moe::PinnedStackedLayout;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn host_pin_budget_fits_64g_inkling_and_caps_smaller_machines() {
        // 64 GiB laptop (~50 GiB available) pinning 24 x 533 MiB (~12.8 GB) layers.
        let layer_bytes: u64 = 533 * 1024 * 1024;
        let mut avail = 50 * GIB;
        let mut pinned = 0u64;
        for layer in 0..24 {
            assert!(
                can_pin_host_bytes(avail, pinned, layer_bytes),
                "layer {layer} should fit within 50 GiB available RAM"
            );
            avail -= layer_bytes;
            pinned += layer_bytes;
        }
        assert!(avail > 37 * GIB);

        // 16 GiB machine (~12 GiB available): caps at 55% floor (~6.6 GiB free).
        let mut avail_16g = 12 * GIB;
        let mut pinned_16g = 0u64;
        let mut pinned_layers = 0usize;
        for _ in 0..24 {
            if can_pin_host_bytes(avail_16g, pinned_16g, layer_bytes) {
                avail_16g -= layer_bytes;
                pinned_16g += layer_bytes;
                pinned_layers += 1;
            }
        }
        assert!(pinned_layers > 0 && pinned_layers < 24);
        assert!(avail_16g >= MIN_UNPINNED_HOST_BYTES);
        assert!(avail_16g * 100 >= 12 * GIB * 55);

        // Exact 6 GiB hard floor when 55% of MemAvailable is below 6 GiB.
        assert!(can_pin_host_bytes(10 * GIB, 0, 4 * GIB));
        assert!(!can_pin_host_bytes(10 * GIB, 0, 4 * GIB + 1));

        // Exact 55% floor when 55% of MemAvailable exceeds 6 GiB.
        assert!(can_pin_host_bytes(20 * GIB, 0, 9 * GIB));
        assert!(!can_pin_host_bytes(20 * GIB, 0, 9 * GIB + 1));
        assert!(can_pin_host_bytes(15 * GIB, 5 * GIB, 4 * GIB));
        assert!(!can_pin_host_bytes(15 * GIB, 5 * GIB, 4 * GIB + 1));

        // Low-RAM and degenerate requests are refused.
        assert!(!can_pin_host_bytes(5 * GIB, 0, 1024));
        assert!(!can_pin_host_bytes(50 * GIB, 0, 0));
    }

    #[test]
    fn meminfo_and_env_guard_parsing() {
        let sample = "\
MemTotal:       65536000 kB\n\
MemFree:        12345678 kB\n\
MemAvailable:   52428800 kB\n\
Buffers:         1024000 kB\n";
        assert_eq!(
            parse_meminfo_available_bytes(sample),
            Some(52_428_800 * 1024)
        );
        assert_eq!(parse_meminfo_available_bytes("MemTotal: 100 kB\n"), None);
        assert_eq!(
            parse_meminfo_available_bytes("MemAvailable: bad kB\n"),
            None
        );
        assert_eq!(
            parse_meminfo_available_bytes("MemAvailable: 1024 GB\n"),
            None
        );

        assert!(pin_experts_env_enabled(None));
        assert!(pin_experts_env_enabled(Some("1")));
        assert!(pin_experts_env_enabled(Some("true")));
        assert!(!pin_experts_env_enabled(Some("0")));
        assert!(!pin_experts_env_enabled(Some(" 0 ")));
        assert!(!pin_experts_env_enabled(Some("false")));
        assert!(!pin_experts_env_enabled(Some("OFF")));
        assert!(!pin_experts_env_enabled(Some("no")));
    }

    #[test]
    fn pinned_stacked_layout_aligns_regions_and_checks_run_bounds() {
        let layout = PinnedStackedLayout::compute(8, 100, 14, 70, 10).expect("valid layout");
        assert_eq!(layout.gu_q_off, 0);
        assert_eq!(layout.gu_q_len, 800);
        assert!(layout.gu_s_off.is_multiple_of(64));
        assert!(layout.gu_s_off >= layout.gu_q_off + layout.gu_q_len);
        assert_eq!(layout.gu_s_len, 112);
        assert!(layout.dn_q_off.is_multiple_of(64));
        assert!(layout.dn_q_off >= layout.gu_s_off + layout.gu_s_len);
        assert_eq!(layout.dn_q_len, 560);
        assert!(layout.dn_s_off.is_multiple_of(64));
        assert!(layout.dn_s_off >= layout.dn_q_off + layout.dn_q_len);
        assert_eq!(layout.dn_s_len, 80);
        assert_eq!(layout.total_bytes, layout.dn_s_off + layout.dn_s_len);

        assert_eq!(
            layout.gu_q_span(2, 3).unwrap(),
            (layout.gu_q_off + 200, 300)
        );
        assert_eq!(layout.gu_s_span(2, 3).unwrap(), (layout.gu_s_off + 28, 42));
        assert_eq!(
            layout.dn_q_span(5, 3).unwrap(),
            (layout.dn_q_off + 350, 210)
        );
        assert_eq!(layout.dn_s_span(5, 3).unwrap(), (layout.dn_s_off + 50, 30));
        assert_eq!(layout.gu_q_span(8, 0).unwrap(), (layout.gu_q_off + 800, 0));

        assert!(layout.gu_q_span(6, 3).is_err());
        assert!(layout.dn_s_span(8, 1).is_err());
        assert!(layout.gu_q_span(usize::MAX, 1).is_err());

        assert!(PinnedStackedLayout::compute(0, 64, 16, 64, 16).is_err());
        assert!(PinnedStackedLayout::compute(4, 64, 15, 64, 16).is_err());
        assert!(PinnedStackedLayout::compute(4, 64, 16, 64, 15).is_err());
        assert!(PinnedStackedLayout::compute(usize::MAX, 64, 16, 64, 16).is_err());
    }

    #[test]
    fn split_rates_measured_pinned_and_host_scaling() {
        assert_eq!(SplitRates::MEASURED_PINNED.stream_bytes_per_sec, 8.5e9);
        assert_eq!(
            SplitRates::MEASURED_PINNED.host_expert_bytes_per_sec,
            SplitRates::MEASURED.host_expert_bytes_per_sec
        );
        assert_eq!(
            SplitRates::MEASURED_PINNED.host_slot_macs_per_sec,
            SplitRates::MEASURED.host_slot_macs_per_sec
        );
        assert_eq!(
            SplitRates::MEASURED_PINNED.host_fixed_secs,
            SplitRates::MEASURED.host_fixed_secs
        );

        assert_eq!(
            SplitRates::scaled_for_host_with_stream(
                16,
                true,
                SplitRates::MEASURED_PINNED.stream_bytes_per_sec
            ),
            SplitRates::MEASURED_PINNED
        );

        let host = SplitRates::for_current_host();
        let pinned = SplitRates::for_current_host_pinned();
        assert_eq!(pinned.stream_bytes_per_sec, 8.5e9);
        assert_eq!(
            pinned.host_expert_bytes_per_sec,
            host.host_expert_bytes_per_sec
        );
        assert_eq!(pinned.host_slot_macs_per_sec, host.host_slot_macs_per_sec);
        assert_eq!(pinned.host_fixed_secs, host.host_fixed_secs);
    }

    #[test]
    fn should_prefer_host_only_batch_guards_short_prompts_on_tiny_pools() {
        // Inkling-2-Mini geometry: 128 experts, top_k=8, ~4.48 MiB/expert.
        let experts = 128usize;
        let top_k = 8usize;
        let expert_bytes = 4_700_000usize;
        let slot_macs = 3 * 2048 * 1536;
        let rates = SplitRates::MEASURED_PINNED;

        assert!(should_prefer_host_only_batch(
            36,
            experts,
            top_k,
            expert_bytes,
            slot_macs,
            2,
            &rates,
        ));
        assert!(should_prefer_host_only_batch(
            48,
            experts,
            top_k,
            expert_bytes,
            slot_macs,
            4,
            &rates,
        ));
        // Larger prompts use GPU pinned DMA + host split.
        assert!(!should_prefer_host_only_batch(
            49,
            experts,
            top_k,
            expert_bytes,
            slot_macs,
            2,
            &rates,
        ));
        assert!(!should_prefer_host_only_batch(
            128,
            experts,
            top_k,
            expert_bytes,
            slot_macs,
            2,
            &rates,
        ));
        // Larger pools or fully resident layers never take the CPU-only path.
        assert!(!should_prefer_host_only_batch(
            36,
            experts,
            top_k,
            expert_bytes,
            slot_macs,
            8,
            &rates,
        ));
        assert!(!should_prefer_host_only_batch(
            36,
            experts,
            top_k,
            expert_bytes,
            slot_macs,
            128,
            &rates,
        ));
        // Degenerate zero inputs return false.
        assert!(!should_prefer_host_only_batch(
            0,
            experts,
            top_k,
            expert_bytes,
            slot_macs,
            2,
            &rates,
        ));
        assert!(!should_prefer_host_only_batch(
            36,
            0,
            top_k,
            expert_bytes,
            slot_macs,
            2,
            &rates,
        ));
        assert!(!should_prefer_host_only_batch(
            36,
            experts,
            0,
            expert_bytes,
            slot_macs,
            2,
            &rates,
        ));
        // Tiny synthetic experts stay on the streaming path because fixed host
        // sync overhead exceeds microsecond DMA time.
        assert!(!should_prefer_host_only_batch(
            24,
            8,
            2,
            7_000,
            3 * 64 * 64,
            2,
            &rates,
        ));
    }

    #[test]
    fn choose_host_experts_with_pinned_rates_scales_smoothly_across_batch_sizes() {
        let experts = 128usize;
        let expert_bytes = 4_700_000usize;
        let slot_macs = 3 * 2048 * 1536;
        let pinned = SplitRates::MEASURED_PINNED;

        let mut counts_36 = vec![2usize; experts];
        for c in counts_36.iter_mut().take(32) {
            *c = 3;
        }
        let counts_128 = vec![8usize; experts];
        let counts_512 = vec![32usize; experts];

        let taken = |counts: &[usize], rates: &SplitRates| {
            choose_host_experts(counts, expert_bytes, slot_macs, rates)
                .into_iter()
                .filter(|&h| h)
                .count()
        };

        let host_36 = taken(&counts_36, &pinned);
        let host_128 = taken(&counts_128, &pinned);
        let host_512 = taken(&counts_512, &pinned);
        let host_128_unpinned = taken(&counts_128, &SplitRates::MEASURED);

        assert!(
            host_36 > host_128 && host_128 > host_512 && host_512 > 0,
            "host share should decline smoothly as tokens/expert grows: n36={host_36}, n128={host_128}, n512={host_512}"
        );
        assert!(
            host_36 < experts,
            "split still leaves work on the GPU at n=36 ({host_36}/{experts})"
        );
        assert!(
            host_128 < host_128_unpinned,
            "faster pinned DMA should keep more experts on GPU ({host_128} vs {host_128_unpinned})"
        );
    }
}
