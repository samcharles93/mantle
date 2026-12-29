//! Pooled and host-split routed FFN batch path.

use super::{
    HostGroupScratch, MOE_BATCH_TILE_M, RoutedActivation, TABLE_MMA_TILE_M, TableBatchBufs,
    TableExpertPool, TableRoutedBatchScratch, activate_and_quantize, build_expert_groups_tiled,
    launch_table_grouped_down, launch_table_grouped_gate_up, plan_ptrs, quantize_x_batch,
    route_batch, run_batch_chunks, table_grouped_use_mma, validate_routed_batch_io,
    validate_routed_shape, weighted_reduce_batch,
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

pub(super) fn enqueue_pooled_chunk(
    pool: &mut TableExpertPool,
    upload: &mut impl FnMut(&mut TableExpertPool, &[usize]) -> Result<(), CudaError>,
    transfer_slot: &mut Option<StreamTransfer>,
    chunk: &PooledChunkWork,
) -> Result<bool, CudaError> {
    let transfer = transfer_slot.take().expect("stream transfer initialised");
    pool.attach_transfer(transfer, chunk.bank);
    let res = upload(pool, &chunk.ids);
    let (transfer, did_async) = pool.detach_transfer();
    *transfer_slot = Some(transfer);
    res?;
    Ok(did_async)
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

/// Splits the routed batch whose indices are in `host.indices`: experts the
/// CPU should take are removed from the device's routing (their slots become
/// `-1`, which the grouping and the weighted reduce both skip) and returned
/// as host work. `None` leaves every expert on the device.
#[allow(clippy::too_many_arguments)]
pub(super) fn take_host_experts<'a>(
    cuda: &Cuda,
    split: HostExpertSplit<'a>,
    pool: &TableExpertPool,
    x: &DeviceBuffer,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    n: usize,
    top_k: usize,
) -> Result<Option<HostExpertWork<'a>>, CudaError> {
    let experts = pool.experts();
    let hidden = pool.hidden();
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
    let expert_bytes = pool.byte_len() / pool.cap().max(1);
    let on_host = choose_host_experts(
        &routed,
        expert_bytes,
        3 * hidden * pool.intermediate(),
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

#[allow(clippy::too_many_arguments)]
pub(super) fn routed_table_pooled_chunk(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    pool: &mut TableExpertPool,
    upload: &mut impl FnMut(&mut TableExpertPool, &[usize]) -> Result<(), CudaError>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    transfer_slot: &mut Option<StreamTransfer>,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
    counts: &mut [u64],
    host_split: Option<HostExpertSplit<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch_pooled";
    let hidden = pool.hidden();
    let experts = pool.experts();
    let width = pool.intermediate();
    let x_bpr = hidden.div_ceil(32);
    let act_bpr = width.div_ceil(32);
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
            take_host_experts(cuda, split, pool, x, bufs, host, n, top_k)?
        }
        None => None,
    };
    let mut device_part = || -> Result<(), CudaError> {
        let use_mma = table_grouped_use_mma(cuda, pool.layout(), width, hidden);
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

        let num_tiles = grouped.num_tiles;
        let double_buffer = pool.can_double_buffer();
        let step = pool.prefill_step();
        let mut chunks: Vec<PooledChunkWork> = Vec::new();
        let mut tile0 = 0usize;
        let mut row0 = 0usize;
        let mut max_chunk_rows = 0usize;
        for (chunk_idx, base) in (0..experts).step_by(step).enumerate() {
            let end = (base + step).min(experts);
            let mut ids = Vec::with_capacity(end - base);
            let mut tiles = 0usize;
            let mut rows = 0usize;
            for (e, &c) in host.counts.iter().enumerate().take(end).skip(base) {
                if c > 0 {
                    ids.push(e);
                    rows += c;
                    tiles += c.div_ceil(tile_m);
                }
            }
            let (tile_off, row_off) = (tile0, row0);
            tile0 += tiles;
            row0 += rows;
            if tiles == 0 {
                continue;
            }
            // Rebase this chunk's tile offsets to `0..rows` so `gate_up`, `act_xq`,
            // and `act_xs` only hold one chunk's rows at a time.
            let row_off_i32 = i32::try_from(row_off)
                .map_err(|_| CudaError::invalid(OP, "chunk row offset overflows i32"))?;
            for t in tile_off..tile_off + tiles {
                host.plan[num_tiles + t] -= row_off_i32;
            }
            max_chunk_rows = max_chunk_rows.max(rows);
            chunks.push(PooledChunkWork {
                ids,
                tile_off,
                tiles,
                row_off,
                rows,
                bank: if double_buffer { chunk_idx & 1 } else { 0 },
            });
        }
        bufs.ensure_gate_up_rows(cuda, max_chunk_rows, width)?;
        if transfer_slot.is_none() {
            *transfer_slot = Some(StreamTransfer::new()?);
        }
        // Guard both VRAM banks against any prior work still queued on `cuda.stream`
        // before launching activation quantisation so chunk 0's H2D overlaps with it.
        if let Some(transfer) = transfer_slot.as_mut() {
            transfer.record_compute_done(0, cuda.stream)?;
            if double_buffer {
                transfer.record_compute_done(1, cuda.stream)?;
            }
        }
        bufs.plan.upload_i32_prefix(cuda, &host.plan)?;
        // Prime chunk 0 so its H2D DMA overlaps with `quant_decode_quantize_x_*`.
        let mut chunk_async = enqueue_pooled_chunk(pool, upload, transfer_slot, &chunks[0])?;

        quantize_x_batch(
            cuda,
            pool.layout().gate_up_wants_rht64(),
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

        for idx in 0..chunks.len() {
            let chunk = &chunks[idx];
            if chunk_async && let Some(transfer) = transfer_slot.as_ref() {
                transfer.wait_h2d_on_compute(chunk.bank, cuda.stream)?;
            }
            let ptrs = plan_ptrs(
                &bufs.plan,
                grouped,
                chunk.tile_off,
                chunk.tiles,
                chunk.row_off,
                chunk.rows,
                OP,
            )?;
            let num_tiles_c = dim(OP, "num_tiles", chunk.tiles)?;
            let gate_out = bufs.gate_up.f32_ptr(OP)?;
            let (down, gu_layout) = launch_table_grouped_gate_up(
                cuda,
                OP,
                pool.layout(),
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
            let act_xq = bufs.act_xq.i8_ptr(OP)?;
            let act_xs = bufs.act_xs.f32_ptr(OP)?;
            let rows_c = dim(OP, "active_rows", chunk.rows)?;
            activate_and_quantize(
                cuda, OP, down, gate_out, act_xq, act_xs, width_c, act_bpr_c, rows_c, gu_layout,
                activation,
            )?;
            launch_table_grouped_down(
                cuda,
                OP,
                down,
                &ptrs,
                act_xq,
                act_xs,
                bufs.expert_out.f32_ptr(OP)?,
                hidden_c,
                num_tiles_c,
                experts_c,
                width_c,
                act_bpr_c,
                use_mma,
            )?;
            if let Some(transfer) = transfer_slot.as_mut() {
                transfer.record_compute_done(chunk.bank, cuda.stream)?;
            }
            // While `cuda.stream` executes `chunk` on `chunk.bank`, stage and DMA
            // the next chunk into the opposite bank on `h2d_stream`.
            if idx + 1 < chunks.len() {
                chunk_async = enqueue_pooled_chunk(pool, upload, transfer_slot, &chunks[idx + 1])?;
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
    };
    let Some(work) = host_work else {
        let _span = span!(cuda, Op::MoeStream, Cost::traffic(0), "moe_stream");
        return device_part();
    };
    // The host experts run on their own thread while this one drives the
    // device stream, so the two overlap. Their rows are added after the
    // device reduce, which has already skipped their masked slots.
    let host_rows = {
        let _span = span!(cuda, Op::MoeStream, Cost::traffic(0), "moe_stream");
        std::thread::scope(|scope| {
            let host_thread = scope.spawn(|| work.run(hidden));
            let device = device_part();
            let host_rows = host_thread
                .join()
                .unwrap_or_else(|_| Err(CudaError::invalid(OP, "host expert thread panicked")));
            device.and(host_rows)
        })?
    };
    let _span = span!(cuda, Op::MoeHostMerge, Cost::traffic(0), "moe_host_merge");
    bufs.expert_out.upload_f32_at(cuda, 0, &host_rows)?;
    crate::add_vectors_n(cuda, out, &bufs.expert_out, n * hidden)
}

/// Runs `n` tokens through a level-table MoE layer whose experts live
/// in a bounded device [`TableExpertPool`], streaming each aligned expert
/// range through the pool once. `upload` loads that range's experts into the
/// pool; the returned vector holds how many route slots each expert served.
#[allow(clippy::too_many_arguments)]
pub fn routed_table_ffn_batch_pooled(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    pool: &mut TableExpertPool,
    upload: &mut impl FnMut(&mut TableExpertPool, &[usize]) -> Result<(), CudaError>,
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
    const OP: &str = "routed_table_ffn_batch_pooled";
    let hidden = pool.hidden();
    let experts = pool.experts();
    let width = pool.intermediate();
    let mut counts = vec![0u64; experts];
    if n == 0 {
        return Ok(counts);
    }
    validate_routed_shape(OP, hidden, top_k, experts)?;
    validate_routed_batch_io(OP, x, out, router, bias_len, n, hidden, experts)?;
    let pool_step = pool.prefill_step();
    let cap = scratch
        .ensure_pooled(cuda, n, experts, top_k, width, hidden, pool_step)?
        .cap_tokens;
    let bufs = scratch.bufs.as_mut().expect("table batch bufs allocated");
    let host = &mut scratch.host;
    let transfer = &mut scratch.transfer;
    if n <= cap {
        return routed_table_pooled_chunk(
            cuda,
            blas,
            x,
            router,
            bias,
            bias_len,
            pool,
            upload,
            top_k,
            route_scale,
            norm_eps,
            router_score,
            activation,
            bufs,
            host,
            transfer,
            out,
            n,
            accumulate,
            &mut counts,
            host_split,
        )
        .map(|()| counts);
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
            routed_table_pooled_chunk(
                cuda,
                blas,
                chunk_in,
                router,
                bias,
                bias_len,
                pool,
                upload,
                top_k,
                route_scale,
                norm_eps,
                router_score,
                activation,
                bufs,
                host,
                transfer,
                chunk_out,
                cur,
                accumulate,
                &mut counts,
                host_split,
            )
        },
    )?;
    Ok(counts)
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
