//! Pooled and host-split routed FFN batch path.

use super::{
    HostGroupScratch, MOE_BATCH_TILE_M, RoutedActivation, TABLE_MMA_TILE_M, TableBatchBufs,
    TableExpertPool, TableRoutedBatchScratch, build_expert_groups_tiled, check_router_buffer,
    launch_table_grouped_down, launch_table_grouped_gate_up, pooled_plan_ptrs,
    project_router_batch, score_mode, table_grouped_use_mma, weighted_reduce_batch,
};
use crate::ffi;
use crate::host_transfer::StreamTransfer;
use crate::{
    Blas, Cuda, CudaError, DType, DeviceBuffer, check, dim, moe_router_batch,
    quant_decode_quantize_x_batch, quant_decode_quantize_x_rht64_batch,
};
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
    project_router_batch(
        cuda,
        blas,
        &mut bufs.logits,
        router,
        x,
        &mut bufs.x_bf16,
        n,
        experts,
        hidden,
    )?;
    moe_router_batch(
        cuda,
        &mut bufs.logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        n,
        &mut bufs.indices,
        &mut bufs.weights,
    )?;

    host.indices.resize(n * top_k, 0);
    bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
    for &eid in &host.indices {
        if let Ok(e) = usize::try_from(eid)
            && e < experts
        {
            counts[e] += 1;
        }
    }
    let host_work = match host_split {
        Some(split) => take_host_experts(cuda, split, pool, x, bufs, host, n, top_k)?,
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
        let step = if double_buffer {
            pool.cap() / 2
        } else {
            pool.cap()
        };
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

        if pool.layout().gate_up_wants_rht64() {
            quant_decode_quantize_x_rht64_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        } else {
            quant_decode_quantize_x_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        }

        let experts_c = dim(OP, "experts", experts)?;
        let hidden_c = dim(OP, "hidden", hidden)?;
        let width_c = dim(OP, "width", width)?;
        let x_bpr_c = dim(OP, "x_bpr", x_bpr)?;
        let act_bpr_c = dim(OP, "act_bpr", act_bpr)?;
        let (gate_cap, up_cap) = activation.caps();
        let xq = bufs.x_xq.i8_const(OP)?;
        let xs = bufs.x_xs.f32_const(OP)?;

        for idx in 0..chunks.len() {
            let chunk = &chunks[idx];
            if chunk_async && let Some(transfer) = transfer_slot.as_ref() {
                transfer.wait_h2d_on_compute(chunk.bank, cuda.stream)?;
            }
            let ptrs = pooled_plan_ptrs(
                &bufs.plan,
                num_tiles,
                grouped.total_active,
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
            // SAFETY: `gate_out`, `act_xq`, and `act_xs` were ensured to hold at
            // least `chunk.rows` rows in chunk-local `0..chunk.rows` coordinates.
            check(
                unsafe {
                    if down.wants_rht64() {
                        ffi::mantleCudaMoeActQuantizeRht64(
                            gate_out,
                            act_xq,
                            act_xs,
                            width_c,
                            act_bpr_c,
                            rows_c,
                            gu_layout as i32,
                            activation.code(),
                            gate_cap,
                            up_cap,
                            cuda.stream,
                        )
                    } else {
                        ffi::mantleCudaMoeActQuantize(
                            gate_out,
                            act_xq,
                            act_xs,
                            width_c,
                            act_bpr_c,
                            rows_c,
                            gu_layout as i32,
                            activation.code(),
                            gate_cap,
                            up_cap,
                            cuda.stream,
                        )
                    }
                },
                OP,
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
        return device_part();
    };
    // The host experts run on their own thread while this one drives the
    // device stream, so the two overlap. Their rows are added after the
    // device reduce, which has already skipped their masked slots.
    let host_rows = std::thread::scope(|scope| {
        let host_thread = scope.spawn(|| work.run(hidden));
        let device = device_part();
        let host_rows = host_thread
            .join()
            .unwrap_or_else(|_| Err(CudaError::invalid(OP, "host expert thread panicked")));
        device.and(host_rows)
    })?;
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
    if hidden == 0 || top_k == 0 || top_k > experts {
        return Err(CudaError::invalid(
            OP,
            format!("invalid routed shape: hidden {hidden}, top_k {top_k}, experts {experts}"),
        ));
    }
    let io_need = n
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n * hidden overflows usize"))?;
    if x.dtype() != DType::F32 || x.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("x must hold at least {io_need} f32 values"),
        ));
    }
    if out.dtype() != DType::F32 || out.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("out must hold at least {io_need} f32 values"),
        ));
    }
    check_router_buffer(OP, router, experts, hidden)?;
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }
    let pool_step = if pool.can_double_buffer() {
        pool.cap() / 2
    } else {
        pool.cap()
    };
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

    let chunk_in = bufs.chunk_in.take().expect("chunk_in allocated");
    let mut chunk_out = bufs.chunk_out.take().expect("chunk_out allocated");
    let mut result = Ok(());
    for start in (0..n).step_by(cap) {
        let cur = (n - start).min(cap);
        let elems = cur * hidden;
        let step = (|| -> Result<(), CudaError> {
            chunk_in.copy_device_range(cuda, &chunk_in, 0, x, start * hidden, elems)?;
            if accumulate {
                chunk_out.copy_device_range(cuda, &chunk_out, 0, out, start * hidden, elems)?;
            }
            routed_table_pooled_chunk(
                cuda,
                blas,
                &chunk_in,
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
                &mut chunk_out,
                cur,
                accumulate,
                &mut counts,
                host_split,
            )?;
            out.copy_device_range(cuda, out, start * hidden, &chunk_out, 0, elems)
        })();
        if let Err(err) = step {
            result = Err(err);
            break;
        }
    }
    bufs.chunk_in = Some(chunk_in);
    bufs.chunk_out = Some(chunk_out);
    result.map(|()| counts)
}
