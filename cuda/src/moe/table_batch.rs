//! Level-table grouped batch routed FFN.

use super::{
    BatchChunkIo, HostGroupScratch, MOE_BATCH_TILE_M, POOLED_MOE_SCRATCH_HEADROOM, PlanPtrs,
    RoutedActivation, SMALL_BATCH_DIRECT_MAX, TABLE_MMA_TILE_M, TableExpertLayout,
    TableExpertMatrix, TableExpertPool, TableGateUpLayout, activate_and_quantize,
    build_expert_groups_tiled, choose_chunk_cap, choose_pooled_chunk_cap, plan_ptrs,
    quantize_x_batch, route_batch, routed_table_direct_steps, run_batch_chunks,
    table_grouped_use_mma, validate_routed_batch_io, validate_routed_shape, weighted_reduce_batch,
};
use crate::ffi;
use crate::host_transfer::StreamTransfer;
use crate::{Blas, Cuda, CudaError, DeviceBuffer, PinnedBuffer, check, dim};
use mantle_engine::RouterScore;

pub(crate) struct TableBatchBufs {
    pub(super) cap_tokens: usize,
    pub(super) gate_up_rows: usize,
    pub(super) logits: DeviceBuffer,
    pub(super) indices: DeviceBuffer,
    pub(super) weights: DeviceBuffer,
    pub(super) plan: DeviceBuffer,
    pub(super) x_xq: DeviceBuffer,
    pub(super) x_xs: DeviceBuffer,
    pub(super) x_bf16: Option<DeviceBuffer>,
    pub(super) gate_up: DeviceBuffer,
    pub(super) act_xq: DeviceBuffer,
    pub(super) act_xs: DeviceBuffer,
    pub(super) expert_out: DeviceBuffer,
    pub(super) chunk_in: Option<DeviceBuffer>,
    pub(super) chunk_out: Option<DeviceBuffer>,
}

impl TableBatchBufs {
    pub(super) fn alloc(
        cuda: &Cuda,
        cap_tokens: usize,
        gate_up_rows: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
        need_chunk_io: bool,
    ) -> Result<Self, CudaError> {
        let slots = cap_tokens * top_k;
        let gu_rows = gate_up_rows.max(1);
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        let chunk_in = if need_chunk_io {
            Some(cuda.alloc_f32(cap_tokens * hidden)?)
        } else {
            None
        };
        let chunk_out = if need_chunk_io {
            Some(cuda.alloc_f32(cap_tokens * hidden)?)
        } else {
            None
        };
        Ok(Self {
            cap_tokens,
            gate_up_rows: gu_rows,
            logits: cuda.alloc_f32(cap_tokens * experts)?,
            indices: cuda.alloc_i32(slots)?,
            weights: cuda.alloc_f32(slots)?,
            plan: cuda.alloc_i32(5 * slots)?,
            x_xq: cuda.alloc_i8(cap_tokens * x_bpr * 32)?,
            x_xs: cuda.alloc_f32(cap_tokens * x_bpr)?,
            x_bf16: None,
            gate_up: cuda.alloc_f32(gu_rows * 2 * width)?,
            act_xq: cuda.alloc_i8(gu_rows * act_bpr * 32)?,
            act_xs: cuda.alloc_f32(gu_rows * act_bpr)?,
            expert_out: cuda.alloc_f32(slots * hidden)?,
            chunk_in,
            chunk_out,
        })
    }

    pub(super) fn non_pooled_cap(&self, top_k: usize) -> usize {
        self.cap_tokens.min(self.gate_up_rows / top_k.max(1))
    }

    pub(super) fn ensure_gate_up_rows(
        &mut self,
        cuda: &Cuda,
        need_rows: usize,
        width: usize,
    ) -> Result<(), CudaError> {
        let act_bpr = width.div_ceil(32);
        if self.gate_up_rows >= need_rows
            && self.gate_up.len() >= need_rows * 2 * width
            && self.act_xq.len() >= need_rows * act_bpr * 32
            && self.act_xs.len() >= need_rows * act_bpr
        {
            return Ok(());
        }
        let rows = need_rows.max(1);
        self.gate_up = cuda.alloc_f32(rows * 2 * width)?;
        self.act_xq = cuda.alloc_i8(rows * act_bpr * 32)?;
        self.act_xs = cuda.alloc_f32(rows * act_bpr)?;
        self.gate_up_rows = rows;
        Ok(())
    }

    pub(super) fn covers(
        &self,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> bool {
        let cap = self.non_pooled_cap(top_k);
        if cap == 0 {
            return false;
        }
        let slots = cap * top_k;
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        let io_ok = n <= cap
            || (self
                .chunk_in
                .as_ref()
                .is_some_and(|b| b.len() >= cap * hidden)
                && self
                    .chunk_out
                    .as_ref()
                    .is_some_and(|b| b.len() >= cap * hidden));
        self.logits.len() >= cap * experts
            && self.indices.len() >= slots
            && self.weights.len() >= slots
            && self.plan.len() >= 5 * slots
            && self.x_xq.len() >= cap * x_bpr * 32
            && self.x_xs.len() >= cap * x_bpr
            && self.gate_up.len() >= slots * 2 * width
            && self.act_xq.len() >= slots * act_bpr * 32
            && self.act_xs.len() >= slots * act_bpr
            && self.expert_out.len() >= slots * hidden
            && io_ok
    }

    pub(super) fn covers_pooled(
        &self,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> bool {
        let cap = self.cap_tokens;
        let slots = cap * top_k;
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        let io_ok = n <= cap
            || (self
                .chunk_in
                .as_ref()
                .is_some_and(|b| b.len() >= cap * hidden)
                && self
                    .chunk_out
                    .as_ref()
                    .is_some_and(|b| b.len() >= cap * hidden));
        self.logits.len() >= cap * experts
            && self.indices.len() >= slots
            && self.weights.len() >= slots
            && self.plan.len() >= 5 * slots
            && self.x_xq.len() >= cap * x_bpr * 32
            && self.x_xs.len() >= cap * x_bpr
            && self.gate_up.len() >= self.gate_up_rows * 2 * width
            && self.act_xq.len() >= self.gate_up_rows * act_bpr * 32
            && self.act_xs.len() >= self.gate_up_rows * act_bpr
            && self.expert_out.len() >= slots * hidden
            && io_ok
    }
}

impl BatchChunkIo for TableBatchBufs {
    fn chunk_in_slot(&mut self) -> &mut Option<DeviceBuffer> {
        &mut self.chunk_in
    }

    fn chunk_out_slot(&mut self) -> &mut Option<DeviceBuffer> {
        &mut self.chunk_out
    }
}

/// Reusable prefill-scoped scratch for [`routed_table_ffn_batch`] and
/// [`routed_table_ffn_batch_pooled`].
///
/// Allocates lazily on first use with a bounded temporary VRAM budget and
/// releases all device memory and pinned staging buffers when dropped, leaving
/// load-time residency budgets untouched.
#[derive(Default)]
pub struct TableRoutedBatchScratch {
    pub(super) bufs: Option<TableBatchBufs>,
    pub(super) host: HostGroupScratch,
    pub(super) transfer: Option<StreamTransfer>,
}

impl TableRoutedBatchScratch {
    /// Device address of the active `TableBatchBufs` allocation (`0` if unallocated),
    /// used to key CUDA graphs so a reallocated scratch never replays stale pointers.
    pub fn bufs_addr(&self) -> usize {
        self.bufs.as_ref().map_or(0, |b| b.logits.address())
    }

    pub(crate) fn direct_cap(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> Result<usize, CudaError> {
        let target = n.clamp(1, SMALL_BATCH_DIRECT_MAX);
        let bufs = self.ensure(cuda, target, experts, top_k, width, hidden)?;
        Ok(bufs.non_pooled_cap(top_k).min(SMALL_BATCH_DIRECT_MAX))
    }

    pub(crate) fn ensure(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> Result<&mut TableBatchBufs, CudaError> {
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        let per_tok =
            experts * 4 + top_k * (28 + 2 * width * 4 + act_bpr * 36 + hidden * 4) + x_bpr * 36;
        let target = choose_chunk_cap(n, per_tok);
        let reuse = self.bufs.as_ref().is_some_and(|b| {
            b.non_pooled_cap(top_k) >= target && b.covers(n, experts, top_k, width, hidden)
        });
        if !reuse {
            self.bufs = None;
            let mut cap = target;
            loop {
                match TableBatchBufs::alloc(
                    cuda,
                    cap,
                    cap * top_k,
                    experts,
                    top_k,
                    width,
                    hidden,
                    n > cap,
                ) {
                    Ok(bufs) => {
                        self.bufs = Some(bufs);
                        break;
                    }
                    Err(_) if cap > 1 => cap = (cap / 2).max(1),
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(self.bufs.as_mut().expect("table batch bufs allocated"))
    }

    /// Allocates or reuses scratch for pooled streaming, decoupling
    /// `gate_up`/`act` rows (only needed for one expert chunk at a time) from
    /// `cap_tokens` so larger prompt batches stream host experts in one pass.
    pub(super) fn ensure_pooled(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
        pool_step: usize,
    ) -> Result<&mut TableBatchBufs, CudaError> {
        let x_bpr = hidden.div_ceil(32);
        let per_tok = experts * 4 + top_k * (28 + hidden * 4) + x_bpr * 36;
        let target = choose_pooled_chunk_cap(n, per_tok);
        let reuse = self.bufs.as_ref().is_some_and(|b| {
            b.cap_tokens >= target && b.covers_pooled(n, experts, top_k, width, hidden)
        });
        if !reuse {
            // Preserve existing `gate_up_rows` when non-pooled device layers
            // share this scratch so they do not reallocate on the next pass.
            let preserve_gu = self.bufs.as_ref().map_or(0, |b| b.gate_up_rows);
            let need_non_pooled_io = preserve_gu > 0 && n > (preserve_gu / top_k.max(1));
            self.bufs = None;
            let mut cap = target;
            loop {
                let est_chunk_rows = (cap * top_k * pool_step.max(1))
                    .div_ceil(experts.max(1))
                    .saturating_mul(2)
                    .clamp(top_k * 8, cap * top_k);
                let gu_rows = est_chunk_rows.max(preserve_gu).min(cap * top_k);
                let need_io = n > cap || need_non_pooled_io;
                match TableBatchBufs::alloc(
                    cuda, cap, gu_rows, experts, top_k, width, hidden, need_io,
                ) {
                    Ok(bufs) => {
                        let headroom_ok = cap == 1
                            || cuda
                                .mem_info()
                                .is_ok_and(|(free, _)| free >= POOLED_MOE_SCRATCH_HEADROOM);
                        if headroom_ok {
                            self.bufs = Some(bufs);
                            break;
                        }
                        drop(bufs);
                        cap = (cap / 2).max(1);
                    }
                    Err(_) if cap > 1 => cap = (cap / 2).max(1),
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(self.bufs.as_mut().expect("table batch bufs allocated"))
    }
}

/// Launches the expert-grouped gate/up projection for either separate or
/// stacked level-table layouts, returning the paired `down` matrix and the
/// row layout written into `gate_out`.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_table_grouped_gate_up<'a>(
    cuda: &Cuda,
    op: &'static str,
    experts_layout: &'a TableExpertLayout,
    ptrs: &PlanPtrs,
    xq: *const i8,
    xs: *const f32,
    gate_out: *mut f32,
    width: usize,
    num_tiles_c: i32,
    experts_c: i32,
    hidden_c: i32,
    x_bpr_c: i32,
    use_mma: bool,
) -> Result<(&'a TableExpertMatrix, TableGateUpLayout), CudaError> {
    let gu_hint = experts_layout.gate_up_format_hint();
    match experts_layout {
        TableExpertLayout::Separate { gate, up, down } => {
            let rows_c = dim(op, "intermediate", width)?;
            // SAFETY: descriptors cover `[experts, width, hidden]`, `ptrs`
            // hold validated tiles, and `gate_out` holds `n * top_k * 2 * width`
            // floats on a live stream.
            check(
                unsafe {
                    if use_mma {
                        ffi::mantleCudaMoeTableGroupedMma(
                            gate.q.u8_const(op)?,
                            gate.scales.u16_const(op)?,
                            gate.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            up.q.u8_const(op)?,
                            up.scales.u16_const(op)?,
                            up.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            gu_hint,
                            cuda.stream,
                        )
                    } else {
                        ffi::mantleCudaMoeTableGroupedDp4a(
                            gate.q.u8_const(op)?,
                            gate.scales.u16_const(op)?,
                            gate.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            up.q.u8_const(op)?,
                            up.scales.u16_const(op)?,
                            up.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            cuda.stream,
                        )
                    }
                },
                op,
            )?;
            Ok((down, TableGateUpLayout::Halves))
        }
        TableExpertLayout::Stacked {
            gate_up,
            down,
            layout,
        } => {
            let rows_c = dim(op, "gate_up_rows", 2 * width)?;
            // SAFETY: descriptors cover `[experts, 2 * width, hidden]`, `ptrs`
            // hold validated tiles, and `gate_out` holds `n * top_k * 2 * width`
            // floats on a live stream.
            check(
                unsafe {
                    if use_mma {
                        ffi::mantleCudaMoeTableGroupedMma(
                            gate_up.q.u8_const(op)?,
                            gate_up.scales.u16_const(op)?,
                            gate_up
                                .desc
                                .u8_const(op)?
                                .cast::<ffi::QuantTableExpertDesc>(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            gu_hint,
                            cuda.stream,
                        )
                    } else {
                        ffi::mantleCudaMoeTableGroupedDp4a(
                            gate_up.q.u8_const(op)?,
                            gate_up.scales.u16_const(op)?,
                            gate_up
                                .desc
                                .u8_const(op)?
                                .cast::<ffi::QuantTableExpertDesc>(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            cuda.stream,
                        )
                    }
                },
                op,
            )?;
            Ok((down, *layout))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_table_grouped_down(
    cuda: &Cuda,
    op: &'static str,
    down: &TableExpertMatrix,
    ptrs: &PlanPtrs,
    act_xq: *const i8,
    act_xs: *const f32,
    expert_out: *mut f32,
    hidden_c: i32,
    num_tiles_c: i32,
    experts_c: i32,
    width_c: i32,
    act_bpr_c: i32,
    use_mma: bool,
) -> Result<(), CudaError> {
    // SAFETY: `down` covers `[experts, hidden, width]`, `act_xq`/`act_xs` hold
    // contiguous grouped rows, and `expert_out` holds `n * top_k * hidden`.
    check(
        unsafe {
            if use_mma {
                ffi::mantleCudaMoeTableGroupedMma(
                    down.q.u8_const(op)?,
                    down.scales.u16_const(op)?,
                    down.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    std::ptr::null(),
                    ptrs.sorted_slots,
                    act_xq,
                    act_xs,
                    expert_out,
                    hidden_c,
                    num_tiles_c,
                    experts_c,
                    width_c,
                    act_bpr_c,
                    down.format_hint(),
                    cuda.stream,
                )
            } else {
                ffi::mantleCudaMoeTableGroupedDp4a(
                    down.q.u8_const(op)?,
                    down.scales.u16_const(op)?,
                    down.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    std::ptr::null(),
                    ptrs.sorted_slots,
                    act_xq,
                    act_xs,
                    expert_out,
                    hidden_c,
                    num_tiles_c,
                    experts_c,
                    width_c,
                    act_bpr_c,
                    cuda.stream,
                )
            }
        },
        op,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn routed_table_chunk(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    experts_layout: &TableExpertLayout,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch";
    let hidden = experts_layout.hidden();
    let experts = experts_layout.experts();
    let width = experts_layout.intermediate();
    let x_bpr = hidden.div_ceil(32);
    let act_bpr = width.div_ceil(32);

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

    let gu_rht64 = experts_layout.gate_up_wants_rht64();
    if n <= SMALL_BATCH_DIRECT_MAX {
        quantize_x_batch(
            cuda,
            gu_rht64,
            &mut bufs.x_xq,
            &mut bufs.x_xs,
            x,
            n,
            hidden,
            x_bpr,
        )?;
        return routed_table_direct_steps(
            cuda,
            OP,
            experts_layout,
            &bufs.indices,
            &bufs.weights,
            bufs.x_xq.i8_const(OP)?,
            bufs.x_xs.f32_const(OP)?,
            &mut bufs.gate_up,
            &mut bufs.act_xq,
            &mut bufs.act_xs,
            out,
            n,
            top_k,
            activation,
            accumulate,
            None,
        );
    }

    let use_mma = table_grouped_use_mma(cuda, experts_layout, width, hidden);
    let tile_m = if use_mma {
        TABLE_MMA_TILE_M
    } else {
        MOE_BATCH_TILE_M
    };
    host.indices.resize(n * top_k, 0);
    bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
    let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);

    if grouped.num_tiles > 0 {
        bufs.plan.upload_i32_prefix(cuda, &host.plan)?;
        quantize_x_batch(
            cuda,
            gu_rht64,
            &mut bufs.x_xq,
            &mut bufs.x_xs,
            x,
            n,
            hidden,
            x_bpr,
        )?;
        let ptrs = plan_ptrs(
            &bufs.plan,
            grouped,
            0,
            grouped.num_tiles,
            0,
            grouped.total_active,
            OP,
        )?;

        let num_tiles_c = dim(OP, "num_tiles", grouped.num_tiles)?;
        let experts_c = dim(OP, "experts", experts)?;
        let hidden_c = dim(OP, "hidden", hidden)?;
        let x_bpr_c = dim(OP, "x_bpr", x_bpr)?;
        let x_xq_ptr = bufs.x_xq.i8_const(OP)?;
        let x_xs_ptr = bufs.x_xs.f32_const(OP)?;
        let gu_out_ptr = bufs.gate_up.f32_ptr(OP)?;

        let (down, gu_layout) = launch_table_grouped_gate_up(
            cuda,
            OP,
            experts_layout,
            &ptrs,
            x_xq_ptr,
            x_xs_ptr,
            gu_out_ptr,
            width,
            num_tiles_c,
            experts_c,
            hidden_c,
            x_bpr_c,
            use_mma,
        )?;

        let width_c = dim(OP, "width", width)?;
        let act_bpr_c = dim(OP, "act_bpr", act_bpr)?;
        let active_c = dim(OP, "total_active", grouped.total_active)?;
        let gate_out = bufs.gate_up.f32_const(OP)?;
        let act_xq = bufs.act_xq.i8_ptr(OP)?;
        let act_xs = bufs.act_xs.f32_ptr(OP)?;
        activate_and_quantize(
            cuda, OP, down, gate_out, act_xq, act_xs, width_c, act_bpr_c, active_c, gu_layout,
            activation,
        )?;

        launch_table_grouped_down(
            cuda,
            OP,
            down,
            &ptrs,
            bufs.act_xq.i8_const(OP)?,
            bufs.act_xs.f32_const(OP)?,
            bufs.expert_out.f32_ptr(OP)?,
            hidden_c,
            num_tiles_c,
            experts_c,
            width_c,
            act_bpr_c,
            use_mma,
        )?;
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
}

/// Runs `n` tokens through a level-table (`nq4` / `tq`) routed MoE block using
/// batched routing and expert-grouped multi-token GPU kernels.
#[allow(clippy::too_many_arguments)]
pub fn routed_table_ffn_batch(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    experts_layout: &TableExpertLayout,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    scratch: &mut TableRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch";
    if n == 0 {
        return Ok(());
    }
    let hidden = experts_layout.hidden();
    let experts = experts_layout.experts();
    let width = experts_layout.intermediate();
    validate_routed_shape(OP, hidden, top_k, experts)?;
    validate_routed_batch_io(OP, x, out, router, bias_len, n, hidden, experts)?;
    match experts_layout {
        TableExpertLayout::Separate { gate, up, .. } => {
            if gate.experts() != experts
                || up.experts() != experts
                || gate.rows() != width
                || up.rows() != width
                || gate.cols() != hidden
                || up.cols() != hidden
            {
                return Err(CudaError::invalid(OP, "separate expert shape mismatch"));
            }
        }
        TableExpertLayout::Stacked { gate_up, .. } => {
            if gate_up.experts() != experts
                || gate_up.rows() != 2 * width
                || gate_up.cols() != hidden
            {
                return Err(CudaError::invalid(OP, "stacked gate_up shape mismatch"));
            }
        }
    }

    let cap = scratch
        .ensure(cuda, n, experts, top_k, width, hidden)?
        .non_pooled_cap(top_k);
    let bufs = scratch.bufs.as_mut().expect("table batch bufs allocated");
    let host = &mut scratch.host;
    if n <= cap {
        return routed_table_chunk(
            cuda,
            blas,
            x,
            router,
            bias,
            bias_len,
            experts_layout,
            top_k,
            route_scale,
            norm_eps,
            router_score,
            activation,
            bufs,
            host,
            out,
            n,
            accumulate,
        );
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
            routed_table_chunk(
                cuda,
                blas,
                chunk_in,
                router,
                bias,
                bias_len,
                experts_layout,
                top_k,
                route_scale,
                norm_eps,
                router_score,
                activation,
                bufs,
                host,
                chunk_out,
                cur,
                accumulate,
            )
        },
    )
}

/// Routes `n` rows (`n <= SMALL_BATCH_DIRECT_MAX`) on the GPU into `scratch`
/// and queues async D2H copies of the `n * top_k` weights and indices into
/// `pinned_dst` with zero host synchronization.
pub fn route_table_batch_into_pinned(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    layout: &TableExpertLayout,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    scratch: &mut TableRoutedBatchScratch,
    n: usize,
    pinned_dst: &mut PinnedBuffer,
    weights_word_offset: usize,
    indices_word_offset: usize,
) -> Result<(), CudaError> {
    const OP: &str = "route_table_batch_into_pinned";
    if n == 0 || n > SMALL_BATCH_DIRECT_MAX {
        return Err(CudaError::invalid(
            OP,
            format!("n ({n}) must be in 1..={SMALL_BATCH_DIRECT_MAX}"),
        ));
    }
    let hidden = layout.hidden();
    let experts = layout.experts();
    let width = layout.intermediate();
    let bufs = scratch.ensure(cuda, n, experts, top_k, width, hidden)?;
    let cap = bufs.non_pooled_cap(top_k);
    if cap < n {
        return Err(CudaError::invalid(
            OP,
            format!("scratch capacity {cap} < n {n}"),
        ));
    }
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
    let total_slots = n * top_k;
    bufs.weights.download_words_into_pinned_at(
        cuda,
        pinned_dst,
        weights_word_offset,
        total_slots,
    )?;
    bufs.indices.download_words_into_pinned_at(
        cuda,
        pinned_dst,
        indices_word_offset,
        total_slots,
    )?;
    Ok(())
}

/// Masks `scratch` routing on the GPU against `pool`'s resident mask and runs
/// `routed_table_direct_steps` over `n` rows (`n <= SMALL_BATCH_DIRECT_MAX`)
/// with zero host synchronization or routing H2D upload.
pub fn routed_table_ffn_batch_masked(
    cuda: &Cuda,
    x: &DeviceBuffer,
    pool: &TableExpertPool,
    top_k: usize,
    activation: RoutedActivation,
    scratch: &mut TableRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch_masked";
    if n == 0 || n > SMALL_BATCH_DIRECT_MAX {
        return Err(CudaError::invalid(
            OP,
            format!("n ({n}) must be in 1..={SMALL_BATCH_DIRECT_MAX}"),
        ));
    }
    let layout = pool.layout();
    let hidden = layout.hidden();
    let experts = layout.experts();
    let width = layout.intermediate();
    let x_bpr = hidden.div_ceil(32);
    let bufs = scratch.ensure(cuda, n, experts, top_k, width, hidden)?;
    let cap = bufs.non_pooled_cap(top_k);
    if cap < n {
        return Err(CudaError::invalid(
            OP,
            format!("scratch capacity {cap} < n {n}"),
        ));
    }
    pool.mask_resident_routing(cuda, &mut bufs.indices, &mut bufs.weights, n * top_k)?;
    quantize_x_batch(
        cuda,
        layout.gate_up_wants_rht64(),
        &mut bufs.x_xq,
        &mut bufs.x_xs,
        x,
        n,
        hidden,
        x_bpr,
    )?;
    routed_table_direct_steps(
        cuda,
        OP,
        layout,
        &bufs.indices,
        &bufs.weights,
        bufs.x_xq.i8_const(OP)?,
        bufs.x_xs.f32_const(OP)?,
        &mut bufs.gate_up,
        &mut bufs.act_xq,
        &mut bufs.act_xs,
        out,
        n,
        top_k,
        activation,
        accumulate,
        None,
    )
}
