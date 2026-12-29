//! Level-table grouped batch routed FFN.

use super::{
    BatchChunkIo, GPU_EXPERT_GROUP_MAX_EXPERTS, GroupedPlan, HostGroupScratch, HostSplitScratch,
    MOE_BATCH_TILE_M, POOLED_MOE_SCRATCH_HEADROOM, PlanPtrs, RoutedActivation,
    SMALL_BATCH_DIRECT_MAX, TABLE_MMA_TILE_M, TableExpertLayout, TableExpertPool,
    TableGateUpLayout, TableLayoutPtrs, TableMatrixPtrs, TablePrefillArena, activate_and_quantize,
    build_expert_groups_tiled, build_expert_groups_tiled_gpu, choose_chunk_cap,
    choose_pooled_chunk_cap, max_expert_group_tiles, plan_ptrs, quantize_x_batch, route_batch,
    routed_table_direct_steps, run_batch_chunks, table_grouped_use_mma_for_batch,
    validate_routed_batch_io, validate_routed_shape, weighted_reduce_batch,
};
use crate::ffi;
use crate::host_transfer::StreamTransfer;
use crate::{Blas, Cuda, CudaError, DeviceBuffer, PinnedBuffer, check, dim};
use mantle_engine::RouterScore;

pub(super) struct GateUpBufs {
    pub(super) gate_up: DeviceBuffer,
    pub(super) act_xq: DeviceBuffer,
    pub(super) act_xs: DeviceBuffer,
}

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
    pub(super) gate_up: Option<GateUpBufs>,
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
        chunk_io_cap: usize,
    ) -> Result<Self, CudaError> {
        let slots = cap_tokens * top_k;
        let gu_rows = gate_up_rows.max(1);
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        let chunk_in = if chunk_io_cap > 0 {
            Some(cuda.alloc_f32(chunk_io_cap * hidden)?)
        } else {
            None
        };
        let chunk_out = if chunk_io_cap > 0 {
            Some(cuda.alloc_f32(chunk_io_cap * hidden)?)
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
            gate_up: Some(GateUpBufs {
                gate_up: cuda.alloc_f32(gu_rows * 2 * width)?,
                act_xq: cuda.alloc_i8(gu_rows * act_bpr * 32)?,
                act_xs: cuda.alloc_f32(gu_rows * act_bpr)?,
            }),
            expert_out: cuda.alloc_f32(slots * hidden)?,
            chunk_in,
            chunk_out,
        })
    }

    pub(super) fn gate_up_bufs(&self, op: &'static str) -> Result<&GateUpBufs, CudaError> {
        self.gate_up
            .as_ref()
            .ok_or_else(|| CudaError::invalid(op, "missing MoE gate_up scratch buffers"))
    }

    pub(super) fn non_pooled_cap(&self, top_k: usize) -> usize {
        self.cap_tokens.min(self.gate_up_rows / top_k.max(1))
    }

    /// Maximum rows a non-pooled caller can process per chunk without
    /// exceeding either `gate_up` or the `chunk_in`/`chunk_out` staging pair
    /// (which may be narrower than `gate_up_rows / top_k` after a pooled host
    /// layer grows `gate_up_rows` for a skewed chunk).
    pub(super) fn non_pooled_chunk_cap(&self, n: usize, top_k: usize, hidden: usize) -> usize {
        let cap = self.non_pooled_cap(top_k);
        if n <= cap {
            return cap;
        }
        match (&self.chunk_in, &self.chunk_out) {
            (Some(ci), Some(co)) if hidden > 0 => cap.min(ci.len().min(co.len()) / hidden),
            _ => 0,
        }
    }

    pub(super) fn ensure_gate_up_rows(
        &mut self,
        cuda: &Cuda,
        need_rows: usize,
        width: usize,
    ) -> Result<(), CudaError> {
        let act_bpr = width.div_ceil(32);
        if self.gate_up_rows >= need_rows
            && self.gate_up.as_ref().is_some_and(|b| {
                b.gate_up.len() >= need_rows * 2 * width
                    && b.act_xq.len() >= need_rows * act_bpr * 32
                    && b.act_xs.len() >= need_rows * act_bpr
            })
        {
            return Ok(());
        }
        // Release the existing buffers before allocating larger ones so growth
        // never spikes to 2x peak VRAM under tight prefill headroom.
        self.gate_up = None;
        self.gate_up_rows = 0;
        let rows = need_rows.max(1);
        let gate_up = cuda.alloc_f32(rows * 2 * width)?;
        let act_xq = cuda.alloc_i8(rows * act_bpr * 32)?;
        let act_xs = cuda.alloc_f32(rows * act_bpr)?;
        self.gate_up = Some(GateUpBufs {
            gate_up,
            act_xq,
            act_xs,
        });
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
        let cap = self.non_pooled_chunk_cap(n, top_k, hidden);
        if cap == 0 {
            return false;
        }
        let slots = cap * top_k;
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        self.logits.len() >= cap * experts
            && self.indices.len() >= slots
            && self.weights.len() >= slots
            && self.plan.len() >= 5 * slots
            && self.x_xq.len() >= cap * x_bpr * 32
            && self.x_xs.len() >= cap * x_bpr
            && self.gate_up.as_ref().is_some_and(|b| {
                b.gate_up.len() >= slots * 2 * width
                    && b.act_xq.len() >= slots * act_bpr * 32
                    && b.act_xs.len() >= slots * act_bpr
            })
            && self.expert_out.len() >= slots * hidden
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
            && self.gate_up.as_ref().is_some_and(|b| {
                b.gate_up.len() >= self.gate_up_rows * 2 * width
                    && b.act_xq.len() >= self.gate_up_rows * act_bpr * 32
                    && b.act_xs.len() >= self.gate_up_rows * act_bpr
            })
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

/// Lightweight GPU routing-only buffers for host-only batches when full
/// [`TableBatchBufs`] are not allocated.
pub(super) struct RouteOnlyBufs {
    pub(super) logits: DeviceBuffer,
    pub(super) x_bf16: Option<DeviceBuffer>,
    pub(super) indices: DeviceBuffer,
    pub(super) weights: DeviceBuffer,
}

impl RouteOnlyBufs {
    fn covers(&self, n: usize, experts: usize, top_k: usize) -> bool {
        let slots = n * top_k;
        self.logits.len() >= n * experts
            && self.indices.len() >= slots
            && self.weights.len() >= slots
    }

    fn alloc(cuda: &Cuda, n: usize, experts: usize, top_k: usize) -> Result<Self, CudaError> {
        let slots = n * top_k;
        Ok(Self {
            logits: cuda.alloc_f32(n * experts)?,
            x_bf16: None,
            indices: cuda.alloc_i32(slots)?,
            weights: cuda.alloc_f32(slots)?,
        })
    }
}

/// Reusable prefill-scoped scratch for [`routed_table_ffn_batch`] and
/// [`routed_table_ffn_batch_arena`].
///
/// Allocates lazily on first use with a bounded temporary VRAM budget and
/// releases all device memory and pinned staging buffers when dropped, leaving
/// load-time residency budgets untouched.
#[derive(Default)]
pub struct TableRoutedBatchScratch {
    // Declared before `bufs` so `HostSplitScratch::drop` drains in-flight
    // pinned H2D transfers targeting `bufs` before `bufs` is freed.
    pub(super) split: HostSplitScratch,
    pub(super) bufs: Option<TableBatchBufs>,
    pub(super) route_only: Option<RouteOnlyBufs>,
    pub(super) host: HostGroupScratch,
    pub(super) transfer: Option<StreamTransfer>,
    // Declared after `transfer` so `StreamTransfer::drop` drains in-flight H2D
    // DMA before `TablePrefillArena` frees its device banks.
    pub(super) arena: Option<TablePrefillArena>,
}

impl TableRoutedBatchScratch {
    /// Device address of the active `TableBatchBufs` allocation (`0` if unallocated),
    /// used to key CUDA graphs so a reallocated scratch never replays stale pointers.
    pub fn bufs_addr(&self) -> usize {
        self.bufs.as_ref().map_or(0, |b| b.logits.address())
    }

    /// Active per-bank byte capacity of the shared prefill arena, or `None`
    /// when no arena has been allocated on this scratch.
    pub(crate) fn arena_bank_bytes(&self) -> Option<usize> {
        self.arena.as_ref().map(TablePrefillArena::bank_bytes)
    }

    #[cfg(test)]
    pub(crate) fn has_arena(&self) -> bool {
        self.arena.is_some()
    }

    /// Ensures the shared ping-pong prefill staging arena is allocated and
    /// large enough for `max_experts` descriptors and `max_single_expert_bytes`
    /// per bank, returning the per-bank byte capacity.
    pub(crate) fn ensure_arena(
        &mut self,
        cuda: &Cuda,
        max_experts: usize,
        max_single_expert_bytes: usize,
    ) -> Result<usize, CudaError> {
        let need_recreate = match self.arena.as_ref() {
            Some(arena) => {
                if arena.covers(max_experts, max_single_expert_bytes)? {
                    return Ok(arena.bank_bytes());
                }
                !arena.bank_fits(max_single_expert_bytes)?
            }
            None => true,
        };
        if !need_recreate {
            let arena = self.arena.as_mut().expect("arena allocated");
            arena.ensure_capacity(cuda, max_experts, max_single_expert_bytes)?;
            return Ok(arena.bank_bytes());
        }
        // Drain any pending copy or compute events referencing the old arena
        // banks before freeing them for reallocation.
        if let Some(transfer) = self.transfer.as_mut() {
            for bank in 0..2 {
                if transfer.h2d_pending[bank] {
                    transfer.h2d_done[bank].synchronize()?;
                    transfer.h2d_pending[bank] = false;
                }
                if transfer.compute_pending[bank] {
                    transfer.compute_done[bank].synchronize()?;
                    transfer.compute_pending[bank] = false;
                }
            }
        }
        let target_experts = self
            .arena
            .as_ref()
            .map_or(max_experts, |a| a.desc_cap_experts().max(max_experts));
        self.arena = None;
        let arena = TablePrefillArena::new(cuda, target_experts, max_single_expert_bytes)?;
        let bank_bytes = arena.bank_bytes();
        self.arena = Some(arena);
        Ok(bank_bytes)
    }

    #[cfg(test)]
    pub(super) fn set_arena_for_test(&mut self, arena: TablePrefillArena) {
        self.arena = Some(arena);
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
            b.non_pooled_chunk_cap(n, top_k, hidden) >= target
                && b.covers(n, experts, top_k, width, hidden)
        });
        // On hybrid device+host MoE models where the shared arena owns a wide
        // pooled `TableBatchBufs`, keep it instead of reallocating downward so
        // device layers run in GPU sub-chunks without thrashing host streaming.
        let pooled_reuse = self.arena.is_some()
            && self.bufs.as_ref().is_some_and(|b| {
                b.non_pooled_chunk_cap(n, top_k, hidden) >= 16.min(target)
                    && b.covers(n, experts, top_k, width, hidden)
            });
        if !reuse && !pooled_reuse {
            self.split.sync_pending_h2d()?;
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
                    if n > cap { cap } else { 0 },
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
    ///
    /// When `require_target` is `true` (used during outer prefill-batch probing),
    /// returns `Err` instead of silently shrinking `cap_tokens` below `target`
    /// so the caller steps down the outer chunk width rather than sub-chunking
    /// every host-MoE layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_pooled(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
        pool_step: usize,
        has_device_table: bool,
        require_target: bool,
    ) -> Result<&mut TableBatchBufs, CudaError> {
        self.ensure_pooled_with_headroom(
            cuda,
            n,
            experts,
            top_k,
            width,
            hidden,
            pool_step,
            has_device_table,
            require_target,
            POOLED_MOE_SCRATCH_HEADROOM,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_pooled_with_headroom(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
        pool_step: usize,
        has_device_table: bool,
        require_target: bool,
        min_free_headroom: usize,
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
            let need_non_pooled_io =
                has_device_table || (preserve_gu > 0 && n > (preserve_gu / top_k.max(1)));
            self.split.sync_pending_h2d()?;
            self.bufs = None;
            let mut cap = target;
            loop {
                let min_gu_rows = top_k * if has_device_table { 16 } else { 8 }.min(cap);
                let est_chunk_rows = (cap * top_k * pool_step.max(1))
                    .div_ceil(experts.max(1))
                    .saturating_mul(2)
                    .clamp(min_gu_rows, cap * top_k);
                let gu_rows = est_chunk_rows.max(preserve_gu).min(cap * top_k);
                let non_pooled_cap = gu_rows / top_k.max(1);
                let chunk_io_cap = if n > cap {
                    cap
                } else if need_non_pooled_io && n > non_pooled_cap {
                    non_pooled_cap
                } else {
                    0
                };
                match TableBatchBufs::alloc(
                    cuda,
                    cap,
                    gu_rows,
                    experts,
                    top_k,
                    width,
                    hidden,
                    chunk_io_cap,
                ) {
                    Ok(bufs) => {
                        let headroom_ok = (cap == 1 && !require_target)
                            || cuda
                                .mem_info()
                                .is_ok_and(|(free, _)| free >= min_free_headroom);
                        if headroom_ok {
                            self.bufs = Some(bufs);
                            break;
                        }
                        drop(bufs);
                        if require_target {
                            return Err(CudaError::invalid(
                                "TableRoutedBatchScratch::ensure_pooled",
                                format!(
                                    "insufficient VRAM headroom for pooled batch cap {cap} (< {min_free_headroom} B free)"
                                ),
                            ));
                        }
                        cap = (cap / 2).max(1);
                    }
                    Err(err) if require_target || cap <= 1 => return Err(err),
                    Err(_) => cap = (cap / 2).max(1),
                }
            }
        }
        Ok(self.bufs.as_mut().expect("table batch bufs allocated"))
    }
}

/// Launches the expert-grouped gate/up projection for either separate or
/// stacked level-table layouts, returning the paired `down` pointers and the
/// row layout written into `gate_out`.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_table_grouped_gate_up(
    cuda: &Cuda,
    op: &'static str,
    experts_layout: TableLayoutPtrs,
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
) -> Result<(TableMatrixPtrs, TableGateUpLayout), CudaError> {
    let gu_hint = experts_layout.gate_up_format_hint();
    match experts_layout {
        TableLayoutPtrs::Separate { gate, up, down } => {
            let rows_c = dim(op, "intermediate", width)?;
            // SAFETY: descriptors cover `[experts, width, hidden]`, `ptrs`
            // hold validated tiles, and `gate_out` holds `n * top_k * 2 * width`
            // floats on a live stream.
            check(
                unsafe {
                    if use_mma {
                        ffi::mantleCudaMoeTableGroupedMma(
                            gate.q,
                            gate.scales,
                            gate.desc,
                            up.q,
                            up.scales,
                            up.desc,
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
                            gate.q,
                            gate.scales,
                            gate.desc,
                            up.q,
                            up.scales,
                            up.desc,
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
        TableLayoutPtrs::Stacked {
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
                            gate_up.q,
                            gate_up.scales,
                            gate_up.desc,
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
                            gate_up.q,
                            gate_up.scales,
                            gate_up.desc,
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
            Ok((down, layout))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_table_grouped_down(
    cuda: &Cuda,
    op: &'static str,
    down: TableMatrixPtrs,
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
                    down.q,
                    down.scales,
                    down.desc,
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
                    down.format_hint,
                    cuda.stream,
                )
            } else {
                ffi::mantleCudaMoeTableGroupedDp4a(
                    down.q,
                    down.scales,
                    down.desc,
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
        let x_xq_ptr = bufs.x_xq.i8_const(OP)?;
        let x_xs_ptr = bufs.x_xs.f32_const(OP)?;
        let gu = bufs
            .gate_up
            .as_mut()
            .ok_or_else(|| CudaError::invalid(OP, "missing MoE gate_up scratch buffers"))?;
        return routed_table_direct_steps(
            cuda,
            OP,
            experts_layout,
            &bufs.indices,
            &bufs.weights,
            x_xq_ptr,
            x_xs_ptr,
            &mut gu.act_xq,
            &mut gu.act_xs,
            out,
            n,
            top_k,
            activation,
            accumulate,
            None,
        );
    }

    let use_mma =
        table_grouped_use_mma_for_batch(cuda, experts_layout, width, hidden, n, top_k, experts);
    let tile_m = if use_mma {
        TABLE_MMA_TILE_M
    } else {
        MOE_BATCH_TILE_M
    };
    let max_tiles = max_expert_group_tiles(n, top_k, experts, tile_m);
    let grouped = if experts <= GPU_EXPERT_GROUP_MAX_EXPERTS && max_tiles > 0 && max_tiles <= 65535
    {
        build_expert_groups_tiled_gpu(
            cuda,
            &bufs.indices,
            &mut bufs.plan,
            n,
            top_k,
            experts,
            tile_m,
            max_tiles,
            OP,
        )?;
        GroupedPlan {
            num_tiles: max_tiles,
            total_active: n * top_k,
        }
    } else {
        host.indices.resize(n * top_k, 0);
        bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
        let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);
        if grouped.num_tiles > 0 {
            bufs.plan.upload_i32_prefix(cuda, &host.plan)?;
        }
        grouped
    };

    if grouped.num_tiles > 0 {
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
        let gu = bufs.gate_up_bufs(OP)?;
        let gu_out_ptr = gu.gate_up.f32_ptr(OP)?;

        let layout_ptrs = experts_layout.as_ptrs(OP)?;
        let (down, gu_layout) = launch_table_grouped_gate_up(
            cuda,
            OP,
            layout_ptrs,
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
        let gate_out = gu.gate_up.f32_const(OP)?;
        let act_xq = gu.act_xq.i8_ptr(OP)?;
        let act_xs = gu.act_xs.f32_ptr(OP)?;
        activate_and_quantize(
            cuda,
            OP,
            down.wants_rht64,
            gate_out,
            act_xq,
            act_xs,
            width_c,
            act_bpr_c,
            active_c,
            gu_layout,
            activation,
        )?;

        launch_table_grouped_down(
            cuda,
            OP,
            down,
            &ptrs,
            gu.act_xq.i8_const(OP)?,
            gu.act_xs.f32_const(OP)?,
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
        .non_pooled_chunk_cap(n, top_k, hidden);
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

#[allow(clippy::too_many_arguments)]
fn route_and_stage_into_pinned(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    experts: usize,
    hidden: usize,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    logits: &mut DeviceBuffer,
    x_bf16: &mut Option<DeviceBuffer>,
    indices: &mut DeviceBuffer,
    weights: &mut DeviceBuffer,
    n: usize,
    pinned_dst: &mut PinnedBuffer,
    weights_word_offset: usize,
    indices_word_offset: usize,
) -> Result<(), CudaError> {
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
        logits,
        x_bf16,
        indices,
        weights,
    )?;
    let total_slots = n * top_k;
    weights.download_words_into_pinned_at(cuda, pinned_dst, weights_word_offset, total_slots)?;
    indices.download_words_into_pinned_at(cuda, pinned_dst, indices_word_offset, total_slots)?;
    Ok(())
}

/// Routes `n` rows on the GPU using existing `TableBatchBufs` when large
/// enough or lightweight routing-only buffers otherwise, and queues async D2H
/// copies of the `n * top_k` weights and indices into `pinned_dst` with zero
/// host synchronization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn route_host_batch_into_pinned(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    experts: usize,
    hidden: usize,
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
    if n == 0 {
        return Ok(());
    }
    let total_slots = n * top_k;
    let use_bufs = scratch.bufs.as_ref().is_some_and(|b| {
        b.logits.len() >= n * experts
            && b.indices.len() >= total_slots
            && b.weights.len() >= total_slots
    });
    let (logits, x_bf16, indices, weights) = if use_bufs {
        let b = scratch.bufs.as_mut().expect("table batch bufs allocated");
        (&mut b.logits, &mut b.x_bf16, &mut b.indices, &mut b.weights)
    } else {
        if scratch
            .route_only
            .as_ref()
            .is_none_or(|r| !r.covers(n, experts, top_k))
        {
            scratch.route_only = Some(RouteOnlyBufs::alloc(cuda, n, experts, top_k)?);
        }
        let r = scratch
            .route_only
            .as_mut()
            .expect("route-only bufs allocated");
        (&mut r.logits, &mut r.x_bf16, &mut r.indices, &mut r.weights)
    };
    route_and_stage_into_pinned(
        cuda,
        blas,
        x,
        router,
        bias,
        bias_len,
        experts,
        hidden,
        top_k,
        route_scale,
        norm_eps,
        router_score,
        logits,
        x_bf16,
        indices,
        weights,
        n,
        pinned_dst,
        weights_word_offset,
        indices_word_offset,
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
    route_and_stage_into_pinned(
        cuda,
        blas,
        x,
        router,
        bias,
        bias_len,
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
        n,
        pinned_dst,
        weights_word_offset,
        indices_word_offset,
    )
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
    let x_xq_ptr = bufs.x_xq.i8_const(OP)?;
    let x_xs_ptr = bufs.x_xs.f32_const(OP)?;
    let gu = bufs
        .gate_up
        .as_mut()
        .ok_or_else(|| CudaError::invalid(OP, "missing MoE gate_up scratch buffers"))?;
    routed_table_direct_steps(
        cuda,
        OP,
        layout,
        &bufs.indices,
        &bufs.weights,
        x_xq_ptr,
        x_xs_ptr,
        &mut gu.act_xq,
        &mut gu.act_xs,
        out,
        n,
        top_k,
        activation,
        accumulate,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::super::TableExpertMatrix;
    use super::*;
    use mantle_engine::model::Mat;

    fn make_table_mat(rows: usize, cols: usize, seed: usize, tq: bool) -> Mat {
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + 1) * (seed * 17 + 3)) % 97) as f32 * 0.03 - 1.4)
            .collect();
        let (dtype, payload) = if tq {
            mcf::encode_tq_tensor(&values, rows, cols, 64).expect("encode tq")
        } else {
            mcf::encode_nq_tensor(&values, rows, cols, 32).expect("encode nq4")
        };
        Mat::from_owned_raw(rows, cols, dtype, payload).expect("table mat")
    }

    #[test]
    fn routed_table_ffn_batch_gpu_grouping_bit_exact_with_cpu_plan() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        for &(label, n, experts, top_k, hidden, width, separate, accumulate) in &[
            (
                "stacked nq4 inkling-like low-m dp4a",
                30usize,
                128usize,
                8usize,
                64usize,
                64usize,
                false,
                false,
            ),
            ("stacked nq4 dense mma", 32, 8, 4, 64, 64, false, false),
            ("separate mixed dp4a ragged", 20, 12, 4, 70, 40, true, true),
        ] {
            let router: Vec<f32> = (0..experts * hidden)
                .map(|i| ((i % 29) as f32 * 0.05 - 0.7).sin() * 0.3)
                .collect();
            let xs: Vec<f32> = (0..n * hidden)
                .map(|i| {
                    let tok = i / hidden;
                    let col = i % hidden;
                    (((tok * 7 + col * 3 + 1) % 31) as f32 * 0.09 - 1.35).sin() * 0.75
                })
                .collect();
            let pre: Vec<f32> = (0..n * hidden)
                .map(|i| ((i % 23) as f32) * 0.02 - 0.2)
                .collect();

            let layout = if separate {
                let gates: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 1, e % 3 == 0))
                    .collect();
                let ups: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 31, false))
                    .collect();
                let downs: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(hidden, width, e + 61, e % 2 == 1))
                    .collect();
                let g_refs: Vec<&Mat> = gates.iter().collect();
                let u_refs: Vec<&Mat> = ups.iter().collect();
                let d_refs: Vec<&Mat> = downs.iter().collect();
                TableExpertLayout::Separate {
                    gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                    up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                    down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
                }
            } else {
                let gate_up = make_table_mat(experts * 2 * width, hidden, 11, false);
                let down = make_table_mat(experts * hidden, width, 23, false);
                TableExpertLayout::Stacked {
                    gate_up: TableExpertMatrix::from_stacked(&cuda, &gate_up, experts, 2 * width)
                        .expect("stacked gate_up"),
                    down: TableExpertMatrix::from_stacked(&cuda, &down, experts, hidden)
                        .expect("stacked down"),
                    layout: TableGateUpLayout::Interleaved,
                }
            };

            let d_router = cuda.alloc_from(&router).expect("router");
            let d_xs = cuda.alloc_from(&xs).expect("xs");
            let mut d_gpu_out = if accumulate {
                cuda.alloc_from(&pre).expect("pre")
            } else {
                cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("dirty")
            };
            let mut scratch = TableRoutedBatchScratch::default();
            routed_table_ffn_batch(
                &cuda,
                &blas,
                &d_xs,
                &d_router,
                None,
                0,
                &layout,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut scratch,
                &mut d_gpu_out,
                n,
                accumulate,
            )
            .expect("gpu grouped batch");
            let mut got = vec![0.0f32; n * hidden];
            d_gpu_out.download(&cuda, &mut got).expect("dl gpu");

            // Reference: run the exact same grouped kernels using a CPU-built plan.
            let mut d_cpu_out = if accumulate {
                cuda.alloc_from(&pre).expect("pre cpu")
            } else {
                cuda.alloc_from(&vec![-777.0f32; n * hidden])
                    .expect("dirty cpu")
            };
            let mut ref_scratch = TableRoutedBatchScratch::default();
            ref_scratch
                .ensure(&cuda, n, experts, top_k, width, hidden)
                .expect("ensure ref");
            let bufs = ref_scratch.bufs.as_mut().expect("ref bufs allocated");
            let host = &mut ref_scratch.host;
            let x_bpr = hidden.div_ceil(32);
            let act_bpr = width.div_ceil(32);
            route_batch(
                &cuda,
                &blas,
                &d_router,
                None,
                0,
                &d_xs,
                n,
                experts,
                hidden,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                &mut bufs.logits,
                &mut bufs.x_bf16,
                &mut bufs.indices,
                &mut bufs.weights,
            )
            .expect("route ref");
            let use_mma =
                table_grouped_use_mma_for_batch(&cuda, &layout, width, hidden, n, top_k, experts);
            if n * top_k < experts * 4 {
                assert!(
                    !use_mma,
                    "{label}: low-occupancy batch must select DP4A over MMA"
                );
            } else if !separate && crate::quant_batch_mma_supported(&cuda) {
                assert!(
                    use_mma,
                    "{label}: high-occupancy aligned batch should select MMA on sm_80+"
                );
            }
            let tile_m = if use_mma {
                TABLE_MMA_TILE_M
            } else {
                MOE_BATCH_TILE_M
            };
            host.indices.resize(n * top_k, 0);
            bufs.indices
                .download_i32_prefix(&cuda, &mut host.indices)
                .expect("dl idx ref");
            let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);
            bufs.plan
                .upload_i32_prefix(&cuda, &host.plan)
                .expect("ul plan ref");
            quantize_x_batch(
                &cuda,
                layout.gate_up_wants_rht64(),
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                &d_xs,
                n,
                hidden,
                x_bpr,
            )
            .expect("quant x ref");
            let ptrs = plan_ptrs(
                &bufs.plan,
                grouped,
                0,
                grouped.num_tiles,
                0,
                grouped.total_active,
                label,
            )
            .expect("plan ptrs ref");
            let layout_ptrs = layout.as_ptrs(label).expect("layout ptrs");
            let gu = bufs.gate_up_bufs(label).expect("gate_up bufs");
            let (down, gu_layout) = launch_table_grouped_gate_up(
                &cuda,
                label,
                layout_ptrs,
                &ptrs,
                bufs.x_xq.i8_const(label).expect("xq"),
                bufs.x_xs.f32_const(label).expect("xs"),
                gu.gate_up.f32_ptr(label).expect("gu"),
                width,
                grouped.num_tiles as i32,
                experts as i32,
                hidden as i32,
                x_bpr as i32,
                use_mma,
            )
            .expect("gate_up ref");
            activate_and_quantize(
                &cuda,
                label,
                down.wants_rht64,
                gu.gate_up.f32_const(label).expect("gu const"),
                gu.act_xq.i8_ptr(label).expect("act_xq"),
                gu.act_xs.f32_ptr(label).expect("act_xs"),
                width as i32,
                act_bpr as i32,
                grouped.total_active as i32,
                gu_layout,
                RoutedActivation::Silu,
            )
            .expect("act ref");
            launch_table_grouped_down(
                &cuda,
                label,
                down,
                &ptrs,
                gu.act_xq.i8_const(label).expect("act_xq const"),
                gu.act_xs.f32_const(label).expect("act_xs const"),
                bufs.expert_out.f32_ptr(label).expect("expert_out"),
                hidden as i32,
                grouped.num_tiles as i32,
                experts as i32,
                width as i32,
                act_bpr as i32,
                use_mma,
            )
            .expect("down ref");
            weighted_reduce_batch(
                &cuda,
                &mut d_cpu_out,
                &bufs.expert_out,
                Some(&bufs.indices),
                &bufs.weights,
                n,
                top_k,
                experts,
                hidden,
                accumulate,
            )
            .expect("reduce ref");
            let mut want = vec![0.0f32; n * hidden];
            d_cpu_out.download(&cuda, &mut want).expect("dl cpu");

            let mut max_abs = 0.0f32;
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                max_abs = max_abs.max(g.abs());
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{label}: bit mismatch at idx {i}: gpu={g} ({:#010x}) cpu={w} ({:#010x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
            assert!(max_abs > 1e-3, "{label}: output unexpectedly near zero");
            let row0 = &got[0..hidden];
            let row1 = &got[hidden..2 * hidden];
            assert_ne!(
                row0, row1,
                "{label}: distinct tokens produced identical rows"
            );
        }
    }

    #[test]
    fn ensure_pooled_small_cap_never_panics_and_require_target_rejects_shrink() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        for &has_dev in &[false, true] {
            for &n in &[1usize, 2, 4, 7, 8, 16] {
                let mut scratch = TableRoutedBatchScratch::default();
                let bufs = scratch
                    .ensure_pooled(&cuda, n, 128, 8, 64, 64, 7, has_dev, true)
                    .expect("small pooled cap allocation");
                assert_eq!(
                    bufs.cap_tokens, n,
                    "has_dev={has_dev}, n={n}: expected exact target cap"
                );
            }
        }

        // Under tight VRAM (simulated via impossible headroom), fallback mode
        // (`require_target = false`) shrinks 16 -> 8 -> 4 -> 2 -> 1 without
        // panicking at `cap < 8`, while probing mode (`require_target = true`)
        // refuses to shrink so the outer batch steps down cleanly.
        let mut fallback_scratch = TableRoutedBatchScratch::default();
        let shrunk = fallback_scratch
            .ensure_pooled_with_headroom(&cuda, 16, 128, 8, 64, 64, 7, false, false, usize::MAX)
            .expect("fallback shrink through cap < 8 must not panic");
        assert_eq!(shrunk.cap_tokens, 1);

        let mut probe_scratch = TableRoutedBatchScratch::default();
        assert!(
            probe_scratch
                .ensure_pooled_with_headroom(&cuda, 16, 128, 8, 64, 64, 7, true, true, usize::MAX)
                .is_err(),
            "require_target=true must reject instead of returning cap_tokens < target"
        );
        assert!(probe_scratch.bufs.is_none());

        // Growing `gate_up_rows` on a skewed pooled host layer must not cause
        // the next device layer's `ensure` call to discard the pooled buffers.
        let mut hybrid = TableRoutedBatchScratch::default();
        let arena = TablePrefillArena::with_bank_bytes(&cuda, 128, 64 * 1024).expect("arena");
        hybrid.set_arena_for_test(arena);
        let initial_addr = {
            let bufs = hybrid
                .ensure_pooled(&cuda, 128, 128, 8, 64, 64, 7, true, true)
                .expect("hybrid pooled");
            assert_eq!(bufs.cap_tokens, 128);
            bufs.ensure_gate_up_rows(&cuda, 256, 64)
                .expect("grow gate_up_rows");
            bufs.logits.address()
        };
        let reused_bufs = hybrid
            .ensure(&cuda, 128, 128, 8, 64, 64)
            .expect("device ensure reuses pooled bufs");
        assert_eq!(
            reused_bufs.logits.address(),
            initial_addr,
            "hybrid ensure must reuse pooled buffers after gate_up_rows growth"
        );
        assert_eq!(reused_bufs.cap_tokens, 128);

        // `ensure_gate_up_rows` releases the old buffers before allocating the
        // new ones so growth never spikes to 2x VRAM; a failed growth leaves
        // `gate_up` cleanly empty and `covers*` false.
        assert!(
            reused_bufs
                .ensure_gate_up_rows(&cuda, usize::MAX / 512, 64)
                .is_err(),
            "impossible gate_up_rows growth must fail"
        );
        assert!(reused_bufs.gate_up.is_none());
        assert_eq!(reused_bufs.gate_up_rows, 0);
        assert!(!reused_bufs.covers(128, 128, 8, 64, 64));
        assert!(!reused_bufs.covers_pooled(128, 128, 8, 64, 64));
        reused_bufs
            .ensure_gate_up_rows(&cuda, 128, 64)
            .expect("reallocate gate_up after failed growth");
        assert!(reused_bufs.gate_up.is_some());
        assert_eq!(reused_bufs.gate_up_rows, 128);
    }
}
