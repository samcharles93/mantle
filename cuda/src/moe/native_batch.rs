//! Native NVFP4 and MXFP8 grouped batch and single-token routed FFN.

use super::{
    BatchChunkIo, HostGroupScratch, MOE_BATCH_BUDGET_BYTES, MOE_BATCH_MAX_CHUNK, MOE_BATCH_TILE_M,
    NATIVE_MMA_BK, NATIVE_MMA_BUDGET_BYTES, NATIVE_MMA_MAX_CHUNK, NATIVE_MMA_TILE_N,
    NativeExpertStage, NativeExpertWeights, RoutedActivation, RoutedScratch,
    SMALL_BATCH_DIRECT_MAX, TableGateUpLayout, activate, build_expert_groups_tiled,
    check_router_buffer, native_mma_supported, native_single_expert_bytes, plan_ptrs,
    project_router_row, route_batch, run_batch_chunks, score_mode, validate_routed_batch_io,
    validate_routed_shape, weighted_reduce_batch,
};
use crate::host_transfer::{AsyncEvent, CopyStream};
use crate::{Blas, Cuda, CudaError, DType, DeviceBuffer, convert_f32_to_bf16_n, moe_router};
use mantle_engine::RouterScore;
use mantle_engine::model::NativeExpertMat;

/// Per-bank VRAM budget for the two-bank ping-pong native expert stage (32 MiB total).
const NATIVE_PING_PONG_BANK_BYTES: usize = 16 * 1024 * 1024;

pub(crate) struct NativeBatchBufs {
    pub(super) cap_tokens: usize,
    pub(super) logits: DeviceBuffer,
    pub(super) indices: DeviceBuffer,
    pub(super) weights: DeviceBuffer,
    pub(super) plan: DeviceBuffer,
    pub(super) x_bf16: Option<DeviceBuffer>,
    pub(super) act_bf16: Option<DeviceBuffer>,
    pub(super) gate_up: Option<DeviceBuffer>,
    pub(super) act: Option<DeviceBuffer>,
    pub(super) expert_out: DeviceBuffer,
    pub(super) chunk_in: Option<DeviceBuffer>,
    pub(super) chunk_out: Option<DeviceBuffer>,
}

impl NativeBatchBufs {
    pub(super) fn alloc(
        cuda: &Cuda,
        cap_tokens: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
        need_chunk_io: bool,
        use_mma: bool,
    ) -> Result<Self, CudaError> {
        let slots = cap_tokens * top_k;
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
        let (x_bf16, act_bf16, gate_up, act) = if use_mma {
            (
                Some(cuda.alloc_bf16(cap_tokens * hidden)?),
                Some(cuda.alloc_bf16(slots * width)?),
                None,
                None,
            )
        } else {
            (
                None,
                None,
                Some(cuda.alloc_f32(slots * 2 * width)?),
                Some(cuda.alloc_f32(slots * width)?),
            )
        };
        Ok(Self {
            cap_tokens,
            logits: cuda.alloc_f32(cap_tokens * experts)?,
            indices: cuda.alloc_i32(slots)?,
            weights: cuda.alloc_f32(slots)?,
            plan: cuda.alloc_i32(5 * slots)?,
            x_bf16,
            act_bf16,
            gate_up,
            act,
            expert_out: cuda.alloc_f32(slots * hidden)?,
            chunk_in,
            chunk_out,
        })
    }

    pub(super) fn covers(&self, n: usize, experts: usize, top_k: usize, hidden: usize) -> bool {
        let cap = self.cap_tokens;
        let slots = cap * top_k;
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
            && self.expert_out.len() >= slots * hidden
            && io_ok
    }

    pub(super) fn ensure_f32_intermediates(
        &mut self,
        cuda: &Cuda,
        slots: usize,
        width: usize,
    ) -> Result<(), CudaError> {
        let gu_ok = self
            .gate_up
            .as_ref()
            .is_some_and(|b| b.len() >= slots * 2 * width);
        if !gu_ok {
            self.gate_up = Some(cuda.alloc_f32(slots * 2 * width)?);
        }
        let act_ok = self.act.as_ref().is_some_and(|b| b.len() >= slots * width);
        if !act_ok {
            self.act = Some(cuda.alloc_f32(slots * width)?);
        }
        Ok(())
    }

    pub(super) fn ensure_bf16_act(
        &mut self,
        cuda: &Cuda,
        slots: usize,
        width: usize,
    ) -> Result<(), CudaError> {
        let ok = self
            .act_bf16
            .as_ref()
            .is_some_and(|b| b.len() >= slots * width);
        if !ok {
            self.act_bf16 = Some(cuda.alloc_bf16(slots * width)?);
        }
        Ok(())
    }
}

impl BatchChunkIo for NativeBatchBufs {
    fn chunk_in_slot(&mut self) -> &mut Option<DeviceBuffer> {
        &mut self.chunk_in
    }

    fn chunk_out_slot(&mut self) -> &mut Option<DeviceBuffer> {
        &mut self.chunk_out
    }
}

/// Reusable prefill-scoped scratch for [`routed_ffn_batch`] and
/// [`routed_native_host_batch_streamed`].
///
/// Allocates lazily on first use with a bounded temporary VRAM budget and
/// releases all device and pinned host memory when dropped. `copy_stream` is
/// declared last so events and staging banks drain before the stream drops.
#[derive(Default)]
pub struct NativeRoutedBatchScratch {
    pub(super) bufs: Option<NativeBatchBufs>,
    pub(super) host: HostGroupScratch,
    pub(super) stages: [Option<NativeExpertStage>; 2],
    pub(super) compute_done: [Option<AsyncEvent>; 2],
    pub(super) compute_pending: [bool; 2],
    pub(super) copy_stream: Option<CopyStream>,
}

impl Drop for NativeRoutedBatchScratch {
    fn drop(&mut self) {
        self.drain_stages();
    }
}

impl NativeRoutedBatchScratch {
    fn drain_stages(&mut self) {
        for bank in 0..2 {
            if let Some(st) = self.stages[bank].as_mut() {
                st.sync_h2d();
            }
            if self.compute_pending[bank] {
                if let Some(ev) = self.compute_done[bank].as_ref() {
                    let _ = ev.synchronize();
                }
                self.compute_pending[bank] = false;
            }
        }
    }

    /// Ensures the shared two-bank ping-pong staging banks exist for
    /// host-resident native (`NVFP4` / `MXFP8`) prefill streaming, halving
    /// capacity down to `1` and falling back to one bank on OOM before
    /// returning an error.
    pub fn ensure_stage(
        &mut self,
        cuda: &Cuda,
        gu_mat: &NativeExpertMat,
        dn_mat: &NativeExpertMat,
        experts: usize,
    ) -> Result<usize, CudaError> {
        let single_bytes = native_single_expert_bytes(&gu_mat.layout, &dn_mat.layout);
        let target = (NATIVE_PING_PONG_BANK_BYTES / single_bytes.max(1)).clamp(1, experts.max(1));
        if let Some(s0) = self.stages[0].as_ref()
            && s0.matches(&gu_mat.layout, &dn_mat.layout, target)
            && self.stages[1]
                .as_ref()
                .is_none_or(|s1| s1.matches(&gu_mat.layout, &dn_mat.layout, target))
        {
            return Ok(match self.stages[1].as_ref() {
                Some(s1) => s0.cap().min(s1.cap()),
                None => s0.cap(),
            });
        }
        self.drain_stages();
        self.stages = [None, None];
        let mut cap = target;
        loop {
            match NativeExpertStage::new(cuda, &gu_mat.layout, &dn_mat.layout, cap) {
                Ok(s0) => {
                    self.stages[0] = Some(s0);
                    break;
                }
                Err(_) if cap > 1 => cap = (cap / 2).max(1),
                Err(err) => return Err(err),
            }
        }
        let bank0_cap = self.stages[0].as_ref().expect("stage 0 allocated").cap();
        if let Ok(s1) = NativeExpertStage::new(cuda, &gu_mat.layout, &dn_mat.layout, bank0_cap) {
            self.stages[1] = Some(s1);
            if self.copy_stream.is_none()
                && let Ok(cs) = CopyStream::new()
            {
                self.copy_stream = Some(cs);
            }
            for ev_slot in &mut self.compute_done {
                if ev_slot.is_none()
                    && let Ok(ev) = AsyncEvent::new()
                {
                    *ev_slot = Some(ev);
                }
            }
        }
        Ok(bank0_cap)
    }

    pub(crate) fn ensure(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> Result<&mut NativeBatchBufs, CudaError> {
        let use_mma = native_mma_supported()
            && hidden.is_multiple_of(NATIVE_MMA_BK)
            && width.is_multiple_of(NATIVE_MMA_BK);
        let (budget, max_chunk, per_tok) = if use_mma {
            (
                NATIVE_MMA_BUDGET_BYTES,
                NATIVE_MMA_MAX_CHUNK,
                experts * 4 + hidden * 2 + top_k * (28 + width * 2 + hidden * 4),
            )
        } else {
            (
                MOE_BATCH_BUDGET_BYTES,
                MOE_BATCH_MAX_CHUNK,
                experts * 4 + top_k * (28 + (3 * width + hidden) * 4),
            )
        };
        let target = (budget / per_tok.max(1)).clamp(1, max_chunk).min(n.max(1));
        let reuse = self
            .bufs
            .as_ref()
            .is_some_and(|b| b.cap_tokens >= target && b.covers(n, experts, top_k, hidden));
        if !reuse {
            self.bufs = None;
            let mut cap = target;
            loop {
                match NativeBatchBufs::alloc(
                    cuda,
                    cap,
                    experts,
                    top_k,
                    width,
                    hidden,
                    n > cap,
                    use_mma,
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
        Ok(self.bufs.as_mut().expect("native batch bufs allocated"))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn routed_native_chunk(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    gate_up: &NativeExpertWeights,
    down: &NativeExpertWeights,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    layout: TableGateUpLayout,
    activation: RoutedActivation,
    bufs: &mut NativeBatchBufs,
    host: &mut HostGroupScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_ffn_batch";
    let hidden = down.rows();
    let experts = gate_up.experts();
    let width = down.cols();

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

    let slots = n * top_k;
    if n <= SMALL_BATCH_DIRECT_MAX {
        bufs.ensure_f32_intermediates(cuda, slots, width)?;
        let gate_up_buf = bufs.gate_up.as_mut().expect("gate_up allocated");
        let act_buf = bufs.act.as_mut().expect("act allocated");
        gate_up.routed_matvec_batch(
            cuda,
            &bufs.indices,
            &bufs.weights,
            n,
            top_k,
            x,
            0,
            gate_up_buf,
        )?;
        activate(cuda, gate_up_buf, act_buf, width, slots, layout, activation)?;
        return down.routed_down_accum_batch(
            cuda,
            &bufs.indices,
            &bufs.weights,
            n,
            top_k,
            act_buf,
            width,
            out,
            accumulate,
        );
    }

    let use_mma = native_mma_supported()
        && hidden.is_multiple_of(NATIVE_MMA_BK)
        && width.is_multiple_of(NATIVE_MMA_BK)
        && gate_up.layout.format == down.layout.format
        && x.address().is_multiple_of(16);

    host.indices.resize(slots, 0);
    bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
    let tile_m = if use_mma {
        NATIVE_MMA_TILE_N
    } else {
        MOE_BATCH_TILE_M
    };
    let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);

    if grouped.num_tiles > 0 {
        bufs.plan.upload_i32_prefix(cuda, &host.plan)?;
        if use_mma {
            prepare_native_mma_inputs(cuda, router, x, n, hidden, slots, width, bufs)?;
        } else {
            bufs.ensure_f32_intermediates(cuda, slots, width)?;
        }
        let ptrs = plan_ptrs(
            &bufs.plan,
            grouped,
            0,
            grouped.num_tiles,
            0,
            grouped.total_active,
            OP,
        )?;
        run_grouped_native_pair(
            cuda,
            gate_up,
            down,
            &ptrs,
            grouped.num_tiles,
            0,
            grouped.total_active,
            x,
            width,
            layout,
            activation,
            use_mma,
            bufs,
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

#[allow(clippy::too_many_arguments)]
fn prepare_native_mma_inputs(
    cuda: &Cuda,
    router: &DeviceBuffer,
    x: &DeviceBuffer,
    n: usize,
    hidden: usize,
    slots: usize,
    width: usize,
    bufs: &mut NativeBatchBufs,
) -> Result<(), CudaError> {
    let need_x_bf16 = n * hidden;
    if router.dtype() != DType::BF16 {
        let reuse = bufs.x_bf16.as_ref().is_some_and(|b| b.len() >= need_x_bf16);
        if !reuse {
            bufs.x_bf16 = Some(cuda.alloc_bf16(need_x_bf16)?);
        }
        convert_f32_to_bf16_n(
            cuda,
            bufs.x_bf16.as_mut().expect("x_bf16 allocated"),
            x,
            need_x_bf16,
        )?;
    }
    bufs.ensure_bf16_act(cuda, slots, width)
}

#[allow(clippy::too_many_arguments)]
fn run_grouped_native_pair(
    cuda: &Cuda,
    gate_up: &NativeExpertWeights,
    down: &NativeExpertWeights,
    ptrs: &super::PlanPtrs,
    num_tiles: usize,
    act_offset: usize,
    act_count: usize,
    x: &DeviceBuffer,
    width: usize,
    layout: TableGateUpLayout,
    activation: RoutedActivation,
    use_mma: bool,
    bufs: &mut NativeBatchBufs,
) -> Result<(), CudaError> {
    if use_mma {
        let x_bf16 = bufs.x_bf16.as_ref().expect("x_bf16 populated");
        let act_bf16 = bufs.act_bf16.as_mut().expect("act_bf16 allocated");
        // SAFETY: `ptrs` hold `num_tiles` tiles whose `sorted_tokens` stay in
        // `0..n` and whose outputs fit in `act_bf16`.
        unsafe {
            gate_up.grouped_gate_up_act_mma_bf16(
                cuda,
                ptrs.tile_expert,
                ptrs.tile_offset,
                ptrs.tile_len,
                num_tiles,
                Some(ptrs.sorted_tokens),
                None,
                x_bf16,
                width,
                layout,
                activation,
                act_bf16,
            )?;
        }
        // SAFETY: `ptrs` hold `num_tiles` tiles reading `act_bf16` and writing
        // `sorted_slots` into `bufs.expert_out`.
        unsafe {
            down.grouped_mma_bf16(
                cuda,
                ptrs.tile_expert,
                ptrs.tile_offset,
                ptrs.tile_len,
                num_tiles,
                None,
                Some(ptrs.sorted_slots),
                act_bf16,
                &mut bufs.expert_out,
            )?;
        }
    } else {
        let gate_up_buf = bufs.gate_up.as_mut().expect("gate_up allocated");
        let act_buf = bufs.act.as_mut().expect("act allocated");
        // SAFETY: `ptrs` hold `num_tiles` tiles whose `sorted_tokens` stay in
        // `0..n` and whose outputs fit in `gate_up_buf`.
        unsafe {
            gate_up.grouped_matvec(
                cuda,
                ptrs.tile_expert,
                ptrs.tile_offset,
                ptrs.tile_len,
                num_tiles,
                Some(ptrs.sorted_tokens),
                None,
                x,
                gate_up_buf,
            )?;
        }
        let gu_view = gate_up_buf.view(act_offset * 2 * width, act_count * 2 * width)?;
        let mut act_view = act_buf.view(act_offset * width, act_count * width)?;
        activate(
            cuda,
            &gu_view,
            &mut act_view,
            width,
            act_count,
            layout,
            activation,
        )?;
        // SAFETY: `ptrs` hold `num_tiles` tiles reading `act_buf` and writing
        // `sorted_slots` into `bufs.expert_out`.
        unsafe {
            down.grouped_matvec(
                cuda,
                ptrs.tile_expert,
                ptrs.tile_offset,
                ptrs.tile_len,
                num_tiles,
                None,
                Some(ptrs.sorted_slots),
                act_buf,
                &mut bufs.expert_out,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn routed_native_host_chunk(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    gu_mat: &NativeExpertMat,
    dn_mat: &NativeExpertMat,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    layout: TableGateUpLayout,
    activation: RoutedActivation,
    bufs: &mut NativeBatchBufs,
    host: &mut HostGroupScratch,
    stages: &mut [Option<NativeExpertStage>; 2],
    compute_done: &[Option<AsyncEvent>; 2],
    compute_pending: &mut [bool; 2],
    copy_stream: Option<&CopyStream>,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_native_host_batch_streamed";
    let hidden = dn_mat.layout.rows;
    let experts = gu_mat.layout.experts;
    let width = dn_mat.layout.cols;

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

    let slots = n * top_k;
    let use_mma = native_mma_supported()
        && hidden.is_multiple_of(NATIVE_MMA_BK)
        && width.is_multiple_of(NATIVE_MMA_BK)
        && gu_mat.layout.format == dn_mat.layout.format
        && x.address().is_multiple_of(16);

    host.indices.resize(slots, 0);
    bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
    let tile_m = if use_mma {
        NATIVE_MMA_TILE_N
    } else {
        MOE_BATCH_TILE_M
    };
    let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);

    if grouped.num_tiles > 0 {
        let bank_cap = match stages[1].as_ref() {
            Some(s1) => stages[0]
                .as_ref()
                .expect("stage 0 allocated")
                .cap()
                .min(s1.cap()),
            None => stages[0].as_ref().expect("stage 0 allocated").cap(),
        };
        let num_tiles = grouped.num_tiles;
        // `build_expert_groups_tiled` emits tiles sorted by ascending global
        // expert id, so each wave owns a contiguous tile range and row range.
        struct NativeWave {
            expert_ids: Vec<usize>,
            tile_begin: usize,
            tile_count: usize,
            row_begin: usize,
            row_count: usize,
        }
        let mut waves: Vec<NativeWave> = Vec::new();
        let mut t = 0usize;
        while t < num_tiles {
            let tile_begin = t;
            let row_begin = host.plan[num_tiles + t] as usize;
            let mut expert_ids = Vec::with_capacity(bank_cap);
            while t < num_tiles {
                let global_e = host.plan[t] as usize;
                let local_idx = if expert_ids.last().copied() == Some(global_e) {
                    expert_ids.len() - 1
                } else if expert_ids.len() < bank_cap {
                    expert_ids.push(global_e);
                    expert_ids.len() - 1
                } else {
                    break;
                };
                host.plan[t] = local_idx as i32;
                t += 1;
            }
            let last_tile = t - 1;
            let row_end = host.plan[num_tiles + last_tile] as usize
                + host.plan[2 * num_tiles + last_tile] as usize;
            waves.push(NativeWave {
                expert_ids,
                tile_begin,
                tile_count: t - tile_begin,
                row_begin,
                row_count: row_end - row_begin,
            });
        }

        bufs.plan.upload_i32_prefix(cuda, &host.plan)?;
        if use_mma {
            prepare_native_mma_inputs(cuda, router, x, n, hidden, slots, width, bufs)?;
        } else {
            bufs.ensure_f32_intermediates(cuda, slots, width)?;
        }

        let use_ping_pong = stages[1].is_some()
            && copy_stream.is_some()
            && compute_done[0].is_some()
            && compute_done[1].is_some();

        if use_ping_pong {
            let cs = copy_stream.expect("copy_stream checked");
            let ev0 = compute_done[0].as_ref().expect("compute_done[0] checked");
            let ev1 = compute_done[1].as_ref().expect("compute_done[1] checked");
            let compute_evs = [ev0, ev1];

            if compute_pending[0] {
                compute_evs[0].wait_on(cs.raw)?;
            }
            stages[0]
                .as_mut()
                .expect("stage 0 allocated")
                .stage_experts_on_stream(cs.raw, gu_mat, dn_mat, &waves[0].expert_ids)?;

            for w in 0..waves.len() {
                let cur_bank = w & 1;
                let next_bank = cur_bank ^ 1;

                // Queue Wave w+1 H2D onto CopyStream before launching Wave w MMA
                // so PCIe DMA overlaps with Tensor Core compute on cuda.stream.
                if w + 1 < waves.len() {
                    if compute_pending[next_bank] {
                        compute_evs[next_bank].wait_on(cs.raw)?;
                    }
                    stages[next_bank]
                        .as_mut()
                        .expect("stage allocated")
                        .stage_experts_on_stream(
                            cs.raw,
                            gu_mat,
                            dn_mat,
                            &waves[w + 1].expert_ids,
                        )?;
                }

                let cur_stage = stages[cur_bank].as_ref().expect("stage allocated");
                cur_stage.wait_h2d_on(cuda.stream)?;
                let ptrs = plan_ptrs(
                    &bufs.plan,
                    grouped,
                    waves[w].tile_begin,
                    waves[w].tile_count,
                    0,
                    grouped.total_active,
                    OP,
                )?;
                run_grouped_native_pair(
                    cuda,
                    &cur_stage.gate_up,
                    &cur_stage.down,
                    &ptrs,
                    waves[w].tile_count,
                    waves[w].row_begin,
                    waves[w].row_count,
                    x,
                    width,
                    layout,
                    activation,
                    use_mma,
                    bufs,
                )?;
                compute_evs[cur_bank].record(cuda.stream)?;
                compute_pending[cur_bank] = true;
            }
        } else {
            let stage = stages[0].as_mut().expect("stage 0 allocated");
            for wave in &waves {
                stage.stage_experts(cuda, gu_mat, dn_mat, &wave.expert_ids)?;
                let ptrs = plan_ptrs(
                    &bufs.plan,
                    grouped,
                    wave.tile_begin,
                    wave.tile_count,
                    0,
                    grouped.total_active,
                    OP,
                )?;
                run_grouped_native_pair(
                    cuda,
                    &stage.gate_up,
                    &stage.down,
                    &ptrs,
                    wave.tile_count,
                    wave.row_begin,
                    wave.row_count,
                    x,
                    width,
                    layout,
                    activation,
                    use_mma,
                    bufs,
                )?;
            }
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
}

/// Runs `n` tokens through a host-resident native (`NVFP4` / `MXFP8`) stacked
/// MoE block by streaming unique active experts in waves through a bounded
/// device staging bank and executing the existing grouped MMA/matvec kernels.
#[allow(clippy::too_many_arguments)]
pub fn routed_native_host_batch_streamed(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    gu_mat: &NativeExpertMat,
    dn_mat: &NativeExpertMat,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    layout: TableGateUpLayout,
    activation: RoutedActivation,
    scratch: &mut NativeRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_native_host_batch_streamed";
    if n == 0 {
        return Ok(());
    }
    let hidden = dn_mat.layout.rows;
    let experts = gu_mat.layout.experts;
    let width = dn_mat.layout.cols;
    validate_routed_shape(OP, hidden, top_k, experts)?;
    if gu_mat.layout.rows != 2 * width || gu_mat.layout.cols != hidden {
        return Err(CudaError::invalid(
            OP,
            format!(
                "gate/up must be [{}, {hidden}], got [{}, {}]",
                2 * width,
                gu_mat.layout.rows,
                gu_mat.layout.cols
            ),
        ));
    }
    if dn_mat.layout.experts != experts {
        return Err(CudaError::invalid(
            OP,
            format!(
                "down must have {experts} experts, got {}",
                dn_mat.layout.experts
            ),
        ));
    }
    validate_routed_batch_io(OP, x, out, router, bias_len, n, hidden, experts)?;

    scratch.ensure_stage(cuda, gu_mat, dn_mat, experts)?;
    let cap = scratch
        .ensure(cuda, n, experts, top_k, width, hidden)?
        .cap_tokens;
    let bufs = scratch.bufs.as_mut().expect("native batch bufs allocated");
    let host = &mut scratch.host;
    let stages = &mut scratch.stages;
    let compute_done = &scratch.compute_done;
    let compute_pending = &mut scratch.compute_pending;
    let copy_stream = scratch.copy_stream.as_ref();
    if n <= cap {
        return routed_native_host_chunk(
            cuda,
            blas,
            x,
            router,
            bias,
            bias_len,
            gu_mat,
            dn_mat,
            top_k,
            route_scale,
            norm_eps,
            router_score,
            layout,
            activation,
            bufs,
            host,
            stages,
            compute_done,
            compute_pending,
            copy_stream,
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
            routed_native_host_chunk(
                cuda,
                blas,
                chunk_in,
                router,
                bias,
                bias_len,
                gu_mat,
                dn_mat,
                top_k,
                route_scale,
                norm_eps,
                router_score,
                layout,
                activation,
                bufs,
                host,
                stages,
                compute_done,
                compute_pending,
                copy_stream,
                chunk_out,
                cur,
                accumulate,
            )
        },
    )
}

/// Runs `n` tokens through a native (`NVFP4` / `MXFP8`) routed MoE block using
/// batched routing and expert-grouped multi-token GPU kernels.
#[allow(clippy::too_many_arguments)]
pub fn routed_ffn_batch(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    gate_up: &NativeExpertWeights,
    down: &NativeExpertWeights,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    layout: TableGateUpLayout,
    activation: RoutedActivation,
    scratch: &mut NativeRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_ffn_batch";
    if n == 0 {
        return Ok(());
    }
    let hidden = down.rows();
    let experts = gate_up.experts();
    let width = down.cols();
    validate_routed_shape(OP, hidden, top_k, experts)?;
    if gate_up.rows() != 2 * width || gate_up.cols() != hidden {
        return Err(CudaError::invalid(
            OP,
            format!(
                "gate/up must be [{}, {hidden}], got [{}, {}]",
                2 * width,
                gate_up.rows(),
                gate_up.cols()
            ),
        ));
    }
    if down.experts() != experts {
        return Err(CudaError::invalid(
            OP,
            format!("down must have {experts} experts, got {}", down.experts()),
        ));
    }
    validate_routed_batch_io(OP, x, out, router, bias_len, n, hidden, experts)?;

    let cap = scratch
        .ensure(cuda, n, experts, top_k, width, hidden)?
        .cap_tokens;
    let bufs = scratch.bufs.as_mut().expect("native batch bufs allocated");
    let host = &mut scratch.host;
    if n <= cap {
        return routed_native_chunk(
            cuda,
            blas,
            x,
            router,
            bias,
            bias_len,
            gate_up,
            down,
            top_k,
            route_scale,
            norm_eps,
            router_score,
            layout,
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
            routed_native_chunk(
                cuda,
                blas,
                chunk_in,
                router,
                bias,
                bias_len,
                gate_up,
                down,
                top_k,
                route_scale,
                norm_eps,
                router_score,
                layout,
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

/// Runs one routed block:
/// `out = Σ_j w_j · down_{e_j}(act(gate_up_{e_j}(x)))` (accumulating onto
/// existing `out` when `accumulate` is true).
///
/// All `top_k` selected experts execute in parallel on the device with no host
/// synchronisation or host-device transfers.
///
/// The router score is the block's own: `RouterScore::ExactSigmoid` runs the exact
/// sigmoid in the kernel rather than the fast one, so the device selects what the
/// CPU selector selects.
///
/// Two divergences from [`mantle_ops::select_routed_experts`] remain, none
/// reachable on a shipped model: a `top_k` above [`mantle_ops::MAX_TOP_K`]
/// selects here where the CPU selector refuses, and the slot order is the
/// kernel's descending argmax rather than the CPU's insertion sort, which agree
/// whenever two experts do not score exactly equal.
#[allow(clippy::too_many_arguments)]
pub fn routed_ffn(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    gate_up: &NativeExpertWeights,
    down: &NativeExpertWeights,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    layout: TableGateUpLayout,
    activation: RoutedActivation,
    scratch: &mut RoutedScratch,
    out: &mut DeviceBuffer,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_ffn";
    let hidden = x.len();
    let experts = gate_up.experts();
    let width = down.cols();
    if hidden == 0 || top_k == 0 || top_k > experts {
        return Err(CudaError::invalid(
            OP,
            format!("invalid routed shape: hidden {hidden}, top_k {top_k}, experts {experts}"),
        ));
    }
    if gate_up.rows() != 2 * width || gate_up.cols() != hidden {
        return Err(CudaError::invalid(
            OP,
            format!(
                "gate/up must be [{}, {hidden}], got [{}, {}]",
                2 * width,
                gate_up.rows(),
                gate_up.cols()
            ),
        ));
    }
    if down.rows() != hidden || down.experts() != experts {
        return Err(CudaError::invalid(
            OP,
            format!(
                "down must be [{experts}, {hidden}, {width}], got [{}, {}, {}]",
                down.experts(),
                down.rows(),
                down.cols()
            ),
        ));
    }
    check_router_buffer(OP, router, experts, hidden)?;
    if out.dtype() != DType::F32 || out.len() != hidden {
        return Err(CudaError::invalid(
            OP,
            format!("out must hold exactly {hidden} f32 values"),
        ));
    }
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }

    project_router_row(cuda, blas, &mut scratch.logits, router, x, experts, hidden)?;
    moe_router(
        cuda,
        &mut scratch.logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        &mut scratch.indices,
        &mut scratch.weights,
    )?;
    gate_up.routed_gate_up_act(
        cuda,
        &scratch.indices,
        &scratch.weights,
        1,
        top_k,
        x,
        width,
        layout,
        activation,
        &mut scratch.act,
    )?;
    down.routed_down_accum(
        cuda,
        &scratch.indices,
        &scratch.weights,
        top_k,
        &scratch.act,
        width,
        out,
        accumulate,
    )?;
    Ok(())
}
