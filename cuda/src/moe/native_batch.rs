//! Native NVFP4 and MXFP8 grouped batch and single-token routed FFN.

use super::{
    BatchChunkIo, HostGroupScratch, MOE_BATCH_BUDGET_BYTES, MOE_BATCH_MAX_CHUNK, MOE_BATCH_TILE_M,
    NATIVE_MMA_BK, NATIVE_MMA_BUDGET_BYTES, NATIVE_MMA_MAX_CHUNK, NATIVE_MMA_TILE_N,
    NativeExpertWeights, RoutedActivation, RoutedScratch, SMALL_BATCH_DIRECT_MAX,
    TableGateUpLayout, activate, build_expert_groups_tiled, check_router_buffer,
    native_mma_supported, plan_ptrs, project_router_row, route_batch, run_batch_chunks, score_mode,
    validate_routed_batch_io, validate_routed_shape, weighted_reduce_batch,
};
use crate::{Blas, Cuda, CudaError, DType, DeviceBuffer, convert_f32_to_bf16_n, moe_router};
use mantle_engine::RouterScore;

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

/// Reusable prefill-scoped scratch for [`routed_ffn_batch`].
///
/// Allocates lazily on first use with a bounded temporary VRAM budget and
/// releases all device memory when dropped.
#[derive(Default)]
pub struct NativeRoutedBatchScratch {
    pub(super) bufs: Option<NativeBatchBufs>,
    pub(super) host: HostGroupScratch,
}

impl NativeRoutedBatchScratch {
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
        let ptrs = plan_ptrs(
            &bufs.plan,
            grouped,
            0,
            grouped.num_tiles,
            0,
            grouped.total_active,
            OP,
        )?;
        if use_mma {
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
            bufs.ensure_bf16_act(cuda, slots, width)?;
            let x_bf16 = bufs.x_bf16.as_ref().expect("x_bf16 populated");
            let act_bf16 = bufs.act_bf16.as_mut().expect("act_bf16 allocated");
            // SAFETY: `ptrs` hold `grouped.num_tiles` tiles whose `sorted_tokens`
            // stay in `0..n` and whose contiguous outputs `0..total_active` fit in
            // `act_bf16`.
            unsafe {
                gate_up.grouped_gate_up_act_mma_bf16(
                    cuda,
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    grouped.num_tiles,
                    Some(ptrs.sorted_tokens),
                    None,
                    x_bf16,
                    width,
                    layout,
                    activation,
                    act_bf16,
                )?;
            }
            // SAFETY: `ptrs` hold `grouped.num_tiles` tiles reading contiguous
            // `0..total_active` rows of `act_bf16` and writing `sorted_slots` in
            // `0..n * top_k` into `bufs.expert_out`.
            unsafe {
                down.grouped_mma_bf16(
                    cuda,
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    grouped.num_tiles,
                    None,
                    Some(ptrs.sorted_slots),
                    act_bf16,
                    &mut bufs.expert_out,
                )?;
            }
        } else {
            bufs.ensure_f32_intermediates(cuda, slots, width)?;
            let gate_up_buf = bufs.gate_up.as_mut().expect("gate_up allocated");
            let act_buf = bufs.act.as_mut().expect("act allocated");
            // SAFETY: `ptrs` hold `grouped.num_tiles` tiles whose `sorted_tokens`
            // stay in `0..n` and whose contiguous outputs `0..total_active` fit in
            // `gate_up_buf`.
            unsafe {
                gate_up.grouped_matvec(
                    cuda,
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    grouped.num_tiles,
                    Some(ptrs.sorted_tokens),
                    None,
                    x,
                    gate_up_buf,
                )?;
            }
            activate(
                cuda,
                gate_up_buf,
                act_buf,
                width,
                grouped.total_active,
                layout,
                activation,
            )?;
            // SAFETY: `ptrs` hold `grouped.num_tiles` tiles reading contiguous
            // `0..total_active` rows of `act_buf` and writing `sorted_slots` in
            // `0..n * top_k` into `bufs.expert_out`.
            unsafe {
                down.grouped_matvec(
                    cuda,
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    grouped.num_tiles,
                    None,
                    Some(ptrs.sorted_slots),
                    act_buf,
                    &mut bufs.expert_out,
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
