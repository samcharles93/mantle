//! Shared batch scratch, grouped plan and chunk helpers.

use super::{
    RoutedActivation, TableExpertLayout, TableGateUpLayout, TableLayoutPtrs, check_router_buffer,
    project_router_batch, score_mode,
};
use crate::ffi;
use crate::host_transfer::AsyncEvent;
use crate::{
    Blas, Cuda, CudaError, DType, DeviceBuffer, PinnedBuffer, check, dim, moe_router_batch,
    quant_decode_quantize_x_batch, quant_decode_quantize_x_rht64_batch,
};
use mantle_engine::RouterScore;

/// Rejects empty routed blocks and `top_k` selections wider than the block.
pub(super) fn validate_routed_shape(
    op: &'static str,
    hidden: usize,
    top_k: usize,
    experts: usize,
) -> Result<(), CudaError> {
    if hidden == 0 || top_k == 0 || top_k > experts {
        return Err(CudaError::invalid(
            op,
            format!("invalid routed shape: hidden {hidden}, top_k {top_k}, experts {experts}"),
        ));
    }
    Ok(())
}

/// Validates the `n`-token activations, output, router matrix and bias.
pub(super) fn validate_routed_batch_io(
    op: &'static str,
    x: &DeviceBuffer,
    out: &DeviceBuffer,
    router: &DeviceBuffer,
    bias_len: usize,
    n: usize,
    hidden: usize,
    experts: usize,
) -> Result<(), CudaError> {
    let io_need = n
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(op, "n * hidden overflows usize"))?;
    if x.dtype() != DType::F32 || x.len() < io_need {
        return Err(CudaError::invalid(
            op,
            format!("x must hold at least {io_need} f32 values"),
        ));
    }
    if out.dtype() != DType::F32 || out.len() < io_need {
        return Err(CudaError::invalid(
            op,
            format!("out must hold at least {io_need} f32 values"),
        ));
    }
    check_router_buffer(op, router, experts, hidden)?;
    if bias_len > experts {
        return Err(CudaError::invalid(
            op,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }
    Ok(())
}

/// Reusable device buffers for one routed block, sized from the block's shape.
pub struct RoutedScratch {
    pub(super) logits: DeviceBuffer,
    pub(super) indices: DeviceBuffer,
    pub(super) weights: DeviceBuffer,
    pub(super) gate_up: DeviceBuffer,
    pub(super) act: DeviceBuffer,
    pub(super) expert_out: DeviceBuffer,
}

impl RoutedScratch {
    pub fn new(
        cuda: &Cuda,
        experts: usize,
        top_k: usize,
        intermediate: usize,
        hidden: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "RoutedScratch::new";
        if experts == 0 || top_k == 0 || top_k > experts || intermediate == 0 || hidden == 0 {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "invalid routed shape: {experts} experts, top_k {top_k}, \
                     intermediate {intermediate}, hidden {hidden}"
                ),
            ));
        }
        Ok(Self {
            logits: cuda.alloc_f32(experts)?,
            indices: cuda.alloc_i32(top_k)?,
            weights: cuda.alloc_f32(top_k)?,
            gate_up: cuda.alloc_f32(top_k * 2 * intermediate)?,
            act: cuda.alloc_f32(top_k * intermediate)?,
            expert_out: cuda.alloc_f32(top_k * hidden)?,
        })
    }

    /// Resident device bytes [`Self::new`] allocates for this routed shape.
    pub fn planned_bytes(
        experts: usize,
        top_k: usize,
        intermediate: usize,
        hidden: usize,
    ) -> usize {
        (experts + top_k + top_k + top_k * 2 * intermediate + top_k * intermediate + top_k * hidden)
            * 4
    }

    /// Downloads the selection the last [`routed_ffn`] made, as `(indices, weights)`.
    ///
    /// Synchronises the stream; intended for tests and diagnostics, never the
    /// hot decode path.
    pub fn download_selection(&self, cuda: &Cuda) -> Result<(Vec<i32>, Vec<f32>), CudaError> {
        let mut indices = vec![0i32; self.indices.len()];
        let mut weights = vec![0.0f32; self.weights.len()];
        self.indices.download_i32(cuda, &mut indices)?;
        self.weights.download(cuda, &mut weights)?;
        Ok((indices, weights))
    }

    /// Resident device bytes held by the routed-block scratch buffers.
    pub fn byte_len(&self) -> usize {
        self.logits.byte_len()
            + self.indices.byte_len()
            + self.weights.byte_len()
            + self.gate_up.byte_len()
            + self.act.byte_len()
            + self.expert_out.byte_len()
    }
}

/// Applies the block activation across `slots` vectors of width `width` in `gate_up`.
pub(super) fn activate(
    cuda: &Cuda,
    gate_up: &DeviceBuffer,
    out: &mut DeviceBuffer,
    width: usize,
    slots: usize,
    layout: TableGateUpLayout,
    activation: RoutedActivation,
) -> Result<(), CudaError> {
    const OP: &str = "moe activation";
    let total = slots
        .checked_mul(width)
        .ok_or_else(|| CudaError::invalid(OP, "activation elements overflow"))?;
    let gu_total = total
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(OP, "gate/up elements overflow"))?;
    gate_up.require_len(gu_total, OP)?;
    out.require_len(total, OP)?;
    let (gate_cap, up_cap) = activation.caps();
    let gate_up_ptr = gate_up.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let width_c = dim(OP, "width", width)?;
    let n = dim(OP, "total", total)?;
    // SAFETY: `gate_up` holds `2 * slots * width` and `out` holds `slots * width`
    // f32 values, on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMoeSwigluF32(
                gate_up_ptr,
                out_ptr,
                width_c,
                n,
                layout as i32,
                activation.code(),
                gate_cap,
                up_cap,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Quantises `x` for grouped level-table kernels, using the rotated Hadamard
/// layout when the gate/up weights expect it.
pub(super) fn quantize_x_batch(
    cuda: &Cuda,
    rht64: bool,
    xq: &mut DeviceBuffer,
    xs: &mut DeviceBuffer,
    x: &DeviceBuffer,
    n: usize,
    hidden: usize,
    x_bpr: usize,
) -> Result<(), CudaError> {
    if rht64 {
        quant_decode_quantize_x_rht64_batch(cuda, xq, xs, x, n, hidden, x_bpr)
    } else {
        quant_decode_quantize_x_batch(cuda, xq, xs, x, n, hidden, x_bpr)
    }
}

/// Runs the block activation over grouped `gate_up` rows and quantises the
/// result for the `down` projection.
#[allow(clippy::too_many_arguments)]
pub(super) fn activate_and_quantize(
    cuda: &Cuda,
    op: &'static str,
    down_wants_rht64: bool,
    gate_up: *const f32,
    act_xq: *mut i8,
    act_xs: *mut f32,
    width_c: i32,
    act_bpr_c: i32,
    rows_c: i32,
    gu_layout: TableGateUpLayout,
    activation: RoutedActivation,
) -> Result<(), CudaError> {
    let (gate_cap, up_cap) = activation.caps();
    // SAFETY: callers checked `gate_up` holds `rows_c * 2 * width_c` f32 values,
    // `act_xq` holds `rows_c * act_bpr_c * 32` i8 values, and `act_xs` holds
    // `rows_c * act_bpr_c` f32 values, on a live stream.
    check(
        unsafe {
            if down_wants_rht64 {
                ffi::mantleCudaMoeActQuantizeRht64(
                    gate_up,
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
                    gate_up,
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
        op,
    )
}

/// Overwrites `out[i] = Σ_{slot=0..top_k-1} (weights[slot] != 0 ? weights[slot] * expert_out[slot * hidden + i] : 0)`.
#[cfg(test)]
pub(super) fn weighted_reduce(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    expert_out: &DeviceBuffer,
    weights: &DeviceBuffer,
    top_k: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "moe weighted reduce";
    out.require_len(hidden, OP)?;
    expert_out.require_len(top_k * hidden, OP)?;
    weights.require_len(top_k, OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let expert_ptr = expert_out.f32_const(OP)?;
    let weights_ptr = weights.f32_const(OP)?;
    let top_k_i32 = dim(OP, "top_k", top_k)?;
    let hidden_i32 = dim(OP, "hidden", hidden)?;
    // SAFETY: `out` holds `hidden`, `expert_out` holds `top_k * hidden`, and
    // `weights` holds `top_k` f32 values, on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMoEWeightedReduceF32(
                out_ptr,
                expert_ptr,
                weights_ptr,
                top_k_i32,
                hidden_i32,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched deterministic slot-order weighted reduction over `n_tokens` rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn weighted_reduce_batch(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    expert_out: &DeviceBuffer,
    indices: Option<&DeviceBuffer>,
    weights: &DeviceBuffer,
    n_tokens: usize,
    top_k: usize,
    num_experts: usize,
    hidden: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "moe weighted reduce batch";
    if n_tokens == 0 || hidden == 0 {
        return Ok(());
    }
    let slots = n_tokens
        .checked_mul(top_k)
        .ok_or_else(|| CudaError::invalid(OP, "slot count overflows usize"))?;
    let out_need = n_tokens
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "out span overflows usize"))?;
    let expert_need = slots
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "expert_out span overflows usize"))?;
    out.require_len(out_need, OP)?;
    expert_out.require_len(expert_need, OP)?;
    weights.require_len(slots, OP)?;
    let idx_ptr = match indices {
        Some(buf) => {
            buf.require_len(slots, OP)?;
            buf.i32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let out_ptr = out.f32_ptr(OP)?;
    let expert_ptr = expert_out.f32_const(OP)?;
    let weights_ptr = weights.f32_const(OP)?;
    let n_tokens_i32 = dim(OP, "n_tokens", n_tokens)?;
    let top_k_i32 = dim(OP, "top_k", top_k)?;
    let experts_i32 = dim(OP, "num_experts", num_experts)?;
    let hidden_i32 = dim(OP, "hidden", hidden)?;
    // SAFETY: all buffers were length-checked for `n_tokens`, `top_k`, and
    // `hidden` on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMoEWeightedReduceBatchF32(
                out_ptr,
                expert_ptr,
                idx_ptr,
                weights_ptr,
                n_tokens_i32,
                top_k_i32,
                experts_i32,
                hidden_i32,
                i32::from(accumulate),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Projects `x` through `router` and selects the top-k experts and weights for
/// each of `n` tokens into the batch scratch.
#[allow(clippy::too_many_arguments)]
pub(super) fn route_batch(
    cuda: &Cuda,
    blas: &Blas,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    x: &DeviceBuffer,
    n: usize,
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
) -> Result<(), CudaError> {
    project_router_batch(cuda, blas, logits, router, x, x_bf16, n, experts, hidden)?;
    moe_router_batch(
        cuda,
        logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        n,
        indices,
        weights,
    )
}

/// Token tile width shared with `QD_MOE_TILE_M` and `NE_MOE_TILE_M`.
pub(super) const MOE_BATCH_TILE_M: usize = 8;

/// Token tile width shared with `QD_MOE_MMA_BN` for INT8 Tensor Core table MoE.
pub(super) const TABLE_MMA_TILE_M: usize = 32;

fn table_grouped_use_mma_hints(
    cuda: &Cuda,
    is_separate: bool,
    gu_hint: i32,
    down_hint: i32,
    width: usize,
    hidden: usize,
) -> bool {
    if !crate::quant_batch_mma_supported(cuda)
        || !hidden.is_multiple_of(32)
        || !width.is_multiple_of(32)
    {
        return false;
    }
    if is_separate && !width.is_multiple_of(64) {
        return false;
    }
    gu_hint >= 0 && down_hint >= 0
}

/// True when `moe_table_grouped_mma_kernel` can execute both `gate_up` and
/// `down` for `experts_layout` on this device (`sm_80+`, uniform format per
/// projection, 32-column aligned, and 64-row aligned for split gate/up).
pub(super) fn table_grouped_use_mma(
    cuda: &Cuda,
    experts_layout: &TableExpertLayout,
    width: usize,
    hidden: usize,
) -> bool {
    match experts_layout {
        TableExpertLayout::Stacked { gate_up, down, .. } => table_grouped_use_mma_hints(
            cuda,
            false,
            gate_up.format_hint(),
            down.format_hint(),
            width,
            hidden,
        ),
        TableExpertLayout::Separate { down, .. } => table_grouped_use_mma_hints(
            cuda,
            true,
            experts_layout.gate_up_format_hint(),
            down.format_hint(),
            width,
            hidden,
        ),
    }
}

/// True when `moe_table_grouped_mma_kernel` should be used for a batch of `n`
/// tokens (`n * top_k` total routed slots across `experts`).
///
/// The MMA kernel stages 32-token tiles through shared memory with two
/// barriers per K-tile; when average occupancy per expert is below 4 tokens,
/// most tile columns are zero-filled and scale-sector overfetch makes the
/// register-resident DP4A kernel much faster.
pub(super) fn table_grouped_use_mma_for_batch(
    cuda: &Cuda,
    experts_layout: &TableExpertLayout,
    width: usize,
    hidden: usize,
    n: usize,
    top_k: usize,
    experts: usize,
) -> bool {
    table_grouped_use_mma(cuda, experts_layout, width, hidden)
        && n.saturating_mul(top_k) >= experts.saturating_mul(4)
}

/// [`table_grouped_use_mma_for_batch`] over borrowed [`TableLayoutPtrs`].
pub(super) fn table_grouped_use_mma_for_ptrs(
    cuda: &Cuda,
    layout: &TableLayoutPtrs,
    width: usize,
    hidden: usize,
    n: usize,
    top_k: usize,
    experts: usize,
) -> bool {
    table_grouped_use_mma_hints(
        cuda,
        layout.is_separate(),
        layout.gate_up_format_hint(),
        layout.down_format_hint(),
        width,
        hidden,
    ) && n.saturating_mul(top_k) >= experts.saturating_mul(4)
}

/// Token tile width shared with `NE_MMA_BN` for BF16 Tensor Core MMA kernels.
pub(super) const NATIVE_MMA_TILE_N: usize = 32;

/// K-dimension alignment required by `native_grouped_mma_bf16_*` (`NE_MMA_BK`).
pub(super) const NATIVE_MMA_BK: usize = 64;

/// Maximum tokens grouped in one native MMA MoE batch chunk.
pub(super) const NATIVE_MMA_MAX_CHUNK: usize = 512;

/// Target cap on temporary native MMA MoE prefill batch scratch (bytes).
pub(super) const NATIVE_MMA_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Small-batch threshold below which MoE verification/prefill executes
/// directly with device-indexed slots and zero host synchronization.
/// Maximum rows handled by the direct prerouted batch helpers.
pub const SMALL_BATCH_DIRECT_MAX: usize = 8;

/// Target cap on temporary MoE prefill batch scratch (bytes).
pub(super) const MOE_BATCH_BUDGET_BYTES: usize = 32 * 1024 * 1024;

/// Maximum tokens grouped in one non-pooled MoE batch chunk.
pub(super) const MOE_BATCH_MAX_CHUNK: usize = 256;

/// Target cap on temporary pooled MoE prefill batch scratch (bytes).
/// Pooled streaming re-transfers host experts over PCIe on every token chunk,
/// so keeping the whole prefill batch in one chunk amortises PCIe bandwidth.
pub(super) const POOLED_MOE_BATCH_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Maximum tokens grouped in one pooled MoE batch chunk.
pub(super) const POOLED_MOE_BATCH_MAX_CHUNK: usize = 1024;

/// Free VRAM floor preserved when sizing temporary pooled MoE batch scratch
/// so cuBLAS workspaces still allocate cleanly.
pub(super) const POOLED_MOE_SCRATCH_HEADROOM: usize = 64 << 20;

pub(super) fn choose_chunk_cap(n: usize, per_token_bytes: usize) -> usize {
    (MOE_BATCH_BUDGET_BYTES / per_token_bytes.max(1))
        .clamp(1, MOE_BATCH_MAX_CHUNK)
        .min(n.max(1))
}

pub(super) fn choose_pooled_chunk_cap(n: usize, per_token_bytes: usize) -> usize {
    (POOLED_MOE_BATCH_BUDGET_BYTES / per_token_bytes.max(1))
        .clamp(1, POOLED_MOE_BATCH_MAX_CHUNK)
        .min(n.max(1))
}

/// Batch scratch that owns the optional `chunk_in`/`chunk_out` staging pair.
pub(super) trait BatchChunkIo {
    fn chunk_in_slot(&mut self) -> &mut Option<DeviceBuffer>;
    fn chunk_out_slot(&mut self) -> &mut Option<DeviceBuffer>;
}

/// Iterates `n` tokens in chunks of at most `cap`, staging each chunk through
/// the scratch's `chunk_in`/`chunk_out` buffers and restoring them on return
/// or error.
pub(super) fn run_batch_chunks<T: BatchChunkIo>(
    cuda: &Cuda,
    bufs: &mut T,
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n: usize,
    cap: usize,
    hidden: usize,
    accumulate: bool,
    mut run_chunk: impl FnMut(&mut T, &DeviceBuffer, &mut DeviceBuffer, usize) -> Result<(), CudaError>,
) -> Result<(), CudaError> {
    let chunk_in = bufs.chunk_in_slot().take().expect("chunk_in allocated");
    let mut chunk_out = bufs.chunk_out_slot().take().expect("chunk_out allocated");
    let mut result = Ok(());
    for start in (0..n).step_by(cap) {
        let cur = (n - start).min(cap);
        let elems = cur * hidden;
        let step = (|| -> Result<(), CudaError> {
            chunk_in.copy_device_range(cuda, &chunk_in, 0, x, start * hidden, elems)?;
            if accumulate {
                chunk_out.copy_device_range(cuda, &chunk_out, 0, out, start * hidden, elems)?;
            }
            run_chunk(bufs, &chunk_in, &mut chunk_out, cur)?;
            out.copy_device_range(cuda, out, start * hidden, &chunk_out, 0, elems)
        })();
        if let Err(err) = step {
            result = Err(err);
            break;
        }
    }
    *bufs.chunk_in_slot() = Some(chunk_in);
    *bufs.chunk_out_slot() = Some(chunk_out);
    result
}

#[derive(Default)]
pub(super) struct HostGroupScratch {
    pub(super) indices: Vec<i32>,
    pub(super) counts: Vec<usize>,
    pub(super) offsets: Vec<usize>,
    pub(super) plan: Vec<i32>,
}

/// Reusable page-locked staging and host scratch for CPU/GPU split execution
/// inside streamed MoE prefill batches, avoiding per-layer heap allocations
/// and pageable bounce copies.
#[derive(Default)]
pub(super) struct HostSplitScratch {
    /// `[indices (slots) | weights (slots) | xs (n * hidden)]` downloaded in one sync.
    pub(super) pinned_in: Option<PinnedBuffer>,
    /// `[n * hidden]` host expert output uploaded via async pinned H2D.
    pub(super) pinned_out: Option<PinnedBuffer>,
    /// `[masked indices (slots) | grouped plan (<= 5 * slots)]` uploaded via async pinned H2D.
    pub(super) pinned_meta: Option<PinnedBuffer>,
    pub(super) d2h_done: Option<AsyncEvent>,
    pub(super) out_h2d_done: Option<AsyncEvent>,
    pub(super) out_h2d_pending: bool,
    pub(super) meta_h2d_done: Option<AsyncEvent>,
    pub(super) meta_h2d_pending: bool,
    pub(super) routed_counts: Vec<usize>,
    pub(super) expert_order: Vec<usize>,
    pub(super) on_host: Vec<bool>,
    pub(super) selections: Vec<(usize, usize, f32)>,
}

impl HostSplitScratch {
    pub(super) fn sync_pending_h2d(&mut self) -> Result<(), CudaError> {
        if self.out_h2d_pending {
            if let Some(ev) = self.out_h2d_done.as_ref() {
                ev.synchronize()?;
            }
            self.out_h2d_pending = false;
        }
        if self.meta_h2d_pending {
            if let Some(ev) = self.meta_h2d_done.as_ref() {
                ev.synchronize()?;
            }
            self.meta_h2d_pending = false;
        }
        Ok(())
    }

    /// Marks earlier async H2D uploads on the compute stream as finished after
    /// synchronizing a later event on the same FIFO stream.
    pub(super) fn mark_stream_synced(&mut self) {
        self.out_h2d_pending = false;
        self.meta_h2d_pending = false;
    }

    pub(super) fn ensure_in(&mut self, cuda: &Cuda, words: usize) -> Result<(), CudaError> {
        let words = words.max(1);
        if self.pinned_in.as_ref().is_none_or(|b| b.len() < words) {
            self.pinned_in = Some(cuda.alloc_pinned_f32(words)?);
        }
        if self.d2h_done.is_none() {
            self.d2h_done = Some(AsyncEvent::new()?);
        }
        Ok(())
    }

    pub(super) fn ensure_out(&mut self, cuda: &Cuda, words: usize) -> Result<(), CudaError> {
        let words = words.max(1);
        if self.pinned_out.as_ref().is_none_or(|b| b.len() < words) {
            if self.out_h2d_pending {
                if let Some(ev) = self.out_h2d_done.as_ref() {
                    ev.synchronize()?;
                }
                self.out_h2d_pending = false;
            }
            self.pinned_out = Some(cuda.alloc_pinned_f32(words)?);
        }
        if self.out_h2d_done.is_none() {
            self.out_h2d_done = Some(AsyncEvent::new()?);
        }
        Ok(())
    }

    pub(super) fn ensure_meta(&mut self, cuda: &Cuda, words: usize) -> Result<(), CudaError> {
        let words = words.max(1);
        if self.pinned_meta.as_ref().is_none_or(|b| b.len() < words) {
            if self.meta_h2d_pending {
                if let Some(ev) = self.meta_h2d_done.as_ref() {
                    ev.synchronize()?;
                }
                self.meta_h2d_pending = false;
            }
            self.pinned_meta = Some(cuda.alloc_pinned_f32(words)?);
        }
        if self.meta_h2d_done.is_none() {
            self.meta_h2d_done = Some(AsyncEvent::new()?);
        }
        Ok(())
    }
}

impl Drop for HostSplitScratch {
    fn drop(&mut self) {
        let _ = self.sync_pending_h2d();
    }
}

#[derive(Clone, Copy)]
pub(super) struct GroupedPlan {
    pub(super) num_tiles: usize,
    pub(super) total_active: usize,
}

/// Groups valid `(token, slot)` assignments by `expert_id` via counting sort
/// and splits each active expert's range into tiles of up to `tile_m`.
///
/// Packs `[tile_expert, tile_offset, tile_len, sorted_tokens, sorted_slots]`
/// into `host.plan` for one small H2D upload.
pub(super) fn build_expert_groups_tiled(
    host: &mut HostGroupScratch,
    n_tokens: usize,
    top_k: usize,
    experts: usize,
    tile_m: usize,
) -> GroupedPlan {
    host.counts.clear();
    host.counts.resize(experts, 0);
    let mut total_active = 0usize;
    for &eid in &host.indices {
        if eid >= 0 && (eid as usize) < experts {
            host.counts[eid as usize] += 1;
            total_active += 1;
        }
    }
    if total_active == 0 {
        host.plan.clear();
        return GroupedPlan {
            num_tiles: 0,
            total_active: 0,
        };
    }

    host.offsets.clear();
    host.offsets.resize(experts, 0);
    let mut num_tiles = 0usize;
    let mut running = 0usize;
    for e in 0..experts {
        host.offsets[e] = running;
        let c = host.counts[e];
        if c > 0 {
            num_tiles += c.div_ceil(tile_m);
            running += c;
        }
    }

    host.plan.clear();
    host.plan.resize(3 * num_tiles + 2 * total_active, 0);
    let mut tile_idx = 0usize;
    for e in 0..experts {
        let c = host.counts[e];
        if c == 0 {
            continue;
        }
        let mut off = host.offsets[e];
        let mut rem = c;
        while rem > 0 {
            let take = rem.min(tile_m);
            host.plan[tile_idx] = e as i32;
            host.plan[num_tiles + tile_idx] = off as i32;
            host.plan[2 * num_tiles + tile_idx] = take as i32;
            tile_idx += 1;
            off += take;
            rem -= take;
        }
    }

    let tok_base = 3 * num_tiles;
    let slot_base = tok_base + total_active;
    for tok in 0..n_tokens {
        for s in 0..top_k {
            let slot = tok * top_k + s;
            let eid = host.indices[slot];
            if eid >= 0 && (eid as usize) < experts {
                let pos = host.offsets[eid as usize];
                host.offsets[eid as usize] = pos + 1;
                host.plan[tok_base + pos] = tok as i32;
                host.plan[slot_base + pos] = slot as i32;
            }
        }
    }

    GroupedPlan {
        num_tiles,
        total_active,
    }
}

/// Maximum expert count handled by the single-block shared-memory GPU grouping
/// kernel (`MR_GROUP_MAX_EXPERTS` in `cuda/kernels/moe_router.cu`).
pub(super) const GPU_EXPERT_GROUP_MAX_EXPERTS: usize = 1024;

/// Tight worst-case upper bound on the number of tiles emitted for
/// `n_tokens * top_k` routed slots across `experts` with tile width `tile_m`.
///
/// For per-expert counts `c_e >= 0` with `sum(c_e) <= S` and `A` active experts
/// (`A <= min(experts, S)`), `sum ceil(c_e / T) = A + sum floor((c_e - 1) / T)
/// <= A + floor((S - A) / T)`, which is monotonically non-decreasing in `A`, so
/// the maximum is attained at `A = min(experts, S)`.
pub(super) fn max_expert_group_tiles(
    n_tokens: usize,
    top_k: usize,
    experts: usize,
    tile_m: usize,
) -> usize {
    let slots = n_tokens.saturating_mul(top_k);
    if slots == 0 || experts == 0 || tile_m == 0 {
        return 0;
    }
    let active_cap = experts.min(slots);
    active_cap + (slots - active_cap) / tile_m
}

/// Builds the tiled expert-grouping plan directly on the device from `indices`
/// (`n_tokens * top_k`) into `plan` (`3 * max_tiles + 2 * n_tokens * top_k`)
/// without any host synchronization. Trailing tiles beyond the active count
/// carry `tile_expert = -1` and `tile_len = 0` so grouped matmul CTAs exit
/// immediately.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_expert_groups_tiled_gpu(
    cuda: &Cuda,
    indices: &DeviceBuffer,
    plan: &mut DeviceBuffer,
    n_tokens: usize,
    top_k: usize,
    experts: usize,
    tile_m: usize,
    max_tiles: usize,
    op: &'static str,
) -> Result<(), CudaError> {
    if n_tokens == 0 {
        return Ok(());
    }
    let slots = n_tokens
        .checked_mul(top_k)
        .ok_or_else(|| CudaError::invalid(op, "slot count overflows usize"))?;
    let plan_need = max_tiles
        .checked_mul(3)
        .and_then(|t| slots.checked_mul(2).and_then(|s| t.checked_add(s)))
        .ok_or_else(|| CudaError::invalid(op, "plan length overflows usize"))?;
    indices.require_len(slots, op)?;
    plan.require_len(plan_need, op)?;
    let idx_ptr = indices.i32_const(op)?;
    let plan_ptr = plan.i32_ptr(op)?;
    let n_c = dim(op, "n_tokens", n_tokens)?;
    let top_k_c = dim(op, "top_k", top_k)?;
    let experts_c = dim(op, "experts", experts)?;
    let tile_m_c = dim(op, "tile_m", tile_m)?;
    let max_tiles_c = dim(op, "max_tiles", max_tiles)?;
    // SAFETY: `indices` holds `n_tokens * top_k` i32 values and `plan` holds
    // `3 * max_tiles + 2 * n_tokens * top_k` i32 values on a live stream.
    check(
        unsafe {
            ffi::mantleCudaBuildExpertGroupsTiled(
                idx_ptr,
                n_c,
                top_k_c,
                experts_c,
                tile_m_c,
                max_tiles_c,
                plan_ptr,
                cuda.stream,
            )
        },
        op,
    )
}

pub(super) struct PlanPtrs {
    pub(super) tile_expert: *const i32,
    pub(super) tile_offset: *const i32,
    pub(super) tile_len: *const i32,
    pub(super) sorted_tokens: *const i32,
    pub(super) sorted_slots: *const i32,
}

/// Plan pointers for the tile range `tile_offset .. tile_offset + tile_count`
/// and sorted-row range `row_offset .. row_offset + row_count` of a grouped
/// plan uploaded by `build_expert_groups_tiled`. A pooled chunk passes its
/// own range with tile offsets rebased to `0..rows`, so intermediate
/// `gate_up` and `act_xq`/`act_xs` buffers only need one chunk's rows at a
/// time while `sorted_tokens` and `sorted_slots` advance into the global
/// sorted-row tables.
pub(super) fn plan_ptrs(
    plan: &DeviceBuffer,
    grouped: GroupedPlan,
    tile_offset: usize,
    tile_count: usize,
    row_offset: usize,
    row_count: usize,
    op: &'static str,
) -> Result<PlanPtrs, CudaError> {
    let need = 3 * grouped.num_tiles + 2 * grouped.total_active;
    plan.require_len(need, op)?;
    let tile_end = tile_offset
        .checked_add(tile_count)
        .ok_or_else(|| CudaError::invalid(op, "tile range overflows"))?;
    if tile_count == 0 || tile_end > grouped.num_tiles {
        return Err(CudaError::invalid(op, "tile range outside the plan"));
    }
    let row_end = row_offset
        .checked_add(row_count)
        .ok_or_else(|| CudaError::invalid(op, "row range overflows"))?;
    if row_count == 0 || row_end > grouped.total_active {
        return Err(CudaError::invalid(op, "row range outside the plan"));
    }
    let base = plan.i32_const(op)?;
    // SAFETY: `plan` holds `3 * num_tiles + 2 * total_active` i32 values and the
    // checked tile/row ranges keep every pointer inside its own sub-slice.
    unsafe {
        Ok(PlanPtrs {
            tile_expert: base.add(tile_offset),
            tile_offset: base.add(grouped.num_tiles + tile_offset),
            tile_len: base.add(2 * grouped.num_tiles + tile_offset),
            sorted_tokens: base.add(3 * grouped.num_tiles + row_offset),
            sorted_slots: base.add(3 * grouped.num_tiles + grouped.total_active + row_offset),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_expert_group_tiles_bound_is_tight_and_never_exceeded() {
        assert_eq!(max_expert_group_tiles(0, 8, 128, 32), 0);
        assert_eq!(max_expert_group_tiles(30, 0, 128, 32), 0);
        assert_eq!(max_expert_group_tiles(30, 8, 0, 32), 0);
        assert_eq!(max_expert_group_tiles(30, 8, 128, 0), 0);
        assert_eq!(max_expert_group_tiles(30, 8, 128, 32), 131);
        assert_eq!(max_expert_group_tiles(30, 8, 8, 32), 15);
        assert_eq!(max_expert_group_tiles(2, 5, 128, 32), 10);
        assert_eq!(max_expert_group_tiles(32, 1, 1, 32), 1);
        assert_eq!(max_expert_group_tiles(33, 1, 1, 32), 2);
        assert_eq!(max_expert_group_tiles(17, 3, 4, 1), 51);

        let mut host = HostGroupScratch::default();
        for &(n, top_k, experts, tile_m) in &[
            (1, 1, 1, 32),
            (1, 4, 8, 8),
            (9, 2, 6, 8),
            (30, 8, 128, 32),
            (30, 8, 128, 8),
            (30, 8, 8, 32),
            (32, 1, 1, 32),
            (33, 1, 1, 32),
            (64, 4, 16, 1),
            (256, 8, 128, 32),
            (256, 8, 1024, 32),
        ] {
            let slots = n * top_k;
            let bound = max_expert_group_tiles(n, top_k, experts, tile_m);
            assert!(bound <= slots, "bound {bound} > slots {slots}");
            assert!(3 * bound + 2 * slots <= 5 * slots);

            // Adversarial worst case: active_cap - 1 experts with 1 slot each,
            // remaining slots piled onto one expert.
            let active_cap = experts.min(slots);
            host.indices.clear();
            for s in 0..slots {
                let eid = if s < active_cap - 1 {
                    s as i32
                } else {
                    (active_cap - 1) as i32
                };
                host.indices.push(eid);
            }
            let worst = build_expert_groups_tiled(&mut host, n, top_k, experts, tile_m);
            assert_eq!(
                worst.num_tiles, bound,
                "bound not tight for n={n}, top_k={top_k}, experts={experts}, tile_m={tile_m}"
            );

            // All-same, round-robin, skewed, and sparse-with-invalids distributions.
            for mode in 0..4usize {
                host.indices.clear();
                for s in 0..slots {
                    let eid = match mode {
                        0 => 0,
                        1 => (s % experts) as i32,
                        2 => ((s * 37 + 13) % experts) as i32,
                        _ => {
                            if s % 5 == 0 {
                                -1
                            } else if s % 7 == 0 {
                                experts as i32
                            } else {
                                ((s * 17) % experts) as i32
                            }
                        }
                    };
                    host.indices.push(eid);
                }
                let got = build_expert_groups_tiled(&mut host, n, top_k, experts, tile_m);
                assert!(
                    got.num_tiles <= bound,
                    "mode {mode} exceeded bound ({} > {bound}) for n={n}, top_k={top_k}, experts={experts}, tile_m={tile_m}",
                    got.num_tiles
                );
            }
        }
    }

    #[test]
    fn build_expert_groups_tiled_gpu_matches_cpu_plan() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        let mut host = HostGroupScratch::default();
        for &(label, n, top_k, experts, tile_m, invalid_mode) in &[
            ("small dp4a", 28usize, 2usize, 6usize, 8usize, 0usize),
            ("inkling mma", 30, 8, 128, 32, 0),
            ("multi-chunk scan >256", 40, 4, 300, 32, 0),
            ("max gpu experts", 20, 2, GPU_EXPERT_GROUP_MAX_EXPERTS, 8, 0),
            ("mixed invalid indices", 25, 4, 64, 8, 1),
            ("all invalid indices", 12, 4, 32, 32, 2),
        ] {
            let slots = n * top_k;
            let indices: Vec<i32> = (0..slots)
                .map(|s| match invalid_mode {
                    2 => -1,
                    1 if s % 5 == 0 => -1,
                    1 if s % 11 == 0 => experts as i32,
                    _ => ((s * 73 + 19) % experts) as i32,
                })
                .collect();

            host.indices.clone_from(&indices);
            let cpu = build_expert_groups_tiled(&mut host, n, top_k, experts, tile_m);

            let max_tiles = max_expert_group_tiles(n, top_k, experts, tile_m);
            let plan_len = 3 * max_tiles + 2 * slots;
            let d_indices = cuda.alloc_i32(slots).expect("alloc indices");
            d_indices
                .upload_i32(&cuda, &indices)
                .expect("upload indices");
            let mut d_plan = cuda.alloc_i32(plan_len).expect("alloc plan");
            // Poison plan buffer so any unwritten trailing slot fails the check.
            d_plan
                .upload_i32(&cuda, &vec![0x5555_5555i32; plan_len])
                .expect("poison plan");

            build_expert_groups_tiled_gpu(
                &cuda,
                &d_indices,
                &mut d_plan,
                n,
                top_k,
                experts,
                tile_m,
                max_tiles,
                label,
            )
            .expect("gpu group");

            let mut gpu_plan = vec![0i32; plan_len];
            d_plan.download_i32(&cuda, &mut gpu_plan).expect("dl plan");

            let g_expert = &gpu_plan[0..max_tiles];
            let g_offset = &gpu_plan[max_tiles..2 * max_tiles];
            let g_len = &gpu_plan[2 * max_tiles..3 * max_tiles];
            let g_tokens = &gpu_plan[3 * max_tiles..3 * max_tiles + slots];
            let g_slots = &gpu_plan[3 * max_tiles + slots..3 * max_tiles + 2 * slots];

            // Active tiles match CPU identically.
            for t in 0..cpu.num_tiles {
                assert_eq!(g_expert[t], host.plan[t], "{label}: tile_expert[{t}]");
                assert_eq!(
                    g_offset[t],
                    host.plan[cpu.num_tiles + t],
                    "{label}: tile_offset[{t}]"
                );
                assert_eq!(
                    g_len[t],
                    host.plan[2 * cpu.num_tiles + t],
                    "{label}: tile_len[{t}]"
                );
            }
            // Trailing tiles carry sentinels.
            for t in cpu.num_tiles..max_tiles {
                assert_eq!(g_expert[t], -1, "{label}: pad tile_expert[{t}]");
                assert_eq!(g_offset[t], 0, "{label}: pad tile_offset[{t}]");
                assert_eq!(g_len[t], 0, "{label}: pad tile_len[{t}]");
            }

            // Per-expert (token, slot) sets match CPU identically (scatter order
            // within an expert may permute due to atomicAdd).
            let c_tok_base = 3 * cpu.num_tiles;
            let c_slot_base = c_tok_base + cpu.total_active;
            let mut row = 0usize;
            for (e, &count) in host.counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let mut cpu_pairs: Vec<(i32, i32)> = (row..row + count)
                    .map(|p| (host.plan[c_tok_base + p], host.plan[c_slot_base + p]))
                    .collect();
                let mut gpu_pairs: Vec<(i32, i32)> = (row..row + count)
                    .map(|p| {
                        let tok = g_tokens[p];
                        let slot = g_slots[p];
                        assert_eq!(tok, slot / top_k as i32, "{label}: tok != slot/top_k");
                        assert_eq!(indices[slot as usize], e as i32, "{label}: wrong expert");
                        (tok, slot)
                    })
                    .collect();
                cpu_pairs.sort_unstable();
                gpu_pairs.sort_unstable();
                assert_eq!(gpu_pairs, cpu_pairs, "{label}: expert {e} pairs mismatch");
                row += count;
            }
            assert_eq!(row, cpu.total_active);
        }
    }
}
