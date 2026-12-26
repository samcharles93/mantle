//! Shared batch scratch, grouped plan and chunk helpers.

use super::{RoutedActivation, TableExpertLayout, TableGateUpLayout};
use crate::ffi;
use crate::{Cuda, CudaError, DeviceBuffer, check, dim};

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

/// Token tile width shared with `QD_MOE_TILE_M` and `NE_MOE_TILE_M`.
pub(super) const MOE_BATCH_TILE_M: usize = 8;

/// Token tile width shared with `QD_MOE_MMA_BN` for INT8 Tensor Core table MoE.
pub(super) const TABLE_MMA_TILE_M: usize = 32;

/// True when `moe_table_grouped_mma_kernel` can execute both `gate_up` and
/// `down` for `experts_layout` on this device (`sm_80+`, uniform format per
/// projection, 32-column aligned, and 64-row aligned for split gate/up).
pub(super) fn table_grouped_use_mma(
    cuda: &Cuda,
    experts_layout: &TableExpertLayout,
    width: usize,
    hidden: usize,
) -> bool {
    if !crate::quant_batch_mma_supported(cuda)
        || !hidden.is_multiple_of(32)
        || !width.is_multiple_of(32)
    {
        return false;
    }
    match experts_layout {
        TableExpertLayout::Stacked { gate_up, down, .. } => {
            gate_up.format_hint() >= 0 && down.format_hint() >= 0
        }
        TableExpertLayout::Separate { down, .. } => {
            width.is_multiple_of(64)
                && experts_layout.gate_up_format_hint() >= 0
                && down.format_hint() >= 0
        }
    }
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
pub(super) const SMALL_BATCH_DIRECT_MAX: usize = 8;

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

#[derive(Default)]
pub(super) struct HostGroupScratch {
    pub(super) indices: Vec<i32>,
    pub(super) counts: Vec<usize>,
    pub(super) offsets: Vec<usize>,
    pub(super) plan: Vec<i32>,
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

pub(super) struct PlanPtrs {
    pub(super) tile_expert: *const i32,
    pub(super) tile_offset: *const i32,
    pub(super) tile_len: *const i32,
    pub(super) sorted_tokens: *const i32,
    pub(super) sorted_slots: *const i32,
}

pub(super) fn plan_ptrs(
    plan: &DeviceBuffer,
    grouped: GroupedPlan,
    op: &'static str,
) -> Result<PlanPtrs, CudaError> {
    let need = 3 * grouped.num_tiles + 2 * grouped.total_active;
    plan.require_len(need, op)?;
    let base = plan.i32_const(op)?;
    // SAFETY: `plan` was validated to hold at least `3 * num_tiles + 2 * total_active`
    // `i32` elements, so every sub-slice stays inside the allocation.
    unsafe {
        Ok(PlanPtrs {
            tile_expert: base,
            tile_offset: base.add(grouped.num_tiles),
            tile_len: base.add(2 * grouped.num_tiles),
            sorted_tokens: base.add(3 * grouped.num_tiles),
            sorted_slots: base.add(3 * grouped.num_tiles + grouped.total_active),
        })
    }
}

/// Plan pointers for the tile range `tile_offset .. tile_offset + tile_count`
/// of a full grouped plan uploaded by `build_expert_groups`. Tile offsets are
/// rebased to `0..rows` per expert chunk so intermediate `gate_up` and
/// `act_xq`/`act_xs` buffers only need one chunk's rows at a time, while
/// `sorted_tokens` and `sorted_slots` advance by `row_offset` into the global
/// sorted-row tables.
pub(super) fn pooled_plan_ptrs(
    plan: &DeviceBuffer,
    num_tiles: usize,
    total_active: usize,
    tile_offset: usize,
    tile_count: usize,
    row_offset: usize,
    row_count: usize,
    op: &'static str,
) -> Result<PlanPtrs, CudaError> {
    let need = 3 * num_tiles + 2 * total_active;
    plan.require_len(need, op)?;
    let end = tile_offset
        .checked_add(tile_count)
        .ok_or_else(|| CudaError::invalid(op, "tile range overflows"))?;
    if tile_count == 0 || end > num_tiles {
        return Err(CudaError::invalid(op, "tile range outside the plan"));
    }
    let row_end = row_offset
        .checked_add(row_count)
        .ok_or_else(|| CudaError::invalid(op, "row range overflows"))?;
    if row_count == 0 || row_end > total_active {
        return Err(CudaError::invalid(op, "row range outside the plan"));
    }
    let base = plan.i32_const(op)?;
    // SAFETY: `plan` holds `3 * num_tiles + 2 * total_active` i32 values and the
    // checked tile/row ranges keep every pointer inside its own sub-slice.
    unsafe {
        Ok(PlanPtrs {
            tile_expert: base.add(tile_offset),
            tile_offset: base.add(num_tiles + tile_offset),
            tile_len: base.add(2 * num_tiles + tile_offset),
            sorted_tokens: base.add(3 * num_tiles + row_offset),
            sorted_slots: base.add(3 * num_tiles + total_active + row_offset),
        })
    }
}
