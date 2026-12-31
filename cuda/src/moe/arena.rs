//! Shared two-bank ping-pong VRAM staging arena for MoE prefill streaming.
//!
//! Instead of dedicating a small per-layer streaming pool to every offloaded
//! MoE layer, prefill shares one pair of large device byte banks (`2 × 32 MiB`
//! by default) across every host-routed layer in the model. Each layer
//! partitions a bank into 64-byte-aligned SoA weight regions for up to
//! `bank_cap` experts, uploads one immutable descriptor table on `cuda.stream`,
//! and ping-pongs active-only expert chunks across the two banks while
//! overlapping H2D DMA with grouped GPU compute.

use super::{
    HostGroupScratch, MOE_BATCH_TILE_M, POOLED_MOE_SCRATCH_HEADROOM, PinnedStackedExperts,
    PlanPtrs, SeparatePoolGeometry, StackedPoolGeometry, TABLE_MMA_TILE_M, TableGateUpLayout,
    TableLayoutPtrs, TableMatrixPtrs, align64, build_expert_groups_tiled, contiguous_runs,
    plan_ptrs, pool_expert_desc, quantize_x_batch, separate_pool_desc, separate_pool_geometry,
    stacked_pool_geometry, table_mat_regions, weighted_reduce_batch,
};
use crate::ffi;
use crate::host_transfer::{AsyncEvent, PinnedByteBuffer, StreamTransfer};
use crate::{Cuda, CudaError, DeviceBuffer, TableFormat, check, dim};
use mantle_engine::model::Mat;

/// Default size of each ping-pong staging bank (32 MiB).
pub const DEFAULT_ARENA_BANK_BYTES: usize = 32 << 20;

/// Maximum per-bank staging size for Latent Shortcut MoE prefill (16 MiB).
pub const DEFAULT_LATENT_BANK_BYTES: usize = 16 << 20;

/// Default combined device footprint of both ping-pong staging banks (64 MiB).
pub const PREFILL_ARENA_TOTAL_BYTES: usize = 2 * DEFAULT_ARENA_BANK_BYTES;

const DESC_SIZE: usize = std::mem::size_of::<ffi::QuantTableExpertDesc>();
const _: () = assert!(DESC_SIZE == 32);

/// Maximum 64-byte alignment padding across the up to six SoA regions in a bank.
const MAX_REGION_ALIGN_PAD: usize = 6 * 64;

fn min_arena_bank_bytes(
    max_single_expert_bytes: usize,
    op: &'static str,
) -> Result<usize, CudaError> {
    if max_single_expert_bytes == 0 {
        return Err(CudaError::invalid(
            op,
            "max_single_expert_bytes must be positive",
        ));
    }
    let padded = max_single_expert_bytes
        .checked_add(MAX_REGION_ALIGN_PAD)
        .ok_or_else(|| CudaError::invalid(op, "minimum arena bank size overflows"))?;
    align64(padded)
}

fn desc_role_stride(experts: usize, op: &'static str) -> Result<usize, CudaError> {
    if experts == 0 {
        return Err(CudaError::invalid(op, "expert count must be positive"));
    }
    let raw = experts
        .checked_mul(DESC_SIZE)
        .ok_or_else(|| CudaError::invalid(op, "descriptor table size overflows"))?;
    align64(raw)
}

fn desc_buffer_bytes(max_experts: usize, op: &'static str) -> Result<usize, CudaError> {
    desc_role_stride(max_experts, op)?
        .checked_mul(3)
        .ok_or_else(|| CudaError::invalid(op, "descriptor buffer size overflows"))
}

fn pack_aligned_regions<const N: usize>(
    lens: [usize; N],
    op: &'static str,
) -> Result<([usize; N], usize), CudaError> {
    let mut offs = [0usize; N];
    let mut cursor = 0usize;
    for (i, (off_slot, &len)) in offs.iter_mut().zip(&lens).enumerate() {
        let off = if i == 0 { 0 } else { align64(cursor)? };
        *off_slot = off;
        cursor = off
            .checked_add(len)
            .ok_or_else(|| CudaError::invalid(op, "arena bank layout overflows"))?;
    }
    Ok((offs, cursor))
}

fn prefix_slab_offsets<const N: usize>(
    lens: [usize; N],
    op: &'static str,
) -> Result<([usize; N], usize), CudaError> {
    let mut offs = [0usize; N];
    let mut total = 0usize;
    for (off_slot, &len) in offs.iter_mut().zip(&lens) {
        *off_slot = total;
        total = total
            .checked_add(len)
            .ok_or_else(|| CudaError::invalid(op, "staging byte total overflows"))?;
    }
    Ok((offs, total))
}

fn write_desc_le(dst: &mut [u8], d: ffi::QuantTableExpertDesc) {
    dst[0..8].copy_from_slice(&d.q_off.to_le_bytes());
    dst[8..16].copy_from_slice(&d.scale_off.to_le_bytes());
    dst[16..20].copy_from_slice(&d.groups_per_row.to_le_bytes());
    dst[20..24].copy_from_slice(&d.gshift.to_le_bytes());
    dst[24..28].copy_from_slice(&d.format.to_le_bytes());
    dst[28..32].copy_from_slice(&d.pad.to_le_bytes());
}

fn upload_pinned_bytes_on_compute(
    cuda: &Cuda,
    dst: &DeviceBuffer,
    src: &PinnedByteBuffer,
    bytes: usize,
    op: &'static str,
) -> Result<(), CudaError> {
    if bytes == 0 {
        return Ok(());
    }
    if bytes > dst.byte_len() || bytes > src.len {
        return Err(CudaError::invalid(
            op,
            format!(
                "descriptor upload {bytes} B exceeds dst {} B or src {} B",
                dst.byte_len(),
                src.len
            ),
        ));
    }
    let dst_ptr = dst.u8_ptr(op)?;
    // SAFETY: `bytes` fits within both device `dst` and pinned host `src`, and
    // `cuda.stream` is live.
    check(
        unsafe {
            ffi::cudaMemcpyAsync(
                dst_ptr.cast(),
                src.as_ptr().cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        },
        op,
    )
}

fn ensure_transfer_stage(
    transfer: &mut StreamTransfer,
    bank: usize,
    total_bytes: usize,
) -> Result<&mut [u8], CudaError> {
    if transfer.h2d_pending[bank] {
        transfer.h2d_done[bank].synchronize()?;
        transfer.h2d_pending[bank] = false;
    }
    let need_alloc = transfer.stages[bank]
        .as_ref()
        .is_none_or(|b| b.len < total_bytes);
    if need_alloc {
        transfer.stages[bank] = None;
        transfer.stages[bank] = Some(PinnedByteBuffer::alloc(total_bytes)?);
    }
    Ok(transfer.stages[bank]
        .as_mut()
        .expect("pinned stage allocated")
        .as_mut_slice())
}

fn upload_stage_slabs(
    transfer: &mut StreamTransfer,
    bank: usize,
    dst: &DeviceBuffer,
    slabs: &[(usize, usize, usize)],
) -> Result<(), CudaError> {
    let stage_ptr = transfer.stages[bank]
        .as_ref()
        .expect("pinned stage allocated")
        .as_ptr();
    transfer.wait_compute_on_h2d(bank)?;
    let enqueue = (|| -> Result<(), CudaError> {
        for &(dst_off, src_off, len) in slabs {
            // SAFETY: callers bounds-checked `src_off + len <= stage.len`, and
            // `transfer.stages[bank]` stays pinned until `h2d_done[bank]` completes.
            let src = unsafe { stage_ptr.add(src_off) };
            transfer.stream.upload_u8_at(dst, dst_off, src, len)?;
        }
        Ok(())
    })();
    if enqueue.is_err() {
        let _ = transfer.record_h2d_done(bank);
        return enqueue;
    }
    transfer.record_h2d_done(bank)
}

/// Shared two-role staging helper copying `(first, second)` stacked matrix runs
/// into `transfer`'s pinned stage and queueing async DMA into `dst_bank`.
#[allow(clippy::too_many_arguments)]
fn upload_stacked_pair_staged(
    transfer: &mut StreamTransfer,
    bank: usize,
    dst_bank: &DeviceBuffer,
    first: &Mat,
    second: &Mat,
    bl: &StackedBankLayout,
    geo1: &StackedPoolGeometry,
    geo2: &StackedPoolGeometry,
    ids: &[usize],
    op: &'static str,
) -> Result<(), CudaError> {
    let reg1 = table_mat_regions(first)?;
    let reg2 = table_mat_regions(second)?;
    let count = ids.len();
    let s1_bytes = geo1
        .expert_scale_elems
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(op, "first matrix scale size overflows"))?;
    let s2_bytes = geo2
        .expert_scale_elems
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(op, "second matrix scale size overflows"))?;
    let slab_lens = [
        count * geo1.expert_q_bytes,
        count * s1_bytes,
        count * geo2.expert_q_bytes,
        count * s2_bytes,
    ];
    let (slab_offs, total_bytes) = prefix_slab_offsets(slab_lens, op)?;
    let pairs: Vec<(usize, usize)> = ids
        .iter()
        .enumerate()
        .map(|(slot, &eid)| (eid, slot))
        .collect();
    let runs = contiguous_runs(&pairs);
    {
        let stage = ensure_transfer_stage(transfer, bank, total_bytes)?;
        let copy_run = |stage: &mut [u8],
                        slab_off: usize,
                        src: &[u8],
                        stride: usize,
                        e0: usize,
                        s0: usize,
                        run_len: usize|
         -> Result<(), CudaError> {
            let bytes = run_len * stride;
            let src_start = e0 * stride;
            let src_slice = src
                .get(src_start..src_start + bytes)
                .ok_or_else(|| CudaError::invalid(op, "stacked expert run out of bounds"))?;
            let dst_start = slab_off + s0 * stride;
            stage[dst_start..dst_start + bytes].copy_from_slice(src_slice);
            Ok(())
        };
        for &(e0, s0, run_len) in &runs {
            copy_run(
                stage,
                slab_offs[0],
                reg1.data,
                geo1.expert_q_bytes,
                e0,
                s0,
                run_len,
            )?;
            copy_run(stage, slab_offs[1], reg1.scales, s1_bytes, e0, s0, run_len)?;
            copy_run(
                stage,
                slab_offs[2],
                reg2.data,
                geo2.expert_q_bytes,
                e0,
                s0,
                run_len,
            )?;
            copy_run(stage, slab_offs[3], reg2.scales, s2_bytes, e0, s0, run_len)?;
        }
    }
    let slabs = [
        (bl.gu_q_off, slab_offs[0], slab_lens[0]),
        (bl.gu_s_off, slab_offs[1], slab_lens[1]),
        (bl.dn_q_off, slab_offs[2], slab_lens[2]),
        (bl.dn_s_off, slab_offs[3], slab_lens[3]),
    ];
    upload_stage_slabs(transfer, bank, dst_bank, &slabs)
}

/// Host-side level-table expert matrices streamed through [`TablePrefillArena`].
pub(crate) enum ArenaSource<'a> {
    Stacked {
        gate_up: &'a Mat,
        down: &'a Mat,
        experts: usize,
        intermediate: usize,
        hidden: usize,
        layout: TableGateUpLayout,
        pinned: Option<&'a PinnedStackedExperts>,
    },
    Separate {
        gates: &'a [&'a Mat],
        ups: &'a [&'a Mat],
        downs: &'a [&'a Mat],
        intermediate: usize,
        hidden: usize,
    },
}

impl ArenaSource<'_> {
    pub(crate) fn experts(&self) -> usize {
        match self {
            Self::Stacked { experts, .. } => *experts,
            Self::Separate { gates, .. } => gates.len(),
        }
    }

    pub(crate) fn intermediate(&self) -> usize {
        match self {
            Self::Stacked { intermediate, .. } | Self::Separate { intermediate, .. } => {
                *intermediate
            }
        }
    }

    pub(crate) fn hidden(&self) -> usize {
        match self {
            Self::Stacked { hidden, .. } | Self::Separate { hidden, .. } => *hidden,
        }
    }

    /// Raw weight payload bytes (`q + scales`) for one expert in this layer.
    pub(crate) fn single_expert_bytes(&self) -> Result<usize, CudaError> {
        const OP: &str = "ArenaSource::single_expert_bytes";
        match self {
            Self::Stacked {
                gate_up,
                down,
                experts,
                intermediate,
                hidden,
                ..
            } => {
                let gu = stacked_pool_geometry(gate_up, *experts, 2 * *intermediate)?;
                let dn = stacked_pool_geometry(down, *experts, *hidden)?;
                let per_expert = [
                    gu.expert_q_bytes,
                    gu.expert_scale_elems
                        .checked_mul(2)
                        .ok_or_else(|| CudaError::invalid(OP, "gate_up scale size overflows"))?,
                    dn.expert_q_bytes,
                    dn.expert_scale_elems
                        .checked_mul(2)
                        .ok_or_else(|| CudaError::invalid(OP, "down scale size overflows"))?,
                ];
                per_expert
                    .into_iter()
                    .try_fold(0usize, usize::checked_add)
                    .ok_or_else(|| CudaError::invalid(OP, "single expert byte size overflows"))
            }
            Self::Separate {
                gates,
                ups,
                downs,
                intermediate,
                hidden,
            } => {
                let experts = gates.len();
                if experts == 0 || ups.len() != experts || downs.len() != experts {
                    return Err(CudaError::invalid(OP, "separate expert count mismatch"));
                }
                let gate = separate_pool_geometry(gates, *intermediate, *hidden)?;
                let up = separate_pool_geometry(ups, *intermediate, *hidden)?;
                let down = separate_pool_geometry(downs, *hidden, *intermediate)?;
                let per_expert = [
                    gate.slot_q_bytes,
                    gate.slot_scale_elems
                        .checked_mul(2)
                        .ok_or_else(|| CudaError::invalid(OP, "gate scale size overflows"))?,
                    up.slot_q_bytes,
                    up.slot_scale_elems
                        .checked_mul(2)
                        .ok_or_else(|| CudaError::invalid(OP, "up scale size overflows"))?,
                    down.slot_q_bytes,
                    down.slot_scale_elems
                        .checked_mul(2)
                        .ok_or_else(|| CudaError::invalid(OP, "down scale size overflows"))?,
                ];
                per_expert
                    .into_iter()
                    .try_fold(0usize, usize::checked_add)
                    .ok_or_else(|| CudaError::invalid(OP, "single expert byte size overflows"))
            }
        }
    }
}

/// 64-byte-aligned SoA region offsets inside one arena bank for stacked experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StackedBankLayout {
    pub(crate) gu_q_off: usize,
    pub(crate) gu_q_len: usize,
    pub(crate) gu_s_off: usize,
    pub(crate) gu_s_len: usize,
    pub(crate) dn_q_off: usize,
    pub(crate) dn_q_len: usize,
    pub(crate) dn_s_off: usize,
    pub(crate) dn_s_len: usize,
    pub(crate) used_bytes: usize,
}

/// 64-byte-aligned SoA region offsets inside one arena bank for separate experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SeparateBankLayout {
    pub(crate) gate_q_off: usize,
    pub(crate) gate_q_len: usize,
    pub(crate) gate_s_off: usize,
    pub(crate) gate_s_len: usize,
    pub(crate) up_q_off: usize,
    pub(crate) up_q_len: usize,
    pub(crate) up_s_off: usize,
    pub(crate) up_s_len: usize,
    pub(crate) dn_q_off: usize,
    pub(crate) dn_q_len: usize,
    pub(crate) dn_s_off: usize,
    pub(crate) dn_s_len: usize,
    pub(crate) used_bytes: usize,
}

/// Per-layer SoA partition of one arena bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaBankLayout {
    Stacked(StackedBankLayout),
    Separate(SeparateBankLayout),
}

impl ArenaBankLayout {
    pub(crate) fn used_bytes(&self) -> usize {
        match self {
            Self::Stacked(l) => l.used_bytes,
            Self::Separate(l) => l.used_bytes,
        }
    }

    /// Computes `(bank_cap, StackedBankLayout)` fitting `experts` stacked
    /// experts with per-expert region sizes `[gu_q, gu_s, dn_q, dn_s]` inside
    /// `bank_bytes`.
    pub(crate) fn plan_stacked(
        experts: usize,
        per_expert: [usize; 4],
        bank_bytes: usize,
    ) -> Result<(usize, StackedBankLayout), CudaError> {
        const OP: &str = "ArenaBankLayout::plan_stacked";
        let sum = validate_per_expert_regions(experts, &per_expert, &[1, 3], OP)?;
        let (cap, offs, lens, used_bytes) = fit_bank_cap(experts, per_expert, sum, bank_bytes, OP)?;
        Ok((
            cap,
            StackedBankLayout {
                gu_q_off: offs[0],
                gu_q_len: lens[0],
                gu_s_off: offs[1],
                gu_s_len: lens[1],
                dn_q_off: offs[2],
                dn_q_len: lens[2],
                dn_s_off: offs[3],
                dn_s_len: lens[3],
                used_bytes,
            },
        ))
    }

    /// Computes `(bank_cap, SeparateBankLayout)` fitting `experts` separate
    /// experts with per-expert region sizes `[gate_q, gate_s, up_q, up_s, dn_q, dn_s]`
    /// inside `bank_bytes`.
    pub(crate) fn plan_separate(
        experts: usize,
        per_expert: [usize; 6],
        bank_bytes: usize,
    ) -> Result<(usize, SeparateBankLayout), CudaError> {
        const OP: &str = "ArenaBankLayout::plan_separate";
        let sum = validate_per_expert_regions(experts, &per_expert, &[1, 3, 5], OP)?;
        let (cap, offs, lens, used_bytes) = fit_bank_cap(experts, per_expert, sum, bank_bytes, OP)?;
        Ok((
            cap,
            SeparateBankLayout {
                gate_q_off: offs[0],
                gate_q_len: lens[0],
                gate_s_off: offs[1],
                gate_s_len: lens[1],
                up_q_off: offs[2],
                up_q_len: lens[2],
                up_s_off: offs[3],
                up_s_len: lens[3],
                dn_q_off: offs[4],
                dn_q_len: lens[4],
                dn_s_off: offs[5],
                dn_s_len: lens[5],
                used_bytes,
            },
        ))
    }
}

fn validate_per_expert_regions(
    experts: usize,
    per_expert: &[usize],
    scale_indices: &[usize],
    op: &'static str,
) -> Result<usize, CudaError> {
    if experts == 0 || per_expert.contains(&0) {
        return Err(CudaError::invalid(op, "invalid expert region dimensions"));
    }
    for &idx in scale_indices {
        if !per_expert[idx].is_multiple_of(2) {
            return Err(CudaError::invalid(
                op,
                "scale region byte size must be even",
            ));
        }
    }
    per_expert
        .iter()
        .copied()
        .try_fold(0usize, usize::checked_add)
        .ok_or_else(|| CudaError::invalid(op, "per-expert byte total overflows"))
}

fn fit_bank_cap<const N: usize>(
    experts: usize,
    per_expert: [usize; N],
    per_expert_sum: usize,
    bank_bytes: usize,
    op: &'static str,
) -> Result<(usize, [usize; N], [usize; N], usize), CudaError> {
    let mut cap = (bank_bytes / per_expert_sum).clamp(1, experts);
    loop {
        let mut lens = [0usize; N];
        for (slot, &bytes) in lens.iter_mut().zip(&per_expert) {
            *slot = cap
                .checked_mul(bytes)
                .ok_or_else(|| CudaError::invalid(op, "bank region length overflows"))?;
        }
        let (offs, used_bytes) = pack_aligned_regions(lens, op)?;
        if used_bytes <= bank_bytes {
            return Ok((cap, offs, lens, used_bytes));
        }
        if cap == 1 {
            return Err(CudaError::invalid(
                op,
                format!("single expert requires {used_bytes} B, arena bank holds {bank_bytes} B"),
            ));
        }
        cap -= 1;
    }
}

pub(super) enum ArenaLayerKind {
    Stacked {
        gu: StackedPoolGeometry,
        dn: StackedPoolGeometry,
        layout: TableGateUpLayout,
    },
    Separate {
        gate: SeparatePoolGeometry,
        up: SeparatePoolGeometry,
        down: SeparatePoolGeometry,
    },
}

/// Resolved per-layer geometry and arena bank partitioning for one MoE layer.
pub(crate) struct ArenaLayerPlan {
    pub(crate) experts: usize,
    pub(crate) intermediate: usize,
    pub(crate) hidden: usize,
    pub(crate) bank_cap: usize,
    pub(crate) single_expert_bytes: usize,
    pub(crate) desc_role_stride: usize,
    pub(crate) bank_layout: ArenaBankLayout,
    pub(super) kind: ArenaLayerKind,
}

impl ArenaLayerPlan {
    pub(crate) fn from_source(
        source: &ArenaSource<'_>,
        bank_bytes: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "ArenaLayerPlan::from_source";
        match source {
            ArenaSource::Stacked {
                gate_up,
                down,
                experts,
                intermediate,
                hidden,
                layout,
                ..
            } => {
                if *experts == 0 || *intermediate == 0 || *hidden == 0 {
                    return Err(CudaError::invalid(OP, "invalid stacked arena layer shape"));
                }
                let gu = stacked_pool_geometry(gate_up, *experts, 2 * *intermediate)?;
                let dn = stacked_pool_geometry(down, *experts, *hidden)?;
                if gu.cols != *hidden || dn.cols != *intermediate {
                    return Err(CudaError::invalid(
                        OP,
                        "stacked arena matrix shape mismatch",
                    ));
                }
                let gu_s = gu
                    .expert_scale_elems
                    .checked_mul(2)
                    .ok_or_else(|| CudaError::invalid(OP, "gate_up scale size overflows"))?;
                let dn_s = dn
                    .expert_scale_elems
                    .checked_mul(2)
                    .ok_or_else(|| CudaError::invalid(OP, "down scale size overflows"))?;
                let per_expert = [gu.expert_q_bytes, gu_s, dn.expert_q_bytes, dn_s];
                let single_expert_bytes = per_expert
                    .into_iter()
                    .try_fold(0usize, usize::checked_add)
                    .ok_or_else(|| CudaError::invalid(OP, "single expert size overflows"))?;
                let (bank_cap, bl) =
                    ArenaBankLayout::plan_stacked(*experts, per_expert, bank_bytes)?;
                let stride = desc_role_stride(*experts, OP)?;
                Ok(Self {
                    experts: *experts,
                    intermediate: *intermediate,
                    hidden: *hidden,
                    bank_cap,
                    single_expert_bytes,
                    desc_role_stride: stride,
                    bank_layout: ArenaBankLayout::Stacked(bl),
                    kind: ArenaLayerKind::Stacked {
                        gu,
                        dn,
                        layout: *layout,
                    },
                })
            }
            ArenaSource::Separate {
                gates,
                ups,
                downs,
                intermediate,
                hidden,
            } => {
                let experts = gates.len();
                if experts == 0
                    || ups.len() != experts
                    || downs.len() != experts
                    || *intermediate == 0
                    || *hidden == 0
                {
                    return Err(CudaError::invalid(OP, "invalid separate arena layer shape"));
                }
                let gate = separate_pool_geometry(gates, *intermediate, *hidden)?;
                let up = separate_pool_geometry(ups, *intermediate, *hidden)?;
                if gate.wants_rht64 != up.wants_rht64 {
                    return Err(CudaError::invalid(
                        OP,
                        "separate MoE gate and up experts must agree on RHT-64 basis",
                    ));
                }
                let down = separate_pool_geometry(downs, *hidden, *intermediate)?;
                let gate_s = gate
                    .slot_scale_elems
                    .checked_mul(2)
                    .ok_or_else(|| CudaError::invalid(OP, "gate scale size overflows"))?;
                let up_s = up
                    .slot_scale_elems
                    .checked_mul(2)
                    .ok_or_else(|| CudaError::invalid(OP, "up scale size overflows"))?;
                let dn_s = down
                    .slot_scale_elems
                    .checked_mul(2)
                    .ok_or_else(|| CudaError::invalid(OP, "down scale size overflows"))?;
                let per_expert = [
                    gate.slot_q_bytes,
                    gate_s,
                    up.slot_q_bytes,
                    up_s,
                    down.slot_q_bytes,
                    dn_s,
                ];
                let single_expert_bytes = per_expert
                    .into_iter()
                    .try_fold(0usize, usize::checked_add)
                    .ok_or_else(|| CudaError::invalid(OP, "single expert size overflows"))?;
                let (bank_cap, bl) =
                    ArenaBankLayout::plan_separate(experts, per_expert, bank_bytes)?;
                let stride = desc_role_stride(experts, OP)?;
                Ok(Self {
                    experts,
                    intermediate: *intermediate,
                    hidden: *hidden,
                    bank_cap,
                    single_expert_bytes,
                    desc_role_stride: stride,
                    bank_layout: ArenaBankLayout::Separate(bl),
                    kind: ArenaLayerKind::Separate { gate, up, down },
                })
            }
        }
    }

    pub(crate) fn gate_up_wants_rht64(&self) -> bool {
        match &self.kind {
            ArenaLayerKind::Stacked { gu, .. } => gu.format.wants_rht64(),
            ArenaLayerKind::Separate { gate, up, .. } => gate.wants_rht64 || up.wants_rht64,
        }
    }
}

/// Shared two-bank ping-pong VRAM staging arena owned by
/// [`super::TableRoutedBatchScratch`] across all offloaded MoE layers.
pub struct TablePrefillArena {
    banks: [DeviceBuffer; 2],
    bank_bytes: usize,
    desc_dev: DeviceBuffer,
    desc_host: PinnedByteBuffer,
    desc_cap_experts: usize,
    desc_upload_done: AsyncEvent,
    desc_upload_pending: bool,
}

impl Drop for TablePrefillArena {
    fn drop(&mut self) {
        if self.desc_upload_pending {
            let _ = self.desc_upload_done.synchronize();
            self.desc_upload_pending = false;
        }
    }
}

impl TablePrefillArena {
    /// Allocates a two-bank arena sized for `max_experts` and experts up to
    /// `max_single_expert_bytes`, halving the bank size down toward the
    /// single-expert floor if VRAM headroom is tight.
    pub fn new(
        cuda: &Cuda,
        max_experts: usize,
        max_single_expert_bytes: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TablePrefillArena::new";
        let min_bank_bytes = min_arena_bank_bytes(max_single_expert_bytes, OP)?;
        let half_experts = max_experts.div_ceil(2).max(1);
        let half_layer_bytes = align64(
            half_experts
                .checked_mul(max_single_expert_bytes)
                .and_then(|v| v.checked_add(MAX_REGION_ALIGN_PAD))
                .ok_or_else(|| CudaError::invalid(OP, "target arena bank size overflows"))?,
        )?;
        let target_bank_bytes = DEFAULT_ARENA_BANK_BYTES
            .min(half_layer_bytes)
            .max(min_bank_bytes);
        let desc_bytes = desc_buffer_bytes(max_experts, OP)?;
        let desc_dev = cuda.alloc_u8(desc_bytes)?;
        let desc_host = PinnedByteBuffer::alloc(desc_bytes)?;
        let desc_upload_done = AsyncEvent::new()?;

        let mut bank_bytes = target_bank_bytes;
        let banks = loop {
            let pair = (|| -> Result<[DeviceBuffer; 2], CudaError> {
                let b0 = cuda.alloc_u8(bank_bytes)?;
                let b1 = cuda.alloc_u8(bank_bytes)?;
                Ok([b0, b1])
            })();
            match pair {
                Ok(pair) => {
                    let headroom_ok = bank_bytes <= min_bank_bytes
                        || cuda
                            .mem_info()
                            .is_ok_and(|(free, _)| free >= POOLED_MOE_SCRATCH_HEADROOM);
                    if headroom_ok {
                        break pair;
                    }
                    drop(pair);
                    bank_bytes = align64(bank_bytes / 2)?.max(min_bank_bytes);
                }
                Err(_) if bank_bytes > min_bank_bytes => {
                    bank_bytes = align64(bank_bytes / 2)?.max(min_bank_bytes);
                }
                Err(err) => return Err(err),
            }
        };

        Ok(Self {
            banks,
            bank_bytes,
            desc_dev,
            desc_host,
            desc_cap_experts: max_experts,
            desc_upload_done,
            desc_upload_pending: false,
        })
    }

    #[cfg(test)]
    pub(super) fn with_bank_bytes(
        cuda: &Cuda,
        max_experts: usize,
        bank_bytes: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TablePrefillArena::with_bank_bytes";
        let bank_bytes = align64(bank_bytes)?;
        let desc_bytes = desc_buffer_bytes(max_experts, OP)?;
        Ok(Self {
            banks: [cuda.alloc_u8(bank_bytes)?, cuda.alloc_u8(bank_bytes)?],
            bank_bytes,
            desc_dev: cuda.alloc_u8(desc_bytes)?,
            desc_host: PinnedByteBuffer::alloc(desc_bytes)?,
            desc_cap_experts: max_experts,
            desc_upload_done: AsyncEvent::new()?,
            desc_upload_pending: false,
        })
    }

    /// Bytes available in each ping-pong bank.
    pub fn bank_bytes(&self) -> usize {
        self.bank_bytes
    }

    /// Combined device bytes held by both banks and the descriptor table.
    pub fn total_bytes(&self) -> usize {
        self.banks[0].byte_len() + self.banks[1].byte_len() + self.desc_dev.byte_len()
    }

    pub(super) fn desc_cap_experts(&self) -> usize {
        self.desc_cap_experts
    }

    pub(super) fn bank_fits(&self, max_single_expert_bytes: usize) -> Result<bool, CudaError> {
        let min_bank = min_arena_bank_bytes(max_single_expert_bytes, "TablePrefillArena::fits")?;
        Ok(self.bank_bytes >= min_bank)
    }

    pub(super) fn covers(
        &self,
        max_experts: usize,
        max_single_expert_bytes: usize,
    ) -> Result<bool, CudaError> {
        Ok(self.desc_cap_experts >= max_experts && self.bank_fits(max_single_expert_bytes)?)
    }

    /// Ensures this arena can hold `max_experts` descriptors and at least one
    /// expert of `max_single_expert_bytes` per bank, reusing existing buffers
    /// whenever capacity already suffices.
    pub fn ensure_capacity(
        &mut self,
        cuda: &Cuda,
        max_experts: usize,
        max_single_expert_bytes: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "TablePrefillArena::ensure_capacity";
        let min_bank_bytes = min_arena_bank_bytes(max_single_expert_bytes, OP)?;
        if self.desc_cap_experts >= max_experts && self.bank_bytes >= min_bank_bytes {
            return Ok(());
        }
        if self.desc_upload_pending {
            self.desc_upload_done.synchronize()?;
            self.desc_upload_pending = false;
        }
        let target_experts = self.desc_cap_experts.max(max_experts);
        if self.bank_bytes >= min_bank_bytes {
            let desc_bytes = desc_buffer_bytes(target_experts, OP)?;
            self.desc_dev = cuda.alloc_u8(desc_bytes)?;
            self.desc_host = PinnedByteBuffer::alloc(desc_bytes)?;
            self.desc_cap_experts = target_experts;
            return Ok(());
        }
        *self = Self::new(cuda, target_experts, max_single_expert_bytes)?;
        Ok(())
    }

    /// Builds borrowed device pointer views into `self.banks[bank]` and
    /// `self.desc_dev` for launching grouped level-table kernels.
    pub(super) fn bank_ptrs(
        &self,
        bank: usize,
        plan: &ArenaLayerPlan,
        op: &'static str,
    ) -> Result<TableLayoutPtrs, CudaError> {
        if bank >= 2 {
            return Err(CudaError::invalid(op, format!("invalid arena bank {bank}")));
        }
        if plan.bank_layout.used_bytes() > self.bank_bytes {
            return Err(CudaError::invalid(op, "layer layout exceeds arena bank"));
        }
        if plan.experts > self.desc_cap_experts {
            return Err(CudaError::invalid(
                op,
                "layer experts exceed arena descriptor capacity",
            ));
        }
        let bank_base = self.banks[bank].u8_const(op)?;
        let desc_base = self.desc_dev.u8_const(op)?;
        let desc_len = self.desc_dev.byte_len();
        match (&plan.bank_layout, &plan.kind) {
            (ArenaBankLayout::Stacked(bl), ArenaLayerKind::Stacked { gu, dn, layout }) => {
                if plan.desc_role_stride.saturating_mul(2) > desc_len {
                    return Err(CudaError::invalid(op, "descriptor table out of bounds"));
                }
                // SAFETY: all offsets are 64-byte aligned and checked inside
                // `self.banks[bank]` (`>= 256B` aligned) and `self.desc_dev`.
                unsafe {
                    Ok(TableLayoutPtrs::Stacked {
                        gate_up: TableMatrixPtrs {
                            q: bank_base.add(bl.gu_q_off),
                            scales: bank_base.add(bl.gu_s_off).cast::<u16>(),
                            desc: desc_base.cast::<ffi::QuantTableExpertDesc>(),
                            format_hint: gu.format.code(),
                            wants_rht64: gu.format.wants_rht64(),
                        },
                        down: TableMatrixPtrs {
                            q: bank_base.add(bl.dn_q_off),
                            scales: bank_base.add(bl.dn_s_off).cast::<u16>(),
                            desc: desc_base
                                .add(plan.desc_role_stride)
                                .cast::<ffi::QuantTableExpertDesc>(),
                            format_hint: dn.format.code(),
                            wants_rht64: dn.format.wants_rht64(),
                        },
                        layout: *layout,
                    })
                }
            }
            (ArenaBankLayout::Separate(bl), ArenaLayerKind::Separate { gate, up, down }) => {
                if plan.desc_role_stride.saturating_mul(3) > desc_len {
                    return Err(CudaError::invalid(op, "descriptor table out of bounds"));
                }
                // SAFETY: all offsets are 64-byte aligned and checked inside
                // `self.banks[bank]` (`>= 256B` aligned) and `self.desc_dev`.
                unsafe {
                    Ok(TableLayoutPtrs::Separate {
                        gate: TableMatrixPtrs {
                            q: bank_base.add(bl.gate_q_off),
                            scales: bank_base.add(bl.gate_s_off).cast::<u16>(),
                            desc: desc_base.cast::<ffi::QuantTableExpertDesc>(),
                            format_hint: gate.uniform_format.map_or(-1, TableFormat::code),
                            wants_rht64: gate.wants_rht64,
                        },
                        up: TableMatrixPtrs {
                            q: bank_base.add(bl.up_q_off),
                            scales: bank_base.add(bl.up_s_off).cast::<u16>(),
                            desc: desc_base
                                .add(plan.desc_role_stride)
                                .cast::<ffi::QuantTableExpertDesc>(),
                            format_hint: up.uniform_format.map_or(-1, TableFormat::code),
                            wants_rht64: up.wants_rht64,
                        },
                        down: TableMatrixPtrs {
                            q: bank_base.add(bl.dn_q_off),
                            scales: bank_base.add(bl.dn_s_off).cast::<u16>(),
                            desc: desc_base
                                .add(2 * plan.desc_role_stride)
                                .cast::<ffi::QuantTableExpertDesc>(),
                            format_hint: down.uniform_format.map_or(-1, TableFormat::code),
                            wants_rht64: down.wants_rht64,
                        },
                    })
                }
            }
            _ => Err(CudaError::invalid(op, "mismatched arena layout and kind")),
        }
    }

    /// Writes the immutable per-layer descriptor table for `expert_slots[0..experts]`
    /// into pinned host staging and queues one asynchronous H2D upload on
    /// `cuda.stream`.
    pub(super) fn upload_layer_descs(
        &mut self,
        cuda: &Cuda,
        plan: &ArenaLayerPlan,
        expert_slots: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TablePrefillArena::upload_layer_descs";
        if expert_slots.len() != plan.experts || plan.experts > self.desc_cap_experts {
            return Err(CudaError::invalid(OP, "expert slot table size mismatch"));
        }
        for &slot in expert_slots {
            if slot >= plan.bank_cap {
                return Err(CudaError::invalid(
                    OP,
                    format!("expert slot {slot} exceeds bank_cap {}", plan.bank_cap),
                ));
            }
        }
        if self.desc_upload_pending {
            self.desc_upload_done.synchronize()?;
            self.desc_upload_pending = false;
        }
        let stride = plan.desc_role_stride;
        let active_bytes = plan.experts * DESC_SIZE;
        let total_upload = match &plan.kind {
            ArenaLayerKind::Stacked { gu, dn, .. } => {
                let dst = self.desc_host.as_mut_slice();
                for (e, &slot) in expert_slots.iter().enumerate() {
                    let off = e * DESC_SIZE;
                    write_desc_le(&mut dst[off..off + DESC_SIZE], pool_expert_desc(gu, slot));
                }
                for (e, &slot) in expert_slots.iter().enumerate() {
                    let off = stride + e * DESC_SIZE;
                    write_desc_le(&mut dst[off..off + DESC_SIZE], pool_expert_desc(dn, slot));
                }
                stride + active_bytes
            }
            ArenaLayerKind::Separate { gate, up, down } => {
                let dst = self.desc_host.as_mut_slice();
                for (role, geo) in [gate, up, down].into_iter().enumerate() {
                    let base = role * stride;
                    for (e, &slot) in expert_slots.iter().enumerate() {
                        let off = base + e * DESC_SIZE;
                        write_desc_le(
                            &mut dst[off..off + DESC_SIZE],
                            separate_pool_desc(geo, e, slot),
                        );
                    }
                }
                2 * stride + active_bytes
            }
        };
        upload_pinned_bytes_on_compute(cuda, &self.desc_dev, &self.desc_host, total_upload, OP)?;
        self.desc_upload_done.record(cuda.stream)?;
        self.desc_upload_pending = true;
        Ok(())
    }

    /// Streams `ids` into bank-relative slots `0..ids.len()` inside
    /// `self.banks[bank]` on `transfer.stream`, waiting for prior compute on
    /// `bank` and recording `h2d_done[bank]`.
    pub(super) fn upload_chunk_to_bank(
        &self,
        transfer: &mut StreamTransfer,
        bank: usize,
        source: &ArenaSource<'_>,
        plan: &ArenaLayerPlan,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TablePrefillArena::upload_chunk_to_bank";
        if ids.is_empty() {
            return Ok(());
        }
        if bank >= 2 || ids.len() > plan.bank_cap {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "chunk of {} experts cannot target bank {bank} (cap {})",
                    ids.len(),
                    plan.bank_cap
                ),
            ));
        }
        match (source, &plan.bank_layout, &plan.kind) {
            (
                ArenaSource::Stacked {
                    pinned: Some(pinned),
                    ..
                },
                ArenaBankLayout::Stacked(bl),
                ArenaLayerKind::Stacked { gu, dn, .. },
            ) => self.upload_stacked_pinned_to_bank(transfer, bank, pinned, bl, gu, dn, plan, ids),
            (
                ArenaSource::Stacked {
                    gate_up,
                    down,
                    pinned: None,
                    ..
                },
                ArenaBankLayout::Stacked(bl),
                ArenaLayerKind::Stacked { gu, dn, .. },
            ) => self.upload_stacked_staged_to_bank(transfer, bank, gate_up, down, bl, gu, dn, ids),
            (
                ArenaSource::Separate {
                    gates, ups, downs, ..
                },
                ArenaBankLayout::Separate(bl),
                ArenaLayerKind::Separate { gate, up, down },
            ) => self.upload_separate_staged_to_bank(
                transfer, bank, gates, ups, downs, bl, gate, up, down, ids,
            ),
            _ => Err(CudaError::invalid(
                OP,
                "mismatched arena source and layer plan",
            )),
        }
    }

    fn upload_stacked_pinned_to_bank(
        &self,
        transfer: &mut StreamTransfer,
        bank: usize,
        pinned: &PinnedStackedExperts,
        bl: &StackedBankLayout,
        gu_geo: &StackedPoolGeometry,
        dn_geo: &StackedPoolGeometry,
        plan: &ArenaLayerPlan,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TablePrefillArena::upload_stacked_pinned";
        let layout = pinned.layout();
        let gu_scale_bytes = gu_geo
            .expert_scale_elems
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "gate_up scale size overflows"))?;
        let dn_scale_bytes = dn_geo
            .expert_scale_elems
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "down scale size overflows"))?;
        if layout.experts != plan.experts
            || layout.gu_expert_q_bytes != gu_geo.expert_q_bytes
            || layout.gu_expert_scale_bytes != gu_scale_bytes
            || layout.dn_expert_q_bytes != dn_geo.expert_q_bytes
            || layout.dn_expert_scale_bytes != dn_scale_bytes
        {
            return Err(CudaError::invalid(OP, "pinned stacked layout mismatch"));
        }
        let pairs: Vec<(usize, usize)> = ids
            .iter()
            .enumerate()
            .map(|(slot, &eid)| (eid, slot))
            .collect();
        let runs = contiguous_runs(&pairs);
        transfer.wait_compute_on_h2d(bank)?;
        let bank_buf = &self.banks[bank];
        let pinned_ptr = pinned.as_ptr();
        let enqueue = (|| -> Result<(), CudaError> {
            for &(e0, s0, count) in &runs {
                let (gu_q_src, gu_q_len) = layout.gu_q_span(e0, count)?;
                let (gu_s_src, gu_s_len) = layout.gu_s_span(e0, count)?;
                let (dn_q_src, dn_q_len) = layout.dn_q_span(e0, count)?;
                let (dn_s_src, dn_s_len) = layout.dn_s_span(e0, count)?;
                let ops = [
                    (bl.gu_q_off + s0 * gu_geo.expert_q_bytes, gu_q_src, gu_q_len),
                    (bl.gu_s_off + s0 * gu_scale_bytes, gu_s_src, gu_s_len),
                    (bl.dn_q_off + s0 * dn_geo.expert_q_bytes, dn_q_src, dn_q_len),
                    (bl.dn_s_off + s0 * dn_scale_bytes, dn_s_src, dn_s_len),
                ];
                for (dst_off, src_off, len) in ops {
                    // SAFETY: `*_span` validated `src_off + len <= layout.total_bytes`,
                    // and `pinned` outlives `transfer`'s H2D work.
                    let src = unsafe { pinned_ptr.add(src_off) };
                    transfer.stream.upload_u8_at(bank_buf, dst_off, src, len)?;
                }
            }
            Ok(())
        })();
        if enqueue.is_err() {
            let _ = transfer.record_h2d_done(bank);
            return enqueue;
        }
        transfer.record_h2d_done(bank)
    }

    fn upload_stacked_staged_to_bank(
        &self,
        transfer: &mut StreamTransfer,
        bank: usize,
        gate_up: &Mat,
        down: &Mat,
        bl: &StackedBankLayout,
        gu_geo: &StackedPoolGeometry,
        dn_geo: &StackedPoolGeometry,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        upload_stacked_pair_staged(
            transfer,
            bank,
            &self.banks[bank],
            gate_up,
            down,
            bl,
            gu_geo,
            dn_geo,
            ids,
            "TablePrefillArena::upload_stacked_staged",
        )
    }

    fn upload_separate_staged_to_bank(
        &self,
        transfer: &mut StreamTransfer,
        bank: usize,
        gates: &[&Mat],
        ups: &[&Mat],
        downs: &[&Mat],
        bl: &SeparateBankLayout,
        gate_geo: &SeparatePoolGeometry,
        up_geo: &SeparatePoolGeometry,
        dn_geo: &SeparatePoolGeometry,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TablePrefillArena::upload_separate_staged";
        let count = ids.len();
        let role_geos = [gate_geo, up_geo, dn_geo];
        let role_mats = [gates, ups, downs];
        let mut slab_lens = [0usize; 6];
        for (r, geo) in role_geos.iter().enumerate() {
            let s_bytes = geo
                .slot_scale_elems
                .checked_mul(2)
                .ok_or_else(|| CudaError::invalid(OP, "separate scale size overflows"))?;
            slab_lens[2 * r] = count * geo.slot_q_bytes;
            slab_lens[2 * r + 1] = count * s_bytes;
        }
        let (slab_offs, total_bytes) = prefix_slab_offsets(slab_lens, OP)?;
        {
            let stage = ensure_transfer_stage(transfer, bank, total_bytes)?;
            for (r, (geo, mats)) in role_geos.into_iter().zip(role_mats).enumerate() {
                let q_stride = geo.slot_q_bytes;
                let s_stride = geo.slot_scale_elems * 2;
                let q_base = slab_offs[2 * r];
                let s_base = slab_offs[2 * r + 1];
                for (slot, &eid) in ids.iter().enumerate() {
                    let mat = mats
                        .get(eid)
                        .ok_or_else(|| CudaError::invalid(OP, "expert id outside separate list"))?;
                    let reg = table_mat_regions(mat)?;
                    if reg.data.len() > q_stride || reg.scales.len() > s_stride {
                        return Err(CudaError::invalid(
                            OP,
                            "separate expert exceeds arena slot capacity",
                        ));
                    }
                    let q_dst = q_base + slot * q_stride;
                    stage[q_dst..q_dst + reg.data.len()].copy_from_slice(reg.data);
                    let s_dst = s_base + slot * s_stride;
                    stage[s_dst..s_dst + reg.scales.len()].copy_from_slice(reg.scales);
                }
            }
        }
        let slabs = [
            (bl.gate_q_off, slab_offs[0], slab_lens[0]),
            (bl.gate_s_off, slab_offs[1], slab_lens[1]),
            (bl.up_q_off, slab_offs[2], slab_lens[2]),
            (bl.up_s_off, slab_offs[3], slab_lens[3]),
            (bl.dn_q_off, slab_offs[4], slab_lens[4]),
            (bl.dn_s_off, slab_offs[5], slab_lens[5]),
        ];
        upload_stage_slabs(transfer, bank, &self.banks[bank], &slabs)
    }
}

/// 1-or-2 bank staging arena for streaming stacked level-table Latent Shortcut
/// MoE experts (`w1`, `w2`) during prefill, capped at
/// [`DEFAULT_LATENT_BANK_BYTES`] (16 MiB) per bank with OOM-safe fallback to
/// one bank.
struct TableLatentArena {
    banks: Vec<DeviceBuffer>,
    bank_bytes: usize,
    desc_dev: DeviceBuffer,
    desc_host: PinnedByteBuffer,
    desc_cap_experts: usize,
    desc_upload_done: AsyncEvent,
    desc_upload_pending: bool,
}

impl Drop for TableLatentArena {
    fn drop(&mut self) {
        if self.desc_upload_pending {
            let _ = self.desc_upload_done.synchronize();
            self.desc_upload_pending = false;
        }
    }
}

impl TableLatentArena {
    fn new(
        cuda: &Cuda,
        max_experts: usize,
        max_single_expert_bytes: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TableLatentArena::new";
        let min_bank_bytes = min_arena_bank_bytes(max_single_expert_bytes, OP)?;
        let half_experts = max_experts.div_ceil(2).max(1);
        let half_layer_bytes = align64(
            half_experts
                .checked_mul(max_single_expert_bytes)
                .and_then(|v| v.checked_add(MAX_REGION_ALIGN_PAD))
                .ok_or_else(|| CudaError::invalid(OP, "target latent bank size overflows"))?,
        )?;
        let target_bank_bytes = DEFAULT_LATENT_BANK_BYTES
            .min(half_layer_bytes)
            .max(min_bank_bytes);
        let desc_bytes = desc_role_stride(max_experts, OP)?
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "latent descriptor buffer overflows"))?;
        let desc_dev = cuda.alloc_u8(desc_bytes)?;
        let desc_host = PinnedByteBuffer::alloc(desc_bytes)?;
        let desc_upload_done = AsyncEvent::new()?;

        let mut bank_bytes = target_bank_bytes;
        let banks = loop {
            let pair = (|| -> Result<Vec<DeviceBuffer>, CudaError> {
                Ok(vec![cuda.alloc_u8(bank_bytes)?, cuda.alloc_u8(bank_bytes)?])
            })();
            match pair {
                Ok(pair) => break pair,
                Err(_) if bank_bytes > min_bank_bytes => {
                    bank_bytes = align64(bank_bytes / 2)?.max(min_bank_bytes);
                }
                Err(_) => {
                    // OOM fallback: single staging bank instead of two-bank ping-pong.
                    bank_bytes = min_bank_bytes;
                    break vec![cuda.alloc_u8(bank_bytes)?];
                }
            }
        };

        Ok(Self {
            banks,
            bank_bytes,
            desc_dev,
            desc_host,
            desc_cap_experts: max_experts,
            desc_upload_done,
            desc_upload_pending: false,
        })
    }

    fn num_banks(&self) -> usize {
        self.banks.len()
    }

    fn ensure_capacity(
        &mut self,
        cuda: &Cuda,
        max_experts: usize,
        max_single_expert_bytes: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "TableLatentArena::ensure_capacity";
        let min_bank_bytes = min_arena_bank_bytes(max_single_expert_bytes, OP)?;
        if self.desc_cap_experts >= max_experts && self.bank_bytes >= min_bank_bytes {
            return Ok(());
        }
        if self.desc_upload_pending {
            self.desc_upload_done.synchronize()?;
            self.desc_upload_pending = false;
        }
        let target_experts = self.desc_cap_experts.max(max_experts);
        if self.bank_bytes >= min_bank_bytes {
            let desc_bytes = desc_role_stride(target_experts, OP)?
                .checked_mul(2)
                .ok_or_else(|| CudaError::invalid(OP, "latent descriptor buffer overflows"))?;
            self.desc_dev = cuda.alloc_u8(desc_bytes)?;
            self.desc_host = PinnedByteBuffer::alloc(desc_bytes)?;
            self.desc_cap_experts = target_experts;
            return Ok(());
        }
        *self = Self::new(cuda, target_experts, max_single_expert_bytes)?;
        Ok(())
    }

    fn pair_ptrs(
        &self,
        bank: usize,
        bl: &StackedBankLayout,
        w1_geo: &StackedPoolGeometry,
        w2_geo: &StackedPoolGeometry,
        desc_stride: usize,
        op: &'static str,
    ) -> Result<(TableMatrixPtrs, TableMatrixPtrs), CudaError> {
        let bank_buf = self
            .banks
            .get(bank)
            .ok_or_else(|| CudaError::invalid(op, format!("invalid latent bank {bank}")))?;
        let bank_base = bank_buf.u8_const(op)?;
        let desc_base = self.desc_dev.u8_const(op)?;
        // SAFETY: offsets are 64-byte aligned and validated against `bank_bytes`
        // and `desc_dev`.
        unsafe {
            Ok((
                TableMatrixPtrs {
                    q: bank_base.add(bl.gu_q_off),
                    scales: bank_base.add(bl.gu_s_off).cast::<u16>(),
                    desc: desc_base.cast::<ffi::QuantTableExpertDesc>(),
                    format_hint: w1_geo.format.code(),
                    wants_rht64: w1_geo.format.wants_rht64(),
                },
                TableMatrixPtrs {
                    q: bank_base.add(bl.dn_q_off),
                    scales: bank_base.add(bl.dn_s_off).cast::<u16>(),
                    desc: desc_base
                        .add(desc_stride)
                        .cast::<ffi::QuantTableExpertDesc>(),
                    format_hint: w2_geo.format.code(),
                    wants_rht64: w2_geo.format.wants_rht64(),
                },
            ))
        }
    }

    fn upload_descs(
        &mut self,
        cuda: &Cuda,
        w1_geo: &StackedPoolGeometry,
        w2_geo: &StackedPoolGeometry,
        desc_stride: usize,
        expert_slots: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableLatentArena::upload_descs";
        if self.desc_upload_pending {
            self.desc_upload_done.synchronize()?;
            self.desc_upload_pending = false;
        }
        let dst = self.desc_host.as_mut_slice();
        for (e, &slot) in expert_slots.iter().enumerate() {
            let off = e * DESC_SIZE;
            write_desc_le(
                &mut dst[off..off + DESC_SIZE],
                pool_expert_desc(w1_geo, slot),
            );
            let off2 = desc_stride + e * DESC_SIZE;
            write_desc_le(
                &mut dst[off2..off2 + DESC_SIZE],
                pool_expert_desc(w2_geo, slot),
            );
        }
        let total = desc_stride + expert_slots.len() * DESC_SIZE;
        upload_pinned_bytes_on_compute(cuda, &self.desc_dev, &self.desc_host, total, OP)?;
        self.desc_upload_done.record(cuda.stream)?;
        self.desc_upload_pending = true;
        Ok(())
    }
}

/// Reusable lazy device scratch and 1-or-2 bank staging arena for
/// [`routed_table_latent_batch_streamed`].
#[derive(Default)]
pub struct TableLatentStreamScratch {
    // Declared before `arena` so pending H2D DMA drains before banks are freed.
    transfer: Option<StreamTransfer>,
    arena: Option<TableLatentArena>,
    indices: Option<DeviceBuffer>,
    weights: Option<DeviceBuffer>,
    plan: Option<DeviceBuffer>,
    x_xq: Option<DeviceBuffer>,
    x_xs: Option<DeviceBuffer>,
    w1_out: Option<DeviceBuffer>,
    act_xq: Option<DeviceBuffer>,
    act_xs: Option<DeviceBuffer>,
    expert_out: Option<DeviceBuffer>,
    host: HostGroupScratch,
}

fn ensure_buf(
    slot: &mut Option<DeviceBuffer>,
    len: usize,
    alloc: impl FnOnce(usize) -> Result<DeviceBuffer, CudaError>,
) -> Result<&mut DeviceBuffer, CudaError> {
    if slot.as_ref().is_none_or(|b| b.len() < len) {
        *slot = None;
        *slot = Some(alloc(len)?);
    }
    Ok(slot.as_mut().expect("latent buffer allocated"))
}

struct LatentWave {
    bank: usize,
    ids: Vec<usize>,
    tile_off: usize,
    tiles: usize,
    row_off: usize,
    rows: usize,
}

/// Partitions tiled active experts into waves of at most `bank_cap` distinct
/// experts, rebasing `tile_offset` within each wave so `w1_out` and `act_xq`
/// are indexed from `0..wave.rows`.
fn pack_latent_waves(
    host: &mut HostGroupScratch,
    num_tiles: usize,
    experts: usize,
    bank_cap: usize,
    num_banks: usize,
    op: &'static str,
) -> Result<(Vec<LatentWave>, Vec<usize>, usize), CudaError> {
    let mut waves: Vec<LatentWave> = Vec::new();
    let mut expert_slots = vec![0usize; experts];
    let mut cur_ids: Vec<usize> = Vec::with_capacity(bank_cap);
    let mut cur_tile_off = 0usize;
    let mut cur_tiles = 0usize;
    let mut cur_row_off = 0usize;
    let mut cur_rows = 0usize;
    let mut max_wave_rows = 0usize;
    let mut t = 0usize;

    let mut flush = |waves: &mut Vec<LatentWave>,
                     cur_ids: &mut Vec<usize>,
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
            .map_err(|_| CudaError::invalid(op, "latent wave row offset overflows i32"))?;
        for slot in &mut plan_vec[num_tiles + cur_tile_off..num_tiles + cur_tile_off + cur_tiles] {
            *slot -= row_off_i32;
        }
        max_wave_rows = max_wave_rows.max(cur_rows);
        let bank = waves.len() % num_banks.max(1);
        waves.push(LatentWave {
            bank,
            ids: std::mem::take(cur_ids),
            tile_off: cur_tile_off,
            tiles: cur_tiles,
            row_off: cur_row_off,
            rows: cur_rows,
        });
        Ok(())
    };

    while t < num_tiles {
        let eid = usize::try_from(host.plan[t])
            .map_err(|_| CudaError::invalid(op, "negative expert id in latent plan"))?;
        let t_end = {
            let mut e = t + 1;
            while e < num_tiles && host.plan[e] as usize == eid {
                e += 1;
            }
            e
        };
        let e_rows: usize = host.plan[2 * num_tiles + t..2 * num_tiles + t_end]
            .iter()
            .map(|&len| len.max(0) as usize)
            .sum();
        if !cur_ids.is_empty() && cur_ids.len() >= bank_cap {
            flush(
                &mut waves,
                &mut cur_ids,
                cur_tile_off,
                cur_tiles,
                cur_row_off,
                cur_rows,
                &mut host.plan,
            )?;
            cur_tile_off = t;
            cur_tiles = 0;
            cur_row_off += cur_rows;
            cur_rows = 0;
        }
        expert_slots[eid] = cur_ids.len();
        cur_ids.push(eid);
        cur_tiles += t_end - t;
        cur_rows += e_rows;
        t = t_end;
    }
    flush(
        &mut waves,
        &mut cur_ids,
        cur_tile_off,
        cur_tiles,
        cur_row_off,
        cur_rows,
        &mut host.plan,
    )?;
    Ok((waves, expert_slots, max_wave_rows))
}

/// Launches a single-matrix grouped level-table projection (`q_up = null`).
#[allow(clippy::too_many_arguments)]
fn launch_table_grouped_single(
    cuda: &Cuda,
    op: &'static str,
    mat: TableMatrixPtrs,
    ptrs: &PlanPtrs,
    in_indices: *const i32,
    out_indices: *const i32,
    xq: *const i8,
    xs: *const f32,
    y: *mut f32,
    rows_c: i32,
    num_tiles_c: i32,
    experts_c: i32,
    cols_c: i32,
    bpr_c: i32,
    use_mma: bool,
) -> Result<(), CudaError> {
    // SAFETY: `mat` covers `[experts, rows, cols]`, `ptrs` holds validated wave
    // tiles, and `xq`/`xs`/`y` are sized for the active rows on a live stream.
    check(
        unsafe {
            if use_mma {
                ffi::mantleCudaMoeTableGroupedMma(
                    mat.q,
                    mat.scales,
                    mat.desc,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    in_indices,
                    out_indices,
                    xq,
                    xs,
                    y,
                    rows_c,
                    num_tiles_c,
                    experts_c,
                    cols_c,
                    bpr_c,
                    mat.format_hint,
                    cuda.stream,
                )
            } else {
                ffi::mantleCudaMoeTableGroupedDp4a(
                    mat.q,
                    mat.scales,
                    mat.desc,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    in_indices,
                    out_indices,
                    xq,
                    xs,
                    y,
                    rows_c,
                    num_tiles_c,
                    experts_c,
                    cols_c,
                    bpr_c,
                    cuda.stream,
                )
            }
        },
        op,
    )
}

/// Streams a batch of `n` tokens through a stacked level-table Latent Shortcut
/// MoE layer (`w1 -> clamped_relu2 -> w2 -> weighted_reduce_batch`) using a
/// 1-or-2 bank staging arena capped at [`DEFAULT_LATENT_BANK_BYTES`] per bank.
///
/// Applies RHT-64 activation rotation independently for `w1` and `w2` whenever
/// `TableFormat::wants_rht64()` is true (e.g. `tc2-64`, `tc3-64`).
#[allow(clippy::too_many_arguments)]
pub fn routed_table_latent_batch_streamed(
    cuda: &Cuda,
    w1: &Mat,
    w2: &Mat,
    experts: usize,
    expert_hidden: usize,
    latent: usize,
    top_k: usize,
    n: usize,
    host_indices: &[i32],
    host_weights: &[f32],
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    clamp_scale: f32,
    scratch: &mut TableLatentStreamScratch,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_latent_batch_streamed";
    let slots = n
        .checked_mul(top_k)
        .ok_or_else(|| CudaError::invalid(OP, "slot count overflows"))?;
    if n == 0 || experts == 0 || expert_hidden == 0 || latent == 0 || top_k == 0 {
        return Ok(());
    }
    if host_indices.len() < slots || host_weights.len() < slots {
        return Err(CudaError::invalid(OP, "routing slice shorter than n*top_k"));
    }
    x.require_len(n * latent, OP)?;
    out.require_len(n * latent, OP)?;

    let w1_geo = stacked_pool_geometry(w1, experts, expert_hidden)?;
    let w2_geo = stacked_pool_geometry(w2, experts, latent)?;
    if w1_geo.cols != latent || w2_geo.cols != expert_hidden {
        return Err(CudaError::invalid(
            OP,
            "stacked latent matrix shape mismatch",
        ));
    }
    let w1_s_bytes = w1_geo
        .expert_scale_elems
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(OP, "w1 scale size overflows"))?;
    let w2_s_bytes = w2_geo
        .expert_scale_elems
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(OP, "w2 scale size overflows"))?;
    let per_expert = [
        w1_geo.expert_q_bytes,
        w1_s_bytes,
        w2_geo.expert_q_bytes,
        w2_s_bytes,
    ];
    let single_expert_bytes = per_expert
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or_else(|| CudaError::invalid(OP, "single latent expert size overflows"))?;

    if let Some(arena) = scratch.arena.as_mut() {
        arena.ensure_capacity(cuda, experts, single_expert_bytes)?;
    } else {
        scratch.arena = Some(TableLatentArena::new(cuda, experts, single_expert_bytes)?);
    }
    let arena = scratch.arena.as_mut().expect("latent arena allocated");
    let (bank_cap, bl) = ArenaBankLayout::plan_stacked(experts, per_expert, arena.bank_bytes)?;
    let desc_stride = desc_role_stride(experts, OP)?;

    let use_mma = crate::quant_batch_mma_supported(cuda)
        && latent.is_multiple_of(32)
        && expert_hidden.is_multiple_of(32)
        && n.saturating_mul(top_k) >= experts.saturating_mul(4);
    let tile_m = if use_mma {
        TABLE_MMA_TILE_M
    } else {
        MOE_BATCH_TILE_M
    };

    scratch.host.indices.clear();
    scratch
        .host
        .indices
        .extend_from_slice(&host_indices[..slots]);
    let grouped = build_expert_groups_tiled(&mut scratch.host, n, top_k, experts, tile_m);
    let indices_buf = ensure_buf(&mut scratch.indices, slots, |len| cuda.alloc_i32(len))?;
    let weights_buf = ensure_buf(&mut scratch.weights, slots, |len| cuda.alloc_f32(len))?;
    indices_buf.upload_i32_prefix(cuda, &host_indices[..slots])?;
    weights_buf.upload_f32_at(cuda, 0, &host_weights[..slots])?;
    let expert_out_buf = ensure_buf(&mut scratch.expert_out, slots * latent, |len| {
        cuda.alloc_f32(len)
    })?;

    if grouped.num_tiles == 0 {
        return weighted_reduce_batch(
            cuda,
            out,
            expert_out_buf,
            Some(indices_buf),
            weights_buf,
            n,
            top_k,
            experts,
            latent,
            false,
        );
    }

    let (waves, expert_slots, max_wave_rows) = pack_latent_waves(
        &mut scratch.host,
        grouped.num_tiles,
        experts,
        bank_cap,
        arena.num_banks(),
        OP,
    )?;

    let plan_buf = ensure_buf(&mut scratch.plan, scratch.host.plan.len(), |len| {
        cuda.alloc_i32(len)
    })?;
    let x_bpr = latent.div_ceil(32);
    let act_bpr = expert_hidden.div_ceil(32);
    let x_xq_buf = ensure_buf(&mut scratch.x_xq, n * x_bpr * 32, |len| cuda.alloc_i8(len))?;
    let x_xs_buf = ensure_buf(&mut scratch.x_xs, n * x_bpr, |len| cuda.alloc_f32(len))?;
    let w1_out_buf = ensure_buf(&mut scratch.w1_out, max_wave_rows * expert_hidden, |len| {
        cuda.alloc_f32(len)
    })?;
    let act_xq_buf = ensure_buf(&mut scratch.act_xq, max_wave_rows * act_bpr * 32, |len| {
        cuda.alloc_i8(len)
    })?;
    let act_xs_buf = ensure_buf(&mut scratch.act_xs, max_wave_rows * act_bpr, |len| {
        cuda.alloc_f32(len)
    })?;

    arena.upload_descs(cuda, &w1_geo, &w2_geo, desc_stride, &expert_slots)?;
    plan_buf.upload_i32_prefix(cuda, &scratch.host.plan)?;

    if scratch.transfer.is_none() {
        scratch.transfer = Some(StreamTransfer::new()?);
    }
    let transfer = scratch.transfer.as_mut().expect("latent transfer ready");

    // Prime wave 0 DMA into bank 0 to overlap with input quantization.
    upload_stacked_pair_staged(
        transfer,
        waves[0].bank,
        &arena.banks[waves[0].bank],
        w1,
        w2,
        &bl,
        &w1_geo,
        &w2_geo,
        &waves[0].ids,
        OP,
    )?;
    quantize_x_batch(
        cuda,
        w1_geo.format.wants_rht64(),
        x_xq_buf,
        x_xs_buf,
        x,
        n,
        latent,
        x_bpr,
    )?;

    let experts_c = dim(OP, "experts", experts)?;
    let latent_c = dim(OP, "latent", latent)?;
    let eh_c = dim(OP, "expert_hidden", expert_hidden)?;
    let x_bpr_c = dim(OP, "x_bpr", x_bpr)?;
    let act_bpr_c = dim(OP, "act_bpr", act_bpr)?;
    let x_xq_ptr = x_xq_buf.i8_const(OP)?;
    let x_xs_ptr = x_xs_buf.f32_const(OP)?;
    let expert_out_ptr = expert_out_buf.f32_ptr(OP)?;
    let w2_rht64 = w2_geo.format.wants_rht64();

    for (idx, wave) in waves.iter().enumerate() {
        transfer.wait_h2d_on_compute(wave.bank, cuda.stream)?;
        let (w1_ptrs, w2_ptrs) =
            arena.pair_ptrs(wave.bank, &bl, &w1_geo, &w2_geo, desc_stride, OP)?;
        let ptrs = plan_ptrs(
            plan_buf,
            grouped,
            wave.tile_off,
            wave.tiles,
            wave.row_off,
            wave.rows,
            OP,
        )?;
        let ntiles_c = dim(OP, "num_tiles", wave.tiles)?;
        let w1_out_ptr = w1_out_buf.f32_ptr(OP)?;
        launch_table_grouped_single(
            cuda,
            OP,
            w1_ptrs,
            &ptrs,
            ptrs.sorted_tokens,
            std::ptr::null(),
            x_xq_ptr,
            x_xs_ptr,
            w1_out_ptr,
            eh_c,
            ntiles_c,
            experts_c,
            latent_c,
            x_bpr_c,
            use_mma,
        )?;
        crate::mistral5::clamped_relu2_in_place(
            cuda,
            w1_out_buf,
            wave.rows * expert_hidden,
            clamp_scale,
        )?;
        quantize_x_batch(
            cuda,
            w2_rht64,
            act_xq_buf,
            act_xs_buf,
            w1_out_buf,
            wave.rows,
            expert_hidden,
            act_bpr,
        )?;
        launch_table_grouped_single(
            cuda,
            OP,
            w2_ptrs,
            &ptrs,
            std::ptr::null(),
            ptrs.sorted_slots,
            act_xq_buf.i8_const(OP)?,
            act_xs_buf.f32_const(OP)?,
            expert_out_ptr,
            latent_c,
            ntiles_c,
            experts_c,
            eh_c,
            act_bpr_c,
            use_mma,
        )?;
        transfer.record_compute_done(wave.bank, cuda.stream)?;
        if idx + 1 < waves.len() {
            let next = &waves[idx + 1];
            upload_stacked_pair_staged(
                transfer,
                next.bank,
                &arena.banks[next.bank],
                w1,
                w2,
                &bl,
                &w1_geo,
                &w2_geo,
                &next.ids,
                OP,
            )?;
        }
    }

    weighted_reduce_batch(
        cuda,
        out,
        expert_out_buf,
        Some(indices_buf),
        weights_buf,
        n,
        top_k,
        experts,
        latent,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Blas;
    use crate::moe::{
        HostExpertSplit, RoutedActivation, SplitRates, TableRoutedBatchScratch,
        routed_table_ffn_batch_arena,
    };
    use mantle_engine::RouterScore;
    use mantle_engine::forward::{MoeScratch, moe_block};
    use mantle_engine::runtime::{
        LoadedVec, MoEActivation, MoEExpert, MoEExperts, MoELayer, StackedExperts, StackedMat,
        StackedRows, Weight,
    };
    use mcf::DType as ModelDType;

    fn synthetic_mat(rows: usize, cols: usize, seed: usize, group: u32, tc: bool) -> Mat {
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + 1) * (seed * 17 + 5)) % 97) as f32 * 0.03 - 1.4)
            .collect();
        let (dtype, payload) = if tc {
            mcf::encode_tc_tensor(&values, rows, cols, 3, group).expect("encode tc3")
        } else {
            mcf::encode_nq_tensor(&values, rows, cols, group).expect("encode nq4")
        };
        Mat::from_owned_raw(rows, cols, dtype, payload).expect("table mat")
    }

    fn cpu_moe_reference(
        experts: MoEExperts,
        hidden: usize,
        width: usize,
        router: &[f32],
        bias: &[f32],
        top_k: usize,
        xs: &[f32],
        n: usize,
    ) -> (MoELayer, Vec<f32>) {
        let num_experts = experts.len();
        let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(num_experts, hidden, ModelDType::F32, router_bytes)
                    .expect("cpu router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: bias.to_vec(),
            },
            shared: None,
            experts,
            activation: MoEActivation::Silu,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 1e-6,
        };
        let blocks = hidden.max(width).div_ceil(32).max(1);
        let mut quant_q16 = vec![0i16; blocks * 32];
        let mut quant_scales = vec![0.0f32; blocks];
        let mut logits = vec![0.0f32; num_experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut gate_up = vec![0.0f32; 2 * width];
        let mut act = vec![0.0f32; width];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; width];
        let mut gate = vec![0.0f32; width];
        let mut want = vec![0.0f32; n * hidden];
        for tok in 0..n {
            let mut scratch = MoeScratch {
                logits: &mut logits,
                indices: &mut indices,
                weights: &mut weights,
                out: &mut want[tok * hidden..(tok + 1) * hidden],
                gate_up: &mut gate_up,
                act: &mut act,
                expert_out: &mut expert_out,
                up: &mut up,
                gate: &mut gate,
            };
            moe_block(
                &block,
                hidden,
                &xs[tok * hidden..(tok + 1) * hidden],
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )
            .expect("cpu moe_block");
        }
        (block, want)
    }

    fn rel_err(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        let diff = got
            .iter()
            .zip(want)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        diff / scale
    }

    #[test]
    fn arena_bank_layout_alignment_and_bank_cap_math() {
        assert_eq!(DEFAULT_ARENA_BANK_BYTES, 32 << 20);
        assert_eq!(PREFILL_ARENA_TOTAL_BYTES, 64 << 20);

        // Inkling ~4.48 MiB/expert across 128 experts -> 7 experts per 32 MiB bank.
        let (cap, bl) = ArenaBankLayout::plan_stacked(
            128,
            [2_785_280, 348_160, 1_392_640, 174_080],
            DEFAULT_ARENA_BANK_BYTES,
        )
        .expect("inkling plan");
        assert_eq!(cap, 7);
        assert_eq!(bl.gu_q_off, 0);
        assert!(bl.gu_s_off.is_multiple_of(64));
        assert!(bl.dn_q_off.is_multiple_of(64));
        assert!(bl.dn_s_off.is_multiple_of(64));
        assert!(bl.gu_s_off >= bl.gu_q_off + bl.gu_q_len);
        assert!(bl.dn_q_off >= bl.gu_s_off + bl.gu_s_len);
        assert!(bl.dn_s_off >= bl.dn_q_off + bl.dn_q_len);
        assert!(bl.used_bytes <= DEFAULT_ARENA_BANK_BYTES);

        // Qwen4 1.77 MB/expert (hidden=2048, inter=512, nq4-32) -> 18 per 32 MiB bank.
        let (cap, bl) = ArenaBankLayout::plan_stacked(
            256,
            [1_048_576, 131_072, 524_288, 65_536],
            DEFAULT_ARENA_BANK_BYTES,
        )
        .expect("qwen4 plan");
        assert_eq!(cap, 18);
        assert!(bl.gu_s_off.is_multiple_of(64));
        assert!(bl.dn_q_off.is_multiple_of(64));
        assert!(bl.dn_s_off.is_multiple_of(64));
        assert!(bl.used_bytes <= DEFAULT_ARENA_BANK_BYTES);

        // Unaligned region sizes force bank_cap decrement when 64B padding crosses bank_bytes.
        let (cap, bl) = ArenaBankLayout::plan_stacked(16, [100, 14, 70, 10], 4 * 194)
            .expect("padded decrement plan");
        assert_eq!(cap, 3);
        assert!(bl.gu_s_off.is_multiple_of(64));
        assert!(bl.dn_q_off.is_multiple_of(64));
        assert!(bl.dn_s_off.is_multiple_of(64));
        assert!(bl.used_bytes <= 4 * 194);

        // Separate 6-region layout aligns all six sub-regions to 64 bytes.
        let (cap, sbl) = ArenaBankLayout::plan_separate(
            64,
            [524_288, 65_536, 524_288, 65_536, 524_288, 65_536],
            DEFAULT_ARENA_BANK_BYTES,
        )
        .expect("separate plan");
        assert_eq!(cap, 18);
        for off in [
            sbl.gate_q_off,
            sbl.gate_s_off,
            sbl.up_q_off,
            sbl.up_s_off,
            sbl.dn_q_off,
            sbl.dn_s_off,
        ] {
            assert!(off.is_multiple_of(64));
        }
        assert!(sbl.gate_s_off >= sbl.gate_q_off + sbl.gate_q_len);
        assert!(sbl.up_q_off >= sbl.gate_s_off + sbl.gate_s_len);
        assert!(sbl.up_s_off >= sbl.up_q_off + sbl.up_q_len);
        assert!(sbl.dn_q_off >= sbl.up_s_off + sbl.up_s_len);
        assert!(sbl.dn_s_off >= sbl.dn_q_off + sbl.dn_q_len);
        assert!(sbl.used_bytes <= DEFAULT_ARENA_BANK_BYTES);

        // Single expert exceeding 32 MiB clamps bank_cap to 1 with min_arena_bank_bytes.
        let huge = [20 << 20, 2 << 20, 12 << 20, 2 << 20];
        let huge_sum: usize = huge.iter().sum();
        assert!(huge_sum > DEFAULT_ARENA_BANK_BYTES);
        assert!(ArenaBankLayout::plan_stacked(8, huge, DEFAULT_ARENA_BANK_BYTES).is_err());
        let min_bank = min_arena_bank_bytes(huge_sum, "test").expect("min bank");
        let (cap, bl) = ArenaBankLayout::plan_stacked(8, huge, min_bank).expect("huge single");
        assert_eq!(cap, 1);
        assert!(bl.used_bytes <= min_bank);
    }

    #[test]
    fn routed_table_ffn_batch_arena_matches_cpu_reference() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        // 1. Stacked nq4-32 (unpinned, pinned, and with HostExpertSplit + accumulate)
        //    forcing bank_cap = 3 across multiple alternating ping-pong chunks + empty experts.
        let n = 24usize;
        let experts = 16usize;
        let top_k = 2usize;
        let hidden = 64usize;
        let width = 64usize;
        let router: Vec<f32> = (0..experts * hidden)
            .map(|i| ((i % 29) as f32 * 0.05 - 0.7).sin() * 0.3)
            .collect();
        let mut bias = vec![0.0f32; experts];
        for &dead in &[3usize, 7, 11, 14] {
            bias[dead] = -100.0;
        }
        let xs: Vec<f32> = (0..n * hidden)
            .map(|i| {
                let tok = i / hidden;
                let col = i % hidden;
                (((tok * 7 + col * 3 + 1) % 31) as f32 * 0.09 - 1.35).sin() * 0.75
            })
            .collect();
        let pre: Vec<f32> = (0..n * hidden)
            .map(|i| ((i % 19) as f32) * 0.02 - 0.15)
            .collect();

        let gate_up = synthetic_mat(experts * 2 * width, hidden, 11, 32, false);
        let down = synthetic_mat(experts * hidden, width, 23, 32, false);
        let cpu_experts = MoEExperts::Stacked(Box::new(StackedExperts {
            gate_up: StackedMat::Quant(gate_up.clone()),
            down: StackedMat::Quant(down.clone()),
            experts,
            intermediate: width,
            rows: StackedRows::Interleaved,
            gate_up_name: String::new(),
            down_name: String::new(),
        }));
        let (cpu_block, want) =
            cpu_moe_reference(cpu_experts, hidden, width, &router, &bias, top_k, &xs, n);

        let d_router = cuda.alloc_from(&router).expect("router");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let d_xs = cuda.alloc_from(&xs).expect("xs");

        let unpinned_src = ArenaSource::Stacked {
            gate_up: &gate_up,
            down: &down,
            experts,
            intermediate: width,
            hidden,
            layout: TableGateUpLayout::Interleaved,
            pinned: None,
        };
        let expert_bytes = unpinned_src.single_expert_bytes().expect("expert bytes");
        // Size each bank to fit exactly 3 experts so 12 active experts span 4 ping-pong chunks.
        let forced_bank = 3 * expert_bytes + MAX_REGION_ALIGN_PAD;
        let plan_check = ArenaLayerPlan::from_source(&unpinned_src, forced_bank).expect("plan");
        assert_eq!(plan_check.bank_cap, 3);

        let mut scratch = TableRoutedBatchScratch::default();
        scratch.set_arena_for_test(
            TablePrefillArena::with_bank_bytes(&cuda, experts, forced_bank).expect("arena"),
        );

        // Unpinned run.
        let mut d_out_unpinned = cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("out");
        let counts_unpinned = routed_table_ffn_batch_arena(
            &cuda,
            &blas,
            &d_xs,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &unpinned_src,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out_unpinned,
            n,
            false,
            None,
        )
        .expect("arena unpinned");
        assert_eq!(counts_unpinned.iter().sum::<u64>(), (n * top_k) as u64);
        for &dead in &[3usize, 7, 11, 14] {
            assert_eq!(counts_unpinned[dead], 0, "empty expert {dead} was routed");
        }
        let mut got_unpinned = vec![0.0f32; n * hidden];
        d_out_unpinned
            .download(&cuda, &mut got_unpinned)
            .expect("dl unpinned");
        let err_unpinned = rel_err(&got_unpinned, &want);
        assert!(
            err_unpinned < 5e-3,
            "stacked unpinned arena residual {err_unpinned:.2e}"
        );

        // Pinned run on the same arena must match unpinned bit-for-bit.
        if let Some(pinned) = PinnedStackedExperts::try_new(&gate_up, &down, experts, width, hidden)
        {
            let pinned_src = ArenaSource::Stacked {
                gate_up: &gate_up,
                down: &down,
                experts,
                intermediate: width,
                hidden,
                layout: TableGateUpLayout::Interleaved,
                pinned: Some(&pinned),
            };
            let mut d_out_pinned = cuda.alloc_from(&vec![-888.0f32; n * hidden]).expect("out");
            let counts_pinned = routed_table_ffn_batch_arena(
                &cuda,
                &blas,
                &d_xs,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &pinned_src,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut scratch,
                &mut d_out_pinned,
                n,
                false,
                None,
            )
            .expect("arena pinned");
            assert_eq!(counts_pinned, counts_unpinned);
            let mut got_pinned = vec![0.0f32; n * hidden];
            d_out_pinned
                .download(&cuda, &mut got_pinned)
                .expect("dl pinned");
            for (i, (&p, &u)) in got_pinned.iter().zip(&got_unpinned).enumerate() {
                assert_eq!(
                    p.to_bits(),
                    u.to_bits(),
                    "pinned vs unpinned bit mismatch at {i}"
                );
            }
        }

        // Stacked run with HostExpertSplit + accumulate=true.
        let slot_macs = 3 * hidden * width;
        let split_rates = SplitRates {
            stream_bytes_per_sec: expert_bytes as f64,
            host_expert_bytes_per_sec: f64::INFINITY,
            host_slot_macs_per_sec: slot_macs as f64 / 0.25,
            host_fixed_secs: 0.0,
        };
        let mut d_out_split = cuda.alloc_from(&pre).expect("pre");
        routed_table_ffn_batch_arena(
            &cuda,
            &blas,
            &d_xs,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &unpinned_src,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out_split,
            n,
            true,
            Some(HostExpertSplit {
                block: &cpu_block,
                rates: split_rates,
            }),
        )
        .expect("arena host split");
        let mut got_split = vec![0.0f32; n * hidden];
        d_out_split
            .download(&cuda, &mut got_split)
            .expect("dl split");
        let want_accum: Vec<f32> = pre.iter().zip(&want).map(|(a, b)| a + b).collect();
        let err_split = rel_err(&got_split, &want_accum);
        assert!(
            err_split < 5e-3,
            "stacked host-split arena residual {err_split:.2e}"
        );

        // 2. Separate mixed-group nq4 (nq4-32 and nq4-64) experts reusing the same arena.
        let sep_experts = 10usize;
        let sep_hidden = 64usize;
        let sep_width = 64usize;
        let sep_gates: Vec<Mat> = (0..sep_experts)
            .map(|e| {
                synthetic_mat(
                    sep_width,
                    sep_hidden,
                    e + 1,
                    if e % 2 == 0 { 32 } else { 64 },
                    false,
                )
            })
            .collect();
        let sep_ups: Vec<Mat> = (0..sep_experts)
            .map(|e| {
                synthetic_mat(
                    sep_width,
                    sep_hidden,
                    e + 31,
                    if e % 3 == 0 { 64 } else { 32 },
                    false,
                )
            })
            .collect();
        let sep_downs: Vec<Mat> = (0..sep_experts)
            .map(|e| {
                synthetic_mat(
                    sep_hidden,
                    sep_width,
                    e + 61,
                    if e % 2 == 1 { 64 } else { 32 },
                    false,
                )
            })
            .collect();
        let sep_router: Vec<f32> = (0..sep_experts * sep_hidden)
            .map(|i| ((i % 23) as f32 * 0.06 - 0.6).cos() * 0.35)
            .collect();
        let sep_bias = vec![0.0f32; sep_experts];
        let sep_cpu_experts = MoEExperts::Separate(
            (0..sep_experts)
                .map(|e| MoEExpert {
                    gate: Weight::QuantRaw {
                        name: format!("g{e}"),
                        mat: sep_gates[e].clone(),
                    },
                    up: Weight::QuantRaw {
                        name: format!("u{e}"),
                        mat: sep_ups[e].clone(),
                    },
                    down: Weight::QuantRaw {
                        name: format!("d{e}"),
                        mat: sep_downs[e].clone(),
                    },
                })
                .collect(),
        );
        let (_, want_sep) = cpu_moe_reference(
            sep_cpu_experts,
            sep_hidden,
            sep_width,
            &sep_router,
            &sep_bias,
            top_k,
            &xs,
            n,
        );
        let g_refs: Vec<&Mat> = sep_gates.iter().collect();
        let u_refs: Vec<&Mat> = sep_ups.iter().collect();
        let d_refs: Vec<&Mat> = sep_downs.iter().collect();
        let sep_src = ArenaSource::Separate {
            gates: &g_refs,
            ups: &u_refs,
            downs: &d_refs,
            intermediate: sep_width,
            hidden: sep_hidden,
        };
        let d_sep_router = cuda.alloc_from(&sep_router).expect("sep router");
        let mut d_out_sep = cuda
            .alloc_from(&vec![0.0f32; n * sep_hidden])
            .expect("sep out");
        routed_table_ffn_batch_arena(
            &cuda,
            &blas,
            &d_xs,
            &d_sep_router,
            None,
            0,
            &sep_src,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out_sep,
            n,
            false,
            None,
        )
        .expect("arena separate");
        let mut got_sep = vec![0.0f32; n * sep_hidden];
        d_out_sep.download(&cuda, &mut got_sep).expect("dl sep");
        let err_sep = rel_err(&got_sep, &want_sep);
        assert!(
            err_sep < 5e-3,
            "separate mixed-group arena residual {err_sep:.2e}"
        );

        // 3. Heterogeneous second layer (different hidden=128, width=128, rht64=true via tc3-64)
        //    sharing the SAME TablePrefillArena back-to-back with the spatial nq4-32 layer.
        let het_experts = 12usize;
        let het_hidden = 128usize;
        let het_width = 128usize;
        let het_router: Vec<f32> = (0..het_experts * het_hidden)
            .map(|i| ((i % 31) as f32 * 0.04 - 0.5).sin() * 0.25)
            .collect();
        let het_bias = vec![0.0f32; het_experts];
        let het_xs: Vec<f32> = (0..n * het_hidden)
            .map(|i| {
                let tok = i / het_hidden;
                let col = i % het_hidden;
                (((tok * 5 + col * 7 + 3) % 37) as f32 * 0.07 - 1.2).cos() * 0.65
            })
            .collect();
        let het_gu = synthetic_mat(het_experts * 2 * het_width, het_hidden, 41, 64, true);
        let het_dn = synthetic_mat(het_experts * het_hidden, het_width, 53, 64, true);
        let het_cpu_experts = MoEExperts::Stacked(Box::new(StackedExperts {
            gate_up: StackedMat::Quant(het_gu.clone()),
            down: StackedMat::Quant(het_dn.clone()),
            experts: het_experts,
            intermediate: het_width,
            rows: StackedRows::Halves,
            gate_up_name: String::new(),
            down_name: String::new(),
        }));
        let (_, want_het) = cpu_moe_reference(
            het_cpu_experts,
            het_hidden,
            het_width,
            &het_router,
            &het_bias,
            top_k,
            &het_xs,
            n,
        );
        let het_src = ArenaSource::Stacked {
            gate_up: &het_gu,
            down: &het_dn,
            experts: het_experts,
            intermediate: het_width,
            hidden: het_hidden,
            layout: TableGateUpLayout::Halves,
            pinned: None,
        };
        let arena_bytes_before = scratch
            .ensure_arena(
                &cuda,
                het_experts,
                het_src.single_expert_bytes().expect("het expert bytes"),
            )
            .expect("arena reuse check");
        assert_eq!(arena_bytes_before, align64(forced_bank).expect("align64"));
        let d_het_router = cuda.alloc_from(&het_router).expect("het router");
        let d_het_xs = cuda.alloc_from(&het_xs).expect("het xs");
        let mut d_out_het = cuda
            .alloc_from(&vec![0.0f32; n * het_hidden])
            .expect("het out");
        // Run spatial layer 1 -> rht64 layer 2 back-to-back on the exact same scratch/arena.
        routed_table_ffn_batch_arena(
            &cuda,
            &blas,
            &d_xs,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &unpinned_src,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out_unpinned,
            n,
            false,
            None,
        )
        .expect("back-to-back layer 1");
        routed_table_ffn_batch_arena(
            &cuda,
            &blas,
            &d_het_xs,
            &d_het_router,
            None,
            0,
            &het_src,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out_het,
            n,
            false,
            None,
        )
        .expect("back-to-back layer 2 (tc3-64 rht64)");
        let mut got_het = vec![0.0f32; n * het_hidden];
        d_out_het.download(&cuda, &mut got_het).expect("dl het");
        let err_het = rel_err(&got_het, &want_het);
        assert!(
            err_het < 1e-2,
            "heterogeneous rht64 layer residual {err_het:.2e}"
        );
    }
}
