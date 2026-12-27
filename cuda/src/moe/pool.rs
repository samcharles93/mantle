//! Bounded expert pool and upload paths for level-table weights.

use super::{
    PoolGeometry, RoutedActivation, SeparatePoolGeometry, StackedPoolGeometry, TableExpertLayout,
    TableExpertMatrix, TableGateUpLayout, TableRoutedScratch, pool_expert_desc,
    routed_table_ffn_prerouted, separate_pool_desc, separate_pool_geometry, stacked_pool_geometry,
};
use crate::ffi;
use crate::host_transfer::{
    ActiveTransfer, AsyncEvent, CopyStream, PinnedByteBuffer, StreamTransfer,
};
use crate::{Cuda, CudaError, DeviceBuffer};
use mantle_engine::model::Mat;

/// Groups `(expert, slot)` pairs into maximal contiguous runs `(e0, s0, count)`
/// where both expert id and pool slot advance by +1, coalescing per-expert H2D
/// transfers into single slab copies.
pub(super) fn contiguous_runs(pairs: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pairs.len() {
        let (e0, s0) = pairs[i];
        let mut len = 1;
        while i + len < pairs.len() && pairs[i + len].0 == e0 + len && pairs[i + len].1 == s0 + len
        {
            len += 1;
        }
        runs.push((e0, s0, len));
        i += len;
    }
    runs
}

/// Bounded device pool over a level-table (`nq4`/`tq`) MoE layer's experts,
/// supporting both stacked and separate per-expert weight layouts.
///
/// Holds at most `cap` experts in fixed-stride quantised-data/scale buffers
/// while the descriptor table still covers every expert id, so the grouped
/// batch and direct single-token kernels run unchanged over the experts loaded
/// at the moment:
///
/// - chunk streaming maps expert `e` to slot `e % cap` and streams aligned
///   expert ranges through the pool once per prefill chunk;
/// - a hot set maps each resident expert to its own slot and remaps every
///   other descriptor onto slot 0 (a valid weight slice whose route weight is
///   zeroed by the caller).
pub struct TableExpertPool {
    pub(super) layout: TableExpertLayout,
    pub(super) geo: PoolGeometry,
    pub(super) experts: usize,
    pub(super) intermediate: usize,
    pub(super) hidden: usize,
    pub(super) cap: usize,
    pub(super) aligned: bool,
    pub(super) resident: Vec<usize>,
    resident_mask: DeviceBuffer,
    resident_mask_host: Vec<u8>,
    pub(super) active_transfer: Option<ActiveTransfer>,
}

impl TableExpertPool {
    /// Builds a pool for a stacked `nq4`/`tq` MoE layer whose experts fit
    /// `cap` at a time.
    pub fn new_stacked(
        cuda: &Cuda,
        gate_up: &Mat,
        down: &Mat,
        experts: usize,
        intermediate: usize,
        hidden: usize,
        layout: TableGateUpLayout,
        cap: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TableExpertPool::new_stacked";
        if experts == 0 || intermediate == 0 || hidden == 0 || cap == 0 || cap > experts {
            return Err(CudaError::invalid(OP, "invalid expert pool shape"));
        }
        let (gate_up_matrix, gu_geo) =
            TableExpertMatrix::pool_stacked(cuda, gate_up, experts, 2 * intermediate, cap)?;
        let (down_matrix, dn_geo) =
            TableExpertMatrix::pool_stacked(cuda, down, experts, hidden, cap)?;
        if down_matrix.cols() != intermediate {
            return Err(CudaError::invalid(OP, "down matrix width mismatch"));
        }
        let resident_mask = cuda.alloc_u8(experts)?;
        let resident_mask_host = vec![0u8; experts];
        resident_mask.upload_bytes_at(cuda, 0, &resident_mask_host)?;
        Ok(Self {
            layout: TableExpertLayout::Stacked {
                gate_up: gate_up_matrix,
                down: down_matrix,
                layout,
            },
            geo: PoolGeometry::Stacked {
                gu: gu_geo,
                dn: dn_geo,
            },
            experts,
            intermediate,
            hidden,
            cap,
            aligned: true,
            resident: vec![usize::MAX; cap],
            resident_mask,
            resident_mask_host,
            active_transfer: None,
        })
    }

    /// Individual device buffer byte sizes `[gu.q, gu.scales, gu.desc, dn.q, dn.scales, dn.desc]`
    /// allocated for a stacked pool of `cap` experts, used both for exact
    /// planned bytes and allocator-granule-rounded VRAM footprints.
    pub(crate) fn planned_buffer_sizes(
        gate_up: &Mat,
        down: &Mat,
        experts: usize,
        intermediate: usize,
        hidden: usize,
        cap: usize,
    ) -> Result<[usize; 6], CudaError> {
        if cap > experts {
            return Err(CudaError::invalid(
                "TableExpertPool::planned_bytes",
                "pool capacity exceeds expert count",
            ));
        }
        let gu = stacked_pool_geometry(gate_up, experts, 2 * intermediate)?;
        let dn = stacked_pool_geometry(down, experts, hidden)?;
        let desc = experts * std::mem::size_of::<ffi::QuantTableExpertDesc>();
        Ok([
            cap * gu.expert_q_bytes,
            cap * gu.expert_scale_elems * 2,
            desc,
            cap * dn.expert_q_bytes,
            cap * dn.expert_scale_elems * 2,
            desc,
        ])
    }

    /// Builds a pool for a separate-expert `nq4`/`tq` MoE layer whose experts
    /// fit `cap` at a time.
    pub fn new_separate(
        cuda: &Cuda,
        gates: &[&Mat],
        ups: &[&Mat],
        downs: &[&Mat],
        intermediate: usize,
        hidden: usize,
        cap: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TableExpertPool::new_separate";
        let experts = gates.len();
        if experts == 0
            || ups.len() != experts
            || downs.len() != experts
            || intermediate == 0
            || hidden == 0
            || cap == 0
            || cap > experts
        {
            return Err(CudaError::invalid(OP, "invalid expert pool shape"));
        }
        let (gate_matrix, gate_geo) =
            TableExpertMatrix::pool_separate(cuda, gates, intermediate, hidden, cap)?;
        let (up_matrix, up_geo) =
            TableExpertMatrix::pool_separate(cuda, ups, intermediate, hidden, cap)?;
        if gate_matrix.wants_rht64() != up_matrix.wants_rht64() {
            return Err(CudaError::invalid(
                OP,
                "separate MoE gate and up pools must agree on RHT-64 basis",
            ));
        }
        let (down_matrix, down_geo) =
            TableExpertMatrix::pool_separate(cuda, downs, hidden, intermediate, cap)?;
        let resident_mask = cuda.alloc_u8(experts)?;
        let resident_mask_host = vec![0u8; experts];
        resident_mask.upload_bytes_at(cuda, 0, &resident_mask_host)?;
        Ok(Self {
            layout: TableExpertLayout::Separate {
                gate: gate_matrix,
                up: up_matrix,
                down: down_matrix,
            },
            geo: PoolGeometry::Separate {
                gate: gate_geo,
                up: up_geo,
                down: down_geo,
            },
            experts,
            intermediate,
            hidden,
            cap,
            aligned: true,
            resident: vec![usize::MAX; cap],
            resident_mask,
            resident_mask_host,
            active_transfer: None,
        })
    }

    /// Device bytes the stacked pool allocates, for the residency plan.
    pub fn planned_bytes(
        gate_up: &Mat,
        down: &Mat,
        experts: usize,
        intermediate: usize,
        hidden: usize,
        cap: usize,
    ) -> Result<usize, CudaError> {
        Ok(
            Self::planned_buffer_sizes(gate_up, down, experts, intermediate, hidden, cap)?
                .into_iter()
                .sum(),
        )
    }

    /// Device bytes a separate-expert pool allocates, for the residency plan.
    pub fn planned_separate_bytes(
        gates: &[&Mat],
        ups: &[&Mat],
        downs: &[&Mat],
        intermediate: usize,
        hidden: usize,
        cap: usize,
    ) -> Result<usize, CudaError> {
        const OP: &str = "TableExpertPool::planned_separate_bytes";
        let experts = gates.len();
        if experts == 0 || ups.len() != experts || downs.len() != experts || cap > experts {
            return Err(CudaError::invalid(
                OP,
                "invalid separate expert pool parameters",
            ));
        }
        let gate = separate_pool_geometry(gates, intermediate, hidden)?;
        let up = separate_pool_geometry(ups, intermediate, hidden)?;
        if gate.wants_rht64 != up.wants_rht64 {
            return Err(CudaError::invalid(
                OP,
                "separate MoE gate and up pools must agree on RHT-64 basis",
            ));
        }
        let down = separate_pool_geometry(downs, hidden, intermediate)?;
        let desc = experts * std::mem::size_of::<ffi::QuantTableExpertDesc>();
        let role_bytes = |geo: &SeparatePoolGeometry| -> Result<usize, CudaError> {
            let q = cap
                .checked_mul(geo.slot_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert pool overflows"))?;
            let s = cap
                .checked_mul(geo.slot_scale_elems)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| CudaError::invalid(OP, "expert scale pool overflows"))?;
            q.checked_add(s)
                .and_then(|v| v.checked_add(desc))
                .ok_or_else(|| CudaError::invalid(OP, "expert pool size overflows"))
        };
        role_bytes(&gate)?
            .checked_add(role_bytes(&up)?)
            .and_then(|v| v.checked_add(role_bytes(&down).ok()?))
            .and_then(|v| v.checked_add(experts))
            .ok_or_else(|| CudaError::invalid(OP, "separate expert pool size overflows"))
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn intermediate(&self) -> usize {
        self.intermediate
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn layout(&self) -> &TableExpertLayout {
        &self.layout
    }

    pub fn byte_len(&self) -> usize {
        self.layout.byte_len() + self.resident_mask.byte_len()
    }

    /// Masks `indices[0..total_slots]` and `weights[0..total_slots]` in place
    /// on the GPU so non-resident or out-of-range experts become `(0, 0.0)`.
    pub fn mask_resident_routing(
        &self,
        cuda: &Cuda,
        indices: &mut DeviceBuffer,
        weights: &mut DeviceBuffer,
        total_slots: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertPool::mask_resident_routing";
        if total_slots == 0 {
            return Ok(());
        }
        if indices.len() < total_slots || weights.len() < total_slots {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "routing buffers too small for {total_slots} slots (indices {}, weights {})",
                    indices.len(),
                    weights.len()
                ),
            ));
        }
        let code = unsafe {
            ffi::mantleCudaMaskResidentWeights(
                indices.i32_ptr(OP)?,
                weights.f32_ptr(OP)?,
                self.resident_mask.u8_const(OP)?,
                self.experts as i32,
                total_slots as i32,
                cuda.stream,
            )
        };
        if code != ffi::CUDA_SUCCESS {
            return Err(CudaError::from_code(OP, code));
        }
        Ok(())
    }

    fn upload_resident_mask(&mut self, cuda: &Cuda, ids: &[usize]) -> Result<(), CudaError> {
        self.resident_mask_host.fill(0);
        for &e in ids {
            if e < self.resident_mask_host.len() {
                self.resident_mask_host[e] = 1;
            }
        }
        self.resident_mask
            .upload_bytes_at(cuda, 0, &self.resident_mask_host)
    }

    /// True when the pool holds an arbitrary resident set (a decode hot set)
    /// rather than aligned streaming chunks.
    pub fn is_hot(&self) -> bool {
        !self.aligned
    }

    pub fn is_resident(&self, expert: usize) -> bool {
        self.resident.contains(&expert)
    }

    /// True when this pool can split its `cap` VRAM slots into two disjoint
    /// `cap / 2` banks (`e % cap` maps even half-chunks to `0..cap/2` and odd
    /// half-chunks to `cap/2..cap`) to overlap H2D DMA with compute.
    pub(super) fn can_double_buffer(&self) -> bool {
        matches!(self.layout, TableExpertLayout::Stacked { .. })
            && self.cap >= 2
            && self.cap.is_multiple_of(2)
            && self.experts > self.cap
    }

    pub(super) fn attach_transfer(&mut self, transfer: StreamTransfer, bank: usize) {
        self.active_transfer = Some(ActiveTransfer {
            transfer,
            bank,
            did_async: false,
        });
    }

    pub(super) fn detach_transfer(&mut self) -> (StreamTransfer, bool) {
        let active = self
            .active_transfer
            .take()
            .expect("active transfer attached");
        (active.transfer, active.did_async)
    }

    pub(super) fn validate_chunk_ids(
        &self,
        op: &'static str,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        let mut used = vec![false; self.cap];
        for &expert in ids {
            if expert >= self.experts {
                return Err(CudaError::invalid(
                    op,
                    format!("expert {expert} outside 0..{}", self.experts),
                ));
            }
            let slot = expert % self.cap;
            if used[slot] {
                return Err(CudaError::invalid(
                    op,
                    "chunk experts collide in one pool slot",
                ));
            }
            used[slot] = true;
        }
        Ok(())
    }

    pub(super) fn validate_set_ids(
        &self,
        op: &'static str,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        if ids.is_empty() || ids.len() > self.cap {
            return Err(CudaError::invalid(op, "resident set does not fit the pool"));
        }
        for (i, &expert) in ids.iter().enumerate() {
            if expert >= self.experts || ids[..i].contains(&expert) {
                return Err(CudaError::invalid(
                    op,
                    "resident set has an out-of-range or repeated expert",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn record_resident(&mut self, pairs: &[(usize, usize)]) {
        self.resident.fill(usize::MAX);
        for &(expert, slot) in pairs {
            self.resident[slot] = expert;
        }
    }

    /// Streams `ids` into aligned slots `e % cap`. Every id must share the
    /// same residue range or the slots collide and the call fails.
    ///
    /// When invoked from [`routed_table_ffn_batch_pooled`], stages contiguous
    /// runs through page-locked host memory and issues asynchronous DMA on a
    /// dedicated copy stream overlapped with compute on the opposite bank.
    pub fn upload_chunk(
        &mut self,
        cuda: &Cuda,
        gate_up: &Mat,
        down: &Mat,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertPool::upload_chunk";
        if ids.is_empty() {
            return Ok(());
        }
        self.validate_chunk_ids(OP, ids)?;
        let (
            TableExpertLayout::Stacked {
                gate_up: gu_mat,
                down: dn_mat,
                ..
            },
            PoolGeometry::Stacked {
                gu: gu_geo,
                dn: dn_geo,
            },
        ) = (&self.layout, &self.geo)
        else {
            return Err(CudaError::invalid(OP, "pool layout is not stacked"));
        };
        if !self.aligned {
            let gu: Vec<_> = (0..self.experts)
                .map(|e| pool_expert_desc(gu_geo, e % self.cap))
                .collect();
            let dn: Vec<_> = (0..self.experts)
                .map(|e| pool_expert_desc(dn_geo, e % self.cap))
                .collect();
            gu_mat.pool_rewrite_descs(cuda, &gu)?;
            dn_mat.pool_rewrite_descs(cuda, &dn)?;
            self.resident.fill(usize::MAX);
            self.aligned = true;
        }
        // Only copy slots whose resident expert actually changed.
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(ids.len());
        for &expert in ids {
            let slot = expert % self.cap;
            if self.resident[slot] != expert {
                pairs.push((expert, slot));
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        let Self {
            layout,
            geo,
            resident,
            active_transfer,
            ..
        } = self;
        let (
            TableExpertLayout::Stacked {
                gate_up: gu_mat,
                down: dn_mat,
                ..
            },
            PoolGeometry::Stacked {
                gu: gu_geo,
                dn: dn_geo,
            },
        ) = (&*layout, &*geo)
        else {
            return Err(CudaError::invalid(OP, "pool layout is not stacked"));
        };
        if let Some(active) = active_transfer.as_mut() {
            let runs = contiguous_runs(&pairs);
            let gu_expert_bytes = gu_geo.expert_q_bytes + gu_geo.expert_scale_elems * 2;
            let dn_expert_bytes = dn_geo.expert_q_bytes + dn_geo.expert_scale_elems * 2;
            let total_bytes = pairs
                .len()
                .checked_mul(gu_expert_bytes + dn_expert_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "staging size overflows"))?;
            let bank = active.bank;
            let transfer = &mut active.transfer;
            let mut cursor = 0usize;
            transfer.gu_q_ops.clear();
            transfer.gu_s_ops.clear();
            transfer.dn_q_ops.clear();
            transfer.dn_s_ops.clear();
            {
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
                let stage_slice = transfer.stages[bank]
                    .as_mut()
                    .expect("pinned stage allocated")
                    .as_mut_slice();
                TableExpertMatrix::pack_runs_into_stage(
                    gate_up,
                    gu_geo,
                    &runs,
                    stage_slice,
                    &mut cursor,
                    &mut transfer.gu_q_ops,
                    &mut transfer.gu_s_ops,
                )?;
                TableExpertMatrix::pack_runs_into_stage(
                    down,
                    dn_geo,
                    &runs,
                    stage_slice,
                    &mut cursor,
                    &mut transfer.dn_q_ops,
                    &mut transfer.dn_s_ops,
                )?;
            }
            let stage_ptr = transfer.stages[bank]
                .as_ref()
                .expect("pinned stage allocated")
                .as_ptr();
            transfer.wait_compute_on_h2d(bank)?;
            for &(dst_off, src_off, len) in &transfer.gu_q_ops {
                // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
                let src = unsafe { stage_ptr.add(src_off) };
                transfer.stream.upload_u8_at(&gu_mat.q, dst_off, src, len)?;
            }
            for &(dst_off, src_off, len) in &transfer.gu_s_ops {
                // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
                let src = unsafe { stage_ptr.add(src_off) };
                transfer
                    .stream
                    .upload_u16_at(&gu_mat.scales, dst_off, src, len)?;
            }
            for &(dst_off, src_off, len) in &transfer.dn_q_ops {
                // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
                let src = unsafe { stage_ptr.add(src_off) };
                transfer.stream.upload_u8_at(&dn_mat.q, dst_off, src, len)?;
            }
            for &(dst_off, src_off, len) in &transfer.dn_s_ops {
                // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
                let src = unsafe { stage_ptr.add(src_off) };
                transfer
                    .stream
                    .upload_u16_at(&dn_mat.scales, dst_off, src, len)?;
            }
            transfer.record_h2d_done(bank)?;
            active.did_async = true;
        } else {
            gu_mat.pool_load(cuda, gate_up, gu_geo, &pairs)?;
            dn_mat.pool_load(cuda, down, dn_geo, &pairs)?;
        }
        for &(expert, slot) in &pairs {
            resident[slot] = expert;
        }
        Ok(())
    }

    /// Loads an arbitrary resident set, slot `i` holding `ids[i]`. Every
    /// other expert's descriptor aliases slot 0 so a masked slot still reads a
    /// valid weight slice.
    pub fn upload_set(
        &mut self,
        cuda: &Cuda,
        gate_up: &Mat,
        down: &Mat,
        ids: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertPool::upload_set";
        self.validate_set_ids(OP, ids)?;
        let (
            TableExpertLayout::Stacked {
                gate_up: gu_mat,
                down: dn_mat,
                ..
            },
            PoolGeometry::Stacked {
                gu: gu_geo,
                dn: dn_geo,
            },
        ) = (&self.layout, &self.geo)
        else {
            return Err(CudaError::invalid(OP, "pool layout is not stacked"));
        };
        let all_pairs = assign_preserving_slots(&self.resident, ids);
        let dirty_pairs: Vec<(usize, usize)> = all_pairs
            .iter()
            .copied()
            .filter(|&(e, slot)| self.resident[slot] != e)
            .collect();
        let needs_descs =
            self.aligned
                || !dirty_pairs.is_empty()
                || self.resident.iter().enumerate().any(|(slot, &e)| {
                    e != usize::MAX && !all_pairs.iter().any(|&(_, s)| s == slot)
                });
        if !dirty_pairs.is_empty() {
            gu_mat.pool_load(cuda, gate_up, gu_geo, &dirty_pairs)?;
            dn_mat.pool_load(cuda, down, dn_geo, &dirty_pairs)?;
        }
        if needs_descs {
            let fallback_slot = all_pairs.first().map_or(0, |&(_, slot)| slot);
            let slot_of = |e: usize| {
                all_pairs
                    .iter()
                    .find_map(|&(id, slot)| (id == e).then_some(slot))
                    .unwrap_or(fallback_slot)
            };
            let gu: Vec<_> = (0..self.experts)
                .map(|e| pool_expert_desc(gu_geo, slot_of(e)))
                .collect();
            let dn: Vec<_> = (0..self.experts)
                .map(|e| pool_expert_desc(dn_geo, slot_of(e)))
                .collect();
            gu_mat.pool_rewrite_descs(cuda, &gu)?;
            dn_mat.pool_rewrite_descs(cuda, &dn)?;
            self.upload_resident_mask(cuda, ids)?;
        }
        self.record_resident(&all_pairs);
        self.aligned = false;
        Ok(())
    }

    /// Streams separate per-expert matrices for `ids` into aligned slots
    /// `e % cap`. Every id must occupy a distinct residue slot.
    pub fn upload_chunk_separate(
        &mut self,
        cuda: &Cuda,
        gates: &[&Mat],
        ups: &[&Mat],
        downs: &[&Mat],
        ids: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertPool::upload_chunk_separate";
        if ids.is_empty() {
            return Ok(());
        }
        self.validate_chunk_ids(OP, ids)?;
        let (
            TableExpertLayout::Separate {
                gate: g_mat,
                up: u_mat,
                down: d_mat,
            },
            PoolGeometry::Separate {
                gate: g_geo,
                up: u_geo,
                down: d_geo,
            },
        ) = (&self.layout, &self.geo)
        else {
            return Err(CudaError::invalid(OP, "pool layout is not separate"));
        };
        if !self.aligned {
            for (mat, geo) in [(g_mat, g_geo), (u_mat, u_geo), (d_mat, d_geo)] {
                let descs: Vec<_> = (0..self.experts)
                    .map(|e| separate_pool_desc(geo, e, e % self.cap))
                    .collect();
                mat.pool_rewrite_descs(cuda, &descs)?;
            }
            self.aligned = true;
        }
        let pairs: Vec<(usize, usize)> = ids.iter().map(|&e| (e, e % self.cap)).collect();
        g_mat.pool_load_separate(cuda, gates, g_geo, &pairs)?;
        u_mat.pool_load_separate(cuda, ups, u_geo, &pairs)?;
        d_mat.pool_load_separate(cuda, downs, d_geo, &pairs)?;
        self.record_resident(&pairs);
        Ok(())
    }

    /// Loads an arbitrary resident set of separate per-expert matrices, slot
    /// `i` holding `ids[i]`. Every other expert's descriptor aliases slot 0
    /// using `ids[0]`'s format metadata so masked slots always read a valid
    /// weight slice.
    pub fn upload_set_separate(
        &mut self,
        cuda: &Cuda,
        gates: &[&Mat],
        ups: &[&Mat],
        downs: &[&Mat],
        ids: &[usize],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertPool::upload_set_separate";
        self.validate_set_ids(OP, ids)?;
        let (
            TableExpertLayout::Separate {
                gate: g_mat,
                up: u_mat,
                down: d_mat,
            },
            PoolGeometry::Separate {
                gate: g_geo,
                up: u_geo,
                down: d_geo,
            },
        ) = (&self.layout, &self.geo)
        else {
            return Err(CudaError::invalid(OP, "pool layout is not separate"));
        };
        let all_pairs = assign_preserving_slots(&self.resident, ids);
        let dirty_pairs: Vec<(usize, usize)> = all_pairs
            .iter()
            .copied()
            .filter(|&(e, slot)| self.resident[slot] != e)
            .collect();
        let needs_descs =
            self.aligned
                || !dirty_pairs.is_empty()
                || self.resident.iter().enumerate().any(|(slot, &e)| {
                    e != usize::MAX && !all_pairs.iter().any(|&(_, s)| s == slot)
                });
        if !dirty_pairs.is_empty() {
            g_mat.pool_load_separate(cuda, gates, g_geo, &dirty_pairs)?;
            u_mat.pool_load_separate(cuda, ups, u_geo, &dirty_pairs)?;
            d_mat.pool_load_separate(cuda, downs, d_geo, &dirty_pairs)?;
        }
        if needs_descs {
            let (fallback_expert, fallback_slot) =
                all_pairs.first().copied().unwrap_or((ids[0], 0));
            let slot_and_expert = |e: usize| {
                all_pairs
                    .iter()
                    .find_map(|&(id, slot)| (id == e).then_some((slot, id)))
                    .unwrap_or((fallback_slot, fallback_expert))
            };
            for (mat, geo) in [(g_mat, g_geo), (u_mat, u_geo), (d_mat, d_geo)] {
                let descs: Vec<_> = (0..self.experts)
                    .map(|e| {
                        let (slot, resident) = slot_and_expert(e);
                        separate_pool_desc(geo, resident, slot)
                    })
                    .collect();
                mat.pool_rewrite_descs(cuda, &descs)?;
            }
            self.upload_resident_mask(cuda, ids)?;
        }
        self.record_resident(&all_pairs);
        self.aligned = false;
        Ok(())
    }
}

/// Assigns each expert in `ids` to a pool slot, preserving the existing slot
/// of any expert already resident in `resident` so transitions from streamed
/// prefill or hot-set migrations avoid redundant PCIe uploads.
fn assign_preserving_slots(resident: &[usize], ids: &[usize]) -> Vec<(usize, usize)> {
    let cap = resident.len();
    let mut slot_taken = vec![false; cap];
    let mut assigned: Vec<(usize, usize)> = Vec::with_capacity(ids.len());
    let mut pending: Vec<usize> = Vec::new();
    for &e in ids {
        if let Some(slot) = resident
            .iter()
            .enumerate()
            .find_map(|(s, &r)| (r == e && !slot_taken[s]).then_some(s))
        {
            slot_taken[slot] = true;
            assigned.push((e, slot));
        } else {
            pending.push(e);
        }
    }
    let mut next_free = 0usize;
    for e in pending {
        while next_free < cap && slot_taken[next_free] {
            next_free += 1;
        }
        if next_free < cap {
            slot_taken[next_free] = true;
            assigned.push((e, next_free));
            next_free += 1;
        }
    }
    assigned
}

/// Shared single-token PCIe DMA staging pool for executing cold MoE misses on
/// the GPU without evicting the per-layer hot expert pool.
///
/// Holds `cap` (typically `top_k`) fixed device slots whose descriptor table
/// statically maps slot `i` to slot `i`, plus a write-combined pinned host
/// staging buffer and a dedicated copy stream so cold expert DMA overlaps with
/// hot-pool and shared-expert compute on `cuda.stream`.
pub struct TableColdExpertStage {
    layout: TableExpertLayout,
    gu_geo: StackedPoolGeometry,
    dn_geo: StackedPoolGeometry,
    experts: usize,
    intermediate: usize,
    hidden: usize,
    cap: usize,
    gate_up_layout: TableGateUpLayout,
    copy_stream: CopyStream,
    stage: PinnedByteBuffer,
    h2d_done: AsyncEvent,
    compute_done: AsyncEvent,
    h2d_pending: bool,
    compute_pending: bool,
    gu_q_ops: Vec<(usize, usize, usize)>,
    gu_s_ops: Vec<(usize, usize, usize)>,
    dn_q_ops: Vec<(usize, usize, usize)>,
    dn_s_ops: Vec<(usize, usize, usize)>,
    indices: Vec<i32>,
    weights: Vec<f32>,
}

impl Drop for TableColdExpertStage {
    fn drop(&mut self) {
        if self.h2d_pending {
            let _ = self.h2d_done.synchronize();
        }
        if self.compute_pending {
            let _ = self.compute_done.synchronize();
        }
    }
}

impl TableColdExpertStage {
    /// Allocates a cold-expert staging pool for stacked level-table experts
    /// with capacity `cap` (must be at least `top_k` and at most `experts`).
    pub fn new_stacked(
        cuda: &Cuda,
        gate_up: &Mat,
        down: &Mat,
        experts: usize,
        intermediate: usize,
        hidden: usize,
        gate_up_layout: TableGateUpLayout,
        cap: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TableColdExpertStage::new_stacked";
        if experts == 0 || intermediate == 0 || hidden == 0 || cap == 0 || cap > experts {
            return Err(CudaError::invalid(OP, "invalid cold expert stage shape"));
        }
        let (gu_mat, gu_geo) =
            TableExpertMatrix::pool_stacked(cuda, gate_up, experts, 2 * intermediate, cap)?;
        let (dn_mat, dn_geo) = TableExpertMatrix::pool_stacked(cuda, down, experts, hidden, cap)?;
        let per_expert_bytes = gu_geo
            .expert_q_bytes
            .saturating_add(gu_geo.expert_scale_elems.saturating_mul(2))
            .saturating_add(dn_geo.expert_q_bytes)
            .saturating_add(dn_geo.expert_scale_elems.saturating_mul(2));
        let stage_bytes = cap
            .checked_mul(per_expert_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| CudaError::invalid(OP, "cold stage pinned size overflows"))?;
        Ok(Self {
            layout: TableExpertLayout::Stacked {
                gate_up: gu_mat,
                down: dn_mat,
                layout: gate_up_layout,
            },
            gu_geo,
            dn_geo,
            experts,
            intermediate,
            hidden,
            cap,
            gate_up_layout,
            copy_stream: CopyStream::new()?,
            stage: PinnedByteBuffer::alloc(stage_bytes)?,
            h2d_done: AsyncEvent::new()?,
            compute_done: AsyncEvent::new()?,
            h2d_pending: false,
            compute_pending: false,
            gu_q_ops: Vec::with_capacity(cap),
            gu_s_ops: Vec::with_capacity(cap),
            dn_q_ops: Vec::with_capacity(cap),
            dn_s_ops: Vec::with_capacity(cap),
            indices: vec![0; cap],
            weights: vec![0.0; cap],
        })
    }

    /// True when this stage matches the stacked layer's expert geometry and
    /// can hold at least `need_slots` cold experts.
    pub fn matches_stacked(
        &self,
        gate_up: &Mat,
        down: &Mat,
        experts: usize,
        intermediate: usize,
        hidden: usize,
        gate_up_layout: TableGateUpLayout,
        need_slots: usize,
    ) -> bool {
        if self.experts != experts
            || self.intermediate != intermediate
            || self.hidden != hidden
            || self.gate_up_layout != gate_up_layout
            || need_slots > self.cap
        {
            return false;
        }
        let Ok(gu) = stacked_pool_geometry(gate_up, experts, 2 * intermediate) else {
            return false;
        };
        let Ok(dn) = stacked_pool_geometry(down, experts, hidden) else {
            return false;
        };
        gu.expert_q_bytes == self.gu_geo.expert_q_bytes
            && gu.expert_scale_elems == self.gu_geo.expert_scale_elems
            && gu.format == self.gu_geo.format
            && dn.expert_q_bytes == self.dn_geo.expert_q_bytes
            && dn.expert_scale_elems == self.dn_geo.expert_scale_elems
            && dn.format == self.dn_geo.format
    }

    /// Streams `cold_experts` over PCIe DMA into slots `0..cold_experts.len()`
    /// on the copy stream and accumulates their weighted FFN outputs into
    /// `proj` on `cuda.stream`.
    pub fn run_cold_stacked(
        &mut self,
        cuda: &Cuda,
        gate_up: &Mat,
        down: &Mat,
        cold_experts: &[usize],
        cold_weights: &[f32],
        top_k: usize,
        norm: &DeviceBuffer,
        activation: RoutedActivation,
        scratch: &mut TableRoutedScratch,
        proj: &mut DeviceBuffer,
        accumulate: bool,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    ) -> Result<(), CudaError> {
        const OP: &str = "TableColdExpertStage::run_cold_stacked";
        let m = cold_experts.len();
        if m == 0 {
            return Ok(());
        }
        if m != cold_weights.len() || m > self.cap || top_k > self.cap {
            return Err(CudaError::invalid(
                OP,
                "cold expert count exceeds staging capacity",
            ));
        }
        if self.h2d_pending {
            self.h2d_done.synchronize()?;
            self.h2d_pending = false;
        }
        let pairs: Vec<(usize, usize)> = cold_experts
            .iter()
            .enumerate()
            .map(|(slot, &expert)| (expert, slot))
            .collect();
        let runs = contiguous_runs(&pairs);
        self.gu_q_ops.clear();
        self.gu_s_ops.clear();
        self.dn_q_ops.clear();
        self.dn_s_ops.clear();
        let mut cursor = 0usize;
        {
            let stage_slice = self.stage.as_mut_slice();
            TableExpertMatrix::pack_runs_into_stage(
                gate_up,
                &self.gu_geo,
                &runs,
                stage_slice,
                &mut cursor,
                &mut self.gu_q_ops,
                &mut self.gu_s_ops,
            )?;
            TableExpertMatrix::pack_runs_into_stage(
                down,
                &self.dn_geo,
                &runs,
                stage_slice,
                &mut cursor,
                &mut self.dn_q_ops,
                &mut self.dn_s_ops,
            )?;
        }
        let TableExpertLayout::Stacked {
            gate_up: gu_mat,
            down: dn_mat,
            ..
        } = &self.layout
        else {
            return Err(CudaError::invalid(OP, "cold stage layout is not stacked"));
        };
        if self.compute_pending {
            self.compute_done.wait_on(self.copy_stream.raw)?;
        }
        let stage_ptr = self.stage.as_ptr();
        for &(dst_off, src_off, len) in &self.gu_q_ops {
            // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
            let src = unsafe { stage_ptr.add(src_off) };
            self.copy_stream
                .upload_u8_at(&gu_mat.q, dst_off, src, len)?;
        }
        for &(dst_off, src_off, len) in &self.gu_s_ops {
            // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
            let src = unsafe { stage_ptr.add(src_off) };
            self.copy_stream
                .upload_u16_at(&gu_mat.scales, dst_off, src, len)?;
        }
        for &(dst_off, src_off, len) in &self.dn_q_ops {
            // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
            let src = unsafe { stage_ptr.add(src_off) };
            self.copy_stream
                .upload_u8_at(&dn_mat.q, dst_off, src, len)?;
        }
        for &(dst_off, src_off, len) in &self.dn_s_ops {
            // SAFETY: `src_off + len <= cursor <= stage.len` and `stage` is pinned.
            let src = unsafe { stage_ptr.add(src_off) };
            self.copy_stream
                .upload_u16_at(&dn_mat.scales, dst_off, src, len)?;
        }
        self.h2d_done.record(self.copy_stream.raw)?;
        self.h2d_pending = true;

        self.h2d_done.wait_on(cuda.stream)?;
        for slot in 0..top_k {
            if slot < m {
                self.indices[slot] = slot as i32;
                self.weights[slot] = cold_weights[slot];
            } else {
                self.indices[slot] = 0;
                self.weights[slot] = 0.0;
            }
        }
        scratch.upload_routing(cuda, &self.indices[..top_k], &self.weights[..top_k])?;
        routed_table_ffn_prerouted(
            cuda,
            norm,
            &self.layout,
            top_k,
            activation,
            scratch,
            proj,
            accumulate,
            pre_quant,
        )?;
        self.compute_done.record(cuda.stream)?;
        self.compute_pending = true;
        Ok(())
    }
}
