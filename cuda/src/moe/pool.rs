//! Bounded expert pool and upload paths for level-table weights.

use super::{
    PoolGeometry, RoutedActivation, SeparatePoolGeometry, StackedPoolGeometry, TableExpertLayout,
    TableExpertMatrix, TableGateUpLayout, TableRoutedScratch, align64, pool_expert_desc,
    routed_table_ffn_prerouted, separate_pool_desc, separate_pool_geometry, stacked_pool_geometry,
    table_mat_regions,
};
use crate::ffi;
use crate::host_transfer::{
    AsyncEvent, CopyStream, PinnedByteBuffer, PinnedHostAllocation, pin_experts_enabled,
    release_pinned_host_bytes, try_reserve_pinned_host_bytes,
};
use crate::{Cuda, CudaError, DeviceBuffer};
use mantle_engine::model::Mat;

/// Byte layout of `[gu_q, gu_scales, dn_q, dn_scales]` inside one contiguous
/// page-locked host allocation for a stacked level-table MoE layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PinnedStackedLayout {
    pub(crate) experts: usize,
    pub(crate) gu_expert_q_bytes: usize,
    pub(crate) gu_expert_scale_bytes: usize,
    pub(crate) dn_expert_q_bytes: usize,
    pub(crate) dn_expert_scale_bytes: usize,
    pub(crate) gu_q_off: usize,
    pub(crate) gu_q_len: usize,
    pub(crate) gu_s_off: usize,
    pub(crate) gu_s_len: usize,
    pub(crate) dn_q_off: usize,
    pub(crate) dn_q_len: usize,
    pub(crate) dn_s_off: usize,
    pub(crate) dn_s_len: usize,
    pub(crate) total_bytes: usize,
}

impl PinnedStackedLayout {
    pub(crate) fn compute(
        experts: usize,
        gu_expert_q_bytes: usize,
        gu_expert_scale_bytes: usize,
        dn_expert_q_bytes: usize,
        dn_expert_scale_bytes: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "PinnedStackedLayout::compute";
        if experts == 0
            || gu_expert_q_bytes == 0
            || gu_expert_scale_bytes == 0
            || dn_expert_q_bytes == 0
            || dn_expert_scale_bytes == 0
            || !gu_expert_scale_bytes.is_multiple_of(2)
            || !dn_expert_scale_bytes.is_multiple_of(2)
        {
            return Err(CudaError::invalid(OP, "invalid stacked expert layout"));
        }
        let gu_q_len = experts
            .checked_mul(gu_expert_q_bytes)
            .ok_or_else(|| CudaError::invalid(OP, "gu_q size overflows"))?;
        let gu_s_len = experts
            .checked_mul(gu_expert_scale_bytes)
            .ok_or_else(|| CudaError::invalid(OP, "gu_scales size overflows"))?;
        let dn_q_len = experts
            .checked_mul(dn_expert_q_bytes)
            .ok_or_else(|| CudaError::invalid(OP, "dn_q size overflows"))?;
        let dn_s_len = experts
            .checked_mul(dn_expert_scale_bytes)
            .ok_or_else(|| CudaError::invalid(OP, "dn_scales size overflows"))?;

        let gu_q_off = 0usize;
        let gu_s_off = align64(gu_q_len)?;
        let dn_q_off = align64(
            gu_s_off
                .checked_add(gu_s_len)
                .ok_or_else(|| CudaError::invalid(OP, "dn_q offset overflows"))?,
        )?;
        let dn_s_off = align64(
            dn_q_off
                .checked_add(dn_q_len)
                .ok_or_else(|| CudaError::invalid(OP, "dn_s offset overflows"))?,
        )?;
        let total_bytes = dn_s_off
            .checked_add(dn_s_len)
            .ok_or_else(|| CudaError::invalid(OP, "pinned expert allocation size overflows"))?;
        Ok(Self {
            experts,
            gu_expert_q_bytes,
            gu_expert_scale_bytes,
            dn_expert_q_bytes,
            dn_expert_scale_bytes,
            gu_q_off,
            gu_q_len,
            gu_s_off,
            gu_s_len,
            dn_q_off,
            dn_q_len,
            dn_s_off,
            dn_s_len,
            total_bytes,
        })
    }

    fn run_span(
        &self,
        base_off: usize,
        region_len: usize,
        per_expert_bytes: usize,
        e0: usize,
        count: usize,
    ) -> Result<(usize, usize), CudaError> {
        const OP: &str = "PinnedStackedLayout::run_span";
        let end_expert = e0
            .checked_add(count)
            .ok_or_else(|| CudaError::invalid(OP, "expert run overflows"))?;
        if end_expert > self.experts {
            return Err(CudaError::invalid(OP, "expert run outside layout"));
        }
        let rel_off = e0
            .checked_mul(per_expert_bytes)
            .ok_or_else(|| CudaError::invalid(OP, "expert run offset overflows"))?;
        let byte_len = count
            .checked_mul(per_expert_bytes)
            .ok_or_else(|| CudaError::invalid(OP, "expert run byte length overflows"))?;
        let rel_end = rel_off
            .checked_add(byte_len)
            .ok_or_else(|| CudaError::invalid(OP, "expert run end overflows"))?;
        if rel_end > region_len {
            return Err(CudaError::invalid(OP, "expert run exceeds region bounds"));
        }
        let abs_off = base_off
            .checked_add(rel_off)
            .ok_or_else(|| CudaError::invalid(OP, "pinned offset overflows"))?;
        let abs_end = abs_off
            .checked_add(byte_len)
            .ok_or_else(|| CudaError::invalid(OP, "pinned end overflows"))?;
        if abs_end > self.total_bytes {
            return Err(CudaError::invalid(
                OP,
                "expert run exceeds allocation bounds",
            ));
        }
        Ok((abs_off, byte_len))
    }

    pub(crate) fn gu_q_span(&self, e0: usize, count: usize) -> Result<(usize, usize), CudaError> {
        self.run_span(
            self.gu_q_off,
            self.gu_q_len,
            self.gu_expert_q_bytes,
            e0,
            count,
        )
    }

    pub(crate) fn gu_s_span(&self, e0: usize, count: usize) -> Result<(usize, usize), CudaError> {
        self.run_span(
            self.gu_s_off,
            self.gu_s_len,
            self.gu_expert_scale_bytes,
            e0,
            count,
        )
    }

    pub(crate) fn dn_q_span(&self, e0: usize, count: usize) -> Result<(usize, usize), CudaError> {
        self.run_span(
            self.dn_q_off,
            self.dn_q_len,
            self.dn_expert_q_bytes,
            e0,
            count,
        )
    }

    pub(crate) fn dn_s_span(&self, e0: usize, count: usize) -> Result<(usize, usize), CudaError> {
        self.run_span(
            self.dn_s_off,
            self.dn_s_len,
            self.dn_expert_scale_bytes,
            e0,
            count,
        )
    }
}

/// Copies `src` into `dst` across up to `threads` scoped worker threads using
/// 4 KiB-aligned stripes when the payload is large enough to amortise thread
/// launch overhead.
fn parallel_copy_slice(dst: &mut [u8], src: &[u8], threads: usize) {
    debug_assert_eq!(dst.len(), src.len());
    const MIN_PARALLEL_BYTES: usize = 4 << 20;
    if threads <= 1 || dst.len() < MIN_PARALLEL_BYTES {
        dst.copy_from_slice(src);
        return;
    }
    let chunk = dst.len().div_ceil(threads).div_ceil(4096) * 4096;
    std::thread::scope(|scope| {
        let mut dst_rem = dst;
        let mut src_rem = src;
        while !dst_rem.is_empty() {
            let take = chunk.min(dst_rem.len());
            let (d_head, d_tail) = dst_rem.split_at_mut(take);
            let (s_head, s_tail) = src_rem.split_at(take);
            dst_rem = d_tail;
            src_rem = s_tail;
            if dst_rem.is_empty() {
                d_head.copy_from_slice(s_head);
            } else {
                scope.spawn(move || d_head.copy_from_slice(s_head));
            }
        }
    });
}

fn pin_copy_threads() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(1, 8)
}

/// Cacheable page-locked host copy of a stacked level-table MoE layer's
/// `[gu_q, gu_scales, dn_q, dn_scales]` payloads for direct async PCIe DMA.
pub(crate) struct PinnedStackedExperts {
    allocation: PinnedHostAllocation,
    layout: PinnedStackedLayout,
}

impl PinnedStackedExperts {
    /// Copies `gate_up` and `down` table regions into default (cacheable)
    /// page-locked host memory when the Linux RAM safety cap permits and
    /// `MANTLE_PIN_EXPERTS != 0`. Returns `None` on non-Linux, when disabled,
    /// when pinning would breach the RAM floor, or when `cudaMallocHost` fails.
    pub(crate) fn try_new(
        gate_up: &Mat,
        down: &Mat,
        experts: usize,
        intermediate: usize,
        hidden: usize,
    ) -> Option<Self> {
        const OP: &str = "cudaMallocHost (pinned stacked experts)";
        if !pin_experts_enabled() {
            return None;
        }
        let gu_geo = stacked_pool_geometry(gate_up, experts, 2 * intermediate).ok()?;
        let dn_geo = stacked_pool_geometry(down, experts, hidden).ok()?;
        let gu_scale_bytes = gu_geo.expert_scale_elems.checked_mul(2)?;
        let dn_scale_bytes = dn_geo.expert_scale_elems.checked_mul(2)?;
        let layout = PinnedStackedLayout::compute(
            experts,
            gu_geo.expert_q_bytes,
            gu_scale_bytes,
            dn_geo.expert_q_bytes,
            dn_scale_bytes,
        )
        .ok()?;
        let gu_reg = table_mat_regions(gate_up).ok()?;
        let dn_reg = table_mat_regions(down).ok()?;
        if gu_reg.data.len() < layout.gu_q_len
            || gu_reg.scales.len() < layout.gu_s_len
            || dn_reg.data.len() < layout.dn_q_len
            || dn_reg.scales.len() < layout.dn_s_len
        {
            return None;
        }
        let request_bytes = u64::try_from(layout.total_bytes).ok()?;
        if !try_reserve_pinned_host_bytes(request_bytes) {
            return None;
        }
        let allocation = match PinnedHostAllocation::alloc_default(layout.total_bytes, OP) {
            Ok(alloc) => alloc,
            Err(_) => {
                release_pinned_host_bytes(request_bytes);
                return None;
            }
        };
        let threads = pin_copy_threads();
        // SAFETY: `allocation` owns `layout.total_bytes` live bytes and all
        // four regions are disjoint and bounded within `0..layout.total_bytes`.
        let dst = unsafe { std::slice::from_raw_parts_mut(allocation.ptr(), layout.total_bytes) };
        parallel_copy_slice(
            &mut dst[layout.gu_q_off..layout.gu_q_off + layout.gu_q_len],
            &gu_reg.data[..layout.gu_q_len],
            threads,
        );
        parallel_copy_slice(
            &mut dst[layout.gu_s_off..layout.gu_s_off + layout.gu_s_len],
            &gu_reg.scales[..layout.gu_s_len],
            threads,
        );
        parallel_copy_slice(
            &mut dst[layout.dn_q_off..layout.dn_q_off + layout.dn_q_len],
            &dn_reg.data[..layout.dn_q_len],
            threads,
        );
        parallel_copy_slice(
            &mut dst[layout.dn_s_off..layout.dn_s_off + layout.dn_s_len],
            &dn_reg.scales[..layout.dn_s_len],
            threads,
        );
        Some(Self { allocation, layout })
    }

    pub(crate) fn layout(&self) -> &PinnedStackedLayout {
        &self.layout
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.allocation.ptr().cast_const()
    }
}

impl Drop for PinnedStackedExperts {
    fn drop(&mut self) {
        if let Ok(bytes) = u64::try_from(self.layout.total_bytes) {
            release_pinned_host_bytes(bytes);
        }
    }
}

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

/// Bounded decode hot-expert pool over a level-table (`nq4`/`tq`) MoE layer's
/// experts, supporting both stacked and separate per-expert weight layouts.
///
/// Holds at most `cap` experts in fixed-stride quantised-data/scale buffers
/// while the descriptor table still covers every expert id, so the direct
/// single-token and small-batch kernels run unchanged over the hot experts
/// loaded at the moment: each resident expert maps to its own slot, and every
/// other descriptor aliases slot 0 (a valid weight slice whose route weight is
/// zeroed by the caller). Multi-token prefill streams through the shared
/// [`super::TablePrefillArena`] without touching or evicting this pool.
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

    /// Individual device buffer byte sizes
    /// `[gate.q, gate.scales, gate.desc, up.q, up.scales, up.desc, down.q, down.scales, down.desc, resident_mask]`
    /// allocated for a separate-expert pool of `cap` experts.
    pub(crate) fn planned_separate_buffer_sizes(
        gates: &[&Mat],
        ups: &[&Mat],
        downs: &[&Mat],
        intermediate: usize,
        hidden: usize,
        cap: usize,
    ) -> Result<[usize; 10], CudaError> {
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
        let role_sizes = |geo: &SeparatePoolGeometry| -> Result<(usize, usize), CudaError> {
            let q = cap
                .checked_mul(geo.slot_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert pool overflows"))?;
            let s = cap
                .checked_mul(geo.slot_scale_elems)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| CudaError::invalid(OP, "expert scale pool overflows"))?;
            Ok((q, s))
        };
        let (gq, gs) = role_sizes(&gate)?;
        let (uq, us) = role_sizes(&up)?;
        let (dq, ds) = role_sizes(&down)?;
        Ok([gq, gs, desc, uq, us, desc, dq, ds, desc, experts])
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
        let bufs =
            Self::planned_separate_buffer_sizes(gates, ups, downs, intermediate, hidden, cap)?;
        bufs.into_iter()
            .try_fold(0usize, |acc, b| acc.checked_add(b))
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

    /// True when the pool holds a loaded decode hot set rather than its
    /// unseeded initial state.
    pub fn is_hot(&self) -> bool {
        !self.aligned
    }

    pub fn is_resident(&self, expert: usize) -> bool {
        self.resident.contains(&expert)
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

/// Enqueues `(dst_off, src_off, len)` transfers for one role's `(q, scales)`
/// buffers from a pinned staging slab onto `stream`.
fn upload_role_ops(
    stream: &CopyStream,
    dst_q: &DeviceBuffer,
    dst_s: &DeviceBuffer,
    stage_ptr: *const u8,
    q_ops: &[(usize, usize, usize)],
    s_ops: &[(usize, usize, usize)],
) -> Result<(), CudaError> {
    for &(dst_off, src_off, len) in q_ops {
        // SAFETY: callers validate `src_off + len <= stage.len` and keep `stage` pinned.
        let src = unsafe { stage_ptr.add(src_off) };
        stream.upload_u8_at(dst_q, dst_off, src, len)?;
    }
    for &(dst_off, src_off, len) in s_ops {
        // SAFETY: callers validate `src_off + len <= stage.len` and keep `stage` pinned.
        let src = unsafe { stage_ptr.add(src_off) };
        stream.upload_u16_at(dst_s, dst_off, src, len)?;
    }
    Ok(())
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
        upload_role_ops(
            &self.copy_stream,
            &gu_mat.q,
            &gu_mat.scales,
            stage_ptr,
            &self.gu_q_ops,
            &self.gu_s_ops,
        )?;
        upload_role_ops(
            &self.copy_stream,
            &dn_mat.q,
            &dn_mat.scales,
            stage_ptr,
            &self.dn_q_ops,
            &self.dn_s_ops,
        )?;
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

/// Shared single-token PCIe DMA staging pool for executing cold Mistral 5
/// Latent Shortcut MoE experts (`w1 -> clamped_relu2 -> w2`) on the GPU.
///
/// Uses [`TableExpertMatrix::matvec`] (`mantleCudaQuantMatVecTableF32`), which
/// applies block-64 RHT in registers for `tc2`/`tc3` formats on both `w1` and
/// `w2`.
pub struct TableColdLatentStage {
    w1: TableExpertMatrix,
    w2: TableExpertMatrix,
    w1_geo: StackedPoolGeometry,
    w2_geo: StackedPoolGeometry,
    experts: usize,
    expert_hidden: usize,
    latent: usize,
    cap: usize,
    copy_stream: CopyStream,
    stage: PinnedByteBuffer,
    h2d_done: AsyncEvent,
    compute_done: AsyncEvent,
    h2d_pending: bool,
    compute_pending: bool,
    w1_q_ops: Vec<(usize, usize, usize)>,
    w1_s_ops: Vec<(usize, usize, usize)>,
    w2_q_ops: Vec<(usize, usize, usize)>,
    w2_s_ops: Vec<(usize, usize, usize)>,
}

impl Drop for TableColdLatentStage {
    fn drop(&mut self) {
        if self.h2d_pending {
            let _ = self.h2d_done.synchronize();
        }
        if self.compute_pending {
            let _ = self.compute_done.synchronize();
        }
    }
}

impl TableColdLatentStage {
    /// Allocates a cold-expert staging pool for stacked level-table Latent MoE
    /// matrices `w1: [experts * expert_hidden, latent]` and
    /// `w2: [experts * latent, expert_hidden]`.
    pub fn new_stacked(
        cuda: &Cuda,
        w1: &Mat,
        w2: &Mat,
        experts: usize,
        expert_hidden: usize,
        latent: usize,
        cap: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TableColdLatentStage::new_stacked";
        if experts == 0 || expert_hidden == 0 || latent == 0 || cap == 0 || cap > experts {
            return Err(CudaError::invalid(
                OP,
                "invalid cold latent expert stage shape",
            ));
        }
        let (w1_mat, w1_geo) =
            TableExpertMatrix::pool_stacked(cuda, w1, experts, expert_hidden, cap)?;
        let (w2_mat, w2_geo) = TableExpertMatrix::pool_stacked(cuda, w2, experts, latent, cap)?;
        let per_expert_bytes = w1_geo
            .expert_q_bytes
            .saturating_add(w1_geo.expert_scale_elems.saturating_mul(2))
            .saturating_add(w2_geo.expert_q_bytes)
            .saturating_add(w2_geo.expert_scale_elems.saturating_mul(2));
        let stage_bytes = cap
            .checked_mul(per_expert_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| CudaError::invalid(OP, "cold latent stage pinned size overflows"))?;
        Ok(Self {
            w1: w1_mat,
            w2: w2_mat,
            w1_geo,
            w2_geo,
            experts,
            expert_hidden,
            latent,
            cap,
            copy_stream: CopyStream::new()?,
            stage: PinnedByteBuffer::alloc(stage_bytes)?,
            h2d_done: AsyncEvent::new()?,
            compute_done: AsyncEvent::new()?,
            h2d_pending: false,
            compute_pending: false,
            w1_q_ops: Vec::with_capacity(cap),
            w1_s_ops: Vec::with_capacity(cap),
            w2_q_ops: Vec::with_capacity(cap),
            w2_s_ops: Vec::with_capacity(cap),
        })
    }

    /// True when this stage matches the stacked latent layer's geometry and
    /// can hold at least `need_slots` active experts.
    pub fn matches_stacked(
        &self,
        w1: &Mat,
        w2: &Mat,
        experts: usize,
        expert_hidden: usize,
        latent: usize,
        need_slots: usize,
    ) -> bool {
        if self.experts != experts
            || self.expert_hidden != expert_hidden
            || self.latent != latent
            || need_slots > self.cap
        {
            return false;
        }
        let Ok(g1) = stacked_pool_geometry(w1, experts, expert_hidden) else {
            return false;
        };
        let Ok(g2) = stacked_pool_geometry(w2, experts, latent) else {
            return false;
        };
        g1.expert_q_bytes == self.w1_geo.expert_q_bytes
            && g1.expert_scale_elems == self.w1_geo.expert_scale_elems
            && g1.format == self.w1_geo.format
            && g2.expert_q_bytes == self.w2_geo.expert_q_bytes
            && g2.expert_scale_elems == self.w2_geo.expert_scale_elems
            && g2.format == self.w2_geo.format
    }

    /// Stages `cold_experts` via coalesced pinned async DMA and writes their
    /// weighted `w2(clamped_relu2(w1(lat_in)))` sum into `lat_acc`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_latent(
        &mut self,
        cuda: &Cuda,
        w1: &Mat,
        w2: &Mat,
        cold_experts: &[usize],
        cold_weights: &[f32],
        lat_in: &DeviceBuffer,
        lat_acc: &mut DeviceBuffer,
        lat_ex: &mut DeviceBuffer,
        expert_act: &mut DeviceBuffer,
        clamp_scale: f32,
    ) -> Result<(), CudaError> {
        const OP: &str = "TableColdLatentStage::run_cold_latent";
        let m = cold_experts.len();
        if m == 0 {
            return crate::scale_f32_in_place(cuda, lat_acc, 0.0);
        }
        if m != cold_weights.len() || m > self.cap {
            return Err(CudaError::invalid(
                OP,
                "cold latent expert count exceeds staging capacity",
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
        self.w1_q_ops.clear();
        self.w1_s_ops.clear();
        self.w2_q_ops.clear();
        self.w2_s_ops.clear();
        let mut cursor = 0usize;
        {
            let stage_slice = self.stage.as_mut_slice();
            TableExpertMatrix::pack_runs_into_stage(
                w1,
                &self.w1_geo,
                &runs,
                stage_slice,
                &mut cursor,
                &mut self.w1_q_ops,
                &mut self.w1_s_ops,
            )?;
            TableExpertMatrix::pack_runs_into_stage(
                w2,
                &self.w2_geo,
                &runs,
                stage_slice,
                &mut cursor,
                &mut self.w2_q_ops,
                &mut self.w2_s_ops,
            )?;
        }
        if self.compute_pending {
            self.compute_done.wait_on(self.copy_stream.raw)?;
        }
        let stage_ptr = self.stage.as_ptr();
        upload_role_ops(
            &self.copy_stream,
            &self.w1.q,
            &self.w1.scales,
            stage_ptr,
            &self.w1_q_ops,
            &self.w1_s_ops,
        )?;
        upload_role_ops(
            &self.copy_stream,
            &self.w2.q,
            &self.w2.scales,
            stage_ptr,
            &self.w2_q_ops,
            &self.w2_s_ops,
        )?;
        self.h2d_done.record(self.copy_stream.raw)?;
        self.h2d_pending = true;

        // Zero `lat_acc` on the compute stream while PCIe DMA fills the slots.
        crate::scale_f32_in_place(cuda, lat_acc, 0.0)?;
        self.h2d_done.wait_on(cuda.stream)?;
        for (slot, &w) in cold_weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            self.w1.matvec(cuda, slot, lat_in, expert_act)?;
            crate::mistral5::clamped_relu2_in_place(
                cuda,
                expert_act,
                self.expert_hidden,
                clamp_scale,
            )?;
            self.w2.matvec(cuda, slot, expert_act, lat_ex)?;
            crate::mistral5::weighted_accum_f32(cuda, lat_acc, lat_ex, w, self.latent)?;
        }
        self.compute_done.record(cuda.stream)?;
        self.compute_pending = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_copy_slice_matches_across_sizes_and_thread_counts() {
        for &len in &[0usize, 17, 4096, (4 << 20) + 123, (9 << 20) + 7] {
            let src: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
                .collect();
            for &threads in &[1usize, 2, 4, 8] {
                let mut dst = vec![0xA5u8; len];
                parallel_copy_slice(&mut dst, &src, threads);
                assert_eq!(dst, src, "mismatch for len={len}, threads={threads}");
            }
        }
    }
}
