//! Level-table expert matrices, layouts and pool geometry.

use super::{TableGateUpLayout, combine_format_hints, contiguous_runs};
use crate::ffi;
use crate::{Cuda, CudaError, DeviceBuffer, TableFormat};
use mantle_engine::model::Mat;

/// Extracted regions and geometry of a level-table (`nq4` / `tq`) matrix.
pub(crate) struct TableMatRegions<'a> {
    pub(crate) format: TableFormat,
    pub(crate) cols: usize,
    pub(crate) blocks_per_row: usize,
    pub(crate) groups_per_row: usize,
    pub(crate) scales: &'a [u8],
    pub(crate) data: &'a [u8],
}

pub(super) fn align64(value: usize) -> Result<usize, CudaError> {
    value
        .checked_add(63)
        .map(|v| v & !63)
        .ok_or_else(|| CudaError::invalid("table experts", "byte offset overflows usize"))
}

/// Splits a raw `nq4`/`tq` [`Mat`] into its bf16 scale bytes and packed index
/// bytes after validating the payload length.
pub(crate) fn table_mat_regions<'a>(mat: &'a Mat) -> Result<TableMatRegions<'a>, CudaError> {
    const OP: &str = "table_mat_regions";
    let format = TableFormat::for_dtype(mat.dtype)
        .ok_or_else(|| CudaError::invalid(OP, format!("dtype {} is not nq4 or tq", mat.dtype)))?;
    if !format.group_valid() {
        return Err(CudaError::invalid(
            OP,
            format!("unsupported level-table group {}", format.group()),
        ));
    }
    if mat.rows == 0 || mat.cols == 0 {
        return Err(CudaError::invalid(OP, "empty level-table matrix"));
    }
    let blocks_per_row = mat
        .cols
        .checked_add(31)
        .ok_or_else(|| CudaError::invalid(OP, "block count overflows"))?
        / 32;
    let groups_per_row = mat.cols.div_ceil(format.group());
    let scale_bytes = mat
        .rows
        .checked_mul(groups_per_row)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| CudaError::invalid(OP, "table scale size overflows"))?;
    let data_bytes = format
        .data_bytes(mat.rows, blocks_per_row)
        .ok_or_else(|| CudaError::invalid(OP, "table data size overflows"))?;
    let data_off = align64(scale_bytes)?;
    let end = data_off
        .checked_add(data_bytes)
        .ok_or_else(|| CudaError::invalid(OP, "table payload overflows"))?;
    let raw = mat.raw();
    if end > raw.len() {
        return Err(CudaError::invalid(
            OP,
            format!("table payload {} bytes, layout needs {end}", raw.len()),
        ));
    }
    Ok(TableMatRegions {
        format,
        cols: mat.cols,
        blocks_per_row,
        groups_per_row,
        scales: &raw[..scale_bytes],
        data: &raw[data_off..end],
    })
}

pub(super) fn encode_descs(descs: &[ffi::QuantTableExpertDesc]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(descs));
    for d in descs {
        bytes.extend_from_slice(&d.q_off.to_le_bytes());
        bytes.extend_from_slice(&d.scale_off.to_le_bytes());
        bytes.extend_from_slice(&d.groups_per_row.to_le_bytes());
        bytes.extend_from_slice(&d.gshift.to_le_bytes());
        bytes.extend_from_slice(&d.format.to_le_bytes());
        bytes.extend_from_slice(&d.pad.to_le_bytes());
    }
    bytes
}

/// Device-resident level-table (`nq4`/`tq`) weight pool for one expert role
/// across all experts in a layer, indexed on the device with zero host sync.
pub struct TableExpertMatrix {
    pub(super) q: DeviceBuffer,
    pub(super) scales: DeviceBuffer,
    pub(super) desc: DeviceBuffer,
    pub(super) host_descs: Vec<ffi::QuantTableExpertDesc>,
    pub(super) experts: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) uniform_format: Option<TableFormat>,
    pub(super) wants_rht64: bool,
}

impl TableExpertMatrix {
    /// Plans `(bytes, tensor_count)` for [`Self::from_separate`].
    pub(crate) fn planned_separate_bytes(mats: &[&Mat]) -> Result<(usize, usize), CudaError> {
        const OP: &str = "TableExpertMatrix::planned_separate_bytes";
        if mats.is_empty() {
            return Err(CudaError::invalid(OP, "empty expert list"));
        }
        let mut total_q = 0usize;
        let mut total_scales = 0usize;
        let (rows, cols) = (mats[0].rows, mats[0].cols);
        let mut first_rht64: Option<bool> = None;
        for mat in mats {
            if mat.rows != rows || mat.cols != cols {
                return Err(CudaError::invalid(OP, "expert matrix shape mismatch"));
            }
            let reg = table_mat_regions(mat)?;
            if let Some(want) = first_rht64 {
                if reg.format.wants_rht64() != want {
                    return Err(CudaError::invalid(
                        OP,
                        "cannot mix tc* (RHT-64) and spatial experts in one table pool",
                    ));
                }
            } else {
                first_rht64 = Some(reg.format.wants_rht64());
            }
            let q_off = align64(total_q)?;
            total_q = q_off
                .checked_add(reg.data.len())
                .ok_or_else(|| CudaError::invalid(OP, "packed expert pool overflows"))?;
            total_scales = total_scales
                .checked_add(reg.scales.len())
                .ok_or_else(|| CudaError::invalid(OP, "expert scale pool overflows"))?;
        }
        let desc_bytes = mats.len() * std::mem::size_of::<ffi::QuantTableExpertDesc>();
        Ok((total_q + total_scales + desc_bytes, 3))
    }

    /// Plans `(bytes, tensor_count)` for [`Self::from_stacked`].
    pub(crate) fn planned_stacked_bytes(
        mat: &Mat,
        experts: usize,
        rows_per_expert: usize,
    ) -> Result<(usize, usize), CudaError> {
        const OP: &str = "TableExpertMatrix::planned_stacked_bytes";
        if experts == 0 || rows_per_expert == 0 || mat.rows != experts * rows_per_expert {
            return Err(CudaError::invalid(OP, "stacked expert shape mismatch"));
        }
        let reg = table_mat_regions(mat)?;
        let desc_bytes = experts * std::mem::size_of::<ffi::QuantTableExpertDesc>();
        Ok((reg.data.len() + reg.scales.len() + desc_bytes, 3))
    }

    /// Packs separate per-expert `nq4`/`tq` matrices into shared device buffers.
    pub fn from_separate(cuda: &Cuda, mats: &[&Mat]) -> Result<Self, CudaError> {
        const OP: &str = "TableExpertMatrix::from_separate";
        if mats.is_empty() {
            return Err(CudaError::invalid(OP, "empty expert list"));
        }
        let (rows, cols) = (mats[0].rows, mats[0].cols);
        let mut total_q = 0usize;
        let mut total_scale_elems = 0usize;
        let mut descs = Vec::with_capacity(mats.len());
        let mut chunks: Vec<(usize, usize, &[u8], &[u8])> = Vec::with_capacity(mats.len());
        let mut uniform_format: Option<TableFormat> = None;
        let mut mixed_format = false;
        let mut wants_rht64: Option<bool> = None;

        for mat in mats {
            if mat.rows != rows || mat.cols != cols {
                return Err(CudaError::invalid(OP, "expert matrix shape mismatch"));
            }
            let reg = table_mat_regions(mat)?;
            if let Some(prev_rht) = wants_rht64 {
                if reg.format.wants_rht64() != prev_rht {
                    return Err(CudaError::invalid(
                        OP,
                        "cannot mix tc* (RHT-64) and spatial experts in one table pool",
                    ));
                }
            } else {
                wants_rht64 = Some(reg.format.wants_rht64());
            }
            match uniform_format {
                None => uniform_format = Some(reg.format),
                Some(prev) if prev != reg.format => mixed_format = true,
                _ => {}
            }
            let q_off = align64(total_q)?;
            total_q = q_off
                .checked_add(reg.data.len())
                .ok_or_else(|| CudaError::invalid(OP, "packed expert pool overflows"))?;
            let scale_off = total_scale_elems;
            let scale_elems = reg.scales.len() / 2;
            total_scale_elems = scale_off
                .checked_add(scale_elems)
                .ok_or_else(|| CudaError::invalid(OP, "expert scale pool overflows"))?;
            descs.push(ffi::QuantTableExpertDesc {
                q_off: q_off as u64,
                scale_off: scale_off as u64,
                groups_per_row: reg.groups_per_row as i32,
                gshift: (reg.format.group() >> 5).trailing_zeros() as i32,
                format: reg.format.code(),
                pad: 0,
            });
            chunks.push((q_off, scale_off, reg.data, reg.scales));
        }

        let q = cuda.alloc_u8(total_q)?;
        let scales = cuda.alloc_f16(total_scale_elems)?;
        for (q_off, scale_off, data, scale_bytes) in chunks {
            q.upload_bytes_at(cuda, q_off, data)?;
            scales.upload_bytes_at(cuda, scale_off, scale_bytes)?;
        }
        let desc_bytes = encode_descs(&descs);
        let desc = cuda.alloc_u8(desc_bytes.len())?;
        desc.upload_bytes(cuda, &desc_bytes)?;
        Ok(Self {
            q,
            scales,
            desc,
            host_descs: descs,
            experts: mats.len(),
            rows,
            cols,
            uniform_format: if mixed_format { None } else { uniform_format },
            wants_rht64: wants_rht64.unwrap_or(false),
        })
    }

    /// Uploads one stacked `[experts * rows_per_expert, cols]` level-table matrix.
    pub fn from_stacked(
        cuda: &Cuda,
        mat: &Mat,
        experts: usize,
        rows_per_expert: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TableExpertMatrix::from_stacked";
        if experts == 0 || rows_per_expert == 0 || mat.rows != experts * rows_per_expert {
            return Err(CudaError::invalid(OP, "stacked expert shape mismatch"));
        }
        let reg = table_mat_regions(mat)?;
        let expert_q_bytes = reg
            .format
            .data_bytes(rows_per_expert, reg.blocks_per_row)
            .ok_or_else(|| CudaError::invalid(OP, "expert data size overflows"))?;
        let expert_scale_elems = rows_per_expert * reg.groups_per_row;
        let gshift = (reg.format.group() >> 5).trailing_zeros() as i32;
        let format_code = reg.format.code();
        let descs: Vec<ffi::QuantTableExpertDesc> = (0..experts)
            .map(|e| ffi::QuantTableExpertDesc {
                q_off: (e * expert_q_bytes) as u64,
                scale_off: (e * expert_scale_elems) as u64,
                groups_per_row: reg.groups_per_row as i32,
                gshift,
                format: format_code,
                pad: 0,
            })
            .collect();

        let q = cuda.alloc_u8(reg.data.len())?;
        q.upload_bytes_at(cuda, 0, reg.data)?;
        let scales = cuda.alloc_f16(reg.scales.len() / 2)?;
        scales.upload_bytes_at(cuda, 0, reg.scales)?;
        let desc_bytes = encode_descs(&descs);
        let desc = cuda.alloc_u8(desc_bytes.len())?;
        desc.upload_bytes(cuda, &desc_bytes)?;
        Ok(Self {
            q,
            scales,
            desc,
            host_descs: descs,
            experts,
            rows: rows_per_expert,
            cols: reg.cols,
            uniform_format: Some(reg.format),
            wants_rht64: reg.format.wants_rht64(),
        })
    }

    pub(crate) fn format_hint(&self) -> i32 {
        self.uniform_format.map_or(-1, TableFormat::code)
    }

    pub(crate) fn wants_rht64(&self) -> bool {
        self.wants_rht64
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn byte_len(&self) -> usize {
        self.q.byte_len() + self.scales.byte_len() + self.desc.byte_len()
    }

    /// `y = W[expert] * x` using the exact table F32 matvec kernel (which
    /// applies block-64 RHT in registers for `tc2`/`tc3` formats).
    pub fn matvec(
        &self,
        cuda: &Cuda,
        expert: usize,
        x: &DeviceBuffer,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertMatrix::matvec";
        let d = self.host_descs.get(expert).ok_or_else(|| {
            CudaError::invalid(OP, format!("expert {expert} outside {}", self.experts))
        })?;
        if x.dtype() != crate::DType::F32 || x.len() < self.cols {
            return Err(CudaError::invalid(
                OP,
                format!("x must hold {} f32 values", self.cols),
            ));
        }
        if y.dtype() != crate::DType::F32 || y.len() < self.rows {
            return Err(CudaError::invalid(
                OP,
                format!("y must hold {} f32 values", self.rows),
            ));
        }
        let group = 32usize
            .checked_shl(d.gshift as u32)
            .ok_or_else(|| CudaError::invalid(OP, "table group shift overflows"))?;
        let blocks_per_row = self.cols.div_ceil(32);
        let q_off = usize::try_from(d.q_off)
            .map_err(|_| CudaError::invalid(OP, "table q_off overflows usize"))?;
        let scale_off = usize::try_from(d.scale_off)
            .map_err(|_| CudaError::invalid(OP, "table scale_off overflows usize"))?;
        // SAFETY: `d` was built from verified expert bounds inside `self.q` and
        // `self.scales`, and `x`/`y` lengths were checked above.
        let status = unsafe {
            let q_ptr = self.q.u8_const(OP)?.add(q_off);
            let s_ptr = self.scales.u16_const(OP)?.add(scale_off);
            ffi::mantleCudaQuantMatVecTableF32(
                q_ptr,
                s_ptr,
                d.format,
                crate::dim(OP, "group", group)?,
                x.f32_const(OP)?,
                y.f32_ptr(OP)?,
                crate::dim(OP, "rows", self.rows)?,
                crate::dim(OP, "blocks_per_row", blocks_per_row)?,
                crate::dim(OP, "cols", self.cols)?,
                cuda.stream,
            )
        };
        crate::check(status, OP)
    }

    pub(super) fn as_ptrs(&self, op: &'static str) -> Result<TableMatrixPtrs, CudaError> {
        Ok(TableMatrixPtrs {
            q: self.q.u8_const(op)?,
            scales: self.scales.u16_const(op)?,
            desc: self.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
            format_hint: self.format_hint(),
            wants_rht64: self.wants_rht64(),
        })
    }
}

/// Borrowed raw device pointers and format metadata for one level-table expert
/// weight role (`gate`, `up`, `gate_up`, or `down`).
///
/// Allows grouped launch helpers to operate identically over persistent
/// [`TableExpertMatrix`] buffers and sub-allocated [`TablePrefillArena`] banks.
#[derive(Clone, Copy)]
pub(super) struct TableMatrixPtrs {
    pub(super) q: *const u8,
    pub(super) scales: *const u16,
    pub(super) desc: *const ffi::QuantTableExpertDesc,
    pub(super) format_hint: i32,
    pub(super) wants_rht64: bool,
}

/// Borrowed raw device pointer layout for a routed MoE block's expert matrices.
#[derive(Clone, Copy)]
pub(super) enum TableLayoutPtrs {
    Separate {
        gate: TableMatrixPtrs,
        up: TableMatrixPtrs,
        down: TableMatrixPtrs,
    },
    Stacked {
        gate_up: TableMatrixPtrs,
        down: TableMatrixPtrs,
        layout: TableGateUpLayout,
    },
}

impl TableLayoutPtrs {
    pub(super) fn gate_up_format_hint(&self) -> i32 {
        match self {
            Self::Separate { gate, up, .. } => {
                combine_format_hints(gate.format_hint, up.format_hint)
            }
            Self::Stacked { gate_up, .. } => gate_up.format_hint,
        }
    }

    pub(super) fn down_format_hint(&self) -> i32 {
        match self {
            Self::Separate { down, .. } | Self::Stacked { down, .. } => down.format_hint,
        }
    }

    pub(super) fn is_separate(&self) -> bool {
        matches!(self, Self::Separate { .. })
    }
}

/// Level-table expert matrices for a routed MoE block.
pub enum TableExpertLayout {
    Separate {
        gate: TableExpertMatrix,
        up: TableExpertMatrix,
        down: TableExpertMatrix,
    },
    Stacked {
        gate_up: TableExpertMatrix,
        down: TableExpertMatrix,
        layout: TableGateUpLayout,
    },
}

impl TableExpertLayout {
    pub(super) fn as_ptrs(&self, op: &'static str) -> Result<TableLayoutPtrs, CudaError> {
        match self {
            Self::Separate { gate, up, down } => Ok(TableLayoutPtrs::Separate {
                gate: gate.as_ptrs(op)?,
                up: up.as_ptrs(op)?,
                down: down.as_ptrs(op)?,
            }),
            Self::Stacked {
                gate_up,
                down,
                layout,
            } => Ok(TableLayoutPtrs::Stacked {
                gate_up: gate_up.as_ptrs(op)?,
                down: down.as_ptrs(op)?,
                layout: *layout,
            }),
        }
    }

    pub fn experts(&self) -> usize {
        match self {
            Self::Separate { down, .. } | Self::Stacked { down, .. } => down.experts(),
        }
    }

    pub fn intermediate(&self) -> usize {
        match self {
            Self::Separate { down, .. } | Self::Stacked { down, .. } => down.cols(),
        }
    }

    pub fn hidden(&self) -> usize {
        match self {
            Self::Separate { down, .. } | Self::Stacked { down, .. } => down.rows(),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Separate { gate, up, down } => gate.byte_len() + up.byte_len() + down.byte_len(),
            Self::Stacked { gate_up, down, .. } => gate_up.byte_len() + down.byte_len(),
        }
    }

    pub(crate) fn gate_up_format_hint(&self) -> i32 {
        match self {
            Self::Separate { gate, up, .. } => {
                combine_format_hints(gate.format_hint(), up.format_hint())
            }
            Self::Stacked { gate_up, .. } => gate_up.format_hint(),
        }
    }

    pub(crate) fn gate_up_wants_rht64(&self) -> bool {
        match self {
            Self::Separate { gate, up, .. } => gate.wants_rht64() || up.wants_rht64(),
            Self::Stacked { gate_up, .. } => gate_up.wants_rht64(),
        }
    }

    pub(crate) fn down_wants_rht64(&self) -> bool {
        match self {
            Self::Separate { down, .. } | Self::Stacked { down, .. } => down.wants_rht64(),
        }
    }
}

/// Geometry of one stacked level-table matrix when its experts are split
/// across fixed-size slots of a device pool.
pub(super) struct StackedPoolGeometry {
    pub(super) expert_q_bytes: usize,
    pub(super) expert_scale_elems: usize,
    pub(super) groups_per_row: usize,
    pub(super) gshift: i32,
    pub(super) format: TableFormat,
    pub(super) cols: usize,
}

pub(super) fn stacked_pool_geometry(
    mat: &Mat,
    experts: usize,
    rows_per_expert: usize,
) -> Result<StackedPoolGeometry, CudaError> {
    const OP: &str = "stacked_pool_geometry";
    let reg = table_mat_regions(mat)?;
    if experts == 0 || rows_per_expert == 0 || mat.rows != experts * rows_per_expert {
        return Err(CudaError::invalid(OP, "stacked expert shape mismatch"));
    }
    let expert_q_bytes = reg
        .format
        .data_bytes(rows_per_expert, reg.blocks_per_row)
        .ok_or_else(|| CudaError::invalid(OP, "expert data size overflows"))?;
    Ok(StackedPoolGeometry {
        expert_q_bytes,
        expert_scale_elems: rows_per_expert * reg.groups_per_row,
        groups_per_row: reg.groups_per_row,
        gshift: (reg.format.group() >> 5).trailing_zeros() as i32,
        format: reg.format,
        cols: reg.cols,
    })
}

pub(super) fn pool_expert_desc(
    geo: &StackedPoolGeometry,
    slot: usize,
) -> ffi::QuantTableExpertDesc {
    ffi::QuantTableExpertDesc {
        q_off: (slot * geo.expert_q_bytes) as u64,
        scale_off: (slot * geo.expert_scale_elems) as u64,
        groups_per_row: geo.groups_per_row as i32,
        gshift: geo.gshift,
        format: geo.format.code(),
        pad: 0,
    }
}

/// Per-expert level-table descriptor parameters for a separate-expert pool.
pub(super) struct SeparateExpertMeta {
    pub(super) groups_per_row: i32,
    pub(super) gshift: i32,
    pub(super) format: i32,
}

/// Geometry of one separate-expert level-table matrix role (`gate`, `up`, or
/// `down`) when its experts are split across fixed-size slots of a device pool.
pub(super) struct SeparatePoolGeometry {
    pub(super) slot_q_bytes: usize,
    pub(super) slot_scale_elems: usize,
    pub(super) per_expert: Vec<SeparateExpertMeta>,
    pub(super) cols: usize,
    pub(super) uniform_format: Option<TableFormat>,
    pub(super) wants_rht64: bool,
}

pub(super) fn separate_pool_geometry(
    mats: &[&Mat],
    expected_rows: usize,
    expected_cols: usize,
) -> Result<SeparatePoolGeometry, CudaError> {
    const OP: &str = "separate_pool_geometry";
    if mats.is_empty() || expected_rows == 0 || expected_cols == 0 {
        return Err(CudaError::invalid(OP, "separate expert shape mismatch"));
    }
    let mut max_q_bytes = 0usize;
    let mut max_scale_elems = 0usize;
    let mut per_expert = Vec::with_capacity(mats.len());
    let mut uniform_format: Option<TableFormat> = None;
    let mut mixed_format = false;
    let mut wants_rht64: Option<bool> = None;
    for mat in mats {
        if mat.rows != expected_rows || mat.cols != expected_cols {
            return Err(CudaError::invalid(OP, "separate expert shape mismatch"));
        }
        let reg = table_mat_regions(mat)?;
        if let Some(prev_rht) = wants_rht64 {
            if reg.format.wants_rht64() != prev_rht {
                return Err(CudaError::invalid(
                    OP,
                    "cannot mix tc* (RHT-64) and spatial experts in one table pool",
                ));
            }
        } else {
            wants_rht64 = Some(reg.format.wants_rht64());
        }
        match uniform_format {
            None => uniform_format = Some(reg.format),
            Some(prev) if prev != reg.format => mixed_format = true,
            _ => {}
        }
        max_q_bytes = max_q_bytes.max(reg.data.len());
        max_scale_elems = max_scale_elems.max(reg.scales.len() / 2);
        per_expert.push(SeparateExpertMeta {
            groups_per_row: reg.groups_per_row as i32,
            gshift: (reg.format.group() >> 5).trailing_zeros() as i32,
            format: reg.format.code(),
        });
    }
    Ok(SeparatePoolGeometry {
        slot_q_bytes: align64(max_q_bytes)?,
        slot_scale_elems: max_scale_elems,
        per_expert,
        cols: expected_cols,
        uniform_format: if mixed_format { None } else { uniform_format },
        wants_rht64: wants_rht64.unwrap_or(false),
    })
}

pub(super) fn separate_pool_desc(
    geo: &SeparatePoolGeometry,
    expert: usize,
    slot: usize,
) -> ffi::QuantTableExpertDesc {
    let meta = &geo.per_expert[expert];
    ffi::QuantTableExpertDesc {
        q_off: (slot * geo.slot_q_bytes) as u64,
        scale_off: (slot * geo.slot_scale_elems) as u64,
        groups_per_row: meta.groups_per_row,
        gshift: meta.gshift,
        format: meta.format,
        pad: 0,
    }
}

pub(super) enum PoolGeometry {
    Stacked {
        gu: StackedPoolGeometry,
        dn: StackedPoolGeometry,
    },
    Separate {
        gate: SeparatePoolGeometry,
        up: SeparatePoolGeometry,
        down: SeparatePoolGeometry,
    },
}

impl TableExpertMatrix {
    pub(super) fn pool_stacked(
        cuda: &Cuda,
        mat: &Mat,
        experts: usize,
        rows_per_expert: usize,
        cap: usize,
    ) -> Result<(Self, StackedPoolGeometry), CudaError> {
        const OP: &str = "TableExpertMatrix::pool_stacked";
        if cap == 0 || cap > experts {
            return Err(CudaError::invalid(
                OP,
                format!("pool caps at {cap} of {experts} experts"),
            ));
        }
        let geo = stacked_pool_geometry(mat, experts, rows_per_expert)?;
        let descs: Vec<ffi::QuantTableExpertDesc> = (0..experts)
            .map(|e| pool_expert_desc(&geo, e % cap))
            .collect();
        let desc_bytes = encode_descs(&descs);
        let q = cuda.alloc_u8(
            cap.checked_mul(geo.expert_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert pool overflows"))?,
        )?;
        let scales = cuda.alloc_f16(
            cap.checked_mul(geo.expert_scale_elems)
                .ok_or_else(|| CudaError::invalid(OP, "expert scale pool overflows"))?,
        )?;
        let desc = cuda.alloc_u8(desc_bytes.len())?;
        desc.upload_bytes(cuda, &desc_bytes)?;
        Ok((
            Self {
                q,
                scales,
                desc,
                host_descs: descs,
                experts,
                rows: rows_per_expert,
                cols: geo.cols,
                uniform_format: Some(geo.format),
                wants_rht64: geo.format.wants_rht64(),
            },
            geo,
        ))
    }

    /// Copies each `(expert, slot)` pair out of a stacked matrix into this
    /// pool's buffers, coalescing contiguous `(expert, slot)` runs into single
    /// slab transfers on `cuda.stream`.
    pub(super) fn pool_load(
        &self,
        cuda: &Cuda,
        mat: &Mat,
        geo: &StackedPoolGeometry,
        pairs: &[(usize, usize)],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertMatrix::pool_load";
        let reg = table_mat_regions(mat)?;
        let scale_bytes = geo
            .expert_scale_elems
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "expert scale size overflows"))?;
        for (e0, s0, count) in contiguous_runs(pairs) {
            let q_len = count
                .checked_mul(geo.expert_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert run data size overflows"))?;
            let s_len = count
                .checked_mul(scale_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert run scale size overflows"))?;
            let q_start = e0
                .checked_mul(geo.expert_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert data offset overflows"))?;
            let s_start = e0
                .checked_mul(scale_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert scale offset overflows"))?;
            let q_end = q_start
                .checked_add(q_len)
                .ok_or_else(|| CudaError::invalid(OP, "expert data end overflows"))?;
            let s_end = s_start
                .checked_add(s_len)
                .ok_or_else(|| CudaError::invalid(OP, "expert scale end overflows"))?;
            let q_slice = reg
                .data
                .get(q_start..q_end)
                .ok_or_else(|| CudaError::invalid(OP, "expert data outside the matrix"))?;
            let s_slice = reg
                .scales
                .get(s_start..s_end)
                .ok_or_else(|| CudaError::invalid(OP, "expert scales outside the matrix"))?;
            self.q
                .upload_bytes_at(cuda, s0 * geo.expert_q_bytes, q_slice)?;
            self.scales
                .upload_bytes_at(cuda, s0 * geo.expert_scale_elems, s_slice)?;
        }
        Ok(())
    }

    /// Packs `runs` of `(expert_start, slot_start, count)` from `mat` into
    /// `stage_slice` starting at `*cursor`, appending `(dst_off, stage_off, len)`
    /// records for `q` (byte offsets) and `scales` (u16 element offsets).
    pub(super) fn pack_runs_into_stage(
        mat: &Mat,
        geo: &StackedPoolGeometry,
        runs: &[(usize, usize, usize)],
        stage_slice: &mut [u8],
        cursor: &mut usize,
        q_ops: &mut Vec<(usize, usize, usize)>,
        s_ops: &mut Vec<(usize, usize, usize)>,
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertMatrix::pack_runs_into_stage";
        let reg = table_mat_regions(mat)?;
        let scale_bytes = geo
            .expert_scale_elems
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "expert scale size overflows"))?;
        for &(e0, s0, count) in runs {
            let q_len = count
                .checked_mul(geo.expert_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert run data size overflows"))?;
            let s_len = count
                .checked_mul(scale_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert run scale size overflows"))?;
            let q_start = e0
                .checked_mul(geo.expert_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert data offset overflows"))?;
            let s_start = e0
                .checked_mul(scale_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert scale offset overflows"))?;
            let q_end = q_start
                .checked_add(q_len)
                .ok_or_else(|| CudaError::invalid(OP, "expert data end overflows"))?;
            let s_end = s_start
                .checked_add(s_len)
                .ok_or_else(|| CudaError::invalid(OP, "expert scale end overflows"))?;
            let q_slice = reg
                .data
                .get(q_start..q_end)
                .ok_or_else(|| CudaError::invalid(OP, "expert data outside the matrix"))?;
            let s_slice = reg
                .scales
                .get(s_start..s_end)
                .ok_or_else(|| CudaError::invalid(OP, "expert scales outside the matrix"))?;

            let q_stage_off = *cursor;
            let q_stage_end = q_stage_off
                .checked_add(q_len)
                .ok_or_else(|| CudaError::invalid(OP, "staging cursor overflows"))?;
            stage_slice[q_stage_off..q_stage_end].copy_from_slice(q_slice);
            *cursor = q_stage_end;
            q_ops.push((s0 * geo.expert_q_bytes, q_stage_off, q_len));

            let s_stage_off = *cursor;
            let s_stage_end = s_stage_off
                .checked_add(s_len)
                .ok_or_else(|| CudaError::invalid(OP, "staging cursor overflows"))?;
            stage_slice[s_stage_off..s_stage_end].copy_from_slice(s_slice);
            *cursor = s_stage_end;
            s_ops.push((s0 * geo.expert_scale_elems, s_stage_off, s_len));
        }
        Ok(())
    }

    pub(super) fn pool_rewrite_descs(
        &self,
        cuda: &Cuda,
        descs: &[ffi::QuantTableExpertDesc],
    ) -> Result<(), CudaError> {
        let bytes = encode_descs(descs);
        if bytes.len() != self.desc.byte_len() {
            return Err(CudaError::invalid(
                "TableExpertMatrix::pool_rewrite_descs",
                "descriptor count does not match the pool",
            ));
        }
        self.desc.upload_bytes(cuda, &bytes)
    }

    pub(super) fn pool_separate(
        cuda: &Cuda,
        mats: &[&Mat],
        rows: usize,
        cols: usize,
        cap: usize,
    ) -> Result<(Self, SeparatePoolGeometry), CudaError> {
        const OP: &str = "TableExpertMatrix::pool_separate";
        let experts = mats.len();
        if cap == 0 || cap > experts {
            return Err(CudaError::invalid(
                OP,
                format!("pool caps at {cap} of {experts} experts"),
            ));
        }
        let geo = separate_pool_geometry(mats, rows, cols)?;
        let descs: Vec<ffi::QuantTableExpertDesc> = (0..experts)
            .map(|e| separate_pool_desc(&geo, e, e % cap))
            .collect();
        let desc_bytes = encode_descs(&descs);
        let q = cuda.alloc_u8(
            cap.checked_mul(geo.slot_q_bytes)
                .ok_or_else(|| CudaError::invalid(OP, "expert pool overflows"))?,
        )?;
        let scales = cuda.alloc_f16(
            cap.checked_mul(geo.slot_scale_elems)
                .ok_or_else(|| CudaError::invalid(OP, "expert scale pool overflows"))?,
        )?;
        let desc = cuda.alloc_u8(desc_bytes.len())?;
        desc.upload_bytes(cuda, &desc_bytes)?;
        let uniform_format = geo.uniform_format;
        let wants_rht64 = geo.wants_rht64;
        Ok((
            Self {
                q,
                scales,
                desc,
                host_descs: descs,
                experts,
                rows,
                cols: geo.cols,
                uniform_format,
                wants_rht64,
            },
            geo,
        ))
    }

    /// Copies each `(expert, slot)` pair out of separate per-expert matrices
    /// into this pool's fixed-stride slot buffers. Copies are queued on the
    /// stream.
    pub(super) fn pool_load_separate(
        &self,
        cuda: &Cuda,
        mats: &[&Mat],
        geo: &SeparatePoolGeometry,
        pairs: &[(usize, usize)],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableExpertMatrix::pool_load_separate";
        if mats.len() != self.experts {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "separate matrix count {} != pool experts {}",
                    mats.len(),
                    self.experts
                ),
            ));
        }
        let max_scale_bytes = geo
            .slot_scale_elems
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "expert scale size overflows"))?;
        for &(expert, slot) in pairs {
            let mat = mats
                .get(expert)
                .ok_or_else(|| CudaError::invalid(OP, "expert id outside separate matrix list"))?;
            let reg = table_mat_regions(mat)?;
            if reg.data.len() > geo.slot_q_bytes || reg.scales.len() > max_scale_bytes {
                return Err(CudaError::invalid(
                    OP,
                    "expert payload exceeds pool slot capacity",
                ));
            }
            self.q
                .upload_bytes_at(cuda, slot * geo.slot_q_bytes, reg.data)?;
            self.scales
                .upload_bytes_at(cuda, slot * geo.slot_scale_elems, reg.scales)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_table_expert_matrix_matvec_matches_cpu_dequant_for_tc2_and_tc3() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let cuda = Cuda::new().expect("cuda device");
        let experts = 3usize;
        let rows = 33usize;
        let cols = 128usize;
        let x: Vec<f32> = (0..cols)
            .map(|c| ((c * 11 % 19) as f32 - 9.0) * 0.05)
            .collect();
        let d_x = cuda.alloc_from(&x).expect("upload x");
        let mut d_y = cuda.alloc_f32(rows).expect("alloc y");

        let weights: Vec<f32> = (0..experts * rows * cols)
            .map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.04)
            .collect();

        for (bits, group) in [(2u32, 64u32), (3u32, 128u32)] {
            let (dtype, payload) =
                mcf::encode_tc_tensor_stacked(&weights, experts, rows, cols, bits, group, |_| {
                    Ok(mcf::SliceCalibration::default())
                })
                .expect("encode tc stacked");
            let mat = Mat::from_owned_raw(experts * rows, cols, dtype, payload).expect("mat");
            let tex = TableExpertMatrix::from_stacked(&cuda, &mat, experts, rows).expect("tex");
            let reg = table_mat_regions(&mat).expect("regions");
            let scale_bytes = rows * reg.groups_per_row * 2;
            let data_bytes = reg
                .format
                .data_bytes(rows, reg.blocks_per_row)
                .expect("data bytes");

            for e in 0..experts {
                tex.matvec(&cuda, e, &d_x, &mut d_y).expect("tex matvec");
                let mut got = vec![0.0f32; rows];
                d_y.download(&cuda, &mut got).expect("download y");

                // Build single-expert f32 reference by decoding via quant_payload.
                let mut single_payload = Vec::new();
                single_payload
                    .extend_from_slice(&reg.scales[e * scale_bytes..(e + 1) * scale_bytes]);
                single_payload.resize(align64(scale_bytes).expect("align"), 0);
                single_payload.extend_from_slice(&reg.data[e * data_bytes..(e + 1) * data_bytes]);
                let layout = mcf::tc_payload_layout_for(&[rows as u64, cols as u64], dtype)
                    .expect("tc layout");
                let mut row_w = vec![0.0f32; cols];
                for (r, &g) in got.iter().enumerate() {
                    mcf::decode_tc_row(&single_payload, &layout, r, cols, &mut row_w)
                        .expect("decode");
                    let want: f32 = row_w.iter().zip(&x).map(|(w, xv)| w * xv).sum();
                    assert!(
                        (g - want).abs() <= 1e-4,
                        "tc{bits}-{group} expert {e} row {r}: got {g}, want {want}"
                    );
                }
            }
        }
    }
}
