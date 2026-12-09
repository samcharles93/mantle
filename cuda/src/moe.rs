//! Routed (mixture-of-experts) FFN on the device.
//!
//! The router matvec, the deterministic top-k, the selected experts' gate/up
//! and down matvecs read straight from native `NVFP4`/`MXFP8` payloads, the
//! gated activation and the weighted accumulation all run on the device. The
//! host sees the block's output rows only.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{
    Blas, Cuda, CudaError, DType, DeviceBuffer, TableFormat, check, dim, moe_router,
    quant_decode_quantize_x,
};
use mantle_engine::RouterScore;
use mantle_engine::model::Mat;

use mcf::{ExpertFormat, NativeExpertLayout};

/// One stacked expert tensor resident on the device: `[experts, rows, cols]`
/// in its native payload layout.
///
/// Each expert is a byte offset into the shared code and scale buffers rather
/// than its own allocation, so a 128-expert layer is a small fixed set of
/// allocations regardless of expert count. Per-expert factors (`NVFP4`) are
/// uploaded once to `factors_dev` for device-indexed routed launches and kept
/// on the host for single-expert [`Self::matvec`] calls.
pub struct NativeExpertWeights {
    codes: DeviceBuffer,
    scales: DeviceBuffer,
    factors: Vec<f32>,
    factors_dev: Option<DeviceBuffer>,
    layout: NativeExpertLayout,
}

impl NativeExpertWeights {
    /// Uploads a payload produced by `mcf::encode_native_experts`.
    pub fn from_payload(
        cuda: &Cuda,
        format: ExpertFormat,
        shape: [usize; 3],
        payload: &[u8],
    ) -> Result<Self, CudaError> {
        const OP: &str = "NativeExpertWeights::from_payload";
        if shape.contains(&0) {
            return Err(CudaError::invalid(OP, "empty expert shape"));
        }
        let shape64 = shape.map(|dim| dim as u64);
        let layout = mcf::native_experts_layout(format, &shape64, payload.len())
            .map_err(|err| CudaError::invalid(OP, err.to_string()))?;
        let region = |offset: u64, len: u64| -> Result<&[u8], CudaError> {
            let start = usize::try_from(offset)
                .map_err(|_| CudaError::invalid(OP, "region offset overflows usize"))?;
            let end = start
                .checked_add(usize::try_from(len).unwrap_or(0))
                .ok_or_else(|| CudaError::invalid(OP, "region end overflows usize"))?;
            payload
                .get(start..end)
                .ok_or_else(|| CudaError::invalid(OP, "region outside the payload"))
        };
        let codes_bytes = region(layout.codes_off, layout.codes_len)?;
        let codes = cuda.alloc_u8(codes_bytes.len())?;
        codes.upload_u8(cuda, codes_bytes)?;
        let scales_bytes = region(layout.scales_off, layout.scales_len)?;
        let scales = cuda.alloc_u8(scales_bytes.len())?;
        scales.upload_u8(cuda, scales_bytes)?;
        let factors: Vec<f32> = match layout.factors_off {
            Some(offset) => region(offset, layout.factors_len)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
            None => Vec::new(),
        };
        let factors_dev = if layout.factors_off.is_some() {
            Some(cuda.alloc_from(&factors)?)
        } else {
            None
        };
        Ok(Self {
            codes,
            scales,
            factors,
            factors_dev,
            layout,
        })
    }

    /// Resident device bytes [`Self::from_payload`] allocates for `layout`.
    pub fn planned_bytes(layout: &NativeExpertLayout) -> usize {
        let factors_bytes = if layout.factors_off.is_some() {
            layout.factors_len as usize
        } else {
            0
        };
        layout.codes_len as usize + layout.scales_len as usize + factors_bytes
    }

    pub fn experts(&self) -> usize {
        self.layout.experts
    }

    pub fn rows(&self) -> usize {
        self.layout.rows
    }

    pub fn cols(&self) -> usize {
        self.layout.cols
    }

    /// Resident device bytes held by the codes, scales, and factor buffers.
    pub fn byte_len(&self) -> usize {
        self.codes.byte_len()
            + self.scales.byte_len()
            + self.factors_dev.as_ref().map_or(0, DeviceBuffer::byte_len)
    }

    /// Bytes of codes in one expert; the layout owns this stride so the two
    /// cannot drift.
    fn codes_per_expert(&self) -> usize {
        self.layout.rows * self.layout.packed_cols()
    }

    fn scales_per_expert(&self) -> usize {
        self.layout.rows * self.layout.scale_cols()
    }

    /// `y = W[expert] * x`, decoded in registers.
    ///
    /// `x` must be an allocation of its own: the kernels read it as `float4`,
    /// so a buffer whose base is not 16-byte aligned would fault.
    pub fn matvec(
        &self,
        cuda: &Cuda,
        expert: usize,
        x: &DeviceBuffer,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert matvec";
        if expert >= self.experts() {
            return Err(CudaError::invalid(
                OP,
                format!("expert {expert} outside {}", self.experts()),
            ));
        }
        if x.dtype() != DType::F32 || x.len() < self.cols() {
            return Err(CudaError::invalid(
                OP,
                format!("x must hold {} f32 values", self.cols()),
            ));
        }
        if y.dtype() != DType::F32 || y.len() < self.rows() {
            return Err(CudaError::invalid(
                OP,
                format!("y must hold {} f32 values", self.rows()),
            ));
        }
        if !(x.address()).is_multiple_of(16) {
            return Err(CudaError::invalid(OP, "x must be 16-byte aligned"));
        }
        let factor = self.factors.get(expert).copied().unwrap_or(1.0);
        let rows = dim(OP, "rows", self.rows())?;
        let cols = dim(OP, "cols", self.cols())?;
        let codes_base = self.codes.u8_const(OP)?;
        let scales_base = self.scales.u8_const(OP)?;
        let codes_offset = expert * self.codes_per_expert();
        let scales_offset = expert * self.scales_per_expert();
        // SAFETY: the expert was range-checked and both regions hold
        // `experts * per_expert` bytes, so each offset stays inside its buffer.
        let (codes, scales) =
            unsafe { (codes_base.add(codes_offset), scales_base.add(scales_offset)) };
        let x_ptr = x.f32_const(OP)?;
        let y_ptr = y.f32_ptr(OP)?;
        // SAFETY: the pointers cover rows x cols of the expert payload, the
        // activation holds cols f32 and the output rows f32, on a live stream.
        let status = unsafe {
            match self.layout.format {
                ExpertFormat::NvFp4 => ffi::mantleCudaNvfp4MatVecF32(
                    codes,
                    scales,
                    factor,
                    x_ptr,
                    y_ptr,
                    rows,
                    cols,
                    cuda.stream,
                ),
                ExpertFormat::MxFp8 => ffi::mantleCudaMxfp8MatVecF32(
                    codes,
                    scales,
                    x_ptr,
                    y_ptr,
                    rows,
                    cols,
                    cuda.stream,
                ),
            }
        };
        check(status, OP)
    }

    /// `y[slot] = W[indices[slot]] * x[slot * x_stride ..]` for every `slot` in
    /// `0..top_k` in a single 2D-grid launch, reading expert indices, routing
    /// weights, and per-expert factors directly on the device.
    ///
    /// Slots with `weights[slot] == 0.0` or an out-of-range index exit early
    /// without touching `y[slot]`. Pass `x_stride = 0` when every slot shares
    /// the same input vector (`gate_up`) and `x_stride = cols` when each slot
    /// has its own activation row (`down`).
    pub fn routed_matvec(
        &self,
        cuda: &Cuda,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        top_k: usize,
        x: &DeviceBuffer,
        x_stride: usize,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert routed matvec";
        if top_k == 0 {
            return Ok(());
        }
        if indices.dtype() != DType::I32 || indices.len() < top_k {
            return Err(CudaError::invalid(
                OP,
                format!("indices must hold {top_k} i32 values"),
            ));
        }
        if weights.dtype() != DType::F32 || weights.len() < top_k {
            return Err(CudaError::invalid(
                OP,
                format!("weights must hold {top_k} f32 values"),
            ));
        }
        let needed_x = (top_k - 1)
            .checked_mul(x_stride)
            .and_then(|off| off.checked_add(self.cols()))
            .ok_or_else(|| CudaError::invalid(OP, "x span overflows usize"))?;
        if x.dtype() != DType::F32 || x.len() < needed_x {
            return Err(CudaError::invalid(
                OP,
                format!("x must hold {needed_x} f32 values"),
            ));
        }
        let needed_y = top_k
            .checked_mul(self.rows())
            .ok_or_else(|| CudaError::invalid(OP, "y span overflows usize"))?;
        if y.dtype() != DType::F32 || y.len() < needed_y {
            return Err(CudaError::invalid(
                OP,
                format!("y must hold {needed_y} f32 values"),
            ));
        }
        if self.layout.format == ExpertFormat::NvFp4
            && (!x.address().is_multiple_of(16) || !x_stride.is_multiple_of(4))
        {
            return Err(CudaError::invalid(
                OP,
                "x and x_stride must be 16-byte aligned for NVFP4",
            ));
        }
        let num_experts = dim(OP, "experts", self.experts())?;
        let top_k_i32 = dim(OP, "top_k", top_k)?;
        let rows = dim(OP, "rows", self.rows())?;
        let cols = dim(OP, "cols", self.cols())?;
        let x_stride_i32 = i32::try_from(x_stride)
            .map_err(|_| CudaError::invalid(OP, format!("x_stride {x_stride} exceeds i32::MAX")))?;
        let codes = self.codes.u8_const(OP)?;
        let scales = self.scales.u8_const(OP)?;
        let factors = match &self.factors_dev {
            Some(buf) => buf.f32_const(OP)?,
            None => std::ptr::null(),
        };
        let idx_ptr = indices.i32_const(OP)?;
        let w_ptr = weights.f32_const(OP)?;
        let x_ptr = x.f32_const(OP)?;
        let y_ptr = y.f32_ptr(OP)?;
        // SAFETY: buffer dtypes, alignment, and spans were validated above to
        // cover all `experts` stacked weights and `top_k` slots on a live stream.
        let status = unsafe {
            match self.layout.format {
                ExpertFormat::NvFp4 => ffi::mantleCudaNvfp4RoutedMatVecF32(
                    codes,
                    scales,
                    factors,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
                ExpertFormat::MxFp8 => ffi::mantleCudaMxfp8RoutedMatVecF32(
                    codes,
                    scales,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
            }
        };
        check(status, OP)
    }
}

/// The routed block's gated activation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoutedActivation {
    /// `silu(gate) * up`.
    Silu,
    /// `softcap(gate) * sigmoid(gate) * softcap(up)`, the published Inkling
    /// block's activation.
    SoftcappedSwiglu { gate_cap: f32, up_cap: f32 },
}

impl RoutedActivation {
    fn code(self) -> i32 {
        match self {
            Self::Silu => 0,
            Self::SoftcappedSwiglu { .. } => 1,
        }
    }

    fn caps(self) -> (f32, f32) {
        match self {
            Self::Silu => (1.0, 1.0),
            Self::SoftcappedSwiglu { gate_cap, up_cap } => (gate_cap, up_cap),
        }
    }
}

/// The device router's fast sigmoid, matching the reference kernel.
pub const MOE_ROUTER_FAST_SIGMOID: i32 = 0;

/// The device router's exact sigmoid, matching [`RouterScore::ExactSigmoid`].
pub const MOE_ROUTER_EXACT_SIGMOID: i32 = 1;

/// The device router's softmax over all experts, matching [`RouterScore::Softmax`].
pub const MOE_ROUTER_SOFTMAX: i32 = 2;

/// Maps the CPU's router score onto the device kernel's mode.
fn score_mode(score: RouterScore) -> i32 {
    match score {
        RouterScore::FastSigmoid => MOE_ROUTER_FAST_SIGMOID,
        RouterScore::ExactSigmoid => MOE_ROUTER_EXACT_SIGMOID,
        RouterScore::Softmax => MOE_ROUTER_SOFTMAX,
    }
}

/// Gate/up row arrangement for level-table experts on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableGateUpLayout {
    /// Separate `gate` and `up` per-expert matrices, written as `[gate, up]`.
    Halves = 0,
    /// Interleaved `(gate[i], up[i])` rows inside one stacked matrix.
    Interleaved = 1,
}

/// Extracted regions and geometry of a level-table (`nq4` / `tq`) matrix.
pub(crate) struct TableMatRegions<'a> {
    pub(crate) format: TableFormat,
    pub(crate) cols: usize,
    pub(crate) blocks_per_row: usize,
    pub(crate) groups_per_row: usize,
    pub(crate) scales: &'a [u8],
    pub(crate) data: &'a [u8],
}

fn align64(value: usize) -> Result<usize, CudaError> {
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

fn encode_descs(descs: &[ffi::QuantTableExpertDesc]) -> Vec<u8> {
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
    q: DeviceBuffer,
    scales: DeviceBuffer,
    desc: DeviceBuffer,
    experts: usize,
    rows: usize,
    cols: usize,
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
        for mat in mats {
            if mat.rows != rows || mat.cols != cols {
                return Err(CudaError::invalid(OP, "expert matrix shape mismatch"));
            }
            let reg = table_mat_regions(mat)?;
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

        for mat in mats {
            if mat.rows != rows || mat.cols != cols {
                return Err(CudaError::invalid(OP, "expert matrix shape mismatch"));
            }
            let reg = table_mat_regions(mat)?;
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
            experts: mats.len(),
            rows,
            cols,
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
            experts,
            rows: rows_per_expert,
            cols: reg.cols,
        })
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
}

/// Reusable device buffers for [`routed_table_ffn`] (zero host copies).
pub struct TableRoutedScratch {
    logits: DeviceBuffer,
    indices: DeviceBuffer,
    weights: DeviceBuffer,
    x_xq: DeviceBuffer,
    x_xs: DeviceBuffer,
    gate_up: DeviceBuffer,
    act_xq: DeviceBuffer,
    act_xs: DeviceBuffer,
}

impl TableRoutedScratch {
    pub fn planned_bytes(
        experts: usize,
        top_k: usize,
        intermediate: usize,
        hidden: usize,
    ) -> usize {
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = intermediate.div_ceil(32);
        (experts + top_k + top_k) * 4
            + x_bpr * 32
            + x_bpr * 4
            + top_k * 2 * intermediate * 4
            + top_k * act_bpr * 32
            + top_k * act_bpr * 4
    }

    pub fn new(
        cuda: &Cuda,
        experts: usize,
        top_k: usize,
        intermediate: usize,
        hidden: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "TableRoutedScratch::new";
        if experts == 0 || top_k == 0 || top_k > experts || intermediate == 0 || hidden == 0 {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "invalid routed shape: {experts} experts, top_k {top_k}, \
                     intermediate {intermediate}, hidden {hidden}"
                ),
            ));
        }
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = intermediate.div_ceil(32);
        Ok(Self {
            logits: cuda.alloc_f32(experts)?,
            indices: cuda.alloc_i32(top_k)?,
            weights: cuda.alloc_f32(top_k)?,
            x_xq: cuda.alloc_i8(x_bpr * 32)?,
            x_xs: cuda.alloc_f32(x_bpr)?,
            gate_up: cuda.alloc_f32(top_k * 2 * intermediate)?,
            act_xq: cuda.alloc_i8(top_k * act_bpr * 32)?,
            act_xs: cuda.alloc_f32(top_k * act_bpr)?,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.logits.byte_len()
            + self.indices.byte_len()
            + self.weights.byte_len()
            + self.x_xq.byte_len()
            + self.x_xs.byte_len()
            + self.gate_up.byte_len()
            + self.act_xq.byte_len()
            + self.act_xs.byte_len()
    }
}

/// Runs one level-table (`nq4` / `tq`) routed MoE block entirely on the device
/// with zero host synchronization.
///
/// When `accumulate` is true, adds the weighted expert sum into `out` (used
/// after a shared expert has already written `out`); otherwise overwrites `out`.
pub fn routed_table_ffn(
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
    scratch: &mut TableRoutedScratch,
    out: &mut DeviceBuffer,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn";
    let hidden = experts_layout.hidden();
    let experts = experts_layout.experts();
    let width = experts_layout.intermediate();
    if hidden == 0 || top_k == 0 || top_k > experts {
        return Err(CudaError::invalid(
            OP,
            format!("invalid routed shape: hidden {hidden}, top_k {top_k}, experts {experts}"),
        ));
    }
    if x.dtype() != DType::F32 || x.len() < hidden {
        return Err(CudaError::invalid(
            OP,
            format!("x must hold at least {hidden} f32 values"),
        ));
    }
    if out.dtype() != DType::F32 || out.len() < hidden {
        return Err(CudaError::invalid(
            OP,
            format!("out must hold at least {hidden} f32 values"),
        ));
    }
    if router.dtype() != DType::F32 || router.len() < experts * hidden {
        return Err(CudaError::invalid(
            OP,
            format!("router must hold {} f32 values", experts * hidden),
        ));
    }
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }

    let x_bpr = hidden.div_ceil(32);
    let act_bpr = width.div_ceil(32);
    quant_decode_quantize_x(cuda, &mut scratch.x_xq, &mut scratch.x_xs, x, hidden, x_bpr)?;
    blas.matvec_f32(&mut scratch.logits, router, x, experts, hidden, hidden)?;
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

    let idx_ptr = scratch.indices.i32_const(OP)?;
    let w_ptr = scratch.weights.f32_const(OP)?;
    let x_xq_ptr = scratch.x_xq.i8_const(OP)?;
    let x_xs_ptr = scratch.x_xs.f32_const(OP)?;
    let gu_out_ptr = scratch.gate_up.f32_ptr(OP)?;
    let top_k_c = dim(OP, "top_k", top_k)?;
    let experts_c = dim(OP, "experts", experts)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let x_bpr_c = dim(OP, "x_bpr", x_bpr)?;

    let (down, gu_layout) = match experts_layout {
        TableExpertLayout::Separate { gate, up, down } => {
            if gate.experts() != experts
                || up.experts() != experts
                || gate.rows() != width
                || up.rows() != width
                || gate.cols() != hidden
                || up.cols() != hidden
            {
                return Err(CudaError::invalid(OP, "separate expert shape mismatch"));
            }
            let rows_c = dim(OP, "intermediate", width)?;
            // SAFETY: descriptors and pools cover `experts * width * hidden`
            // and `gate_up` holds `top_k * 2 * width` floats on a live stream.
            check(
                unsafe {
                    ffi::mantleCudaMoeTableGateUpDp4a(
                        gate.q.u8_const(OP)?,
                        gate.scales.u16_const(OP)?,
                        gate.desc.u8_const(OP)?.cast::<ffi::QuantTableExpertDesc>(),
                        up.q.u8_const(OP)?,
                        up.scales.u16_const(OP)?,
                        up.desc.u8_const(OP)?.cast::<ffi::QuantTableExpertDesc>(),
                        idx_ptr,
                        x_xq_ptr,
                        x_xs_ptr,
                        gu_out_ptr,
                        rows_c,
                        top_k_c,
                        experts_c,
                        hidden_c,
                        x_bpr_c,
                        cuda.stream,
                    )
                },
                OP,
            )?;
            (down, TableGateUpLayout::Halves)
        }
        TableExpertLayout::Stacked {
            gate_up,
            down,
            layout,
        } => {
            if gate_up.experts() != experts
                || gate_up.rows() != 2 * width
                || gate_up.cols() != hidden
            {
                return Err(CudaError::invalid(OP, "stacked gate_up shape mismatch"));
            }
            let rows_c = dim(OP, "gate_up_rows", 2 * width)?;
            // SAFETY: descriptors and pool cover `experts * 2 * width * hidden`
            // and `gate_up` holds `top_k * 2 * width` floats on a live stream.
            check(
                unsafe {
                    ffi::mantleCudaMoeTableGateUpDp4a(
                        gate_up.q.u8_const(OP)?,
                        gate_up.scales.u16_const(OP)?,
                        gate_up
                            .desc
                            .u8_const(OP)?
                            .cast::<ffi::QuantTableExpertDesc>(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        idx_ptr,
                        x_xq_ptr,
                        x_xs_ptr,
                        gu_out_ptr,
                        rows_c,
                        top_k_c,
                        experts_c,
                        hidden_c,
                        x_bpr_c,
                        cuda.stream,
                    )
                },
                OP,
            )?;
            (down, *layout)
        }
    };

    let width_c = dim(OP, "width", width)?;
    let act_bpr_c = dim(OP, "act_bpr", act_bpr)?;
    let (gate_cap, up_cap) = activation.caps();
    // SAFETY: `gate_up` holds `top_k * 2 * width`, `act_xq` holds `top_k * act_bpr * 32`,
    // and `act_xs` holds `top_k * act_bpr` on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMoeActQuantize(
                scratch.gate_up.f32_const(OP)?,
                scratch.act_xq.i8_ptr(OP)?,
                scratch.act_xs.f32_ptr(OP)?,
                width_c,
                act_bpr_c,
                top_k_c,
                gu_layout as i32,
                activation.code(),
                gate_cap,
                up_cap,
                cuda.stream,
            )
        },
        OP,
    )?;

    // SAFETY: `down` descriptors and pool cover `experts * hidden * width`,
    // `act_xq`/`act_xs` hold `top_k` slots, and `out` holds `hidden` floats.
    check(
        unsafe {
            ffi::mantleCudaMoeTableDownAccumDp4a(
                down.q.u8_const(OP)?,
                down.scales.u16_const(OP)?,
                down.desc.u8_const(OP)?.cast::<ffi::QuantTableExpertDesc>(),
                idx_ptr,
                w_ptr,
                scratch.act_xq.i8_const(OP)?,
                scratch.act_xs.f32_const(OP)?,
                out.f32_ptr(OP)?,
                i32::from(accumulate),
                hidden_c,
                width_c,
                act_bpr_c,
                top_k_c,
                experts_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Reusable device buffers for one routed block, sized from the block's shape.
pub struct RoutedScratch {
    logits: DeviceBuffer,
    indices: DeviceBuffer,
    weights: DeviceBuffer,
    gate_up: DeviceBuffer,
    act: DeviceBuffer,
    expert_out: DeviceBuffer,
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

/// Applies the block activation to an interleaved gate/up pair.
fn activate(
    cuda: &Cuda,
    gate_up: &DeviceBuffer,
    out: &mut DeviceBuffer,
    width: usize,
    activation: RoutedActivation,
) -> Result<(), CudaError> {
    const OP: &str = "moe activation";
    gate_up.require_len(2 * width, OP)?;
    out.require_len(width, OP)?;
    let (gate_cap, up_cap) = activation.caps();
    let gate_up_ptr = gate_up.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let n = dim(OP, "width", width)?;
    // SAFETY: gate_up holds 2 * width and out holds width f32, on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMoeSwigluInterleavedF32(
                gate_up_ptr,
                out_ptr,
                n,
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
fn weighted_reduce(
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

/// Runs one routed block:
/// `out = Σ_j w_j · down_{e_j}(act(gate_up_{e_j}(x)))`.
///
/// `out` is overwritten, not accumulated into, matching [`crate::moe_block`]'s
/// CPU counterpart. All `top_k` selected experts execute in parallel on the
/// device with no host synchronisation or host-device transfers.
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
    activation: RoutedActivation,
    scratch: &mut RoutedScratch,
    out: &mut DeviceBuffer,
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
    if router.dtype() != DType::F32 || router.len() < experts * hidden {
        return Err(CudaError::invalid(
            OP,
            format!("router must hold {} f32 values", experts * hidden),
        ));
    }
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

    blas.matvec_f32(&mut scratch.logits, router, x, experts, hidden, hidden)?;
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
    gate_up.routed_matvec(
        cuda,
        &scratch.indices,
        &scratch.weights,
        top_k,
        x,
        0,
        &mut scratch.gate_up,
    )?;
    activate(
        cuda,
        &scratch.gate_up,
        &mut scratch.act,
        top_k * width,
        activation,
    )?;
    down.routed_matvec(
        cuda,
        &scratch.indices,
        &scratch.weights,
        top_k,
        &scratch.act,
        width,
        &mut scratch.expert_out,
    )?;
    weighted_reduce(
        cuda,
        out,
        &scratch.expert_out,
        &scratch.weights,
        top_k,
        hidden,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use mantle_engine::RouterScore;
    use mantle_engine::forward::{MoeScratch, moe_block};
    use mantle_engine::model::{Mat, NativeExpertMat};
    use mantle_engine::runtime::{
        LoadedVec, MoEActivation, MoEExperts, MoELayer, StackedExperts, StackedMat, Weight,
    };
    use mcf::DType as ModelDType;

    fn synthetic_f32(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|index| ((index % 29) as f32 * 0.05 - 0.7).sin() * 0.3)
            .collect()
    }

    /// The device block against the engine's CPU routed block on the same
    /// native payloads and router weights.
    #[test]
    fn routed_ffn_matches_the_cpu_moe_block() {
        let experts = 4usize;
        let top_k = 2usize;
        let hidden = 32usize;
        let width = 32usize;

        let gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
            .map(|i| (((i * 3 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 2) & 0x0F) as u8)
            .collect();
        let gu_scales = vec![0x38u8; experts * 2 * width * hidden / 16];
        let gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &gu_codes,
            &gu_scales,
            Some(&gu_factors),
        )
        .expect("encode gate_up");

        let dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
            .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 11 + 1) & 0x0F) as u8)
            .collect();
        let dn_scales = vec![0x30u8; experts * hidden * width / 16];
        let dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
        let dn_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &dn_codes,
            &dn_scales,
            Some(&dn_factors),
        )
        .expect("encode down");

        let router = synthetic_f32(experts, hidden);
        let router_bytes: Vec<u8> = router
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        let make_cpu_block = |activation: MoEActivation| MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        ModelDType::NVFP4,
                        [experts, 2 * width, hidden],
                        gu_payload.clone(),
                    )
                    .expect("cpu gate_up"),
                ),
                down: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        ModelDType::NVFP4,
                        [experts, hidden, width],
                        dn_payload.clone(),
                    )
                    .expect("cpu down"),
                ),
                experts,
                intermediate: width,
                rows: mantle_engine::runtime::StackedRows::Interleaved,
            })),
            activation,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 13) as f32 * 0.09 - 0.5).cos())
            .collect();

        let cuda = Cuda::new().expect("cuda device");
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");
        let d_x = cuda.alloc_from(&x).expect("x");
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_gate_up = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, 2 * width, hidden],
            &gu_payload,
        )
        .expect("device gate_up");
        let d_down = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, hidden, width],
            &dn_payload,
        )
        .expect("device down");
        let mut device_scratch =
            RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        let mut d_out = cuda.alloc_f32(hidden).expect("out");

        for (cpu_activation, device_activation) in [
            (MoEActivation::Silu, RoutedActivation::Silu),
            (
                MoEActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
            ),
        ] {
            // The CPU reference.
            let cpu_block = make_cpu_block(cpu_activation);
            let mut quant_q16: Vec<i16> = Vec::new();
            let mut quant_scales: Vec<f32> = Vec::new();
            let mut logits = vec![0.0f32; experts];
            let mut indices = vec![0usize; top_k];
            let mut weights = vec![0.0f32; top_k];
            let mut cpu_out = vec![0.0f32; hidden];
            let mut gate_up = vec![0.0f32; 2 * width];
            let mut act = vec![0.0f32; width];
            let mut expert_out = vec![0.0f32; hidden];
            let mut up = vec![0.0f32; width];
            let mut gate = vec![0.0f32; width];
            let mut scratch = MoeScratch {
                logits: &mut logits,
                indices: &mut indices,
                weights: &mut weights,
                out: &mut cpu_out,
                gate_up: &mut gate_up,
                act: &mut act,
                expert_out: &mut expert_out,
                up: &mut up,
                gate: &mut gate,
            };
            moe_block(
                &cpu_block,
                hidden,
                &x,
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )
            .expect("cpu moe block");

            routed_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                None,
                0,
                &d_gate_up,
                &d_down,
                top_k,
                1.0,
                0.0,
                RouterScore::ExactSigmoid,
                device_activation,
                &mut device_scratch,
                &mut d_out,
            )
            .expect("routed ffn");

            let mut got = vec![0.0f32; hidden];
            d_out.download(&cuda, &mut got).expect("download");

            // The device must pick the same experts, not merely a similar output:
            // this is what the router score mode is for.
            let (device_indices, _) = device_scratch.download_selection(&cuda).expect("selection");
            let cpu_indices: Vec<i32> = indices[..top_k].iter().map(|&i| i as i32).collect();
            assert_eq!(
                device_indices, cpu_indices,
                "device routed {device_indices:?}, CPU routed {cpu_indices:?}"
            );

            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&cpu_out) {
                worst = worst.max((a - b).abs());
            }
            println!("routed block {device_activation:?}: device vs CPU {worst:e}");
            assert!(
                worst <= 1e-6,
                "device block differs from the CPU block by {worst:e}"
            );
        }
    }

    /// MXFP8 routed block against the engine's CPU routed block, exercising
    /// `mantleCudaMxfp8RoutedMatVecF32` and `factors_dev == None`.
    #[test]
    fn routed_ffn_mxfp8_matches_the_cpu_moe_block() {
        let experts = 4usize;
        let top_k = 2usize;
        let hidden = 64usize;
        let width = 32usize;

        // Valid finite E4M3 codes (avoid 0x7F/0xFF NaNs) and non-trivial E8M0 exponents.
        let gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
            .map(|i| {
                let sign = ((i * 7) & 1) << 7;
                let mag = ((i * 13 + 5) % 0x48) as u8;
                (sign as u8) | mag
            })
            .collect();
        let gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect();
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &gu_codes,
            &gu_scales,
            None,
        )
        .expect("encode mxfp8 gate_up");

        let dn_codes: Vec<u8> = (0..experts * hidden * width)
            .map(|i| {
                let sign = ((i * 11 + 1) & 1) << 7;
                let mag = ((i * 17 + 3) % 0x48) as u8;
                (sign as u8) | mag
            })
            .collect();
        let dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
            .map(|i| 123 + (i % 4) as u8)
            .collect();
        let dn_payload = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, hidden as u64, width as u64],
            &dn_codes,
            &dn_scales,
            None,
        )
        .expect("encode mxfp8 down");

        let router = synthetic_f32(experts, hidden);
        let router_bytes: Vec<u8> = router
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        let make_cpu_block = |activation: MoEActivation| MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        ModelDType::MXFP8,
                        [experts, 2 * width, hidden],
                        gu_payload.clone(),
                    )
                    .expect("cpu mxfp8 gate_up"),
                ),
                down: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        ModelDType::MXFP8,
                        [experts, hidden, width],
                        dn_payload.clone(),
                    )
                    .expect("cpu mxfp8 down"),
                ),
                experts,
                intermediate: width,
                rows: mantle_engine::runtime::StackedRows::Interleaved,
            })),
            activation,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 13) as f32 * 0.09 - 0.5).cos())
            .collect();

        let cuda = Cuda::new().expect("cuda device");
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");
        let d_x = cuda.alloc_from(&x).expect("x");
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_gate_up = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::MxFp8,
            [experts, 2 * width, hidden],
            &gu_payload,
        )
        .expect("device mxfp8 gate_up");
        let d_down = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::MxFp8,
            [experts, hidden, width],
            &dn_payload,
        )
        .expect("device mxfp8 down");
        let mut device_scratch =
            RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        let mut d_out = cuda.alloc_from(&vec![999.0f32; hidden]).expect("out");

        let cpu_block = make_cpu_block(MoEActivation::SoftcappedSwiglu {
            gate_cap: 12.0,
            up_cap: 8.0,
        });
        let (indices, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);

        routed_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            None,
            0,
            &d_gate_up,
            &d_down,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
            &mut device_scratch,
            &mut d_out,
        )
        .expect("mxfp8 routed ffn");

        let mut got = vec![0.0f32; hidden];
        d_out.download(&cuda, &mut got).expect("download");
        let (device_indices, _) = device_scratch.download_selection(&cuda).expect("selection");
        let cpu_indices: Vec<i32> = indices[..top_k].iter().map(|&i| i as i32).collect();
        assert_eq!(device_indices, cpu_indices);

        let worst = got
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let signal = cpu_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        println!("mxfp8 routed block: device vs CPU {worst:e} (signal {signal:e})");
        assert!(signal > 1e-2, "degenerate zero signal in mxfp8 test");
        assert!(
            worst <= 1e-5,
            "mxfp8 device block differs from CPU by {worst:e}"
        );
    }

    /// Zero-weight / out-of-range slots must be skipped without NaN poisoning
    /// from untouched scratch memory, and `out` must be overwritten cleanly.
    #[test]
    fn routed_kernels_skip_zero_weight_and_overwrite_out() {
        let experts = 3usize;
        let top_k = 3usize;
        let rows = 16usize;
        let cols = 16usize;

        let codes: Vec<u8> = (0..experts * rows * cols / 2)
            .map(|i| (((i * 5 + 2) & 0x0F) << 4) as u8 | ((i * 3 + 1) & 0x0F) as u8)
            .collect();
        let scales = vec![0x38u8; experts * rows * cols / 16];
        let factors = vec![0.5f32, 1.25, 2.0];
        let payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, rows as u64, cols as u64],
            &codes,
            &scales,
            Some(&factors),
        )
        .expect("encode nvfp4");

        let cuda = Cuda::new().expect("cuda device");
        let _gpu_guard = mantle_testkit::gpu_lock();
        let d_w = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, rows, cols],
            &payload,
        )
        .expect("weights");

        let x: Vec<f32> = (0..cols).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let d_x = cuda.alloc_from(&x).expect("x");

        // Reference: single-expert matvec for expert 1 scaled by 0.75.
        let mut d_ref = cuda.alloc_f32(rows).expect("ref");
        d_w.matvec(&cuda, 1, &d_x, &mut d_ref).expect("ref matvec");
        let mut ref_out = vec![0.0f32; rows];
        d_ref.download(&cuda, &mut ref_out).expect("download ref");

        // Slot 0: active (expert 1, w=0.75).
        // Slot 1: zero weight with valid expert (must not touch NaN slot).
        // Slot 2: zero weight with out-of-range expert -1.
        let d_indices = cuda.alloc_i32(top_k).expect("indices");
        d_indices
            .upload_i32(&cuda, &[1, 2, -1])
            .expect("upload idx");
        let d_weights = cuda.alloc_from(&[0.75f32, 0.0, 0.0]).expect("weights");
        let mut d_expert_out = cuda
            .alloc_from(&vec![f32::NAN; top_k * rows])
            .expect("nan expert_out");
        let mut d_out = cuda.alloc_from(&vec![f32::NAN; rows]).expect("nan out");

        d_w.routed_matvec(
            &cuda,
            &d_indices,
            &d_weights,
            top_k,
            &d_x,
            0,
            &mut d_expert_out,
        )
        .expect("routed matvec");
        weighted_reduce(&cuda, &mut d_out, &d_expert_out, &d_weights, top_k, rows)
            .expect("weighted reduce");

        let mut got = vec![0.0f32; rows];
        d_out.download(&cuda, &mut got).expect("download out");
        for (i, (&g, &r)) in got.iter().zip(&ref_out).enumerate() {
            let expected = 0.75 * r;
            assert!(g.is_finite(), "non-finite output at {i}: {g}");
            assert!(
                (g - expected).abs() <= 1e-6,
                "row {i}: got {g}, expected {expected}"
            );
        }

        // All-zero weights must overwrite stale output with exact zeros.
        let d_zero_w = cuda.alloc_from(&[0.0f32; 3]).expect("zero weights");
        weighted_reduce(&cuda, &mut d_out, &d_expert_out, &d_zero_w, top_k, rows)
            .expect("zero reduce");
        d_out.download(&cuda, &mut got).expect("download zeros");
        assert!(got.iter().all(|&v| v == 0.0));
    }

    /// `planned_bytes` must match `byte_len()` byte-for-byte for NVFP4, MXFP8,
    /// and `RoutedScratch` so VRAM planner debug assertions never drift.
    #[test]
    fn planned_bytes_matches_allocated_byte_len() {
        let cuda = Cuda::new().expect("cuda device");
        let _gpu_guard = mantle_testkit::gpu_lock();
        let experts = 6usize;
        let top_k = 3usize;
        let rows = 32usize;
        let cols = 32usize;

        let nv_codes = vec![0u8; experts * rows * cols / 2];
        let nv_scales = vec![0x38u8; experts * rows * cols / 16];
        let nv_factors = vec![1.0f32; experts];
        let nv_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, rows as u64, cols as u64],
            &nv_codes,
            &nv_scales,
            Some(&nv_factors),
        )
        .expect("encode nvfp4");
        let nv_layout = mcf::native_experts_layout(
            ExpertFormat::NvFp4,
            &[experts as u64, rows as u64, cols as u64],
            nv_payload.len(),
        )
        .expect("nvfp4 layout");
        let nv_weights = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, rows, cols],
            &nv_payload,
        )
        .expect("nvfp4 weights");
        assert_eq!(
            NativeExpertWeights::planned_bytes(&nv_layout),
            nv_weights.byte_len()
        );

        let mx_codes = vec![0u8; experts * rows * cols];
        let mx_scales = vec![127u8; experts * rows * cols / 32];
        let mx_payload = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, rows as u64, cols as u64],
            &mx_codes,
            &mx_scales,
            None,
        )
        .expect("encode mxfp8");
        let mx_layout = mcf::native_experts_layout(
            ExpertFormat::MxFp8,
            &[experts as u64, rows as u64, cols as u64],
            mx_payload.len(),
        )
        .expect("mxfp8 layout");
        let mx_weights = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::MxFp8,
            [experts, rows, cols],
            &mx_payload,
        )
        .expect("mxfp8 weights");
        assert_eq!(
            NativeExpertWeights::planned_bytes(&mx_layout),
            mx_weights.byte_len()
        );

        let scratch = RoutedScratch::new(&cuda, experts, top_k, rows, cols).expect("scratch");
        assert_eq!(
            RoutedScratch::planned_bytes(experts, top_k, rows, cols),
            scratch.byte_len()
        );
    }

    #[test]
    fn moe_router_supports_softmax_and_norm_eps() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        // 1. Softmax with large logits (overflow safety) + bias added to probability.
        let logits = [1000.0f32, 999.0, -1000.0, 998.0];
        let bias = [0.0f32, 0.9, 0.0, 0.0];
        let top_k = 2usize;
        let route_scale = 2.5f32;
        let norm_eps = 1e-6f32;

        let mut cpu_indices = [usize::MAX; 2];
        let mut cpu_weights = [0.0f32; 2];
        mantle_ops::select_routed_experts(
            &logits,
            &bias,
            top_k,
            route_scale,
            norm_eps,
            RouterScore::Softmax,
            &mut cpu_indices,
            &mut cpu_weights,
        )
        .expect("cpu softmax router");

        let mut d_raw = cuda.alloc_from(&logits).expect("raw");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let mut d_idx = cuda.alloc_i32(top_k).expect("idx");
        let mut d_w = cuda.alloc_f32(top_k).expect("weights");
        moe_router(
            &cuda,
            &mut d_raw,
            Some(&d_bias),
            bias.len(),
            top_k,
            route_scale,
            norm_eps,
            MOE_ROUTER_SOFTMAX,
            logits.len(),
            &mut d_idx,
            &mut d_w,
        )
        .expect("gpu softmax router");

        let mut gpu_idx = vec![0i32; top_k];
        let mut gpu_w = vec![0.0f32; top_k];
        d_idx.download_i32(&cuda, &mut gpu_idx).expect("dl idx");
        d_w.download(&cuda, &mut gpu_w).expect("dl w");
        assert_eq!(
            gpu_idx,
            cpu_indices.iter().map(|&i| i as i32).collect::<Vec<_>>()
        );
        for (g, c) in gpu_w.iter().zip(&cpu_weights) {
            assert!((g - c).abs() < 1e-6, "softmax weight {g} vs {c}");
        }

        // Discrimination: ExactSigmoid on these same inputs yields different weights.
        let mut sig_indices = [usize::MAX; 2];
        let mut sig_weights = [0.0f32; 2];
        mantle_ops::select_routed_experts(
            &logits,
            &bias,
            top_k,
            route_scale,
            norm_eps,
            RouterScore::ExactSigmoid,
            &mut sig_indices,
            &mut sig_weights,
        )
        .expect("cpu sigmoid router");
        assert!((gpu_w[0] - sig_weights[0]).abs() > 0.1);

        // 2. Nonzero norm_eps under ExactSigmoid.
        let logits2 = [0.5f32, 1.5, -0.2];
        let mut cpu_idx2 = [usize::MAX; 2];
        let mut cpu_w2 = [0.0f32; 2];
        mantle_ops::select_routed_experts(
            &logits2,
            &[0.0; 3],
            2,
            1.0,
            0.25,
            RouterScore::ExactSigmoid,
            &mut cpu_idx2,
            &mut cpu_w2,
        )
        .expect("cpu eps router");
        let mut d_raw2 = cuda.alloc_from(&logits2).expect("raw2");
        moe_router(
            &cuda,
            &mut d_raw2,
            None,
            0,
            2,
            1.0,
            0.25,
            MOE_ROUTER_EXACT_SIGMOID,
            logits2.len(),
            &mut d_idx,
            &mut d_w,
        )
        .expect("gpu eps router");
        d_idx.download_i32(&cuda, &mut gpu_idx).expect("dl idx2");
        d_w.download(&cuda, &mut gpu_w).expect("dl w2");
        assert_eq!(
            gpu_idx,
            cpu_idx2.iter().map(|&i| i as i32).collect::<Vec<_>>()
        );
        for (g, c) in gpu_w.iter().zip(&cpu_w2) {
            assert!((g - c).abs() < 1e-6, "norm_eps weight {g} vs {c}");
        }
    }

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

    fn run_cpu_moe(block: &MoELayer, hidden: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let experts = block.experts.len();
        let top_k = block.top_k;
        let width = match &block.experts {
            MoEExperts::Separate(list) => list[0].up.rows(),
            MoEExperts::Stacked(stacked) => stacked.intermediate,
        };
        let blocks = hidden.max(width).div_ceil(32).max(1);
        let mut quant_q16: Vec<i16> = vec![0; blocks * 32];
        let mut quant_scales: Vec<f32> = vec![0.0; blocks];
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut out = vec![0.0f32; hidden];
        let mut gate_up = vec![0.0f32; 2 * width];
        let mut act = vec![0.0f32; width];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; width];
        let mut gate = vec![0.0f32; width];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut out,
            gate_up: &mut gate_up,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        moe_block(
            block,
            hidden,
            x,
            &mut quant_q16,
            &mut quant_scales,
            &mut scratch,
        )
        .expect("cpu moe_block");
        (indices, out)
    }

    fn relative(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        let diff = got
            .iter()
            .zip(want)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        diff / scale
    }

    #[test]
    fn routed_table_ffn_matches_cpu_for_separate_and_stacked_experts() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        let experts = 6usize;
        let top_k = 2usize;
        let hidden = 96usize;
        let width = 64usize;

        let router = synthetic_f32(experts, hidden);
        let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bias = [0.2f32, -0.1, 0.35, 0.0, -0.25, 0.15];
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 19) as f32 * 0.11 - 0.9).sin() * 0.8)
            .collect();
        let wrong_x: Vec<f32> = x.iter().map(|v| -v * 0.7 + 0.15).collect();

        let d_router = cuda.alloc_from(&router).expect("router");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let d_x = cuda.alloc_from(&x).expect("x");
        let d_wrong_x = cuda.alloc_from(&wrong_x).expect("wrong_x");

        // 1. Separate experts mixing nq4-32 and tq-64 with ExactSigmoid + norm_eps + Silu,
        //    plus accumulate=true over a pre-populated output buffer.
        let sep_gates: Vec<Mat> = (0..experts)
            .map(|e| make_table_mat(width, hidden, e + 1, e % 3 == 0))
            .collect();
        let sep_ups: Vec<Mat> = (0..experts)
            .map(|e| make_table_mat(width, hidden, e + 21, false))
            .collect();
        let sep_downs: Vec<Mat> = (0..experts)
            .map(|e| make_table_mat(hidden, width, e + 41, e % 2 == 1))
            .collect();
        let sep_cpu = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: bias.to_vec(),
            },
            shared: None,
            experts: MoEExperts::Separate(
                (0..experts)
                    .map(|e| mantle_engine::runtime::MoEExpert {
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
            ),
            activation: MoEActivation::Silu,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.5,
            norm_eps: 1e-6,
        };
        let gate_refs: Vec<&Mat> = sep_gates.iter().collect();
        let up_refs: Vec<&Mat> = sep_ups.iter().collect();
        let down_refs: Vec<&Mat> = sep_downs.iter().collect();
        let sep_layout = TableExpertLayout::Separate {
            gate: TableExpertMatrix::from_separate(&cuda, &gate_refs).expect("gpu gate"),
            up: TableExpertMatrix::from_separate(&cuda, &up_refs).expect("gpu up"),
            down: TableExpertMatrix::from_separate(&cuda, &down_refs).expect("gpu down"),
        };
        let mut scratch =
            TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        assert_eq!(
            scratch.byte_len(),
            TableRoutedScratch::planned_bytes(experts, top_k, width, hidden)
        );
        let (_, cpu_sep) = run_cpu_moe(&sep_cpu, hidden, &x);
        let pre_accum: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let mut d_out = cuda.alloc_from(&pre_accum).expect("out");
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &sep_layout,
            top_k,
            1.5,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out,
            true,
        )
        .expect("gpu separate table moe");
        let mut got = vec![0.0f32; hidden];
        d_out.download(&cuda, &mut got).expect("dl");
        let want_accum: Vec<f32> = pre_accum.iter().zip(&cpu_sep).map(|(a, b)| a + b).collect();
        let rel = relative(&got, &want_accum);
        let mut d_wrong_out = cuda.alloc_from(&pre_accum).expect("wrong_out");
        routed_table_ffn(
            &cuda,
            &blas,
            &d_wrong_x,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &sep_layout,
            top_k,
            1.5,
            1e-6,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_wrong_out,
            true,
        )
        .expect("gpu wrong x");
        let mut got_wrong = vec![0.0f32; hidden];
        d_wrong_out
            .download(&cuda, &mut got_wrong)
            .expect("dl wrong");
        let wrong_rel = relative(&got_wrong, &want_accum);
        println!("separate nq4+tq (accum): rel {rel:.2e}, wrong x {wrong_rel:.2e}");
        assert!(rel < 5e-3, "separate table moe residual {rel:.2e}");
        assert!(wrong_rel > 50.0 * rel.max(1e-5));

        // 2. Stacked Interleaved (nq4 + tq) with SoftcappedSwiglu, and Stacked Halves with Softmax.
        for (tq, rows_order, score, act, dev_act) in [
            (
                false,
                mantle_engine::runtime::StackedRows::Interleaved,
                RouterScore::ExactSigmoid,
                MoEActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
            ),
            (
                true,
                mantle_engine::runtime::StackedRows::Interleaved,
                RouterScore::ExactSigmoid,
                MoEActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
            ),
            (
                false,
                mantle_engine::runtime::StackedRows::Halves,
                RouterScore::Softmax,
                MoEActivation::Silu,
                RoutedActivation::Silu,
            ),
        ] {
            let gu_mat = make_table_mat(experts * 2 * width, hidden, 71, tq);
            let dn_mat = make_table_mat(experts * hidden, width, 91, tq);
            let cpu_stacked = MoELayer {
                router: Weight::Dense {
                    name: "router".to_string(),
                    mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                        .expect("router"),
                },
                expert_bias: LoadedVec {
                    name: "bias".to_string(),
                    dtype: ModelDType::F32,
                    values: bias.to_vec(),
                },
                shared: None,
                experts: MoEExperts::Stacked(Box::new(StackedExperts {
                    gate_up: StackedMat::Quant(gu_mat.clone()),
                    down: StackedMat::Quant(dn_mat.clone()),
                    experts,
                    intermediate: width,
                    rows: rows_order,
                })),
                activation: act,
                router_score: score,
                top_k,
                route_scale: 1.0,
                norm_eps: 0.0,
            };
            let layout = TableExpertLayout::Stacked {
                gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                    .expect("stacked gu"),
                down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden)
                    .expect("stacked dn"),
                layout: match rows_order {
                    mantle_engine::runtime::StackedRows::Interleaved => {
                        TableGateUpLayout::Interleaved
                    }
                    mantle_engine::runtime::StackedRows::Halves => TableGateUpLayout::Halves,
                },
            };
            let (_, want) = run_cpu_moe(&cpu_stacked, hidden, &x);
            routed_table_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &layout,
                top_k,
                1.0,
                0.0,
                score,
                dev_act,
                &mut scratch,
                &mut d_out,
                false,
            )
            .expect("gpu stacked table moe");
            d_out.download(&cuda, &mut got).expect("dl stacked");
            let rel = relative(&got, &want);
            routed_table_ffn(
                &cuda,
                &blas,
                &d_wrong_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &layout,
                top_k,
                1.0,
                0.0,
                score,
                dev_act,
                &mut scratch,
                &mut d_wrong_out,
                false,
            )
            .expect("gpu stacked wrong");
            d_wrong_out
                .download(&cuda, &mut got_wrong)
                .expect("dl wrong");
            let wrong_rel = relative(&got_wrong, &want);
            println!(
                "stacked tq={tq} {rows_order:?} {score:?}: rel {rel:.2e}, wrong x {wrong_rel:.2e}"
            );
            assert!(rel < 5e-3, "stacked table moe residual {rel:.2e}");
            assert!(wrong_rel > 50.0 * rel.max(1e-5));
        }
    }
}
