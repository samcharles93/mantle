//! Native NVFP4 and MXFP8 expert weights and launches.

use super::{RoutedActivation, TableGateUpLayout};
use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim};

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
    pub(super) codes: DeviceBuffer,
    pub(super) scales: DeviceBuffer,
    pub(super) factors: Vec<f32>,
    pub(super) factors_dev: Option<DeviceBuffer>,
    pub(super) layout: NativeExpertLayout,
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
    pub(super) fn codes_per_expert(&self) -> usize {
        self.layout.rows * self.layout.packed_cols()
    }

    pub(super) fn scales_per_expert(&self) -> usize {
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
                ExpertFormat::MxFp4 => ffi::mantleCudaMxfp4MatVecF32(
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
    pub(super) fn validate_routed_common(
        &self,
        op: &'static str,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        n_tokens: usize,
        top_k: usize,
        x: &DeviceBuffer,
        x_stride: usize,
    ) -> Result<(), CudaError> {
        let slots = n_tokens
            .checked_mul(top_k)
            .ok_or_else(|| CudaError::invalid(op, "slot count overflows usize"))?;
        if indices.dtype() != DType::I32 || indices.len() < slots {
            return Err(CudaError::invalid(
                op,
                format!("indices must hold {slots} i32 values"),
            ));
        }
        if weights.dtype() != DType::F32 || weights.len() < slots {
            return Err(CudaError::invalid(
                op,
                format!("weights must hold {slots} f32 values"),
            ));
        }
        let needed_x = if x_stride == 0 {
            n_tokens
                .checked_mul(self.cols())
                .ok_or_else(|| CudaError::invalid(op, "x span overflows usize"))?
        } else {
            (slots - 1)
                .checked_mul(x_stride)
                .and_then(|off| off.checked_add(self.cols()))
                .ok_or_else(|| CudaError::invalid(op, "x span overflows usize"))?
        };
        if x.dtype() != DType::F32 || x.len() < needed_x {
            return Err(CudaError::invalid(
                op,
                format!("x must hold {needed_x} f32 values"),
            ));
        }
        let stride_check = if x_stride == 0 && n_tokens > 1 {
            self.cols()
        } else {
            x_stride
        };
        if matches!(
            self.layout.format,
            ExpertFormat::NvFp4 | ExpertFormat::MxFp4
        ) && (!x.address().is_multiple_of(16) || !stride_check.is_multiple_of(4))
        {
            return Err(CudaError::invalid(
                op,
                "x and x_stride must be 16-byte aligned for NVFP4",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_matvec_inner(
        &self,
        cuda: &Cuda,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        n_tokens: usize,
        top_k: usize,
        x: &DeviceBuffer,
        x_stride: usize,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert routed matvec";
        if n_tokens == 0 || top_k == 0 {
            return Ok(());
        }
        self.validate_routed_common(OP, indices, weights, n_tokens, top_k, x, x_stride)?;
        let needed_y = n_tokens
            .checked_mul(top_k)
            .and_then(|s| s.checked_mul(self.rows()))
            .ok_or_else(|| CudaError::invalid(OP, "y span overflows usize"))?;
        if y.dtype() != DType::F32 || y.len() < needed_y {
            return Err(CudaError::invalid(
                OP,
                format!("y must hold {needed_y} f32 values"),
            ));
        }
        let num_experts = dim(OP, "experts", self.experts())?;
        let n_tokens_i32 = dim(OP, "n_tokens", n_tokens)?;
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
        if self.layout.format == ExpertFormat::MxFp4 {
            return Err(CudaError::invalid(
                OP,
                "MXFP4 is not supported by routed MoE kernels",
            ));
        }
        // SAFETY: buffer dtypes, alignment, and spans were validated above to
        // cover all `experts` stacked weights and `n_tokens * top_k` slots.
        let status = unsafe {
            match (self.layout.format, n_tokens) {
                (ExpertFormat::NvFp4, 1) => ffi::mantleCudaNvfp4RoutedMatVecF32(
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
                (ExpertFormat::MxFp8, 1) => ffi::mantleCudaMxfp8RoutedMatVecF32(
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
                (ExpertFormat::NvFp4, _) => ffi::mantleCudaNvfp4RoutedMatVecBatchF32(
                    codes,
                    scales,
                    factors,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    n_tokens_i32,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
                (ExpertFormat::MxFp8, _) => ffi::mantleCudaMxfp8RoutedMatVecBatchF32(
                    codes,
                    scales,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    n_tokens_i32,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
                (ExpertFormat::MxFp4, _) => unreachable!(),
            }
        };
        check(status, OP)
    }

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
        self.routed_matvec_inner(cuda, indices, weights, 1, top_k, x, x_stride, y)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn routed_matvec_batch(
        &self,
        cuda: &Cuda,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        n_tokens: usize,
        top_k: usize,
        x: &DeviceBuffer,
        x_stride: usize,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        self.routed_matvec_inner(cuda, indices, weights, n_tokens, top_k, x, x_stride, y)
    }

    /// Fused `gate_up` projection + gated SwiGLU activation directly into
    /// `act_out` (`[n_tokens * top_k * width]`), skipping the intermediate
    /// `gate_up` buffer and standalone activation launch.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_gate_up_act(
        &self,
        cuda: &Cuda,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        n_tokens: usize,
        top_k: usize,
        x: &DeviceBuffer,
        width: usize,
        layout: TableGateUpLayout,
        activation: RoutedActivation,
        act_out: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert routed gate_up_act";
        if n_tokens == 0 || top_k == 0 {
            return Ok(());
        }
        if self.rows() != 2 * width {
            return Err(CudaError::invalid(
                OP,
                format!("gate/up rows {} != 2 * width {}", self.rows(), width),
            ));
        }
        self.validate_routed_common(OP, indices, weights, n_tokens, top_k, x, 0)?;
        let needed_act = n_tokens
            .checked_mul(top_k)
            .and_then(|s| s.checked_mul(width))
            .ok_or_else(|| CudaError::invalid(OP, "act span overflows usize"))?;
        if act_out.dtype() != DType::F32 || act_out.len() < needed_act {
            return Err(CudaError::invalid(
                OP,
                format!("act_out must hold {needed_act} f32 values"),
            ));
        }
        let num_experts = dim(OP, "experts", self.experts())?;
        let n_tokens_i32 = dim(OP, "n_tokens", n_tokens)?;
        let top_k_i32 = dim(OP, "top_k", top_k)?;
        let width_i32 = dim(OP, "width", width)?;
        let cols = dim(OP, "cols", self.cols())?;
        let (gate_cap, up_cap) = activation.caps();
        let codes = self.codes.u8_const(OP)?;
        let scales = self.scales.u8_const(OP)?;
        let factors = match &self.factors_dev {
            Some(buf) => buf.f32_const(OP)?,
            None => std::ptr::null(),
        };
        let idx_ptr = indices.i32_const(OP)?;
        let w_ptr = weights.f32_const(OP)?;
        let x_ptr = x.f32_const(OP)?;
        let act_ptr = act_out.f32_ptr(OP)?;
        if self.layout.format == ExpertFormat::MxFp4 {
            return Err(CudaError::invalid(
                OP,
                "MXFP4 is not supported by routed gate_up_act kernels",
            ));
        }
        // SAFETY: buffer dtypes, alignment, and spans were validated above to
        // cover all `experts` stacked weights and `n_tokens * top_k` slots.
        let status = unsafe {
            match self.layout.format {
                ExpertFormat::NvFp4 => ffi::mantleCudaNvfp4RoutedGateUpActF32(
                    codes,
                    scales,
                    factors,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    act_ptr,
                    num_experts,
                    n_tokens_i32,
                    top_k_i32,
                    width_i32,
                    cols,
                    layout as i32,
                    activation.code(),
                    gate_cap,
                    up_cap,
                    cuda.stream,
                ),
                ExpertFormat::MxFp8 => ffi::mantleCudaMxfp8RoutedGateUpActF32(
                    codes,
                    scales,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    act_ptr,
                    num_experts,
                    n_tokens_i32,
                    top_k_i32,
                    width_i32,
                    cols,
                    layout as i32,
                    activation.code(),
                    gate_cap,
                    up_cap,
                    cuda.stream,
                ),
                ExpertFormat::MxFp4 => unreachable!(),
            }
        };
        check(status, OP)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_down_accum_inner(
        &self,
        cuda: &Cuda,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        n_tokens: usize,
        top_k: usize,
        x: &DeviceBuffer,
        x_stride: usize,
        out: &mut DeviceBuffer,
        accumulate: bool,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert routed down accum";
        if n_tokens == 0 || top_k == 0 {
            return Ok(());
        }
        self.validate_routed_common(OP, indices, weights, n_tokens, top_k, x, x_stride)?;
        let needed_out = n_tokens
            .checked_mul(self.rows())
            .ok_or_else(|| CudaError::invalid(OP, "out span overflows usize"))?;
        if out.dtype() != DType::F32 || out.len() < needed_out {
            return Err(CudaError::invalid(
                OP,
                format!("out must hold {needed_out} f32 values"),
            ));
        }
        let num_experts = dim(OP, "experts", self.experts())?;
        let n_tokens_i32 = dim(OP, "n_tokens", n_tokens)?;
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
        let out_ptr = out.f32_ptr(OP)?;
        if self.layout.format == ExpertFormat::MxFp4 {
            return Err(CudaError::invalid(
                OP,
                "MXFP4 is not supported by routed down_accum kernels",
            ));
        }
        // SAFETY: buffer dtypes, alignment, and spans were validated above to
        // cover all `experts` stacked weights and `n_tokens * top_k` slots.
        let status = unsafe {
            match (self.layout.format, n_tokens) {
                (ExpertFormat::NvFp4, 1) => ffi::mantleCudaNvfp4RoutedDownAccumF32(
                    codes,
                    scales,
                    factors,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    out_ptr,
                    i32::from(accumulate),
                    num_experts,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
                (ExpertFormat::MxFp8, 1) => ffi::mantleCudaMxfp8RoutedDownAccumF32(
                    codes,
                    scales,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    out_ptr,
                    i32::from(accumulate),
                    num_experts,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
                (ExpertFormat::NvFp4, _) => ffi::mantleCudaNvfp4RoutedDownAccumBatchF32(
                    codes,
                    scales,
                    factors,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    out_ptr,
                    i32::from(accumulate),
                    num_experts,
                    n_tokens_i32,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
                (ExpertFormat::MxFp8, _) => ffi::mantleCudaMxfp8RoutedDownAccumBatchF32(
                    codes,
                    scales,
                    idx_ptr,
                    w_ptr,
                    x_ptr,
                    out_ptr,
                    i32::from(accumulate),
                    num_experts,
                    n_tokens_i32,
                    top_k_i32,
                    rows,
                    cols,
                    x_stride_i32,
                    cuda.stream,
                ),
                (ExpertFormat::MxFp4, _) => unreachable!(),
            }
        };
        check(status, OP)
    }

    /// Fused down-projection + weighted slot accumulation:
    /// `out[r] = sum_{slot=0..top_k-1} weights[slot] * (W[indices[slot], r] * x[slot * x_stride..])`
    /// (adding into existing `out[r]` when `accumulate` is true).
    #[allow(clippy::too_many_arguments)]
    pub fn routed_down_accum(
        &self,
        cuda: &Cuda,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        top_k: usize,
        x: &DeviceBuffer,
        x_stride: usize,
        out: &mut DeviceBuffer,
        accumulate: bool,
    ) -> Result<(), CudaError> {
        self.routed_down_accum_inner(
            cuda, indices, weights, 1, top_k, x, x_stride, out, accumulate,
        )
    }

    /// Batched fused down-projection + weighted slot accumulation over `n_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_down_accum_batch(
        &self,
        cuda: &Cuda,
        indices: &DeviceBuffer,
        weights: &DeviceBuffer,
        n_tokens: usize,
        top_k: usize,
        x: &DeviceBuffer,
        x_stride: usize,
        out: &mut DeviceBuffer,
        accumulate: bool,
    ) -> Result<(), CudaError> {
        self.routed_down_accum_inner(
            cuda, indices, weights, n_tokens, top_k, x, x_stride, out, accumulate,
        )
    }

    /// Expert-grouped multi-token matmul: each tile in `0..num_tiles` loads
    /// one expert's weight blocks once and dots them against up to 8 input rows
    /// in registers.
    ///
    /// When `in_indices` is `Some`, tile item `p` reads row `in_indices[p]` of
    /// `x`; otherwise it reads row `p`. Likewise `out_indices` selects the
    /// destination row in `y`.
    pub(crate) unsafe fn grouped_matvec(
        &self,
        cuda: &Cuda,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        num_tiles: usize,
        in_indices: Option<*const i32>,
        out_indices: Option<*const i32>,
        x: &DeviceBuffer,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert grouped matvec";
        if num_tiles == 0 {
            return Ok(());
        }
        if x.dtype() != DType::F32 || y.dtype() != DType::F32 {
            return Err(CudaError::invalid(OP, "x and y must be F32"));
        }
        if matches!(
            self.layout.format,
            ExpertFormat::NvFp4 | ExpertFormat::MxFp4
        ) && (!x.address().is_multiple_of(16) || !self.cols().is_multiple_of(16))
        {
            return Err(CudaError::invalid(
                OP,
                "x and cols must be 16-byte aligned for NVFP4",
            ));
        }
        let num_experts = dim(OP, "experts", self.experts())?;
        let num_tiles_i32 = dim(OP, "num_tiles", num_tiles)?;
        let rows = dim(OP, "rows", self.rows())?;
        let cols = dim(OP, "cols", self.cols())?;
        let codes = self.codes.u8_const(OP)?;
        let scales = self.scales.u8_const(OP)?;
        let factors = match &self.factors_dev {
            Some(buf) => buf.f32_const(OP)?,
            None => std::ptr::null(),
        };
        let in_ptr = in_indices.unwrap_or(std::ptr::null());
        let out_ptr = out_indices.unwrap_or(std::ptr::null());
        let x_ptr = x.f32_const(OP)?;
        let y_ptr = y.f32_ptr(OP)?;
        if self.layout.format == ExpertFormat::MxFp4 {
            return Err(CudaError::invalid(
                OP,
                "MXFP4 is not supported by grouped matvec kernels",
            ));
        }
        // SAFETY: caller guarantees the plan pointers hold `num_tiles` tiles
        // whose indices stay within `x` and `y` rows, on a live stream.
        let status = unsafe {
            match self.layout.format {
                ExpertFormat::NvFp4 => ffi::mantleCudaNvfp4GroupedMatVecF32(
                    codes,
                    scales,
                    factors,
                    tile_expert,
                    tile_offset,
                    tile_len,
                    in_ptr,
                    out_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    num_tiles_i32,
                    rows,
                    cols,
                    cuda.stream,
                ),
                ExpertFormat::MxFp8 => ffi::mantleCudaMxfp8GroupedMatVecF32(
                    codes,
                    scales,
                    tile_expert,
                    tile_offset,
                    tile_len,
                    in_ptr,
                    out_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    num_tiles_i32,
                    rows,
                    cols,
                    cuda.stream,
                ),
                ExpertFormat::MxFp4 => unreachable!(),
            }
        };
        check(status, OP)
    }

    /// Runs an expert-grouped BF16 Tensor Core MMA projection (`y = W[e] @ x`)
    /// using tiles of up to `NATIVE_MMA_TILE_N = 32` tokens (`sm_80+`,
    /// `cols % 64 == 0`).
    ///
    /// # Safety
    ///
    /// Caller guarantees the plan pointers hold `num_tiles` tiles whose
    /// `in_indices` / `out_indices` stay within `x` and `y` rows.
    pub(crate) unsafe fn grouped_mma_bf16(
        &self,
        cuda: &Cuda,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        num_tiles: usize,
        in_indices: Option<*const i32>,
        out_indices: Option<*const i32>,
        x_bf16: &DeviceBuffer,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert grouped mma bf16";
        if num_tiles == 0 {
            return Ok(());
        }
        if x_bf16.dtype() != DType::BF16 || y.dtype() != DType::F32 {
            return Err(CudaError::invalid(OP, "x must be BF16 and y must be F32"));
        }
        let num_experts = dim(OP, "experts", self.experts())?;
        let num_tiles_i32 = dim(OP, "num_tiles", num_tiles)?;
        let rows = dim(OP, "rows", self.rows())?;
        let cols = dim(OP, "cols", self.cols())?;
        let codes = self.codes.u8_const(OP)?;
        let scales = self.scales.u8_const(OP)?;
        let factors = match &self.factors_dev {
            Some(buf) => buf.f32_const(OP)?,
            None => std::ptr::null(),
        };
        let in_ptr = in_indices.unwrap_or(std::ptr::null());
        let out_ptr = out_indices.unwrap_or(std::ptr::null());
        let x_ptr = x_bf16.u16_const(OP)?;
        let y_ptr = y.f32_ptr(OP)?;
        if self.layout.format == ExpertFormat::MxFp4 {
            return Err(CudaError::invalid(
                OP,
                "MXFP4 is not supported by grouped MMA kernels",
            ));
        }
        // SAFETY: caller guarantees the plan pointers hold `num_tiles` tiles
        // whose indices stay within `x_bf16` and `y` rows, on a live stream.
        let status = unsafe {
            match self.layout.format {
                ExpertFormat::NvFp4 => ffi::mantleCudaNvfp4GroupedMmaBf16F32(
                    codes,
                    scales,
                    factors,
                    tile_expert,
                    tile_offset,
                    tile_len,
                    in_ptr,
                    out_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    num_tiles_i32,
                    rows,
                    cols,
                    cuda.stream,
                ),
                ExpertFormat::MxFp8 => ffi::mantleCudaMxfp8GroupedMmaBf16F32(
                    codes,
                    scales,
                    tile_expert,
                    tile_offset,
                    tile_len,
                    in_ptr,
                    out_ptr,
                    x_ptr,
                    y_ptr,
                    num_experts,
                    num_tiles_i32,
                    rows,
                    cols,
                    cuda.stream,
                ),
                ExpertFormat::MxFp4 => unreachable!(),
            }
        };
        check(status, OP)
    }

    /// Runs fused expert-grouped gate/up + gated activation directly into BF16
    /// `act_out` using `sm_80+` Tensor Cores (`cols % 64 == 0`).
    ///
    /// # Safety
    ///
    /// Caller guarantees the plan pointers hold `num_tiles` tiles whose
    /// `in_indices` / `out_indices` stay within `x_bf16` and `act_out` rows.
    pub(crate) unsafe fn grouped_gate_up_act_mma_bf16(
        &self,
        cuda: &Cuda,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        num_tiles: usize,
        in_indices: Option<*const i32>,
        out_indices: Option<*const i32>,
        x_bf16: &DeviceBuffer,
        width: usize,
        layout: TableGateUpLayout,
        activation: RoutedActivation,
        act_out: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert grouped gate_up_act mma bf16";
        if num_tiles == 0 {
            return Ok(());
        }
        if x_bf16.dtype() != DType::BF16 || act_out.dtype() != DType::BF16 {
            return Err(CudaError::invalid(OP, "x_bf16 and act_out must be BF16"));
        }
        if self.rows() != 2 * width {
            return Err(CudaError::invalid(
                OP,
                format!("gate/up rows {} != 2 * width {}", self.rows(), 2 * width),
            ));
        }
        let num_experts = dim(OP, "experts", self.experts())?;
        let num_tiles_i32 = dim(OP, "num_tiles", num_tiles)?;
        let width_i32 = dim(OP, "width", width)?;
        let cols = dim(OP, "cols", self.cols())?;
        let codes = self.codes.u8_const(OP)?;
        let scales = self.scales.u8_const(OP)?;
        let factors = match &self.factors_dev {
            Some(buf) => buf.f32_const(OP)?,
            None => std::ptr::null(),
        };
        let in_ptr = in_indices.unwrap_or(std::ptr::null());
        let out_ptr = out_indices.unwrap_or(std::ptr::null());
        let x_ptr = x_bf16.u16_const(OP)?;
        let act_ptr = act_out.u16_ptr(OP)?;
        let (gate_cap, up_cap) = activation.caps();
        if self.layout.format == ExpertFormat::MxFp4 {
            return Err(CudaError::invalid(
                OP,
                "MXFP4 is not supported by grouped gate_up_act MMA kernels",
            ));
        }
        // SAFETY: caller guarantees the plan pointers hold `num_tiles` tiles
        // whose indices stay within `x_bf16` and `act_out` rows, on a live stream.
        let status = unsafe {
            match self.layout.format {
                ExpertFormat::NvFp4 => ffi::mantleCudaNvfp4GroupedGateUpActMmaBf16(
                    codes,
                    scales,
                    factors,
                    tile_expert,
                    tile_offset,
                    tile_len,
                    in_ptr,
                    out_ptr,
                    x_ptr,
                    act_ptr,
                    num_experts,
                    num_tiles_i32,
                    width_i32,
                    cols,
                    layout as i32,
                    activation.code(),
                    gate_cap,
                    up_cap,
                    cuda.stream,
                ),
                ExpertFormat::MxFp8 => ffi::mantleCudaMxfp8GroupedGateUpActMmaBf16(
                    codes,
                    scales,
                    tile_expert,
                    tile_offset,
                    tile_len,
                    in_ptr,
                    out_ptr,
                    x_ptr,
                    act_ptr,
                    num_experts,
                    num_tiles_i32,
                    width_i32,
                    cols,
                    layout as i32,
                    activation.code(),
                    gate_cap,
                    up_cap,
                    cuda.stream,
                ),
                ExpertFormat::MxFp4 => unreachable!(),
            }
        };
        check(status, OP)
    }
}

/// Returns `true` when the active GPU supports `sm_80+` BF16 Tensor Core MMA
/// for native NVFP4/MXFP8 grouped MoE prefill.
pub fn native_mma_supported() -> bool {
    // SAFETY: queries cached compute capability attribute with no pointer args.
    unsafe { ffi::mantleCudaNativeMmaSupported() != 0 }
}
