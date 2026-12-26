//! Routed (mixture-of-experts) FFN on the device.
//!
//! The router matvec, the deterministic top-k, the selected experts' gate/up
//! and down matvecs read straight from native `NVFP4`/`MXFP8` payloads, the
//! gated activation and the weighted accumulation all run on the device. The
//! host sees the block's output rows only.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{
    Blas, Cuda, CudaError, DType, DeviceBuffer, GemmShape, TableFormat, check,
    convert_f32_to_bf16_n, dim, moe_router, moe_router_batch, quant_decode_quantize_x,
    quant_decode_quantize_x_batch, quant_decode_quantize_x_rht64,
    quant_decode_quantize_x_rht64_batch, small_bf16_matvec_f32,
};
use mantle_engine::RouterScore;
use mantle_engine::forward::{moe_routed_rows, moe_routed_rows_supported};
use mantle_engine::model::Mat;
use mantle_engine::runtime::MoELayer;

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
    fn validate_routed_common(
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
        if self.layout.format == ExpertFormat::NvFp4
            && (!x.address().is_multiple_of(16) || !stride_check.is_multiple_of(4))
        {
            return Err(CudaError::invalid(
                op,
                "x and x_stride must be 16-byte aligned for NVFP4",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_matvec_inner(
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
            }
        };
        check(status, OP)
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_down_accum_inner(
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
        if self.layout.format == ExpertFormat::NvFp4
            && (!x.address().is_multiple_of(16) || !self.cols().is_multiple_of(16))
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

fn check_router_buffer(
    op: &'static str,
    router: &DeviceBuffer,
    experts: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    let need = experts
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(op, "router size overflows usize"))?;
    if !matches!(router.dtype(), DType::F32 | DType::BF16) || router.len() < need {
        return Err(CudaError::invalid(
            op,
            format!("router must hold {need} f32 or bf16 values"),
        ));
    }
    Ok(())
}

fn project_router_row(
    cuda: &Cuda,
    blas: &Blas,
    logits: &mut DeviceBuffer,
    router: &DeviceBuffer,
    x: &DeviceBuffer,
    experts: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    project_router_row_opt(cuda, Some(blas), logits, router, x, experts, hidden)
}

fn project_router_row_opt(
    cuda: &Cuda,
    blas: Option<&Blas>,
    logits: &mut DeviceBuffer,
    router: &DeviceBuffer,
    x: &DeviceBuffer,
    experts: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    match router.dtype() {
        DType::BF16 => small_bf16_matvec_f32(cuda, router, x, logits, experts, hidden),
        DType::F32 => {
            let blas = blas.ok_or_else(|| {
                CudaError::invalid("router matvec", "F32 router matvec requires cuBLAS handle")
            })?;
            blas.matvec_f32(logits, router, x, experts, hidden, hidden)
        }
        other => Err(CudaError::invalid(
            "router matvec",
            format!("unsupported router dtype {other:?}"),
        )),
    }
}

/// Projects `x` through `router` (`BF16` or `F32`) and selects the top-k routed
/// experts and weights on the device for a single token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn route_single_token(
    cuda: &Cuda,
    blas: Option<&Blas>,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    experts: usize,
    hidden: usize,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    logits: &mut DeviceBuffer,
    indices: &mut DeviceBuffer,
    weights: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "route_single_token";
    check_router_buffer(OP, router, experts, hidden)?;
    project_router_row_opt(cuda, blas, logits, router, x, experts, hidden)?;
    moe_router(
        cuda,
        logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        indices,
        weights,
    )
}

fn project_router_batch(
    cuda: &Cuda,
    blas: &Blas,
    logits: &mut DeviceBuffer,
    router: &DeviceBuffer,
    x: &DeviceBuffer,
    x_bf16: &mut Option<DeviceBuffer>,
    n: usize,
    experts: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    match router.dtype() {
        DType::BF16 => {
            let need = n * hidden;
            let reuse = x_bf16.as_ref().is_some_and(|b| b.len() >= need);
            if !reuse {
                *x_bf16 = Some(cuda.alloc_bf16(need)?);
            }
            let buf = x_bf16.as_mut().expect("x_bf16 allocated");
            convert_f32_to_bf16_n(cuda, buf, x, need)?;
            blas.gemm_bf16(
                logits,
                router,
                buf,
                GemmShape {
                    rows: experts,
                    n,
                    cols: hidden,
                    stride: hidden,
                },
            )
        }
        DType::F32 => blas.gemm_f32(
            logits,
            router,
            x,
            GemmShape {
                rows: experts,
                n,
                cols: hidden,
                stride: hidden,
            },
        ),
        other => Err(CudaError::invalid(
            "router gemm",
            format!("unsupported router dtype {other:?}"),
        )),
    }
}

fn combine_format_hints(a: i32, b: i32) -> i32 {
    if a == b && a >= 0 { a } else { -1 }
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
    uniform_format: Option<TableFormat>,
    wants_rht64: bool,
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

/// `cudaHostAllocWriteCombined`: bypasses CPU cache on H2D-only staging writes,
/// eliminating read-for-ownership traffic on host RAM during expert streaming.
const CUDA_HOST_ALLOC_WRITE_COMBINED: u32 = 0x04;

unsafe extern "C" {
    fn cudaHostAlloc(ptr: *mut *mut std::ffi::c_void, size: usize, flags: u32) -> i32;
}

/// Page-locked write-combined host byte buffer for asynchronous H2D expert transfers.
struct PinnedByteBuffer {
    ptr: *mut u8,
    len: usize,
}

impl PinnedByteBuffer {
    fn alloc(bytes: usize) -> Result<Self, CudaError> {
        const OP: &str = "cudaHostAlloc (expert stage)";
        if bytes == 0 {
            return Err(CudaError::invalid(OP, "staging size must be non-zero"));
        }
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter and `bytes > 0`.
        let mut code = unsafe { cudaHostAlloc(&mut raw, bytes, CUDA_HOST_ALLOC_WRITE_COMBINED) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot before fallback.
            let _ = unsafe { ffi::cudaGetLastError() };
            raw = std::ptr::null_mut();
            // SAFETY: fallback to default page-locked host allocation.
            code = unsafe { ffi::cudaMallocHost(&mut raw, bytes) };
            if code != ffi::CUDA_SUCCESS {
                // SAFETY: clears sticky thread-local error slot on failure.
                let _ = unsafe { ffi::cudaGetLastError() };
            }
        }
        check(code, OP)?;
        if raw.is_null() {
            return Err(CudaError::invalid(OP, "runtime returned a null pointer"));
        }
        Ok(Self {
            ptr: raw.cast::<u8>(),
            len: bytes,
        })
    }

    fn as_ptr(&self) -> *const u8 {
        self.ptr.cast_const()
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was allocated for `self.len` bytes by `cudaMallocHost`
        // and is uniquely borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedByteBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `cudaMallocHost` and is freed once here.
            unsafe {
                ffi::cudaFreeHost(self.ptr.cast());
            }
        }
    }
}

/// Non-blocking CUDA stream dedicated to host-to-device expert DMA transfers.
struct CopyStream {
    raw: ffi::CudaStream,
}

impl CopyStream {
    fn new() -> Result<Self, CudaError> {
        const OP: &str = "cudaStreamCreateWithFlags";
        let mut raw: ffi::CudaStream = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter.
        let code =
            unsafe { ffi::cudaStreamCreateWithFlags(&mut raw, ffi::CUDA_STREAM_NON_BLOCKING) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, OP)?;
        if raw.is_null() {
            return Err(CudaError::invalid(OP, "runtime returned a null stream"));
        }
        Ok(Self { raw })
    }

    fn upload_u8_at(
        &self,
        dst: &DeviceBuffer,
        byte_offset: usize,
        src: *const u8,
        bytes: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D expert pool)";
        if bytes == 0 {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(OP, "destination range overflows"))?;
        if end > dst.byte_len() {
            return Err(CudaError::invalid(OP, "destination range outside buffer"));
        }
        let base = dst.u8_ptr(OP)?;
        // SAFETY: `byte_offset + bytes <= dst.byte_len()` was validated above,
        // `src` points into a live pinned staging buffer, and `self.raw` is live.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                base.add(byte_offset).cast(),
                src.cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                self.raw,
            )
        };
        check(code, OP)
    }

    fn upload_u16_at(
        &self,
        dst: &DeviceBuffer,
        elem_offset: usize,
        src: *const u8,
        bytes: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D expert scales)";
        if bytes == 0 {
            return Ok(());
        }
        if !bytes.is_multiple_of(2) {
            return Err(CudaError::invalid(OP, "scale byte length must be even"));
        }
        let byte_offset = elem_offset
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "scale offset overflows"))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(OP, "scale destination range overflows"))?;
        if end > dst.byte_len() {
            return Err(CudaError::invalid(OP, "scale range outside buffer"));
        }
        let base = dst.u16_ptr(OP)?;
        // SAFETY: `elem_offset * 2 + bytes <= dst.byte_len()` was validated above,
        // `src` points into a live pinned staging buffer, and `self.raw` is live.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                base.add(elem_offset).cast(),
                src.cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                self.raw,
            )
        };
        check(code, OP)
    }
}

impl Drop for CopyStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` came from `cudaStreamCreateWithFlags` and is freed once.
            unsafe {
                ffi::cudaStreamDestroy(self.raw);
            }
        }
    }
}

/// Non-timing CUDA event coordinating the H2D copy stream and compute stream.
struct AsyncEvent {
    raw: ffi::CudaEvent,
}

impl AsyncEvent {
    fn new() -> Result<Self, CudaError> {
        const OP: &str = "cudaEventCreateWithFlags (moe stream)";
        let mut raw: ffi::CudaEvent = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter.
        let code =
            unsafe { ffi::cudaEventCreateWithFlags(&mut raw, ffi::CUDA_EVENT_DISABLE_TIMING) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, OP)?;
        if raw.is_null() {
            return Err(CudaError::invalid(OP, "runtime returned a null event"));
        }
        Ok(Self { raw })
    }

    fn record(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.raw` and `stream` are live CUDA handles.
        check(
            unsafe { ffi::cudaEventRecord(self.raw, stream) },
            "cudaEventRecord",
        )
    }

    fn wait_on(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.raw` and `stream` are live CUDA handles.
        check(
            unsafe { ffi::cudaStreamWaitEvent(stream, self.raw, 0) },
            "cudaStreamWaitEvent",
        )
    }

    fn synchronize(&self) -> Result<(), CudaError> {
        // SAFETY: `self.raw` is a live CUDA event handle.
        check(
            unsafe { ffi::cudaEventSynchronize(self.raw) },
            "cudaEventSynchronize",
        )
    }
}

impl Drop for AsyncEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` came from `cudaEventCreateWithFlags` and is destroyed once.
            unsafe {
                ffi::cudaEventDestroy(self.raw);
            }
        }
    }
}

/// Shared two-bank pinned staging and copy stream for overlapped MoE prefill
/// expert streaming. Owned by [`TableRoutedBatchScratch`] so one pair of
/// pinned staging buffers serves every host-routed layer in the model.
struct StreamTransfer {
    stream: CopyStream,
    stages: [Option<PinnedByteBuffer>; 2],
    h2d_done: [AsyncEvent; 2],
    h2d_pending: [bool; 2],
    compute_done: [AsyncEvent; 2],
    compute_pending: [bool; 2],
    gu_q_ops: Vec<(usize, usize, usize)>,
    gu_s_ops: Vec<(usize, usize, usize)>,
    dn_q_ops: Vec<(usize, usize, usize)>,
    dn_s_ops: Vec<(usize, usize, usize)>,
}

impl StreamTransfer {
    fn new() -> Result<Self, CudaError> {
        Ok(Self {
            stream: CopyStream::new()?,
            stages: [None, None],
            h2d_done: [AsyncEvent::new()?, AsyncEvent::new()?],
            h2d_pending: [false, false],
            compute_done: [AsyncEvent::new()?, AsyncEvent::new()?],
            compute_pending: [false, false],
            gu_q_ops: Vec::new(),
            gu_s_ops: Vec::new(),
            dn_q_ops: Vec::new(),
            dn_s_ops: Vec::new(),
        })
    }

    fn record_compute_done(
        &mut self,
        bank: usize,
        compute_stream: ffi::CudaStream,
    ) -> Result<(), CudaError> {
        self.compute_done[bank].record(compute_stream)?;
        self.compute_pending[bank] = true;
        Ok(())
    }

    fn wait_compute_on_h2d(&self, bank: usize) -> Result<(), CudaError> {
        if self.compute_pending[bank] {
            self.compute_done[bank].wait_on(self.stream.raw)?;
        }
        Ok(())
    }

    fn record_h2d_done(&mut self, bank: usize) -> Result<(), CudaError> {
        self.h2d_done[bank].record(self.stream.raw)?;
        self.h2d_pending[bank] = true;
        Ok(())
    }

    fn wait_h2d_on_compute(
        &self,
        bank: usize,
        compute_stream: ffi::CudaStream,
    ) -> Result<(), CudaError> {
        if self.h2d_pending[bank] {
            self.h2d_done[bank].wait_on(compute_stream)?;
        }
        Ok(())
    }
}

impl Drop for StreamTransfer {
    fn drop(&mut self) {
        // Ensure no asynchronous DMA still reads `stages` before they are freed.
        for bank in 0..2 {
            if self.h2d_pending[bank] {
                let _ = self.h2d_done[bank].synchronize();
                self.h2d_pending[bank] = false;
            }
        }
    }
}

/// Active transfer context temporarily attached to [`TableExpertPool`] during
/// one `upload` callback in [`routed_table_pooled_chunk`].
struct ActiveTransfer {
    transfer: StreamTransfer,
    bank: usize,
    did_async: bool,
}

/// Groups `(expert, slot)` pairs into maximal contiguous runs `(e0, s0, count)`
/// where both expert id and pool slot advance by +1, coalescing per-expert H2D
/// transfers into single slab copies.
fn contiguous_runs(pairs: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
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

/// Geometry of one stacked level-table matrix when its experts are split
/// across fixed-size slots of a device pool.
struct StackedPoolGeometry {
    expert_q_bytes: usize,
    expert_scale_elems: usize,
    groups_per_row: usize,
    gshift: i32,
    format: TableFormat,
    cols: usize,
}

fn stacked_pool_geometry(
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

fn pool_expert_desc(geo: &StackedPoolGeometry, slot: usize) -> ffi::QuantTableExpertDesc {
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
struct SeparateExpertMeta {
    groups_per_row: i32,
    gshift: i32,
    format: i32,
}

/// Geometry of one separate-expert level-table matrix role (`gate`, `up`, or
/// `down`) when its experts are split across fixed-size slots of a device pool.
struct SeparatePoolGeometry {
    slot_q_bytes: usize,
    slot_scale_elems: usize,
    per_expert: Vec<SeparateExpertMeta>,
    cols: usize,
    uniform_format: Option<TableFormat>,
    wants_rht64: bool,
}

fn separate_pool_geometry(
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

fn separate_pool_desc(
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

enum PoolGeometry {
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
    fn pool_stacked(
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
    fn pool_load(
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
    fn pack_runs_into_stage(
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

    fn pool_rewrite_descs(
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

    fn pool_separate(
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
    fn pool_load_separate(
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
    layout: TableExpertLayout,
    geo: PoolGeometry,
    experts: usize,
    intermediate: usize,
    hidden: usize,
    cap: usize,
    aligned: bool,
    resident: Vec<usize>,
    resident_mask: DeviceBuffer,
    resident_mask_host: Vec<u8>,
    active_transfer: Option<ActiveTransfer>,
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
    fn can_double_buffer(&self) -> bool {
        matches!(self.layout, TableExpertLayout::Stacked { .. })
            && self.cap >= 2
            && self.cap.is_multiple_of(2)
            && self.experts > self.cap
    }

    fn attach_transfer(&mut self, transfer: StreamTransfer, bank: usize) {
        self.active_transfer = Some(ActiveTransfer {
            transfer,
            bank,
            did_async: false,
        });
    }

    fn detach_transfer(&mut self) -> (StreamTransfer, bool) {
        let active = self
            .active_transfer
            .take()
            .expect("active transfer attached");
        (active.transfer, active.did_async)
    }

    fn validate_chunk_ids(&self, op: &'static str, ids: &[usize]) -> Result<(), CudaError> {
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

    fn validate_set_ids(&self, op: &'static str, ids: &[usize]) -> Result<(), CudaError> {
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

    fn record_resident(&mut self, pairs: &[(usize, usize)]) {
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

    /// Quantizes `x` (`hidden` elements) into this scratch's `(x_xq, x_xs)`
    /// once so both a shared expert and [`routed_table_ffn_with_prequant`] can
    /// reuse it without re-quantizing.
    pub fn quantize_x(
        &mut self,
        cuda: &Cuda,
        x: &DeviceBuffer,
        hidden: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "TableRoutedScratch::quantize_x";
        if x.dtype() != DType::F32 || x.len() < hidden {
            return Err(CudaError::invalid(
                OP,
                format!("x must hold at least {hidden} f32 values"),
            ));
        }
        quant_decode_quantize_x(
            cuda,
            &mut self.x_xq,
            &mut self.x_xs,
            x,
            hidden,
            hidden.div_ceil(32),
        )
    }

    /// Replaces the routing buffers with host-selected expert ids and weights.
    pub fn upload_routing(
        &self,
        cuda: &Cuda,
        indices: &[i32],
        weights: &[f32],
    ) -> Result<(), CudaError> {
        const OP: &str = "TableRoutedScratch::upload_routing";
        self.indices.require_len(indices.len(), OP)?;
        self.weights.require_len(weights.len(), OP)?;
        // SAFETY: both host slices are initialised, and a pageable H2D copy
        // staged by cudaMemcpyAsync has consumed them before the call returns.
        let idx_bytes =
            unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), indices.len() * 4) };
        let weight_bytes =
            unsafe { std::slice::from_raw_parts(weights.as_ptr().cast::<u8>(), weights.len() * 4) };
        self.indices.upload_bytes_at(cuda, 0, idx_bytes)?;
        self.weights.upload_bytes_at(cuda, 0, weight_bytes)
    }

    pub(crate) fn routing_buffers(
        &mut self,
    ) -> (&mut DeviceBuffer, &mut DeviceBuffer, &mut DeviceBuffer) {
        (&mut self.logits, &mut self.indices, &mut self.weights)
    }

    pub(crate) fn x_quant_buffers(&self) -> (&DeviceBuffer, &DeviceBuffer) {
        (&self.x_xq, &self.x_xs)
    }
}

/// Scales `y[..n]` by `sigmoid(dot(gate_w[..n], x[..n]))` in one launch.
pub fn dot_sigmoid_scale_f32(
    cuda: &Cuda,
    y: &mut DeviceBuffer,
    gate_w: &DeviceBuffer,
    x: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDotSigmoidScaleF32";
    if y.dtype() != DType::F32 || y.len() < n {
        return Err(CudaError::invalid(
            OP,
            format!("y must hold at least {n} f32 values"),
        ));
    }
    if gate_w.dtype() != DType::F32 || gate_w.len() < n {
        return Err(CudaError::invalid(
            OP,
            format!("gate_w must hold at least {n} f32 values"),
        ));
    }
    if x.dtype() != DType::F32 || x.len() < n {
        return Err(CudaError::invalid(
            OP,
            format!("x must hold at least {n} f32 values"),
        ));
    }
    let n_c = dim(OP, "n", n)?;
    // SAFETY: `y`, `gate_w`, and `x` cover `n` f32 elements on a live stream.
    check(
        unsafe {
            ffi::mantleCudaDotSigmoidScaleF32(
                y.f32_ptr(OP)?,
                gate_w.f32_const(OP)?,
                x.f32_const(OP)?,
                n_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Source of pre-quantized `(x_xq, x_xs)` for [`routed_table_ffn_with_prequant`].
#[derive(Clone, Copy)]
pub enum TablePreQuant<'a> {
    /// Quantize `x` into `scratch.x_xq`/`scratch.x_xs`.
    QuantizeScratch,
    /// `scratch.x_xq`/`scratch.x_xs` already holds quantized `x`.
    ScratchReady,
    /// Caller provides pre-quantized `(xq, xs)`.
    External {
        xq: &'a DeviceBuffer,
        xs: &'a DeviceBuffer,
    },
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
    routed_table_ffn_with_prequant(
        cuda,
        blas,
        x,
        router,
        bias,
        bias_len,
        experts_layout,
        top_k,
        route_scale,
        norm_eps,
        router_score,
        activation,
        scratch,
        out,
        accumulate,
        TablePreQuant::QuantizeScratch,
    )
}

/// [`routed_table_ffn`] that reuses already-quantized `(x_xq, x_xs)` when
/// provided via `pre_quant`.
pub fn routed_table_ffn_with_prequant(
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
    pre_quant: TablePreQuant<'_>,
) -> Result<(), CudaError> {
    routed_table_ffn_inner(
        cuda,
        blas,
        x,
        router,
        bias,
        bias_len,
        experts_layout,
        top_k,
        route_scale,
        norm_eps,
        router_score,
        activation,
        scratch,
        out,
        accumulate,
        pre_quant,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_table_ffn_inner(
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
    pre_quant: TablePreQuant<'_>,
    pending_join: Option<crate::AuxJoinGuard<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn";
    let hidden = experts_layout.hidden();
    let experts = experts_layout.experts();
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
    check_router_buffer(OP, router, experts, hidden)?;
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }

    let x_bpr = hidden.div_ceil(32);
    let gu_rht64 = experts_layout.gate_up_wants_rht64();
    if gu_rht64 {
        quant_decode_quantize_x_rht64(
            cuda,
            &mut scratch.x_xq,
            &mut scratch.x_xs,
            x,
            hidden,
            x_bpr,
        )?;
    } else if matches!(pre_quant, TablePreQuant::QuantizeScratch) {
        quant_decode_quantize_x(cuda, &mut scratch.x_xq, &mut scratch.x_xs, x, hidden, x_bpr)?;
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

    let (x_xq_ptr, x_xs_ptr) = if gu_rht64 {
        (scratch.x_xq.i8_const(OP)?, scratch.x_xs.f32_const(OP)?)
    } else {
        match pre_quant {
            TablePreQuant::QuantizeScratch | TablePreQuant::ScratchReady => {
                (scratch.x_xq.i8_const(OP)?, scratch.x_xs.f32_const(OP)?)
            }
            TablePreQuant::External { xq, xs } => {
                if xq.dtype() != DType::I8 || xq.len() < x_bpr * 32 {
                    return Err(CudaError::invalid(
                        OP,
                        format!("external xq must hold at least {} i8 values", x_bpr * 32),
                    ));
                }
                if xs.dtype() != DType::F32 || xs.len() < x_bpr {
                    return Err(CudaError::invalid(
                        OP,
                        format!("external xs must hold at least {x_bpr} f32 values"),
                    ));
                }
                (xq.i8_const(OP)?, xs.f32_const(OP)?)
            }
        }
    };
    routed_table_direct_steps(
        cuda,
        OP,
        experts_layout,
        &scratch.indices,
        &scratch.weights,
        x_xq_ptr,
        x_xs_ptr,
        &mut scratch.gate_up,
        &mut scratch.act_xq,
        &mut scratch.act_xs,
        out,
        1,
        top_k,
        activation,
        accumulate,
        pending_join,
    )
}

/// Runs one token through a level-table FFN with the routing already in
/// `scratch.indices`/`scratch.weights` (see
/// [`TableRoutedScratch::upload_routing`]), writing `weight * expert(x)`
/// summed over the slots into `out`.
#[allow(clippy::too_many_arguments)]
pub fn routed_table_ffn_prerouted(
    cuda: &Cuda,
    x: &DeviceBuffer,
    layout: &TableExpertLayout,
    top_k: usize,
    activation: RoutedActivation,
    scratch: &mut TableRoutedScratch,
    out: &mut DeviceBuffer,
    accumulate: bool,
    pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_prerouted";
    let hidden = layout.hidden();
    if hidden == 0 || x.dtype() != DType::F32 || x.len() < hidden {
        return Err(CudaError::invalid(
            OP,
            format!("x must hold at least {hidden} f32 values"),
        ));
    }
    let x_bpr = hidden.div_ceil(32);
    let (x_xq_ptr, x_xs_ptr) = if let Some((xq, xs)) = pre_quant
        && !layout.gate_up_wants_rht64()
    {
        (xq.i8_const(OP)?, xs.f32_const(OP)?)
    } else {
        if layout.gate_up_wants_rht64() {
            quant_decode_quantize_x_rht64(
                cuda,
                &mut scratch.x_xq,
                &mut scratch.x_xs,
                x,
                hidden,
                x_bpr,
            )?;
        } else {
            quant_decode_quantize_x(cuda, &mut scratch.x_xq, &mut scratch.x_xs, x, hidden, x_bpr)?;
        }
        (scratch.x_xq.i8_const(OP)?, scratch.x_xs.f32_const(OP)?)
    };
    routed_table_direct_steps(
        cuda,
        OP,
        layout,
        &scratch.indices,
        &scratch.weights,
        x_xq_ptr,
        x_xs_ptr,
        &mut scratch.gate_up,
        &mut scratch.act_xq,
        &mut scratch.act_xs,
        out,
        1,
        top_k,
        activation,
        accumulate,
        None,
    )
}

/// Routes `n` rows (`n <= SMALL_BATCH_DIRECT_MAX`) on the GPU into `scratch`
/// and queues async D2H copies of the `n * top_k` weights and indices into
/// `pinned_dst` with zero host synchronization.
#[allow(clippy::too_many_arguments)]
pub fn route_table_batch_into_pinned(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    layout: &TableExpertLayout,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    scratch: &mut TableRoutedBatchScratch,
    n: usize,
    pinned_dst: &mut crate::PinnedBuffer,
    weights_word_offset: usize,
    indices_word_offset: usize,
) -> Result<(), CudaError> {
    const OP: &str = "route_table_batch_into_pinned";
    if n == 0 || n > SMALL_BATCH_DIRECT_MAX {
        return Err(CudaError::invalid(
            OP,
            format!("n ({n}) must be in 1..={SMALL_BATCH_DIRECT_MAX}"),
        ));
    }
    let hidden = layout.hidden();
    let experts = layout.experts();
    let width = layout.intermediate();
    let bufs = scratch.ensure(cuda, n, experts, top_k, width, hidden)?;
    let cap = bufs.non_pooled_cap(top_k);
    if cap < n {
        return Err(CudaError::invalid(
            OP,
            format!("scratch capacity {cap} < n {n}"),
        ));
    }
    project_router_batch(
        cuda,
        blas,
        &mut bufs.logits,
        router,
        x,
        &mut bufs.x_bf16,
        n,
        experts,
        hidden,
    )?;
    moe_router_batch(
        cuda,
        &mut bufs.logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        n,
        &mut bufs.indices,
        &mut bufs.weights,
    )?;
    let total_slots = n * top_k;
    bufs.weights.download_words_into_pinned_at(
        cuda,
        pinned_dst,
        weights_word_offset,
        total_slots,
    )?;
    bufs.indices.download_words_into_pinned_at(
        cuda,
        pinned_dst,
        indices_word_offset,
        total_slots,
    )?;
    Ok(())
}

/// Masks `scratch` routing on the GPU against `pool`'s resident mask and runs
/// `routed_table_direct_steps` over `n` rows (`n <= SMALL_BATCH_DIRECT_MAX`)
/// with zero host synchronization or routing H2D upload.
#[allow(clippy::too_many_arguments)]
pub fn routed_table_ffn_batch_masked(
    cuda: &Cuda,
    x: &DeviceBuffer,
    pool: &TableExpertPool,
    top_k: usize,
    activation: RoutedActivation,
    scratch: &mut TableRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch_masked";
    if n == 0 || n > SMALL_BATCH_DIRECT_MAX {
        return Err(CudaError::invalid(
            OP,
            format!("n ({n}) must be in 1..={SMALL_BATCH_DIRECT_MAX}"),
        ));
    }
    let layout = pool.layout();
    let hidden = layout.hidden();
    let experts = layout.experts();
    let width = layout.intermediate();
    let x_bpr = hidden.div_ceil(32);
    let bufs = scratch.ensure(cuda, n, experts, top_k, width, hidden)?;
    let cap = bufs.non_pooled_cap(top_k);
    if cap < n {
        return Err(CudaError::invalid(
            OP,
            format!("scratch capacity {cap} < n {n}"),
        ));
    }
    pool.mask_resident_routing(cuda, &mut bufs.indices, &mut bufs.weights, n * top_k)?;
    if layout.gate_up_wants_rht64() {
        quant_decode_quantize_x_rht64_batch(
            cuda,
            &mut bufs.x_xq,
            &mut bufs.x_xs,
            x,
            n,
            hidden,
            x_bpr,
        )?;
    } else {
        quant_decode_quantize_x_batch(cuda, &mut bufs.x_xq, &mut bufs.x_xs, x, n, hidden, x_bpr)?;
    }
    routed_table_direct_steps(
        cuda,
        OP,
        layout,
        &bufs.indices,
        &bufs.weights,
        bufs.x_xq.i8_const(OP)?,
        bufs.x_xs.f32_const(OP)?,
        &mut bufs.gate_up,
        &mut bufs.act_xq,
        &mut bufs.act_xs,
        out,
        n,
        top_k,
        activation,
        accumulate,
        None,
    )
}

/// Direct device-indexed fused gate/up+activation+quant -> down+reduce over
/// `n_tokens` with zero host synchronization.
#[allow(clippy::too_many_arguments)]
fn routed_table_direct_steps(
    cuda: &Cuda,
    op: &'static str,
    experts_layout: &TableExpertLayout,
    indices: &DeviceBuffer,
    weights: &DeviceBuffer,
    x_xq_ptr: *const i8,
    x_xs_ptr: *const f32,
    gate_up_buf: &mut DeviceBuffer,
    act_xq: &mut DeviceBuffer,
    act_xs: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    n_tokens: usize,
    top_k: usize,
    activation: RoutedActivation,
    accumulate: bool,
    pending_join: Option<crate::AuxJoinGuard<'_>>,
) -> Result<(), CudaError> {
    let hidden = experts_layout.hidden();
    let experts = experts_layout.experts();
    let width = experts_layout.intermediate();
    let x_bpr = hidden.div_ceil(32);
    let act_bpr = width.div_ceil(32);
    let idx_ptr = indices.i32_const(op)?;
    let w_ptr = weights.f32_const(op)?;
    let n_tokens_c = dim(op, "n_tokens", n_tokens)?;
    let top_k_c = dim(op, "top_k", top_k)?;
    let experts_c = dim(op, "experts", experts)?;
    let hidden_c = dim(op, "hidden", hidden)?;
    let width_c = dim(op, "width", width)?;
    let x_bpr_c = dim(op, "x_bpr", x_bpr)?;
    let act_bpr_c = dim(op, "act_bpr", act_bpr)?;
    let (gate_cap, up_cap) = activation.caps();
    let gu_hint = experts_layout.gate_up_format_hint();
    let down_rht64 = experts_layout.down_wants_rht64();

    let (down, gu_layout) = match experts_layout {
        TableExpertLayout::Separate { gate, up, down } => {
            if gate.wants_rht64() != up.wants_rht64() {
                return Err(CudaError::invalid(
                    op,
                    "separate MoE gate and up pools must agree on RHT-64 basis",
                ));
            }
            if gate.experts() != experts
                || up.experts() != experts
                || gate.rows() != width
                || up.rows() != width
                || gate.cols() != hidden
                || up.cols() != hidden
            {
                return Err(CudaError::invalid(op, "separate expert shape mismatch"));
            }
            if down_rht64 {
                check(
                    unsafe {
                        ffi::mantleCudaMoeTableGateUpDp4aBatch(
                            gate.q.u8_const(op)?,
                            gate.scales.u16_const(op)?,
                            gate.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            up.q.u8_const(op)?,
                            up.scales.u16_const(op)?,
                            up.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            idx_ptr,
                            x_xq_ptr,
                            x_xs_ptr,
                            gate_up_buf.f32_ptr(op)?,
                            width_c,
                            n_tokens_c,
                            top_k_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            gu_hint,
                            cuda.stream,
                        )
                    },
                    op,
                )?;
            } else {
                // SAFETY: descriptors cover `[experts, width, hidden]` and
                // `act_xq`/`act_xs` hold `n_tokens * top_k` slots on a live stream.
                check(
                    unsafe {
                        ffi::mantleCudaMoeTableGateUpActQuantDp4a(
                            gate.q.u8_const(op)?,
                            gate.scales.u16_const(op)?,
                            gate.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            up.q.u8_const(op)?,
                            up.scales.u16_const(op)?,
                            up.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            idx_ptr,
                            x_xq_ptr,
                            x_xs_ptr,
                            act_xq.i8_ptr(op)?,
                            act_xs.f32_ptr(op)?,
                            width_c,
                            n_tokens_c,
                            top_k_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            act_bpr_c,
                            TableGateUpLayout::Halves as i32,
                            activation.code(),
                            gate_cap,
                            up_cap,
                            gu_hint,
                            cuda.stream,
                        )
                    },
                    op,
                )?;
            }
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
                return Err(CudaError::invalid(op, "stacked gate_up shape mismatch"));
            }
            if down_rht64 {
                let gu_rows_c = dim(op, "gate_up_rows", 2 * width)?;
                check(
                    unsafe {
                        ffi::mantleCudaMoeTableGateUpDp4aBatch(
                            gate_up.q.u8_const(op)?,
                            gate_up.scales.u16_const(op)?,
                            gate_up
                                .desc
                                .u8_const(op)?
                                .cast::<ffi::QuantTableExpertDesc>(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            idx_ptr,
                            x_xq_ptr,
                            x_xs_ptr,
                            gate_up_buf.f32_ptr(op)?,
                            gu_rows_c,
                            n_tokens_c,
                            top_k_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            gu_hint,
                            cuda.stream,
                        )
                    },
                    op,
                )?;
            } else {
                // SAFETY: descriptors cover `[experts, 2 * width, hidden]` and
                // `act_xq`/`act_xs` hold `n_tokens * top_k` slots on a live stream.
                check(
                    unsafe {
                        ffi::mantleCudaMoeTableGateUpActQuantDp4a(
                            gate_up.q.u8_const(op)?,
                            gate_up.scales.u16_const(op)?,
                            gate_up
                                .desc
                                .u8_const(op)?
                                .cast::<ffi::QuantTableExpertDesc>(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            idx_ptr,
                            x_xq_ptr,
                            x_xs_ptr,
                            act_xq.i8_ptr(op)?,
                            act_xs.f32_ptr(op)?,
                            width_c,
                            n_tokens_c,
                            top_k_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            act_bpr_c,
                            *layout as i32,
                            activation.code(),
                            gate_cap,
                            up_cap,
                            gu_hint,
                            cuda.stream,
                        )
                    },
                    op,
                )?;
            }
            (down, *layout)
        }
    };

    if down_rht64 {
        let total_slots_c = dim(op, "total_slots", n_tokens * top_k)?;
        check(
            unsafe {
                ffi::mantleCudaMoeActQuantizeRht64(
                    gate_up_buf.f32_const(op)?,
                    act_xq.i8_ptr(op)?,
                    act_xs.f32_ptr(op)?,
                    width_c,
                    act_bpr_c,
                    total_slots_c,
                    gu_layout as i32,
                    activation.code(),
                    gate_cap,
                    up_cap,
                    cuda.stream,
                )
            },
            op,
        )?;
    }

    if let Some(join) = pending_join {
        join.join()?;
    }

    let down_hint = down.format_hint();
    // SAFETY: `down` descriptors cover `[experts, hidden, width]` and `out`
    // holds `n_tokens * hidden` floats on a live stream.
    check(
        unsafe {
            if n_tokens == 1 {
                ffi::mantleCudaMoeTableDownAccumDp4a(
                    down.q.u8_const(op)?,
                    down.scales.u16_const(op)?,
                    down.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                    idx_ptr,
                    w_ptr,
                    act_xq.i8_const(op)?,
                    act_xs.f32_const(op)?,
                    out.f32_ptr(op)?,
                    i32::from(accumulate),
                    hidden_c,
                    width_c,
                    act_bpr_c,
                    top_k_c,
                    experts_c,
                    down_hint,
                    cuda.stream,
                )
            } else {
                ffi::mantleCudaMoeTableDownAccumDp4aBatch(
                    down.q.u8_const(op)?,
                    down.scales.u16_const(op)?,
                    down.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                    idx_ptr,
                    w_ptr,
                    act_xq.i8_const(op)?,
                    act_xs.f32_const(op)?,
                    out.f32_ptr(op)?,
                    i32::from(accumulate),
                    hidden_c,
                    width_c,
                    act_bpr_c,
                    n_tokens_c,
                    top_k_c,
                    experts_c,
                    down_hint,
                    cuda.stream,
                )
            }
        },
        op,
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

/// Applies the block activation across `slots` vectors of width `width` in `gate_up`.
fn activate(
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

/// Batched deterministic slot-order weighted reduction over `n_tokens` rows.
#[allow(clippy::too_many_arguments)]
fn weighted_reduce_batch(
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
const MOE_BATCH_TILE_M: usize = 8;

/// Token tile width shared with `QD_MOE_MMA_BN` for INT8 Tensor Core table MoE.
const TABLE_MMA_TILE_M: usize = 32;

/// True when `moe_table_grouped_mma_kernel` can execute both `gate_up` and
/// `down` for `experts_layout` on this device (`sm_80+`, uniform format per
/// projection, 32-column aligned, and 64-row aligned for split gate/up).
fn table_grouped_use_mma(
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
const NATIVE_MMA_TILE_N: usize = 32;

/// K-dimension alignment required by `native_grouped_mma_bf16_*` (`NE_MMA_BK`).
const NATIVE_MMA_BK: usize = 64;

/// Maximum tokens grouped in one native MMA MoE batch chunk.
const NATIVE_MMA_MAX_CHUNK: usize = 512;

/// Target cap on temporary native MMA MoE prefill batch scratch (bytes).
const NATIVE_MMA_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Small-batch threshold below which MoE verification/prefill executes
/// directly with device-indexed slots and zero host synchronization.
/// Maximum rows handled by the direct prerouted batch helpers.
pub const SMALL_BATCH_DIRECT_MAX: usize = 8;

/// Target cap on temporary MoE prefill batch scratch (bytes).
const MOE_BATCH_BUDGET_BYTES: usize = 32 * 1024 * 1024;

/// Maximum tokens grouped in one non-pooled MoE batch chunk.
const MOE_BATCH_MAX_CHUNK: usize = 256;

/// Target cap on temporary pooled MoE prefill batch scratch (bytes).
/// Pooled streaming re-transfers host experts over PCIe on every token chunk,
/// so keeping the whole prefill batch in one chunk amortises PCIe bandwidth.
const POOLED_MOE_BATCH_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Maximum tokens grouped in one pooled MoE batch chunk.
const POOLED_MOE_BATCH_MAX_CHUNK: usize = 1024;

/// Free VRAM floor preserved when sizing temporary pooled MoE batch scratch
/// so cuBLAS workspaces still allocate cleanly.
const POOLED_MOE_SCRATCH_HEADROOM: usize = 64 << 20;

fn choose_chunk_cap(n: usize, per_token_bytes: usize) -> usize {
    (MOE_BATCH_BUDGET_BYTES / per_token_bytes.max(1))
        .clamp(1, MOE_BATCH_MAX_CHUNK)
        .min(n.max(1))
}

fn choose_pooled_chunk_cap(n: usize, per_token_bytes: usize) -> usize {
    (POOLED_MOE_BATCH_BUDGET_BYTES / per_token_bytes.max(1))
        .clamp(1, POOLED_MOE_BATCH_MAX_CHUNK)
        .min(n.max(1))
}

#[derive(Default)]
struct HostGroupScratch {
    indices: Vec<i32>,
    counts: Vec<usize>,
    offsets: Vec<usize>,
    plan: Vec<i32>,
}

#[derive(Clone, Copy)]
struct GroupedPlan {
    num_tiles: usize,
    total_active: usize,
}

/// Groups valid `(token, slot)` assignments by `expert_id` via counting sort
/// and splits each active expert's range into tiles of up to `tile_m`.
///
/// Packs `[tile_expert, tile_offset, tile_len, sorted_tokens, sorted_slots]`
/// into `host.plan` for one small H2D upload.
fn build_expert_groups_tiled(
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

struct PlanPtrs {
    tile_expert: *const i32,
    tile_offset: *const i32,
    tile_len: *const i32,
    sorted_tokens: *const i32,
    sorted_slots: *const i32,
}

fn plan_ptrs(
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

struct TableBatchBufs {
    cap_tokens: usize,
    gate_up_rows: usize,
    logits: DeviceBuffer,
    indices: DeviceBuffer,
    weights: DeviceBuffer,
    plan: DeviceBuffer,
    x_xq: DeviceBuffer,
    x_xs: DeviceBuffer,
    x_bf16: Option<DeviceBuffer>,
    gate_up: DeviceBuffer,
    act_xq: DeviceBuffer,
    act_xs: DeviceBuffer,
    expert_out: DeviceBuffer,
    chunk_in: Option<DeviceBuffer>,
    chunk_out: Option<DeviceBuffer>,
}

impl TableBatchBufs {
    fn alloc(
        cuda: &Cuda,
        cap_tokens: usize,
        gate_up_rows: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
        need_chunk_io: bool,
    ) -> Result<Self, CudaError> {
        let slots = cap_tokens * top_k;
        let gu_rows = gate_up_rows.max(1);
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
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
        Ok(Self {
            cap_tokens,
            gate_up_rows: gu_rows,
            logits: cuda.alloc_f32(cap_tokens * experts)?,
            indices: cuda.alloc_i32(slots)?,
            weights: cuda.alloc_f32(slots)?,
            plan: cuda.alloc_i32(5 * slots)?,
            x_xq: cuda.alloc_i8(cap_tokens * x_bpr * 32)?,
            x_xs: cuda.alloc_f32(cap_tokens * x_bpr)?,
            x_bf16: None,
            gate_up: cuda.alloc_f32(gu_rows * 2 * width)?,
            act_xq: cuda.alloc_i8(gu_rows * act_bpr * 32)?,
            act_xs: cuda.alloc_f32(gu_rows * act_bpr)?,
            expert_out: cuda.alloc_f32(slots * hidden)?,
            chunk_in,
            chunk_out,
        })
    }

    fn non_pooled_cap(&self, top_k: usize) -> usize {
        self.cap_tokens.min(self.gate_up_rows / top_k.max(1))
    }

    fn ensure_gate_up_rows(
        &mut self,
        cuda: &Cuda,
        need_rows: usize,
        width: usize,
    ) -> Result<(), CudaError> {
        let act_bpr = width.div_ceil(32);
        if self.gate_up_rows >= need_rows
            && self.gate_up.len() >= need_rows * 2 * width
            && self.act_xq.len() >= need_rows * act_bpr * 32
            && self.act_xs.len() >= need_rows * act_bpr
        {
            return Ok(());
        }
        let rows = need_rows.max(1);
        self.gate_up = cuda.alloc_f32(rows * 2 * width)?;
        self.act_xq = cuda.alloc_i8(rows * act_bpr * 32)?;
        self.act_xs = cuda.alloc_f32(rows * act_bpr)?;
        self.gate_up_rows = rows;
        Ok(())
    }

    fn covers(&self, n: usize, experts: usize, top_k: usize, width: usize, hidden: usize) -> bool {
        let cap = self.non_pooled_cap(top_k);
        if cap == 0 {
            return false;
        }
        let slots = cap * top_k;
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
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
            && self.x_xq.len() >= cap * x_bpr * 32
            && self.x_xs.len() >= cap * x_bpr
            && self.gate_up.len() >= slots * 2 * width
            && self.act_xq.len() >= slots * act_bpr * 32
            && self.act_xs.len() >= slots * act_bpr
            && self.expert_out.len() >= slots * hidden
            && io_ok
    }

    fn covers_pooled(
        &self,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> bool {
        let cap = self.cap_tokens;
        let slots = cap * top_k;
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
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
            && self.x_xq.len() >= cap * x_bpr * 32
            && self.x_xs.len() >= cap * x_bpr
            && self.gate_up.len() >= self.gate_up_rows * 2 * width
            && self.act_xq.len() >= self.gate_up_rows * act_bpr * 32
            && self.act_xs.len() >= self.gate_up_rows * act_bpr
            && self.expert_out.len() >= slots * hidden
            && io_ok
    }
}

/// Reusable prefill-scoped scratch for [`routed_table_ffn_batch`] and
/// [`routed_table_ffn_batch_pooled`].
///
/// Allocates lazily on first use with a bounded temporary VRAM budget and
/// releases all device memory and pinned staging buffers when dropped, leaving
/// load-time residency budgets untouched.
#[derive(Default)]
pub struct TableRoutedBatchScratch {
    bufs: Option<TableBatchBufs>,
    host: HostGroupScratch,
    transfer: Option<StreamTransfer>,
}

impl TableRoutedBatchScratch {
    pub(crate) fn direct_cap(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> Result<usize, CudaError> {
        let target = n.clamp(1, SMALL_BATCH_DIRECT_MAX);
        let bufs = self.ensure(cuda, target, experts, top_k, width, hidden)?;
        Ok(bufs.non_pooled_cap(top_k).min(SMALL_BATCH_DIRECT_MAX))
    }

    fn ensure(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> Result<&mut TableBatchBufs, CudaError> {
        let x_bpr = hidden.div_ceil(32);
        let act_bpr = width.div_ceil(32);
        let per_tok =
            experts * 4 + top_k * (28 + 2 * width * 4 + act_bpr * 36 + hidden * 4) + x_bpr * 36;
        let target = choose_chunk_cap(n, per_tok);
        let reuse = self.bufs.as_ref().is_some_and(|b| {
            b.non_pooled_cap(top_k) >= target && b.covers(n, experts, top_k, width, hidden)
        });
        if !reuse {
            self.bufs = None;
            let mut cap = target;
            loop {
                match TableBatchBufs::alloc(
                    cuda,
                    cap,
                    cap * top_k,
                    experts,
                    top_k,
                    width,
                    hidden,
                    n > cap,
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
        Ok(self.bufs.as_mut().expect("table batch bufs allocated"))
    }

    /// Allocates or reuses scratch for pooled streaming, decoupling
    /// `gate_up`/`act` rows (only needed for one expert chunk at a time) from
    /// `cap_tokens` so larger prompt batches stream host experts in one pass.
    fn ensure_pooled(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
        pool_step: usize,
    ) -> Result<&mut TableBatchBufs, CudaError> {
        let x_bpr = hidden.div_ceil(32);
        let per_tok = experts * 4 + top_k * (28 + hidden * 4) + x_bpr * 36;
        let target = choose_pooled_chunk_cap(n, per_tok);
        let reuse = self.bufs.as_ref().is_some_and(|b| {
            b.cap_tokens >= target && b.covers_pooled(n, experts, top_k, width, hidden)
        });
        if !reuse {
            // Preserve existing `gate_up_rows` when non-pooled device layers
            // share this scratch so they do not reallocate on the next pass.
            let preserve_gu = self.bufs.as_ref().map_or(0, |b| b.gate_up_rows);
            let need_non_pooled_io = preserve_gu > 0 && n > (preserve_gu / top_k.max(1));
            self.bufs = None;
            let mut cap = target;
            loop {
                let est_chunk_rows = (cap * top_k * pool_step.max(1))
                    .div_ceil(experts.max(1))
                    .saturating_mul(2)
                    .clamp(top_k * 8, cap * top_k);
                let gu_rows = est_chunk_rows.max(preserve_gu).min(cap * top_k);
                let need_io = n > cap || need_non_pooled_io;
                match TableBatchBufs::alloc(
                    cuda, cap, gu_rows, experts, top_k, width, hidden, need_io,
                ) {
                    Ok(bufs) => {
                        let headroom_ok = cap == 1
                            || cuda
                                .mem_info()
                                .is_ok_and(|(free, _)| free >= POOLED_MOE_SCRATCH_HEADROOM);
                        if headroom_ok {
                            self.bufs = Some(bufs);
                            break;
                        }
                        drop(bufs);
                        cap = (cap / 2).max(1);
                    }
                    Err(_) if cap > 1 => cap = (cap / 2).max(1),
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(self.bufs.as_mut().expect("table batch bufs allocated"))
    }

    pub(crate) fn preallocate(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> Result<(), CudaError> {
        self.ensure(cuda, n, experts, top_k, width, hidden)
            .map(|_| ())
    }
}

/// Launches the expert-grouped gate/up projection for either separate or
/// stacked level-table layouts, returning the paired `down` matrix and the
/// row layout written into `gate_out`.
#[allow(clippy::too_many_arguments)]
fn launch_table_grouped_gate_up<'a>(
    cuda: &Cuda,
    op: &'static str,
    experts_layout: &'a TableExpertLayout,
    ptrs: &PlanPtrs,
    xq: *const i8,
    xs: *const f32,
    gate_out: *mut f32,
    width: usize,
    num_tiles_c: i32,
    experts_c: i32,
    hidden_c: i32,
    x_bpr_c: i32,
    use_mma: bool,
) -> Result<(&'a TableExpertMatrix, TableGateUpLayout), CudaError> {
    let gu_hint = experts_layout.gate_up_format_hint();
    match experts_layout {
        TableExpertLayout::Separate { gate, up, down } => {
            let rows_c = dim(op, "intermediate", width)?;
            // SAFETY: descriptors cover `[experts, width, hidden]`, `ptrs`
            // hold validated tiles, and `gate_out` holds `n * top_k * 2 * width`
            // floats on a live stream.
            check(
                unsafe {
                    if use_mma {
                        ffi::mantleCudaMoeTableGroupedMma(
                            gate.q.u8_const(op)?,
                            gate.scales.u16_const(op)?,
                            gate.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            up.q.u8_const(op)?,
                            up.scales.u16_const(op)?,
                            up.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            gu_hint,
                            cuda.stream,
                        )
                    } else {
                        ffi::mantleCudaMoeTableGroupedDp4a(
                            gate.q.u8_const(op)?,
                            gate.scales.u16_const(op)?,
                            gate.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            up.q.u8_const(op)?,
                            up.scales.u16_const(op)?,
                            up.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            cuda.stream,
                        )
                    }
                },
                op,
            )?;
            Ok((down, TableGateUpLayout::Halves))
        }
        TableExpertLayout::Stacked {
            gate_up,
            down,
            layout,
        } => {
            let rows_c = dim(op, "gate_up_rows", 2 * width)?;
            // SAFETY: descriptors cover `[experts, 2 * width, hidden]`, `ptrs`
            // hold validated tiles, and `gate_out` holds `n * top_k * 2 * width`
            // floats on a live stream.
            check(
                unsafe {
                    if use_mma {
                        ffi::mantleCudaMoeTableGroupedMma(
                            gate_up.q.u8_const(op)?,
                            gate_up.scales.u16_const(op)?,
                            gate_up
                                .desc
                                .u8_const(op)?
                                .cast::<ffi::QuantTableExpertDesc>(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            gu_hint,
                            cuda.stream,
                        )
                    } else {
                        ffi::mantleCudaMoeTableGroupedDp4a(
                            gate_up.q.u8_const(op)?,
                            gate_up.scales.u16_const(op)?,
                            gate_up
                                .desc
                                .u8_const(op)?
                                .cast::<ffi::QuantTableExpertDesc>(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ptrs.tile_expert,
                            ptrs.tile_offset,
                            ptrs.tile_len,
                            ptrs.sorted_tokens,
                            std::ptr::null(),
                            xq,
                            xs,
                            gate_out,
                            rows_c,
                            num_tiles_c,
                            experts_c,
                            hidden_c,
                            x_bpr_c,
                            cuda.stream,
                        )
                    }
                },
                op,
            )?;
            Ok((down, *layout))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_table_grouped_down(
    cuda: &Cuda,
    op: &'static str,
    down: &TableExpertMatrix,
    ptrs: &PlanPtrs,
    act_xq: *const i8,
    act_xs: *const f32,
    expert_out: *mut f32,
    hidden_c: i32,
    num_tiles_c: i32,
    experts_c: i32,
    width_c: i32,
    act_bpr_c: i32,
    use_mma: bool,
) -> Result<(), CudaError> {
    // SAFETY: `down` covers `[experts, hidden, width]`, `act_xq`/`act_xs` hold
    // contiguous grouped rows, and `expert_out` holds `n * top_k * hidden`.
    check(
        unsafe {
            if use_mma {
                ffi::mantleCudaMoeTableGroupedMma(
                    down.q.u8_const(op)?,
                    down.scales.u16_const(op)?,
                    down.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    std::ptr::null(),
                    ptrs.sorted_slots,
                    act_xq,
                    act_xs,
                    expert_out,
                    hidden_c,
                    num_tiles_c,
                    experts_c,
                    width_c,
                    act_bpr_c,
                    down.format_hint(),
                    cuda.stream,
                )
            } else {
                ffi::mantleCudaMoeTableGroupedDp4a(
                    down.q.u8_const(op)?,
                    down.scales.u16_const(op)?,
                    down.desc.u8_const(op)?.cast::<ffi::QuantTableExpertDesc>(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ptrs.tile_expert,
                    ptrs.tile_offset,
                    ptrs.tile_len,
                    std::ptr::null(),
                    ptrs.sorted_slots,
                    act_xq,
                    act_xs,
                    expert_out,
                    hidden_c,
                    num_tiles_c,
                    experts_c,
                    width_c,
                    act_bpr_c,
                    cuda.stream,
                )
            }
        },
        op,
    )
}

#[allow(clippy::too_many_arguments)]
fn routed_table_chunk(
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
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch";
    let hidden = experts_layout.hidden();
    let experts = experts_layout.experts();
    let width = experts_layout.intermediate();
    let x_bpr = hidden.div_ceil(32);
    let act_bpr = width.div_ceil(32);

    project_router_batch(
        cuda,
        blas,
        &mut bufs.logits,
        router,
        x,
        &mut bufs.x_bf16,
        n,
        experts,
        hidden,
    )?;
    moe_router_batch(
        cuda,
        &mut bufs.logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        n,
        &mut bufs.indices,
        &mut bufs.weights,
    )?;

    let gu_rht64 = experts_layout.gate_up_wants_rht64();
    if n <= SMALL_BATCH_DIRECT_MAX {
        if gu_rht64 {
            quant_decode_quantize_x_rht64_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        } else {
            quant_decode_quantize_x_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        }
        return routed_table_direct_steps(
            cuda,
            OP,
            experts_layout,
            &bufs.indices,
            &bufs.weights,
            bufs.x_xq.i8_const(OP)?,
            bufs.x_xs.f32_const(OP)?,
            &mut bufs.gate_up,
            &mut bufs.act_xq,
            &mut bufs.act_xs,
            out,
            n,
            top_k,
            activation,
            accumulate,
            None,
        );
    }

    let use_mma = table_grouped_use_mma(cuda, experts_layout, width, hidden);
    let tile_m = if use_mma {
        TABLE_MMA_TILE_M
    } else {
        MOE_BATCH_TILE_M
    };
    host.indices.resize(n * top_k, 0);
    bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
    let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);

    if grouped.num_tiles > 0 {
        bufs.plan.upload_i32_prefix(cuda, &host.plan)?;
        if gu_rht64 {
            quant_decode_quantize_x_rht64_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        } else {
            quant_decode_quantize_x_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        }
        let ptrs = plan_ptrs(&bufs.plan, grouped, OP)?;

        let num_tiles_c = dim(OP, "num_tiles", grouped.num_tiles)?;
        let experts_c = dim(OP, "experts", experts)?;
        let hidden_c = dim(OP, "hidden", hidden)?;
        let x_bpr_c = dim(OP, "x_bpr", x_bpr)?;
        let x_xq_ptr = bufs.x_xq.i8_const(OP)?;
        let x_xs_ptr = bufs.x_xs.f32_const(OP)?;
        let gu_out_ptr = bufs.gate_up.f32_ptr(OP)?;

        let (down, gu_layout) = launch_table_grouped_gate_up(
            cuda,
            OP,
            experts_layout,
            &ptrs,
            x_xq_ptr,
            x_xs_ptr,
            gu_out_ptr,
            width,
            num_tiles_c,
            experts_c,
            hidden_c,
            x_bpr_c,
            use_mma,
        )?;

        let width_c = dim(OP, "width", width)?;
        let act_bpr_c = dim(OP, "act_bpr", act_bpr)?;
        let active_c = dim(OP, "total_active", grouped.total_active)?;
        let (gate_cap, up_cap) = activation.caps();
        // SAFETY: `gate_up` holds `total_active * 2 * width`, `act_xq` holds
        // `total_active * act_bpr * 32`, and `act_xs` holds `total_active * act_bpr`.
        let down_rht64 = down.wants_rht64();
        check(
            unsafe {
                if down_rht64 {
                    ffi::mantleCudaMoeActQuantizeRht64(
                        bufs.gate_up.f32_const(OP)?,
                        bufs.act_xq.i8_ptr(OP)?,
                        bufs.act_xs.f32_ptr(OP)?,
                        width_c,
                        act_bpr_c,
                        active_c,
                        gu_layout as i32,
                        activation.code(),
                        gate_cap,
                        up_cap,
                        cuda.stream,
                    )
                } else {
                    ffi::mantleCudaMoeActQuantize(
                        bufs.gate_up.f32_const(OP)?,
                        bufs.act_xq.i8_ptr(OP)?,
                        bufs.act_xs.f32_ptr(OP)?,
                        width_c,
                        act_bpr_c,
                        active_c,
                        gu_layout as i32,
                        activation.code(),
                        gate_cap,
                        up_cap,
                        cuda.stream,
                    )
                }
            },
            OP,
        )?;

        launch_table_grouped_down(
            cuda,
            OP,
            down,
            &ptrs,
            bufs.act_xq.i8_const(OP)?,
            bufs.act_xs.f32_const(OP)?,
            bufs.expert_out.f32_ptr(OP)?,
            hidden_c,
            num_tiles_c,
            experts_c,
            width_c,
            act_bpr_c,
            use_mma,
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

/// Runs `n` tokens through a level-table (`nq4` / `tq`) routed MoE block using
/// batched routing and expert-grouped multi-token GPU kernels.
#[allow(clippy::too_many_arguments)]
pub fn routed_table_ffn_batch(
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
    scratch: &mut TableRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch";
    if n == 0 {
        return Ok(());
    }
    let hidden = experts_layout.hidden();
    let experts = experts_layout.experts();
    let width = experts_layout.intermediate();
    if hidden == 0 || top_k == 0 || top_k > experts {
        return Err(CudaError::invalid(
            OP,
            format!("invalid routed shape: hidden {hidden}, top_k {top_k}, experts {experts}"),
        ));
    }
    let io_need = n
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n * hidden overflows usize"))?;
    if x.dtype() != DType::F32 || x.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("x must hold at least {io_need} f32 values"),
        ));
    }
    if out.dtype() != DType::F32 || out.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("out must hold at least {io_need} f32 values"),
        ));
    }
    check_router_buffer(OP, router, experts, hidden)?;
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }
    match experts_layout {
        TableExpertLayout::Separate { gate, up, .. } => {
            if gate.experts() != experts
                || up.experts() != experts
                || gate.rows() != width
                || up.rows() != width
                || gate.cols() != hidden
                || up.cols() != hidden
            {
                return Err(CudaError::invalid(OP, "separate expert shape mismatch"));
            }
        }
        TableExpertLayout::Stacked { gate_up, .. } => {
            if gate_up.experts() != experts
                || gate_up.rows() != 2 * width
                || gate_up.cols() != hidden
            {
                return Err(CudaError::invalid(OP, "stacked gate_up shape mismatch"));
            }
        }
    }

    let cap = scratch
        .ensure(cuda, n, experts, top_k, width, hidden)?
        .non_pooled_cap(top_k);
    let bufs = scratch.bufs.as_mut().expect("table batch bufs allocated");
    let host = &mut scratch.host;
    if n <= cap {
        return routed_table_chunk(
            cuda,
            blas,
            x,
            router,
            bias,
            bias_len,
            experts_layout,
            top_k,
            route_scale,
            norm_eps,
            router_score,
            activation,
            bufs,
            host,
            out,
            n,
            accumulate,
        );
    }

    let chunk_in = bufs.chunk_in.take().expect("chunk_in allocated");
    let mut chunk_out = bufs.chunk_out.take().expect("chunk_out allocated");
    let mut result = Ok(());
    for start in (0..n).step_by(cap) {
        let cur = (n - start).min(cap);
        let elems = cur * hidden;
        let step = (|| -> Result<(), CudaError> {
            chunk_in.copy_device_range(cuda, &chunk_in, 0, x, start * hidden, elems)?;
            if accumulate {
                chunk_out.copy_device_range(cuda, &chunk_out, 0, out, start * hidden, elems)?;
            }
            routed_table_chunk(
                cuda,
                blas,
                &chunk_in,
                router,
                bias,
                bias_len,
                experts_layout,
                top_k,
                route_scale,
                norm_eps,
                router_score,
                activation,
                bufs,
                host,
                &mut chunk_out,
                cur,
                accumulate,
            )?;
            out.copy_device_range(cuda, out, start * hidden, &chunk_out, 0, elems)
        })();
        if let Err(err) = step {
            result = Err(err);
            break;
        }
    }
    bufs.chunk_in = Some(chunk_in);
    bufs.chunk_out = Some(chunk_out);
    result
}

/// Plan pointers for the tile range `tile_offset .. tile_offset + tile_count`
/// of a full grouped plan uploaded by `build_expert_groups`. Tile offsets are
/// rebased to `0..rows` per expert chunk so intermediate `gate_up` and
/// `act_xq`/`act_xs` buffers only need one chunk's rows at a time, while
/// `sorted_tokens` and `sorted_slots` advance by `row_offset` into the global
/// sorted-row tables.
fn pooled_plan_ptrs(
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

struct PooledChunkWork {
    ids: Vec<usize>,
    tile_off: usize,
    tiles: usize,
    row_off: usize,
    rows: usize,
    bank: usize,
}

fn enqueue_pooled_chunk(
    pool: &mut TableExpertPool,
    upload: &mut impl FnMut(&mut TableExpertPool, &[usize]) -> Result<(), CudaError>,
    transfer_slot: &mut Option<StreamTransfer>,
    chunk: &PooledChunkWork,
) -> Result<bool, CudaError> {
    let transfer = transfer_slot.take().expect("stream transfer initialised");
    pool.attach_transfer(transfer, chunk.bank);
    let res = upload(pool, &chunk.ids);
    let (transfer, did_async) = pool.detach_transfer();
    *transfer_slot = Some(transfer);
    res?;
    Ok(did_async)
}

/// A host-resident routed layer whose experts may be split between the CPU
/// and the streamed device pool within one batch.
#[derive(Clone, Copy)]
pub struct HostExpertSplit<'a> {
    /// The layer as the CPU evaluates it, sharing the pool's expert weights.
    pub block: &'a MoELayer,
    pub rates: SplitRates,
}

/// The throughputs [`choose_host_experts`] balances the two sides with.
///
/// shortcut: the split uses fixed rates measured on one machine, so the same
/// routing always splits the same way and output does not depend on timing.
/// A host with different PCIe or memory bandwidth gets a split that is
/// correct but not balanced until its rates are measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitRates {
    /// Expert bytes per second the streamed pool moves, staging copy and DMA
    /// together, while the host kernels run beside it.
    pub stream_bytes_per_sec: f64,
    /// Bytes per second the CPU grouped kernels read an expert at.
    pub host_expert_bytes_per_sec: f64,
    /// Multiply-accumulates per second of the CPU grouped kernels for routed
    /// rows (gate, up and down).
    pub host_slot_macs_per_sec: f64,
    /// Seconds of fixed cost for taking any experts to the host: downloading
    /// the activations and weights, the thread, and adding the rows back.
    pub host_fixed_secs: f64,
}

impl SplitRates {
    /// Measured with Qwen4-35B-A3B on an i5-12500H (DDR4-3200, 12 threads)
    /// and an RTX 3050 Laptop at PCIe 4.0 x8. Alone the pool streams about
    /// 9.3 GB/s (1.77 MB of expert every 0.19 ms), but its staging copy runs
    /// on the thread that drives the device and slows to about a third of that
    /// while the CPU kernels saturate memory; a sweep of 0.7x to 7x around the
    /// stand-alone rate put the shortest prefill at 3.1 GB/s for prompts of
    /// 18 to 3,067 tokens. The CPU rates are 18.4 us per `3 * 2048 * 512`
    /// slot and a 1.77 MB expert read at about 30 GB/s.
    pub const MEASURED: Self = Self {
        stream_bytes_per_sec: 3.1e9,
        host_expert_bytes_per_sec: 30e9,
        host_slot_macs_per_sec: 1.71e11,
        host_fixed_secs: 0.5e-3,
    };
}

/// Picks the experts the CPU evaluates while the device streams the rest.
///
/// A streamed expert costs its transfer whatever its row count; a host expert
/// costs one read of its weights plus compute per routed row. The CPU takes
/// the least-routed experts, in `(count, id)` order, for as long as that
/// shortens the slower of the two sides, since both run at once. The result
/// depends only on its arguments, so the same routing always splits the same
/// way.
fn choose_host_experts(
    counts: &[usize],
    expert_bytes: usize,
    slot_macs: usize,
    rates: &SplitRates,
) -> Vec<bool> {
    let stream = expert_bytes as f64 / rates.stream_bytes_per_sec;
    let read = expert_bytes as f64 / rates.host_expert_bytes_per_sec;
    let per_row = slot_macs as f64 / rates.host_slot_macs_per_sec;
    let mut order: Vec<usize> = (0..counts.len()).filter(|&e| counts[e] > 0).collect();
    order.sort_unstable_by_key(|&e| (counts[e], e));
    let mut on_host = vec![false; counts.len()];
    let mut device = stream * order.len() as f64;
    let mut host = rates.host_fixed_secs;
    for e in order {
        let next_host = host + read + per_row * counts[e] as f64;
        let next_device = device - stream;
        if next_host.max(next_device) >= host.max(device) {
            break;
        }
        on_host[e] = true;
        host = next_host;
        device = next_device;
    }
    on_host
}

/// The host share of a split batch: the batch's activations and the
/// `(expert, row, weight)` selections the CPU evaluates.
struct HostExpertWork<'a> {
    block: &'a MoELayer,
    xs: Vec<f32>,
    selections: Vec<(usize, usize, f32)>,
}

impl HostExpertWork<'_> {
    /// The selected experts' weighted rows, `xs.len()` values, zero where no
    /// host expert was routed.
    fn run(&self, hidden: usize) -> Result<Vec<f32>, CudaError> {
        const OP: &str = "host expert split";
        let mut rows = vec![0.0f32; self.xs.len()];
        match moe_routed_rows(self.block, hidden, &self.xs, &mut rows, &self.selections) {
            Ok(true) => Ok(rows),
            Ok(false) => Err(CudaError::invalid(
                OP,
                "expert layout lost its grouped kernel mid-batch",
            )),
            Err(error) => Err(CudaError::invalid(OP, error.to_string())),
        }
    }
}

/// Splits the routed batch whose indices are in `host.indices`: experts the
/// CPU should take are removed from the device's routing (their slots become
/// `-1`, which the grouping and the weighted reduce both skip) and returned
/// as host work. `None` leaves every expert on the device.
#[allow(clippy::too_many_arguments)]
fn take_host_experts<'a>(
    cuda: &Cuda,
    split: HostExpertSplit<'a>,
    pool: &TableExpertPool,
    x: &DeviceBuffer,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    n: usize,
    top_k: usize,
) -> Result<Option<HostExpertWork<'a>>, CudaError> {
    let experts = pool.experts();
    let hidden = pool.hidden();
    if !moe_routed_rows_supported(split.block) || split.block.experts.len() != experts {
        return Ok(None);
    }
    let mut routed = vec![0usize; experts];
    for &eid in &host.indices {
        if let Ok(e) = usize::try_from(eid)
            && e < experts
        {
            routed[e] += 1;
        }
    }
    let expert_bytes = pool.byte_len() / pool.cap().max(1);
    let on_host = choose_host_experts(
        &routed,
        expert_bytes,
        3 * hidden * pool.intermediate(),
        &split.rates,
    );
    if !on_host.contains(&true) {
        return Ok(None);
    }
    let mut weights = vec![0.0f32; n * top_k];
    bufs.weights.download_f32_prefix(cuda, &mut weights)?;
    let mut xs = vec![0.0f32; n * hidden];
    x.download_f32_prefix(cuda, &mut xs)?;
    let mut selections = Vec::new();
    for (slot, eid) in host.indices.iter_mut().enumerate() {
        let Ok(e) = usize::try_from(*eid) else {
            continue;
        };
        if e < experts && on_host[e] {
            if weights[slot] != 0.0 {
                selections.push((e, slot / top_k, weights[slot]));
            }
            *eid = -1;
        }
    }
    selections.sort_unstable_by_key(|&(expert, row, _)| (expert, row));
    bufs.indices.upload_i32_prefix(cuda, &host.indices)?;
    Ok(Some(HostExpertWork {
        block: split.block,
        xs,
        selections,
    }))
}

#[allow(clippy::too_many_arguments)]
fn routed_table_pooled_chunk(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    pool: &mut TableExpertPool,
    upload: &mut impl FnMut(&mut TableExpertPool, &[usize]) -> Result<(), CudaError>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    bufs: &mut TableBatchBufs,
    host: &mut HostGroupScratch,
    transfer_slot: &mut Option<StreamTransfer>,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
    counts: &mut [u64],
    host_split: Option<HostExpertSplit<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "routed_table_ffn_batch_pooled";
    let hidden = pool.hidden();
    let experts = pool.experts();
    let width = pool.intermediate();
    let x_bpr = hidden.div_ceil(32);
    let act_bpr = width.div_ceil(32);
    project_router_batch(
        cuda,
        blas,
        &mut bufs.logits,
        router,
        x,
        &mut bufs.x_bf16,
        n,
        experts,
        hidden,
    )?;
    moe_router_batch(
        cuda,
        &mut bufs.logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        n,
        &mut bufs.indices,
        &mut bufs.weights,
    )?;

    host.indices.resize(n * top_k, 0);
    bufs.indices.download_i32_prefix(cuda, &mut host.indices)?;
    for &eid in &host.indices {
        if let Ok(e) = usize::try_from(eid)
            && e < experts
        {
            counts[e] += 1;
        }
    }
    let host_work = match host_split {
        Some(split) => take_host_experts(cuda, split, pool, x, bufs, host, n, top_k)?,
        None => None,
    };
    let mut device_part = || -> Result<(), CudaError> {
        let use_mma = table_grouped_use_mma(cuda, pool.layout(), width, hidden);
        let tile_m = if use_mma {
            TABLE_MMA_TILE_M
        } else {
            MOE_BATCH_TILE_M
        };
        let grouped = build_expert_groups_tiled(host, n, top_k, experts, tile_m);
        if grouped.num_tiles == 0 {
            return weighted_reduce_batch(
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
            );
        }

        let num_tiles = grouped.num_tiles;
        let double_buffer = pool.can_double_buffer();
        let step = if double_buffer {
            pool.cap() / 2
        } else {
            pool.cap()
        };
        let mut chunks: Vec<PooledChunkWork> = Vec::new();
        let mut tile0 = 0usize;
        let mut row0 = 0usize;
        let mut max_chunk_rows = 0usize;
        for (chunk_idx, base) in (0..experts).step_by(step).enumerate() {
            let end = (base + step).min(experts);
            let mut ids = Vec::with_capacity(end - base);
            let mut tiles = 0usize;
            let mut rows = 0usize;
            for (e, &c) in host.counts.iter().enumerate().take(end).skip(base) {
                if c > 0 {
                    ids.push(e);
                    rows += c;
                    tiles += c.div_ceil(tile_m);
                }
            }
            let (tile_off, row_off) = (tile0, row0);
            tile0 += tiles;
            row0 += rows;
            if tiles == 0 {
                continue;
            }
            // Rebase this chunk's tile offsets to `0..rows` so `gate_up`, `act_xq`,
            // and `act_xs` only hold one chunk's rows at a time.
            let row_off_i32 = i32::try_from(row_off)
                .map_err(|_| CudaError::invalid(OP, "chunk row offset overflows i32"))?;
            for t in tile_off..tile_off + tiles {
                host.plan[num_tiles + t] -= row_off_i32;
            }
            max_chunk_rows = max_chunk_rows.max(rows);
            chunks.push(PooledChunkWork {
                ids,
                tile_off,
                tiles,
                row_off,
                rows,
                bank: if double_buffer { chunk_idx & 1 } else { 0 },
            });
        }
        bufs.ensure_gate_up_rows(cuda, max_chunk_rows, width)?;
        if transfer_slot.is_none() {
            *transfer_slot = Some(StreamTransfer::new()?);
        }
        // Guard both VRAM banks against any prior work still queued on `cuda.stream`
        // before launching activation quantisation so chunk 0's H2D overlaps with it.
        if let Some(transfer) = transfer_slot.as_mut() {
            transfer.record_compute_done(0, cuda.stream)?;
            if double_buffer {
                transfer.record_compute_done(1, cuda.stream)?;
            }
        }
        bufs.plan.upload_i32_prefix(cuda, &host.plan)?;
        // Prime chunk 0 so its H2D DMA overlaps with `quant_decode_quantize_x_*`.
        let mut chunk_async = enqueue_pooled_chunk(pool, upload, transfer_slot, &chunks[0])?;

        if pool.layout().gate_up_wants_rht64() {
            quant_decode_quantize_x_rht64_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        } else {
            quant_decode_quantize_x_batch(
                cuda,
                &mut bufs.x_xq,
                &mut bufs.x_xs,
                x,
                n,
                hidden,
                x_bpr,
            )?;
        }

        let experts_c = dim(OP, "experts", experts)?;
        let hidden_c = dim(OP, "hidden", hidden)?;
        let width_c = dim(OP, "width", width)?;
        let x_bpr_c = dim(OP, "x_bpr", x_bpr)?;
        let act_bpr_c = dim(OP, "act_bpr", act_bpr)?;
        let (gate_cap, up_cap) = activation.caps();
        let xq = bufs.x_xq.i8_const(OP)?;
        let xs = bufs.x_xs.f32_const(OP)?;

        for idx in 0..chunks.len() {
            let chunk = &chunks[idx];
            if chunk_async && let Some(transfer) = transfer_slot.as_ref() {
                transfer.wait_h2d_on_compute(chunk.bank, cuda.stream)?;
            }
            let ptrs = pooled_plan_ptrs(
                &bufs.plan,
                num_tiles,
                grouped.total_active,
                chunk.tile_off,
                chunk.tiles,
                chunk.row_off,
                chunk.rows,
                OP,
            )?;
            let num_tiles_c = dim(OP, "num_tiles", chunk.tiles)?;
            let gate_out = bufs.gate_up.f32_ptr(OP)?;
            let (down, gu_layout) = launch_table_grouped_gate_up(
                cuda,
                OP,
                pool.layout(),
                &ptrs,
                xq,
                xs,
                gate_out,
                width,
                num_tiles_c,
                experts_c,
                hidden_c,
                x_bpr_c,
                use_mma,
            )?;
            let act_xq = bufs.act_xq.i8_ptr(OP)?;
            let act_xs = bufs.act_xs.f32_ptr(OP)?;
            let rows_c = dim(OP, "active_rows", chunk.rows)?;
            // SAFETY: `gate_out`, `act_xq`, and `act_xs` were ensured to hold at
            // least `chunk.rows` rows in chunk-local `0..chunk.rows` coordinates.
            check(
                unsafe {
                    if down.wants_rht64() {
                        ffi::mantleCudaMoeActQuantizeRht64(
                            gate_out,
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
                            gate_out,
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
                OP,
            )?;
            launch_table_grouped_down(
                cuda,
                OP,
                down,
                &ptrs,
                act_xq,
                act_xs,
                bufs.expert_out.f32_ptr(OP)?,
                hidden_c,
                num_tiles_c,
                experts_c,
                width_c,
                act_bpr_c,
                use_mma,
            )?;
            if let Some(transfer) = transfer_slot.as_mut() {
                transfer.record_compute_done(chunk.bank, cuda.stream)?;
            }
            // While `cuda.stream` executes `chunk` on `chunk.bank`, stage and DMA
            // the next chunk into the opposite bank on `h2d_stream`.
            if idx + 1 < chunks.len() {
                chunk_async = enqueue_pooled_chunk(pool, upload, transfer_slot, &chunks[idx + 1])?;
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
    };
    let Some(work) = host_work else {
        return device_part();
    };
    // The host experts run on their own thread while this one drives the
    // device stream, so the two overlap. Their rows are added after the
    // device reduce, which has already skipped their masked slots.
    let host_rows = std::thread::scope(|scope| {
        let host_thread = scope.spawn(|| work.run(hidden));
        let device = device_part();
        let host_rows = host_thread
            .join()
            .unwrap_or_else(|_| Err(CudaError::invalid(OP, "host expert thread panicked")));
        device.and(host_rows)
    })?;
    bufs.expert_out.upload_f32_at(cuda, 0, &host_rows)?;
    crate::add_vectors_n(cuda, out, &bufs.expert_out, n * hidden)
}

/// Runs `n` tokens through a level-table MoE layer whose experts live
/// in a bounded device [`TableExpertPool`], streaming each aligned expert
/// range through the pool once. `upload` loads that range's experts into the
/// pool; the returned vector holds how many route slots each expert served.
#[allow(clippy::too_many_arguments)]
pub fn routed_table_ffn_batch_pooled(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    pool: &mut TableExpertPool,
    upload: &mut impl FnMut(&mut TableExpertPool, &[usize]) -> Result<(), CudaError>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    scratch: &mut TableRoutedBatchScratch,
    out: &mut DeviceBuffer,
    n: usize,
    accumulate: bool,
    host_split: Option<HostExpertSplit<'_>>,
) -> Result<Vec<u64>, CudaError> {
    const OP: &str = "routed_table_ffn_batch_pooled";
    let hidden = pool.hidden();
    let experts = pool.experts();
    let width = pool.intermediate();
    let mut counts = vec![0u64; experts];
    if n == 0 {
        return Ok(counts);
    }
    if hidden == 0 || top_k == 0 || top_k > experts {
        return Err(CudaError::invalid(
            OP,
            format!("invalid routed shape: hidden {hidden}, top_k {top_k}, experts {experts}"),
        ));
    }
    let io_need = n
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n * hidden overflows usize"))?;
    if x.dtype() != DType::F32 || x.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("x must hold at least {io_need} f32 values"),
        ));
    }
    if out.dtype() != DType::F32 || out.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("out must hold at least {io_need} f32 values"),
        ));
    }
    check_router_buffer(OP, router, experts, hidden)?;
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }
    let pool_step = if pool.can_double_buffer() {
        pool.cap() / 2
    } else {
        pool.cap()
    };
    let cap = scratch
        .ensure_pooled(cuda, n, experts, top_k, width, hidden, pool_step)?
        .cap_tokens;
    let bufs = scratch.bufs.as_mut().expect("table batch bufs allocated");
    let host = &mut scratch.host;
    let transfer = &mut scratch.transfer;
    if n <= cap {
        return routed_table_pooled_chunk(
            cuda,
            blas,
            x,
            router,
            bias,
            bias_len,
            pool,
            upload,
            top_k,
            route_scale,
            norm_eps,
            router_score,
            activation,
            bufs,
            host,
            transfer,
            out,
            n,
            accumulate,
            &mut counts,
            host_split,
        )
        .map(|()| counts);
    }

    let chunk_in = bufs.chunk_in.take().expect("chunk_in allocated");
    let mut chunk_out = bufs.chunk_out.take().expect("chunk_out allocated");
    let mut result = Ok(());
    for start in (0..n).step_by(cap) {
        let cur = (n - start).min(cap);
        let elems = cur * hidden;
        let step = (|| -> Result<(), CudaError> {
            chunk_in.copy_device_range(cuda, &chunk_in, 0, x, start * hidden, elems)?;
            if accumulate {
                chunk_out.copy_device_range(cuda, &chunk_out, 0, out, start * hidden, elems)?;
            }
            routed_table_pooled_chunk(
                cuda,
                blas,
                &chunk_in,
                router,
                bias,
                bias_len,
                pool,
                upload,
                top_k,
                route_scale,
                norm_eps,
                router_score,
                activation,
                bufs,
                host,
                transfer,
                &mut chunk_out,
                cur,
                accumulate,
                &mut counts,
                host_split,
            )?;
            out.copy_device_range(cuda, out, start * hidden, &chunk_out, 0, elems)
        })();
        if let Err(err) = step {
            result = Err(err);
            break;
        }
    }
    bufs.chunk_in = Some(chunk_in);
    bufs.chunk_out = Some(chunk_out);
    result.map(|()| counts)
}

struct NativeBatchBufs {
    cap_tokens: usize,
    logits: DeviceBuffer,
    indices: DeviceBuffer,
    weights: DeviceBuffer,
    plan: DeviceBuffer,
    x_bf16: Option<DeviceBuffer>,
    act_bf16: Option<DeviceBuffer>,
    gate_up: Option<DeviceBuffer>,
    act: Option<DeviceBuffer>,
    expert_out: DeviceBuffer,
    chunk_in: Option<DeviceBuffer>,
    chunk_out: Option<DeviceBuffer>,
}

impl NativeBatchBufs {
    fn alloc(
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

    fn covers(&self, n: usize, experts: usize, top_k: usize, hidden: usize) -> bool {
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

    fn ensure_f32_intermediates(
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

    fn ensure_bf16_act(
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

/// Reusable prefill-scoped scratch for [`routed_ffn_batch`].
///
/// Allocates lazily on first use with a bounded temporary VRAM budget and
/// releases all device memory when dropped.
#[derive(Default)]
pub struct NativeRoutedBatchScratch {
    bufs: Option<NativeBatchBufs>,
    host: HostGroupScratch,
}

impl NativeRoutedBatchScratch {
    fn ensure(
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

    pub(crate) fn preallocate(
        &mut self,
        cuda: &Cuda,
        n: usize,
        experts: usize,
        top_k: usize,
        width: usize,
        hidden: usize,
    ) -> Result<(), CudaError> {
        self.ensure(cuda, n, experts, top_k, width, hidden)
            .map(|_| ())
    }
}

#[allow(clippy::too_many_arguments)]
fn routed_native_chunk(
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

    project_router_batch(
        cuda,
        blas,
        &mut bufs.logits,
        router,
        x,
        &mut bufs.x_bf16,
        n,
        experts,
        hidden,
    )?;
    moe_router_batch(
        cuda,
        &mut bufs.logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        norm_eps,
        score_mode(router_score),
        experts,
        n,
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
        let ptrs = plan_ptrs(&bufs.plan, grouped, OP)?;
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
    if down.experts() != experts {
        return Err(CudaError::invalid(
            OP,
            format!("down must have {experts} experts, got {}", down.experts()),
        ));
    }
    let io_need = n
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n * hidden overflows usize"))?;
    if x.dtype() != DType::F32 || x.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("x must hold at least {io_need} f32 values"),
        ));
    }
    if out.dtype() != DType::F32 || out.len() < io_need {
        return Err(CudaError::invalid(
            OP,
            format!("out must hold at least {io_need} f32 values"),
        ));
    }
    check_router_buffer(OP, router, experts, hidden)?;
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }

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

    let chunk_in = bufs.chunk_in.take().expect("chunk_in allocated");
    let mut chunk_out = bufs.chunk_out.take().expect("chunk_out allocated");
    let mut result = Ok(());
    for start in (0..n).step_by(cap) {
        let cur = (n - start).min(cap);
        let elems = cur * hidden;
        let step = (|| -> Result<(), CudaError> {
            chunk_in.copy_device_range(cuda, &chunk_in, 0, x, start * hidden, elems)?;
            if accumulate {
                chunk_out.copy_device_range(cuda, &chunk_out, 0, out, start * hidden, elems)?;
            }
            routed_native_chunk(
                cuda,
                blas,
                &chunk_in,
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
                &mut chunk_out,
                cur,
                accumulate,
            )?;
            out.copy_device_range(cuda, out, start * hidden, &chunk_out, 0, elems)
        })();
        if let Err(err) = step {
            result = Err(err);
            break;
        }
    }
    bufs.chunk_in = Some(chunk_in);
    bufs.chunk_out = Some(chunk_out);
    result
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Rates under which one streamed expert of `bytes` costs one second and
    /// each routed host row costs `row_secs`, with free host reads, so the
    /// split's arithmetic is easy to state.
    fn unit_rates(bytes: usize, row_secs: f64, fixed: f64) -> SplitRates {
        SplitRates {
            stream_bytes_per_sec: bytes as f64,
            host_expert_bytes_per_sec: f64::INFINITY,
            host_slot_macs_per_sec: 1.0 / row_secs,
            host_fixed_secs: fixed,
        }
    }

    #[test]
    fn host_split_takes_least_routed_experts_until_balanced() {
        // Device side starts at 6 s (six routed experts). Host rows cost 0.5 s:
        // taking the two 1-row experts (0.5 s each, then id order) and the
        // 2-row expert brings host to 2 s against device 3 s; the next (3
        // rows) would make host 3.5 s, worse than 3 s, so the split stops.
        let counts = [3, 1, 0, 2, 1, 8, 4];
        let got = choose_host_experts(&counts, 1, 1, &unit_rates(1, 0.5, 0.0));
        assert_eq!(got, [false, true, false, true, true, false, false]);
        // Zero-count experts are never taken, even when streaming is costly.
        let all = choose_host_experts(&counts, 1, 1, &unit_rates(1, 1e-6, 0.0));
        assert_eq!(all, [true, true, false, true, true, true, true]);
    }

    #[test]
    fn host_split_keeps_everything_on_device_when_streaming_is_cheaper() {
        let counts = [5, 5, 5, 5];
        // One routed row on the host costs more than streaming an expert.
        let none = choose_host_experts(&counts, 1, 1, &unit_rates(1, 2.0, 0.0));
        assert_eq!(none, [false; 4]);
        // A fixed cost above the whole device side rules the host out too.
        let fixed = choose_host_experts(&counts, 1, 1, &unit_rates(1, 1e-6, 10.0));
        assert_eq!(fixed, [false; 4]);
        assert_eq!(
            choose_host_experts(&[], 1, 1, &SplitRates::MEASURED),
            [false; 0]
        );
    }

    #[test]
    fn measured_rates_send_sparse_qwen4_batches_to_the_host() {
        // Qwen4-35B-A3B: 1.77 MB experts, `3 * 2048 * 512` MACs per slot. A
        // short prompt routes one or two rows to most experts, and the host
        // takes most of them; a long chunk routes dozens, which mostly stay
        // streamed.
        let bytes = 1_769_472;
        let macs = 3 * 2048 * 512;
        let sparse: Vec<usize> = (0..256).map(|e| 1 + e % 2).collect();
        let got = choose_host_experts(&sparse, bytes, macs, &SplitRates::MEASURED);
        let taken = got.iter().filter(|&&h| h).count();
        assert!(
            taken > 192,
            "most sparse experts go to the host, took {taken}"
        );
        let dense = vec![64usize; 256];
        let got = choose_host_experts(&dense, bytes, macs, &SplitRates::MEASURED);
        let taken = got.iter().filter(|&&h| h).count();
        assert!(
            (1..128).contains(&taken),
            "a minority of dense experts goes to the host, took {taken}"
        );
    }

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
                gate_up_name: String::new(),
                down_name: String::new(),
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
                TableGateUpLayout::Interleaved,
                device_activation,
                &mut device_scratch,
                &mut d_out,
                false,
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

    /// Verifies every E2M1 nibble code `0x0..=0xF` (positive/negative, including
    /// `-0.0` and all magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) and edge E4M3
    /// scales (subnormal, normal, zero) through both single-row and multi-row
    /// NVFP4 routed matvec paths against the CPU decoder.
    #[test]
    fn nvfp4_all_nibble_codes_and_edge_scales_match_cpu() {
        let experts = 2usize;
        let top_k = 1usize;
        let hidden = 32usize;
        // 512 rows triggers the multi-row kRows=2 decode path in `native_experts.cu`.
        let width = 512usize;

        let mut gu_codes = vec![0u8; experts * 2 * width * hidden / 2];
        for (idx, byte) in gu_codes.iter_mut().enumerate() {
            let lo = (idx * 2) & 0x0F;
            let hi = (idx * 2 + 1) & 0x0F;
            *byte = ((hi as u8) << 4) | (lo as u8);
        }
        // Mix subnormal (0x01..0x07), zero (0x00), and normal (0x38, 0x3C, 0x42) E4M3 scales.
        let scale_palette = [0x00u8, 0x01, 0x03, 0x07, 0x30, 0x38, 0x3C, 0x42];
        let gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
            .map(|i| scale_palette[i % scale_palette.len()])
            .collect();
        let gu_factors = vec![1.25f32, 0.75f32];
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &gu_codes,
            &gu_scales,
            Some(&gu_factors),
        )
        .expect("encode gate_up");

        let mut dn_codes = vec![0u8; experts * hidden * width / 2];
        for (idx, byte) in dn_codes.iter_mut().enumerate() {
            let lo = (15 - (idx % 16)) & 0x0F;
            let hi = ((idx + 5) % 16) & 0x0F;
            *byte = ((hi as u8) << 4) | (lo as u8);
        }
        let dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
            .map(|i| scale_palette[(i + 2) % scale_palette.len()])
            .collect();
        let dn_factors = vec![0.5f32, 1.5f32];
        let dn_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &dn_codes,
            &dn_scales,
            Some(&dn_factors),
        )
        .expect("encode down");

        let router = vec![1.0f32; experts * hidden];
        let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cpu_block = MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes)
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
                gate_up_name: String::new(),
                down_name: String::new(),
            })),
            activation: MoEActivation::Silu,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        let cuda = Cuda::new().expect("cuda device");
        let _gpu_guard = mantle_testkit::gpu_lock();

        // First verify each of the 16 E2M1 nibble values individually via `native_matvec`
        // (routes through `ne_nvfp4_row_dot` -> `ne_decode_u32_8`, scale = 1.0).
        let exact_vals = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let mut unit_codes = vec![0u8; 16 * 8];
        for r in 0..16 {
            let b0 = r * 8;
            unit_codes[b0] = (r as u8) & 0x0F;
        }
        let unit_scales = vec![0x38u8; 16];
        let unit_factors = vec![1.0f32];
        let unit_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[1u64, 16u64, 16u64],
            &unit_codes,
            &unit_scales,
            Some(&unit_factors),
        )
        .expect("encode unit nibbles");
        let d_unit = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [1, 16, 16],
            &unit_payload,
        )
        .expect("device unit weights");
        let mut x_e0 = vec![0.0f32; 16];
        x_e0[0] = 1.0;
        let d_x0 = cuda.alloc_from(&x_e0).expect("x_e0");
        let mut d_y0 = cuda.alloc_f32(16).expect("y0");
        d_unit
            .matvec(&cuda, 0, &d_x0, &mut d_y0)
            .expect("native_matvec nibbles");
        let mut y0 = vec![0.0f32; 16];
        d_y0.download(&cuda, &mut y0).expect("download y0");
        for (code, (&got_v, &exp_v)) in y0.iter().zip(&exact_vals).enumerate() {
            assert!(
                (got_v - exp_v).abs() == 0.0,
                "nibble 0x{code:X}: expected {exp_v}, got {got_v}"
            );
        }

        // Now verify the multi-row kRows=2 routed path with all nibbles & edge E4M3 scales.
        // Vary signs across `x` so gate_up + down terms don't cancel symmetrically to ~0.
        let x: Vec<f32> = (0..hidden)
            .map(|i| if (i / 8) % 2 == 0 { 0.05 } else { -0.05 } * (i as f32 + 1.0))
            .collect();
        let wrong_x: Vec<f32> = x.iter().map(|v| -v).collect();

        let mut quant_q16 = Vec::new();
        let mut quant_scales = Vec::new();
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
        .expect("cpu moe");

        let blas = Blas::new(&cuda).expect("cublas");
        let d_x = cuda.alloc_from(&x).expect("x");
        let d_wrong_x = cuda.alloc_from(&wrong_x).expect("wrong_x");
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
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut device_scratch,
            &mut d_out,
            false,
        )
        .expect("routed ffn");
        let mut got = vec![0.0f32; hidden];
        d_out.download(&cuda, &mut got).expect("download");

        // Also run with wrong input for discrimination.
        routed_ffn(
            &cuda,
            &blas,
            &d_wrong_x,
            &d_router,
            None,
            0,
            &d_gate_up,
            &d_down,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut device_scratch,
            &mut d_out,
            false,
        )
        .expect("routed ffn wrong");
        let mut got_wrong = vec![0.0f32; hidden];
        d_out
            .download(&cuda, &mut got_wrong)
            .expect("download wrong");

        let cpu_peak = cpu_out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rel = worst / cpu_peak.max(1.0);
        let wrong_diff = got_wrong
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "nvfp4 all-nibbles abs {worst:e}, rel {rel:e} (peak {cpu_peak:e}), wrong-input diff {wrong_diff:e}"
        );
        assert!(
            rel <= 1e-5,
            "nvfp4 all-nibbles relative residual {rel:e} exceeds 1e-5 (abs {worst:e}, peak {cpu_peak:e})"
        );
        assert!(
            wrong_diff > 1.0,
            "discrimination failed: wrong_diff={wrong_diff:e}"
        );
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
                gate_up_name: String::new(),
                down_name: String::new(),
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
            TableGateUpLayout::Interleaved,
            RoutedActivation::SoftcappedSwiglu {
                gate_cap: 12.0,
                up_cap: 8.0,
            },
            &mut device_scratch,
            &mut d_out,
            false,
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
                    gate_up_name: String::new(),
                    down_name: String::new(),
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

    #[test]
    fn routed_table_ffn_batch_matches_single_token_with_expert_collisions() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        let n = 28usize;
        let experts = 6usize;
        let top_k = 2usize;

        for (label, hidden, width, separate, tq, rows_order, score, act, accumulate) in [
            (
                "separate nq4+tq accum",
                96usize,
                64usize,
                true,
                false,
                TableGateUpLayout::Halves,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                true,
            ),
            (
                "stacked nq4 interleaved",
                96,
                64,
                false,
                false,
                TableGateUpLayout::Interleaved,
                RouterScore::ExactSigmoid,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
                false,
            ),
            (
                "stacked tq-64 interleaved",
                96,
                64,
                false,
                true,
                TableGateUpLayout::Interleaved,
                RouterScore::ExactSigmoid,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
                false,
            ),
            (
                "stacked nq4 halves ragged tail",
                70,
                40,
                false,
                false,
                TableGateUpLayout::Halves,
                RouterScore::Softmax,
                RoutedActivation::Silu,
                false,
            ),
        ] {
            let router = synthetic_f32(experts, hidden);
            let bias = [0.25f32, -0.15, 0.3, -0.05, -0.2, 0.1];
            let xs: Vec<f32> = (0..n * hidden)
                .map(|i| {
                    let tok = i / hidden;
                    let col = i % hidden;
                    (((tok * 7 + col * 3 + 1) % 31) as f32 * 0.09 - 1.35).sin() * 0.75
                })
                .collect();
            let pre_accum: Vec<f32> = (0..n * hidden)
                .map(|i| ((i % 23) as f32) * 0.02 - 0.2)
                .collect();

            let layout = if separate {
                let gates: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 1, e % 3 == 0))
                    .collect();
                let ups: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 21, false))
                    .collect();
                let downs: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(hidden, width, e + 41, e % 2 == 1))
                    .collect();
                let g_refs: Vec<&Mat> = gates.iter().collect();
                let u_refs: Vec<&Mat> = ups.iter().collect();
                let d_refs: Vec<&Mat> = downs.iter().collect();
                TableExpertLayout::Separate {
                    gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                    up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                    down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
                }
            } else {
                let gu_mat = make_table_mat(experts * 2 * width, hidden, 71, tq);
                let dn_mat = make_table_mat(experts * hidden, width, 91, tq);
                TableExpertLayout::Stacked {
                    gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                        .expect("gu"),
                    down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden)
                        .expect("dn"),
                    layout: rows_order,
                }
            };

            let d_router = cuda.alloc_from(&router).expect("router");
            let d_bias = cuda.alloc_from(&bias).expect("bias");
            let d_xs = cuda.alloc_from(&xs).expect("xs");
            let mut d_batch_out = if accumulate {
                cuda.alloc_from(&pre_accum).expect("pre_accum")
            } else {
                cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("dirty")
            };
            let mut batch_scratch = TableRoutedBatchScratch::default();
            routed_table_ffn_batch(
                &cuda,
                &blas,
                &d_xs,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &layout,
                top_k,
                1.25,
                1e-6,
                score,
                act,
                &mut batch_scratch,
                &mut d_batch_out,
                n,
                accumulate,
            )
            .expect("batched table moe");

            let mut got_batch = vec![0.0f32; n * hidden];
            d_batch_out.download(&cuda, &mut got_batch).expect("dl");

            let mut single_scratch =
                TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
            let mut want_all = vec![0.0f32; n * hidden];
            for tok in 0..n {
                let d_x = cuda
                    .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                    .expect("row x");
                let mut d_out = if accumulate {
                    cuda.alloc_from(&pre_accum[tok * hidden..(tok + 1) * hidden])
                        .expect("row accum")
                } else {
                    cuda.alloc_from(&vec![-777.0f32; hidden]).expect("row out")
                };
                routed_table_ffn(
                    &cuda,
                    &blas,
                    &d_x,
                    &d_router,
                    Some(&d_bias),
                    bias.len(),
                    &layout,
                    top_k,
                    1.25,
                    1e-6,
                    score,
                    act,
                    &mut single_scratch,
                    &mut d_out,
                    accumulate,
                )
                .expect("single table moe");
                d_out
                    .download(&cuda, &mut want_all[tok * hidden..(tok + 1) * hidden])
                    .expect("dl row");
            }

            let mut worst = 0.0f32;
            let mut wrong_row = f32::INFINITY;
            for tok in 0..n {
                let got_row = &got_batch[tok * hidden..(tok + 1) * hidden];
                let want_row = &want_all[tok * hidden..(tok + 1) * hidden];
                let other_tok = (tok + 1) % n;
                let other_row = &want_all[other_tok * hidden..(other_tok + 1) * hidden];
                worst = worst.max(relative(got_row, want_row));
                wrong_row = wrong_row.min(relative(got_row, other_row));
            }
            println!(
                "table batch [{label}] n={n}: residual {worst:.2e}, wrong row {wrong_row:.2e}"
            );
            assert!(
                worst < 1e-5,
                "{label}: batch vs single residual {worst:.2e}"
            );
            assert!(
                wrong_row > 100.0 * worst.max(1e-6),
                "{label}: insufficient discrimination ({worst:.2e} vs {wrong_row:.2e})"
            );
        }

        // Exercise internal chunking (n > MOE_BATCH_MAX_CHUNK) with accumulate=true.
        let chunk_n = MOE_BATCH_MAX_CHUNK + 5;
        let hidden = 32usize;
        let width = 32usize;
        let router = synthetic_f32(experts, hidden);
        let gu_mat = make_table_mat(experts * 2 * width, hidden, 101, false);
        let dn_mat = make_table_mat(experts * hidden, width, 131, false);
        let layout = TableExpertLayout::Stacked {
            gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                .expect("chunk gu"),
            down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden)
                .expect("chunk dn"),
            layout: TableGateUpLayout::Interleaved,
        };
        let xs: Vec<f32> = (0..chunk_n * hidden)
            .map(|i| (((i * 7 + 3) % 29) as f32 * 0.08 - 1.1).sin() * 0.6)
            .collect();
        let pre: Vec<f32> = (0..chunk_n * hidden)
            .map(|i| ((i % 17) as f32) * 0.03 - 0.25)
            .collect();
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_xs = cuda.alloc_from(&xs).expect("xs");
        let mut d_out = cuda.alloc_from(&pre).expect("pre");
        let mut batch_scratch = TableRoutedBatchScratch::default();
        routed_table_ffn_batch(
            &cuda,
            &blas,
            &d_xs,
            &d_router,
            None,
            0,
            &layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut batch_scratch,
            &mut d_out,
            chunk_n,
            true,
        )
        .expect("chunked table batch");
        let mut got = vec![0.0f32; chunk_n * hidden];
        d_out.download(&cuda, &mut got).expect("dl chunked");
        let mut single_scratch =
            TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        for tok in [
            0usize,
            MOE_BATCH_MAX_CHUNK - 1,
            MOE_BATCH_MAX_CHUNK,
            chunk_n - 1,
        ] {
            let d_x = cuda
                .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                .expect("x");
            let mut d_row = cuda
                .alloc_from(&pre[tok * hidden..(tok + 1) * hidden])
                .expect("pre row");
            routed_table_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                None,
                0,
                &layout,
                top_k,
                1.0,
                0.0,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut single_scratch,
                &mut d_row,
                true,
            )
            .expect("single");
            let mut want = vec![0.0f32; hidden];
            d_row.download(&cuda, &mut want).expect("dl single");
            let rel = relative(&got[tok * hidden..(tok + 1) * hidden], &want);
            assert!(rel < 1e-5, "chunked table tok={tok}: residual {rel:.2e}");
        }

        // Exercise sync-free small-batch direct path (n = 1, 4, 8) against single-token.
        for small_n in [1usize, 4, 8] {
            for accumulate in [false, true] {
                let d_xs_small = cuda.alloc_from(&xs[..small_n * hidden]).expect("xs");
                let mut d_out_small = if accumulate {
                    cuda.alloc_from(&pre[..small_n * hidden]).expect("pre")
                } else {
                    cuda.alloc_from(&vec![999.0f32; small_n * hidden])
                        .expect("dirty")
                };
                routed_table_ffn_batch(
                    &cuda,
                    &blas,
                    &d_xs_small,
                    &d_router,
                    None,
                    0,
                    &layout,
                    top_k,
                    1.0,
                    0.0,
                    RouterScore::ExactSigmoid,
                    RoutedActivation::Silu,
                    &mut batch_scratch,
                    &mut d_out_small,
                    small_n,
                    accumulate,
                )
                .expect("small table batch");
                let mut got_small = vec![0.0f32; small_n * hidden];
                d_out_small.download(&cuda, &mut got_small).expect("dl");
                for tok in 0..small_n {
                    let d_x = cuda
                        .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                        .expect("x");
                    let mut d_row = if accumulate {
                        cuda.alloc_from(&pre[tok * hidden..(tok + 1) * hidden])
                            .expect("pre row")
                    } else {
                        cuda.alloc_f32(hidden).expect("row")
                    };
                    routed_table_ffn(
                        &cuda,
                        &blas,
                        &d_x,
                        &d_router,
                        None,
                        0,
                        &layout,
                        top_k,
                        1.0,
                        0.0,
                        RouterScore::ExactSigmoid,
                        RoutedActivation::Silu,
                        &mut single_scratch,
                        &mut d_row,
                        accumulate,
                    )
                    .expect("single");
                    let mut want = vec![0.0f32; hidden];
                    d_row.download(&cuda, &mut want).expect("dl single");
                    let rel = relative(&got_small[tok * hidden..(tok + 1) * hidden], &want);
                    assert!(
                        rel < 1e-5,
                        "small table n={small_n} accum={accumulate} tok={tok}: residual {rel:.2e}"
                    );
                }
            }
        }
    }

    #[test]
    fn routed_ffn_batch_matches_single_token_for_nvfp4_and_mxfp8() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        let n = 28usize;
        let experts = 4usize;
        let top_k = 2usize;
        let hidden = 64usize;
        let width = 32usize;

        let router = synthetic_f32(experts, hidden);
        let bias = [0.2f32, -0.1, 0.35, -0.25];
        let xs: Vec<f32> = (0..n * hidden)
            .map(|i| {
                let tok = i / hidden;
                let col = i % hidden;
                (((tok * 5 + col * 7 + 3) % 29) as f32 * 0.08 - 1.1).cos() * 0.7
            })
            .collect();
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let d_xs = cuda.alloc_from(&xs).expect("xs");

        let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
            .map(|i| {
                let hi = ((i.wrapping_mul(37) ^ (i >> 3).wrapping_mul(13) ^ 5) & 0x0F) as u8;
                let lo = ((i.wrapping_mul(29) ^ (i >> 4).wrapping_mul(17) ^ 9) & 0x0F) as u8;
                (hi << 4) | lo
            })
            .collect();
        let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
            .map(|i| 0x30 + ((i * 7) % 12) as u8)
            .collect();
        let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
        let nv_gu = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, 2 * width, hidden],
            &mcf::encode_native_experts(
                ExpertFormat::NvFp4,
                &[experts as u64, (2 * width) as u64, hidden as u64],
                &nv_gu_codes,
                &nv_gu_scales,
                Some(&nv_gu_factors),
            )
            .expect("nv gu"),
        )
        .expect("d nv gu");
        let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
            .map(|i| {
                let hi = ((i.wrapping_mul(41) ^ (i >> 3).wrapping_mul(19) ^ 3) & 0x0F) as u8;
                let lo = ((i.wrapping_mul(31) ^ (i >> 4).wrapping_mul(23) ^ 7) & 0x0F) as u8;
                (hi << 4) | lo
            })
            .collect();
        let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
            .map(|i| 0x2C + ((i * 5) % 12) as u8)
            .collect();
        let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
        let nv_dn = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, hidden, width],
            &mcf::encode_native_experts(
                ExpertFormat::NvFp4,
                &[experts as u64, hidden as u64, width as u64],
                &nv_dn_codes,
                &nv_dn_scales,
                Some(&nv_dn_factors),
            )
            .expect("nv dn"),
        )
        .expect("d nv dn");

        let mx_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
            .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
            .collect();
        let mx_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect();
        let mx_gu = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::MxFp8,
            [experts, 2 * width, hidden],
            &mcf::encode_native_experts(
                ExpertFormat::MxFp8,
                &[experts as u64, (2 * width) as u64, hidden as u64],
                &mx_gu_codes,
                &mx_gu_scales,
                None,
            )
            .expect("mx gu"),
        )
        .expect("d mx gu");
        let mx_dn_codes: Vec<u8> = (0..experts * hidden * width)
            .map(|i| ((((i * 11 + 1) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
            .collect();
        let mx_dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
            .map(|i| 123 + (i % 4) as u8)
            .collect();
        let mx_dn = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::MxFp8,
            [experts, hidden, width],
            &mcf::encode_native_experts(
                ExpertFormat::MxFp8,
                &[experts as u64, hidden as u64, width as u64],
                &mx_dn_codes,
                &mx_dn_scales,
                None,
            )
            .expect("mx dn"),
        )
        .expect("d mx dn");

        let mut batch_scratch = NativeRoutedBatchScratch::default();
        let mut single_scratch =
            RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        for (label, gu, dn, act) in [
            ("nvfp4 silu", &nv_gu, &nv_dn, RoutedActivation::Silu),
            (
                "nvfp4 softcapped",
                &nv_gu,
                &nv_dn,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
            ),
            (
                "mxfp8 softcapped",
                &mx_gu,
                &mx_dn,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
            ),
        ] {
            let mut d_batch_out = cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("dirty");
            routed_ffn_batch(
                &cuda,
                &blas,
                &d_xs,
                &d_router,
                Some(&d_bias),
                bias.len(),
                gu,
                dn,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                TableGateUpLayout::Interleaved,
                act,
                &mut batch_scratch,
                &mut d_batch_out,
                n,
                false,
            )
            .expect("batched native moe");
            let mut got_batch = vec![0.0f32; n * hidden];
            d_batch_out.download(&cuda, &mut got_batch).expect("dl");

            let mut want_all = vec![0.0f32; n * hidden];
            for tok in 0..n {
                let d_x = cuda
                    .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                    .expect("row x");
                let mut d_out = cuda.alloc_from(&vec![-777.0f32; hidden]).expect("row out");
                routed_ffn(
                    &cuda,
                    &blas,
                    &d_x,
                    &d_router,
                    Some(&d_bias),
                    bias.len(),
                    gu,
                    dn,
                    top_k,
                    1.0,
                    1e-6,
                    RouterScore::ExactSigmoid,
                    TableGateUpLayout::Interleaved,
                    act,
                    &mut single_scratch,
                    &mut d_out,
                    false,
                )
                .expect("single native moe");
                d_out
                    .download(&cuda, &mut want_all[tok * hidden..(tok + 1) * hidden])
                    .expect("dl row");
            }

            let mut worst = 0.0f32;
            let mut wrong_row = f32::INFINITY;
            for tok in 0..n {
                let got_row = &got_batch[tok * hidden..(tok + 1) * hidden];
                let want_row = &want_all[tok * hidden..(tok + 1) * hidden];
                let other_tok = (tok + 1) % n;
                let other_row = &want_all[other_tok * hidden..(other_tok + 1) * hidden];
                worst = worst.max(relative(got_row, want_row));
                wrong_row = wrong_row.min(relative(got_row, other_row));
            }
            println!(
                "native batch [{label}] n={n}: residual {worst:.2e}, wrong row {wrong_row:.2e}"
            );
            assert!(
                worst < 1e-5,
                "{label}: batch vs single residual {worst:.2e}"
            );
            assert!(
                wrong_row > 100.0 * worst.max(1e-6),
                "{label}: insufficient discrimination ({worst:.2e} vs {wrong_row:.2e})"
            );
        }

        // Exercise internal chunking (n > MOE_BATCH_MAX_CHUNK) for native experts.
        let chunk_n = MOE_BATCH_MAX_CHUNK + 5;
        let chunk_xs: Vec<f32> = (0..chunk_n * hidden)
            .map(|i| (((i * 11 + 5) % 31) as f32 * 0.07 - 1.05).sin() * 0.6)
            .collect();
        let d_chunk_xs = cuda.alloc_from(&chunk_xs).expect("chunk xs");
        let mut d_chunk_out = cuda
            .alloc_from(&vec![999.0f32; chunk_n * hidden])
            .expect("chunk out");
        routed_ffn_batch(
            &cuda,
            &blas,
            &d_chunk_xs,
            &d_router,
            Some(&d_bias),
            bias.len(),
            &nv_gu,
            &nv_dn,
            top_k,
            1.0,
            1e-6,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut batch_scratch,
            &mut d_chunk_out,
            chunk_n,
            false,
        )
        .expect("chunked native batch");
        let mut got = vec![0.0f32; chunk_n * hidden];
        d_chunk_out.download(&cuda, &mut got).expect("dl chunked");
        for tok in [
            0usize,
            MOE_BATCH_MAX_CHUNK - 1,
            MOE_BATCH_MAX_CHUNK,
            chunk_n - 1,
        ] {
            let d_x = cuda
                .alloc_from(&chunk_xs[tok * hidden..(tok + 1) * hidden])
                .expect("x");
            let mut d_row = cuda.alloc_f32(hidden).expect("row");
            routed_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &nv_gu,
                &nv_dn,
                top_k,
                1.0,
                1e-6,
                RouterScore::ExactSigmoid,
                TableGateUpLayout::Interleaved,
                RoutedActivation::Silu,
                &mut single_scratch,
                &mut d_row,
                false,
            )
            .expect("single");
            let mut want = vec![0.0f32; hidden];
            d_row.download(&cuda, &mut want).expect("dl single");
            let rel = relative(&got[tok * hidden..(tok + 1) * hidden], &want);
            assert!(rel < 1e-5, "chunked native tok={tok}: residual {rel:.2e}");
        }

        // Exercise sync-free small-batch direct path (n = 1, 4, 8) for both NVFP4 and MXFP8.
        for (label, gu, dn) in [("nvfp4", &nv_gu, &nv_dn), ("mxfp8", &mx_gu, &mx_dn)] {
            for small_n in [1usize, 4, 8] {
                let mut d_out_small = cuda
                    .alloc_from(&vec![999.0f32; small_n * hidden])
                    .expect("dirty");
                routed_ffn_batch(
                    &cuda,
                    &blas,
                    &d_xs,
                    &d_router,
                    Some(&d_bias),
                    bias.len(),
                    gu,
                    dn,
                    top_k,
                    1.0,
                    1e-6,
                    RouterScore::ExactSigmoid,
                    TableGateUpLayout::Interleaved,
                    RoutedActivation::SoftcappedSwiglu {
                        gate_cap: 12.0,
                        up_cap: 8.0,
                    },
                    &mut batch_scratch,
                    &mut d_out_small,
                    small_n,
                    false,
                )
                .expect("small native batch");
                let mut got_small = vec![0.0f32; small_n * hidden];
                d_out_small.download(&cuda, &mut got_small).expect("dl");
                for tok in 0..small_n {
                    let d_x = cuda
                        .alloc_from(&xs[tok * hidden..(tok + 1) * hidden])
                        .expect("row x");
                    let mut d_row = cuda.alloc_f32(hidden).expect("row out");
                    routed_ffn(
                        &cuda,
                        &blas,
                        &d_x,
                        &d_router,
                        Some(&d_bias),
                        bias.len(),
                        gu,
                        dn,
                        top_k,
                        1.0,
                        1e-6,
                        RouterScore::ExactSigmoid,
                        TableGateUpLayout::Interleaved,
                        RoutedActivation::SoftcappedSwiglu {
                            gate_cap: 12.0,
                            up_cap: 8.0,
                        },
                        &mut single_scratch,
                        &mut d_row,
                        false,
                    )
                    .expect("single");
                    let mut want = vec![0.0f32; hidden];
                    d_row.download(&cuda, &mut want).expect("dl row");
                    let rel = relative(&got_small[tok * hidden..(tok + 1) * hidden], &want);
                    assert!(
                        rel < 1e-5,
                        "{label} small batch n={small_n} tok={tok}: residual {rel:.2e}"
                    );
                }
            }
        }
    }

    #[test]
    fn routed_ffn_batch_mma_bf16_matches_single_token() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        if !native_mma_supported() {
            eprintln!("skip: GPU < sm_80");
            return;
        }
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        let experts = 4usize;
        let top_k = 2usize;
        let hidden = 128usize;
        let width = 128usize;
        let max_n = 72usize;

        let router = synthetic_f32(experts, hidden);
        let bias = [0.2f32, -0.1, 0.35, -0.25];
        let xs: Vec<f32> = (0..max_n * hidden)
            .map(|i| {
                let tok = i / hidden;
                let col = i % hidden;
                (((tok * 5 + col * 7 + 3) % 29) as f32 * 0.08 - 1.1).cos() * 0.7
            })
            .collect();
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let d_xs = cuda.alloc_from(&xs).expect("xs");

        let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
            .map(|i| {
                let hi = ((i.wrapping_mul(37) ^ (i >> 3).wrapping_mul(13) ^ 5) & 0x0F) as u8;
                let lo = ((i.wrapping_mul(29) ^ (i >> 4).wrapping_mul(17) ^ 9) & 0x0F) as u8;
                (hi << 4) | lo
            })
            .collect();
        let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
            .map(|i| 0x30 + ((i * 7) % 12) as u8)
            .collect();
        let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
        let nv_gu = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, 2 * width, hidden],
            &mcf::encode_native_experts(
                ExpertFormat::NvFp4,
                &[experts as u64, (2 * width) as u64, hidden as u64],
                &nv_gu_codes,
                &nv_gu_scales,
                Some(&nv_gu_factors),
            )
            .expect("nv gu"),
        )
        .expect("d nv gu");
        let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
            .map(|i| {
                let hi = ((i.wrapping_mul(41) ^ (i >> 3).wrapping_mul(19) ^ 3) & 0x0F) as u8;
                let lo = ((i.wrapping_mul(31) ^ (i >> 4).wrapping_mul(23) ^ 7) & 0x0F) as u8;
                (hi << 4) | lo
            })
            .collect();
        let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
            .map(|i| 0x2C + ((i * 5) % 12) as u8)
            .collect();
        let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
        let nv_dn = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, hidden, width],
            &mcf::encode_native_experts(
                ExpertFormat::NvFp4,
                &[experts as u64, hidden as u64, width as u64],
                &nv_dn_codes,
                &nv_dn_scales,
                Some(&nv_dn_factors),
            )
            .expect("nv dn"),
        )
        .expect("d nv dn");

        let mx_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
            .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
            .collect();
        let mx_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect();
        let mx_gu = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::MxFp8,
            [experts, 2 * width, hidden],
            &mcf::encode_native_experts(
                ExpertFormat::MxFp8,
                &[experts as u64, (2 * width) as u64, hidden as u64],
                &mx_gu_codes,
                &mx_gu_scales,
                None,
            )
            .expect("mx gu"),
        )
        .expect("d mx gu");
        let mx_dn_codes: Vec<u8> = (0..experts * hidden * width)
            .map(|i| ((((i * 11) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
            .collect();
        let mx_dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
            .map(|i| 123 + (i % 5) as u8)
            .collect();
        let mx_dn = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::MxFp8,
            [experts, hidden, width],
            &mcf::encode_native_experts(
                ExpertFormat::MxFp8,
                &[experts as u64, hidden as u64, width as u64],
                &mx_dn_codes,
                &mx_dn_scales,
                None,
            )
            .expect("mx dn"),
        )
        .expect("d mx dn");

        let mut single_scratch =
            RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("single scratch");
        let mut batch_scratch = NativeRoutedBatchScratch::default();
        let bf16_round_f32 = |src: &[f32]| -> Vec<f32> {
            src.iter()
                .map(|&v| {
                    let bits = v.to_bits();
                    f32::from_bits(bits.wrapping_add(0x7FFF_u32 + ((bits >> 16) & 1)) & 0xFFFF_0000)
                })
                .collect()
        };

        // Compare MMA batch against single-token FP32 fed BF16-rounded `x` so
        // the residual isolates `act_bf16` rounding from decode/index errors.
        for (label, gu, dn, gu_layout, act) in [
            (
                "nvfp4 interleaved silu",
                &nv_gu,
                &nv_dn,
                TableGateUpLayout::Interleaved,
                RoutedActivation::Silu,
            ),
            (
                "nvfp4 interleaved softcap",
                &nv_gu,
                &nv_dn,
                TableGateUpLayout::Interleaved,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
            ),
            (
                "nvfp4 halves softcap",
                &nv_gu,
                &nv_dn,
                TableGateUpLayout::Halves,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
            ),
            (
                "mxfp8 interleaved silu",
                &mx_gu,
                &mx_dn,
                TableGateUpLayout::Interleaved,
                RoutedActivation::Silu,
            ),
            (
                "mxfp8 halves softcap",
                &mx_gu,
                &mx_dn,
                TableGateUpLayout::Halves,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 4.0,
                    up_cap: 25.0,
                },
            ),
        ] {
            let mut want_all = vec![0.0f32; max_n * hidden];
            for tok in 0..max_n {
                let x_bf16_f32 = bf16_round_f32(&xs[tok * hidden..(tok + 1) * hidden]);
                let d_x = cuda.alloc_from(&x_bf16_f32).expect("row x");
                let mut d_out = cuda.alloc_f32(hidden).expect("row out");
                routed_ffn(
                    &cuda,
                    &blas,
                    &d_x,
                    &d_router,
                    Some(&d_bias),
                    bias.len(),
                    gu,
                    dn,
                    top_k,
                    1.0,
                    1e-6,
                    RouterScore::ExactSigmoid,
                    gu_layout,
                    act,
                    &mut single_scratch,
                    &mut d_out,
                    false,
                )
                .expect("single");
                d_out
                    .download(&cuda, &mut want_all[tok * hidden..(tok + 1) * hidden])
                    .expect("dl row");
            }

            for n in [11usize, 33, 72] {
                let mut d_batch_out = cuda.alloc_from(&vec![999.0f32; n * hidden]).expect("dirty");
                routed_ffn_batch(
                    &cuda,
                    &blas,
                    &d_xs,
                    &d_router,
                    Some(&d_bias),
                    bias.len(),
                    gu,
                    dn,
                    top_k,
                    1.0,
                    1e-6,
                    RouterScore::ExactSigmoid,
                    gu_layout,
                    act,
                    &mut batch_scratch,
                    &mut d_batch_out,
                    n,
                    false,
                )
                .expect("mma batch");
                let mut got = vec![0.0f32; n * hidden];
                d_batch_out.download(&cuda, &mut got).expect("dl");
                let mut worst = 0.0f32;
                let mut wrong_row = f32::INFINITY;
                for tok in 0..n {
                    let g = &got[tok * hidden..(tok + 1) * hidden];
                    let w = &want_all[tok * hidden..(tok + 1) * hidden];
                    let other = &want_all[((tok + 1) % n) * hidden..(((tok + 1) % n) + 1) * hidden];
                    worst = worst.max(relative(g, w));
                    wrong_row = wrong_row.min(relative(g, other));
                }
                println!(
                    "native mma [{label}] n={n}: residual {worst:.2e}, wrong row {wrong_row:.2e}"
                );
                assert!(
                    worst < 1.5e-2,
                    "{label} n={n}: mma bf16 vs fp32 residual {worst:.2e}"
                );
                assert!(
                    wrong_row > 4.0 * worst.max(1e-3),
                    "{label} n={n}: insufficient discrimination ({worst:.2e} vs {wrong_row:.2e})"
                );
            }
        }
    }

    #[test]
    fn routed_table_ffn_multi_row_and_halfwarp_paths_match_cpu() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        let experts = 4usize;
        // 1. Multiple-of-32 cols against CPU `moe_block` (CPU quant matvec
        //    requires `cols % 32 == 0`), exercising `kRows = 2` on both
        //    `gate_up` and `down`, half-warp (`bpr <= 16`), general multi-row
        //    (`bpr > 16`), odd `top_k`, `top_k = 1`, mixed nq4+tq, and `accumulate`.
        let cases = [
            // (label, hidden, width, top_k, separate, tq, accumulate)
            (
                "sep bpr16 odd-topk mix",
                544usize,
                512usize,
                3usize,
                true,
                false,
                true,
            ),
            ("sep 288x512", 512, 288, 2, true, false, false),
            ("stk tq bpr16 even-topk", 544, 512, 4, false, true, false),
            (
                "stk nq4 bpr18 general-multi",
                544,
                576,
                2,
                false,
                false,
                true,
            ),
            ("stk nq4 topk1 fallback", 544, 512, 1, false, false, false),
        ];

        for (label, hidden, width, top_k, separate, tq, accumulate) in cases {
            let router = synthetic_f32(experts, hidden);
            let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bias = [0.25f32, -0.1, 0.3, -0.2];
            let x: Vec<f32> = (0..hidden)
                .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
                .collect();
            let wrong_x: Vec<f32> = x.iter().map(|v| -v * 0.65 + 0.12).collect();

            let (cpu_experts, dev_layout) = if separate {
                let gates: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 3, e % 2 == 1))
                    .collect();
                let ups: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 17, false))
                    .collect();
                let downs: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(hidden, width, e + 31, e % 2 == 1))
                    .collect();
                let g_refs: Vec<&Mat> = gates.iter().collect();
                let u_refs: Vec<&Mat> = ups.iter().collect();
                let d_refs: Vec<&Mat> = downs.iter().collect();
                let dev = TableExpertLayout::Separate {
                    gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                    up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                    down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
                };
                let cpu = MoEExperts::Separate(
                    (0..experts)
                        .map(|e| mantle_engine::runtime::MoEExpert {
                            gate: Weight::QuantRaw {
                                name: format!("g{e}"),
                                mat: gates[e].clone(),
                            },
                            up: Weight::QuantRaw {
                                name: format!("u{e}"),
                                mat: ups[e].clone(),
                            },
                            down: Weight::QuantRaw {
                                name: format!("d{e}"),
                                mat: downs[e].clone(),
                            },
                        })
                        .collect(),
                );
                (cpu, dev)
            } else {
                let gu_mat = make_table_mat(experts * 2 * width, hidden, 53, tq);
                let dn_mat = make_table_mat(experts * hidden, width, 79, tq);
                let dev = TableExpertLayout::Stacked {
                    gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                        .expect("gu"),
                    down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden)
                        .expect("dn"),
                    layout: TableGateUpLayout::Interleaved,
                };
                let cpu = MoEExperts::Stacked(Box::new(StackedExperts {
                    gate_up: StackedMat::Quant(gu_mat),
                    down: StackedMat::Quant(dn_mat),
                    experts,
                    intermediate: width,
                    rows: mantle_engine::runtime::StackedRows::Interleaved,
                    gate_up_name: String::new(),
                    down_name: String::new(),
                }));
                (cpu, dev)
            };

            let cpu_block = MoELayer {
                router: Weight::Dense {
                    name: "router".to_string(),
                    mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes)
                        .expect("router"),
                },
                expert_bias: LoadedVec {
                    name: "bias".to_string(),
                    dtype: ModelDType::F32,
                    values: bias.to_vec(),
                },
                shared: None,
                experts: cpu_experts,
                activation: MoEActivation::Silu,
                router_score: RouterScore::ExactSigmoid,
                top_k,
                route_scale: 1.25,
                norm_eps: 1e-6,
            };
            let (_, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);
            let pre: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.004 - 0.5).collect();
            let want: Vec<f32> = if accumulate {
                pre.iter().zip(&cpu_out).map(|(a, b)| a + b).collect()
            } else {
                cpu_out
            };

            let d_router = cuda.alloc_from(&router).expect("router");
            let d_bias = cuda.alloc_from(&bias).expect("bias");
            let d_x = cuda.alloc_from(&x).expect("x");
            let d_wrong_x = cuda.alloc_from(&wrong_x).expect("wrong_x");
            let mut d_out = if accumulate {
                cuda.alloc_from(&pre).expect("pre")
            } else {
                cuda.alloc_from(&vec![999.0f32; hidden]).expect("dirty")
            };
            let mut d_wrong_out = if accumulate {
                cuda.alloc_from(&pre).expect("pre wrong")
            } else {
                cuda.alloc_from(&vec![-999.0f32; hidden])
                    .expect("dirty wrong")
            };
            let mut scratch =
                TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");

            routed_table_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &dev_layout,
                top_k,
                1.25,
                1e-6,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut scratch,
                &mut d_out,
                accumulate,
            )
            .expect("routed table ffn");
            routed_table_ffn(
                &cuda,
                &blas,
                &d_wrong_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &dev_layout,
                top_k,
                1.25,
                1e-6,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut scratch,
                &mut d_wrong_out,
                accumulate,
            )
            .expect("routed table ffn wrong");

            let mut got = vec![0.0f32; hidden];
            let mut got_wrong = vec![0.0f32; hidden];
            d_out.download(&cuda, &mut got).expect("dl");
            d_wrong_out
                .download(&cuda, &mut got_wrong)
                .expect("dl wrong");
            let rel = relative(&got, &want);
            let wrong_rel = relative(&got_wrong, &want);
            println!("table decode [{label}]: rel {rel:.2e}, wrong x {wrong_rel:.2e}");
            assert!(rel < 5e-3, "{label}: residual {rel:.2e}");
            assert!(
                wrong_rel > 50.0 * rel.max(1e-5),
                "{label}: insufficient discrimination ({rel:.2e} vs {wrong_rel:.2e})"
            );
        }

        // 2. Odd `rows` and ragged-tail `cols % 32 != 0` (including `rem = 20 > 16`
        //    in half-warp and `rem = 16` in `bpr > 16`) verified against the
        //    batched grouped kernel (`n = 1`), covering odd-row tails on both
        //    `gate_up` (`Separate` and `Stacked`) and `down`.
        let ragged_cases = [
            // (label, hidden, width, top_k, separate, tq, accumulate)
            (
                "sep odd-515 rem20 halfwarp",
                515usize,
                500usize,
                3usize,
                true,
                false,
                true,
            ),
            ("sep odd-513 odd-width-259", 513, 259, 2, true, false, false),
            (
                "stk tq odd-515 rem20 halfwarp",
                515,
                500,
                4,
                false,
                true,
                false,
            ),
            (
                "stk nq4 odd-515 bpr18 rem16",
                515,
                560,
                2,
                false,
                false,
                true,
            ),
        ];
        for (label, hidden, width, top_k, separate, tq, accumulate) in ragged_cases {
            let router = synthetic_f32(experts, hidden);
            let bias = [0.2f32, -0.15, 0.3, -0.05];
            let x: Vec<f32> = (0..hidden)
                .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
                .collect();
            let pre: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.004 - 0.5).collect();
            let dev_layout = if separate {
                let gates: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 5, e % 2 == 1))
                    .collect();
                let ups: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(width, hidden, e + 19, false))
                    .collect();
                let downs: Vec<Mat> = (0..experts)
                    .map(|e| make_table_mat(hidden, width, e + 37, e % 2 == 1))
                    .collect();
                let g_refs: Vec<&Mat> = gates.iter().collect();
                let u_refs: Vec<&Mat> = ups.iter().collect();
                let d_refs: Vec<&Mat> = downs.iter().collect();
                TableExpertLayout::Separate {
                    gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                    up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                    down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
                }
            } else {
                let gu_mat = make_table_mat(experts * 2 * width, hidden, 61, tq);
                let dn_mat = make_table_mat(experts * hidden, width, 83, tq);
                TableExpertLayout::Stacked {
                    gate_up: TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width)
                        .expect("gu"),
                    down: TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden)
                        .expect("dn"),
                    layout: TableGateUpLayout::Interleaved,
                }
            };
            let d_router = cuda.alloc_from(&router).expect("router");
            let d_bias = cuda.alloc_from(&bias).expect("bias");
            let d_x = cuda.alloc_from(&x).expect("x");
            let mut d_single = if accumulate {
                cuda.alloc_from(&pre).expect("pre single")
            } else {
                cuda.alloc_from(&vec![999.0f32; hidden])
                    .expect("dirty single")
            };
            let mut d_batch = if accumulate {
                cuda.alloc_from(&pre).expect("pre batch")
            } else {
                cuda.alloc_from(&vec![-999.0f32; hidden])
                    .expect("dirty batch")
            };
            let mut single_scratch =
                TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
            let mut batch_scratch = TableRoutedBatchScratch::default();
            routed_table_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &dev_layout,
                top_k,
                1.25,
                1e-6,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut single_scratch,
                &mut d_single,
                accumulate,
            )
            .expect("single ragged");
            routed_table_ffn_batch(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &dev_layout,
                top_k,
                1.25,
                1e-6,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut batch_scratch,
                &mut d_batch,
                1,
                accumulate,
            )
            .expect("batch ragged");
            let mut got = vec![0.0f32; hidden];
            let mut want = vec![0.0f32; hidden];
            d_single.download(&cuda, &mut got).expect("dl single");
            d_batch.download(&cuda, &mut want).expect("dl batch");
            let rel = relative(&got, &want);
            println!("table decode ragged [{label}]: single vs batch rel {rel:.2e}");
            assert!(rel < 1e-5, "{label}: single vs batch residual {rel:.2e}");
        }
    }

    #[test]
    fn routed_ffn_multi_row_matches_cpu_for_nvfp4_and_mxfp8() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        // Full routed_ffn at rows >= 512 (triggers kRows = 2 on both gate_up and down).
        let experts = 4usize;
        let top_k = 3usize;
        let hidden = 512usize;
        let width = 512usize;
        let router = synthetic_f32(experts, hidden);
        let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.25)
            .collect();
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_x = cuda.alloc_from(&x).expect("x");

        let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
            .map(|i| {
                let hi =
                    ((i.wrapping_mul(37) ^ (i >> 7).wrapping_mul(13) ^ (i >> 11) ^ 5) & 0x0F) as u8;
                let lo =
                    ((i.wrapping_mul(29) ^ (i >> 8).wrapping_mul(17) ^ (i >> 12) ^ 9) & 0x0F) as u8;
                (hi << 4) | lo
            })
            .collect();
        let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
            .map(|i| 0x24 + ((i * 5) % 8) as u8)
            .collect();
        let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 0.5 - 0.05 * e as f32).collect();
        let nv_gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &nv_gu_codes,
            &nv_gu_scales,
            Some(&nv_gu_factors),
        )
        .expect("nv gu");

        let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
            .map(|i| {
                let hi =
                    ((i.wrapping_mul(41) ^ (i >> 7).wrapping_mul(19) ^ (i >> 11) ^ 3) & 0x0F) as u8;
                let lo =
                    ((i.wrapping_mul(31) ^ (i >> 8).wrapping_mul(23) ^ (i >> 12) ^ 7) & 0x0F) as u8;
                (hi << 4) | lo
            })
            .collect();
        let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
            .map(|i| 0x24 + ((i * 7) % 8) as u8)
            .collect();
        let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.4 + 0.04 * e as f32).collect();
        let nv_dn_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &nv_dn_codes,
            &nv_dn_scales,
            Some(&nv_dn_factors),
        )
        .expect("nv dn");

        let mx_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden)
            .map(|i| ((((i * 7) & 1) << 7) as u8) | (((i * 13 + 5) % 0x48) as u8))
            .collect();
        let mx_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 32)
            .map(|i| 124 + (i % 5) as u8)
            .collect();
        let mx_gu_payload = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &mx_gu_codes,
            &mx_gu_scales,
            None,
        )
        .expect("mx gu");

        let mx_dn_codes: Vec<u8> = (0..experts * hidden * width)
            .map(|i| ((((i * 11 + 1) & 1) << 7) as u8) | (((i * 17 + 3) % 0x48) as u8))
            .collect();
        let mx_dn_scales: Vec<u8> = (0..experts * hidden * width / 32)
            .map(|i| 123 + (i % 4) as u8)
            .collect();
        let mx_dn_payload = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, hidden as u64, width as u64],
            &mx_dn_codes,
            &mx_dn_scales,
            None,
        )
        .expect("mx dn");

        let mut scratch =
            RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        for (label, fmt, dt, gu_p, dn_p) in [
            (
                "nvfp4 512x512",
                ExpertFormat::NvFp4,
                ModelDType::NVFP4,
                &nv_gu_payload,
                &nv_dn_payload,
            ),
            (
                "mxfp8 512x512",
                ExpertFormat::MxFp8,
                ModelDType::MXFP8,
                &mx_gu_payload,
                &mx_dn_payload,
            ),
        ] {
            let cpu_block = MoELayer {
                router: Weight::Dense {
                    name: "router".to_string(),
                    mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                        .expect("router"),
                },
                expert_bias: LoadedVec {
                    name: "bias".to_string(),
                    dtype: ModelDType::F32,
                    values: vec![0.0; experts],
                },
                shared: None,
                experts: MoEExperts::Stacked(Box::new(StackedExperts {
                    gate_up: StackedMat::Native(
                        NativeExpertMat::from_owned(dt, [experts, 2 * width, hidden], gu_p.clone())
                            .expect("cpu gu"),
                    ),
                    down: StackedMat::Native(
                        NativeExpertMat::from_owned(dt, [experts, hidden, width], dn_p.clone())
                            .expect("cpu dn"),
                    ),
                    experts,
                    intermediate: width,
                    rows: mantle_engine::runtime::StackedRows::Interleaved,
                    gate_up_name: String::new(),
                    down_name: String::new(),
                })),
                activation: MoEActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
                router_score: RouterScore::ExactSigmoid,
                top_k,
                route_scale: 1.0,
                norm_eps: 0.0,
            };
            let (_, cpu_out) = run_cpu_moe(&cpu_block, hidden, &x);
            let d_gu =
                NativeExpertWeights::from_payload(&cuda, fmt, [experts, 2 * width, hidden], gu_p)
                    .expect("d gu");
            let d_dn =
                NativeExpertWeights::from_payload(&cuda, fmt, [experts, hidden, width], dn_p)
                    .expect("d dn");
            let mut d_out = cuda.alloc_from(&vec![999.0f32; hidden]).expect("out");
            routed_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                None,
                0,
                &d_gu,
                &d_dn,
                top_k,
                1.0,
                0.0,
                RouterScore::ExactSigmoid,
                TableGateUpLayout::Interleaved,
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
                &mut scratch,
                &mut d_out,
                false,
            )
            .expect("routed ffn");
            let mut got = vec![0.0f32; hidden];
            d_out.download(&cuda, &mut got).expect("dl");
            let signal = cpu_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let rel = relative(&got, &cpu_out);
            println!("native multi-row [{label}]: rel {rel:.2e} (signal {signal:.2e})");
            assert!(
                signal > 1e-2,
                "{label}: degenerate zero signal {signal:.2e}"
            );
            assert!(rel < 1e-5, "{label}: residual {rel:.2e}");
        }

        // Odd rows >= 512 (515) directly exercises the kRows = 2 tail guard
        // against single-expert `matvec` for both NVFP4 and MXFP8.
        let odd_rows = 515usize;
        let odd_cols = 512usize;
        let d_indices = cuda.alloc_i32(2).expect("idx");
        d_indices.upload_i32(&cuda, &[2, 0]).expect("upload idx");
        let d_weights = cuda.alloc_from(&[0.6f32, 0.4]).expect("w");
        let d_x_odd = cuda.alloc_from(&x).expect("x_odd");
        for (label, fmt) in [
            ("nvfp4 odd-515", ExpertFormat::NvFp4),
            ("mxfp8 odd-515", ExpertFormat::MxFp8),
        ] {
            let payload = match fmt {
                ExpertFormat::NvFp4 => {
                    let codes: Vec<u8> = (0..experts * odd_rows * odd_cols / 2)
                        .map(|i| (((i * 9 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 3) & 0x0F) as u8)
                        .collect();
                    let scales: Vec<u8> = (0..experts * odd_rows * odd_cols / 16)
                        .map(|i| 0x30 + ((i * 3) % 10) as u8)
                        .collect();
                    let factors = vec![0.8f32; experts];
                    mcf::encode_native_experts(
                        fmt,
                        &[experts as u64, odd_rows as u64, odd_cols as u64],
                        &codes,
                        &scales,
                        Some(&factors),
                    )
                    .expect("nv odd")
                }
                ExpertFormat::MxFp8 => {
                    let codes: Vec<u8> = (0..experts * odd_rows * odd_cols)
                        .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
                        .collect();
                    let scales: Vec<u8> = (0..experts * odd_rows * odd_cols / 32)
                        .map(|i| 124 + (i % 5) as u8)
                        .collect();
                    mcf::encode_native_experts(
                        fmt,
                        &[experts as u64, odd_rows as u64, odd_cols as u64],
                        &codes,
                        &scales,
                        None,
                    )
                    .expect("mx odd")
                }
            };
            let mat = NativeExpertWeights::from_payload(
                &cuda,
                fmt,
                [experts, odd_rows, odd_cols],
                &payload,
            )
            .expect("odd mat");
            let mut d_routed = cuda.alloc_f32(2 * odd_rows).expect("routed y");
            mat.routed_matvec(&cuda, &d_indices, &d_weights, 2, &d_x_odd, 0, &mut d_routed)
                .expect("odd routed");
            let mut got_all = vec![0.0f32; 2 * odd_rows];
            d_routed.download(&cuda, &mut got_all).expect("dl odd");
            for (slot, &eid) in [2usize, 0].iter().enumerate() {
                let mut d_ref = cuda.alloc_f32(odd_rows).expect("ref y");
                mat.matvec(&cuda, eid, &d_x_odd, &mut d_ref).expect("ref");
                let mut want = vec![0.0f32; odd_rows];
                d_ref.download(&cuda, &mut want).expect("dl ref");
                let rel = relative(&got_all[slot * odd_rows..(slot + 1) * odd_rows], &want);
                assert_eq!(
                    rel, 0.0,
                    "{label} slot {slot} should be bit-exact vs matvec"
                );
            }
        }
    }

    #[test]
    fn dot_sigmoid_scale_f32_matches_blas_and_discriminates_wrong_inputs() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = crate::Blas::new(&cuda).expect("blas");
        for hidden in [32usize, 137, 2048] {
            let gate: Vec<f32> = (0..hidden)
                .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.04)
                .collect();
            let x: Vec<f32> = (0..hidden)
                .map(|i| (((i * 29 + 3) % 47) as f32 - 23.0) * 0.05)
                .collect();
            let y: Vec<f32> = (0..hidden)
                .map(|i| (((i * 17 + 11) % 37) as f32 - 18.0) * 0.1)
                .collect();
            let d_gate = cuda.alloc_from(&gate).expect("gate");
            let d_x = cuda.alloc_from(&x).expect("x");

            let mut d_logit = cuda.alloc_f32(1).expect("logit");
            blas.matvec_f32(&mut d_logit, &d_gate, &d_x, 1, hidden, hidden)
                .expect("blas");
            let mut d_ref = cuda.alloc_from(&y).expect("ref");
            crate::scale_by_sigmoid_scalar(&cuda, &mut d_ref, &d_logit, hidden).expect("scale_ref");

            let mut d_got = cuda.alloc_from(&y).expect("got");
            dot_sigmoid_scale_f32(&cuda, &mut d_got, &d_gate, &d_x, hidden).expect("fused");

            let mut got = vec![0.0f32; hidden];
            let mut want = vec![0.0f32; hidden];
            d_got.download(&cuda, &mut got).expect("dl got");
            d_ref.download(&cuda, &mut want).expect("dl want");
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-6, "hidden={hidden}: max_err {max_err} >= 1e-6");

            // Wrong-input check: negated gate flips the sigmoid scaling factor.
            let neg_gate: Vec<f32> = gate.iter().map(|v| -v).collect();
            let d_ngate = cuda.alloc_from(&neg_gate).expect("ngate");
            let mut d_bad = cuda.alloc_from(&y).expect("bad");
            dot_sigmoid_scale_f32(&cuda, &mut d_bad, &d_ngate, &d_x, hidden).expect("bad fused");
            let mut bad = vec![0.0f32; hidden];
            d_bad.download(&cuda, &mut bad).expect("dl bad");
            let diff = got
                .iter()
                .zip(&bad)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff > 1e-2,
                "hidden={hidden}: wrong input did not change output"
            );
        }
    }

    #[test]
    fn native_routed_down_accum_matches_matvec_plus_reduce() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let experts = 10usize;
        let rows = 512usize;
        let cols = 256usize;
        for fmt in [ExpertFormat::NvFp4, ExpertFormat::MxFp8] {
            let payload = match fmt {
                ExpertFormat::NvFp4 => {
                    let codes: Vec<u8> = (0..experts * rows * cols / 2)
                        .map(|i| (((i * 7 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 3) & 0x0F) as u8)
                        .collect();
                    let scales: Vec<u8> = (0..experts * rows * cols / 16)
                        .map(|i| 0x30 + ((i * 3) % 10) as u8)
                        .collect();
                    let factors = vec![0.75f32; experts];
                    mcf::encode_native_experts(
                        fmt,
                        &[experts as u64, rows as u64, cols as u64],
                        &codes,
                        &scales,
                        Some(&factors),
                    )
                    .expect("nv")
                }
                ExpertFormat::MxFp8 => {
                    let codes: Vec<u8> = (0..experts * rows * cols)
                        .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
                        .collect();
                    let scales: Vec<u8> = (0..experts * rows * cols / 32)
                        .map(|i| 124 + (i % 5) as u8)
                        .collect();
                    mcf::encode_native_experts(
                        fmt,
                        &[experts as u64, rows as u64, cols as u64],
                        &codes,
                        &scales,
                        None,
                    )
                    .expect("mx")
                }
            };
            let mat =
                NativeExpertWeights::from_payload(&cuda, fmt, [experts, rows, cols], &payload)
                    .expect("mat");
            for top_k in [2usize, 4, 8] {
                let ids: Vec<i32> = (0..top_k).map(|i| ((i * 3 + 1) % experts) as i32).collect();
                let ws: Vec<f32> = (0..top_k).map(|i| 0.1 + 0.05 * i as f32).collect();
                let xs: Vec<f32> = (0..top_k * cols)
                    .map(|i| (((i * 13 + 7) % 41) as f32 - 20.0) * 0.05)
                    .collect();
                let d_ids = cuda.alloc_i32(top_k).expect("ids");
                d_ids.upload_i32(&cuda, &ids).expect("up ids");
                let d_ws = cuda.alloc_from(&ws).expect("ws");
                let d_xs = cuda.alloc_from(&xs).expect("xs");

                let mut d_expert_out = cuda.alloc_f32(top_k * rows).expect("eo");
                mat.routed_matvec(&cuda, &d_ids, &d_ws, top_k, &d_xs, cols, &mut d_expert_out)
                    .expect("routed_matvec");
                let mut d_ref = cuda.alloc_f32(rows).expect("ref");
                weighted_reduce(&cuda, &mut d_ref, &d_expert_out, &d_ws, top_k, rows)
                    .expect("weighted_reduce");

                let mut d_got = cuda.alloc_f32(rows).expect("got");
                mat.routed_down_accum(&cuda, &d_ids, &d_ws, top_k, &d_xs, cols, &mut d_got, false)
                    .expect("down_accum");

                let mut want = vec![0.0f32; rows];
                let mut got = vec![0.0f32; rows];
                d_ref.download(&cuda, &mut want).expect("dl want");
                d_got.download(&cuda, &mut got).expect("dl got");
                let rel = relative(&got, &want);
                assert!(rel < 1e-5, "{fmt:?} top_k={top_k}: rel={rel:.3e}");

                // accumulate = true doubles the output.
                mat.routed_down_accum(&cuda, &d_ids, &d_ws, top_k, &d_xs, cols, &mut d_got, true)
                    .expect("down_accum accum");
                let mut doubled = vec![0.0f32; rows];
                d_got.download(&cuda, &mut doubled).expect("dl doubled");
                let want2: Vec<f32> = want.iter().map(|v| v * 2.0).collect();
                assert!(relative(&doubled, &want2) < 1e-5);

                // Wrong-input discrimination: negating weights negates output.
                let neg_ws: Vec<f32> = ws.iter().map(|w| -w).collect();
                let d_nws = cuda.alloc_from(&neg_ws).expect("nws");
                let mut d_bad = cuda.alloc_f32(rows).expect("bad");
                mat.routed_down_accum(&cuda, &d_ids, &d_nws, top_k, &d_xs, cols, &mut d_bad, false)
                    .expect("bad");
                let mut bad = vec![0.0f32; rows];
                d_bad.download(&cuda, &mut bad).expect("dl bad");
                assert!(relative(&got, &bad) > 0.5);
            }

            // All-zero weights must ignore NaN activations cleanly.
            let zero_ids = cuda.alloc_i32(8).expect("zids");
            zero_ids.upload_i32(&cuda, &[0; 8]).expect("up zids");
            let zero_ws = cuda.alloc_from(&[0.0f32; 8]).expect("zws");
            let nan_xs = cuda.alloc_from(&vec![f32::NAN; 8 * cols]).expect("nan xs");
            let mut d_out = cuda.alloc_from(&vec![42.0f32; rows]).expect("out");
            mat.routed_down_accum(
                &cuda, &zero_ids, &zero_ws, 8, &nan_xs, cols, &mut d_out, false,
            )
            .expect("zero weights");
            let mut got = vec![0.0f32; rows];
            d_out.download(&cuda, &mut got).expect("dl z");
            assert!(got.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn table_down_accum_slot_parallel_matches_cpu() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");
        let experts = 10usize;
        let hidden = 544usize;
        let top_k = 8usize;
        for width in [512usize, 768usize] {
            let router = synthetic_f32(experts, hidden);
            let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bias: Vec<f32> = (0..experts).map(|i| (i as f32 - 4.0) * 0.07).collect();
            let x: Vec<f32> = (0..hidden)
                .map(|i| ((i % 23) as f32 * 0.09 - 1.0).sin() * 0.75)
                .collect();
            let gates: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 3, e % 2 == 1))
                .collect();
            let ups: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(width, hidden, e + 17, false))
                .collect();
            let downs: Vec<Mat> = (0..experts)
                .map(|e| make_table_mat(hidden, width, e + 31, e % 2 == 1))
                .collect();
            let g_refs: Vec<&Mat> = gates.iter().collect();
            let u_refs: Vec<&Mat> = ups.iter().collect();
            let d_refs: Vec<&Mat> = downs.iter().collect();
            let dev_layout = TableExpertLayout::Separate {
                gate: TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                up: TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up"),
                down: TableExpertMatrix::from_separate(&cuda, &d_refs).expect("down"),
            };
            let cpu_experts = MoEExperts::Separate(
                (0..experts)
                    .map(|e| mantle_engine::runtime::MoEExpert {
                        gate: Weight::QuantRaw {
                            name: format!("g{e}"),
                            mat: gates[e].clone(),
                        },
                        up: Weight::QuantRaw {
                            name: format!("u{e}"),
                            mat: ups[e].clone(),
                        },
                        down: Weight::QuantRaw {
                            name: format!("d{e}"),
                            mat: downs[e].clone(),
                        },
                    })
                    .collect(),
            );
            let cpu_block = MoELayer {
                router: Weight::Dense {
                    name: "router".to_string(),
                    mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes)
                        .expect("r"),
                },
                expert_bias: LoadedVec {
                    name: "b".to_string(),
                    dtype: ModelDType::F32,
                    values: bias.clone(),
                },
                shared: None,
                experts: cpu_experts,
                activation: MoEActivation::Silu,
                router_score: RouterScore::ExactSigmoid,
                top_k,
                route_scale: 1.0,
                norm_eps: 0.0,
            };
            let (_, want) = run_cpu_moe(&cpu_block, hidden, &x);

            let d_router = cuda.alloc_from(&router).expect("d_router");
            let d_bias = cuda.alloc_from(&bias).expect("d_bias");
            let d_x = cuda.alloc_from(&x).expect("d_x");
            let mut d_out = cuda.alloc_f32(hidden).expect("d_out");
            let mut scratch =
                TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
            routed_table_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &dev_layout,
                top_k,
                1.0,
                0.0,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut scratch,
                &mut d_out,
                false,
            )
            .expect("gpu table moe");
            let mut got = vec![0.0f32; hidden];
            d_out.download(&cuda, &mut got).expect("dl");
            let rel = relative(&got, &want);
            assert!(
                rel < 0.02,
                "table slot-parallel width={width}: rel={rel:.3e}"
            );

            let wrong_x: Vec<f32> = x.iter().map(|v| -v).collect();
            let d_wx = cuda.alloc_from(&wrong_x).expect("wx");
            let mut d_bad = cuda.alloc_f32(hidden).expect("bad");
            routed_table_ffn(
                &cuda,
                &blas,
                &d_wx,
                &d_router,
                Some(&d_bias),
                bias.len(),
                &dev_layout,
                top_k,
                1.0,
                0.0,
                RouterScore::ExactSigmoid,
                RoutedActivation::Silu,
                &mut scratch,
                &mut d_bad,
                false,
            )
            .expect("bad");
            let mut bad = vec![0.0f32; hidden];
            d_bad.download(&cuda, &mut bad).expect("dl bad");
            assert!(relative(&got, &bad) > 0.5);
        }
    }

    #[test]
    fn moe_router_warp_and_multiblock_match_cpu() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        for &(experts, top_k) in &[(64usize, 4usize), (128, 8), (256, 8), (300, 8)] {
            // Include duplicate ties to test lower-index tiebreak across warps/lanes.
            let mut logits: Vec<f32> = (0..experts)
                .map(|i| (((i * 19 + 5) % 43) as f32 - 21.0) * 0.15)
                .collect();
            logits[5] = 4.0;
            logits[37] = 4.0;
            logits[experts - 1] = 4.0;
            let bias: Vec<f32> = (0..experts)
                .map(|i| (((i * 7 + 2) % 13) as f32 - 6.0) * 0.05)
                .collect();
            for (gpu_mode, cpu_mode) in [
                (MOE_ROUTER_FAST_SIGMOID, RouterScore::FastSigmoid),
                (MOE_ROUTER_EXACT_SIGMOID, RouterScore::ExactSigmoid),
                (MOE_ROUTER_SOFTMAX, RouterScore::Softmax),
            ] {
                let mut cpu_idx = vec![usize::MAX; top_k];
                let mut cpu_w = vec![0.0f32; top_k];
                mantle_ops::select_routed_experts(
                    &logits,
                    &bias,
                    top_k,
                    1.75,
                    1e-6,
                    cpu_mode,
                    &mut cpu_idx,
                    &mut cpu_w,
                )
                .expect("cpu");

                let mut d_raw = cuda.alloc_from(&logits).expect("raw");
                let d_bias = cuda.alloc_from(&bias).expect("bias");
                let mut d_idx = cuda.alloc_i32(top_k).expect("idx");
                let mut d_w = cuda.alloc_f32(top_k).expect("w");
                moe_router(
                    &cuda,
                    &mut d_raw,
                    Some(&d_bias),
                    bias.len(),
                    top_k,
                    1.75,
                    1e-6,
                    gpu_mode,
                    experts,
                    &mut d_idx,
                    &mut d_w,
                )
                .expect("gpu router");
                let mut gpu_idx = vec![0i32; top_k];
                let mut gpu_w = vec![0.0f32; top_k];
                d_idx.download_i32(&cuda, &mut gpu_idx).expect("dl idx");
                d_w.download(&cuda, &mut gpu_w).expect("dl w");
                assert_eq!(
                    gpu_idx,
                    cpu_idx.iter().map(|&i| i as i32).collect::<Vec<_>>(),
                    "experts={experts} top_k={top_k} mode={gpu_mode}"
                );
                for (g, c) in gpu_w.iter().zip(&cpu_w) {
                    assert!(
                        (g - c).abs() < 1e-5,
                        "experts={experts} mode={gpu_mode}: {g} vs {c}"
                    );
                }
            }
        }
    }

    #[test]
    fn moe_table_gate_up_act_quant_matches_unfused() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let experts = 6usize;
        let hidden = 128usize;
        // Include partial-32 width (100) alongside multiples of 32 (64).
        for width in [64usize, 100] {
            let x_bpr = hidden.div_ceil(32);
            let act_bpr = width.div_ceil(32);
            let n_tokens = 2usize;
            let top_k = 3usize;
            let slots = n_tokens * top_k;
            let x_vals: Vec<f32> = (0..n_tokens * hidden)
                .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let d_x = cuda.alloc_from(&x_vals).expect("x");
            let mut d_xq = cuda.alloc_i8(n_tokens * x_bpr * 32).expect("xq");
            let mut d_xs = cuda.alloc_f32(n_tokens * x_bpr).expect("xs");
            quant_decode_quantize_x_batch(
                &cuda, &mut d_xq, &mut d_xs, &d_x, n_tokens, hidden, x_bpr,
            )
            .expect("qx");
            // Include out-of-range sentinel (-1) to verify empty-slot zeroing.
            let expert_ids = vec![0i32, 3, -1, 5, 1, 2];
            let d_ids = cuda.alloc_i32(slots).expect("ids");
            d_ids.upload_i32(&cuda, &expert_ids).expect("up ids");
            let wrong_ids = vec![1i32, 4, 2, 0, 5, 3];
            let d_wrong_ids = cuda.alloc_i32(slots).expect("wrong ids");
            d_wrong_ids
                .upload_i32(&cuda, &wrong_ids)
                .expect("up wrong ids");

            for (label, mode_tq) in [("nq4", Some(false)), ("tq", Some(true)), ("mixed", None)] {
                for layout_kind in [0usize, 1, 2] {
                    // 0 = Separate, 1 = Stacked Halves, 2 = Stacked Interleaved
                    if mode_tq.is_none() && layout_kind != 0 {
                        continue;
                    }
                    let (gate_mat, up_mat, layout_code) = if layout_kind == 0 {
                        let gates: Vec<Mat> = (0..experts)
                            .map(|e| {
                                make_table_mat(width, hidden, e + 5, mode_tq.unwrap_or(e % 2 == 1))
                            })
                            .collect();
                        let ups: Vec<Mat> = (0..experts)
                            .map(|e| {
                                make_table_mat(width, hidden, e + 19, mode_tq.unwrap_or(e % 2 == 0))
                            })
                            .collect();
                        let g_refs: Vec<&Mat> = gates.iter().collect();
                        let u_refs: Vec<&Mat> = ups.iter().collect();
                        (
                            TableExpertMatrix::from_separate(&cuda, &g_refs).expect("gate"),
                            Some(TableExpertMatrix::from_separate(&cuda, &u_refs).expect("up")),
                            TableGateUpLayout::Halves as i32,
                        )
                    } else {
                        let tq = mode_tq.expect("stacked uniform");
                        let stacked_mat =
                            make_table_mat(experts * 2 * width, hidden, layout_kind + 41, tq);
                        let code = if layout_kind == 1 {
                            TableGateUpLayout::Halves as i32
                        } else {
                            TableGateUpLayout::Interleaved as i32
                        };
                        (
                            TableExpertMatrix::from_stacked(
                                &cuda,
                                &stacked_mat,
                                experts,
                                2 * width,
                            )
                            .expect("stacked"),
                            None,
                            code,
                        )
                    };

                    for activation in [
                        RoutedActivation::Silu,
                        RoutedActivation::SoftcappedSwiglu {
                            gate_cap: 7.0,
                            up_cap: 7.0,
                        },
                    ] {
                        let (gate_cap, up_cap) = activation.caps();
                        let ref_gu = cuda.alloc_f32(slots * 2 * width).expect("ref gu");
                        let ref_xq = cuda.alloc_i8(slots * act_bpr * 32).expect("ref xq");
                        let ref_xs = cuda.alloc_f32(slots * act_bpr).expect("ref xs");
                        let fused_xq = cuda.alloc_i8(slots * act_bpr * 32).expect("fused xq");
                        let fused_xs = cuda.alloc_f32(slots * act_bpr).expect("fused xs");
                        let wrong_xq = cuda.alloc_i8(slots * act_bpr * 32).expect("wrong xq");
                        let wrong_xs = cuda.alloc_f32(slots * act_bpr).expect("wrong xs");

                        let (q_up, s_up, d_up, gu_rows, hint) = match &up_mat {
                            Some(up) => (
                                up.q.u8_const("test").unwrap(),
                                up.scales.u16_const("test").unwrap(),
                                up.desc
                                    .u8_const("test")
                                    .unwrap()
                                    .cast::<ffi::QuantTableExpertDesc>(),
                                width as i32,
                                combine_format_hints(gate_mat.format_hint(), up.format_hint()),
                            ),
                            None => (
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                (2 * width) as i32,
                                gate_mat.format_hint(),
                            ),
                        };

                        unsafe {
                            let s1 = ffi::mantleCudaMoeTableGateUpDp4aBatch(
                                gate_mat.q.u8_const("test").unwrap(),
                                gate_mat.scales.u16_const("test").unwrap(),
                                gate_mat
                                    .desc
                                    .u8_const("test")
                                    .unwrap()
                                    .cast::<ffi::QuantTableExpertDesc>(),
                                q_up,
                                s_up,
                                d_up,
                                d_ids.i32_const("test").unwrap(),
                                d_xq.i8_const("test").unwrap(),
                                d_xs.f32_const("test").unwrap(),
                                ref_gu.f32_ptr("test").unwrap(),
                                gu_rows,
                                n_tokens as i32,
                                top_k as i32,
                                experts as i32,
                                hidden as i32,
                                x_bpr as i32,
                                hint,
                                cuda.stream,
                            );
                            assert_eq!(s1, 0);
                            if layout_kind == 0
                                && label == "nq4"
                                && activation == RoutedActivation::Silu
                            {
                                let single_gu =
                                    cuda.alloc_f32(top_k * 2 * width).expect("single gu");
                                let s0 = ffi::mantleCudaMoeTableGateUpDp4a(
                                    gate_mat.q.u8_const("test").unwrap(),
                                    gate_mat.scales.u16_const("test").unwrap(),
                                    gate_mat
                                        .desc
                                        .u8_const("test")
                                        .unwrap()
                                        .cast::<ffi::QuantTableExpertDesc>(),
                                    q_up,
                                    s_up,
                                    d_up,
                                    d_ids.i32_const("test").unwrap(),
                                    d_xq.i8_const("test").unwrap(),
                                    d_xs.f32_const("test").unwrap(),
                                    single_gu.f32_ptr("test").unwrap(),
                                    gu_rows,
                                    top_k as i32,
                                    experts as i32,
                                    hidden as i32,
                                    x_bpr as i32,
                                    hint,
                                    cuda.stream,
                                );
                                assert_eq!(s0, 0);
                            }
                            let s2 = ffi::mantleCudaMoeActQuantize(
                                ref_gu.f32_const("test").unwrap(),
                                ref_xq.i8_ptr("test").unwrap(),
                                ref_xs.f32_ptr("test").unwrap(),
                                width as i32,
                                act_bpr as i32,
                                slots as i32,
                                layout_code,
                                activation.code(),
                                gate_cap,
                                up_cap,
                                cuda.stream,
                            );
                            assert_eq!(s2, 0);
                            let s3 = ffi::mantleCudaMoeTableGateUpActQuantDp4a(
                                gate_mat.q.u8_const("test").unwrap(),
                                gate_mat.scales.u16_const("test").unwrap(),
                                gate_mat
                                    .desc
                                    .u8_const("test")
                                    .unwrap()
                                    .cast::<ffi::QuantTableExpertDesc>(),
                                q_up,
                                s_up,
                                d_up,
                                d_ids.i32_const("test").unwrap(),
                                d_xq.i8_const("test").unwrap(),
                                d_xs.f32_const("test").unwrap(),
                                fused_xq.i8_ptr("test").unwrap(),
                                fused_xs.f32_ptr("test").unwrap(),
                                width as i32,
                                n_tokens as i32,
                                top_k as i32,
                                experts as i32,
                                hidden as i32,
                                x_bpr as i32,
                                act_bpr as i32,
                                layout_code,
                                activation.code(),
                                gate_cap,
                                up_cap,
                                hint,
                                cuda.stream,
                            );
                            assert_eq!(s3, 0);
                            let s4 = ffi::mantleCudaMoeTableGateUpActQuantDp4a(
                                gate_mat.q.u8_const("test").unwrap(),
                                gate_mat.scales.u16_const("test").unwrap(),
                                gate_mat
                                    .desc
                                    .u8_const("test")
                                    .unwrap()
                                    .cast::<ffi::QuantTableExpertDesc>(),
                                q_up,
                                s_up,
                                d_up,
                                d_wrong_ids.i32_const("test").unwrap(),
                                d_xq.i8_const("test").unwrap(),
                                d_xs.f32_const("test").unwrap(),
                                wrong_xq.i8_ptr("test").unwrap(),
                                wrong_xs.f32_ptr("test").unwrap(),
                                width as i32,
                                n_tokens as i32,
                                top_k as i32,
                                experts as i32,
                                hidden as i32,
                                x_bpr as i32,
                                act_bpr as i32,
                                layout_code,
                                activation.code(),
                                gate_cap,
                                up_cap,
                                hint,
                                cuda.stream,
                            );
                            assert_eq!(s4, 0);
                        }

                        let mut got_xq = vec![0i8; slots * act_bpr * 32];
                        let mut got_xs = vec![0.0f32; slots * act_bpr];
                        let mut want_xq = vec![0i8; slots * act_bpr * 32];
                        let mut want_xs = vec![0.0f32; slots * act_bpr];
                        let mut bad_xs = vec![0.0f32; slots * act_bpr];
                        fused_xq.download_i8(&cuda, &mut got_xq).unwrap();
                        fused_xs.download(&cuda, &mut got_xs).unwrap();
                        ref_xq.download_i8(&cuda, &mut want_xq).unwrap();
                        ref_xs.download(&cuda, &mut want_xs).unwrap();
                        wrong_xs.download(&cuda, &mut bad_xs).unwrap();

                        assert_eq!(
                            got_xq, want_xq,
                            "xq mismatch {label} layout={layout_kind} width={width}"
                        );
                        assert_eq!(
                            got_xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            want_xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "xs mismatch {label} layout={layout_kind} width={width}"
                        );
                        assert_ne!(got_xs, bad_xs, "discrimination failed");
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_router_matches_f32_for_table_and_native_decode_and_batch() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");
        let experts = 8usize;
        let top_k = 2usize;
        let width = 64usize;
        let hidden = 64usize;
        let n_tokens = 3usize;

        // Quantize router weights to exact BF16 values and expand back to F32 so
        // both buffers represent the exact same weights.
        let mut router_bf16_bytes = Vec::with_capacity(experts * hidden * 2);
        let mut router_f32 = Vec::with_capacity(experts * hidden);
        for e in 0..experts {
            for c in 0..hidden {
                let raw = (((e * 17 + c * 5) % 29) as f32 - 14.0) * 0.04 + (e as f32) * 0.03;
                let bf16 = ((raw.to_bits() + 0x8000) >> 16) as u16;
                router_bf16_bytes.extend_from_slice(&bf16.to_le_bytes());
                router_f32.push(f32::from_bits(u32::from(bf16) << 16));
            }
        }
        let d_router_f32 = cuda.alloc_from(&router_f32).expect("router f32");
        let d_router_bf16 = cuda.alloc_bf16(experts * hidden).expect("router bf16");
        d_router_bf16
            .upload_bytes(&cuda, &router_bf16_bytes)
            .expect("upload bf16 router");

        let bias: Vec<f32> = (0..experts).map(|i| (i as f32) * 0.25).collect();
        let d_bias = cuda.alloc_from(&bias).expect("bias");
        let x_batch: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.06)
            .collect();
        let d_x_one = cuda.alloc_from(&x_batch[..hidden]).expect("x1");
        let d_x_batch = cuda.alloc_from(&x_batch).expect("xb");
        let d_wrong_x = cuda
            .alloc_from(&x_batch.iter().map(|v| -v).collect::<Vec<_>>())
            .expect("wrong x");

        // Table MoE decode + batch
        let table_gu = TableExpertMatrix::from_stacked(
            &cuda,
            &make_table_mat(experts * 2 * width, hidden, 71, false),
            experts,
            2 * width,
        )
        .expect("table gu");
        let table_dn = TableExpertMatrix::from_stacked(
            &cuda,
            &make_table_mat(experts * hidden, width, 73, false),
            experts,
            hidden,
        )
        .expect("table dn");
        let table_layout = TableExpertLayout::Stacked {
            gate_up: table_gu,
            down: table_dn,
            layout: TableGateUpLayout::Interleaved,
        };
        let mut t_scratch = TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
        let mut t_f32 = cuda.alloc_f32(hidden).unwrap();
        let mut t_bf16 = cuda.alloc_f32(hidden).unwrap();
        let mut t_wrong = cuda.alloc_f32(hidden).unwrap();
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x_one,
            &d_router_f32,
            Some(&d_bias),
            bias.len(),
            &table_layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut t_scratch,
            &mut t_f32,
            false,
        )
        .unwrap();
        routed_table_ffn(
            &cuda,
            &blas,
            &d_x_one,
            &d_router_bf16,
            Some(&d_bias),
            bias.len(),
            &table_layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut t_scratch,
            &mut t_bf16,
            false,
        )
        .unwrap();
        routed_table_ffn(
            &cuda,
            &blas,
            &d_wrong_x,
            &d_router_bf16,
            Some(&d_bias),
            bias.len(),
            &table_layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut t_scratch,
            &mut t_wrong,
            false,
        )
        .unwrap();
        let mut got_t_f32 = vec![0.0f32; hidden];
        let mut got_t_bf16 = vec![0.0f32; hidden];
        let mut got_t_wrong = vec![0.0f32; hidden];
        t_f32.download(&cuda, &mut got_t_f32).unwrap();
        t_bf16.download(&cuda, &mut got_t_bf16).unwrap();
        t_wrong.download(&cuda, &mut got_t_wrong).unwrap();
        assert!(relative(&got_t_bf16, &got_t_f32) < 1e-4);
        assert!(relative(&got_t_bf16, &got_t_wrong) > 0.1);

        let mut tb_scratch = TableRoutedBatchScratch::default();
        let mut tb_f32 = cuda.alloc_f32(n_tokens * hidden).unwrap();
        let mut tb_bf16 = cuda.alloc_f32(n_tokens * hidden).unwrap();
        routed_table_ffn_batch(
            &cuda,
            &blas,
            &d_x_batch,
            &d_router_f32,
            Some(&d_bias),
            bias.len(),
            &table_layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut tb_scratch,
            &mut tb_f32,
            n_tokens,
            false,
        )
        .unwrap();
        routed_table_ffn_batch(
            &cuda,
            &blas,
            &d_x_batch,
            &d_router_bf16,
            Some(&d_bias),
            bias.len(),
            &table_layout,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            RoutedActivation::Silu,
            &mut tb_scratch,
            &mut tb_bf16,
            n_tokens,
            false,
        )
        .unwrap();
        let mut got_tb_f32 = vec![0.0f32; n_tokens * hidden];
        let mut got_tb_bf16 = vec![0.0f32; n_tokens * hidden];
        tb_f32.download(&cuda, &mut got_tb_f32).unwrap();
        tb_bf16.download(&cuda, &mut got_tb_bf16).unwrap();
        assert!(relative(&got_tb_bf16, &got_tb_f32) < 5e-3);

        // Native NVFP4 MoE decode + batch
        let nv_gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
            .map(|i| (((i * 37) & 0x0F) << 4 | ((i * 29) & 0x0F)) as u8)
            .collect();
        let nv_gu_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
            .map(|i| 0x30 + (i % 12) as u8)
            .collect();
        let nv_gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.05 * e as f32).collect();
        let nv_dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
            .map(|i| (((i * 41) & 0x0F) << 4 | ((i * 31) & 0x0F)) as u8)
            .collect();
        let nv_dn_scales: Vec<u8> = (0..experts * hidden * width / 16)
            .map(|i| 0x2C + (i % 12) as u8)
            .collect();
        let nv_dn_factors: Vec<f32> = (0..experts).map(|e| 0.8 + 0.03 * e as f32).collect();
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &nv_gu_codes,
            &nv_gu_scales,
            Some(&nv_gu_factors),
        )
        .unwrap();
        let dn_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &nv_dn_codes,
            &nv_dn_scales,
            Some(&nv_dn_factors),
        )
        .unwrap();
        let nv_gu = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, 2 * width, hidden],
            &gu_payload,
        )
        .unwrap();
        let nv_dn = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, hidden, width],
            &dn_payload,
        )
        .unwrap();
        let mut n_scratch = RoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
        let mut n_f32 = cuda.alloc_f32(hidden).unwrap();
        let mut n_bf16 = cuda.alloc_f32(hidden).unwrap();
        routed_ffn(
            &cuda,
            &blas,
            &d_x_one,
            &d_router_f32,
            Some(&d_bias),
            bias.len(),
            &nv_gu,
            &nv_dn,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut n_scratch,
            &mut n_f32,
            false,
        )
        .unwrap();
        routed_ffn(
            &cuda,
            &blas,
            &d_x_one,
            &d_router_bf16,
            Some(&d_bias),
            bias.len(),
            &nv_gu,
            &nv_dn,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut n_scratch,
            &mut n_bf16,
            false,
        )
        .unwrap();
        let mut got_n_f32 = vec![0.0f32; hidden];
        let mut got_n_bf16 = vec![0.0f32; hidden];
        n_f32.download(&cuda, &mut got_n_f32).unwrap();
        n_bf16.download(&cuda, &mut got_n_bf16).unwrap();
        assert!(relative(&got_n_bf16, &got_n_f32) < 1e-4);

        let mut nb_scratch = NativeRoutedBatchScratch::default();
        let mut nb_f32 = cuda.alloc_f32(n_tokens * hidden).unwrap();
        let mut nb_bf16 = cuda.alloc_f32(n_tokens * hidden).unwrap();
        routed_ffn_batch(
            &cuda,
            &blas,
            &d_x_batch,
            &d_router_f32,
            Some(&d_bias),
            bias.len(),
            &nv_gu,
            &nv_dn,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut nb_scratch,
            &mut nb_f32,
            n_tokens,
            false,
        )
        .unwrap();
        routed_ffn_batch(
            &cuda,
            &blas,
            &d_x_batch,
            &d_router_bf16,
            Some(&d_bias),
            bias.len(),
            &nv_gu,
            &nv_dn,
            top_k,
            1.0,
            0.0,
            RouterScore::ExactSigmoid,
            TableGateUpLayout::Interleaved,
            RoutedActivation::Silu,
            &mut nb_scratch,
            &mut nb_bf16,
            n_tokens,
            false,
        )
        .unwrap();
        let mut got_nb_f32 = vec![0.0f32; n_tokens * hidden];
        let mut got_nb_bf16 = vec![0.0f32; n_tokens * hidden];
        nb_f32.download(&cuda, &mut got_nb_f32).unwrap();
        nb_bf16.download(&cuda, &mut got_nb_bf16).unwrap();
        assert!(relative(&got_nb_bf16, &got_nb_f32) < 5e-3);
    }

    #[test]
    fn tc_routed_moe_decode_and_batch_match_host_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = Blas::new(&cuda).expect("blas");
        let (experts, top_k, hidden, width, n_tokens) =
            (6usize, 2usize, 128usize, 128usize, 10usize);
        let mut rng = 0x2c3c_5566_7788_99aau64;
        let mut next = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 32) as f32 / (u32::MAX as f32) - 0.5) * 2.0
        };

        let x_batch: Vec<f32> = (0..n_tokens * hidden).map(|_| next()).collect();
        let x_wrong: Vec<f32> = (0..n_tokens * hidden).map(|_| next()).collect();
        let router_w: Vec<f32> = (0..experts * hidden).map(|_| next() * 0.3).collect();
        let d_x = cuda.alloc_from(&x_batch).unwrap();
        let d_x0 = cuda.alloc_from(&x_batch[..hidden]).unwrap();
        let d_router = cuda.alloc_from(&router_w).unwrap();

        for (bits, group) in [(2u32, 64u32), (3u32, 128u32)] {
            let gu_src: Vec<f32> = (0..experts * 2 * width * hidden)
                .map(|_| next() * 0.25)
                .collect();
            let dn_src: Vec<f32> = (0..experts * hidden * width)
                .map(|_| next() * 0.25)
                .collect();
            let (gu_dt, gu_raw) =
                mcf::encode_tc_tensor(&gu_src, experts * 2 * width, hidden, bits, group).unwrap();
            let (dn_dt, dn_raw) =
                mcf::encode_tc_tensor(&dn_src, experts * hidden, width, bits, group).unwrap();
            let gu_mat =
                Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, gu_raw.clone()).unwrap();
            let dn_mat =
                Mat::from_owned_raw(experts * hidden, width, dn_dt, dn_raw.clone()).unwrap();

            let gu_pool =
                TableExpertMatrix::from_stacked(&cuda, &gu_mat, experts, 2 * width).unwrap();
            let dn_pool = TableExpertMatrix::from_stacked(&cuda, &dn_mat, experts, hidden).unwrap();
            let layout = TableExpertLayout::Stacked {
                gate_up: gu_pool,
                down: dn_pool,
                layout: TableGateUpLayout::Halves,
            };

            // Host spatial reference via mcf::decode_tc_row.
            let gu_layout =
                mcf::tc_payload_layout_for(&[(experts * 2 * width) as u64, hidden as u64], gu_dt)
                    .unwrap();
            let dn_layout =
                mcf::tc_payload_layout_for(&[(experts * hidden) as u64, width as u64], dn_dt)
                    .unwrap();
            let mut gu_dec = vec![0.0f32; experts * 2 * width * hidden];
            for r in 0..experts * 2 * width {
                mcf::decode_tc_row(
                    &gu_raw,
                    &gu_layout,
                    r,
                    hidden,
                    &mut gu_dec[r * hidden..(r + 1) * hidden],
                )
                .unwrap();
            }
            let mut dn_dec = vec![0.0f32; experts * hidden * width];
            for r in 0..experts * hidden {
                mcf::decode_tc_row(
                    &dn_raw,
                    &dn_layout,
                    r,
                    width,
                    &mut dn_dec[r * width..(r + 1) * width],
                )
                .unwrap();
            }

            let eval_host = |xs: &[f32], n: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; n * hidden];
                for t in 0..n {
                    let xt = &xs[t * hidden..(t + 1) * hidden];
                    let mut logits = vec![0.0f32; experts];
                    for e in 0..experts {
                        logits[e] = (0..hidden).map(|c| router_w[e * hidden + c] * xt[c]).sum();
                    }
                    let mut idx = vec![0usize; top_k];
                    let mut wts = vec![0.0f32; top_k];
                    let zero_bias = vec![0.0f32; experts];
                    mantle_ops::routing::select_routed_experts(
                        &logits,
                        &zero_bias,
                        top_k,
                        1.0,
                        0.0,
                        mantle_ops::routing::RouterScore::Softmax,
                        &mut idx,
                        &mut wts,
                    )
                    .unwrap();
                    for (&e, &w) in idx.iter().zip(&wts) {
                        let mut act = vec![0.0f32; width];
                        for (i, slot) in act.iter_mut().enumerate().take(width) {
                            let gr = e * 2 * width + i;
                            let ur = e * 2 * width + width + i;
                            let g: f32 = (0..hidden).map(|c| gu_dec[gr * hidden + c] * xt[c]).sum();
                            let u: f32 = (0..hidden).map(|c| gu_dec[ur * hidden + c] * xt[c]).sum();
                            *slot = (g / (1.0 + (-g).exp())) * u;
                        }
                        for r in 0..hidden {
                            let dr = e * hidden + r;
                            let v: f32 = (0..width).map(|c| dn_dec[dr * width + c] * act[c]).sum();
                            out[t * hidden + r] += w * v;
                        }
                    }
                }
                out
            };
            let want_batch = eval_host(&x_batch, n_tokens);
            let wrong_batch = eval_host(&x_wrong, n_tokens);

            // 1. Decode (`routed_table_ffn`).
            let mut scratch =
                TableRoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
            let mut d_out0 = cuda.alloc_f32(hidden).unwrap();
            routed_table_ffn(
                &cuda,
                &blas,
                &d_x0,
                &d_router,
                None,
                0,
                &layout,
                top_k,
                1.0,
                0.0,
                RouterScore::Softmax,
                RoutedActivation::Silu,
                &mut scratch,
                &mut d_out0,
                false,
            )
            .unwrap();
            let mut got0 = vec![0.0f32; hidden];
            d_out0.download(&cuda, &mut got0).unwrap();
            let rel0 = relative(&got0, &want_batch[..hidden]);
            let wrong0 = relative(&got0, &wrong_batch[..hidden]);

            // 2. Batch prefill (`routed_table_ffn_batch`).
            let mut bscratch = TableRoutedBatchScratch::default();
            let mut d_outb = cuda.alloc_f32(n_tokens * hidden).unwrap();
            routed_table_ffn_batch(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                None,
                0,
                &layout,
                top_k,
                1.0,
                0.0,
                RouterScore::Softmax,
                RoutedActivation::Silu,
                &mut bscratch,
                &mut d_outb,
                n_tokens,
                false,
            )
            .unwrap();
            let mut gotb = vec![0.0f32; n_tokens * hidden];
            d_outb.download(&cuda, &mut gotb).unwrap();
            let relb = relative(&gotb, &want_batch);
            let wrongb = relative(&gotb, &wrong_batch);
            println!(
                "cuda moe tc{bits}-{group}: decode_rel={rel0:.2e} (wrong={wrong0:.2e}) batch_rel={relb:.2e} (wrong={wrongb:.2e})"
            );
            assert!(rel0 < 2e-2, "tc{bits}-{group} moe decode rel={rel0}");
            assert!(
                wrong0 > 0.5,
                "tc{bits}-{group} moe decode discrimination {wrong0}"
            );
            assert!(relb < 2e-2, "tc{bits}-{group} moe batch rel={relb}");
            assert!(
                wrongb > 0.5,
                "tc{bits}-{group} moe batch discrimination {wrongb}"
            );
        }
    }

    #[test]
    fn routed_ffn_halves_with_accumulate_matches_cpu() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("cublas");

        let (experts, top_k, hidden, width, n_tokens) = (6usize, 2usize, 64usize, 32usize, 10usize);
        let xs: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| (((i * 19 + 5) % 41) as f32 * 0.05 - 1.0) * 0.25)
            .collect();
        let router: Vec<f32> = (0..experts * hidden)
            .map(|i| (((i * 11 + 3) % 23) as f32 * 0.09 - 1.0) * 0.35)
            .collect();
        let seed_out: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| ((i * 7 + 1) % 19) as f32 * 0.04 - 0.35)
            .collect();
        let wrong_xs: Vec<f32> = xs.iter().map(|v| -v).collect();
        let d_xs = cuda.alloc_from(&xs).expect("xs");
        let d_router = cuda.alloc_from(&router).expect("router");

        let router_bytes: Vec<u8> = router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nv_gu_raw = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &(0..experts * 2 * width * hidden / 2)
                .map(|i| (i.wrapping_mul(29) ^ 0x5A) as u8)
                .collect::<Vec<_>>(),
            &(0..experts * 2 * width * hidden / 16)
                .map(|i| 0x26 + (i % 6) as u8)
                .collect::<Vec<_>>(),
            Some(
                &(0..experts)
                    .map(|e| 0.8 + 0.05 * e as f32)
                    .collect::<Vec<_>>(),
            ),
        )
        .expect("nv gu");
        let nv_dn_raw = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &(0..experts * hidden * width / 2)
                .map(|i| (i.wrapping_mul(43) ^ 0x3C) as u8)
                .collect::<Vec<_>>(),
            &(0..experts * hidden * width / 16)
                .map(|i| 0x2E + (i % 10) as u8)
                .collect::<Vec<_>>(),
            Some(
                &(0..experts)
                    .map(|e| 0.7 + 0.05 * e as f32)
                    .collect::<Vec<_>>(),
            ),
        )
        .expect("nv dn");
        let mx_gu_raw = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &(0..experts * 2 * width * hidden)
                .map(|i| ((((i * 5) & 1) << 7) as u8) | (((i * 11 + 3) % 0x48) as u8))
                .collect::<Vec<_>>(),
            &(0..experts * 2 * width * hidden / 32)
                .map(|i| 124 + (i % 5) as u8)
                .collect::<Vec<_>>(),
            None,
        )
        .expect("mx gu");
        let mx_dn_raw = mcf::encode_native_experts(
            ExpertFormat::MxFp8,
            &[experts as u64, hidden as u64, width as u64],
            &(0..experts * hidden * width)
                .map(|i| ((((i * 9) & 1) << 7) as u8) | (((i * 17 + 7) % 0x48) as u8))
                .collect::<Vec<_>>(),
            &(0..experts * hidden * width / 32)
                .map(|i| 124 + (i % 5) as u8)
                .collect::<Vec<_>>(),
            None,
        )
        .expect("mx dn");

        let mut single_scratch = RoutedScratch::new(&cuda, experts, top_k, width, hidden).unwrap();
        let mut batch_scratch = NativeRoutedBatchScratch::default();

        for (label, fmt, dt, gu_bytes, dn_bytes) in [
            (
                "nvfp4",
                ExpertFormat::NvFp4,
                ModelDType::NVFP4,
                nv_gu_raw,
                nv_dn_raw,
            ),
            (
                "mxfp8",
                ExpertFormat::MxFp8,
                ModelDType::MXFP8,
                mx_gu_raw,
                mx_dn_raw,
            ),
        ] {
            let gu_cpu =
                NativeExpertMat::from_owned(dt, [experts, 2 * width, hidden], gu_bytes.clone())
                    .unwrap();
            let dn_cpu =
                NativeExpertMat::from_owned(dt, [experts, hidden, width], dn_bytes.clone())
                    .unwrap();
            let block = MoELayer {
                router: Weight::Dense {
                    name: "router".into(),
                    mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                        .unwrap(),
                },
                expert_bias: LoadedVec {
                    name: String::new(),
                    dtype: ModelDType::F32,
                    values: vec![0.0; experts],
                },
                shared: None,
                experts: MoEExperts::Stacked(Box::new(StackedExperts {
                    gate_up: StackedMat::Native(gu_cpu),
                    down: StackedMat::Native(dn_cpu),
                    experts,
                    intermediate: width,
                    rows: mantle_engine::runtime::StackedRows::Halves,
                    gate_up_name: String::new(),
                    down_name: String::new(),
                })),
                activation: MoEActivation::Silu,
                router_score: RouterScore::Softmax,
                top_k,
                route_scale: 1.0,
                norm_eps: 0.0,
            };
            let mut want = vec![0.0f32; n_tokens * hidden];
            mantle_engine::forward::moe_block_seq(&block, hidden, &xs, &mut want).expect("cpu seq");
            let mut wrong = vec![0.0f32; n_tokens * hidden];
            mantle_engine::forward::moe_block_seq(&block, hidden, &wrong_xs, &mut wrong)
                .expect("cpu wrong");
            for (dst, &pre) in want.iter_mut().zip(&seed_out) {
                *dst += pre;
            }
            for (dst, &pre) in wrong.iter_mut().zip(&seed_out) {
                *dst += pre;
            }

            let d_gu = NativeExpertWeights::from_payload(
                &cuda,
                fmt,
                [experts, 2 * width, hidden],
                &gu_bytes,
            )
            .unwrap();
            let d_dn =
                NativeExpertWeights::from_payload(&cuda, fmt, [experts, hidden, width], &dn_bytes)
                    .unwrap();

            // Single-token decode path (`n = 1`) with `Halves` + `accumulate = true`.
            let d_x0 = cuda.alloc_from(&xs[..hidden]).unwrap();
            let mut d_out0 = cuda.alloc_from(&seed_out[..hidden]).unwrap();
            routed_ffn(
                &cuda,
                &blas,
                &d_x0,
                &d_router,
                None,
                0,
                &d_gu,
                &d_dn,
                top_k,
                1.0,
                0.0,
                RouterScore::Softmax,
                TableGateUpLayout::Halves,
                RoutedActivation::Silu,
                &mut single_scratch,
                &mut d_out0,
                true,
            )
            .expect("decode halves");
            let mut got0 = vec![0.0f32; hidden];
            d_out0.download(&cuda, &mut got0).unwrap();
            let rel0 = relative(&got0, &want[..hidden]);
            let wrong0 = relative(&got0, &wrong[..hidden]);
            assert!(rel0 < 1e-4, "{label} halves decode rel={rel0:.2e}");
            assert!(wrong0 > 1e-1, "{label} halves decode wrong={wrong0:.2e}");

            // Direct small batch (`n = 4`) and grouped batch (`n = 10`).
            for &batch_n in &[4usize, n_tokens] {
                let mut d_outb = cuda.alloc_from(&seed_out[..batch_n * hidden]).unwrap();
                routed_ffn_batch(
                    &cuda,
                    &blas,
                    &d_xs,
                    &d_router,
                    None,
                    0,
                    &d_gu,
                    &d_dn,
                    top_k,
                    1.0,
                    0.0,
                    RouterScore::Softmax,
                    TableGateUpLayout::Halves,
                    RoutedActivation::Silu,
                    &mut batch_scratch,
                    &mut d_outb,
                    batch_n,
                    true,
                )
                .expect("batch halves");
                let mut gotb = vec![0.0f32; batch_n * hidden];
                d_outb.download(&cuda, &mut gotb).unwrap();
                let relb = relative(&gotb, &want[..batch_n * hidden]);
                let wrongb = relative(&gotb, &wrong[..batch_n * hidden]);
                assert!(relb < 1e-4, "{label} halves n={batch_n} rel={relb:.2e}");
                assert!(
                    wrongb > 1e-1,
                    "{label} halves n={batch_n} wrong={wrongb:.2e}"
                );
            }
        }
    }

    #[test]
    fn mask_resident_routing_zeroes_cold_and_invalid_slots_and_rejects_oversized_batch() {
        let _lock = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new(0) else {
            return;
        };
        let experts = 6usize;
        let hidden = 32usize;
        let width = 32usize;
        let (gu_dt, gu_raw) = mcf::encode_nq_tensor(
            &vec![0.1f32; experts * 2 * width * hidden],
            experts * 2 * width,
            hidden,
            32,
        )
        .unwrap();
        let (dn_dt, dn_raw) = mcf::encode_nq_tensor(
            &vec![0.1f32; experts * hidden * width],
            experts * hidden,
            width,
            32,
        )
        .unwrap();
        let gu = Mat::from_quant_raw(gu_raw, gu_dt, experts * 2 * width, hidden).unwrap();
        let dn = Mat::from_quant_raw(dn_raw, dn_dt, experts * hidden, width).unwrap();
        let mut pool = TableExpertPool::new_stacked(
            &cuda,
            &gu,
            &dn,
            experts,
            width,
            hidden,
            TableGateUpLayout::Interleaved,
            2,
        )
        .unwrap();
        pool.upload_set(&cuda, &gu, &dn, &[1, 4]).unwrap();

        let mut d_idx = cuda.alloc_i32(6).unwrap();
        let mut d_wts = cuda.alloc_f32(6).unwrap();
        d_idx
            .upload_i32_prefix(&cuda, &[1, 2, 4, -1, 99, 0])
            .unwrap();
        d_wts
            .upload_f32_at(&cuda, 0, &[0.5, 0.4, 0.3, 0.2, 0.1, 0.6])
            .unwrap();
        pool.mask_resident_routing(&cuda, &mut d_idx, &mut d_wts, 6)
            .unwrap();
        let mut got_idx = vec![0i32; 6];
        let mut got_wts = vec![0.0f32; 6];
        d_idx.download_i32_prefix(&cuda, &mut got_idx).unwrap();
        d_wts.download(&cuda, &mut got_wts).unwrap();
        assert_eq!(got_idx, vec![1, 0, 4, 0, 0, 0]);
        assert_eq!(got_wts, vec![0.5, 0.0, 0.3, 0.0, 0.0, 0.0]);

        let d_x = cuda.alloc_f32(hidden).unwrap();
        let mut d_out = cuda.alloc_f32(hidden).unwrap();
        let mut scratch = TableRoutedBatchScratch::default();
        let err = routed_table_ffn_batch_masked(
            &cuda,
            &d_x,
            &pool,
            2,
            RoutedActivation::Silu,
            &mut scratch,
            &mut d_out,
            SMALL_BATCH_DIRECT_MAX + 1,
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("must be in 1..="));
    }
}
