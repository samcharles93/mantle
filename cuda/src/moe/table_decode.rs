//! Single-token level-table routed FFN and scratch.

use super::{
    RoutedActivation, TableExpertLayout, TableGateUpLayout, check_router_buffer,
    project_router_row, score_mode,
};
use crate::ffi;
use crate::{
    Blas, Cuda, CudaError, DType, DeviceBuffer, check, dim, moe_router, quant_decode_quantize_x,
    quant_decode_quantize_x_rht64,
};
use mantle_engine::RouterScore;

/// Reusable device buffers for [`routed_table_ffn`] (zero host copies).
pub struct TableRoutedScratch {
    pub(super) logits: DeviceBuffer,
    pub(super) indices: DeviceBuffer,
    pub(super) weights: DeviceBuffer,
    pub(super) x_xq: DeviceBuffer,
    pub(super) x_xs: DeviceBuffer,
    pub(super) gate_up: DeviceBuffer,
    pub(super) act_xq: DeviceBuffer,
    pub(super) act_xs: DeviceBuffer,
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

/// Direct device-indexed fused gate/up+activation+quant -> down+reduce over
/// `n_tokens` with zero host synchronization.
#[allow(clippy::too_many_arguments)]
pub(super) fn routed_table_direct_steps(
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
