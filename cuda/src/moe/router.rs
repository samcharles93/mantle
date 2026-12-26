//! Host-side router projection and score-mode helpers.

use crate::{
    Blas, Cuda, CudaError, DType, DeviceBuffer, GemmShape, convert_f32_to_bf16_n, moe_router,
    small_bf16_matvec_f32,
};
use mantle_engine::RouterScore;

/// The device router's fast sigmoid, matching the reference kernel.
pub const MOE_ROUTER_FAST_SIGMOID: i32 = 0;

/// The device router's exact sigmoid, matching [`RouterScore::ExactSigmoid`].
pub const MOE_ROUTER_EXACT_SIGMOID: i32 = 1;

/// The device router's softmax over all experts, matching [`RouterScore::Softmax`].
pub const MOE_ROUTER_SOFTMAX: i32 = 2;

/// Maps the CPU's router score onto the device kernel's mode.
pub(super) fn score_mode(score: RouterScore) -> i32 {
    match score {
        RouterScore::FastSigmoid => MOE_ROUTER_FAST_SIGMOID,
        RouterScore::ExactSigmoid => MOE_ROUTER_EXACT_SIGMOID,
        RouterScore::Softmax => MOE_ROUTER_SOFTMAX,
    }
}

pub(super) fn check_router_buffer(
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

pub(super) fn project_router_row(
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

pub(super) fn project_router_row_opt(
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

pub(super) fn project_router_batch(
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

pub(super) fn combine_format_hints(a: i32, b: i32) -> i32 {
    if a == b && a >= 0 { a } else { -1 }
}
