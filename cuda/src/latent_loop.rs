//! Safe CUDA wrappers for latent-loop and Gated DeltaProduct (GDP) kernels:
//! row concatenation, rank-`M` Householder GDP recurrence (`Vkq`/`Qkv`,
//! configurable `l2_eps`), gated group RMSNorm (configurable `norm_before_gate`),
//! squared-ReLU, and FiLM/seam elementwise ops.

#![allow(clippy::too_many_arguments)]

use crate::fused::{QuantTarget, quant_target_ptrs};
use crate::{Cuda, CudaError, DeviceBuffer, check, dim, ffi};

pub(crate) fn require_at_least(
    operation: &'static str,
    buffer: &DeviceBuffer,
    min_elems: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    if buffer.len() < min_elems {
        return Err(CudaError::invalid(
            operation,
            format!(
                "{name} has {} elements, need at least {min_elems}",
                buffer.len()
            ),
        ));
    }
    Ok(())
}

/// Concatenates `[n_rows, a_cols]`, `[n_rows, b_cols]`, and `[n_rows, c_cols]`
/// row-wise into `out` (`[n_rows, a_cols + b_cols + c_cols]`).
pub fn concat_3_rows(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    c: &DeviceBuffer,
    n_rows: usize,
    a_cols: usize,
    b_cols: usize,
    c_cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaConcat3RowsF32";
    let n_c = dim(OP, "n_rows", n_rows)?;
    let a_c = dim(OP, "a_cols", a_cols)?;
    let b_c = dim(OP, "b_cols", b_cols)?;
    let c_c = dim(OP, "c_cols", c_cols)?;
    let total_cols = a_cols
        .checked_add(b_cols)
        .and_then(|s| s.checked_add(c_cols))
        .ok_or_else(|| CudaError::invalid(OP, "total_cols overflows"))?;
    require_at_least(OP, out, n_rows * total_cols, "out")?;
    require_at_least(OP, a, n_rows * a_cols, "a")?;
    require_at_least(OP, b, n_rows * b_cols, "b")?;
    require_at_least(OP, c, n_rows * c_cols, "c")?;
    let out_ptr = out.f32_ptr(OP)?;
    let a_ptr = a.f32_const(OP)?;
    let b_ptr = b.f32_const(OP)?;
    let c_ptr = c.f32_const(OP)?;
    // SAFETY: all buffers are F32 with lengths checked above.
    check(
        unsafe {
            ffi::mantleCudaConcat3RowsF32(
                out_ptr,
                a_ptr,
                b_ptr,
                c_ptr,
                n_c,
                a_c,
                b_c,
                c_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Gated DeltaProduct (GDP) rank-`n_householder` recurrent update over `n`
/// timesteps. When `qkv_order` is `false`, `conv_out` holds `[v, k, q]` (`Vkq`);
/// when `true`, it holds `[q, k, v]` (`Qkv`). Updates `state` in place.
/// Gated DeltaProduct (GDP) recurrent update over `n` sequential tokens with
/// Householder rank `n_householder`.
#[allow(clippy::too_many_arguments)]
pub fn gdp_recurrent(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    a_in: &DeviceBuffer,
    b_in: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scale: f32,
    l2_eps: f32,
    n: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    n_householder: usize,
    qkv_order: bool,
) -> Result<(), CudaError> {
    gdp_recurrent_clamped(
        cuda,
        state,
        conv_out,
        a_log,
        a_in,
        b_in,
        dt_bias,
        out,
        scale,
        l2_eps,
        None,
        n,
        head_key_dim,
        head_value_dim,
        n_value_heads,
        n_key_heads,
        n_householder,
        qkv_order,
        false,
    )
}

/// Gated DeltaProduct (GDP) recurrent update with an optional lower bound on
/// the log-decay exponent `g` and configurable head-major K/V/beta layout.
#[allow(clippy::too_many_arguments)]
pub fn gdp_recurrent_clamped(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    a_in: &DeviceBuffer,
    b_in: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scale: f32,
    l2_eps: f32,
    decay_lower_bound: Option<f32>,
    n: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    n_householder: usize,
    qkv_order: bool,
    head_major: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGdpRecurrentF32";
    let n_c = dim(OP, "n", n)?;
    let hkd_c = dim(OP, "head_key_dim", head_key_dim)?;
    let hvd_c = dim(OP, "head_value_dim", head_value_dim)?;
    let nvh_c = dim(OP, "n_value_heads", n_value_heads)?;
    let nkh_c = dim(OP, "n_key_heads", n_key_heads)?;
    let nh_c = dim(OP, "n_householder", n_householder)?;
    if !n_value_heads.is_multiple_of(n_key_heads) {
        return Err(CudaError::invalid(
            OP,
            "n_value_heads must be divisible by n_key_heads",
        ));
    }
    let key_dim = n_key_heads * head_key_dim;
    let value_dim = n_value_heads * head_value_dim;
    let conv_dim = n_householder * value_dim + (n_householder + 1) * key_dim;
    require_at_least(
        OP,
        state,
        n_value_heads * head_key_dim * head_value_dim,
        "state",
    )?;
    require_at_least(OP, conv_out, n * conv_dim, "conv_out")?;
    require_at_least(OP, a_log, n_value_heads, "a_log")?;
    require_at_least(OP, a_in, n * n_value_heads, "a_in")?;
    require_at_least(OP, b_in, n * n_householder * n_value_heads, "b_in")?;
    require_at_least(OP, dt_bias, n_value_heads, "dt_bias")?;
    require_at_least(OP, out, n * value_dim, "out")?;
    let state_ptr = state.f32_ptr(OP)?;
    let conv_ptr = conv_out.f32_const(OP)?;
    let a_log_ptr = a_log.f32_const(OP)?;
    let a_in_ptr = a_in.f32_const(OP)?;
    let b_in_ptr = b_in.f32_const(OP)?;
    let dt_ptr = dt_bias.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let lb = decay_lower_bound.unwrap_or(f32::NEG_INFINITY);
    // SAFETY: all device pointers are validated F32 allocations covering the checked dimensions.
    check(
        unsafe {
            ffi::mantleCudaGdpRecurrentF32(
                state_ptr,
                conv_ptr,
                a_log_ptr,
                a_in_ptr,
                b_in_ptr,
                dt_ptr,
                out_ptr,
                scale,
                l2_eps,
                lb,
                n_c,
                hkd_c,
                hvd_c,
                nvh_c,
                nkh_c,
                nh_c,
                i32::from(qkv_order),
                i32::from(head_major),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Group RMSNorm with per-channel weights `[n_groups * group_size]`, SiLU gate,
/// configurable `norm_before_gate`, and optional fused int8 block quantization
/// when `n_rows == 1 && group_size % 32 == 0`.
pub fn group_rmsnorm_gated(
    cuda: &Cuda,
    out: Option<&mut DeviceBuffer>,
    o: &DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    group_size: usize,
    n_groups: usize,
    n_rows: usize,
    norm_before_gate: bool,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGroupRmsNormGatedF32";
    let gs_c = dim(OP, "group_size", group_size)?;
    let ng_c = dim(OP, "n_groups", n_groups)?;
    let nr_c = dim(OP, "n_rows", n_rows)?;
    let value_dim = n_groups
        .checked_mul(group_size)
        .ok_or_else(|| CudaError::invalid(OP, "value_dim overflows"))?;
    let total = n_rows
        .checked_mul(value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "total elements overflow"))?;
    if out.is_none() && quant.is_none() {
        return Err(CudaError::invalid(OP, "either out or quant must be set"));
    }
    require_at_least(OP, o, total, "o")?;
    require_at_least(OP, z, total, "z")?;
    require_at_least(OP, weight, value_dim, "weight")?;
    let out_ptr = match out {
        Some(buf) => {
            require_at_least(OP, buf, total, "out")?;
            buf.f32_ptr(OP)?
        }
        None => std::ptr::null_mut(),
    };
    if let Some(ref q) = quant
        && (n_rows != 1 || !group_size.is_multiple_of(32) || q.cols != value_dim)
    {
        return Err(CudaError::invalid(
            OP,
            "quantized output requires n_rows == 1, group_size % 32 == 0, and cols == value_dim",
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(value_dim))?;
    let o_ptr = o.f32_const(OP)?;
    let z_ptr = z.f32_const(OP)?;
    let w_ptr = weight.f32_const(OP)?;
    // SAFETY: buffers are validated for dtype and length above.
    check(
        unsafe {
            ffi::mantleCudaGroupRmsNormGatedF32(
                out_ptr,
                o_ptr,
                z_ptr,
                w_ptr,
                xq_ptr,
                xs_ptr,
                eps,
                gs_c,
                ng_c,
                nr_c,
                i32::from(norm_before_gate),
                cuda.stream,
            )
        },
        OP,
    )
}

/// In-place variant of [`group_rmsnorm_gated`] overwriting `o` after the
/// block-wide norm reduction barrier.
pub fn group_rmsnorm_gated_in_place(
    cuda: &Cuda,
    o: &mut DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    group_size: usize,
    n_groups: usize,
    n_rows: usize,
    norm_before_gate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGroupRmsNormGatedF32";
    let gs_c = dim(OP, "group_size", group_size)?;
    let ng_c = dim(OP, "n_groups", n_groups)?;
    let nr_c = dim(OP, "n_rows", n_rows)?;
    let value_dim = n_groups
        .checked_mul(group_size)
        .ok_or_else(|| CudaError::invalid(OP, "value_dim overflows"))?;
    let total = n_rows
        .checked_mul(value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "total elements overflow"))?;
    require_at_least(OP, o, total, "o")?;
    require_at_least(OP, z, total, "z")?;
    require_at_least(OP, weight, value_dim, "weight")?;
    let o_ptr = o.f32_ptr(OP)?;
    let z_ptr = z.f32_const(OP)?;
    let w_ptr = weight.f32_const(OP)?;
    // SAFETY: `group_rmsnorm_gated_f32_kernel` completes its group reduction
    // and synchronizes with `__syncthreads()` before writing back at the same index.
    check(
        unsafe {
            ffi::mantleCudaGroupRmsNormGatedF32(
                o_ptr,
                o_ptr,
                z_ptr,
                w_ptr,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                eps,
                gs_c,
                ng_c,
                nr_c,
                i32::from(norm_before_gate),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Squared-ReLU (`max(x, 0)^2`) over `n_elems` elements, writing to `out` and/or
/// quantizing into int8 32-element blocks (`quant`).
pub fn relu2_quant(
    cuda: &Cuda,
    out: Option<&mut DeviceBuffer>,
    input: &DeviceBuffer,
    n_elems: usize,
    quant: Option<QuantTarget<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRelu2QuantF32";
    let n_c = dim(OP, "n_elems", n_elems)?;
    if out.is_none() && quant.is_none() {
        return Err(CudaError::invalid(OP, "either out or quant must be set"));
    }
    require_at_least(OP, input, n_elems, "input")?;
    let out_ptr = match out {
        Some(buf) => {
            require_at_least(OP, buf, n_elems, "out")?;
            buf.f32_ptr(OP)?
        }
        None => std::ptr::null_mut(),
    };
    if let Some(ref q) = quant
        && (!n_elems.is_multiple_of(32) || q.cols != n_elems)
    {
        return Err(CudaError::invalid(
            OP,
            "quantized relu2 requires n_elems % 32 == 0 and cols == n_elems",
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(n_elems))?;
    let in_ptr = input.f32_const(OP)?;
    // SAFETY: buffers are validated for dtype and length above.
    check(
        unsafe { ffi::mantleCudaRelu2QuantF32(out_ptr, in_ptr, xq_ptr, xs_ptr, n_c, cuda.stream) },
        OP,
    )
}

/// In-place squared-ReLU (`x[i] = max(x[i], 0)^2`) over `n_elems` elements.
pub fn relu2_in_place(cuda: &Cuda, x: &mut DeviceBuffer, n_elems: usize) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRelu2QuantF32";
    let n_c = dim(OP, "n_elems", n_elems)?;
    require_at_least(OP, x, n_elems, "x")?;
    let ptr = x.f32_ptr(OP)?;
    // SAFETY: elementwise in-place read-modify-write on a validated F32 buffer.
    check(
        unsafe {
            ffi::mantleCudaRelu2QuantF32(
                ptr,
                ptr,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                n_c,
                cuda.stream,
            )
        },
        OP,
    )
}

unsafe extern "C" {
    fn mantleCudaGatedResidualRmsNormFilmQuantF32(
        out: *mut f32,
        x: *mut f32,
        residual_add: *const f32,
        residual_gate: *const f32,
        norm_w: *const f32,
        scale: *const f32,
        shift: *const f32,
        input_mix: *const f32,
        input_h: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        eps: f32,
        n_rows: i32,
        hidden: i32,
        stream: crate::ffi::CudaStream,
    ) -> i32;
}

/// Shared validator and launcher for [`rmsnorm_film_quant`] and
/// [`gated_residual_rmsnorm_film_quant`].
#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_film_quant(
    op: &'static str,
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x_ptr: *mut f32,
    residual: Option<(&DeviceBuffer, Option<&DeviceBuffer>)>,
    norm_w: &DeviceBuffer,
    film: Option<(&DeviceBuffer, &DeviceBuffer)>,
    mix: Option<(&DeviceBuffer, &DeviceBuffer)>,
    quant: Option<QuantTarget<'_>>,
    eps: f32,
    n_rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    let nr_c = dim(op, "n_rows", n_rows)?;
    let h_c = dim(op, "hidden", hidden)?;
    let total = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(op, "n_rows * hidden overflows"))?;
    require_at_least(op, out, total, "out")?;
    require_at_least(op, norm_w, hidden, "norm_w")?;
    let (res_ptr, res_gate_ptr) = match residual {
        Some((res, gate)) => {
            require_at_least(op, res, total, "residual_add")?;
            let gate_ptr = match gate {
                Some(g) => {
                    require_at_least(op, g, hidden, "residual_gate")?;
                    g.f32_const(op)?
                }
                None => std::ptr::null(),
            };
            (res.f32_const(op)?, gate_ptr)
        }
        None => (std::ptr::null(), std::ptr::null()),
    };
    let (scale_ptr, shift_ptr) = match film {
        Some((scale, shift)) => {
            require_at_least(op, scale, hidden, "scale")?;
            require_at_least(op, shift, hidden, "shift")?;
            (scale.f32_const(op)?, shift.f32_const(op)?)
        }
        None => (std::ptr::null(), std::ptr::null()),
    };
    let (mix_ptr, ih_ptr) = match mix {
        Some((input_mix, input_h)) => {
            require_at_least(op, input_mix, hidden, "input_mix")?;
            require_at_least(op, input_h, total, "input_h")?;
            (input_mix.f32_const(op)?, input_h.f32_const(op)?)
        }
        None => (std::ptr::null(), std::ptr::null()),
    };
    if let Some(ref q) = quant
        && (n_rows != 1 || !hidden.is_multiple_of(32) || q.cols != hidden)
    {
        return Err(CudaError::invalid(
            op,
            "quantized rmsnorm_film requires n_rows == 1, hidden % 32 == 0, and cols == hidden",
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(op, quant, Some(hidden))?;
    let out_ptr = out.f32_ptr(op)?;
    let nw_ptr = norm_w.f32_const(op)?;
    // SAFETY: all pointers are validated buffers covering the checked dimensions.
    check(
        unsafe {
            mantleCudaGatedResidualRmsNormFilmQuantF32(
                out_ptr,
                x_ptr,
                res_ptr,
                res_gate_ptr,
                nw_ptr,
                scale_ptr,
                shift_ptr,
                mix_ptr,
                ih_ptr,
                xq_ptr,
                xs_ptr,
                eps,
                nr_c,
                h_c,
                cuda.stream,
            )
        },
        op,
    )
}

/// Fuses an in-place (optionally gated) residual addition into `x`
/// (`x += residual_gate * residual_add` or `x += residual_add`) with RMSNorm +
/// optional FiLM (`scale * y + shift`) + optional `input_mix * input_h` +
/// optional inline block-32 int8 quantization when `n_rows == 1 && hidden % 32 == 0`.
pub fn gated_residual_rmsnorm_film_quant(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &mut DeviceBuffer,
    residual: Option<(&DeviceBuffer, Option<&DeviceBuffer>)>,
    norm_w: &DeviceBuffer,
    film: Option<(&DeviceBuffer, &DeviceBuffer)>,
    mix: Option<(&DeviceBuffer, &DeviceBuffer)>,
    quant: Option<QuantTarget<'_>>,
    eps: f32,
    n_rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGatedResidualRmsNormFilmQuantF32";
    let total = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?;
    require_at_least(OP, x, total, "x")?;
    let x_ptr = x.f32_ptr(OP)?;
    launch_rmsnorm_film_quant(
        OP, cuda, out, x_ptr, residual, norm_w, film, mix, quant, eps, n_rows, hidden,
    )
}

/// Fused RMSNorm + optional FiLM (`scale * y + shift`) + optional
/// `input_mix * input_h` + optional inline block-32 int8 quantization when
/// `n_rows == 1 && hidden % 32 == 0`.
pub fn rmsnorm_film_quant(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    norm_w: &DeviceBuffer,
    film: Option<(&DeviceBuffer, &DeviceBuffer)>,
    mix: Option<(&DeviceBuffer, &DeviceBuffer)>,
    quant: Option<QuantTarget<'_>>,
    eps: f32,
    n_rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRmsNormFilmQuantF32";
    let total = n_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * hidden overflows"))?;
    require_at_least(OP, x, total, "x")?;
    let x_ptr = x.f32_const(OP)? as *mut f32;
    launch_rmsnorm_film_quant(
        OP, cuda, out, x_ptr, None, norm_w, film, mix, quant, eps, n_rows, hidden,
    )
}

/// Fused RMSNorm + optional FiLM (`scale * y + shift`) + optional `input_mix * input_h`.
pub fn rmsnorm_film(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    norm_w: &DeviceBuffer,
    film: Option<(&DeviceBuffer, &DeviceBuffer)>,
    mix: Option<(&DeviceBuffer, &DeviceBuffer)>,
    eps: f32,
    n_rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    rmsnorm_film_quant(cuda, out, x, norm_w, film, mix, None, eps, n_rows, hidden)
}

/// Fuses loop-conditioning adapter gate multiply, SMEM int8 quantization,
/// CachedInt8 `up_proj` DP4A matvec, in-place addition into `y`, and optional
/// inline block-32 int8 quantization of updated `y` into `(xq, xs)`.
pub fn adapter_up_add_quant_q8_dp4a(
    cuda: &Cuda,
    y: &mut DeviceBuffer,
    adapter_mid: &DeviceBuffer,
    adapter_gate: &DeviceBuffer,
    w_q: &DeviceBuffer,
    w_s: &DeviceBuffer,
    quant: Option<QuantTarget<'_>>,
    hidden: usize,
    rank: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAdapterUpAddQuantQ8Dp4aF32";
    let h_c = dim(OP, "hidden", hidden)?;
    let r_c = dim(OP, "rank", rank)?;
    if rank == 0 || rank > 256 || !rank.is_multiple_of(32) {
        return Err(CudaError::invalid(
            OP,
            format!("rank {rank} must be in 32..=256 and a multiple of 32"),
        ));
    }
    let bpr = rank / 32;
    let w_elems = hidden
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * rank overflows"))?;
    let s_elems = hidden
        .checked_mul(bpr)
        .ok_or_else(|| CudaError::invalid(OP, "hidden * bpr overflows"))?;
    require_at_least(OP, y, hidden, "y")?;
    require_at_least(OP, adapter_mid, rank, "adapter_mid")?;
    require_at_least(OP, adapter_gate, rank, "adapter_gate")?;
    require_at_least(OP, w_q, w_elems, "w_q")?;
    require_at_least(OP, w_s, s_elems, "w_s")?;
    if let Some(ref q) = quant
        && (!hidden.is_multiple_of(32) || q.cols != hidden)
    {
        return Err(CudaError::invalid(
            OP,
            "quantized adapter_up_add requires hidden % 32 == 0 and cols == hidden",
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(hidden))?;
    let y_ptr = y.f32_ptr(OP)?;
    let mid_ptr = adapter_mid.f32_const(OP)?;
    let gate_ptr = adapter_gate.f32_const(OP)?;
    let wq_ptr = w_q.i8_const(OP)?;
    let ws_ptr = w_s.f32_const(OP)?;
    // SAFETY: all pointers are validated for dtype and length above.
    check(
        unsafe {
            ffi::mantleCudaAdapterUpAddQuantQ8Dp4aF32(
                y_ptr,
                mid_ptr,
                gate_ptr,
                wq_ptr,
                ws_ptr,
                xq_ptr,
                xs_ptr,
                h_c,
                r_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Broadcast-multiplies each row of `x` (`[n_rows, cols]`) in place by `vec` (`[cols]`).
pub fn mul_broadcast(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    vec: &DeviceBuffer,
    n_rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMulBroadcastF32";
    let nr_c = dim(OP, "n_rows", n_rows)?;
    let c_c = dim(OP, "cols", cols)?;
    require_at_least(OP, x, n_rows * cols, "x")?;
    require_at_least(OP, vec, cols, "vec")?;
    let x_ptr = x.f32_ptr(OP)?;
    let vec_ptr = vec.f32_const(OP)?;
    // SAFETY: validated F32 buffers.
    check(
        unsafe { ffi::mantleCudaMulBroadcastF32(x_ptr, vec_ptr, nr_c, c_c, cuda.stream) },
        OP,
    )
}

/// Fused gated residual: `x[r, c] += gate[c] * branch[r, c]`.
pub fn gated_residual(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    branch: &DeviceBuffer,
    gate: &DeviceBuffer,
    n_rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGatedResidualF32";
    let nr_c = dim(OP, "n_rows", n_rows)?;
    let c_c = dim(OP, "cols", cols)?;
    require_at_least(OP, x, n_rows * cols, "x")?;
    require_at_least(OP, branch, n_rows * cols, "branch")?;
    require_at_least(OP, gate, cols, "gate")?;
    let x_ptr = x.f32_ptr(OP)?;
    let branch_ptr = branch.f32_const(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    // SAFETY: validated F32 buffers.
    check(
        unsafe {
            ffi::mantleCudaGatedResidualF32(x_ptr, branch_ptr, gate_ptr, nr_c, c_c, cuda.stream)
        },
        OP,
    )
}

/// Out-of-place vector addition: `out[i] = a[i] + b[i]`.
pub fn add2(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    n_elems: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAdd2F32";
    let n_c = dim(OP, "n_elems", n_elems)?;
    require_at_least(OP, out, n_elems, "out")?;
    require_at_least(OP, a, n_elems, "a")?;
    require_at_least(OP, b, n_elems, "b")?;
    let out_ptr = out.f32_ptr(OP)?;
    let a_ptr = a.f32_const(OP)?;
    let b_ptr = b.f32_const(OP)?;
    // SAFETY: validated F32 buffers.
    check(
        unsafe { ffi::mantleCudaAdd2F32(out_ptr, a_ptr, b_ptr, n_c, cuda.stream) },
        OP,
    )
}

/// Fused loop state update and exit gate:
/// `beta_s = sigmoid(proj_out + proj_bias) * base_alpha_sp`,
/// `new_state = state + beta_s * (x - state)`,
/// `state = state + exit_gate * (new_state - state)`.
pub fn loop_state_update_exit(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    x: &DeviceBuffer,
    proj_out: &DeviceBuffer,
    proj_bias: &DeviceBuffer,
    base_alpha_sp: &DeviceBuffer,
    exit_gate: &DeviceBuffer,
    n_rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLoopStateUpdateExitF32";
    let nr_c = dim(OP, "n_rows", n_rows)?;
    let h_c = dim(OP, "hidden", hidden)?;
    let total = n_rows * hidden;
    require_at_least(OP, state, total, "state")?;
    require_at_least(OP, x, total, "x")?;
    require_at_least(OP, proj_out, total, "proj_out")?;
    require_at_least(OP, proj_bias, hidden, "proj_bias")?;
    require_at_least(OP, base_alpha_sp, hidden, "base_alpha_sp")?;
    require_at_least(OP, exit_gate, hidden, "exit_gate")?;
    let state_ptr = state.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let proj_ptr = proj_out.f32_const(OP)?;
    let bias_ptr = proj_bias.f32_const(OP)?;
    let alpha_ptr = base_alpha_sp.f32_const(OP)?;
    let gate_ptr = exit_gate.f32_const(OP)?;
    // SAFETY: all buffers are validated F32 allocations covering `total` / `hidden`.
    check(
        unsafe {
            ffi::mantleCudaLoopStateUpdateExitF32(
                state_ptr,
                x_ptr,
                proj_ptr,
                bias_ptr,
                alpha_ptr,
                gate_ptr,
                nr_c,
                h_c,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_ops::activations::{exact_sigmoid, exact_softplus};

    fn cpu_silu(x: f32) -> f32 {
        x * exact_sigmoid(x)
    }

    fn cpu_gdp_recurrent(
        state: &mut [f32],
        conv_out: &[f32],
        a_log: &[f32],
        a_in: &[f32],
        b_in: &[f32],
        dt_bias: &[f32],
        scale: f32,
        l2_eps: f32,
        n: usize,
        d_k: usize,
        d_v: usize,
        h_v: usize,
        h_k: usize,
        m: usize,
        qkv_order: bool,
    ) -> Vec<f32> {
        let group_size = h_v / h_k;
        let key_dim = h_k * d_k;
        let value_dim = h_v * d_v;
        let conv_dim = m * value_dim + (m + 1) * key_dim;
        let (v_base, k_base, q_base) = if qkv_order {
            ((m + 1) * key_dim, key_dim, 0)
        } else {
            (0, m * value_dim, m * value_dim + m * key_dim)
        };
        let mut out = vec![0.0f32; n * value_dim];
        for t in 0..n {
            let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
            for hv in 0..h_v {
                let hk = hv / group_size;
                let s_h = &mut state[hv * d_k * d_v..(hv + 1) * d_k * d_v];
                let dec =
                    (-a_log[hv].exp() * exact_softplus(a_in[t * h_v + hv] + dt_bias[hv])).exp();
                for v in s_h.iter_mut() {
                    *v *= dec;
                }
                for h in 0..m {
                    let k_raw = &row
                        [k_base + h * key_dim + hk * d_k..k_base + h * key_dim + (hk + 1) * d_k];
                    let k_inv = (k_raw.iter().map(|x| x * x).sum::<f32>() + l2_eps)
                        .sqrt()
                        .recip();
                    let k_hat: Vec<f32> = k_raw.iter().map(|x| x * k_inv).collect();
                    let v_raw = &row[v_base + h * value_dim + hv * d_v
                        ..v_base + h * value_dim + (hv + 1) * d_v];
                    let bet = exact_sigmoid(b_in[(t * m + h) * h_v + hv]);
                    let mut delta = vec![0.0f32; d_v];
                    for vi in 0..d_v {
                        let mut pred = 0.0f32;
                        for kk in 0..d_k {
                            pred += s_h[kk * d_v + vi] * k_hat[kk];
                        }
                        delta[vi] = bet * (v_raw[vi] - pred);
                    }
                    for kk in 0..d_k {
                        for vi in 0..d_v {
                            s_h[kk * d_v + vi] += k_hat[kk] * delta[vi];
                        }
                    }
                }
                let q_raw = &row[q_base + hk * d_k..q_base + (hk + 1) * d_k];
                let q_inv = (q_raw.iter().map(|x| x * x).sum::<f32>() + l2_eps)
                    .sqrt()
                    .recip();
                let q_hat: Vec<f32> = q_raw.iter().map(|x| x * q_inv).collect();
                for vi in 0..d_v {
                    let mut sum = 0.0f32;
                    for kk in 0..d_k {
                        sum += s_h[kk * d_v + vi] * q_hat[kk];
                    }
                    out[t * value_dim + hv * d_v + vi] = sum * scale;
                }
            }
        }
        out
    }

    #[test]
    fn gdp_recurrent_matches_cpu_across_shapes_channel_orders_and_l2_eps() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        for &(d_k, d_v, h_k, h_v, m, n) in &[
            (16usize, 8usize, 2usize, 6usize, 3usize, 5usize),
            (64, 32, 2, 6, 3, 4),
        ] {
            let key_dim = h_k * d_k;
            let value_dim = h_v * d_v;
            let conv_dim = m * value_dim + (m + 1) * key_dim;
            let conv_out: Vec<f32> = (0..n * conv_dim)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.025)
                .collect();
            let a_log: Vec<f32> = (0..h_v).map(|h| -1.2 + 0.3 * (h as f32)).collect();
            let dt_bias: Vec<f32> = (0..h_v)
                .map(|h| match h % 3 {
                    0 => -25.0,
                    1 => 0.4,
                    _ => 24.0,
                })
                .collect();
            let a_in: Vec<f32> = (0..n * h_v)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
                .collect();
            let b_in: Vec<f32> = (0..n * m * h_v)
                .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.1)
                .collect();
            let init_state: Vec<f32> = (0..h_v * d_k * d_v)
                .map(|i| (((i * 23 + 7) % 53) as f32 - 26.0) * 0.01)
                .collect();
            let scale = (d_k as f32).sqrt().recip();

            for &(qkv_order, l2_eps) in &[(false, 1e-6f32), (true, 1e-6f32), (false, 1e-1f32)] {
                let mut cpu_state = init_state.clone();
                let cpu_out = cpu_gdp_recurrent(
                    &mut cpu_state,
                    &conv_out,
                    &a_log,
                    &a_in,
                    &b_in,
                    &dt_bias,
                    scale,
                    l2_eps,
                    n,
                    d_k,
                    d_v,
                    h_v,
                    h_k,
                    m,
                    qkv_order,
                );

                let mut d_state = cuda.alloc_from(&init_state).unwrap();
                let d_conv = cuda.alloc_from(&conv_out).unwrap();
                let d_alog = cuda.alloc_from(&a_log).unwrap();
                let d_a = cuda.alloc_from(&a_in).unwrap();
                let d_b = cuda.alloc_from(&b_in).unwrap();
                let d_dt = cuda.alloc_from(&dt_bias).unwrap();
                let mut d_out = cuda.alloc_f32(n * value_dim).unwrap();
                gdp_recurrent(
                    &cuda,
                    &mut d_state,
                    &d_conv,
                    &d_alog,
                    &d_a,
                    &d_b,
                    &d_dt,
                    &mut d_out,
                    scale,
                    l2_eps,
                    n,
                    d_k,
                    d_v,
                    h_v,
                    h_k,
                    m,
                    qkv_order,
                )
                .unwrap();
                let mut gpu_out = vec![0.0f32; n * value_dim];
                let mut gpu_state = vec![0.0f32; init_state.len()];
                d_out.download(&cuda, &mut gpu_out).unwrap();
                d_state.download(&cuda, &mut gpu_state).unwrap();

                let out_err = cpu_out
                    .iter()
                    .zip(gpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let state_err = cpu_state
                    .iter()
                    .zip(gpu_state.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);

                // Discrimination: opposite channel order diverges sharply.
                let mut wrong_state = init_state.clone();
                let wrong_out = cpu_gdp_recurrent(
                    &mut wrong_state,
                    &conv_out,
                    &a_log,
                    &a_in,
                    &b_in,
                    &dt_bias,
                    scale,
                    l2_eps,
                    n,
                    d_k,
                    d_v,
                    h_v,
                    h_k,
                    m,
                    !qkv_order,
                );
                let disc_order = cpu_out
                    .iter()
                    .zip(wrong_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    out_err < 1e-5 && state_err < 1e-5 && disc_order > 1e-2,
                    "gdp {d_k}x{d_v} qkv={qkv_order} eps={l2_eps}: out_err={out_err:.2e} state_err={state_err:.2e} disc_order={disc_order:.2e}"
                );
            }
        }
    }

    #[test]
    fn group_rmsnorm_gated_covers_both_gate_orders_and_per_channel_weights() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        for &(n_groups, group_size, n_rows) in &[(2usize, 24usize, 3usize), (2, 384, 1)] {
            let value_dim = n_groups * group_size;
            let o: Vec<f32> = (0..n_rows * value_dim)
                .map(|i| (((i * 29 + 11) % 71) as f32 - 35.0) * 0.04)
                .collect();
            let z: Vec<f32> = (0..n_rows * value_dim)
                .map(|i| (((i * 17 + 3) % 59) as f32 - 29.0) * 0.07)
                .collect();
            let w: Vec<f32> = (0..value_dim)
                .map(|i| 0.5 + (i as f32) / (value_dim as f32))
                .collect();
            let eps = 1e-5f32;

            let mut cpu_gate_first = vec![0.0f32; n_rows * value_dim];
            let mut cpu_norm_first = vec![0.0f32; n_rows * value_dim];
            for r in 0..n_rows {
                for g in 0..n_groups {
                    let base = r * value_dim + g * group_size;
                    let u: Vec<f32> = (0..group_size)
                        .map(|i| o[base + i] * cpu_silu(z[base + i]))
                        .collect();
                    let inv_u = (u.iter().map(|v| v * v).sum::<f32>() / (group_size as f32) + eps)
                        .sqrt()
                        .recip();
                    let inv_o = (o[base..base + group_size]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f32>()
                        / (group_size as f32)
                        + eps)
                        .sqrt()
                        .recip();
                    for i in 0..group_size {
                        cpu_gate_first[base + i] = u[i] * inv_u * w[g * group_size + i];
                        cpu_norm_first[base + i] =
                            (o[base + i] * inv_o * w[g * group_size + i]) * cpu_silu(z[base + i]);
                    }
                }
            }

            let d_o = cuda.alloc_from(&o).unwrap();
            let d_z = cuda.alloc_from(&z).unwrap();
            let d_w = cuda.alloc_from(&w).unwrap();
            for &(norm_before_gate, want, other) in &[
                (false, &cpu_gate_first, &cpu_norm_first),
                (true, &cpu_norm_first, &cpu_gate_first),
            ] {
                let mut d_out = cuda.alloc_f32(n_rows * value_dim).unwrap();
                let mut d_xq = cuda.alloc_i8(value_dim).unwrap();
                let mut d_xs = cuda.alloc_f32(value_dim.div_ceil(32)).unwrap();
                let quant = (n_rows == 1 && group_size.is_multiple_of(32)).then_some(QuantTarget {
                    xq: &mut d_xq,
                    xs: &mut d_xs,
                    cols: value_dim,
                });
                group_rmsnorm_gated(
                    &cuda,
                    Some(&mut d_out),
                    &d_o,
                    &d_z,
                    &d_w,
                    eps,
                    group_size,
                    n_groups,
                    n_rows,
                    norm_before_gate,
                    quant,
                )
                .unwrap();
                let mut gpu_out = vec![0.0f32; n_rows * value_dim];
                d_out.download(&cuda, &mut gpu_out).unwrap();
                let err = want
                    .iter()
                    .zip(gpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let disc = want
                    .iter()
                    .zip(other.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err < 1e-5 && disc > 1e-2,
                    "group_rmsnorm_gated ({n_groups}x{group_size}, nbg={norm_before_gate}): err={err:.2e} disc={disc:.2e}"
                );
            }
        }
    }

    #[test]
    fn relu2_and_seam_elementwise_kernels_match_cpu() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        let n_rows = 3usize;
        let hidden = 64usize;
        let x: Vec<f32> = (0..n_rows * hidden)
            .map(|i| (((i * 31 + 7) % 61) as f32 - 30.0) * 0.05)
            .collect();
        let input_h: Vec<f32> = (0..n_rows * hidden)
            .map(|i| (((i * 19 + 5) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let norm_w: Vec<f32> = (0..hidden).map(|i| 0.8 + 0.005 * (i as f32)).collect();
        let scale: Vec<f32> = (0..hidden)
            .map(|i| 1.0 + 0.01 * ((i % 9) as f32 - 4.0))
            .collect();
        let shift: Vec<f32> = (0..hidden).map(|i| 0.02 * ((i % 7) as f32 - 3.0)).collect();
        let mix: Vec<f32> = (0..hidden).map(|i| 0.03 * ((i % 5) as f32 - 2.0)).collect();

        let mut d_relu = cuda.alloc_from(&x).unwrap();
        relu2_in_place(&cuda, &mut d_relu, x.len()).unwrap();
        let mut gpu_relu = vec![0.0f32; x.len()];
        d_relu.download(&cuda, &mut gpu_relu).unwrap();
        let relu_err = x
            .iter()
            .zip(gpu_relu.iter())
            .map(|(&v, &g)| ((if v > 0.0 { v * v } else { 0.0 }) - g).abs())
            .fold(0.0f32, f32::max);
        assert!(relu_err < 1e-6, "relu2 err={relu_err:.2e}");

        let d_x = cuda.alloc_from(&x).unwrap();
        let d_ih = cuda.alloc_from(&input_h).unwrap();
        let d_nw = cuda.alloc_from(&norm_w).unwrap();
        let d_sc = cuda.alloc_from(&scale).unwrap();
        let d_sh = cuda.alloc_from(&shift).unwrap();
        let d_mx = cuda.alloc_from(&mix).unwrap();
        let mut d_film = cuda.alloc_f32(x.len()).unwrap();
        rmsnorm_film(
            &cuda,
            &mut d_film,
            &d_x,
            &d_nw,
            Some((&d_sc, &d_sh)),
            Some((&d_mx, &d_ih)),
            1e-5,
            n_rows,
            hidden,
        )
        .unwrap();
        let mut gpu_film = vec![0.0f32; x.len()];
        d_film.download(&cuda, &mut gpu_film).unwrap();
        let mut film_err = 0.0f32;
        for r in 0..n_rows {
            let row = &x[r * hidden..(r + 1) * hidden];
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / (hidden as f32) + 1e-5)
                .sqrt()
                .recip();
            for i in 0..hidden {
                let want = scale[i] * (row[i] * inv * norm_w[i])
                    + shift[i]
                    + mix[i] * input_h[r * hidden + i];
                film_err = film_err.max((want - gpu_film[r * hidden + i]).abs());
            }
        }
        assert!(film_err < 1e-5, "rmsnorm_film err={film_err:.2e}");

        let proj_out = input_h.clone();
        let proj_bias = shift.clone();
        let base_alpha_sp: Vec<f32> = (0..hidden)
            .map(|i| exact_softplus(-1.0 + 0.05 * i as f32))
            .collect();
        let exit_gate = scale.clone();
        let mut state_cpu = x.clone();
        for r in 0..n_rows {
            for i in 0..hidden {
                let idx = r * hidden + i;
                let beta_s = exact_sigmoid(proj_out[idx] + proj_bias[i]) * base_alpha_sp[i];
                let st = state_cpu[idx];
                let new_st = st + beta_s * (input_h[idx] - st);
                state_cpu[idx] = st + exit_gate[i] * (new_st - st);
            }
        }
        let mut d_state = cuda.alloc_from(&x).unwrap();
        let d_proj = cuda.alloc_from(&proj_out).unwrap();
        let d_pbias = cuda.alloc_from(&proj_bias).unwrap();
        let d_alpha = cuda.alloc_from(&base_alpha_sp).unwrap();
        let d_egate = cuda.alloc_from(&exit_gate).unwrap();
        loop_state_update_exit(
            &cuda,
            &mut d_state,
            &d_ih,
            &d_proj,
            &d_pbias,
            &d_alpha,
            &d_egate,
            n_rows,
            hidden,
        )
        .unwrap();
        let mut gpu_state = vec![0.0f32; x.len()];
        d_state.download(&cuda, &mut gpu_state).unwrap();
        let su_err = state_cpu
            .iter()
            .zip(gpu_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(su_err < 1e-6, "loop_state_update_exit err={su_err:.2e}");
    }

    #[test]
    fn rmsnorm_film_quant_and_adapter_up_add_quant_match_unfused() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu = mantle_testkit::gpu_lock();
        let hidden = 128usize;
        let rank = 64usize;
        let bpr_h = hidden / 32;
        let bpr_r = rank / 32;
        let eps = 1e-5f32;

        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.19 - 2.3).sin())
            .collect();
        let norm_w: Vec<f32> = (0..hidden).map(|i| 0.7 + ((i % 9) as f32) * 0.08).collect();
        let scale: Vec<f32> = (0..hidden).map(|i| 0.9 + ((i % 7) as f32) * 0.05).collect();
        let shift: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.13).cos() * 0.25)
            .collect();

        let d_x = cuda.alloc_from(&x).unwrap();
        let d_nw = cuda.alloc_from(&norm_w).unwrap();
        let d_sc = cuda.alloc_from(&scale).unwrap();
        let d_sh = cuda.alloc_from(&shift).unwrap();
        let mut d_y_ref = cuda.alloc_f32(hidden).unwrap();
        let mut d_y_fused = cuda.alloc_f32(hidden).unwrap();
        let mut d_xq_ref = cuda.alloc_i8(hidden).unwrap();
        let mut d_xs_ref = cuda.alloc_f32(bpr_h).unwrap();
        let mut d_xq_fused = cuda.alloc_i8(hidden).unwrap();
        let mut d_xs_fused = cuda.alloc_f32(bpr_h).unwrap();

        rmsnorm_film(
            &cuda,
            &mut d_y_ref,
            &d_x,
            &d_nw,
            Some((&d_sc, &d_sh)),
            None,
            eps,
            1,
            hidden,
        )
        .unwrap();
        crate::quant_decode_quantize_x(
            &cuda,
            &mut d_xq_ref,
            &mut d_xs_ref,
            &d_y_ref,
            hidden,
            bpr_h,
        )
        .unwrap();

        rmsnorm_film_quant(
            &cuda,
            &mut d_y_fused,
            &d_x,
            &d_nw,
            Some((&d_sc, &d_sh)),
            None,
            Some(QuantTarget {
                xq: &mut d_xq_fused,
                xs: &mut d_xs_fused,
                cols: hidden,
            }),
            eps,
            1,
            hidden,
        )
        .unwrap();

        let mut y_ref = vec![0.0f32; hidden];
        let mut y_fused = vec![0.0f32; hidden];
        let mut xq_ref = vec![0i8; hidden];
        let mut xq_fused = vec![0i8; hidden];
        let mut xs_ref = vec![0.0f32; bpr_h];
        let mut xs_fused = vec![0.0f32; bpr_h];
        d_y_ref.download(&cuda, &mut y_ref).unwrap();
        d_y_fused.download(&cuda, &mut y_fused).unwrap();
        d_xq_ref.download_i8(&cuda, &mut xq_ref).unwrap();
        d_xq_fused.download_i8(&cuda, &mut xq_fused).unwrap();
        d_xs_ref.download(&cuda, &mut xs_ref).unwrap();
        d_xs_fused.download(&cuda, &mut xs_fused).unwrap();
        assert_eq!(y_fused, y_ref, "rmsnorm_film_quant y must match unfused");
        assert_eq!(xq_fused, xq_ref, "rmsnorm_film_quant xq must match unfused");
        assert_eq!(xs_fused, xs_ref, "rmsnorm_film_quant xs must match unfused");

        // Fused CachedInt8 adapter epilogue vs unfused mul_broadcast + quant + dp4a + add + quant.
        let mid: Vec<f32> = (0..rank).map(|i| ((i as f32) * 0.27 - 1.4).sin()).collect();
        let gate: Vec<f32> = (0..rank).map(|i| 0.5 + ((i % 11) as f32) * 0.11).collect();
        let w_q: Vec<i8> = (0..hidden * rank)
            .map(|i| (((i * 37 + 13) % 241) as i32 - 120) as i8)
            .collect();
        let w_s: Vec<f32> = (0..hidden * bpr_r)
            .map(|i| 0.005 + ((i * 19) % 23) as f32 * 0.001)
            .collect();

        let mut d_mid = cuda.alloc_from(&mid).unwrap();
        let d_gate = cuda.alloc_from(&gate).unwrap();
        let d_wq = cuda.alloc_i8(w_q.len()).unwrap();
        d_wq.upload_i8(&cuda, &w_q).unwrap();
        let d_ws = cuda.alloc_from(&w_s).unwrap();
        let mut d_mid_q = cuda.alloc_i8(rank).unwrap();
        let mut d_mid_s = cuda.alloc_f32(bpr_r).unwrap();
        let mut d_up_out = cuda.alloc_f32(hidden).unwrap();

        let mut d_y_unfused = cuda.alloc_from(&y_ref).unwrap();
        mul_broadcast(&cuda, &mut d_mid, &d_gate, 1, rank).unwrap();
        crate::quant_decode_quantize_x(&cuda, &mut d_mid_q, &mut d_mid_s, &d_mid, rank, bpr_r)
            .unwrap();
        crate::quant_decode_dp4a(
            &cuda,
            &d_wq,
            &d_ws,
            &d_mid_q,
            &d_mid_s,
            &mut d_up_out,
            hidden,
            bpr_r,
            rank,
        )
        .unwrap();
        crate::add_vectors_n(&cuda, &mut d_y_unfused, &d_up_out, hidden).unwrap();
        crate::quant_decode_quantize_x(
            &cuda,
            &mut d_xq_ref,
            &mut d_xs_ref,
            &d_y_unfused,
            hidden,
            bpr_h,
        )
        .unwrap();

        let d_mid_orig = cuda.alloc_from(&mid).unwrap();
        let mut d_y_adap = cuda.alloc_from(&y_ref).unwrap();
        adapter_up_add_quant_q8_dp4a(
            &cuda,
            &mut d_y_adap,
            &d_mid_orig,
            &d_gate,
            &d_wq,
            &d_ws,
            Some(QuantTarget {
                xq: &mut d_xq_fused,
                xs: &mut d_xs_fused,
                cols: hidden,
            }),
            hidden,
            rank,
        )
        .unwrap();

        let mut y_u = vec![0.0f32; hidden];
        let mut y_f = vec![0.0f32; hidden];
        d_y_unfused.download(&cuda, &mut y_u).unwrap();
        d_y_adap.download(&cuda, &mut y_f).unwrap();
        d_xq_ref.download_i8(&cuda, &mut xq_ref).unwrap();
        d_xq_fused.download_i8(&cuda, &mut xq_fused).unwrap();
        d_xs_ref.download(&cuda, &mut xs_ref).unwrap();
        d_xs_fused.download(&cuda, &mut xs_fused).unwrap();

        let wrong_err = y_ref
            .iter()
            .zip(y_u.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_err = y_f
            .iter()
            .zip(y_u.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            wrong_err > 1e-1,
            "adapter fixture too flat: {wrong_err:.2e}"
        );
        assert!(
            max_err < 1e-4,
            "adapter_up_add_quant_q8_dp4a err={max_err:.2e} (wrong={wrong_err:.2e})"
        );
        let q_max_diff = xq_fused
            .iter()
            .zip(xq_ref.iter())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap_or(0);
        assert!(q_max_diff <= 1, "adapter xq max diff {q_max_diff}");
        let s_max_err = xs_fused
            .iter()
            .zip(xs_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(s_max_err < 1e-5, "adapter xs err={s_max_err:.2e}");
    }
}
