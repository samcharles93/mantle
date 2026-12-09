//! Short-conv, Mamba, DeltaNet and MoE kernels.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{Cuda, CudaError, DeviceBuffer, check, count, dim};

fn require(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    let got = buffer.len;
    if got < needed {
        return Err(CudaError::invalid(
            operation,
            format!("{name} holds {got} elements, kernel needs {needed}"),
        ));
    }
    Ok(())
}

fn require_i32(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    if buffer.dtype() != crate::DType::I32 {
        return Err(CudaError::invalid(
            operation,
            format!("{name} must be an i32 buffer, got {:?}", buffer.dtype()),
        ));
    }
    require(operation, buffer, needed, name)
}

/// ShortConv depthwise convolution for one decode step.
///
/// `proj` is `[b | c | xg]` (three `embd`-element blocks), `conv_w` is
/// `[embd, klen]`, `state` is `[embd, klen-1]` and is updated in place, and
/// `out` is `embd` elements.
pub fn shortconv_depthwise(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    embd: usize,
    klen: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaShortConvDepthwise";
    let proj_elems = embd
        .checked_mul(3)
        .ok_or_else(|| CudaError::invalid(OP, "3 * embd overflows"))?;
    let weight_elems = embd
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "embd * klen overflows"))?;
    let state_elems = embd
        .checked_mul(klen.saturating_sub(1))
        .ok_or_else(|| CudaError::invalid(OP, "embd * (klen-1) overflows"))?;
    require(OP, proj, proj_elems, "proj")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    require(OP, state, state_elems, "state")?;
    require(OP, out, embd, "out")?;
    let embd_cuda = dim(OP, "embd", embd)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let proj_ptr = proj.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaShortConvDepthwise(
                proj_ptr,
                weight_ptr,
                state_ptr,
                out_ptr,
                embd_cuda,
                klen_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// ShortConv depthwise with the host's separate multiply and add.
///
/// The plain [`shortconv_depthwise`] kernel contracts the accumulation into
/// FMA. The dense short-conv host fallback rounds the product and the add
/// separately, so a dense layer uses this variant to stay bit-identical while
/// remaining on device.
pub fn shortconv_depthwise_exact(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    embd: usize,
    klen: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaShortConvDepthwiseExact";
    let proj_elems = embd
        .checked_mul(3)
        .ok_or_else(|| CudaError::invalid(OP, "3 * embd overflows"))?;
    let weight_elems = embd
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "embd * klen overflows"))?;
    let state_elems = embd
        .checked_mul(klen.saturating_sub(1))
        .ok_or_else(|| CudaError::invalid(OP, "embd * (klen-1) overflows"))?;
    require(OP, proj, proj_elems, "proj")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    require(OP, state, state_elems, "state")?;
    require(OP, out, embd, "out")?;
    let embd_cuda = dim(OP, "embd", embd)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let proj_ptr = proj.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaShortConvDepthwiseExact(
                proj_ptr,
                weight_ptr,
                state_ptr,
                out_ptr,
                embd_cuda,
                klen_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched ShortConv depthwise over `n` chunk rows.
///
/// `proj` is `[n, 3*embd]`, `out`/`bx_all` are `[n, embd]`, `state` is the
/// read-only pre-chunk state `[embd, klen-1]`.
pub fn shortconv_depthwise_batch(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &DeviceBuffer,
    out: &mut DeviceBuffer,
    bx_all: Option<&mut DeviceBuffer>,
    n: usize,
    embd: usize,
    klen: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaShortConvDepthwiseBatch";
    let proj_elems = n
        .checked_mul(embd)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| CudaError::invalid(OP, "n * 3 * embd overflows"))?;
    let weight_elems = embd
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "embd * klen overflows"))?;
    let state_elems = embd
        .checked_mul(klen.saturating_sub(1))
        .ok_or_else(|| CudaError::invalid(OP, "embd * (klen-1) overflows"))?;
    let row_elems = n
        .checked_mul(embd)
        .ok_or_else(|| CudaError::invalid(OP, "n * embd overflows"))?;
    require(OP, proj, proj_elems, "proj")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    require(OP, state, state_elems, "state")?;
    require(OP, out, row_elems, "out")?;
    if let Some(buffer) = bx_all.as_deref() {
        require(OP, buffer, row_elems, "bx_all")?;
    }
    let n_cuda = dim(OP, "n", n)?;
    let embd_cuda = dim(OP, "embd", embd)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let proj_ptr = proj.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let state_ptr = state.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let bx_ptr = match bx_all {
        Some(buffer) => buffer.f32_ptr(OP)?,
        None => std::ptr::null_mut(),
    };
    // SAFETY: all buffers cover their documented shapes, bx_all is null or
    // sized, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaShortConvDepthwiseBatch(
                proj_ptr,
                weight_ptr,
                state_ptr,
                out_ptr,
                bx_ptr,
                n_cuda,
                embd_cuda,
                klen_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Rotates the ShortConv state forward by `n` chunk rows into `new_state`.
pub fn shortconv_state_rotate(
    cuda: &Cuda,
    state: &DeviceBuffer,
    bx_all: &DeviceBuffer,
    new_state: &mut DeviceBuffer,
    n: usize,
    embd: usize,
    klen: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaShortConvStateRotate";
    if klen <= 1 {
        return Err(CudaError::invalid(OP, "klen must be greater than one"));
    }
    let state_elems = embd
        .checked_mul(klen - 1)
        .ok_or_else(|| CudaError::invalid(OP, "embd * (klen-1) overflows"))?;
    let row_elems = n
        .checked_mul(embd)
        .ok_or_else(|| CudaError::invalid(OP, "n * embd overflows"))?;
    require(OP, state, state_elems, "state")?;
    require(OP, bx_all, row_elems, "bx_all")?;
    require(OP, new_state, state_elems, "new_state")?;
    let n_cuda = dim(OP, "n", n)?;
    let embd_cuda = dim(OP, "embd", embd)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let state_ptr = state.f32_const(OP)?;
    let bx_ptr = bx_all.f32_const(OP)?;
    let new_ptr = new_state.f32_ptr(OP)?;
    // SAFETY: state/new_state cover embd*(klen-1), bx_all covers n*embd, and
    // the stream is live.
    check(
        unsafe {
            ffi::mantleCudaShortConvStateRotate(
                state_ptr,
                bx_ptr,
                new_ptr,
                n_cuda,
                embd_cuda,
                klen_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Mamba depthwise 1D convolution for one step, updating `state` in place.
pub fn mamba_depthwise_conv(
    cuda: &Cuda,
    input: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    channels: usize,
    klen: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaDepthwiseConv";
    let weight_elems = channels
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "channels * klen overflows"))?;
    let state_elems = channels
        .checked_mul(klen.saturating_sub(1))
        .ok_or_else(|| CudaError::invalid(OP, "channels * (klen-1) overflows"))?;
    require(OP, input, channels, "input")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    if let Some(buffer) = bias {
        require(OP, buffer, channels, "bias")?;
    }
    require(OP, state, state_elems, "state")?;
    require(OP, out, channels, "out")?;
    let channels_cuda = dim(OP, "channels", channels)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let input_ptr = input.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let bias_ptr = match bias {
        Some(buffer) => buffer.f32_const(OP)?,
        None => std::ptr::null(),
    };
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes, bias is null when
    // absent, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaMambaDepthwiseConv(
                input_ptr,
                weight_ptr,
                bias_ptr,
                state_ptr,
                out_ptr,
                channels_cuda,
                klen_cuda,
                i32::from(bias.is_some()),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Mamba selective-SSM scan for one time step, updating `state` in place.
#[allow(clippy::too_many_arguments)]
pub fn mamba_ssm_scan(
    cuda: &Cuda,
    x: &DeviceBuffer,
    dt: &DeviceBuffer,
    b: &DeviceBuffer,
    c: &DeviceBuffer,
    a_log: &DeviceBuffer,
    d_vec: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    head_count: usize,
    head_dim: usize,
    d_state: usize,
    group_size: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaSSMScan";
    if group_size == 0 || !head_count.is_multiple_of(group_size) {
        return Err(CudaError::invalid(
            OP,
            format!("head_count ({head_count}) must be divisible by group_size ({group_size})"),
        ));
    }
    if d_state > 1024 {
        return Err(CudaError::invalid(
            OP,
            "d_state exceeds the 1024-thread block limit",
        ));
    }
    let groups = head_count / group_size;
    let x_elems = head_count
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "head_count * head_dim overflows"))?;
    let state_elems = x_elems
        .checked_mul(d_state)
        .ok_or_else(|| CudaError::invalid(OP, "state shape overflows"))?;
    let bc_elems = groups
        .checked_mul(d_state)
        .ok_or_else(|| CudaError::invalid(OP, "groups * d_state overflows"))?;
    require(OP, x, x_elems, "x")?;
    require(OP, dt, head_count, "dt")?;
    require(OP, b, bc_elems, "b")?;
    require(OP, c, bc_elems, "c")?;
    require(OP, a_log, head_count, "a_log")?;
    require(OP, d_vec, head_count, "d_vec")?;
    require(OP, state, state_elems, "state")?;
    require(OP, out, x_elems, "out")?;
    let head_count_cuda = dim(OP, "head_count", head_count)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let d_state_cuda = dim(OP, "d_state", d_state)?;
    let group_cuda = dim(OP, "group_size", group_size)?;
    let x_ptr = x.f32_const(OP)?;
    let dt_ptr = dt.f32_const(OP)?;
    let b_ptr = b.f32_const(OP)?;
    let c_ptr = c.f32_const(OP)?;
    let a_ptr = a_log.f32_const(OP)?;
    let d_ptr = d_vec.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaMambaSSMScan(
                x_ptr,
                dt_ptr,
                b_ptr,
                c_ptr,
                a_ptr,
                d_ptr,
                state_ptr,
                out_ptr,
                head_count_cuda,
                head_dim_cuda,
                d_state_cuda,
                group_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// `dt = clamp(softplus(dt + bias), t_min, t_max)` with an optional floor.
pub fn mamba_dt_softplus_clamp(
    cuda: &Cuda,
    dt: &mut DeviceBuffer,
    bias: &DeviceBuffer,
    t_min: f32,
    t_max: f32,
    t_floor: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaDtSoftplusClampF32";
    let n = dt.len;
    require(OP, bias, n, "bias")?;
    let n_cuda = dim(OP, "n", n)?;
    let dt_ptr = dt.f32_ptr(OP)?;
    let bias_ptr = bias.f32_const(OP)?;
    // SAFETY: dt and bias hold `n` f32 elements and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaMambaDtSoftplusClampF32(
                dt_ptr,
                bias_ptr,
                n_cuda,
                t_min,
                t_max,
                t_floor,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Per-head L2 normalisation in place: `x *= rsqrt(sum(x^2) + eps)`.
pub fn deltanet_l2norm(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    eps: f32,
    head_dim: usize,
    n_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetL2NormF32";
    let total = head_dim
        .checked_mul(n_heads)
        .ok_or_else(|| CudaError::invalid(OP, "head_dim * n_heads overflows"))?;
    require(OP, x, total, "x")?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_heads_cuda = dim(OP, "n_heads", n_heads)?;
    let x_ptr = x.f32_ptr(OP)?;
    // SAFETY: x covers n_heads*head_dim f32 elements and is mutated in place
    // on a live stream.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetL2NormF32(x_ptr, eps, head_dim_cuda, n_heads_cuda, cuda.stream)
        },
        OP,
    )
}

/// One DeltaNet recurrent step for all value heads, updating `state`.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_recurrent(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    q: &DeviceBuffer,
    k_buf: &DeviceBuffer,
    v: &DeviceBuffer,
    a_log: &DeviceBuffer,
    delta_a: &DeviceBuffer,
    delta_b: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scale: f32,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    group_size: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetRecurrentF32";
    if group_size == 0 {
        return Err(CudaError::invalid(
            OP,
            "group_size must be greater than zero",
        ));
    }
    let state_elems = n_value_heads
        .checked_mul(head_key_dim)
        .and_then(|value| value.checked_mul(head_value_dim))
        .ok_or_else(|| CudaError::invalid(OP, "state shape overflows"))?;
    let qk_elems = n_key_heads
        .checked_mul(head_key_dim)
        .ok_or_else(|| CudaError::invalid(OP, "q/k shape overflows"))?;
    let v_elems = n_value_heads
        .checked_mul(head_value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "v shape overflows"))?;
    require(OP, state, state_elems, "state")?;
    require(OP, q, qk_elems, "q")?;
    require(OP, k_buf, qk_elems, "k_buf")?;
    require(OP, v, v_elems, "v")?;
    for (buffer, name) in [
        (a_log, "a_log"),
        (delta_a, "delta_a"),
        (delta_b, "delta_b"),
        (dt_bias, "dt_bias"),
    ] {
        require(OP, buffer, n_value_heads, name)?;
    }
    require(OP, out, v_elems, "out")?;
    let key_dim_cuda = dim(OP, "head_key_dim", head_key_dim)?;
    let value_dim_cuda = dim(OP, "head_value_dim", head_value_dim)?;
    let n_value_cuda = dim(OP, "n_value_heads", n_value_heads)?;
    let n_key_cuda = dim(OP, "n_key_heads", n_key_heads)?;
    let group_cuda = dim(OP, "group_size", group_size)?;
    let state_ptr = state.f32_ptr(OP)?;
    let q_ptr = q.f32_const(OP)?;
    let k_ptr = k_buf.f32_const(OP)?;
    let v_ptr = v.f32_const(OP)?;
    let a_ptr = a_log.f32_const(OP)?;
    let da_ptr = delta_a.f32_const(OP)?;
    let db_ptr = delta_b.f32_const(OP)?;
    let dt_ptr = dt_bias.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetRecurrentF32(
                state_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                a_ptr,
                da_ptr,
                db_ptr,
                dt_ptr,
                out_ptr,
                scale,
                key_dim_cuda,
                value_dim_cuda,
                n_value_cuda,
                n_key_cuda,
                group_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched causal 1D depthwise convolution followed by SiLU over `[n, channels]`.
pub fn deltanet_conv_silu_batch(
    cuda: &Cuda,
    input: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    n: usize,
    channels: usize,
    klen: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetConvSiLUBatchF32";
    let io_elems = n
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n * channels overflows"))?;
    let weight_elems = channels
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "channels * klen overflows"))?;
    let state_elems = channels
        .checked_mul(klen.saturating_sub(1))
        .ok_or_else(|| CudaError::invalid(OP, "channels * (klen - 1) overflows"))?;
    require(OP, input, io_elems, "input")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    require(OP, state, state_elems.max(1), "state")?;
    require(OP, out, io_elems, "out")?;
    let n_cuda = dim(OP, "n", n)?;
    let channels_cuda = dim(OP, "channels", channels)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let input_ptr = input.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: input/out cover n*channels, conv_w covers channels*klen, state
    // covers at least max(1, channels*(klen-1)) elements on a live stream.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetConvSiLUBatchF32(
                input_ptr,
                weight_ptr,
                state_ptr,
                out_ptr,
                n_cuda,
                channels_cuda,
                klen_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched DeltaNet recurrent scan over `[n, conv_dim]` convolved+SiLU'd `[Q | K | V]`.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_prefill_batch(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    delta_a: &DeviceBuffer,
    delta_b: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    out: &mut DeviceBuffer,
    scale: f32,
    n: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    group_size: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetPrefillF32";
    if group_size == 0 {
        return Err(CudaError::invalid(
            OP,
            "group_size must be greater than zero",
        ));
    }
    let key_dim = n_key_heads
        .checked_mul(head_key_dim)
        .ok_or_else(|| CudaError::invalid(OP, "key_dim overflows"))?;
    let value_dim = n_value_heads
        .checked_mul(head_value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "value_dim overflows"))?;
    let conv_dim = key_dim
        .checked_mul(2)
        .and_then(|v| v.checked_add(value_dim))
        .ok_or_else(|| CudaError::invalid(OP, "conv_dim overflows"))?;
    let state_elems = value_dim
        .checked_mul(head_key_dim)
        .ok_or_else(|| CudaError::invalid(OP, "state shape overflows"))?;
    let conv_elems = n
        .checked_mul(conv_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n * conv_dim overflows"))?;
    let v_elems = n
        .checked_mul(value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n * value_dim overflows"))?;
    let gate_elems = n
        .checked_mul(n_value_heads)
        .ok_or_else(|| CudaError::invalid(OP, "n * n_value_heads overflows"))?;
    require(OP, state, state_elems, "state")?;
    require(OP, conv_out, conv_elems, "conv_out")?;
    require(OP, a_log, n_value_heads, "a_log")?;
    require(OP, dt_bias, n_value_heads, "dt_bias")?;
    require(OP, delta_a, gate_elems, "delta_a")?;
    require(OP, delta_b, gate_elems, "delta_b")?;
    require(OP, out, v_elems, "out")?;
    let n_cuda = dim(OP, "n", n)?;
    let key_dim_cuda = dim(OP, "head_key_dim", head_key_dim)?;
    let value_dim_cuda = dim(OP, "head_value_dim", head_value_dim)?;
    let n_value_cuda = dim(OP, "n_value_heads", n_value_heads)?;
    let n_key_cuda = dim(OP, "n_key_heads", n_key_heads)?;
    let group_cuda = dim(OP, "group_size", group_size)?;
    let state_ptr = state.f32_ptr(OP)?;
    let conv_ptr = conv_out.f32_const(OP)?;
    let a_ptr = a_log.f32_const(OP)?;
    let da_ptr = delta_a.f32_const(OP)?;
    let db_ptr = delta_b.f32_const(OP)?;
    let dt_ptr = dt_bias.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented batched shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetPrefillF32(
                state_ptr,
                conv_ptr,
                a_ptr,
                da_ptr,
                db_ptr,
                dt_ptr,
                out_ptr,
                scale,
                n_cuda,
                key_dim_cuda,
                value_dim_cuda,
                n_value_cuda,
                n_key_cuda,
                group_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched fused MoE router over `n_tokens` rows: `raw` holds
/// `n_tokens * num_experts` f32 logits (overwritten with scores), `idx_out` and
/// `weights_out` hold `n_tokens * k` elements.
#[allow(clippy::too_many_arguments)]
pub fn moe_router_batch(
    cuda: &Cuda,
    raw: &mut DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    k: usize,
    route_scale: f32,
    norm_eps: f32,
    score_mode: i32,
    num_experts: usize,
    n_tokens: usize,
    idx_out: &mut DeviceBuffer,
    weights_out: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMoERouterBatchF32";
    if n_tokens == 0 {
        return Ok(());
    }
    if k == 0 || k > num_experts {
        return Err(CudaError::invalid(
            OP,
            format!("k = {k} must be in [1, {num_experts}]"),
        ));
    }
    if bias_len > num_experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len = {bias_len} exceeds num_experts = {num_experts}"),
        ));
    }
    if !(0..=2).contains(&score_mode) {
        return Err(CudaError::invalid(
            OP,
            format!("score_mode = {score_mode} must be 0 (fast), 1 (exact), or 2 (softmax)"),
        ));
    }
    let raw_need = n_tokens
        .checked_mul(num_experts)
        .ok_or_else(|| CudaError::invalid(OP, "raw length overflows usize"))?;
    let slot_need = n_tokens
        .checked_mul(k)
        .ok_or_else(|| CudaError::invalid(OP, "slot length overflows usize"))?;
    require(OP, raw, raw_need, "raw")?;
    if bias_len > 0 {
        let bias = bias
            .ok_or_else(|| CudaError::invalid(OP, "bias buffer is required when bias_len > 0"))?;
        require(OP, bias, bias_len, "bias")?;
    }
    require_i32(OP, idx_out, slot_need, "idx_out")?;
    require(OP, weights_out, slot_need, "weights_out")?;
    let bias_ptr = match bias {
        Some(buffer) => buffer.f32_const(OP)?,
        None => std::ptr::null(),
    };
    let bias_len_cuda = count(OP, "bias_len", bias_len)?;
    let k_cuda = dim(OP, "k", k)?;
    let num_cuda = dim(OP, "num_experts", num_experts)?;
    let n_tokens_cuda = dim(OP, "n_tokens", n_tokens)?;
    let raw_ptr = raw.f32_ptr(OP)?;
    let idx_ptr = idx_out.i32_ptr(OP)?;
    let weights_ptr = weights_out.f32_ptr(OP)?;
    // SAFETY: raw covers n_tokens * num_experts, bias is absent or covers
    // bias_len, the outputs cover n_tokens * k, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaMoERouterBatchF32(
                raw_ptr,
                bias_ptr,
                bias_len_cuda,
                k_cuda,
                route_scale,
                norm_eps,
                score_mode,
                num_cuda,
                n_tokens_cuda,
                idx_ptr,
                weights_ptr,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fused MoE router: sigmoid, bias, deterministic top-k and normalised weights.
///
/// `raw` holds `num_experts` f32 and is overwritten with `sigmoid(raw)`.
/// `bias` may be absent (`bias_len == 0`). `idx_out` and `weights_out` hold `k`
/// elements. `score_mode` is the block's [`RouterScore`](mantle_engine::RouterScore)
/// as the device kernel reads it: 0 for fast sigmoid, 1 for exact sigmoid, 2 for
/// softmax. The two must agree with the CPU's selection for the block to route the same way.
#[allow(clippy::too_many_arguments)]
pub fn moe_router(
    cuda: &Cuda,
    raw: &mut DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    k: usize,
    route_scale: f32,
    norm_eps: f32,
    score_mode: i32,
    num_experts: usize,
    idx_out: &mut DeviceBuffer,
    weights_out: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    moe_router_batch(
        cuda,
        raw,
        bias,
        bias_len,
        k,
        route_scale,
        norm_eps,
        score_mode,
        num_experts,
        1,
        idx_out,
        weights_out,
    )
}

/// `accum[i] = fma(w, src[i], accum[i])`; `n == 0` is a no-op.
pub fn moe_accumulate(
    cuda: &Cuda,
    accum: &mut DeviceBuffer,
    src: &DeviceBuffer,
    w: f32,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMoEAccumulateF32";
    if n == 0 {
        return Ok(());
    }
    require(OP, accum, n, "accum")?;
    require(OP, src, n, "src")?;
    let n_cuda = dim(OP, "n", n)?;
    let accum_ptr = accum.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: accum and src cover `n` f32 elements and the stream is live.
    check(
        unsafe { ffi::mantleCudaMoEAccumulateF32(accum_ptr, src_ptr, w, n_cuda, cuda.stream) },
        OP,
    )
}

/// Scales each row `r` of `y[n_rows, cols]` in place by
/// `1 / (1 + exp(-logits[r]))` on the stream.
pub fn scale_by_sigmoid_rows(
    cuda: &Cuda,
    y: &mut DeviceBuffer,
    logits: &DeviceBuffer,
    n_rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaScaleBySigmoidRowsF32";
    if n_rows == 0 || cols == 0 {
        return Ok(());
    }
    let total = n_rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "y length overflows usize"))?;
    require(OP, y, total, "y")?;
    require(OP, logits, n_rows, "logits")?;
    let rows_cuda = dim(OP, "n_rows", n_rows)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let y_ptr = y.f32_ptr(OP)?;
    let logits_ptr = logits.f32_const(OP)?;
    // SAFETY: `y` holds at least `n_rows * cols` f32 elements, `logits` holds
    // at least `n_rows`, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaScaleBySigmoidRowsF32(
                y_ptr,
                logits_ptr,
                rows_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Scales `y[0..n]` in place by `1 / (1 + exp(-logit[0]))` on the stream.
pub fn scale_by_sigmoid_scalar(
    cuda: &Cuda,
    y: &mut DeviceBuffer,
    logit: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    scale_by_sigmoid_rows(cuda, y, logit, 1, n)
}

fn launch_causal_short_conv_static(
    cuda: &Cuda,
    dst_ptr: *mut f32,
    src_ptr: *const f32,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    n_tokens: usize,
    channels: usize,
    kernel: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalShortConvStaticF32";
    weight.require_len(channels * kernel, OP)?;
    if kernel > 1 {
        state.require_len((kernel - 1) * channels, OP)?;
    }
    let n_tokens_c = dim(OP, "n_tokens", n_tokens)?;
    let channels_c = dim(OP, "channels", channels)?;
    let kernel_c = dim(OP, "kernel", kernel)?;
    let weight_ptr = weight.f32_const(OP)?;
    let state_ptr = if kernel > 1 {
        state.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: caller validated dst/src; weight and state validated above.
    check(
        unsafe {
            ffi::mantleCudaCausalShortConvStaticF32(
                dst_ptr,
                src_ptr,
                weight_ptr,
                state_ptr,
                n_tokens_c,
                channels_c,
                kernel_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Static causal depthwise short convolution with residual over `n_tokens`,
/// updating `state` (`(kernel - 1) * channels`, oldest first) in-place.
pub fn causal_short_conv_static(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    n_tokens: usize,
    channels: usize,
    kernel: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalShortConvStaticF32";
    let total = n_tokens
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_tokens * channels overflows"))?;
    src.require_len(total, OP)?;
    dst.require_len(total, OP)?;
    launch_causal_short_conv_static(
        cuda,
        dst.f32_ptr(OP)?,
        src.f32_const(OP)?,
        weight,
        state,
        n_tokens,
        channels,
        kernel,
    )
}

/// In-place static causal depthwise short convolution over `n_tokens`.
pub fn causal_short_conv_static_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    n_tokens: usize,
    channels: usize,
    kernel: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalShortConvStaticF32";
    let total = n_tokens
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_tokens * channels overflows"))?;
    data.require_len(total, OP)?;
    let ptr = data.f32_ptr(OP)?;
    launch_causal_short_conv_static(
        cuda,
        ptr,
        ptr as *const f32,
        weight,
        state,
        n_tokens,
        channels,
        kernel,
    )
}

fn launch_causal_short_conv_dynamic(
    cuda: &Cuda,
    dst_ptr: *mut f32,
    src_ptr: *const f32,
    static_weight: &DeviceBuffer,
    dynamic: &DeviceBuffer,
    state: &mut DeviceBuffer,
    n_tokens: usize,
    heads: usize,
    head_dim: usize,
    kernel: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalShortConvDynamicF32";
    let channels = heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "heads * head_dim overflows"))?;
    static_weight.require_len(kernel * channels, OP)?;
    dynamic.require_len(n_tokens * heads * kernel, OP)?;
    if kernel > 1 {
        state.require_len((kernel - 1) * channels, OP)?;
    }
    let n_tokens_c = dim(OP, "n_tokens", n_tokens)?;
    let heads_c = dim(OP, "heads", heads)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let kernel_c = dim(OP, "kernel", kernel)?;
    let static_ptr = static_weight.f32_const(OP)?;
    let dynamic_ptr = dynamic.f32_const(OP)?;
    let state_ptr = if kernel > 1 {
        state.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: caller validated dst/src; weights, dynamic taps, and state validated above.
    check(
        unsafe {
            ffi::mantleCudaCausalShortConvDynamicF32(
                dst_ptr,
                src_ptr,
                static_ptr,
                dynamic_ptr,
                state_ptr,
                n_tokens_c,
                heads_c,
                head_dim_c,
                kernel_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Dynamic causal depthwise short convolution with residual over `n_tokens`,
/// updating `state` (`(kernel - 1) * heads * head_dim`, oldest first) in-place.
pub fn causal_short_conv_dynamic(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    static_weight: &DeviceBuffer,
    dynamic: &DeviceBuffer,
    state: &mut DeviceBuffer,
    n_tokens: usize,
    heads: usize,
    head_dim: usize,
    kernel: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalShortConvDynamicF32";
    let channels = heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "heads * head_dim overflows"))?;
    let total = n_tokens
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_tokens * channels overflows"))?;
    src.require_len(total, OP)?;
    dst.require_len(total, OP)?;
    launch_causal_short_conv_dynamic(
        cuda,
        dst.f32_ptr(OP)?,
        src.f32_const(OP)?,
        static_weight,
        dynamic,
        state,
        n_tokens,
        heads,
        head_dim,
        kernel,
    )
}

/// In-place dynamic causal depthwise short convolution over `n_tokens`.
pub fn causal_short_conv_dynamic_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    static_weight: &DeviceBuffer,
    dynamic: &DeviceBuffer,
    state: &mut DeviceBuffer,
    n_tokens: usize,
    heads: usize,
    head_dim: usize,
    kernel: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalShortConvDynamicF32";
    let channels = heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "heads * head_dim overflows"))?;
    let total = n_tokens
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_tokens * channels overflows"))?;
    data.require_len(total, OP)?;
    let ptr = data.f32_ptr(OP)?;
    launch_causal_short_conv_dynamic(
        cuda,
        ptr,
        ptr as *const f32,
        static_weight,
        dynamic,
        state,
        n_tokens,
        heads,
        head_dim,
        kernel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_testkit::{gpu_lock, max_abs_diff};

    fn synth_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 13)) % 97) as f32 - 48.0;
                x * scale
            })
            .collect()
    }

    fn cpu_l2norm_inplace(v: &mut [f32]) {
        let sq: f32 = v.iter().map(|&x| x * x).sum();
        let inv = 1.0f32 / (sq + 1e-6f32).sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_deltanet_step(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a_log: &[f32],
        delta_a: &[f32],
        delta_b: &[f32],
        dt_bias: &[f32],
        out: &mut [f32],
        scale: f32,
        hkd: usize,
        hvd: usize,
        n_vh: usize,
        group_size: usize,
    ) {
        let kv_size = hkd * hvd;
        for hv in 0..n_vh {
            let hk = if group_size > 1 { hv / group_size } else { hv };
            let state_h = &mut state[hv * kv_size..(hv + 1) * kv_size];
            let q_h = &q[hk * hkd..(hk + 1) * hkd];
            let k_h = &k[hk * hkd..(hk + 1) * hkd];
            let v_h = &v[hv * hvd..(hv + 1) * hvd];
            let out_h = &mut out[hv * hvd..(hv + 1) * hvd];

            let da = delta_a[hv] + dt_bias[hv];
            let sp = if da > 20.0 {
                da
            } else if da < -20.0 {
                da.exp()
            } else {
                da.exp().ln_1p()
            };
            let dec = (-a_log[hv].exp() * sp).exp();
            let bet = 1.0f32 / (1.0f32 + (-delta_b[hv]).exp());

            for v_idx in 0..hvd {
                let mut kv_mem = 0.0f32;
                for (kk, &kv) in k_h.iter().enumerate() {
                    let s = state_h[kk * hvd + v_idx] * dec;
                    state_h[kk * hvd + v_idx] = s;
                    kv_mem += s * kv;
                }
                let delta = (v_h[v_idx] - kv_mem) * bet;
                let mut sum = 0.0f32;
                for (kk, (&kv, &qv)) in k_h.iter().zip(q_h.iter()).enumerate() {
                    let s = state_h[kk * hvd + v_idx] + kv * delta;
                    state_h[kk * hvd + v_idx] = s;
                    sum += s * qv;
                }
                out_h[v_idx] = sum * scale;
            }
        }
    }

    const SHAPES: &[(usize, usize, usize, usize, usize)] = &[
        // (hkd, hvd, n_value_heads, n_key_heads, group_size)
        (16, 32, 2, 2, 1),
        (16, 37, 4, 2, 2),
        (64, 64, 2, 2, 1),
        (64, 53, 4, 2, 2),
        (128, 128, 4, 2, 2),
        (128, 77, 4, 2, 2),
        (128, 19, 2, 1, 2),
        (48, 37, 4, 2, 2),
        (144, 45, 2, 1, 2),
    ];

    #[test]
    fn deltanet_recurrent_and_prefill_match_cpu_across_shapes() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };

        let n_steps = 7usize;
        let bound = 1e-5f32;

        for &(hkd, hvd, n_vh, n_kh, group_size) in SHAPES {
            let scale = 1.0f32 / (hkd as f32).sqrt();
            let key_dim = n_kh * hkd;
            let value_dim = n_vh * hvd;
            let conv_dim = 2 * key_dim + value_dim;
            let state_len = n_vh * hkd * hvd;

            let init_state = synth_vec(state_len, hkd + hvd, 0.015);
            let a_log: Vec<f32> = (0..n_vh).map(|h| -1.5 + 0.4 * (h as f32)).collect();
            let dt_bias: Vec<f32> = (0..n_vh).map(|h| -0.3 + 0.25 * (h as f32)).collect();
            // Exercise all three softplus branches (<-20, [-20, 20], >20) across heads/steps.
            let delta_a: Vec<f32> = (0..n_steps * n_vh)
                .map(|i| match i % 5 {
                    0 => -25.0,
                    1 => 24.0,
                    _ => ((i * 7 % 19) as f32 - 9.0) * 0.2,
                })
                .collect();
            let delta_b = synth_vec(n_steps * n_vh, hkd + 3, 0.04);
            let conv_out = synth_vec(n_steps * conv_dim, hvd + 11, 0.03);

            // CPU reference across all n_steps.
            let mut cpu_state = init_state.clone();
            let mut cpu_out = vec![0.0f32; n_steps * value_dim];
            for t in 0..n_steps {
                let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
                let mut q_t = row[..key_dim].to_vec();
                let mut k_t = row[key_dim..2 * key_dim].to_vec();
                let v_t = &row[2 * key_dim..];
                for hk in 0..n_kh {
                    cpu_l2norm_inplace(&mut q_t[hk * hkd..(hk + 1) * hkd]);
                    cpu_l2norm_inplace(&mut k_t[hk * hkd..(hk + 1) * hkd]);
                }
                cpu_deltanet_step(
                    &mut cpu_state,
                    &q_t,
                    &k_t,
                    v_t,
                    &a_log,
                    &delta_a[t * n_vh..(t + 1) * n_vh],
                    &delta_b[t * n_vh..(t + 1) * n_vh],
                    &dt_bias,
                    &mut cpu_out[t * value_dim..(t + 1) * value_dim],
                    scale,
                    hkd,
                    hvd,
                    n_vh,
                    group_size,
                );
            }

            // 1. Batched prefill kernel on GPU.
            let mut d_state = cuda.alloc_from(&init_state).expect("state");
            let d_conv = cuda.alloc_from(&conv_out).expect("conv_out");
            let d_a_log = cuda.alloc_from(&a_log).expect("a_log");
            let d_da = cuda.alloc_from(&delta_a).expect("delta_a");
            let d_db = cuda.alloc_from(&delta_b).expect("delta_b");
            let d_dt = cuda.alloc_from(&dt_bias).expect("dt_bias");
            let mut d_out = cuda.alloc_f32(n_steps * value_dim).expect("out");

            deltanet_prefill_batch(
                &cuda,
                &mut d_state,
                &d_conv,
                &d_a_log,
                &d_da,
                &d_db,
                &d_dt,
                &mut d_out,
                scale,
                n_steps,
                hkd,
                hvd,
                n_vh,
                n_kh,
                group_size,
            )
            .expect("deltanet_prefill_batch");

            let mut prefill_out = vec![0.0f32; n_steps * value_dim];
            let mut prefill_state = vec![0.0f32; state_len];
            d_out.download(&cuda, &mut prefill_out).expect("dl out");
            d_state
                .download(&cuda, &mut prefill_state)
                .expect("dl state");

            let prefill_out_err = max_abs_diff(&cpu_out, &prefill_out);
            let prefill_state_err = max_abs_diff(&cpu_state, &prefill_state);
            // Wrong-input discrimination: reversing the output steps must exceed 1e-2.
            let mut wrong_out = cpu_out.clone();
            wrong_out.reverse();
            let discrimination = max_abs_diff(&wrong_out, &prefill_out);
            assert!(
                discrimination > 1e-2,
                "shape ({hkd},{hvd},{n_vh},{n_kh},g={group_size}): fixture output too flat ({discrimination:e})"
            );
            assert!(
                prefill_out_err < bound,
                "prefill out mismatch for ({hkd},{hvd},{n_vh},{n_kh},g={group_size}): {prefill_out_err:e} >= {bound:e} (wrong-input {discrimination:e})"
            );
            assert!(
                prefill_state_err < bound,
                "prefill state mismatch for ({hkd},{hvd},{n_vh},{n_kh},g={group_size}): {prefill_state_err:e} >= {bound:e}"
            );

            // 2. Token-by-token decode kernel (`deltanet_l2norm` + `deltanet_recurrent`) on GPU.
            d_state.upload(&cuda, &init_state).expect("reset state");
            let mut d_q = cuda.alloc_f32(key_dim).expect("q");
            let mut d_k = cuda.alloc_f32(key_dim).expect("k");
            let d_v = cuda.alloc_f32(value_dim).expect("v");
            let d_da_step = cuda.alloc_f32(n_vh).expect("da_step");
            let d_db_step = cuda.alloc_f32(n_vh).expect("db_step");
            let mut d_out_step = cuda.alloc_f32(value_dim).expect("out_step");
            let mut step_out = vec![0.0f32; n_steps * value_dim];

            for t in 0..n_steps {
                let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
                d_q.upload(&cuda, &row[..key_dim]).expect("up q");
                d_k.upload(&cuda, &row[key_dim..2 * key_dim]).expect("up k");
                d_v.upload(&cuda, &row[2 * key_dim..]).expect("up v");
                d_da_step
                    .upload(&cuda, &delta_a[t * n_vh..(t + 1) * n_vh])
                    .expect("up da");
                d_db_step
                    .upload(&cuda, &delta_b[t * n_vh..(t + 1) * n_vh])
                    .expect("up db");
                deltanet_l2norm(&cuda, &mut d_q, 1e-6, hkd, n_kh).expect("l2norm q");
                deltanet_l2norm(&cuda, &mut d_k, 1e-6, hkd, n_kh).expect("l2norm k");
                deltanet_recurrent(
                    &cuda,
                    &mut d_state,
                    &d_q,
                    &d_k,
                    &d_v,
                    &d_a_log,
                    &d_da_step,
                    &d_db_step,
                    &d_dt,
                    &mut d_out_step,
                    scale,
                    hkd,
                    hvd,
                    n_vh,
                    n_kh,
                    group_size,
                )
                .expect("deltanet_recurrent");
                d_out_step
                    .download(&cuda, &mut step_out[t * value_dim..(t + 1) * value_dim])
                    .expect("dl step out");
            }

            let mut step_state = vec![0.0f32; state_len];
            d_state
                .download(&cuda, &mut step_state)
                .expect("dl step state");

            let step_out_err = max_abs_diff(&cpu_out, &step_out);
            let step_state_err = max_abs_diff(&cpu_state, &step_state);
            let prefill_vs_step = max_abs_diff(&prefill_out, &step_out);
            assert!(
                step_out_err < bound,
                "decode out mismatch for ({hkd},{hvd},{n_vh},{n_kh},g={group_size}): {step_out_err:e} >= {bound:e}"
            );
            assert!(
                step_state_err < bound,
                "decode state mismatch for ({hkd},{hvd},{n_vh},{n_kh},g={group_size}): {step_state_err:e} >= {bound:e}"
            );
            assert!(
                prefill_vs_step < bound,
                "prefill vs decode mismatch for ({hkd},{hvd},{n_vh},{n_kh},g={group_size}): {prefill_vs_step:e} >= {bound:e}"
            );
        }
    }
}
