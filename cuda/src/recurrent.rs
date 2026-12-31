//! Short-conv, Mamba, DeltaNet and MoE kernels.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::fused::{QuantTarget, quant_target_ptrs};
use crate::{Cuda, CudaError, DeviceBuffer, check, count, dim, require, require_typed};

fn require_i32(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    require_typed(
        operation,
        buffer,
        needed,
        crate::DType::I32,
        name,
        "an i32 buffer",
    )
}

fn require_u64(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    require_typed(
        operation,
        buffer,
        needed,
        crate::DType::U64,
        name,
        "a u64 buffer",
    )
}

/// Asynchronously zeroes every byte of a device `f32` buffer on `cuda`'s stream.
/// Unlike multiplying by `0.0`, `cudaMemsetAsync` clears uninitialized NaN bit
/// patterns cleanly without touching host memory.
pub(crate) fn zero_f32_async(cuda: &Cuda, buffer: &mut DeviceBuffer) -> Result<(), CudaError> {
    const OP: &str = "cudaMemsetAsync";
    let ptr = buffer.f32_ptr(OP)?;
    let bytes = buffer.byte_len();
    // SAFETY: `ptr` covers `bytes` writable device bytes and `cuda.stream` is live.
    check(
        unsafe { ffi::cudaMemsetAsync(ptr.cast(), 0, bytes, cuda.stream) },
        OP,
    )
}

/// Uploads a slice of device pointer addresses into a `DType::U64` table buffer
/// starting at element offset `0`.
pub(crate) fn upload_device_ptrs(
    cuda: &Cuda,
    dst: &DeviceBuffer,
    addrs: &[u64],
) -> Result<(), CudaError> {
    const OP: &str = "upload_device_ptrs";
    if addrs.is_empty() {
        return Ok(());
    }
    require_u64(OP, dst, addrs.len(), "state_ptrs")?;
    let bytes = addrs
        .len()
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| CudaError::invalid(OP, "pointer table byte length overflows"))?;
    // SAFETY: `addrs` holds `addrs.len()` initialized `u64` values (`bytes` bytes).
    let raw = unsafe { std::slice::from_raw_parts(addrs.as_ptr().cast::<u8>(), bytes) };
    dst.upload_bytes_at(cuda, 0, raw)
}

/// ShortConv depthwise convolution for one decode step.
///
/// `proj` is `[b | c | xg]` (three `embd`-element blocks), `conv_w` is
/// `[embd, klen]`, `state` is `[embd, klen-1]` and is updated in place, and
/// `out` is `embd` elements.
/// Single-step depthwise short-conv with optional inline block-32 int8
/// quantization of the output for a following DP4A `out_proj`.
#[allow(clippy::too_many_arguments)]
pub fn shortconv_depthwise_quant(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: Option<&mut DeviceBuffer>,
    quant: Option<QuantTarget<'_>>,
    embd: usize,
    klen: usize,
    exact: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaShortConvDepthwiseQuant";
    if out.is_none() && quant.is_none() {
        return Err(CudaError::invalid(OP, "either out or quant must be set"));
    }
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
    let out_ptr = match out {
        Some(buf) => {
            require(OP, buf, embd, "out")?;
            buf.f32_ptr(OP)?
        }
        None => std::ptr::null_mut(),
    };
    if let Some(ref q) = quant
        && (!embd.is_multiple_of(32) || q.cols != embd)
    {
        return Err(CudaError::invalid(
            OP,
            "quantized shortconv requires embd % 32 == 0 and cols == embd",
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(embd))?;
    let embd_cuda = dim(OP, "embd", embd)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let proj_ptr = proj.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaShortConvDepthwiseQuant(
                proj_ptr,
                weight_ptr,
                state_ptr,
                out_ptr,
                xq_ptr,
                xs_ptr,
                embd_cuda,
                klen_cuda,
                i32::from(exact),
                cuda.stream,
            )
        },
        OP,
    )
}

pub fn shortconv_depthwise(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    embd: usize,
    klen: usize,
) -> Result<(), CudaError> {
    shortconv_depthwise_quant(
        cuda,
        proj,
        conv_w,
        state,
        Some(out),
        None,
        embd,
        klen,
        false,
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
    shortconv_depthwise_quant(cuda, proj, conv_w, state, Some(out), None, embd, klen, true)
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

/// Batched single-step ShortConv depthwise convolution for `n` independent
/// sequences whose per-sequence state buffers are listed in `state_ptrs`.
///
/// # Safety
/// `state_ptrs` must hold `n` valid, distinct, writable device `*mut f32`
/// pointers, each covering at least `embd * (klen - 1)` `f32` elements and
/// remaining live until the stream finishes this launch.
pub(crate) unsafe fn shortconv_depthwise_decode_batch_ptrs(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state_ptrs: &DeviceBuffer,
    out: Option<&mut DeviceBuffer>,
    quant: Option<QuantTarget<'_>>,
    n: usize,
    embd: usize,
    klen: usize,
    exact: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaShortConvDepthwiseDecodeBatch";
    let proj_elems = n
        .checked_mul(embd)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| CudaError::invalid(OP, "n * 3 * embd overflows"))?;
    let weight_elems = embd
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "embd * klen overflows"))?;
    let row_elems = n
        .checked_mul(embd)
        .ok_or_else(|| CudaError::invalid(OP, "n * embd overflows"))?;
    require(OP, proj, proj_elems, "proj")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    require_u64(OP, state_ptrs, n, "state_ptrs")?;
    let out_ptr = if let Some(buf) = out {
        require(OP, buf, row_elems, "out")?;
        buf.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    let has_quant = quant.is_some();
    if has_quant && !embd.is_multiple_of(32) {
        return Err(CudaError::invalid(
            OP,
            format!("fused quantization requires embd ({embd}) to be a multiple of 32"),
        ));
    }
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(row_elems))?;
    if out_ptr.is_null() && !has_quant {
        return Err(CudaError::invalid(
            OP,
            "either out or quant target must be provided",
        ));
    }
    let n_cuda = dim(OP, "n", n)?;
    let embd_cuda = dim(OP, "embd", embd)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let proj_ptr = proj.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let states_ptr = state_ptrs.u64_const(OP)?.cast::<*mut f32>();
    // SAFETY: caller guarantees `state_ptrs` holds `n` valid per-sequence state
    // pointers; all other buffers were validated above and `cuda.stream` is live.
    check(
        unsafe {
            ffi::mantleCudaShortConvDepthwiseDecodeBatch(
                proj_ptr,
                weight_ptr,
                states_ptr,
                out_ptr,
                xq_ptr,
                xs_ptr,
                n_cuda,
                embd_cuda,
                klen_cuda,
                i32::from(exact),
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

/// Applies per-segment MuP multipliers `[z, x, B, C, dt]` to `n_rows` rows of
/// Mamba `in_proj` outputs (`[n_rows, d_in_proj]`) in place.
#[allow(clippy::too_many_arguments)]
pub fn mamba_scale_proj_rows(
    cuda: &Cuda,
    proj: &mut DeviceBuffer,
    n_rows: usize,
    d_in_proj: usize,
    inner: usize,
    groups_dstate: usize,
    scales: [f32; 5],
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaScaleProjRowsF32";
    if scales == [1.0; 5] || n_rows == 0 {
        return Ok(());
    }
    let nr = dim(OP, "n_rows", n_rows)?;
    let dp = dim(OP, "d_in_proj", d_in_proj)?;
    let inn = dim(OP, "inner", inner)?;
    let gd = dim(OP, "groups_dstate", groups_dstate)?;
    let need = n_rows
        .checked_mul(d_in_proj)
        .ok_or_else(|| CudaError::invalid(OP, "proj size overflows"))?;
    if proj.len < need {
        return Err(CudaError::invalid(
            OP,
            format!("proj holds {} elements, need at least {need}", proj.len),
        ));
    }
    let ptr = proj.f32_ptr(OP)?;
    // SAFETY: `proj` holds at least `n_rows * d_in_proj` f32 elements on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMambaScaleProjRowsF32(
                ptr,
                nr,
                dp,
                inn,
                gd,
                scales[0],
                scales[1],
                scales[2],
                scales[3],
                scales[4],
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched Mamba depthwise conv + SiLU + `z` extraction + `dt` softplus/clamp
/// over `n_rows` sequential prefill timesteps of one sequence, updating
/// `conv_state` in place.
#[allow(clippy::too_many_arguments)]
pub fn mamba_conv_silu_dt_prefill(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    conv_bias: Option<&DeviceBuffer>,
    dt_bias: &DeviceBuffer,
    conv_state: &mut DeviceBuffer,
    xbc_out: &mut DeviceBuffer,
    z_out: &mut DeviceBuffer,
    dt_out: &mut DeviceBuffer,
    n_rows: usize,
    d_in_proj: usize,
    inner: usize,
    conv_channels: usize,
    head_count: usize,
    klen: usize,
    t_min: f32,
    t_max: f32,
    t_floor: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaConvSiluDtPrefill";
    let proj_elems = n_rows
        .checked_mul(d_in_proj)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * d_in_proj overflows"))?;
    let weight_elems = conv_channels
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "conv_channels * klen overflows"))?;
    let state_elems = conv_channels
        .checked_mul(klen.saturating_sub(1))
        .ok_or_else(|| CudaError::invalid(OP, "conv_channels * (klen - 1) overflows"))?;
    let xbc_elems = n_rows
        .checked_mul(conv_channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * conv_channels overflows"))?;
    let z_elems = n_rows
        .checked_mul(inner)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * inner overflows"))?;
    let dt_elems = n_rows
        .checked_mul(head_count)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * head_count overflows"))?;
    require(OP, proj, proj_elems, "proj")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    if let Some(b) = conv_bias {
        require(OP, b, conv_channels, "conv_bias")?;
    }
    require(OP, dt_bias, head_count, "dt_bias")?;
    require(OP, conv_state, state_elems, "conv_state")?;
    require(OP, xbc_out, xbc_elems, "xbc_out")?;
    require(OP, z_out, z_elems, "z_out")?;
    require(OP, dt_out, dt_elems, "dt_out")?;
    let proj_ptr = proj.f32_const(OP)?;
    let conv_w_ptr = conv_w.f32_const(OP)?;
    let conv_bias_ptr = match conv_bias {
        Some(b) => b.f32_const(OP)?,
        None => std::ptr::null(),
    };
    let dt_bias_ptr = dt_bias.f32_const(OP)?;
    let state_ptr = conv_state.f32_ptr(OP)?;
    let xbc_ptr = xbc_out.f32_ptr(OP)?;
    let z_ptr = z_out.f32_ptr(OP)?;
    let dt_ptr = dt_out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaMambaConvSiluDtPrefill(
                proj_ptr,
                conv_w_ptr,
                conv_bias_ptr,
                dt_bias_ptr,
                state_ptr,
                xbc_ptr,
                z_ptr,
                dt_ptr,
                dim(OP, "n_rows", n_rows)?,
                dim(OP, "d_in_proj", d_in_proj)?,
                dim(OP, "inner", inner)?,
                dim(OP, "conv_channels", conv_channels)?,
                dim(OP, "head_count", head_count)?,
                dim(OP, "klen", klen)?,
                i32::from(conv_bias.is_some()),
                t_min,
                t_max,
                t_floor,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched Mamba selective-SSM scan over `n_rows` sequential prefill timesteps
/// of one sequence, updating `state` in place.
#[allow(clippy::too_many_arguments)]
pub fn mamba_ssm_scan_prefill(
    cuda: &Cuda,
    xbc: &DeviceBuffer,
    dt: &DeviceBuffer,
    a_log: &DeviceBuffer,
    d_vec: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    n_rows: usize,
    head_count: usize,
    head_dim: usize,
    d_state: usize,
    group_size: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaSSMScanPrefill";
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
    let inner = head_count
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "head_count * head_dim overflows"))?;
    let groups = head_count / group_size;
    let conv_channels = inner
        .checked_add(
            groups
                .checked_mul(d_state)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| CudaError::invalid(OP, "2 * groups * d_state overflows"))?,
        )
        .ok_or_else(|| CudaError::invalid(OP, "conv_channels overflows"))?;
    let state_elems = inner
        .checked_mul(d_state)
        .ok_or_else(|| CudaError::invalid(OP, "state shape overflows"))?;
    require(
        OP,
        xbc,
        n_rows
            .checked_mul(conv_channels)
            .ok_or_else(|| CudaError::invalid(OP, "n_rows * conv_channels overflows"))?,
        "xbc",
    )?;
    require(
        OP,
        dt,
        n_rows
            .checked_mul(head_count)
            .ok_or_else(|| CudaError::invalid(OP, "n_rows * head_count overflows"))?,
        "dt",
    )?;
    require(OP, a_log, head_count, "a_log")?;
    require(OP, d_vec, head_count, "d_vec")?;
    require(OP, state, state_elems, "state")?;
    require(
        OP,
        out,
        n_rows
            .checked_mul(inner)
            .ok_or_else(|| CudaError::invalid(OP, "n_rows * inner overflows"))?,
        "out",
    )?;
    let xbc_ptr = xbc.f32_const(OP)?;
    let dt_ptr = dt.f32_const(OP)?;
    let a_ptr = a_log.f32_const(OP)?;
    let d_ptr = d_vec.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaMambaSSMScanPrefill(
                xbc_ptr,
                dt_ptr,
                a_ptr,
                d_ptr,
                state_ptr,
                out_ptr,
                dim(OP, "n_rows", n_rows)?,
                dim(OP, "head_count", head_count)?,
                dim(OP, "head_dim", head_dim)?,
                dim(OP, "d_state", d_state)?,
                dim(OP, "group_size", group_size)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched Mamba depthwise conv + SiLU + `z` extraction + `dt` softplus/clamp
/// across `n_seqs` independent sequences for continuous batching.
///
/// # Safety
/// Every entry `conv_state_ptrs[0..n_seqs]` must be a live, non-aliasing device
/// pointer to at least `conv_channels * (klen - 1)` f32 values.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mamba_conv_silu_dt_decode_batch_ptrs(
    cuda: &Cuda,
    proj: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    conv_bias: Option<&DeviceBuffer>,
    dt_bias: &DeviceBuffer,
    conv_state_ptrs: &DeviceBuffer,
    xbc_out: &mut DeviceBuffer,
    z_out: &mut DeviceBuffer,
    dt_out: &mut DeviceBuffer,
    n_seqs: usize,
    d_in_proj: usize,
    inner: usize,
    conv_channels: usize,
    head_count: usize,
    klen: usize,
    t_min: f32,
    t_max: f32,
    t_floor: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaConvSiluDtDecodeBatch";
    require(
        OP,
        proj,
        n_seqs
            .checked_mul(d_in_proj)
            .ok_or_else(|| CudaError::invalid(OP, "n_seqs * d_in_proj overflows"))?,
        "proj",
    )?;
    require(
        OP,
        conv_w,
        conv_channels
            .checked_mul(klen)
            .ok_or_else(|| CudaError::invalid(OP, "conv_channels * klen overflows"))?,
        "conv_w",
    )?;
    if let Some(b) = conv_bias {
        require(OP, b, conv_channels, "conv_bias")?;
    }
    require(OP, dt_bias, head_count, "dt_bias")?;
    require_u64(OP, conv_state_ptrs, n_seqs, "conv_state_ptrs")?;
    require(
        OP,
        xbc_out,
        n_seqs
            .checked_mul(conv_channels)
            .ok_or_else(|| CudaError::invalid(OP, "n_seqs * conv_channels overflows"))?,
        "xbc_out",
    )?;
    require(
        OP,
        z_out,
        n_seqs
            .checked_mul(inner)
            .ok_or_else(|| CudaError::invalid(OP, "n_seqs * inner overflows"))?,
        "z_out",
    )?;
    require(
        OP,
        dt_out,
        n_seqs
            .checked_mul(head_count)
            .ok_or_else(|| CudaError::invalid(OP, "n_seqs * head_count overflows"))?,
        "dt_out",
    )?;
    let proj_ptr = proj.f32_const(OP)?;
    let conv_w_ptr = conv_w.f32_const(OP)?;
    let conv_bias_ptr = match conv_bias {
        Some(b) => b.f32_const(OP)?,
        None => std::ptr::null(),
    };
    let dt_bias_ptr = dt_bias.f32_const(OP)?;
    let ptrs_ptr = conv_state_ptrs.u64_const(OP)?;
    let xbc_ptr = xbc_out.f32_ptr(OP)?;
    let z_ptr = z_out.f32_ptr(OP)?;
    let dt_ptr = dt_out.f32_ptr(OP)?;
    // SAFETY: caller guarantees `conv_state_ptrs` entries are live and distinct;
    // all other buffers were validated above.
    check(
        unsafe {
            ffi::mantleCudaMambaConvSiluDtDecodeBatch(
                proj_ptr,
                conv_w_ptr,
                conv_bias_ptr,
                dt_bias_ptr,
                ptrs_ptr,
                xbc_ptr,
                z_ptr,
                dt_ptr,
                dim(OP, "n_seqs", n_seqs)?,
                dim(OP, "d_in_proj", d_in_proj)?,
                dim(OP, "inner", inner)?,
                dim(OP, "conv_channels", conv_channels)?,
                dim(OP, "head_count", head_count)?,
                dim(OP, "klen", klen)?,
                i32::from(conv_bias.is_some()),
                t_min,
                t_max,
                t_floor,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched Mamba selective-SSM scan across `n_seqs` independent sequences for
/// continuous batching.
///
/// # Safety
/// Every entry `state_ptrs[0..n_seqs]` must be a live, non-aliasing device
/// pointer to at least `head_count * head_dim * d_state` f32 values.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mamba_ssm_scan_decode_batch_ptrs(
    cuda: &Cuda,
    xbc: &DeviceBuffer,
    dt: &DeviceBuffer,
    a_log: &DeviceBuffer,
    d_vec: &DeviceBuffer,
    state_ptrs: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n_seqs: usize,
    head_count: usize,
    head_dim: usize,
    d_state: usize,
    group_size: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMambaSSMScanDecodeBatch";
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
    let inner = head_count
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "head_count * head_dim overflows"))?;
    let groups = head_count / group_size;
    let conv_channels = inner
        .checked_add(
            groups
                .checked_mul(d_state)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| CudaError::invalid(OP, "2 * groups * d_state overflows"))?,
        )
        .ok_or_else(|| CudaError::invalid(OP, "conv_channels overflows"))?;
    require(
        OP,
        xbc,
        n_seqs
            .checked_mul(conv_channels)
            .ok_or_else(|| CudaError::invalid(OP, "n_seqs * conv_channels overflows"))?,
        "xbc",
    )?;
    require(
        OP,
        dt,
        n_seqs
            .checked_mul(head_count)
            .ok_or_else(|| CudaError::invalid(OP, "n_seqs * head_count overflows"))?,
        "dt",
    )?;
    require(OP, a_log, head_count, "a_log")?;
    require(OP, d_vec, head_count, "d_vec")?;
    require_u64(OP, state_ptrs, n_seqs, "state_ptrs")?;
    require(
        OP,
        out,
        n_seqs
            .checked_mul(inner)
            .ok_or_else(|| CudaError::invalid(OP, "n_seqs * inner overflows"))?,
        "out",
    )?;
    let xbc_ptr = xbc.f32_const(OP)?;
    let dt_ptr = dt.f32_const(OP)?;
    let a_ptr = a_log.f32_const(OP)?;
    let d_ptr = d_vec.f32_const(OP)?;
    let ptrs_ptr = state_ptrs.u64_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: caller guarantees `state_ptrs` entries are live and distinct;
    // all other buffers were validated above.
    check(
        unsafe {
            ffi::mantleCudaMambaSSMScanDecodeBatch(
                xbc_ptr,
                dt_ptr,
                a_ptr,
                d_ptr,
                ptrs_ptr,
                out_ptr,
                dim(OP, "n_seqs", n_seqs)?,
                dim(OP, "head_count", head_count)?,
                dim(OP, "head_dim", head_dim)?,
                dim(OP, "d_state", d_state)?,
                dim(OP, "group_size", group_size)?,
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
    deltanet_conv_silu_batch_impl(cuda, input, conv_w, state, out, None, n, channels, klen)
}

/// Same as [`deltanet_conv_silu_batch`] while writing each step's post-update
/// conv window to `state_snaps` (`[n, klen - 1, channels]` f32).
#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv_silu_batch_snaps(
    cuda: &Cuda,
    input: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    state_snaps: &mut DeviceBuffer,
    n: usize,
    channels: usize,
    klen: usize,
) -> Result<(), CudaError> {
    deltanet_conv_silu_batch_impl(
        cuda,
        input,
        conv_w,
        state,
        out,
        Some(state_snaps),
        n,
        channels,
        klen,
    )
}

#[allow(clippy::too_many_arguments)]
fn deltanet_conv_silu_batch_impl(
    cuda: &Cuda,
    input: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    state_snaps: Option<&mut DeviceBuffer>,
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
    if let Some(snaps) = state_snaps {
        let snap_elems = n
            .checked_mul(state_elems)
            .ok_or_else(|| CudaError::invalid(OP, "n * state_elems overflows"))?;
        if snap_elems > 0 {
            require(OP, snaps, snap_elems, "state_snaps")?;
        }
        let snaps_ptr = snaps.f32_ptr(OP)?;
        // SAFETY: all buffers cover their checked shapes on a live stream.
        check(
            unsafe {
                ffi::mantleCudaDeltaNetConvSiLUBatchSnapsF32(
                    input_ptr,
                    weight_ptr,
                    state_ptr,
                    out_ptr,
                    snaps_ptr,
                    n_cuda,
                    channels_cuda,
                    klen_cuda,
                    cuda.stream,
                )
            },
            "mantleCudaDeltaNetConvSiLUBatchSnapsF32",
        )
    } else {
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
    deltanet_prefill_batch_impl(
        cuda,
        state,
        conv_out,
        a_log,
        delta_a,
        delta_b,
        dt_bias,
        out,
        None,
        scale,
        n,
        head_key_dim,
        head_value_dim,
        n_value_heads,
        n_key_heads,
        group_size,
    )
}

/// Same as [`deltanet_prefill_batch`] while saving each step's post-update
/// recurrent state to `state_snaps` (`[n, n_value_heads, head_key_dim, head_value_dim]` f32).
#[allow(clippy::too_many_arguments)]
pub fn deltanet_prefill_batch_snaps(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    delta_a: &DeviceBuffer,
    delta_b: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    out: &mut DeviceBuffer,
    state_snaps: &mut DeviceBuffer,
    scale: f32,
    n: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    group_size: usize,
) -> Result<(), CudaError> {
    deltanet_prefill_batch_impl(
        cuda,
        state,
        conv_out,
        a_log,
        delta_a,
        delta_b,
        dt_bias,
        out,
        Some(state_snaps),
        scale,
        n,
        head_key_dim,
        head_value_dim,
        n_value_heads,
        n_key_heads,
        group_size,
    )
}

#[allow(clippy::too_many_arguments)]
fn deltanet_prefill_batch_impl(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    delta_a: &DeviceBuffer,
    delta_b: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    out: &mut DeviceBuffer,
    state_snaps: Option<&mut DeviceBuffer>,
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
    if let Some(snaps) = state_snaps {
        let snap_elems = n
            .checked_mul(state_elems)
            .ok_or_else(|| CudaError::invalid(OP, "n * state_elems overflows"))?;
        require(OP, snaps, snap_elems, "state_snaps")?;
        let snaps_ptr = snaps.f32_ptr(OP)?;
        // SAFETY: all buffers cover their documented batched shapes and the stream is live.
        check(
            unsafe {
                ffi::mantleCudaDeltaNetPrefillSnapsF32(
                    state_ptr,
                    conv_ptr,
                    a_ptr,
                    da_ptr,
                    db_ptr,
                    dt_ptr,
                    out_ptr,
                    snaps_ptr,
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
            "mantleCudaDeltaNetPrefillSnapsF32",
        )
    } else {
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
}

/// Tensor-core chunked WY DeltaNet prefill for `head_key_dim == 128` and
/// `head_value_dim == 128`. Reuses caller scratch `work_qkv` (`n * conv_dim`
/// `f32` slots) and `work_meta` (`ceil(n / 16) * n_value_heads * 576` `f32` slots).
#[allow(clippy::too_many_arguments)]
pub fn deltanet_prefill_chunked(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    delta_a: &DeviceBuffer,
    delta_b: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    work_qkv: &mut DeviceBuffer,
    work_meta: &mut DeviceBuffer,
    out: &mut DeviceBuffer,
    scale: f32,
    n: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    group_size: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetPrefillChunked128F32";
    const PIECE: usize = 16;
    const META_STRIDE_F32: usize = 576;
    if head_key_dim != 128 || head_value_dim != 128 {
        return Err(CudaError::invalid(
            OP,
            format!("specialized for 128x128 heads, got {head_key_dim}x{head_value_dim}"),
        ));
    }
    if n == 0 || group_size == 0 || n_value_heads == 0 || n_key_heads == 0 {
        return Err(CudaError::invalid(
            OP,
            "n, head counts and group_size must be greater than zero",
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
    let n_pieces = n.div_ceil(PIECE);
    let meta_elems = n_pieces
        .checked_mul(n_value_heads)
        .and_then(|v| v.checked_mul(META_STRIDE_F32))
        .ok_or_else(|| CudaError::invalid(OP, "work_meta overflows"))?;
    require(OP, state, state_elems, "state")?;
    require(OP, conv_out, conv_elems, "conv_out")?;
    require(OP, a_log, n_value_heads, "a_log")?;
    require(OP, dt_bias, n_value_heads, "dt_bias")?;
    require(OP, delta_a, gate_elems, "delta_a")?;
    require(OP, delta_b, gate_elems, "delta_b")?;
    require(OP, work_qkv, conv_elems, "work_qkv")?;
    require(OP, work_meta, meta_elems, "work_meta")?;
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
    let wqkv_ptr = work_qkv.f32_ptr(OP)?;
    let wmeta_ptr = work_meta.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: all buffers cover their documented batched shapes on a live stream.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetPrefillChunked128F32(
                state_ptr,
                conv_ptr,
                a_ptr,
                da_ptr,
                db_ptr,
                dt_ptr,
                wqkv_ptr,
                wmeta_ptr,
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

/// Fused single-step (`n = 1`) DeltaNet recurrence + per-head RMSNorm-gated +
/// optional int8 block quantization for `head_key_dim == 128` and
/// `head_value_dim == 128`.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_step_gated_quant(
    cuda: &Cuda,
    state: &mut DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    delta_a: &DeviceBuffer,
    delta_b: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    z: &DeviceBuffer,
    norm_weight: &DeviceBuffer,
    out_f32: Option<&mut DeviceBuffer>,
    quant: Option<QuantTarget<'_>>,
    scale: f32,
    eps: f32,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    group_size: usize,
    norm_before_gate: bool,
    sigmoid_gate: bool,
    rht64: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetStepGatedQuantF32";
    if head_key_dim != 128 || head_value_dim != 128 {
        return Err(CudaError::invalid(
            OP,
            format!("specialized for 128x128 heads, got {head_key_dim}x{head_value_dim}"),
        ));
    }
    if group_size == 0 || n_value_heads == 0 || n_key_heads == 0 {
        return Err(CudaError::invalid(
            OP,
            "head counts and group_size must be greater than zero",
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
    require(OP, state, state_elems, "state")?;
    require(OP, conv_out, conv_dim, "conv_out")?;
    require(OP, a_log, n_value_heads, "a_log")?;
    require(OP, dt_bias, n_value_heads, "dt_bias")?;
    require(OP, delta_a, n_value_heads, "delta_a")?;
    require(OP, delta_b, n_value_heads, "delta_b")?;
    require(OP, z, value_dim, "z")?;
    require(OP, norm_weight, head_value_dim, "norm_weight")?;
    let out_ptr = if let Some(buf) = out_f32 {
        require(OP, buf, value_dim, "out_f32")?;
        buf.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    let has_quant = quant.is_some();
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(value_dim))?;
    if out_ptr.is_null() && !has_quant {
        return Err(CudaError::invalid(
            OP,
            "either out_f32 or quant target must be provided",
        ));
    }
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
    let z_ptr = z.f32_const(OP)?;
    let nw_ptr = norm_weight.f32_const(OP)?;
    // SAFETY: all buffers cover their documented shapes and any non-null output
    // / quant pointers cover `value_dim` elements on a live stream.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetStepGatedQuantF32(
                state_ptr,
                conv_ptr,
                a_ptr,
                da_ptr,
                db_ptr,
                dt_ptr,
                z_ptr,
                nw_ptr,
                out_ptr,
                xq_ptr,
                xs_ptr,
                scale,
                eps,
                key_dim_cuda,
                value_dim_cuda,
                n_value_cuda,
                n_key_cuda,
                group_cuda,
                i32::from(norm_before_gate),
                i32::from(sigmoid_gate),
                i32::from(rht64),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched single-step causal 1D depthwise convolution + SiLU for `n`
/// independent sequences whose per-sequence conv states are listed in `state_ptrs`.
///
/// # Safety
/// `state_ptrs` must hold `n` valid, distinct, writable device `*mut f32`
/// pointers, each covering at least `max(1, channels * (klen - 1))` elements
/// and remaining live until the stream finishes this launch.
pub(crate) unsafe fn deltanet_conv_silu_decode_batch_ptrs(
    cuda: &Cuda,
    input: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    state_ptrs: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n: usize,
    channels: usize,
    klen: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetConvSiLUDecodeBatchF32";
    let io_elems = n
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n * channels overflows"))?;
    let weight_elems = channels
        .checked_mul(klen)
        .ok_or_else(|| CudaError::invalid(OP, "channels * klen overflows"))?;
    require(OP, input, io_elems, "input")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    require_u64(OP, state_ptrs, n, "state_ptrs")?;
    require(OP, out, io_elems, "out")?;
    let n_cuda = dim(OP, "n", n)?;
    let channels_cuda = dim(OP, "channels", channels)?;
    let klen_cuda = dim(OP, "klen", klen)?;
    let input_ptr = input.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let states_ptr = state_ptrs.u64_const(OP)?.cast::<*mut f32>();
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: caller guarantees `state_ptrs` holds `n` valid per-sequence conv
    // state pointers; all other buffers were validated above and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetConvSiLUDecodeBatchF32(
                input_ptr,
                weight_ptr,
                states_ptr,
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

/// Batched single-step DeltaNet recurrence across `n` independent sequences for
/// arbitrary `(head_key_dim, head_value_dim)`.
///
/// # Safety
/// `state_ptrs` must hold `n` valid, distinct, writable device `*mut f32`
/// pointers, each covering `n_value_heads * head_key_dim * head_value_dim`
/// elements and remaining live until the stream finishes this launch.
pub(crate) unsafe fn deltanet_decode_batch_ptrs(
    cuda: &Cuda,
    state_ptrs: &DeviceBuffer,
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
    const OP: &str = "mantleCudaDeltaNetDecodeBatchF32";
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
    let conv_elems = n
        .checked_mul(conv_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n * conv_dim overflows"))?;
    let v_elems = n
        .checked_mul(value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n * value_dim overflows"))?;
    let gate_elems = n
        .checked_mul(n_value_heads)
        .ok_or_else(|| CudaError::invalid(OP, "n * n_value_heads overflows"))?;
    require_u64(OP, state_ptrs, n, "state_ptrs")?;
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
    let states_ptr = state_ptrs.u64_const(OP)?.cast::<*mut f32>();
    let conv_ptr = conv_out.f32_const(OP)?;
    let a_ptr = a_log.f32_const(OP)?;
    let da_ptr = delta_a.f32_const(OP)?;
    let db_ptr = delta_b.f32_const(OP)?;
    let dt_ptr = dt_bias.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: caller guarantees `state_ptrs` holds `n` valid per-sequence state
    // pointers; all other buffers were validated above and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetDecodeBatchF32(
                states_ptr,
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

/// Fused batched single-step DeltaNet recurrence + per-head RMSNorm-gated +
/// optional int8 block quantization across `n` independent sequences for
/// `head_key_dim == 128` and `head_value_dim == 128`.
///
/// # Safety
/// `state_ptrs` must hold `n` valid, distinct, writable device `*mut f32`
/// pointers, each covering `n_value_heads * 128 * 128` elements and remaining
/// live until the stream finishes this launch.
pub(crate) unsafe fn deltanet_step_gated_quant_batch_ptrs(
    cuda: &Cuda,
    state_ptrs: &DeviceBuffer,
    conv_out: &DeviceBuffer,
    a_log: &DeviceBuffer,
    delta_a: &DeviceBuffer,
    delta_b: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    z: &DeviceBuffer,
    norm_weight: &DeviceBuffer,
    out_f32: Option<&mut DeviceBuffer>,
    quant: Option<QuantTarget<'_>>,
    scale: f32,
    eps: f32,
    n: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
    group_size: usize,
    norm_before_gate: bool,
    sigmoid_gate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDeltaNetStepGatedQuantBatchF32";
    if head_key_dim != 128 || head_value_dim != 128 {
        return Err(CudaError::invalid(
            OP,
            format!("specialized for 128x128 heads, got {head_key_dim}x{head_value_dim}"),
        ));
    }
    if n == 0 || group_size == 0 || n_value_heads == 0 || n_key_heads == 0 {
        return Err(CudaError::invalid(
            OP,
            "n, head counts and group_size must be greater than zero",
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
    let conv_elems = n
        .checked_mul(conv_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n * conv_dim overflows"))?;
    let v_elems = n
        .checked_mul(value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n * value_dim overflows"))?;
    let gate_elems = n
        .checked_mul(n_value_heads)
        .ok_or_else(|| CudaError::invalid(OP, "n * n_value_heads overflows"))?;
    require_u64(OP, state_ptrs, n, "state_ptrs")?;
    require(OP, conv_out, conv_elems, "conv_out")?;
    require(OP, a_log, n_value_heads, "a_log")?;
    require(OP, dt_bias, n_value_heads, "dt_bias")?;
    require(OP, delta_a, gate_elems, "delta_a")?;
    require(OP, delta_b, gate_elems, "delta_b")?;
    require(OP, z, v_elems, "z")?;
    require(OP, norm_weight, head_value_dim, "norm_weight")?;
    let out_ptr = if let Some(buf) = out_f32 {
        require(OP, buf, v_elems, "out_f32")?;
        buf.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    let has_quant = quant.is_some();
    let (xq_ptr, xs_ptr, _) = quant_target_ptrs(OP, quant, Some(v_elems))?;
    if out_ptr.is_null() && !has_quant {
        return Err(CudaError::invalid(
            OP,
            "either out_f32 or quant target must be provided",
        ));
    }
    let n_cuda = dim(OP, "n", n)?;
    let key_dim_cuda = dim(OP, "head_key_dim", head_key_dim)?;
    let value_dim_cuda = dim(OP, "head_value_dim", head_value_dim)?;
    let n_value_cuda = dim(OP, "n_value_heads", n_value_heads)?;
    let n_key_cuda = dim(OP, "n_key_heads", n_key_heads)?;
    let group_cuda = dim(OP, "group_size", group_size)?;
    let states_ptr = state_ptrs.u64_const(OP)?.cast::<*mut f32>();
    let conv_ptr = conv_out.f32_const(OP)?;
    let a_ptr = a_log.f32_const(OP)?;
    let da_ptr = delta_a.f32_const(OP)?;
    let db_ptr = delta_b.f32_const(OP)?;
    let dt_ptr = dt_bias.f32_const(OP)?;
    let z_ptr = z.f32_const(OP)?;
    let nw_ptr = norm_weight.f32_const(OP)?;
    // SAFETY: caller guarantees `state_ptrs` holds `n` valid per-sequence state
    // pointers; all other buffers were validated above and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDeltaNetStepGatedQuantBatchF32(
                states_ptr,
                conv_ptr,
                a_ptr,
                da_ptr,
                db_ptr,
                dt_ptr,
                z_ptr,
                nw_ptr,
                out_ptr,
                xq_ptr,
                xs_ptr,
                scale,
                eps,
                n_cuda,
                key_dim_cuda,
                value_dim_cuda,
                n_value_cuda,
                n_key_cuda,
                group_cuda,
                i32::from(norm_before_gate),
                i32::from(sigmoid_gate),
                0,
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

/// Fused post-sublayer static causal depthwise short convolution + residual add
/// (or boundary copy when saving block-residual inputs).
///
/// When `boundary_dst` is `None`: writes `dst = residual_base + conv(src)`.
/// When `boundary_dst` is `Some((buf, offset))`: copies `residual_base[0..channels]`
/// into `buf[offset..]` and writes `dst = conv(src)`.
#[allow(clippy::too_many_arguments)]
pub fn causal_short_conv_static_residual(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    weight: &DeviceBuffer,
    state: &mut DeviceBuffer,
    residual_base: &DeviceBuffer,
    boundary_dst: Option<(&mut DeviceBuffer, usize)>,
    n_tokens: usize,
    channels: usize,
    kernel: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaCausalShortConvStaticResidualF32";
    let total = n_tokens
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n_tokens * channels overflows"))?;
    src.require_len(total, OP)?;
    dst.require_len(total, OP)?;
    residual_base.require_len(total, OP)?;
    weight.require_len(channels * kernel, OP)?;
    if kernel > 1 {
        state.require_len((kernel - 1) * channels, OP)?;
    }
    let boundary_ptr = match boundary_dst {
        Some((buf, offset)) => {
            let need = offset
                .checked_add(channels)
                .ok_or_else(|| CudaError::invalid(OP, "boundary offset overflows"))?;
            buf.require_len(need, OP)?;
            // SAFETY: `offset + channels <= buf.len()` validated above.
            unsafe { buf.f32_ptr(OP)?.add(offset) }
        }
        None => std::ptr::null_mut(),
    };
    let n_tokens_c = dim(OP, "n_tokens", n_tokens)?;
    let channels_c = dim(OP, "channels", channels)?;
    let kernel_c = dim(OP, "kernel", kernel)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    let state_ptr = if kernel > 1 {
        state.f32_ptr(OP)?
    } else {
        std::ptr::null_mut()
    };
    let base_ptr = residual_base.f32_const(OP)?;
    // SAFETY: all buffer spans and optional boundary slice are validated above.
    check(
        unsafe {
            ffi::mantleCudaCausalShortConvStaticResidualF32(
                dst_ptr,
                src_ptr,
                weight_ptr,
                state_ptr,
                base_ptr,
                boundary_ptr,
                n_tokens_c,
                channels_c,
                kernel_c,
                cuda.stream,
            )
        },
        OP,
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

            // 3. Single-step fused conv_out path (`deltanet_prefill_batch(..., n=1)`) across all shapes,
            //    exercising the `<128, 4, 8>` decode column slice when `hkd == 128 && hvd % 8 == 0`.
            d_state.upload(&cuda, &init_state).expect("reset state n=1");
            let mut single_out = vec![0.0f32; n_steps * value_dim];
            let d_row = cuda.alloc_f32(conv_dim).expect("conv row");
            for t in 0..n_steps {
                let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
                d_row.upload(&cuda, row).expect("up row");
                d_da_step
                    .upload(&cuda, &delta_a[t * n_vh..(t + 1) * n_vh])
                    .expect("up da n=1");
                d_db_step
                    .upload(&cuda, &delta_b[t * n_vh..(t + 1) * n_vh])
                    .expect("up db n=1");
                deltanet_prefill_batch(
                    &cuda,
                    &mut d_state,
                    &d_row,
                    &d_a_log,
                    &d_da_step,
                    &d_db_step,
                    &d_dt,
                    &mut d_out_step,
                    scale,
                    1,
                    hkd,
                    hvd,
                    n_vh,
                    n_kh,
                    group_size,
                )
                .expect("deltanet_prefill_batch n=1");
                d_out_step
                    .download(&cuda, &mut single_out[t * value_dim..(t + 1) * value_dim])
                    .expect("dl single out");
            }
            let mut single_state = vec![0.0f32; state_len];
            d_state
                .download(&cuda, &mut single_state)
                .expect("dl single state");
            assert!(
                max_abs_diff(&cpu_out, &single_out) < bound,
                "single-step fused decode out mismatch for ({hkd},{hvd},{n_vh},{n_kh},g={group_size})"
            );
            assert!(
                max_abs_diff(&cpu_state, &single_state) < bound,
                "single-step fused decode state mismatch for ({hkd},{hvd},{n_vh},{n_kh},g={group_size})"
            );
        }
    }

    #[test]
    fn deltanet_prefill_small_batch_snaps_match_step_by_step() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };

        let (hkd, hvd, n_vh, n_kh, group_size) = (128usize, 128usize, 4usize, 2usize, 2usize);
        let scale = 1.0f32 / (hkd as f32).sqrt();
        let key_dim = n_kh * hkd;
        let value_dim = n_vh * hvd;
        let conv_dim = 2 * key_dim + value_dim;
        let state_len = n_vh * hkd * hvd;

        for n_steps in [6usize, 16usize] {
            let init_state = synth_vec(state_len, 19 + n_steps, 0.015);
            let a_log: Vec<f32> = (0..n_vh).map(|h| -1.4 + 0.35 * (h as f32)).collect();
            let dt_bias: Vec<f32> = (0..n_vh).map(|h| -0.25 + 0.2 * (h as f32)).collect();
            let delta_a = synth_vec(n_steps * n_vh, 3 + n_steps, 0.25);
            let delta_b = synth_vec(n_steps * n_vh, 7 + n_steps, 0.2);
            let conv_out = synth_vec(n_steps * conv_dim, 13 + n_steps, 0.03);

            let d_conv = cuda.alloc_from(&conv_out).expect("conv_out");
            let d_a_log = cuda.alloc_from(&a_log).expect("a_log");
            let d_da = cuda.alloc_from(&delta_a).expect("delta_a");
            let d_db = cuda.alloc_from(&delta_b).expect("delta_b");
            let d_dt = cuda.alloc_from(&dt_bias).expect("dt_bias");

            let mut d_state = cuda.alloc_from(&init_state).expect("state");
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

            let mut d_snap_state = cuda.alloc_from(&init_state).expect("snap_state");
            let mut d_snap_out = cuda.alloc_f32(n_steps * value_dim).expect("snap_out");
            let mut d_snaps = cuda.alloc_f32(n_steps * state_len).expect("snaps");
            deltanet_prefill_batch_snaps(
                &cuda,
                &mut d_snap_state,
                &d_conv,
                &d_a_log,
                &d_da,
                &d_db,
                &d_dt,
                &mut d_snap_out,
                &mut d_snaps,
                scale,
                n_steps,
                hkd,
                hvd,
                n_vh,
                n_kh,
                group_size,
            )
            .expect("deltanet_prefill_batch_snaps");

            let mut out = vec![0.0f32; n_steps * value_dim];
            let mut snap_out = vec![0.0f32; n_steps * value_dim];
            let mut state = vec![0.0f32; state_len];
            let mut snap_state = vec![0.0f32; state_len];
            let mut snaps = vec![0.0f32; n_steps * state_len];
            d_out.download(&cuda, &mut out).expect("dl out");
            d_snap_out
                .download(&cuda, &mut snap_out)
                .expect("dl snap_out");
            d_state.download(&cuda, &mut state).expect("dl state");
            d_snap_state
                .download(&cuda, &mut snap_state)
                .expect("dl snap_state");
            d_snaps.download(&cuda, &mut snaps).expect("dl snaps");

            assert_eq!(
                out, snap_out,
                "n={n_steps} snaps output must be bit-identical"
            );
            assert_eq!(
                state, snap_state,
                "n={n_steps} snaps final state must be bit-identical"
            );
            assert_eq!(
                &snaps[(n_steps - 1) * state_len..],
                &snap_state[..],
                "n={n_steps} last snapshot must match final state bit-for-bit"
            );

            // Compare each step's output and snapshot against the n=1 step-by-step path.
            let mut d_step_state = cuda.alloc_from(&init_state).expect("step_state");
            let mut d_step_out = cuda.alloc_f32(value_dim).expect("step_out");
            for t in 0..n_steps {
                let d_row = cuda
                    .alloc_from(&conv_out[t * conv_dim..(t + 1) * conv_dim])
                    .expect("row");
                let d_ra = cuda
                    .alloc_from(&delta_a[t * n_vh..(t + 1) * n_vh])
                    .expect("ra");
                let d_rb = cuda
                    .alloc_from(&delta_b[t * n_vh..(t + 1) * n_vh])
                    .expect("rb");
                deltanet_prefill_batch(
                    &cuda,
                    &mut d_step_state,
                    &d_row,
                    &d_a_log,
                    &d_ra,
                    &d_rb,
                    &d_dt,
                    &mut d_step_out,
                    scale,
                    1,
                    hkd,
                    hvd,
                    n_vh,
                    n_kh,
                    group_size,
                )
                .expect("n=1 step");
                let mut step_out = vec![0.0f32; value_dim];
                let mut step_state = vec![0.0f32; state_len];
                d_step_out
                    .download(&cuda, &mut step_out)
                    .expect("dl step_out");
                d_step_state
                    .download(&cuda, &mut step_state)
                    .expect("dl step_state");
                assert!(
                    max_abs_diff(&out[t * value_dim..(t + 1) * value_dim], &step_out) < 1e-5,
                    "n={n_steps} step {t} output mismatch"
                );
                assert!(
                    max_abs_diff(&snaps[t * state_len..(t + 1) * state_len], &step_state) < 1e-5,
                    "n={n_steps} step {t} snapshot mismatch"
                );
            }
        }
    }

    #[test]
    fn deltanet_conv_silu_n1_klen4_matches_batched_loop() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };
        for &(channels, klen, steps) in &[
            (256usize, 4usize, 4usize),
            (300, 4, 8),
            (300, 4, 37),
            (256, 3, 25),
            (256, 5, 19),
            (128, 12, 9),
        ] {
            let init_state: Vec<f32> = (0..(klen - 1) * channels)
                .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.05)
                .collect();
            let input: Vec<f32> = (0..steps * channels)
                .map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.04)
                .collect();
            let weight: Vec<f32> = (0..channels * klen)
                .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.03)
                .collect();

            let d_w = cuda.alloc_from(&weight).expect("w");
            let d_in_all = cuda.alloc_from(&input).expect("in all");
            let mut d_state_batch = cuda.alloc_from(&init_state).expect("st batch");
            let mut d_out_batch = cuda.alloc_f32(steps * channels).expect("out batch");
            deltanet_conv_silu_batch(
                &cuda,
                &d_in_all,
                &d_w,
                &mut d_state_batch,
                &mut d_out_batch,
                steps,
                channels,
                klen,
            )
            .expect("batch");

            let mut d_state_step = cuda.alloc_from(&init_state).expect("st step");
            let d_in_one = cuda.alloc_f32(channels).expect("in one");
            let mut d_out_one = cuda.alloc_f32(channels).expect("out one");
            let mut step_out = vec![0.0f32; steps * channels];
            for t in 0..steps {
                d_in_one
                    .upload(&cuda, &input[t * channels..(t + 1) * channels])
                    .expect("up in one");
                deltanet_conv_silu_batch(
                    &cuda,
                    &d_in_one,
                    &d_w,
                    &mut d_state_step,
                    &mut d_out_one,
                    1,
                    channels,
                    klen,
                )
                .expect("step n=1");
                d_out_one
                    .download(&cuda, &mut step_out[t * channels..(t + 1) * channels])
                    .expect("dl out one");
            }
            let mut batch_out = vec![0.0f32; steps * channels];
            d_out_batch
                .download(&cuda, &mut batch_out)
                .expect("dl batch");
            assert!(
                max_abs_diff(&batch_out, &step_out) < 1e-6,
                "conv output mismatch for ch={channels} klen={klen} steps={steps}"
            );
            let mut s_batch = vec![0.0f32; init_state.len()];
            let mut s_step = vec![0.0f32; init_state.len()];
            d_state_batch.download(&cuda, &mut s_batch).expect("dl sb");
            d_state_step.download(&cuda, &mut s_step).expect("dl ss");
            assert!(
                max_abs_diff(&s_batch, &s_step) < 1e-6,
                "conv state mismatch for ch={channels} klen={klen} steps={steps}"
            );
        }
    }

    #[test]
    fn causal_short_conv_residual_matches_unfused() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };
        let channels = 128usize;
        let kernel = 4usize;
        let w: Vec<f32> = (0..channels * kernel)
            .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.04)
            .collect();
        let state_init: Vec<f32> = (0..(kernel - 1) * channels)
            .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let proj_v: Vec<f32> = (0..channels)
            .map(|i| (((i * 13 + 1) % 37) as f32 - 18.0) * 0.03)
            .collect();
        let base_v: Vec<f32> = (0..channels)
            .map(|i| (((i * 19 + 2) % 41) as f32 - 20.0) * 0.02)
            .collect();

        let d_w = cuda.alloc_from(&w).expect("w");
        let d_base = cuda.alloc_from(&base_v).expect("base");
        let d_src = cuda.alloc_from(&proj_v).expect("src");

        // 1. Add residual mode
        let mut d_ref_proj = cuda.alloc_from(&proj_v).expect("ref proj");
        let mut d_ref_state = cuda.alloc_from(&state_init).expect("ref state");
        causal_short_conv_static_in_place(
            &cuda,
            &mut d_ref_proj,
            &d_w,
            &mut d_ref_state,
            1,
            channels,
            kernel,
        )
        .expect("ref conv");
        let mut d_ref_out = cuda.alloc_from(&base_v).expect("ref out");
        crate::add_vectors_n(&cuda, &mut d_ref_out, &d_ref_proj, channels).expect("ref add");

        let mut d_fus_out = cuda.alloc_f32(channels).expect("fus out");
        let mut d_fus_state = cuda.alloc_from(&state_init).expect("fus state");
        causal_short_conv_static_residual(
            &cuda,
            &mut d_fus_out,
            &d_src,
            &d_w,
            &mut d_fus_state,
            &d_base,
            None,
            1,
            channels,
            kernel,
        )
        .expect("fus res conv");
        let mut r_out = vec![0.0f32; channels];
        let mut f_out = vec![0.0f32; channels];
        d_ref_out.download(&cuda, &mut r_out).expect("dl ro");
        d_fus_out.download(&cuda, &mut f_out).expect("dl fo");
        assert!(max_abs_diff(&r_out, &f_out) < 1e-6);

        // 2. Boundary copy mode
        let mut d_fus_res2 = cuda.alloc_f32(channels).expect("fus res2");
        let mut d_fus_state2 = cuda.alloc_from(&state_init).expect("fus state2");
        let mut d_boundary = cuda.alloc_f32(2 * channels).expect("boundary");
        causal_short_conv_static_residual(
            &cuda,
            &mut d_fus_res2,
            &d_src,
            &d_w,
            &mut d_fus_state2,
            &d_base,
            Some((&mut d_boundary, channels)),
            1,
            channels,
            kernel,
        )
        .expect("fus boundary");
        let mut b_conv = vec![0.0f32; channels];
        let mut r_conv = vec![0.0f32; channels];
        d_fus_res2.download(&cuda, &mut b_conv).expect("dl bc");
        d_ref_proj.download(&cuda, &mut r_conv).expect("dl rc");
        assert!(max_abs_diff(&b_conv, &r_conv) < 1e-6);
        let mut b_all = vec![0.0f32; 2 * channels];
        d_boundary.download(&cuda, &mut b_all).expect("dl ball");
        assert!(max_abs_diff(&b_all[channels..], &base_v) < 1e-6);
    }

    #[test]
    fn deltanet_step_gated_quant_matches_unfused() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };
        let n_key_heads = 4usize;
        let n_value_heads = 8usize;
        let group_size = 2usize;
        let hkd = 128usize;
        let hvd = 128usize;
        let key_dim = n_key_heads * hkd;
        let value_dim = n_value_heads * hvd;
        let conv_dim = 2 * key_dim + value_dim;
        let state_elems = value_dim * hkd;

        let state_init: Vec<f32> = (0..state_elems)
            .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.025)
            .collect();
        let conv_out: Vec<f32> = (0..conv_dim)
            .map(|i| (((i * 23 + 7) % 37) as f32 - 18.0) * 0.03)
            .collect();
        let a_log: Vec<f32> = (0..n_value_heads)
            .map(|i| -0.5 + (i as f32) * 0.1)
            .collect();
        let delta_a: Vec<f32> = (0..n_value_heads)
            .map(|i| ((i * 5 + 1) % 7) as f32 * 0.15 - 0.4)
            .collect();
        let delta_b: Vec<f32> = (0..n_value_heads)
            .map(|i| ((i * 3 + 2) % 9) as f32 * 0.12 - 0.5)
            .collect();
        let dt_bias: Vec<f32> = (0..n_value_heads)
            .map(|i| 0.2 + (i as f32) * 0.05)
            .collect();
        let z_vec: Vec<f32> = (0..value_dim)
            .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let norm_w: Vec<f32> = (0..hvd).map(|i| 0.75 + (i % 13) as f32 * 0.04).collect();

        let d_conv = cuda.alloc_from(&conv_out).expect("conv");
        let d_a_log = cuda.alloc_from(&a_log).expect("a_log");
        let d_da = cuda.alloc_from(&delta_a).expect("da");
        let d_db = cuda.alloc_from(&delta_b).expect("db");
        let d_dt = cuda.alloc_from(&dt_bias).expect("dt");
        let d_z = cuda.alloc_from(&z_vec).expect("z");
        let d_nw = cuda.alloc_from(&norm_w).expect("nw");
        let scale = 1.0f32 / (hkd as f32).sqrt();
        let eps = 1e-6f32;
        let blocks = value_dim / 32;

        for (norm_before_gate, sigmoid_gate) in [(true, true), (true, false), (false, true)] {
            let mut ref_state = cuda.alloc_from(&state_init).expect("ref state");
            let mut ref_dn_out = cuda.alloc_f32(value_dim).expect("ref dn out");
            deltanet_prefill_batch(
                &cuda,
                &mut ref_state,
                &d_conv,
                &d_a_log,
                &d_da,
                &d_db,
                &d_dt,
                &mut ref_dn_out,
                scale,
                1,
                hkd,
                hvd,
                n_value_heads,
                n_key_heads,
                group_size,
            )
            .expect("ref prefill n=1");
            let mut ref_v = cuda.alloc_f32(value_dim).expect("ref v");
            let mut ref_xq = cuda
                .alloc_typed(crate::DType::I8, value_dim)
                .expect("ref xq");
            let mut ref_xs = cuda.alloc_f32(blocks).expect("ref xs");
            crate::rmsnorm_gated_heads_quant(
                &cuda,
                &mut ref_v,
                &ref_dn_out,
                &d_z,
                &d_nw,
                eps,
                hvd,
                n_value_heads,
                norm_before_gate,
                sigmoid_gate,
                Some(QuantTarget {
                    xq: &mut ref_xq,
                    xs: &mut ref_xs,
                    cols: value_dim,
                }),
            )
            .expect("ref rmsnorm");

            let mut fus_state = cuda.alloc_from(&state_init).expect("fus state");
            let mut fus_v = cuda.alloc_f32(value_dim).expect("fus v");
            let mut fus_xq = cuda
                .alloc_typed(crate::DType::I8, value_dim)
                .expect("fus xq");
            let mut fus_xs = cuda.alloc_f32(blocks).expect("fus xs");
            deltanet_step_gated_quant(
                &cuda,
                &mut fus_state,
                &d_conv,
                &d_a_log,
                &d_da,
                &d_db,
                &d_dt,
                &d_z,
                &d_nw,
                Some(&mut fus_v),
                Some(QuantTarget {
                    xq: &mut fus_xq,
                    xs: &mut fus_xs,
                    cols: value_dim,
                }),
                scale,
                eps,
                hkd,
                hvd,
                n_value_heads,
                n_key_heads,
                group_size,
                norm_before_gate,
                sigmoid_gate,
                false,
            )
            .expect("fus step");

            let mut r_st = vec![0.0f32; state_elems];
            let mut f_st = vec![0.0f32; state_elems];
            ref_state.download(&cuda, &mut r_st).expect("dl rst");
            fus_state.download(&cuda, &mut f_st).expect("dl fst");
            assert!(
                max_abs_diff(&r_st, &f_st) < 1e-5,
                "state diff for ({norm_before_gate}, {sigmoid_gate}): {}",
                max_abs_diff(&r_st, &f_st)
            );

            let mut r_v = vec![0.0f32; value_dim];
            let mut f_v = vec![0.0f32; value_dim];
            ref_v.download(&cuda, &mut r_v).expect("dl rv");
            fus_v.download(&cuda, &mut f_v).expect("dl fv");
            assert!(
                max_abs_diff(&r_v, &f_v) < 1e-5,
                "out diff for ({norm_before_gate}, {sigmoid_gate}): {}",
                max_abs_diff(&r_v, &f_v)
            );

            let mut r_xs = vec![0.0f32; blocks];
            let mut f_xs = vec![0.0f32; blocks];
            ref_xs.download(&cuda, &mut r_xs).expect("dl rxs");
            fus_xs.download(&cuda, &mut f_xs).expect("dl fxs");
            assert!(
                max_abs_diff(&r_xs, &f_xs) < 1e-6,
                "scale diff for ({norm_before_gate}, {sigmoid_gate}): {}",
                max_abs_diff(&r_xs, &f_xs)
            );

            let mut r_xq = vec![0u8; value_dim];
            let mut f_xq = vec![0u8; value_dim];
            ref_xq
                .download_bytes_async(&cuda, &mut r_xq)
                .expect("dl rxq");
            fus_xq
                .download_bytes_async(&cuda, &mut f_xq)
                .expect("dl fxq");
            cuda.synchronize().expect("sync xq");
            let max_q_diff = r_xq
                .iter()
                .zip(&f_xq)
                .map(|(a, b)| (i32::from(*a as i8) - i32::from(*b as i8)).abs())
                .max()
                .unwrap_or(0);
            assert!(
                max_q_diff <= 1,
                "quant diff {max_q_diff} for ({norm_before_gate}, {sigmoid_gate})"
            );
        }

        // Quant-only mode (`out_f32 = None`) must populate xq/xs cleanly without writing f32 output.
        let mut qo_state = cuda.alloc_from(&state_init).expect("qo state");
        let mut qo_xq = cuda
            .alloc_typed(crate::DType::I8, value_dim)
            .expect("qo xq");
        let mut qo_xs = cuda.alloc_f32(blocks).expect("qo xs");
        deltanet_step_gated_quant(
            &cuda,
            &mut qo_state,
            &d_conv,
            &d_a_log,
            &d_da,
            &d_db,
            &d_dt,
            &d_z,
            &d_nw,
            None,
            Some(QuantTarget {
                xq: &mut qo_xq,
                xs: &mut qo_xs,
                cols: value_dim,
            }),
            scale,
            eps,
            hkd,
            hvd,
            n_value_heads,
            n_key_heads,
            group_size,
            true,
            true,
            false,
        )
        .expect("quant-only step");
        let mut h_qo_xs = vec![0.0f32; blocks];
        qo_xs.download(&cuda, &mut h_qo_xs).expect("dl qoxs");
        assert!(h_qo_xs.iter().all(|&s| s.is_finite() && s > 0.0));
    }

    #[test]
    fn deltanet_prefill_chunked_matches_sequential() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };
        if !crate::quant_batch_mma_supported(&cuda) {
            return;
        }
        let hkd = 128usize;
        let hvd = 128usize;
        for &(n_key_heads, n_value_heads, n) in &[(2usize, 4usize, 16usize), (4, 8, 34), (4, 8, 88)]
        {
            let group_size = n_value_heads / n_key_heads;
            let key_dim = n_key_heads * hkd;
            let value_dim = n_value_heads * hvd;
            let conv_dim = 2 * key_dim + value_dim;
            let state_elems = value_dim * hkd;

            let state_init: Vec<f32> = (0..state_elems)
                .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.02)
                .collect();
            let conv_out: Vec<f32> = (0..n * conv_dim)
                .map(|i| (((i * 13 + 7) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let a_log: Vec<f32> = (0..n_value_heads)
                .map(|i| -0.8 + (i as f32) * 0.12)
                .collect();
            let delta_a: Vec<f32> = (0..n * n_value_heads)
                .map(|i| (((i * 5 + 2) % 11) as f32 - 5.0) * 0.15)
                .collect();
            let delta_b: Vec<f32> = (0..n * n_value_heads)
                .map(|i| (((i * 7 + 1) % 9) as f32 - 4.0) * 0.18)
                .collect();
            let dt_bias: Vec<f32> = (0..n_value_heads)
                .map(|i| 0.1 + (i as f32) * 0.06)
                .collect();

            let d_conv = cuda.alloc_from(&conv_out).expect("conv");
            let d_a = cuda.alloc_from(&a_log).expect("a");
            let d_da = cuda.alloc_from(&delta_a).expect("da");
            let d_db = cuda.alloc_from(&delta_b).expect("db");
            let d_dt = cuda.alloc_from(&dt_bias).expect("dt");
            let scale = 1.0f32 / (hkd as f32).sqrt();

            let mut ref_state = cuda.alloc_from(&state_init).expect("ref st");
            let mut ref_out = cuda.alloc_f32(n * value_dim).expect("ref out");
            deltanet_prefill_batch(
                &cuda,
                &mut ref_state,
                &d_conv,
                &d_a,
                &d_da,
                &d_db,
                &d_dt,
                &mut ref_out,
                scale,
                n,
                hkd,
                hvd,
                n_value_heads,
                n_key_heads,
                group_size,
            )
            .expect("ref prefill");

            let mut ch_state = cuda.alloc_from(&state_init).expect("ch st");
            let mut ch_out = cuda.alloc_f32(n * value_dim).expect("ch out");
            let mut w_qkv = cuda.alloc_f32(n * conv_dim).expect("wqkv");
            let mut w_meta = cuda
                .alloc_f32(n.div_ceil(16) * n_value_heads * 576)
                .expect("wmeta");
            deltanet_prefill_chunked(
                &cuda,
                &mut ch_state,
                &d_conv,
                &d_a,
                &d_da,
                &d_db,
                &d_dt,
                &mut w_qkv,
                &mut w_meta,
                &mut ch_out,
                scale,
                n,
                hkd,
                hvd,
                n_value_heads,
                n_key_heads,
                group_size,
            )
            .expect("chunked prefill");

            let mut r_out = vec![0.0f32; n * value_dim];
            let mut c_out = vec![0.0f32; n * value_dim];
            ref_out.download(&cuda, &mut r_out).expect("dl rout");
            ch_out.download(&cuda, &mut c_out).expect("dl cout");
            let out_diff = max_abs_diff(&r_out, &c_out);
            assert!(
                out_diff < 5e-4,
                "n={n} heads=({n_key_heads},{n_value_heads}) out diff {out_diff}"
            );

            let mut r_st = vec![0.0f32; state_elems];
            let mut c_st = vec![0.0f32; state_elems];
            ref_state.download(&cuda, &mut r_st).expect("dl rst");
            ch_state.download(&cuda, &mut c_st).expect("dl cst");
            let st_diff = max_abs_diff(&r_st, &c_st);
            assert!(
                st_diff < 5e-4,
                "n={n} heads=({n_key_heads},{n_value_heads}) state diff {st_diff}"
            );
        }
    }

    #[test]
    fn shortconv_depthwise_decode_batch_matches_single_seq() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };
        let n = 4usize;
        let embd = 96usize;
        for &(klen, exact) in &[(3usize, false), (3, true), (4, false)] {
            let state_len = embd * (klen - 1);
            let conv_w: Vec<f32> = (0..embd * klen)
                .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.04)
                .collect();
            let proj: Vec<f32> = (0..n * 3 * embd)
                .map(|i| (((i * 17 + 5) % 43) as f32 - 21.0) * 0.05)
                .collect();
            let init_states: Vec<Vec<f32>> = (0..n)
                .map(|r| {
                    (0..state_len)
                        .map(|i| (((i * 13 + r * 29 + 7) % 31) as f32 - 15.0) * 0.03)
                        .collect()
                })
                .collect();

            let d_w = cuda.alloc_from(&conv_w).expect("w");
            let d_proj = cuda.alloc_from(&proj).expect("proj");

            // Reference: 4 independent single-sequence calls.
            let mut ref_out = vec![0.0f32; n * embd];
            let mut ref_states = Vec::with_capacity(n);
            for r in 0..n {
                let d_p = cuda
                    .alloc_from(&proj[r * 3 * embd..(r + 1) * 3 * embd])
                    .expect("p");
                let mut d_s = cuda.alloc_from(&init_states[r]).expect("s");
                let mut d_o = cuda.alloc_f32(embd).expect("o");
                if exact {
                    shortconv_depthwise_exact(&cuda, &d_p, &d_w, &mut d_s, &mut d_o, embd, klen)
                        .expect("ref exact");
                } else {
                    shortconv_depthwise(&cuda, &d_p, &d_w, &mut d_s, &mut d_o, embd, klen)
                        .expect("ref fma");
                }
                d_o.download(&cuda, &mut ref_out[r * embd..(r + 1) * embd])
                    .expect("dl ref out");
                let mut st = vec![0.0f32; state_len];
                d_s.download(&cuda, &mut st).expect("dl ref st");
                ref_states.push(st);
            }

            // Batched decode kernel with both f32 out and fused int8 quantization.
            let d_states: Vec<DeviceBuffer> = init_states
                .iter()
                .map(|s| cuda.alloc_from(s).expect("seq st"))
                .collect();
            let addrs: Vec<u64> = d_states.iter().map(|b| b.address() as u64).collect();
            let d_ptrs = cuda.alloc_u64(n).expect("ptrs");
            upload_device_ptrs(&cuda, &d_ptrs, &addrs).expect("up ptrs");
            let mut d_out = cuda.alloc_f32(n * embd).expect("batch out");
            let mut d_xq = cuda.alloc_i8(n * embd).expect("xq");
            let mut d_xs = cuda.alloc_f32(n * (embd / 32)).expect("xs");

            // SAFETY: `d_ptrs` holds `n` distinct, live `state_len`-element buffers.
            unsafe {
                shortconv_depthwise_decode_batch_ptrs(
                    &cuda,
                    &d_proj,
                    &d_w,
                    &d_ptrs,
                    Some(&mut d_out),
                    Some(QuantTarget {
                        xq: &mut d_xq,
                        xs: &mut d_xs,
                        cols: n * embd,
                    }),
                    n,
                    embd,
                    klen,
                    exact,
                )
                .expect("batch decode");
            }

            let mut got_out = vec![0.0f32; n * embd];
            d_out.download(&cuda, &mut got_out).expect("dl batch out");
            let mut wrong = got_out.clone();
            wrong.reverse();
            assert!(
                max_abs_diff(&wrong, &ref_out) > 1e-2,
                "fixture output too flat"
            );
            assert!(
                max_abs_diff(&got_out, &ref_out) < 1e-6,
                "klen={klen} exact={exact}: out diff {}",
                max_abs_diff(&got_out, &ref_out)
            );
            for r in 0..n {
                let mut got_st = vec![0.0f32; state_len];
                d_states[r].download(&cuda, &mut got_st).expect("dl st");
                assert!(
                    max_abs_diff(&got_st, &ref_states[r]) < 1e-6,
                    "klen={klen} exact={exact} seq {r}: state diff {}",
                    max_abs_diff(&got_st, &ref_states[r])
                );
            }

            // Check fused int8 quantization matches block-32 dequantized output.
            let mut got_xq = vec![0i8; n * embd];
            let mut got_xs = vec![0.0f32; n * (embd / 32)];
            d_xq.download_i8(&cuda, &mut got_xq).expect("dl xq");
            d_xs.download(&cuda, &mut got_xs).expect("dl xs");
            let deq: Vec<f32> = got_xq
                .iter()
                .enumerate()
                .map(|(i, &q)| (q as f32) * got_xs[i / 32])
                .collect();
            let q_err = max_abs_diff(&deq, &ref_out);
            let max_scale = got_xs.iter().copied().fold(0.0f32, f32::max);
            assert!(
                q_err <= max_scale * 0.51 + 1e-6,
                "fused quant deq err {q_err} exceeded half-step {}",
                max_scale * 0.51
            );
        }
    }

    #[test]
    fn deltanet_decode_batch_kernels_match_single_seq() {
        let _gpu = gpu_lock();
        let cuda = match Cuda::new() {
            Ok(c) => c,
            Err(err) if err.is_unavailable() => return,
            Err(err) => panic!("CUDA init failed: {err}"),
        };
        let n = 4usize;

        // 1. Batched single-step conv + SiLU across klen=4 (float4 fast path) and klen=3.
        for klen in [4usize, 3usize] {
            let channels = 128usize;
            let st_len = channels * (klen - 1);
            let w: Vec<f32> = (0..channels * klen)
                .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.03)
                .collect();
            let input: Vec<f32> = (0..n * channels)
                .map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.04)
                .collect();
            let init_states: Vec<Vec<f32>> = (0..n)
                .map(|r| {
                    (0..st_len)
                        .map(|i| (((i * 13 + r * 31 + 5) % 41) as f32 - 20.0) * 0.05)
                        .collect()
                })
                .collect();

            let d_w = cuda.alloc_from(&w).expect("w");
            let d_in = cuda.alloc_from(&input).expect("in");

            let mut ref_out = vec![0.0f32; n * channels];
            let mut ref_states = Vec::with_capacity(n);
            for r in 0..n {
                let d_x = cuda
                    .alloc_from(&input[r * channels..(r + 1) * channels])
                    .expect("x");
                let mut d_s = cuda.alloc_from(&init_states[r]).expect("s");
                let mut d_o = cuda.alloc_f32(channels).expect("o");
                deltanet_conv_silu_batch(&cuda, &d_x, &d_w, &mut d_s, &mut d_o, 1, channels, klen)
                    .expect("ref conv");
                d_o.download(&cuda, &mut ref_out[r * channels..(r + 1) * channels])
                    .expect("dl ref conv");
                let mut st = vec![0.0f32; st_len];
                d_s.download(&cuda, &mut st).expect("dl ref st");
                ref_states.push(st);
            }

            let d_states: Vec<DeviceBuffer> = init_states
                .iter()
                .map(|s| cuda.alloc_from(s).expect("seq s"))
                .collect();
            let addrs: Vec<u64> = d_states.iter().map(|b| b.address() as u64).collect();
            let d_ptrs = cuda.alloc_u64(n).expect("ptrs");
            upload_device_ptrs(&cuda, &d_ptrs, &addrs).expect("up ptrs");
            let mut d_out = cuda.alloc_f32(n * channels).expect("out");
            // SAFETY: `d_ptrs` holds `n` distinct live buffers of `st_len` f32s.
            unsafe {
                deltanet_conv_silu_decode_batch_ptrs(
                    &cuda, &d_in, &d_w, &d_ptrs, &mut d_out, n, channels, klen,
                )
                .expect("batch conv");
            }
            let mut got_out = vec![0.0f32; n * channels];
            d_out.download(&cuda, &mut got_out).expect("dl batch conv");
            assert!(max_abs_diff(&got_out, &ref_out) < 1e-6);
            for r in 0..n {
                let mut got_st = vec![0.0f32; st_len];
                d_states[r].download(&cuda, &mut got_st).expect("dl st");
                assert!(max_abs_diff(&got_st, &ref_states[r]) < 1e-6);
            }
        }

        // 2. General batched single-step DeltaNet recurrence across non-128 shapes.
        for &(hkd, hvd, n_vh, n_kh, group_size) in &[
            (16usize, 32usize, 4usize, 2usize, 2usize),
            (64, 64, 2, 2, 1),
        ] {
            let key_dim = n_kh * hkd;
            let value_dim = n_vh * hvd;
            let conv_dim = 2 * key_dim + value_dim;
            let state_len = value_dim * hkd;
            let scale = 1.0f32 / (hkd as f32).sqrt();

            let conv_out = synth_vec(n * conv_dim, hkd + 7, 0.03);
            let a_log: Vec<f32> = (0..n_vh).map(|h| -1.2 + 0.3 * (h as f32)).collect();
            let dt_bias: Vec<f32> = (0..n_vh).map(|h| -0.2 + 0.15 * (h as f32)).collect();
            let delta_a = synth_vec(n * n_vh, 5, 0.25);
            let delta_b = synth_vec(n * n_vh, 9, 0.2);
            let init_states: Vec<Vec<f32>> = (0..n)
                .map(|r| synth_vec(state_len, r * 17 + hvd, 0.02))
                .collect();

            let d_conv = cuda.alloc_from(&conv_out).expect("conv");
            let d_a = cuda.alloc_from(&a_log).expect("a");
            let d_dt = cuda.alloc_from(&dt_bias).expect("dt");
            let d_da = cuda.alloc_from(&delta_a).expect("da");
            let d_db = cuda.alloc_from(&delta_b).expect("db");

            let mut ref_out = vec![0.0f32; n * value_dim];
            let mut ref_states = Vec::with_capacity(n);
            for r in 0..n {
                let mut d_s = cuda.alloc_from(&init_states[r]).expect("rs");
                let d_c = cuda
                    .alloc_from(&conv_out[r * conv_dim..(r + 1) * conv_dim])
                    .expect("rc");
                let d_ra = cuda
                    .alloc_from(&delta_a[r * n_vh..(r + 1) * n_vh])
                    .expect("ra");
                let d_rb = cuda
                    .alloc_from(&delta_b[r * n_vh..(r + 1) * n_vh])
                    .expect("rb");
                let mut d_o = cuda.alloc_f32(value_dim).expect("ro");
                deltanet_prefill_batch(
                    &cuda, &mut d_s, &d_c, &d_a, &d_ra, &d_rb, &d_dt, &mut d_o, scale, 1, hkd, hvd,
                    n_vh, n_kh, group_size,
                )
                .expect("ref dn");
                d_o.download(&cuda, &mut ref_out[r * value_dim..(r + 1) * value_dim])
                    .expect("dl ro");
                let mut st = vec![0.0f32; state_len];
                d_s.download(&cuda, &mut st).expect("dl rs");
                ref_states.push(st);
            }

            let d_states: Vec<DeviceBuffer> = init_states
                .iter()
                .map(|s| cuda.alloc_from(s).expect("bs"))
                .collect();
            let addrs: Vec<u64> = d_states.iter().map(|b| b.address() as u64).collect();
            let d_ptrs = cuda.alloc_u64(n).expect("ptrs");
            upload_device_ptrs(&cuda, &d_ptrs, &addrs).expect("up ptrs");
            let mut d_out = cuda.alloc_f32(n * value_dim).expect("bo");
            // SAFETY: `d_ptrs` holds `n` distinct live buffers of `state_len` f32s.
            unsafe {
                deltanet_decode_batch_ptrs(
                    &cuda, &d_ptrs, &d_conv, &d_a, &d_da, &d_db, &d_dt, &mut d_out, scale, n, hkd,
                    hvd, n_vh, n_kh, group_size,
                )
                .expect("batch dn");
            }
            let mut got_out = vec![0.0f32; n * value_dim];
            d_out.download(&cuda, &mut got_out).expect("dl bo");
            assert!(max_abs_diff(&got_out, &ref_out) < 1e-5);
            for r in 0..n {
                let mut got_st = vec![0.0f32; state_len];
                d_states[r].download(&cuda, &mut got_st).expect("dl bs");
                assert!(max_abs_diff(&got_st, &ref_states[r]) < 1e-5);
            }
        }

        // 3. Fused 128x128 batched single-step + gated RMSNorm + int8 quant vs single-seq fused.
        let (hkd, hvd, n_vh, n_kh, group_size) = (128usize, 128usize, 4usize, 2usize, 2usize);
        let key_dim = n_kh * hkd;
        let value_dim = n_vh * hvd;
        let conv_dim = 2 * key_dim + value_dim;
        let state_len = value_dim * hkd;
        let scale = 1.0f32 / (hkd as f32).sqrt();
        let eps = 1e-6f32;

        let conv_out = synth_vec(n * conv_dim, 11, 0.03);
        let z = synth_vec(n * value_dim, 23, 0.04);
        let norm_w: Vec<f32> = (0..hvd).map(|i| 0.8 + 0.003 * (i as f32)).collect();
        let a_log: Vec<f32> = (0..n_vh).map(|h| -1.0 + 0.2 * (h as f32)).collect();
        let dt_bias: Vec<f32> = (0..n_vh).map(|h| -0.1 + 0.1 * (h as f32)).collect();
        let delta_a = synth_vec(n * n_vh, 3, 0.2);
        let delta_b = synth_vec(n * n_vh, 7, 0.2);
        let init_states: Vec<Vec<f32>> = (0..n)
            .map(|r| synth_vec(state_len, r * 19 + 5, 0.015))
            .collect();

        let d_conv = cuda.alloc_from(&conv_out).expect("conv");
        let d_z = cuda.alloc_from(&z).expect("z");
        let d_nw = cuda.alloc_from(&norm_w).expect("nw");
        let d_a = cuda.alloc_from(&a_log).expect("a");
        let d_dt = cuda.alloc_from(&dt_bias).expect("dt");
        let d_da = cuda.alloc_from(&delta_a).expect("da");
        let d_db = cuda.alloc_from(&delta_b).expect("db");

        for sigmoid_gate in [false, true] {
            let mut ref_out = vec![0.0f32; n * value_dim];
            let mut ref_xq = vec![0i8; n * value_dim];
            let mut ref_xs = vec![0.0f32; n * (value_dim / 32)];
            let mut ref_states = Vec::with_capacity(n);
            for r in 0..n {
                let mut d_s = cuda.alloc_from(&init_states[r]).expect("rs");
                let d_c = cuda
                    .alloc_from(&conv_out[r * conv_dim..(r + 1) * conv_dim])
                    .expect("rc");
                let d_rz = cuda
                    .alloc_from(&z[r * value_dim..(r + 1) * value_dim])
                    .expect("rz");
                let d_ra = cuda
                    .alloc_from(&delta_a[r * n_vh..(r + 1) * n_vh])
                    .expect("ra");
                let d_rb = cuda
                    .alloc_from(&delta_b[r * n_vh..(r + 1) * n_vh])
                    .expect("rb");
                let mut d_o = cuda.alloc_f32(value_dim).expect("ro");
                let mut d_rxq = cuda.alloc_i8(value_dim).expect("rxq");
                let mut d_rxs = cuda.alloc_f32(value_dim / 32).expect("rxs");
                deltanet_step_gated_quant(
                    &cuda,
                    &mut d_s,
                    &d_c,
                    &d_a,
                    &d_ra,
                    &d_rb,
                    &d_dt,
                    &d_rz,
                    &d_nw,
                    Some(&mut d_o),
                    Some(QuantTarget {
                        xq: &mut d_rxq,
                        xs: &mut d_rxs,
                        cols: value_dim,
                    }),
                    scale,
                    eps,
                    hkd,
                    hvd,
                    n_vh,
                    n_kh,
                    group_size,
                    true,
                    sigmoid_gate,
                    false,
                )
                .expect("ref fused");
                d_o.download(&cuda, &mut ref_out[r * value_dim..(r + 1) * value_dim])
                    .expect("dl ro");
                d_rxq
                    .download_i8(&cuda, &mut ref_xq[r * value_dim..(r + 1) * value_dim])
                    .expect("dl rxq");
                d_rxs
                    .download(
                        &cuda,
                        &mut ref_xs[r * (value_dim / 32)..(r + 1) * (value_dim / 32)],
                    )
                    .expect("dl rxs");
                let mut st = vec![0.0f32; state_len];
                d_s.download(&cuda, &mut st).expect("dl rs");
                ref_states.push(st);
            }

            let d_states: Vec<DeviceBuffer> = init_states
                .iter()
                .map(|s| cuda.alloc_from(s).expect("bs"))
                .collect();
            let addrs: Vec<u64> = d_states.iter().map(|b| b.address() as u64).collect();
            let d_ptrs = cuda.alloc_u64(n).expect("ptrs");
            upload_device_ptrs(&cuda, &d_ptrs, &addrs).expect("up ptrs");
            let mut d_out = cuda.alloc_f32(n * value_dim).expect("bo");
            let mut d_xq = cuda.alloc_i8(n * value_dim).expect("bxq");
            let mut d_xs = cuda.alloc_f32(n * (value_dim / 32)).expect("bxs");
            // SAFETY: `d_ptrs` holds `n` distinct live buffers of `state_len` f32s.
            unsafe {
                deltanet_step_gated_quant_batch_ptrs(
                    &cuda,
                    &d_ptrs,
                    &d_conv,
                    &d_a,
                    &d_da,
                    &d_db,
                    &d_dt,
                    &d_z,
                    &d_nw,
                    Some(&mut d_out),
                    Some(QuantTarget {
                        xq: &mut d_xq,
                        xs: &mut d_xs,
                        cols: n * value_dim,
                    }),
                    scale,
                    eps,
                    n,
                    hkd,
                    hvd,
                    n_vh,
                    n_kh,
                    group_size,
                    true,
                    sigmoid_gate,
                )
                .expect("batch fused");
            }
            let mut got_out = vec![0.0f32; n * value_dim];
            let mut got_xq = vec![0i8; n * value_dim];
            let mut got_xs = vec![0.0f32; n * (value_dim / 32)];
            d_out.download(&cuda, &mut got_out).expect("dl bo");
            d_xq.download_i8(&cuda, &mut got_xq).expect("dl bxq");
            d_xs.download(&cuda, &mut got_xs).expect("dl bxs");
            assert_eq!(
                got_out, ref_out,
                "fused 128 batch f32 output must match bit-for-bit"
            );
            assert_eq!(got_xq, ref_xq, "fused 128 batch xq must match bit-for-bit");
            assert_eq!(got_xs, ref_xs, "fused 128 batch xs must match bit-for-bit");
            for r in 0..n {
                let mut got_st = vec![0.0f32; state_len];
                d_states[r].download(&cuda, &mut got_st).expect("dl bs");
                assert_eq!(
                    got_st, ref_states[r],
                    "seq {r} fused state must match bit-for-bit"
                );
            }
        }
    }

    #[test]
    fn shortconv_depthwise_quant_matches_unfused_and_discriminates() {
        let cuda = match Cuda::new() {
            Ok(cuda) => cuda,
            Err(error) if error.is_unavailable() => return,
            Err(error) => panic!("CUDA initialization failed: {error}"),
        };
        let _gpu = mantle_testkit::gpu_lock();
        let embd = 128usize;
        let bpr = embd / 32;
        for (klen, exact) in [(3usize, false), (4, false), (4, true)] {
            let state_len = embd * (klen - 1);
            let proj: Vec<f32> = (0..3 * embd)
                .map(|i| ((i as f32) * 0.17 - 1.9).sin() * 1.4)
                .collect();
            let conv_w: Vec<f32> = (0..embd * klen)
                .map(|i| ((i as f32) * 0.11 + 0.3).cos() * 0.6)
                .collect();
            let init_state: Vec<f32> = (0..state_len)
                .map(|i| ((i as f32) * 0.23 - 0.7).sin() * 0.8)
                .collect();

            let d_proj = cuda.alloc_from(&proj).unwrap();
            let d_w = cuda.alloc_from(&conv_w).unwrap();
            let mut d_state_ref = cuda.alloc_from(&init_state).unwrap();
            let mut d_out_ref = cuda.alloc_f32(embd).unwrap();
            let mut d_xq_ref = cuda.alloc_i8(embd).unwrap();
            let mut d_xs_ref = cuda.alloc_f32(bpr).unwrap();
            if exact {
                shortconv_depthwise_exact(
                    &cuda,
                    &d_proj,
                    &d_w,
                    &mut d_state_ref,
                    &mut d_out_ref,
                    embd,
                    klen,
                )
                .unwrap();
            } else {
                shortconv_depthwise(
                    &cuda,
                    &d_proj,
                    &d_w,
                    &mut d_state_ref,
                    &mut d_out_ref,
                    embd,
                    klen,
                )
                .unwrap();
            }
            crate::quant_decode_quantize_x(
                &cuda,
                &mut d_xq_ref,
                &mut d_xs_ref,
                &d_out_ref,
                embd,
                bpr,
            )
            .unwrap();

            let mut d_state_fused = cuda.alloc_from(&init_state).unwrap();
            let mut d_xq_fused = cuda.alloc_i8(embd).unwrap();
            let mut d_xs_fused = cuda.alloc_f32(bpr).unwrap();
            shortconv_depthwise_quant(
                &cuda,
                &d_proj,
                &d_w,
                &mut d_state_fused,
                None,
                Some(QuantTarget {
                    xq: &mut d_xq_fused,
                    xs: &mut d_xs_fused,
                    cols: embd,
                }),
                embd,
                klen,
                exact,
            )
            .unwrap();

            let mut xq_ref = vec![0i8; embd];
            let mut xq_fused = vec![0i8; embd];
            let mut xs_ref = vec![0.0f32; bpr];
            let mut xs_fused = vec![0.0f32; bpr];
            let mut st_ref = vec![0.0f32; state_len];
            let mut st_fused = vec![0.0f32; state_len];
            d_xq_ref.download_i8(&cuda, &mut xq_ref).unwrap();
            d_xq_fused.download_i8(&cuda, &mut xq_fused).unwrap();
            d_xs_ref.download(&cuda, &mut xs_ref).unwrap();
            d_xs_fused.download(&cuda, &mut xs_fused).unwrap();
            d_state_ref.download(&cuda, &mut st_ref).unwrap();
            d_state_fused.download(&cuda, &mut st_fused).unwrap();

            let mut wrong = xq_ref.clone();
            wrong.reverse();
            assert_ne!(wrong, xq_ref, "shortconv fixture must not be symmetric");
            assert_eq!(xq_fused, xq_ref, "klen={klen} exact={exact} xq mismatch");
            assert_eq!(xs_fused, xs_ref, "klen={klen} exact={exact} xs mismatch");
            assert_eq!(st_fused, st_ref, "klen={klen} exact={exact} state mismatch");
        }
    }
}
