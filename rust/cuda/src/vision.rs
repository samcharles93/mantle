//! Vision-tower kernels for the LFM3-VL encoder.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim};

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
    if buffer.dtype() != DType::I32 {
        return Err(CudaError::invalid(
            operation,
            format!("{name} must be an i32 buffer, got {:?}", buffer.dtype()),
        ));
    }
    require(operation, buffer, needed, name)
}

/// Applies axial 2D RoPE: `x` is `[n, heads, head_dim]`, `cos_t`/`sin_t` are
/// `[n, head_dim]`.
pub fn vision_rope(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    cos_t: &DeviceBuffer,
    sin_t: &DeviceBuffer,
    n: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaVisionRoPEF32";
    if !head_dim.is_multiple_of(2) {
        return Err(CudaError::invalid(OP, "head_dim must be even"));
    }
    let x_elems = n
        .checked_mul(heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "n * heads * head_dim overflows"))?;
    let table_elems = n
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n * head_dim overflows"))?;
    require(OP, x, x_elems, "x")?;
    require(OP, cos_t, table_elems, "cos_t")?;
    require(OP, sin_t, table_elems, "sin_t")?;
    let n_cuda = dim(OP, "n", n)?;
    let heads_cuda = dim(OP, "heads", heads)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let x_ptr = x.f32_ptr(OP)?;
    let cos_ptr = cos_t.f32_const(OP)?;
    let sin_ptr = sin_t.f32_const(OP)?;
    // SAFETY: x/tables cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaVisionRoPEF32(
                x_ptr,
                cos_ptr,
                sin_ptr,
                n_cuda,
                heads_cuda,
                head_dim_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Segment-wise bidirectional attention with grouped KV heads.
#[allow(clippy::too_many_arguments)]
pub fn vision_attn_segments(
    cuda: &Cuda,
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    seg_start: &DeviceBuffer,
    seg_len: &DeviceBuffer,
    n_seg: usize,
    n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaVisionAttnSegmentsF32";
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(CudaError::invalid(
            OP,
            "heads must be divisible by kv_heads",
        ));
    }
    if head_dim > 128 {
        return Err(CudaError::invalid(
            OP,
            "head_dim exceeds the kernel limit of 128",
        ));
    }
    let q_elems = n
        .checked_mul(heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "query shape overflows"))?;
    let kv_elems = n
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "kv shape overflows"))?;
    require(OP, q, q_elems, "q")?;
    require(OP, k, kv_elems, "k")?;
    require(OP, v, kv_elems, "v")?;
    require(OP, out, q_elems, "out")?;
    require_i32(OP, seg_start, n_seg, "seg_start")?;
    require_i32(OP, seg_len, n_seg, "seg_len")?;
    let n_seg_cuda = dim(OP, "n_seg", n_seg)?;
    let n_cuda = dim(OP, "n", n)?;
    let heads_cuda = dim(OP, "heads", heads)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let q_ptr = q.f32_const(OP)?;
    let k_ptr = k.f32_const(OP)?;
    let v_ptr = v.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let seg_start_ptr = seg_start.i32_const(OP)?;
    let seg_len_ptr = seg_len.i32_const(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaVisionAttnSegmentsF32(
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                seg_start_ptr,
                seg_len_ptr,
                n_seg_cuda,
                n_cuda,
                heads_cuda,
                kv_heads_cuda,
                head_dim_cuda,
                scale,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Gated depthwise 2D convolution over merge-block-major tokens.
#[allow(clippy::too_many_arguments)]
pub fn vision_conv2d_gated(
    cuda: &Cuda,
    input: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    out: &mut DeviceBuffer,
    frame_start: &DeviceBuffer,
    frame_h: &DeviceBuffer,
    frame_w: &DeviceBuffer,
    n_frames: usize,
    n: usize,
    max_frame_tokens: usize,
    channels: usize,
    k_size: usize,
    merge: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaVisionConv2dGatedF32";
    if k_size == 0 || k_size.is_multiple_of(2) {
        return Err(CudaError::invalid(
            OP,
            "k_size must be a positive odd number",
        ));
    }
    let input_elems = n
        .checked_mul(channels)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| CudaError::invalid(OP, "n * 3 * channels overflows"))?;
    let weight_elems = channels
        .checked_mul(k_size)
        .and_then(|value| value.checked_mul(k_size))
        .ok_or_else(|| CudaError::invalid(OP, "channels * k_size^2 overflows"))?;
    let out_elems = n
        .checked_mul(channels)
        .ok_or_else(|| CudaError::invalid(OP, "n * channels overflows"))?;
    require(OP, input, input_elems, "input")?;
    require(OP, conv_w, weight_elems, "conv_w")?;
    require(OP, out, out_elems, "out")?;
    require_i32(OP, frame_start, n_frames, "frame_start")?;
    require_i32(OP, frame_h, n_frames, "frame_h")?;
    require_i32(OP, frame_w, n_frames, "frame_w")?;
    let n_frames_cuda = dim(OP, "n_frames", n_frames)?;
    let n_cuda = dim(OP, "n", n)?;
    let max_tokens_cuda = dim(OP, "max_frame_tokens", max_frame_tokens)?;
    let channels_cuda = dim(OP, "channels", channels)?;
    let k_size_cuda = dim(OP, "k_size", k_size)?;
    let merge_cuda = dim(OP, "merge", merge)?;
    let input_ptr = input.f32_const(OP)?;
    let weight_ptr = conv_w.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let start_ptr = frame_start.i32_const(OP)?;
    let h_ptr = frame_h.i32_const(OP)?;
    let w_ptr = frame_w.i32_const(OP)?;
    // SAFETY: all buffers cover their documented shapes and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaVisionConv2dGatedF32(
                input_ptr,
                weight_ptr,
                out_ptr,
                start_ptr,
                h_ptr,
                w_ptr,
                n_frames_cuda,
                n_cuda,
                max_tokens_cuda,
                channels_cuda,
                k_size_cuda,
                merge_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Row-wise LayerNorm with optional bias; `out` may alias `x`.
pub fn layer_norm_rows(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    eps: f32,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLayerNormRowsF32";
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows"))?;
    require(OP, out, total, "out")?;
    require(OP, x, total, "x")?;
    require(OP, weight, cols, "weight")?;
    if let Some(buffer) = bias {
        require(OP, buffer, cols, "bias")?;
    }
    let rows_cuda = dim(OP, "rows", rows)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let weight_ptr = weight.f32_const(OP)?;
    let bias_ptr = match bias {
        Some(buffer) => buffer.f32_const(OP)?,
        None => std::ptr::null(),
    };
    // SAFETY: all buffers cover their documented shapes, bias is null when
    // absent, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaLayerNormRowsF32(
                out_ptr,
                x_ptr,
                weight_ptr,
                bias_ptr,
                eps,
                rows_cuda,
                cols_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Exact (erf) GELU in place over `[rows, cols]`, with optional per-column bias.
pub fn gelu_exact_bias(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGeluExactBiasF32";
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows"))?;
    require(OP, x, total, "x")?;
    if let Some(buffer) = bias {
        require(OP, buffer, cols, "bias")?;
    }
    let rows_cuda = dim(OP, "rows", rows)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let x_ptr = x.f32_ptr(OP)?;
    let bias_ptr = match bias {
        Some(buffer) => buffer.f32_const(OP)?,
        None => std::ptr::null(),
    };
    // SAFETY: x covers rows*cols f32 elements, bias is null or covers cols, and
    // the stream is live.
    check(
        unsafe {
            ffi::mantleCudaGeluExactBiasF32(x_ptr, bias_ptr, rows_cuda, cols_cuda, cuda.stream)
        },
        OP,
    )
}

/// Row-wise bias add in place: `out[i] += bias[i % cols]`.
pub fn add_bias_rows(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    bias: &DeviceBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAddBiasRowsF32";
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(OP, "rows * cols overflows"))?;
    require(OP, out, total, "out")?;
    require(OP, bias, cols, "bias")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let cols_cuda = dim(OP, "cols", cols)?;
    let out_ptr = out.f32_ptr(OP)?;
    let bias_ptr = bias.f32_const(OP)?;
    // SAFETY: out covers rows*cols f32 elements, bias covers cols, and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaAddBiasRowsF32(out_ptr, bias_ptr, rows_cuda, cols_cuda, cuda.stream)
        },
        OP,
    )
}
