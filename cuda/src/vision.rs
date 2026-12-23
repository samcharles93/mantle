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

pub(crate) fn require_i32(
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

fn launch_gelu_bias(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    rows: usize,
    cols: usize,
    op: &'static str,
    launch: unsafe extern "C" fn(*mut f32, *const f32, i32, i32, ffi::CudaStream) -> i32,
) -> Result<(), CudaError> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::invalid(op, "rows * cols overflows"))?;
    require(op, x, total, "x")?;
    if let Some(buffer) = bias {
        require(op, buffer, cols, "bias")?;
    }
    let rows_cuda = dim(op, "rows", rows)?;
    let cols_cuda = dim(op, "cols", cols)?;
    let x_ptr = x.f32_ptr(op)?;
    let bias_ptr = match bias {
        Some(buffer) => buffer.f32_const(op)?,
        None => std::ptr::null(),
    };
    // SAFETY: x covers rows*cols f32 elements, bias is null or covers cols, and
    // the stream is live.
    check(
        unsafe { launch(x_ptr, bias_ptr, rows_cuda, cols_cuda, cuda.stream) },
        op,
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
    launch_gelu_bias(
        cuda,
        x,
        bias,
        rows,
        cols,
        "mantleCudaGeluExactBiasF32",
        ffi::mantleCudaGeluExactBiasF32,
    )
}

/// PyTorch tanh-approximate GELU in place over `[rows, cols]`, with optional
/// per-column bias.
pub fn gelu_tanh_bias(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    launch_gelu_bias(
        cuda,
        x,
        bias,
        rows,
        cols,
        "mantleCudaGeluTanhBiasF32",
        ffi::mantleCudaGeluTanhBiasF32,
    )
}

/// Splits fused QKV `[n, 3 * hidden]` with optional bias `[3 * hidden]` into
/// contiguous `q`, `k`, and `v` buffers of shape `[n, hidden]`.
pub fn vision_split_qkv_bias(
    cuda: &Cuda,
    qkv: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    q: &mut DeviceBuffer,
    k: &mut DeviceBuffer,
    v: &mut DeviceBuffer,
    n: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSplitQkvBiasF32";
    let three_hidden = hidden
        .checked_mul(3)
        .ok_or_else(|| CudaError::invalid(OP, "3 * hidden overflows"))?;
    let qkv_elems = n
        .checked_mul(three_hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n * 3 * hidden overflows"))?;
    let out_elems = n
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n * hidden overflows"))?;
    require(OP, qkv, qkv_elems, "qkv")?;
    if let Some(buffer) = bias {
        require(OP, buffer, three_hidden, "bias")?;
    }
    require(OP, q, out_elems, "q")?;
    require(OP, k, out_elems, "k")?;
    require(OP, v, out_elems, "v")?;
    let n_cuda = dim(OP, "n", n)?;
    let hidden_cuda = dim(OP, "hidden", hidden)?;
    let _ = dim(OP, "three_hidden", three_hidden)?;
    let qkv_ptr = qkv.f32_const(OP)?;
    let bias_ptr = match bias {
        Some(buffer) => buffer.f32_const(OP)?,
        None => std::ptr::null(),
    };
    let q_ptr = q.f32_ptr(OP)?;
    let k_ptr = k.f32_ptr(OP)?;
    let v_ptr = v.f32_ptr(OP)?;
    // SAFETY: qkv covers n*3*hidden f32 elements, bias is null or covers
    // 3*hidden, q/k/v each cover n*hidden, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaSplitQkvBiasF32(
                qkv_ptr,
                bias_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                n_cuda,
                hidden_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Adds a 4-tap bilinearly interpolated position embedding in place to
/// `x [n, hidden]` from `pos_table [table_rows, hidden]`, `indices [n, 4]`
/// (`i32`), and `weights [n, 4]` (`f32`).
pub fn vision_add_pos_embed_bilinear(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    pos_table: &DeviceBuffer,
    indices: &DeviceBuffer,
    weights: &DeviceBuffer,
    n: usize,
    hidden: usize,
    table_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAddPosEmbedBilinearF32";
    let x_elems = n
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "n * hidden overflows"))?;
    let table_elems = table_rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "table_rows * hidden overflows"))?;
    let tap_elems = n
        .checked_mul(4)
        .ok_or_else(|| CudaError::invalid(OP, "n * 4 overflows"))?;
    require(OP, x, x_elems, "x")?;
    require(OP, pos_table, table_elems, "pos_table")?;
    require_i32(OP, indices, tap_elems, "indices")?;
    require(OP, weights, tap_elems, "weights")?;
    let n_cuda = dim(OP, "n", n)?;
    let hidden_cuda = dim(OP, "hidden", hidden)?;
    let table_rows_cuda = dim(OP, "table_rows", table_rows)?;
    let x_ptr = x.f32_ptr(OP)?;
    let table_ptr = pos_table.f32_const(OP)?;
    let indices_ptr = indices.i32_const(OP)?;
    let weights_ptr = weights.f32_const(OP)?;
    // SAFETY: x, pos_table, indices, and weights cover their validated shapes
    // and dtypes, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAddPosEmbedBilinearF32(
                x_ptr,
                table_ptr,
                indices_ptr,
                weights_ptr,
                n_cuda,
                hidden_cuda,
                table_rows_cuda,
                cuda.stream,
            )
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

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Option<Cuda> {
        match Cuda::new() {
            Ok(cuda) => Some(cuda),
            Err(error) if error.is_unavailable() => {
                mantle_testkit::skip!("skipping vision kernel test: {error}");
                None
            }
            Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
        }
    }

    fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    use mantle_testkit::max_abs_diff;

    fn cpu_gelu_tanh(v: f32) -> f32 {
        let sqrt_2_over_pi = (2.0_f64 / std::f64::consts::PI).sqrt() as f32;
        let inner = sqrt_2_over_pi * (v + 0.044_715_f32 * v * v * v);
        0.5 * v * (1.0 + inner.tanh())
    }

    #[test]
    fn gelu_tanh_bias_matches_cpu_and_discriminates_vs_exact() {
        let _guard = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else {
            return;
        };
        let rows = 5usize;
        let cols = 1152usize;
        let x_init = det_vec(rows * cols, 11, 3.0);
        let bias = det_vec(cols, 17, 0.75);
        let bias_dev = cuda.alloc_from(&bias).unwrap();

        for with_bias in [false, true] {
            let mut x_tanh = cuda.alloc_from(&x_init).unwrap();
            let mut x_exact = cuda.alloc_from(&x_init).unwrap();
            let b_opt = with_bias.then_some(&bias_dev);
            gelu_tanh_bias(&cuda, &mut x_tanh, b_opt, rows, cols).unwrap();
            gelu_exact_bias(&cuda, &mut x_exact, b_opt, rows, cols).unwrap();
            let mut got_tanh = vec![0.0f32; rows * cols];
            let mut got_exact = vec![0.0f32; rows * cols];
            x_tanh.download(&cuda, &mut got_tanh).unwrap();
            x_exact.download(&cuda, &mut got_exact).unwrap();

            let want_tanh: Vec<f32> = x_init
                .iter()
                .enumerate()
                .map(|(i, &x)| cpu_gelu_tanh(if with_bias { x + bias[i % cols] } else { x }))
                .collect();
            let want_exact: Vec<f32> = x_init
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    mantle_ops::gelu_exact(if with_bias { x + bias[i % cols] } else { x })
                })
                .collect();
            let tanh_err = max_abs_diff(&got_tanh, &want_tanh);
            let exact_err = max_abs_diff(&got_exact, &want_exact);
            let disc = max_abs_diff(&got_tanh, &got_exact);
            eprintln!(
                "gelu_tanh_bias (bias={with_bias}): tanh_err={tanh_err:.2e} exact_err={exact_err:.2e} disc_vs_exact={disc:.2e}"
            );
            assert!(tanh_err < 1e-5, "tanh residual too large: {tanh_err}");
            assert!(exact_err < 1e-5, "exact residual too large: {exact_err}");
            assert!(disc > 1e-4, "failed to discriminate vs exact GELU: {disc}");
        }
    }

    #[test]
    fn vision_split_qkv_bias_is_bit_exact() {
        let _guard = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else {
            return;
        };
        for &hidden in &[64usize, 1152usize] {
            let n = 5usize;
            let mut qkv = det_vec(n * 3 * hidden, 23 + hidden as u32, 2.0);
            // Verify negative zero is preserved bit-exact when bias is absent.
            qkv[0] = -0.0;
            qkv[hidden] = -0.0;
            qkv[2 * hidden] = -0.0;
            let bias = det_vec(3 * hidden, 29 + hidden as u32, 0.5);
            let qkv_dev = cuda.alloc_from(&qkv).unwrap();
            let bias_dev = cuda.alloc_from(&bias).unwrap();
            let mut q_dev = cuda.alloc_f32(n * hidden).unwrap();
            let mut k_dev = cuda.alloc_f32(n * hidden).unwrap();
            let mut v_dev = cuda.alloc_f32(n * hidden).unwrap();

            for with_bias in [false, true] {
                vision_split_qkv_bias(
                    &cuda,
                    &qkv_dev,
                    with_bias.then_some(&bias_dev),
                    &mut q_dev,
                    &mut k_dev,
                    &mut v_dev,
                    n,
                    hidden,
                )
                .unwrap();
                let mut q_got = vec![0.0f32; n * hidden];
                let mut k_got = vec![0.0f32; n * hidden];
                let mut v_got = vec![0.0f32; n * hidden];
                q_dev.download(&cuda, &mut q_got).unwrap();
                k_dev.download(&cuda, &mut k_got).unwrap();
                v_dev.download(&cuda, &mut v_got).unwrap();

                let mut q_want = vec![0.0f32; n * hidden];
                let mut k_want = vec![0.0f32; n * hidden];
                let mut v_want = vec![0.0f32; n * hidden];
                for r in 0..n {
                    for c in 0..hidden {
                        let base = r * 3 * hidden;
                        let out_i = r * hidden + c;
                        let (mut qv, mut kv, mut vv) = (
                            qkv[base + c],
                            qkv[base + hidden + c],
                            qkv[base + 2 * hidden + c],
                        );
                        if with_bias {
                            qv += bias[c];
                            kv += bias[hidden + c];
                            vv += bias[2 * hidden + c];
                        }
                        q_want[out_i] = qv;
                        k_want[out_i] = kv;
                        v_want[out_i] = vv;
                    }
                }
                assert_eq!(
                    q_got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    q_want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "q mismatch hidden={hidden} bias={with_bias}"
                );
                assert_eq!(
                    k_got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    k_want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "k mismatch hidden={hidden} bias={with_bias}"
                );
                assert_eq!(
                    v_got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    v_want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "v mismatch hidden={hidden} bias={with_bias}"
                );
                if with_bias {
                    let disc_q = max_abs_diff(
                        &q_got,
                        &(0..n * hidden)
                            .map(|i| qkv[(i / hidden) * 3 * hidden + (i % hidden)])
                            .collect::<Vec<_>>(),
                    );
                    eprintln!(
                        "vision_split_qkv_bias hidden={hidden}: bit-exact disc_bias={disc_q:.4}"
                    );
                    assert!(disc_q > 0.1);
                }
            }
        }
    }

    #[test]
    fn vision_add_pos_embed_bilinear_matches_cpu_and_discriminates() {
        let _guard = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else {
            return;
        };
        for &hidden in &[64usize, 1152usize] {
            let n = 6usize;
            let table_rows = 16usize;
            let x_init = det_vec(n * hidden, 31 + hidden as u32, 1.5);
            let pos_table = det_vec(table_rows * hidden, 37 + hidden as u32, 2.0);
            let indices: Vec<i32> = vec![
                0, 1, 4, 5, //
                1, 2, 5, 6, //
                3, -1, 7, 16, // exercises OOB skip
                10, 11, 14, 15, //
                2, 6, 9, 13, //
                0, 3, 12, 15,
            ];
            let weights: Vec<f32> = vec![
                0.40, 0.25, 0.20, 0.15, //
                0.10, 0.50, 0.30, 0.10, //
                0.60, 0.10, 0.20, 0.10, //
                0.25, 0.25, 0.25, 0.25, //
                0.70, 0.10, 0.15, 0.05, //
                0.05, 0.45, 0.15, 0.35,
            ];

            let mut x_dev = cuda.alloc_from(&x_init).unwrap();
            let table_dev = cuda.alloc_from(&pos_table).unwrap();
            let idx_dev = cuda.alloc_i32(indices.len()).unwrap();
            idx_dev.upload_i32(&cuda, &indices).unwrap();
            let w_dev = cuda.alloc_from(&weights).unwrap();

            vision_add_pos_embed_bilinear(
                &cuda, &mut x_dev, &table_dev, &idx_dev, &w_dev, n, hidden, table_rows,
            )
            .unwrap();
            let mut got = vec![0.0f32; n * hidden];
            x_dev.download(&cuda, &mut got).unwrap();

            let mut want = x_init.clone();
            for p in 0..n {
                for c in 0..hidden {
                    let mut acc = 0.0f32;
                    for t in 0..4 {
                        let r = indices[p * 4 + t];
                        if r >= 0 && (r as usize) < table_rows {
                            acc += weights[p * 4 + t] * pos_table[r as usize * hidden + c];
                        }
                    }
                    want[p * hidden + c] += acc;
                }
            }
            let residual = max_abs_diff(&got, &want);

            // Discriminate against zeroed weights.
            let mut x_zero = cuda.alloc_from(&x_init).unwrap();
            let w_zero = cuda.alloc_from(&vec![0.0f32; weights.len()]).unwrap();
            vision_add_pos_embed_bilinear(
                &cuda,
                &mut x_zero,
                &table_dev,
                &idx_dev,
                &w_zero,
                n,
                hidden,
                table_rows,
            )
            .unwrap();
            let mut got_zero = vec![0.0f32; n * hidden];
            x_zero.download(&cuda, &mut got_zero).unwrap();
            let disc_zero = max_abs_diff(&got, &got_zero);

            // Discriminate against transposed (reversed) tap indices.
            let mut idx_bad = indices.clone();
            for p in 0..n {
                idx_bad[p * 4..(p + 1) * 4].reverse();
            }
            let idx_bad_dev = cuda.alloc_i32(idx_bad.len()).unwrap();
            idx_bad_dev.upload_i32(&cuda, &idx_bad).unwrap();
            let mut x_bad = cuda.alloc_from(&x_init).unwrap();
            vision_add_pos_embed_bilinear(
                &cuda,
                &mut x_bad,
                &table_dev,
                &idx_bad_dev,
                &w_dev,
                n,
                hidden,
                table_rows,
            )
            .unwrap();
            let mut got_bad = vec![0.0f32; n * hidden];
            x_bad.download(&cuda, &mut got_bad).unwrap();
            let disc_idx = max_abs_diff(&got, &got_bad);

            // Validation rejects non-I32 indices buffer.
            let bad_dtype = cuda.alloc_from(&vec![0.0f32; indices.len()]).unwrap();
            assert!(
                vision_add_pos_embed_bilinear(
                    &cuda, &mut x_dev, &table_dev, &bad_dtype, &w_dev, n, hidden, table_rows,
                )
                .is_err()
            );

            eprintln!(
                "vision_add_pos_embed_bilinear hidden={hidden}: max_diff={residual:.2e} disc_zero_w={disc_zero:.4} disc_bad_idx={disc_idx:.4}"
            );
            assert!(residual < 1e-5, "bilinear residual too large: {residual}");
            assert!(disc_zero > 0.1);
            assert!(disc_idx > 0.1);
        }
    }
}
