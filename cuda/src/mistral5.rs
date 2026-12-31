//! Safe host wrappers for NemoChonk / Mistral 5 CUDA kernels.

use crate::ffi;
use crate::{Cuda, CudaError, DeviceBuffer, check, count, dim};

fn require_at_least(
    op: &'static str,
    buf: &DeviceBuffer,
    need: usize,
    label: &str,
) -> Result<(), CudaError> {
    if buf.len() < need {
        return Err(CudaError::invalid(
            op,
            format!("{label} has {} elements, need at least {need}", buf.len()),
        ));
    }
    Ok(())
}

/// Checked product of element counts. Plain `*` wraps on overflow in release
/// builds, which would silently shrink a bounds check, so multi-factor shape
/// products go through here.
fn checked_product(op: &'static str, label: &str, a: usize, b: usize) -> Result<usize, CudaError> {
    a.checked_mul(b)
        .ok_or_else(|| CudaError::invalid(op, format!("{label} overflows usize: {a} * {b}")))
}

/// Bytes held by a DSA key cache covering `context` positions with `head_dim`
/// values per position, stored as f32. One key per position is shared across
/// all heads, matching the `k_cache` layout `dsa_score_select` validates.
pub fn dsa_key_cache_bytes(context: usize, head_dim: usize) -> usize {
    context
        .saturating_mul(head_dim)
        .saturating_mul(std::mem::size_of::<f32>())
}

/// Bytes held by the same DSA key cache with keys stored as f16, half the f32
/// footprint. Saturating so footprint reporting never panics or wraps.
pub fn dsa_f16_key_cache_bytes(context: usize, head_dim: usize) -> usize {
    context
        .saturating_mul(head_dim)
        .saturating_mul(std::mem::size_of::<u16>())
}

/// Wide-residual read: `out[r, d] = sum_s sigmoid(read_logit[s]) * streams[r, s, d]`.
pub fn wide_residual_read(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    streams: &DeviceBuffer,
    read_logit: &DeviceBuffer,
    n_rows: usize,
    n_streams: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaWideResidualReadF32";
    let nr = dim(OP, "n_rows", n_rows)?;
    let ns = dim(OP, "n_streams", n_streams)?;
    let h = dim(OP, "hidden", hidden)?;
    let stream_rows = checked_product(OP, "n_rows * n_streams", n_rows, n_streams)?;
    require_at_least(OP, out, n_rows * hidden, "out")?;
    require_at_least(
        OP,
        streams,
        checked_product(OP, "n_rows * n_streams * hidden", stream_rows, hidden)?,
        "streams",
    )?;
    require_at_least(OP, read_logit, n_streams, "read_logit")?;
    let out_ptr = out.f32_ptr(OP)?;
    let streams_ptr = streams.f32_const(OP)?;
    let logit_ptr = read_logit.f32_const(OP)?;
    // SAFETY: validated F32 buffers on a live stream.
    check(
        unsafe {
            ffi::mantleCudaWideResidualReadF32(
                out_ptr,
                streams_ptr,
                logit_ptr,
                nr,
                ns,
                h,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Wide-residual write with per-stream retention and write gains.
#[allow(clippy::too_many_arguments)]
pub fn wide_residual_write(
    cuda: &Cuda,
    streams: &mut DeviceBuffer,
    update: &DeviceBuffer,
    write_logit: &DeviceBuffer,
    retention_logit: &DeviceBuffer,
    max_forget: f32,
    n_rows: usize,
    n_streams: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaWideResidualWriteF32";
    let nr = dim(OP, "n_rows", n_rows)?;
    let ns = dim(OP, "n_streams", n_streams)?;
    let h = dim(OP, "hidden", hidden)?;
    let stream_rows = checked_product(OP, "n_rows * n_streams", n_rows, n_streams)?;
    // The kernel narrows `idx / hidden` to a CUDA `int` to recover the row and
    // stream slot, so the combined row-stream count must fit in an int.
    let _ = dim(OP, "n_rows * n_streams", stream_rows)?;
    require_at_least(
        OP,
        streams,
        checked_product(OP, "n_rows * n_streams * hidden", stream_rows, hidden)?,
        "streams",
    )?;
    require_at_least(OP, update, n_rows * hidden, "update")?;
    require_at_least(OP, write_logit, n_streams, "write_logit")?;
    require_at_least(OP, retention_logit, n_streams, "retention_logit")?;
    let streams_ptr = streams.f32_ptr(OP)?;
    let upd_ptr = update.f32_const(OP)?;
    let w_ptr = write_logit.f32_const(OP)?;
    let r_ptr = retention_logit.f32_const(OP)?;
    // SAFETY: validated F32 buffers on a live stream.
    check(
        unsafe {
            ffi::mantleCudaWideResidualWriteF32(
                streams_ptr,
                upd_ptr,
                w_ptr,
                r_ptr,
                max_forget,
                nr,
                ns,
                h,
                cuda.stream,
            )
        },
        OP,
    )
}

/// In-place clamped squared-ReLU: `max(0, s * tanh(x / s))^2`.
pub fn clamped_relu2_in_place(
    cuda: &Cuda,
    data: &mut DeviceBuffer,
    n: usize,
    clamp_scale: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaClampedRelu2F32";
    let n_c = dim(OP, "n", n)?;
    require_at_least(OP, data, n, "data")?;
    let ptr = data.f32_ptr(OP)?;
    // SAFETY: validated F32 buffer covering `n` elements.
    check(
        unsafe { ffi::mantleCudaClampedRelu2F32(ptr, n_c, clamp_scale, cuda.stream) },
        OP,
    )
}

/// Batched standard LayerNorm `(x - mean) / sqrt(var + eps) * weight + bias`.
#[allow(clippy::too_many_arguments)]
pub fn layernorm_rows(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    bias: &DeviceBuffer,
    n_rows: usize,
    width: usize,
    eps: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLayerNormRowsF32";
    let nr = dim(OP, "n_rows", n_rows)?;
    let w = dim(OP, "width", width)?;
    require_at_least(OP, out, n_rows * width, "out")?;
    require_at_least(OP, x, n_rows * width, "x")?;
    require_at_least(OP, weight, width, "weight")?;
    require_at_least(OP, bias, width, "bias")?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    let w_ptr = weight.f32_const(OP)?;
    let b_ptr = bias.f32_const(OP)?;
    // SAFETY: validated F32 buffers on a live stream.
    check(
        unsafe {
            ffi::mantleCudaLayerNormRowsF32(out_ptr, x_ptr, w_ptr, b_ptr, eps, nr, w, cuda.stream)
        },
        OP,
    )
}

/// Scores causal indexer keys and selects ascending top-`topk` indices per row.
#[allow(clippy::too_many_arguments)]
pub fn dsa_score_select(
    cuda: &Cuda,
    packed_keys: &mut DeviceBuffer,
    out_indices: &mut DeviceBuffer,
    q: &DeviceBuffer,
    k_cache: &DeviceBuffer,
    weights: &DeviceBuffer,
    n_rows: usize,
    start_pos: usize,
    heads: usize,
    head_dim: usize,
    topk: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDsaScoreSelectF32";
    let nr = dim(OP, "n_rows", n_rows)?;
    let sp = count(OP, "start_pos", start_pos)?;
    let h = dim(OP, "heads", heads)?;
    let hd = dim(OP, "head_dim", head_dim)?;
    let tk = dim(OP, "topk", topk)?;
    let max_seq_len = start_pos.checked_add(n_rows).ok_or_else(|| {
        CudaError::invalid(
            OP,
            format!("start_pos ({start_pos}) + n_rows ({n_rows}) overflows usize"),
        )
    })?;
    // The launcher recomputes this sum in CUDA `int` arithmetic and adds a
    // warp block of rounding slack for the score grid dim, so the total must
    // fit in an int with that slack to spare.
    if max_seq_len > i32::MAX as usize - 7 {
        return Err(CudaError::invalid(
            OP,
            format!("start_pos + n_rows = {max_seq_len} exceeds the CUDA int launch range"),
        ));
    }
    let q_elems = checked_product(OP, "n_rows * heads", n_rows, heads)
        .and_then(|nh| checked_product(OP, "n_rows * heads * head_dim", nh, head_dim))?;
    require_at_least(
        OP,
        packed_keys,
        checked_product(OP, "n_rows * (start_pos + n_rows)", n_rows, max_seq_len)?,
        "packed_keys",
    )?;
    require_at_least(OP, out_indices, n_rows * topk, "out_indices")?;
    require_at_least(OP, q, q_elems, "q")?;
    require_at_least(
        OP,
        k_cache,
        checked_product(OP, "(start_pos + n_rows) * head_dim", max_seq_len, head_dim)?,
        "k_cache",
    )?;
    require_at_least(OP, weights, n_rows * heads, "weights")?;
    let pk_ptr = packed_keys.u64_ptr(OP)?;
    let oi_ptr = out_indices.i32_ptr(OP)?;
    let q_ptr = q.f32_const(OP)?;
    let kc_ptr = k_cache.f32_const(OP)?;
    let w_ptr = weights.f32_const(OP)?;
    // SAFETY: validated device buffers on a live stream.
    check(
        unsafe {
            ffi::mantleCudaDsaScoreSelectF32(
                pk_ptr,
                oi_ptr,
                q_ptr,
                kc_ptr,
                w_ptr,
                nr,
                sp,
                h,
                hd,
                tk,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Gathers `count` FP4 KV rows indexed by `indices` into compact destination buffers.
#[allow(clippy::too_many_arguments)]
pub fn gather_kv_fp4(
    cuda: &Cuda,
    dst_k: &mut DeviceBuffer,
    dst_k_scales: &mut DeviceBuffer,
    dst_v: &mut DeviceBuffer,
    dst_v_scales: &mut DeviceBuffer,
    src_k: &DeviceBuffer,
    src_k_scales: &DeviceBuffer,
    src_v: &DeviceBuffer,
    src_v_scales: &DeviceBuffer,
    indices: &DeviceBuffer,
    index_offset: usize,
    count_rows: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGatherKvFp4";
    if !kv_stride.is_multiple_of(16) {
        return Err(CudaError::invalid(OP, "kv_stride must be a multiple of 16"));
    }
    let cnt = dim(OP, "count", count_rows)?;
    let kvs = dim(OP, "kv_stride", kv_stride)?;
    let packed_cols = kv_stride / 2;
    let scale_cols = kv_stride / 16;
    require_at_least(OP, dst_k, count_rows * packed_cols, "dst_k")?;
    require_at_least(OP, dst_k_scales, count_rows * scale_cols, "dst_k_scales")?;
    require_at_least(OP, dst_v, count_rows * packed_cols, "dst_v")?;
    require_at_least(OP, dst_v_scales, count_rows * scale_cols, "dst_v_scales")?;
    let dk_ptr = dst_k.u8_ptr(OP)?;
    let dks_ptr = dst_k_scales.u8_ptr(OP)?;
    let dv_ptr = dst_v.u8_ptr(OP)?;
    let dvs_ptr = dst_v_scales.u8_ptr(OP)?;
    let sk_ptr = src_k.u8_const(OP)?;
    let sks_ptr = src_k_scales.u8_const(OP)?;
    let sv_ptr = src_v.u8_const(OP)?;
    let svs_ptr = src_v_scales.u8_const(OP)?;
    let idx_end = index_offset
        .checked_add(count_rows)
        .ok_or_else(|| CudaError::invalid(OP, "index_offset + count_rows overflows usize"))?;
    let idx_ptr = indices.i32_const_at(OP, index_offset)?;
    require_at_least(OP, indices, idx_end, "indices")?;
    // SAFETY: validated device buffers and index bounds on a live stream.
    check(
        unsafe {
            ffi::mantleCudaGatherKvFp4(
                dk_ptr,
                dks_ptr,
                dv_ptr,
                dvs_ptr,
                sk_ptr,
                sks_ptr,
                sv_ptr,
                svs_ptr,
                idx_ptr,
                cnt,
                kvs,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched Mistral 5 exact-sigmoid router with score/logit bias and top-k normalization.
#[allow(clippy::too_many_arguments)]
pub fn mistral5_route_topk(
    cuda: &Cuda,
    out_indices: &mut DeviceBuffer,
    out_weights: &mut DeviceBuffer,
    logits: &DeviceBuffer,
    biases: Option<&DeviceBuffer>,
    n_rows: usize,
    num_experts: usize,
    top_k: usize,
    routed_scale: f32,
    bias_in_logit_space: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMistral5RouteTopkF32";
    let nr = dim(OP, "n_rows", n_rows)?;
    let ne = dim(OP, "num_experts", num_experts)?;
    let tk = dim(OP, "top_k", top_k)?;
    // The kernel keeps the running selection in a 32-slot shared array and
    // picks each slot from the num_experts logits, so both bounds are hard.
    if top_k > 32 {
        return Err(CudaError::invalid(
            OP,
            format!("top_k = {top_k} exceeds the kernel limit of 32"),
        ));
    }
    if top_k > num_experts {
        return Err(CudaError::invalid(
            OP,
            format!("top_k = {top_k} exceeds num_experts = {num_experts}"),
        ));
    }
    require_at_least(OP, out_indices, n_rows * top_k, "out_indices")?;
    require_at_least(OP, out_weights, n_rows * top_k, "out_weights")?;
    require_at_least(OP, logits, n_rows * num_experts, "logits")?;
    let bias_ptr = match biases {
        Some(b) => {
            require_at_least(OP, b, num_experts, "biases")?;
            b.f32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let oi_ptr = out_indices.i32_ptr(OP)?;
    let ow_ptr = out_weights.f32_ptr(OP)?;
    let l_ptr = logits.f32_const(OP)?;
    // SAFETY: validated buffers on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMistral5RouteTopkF32(
                oi_ptr,
                ow_ptr,
                l_ptr,
                bias_ptr,
                nr,
                ne,
                tk,
                routed_scale,
                i32::from(bias_in_logit_space),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Computes `dst[i] += weight * src[i]` for `i in 0..n`.
pub fn weighted_accum_f32(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    weight: f32,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaWeightedAccumF32";
    let n_c = dim(OP, "n", n)?;
    require_at_least(OP, dst, n, "dst")?;
    require_at_least(OP, src, n, "src")?;
    let d_ptr = dst.f32_ptr(OP)?;
    let s_ptr = src.f32_const(OP)?;
    // SAFETY: validated F32 buffers covering `n` elements.
    check(
        unsafe { ffi::mantleCudaWeightedAccumF32(d_ptr, s_ptr, weight, n_c, cuda.stream) },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_kernels_match_cpu_reference() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let cuda = Cuda::new().expect("cuda");
        let n_rows = 3usize;
        let n_streams = 3usize;
        let hidden = 16usize;
        let streams_host: Vec<f32> = (0..n_rows * n_streams * hidden)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let read_logit = vec![-0.4f32, 0.2, 0.9];
        let write_logit = vec![0.1f32, -0.5, 0.3];
        let ret_logit = vec![2.0f32, 1.5, 2.5];
        let update_host: Vec<f32> = (0..n_rows * hidden)
            .map(|i| ((i as f32) * 0.29).cos() * 0.5)
            .collect();

        let mut d_streams = cuda.alloc_f32(streams_host.len()).unwrap();
        d_streams.upload(&cuda, &streams_host).unwrap();
        let d_read = cuda.alloc_f32(n_streams).unwrap();
        d_read.upload(&cuda, &read_logit).unwrap();
        let d_write = cuda.alloc_f32(n_streams).unwrap();
        d_write.upload(&cuda, &write_logit).unwrap();
        let d_ret = cuda.alloc_f32(n_streams).unwrap();
        d_ret.upload(&cuda, &ret_logit).unwrap();
        let d_upd = cuda.alloc_f32(update_host.len()).unwrap();
        d_upd.upload(&cuda, &update_host).unwrap();
        let mut d_out = cuda.alloc_f32(n_rows * hidden).unwrap();

        wide_residual_read(
            &cuda, &mut d_out, &d_streams, &d_read, n_rows, n_streams, hidden,
        )
        .unwrap();
        let mut got_read = vec![0.0f32; n_rows * hidden];
        d_out.download(&cuda, &mut got_read).unwrap();
        for r in 0..n_rows {
            for d in 0..hidden {
                let mut ref_v = 0.0f32;
                for s in 0..n_streams {
                    let a = 1.0 / (1.0 + (-read_logit[s]).exp());
                    ref_v += a * streams_host[(r * n_streams + s) * hidden + d];
                }
                assert!((got_read[r * hidden + d] - ref_v).abs() < 1e-5);
            }
        }

        wide_residual_write(
            &cuda,
            &mut d_streams,
            &d_upd,
            &d_write,
            &d_ret,
            0.1,
            n_rows,
            n_streams,
            hidden,
        )
        .unwrap();
        let mut got_streams = vec![0.0f32; streams_host.len()];
        d_streams.download(&cuda, &mut got_streams).unwrap();
        for r in 0..n_rows {
            for s in 0..n_streams {
                let w = 2.0 / (1.0 + (-write_logit[s]).exp());
                let g = 1.0 - 0.1 / (1.0 + ret_logit[s].exp());
                for d in 0..hidden {
                    let idx = (r * n_streams + s) * hidden + d;
                    let ref_v = g * streams_host[idx] + w * update_host[r * hidden + d];
                    assert!((got_streams[idx] - ref_v).abs() < 1e-5);
                }
            }
        }

        // Clamped ReLU^2 + LayerNorm + DSA score/select + Router top-k
        let vals = vec![-2.0f32, 0.0, 1.5, 25.0, -0.1, 8.0];
        let mut d_vals = cuda.alloc_f32(vals.len()).unwrap();
        d_vals.upload(&cuda, &vals).unwrap();
        clamped_relu2_in_place(&cuda, &mut d_vals, vals.len(), 16.0).unwrap();
        let mut got_act = vec![0.0f32; vals.len()];
        d_vals.download(&cuda, &mut got_act).unwrap();
        for (a, &x) in got_act.iter().zip(&vals) {
            let r = if x <= 0.0 {
                0.0
            } else {
                let c = 16.0 * (x / 16.0).tanh();
                c * c
            };
            assert!((a - r).abs() < 1e-4);
        }

        // DSA score & radix select
        let heads = 2usize;
        let head_dim = 8usize;
        let topk = 3usize;
        let start_pos = 5usize;
        let dsa_rows = 2usize;
        let max_seq = start_pos + dsa_rows;
        let q_h: Vec<f32> = (0..dsa_rows * heads * head_dim)
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        let k_h: Vec<f32> = (0..max_seq * head_dim)
            .map(|i| ((i as f32) * 0.51).cos())
            .collect();
        let w_h: Vec<f32> = vec![0.7, -0.3, 0.4, 0.9];
        let d_q = cuda.alloc_f32(q_h.len()).unwrap();
        d_q.upload(&cuda, &q_h).unwrap();
        let d_k = cuda.alloc_f32(k_h.len()).unwrap();
        d_k.upload(&cuda, &k_h).unwrap();
        let d_w = cuda.alloc_f32(w_h.len()).unwrap();
        d_w.upload(&cuda, &w_h).unwrap();
        let mut d_pk = cuda.alloc_u64(dsa_rows * max_seq).unwrap();
        let mut d_idx = cuda.alloc_i32(dsa_rows * topk).unwrap();
        dsa_score_select(
            &cuda, &mut d_pk, &mut d_idx, &d_q, &d_k, &d_w, dsa_rows, start_pos, heads, head_dim,
            topk,
        )
        .unwrap();
        let mut got_idx = vec![0i32; dsa_rows * topk];
        d_idx.download_i32(&cuda, &mut got_idx).unwrap();
        let scale = 1.0f32 / ((heads as f32).sqrt() * (head_dim as f32).sqrt());
        for r in 0..dsa_rows {
            let seq_len = start_pos + r + 1;
            let mut scored: Vec<(f32, usize)> = (0..seq_len)
                .map(|j| {
                    let mut sum = 0.0f32;
                    for h in 0..heads {
                        let dot: f32 = (0..head_dim)
                            .map(|d| q_h[(r * heads + h) * head_dim + d] * k_h[j * head_dim + d])
                            .sum();
                        sum += w_h[r * heads + h] * dot.max(0.0);
                    }
                    (sum * scale, j)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut want: Vec<i32> = scored[..topk].iter().map(|&(_, j)| j as i32).collect();
            want.sort_unstable();
            assert_eq!(&got_idx[r * topk..(r + 1) * topk], want.as_slice());
        }
    }
}
