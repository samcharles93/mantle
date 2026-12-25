//! Safe Rust wrappers for Inkling MTP CUDA kernels (`kernels/mtp.cu`).

use crate::attn::{require_f16, require_f32};
use crate::{Cuda, CudaError, DeviceBuffer, check, count, dim, ffi};

/// Mixes `num_taps` captured target hidden-state slots (`[num_taps, tap_cap, hidden]`)
/// with weights `alpha` (`[num_taps]`) into `out` (`[n_rows, hidden]`).
#[allow(clippy::too_many_arguments)]
pub fn mtp_mix_taps(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    taps: &DeviceBuffer,
    alpha: &DeviceBuffer,
    num_taps: usize,
    tap_cap: usize,
    n_rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMtpMixTapsF32";
    require_f32(OP, out, n_rows * hidden, "out")?;
    require_f32(OP, taps, num_taps * tap_cap * hidden, "taps")?;
    require_f32(OP, alpha, num_taps, "alpha")?;
    let num_taps_c = dim(OP, "num_taps", num_taps)?;
    let tap_cap_c = dim(OP, "tap_cap", tap_cap)?;
    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let out_ptr = out.f32_ptr(OP)?;
    let taps_ptr = taps.f32_const(OP)?;
    let alpha_ptr = alpha.f32_const(OP)?;
    // SAFETY: buffers validated above and stream is live.
    check(
        unsafe {
            ffi::mantleCudaMtpMixTapsF32(
                out_ptr,
                taps_ptr,
                alpha_ptr,
                num_taps_c,
                tap_cap_c,
                n_rows_c,
                hidden_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Non-causal block attention over an F16 context KV ring cache (`[0..pos)`
/// clamped to `window` from anchor `pos`) plus `block_len` ephemeral F32 block
/// K/V vectors.
#[allow(clippy::too_many_arguments)]
pub fn attention_mtp_block_f16(
    cuda: &Cuda,
    q: &DeviceBuffer,
    k_blk: &DeviceBuffer,
    v_blk: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    block_len: usize,
    pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    scale: f32,
    window: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionMtpBlockF16";
    let q_elems = block_len * n_head * head_dim;
    let kv_elems = block_len * kv_stride;
    let cache_elems = cache_len * kv_stride;
    require_f32(OP, q, q_elems, "q")?;
    require_f32(OP, k_blk, kv_elems, "k_blk")?;
    require_f32(OP, v_blk, kv_elems, "v_blk")?;
    require_f16(OP, cache_k, cache_elems, "cache_k")?;
    require_f16(OP, cache_v, cache_elems, "cache_v")?;
    require_f32(OP, out, q_elems, "out")?;

    let block_len_c = dim(OP, "block_len", block_len)?;
    let pos_c = count(OP, "pos", pos)?;
    let kv_stride_c = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let n_head_c = dim(OP, "n_head", n_head)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_c = dim(OP, "cache_len", cache_len)?;
    let window_c = count(OP, "window", window)?;

    let q_ptr = q.f32_const(OP)?;
    let kb_ptr = k_blk.f32_const(OP)?;
    let vb_ptr = v_blk.f32_const(OP)?;
    let ck_ptr = cache_k.u16_const(OP)?;
    let cv_ptr = cache_v.u16_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: buffers validated above and stream is live.
    check(
        unsafe {
            ffi::mantleCudaAttentionMtpBlockF16(
                q_ptr,
                kb_ptr,
                vb_ptr,
                ck_ptr,
                cv_ptr,
                out_ptr,
                block_len_c,
                pos_c,
                kv_stride_c,
                head_dim_c,
                n_head_c,
                kv_heads_c,
                cache_len_c,
                scale,
                window_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Non-causal MTP block attention reading `pos` from `step_meta[pos_slot]` on
/// device so a CUDA graph stays valid across decode positions.
#[allow(clippy::too_many_arguments)]
pub fn attention_mtp_block_f16_dev(
    cuda: &Cuda,
    q: &DeviceBuffer,
    k_blk: &DeviceBuffer,
    v_blk: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    block_len: usize,
    step_meta: &DeviceBuffer,
    pos_slot: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    scale: f32,
    window: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionMtpBlockF16Dev";
    let q_elems = block_len * n_head * head_dim;
    let kv_elems = block_len * kv_stride;
    let cache_elems = cache_len * kv_stride;
    require_f32(OP, q, q_elems, "q")?;
    require_f32(OP, k_blk, kv_elems, "k_blk")?;
    require_f32(OP, v_blk, kv_elems, "v_blk")?;
    require_f16(OP, cache_k, cache_elems, "cache_k")?;
    require_f16(OP, cache_v, cache_elems, "cache_v")?;
    require_f32(OP, out, q_elems, "out")?;
    if step_meta.len() <= pos_slot {
        return Err(CudaError::invalid(
            OP,
            format!("step_meta len {} <= pos_slot {pos_slot}", step_meta.len()),
        ));
    }

    let block_len_c = dim(OP, "block_len", block_len)?;
    let kv_stride_c = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let n_head_c = dim(OP, "n_head", n_head)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_c = dim(OP, "cache_len", cache_len)?;
    let window_c = count(OP, "window", window)?;

    let q_ptr = q.f32_const(OP)?;
    let kb_ptr = k_blk.f32_const(OP)?;
    let vb_ptr = v_blk.f32_const(OP)?;
    let ck_ptr = cache_k.u16_const(OP)?;
    let cv_ptr = cache_v.u16_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: pos_slot < step_meta.len() checked above.
    let pos_ptr = unsafe { step_meta.i32_const(OP)?.add(pos_slot) };
    // SAFETY: buffers validated above and stream is live.
    check(
        unsafe {
            ffi::mantleCudaAttentionMtpBlockF16Dev(
                q_ptr,
                kb_ptr,
                vb_ptr,
                ck_ptr,
                cv_ptr,
                out_ptr,
                block_len_c,
                pos_ptr,
                kv_stride_c,
                head_dim_c,
                n_head_c,
                kv_heads_c,
                cache_len_c,
                scale,
                window_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Copies `ring[((pos - 1) % ring_len) * hidden ..]` into `dst[dst_offset ..]`,
/// reading `pos` from `step_meta[pos_slot]` on device.
#[allow(clippy::too_many_arguments)]
pub fn mtp_copy_f_rnn_dev(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    dst_offset: usize,
    ring: &DeviceBuffer,
    step_meta: &DeviceBuffer,
    pos_slot: usize,
    ring_len: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMtpCopyFRnnDev";
    require_f32(OP, dst, dst_offset + hidden, "dst")?;
    require_f32(OP, ring, ring_len * hidden, "ring")?;
    if step_meta.len() <= pos_slot {
        return Err(CudaError::invalid(
            OP,
            format!("step_meta len {} <= pos_slot {pos_slot}", step_meta.len()),
        ));
    }
    let ring_len_c = dim(OP, "ring_len", ring_len)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    // SAFETY: dst_offset + hidden <= dst.len() and pos_slot < step_meta.len() checked above.
    let dst_ptr = unsafe { dst.f32_ptr(OP)?.add(dst_offset) };
    let ring_ptr = ring.f32_const(OP)?;
    let pos_ptr = unsafe { step_meta.i32_const(OP)?.add(pos_slot) };
    // SAFETY: buffers validated above and stream is live.
    check(
        unsafe {
            ffi::mantleCudaMtpCopyFRnnDev(
                dst_ptr,
                ring_ptr,
                pos_ptr,
                ring_len_c,
                hidden_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies one gated RNN step of the Inkling MTP Markov head on device:
/// `state = sigmoid(j0) * state + (1 - sigmoid(j0)) * tanh(j1)`, `markov = tanh(j2)`.
pub fn mtp_markov_step(
    cuda: &Cuda,
    joint: &DeviceBuffer,
    bias: &DeviceBuffer,
    state: &mut DeviceBuffer,
    markov: &mut DeviceBuffer,
    rank: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMtpMarkovStepF32";
    require_f32(OP, joint, 3 * rank, "joint")?;
    require_f32(OP, bias, 3 * rank, "bias")?;
    require_f32(OP, state, rank, "state")?;
    require_f32(OP, markov, rank, "markov")?;
    let rank_c = dim(OP, "rank", rank)?;
    let joint_ptr = joint.f32_const(OP)?;
    let bias_ptr = bias.f32_const(OP)?;
    let state_ptr = state.f32_ptr(OP)?;
    let markov_ptr = markov.f32_ptr(OP)?;
    // SAFETY: buffers validated above and stream is live.
    check(
        unsafe {
            ffi::mantleCudaMtpMarkovStepF32(
                joint_ptr,
                bias_ptr,
                state_ptr,
                markov_ptr,
                rank_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Computes `out[i] = h_row[i] + delta_h[i] + bias[i]` for `hidden` floats.
pub fn mtp_add_hidden(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    h_row: &DeviceBuffer,
    h_row_offset: usize,
    delta_h: &DeviceBuffer,
    bias: &DeviceBuffer,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaMtpAddHiddenF32";
    require_f32(OP, out, hidden, "out")?;
    require_f32(OP, h_row, h_row_offset + hidden, "h_row")?;
    require_f32(OP, delta_h, hidden, "delta_h")?;
    require_f32(OP, bias, hidden, "bias")?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: h_row_offset + hidden <= h_row.len() validated above.
    let h_ptr = unsafe { h_row.f32_const(OP)?.add(h_row_offset) };
    let dh_ptr = delta_h.f32_const(OP)?;
    let bias_ptr = bias.f32_const(OP)?;
    // SAFETY: buffers validated above and stream is live.
    check(
        unsafe {
            ffi::mantleCudaMtpAddHiddenF32(out_ptr, h_ptr, dh_ptr, bias_ptr, hidden_c, cuda.stream)
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::{apply_rope_rows, apply_rope_rows_dev};

    #[test]
    fn mtp_dev_pos_kernels_match_host_pos_bit_for_bit() {
        let _guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };

        let n_rows = 3usize;
        let n_head = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let half = head_dim / 2;
        let kv_stride = kv_heads * head_dim;
        let cache_len = 8usize;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let x_init: Vec<f32> = (0..(n_rows * n_head * head_dim))
            .map(|i| ((i * 17) % 97) as f32 * 0.03 - 1.4)
            .collect();
        let k_blk: Vec<f32> = (0..(n_rows * kv_stride))
            .map(|i| ((i * 13) % 89) as f32 * 0.02 - 0.9)
            .collect();
        let v_blk: Vec<f32> = (0..(n_rows * kv_stride))
            .map(|i| ((i * 23) % 83) as f32 * 0.025 - 1.0)
            .collect();
        let cache_k: Vec<u16> = (0..(cache_len * kv_stride))
            .map(|i| mcf::float32_to_fp16((((i * 7) % 61) as f32) * 0.03 - 0.9))
            .collect();
        let cache_v: Vec<u16> = (0..(cache_len * kv_stride))
            .map(|i| mcf::float32_to_fp16((((i * 11) % 53) as f32) * 0.03 - 0.8))
            .collect();
        let inv_freq_host: Vec<f64> = (0..half)
            .map(|i| 1.0 / 10_000.0f64.powf((2 * i) as f64 / head_dim as f64))
            .collect();

        let inv_freq = cuda.alloc_from_f64(&inv_freq_host).expect("inv_freq");
        let k_blk_dev = cuda.alloc_from(&k_blk).expect("k_blk");
        let v_blk_dev = cuda.alloc_from(&v_blk).expect("v_blk");
        let cache_k_dev = cuda.alloc_f16(cache_k.len()).expect("cache_k");
        cache_k_dev.upload_u16(&cuda, &cache_k).expect("ul cache_k");
        let cache_v_dev = cuda.alloc_f16(cache_v.len()).expect("cache_v");
        cache_v_dev.upload_u16(&cuda, &cache_v).expect("ul cache_v");
        let meta = cuda.alloc_i32(3).expect("meta");

        // 1. RoPE rows dev vs host pos.
        for pos in [1usize, 5, 19] {
            let mut x_host = cuda.alloc_from(&x_init).expect("x_host");
            let mut x_dev = cuda.alloc_from(&x_init).expect("x_dev");
            meta.upload_i32(&cuda, &[0, pos as i32, pos as i32])
                .expect("upload meta");
            apply_rope_rows(
                &cuda,
                &mut x_host,
                &inv_freq,
                pos as i32,
                1.0,
                head_dim,
                half,
                n_head,
                n_rows,
            )
            .expect("host rope");
            apply_rope_rows_dev(
                &cuda, &mut x_dev, &inv_freq, &meta, 1, 1.0, head_dim, half, n_head, n_rows,
            )
            .expect("dev rope");
            let mut got_host = vec![0.0f32; x_init.len()];
            let mut got_dev = vec![0.0f32; x_init.len()];
            x_host.download(&cuda, &mut got_host).expect("dl host");
            x_dev.download(&cuda, &mut got_dev).expect("dl dev");
            let got_bits: Vec<u32> = got_dev.iter().copied().map(f32::to_bits).collect();
            let want_bits: Vec<u32> = got_host.iter().copied().map(f32::to_bits).collect();
            assert_eq!(got_bits, want_bits, "rope mismatch at pos={pos}");

            // Wrong position must diverge.
            let mut x_wrong = cuda.alloc_from(&x_init).expect("x_wrong");
            apply_rope_rows(
                &cuda,
                &mut x_wrong,
                &inv_freq,
                (pos + 1) as i32,
                1.0,
                head_dim,
                half,
                n_head,
                n_rows,
            )
            .expect("wrong rope");
            let mut got_wrong = vec![0.0f32; x_init.len()];
            x_wrong.download(&cuda, &mut got_wrong).expect("dl wrong");
            let wrong_diff = got_dev
                .iter()
                .zip(&got_wrong)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                wrong_diff > 1e-2,
                "rope discrimination failed at pos={pos}: {wrong_diff}"
            );
        }

        // 2. MTP block attention dev vs host pos (both full and windowed).
        let q_dev = cuda.alloc_from(&x_init).expect("q_dev");
        let mut out_host = cuda.alloc_f32(x_init.len()).expect("out_host");
        let mut out_dev = cuda.alloc_f32(x_init.len()).expect("out_dev");
        let mut out_wrong = cuda.alloc_f32(x_init.len()).expect("out_wrong");
        for (pos, window) in [(1usize, 0usize), (5, 0), (10, 4)] {
            meta.upload_i32(&cuda, &[0, pos as i32, pos as i32])
                .expect("upload meta");
            attention_mtp_block_f16(
                &cuda,
                &q_dev,
                &k_blk_dev,
                &v_blk_dev,
                &cache_k_dev,
                &cache_v_dev,
                &mut out_host,
                n_rows,
                pos,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                scale,
                window,
            )
            .expect("host attn");
            attention_mtp_block_f16_dev(
                &cuda,
                &q_dev,
                &k_blk_dev,
                &v_blk_dev,
                &cache_k_dev,
                &cache_v_dev,
                &mut out_dev,
                n_rows,
                &meta,
                1,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                scale,
                window,
            )
            .expect("dev attn");
            attention_mtp_block_f16(
                &cuda,
                &q_dev,
                &k_blk_dev,
                &v_blk_dev,
                &cache_k_dev,
                &cache_v_dev,
                &mut out_wrong,
                n_rows,
                pos + 1,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                scale,
                window,
            )
            .expect("wrong attn");
            let mut got_host = vec![0.0f32; x_init.len()];
            let mut got_dev = vec![0.0f32; x_init.len()];
            let mut got_wrong = vec![0.0f32; x_init.len()];
            out_host.download(&cuda, &mut got_host).expect("dl host");
            out_dev.download(&cuda, &mut got_dev).expect("dl dev");
            out_wrong.download(&cuda, &mut got_wrong).expect("dl wrong");
            let got_bits: Vec<u32> = got_dev.iter().copied().map(f32::to_bits).collect();
            let want_bits: Vec<u32> = got_host.iter().copied().map(f32::to_bits).collect();
            assert_eq!(
                got_bits, want_bits,
                "attn mismatch at pos={pos}, window={window}"
            );
            let wrong_diff = got_dev
                .iter()
                .zip(&got_wrong)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                wrong_diff > 1e-4,
                "attn discrimination failed at pos={pos}: {wrong_diff}"
            );
        }

        // 3. Ring copy dev kernel across wraparound positions.
        let ring_len = 5usize;
        let hidden = 32usize;
        let ring_host: Vec<f32> = (0..(ring_len * hidden)).map(|i| i as f32 + 1.0).collect();
        let ring_dev = cuda.alloc_from(&ring_host).expect("ring_dev");
        let mut dst = cuda.alloc_f32(2 * hidden).expect("dst");
        for pos in [1usize, 5, 6, 12] {
            meta.upload_i32(&cuda, &[0, pos as i32, 0])
                .expect("upload meta");
            mtp_copy_f_rnn_dev(
                &cuda, &mut dst, hidden, &ring_dev, &meta, 1, ring_len, hidden,
            )
            .expect("copy f_rnn");
            let mut got = vec![0.0f32; 2 * hidden];
            dst.download(&cuda, &mut got).expect("dl dst");
            let slot = (pos - 1) % ring_len;
            assert_eq!(
                &got[hidden..],
                &ring_host[slot * hidden..(slot + 1) * hidden],
                "ring copy mismatch at pos={pos}"
            );
        }
    }
}
