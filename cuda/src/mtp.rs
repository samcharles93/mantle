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
