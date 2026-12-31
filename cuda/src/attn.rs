//! Fused attention: RoPE, KV-cache stores, decode attention and prefill.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim, require, require_typed};

pub(crate) fn require_f16(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    require_typed(operation, buffer, needed, DType::F16, name, "an f16 buffer")
}

fn require_i8(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    require_typed(operation, buffer, needed, DType::I8, name, "an i8 buffer")
}

fn require_u8(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    require_typed(operation, buffer, needed, DType::U8, name, "a u8 buffer")
}

fn check_fp4_head_dim(operation: &'static str, head_dim: usize) -> Result<i32, CudaError> {
    if !matches!(head_dim, 32 | 64 | 128 | 256 | 512) {
        return Err(CudaError::invalid(
            operation,
            format!("FP4 KV requires head_dim in {{32, 64, 128, 256, 512}}, got {head_dim}"),
        ));
    }
    dim(operation, "head_dim", head_dim)
}

fn store_fp4_layout(
    operation: &'static str,
    q_cache: &DeviceBuffer,
    scales: &DeviceBuffer,
    cache_pos: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    if !kv_stride.is_multiple_of(16) {
        return Err(CudaError::invalid(
            operation,
            format!("FP4 KV requires kv_stride ({kv_stride}) to be a multiple of 16"),
        ));
    }
    let row_bytes = kv_stride / 2;
    let row_scales = kv_stride / 16;
    let q_need = cache_pos
        .checked_add(1)
        .and_then(|rows| rows.checked_mul(row_bytes))
        .ok_or_else(|| CudaError::invalid(operation, "FP4 cache offset overflows"))?;
    let s_need = cache_pos
        .checked_add(1)
        .and_then(|rows| rows.checked_mul(row_scales))
        .ok_or_else(|| CudaError::invalid(operation, "FP4 scale offset overflows"))?;
    require_u8(operation, q_cache, q_need, "fp4_cache")?;
    require_u8(operation, scales, s_need, "fp4_scales")
}

pub(crate) fn require_f32(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    require_typed(operation, buffer, needed, DType::F32, name, "an f32 buffer")
}

fn check_rope_dims(
    operation: &'static str,
    head_dim: usize,
    half: usize,
    n_heads: usize,
) -> Result<(i32, i32, i32), CudaError> {
    let head_dim_cuda = dim(operation, "head_dim", head_dim)?;
    let half_cuda = dim(operation, "half", half)?;
    let n_heads_cuda = dim(operation, "n_heads", n_heads)?;
    if half * 2 > head_dim {
        return Err(CudaError::invalid(
            operation,
            format!("half * 2 ({}) exceeds head_dim ({head_dim})", half * 2),
        ));
    }
    Ok((head_dim_cuda, half_cuda, n_heads_cuda))
}

/// Applies RoPE in place to one `[n_heads, head_dim]` tensor.
///
/// `inv_freq` is an `f64` table, the same one the CPU path uses. The kernel
/// keeps the position-times-frequency angle and its range reduction in `f64`,
/// so the rotation matches the CPU at any position. Passing an `f32` table is
/// refused rather than silently narrowed.
pub fn apply_rope_inplace(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    inv_freq: &DeviceBuffer,
    pos: i32,
    attn_scale: f32,
    head_dim: usize,
    half: usize,
    n_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaApplyRoPEInplaceF32";
    if pos < 0 {
        return Err(CudaError::invalid(OP, "pos must be non-negative"));
    }
    let (head_dim_cuda, half_cuda, n_heads_cuda) = check_rope_dims(OP, head_dim, half, n_heads)?;
    require(OP, x, n_heads * head_dim, "x")?;
    require(OP, inv_freq, half, "inv_freq")?;
    let x_ptr = x.f32_ptr(OP)?;
    let inv_ptr = inv_freq.f64_const(OP)?;
    // SAFETY: x covers n_heads*head_dim f32 elements, inv_freq covers half,
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaApplyRoPEInplaceF32(
                x_ptr,
                inv_ptr,
                pos,
                attn_scale,
                head_dim_cuda,
                half_cuda,
                n_heads_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies RoPE in place to both a Q tensor and a K tensor in one launch.
///
/// See [`apply_rope_inplace`] for the `f64` table and the angle precision.
pub fn apply_rope_pair(
    cuda: &Cuda,
    x_q: &mut DeviceBuffer,
    x_k: &mut DeviceBuffer,
    inv_freq: &DeviceBuffer,
    pos: i32,
    attn_scale: f32,
    head_dim: usize,
    half: usize,
    n_heads_q: usize,
    n_heads_k: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaApplyRoPEPairF32";
    if pos < 0 {
        return Err(CudaError::invalid(OP, "pos must be non-negative"));
    }
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let half_cuda = dim(OP, "half", half)?;
    let n_heads_q_cuda = dim(OP, "n_heads_q", n_heads_q)?;
    let n_heads_k_cuda = dim(OP, "n_heads_k", n_heads_k)?;
    if half * 2 > head_dim {
        return Err(CudaError::invalid(
            OP,
            format!("half * 2 ({}) exceeds head_dim ({head_dim})", half * 2),
        ));
    }
    require(OP, x_q, n_heads_q * head_dim, "x_q")?;
    require(OP, x_k, n_heads_k * head_dim, "x_k")?;
    require(OP, inv_freq, half, "inv_freq")?;
    let q_ptr = x_q.f32_ptr(OP)?;
    let k_ptr = x_k.f32_ptr(OP)?;
    let inv_ptr = inv_freq.f64_const(OP)?;
    // SAFETY: Q and K cover their head-major f32 lengths, inv_freq covers
    // half, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaApplyRoPEPairF32(
                q_ptr,
                k_ptr,
                inv_ptr,
                pos,
                attn_scale,
                head_dim_cuda,
                half_cuda,
                n_heads_q_cuda,
                n_heads_k_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies RoPE to `n_rows` consecutive `[n_heads, head_dim]` rows.
///
/// See [`apply_rope_inplace`] for the `f64` table and the angle precision.
pub fn apply_rope_rows(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    inv_freq: &DeviceBuffer,
    start_pos: i32,
    attn_scale: f32,
    head_dim: usize,
    half: usize,
    n_heads: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaApplyRoPERowsF32";
    if start_pos < 0 {
        return Err(CudaError::invalid(OP, "start_pos must be non-negative"));
    }
    let (head_dim_cuda, half_cuda, n_heads_cuda) = check_rope_dims(OP, head_dim, half, n_heads)?;
    let n_rows_cuda = dim(OP, "n_rows", n_rows)?;
    let total = n_rows
        .checked_mul(n_heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * n_heads * head_dim overflows"))?;
    require(OP, x, total, "x")?;
    require(OP, inv_freq, half, "inv_freq")?;
    let x_ptr = x.f32_ptr(OP)?;
    let inv_ptr = inv_freq.f64_const(OP)?;
    // SAFETY: x covers n_rows*n_heads*head_dim f32 elements, inv_freq covers
    // half, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaApplyRoPERowsF32(
                x_ptr,
                inv_ptr,
                start_pos,
                attn_scale,
                head_dim_cuda,
                half_cuda,
                n_heads_cuda,
                n_rows_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies RoPE to `n_rows` consecutive `[n_heads, head_dim]` rows, reading
/// `start_pos` from `step_meta[pos_slot]` on device so a CUDA graph captures it.
#[allow(clippy::too_many_arguments)]
pub fn apply_rope_rows_dev(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    inv_freq: &DeviceBuffer,
    step_meta: &DeviceBuffer,
    pos_slot: usize,
    attn_scale: f32,
    head_dim: usize,
    half: usize,
    n_heads: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaApplyRoPERowsF32Dev";
    let (head_dim_cuda, half_cuda, n_heads_cuda) = check_rope_dims(OP, head_dim, half, n_heads)?;
    let n_rows_cuda = dim(OP, "n_rows", n_rows)?;
    let total = n_rows
        .checked_mul(n_heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * n_heads * head_dim overflows"))?;
    require(OP, x, total, "x")?;
    require(OP, inv_freq, half, "inv_freq")?;
    if step_meta.len() <= pos_slot {
        return Err(CudaError::invalid(
            OP,
            format!("step_meta len {} <= pos_slot {pos_slot}", step_meta.len()),
        ));
    }
    let x_ptr = x.f32_ptr(OP)?;
    let inv_ptr = inv_freq.f64_const(OP)?;
    // SAFETY: pos_slot < step_meta.len() checked above; x covers n_rows*n_heads*head_dim.
    let pos_ptr = unsafe { step_meta.i32_const(OP)?.add(pos_slot) };
    // SAFETY: buffers validated above and stream is live.
    check(
        unsafe {
            ffi::mantleCudaApplyRoPERowsF32Dev(
                x_ptr,
                inv_ptr,
                pos_ptr,
                attn_scale,
                head_dim_cuda,
                half_cuda,
                n_heads_cuda,
                n_rows_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies 3D MRoPE to `n_rows` consecutive `[n_heads, head_dim]` rows.
///
/// `inv_freq` is `f64` with length `half`, `pos_thw` is `i32` with length at
/// least `n_rows * 3` (`[t, h, w]` per row), and `axis_map` is `i32` with
/// length at least `half` selecting axis `0`, `1`, or `2` per pair. Elements in
/// `[2 * half, head_dim)` are left untouched.
pub fn apply_mrope_rows(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    inv_freq: &DeviceBuffer,
    pos_thw: &DeviceBuffer,
    axis_map: &DeviceBuffer,
    attn_scale: f32,
    head_dim: usize,
    half: usize,
    n_heads: usize,
    n_rows: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaApplyMRoPERowsF32";
    let (head_dim_cuda, half_cuda, n_heads_cuda) = check_rope_dims(OP, head_dim, half, n_heads)?;
    if n_heads > 65535 {
        return Err(CudaError::invalid(
            OP,
            "n_heads exceeds grid limit of 65535",
        ));
    }
    let n_rows_cuda = dim(OP, "n_rows", n_rows)?;
    let total = n_rows
        .checked_mul(n_heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * n_heads * head_dim overflows"))?;
    let pos_len = n_rows
        .checked_mul(3)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * 3 overflows"))?;
    require_f32(OP, x, total, "x")?;
    require(OP, inv_freq, half, "inv_freq")?;
    crate::vision::require_i32(OP, pos_thw, pos_len, "pos_thw")?;
    crate::vision::require_i32(OP, axis_map, half, "axis_map")?;
    let x_ptr = x.f32_ptr(OP)?;
    let inv_ptr = inv_freq.f64_const(OP)?;
    let pos_ptr = pos_thw.i32_const(OP)?;
    let axis_ptr = axis_map.i32_const(OP)?;
    // SAFETY: x, inv_freq, pos_thw, and axis_map cover their validated shapes
    // and dtypes, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaApplyMRoPERowsF32(
                x_ptr,
                inv_ptr,
                pos_ptr,
                axis_ptr,
                attn_scale,
                head_dim_cuda,
                half_cuda,
                n_heads_cuda,
                n_rows_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Converts one `f32` row to `f16` at `cache_pos * kv_stride`.
pub fn store_kv_f16_row(
    cuda: &Cuda,
    cache: &mut DeviceBuffer,
    src: &DeviceBuffer,
    cache_pos: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVF16Row";
    let offset = cache_pos
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "cache_pos * kv_stride overflows"))?;
    require_f16(OP, cache, offset + kv_stride, "cache")?;
    require_f32(OP, src, kv_stride, "src")?;
    let cache_pos_cuda = crate::count(OP, "cache_pos", cache_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let cache_ptr = cache.u16_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: cache covers (cache_pos+1)*kv_stride f16 elements, src covers
    // kv_stride f32 elements, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaStoreKVF16Row(
                cache_ptr,
                src_ptr,
                cache_pos_cuda,
                kv_stride_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Converts rows `row0..n_rows` of K and V to `f16` in one launch.
///
/// This is the store half of [`attention_prefill_f16`], and it must be issued
/// **after** it on the same stream: the attention launch reads the chunk's own
/// positions from the caller's f32 rows and every older position from the
/// cache, so a chunk longer than the ring needs no per-row interleaving. Only
/// the last `modulo_len` rows are stored when the chunk is longer than that;
/// the earlier ones would be overwritten within the same chunk anyway.
pub fn store_kv_f16_rows(
    cuda: &Cuda,
    cache_k: &mut DeviceBuffer,
    cache_v: &mut DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    start_pos: usize,
    row0: usize,
    n_rows: usize,
    kv_stride: usize,
    modulo_len: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVF16Rows";
    if n_rows <= row0 || n_rows - row0 > modulo_len {
        return Err(CudaError::invalid(
            OP,
            format!("invalid rows: row0={row0}, n_rows={n_rows}, modulo_len={modulo_len}"),
        ));
    }
    let cache_elems = modulo_len
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "modulo_len * kv_stride overflows"))?;
    let row_elems = n_rows
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * kv_stride overflows"))?;
    require_f16(OP, cache_k, cache_elems, "cache_k")?;
    require_f16(OP, cache_v, cache_elems, "cache_v")?;
    require_f32(OP, k, row_elems, "k")?;
    require_f32(OP, v, row_elems, "v")?;
    let start_pos_cuda = crate::count(OP, "start_pos", start_pos)?;
    let row0_cuda = crate::count(OP, "row0", row0)?;
    let n_rows_cuda = dim(OP, "n_rows", n_rows)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let modulo_cuda = dim(OP, "modulo_len", modulo_len)?;
    let cache_k_ptr = cache_k.u16_ptr(OP)?;
    let cache_v_ptr = cache_v.u16_ptr(OP)?;
    let k_ptr = k.f32_const(OP)?;
    let v_ptr = v.f32_const(OP)?;
    // SAFETY: both caches cover modulo_len*kv_stride f16 elements, K/V cover
    // n_rows*kv_stride f32 elements, no two rows collide, and the stream is
    // live.
    check(
        unsafe {
            ffi::mantleCudaStoreKVF16Rows(
                cache_k_ptr,
                cache_v_ptr,
                k_ptr,
                v_ptr,
                start_pos_cuda,
                row0_cuda,
                n_rows_cuda,
                kv_stride_cuda,
                modulo_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Absmax-quantizes one `f32` row to int8, one scale per 32-element block.
///
/// A block scale per 32 elements rather than one per row, so a single loud
/// head cannot flatten the dynamic range of the heads stored beside it. The
/// scale strip keeps its shape (`blocks_per_row` per row), so the cache layout
/// is unchanged and only the values in it differ.
pub fn store_kv_q8_row_broadcast(
    cuda: &Cuda,
    q_cache: &mut DeviceBuffer,
    scales: &mut DeviceBuffer,
    src: &DeviceBuffer,
    cache_pos: usize,
    kv_stride: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVQ8RowBroadcast";
    store_q8_layout(OP, q_cache, scales, cache_pos, kv_stride, blocks_per_row)?;
    require_f32(OP, src, kv_stride, "src")?;
    let cache_pos_cuda = crate::count(OP, "cache_pos", cache_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let q_ptr = q_cache.i8_ptr(OP)?;
    let scales_ptr = scales.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: cache/scales cover the row, src covers kv_stride f32 elements,
    // and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaStoreKVQ8RowBroadcast(
                q_ptr,
                scales_ptr,
                src_ptr,
                cache_pos_cuda,
                kv_stride_cuda,
                bpr_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

fn store_q8_layout(
    operation: &'static str,
    q_cache: &DeviceBuffer,
    scales: &DeviceBuffer,
    cache_pos: usize,
    kv_stride: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    if blocks_per_row * 32 < kv_stride {
        return Err(CudaError::invalid(
            operation,
            "blocks_per_row * 32 must cover kv_stride",
        ));
    }
    let q_offset = cache_pos
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(operation, "cache_pos * kv_stride overflows"))?;
    let scale_offset = cache_pos
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(operation, "cache_pos * blocks_per_row overflows"))?;
    require_i8(operation, q_cache, q_offset + kv_stride, "q_cache")?;
    require_f32(operation, scales, scale_offset + blocks_per_row, "scales")
}

fn store_kv_pairs_f16_inner(
    cuda: &Cuda,
    k_cache: &mut DeviceBuffer,
    v_cache: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    cache_pos: Option<usize>,
    dev_meta: Option<(&DeviceBuffer, usize)>,
    kv_stride: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVPairsF16";
    let check_len = match (cache_pos, dev_meta) {
        (Some(pos), None) => pos
            .checked_mul(kv_stride)
            .and_then(|value| value.checked_add(kv_stride))
            .ok_or_else(|| CudaError::invalid(OP, "cache offset overflows"))?,
        (None, Some((_, cache_len))) => cache_len
            .checked_mul(kv_stride)
            .ok_or_else(|| CudaError::invalid(OP, "cache length overflows"))?,
        _ => return Err(CudaError::invalid(OP, "invalid cache_pos selector")),
    };
    require_f16(OP, k_cache, check_len, "k_cache")?;
    require_f16(OP, v_cache, check_len, "v_cache")?;
    require_f32(OP, k_src, kv_stride, "k_src")?;
    require_f32(OP, v_src, kv_stride, "v_src")?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let k_cache_ptr = k_cache.u16_ptr(OP)?;
    let v_cache_ptr = v_cache.u16_ptr(OP)?;
    let k_src_ptr = k_src.f32_const(OP)?;
    let v_src_ptr = v_src.f32_const(OP)?;
    let status = match (cache_pos, dev_meta) {
        (None, Some((step_meta, cache_len))) => {
            let pos_ptr = step_meta.i32_const_at(OP, 1)?;
            let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
            // SAFETY: caches cover `cache_len * kv_stride`, sources cover
            // `kv_stride`, `pos_ptr` points into live `step_meta`, and stream is live.
            unsafe {
                ffi::mantleCudaStoreKVPairsF16Dev(
                    k_cache_ptr,
                    v_cache_ptr,
                    k_src_ptr,
                    v_src_ptr,
                    pos_ptr,
                    cache_len_cuda,
                    kv_stride_cuda,
                    cuda.stream,
                )
            }
        }
        (Some(pos), None) => {
            let cache_pos_cuda = crate::count(OP, "cache_pos", pos)?;
            // SAFETY: both caches cover the destination row, both sources cover
            // kv_stride f32 elements, and the stream is live.
            unsafe {
                ffi::mantleCudaStoreKVPairsF16(
                    k_cache_ptr,
                    v_cache_ptr,
                    k_src_ptr,
                    v_src_ptr,
                    cache_pos_cuda,
                    kv_stride_cuda,
                    cuda.stream,
                )
            }
        }
        _ => unreachable!(),
    };
    check(status, OP)
}

/// Converts a K/V pair to `f16` at `cache_pos` in one launch.
pub fn store_kv_pairs_f16(
    cuda: &Cuda,
    k_cache: &mut DeviceBuffer,
    v_cache: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    cache_pos: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    store_kv_pairs_f16_inner(
        cuda,
        k_cache,
        v_cache,
        k_src,
        v_src,
        Some(cache_pos),
        None,
        kv_stride,
    )
}

/// Converts a K/V pair to `f16` at `step_meta[1] % cache_len` for whole-token
/// CUDA graph capture.
#[allow(clippy::too_many_arguments)]
pub fn store_kv_pairs_f16_dev(
    cuda: &Cuda,
    k_cache: &mut DeviceBuffer,
    v_cache: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    step_meta: &DeviceBuffer,
    cache_len: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    store_kv_pairs_f16_inner(
        cuda,
        k_cache,
        v_cache,
        k_src,
        v_src,
        None,
        Some((step_meta, cache_len)),
        kv_stride,
    )
}

#[allow(clippy::too_many_arguments)]
fn store_kv_pairs_q8_inner(
    cuda: &Cuda,
    k_q8: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q8: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    cache_pos: Option<usize>,
    dev_meta: Option<(&DeviceBuffer, usize)>,
    kv_stride: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVPairsQ8RowBroadcast";
    let check_pos = match (cache_pos, dev_meta) {
        (Some(pos), None) => pos,
        (None, Some((_, cache_len))) => cache_len
            .checked_sub(1)
            .ok_or_else(|| CudaError::invalid(OP, "cache_len must be > 0"))?,
        _ => return Err(CudaError::invalid(OP, "invalid cache_pos selector")),
    };
    store_q8_layout(OP, k_q8, k_scales, check_pos, kv_stride, blocks_per_row)?;
    store_q8_layout(OP, v_q8, v_scales, check_pos, kv_stride, blocks_per_row)?;
    require_f32(OP, k_src, kv_stride, "k_src")?;
    require_f32(OP, v_src, kv_stride, "v_src")?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let k_q8_ptr = k_q8.i8_ptr(OP)?;
    let k_scales_ptr = k_scales.f32_ptr(OP)?;
    let v_q8_ptr = v_q8.i8_ptr(OP)?;
    let v_scales_ptr = v_scales.f32_ptr(OP)?;
    let k_src_ptr = k_src.f32_const(OP)?;
    let v_src_ptr = v_src.f32_const(OP)?;
    let status = match (cache_pos, dev_meta) {
        (None, Some((step_meta, cache_len))) => {
            let pos_ptr = step_meta.i32_const_at(OP, 1)?;
            let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
            // SAFETY: caches and scale strips cover `cache_len`, sources cover
            // `kv_stride`, `pos_ptr` points into live `step_meta`, and stream is live.
            unsafe {
                ffi::mantleCudaStoreKVPairsQ8RowBroadcastDev(
                    k_q8_ptr,
                    k_scales_ptr,
                    v_q8_ptr,
                    v_scales_ptr,
                    k_src_ptr,
                    v_src_ptr,
                    pos_ptr,
                    cache_len_cuda,
                    kv_stride_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        }
        (Some(pos), None) => {
            let cache_pos_cuda = crate::count(OP, "cache_pos", pos)?;
            // SAFETY: both caches and scale strips cover the row, both sources cover
            // kv_stride f32 elements, and the stream is live.
            unsafe {
                ffi::mantleCudaStoreKVPairsQ8RowBroadcast(
                    k_q8_ptr,
                    k_scales_ptr,
                    v_q8_ptr,
                    v_scales_ptr,
                    k_src_ptr,
                    v_src_ptr,
                    cache_pos_cuda,
                    kv_stride_cuda,
                    bpr_cuda,
                    cuda.stream,
                )
            }
        }
        _ => unreachable!(),
    };
    check(status, OP)
}

/// Absmax-quantizes a K/V pair to int8, one scale per 32-element block.
///
/// See [`store_kv_q8_row_broadcast`] for the block scale.
pub fn store_kv_pairs_q8_row_broadcast(
    cuda: &Cuda,
    k_q8: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q8: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    cache_pos: usize,
    kv_stride: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    store_kv_pairs_q8_inner(
        cuda,
        k_q8,
        k_scales,
        v_q8,
        v_scales,
        k_src,
        v_src,
        Some(cache_pos),
        None,
        kv_stride,
        blocks_per_row,
    )
}

/// Absmax-quantizes a K/V pair to int8 at `step_meta[1] % cache_len` for
/// whole-token CUDA graph capture.
#[allow(clippy::too_many_arguments)]
pub fn store_kv_pairs_q8_row_broadcast_dev(
    cuda: &Cuda,
    k_q8: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q8: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    step_meta: &DeviceBuffer,
    cache_len: usize,
    kv_stride: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    store_kv_pairs_q8_inner(
        cuda,
        k_q8,
        k_scales,
        v_q8,
        v_scales,
        k_src,
        v_src,
        None,
        Some((step_meta, cache_len)),
        kv_stride,
        blocks_per_row,
    )
}

/// Quantizes rows `row0..n_rows` of K and V into a q8 cache in one launch.
///
/// Each row is quantized exactly as [`store_kv_pairs_q8_row_broadcast`] does,
/// one scale per 32-element block, so the cache holds the same bytes as one
/// store per row. Row `r` lands in slot `(start_pos + r) % modulo_len`. This is
/// the store half of [`attention_prefill_q8`] and runs **before** it.
#[allow(clippy::too_many_arguments)]
pub fn store_kv_q8_rows(
    cuda: &Cuda,
    k_q8: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q8: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    start_pos: usize,
    row0: usize,
    n_rows: usize,
    kv_stride: usize,
    blocks_per_row: usize,
    modulo_len: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVQ8Rows";
    if n_rows <= row0 || n_rows - row0 > modulo_len {
        return Err(CudaError::invalid(
            OP,
            format!("invalid rows: row0={row0}, n_rows={n_rows}, modulo_len={modulo_len}"),
        ));
    }
    // The last slot's layout covers every slot below it.
    store_q8_layout(
        OP,
        k_q8,
        k_scales,
        modulo_len - 1,
        kv_stride,
        blocks_per_row,
    )?;
    store_q8_layout(
        OP,
        v_q8,
        v_scales,
        modulo_len - 1,
        kv_stride,
        blocks_per_row,
    )?;
    let row_elems = n_rows
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * kv_stride overflows"))?;
    require_f32(OP, k, row_elems, "k")?;
    require_f32(OP, v, row_elems, "v")?;
    let start_pos_cuda = crate::count(OP, "start_pos", start_pos)?;
    let row0_cuda = crate::count(OP, "row0", row0)?;
    let n_rows_cuda = dim(OP, "n_rows", n_rows)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let modulo_cuda = dim(OP, "modulo_len", modulo_len)?;
    let k_q8_ptr = k_q8.i8_ptr(OP)?;
    let k_scales_ptr = k_scales.f32_ptr(OP)?;
    let v_q8_ptr = v_q8.i8_ptr(OP)?;
    let v_scales_ptr = v_scales.f32_ptr(OP)?;
    let k_ptr = k.f32_const(OP)?;
    let v_ptr = v.f32_const(OP)?;
    // SAFETY: both caches and scale strips cover modulo_len rows, K/V cover
    // n_rows*kv_stride f32 elements, no two rows collide, and the stream is
    // live.
    check(
        unsafe {
            ffi::mantleCudaStoreKVQ8Rows(
                k_q8_ptr,
                k_scales_ptr,
                v_q8_ptr,
                v_scales_ptr,
                k_ptr,
                v_ptr,
                start_pos_cuda,
                row0_cuda,
                n_rows_cuda,
                kv_stride_cuda,
                bpr_cuda,
                modulo_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies the orthogonal per-head Hadamard rotation in place (`forward = true`:
/// `R(x) = H_d(D * x)`, `forward = false`: `R^T(x) = D * H_d(x)`) across
/// `n_heads_total` contiguous heads of width `head_dim`.
pub fn hadamard_heads(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    n_heads_total: usize,
    head_dim: usize,
    forward: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaHadamardHeadsF32";
    let head_dim_c = check_fp4_head_dim(OP, head_dim)?;
    let heads_c = dim(OP, "n_heads_total", n_heads_total)?;
    let elems = n_heads_total
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n_heads_total * head_dim overflows"))?;
    require_f32(OP, x, elems, "x")?;
    let x_ptr = x.f32_ptr(OP)?;
    check(
        unsafe {
            ffi::mantleCudaHadamardHeadsF32(
                x_ptr,
                heads_c,
                head_dim_c,
                i32::from(forward),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Inverse Hadamard rotation on `[n_head, head_dim]` attention output, fused
/// with optional sigmoid output gate and optional int8 Q8 quantization for `wo`.
pub fn hadamard_out_epilogue(
    cuda: &Cuda,
    attn: &mut DeviceBuffer,
    n_head: usize,
    head_dim: usize,
    epilogue: Option<AttentionOutEpilogue<'_>>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaHadamardOutEpilogueF32";
    let head_dim_c = check_fp4_head_dim(OP, head_dim)?;
    let n_head_c = dim(OP, "n_head", n_head)?;
    let q_elems = n_head
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n_head * head_dim overflows"))?;
    require_f32(OP, attn, q_elems, "attn")?;
    let (gate_ptr, xq_ptr, xs_ptr, gate_per_head) = match epilogue {
        Some(epi) => {
            let gate_ptr = match epi.gate {
                Some(g) => {
                    let need = if epi.per_head { n_head } else { q_elems };
                    require_f32(OP, g, need, "gate")?;
                    g.f32_const(OP)?
                }
                None => std::ptr::null(),
            };
            let (xq_ptr, xs_ptr) = match (epi.xq, epi.xs) {
                (Some(xq), Some(xs)) => {
                    require_i8(OP, xq, q_elems, "xq")?;
                    require_f32(OP, xs, q_elems / 32, "xs")?;
                    (xq.i8_ptr(OP)?, xs.f32_ptr(OP)?)
                }
                (None, None) => (std::ptr::null_mut(), std::ptr::null_mut()),
                _ => {
                    return Err(CudaError::invalid(
                        OP,
                        "xq and xs must both be present or both omitted",
                    ));
                }
            };
            (gate_ptr, xq_ptr, xs_ptr, i32::from(epi.per_head))
        }
        None => (
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        ),
    };
    let attn_ptr = attn.f32_ptr(OP)?;
    check(
        unsafe {
            ffi::mantleCudaHadamardOutEpilogueF32(
                attn_ptr,
                gate_ptr,
                xq_ptr,
                xs_ptr,
                n_head_c,
                head_dim_c,
                gate_per_head,
                cuda.stream,
            )
        },
        OP,
    )
}

#[allow(clippy::too_many_arguments)]
fn store_kv_pairs_fp4_inner(
    cuda: &Cuda,
    k_fp4: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_fp4: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    q_inplace: Option<(&mut DeviceBuffer, usize)>,
    cache_pos: Option<usize>,
    dev_meta: Option<(&DeviceBuffer, usize)>,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVPairsFp4";
    let check_pos = match (cache_pos, dev_meta) {
        (Some(pos), None) => pos,
        (None, Some((_, cache_len))) => cache_len
            .checked_sub(1)
            .ok_or_else(|| CudaError::invalid(OP, "cache_len must be > 0"))?,
        _ => return Err(CudaError::invalid(OP, "invalid cache_pos selector")),
    };
    let head_dim_c = check_fp4_head_dim(OP, head_dim)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let kv_stride_c = dim(OP, "kv_stride", kv_stride)?;
    if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            OP,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    store_fp4_layout(OP, k_fp4, k_scales, check_pos, kv_stride)?;
    store_fp4_layout(OP, v_fp4, v_scales, check_pos, kv_stride)?;
    require_f32(OP, k_src, kv_stride, "k_src")?;
    require_f32(OP, v_src, kv_stride, "v_src")?;
    let (q_ptr, n_head_q_c) = match q_inplace {
        Some((q_buf, n_head_q)) => {
            let q_elems = n_head_q
                .checked_mul(head_dim)
                .ok_or_else(|| CudaError::invalid(OP, "n_head_q * head_dim overflows"))?;
            require_f32(OP, q_buf, q_elems, "q_inplace")?;
            (q_buf.f32_ptr(OP)?, dim(OP, "n_head_q", n_head_q)?)
        }
        None => (std::ptr::null_mut(), 0),
    };
    let k_fp4_ptr = k_fp4.u8_ptr(OP)?;
    let k_scales_ptr = k_scales.u8_ptr(OP)?;
    let v_fp4_ptr = v_fp4.u8_ptr(OP)?;
    let v_scales_ptr = v_scales.u8_ptr(OP)?;
    let k_src_ptr = k_src.f32_const(OP)?;
    let v_src_ptr = v_src.f32_const(OP)?;
    let status = match (cache_pos, dev_meta) {
        (None, Some((step_meta, cache_len))) => {
            let pos_ptr = step_meta.i32_const_at(OP, 1)?;
            let cache_len_c = dim(OP, "cache_len", cache_len)?;
            unsafe {
                ffi::mantleCudaStoreKVPairsFp4Dev(
                    k_fp4_ptr,
                    k_scales_ptr,
                    v_fp4_ptr,
                    v_scales_ptr,
                    k_src_ptr,
                    v_src_ptr,
                    q_ptr,
                    pos_ptr,
                    cache_len_c,
                    kv_heads_c,
                    n_head_q_c,
                    head_dim_c,
                    kv_stride_c,
                    cuda.stream,
                )
            }
        }
        (Some(pos), None) => {
            let cache_pos_c = crate::count(OP, "cache_pos", pos)?;
            unsafe {
                ffi::mantleCudaStoreKVPairsFp4(
                    k_fp4_ptr,
                    k_scales_ptr,
                    v_fp4_ptr,
                    v_scales_ptr,
                    k_src_ptr,
                    v_src_ptr,
                    q_ptr,
                    cache_pos_c,
                    kv_heads_c,
                    n_head_q_c,
                    head_dim_c,
                    kv_stride_c,
                    cuda.stream,
                )
            }
        }
        _ => unreachable!(),
    };
    check(status, OP)
}

/// Hadamard-rotates and quantizes a single-token K/V pair to FP4 (E2M1 + E4M3
/// per-16 scales), optionally rotating `q_inplace` in the same launch.
#[allow(clippy::too_many_arguments)]
pub fn store_kv_pairs_fp4(
    cuda: &Cuda,
    k_fp4: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_fp4: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    q_inplace: Option<(&mut DeviceBuffer, usize)>,
    cache_pos: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    store_kv_pairs_fp4_inner(
        cuda,
        k_fp4,
        k_scales,
        v_fp4,
        v_scales,
        k_src,
        v_src,
        q_inplace,
        Some(cache_pos),
        None,
        kv_heads,
        head_dim,
        kv_stride,
    )
}

/// Device-position (`step_meta[1] % cache_len`) variant of [`store_kv_pairs_fp4`]
/// for whole-token CUDA graph capture.
#[allow(clippy::too_many_arguments)]
pub fn store_kv_pairs_fp4_dev(
    cuda: &Cuda,
    k_fp4: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_fp4: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k_src: &DeviceBuffer,
    v_src: &DeviceBuffer,
    q_inplace: Option<(&mut DeviceBuffer, usize)>,
    step_meta: &DeviceBuffer,
    cache_len: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    store_kv_pairs_fp4_inner(
        cuda,
        k_fp4,
        k_scales,
        v_fp4,
        v_scales,
        k_src,
        v_src,
        q_inplace,
        None,
        Some((step_meta, cache_len)),
        kv_heads,
        head_dim,
        kv_stride,
    )
}

/// Hadamard-rotates and quantizes rows `row0..n_rows` of K and V into an FP4
/// cache in one launch.
#[allow(clippy::too_many_arguments)]
pub fn store_kv_fp4_rows(
    cuda: &Cuda,
    k_fp4: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_fp4: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    start_pos: usize,
    row0: usize,
    n_rows: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    modulo_len: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaStoreKVFp4Rows";
    if n_rows <= row0 || n_rows - row0 > modulo_len {
        return Err(CudaError::invalid(
            OP,
            format!("invalid rows: row0={row0}, n_rows={n_rows}, modulo_len={modulo_len}"),
        ));
    }
    let head_dim_c = check_fp4_head_dim(OP, head_dim)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let kv_stride_c = dim(OP, "kv_stride", kv_stride)?;
    if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            OP,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    store_fp4_layout(OP, k_fp4, k_scales, modulo_len - 1, kv_stride)?;
    store_fp4_layout(OP, v_fp4, v_scales, modulo_len - 1, kv_stride)?;
    let row_elems = n_rows
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * kv_stride overflows"))?;
    require_f32(OP, k, row_elems, "k")?;
    require_f32(OP, v, row_elems, "v")?;
    let start_pos_c = crate::count(OP, "start_pos", start_pos)?;
    let row0_c = crate::count(OP, "row0", row0)?;
    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let modulo_c = dim(OP, "modulo_len", modulo_len)?;
    let k_fp4_ptr = k_fp4.u8_ptr(OP)?;
    let k_scales_ptr = k_scales.u8_ptr(OP)?;
    let v_fp4_ptr = v_fp4.u8_ptr(OP)?;
    let v_scales_ptr = v_scales.u8_ptr(OP)?;
    let k_ptr = k.f32_const(OP)?;
    let v_ptr = v.f32_const(OP)?;
    check(
        unsafe {
            ffi::mantleCudaStoreKVFp4Rows(
                k_fp4_ptr,
                k_scales_ptr,
                v_fp4_ptr,
                v_scales_ptr,
                k_ptr,
                v_ptr,
                start_pos_c,
                row0_c,
                n_rows_c,
                kv_heads_c,
                head_dim_c,
                kv_stride_c,
                modulo_c,
                cuda.stream,
            )
        },
        OP,
    )
}

struct ExciseDims {
    cut_start: i32,
    cut_end: i32,
    cur_len: i32,
    kv_heads: i32,
    head_dim: i32,
    half: i32,
    kv_stride: usize,
    inv_ptr: *const f64,
}

fn validate_excise_dims(
    op: &'static str,
    inv_freq: Option<&DeviceBuffer>,
    cut_start: usize,
    cut_end: usize,
    cur_len: usize,
    kv_heads: usize,
    head_dim: usize,
    half: usize,
) -> Result<ExciseDims, CudaError> {
    if cut_start >= cut_end || cut_end > cur_len {
        return Err(CudaError::invalid(
            op,
            format!("invalid range [{cut_start}, {cut_end}) for cur_len {cur_len}"),
        ));
    }
    let kv_stride = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(op, "kv_heads * head_dim overflows"))?;
    if half * 2 > head_dim {
        return Err(CudaError::invalid(op, "half * 2 exceeds head_dim"));
    }
    let inv_ptr = if half > 0 {
        let buf =
            inv_freq.ok_or_else(|| CudaError::invalid(op, "inv_freq required for half > 0"))?;
        if buf.dtype() != DType::F64 {
            return Err(CudaError::invalid(
                op,
                format!("inv_freq must be f64, got {:?}", buf.dtype()),
            ));
        }
        require(op, buf, half, "inv_freq")?;
        buf.f64_const(op)?
    } else {
        std::ptr::null()
    };
    Ok(ExciseDims {
        cut_start: crate::count(op, "cut_start", cut_start)?,
        cut_end: dim(op, "cut_end", cut_end)?,
        cur_len: dim(op, "cur_len", cur_len)?,
        kv_heads: dim(op, "kv_heads", kv_heads)?,
        head_dim: dim(op, "head_dim", head_dim)?,
        half: crate::count(op, "half", half)?,
        kv_stride,
        inv_ptr,
    })
}

/// Excises rows `[cut_start, cut_end)` from an `f16` KV cache of `cur_len` live
/// rows, compacting `[cut_end, cur_len)` down to `cut_start` and rotating tail
/// keys by `R(-(cut_end - cut_start))` when `inv_freq` is `Some` and `half > 0`.
pub fn excise_kv_f16(
    cuda: &Cuda,
    k_cache: &mut DeviceBuffer,
    v_cache: &mut DeviceBuffer,
    inv_freq: Option<&DeviceBuffer>,
    cut_start: usize,
    cut_end: usize,
    cur_len: usize,
    kv_heads: usize,
    head_dim: usize,
    half: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaExciseKVF16";
    let d = validate_excise_dims(
        OP, inv_freq, cut_start, cut_end, cur_len, kv_heads, head_dim, half,
    )?;
    let needed = cur_len
        .checked_mul(d.kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "cur_len * kv_stride overflows"))?;
    require_f16(OP, k_cache, needed, "k_cache")?;
    require_f16(OP, v_cache, needed, "v_cache")?;
    let k_ptr = k_cache.u16_ptr(OP)?;
    let v_ptr = v_cache.u16_ptr(OP)?;
    // SAFETY: k_cache and v_cache cover cur_len * kv_stride f16 elements,
    // inv_freq covers half f64 elements when half > 0, and chunks are disjoint.
    check(
        unsafe {
            ffi::mantleCudaExciseKVF16(
                k_ptr,
                v_ptr,
                d.inv_ptr,
                d.cut_start,
                d.cut_end,
                d.cur_len,
                d.kv_heads,
                d.head_dim,
                d.half,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Excises rows `[cut_start, cut_end)` from a per-32-block `q8` KV cache of
/// `cur_len` live rows, compacting `[cut_end, cur_len)` down to `cut_start`
/// and rotating tail keys by `R(-(cut_end - cut_start))` when `inv_freq` is
/// `Some` and `half > 0`.
pub fn excise_kv_q8(
    cuda: &Cuda,
    k_q8: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q8: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    inv_freq: Option<&DeviceBuffer>,
    cut_start: usize,
    cut_end: usize,
    cur_len: usize,
    kv_heads: usize,
    head_dim: usize,
    half: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaExciseKVQ8";
    let d = validate_excise_dims(
        OP, inv_freq, cut_start, cut_end, cur_len, kv_heads, head_dim, half,
    )?;
    if d.kv_stride * std::mem::size_of::<f32>() > 48 * 1024 {
        return Err(CudaError::invalid(
            OP,
            format!(
                "kv_stride ({}) exceeds 48 KiB shared-memory limit",
                d.kv_stride
            ),
        ));
    }
    store_q8_layout(OP, k_q8, k_scales, cur_len - 1, d.kv_stride, blocks_per_row)?;
    store_q8_layout(OP, v_q8, v_scales, cur_len - 1, d.kv_stride, blocks_per_row)?;
    let bpr_c = dim(OP, "blocks_per_row", blocks_per_row)?;
    let k_q8_ptr = k_q8.i8_ptr(OP)?;
    let k_scales_ptr = k_scales.f32_ptr(OP)?;
    let v_q8_ptr = v_q8.i8_ptr(OP)?;
    let v_scales_ptr = v_scales.f32_ptr(OP)?;
    // SAFETY: both Q8 caches and scale strips cover cur_len rows, inv_freq covers
    // half f64 elements when half > 0, and chunks are strictly disjoint.
    check(
        unsafe {
            ffi::mantleCudaExciseKVQ8(
                k_q8_ptr,
                k_scales_ptr,
                v_q8_ptr,
                v_scales_ptr,
                d.inv_ptr,
                d.cut_start,
                d.cut_end,
                d.cur_len,
                d.kv_heads,
                d.head_dim,
                d.half,
                bpr_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Exact FP32 attention over up to two contiguous key ranges `[r0_lo, r0_hi)`
/// and `[r1_lo, r1_hi)` per query row (stored in `ranges` as `4 * n` `i32`
/// values), used by single-pass D1 `set`/`state`/`prompt` full-attention layers.
#[allow(clippy::too_many_arguments)]
pub fn attention_ranges_f32(
    cuda: &Cuda,
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    ranges: &DeviceBuffer,
    n: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionRangesF32";
    if head_dim == 0 || head_dim > 512 || n_head == 0 || kv_heads == 0 || n == 0 {
        return Err(CudaError::invalid(
            OP,
            format!(
                "invalid dims: n={n}, n_head={n_head}, kv_heads={kv_heads}, head_dim={head_dim}"
            ),
        ));
    }
    let q_elems = n
        .checked_mul(n_head)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "q element count overflows"))?;
    let kv_elems = n
        .checked_mul(kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "kv element count overflows"))?;
    let range_elems = n
        .checked_mul(4)
        .ok_or_else(|| CudaError::invalid(OP, "range element count overflows"))?;
    require_f32(OP, q, q_elems, "q")?;
    require_f32(OP, k, kv_elems, "k")?;
    require_f32(OP, v, kv_elems, "v")?;
    require_f32(OP, out, q_elems, "out")?;
    ranges.require_len(range_elems, OP)?;
    let n_c = dim(OP, "n", n)?;
    let n_head_c = dim(OP, "n_head", n_head)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let q_ptr = q.f32_ptr(OP)?;
    let k_ptr = k.f32_ptr(OP)?;
    let v_ptr = v.f32_ptr(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let ranges_ptr = ranges.i32_ptr(OP)?;
    // SAFETY: all buffers were bounds- and dtype-checked above; `ranges` entries
    // are validated against `0..=n` by the caller (`pack_visible_ranges_i32`).
    check(
        unsafe {
            ffi::mantleCudaAttentionRangesF32(
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                ranges_ptr,
                n_c,
                n_head_c,
                kv_heads_c,
                head_dim_c,
                scale,
                softcap,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Whether the device runs [`attention_prefill_f16`] for this head layout.
pub fn attention_prefill_f16_supported(
    _cuda: &Cuda,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
) -> Result<bool, CudaError> {
    let head_dim_cuda = dim(
        "mantleCudaAttentionPrefillF16Supported",
        "head_dim",
        head_dim,
    )?;
    let n_head_cuda = dim("mantleCudaAttentionPrefillF16Supported", "n_head", n_head)?;
    let kv_heads_cuda = dim(
        "mantleCudaAttentionPrefillF16Supported",
        "kv_heads",
        kv_heads,
    )?;
    // SAFETY: the query only reads static values and the current device's
    // attributes.
    Ok(unsafe {
        ffi::mantleCudaAttentionPrefillF16Supported(head_dim_cuda, n_head_cuda, kv_heads_cuda) != 0
    })
}

fn check_attention_shape(
    operation: &'static str,
    q: &DeviceBuffer,
    out: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    n_rows: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
) -> Result<(), CudaError> {
    let q_elems = n_rows
        .checked_mul(n_head)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(operation, "query shape overflows"))?;
    let cache_elems = cache_len
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(operation, "cache_len * kv_stride overflows"))?;
    require_f32(operation, q, q_elems, "q")?;
    require_f32(operation, out, q_elems, "out")?;
    require_f16(operation, cache_k, cache_elems, "cache_k")?;
    require_f16(operation, cache_v, cache_elems, "cache_v")?;
    if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            operation,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    Ok(())
}

/// `prefillAttentionOK`'s ring half: refuse a chunk the ring cannot hold.
fn check_prefill_ring(
    operation: &'static str,
    n: usize,
    start_pos: usize,
    cache_len: usize,
    window: usize,
) -> Result<(), CudaError> {
    let no_wrap = start_pos.saturating_add(n) <= cache_len;
    let window_ring = window > 0 && window <= cache_len;
    if no_wrap || window_ring {
        return Ok(());
    }
    Err(CudaError::invalid(
        operation,
        format!(
            "chunk [{start_pos}, {}) does not fit cache_len {cache_len} and has no \
             sliding window inside it; store the chunk row by row instead",
            start_pos.saturating_add(n)
        ),
    ))
}

/// The additive terms of a sink-and-relative-bias attention layer (Inkling)
/// for the tiled prefill kernels. `Default` is a plain layer.
#[derive(Clone, Copy, Default)]
pub struct PrefillBias<'a> {
    /// `[n, n_head]` f32: a logit per row and head that joins the softmax
    /// denominator with no value.
    pub sinks: Option<&'a DeviceBuffer>,
    /// `(table, extent)`: `table` is `[n, n_head, extent]` f32 from
    /// [`rel_bias_table`]. Entry `dist` is added to the scaled score of the key
    /// `dist` positions before the query, before the softcap; keys further
    /// back get none.
    pub rel: Option<(&'a DeviceBuffer, usize)>,
}

impl PrefillBias<'_> {
    /// Number of relative-bias distances reachable by a causal prefill chunk
    /// covering positions `start_pos..start_pos + n` with optional sliding
    /// `window` (`0` means full causal attention).
    ///
    /// Every attended key has distance `0 <= dist < active_rel_extent`, so
    /// building [`rel_bias_table`] and passing [`PrefillBias::rel`] with this
    /// trimmed extent is bit-identical to using the full `extent`.
    #[must_use]
    pub fn active_rel_extent(extent: usize, start_pos: usize, n: usize, window: usize) -> usize {
        let mut reach = start_pos.saturating_add(n);
        if window > 0 {
            reach = reach.min(window);
        }
        extent.min(reach)
    }

    fn pointers(
        &self,
        operation: &'static str,
        n: usize,
        n_head: usize,
    ) -> Result<(*const f32, *const f32, i32), CudaError> {
        let rows = n
            .checked_mul(n_head)
            .ok_or_else(|| CudaError::invalid(operation, "n * n_head overflows"))?;
        let sinks = match self.sinks {
            Some(sinks) => {
                require_f32(operation, sinks, rows, "sinks")?;
                sinks.f32_const(operation)?
            }
            None => std::ptr::null(),
        };
        let (table, extent) = match self.rel {
            Some((table, extent)) => {
                let need = rows
                    .checked_mul(extent)
                    .ok_or_else(|| CudaError::invalid(operation, "bias table shape overflows"))?;
                require_f32(operation, table, need, "rel table")?;
                (
                    table.f32_const(operation)?,
                    dim(operation, "rel_extent", extent)?,
                )
            }
            None => (std::ptr::null(), 0),
        };
        Ok((sinks, table, extent))
    }
}

/// Fills `table` (`[n, n_head, extent]` f32) with the relative bias of every
/// key distance below `extent`: `states[row, head] . proj[dist]` over `d_rel`,
/// from `states` `[n, n_head, d_rel]` and the first `extent` rows of `proj`
/// (`[>= extent, d_rel]`). The tiled prefill kernels read it through
/// [`PrefillBias::rel`]; callers may trim `extent` with
/// [`PrefillBias::active_rel_extent`] to skip unreachable distances.
#[allow(clippy::too_many_arguments)]
pub fn rel_bias_table(
    cuda: &Cuda,
    states: &DeviceBuffer,
    proj: &DeviceBuffer,
    table: &mut DeviceBuffer,
    n: usize,
    n_head: usize,
    d_rel: usize,
    extent: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRelBiasTable";
    let rows = n
        .checked_mul(n_head)
        .ok_or_else(|| CudaError::invalid(OP, "n * n_head overflows"))?;
    let states_need = rows
        .checked_mul(d_rel)
        .ok_or_else(|| CudaError::invalid(OP, "states shape overflows"))?;
    let proj_need = extent
        .checked_mul(d_rel)
        .ok_or_else(|| CudaError::invalid(OP, "proj shape overflows"))?;
    let table_need = rows
        .checked_mul(extent)
        .ok_or_else(|| CudaError::invalid(OP, "table shape overflows"))?;
    require_f32(OP, states, states_need, "states")?;
    require_f32(OP, proj, proj_need, "proj")?;
    require_f32(OP, table, table_need, "table")?;
    let rows_cuda = dim(OP, "rows", rows)?;
    let d_rel_cuda = dim(OP, "d_rel", d_rel)?;
    let extent_cuda = dim(OP, "extent", extent)?;
    let states_ptr = states.f32_const(OP)?;
    let proj_ptr = proj.f32_const(OP)?;
    let table_ptr = table.f32_ptr(OP)?;
    // SAFETY: states, proj and table cover their checked shapes and the
    // stream is live.
    check(
        unsafe {
            ffi::mantleCudaRelBiasTable(
                states_ptr,
                proj_ptr,
                table_ptr,
                rows_cuda,
                d_rel_cuda,
                extent_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Prefill attention over an f16 KV cache.
///
/// `k_new`/`v_new` are the chunk's own `[n, kv_stride]` rows, or `None` for
/// shared-KV layers that read every position from the cache.
///
/// # Ordering
///
/// This launch reads positions below `start_pos` from the cache at slot
/// `t % cache_len` and the chunk's own positions from `k_new`/`v_new`; the
/// caller stores the chunk into the cache **after** it. That order is what lets
/// a chunk longer than a sliding-window ring run without per-row interleaving,
/// and it is why [`crate::attn::store_kv_f16_rows`] must not run first on the
/// same stream.
///
/// # Ring constraint
///
/// The launch is refused unless one of these holds, matching the reference
/// host's `prefillAttentionOK`:
///
/// * `start_pos + n <= cache_len`, so the chunk and every position it reads are
///   resident in their own slots; or
/// * `window > 0 && window <= cache_len`, a sliding window whose ring covers it.
///
/// Without one of them the chunk covers more positions than the ring can hold,
/// and the rows would read slots the sequential path had already overwritten.
/// A caller whose store ring is shorter than `cache_len` must also keep
/// `cache_len <= modulo_len`, as the reference host does.
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_f16(
    cuda: &Cuda,
    q: &DeviceBuffer,
    k_new: Option<&DeviceBuffer>,
    v_new: Option<&DeviceBuffer>,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    bias: PrefillBias<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionPrefillF16";
    if k_new.is_some() != v_new.is_some() {
        return Err(CudaError::invalid(
            OP,
            "k_new and v_new must both be present or both be absent",
        ));
    }
    check_attention_shape(
        OP, q, out, cache_k, cache_v, n, kv_stride, head_dim, n_head, kv_heads, cache_len,
    )?;
    if let (Some(k_new), Some(v_new)) = (k_new, v_new) {
        let row_elems = n
            .checked_mul(kv_stride)
            .ok_or_else(|| CudaError::invalid(OP, "n * kv_stride overflows"))?;
        require_f32(OP, k_new, row_elems, "k_new")?;
        require_f32(OP, v_new, row_elems, "v_new")?;
    }
    if !attention_prefill_f16_supported(cuda, head_dim, n_head, kv_heads)? {
        return Err(CudaError::invalid(
            OP,
            "head layout is not supported by the prefill kernel on this device",
        ));
    }
    check_prefill_ring(OP, n, start_pos, cache_len, window)?;
    let (sinks_ptr, rel_ptr, rel_extent) = bias.pointers(OP, n, n_head)?;
    let n_cuda = dim(OP, "n", n)?;
    let start_cuda = crate::count(OP, "start_pos", start_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let window_cuda = crate::count(OP, "window", window)?;
    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let cache_k_ptr = cache_k.u16_const(OP)?;
    let cache_v_ptr = cache_v.u16_const(OP)?;
    let k_ptr = match k_new {
        Some(buffer) => buffer.f32_const(OP)?,
        None => std::ptr::null(),
    };
    let v_ptr = match v_new {
        Some(buffer) => buffer.f32_const(OP)?,
        None => std::ptr::null(),
    };
    // SAFETY: query/output/caches cover their checked shapes, k_new/v_new are
    // both null or both cover n*kv_stride f32 elements, and the stream is
    // live.
    check(
        unsafe {
            ffi::mantleCudaAttentionPrefillF16(
                q_ptr,
                k_ptr,
                v_ptr,
                cache_k_ptr,
                cache_v_ptr,
                out_ptr,
                n_cuda,
                start_cuda,
                kv_stride_cuda,
                head_dim_cuda,
                n_head_cuda,
                kv_heads_cuda,
                cache_len_cuda,
                scale,
                softcap,
                window_cuda,
                sinks_ptr,
                rel_ptr,
                rel_extent,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Prefill attention over a q8 KV cache (int8 rows, one `f32` scale per 32
/// elements), on the same tiled kernels as [`attention_prefill_f16`] and under
/// the same layout gate, [`attention_prefill_f16_supported`].
///
/// # Ordering
///
/// Every position, the chunk's own included, is read from the cache, so the
/// caller stores the chunk with [`store_kv_q8_rows`] **before** this launch.
/// The chunk's rows are then attended as quantised, exactly as decode and the
/// row-at-a-time q8 path see them.
///
/// # Ring constraint
///
/// Storing first means a chunk that wraps the ring would overwrite keys its
/// own earlier rows still read, so the launch is refused unless
/// `start_pos + n <= cache_len`. [`attention_prefill_q8_ring`] covers a chunk
/// that wraps a sliding-window ring.
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_q8(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    k_scales: &DeviceBuffer,
    v_scales: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    bias: PrefillBias<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionPrefillQ8";
    if start_pos.saturating_add(n) > cache_len {
        return Err(CudaError::invalid(
            OP,
            format!(
                "chunk [{start_pos}, {}) does not fit cache_len {cache_len}; a q8 chunk \
                 is stored before it is attended, so it must not wrap the ring",
                start_pos.saturating_add(n)
            ),
        ));
    }
    let cache = Q8CacheView {
        k: cache_k,
        v: cache_v,
        k_scales,
        v_scales,
        cache_len,
        blocks_per_row,
    };
    launch_prefill_q8(
        cuda, q, None, &cache, out, n, start_pos, kv_stride, head_dim, n_head, kv_heads, scale,
        softcap, window, bias,
    )
}

/// Staging for [`attention_prefill_q8_ring`]: the chunk's rows quantised as a
/// store would quantise them, and the same rows expanded back to `f32`.
pub struct Q8ChunkStaging {
    k_q8: DeviceBuffer,
    k_scales: DeviceBuffer,
    v_q8: DeviceBuffer,
    v_scales: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
}

impl Q8ChunkStaging {
    /// Room for `rows` rows of up to `max_kv_stride` values.
    pub fn new(cuda: &Cuda, rows: usize, max_kv_stride: usize) -> Result<Self, CudaError> {
        const OP: &str = "Q8ChunkStaging::new";
        let elems = rows
            .checked_mul(max_kv_stride)
            .ok_or_else(|| CudaError::invalid(OP, "rows * max_kv_stride overflows"))?;
        let scales = rows * max_kv_stride.div_ceil(32);
        Ok(Self {
            k_q8: cuda.alloc_i8(elems)?,
            k_scales: cuda.alloc_f32(scales)?,
            v_q8: cuda.alloc_i8(elems)?,
            v_scales: cuda.alloc_f32(scales)?,
            k: cuda.alloc_f32(elems)?,
            v: cuda.alloc_f32(elems)?,
        })
    }
}

/// [`attention_prefill_q8`] for a chunk that wraps a sliding-window ring, where
/// storing first would overwrite keys the chunk's own earlier rows still read.
///
/// The chunk is quantised into `staging` with the store's own kernel and
/// expanded back to `f32`, so the tiled kernel stages exactly the f16 values it
/// would have read back from the cache. Older positions come from the cache,
/// and the chunk is stored only after the launch, as the f16 path does. The
/// cache ends holding the bytes a row-at-a-time store would leave.
///
/// Needs `window > 0 && window <= cache_len`, or a chunk that does not wrap.
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_q8_ring(
    cuda: &Cuda,
    q: &DeviceBuffer,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    cache_k: &mut DeviceBuffer,
    cache_v: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    staging: &mut Q8ChunkStaging,
    out: &mut DeviceBuffer,
    n: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    bias: PrefillBias<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDequantKVQ8Rows";
    check_prefill_ring(OP, n, start_pos, cache_len, window)?;
    let row_elems = n
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n * kv_stride overflows"))?;
    require_f32(OP, &staging.k, row_elems, "staging k")?;
    require_f32(OP, &staging.v, row_elems, "staging v")?;
    store_kv_q8_rows(
        cuda,
        &mut staging.k_q8,
        &mut staging.k_scales,
        &mut staging.v_q8,
        &mut staging.v_scales,
        k_new,
        v_new,
        0,
        0,
        n,
        kv_stride,
        blocks_per_row,
        n,
    )?;
    let n_cuda = dim(OP, "n", n)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let kq = staging.k_q8.i8_const(OP)?;
    let ks = staging.k_scales.f32_const(OP)?;
    let vq = staging.v_q8.i8_const(OP)?;
    let vs = staging.v_scales.f32_const(OP)?;
    let k_out = staging.k.f32_ptr(OP)?;
    let v_out = staging.v.f32_ptr(OP)?;
    // SAFETY: the store above checked that the staging q8 rows and scales
    // cover n rows of this layout, the f32 staging covers n * kv_stride, and
    // the stream is live.
    check(
        unsafe {
            ffi::mantleCudaDequantKVQ8Rows(
                kq,
                ks,
                vq,
                vs,
                k_out,
                v_out,
                n_cuda,
                kv_stride_cuda,
                bpr_cuda,
                cuda.stream,
            )
        },
        OP,
    )?;
    let cache = Q8CacheView {
        k: cache_k,
        v: cache_v,
        k_scales,
        v_scales,
        cache_len,
        blocks_per_row,
    };
    launch_prefill_q8(
        cuda,
        q,
        Some((&staging.k, &staging.v)),
        &cache,
        out,
        n,
        start_pos,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        scale,
        softcap,
        window,
        bias,
    )?;
    // Rows the ring cannot hold are overwritten by later rows of the chunk.
    store_kv_q8_rows(
        cuda,
        cache_k,
        k_scales,
        cache_v,
        v_scales,
        k_new,
        v_new,
        start_pos,
        n.saturating_sub(cache_len),
        n,
        kv_stride,
        blocks_per_row,
        cache_len,
    )
}

/// A q8 cache as the prefill kernel reads it.
struct Q8CacheView<'a> {
    k: &'a DeviceBuffer,
    v: &'a DeviceBuffer,
    k_scales: &'a DeviceBuffer,
    v_scales: &'a DeviceBuffer,
    cache_len: usize,
    blocks_per_row: usize,
}

/// The tiled q8 launch. `chunk` holds the chunk's rows already rounded through
/// q8; without it every position is read from the cache.
#[allow(clippy::too_many_arguments)]
fn launch_prefill_q8(
    cuda: &Cuda,
    q: &DeviceBuffer,
    chunk: Option<(&DeviceBuffer, &DeviceBuffer)>,
    cache: &Q8CacheView<'_>,
    out: &mut DeviceBuffer,
    n: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    bias: PrefillBias<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionPrefillQ8";
    let Q8CacheView {
        k: cache_k,
        v: cache_v,
        k_scales,
        v_scales,
        cache_len,
        blocks_per_row,
    } = *cache;
    let q_elems = n
        .checked_mul(n_head)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "query shape overflows"))?;
    require_f32(OP, q, q_elems, "q")?;
    require_f32(OP, out, q_elems, "out")?;
    if cache_len == 0 {
        return Err(CudaError::invalid(OP, "cache_len must be positive"));
    }
    store_q8_layout(
        OP,
        cache_k,
        k_scales,
        cache_len - 1,
        kv_stride,
        blocks_per_row,
    )?;
    store_q8_layout(
        OP,
        cache_v,
        v_scales,
        cache_len - 1,
        kv_stride,
        blocks_per_row,
    )?;
    if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            OP,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    if !attention_prefill_f16_supported(cuda, head_dim, n_head, kv_heads)? {
        return Err(CudaError::invalid(
            OP,
            "head layout is not supported by the prefill kernel on this device",
        ));
    }
    let (k_new, v_new) = match chunk {
        Some((k, v)) => {
            let row_elems = n
                .checked_mul(kv_stride)
                .ok_or_else(|| CudaError::invalid(OP, "n * kv_stride overflows"))?;
            require_f32(OP, k, row_elems, "k_new")?;
            require_f32(OP, v, row_elems, "v_new")?;
            (k.f32_const(OP)?, v.f32_const(OP)?)
        }
        None => (std::ptr::null(), std::ptr::null()),
    };
    let (sinks_ptr, rel_ptr, rel_extent) = bias.pointers(OP, n, n_head)?;
    let n_cuda = dim(OP, "n", n)?;
    let start_cuda = crate::count(OP, "start_pos", start_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let bpr_cuda = dim(OP, "blocks_per_row", blocks_per_row)?;
    let window_cuda = crate::count(OP, "window", window)?;
    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let cache_k_ptr = cache_k.i8_const(OP)?;
    let cache_v_ptr = cache_v.i8_const(OP)?;
    let k_scales_ptr = k_scales.f32_const(OP)?;
    let v_scales_ptr = v_scales.f32_const(OP)?;
    // SAFETY: query/output cover n*n_head*head_dim f32 elements, both caches
    // and scale strips cover cache_len rows, the chunk rows are either null
    // (the chunk is resident in its own slots, checked by the caller) or cover
    // n*kv_stride f32 elements, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAttentionPrefillQ8(
                q_ptr,
                k_new,
                v_new,
                cache_k_ptr,
                cache_v_ptr,
                k_scales_ptr,
                v_scales_ptr,
                out_ptr,
                n_cuda,
                start_cuda,
                kv_stride_cuda,
                head_dim_cuda,
                n_head_cuda,
                kv_heads_cuda,
                cache_len_cuda,
                bpr_cuda,
                scale,
                softcap,
                window_cuda,
                sinks_ptr,
                rel_ptr,
                rel_extent,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Staging for [`attention_prefill_fp4_ring`]: rotated FP4 chunk rows and
/// their dequantized `f32` expansion in rotated space.
pub struct Fp4ChunkStaging {
    k_fp4: DeviceBuffer,
    k_scales: DeviceBuffer,
    v_fp4: DeviceBuffer,
    v_scales: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
}

impl Fp4ChunkStaging {
    /// Room for `rows` rows of up to `max_kv_stride` values.
    pub fn new(cuda: &Cuda, rows: usize, max_kv_stride: usize) -> Result<Self, CudaError> {
        const OP: &str = "Fp4ChunkStaging::new";
        let elems = rows
            .checked_mul(max_kv_stride)
            .ok_or_else(|| CudaError::invalid(OP, "rows * max_kv_stride overflows"))?;
        let packed = rows * max_kv_stride.div_ceil(2);
        let scales = rows * max_kv_stride.div_ceil(16);
        Ok(Self {
            k_fp4: cuda.alloc_u8(packed)?,
            k_scales: cuda.alloc_u8(scales)?,
            v_fp4: cuda.alloc_u8(packed)?,
            v_scales: cuda.alloc_u8(scales)?,
            k: cuda.alloc_f32(elems)?,
            v: cuda.alloc_f32(elems)?,
        })
    }
}

/// An FP4 cache as the prefill and decode kernels read it.
pub(crate) struct Fp4CacheView<'a> {
    pub k: &'a DeviceBuffer,
    pub v: &'a DeviceBuffer,
    pub k_scales: &'a DeviceBuffer,
    pub v_scales: &'a DeviceBuffer,
    pub cache_len: usize,
}

#[allow(clippy::too_many_arguments)]
fn launch_prefill_fp4(
    cuda: &Cuda,
    q: &DeviceBuffer,
    chunk: Option<(&DeviceBuffer, &DeviceBuffer)>,
    cache: &Fp4CacheView<'_>,
    out: &mut DeviceBuffer,
    n: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    bias: PrefillBias<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionPrefillFp4";
    let Fp4CacheView {
        k: cache_k,
        v: cache_v,
        k_scales,
        v_scales,
        cache_len,
    } = *cache;
    let q_elems = n
        .checked_mul(n_head)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "query shape overflows"))?;
    require_f32(OP, q, q_elems, "q")?;
    require_f32(OP, out, q_elems, "out")?;
    if cache_len == 0 {
        return Err(CudaError::invalid(OP, "cache_len must be positive"));
    }
    store_fp4_layout(OP, cache_k, k_scales, cache_len - 1, kv_stride)?;
    store_fp4_layout(OP, cache_v, v_scales, cache_len - 1, kv_stride)?;
    if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            OP,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    if !attention_prefill_f16_supported(cuda, head_dim, n_head, kv_heads)? {
        return Err(CudaError::invalid(
            OP,
            "head layout is not supported by the prefill kernel on this device",
        ));
    }
    let (k_new, v_new) = match chunk {
        Some((k, v)) => {
            let row_elems = n
                .checked_mul(kv_stride)
                .ok_or_else(|| CudaError::invalid(OP, "n * kv_stride overflows"))?;
            require_f32(OP, k, row_elems, "k_new")?;
            require_f32(OP, v, row_elems, "v_new")?;
            (k.f32_const(OP)?, v.f32_const(OP)?)
        }
        None => (std::ptr::null(), std::ptr::null()),
    };
    let (sinks_ptr, rel_ptr, rel_extent) = bias.pointers(OP, n, n_head)?;
    let n_cuda = dim(OP, "n", n)?;
    let start_cuda = crate::count(OP, "start_pos", start_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = check_fp4_head_dim(OP, head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let window_cuda = crate::count(OP, "window", window)?;
    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let cache_k_ptr = cache_k.u8_const(OP)?;
    let cache_v_ptr = cache_v.u8_const(OP)?;
    let k_scales_ptr = k_scales.u8_const(OP)?;
    let v_scales_ptr = v_scales.u8_const(OP)?;
    check(
        unsafe {
            ffi::mantleCudaAttentionPrefillFp4(
                q_ptr,
                k_new,
                v_new,
                cache_k_ptr,
                cache_v_ptr,
                k_scales_ptr,
                v_scales_ptr,
                out_ptr,
                n_cuda,
                start_cuda,
                kv_stride_cuda,
                head_dim_cuda,
                n_head_cuda,
                kv_heads_cuda,
                cache_len_cuda,
                scale,
                softcap,
                window_cuda,
                sinks_ptr,
                rel_ptr,
                rel_extent,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Prefill attention over an FP4 KV cache (rotated query `q` in, rotated `out` out).
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_fp4(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    k_scales: &DeviceBuffer,
    v_scales: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    bias: PrefillBias<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionPrefillFp4";
    if start_pos.saturating_add(n) > cache_len {
        return Err(CudaError::invalid(
            OP,
            format!(
                "chunk [{start_pos}, {}) does not fit cache_len {cache_len}; use attention_prefill_fp4_ring",
                start_pos.saturating_add(n)
            ),
        ));
    }
    let cache = Fp4CacheView {
        k: cache_k,
        v: cache_v,
        k_scales,
        v_scales,
        cache_len,
    };
    launch_prefill_fp4(
        cuda, q, None, &cache, out, n, start_pos, kv_stride, head_dim, n_head, kv_heads, scale,
        softcap, window, bias,
    )
}

/// [`attention_prefill_fp4`] for a chunk that wraps a sliding-window ring.
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_fp4_ring(
    cuda: &Cuda,
    q: &DeviceBuffer,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    cache_k: &mut DeviceBuffer,
    cache_v: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    staging: &mut Fp4ChunkStaging,
    out: &mut DeviceBuffer,
    n: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    bias: PrefillBias<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDequantKVFp4Rows";
    check_prefill_ring(OP, n, start_pos, cache_len, window)?;
    let row_elems = n
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n * kv_stride overflows"))?;
    require_f32(OP, &staging.k, row_elems, "staging k")?;
    require_f32(OP, &staging.v, row_elems, "staging v")?;
    store_kv_fp4_rows(
        cuda,
        &mut staging.k_fp4,
        &mut staging.k_scales,
        &mut staging.v_fp4,
        &mut staging.v_scales,
        k_new,
        v_new,
        0,
        0,
        n,
        kv_heads,
        head_dim,
        kv_stride,
        n,
    )?;
    let n_cuda = dim(OP, "n", n)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let kf = staging.k_fp4.u8_const(OP)?;
    let ks = staging.k_scales.u8_const(OP)?;
    let vf = staging.v_fp4.u8_const(OP)?;
    let vs = staging.v_scales.u8_const(OP)?;
    let k_out = staging.k.f32_ptr(OP)?;
    let v_out = staging.v.f32_ptr(OP)?;
    check(
        unsafe {
            ffi::mantleCudaDequantKVFp4Rows(
                kf,
                ks,
                vf,
                vs,
                k_out,
                v_out,
                n_cuda,
                kv_stride_cuda,
                cuda.stream,
            )
        },
        OP,
    )?;
    let cache = Fp4CacheView {
        k: cache_k,
        v: cache_v,
        k_scales,
        v_scales,
        cache_len,
    };
    launch_prefill_fp4(
        cuda,
        q,
        Some((&staging.k, &staging.v)),
        &cache,
        out,
        n,
        start_pos,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        scale,
        softcap,
        window,
        bias,
    )?;
    store_kv_fp4_rows(
        cuda,
        cache_k,
        k_scales,
        cache_v,
        v_scales,
        k_new,
        v_new,
        start_pos,
        n.saturating_sub(cache_len),
        n,
        kv_heads,
        head_dim,
        kv_stride,
        cache_len,
    )
}

/// First position a batched row reads.
///
/// This is the kernel's own `start` expression, not a restatement of it: a row
/// with a window reads back `window - 1` positions, and a row without one reads
/// from position 0. Measuring a ring scan from `start_pos` instead would call a
/// wrap-onto-overwritten-slots launch legal.
fn window_start(start_pos: usize, window: usize) -> usize {
    if window > 0 {
        start_pos.saturating_sub(window - 1)
    } else {
        0
    }
}

/// Position of the last row a batch launch attends.
fn last_position(
    operation: &'static str,
    start_pos: usize,
    n_tokens: usize,
) -> Result<usize, CudaError> {
    let rows = n_tokens
        .checked_sub(1)
        .ok_or_else(|| CudaError::invalid(operation, "n_tokens must be at least one"))?;
    start_pos
        .checked_add(rows)
        .ok_or_else(|| CudaError::invalid(operation, "start_pos + n_tokens overflows"))
}

/// Refuses a launch whose scan cannot be served by the cache as declared.
///
/// `ring` is the host's statement that the cache wraps; it is never inferred
/// from `cache_len` here or in the kernel. Without it every position a row
/// attends must sit in its own slot, so a caller that mis-sizes `cache_len`
/// gets an error instead of a scan that silently overwrites itself.
fn check_ring(
    operation: &'static str,
    ring: bool,
    first_pos: usize,
    last_pos: usize,
    cache_len: usize,
) -> Result<(), CudaError> {
    if !ring && last_pos >= cache_len {
        return Err(CudaError::invalid(
            operation,
            format!(
                "position {last_pos} is outside cache_len {cache_len} and the cache is not a ring"
            ),
        ));
    }
    if ring && last_pos - first_pos + 1 > cache_len {
        return Err(CudaError::invalid(
            operation,
            format!(
                "a wrapping scan of {} positions exceeds cache_len {cache_len}",
                last_pos - first_pos + 1
            ),
        ));
    }
    Ok(())
}

struct CacheSides<'a> {
    cache_k_f16: Option<&'a DeviceBuffer>,
    cache_v_f16: Option<&'a DeviceBuffer>,
    cache_k_q8: Option<&'a DeviceBuffer>,
    cache_v_q8: Option<&'a DeviceBuffer>,
    cache_k_scales: Option<&'a DeviceBuffer>,
    cache_v_scales: Option<&'a DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
}

fn check_mixed_sides(
    operation: &'static str,
    sides: &CacheSides<'_>,
    cache_len: usize,
    kv_stride: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    let cache_elems = cache_len
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(operation, "cache_len * kv_stride overflows"))?;
    let scale_elems = cache_len
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(operation, "cache_len * blocks_per_row overflows"))?;
    for (use_q8, q8, f16, scales, side) in [
        (
            sides.use_q8_k,
            sides.cache_k_q8,
            sides.cache_k_f16,
            sides.cache_k_scales,
            "K",
        ),
        (
            sides.use_q8_v,
            sides.cache_v_q8,
            sides.cache_v_f16,
            sides.cache_v_scales,
            "V",
        ),
    ] {
        if use_q8 {
            let q8 = q8.ok_or_else(|| {
                CudaError::invalid(operation, format!("cache_{side}_q8 is required"))
            })?;
            let scales = scales.ok_or_else(|| {
                CudaError::invalid(operation, format!("cache_{side}_scales is required"))
            })?;
            require_i8(operation, q8, cache_elems, "q8 cache")?;
            require_f32(operation, scales, scale_elems, "q8 scales")?;
        } else {
            let f16 = f16.ok_or_else(|| {
                CudaError::invalid(operation, format!("cache_{side}_f16 is required"))
            })?;
            require_f16(operation, f16, cache_elems, "f16 cache")?;
        }
    }
    Ok(())
}

fn mixed_ptrs(
    operation: &'static str,
    sides: &CacheSides<'_>,
) -> Result<
    (
        *const u16,
        *const u16,
        *const i8,
        *const i8,
        *const f32,
        *const f32,
    ),
    CudaError,
> {
    let f16_ptr = |buffer: Option<&DeviceBuffer>| -> Result<*const u16, CudaError> {
        buffer.map_or(Ok(std::ptr::null()), |value| value.u16_const(operation))
    };
    let i8_ptr = |buffer: Option<&DeviceBuffer>| -> Result<*const i8, CudaError> {
        buffer.map_or(Ok(std::ptr::null()), |value| value.i8_const(operation))
    };
    let f32_ptr = |buffer: Option<&DeviceBuffer>| -> Result<*const f32, CudaError> {
        buffer.map_or(Ok(std::ptr::null()), |value| value.f32_const(operation))
    };
    Ok((
        f16_ptr(sides.cache_k_f16)?,
        f16_ptr(sides.cache_v_f16)?,
        i8_ptr(sides.cache_k_q8)?,
        i8_ptr(sides.cache_v_q8)?,
        f32_ptr(sides.cache_k_scales)?,
        f32_ptr(sides.cache_v_scales)?,
    ))
}

/// Upper bound on the KV chunks one decode launch splits its scan into.
/// [`AttentionSplits`] reserves a partial row per (query head, chunk) for this
/// many chunks, and the kernel rejects a launch that asks for more.
pub const DECODE_MAX_CHUNKS: usize = 128;

/// Warps one decode block runs, one (query head, KV chunk) each. Mirrors
/// `ATTN_DECODE_WARPS` in `kernels/softmax.cu`.
const DECODE_WARPS_PER_BLOCK: usize = 4;

/// Fewest KV positions a split chunk keeps. Eight positions match one unrolled
/// `SLOTS * U` inner-loop iteration at `head_dim = 128` (and two at `head_dim
/// = 256`), keeping SMs busy at short contexts while `decode_chunks` rounds
/// chunk counts to powers of two.
const DECODE_MIN_CHUNK_POSITIONS: usize = 8;

/// Decode blocks the kernel keeps resident per SM (`__launch_bounds__` minimum
/// in `kernels/softmax.cu`). A launch aims for one resident wave.
const DECODE_BLOCKS_PER_SM: usize = 2;

/// Per-chunk partials of the split decode attention: a weighted-V row plus one
/// max and one sum per (query head, KV chunk). One per model, reused by every
/// layer and every position.
pub struct AttentionSplits {
    acc: DeviceBuffer,
    m: DeviceBuffer,
    l: DeviceBuffer,
}

impl AttentionSplits {
    /// Sizes the partials for the model's widest query head layout.
    pub fn new(cuda: &Cuda, max_q_dim: usize, head_count: usize) -> Result<Self, CudaError> {
        Ok(Self {
            acc: cuda.alloc_f32(max_q_dim * DECODE_MAX_CHUNKS)?,
            m: cuda.alloc_f32(head_count * DECODE_MAX_CHUNKS)?,
            l: cuda.alloc_f32(head_count * DECODE_MAX_CHUNKS)?,
        })
    }

    /// Bytes the partials hold; the residency report is checked against it.
    pub fn byte_len(&self) -> usize {
        self.acc.byte_len() + self.m.byte_len() + self.l.byte_len()
    }

    fn pointers(
        &mut self,
        operation: &'static str,
    ) -> Result<(*mut f32, *mut f32, *mut f32), CudaError> {
        Ok((
            self.acc.f32_ptr(operation)?,
            self.m.f32_ptr(operation)?,
            self.l.f32_ptr(operation)?,
        ))
    }

    /// Rejects a launch whose partial rows do not fit.
    fn require_room(
        &self,
        operation: &'static str,
        n_head: usize,
        head_dim: usize,
        n_chunks: usize,
    ) -> Result<(), CudaError> {
        require_f32(
            operation,
            &self.acc,
            n_head * head_dim * n_chunks,
            "decode partial accumulators",
        )?;
        require_f32(operation, &self.m, n_head * n_chunks, "decode partial max")?;
        require_f32(operation, &self.l, n_head * n_chunks, "decode partial sum")
    }
}

/// Warps one decode launch runs per chunk. Mirrors the launcher in
/// `kernels/softmax.cu`: the query heads of one KV head share a warp, up to four
/// at one 8-element vector per lane, two at two and one at four, and head counts
/// that do not divide keep one head per warp. A group of 3 to 8 heads at one
/// vector per lane (head dimension 64, 128 or 256) takes a single warp.
pub fn decode_head_warps(n_head: usize, kv_heads: usize, head_dim: usize) -> usize {
    if kv_heads == 0 || !n_head.is_multiple_of(kv_heads) {
        return n_head;
    }
    let gqa = n_head / kv_heads;
    let cap = match head_dim / 8 {
        ..=32 => 4,
        64 => 2,
        _ => 1,
    };
    let wide = (head_dim == 64 && (3..=8).contains(&gqa)) || (head_dim == 128 && gqa == 3);
    let per_warp = if wide {
        gqa
    } else if gqa >= cap {
        cap
    } else {
        gqa.clamp(1, 2)
    };
    kv_heads * gqa.div_ceil(per_warp)
}

/// KV chunks one decode launch splits its scan into: enough blocks to fill one
/// resident wave of `sm_count` SMs, capped by the partial rows
/// [`AttentionSplits`] reserves, by the position count, and by
/// [`DECODE_MIN_CHUNK_POSITIONS`] per chunk. One chunk means one launch and no
/// reduce pass.
pub fn decode_chunks(positions: usize, head_warps: usize, sm_count: usize) -> usize {
    let head_warps = head_warps.max(1);
    let chunks_per_block = if head_warps < DECODE_WARPS_PER_BLOCK {
        DECODE_WARPS_PER_BLOCK / head_warps
    } else {
        1
    };
    let head_blocks = head_warps.div_ceil(DECODE_WARPS_PER_BLOCK).max(1);
    let by_fill = ((sm_count.max(1) * DECODE_BLOCKS_PER_SM).div_ceil(head_blocks)
        * chunks_per_block)
        .min(DECODE_MAX_CHUNKS);
    let by_floor = positions.div_ceil(DECODE_MIN_CHUNK_POSITIONS).max(1);
    let raw = by_fill.min(by_floor).min(positions.max(1));
    if raw >= by_fill || raw <= 1 {
        raw
    } else {
        1usize << raw.ilog2()
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_inner_f16_cache_impl(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    pos_start: Option<(usize, usize)>,
    dev_meta: Option<(&DeviceBuffer, usize, usize)>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionInnerF16CacheF32";
    check_attention_shape(
        OP, q, out, cache_k, cache_v, 1, kv_stride, head_dim, n_head, kv_heads, cache_len,
    )?;
    let n_chunks = match (pos_start, dev_meta) {
        (Some((pos, start)), None) => {
            if start > pos {
                return Err(CudaError::invalid(OP, "start must not exceed pos"));
            }
            check_ring(OP, ring, start, pos, cache_len)?;
            decode_chunks(
                pos - start + 1,
                decode_head_warps(n_head, kv_heads, head_dim),
                cuda.sm_count(),
            )
        }
        (None, Some((_, _, chunks))) => chunks.clamp(1, DECODE_MAX_CHUNKS),
        _ => return Err(CudaError::invalid(OP, "invalid position selector")),
    };
    splits.require_room(OP, n_head, head_dim, n_chunks)?;
    let (part_acc, part_m, part_l) = splits.pointers(OP)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let n_chunks_cuda = dim(OP, "n_chunks", n_chunks)?;
    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let cache_k_ptr = cache_k.u16_const(OP)?;
    let cache_v_ptr = cache_v.u16_const(OP)?;
    let status = match (pos_start, dev_meta) {
        (None, Some((step_meta, window, _))) => {
            let pos_ptr = step_meta.i32_const_at(OP, 1)?;
            let window_cuda = crate::count(OP, "window", window)?;
            // SAFETY: q/out/caches/partials cover their validated shapes,
            // `pos_ptr` points into live `step_meta`, and stream is live.
            unsafe {
                ffi::mantleCudaAttentionInnerF16CacheF32Dev(
                    q_ptr,
                    cache_k_ptr,
                    cache_v_ptr,
                    out_ptr,
                    part_acc,
                    part_m,
                    part_l,
                    pos_ptr,
                    window_cuda,
                    kv_stride_cuda,
                    head_dim_cuda,
                    n_head_cuda,
                    kv_heads_cuda,
                    cache_len_cuda,
                    n_chunks_cuda,
                    scale,
                    softcap,
                    i32::from(ring),
                    cuda.stream,
                )
            }
        }
        (Some((pos, start)), None) => {
            let pos_cuda = crate::count(OP, "pos", pos)?;
            let start_cuda = crate::count(OP, "start", start)?;
            // SAFETY: q/out cover n_head*head_dim f32 elements, caches cover
            // cache_len*kv_stride f16 elements, the partials cover every chunk row,
            // and the stream is live.
            unsafe {
                ffi::mantleCudaAttentionInnerF16CacheF32(
                    q_ptr,
                    cache_k_ptr,
                    cache_v_ptr,
                    out_ptr,
                    part_acc,
                    part_m,
                    part_l,
                    pos_cuda,
                    start_cuda,
                    kv_stride_cuda,
                    head_dim_cuda,
                    n_head_cuda,
                    kv_heads_cuda,
                    cache_len_cuda,
                    n_chunks_cuda,
                    scale,
                    softcap,
                    i32::from(ring),
                    cuda.stream,
                )
            }
        }
        _ => unreachable!(),
    };
    check(status, OP)
}

/// Decode attention for one query row over an f16 cache.
///
/// `ring` states whether the cache wraps, and the kernel reads position `t` at
/// slot `t % cache_len` only when it is set. Nothing is inferred from
/// `cache_len`: a caller whose cache is not a ring gets an error when a
/// position falls outside it instead of a scan that overwrites its own slots.
#[allow(clippy::too_many_arguments)]
pub fn attention_inner_f16_cache(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    pos: usize,
    start: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    attention_inner_f16_cache_impl(
        cuda,
        q,
        cache_k,
        cache_v,
        out,
        splits,
        Some((pos, start)),
        None,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        ring,
        scale,
        softcap,
    )
}

/// Decode attention over an f16 cache reading `pos` from `step_meta[1]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_inner_f16_cache_dev(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    step_meta: &DeviceBuffer,
    window: usize,
    n_chunks: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    attention_inner_f16_cache_impl(
        cuda,
        q,
        cache_k,
        cache_v,
        out,
        splits,
        None,
        Some((step_meta, window, n_chunks)),
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        ring,
        scale,
        softcap,
    )
}

/// Optional per-head sink logits and relative-position bias inputs for cached
/// attention kernels.
#[derive(Clone, Copy, Default)]
pub struct AttentionBiasInputs<'a> {
    /// Per-head sink logit (`[n_tokens, n_head]` f32) joining the softmax
    /// denominator with zero value.
    pub sinks: Option<&'a DeviceBuffer>,
    /// `(states, proj, d_rel, extent)`: `states` is `[n_tokens, n_head, d_rel]`
    /// and `proj` is `[extent, d_rel]` f32.
    pub rel_bias: Option<(&'a DeviceBuffer, &'a DeviceBuffer, usize, usize)>,
}

/// Optional fused output gate (`attn *= sigmoid(gate)`) and Q8 quantization
/// epilogue for single-token decode attention.
#[derive(Default)]
pub struct AttentionOutEpilogue<'a> {
    /// Optional sigmoid output gate (`[n_head]` if `per_head`, else `[n_head * head_dim]`).
    pub gate: Option<&'a DeviceBuffer>,
    /// When `true`, `gate` has one scalar per head; otherwise one scalar per element.
    pub per_head: bool,
    /// Optional quantized output codes (`[(n_head * head_dim)]` i8).
    pub xq: Option<&'a mut DeviceBuffer>,
    /// Optional quantized output scales (`[(n_head * head_dim) / 32]` f32), required when `xq` is `Some`.
    pub xs: Option<&'a mut DeviceBuffer>,
}

/// Whether `head_dim` and `kv_stride` hit the grouped register split-decode
/// kernel that supports the fused output-gate and Q8-quantization epilogue.
pub fn supports_fused_out_gate_quant(head_dim: usize, kv_stride: usize) -> bool {
    (64..=1024).contains(&head_dim) && head_dim.is_power_of_two() && kv_stride.is_multiple_of(8)
}

fn check_bias_inputs(
    op: &'static str,
    extras: AttentionBiasInputs<'_>,
    n_tokens: usize,
    n_head: usize,
) -> Result<(*const f32, *const f32, *const f32, i32, i32), CudaError> {
    let sinks_ptr = match extras.sinks {
        Some(sinks) => {
            let need = n_tokens
                .checked_mul(n_head)
                .ok_or_else(|| CudaError::invalid(op, "sinks shape overflows"))?;
            require_f32(op, sinks, need, "sinks")?;
            sinks.f32_const(op)?
        }
        None => std::ptr::null(),
    };
    let (rel_states_ptr, rel_proj_ptr, d_rel_c, extent_c) = match extras.rel_bias {
        Some((states, proj, d_rel, extent)) => {
            let states_need = n_tokens
                .checked_mul(n_head)
                .and_then(|v| v.checked_mul(d_rel))
                .ok_or_else(|| CudaError::invalid(op, "rel_states shape overflows"))?;
            let proj_need = d_rel
                .checked_mul(extent)
                .ok_or_else(|| CudaError::invalid(op, "rel_proj shape overflows"))?;
            require_f32(op, states, states_need, "rel_states")?;
            require_f32(op, proj, proj_need, "rel_proj")?;
            (
                states.f32_const(op)?,
                proj.f32_const(op)?,
                dim(op, "d_rel", d_rel)?,
                dim(op, "rel_extent", extent)?,
            )
        }
        None => (std::ptr::null(), std::ptr::null(), 0, 0),
    };
    Ok((sinks_ptr, rel_states_ptr, rel_proj_ptr, d_rel_c, extent_c))
}

pub(crate) struct SelectedRows<'a> {
    pub positions: &'a DeviceBuffer,
    pub rows: usize,
    // Zero denotes a single decode row without a length prefix.
    pub stride: usize,
    // Sparse QSA graph mode `(base, mod)`: the live selection length is
    // `base + (pos + 1) % mod`, read from device memory at replay time.
    pub dev_sel: Option<(usize, usize)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_decode_mixed_biased_impl(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    pos_start: Option<(usize, usize)>,
    dev_meta: Option<(&DeviceBuffer, usize, usize)>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
    epilogue: Option<AttentionOutEpilogue<'_>>,
    selected_pos: Option<SelectedRows<'_>>,
    key_valid: Option<&DeviceBuffer>,
    q_offset: usize,
    out_offset: usize,
) -> Result<(), CudaError> {
    attention_decode_dispatch_impl(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        None,
        use_q8_k,
        use_q8_v,
        pos_start,
        dev_meta,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
        extras,
        epilogue,
        selected_pos,
        key_valid,
        q_offset,
        out_offset,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_decode_head_major_mixed(
    cuda: &Cuda,
    q: &DeviceBuffer,
    q_offset: usize,
    out: &mut DeviceBuffer,
    out_offset: usize,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8: bool,
    pos_start: (usize, usize),
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    total_slots: usize,
    scale: f32,
    softcap: f32,
    epilogue: Option<AttentionOutEpilogue<'_>>,
    selected_pos: Option<SelectedRows<'_>>,
) -> Result<(), CudaError> {
    let kv_head_stride = total_slots.checked_mul(head_dim).ok_or_else(|| {
        CudaError::invalid("attention_decode_head_major", "kv_head_stride overflows")
    })?;
    attention_decode_dispatch_impl(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        None,
        use_q8,
        use_q8,
        Some(pos_start),
        None,
        head_dim,
        head_dim,
        n_head,
        kv_heads,
        total_slots,
        head_dim / 32,
        false,
        scale,
        softcap,
        AttentionBiasInputs::default(),
        epilogue,
        selected_pos,
        None,
        q_offset,
        out_offset,
        kv_head_stride,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_decode_fp4_opts(
    cuda: &Cuda,
    q: &DeviceBuffer,
    q_offset: usize,
    out: &mut DeviceBuffer,
    out_offset: usize,
    splits: &mut AttentionSplits,
    cache: Fp4CacheView<'_>,
    pos_start: Option<(usize, usize)>,
    dev_meta: Option<(&DeviceBuffer, usize, usize)>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
    selected_pos: Option<SelectedRows<'_>>,
    key_valid: Option<&DeviceBuffer>,
) -> Result<(), CudaError> {
    let cache_len = cache.cache_len;
    attention_decode_dispatch_impl(
        cuda,
        q,
        out,
        splits,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(cache),
        false,
        false,
        pos_start,
        dev_meta,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        0,
        ring,
        scale,
        softcap,
        extras,
        None,
        selected_pos,
        key_valid,
        q_offset,
        out_offset,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn attention_decode_dispatch_impl(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    fp4: Option<Fp4CacheView<'_>>,
    use_q8_k: bool,
    use_q8_v: bool,
    pos_start: Option<(usize, usize)>,
    dev_meta: Option<(&DeviceBuffer, usize, usize)>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
    epilogue: Option<AttentionOutEpilogue<'_>>,
    selected_pos: Option<SelectedRows<'_>>,
    key_valid: Option<&DeviceBuffer>,
    q_offset: usize,
    out_offset: usize,
    kv_head_stride: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionDecodeMixedBiasedF32";
    let q_elems = n_head
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n_head * head_dim overflows"))?;
    let (rows, stride) = selected_pos.as_ref().map_or((1, 0), |s| (s.rows, s.stride));
    if rows == 0
        || rows > 65535
        || (rows > 1 && stride == 0)
        || (stride != 0 && (epilogue.is_some() || extras.sinks.is_some() || key_valid.is_some()))
    {
        return Err(CudaError::invalid(OP, "invalid sparse attention batch"));
    }
    let elems = rows
        .checked_mul(q_elems)
        .ok_or_else(|| CudaError::invalid(OP, "query batch overflows"))?;
    let q_ptr = q.f32_const_at(OP, q_offset, elems)?;
    let out_ptr = out.f32_ptr_at(OP, out_offset, elems)?;
    if kv_head_stride > 0 {
        let min_head_stride = cache_len
            .checked_mul(kv_stride)
            .ok_or_else(|| CudaError::invalid(OP, "cache_len * kv_stride overflows"))?;
        if kv_stride < head_dim || kv_head_stride < min_head_stride {
            return Err(CudaError::invalid(
                OP,
                "head-major kv_stride/kv_head_stride too small",
            ));
        }
    } else if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            OP,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    let n_chunks = match (pos_start, dev_meta) {
        (Some((pos, start)), None) => {
            if start > pos {
                return Err(CudaError::invalid(OP, "start must not exceed pos"));
            }
            check_ring(OP, ring, start, pos, cache_len)?;
            decode_chunks(
                pos - start + 1,
                decode_head_warps(n_head, kv_heads, head_dim),
                cuda.sm_count(),
            )
        }
        (None, Some((_, _, chunks))) => chunks.clamp(1, DECODE_MAX_CHUNKS),
        _ => return Err(CudaError::invalid(OP, "invalid position selector")),
    };
    let n_chunks = if stride == 0 { n_chunks } else { 1 };
    let (sinks_ptr, rel_states_ptr, rel_proj_ptr, d_rel_c, extent_c) =
        check_bias_inputs(OP, extras, 1, n_head)?;
    let (out_gate_ptr, out_xq_ptr, out_xs_ptr, gate_per_head) = match epilogue {
        Some(epi) => {
            let gate_ptr = match epi.gate {
                Some(gate) => {
                    let need = if epi.per_head { n_head } else { q_elems };
                    require_f32(OP, gate, need, "out_gate")?;
                    gate.f32_const(OP)?
                }
                None => std::ptr::null(),
            };
            let (xq_ptr, xs_ptr) = match (epi.xq, epi.xs) {
                (Some(xq), Some(xs)) => {
                    if !supports_fused_out_gate_quant(head_dim, kv_stride) {
                        return Err(CudaError::invalid(
                            OP,
                            "fused out quant requires power-of-two head_dim in 64..=1024 and kv_stride % 8 == 0",
                        ));
                    }
                    if xq.dtype() != DType::I8 {
                        return Err(CudaError::invalid(OP, "out_xq must be i8"));
                    }
                    xq.require_len(q_elems, OP)?;
                    require_f32(OP, xs, q_elems / 32, "out_xs")?;
                    (xq.i8_ptr(OP)?, xs.f32_ptr(OP)?)
                }
                (None, None) => (std::ptr::null_mut(), std::ptr::null_mut()),
                _ => {
                    return Err(CudaError::invalid(
                        OP,
                        "out_xq and out_xs must both be present or both omitted",
                    ));
                }
            };
            (gate_ptr, xq_ptr, xs_ptr, i32::from(epi.per_head))
        }
        None => (
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        ),
    };
    let sel_dev = selected_pos.as_ref().and_then(|s| s.dev_sel);
    let selected_pos_ptr = match selected_pos {
        Some(sel) => {
            if ring || extras.rel_bias.is_some() {
                return Err(CudaError::invalid(
                    OP,
                    "selected_pos cannot be combined with ring or rel_bias",
                ));
            }
            let sel_buf = sel.positions;
            if sel_buf.dtype() != DType::I32 {
                return Err(CudaError::invalid(OP, "selected_pos must be i32"));
            }
            // Graph mode derives the live selection length from device
            // positions (len = base + (pos + 1) % mod), so it validates at the
            // capacity bound and needs no host-side position.
            if let Some((base, r)) = sel_dev {
                if dev_meta.is_none() || rows != 1 || stride != 0 || base == 0 || r == 0 {
                    return Err(CudaError::invalid(
                        OP,
                        "selected_pos graph mode requires dev_meta, a single row, and positive base/mod",
                    ));
                }
                let capacity = base
                    .checked_add(r)
                    .and_then(|x| x.checked_sub(1))
                    .ok_or_else(|| CudaError::invalid(OP, "selection capacity overflows"))?;
                if capacity > cache_len {
                    return Err(CudaError::invalid(
                        OP,
                        "selection capacity exceeds cache_len",
                    ));
                }
                sel_buf.require_len(capacity, OP)?;
            } else {
                if dev_meta.is_some() {
                    return Err(CudaError::invalid(
                        OP,
                        "selected_pos cannot be combined with dev_meta",
                    ));
                }
                let Some((pos, start)) = pos_start else {
                    return Err(CudaError::invalid(OP, "selected_pos requires pos_start"));
                };
                if start != 0 || pos >= cache_len {
                    return Err(CudaError::invalid(
                        OP,
                        "selected_pos requires start == 0 and pos < cache_len",
                    ));
                }
                let need = if stride == 0 {
                    pos + 1
                } else {
                    rows.checked_mul(stride)
                        .ok_or_else(|| CudaError::invalid(OP, "selection size overflows"))?
                };
                sel_buf.require_len(need, OP)?;
            }
            sel_buf.i32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let (sel_len_base_c, sel_mod_c) = match sel_dev {
        Some((base, r)) => (
            crate::count(OP, "sel_len_base", base)?,
            crate::count(OP, "sel_mod", r)?,
        ),
        None => (0, 0),
    };
    let has_epilogue = !out_gate_ptr.is_null() || !out_xq_ptr.is_null();
    let use_args_struct = fp4.is_some()
        || has_epilogue
        || !selected_pos_ptr.is_null()
        || q_offset > 0
        || out_offset > 0
        || kv_head_stride > 0;
    let (kf16, vf16, kq8, vq8, ksc, vsc, kfp4, vfp4, kfp4s, vfp4s, k_mode, v_mode) =
        if let Some(fp4_cache) = fp4 {
            if cache_len == 0 {
                return Err(CudaError::invalid(OP, "cache_len must be positive"));
            }
            store_fp4_layout(
                OP,
                fp4_cache.k,
                fp4_cache.k_scales,
                cache_len - 1,
                kv_stride,
            )?;
            store_fp4_layout(
                OP,
                fp4_cache.v,
                fp4_cache.v_scales,
                cache_len - 1,
                kv_stride,
            )?;
            (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                fp4_cache.k.u8_const(OP)?,
                fp4_cache.v.u8_const(OP)?,
                fp4_cache.k_scales.u8_const(OP)?,
                fp4_cache.v_scales.u8_const(OP)?,
                2i32,
                2i32,
            )
        } else {
            let sides = CacheSides {
                cache_k_f16,
                cache_v_f16,
                cache_k_q8,
                cache_v_q8,
                cache_k_scales,
                cache_v_scales,
                use_q8_k,
                use_q8_v,
            };
            let (side_rows, side_stride, side_bpr) = if kv_head_stride > 0 {
                (kv_heads, kv_head_stride, kv_head_stride / 32)
            } else {
                (cache_len, kv_stride, blocks_per_row)
            };
            check_mixed_sides(OP, &sides, side_rows, side_stride, side_bpr)?;
            let (kf16, vf16, kq8, vq8, ksc, vsc) = mixed_ptrs(OP, &sides)?;
            (
                kf16,
                vf16,
                kq8,
                vq8,
                ksc,
                vsc,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                i32::from(use_q8_k),
                i32::from(use_q8_v),
            )
        };
    splits.require_room(OP, n_head, head_dim, n_chunks)?;
    let (part_acc, part_m, part_l) = splits.pointers(OP)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let n_chunks_cuda = dim(OP, "n_chunks", n_chunks)?;
    let key_valid_ptr = match key_valid {
        Some(buf) => {
            if buf.dtype() != DType::U8 || buf.len() < cache_len {
                return Err(CudaError::invalid(
                    OP,
                    format!("key_valid must hold {cache_len} u8 values"),
                ));
            }
            buf.u8_const(OP)?
        }
        None => std::ptr::null(),
    };
    if use_args_struct {
        let (pos_ptr, pos_cuda, start_cuda, window_cuda) = match (pos_start, dev_meta) {
            (None, Some((step_meta, window, _))) => (
                step_meta.i32_const_at(OP, 1)?,
                0,
                0,
                crate::count(OP, "window", window)?,
            ),
            (Some((pos, start)), None) => (
                std::ptr::null(),
                crate::count(OP, "pos", pos)?,
                crate::count(OP, "start", start)?,
                0,
            ),
            _ => unreachable!(),
        };
        let args = ffi::AttnDecodeArgsC {
            q: q_ptr,
            cache_k_f16: kf16,
            cache_v_f16: vf16,
            cache_k_q8: kq8,
            cache_v_q8: vq8,
            cache_k_scales: ksc,
            cache_v_scales: vsc,
            out: out_ptr,
            part_acc,
            part_m,
            part_l,
            pos: pos_cuda,
            start: start_cuda,
            kv_stride: kv_stride_cuda,
            head_dim: head_dim_cuda,
            n_head: n_head_cuda,
            kv_heads: kv_heads_cuda,
            cache_len: cache_len_cuda,
            scale,
            softcap,
            use_q8_k: k_mode,
            use_q8_v: v_mode,
            n_chunks: n_chunks_cuda,
            gqa: 0,
            ring: i32::from(ring),
            sinks: sinks_ptr,
            rel_states: rel_states_ptr,
            rel_proj: rel_proj_ptr,
            d_rel: d_rel_c,
            rel_extent: extent_c,
            pos_ptr,
            window: window_cuda,
            out_gate: out_gate_ptr,
            out_xq: out_xq_ptr,
            out_xs: out_xs_ptr,
            gate_per_head,
            selected_pos: selected_pos_ptr,
            key_valid: key_valid_ptr,
            selected_rows: dim(OP, "rows", rows)?,
            selected_stride: crate::count(OP, "stride", stride)?,
            sel_len_base: sel_len_base_c,
            sel_mod: sel_mod_c,
            cache_k_fp4: kfp4,
            cache_v_fp4: vfp4,
            cache_k_fp4_scales: kfp4s,
            cache_v_fp4_scales: vfp4s,
            kv_head_stride,
        };
        // SAFETY: all pointers inside `args` cover their validated shapes and the stream is live.
        let status =
            unsafe { ffi::mantleCudaAttentionDecodeMixedBiasedEpilogueF32(&args, cuda.stream) };
        return check(status, OP);
    }
    let status = match (pos_start, dev_meta) {
        (None, Some((step_meta, window, _))) => {
            let pos_ptr = step_meta.i32_const_at(OP, 1)?;
            let window_cuda = crate::count(OP, "window", window)?;
            // SAFETY: q/out/sinks/rel_bias/caches/partials cover their checked shapes,
            // `pos_ptr` points into live `step_meta`, and the stream is live.
            unsafe {
                ffi::mantleCudaAttentionDecodeMixedBiasedF32Dev(
                    q_ptr,
                    kf16,
                    vf16,
                    kq8,
                    vq8,
                    ksc,
                    vsc,
                    sinks_ptr,
                    rel_states_ptr,
                    rel_proj_ptr,
                    out_ptr,
                    i32::from(use_q8_k),
                    i32::from(use_q8_v),
                    part_acc,
                    part_m,
                    part_l,
                    pos_ptr,
                    window_cuda,
                    kv_stride_cuda,
                    head_dim_cuda,
                    n_head_cuda,
                    kv_heads_cuda,
                    cache_len_cuda,
                    n_chunks_cuda,
                    scale,
                    softcap,
                    i32::from(ring),
                    d_rel_c,
                    extent_c,
                    cuda.stream,
                )
            }
        }
        (Some((pos, start)), None) if key_valid.is_some() => {
            let pos_cuda = crate::count(OP, "pos", pos)?;
            let start_cuda = crate::count(OP, "start", start)?;
            // SAFETY: all pointers cover their validated shapes, key_valid has
            // at least `cache_len` bytes, and the stream is live.
            unsafe {
                ffi::mantleCudaAttentionDecodeMixedBiasedMaskedF32(
                    q_ptr,
                    kf16,
                    vf16,
                    kq8,
                    vq8,
                    ksc,
                    vsc,
                    sinks_ptr,
                    rel_states_ptr,
                    rel_proj_ptr,
                    key_valid_ptr,
                    out_ptr,
                    i32::from(use_q8_k),
                    i32::from(use_q8_v),
                    part_acc,
                    part_m,
                    part_l,
                    pos_cuda,
                    start_cuda,
                    kv_stride_cuda,
                    head_dim_cuda,
                    n_head_cuda,
                    kv_heads_cuda,
                    cache_len_cuda,
                    n_chunks_cuda,
                    scale,
                    softcap,
                    i32::from(ring),
                    d_rel_c,
                    extent_c,
                    cuda.stream,
                )
            }
        }
        (Some((pos, start)), None) => {
            let pos_cuda = crate::count(OP, "pos", pos)?;
            let start_cuda = crate::count(OP, "start", start)?;
            // SAFETY: q/out/sinks/rel_bias cover their f32 shapes, each cache side is
            // present and sized for its selected layout, the partials cover every chunk
            // row, and the stream is live.
            unsafe {
                ffi::mantleCudaAttentionDecodeMixedBiasedF32(
                    q_ptr,
                    kf16,
                    vf16,
                    kq8,
                    vq8,
                    ksc,
                    vsc,
                    sinks_ptr,
                    rel_states_ptr,
                    rel_proj_ptr,
                    out_ptr,
                    i32::from(use_q8_k),
                    i32::from(use_q8_v),
                    part_acc,
                    part_m,
                    part_l,
                    pos_cuda,
                    start_cuda,
                    kv_stride_cuda,
                    head_dim_cuda,
                    n_head_cuda,
                    kv_heads_cuda,
                    cache_len_cuda,
                    n_chunks_cuda,
                    scale,
                    softcap,
                    i32::from(ring),
                    d_rel_c,
                    extent_c,
                    cuda.stream,
                )
            }
        }
        _ => unreachable!(),
    };
    check(status, OP)
}

/// Decode attention for one query row over mixed f16/Q8 caches with optional
/// per-head sinks and relative-position bias.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode_mixed_biased(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    pos: usize,
    start: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
) -> Result<(), CudaError> {
    attention_decode_mixed_biased_masked(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
        pos,
        start,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
        extras,
        None,
    )
}

/// Decode attention for one query row over mixed f16/Q8 caches with optional
/// sinks, relative-position bias, and per-slot `key_valid` mask (`0` = skip).
#[allow(clippy::too_many_arguments)]
pub fn attention_decode_mixed_biased_masked(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    pos: usize,
    start: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
    key_valid: Option<&DeviceBuffer>,
) -> Result<(), CudaError> {
    attention_decode_mixed_biased_impl(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
        Some((pos, start)),
        None,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
        extras,
        None,
        None,
        key_valid,
        0,
        0,
    )
}

/// Sets `buf[idx] = val` asynchronously on the stream (for KV valid-slot masks).
pub fn set_u8_at(
    cuda: &Cuda,
    buf: &mut DeviceBuffer,
    idx: usize,
    val: u8,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSetU8At";
    if buf.dtype() != DType::U8 || idx >= buf.len() {
        return Err(CudaError::invalid(
            OP,
            format!("idx {idx} out of bounds for u8 buffer len {}", buf.len()),
        ));
    }
    let idx_c = crate::count(OP, "idx", idx)?;
    let ptr = buf.u8_ptr(OP)?;
    // SAFETY: `idx` was checked against `buf.len()` and the stream is live.
    let status = unsafe { ffi::mantleCudaSetU8At(ptr, idx_c, val, cuda.stream) };
    check(status, OP)
}

/// Decode attention over sparse `selected_pos[0..selected_len]` cache rows,
/// with optional query/output offsets and fused output epilogue.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode_mixed_selected(
    cuda: &Cuda,
    q: &DeviceBuffer,
    q_offset: usize,
    out: &mut DeviceBuffer,
    out_offset: usize,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    selected_pos: &DeviceBuffer,
    selected_len: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    scale: f32,
    softcap: f32,
    epilogue: Option<AttentionOutEpilogue<'_>>,
) -> Result<(), CudaError> {
    let Some(pos) = selected_len.checked_sub(1) else {
        return Err(CudaError::invalid(
            "mantleCudaAttentionDecodeMixedSelectedF32",
            "selected_len must be positive",
        ));
    };
    attention_decode_mixed_biased_impl(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
        Some((pos, 0)),
        None,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        false,
        scale,
        softcap,
        AttentionBiasInputs::default(),
        epilogue,
        Some(SelectedRows {
            positions: selected_pos,
            rows: 1,
            stride: 0,
            dev_sel: None,
        }),
        None,
        q_offset,
        out_offset,
    )
}

/// Decode attention with optional fused output sigmoid gate and Q8 output quantization.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode_mixed_biased_epilogue(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    pos_start: Option<(usize, usize)>,
    dev_meta: Option<(&DeviceBuffer, usize, usize)>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
    epilogue: AttentionOutEpilogue<'_>,
) -> Result<(), CudaError> {
    attention_decode_mixed_biased_impl(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
        pos_start,
        dev_meta,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
        extras,
        Some(epilogue),
        None,
        None,
        0,
        0,
    )
}

/// Decode attention over mixed f16/Q8 caches with optional sinks and
/// relative-position bias, reading `pos` from `step_meta[1]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode_mixed_biased_dev(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    step_meta: &DeviceBuffer,
    window: usize,
    n_chunks: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
) -> Result<(), CudaError> {
    attention_decode_mixed_biased_impl(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
        None,
        Some((step_meta, window, n_chunks)),
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
        extras,
        None,
        None,
        None,
        0,
        0,
    )
}

/// Decode attention over mixed f16/Q8 caches reading `pos` from `step_meta[1]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_inner_mixed_cache_dev(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    step_meta: &DeviceBuffer,
    window: usize,
    n_chunks: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    attention_decode_mixed_biased_dev(
        cuda,
        q,
        out,
        splits,
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
        step_meta,
        window,
        n_chunks,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
        AttentionBiasInputs::default(),
    )
}

/// Decode attention for one query row over mixed f16/Q8 caches.
///
/// See [`attention_inner_f16_cache`] for `ring`.
#[allow(clippy::too_many_arguments)]
pub fn attention_inner_mixed_cache(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    pos: usize,
    start: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    let sides = CacheSides {
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
    };
    decode_mixed_sides(
        cuda,
        q,
        out,
        splits,
        &sides,
        pos,
        start,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
    )
}

/// Dispatch one mixed-cache decode row through a checked CacheSides.
#[allow(clippy::too_many_arguments)]
fn decode_mixed_sides(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    sides: &CacheSides<'_>,
    pos: usize,
    start: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    attention_decode_mixed_biased(
        cuda,
        q,
        out,
        splits,
        sides.cache_k_f16,
        sides.cache_v_f16,
        sides.cache_k_q8,
        sides.cache_v_q8,
        sides.cache_k_scales,
        sides.cache_v_scales,
        sides.use_q8_k,
        sides.use_q8_v,
        pos,
        start,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        ring,
        scale,
        softcap,
        AttentionBiasInputs::default(),
    )
}

/// Batched decode attention over an f16 cache, one block per (row, head).
///
/// See [`attention_inner_f16_cache`] for `ring`.
#[allow(clippy::too_many_arguments)]
pub fn attention_inner_f16_cache_batch(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache_k: &DeviceBuffer,
    cache_v: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n_tokens: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    ring: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionInnerF16CacheF32Batch";
    check_attention_shape(
        OP, q, out, cache_k, cache_v, n_tokens, kv_stride, head_dim, n_head, kv_heads, cache_len,
    )?;
    check_ring(
        OP,
        ring,
        window_start(start_pos, window),
        last_position(OP, start_pos, n_tokens)?,
        cache_len,
    )?;
    let n_tokens_cuda = dim(OP, "n_tokens", n_tokens)?;
    let start_cuda = crate::count(OP, "start_pos", start_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let window_cuda = crate::count(OP, "window", window)?;
    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let cache_k_ptr = cache_k.u16_const(OP)?;
    let cache_v_ptr = cache_v.u16_const(OP)?;
    // SAFETY: q/out cover n_tokens*n_head*head_dim f32 elements, caches cover
    // cache_len*kv_stride f16 elements, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAttentionInnerF16CacheF32Batch(
                q_ptr,
                cache_k_ptr,
                cache_v_ptr,
                out_ptr,
                n_tokens_cuda,
                start_cuda,
                kv_stride_cuda,
                head_dim_cuda,
                n_head_cuda,
                kv_heads_cuda,
                cache_len_cuda,
                scale,
                softcap,
                window_cuda,
                i32::from(ring),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched decode attention over mixed f16/Q8 caches with optional per-head
/// sinks and relative-position bias.
#[allow(clippy::too_many_arguments)]
pub fn attention_batch_mixed_biased(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    n_tokens: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    ring: bool,
    extras: AttentionBiasInputs<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionBatchMixedBiasedF32";
    let q_elems = n_tokens
        .checked_mul(n_head)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "query shape overflows"))?;
    require_f32(OP, q, q_elems, "q")?;
    require_f32(OP, out, q_elems, "out")?;
    if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            OP,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    let (sinks_ptr, rel_states_ptr, rel_proj_ptr, d_rel_c, extent_c) =
        check_bias_inputs(OP, extras, n_tokens, n_head)?;
    let sides = CacheSides {
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
    };
    check_mixed_sides(OP, &sides, cache_len, kv_stride, blocks_per_row)?;
    check_ring(
        OP,
        ring,
        window_start(start_pos, window),
        last_position(OP, start_pos, n_tokens)?,
        cache_len,
    )?;
    let (kf16, vf16, kq8, vq8, ksc, vsc) = mixed_ptrs(OP, &sides)?;
    let n_tokens_cuda = dim(OP, "n_tokens", n_tokens)?;
    let start_cuda = crate::count(OP, "start_pos", start_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let window_cuda = crate::count(OP, "window", window)?;
    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    // SAFETY: q/out/sinks/rel_bias cover their f32 shapes, each cache side is
    // present and sized for its selected layout, and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaAttentionBatchMixedBiasedF32(
                q_ptr,
                kf16,
                vf16,
                kq8,
                vq8,
                ksc,
                vsc,
                sinks_ptr,
                rel_states_ptr,
                rel_proj_ptr,
                out_ptr,
                i32::from(use_q8_k),
                i32::from(use_q8_v),
                n_tokens_cuda,
                start_cuda,
                kv_stride_cuda,
                head_dim_cuda,
                n_head_cuda,
                kv_heads_cuda,
                cache_len_cuda,
                scale,
                softcap,
                window_cuda,
                i32::from(ring),
                d_rel_c,
                extent_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched decode attention over an FP4 KV cache (rotated `q` in, rotated `out` out).
#[allow(clippy::too_many_arguments)]
pub fn attention_batch_fp4_biased(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    cache_k_fp4: &DeviceBuffer,
    cache_v_fp4: &DeviceBuffer,
    cache_k_scales: &DeviceBuffer,
    cache_v_scales: &DeviceBuffer,
    n_tokens: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    ring: bool,
    extras: AttentionBiasInputs<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAttentionBatchFp4BiasedF32";
    let q_elems = n_tokens
        .checked_mul(n_head)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "query shape overflows"))?;
    require_f32(OP, q, q_elems, "q")?;
    require_f32(OP, out, q_elems, "out")?;
    if kv_stride < kv_heads * head_dim {
        return Err(CudaError::invalid(
            OP,
            "kv_stride must cover kv_heads * head_dim",
        ));
    }
    if cache_len == 0 {
        return Err(CudaError::invalid(OP, "cache_len must be positive"));
    }
    store_fp4_layout(OP, cache_k_fp4, cache_k_scales, cache_len - 1, kv_stride)?;
    store_fp4_layout(OP, cache_v_fp4, cache_v_scales, cache_len - 1, kv_stride)?;
    let (sinks_ptr, rel_states_ptr, rel_proj_ptr, d_rel_c, extent_c) =
        check_bias_inputs(OP, extras, n_tokens, n_head)?;
    check_ring(
        OP,
        ring,
        window_start(start_pos, window),
        last_position(OP, start_pos, n_tokens)?,
        cache_len,
    )?;
    let n_tokens_cuda = dim(OP, "n_tokens", n_tokens)?;
    let start_cuda = crate::count(OP, "start_pos", start_pos)?;
    let kv_stride_cuda = dim(OP, "kv_stride", kv_stride)?;
    let head_dim_cuda = check_fp4_head_dim(OP, head_dim)?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let kv_heads_cuda = dim(OP, "kv_heads", kv_heads)?;
    let cache_len_cuda = dim(OP, "cache_len", cache_len)?;
    let window_cuda = crate::count(OP, "window", window)?;
    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let kf_ptr = cache_k_fp4.u8_const(OP)?;
    let vf_ptr = cache_v_fp4.u8_const(OP)?;
    let ks_ptr = cache_k_scales.u8_const(OP)?;
    let vs_ptr = cache_v_scales.u8_const(OP)?;
    check(
        unsafe {
            ffi::mantleCudaAttentionBatchFp4BiasedF32(
                q_ptr,
                kf_ptr,
                vf_ptr,
                ks_ptr,
                vs_ptr,
                sinks_ptr,
                rel_states_ptr,
                rel_proj_ptr,
                out_ptr,
                n_tokens_cuda,
                start_cuda,
                kv_stride_cuda,
                head_dim_cuda,
                n_head_cuda,
                kv_heads_cuda,
                cache_len_cuda,
                scale,
                softcap,
                window_cuda,
                i32::from(ring),
                d_rel_c,
                extent_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched decode attention over mixed f16/Q8 caches.
///
/// See [`attention_inner_f16_cache`] for `ring`.
#[allow(clippy::too_many_arguments)]
pub fn attention_inner_mixed_cache_batch(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    cache_k_f16: Option<&DeviceBuffer>,
    cache_v_f16: Option<&DeviceBuffer>,
    cache_k_q8: Option<&DeviceBuffer>,
    cache_v_q8: Option<&DeviceBuffer>,
    cache_k_scales: Option<&DeviceBuffer>,
    cache_v_scales: Option<&DeviceBuffer>,
    use_q8_k: bool,
    use_q8_v: bool,
    n_tokens: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    ring: bool,
) -> Result<(), CudaError> {
    let sides = CacheSides {
        cache_k_f16,
        cache_v_f16,
        cache_k_q8,
        cache_v_q8,
        cache_k_scales,
        cache_v_scales,
        use_q8_k,
        use_q8_v,
    };
    batch_mixed_sides(
        cuda,
        q,
        out,
        &sides,
        n_tokens,
        start_pos,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        scale,
        softcap,
        window,
        ring,
    )
}

/// Dispatch a mixed-cache decode batch through a checked CacheSides.
#[allow(clippy::too_many_arguments)]
fn batch_mixed_sides(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    sides: &CacheSides<'_>,
    n_tokens: usize,
    start_pos: usize,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    blocks_per_row: usize,
    scale: f32,
    softcap: f32,
    window: usize,
    ring: bool,
) -> Result<(), CudaError> {
    attention_batch_mixed_biased(
        cuda,
        q,
        out,
        sides.cache_k_f16,
        sides.cache_v_f16,
        sides.cache_k_q8,
        sides.cache_v_q8,
        sides.cache_k_scales,
        sides.cache_v_scales,
        sides.use_q8_k,
        sides.use_q8_v,
        n_tokens,
        start_pos,
        kv_stride,
        head_dim,
        n_head,
        kv_heads,
        cache_len,
        blocks_per_row,
        scale,
        softcap,
        window,
        ring,
        AttentionBiasInputs::default(),
    )
}

/// Deinterleave fused `[q_0 | gate_0 | q_1 | gate_1 ...]` into contiguous `q`
/// and `gate` buffers of `n_head * head_dim` `f32` elements.
pub fn split_fused_q_gate(
    cuda: &Cuda,
    q: &mut DeviceBuffer,
    gate: &mut DeviceBuffer,
    fused: &DeviceBuffer,
    n_head: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSplitFusedQGateF32";
    let total = n_head
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n_head * head_dim overflows"))?;
    let fused_len = total
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(OP, "2 * n_head * head_dim overflows"))?;
    require(OP, q, total, "q")?;
    require(OP, gate, total, "gate")?;
    require(OP, fused, fused_len, "fused")?;
    let n_head_cuda = dim(OP, "n_head", n_head)?;
    let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
    let q_ptr = q.f32_ptr(OP)?;
    let gate_ptr = gate.f32_ptr(OP)?;
    let fused_ptr = fused.f32_const(OP)?;
    // SAFETY: q and gate cover n_head*head_dim, fused covers 2*n_head*head_dim,
    // and all three are non-overlapping on a live stream.
    check(
        unsafe {
            ffi::mantleCudaSplitFusedQGateF32(
                q_ptr,
                gate_ptr,
                fused_ptr,
                n_head_cuda,
                head_dim_cuda,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        QuantTarget, attn_gate_scale_quant, convert_f32_to_f16, gather_kv_f16, gather_kv_q8,
    };

    fn det_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u32 << 23) as f32) - 1.0
            })
            .collect()
    }

    #[test]
    fn selected_pos_graph_mode_tracks_device_position() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // Mimic QSA sparse decode: keep=2, ratio=4, so len(pos) = 8 + (pos+1)%4.
        // Cover both decode kernel prologues (`head_dim = 16` partial kernel and
        // `head_dim = 64` grouped-coop split kernel) and both F16 and Q8 KV.
        let n_head = 4usize;
        let kv_heads = 2usize;
        let cache_len = 300usize;
        let base = 8usize;
        let rmod = 4usize;
        let capacity = base + rmod - 1;

        let selected_positions: Vec<i32> = (0..capacity)
            .map(|i| ((i * 7 + 3) % cache_len) as i32)
            .collect();
        let sel_dev = cuda.alloc_i32(capacity).expect("sel");
        sel_dev
            .upload_i32(&cuda, &selected_positions)
            .expect("up sel");
        let meta = cuda.alloc_i32(2).expect("meta");

        for (head_dim, use_q8) in [(16usize, false), (64usize, false), (64usize, true)] {
            let kv_stride = kv_heads * head_dim;
            let q_dim = n_head * head_dim;
            let q_host = det_vec(q_dim, 909 + head_dim as u64);
            let k_host = det_vec(cache_len * kv_stride, 808 + head_dim as u64);
            let v_host = det_vec(cache_len * kv_stride, 707 + head_dim as u64);
            let q_dev = cuda.alloc_from(&q_host).expect("q");
            let kf32 = cuda.alloc_from(&k_host).expect("kf32");
            let vf32 = cuda.alloc_from(&v_host).expect("vf32");
            let mut k_f16 = cuda.alloc_f16(cache_len * kv_stride).expect("kf16");
            let mut v_f16 = cuda.alloc_f16(cache_len * kv_stride).expect("vf16");
            convert_f32_to_f16(&cuda, &mut k_f16, &kf32).expect("k f16");
            convert_f32_to_f16(&cuda, &mut v_f16, &vf32).expect("v f16");
            let q8_bufs = if use_q8 {
                let (kq, ks) = quantize_q8_rows(&k_host, cache_len, kv_stride);
                let (vq, vs) = quantize_q8_rows(&v_host, cache_len, kv_stride);
                let dk = cuda.alloc_i8(kq.len()).expect("dk");
                dk.upload_i8(&cuda, &kq).expect("up dk");
                let dv = cuda.alloc_i8(vq.len()).expect("dv");
                dv.upload_i8(&cuda, &vq).expect("up dv");
                let dks = cuda.alloc_from(&ks).expect("dks");
                let dvs = cuda.alloc_from(&vs).expect("dvs");
                Some((dk, dv, dks, dvs))
            } else {
                None
            };
            let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
            let scale = 1.0 / (head_dim as f32).sqrt();

            for pos in [
                base + rmod - 1,
                base + rmod,
                base + rmod + 1,
                cap_end(base, rmod),
            ] {
                let len = base + (pos + 1) % rmod;
                assert!(len >= 1 && len <= capacity);
                meta.upload_i32(&cuda, &[0, pos as i32]).expect("up pos");

                // Freeze the chunk count a direct launch would compute for this
                // selection length; replay must then match bit-for-bit.
                let frozen_chunks = decode_chunks(
                    len,
                    decode_head_warps(n_head, kv_heads, head_dim),
                    cuda.sm_count(),
                );
                let mut want = cuda.alloc_f32(q_dim).expect("want");
                attention_decode_mixed_biased_impl(
                    &cuda,
                    &q_dev,
                    &mut want,
                    &mut splits,
                    (!use_q8).then_some(&k_f16),
                    (!use_q8).then_some(&v_f16),
                    q8_bufs.as_ref().map(|b| &b.0),
                    q8_bufs.as_ref().map(|b| &b.1),
                    q8_bufs.as_ref().map(|b| &b.2),
                    q8_bufs.as_ref().map(|b| &b.3),
                    use_q8,
                    use_q8,
                    Some((len - 1, 0)),
                    None,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    0,
                    false,
                    scale,
                    0.0,
                    AttentionBiasInputs::default(),
                    None,
                    Some(SelectedRows {
                        positions: &sel_dev,
                        rows: 1,
                        stride: 0,
                        dev_sel: None,
                    }),
                    None,
                    0,
                    0,
                )
                .expect("host selected decode");

                let mut got = cuda.alloc_f32(q_dim).expect("got");
                attention_decode_mixed_biased_impl(
                    &cuda,
                    &q_dev,
                    &mut got,
                    &mut splits,
                    (!use_q8).then_some(&k_f16),
                    (!use_q8).then_some(&v_f16),
                    q8_bufs.as_ref().map(|b| &b.0),
                    q8_bufs.as_ref().map(|b| &b.1),
                    q8_bufs.as_ref().map(|b| &b.2),
                    q8_bufs.as_ref().map(|b| &b.3),
                    use_q8,
                    use_q8,
                    None,
                    Some((&meta, 0, frozen_chunks)),
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    0,
                    false,
                    scale,
                    0.0,
                    AttentionBiasInputs::default(),
                    None,
                    Some(SelectedRows {
                        positions: &sel_dev,
                        rows: 1,
                        stride: 0,
                        dev_sel: Some((base, rmod)),
                    }),
                    None,
                    0,
                    0,
                )
                .expect("graph-mode selected decode");

                let mut want_v = vec![0.0; q_dim];
                let mut got_v = vec![0.0; q_dim];
                want.download(&cuda, &mut want_v).expect("dl want");
                got.download(&cuda, &mut got_v).expect("dl got");
                let d = max_diff(&want_v, &got_v);
                assert_eq!(
                    d, 0.0,
                    "graph-mode attention must be bit-exact at pos {pos} (head_dim={head_dim}, q8={use_q8})"
                );
            }
        }
    }

    fn cap_end(base: usize, rmod: usize) -> usize {
        // A position whose (pos+1)%rmod wraps the tail back to zero.
        base + 2 * rmod - 1
    }

    fn quantize_q8_rows(values: &[f32], rows: usize, stride: usize) -> (Vec<i8>, Vec<f32>) {
        let bpr = stride / 32;
        let mut q = vec![0i8; rows * stride];
        let mut scales = vec![0.0f32; rows * bpr];
        for r in 0..rows {
            for b in 0..bpr {
                let base = r * stride + b * 32;
                let amax = values[base..base + 32]
                    .iter()
                    .fold(0.0f32, |m, &v| m.max(v.abs()));
                let s = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                scales[r * bpr + b] = s;
                for d in 0..32 {
                    q[base + d] = if s > 0.0 {
                        (values[base + d] / s).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                }
            }
        }
        (q, scales)
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn direct_selected_pos_decode_matches_gathered_kv_f16_and_q8() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let configs = [
            (256usize, 16usize, 2usize, true),
            (128usize, 8usize, 2usize, true),
            (48usize, 4usize, 2usize, false),
        ];
        for (head_dim, n_head, kv_heads, test_epilogue) in configs {
            let kv_stride = kv_heads * head_dim;
            let q_dim = n_head * head_dim;
            let cache_len = 600usize;
            let selected_positions: Vec<i32> = (0..cache_len as i32)
                .filter(|&p| (p % 3 == 0) || p >= 575)
                .collect();
            let wrong_positions: Vec<i32> = selected_positions
                .iter()
                .map(|&p| (p + 1).min(cache_len as i32 - 1))
                .collect();
            let sel_len = selected_positions.len();
            let q_rows = 3usize;
            let row_idx = 1usize;
            let q_host = det_vec(q_rows * q_dim, 101 + head_dim as u64);
            let k_host = det_vec(cache_len * kv_stride, 202 + head_dim as u64);
            let v_host = det_vec(cache_len * kv_stride, 303 + head_dim as u64);
            let gate_host = det_vec(q_dim, 404 + head_dim as u64);

            let q_dev = cuda.alloc_from(&q_host).expect("q");
            let q_row_dev = cuda
                .alloc_from(&q_host[row_idx * q_dim..(row_idx + 1) * q_dim])
                .expect("q_row");
            let sel_dev = cuda.alloc_i32(sel_len).expect("sel");
            sel_dev
                .upload_i32(&cuda, &selected_positions)
                .expect("up sel");
            let wrong_dev = cuda.alloc_i32(sel_len).expect("wrong");
            wrong_dev
                .upload_i32(&cuda, &wrong_positions)
                .expect("up wrong");
            let gate_dev = cuda.alloc_from(&gate_host).expect("gate");
            let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
            let scale = 1.0 / (head_dim as f32).sqrt();

            // Row one must match the gathered reference. Its neighbours use
            // different lengths and indices to expose row or stride mistakes.
            let stride = sel_len + 1;
            let mut positions = vec![0; stride * q_rows];
            for (r, row) in positions.chunks_exact_mut(stride).enumerate() {
                let ids = if r == row_idx {
                    &selected_positions
                } else {
                    &wrong_positions
                };
                row[0] = (ids.len() - r.abs_diff(row_idx)) as i32;
                row[1..].copy_from_slice(ids);
            }
            let batch_ids = cuda.alloc_i32(positions.len()).unwrap();
            batch_ids.upload_i32(&cuda, &positions).unwrap();
            let check_batch = |sides: CacheSides<'_>, want: &[f32]| {
                let mut dst = cuda.alloc_f32(q_rows * q_dim).unwrap();
                let mut parts = AttentionSplits::new(&cuda, q_dim, n_head).unwrap();
                attention_decode_mixed_biased_impl(
                    &cuda,
                    &q_dev,
                    &mut dst,
                    &mut parts,
                    sides.cache_k_f16,
                    sides.cache_v_f16,
                    sides.cache_k_q8,
                    sides.cache_v_q8,
                    sides.cache_k_scales,
                    sides.cache_v_scales,
                    sides.use_q8_k,
                    sides.use_q8_v,
                    Some((sel_len - 1, 0)),
                    None,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    kv_stride / 32,
                    false,
                    scale,
                    0.0,
                    AttentionBiasInputs::default(),
                    None,
                    Some(SelectedRows {
                        positions: &batch_ids,
                        rows: q_rows,
                        stride,
                        dev_sel: None,
                    }),
                    None,
                    0,
                    0,
                )
                .unwrap();
                let mut values = vec![0.0; q_rows * q_dim];
                dst.download(&cuda, &mut values).unwrap();
                let err = max_diff(&values[row_idx * q_dim..(row_idx + 1) * q_dim], want);
                let wrong = max_diff(&values[..q_dim], want);
                eprintln!(
                    "sparse batch hd={head_dim} q8={}: residual {err:e}, wrong row {wrong:e}",
                    sides.use_q8_k
                );
                assert!(err < 1e-5 && wrong > 1e-2);
            };

            // 1. F16 cache path (offsets on q and out, plus wrong-index discrimination)
            let kf_f32 = cuda.alloc_from(&k_host).expect("kf32");
            let vf_f32 = cuda.alloc_from(&v_host).expect("vf32");
            let mut k_f16 = cuda.alloc_f16(cache_len * kv_stride).expect("kf16");
            let mut v_f16 = cuda.alloc_f16(cache_len * kv_stride).expect("vf16");
            convert_f32_to_f16(&cuda, &mut k_f16, &kf_f32).expect("k f16");
            convert_f32_to_f16(&cuda, &mut v_f16, &vf_f32).expect("v f16");

            let mut gk_f16 = cuda.alloc_f16(sel_len * kv_stride).expect("gk16");
            let mut gv_f16 = cuda.alloc_f16(sel_len * kv_stride).expect("gv16");
            gather_kv_f16(
                &cuda,
                &mut gk_f16,
                &mut gv_f16,
                &k_f16,
                &v_f16,
                &sel_dev,
                sel_len,
                kv_stride,
                cache_len,
            )
            .expect("gather f16");

            let mut want_f16 = cuda.alloc_f32(q_dim).expect("want f16");
            attention_decode_mixed_biased(
                &cuda,
                &q_row_dev,
                &mut want_f16,
                &mut splits,
                Some(&gk_f16),
                Some(&gv_f16),
                None,
                None,
                None,
                None,
                false,
                false,
                sel_len - 1,
                0,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                sel_len,
                0,
                false,
                scale,
                0.0,
                AttentionBiasInputs::default(),
            )
            .expect("ref f16");

            let mut got_f16_buf = cuda.alloc_f32(q_rows * q_dim).expect("got f16");
            attention_decode_mixed_selected(
                &cuda,
                &q_dev,
                row_idx * q_dim,
                &mut got_f16_buf,
                row_idx * q_dim,
                &mut splits,
                Some(&k_f16),
                Some(&v_f16),
                None,
                None,
                None,
                None,
                false,
                false,
                &sel_dev,
                sel_len,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                0,
                scale,
                0.0,
                None,
            )
            .expect("sel f16");

            let mut wrong_f16_buf = cuda.alloc_f32(q_dim).expect("wrong f16");
            attention_decode_mixed_selected(
                &cuda,
                &q_row_dev,
                0,
                &mut wrong_f16_buf,
                0,
                &mut splits,
                Some(&k_f16),
                Some(&v_f16),
                None,
                None,
                None,
                None,
                false,
                false,
                &wrong_dev,
                sel_len,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                0,
                scale,
                0.0,
                None,
            )
            .expect("wrong sel f16");

            let mut want_h = vec![0.0f32; q_dim];
            let mut got_all = vec![0.0f32; q_rows * q_dim];
            let mut wrong_h = vec![0.0f32; q_dim];
            want_f16.download(&cuda, &mut want_h).expect("dl want");
            got_f16_buf.download(&cuda, &mut got_all).expect("dl got");
            wrong_f16_buf
                .download(&cuda, &mut wrong_h)
                .expect("dl wrong");
            let got_slice = &got_all[row_idx * q_dim..(row_idx + 1) * q_dim];
            let d = max_diff(got_slice, &want_h);
            let wd = max_diff(&wrong_h, &want_h);
            assert!(d < 1e-5, "F16 selected_pos mismatch d={d} (hd={head_dim})");
            assert!(wd > 1e-2, "F16 wrong indices failed to diverge wd={wd}");
            check_batch(
                CacheSides {
                    cache_k_f16: Some(&k_f16),
                    cache_v_f16: Some(&v_f16),
                    cache_k_q8: None,
                    cache_v_q8: None,
                    cache_k_scales: None,
                    cache_v_scales: None,
                    use_q8_k: false,
                    use_q8_v: false,
                },
                &want_h,
            );

            if !test_epilogue {
                continue;
            }

            // 2. Q8 cache path with fused sigmoid gate + Q8 epilogue.
            let bpr = kv_stride / 32;
            let q_bpr = q_dim / 32;
            let (kq_h, ksc_h) = quantize_q8_rows(&k_host, cache_len, kv_stride);
            let (vq_h, vsc_h) = quantize_q8_rows(&v_host, cache_len, kv_stride);
            let k_q8 = cuda.alloc_i8(kq_h.len()).expect("kq8");
            k_q8.upload_i8(&cuda, &kq_h).expect("up kq8");
            let v_q8 = cuda.alloc_i8(vq_h.len()).expect("vq8");
            v_q8.upload_i8(&cuda, &vq_h).expect("up vq8");
            let k_sc = cuda.alloc_from(&ksc_h).expect("ksc");
            let v_sc = cuda.alloc_from(&vsc_h).expect("vsc");

            let mut gk_q8 = cuda.alloc_i8(sel_len * kv_stride).expect("gkq8");
            let mut gv_q8 = cuda.alloc_i8(sel_len * kv_stride).expect("gvq8");
            let mut gk_sc = cuda.alloc_f32(sel_len * bpr).expect("gksc");
            let mut gv_sc = cuda.alloc_f32(sel_len * bpr).expect("gvsc");
            gather_kv_q8(
                &cuda, &mut gk_q8, &mut gk_sc, &mut gv_q8, &mut gv_sc, &k_q8, &k_sc, &v_q8, &v_sc,
                &sel_dev, sel_len, kv_stride, bpr, cache_len,
            )
            .expect("gather q8");

            let mut ref_out = cuda.alloc_f32(q_dim).expect("ref out");
            let mut ref_xq = cuda.alloc_i8(q_dim).expect("ref xq");
            let mut ref_xs = cuda.alloc_f32(q_bpr).expect("ref xs");
            attention_decode_mixed_biased(
                &cuda,
                &q_row_dev,
                &mut ref_out,
                &mut splits,
                None,
                None,
                Some(&gk_q8),
                Some(&gv_q8),
                Some(&gk_sc),
                Some(&gv_sc),
                true,
                true,
                sel_len - 1,
                0,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                sel_len,
                bpr,
                false,
                scale,
                0.0,
                AttentionBiasInputs::default(),
            )
            .expect("ref q8");
            ref_out.download(&cuda, &mut want_h).unwrap();
            check_batch(
                CacheSides {
                    cache_k_f16: None,
                    cache_v_f16: None,
                    cache_k_q8: Some(&k_q8),
                    cache_v_q8: Some(&v_q8),
                    cache_k_scales: Some(&k_sc),
                    cache_v_scales: Some(&v_sc),
                    use_q8_k: true,
                    use_q8_v: true,
                },
                &want_h,
            );
            attn_gate_scale_quant(
                &cuda,
                &mut ref_out,
                &gate_dev,
                1,
                q_dim,
                n_head,
                head_dim,
                false,
                Some(QuantTarget {
                    xq: &mut ref_xq,
                    xs: &mut ref_xs,
                    cols: q_dim,
                }),
            )
            .expect("ref gate quant");

            let mut got_out = cuda.alloc_f32(q_dim).expect("got out");
            let mut got_xq = cuda.alloc_i8(q_dim).expect("got xq");
            let mut got_xs = cuda.alloc_f32(q_bpr).expect("got xs");
            attention_decode_mixed_selected(
                &cuda,
                &q_row_dev,
                0,
                &mut got_out,
                0,
                &mut splits,
                None,
                None,
                Some(&k_q8),
                Some(&v_q8),
                Some(&k_sc),
                Some(&v_sc),
                true,
                true,
                &sel_dev,
                sel_len,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                bpr,
                scale,
                0.0,
                Some(AttentionOutEpilogue {
                    gate: Some(&gate_dev),
                    per_head: false,
                    xq: Some(&mut got_xq),
                    xs: Some(&mut got_xs),
                }),
            )
            .expect("sel q8 epilogue");

            let mut want_q8_h = vec![0.0f32; q_dim];
            let mut got_q8_h = vec![0.0f32; q_dim];
            let mut want_xs_h = vec![0.0f32; q_bpr];
            let mut got_xs_h = vec![0.0f32; q_bpr];
            let mut want_xq_h = vec![0i8; q_dim];
            let mut got_xq_h = vec![0i8; q_dim];
            ref_out.download(&cuda, &mut want_q8_h).expect("dl");
            got_out.download(&cuda, &mut got_q8_h).expect("dl");
            ref_xs.download(&cuda, &mut want_xs_h).expect("dl");
            got_xs.download(&cuda, &mut got_xs_h).expect("dl");
            ref_xq.download_i8(&cuda, &mut want_xq_h).expect("dl");
            got_xq.download_i8(&cuda, &mut got_xq_h).expect("dl");
            assert!(
                max_diff(&got_q8_h, &want_q8_h) < 1e-5,
                "Q8 selected_pos epilogue out mismatch"
            );
            assert!(
                max_diff(&got_xs_h, &want_xs_h) < 1e-5,
                "Q8 selected_pos epilogue xs mismatch"
            );
            assert_eq!(got_xq_h, want_xq_h, "Q8 selected_pos epilogue xq mismatch");
        }
    }

    #[test]
    fn hadamard_heads_involution_and_orthogonality() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        for &head_dim in &[32usize, 64, 128, 256, 512] {
            let n_heads = 5usize;
            let len = n_heads * head_dim;
            let q: Vec<f32> = (0..len)
                .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.07)
                .collect();
            let k: Vec<f32> = (0..len)
                .map(|i| (((i * 53 + 29) % 89) as f32 - 44.0) * 0.09)
                .collect();

            let mut q_dev = cuda.alloc_from(&q).expect("alloc q");
            let mut k_dev = cuda.alloc_from(&k).expect("alloc k");
            hadamard_heads(&cuda, &mut q_dev, n_heads, head_dim, true).expect("fwd q");
            hadamard_heads(&cuda, &mut k_dev, n_heads, head_dim, true).expect("fwd k");

            let mut q_rot = vec![0.0f32; len];
            let mut k_rot = vec![0.0f32; len];
            q_dev.download(&cuda, &mut q_rot).expect("dl q_rot");
            k_dev.download(&cuda, &mut k_rot).expect("dl k_rot");

            // Orthogonality: <R(q), R(k)> == <q, k> per head, and R(q) != q.
            for h in 0..n_heads {
                let off = h * head_dim;
                let dot_orig: f32 = (0..head_dim).map(|d| q[off + d] * k[off + d]).sum();
                let dot_rot: f32 = (0..head_dim).map(|d| q_rot[off + d] * k_rot[off + d]).sum();
                assert!(
                    (dot_orig - dot_rot).abs() < 1e-3,
                    "head_dim={head_dim} h={h} dot mismatch: orig={dot_orig} rot={dot_rot}"
                );
            }
            assert!(
                max_diff(&q_rot, &q) > 0.5,
                "head_dim={head_dim} rotation was unexpectedly near-identity"
            );

            // Involution: R^T(R(q)) == q.
            hadamard_heads(&cuda, &mut q_dev, n_heads, head_dim, false).expect("inv q");
            let mut q_back = vec![0.0f32; len];
            q_dev.download(&cuda, &mut q_back).expect("dl q_back");
            let roundtrip = max_diff(&q_back, &q);
            assert!(
                roundtrip < 1e-5,
                "head_dim={head_dim} roundtrip error {roundtrip} >= 1e-5"
            );
        }
    }

    #[test]
    fn hadamard_out_epilogue_matches_separate_gate_and_quant() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        for &head_dim in &[32usize, 64, 128, 256, 512] {
            let n_head = 6usize;
            let q_dim = n_head * head_dim;
            let blocks = q_dim / 32;
            let attn_init: Vec<f32> = (0..q_dim)
                .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.05)
                .collect();
            for per_head in [false, true] {
                let gate_len = if per_head { n_head } else { q_dim };
                let gate: Vec<f32> = (0..gate_len)
                    .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.15)
                    .collect();
                let gate_dev = cuda.alloc_from(&gate).expect("gate");

                let mut ref_attn = cuda.alloc_from(&attn_init).expect("ref attn");
                let mut ref_xq = cuda.alloc_i8(q_dim).expect("ref xq");
                let mut ref_xs = cuda.alloc_f32(blocks).expect("ref xs");
                hadamard_heads(&cuda, &mut ref_attn, n_head, head_dim, false).expect("inv");
                attn_gate_scale_quant(
                    &cuda,
                    &mut ref_attn,
                    &gate_dev,
                    1,
                    q_dim,
                    n_head,
                    head_dim,
                    per_head,
                    Some(QuantTarget {
                        xq: &mut ref_xq,
                        xs: &mut ref_xs,
                        cols: q_dim,
                    }),
                )
                .expect("ref gate quant");

                let mut got_attn = cuda.alloc_from(&attn_init).expect("got attn");
                let mut got_xq = cuda.alloc_i8(q_dim).expect("got xq");
                let mut got_xs = cuda.alloc_f32(blocks).expect("got xs");
                hadamard_out_epilogue(
                    &cuda,
                    &mut got_attn,
                    n_head,
                    head_dim,
                    Some(AttentionOutEpilogue {
                        gate: Some(&gate_dev),
                        per_head,
                        xq: Some(&mut got_xq),
                        xs: Some(&mut got_xs),
                    }),
                )
                .expect("fused epilogue");

                let mut want_a = vec![0.0f32; q_dim];
                let mut got_a = vec![0.0f32; q_dim];
                let mut want_xs = vec![0.0f32; blocks];
                let mut got_xs_h = vec![0.0f32; blocks];
                let mut want_xq = vec![0i8; q_dim];
                let mut got_xq_h = vec![0i8; q_dim];
                ref_attn.download(&cuda, &mut want_a).unwrap();
                got_attn.download(&cuda, &mut got_a).unwrap();
                ref_xs.download(&cuda, &mut want_xs).unwrap();
                got_xs.download(&cuda, &mut got_xs_h).unwrap();
                ref_xq.download_i8(&cuda, &mut want_xq).unwrap();
                got_xq.download_i8(&cuda, &mut got_xq_h).unwrap();
                assert!(
                    max_diff(&got_a, &want_a) < 1e-5,
                    "hd={head_dim} per_head={per_head} attn mismatch"
                );
                assert!(
                    max_diff(&got_xs_h, &want_xs) < 1e-5,
                    "hd={head_dim} per_head={per_head} xs mismatch"
                );
                assert_eq!(
                    got_xq_h, want_xq,
                    "hd={head_dim} per_head={per_head} xq mismatch"
                );
            }
        }
    }

    #[test]
    fn fp4_kv_decode_prefill_ring_and_outlier_parity() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        for &(head_dim, n_head, kv_heads) in &[
            (32usize, 4usize, 2usize),
            (64, 8, 2),
            (128, 6, 2),
            (256, 4, 2),
            (512, 4, 2),
        ] {
            let n_tokens = 24usize;
            let cache_len = 32usize;
            let kv_stride = kv_heads * head_dim;
            let q_dim = n_head * head_dim;
            let scale = 1.0f32 / (head_dim as f32).sqrt();

            // Include a 15x outlier spike in channel 3 and a DC offset to exercise
            // Hadamard outlier spreading.
            let q_host: Vec<f32> = (0..n_tokens * q_dim)
                .map(|i| (((i * 31 + 17) % 113) as f32 - 56.0) * 0.03)
                .collect();
            let mut k_host: Vec<f32> = (0..n_tokens * kv_stride)
                .map(|i| (((i * 43 + 13) % 97) as f32 - 48.0) * 0.04 + 0.35)
                .collect();
            let mut v_host: Vec<f32> = (0..n_tokens * kv_stride)
                .map(|i| (((i * 23 + 7) % 83) as f32 - 41.0) * 0.05 - 0.25)
                .collect();
            for r in 0..n_tokens {
                for kh in 0..kv_heads {
                    k_host[r * kv_stride + kh * head_dim + 3] += 12.0;
                    v_host[r * kv_stride + kh * head_dim + 5] -= 10.0;
                }
            }

            // Reference F16 attention at the last row (`n_tokens - 1`).
            let q_all = cuda.alloc_from(&q_host).expect("q_all");
            let k_all = cuda.alloc_from(&k_host).expect("k_all");
            let v_all = cuda.alloc_from(&v_host).expect("v_all");
            let mut kf16 = cuda.alloc_f16(cache_len * kv_stride).expect("kf16");
            let mut vf16 = cuda.alloc_f16(cache_len * kv_stride).expect("vf16");
            store_kv_f16_rows(
                &cuda, &mut kf16, &mut vf16, &k_all, &v_all, 0, 0, n_tokens, kv_stride, cache_len,
            )
            .expect("store f16");
            let mut ref_out_all = cuda.alloc_f32(n_tokens * q_dim).expect("ref_out");
            attention_prefill_f16(
                &cuda,
                &q_all,
                None,
                None,
                &kf16,
                &vf16,
                &mut ref_out_all,
                n_tokens,
                0,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                scale,
                0.0,
                0,
                PrefillBias::default(),
            )
            .expect("prefill f16");
            let mut ref_h = vec![0.0f32; n_tokens * q_dim];
            ref_out_all.download(&cuda, &mut ref_h).unwrap();

            // 1. FP4 tiled prefill path.
            let mut k_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 2)).expect("k_fp4");
            let mut ks_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 16)).expect("ks");
            let mut v_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 2)).expect("v_fp4");
            let mut vs_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 16)).expect("vs");
            store_kv_fp4_rows(
                &cuda,
                &mut k_fp4,
                &mut ks_fp4,
                &mut v_fp4,
                &mut vs_fp4,
                &k_all,
                &v_all,
                0,
                0,
                n_tokens,
                kv_heads,
                head_dim,
                kv_stride,
                cache_len,
            )
            .expect("store fp4 rows");

            let mut q_rot = cuda.alloc_from(&q_host).expect("q_rot");
            hadamard_heads(&cuda, &mut q_rot, n_tokens * n_head, head_dim, true).expect("rot q");
            let mut prefill_out = cuda.alloc_f32(n_tokens * q_dim).expect("prefill out");
            attention_prefill_fp4(
                &cuda,
                &q_rot,
                &k_fp4,
                &v_fp4,
                &ks_fp4,
                &vs_fp4,
                &mut prefill_out,
                n_tokens,
                0,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                scale,
                0.0,
                0,
                PrefillBias::default(),
            )
            .expect("prefill fp4");
            hadamard_heads(&cuda, &mut prefill_out, n_tokens * n_head, head_dim, false)
                .expect("unrot prefill");
            let mut prefill_h = vec![0.0f32; n_tokens * q_dim];
            prefill_out.download(&cuda, &mut prefill_h).unwrap();

            // 2. FP4 untiled batch path must match tiled prefill closely.
            let mut batch_out = cuda.alloc_f32(n_tokens * q_dim).expect("batch out");
            attention_batch_fp4_biased(
                &cuda,
                &q_rot,
                &mut batch_out,
                &k_fp4,
                &v_fp4,
                &ks_fp4,
                &vs_fp4,
                n_tokens,
                0,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                cache_len,
                scale,
                0.0,
                0,
                false,
                AttentionBiasInputs::default(),
            )
            .expect("batch fp4");
            hadamard_heads(&cuda, &mut batch_out, n_tokens * n_head, head_dim, false)
                .expect("unrot batch");
            let mut batch_h = vec![0.0f32; n_tokens * q_dim];
            batch_out.download(&cuda, &mut batch_h).unwrap();
            let batch_vs_tiled = max_diff(&batch_h, &prefill_h);
            assert!(
                batch_vs_tiled < 3e-2,
                "hd={head_dim} batch vs tiled fp4 diff {batch_vs_tiled}"
            );

            // 3. Single-token decode path (store_kv_pairs_fp4 + fused R(Q) + decode + inverse).
            let mut dk_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 2)).expect("dk_fp4");
            let mut dks_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 16)).expect("dks");
            let mut dv_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 2)).expect("dv_fp4");
            let mut dvs_fp4 = cuda.alloc_u8(cache_len * (kv_stride / 16)).expect("dvs");
            let mut splits = AttentionSplits::new(&cuda, q_dim, n_head).expect("splits");
            let mut decode_out = cuda.alloc_f32(q_dim).expect("decode out");
            let mut q_row = cuda.alloc_f32(q_dim).expect("q_row");
            for r in 0..n_tokens {
                q_row
                    .upload(&cuda, &q_host[r * q_dim..(r + 1) * q_dim])
                    .unwrap();
                let k_row = k_all.view(r * kv_stride, kv_stride).unwrap();
                let v_row = v_all.view(r * kv_stride, kv_stride).unwrap();
                store_kv_pairs_fp4(
                    &cuda,
                    &mut dk_fp4,
                    &mut dks_fp4,
                    &mut dv_fp4,
                    &mut dvs_fp4,
                    &k_row,
                    &v_row,
                    Some((&mut q_row, n_head)),
                    r,
                    kv_heads,
                    head_dim,
                    kv_stride,
                )
                .expect("store pair fp4");
            }
            attention_decode_fp4_opts(
                &cuda,
                &q_row,
                0,
                &mut decode_out,
                0,
                &mut splits,
                Fp4CacheView {
                    k: &dk_fp4,
                    v: &dv_fp4,
                    k_scales: &dks_fp4,
                    v_scales: &dvs_fp4,
                    cache_len,
                },
                Some((n_tokens - 1, 0)),
                None,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                false,
                scale,
                0.0,
                AttentionBiasInputs::default(),
                None,
                None,
            )
            .expect("decode fp4");
            hadamard_out_epilogue(&cuda, &mut decode_out, n_head, head_dim, None).expect("inv out");
            let mut decode_h = vec![0.0f32; q_dim];
            decode_out.download(&cuda, &mut decode_h).unwrap();

            let last_off = (n_tokens - 1) * q_dim;
            let last_batch = &batch_h[last_off..last_off + q_dim];
            let last_ref = &ref_h[last_off..last_off + q_dim];
            let decode_vs_batch = max_diff(&decode_h, last_batch);
            assert!(
                decode_vs_batch < 1e-4,
                "hd={head_dim} decode vs batch fp4 diff {decode_vs_batch}"
            );

            // Discrimination: rotated FP4 vs F16 reference must be much closer than
            // feeding unrotated Q into the rotated FP4 cache.
            let q_unrot_last = cuda
                .alloc_from(&q_host[last_off..last_off + q_dim])
                .unwrap();
            let mut wrong_out = cuda.alloc_f32(q_dim).unwrap();
            attention_decode_fp4_opts(
                &cuda,
                &q_unrot_last,
                0,
                &mut wrong_out,
                0,
                &mut splits,
                Fp4CacheView {
                    k: &dk_fp4,
                    v: &dv_fp4,
                    k_scales: &dks_fp4,
                    v_scales: &dvs_fp4,
                    cache_len,
                },
                Some((n_tokens - 1, 0)),
                None,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                false,
                scale,
                0.0,
                AttentionBiasInputs::default(),
                None,
                None,
            )
            .expect("wrong decode fp4");
            hadamard_out_epilogue(&cuda, &mut wrong_out, n_head, head_dim, None).unwrap();
            let mut wrong_h = vec![0.0f32; q_dim];
            wrong_out.download(&cuda, &mut wrong_h).unwrap();

            let l2 = |a: &[f32], b: &[f32]| -> f32 {
                let err: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
                let norm: f32 = b.iter().map(|y| y * y).sum();
                (err / norm.max(1e-12)).sqrt()
            };
            let rel_err = l2(&decode_h, last_ref);
            let wrong_err = l2(&wrong_h, last_ref);
            eprintln!(
                "fp4_kv hd={head_dim}: rel_l2={rel_err:.4} wrong_q_l2={wrong_err:.4} decode_vs_batch={decode_vs_batch:.2e} batch_vs_tiled={batch_vs_tiled:.2e}"
            );
            assert!(
                rel_err < 0.25 && wrong_err > rel_err * 3.0,
                "hd={head_dim} fp4 rel_err={rel_err:.4} wrong_err={wrong_err:.4}"
            );

            // 4. Sliding-window ring wrap (window = 8, cache_len = 8, n_tokens = 24).
            let win = 8usize;
            let mut rk_fp4 = cuda.alloc_u8(win * (kv_stride / 2)).expect("rk");
            let mut rks_fp4 = cuda.alloc_u8(win * (kv_stride / 16)).expect("rks");
            let mut rv_fp4 = cuda.alloc_u8(win * (kv_stride / 2)).expect("rv");
            let mut rvs_fp4 = cuda.alloc_u8(win * (kv_stride / 16)).expect("rvs");
            let mut staging = Fp4ChunkStaging::new(&cuda, n_tokens, kv_stride).expect("staging");
            let mut ring_out = cuda.alloc_f32(n_tokens * q_dim).expect("ring_out");
            attention_prefill_fp4_ring(
                &cuda,
                &q_rot,
                &k_all,
                &v_all,
                &mut rk_fp4,
                &mut rv_fp4,
                &mut rks_fp4,
                &mut rvs_fp4,
                &mut staging,
                &mut ring_out,
                n_tokens,
                0,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                win,
                scale,
                0.0,
                win,
                PrefillBias::default(),
            )
            .expect("ring prefill fp4");
            hadamard_heads(&cuda, &mut ring_out, n_tokens * n_head, head_dim, false)
                .expect("unrot ring");
            let mut ring_h = vec![0.0f32; n_tokens * q_dim];
            ring_out.download(&cuda, &mut ring_h).unwrap();

            // Compare final row against decode over the wrapped ring cache.
            let mut ring_dec_out = cuda.alloc_f32(q_dim).unwrap();
            attention_decode_fp4_opts(
                &cuda,
                &q_row,
                0,
                &mut ring_dec_out,
                0,
                &mut splits,
                Fp4CacheView {
                    k: &rk_fp4,
                    v: &rv_fp4,
                    k_scales: &rks_fp4,
                    v_scales: &rvs_fp4,
                    cache_len: win,
                },
                Some((n_tokens - 1, n_tokens - win)),
                None,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                true,
                scale,
                0.0,
                AttentionBiasInputs::default(),
                None,
                None,
            )
            .expect("ring decode fp4");
            hadamard_out_epilogue(&cuda, &mut ring_dec_out, n_head, head_dim, None).unwrap();
            let mut ring_dec_h = vec![0.0f32; q_dim];
            ring_dec_out.download(&cuda, &mut ring_dec_h).unwrap();
            let ring_diff = max_diff(&ring_dec_h, &ring_h[last_off..last_off + q_dim]);
            assert!(
                ring_diff < 3e-2,
                "hd={head_dim} ring prefill vs decode diff {ring_diff}"
            );
        }
    }

    #[test]
    fn apply_mrope_rows_matches_cpu_and_discriminates_against_1d() {
        let _guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let n_rows = 4usize;
        let n_heads = 4usize;
        let head_dim = 256usize;
        let half = 32usize;
        let attn_scale = 0.85f32;
        // Interleaved [11, 11, 10] section layout matching Qwen3.5.
        let axis_map: Vec<i32> = (0..half)
            .map(|i| match i % 3 {
                0 => 0,
                1 => 1,
                _ => 2,
            })
            .collect();
        let pos_thw: Vec<i32> = vec![
            0, 0, 0, //
            1, 4, 2, //
            16005, 13, 7, //
            16006, 200, 95,
        ];
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 10_000_000.0f64.powf(-(i as f64) / half as f64))
            .collect();
        let x_init = det_vec(n_rows * n_heads * head_dim, 0xA17B_3D00);

        let inv_dev = cuda.alloc_from_f64(&inv_freq).unwrap();
        let pos_dev = cuda.alloc_i32(pos_thw.len()).unwrap();
        pos_dev.upload_i32(&cuda, &pos_thw).unwrap();
        let axis_dev = cuda.alloc_i32(axis_map.len()).unwrap();
        axis_dev.upload_i32(&cuda, &axis_map).unwrap();

        let mut x_mrope = cuda.alloc_from(&x_init).unwrap();
        apply_mrope_rows(
            &cuda,
            &mut x_mrope,
            &inv_dev,
            &pos_dev,
            &axis_dev,
            attn_scale,
            head_dim,
            half,
            n_heads,
            n_rows,
        )
        .unwrap();
        let mut got = vec![0.0f32; x_init.len()];
        x_mrope.download(&cuda, &mut got).unwrap();

        // Scalar f64 reference.
        let mut want = x_init.clone();
        for row in 0..n_rows {
            let thw = &pos_thw[row * 3..row * 3 + 3];
            for head in 0..n_heads {
                let base = (row * n_heads + head) * head_dim;
                for (i, &axis) in axis_map.iter().enumerate() {
                    let angle = thw[axis as usize] as f64 * inv_freq[i];
                    let c = (angle.cos() as f32) * attn_scale;
                    let s = (angle.sin() as f32) * attn_scale;
                    let x0 = want[base + i];
                    let x1 = want[base + i + half];
                    want[base + i] = x0 * c - x1 * s;
                    want[base + i + half] = x0 * s + x1 * c;
                }
            }
        }
        let residual = max_diff(&got, &want);

        // Unrotated tail [2*half..head_dim) must remain bit-identical.
        for row in 0..n_rows {
            for head in 0..n_heads {
                let base = (row * n_heads + head) * head_dim;
                for d in (2 * half)..head_dim {
                    assert_eq!(
                        got[base + d].to_bits(),
                        x_init[base + d].to_bits(),
                        "tail modified at row={row} head={head} d={d}"
                    );
                }
            }
        }

        // Discriminate against 1D apply_rope_rows starting at t0 = 16005.
        let mut x_1d = cuda.alloc_from(&x_init).unwrap();
        apply_rope_rows(
            &cuda, &mut x_1d, &inv_dev, 16005, attn_scale, head_dim, half, n_heads, n_rows,
        )
        .unwrap();
        let mut got_1d = vec![0.0f32; x_init.len()];
        x_1d.download(&cuda, &mut got_1d).unwrap();
        let disc_1d = max_diff(&got, &got_1d);

        // Diagonal [p, p, p] must match 1D apply_rope_rows bit-for-bit, and
        // attn_scale == 0.0 must map to 1.0.
        let diag_pos: Vec<i32> = (0..n_rows)
            .flat_map(|r| {
                let p = 50 + r as i32;
                [p, p, p]
            })
            .collect();
        let diag_dev = cuda.alloc_i32(diag_pos.len()).unwrap();
        diag_dev.upload_i32(&cuda, &diag_pos).unwrap();
        let mut x_diag = cuda.alloc_from(&x_init).unwrap();
        apply_mrope_rows(
            &cuda,
            &mut x_diag,
            &inv_dev,
            &diag_dev,
            &axis_dev,
            0.0,
            head_dim,
            half,
            n_heads,
            n_rows,
        )
        .unwrap();
        let mut x_1d_diag = cuda.alloc_from(&x_init).unwrap();
        apply_rope_rows(
            &cuda,
            &mut x_1d_diag,
            &inv_dev,
            50,
            0.0,
            head_dim,
            half,
            n_heads,
            n_rows,
        )
        .unwrap();
        let mut got_diag = vec![0.0f32; x_init.len()];
        let mut got_1d_diag = vec![0.0f32; x_init.len()];
        x_diag.download(&cuda, &mut got_diag).unwrap();
        x_1d_diag.download(&cuda, &mut got_1d_diag).unwrap();
        assert_eq!(
            got_diag.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got_1d_diag.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "diagonal MRoPE [p,p,p] should match 1D RoPE bit-for-bit"
        );

        // Validation checks: reject f32 inv_freq and f32 pos_thw/axis_map.
        let bad_f32_inv = cuda.alloc_from(&vec![1.0f32; half]).unwrap();
        assert!(
            apply_mrope_rows(
                &cuda,
                &mut x_mrope,
                &bad_f32_inv,
                &pos_dev,
                &axis_dev,
                1.0,
                head_dim,
                half,
                n_heads,
                n_rows,
            )
            .is_err()
        );
        let bad_f32_pos = cuda.alloc_from(&vec![0.0f32; pos_thw.len()]).unwrap();
        assert!(
            apply_mrope_rows(
                &cuda,
                &mut x_mrope,
                &inv_dev,
                &bad_f32_pos,
                &axis_dev,
                1.0,
                head_dim,
                half,
                n_heads,
                n_rows,
            )
            .is_err()
        );
        let short_pos = cuda.alloc_i32(pos_thw.len() - 1).unwrap();
        assert!(
            apply_mrope_rows(
                &cuda,
                &mut x_mrope,
                &inv_dev,
                &short_pos,
                &axis_dev,
                1.0,
                head_dim,
                half,
                n_heads,
                n_rows,
            )
            .is_err()
        );

        eprintln!("apply_mrope_rows: max_diff={residual:.2e} disc_vs_1d={disc_1d:.4}");
        assert!(residual < 1e-5, "MRoPE residual too large: {residual}");
        assert!(
            disc_1d > 0.1,
            "MRoPE failed to discriminate vs 1D RoPE: {disc_1d}"
        );
    }
}
