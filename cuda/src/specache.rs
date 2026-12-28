//! Safe wrappers for SpeCache CUDA kernels (`cuda/kernels/specache.cu`).
//!
//! Covers:
//! 1. Per-channel calibration statistics (`mean`, `rms`, `inv_rms`) over prefill keys.
//! 2. 1-bit (6 B / 32 elems) and 2-bit (12 B / 32 elems) key proxy quantization.
//! 3. GQA proxy softmax-mass scoring and deterministic Top-K selection in bounded scratch.
//! 4. Head-major exact VRAM KV cache append (current token) and batch miss scatter (F16 / Q8).
//! 5. Exact GQA online-softmax attention over gathered VRAM slots (F16 / Q8).
//! 6. Exact FlashAttention-style online-softmax tile merge for chunked long prefill (F16 / Q8).

use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, count, dim};

/// Elements per SpeCache key proxy block.
pub const SPECACHE_PROXY_BLOCK: usize = 32;

/// Maximum Top-K supported by the shared-memory bitonic selector.
pub const SPECACHE_MAX_TOP_K: usize = 2048;

/// Maximum chunk parallelism used by [`specache_score_proxy_topk`].
pub const SPECACHE_MAX_SCORE_CHUNKS: usize = 64;

/// Bit width of the VRAM key proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecacheProxyBits {
    /// 1-bit sign mask (`u32`) + MSE-optimal absmean `f16` scale = 6 bytes per 32 elements.
    OneBit = 1,
    /// 2-bit asymmetric uniform codes (`2 * u32`) + `f16` scale + `f16` zero-point = 12 bytes per 32 elements.
    TwoBit = 2,
}

impl SpecacheProxyBits {
    /// Proxy bit width (`1` or `2`).
    pub const fn bits(self) -> usize {
        self as usize
    }

    /// Packed bytes per 32-element block in VRAM.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::OneBit => 6,
            Self::TwoBit => 12,
        }
    }

    /// Packed bytes per token row of width `kv_stride` (requires `kv_stride % 32 == 0`).
    pub const fn row_bytes(self, kv_stride: usize) -> usize {
        (kv_stride / SPECACHE_PROXY_BLOCK) * self.block_bytes()
    }
}

/// Read-only view of an exact F16, Q8, or FP4 KV buffer pair (head-major cache
/// or contiguous staging / prefill tile).
pub enum SpecacheKvCache<'a> {
    /// Half-precision K and V buffers (`DType::F16`).
    F16 {
        k: &'a DeviceBuffer,
        v: &'a DeviceBuffer,
    },
    /// Symmetric per-32-block Q8 K and V buffers (`DType::I8`) plus `DType::F32` scales.
    Q8 {
        k_q8: &'a DeviceBuffer,
        k_scales: &'a DeviceBuffer,
        v_q8: &'a DeviceBuffer,
        v_scales: &'a DeviceBuffer,
    },
    /// Hadamard-rotated FP4 (E2M1) packed nibble buffers (`DType::U8`) plus
    /// per-16 OCP FP8 E4M3 scale buffers (`DType::U8`).
    Fp4 {
        k_fp4: &'a DeviceBuffer,
        k_scales: &'a DeviceBuffer,
        v_fp4: &'a DeviceBuffer,
        v_scales: &'a DeviceBuffer,
    },
}

/// Mutable view of a head-major exact F16, Q8, or FP4 VRAM KV cache
/// (`[kv_heads, total_slots, head_dim]`).
pub enum SpecacheKvCacheMut<'a> {
    /// Half-precision K and V cache buffers (`DType::F16`).
    F16 {
        k: &'a mut DeviceBuffer,
        v: &'a mut DeviceBuffer,
    },
    /// Symmetric per-32-block Q8 K and V cache buffers (`DType::I8`) plus `DType::F32` scales.
    Q8 {
        k_q8: &'a mut DeviceBuffer,
        k_scales: &'a mut DeviceBuffer,
        v_q8: &'a mut DeviceBuffer,
        v_scales: &'a mut DeviceBuffer,
    },
    /// Hadamard-rotated FP4 (E2M1) packed nibble cache buffers (`DType::U8`) plus
    /// per-16 OCP FP8 E4M3 scale buffers (`DType::U8`).
    Fp4 {
        k_fp4: &'a mut DeviceBuffer,
        k_scales: &'a mut DeviceBuffer,
        v_fp4: &'a mut DeviceBuffer,
        v_scales: &'a mut DeviceBuffer,
    },
}

struct KvConstPtrs {
    k_f16: *const u16,
    v_f16: *const u16,
    k_q8: *const i8,
    k_scales: *const f32,
    v_q8: *const i8,
    v_scales: *const f32,
    k_fp4: *const u8,
    k_fp4_scales: *const u8,
    v_fp4: *const u8,
    v_fp4_scales: *const u8,
    kv_mode: i32,
}

struct KvMutPtrs {
    k_f16: *mut u16,
    v_f16: *mut u16,
    k_q8: *mut i8,
    k_scales: *mut f32,
    v_q8: *mut i8,
    v_scales: *mut f32,
    k_fp4: *mut u8,
    k_fp4_scales: *mut u8,
    v_fp4: *mut u8,
    v_fp4_scales: *mut u8,
    kv_mode: i32,
}

fn validate_fp4_head_dim(head_dim: usize, op: &'static str) -> Result<(), CudaError> {
    if !matches!(head_dim, 32 | 64 | 128 | 256 | 512) {
        return Err(CudaError::invalid(
            op,
            format!("FP4 SpeCache requires head_dim in {{32, 64, 128, 256, 512}}, got {head_dim}"),
        ));
    }
    Ok(())
}

fn validate_kv_const(
    cache: SpecacheKvCache<'_>,
    rows: usize,
    head_dim: usize,
    op: &'static str,
) -> Result<KvConstPtrs, CudaError> {
    match cache {
        SpecacheKvCache::F16 { k, v } => {
            if k.dtype() != DType::F16 || v.dtype() != DType::F16 {
                return Err(CudaError::invalid(
                    op,
                    "F16 KV buffers must have DType::F16",
                ));
            }
            let elem_need = rows
                .checked_mul(head_dim)
                .ok_or_else(|| CudaError::invalid(op, "KV element count overflows"))?;
            if elem_need > 0 {
                k.require_len(elem_need, op)?;
                v.require_len(elem_need, op)?;
            }
            Ok(KvConstPtrs {
                k_f16: k.u16_const(op)?,
                v_f16: v.u16_const(op)?,
                k_q8: std::ptr::null(),
                k_scales: std::ptr::null(),
                v_q8: std::ptr::null(),
                v_scales: std::ptr::null(),
                k_fp4: std::ptr::null(),
                k_fp4_scales: std::ptr::null(),
                v_fp4: std::ptr::null(),
                v_fp4_scales: std::ptr::null(),
                kv_mode: 0,
            })
        }
        SpecacheKvCache::Q8 {
            k_q8,
            k_scales,
            v_q8,
            v_scales,
        } => {
            let elem_need = rows
                .checked_mul(head_dim)
                .ok_or_else(|| CudaError::invalid(op, "KV element count overflows"))?;
            let scale_need = rows
                .checked_mul(head_dim.div_ceil(SPECACHE_PROXY_BLOCK))
                .ok_or_else(|| CudaError::invalid(op, "KV scale count overflows"))?;
            if elem_need > 0 {
                k_q8.require_len(elem_need, op)?;
                v_q8.require_len(elem_need, op)?;
                k_scales.require_len(scale_need, op)?;
                v_scales.require_len(scale_need, op)?;
            }
            Ok(KvConstPtrs {
                k_f16: std::ptr::null(),
                v_f16: std::ptr::null(),
                k_q8: k_q8.i8_const(op)?,
                k_scales: k_scales.f32_const(op)?,
                v_q8: v_q8.i8_const(op)?,
                v_scales: v_scales.f32_const(op)?,
                k_fp4: std::ptr::null(),
                k_fp4_scales: std::ptr::null(),
                v_fp4: std::ptr::null(),
                v_fp4_scales: std::ptr::null(),
                kv_mode: 1,
            })
        }
        SpecacheKvCache::Fp4 {
            k_fp4,
            k_scales,
            v_fp4,
            v_scales,
        } => {
            validate_fp4_head_dim(head_dim, op)?;
            let packed_need = rows
                .checked_mul(head_dim / 2)
                .ok_or_else(|| CudaError::invalid(op, "FP4 packed byte count overflows"))?;
            let scale_need = rows
                .checked_mul(head_dim / 16)
                .ok_or_else(|| CudaError::invalid(op, "FP4 scale byte count overflows"))?;
            if packed_need > 0 {
                k_fp4.require_len(packed_need, op)?;
                v_fp4.require_len(packed_need, op)?;
                k_scales.require_len(scale_need, op)?;
                v_scales.require_len(scale_need, op)?;
            }
            Ok(KvConstPtrs {
                k_f16: std::ptr::null(),
                v_f16: std::ptr::null(),
                k_q8: std::ptr::null(),
                k_scales: std::ptr::null(),
                v_q8: std::ptr::null(),
                v_scales: std::ptr::null(),
                k_fp4: k_fp4.u8_const(op)?,
                k_fp4_scales: k_scales.u8_const(op)?,
                v_fp4: v_fp4.u8_const(op)?,
                v_fp4_scales: v_scales.u8_const(op)?,
                kv_mode: 2,
            })
        }
    }
}

fn validate_kv_mut(
    cache: SpecacheKvCacheMut<'_>,
    rows: usize,
    head_dim: usize,
    op: &'static str,
) -> Result<KvMutPtrs, CudaError> {
    match cache {
        SpecacheKvCacheMut::F16 { k, v } => {
            if k.dtype() != DType::F16 || v.dtype() != DType::F16 {
                return Err(CudaError::invalid(
                    op,
                    "F16 KV buffers must have DType::F16",
                ));
            }
            let elem_need = rows
                .checked_mul(head_dim)
                .ok_or_else(|| CudaError::invalid(op, "KV element count overflows"))?;
            k.require_len(elem_need, op)?;
            v.require_len(elem_need, op)?;
            Ok(KvMutPtrs {
                k_f16: k.u16_ptr(op)?,
                v_f16: v.u16_ptr(op)?,
                k_q8: std::ptr::null_mut(),
                k_scales: std::ptr::null_mut(),
                v_q8: std::ptr::null_mut(),
                v_scales: std::ptr::null_mut(),
                k_fp4: std::ptr::null_mut(),
                k_fp4_scales: std::ptr::null_mut(),
                v_fp4: std::ptr::null_mut(),
                v_fp4_scales: std::ptr::null_mut(),
                kv_mode: 0,
            })
        }
        SpecacheKvCacheMut::Q8 {
            k_q8,
            k_scales,
            v_q8,
            v_scales,
        } => {
            let elem_need = rows
                .checked_mul(head_dim)
                .ok_or_else(|| CudaError::invalid(op, "KV element count overflows"))?;
            let scale_need = rows
                .checked_mul(head_dim.div_ceil(SPECACHE_PROXY_BLOCK))
                .ok_or_else(|| CudaError::invalid(op, "KV scale count overflows"))?;
            k_q8.require_len(elem_need, op)?;
            v_q8.require_len(elem_need, op)?;
            k_scales.require_len(scale_need, op)?;
            v_scales.require_len(scale_need, op)?;
            Ok(KvMutPtrs {
                k_f16: std::ptr::null_mut(),
                v_f16: std::ptr::null_mut(),
                k_q8: k_q8.i8_ptr(op)?,
                k_scales: k_scales.f32_ptr(op)?,
                v_q8: v_q8.i8_ptr(op)?,
                v_scales: v_scales.f32_ptr(op)?,
                k_fp4: std::ptr::null_mut(),
                k_fp4_scales: std::ptr::null_mut(),
                v_fp4: std::ptr::null_mut(),
                v_fp4_scales: std::ptr::null_mut(),
                kv_mode: 1,
            })
        }
        SpecacheKvCacheMut::Fp4 {
            k_fp4,
            k_scales,
            v_fp4,
            v_scales,
        } => {
            validate_fp4_head_dim(head_dim, op)?;
            let packed_need = rows
                .checked_mul(head_dim / 2)
                .ok_or_else(|| CudaError::invalid(op, "FP4 packed byte count overflows"))?;
            let scale_need = rows
                .checked_mul(head_dim / 16)
                .ok_or_else(|| CudaError::invalid(op, "FP4 scale byte count overflows"))?;
            k_fp4.require_len(packed_need, op)?;
            v_fp4.require_len(packed_need, op)?;
            k_scales.require_len(scale_need, op)?;
            v_scales.require_len(scale_need, op)?;
            Ok(KvMutPtrs {
                k_f16: std::ptr::null_mut(),
                v_f16: std::ptr::null_mut(),
                k_q8: std::ptr::null_mut(),
                k_scales: std::ptr::null_mut(),
                v_q8: std::ptr::null_mut(),
                v_scales: std::ptr::null_mut(),
                k_fp4: k_fp4.u8_ptr(op)?,
                k_fp4_scales: k_scales.u8_ptr(op)?,
                v_fp4: v_fp4.u8_ptr(op)?,
                v_fp4_scales: v_scales.u8_ptr(op)?,
                kv_mode: 2,
            })
        }
    }
}

const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// Returns the scratch buffer size in bytes (`DType::U8`) required by
/// [`specache_score_proxy_topk`] for the given dimensions and upper bound on
/// `middle_len`.
///
/// The scratch footprint is strictly bounded by [`SPECACHE_MAX_SCORE_CHUNKS`]
/// regardless of how large `middle_len` grows (e.g. ~545 KiB at `n_head = 64,
/// kv_heads = 8, top_k = 128` even for 256K+ context).
pub fn specache_score_scratch_bytes(
    n_head: usize,
    kv_heads: usize,
    middle_len: usize,
    top_k: usize,
) -> usize {
    let n_chunks = if middle_len <= 1024 {
        1
    } else {
        middle_len
            .div_ceil(512)
            .min(SPECACHE_MAX_SCORE_CHUNKS)
            .min(middle_len)
            .max(1)
    };
    let part_bytes = align256(n_chunks.saturating_mul(n_head).saturating_mul(4));
    let head_bytes = align256(n_head.saturating_mul(4));
    let chunk_topk_bytes = if n_chunks > 1 {
        align256(
            kv_heads
                .saturating_mul(n_chunks)
                .saturating_mul(top_k)
                .saturating_mul(8),
        )
    } else {
        0
    };
    let total = part_bytes
        .saturating_mul(2)
        .saturating_add(head_bytes.saturating_mul(2))
        .saturating_add(chunk_topk_bytes);
    total.max(256)
}

/// Computes per-channel calibration statistics (`mean`, `rms`, `inv_rms`, each
/// `[kv_stride]` F32) over `n_rows` F32 keys (`[n_rows, kv_stride]`) using
/// F64 accumulation and the `1e-5` RMS floor matching CPU SpeCache.
pub fn specache_calib_stats(
    cuda: &Cuda,
    keys: &DeviceBuffer,
    mean_out: &mut DeviceBuffer,
    rms_out: &mut DeviceBuffer,
    inv_rms_out: &mut DeviceBuffer,
    n_rows: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecacheCalibStatsF32";
    let keys_need = n_rows
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * kv_stride overflows"))?;
    keys.require_len(keys_need, OP)?;
    mean_out.require_len(kv_stride, OP)?;
    rms_out.require_len(kv_stride, OP)?;
    inv_rms_out.require_len(kv_stride, OP)?;

    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let kv_stride_c = dim(OP, "kv_stride", kv_stride)?;
    let keys_ptr = keys.f32_const(OP)?;
    let mean_ptr = mean_out.f32_ptr(OP)?;
    let rms_ptr = rms_out.f32_ptr(OP)?;
    let inv_rms_ptr = inv_rms_out.f32_ptr(OP)?;

    // SAFETY: all buffers match their checked F32 lengths on a live stream.
    check(
        unsafe {
            ffi::mantleCudaSpecacheCalibStatsF32(
                keys_ptr,
                mean_ptr,
                rms_ptr,
                inv_rms_ptr,
                n_rows_c,
                kv_stride_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Quantizes `n_rows >= 1` F32 keys (`[n_rows, kv_stride]`) into 1-bit or
/// 2-bit channel-calibrated proxy blocks in `proxy_out` (`DType::U8`) at
/// positions `[start_pos .. start_pos + n_rows)`.
#[allow(clippy::too_many_arguments)]
pub fn specache_quantize_keys(
    cuda: &Cuda,
    keys: &DeviceBuffer,
    mean: Option<&DeviceBuffer>,
    inv_rms: Option<&DeviceBuffer>,
    proxy_out: &mut DeviceBuffer,
    start_pos: usize,
    n_rows: usize,
    kv_stride: usize,
    bits: SpecacheProxyBits,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecacheQuantizeKeys";
    if !kv_stride.is_multiple_of(SPECACHE_PROXY_BLOCK) {
        return Err(CudaError::invalid(
            OP,
            format!("kv_stride {kv_stride} must be a multiple of {SPECACHE_PROXY_BLOCK}"),
        ));
    }
    let keys_need = n_rows
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * kv_stride overflows"))?;
    let end_pos = start_pos
        .checked_add(n_rows)
        .ok_or_else(|| CudaError::invalid(OP, "start_pos + n_rows overflows"))?;
    let proxy_need = end_pos
        .checked_mul(bits.row_bytes(kv_stride))
        .ok_or_else(|| CudaError::invalid(OP, "proxy byte length overflows"))?;
    keys.require_len(keys_need, OP)?;
    proxy_out.require_len(proxy_need, OP)?;

    let (mean_ptr, inv_rms_ptr) = match (mean, inv_rms) {
        (Some(m), Some(ir)) => {
            m.require_len(kv_stride, OP)?;
            ir.require_len(kv_stride, OP)?;
            (m.f32_const(OP)?, ir.f32_const(OP)?)
        }
        (None, None) => (std::ptr::null(), std::ptr::null()),
        _ => {
            return Err(CudaError::invalid(
                OP,
                "mean and inv_rms must both be Some or both None",
            ));
        }
    };

    let start_c = count(OP, "start_pos", start_pos)?;
    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let kv_stride_c = dim(OP, "kv_stride", kv_stride)?;
    let bits_c = bits.bits() as i32;
    let keys_ptr = keys.f32_const(OP)?;
    let proxy_ptr = proxy_out.u8_ptr(OP)?;

    // SAFETY: `keys`, optional calibration buffers, and `proxy_out` cover
    // their verified ranges on a live stream.
    check(
        unsafe {
            ffi::mantleCudaSpecacheQuantizeKeys(
                keys_ptr,
                mean_ptr,
                inv_rms_ptr,
                proxy_ptr,
                start_c,
                n_rows_c,
                kv_stride_c,
                bits_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Scores query `q` (`[n_head, head_dim]` F32) against proxy keys in
/// `[middle_start .. middle_end)` using `q_eff = q * rms` (when `rms` is
/// `Some`) and `inv_sqrt_d`, sums softmax probability mass across each GQA
/// query group into per-KV-head importance scores, and selects deterministic
/// Top-K middle positions (`[kv_heads, top_k]` I32, sorted ascending, ties
/// broken by smaller position).
///
/// When `middle_end - middle_start < top_k`, fills the remaining slots in each
/// KV head's row with `-1`.
#[allow(clippy::too_many_arguments)]
pub fn specache_score_proxy_topk(
    cuda: &Cuda,
    q: &DeviceBuffer,
    rms: Option<&DeviceBuffer>,
    proxy: &DeviceBuffer,
    out_pos: &mut DeviceBuffer,
    scratch: &mut DeviceBuffer,
    middle_start: usize,
    middle_end: usize,
    top_k: usize,
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    bits: SpecacheProxyBits,
    inv_sqrt_d: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecacheScoreProxyTopK";
    if middle_end < middle_start {
        return Err(CudaError::invalid(
            OP,
            format!("middle_end ({middle_end}) < middle_start ({middle_start})"),
        ));
    }
    if kv_heads == 0 || !n_head.is_multiple_of(kv_heads) {
        return Err(CudaError::invalid(
            OP,
            format!("n_head ({n_head}) must be a positive multiple of kv_heads ({kv_heads})"),
        ));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(SPECACHE_PROXY_BLOCK) {
        return Err(CudaError::invalid(
            OP,
            format!("head_dim ({head_dim}) must be a positive multiple of {SPECACHE_PROXY_BLOCK}"),
        ));
    }
    if top_k == 0 || top_k > SPECACHE_MAX_TOP_K {
        return Err(CudaError::invalid(
            OP,
            format!("top_k ({top_k}) must be in 1..={SPECACHE_MAX_TOP_K}"),
        ));
    }

    let kv_stride = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * head_dim overflows"))?;
    let q_need = n_head
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "n_head * head_dim overflows"))?;
    let out_need = kv_heads
        .checked_mul(top_k)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * top_k overflows"))?;
    let proxy_need = middle_end
        .checked_mul(bits.row_bytes(kv_stride))
        .ok_or_else(|| CudaError::invalid(OP, "proxy byte size overflows"))?;
    let middle_len = middle_end - middle_start;
    let scratch_need = specache_score_scratch_bytes(n_head, kv_heads, middle_len, top_k);

    q.require_len(q_need, OP)?;
    if proxy_need > 0 {
        proxy.require_len(proxy_need, OP)?;
    }
    out_pos.require_len(out_need, OP)?;
    scratch.require_len(scratch_need, OP)?;

    let rms_ptr = match rms {
        Some(r) => {
            r.require_len(kv_stride, OP)?;
            r.f32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let q_ptr = q.f32_const(OP)?;
    let proxy_ptr = proxy.u8_const(OP)?;
    let out_ptr = out_pos.i32_ptr(OP)?;
    let scratch_ptr = scratch.u8_ptr(OP)?;

    let mid_start_c = count(OP, "middle_start", middle_start)?;
    let mid_end_c = count(OP, "middle_end", middle_end)?;
    let top_k_c = dim(OP, "top_k", top_k)?;
    let n_head_c = dim(OP, "n_head", n_head)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;

    // SAFETY: all device pointers and scratch byte capacity were validated above.
    check(
        unsafe {
            ffi::mantleCudaSpecacheScoreProxyTopK(
                q_ptr,
                rms_ptr,
                proxy_ptr,
                out_ptr,
                scratch_ptr,
                scratch.len(),
                mid_start_c,
                mid_end_c,
                top_k_c,
                n_head_c,
                kv_heads_c,
                head_dim_c,
                bits.bits() as i32,
                inv_sqrt_d,
                softcap,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Appends one token's `(k_f32, v_f32)` (`[kv_heads, head_dim]` F32) into the
/// head-major exact VRAM cache (`[kv_heads, total_slots, head_dim]`, F16 or Q8).
///
/// When `head_slots` is `Some`, each KV head writes to `head_slots[kv_h]`;
/// otherwise every KV head writes to `uniform_slot`.
#[allow(clippy::too_many_arguments)]
pub fn specache_append_kv(
    cuda: &Cuda,
    k_f32: &DeviceBuffer,
    v_f32: &DeviceBuffer,
    cache: SpecacheKvCacheMut<'_>,
    head_slots: Option<&DeviceBuffer>,
    uniform_slot: usize,
    kv_heads: usize,
    total_slots: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    specache_append_kv_with_mirror(
        cuda,
        k_f32,
        v_f32,
        cache,
        None,
        head_slots,
        uniform_slot,
        kv_heads,
        total_slots,
        head_dim,
    )
}

/// Fused Tier-1 VRAM append plus optional contiguous row mirror (`[kv_heads * head_dim]`)
/// for async D2H Tier-3 staging, converting `(k_f32, v_f32)` once in a single
/// kernel launch.
#[allow(clippy::too_many_arguments)]
pub fn specache_append_kv_with_mirror(
    cuda: &Cuda,
    k_f32: &DeviceBuffer,
    v_f32: &DeviceBuffer,
    cache: SpecacheKvCacheMut<'_>,
    mirror: Option<SpecacheKvCacheMut<'_>>,
    head_slots: Option<&DeviceBuffer>,
    uniform_slot: usize,
    kv_heads: usize,
    total_slots: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecacheAppendKV";
    let kv_stride = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * head_dim overflows"))?;
    let cache_rows = kv_heads
        .checked_mul(total_slots)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * total_slots overflows"))?;

    k_f32.require_len(kv_stride, OP)?;
    v_f32.require_len(kv_stride, OP)?;
    let dst = validate_kv_mut(cache, cache_rows, head_dim, OP)?;
    let (mk_f16, mv_f16, mk_q8, mks, mv_q8, mvs, mk_fp4, mk_fp4_s, mv_fp4, mv_fp4_s) = match mirror
    {
        Some(m) => {
            let md = validate_kv_mut(m, kv_heads, head_dim, OP)?;
            if md.kv_mode != dst.kv_mode {
                return Err(CudaError::invalid(
                    OP,
                    "mirror dtype must match exact cache dtype",
                ));
            }
            (
                md.k_f16,
                md.v_f16,
                md.k_q8,
                md.k_scales,
                md.v_q8,
                md.v_scales,
                md.k_fp4,
                md.k_fp4_scales,
                md.v_fp4,
                md.v_fp4_scales,
            )
        }
        None => (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ),
    };
    let head_slots_ptr = match head_slots {
        Some(slots) => {
            slots.require_len(kv_heads, OP)?;
            slots.i32_const(OP)?
        }
        None => {
            if uniform_slot >= total_slots {
                return Err(CudaError::invalid(
                    OP,
                    format!("uniform_slot ({uniform_slot}) >= total_slots ({total_slots})"),
                ));
            }
            std::ptr::null()
        }
    };

    let k_ptr = k_f32.f32_const(OP)?;
    let v_ptr = v_f32.f32_const(OP)?;
    let uniform_slot_c = count(OP, "uniform_slot", uniform_slot)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let total_slots_c = dim(OP, "total_slots", total_slots)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;

    // SAFETY: input K/V rows, optional slot array, head-major cache buffers,
    // and optional contiguous mirror row were bounds- and dtype-checked above.
    check(
        unsafe {
            ffi::mantleCudaSpecacheAppendKV(
                k_ptr,
                v_ptr,
                dst.k_f16,
                dst.v_f16,
                dst.k_q8,
                dst.k_scales,
                dst.v_q8,
                dst.v_scales,
                dst.k_fp4,
                dst.k_fp4_scales,
                dst.v_fp4,
                dst.v_fp4_scales,
                mk_f16,
                mv_f16,
                mk_q8,
                mks,
                mv_q8,
                mvs,
                mk_fp4,
                mk_fp4_s,
                mv_fp4,
                mv_fp4_s,
                head_slots_ptr,
                uniform_slot_c,
                kv_heads_c,
                total_slots_c,
                head_dim_c,
                dst.kv_mode,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Appends `n_rows` consecutive prefill KV rows (`[n_rows, kv_heads, head_dim]`)
/// into the head-major VRAM exact cache starting at `start_slot`.
#[allow(clippy::too_many_arguments)]
pub fn specache_append_kv_rows(
    cuda: &Cuda,
    k_f32: &DeviceBuffer,
    v_f32: &DeviceBuffer,
    cache: SpecacheKvCacheMut<'_>,
    start_slot: usize,
    n_rows: usize,
    kv_heads: usize,
    total_slots: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecacheAppendKVRows";
    if n_rows == 0 {
        return Ok(());
    }
    let kv_stride = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * head_dim overflows"))?;
    let total_elems = n_rows
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * kv_stride overflows"))?;
    let cache_rows = kv_heads
        .checked_mul(total_slots)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * total_slots overflows"))?;
    if start_slot
        .checked_add(n_rows)
        .is_none_or(|end| end > total_slots)
    {
        return Err(CudaError::invalid(
            OP,
            format!("range {start_slot}..+{n_rows} exceeds total_slots ({total_slots})"),
        ));
    }
    k_f32.require_len(total_elems, OP)?;
    v_f32.require_len(total_elems, OP)?;
    let dst = validate_kv_mut(cache, cache_rows, head_dim, OP)?;
    let k_base = k_f32.f32_const(OP)?;
    let v_base = v_f32.f32_const(OP)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let total_slots_c = dim(OP, "total_slots", total_slots)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;

    let mut off = 0usize;
    while off < n_rows {
        let take = (n_rows - off).min(65_535);
        let elem_off = off * kv_stride;
        let slot_c = count(OP, "start_slot", start_slot + off)?;
        let take_c = dim(OP, "n_rows", take)?;
        // SAFETY: input K/V slices and cache buffers were bounds-checked above.
        check(
            unsafe {
                ffi::mantleCudaSpecacheAppendKVRows(
                    k_base.add(elem_off),
                    v_base.add(elem_off),
                    dst.k_f16,
                    dst.v_f16,
                    dst.k_q8,
                    dst.k_scales,
                    dst.v_q8,
                    dst.v_scales,
                    dst.k_fp4,
                    dst.k_fp4_scales,
                    dst.v_fp4,
                    dst.v_fp4_scales,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    slot_c,
                    take_c,
                    kv_heads_c,
                    total_slots_c,
                    head_dim_c,
                    dst.kv_mode,
                    cuda.stream,
                )
            },
            OP,
        )?;
        off += take;
    }
    Ok(())
}

/// Batch-scatters `n_misses` fetched `(K, V)` head-rows from contiguous staging
/// buffers (`[n_misses, head_dim]`, F16, Q8, or FP4) into the head-major exact
/// VRAM cache (`[kv_heads, total_slots, head_dim]`) using `miss_desc`
/// (`[n_misses * 2]` I32 pairs `(kv_h, slot_idx)`).
#[allow(clippy::too_many_arguments)]
pub fn specache_scatter_misses(
    cuda: &Cuda,
    src: SpecacheKvCache<'_>,
    cache: SpecacheKvCacheMut<'_>,
    miss_desc: &DeviceBuffer,
    n_misses: usize,
    kv_heads: usize,
    total_slots: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecacheScatterMisses";
    if n_misses == 0 {
        return Ok(());
    }
    let cache_rows = kv_heads
        .checked_mul(total_slots)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * total_slots overflows"))?;
    let desc_need = n_misses
        .checked_mul(2)
        .ok_or_else(|| CudaError::invalid(OP, "miss_desc length overflows"))?;

    let src_ptrs = validate_kv_const(src, n_misses, head_dim, OP)?;
    let dst_ptrs = validate_kv_mut(cache, cache_rows, head_dim, OP)?;
    if src_ptrs.kv_mode != dst_ptrs.kv_mode {
        return Err(CudaError::invalid(
            OP,
            "staging and cache KV dtypes must match (F16, Q8, or FP4)",
        ));
    }
    miss_desc.require_len(desc_need, OP)?;
    let desc_ptr = miss_desc.i32_const(OP)?;

    let n_misses_c = dim(OP, "n_misses", n_misses)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let total_slots_c = dim(OP, "total_slots", total_slots)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;

    // SAFETY: staging buffers, cache buffers, and descriptor pairs were validated above.
    check(
        unsafe {
            ffi::mantleCudaSpecacheScatterMisses(
                src_ptrs.k_f16,
                src_ptrs.v_f16,
                src_ptrs.k_q8,
                src_ptrs.k_scales,
                src_ptrs.v_q8,
                src_ptrs.v_scales,
                src_ptrs.k_fp4,
                src_ptrs.k_fp4_scales,
                src_ptrs.v_fp4,
                src_ptrs.v_fp4_scales,
                dst_ptrs.k_f16,
                dst_ptrs.v_f16,
                dst_ptrs.k_q8,
                dst_ptrs.k_scales,
                dst_ptrs.v_q8,
                dst_ptrs.v_scales,
                dst_ptrs.k_fp4,
                dst_ptrs.k_fp4_scales,
                dst_ptrs.v_fp4,
                dst_ptrs.v_fp4_scales,
                desc_ptr,
                n_misses_c,
                kv_heads_c,
                total_slots_c,
                head_dim_c,
                dst_ptrs.kv_mode,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Slot-table addressing mode for [`specache_attend_gathered_with_mode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecacheSlotMode {
    /// Per-KV-head single-row slot table (`[kv_heads, slot_stride]`).
    PerKvHead = 0,
    /// Shared slot row across all KV heads (`[n_rows, slot_stride]`).
    SharedRow = 1,
    /// Packed QSA rows where element 0 is `len` and elements `1..=len` are slots (`[n_rows, slot_stride]`).
    PackedQsaRows = 2,
    /// Identity slots `0..attended_len` directly without reading `slot_table`.
    IdentityPrefix = 3,
}

/// Runs exact GQA online-softmax attention over the head-major VRAM exact cache
/// (`[kv_heads, total_slots, head_dim]`, F16, Q8, or FP4) for `n_rows` queries
/// using the selected [`SpecacheSlotMode`].
#[allow(clippy::too_many_arguments)]
pub fn specache_attend_gathered_with_mode(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache: SpecacheKvCache<'_>,
    slot_table: Option<&DeviceBuffer>,
    head_lens: Option<&DeviceBuffer>,
    out: &mut DeviceBuffer,
    n_rows: usize,
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    total_slots: usize,
    slot_stride: usize,
    attended_len: usize,
    slot_mode: SpecacheSlotMode,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecacheAttendGatheredBatchF32";
    if n_rows == 0 || n_rows > 65_535 {
        return Err(CudaError::invalid(
            OP,
            format!("n_rows ({n_rows}) must be in 1..=65535"),
        ));
    }
    if kv_heads == 0 || !n_head.is_multiple_of(kv_heads) {
        return Err(CudaError::invalid(
            OP,
            format!("n_head ({n_head}) must be a positive multiple of kv_heads ({kv_heads})"),
        ));
    }
    if head_dim == 0 || head_dim > 512 {
        return Err(CudaError::invalid(
            OP,
            format!("head_dim ({head_dim}) must be in 1..=512"),
        ));
    }
    match slot_mode {
        SpecacheSlotMode::PerKvHead | SpecacheSlotMode::SharedRow => {
            if head_lens.is_none() && attended_len > slot_stride {
                return Err(CudaError::invalid(
                    OP,
                    format!("attended_len ({attended_len}) > slot_stride ({slot_stride})"),
                ));
            }
        }
        SpecacheSlotMode::IdentityPrefix => {
            if attended_len > total_slots {
                return Err(CudaError::invalid(
                    OP,
                    format!("attended_len ({attended_len}) > total_slots ({total_slots})"),
                ));
            }
        }
        SpecacheSlotMode::PackedQsaRows => {}
    }

    let q_need = n_rows
        .checked_mul(n_head)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * n_head * head_dim overflows"))?;
    let cache_rows = kv_heads
        .checked_mul(total_slots)
        .ok_or_else(|| CudaError::invalid(OP, "kv_heads * total_slots overflows"))?;
    let slot_need = match slot_mode {
        SpecacheSlotMode::PerKvHead => kv_heads
            .checked_mul(slot_stride)
            .ok_or_else(|| CudaError::invalid(OP, "slot_table size overflows"))?,
        SpecacheSlotMode::SharedRow | SpecacheSlotMode::PackedQsaRows => n_rows
            .checked_mul(slot_stride)
            .ok_or_else(|| CudaError::invalid(OP, "slot_table size overflows"))?,
        SpecacheSlotMode::IdentityPrefix => 0,
    };

    q.require_len(q_need, OP)?;
    out.require_len(q_need, OP)?;
    let slot_ptr = match (slot_mode, slot_table) {
        (SpecacheSlotMode::IdentityPrefix, _) => std::ptr::null(),
        (_, Some(tbl)) => {
            if slot_need > 0 {
                tbl.require_len(slot_need, OP)?;
            }
            tbl.i32_const(OP)?
        }
        (_, None) => {
            return Err(CudaError::invalid(
                OP,
                "slot_table is required for non-identity slot mode",
            ));
        }
    };
    let cache_ptrs = validate_kv_const(cache, cache_rows, head_dim, OP)?;
    let head_lens_ptr = match head_lens {
        Some(lens) => {
            let need = match slot_mode {
                SpecacheSlotMode::PerKvHead => kv_heads,
                _ => n_rows,
            };
            lens.require_len(need, OP)?;
            lens.i32_const(OP)?
        }
        None => std::ptr::null(),
    };

    let q_ptr = q.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let n_head_c = dim(OP, "n_head", n_head)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let total_slots_c = dim(OP, "total_slots", total_slots)?;
    let slot_stride_c = count(OP, "slot_stride", slot_stride)?;
    let attended_len_c = count(OP, "attended_len", attended_len)?;
    let n_rows_c = dim(OP, "n_rows", n_rows)?;

    // SAFETY: all input, cache, slot table, and output buffers were validated above.
    check(
        unsafe {
            ffi::mantleCudaSpecacheAttendGatheredBatchF32(
                q_ptr,
                cache_ptrs.k_f16,
                cache_ptrs.v_f16,
                cache_ptrs.k_q8,
                cache_ptrs.k_scales,
                cache_ptrs.v_q8,
                cache_ptrs.v_scales,
                cache_ptrs.k_fp4,
                cache_ptrs.k_fp4_scales,
                cache_ptrs.v_fp4,
                cache_ptrs.v_fp4_scales,
                slot_ptr,
                head_lens_ptr,
                out_ptr,
                n_head_c,
                kv_heads_c,
                head_dim_c,
                total_slots_c,
                slot_stride_c,
                attended_len_c,
                n_rows_c,
                slot_mode as i32,
                cache_ptrs.kv_mode,
                scale,
                softcap,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Runs exact GQA online-softmax attention over the head-major VRAM exact cache
/// (`[kv_heads, total_slots, head_dim]`, F16, Q8, or FP4) indexed by per-KV-head
/// `slot_table` (`[kv_heads, slot_stride]` I32).
///
/// When `head_lens` is `Some`, KV head `kv_h` attends `head_lens[kv_h]` entries
/// from its row of `slot_table`; otherwise every KV head attends `attended_len`.
#[allow(clippy::too_many_arguments)]
pub fn specache_attend_gathered(
    cuda: &Cuda,
    q: &DeviceBuffer,
    cache: SpecacheKvCache<'_>,
    slot_table: &DeviceBuffer,
    head_lens: Option<&DeviceBuffer>,
    out: &mut DeviceBuffer,
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    total_slots: usize,
    slot_stride: usize,
    attended_len: usize,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    specache_attend_gathered_with_mode(
        cuda,
        q,
        cache,
        Some(slot_table),
        head_lens,
        out,
        1,
        n_head,
        kv_heads,
        head_dim,
        total_slots,
        slot_stride,
        attended_len,
        SpecacheSlotMode::PerKvHead,
        scale,
        softcap,
    )
}

/// Exact FlashAttention-style online-softmax tile merge for chunked long
/// prefill.
///
/// Updates running `(acc_out, row_max, row_sum)` for queries `q`
/// (`[n_rows, n_head, head_dim]` F32) at global positions
/// `[q_start_pos .. q_start_pos + n_rows)` against a contiguous token-major KV
/// tile (`[tile_len, kv_heads, head_dim]`, F16, Q8, or FP4) covering global
/// positions `[tile_start .. tile_start + tile_len)`.
///
/// Causal masking (`tile_start + j <= q_start_pos + r`) is enforced per row so
/// past prefix tiles attend all `tile_len` keys and the diagonal tile
/// (`tile_start == q_start_pos`) attends `0..=r`. Set `is_first_tile = true`
/// on the first tile to initialize running state in place, and
/// `is_last_tile = true` on the final tile (or with `tile_len = 0`) to
/// normalize `acc_out /= row_sum` in place.
#[allow(clippy::too_many_arguments)]
pub fn specache_prefill_tile_merge(
    cuda: &Cuda,
    q: &DeviceBuffer,
    tile: SpecacheKvCache<'_>,
    acc_out: &mut DeviceBuffer,
    row_max: &mut DeviceBuffer,
    row_sum: &mut DeviceBuffer,
    n_rows: usize,
    q_start_pos: usize,
    tile_start: usize,
    tile_len: usize,
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    is_first_tile: bool,
    is_last_tile: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSpecachePrefillTileMergeF32";
    if kv_heads == 0 || !n_head.is_multiple_of(kv_heads) {
        return Err(CudaError::invalid(
            OP,
            format!("n_head ({n_head}) must be a positive multiple of kv_heads ({kv_heads})"),
        ));
    }
    if head_dim == 0 || head_dim > 512 {
        return Err(CudaError::invalid(
            OP,
            format!("head_dim ({head_dim}) must be in 1..=512"),
        ));
    }

    let stat_need = n_rows
        .checked_mul(n_head)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * n_head overflows"))?;
    let q_need = stat_need
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "q size overflows"))?;
    let tile_head_rows = tile_len
        .checked_mul(kv_heads)
        .ok_or_else(|| CudaError::invalid(OP, "tile_len * kv_heads overflows"))?;

    q.require_len(q_need, OP)?;
    acc_out.require_len(q_need, OP)?;
    row_max.require_len(stat_need, OP)?;
    row_sum.require_len(stat_need, OP)?;
    let tile_ptrs = validate_kv_const(tile, tile_head_rows, head_dim, OP)?;

    let q_ptr = q.f32_const(OP)?;
    let acc_ptr = acc_out.f32_ptr(OP)?;
    let max_ptr = row_max.f32_ptr(OP)?;
    let sum_ptr = row_sum.f32_ptr(OP)?;

    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let q_start_c = count(OP, "q_start_pos", q_start_pos)?;
    let tile_start_c = count(OP, "tile_start", tile_start)?;
    let tile_len_c = count(OP, "tile_len", tile_len)?;
    let n_head_c = dim(OP, "n_head", n_head)?;
    let kv_heads_c = dim(OP, "kv_heads", kv_heads)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;

    // SAFETY: all query, tile, and running accumulator buffers were validated above.
    check(
        unsafe {
            ffi::mantleCudaSpecachePrefillTileMergeF32(
                q_ptr,
                tile_ptrs.k_f16,
                tile_ptrs.v_f16,
                tile_ptrs.k_q8,
                tile_ptrs.k_scales,
                tile_ptrs.v_q8,
                tile_ptrs.v_scales,
                tile_ptrs.k_fp4,
                tile_ptrs.k_fp4_scales,
                tile_ptrs.v_fp4,
                tile_ptrs.v_fp4_scales,
                acc_ptr,
                max_ptr,
                sum_ptr,
                n_rows_c,
                q_start_c,
                tile_start_c,
                tile_len_c,
                n_head_c,
                kv_heads_c,
                head_dim_c,
                tile_ptrs.kv_mode,
                i32::from(is_first_tile),
                i32::from(is_last_tile),
                scale,
                softcap,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_ops::attn::simd::f16_to_f32;

    fn f32_to_f16_rn(x: f32) -> u16 {
        // Exact IEEE 754 binary32 -> binary16 round-to-nearest-even for test
        // references so GPU `__float2half` and CPU reference match tightly.
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7F_FFFF;
        if exp == 0xFF {
            return if mant != 0 {
                sign | 0x7E00
            } else {
                sign | 0x7C00
            };
        }
        let unbiased = exp - 127;
        if unbiased > 15 {
            return sign | 0x7C00;
        }
        if unbiased < -24 {
            return sign;
        }
        if unbiased < -14 {
            let full = mant | 0x80_0000;
            let shift = (-14 - unbiased) + 13;
            let halfway = 1u32 << (shift - 1);
            let rem = full & ((1u32 << shift) - 1);
            let mut q = full >> shift;
            if rem > halfway || (rem == halfway && (q & 1) != 0) {
                q += 1;
            }
            return sign | (q as u16);
        }
        let mut h_exp = (unbiased + 15) as u32;
        let rem = mant & 0x1FFF;
        let mut h_mant = mant >> 13;
        if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
            h_mant += 1;
            if h_mant == 0x400 {
                h_mant = 0;
                h_exp += 1;
            }
        }
        if h_exp >= 31 {
            return sign | 0x7C00;
        }
        sign | ((h_exp as u16) << 10) | (h_mant as u16)
    }

    fn cpu_calib_stats(
        keys: &[f32],
        n_rows: usize,
        kv_stride: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let inv_n = 1.0f64 / n_rows as f64;
        let mut mean = vec![0.0f32; kv_stride];
        for c in 0..kv_stride {
            let mut sum = 0.0f64;
            for r in 0..n_rows {
                sum += f64::from(keys[r * kv_stride + c]);
            }
            mean[c] = (sum * inv_n) as f32;
        }
        let mut rms = vec![0.0f32; kv_stride];
        let mut inv_rms = vec![0.0f32; kv_stride];
        for c in 0..kv_stride {
            let mut var = 0.0f64;
            for r in 0..n_rows {
                let d = f64::from(keys[r * kv_stride + c] - mean[c]);
                var += d * d;
            }
            let r = (var * inv_n).sqrt() as f32;
            let clamped = if r.is_finite() && r > 1e-5 { r } else { 1.0 };
            rms[c] = clamped;
            inv_rms[c] = 1.0 / clamped;
        }
        (mean, rms, inv_rms)
    }

    fn cpu_quantize_proxy(
        keys: &[f32],
        mean: Option<&[f32]>,
        inv_rms: Option<&[f32]>,
        n_rows: usize,
        kv_stride: usize,
        bits: SpecacheProxyBits,
    ) -> Vec<u8> {
        let blocks_per_row = kv_stride / SPECACHE_PROXY_BLOCK;
        let block_bytes = bits.block_bytes();
        let mut out = vec![0u8; n_rows * blocks_per_row * block_bytes];
        for r in 0..n_rows {
            for b in 0..blocks_per_row {
                let start = b * SPECACHE_PROXY_BLOCK;
                let mut buf = [0.0f32; SPECACHE_PROXY_BLOCK];
                for i in 0..SPECACHE_PROXY_BLOCK {
                    let v = keys[r * kv_stride + start + i];
                    buf[i] = match (mean, inv_rms) {
                        (Some(m), Some(ir)) => (v - m[start + i]) * ir[start + i],
                        _ => v,
                    };
                }
                let dst_off = (r * blocks_per_row + b) * block_bytes;
                match bits {
                    SpecacheProxyBits::OneBit => {
                        let mut mask = 0u32;
                        let mut abs_sum = 0.0f32;
                        for (i, &val) in buf.iter().enumerate() {
                            if val >= 0.0 {
                                mask |= 1u32 << i;
                                abs_sum += val;
                            } else {
                                abs_sum -= val;
                            }
                        }
                        let scale_h = f32_to_f16_rn((abs_sum / 32.0).clamp(0.0, 65504.0));
                        out[dst_off..dst_off + 4].copy_from_slice(&mask.to_le_bytes());
                        out[dst_off + 4..dst_off + 6].copy_from_slice(&scale_h.to_le_bytes());
                    }
                    SpecacheProxyBits::TwoBit => {
                        let lo = buf.iter().copied().fold(f32::INFINITY, f32::min);
                        let hi = buf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let (lo, hi) = if lo.is_finite() && hi.is_finite() {
                            (lo, hi)
                        } else {
                            (0.0, 0.0)
                        };
                        let range = hi - lo;
                        let zp_h = f32_to_f16_rn(lo.clamp(-65504.0, 65504.0));
                        let zp_f = f16_to_f32(zp_h);
                        let (scale_h, inv_scale) = if range <= 1e-12 {
                            (0u16, 0.0f32)
                        } else {
                            let sh = f32_to_f16_rn((range / 3.0).clamp(0.0, 65504.0));
                            let sf = f16_to_f32(sh);
                            if sf == 0.0 {
                                (0u16, 0.0)
                            } else {
                                (sh, 1.0 / sf)
                            }
                        };
                        let mut w0 = 0u32;
                        let mut w1 = 0u32;
                        for (i, &val) in buf.iter().enumerate() {
                            let q = if inv_scale == 0.0 {
                                0u32
                            } else {
                                ((val - zp_f) * inv_scale).round().clamp(0.0, 3.0) as u32
                            };
                            if i < 16 {
                                w0 |= q << (i * 2);
                            } else {
                                w1 |= q << ((i - 16) * 2);
                            }
                        }
                        out[dst_off..dst_off + 4].copy_from_slice(&w0.to_le_bytes());
                        out[dst_off + 4..dst_off + 8].copy_from_slice(&w1.to_le_bytes());
                        out[dst_off + 8..dst_off + 10].copy_from_slice(&scale_h.to_le_bytes());
                        out[dst_off + 10..dst_off + 12].copy_from_slice(&zp_h.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    fn cpu_proxy_dot(
        proxy: &[u8],
        pos: usize,
        kv_h: usize,
        kv_heads: usize,
        head_dim: usize,
        q_eff: &[f32],
        bits: SpecacheProxyBits,
    ) -> f32 {
        let head_blocks = head_dim / SPECACHE_PROXY_BLOCK;
        let blocks_per_row = kv_heads * head_blocks;
        let block_bytes = bits.block_bytes();
        let row_blk = pos * blocks_per_row + kv_h * head_blocks;
        let mut total = 0.0f32;
        for b in 0..head_blocks {
            let off = (row_blk + b) * block_bytes;
            let qb = &q_eff[b * SPECACHE_PROXY_BLOCK..(b + 1) * SPECACHE_PROXY_BLOCK];
            match bits {
                SpecacheProxyBits::OneBit => {
                    let mask = u32::from_le_bytes(proxy[off..off + 4].try_into().unwrap());
                    let scale = f16_to_f32(u16::from_le_bytes(
                        proxy[off + 4..off + 6].try_into().unwrap(),
                    ));
                    let mut acc = 0.0f32;
                    for (i, &qv) in qb.iter().enumerate() {
                        if (mask >> i) & 1 != 0 {
                            acc += qv;
                        } else {
                            acc -= qv;
                        }
                    }
                    total += acc * scale;
                }
                SpecacheProxyBits::TwoBit => {
                    let w0 = u32::from_le_bytes(proxy[off..off + 4].try_into().unwrap());
                    let w1 = u32::from_le_bytes(proxy[off + 4..off + 8].try_into().unwrap());
                    let scale = f16_to_f32(u16::from_le_bytes(
                        proxy[off + 8..off + 10].try_into().unwrap(),
                    ));
                    let zp = f16_to_f32(u16::from_le_bytes(
                        proxy[off + 10..off + 12].try_into().unwrap(),
                    ));
                    let mut q_sum = 0.0f32;
                    let mut q_dot = 0.0f32;
                    for (i, &qv) in qb.iter().enumerate() {
                        let code = if i < 16 {
                            (w0 >> (i * 2)) & 3
                        } else {
                            (w1 >> ((i - 16) * 2)) & 3
                        };
                        q_sum += qv;
                        q_dot += qv * (code as f32);
                    }
                    total += zp * q_sum + scale * q_dot;
                }
            }
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_score_proxy_topk(
        q: &[f32],
        rms: Option<&[f32]>,
        proxy: &[u8],
        middle_start: usize,
        middle_end: usize,
        top_k: usize,
        n_head: usize,
        kv_heads: usize,
        head_dim: usize,
        bits: SpecacheProxyBits,
        inv_sqrt_d: f32,
        softcap: f32,
    ) -> Vec<i32> {
        let per_kv = n_head / kv_heads;
        let mid_len = middle_end - middle_start;
        let mut out = vec![-1i32; kv_heads * top_k];
        if mid_len <= top_k {
            for kv_h in 0..kv_heads {
                for i in 0..mid_len {
                    out[kv_h * top_k + i] = (middle_start + i) as i32;
                }
            }
            return out;
        }
        for kv_h in 0..kv_heads {
            let mut mass = vec![0.0f32; mid_len];
            let mut q_eff = vec![0.0f32; head_dim];
            for g in 0..per_kv {
                let h = kv_h * per_kv + g;
                for d in 0..head_dim {
                    let qv = q[h * head_dim + d];
                    q_eff[d] = match rms {
                        Some(r) => qv * r[kv_h * head_dim + d],
                        None => qv,
                    };
                }
                let mut logits = vec![0.0f32; mid_len];
                let mut m = f32::NEG_INFINITY;
                for (i, pos) in (middle_start..middle_end).enumerate() {
                    let mut s = cpu_proxy_dot(proxy, pos, kv_h, kv_heads, head_dim, &q_eff, bits)
                        * inv_sqrt_d;
                    if softcap > 0.0 {
                        s = (s / softcap).tanh() * softcap;
                    }
                    logits[i] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in &mut logits {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for (dst, &p) in mass.iter_mut().zip(&logits) {
                    *dst += p * inv_sum;
                }
            }
            let mut scored: Vec<(f32, usize)> = mass
                .into_iter()
                .enumerate()
                .map(|(i, s)| (s, middle_start + i))
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut picked: Vec<usize> = scored[..top_k].iter().map(|&(_, p)| p).collect();
            picked.sort_unstable();
            for (i, pos) in picked.into_iter().enumerate() {
                out[kv_h * top_k + i] = pos as i32;
            }
        }
        out
    }

    fn cpu_quantize_q8_head(src: &[f32]) -> (Vec<i8>, Vec<f32>) {
        let head_dim = src.len();
        let blocks = head_dim.div_ceil(32);
        let mut q = vec![0i8; head_dim];
        let mut scales = vec![0.0f32; blocks];
        for (b, scale_slot) in scales.iter_mut().enumerate() {
            let lo = b * 32;
            let hi = (lo + 32).min(head_dim);
            let mut absmax = 0.0f32;
            for &v in &src[lo..hi] {
                absmax = absmax.max(v.abs());
            }
            let scale = if absmax == 0.0 { 0.0 } else { absmax / 127.0 };
            let inv = if scale == 0.0 { 0.0 } else { 127.0 / absmax };
            *scale_slot = scale;
            for i in lo..hi {
                let v = src[i];
                q[i] = if inv == 0.0 {
                    0
                } else {
                    let s = v * inv;
                    let r = if v >= 0.0 { s + 0.5 } else { s - 0.5 };
                    (r as i32).clamp(-127, 127) as i8
                };
            }
        }
        (q, scales)
    }

    fn cpu_exact_attention_row(
        qh: &[f32],
        keys: &[&[f32]],
        vals: &[&[f32]],
        scale: f32,
        softcap: f32,
    ) -> Vec<f32> {
        let head_dim = qh.len();
        let mut logits = Vec::with_capacity(keys.len());
        let mut m = f32::NEG_INFINITY;
        for k in keys {
            let mut dot = 0.0f32;
            for (a, b) in qh.iter().zip(*k) {
                dot += a * b;
            }
            let mut s = dot * scale;
            if softcap > 0.0 {
                s = (s / softcap).tanh() * softcap;
            }
            if s > m {
                m = s;
            }
            logits.push(s);
        }
        let mut sum = 0.0f32;
        for s in &mut logits {
            *s = (*s - m).exp();
            sum += *s;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let mut out = vec![0.0f32; head_dim];
        for (p, v) in logits.into_iter().zip(vals) {
            let w = p * inv;
            for (dst, &vv) in out.iter_mut().zip(*v) {
                *dst += w * vv;
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn specache_calib_and_quantize_parity_1bit_and_2bit() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        let n_rows = 96usize;
        let kv_heads = 4usize;
        let head_dim = 128usize;
        let kv_stride = kv_heads * head_dim;

        // Include outlier channels, bias channels, and a constant (zero-variance)
        // channel to exercise the `r > 1e-5 ? r : 1.0` floor.
        let mut keys = vec![0.0f32; n_rows * kv_stride];
        for r in 0..n_rows {
            for c in 0..kv_stride {
                if c == 17 {
                    keys[r * kv_stride + c] = 3.25;
                } else {
                    let ch_scale = if c % 16 == 0 { 5.5 } else { 0.7 };
                    let ch_bias = if c % 8 == 1 { -2.2 } else { 0.4 };
                    let phase = (r * 19 + c * 29) as f32 * 0.11;
                    keys[r * kv_stride + c] = ch_bias + ch_scale * phase.sin();
                }
            }
        }

        let (want_mean, want_rms, want_inv_rms) = cpu_calib_stats(&keys, n_rows, kv_stride);
        assert_eq!(want_rms[17], 1.0, "constant channel must clamp rms to 1.0");
        assert_eq!(want_inv_rms[17], 1.0);

        let keys_dev = cuda.alloc_from(&keys).expect("upload keys");
        let mut mean_dev = cuda.alloc_f32(kv_stride).expect("alloc mean");
        let mut rms_dev = cuda.alloc_f32(kv_stride).expect("alloc rms");
        let mut inv_rms_dev = cuda.alloc_f32(kv_stride).expect("alloc inv_rms");

        specache_calib_stats(
            &cuda,
            &keys_dev,
            &mut mean_dev,
            &mut rms_dev,
            &mut inv_rms_dev,
            n_rows,
            kv_stride,
        )
        .expect("specache_calib_stats");

        let mut got_mean = vec![0.0f32; kv_stride];
        let mut got_rms = vec![0.0f32; kv_stride];
        let mut got_inv_rms = vec![0.0f32; kv_stride];
        cuda.finish_into(&mean_dev, &mut got_mean).expect("dl mean");
        rms_dev.download(&cuda, &mut got_rms).expect("dl rms");
        inv_rms_dev
            .download(&cuda, &mut got_inv_rms)
            .expect("dl inv_rms");

        assert!(
            max_abs_diff(&got_mean, &want_mean) < 1e-6,
            "mean mismatch: {}",
            max_abs_diff(&got_mean, &want_mean)
        );
        assert!(
            max_abs_diff(&got_rms, &want_rms) < 1e-6,
            "rms mismatch: {}",
            max_abs_diff(&got_rms, &want_rms)
        );
        assert!(
            max_abs_diff(&got_inv_rms, &want_inv_rms) < 1e-6,
            "inv_rms mismatch: {}",
            max_abs_diff(&got_inv_rms, &want_inv_rms)
        );
        assert_eq!(got_rms[17], 1.0);

        // Quantize with both 1-bit and 2-bit proxies, with a non-zero start_pos
        // offset to test offset packing, and verify proxy dot parity + wrong-input discrimination.
        let start_pos = 12usize;
        let max_ctx = start_pos + n_rows + 8;
        let q_probe: Vec<f32> = (0..head_dim)
            .map(|d| ((d as f32 * 0.37).cos()) * 0.8)
            .collect();

        for bits in [SpecacheProxyBits::OneBit, SpecacheProxyBits::TwoBit] {
            let row_bytes = bits.row_bytes(kv_stride);
            let mut proxy_dev = cuda.alloc_u8(max_ctx * row_bytes).expect("alloc proxy");
            specache_quantize_keys(
                &cuda,
                &keys_dev,
                Some(&mean_dev),
                Some(&inv_rms_dev),
                &mut proxy_dev,
                start_pos,
                n_rows,
                kv_stride,
                bits,
            )
            .expect("specache_quantize_keys");

            let mut got_proxy_all = vec![0u8; max_ctx * row_bytes];
            cuda.synchronize().expect("sync");
            proxy_dev
                .download_u8(&cuda, &mut got_proxy_all)
                .expect("dl proxy");
            let got_proxy = &got_proxy_all[start_pos * row_bytes..(start_pos + n_rows) * row_bytes];
            let want_proxy = cpu_quantize_proxy(
                &keys,
                Some(&want_mean),
                Some(&want_inv_rms),
                n_rows,
                kv_stride,
                bits,
            );

            // Compare proxy dot products over every row & KV head against CPU reference.
            let mut max_dot_err = 0.0f32;
            let mut wrong_dot_err = 0.0f32;
            for r in 0..n_rows {
                for kv_h in 0..kv_heads {
                    let q_eff: Vec<f32> = (0..head_dim)
                        .map(|d| q_probe[d] * want_rms[kv_h * head_dim + d])
                        .collect();
                    let d_gpu = cpu_proxy_dot(got_proxy, r, kv_h, kv_heads, head_dim, &q_eff, bits);
                    let d_cpu =
                        cpu_proxy_dot(&want_proxy, r, kv_h, kv_heads, head_dim, &q_eff, bits);
                    max_dot_err = max_dot_err.max((d_gpu - d_cpu).abs());
                    let d_wrong = cpu_proxy_dot(
                        &want_proxy,
                        (r + 1) % n_rows,
                        kv_h,
                        kv_heads,
                        head_dim,
                        &q_eff,
                        bits,
                    );
                    wrong_dot_err = wrong_dot_err.max((d_gpu - d_wrong).abs());
                }
            }
            assert!(
                max_dot_err < 1e-4,
                "{bits:?} proxy dot mismatch vs CPU reference: err={max_dot_err} (wrong_row={wrong_dot_err})"
            );
            assert!(
                wrong_dot_err > 1.0,
                "{bits:?} discrimination failed: wrong_row err={wrong_dot_err}"
            );
        }
    }

    #[test]
    fn specache_score_proxy_topk_matches_cpu_large_and_small() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        // Exercise both single-chunk (middle_len <= 1024) and multi-chunk
        // (middle_len = 8192) paths, 1-bit & 2-bit, with and without softcap.
        let n_head = 16usize;
        let kv_heads = 4usize;
        let head_dim = 128usize;
        let kv_stride = kv_heads * head_dim;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        let total_ctx = 8300usize;
        let mut keys = vec![0.0f32; total_ctx * kv_stride];
        for p in 0..total_ctx {
            for c in 0..kv_stride {
                let phase = (p * 17 + c * 31) as f32 * 0.07;
                let ch_scale = if c % 32 == 0 { 4.0 } else { 0.6 };
                let ch_bias = if c % 16 == 3 { 1.8 } else { -0.3 };
                keys[p * kv_stride + c] = ch_bias + ch_scale * phase.sin();
            }
        }
        // Plant distinct high-signal needles per KV head so Top-K is well-defined
        // and also verify determinism across repeated launches.
        let q: Vec<f32> = (0..n_head * head_dim)
            .map(|i| ((i as f32 * 0.23).sin()) * 0.9)
            .collect();
        for kv_h in 0..kv_heads {
            let h0 = kv_h * (n_head / kv_heads);
            for (k_i, &needle_pos) in [25usize, 1337, 4099, 7777].iter().enumerate() {
                let amp = 6.0 - k_i as f32 * 0.5;
                for d in 0..head_dim {
                    keys[needle_pos * kv_stride + kv_h * head_dim + d] +=
                        amp * q[h0 * head_dim + d];
                }
            }
        }

        let keys_dev = cuda.alloc_from(&keys).expect("upload keys");
        let q_dev = cuda.alloc_from(&q).expect("upload q");
        let mut mean_dev = cuda.alloc_f32(kv_stride).expect("alloc mean");
        let mut rms_dev = cuda.alloc_f32(kv_stride).expect("alloc rms");
        let mut inv_rms_dev = cuda.alloc_f32(kv_stride).expect("alloc inv_rms");
        specache_calib_stats(
            &cuda,
            &keys_dev,
            &mut mean_dev,
            &mut rms_dev,
            &mut inv_rms_dev,
            512,
            kv_stride,
        )
        .expect("calib");
        let mut rms_host = vec![0.0f32; kv_stride];
        cuda.finish_into(&rms_dev, &mut rms_host).expect("dl rms");

        let cases = [
            (SpecacheProxyBits::TwoBit, 4usize, 404usize, 32usize, 0.0f32),
            (
                SpecacheProxyBits::OneBit,
                4usize,
                404usize,
                32usize,
                30.0f32,
            ),
            (
                SpecacheProxyBits::TwoBit,
                8usize,
                8200usize,
                128usize,
                0.0f32,
            ),
            (
                SpecacheProxyBits::OneBit,
                8usize,
                8200usize,
                64usize,
                50.0f32,
            ),
            // Trivial middle_len < top_k path.
            (SpecacheProxyBits::TwoBit, 10usize, 26usize, 32usize, 0.0f32),
        ];

        for (bits, mid_start, mid_end, top_k, softcap) in cases {
            let row_bytes = bits.row_bytes(kv_stride);
            let mut proxy_dev = cuda.alloc_u8(total_ctx * row_bytes).expect("alloc proxy");
            specache_quantize_keys(
                &cuda,
                &keys_dev,
                Some(&mean_dev),
                Some(&inv_rms_dev),
                &mut proxy_dev,
                0,
                total_ctx,
                kv_stride,
                bits,
            )
            .expect("quantize");
            let mut proxy_host = vec![0u8; total_ctx * row_bytes];
            cuda.synchronize().expect("sync proxy");
            proxy_dev
                .download_u8(&cuda, &mut proxy_host)
                .expect("dl proxy");

            let scratch_bytes =
                specache_score_scratch_bytes(n_head, kv_heads, mid_end - mid_start, top_k);
            assert!(
                scratch_bytes <= 16 * 1024 * 1024,
                "scratch must stay <= 16 MiB, got {scratch_bytes}"
            );
            let mut scratch = cuda.alloc_u8(scratch_bytes).expect("alloc scratch");
            let mut out_dev = cuda.alloc_i32(kv_heads * top_k).expect("alloc out_pos");

            specache_score_proxy_topk(
                &cuda,
                &q_dev,
                Some(&rms_dev),
                &proxy_dev,
                &mut out_dev,
                &mut scratch,
                mid_start,
                mid_end,
                top_k,
                n_head,
                kv_heads,
                head_dim,
                bits,
                inv_sqrt_d,
                softcap,
            )
            .expect("score topk run 1");
            let mut got1 = vec![0i32; kv_heads * top_k];
            cuda.synchronize().expect("sync run 1");
            out_dev.download_i32(&cuda, &mut got1).expect("dl run 1");

            // Determinism check: second launch must be bit-identical.
            specache_score_proxy_topk(
                &cuda,
                &q_dev,
                Some(&rms_dev),
                &proxy_dev,
                &mut out_dev,
                &mut scratch,
                mid_start,
                mid_end,
                top_k,
                n_head,
                kv_heads,
                head_dim,
                bits,
                inv_sqrt_d,
                softcap,
            )
            .expect("score topk run 2");
            let mut got2 = vec![0i32; kv_heads * top_k];
            cuda.synchronize().expect("sync run 2");
            out_dev.download_i32(&cuda, &mut got2).expect("dl run 2");
            assert_eq!(got1, got2, "Top-K must be 100% deterministic");

            let want = cpu_score_proxy_topk(
                &q,
                Some(&rms_host),
                &proxy_host,
                mid_start,
                mid_end,
                top_k,
                n_head,
                kv_heads,
                head_dim,
                bits,
                inv_sqrt_d,
                softcap,
            );

            // Verify sorted ascending order and exact match with CPU reference
            // (allowing at most 1 boundary tie-flip from F32 expf ULP rounding).
            for kv_h in 0..kv_heads {
                let g = &got1[kv_h * top_k..(kv_h + 1) * top_k];
                let w = &want[kv_h * top_k..(kv_h + 1) * top_k];
                let valid_len = (mid_end - mid_start).min(top_k);
                for pair in g[..valid_len].windows(2) {
                    assert!(
                        pair[0] < pair[1],
                        "positions must be strictly ascending: {pair:?}"
                    );
                }
                for &pad in &g[valid_len..] {
                    assert_eq!(pad, -1);
                }
                let overlap = g[..valid_len]
                    .iter()
                    .filter(|p| w[..valid_len].contains(p))
                    .count();
                assert!(
                    overlap + 1 >= valid_len,
                    "Top-K mismatch for {bits:?} [{mid_start}..{mid_end}) k={top_k} head={kv_h}: overlap {overlap}/{valid_len}\ngot={g:?}\nwant={w:?}"
                );
            }
        }
    }

    #[test]
    fn specache_scatter_and_attend_gathered_f16_and_q8() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        for head_dim in [64usize, 128, 256] {
            let n_head = 12usize;
            let kv_heads = 4usize;
            let per_kv = n_head / kv_heads;
            let total_slots = 40usize;
            let head_blocks = head_dim.div_ceil(32);
            let scale = 1.0 / (head_dim as f32).sqrt();
            let softcap = if head_dim == 128 { 30.0f32 } else { 0.0f32 };

            // Ground-truth per-(kv_h, slot) F32 K and V tables.
            let mut k_truth = vec![vec![vec![0.0f32; head_dim]; total_slots]; kv_heads];
            let mut v_truth = vec![vec![vec![0.0f32; head_dim]; total_slots]; kv_heads];
            for kv_h in 0..kv_heads {
                for s in 0..total_slots {
                    for d in 0..head_dim {
                        k_truth[kv_h][s][d] =
                            (((kv_h * 53 + s * 17 + d * 13) as f32) * 0.13).sin() * 1.4;
                        v_truth[kv_h][s][d] =
                            (((kv_h * 41 + s * 23 + d * 7) as f32) * 0.17).cos() * 1.2;
                    }
                }
            }

            // Populate 6 slots via append_kv (uniform + per-head) and 24 head-rows
            // via batch scatter_misses, then attend over a per-KV-head subset.
            let q: Vec<f32> = (0..n_head * head_dim)
                .map(|i| ((i as f32 * 0.19).sin()) * 0.9)
                .collect();
            let q_dev = cuda.alloc_from(&q).expect("upload q");

            let attended_len = 10usize;
            let mut slot_table = vec![0i32; kv_heads * attended_len];
            for kv_h in 0..kv_heads {
                // Slots 0..4 (uniform appended), slot 5+kv_h (per-head appended),
                // and 5 scattered slots unique per kv_h.
                let picks = [
                    0,
                    1,
                    2,
                    3,
                    5 + kv_h,
                    12 + kv_h,
                    18 + kv_h,
                    24 + kv_h,
                    30 + kv_h,
                    35 + kv_h,
                ];
                for (i, &sl) in picks.iter().enumerate() {
                    slot_table[kv_h * attended_len + i] = sl as i32;
                }
            }
            let slot_table_dev = cuda.alloc_i32(slot_table.len()).expect("alloc slots");
            slot_table_dev
                .upload_i32(&cuda, &slot_table)
                .expect("upload slots");

            // Wrong-slot table for discrimination.
            let mut wrong_slots = slot_table.clone();
            for s in &mut wrong_slots {
                *s = (*s + 2) % (total_slots as i32);
            }
            let wrong_slots_dev = cuda.alloc_i32(wrong_slots.len()).expect("alloc wrong");
            wrong_slots_dev
                .upload_i32(&cuda, &wrong_slots)
                .expect("upload wrong");

            // Exact F32 CPU reference.
            let mut want = vec![0.0f32; n_head * head_dim];
            for h in 0..n_head {
                let kv_h = h / per_kv;
                let slots = &slot_table[kv_h * attended_len..(kv_h + 1) * attended_len];
                let ks: Vec<&[f32]> = slots
                    .iter()
                    .map(|&s| k_truth[kv_h][s as usize].as_slice())
                    .collect();
                let vs: Vec<&[f32]> = slots
                    .iter()
                    .map(|&s| v_truth[kv_h][s as usize].as_slice())
                    .collect();
                let row = cpu_exact_attention_row(
                    &q[h * head_dim..(h + 1) * head_dim],
                    &ks,
                    &vs,
                    scale,
                    softcap,
                );
                want[h * head_dim..(h + 1) * head_dim].copy_from_slice(&row);
            }

            // Build miss descriptors for all remaining populated slots.
            let mut miss_desc = Vec::<i32>::new();
            for kv_h in 0..kv_heads {
                for s in 10..total_slots {
                    miss_desc.push(kv_h as i32);
                    miss_desc.push(s as i32);
                }
            }
            let n_misses = miss_desc.len() / 2;
            let miss_desc_dev = cuda.alloc_i32(miss_desc.len()).expect("alloc desc");
            miss_desc_dev
                .upload_i32(&cuda, &miss_desc)
                .expect("upload desc");

            let per_head_slots: Vec<i32> = (0..kv_heads).map(|kv_h| (5 + kv_h) as i32).collect();
            let per_head_slots_dev = cuda.alloc_i32(kv_heads).expect("alloc per_head_slots");
            per_head_slots_dev
                .upload_i32(&cuda, &per_head_slots)
                .expect("upload per_head_slots");

            // --- F16 cache path ---
            {
                let mut cache_k = cuda
                    .alloc_f16(kv_heads * total_slots * head_dim)
                    .expect("alloc f16 k");
                let mut cache_v = cuda
                    .alloc_f16(kv_heads * total_slots * head_dim)
                    .expect("alloc f16 v");
                for s in 0..4 {
                    let mut k_row = Vec::with_capacity(kv_heads * head_dim);
                    let mut v_row = Vec::with_capacity(kv_heads * head_dim);
                    for kv_h in 0..kv_heads {
                        k_row.extend_from_slice(&k_truth[kv_h][s]);
                        v_row.extend_from_slice(&v_truth[kv_h][s]);
                    }
                    let k_dev = cuda.alloc_from(&k_row).expect("k_row");
                    let v_dev = cuda.alloc_from(&v_row).expect("v_row");
                    specache_append_kv(
                        &cuda,
                        &k_dev,
                        &v_dev,
                        SpecacheKvCacheMut::F16 {
                            k: &mut cache_k,
                            v: &mut cache_v,
                        },
                        None,
                        s,
                        kv_heads,
                        total_slots,
                        head_dim,
                    )
                    .expect("append f16 uniform");
                }
                // Per-head append at slot 5 + kv_h.
                let mut k_row = Vec::with_capacity(kv_heads * head_dim);
                let mut v_row = Vec::with_capacity(kv_heads * head_dim);
                for kv_h in 0..kv_heads {
                    k_row.extend_from_slice(&k_truth[kv_h][5 + kv_h]);
                    v_row.extend_from_slice(&v_truth[kv_h][5 + kv_h]);
                }
                let k_dev = cuda.alloc_from(&k_row).expect("k_row ph");
                let v_dev = cuda.alloc_from(&v_row).expect("v_row ph");
                specache_append_kv(
                    &cuda,
                    &k_dev,
                    &v_dev,
                    SpecacheKvCacheMut::F16 {
                        k: &mut cache_k,
                        v: &mut cache_v,
                    },
                    Some(&per_head_slots_dev),
                    0,
                    kv_heads,
                    total_slots,
                    head_dim,
                )
                .expect("append f16 per-head");

                // Batch scatter misses via PinnedBuffer u16 async H2D.
                let mut pin_k = cuda
                    .alloc_pinned_bytes(n_misses * head_dim * 2)
                    .expect("pin_k");
                let mut pin_v = cuda
                    .alloc_pinned_bytes(n_misses * head_dim * 2)
                    .expect("pin_v");
                for m in 0..n_misses {
                    let kv_h = miss_desc[m * 2] as usize;
                    let sl = miss_desc[m * 2 + 1] as usize;
                    for d in 0..head_dim {
                        pin_k.as_u16_mut_slice()[m * head_dim + d] =
                            f32_to_f16_rn(k_truth[kv_h][sl][d]);
                        pin_v.as_u16_mut_slice()[m * head_dim + d] =
                            f32_to_f16_rn(v_truth[kv_h][sl][d]);
                    }
                }
                let stage_k = cuda.alloc_f16(n_misses * head_dim).expect("stage_k");
                let stage_v = cuda.alloc_f16(n_misses * head_dim).expect("stage_v");
                stage_k
                    .upload_u16_from_pinned_at(&cuda, 0, &pin_k, 0, n_misses * head_dim)
                    .expect("h2d f16 k");
                stage_v
                    .upload_u16_from_pinned_at(&cuda, 0, &pin_v, 0, n_misses * head_dim)
                    .expect("h2d f16 v");

                specache_scatter_misses(
                    &cuda,
                    SpecacheKvCache::F16 {
                        k: &stage_k,
                        v: &stage_v,
                    },
                    SpecacheKvCacheMut::F16 {
                        k: &mut cache_k,
                        v: &mut cache_v,
                    },
                    &miss_desc_dev,
                    n_misses,
                    kv_heads,
                    total_slots,
                    head_dim,
                )
                .expect("scatter f16");

                let mut out_dev = cuda.alloc_f32(n_head * head_dim).expect("out");
                specache_attend_gathered(
                    &cuda,
                    &q_dev,
                    SpecacheKvCache::F16 {
                        k: &cache_k,
                        v: &cache_v,
                    },
                    &slot_table_dev,
                    None,
                    &mut out_dev,
                    n_head,
                    kv_heads,
                    head_dim,
                    total_slots,
                    attended_len,
                    attended_len,
                    scale,
                    softcap,
                )
                .expect("attend f16");
                let mut got = vec![0.0f32; n_head * head_dim];
                cuda.finish_into(&out_dev, &mut got).expect("dl out");

                specache_attend_gathered(
                    &cuda,
                    &q_dev,
                    SpecacheKvCache::F16 {
                        k: &cache_k,
                        v: &cache_v,
                    },
                    &wrong_slots_dev,
                    None,
                    &mut out_dev,
                    n_head,
                    kv_heads,
                    head_dim,
                    total_slots,
                    attended_len,
                    attended_len,
                    scale,
                    softcap,
                )
                .expect("attend f16 wrong");
                let mut got_wrong = vec![0.0f32; n_head * head_dim];
                cuda.finish_into(&out_dev, &mut got_wrong)
                    .expect("dl wrong");

                let err_f16 = max_abs_diff(&got, &want);
                let wrong_err = max_abs_diff(&got_wrong, &want);
                eprintln!(
                    "attend_gathered F16 hd={head_dim}: residual={err_f16:.3e}, wrong_slots={wrong_err:.3e}"
                );
                assert!(
                    err_f16 < 1e-4 || {
                        // Check exact parity against F16-rounded KV when raw F32 quantization noise
                        // slightly exceeds 1e-4 on larger value ranges.
                        let mut want_f16 = vec![0.0f32; n_head * head_dim];
                        for h in 0..n_head {
                            let kv_h = h / per_kv;
                            let slots = &slot_table[kv_h * attended_len..(kv_h + 1) * attended_len];
                            let ks_owned: Vec<Vec<f32>> = slots
                                .iter()
                                .map(|&s| {
                                    k_truth[kv_h][s as usize]
                                        .iter()
                                        .map(|&v| f16_to_f32(f32_to_f16_rn(v)))
                                        .collect()
                                })
                                .collect();
                            let vs_owned: Vec<Vec<f32>> = slots
                                .iter()
                                .map(|&s| {
                                    v_truth[kv_h][s as usize]
                                        .iter()
                                        .map(|&v| f16_to_f32(f32_to_f16_rn(v)))
                                        .collect()
                                })
                                .collect();
                            let ks: Vec<&[f32]> = ks_owned.iter().map(Vec::as_slice).collect();
                            let vs: Vec<&[f32]> = vs_owned.iter().map(Vec::as_slice).collect();
                            let row = cpu_exact_attention_row(
                                &q[h * head_dim..(h + 1) * head_dim],
                                &ks,
                                &vs,
                                scale,
                                softcap,
                            );
                            want_f16[h * head_dim..(h + 1) * head_dim].copy_from_slice(&row);
                        }
                        let f16_ref_err = max_abs_diff(&got, &want_f16);
                        eprintln!("  F16-rounded ref residual={f16_ref_err:.3e}");
                        f16_ref_err < 1e-5 && err_f16 < 4e-4
                    },
                    "F16 attend hd={head_dim} err={err_f16} (wrong_slots_err={wrong_err})"
                );
                assert!(
                    wrong_err > 0.1,
                    "F16 wrong-slot discrimination failed: {wrong_err}"
                );

                // Variable per-head attended lengths via `head_lens`.
                let var_lens: Vec<i32> = (0..kv_heads).map(|kv_h| (3 + kv_h * 2) as i32).collect();
                let var_lens_dev = cuda.alloc_i32(kv_heads).expect("alloc var_lens");
                var_lens_dev
                    .upload_i32(&cuda, &var_lens)
                    .expect("upload var_lens");
                specache_attend_gathered(
                    &cuda,
                    &q_dev,
                    SpecacheKvCache::F16 {
                        k: &cache_k,
                        v: &cache_v,
                    },
                    &slot_table_dev,
                    Some(&var_lens_dev),
                    &mut out_dev,
                    n_head,
                    kv_heads,
                    head_dim,
                    total_slots,
                    attended_len,
                    0,
                    scale,
                    softcap,
                )
                .expect("attend f16 var_lens");
                let mut got_var = vec![0.0f32; n_head * head_dim];
                cuda.finish_into(&out_dev, &mut got_var)
                    .expect("dl var_lens");
                let mut want_var = vec![0.0f32; n_head * head_dim];
                for h in 0..n_head {
                    let kv_h = h / per_kv;
                    let len_h = var_lens[kv_h] as usize;
                    let slots = &slot_table[kv_h * attended_len..kv_h * attended_len + len_h];
                    let ks: Vec<&[f32]> = slots
                        .iter()
                        .map(|&s| k_truth[kv_h][s as usize].as_slice())
                        .collect();
                    let vs: Vec<&[f32]> = slots
                        .iter()
                        .map(|&s| v_truth[kv_h][s as usize].as_slice())
                        .collect();
                    let row = cpu_exact_attention_row(
                        &q[h * head_dim..(h + 1) * head_dim],
                        &ks,
                        &vs,
                        scale,
                        softcap,
                    );
                    want_var[h * head_dim..(h + 1) * head_dim].copy_from_slice(&row);
                }
                assert!(
                    max_abs_diff(&got_var, &want_var) < 4e-4,
                    "F16 var_lens hd={head_dim} err={}",
                    max_abs_diff(&got_var, &want_var)
                );
            }

            // --- Q8 cache path ---
            {
                let mut cache_kq = cuda
                    .alloc_i8(kv_heads * total_slots * head_dim)
                    .expect("alloc q8 k");
                let mut cache_ks = cuda
                    .alloc_f32(kv_heads * total_slots * head_blocks)
                    .expect("alloc q8 ks");
                let mut cache_vq = cuda
                    .alloc_i8(kv_heads * total_slots * head_dim)
                    .expect("alloc q8 v");
                let mut cache_vs = cuda
                    .alloc_f32(kv_heads * total_slots * head_blocks)
                    .expect("alloc q8 vs");

                for s in 0..4 {
                    let mut k_row = Vec::with_capacity(kv_heads * head_dim);
                    let mut v_row = Vec::with_capacity(kv_heads * head_dim);
                    for kv_h in 0..kv_heads {
                        k_row.extend_from_slice(&k_truth[kv_h][s]);
                        v_row.extend_from_slice(&v_truth[kv_h][s]);
                    }
                    let k_dev = cuda.alloc_from(&k_row).expect("k_row");
                    let v_dev = cuda.alloc_from(&v_row).expect("v_row");
                    specache_append_kv(
                        &cuda,
                        &k_dev,
                        &v_dev,
                        SpecacheKvCacheMut::Q8 {
                            k_q8: &mut cache_kq,
                            k_scales: &mut cache_ks,
                            v_q8: &mut cache_vq,
                            v_scales: &mut cache_vs,
                        },
                        None,
                        s,
                        kv_heads,
                        total_slots,
                        head_dim,
                    )
                    .expect("append q8 uniform");
                }
                let mut k_row = Vec::with_capacity(kv_heads * head_dim);
                let mut v_row = Vec::with_capacity(kv_heads * head_dim);
                for kv_h in 0..kv_heads {
                    k_row.extend_from_slice(&k_truth[kv_h][5 + kv_h]);
                    v_row.extend_from_slice(&v_truth[kv_h][5 + kv_h]);
                }
                let k_dev = cuda.alloc_from(&k_row).expect("k_row ph");
                let v_dev = cuda.alloc_from(&v_row).expect("v_row ph");
                specache_append_kv(
                    &cuda,
                    &k_dev,
                    &v_dev,
                    SpecacheKvCacheMut::Q8 {
                        k_q8: &mut cache_kq,
                        k_scales: &mut cache_ks,
                        v_q8: &mut cache_vq,
                        v_scales: &mut cache_vs,
                    },
                    Some(&per_head_slots_dev),
                    0,
                    kv_heads,
                    total_slots,
                    head_dim,
                )
                .expect("append q8 per-head");

                let mut pin_kq = cuda
                    .alloc_pinned_bytes(n_misses * head_dim)
                    .expect("pin_kq");
                let mut pin_ks = cuda
                    .alloc_pinned_f32(n_misses * head_blocks)
                    .expect("pin_ks");
                let mut pin_vq = cuda
                    .alloc_pinned_bytes(n_misses * head_dim)
                    .expect("pin_vq");
                let mut pin_vs = cuda
                    .alloc_pinned_f32(n_misses * head_blocks)
                    .expect("pin_vs");
                for m in 0..n_misses {
                    let kv_h = miss_desc[m * 2] as usize;
                    let sl = miss_desc[m * 2 + 1] as usize;
                    let (kq, ks) = cpu_quantize_q8_head(&k_truth[kv_h][sl]);
                    let (vq, vs) = cpu_quantize_q8_head(&v_truth[kv_h][sl]);
                    pin_kq.as_i8_mut_slice()[m * head_dim..(m + 1) * head_dim].copy_from_slice(&kq);
                    pin_ks.as_mut_slice()[m * head_blocks..(m + 1) * head_blocks]
                        .copy_from_slice(&ks);
                    pin_vq.as_i8_mut_slice()[m * head_dim..(m + 1) * head_dim].copy_from_slice(&vq);
                    pin_vs.as_mut_slice()[m * head_blocks..(m + 1) * head_blocks]
                        .copy_from_slice(&vs);
                }

                let stage_kq = cuda.alloc_i8(n_misses * head_dim).expect("stage_kq");
                let stage_ks = cuda.alloc_f32(n_misses * head_blocks).expect("stage_ks");
                let stage_vq = cuda.alloc_i8(n_misses * head_dim).expect("stage_vq");
                let stage_vs = cuda.alloc_f32(n_misses * head_blocks).expect("stage_vs");
                stage_kq
                    .upload_i8_from_pinned_at(&cuda, 0, &pin_kq, 0, n_misses * head_dim)
                    .expect("h2d kq");
                stage_ks
                    .upload_f32_from_pinned_at(&cuda, 0, &pin_ks, 0, n_misses * head_blocks)
                    .expect("h2d ks");
                stage_vq
                    .upload_i8_from_pinned_at(&cuda, 0, &pin_vq, 0, n_misses * head_dim)
                    .expect("h2d vq");
                stage_vs
                    .upload_f32_from_pinned_at(&cuda, 0, &pin_vs, 0, n_misses * head_blocks)
                    .expect("h2d vs");

                specache_scatter_misses(
                    &cuda,
                    SpecacheKvCache::Q8 {
                        k_q8: &stage_kq,
                        k_scales: &stage_ks,
                        v_q8: &stage_vq,
                        v_scales: &stage_vs,
                    },
                    SpecacheKvCacheMut::Q8 {
                        k_q8: &mut cache_kq,
                        k_scales: &mut cache_ks,
                        v_q8: &mut cache_vq,
                        v_scales: &mut cache_vs,
                    },
                    &miss_desc_dev,
                    n_misses,
                    kv_heads,
                    total_slots,
                    head_dim,
                )
                .expect("scatter q8");

                let mut out_dev = cuda.alloc_f32(n_head * head_dim).expect("out");
                specache_attend_gathered(
                    &cuda,
                    &q_dev,
                    SpecacheKvCache::Q8 {
                        k_q8: &cache_kq,
                        k_scales: &cache_ks,
                        v_q8: &cache_vq,
                        v_scales: &cache_vs,
                    },
                    &slot_table_dev,
                    None,
                    &mut out_dev,
                    n_head,
                    kv_heads,
                    head_dim,
                    total_slots,
                    attended_len,
                    attended_len,
                    scale,
                    softcap,
                )
                .expect("attend q8");
                let mut got = vec![0.0f32; n_head * head_dim];
                cuda.finish_into(&out_dev, &mut got).expect("dl out q8");

                let err = max_abs_diff(&got, &want);
                eprintln!("attend_gathered Q8 hd={head_dim}: residual={err:.3e}");
                assert!(err < 3e-3, "Q8 attend hd={head_dim} err={err}");
            }
        }
    }

    #[test]
    fn specache_prefill_tile_merge_multi_tile_and_causal_diagonal() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        let n_head = 8usize;
        let kv_heads = 2usize;
        let per_kv = n_head / kv_heads;
        let head_dim = 128usize;
        let head_blocks = head_dim.div_ceil(32);
        let kv_stride = kv_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let softcap = 50.0f32;

        // 3 past prefix tiles (lengths 37, 64, 43 -> prefix = 144) + 1 causal
        // diagonal tile of length 35 (non-multiple of 8/16 to test tail rows).
        let tile_specs = [(0usize, 37usize), (37, 64), (101, 43), (144, 35)];
        let q_start_pos = 144usize;
        let n_rows = 35usize;
        let total_kv = q_start_pos + n_rows;

        let mut all_k = vec![0.0f32; total_kv * kv_stride];
        let mut all_v = vec![0.0f32; total_kv * kv_stride];
        for p in 0..total_kv {
            for c in 0..kv_stride {
                all_k[p * kv_stride + c] = ((p * 19 + c * 23) as f32 * 0.09).sin() * 1.1;
                all_v[p * kv_stride + c] = ((p * 29 + c * 11) as f32 * 0.11).cos() * 1.3;
            }
        }
        let q: Vec<f32> = (0..n_rows * n_head * head_dim)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.85)
            .collect();

        // Single-pass exact causal F32 reference over [0 .. q_start_pos + r].
        let mut want = vec![0.0f32; n_rows * n_head * head_dim];
        for r in 0..n_rows {
            let max_k = q_start_pos + r;
            for h in 0..n_head {
                let kv_h = h / per_kv;
                let qh = &q[(r * n_head + h) * head_dim..(r * n_head + h + 1) * head_dim];
                let ks: Vec<&[f32]> = (0..=max_k)
                    .map(|p| {
                        let base = p * kv_stride + kv_h * head_dim;
                        &all_k[base..base + head_dim]
                    })
                    .collect();
                let vs: Vec<&[f32]> = (0..=max_k)
                    .map(|p| {
                        let base = p * kv_stride + kv_h * head_dim;
                        &all_v[base..base + head_dim]
                    })
                    .collect();
                let row = cpu_exact_attention_row(qh, &ks, &vs, scale, softcap);
                let dst = (r * n_head + h) * head_dim;
                want[dst..dst + head_dim].copy_from_slice(&row);
            }
        }

        let q_dev = cuda.alloc_from(&q).expect("upload q");
        let mut acc_dev = cuda.alloc_f32(n_rows * n_head * head_dim).expect("acc");
        let mut max_dev = cuda.alloc_f32(n_rows * n_head).expect("row_max");
        let mut sum_dev = cuda.alloc_f32(n_rows * n_head).expect("row_sum");

        // --- F16 multi-tile merge ---
        for (idx, &(tile_start, tile_len)) in tile_specs.iter().enumerate() {
            let mut tk = Vec::with_capacity(tile_len * kv_stride);
            let mut tv = Vec::with_capacity(tile_len * kv_stride);
            for p in tile_start..tile_start + tile_len {
                for c in 0..kv_stride {
                    tk.push(f32_to_f16_rn(all_k[p * kv_stride + c]));
                    tv.push(f32_to_f16_rn(all_v[p * kv_stride + c]));
                }
            }
            let tk_dev = cuda.alloc_f16(tk.len()).expect("tk_f16");
            let tv_dev = cuda.alloc_f16(tv.len()).expect("tv_f16");
            tk_dev.upload_u16(&cuda, &tk).expect("up tk");
            tv_dev.upload_u16(&cuda, &tv).expect("up tv");

            specache_prefill_tile_merge(
                &cuda,
                &q_dev,
                SpecacheKvCache::F16 {
                    k: &tk_dev,
                    v: &tv_dev,
                },
                &mut acc_dev,
                &mut max_dev,
                &mut sum_dev,
                n_rows,
                q_start_pos,
                tile_start,
                tile_len,
                n_head,
                kv_heads,
                head_dim,
                idx == 0,
                idx + 1 == tile_specs.len(),
                scale,
                softcap,
            )
            .expect("prefill tile merge f16");
        }
        let mut got_f16 = vec![0.0f32; n_rows * n_head * head_dim];
        cuda.finish_into(&acc_dev, &mut got_f16)
            .expect("dl prefill f16");
        let err_f16 = max_abs_diff(&got_f16, &want);
        eprintln!("prefill_tile_merge F16: residual={err_f16:.3e}");
        assert!(
            err_f16 < 2e-4,
            "multi-tile F16 prefill merge error too high: {err_f16}"
        );

        // --- Q8 multi-tile merge (testing standalone finalize pass too) ---
        for (idx, &(tile_start, tile_len)) in tile_specs.iter().enumerate() {
            let mut tk_q = Vec::with_capacity(tile_len * kv_stride);
            let mut tk_s = Vec::with_capacity(tile_len * kv_heads * head_blocks);
            let mut tv_q = Vec::with_capacity(tile_len * kv_stride);
            let mut tv_s = Vec::with_capacity(tile_len * kv_heads * head_blocks);
            for p in tile_start..tile_start + tile_len {
                for kv_h in 0..kv_heads {
                    let base = p * kv_stride + kv_h * head_dim;
                    let (kq, ks) = cpu_quantize_q8_head(&all_k[base..base + head_dim]);
                    let (vq, vs) = cpu_quantize_q8_head(&all_v[base..base + head_dim]);
                    tk_q.extend_from_slice(&kq);
                    tk_s.extend_from_slice(&ks);
                    tv_q.extend_from_slice(&vq);
                    tv_s.extend_from_slice(&vs);
                }
            }
            let tk_q_dev = cuda.alloc_i8(tk_q.len()).expect("tk_q");
            let tk_s_dev = cuda.alloc_from(&tk_s).expect("tk_s");
            let tv_q_dev = cuda.alloc_i8(tv_q.len()).expect("tv_q");
            let tv_s_dev = cuda.alloc_from(&tv_s).expect("tv_s");
            tk_q_dev.upload_i8(&cuda, &tk_q).expect("up tk_q");
            tv_q_dev.upload_i8(&cuda, &tv_q).expect("up tv_q");

            specache_prefill_tile_merge(
                &cuda,
                &q_dev,
                SpecacheKvCache::Q8 {
                    k_q8: &tk_q_dev,
                    k_scales: &tk_s_dev,
                    v_q8: &tv_q_dev,
                    v_scales: &tv_s_dev,
                },
                &mut acc_dev,
                &mut max_dev,
                &mut sum_dev,
                n_rows,
                q_start_pos,
                tile_start,
                tile_len,
                n_head,
                kv_heads,
                head_dim,
                idx == 0,
                false,
                scale,
                softcap,
            )
            .expect("prefill tile merge q8");
        }
        // Finalize via tile_len = 0, is_last_tile = true.
        let dummy_q = cuda.alloc_i8(1).expect("dummy_q");
        let dummy_s = cuda.alloc_f32(1).expect("dummy_s");
        specache_prefill_tile_merge(
            &cuda,
            &q_dev,
            SpecacheKvCache::Q8 {
                k_q8: &dummy_q,
                k_scales: &dummy_s,
                v_q8: &dummy_q,
                v_scales: &dummy_s,
            },
            &mut acc_dev,
            &mut max_dev,
            &mut sum_dev,
            n_rows,
            q_start_pos,
            total_kv,
            0,
            n_head,
            kv_heads,
            head_dim,
            false,
            true,
            scale,
            softcap,
        )
        .expect("prefill finalize q8");

        let mut got_q8 = vec![0.0f32; n_rows * n_head * head_dim];
        cuda.finish_into(&acc_dev, &mut got_q8)
            .expect("dl prefill q8");
        let err_q8 = max_abs_diff(&got_q8, &want);
        eprintln!("prefill_tile_merge Q8: residual={err_q8:.3e}");
        assert!(
            err_q8 < 4e-3,
            "multi-tile Q8 prefill merge error too high: {err_q8}"
        );

        // Wrong-tile discrimination (attending only tile 0 instead of full prefix+diagonal).
        let (t0_start, t0_len) = tile_specs[0];
        let t0_k_vec: Vec<u16> = (t0_start..t0_start + t0_len)
            .flat_map(|p| {
                all_k[p * kv_stride..(p + 1) * kv_stride]
                    .iter()
                    .map(|&v| f32_to_f16_rn(v))
            })
            .collect();
        let t0_v_vec: Vec<u16> = (t0_start..t0_start + t0_len)
            .flat_map(|p| {
                all_v[p * kv_stride..(p + 1) * kv_stride]
                    .iter()
                    .map(|&v| f32_to_f16_rn(v))
            })
            .collect();
        let t0_k_dev = cuda.alloc_f16(t0_k_vec.len()).expect("t0 k");
        let t0_v_dev = cuda.alloc_f16(t0_v_vec.len()).expect("t0 v");
        t0_k_dev.upload_u16(&cuda, &t0_k_vec).expect("up t0 k");
        t0_v_dev.upload_u16(&cuda, &t0_v_vec).expect("up t0 v");
        specache_prefill_tile_merge(
            &cuda,
            &q_dev,
            SpecacheKvCache::F16 {
                k: &t0_k_dev,
                v: &t0_v_dev,
            },
            &mut acc_dev,
            &mut max_dev,
            &mut sum_dev,
            n_rows,
            q_start_pos,
            t0_start,
            t0_len,
            n_head,
            kv_heads,
            head_dim,
            true,
            true,
            scale,
            softcap,
        )
        .expect("wrong tile");
        let mut wrong_out = vec![0.0f32; n_rows * n_head * head_dim];
        cuda.finish_into(&acc_dev, &mut wrong_out)
            .expect("dl wrong prefill");
        let wrong_prefill_err = max_abs_diff(&wrong_out, &want);
        eprintln!("prefill_tile_merge wrong-tile discrimination: {wrong_prefill_err:.3e}");
        assert!(
            wrong_prefill_err > 1e-2 && wrong_prefill_err > err_f16 * 100.0,
            "wrong-tile discrimination too weak: wrong={wrong_prefill_err:.3e}, residual={err_f16:.3e}"
        );
    }

    #[test]
    fn specache_score_proxy_topk_tie_breaking_favors_smaller_pos() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        // Identical keys across 2048 positions force exact score ties across
        // multiple chunks; deterministic tie-breaking must pick [10 .. 10 + 48).
        let n_head = 8usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_stride = kv_heads * head_dim;
        let total_ctx = 2100usize;
        let mid_start = 10usize;
        let mid_end = 2058usize;
        let top_k = 48usize;

        let keys = vec![0.5f32; total_ctx * kv_stride];
        let q = vec![0.25f32; n_head * head_dim];
        let keys_dev = cuda.alloc_from(&keys).expect("keys");
        let q_dev = cuda.alloc_from(&q).expect("q");

        let bits = SpecacheProxyBits::TwoBit;
        let mut proxy_dev = cuda
            .alloc_u8(total_ctx * bits.row_bytes(kv_stride))
            .expect("proxy");
        specache_quantize_keys(
            &cuda,
            &keys_dev,
            None,
            None,
            &mut proxy_dev,
            0,
            total_ctx,
            kv_stride,
            bits,
        )
        .expect("quantize uniform");

        let scratch_bytes =
            specache_score_scratch_bytes(n_head, kv_heads, mid_end - mid_start, top_k);
        let mut scratch = cuda.alloc_u8(scratch_bytes).expect("scratch");
        let mut out_dev = cuda.alloc_i32(kv_heads * top_k).expect("out");

        specache_score_proxy_topk(
            &cuda,
            &q_dev,
            None,
            &proxy_dev,
            &mut out_dev,
            &mut scratch,
            mid_start,
            mid_end,
            top_k,
            n_head,
            kv_heads,
            head_dim,
            bits,
            1.0 / (head_dim as f32).sqrt(),
            0.0,
        )
        .expect("score uniform ties");

        let mut got = vec![0i32; kv_heads * top_k];
        cuda.synchronize().expect("sync");
        out_dev.download_i32(&cuda, &mut got).expect("dl");

        let want_head: Vec<i32> = (mid_start..mid_start + top_k).map(|p| p as i32).collect();
        for kv_h in 0..kv_heads {
            assert_eq!(
                &got[kv_h * top_k..(kv_h + 1) * top_k],
                want_head.as_slice(),
                "exact ties must break in favour of smaller positions"
            );
        }
    }

    #[test]
    fn specache_pinned_buffer_byte_u16_i8_async_round_trip() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        // Raw byte view + offset round-trip.
        let mut src = cuda.alloc_pinned_bytes(130).expect("alloc pinned bytes");
        let mut dst = cuda
            .alloc_pinned_bytes(130)
            .expect("alloc pinned bytes dst");
        assert!(src.byte_len() >= 130);
        for (i, b) in src.as_u8_mut_slice()[..130].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let dev_u8 = cuda.alloc_u8(160).expect("alloc dev u8");
        dev_u8
            .upload_bytes_from_pinned_at(&cuda, 16, &src, 8, 96)
            .expect("h2d bytes");
        dev_u8
            .download_bytes_into_pinned_at(&cuda, 16, &mut dst, 12, 96)
            .expect("d2h bytes");
        cuda.synchronize().expect("sync bytes");
        assert_eq!(&dst.as_u8_slice()[12..108], &src.as_u8_slice()[8..104]);

        // u16 (F16) async round-trip with offsets.
        for (i, v) in src.as_u16_mut_slice()[..48].iter_mut().enumerate() {
            *v = (i as u16).wrapping_mul(521).wrapping_add(3);
        }
        let dev_f16 = cuda.alloc_f16(64).expect("alloc f16");
        dev_f16
            .upload_u16_from_pinned_at(&cuda, 4, &src, 2, 40)
            .expect("h2d u16");
        dev_f16
            .download_u16_into_pinned_at(&cuda, 4, &mut dst, 6, 40)
            .expect("d2h u16");
        cuda.synchronize().expect("sync u16");
        assert_eq!(&dst.as_u16_slice()[6..46], &src.as_u16_slice()[2..42]);

        // i8 async round-trip with offsets.
        for (i, v) in src.as_i8_mut_slice()[..80].iter_mut().enumerate() {
            *v = ((i as i32 * 13) % 255 - 127) as i8;
        }
        let dev_i8 = cuda.alloc_i8(96).expect("alloc i8");
        dev_i8
            .upload_i8_from_pinned_at(&cuda, 8, &src, 4, 72)
            .expect("h2d i8");
        dev_i8
            .download_i8_into_pinned_at(&cuda, 8, &mut dst, 10, 72)
            .expect("d2h i8");
        cuda.synchronize().expect("sync i8");
        assert_eq!(&dst.as_i8_slice()[10..82], &src.as_i8_slice()[4..76]);

        // Dtype and bounds validation.
        assert!(
            dev_f16
                .upload_i8_from_pinned_at(&cuda, 0, &src, 0, 8)
                .is_err()
        );
        assert!(
            dev_i8
                .upload_u16_from_pinned_at(&cuda, 0, &src, 0, 8)
                .is_err()
        );
        assert!(
            dev_i8
                .upload_i8_from_pinned_at(&cuda, 90, &src, 0, 10)
                .is_err()
        );
    }

    #[test]
    fn specache_fp4_append_scatter_attend_and_prefill_tile_merge() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        // Validate every supported FP4 head_dim {32, 64, 128, 256, 512}:
        // 1. specache_append_kv_with_mirror matches store_kv_fp4_rows bit-for-bit.
        // 2. specache_scatter_misses + specache_attend_gathered matches dense
        //    FP4 attention (hadamard_heads + attn_decode_fp4 + inverse hadamard).
        // 3. multi-tile specache_prefill_tile_merge matches single-tile and
        //    per-row gathered attention.
        for head_dim in [32usize, 64, 128, 256, 512] {
            let n_head = 4usize;
            let kv_heads = 2usize;
            let kv_stride = kv_heads * head_dim;
            let seq_len = 37usize;
            let total_slots = 40usize;
            let packed_head = head_dim / 2;
            let scale_head = head_dim / 16;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let softcap = if head_dim == 128 { 30.0f32 } else { 0.0f32 };

            let mut state = 0x5EED_F00Du64 ^ (head_dim as u64);
            let mut next_f32 = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 33) as u32) as f32 / (u32::MAX as f32);
                (u - 0.5) * 1.4
            };

            let q_host: Vec<f32> = (0..seq_len * n_head * head_dim)
                .map(|_| next_f32())
                .collect();
            let k_host: Vec<f32> = (0..seq_len * kv_stride).map(|_| next_f32()).collect();
            let v_host: Vec<f32> = (0..seq_len * kv_stride).map(|_| next_f32()).collect();

            let q_dev = cuda.alloc_f32(q_host.len()).expect("alloc q");
            q_dev.upload(&cuda, &q_host).expect("upload q");
            let k_dev = cuda.alloc_f32(k_host.len()).expect("alloc k");
            k_dev.upload(&cuda, &k_host).expect("upload k");
            let v_dev = cuda.alloc_f32(v_host.len()).expect("alloc v");
            v_dev.upload(&cuda, &v_host).expect("upload v");

            // Reference contiguous FP4 KV via store_kv_fp4_rows.
            let mut ref_k = cuda.alloc_u8(seq_len * kv_stride / 2).expect("ref k");
            let mut ref_ks = cuda.alloc_u8(seq_len * kv_stride / 16).expect("ref ks");
            let mut ref_v = cuda.alloc_u8(seq_len * kv_stride / 2).expect("ref v");
            let mut ref_vs = cuda.alloc_u8(seq_len * kv_stride / 16).expect("ref vs");
            crate::store_kv_fp4_rows(
                &cuda,
                &mut ref_k,
                &mut ref_ks,
                &mut ref_v,
                &mut ref_vs,
                &k_dev,
                &v_dev,
                0,
                0,
                seq_len,
                kv_heads,
                head_dim,
                kv_stride,
                seq_len,
            )
            .expect("store_kv_fp4_rows");

            // Head-major exact cache populated by specache_append_kv_with_mirror for
            // first 5 positions, and by specache_scatter_misses for the remaining 8.
            let mut cache_k = cuda
                .alloc_u8(kv_heads * total_slots * packed_head)
                .expect("cache k");
            let mut cache_ks = cuda
                .alloc_u8(kv_heads * total_slots * scale_head)
                .expect("cache ks");
            let mut cache_v = cuda
                .alloc_u8(kv_heads * total_slots * packed_head)
                .expect("cache v");
            let mut cache_vs = cuda
                .alloc_u8(kv_heads * total_slots * scale_head)
                .expect("cache vs");

            let mut mirror_k = cuda.alloc_u8(kv_stride / 2).expect("mirror k");
            let mut mirror_ks = cuda.alloc_u8(kv_stride / 16).expect("mirror ks");
            let mut mirror_v = cuda.alloc_u8(kv_stride / 2).expect("mirror v");
            let mut mirror_vs = cuda.alloc_u8(kv_stride / 16).expect("mirror vs");

            let mut ref_k_host = vec![0u8; seq_len * kv_stride / 2];
            let mut ref_ks_host = vec![0u8; seq_len * kv_stride / 16];
            let mut ref_v_host = vec![0u8; seq_len * kv_stride / 2];
            let mut ref_vs_host = vec![0u8; seq_len * kv_stride / 16];
            cuda.synchronize().expect("sync ref");
            ref_k.download_u8(&cuda, &mut ref_k_host).expect("dl ref k");
            ref_ks
                .download_u8(&cuda, &mut ref_ks_host)
                .expect("dl ref ks");
            ref_v.download_u8(&cuda, &mut ref_v_host).expect("dl ref v");
            ref_vs
                .download_u8(&cuda, &mut ref_vs_host)
                .expect("dl ref vs");

            // Permute slot mapping to exercise non-trivial slot_table gather.
            let slot_of = |pos: usize| (pos * 3 + 5) % total_slots;

            for pos in 0..5 {
                let k_row = k_dev.view(pos * kv_stride, kv_stride).expect("k view");
                let v_row = v_dev.view(pos * kv_stride, kv_stride).expect("v view");
                specache_append_kv_with_mirror(
                    &cuda,
                    &k_row,
                    &v_row,
                    SpecacheKvCacheMut::Fp4 {
                        k_fp4: &mut cache_k,
                        k_scales: &mut cache_ks,
                        v_fp4: &mut cache_v,
                        v_scales: &mut cache_vs,
                    },
                    Some(SpecacheKvCacheMut::Fp4 {
                        k_fp4: &mut mirror_k,
                        k_scales: &mut mirror_ks,
                        v_fp4: &mut mirror_v,
                        v_scales: &mut mirror_vs,
                    }),
                    None,
                    slot_of(pos),
                    kv_heads,
                    total_slots,
                    head_dim,
                )
                .expect("append fp4 with mirror");
                cuda.synchronize().expect("sync append");
                let mut mk = vec![0u8; kv_stride / 2];
                let mut mks = vec![0u8; kv_stride / 16];
                let mut mv = vec![0u8; kv_stride / 2];
                let mut mvs = vec![0u8; kv_stride / 16];
                mirror_k.download_u8(&cuda, &mut mk).expect("dl mk");
                mirror_ks.download_u8(&cuda, &mut mks).expect("dl mks");
                mirror_v.download_u8(&cuda, &mut mv).expect("dl mv");
                mirror_vs.download_u8(&cuda, &mut mvs).expect("dl mvs");
                let r_b = pos * (kv_stride / 2);
                let r_s = pos * (kv_stride / 16);
                assert_eq!(&mk, &ref_k_host[r_b..r_b + kv_stride / 2]);
                assert_eq!(&mks, &ref_ks_host[r_s..r_s + kv_stride / 16]);
                assert_eq!(&mv, &ref_v_host[r_b..r_b + kv_stride / 2]);
                assert_eq!(&mvs, &ref_vs_host[r_s..r_s + kv_stride / 16]);
            }

            // Scatter positions 5..seq_len via specache_scatter_misses.
            let n_misses = (seq_len - 5) * kv_heads;
            let mut src_k = Vec::with_capacity(n_misses * packed_head);
            let mut src_ks = Vec::with_capacity(n_misses * scale_head);
            let mut src_v = Vec::with_capacity(n_misses * packed_head);
            let mut src_vs = Vec::with_capacity(n_misses * scale_head);
            let mut desc = Vec::with_capacity(n_misses * 2);
            for pos in 5..seq_len {
                for kv_h in 0..kv_heads {
                    let b_off = pos * (kv_stride / 2) + kv_h * packed_head;
                    let s_off = pos * (kv_stride / 16) + kv_h * scale_head;
                    src_k.extend_from_slice(&ref_k_host[b_off..b_off + packed_head]);
                    src_ks.extend_from_slice(&ref_ks_host[s_off..s_off + scale_head]);
                    src_v.extend_from_slice(&ref_v_host[b_off..b_off + packed_head]);
                    src_vs.extend_from_slice(&ref_vs_host[s_off..s_off + scale_head]);
                    desc.push(kv_h as i32);
                    desc.push(slot_of(pos) as i32);
                }
            }
            let src_k_dev = cuda.alloc_u8(src_k.len()).expect("src k");
            let src_ks_dev = cuda.alloc_u8(src_ks.len()).expect("src ks");
            let src_v_dev = cuda.alloc_u8(src_v.len()).expect("src v");
            let src_vs_dev = cuda.alloc_u8(src_vs.len()).expect("src vs");
            let desc_dev = cuda.alloc_i32(desc.len()).expect("desc");
            src_k_dev.upload_u8(&cuda, &src_k).expect("up src k");
            src_ks_dev.upload_u8(&cuda, &src_ks).expect("up src ks");
            src_v_dev.upload_u8(&cuda, &src_v).expect("up src v");
            src_vs_dev.upload_u8(&cuda, &src_vs).expect("up src vs");
            desc_dev.upload_i32(&cuda, &desc).expect("up desc");

            specache_scatter_misses(
                &cuda,
                SpecacheKvCache::Fp4 {
                    k_fp4: &src_k_dev,
                    k_scales: &src_ks_dev,
                    v_fp4: &src_v_dev,
                    v_scales: &src_vs_dev,
                },
                SpecacheKvCacheMut::Fp4 {
                    k_fp4: &mut cache_k,
                    k_scales: &mut cache_ks,
                    v_fp4: &mut cache_v,
                    v_scales: &mut cache_vs,
                },
                &desc_dev,
                n_misses,
                kv_heads,
                total_slots,
                head_dim,
            )
            .expect("scatter fp4 misses");

            // Attend gathered for the last query row over all `seq_len` positions.
            let mut slots_host = vec![0i32; kv_heads * seq_len];
            for kv_h in 0..kv_heads {
                for pos in 0..seq_len {
                    slots_host[kv_h * seq_len + pos] = slot_of(pos) as i32;
                }
            }
            let slots_dev = cuda.alloc_i32(slots_host.len()).expect("slots");
            slots_dev.upload_i32(&cuda, &slots_host).expect("up slots");
            let q_last = q_dev
                .view((seq_len - 1) * n_head * head_dim, n_head * head_dim)
                .expect("q_last view");
            let mut got_gathered = cuda.alloc_f32(n_head * head_dim).expect("got gathered");
            specache_attend_gathered(
                &cuda,
                &q_last,
                SpecacheKvCache::Fp4 {
                    k_fp4: &cache_k,
                    k_scales: &cache_ks,
                    v_fp4: &cache_v,
                    v_scales: &cache_vs,
                },
                &slots_dev,
                None,
                &mut got_gathered,
                n_head,
                kv_heads,
                head_dim,
                total_slots,
                seq_len,
                seq_len,
                scale,
                softcap,
            )
            .expect("attend gathered fp4");

            // Two-tile causal prefill merge across tiles [0..19) and [19..37).
            let mut acc_out = cuda.alloc_f32(q_host.len()).expect("acc out");
            let mut row_max = cuda.alloc_f32(seq_len * n_head).expect("row max");
            let mut row_sum = cuda.alloc_f32(seq_len * n_head).expect("row sum");
            let tile0_len = 19usize;
            let tile1_len = seq_len - tile0_len;
            let t0_k = ref_k.view(0, tile0_len * kv_stride / 2).expect("t0 k");
            let t0_ks = ref_ks.view(0, tile0_len * kv_stride / 16).expect("t0 ks");
            let t0_v = ref_v.view(0, tile0_len * kv_stride / 2).expect("t0 v");
            let t0_vs = ref_vs.view(0, tile0_len * kv_stride / 16).expect("t0 vs");
            specache_prefill_tile_merge(
                &cuda,
                &q_dev,
                SpecacheKvCache::Fp4 {
                    k_fp4: &t0_k,
                    k_scales: &t0_ks,
                    v_fp4: &t0_v,
                    v_scales: &t0_vs,
                },
                &mut acc_out,
                &mut row_max,
                &mut row_sum,
                seq_len,
                0,
                0,
                tile0_len,
                n_head,
                kv_heads,
                head_dim,
                true,
                false,
                scale,
                softcap,
            )
            .expect("prefill tile 0 fp4");
            let t1_k = ref_k
                .view(tile0_len * kv_stride / 2, tile1_len * kv_stride / 2)
                .expect("t1 k");
            let t1_ks = ref_ks
                .view(tile0_len * kv_stride / 16, tile1_len * kv_stride / 16)
                .expect("t1 ks");
            let t1_v = ref_v
                .view(tile0_len * kv_stride / 2, tile1_len * kv_stride / 2)
                .expect("t1 v");
            let t1_vs = ref_vs
                .view(tile0_len * kv_stride / 16, tile1_len * kv_stride / 16)
                .expect("t1 vs");
            specache_prefill_tile_merge(
                &cuda,
                &q_dev,
                SpecacheKvCache::Fp4 {
                    k_fp4: &t1_k,
                    k_scales: &t1_ks,
                    v_fp4: &t1_v,
                    v_scales: &t1_vs,
                },
                &mut acc_out,
                &mut row_max,
                &mut row_sum,
                seq_len,
                0,
                tile0_len,
                tile1_len,
                n_head,
                kv_heads,
                head_dim,
                false,
                true,
                scale,
                softcap,
            )
            .expect("prefill tile 1 fp4");

            // Dense FP4 reference for the last row via hadamard_heads + attention_decode_fp4_opts + inverse.
            let mut q_rot = cuda.alloc_f32(n_head * head_dim).expect("q_rot");
            q_rot
                .upload(&cuda, &q_host[(seq_len - 1) * n_head * head_dim..])
                .expect("up q_rot");
            crate::hadamard_heads(&cuda, &mut q_rot, n_head, head_dim, true)
                .expect("forward hadamard");
            let mut ref_out = cuda.alloc_f32(n_head * head_dim).expect("ref_out");
            let mut splits =
                crate::AttentionSplits::new(&cuda, n_head * head_dim, n_head).expect("splits");
            crate::attn::attention_decode_fp4_opts(
                &cuda,
                &q_rot,
                0,
                &mut ref_out,
                0,
                &mut splits,
                crate::Fp4CacheView {
                    k: &ref_k,
                    k_scales: &ref_ks,
                    v: &ref_v,
                    v_scales: &ref_vs,
                    cache_len: seq_len,
                },
                Some((seq_len - 1, 0)),
                None,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                false,
                scale,
                softcap,
                crate::AttentionBiasInputs::default(),
                None,
                None,
            )
            .expect("dense attention_decode_fp4_opts");
            crate::hadamard_heads(&cuda, &mut ref_out, n_head, head_dim, false)
                .expect("inverse hadamard");

            cuda.synchronize().expect("sync final");
            let mut gathered_host = vec![0.0f32; n_head * head_dim];
            let mut prefill_host = vec![0.0f32; q_host.len()];
            let mut ref_host = vec![0.0f32; n_head * head_dim];
            got_gathered
                .download(&cuda, &mut gathered_host)
                .expect("dl gathered");
            acc_out
                .download(&cuda, &mut prefill_host)
                .expect("dl prefill");
            ref_out.download(&cuda, &mut ref_host).expect("dl ref");

            let prefill_last = &prefill_host[(seq_len - 1) * n_head * head_dim..];
            let max_diff_gathered = gathered_host
                .iter()
                .zip(&ref_host)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_diff_prefill = prefill_last
                .iter()
                .zip(&ref_host)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_gathered < 1e-5,
                "head_dim={head_dim}: gathered vs dense FP4 diff {max_diff_gathered:.3e}"
            );
            assert!(
                max_diff_prefill < 1e-5,
                "head_dim={head_dim}: multi-tile prefill vs dense FP4 diff {max_diff_prefill:.3e}"
            );
        }
    }
}
