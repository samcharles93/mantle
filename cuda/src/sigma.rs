//! Safe Rust wrappers for Nemotron-Labs-Sigma CUDA kernels (`kernels/sigma.cu`).

use crate::attn::{require_f16, require_f32};
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, count, dim, ffi};

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaSigmaBlockAttnExtF16(
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        cache_k: *const u16,
        cache_v: *const u16,
        out: *mut f32,
        block_len: i32,
        prefix_len: i32,
        prefix_len_dev: *const i32,
        min_prefix_pos: i32,
        min_prefix_pos_dev: *const i32,
        sink_logits: *const f32,
        sparse_indices: *const i32,
        sparse_len: i32,
        guided: i32,
        causal_in_block: i32,
        ring: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn mantleCudaSigmaBlockAttnExtQ8(
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        cache_k: *const i8,
        cache_v: *const i8,
        cache_k_scales: *const f32,
        cache_v_scales: *const f32,
        out: *mut f32,
        block_len: i32,
        prefix_len: i32,
        prefix_len_dev: *const i32,
        min_prefix_pos: i32,
        min_prefix_pos_dev: *const i32,
        sink_logits: *const f32,
        sparse_indices: *const i32,
        sparse_len: i32,
        guided: i32,
        causal_in_block: i32,
        ring: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        stream: ffi::CudaStream,
    ) -> i32;
}

/// Optional prefix KV cache view for [`sigma_block_attention`] and
/// [`sigma_block_attention_ext`].
pub enum SigmaPrefixKv<'a> {
    /// No prefix (isolated / unconditional block).
    None,
    /// F16 prefix ring cache.
    F16 {
        k: &'a DeviceBuffer,
        v: &'a DeviceBuffer,
        cache_len: usize,
    },
    /// Q8 prefix ring cache with per-32-element f32 scales.
    Q8 {
        k: &'a DeviceBuffer,
        v: &'a DeviceBuffer,
        k_scales: &'a DeviceBuffer,
        v_scales: &'a DeviceBuffer,
        blocks_per_row: usize,
        cache_len: usize,
    },
}

/// Parameters for [`sigma_block_attention`].
pub struct SigmaBlockAttnArgs<'a> {
    pub q: &'a DeviceBuffer,
    pub k_blk: &'a DeviceBuffer,
    pub v_blk: &'a DeviceBuffer,
    pub prefix: SigmaPrefixKv<'a>,
    pub out: &'a mut DeviceBuffer,
    /// Rows per branch (`total_rows = if guided { 2 * block_len } else { block_len }`).
    pub block_len: usize,
    /// Number of committed prefix positions (`0` for isolated).
    pub prefix_len: usize,
    /// When true, `q`/`k_blk`/`v_blk`/`out` hold `2 * block_len` rows:
    /// branch 0 attends to `prefix + blk[0..block_len]`, branch 1 attends only
    /// to `blk[block_len..2*block_len]`.
    pub guided: bool,
    pub kv_stride: usize,
    pub head_dim: usize,
    pub n_head: usize,
    pub kv_heads: usize,
    pub scale: f32,
    pub softcap: f32,
    pub window: usize,
}

/// Extended parameters for [`sigma_block_attention_ext`] supporting causal
/// in-block masking, device-resident prefix lengths for CUDA graph capture,
/// per-head attention sinks, sparse gathered prefix indices, and linear/ring
/// cache addressing.
pub struct SigmaBlockAttnExtArgs<'a> {
    pub q: &'a DeviceBuffer,
    pub k_blk: &'a DeviceBuffer,
    pub v_blk: &'a DeviceBuffer,
    pub prefix: SigmaPrefixKv<'a>,
    pub out: &'a mut DeviceBuffer,
    /// Rows per branch (`total_rows = if guided { 2 * block_len } else { block_len }`).
    pub block_len: usize,
    /// Host prefix length used when `prefix_len_dev` is `None`.
    pub prefix_len: usize,
    /// Optional `[1]` i32 device buffer holding live prefix length `P`.
    pub prefix_len_dev: Option<&'a DeviceBuffer>,
    /// Optional `[n_head]` f32 per-head attention sink bias logits.
    pub sink_logits: Option<&'a DeviceBuffer>,
    /// Optional `[sparse_len]` i32 prefix positions used when `P > sparse_len`.
    pub sparse_indices: Option<&'a DeviceBuffer>,
    /// Number of entries in `sparse_indices`.
    pub sparse_len: usize,
    /// When true, `q`/`k_blk`/`v_blk`/`out` hold `2 * block_len` rows.
    pub guided: bool,
    /// When true, block row `b` attends to prefix rows plus block rows `j <= b`.
    pub causal_in_block: bool,
    /// When true, wrap prefix positions modulo `cache_len`.
    pub ring: bool,
    pub kv_stride: usize,
    pub head_dim: usize,
    pub n_head: usize,
    pub kv_heads: usize,
    pub scale: f32,
    pub softcap: f32,
    pub window: usize,
}

fn require_dtype(
    op: &'static str,
    buf: &DeviceBuffer,
    dtype: DType,
    need: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    if buf.dtype() != dtype {
        return Err(CudaError::invalid(
            op,
            format!("{name} must be {dtype:?}, got {:?}", buf.dtype()),
        ));
    }
    buf.require_len(need, op)
}

struct ValidatedBlockIo {
    q_ptr: *const f32,
    kb_ptr: *const f32,
    vb_ptr: *const f32,
    out_ptr: *mut f32,
    block_len_c: i32,
    kv_stride_c: i32,
    head_dim_c: i32,
    n_head_c: i32,
    kv_heads_c: i32,
}

#[allow(clippy::too_many_arguments)]
fn validate_block_io(
    op: &'static str,
    q: &DeviceBuffer,
    k_blk: &DeviceBuffer,
    v_blk: &DeviceBuffer,
    out: &mut DeviceBuffer,
    block_len: usize,
    guided: bool,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
) -> Result<ValidatedBlockIo, CudaError> {
    if kv_heads == 0 || !n_head.is_multiple_of(kv_heads) {
        return Err(CudaError::invalid(
            op,
            format!("n_head ({n_head}) must be a positive multiple of kv_heads ({kv_heads})"),
        ));
    }
    let min_kv_stride = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(op, "kv_heads * head_dim overflows"))?;
    if kv_stride < min_kv_stride {
        return Err(CudaError::invalid(
            op,
            format!("kv_stride ({kv_stride}) < kv_heads * head_dim ({min_kv_stride})"),
        ));
    }
    let total_rows = if guided {
        block_len
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(op, "guided row count overflows"))?
    } else {
        block_len
    };
    let q_elems = total_rows
        .checked_mul(n_head)
        .and_then(|x| x.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(op, "q element count overflows"))?;
    let kv_elems = total_rows
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(op, "kv element count overflows"))?;
    require_f32(op, q, q_elems, "q")?;
    require_f32(op, k_blk, kv_elems, "k_blk")?;
    require_f32(op, v_blk, kv_elems, "v_blk")?;
    require_f32(op, out, q_elems, "out")?;

    Ok(ValidatedBlockIo {
        q_ptr: q.f32_const(op)?,
        kb_ptr: k_blk.f32_const(op)?,
        vb_ptr: v_blk.f32_const(op)?,
        out_ptr: out.f32_ptr(op)?,
        block_len_c: dim(op, "block_len", block_len)?,
        kv_stride_c: dim(op, "kv_stride", kv_stride)?,
        head_dim_c: dim(op, "head_dim", head_dim)?,
        n_head_c: dim(op, "n_head", n_head)?,
        kv_heads_c: dim(op, "kv_heads", kv_heads)?,
    })
}

struct ValidatedPrefix {
    ck_f16: *const u16,
    cv_f16: *const u16,
    ck_q8: *const i8,
    cv_q8: *const i8,
    k_sc: *const f32,
    v_sc: *const f32,
    use_q8: bool,
    bpr: i32,
    cache_len: i32,
    cache_len_usize: usize,
}

fn validate_prefix_kv(
    op: &'static str,
    prefix: SigmaPrefixKv<'_>,
    need_prefix: bool,
    kv_stride: usize,
) -> Result<ValidatedPrefix, CudaError> {
    match prefix {
        SigmaPrefixKv::None => {
            if need_prefix {
                return Err(CudaError::invalid(
                    op,
                    "prefix_len > 0 or prefix_len_dev requires a prefix KV cache",
                ));
            }
            Ok(ValidatedPrefix {
                ck_f16: std::ptr::null(),
                cv_f16: std::ptr::null(),
                ck_q8: std::ptr::null(),
                cv_q8: std::ptr::null(),
                k_sc: std::ptr::null(),
                v_sc: std::ptr::null(),
                use_q8: false,
                bpr: 0,
                cache_len: 0,
                cache_len_usize: 0,
            })
        }
        SigmaPrefixKv::F16 { k, v, cache_len } => {
            if need_prefix {
                if cache_len == 0 {
                    return Err(CudaError::invalid(op, "cache_len must be positive"));
                }
                let cache_elems = cache_len
                    .checked_mul(kv_stride)
                    .ok_or_else(|| CudaError::invalid(op, "cache_len * kv_stride overflows"))?;
                require_f16(op, k, cache_elems, "cache_k_f16")?;
                require_f16(op, v, cache_elems, "cache_v_f16")?;
            }
            Ok(ValidatedPrefix {
                ck_f16: if need_prefix {
                    k.u16_const(op)?
                } else {
                    std::ptr::null()
                },
                cv_f16: if need_prefix {
                    v.u16_const(op)?
                } else {
                    std::ptr::null()
                },
                ck_q8: std::ptr::null(),
                cv_q8: std::ptr::null(),
                k_sc: std::ptr::null(),
                v_sc: std::ptr::null(),
                use_q8: false,
                bpr: 0,
                cache_len: count(op, "cache_len", cache_len)?,
                cache_len_usize: cache_len,
            })
        }
        SigmaPrefixKv::Q8 {
            k,
            v,
            k_scales,
            v_scales,
            blocks_per_row,
            cache_len,
        } => {
            if need_prefix {
                if cache_len == 0 {
                    return Err(CudaError::invalid(op, "cache_len must be positive"));
                }
                if blocks_per_row.saturating_mul(32) < kv_stride {
                    return Err(CudaError::invalid(
                        op,
                        format!("blocks_per_row ({blocks_per_row}) * 32 < kv_stride ({kv_stride})"),
                    ));
                }
                let cache_elems = cache_len
                    .checked_mul(kv_stride)
                    .ok_or_else(|| CudaError::invalid(op, "cache_len * kv_stride overflows"))?;
                let scale_elems = cache_len.checked_mul(blocks_per_row).ok_or_else(|| {
                    CudaError::invalid(op, "cache_len * blocks_per_row overflows")
                })?;
                require_dtype(op, k, DType::I8, cache_elems, "cache_k_q8")?;
                require_dtype(op, v, DType::I8, cache_elems, "cache_v_q8")?;
                require_f32(op, k_scales, scale_elems, "cache_k_scales")?;
                require_f32(op, v_scales, scale_elems, "cache_v_scales")?;
            }
            Ok(ValidatedPrefix {
                ck_f16: std::ptr::null(),
                cv_f16: std::ptr::null(),
                ck_q8: if need_prefix {
                    k.i8_const(op)?
                } else {
                    std::ptr::null()
                },
                cv_q8: if need_prefix {
                    v.i8_const(op)?
                } else {
                    std::ptr::null()
                },
                k_sc: if need_prefix {
                    k_scales.f32_const(op)?
                } else {
                    std::ptr::null()
                },
                v_sc: if need_prefix {
                    v_scales.f32_const(op)?
                } else {
                    std::ptr::null()
                },
                use_q8: true,
                bpr: count(op, "blocks_per_row", blocks_per_row)?,
                cache_len: count(op, "cache_len", cache_len)?,
                cache_len_usize: cache_len,
            })
        }
    }
}

/// Non-causal bidirectional block attention over an optional F16 or Q8 prefix
/// KV cache plus ephemeral F32 block KV rows.
pub fn sigma_block_attention(cuda: &Cuda, args: SigmaBlockAttnArgs<'_>) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSigmaBlockAttentionF32";
    let io = validate_block_io(
        OP,
        args.q,
        args.k_blk,
        args.v_blk,
        args.out,
        args.block_len,
        args.guided,
        args.kv_stride,
        args.head_dim,
        args.n_head,
        args.kv_heads,
    )?;
    let prefix = validate_prefix_kv(OP, args.prefix, args.prefix_len > 0, args.kv_stride)?;
    let prefix_len_c = count(OP, "prefix_len", args.prefix_len)?;
    let window_c = count(OP, "window", args.window)?;

    // SAFETY: all input/output buffers and optional prefix caches were validated above.
    check(
        unsafe {
            ffi::mantleCudaSigmaBlockAttentionF32(
                io.q_ptr,
                io.kb_ptr,
                io.vb_ptr,
                prefix.ck_f16,
                prefix.cv_f16,
                prefix.ck_q8,
                prefix.cv_q8,
                prefix.k_sc,
                prefix.v_sc,
                io.out_ptr,
                io.block_len_c,
                prefix_len_c,
                i32::from(args.guided),
                i32::from(prefix.use_q8),
                io.kv_stride_c,
                prefix.bpr,
                io.head_dim_c,
                io.n_head_c,
                io.kv_heads_c,
                prefix.cache_len,
                args.scale,
                args.softcap,
                window_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Extended block attention over an optional F16 or Q8 prefix KV cache plus
/// ephemeral F32 block KV rows, supporting causal in-block masking,
/// device-resident prefix lengths, per-head sink logits, sparse prefix indices,
/// and non-ring addressing.
pub fn sigma_block_attention_ext(
    cuda: &Cuda,
    args: SigmaBlockAttnExtArgs<'_>,
) -> Result<(), CudaError> {
    sigma_block_attention_ext_clamped(cuda, args, 0, None)
}

/// Variant of [`sigma_block_attention_ext`] that clamps dense prefix attention
/// to positions `>= min_prefix_pos` (or `*min_prefix_pos_dev` when supplied),
/// letting ring-KV drafters skip overwritten slots after a post-wrap rewind
/// while preserving CUDA graph replay.
pub fn sigma_block_attention_ext_clamped(
    cuda: &Cuda,
    args: SigmaBlockAttnExtArgs<'_>,
    min_prefix_pos: usize,
    min_prefix_pos_dev: Option<&DeviceBuffer>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSigmaBlockAttnExt";
    let io = validate_block_io(
        OP,
        args.q,
        args.k_blk,
        args.v_blk,
        args.out,
        args.block_len,
        args.guided,
        args.kv_stride,
        args.head_dim,
        args.n_head,
        args.kv_heads,
    )?;
    let need_prefix = args.prefix_len > 0 || args.prefix_len_dev.is_some();
    let prefix = validate_prefix_kv(OP, args.prefix, need_prefix, args.kv_stride)?;

    let prefix_len_dev_ptr = match args.prefix_len_dev {
        Some(buf) => {
            require_dtype(OP, buf, DType::I32, 1, "prefix_len_dev")?;
            buf.i32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let min_prefix_pos_dev_ptr = match min_prefix_pos_dev {
        Some(buf) => {
            require_dtype(OP, buf, DType::I32, 1, "min_prefix_pos_dev")?;
            buf.i32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let sink_ptr = match args.sink_logits {
        Some(buf) => {
            require_f32(OP, buf, args.n_head, "sink_logits")?;
            buf.f32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let sparse_ptr = match args.sparse_indices {
        Some(buf) => {
            require_dtype(OP, buf, DType::I32, args.sparse_len, "sparse_indices")?;
            buf.i32_const(OP)?
        }
        None => std::ptr::null(),
    };

    let dense_linear = !args.ring
        && args.prefix_len_dev.is_none()
        && (args.sparse_indices.is_none() || args.prefix_len <= args.sparse_len);
    if dense_linear && args.prefix_len > prefix.cache_len_usize {
        return Err(CudaError::invalid(
            OP,
            format!(
                "linear prefix_len ({}) exceeds cache_len ({})",
                args.prefix_len, prefix.cache_len_usize
            ),
        ));
    }

    let prefix_len_c = count(OP, "prefix_len", args.prefix_len)?;
    let min_prefix_pos_c = count(OP, "min_prefix_pos", min_prefix_pos)?;
    let sparse_len_c = count(OP, "sparse_len", args.sparse_len)?;
    let window_c = count(OP, "window", args.window)?;

    if prefix.use_q8 {
        const Q8_OP: &str = "mantleCudaSigmaBlockAttnExtQ8";
        // SAFETY: all input/output buffers, Q8 caches, and optional pointers were validated above.
        check(
            unsafe {
                mantleCudaSigmaBlockAttnExtQ8(
                    io.q_ptr,
                    io.kb_ptr,
                    io.vb_ptr,
                    prefix.ck_q8,
                    prefix.cv_q8,
                    prefix.k_sc,
                    prefix.v_sc,
                    io.out_ptr,
                    io.block_len_c,
                    prefix_len_c,
                    prefix_len_dev_ptr,
                    min_prefix_pos_c,
                    min_prefix_pos_dev_ptr,
                    sink_ptr,
                    sparse_ptr,
                    sparse_len_c,
                    i32::from(args.guided),
                    i32::from(args.causal_in_block),
                    i32::from(args.ring),
                    io.kv_stride_c,
                    prefix.bpr,
                    io.head_dim_c,
                    io.n_head_c,
                    io.kv_heads_c,
                    prefix.cache_len,
                    args.scale,
                    args.softcap,
                    window_c,
                    cuda.stream,
                )
            },
            Q8_OP,
        )
    } else {
        const F16_OP: &str = "mantleCudaSigmaBlockAttnExtF16";
        // SAFETY: all input/output buffers, F16 caches, and optional pointers were validated above.
        check(
            unsafe {
                mantleCudaSigmaBlockAttnExtF16(
                    io.q_ptr,
                    io.kb_ptr,
                    io.vb_ptr,
                    prefix.ck_f16,
                    prefix.cv_f16,
                    io.out_ptr,
                    io.block_len_c,
                    prefix_len_c,
                    prefix_len_dev_ptr,
                    min_prefix_pos_c,
                    min_prefix_pos_dev_ptr,
                    sink_ptr,
                    sparse_ptr,
                    sparse_len_c,
                    i32::from(args.guided),
                    i32::from(args.causal_in_block),
                    i32::from(args.ring),
                    io.kv_stride_c,
                    io.head_dim_c,
                    io.n_head_c,
                    io.kv_heads_c,
                    prefix.cache_len,
                    args.scale,
                    args.softcap,
                    window_c,
                    cuda.stream,
                )
            },
            F16_OP,
        )
    }
}

/// Applies the Llama 4 position-dependent query scale
/// `1 + beta * ln(1 + floor(pos / original_max))` to `n_rows` query rows,
/// where row `r` sits at `start_pos + (r % period)`.
#[allow(clippy::too_many_arguments)]
pub fn scale_rows_llama4(
    cuda: &Cuda,
    q: &mut DeviceBuffer,
    n_rows: usize,
    period: usize,
    q_dim: usize,
    start_pos: usize,
    beta: f64,
    original_max: i64,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaScaleRowsLlama4F32";
    require_f32(OP, q, n_rows * q_dim, "q")?;
    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let period_c = dim(OP, "period", period)?;
    let q_dim_c = dim(OP, "q_dim", q_dim)?;
    let start_pos_c = count(OP, "start_pos", start_pos)?;
    let q_ptr = q.f32_ptr(OP)?;
    // SAFETY: `q` holds at least `n_rows * q_dim` f32 elements and stream is live.
    check(
        unsafe {
            ffi::mantleCudaScaleRowsLlama4F32(
                q_ptr,
                n_rows_c,
                period_c,
                q_dim_c,
                start_pos_c,
                std::ptr::null(),
                beta,
                original_max,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Single-row Llama 4 query scale reading `pos` from `step_meta[1]` on the
/// device so captured decode graphs stay position-independent.
pub fn scale_row_llama4_dev(
    cuda: &Cuda,
    q: &mut DeviceBuffer,
    q_dim: usize,
    step_meta: &DeviceBuffer,
    beta: f64,
    original_max: i64,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaScaleRowsLlama4F32";
    require_f32(OP, q, q_dim, "q")?;
    let q_dim_c = dim(OP, "q_dim", q_dim)?;
    let pos_ptr = step_meta.i32_const_at(OP, 1)?;
    let q_ptr = q.f32_ptr(OP)?;
    // SAFETY: `q` holds `q_dim` floats, `step_meta[1]` holds the device pos, and stream is live.
    check(
        unsafe {
            ffi::mantleCudaScaleRowsLlama4F32(
                q_ptr,
                1,
                1,
                q_dim_c,
                0,
                pos_ptr,
                beta,
                original_max,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Batched Llama 4 query scale reading `start_pos` from `step_meta[1]` on device
/// so captured block graphs stay position-independent.
#[allow(clippy::too_many_arguments)]
pub fn scale_rows_llama4_dev(
    cuda: &Cuda,
    q: &mut DeviceBuffer,
    n_rows: usize,
    period: usize,
    q_dim: usize,
    step_meta: &DeviceBuffer,
    beta: f64,
    original_max: i64,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaScaleRowsLlama4F32";
    require_f32(OP, q, n_rows * q_dim, "q")?;
    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let period_c = dim(OP, "period", period)?;
    let q_dim_c = dim(OP, "q_dim", q_dim)?;
    let pos_ptr = step_meta.i32_const_at(OP, 1)?;
    let q_ptr = q.f32_ptr(OP)?;
    // SAFETY: `q` holds `n_rows * q_dim` floats, `step_meta[1]` holds the device pos, and stream is live.
    check(
        unsafe {
            ffi::mantleCudaScaleRowsLlama4F32(
                q_ptr,
                n_rows_c,
                period_c,
                q_dim_c,
                0,
                pos_ptr,
                beta,
                original_max,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Adds the Sigma output prior `(coef * dot_f64(z[r % z_rows], E[v])) as f32`
/// to `logits` in place. When `guided` is true, `logits` holds `2 * z_rows`
/// rows and the same prior delta is applied to both branches.
#[allow(clippy::too_many_arguments)]
pub fn sigma_add_prior(
    cuda: &Cuda,
    logits: &mut DeviceBuffer,
    z: &DeviceBuffer,
    e: &DeviceBuffer,
    z_rows: usize,
    guided: bool,
    vocab: usize,
    vocab_stride: usize,
    embed_dim: usize,
    coef: f64,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSigmaAddPriorF32";
    if vocab_stride < vocab {
        return Err(CudaError::invalid(
            OP,
            format!("vocab_stride {vocab_stride} < vocab {vocab}"),
        ));
    }
    let total_rows = if guided { z_rows * 2 } else { z_rows };
    require_f32(OP, logits, total_rows * vocab_stride, "logits")?;
    require_dtype(OP, z, DType::F64, z_rows * embed_dim, "z")?;
    require_f32(OP, e, vocab * embed_dim, "e")?;

    let z_rows_c = dim(OP, "z_rows", z_rows)?;
    let vocab_c = dim(OP, "vocab", vocab)?;
    let stride_c = dim(OP, "vocab_stride", vocab_stride)?;
    let ed_c = dim(OP, "embed_dim", embed_dim)?;
    let logits_ptr = logits.f32_ptr(OP)?;
    let z_ptr = z.f64_const(OP)?;
    let e_ptr = e.f32_const(OP)?;
    // SAFETY: buffers and dimensions validated above; stream is live.
    check(
        unsafe {
            ffi::mantleCudaSigmaAddPriorF32(
                logits_ptr,
                z_ptr,
                e_ptr,
                z_rows_c,
                i32::from(guided),
                vocab_c,
                stride_c,
                ed_c,
                coef,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Computes `out[r, :] = softmax(logits[r, ..vocab]) @ E` in f64 on the device,
/// avoiding downloading `[n_rows, vocab]` logits over PCIe.
#[allow(clippy::too_many_arguments)]
pub fn sigma_softmax_e(
    cuda: &Cuda,
    logits: &DeviceBuffer,
    e: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n_rows: usize,
    vocab: usize,
    vocab_stride: usize,
    embed_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSigmaSoftmaxEF64";
    if vocab_stride < vocab {
        return Err(CudaError::invalid(
            OP,
            format!("vocab_stride {vocab_stride} < vocab {vocab}"),
        ));
    }
    require_f32(OP, logits, n_rows * vocab_stride, "logits")?;
    require_f32(OP, e, vocab * embed_dim, "e")?;
    require_dtype(OP, out, DType::F64, n_rows * embed_dim, "out")?;

    let n_rows_c = dim(OP, "n_rows", n_rows)?;
    let vocab_c = dim(OP, "vocab", vocab)?;
    let stride_c = dim(OP, "vocab_stride", vocab_stride)?;
    let ed_c = dim(OP, "embed_dim", embed_dim)?;
    let logits_ptr = logits.f32_const(OP)?;
    let e_ptr = e.f32_const(OP)?;
    let out_ptr = out.f64_ptr(OP)?;
    // SAFETY: buffers and dimensions validated above; stream is live.
    check(
        unsafe {
            ffi::mantleCudaSigmaSoftmaxEF64(
                logits_ptr,
                e_ptr,
                out_ptr,
                n_rows_c,
                vocab_c,
                stride_c,
                ed_c,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{store_kv_f16_rows, store_kv_q8_rows};

    fn pseudo_vec_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((state >> 33) as f32) / 2_147_483_648.0 - 0.5) * 1.6
            })
            .collect()
    }

    fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    fn decode_f16_cache(
        cuda: &Cuda,
        k_dev: &DeviceBuffer,
        v_dev: &DeviceBuffer,
        len: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut ku = vec![0u16; len];
        let mut vu = vec![0u16; len];
        k_dev.download_u16(cuda, &mut ku).expect("dl k_f16");
        v_dev.download_u16(cuda, &mut vu).expect("dl v_f16");
        let kf = ku
            .into_iter()
            .map(|b| f64::from(mcf::fp16_to_f32(b)))
            .collect();
        let vf = vu
            .into_iter()
            .map(|b| f64::from(mcf::fp16_to_f32(b)))
            .collect();
        (kf, vf)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_q8_cache(
        cuda: &Cuda,
        k_dev: &DeviceBuffer,
        v_dev: &DeviceBuffer,
        ks_dev: &DeviceBuffer,
        vs_dev: &DeviceBuffer,
        cache_len: usize,
        kv_stride: usize,
        blocks_per_row: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut ki = vec![0i8; cache_len * kv_stride];
        let mut vi = vec![0i8; cache_len * kv_stride];
        let mut ks = vec![0.0f32; cache_len * blocks_per_row];
        let mut vs = vec![0.0f32; cache_len * blocks_per_row];
        k_dev.download_i8(cuda, &mut ki).expect("dl k_q8");
        v_dev.download_i8(cuda, &mut vi).expect("dl v_q8");
        ks_dev.download(cuda, &mut ks).expect("dl k_scales");
        vs_dev.download(cuda, &mut vs).expect("dl v_scales");
        let mut kf = vec![0.0f64; cache_len * kv_stride];
        let mut vf = vec![0.0f64; cache_len * kv_stride];
        for row in 0..cache_len {
            for elem in 0..kv_stride {
                let idx = row * kv_stride + elem;
                let s_idx = row * blocks_per_row + (elem >> 5);
                kf[idx] = f64::from(ki[idx]) * f64::from(ks[s_idx]);
                vf[idx] = f64::from(vi[idx]) * f64::from(vs[s_idx]);
            }
        }
        (kf, vf)
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_sigma_block_attn_ext_f64(
        q: &[f32],
        k_blk: &[f32],
        v_blk: &[f32],
        k_cache: &[f64],
        v_cache: &[f64],
        block_len: usize,
        prefix_len: usize,
        cache_len: usize,
        kv_stride: usize,
        head_dim: usize,
        n_head: usize,
        kv_heads: usize,
        guided: bool,
        causal_in_block: bool,
        ring: bool,
        window: usize,
        scale: f32,
        softcap: f32,
        sink_logits: Option<&[f32]>,
        sparse_indices: Option<&[i32]>,
    ) -> Vec<f32> {
        cpu_sigma_block_attn_ext_f64_clamped(
            q,
            k_blk,
            v_blk,
            k_cache,
            v_cache,
            block_len,
            prefix_len,
            0,
            cache_len,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            guided,
            causal_in_block,
            ring,
            window,
            scale,
            softcap,
            sink_logits,
            sparse_indices,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_sigma_block_attn_ext_f64_clamped(
        q: &[f32],
        k_blk: &[f32],
        v_blk: &[f32],
        k_cache: &[f64],
        v_cache: &[f64],
        block_len: usize,
        prefix_len: usize,
        min_prefix_pos: usize,
        cache_len: usize,
        kv_stride: usize,
        head_dim: usize,
        n_head: usize,
        kv_heads: usize,
        guided: bool,
        causal_in_block: bool,
        ring: bool,
        window: usize,
        scale: f32,
        softcap: f32,
        sink_logits: Option<&[f32]>,
        sparse_indices: Option<&[i32]>,
    ) -> Vec<f32> {
        let total_rows = if guided { block_len * 2 } else { block_len };
        let group = n_head / kv_heads;
        let mut out = vec![0.0f32; total_rows * n_head * head_dim];

        let use_sparse = sparse_indices.is_some_and(|indices| prefix_len > indices.len());
        let eff_window = if ring {
            if window > 0 && window < cache_len {
                window
            } else {
                cache_len
            }
        } else {
            window
        };
        let prefix_positions: Vec<usize> = if prefix_len == 0 {
            Vec::new()
        } else if use_sparse {
            sparse_indices
                .expect("checked above")
                .iter()
                .copied()
                .filter(|&p| p >= 0 && (ring || (p as usize) < cache_len))
                .map(|p| p as usize)
                .collect()
        } else {
            let ctx_start = if eff_window > 0 && prefix_len > eff_window {
                prefix_len - eff_window
            } else {
                0
            }
            .max(min_prefix_pos);
            (ctx_start..prefix_len)
                .filter(|&p| ring || p < cache_len)
                .collect()
        };

        for row in 0..total_rows {
            let branch = usize::from(guided && row >= block_len);
            let row_in_branch = row - branch * block_len;
            let blk_start = branch * block_len;
            let use_prefix = branch == 0 && !prefix_positions.is_empty();
            let blk_limit = if causal_in_block {
                row_in_branch + 1
            } else {
                block_len
            };
            let min_k = if causal_in_block && eff_window > 0 {
                (prefix_len + row_in_branch + 1).saturating_sub(eff_window)
            } else {
                0
            };

            for h in 0..n_head {
                let kv_off = (h / group) * head_dim;
                let q_slice = &q[(row * n_head + h) * head_dim..(row * n_head + h + 1) * head_dim];
                let mut scores = Vec::<f64>::new();
                let mut vals = Vec::<Vec<f64>>::new();

                let score_vec = |k_vec: &[f64]| -> f64 {
                    let dot: f64 = q_slice
                        .iter()
                        .zip(k_vec)
                        .map(|(&qv, &kv)| f64::from(qv) * kv)
                        .sum();
                    let s = dot * f64::from(scale);
                    if softcap > 0.0 {
                        let sc = f64::from(softcap);
                        sc * (s / sc).tanh()
                    } else {
                        s
                    }
                };

                if use_prefix {
                    for &pos in &prefix_positions {
                        if !use_sparse && pos < min_k {
                            continue;
                        }
                        let slot = if ring { pos % cache_len } else { pos };
                        let base = slot * kv_stride + kv_off;
                        scores.push(score_vec(&k_cache[base..base + head_dim]));
                        vals.push(v_cache[base..base + head_dim].to_vec());
                    }
                }
                for j in 0..blk_limit {
                    if causal_in_block && eff_window > 0 && prefix_len + j < min_k {
                        continue;
                    }
                    let base = (blk_start + j) * kv_stride + kv_off;
                    let ks: Vec<f64> = k_blk[base..base + head_dim]
                        .iter()
                        .copied()
                        .map(f64::from)
                        .collect();
                    let vs: Vec<f64> = v_blk[base..base + head_dim]
                        .iter()
                        .copied()
                        .map(f64::from)
                        .collect();
                    scores.push(score_vec(&ks));
                    vals.push(vs);
                }

                let mut max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if let Some(sinks) = sink_logits {
                    max_s = max_s.max(f64::from(sinks[h]));
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; head_dim];
                for (s, v) in scores.iter().zip(&vals) {
                    let w = (s - max_s).exp();
                    denom += w;
                    for d in 0..head_dim {
                        acc[d] += w * v[d];
                    }
                }
                if let Some(sinks) = sink_logits {
                    denom += (f64::from(sinks[h]) - max_s).exp();
                }
                let out_slice =
                    &mut out[(row * n_head + h) * head_dim..(row * n_head + h + 1) * head_dim];
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for d in 0..head_dim {
                    out_slice[d] = (acc[d] * inv) as f32;
                }
            }
        }
        out
    }

    struct TestCaches {
        cache_len: usize,
        blocks_per_row: usize,
        k_f16_dev: DeviceBuffer,
        v_f16_dev: DeviceBuffer,
        k_q8_dev: DeviceBuffer,
        v_q8_dev: DeviceBuffer,
        ks_q8_dev: DeviceBuffer,
        vs_q8_dev: DeviceBuffer,
        k_f16_cpu: Vec<f64>,
        v_f16_cpu: Vec<f64>,
        k_q8_cpu: Vec<f64>,
        v_q8_cpu: Vec<f64>,
    }

    fn build_test_caches(
        cuda: &Cuda,
        total_rows: usize,
        cache_len: usize,
        kv_stride: usize,
    ) -> TestCaches {
        let blocks_per_row = kv_stride / 32;
        let k_src = pseudo_vec_f32(total_rows * kv_stride, 11);
        let v_src = pseudo_vec_f32(total_rows * kv_stride, 29);
        let k_src_dev = cuda.alloc_from(&k_src).expect("k_src");
        let v_src_dev = cuda.alloc_from(&v_src).expect("v_src");

        let mut k_f16_dev = cuda.alloc_f16(cache_len * kv_stride).expect("k_f16");
        let mut v_f16_dev = cuda.alloc_f16(cache_len * kv_stride).expect("v_f16");
        let mut k_q8_dev = cuda.alloc_i8(cache_len * kv_stride).expect("k_q8");
        let mut v_q8_dev = cuda.alloc_i8(cache_len * kv_stride).expect("v_q8");
        let mut ks_q8_dev = cuda.alloc_f32(cache_len * blocks_per_row).expect("ks");
        let mut vs_q8_dev = cuda.alloc_f32(cache_len * blocks_per_row).expect("vs");

        let mut row0 = 0usize;
        while row0 < total_rows {
            let chunk_end = (row0 + cache_len).min(total_rows);
            store_kv_f16_rows(
                cuda,
                &mut k_f16_dev,
                &mut v_f16_dev,
                &k_src_dev,
                &v_src_dev,
                row0,
                row0,
                chunk_end,
                kv_stride,
                cache_len,
            )
            .expect("store_kv_f16_rows");
            store_kv_q8_rows(
                cuda,
                &mut k_q8_dev,
                &mut ks_q8_dev,
                &mut v_q8_dev,
                &mut vs_q8_dev,
                &k_src_dev,
                &v_src_dev,
                row0,
                row0,
                chunk_end,
                kv_stride,
                blocks_per_row,
                cache_len,
            )
            .expect("store_kv_q8_rows");
            row0 = chunk_end;
        }

        let (k_f16_cpu, v_f16_cpu) =
            decode_f16_cache(cuda, &k_f16_dev, &v_f16_dev, cache_len * kv_stride);
        let (k_q8_cpu, v_q8_cpu) = decode_q8_cache(
            cuda,
            &k_q8_dev,
            &v_q8_dev,
            &ks_q8_dev,
            &vs_q8_dev,
            cache_len,
            kv_stride,
            blocks_per_row,
        );

        TestCaches {
            cache_len,
            blocks_per_row,
            k_f16_dev,
            v_f16_dev,
            k_q8_dev,
            v_q8_dev,
            ks_q8_dev,
            vs_q8_dev,
            k_f16_cpu,
            v_f16_cpu,
            k_q8_cpu,
            v_q8_cpu,
        }
    }

    impl TestCaches {
        fn view(&self, use_q8: bool) -> (SigmaPrefixKv<'_>, &[f64], &[f64]) {
            if use_q8 {
                (
                    SigmaPrefixKv::Q8 {
                        k: &self.k_q8_dev,
                        v: &self.v_q8_dev,
                        k_scales: &self.ks_q8_dev,
                        v_scales: &self.vs_q8_dev,
                        blocks_per_row: self.blocks_per_row,
                        cache_len: self.cache_len,
                    },
                    &self.k_q8_cpu,
                    &self.v_q8_cpu,
                )
            } else {
                (
                    SigmaPrefixKv::F16 {
                        k: &self.k_f16_dev,
                        v: &self.v_f16_dev,
                        cache_len: self.cache_len,
                    },
                    &self.k_f16_cpu,
                    &self.v_f16_cpu,
                )
            }
        }
    }

    #[test]
    fn sigma_block_attn_ext_causal_and_sink() {
        let _guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };

        let n_head = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_stride = kv_heads * head_dim;
        let cache_len = 8usize;
        let prefix_len = 6usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let caches = build_test_caches(&cuda, prefix_len, cache_len, kv_stride);

        let sinks_host = [-2.5f32, 0.0, 1.25, 3.5];
        let sinks_dev = cuda.alloc_from(&sinks_host).expect("sinks");

        for block_len in [7usize, 10] {
            let q = pseudo_vec_f32(block_len * n_head * head_dim, 101 + block_len as u64);
            let kb = pseudo_vec_f32(block_len * kv_stride, 202 + block_len as u64);
            let vb = pseudo_vec_f32(block_len * kv_stride, 303 + block_len as u64);
            let q_dev = cuda.alloc_from(&q).expect("q");
            let kb_dev = cuda.alloc_from(&kb).expect("kb");
            let vb_dev = cuda.alloc_from(&vb).expect("vb");
            let mut out_dev = cuda.alloc_f32(q.len()).expect("out");
            let mut out_non_causal = cuda.alloc_f32(q.len()).expect("out_nc");
            let mut out_no_sink = cuda.alloc_f32(q.len()).expect("out_ns");

            for use_q8 in [false, true] {
                for use_sink in [false, true] {
                    let (prefix, kc, vc) = caches.view(use_q8);
                    let sink_ref = use_sink.then_some(sinks_host.as_slice());
                    let cpu_ref = cpu_sigma_block_attn_ext_f64(
                        &q, &kb, &vb, kc, vc, block_len, prefix_len, cache_len, kv_stride,
                        head_dim, n_head, kv_heads, false, true, false, 0, scale, 0.0, sink_ref,
                        None,
                    );

                    sigma_block_attention_ext(
                        &cuda,
                        SigmaBlockAttnExtArgs {
                            q: &q_dev,
                            k_blk: &kb_dev,
                            v_blk: &vb_dev,
                            prefix,
                            out: &mut out_dev,
                            block_len,
                            prefix_len,
                            prefix_len_dev: None,
                            sink_logits: use_sink.then_some(&sinks_dev),
                            sparse_indices: None,
                            sparse_len: 0,
                            guided: false,
                            causal_in_block: true,
                            ring: false,
                            kv_stride,
                            head_dim,
                            n_head,
                            kv_heads,
                            scale,
                            softcap: 0.0,
                            window: 0,
                        },
                    )
                    .expect("sigma_block_attention_ext");

                    let mut got = vec![0.0f32; q.len()];
                    out_dev.download(&cuda, &mut got).expect("dl out");
                    let err = max_abs_diff(&got, &cpu_ref);
                    assert!(
                        err < 1e-5,
                        "causal/sink err={err:.2e} (block_len={block_len}, q8={use_q8}, sink={use_sink})"
                    );

                    if !use_sink {
                        let (prefix_nc, _, _) = caches.view(use_q8);
                        sigma_block_attention_ext(
                            &cuda,
                            SigmaBlockAttnExtArgs {
                                q: &q_dev,
                                k_blk: &kb_dev,
                                v_blk: &vb_dev,
                                prefix: prefix_nc,
                                out: &mut out_non_causal,
                                block_len,
                                prefix_len,
                                prefix_len_dev: None,
                                sink_logits: None,
                                sparse_indices: None,
                                sparse_len: 0,
                                guided: false,
                                causal_in_block: false,
                                ring: false,
                                kv_stride,
                                head_dim,
                                n_head,
                                kv_heads,
                                scale,
                                softcap: 0.0,
                                window: 0,
                            },
                        )
                        .expect("non-causal");
                        let mut got_nc = vec![0.0f32; q.len()];
                        out_non_causal.download(&cuda, &mut got_nc).expect("dl nc");
                        let row0_diff =
                            max_abs_diff(&got[..n_head * head_dim], &got_nc[..n_head * head_dim]);
                        assert!(
                            row0_diff > 1e-3,
                            "causal row 0 matched non-causal: {row0_diff}"
                        );
                        let last = (block_len - 1) * n_head * head_dim;
                        let last_diff = max_abs_diff(&got[last..], &got_nc[last..]);
                        assert!(last_diff < 1e-6, "causal last row differed: {last_diff}");
                    } else {
                        let (prefix_ns, _, _) = caches.view(use_q8);
                        sigma_block_attention_ext(
                            &cuda,
                            SigmaBlockAttnExtArgs {
                                q: &q_dev,
                                k_blk: &kb_dev,
                                v_blk: &vb_dev,
                                prefix: prefix_ns,
                                out: &mut out_no_sink,
                                block_len,
                                prefix_len,
                                prefix_len_dev: None,
                                sink_logits: None,
                                sparse_indices: None,
                                sparse_len: 0,
                                guided: false,
                                causal_in_block: true,
                                ring: false,
                                kv_stride,
                                head_dim,
                                n_head,
                                kv_heads,
                                scale,
                                softcap: 0.0,
                                window: 0,
                            },
                        )
                        .expect("no-sink");
                        let mut got_ns = vec![0.0f32; q.len()];
                        out_no_sink.download(&cuda, &mut got_ns).expect("dl ns");
                        let sink_diff = max_abs_diff(&got, &got_ns);
                        assert!(sink_diff > 1e-2, "sink had negligible effect: {sink_diff}");
                    }
                }
            }
        }
    }

    #[test]
    fn sigma_block_attn_ext_prefix_len_dev_ring_and_window() {
        let _guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };

        let n_head = 4usize;
        let kv_heads = 2usize;
        let head_dim = 128usize;
        let kv_stride = kv_heads * head_dim;
        let cache_len = 8usize;
        let total_rows = 12usize;
        let block_len = 6usize;
        let window = 5usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let caches = build_test_caches(&cuda, total_rows, cache_len, kv_stride);

        let q = pseudo_vec_f32(block_len * n_head * head_dim, 401);
        let kb = pseudo_vec_f32(block_len * kv_stride, 402);
        let vb = pseudo_vec_f32(block_len * kv_stride, 403);
        let q_dev = cuda.alloc_from(&q).expect("q");
        let kb_dev = cuda.alloc_from(&kb).expect("kb");
        let vb_dev = cuda.alloc_from(&vb).expect("vb");
        let prefix_len_dev = cuda.alloc_i32(1).expect("prefix_len_dev");
        let mut out_dev = cuda.alloc_f32(q.len()).expect("out_dev");
        let mut out_host = cuda.alloc_f32(q.len()).expect("out_host");

        for use_q8 in [false, true] {
            for p_len in [0usize, 3, 8, 11] {
                prefix_len_dev
                    .upload_i32(&cuda, &[p_len as i32])
                    .expect("upload prefix_len");
                let (prefix_d, kc, vc) = caches.view(use_q8);
                let cpu_ref = cpu_sigma_block_attn_ext_f64(
                    &q, &kb, &vb, kc, vc, block_len, p_len, cache_len, kv_stride, head_dim, n_head,
                    kv_heads, false, true, true, window, scale, 0.0, None, None,
                );

                sigma_block_attention_ext(
                    &cuda,
                    SigmaBlockAttnExtArgs {
                        q: &q_dev,
                        k_blk: &kb_dev,
                        v_blk: &vb_dev,
                        prefix: prefix_d,
                        out: &mut out_dev,
                        block_len,
                        prefix_len: 0,
                        prefix_len_dev: Some(&prefix_len_dev),
                        sink_logits: None,
                        sparse_indices: None,
                        sparse_len: 0,
                        guided: false,
                        causal_in_block: true,
                        ring: true,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap: 0.0,
                        window,
                    },
                )
                .expect("ext dev");

                let (prefix_h, _, _) = caches.view(use_q8);
                sigma_block_attention_ext(
                    &cuda,
                    SigmaBlockAttnExtArgs {
                        q: &q_dev,
                        k_blk: &kb_dev,
                        v_blk: &vb_dev,
                        prefix: prefix_h,
                        out: &mut out_host,
                        block_len,
                        prefix_len: p_len,
                        prefix_len_dev: None,
                        sink_logits: None,
                        sparse_indices: None,
                        sparse_len: 0,
                        guided: false,
                        causal_in_block: true,
                        ring: true,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap: 0.0,
                        window,
                    },
                )
                .expect("ext host");

                let mut got_dev = vec![0.0f32; q.len()];
                let mut got_host = vec![0.0f32; q.len()];
                out_dev.download(&cuda, &mut got_dev).expect("dl dev");
                out_host.download(&cuda, &mut got_host).expect("dl host");
                let dev_bits: Vec<u32> = got_dev.iter().copied().map(f32::to_bits).collect();
                let host_bits: Vec<u32> = got_host.iter().copied().map(f32::to_bits).collect();
                assert_eq!(
                    dev_bits, host_bits,
                    "prefix_len_dev mismatch vs host at p_len={p_len}, q8={use_q8}"
                );
                let err = max_abs_diff(&got_dev, &cpu_ref);
                assert!(
                    err < 1e-5,
                    "ring/window err={err:.2e} at p_len={p_len}, q8={use_q8}"
                );
            }
        }

        // Verify per-row SWA boundary past cache_len (p_len = 11, window = 5):
        // prefix slot for (p_len - window = 6) sits in cache_len=8 but has
        // abs_q - kp = 11 - 6 = 5 >= window, so changing it must not alter any row.
        let p_len = 11usize;
        let row_stride = n_head * head_dim;
        let mut k_copy = vec![0u16; cache_len * kv_stride];
        let mut v_copy = vec![0u16; cache_len * kv_stride];
        caches
            .k_f16_dev
            .download_u16(&cuda, &mut k_copy)
            .expect("dl k_f16");
        caches
            .v_f16_dev
            .download_u16(&cuda, &mut v_copy)
            .expect("dl v_f16");
        let mut alt_k_f16 = cuda.alloc_f16(k_copy.len()).expect("alloc alt k_f16");
        let mut alt_v_f16 = cuda.alloc_f16(v_copy.len()).expect("alloc alt v_f16");
        alt_k_f16.upload_u16(&cuda, &k_copy).expect("ul alt k_f16");
        alt_v_f16.upload_u16(&cuda, &v_copy).expect("ul alt v_f16");
        let zero_row = vec![0.0f32; kv_stride];
        let zero_k = cuda.alloc_from(&zero_row).expect("zero_k");
        let huge_v: Vec<f32> = vec![100.0f32; kv_stride];
        let huge_v_dev = cuda.alloc_from(&huge_v).expect("huge_v");
        store_kv_f16_rows(
            &cuda,
            &mut alt_k_f16,
            &mut alt_v_f16,
            &zero_k,
            &huge_v_dev,
            p_len - window,
            0,
            1,
            kv_stride,
            cache_len,
        )
        .expect("overwrite boundary-minus-one");
        let mut out_base = cuda.alloc_f32(q.len()).expect("out_base");
        let mut out_alt = cuda.alloc_f32(q.len()).expect("out_alt");
        let (prefix_base, _, _) = caches.view(false);
        sigma_block_attention_ext(
            &cuda,
            SigmaBlockAttnExtArgs {
                q: &q_dev,
                k_blk: &kb_dev,
                v_blk: &vb_dev,
                prefix: prefix_base,
                out: &mut out_base,
                block_len,
                prefix_len: p_len,
                prefix_len_dev: None,
                sink_logits: None,
                sparse_indices: None,
                sparse_len: 0,
                guided: false,
                causal_in_block: true,
                ring: true,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                scale,
                softcap: 0.0,
                window,
            },
        )
        .expect("base");
        sigma_block_attention_ext(
            &cuda,
            SigmaBlockAttnExtArgs {
                q: &q_dev,
                k_blk: &kb_dev,
                v_blk: &vb_dev,
                prefix: SigmaPrefixKv::F16 {
                    k: &alt_k_f16,
                    v: &alt_v_f16,
                    cache_len,
                },
                out: &mut out_alt,
                block_len,
                prefix_len: p_len,
                prefix_len_dev: None,
                sink_logits: None,
                sparse_indices: None,
                sparse_len: 0,
                guided: false,
                causal_in_block: true,
                ring: true,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                scale,
                softcap: 0.0,
                window,
            },
        )
        .expect("alt");
        let mut got_base = vec![0.0f32; q.len()];
        let mut got_alt = vec![0.0f32; q.len()];
        out_base.download(&cuda, &mut got_base).expect("dl base");
        out_alt.download(&cuda, &mut got_alt).expect("dl alt");
        assert_eq!(
            max_abs_diff(&got_base, &got_alt),
            0.0,
            "row 0 attended to p_len - window"
        );
        // Perturb p_len - window + 1 (= 7): must change row 0 only, leaving rows 1.. untouched.
        store_kv_f16_rows(
            &cuda,
            &mut alt_k_f16,
            &mut alt_v_f16,
            &zero_k,
            &huge_v_dev,
            p_len - window + 1,
            0,
            1,
            kv_stride,
            cache_len,
        )
        .expect("overwrite inside row 0 window");
        sigma_block_attention_ext(
            &cuda,
            SigmaBlockAttnExtArgs {
                q: &q_dev,
                k_blk: &kb_dev,
                v_blk: &vb_dev,
                prefix: SigmaPrefixKv::F16 {
                    k: &alt_k_f16,
                    v: &alt_v_f16,
                    cache_len,
                },
                out: &mut out_alt,
                block_len,
                prefix_len: p_len,
                prefix_len_dev: None,
                sink_logits: None,
                sparse_indices: None,
                sparse_len: 0,
                guided: false,
                causal_in_block: true,
                ring: true,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                scale,
                softcap: 0.0,
                window,
            },
        )
        .expect("alt2");
        out_alt.download(&cuda, &mut got_alt).expect("dl alt2");
        assert!(
            max_abs_diff(&got_base[..row_stride], &got_alt[..row_stride]) > 1.0,
            "row 0 failed to attend to p_len - window + 1"
        );
        assert_eq!(
            max_abs_diff(&got_base[row_stride..], &got_alt[row_stride..]),
            0.0,
            "rows >= 1 attended past their per-row window"
        );
    }

    #[test]
    fn sigma_block_attn_ext_sparse_prefix() {
        let _guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };

        let n_head = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_stride = kv_heads * head_dim;
        let cache_len = 12usize;
        let block_len = 7usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let caches = build_test_caches(&cuda, cache_len, cache_len, kv_stride);

        let sparse_host = [0i32, 7, -1, 3, 9, -1];
        let sparse_len = sparse_host.len();
        let sparse_dev = cuda.alloc_i32(sparse_len).expect("sparse_dev");
        sparse_dev
            .upload_i32(&cuda, &sparse_host)
            .expect("upload sparse");
        let prefix_len_dev = cuda.alloc_i32(1).expect("prefix_len_dev");

        let sinks_host = [0.5f32, -1.0, 2.0, 0.0];
        let sinks_dev = cuda.alloc_from(&sinks_host).expect("sinks");

        let q = pseudo_vec_f32(block_len * n_head * head_dim, 501);
        let kb = pseudo_vec_f32(block_len * kv_stride, 502);
        let vb = pseudo_vec_f32(block_len * kv_stride, 503);
        let q_dev = cuda.alloc_from(&q).expect("q");
        let kb_dev = cuda.alloc_from(&kb).expect("kb");
        let vb_dev = cuda.alloc_from(&vb).expect("vb");
        let mut out_dev = cuda.alloc_f32(q.len()).expect("out");

        for use_q8 in [false, true] {
            for p_len in [4usize, 6, 11] {
                prefix_len_dev
                    .upload_i32(&cuda, &[p_len as i32])
                    .expect("upload p_len");
                let (prefix, kc, vc) = caches.view(use_q8);
                let cpu_ref = cpu_sigma_block_attn_ext_f64(
                    &q,
                    &kb,
                    &vb,
                    kc,
                    vc,
                    block_len,
                    p_len,
                    cache_len,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    false,
                    true,
                    false,
                    0,
                    scale,
                    15.0,
                    Some(&sinks_host),
                    Some(&sparse_host),
                );

                sigma_block_attention_ext(
                    &cuda,
                    SigmaBlockAttnExtArgs {
                        q: &q_dev,
                        k_blk: &kb_dev,
                        v_blk: &vb_dev,
                        prefix,
                        out: &mut out_dev,
                        block_len,
                        prefix_len: 0,
                        prefix_len_dev: Some(&prefix_len_dev),
                        sink_logits: Some(&sinks_dev),
                        sparse_indices: Some(&sparse_dev),
                        sparse_len,
                        guided: false,
                        causal_in_block: true,
                        ring: false,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap: 15.0,
                        window: 0,
                    },
                )
                .expect("sparse ext");

                let mut got = vec![0.0f32; q.len()];
                out_dev.download(&cuda, &mut got).expect("dl out");
                let err = max_abs_diff(&got, &cpu_ref);
                assert!(
                    err < 1e-5,
                    "sparse err={err:.2e} at p_len={p_len}, q8={use_q8}"
                );
            }
        }
    }

    #[test]
    fn sigma_block_attn_ext_validation_and_compat() {
        let _guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };

        let n_head = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_stride = kv_heads * head_dim;
        let cache_len = 4usize;
        let block_len = 4usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let caches = build_test_caches(&cuda, cache_len, cache_len, kv_stride);

        let q = pseudo_vec_f32(2 * block_len * n_head * head_dim, 601);
        let kb = pseudo_vec_f32(2 * block_len * kv_stride, 602);
        let vb = pseudo_vec_f32(2 * block_len * kv_stride, 603);
        let q_dev = cuda.alloc_from(&q).expect("q");
        let kb_dev = cuda.alloc_from(&kb).expect("kb");
        let vb_dev = cuda.alloc_from(&vb).expect("vb");
        let mut out_dev = cuda.alloc_f32(q.len()).expect("out");

        // Existing `sigma_block_attention` guided parity check.
        let (prefix_compat, kc, vc) = caches.view(true);
        let cpu_guided = cpu_sigma_block_attn_ext_f64(
            &q, &kb, &vb, kc, vc, block_len, cache_len, cache_len, kv_stride, head_dim, n_head,
            kv_heads, true, false, true, 0, scale, 0.0, None, None,
        );
        sigma_block_attention(
            &cuda,
            SigmaBlockAttnArgs {
                q: &q_dev,
                k_blk: &kb_dev,
                v_blk: &vb_dev,
                prefix: prefix_compat,
                out: &mut out_dev,
                block_len,
                prefix_len: cache_len,
                guided: true,
                kv_stride,
                head_dim,
                n_head,
                kv_heads,
                scale,
                softcap: 0.0,
                window: 0,
            },
        )
        .expect("compat guided");
        let mut got = vec![0.0f32; q.len()];
        out_dev.download(&cuda, &mut got).expect("dl compat");
        assert!(max_abs_diff(&got, &cpu_guided) < 1e-5);

        // Invalid: `prefix_len_dev` requires a prefix cache.
        let pdev = cuda.alloc_i32(1).expect("pdev");
        let mut out_short = cuda
            .alloc_f32(block_len * n_head * head_dim)
            .expect("out_s");
        let q_short = cuda
            .alloc_from(&q[..block_len * n_head * head_dim])
            .expect("qs");
        let kb_short = cuda.alloc_from(&kb[..block_len * kv_stride]).expect("kbs");
        let vb_short = cuda.alloc_from(&vb[..block_len * kv_stride]).expect("vbs");
        assert!(
            sigma_block_attention_ext(
                &cuda,
                SigmaBlockAttnExtArgs {
                    q: &q_short,
                    k_blk: &kb_short,
                    v_blk: &vb_short,
                    prefix: SigmaPrefixKv::None,
                    out: &mut out_short,
                    block_len,
                    prefix_len: 0,
                    prefix_len_dev: Some(&pdev),
                    sink_logits: None,
                    sparse_indices: None,
                    sparse_len: 0,
                    guided: false,
                    causal_in_block: true,
                    ring: false,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    scale,
                    softcap: 0.0,
                    window: 0,
                },
            )
            .is_err()
        );

        // Invalid: non-ring dense `prefix_len > cache_len`.
        let (prefix_lin, _, _) = caches.view(false);
        assert!(
            sigma_block_attention_ext(
                &cuda,
                SigmaBlockAttnExtArgs {
                    q: &q_short,
                    k_blk: &kb_short,
                    v_blk: &vb_short,
                    prefix: prefix_lin,
                    out: &mut out_short,
                    block_len,
                    prefix_len: cache_len + 1,
                    prefix_len_dev: None,
                    sink_logits: None,
                    sparse_indices: None,
                    sparse_len: 0,
                    guided: false,
                    causal_in_block: false,
                    ring: false,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    scale,
                    softcap: 0.0,
                    window: 0,
                },
            )
            .is_err()
        );

        // Invalid: `sink_logits` too short.
        let bad_sinks = cuda.alloc_f32(n_head - 1).expect("bad_sinks");
        assert!(
            sigma_block_attention_ext(
                &cuda,
                SigmaBlockAttnExtArgs {
                    q: &q_short,
                    k_blk: &kb_short,
                    v_blk: &vb_short,
                    prefix: SigmaPrefixKv::None,
                    out: &mut out_short,
                    block_len,
                    prefix_len: 0,
                    prefix_len_dev: None,
                    sink_logits: Some(&bad_sinks),
                    sparse_indices: None,
                    sparse_len: 0,
                    guided: false,
                    causal_in_block: false,
                    ring: false,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    scale,
                    softcap: 0.0,
                    window: 0,
                },
            )
            .is_err()
        );
    }

    #[test]
    fn sigma_block_attention_ext_min_prefix_pos_clamps_ring_prefix() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu = mantle_testkit::gpu_lock();

        let head_dim = 64usize;
        let n_head = 4usize;
        let kv_heads = 2usize;
        let kv_stride = kv_heads * head_dim;
        let block_len = 5usize;
        let cache_len = 6usize;
        let total_rows = 10usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let caches = build_test_caches(&cuda, total_rows, cache_len, kv_stride);
        let q = pseudo_vec_f32(block_len * n_head * head_dim, 41);
        let kb = pseudo_vec_f32(block_len * kv_stride, 53);
        let vb = pseudo_vec_f32(block_len * kv_stride, 67);
        let q_dev = cuda.alloc_from(&q).expect("q");
        let kb_dev = cuda.alloc_from(&kb).expect("kb");
        let vb_dev = cuda.alloc_from(&vb).expect("vb");
        let mut out_dev = cuda.alloc_f32(q.len()).expect("out");
        let p_dev = cuda.alloc_i32(1).expect("p_dev");
        let min_dev = cuda.alloc_i32(1).expect("min_dev");

        // After committing 0..10 into a 6-slot ring, slots 0..4 hold positions
        // 6..10 while intact positions after truncating to 8 are [4..8).
        let trunc_pos = 8usize;
        let valid_start = 4usize;
        p_dev.upload_i32(&cuda, &[trunc_pos as i32]).expect("up p");
        min_dev
            .upload_i32(&cuda, &[valid_start as i32])
            .expect("up min");

        for use_q8 in [false, true] {
            let (prefix, kc, vc) = caches.view(use_q8);
            for causal in [false, true] {
                let want = cpu_sigma_block_attn_ext_f64_clamped(
                    &q,
                    &kb,
                    &vb,
                    kc,
                    vc,
                    block_len,
                    trunc_pos,
                    valid_start,
                    cache_len,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    false,
                    causal,
                    true,
                    cache_len,
                    scale,
                    0.0,
                    None,
                    None,
                );
                let (p_view, _, _) = caches.view(use_q8);
                sigma_block_attention_ext_clamped(
                    &cuda,
                    SigmaBlockAttnExtArgs {
                        q: &q_dev,
                        k_blk: &kb_dev,
                        v_blk: &vb_dev,
                        prefix: p_view,
                        out: &mut out_dev,
                        block_len,
                        prefix_len: 0,
                        prefix_len_dev: Some(&p_dev),
                        sink_logits: None,
                        sparse_indices: None,
                        sparse_len: 0,
                        guided: false,
                        causal_in_block: causal,
                        ring: true,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap: 0.0,
                        window: cache_len,
                    },
                    0,
                    Some(&min_dev),
                )
                .expect("clamped dev");
                let mut got_dev = vec![0.0f32; q.len()];
                out_dev.download(&cuda, &mut got_dev).expect("dl dev");
                assert!(
                    max_abs_diff(&got_dev, &want) < 1e-5,
                    "q8={use_q8} causal={causal} dev clamped diff={}",
                    max_abs_diff(&got_dev, &want)
                );

                // Host min_prefix_pos must match device min_prefix_pos_dev bit-for-bit.
                let (p_view2, _, _) = caches.view(use_q8);
                sigma_block_attention_ext_clamped(
                    &cuda,
                    SigmaBlockAttnExtArgs {
                        q: &q_dev,
                        k_blk: &kb_dev,
                        v_blk: &vb_dev,
                        prefix: p_view2,
                        out: &mut out_dev,
                        block_len,
                        prefix_len: trunc_pos,
                        prefix_len_dev: None,
                        sink_logits: None,
                        sparse_indices: None,
                        sparse_len: 0,
                        guided: false,
                        causal_in_block: causal,
                        ring: true,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap: 0.0,
                        window: cache_len,
                    },
                    valid_start,
                    None,
                )
                .expect("clamped host");
                let mut got_host = vec![0.0f32; q.len()];
                out_dev.download(&cuda, &mut got_host).expect("dl host");
                assert_eq!(got_dev, got_host);

                // Empty prefix when min_prefix_pos >= prefix_len must match prefix_len == 0.
                let mut out_empty = cuda.alloc_f32(q.len()).expect("out_empty");
                sigma_block_attention_ext(
                    &cuda,
                    SigmaBlockAttnExtArgs {
                        q: &q_dev,
                        k_blk: &kb_dev,
                        v_blk: &vb_dev,
                        prefix: SigmaPrefixKv::None,
                        out: &mut out_empty,
                        block_len,
                        prefix_len: 0,
                        prefix_len_dev: None,
                        sink_logits: None,
                        sparse_indices: None,
                        sparse_len: 0,
                        guided: false,
                        causal_in_block: causal,
                        ring: true,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap: 0.0,
                        window: cache_len,
                    },
                )
                .expect("no prefix");
                let (p_view3, _, _) = caches.view(use_q8);
                sigma_block_attention_ext_clamped(
                    &cuda,
                    SigmaBlockAttnExtArgs {
                        q: &q_dev,
                        k_blk: &kb_dev,
                        v_blk: &vb_dev,
                        prefix: p_view3,
                        out: &mut out_dev,
                        block_len,
                        prefix_len: trunc_pos,
                        prefix_len_dev: None,
                        sink_logits: None,
                        sparse_indices: None,
                        sparse_len: 0,
                        guided: false,
                        causal_in_block: causal,
                        ring: true,
                        kv_stride,
                        head_dim,
                        n_head,
                        kv_heads,
                        scale,
                        softcap: 0.0,
                        window: cache_len,
                    },
                    trunc_pos,
                    None,
                )
                .expect("clamped empty");
                let mut got_clamped_empty = vec![0.0f32; q.len()];
                let mut got_none = vec![0.0f32; q.len()];
                out_dev
                    .download(&cuda, &mut got_clamped_empty)
                    .expect("dl clamped empty");
                out_empty.download(&cuda, &mut got_none).expect("dl none");
                assert_eq!(got_clamped_empty, got_none);
                let _ = prefix;
            }
        }
    }
}
