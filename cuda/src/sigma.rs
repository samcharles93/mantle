//! Safe Rust wrappers for Nemotron-Labs-Sigma CUDA kernels (`kernels/sigma.cu`).

use crate::attn::{require_f16, require_f32};
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, count, dim, ffi};

/// Optional prefix KV cache view for [`sigma_block_attention`].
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

/// Non-causal bidirectional block attention over an optional F16 or Q8 prefix
/// KV cache plus ephemeral F32 block KV rows.
pub fn sigma_block_attention(cuda: &Cuda, args: SigmaBlockAttnArgs<'_>) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaSigmaBlockAttentionF32";
    let total_rows = if args.guided {
        args.block_len
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "guided row count overflows"))?
    } else {
        args.block_len
    };
    let q_elems = total_rows * args.n_head * args.head_dim;
    let kv_elems = total_rows * args.kv_stride;
    require_f32(OP, args.q, q_elems, "q")?;
    require_f32(OP, args.k_blk, kv_elems, "k_blk")?;
    require_f32(OP, args.v_blk, kv_elems, "v_blk")?;
    require_f32(OP, args.out, q_elems, "out")?;

    let (ck_f16, cv_f16, ck_q8, cv_q8, k_sc, v_sc, use_q8, bpr, cache_len) = match args.prefix {
        SigmaPrefixKv::None => {
            if args.prefix_len > 0 {
                return Err(CudaError::invalid(
                    OP,
                    "prefix_len > 0 requires a prefix KV cache",
                ));
            }
            (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0i32,
                0i32,
                0i32,
            )
        }
        SigmaPrefixKv::F16 { k, v, cache_len } => {
            if args.prefix_len > 0 {
                let cache_elems = cache_len * args.kv_stride;
                require_f16(OP, k, cache_elems, "cache_k_f16")?;
                require_f16(OP, v, cache_elems, "cache_v_f16")?;
            }
            (
                if args.prefix_len > 0 {
                    k.u16_const(OP)?
                } else {
                    std::ptr::null()
                },
                if args.prefix_len > 0 {
                    v.u16_const(OP)?
                } else {
                    std::ptr::null()
                },
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0i32,
                0i32,
                count(OP, "cache_len", cache_len)?,
            )
        }
        SigmaPrefixKv::Q8 {
            k,
            v,
            k_scales,
            v_scales,
            blocks_per_row,
            cache_len,
        } => {
            if args.prefix_len > 0 {
                let cache_elems = cache_len * args.kv_stride;
                let scale_elems = cache_len * blocks_per_row;
                require_dtype(OP, k, DType::I8, cache_elems, "cache_k_q8")?;
                require_dtype(OP, v, DType::I8, cache_elems, "cache_v_q8")?;
                require_f32(OP, k_scales, scale_elems, "cache_k_scales")?;
                require_f32(OP, v_scales, scale_elems, "cache_v_scales")?;
            }
            (
                std::ptr::null(),
                std::ptr::null(),
                if args.prefix_len > 0 {
                    k.i8_const(OP)?
                } else {
                    std::ptr::null()
                },
                if args.prefix_len > 0 {
                    v.i8_const(OP)?
                } else {
                    std::ptr::null()
                },
                if args.prefix_len > 0 {
                    k_scales.f32_const(OP)?
                } else {
                    std::ptr::null()
                },
                if args.prefix_len > 0 {
                    v_scales.f32_const(OP)?
                } else {
                    std::ptr::null()
                },
                1i32,
                count(OP, "blocks_per_row", blocks_per_row)?,
                count(OP, "cache_len", cache_len)?,
            )
        }
    };

    let block_len_c = dim(OP, "block_len", args.block_len)?;
    let prefix_len_c = count(OP, "prefix_len", args.prefix_len)?;
    let kv_stride_c = dim(OP, "kv_stride", args.kv_stride)?;
    let head_dim_c = dim(OP, "head_dim", args.head_dim)?;
    let n_head_c = dim(OP, "n_head", args.n_head)?;
    let kv_heads_c = dim(OP, "kv_heads", args.kv_heads)?;
    let window_c = count(OP, "window", args.window)?;

    let q_ptr = args.q.f32_const(OP)?;
    let kb_ptr = args.k_blk.f32_const(OP)?;
    let vb_ptr = args.v_blk.f32_const(OP)?;
    let out_ptr = args.out.f32_ptr(OP)?;
    // SAFETY: all input/output buffers and optional prefix caches were validated above.
    check(
        unsafe {
            ffi::mantleCudaSigmaBlockAttentionF32(
                q_ptr,
                kb_ptr,
                vb_ptr,
                ck_f16,
                cv_f16,
                ck_q8,
                cv_q8,
                k_sc,
                v_sc,
                out_ptr,
                block_len_c,
                prefix_len_c,
                i32::from(args.guided),
                use_q8,
                kv_stride_c,
                bpr,
                head_dim_c,
                n_head_c,
                kv_heads_c,
                cache_len,
                args.scale,
                args.softcap,
                window_c,
                cuda.stream,
            )
        },
        OP,
    )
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
