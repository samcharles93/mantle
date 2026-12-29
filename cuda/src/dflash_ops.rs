//! Safe CUDA wrappers for DFlash 2 batched top-K selection, gathered LM-head
//! exact dot products, candidate scoring, and codebook row transfers.

use std::ffi::c_void;

use crate::{Cuda, CudaError, DType, DeviceBuffer, check, count, dim, ffi, require_typed};

/// Maximum batch rows supported by [`batch_topk_logits`].
pub const DFLASH_TOPK_MAX_ROWS: usize = 16;

/// Maximum top-K per row supported by [`batch_topk_logits`].
pub const DFLASH_TOPK_MAX_K: usize = 1024;

const WEIGHT_FORMAT_BF16: i32 = 0;
const WEIGHT_FORMAT_F16: i32 = 1;
const WEIGHT_FORMAT_F32: i32 = 2;
const WEIGHT_FORMAT_Q8: i32 = 3;
const WEIGHT_FORMAT_K4: i32 = 4;
const WEIGHT_FORMAT_K6: i32 = 5;
const WEIGHT_FORMAT_NQ4: i32 = 6;
const WEIGHT_FORMAT_AQ4: i32 = 7;

const SUCC_MODE_F32: i32 = 0;
const SUCC_MODE_BF16: i32 = 1;
const SUCC_MODE_INDEXED_BF16: i32 = 2;

unsafe extern "C" {
    fn mantleCudaBatchTopKLogitsF32(
        logits: *const f32,
        cand_ids: *mut i32,
        cand_vals: *mut f32,
        rows: i32,
        vocab: i32,
        k: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn mantleCudaLmHeadGatherDot(
        w_primary: *const c_void,
        w_scales: *const c_void,
        w_sub_scales: *const c_void,
        format: i32,
        vocab: i32,
        hidden: i32,
        stride: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        group: i32,
        aq_form: i32,
        x: *const f32,
        cand_ids: *const i32,
        rows: i32,
        k: i32,
        lm_head_multiplier: f32,
        softcap: f32,
        out_scores: *mut f32,
        stream: ffi::CudaStream,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn mantleCudaDflashCandidateScoreF32(
        unary: *const f32,
        pred_vec: *const f32,
        h_sel: *const f32,
        succ: *const c_void,
        cand_ids: *const i32,
        out_scores: *mut f32,
        top_k: i32,
        rank: i32,
        vocab: i32,
        succ_mode: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaGatherCodebookRowsBf16(
        codebook: *const u16,
        ids: *const i32,
        out: *mut c_void,
        vocab: i32,
        rank: i32,
        n: i32,
        out_is_f32: i32,
        stream: ffi::CudaStream,
    ) -> i32;
}

/// Resident LM-head weight view accepted by [`lm_head_gather_dot`].
#[derive(Clone, Copy)]
pub enum GatherWeight<'a> {
    /// Dense BF16 row-major matrix `[vocab, stride]`.
    Bf16 {
        weights: &'a DeviceBuffer,
        vocab: usize,
        stride: usize,
    },
    /// Dense F16 row-major matrix `[vocab, stride]`.
    F16 {
        weights: &'a DeviceBuffer,
        vocab: usize,
        stride: usize,
    },
    /// Dense F32 row-major matrix `[vocab, stride]`.
    F32 {
        weights: &'a DeviceBuffer,
        vocab: usize,
        stride: usize,
    },
    /// Cached int8 weights (`[vocab, blocks_per_row * 32]`) and `f32` block scales.
    Q8 {
        q: &'a DeviceBuffer,
        scales: &'a DeviceBuffer,
        vocab: usize,
        blocks_per_row: usize,
    },
    /// Raw K4 weights (`[vocab, blocks_per_row * 16]`), F16 super scales, and U8 sub scales.
    K4 {
        q: &'a DeviceBuffer,
        super_scales: &'a DeviceBuffer,
        sub_scales: &'a DeviceBuffer,
        vocab: usize,
        blocks_per_row: usize,
    },
    /// Raw K6 weights (`[vocab, blocks_per_row * 24]`), F16 super scales, and U8 sub scales.
    K6 {
        q: &'a DeviceBuffer,
        super_scales: &'a DeviceBuffer,
        sub_scales: &'a DeviceBuffer,
        vocab: usize,
        blocks_per_row: usize,
    },
    /// Raw NQ4 level-table weights and BF16 group scales.
    Nq4 {
        q: &'a DeviceBuffer,
        scales: &'a DeviceBuffer,
        vocab: usize,
        blocks_per_row: usize,
        groups_per_row: usize,
        group: usize,
    },
    /// Raw asymmetric 4-bit (`aq4`) codes, F16 scales, and F16 biases.
    Aq4 {
        codes: &'a DeviceBuffer,
        scales: &'a DeviceBuffer,
        bias: &'a DeviceBuffer,
        vocab: usize,
        blocks_per_row: usize,
        groups_per_row: usize,
        group: usize,
        form: mcf::AqForm,
    },
}

/// Successor vector source for [`dflash_candidate_score`].
pub enum DflashSuccessor<'a> {
    /// Dense `[top_k, rank]` F32 successor vectors on device.
    DenseF32 { succ: &'a DeviceBuffer },
    /// Dense `[top_k, rank]` BF16 successor vectors on device.
    DenseBf16 { succ: &'a DeviceBuffer },
    /// Device-resident `[vocab, rank]` BF16 codebook indexed via `cand_ids [top_k]`.
    IndexedBf16 {
        codebook: &'a DeviceBuffer,
        cand_ids: &'a DeviceBuffer,
        vocab: usize,
    },
}

struct GatherLaunchParams {
    w_primary: *const c_void,
    w_scales: *const c_void,
    w_sub_scales: *const c_void,
    format: i32,
    vocab: usize,
    stride: usize,
    blocks_per_row: usize,
    groups_per_row: usize,
    group: usize,
    aq_form: i32,
}

#[allow(clippy::too_many_arguments)]
fn validate_dense_gather(
    op: &'static str,
    weights: &DeviceBuffer,
    dtype: DType,
    label: &'static str,
    format: i32,
    vocab: usize,
    stride: usize,
    hidden: usize,
) -> Result<GatherLaunchParams, CudaError> {
    if stride < hidden {
        return Err(CudaError::invalid(
            op,
            format!("stride {stride} smaller than hidden {hidden}"),
        ));
    }
    let elems = vocab
        .checked_mul(stride)
        .ok_or_else(|| CudaError::invalid(op, "vocab * stride overflows usize"))?;
    require_typed(op, weights, elems, dtype, "weights", label)?;
    let w_primary = match dtype {
        DType::BF16 | DType::F16 => weights.u16_const(op)?.cast::<c_void>(),
        DType::F32 => weights.f32_const(op)?.cast::<c_void>(),
        _ => return Err(CudaError::invalid(op, "unsupported dense dtype")),
    };
    Ok(GatherLaunchParams {
        w_primary,
        w_scales: std::ptr::null(),
        w_sub_scales: std::ptr::null(),
        format,
        vocab,
        stride,
        blocks_per_row: 0,
        groups_per_row: 0,
        group: 0,
        aq_form: 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_k_gather(
    op: &'static str,
    q: &DeviceBuffer,
    super_scales: &DeviceBuffer,
    sub_scales: &DeviceBuffer,
    format: i32,
    block_bytes: usize,
    vocab: usize,
    blocks_per_row: usize,
    hidden: usize,
) -> Result<GatherLaunchParams, CudaError> {
    if blocks_per_row * 32 < hidden {
        return Err(CudaError::invalid(
            op,
            format!("blocks_per_row {blocks_per_row} does not cover hidden {hidden}"),
        ));
    }
    let total_blocks = vocab
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(op, "vocab * blocks_per_row overflows usize"))?;
    let super_blocks = blocks_per_row.div_ceil(8);
    require_typed(op, q, total_blocks * block_bytes, DType::U8, "q", "U8")?;
    require_typed(
        op,
        super_scales,
        vocab * super_blocks,
        DType::F16,
        "super_scales",
        "F16",
    )?;
    require_typed(op, sub_scales, total_blocks, DType::U8, "sub_scales", "U8")?;
    Ok(GatherLaunchParams {
        w_primary: q.u8_const(op)?.cast::<c_void>(),
        w_scales: super_scales.u16_const(op)?.cast::<c_void>(),
        w_sub_scales: sub_scales.u8_const(op)?.cast::<c_void>(),
        format,
        vocab,
        stride: 0,
        blocks_per_row,
        groups_per_row: 0,
        group: 0,
        aq_form: 0,
    })
}

fn validate_gather_weight(
    op: &'static str,
    weight: GatherWeight<'_>,
    hidden: usize,
) -> Result<GatherLaunchParams, CudaError> {
    match weight {
        GatherWeight::Bf16 {
            weights,
            vocab,
            stride,
        } => validate_dense_gather(
            op,
            weights,
            DType::BF16,
            "BF16",
            WEIGHT_FORMAT_BF16,
            vocab,
            stride,
            hidden,
        ),
        GatherWeight::F16 {
            weights,
            vocab,
            stride,
        } => validate_dense_gather(
            op,
            weights,
            DType::F16,
            "F16",
            WEIGHT_FORMAT_F16,
            vocab,
            stride,
            hidden,
        ),
        GatherWeight::F32 {
            weights,
            vocab,
            stride,
        } => validate_dense_gather(
            op,
            weights,
            DType::F32,
            "F32",
            WEIGHT_FORMAT_F32,
            vocab,
            stride,
            hidden,
        ),
        GatherWeight::Q8 {
            q,
            scales,
            vocab,
            blocks_per_row,
        } => {
            if blocks_per_row * 32 < hidden {
                return Err(CudaError::invalid(
                    op,
                    format!("blocks_per_row {blocks_per_row} does not cover hidden {hidden}"),
                ));
            }
            let total_blocks = vocab
                .checked_mul(blocks_per_row)
                .ok_or_else(|| CudaError::invalid(op, "vocab * blocks_per_row overflows usize"))?;
            require_typed(op, q, total_blocks * 32, DType::I8, "q", "I8")?;
            require_typed(op, scales, total_blocks, DType::F32, "scales", "F32")?;
            Ok(GatherLaunchParams {
                w_primary: q.i8_const(op)?.cast::<c_void>(),
                w_scales: scales.f32_const(op)?.cast::<c_void>(),
                w_sub_scales: std::ptr::null(),
                format: WEIGHT_FORMAT_Q8,
                vocab,
                stride: 0,
                blocks_per_row,
                groups_per_row: 0,
                group: 0,
                aq_form: 0,
            })
        }
        GatherWeight::K4 {
            q,
            super_scales,
            sub_scales,
            vocab,
            blocks_per_row,
        } => validate_k_gather(
            op,
            q,
            super_scales,
            sub_scales,
            WEIGHT_FORMAT_K4,
            16,
            vocab,
            blocks_per_row,
            hidden,
        ),
        GatherWeight::K6 {
            q,
            super_scales,
            sub_scales,
            vocab,
            blocks_per_row,
        } => validate_k_gather(
            op,
            q,
            super_scales,
            sub_scales,
            WEIGHT_FORMAT_K6,
            24,
            vocab,
            blocks_per_row,
            hidden,
        ),
        GatherWeight::Nq4 {
            q,
            scales,
            vocab,
            blocks_per_row,
            groups_per_row,
            group,
        } => {
            if !matches!(group, 32 | 64 | 128)
                || blocks_per_row * 32 < hidden
                || groups_per_row < hidden.div_ceil(group)
            {
                return Err(CudaError::invalid(
                    op,
                    format!(
                        "invalid nq4 layout group={group} blocks_per_row={blocks_per_row} groups_per_row={groups_per_row}"
                    ),
                ));
            }
            let total_blocks = vocab
                .checked_mul(blocks_per_row)
                .ok_or_else(|| CudaError::invalid(op, "vocab * blocks_per_row overflows usize"))?;
            require_typed(op, q, total_blocks * 16, DType::U8, "q", "U8")?;
            if !matches!(scales.dtype(), DType::F16 | DType::BF16) {
                return Err(CudaError::invalid(
                    op,
                    format!("scales must be F16 or BF16, got {:?}", scales.dtype()),
                ));
            }
            scales.require_len(vocab * groups_per_row, op)?;
            Ok(GatherLaunchParams {
                w_primary: q.u8_const(op)?.cast::<c_void>(),
                w_scales: scales.u16_const(op)?.cast::<c_void>(),
                w_sub_scales: std::ptr::null(),
                format: WEIGHT_FORMAT_NQ4,
                vocab,
                stride: 0,
                blocks_per_row,
                groups_per_row,
                group,
                aq_form: 0,
            })
        }
        GatherWeight::Aq4 {
            codes,
            scales,
            bias,
            vocab,
            blocks_per_row,
            groups_per_row,
            group,
            form,
        } => {
            if group == 0
                || !group.is_multiple_of(32)
                || blocks_per_row * 32 < hidden
                || groups_per_row < hidden.div_ceil(group)
            {
                return Err(CudaError::invalid(
                    op,
                    format!(
                        "invalid aq4 layout group={group} blocks_per_row={blocks_per_row} groups_per_row={groups_per_row}"
                    ),
                ));
            }
            let total_blocks = vocab
                .checked_mul(blocks_per_row)
                .ok_or_else(|| CudaError::invalid(op, "vocab * blocks_per_row overflows usize"))?;
            require_typed(op, codes, total_blocks * 16, DType::U8, "codes", "U8")?;
            require_typed(
                op,
                scales,
                vocab * groups_per_row,
                DType::F16,
                "scales",
                "F16",
            )?;
            require_typed(op, bias, vocab * groups_per_row, DType::F16, "bias", "F16")?;
            let aq_form = match form {
                mcf::AqForm::Offset => 0,
                mcf::AqForm::Min => 1,
            };
            Ok(GatherLaunchParams {
                w_primary: codes.u8_const(op)?.cast::<c_void>(),
                w_scales: scales.u16_const(op)?.cast::<c_void>(),
                w_sub_scales: bias.u16_const(op)?.cast::<c_void>(),
                format: WEIGHT_FORMAT_AQ4,
                vocab,
                stride: 0,
                blocks_per_row,
                groups_per_row,
                group,
                aq_form,
            })
        }
    }
}

/// Selects the deterministic top-`k` (`<= 1024`) token IDs and logits for each
/// of `rows` (`<= 16`) dense `[rows, vocab]` F32 rows.
///
/// Handles `-inf` and `NaN` safely and breaks ties deterministically in favor
/// of lower token indices, emitting outputs sorted in descending score order.
pub fn batch_topk_logits(
    cuda: &Cuda,
    logits: &DeviceBuffer,
    cand_ids: &mut DeviceBuffer,
    cand_vals: &mut DeviceBuffer,
    rows: usize,
    vocab: usize,
    k: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaBatchTopKLogitsF32";
    if rows == 0 || rows > DFLASH_TOPK_MAX_ROWS {
        return Err(CudaError::invalid(
            OP,
            format!("rows {rows} out of range 1..={DFLASH_TOPK_MAX_ROWS}"),
        ));
    }
    if k == 0 || k > DFLASH_TOPK_MAX_K || k > vocab {
        return Err(CudaError::invalid(
            OP,
            format!("k {k} out of range 1..={}", vocab.min(DFLASH_TOPK_MAX_K)),
        ));
    }
    let logits_elems = rows
        .checked_mul(vocab)
        .ok_or_else(|| CudaError::invalid(OP, "rows * vocab overflows usize"))?;
    let out_elems = rows
        .checked_mul(k)
        .ok_or_else(|| CudaError::invalid(OP, "rows * k overflows usize"))?;
    require_typed(OP, logits, logits_elems, DType::F32, "logits", "F32")?;
    require_typed(OP, cand_ids, out_elems, DType::I32, "cand_ids", "I32")?;
    require_typed(OP, cand_vals, out_elems, DType::F32, "cand_vals", "F32")?;
    // SAFETY: validated F32/I32 device buffers cover `[rows, vocab]` and `[rows, k]`
    // on a live CUDA stream.
    let code = unsafe {
        mantleCudaBatchTopKLogitsF32(
            logits.f32_const(OP)?,
            cand_ids.i32_ptr(OP)?,
            cand_vals.f32_ptr(OP)?,
            dim(OP, "rows", rows)?,
            dim(OP, "vocab", vocab)?,
            dim(OP, "k", k)?,
            cuda.stream,
        )
    };
    check(code, OP)
}

/// Computes exact gathered LM-head dots for `[rows, k]` candidate IDs:
/// `out_scores[r, j] = lm_head_multiplier * dot(W[cand_ids[r, j]], x[r])`
/// followed by `softcap * tanh(s / softcap)` when `softcap > 0`.
#[allow(clippy::too_many_arguments)]
pub fn lm_head_gather_dot(
    cuda: &Cuda,
    weight: GatherWeight<'_>,
    x: &DeviceBuffer,
    cand_ids: &DeviceBuffer,
    out_scores: &mut DeviceBuffer,
    rows: usize,
    k: usize,
    hidden: usize,
    lm_head_multiplier: f32,
    softcap: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaLmHeadGatherDot";
    if !lm_head_multiplier.is_finite() || !softcap.is_finite() {
        return Err(CudaError::invalid(
            OP,
            "lm_head_multiplier and softcap must be finite",
        ));
    }
    let rows_i32 = dim(OP, "rows", rows)?;
    let k_i32 = dim(OP, "k", k)?;
    let hidden_i32 = dim(OP, "hidden", hidden)?;
    let x_elems = rows
        .checked_mul(hidden)
        .ok_or_else(|| CudaError::invalid(OP, "rows * hidden overflows usize"))?;
    let pair_elems = rows
        .checked_mul(k)
        .ok_or_else(|| CudaError::invalid(OP, "rows * k overflows usize"))?;
    require_typed(OP, x, x_elems, DType::F32, "x", "F32")?;
    require_typed(OP, cand_ids, pair_elems, DType::I32, "cand_ids", "I32")?;
    require_typed(OP, out_scores, pair_elems, DType::F32, "out_scores", "F32")?;
    let p = validate_gather_weight(OP, weight, hidden)?;
    let vocab_i32 = dim(OP, "vocab", p.vocab)?;
    // SAFETY: weight buffers, x, cand_ids, and out_scores were validated for the
    // declared format and shapes above, and `cuda.stream` is live.
    let code = unsafe {
        mantleCudaLmHeadGatherDot(
            p.w_primary,
            p.w_scales,
            p.w_sub_scales,
            p.format,
            vocab_i32,
            hidden_i32,
            count(OP, "stride", p.stride)?,
            count(OP, "blocks_per_row", p.blocks_per_row)?,
            count(OP, "groups_per_row", p.groups_per_row)?,
            count(OP, "group", p.group)?,
            p.aq_form,
            x.f32_const(OP)?,
            cand_ids.i32_const(OP)?,
            rows_i32,
            k_i32,
            lm_head_multiplier,
            softcap,
            out_scores.f32_ptr(OP)?,
            cuda.stream,
        )
    };
    check(code, OP)
}

/// Evaluates DFlash 2 candidate selector scores:
/// `out_scores[j] = unary[j] + sum_d (pred_vec[d] * h_sel[d]) * succ[j, d]`.
#[allow(clippy::too_many_arguments)]
pub fn dflash_candidate_score(
    cuda: &Cuda,
    unary: &DeviceBuffer,
    pred_vec: &DeviceBuffer,
    h_sel: &DeviceBuffer,
    succ: DflashSuccessor<'_>,
    out_scores: &mut DeviceBuffer,
    top_k: usize,
    rank: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDflashCandidateScoreF32";
    let top_k_i32 = dim(OP, "top_k", top_k)?;
    let rank_i32 = dim(OP, "rank", rank)?;
    require_typed(OP, unary, top_k, DType::F32, "unary", "F32")?;
    require_typed(OP, pred_vec, rank, DType::F32, "pred_vec", "F32")?;
    require_typed(OP, h_sel, rank, DType::F32, "h_sel", "F32")?;
    require_typed(OP, out_scores, top_k, DType::F32, "out_scores", "F32")?;
    let (succ_ptr, cand_ptr, vocab, mode) = match succ {
        DflashSuccessor::DenseF32 { succ } => {
            require_typed(OP, succ, top_k * rank, DType::F32, "succ", "F32")?;
            (
                succ.f32_const(OP)?.cast::<c_void>(),
                std::ptr::null(),
                0usize,
                SUCC_MODE_F32,
            )
        }
        DflashSuccessor::DenseBf16 { succ } => {
            require_typed(OP, succ, top_k * rank, DType::BF16, "succ", "BF16")?;
            (
                succ.u16_const(OP)?.cast::<c_void>(),
                std::ptr::null(),
                0usize,
                SUCC_MODE_BF16,
            )
        }
        DflashSuccessor::IndexedBf16 {
            codebook,
            cand_ids,
            vocab,
        } => {
            let cb_elems = vocab
                .checked_mul(rank)
                .ok_or_else(|| CudaError::invalid(OP, "vocab * rank overflows usize"))?;
            require_typed(OP, codebook, cb_elems, DType::BF16, "codebook", "BF16")?;
            require_typed(OP, cand_ids, top_k, DType::I32, "cand_ids", "I32")?;
            (
                codebook.u16_const(OP)?.cast::<c_void>(),
                cand_ids.i32_const(OP)?,
                vocab,
                SUCC_MODE_INDEXED_BF16,
            )
        }
    };
    let vocab_i32 = count(OP, "vocab", vocab)?;
    // SAFETY: validated device buffers match `top_k`, `rank`, and `succ_mode`
    // on a live CUDA stream.
    let code = unsafe {
        mantleCudaDflashCandidateScoreF32(
            unary.f32_const(OP)?,
            pred_vec.f32_const(OP)?,
            h_sel.f32_const(OP)?,
            succ_ptr,
            cand_ptr,
            out_scores.f32_ptr(OP)?,
            top_k_i32,
            rank_i32,
            vocab_i32,
            mode,
            cuda.stream,
        )
    };
    check(code, OP)
}

/// Gathers `n` rows indexed by `ids` from a GPU-resident `[vocab, rank]` BF16
/// codebook into `out` (`[n, rank]` as either `BF16` or `F32`).
pub fn gather_codebook_rows_bf16(
    cuda: &Cuda,
    codebook: &DeviceBuffer,
    ids: &DeviceBuffer,
    out: &mut DeviceBuffer,
    vocab: usize,
    rank: usize,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGatherCodebookRowsBf16";
    let vocab_i32 = dim(OP, "vocab", vocab)?;
    let rank_i32 = dim(OP, "rank", rank)?;
    let n_i32 = dim(OP, "n", n)?;
    let cb_elems = vocab
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "vocab * rank overflows usize"))?;
    let out_elems = n
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "n * rank overflows usize"))?;
    require_typed(OP, codebook, cb_elems, DType::BF16, "codebook", "BF16")?;
    require_typed(OP, ids, n, DType::I32, "ids", "I32")?;
    let (out_ptr, out_is_f32) = match out.dtype() {
        DType::BF16 => {
            out.require_len(out_elems, OP)?;
            (out.u16_ptr(OP)?.cast::<c_void>(), 0)
        }
        DType::F32 => {
            out.require_len(out_elems, OP)?;
            (out.f32_ptr(OP)?.cast::<c_void>(), 1)
        }
        other => {
            return Err(CudaError::invalid(
                OP,
                format!("out must be BF16 or F32, got {other:?}"),
            ));
        }
    };
    // SAFETY: codebook, ids, and out cover their validated shapes on a live stream.
    let code = unsafe {
        mantleCudaGatherCodebookRowsBf16(
            codebook.u16_const(OP)?,
            ids.i32_const(OP)?,
            out_ptr,
            vocab_i32,
            rank_i32,
            n_i32,
            out_is_f32,
            cuda.stream,
        )
    };
    check(code, OP)
}

fn validate_host_gather(
    op: &'static str,
    codebook_len: usize,
    vocab: usize,
    rank: usize,
    ids: &[i32],
    out_len: usize,
) -> Result<usize, CudaError> {
    if rank == 0 {
        return Err(CudaError::invalid(op, "rank must be greater than zero"));
    }
    let need_cb = vocab
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(op, "vocab * rank overflows usize"))?;
    if codebook_len < need_cb {
        return Err(CudaError::invalid(
            op,
            format!("codebook has {codebook_len} elements, need {need_cb}"),
        ));
    }
    let need_out = ids
        .len()
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(op, "ids.len() * rank overflows usize"))?;
    if out_len < need_out {
        return Err(CudaError::invalid(
            op,
            format!("output buffer has {out_len} elements, need {need_out}"),
        ));
    }
    for (slot, &id) in ids.iter().enumerate() {
        if id < 0 || (id as usize) >= vocab {
            return Err(CudaError::invalid(
                op,
                format!("id[{slot}] = {id} out of range 0..{vocab}"),
            ));
        }
    }
    Ok(need_out)
}

/// Gathers `ids.len()` rows from a host BF16 codebook `[vocab, rank]` into `out`.
pub fn gather_host_codebook_rows_bf16(
    codebook: &[u16],
    vocab: usize,
    rank: usize,
    ids: &[i32],
    out: &mut [u16],
) -> Result<(), CudaError> {
    const OP: &str = "gather_host_codebook_rows_bf16";
    validate_host_gather(OP, codebook.len(), vocab, rank, ids, out.len())?;
    for (slot, &id) in ids.iter().enumerate() {
        let src = (id as usize) * rank;
        let dst = slot * rank;
        out[dst..dst + rank].copy_from_slice(&codebook[src..src + rank]);
    }
    Ok(())
}

/// Gathers `ids.len()` rows from a host BF16 codebook `[vocab, rank]` into F32 `out`.
pub fn gather_host_codebook_rows_f32_from_bf16(
    codebook: &[u16],
    vocab: usize,
    rank: usize,
    ids: &[i32],
    out: &mut [f32],
) -> Result<(), CudaError> {
    const OP: &str = "gather_host_codebook_rows_f32_from_bf16";
    validate_host_gather(OP, codebook.len(), vocab, rank, ids, out.len())?;
    for (slot, &id) in ids.iter().enumerate() {
        let src = &codebook[(id as usize) * rank..(id as usize + 1) * rank];
        let dst = &mut out[slot * rank..(slot + 1) * rank];
        for (d, &bits) in dst.iter_mut().zip(src) {
            *d = mcf::bf16_to_f32(bits);
        }
    }
    Ok(())
}

/// Gathers `ids.len()` rows from a host BF16 codebook `[vocab, rank]` into `staging`
/// and uploads them asynchronously into `dst` (`DType::BF16`).
pub fn upload_host_codebook_rows_bf16(
    cuda: &Cuda,
    codebook: &[u16],
    vocab: usize,
    rank: usize,
    ids: &[i32],
    staging: &mut [u16],
    dst: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "upload_host_codebook_rows_bf16";
    if ids.is_empty() {
        return Ok(());
    }
    let elems = ids
        .len()
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "ids.len() * rank overflows usize"))?;
    require_typed(OP, dst, elems, DType::BF16, "dst", "BF16")?;
    gather_host_codebook_rows_bf16(codebook, vocab, rank, ids, &mut staging[..elems])?;
    let bytes = elems * std::mem::size_of::<u16>();
    // SAFETY: `staging[..elems]` is initialized `u16` data spanning `bytes` bytes.
    let raw = unsafe { std::slice::from_raw_parts(staging.as_ptr().cast::<u8>(), bytes) };
    dst.upload_bytes_at(cuda, 0, raw)
}

/// Gathers `ids.len()` rows from a host BF16 codebook `[vocab, rank]` into F32
/// `staging` and uploads them asynchronously into `dst` (`DType::F32`).
pub fn upload_host_codebook_rows_f32_from_bf16(
    cuda: &Cuda,
    codebook: &[u16],
    vocab: usize,
    rank: usize,
    ids: &[i32],
    staging: &mut [f32],
    dst: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "upload_host_codebook_rows_f32_from_bf16";
    if ids.is_empty() {
        return Ok(());
    }
    let elems = ids
        .len()
        .checked_mul(rank)
        .ok_or_else(|| CudaError::invalid(OP, "ids.len() * rank overflows usize"))?;
    require_typed(OP, dst, elems, DType::F32, "dst", "F32")?;
    gather_host_codebook_rows_f32_from_bf16(codebook, vocab, rank, ids, &mut staging[..elems])?;
    dst.upload_f32_at(cuda, 0, &staging[..elems])
}

/// Gathers `ids.len()` rows from a host F32 codebook `[vocab, rank]` into `staging`
/// and uploads them asynchronously into `dst` (`DType::F32`).
pub fn upload_host_codebook_rows_f32(
    cuda: &Cuda,
    codebook: &[f32],
    vocab: usize,
    rank: usize,
    ids: &[i32],
    staging: &mut [f32],
    dst: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "upload_host_codebook_rows_f32";
    if ids.is_empty() {
        return Ok(());
    }
    let elems = validate_host_gather(OP, codebook.len(), vocab, rank, ids, staging.len())?;
    require_typed(OP, dst, elems, DType::F32, "dst", "F32")?;
    for (slot, &id) in ids.iter().enumerate() {
        let src = (id as usize) * rank;
        let dst_off = slot * rank;
        staging[dst_off..dst_off + rank].copy_from_slice(&codebook[src..src + rank]);
    }
    dst.upload_f32_at(cuda, 0, &staging[..elems])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn lcg_f32(state: &mut u64) -> f32 {
        let bits = (lcg_next(state) >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x007f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn apply_mult_and_softcap_f64(dot: f64, mult: f32, softcap: f32) -> f64 {
        let s = dot * f64::from(mult);
        if softcap > 0.0 {
            let sc = f64::from(softcap);
            sc * (s / sc).tanh()
        } else {
            s
        }
    }

    #[test]
    fn batch_topk_logits_handles_nan_ninf_ties_and_matches_cpu_f64() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 16;
        let vocab: usize = 4099;
        let mut rng = 0x709b_a7c0u64;

        let mut logits_host = vec![0.0f32; rows * vocab];
        for v in &mut logits_host {
            *v = lcg_f32(&mut rng) * 12.0;
        }
        // Row 0: inject NaN, -inf, +0.0/-0.0 ties, and exact positive ties.
        logits_host[5] = f32::NAN;
        logits_host[42] = f32::NEG_INFINITY;
        logits_host[100] = 50.0;
        logits_host[3000] = 50.0;
        logits_host[7] = 25.0;
        logits_host[800] = 25.0;
        logits_host[1500] = 25.0;
        // Row 1: all -inf / NaN except one finite item, testing deterministic index tie-break.
        for c in 0..vocab {
            logits_host[vocab + c] = if c % 5 == 0 {
                f32::NAN
            } else {
                f32::NEG_INFINITY
            };
        }
        logits_host[vocab + 777] = -3.5;

        let logits_dev = cuda.alloc_from(&logits_host).unwrap();

        for k in [16usize, 1024usize] {
            let mut ids_dev = cuda.alloc_i32(rows * k).unwrap();
            let mut vals_dev = cuda.alloc_f32(rows * k).unwrap();
            batch_topk_logits(
                &cuda,
                &logits_dev,
                &mut ids_dev,
                &mut vals_dev,
                rows,
                vocab,
                k,
            )
            .unwrap();

            let mut got_ids = vec![0i32; rows * k];
            let mut got_vals = vec![0.0f32; rows * k];
            ids_dev.download_i32(&cuda, &mut got_ids).unwrap();
            vals_dev.download(&cuda, &mut got_vals).unwrap();

            for r in 0..rows {
                let row_slice = &logits_host[r * vocab..(r + 1) * vocab];
                let mut ranked: Vec<(usize, f64)> = row_slice
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        (
                            i,
                            if v.is_nan() {
                                f64::NEG_INFINITY
                            } else {
                                f64::from(v)
                            },
                        )
                    })
                    .collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                let expected_ids: Vec<i32> = ranked[..k].iter().map(|&(i, _)| i as i32).collect();
                assert_eq!(
                    &got_ids[r * k..(r + 1) * k],
                    expected_ids.as_slice(),
                    "top-k id mismatch at row {r}, k={k}"
                );
                for j in 0..k {
                    let id = expected_ids[j] as usize;
                    let orig = row_slice[id];
                    let got_v = got_vals[r * k + j];
                    if orig.is_nan() {
                        assert!(got_v.is_nan(), "expected NaN preserved at row {r} slot {j}");
                    } else {
                        assert_eq!(got_v.to_bits(), orig.to_bits());
                    }
                }
            }
            assert_eq!(&got_ids[0..5], &[100, 3000, 7, 800, 1500]);
            assert_eq!(got_ids[k], 777);
            assert_eq!(got_ids[k + 1], 0);
        }
    }

    #[test]
    fn lm_head_gather_dot_matches_cpu_f64_across_all_formats() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 4;
        let k: usize = 12;
        let vocab: usize = 128;
        let hidden: usize = 277; // non-multiple of 32 to exercise ragged tail
        let blocks_per_row: usize = hidden.div_ceil(32);
        let mut rng = 0x9a74_e571u64;

        let mut x_host = vec![0.0f32; rows * hidden];
        for v in &mut x_host {
            *v = lcg_f32(&mut rng);
        }
        let x_dev = cuda.alloc_from(&x_host).unwrap();

        let mut cand_host = vec![0i32; rows * k];
        for (idx, cid) in cand_host.iter_mut().enumerate() {
            *cid = ((idx * 11 + 3) % vocab) as i32;
        }
        let cand_dev = cuda.alloc_i32(rows * k).unwrap();
        cand_dev.upload_i32(&cuda, &cand_host).unwrap();

        let mut out_dev = cuda.alloc_f32(rows * k).unwrap();
        let mult = 1.25f32;
        let softcap = 30.0f32;

        // 1. BF16
        {
            let w_host: Vec<u16> = (0..vocab * hidden)
                .map(|_| f32_to_bf16_bits(lcg_f32(&mut rng) * 0.5))
                .collect();
            let w_dev = cuda.alloc_bf16(w_host.len()).unwrap();
            w_dev.upload_u16(&cuda, &w_host).unwrap();
            lm_head_gather_dot(
                &cuda,
                GatherWeight::Bf16 {
                    weights: &w_dev,
                    vocab,
                    stride: hidden,
                },
                &x_dev,
                &cand_dev,
                &mut out_dev,
                rows,
                k,
                hidden,
                mult,
                softcap,
            )
            .unwrap();
            let mut got = vec![0.0f32; rows * k];
            out_dev.download(&cuda, &mut got).unwrap();
            for r in 0..rows {
                for j in 0..k {
                    let row = cand_host[r * k + j] as usize;
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        dot += f64::from(mcf::bf16_to_f32(w_host[row * hidden + c]))
                            * f64::from(x_host[r * hidden + c]);
                    }
                    let want = apply_mult_and_softcap_f64(dot, mult, softcap);
                    assert!(
                        (f64::from(got[r * k + j]) - want).abs() < 1e-4,
                        "BF16 mismatch at ({r},{j}): got={} want={want}",
                        got[r * k + j]
                    );
                }
            }
        }

        // 2. F16
        {
            let w_host: Vec<u16> = (0..vocab * hidden)
                .map(|_| f32_to_f16_bits(lcg_f32(&mut rng) * 0.5))
                .collect();
            let w_dev = cuda.alloc_f16(w_host.len()).unwrap();
            w_dev.upload_u16(&cuda, &w_host).unwrap();
            lm_head_gather_dot(
                &cuda,
                GatherWeight::F16 {
                    weights: &w_dev,
                    vocab,
                    stride: hidden,
                },
                &x_dev,
                &cand_dev,
                &mut out_dev,
                rows,
                k,
                hidden,
                mult,
                0.0,
            )
            .unwrap();
            let mut got = vec![0.0f32; rows * k];
            out_dev.download(&cuda, &mut got).unwrap();
            for r in 0..rows {
                for j in 0..k {
                    let row = cand_host[r * k + j] as usize;
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        dot += f64::from(mcf::fp16_to_f32(w_host[row * hidden + c]))
                            * f64::from(x_host[r * hidden + c]);
                    }
                    let want = apply_mult_and_softcap_f64(dot, mult, 0.0);
                    assert!(
                        (f64::from(got[r * k + j]) - want).abs() < 1e-4,
                        "F16 mismatch at ({r},{j}): got={} want={want}",
                        got[r * k + j]
                    );
                }
            }
        }

        // 3. F32
        {
            let w_host: Vec<f32> = (0..vocab * hidden)
                .map(|_| lcg_f32(&mut rng) * 0.5)
                .collect();
            let w_dev = cuda.alloc_from(&w_host).unwrap();
            lm_head_gather_dot(
                &cuda,
                GatherWeight::F32 {
                    weights: &w_dev,
                    vocab,
                    stride: hidden,
                },
                &x_dev,
                &cand_dev,
                &mut out_dev,
                rows,
                k,
                hidden,
                1.0,
                softcap,
            )
            .unwrap();
            let mut got = vec![0.0f32; rows * k];
            out_dev.download(&cuda, &mut got).unwrap();
            for r in 0..rows {
                for j in 0..k {
                    let row = cand_host[r * k + j] as usize;
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        dot +=
                            f64::from(w_host[row * hidden + c]) * f64::from(x_host[r * hidden + c]);
                    }
                    let want = apply_mult_and_softcap_f64(dot, 1.0, softcap);
                    assert!((f64::from(got[r * k + j]) - want).abs() < 1e-4);
                }
            }
        }

        // 4. Q8
        {
            let q_host: Vec<i8> = (0..vocab * blocks_per_row * 32)
                .map(|_| ((lcg_next(&mut rng) >> 56) as i8).clamp(-127, 127))
                .collect();
            let s_host: Vec<f32> = (0..vocab * blocks_per_row)
                .map(|_| 0.005 + 0.02 * lcg_f32(&mut rng).abs())
                .collect();
            let q_dev = cuda.alloc_i8(q_host.len()).unwrap();
            q_dev.upload_i8(&cuda, &q_host).unwrap();
            let s_dev = cuda.alloc_from(&s_host).unwrap();
            lm_head_gather_dot(
                &cuda,
                GatherWeight::Q8 {
                    q: &q_dev,
                    scales: &s_dev,
                    vocab,
                    blocks_per_row,
                },
                &x_dev,
                &cand_dev,
                &mut out_dev,
                rows,
                k,
                hidden,
                mult,
                softcap,
            )
            .unwrap();
            let mut got = vec![0.0f32; rows * k];
            out_dev.download(&cuda, &mut got).unwrap();
            for r in 0..rows {
                for j in 0..k {
                    let row = cand_host[r * k + j] as usize;
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        let b = c / 32;
                        let w = f64::from(s_host[row * blocks_per_row + b])
                            * f64::from(q_host[(row * blocks_per_row + b) * 32 + (c % 32)]);
                        dot += w * f64::from(x_host[r * hidden + c]);
                    }
                    let want = apply_mult_and_softcap_f64(dot, mult, softcap);
                    assert!(
                        (f64::from(got[r * k + j]) - want).abs() < 1e-4,
                        "Q8 mismatch at ({r},{j}): got={} want={want}",
                        got[r * k + j]
                    );
                }
            }
        }

        // 5. K4
        {
            let super_blocks = blocks_per_row.div_ceil(8);
            let q_host: Vec<u8> = (0..vocab * blocks_per_row * 16)
                .map(|_| (lcg_next(&mut rng) >> 56) as u8)
                .collect();
            let sup_host: Vec<u16> = (0..vocab * super_blocks)
                .map(|_| f32_to_f16_bits(0.05 + 0.15 * lcg_f32(&mut rng).abs()))
                .collect();
            let sub_host: Vec<u8> = (0..vocab * blocks_per_row)
                .map(|_| ((lcg_next(&mut rng) >> 58) as u8).max(1))
                .collect();
            let q_dev = cuda.alloc_u8(q_host.len()).unwrap();
            q_dev.upload_u8(&cuda, &q_host).unwrap();
            let sup_dev = cuda.alloc_f16(sup_host.len()).unwrap();
            sup_dev.upload_u16(&cuda, &sup_host).unwrap();
            let sub_dev = cuda.alloc_u8(sub_host.len()).unwrap();
            sub_dev.upload_u8(&cuda, &sub_host).unwrap();
            lm_head_gather_dot(
                &cuda,
                GatherWeight::K4 {
                    q: &q_dev,
                    super_scales: &sup_dev,
                    sub_scales: &sub_dev,
                    vocab,
                    blocks_per_row,
                },
                &x_dev,
                &cand_dev,
                &mut out_dev,
                rows,
                k,
                hidden,
                mult,
                0.0,
            )
            .unwrap();
            let mut got = vec![0.0f32; rows * k];
            out_dev.download(&cuda, &mut got).unwrap();
            for r in 0..rows {
                for j in 0..k {
                    let row = cand_host[r * k + j] as usize;
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        let b = c / 32;
                        let e = c % 32;
                        let u6 = f64::from(sub_host[row * blocks_per_row + b] & 0x3f);
                        let sup =
                            f64::from(mcf::fp16_to_f32(sup_host[row * super_blocks + (b / 8)]));
                        let packed = q_host[(row * blocks_per_row + b) * 16 + (e / 2)];
                        let nib = if e % 2 == 1 {
                            packed >> 4
                        } else {
                            packed & 0x0f
                        };
                        let qv = if (nib & 8) != 0 {
                            i32::from(nib) - 16
                        } else {
                            i32::from(nib)
                        };
                        let w = sup * u6 * (1.0 / 32.0) * f64::from(qv);
                        dot += w * f64::from(x_host[r * hidden + c]);
                    }
                    let want = apply_mult_and_softcap_f64(dot, mult, 0.0);
                    assert!(
                        (f64::from(got[r * k + j]) - want).abs() < 1e-3,
                        "K4 mismatch at ({r},{j}): got={} want={want}",
                        got[r * k + j]
                    );
                }
            }
        }

        // 6. NQ4
        {
            let group: usize = 64;
            let groups_per_row = hidden.div_ceil(group);
            let q_host: Vec<u8> = (0..vocab * blocks_per_row * 16)
                .map(|_| (lcg_next(&mut rng) >> 56) as u8)
                .collect();
            let s_host: Vec<u16> = (0..vocab * groups_per_row)
                .map(|_| f32_to_bf16_bits(0.01 + 0.04 * lcg_f32(&mut rng).abs()))
                .collect();
            let q_dev = cuda.alloc_u8(q_host.len()).unwrap();
            q_dev.upload_u8(&cuda, &q_host).unwrap();
            let s_dev = cuda.alloc_f16(s_host.len()).unwrap();
            s_dev.upload_u16(&cuda, &s_host).unwrap();
            lm_head_gather_dot(
                &cuda,
                GatherWeight::Nq4 {
                    q: &q_dev,
                    scales: &s_dev,
                    vocab,
                    blocks_per_row,
                    groups_per_row,
                    group,
                },
                &x_dev,
                &cand_dev,
                &mut out_dev,
                rows,
                k,
                hidden,
                mult,
                softcap,
            )
            .unwrap();
            let mut got = vec![0.0f32; rows * k];
            out_dev.download(&cuda, &mut got).unwrap();
            for r in 0..rows {
                for j in 0..k {
                    let row = cand_host[r * k + j] as usize;
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        let b = c / 32;
                        let e = c % 32;
                        let sc =
                            f64::from(mcf::bf16_to_f32(s_host[row * groups_per_row + (c / group)]));
                        let packed = q_host[(row * blocks_per_row + b) * 16 + (e / 2)];
                        let nib = if e % 2 == 1 {
                            packed >> 4
                        } else {
                            packed & 0x0f
                        };
                        let lvl = f64::from(mcf::NQ4_LEVELS[usize::from(nib)]);
                        dot += sc * lvl * f64::from(x_host[r * hidden + c]);
                    }
                    let want = apply_mult_and_softcap_f64(dot, mult, softcap);
                    assert!(
                        (f64::from(got[r * k + j]) - want).abs() < 1e-3,
                        "NQ4 mismatch at ({r},{j}): got={} want={want}",
                        got[r * k + j]
                    );
                }
            }
        }

        // 7. AQ4 (Offset + Min)
        for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
            let group: usize = 64;
            let groups_per_row = hidden.div_ceil(group);
            let codes_host: Vec<u8> = (0..vocab * blocks_per_row * 16)
                .map(|_| (lcg_next(&mut rng) >> 56) as u8)
                .collect();
            let scales_host: Vec<u16> = (0..vocab * groups_per_row)
                .map(|_| f32_to_f16_bits(0.01 + 0.04 * lcg_f32(&mut rng).abs()))
                .collect();
            let bias_host: Vec<u16> = (0..vocab * groups_per_row)
                .map(|_| {
                    let v = match form {
                        mcf::AqForm::Offset => 7.0 + lcg_f32(&mut rng),
                        mcf::AqForm::Min => -0.3 + 0.2 * lcg_f32(&mut rng),
                    };
                    f32_to_f16_bits(v)
                })
                .collect();
            let codes_dev = cuda.alloc_u8(codes_host.len()).unwrap();
            codes_dev.upload_u8(&cuda, &codes_host).unwrap();
            let scales_dev = cuda.alloc_f16(scales_host.len()).unwrap();
            scales_dev.upload_u16(&cuda, &scales_host).unwrap();
            let bias_dev = cuda.alloc_f16(bias_host.len()).unwrap();
            bias_dev.upload_u16(&cuda, &bias_host).unwrap();
            lm_head_gather_dot(
                &cuda,
                GatherWeight::Aq4 {
                    codes: &codes_dev,
                    scales: &scales_dev,
                    bias: &bias_dev,
                    vocab,
                    blocks_per_row,
                    groups_per_row,
                    group,
                    form,
                },
                &x_dev,
                &cand_dev,
                &mut out_dev,
                rows,
                k,
                hidden,
                mult,
                0.0,
            )
            .unwrap();
            let mut got = vec![0.0f32; rows * k];
            out_dev.download(&cuda, &mut got).unwrap();
            for r in 0..rows {
                for j in 0..k {
                    let row = cand_host[r * k + j] as usize;
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        let b = c / 32;
                        let e = c % 32;
                        let g = c / group;
                        let a = f64::from(mcf::fp16_to_f32(scales_host[row * groups_per_row + g]));
                        let raw_b =
                            f64::from(mcf::fp16_to_f32(bias_host[row * groups_per_row + g]));
                        let bval = match form {
                            mcf::AqForm::Offset => raw_b * a,
                            mcf::AqForm::Min => raw_b,
                        };
                        let packed = codes_host[(row * blocks_per_row + b) * 16 + (e / 2)];
                        let nib = if e % 2 == 1 {
                            packed >> 4
                        } else {
                            packed & 0x0f
                        };
                        let w = f64::from(nib) * a + bval;
                        dot += w * f64::from(x_host[r * hidden + c]);
                    }
                    let want = apply_mult_and_softcap_f64(dot, mult, 0.0);
                    assert!(
                        (f64::from(got[r * k + j]) - want).abs() < 1e-3,
                        "AQ4 {form:?} mismatch at ({r},{j}): got={} want={want}",
                        got[r * k + j]
                    );
                }
            }
        }
    }

    #[test]
    fn dflash_candidate_score_and_codebook_helpers_match_cpu_f64() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let vocab: usize = 64;
        let top_k: usize = 16;
        let rank: usize = 256;
        let mut rng = 0xdf1a_5402u64;

        let unary_host: Vec<f32> = (0..top_k).map(|_| lcg_f32(&mut rng) * 5.0).collect();
        let h_sel_host: Vec<f32> = (0..rank).map(|_| lcg_f32(&mut rng)).collect();
        let codebook_bf16: Vec<u16> = (0..vocab * rank)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut rng)))
            .collect();
        let pred_id: i32 = 19;
        let cand_ids_host: Vec<i32> = (0..top_k).map(|j| ((j * 3 + 5) % vocab) as i32).collect();

        // CPU F64 reference using BF16-rounded codebook entries.
        let mut pred_vec_host = vec![0.0f32; rank];
        gather_host_codebook_rows_f32_from_bf16(
            &codebook_bf16,
            vocab,
            rank,
            &[pred_id],
            &mut pred_vec_host,
        )
        .unwrap();

        let mut want = vec![0.0f64; top_k];
        for j in 0..top_k {
            let row = cand_ids_host[j] as usize;
            let mut sum = 0.0f64;
            for d in 0..rank {
                let succ_d = f64::from(mcf::bf16_to_f32(codebook_bf16[row * rank + d]));
                sum += f64::from(pred_vec_host[d]) * f64::from(h_sel_host[d]) * succ_d;
            }
            want[j] = f64::from(unary_host[j]) + sum;
        }

        let unary_dev = cuda.alloc_from(&unary_host).unwrap();
        let h_sel_dev = cuda.alloc_from(&h_sel_host).unwrap();
        let codebook_dev = cuda.alloc_bf16(codebook_bf16.len()).unwrap();
        codebook_dev.upload_u16(&cuda, &codebook_bf16).unwrap();
        let cand_ids_dev = cuda.alloc_i32(top_k).unwrap();
        cand_ids_dev.upload_i32(&cuda, &cand_ids_host).unwrap();

        // 1. Gather pred_vec on GPU from BF16 codebook -> F32, and test IndexedBf16.
        let pred_id_dev = cuda.alloc_i32(1).unwrap();
        pred_id_dev.upload_i32(&cuda, &[pred_id]).unwrap();
        let mut pred_vec_dev = cuda.alloc_f32(rank).unwrap();
        gather_codebook_rows_bf16(
            &cuda,
            &codebook_dev,
            &pred_id_dev,
            &mut pred_vec_dev,
            vocab,
            rank,
            1,
        )
        .unwrap();

        let mut out_scores = cuda.alloc_f32(top_k).unwrap();
        dflash_candidate_score(
            &cuda,
            &unary_dev,
            &pred_vec_dev,
            &h_sel_dev,
            DflashSuccessor::IndexedBf16 {
                codebook: &codebook_dev,
                cand_ids: &cand_ids_dev,
                vocab,
            },
            &mut out_scores,
            top_k,
            rank,
        )
        .unwrap();
        let mut got = vec![0.0f32; top_k];
        out_scores.download(&cuda, &mut got).unwrap();
        for j in 0..top_k {
            assert!(
                (f64::from(got[j]) - want[j]).abs() < 1e-4,
                "IndexedBf16 score mismatch at {j}: got={} want={}",
                got[j],
                want[j]
            );
        }

        // 2. Host-row gather + upload into DenseBf16 and DenseF32.
        let mut staging_bf16 = vec![0u16; top_k * rank];
        let mut succ_bf16_dev = cuda.alloc_bf16(top_k * rank).unwrap();
        upload_host_codebook_rows_bf16(
            &cuda,
            &codebook_bf16,
            vocab,
            rank,
            &cand_ids_host,
            &mut staging_bf16,
            &mut succ_bf16_dev,
        )
        .unwrap();
        dflash_candidate_score(
            &cuda,
            &unary_dev,
            &pred_vec_dev,
            &h_sel_dev,
            DflashSuccessor::DenseBf16 {
                succ: &succ_bf16_dev,
            },
            &mut out_scores,
            top_k,
            rank,
        )
        .unwrap();
        out_scores.download(&cuda, &mut got).unwrap();
        for j in 0..top_k {
            assert!((f64::from(got[j]) - want[j]).abs() < 1e-4);
        }

        let mut staging_f32 = vec![0.0f32; top_k * rank];
        let mut succ_f32_dev = cuda.alloc_f32(top_k * rank).unwrap();
        upload_host_codebook_rows_f32_from_bf16(
            &cuda,
            &codebook_bf16,
            vocab,
            rank,
            &cand_ids_host,
            &mut staging_f32,
            &mut succ_f32_dev,
        )
        .unwrap();
        dflash_candidate_score(
            &cuda,
            &unary_dev,
            &pred_vec_dev,
            &h_sel_dev,
            DflashSuccessor::DenseF32 {
                succ: &succ_f32_dev,
            },
            &mut out_scores,
            top_k,
            rank,
        )
        .unwrap();
        out_scores.download(&cuda, &mut got).unwrap();
        for j in 0..top_k {
            assert!((f64::from(got[j]) - want[j]).abs() < 1e-4);
        }

        // 3. GPU gather BF16->BF16 and host F32 codebook upload.
        let mut gathered_bf16 = cuda.alloc_bf16(top_k * rank).unwrap();
        gather_codebook_rows_bf16(
            &cuda,
            &codebook_dev,
            &cand_ids_dev,
            &mut gathered_bf16,
            vocab,
            rank,
            top_k,
        )
        .unwrap();
        let mut dl_bf16 = vec![0u16; top_k * rank];
        gathered_bf16.download_u16(&cuda, &mut dl_bf16).unwrap();
        assert_eq!(dl_bf16, staging_bf16);

        let codebook_f32: Vec<f32> = codebook_bf16.iter().map(|&b| mcf::bf16_to_f32(b)).collect();
        let mut succ_f32_from_f32 = cuda.alloc_f32(top_k * rank).unwrap();
        upload_host_codebook_rows_f32(
            &cuda,
            &codebook_f32,
            vocab,
            rank,
            &cand_ids_host,
            &mut staging_f32,
            &mut succ_f32_from_f32,
        )
        .unwrap();
        let mut dl_f32 = vec![0.0f32; top_k * rank];
        succ_f32_from_f32.download(&cuda, &mut dl_f32).unwrap();
        assert_eq!(dl_f32, staging_f32);
    }
}
