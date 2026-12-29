//! Safe wrappers for query-selected attention (QSA) indexer scoring,
//! Top-K block selection, and KV gather kernels.

use crate::ffi;
use crate::{Cuda, CudaError, DType, DeviceBuffer, check, count, dim};

/// Writes the current QSA compressed-key projection row into `tail[pos % ratio]`
/// and, whenever `(pos + 1) % ratio == 0`, averages `tail`, applies `k_norm` and
/// optional RoPE, and stores the compressed block into `blocks_out[pos / ratio]`.
///
/// When `step_meta` is `Some`, reads `pos` from `step_meta[1]` so a captured
/// graph steps across compression boundaries without re-capture.
#[allow(clippy::too_many_arguments)]
pub fn qsa_step_tail_compress(
    cuda: &Cuda,
    tail: &mut DeviceBuffer,
    blocks_out: &mut DeviceBuffer,
    qk: &DeviceBuffer,
    k_norm: &DeviceBuffer,
    inv_freq: Option<&DeviceBuffer>,
    pos: usize,
    step_meta: Option<&DeviceBuffer>,
    heads: usize,
    head_dim: usize,
    ratio: usize,
    rope_half: usize,
    rope_scale: f32,
    eps: f32,
    max_blocks: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaStepTailCompressF32";
    let qk_need = heads
        .checked_add(1)
        .and_then(|h| h.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "qk length overflows"))?;
    let tail_need = ratio
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "tail length overflows"))?;
    let blocks_need = max_blocks
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "blocks length overflows"))?;
    tail.require_len(tail_need, OP)?;
    blocks_out.require_len(blocks_need, OP)?;
    qk.require_len(qk_need, OP)?;
    k_norm.require_len(head_dim, OP)?;
    let inv_ptr = if rope_half > 0 {
        let freq = inv_freq.ok_or_else(|| CudaError::invalid(OP, "inv_freq is required"))?;
        freq.require_len(rope_half, OP)?;
        freq.f64_const(OP)?
    } else {
        std::ptr::null()
    };
    let pos_ptr = match step_meta {
        Some(meta) => meta.i32_const_at(OP, 1)?,
        None => std::ptr::null(),
    };
    let pos_c = count(OP, "pos", pos)?;
    let heads_c = count(OP, "heads", heads)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let ratio_c = dim(OP, "ratio", ratio)?;
    let half_c = count(OP, "rope_half", rope_half)?;
    let max_blocks_c = count(OP, "max_blocks", max_blocks)?;
    let tail_ptr = tail.f32_ptr(OP)?;
    let blocks_ptr = blocks_out.f32_ptr(OP)?;
    let qk_ptr = qk.f32_const(OP)?;
    let k_norm_ptr = k_norm.f32_const(OP)?;
    // SAFETY: `tail`, `blocks_out`, `qk`, `k_norm`, `inv_freq`, and optional
    // `step_meta` cover their validated shapes on a live stream.
    check(
        unsafe {
            ffi::mantleCudaQsaStepTailCompressF32(
                tail_ptr,
                blocks_ptr,
                qk_ptr,
                k_norm_ptr,
                inv_ptr,
                pos_ptr,
                pos_c,
                heads_c,
                head_dim_c,
                ratio_c,
                half_c,
                rope_scale,
                eps,
                max_blocks_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Averages `ratio` rows of `head_dim` values from `tail` into `out`.
pub fn qsa_average_tail(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    tail: &DeviceBuffer,
    ratio: usize,
    head_dim: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaAverageTailF32";
    let tail_need = ratio
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "ratio * head_dim overflows"))?;
    out.require_len(head_dim, OP)?;
    tail.require_len(tail_need, OP)?;
    let ratio_c = dim(OP, "ratio", ratio)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let out_ptr = out.f32_ptr(OP)?;
    let tail_ptr = tail.f32_const(OP)?;
    // SAFETY: `out` covers `head_dim` and `tail` covers `ratio * head_dim` on a live stream.
    check(
        unsafe {
            ffi::mantleCudaQsaAverageTailF32(out_ptr, tail_ptr, ratio_c, head_dim_c, cuda.stream)
        },
        OP,
    )
}

/// Scores `complete_blocks` compressed keys against `q[q_offset..]` and packs
/// `(ordered_score << 32) | !block_idx` sort keys for descending Top-K with
/// smaller-index tie breaking.
#[allow(clippy::too_many_arguments)]
pub fn qsa_score_blocks_u64_at(
    cuda: &Cuda,
    keys_out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    q_offset: usize,
    blocks: &DeviceBuffer,
    heads: usize,
    head_dim: usize,
    complete_blocks: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaScoreBlocksU64";
    let q_need = heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "heads * head_dim overflows"))?;
    let blocks_need = complete_blocks
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "complete_blocks * head_dim overflows"))?;
    keys_out.require_len(complete_blocks, OP)?;
    blocks.require_len(blocks_need, OP)?;
    let heads_c = dim(OP, "heads", heads)?;
    let head_dim_c = dim(OP, "head_dim", head_dim)?;
    let complete_c = dim(OP, "complete_blocks", complete_blocks)?;
    let keys_ptr = keys_out.u64_ptr(OP)?;
    let q_ptr = q.f32_const_at(OP, q_offset, q_need)?;
    let blocks_ptr = blocks.f32_const(OP)?;
    // SAFETY: `q[q_offset..]`, `blocks`, and `keys_out` cover their checked dimensions on a live stream.
    check(
        unsafe {
            ffi::mantleCudaQsaScoreBlocksU64(
                keys_ptr,
                q_ptr,
                blocks_ptr,
                heads_c,
                head_dim_c,
                complete_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Each output row holds its length, ascending block positions and causal tail.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_select_rows<'a>(
    cuda: &Cuda,
    keys: &mut DeviceBuffer,
    selected: &'a mut DeviceBuffer,
    q: &DeviceBuffer,
    q_offset: usize,
    blocks: &DeviceBuffer,
    rows: usize,
    start_pos: usize,
    heads: usize,
    head_dim: usize,
    keep: usize,
    ratio: usize,
) -> Result<crate::SelectedRows<'a>, CudaError> {
    const OP: &str = "mantleCudaQsaSelectRows";
    let overflow = || CudaError::invalid(OP, "sparse batch size overflows");
    let end = start_pos.checked_add(rows).ok_or_else(overflow)?;
    dim(OP, "end", end)?;
    let pitch = end.checked_div(ratio).ok_or_else(overflow)?;
    let stride = keep
        .checked_add(1)
        .and_then(|x| x.checked_mul(ratio))
        .ok_or_else(overflow)?;
    let q_len = rows
        .checked_mul(heads)
        .and_then(|x| x.checked_mul(head_dim))
        .ok_or_else(overflow)?;
    keys.require_len(rows.checked_mul(pitch).ok_or_else(overflow)?, OP)?;
    selected.require_len(rows.checked_mul(stride).ok_or_else(overflow)?, OP)?;
    blocks.require_len(pitch.checked_mul(head_dim).ok_or_else(overflow)?, OP)?;
    // SAFETY: the product checks cover the largest visible prefix and every output row.
    check(
        unsafe {
            ffi::mantleCudaQsaSelectRows(
                keys.u64_ptr(OP)?,
                selected.i32_ptr(OP)?,
                q.f32_const_at(OP, q_offset, q_len)?,
                blocks.f32_const(OP)?,
                dim(OP, "rows", rows)?,
                count(OP, "start_pos", start_pos)?,
                dim(OP, "heads", heads)?,
                dim(OP, "head_dim", head_dim)?,
                dim(OP, "keep", keep)?,
                dim(OP, "ratio", ratio)?,
                cuda.stream,
            )
        },
        OP,
    )?;
    Ok(crate::SelectedRows {
        positions: selected,
        rows,
        stride,
        dev_sel: None,
    })
}

/// Decode graph variant of [`qsa_score_blocks_u64_at`]: scores a capacity-wide
/// prefix with the valid count read from `step_meta[1]`, writing the zero
/// sentinel to blocks past it so a frozen-width Top-K never selects them.
#[allow(clippy::too_many_arguments)]
pub fn qsa_score_blocks_u64_dev(
    cuda: &Cuda,
    keys_out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    blocks: &DeviceBuffer,
    heads: usize,
    head_dim: usize,
    cap_blocks: usize,
    ratio: usize,
    step_meta: &DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaScoreBlocksU64Dev";
    let q_need = heads
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "heads * head_dim overflows"))?;
    keys_out.require_len(cap_blocks, OP)?;
    blocks.require_len(
        cap_blocks
            .checked_mul(head_dim)
            .ok_or_else(|| CudaError::invalid(OP, "cap_blocks * head_dim overflows"))?,
        OP,
    )?;
    q.require_len(q_need, OP)?;
    let pos_ptr = step_meta.i32_const_at(OP, 1)?;
    // SAFETY: `q`, `blocks` and `keys_out` cover their checked dimensions and
    // `step_meta[1]` is a live device position on the capture stream.
    check(
        unsafe {
            ffi::mantleCudaQsaScoreBlocksU64Dev(
                keys_out.u64_ptr(OP)?,
                q.f32_const(OP)?,
                blocks.f32_const(OP)?,
                dim(OP, "heads", heads)?,
                dim(OP, "head_dim", head_dim)?,
                count(OP, "cap_blocks", cap_blocks)?,
                dim(OP, "ratio", ratio)?,
                pos_ptr,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Decode graph variant of [`qsa_select_positions`]: Top-K over the capacity
/// prefix with counts read from `step_meta[1]`, so one captured launch sequence
/// stays correct as the position advances. The selected buffer must hold the
/// capacity bound `keep * ratio + ratio - 1`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_select_positions_dev(
    cuda: &Cuda,
    temp_storage: &mut DeviceBuffer,
    keys_in: &DeviceBuffer,
    topk_keys: &mut DeviceBuffer,
    kept_unsorted: &mut DeviceBuffer,
    kept_sorted: &mut DeviceBuffer,
    selected_pos: &mut DeviceBuffer,
    keep: usize,
    ratio: usize,
    cap_blocks: usize,
    step_meta: &DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaSelectPositionsDev";
    if cap_blocks <= keep {
        return Err(CudaError::invalid(
            OP,
            "cap_blocks must exceed keep when QSA selects sparse blocks",
        ));
    }
    let capacity = keep
        .checked_mul(ratio)
        .and_then(|x| x.checked_add(ratio - 1))
        .ok_or_else(|| CudaError::invalid(OP, "selection capacity overflows"))?;
    keys_in.require_len(cap_blocks, OP)?;
    topk_keys.require_len(keep, OP)?;
    kept_unsorted.require_len(keep, OP)?;
    kept_sorted.require_len(keep, OP)?;
    selected_pos.require_len(capacity, OP)?;

    let temp_bytes = temp_storage.byte_len();
    // SAFETY: all device buffers cover their checked ranges and `step_meta[1]`
    // is a live device position on the capture stream.
    check(
        unsafe {
            ffi::mantleCudaQsaSelectPositionsDev(
                temp_storage.u8_ptr(OP)?.cast(),
                temp_bytes,
                keys_in.u64_const(OP)?,
                topk_keys.u64_ptr(OP)?,
                kept_unsorted.i32_ptr(OP)?,
                kept_sorted.i32_ptr(OP)?,
                selected_pos.i32_ptr(OP)?,
                dim(OP, "keep", keep)?,
                dim(OP, "ratio", ratio)?,
                count(OP, "cap_blocks", cap_blocks)?,
                step_meta.i32_const_at(OP, 1)?,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Scores `complete_blocks` compressed keys against `q` and packs
/// `(ordered_score << 32) | !block_idx` sort keys for descending Top-K with
/// smaller-index tie breaking.
pub fn qsa_score_blocks_u64(
    cuda: &Cuda,
    keys_out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    blocks: &DeviceBuffer,
    heads: usize,
    head_dim: usize,
    complete_blocks: usize,
) -> Result<(), CudaError> {
    qsa_score_blocks_u64_at(
        cuda,
        keys_out,
        q,
        0,
        blocks,
        heads,
        head_dim,
        complete_blocks,
    )
}

/// Packs precomputed `f32` scores into `u64` Top-K keys for deterministic
/// tie-breaking checks.
pub fn qsa_pack_scores_u64(
    cuda: &Cuda,
    keys_out: &mut DeviceBuffer,
    scores: &DeviceBuffer,
    complete_blocks: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaPackScoresU64";
    keys_out.require_len(complete_blocks, OP)?;
    scores.require_len(complete_blocks, OP)?;
    let complete_c = dim(OP, "complete_blocks", complete_blocks)?;
    let keys_ptr = keys_out.u64_ptr(OP)?;
    let scores_ptr = scores.f32_const(OP)?;
    // SAFETY: `scores` and `keys_out` hold `complete_blocks` elements on a live stream.
    check(
        unsafe { ffi::mantleCudaQsaPackScoresU64(keys_ptr, scores_ptr, complete_c, cuda.stream) },
        OP,
    )
}

/// Returns the temporary device storage bytes required by [`qsa_select_positions`]
/// for any `complete_blocks` up to `max_blocks` and fixed `keep`.
pub fn qsa_topk_temp_bytes(max_blocks: usize, keep: usize) -> Result<usize, CudaError> {
    const OP: &str = "mantleCudaQsaTopKTempBytes";
    let max_blocks_c = dim(OP, "max_blocks", max_blocks)?;
    let keep_c = dim(OP, "keep", keep)?;
    let mut bytes = 0usize;
    // SAFETY: `bytes` is a valid stack pointer written synchronously by the CUB query.
    check(
        unsafe { ffi::mantleCudaQsaTopKTempBytes(max_blocks_c, keep_c, &raw mut bytes) },
        OP,
    )?;
    Ok(bytes)
}

/// Selects the top `keep` blocks from `keys_in[0..complete_blocks]`, sorts
/// those block indices ascending, expands them to token positions, and appends
/// the partial tail `[complete_blocks * ratio ..= pos]`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_select_positions(
    cuda: &Cuda,
    temp_storage: &mut DeviceBuffer,
    keys_in: &DeviceBuffer,
    topk_keys: &mut DeviceBuffer,
    kept_unsorted: &mut DeviceBuffer,
    kept_sorted: &mut DeviceBuffer,
    selected_pos: &mut DeviceBuffer,
    complete_blocks: usize,
    keep: usize,
    ratio: usize,
    pos: usize,
) -> Result<usize, CudaError> {
    const OP: &str = "mantleCudaQsaSelectPositions";
    if complete_blocks <= keep {
        return Err(CudaError::invalid(
            OP,
            "complete_blocks must exceed keep when QSA selects sparse blocks",
        ));
    }
    let prefix_len = keep
        .checked_mul(ratio)
        .ok_or_else(|| CudaError::invalid(OP, "keep * ratio overflows"))?;
    let complete_end = complete_blocks
        .checked_mul(ratio)
        .ok_or_else(|| CudaError::invalid(OP, "complete_blocks * ratio overflows"))?;
    if pos + 1 < complete_end {
        return Err(CudaError::invalid(
            OP,
            "pos predates complete_blocks * ratio",
        ));
    }
    let selected_len = prefix_len + (pos + 1 - complete_end);
    keys_in.require_len(complete_blocks, OP)?;
    topk_keys.require_len(keep, OP)?;
    kept_unsorted.require_len(keep, OP)?;
    kept_sorted.require_len(keep, OP)?;
    selected_pos.require_len(selected_len, OP)?;

    let complete_c = dim(OP, "complete_blocks", complete_blocks)?;
    let keep_c = dim(OP, "keep", keep)?;
    let ratio_c = dim(OP, "ratio", ratio)?;
    let pos_c = count(OP, "pos", pos)?;

    let temp_bytes = temp_storage.byte_len();
    let temp_ptr = temp_storage.u8_ptr(OP)?.cast();
    let keys_ptr = keys_in.u64_const(OP)?;
    let topk_ptr = topk_keys.u64_ptr(OP)?;
    let unsorted_ptr = kept_unsorted.i32_ptr(OP)?;
    let sorted_ptr = kept_sorted.i32_ptr(OP)?;
    let sel_ptr = selected_pos.i32_ptr(OP)?;

    // SAFETY: all device buffers cover their checked ranges and the stream is live.
    check(
        unsafe {
            ffi::mantleCudaQsaSelectPositions(
                temp_ptr,
                temp_bytes,
                keys_ptr,
                topk_ptr,
                unsorted_ptr,
                sorted_ptr,
                sel_ptr,
                complete_c,
                keep_c,
                ratio_c,
                pos_c,
                cuda.stream,
            )
        },
        OP,
    )?;
    Ok(selected_len)
}

/// Gathers `selected_len` F16 K/V rows indexed by `selected_pos` into dense
/// scratch KV buffers.
#[allow(clippy::too_many_arguments)]
pub fn gather_kv_f16(
    cuda: &Cuda,
    dst_k: &mut DeviceBuffer,
    dst_v: &mut DeviceBuffer,
    src_k: &DeviceBuffer,
    src_v: &DeviceBuffer,
    selected_pos: &DeviceBuffer,
    selected_len: usize,
    kv_stride: usize,
    src_cache_len: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGatherKvF16";
    for (buf, name) in [
        (&*dst_k, "dst_k"),
        (&*dst_v, "dst_v"),
        (src_k, "src_k"),
        (src_v, "src_v"),
    ] {
        if buf.dtype() != DType::F16 {
            return Err(CudaError::invalid(OP, format!("{name} must be F16")));
        }
    }
    let dst_need = selected_len
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "selected_len * kv_stride overflows"))?;
    let src_need = src_cache_len
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "src_cache_len * kv_stride overflows"))?;
    dst_k.require_len(dst_need, OP)?;
    dst_v.require_len(dst_need, OP)?;
    src_k.require_len(src_need, OP)?;
    src_v.require_len(src_need, OP)?;
    selected_pos.require_len(selected_len, OP)?;

    let len_c = dim(OP, "selected_len", selected_len)?;
    let stride_c = dim(OP, "kv_stride", kv_stride)?;
    let dk_ptr = dst_k.u16_ptr(OP)?;
    let dv_ptr = dst_v.u16_ptr(OP)?;
    let sk_ptr = src_k.u16_const(OP)?;
    let sv_ptr = src_v.u16_const(OP)?;
    let sel_ptr = selected_pos.i32_const(OP)?;

    // SAFETY: destination and source KV buffers cover their checked shapes on a live stream.
    check(
        unsafe {
            ffi::mantleCudaGatherKvF16(
                dk_ptr,
                dv_ptr,
                sk_ptr,
                sv_ptr,
                sel_ptr,
                len_c,
                stride_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Gathers `selected_len` Q8 K/V payload rows and their block scale rows indexed
/// by `selected_pos`.
#[allow(clippy::too_many_arguments)]
pub fn gather_kv_q8(
    cuda: &Cuda,
    dst_k: &mut DeviceBuffer,
    dst_k_scales: &mut DeviceBuffer,
    dst_v: &mut DeviceBuffer,
    dst_v_scales: &mut DeviceBuffer,
    src_k: &DeviceBuffer,
    src_k_scales: &DeviceBuffer,
    src_v: &DeviceBuffer,
    src_v_scales: &DeviceBuffer,
    selected_pos: &DeviceBuffer,
    selected_len: usize,
    kv_stride: usize,
    blocks_per_row: usize,
    src_cache_len: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaGatherKvQ8";
    let dst_need = selected_len
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "selected_len * kv_stride overflows"))?;
    let dst_sneed = selected_len
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(OP, "selected_len * blocks_per_row overflows"))?;
    let src_need = src_cache_len
        .checked_mul(kv_stride)
        .ok_or_else(|| CudaError::invalid(OP, "src_cache_len * kv_stride overflows"))?;
    let src_sneed = src_cache_len
        .checked_mul(blocks_per_row)
        .ok_or_else(|| CudaError::invalid(OP, "src_cache_len * blocks_per_row overflows"))?;
    dst_k.require_len(dst_need, OP)?;
    dst_v.require_len(dst_need, OP)?;
    src_k.require_len(src_need, OP)?;
    src_v.require_len(src_need, OP)?;
    dst_k_scales.require_len(dst_sneed, OP)?;
    dst_v_scales.require_len(dst_sneed, OP)?;
    src_k_scales.require_len(src_sneed, OP)?;
    src_v_scales.require_len(src_sneed, OP)?;
    selected_pos.require_len(selected_len, OP)?;

    let len_c = dim(OP, "selected_len", selected_len)?;
    let stride_c = dim(OP, "kv_stride", kv_stride)?;
    let bpr_c = dim(OP, "blocks_per_row", blocks_per_row)?;
    let dk_ptr = dst_k.i8_ptr(OP)?;
    let dv_ptr = dst_v.i8_ptr(OP)?;
    let dks_ptr = dst_k_scales.f32_ptr(OP)?;
    let dvs_ptr = dst_v_scales.f32_ptr(OP)?;
    let sk_ptr = src_k.i8_const(OP)?;
    let sv_ptr = src_v.i8_const(OP)?;
    let sks_ptr = src_k_scales.f32_const(OP)?;
    let svs_ptr = src_v_scales.f32_const(OP)?;
    let sel_ptr = selected_pos.i32_const(OP)?;

    // SAFETY: destination and source Q8 buffers and scales cover their checked shapes on a live stream.
    check(
        unsafe {
            ffi::mantleCudaGatherKvQ8(
                dk_ptr,
                dks_ptr,
                dv_ptr,
                dvs_ptr,
                sk_ptr,
                sks_ptr,
                sv_ptr,
                svs_ptr,
                sel_ptr,
                len_c,
                stride_c,
                bpr_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Parameters for batched QSA compressed-key block completion.
pub struct QsaCompressBatchArgs<'a> {
    pub blocks_out: &'a mut DeviceBuffer,
    pub qk_batch: &'a DeviceBuffer,
    pub tail: &'a DeviceBuffer,
    pub k_norm: &'a DeviceBuffer,
    pub inv_freq: &'a DeviceBuffer,
    pub start_pos: usize,
    pub n_rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ratio: usize,
    pub rope_half: usize,
    pub rope_scale: f32,
    pub eps: f32,
    pub max_blocks: usize,
}

/// Averages, RMSNorms, rotates, and writes every QSA compressed-key block
/// completed by `qk_batch[0..n_rows]` into `blocks_out` before `tail` is updated.
pub fn qsa_compress_blocks_batch(
    cuda: &Cuda,
    args: QsaCompressBatchArgs<'_>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaCompressBlocksBatchF32";
    let first_block = args.start_pos / args.ratio.max(1);
    let end_block = (args.start_pos + args.n_rows) / args.ratio.max(1);
    if end_block <= first_block {
        return Ok(());
    }
    let qk_stride = args
        .heads
        .checked_add(1)
        .and_then(|s| s.checked_mul(args.head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "qk_stride overflows"))?;
    let qk_need = args
        .n_rows
        .checked_mul(qk_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * qk_stride overflows"))?;
    let tail_need = args
        .ratio
        .checked_mul(args.head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "ratio * head_dim overflows"))?;
    let out_need = end_block
        .min(args.max_blocks)
        .checked_mul(args.head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "blocks_out size overflows"))?;
    args.blocks_out.require_len(out_need, OP)?;
    args.qk_batch.require_len(qk_need, OP)?;
    args.tail.require_len(tail_need, OP)?;
    args.k_norm.require_len(args.head_dim, OP)?;
    let inv_ptr = if args.rope_half > 0 {
        args.inv_freq.require_len(args.rope_half, OP)?;
        args.inv_freq.f64_const(OP)?
    } else {
        std::ptr::null()
    };
    let start_c = count(OP, "start_pos", args.start_pos)?;
    let rows_c = dim(OP, "n_rows", args.n_rows)?;
    let heads_c = dim(OP, "heads", args.heads)?;
    let hd_c = dim(OP, "head_dim", args.head_dim)?;
    let ratio_c = dim(OP, "ratio", args.ratio)?;
    let rope_c = count(OP, "rope_half", args.rope_half)?;
    let max_blocks_c = count(OP, "max_blocks", args.max_blocks)?;
    let blocks_ptr = args.blocks_out.f32_ptr(OP)?;
    let qk_ptr = args.qk_batch.f32_const(OP)?;
    let tail_ptr = args.tail.f32_const(OP)?;
    let kn_ptr = args.k_norm.f32_const(OP)?;
    // SAFETY: buffers cover all checked ranges on a live stream.
    check(
        unsafe {
            ffi::mantleCudaQsaCompressBlocksBatchF32(
                blocks_ptr,
                qk_ptr,
                tail_ptr,
                kn_ptr,
                inv_ptr,
                start_c,
                rows_c,
                heads_c,
                hd_c,
                ratio_c,
                rope_c,
                args.rope_scale,
                args.eps,
                max_blocks_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Captures the exact post-step `qsa_tail` ring after each of the `n_rows`
/// rows starting at `start_pos` into `tail_snaps` (`[n_rows, ratio, head_dim]`
/// f32). Must run before `qsa_update_tail_batch` mutates `tail`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_snapshot_tail_batch(
    cuda: &Cuda,
    tail_snaps: &mut DeviceBuffer,
    tail: &DeviceBuffer,
    qk_batch: &DeviceBuffer,
    start_pos: usize,
    n_rows: usize,
    heads: usize,
    head_dim: usize,
    ratio: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaSnapshotTailBatchF32";
    if n_rows == 0 {
        return Ok(());
    }
    let tail_need = ratio
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "ratio * head_dim overflows"))?;
    let snap_need = n_rows
        .checked_mul(tail_need)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * ratio * head_dim overflows"))?;
    let qk_stride = heads
        .checked_add(1)
        .and_then(|s| s.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "qk_stride overflows"))?;
    let qk_need = n_rows
        .checked_mul(qk_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * qk_stride overflows"))?;
    tail_snaps.require_len(snap_need, OP)?;
    tail.require_len(tail_need, OP)?;
    qk_batch.require_len(qk_need, OP)?;
    let start_c = count(OP, "start_pos", start_pos)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let heads_c = dim(OP, "heads", heads)?;
    let hd_c = dim(OP, "head_dim", head_dim)?;
    let ratio_c = dim(OP, "ratio", ratio)?;
    let snaps_ptr = tail_snaps.f32_ptr(OP)?;
    let tail_ptr = tail.f32_const(OP)?;
    let qk_ptr = qk_batch.f32_const(OP)?;
    // SAFETY: all buffers cover their checked ranges on a live stream.
    check(
        unsafe {
            ffi::mantleCudaQsaSnapshotTailBatchF32(
                snaps_ptr,
                tail_ptr,
                qk_ptr,
                start_c,
                rows_c,
                heads_c,
                hd_c,
                ratio_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Copies the trailing incomplete-block raw indexer keys from `qk_batch` into
/// `tail` after `qsa_compress_blocks_batch` has read the prior tail.
#[allow(clippy::too_many_arguments)]
pub fn qsa_update_tail_batch(
    cuda: &Cuda,
    tail: &mut DeviceBuffer,
    qk_batch: &DeviceBuffer,
    start_pos: usize,
    n_rows: usize,
    heads: usize,
    head_dim: usize,
    ratio: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaUpdateTailBatchF32";
    let end_pos = start_pos
        .checked_add(n_rows)
        .ok_or_else(|| CudaError::invalid(OP, "start_pos + n_rows overflows"))?;
    let end_block = end_pos / ratio.max(1);
    let first_tail_pos = start_pos.max(end_block * ratio);
    if first_tail_pos >= end_pos {
        return Ok(());
    }
    let qk_stride = heads
        .checked_add(1)
        .and_then(|s| s.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "qk_stride overflows"))?;
    let qk_need = n_rows
        .checked_mul(qk_stride)
        .ok_or_else(|| CudaError::invalid(OP, "n_rows * qk_stride overflows"))?;
    let tail_need = ratio
        .checked_mul(head_dim)
        .ok_or_else(|| CudaError::invalid(OP, "ratio * head_dim overflows"))?;
    tail.require_len(tail_need, OP)?;
    qk_batch.require_len(qk_need, OP)?;
    let start_c = count(OP, "start_pos", start_pos)?;
    let rows_c = dim(OP, "n_rows", n_rows)?;
    let heads_c = dim(OP, "heads", heads)?;
    let hd_c = dim(OP, "head_dim", head_dim)?;
    let ratio_c = dim(OP, "ratio", ratio)?;
    let tail_ptr = tail.f32_ptr(OP)?;
    let qk_ptr = qk_batch.f32_const(OP)?;
    // SAFETY: `tail` and `qk_batch` cover all checked ranges on a live stream.
    check(
        unsafe {
            ffi::mantleCudaQsaUpdateTailBatchF32(
                tail_ptr,
                qk_ptr,
                start_c,
                rows_c,
                heads_c,
                hd_c,
                ratio_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Extracts, RMSNorms, and applies partial RoPE to QSA queries for rows
/// `row_offset..row_offset + out_rows` of `qk_batch`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_prep_queries_batch(
    cuda: &Cuda,
    q_out: &mut DeviceBuffer,
    qk_batch: &DeviceBuffer,
    q_norm: &DeviceBuffer,
    inv_freq: &DeviceBuffer,
    start_pos: usize,
    row_offset: usize,
    out_rows: usize,
    heads: usize,
    head_dim: usize,
    rope_half: usize,
    rope_scale: f32,
    eps: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaQsaPrepQueriesBatchF32";
    if out_rows == 0 {
        return Ok(());
    }
    let total_rows = row_offset
        .checked_add(out_rows)
        .ok_or_else(|| CudaError::invalid(OP, "row_offset + out_rows overflows"))?;
    let qk_stride = heads
        .checked_add(1)
        .and_then(|s| s.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "qk_stride overflows"))?;
    let qk_need = total_rows
        .checked_mul(qk_stride)
        .ok_or_else(|| CudaError::invalid(OP, "rows * qk_stride overflows"))?;
    let out_need = out_rows
        .checked_mul(heads)
        .and_then(|s| s.checked_mul(head_dim))
        .ok_or_else(|| CudaError::invalid(OP, "out_rows * heads * head_dim overflows"))?;
    q_out.require_len(out_need, OP)?;
    qk_batch.require_len(qk_need, OP)?;
    q_norm.require_len(head_dim, OP)?;
    let inv_ptr = if rope_half > 0 {
        inv_freq.require_len(rope_half, OP)?;
        inv_freq.f64_const(OP)?
    } else {
        std::ptr::null()
    };
    let start_c = count(OP, "start_pos", start_pos)?;
    let off_c = count(OP, "row_offset", row_offset)?;
    let out_rows_c = dim(OP, "out_rows", out_rows)?;
    let heads_c = dim(OP, "heads", heads)?;
    let hd_c = dim(OP, "head_dim", head_dim)?;
    let rope_c = count(OP, "rope_half", rope_half)?;
    let q_out_ptr = q_out.f32_ptr(OP)?;
    let qk_ptr = qk_batch.f32_const(OP)?;
    let qn_ptr = q_norm.f32_const(OP)?;
    // SAFETY: `q_out`, `qk_batch`, `q_norm`, and `inv_freq` cover checked ranges.
    check(
        unsafe {
            ffi::mantleCudaQsaPrepQueriesBatchF32(
                q_out_ptr,
                qk_ptr,
                qn_ptr,
                inv_ptr,
                start_c,
                off_c,
                out_rows_c,
                heads_c,
                hd_c,
                rope_c,
                rope_scale,
                eps,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_rows_match_decode_keys_across_ties_and_partial_blocks() {
        let Ok(cuda) = Cuda::new() else { return };
        let (heads, dim, keep, ratio, rows) = (2, 128, 512, 4, 9);
        let start = 1025 * ratio - 1;
        let pitch = (start + rows) / ratio;
        let width = heads * dim;
        let stride = (keep + 1) * ratio;
        let mut queries = (0..(rows + 1) * width)
            .map(|i| ((i * 43 % 157) as f32 - 77.0) / 53.0)
            .collect::<Vec<_>>();
        // Every block ties in the first row. The offset skips a nonzero query.
        queries[width..2 * width].fill(0.0);
        let q = cuda.alloc_from(&queries).unwrap();
        let blocks = cuda
            .alloc_from(
                &(0..pitch * dim)
                    .map(|i| ((i * 29 % 1531) as f32 - 761.0) / 211.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut keys = cuda.alloc_u64(rows * pitch).unwrap();
        let mut out = cuda.alloc_i32(rows * stride).unwrap();
        qsa_select_rows(
            &cuda, &mut keys, &mut out, &q, width, &blocks, rows, start, heads, dim, keep, ratio,
        )
        .unwrap();
        let mut got = vec![0; rows * stride];
        out.download_i32(&cuda, &mut got).unwrap();
        let mut single = cuda.alloc_u64(pitch).unwrap();
        let mut scores = vec![0; pitch];
        for (r, row) in got.chunks_exact(stride).enumerate() {
            let end = start + r + 1;
            let complete = end / ratio;
            qsa_score_blocks_u64_at(
                &cuda,
                &mut single,
                &q,
                (r + 1) * width,
                &blocks,
                heads,
                dim,
                complete,
            )
            .unwrap();
            single.download_u64(&cuda, &mut scores).unwrap();
            let mut ids: Vec<_> = (0..complete).collect();
            ids.sort_unstable_by_key(|&i| std::cmp::Reverse(scores[i]));
            ids.truncate(keep);
            ids.sort_unstable();
            let want: Vec<_> = ids
                .into_iter()
                .flat_map(|i| i * ratio..(i + 1) * ratio)
                .chain(complete * ratio..end)
                .map(|i| i as i32)
                .collect();
            assert_eq!(row[0] as usize, want.len());
            assert_eq!(&row[1..=want.len()], want, "row {r}");
        }
        assert_eq!(got[keep * ratio], (keep * ratio - 1) as i32);
    }

    #[test]
    fn dev_position_selection_matches_host_sized_selection_across_positions() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // keep=2, ratio=4, capacity 10 blocks; sweep positions across compression
        // boundaries so the device-count path meets every tail phase.
        let keep = 2usize;
        let ratio = 4usize;
        let cap = 10usize;
        let head_dim = 16usize;
        let heads = 2usize;
        let q_host: Vec<f32> = (0..heads * head_dim)
            .map(|i| ((i as f32) * 0.37).sin() * 0.5)
            .collect();
        let blocks_host: Vec<f32> = (0..cap * head_dim)
            .map(|i| ((i as f32) * 0.19).cos() * 0.8)
            .collect();
        let q_dev = cuda.alloc_from(&q_host).expect("q");
        let blocks_dev = cuda.alloc_from(&blocks_host).expect("blocks");
        let capacity = keep * ratio + ratio - 1;

        let mut dev_keys = cuda.alloc_u64(cap).expect("dev keys");
        let mut dev_topk = cuda.alloc_u64(keep).expect("dev topk");
        let mut dev_unsorted = cuda.alloc_i32(keep).expect("dev unsorted");
        let mut dev_sorted = cuda.alloc_i32(keep).expect("dev sorted");
        let mut dev_selected = cuda.alloc_i32(capacity).expect("dev selected");
        let mut host_keys = cuda.alloc_u64(cap).expect("host keys");
        let mut host_topk = cuda.alloc_u64(keep).expect("host topk");
        let mut host_unsorted = cuda.alloc_i32(keep).expect("host unsorted");
        let mut host_sorted = cuda.alloc_i32(keep).expect("host sorted");
        let mut host_selected = cuda.alloc_i32(capacity).expect("host selected");
        let temp_bytes = qsa_topk_temp_bytes(cap, keep).expect("temp bytes");
        let mut dev_temp = cuda.alloc_u8(temp_bytes).expect("dev temp");
        let mut host_temp = cuda.alloc_u8(temp_bytes).expect("host temp");
        let meta = cuda.alloc_i32(2).expect("meta");

        for pos in [
            (keep + 1) * ratio,     // first sparse position
            (keep + 1) * ratio + 1, // tail phase 1
            (keep + 2) * ratio - 1, // last position of block keep+1
            (keep + 2) * ratio,     // compression boundary crossing
            cap * ratio - 4,
            cap * ratio - 1, // deepest sparse position within capacity
        ] {
            let complete = (pos + 1) / ratio;
            assert!(complete > keep && complete <= cap);
            meta.upload_i32(&cuda, &[0, pos as i32])
                .expect("upload pos");

            qsa_score_blocks_u64_dev(
                &cuda,
                &mut dev_keys,
                &q_dev,
                &blocks_dev,
                heads,
                head_dim,
                cap,
                ratio,
                &meta,
            )
            .expect("dev score");
            qsa_select_positions_dev(
                &cuda,
                &mut dev_temp,
                &dev_keys,
                &mut dev_topk,
                &mut dev_unsorted,
                &mut dev_sorted,
                &mut dev_selected,
                keep,
                ratio,
                cap,
                &meta,
            )
            .expect("dev select");

            // The host-sized reference scores exactly `complete` blocks.
            qsa_score_blocks_u64_at(
                &cuda,
                &mut host_keys,
                &q_dev,
                0,
                &blocks_dev,
                heads,
                head_dim,
                complete,
            )
            .expect("host score");
            let host_len = qsa_select_positions(
                &cuda,
                &mut host_temp,
                &host_keys,
                &mut host_topk,
                &mut host_unsorted,
                &mut host_sorted,
                &mut host_selected,
                complete,
                keep,
                ratio,
                pos,
            )
            .expect("host select");

            // The valid key prefix must match bit-for-bit; beyond it the device
            // kernel writes the zero sentinel so a frozen-width Top-K ignores it.
            let mut dev_key_words = vec![0u64; cap];
            dev_keys
                .download_u64(&cuda, &mut dev_key_words)
                .expect("dl keys");
            assert!(
                dev_key_words[complete..].iter().all(|&w| w == 0),
                "pos {pos}"
            );

            let want_len = keep * ratio + (pos + 1 - complete * ratio);
            assert_eq!(host_len, want_len);
            let mut dev_got = vec![0i32; capacity];
            dev_selected
                .download_i32(&cuda, &mut dev_got)
                .expect("dl sel");
            let mut host_got = vec![0i32; capacity];
            host_selected
                .download_i32(&cuda, &mut host_got)
                .expect("dl host sel");
            assert_eq!(dev_got[..want_len], host_got[..want_len], "pos {pos}");
        }
    }

    #[test]
    fn captured_selection_replay_tracks_device_position_without_recapture() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // One capture must stay correct while the position advances across
        // compression boundaries: replay at each new position and compare with
        // the host-sized selection at that same position.
        let keep = 2usize;
        let ratio = 4usize;
        let cap = 10usize;
        let head_dim = 16usize;
        let heads = 2usize;
        let q_host: Vec<f32> = (0..heads * head_dim)
            .map(|i| ((i as f32) * 0.41).sin() * 0.5)
            .collect();
        let blocks_host: Vec<f32> = (0..cap * head_dim)
            .map(|i| ((i as f32) * 0.23).cos() * 0.8)
            .collect();
        let q_dev = cuda.alloc_from(&q_host).expect("q");
        let blocks_dev = cuda.alloc_from(&blocks_host).expect("blocks");
        let capacity = keep * ratio + ratio - 1;

        let mut keys = cuda.alloc_u64(cap).expect("keys");
        let mut topk_keys = cuda.alloc_u64(keep).expect("topk_keys");
        let mut kept_unsorted = cuda.alloc_i32(keep).expect("unsorted");
        let mut kept_sorted = cuda.alloc_i32(keep).expect("sorted");
        let mut selected_pos = cuda.alloc_i32(capacity).expect("selected");
        let temp_bytes = qsa_topk_temp_bytes(cap, keep).expect("temp bytes");
        let mut temp_storage = cuda.alloc_u8(temp_bytes).expect("temp");
        let meta = cuda.alloc_i32(2).expect("meta");

        let first_sparse = (keep + 1) * ratio;
        meta.upload_i32(&cuda, &[0, first_sparse as i32])
            .expect("warm pos");
        let mut step = |cuda: &Cuda| -> Result<(), crate::CudaError> {
            qsa_score_blocks_u64_dev(
                cuda,
                &mut keys,
                &q_dev,
                &blocks_dev,
                heads,
                head_dim,
                cap,
                ratio,
                &meta,
            )?;
            qsa_select_positions_dev(
                cuda,
                &mut temp_storage,
                &keys,
                &mut topk_keys,
                &mut kept_unsorted,
                &mut kept_sorted,
                &mut selected_pos,
                keep,
                ratio,
                cap,
                &meta,
            )
        };
        // Production pattern: warm the sequence directly, capture without a
        // second warm run, then launch the executable for live positions.
        step(&cuda).expect("warm step");
        let exec = crate::graph::capture_graph_no_warmup(&cuda, &mut step)
            .expect("capture selection chain");

        let mut host_keys = cuda.alloc_u64(cap).expect("host keys");
        let mut host_topk = cuda.alloc_u64(keep).expect("host topk");
        let mut host_unsorted = cuda.alloc_i32(keep).expect("host unsorted");
        let mut host_sorted = cuda.alloc_i32(keep).expect("host sorted");
        let mut host_selected = cuda.alloc_i32(capacity).expect("host selected");
        let mut host_temp = cuda.alloc_u8(temp_bytes).expect("host temp");

        for pos in [
            first_sparse,
            first_sparse + 1,
            (keep + 2) * ratio - 1,
            (keep + 2) * ratio,
            cap * ratio - 3,
            cap * ratio - 1,
        ] {
            let complete = (pos + 1) / ratio;
            assert!(complete > keep && complete <= cap);
            meta.upload_i32(&cuda, &[0, pos as i32])
                .expect("upload pos");
            exec.launch(&cuda).expect("replay");

            qsa_score_blocks_u64_at(
                &cuda,
                &mut host_keys,
                &q_dev,
                0,
                &blocks_dev,
                heads,
                head_dim,
                complete,
            )
            .expect("host score");
            let host_len = qsa_select_positions(
                &cuda,
                &mut host_temp,
                &host_keys,
                &mut host_topk,
                &mut host_unsorted,
                &mut host_sorted,
                &mut host_selected,
                complete,
                keep,
                ratio,
                pos,
            )
            .expect("host select");

            let want_len = keep * ratio + (pos + 1 - complete * ratio);
            assert_eq!(host_len, want_len, "pos {pos}");
            let mut got = vec![0i32; capacity];
            selected_pos
                .download_i32(&cuda, &mut got)
                .expect("dl replayed");
            let mut want = vec![0i32; capacity];
            host_selected
                .download_i32(&cuda, &mut want)
                .expect("dl host");
            assert_eq!(got[..want_len], want[..want_len], "replay at pos {pos}");
        }
    }

    #[test]
    fn crafted_scores_tie_break_earlier_block_and_sort_positions_ascending() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // 6 complete blocks with keep = 2, ratio = 4, pos = 25 (partial tail 24..=25).
        // Blocks 1 and 3 tie at +2.5: smaller block index 1 must beat 3.
        // Block 4 scores +3.0 (highest), block 2 scores -1.0, block 0 scores 0.0, block 5 scores +2.5.
        let scores = [0.0f32, 2.5, -1.0, 2.5, 3.0, 2.5];
        let complete = scores.len();
        let keep = 2;
        let ratio = 4;
        let pos = 25;

        let mut scored: Vec<(f32, usize)> = scores.iter().copied().zip(0..complete).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut expected_blocks: Vec<usize> = scored[..keep].iter().map(|&(_, b)| b).collect();
        expected_blocks.sort_unstable();
        let mut expected_pos: Vec<i32> = Vec::new();
        for b in expected_blocks {
            expected_pos.extend((b * ratio..(b + 1) * ratio).map(|p| p as i32));
        }
        expected_pos.extend((complete * ratio..=pos).map(|p| p as i32));
        assert_eq!(expected_pos, vec![4, 5, 6, 7, 16, 17, 18, 19, 24, 25]);

        let scores_dev = cuda.alloc_from(&scores).expect("scores");
        let mut keys_in = cuda.alloc_u64(complete).expect("keys_in");
        let mut topk_keys = cuda.alloc_u64(keep).expect("topk_keys");
        let mut kept_unsorted = cuda.alloc_i32(keep).expect("unsorted");
        let mut kept_sorted = cuda.alloc_i32(keep).expect("sorted");
        let mut selected_pos = cuda.alloc_i32(expected_pos.len()).expect("selected_pos");
        let temp_bytes = qsa_topk_temp_bytes(complete, keep).expect("temp_bytes");
        let mut temp_storage = cuda.alloc_u8(temp_bytes).expect("temp_storage");

        qsa_pack_scores_u64(&cuda, &mut keys_in, &scores_dev, complete).expect("pack");
        let len = qsa_select_positions(
            &cuda,
            &mut temp_storage,
            &keys_in,
            &mut topk_keys,
            &mut kept_unsorted,
            &mut kept_sorted,
            &mut selected_pos,
            complete,
            keep,
            ratio,
            pos,
        )
        .expect("select");
        assert_eq!(len, expected_pos.len());

        let mut got = vec![0i32; len];
        selected_pos
            .download_i32(&cuda, &mut got)
            .expect("download");
        assert_eq!(got, expected_pos);
    }

    #[test]
    fn score_blocks_average_tail_and_gather_kv_match_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let ratio = 4;
        let head_dim = 16;
        let heads = 2;
        let keep = 2;

        // Average tail check.
        let tail_host: Vec<f32> = (0..ratio * head_dim)
            .map(|i| (i as f32) * 0.25 - 2.0)
            .collect();
        let tail_dev = cuda.alloc_from(&tail_host).expect("tail");
        let mut avg_dev = cuda.alloc_f32(head_dim).expect("avg");
        qsa_average_tail(&cuda, &mut avg_dev, &tail_dev, ratio, head_dim).expect("avg_tail");
        let mut avg_got = vec![0.0f32; head_dim];
        avg_dev.download(&cuda, &mut avg_got).expect("dl");
        for d in 0..head_dim {
            let expected: f32 =
                (0..ratio).map(|r| tail_host[r * head_dim + d]).sum::<f32>() / ratio as f32;
            assert!((avg_got[d] - expected).abs() < 1e-6);
        }

        // Score blocks + select check matching CPU dot.max(0.0).sum() / sqrt(head_dim).
        let complete = 5;
        let q_host: Vec<f32> = (0..heads * head_dim)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        let blocks_host: Vec<f32> = (0..complete * head_dim)
            .map(|i| ((i as f32 * 0.19).cos()) * 0.8)
            .collect();
        let norm = (head_dim as f32).sqrt();
        let mut scored: Vec<(f32, usize)> = blocks_host
            .chunks_exact(head_dim)
            .enumerate()
            .map(|(b, key)| {
                let s: f32 = q_host
                    .chunks_exact(head_dim)
                    .map(|qh| qh.iter().zip(key).map(|(a, x)| a * x).sum::<f32>().max(0.0))
                    .sum();
                (s / norm, b)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut kept: Vec<usize> = scored[..keep].iter().map(|&(_, b)| b).collect();
        kept.sort_unstable();
        let pos = complete * ratio; // 1 partial token at 20
        let mut expected_pos: Vec<i32> = kept
            .iter()
            .flat_map(|&b| (b * ratio..(b + 1) * ratio).map(|p| p as i32))
            .collect();
        expected_pos.push((complete * ratio) as i32);

        let q_dev = cuda.alloc_from(&q_host).expect("q");
        let blocks_dev = cuda.alloc_from(&blocks_host).expect("blocks");
        let mut keys_in = cuda.alloc_u64(complete).expect("keys_in");
        let mut topk_keys = cuda.alloc_u64(keep).expect("topk");
        let mut kept_unsorted = cuda.alloc_i32(keep).expect("unsorted");
        let mut kept_sorted = cuda.alloc_i32(keep).expect("sorted");
        let mut selected_pos = cuda.alloc_i32(expected_pos.len()).expect("sel");
        let temp_bytes = qsa_topk_temp_bytes(complete, keep).expect("temp");
        let mut temp_storage = cuda.alloc_u8(temp_bytes).expect("tmp");

        qsa_score_blocks_u64(
            &cuda,
            &mut keys_in,
            &q_dev,
            &blocks_dev,
            heads,
            head_dim,
            complete,
        )
        .expect("score");
        qsa_select_positions(
            &cuda,
            &mut temp_storage,
            &keys_in,
            &mut topk_keys,
            &mut kept_unsorted,
            &mut kept_sorted,
            &mut selected_pos,
            complete,
            keep,
            ratio,
            pos,
        )
        .expect("select");
        let mut got_pos = vec![0i32; expected_pos.len()];
        selected_pos.download_i32(&cuda, &mut got_pos).expect("dl");
        assert_eq!(got_pos, expected_pos);

        // Gather F16 & Q8 rows.
        let kv_stride = 64;
        let src_len = pos + 1;
        let sel_len = expected_pos.len();
        let src_k_f16: Vec<u16> = (0..src_len * kv_stride)
            .map(|i| (i as u16) ^ 0x1234)
            .collect();
        let src_v_f16: Vec<u16> = (0..src_len * kv_stride)
            .map(|i| (i as u16) ^ 0x5678)
            .collect();
        let src_k_dev = cuda.alloc_f16(src_len * kv_stride).expect("sk");
        src_k_dev.upload_u16(&cuda, &src_k_f16).expect("up");
        let src_v_dev = cuda.alloc_f16(src_len * kv_stride).expect("sv");
        src_v_dev.upload_u16(&cuda, &src_v_f16).expect("up");
        let mut dst_k_dev = cuda.alloc_f16(sel_len * kv_stride).expect("dk");
        let mut dst_v_dev = cuda.alloc_f16(sel_len * kv_stride).expect("dv");
        gather_kv_f16(
            &cuda,
            &mut dst_k_dev,
            &mut dst_v_dev,
            &src_k_dev,
            &src_v_dev,
            &selected_pos,
            sel_len,
            kv_stride,
            src_len,
        )
        .expect("gather_f16");
        let mut got_k = vec![0u16; sel_len * kv_stride];
        let mut got_v = vec![0u16; sel_len * kv_stride];
        dst_k_dev.download_u16(&cuda, &mut got_k).expect("dl");
        dst_v_dev.download_u16(&cuda, &mut got_v).expect("dl");
        for (row, &p) in expected_pos.iter().enumerate() {
            let s = p as usize * kv_stride;
            let d = row * kv_stride;
            assert_eq!(&got_k[d..d + kv_stride], &src_k_f16[s..s + kv_stride]);
            assert_eq!(&got_v[d..d + kv_stride], &src_v_f16[s..s + kv_stride]);
        }

        let bpr = kv_stride / 32;
        let src_kq8: Vec<i8> = (0..src_len * kv_stride)
            .map(|i| (i % 120) as i8 - 60)
            .collect();
        let src_vq8: Vec<i8> = (0..src_len * kv_stride)
            .map(|i| 50 - (i % 100) as i8)
            .collect();
        let src_ksc: Vec<f32> = (0..src_len * bpr)
            .map(|i| 0.1 + (i as f32) * 0.01)
            .collect();
        let src_vsc: Vec<f32> = (0..src_len * bpr)
            .map(|i| 0.2 + (i as f32) * 0.02)
            .collect();
        let skq = cuda.alloc_i8(src_kq8.len()).expect("skq");
        skq.upload_i8(&cuda, &src_kq8).expect("up");
        let svq = cuda.alloc_i8(src_vq8.len()).expect("svq");
        svq.upload_i8(&cuda, &src_vq8).expect("up");
        let sks = cuda.alloc_from(&src_ksc).expect("sks");
        let svs = cuda.alloc_from(&src_vsc).expect("svs");
        let mut dkq = cuda.alloc_i8(sel_len * kv_stride).expect("dkq");
        let mut dvq = cuda.alloc_i8(sel_len * kv_stride).expect("dvq");
        let mut dks = cuda.alloc_f32(sel_len * bpr).expect("dks");
        let mut dvs = cuda.alloc_f32(sel_len * bpr).expect("dvs");
        gather_kv_q8(
            &cuda,
            &mut dkq,
            &mut dks,
            &mut dvq,
            &mut dvs,
            &skq,
            &sks,
            &svq,
            &svs,
            &selected_pos,
            sel_len,
            kv_stride,
            bpr,
            src_len,
        )
        .expect("gather_q8");
        let mut got_kq = vec![0i8; sel_len * kv_stride];
        let mut got_vq = vec![0i8; sel_len * kv_stride];
        let mut got_ks = vec![0.0f32; sel_len * bpr];
        let mut got_vs = vec![0.0f32; sel_len * bpr];
        dkq.download_i8(&cuda, &mut got_kq).expect("dl");
        dvq.download_i8(&cuda, &mut got_vq).expect("dl");
        dks.download(&cuda, &mut got_ks).expect("dl");
        dvs.download(&cuda, &mut got_vs).expect("dl");
        for (row, &p) in expected_pos.iter().enumerate() {
            let p = p as usize;
            assert_eq!(
                &got_kq[row * kv_stride..(row + 1) * kv_stride],
                &src_kq8[p * kv_stride..(p + 1) * kv_stride]
            );
            assert_eq!(
                &got_vq[row * kv_stride..(row + 1) * kv_stride],
                &src_vq8[p * kv_stride..(p + 1) * kv_stride]
            );
            assert_eq!(
                &got_ks[row * bpr..(row + 1) * bpr],
                &src_ksc[p * bpr..(p + 1) * bpr]
            );
            assert_eq!(
                &got_vs[row * bpr..(row + 1) * bpr],
                &src_vsc[p * bpr..(p + 1) * bpr]
            );
        }
    }

    #[test]
    fn batch_block_compression_tail_update_and_queries_match_single_step() {
        use crate::fused::{QkPrep, QkSide};

        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let heads = 4usize;
        let head_dim = 64usize;
        let ratio = 4usize;
        let max_blocks = 12usize;
        let n_total = 17usize;
        let eps = 1e-6f32;
        let qk_stride = (heads + 1) * head_dim;

        let qk_all: Vec<f32> = (0..n_total * qk_stride)
            .map(|i| ((i * 19 % 53) as f32 - 26.0) * 0.04)
            .collect();
        let q_norm: Vec<f32> = (0..head_dim)
            .map(|i| 0.9 + (i % 11) as f32 * 0.02)
            .collect();
        let k_norm: Vec<f32> = (0..head_dim).map(|i| 1.1 - (i % 9) as f32 * 0.02).collect();
        let d_qn = cuda.alloc_from(&q_norm).expect("qn");
        let d_kn = cuda.alloc_from(&k_norm).expect("kn");

        for rope_half in [0usize, 16usize] {
            let inv_freq: Vec<f64> = (0..rope_half.max(1))
                .map(|i| 1.0 / 10000.0f64.powf(i as f64 / rope_half.max(1) as f64))
                .collect();
            let d_inv = cuda.alloc_f64(inv_freq.len()).expect("inv");
            d_inv.upload_f64(&cuda, &inv_freq).expect("up_inv");

            let ref_tail = cuda
                .alloc_from(&vec![0.0f32; ratio * head_dim])
                .expect("rtail");
            let ref_blocks = cuda
                .alloc_from(&vec![0.0f32; max_blocks * head_dim])
                .expect("rblk");
            let d_row_qk = cuda.alloc_f32(qk_stride).expect("rqk");
            let mut d_row_q = cuda.alloc_f32(heads * head_dim).expect("rq");
            let mut d_avg = cuda.alloc_f32(head_dim).expect("avg");
            let mut d_knormed = cuda.alloc_f32(head_dim).expect("kn");
            let mut ref_q_all = vec![0.0f32; n_total * heads * head_dim];

            for pos in 0..n_total {
                d_row_qk
                    .upload(&cuda, &qk_all[pos * qk_stride..(pos + 1) * qk_stride])
                    .expect("up");
                let slot = pos % ratio;
                ref_tail
                    .copy_device_range(
                        &cuda,
                        &ref_tail,
                        slot * head_dim,
                        &d_row_qk,
                        heads * head_dim,
                        head_dim,
                    )
                    .expect("cp");
                QkPrep {
                    q: QkSide {
                        input: &d_row_qk,
                        output: &mut d_row_q,
                        bias: None,
                        norm_weight: Some(&d_qn),
                        heads,
                    },
                    k: None,
                    head_dim,
                    rope_half,
                    inv_freq: &d_inv,
                    pos,
                    rope_scale: 1.0,
                    eps,
                }
                .run(&cuda)
                .expect("qprep");
                d_row_q
                    .download(
                        &cuda,
                        &mut ref_q_all[pos * heads * head_dim..(pos + 1) * heads * head_dim],
                    )
                    .expect("dl_q");
                if slot + 1 == ratio {
                    qsa_average_tail(&cuda, &mut d_avg, &ref_tail, ratio, head_dim).expect("avg");
                    QkPrep {
                        q: QkSide {
                            input: &d_avg,
                            output: &mut d_knormed,
                            bias: None,
                            norm_weight: Some(&d_kn),
                            heads: 1,
                        },
                        k: None,
                        head_dim,
                        rope_half,
                        inv_freq: &d_inv,
                        pos: pos + 1 - ratio,
                        rope_scale: 1.0,
                        eps,
                    }
                    .run(&cuda)
                    .expect("kprep");
                    let b = pos / ratio;
                    ref_blocks
                        .copy_device_range(
                            &cuda,
                            &ref_blocks,
                            b * head_dim,
                            &d_knormed,
                            0,
                            head_dim,
                        )
                        .expect("cpb");
                }
            }
            let mut want_blocks = vec![0.0f32; max_blocks * head_dim];
            let mut want_tail = vec![0.0f32; ratio * head_dim];
            ref_blocks.download(&cuda, &mut want_blocks).expect("dlb");
            ref_tail.download(&cuda, &mut want_tail).expect("dlt");

            let mut got_tail_dev = cuda
                .alloc_from(&vec![0.0f32; ratio * head_dim])
                .expect("gtail");
            let mut got_blocks_dev = cuda
                .alloc_from(&vec![0.0f32; max_blocks * head_dim])
                .expect("gblk");

            for (start_pos, n_rows) in [(0usize, 2usize), (2, 5), (7, 10)] {
                let d_qk = cuda
                    .alloc_from(&qk_all[start_pos * qk_stride..(start_pos + n_rows) * qk_stride])
                    .expect("dqk");
                qsa_compress_blocks_batch(
                    &cuda,
                    QsaCompressBatchArgs {
                        blocks_out: &mut got_blocks_dev,
                        qk_batch: &d_qk,
                        tail: &got_tail_dev,
                        k_norm: &d_kn,
                        inv_freq: &d_inv,
                        start_pos,
                        n_rows,
                        heads,
                        head_dim,
                        ratio,
                        rope_half,
                        rope_scale: 1.0,
                        eps,
                        max_blocks,
                    },
                )
                .expect("compress");
                qsa_update_tail_batch(
                    &cuda,
                    &mut got_tail_dev,
                    &d_qk,
                    start_pos,
                    n_rows,
                    heads,
                    head_dim,
                    ratio,
                )
                .expect("tail");

                let row_offset = usize::from(n_rows > 1);
                let out_rows = n_rows - row_offset;
                let mut d_qout = cuda.alloc_f32(out_rows * heads * head_dim).expect("qout");
                qsa_prep_queries_batch(
                    &cuda,
                    &mut d_qout,
                    &d_qk,
                    &d_qn,
                    &d_inv,
                    start_pos,
                    row_offset,
                    out_rows,
                    heads,
                    head_dim,
                    rope_half,
                    1.0,
                    eps,
                )
                .expect("qprep_batch");
                let mut got_q = vec![0.0f32; out_rows * heads * head_dim];
                d_qout.download(&cuda, &mut got_q).expect("dl");

                let q_diff = got_q
                    .iter()
                    .zip(
                        &ref_q_all[(start_pos + row_offset) * heads * head_dim
                            ..(start_pos + n_rows) * heads * head_dim],
                    )
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    q_diff < 1e-6,
                    "rope_half={rope_half} start_pos={start_pos}: q_diff {q_diff:.3e}"
                );
            }
            let mut got_blocks = vec![0.0f32; max_blocks * head_dim];
            let mut got_tail = vec![0.0f32; ratio * head_dim];
            got_blocks_dev.download(&cuda, &mut got_blocks).expect("dl");
            got_tail_dev.download(&cuda, &mut got_tail).expect("dl");
            let b_diff = got_blocks
                .iter()
                .zip(&want_blocks)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let live_tail = (n_total % ratio) * head_dim;
            let t_diff = got_tail[..live_tail]
                .iter()
                .zip(&want_tail[..live_tail])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                b_diff < 1e-6,
                "rope_half={rope_half}: blocks diff {b_diff:.3e}"
            );
            assert!(
                t_diff < 1e-6,
                "rope_half={rope_half}: tail diff {t_diff:.3e}"
            );
        }
    }

    #[test]
    fn qsa_step_tail_compress_matches_unfused_and_dev_pos() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let step_meta = cuda.alloc_i32(2).expect("step_meta");
        let heads = 2usize;
        let head_dim = 64usize;
        let ratio = 4usize;
        let eps = 1e-6f32;
        let steps = 10usize;
        let max_blocks = steps.div_ceil(ratio);
        let qk_stride = (heads + 1) * head_dim;

        let kn_host: Vec<f32> = (0..head_dim)
            .map(|d| 0.7 + ((d % 7) as f32) * 0.1)
            .collect();
        let d_kn = cuda.alloc_from(&kn_host).expect("kn");
        let inv_freq: Vec<f64> = (0..(head_dim / 2))
            .map(|i| 10000.0f64.powf(-(i as f64) / (head_dim / 2) as f64))
            .collect();
        let d_inv = cuda.alloc_from_f64(&inv_freq).expect("inv");

        for &rope_half in &[0usize, head_dim / 2] {
            let zero_blocks = vec![0.0f32; max_blocks * head_dim];
            let ref_tail = cuda.alloc_f32(ratio * head_dim).expect("rtail");
            let ref_blocks = cuda.alloc_from(&zero_blocks).expect("rblk");
            let mut d_avg = cuda.alloc_f32(head_dim).expect("avg");
            let mut d_knormed = cuda.alloc_f32(head_dim).expect("knorm");

            let mut dev_tail = cuda.alloc_f32(ratio * head_dim).expect("dtail");
            let mut dev_blocks = cuda.alloc_from(&zero_blocks).expect("dblk");

            for pos in 0..steps {
                let row: Vec<f32> = (0..qk_stride)
                    .map(|i| (((pos * 31 + i * 7) % 101) as f32 - 50.0) * 0.05)
                    .collect();
                let d_qk = cuda.alloc_from(&row).expect("qk");

                let slot = pos % ratio;
                ref_tail
                    .copy_device_range(
                        &cuda,
                        &ref_tail,
                        slot * head_dim,
                        &d_qk,
                        heads * head_dim,
                        head_dim,
                    )
                    .expect("cp tail");
                if slot + 1 == ratio {
                    qsa_average_tail(&cuda, &mut d_avg, &ref_tail, ratio, head_dim).expect("avg");
                    crate::QkPrep {
                        q: crate::QkSide {
                            input: &d_avg,
                            output: &mut d_knormed,
                            bias: None,
                            norm_weight: Some(&d_kn),
                            heads: 1,
                        },
                        k: None,
                        head_dim,
                        rope_half,
                        inv_freq: &d_inv,
                        pos: pos + 1 - ratio,
                        rope_scale: 1.0,
                        eps,
                    }
                    .run(&cuda)
                    .expect("qk_prep");
                    let blk = pos / ratio;
                    ref_blocks
                        .copy_device_range(
                            &cuda,
                            &ref_blocks,
                            blk * head_dim,
                            &d_knormed,
                            0,
                            head_dim,
                        )
                        .expect("cp blk");
                }

                step_meta
                    .upload_i32_async(&cuda, &[0, pos as i32])
                    .expect("meta");
                qsa_step_tail_compress(
                    &cuda,
                    &mut dev_tail,
                    &mut dev_blocks,
                    &d_qk,
                    &d_kn,
                    (rope_half > 0).then_some(&d_inv),
                    0,
                    Some(&step_meta),
                    heads,
                    head_dim,
                    ratio,
                    rope_half,
                    1.0,
                    eps,
                    max_blocks,
                )
                .expect("step_compress");
            }

            let mut want_b = vec![0.0f32; max_blocks * head_dim];
            let mut got_b = vec![0.0f32; max_blocks * head_dim];
            ref_blocks.download(&cuda, &mut want_b).expect("dl wb");
            dev_blocks.download(&cuda, &mut got_b).expect("dl gb");
            let max_diff = want_b
                .iter()
                .zip(&got_b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "rope_half={rope_half}: step compress blocks diff {max_diff:.3e}"
            );
            let mut want_t = vec![0.0f32; ratio * head_dim];
            let mut got_t = vec![0.0f32; ratio * head_dim];
            ref_tail.download(&cuda, &mut want_t).expect("dl wt");
            dev_tail.download(&cuda, &mut got_t).expect("dl gt");
            assert_eq!(got_t, want_t, "tail must match identically");

            // Discrimination: wrong position updates wrong slot instead of overwriting expected block.
            assert_ne!(&want_b[0..head_dim], &want_b[head_dim..2 * head_dim]);
        }
    }
}
