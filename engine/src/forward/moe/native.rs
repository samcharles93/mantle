//! Native NVFP4 and MXFP8 expert dispatch.

use super::{mxfp8_matmat_rows_avx2, mxfp8_matvec_rows, nvfp4_matmat_rows_avx2, nvfp4_matvec_rows};
use crate::forward::{ForwardError, shape_error};

use mantle_kernels::{cpu, parallel};
use mcf::{E2M1_VALUES, ExpertFormat, e4m3_to_f32, e8m0_to_f32};
use rayon::prelude::*;

use crate::model::NativeExpertMat;

/// `row · x` for the grouped prefill path.
///
/// This is [`mantle_ops::dot`], so a grouped row and a per-token row reduce in
/// the same order: the two paths differ only in how many times the weight row
/// is decoded.
pub(crate) fn dot_f32(row: &[f32], x: &[f32]) -> f32 {
    mantle_ops::dot(row, x)
}

/// Decodes one row of a native expert payload to `f32`, exactly: no block is
/// rounded on the way in.
///
/// `codes` and `scales` must be that row's slices from
/// [`NativeExpertMat::expert_slices`], so the block walk is whole.
pub(crate) fn decode_native_expert_row(
    format: ExpertFormat,
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    out: &mut [f32],
) {
    match format {
        ExpertFormat::NvFp4 => {
            for (block, &scale_byte) in scales.iter().enumerate() {
                let scale = e4m3_to_f32(scale_byte) * factor;
                let bytes = &codes[block * 8..block * 8 + 8];
                let values = &mut out[block * 16..block * 16 + 16];
                for (pair, &byte) in bytes.iter().enumerate() {
                    values[pair * 2] = E2M1_VALUES[usize::from(byte & 0x0F)] * scale;
                    values[pair * 2 + 1] = E2M1_VALUES[usize::from(byte >> 4)] * scale;
                }
            }
        }
        ExpertFormat::MxFp8 => {
            for (block, &scale_byte) in scales.iter().enumerate() {
                let scale = e8m0_to_f32(scale_byte);
                let bytes = &codes[block * 32..block * 32 + 32];
                for (value, &byte) in out[block * 32..block * 32 + 32].iter_mut().zip(bytes) {
                    *value = e4m3_to_f32(byte) * scale;
                }
            }
        }
    }
}

pub(crate) fn native_expert_matvec_batch<'a>(
    dst: &mut [f32],
    mat: &NativeExpertMat,
    active: &[(usize, f32)],
    x_for_slot: impl Fn(usize) -> &'a [f32] + Sync,
    name: &str,
) -> Result<(), ForwardError> {
    let k = active.len();
    let rows = mat.layout.rows;
    let cols = mat.layout.cols;
    let format = mat.layout.format;
    let packed_cols = mat.layout.packed_cols();
    let scale_cols = mat.layout.scale_cols();

    let mut slices = Vec::with_capacity(k);
    for &(expert, _) in active {
        let s = mat.expert_slices(expert).ok_or_else(|| {
            shape_error(
                name,
                format!("expert {expert} out of range ({})", mat.layout.experts),
            )
        })?;
        slices.push(s);
    }

    const MIN_PARALLEL_WORK: usize = 16_384;
    if k * rows * cols >= MIN_PARALLEL_WORK && rows >= 1 {
        parallel::init();
        let hw = rayon::current_num_threads().max(1);
        let chunks_per_expert = ((hw * 4) / k).max(1).min(rows);
        let per = rows.div_ceil(chunks_per_expert);
        let mut jobs: Vec<(usize, usize, &mut [f32])> = Vec::with_capacity(k * chunks_per_expert);
        for (slot, slot_dst) in dst.chunks_mut(rows).enumerate() {
            let mut r0 = 0usize;
            for chunk in slot_dst.chunks_mut(per) {
                let len = chunk.len();
                jobs.push((slot, r0, chunk));
                r0 += len;
            }
        }
        jobs.into_par_iter().for_each(|(slot, r0, out)| {
            let r1 = r0 + out.len();
            let (codes, scales, factor) = slices[slot];
            let x = x_for_slot(slot);
            let c_sub = &codes[r0 * packed_cols..r1 * packed_cols];
            let s_sub = &scales[r0 * scale_cols..r1 * scale_cols];
            run_native_expert_rows(format, out, c_sub, s_sub, factor, cols, x);
        });
    } else {
        for (slot, slot_dst) in dst.chunks_mut(rows).enumerate() {
            let (codes, scales, factor) = slices[slot];
            let x = x_for_slot(slot);
            run_native_expert_rows(format, slot_dst, codes, scales, factor, cols, x);
        }
    }
    Ok(())
}

/// Evaluates `dst[r] = dot(W[expert, r, ..], x)` directly from a native
/// `NVFP4` or `MXFP8` stacked expert payload, decoding each block in `f32`
/// without materializing a decoded weight buffer.
pub(crate) fn native_expert_matvec(
    dst: &mut [f32],
    mat: &NativeExpertMat,
    expert: usize,
    x: &[f32],
    name: &str,
) -> Result<(), ForwardError> {
    let rows = mat.layout.rows;
    let cols = mat.layout.cols;
    if dst.len() != rows {
        return Err(shape_error(
            name,
            format!("output len {} != expert rows {rows}", dst.len()),
        ));
    }
    if x.len() < cols {
        return Err(shape_error(
            name,
            format!("input len {} < expert cols {cols}", x.len()),
        ));
    }
    let x = &x[..cols];
    let (codes, scales, factor) = mat.expert_slices(expert).ok_or_else(|| {
        shape_error(
            name,
            format!("expert {expert} out of range ({})", mat.layout.experts),
        )
    })?;

    const MIN_PARALLEL_WORK: usize = 16_384;
    let format = mat.layout.format;
    if rows >= 2 && rows.saturating_mul(cols) >= MIN_PARALLEL_WORK {
        parallel::init();
        let hw = rayon::current_num_threads().max(1).min(rows);
        let per = rows.div_ceil(hw * 4);
        let packed_cols = mat.layout.packed_cols();
        let scale_cols = mat.layout.scale_cols();
        dst.par_chunks_mut(per)
            .enumerate()
            .for_each(|(chunk, out)| {
                let r0 = chunk * per;
                let r1 = r0 + out.len();
                let c_sub = &codes[r0 * packed_cols..r1 * packed_cols];
                let s_sub = &scales[r0 * scale_cols..r1 * scale_cols];
                run_native_expert_rows(format, out, c_sub, s_sub, factor, cols, x);
            });
    } else {
        run_native_expert_rows(format, dst, codes, scales, factor, cols, x);
    }
    Ok(())
}

pub(crate) fn run_native_expert_rows(
    format: ExpertFormat,
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    match format {
        ExpertFormat::NvFp4 => nvfp4_matvec_rows(dst, codes, scales, factor, cols, x),
        ExpertFormat::MxFp8 => mxfp8_matvec_rows(dst, codes, scales, cols, x),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn native_expert_matmat_rows(
    format: ExpertFormat,
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    rows_out: usize,
    cols: usize,
    x: &[f32],
    n_tok: usize,
    x_even: &mut [f32],
    x_odd: &mut [f32],
    decoded: &mut [f32],
) {
    if rows_out == 0 || cols == 0 || n_tok == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let features = cpu::features();
        if features.avx2 && features.fma {
            // SAFETY: runtime check confirmed AVX2 and FMA support.
            unsafe {
                match format {
                    ExpertFormat::NvFp4 => nvfp4_matmat_rows_avx2(
                        dst, codes, scales, factor, rows_out, cols, x, n_tok, x_even, x_odd,
                    ),
                    ExpertFormat::MxFp8 => {
                        mxfp8_matmat_rows_avx2(dst, codes, scales, rows_out, cols, x, n_tok);
                    }
                }
            }
            return;
        }
    }
    let _ = (x_even, x_odd);
    let (packed_cols, scale_cols) = match format {
        ExpertFormat::NvFp4 => (cols / 2, cols / 16),
        ExpertFormat::MxFp8 => (cols, cols / 32),
    };
    for row in 0..rows_out {
        let rc = &codes[row * packed_cols..(row + 1) * packed_cols];
        let rs = &scales[row * scale_cols..(row + 1) * scale_cols];
        decode_native_expert_row(format, rc, rs, factor, &mut decoded[..cols]);
        for slot in 0..n_tok {
            dst[slot * rows_out + row] =
                dot_f32(&decoded[..cols], &x[slot * cols..(slot + 1) * cols]);
        }
    }
}
