//! uq* non-uniform codebook payload codec (MCF v1.1).

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{float32_to_fp16, fp16_to_f32};
use crate::le;
use crate::parallel;
use crate::quant_payload::{
    QUANT_BLOCK_SIZE, QUANT_SUPER_BLOCKS, align64, checked_add, checked_mul, to_usize,
};
use rayon::prelude::*;

/// Whether `dtype` is in the uq* family.
pub fn is_uq_dtype(dtype: DType) -> bool {
    (DType::UQ2.0..=DType::UQ8.0).contains(&dtype.0)
}

/// Index bit width of a uq* dtype.
pub fn uq_bits(dtype: DType) -> Option<u32> {
    if !is_uq_dtype(dtype) {
        return None;
    }
    Some(u32::from(dtype.0 - DType::UQ2.0) + 2)
}

/// uq* dtype for an index bit width (2..=8).
pub fn uq_dtype_for_bits(bits: u32) -> Result<DType> {
    if !(2..=8).contains(&bits) {
        return Err(McfError::InvalidInput("mcf: uq bits out of range [2,8]"));
    }
    Ok(DType(DType::UQ2.0 + (bits - 2) as u16))
}

/// Region offsets of a uq* payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UQPayloadLayout {
    pub bits: u32,
    pub blocks_per_row: u64,
    pub super_blocks_per_row: u64,
    pub total_blocks: u64,
    pub super_count: u64,
    pub codebook_elems: u64,
    pub codebook_off: u64,
    pub codebook_bytes: u64,
    pub scale_off: u64,
    pub scale_bytes: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub total_bytes: u64,
}

/// Computes the region layout for a rank-2 uq* tensor.
pub fn uq_payload_layout_for(shape: &[u64], dtype: DType) -> Result<UQPayloadLayout> {
    let bits = uq_bits(dtype).ok_or(McfError::InvalidInput("mcf: dtype is not a uq* dtype"))?;
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }
    let blocks_per_row = cols.div_ceil(QUANT_BLOCK_SIZE);
    let total_blocks = checked_mul(rows, blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let super_blocks_per_row = blocks_per_row.div_ceil(QUANT_SUPER_BLOCKS);
    let super_count = checked_mul(rows, super_blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let codebook_elems = 1u64 << bits;
    let codebook_bytes = checked_mul(
        super_count,
        checked_mul(codebook_elems, 2)
            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    )
    .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let scale_bytes = checked_mul(total_blocks, 2)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let block_bits = checked_mul(32, u64::from(bits))
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    if block_bits % 8 != 0 {
        return Err(McfError::InvalidInput("mcf: invalid uq block size"));
    }
    let data_bytes = checked_mul(total_blocks, block_bits / 8)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let scale_off =
        align64(codebook_bytes).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let data_off = align64(
        checked_add(scale_off, scale_bytes)
            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    )
    .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let total_bytes = checked_add(data_off, data_bytes)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;

    Ok(UQPayloadLayout {
        bits,
        blocks_per_row,
        super_blocks_per_row,
        total_blocks,
        super_count,
        codebook_elems,
        codebook_off: 0,
        codebook_bytes,
        scale_off,
        scale_bytes,
        data_off,
        data_bytes,
        total_bytes,
    })
}

/// Packs codebooks, per-block scales and per-element indices into a uq*
/// payload. Codebooks and scales are rounded to f16 exactly as stored.
pub fn encode_uq_payload(
    shape: &[u64],
    dtype: DType,
    codebooks: &[f32],
    scales: &[f32],
    indices: &[u8],
) -> Result<Vec<u8>> {
    let layout = uq_payload_layout_for(shape, dtype)?;
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    let codebook_count = checked_mul(layout.super_count, layout.codebook_elems)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    if codebooks.len() as u64 != codebook_count {
        return Err(McfError::InvalidInput("mcf: uq codebook length mismatch"));
    }
    if scales.len() as u64 != layout.total_blocks {
        return Err(McfError::InvalidInput("mcf: uq scale length mismatch"));
    }
    let values =
        checked_mul(rows, cols).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    if indices.len() as u64 != values {
        return Err(McfError::InvalidInput("mcf: uq index length mismatch"));
    }

    let total = to_usize(layout.total_bytes)?;
    let mut out = vec![0u8; total];
    let codebook_off = to_usize(layout.codebook_off)?;
    let codebook_len = to_usize(layout.codebook_bytes)?;
    let scale_off = to_usize(layout.scale_off)?;
    let scale_len = to_usize(layout.scale_bytes)?;
    let data_off = to_usize(layout.data_off)?;
    let data_len = to_usize(layout.data_bytes)?;

    let (head, tail) = out.split_at_mut(data_off);
    let (codebook_head, scale_area) = head.split_at_mut(scale_off);
    let codebook_area = codebook_head
        .get_mut(codebook_off..codebook_off + codebook_len)
        .ok_or(McfError::InvalidInput("mcf: uq payload too large"))?;
    let scale_area = scale_area
        .get_mut(..scale_len)
        .ok_or(McfError::InvalidInput("mcf: uq payload too large"))?;
    let data = tail
        .get_mut(..data_len)
        .ok_or(McfError::InvalidInput("mcf: uq payload too large"))?;

    let levels = to_usize(layout.codebook_elems)?;
    let supers_per_chunk = parallel::chunk_len(to_usize(layout.super_count)?);
    let codebook_values_per_chunk = supers_per_chunk * levels;
    codebook_area
        .par_chunks_mut(codebook_values_per_chunk * 2)
        .zip(codebooks.par_chunks(codebook_values_per_chunk))
        .for_each(|(dst, src)| {
            for (i, &value) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&float32_to_fp16(value).to_le_bytes());
            }
        });

    let blocks_per_chunk = parallel::chunk_len(to_usize(layout.total_blocks)?);
    scale_area
        .par_chunks_mut(blocks_per_chunk * 2)
        .zip(scales.par_chunks(blocks_per_chunk))
        .for_each(|(dst, src)| {
            for (i, &value) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&float32_to_fp16(value).to_le_bytes());
            }
        });

    // Each row packs into `blocks_per_row` 32-element blocks (`4 * bits` bytes
    // per block), zero-padding any trailing slots past `cols` so each row's
    // blocks start on the byte boundary expected by `decode_uq_row`.
    let rows_usize = to_usize(rows)?;
    let cols_usize = to_usize(cols)?;
    let blocks_per_row = to_usize(layout.blocks_per_row)?;
    let block_bytes = to_usize(QUANT_BLOCK_SIZE * u64::from(layout.bits) / 8)?;
    let row_bytes = blocks_per_row
        .checked_mul(block_bytes)
        .ok_or(McfError::InvalidInput("mcf: uq payload too large"))?;
    let rows_per_chunk = parallel::chunk_len(rows_usize);
    data.par_chunks_mut(rows_per_chunk * row_bytes)
        .zip(indices.par_chunks(rows_per_chunk * cols_usize))
        .try_for_each(|(dst_chunk, src_chunk)| -> Result<()> {
            for (row_dst, row_src) in dst_chunk
                .chunks_exact_mut(row_bytes)
                .zip(src_chunk.chunks_exact(cols_usize))
            {
                let mut bit_pos = 0usize;
                for &value in row_src {
                    if u64::from(value) >= layout.codebook_elems {
                        return Err(McfError::InvalidInput("mcf: uq index out of range"));
                    }
                    for bit in 0..layout.bits {
                        if value & (1u8 << bit) != 0 {
                            row_dst[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
                        }
                        bit_pos += 1;
                    }
                }
            }
            Ok(())
        })?;
    Ok(out)
}

/// Decodes one row of a uq* payload into `dst` (length at least `cols`).
pub fn decode_uq_row(
    payload: &[u8],
    layout: &UQPayloadLayout,
    row: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes {
        return Err(McfError::Corrupt("mcf: uq payload size mismatch"));
    }
    if dst.len() < cols {
        return Err(McfError::InvalidInput("mcf: uq destination too small"));
    }
    if layout.blocks_per_row == 0 || layout.super_blocks_per_row == 0 {
        return Err(McfError::Corrupt("mcf: uq layout has no blocks"));
    }
    if layout.bits == 0 || layout.bits > 8 {
        return Err(McfError::Corrupt("mcf: invalid uq bit width"));
    }
    let max_cols = layout
        .blocks_per_row
        .checked_mul(QUANT_BLOCK_SIZE)
        .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;
    if (cols as u64) > max_cols {
        return Err(McfError::Corrupt("mcf: uq cols out of range"));
    }
    let row = u64::try_from(row).map_err(|_| McfError::Corrupt("mcf: uq row out of range"))?;
    let rows = layout.total_blocks / layout.blocks_per_row;
    if row >= rows {
        return Err(McfError::Corrupt("mcf: uq row out of range"));
    }
    let block_bits = checked_mul(32, u64::from(layout.bits))
        .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;
    if block_bits % 8 != 0 {
        return Err(McfError::Corrupt("mcf: invalid uq block size"));
    }

    let block_base = row
        .checked_mul(layout.blocks_per_row)
        .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;
    let super_base = row
        .checked_mul(layout.super_blocks_per_row)
        .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;

    for block in 0..layout.blocks_per_row {
        let col = block
            .checked_mul(QUANT_BLOCK_SIZE)
            .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;
        let remaining = (cols as u64).saturating_sub(col);
        if remaining == 0 {
            break;
        }
        let n = remaining.min(QUANT_BLOCK_SIZE);
        let block_index = block_base
            .checked_add(block)
            .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;
        let super_index = super_base
            .checked_add(block / QUANT_SUPER_BLOCKS)
            .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;

        let scale_offset = layout
            .scale_off
            .checked_add(
                block_index
                    .checked_mul(2)
                    .ok_or(McfError::Corrupt("mcf: uq overflow"))?,
            )
            .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;
        let scale = f16_le(payload, scale_offset)?;

        let codebook_offset = layout
            .codebook_off
            .checked_add(
                super_index
                    .checked_mul(layout.codebook_elems)
                    .and_then(|value| value.checked_mul(2))
                    .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?,
            )
            .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;
        let data_offset = layout
            .data_off
            .checked_add(
                block_index
                    .checked_mul(block_bits / 8)
                    .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?,
            )
            .ok_or(McfError::Corrupt("mcf: uq layout overflow"))?;

        let mut bit_pos: u64 = 0;
        for i in 0..n {
            let mut index: u64 = 0;
            for bit in 0..layout.bits {
                let byte_off = data_offset
                    .checked_add(bit_pos / 8)
                    .ok_or(McfError::Corrupt("mcf: uq payload overflow"))?;
                let byte = *payload
                    .get(to_usize(byte_off)?)
                    .ok_or(McfError::Corrupt("mcf: uq payload truncated"))?;
                if byte & (1u8 << (bit_pos % 8)) != 0 {
                    index |= 1u64 << bit;
                }
                bit_pos += 1;
            }
            let cb_offset = codebook_offset
                .checked_add(
                    index
                        .checked_mul(2)
                        .ok_or(McfError::Corrupt("mcf: uq codebook overflow"))?,
                )
                .ok_or(McfError::Corrupt("mcf: uq codebook overflow"))?;
            if cb_offset
                .checked_add(1)
                .is_none_or(|end| end >= payload.len() as u64)
            {
                return Err(McfError::Corrupt("mcf: uq codebook out of bounds"));
            }
            let value = scale * f16_le(payload, cb_offset)?;
            let dst_index = to_usize(
                col.checked_add(i)
                    .ok_or(McfError::Corrupt("mcf: uq row overflow"))?,
            )?;
            let slot = dst
                .get_mut(dst_index)
                .ok_or(McfError::Corrupt("mcf: uq destination too small"))?;
            *slot = value;
        }
    }
    Ok(())
}

/// Quantizes a rank-2 f32 tensor into a uq* payload.
///
/// Each 256-element super-block gets one codebook of `2^bits` levels: taken
/// from `codebooks[super]` when provided and exactly `2^bits` long, otherwise
/// derived by a deterministic k-means (quantile init, twelve Lloyd
/// iterations). Each 32-element block stores an f16 scale and packed
/// per-element nearest-level indices.
pub fn encode_uq_tensor(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    codebooks: Option<&[Vec<f32>]>,
) -> Result<(DType, Vec<u8>)> {
    if rows == 0
        || cols == 0
        || src.len()
            != rows
                .checked_mul(cols)
                .ok_or(McfError::InvalidInput("mcf: uq encode: bad shape/size"))?
    {
        return Err(McfError::InvalidInput("mcf: uq encode: bad shape/size"));
    }
    let dtype = uq_dtype_for_bits(bits)?;
    let shape = [rows as u64, cols as u64];
    let layout = uq_payload_layout_for(&shape, dtype)?;

    let levels = to_usize(layout.codebook_elems)?;
    let total_levels = to_usize(
        checked_mul(layout.super_count, layout.codebook_elems)
            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    )?;
    let mut cb = vec![0f32; total_levels];
    let mut scales = vec![0f32; to_usize(layout.total_blocks)?];
    let mut indices = vec![0u8; rows * cols];

    let total_supers = to_usize(layout.super_count)?;
    let supers_per_row = to_usize(layout.super_blocks_per_row)?;
    let supers_per_chunk = parallel::chunk_len(total_supers);
    cb.par_chunks_mut(supers_per_chunk * levels)
        .enumerate()
        .for_each(|(chunk_index, cb_slice)| {
            for local in 0..cb_slice.len() / levels {
                let sb = chunk_index * supers_per_chunk + local;
                let row = sb / supers_per_row;
                let sb_in_row = sb % supers_per_row;
                let col0 = sb_in_row * crate::quant_payload::QUANT_SUPER_SIZE as usize;
                let mut vals = Vec::new();
                let end = (col0 + crate::quant_payload::QUANT_SUPER_SIZE as usize).min(cols);
                if let Some(row_values) = src.get(row * cols..(row + 1) * cols)
                    && let Some(slice) = row_values.get(col0..end)
                {
                    vals.extend_from_slice(slice);
                }
                let levels_arr: Vec<f32> = match codebooks {
                    Some(books) if sb < books.len() && books[sb].len() == levels => {
                        books[sb].clone()
                    }
                    _ => derive_uq_codebook(&vals, levels),
                };
                let mut sorted = levels_arr;
                sorted.sort_by(|a, b| nan_first_cmp(*a, *b));
                cb_slice[local * levels..(local + 1) * levels].copy_from_slice(&sorted);
            }
        });

    let blocks_per_row = to_usize(layout.blocks_per_row)?;
    let chunk = parallel::chunk_len(rows);
    scales
        .par_chunks_mut(chunk * blocks_per_row)
        .zip(indices.par_chunks_mut(chunk * cols))
        .enumerate()
        .try_for_each(|(chunk_index, (scale_slice, index_slice))| -> Result<()> {
            let row0 = chunk_index * chunk;
            let chunk_rows = scale_slice.len() / blocks_per_row;
            for local_row in 0..chunk_rows {
                let row = row0 + local_row;
                let super_base = (row as u64)
                    .checked_mul(layout.super_blocks_per_row)
                    .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
                for block in 0..blocks_per_row {
                    let col0 = block * QUANT_BLOCK_SIZE as usize;
                    let remaining = cols.saturating_sub(col0);
                    if remaining == 0 {
                        break;
                    }
                    let n = remaining.min(32);
                    let super_index = super_base + (block as u64) / QUANT_SUPER_BLOCKS;
                    let level_start = to_usize(
                        super_index
                            .checked_mul(layout.codebook_elems)
                            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
                    )?;
                    let levels_arr = cb
                        .get(level_start..level_start + levels)
                        .ok_or(McfError::InvalidInput("mcf: uq layout overflow"))?;

                    let mut max_abs = 0f32;
                    for col in col0..col0 + n {
                        let value = *src
                            .get(row * cols + col)
                            .ok_or(McfError::InvalidInput("mcf: uq source length mismatch"))?;
                        max_abs = max_abs.max(abs_f32(value));
                    }
                    let mut cb_max = 0f32;
                    for level in levels_arr {
                        cb_max = cb_max.max(abs_f32(*level));
                    }
                    let scale = if cb_max > 0.0 { max_abs / cb_max } else { 0.0 };
                    let scale_index = local_row * blocks_per_row + block;
                    *scale_slice
                        .get_mut(scale_index)
                        .ok_or(McfError::InvalidInput("mcf: uq layout overflow"))? = scale;
                    for i in 0..n {
                        let value = *src
                            .get(row * cols + col0 + i)
                            .ok_or(McfError::InvalidInput("mcf: uq source length mismatch"))?;
                        let best = if scale > 0.0 {
                            nearest_level(levels_arr, value / scale)
                        } else {
                            0
                        };
                        *index_slice
                            .get_mut(local_row * cols + col0 + i)
                            .ok_or(McfError::InvalidInput("mcf: uq source length mismatch"))? =
                            best as u8;
                    }
                }
            }
            Ok(())
        })?;

    let payload = encode_uq_payload(&shape, dtype, &cb, &scales, &indices)?;
    Ok((dtype, payload))
}

fn derive_uq_codebook(vals: &[f32], levels: usize) -> Vec<f32> {
    if vals.is_empty() || levels == 0 {
        return vec![0f32; levels];
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| nan_first_cmp(*a, *b));
    let mut centers = vec![0f32; levels];
    for (i, center) in centers.iter_mut().enumerate() {
        let mut pos = (2 * i + 1) * sorted.len() / (2 * levels);
        if pos >= sorted.len() {
            pos = sorted.len() - 1;
        }
        *center = sorted[pos];
    }
    let mut sums = vec![0f64; levels];
    let mut counts = vec![0usize; levels];
    for _ in 0..12 {
        sums.fill(0.0);
        counts.fill(0);
        centers.sort_by(|a, b| nan_first_cmp(*a, *b));
        for &value in vals {
            let best = nearest_level(&centers, value);
            sums[best] += f64::from(value);
            counts[best] += 1;
        }
        for (index, center) in centers.iter_mut().enumerate() {
            if counts[index] > 0 {
                *center = (sums[index] / counts[index] as f64) as f32;
            }
        }
    }
    centers.sort_by(|a, b| nan_first_cmp(*a, *b));
    centers
}

fn abs_f32(value: f32) -> f32 {
    if value < 0.0 { -value } else { value }
}

/// Total float comparison where NaN sorts before every number (and `-0.0`/`+0.0` compare equal),
/// kept for deterministic codebook ordering.
fn nan_first_cmp(a: f32, b: f32) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else if a.is_nan() {
        if b.is_nan() {
            Ordering::Equal
        } else {
            Ordering::Less
        }
    } else if b.is_nan() {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Index of the sorted level nearest to `target`.
fn nearest_level(levels: &[f32], target: f32) -> usize {
    if levels.is_empty() {
        return 0;
    }
    let mut lo = 0usize;
    let mut hi = levels.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if levels[mid] >= target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if lo == 0 {
        return 0;
    }
    if lo == levels.len() {
        return levels.len() - 1;
    }
    if levels[lo] - target < target - levels[lo - 1] {
        lo
    } else {
        lo - 1
    }
}

fn f16_le(buf: &[u8], offset: u64) -> Result<f32> {
    let index = to_usize(offset)?;
    le::u16_at(buf, index)
        .map(fp16_to_f32)
        .ok_or(McfError::Corrupt("mcf: uq payload truncated"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uq_encode_decode_round_trips_unaligned_cols_across_multiple_rows() {
        let (rows, cols) = (3usize, 45usize);
        let shape = [rows as u64, cols as u64];
        for bits in [2u32, 3, 4] {
            let dtype = uq_dtype_for_bits(bits).expect("dtype");
            let layout = uq_payload_layout_for(&shape, dtype).expect("layout");
            let levels = layout.codebook_elems as usize;
            let codebooks: Vec<f32> = (0..layout.super_count as usize * levels)
                .map(|i| (i % levels) as f32 * 0.25 - 1.5)
                .collect();
            let scales: Vec<f32> = (0..layout.total_blocks as usize)
                .map(|i| 0.05 * (i + 1) as f32)
                .collect();
            let indices: Vec<u8> = (0..rows * cols)
                .map(|i| ((i * 5 + 1) % levels) as u8)
                .collect();

            let payload =
                encode_uq_payload(&shape, dtype, &codebooks, &scales, &indices).expect("encode");
            assert_eq!(payload.len() as u64, layout.total_bytes);

            let mut dst = vec![0.0f32; cols];
            for r in 0..rows {
                decode_uq_row(&payload, &layout, r, cols, &mut dst).expect("decode");
                for (c, &got) in dst.iter().enumerate() {
                    let block = r * layout.blocks_per_row as usize + c / 32;
                    let sb = r * layout.super_blocks_per_row as usize + (c / 32) / 8;
                    let idx = indices[r * cols + c] as usize;
                    let want = fp16_to_f32(float32_to_fp16(scales[block]))
                        * fp16_to_f32(float32_to_fp16(codebooks[sb * levels + idx]));
                    assert!(
                        (got - want).abs() <= 1e-6,
                        "uq{bits} row={r} col={c}: got {got}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn uq_encode_decode_supports_rank3_and_rejects_bad_decode_inputs() {
        let shape = [2u64, 3, 45];
        let dtype = DType::UQ3;
        let layout = uq_payload_layout_for(&shape, dtype).expect("layout");
        let levels = layout.codebook_elems as usize;
        let total_rows = 6usize;
        let cols = 45usize;
        let codebooks: Vec<f32> = (0..layout.super_count as usize * levels)
            .map(|i| (i % levels) as f32 * 0.5 - 2.0)
            .collect();
        let scales: Vec<f32> = (0..layout.total_blocks as usize)
            .map(|i| 0.1 * (i + 1) as f32)
            .collect();
        let indices: Vec<u8> = (0..total_rows * cols)
            .map(|i| ((i * 3 + 2) % levels) as u8)
            .collect();

        let payload =
            encode_uq_payload(&shape, dtype, &codebooks, &scales, &indices).expect("encode");
        let mut dst = vec![0.0f32; cols];
        for r in 0..total_rows {
            decode_uq_row(&payload, &layout, r, cols, &mut dst).expect("decode");
            for (c, &got) in dst.iter().enumerate() {
                let block = r * layout.blocks_per_row as usize + c / 32;
                let sb = r * layout.super_blocks_per_row as usize + (c / 32) / 8;
                let idx = indices[r * cols + c] as usize;
                let want = fp16_to_f32(float32_to_fp16(scales[block]))
                    * fp16_to_f32(float32_to_fp16(codebooks[sb * levels + idx]));
                assert!((got - want).abs() <= 1e-6, "row={r} col={c}");
            }
        }

        // Exact payload length is required (trailing bytes rejected).
        let mut extra = payload.clone();
        extra.push(0);
        assert!(decode_uq_row(&extra, &layout, 0, cols, &mut dst).is_err());

        // Oversized cols past blocks_per_row * 32 is rejected.
        let mut wide = vec![0.0f32; layout.blocks_per_row as usize * 32 + 1];
        assert!(decode_uq_row(&payload, &layout, 0, wide.len(), &mut wide).is_err());

        // Zero bit width on a hand-built layout is rejected.
        let bad_bits = UQPayloadLayout { bits: 0, ..layout };
        assert!(decode_uq_row(&payload, &bad_bits, 0, cols, &mut dst).is_err());
    }
}
