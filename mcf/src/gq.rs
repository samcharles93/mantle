//! gq* symmetric group quantization payload codec (MCF v1.2).

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::bf16_to_f32;
use crate::le;
use crate::parallel;
use crate::quant_encode::{
    best_scale, check_encode_shape, grid_for_bits, nearest_bf16_scale, pack_codes,
};
use crate::quant_payload::{QUANT_BLOCK_SIZE, align64, checked_add, checked_mul, to_usize};
use rayon::prelude::*;

const GQ_BASE_32: u16 = 0x0050;
const GQ_BASE_64: u16 = 0x0060;
const GQ_BASE_128: u16 = 0x0070;
const GQ_MIN_BITS: u32 = 2;
const GQ_MAX_BITS: u32 = 8;

/// gq* dtype for a code width (2..=8) and group size (32, 64 or 128).
pub fn gq_dtype(bits: u32, group: u32) -> Result<DType> {
    if !(GQ_MIN_BITS..=GQ_MAX_BITS).contains(&bits) {
        return Err(McfError::InvalidInput("mcf: gq* bit width outside [2, 8]"));
    }
    let base = match group {
        32 => GQ_BASE_32,
        64 => GQ_BASE_64,
        128 => GQ_BASE_128,
        _ => {
            return Err(McfError::InvalidInput(
                "mcf: gq* group size unsupported (use 32, 64 or 128)",
            ));
        }
    };
    Ok(DType(base + (bits - GQ_MIN_BITS) as u16))
}

/// Code width and group size of a gq* dtype.
pub fn gq_params(dtype: DType) -> Option<(u32, u32)> {
    let (base, group) = if (GQ_BASE_32..=GQ_BASE_32 + (GQ_MAX_BITS - GQ_MIN_BITS) as u16)
        .contains(&dtype.0)
    {
        (GQ_BASE_32, 32u32)
    } else if (GQ_BASE_64..=GQ_BASE_64 + (GQ_MAX_BITS - GQ_MIN_BITS) as u16).contains(&dtype.0) {
        (GQ_BASE_64, 64)
    } else if (GQ_BASE_128..=GQ_BASE_128 + (GQ_MAX_BITS - GQ_MIN_BITS) as u16).contains(&dtype.0) {
        (GQ_BASE_128, 128)
    } else {
        return None;
    };
    Some((u32::from(dtype.0 - base) + GQ_MIN_BITS, group))
}

/// Whether `dtype` is in the gq* family.
pub fn is_gq_dtype(dtype: DType) -> bool {
    gq_params(dtype).is_some()
}

/// Method name, e.g. `gq4-128`. `None` for non-gq dtypes.
pub fn gq_name(dtype: DType) -> Option<String> {
    gq_params(dtype).map(|(bits, group)| format!("gq{bits}-{group}"))
}

/// Region offsets of a gq* payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GQPayloadLayout {
    pub bits: u32,
    pub group: u32,
    pub groups_per_row: u64,
    pub blocks_per_row: u64,
    pub block_data_bytes: u64,
    pub scale_off: u64,
    pub scale_bytes: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub total_bytes: u64,
}

/// Computes the region layout for a rank-2 gq* tensor.
pub fn gq_payload_layout_for(shape: &[u64], dtype: DType) -> Result<GQPayloadLayout> {
    let (bits, group) =
        gq_params(dtype).ok_or(McfError::InvalidInput("mcf: dtype is not a gq* dtype"))?;
    group_layout(shape, bits, group)
}

/// Region layout shared by every family that stores one bf16 scale per group
/// followed by `bits`-wide codes in 32-element blocks: gq* and nq4.
pub(crate) fn group_layout(shape: &[u64], bits: u32, group: u32) -> Result<GQPayloadLayout> {
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }
    let groups_per_row = cols.div_ceil(u64::from(group));
    let blocks_per_row = cols.div_ceil(QUANT_BLOCK_SIZE);
    let scale_count = checked_mul(rows, groups_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let scale_bytes =
        checked_mul(scale_count, 2).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let total_blocks = checked_mul(rows, blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let block_bytes = QUANT_BLOCK_SIZE * u64::from(bits) / 8;
    let data_bytes = checked_mul(total_blocks, block_bytes)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let data_off =
        align64(scale_bytes).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let total_bytes = checked_add(data_off, data_bytes)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;

    Ok(GQPayloadLayout {
        bits,
        group,
        groups_per_row,
        blocks_per_row,
        block_data_bytes: block_bytes,
        scale_off: 0,
        scale_bytes,
        data_off,
        data_bytes,
        total_bytes,
    })
}

/// Builds a gq* payload from per-group bf16 scale bits and signed codes.
pub fn encode_gq_payload(
    shape: &[u64],
    dtype: DType,
    scales: &[u16],
    codes: &[i8],
) -> Result<Vec<u8>> {
    let layout = gq_payload_layout_for(shape, dtype)?;
    let (rows_u64, cols_u64) = crate::quant_payload::quant_rows_cols(shape)?;
    let rows = to_usize(rows_u64)?;
    let cols = to_usize(cols_u64)?;
    if scales.len() as u64 != layout.scale_bytes / 2 {
        return Err(McfError::InvalidInput("mcf: gq* scale length mismatch"));
    }
    let values = checked_mul(rows_u64, cols_u64)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    if codes.len() as u64 != values {
        return Err(McfError::InvalidInput("mcf: gq* code length mismatch"));
    }
    let bits = layout.bits;
    let lo = -(1i32 << (bits - 1));
    let hi = (1i32 << (bits - 1)) - 1;

    let total = to_usize(layout.total_bytes)?;
    let mut payload = vec![0u8; total];
    let scale_off = to_usize(layout.scale_off)?;
    let scale_len = to_usize(layout.scale_bytes)?;
    let data_off = to_usize(layout.data_off)?;
    let data_len = to_usize(layout.data_bytes)?;
    let (head, tail) = payload.split_at_mut(data_off);
    let scale_area = head
        .get_mut(scale_off..scale_off + scale_len)
        .ok_or(McfError::InvalidInput("mcf: gq* payload too large"))?;
    let data = tail
        .get_mut(..data_len)
        .ok_or(McfError::InvalidInput("mcf: gq* payload too large"))?;

    let groups_per_row = to_usize(layout.groups_per_row)?;
    let blocks_per_row = to_usize(layout.blocks_per_row)?;
    let block_bytes = to_usize(layout.block_data_bytes)?;

    let chunk = parallel::chunk_len(rows);
    scale_area
        .par_chunks_mut(chunk * groups_per_row * 2)
        .enumerate()
        .for_each(|(chunk_index, scale_slice)| {
            let start = chunk_index * chunk * groups_per_row;
            for (i, &scale) in scales[start..start + scale_slice.len() / 2]
                .iter()
                .enumerate()
            {
                scale_slice[i * 2..i * 2 + 2].copy_from_slice(&scale.to_le_bytes());
            }
        });

    data.par_chunks_mut(chunk * blocks_per_row * block_bytes)
        .enumerate()
        .try_for_each(|(chunk_index, data_slice)| -> Result<()> {
            let row0 = chunk_index * chunk;
            let chunk_rows = data_slice.len() / (blocks_per_row * block_bytes);
            let mut q = [0i8; 32];
            for local_row in 0..chunk_rows {
                let row = row0 + local_row;
                let row_codes = codes
                    .get(row * cols..(row + 1) * cols)
                    .ok_or(McfError::InvalidInput("mcf: gq* code length mismatch"))?;
                for block in 0..blocks_per_row {
                    q.fill(0);
                    let start = block * 32;
                    let end = (start + 32).min(cols);
                    for (slot, code) in q
                        .iter_mut()
                        .zip(row_codes.get(start..end).unwrap_or_default())
                    {
                        if i32::from(*code) < lo || i32::from(*code) > hi {
                            return Err(McfError::InvalidInput("mcf: gq* code out of range"));
                        }
                        *slot = *code;
                    }
                    let offset = (local_row * blocks_per_row + block) * block_bytes;
                    let dst = data_slice
                        .get_mut(offset..offset + block_bytes)
                        .ok_or(McfError::InvalidInput("mcf: gq* payload too large"))?;
                    pack_codes(dst, &q, bits)?;
                }
            }
            Ok(())
        })?;
    Ok(payload)
}

/// Decodes one row of a gq* payload using `w = group_scale * code`.
pub fn decode_gq_row(
    payload: &[u8],
    layout: &GQPayloadLayout,
    row: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes {
        return Err(McfError::Corrupt("mcf: gq* payload size mismatch"));
    }
    if layout.groups_per_row == 0 || layout.blocks_per_row == 0 {
        return Err(McfError::Corrupt("mcf: gq* layout has no groups"));
    }
    if layout.bits == 0 || layout.bits > 8 || layout.group == 0 {
        return Err(McfError::Corrupt("mcf: invalid gq* layout"));
    }
    if !layout.scale_bytes.is_multiple_of(2) {
        return Err(McfError::Corrupt("mcf: invalid gq* scale size"));
    }
    let rows = (layout.scale_bytes / 2) / layout.groups_per_row;
    let row_u64 = u64::try_from(row).map_err(|_| McfError::Corrupt("mcf: gq* row out of range"))?;
    if row_u64 >= rows {
        return Err(McfError::Corrupt("mcf: gq* row out of range"));
    }
    if dst.len() < cols {
        return Err(McfError::InvalidInput("mcf: gq* destination too small"));
    }
    let max_cols = layout
        .blocks_per_row
        .checked_mul(QUANT_BLOCK_SIZE)
        .ok_or(McfError::Corrupt("mcf: gq* layout overflow"))?;
    let max_group_cols = layout
        .groups_per_row
        .checked_mul(u64::from(layout.group))
        .ok_or(McfError::Corrupt("mcf: gq* layout overflow"))?;
    if (cols as u64) > max_cols || (cols as u64) > max_group_cols {
        return Err(McfError::Corrupt("mcf: gq* cols out of range"));
    }

    let block_bytes = to_usize(layout.block_data_bytes)?;
    let group = to_usize(u64::from(layout.group))?;
    let shift = 32 - layout.bits;
    for (col, slot) in dst.iter_mut().take(cols).enumerate() {
        let block = col / 32;
        let block_index = to_usize(
            row_u64
                .checked_mul(layout.blocks_per_row)
                .and_then(|value| value.checked_add(block as u64))
                .ok_or(McfError::Corrupt("mcf: gq* layout overflow"))?,
        )?;
        let offset = to_usize(
            layout
                .data_off
                .checked_add(
                    (block_index as u64)
                        .checked_mul(block_bytes as u64)
                        .ok_or(McfError::Corrupt("mcf: gq* layout overflow"))?,
                )
                .ok_or(McfError::Corrupt("mcf: gq* layout overflow"))?,
        )?;
        let bit_pos = (col % 32) * layout.bits as usize;
        let mut code_bits: u32 = 0;
        for bit in 0..layout.bits as usize {
            let position = bit_pos + bit;
            let byte_index = offset
                .checked_add(position / 8)
                .ok_or(McfError::Corrupt("mcf: gq* payload offset overflow"))?;
            let byte = *payload
                .get(byte_index)
                .ok_or(McfError::Corrupt("mcf: gq* payload truncated"))?;
            code_bits |= u32::from((byte >> (position % 8)) & 1) << bit;
        }
        let code = ((code_bits << shift) as i32) >> shift;

        let scale_index = row_u64
            .checked_mul(layout.groups_per_row)
            .and_then(|value| value.checked_add((col / group) as u64))
            .ok_or(McfError::Corrupt("mcf: gq* scale index overflow"))?;
        let scale_offset = to_usize(
            layout
                .scale_off
                .checked_add(
                    scale_index
                        .checked_mul(2)
                        .ok_or(McfError::Corrupt("mcf: gq* scale offset overflow"))?,
                )
                .ok_or(McfError::Corrupt("mcf: gq* scale offset overflow"))?,
        )?;
        let scale_bits = le::u16_at(payload, scale_offset)
            .ok_or(McfError::Corrupt("mcf: gq* scale out of bounds"))?;
        let scale = bf16_to_f32(scale_bits);
        *slot = scale * code as f32;
    }
    Ok(())
}

/// Quantizes a row-major rank-2 tensor to a gq* payload using the x^2-weighted
/// error-minimising scale, rounded to bf16.
pub fn encode_gq_tensor(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: u32,
) -> Result<(DType, Vec<u8>)> {
    let dtype = gq_dtype(bits, group)?;
    check_encode_shape(src, rows, cols)?;
    let layout = gq_payload_layout_for(&[rows as u64, cols as u64], dtype)?;
    let total = to_usize(layout.total_bytes)?;
    let mut payload = vec![0u8; total];
    let scale_len = to_usize(layout.scale_bytes)?;
    let data_off = to_usize(layout.data_off)?;
    let data_len = to_usize(layout.data_bytes)?;
    let (scales, data) = payload.split_at_mut(data_off);
    let scales = scales
        .get_mut(..scale_len)
        .ok_or(McfError::InvalidInput("mcf: gq* payload too large"))?;
    let data = data
        .get_mut(..data_len)
        .ok_or(McfError::InvalidInput("mcf: gq* payload too large"))?;

    let groups_per_row = to_usize(layout.groups_per_row)?;
    let blocks_per_row = to_usize(layout.blocks_per_row)?;
    let block_bytes = to_usize(layout.block_data_bytes)?;
    let group = group as usize;
    let lo = -(1i32 << (bits - 1));
    let hi = (1i32 << (bits - 1)) - 1;
    let grid = grid_for_bits(bits);

    let chunk = parallel::chunk_len(rows);
    scales
        .par_chunks_mut(chunk * groups_per_row * 2)
        .zip(data.par_chunks_mut(chunk * blocks_per_row * block_bytes))
        .enumerate()
        .try_for_each(|(chunk_index, (scale_slice, data_slice))| -> Result<()> {
            let row0 = chunk_index * chunk;
            let chunk_rows = scale_slice.len() / (groups_per_row * 2);
            let mut codes = vec![0i8; blocks_per_row * 32];
            let mut q = [0i8; 32];
            for local_row in 0..chunk_rows {
                let row = row0 + local_row;
                let row_src = src
                    .get(row * cols..(row + 1) * cols)
                    .ok_or(McfError::InvalidInput("mcf: gq* source length mismatch"))?;
                codes.fill(0);
                for g in 0..groups_per_row {
                    let c0 = g * group;
                    let c1 = (c0 + group).min(cols);
                    let x = row_src
                        .get(c0..c1)
                        .ok_or(McfError::InvalidInput("mcf: gq* group out of range"))?;
                    let code_slice = codes
                        .get_mut(c0..c1)
                        .ok_or(McfError::InvalidInput("mcf: gq* group out of range"))?;
                    let scale = best_scale(x, lo, hi, true, grid);
                    let h = nearest_bf16_scale(x, code_slice, scale, lo, hi);
                    let offset = (local_row * groups_per_row + g) * 2;
                    le::set_u16(scale_slice, offset, h)
                        .ok_or(McfError::InvalidInput("mcf: gq* payload too large"))?;
                }
                for block in 0..blocks_per_row {
                    q.copy_from_slice(
                        codes
                            .get(block * 32..(block + 1) * 32)
                            .ok_or(McfError::InvalidInput("mcf: gq* block out of range"))?,
                    );
                    let offset = (local_row * blocks_per_row + block) * block_bytes;
                    let dst = data_slice
                        .get_mut(offset..offset + block_bytes)
                        .ok_or(McfError::InvalidInput("mcf: gq* payload too large"))?;
                    pack_codes(dst, &q, bits)?;
                }
            }
            Ok(())
        })?;
    Ok((dtype, payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp::bf16_from_f32;

    #[test]
    fn gq_encode_decode_supports_rank3_and_rejects_oversized_cols() {
        let shape = [2u64, 3, 45];
        let dtype = gq_dtype(4, 32).expect("dtype");
        let layout = gq_payload_layout_for(&shape, dtype).expect("layout");
        let total_rows = 6usize;
        let cols = 45usize;
        let scales: Vec<u16> = (0..(layout.scale_bytes / 2) as usize)
            .map(|i| bf16_from_f32(0.05 * (i + 1) as f32))
            .collect();
        let codes: Vec<i8> = (0..total_rows * cols)
            .map(|i| ((i % 16) as i32 - 8) as i8)
            .collect();

        let payload = encode_gq_payload(&shape, dtype, &scales, &codes).expect("encode rank3");
        let mut dst = vec![0.0f32; cols];
        for r in 0..total_rows {
            decode_gq_row(&payload, &layout, r, cols, &mut dst).expect("decode");
            for (c, &got) in dst.iter().enumerate() {
                let g = r * layout.groups_per_row as usize + c / 32;
                let want = bf16_to_f32(scales[g]) * f32::from(codes[r * cols + c]);
                assert!((got - want).abs() <= 1e-6, "row={r} col={c}");
            }
        }

        // Oversized cols past blocks_per_row * 32 must be rejected so row 0
        // cannot read into row 1's blocks or scales.
        let oversized = layout.blocks_per_row as usize * 32 + 1;
        let mut wide = vec![0.0f32; oversized];
        assert!(decode_gq_row(&payload, &layout, 0, oversized, &mut wide).is_err());
    }
}
