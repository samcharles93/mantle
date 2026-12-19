//! Quantized payload layout and packed 4-bit decoders.
//!
//! The `mcf` crate exposes payload sizes and the gq* region offsets; the q*
//! and k* offsets are reproduced here because that crate does not publish
//! them.

use mcf::{
    AQ4_BLOCK_BYTES, AQ4_BLOCK_SIZE, DType, TC_BLOCK_SIZE, TQ_SUPER_BYTES, TQ_SUPER_SIZE,
    aq_payload_layout_for, bf16_to_f32, decode_aq4_block, decode_tc_block_codes, decode_tq_super,
    fp16_to_f32, gq_payload_layout_for, nq_payload_layout_for, quant_payload_size, tc_block_bytes,
    tc_payload_layout_for, tq_payload_layout_for,
};

/// Elements per quantization block.
pub const BLOCK: usize = 32;

/// Upper bound on blocks per row, which is 32768 columns, that the fused
/// quantized kernels accept.
///
/// This is a scratch figure, not an arithmetic one: no kernel holds a
/// per-block array, so what grows with the block count is the activation
/// table a batched call materialises. Worst case (the repacked 8-row kernels)
/// that is 80 bytes per (row, block): `q32` 32, `quad_act` 32, `quad_meta` 8,
/// `bias` 4 and `scales` 4. At this cap and the default chunk of 256 rows that
/// is 20 MiB, freed when the projection returns; at the 4096-row ceiling it is
/// 320 MiB.
///
/// 32768 columns covers every dense FFN width in circulation, the widest being
/// 28672 on the 70B class. Past the cap a projection runs one matvec per row,
/// so the cap is the difference between a batched GEMM and that.
///
/// The same figure bounds the load-time 8-row repack of a packed 4-bit weight,
/// which costs one extra 0.5 bytes per element while it exists.
pub const MAX_BLOCKS_PER_ROW: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Per-block f16 scale (`q8`, `q4`).
    Q,
    /// Per-super-block f16 scale and per-block 6-bit sub-scale (`k*`).
    K,
    /// Per-group bf16 scale (`gq*`).
    G,
    /// Per-group bf16 scale and 4-bit indices into [`mcf::NQ4_LEVELS`] (`nq4-*`).
    N,
    /// Per-group bf16 scale and ternary codes in 52-byte super-blocks of 256
    /// (`tq-*`). Blocks are not byte-aligned, so `block_data_bytes` is 0 and
    /// codes come from [`decode_row_codes`].
    T,
    /// Per-group bf16 scale and cyclic 10-bit shift-register trellis codes over
    /// block-64 RHT coordinates (`tc2-*`, `tc3-*`).
    C,
    /// Asymmetric 4-bit unsigned codes with per-group f16 scale and bias
    /// (`aq4-256`, `aq4m-32`).
    A,
}

/// Small, plain data: `Copy` so a group of matrices can hold one layout each in
/// an array built without a per-element constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantLayout {
    pub family: Family,
    pub bits: usize,
    pub blocks_per_row: usize,
    pub block_data_bytes: usize,
    pub scale_off: usize,
    pub scale_count: usize,
    pub sub_scale_off: usize,
    pub sub_scale_count: usize,
    /// aq4*: offset of the per-group f16 bias/min region (`0` for other families).
    pub bias_off: usize,
    /// gq*, nq4, tq, tc*, aq4*: columns per group.
    pub group: usize,
    /// gq*, nq4 and tq: groups per row.
    pub groups_per_row: usize,
    pub data_off: usize,
    pub data_bytes: usize,
}

/// Computes the region layout for a rank-2 quantized weight matrix and
/// validates `raw_len`.
///
/// Mirrors `QuantLayoutForMat`. UQ dtypes are rejected: the batched kernels do
/// not support codebook payloads (`canBatchQuant` rejects them too).
pub fn quant_layout(
    rows: usize,
    cols: usize,
    dtype: DType,
    raw_len: usize,
) -> Result<QuantLayout, String> {
    if rows == 0 || cols == 0 {
        return Err("invalid quant mat shape".into());
    }
    if !dtype.requires_aligned64() {
        return Err("dtype is not quantized".into());
    }
    if dtype.is_uq() {
        return Err("unsupported quant dtype".into());
    }
    let to_usize = |v: u64| usize::try_from(v).map_err(|_| "quant payload too large".to_string());
    if dtype.is_aq() {
        let shape = [rows as u64, cols as u64];
        let layout = aq_payload_layout_for(&shape, dtype).map_err(|e| e.to_string())?;
        if layout.total_bytes != raw_len as u64 {
            return Err("quant payload size mismatch".into());
        }
        return Ok(QuantLayout {
            family: Family::A,
            bits: 4,
            blocks_per_row: to_usize(layout.blocks_per_row)?,
            block_data_bytes: AQ4_BLOCK_BYTES,
            scale_off: 0,
            scale_count: to_usize(layout.scale_bytes / 2)?,
            sub_scale_off: 0,
            sub_scale_count: 0,
            bias_off: to_usize(layout.bias_off)?,
            group: layout.group as usize,
            groups_per_row: to_usize(layout.groups_per_row)?,
            data_off: to_usize(layout.data_off)?,
            data_bytes: to_usize(layout.data_bytes)?,
        });
    }
    if dtype.is_tc() {
        let shape = [rows as u64, cols as u64];
        let layout = tc_payload_layout_for(&shape, dtype).map_err(|e| e.to_string())?;
        if layout.total_bytes != raw_len as u64 {
            return Err("quant payload size mismatch".into());
        }
        return Ok(QuantLayout {
            family: Family::C,
            bits: layout.bits as usize,
            blocks_per_row: to_usize(layout.blocks_per_row)?,
            block_data_bytes: 0,
            scale_off: 0,
            scale_count: to_usize(layout.scale_bytes / 2)?,
            sub_scale_off: 0,
            sub_scale_count: 0,
            bias_off: 0,
            group: layout.group as usize,
            groups_per_row: to_usize(layout.groups_per_row)?,
            data_off: to_usize(layout.data_off)?,
            data_bytes: to_usize(layout.data_bytes)?,
        });
    }
    if dtype.is_tq() {
        let shape = [rows as u64, cols as u64];
        let layout = tq_payload_layout_for(&shape, dtype).map_err(|e| e.to_string())?;
        if layout.total_bytes != raw_len as u64 {
            return Err("quant payload size mismatch".into());
        }
        return Ok(QuantLayout {
            family: Family::T,
            bits: 2,
            blocks_per_row: to_usize(layout.blocks_per_row)?,
            block_data_bytes: 0,
            scale_off: 0,
            scale_count: to_usize(layout.scale_bytes / 2)?,
            sub_scale_off: 0,
            sub_scale_count: 0,
            bias_off: 0,
            group: layout.group as usize,
            groups_per_row: to_usize(layout.groups_per_row)?,
            data_off: to_usize(layout.data_off)?,
            data_bytes: to_usize(layout.data_bytes)?,
        });
    }
    if dtype.is_gq() || dtype.is_nq() {
        let shape = [rows as u64, cols as u64];
        let (layout, family) = if dtype.is_nq() {
            (nq_payload_layout_for(&shape, dtype), Family::N)
        } else {
            (gq_payload_layout_for(&shape, dtype), Family::G)
        };
        let layout = layout.map_err(|e| e.to_string())?;
        if layout.total_bytes != raw_len as u64 {
            return Err("quant payload size mismatch".into());
        }
        return Ok(QuantLayout {
            family,
            bits: layout.bits as usize,
            blocks_per_row: to_usize(layout.blocks_per_row)?,
            block_data_bytes: to_usize(layout.block_data_bytes)?,
            scale_off: 0,
            scale_count: to_usize(layout.scale_bytes / 2)?,
            sub_scale_off: 0,
            sub_scale_count: 0,
            bias_off: 0,
            group: layout.group as usize,
            groups_per_row: to_usize(layout.groups_per_row)?,
            data_off: to_usize(layout.data_off)?,
            data_bytes: to_usize(layout.data_bytes)?,
        });
    }

    let (bits, family) = match dtype {
        DType::Q8 => (8usize, Family::Q),
        DType::Q4 => (4, Family::Q),
        DType::K6 => (6, Family::K),
        DType::K4 => (4, Family::K),
        DType::K3 => (3, Family::K),
        DType::K2 => (2, Family::K),
        _ => return Err("unsupported quant dtype".into()),
    };

    let shape = [rows as u64, cols as u64];
    let want = quant_payload_size(&shape, dtype).map_err(|e| e.to_string())?;
    if want != raw_len as u64 {
        return Err("quant payload size mismatch".into());
    }

    let blocks_per_row = cols.div_ceil(32);
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| "quant payload too large".to_string())?;
    let block_data_bytes = (32 * bits) / 8;
    let data_bytes = total_blocks
        .checked_mul(block_data_bytes)
        .ok_or_else(|| "quant payload too large".to_string())?;
    let scale_bytes = total_blocks
        .checked_mul(2)
        .ok_or_else(|| "quant payload too large".to_string())?;

    let mut layout = QuantLayout {
        family,
        bits,
        blocks_per_row,
        block_data_bytes,
        scale_off: 0,
        scale_count: total_blocks,
        sub_scale_off: 0,
        sub_scale_count: 0,
        bias_off: 0,
        group: 0,
        groups_per_row: 0,
        data_off: 0,
        data_bytes,
    };

    if family == Family::Q {
        layout.data_off = align64(scale_bytes)?;
        return Ok(layout);
    }

    let super_blocks_per_row = blocks_per_row.div_ceil(8);
    let super_count = rows
        .checked_mul(super_blocks_per_row)
        .ok_or_else(|| "quant payload too large".to_string())?;
    layout.scale_count = super_count;
    layout.sub_scale_off = align64(super_count * 2)?;
    layout.sub_scale_count = total_blocks;
    layout.data_off = align64(
        layout
            .sub_scale_off
            .checked_add(total_blocks)
            .ok_or_else(|| "quant payload too large".to_string())?,
    )?;
    Ok(layout)
}

fn align64(value: usize) -> Result<usize, String> {
    value
        .checked_add(63)
        .map(|v| v & !63)
        .ok_or_else(|| "quant payload too large".to_string())
}

/// Whether `dtype` uses the packed 4-bit block layout (`q4`, `k4`, `gq*4`).
pub fn is_packed4_dtype(dtype: DType) -> bool {
    if dtype == DType::Q4 || dtype == DType::K4 {
        return true;
    }
    matches!(mcf::gq_params(dtype), Some((bits, _)) if bits == 4)
}

fn raw_u16(raw: &[u8], off: usize) -> u16 {
    let lo = raw.get(off).copied().unwrap_or(0) as u16;
    let hi = raw.get(off + 1).copied().unwrap_or(0) as u16;
    lo | (hi << 8)
}

/// Fills `out[b]` with row `row`'s per-block weight scales, computed with the
/// same float operations `BuildQuantCache` uses. Port of `packed4RowScales`.
#[allow(clippy::needless_range_loop)]
pub fn packed4_row_scales(layout: &QuantLayout, raw: &[u8], row: usize, out: &mut [f32]) {
    let bpr = layout.blocks_per_row;
    let end = layout.scale_off + layout.scale_count * 2;
    let scales_raw = raw.get(layout.scale_off..end).unwrap_or(&[]);
    let u16_at = |off: usize| raw_u16(scales_raw, off);
    out.fill(0.0);
    match layout.family {
        Family::Q => {
            for (b, slot) in out.iter_mut().take(bpr).enumerate() {
                *slot = fp16_to_f32(u16_at((row * bpr + b) * 2));
            }
        }
        Family::K => {
            let sub_end = layout.sub_scale_off + layout.sub_scale_count;
            let sub_raw = raw.get(layout.sub_scale_off..sub_end).unwrap_or(&[]);
            let super_blocks_per_row = bpr.div_ceil(8);
            let mut sb = 0;
            while sb * 8 < bpr {
                let super_scale = fp16_to_f32(u16_at((row * super_blocks_per_row + sb) * 2));
                let start = sb * 8;
                let stop = (sb * 8 + 8).min(bpr);
                for b in start..stop {
                    let u6 = sub_raw.get(row * bpr + b).copied().unwrap_or(0) & 0x3F;
                    if super_scale == 0.0 || u6 == 0 {
                        out[b] = 0.0;
                    } else {
                        out[b] = super_scale * (f32::from(u6) / 32.0);
                    }
                }
                sb += 1;
            }
        }
        Family::G | Family::N | Family::T | Family::C | Family::A => {
            let gpr = layout.groups_per_row;
            let blocks_per_group = layout.group / 32;
            if blocks_per_group == 0 {
                return;
            }
            let mut g = 0;
            while g * blocks_per_group < bpr {
                let raw_s = u16_at((row * gpr + g) * 2);
                let s = if layout.family == Family::A {
                    fp16_to_f32(raw_s)
                } else {
                    bf16_to_f32(raw_s)
                };
                let start = g * blocks_per_group;
                let stop = ((g + 1) * blocks_per_group).min(bpr);
                for b in start..stop {
                    out[b] = s;
                }
                g += 1;
            }
        }
    }
}

/// The regions of a group-scaled payload (`nq4`, `tq`), viewed in place.
#[derive(Clone, Copy, Debug)]
pub struct GroupedRegions<'a> {
    /// `rows * data_bytes_per_row` packed code bytes.
    pub data: &'a [u8],
    /// `rows * groups_per_row` little-endian bf16 scales.
    pub scales: &'a [u8],
    pub groups_per_row: usize,
    /// Blocks sharing one scale; a power of two, so a block's group is a shift.
    pub blocks_per_group: usize,
}

/// Slices the code and scale regions of `raw` for `rows` rows of a group-scaled
/// layout, `None` unless they lie inside `raw` and the groups cover a row.
pub fn grouped_regions<'a>(
    raw: &'a [u8],
    layout: &QuantLayout,
    rows: usize,
    data_bytes_per_row: usize,
) -> Option<GroupedRegions<'a>> {
    let blocks_per_group = layout.group / 32;
    if !blocks_per_group.is_power_of_two()
        || layout.groups_per_row.checked_mul(blocks_per_group)? < layout.blocks_per_row
    {
        return None;
    }
    let data_len = rows.checked_mul(data_bytes_per_row)?;
    let scale_len = rows.checked_mul(layout.groups_per_row)?.checked_mul(2)?;
    Some(GroupedRegions {
        data: raw.get(layout.data_off..layout.data_off.checked_add(data_len)?)?,
        scales: raw.get(layout.scale_off..layout.scale_off.checked_add(scale_len)?)?,
        groups_per_row: layout.groups_per_row,
        blocks_per_group,
    })
}

/// Writes row `row`'s int8 codes for the table families (`nq4`, `tq`),
/// `blocks_per_row * 32` of them, so a row times its block scales is the
/// decoded weight. Other families decode with their own block readers.
pub fn decode_row_codes(
    layout: &QuantLayout,
    raw: &[u8],
    row: usize,
    out: &mut [i8],
) -> Result<(), String> {
    let width = layout.blocks_per_row * 32;
    let out = out
        .get_mut(..width)
        .ok_or_else(|| "row code buffer too short".to_string())?;
    match layout.family {
        Family::N => {
            let start = layout.data_off + row * layout.blocks_per_row * 16;
            let data = raw
                .get(start..start + layout.blocks_per_row * 16)
                .ok_or_else(|| "nq4 data out of range".to_string())?;
            crate::quant::decode_nq4_codes(out, data);
            Ok(())
        }
        Family::T => {
            let supers = layout.blocks_per_row.div_ceil(8);
            let start = layout.data_off + row * supers * TQ_SUPER_BYTES;
            let data = raw
                .get(start..start + supers * TQ_SUPER_BYTES)
                .ok_or_else(|| "tq data out of range".to_string())?;
            let mut codes = [0i8; TQ_SUPER_SIZE];
            for (dst, src) in out
                .chunks_mut(TQ_SUPER_SIZE)
                .zip(data.as_chunks::<TQ_SUPER_BYTES>().0)
            {
                decode_tq_super(&mut codes, src);
                dst.copy_from_slice(&codes[..dst.len()]);
            }
            Ok(())
        }
        Family::C => {
            let b64 = layout.blocks_per_row.div_ceil(2);
            let b64_bytes = tc_block_bytes(layout.bits as u32);
            let start = layout.data_off + row * b64 * b64_bytes;
            let data = raw
                .get(start..start + b64 * b64_bytes)
                .ok_or_else(|| "tc data out of range".to_string())?;
            let mut codes = [0i8; TC_BLOCK_SIZE];
            for (dst, src) in out
                .chunks_mut(TC_BLOCK_SIZE)
                .zip(data.chunks_exact(b64_bytes))
            {
                decode_tc_block_codes(&mut codes, src, layout.bits as u32);
                dst.copy_from_slice(&codes[..dst.len()]);
            }
            Ok(())
        }
        Family::A => {
            let start = layout.data_off + row * layout.blocks_per_row * AQ4_BLOCK_BYTES;
            let data = raw
                .get(start..start + layout.blocks_per_row * AQ4_BLOCK_BYTES)
                .ok_or_else(|| "aq4 data out of range".to_string())?;
            let mut codes = [0u8; AQ4_BLOCK_SIZE];
            for (dst, src) in out
                .chunks_mut(AQ4_BLOCK_SIZE)
                .zip(data.as_chunks::<AQ4_BLOCK_BYTES>().0)
            {
                decode_aq4_block(&mut codes, src);
                for (d, &c) in dst.iter_mut().zip(&codes) {
                    *d = c as i8;
                }
            }
            Ok(())
        }
        _ => Err("row codes are only defined for the nq4, tq, tc and aq4 families".into()),
    }
}

/// Decodes row `row` of a packed 4-bit payload into signed codes in element
/// order: block element `2i` is the low nibble of byte `i`, `2i+1` the high
/// nibble, both sign-extended from four bits.
pub fn decode_packed4_row(layout: &QuantLayout, raw: &[u8], row: usize, out: &mut [i8]) {
    let bpr = layout.blocks_per_row;
    let base = layout.data_off + row * bpr * 16;
    for b in 0..bpr {
        let src = base + b * 16;
        let dst = &mut out[b * 32..b * 32 + 32];
        for i in 0..16 {
            let byte = raw.get(src + i).copied().unwrap_or(0);
            let lo = (byte & 0x0F) as i8;
            let hi = ((byte >> 4) & 0x0F) as i8;
            dst[2 * i] = (lo << 4) >> 4;
            dst[2 * i + 1] = (hi << 4) >> 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed4_layout_for_q8() {
        // q8 4x64: 8 blocks, 16 scale bytes, data at align64(16) = 64.
        let layout = quant_layout(4, 64, DType::Q8, 64 + 8 * 32).expect("layout");
        assert_eq!(layout.family, Family::Q);
        assert_eq!(layout.blocks_per_row, 2);
        assert_eq!(layout.scale_count, 8);
        assert_eq!(layout.data_off, 64);
        assert_eq!(layout.data_bytes, 256);
    }

    #[test]
    fn packed4_layout_for_k4() {
        // k4 4x64: 8 blocks, 1 super block per row, 4 supers = 8 bytes,
        // sub-scales at align64(8) = 64, data at align64(64 + 8) = 128.
        let layout = quant_layout(4, 64, DType::K4, 128 + 8 * 16).expect("layout");
        assert_eq!(layout.family, Family::K);
        assert_eq!(layout.scale_count, 4);
        assert_eq!(layout.sub_scale_off, 64);
        assert_eq!(layout.sub_scale_count, 8);
        assert_eq!(layout.data_off, 128);
    }

    #[test]
    fn sign_extends_nibbles() {
        let mut layout = QuantLayout {
            family: Family::Q,
            bits: 4,
            blocks_per_row: 1,
            block_data_bytes: 16,
            scale_off: 0,
            scale_count: 0,
            sub_scale_off: 0,
            sub_scale_count: 0,
            bias_off: 0,
            group: 0,
            groups_per_row: 0,
            data_off: 0,
            data_bytes: 16,
        };
        layout.blocks_per_row = 1;
        let mut raw = [0u8; 16];
        // byte 0: low nibble 0x8 (-8), high nibble 0xF (-1)
        raw[0] = 0xF8;
        let mut out = [0i8; 32];
        decode_packed4_row(&layout, &raw, 0, &mut out);
        assert_eq!(out[0], -8);
        assert_eq!(out[1], -1);
    }
}
