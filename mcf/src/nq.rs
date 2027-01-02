//! nq4 non-uniform 4-bit group quantization payload codec (MCF v1.4).
//!
//! Each weight is a 4-bit index into the fixed table [`NQ4_LEVELS`], times a
//! bf16 scale per group of 32, 64 or 128 columns. The region layout is gq4's:
//! scales, then 16 bytes per 32-element block with the even element in the
//! low nibble. A uniform grid spends as many codes on the tails as near zero,
//! where most weights sit; the table's levels are denser near zero, so it
//! buys accuracy at the same 4 bits without a per-tensor codebook.

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{bf16_from_f32, bf16_to_f32};
use crate::gptq::HessianFactor;
use crate::le;
use crate::quant_encode::{check_encode_shape, pack_codes};
use crate::quant_payload::{
    QUANT_BLOCK_SIZE, SliceCalibration, align64, checked_add, checked_mul, encode_stacked_chunks,
    encode_stacked_chunks_from_slices, to_usize,
};

const NQ_BASE: u16 = 0x0090;

/// Region offsets of an `nq4` payload: per-group `bf16` scales followed by
/// 64-byte-aligned 4-bit index blocks (16 bytes per 32-element block).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NQPayloadLayout {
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

/// The 16 int8 levels an nq4 index selects, ascending. The table is
/// llama.cpp's IQ4_NL table (`kvalues_iq4nl`), fitted there to the
/// block-normalised weights of real checkpoints. Being int8, it decodes exactly
/// into the runtime's int8 block cache.
pub const NQ4_LEVELS: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// nq4 dtype for a group size (32, 64 or 128).
pub fn nq_dtype(group: u32) -> Result<DType> {
    match group {
        32 => Ok(DType(NQ_BASE)),
        64 => Ok(DType(NQ_BASE + 1)),
        128 => Ok(DType(NQ_BASE + 2)),
        _ => Err(McfError::InvalidInput(
            "mcf: nq4 group size unsupported (use 32, 64 or 128)",
        )),
    }
}

/// Group size of an nq4 dtype.
pub fn nq_group(dtype: DType) -> Option<u32> {
    match dtype.0.checked_sub(NQ_BASE)? {
        0 => Some(32),
        1 => Some(64),
        2 => Some(128),
        _ => None,
    }
}

/// Whether `dtype` is in the nq4 family.
pub fn is_nq_dtype(dtype: DType) -> bool {
    nq_group(dtype).is_some()
}

/// Method name, e.g. `nq4-32`. `None` for other dtypes.
pub fn nq_name(dtype: DType) -> Option<String> {
    nq_group(dtype).map(|group| format!("nq4-{group}"))
}

/// Region layout of an nq4 payload.
pub fn nq_payload_layout_for(shape: &[u64], dtype: DType) -> Result<NQPayloadLayout> {
    let group = nq_group(dtype).ok_or(McfError::InvalidInput("mcf: dtype is not nq4"))?;
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }
    let bits = 4u32;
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

    Ok(NQPayloadLayout {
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

/// Writes the 32 int8 levels of one 16-byte block of indices.
pub fn decode_nq_block(dst: &mut [i8; 32], src: &[u8]) {
    for (pair, &byte) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(src.iter().take(16))
    {
        pair[0] = NQ4_LEVELS[usize::from(byte & 0x0F)];
        pair[1] = NQ4_LEVELS[usize::from(byte >> 4)];
    }
}

/// Decodes one row of an nq4 payload using `w = group_scale * level[index]`.
pub fn decode_nq_row(
    payload: &[u8],
    layout: &NQPayloadLayout,
    row: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes || layout.bits != 4 || layout.group == 0 {
        return Err(McfError::Corrupt(
            "mcf: nq4 payload does not match its layout",
        ));
    }
    let rows = (layout.scale_bytes / 2)
        .checked_div(layout.groups_per_row)
        .ok_or(McfError::Corrupt("mcf: nq4 layout has no groups"))?;
    if row as u64 >= rows {
        return Err(McfError::Corrupt("mcf: nq4 row out of range"));
    }
    if dst.len() < cols || cols as u64 > layout.blocks_per_row * 32 {
        return Err(McfError::InvalidInput("mcf: nq4 row width mismatch"));
    }
    let blocks = to_usize(layout.blocks_per_row)?;
    let groups = to_usize(layout.groups_per_row)?;
    let group = layout.group as usize;
    let data_off = to_usize(layout.data_off)?;
    let mut levels = [0i8; 32];
    for block in 0..blocks {
        let start = data_off + (row * blocks + block) * 16;
        let src = payload
            .get(start..start + 16)
            .ok_or(McfError::Corrupt("mcf: nq4 payload truncated"))?;
        decode_nq_block(&mut levels, src);
        for (i, &level) in levels.iter().enumerate() {
            let col = block * 32 + i;
            if col >= cols {
                break;
            }
            let scale_bits = le::u16_at(payload, (row * groups + col / group) * 2)
                .ok_or(McfError::Corrupt("mcf: nq4 scale out of bounds"))?;
            dst[col] = bf16_to_f32(scale_bits) * f32::from(level);
        }
    }
    Ok(())
}

/// Index of the level nearest `v`.
fn nearest_level(v: f32) -> u8 {
    // Midpoints between neighbouring levels; the index is how many lie below.
    const MID: [f32; 15] = {
        let mut mid = [0f32; 15];
        let mut i = 0;
        while i < 15 {
            mid[i] = (NQ4_LEVELS[i] as f32 + NQ4_LEVELS[i + 1] as f32) * 0.5;
            i += 1;
        }
        mid
    };
    MID.partition_point(|&m| m < v) as u8
}

/// The level index nearest `value` under scale `s`, and its coded value.
fn round(value: f32, s: f32) -> (u8, f32) {
    if s == 0.0 {
        return (nearest_level(0.0), 0.0);
    }
    let i = nearest_level(value / s);
    (i, s * f32::from(NQ4_LEVELS[usize::from(i)]))
}

/// Per-element error weights: `x^2` when uncalibrated, or
/// `importance[i] * sqrt(sigma^2 + x_i^2)` (with `sigma^2 = 2 * mean(x^2)`)
/// when activation importance is supplied, preventing small weights on
/// high-activation outlier channels from losing their activation weight.
fn weights(x: &[f32], importance: Option<&[f32]>, w: &mut Vec<f64>) {
    w.clear();
    match importance {
        Some(imp) => {
            let sigma2 = if x.is_empty() {
                0.0
            } else {
                2.0 * x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64
            };
            w.extend(x.iter().enumerate().map(|(i, &v)| {
                let m = imp.get(i).map_or(1.0, |&m| f64::from(m));
                m * (sigma2 + f64::from(v) * f64::from(v)).sqrt()
            }));
        }
        None => {
            w.extend(x.iter().map(|&v| f64::from(v) * f64::from(v)));
        }
    }
}

/// Assigns every value its nearest level under scale `s` and returns the
/// weighted squared error.
fn assign(x: &[f32], w: &[f64], idx: &mut [u8], s: f32) -> f64 {
    let inv = 1.0 / s;
    let mut error = 0f64;
    for ((slot, &value), &wi) in idx.iter_mut().zip(x).zip(w) {
        let i = nearest_level(value * inv);
        *slot = i;
        let diff = f64::from(value) - f64::from(s) * f64::from(NQ4_LEVELS[usize::from(i)]);
        error += wi * diff * diff;
    }
    error
}

/// The weighted least-squares scale for fixed indices.
fn refit(x: &[f32], w: &[f64], idx: &[u8]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for ((&value, &i), &w) in x.iter().zip(idx).zip(w) {
        let level = f64::from(NQ4_LEVELS[usize::from(i)]);
        num += w * f64::from(value) * level;
        den += w * level * level;
    }
    if den > 0.0 { (num / den) as f32 } else { 0.0 }
}

/// Fits one group: searches the scale around both table ends (the table is
/// asymmetric, so the largest |x| may sit better on -127 or on 113), refits
/// it by least squares, then picks the best of the three nearest bf16 scales.
/// Returns the bf16 scale bits; `idx` holds the indices for that scale.
fn fit_group(x: &[f32], importance: Option<&[f32]>, idx: &mut [u8]) -> u16 {
    let mut xm = 0f32;
    for &value in x {
        if value.abs() > xm.abs() {
            xm = value;
        }
    }
    if xm == 0.0 {
        idx.fill(nearest_level(0.0));
        return 0;
    }
    let mut w = Vec::with_capacity(x.len());
    weights(x, importance, &mut w);
    let mut tmp = vec![0u8; x.len()];
    let mut best_s = 0f32;
    let mut best_error = f64::INFINITY;
    for anchor in [NQ4_LEVELS[0], NQ4_LEVELS[15]] {
        let base = xm / f32::from(anchor);
        for step in 0..=30 {
            let s = base * (0.7 + 0.02 * step as f32);
            assign(x, &w, &mut tmp, s);
            let fitted = refit(x, &w, &tmp);
            for candidate in [s, fitted] {
                if candidate == 0.0 || !candidate.is_finite() {
                    continue;
                }
                let error = assign(x, &w, &mut tmp, candidate);
                if error < best_error {
                    best_error = error;
                    best_s = candidate;
                }
            }
        }
    }
    let h = bf16_from_f32(best_s);
    let mut best = h;
    best_error = f64::INFINITY;
    for candidate in [h.wrapping_sub(1), h, h.wrapping_add(1)] {
        let s = bf16_to_f32(candidate);
        if candidate & 0x7F80 == 0x7F80 || (candidate ^ h) & 0x8000 != 0 || s == 0.0 {
            continue;
        }
        let error = assign(x, &w, &mut tmp, s);
        if error < best_error {
            best_error = error;
            best = candidate;
            idx.copy_from_slice(&tmp);
        }
    }
    best
}

/// Quantizes a row-major rank-2 tensor to an nq4 payload.
pub fn encode_nq_tensor(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: u32,
) -> Result<(DType, Vec<u8>)> {
    encode_nq_tensor_weighted(src, rows, cols, group, None)
}

/// [`encode_nq_tensor`] with a per-column importance, typically each input
/// channel's mean square over calibration activations, multiplying every
/// weight's share of the error.
pub fn encode_nq_tensor_weighted(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: u32,
    importance: Option<&[f32]>,
) -> Result<(DType, Vec<u8>)> {
    encode(src, rows, cols, group, importance, None)
}

/// [`encode_nq_tensor_weighted`] with error feedback: each row is swept with
/// `factor`, built from the same matrix's calibration inputs, so rounding
/// error moves onto the columns the inputs let absorb it (see
/// [`HessianFactor`]).
pub fn encode_nq_tensor_calibrated(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: u32,
    importance: Option<&[f32]>,
    factor: &HessianFactor,
) -> Result<(DType, Vec<u8>)> {
    encode(src, rows, cols, group, importance, Some(factor))
}

fn encode(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: u32,
    importance: Option<&[f32]>,
    factor: Option<&HessianFactor>,
) -> Result<(DType, Vec<u8>)> {
    let calibration = SliceCalibration {
        importance,
        own_importance: None,
        factor: factor.map(std::borrow::Cow::Borrowed),
    };
    encode_nq_tensor_stacked(src, 1, rows, cols, group, |_| Ok(calibration.clone()))
}

/// Quantizes a rank-3 [experts, rows_per_expert, cols] tensor to an nq4
/// payload. slice supplies the importance and calibration factor for each
/// expert index.
pub fn encode_nq_tensor_stacked<'a, F>(
    src: &[f32],
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    group: u32,
    slice: F,
) -> Result<(DType, Vec<u8>)>
where
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
{
    let rows = experts
        .checked_mul(rows_per_expert)
        .ok_or(McfError::InvalidInput("mcf: nq4 tensor too large"))?;
    check_encode_shape(src, rows, cols)?;
    encode_nq_stacked_impl(
        Some(src),
        |_, _| unreachable!(),
        experts,
        rows_per_expert,
        cols,
        group,
        slice,
    )
}

/// Like [`encode_nq_tensor_stacked`], loading one `[rows_per_expert, cols]` slice
/// at a time from `load_slice`.
pub fn encode_nq_tensor_stacked_from_slices<'a, L, F>(
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    group: u32,
    load_slice: L,
    slice: F,
) -> Result<(DType, Vec<u8>)>
where
    L: Fn(usize, &mut [f32]) -> Result<()> + Sync,
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
{
    if cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid nq4 shape"));
    }
    encode_nq_stacked_impl(
        None,
        load_slice,
        experts,
        rows_per_expert,
        cols,
        group,
        slice,
    )
}

fn encode_nq_stacked_impl<'a, L, F>(
    src: Option<&[f32]>,
    load_slice: L,
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    group: u32,
    slice: F,
) -> Result<(DType, Vec<u8>)>
where
    L: Fn(usize, &mut [f32]) -> Result<()> + Sync,
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
{
    let dtype = nq_dtype(group)?;
    if experts == 0 || rows_per_expert == 0 {
        return Err(McfError::InvalidInput("mcf: invalid nq4 stacked shape"));
    }
    let layout = nq_payload_layout_for(
        &[experts as u64, rows_per_expert as u64, cols as u64],
        dtype,
    )?;
    let mut payload = vec![0u8; to_usize(layout.total_bytes)?];
    let scale_len = to_usize(layout.scale_bytes)?;
    let data_off = to_usize(layout.data_off)?;
    let groups = to_usize(layout.groups_per_row)?;
    let blocks = to_usize(layout.blocks_per_row)?;
    let group = group as usize;
    let encode_rows_fn = |slice_src: &[f32],
                          rows: usize,
                          calibration: &SliceCalibration<'_>,
                          scales: &mut [u8],
                          data: &mut [u8]| {
        encode_nq_rows(
            slice_src,
            rows,
            cols,
            group,
            groups,
            blocks,
            calibration,
            scales,
            data,
        )
    };
    if let Some(src) = src {
        encode_stacked_chunks(
            src,
            experts,
            rows_per_expert,
            cols,
            groups,
            blocks * 16,
            &mut payload,
            scale_len,
            data_off,
            slice,
            encode_rows_fn,
        )?;
    } else {
        encode_stacked_chunks_from_slices(
            load_slice,
            experts,
            rows_per_expert,
            cols,
            groups,
            blocks * 16,
            &mut payload,
            scale_len,
            data_off,
            slice,
            encode_rows_fn,
        )?;
    }
    Ok((dtype, payload))
}

#[allow(clippy::too_many_arguments)]
fn encode_nq_rows(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    groups: usize,
    blocks: usize,
    calibration: &SliceCalibration<'_>,
    scale_slice: &mut [u8],
    data_slice: &mut [u8],
) -> Result<()> {
    let importance = calibration
        .importance
        .or(calibration.own_importance.as_deref());
    if importance.is_some_and(|m| m.len() != cols) {
        return Err(McfError::InvalidInput(
            "mcf: nq4 importance length is not cols",
        ));
    }
    let factor = calibration.factor.as_deref();
    if factor.is_some_and(|f| f.cols() != cols) {
        return Err(McfError::InvalidInput("mcf: nq4 factor width is not cols"));
    }
    let mut q = [0i8; 32];
    if let Some(factor) = factor {
        const TILE: usize = 32;
        let stride = blocks * 32;
        let mut idx_tile = vec![0u8; TILE * stride];
        let mut work = vec![0f32; TILE * cols];
        let mut fit_idx = vec![0u8; group];
        let mut base = 0usize;
        while base < rows {
            let take = (rows - base).min(TILE);
            work[..take * cols].copy_from_slice(&src[base * cols..(base + take) * cols]);
            idx_tile[..take * stride].fill(nearest_level(0.0));
            let mut status = Ok(());
            factor.sweep_rows_blocked(
                &mut work[..take * cols],
                take,
                group,
                stride,
                |r, g, x| {
                    let c0 = g * group;
                    let h = fit_group(
                        x,
                        importance.map(|m| &m[c0..c0 + x.len()]),
                        &mut fit_idx[..x.len()],
                    );
                    if le::set_u16(scale_slice, ((base + r) * groups + g) * 2, h).is_none() {
                        status = Err(McfError::InvalidInput("mcf: nq4 payload too large"));
                    }
                    bf16_to_f32(h)
                },
                round,
                &mut idx_tile[..take * stride],
            );
            status?;
            for r in 0..take {
                let local_row = base + r;
                let idx = &idx_tile[r * stride..(r + 1) * stride];
                for block in 0..blocks {
                    for (slot, &i) in q.iter_mut().zip(&idx[block * 32..(block + 1) * 32]) {
                        *slot = i as i8;
                    }
                    let offset = (local_row * blocks + block) * 16;
                    pack_codes(&mut data_slice[offset..offset + 16], &q, 4)?;
                }
            }
            base += take;
        }
        return Ok(());
    }
    let mut idx = vec![0u8; blocks * 32];
    for local_row in 0..rows {
        let row_src = &src[local_row * cols..(local_row + 1) * cols];
        idx.fill(nearest_level(0.0));
        for g in 0..groups {
            let c0 = g * group;
            let c1 = (c0 + group).min(cols);
            let h = fit_group(
                &row_src[c0..c1],
                importance.map(|m| &m[c0..c1]),
                &mut idx[c0..c1],
            );
            le::set_u16(scale_slice, (local_row * groups + g) * 2, h)
                .ok_or(McfError::InvalidInput("mcf: nq4 payload too large"))?;
        }
        for block in 0..blocks {
            for (slot, &i) in q.iter_mut().zip(&idx[block * 32..(block + 1) * 32]) {
                *slot = i as i8;
            }
            let offset = (local_row * blocks + block) * 16;
            pack_codes(&mut data_slice[offset..offset + 16], &q, 4)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, cols: usize) -> Vec<f32> {
        // A deterministic heavy-tailed spread with a few outliers per row.
        (0..rows * cols)
            .map(|i| {
                let t = ((i as u64).wrapping_mul(2_654_435_761) % 10_007) as f32 / 10_007.0;
                let v = (t - 0.5) * 2.0;
                if i % 97 == 0 { v * 6.0 } else { v * v * v }
            })
            .collect()
    }

    #[test]
    fn dtype_ids_round_trip() {
        for (group, id) in [(32, 0x90), (64, 0x91), (128, 0x92)] {
            let dtype = nq_dtype(group).unwrap();
            assert_eq!(dtype.0, id);
            assert_eq!(nq_group(dtype), Some(group));
            assert_eq!(nq_name(dtype).unwrap(), format!("nq4-{group}"));
        }
        assert!(nq_dtype(16).is_err());
        assert_eq!(nq_group(DType(0x93)), None);
        assert_eq!(nq_group(DType(0x8F)), None);
    }

    #[test]
    fn layout_matches_bits_per_weight() {
        // 4 bits plus a bf16 scale per group, rows of 256 columns.
        for (group, bpw) in [(32u32, 4.5f64), (64, 4.25), (128, 4.125)] {
            let dtype = nq_dtype(group).unwrap();
            let layout = nq_payload_layout_for(&[64, 256], dtype).unwrap();
            let bits = (layout.scale_bytes + layout.data_bytes) as f64 * 8.0 / (64.0 * 256.0);
            assert_eq!(bits, bpw);
            assert_eq!(layout.data_off % 64, 0);
        }
    }

    #[test]
    fn every_level_survives_an_exact_round_trip() {
        // A row holding each level times a bf16-exact scale must decode exactly.
        let scale = 0.0078125f32;
        let src: Vec<f32> = (0..32)
            .map(|i| f32::from(NQ4_LEVELS[i % 16]) * scale)
            .collect();
        let (dtype, payload) = encode_nq_tensor(&src, 1, 32, 32).unwrap();
        let layout = nq_payload_layout_for(&[1, 32], dtype).unwrap();
        let mut out = vec![0f32; 32];
        decode_nq_row(&payload, &layout, 0, 32, &mut out).unwrap();
        assert_eq!(out, src);
    }

    #[test]
    fn beats_uniform_4bit_at_the_same_group() {
        // The point of the table: lower weighted error than a uniform 4-bit
        // grid at equal bytes, on a heavy-tailed sample.
        let (rows, cols) = (32, 512);
        let src = sample(rows, cols);
        let weighted = |out: &[f32]| -> f64 {
            src.iter()
                .zip(out)
                .map(|(&x, &y)| f64::from(x) * f64::from(x) * f64::from(x - y).powi(2))
                .sum()
        };
        let (dtype, payload) = encode_nq_tensor(&src, rows, cols, 32).unwrap();
        let layout = nq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
        let mut nq = vec![0f32; rows * cols];
        for r in 0..rows {
            decode_nq_row(
                &payload,
                &layout,
                r,
                cols,
                &mut nq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let mut uniform = vec![0f32; rows * cols];
        for (src_grp, dst_grp) in src
            .as_chunks::<32>()
            .0
            .iter()
            .zip(uniform.as_chunks_mut::<32>().0)
        {
            let amax = src_grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = bf16_to_f32(bf16_from_f32(amax / 7.5));
            if scale != 0.0 {
                for (d, &v) in dst_grp.iter_mut().zip(src_grp) {
                    let q = (v / scale).round().clamp(-8.0, 7.0);
                    *d = q * scale;
                }
            }
        }
        let (e_nq, e_unif) = (weighted(&nq), weighted(&uniform));
        assert!(
            e_nq < e_unif,
            "nq4 {e_nq:e} not below uniform 4-bit {e_unif:e}"
        );
    }

    #[test]
    fn a_zero_group_and_a_ragged_tail_decode_cleanly() {
        let (rows, cols) = (2, 70);
        let mut src = sample(rows, cols);
        src[..32].fill(0.0);
        let (dtype, payload) = encode_nq_tensor(&src, rows, cols, 32).unwrap();
        let layout = nq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
        let mut out = vec![f32::NAN; cols];
        decode_nq_row(&payload, &layout, 0, cols, &mut out).unwrap();
        assert!(out[..32].iter().all(|&v| v == 0.0));
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(decode_nq_row(&payload, &layout, 2, cols, &mut out).is_err());
        assert!(decode_nq_row(&payload[1..], &layout, 0, cols, &mut out).is_err());
    }
    #[test]
    fn stacked_encode_matches_flat_rows_and_slices_independently() {
        let (experts, rows, cols) = (3usize, 4usize, 64usize);
        let src = sample(experts * rows, cols);
        let (dtype, flat) = encode_nq_tensor(&src, experts * rows, cols, 32).unwrap();
        let (stacked_dtype, stacked) =
            encode_nq_tensor_stacked(&src, experts, rows, cols, 32, |_| {
                Ok(SliceCalibration::default())
            })
            .unwrap();
        assert_eq!(dtype, stacked_dtype);
        assert_eq!(flat, stacked);
        let imp: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 7) as f32).collect();
        let (_, one) = encode_nq_tensor_stacked(&src, experts, rows, cols, 32, |e| {
            Ok(SliceCalibration {
                importance: (e == 1).then_some(imp.as_slice()),
                own_importance: None,
                factor: None,
            })
        })
        .unwrap();
        let layout =
            nq_payload_layout_for(&[experts as u64, rows as u64, cols as u64], dtype).unwrap();
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        let mut changed = false;
        for expert in 0..experts {
            for r in 0..rows {
                let row = expert * rows + r;
                decode_nq_row(&flat, &layout, row, cols, &mut a).unwrap();
                decode_nq_row(&one, &layout, row, cols, &mut b).unwrap();
                if expert == 1 {
                    changed |= a != b;
                } else {
                    assert_eq!(a, b, "row {row} changed outside expert 1");
                }
            }
        }
        assert!(changed, "importance changed no row of expert 1");
    }
    #[test]
    fn stacked_calibrated_encode_matches_flat_and_isolates_slices() {
        let (experts, rows, cols) = (2usize, 3usize, 128usize);
        let src = sample(experts * rows, cols);
        let build_h = |adjacent: f32| -> Vec<f32> {
            let mut h = vec![0f32; cols * cols];
            for i in 0..cols {
                h[i * cols + i] = 2.0;
                if i + 1 < cols {
                    h[i * cols + i + 1] = adjacent;
                    h[(i + 1) * cols + i] = adjacent;
                }
            }
            h
        };
        let h1 = build_h(0.5);
        let factor = HessianFactor::from_hessian(&h1, cols, 0.3, false).unwrap();
        let (dtype, flat) =
            encode_nq_tensor_calibrated(&src, experts * rows, cols, 32, None, &factor).unwrap();
        let (_, stacked) = encode_nq_tensor_stacked(&src, experts, rows, cols, 32, |_| {
            Ok(SliceCalibration {
                importance: None,
                own_importance: None,
                factor: Some(std::borrow::Cow::Borrowed(&factor)),
            })
        })
        .unwrap();
        assert_eq!(flat, stacked);
        let h2 = build_h(-0.5);
        let factor2 = HessianFactor::from_hessian(&h2, cols, 0.3, false).unwrap();
        let (_, one) = encode_nq_tensor_stacked(&src, experts, rows, cols, 32, |e| {
            Ok(SliceCalibration {
                importance: None,
                own_importance: None,
                factor: Some(std::borrow::Cow::Borrowed(if e == 1 {
                    &factor2
                } else {
                    &factor
                })),
            })
        })
        .unwrap();
        let layout =
            nq_payload_layout_for(&[experts as u64, rows as u64, cols as u64], dtype).unwrap();
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        let mut changed = false;
        for expert in 0..experts {
            for r in 0..rows {
                let row = expert * rows + r;
                decode_nq_row(&flat, &layout, row, cols, &mut a).unwrap();
                decode_nq_row(&one, &layout, row, cols, &mut b).unwrap();
                if expert == 1 {
                    changed |= a != b;
                } else {
                    assert_eq!(a, b, "row {row} changed outside expert 1");
                }
            }
        }
        assert!(changed, "different factor changed no row of expert 1");
    }

    #[test]
    fn high_importance_small_weights_are_not_drowned_out_by_quiet_outliers() {
        // Column 0 is a massive-activation channel (imp = 250) with moderate
        // weight 0.015; column 1 is a near-silent channel (imp = 0.01) with a
        // large weight 0.45. Importance-weighted fitting must preserve column 0
        // relative to uncalibrated fitting.
        let mut src = vec![0.008f32; 32];
        src[0] = 0.015;
        src[1] = 0.45;
        let mut imp = vec![1.0f32; 32];
        imp[0] = 250.0;
        imp[1] = 0.01;

        let (dt, uncal) = encode_nq_tensor(&src, 1, 32, 32).unwrap();
        let (_, cal) = encode_nq_tensor_weighted(&src, 1, 32, 32, Some(&imp)).unwrap();
        let layout = nq_payload_layout_for(&[1, 32], dt).unwrap();
        let (mut dec_uncal, mut dec_cal) = (vec![0f32; 32], vec![0f32; 32]);
        decode_nq_row(&uncal, &layout, 0, 32, &mut dec_uncal).unwrap();
        decode_nq_row(&cal, &layout, 0, 32, &mut dec_cal).unwrap();

        let act_mse = |dec: &[f32]| -> f64 {
            src.iter()
                .zip(dec)
                .zip(&imp)
                .map(|((&x, &y), &w)| f64::from(w) * f64::from(x - y).powi(2))
                .sum()
        };
        assert!(
            act_mse(&dec_cal) < act_mse(&dec_uncal),
            "calibrated act_mse {} not below uncalibrated {}",
            act_mse(&dec_cal),
            act_mse(&dec_uncal)
        );
    }
}
