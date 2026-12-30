//! tq ternary group quantization payload codec (MCF v1.4).
//!
//! Each weight is -1, 0 or +1 times a bf16 scale per group of 64, 128 or 256
//! columns. Five ternary digits share a byte (3^5 = 243 <= 256), so a
//! 256-element super-block of a row is 52 bytes: element `e` is base-3 digit
//! `e % 5` of byte `e / 5`, stored as `t + 1`. That is 1.625 bits per weight
//! before scales, the only way below two bits that keeps a whole weight per
//! code and decodes exactly into the runtime's int8 block cache.
//!
//! Layout: bf16 scales, `rows * ceil(cols / group)` of them, then at the next
//! 64-byte boundary the super-blocks, `ceil(cols / 256)` per row, row major.
//! Padding past `cols` is written as 0.

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{bf16_from_f32, bf16_to_f32};
use crate::gptq::HessianFactor;
use crate::le;
use crate::quant_encode::check_encode_shape;
use crate::quant_payload::{
    QUANT_BLOCK_SIZE, SliceCalibration, align64, checked_add, checked_mul, encode_stacked_chunks,
    encode_stacked_chunks_from_slices, to_usize,
};

const TQ_BASE: u16 = 0x00A0;

/// Elements per super-block.
pub const TQ_SUPER_SIZE: usize = 256;
/// Bytes per super-block: 51 full bytes of five digits, and one holding the
/// last element.
pub const TQ_SUPER_BYTES: usize = 52;

const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// tq dtype for a group size (64, 128 or 256).
pub fn tq_dtype(group: u32) -> Result<DType> {
    match group {
        64 => Ok(DType(TQ_BASE)),
        128 => Ok(DType(TQ_BASE + 1)),
        256 => Ok(DType(TQ_BASE + 2)),
        _ => Err(McfError::InvalidInput(
            "mcf: tq group size unsupported (use 64, 128 or 256)",
        )),
    }
}

/// Group size of a tq dtype.
pub fn tq_group(dtype: DType) -> Option<u32> {
    match dtype.0.checked_sub(TQ_BASE)? {
        0 => Some(64),
        1 => Some(128),
        2 => Some(256),
        _ => None,
    }
}

/// Whether `dtype` is in the tq family.
pub fn is_tq_dtype(dtype: DType) -> bool {
    tq_group(dtype).is_some()
}

/// Method name, e.g. `tq-128`. `None` for other dtypes.
pub fn tq_name(dtype: DType) -> Option<String> {
    tq_group(dtype).map(|group| format!("tq-{group}"))
}

/// Region offsets of a tq payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TQPayloadLayout {
    pub group: u32,
    pub groups_per_row: u64,
    /// 32-element blocks per row, for the runtime's block cache.
    pub blocks_per_row: u64,
    pub supers_per_row: u64,
    pub scale_off: u64,
    pub scale_bytes: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub total_bytes: u64,
}

/// Computes the region layout for a rank-2 or rank-3 tq tensor.
pub fn tq_payload_layout_for(shape: &[u64], dtype: DType) -> Result<TQPayloadLayout> {
    let group = tq_group(dtype).ok_or(McfError::InvalidInput("mcf: dtype is not tq"))?;
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }
    let too_large = || McfError::InvalidInput("mcf: quant tensor too large");
    let groups_per_row = cols.div_ceil(u64::from(group));
    let supers_per_row = cols.div_ceil(TQ_SUPER_SIZE as u64);
    let scale_bytes = checked_mul(rows, groups_per_row)
        .and_then(|n| checked_mul(n, 2))
        .ok_or_else(too_large)?;
    let data_bytes = checked_mul(rows, supers_per_row)
        .and_then(|n| checked_mul(n, TQ_SUPER_BYTES as u64))
        .ok_or_else(too_large)?;
    let data_off = align64(scale_bytes).ok_or_else(too_large)?;
    let total_bytes = checked_add(data_off, data_bytes).ok_or_else(too_large)?;
    Ok(TQPayloadLayout {
        group,
        groups_per_row,
        blocks_per_row: cols.div_ceil(QUANT_BLOCK_SIZE),
        supers_per_row,
        scale_off: 0,
        scale_bytes,
        data_off,
        data_bytes,
        total_bytes,
    })
}

/// Decodes one 52-byte super-block into 256 values in {-1, 0, 1}.
///
/// Any byte decodes deterministically: digit `d` is `(byte / 3^d) % 3`, so a
/// writer's out-of-range byte (above 242) cannot index past anything.
pub fn decode_tq_super(dst: &mut [i8; TQ_SUPER_SIZE], src: &[u8]) {
    for (e, slot) in dst.iter_mut().enumerate() {
        let byte = src.get(e / 5).copied().unwrap_or(1);
        *slot = ((byte / POW3[e % 5]) % 3) as i8 - 1;
    }
}

/// Writes the ternary values of row `row` into `dst`, `supers_per_row * 256`
/// of them, padding included.
pub fn decode_tq_row_codes(
    payload: &[u8],
    layout: &TQPayloadLayout,
    row: usize,
    dst: &mut [i8],
) -> Result<()> {
    let supers = to_usize(layout.supers_per_row)?;
    if dst.len() < supers * TQ_SUPER_SIZE {
        return Err(McfError::InvalidInput("mcf: tq destination too small"));
    }
    let start = to_usize(layout.data_off)? + row * supers * TQ_SUPER_BYTES;
    let src = payload
        .get(start..start + supers * TQ_SUPER_BYTES)
        .ok_or(McfError::Corrupt("mcf: tq payload truncated"))?;
    for (out, bytes) in dst
        .as_chunks_mut::<TQ_SUPER_SIZE>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<TQ_SUPER_BYTES>().0)
    {
        decode_tq_super(out, bytes);
    }
    Ok(())
}

/// Decodes one row of a tq payload using `w = group_scale * t`.
pub fn decode_tq_row(
    payload: &[u8],
    layout: &TQPayloadLayout,
    row: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes || layout.group == 0 {
        return Err(McfError::Corrupt(
            "mcf: tq payload does not match its layout",
        ));
    }
    let rows = (layout.scale_bytes / 2)
        .checked_div(layout.groups_per_row)
        .ok_or(McfError::Corrupt("mcf: tq layout has no groups"))?;
    if row as u64 >= rows {
        return Err(McfError::Corrupt("mcf: tq row out of range"));
    }
    if dst.len() < cols || cols as u64 > layout.supers_per_row * TQ_SUPER_SIZE as u64 {
        return Err(McfError::InvalidInput("mcf: tq row width mismatch"));
    }
    let mut codes = vec![0i8; to_usize(layout.supers_per_row)? * TQ_SUPER_SIZE];
    decode_tq_row_codes(payload, layout, row, &mut codes)?;
    let groups = to_usize(layout.groups_per_row)?;
    let group = layout.group as usize;
    for (col, (slot, &t)) in dst.iter_mut().zip(&codes).take(cols).enumerate() {
        let scale_bits = le::u16_at(payload, (row * groups + col / group) * 2)
            .ok_or(McfError::Corrupt("mcf: tq scale out of bounds"))?;
        *slot = bf16_to_f32(scale_bits) * f32::from(t);
    }
    Ok(())
}

/// Weighted squared error of `x` coded as ternary under scale `s`, filling
/// `t` with the nearest of -s, 0 and s. A missing importance weighs every
/// element as one.
fn assign(x: &[f32], importance: Option<&[f32]>, t: &mut [i8], s: f32) -> f64 {
    let mut error = 0f64;
    for (i, (slot, &value)) in t.iter_mut().zip(x).enumerate() {
        let w = importance
            .and_then(|m| m.get(i))
            .map_or(1.0, |&m| f64::from(m));
        let (code, coded) = round(value, s);
        *slot = code;
        let diff = f64::from(value) - f64::from(coded);
        error += w * diff * diff;
    }
    error
}

/// The ternary code nearest `value` under scale `s`, and its coded value.
fn round(value: f32, s: f32) -> (i8, f32) {
    let code: i8 = if value.abs() > 0.5 * s {
        if value > 0.0 { 1 } else { -1 }
    } else {
        0
    };
    (code, s * f32::from(code))
}

/// Fits one group. For any scale each value's best code is its nearest, so
/// whatever the weights `w`, the nonzero codes sit on the `k` largest
/// magnitudes for some `k`. With them, the weighted squared error is
/// `sum(w x^2) - S_k^2 / W_k`, where `S_k = sum(w |x|)` and `W_k = sum(w)`
/// over those `k`, so the exact minimum is the `k` maximising `S_k^2 / W_k`,
/// at scale `S_k / W_k`. The scale is then rounded to the best of its three
/// nearest bf16 values. Returns the bf16 bits; `t` holds the codes for it.
fn fit_group(
    x: &[f32],
    importance: Option<&[f32]>,
    t: &mut [i8],
    order: &mut Vec<(f32, f64)>,
) -> u16 {
    order.clear();
    order.extend(x.iter().enumerate().map(|(i, v)| {
        let w = importance
            .and_then(|m| m.get(i))
            .map_or(1.0, |&m| f64::from(m));
        (v.abs(), w)
    }));
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (mut sum, mut weight, mut best_gain, mut best_s) = (0f64, 0f64, 0f64, 0f64);
    for &(m, w) in order.iter() {
        sum += w * f64::from(m);
        weight += w;
        if weight <= 0.0 {
            continue;
        }
        let gain = sum * sum / weight;
        if gain > best_gain {
            best_gain = gain;
            best_s = sum / weight;
        }
    }
    if best_s == 0.0 {
        t.fill(0);
        return 0;
    }
    let h = bf16_from_f32(best_s as f32);
    let mut tmp = vec![0i8; x.len()];
    let mut best = h;
    let mut best_error = f64::INFINITY;
    for candidate in [h.wrapping_sub(1), h, h.wrapping_add(1)] {
        let s = bf16_to_f32(candidate);
        if candidate & 0x7F80 == 0x7F80 || candidate & 0x8000 != 0 || s == 0.0 {
            continue;
        }
        let error = assign(x, importance, &mut tmp, s);
        if error < best_error {
            best_error = error;
            best = candidate;
            t.copy_from_slice(&tmp);
        }
    }
    best
}

/// Packs 256 ternary values into one super-block.
fn pack_super(dst: &mut [u8], t: &[i8]) {
    dst.fill(0);
    for (e, &code) in t.iter().enumerate() {
        dst[e / 5] += (code + 1) as u8 * POW3[e % 5];
    }
}

/// Quantizes a row-major rank-2 tensor to a tq payload.
pub fn encode_tq_tensor(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: u32,
) -> Result<(DType, Vec<u8>)> {
    encode_tq_tensor_weighted(src, rows, cols, group, None)
}

/// [`encode_tq_tensor`] with a per-column importance, typically each input
/// channel's mean square over calibration activations, weighting every
/// weight's squared error.
pub fn encode_tq_tensor_weighted(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: u32,
    importance: Option<&[f32]>,
) -> Result<(DType, Vec<u8>)> {
    encode(src, rows, cols, group, importance, None)
}

/// [`encode_tq_tensor_weighted`] with error feedback: each row is swept with
/// `factor`, built from the same matrix's calibration inputs, so rounding
/// error moves onto the columns the inputs let absorb it (see
/// [`HessianFactor`]).
pub fn encode_tq_tensor_calibrated(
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
    encode_tq_tensor_stacked(src, 1, rows, cols, group, |_| Ok(calibration.clone()))
}

/// Quantizes a rank-3 [experts, rows_per_expert, cols] tensor to a tq payload.
pub fn encode_tq_tensor_stacked<'a, F>(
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
        .ok_or(McfError::InvalidInput("mcf: tq tensor too large"))?;
    check_encode_shape(src, rows, cols)?;
    encode_tq_stacked_impl(
        Some(src),
        |_, _| unreachable!(),
        experts,
        rows_per_expert,
        cols,
        group,
        slice,
    )
}

/// Like [`encode_tq_tensor_stacked`], loading one `[rows_per_expert, cols]` slice
/// at a time from `load_slice`.
pub fn encode_tq_tensor_stacked_from_slices<'a, L, F>(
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
        return Err(McfError::InvalidInput("mcf: invalid tq shape"));
    }
    encode_tq_stacked_impl(
        None,
        load_slice,
        experts,
        rows_per_expert,
        cols,
        group,
        slice,
    )
}

fn encode_tq_stacked_impl<'a, L, F>(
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
    let dtype = tq_dtype(group)?;
    if experts == 0 || rows_per_expert == 0 {
        return Err(McfError::InvalidInput("mcf: invalid tq stacked shape"));
    }
    let layout = tq_payload_layout_for(
        &[experts as u64, rows_per_expert as u64, cols as u64],
        dtype,
    )?;
    let mut payload = vec![0u8; to_usize(layout.total_bytes)?];
    let scale_len = to_usize(layout.scale_bytes)?;
    let data_off = to_usize(layout.data_off)?;
    let groups = to_usize(layout.groups_per_row)?;
    let supers = to_usize(layout.supers_per_row)?;
    let group = group as usize;
    let encode_rows_fn = |slice_src: &[f32],
                          rows: usize,
                          calibration: &SliceCalibration<'_>,
                          scales: &mut [u8],
                          data: &mut [u8]| {
        encode_tq_rows(
            slice_src,
            rows,
            cols,
            group,
            groups,
            supers,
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
            supers * TQ_SUPER_BYTES,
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
            supers * TQ_SUPER_BYTES,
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
fn encode_tq_rows(
    src: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    groups: usize,
    supers: usize,
    calibration: &SliceCalibration<'_>,
    scale_slice: &mut [u8],
    data_slice: &mut [u8],
) -> Result<()> {
    let importance = calibration
        .importance
        .or(calibration.own_importance.as_deref());
    if importance.is_some_and(|m| m.len() != cols) {
        return Err(McfError::InvalidInput(
            "mcf: tq importance length is not cols",
        ));
    }
    let factor = calibration.factor.as_deref();
    if factor.is_some_and(|f| f.cols() != cols) {
        return Err(McfError::InvalidInput("mcf: tq factor width is not cols"));
    }
    let mut order = Vec::with_capacity(group);
    if let Some(factor) = factor {
        const TILE: usize = 32;
        let stride = supers * TQ_SUPER_SIZE;
        let mut t_tile = vec![0i8; TILE * stride];
        let mut work = vec![0f32; TILE * cols];
        let mut fit_codes = vec![0i8; group];
        let mut base = 0usize;
        while base < rows {
            let take = (rows - base).min(TILE);
            work[..take * cols].copy_from_slice(&src[base * cols..(base + take) * cols]);
            t_tile[..take * stride].fill(0);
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
                        &mut fit_codes[..x.len()],
                        &mut order,
                    );
                    if le::set_u16(scale_slice, ((base + r) * groups + g) * 2, h).is_none() {
                        status = Err(McfError::InvalidInput("mcf: tq payload too large"));
                    }
                    bf16_to_f32(h)
                },
                round,
                &mut t_tile[..take * stride],
            );
            status?;
            for r in 0..take {
                let local_row = base + r;
                let t = &t_tile[r * stride..(r + 1) * stride];
                for (s, codes) in t.as_chunks::<TQ_SUPER_SIZE>().0.iter().enumerate() {
                    let offset = (local_row * supers + s) * TQ_SUPER_BYTES;
                    pack_super(&mut data_slice[offset..offset + TQ_SUPER_BYTES], codes);
                }
            }
            base += take;
        }
        return Ok(());
    }
    let mut t = vec![0i8; supers * TQ_SUPER_SIZE];
    for local_row in 0..rows {
        let row_src = &src[local_row * cols..(local_row + 1) * cols];
        t.fill(0);
        for g in 0..groups {
            let c0 = g * group;
            let c1 = (c0 + group).min(cols);
            let h = fit_group(
                &row_src[c0..c1],
                importance.map(|m| &m[c0..c1]),
                &mut t[c0..c1],
                &mut order,
            );
            le::set_u16(scale_slice, (local_row * groups + g) * 2, h)
                .ok_or(McfError::InvalidInput("mcf: tq payload too large"))?;
        }
        for (s, codes) in t.as_chunks::<TQ_SUPER_SIZE>().0.iter().enumerate() {
            let offset = (local_row * supers + s) * TQ_SUPER_BYTES;
            pack_super(&mut data_slice[offset..offset + TQ_SUPER_BYTES], codes);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let t = ((i as u64).wrapping_mul(2_654_435_761) % 10_007) as f32 / 10_007.0;
                (t - 0.5) * 2.0
            })
            .collect()
    }

    #[test]
    fn dtype_ids_round_trip() {
        for (group, id) in [(64, 0xA0), (128, 0xA1), (256, 0xA2)] {
            let dtype = tq_dtype(group).unwrap();
            assert_eq!(dtype.0, id);
            assert_eq!(tq_group(dtype), Some(group));
            assert_eq!(tq_name(dtype).unwrap(), format!("tq-{group}"));
        }
        assert!(tq_dtype(32).is_err());
        assert_eq!(tq_group(DType(0xA3)), None);
        assert_eq!(tq_group(DType(0x9F)), None);
    }

    #[test]
    fn layout_matches_bits_per_weight() {
        for (group, bpw) in [(64u32, 1.875f64), (128, 1.75), (256, 1.6875)] {
            let dtype = tq_dtype(group).unwrap();
            let layout = tq_payload_layout_for(&[64, 512], dtype).unwrap();
            let bits = (layout.scale_bytes + layout.data_bytes) as f64 * 8.0 / (64.0 * 512.0);
            assert_eq!(bits, bpw);
            assert_eq!(layout.data_off % 64, 0);
            assert_eq!(layout.blocks_per_row, 16);
        }
    }

    #[test]
    fn every_position_of_a_super_block_round_trips() {
        // All three codes at every one of the 256 positions, including the
        // lone digit in byte 51.
        for shift in 0..3 {
            let t: Vec<i8> = (0..256).map(|e| ((e + shift) % 3) as i8 - 1).collect();
            let mut packed = [0u8; TQ_SUPER_BYTES];
            pack_super(&mut packed, &t);
            assert!(packed.iter().all(|&b| b <= 242));
            let mut out = [0i8; TQ_SUPER_SIZE];
            decode_tq_super(&mut out, &packed);
            assert_eq!(out.as_slice(), t.as_slice());
        }
    }

    #[test]
    fn exact_ternary_input_decodes_exactly() {
        let scale = 0.015625f32;
        let (rows, cols) = (3, 300);
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| f32::from(((i * 7) % 3) as i8 - 1) * scale)
            .collect();
        let (dtype, payload) = encode_tq_tensor(&src, rows, cols, 64).unwrap();
        let layout = tq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
        let mut out = vec![0f32; cols];
        for r in 0..rows {
            decode_tq_row(&payload, &layout, r, cols, &mut out).unwrap();
            assert_eq!(out, src[r * cols..(r + 1) * cols]);
        }
    }

    #[test]
    fn the_fitted_scale_is_the_exact_ternary_optimum() {
        // Brute force over every threshold must not beat the closed form.
        let x = sample(1, 64);
        let mut t = vec![0i8; 64];
        // Uneven importance, as calibration activations give, moves the
        // optimum; the closed form must still match brute force.
        let uneven: Vec<f32> = (0..64)
            .map(|i| 1.0 + ((i * 37) % 11) as f32 * 7.0)
            .collect();
        for importance in [None, Some(uneven.as_slice())] {
            let mut order = Vec::new();
            let h = fit_group(&x, importance, &mut t, &mut order);
            let fitted = assign(&x, importance, &mut t, bf16_to_f32(h));
            let mut best = f64::INFINITY;
            for step in 1..4000 {
                let s = bf16_to_f32(bf16_from_f32(step as f32 * 0.00025));
                best = best.min(assign(&x, importance, &mut [0i8; 64], s));
            }
            assert!(
                fitted <= best * (1.0 + 1e-9),
                "fitted {fitted} above brute {best}"
            );
        }
    }

    #[test]
    fn corrupt_payloads_and_rows_are_refused() {
        let (rows, cols) = (2, 256);
        let src = sample(rows, cols);
        let (dtype, payload) = encode_tq_tensor(&src, rows, cols, 128).unwrap();
        let layout = tq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
        let mut out = vec![0f32; cols];
        assert!(decode_tq_row(&payload, &layout, 2, cols, &mut out).is_err());
        assert!(decode_tq_row(&payload[1..], &layout, 0, cols, &mut out).is_err());
        assert!(decode_tq_row(&payload, &layout, 0, cols + 1, &mut vec![0f32; 600]).is_err());
    }
    #[test]
    fn stacked_encode_matches_flat_rows_and_slices_independently() {
        let (experts, rows, cols) = (3usize, 4usize, 64usize);
        let src = sample(experts * rows, cols);
        let (dtype, flat) = encode_tq_tensor(&src, experts * rows, cols, 64).unwrap();
        let (stacked_dtype, stacked) =
            encode_tq_tensor_stacked(&src, experts, rows, cols, 64, |_| {
                Ok(SliceCalibration::default())
            })
            .unwrap();
        assert_eq!(dtype, stacked_dtype);
        assert_eq!(flat, stacked);
        let imp: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 7) as f32).collect();
        let (_, one) = encode_tq_tensor_stacked(&src, experts, rows, cols, 64, |e| {
            Ok(SliceCalibration {
                importance: (e == 1).then_some(imp.as_slice()),
                own_importance: None,
                factor: None,
            })
        })
        .unwrap();
        let layout =
            tq_payload_layout_for(&[experts as u64, rows as u64, cols as u64], dtype).unwrap();
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        let mut changed = false;
        for expert in 0..experts {
            for r in 0..rows {
                let row = expert * rows + r;
                decode_tq_row(&flat, &layout, row, cols, &mut a).unwrap();
                decode_tq_row(&one, &layout, row, cols, &mut b).unwrap();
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
            encode_tq_tensor_calibrated(&src, experts * rows, cols, 64, None, &factor).unwrap();
        let (_, stacked) = encode_tq_tensor_stacked(&src, experts, rows, cols, 64, |_| {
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
        let (_, one) = encode_tq_tensor_stacked(&src, experts, rows, cols, 64, |e| {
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
            tq_payload_layout_for(&[experts as u64, rows as u64, cols as u64], dtype).unwrap();
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        let mut changed = false;
        for expert in 0..experts {
            for r in 0..rows {
                let row = expert * rows + r;
                decode_tq_row(&flat, &layout, row, cols, &mut a).unwrap();
                decode_tq_row(&one, &layout, row, cols, &mut b).unwrap();
                if expert == 1 {
                    changed |= a != b;
                } else {
                    assert_eq!(a, b, "row {row} changed outside expert 1");
                }
            }
        }
        assert!(changed, "different factor changed no row of expert 1");
    }
}
