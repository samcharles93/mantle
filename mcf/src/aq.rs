//! `aq` asymmetric 4-bit group quantization payload codec (MCF v1.6).
//!
//! Two methods share one layout and differ only in how the second per-group
//! value is applied. Each weight is an unsigned 4-bit code `q` in `[0, 15]`.
//!
//! | ID   | Name      | Group | Reconstruction               |
//! | ---- | --------- | ----- | ---------------------------- |
//! | 0xC0 | `aq4-256` | 256   | `w = (q + offset) * scale`   |
//! | 0xC1 | `aq4m-32` | 32    | `w = q * scale + min`        |
//!
//! `aq4-256` is Muse Glimmer 1.5's `fractional_q4` language-model format: the
//! offset is a fractional zero point, `fp16(low / scale)`. `aq4m-32` is the
//! `int4_affine` vision format, bit-exact with GGUF `Q4_1`. Both store their two
//! per-group values as IEEE binary16 so a published checkpoint imports without
//! re-rounding.
//!
//! Region layout (every sub-region aligned to 64 bytes):
//! 1. `GroupScales`: `f16 * rows * ceil(cols / G)` at offset 0.
//! 2. `GroupBias` (offset or min): `f16 * rows * ceil(cols / G)` at
//!    `align64(scale_bytes)`.
//! 3. `PackedCodes`: `rows * ceil(cols / 32) * 16` bytes at
//!    `align64(bias_off + bias_bytes)`, two codes per byte with the even column
//!    in the low nibble. Columns past `cols` are zero.

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{float32_to_fp16, fp16_to_f32};
use crate::le;
use crate::quant_encode::check_encode_shape;
use crate::quant_payload::{QUANT_BLOCK_SIZE, align64, checked_add, checked_mul, to_usize};

const AQ_BASE: u16 = 0x00C0;

/// `aq4-256`: fractional-offset group-256 codes.
pub const AQ4_OFFSET_GROUP: u32 = 256;
/// `aq4m-32`: min-form group-32 codes.
pub const AQ4_MIN_GROUP: u32 = 32;
/// Elements per packed 16-byte block.
pub const AQ4_BLOCK_SIZE: usize = 32;
/// Bytes per 32-element packed 4-bit block.
pub const AQ4_BLOCK_BYTES: usize = 16;
/// Smallest scale the encoders emit, matching the reference recipe.
const AQ_MIN_SCALE: f32 = 1.0 / 16_777_216.0;

/// How a method applies its per-group bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AqForm {
    /// `w = (q + offset) * scale` (`aq4-256`).
    Offset,
    /// `w = q * scale + min` (`aq4m-32`).
    Min,
}

impl AqForm {
    /// Affine pair `(a, b)` such that `w = q * a + b`.
    ///
    /// For the offset form `b = offset * scale`: a product of two binary16
    /// values carries at most 22 significant bits, so it is exact in f32.
    #[inline]
    pub fn affine(self, scale: f32, bias: f32) -> (f32, f32) {
        match self {
            Self::Offset => (scale, bias * scale),
            Self::Min => (scale, bias),
        }
    }

    /// Reconstructs one weight the way the reference does.
    #[inline]
    pub fn dequant(self, q: u8, scale: f32, bias: f32) -> f32 {
        match self {
            Self::Offset => (f32::from(q) + bias) * scale,
            Self::Min => f32::from(q) * scale + bias,
        }
    }
}

/// Sub-region layout of an `aq` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AQPayloadLayout {
    pub form: AqForm,
    pub group: u32,
    pub rows: u64,
    pub cols: u64,
    pub blocks_per_row: u64,
    pub groups_per_row: u64,
    pub scale_bytes: u64,
    pub bias_off: u64,
    pub bias_bytes: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub total_bytes: u64,
}

/// Returns the `aq` dtype for a form.
pub fn aq_dtype(form: AqForm) -> DType {
    match form {
        AqForm::Offset => DType(AQ_BASE),
        AqForm::Min => DType(AQ_BASE + 1),
    }
}

/// `(form, group)` of an `aq` dtype, or `None` for other dtypes.
pub fn aq_params(dtype: DType) -> Option<(AqForm, u32)> {
    match dtype.0.checked_sub(AQ_BASE)? {
        0 => Some((AqForm::Offset, AQ4_OFFSET_GROUP)),
        1 => Some((AqForm::Min, AQ4_MIN_GROUP)),
        _ => None,
    }
}

/// Group size of an `aq` dtype, or `None` for other dtypes.
pub fn aq_group(dtype: DType) -> Option<u32> {
    aq_params(dtype).map(|(_, group)| group)
}

/// Whether `dtype` belongs to the `aq` family.
pub fn is_aq_dtype(dtype: DType) -> bool {
    aq_params(dtype).is_some()
}

/// Method name, e.g. `aq4-256` or `aq4m-32`. `None` for other dtypes.
pub fn aq_name(dtype: DType) -> Option<String> {
    aq_params(dtype).map(|(form, group)| match form {
        AqForm::Offset => format!("aq4-{group}"),
        AqForm::Min => format!("aq4m-{group}"),
    })
}

/// Overflow-safe region layout for an `aq` payload.
pub fn aq_payload_layout_for(shape: &[u64], dtype: DType) -> Result<AQPayloadLayout> {
    let (form, group) = aq_params(dtype).ok_or(McfError::InvalidInput("mcf: dtype is not aq"))?;
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid aq tensor shape"));
    }
    let too_large = || McfError::InvalidInput("mcf: aq tensor too large");

    let blocks_per_row = cols.div_ceil(QUANT_BLOCK_SIZE);
    let groups_per_row = cols.div_ceil(u64::from(group));
    let total_groups = checked_mul(rows, groups_per_row).ok_or_else(too_large)?;
    let total_blocks = checked_mul(rows, blocks_per_row).ok_or_else(too_large)?;
    let scale_bytes = checked_mul(total_groups, 2).ok_or_else(too_large)?;
    let bias_off = align64(scale_bytes).ok_or_else(too_large)?;
    let bias_bytes = scale_bytes;
    let data_off = checked_add(bias_off, bias_bytes)
        .and_then(align64)
        .ok_or_else(too_large)?;
    let data_bytes = checked_mul(total_blocks, AQ4_BLOCK_BYTES as u64).ok_or_else(too_large)?;
    let total_bytes = checked_add(data_off, data_bytes).ok_or_else(too_large)?;

    Ok(AQPayloadLayout {
        form,
        group,
        rows,
        cols,
        blocks_per_row,
        groups_per_row,
        scale_bytes,
        bias_off,
        bias_bytes,
        data_off,
        data_bytes,
        total_bytes,
    })
}

/// Unpacks one 16-byte block of packed unsigned 4-bit nibbles into 32 codes.
pub fn decode_aq4_block(dst: &mut [u8; AQ4_BLOCK_SIZE], src: &[u8]) {
    for (pair, &byte) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(src.iter().take(AQ4_BLOCK_BYTES))
    {
        pair[0] = byte & 0x0F;
        pair[1] = byte >> 4;
    }
}

/// Decodes row `row` of an `aq` payload into `dst[..layout.cols]`.
pub fn decode_aq_row(
    payload: &[u8],
    layout: &AQPayloadLayout,
    row: usize,
    dst: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes {
        return Err(McfError::Corrupt(
            "mcf: aq payload does not match its layout",
        ));
    }
    if row as u64 >= layout.rows {
        return Err(McfError::Corrupt("mcf: aq row out of range"));
    }
    let cols = to_usize(layout.cols)?;
    if dst.len() < cols {
        return Err(McfError::InvalidInput("mcf: aq row width mismatch"));
    }
    let blocks = to_usize(layout.blocks_per_row)?;
    let groups = to_usize(layout.groups_per_row)?;
    let group = layout.group as usize;
    let bias_off = to_usize(layout.bias_off)?;
    let data_off = to_usize(layout.data_off)?;
    let row_data = data_off
        .checked_add(row * blocks * AQ4_BLOCK_BYTES)
        .ok_or(McfError::Corrupt("mcf: aq block offset overflow"))?;
    let mut codes = [0u8; AQ4_BLOCK_SIZE];

    for block in 0..blocks {
        let start = row_data + block * AQ4_BLOCK_BYTES;
        let src = payload
            .get(start..start + AQ4_BLOCK_BYTES)
            .ok_or(McfError::Corrupt("mcf: aq payload truncated"))?;
        decode_aq4_block(&mut codes, src);
        let c0 = block * AQ4_BLOCK_SIZE;
        for (i, &q) in codes.iter().enumerate().take(cols.saturating_sub(c0)) {
            let g_idx = row * groups + (c0 + i) / group;
            let scale = le::u16_at(payload, g_idx * 2)
                .ok_or(McfError::Corrupt("mcf: aq scale out of bounds"))?;
            let bias = le::u16_at(payload, bias_off + g_idx * 2)
                .ok_or(McfError::Corrupt("mcf: aq bias out of bounds"))?;
            dst[c0 + i] = layout
                .form
                .dequant(q, fp16_to_f32(scale), fp16_to_f32(bias));
        }
    }
    Ok(())
}

/// Packs already-quantized binary16 scales and biases and row-packed codes
/// into an `aq` payload without re-rounding anything.
///
/// `packed` holds `rows * ceil(cols / 2)` bytes, the low nibble being the even
/// column, which is the layout published checkpoints use (`weight_packed`).
/// When `cols` is odd, the unused high nibble of each row's last byte must be
/// zero.
pub fn pack_aq_packed(
    dtype: DType,
    scales_f16: &[u16],
    bias_f16: &[u16],
    packed: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    let layout = aq_payload_layout_for(&[rows as u64, cols as u64], dtype)?;
    let groups = to_usize(layout.groups_per_row)?;
    let blocks = to_usize(layout.blocks_per_row)?;
    let total_groups = rows
        .checked_mul(groups)
        .ok_or(McfError::InvalidInput("mcf: aq tensor too large"))?;
    let row_bytes = cols.div_ceil(2);
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or(McfError::InvalidInput("mcf: aq tensor too large"))?;
    if scales_f16.len() != total_groups || bias_f16.len() != total_groups {
        return Err(McfError::InvalidInput("mcf: aq scale/bias count mismatch"));
    }
    if packed.len() != expected {
        return Err(McfError::InvalidInput(
            "mcf: aq packed code length mismatch",
        ));
    }
    if cols % 2 == 1 && (0..rows).any(|r| packed[(r + 1) * row_bytes - 1] >> 4 != 0) {
        return Err(McfError::InvalidInput(
            "mcf: aq padding nibble past cols must be zero",
        ));
    }

    let mut out = vec![0u8; to_usize(layout.total_bytes)?];
    let bias_off = to_usize(layout.bias_off)?;
    let data_off = to_usize(layout.data_off)?;
    for (dst, s) in out[..total_groups * 2]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(scales_f16)
    {
        dst.copy_from_slice(&s.to_le_bytes());
    }
    for (dst, b) in out[bias_off..bias_off + total_groups * 2]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(bias_f16)
    {
        dst.copy_from_slice(&b.to_le_bytes());
    }
    let stride = blocks * AQ4_BLOCK_BYTES;
    for (r, src) in packed.chunks_exact(row_bytes).enumerate() {
        let start = data_off + r * stride;
        out[start..start + row_bytes].copy_from_slice(src);
    }
    Ok(out)
}

/// Packs unpacked codes (`0..=15`, row-major `[rows, cols]`) into an `aq`
/// payload.
pub fn pack_aq_codes(
    dtype: DType,
    scales_f16: &[u16],
    bias_f16: &[u16],
    codes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(McfError::InvalidInput("mcf: aq tensor too large"))?;
    if codes.len() != expected {
        return Err(McfError::InvalidInput("mcf: aq code count mismatch"));
    }
    if codes.iter().any(|&c| c > 15) {
        return Err(McfError::InvalidInput("mcf: aq codes must be in 0..=15"));
    }
    let row_bytes = cols.div_ceil(2);
    let mut packed = vec![0u8; rows * row_bytes];
    for (src, dst) in codes
        .chunks_exact(cols)
        .zip(packed.chunks_exact_mut(row_bytes))
    {
        for (byte, pair) in dst.iter_mut().zip(src.chunks(2)) {
            *byte = pair[0] | (pair.get(1).copied().unwrap_or(0) << 4);
        }
    }
    pack_aq_packed(dtype, scales_f16, bias_f16, &packed, rows, cols)
}

/// One group's binary16 `(scale, bias)` and codes under the reference recipe.
///
/// `span = high - low` when positive, else `|high|`;
/// `scale = fp16(max(span / 15, 2^-24))`. The offset form stores
/// `offset = fp16(low / scale)` and codes `q = rtne(w / scale - offset)`; the
/// min form stores `min = fp16(low)` and codes `q = rtne((w - min) / scale)`.
/// Codes clamp to `0..=15`.
fn encode_group(form: AqForm, src: &[f32], codes: &mut [u8]) -> (u16, u16) {
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in src {
        low = low.min(v);
        high = high.max(v);
    }
    let span = if high - low > 0.0 {
        high - low
    } else {
        high.abs()
    };
    let s_bits = float32_to_fp16((span / 15.0).max(AQ_MIN_SCALE));
    let scale = fp16_to_f32(s_bits);
    let b_bits = match form {
        AqForm::Offset => float32_to_fp16(low / scale),
        AqForm::Min => float32_to_fp16(low),
    };
    let bias = fp16_to_f32(b_bits);
    for (dst, &v) in codes.iter_mut().zip(src) {
        let raw = match form {
            AqForm::Offset => v / scale - bias,
            AqForm::Min => (v - bias) / scale,
        };
        *dst = raw.round_ties_even().clamp(0.0, 15.0) as u8;
    }
    (s_bits, b_bits)
}

/// Quantizes a row-major `[rows, cols]` f32 tensor into an `aq` payload with
/// the reference recipe ([`encode_group`]).
pub fn encode_aq_tensor(src: &[f32], rows: usize, cols: usize, dtype: DType) -> Result<Vec<u8>> {
    check_encode_shape(src, rows, cols)?;
    let (form, group) = aq_params(dtype).ok_or(McfError::InvalidInput("mcf: dtype is not aq"))?;
    if src.iter().any(|v| !v.is_finite()) {
        return Err(McfError::InvalidInput("mcf: aq source must be finite"));
    }
    let g = group as usize;
    let groups = cols.div_ceil(g);
    let mut scales = vec![0u16; rows * groups];
    let mut bias = vec![0u16; rows * groups];
    let mut codes = vec![0u8; rows * cols];
    for r in 0..rows {
        for gi in 0..groups {
            let c0 = gi * g;
            let c1 = (c0 + g).min(cols);
            let (s, b) = encode_group(
                form,
                &src[r * cols + c0..r * cols + c1],
                &mut codes[r * cols + c0..r * cols + c1],
            );
            scales[r * groups + gi] = s;
            bias[r * groups + gi] = b;
        }
    }
    pack_aq_codes(dtype, &scales, &bias, &codes, rows, cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_all(payload: &[u8], dtype: DType, rows: usize, cols: usize) -> Vec<f32> {
        let layout = aq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
        let mut out = vec![0.0f32; rows * cols];
        for (r, row) in out.chunks_exact_mut(cols).enumerate() {
            decode_aq_row(payload, &layout, r, row).unwrap();
        }
        out
    }

    #[test]
    fn dtypes_names_and_versions() {
        let off = aq_dtype(AqForm::Offset);
        let min = aq_dtype(AqForm::Min);
        assert_eq!((off, min), (DType(0x00C0), DType(0x00C1)));
        assert_eq!(aq_params(off), Some((AqForm::Offset, 256)));
        assert_eq!(aq_params(min), Some((AqForm::Min, 32)));
        assert_eq!(aq_params(DType(0x00C2)), None);
        assert_eq!(aq_name(off).as_deref(), Some("aq4-256"));
        assert_eq!(aq_name(min).as_deref(), Some("aq4m-32"));
        for dt in [off, min] {
            assert_eq!(dt.min_minor(), 6);
            assert!(dt.requires_aligned64());
            assert_eq!(dt.to_string(), aq_name(dt).unwrap());
        }
    }

    #[test]
    fn layout_alignment_and_sizes() {
        let layout = aq_payload_layout_for(&[2, 300], aq_dtype(AqForm::Offset)).unwrap();
        assert_eq!((layout.groups_per_row, layout.blocks_per_row), (2, 10));
        assert_eq!(
            (layout.scale_bytes, layout.bias_off, layout.data_off),
            (8, 64, 128)
        );
        assert_eq!(layout.total_bytes, 128 + 2 * 10 * 16);
        let layout = aq_payload_layout_for(&[3, 64], aq_dtype(AqForm::Min)).unwrap();
        assert_eq!((layout.groups_per_row, layout.scale_bytes), (2, 12));
        assert_eq!(
            (layout.bias_off, layout.data_off, layout.total_bytes),
            (64, 128, 128 + 96)
        );
        assert!(aq_payload_layout_for(&[0, 64], aq_dtype(AqForm::Min)).is_err());
        assert!(aq_payload_layout_for(&[u64::MAX, u64::MAX], aq_dtype(AqForm::Offset)).is_err());
    }

    /// The published `fractional_q4` dequant, `(q + offset) * scale` in f32,
    /// must come back bit for bit from packed bytes, scales and offsets.
    #[test]
    fn packed_import_is_bit_exact_for_both_forms() {
        let rows = 3;
        let cols = 512;
        for form in [AqForm::Offset, AqForm::Min] {
            let dtype = aq_dtype(form);
            let g = aq_group(dtype).unwrap() as usize;
            let groups = cols / g;
            let scales: Vec<u16> = (0..rows * groups)
                .map(|i| float32_to_fp16(0.003 + 0.0007 * i as f32))
                .collect();
            let bias: Vec<u16> = (0..rows * groups)
                .map(|i| float32_to_fp16(-7.3 + 0.41 * i as f32))
                .collect();
            let packed: Vec<u8> = (0..rows * cols / 2)
                .map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8)
                .collect();
            let payload = pack_aq_packed(dtype, &scales, &bias, &packed, rows, cols).unwrap();
            let got = decode_all(&payload, dtype, rows, cols);
            let mut wrong_form = 0usize;
            for r in 0..rows {
                for c in 0..cols {
                    let byte = packed[r * cols / 2 + c / 2];
                    let q = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let gi = r * groups + c / g;
                    let (s, b) = (fp16_to_f32(scales[gi]), fp16_to_f32(bias[gi]));
                    let want = form.dequant(q, s, b);
                    assert_eq!(
                        got[r * cols + c].to_bits(),
                        want.to_bits(),
                        "{form:?} r{r} c{c}"
                    );
                    let other = match form {
                        AqForm::Offset => AqForm::Min,
                        AqForm::Min => AqForm::Offset,
                    };
                    wrong_form += usize::from(other.dequant(q, s, b) != want);
                }
            }
            assert!(
                wrong_form > rows * cols / 2,
                "{form:?}: forms not distinguished"
            );
        }
    }

    #[test]
    fn affine_pair_matches_dequant() {
        for form in [AqForm::Offset, AqForm::Min] {
            for (s_bits, b_bits) in [(0x1A3Fu16, 0xC5F0u16), (0x0400, 0x3C00), (0x2E66, 0x0001)] {
                let (s, b) = (fp16_to_f32(s_bits), fp16_to_f32(b_bits));
                let (a, bb) = form.affine(s, b);
                for q in 0..16u8 {
                    let want = f64::from(form.dequant(q, s, b));
                    let got = f64::from(q) * f64::from(a) + f64::from(bb);
                    assert!(
                        (got - want).abs() <= want.abs() * 1e-7 + 1e-30,
                        "{form:?} q{q}"
                    );
                }
            }
        }
    }

    #[test]
    fn odd_cols_and_padding_rules() {
        let dtype = aq_dtype(AqForm::Min);
        let (rows, cols) = (2, 33);
        let scales = vec![float32_to_fp16(1.0); rows * 2];
        let bias = vec![float32_to_fp16(-8.0); rows * 2];
        let mut packed = vec![0x21u8; rows * 17];
        packed[16] = 0x01;
        packed[33] = 0x0F;
        let payload = pack_aq_packed(dtype, &scales, &bias, &packed, rows, cols).unwrap();
        let got = decode_all(&payload, dtype, rows, cols);
        assert_eq!(got[0], -7.0);
        assert_eq!(got[1], -6.0);
        assert_eq!(got[32], -7.0);
        assert_eq!(got[cols + 32], 7.0);
        packed[16] = 0x11;
        assert!(pack_aq_packed(dtype, &scales, &bias, &packed, rows, cols).is_err());
        assert!(
            pack_aq_codes(dtype, &scales, &bias, &vec![16u8; rows * cols], rows, cols).is_err()
        );
        assert!(pack_aq_packed(dtype, &scales[1..], &bias, &packed, rows, cols).is_err());
    }

    #[test]
    fn decode_rejects_bad_payloads() {
        let dtype = aq_dtype(AqForm::Offset);
        let payload = encode_aq_tensor(&[0.5f32; 512], 2, 256, dtype).unwrap();
        let layout = aq_payload_layout_for(&[2, 256], dtype).unwrap();
        let mut dst = vec![0.0f32; 256];
        assert!(decode_aq_row(&payload[..payload.len() - 1], &layout, 0, &mut dst).is_err());
        assert!(decode_aq_row(&payload, &layout, 2, &mut dst).is_err());
        assert!(decode_aq_row(&payload, &layout, 0, &mut dst[..255]).is_err());
    }

    /// The encoder follows the published recipe: re-encoding a tensor that
    /// was itself decoded from a valid payload reproduces it exactly, and the
    /// round-trip error stays inside half a step per group.
    #[test]
    fn encoder_recipe_and_error_bound() {
        let (rows, cols) = (4, 512);
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| (i as f32 * 0.037).sin() * 2.0 + 0.5 + (i % 7) as f32 * 0.01)
            .collect();
        for form in [AqForm::Offset, AqForm::Min] {
            let dtype = aq_dtype(form);
            let payload = encode_aq_tensor(&src, rows, cols, dtype).unwrap();
            let back = decode_all(&payload, dtype, rows, cols);
            let g = aq_group(dtype).unwrap() as usize;
            for r in 0..rows {
                for gi in 0..cols / g {
                    let s = &src[r * cols + gi * g..r * cols + (gi + 1) * g];
                    let step = (s.iter().cloned().fold(f32::MIN, f32::max)
                        - s.iter().cloned().fold(f32::MAX, f32::min))
                        / 15.0;
                    for (i, &v) in s.iter().enumerate() {
                        let err = (back[r * cols + gi * g + i] - v).abs();
                        assert!(err <= step * 0.51 + 1e-3, "{form:?} err {err} step {step}");
                    }
                }
            }
            let again = encode_aq_tensor(&back, rows, cols, dtype).unwrap();
            assert_eq!(
                again, payload,
                "{form:?}: re-encoding a decoded tensor drifted"
            );
        }
    }

    #[test]
    fn constant_group_uses_span_fallback() {
        let dtype = aq_dtype(AqForm::Offset);
        let payload = encode_aq_tensor(&[-3.0f32; 256], 1, 256, dtype).unwrap();
        let back = decode_all(&payload, dtype, 1, 256);
        assert!(back.iter().all(|&v| (v + 3.0).abs() < 1e-2), "{}", back[0]);
        let zero = encode_aq_tensor(&[0.0f32; 256], 1, 256, dtype).unwrap();
        assert!(decode_all(&zero, dtype, 1, 256).iter().all(|&v| v == 0.0));
    }
}
