//! float8 E4M3 (FN) and NVFP4 E2M1 decoders for checkpoint import.
//!
//! These match transformers' `Inkling2LoopDequantizeExperts` and
//! `torch.float8_e4m3fn`: one sign bit, four exponent bits (bias 7) and three
//! mantissa bits, so the largest finite value is 448 and `0x7F`/`0xFF` are NaN.
//! Decoding is exact in f32.

use rayon::prelude::*;

use crate::error::{McfError, Result};
use crate::fp::bf16_from_f32;
use crate::parallel;

/// Number of elements sharing one E4M3 scale byte in NVFP4.
pub const NVFP4_BLOCK_SIZE: usize = 16;
/// Number of elements sharing one E8M0 scale byte in MXFP8.
pub const MXFP8_BLOCK_SIZE: usize = 32;
/// Number of elements sharing one E8M0 scale byte in MXFP4.
pub const MXFP4_BLOCK_SIZE: usize = 32;

/// The 256 `e4m3` byte values, decoded once at compile time.
///
/// A native `MXFP8` expert payload is one `e4m3` byte per weight, so a decode
/// keeps this table in cache instead of a division and a `pow2` per element.
/// The table is built from [`e4m3_to_f32_ref`], which is the arithmetic the
/// scalar path started with, and `e4m3_table_matches_the_reference` pins every
/// entry of it.
pub const E4M3_VALUES: [f32; 256] = e4m3_table();

/// Decodes one float8 E4M3FN byte.
#[inline]
pub fn e4m3_to_f32(bits: u8) -> f32 {
    E4M3_VALUES[bits as usize]
}

/// The arithmetic [`E4M3_VALUES`] is built from, usable in a `const` context.
const fn e4m3_to_f32_ref(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let man = (bits & 0x7) as u32;
    if exp == 0 {
        // Subnormal: man/8 * 2^-6.
        return sign * (man as f32) * (1.0 / 512.0);
    }
    if exp == 0x0F && man == 0x7 {
        return f32::NAN;
    }
    sign * (1.0 + man as f32 / 8.0) * pow2(exp - 7)
}

const fn e4m3_table() -> [f32; 256] {
    let mut table = [0.0f32; 256];
    let mut bits = 0usize;
    while bits < 256 {
        table[bits] = e4m3_to_f32_ref(bits as u8);
        bits += 1;
    }
    table
}

/// The sixteen NVFP4 code values, indexed by the 4-bit code (bit 3 is the
/// sign, the low three bits index `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`).
pub const E2M1_VALUES: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decodes one MXFP8 E8M0 scale byte (`2^(bits - 127)`), exact in f32.
#[inline]
pub fn e8m0_to_f32(bits: u8) -> f32 {
    pow2(i32::from(bits) - 127)
}

/// `2^exponent` exactly, including the f32 subnormal range.
const fn pow2(exponent: i32) -> f32 {
    if exponent >= -126 {
        f32::from_bits(((exponent + 127) as u32) << 23)
    } else if exponent >= -149 {
        f32::from_bits(1u32 << (exponent + 149))
    } else {
        0.0
    }
}

/// Decodes one NVFP4 row (`packed_cols` bytes -> `packed_cols * 2` values):
/// low nibble is the even column, high nibble is the odd column, one E4M3 scale
/// per 16 values, scaled by `factor`.
#[inline]
pub(crate) fn decode_nvfp4_row(
    prow: &[u8],
    srow: &[u8],
    packed_cols: usize,
    factor: f32,
    mut emit: impl FnMut(f32),
) {
    let bytes_per_block = NVFP4_BLOCK_SIZE / 2;
    for (blk, chunk) in prow[..packed_cols].chunks(bytes_per_block).enumerate() {
        let scale = e4m3_to_f32(srow[blk]);
        for &byte in chunk {
            emit(E2M1_VALUES[usize::from(byte & 0x0F)] * scale * factor);
            emit(E2M1_VALUES[usize::from(byte >> 4)] * scale * factor);
        }
    }
}

/// Decodes one MXFP8 row (`cols` E4M3 bytes, one E8M0 scale per 32 values).
#[inline]
pub(crate) fn decode_mxfp8_row(prow: &[u8], srow: &[u8], cols: usize, mut emit: impl FnMut(f32)) {
    for (blk, chunk) in prow[..cols].chunks(MXFP8_BLOCK_SIZE).enumerate() {
        let scale = e8m0_to_f32(srow[blk]);
        for &bits in chunk {
            emit(e4m3_to_f32(bits) * scale);
        }
    }
}

/// Decodes one MXFP4 row (`packed_cols` bytes -> `packed_cols * 2` values):
/// low nibble is the even column, high nibble is the odd column, one E8M0 scale
/// per 32 values.
#[inline]
pub(crate) fn decode_mxfp4_row(
    prow: &[u8],
    srow: &[u8],
    packed_cols: usize,
    mut emit: impl FnMut(f32),
) {
    let bytes_per_block = MXFP4_BLOCK_SIZE / 2;
    for (blk, chunk) in prow[..packed_cols].chunks(bytes_per_block).enumerate() {
        let scale = e8m0_to_f32(srow[blk]);
        for &byte in chunk {
            emit(E2M1_VALUES[usize::from(byte & 0x0F)] * scale);
            emit(E2M1_VALUES[usize::from(byte >> 4)] * scale);
        }
    }
}

struct Block2dShape {
    rows: usize,
    cols: usize,
    packed_cols: usize,
    scale_cols: usize,
}

fn dequantize_2d_rows_bf16(
    shape: Block2dShape,
    packed: &[u8],
    scales: &[u8],
    out: &mut [u8],
    decode_row: impl Fn(&[u8], &[u8], &mut [[u8; 2]]) + Sync,
) -> Result<()> {
    let Block2dShape {
        rows,
        cols,
        packed_cols,
        scale_cols,
    } = shape;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput(
            "mcf: quantized 2-D tensor has an empty dimension",
        ));
    }
    let want_packed = rows.checked_mul(packed_cols).ok_or(McfError::InvalidInput(
        "mcf: quantized 2-D tensor too large",
    ))?;
    if packed.len() != want_packed {
        return Err(McfError::InvalidInput(
            "mcf: quantized 2-D packed payload size mismatch",
        ));
    }
    let want_scale = rows.checked_mul(scale_cols).ok_or(McfError::InvalidInput(
        "mcf: quantized 2-D tensor too large",
    ))?;
    if scales.len() != want_scale {
        return Err(McfError::InvalidInput(
            "mcf: quantized 2-D scale payload size mismatch",
        ));
    }
    let row_out_bytes = cols.checked_mul(2).ok_or(McfError::InvalidInput(
        "mcf: quantized 2-D tensor too large",
    ))?;
    let want_out = rows
        .checked_mul(row_out_bytes)
        .ok_or(McfError::InvalidInput(
            "mcf: quantized 2-D tensor too large",
        ))?;
    if out.len() != want_out {
        return Err(McfError::InvalidInput(
            "mcf: quantized 2-D output buffer size mismatch",
        ));
    }
    let chunk_rows = parallel::chunk_len(rows);
    let chunk_bytes = chunk_rows
        .checked_mul(row_out_bytes)
        .ok_or(McfError::InvalidInput(
            "mcf: quantized 2-D tensor too large",
        ))?;
    out.par_chunks_mut(chunk_bytes)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row0 = chunk_idx * chunk_rows;
            let n_rows = out_chunk.len() / row_out_bytes;
            for local_r in 0..n_rows {
                let r = row0 + local_r;
                let prow = &packed[r * packed_cols..(r + 1) * packed_cols];
                let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
                let dst = &mut out_chunk[local_r * row_out_bytes..(local_r + 1) * row_out_bytes];
                decode_row(prow, srow, dst.as_chunks_mut::<2>().0);
            }
        });
    Ok(())
}

/// Dequantises a rank-2 MXFP8 tensor (`[rows, cols]` E4M3 bytes + `[rows, ceil(cols/32)]`
/// UE8M0 scales) into little-endian bf16 bytes (`rows * cols * 2` bytes).
pub fn dequantize_mxfp8_2d_to_bf16(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [u8],
) -> Result<()> {
    let shape = Block2dShape {
        rows,
        cols,
        packed_cols: cols,
        scale_cols: cols.div_ceil(MXFP8_BLOCK_SIZE),
    };
    dequantize_2d_rows_bf16(shape, codes, scales, out, |prow, srow, dst| {
        let mut it = dst.iter_mut();
        decode_mxfp8_row(prow, srow, cols, |v| {
            *it.next().expect("row length checked") = bf16_from_f32(v).to_le_bytes();
        });
    })
}

/// Dequantises a rank-2 NVFP4 tensor (`[rows, packed_cols]` packed E2M1 pairs +
/// `[rows, ceil(cols/16)]` E4M3 scales + scalar `scale_2`) into little-endian bf16
/// bytes (`rows * packed_cols * 2 * 2` bytes).
pub fn dequantize_nvfp4_2d_to_bf16(
    codes: &[u8],
    scales: &[u8],
    scale_2: f32,
    rows: usize,
    packed_cols: usize,
    out: &mut [u8],
) -> Result<()> {
    if !scale_2.is_finite() {
        return Err(McfError::InvalidInput("mcf: NVFP4 scale_2 is not finite"));
    }
    let cols = packed_cols.checked_mul(2).ok_or(McfError::InvalidInput(
        "mcf: quantized 2-D tensor too large",
    ))?;
    let shape = Block2dShape {
        rows,
        cols,
        packed_cols,
        scale_cols: cols.div_ceil(NVFP4_BLOCK_SIZE),
    };
    dequantize_2d_rows_bf16(shape, codes, scales, out, |prow, srow, dst| {
        let mut it = dst.iter_mut();
        decode_nvfp4_row(prow, srow, packed_cols, scale_2, |v| {
            *it.next().expect("row length checked") = bf16_from_f32(v).to_le_bytes();
        });
    })
}

/// Dequantises a rank-2 MXFP4 tensor (`[rows, packed_cols]` packed E2M1 pairs +
/// `[rows, ceil(cols/32)]` E8M0 scales) into little-endian bf16 bytes
/// (`rows * packed_cols * 2 * 2` bytes).
pub fn dequantize_mxfp4_2d_to_bf16(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    packed_cols: usize,
    out: &mut [u8],
) -> Result<()> {
    let cols = packed_cols.checked_mul(2).ok_or(McfError::InvalidInput(
        "mcf: quantized 2-D tensor too large",
    ))?;
    let shape = Block2dShape {
        rows,
        cols,
        packed_cols,
        scale_cols: cols.div_ceil(MXFP4_BLOCK_SIZE),
    };
    dequantize_2d_rows_bf16(shape, codes, scales, out, |prow, srow, dst| {
        let mut it = dst.iter_mut();
        decode_mxfp4_row(prow, srow, packed_cols, |v| {
            *it.next().expect("row length checked") = bf16_from_f32(v).to_le_bytes();
        });
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_table_matches_an_exhaustive_reference() {
        // Every byte, against the decode done in f64: powers of two and three
        // mantissa bits are exact in both widths, so the comparison is on bits.
        for bits in 0..=u8::MAX {
            let sign = if bits & 0x80 != 0 { -1.0f64 } else { 1.0 };
            let exp = i32::from((bits >> 3) & 0x0F);
            let man = u32::from(bits & 0x7);
            let want = if exp == 0 {
                // Subnormal: man/8 * 2^-6.
                sign * f64::from(man) / 512.0
            } else if exp == 0x0F && man == 0x7 {
                f64::NAN
            } else {
                sign * (1.0 + f64::from(man) / 8.0) * 2f64.powi(exp - 7)
            };
            let got = e4m3_to_f32(bits);
            if want.is_nan() {
                assert!(got.is_nan(), "{bits:#04x}: {got} is not NaN");
            } else {
                assert_eq!(got.to_bits(), (want as f32).to_bits(), "{bits:#04x}");
            }
        }
    }

    #[test]
    fn e4m3_decodes_the_bias_and_specials() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x80), -0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0xB8), -1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0x18), 0.0625);
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0);
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert!(e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn pow2_spans_normal_and_subnormal() {
        assert_eq!(pow2(0), 1.0);
        assert_eq!(pow2(-126), f32::MIN_POSITIVE);
        assert_eq!(pow2(-127), f32::from_bits(1 << 22));
        assert_eq!(pow2(127), f32::from_bits(254 << 23));
        assert_eq!(pow2(-150), 0.0);
    }

    #[test]
    fn e2m1_matches_the_reference_table() {
        assert_eq!(E2M1_VALUES[1], 0.5);
        assert_eq!(E2M1_VALUES[7], 6.0);
        assert_eq!(E2M1_VALUES[15], -6.0);
        assert_eq!(E2M1_VALUES[8].to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn nvfp4_2d_decodes_codes_scales_scale2_and_tail_block_with_discrimination() {
        use crate::fp::bf16_to_f32;

        // 2 rows x 20 cols (packed_cols = 10, scale_cols = ceil(20/16) = 2).
        let rows = 2usize;
        let packed_cols = 10usize;
        let cols = packed_cols * 2;
        let mut codes = vec![0u8; rows * packed_cols];
        // Row 0: codes 0..15 in block 0, then 1, 6, 9, 14 in tail block 1.
        for (i, slot) in codes.iter_mut().enumerate().take(8) {
            *slot = (2 * i) as u8 | (((2 * i + 1) as u8) << 4);
        }
        codes[8] = 1 | (6 << 4);
        codes[9] = 9 | (14 << 4);
        // Row 1: distinct non-symmetric nibbles so swapping lo/hi changes every pair.
        for i in 0..packed_cols {
            let lo = (i % 7 + 1) as u8; // positive
            let hi = (8 + (i % 7 + 1)) as u8; // negative
            codes[packed_cols + i] = lo | (hi << 4);
        }
        // E4M3 scales: 0x38 = 1.0, 0x40 = 2.0, 0x30 = 0.5, 0x48 = 4.0.
        let scales = [0x38u8, 0x40, 0x30, 0x48];
        let scale_2 = 0.25f32;
        let mut out = vec![0u8; rows * cols * 2];
        dequantize_nvfp4_2d_to_bf16(&codes, &scales, scale_2, rows, packed_cols, &mut out)
            .expect("dequantize nvfp4 2d");

        let got: Vec<f32> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect();

        let mut max_err = 0.0f32;
        let mut max_swapped_err = 0.0f32;
        let mut max_unscaled_err = 0.0f32;
        for r in 0..rows {
            for c in 0..cols {
                let byte = codes[r * packed_cols + c / 2];
                let lo_even = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let hi_even = if c % 2 == 0 { byte >> 4 } else { byte & 0x0F };
                let s = e4m3_to_f32(scales[r * 2 + c / NVFP4_BLOCK_SIZE]);
                let want = bf16_to_f32(bf16_from_f32(
                    E2M1_VALUES[usize::from(lo_even)] * s * scale_2,
                ));
                let wrong_nibble = E2M1_VALUES[usize::from(hi_even)] * s * scale_2;
                let wrong_scale2 = E2M1_VALUES[usize::from(lo_even)] * s;
                let idx = r * cols + c;
                assert_eq!(got[idx].to_bits(), want.to_bits(), "r{r} c{c}");
                max_err = max_err.max((got[idx] - want).abs());
                max_swapped_err = max_swapped_err.max((got[idx] - wrong_nibble).abs());
                max_unscaled_err = max_unscaled_err.max((got[idx] - wrong_scale2).abs());
            }
        }
        assert_eq!(max_err, 0.0);
        assert!(
            max_swapped_err > 1.0,
            "swapped nibble order must fail discrimination: {max_swapped_err}"
        );
        assert!(
            max_unscaled_err > 1.0,
            "omitted scale_2 must fail discrimination: {max_unscaled_err}"
        );
    }

    #[test]
    fn mxfp8_2d_decodes_e4m3_e8m0_and_tail_block_with_discrimination() {
        use crate::fp::bf16_to_f32;

        // 2 rows x 35 cols (scale_cols = ceil(35/32) = 2).
        let rows = 2usize;
        let cols = 35usize;
        let codes: Vec<u8> = (0..rows * cols)
            .map(|i| match i % 5 {
                0 => 0x38, // 1.0
                1 => 0xBC, // -1.5
                2 => 0x44, // 3.0
                3 => 0x04, // subnormal 4/512
                _ => 0x7E, // 448.0
            })
            .collect();
        // E8M0: 127 = 1.0, 128 = 2.0, 126 = 0.5, 129 = 4.0.
        let scales = [127u8, 128, 126, 129];
        let mut out = vec![0u8; rows * cols * 2];
        dequantize_mxfp8_2d_to_bf16(&codes, &scales, rows, cols, &mut out)
            .expect("dequantize mxfp8 2d");

        let got: Vec<f32> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect();

        let mut max_wrong_scale_err = 0.0f32;
        for r in 0..rows {
            for c in 0..cols {
                let q = e4m3_to_f32(codes[r * cols + c]);
                let blk = c / MXFP8_BLOCK_SIZE;
                let want = bf16_to_f32(bf16_from_f32(q * e8m0_to_f32(scales[r * 2 + blk])));
                let wrong = q * e8m0_to_f32(scales[r * 2 + (1 - blk)]);
                let idx = r * cols + c;
                assert_eq!(got[idx].to_bits(), want.to_bits(), "r{r} c{c}");
                max_wrong_scale_err = max_wrong_scale_err.max((got[idx] - wrong).abs());
            }
        }
        assert!(
            max_wrong_scale_err > 100.0,
            "swapped block scale must fail discrimination: {max_wrong_scale_err}"
        );
    }

    #[test]
    fn dequantize_2d_rejects_bad_geometry_and_non_finite_scale2() {
        let mut out = vec![0u8; 32];
        assert!(dequantize_nvfp4_2d_to_bf16(&[0; 8], &[0x38], f32::NAN, 1, 8, &mut out).is_err());
        assert!(
            dequantize_nvfp4_2d_to_bf16(&[0; 8], &[0x38], f32::INFINITY, 1, 8, &mut out).is_err()
        );
        assert!(dequantize_nvfp4_2d_to_bf16(&[], &[], 1.0, 0, 8, &mut []).is_err());
        assert!(dequantize_nvfp4_2d_to_bf16(&[0; 8], &[0x38], 1.0, 1, 8, &mut out[..16]).is_err());
        assert!(dequantize_nvfp4_2d_to_bf16(&[0; 7], &[0x38], 1.0, 1, 8, &mut out).is_err());
        assert!(dequantize_nvfp4_2d_to_bf16(&[0; 8], &[], 1.0, 1, 8, &mut out).is_err());
        assert!(dequantize_nvfp4_2d_to_bf16(&[], &[], 1.0, 1, usize::MAX, &mut []).is_err());

        let mut mx_out = vec![0u8; 64];
        assert!(dequantize_mxfp8_2d_to_bf16(&[], &[], 0, 32, &mut []).is_err());
        assert!(dequantize_mxfp8_2d_to_bf16(&[0; 31], &[127], 1, 32, &mut mx_out).is_err());
        assert!(dequantize_mxfp8_2d_to_bf16(&[0; 32], &[127, 127], 1, 32, &mut mx_out).is_err());
        assert!(dequantize_mxfp8_2d_to_bf16(&[0; 32], &[127], 1, 32, &mut mx_out[..32]).is_err());
    }

    #[test]
    fn mxfp4_2d_decodes_all_e2m1_nibbles_and_e8m0_scales_with_discrimination() {
        use crate::fp::bf16_to_f32;

        // 2 rows x 36 cols (packed_cols = 18, scale_cols = ceil(36/32) = 2).
        let rows = 2usize;
        let packed_cols = 18usize;
        let cols = packed_cols * 2;
        let mut codes = vec![0u8; rows * packed_cols];
        for (i, slot) in codes.iter_mut().enumerate().take(8) {
            *slot = (2 * i) as u8 | (((2 * i + 1) as u8) << 4);
        }
        for i in 8..packed_cols {
            let lo = (i % 7 + 1) as u8;
            let hi = (8 + (i % 7 + 1)) as u8;
            codes[i] = lo | (hi << 4);
            codes[packed_cols + i] = hi | (lo << 4);
        }
        for i in 0..8 {
            let lo = (i % 7 + 1) as u8;
            let hi = (8 + (i % 7 + 1)) as u8;
            codes[packed_cols + i] = lo | (hi << 4);
        }
        // E8M0: 127 = 1.0, 128 = 2.0, 0x00 = 2^-127 (subnormal), 126 = 0.5.
        let scales = [127u8, 128, 0x00, 126];
        let mut out = vec![0u8; rows * cols * 2];
        dequantize_mxfp4_2d_to_bf16(&codes, &scales, rows, packed_cols, &mut out)
            .expect("dequantize mxfp4 2d");

        let got: Vec<f32> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect();

        let mut max_swapped_err = 0.0f32;
        for r in 0..rows {
            for c in 0..cols {
                let byte = codes[r * packed_cols + c / 2];
                let code = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let swapped = if c % 2 == 0 { byte >> 4 } else { byte & 0x0F };
                let blk = c / MXFP4_BLOCK_SIZE;
                let s = e8m0_to_f32(scales[r * 2 + blk]);
                let want = bf16_to_f32(bf16_from_f32(E2M1_VALUES[usize::from(code)] * s));
                let wrong = E2M1_VALUES[usize::from(swapped)] * s;
                let idx = r * cols + c;
                assert_eq!(got[idx].to_bits(), want.to_bits(), "r{r} c{c}");
                max_swapped_err = max_swapped_err.max((got[idx] - wrong).abs());
            }
        }
        assert!(
            max_swapped_err > 1.0,
            "swapped nibble order must fail discrimination: {max_swapped_err}"
        );
    }
}
