//! float8 E4M3 (FN) and NVFP4 E2M1 decoders for checkpoint import.
//!
//! These match transformers' `Inkling2LoopDequantizeExperts` and
//! `torch.float8_e4m3fn`: one sign bit, four exponent bits (bias 7) and three
//! mantissa bits, so the largest finite value is 448 and `0x7F`/`0xFF` are NaN.
//! Decoding is exact in f32.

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
}
