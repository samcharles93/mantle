//! bfloat16 and IEEE binary16 conversion helpers.
//!
//! These are bit-exact ports of the Go helpers used by the gq*/uq* codecs:
//! `bf16FromF32Bits`, `bf16ToF32`, `float32ToFP16Bits`, `fp16ToFloat32`.

/// Rounds an `f32` to bfloat16 bits (round-to-nearest-even on the truncated
/// 16 bits).
pub fn bf16_from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    let round = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

/// Widens bfloat16 bits to an `f32` (the upper 16 bits of the float).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts an `f32` to IEEE binary16 bits (round-to-nearest-even).
pub fn float32_to_fp16(value: f32) -> u16 {
    let u = value.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xFF) as i32;
    let frac = u & 0x007F_FFFF;

    match exp {
        0xFF => {
            if frac != 0 {
                sign | 0x7E00
            } else {
                sign | 0x7C00
            }
        }
        0 => sign,
        _ => {
            let mut e = exp - 127 + 15;
            if e >= 31 {
                return sign | 0x7C00;
            }
            if e <= 0 {
                if e < -10 {
                    return sign;
                }
                let mut m = frac | 0x0080_0000;
                let shift = (14 - e) as u32;
                let round = 1u32 << (shift - 1);
                m = m
                    .wrapping_add(round)
                    .wrapping_sub(1)
                    .wrapping_add((m >> shift) & 1);
                return sign | (m >> shift) as u16;
            }

            let mut m = frac;
            m = m.wrapping_add(0x0FFF).wrapping_add((m >> 13) & 1);
            if m & 0x0080_0000 != 0 {
                m = 0;
                e += 1;
                if e >= 31 {
                    return sign | 0x7C00;
                }
            }
            sign | ((e as u32) << 10) as u16 | (m >> 13) as u16
        }
    }
}

/// Converts IEEE binary16 bits to an `f32`.
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits) >> 15) & 1;
    let exp = (u32::from(bits) >> 10) & 0x1F;
    let frac = u32::from(bits) & 0x3FF;

    let out = match exp {
        0 => {
            if frac == 0 {
                sign << 31
            } else {
                let mut frac = frac;
                let mut e = 127 - 15 + 1;
                while frac & 0x400 == 0 {
                    frac <<= 1;
                    e -= 1;
                }
                let frac = frac & 0x3FF;
                (sign << 31) | (e << 23) | (frac << 13)
            }
        }
        0x1F => (sign << 31) | 0x7F80_0000 | (frac << 13),
        _ => {
            let e = exp + (127 - 15);
            (sign << 31) | (e << 23) | (frac << 13)
        }
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_trip() {
        for value in [0.0f32, 1.0, -2.5, 0.007_812_5, 3.0e-6] {
            let back = bf16_to_f32(bf16_from_f32(value));
            assert!((back - value).abs() <= value.abs() / 128.0);
        }
    }

    #[test]
    fn fp16_special_values() {
        assert_eq!(float32_to_fp16(f32::INFINITY), 0x7C00);
        assert_eq!(float32_to_fp16(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(float32_to_fp16(0.0), 0);
        assert_eq!(float32_to_fp16(-0.0), 0x8000);
        assert!(float32_to_fp16(f32::NAN) & 0x7C00 == 0x7C00);
        assert_eq!(fp16_to_f32(0x3C00), 1.0);
        assert_eq!(fp16_to_f32(0xC000), -2.0);
        assert_eq!(fp16_to_f32(0x0001), 5.960_464_5e-8);
    }
}
