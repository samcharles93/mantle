//! Ports of the Go `math` functions whose exact bits reach the outputs of the
//! ops in this crate: `Sin`, `Cos`, `Sincos`, `Log1p` and `Erf` (RoPE, softplus
//! and the exact GELU).
//!
//! Go's amd64 implementations are pure Go (fdlibm / Cephes), not glibc, so
//! calling Rust's `f64::sin` would not be bit-identical. The operation order
//! below mirrors `$GOROOT/src/math/sin.go`, `sincos.go`, `trig_reduce.go` and
//! `log1p.go`. Rust does not contract multiply-add by default, which is also
//! how the Go compiler treats these expressions.

const PI4: f64 = f64::from_bits(0x3fe921fb54442d18);
const FOUR_OVER_PI: f64 = f64::from_bits(0x3ff45f306dc9c883);
const REDUCE_THRESHOLD: f64 = (1u64 << 29) as f64;

// Pi/4 split into three parts, from sin.go.
const PI4A: f64 = f64::from_bits(0x3fe921fb40000000);
const PI4B: f64 = f64::from_bits(0x3e64442d00000000);
const PI4C: f64 = f64::from_bits(0x3ce8469898cc5170);

// sin coefficients, from sin.go.
const SIN: [f64; 6] = [
    f64::from_bits(0x3de5d8fd1fd19ccd),
    f64::from_bits(0xbe5ae5e5a9291f5d),
    f64::from_bits(0x3ec71de3567d48a1),
    f64::from_bits(0xbf2a01a019bfdf03),
    f64::from_bits(0x3f8111111110f7d0),
    f64::from_bits(0xbfc5555555555548),
];

// cos coefficients, from sin.go.
const COS: [f64; 6] = [
    f64::from_bits(0xbda8fa49a0861a9b),
    f64::from_bits(0x3e21ee9d7b4e3f05),
    f64::from_bits(0xbe927e4f7eac4bc6),
    f64::from_bits(0x3efa01a019c844f5),
    f64::from_bits(0xbf56c16c16c14f91),
    f64::from_bits(0x3fa555555555554b),
];

// 4/pi as 19 64-bit digits plus the leading one bit, from trig_reduce.go.
const M_PI4: [u64; 20] = [
    0x0000000000000001,
    0x45f306dc9c882a53,
    0xf84eafa3ea69bb81,
    0xb6c52b3278872083,
    0xfca2c757bd778ac3,
    0x6e48dc74849ba5c0,
    0x0c925dd413a32439,
    0xfc3bd63962534e7d,
    0xd1046bea5d768909,
    0xd338e04d68befc82,
    0x7323ac7306a673e9,
    0x3908bf177bf25076,
    0x3ff12fffbc0b301f,
    0xde5e2316b414da3e,
    0xda6cfd9e4f96136e,
    0x9e8c7ecd3cbfd45a,
    0xea4f758fd7cbe2f6,
    0x7a0e73ef14a525d4,
    0xd7f6bf623f1aba10,
    0xac06608df8f6d757,
];

const BIAS: i32 = 1023;
const SHIFT: u32 = 52;
const MASK: u64 = 0x7ff;

#[inline]
fn shr(x: u64, n: u32) -> u64 {
    if n >= 64 { 0 } else { x >> n }
}

#[inline]
fn shl(x: u64, n: u32) -> u64 {
    if n >= 64 { 0 } else { x << n }
}

#[inline]
fn poly_sin(zz: f64) -> f64 {
    ((((SIN[0] * zz + SIN[1]) * zz + SIN[2]) * zz + SIN[3]) * zz + SIN[4]) * zz + SIN[5]
}

#[inline]
fn poly_cos(zz: f64) -> f64 {
    ((((COS[0] * zz + COS[1]) * zz + COS[2]) * zz + COS[3]) * zz + COS[4]) * zz + COS[5]
}

/// Payne-Hanek range reduction by pi/4, port of `trigReduce`.
fn trig_reduce(x: f64) -> (u64, f64) {
    if x < PI4 {
        return (0, x);
    }
    let ix_bits = x.to_bits();
    let exp = ((ix_bits >> SHIFT) & MASK) as i32 - BIAS - SHIFT as i32;
    let mut ix = ix_bits & !(MASK << SHIFT);
    ix |= 1 << SHIFT;

    let digit = ((exp + 61) / 64) as usize;
    let bitshift = ((exp + 61) % 64) as u32;
    let z0 = shl(M_PI4[digit], bitshift) | shr(M_PI4[digit + 1], 64 - bitshift);
    let z1 = shl(M_PI4[digit + 1], bitshift) | shr(M_PI4[digit + 2], 64 - bitshift);
    let z2 = shl(M_PI4[digit + 2], bitshift) | shr(M_PI4[digit + 3], 64 - bitshift);

    let z2_hi = ((z2 as u128 * ix as u128) >> 64) as u64;
    let z1_prod = z1 as u128 * ix as u128;
    let z1_hi = (z1_prod >> 64) as u64;
    let z1_lo = z1_prod as u64;
    let z0_lo = z0.wrapping_mul(ix);

    let (lo, c) = z1_lo.overflowing_add(z2_hi);
    let (hi0, _) = z0_lo.overflowing_add(z1_hi);
    let mut hi = hi0.wrapping_add(c as u64);

    let mut j = hi >> 61;
    hi = (hi << 3) | (lo >> 61);
    let lz = hi.leading_zeros() as u64;
    let e = (BIAS as u64).wrapping_sub(lz + 1);
    let n = lz + 1;
    hi = shl(hi, n as u32) | shr(lo, 64u32.wrapping_sub(n as u32));
    hi = shr(hi, 64 - SHIFT);
    hi |= shl(e, SHIFT);
    let mut z = f64::from_bits(hi);
    if j & 1 == 1 {
        j = j.wrapping_add(1) & 7;
        z -= 1.0;
    }
    (j, z * PI4)
}

/// Port of `math.Sin`.
pub fn go_sin(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::NAN;
    }

    let mut sign = false;
    let mut x = x;
    if x < 0.0 {
        x = -x;
        sign = true;
    }

    let (mut j, z) = if x >= REDUCE_THRESHOLD {
        trig_reduce(x)
    } else {
        let mut j = (x * FOUR_OVER_PI) as u64;
        let mut y = j as f64;
        if j & 1 == 1 {
            j += 1;
            y += 1.0;
        }
        j &= 7;
        (j, ((x - y * PI4A) - y * PI4B) - y * PI4C)
    };
    if j > 3 {
        sign = !sign;
        j -= 4;
    }

    let zz = z * z;
    let y = if j == 1 || j == 2 {
        1.0 - 0.5 * zz + zz * zz * poly_cos(zz)
    } else {
        z + z * zz * poly_sin(zz)
    };
    if sign { -y } else { y }
}

/// Port of `math.Cos`.
pub fn go_cos(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }

    let mut sign = false;
    let x = x.abs();

    let (mut j, z) = if x >= REDUCE_THRESHOLD {
        trig_reduce(x)
    } else {
        let mut j = (x * FOUR_OVER_PI) as u64;
        let mut y = j as f64;
        if j & 1 == 1 {
            j += 1;
            y += 1.0;
        }
        j &= 7;
        (j, ((x - y * PI4A) - y * PI4B) - y * PI4C)
    };
    if j > 3 {
        j -= 4;
        sign = !sign;
    }
    if j > 1 {
        sign = !sign;
    }

    let zz = z * z;
    let y = if j == 1 || j == 2 {
        z + z * zz * poly_sin(zz)
    } else {
        1.0 - 0.5 * zz + zz * zz * poly_cos(zz)
    };
    if sign { -y } else { y }
}

/// Port of `math.Sincos`. Used by the AVX-512 RoPE path, which calls Sincos;
/// the AVX2 path calls Sin and Cos separately. Both agree bit-for-bit.
pub fn go_sincos(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (x, 1.0);
    }
    if x.is_nan() || x.is_infinite() {
        return (f64::NAN, f64::NAN);
    }

    let mut sin_sign = false;
    let mut cos_sign = false;
    let mut x = x;
    if x < 0.0 {
        x = -x;
        sin_sign = true;
    }

    let (mut j, z) = if x >= REDUCE_THRESHOLD {
        trig_reduce(x)
    } else {
        let mut j = (x * FOUR_OVER_PI) as u64;
        let mut y = j as f64;
        if j & 1 == 1 {
            j += 1;
            y += 1.0;
        }
        j &= 7;
        (j, ((x - y * PI4A) - y * PI4B) - y * PI4C)
    };
    if j > 3 {
        j -= 4;
        sin_sign = !sin_sign;
        cos_sign = !cos_sign;
    }
    if j > 1 {
        cos_sign = !cos_sign;
    }

    let zz = z * z;
    let mut cos = 1.0 - 0.5 * zz + zz * zz * poly_cos(zz);
    let mut sin = z + z * zz * poly_sin(zz);
    if j == 1 || j == 2 {
        core::mem::swap(&mut sin, &mut cos);
    }
    if cos_sign {
        cos = -cos;
    }
    if sin_sign {
        sin = -sin;
    }
    (sin, cos)
}

// erf constants, from erf.go.
const ERX: f64 = f64::from_bits(0x3FEB0AC160000000);
const EFX: f64 = f64::from_bits(0x3FC06EBA8214DB69);
const EFX8: f64 = f64::from_bits(0x3FF06EBA8214DB69);
const PP0: f64 = f64::from_bits(0x3FC06EBA8214DB68);
const PP1: f64 = f64::from_bits(0xBFD4CD7D691CB913);
const PP2: f64 = f64::from_bits(0xBF9D2A51DBD7194F);
const PP3: f64 = f64::from_bits(0xBF77A291236668E4);
const PP4: f64 = f64::from_bits(0xBEF8EAD6120016AC);
const QQ1: f64 = f64::from_bits(0x3FD97779CDDADC09);
const QQ2: f64 = f64::from_bits(0x3FB0A54C5536CEBA);
const QQ3: f64 = f64::from_bits(0x3F74D022C4D36B0F);
const QQ4: f64 = f64::from_bits(0x3F215DC9221C1A10);
const QQ5: f64 = f64::from_bits(0xBED09C4342A26120);
const PA0: f64 = f64::from_bits(0xBF6359B8BEF77538);
const PA1: f64 = f64::from_bits(0x3FDA8D00AD92B34D);
const PA2: f64 = f64::from_bits(0xBFD7D240FBB8C3F1);
const PA3: f64 = f64::from_bits(0x3FD45FCA805120E4);
const PA4: f64 = f64::from_bits(0xBFBC63983D3E28EC);
const PA5: f64 = f64::from_bits(0x3FA22A36599795EB);
const PA6: f64 = f64::from_bits(0xBF61BF380A96073F);
const QA1: f64 = f64::from_bits(0x3FBB3E6618EEE323);
const QA2: f64 = f64::from_bits(0x3FE14AF092EB6F33);
const QA3: f64 = f64::from_bits(0x3FB2635CD99FE9A7);
const QA4: f64 = f64::from_bits(0x3FC02660E763351F);
const QA5: f64 = f64::from_bits(0x3F8BEDC26B51DD1C);
const QA6: f64 = f64::from_bits(0x3F888B545735151D);
const RA0: f64 = f64::from_bits(0xBF843412600D6435);
const RA1: f64 = f64::from_bits(0xBFE63416E4BA7360);
const RA2: f64 = f64::from_bits(0xC0251E0441B0E726);
const RA3: f64 = f64::from_bits(0xC04F300AE4CBA38D);
const RA4: f64 = f64::from_bits(0xC0644CB184282266);
const RA5: f64 = f64::from_bits(0xC067135CEBCCABB2);
const RA6: f64 = f64::from_bits(0xC054526557E4D2F2);
const RA7: f64 = f64::from_bits(0xC023A0EFC69AC25C);
const SA1: f64 = f64::from_bits(0x4033A6B9BD707687);
const SA2: f64 = f64::from_bits(0x4061350C526AE721);
const SA3: f64 = f64::from_bits(0x407B290DD58A1A71);
const SA4: f64 = f64::from_bits(0x40842B1921EC2868);
const SA5: f64 = f64::from_bits(0x407AD02157700314);
const SA6: f64 = f64::from_bits(0x405B28A3EE48AE2C);
const SA7: f64 = f64::from_bits(0x401A47EF8E484A93);
const SA8: f64 = f64::from_bits(0xBFAEEFF2EE749A62);
const RB0: f64 = f64::from_bits(0xBF84341239E86F4A);
const RB1: f64 = f64::from_bits(0xBFE993BA70C285DE);
const RB2: f64 = f64::from_bits(0xC031C209555F995A);
const RB3: f64 = f64::from_bits(0xC064145D43C5ED98);
const RB4: f64 = f64::from_bits(0xC083EC881375F228);
const RB5: f64 = f64::from_bits(0xC09004616A2E5992);
const RB6: f64 = f64::from_bits(0xC07E384E9BDC383F);
const SB1: f64 = f64::from_bits(0x403E568B261D5190);
const SB2: f64 = f64::from_bits(0x40745CAE221B9F0A);
const SB3: f64 = f64::from_bits(0x409802EB189D5118);
const SB4: f64 = f64::from_bits(0x40A8FFB7688C246A);
const SB5: f64 = f64::from_bits(0x40A3F219CEDF3BE6);
const SB6: f64 = f64::from_bits(0x407DA874E79FE763);
const SB7: f64 = f64::from_bits(0xC03670E242712D62);

/// Port of `math.Erf` (`erf.go`), the Cephes rational approximations.
///
/// The two `exp` calls are the platform's rather than Go's `math.Exp`: the two
/// agree to within an ulp of f64, which is far below the f32 resolution of the
/// GELU this feeds.
pub fn go_erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    const VERY_TINY: f64 = 2.848094538889218e-306;
    const SMALL: f64 = 1.0 / (1u64 << 28) as f64;

    let sign = x < 0.0;
    let x = if sign { -x } else { x };
    if x < 0.84375 {
        let temp = if x < SMALL {
            if x < VERY_TINY {
                0.125 * (8.0 * x + EFX8 * x)
            } else {
                x + EFX * x
            }
        } else {
            let z = x * x;
            let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
            let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
            let y = r / s;
            x + x * y
        };
        return if sign { -temp } else { temp };
    }
    if x < 1.25 {
        let s = x - 1.0;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        return if sign { -ERX - p / q } else { ERX + p / q };
    }
    if x >= 6.0 {
        return if sign { -1.0 } else { 1.0 };
    }
    let s = 1.0 / (x * x);
    let (r, s) = if x < 1.0 / 0.35 {
        (
            RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7)))))),
            1.0 + s
                * (SA1
                    + s * (SA2
                        + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8))))))),
        )
    } else {
        (
            RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6))))),
            1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7)))))),
        )
    };
    // Pseudo-single precision x, so the two exponentials stay in range apart.
    let z = f64::from_bits(x.to_bits() & 0xffff_ffff_0000_0000);
    let r = (-z * z - 0.5625).exp() * ((z - x) * (z + x) + r / s).exp();
    if sign { r / x - 1.0 } else { 1.0 - r / x }
}

// log1p constants, from log1p.go.
const SQRT2M1: f64 = f64::from_bits(0x3fda827999fcef32);
const SQRT2HALFM1: f64 = f64::from_bits(0xbfd2bec333018867);
const SMALL: f64 = 1.0 / (1u64 << 29) as f64;
const TINY: f64 = 1.0 / (1u64 << 54) as f64;
const TWO53: f64 = (1u64 << 53) as f64;
const LN2HI: f64 = f64::from_bits(0x3fe62e42fee00000);
const LN2LO: f64 = f64::from_bits(0x3dea39ef35793c76);
const LP1: f64 = f64::from_bits(0x3fe5555555555593);
const LP2: f64 = f64::from_bits(0x3fd999999997fa04);
const LP3: f64 = f64::from_bits(0x3fd2492494229359);
const LP4: f64 = f64::from_bits(0x3fcc71c51d8e78af);
const LP5: f64 = f64::from_bits(0x3fc7466496cb03de);
const LP6: f64 = f64::from_bits(0x3fc39a09d078c69f);
const LP7: f64 = f64::from_bits(0x3fc2f112df3e5244);

/// Port of `math.Log1p`. Softplus calls it on a non-negative finite value.
pub fn go_log1p(x: f64) -> f64 {
    if x < -1.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    let absx = x.abs();
    let mut f;
    let mut iu: u64;
    let mut k: i32 = 1;

    if absx < SQRT2M1 {
        if absx < SMALL {
            if absx < TINY {
                return x;
            }
            return x - x * x * 0.5;
        }
        if x > SQRT2HALFM1 {
            k = 0;
            f = x;
            iu = 1;
        } else {
            f = 0.0;
            iu = 0;
        }
    } else {
        f = 0.0;
        iu = 0;
    }

    let mut c = 0.0f64;
    if k != 0 {
        let mut u;
        if absx < TWO53 {
            u = 1.0 + x;
            iu = u.to_bits();
            k = ((iu >> 52) as i64 - 1023) as i32;
            if k > 0 {
                c = 1.0 - (u - x);
            } else {
                c = x - (u - 1.0);
            }
            c /= u;
        } else {
            u = x;
            iu = u.to_bits();
            k = ((iu >> 52) as i64 - 1023) as i32;
            c = 0.0;
        }
        iu &= 0x000f_ffff_ffff_ffff;
        if iu < 0x0006_a09e_667f_3bcd {
            u = f64::from_bits(iu | 0x3ff0_0000_0000_0000);
        } else {
            k += 1;
            u = f64::from_bits(iu | 0x3fe0_0000_0000_0000);
            iu = (0x0010_0000_0000_0000 - iu) >> 2;
        }
        f = u - 1.0;
    }

    let hfsq = 0.5 * f * f;
    if iu == 0 {
        if f == 0.0 {
            if k == 0 {
                return 0.0;
            }
            c += k as f64 * LN2LO;
            return k as f64 * LN2HI + c;
        }
        let r = hfsq * (1.0 - f64::from_bits(0x3fe5555555555555) * f);
        if k == 0 {
            return f - r;
        }
        return k as f64 * LN2HI - ((r - (k as f64 * LN2LO + c)) - f);
    }

    let s = f / (2.0 + f);
    let z = s * s;
    let r = z * (LP1 + z * (LP2 + z * (LP3 + z * (LP4 + z * (LP5 + z * (LP6 + z * LP7))))));
    if k == 0 {
        return f - (hfsq - s * (hfsq + r));
    }
    k as f64 * LN2HI - ((hfsq - (s * (hfsq + r) + (k as f64 * LN2LO + c))) - f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_cos_agree_with_sincos() {
        // Both Rust ports must agree bit-for-bit, since the Go AVX2 and AVX-512
        // RoPE paths use different entry points.
        for bits in [
            0x0000_0000_0000_0000u64,
            0x8000_0000_0000_0000,
            0x3fe0_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x4093_4a78_4c4a_0000,
            0x40c8_1c6e_0b1c_0000,
            0x41cd_cd65_0000_0000,
            0x41e0_0000_0000_0000,
            0x7ff0_0000_0000_0000,
        ] {
            let x = f64::from_bits(bits);
            let (s, c) = go_sincos(x);
            assert_eq!(s.to_bits(), go_sin(x).to_bits(), "sin {x}");
            assert_eq!(c.to_bits(), go_cos(x).to_bits(), "cos {x}");
        }
    }

    #[test]
    fn erf_known_values() {
        // math.erf at the interval boundaries of the Cephes approximations, to
        // within the 1 ulp of f64 the platform `exp` can cost.
        for (x, want) in [
            (0.0, 0.0),
            (0.1, 0.1124629160182849),
            (0.5, 0.5204998778130465),
            (0.84375, 0.7672256612323416),
            (1.0, 0.8427007929497149),
            (1.25, 0.9229001282564583),
            (2.0, 0.9953222650189527),
            (2.857142857142857, 0.9999466876886117),
            (3.0, 0.9999779095030014),
            (5.0, 0.9999999999984626),
            (6.0, 1.0),
            (10.0, 1.0),
            (-1.0, -0.8427007929497149),
            (-3.0, -0.9999779095030014),
        ] {
            let got = go_erf(x);
            assert!((got - want).abs() <= 1e-15, "erf({x}) = {got}, want {want}");
        }
        assert!(go_erf(f64::NAN).is_nan());
        assert_eq!(go_erf(f64::INFINITY), 1.0);
        assert_eq!(go_erf(f64::NEG_INFINITY), -1.0);
        // Odd symmetry holds to the last bit.
        for x in [0.3, 1.0, 1.7, 4.2] {
            assert_eq!(go_erf(-x).to_bits(), (-go_erf(x)).to_bits(), "erf({x})");
        }
    }

    #[test]
    fn log1p_known_values() {
        assert_eq!(go_log1p(0.0), 0.0);
        assert_eq!(go_log1p(f64::INFINITY), f64::INFINITY);
        assert!(go_log1p(-2.0).is_nan());
        let v = go_log1p(1.0);
        assert!((v - core::f64::consts::LN_2).abs() < 1e-15);
    }
}
