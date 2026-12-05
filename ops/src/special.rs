//! Special functions `std` does not provide on stable Rust.
//!
//! `f64::erf` is still behind the unstable `float_erf` feature, so the error
//! function lives here. It is fdlibm's `s_erf.c`: rational approximations on
//! `[0, 0.84375)`, `[0.84375, 1.25)`, `[1.25, 1/0.35)` and `[1/0.35, 6)`, with
//! the last two ranges finishing through `exp`. Once `f64::erf` stabilises this
//! module can go, at the cost of moving the bits of [`crate::activations::gelu_exact`].

// Coefficients as raw bits, so the constants are exact without relying on how
// a long decimal literal rounds.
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

/// The error function. Odd by construction, saturates to ±1 from `|x| >= 6`,
/// and propagates NaN.
pub fn erf(x: f64) -> f64 {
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
    let z = f64::from_bits(x.to_bits() & 0xffff_ffff_0000_0000);
    let r = (-z * z - 0.5625).exp() * ((z - x) * (z + x) + r / s).exp();
    if sign { r / x - 1.0 } else { 1.0 - r / x }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_known_values() {
        // One point per approximation range and on each boundary.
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
            let got = erf(x);
            assert!((got - want).abs() <= 1e-15, "erf({x}) = {got}, want {want}");
        }
        assert!(erf(f64::NAN).is_nan());
        assert_eq!(erf(f64::INFINITY), 1.0);
        assert_eq!(erf(f64::NEG_INFINITY), -1.0);
        for x in [0.3, 1.0, 1.7, 4.2] {
            assert_eq!(erf(-x).to_bits(), (-erf(x)).to_bits(), "erf({x})");
        }
    }
}
