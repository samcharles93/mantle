#![allow(clippy::excessive_precision)]

//! Bit-exact ports of the Go `math` functions RoPE uses.
//!
//! `std`'s `sin`, `cos`, `powf` and `ln` are correctly rounded glibc/LLVM
//! implementations. Go uses its own portable Cephes-derived algorithms (and an
//! assembly `Log` on amd64), so the last bit can differ. The RoPE tables are
//! compared as raw bits, which makes those differences load failures, so the
//! Go algorithms are reproduced here operation for operation.
//!
//! The decimal literals below are copied verbatim from the Go source, which
//! carries more digits than an f64 holds. They are intentional: the rounding
//! of the full literal is the constant Go uses.
//!
//! Sources: Go 1.27 `math/sin.go`, `math/trig_reduce.go`, `math/pow.go`,
//! `math/exp.go`, `math/frexp.go`, `math/ldexp.go`, `math/modf.go`,
//! `math/bits.go` and `math/log_amd64.s`.

const SIGN_MASK: u64 = 1 << 63;
const NEG_INFINITY_BITS: u64 = 0xFFF0_0000_0000_0000;
const POS_INFINITY_BITS: u64 = 0x7FF0_0000_0000_0000;
const NAN_BITS: u64 = 0x7FF8_0000_0000_0001;
const EXPONENT_SHIFT: u32 = 52;
const EXPONENT_MASK: u64 = 0x7FF;
const BIAS: i64 = 1023;

/// `math.Pi`.
pub const PI: f64 = std::f64::consts::PI;

/// `4 / Pi` as a float64, computed with Go's arbitrary-precision constant
/// arithmetic before rounding. A runtime `4.0 / PI` can round differently.
const FOUR_OVER_PI: f64 = f64::from_bits(0x3FF4_5F30_6DC9_C883);

/// Go's `math.NaN()`.
pub fn nan() -> f64 {
    f64::from_bits(NAN_BITS)
}

/// Go's `math.IsNaN`.
#[allow(clippy::eq_op)]
pub fn is_nan(x: f64) -> bool {
    x != x
}

/// Go's `math.IsInf` for the three sign conventions.
pub fn is_inf(x: f64, sign: i32) -> bool {
    if sign == 0 {
        abs(x) > f64::MAX
    } else if sign < 0 {
        -x > f64::MAX
    } else {
        x > f64::MAX
    }
}

/// Go's `math.Abs`.
pub fn abs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !SIGN_MASK)
}

/// Go's `math.Signbit`.
pub fn signbit(x: f64) -> bool {
    x.to_bits() & SIGN_MASK != 0
}

/// Go's `math.Copysign`.
pub fn copysign(x: f64, y: f64) -> f64 {
    f64::from_bits((x.to_bits() & !SIGN_MASK) | (y.to_bits() & SIGN_MASK))
}

/// Go's `math.Trunc`.
pub fn trunc(x: f64) -> f64 {
    x.trunc()
}

/// Go's `math.Modf`.
pub fn modf(x: f64) -> (f64, f64) {
    let integer = trunc(x);
    (integer, copysign(x - integer, x))
}

/// Go's `math.Log` on amd64 (`math/log_amd64.s`).
pub fn log(x: f64) -> f64 {
    const HSQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const LN2HI: f64 = 6.931_471_803_691_238_164_90e-1;
    const LN2LO: f64 = 1.908_214_929_270_587_700_02e-10;
    const L1: f64 = 6.666_666_666_666_735_130e-1;
    const L2: f64 = 3.999_999_999_940_941_908e-1;
    const L3: f64 = 2.857_142_874_366_239_149e-1;
    const L4: f64 = 2.222_219_843_214_978_396e-1;
    const L5: f64 = 1.818_357_216_161_805_012e-1;
    const L6: f64 = 1.531_383_769_920_937_332e-1;
    const L7: f64 = 1.479_819_860_511_658_591e-1;

    let bits = x.to_bits();
    if bits & !SIGN_MASK == 0 {
        return f64::from_bits(NEG_INFINITY_BITS);
    }
    if (bits as i64) < 0 {
        return nan();
    }
    if bits >= POS_INFINITY_BITS {
        return x;
    }

    let mantissa = bits & 0x000F_FFFF_FFFF_FFFF;
    let mut f1 = f64::from_bits(mantissa | 0x3FE0_0000_0000_0000);
    let mut k = (((bits >> EXPONENT_SHIFT) & EXPONENT_MASK) as i64) - 0x3FE;
    if f1 <= HSQRT2 {
        k -= 1;
        f1 *= 2.0;
    }
    let f = f1 - 1.0;
    let s = f / (2.0 + f);
    let s2 = s * s;
    let s4 = s2 * s2;

    let mut t1 = L7 * s4;
    t1 += L5;
    t1 *= s4;
    t1 += L3;
    t1 *= s4;
    t1 += L1;
    let t1 = s2 * t1;

    let mut t2 = L6 * s4;
    t2 += L4;
    t2 *= s4;
    t2 += L2;
    let t2 = s4 * t2;

    let r = t1 + t2;
    let hfsq = 0.5 * f * f;
    let kf = k as f64;
    kf * LN2HI - ((hfsq - (s * (hfsq + r) + kf * LN2LO)) - f)
}

fn normalize(x: f64) -> (f64, i64) {
    const SMALLEST_NORMAL: f64 = 2.225_073_858_507_201_4e-308;
    if abs(x) < SMALLEST_NORMAL {
        (x * 4_503_599_627_370_496.0, -52)
    } else {
        (x, 0)
    }
}

/// Go's `math.Frexp`.
fn frexp(f: f64) -> (f64, i64) {
    if f == 0.0 {
        return (f, 0);
    }
    if is_inf(f, 0) || is_nan(f) {
        return (f, 0);
    }
    let (f, mut exp) = normalize(f);
    let bits = f.to_bits();
    exp += ((bits >> EXPONENT_SHIFT) & EXPONENT_MASK) as i64 - BIAS + 1;
    let cleared = bits & !(EXPONENT_MASK << EXPONENT_SHIFT);
    let frac = f64::from_bits(cleared | (((BIAS - 1) as u64) << EXPONENT_SHIFT));
    (frac, exp)
}

/// Go's `math.Ldexp`.
fn ldexp(frac: f64, exp: i64) -> f64 {
    if frac == 0.0 {
        return frac;
    }
    if is_inf(frac, 0) || is_nan(frac) {
        return frac;
    }
    let (frac, extra) = normalize(frac);
    let mut exp = exp + extra;
    let mut bits = frac.to_bits();
    exp += ((bits >> EXPONENT_SHIFT) & EXPONENT_MASK) as i64 - BIAS;
    if exp < -1075 {
        return copysign(0.0, frac);
    }
    if exp > 1023 {
        return if frac < 0.0 {
            f64::from_bits(NEG_INFINITY_BITS)
        } else {
            f64::from_bits(POS_INFINITY_BITS)
        };
    }
    let mut multiplier = 1.0;
    if exp < -1022 {
        exp += 53;
        multiplier = f64::from_bits(0x3CA0_0000_0000_0000);
    }
    bits &= !(EXPONENT_MASK << EXPONENT_SHIFT);
    bits |= ((exp + BIAS) as u64) << EXPONENT_SHIFT;
    multiplier * f64::from_bits(bits)
}

/// Go's `math.Exp`, which is what `Pow` calls.
///
/// On amd64 Go dispatches to `archExp` (`math/exp_amd64.s`), and that assembly
/// has two paths: a plain polynomial path and an FMA path selected at runtime
/// by `cpu.X86.HasAVX && cpu.X86.HasFMA`. The FMA path rounds differently, so
/// both are reproduced and selected the same way.
pub fn exp(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")
        {
            return arch_exp(x, true);
        }
    }
    arch_exp(x, false)
}

fn arch_exp(x: f64, fused: bool) -> f64 {
    const LOG2E: f64 = std::f64::consts::LOG2_E;
    const LN2U: f64 = 0.693_147_180_559_662_956_511_601_805_686_950_683_593_75;
    const LN2L: f64 = 0.282_352_905_630_315_771_225_884_481_750_134_360_255_254_120_68e-12;
    const OVERFLOW: f64 = 7.097_827_128_933_84e+02;

    const SERIES_0: f64 = 0.5;
    const SERIES_1: f64 = 1.0;
    const SERIES_2: f64 = 2.0;
    const SERIES_3: f64 = 1.666_666_666_666_666_666_7e-1;
    const SERIES_4: f64 = 4.166_666_666_666_666_666_7e-2;
    const SERIES_5: f64 = 8.333_333_333_333_333_333_3e-3;
    const SERIES_6: f64 = 1.388_888_888_888_888_888_9e-3;
    const SERIES_7: f64 = 1.984_126_984_126_984_127_0e-4;
    const SERIES_8: f64 = 2.480_158_730_158_730_158_7e-5;

    let bits = x.to_bits();
    if bits & !SIGN_MASK >= POS_INFINITY_BITS {
        if bits == NEG_INFINITY_BITS {
            return 0.0;
        }
        return x;
    }
    if x > OVERFLOW {
        return f64::from_bits(POS_INFINITY_BITS);
    }

    // CVTSD2SL uses the default round-to-nearest-even mode, not truncation.
    let exponent = (LOG2E * x).round_ties_even() as i32;
    let exponent_float = f64::from(exponent);

    let mut reduced = if fused {
        let reduced = (-exponent_float).mul_add(LN2U, x);
        (-exponent_float).mul_add(LN2L, reduced)
    } else {
        let reduced = x - exponent_float * LN2U;
        reduced - exponent_float * LN2L
    };
    reduced *= 0.0625;

    let mut series = SERIES_8;
    if fused {
        series = series.mul_add(reduced, SERIES_7);
        series = series.mul_add(reduced, SERIES_6);
        series = series.mul_add(reduced, SERIES_5);
        series = series.mul_add(reduced, SERIES_4);
        series = series.mul_add(reduced, SERIES_3);
        series = series.mul_add(reduced, SERIES_0);
        series = series.mul_add(reduced, SERIES_1);
    } else {
        series = series * reduced + SERIES_7;
        series = series * reduced + SERIES_6;
        series = series * reduced + SERIES_5;
        series = series * reduced + SERIES_4;
        series = series * reduced + SERIES_3;
        series = series * reduced + SERIES_0;
        series = series * reduced + SERIES_1;
    }
    reduced *= series;

    // The FMA path folds the last squaring and the `+1` into one multiply-add:
    // three plain squarings, then `x*(x+2) + 1`. The plain path does four
    // squarings and a separate add.
    if fused {
        for _ in 0..3 {
            let factor = reduced + SERIES_2;
            reduced *= factor;
        }
        let factor = reduced + SERIES_2;
        reduced = reduced.mul_add(factor, SERIES_1);
    } else {
        for _ in 0..4 {
            let factor = reduced + SERIES_2;
            reduced *= factor;
        }
        reduced += SERIES_1;
    }

    let mut biased = exponent + 0x3FF;
    if biased <= 0 {
        if biased < -52 {
            return 0.0;
        }
        biased += 0x3FE;
        reduced *= f64::from_bits((biased as u64) << EXPONENT_SHIFT);
        biased = 1;
    } else if biased >= 0x7FF {
        return f64::from_bits(POS_INFINITY_BITS);
    }
    reduced * f64::from_bits((biased as u64) << EXPONENT_SHIFT)
}

fn is_odd_int(x: f64) -> bool {
    if abs(x) >= 9_007_199_254_740_992.0 {
        return false;
    }
    let (integer, fraction) = modf(x);
    fraction == 0.0 && (integer as i64) & 1 == 1
}

/// Go's `math.Pow` (`math/pow.go`), including the `Exp`/`Log` path.
pub fn pow(x: f64, y: f64) -> f64 {
    let pos_inf = f64::from_bits(POS_INFINITY_BITS);
    let neg_inf = f64::from_bits(NEG_INFINITY_BITS);

    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if y == 1.0 {
        return x;
    }
    if is_nan(x) || is_nan(y) {
        return nan();
    }
    if x == 0.0 {
        return if y < 0.0 {
            if signbit(x) && is_odd_int(y) {
                neg_inf
            } else {
                pos_inf
            }
        } else if y > 0.0 {
            if signbit(x) && is_odd_int(y) { x } else { 0.0 }
        } else {
            0.0
        };
    }
    if is_inf(y, 0) {
        if x == -1.0 {
            return 1.0;
        }
        return if (abs(x) < 1.0) == is_inf(y, 1) {
            0.0
        } else {
            pos_inf
        };
    }
    if is_inf(x, 0) {
        if is_inf(x, -1) {
            return pow(1.0 / x, -y);
        }
        // y is finite, non-zero and not an integer edge case here, so the
        // only remaining split is the sign.
        return if y < 0.0 { 0.0 } else { pos_inf };
    }
    if y == 0.5 {
        return x.sqrt();
    }
    if y == -0.5 {
        return 1.0 / x.sqrt();
    }

    let (yi, yf) = modf(abs(y));
    if yf != 0.0 && x < 0.0 {
        return nan();
    }
    if yi >= 9_223_372_036_854_775_808.0 {
        if x == -1.0 {
            return 1.0;
        }
        return if (abs(x) < 1.0) == (y > 0.0) {
            0.0
        } else {
            pos_inf
        };
    }

    let mut a1 = 1.0;
    let mut ae: i64 = 0;

    let mut yf = yf;
    let mut yi = yi;
    if yf != 0.0 {
        if yf > 0.5 {
            yf -= 1.0;
            yi += 1.0;
        }
        a1 = exp(yf * log(x));
    }

    let (mut x1, mut xe) = frexp(x);
    let mut i = yi as i64;
    while i != 0 {
        if !(-(1i64 << 12)..=(1i64 << 12)).contains(&xe) {
            ae += xe;
            break;
        }
        if i & 1 == 1 {
            a1 *= x1;
            ae += xe;
        }
        x1 *= x1;
        xe <<= 1;
        if x1 < 0.5 {
            x1 += x1;
            xe -= 1;
        }
        i >>= 1;
    }

    if y < 0.0 {
        a1 = 1.0 / a1;
        ae = -ae;
    }
    ldexp(a1, ae)
}

// sin coefficients
const SIN_COEFFICIENTS: [f64; 6] = [
    1.589_623_015_765_465_680_60e-10,
    -2.505_074_776_285_780_728_66e-8,
    2.755_731_362_138_572_452_13e-6,
    -1.984_126_982_958_953_859_96e-4,
    8.333_333_333_322_118_588_78e-3,
    -1.666_666_666_666_663_072_95e-1,
];

// cos coefficients
const COS_COEFFICIENTS: [f64; 6] = [
    -1.135_853_652_138_768_173_00e-11,
    2.087_570_084_197_473_167_78e-9,
    -2.755_731_417_929_673_881_12e-7,
    2.480_158_728_885_170_453_48e-5,
    -1.388_888_888_887_305_641_16e-3,
    4.166_666_666_666_659_292_18e-2,
];

const PI4A: f64 = 7.853_981_256_484_985_351_56e-1;
const PI4B: f64 = 3.774_894_707_930_798_176_68e-8;
const PI4C: f64 = 2.695_151_429_079_059_526_45e-15;
const REDUCE_THRESHOLD: f64 = 536_870_912.0; // 1 << 29

/// Binary digits of 4/pi, `math/trig_reduce.go`.
const MPI4: [u64; 20] = [
    0x0000_0000_0000_0001,
    0x45f3_06dc_9c88_2a53,
    0xf84e_afa3_ea69_bb81,
    0xb6c5_2b32_7887_2083,
    0xfca2_c757_bd77_8ac3,
    0x6e48_dc74_849b_a5c0,
    0x0c92_5dd4_13a3_2439,
    0xfc3b_d639_6253_4e7d,
    0xd104_6bea_5d76_8909,
    0xd338_e04d_68be_fc82,
    0x7323_ac73_06a6_73e9,
    0x3908_bf17_7bf2_5076,
    0x3ff1_2fff_bc0b_301f,
    0xde5e_2316_b414_da3e,
    0xda6c_fd9e_4f96_136e,
    0x9e8c_7ecd_3cbf_d45a,
    0xea4f_758f_d7cb_e2f6,
    0x7a0e_73ef_14a5_25d4,
    0xd7f6_bf62_3f1a_ba10,
    0xac06_608d_f8f6_d757,
];

fn mul64(a: u64, b: u64) -> (u64, u64) {
    let product = u128::from(a) * u128::from(b);
    ((product >> 64) as u64, product as u64)
}

fn add64(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let sum = u128::from(a) + u128::from(b) + u128::from(carry);
    (sum as u64, (sum >> 64) as u64)
}

fn trig_reduce(x: f64) -> (u64, f64) {
    let pi4 = PI / 4.0;
    if x < pi4 {
        return (0, x);
    }
    let mut ix = x.to_bits();
    let exp = ((ix >> EXPONENT_SHIFT) & EXPONENT_MASK) as i64 - BIAS - EXPONENT_SHIFT as i64;
    ix &= !(EXPONENT_MASK << EXPONENT_SHIFT);
    ix |= 1 << EXPONENT_SHIFT;

    let digit = ((exp + 61) / 64) as usize;
    let bitshift = ((exp + 61) % 64) as u32;
    let z0 = (MPI4[digit] << bitshift) | (MPI4[digit + 1] >> (64 - bitshift));
    let z1 = (MPI4[digit + 1] << bitshift) | (MPI4[digit + 2] >> (64 - bitshift));
    let z2 = (MPI4[digit + 2] << bitshift) | (MPI4[digit + 3] >> (64 - bitshift));

    let (z2hi, _) = mul64(z2, ix);
    let (z1hi, z1lo) = mul64(z1, ix);
    let z0lo = z0 * ix;
    let (lo, c) = add64(z1lo, z2hi, 0);
    let (mut hi, _) = add64(z0lo, z1hi, c);

    let mut j = hi >> 61;
    hi = (hi << 3) | (lo >> 61);
    let lz = hi.leading_zeros() as u64;
    let e = (BIAS as u64).wrapping_sub(lz + 1);
    let shift = lz + 1;
    let shifted_hi = if shift >= 64 { 0 } else { hi << shift };
    let shifted_lo = if 64 - shift >= 64 {
        0
    } else {
        lo >> (64 - shift)
    };
    hi = (shifted_hi | shifted_lo) >> (64 - EXPONENT_SHIFT as u64);
    hi |= e << EXPONENT_SHIFT;
    let mut z = f64::from_bits(hi);
    if j & 1 == 1 {
        j += 1;
        j &= 7;
        z -= 1.0;
    }
    (j, z * pi4)
}

/// Go's `math.Sin`.
pub fn sin(x: f64) -> f64 {
    if x == 0.0 || is_nan(x) {
        return x;
    }
    if is_inf(x, 0) {
        return nan();
    }

    let mut x = x;
    let mut sign = false;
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
        let z = ((x - y * PI4A) - y * PI4B) - y * PI4C;
        (j, z)
    };

    if j > 3 {
        sign = !sign;
        j -= 4;
    }
    let zz = z * z;
    let y = if j == 1 || j == 2 {
        1.0 - 0.5 * zz
            + zz * zz
                * ((((((COS_COEFFICIENTS[0] * zz) + COS_COEFFICIENTS[1]) * zz
                    + COS_COEFFICIENTS[2])
                    * zz
                    + COS_COEFFICIENTS[3])
                    * zz
                    + COS_COEFFICIENTS[4])
                    * zz
                    + COS_COEFFICIENTS[5])
    } else {
        z + z
            * zz
            * ((((((SIN_COEFFICIENTS[0] * zz) + SIN_COEFFICIENTS[1]) * zz + SIN_COEFFICIENTS[2])
                * zz
                + SIN_COEFFICIENTS[3])
                * zz
                + SIN_COEFFICIENTS[4])
                * zz
                + SIN_COEFFICIENTS[5])
    };
    if sign { -y } else { y }
}

/// Go's `math.Cos`.
pub fn cos(x: f64) -> f64 {
    if is_nan(x) || is_inf(x, 0) {
        return nan();
    }

    let x = abs(x);
    let mut sign = false;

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
        let z = ((x - y * PI4A) - y * PI4B) - y * PI4C;
        (j, z)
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
        z + z
            * zz
            * ((((((SIN_COEFFICIENTS[0] * zz) + SIN_COEFFICIENTS[1]) * zz + SIN_COEFFICIENTS[2])
                * zz
                + SIN_COEFFICIENTS[3])
                * zz
                + SIN_COEFFICIENTS[4])
                * zz
                + SIN_COEFFICIENTS[5])
    } else {
        1.0 - 0.5 * zz
            + zz * zz
                * ((((((COS_COEFFICIENTS[0] * zz) + COS_COEFFICIENTS[1]) * zz
                    + COS_COEFFICIENTS[2])
                    * zz
                    + COS_COEFFICIENTS[3])
                    * zz
                    + COS_COEFFICIENTS[4])
                    * zz
                    + COS_COEFFICIENTS[5])
    };
    if sign { -y } else { y }
}
