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

/// `a << n` with Go's semantics for a count of 64 or more: zero, not a panic
/// and not a masked wrap. `trig_reduce` shifts by exactly 64 whenever a
/// `mPi4` digit window lands on a word boundary, and by 65 when the product
/// has no set bit.
fn shl64(a: u64, n: u32) -> u64 {
    if n >= 64 { 0 } else { a << n }
}

/// `a >> n`, same Go semantics as [`shl64`].
fn shr64(a: u64, n: u32) -> u64 {
    if n >= 64 { 0 } else { a >> n }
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
    let anti = 64 - bitshift;
    let z0 = shl64(MPI4[digit], bitshift) | shr64(MPI4[digit + 1], anti);
    let z1 = shl64(MPI4[digit + 1], bitshift) | shr64(MPI4[digit + 2], anti);
    let z2 = shl64(MPI4[digit + 2], bitshift) | shr64(MPI4[digit + 3], anti);

    let (z2hi, _) = mul64(z2, ix);
    let (z1hi, z1lo) = mul64(z1, ix);
    let z0lo = z0.wrapping_mul(ix);
    let (lo, c) = add64(z1lo, z2hi, 0);
    let (mut hi, _) = add64(z0lo, z1hi, c);

    let mut j = hi >> 61;
    hi = (hi << 3) | (lo >> 61);
    let lz = hi.leading_zeros();
    let shift = lz + 1;
    let e = (BIAS as u64).wrapping_sub(u64::from(shift));
    hi = shr64(
        shl64(hi, shift) | shr64(lo, 64u32.wrapping_sub(shift)),
        64 - EXPONENT_SHIFT,
    );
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

/// Port of Go's `math.Sincos`.
pub fn sincos(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (x, 1.0);
    }
    if x.is_nan() || x.is_infinite() {
        return (nan(), nan());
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
    let mut cos = 1.0 - 0.5 * zz
        + zz * zz
            * ((((((COS_COEFFICIENTS[0] * zz) + COS_COEFFICIENTS[1]) * zz + COS_COEFFICIENTS[2])
                * zz
                + COS_COEFFICIENTS[3])
                * zz
                + COS_COEFFICIENTS[4])
                * zz
                + COS_COEFFICIENTS[5]);
    let mut sin = z + z
        * zz
        * ((((((SIN_COEFFICIENTS[0] * zz) + SIN_COEFFICIENTS[1]) * zz + SIN_COEFFICIENTS[2])
            * zz
            + SIN_COEFFICIENTS[3])
            * zz
            + SIN_COEFFICIENTS[4])
            * zz
            + SIN_COEFFICIENTS[5]);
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

// erf constants, from Go's math/erf.go.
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

/// Port of Go's `math.Erf` (`erf.go`), the Cephes rational approximations.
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

// log1p constants, from Go's math/log1p.go.
const SQRT2M1: f64 = f64::from_bits(0x3fda827999fcef32);
const SQRT2HALFM1: f64 = f64::from_bits(0xbfd2bec333018867);
const LOG1P_SMALL: f64 = 1.0 / (1u64 << 29) as f64;
const LOG1P_TINY: f64 = 1.0 / (1u64 << 54) as f64;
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

/// Port of Go's `math.Log1p`.
pub fn log1p(x: f64) -> f64 {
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
        if absx < LOG1P_SMALL {
            if absx < LOG1P_TINY {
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
            let (s, c) = sincos(x);
            assert_eq!(s.to_bits(), sin(x).to_bits(), "sin {x}");
            assert_eq!(c.to_bits(), cos(x).to_bits(), "cos {x}");
        }
    }

    #[test]
    fn sin_cos_reduce_past_the_word_boundary() {
        // `exp + 61` is a multiple of 64 for inputs in [2^55, 2^56): the mPi4
        // digit window starts on a word boundary and the reduction shifts by
        // zero and by exactly 64. Expectations are the correctly rounded
        // doubles, from `mpmath` at 50 digits.
        let x = 2f64.powi(55);
        for (x, want_sin, want_cos) in [
            (x, -0.792078440790828f64, -0.6104193178745008f64),
            (x * 1.5, -0.1981661826621556, 0.980168436570526),
            (x * 1.25, 0.9368235985056117, -0.34980215162716843),
            // A control one exponent below the boundary, where the window is
            // not word aligned.
            (1e17, -0.4645301048353727, -0.8855573282976307),
        ] {
            let got_sin = sin(x);
            let got_cos = cos(x);
            assert!(
                (got_sin - want_sin).abs() <= 1e-15,
                "sin({x:e}) = {got_sin}, want {want_sin}"
            );
            assert!(
                (got_cos - want_cos).abs() <= 1e-15,
                "cos({x:e}) = {got_cos}, want {want_cos}"
            );
            let (s, c) = sincos(x);
            assert_eq!(s.to_bits(), got_sin.to_bits(), "sincos sin {x:e}");
            assert_eq!(c.to_bits(), got_cos.to_bits(), "sincos cos {x:e}");
        }
    }

    #[test]
    fn sin_cos_are_total_over_the_reduced_range() {
        // Every finite input the kernel reduction accepts yields a value in
        // [-1, 1], including the exponents whose digit window is word aligned.
        for e in 29..=1023u64 {
            let x = f64::from_bits(((e + 1023) << EXPONENT_SHIFT) | 0x1234_5678_9abc_u64);
            let s = sin(x);
            let c = cos(x);
            assert!(s.is_finite() && s.abs() <= 1.0, "sin({x:e}) = {s}");
            assert!(c.is_finite() && c.abs() <= 1.0, "cos({x:e}) = {c}");
        }
    }

    #[test]
    fn erf_known_values() {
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

    #[test]
    fn log1p_known_values() {
        assert_eq!(log1p(0.0), 0.0);
        assert_eq!(log1p(f64::INFINITY), f64::INFINITY);
        assert!(log1p(-2.0).is_nan());
        let v = log1p(1.0);
        assert!((v - core::f64::consts::LN_2).abs() < 1e-15);
    }
}
