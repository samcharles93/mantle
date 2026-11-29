//! The fast exponential, scalar and AVX2, plus the vector activations that Go
//! builds on it.
//!
//! Scalar `fast_exp` is a port of `core.FastExp` (`cpu_fallback.go:143`): the
//! integer exponent uses round-half-away-from-zero via `k = int32(x*ln2Inv ±
//! 0.5)`, and the input is rejected outside ±88.
//!
//! `fast_exp_vec8` is a port of `fastExpVec` (`ops_avx2.go:108`) and is a
//! different function: the input is clamped to ±88, the exponent uses
//! round-half-to-even (`VROUNDPS`), and the polynomial is the same five-term
//! expansion. Both are reproduced because either can reach an output.

use crate::cpu;

/// Conversion matching amd64 `CVTTSS2SI`, which is what Go compiles
/// `int32(float32)` to: out-of-range and NaN inputs yield `INT32_MIN`.
#[inline]
fn go_i32(a: f32) -> i32 {
    if a.is_nan() || a >= 2_147_483_648.0 || a < -2_147_483_648.0 {
        i32::MIN
    } else {
        a as i32
    }
}

/// Port of `core.FastExp`.
pub fn fast_exp(x: f32) -> f32 {
    if x > 88.0 {
        return 3.4028235e38;
    }
    if x < -88.0 {
        return 0.0;
    }

    const LN2: f32 = f32::from_bits(0x3f317218);
    const LN2_INV: f32 = f32::from_bits(0x3fb8aa3b);

    let mut k = go_i32(x * LN2_INV + 0.5);
    if x < 0.0 {
        k = go_i32(x * LN2_INV - 0.5);
    }

    let r = x - (k as f32) * LN2;
    let r2 = r * r;
    let r3 = r2 * r;
    let r4 = r2 * r2;

    let poly = 1.0f32 + r + r2 * 0.5 + r3 * 0.16666667 + r4 * 0.041666667 + (r4 * r) * 0.008333333;
    let exp = ((k + 127) as u32) << 23;
    poly * f32::from_bits(exp)
}

/// One lane of the vector fast exponential, written as scalar ops so it can be
/// compared bit-for-bit with the AVX2 kernel.
pub fn fast_exp_lane(x: f32) -> f32 {
    const LN2: f32 = f32::from_bits(0x3f317218);
    const LN2_INV: f32 = f32::from_bits(0x3fb8aa3b);
    const HALF: f32 = 0.5;
    const C3: f32 = f32::from_bits(0x3e2aaaab);
    const C4: f32 = f32::from_bits(0x3d2aaaab);
    const C5: f32 = f32::from_bits(0x3c088888);

    // MAXPS(x, -88) then MINPS(..., 88): a NaN lane becomes -88 then 88,
    // because SSE returns the second operand when either input is NaN.
    let x = if x > -88.0 { x } else { -88.0 };
    let x = if x < 88.0 { x } else { 88.0 };

    let k = go_i32((x * LN2_INV).round_ties_even());
    let kf = k as f32;
    let r = x - kf * LN2;
    let r2 = r * r;
    let r3 = r2 * r;
    let r4 = r2 * r2;
    let r5 = r4 * r;

    let poly = 1.0f32 + r + r2 * HALF + r3 * C3 + r4 * C4 + r5 * C5;
    let exp = ((k + 127) as u32) << 23;
    poly * f32::from_bits(exp)
}

/// One vector fast exponential. Dispatch mirrors Go: the vector kernel is used
/// when AVX2 is present, otherwise the lane-equivalent scalar.
pub fn fast_exp_vec8(x: [f32; 8]) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            let mut out = [0.0f32; 8];
            // SAFETY: AVX2 was detected. Both arrays are eight f32 wide.
            unsafe { avx2::fast_exp_lanes(&x, &mut out) };
            return out;
        }
    }
    x.map(fast_exp_lane)
}

/// Fill `dst` with the vector fast exponential: whole 8-lane chunks use the
/// AVX2 kernel, the tail uses the lane-equivalent scalar.
pub fn fast_exp_vec(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "fast_exp_vec length mismatch");
    let n = src.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: AVX2 was detected and both slices are `n` long.
            i = unsafe { avx2::fast_exp_chunks(dst, src) };
        }
    }
    while i < n {
        dst[i] = fast_exp_lane(src[i]);
        i += 1;
    }
}

/// `dst[i] = sigmoid(src[i])` over whole 8-lane chunks, scalar tail. This is the
/// split the attention gate applies (`attn.go:464`): `fastSigmoidVec` for
/// chunks, `Sigmoid` for the rest.
pub fn sigmoid_vec(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "sigmoid_vec length mismatch");
    let n = src.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: AVX2 was detected and both slices are `n` long.
            i = unsafe { avx2::sigmoid_chunks(dst, src) };
        }
    }
    while i < n {
        dst[i] = crate::activations::sigmoid(src[i]);
        i += 1;
    }
}

/// `dst[i] = silu(src[i])` over whole 8-lane chunks, scalar tail. This is exactly
/// the split `FFN` uses (`ffn.go:80`): `fastSiluVec` for chunks, `Silu` for the
/// rest.
pub fn silu_vec(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "silu_vec length mismatch");
    let n = src.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: AVX2 was detected and both slices are `n` long.
            i = unsafe { avx2::silu_chunks(dst, src) };
        }
    }
    while i < n {
        dst[i] = crate::activations::silu(src[i]);
        i += 1;
    }
}

/// `dst[i] = gelu(src[i])` over whole 8-lane chunks, scalar tail. This is the
/// split `FFN` uses (`ffn.go:68`).
pub fn gelu_vec(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "gelu_vec length mismatch");
    let n = src.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: AVX2 was detected and both slices are `n` long.
            i = unsafe { avx2::gelu_chunks(dst, src) };
        }
    }
    while i < n {
        dst[i] = crate::activations::gelu(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    /// Port of `fastExpVec` (`ops_avx2.go:108`). No FMA is used: Go's version is
    /// a chain of `Mul`/`Add` operations.
    #[inline(always)]
    unsafe fn fast_exp8(x: __m256) -> __m256 {
        // SAFETY: pure register work; the caller holds an AVX2 context.
        unsafe {
            let ln2 = _mm256_set1_ps(f32::from_bits(0x3f317218));
            let ln2_inv = _mm256_set1_ps(f32::from_bits(0x3fb8aa3b));
            let max_val = _mm256_set1_ps(88.0);
            let min_val = _mm256_set1_ps(-88.0);
            let one = _mm256_set1_ps(1.0);
            let c2 = _mm256_set1_ps(0.5);
            let c3 = _mm256_set1_ps(f32::from_bits(0x3e2aaaab));
            let c4 = _mm256_set1_ps(f32::from_bits(0x3d2aaaab));
            let c5 = _mm256_set1_ps(f32::from_bits(0x3c088888));

            let x = _mm256_min_ps(_mm256_max_ps(x, min_val), max_val);
            let k = _mm256_cvttps_epi32(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT }>(
                _mm256_mul_ps(x, ln2_inv),
            ));

            let kf = _mm256_cvtepi32_ps(k);
            let r = _mm256_sub_ps(x, _mm256_mul_ps(kf, ln2));
            let r2 = _mm256_mul_ps(r, r);
            let r3 = _mm256_mul_ps(r2, r);
            let r4 = _mm256_mul_ps(r2, r2);
            let r5 = _mm256_mul_ps(r4, r);

            let mut poly = _mm256_add_ps(one, r);
            poly = _mm256_add_ps(poly, _mm256_mul_ps(r2, c2));
            poly = _mm256_add_ps(poly, _mm256_mul_ps(r3, c3));
            poly = _mm256_add_ps(poly, _mm256_mul_ps(r4, c4));
            poly = _mm256_add_ps(poly, _mm256_mul_ps(r5, c5));

            let bias = _mm256_set1_epi32(127);
            let exp = _mm256_slli_epi32(_mm256_add_epi32(k, bias), 23);
            _mm256_mul_ps(poly, _mm256_castsi256_ps(exp))
        }
    }

    #[inline(always)]
    unsafe fn sigmoid8(x: __m256) -> __m256 {
        // SAFETY: pure register work; the caller holds an AVX2 context.
        unsafe {
            let one = _mm256_set1_ps(1.0);
            let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
            _mm256_div_ps(one, _mm256_add_ps(one, fast_exp8(neg_x)))
        }
    }

    #[inline(always)]
    unsafe fn silu8(x: __m256) -> __m256 {
        // SAFETY: pure register work; the caller holds an AVX2 context.
        unsafe { _mm256_mul_ps(x, sigmoid8(x)) }
    }

    #[inline(always)]
    unsafe fn gelu8(x: __m256) -> __m256 {
        // SAFETY: pure register work; the caller holds an AVX2 context.
        unsafe {
            let sqrt2_over_pi = _mm256_set1_ps(f32::from_bits(0x3f4c422a));
            let coeff = _mm256_set1_ps(f32::from_bits(0x3d372713));
            let half = _mm256_set1_ps(0.5);
            let one = _mm256_set1_ps(1.0);
            let two = _mm256_set1_ps(2.0);

            let x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
            let inner = _mm256_mul_ps(sqrt2_over_pi, _mm256_add_ps(x, _mm256_mul_ps(coeff, x3)));
            let tanh_approx =
                _mm256_sub_ps(_mm256_mul_ps(sigmoid8(_mm256_mul_ps(inner, two)), two), one);
            _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, tanh_approx))
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn fast_exp_lanes(src: &[f32; 8], dst: &mut [f32; 8]) {
        // SAFETY: both arrays are eight contiguous f32, so the 256-bit loads
        // and stores stay in bounds.
        unsafe {
            let x = _mm256_loadu_ps(src.as_ptr());
            _mm256_storeu_ps(dst.as_mut_ptr(), fast_exp8(x));
        }
    }

    /// Processes whole eight-lane chunks and returns the consumed length.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn fast_exp_chunks(dst: &mut [f32], src: &[f32]) -> usize {
        let n = src.len();
        let mut i = 0usize;
        // SAFETY: `i + 8 <= n` on entry to each iteration and `dst` is at least
        // as long as `src` (checked by the caller), so both accesses are inside.
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), fast_exp8(x));
                i += 8;
            }
        }
        i
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn sigmoid_chunks(dst: &mut [f32], src: &[f32]) -> usize {
        let n = src.len();
        let mut i = 0usize;
        // SAFETY: `i + 8 <= n` on every iteration and `dst` is at least `n`
        // long, checked by the caller.
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), sigmoid8(x));
                i += 8;
            }
        }
        i
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn silu_chunks(dst: &mut [f32], src: &[f32]) -> usize {
        let n = src.len();
        let mut i = 0usize;
        // SAFETY: `i + 8 <= n` on every iteration and `dst` is at least `n`
        // long, checked by the caller.
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), silu8(x));
                i += 8;
            }
        }
        i
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gelu_chunks(dst: &mut [f32], src: &[f32]) -> usize {
        let n = src.len();
        let mut i = 0usize;
        // SAFETY: `i + 8 <= n` on every iteration and `dst` is at least `n`
        // long, checked by the caller.
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), gelu8(x));
                i += 8;
            }
        }
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_fast_exp_boundaries() {
        assert_eq!(fast_exp(100.0), 3.4028235e38);
        assert_eq!(fast_exp(f32::INFINITY), 3.4028235e38);
        assert_eq!(fast_exp(-100.0), 0.0);
        assert_eq!(fast_exp(f32::NEG_INFINITY), 0.0);
        assert_eq!(fast_exp(0.0), 1.0);
    }

    #[test]
    fn vector_fast_exp_matches_lane_reference() {
        let mut x = [0.0f32; 8];
        let values = [0.0, -0.0, 1e-45, -1e-45, 0.5, -0.5, 88.0, -88.0];
        x.copy_from_slice(&values);
        let got = fast_exp_vec8(x);
        for (g, v) in got.iter().zip(values) {
            assert_eq!(g.to_bits(), fast_exp_lane(v).to_bits(), "lane {v}");
        }
    }

    #[test]
    fn vector_fast_exp_clamps_like_go() {
        let x = [-100.0, -89.0, -88.0, -87.0, 87.0, 88.0, 89.0, 100.0];
        let got = fast_exp_vec8(x);
        for (g, v) in got.iter().zip(x) {
            assert_eq!(g.to_bits(), fast_exp_lane(v).to_bits(), "lane {v}");
        }
    }

    #[test]
    fn sigmoid_vec_tail_uses_scalar() {
        let src = [
            0.25f32, -0.25, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.125, -0.125, 3.0,
        ];
        let mut dst = [0.0f32; 11];
        sigmoid_vec(&mut dst, &src);
        for i in 0..8 {
            let want = 1.0 / (1.0 + fast_exp_lane(-src[i]));
            assert_eq!(dst[i].to_bits(), want.to_bits(), "vector lane {i}");
        }
        for i in 8..11 {
            assert_eq!(
                dst[i].to_bits(),
                crate::activations::sigmoid(src[i]).to_bits(),
                "tail {i}"
            );
        }
    }

    #[test]
    fn silu_vec_tail_uses_scalar() {
        let src = [
            0.25f32, -0.25, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.125, -0.125, 3.0,
        ];
        let mut dst = [0.0f32; 11];
        silu_vec(&mut dst, &src);
        for i in 0..8 {
            let want = src[i] * (1.0 / (1.0 + fast_exp_lane(-src[i])));
            assert_eq!(dst[i].to_bits(), want.to_bits(), "vector lane {i}");
        }
        for i in 8..11 {
            assert_eq!(
                dst[i].to_bits(),
                crate::activations::silu(src[i]).to_bits(),
                "tail {i}"
            );
        }
    }
}
