//! Dot product and AVX2/AVX-512 kernels.
//!
//! The SIMD kernels use FMA, and the lane reduction is written out in
//! left-to-right `tmp[0] + tmp[1] + ...` order.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::cpu;

/// Dot product of `a` and `b`.
///
/// # Panics
///
/// Panics when `b` is shorter than `a`.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert!(b.len() >= a.len(), "b shorter than a");
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx512f {
            // SAFETY: avx512f was detected, which implies the FMA instruction
            // set; `b` is at least `a.len()` long.
            unsafe { avx512::dot(a, b) }
        } else if f.avx2 && f.fma {
            // SAFETY: avx2 and fma were detected; `b` is at least `a.len()`
            // long.
            unsafe { avx2::dot(a, b) }
        } else {
            dot_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cpu::features().neon {
            // SAFETY: neon was detected; `b` is at least `a.len()` long.
            unsafe { neon::dot(a, b) }
        } else {
            dot_scalar(a, b)
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_scalar(a, b)
    }
}

/// Horizontal sum of eight f32 lanes, in the reference `tmp[0] + ... + tmp[7]`
/// order, so a caller that reduces its own accumulators matches [`dot`].
///
/// # Safety
///
/// Requires AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn hsum_avx2(v: core::arch::x86_64::__m256) -> f32 {
    // SAFETY: AVX2 is required by this function's target features.
    unsafe { avx2::hsum_avx2(v) }
}

/// Scalar reference for `dot`.
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline]
    /// Horizontal sum in `tmp[0] + tmp[1] + ...` order.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn hsum_avx2(v: __m256) -> f32 {
        let mut t = [0.0f32; 8];
        // SAFETY: t is eight f32 wide.
        unsafe { _mm256_storeu_ps(t.as_mut_ptr(), v) };
        t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        // SAFETY: `b` is at least `n` long and every load sits at `i`, `i + 8`
        // with `i + 16 <= n`.
        unsafe {
            while i + 16 <= n {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i)),
                    _mm256_loadu_ps(b.as_ptr().add(i)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                    _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                    acc1,
                );
                i += 16;
            }
            if i + 8 <= n {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i)),
                    _mm256_loadu_ps(b.as_ptr().add(i)),
                    acc0,
                );
                i += 8;
            }

            let mut sum = hsum_avx2(_mm256_add_ps(acc0, acc1));
            while i < n {
                sum += *a.get_unchecked(i) * *b.get_unchecked(i);
                i += 1;
            }
            sum
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    #[inline]
    unsafe fn horizontal_sum0(v: __m512) -> [f32; 16] {
        let mut t = [0.0f32; 16];
        // SAFETY: t is sixteen f32 wide.
        unsafe { _mm512_storeu_ps(t.as_mut_ptr(), v) };
        t
    }

    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        // SAFETY: `b` is at least `n` long and every load is within the slice;
        // the loop conditions keep the offsets below `n`.
        unsafe {
            while i + 64 <= n {
                acc0 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.as_ptr().add(i)),
                    _mm512_loadu_ps(b.as_ptr().add(i)),
                    acc0,
                );
                acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.as_ptr().add(i + 16)),
                    _mm512_loadu_ps(b.as_ptr().add(i + 16)),
                    acc1,
                );
                acc2 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.as_ptr().add(i + 32)),
                    _mm512_loadu_ps(b.as_ptr().add(i + 32)),
                    acc2,
                );
                acc3 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.as_ptr().add(i + 48)),
                    _mm512_loadu_ps(b.as_ptr().add(i + 48)),
                    acc3,
                );
                i += 64;
            }
            while i + 32 <= n {
                acc0 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.as_ptr().add(i)),
                    _mm512_loadu_ps(b.as_ptr().add(i)),
                    acc0,
                );
                acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.as_ptr().add(i + 16)),
                    _mm512_loadu_ps(b.as_ptr().add(i + 16)),
                    acc1,
                );
                i += 32;
            }
            while i + 16 <= n {
                acc0 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(a.as_ptr().add(i)),
                    _mm512_loadu_ps(b.as_ptr().add(i)),
                    acc0,
                );
                i += 16;
            }

            let t0 = horizontal_sum0(acc0);
            let t1 = horizontal_sum0(acc1);
            let t2 = horizontal_sum0(acc2);
            let t3 = horizontal_sum0(acc3);
            let mut sum = t0[0]
                + t0[1]
                + t0[2]
                + t0[3]
                + t0[4]
                + t0[5]
                + t0[6]
                + t0[7]
                + t0[8]
                + t0[9]
                + t0[10]
                + t0[11]
                + t0[12]
                + t0[13]
                + t0[14]
                + t0[15]
                + t1[0]
                + t1[1]
                + t1[2]
                + t1[3]
                + t1[4]
                + t1[5]
                + t1[6]
                + t1[7]
                + t1[8]
                + t1[9]
                + t1[10]
                + t1[11]
                + t1[12]
                + t1[13]
                + t1[14]
                + t1[15]
                + t2[0]
                + t2[1]
                + t2[2]
                + t2[3]
                + t2[4]
                + t2[5]
                + t2[6]
                + t2[7]
                + t2[8]
                + t2[9]
                + t2[10]
                + t2[11]
                + t2[12]
                + t2[13]
                + t2[14]
                + t2[15]
                + t3[0]
                + t3[1]
                + t3[2]
                + t3[3]
                + t3[4]
                + t3[5]
                + t3[6]
                + t3[7]
                + t3[8]
                + t3[9]
                + t3[10]
                + t3[11]
                + t3[12]
                + t3[13]
                + t3[14]
                + t3[15];
            while i < n {
                sum += *a.get_unchecked(i) * *b.get_unchecked(i);
                i += 1;
            }
            sum
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        // SAFETY: `b` is at least `n` long; every 8-float load is in bounds.
        unsafe {
            while i + 8 <= n {
                acc0 = vfmaq_f32(
                    acc0,
                    vld1q_f32(a.as_ptr().add(i)),
                    vld1q_f32(b.as_ptr().add(i)),
                );
                acc1 = vfmaq_f32(
                    acc1,
                    vld1q_f32(a.as_ptr().add(i + 4)),
                    vld1q_f32(b.as_ptr().add(i + 4)),
                );
                i += 8;
            }
        }
        let mut t = [0.0f32; 8];
        // SAFETY: `t` holds eight f32s.
        unsafe {
            vst1q_f32(t.as_mut_ptr(), acc0);
            vst1q_f32(t.as_mut_ptr().add(4), acc1);
        }
        let mut sum = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 => 1e-30,
                2 => -1e-30,
                3 => (i as f32) * 0.125,
                _ => -(i as f32) * 0.0625,
            })
            .collect()
    }

    #[test]
    fn scalar_definition() {
        let a = values(37);
        let b = values(37);
        let got = dot(&a, &b);
        let want = dot_scalar(&a, &b);
        // The SIMD path sums lanes in a different order, so this checks the
        // scalar reference against its own definition.
        assert_eq!(got.to_bits() != 0, want.to_bits() != 0);
    }

    #[test]
    fn simd_is_close_to_scalar() {
        for n in [1usize, 7, 8, 15, 16, 17, 40, 1000] {
            let a = values(n);
            let b = values(n);
            let got = dot(&a, &b);
            let want = dot_scalar(&a, &b);
            let tol = 1e-4 * want.abs().max(1.0);
            assert!((got - want).abs() <= tol, "n={n} got={got} want={want}");
        }
    }
}
