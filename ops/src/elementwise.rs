//! Elementwise add and scaled add.
//!
//! `add_scaled` delegates to `add` at scale 1; otherwise the multiplication
//! happens before the add.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::cpu;

/// `dst[i] += src[i]`.
///
/// # Panics
///
/// Panics when `src` is shorter than `dst`.
pub fn add(dst: &mut [f32], src: &[f32]) {
    assert!(src.len() >= dst.len(), "src shorter than dst");
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx512f {
            // SAFETY: avx512f was detected; `src` is at least `n` long.
            unsafe { avx512::add(dst, src) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 was detected; `src` is at least `n` long.
            unsafe { avx2::add(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cpu::features().neon {
            // SAFETY: neon was detected; `src` is at least `dst.len()` long.
            unsafe { neon::add(dst, src) };
            return;
        }
    }
    add_scalar(dst, src);
}

/// Scalar reference for `add`.
pub fn add_scalar(dst: &mut [f32], src: &[f32]) {
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

/// `dst[i] += src[i] * scale`. At `scale == 1` this is exactly `add`.
///
/// # Panics
///
/// Panics when `scale != 1` and `dst` is shorter than `src`.
pub fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    if scale == 1.0 {
        add(dst, src);
        return;
    }
    assert!(dst.len() >= src.len(), "dst shorter than src");
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx512f {
            // SAFETY: avx512f was detected; `dst` is at least `src.len()` long.
            unsafe { avx512::add_scaled(dst, src, scale) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 was detected; `dst` is at least `src.len()` long.
            unsafe { avx2::add_scaled(dst, src, scale) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cpu::features().neon {
            // SAFETY: neon was detected; `dst` is at least `src.len()` long.
            unsafe { neon::add_scaled(dst, src, scale) };
            return;
        }
    }
    add_scaled_scalar(dst, src, scale);
}

/// Scalar reference for [`add_scaled`].
pub fn add_scaled_scalar(dst: &mut [f32], src: &[f32], scale: f32) {
    for i in 0..src.len() {
        dst[i] += src[i] * scale;
    }
}

/// Computes `dst[i] = (1 - tanh(forget[i])) * hidden[i] + tanh(gain[i]) * message[i]`.
pub fn tanh_gated_blend(
    dst: &mut [f32],
    hidden: &[f32],
    message: &[f32],
    forget: &[f32],
    gain: &[f32],
) {
    let n = dst.len();
    assert!(hidden.len() >= n, "hidden shorter than dst");
    assert!(message.len() >= n, "message shorter than dst");
    assert!(forget.len() >= n, "forget shorter than dst");
    assert!(gain.len() >= n, "gain shorter than dst");
    for i in 0..n {
        dst[i] = (1.0 - forget[i].tanh()) * hidden[i] + gain[i].tanh() * message[i];
    }
}

/// Computes `dst[i] = a[i] + b[i]` over `dst.len()`.
pub fn add_into(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len();
    assert!(a.len() >= n, "a shorter than dst");
    assert!(b.len() >= n, "b shorter than dst");
    for i in 0..n {
        dst[i] = a[i] + b[i];
    }
}

/// Scales `dst[i] *= exact_sigmoid(gate[i])` over `dst.len()`.
pub fn mul_exact_sigmoid(dst: &mut [f32], gate: &[f32]) {
    let n = dst.len();
    assert!(gate.len() >= n, "gate shorter than dst");
    for (value, &g) in dst.iter_mut().zip(gate.iter()) {
        *value *= crate::activations::exact_sigmoid(g);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add(dst: &mut [f32], src: &[f32]) {
        let n = dst.len();
        let mut i = 0usize;
        // SAFETY: the entry point checked `src.len() >= dst.len()`; every load
        // and store below is at `i` or `i + 8` with `i + 8 <= n`.
        unsafe {
            while i + 8 <= n {
                let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
                let vs = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(vd, vs));
                i += 8;
            }
            while i < n {
                *dst.get_unchecked_mut(i) += *src.get_unchecked(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
        let n = src.len();
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        // SAFETY: `dst.len() >= src.len()` was checked by the entry point; every
        // access below is at `i` or `i + 8` with `i + 8 <= n`. The multiply
        // stays separate from the add, so each element rounds exactly as the
        // scalar loop does.
        unsafe {
            while i + 8 <= n {
                let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
                let vv = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(
                    dst.as_mut_ptr().add(i),
                    _mm256_add_ps(vd, _mm256_mul_ps(vv, vs)),
                );
                i += 8;
            }
            while i < n {
                *dst.get_unchecked_mut(i) += *src.get_unchecked(i) * scale;
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn add(dst: &mut [f32], src: &[f32]) {
        let n = dst.len();
        let mut i = 0usize;
        // SAFETY: the entry point checked `src.len() >= dst.len()`; every load
        // and store below is at `i` or `i + 16` with `i + 16 <= n`.
        unsafe {
            while i + 16 <= n {
                let vd = _mm512_loadu_ps(dst.as_ptr().add(i));
                let vs = _mm512_loadu_ps(src.as_ptr().add(i));
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_add_ps(vd, vs));
                i += 16;
            }
            while i < n {
                *dst.get_unchecked_mut(i) += *src.get_unchecked(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
        let n = src.len();
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        // SAFETY: `dst.len() >= src.len()` was checked by the entry point; every
        // access below is at `i` or `i + 16` with `i + 16 <= n`.
        unsafe {
            while i + 16 <= n {
                let vd = _mm512_loadu_ps(dst.as_ptr().add(i));
                let vv = _mm512_loadu_ps(src.as_ptr().add(i));
                _mm512_storeu_ps(
                    dst.as_mut_ptr().add(i),
                    _mm512_add_ps(vd, _mm512_mul_ps(vv, vs)),
                );
                i += 16;
            }
            while i < n {
                *dst.get_unchecked_mut(i) += *src.get_unchecked(i) * scale;
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn add(dst: &mut [f32], src: &[f32]) {
        let n = dst.len();
        let mut i = 0usize;
        // SAFETY: `src` is at least `n` long; every 4-float load/store is in bounds.
        unsafe {
            while i + 4 <= n {
                let d = vld1q_f32(dst.as_ptr().add(i));
                let s = vld1q_f32(src.as_ptr().add(i));
                vst1q_f32(dst.as_mut_ptr().add(i), vaddq_f32(d, s));
                i += 4;
            }
        }
        while i < n {
            dst[i] += src[i];
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
        let n = src.len();
        let vs = vdupq_n_f32(scale);
        let mut i = 0usize;
        // SAFETY: `dst` is at least `n` long; every 4-float load/store is in bounds.
        unsafe {
            while i + 4 <= n {
                let d = vld1q_f32(dst.as_ptr().add(i));
                let s = vld1q_f32(src.as_ptr().add(i));
                // The multiply stays separate from the add, so each element
                // rounds exactly as the scalar loop does (a fused form does
                // not, and would drift from the x86_64 paths).
                vst1q_f32(dst.as_mut_ptr().add(i), vaddq_f32(d, vmulq_f32(s, vs)));
                i += 4;
            }
        }
        while i < n {
            dst[i] += src[i] * scale;
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| match i % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1),
                3 => 1e30,
                4 => -1e30,
                5 => (i as f32) * 0.25,
                _ => -(i as f32) * 0.125,
            })
            .collect()
    }

    #[test]
    fn dispatch_matches_scalar_add() {
        for n in [1usize, 7, 8, 9, 16, 17, 40, 1000] {
            let src = values(n);
            let base = values(n);
            let mut got = base.clone();
            add(&mut got, &src);
            let mut want = base;
            add_scalar(&mut want, &src);
            for i in 0..n {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "n={n} i={i}");
            }
        }
    }

    #[test]
    fn add_scaled_matches_definition() {
        let src = values(41);
        let base = values(41);
        for scale in [0.5f32, -1.5, 2.0] {
            let mut got = base.clone();
            add_scaled(&mut got, &src, scale);
            for i in 0..src.len() {
                let want = base[i] + src[i] * scale;
                assert_eq!(got[i].to_bits(), want.to_bits(), "i={i}");
            }
        }
        // The vectorised path has to agree with the scalar one element by
        // element, including past the end of the last whole vector.
        for n in [1usize, 7, 8, 9, 16, 17, 40, 1000] {
            let src = values(n);
            let base = values(n);
            for scale in [0.5f32, -1.5] {
                let mut got = base.clone();
                add_scaled(&mut got, &src, scale);
                let mut want = base.clone();
                add_scaled_scalar(&mut want, &src, scale);
                for i in 0..n {
                    assert_eq!(got[i].to_bits(), want[i].to_bits(), "n={n} i={i}");
                }
            }
        }
    }

    #[test]
    fn add_scaled_one_is_add() {
        let src = values(41);
        let mut got = values(41);
        let mut want = values(41);
        add_scaled(&mut got, &src, 1.0);
        add(&mut want, &src);
        for i in 0..src.len() {
            assert_eq!(got[i].to_bits(), want[i].to_bits());
        }
    }
}
