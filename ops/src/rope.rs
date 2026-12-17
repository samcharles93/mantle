//! Rotary position embeddings and AVX2/AVX-512/NEON kernels.
//!
//! The layout is per head: the first `half = len(inv_freq)` elements of a head
//! are rotated against the following `half`. When `2*half < head_dim` the tail
//! is left untouched, which is the zero-tail RoPE used by the decoders.
//!
//! `cos`/`sin` are `std` f64, narrowed to `f32` the same way as the load-time
//! tables in `mantle_model::rope`, so a precomputed row and a row built here
//! carry the same bits. The AVX2 and NEON paths fuse `x0*s + x1*c`; the scalar
//! path does not.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::cpu;

/// Apply RoPE in place using precomputed `cos` and `sin` vectors of length `half`.
///
/// Reuses the same AVX-512 / AVX2+FMA / NEON kernels as [`apply_rope`], letting
/// callers that apply an identical rotation across many rows (such as constant-delta
/// KV cache excision) compute trig once per layer instead of once per row.
///
/// # Panics
///
/// Panics when `head_dim` is odd, `cosv.len() != sinv.len()`, `2 * cosv.len() > head_dim`,
/// or `x` is shorter than `n_head * head_dim`.
pub fn apply_rope_sincos(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    cosv: &[f32],
    sinv: &[f32],
) {
    assert!(head_dim.is_multiple_of(2), "headDim must be even for RoPE");
    assert_eq!(cosv.len(), sinv.len(), "cosv and sinv length mismatch");
    let half = cosv.len();
    if half == 0 {
        return;
    }
    assert!(half * 2 <= head_dim, "RoPE rotary dim exceeds headDim");
    assert!(
        x.len() >= n_head * head_dim,
        "x shorter than n_head * head_dim"
    );

    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx512f && half >= 16 {
            // SAFETY: avx512f was detected and `x`, `cosv`, `sinv` cover every head.
            unsafe { avx512::apply_rope_sincos(x, n_head, head_dim, cosv, sinv) };
            return;
        }
        if f.avx2 && f.fma && half >= 8 {
            // SAFETY: avx2 and fma were detected and `x`, `cosv`, `sinv` cover every head.
            unsafe { avx2::apply_rope_sincos(x, n_head, head_dim, cosv, sinv) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let f = cpu::features();
        if f.neon && half >= 4 {
            // SAFETY: neon was detected and `x`, `cosv`, `sinv` cover every head.
            unsafe { neon::apply_rope_sincos(x, n_head, head_dim, cosv, sinv) };
            return;
        }
    }
    apply_rope_sincos_scalar(x, n_head, head_dim, cosv, sinv);
}

fn apply_rope_sincos_scalar(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    cosv: &[f32],
    sinv: &[f32],
) {
    let half = cosv.len();
    for h in 0..n_head {
        let base = h * head_dim;
        for i in 0..half {
            let c = cosv[i];
            let s = sinv[i];
            let i0 = base + i;
            let i1 = base + i + half;
            let x0 = x[i0];
            let x1 = x[i1];
            x[i0] = x0 * c - x1 * s;
            x[i1] = x0 * s + x1 * c;
        }
    }
}

/// Apply RoPE in place.
///
/// # Panics
///
/// Panics when `head_dim` is odd, when the rotary half exceeds `head_dim`, or
/// when `x` is shorter than `n_head * head_dim`.
pub fn apply_rope(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f64],
    attention_factor: f32,
) {
    assert!(head_dim.is_multiple_of(2), "headDim must be even for RoPE");
    let half = inv_freq.len();
    if half == 0 {
        return;
    }
    assert!(half * 2 <= head_dim, "RoPE rotary dim exceeds headDim");
    assert!(
        x.len() >= n_head * head_dim,
        "x shorter than n_head * head_dim"
    );

    let attention_factor = if attention_factor == 0.0 {
        1.0
    } else {
        attention_factor
    };

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let (cosv, sinv) = precompute(inv_freq, pos, attention_factor);
        apply_rope_sincos(x, n_head, head_dim, &cosv, &sinv);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    apply_rope_scalar(x, n_head, head_dim, pos, inv_freq, attention_factor);
}

/// Scalar reference for `apply_rope`.
pub fn apply_rope_scalar(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f64],
    attention_factor: f32,
) {
    let half = inv_freq.len();
    let pos64 = pos as f64;
    for h in 0..n_head {
        let base = h * head_dim;
        for (i, &freq) in inv_freq.iter().enumerate() {
            let angle = pos64 * freq;
            let (s, c) = angle.sin_cos();
            let c = (c as f32) * attention_factor;
            let s = (s as f32) * attention_factor;
            let i0 = base + i;
            let i1 = base + i + half;
            let x0 = x[i0];
            let x1 = x[i1];
            x[i0] = x0 * c - x1 * s;
            x[i1] = x0 * s + x1 * c;
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn precompute(inv_freq: &[f64], pos: usize, attention_factor: f32) -> (Vec<f32>, Vec<f32>) {
    let pos64 = pos as f64;
    let mut cosv = vec![0.0f32; inv_freq.len()];
    let mut sinv = vec![0.0f32; inv_freq.len()];
    if attention_factor == 1.0 {
        for i in 0..inv_freq.len() {
            let (sn, cs) = (pos64 * inv_freq[i]).sin_cos();
            cosv[i] = cs as f32;
            sinv[i] = sn as f32;
        }
    } else {
        for i in 0..inv_freq.len() {
            let (sn, cs) = (pos64 * inv_freq[i]).sin_cos();
            cosv[i] = (cs as f32) * attention_factor;
            sinv[i] = (sn as f32) * attention_factor;
        }
    }
    (cosv, sinv)
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn apply_rope_sincos(
        x: &mut [f32],
        n_head: usize,
        head_dim: usize,
        cosv: &[f32],
        sinv: &[f32],
    ) {
        let half = cosv.len();
        for h in 0..n_head {
            let base = h * head_dim;
            let (lo_all, hi_all) = x.split_at_mut(base + half);
            let lo = &mut lo_all[base..base + half];
            let hi = &mut hi_all[..half];

            let mut i = 0usize;
            // SAFETY: `lo`, `hi`, `cosv` and `sinv` are all at least `half`
            // long, and every load/store is at `i` with `i + 8 <= half`.
            unsafe {
                while i + 8 <= half {
                    let x0 = _mm256_loadu_ps(lo.as_ptr().add(i));
                    let x1 = _mm256_loadu_ps(hi.as_ptr().add(i));
                    let c = _mm256_loadu_ps(cosv.as_ptr().add(i));
                    let s = _mm256_loadu_ps(sinv.as_ptr().add(i));

                    let y0 = _mm256_sub_ps(_mm256_mul_ps(x0, c), _mm256_mul_ps(x1, s));
                    let y1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));

                    _mm256_storeu_ps(lo.as_mut_ptr().add(i), y0);
                    _mm256_storeu_ps(hi.as_mut_ptr().add(i), y1);
                    i += 8;
                }
                while i < half {
                    let x0 = *lo.get_unchecked(i);
                    let x1 = *hi.get_unchecked(i);
                    let c = *cosv.get_unchecked(i);
                    let s = *sinv.get_unchecked(i);
                    *lo.get_unchecked_mut(i) = x0 * c - x1 * s;
                    *hi.get_unchecked_mut(i) = x0 * s + x1 * c;
                    i += 1;
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn apply_rope_sincos(
        x: &mut [f32],
        n_head: usize,
        head_dim: usize,
        cosv: &[f32],
        sinv: &[f32],
    ) {
        let half = cosv.len();
        for h in 0..n_head {
            let base = h * head_dim;
            let (lo_all, hi_all) = x.split_at_mut(base + half);
            let lo = &mut lo_all[base..base + half];
            let hi = &mut hi_all[..half];

            let mut i = 0usize;
            // SAFETY: `lo`, `hi`, `cosv` and `sinv` are all at least `half`
            // long, and every load/store is at `i` with `i + 4 <= half`.
            unsafe {
                while i + 4 <= half {
                    let x0 = vld1q_f32(lo.as_ptr().add(i));
                    let x1 = vld1q_f32(hi.as_ptr().add(i));
                    let c = vld1q_f32(cosv.as_ptr().add(i));
                    let s = vld1q_f32(sinv.as_ptr().add(i));

                    let y0 = vsubq_f32(vmulq_f32(x0, c), vmulq_f32(x1, s));
                    let y1 = vfmaq_f32(vmulq_f32(x1, c), x0, s);

                    vst1q_f32(lo.as_mut_ptr().add(i), y0);
                    vst1q_f32(hi.as_mut_ptr().add(i), y1);
                    i += 4;
                }
                while i < half {
                    let x0 = *lo.get_unchecked(i);
                    let x1 = *hi.get_unchecked(i);
                    let c = *cosv.get_unchecked(i);
                    let s = *sinv.get_unchecked(i);
                    *lo.get_unchecked_mut(i) = x0 * c - x1 * s;
                    *hi.get_unchecked_mut(i) = x0 * s + x1 * c;
                    i += 1;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn apply_rope_sincos(
        x: &mut [f32],
        n_head: usize,
        head_dim: usize,
        cosv: &[f32],
        sinv: &[f32],
    ) {
        let half = cosv.len();
        for h in 0..n_head {
            let base = h * head_dim;
            let (lo_all, hi_all) = x.split_at_mut(base + half);
            let lo = &mut lo_all[base..base + half];
            let hi = &mut hi_all[..half];

            let mut i = 0usize;
            // SAFETY: `lo`, `hi`, `cosv` and `sinv` are all at least `half`
            // long, and every load/store is at `i` with `i + 16 <= half`.
            unsafe {
                while i + 16 <= half {
                    let x0 = _mm512_loadu_ps(lo.as_ptr().add(i));
                    let x1 = _mm512_loadu_ps(hi.as_ptr().add(i));
                    let c = _mm512_loadu_ps(cosv.as_ptr().add(i));
                    let s = _mm512_loadu_ps(sinv.as_ptr().add(i));

                    let y0 = _mm512_sub_ps(_mm512_mul_ps(x0, c), _mm512_mul_ps(x1, s));
                    let y1 = _mm512_fmadd_ps(x0, s, _mm512_mul_ps(x1, c));

                    _mm512_storeu_ps(lo.as_mut_ptr().add(i), y0);
                    _mm512_storeu_ps(hi.as_mut_ptr().add(i), y1);
                    i += 16;
                }
                while i < half {
                    let x0 = *lo.get_unchecked(i);
                    let x1 = *hi.get_unchecked(i);
                    let c = *cosv.get_unchecked(i);
                    let s = *sinv.get_unchecked(i);
                    *lo.get_unchecked_mut(i) = x0 * c - x1 * s;
                    *hi.get_unchecked_mut(i) = x0 * s + x1 * c;
                    i += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inv_freq(head_dim: usize, half: usize) -> Vec<f64> {
        (0..half)
            .map(|i| 1.0 / 10000f64.powf(2.0 * i as f64 / head_dim as f64))
            .collect()
    }

    fn values(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32 - 3.0) * 0.25).collect()
    }

    #[test]
    fn dispatch_is_close_to_scalar() {
        for (n_head, head_dim, half, pos, scale) in [
            (2usize, 8usize, 4usize, 7usize, 1.0f32),
            (2, 16, 8, 12345, 1.0),
            (3, 32, 16, 42, 0.5),
            (2, 32, 8, 99, 1.0),
        ] {
            let inv = inv_freq(head_dim, half);
            let mut got = values(n_head * head_dim);
            let mut want = got.clone();
            apply_rope(&mut got, n_head, head_dim, pos, &inv, scale);
            apply_rope_scalar(&mut want, n_head, head_dim, pos, &inv, scale);
            for i in 0..got.len() {
                let tol = 1e-5 * want[i].abs().max(1.0);
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "i={i} got={} want={}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn zero_tail_is_untouched() {
        let n_head = 2;
        let head_dim = 32;
        let half = 8;
        let inv = inv_freq(head_dim, half);
        let mut x = values(n_head * head_dim);
        let before = x.clone();
        apply_rope(&mut x, n_head, head_dim, 99, &inv, 1.0);
        for h in 0..n_head {
            let base = h * head_dim;
            for i in 2 * half..head_dim {
                assert_eq!(x[base + i].to_bits(), before[base + i].to_bits());
            }
        }
    }

    #[test]
    fn zero_attention_factor_means_one() {
        let n_head = 1;
        let head_dim = 16;
        let half = 8;
        let inv = inv_freq(head_dim, half);
        let mut a = values(head_dim);
        let mut b = a.clone();
        apply_rope(&mut a, n_head, head_dim, 5, &inv, 0.0);
        apply_rope(&mut b, n_head, head_dim, 5, &inv, 1.0);
        for i in 0..head_dim {
            assert_eq!(a[i].to_bits(), b[i].to_bits());
        }
    }

    /// The NEON kernel fuses `x0*s + x1*c` and leaves `x0*c - x1*s` unfused,
    /// exactly as the AVX2 one does, so half of every head must come out
    /// bit-identical to the scalar reference.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_kernel_is_bit_identical_where_the_math_is() {
        let (n_head, head_dim, half, pos) = (3usize, 32usize, 8usize, 12345usize);
        let inv = inv_freq(head_dim, half);
        let mut got = values(n_head * head_dim);
        let mut want = got.clone();
        let (cosv, sinv) = precompute(&inv, pos, 1.0);
        // SAFETY: the host is aarch64, where NEON is baseline.
        unsafe { neon::apply_rope_sincos(&mut got, n_head, head_dim, &cosv, &sinv) };
        apply_rope_scalar(&mut want, n_head, head_dim, pos, &inv, 1.0);
        for h in 0..n_head {
            for i in 0..half {
                assert_eq!(
                    got[h * head_dim + i].to_bits(),
                    want[h * head_dim + i].to_bits(),
                    "head {h} lane {i}"
                );
            }
        }
    }

    /// Dispatch must reach that kernel: the scalar tail it would otherwise run
    /// rounds `x0*s + x1*c` twice, so the two disagree in at least one bit.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dispatch_selects_the_neon_path() {
        let (n_head, head_dim, half, pos) = (3usize, 32usize, 8usize, 12345usize);
        let inv = inv_freq(head_dim, half);
        let mut dispatched = values(n_head * head_dim);
        let mut kernel = dispatched.clone();
        let mut scalar = dispatched.clone();
        apply_rope(&mut dispatched, n_head, head_dim, pos, &inv, 1.0);
        let (cosv, sinv) = precompute(&inv, pos, 1.0);
        // SAFETY: the host is aarch64, where NEON is baseline.
        unsafe { neon::apply_rope_sincos(&mut kernel, n_head, head_dim, &cosv, &sinv) };
        apply_rope_scalar(&mut scalar, n_head, head_dim, pos, &inv, 1.0);
        assert_eq!(dispatched, kernel);
        assert!(
            dispatched != scalar,
            "the scalar path produced the same bits, so this test cannot tell \
             the fused kernel from it"
        );
    }
}
