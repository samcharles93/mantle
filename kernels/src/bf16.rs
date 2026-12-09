//! BF16 matrix-vector product.
//!
//! Preserves the exact arithmetic order: one accumulator per row, eight-lane
//! FMA into it, lanes summed in order at the end, then a scalar tail.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::cpu;

/// BF16 to f32 is the top 16 bits of the f32 bit pattern. No rounding, no
/// exceptions.
#[inline(always)]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// `dst[r] = dot(raw_row_r, x)` for every row in `dst`.
///
/// `raw` holds BF16 bit patterns packed as `u16` (the caller has already
/// validated native little-endian), `stride` is the element distance between
/// consecutive row starts, and `cols` is the number of useful elements in each
/// row.
///
/// # Panics
///
/// Panics when `x` is shorter than `cols`, `stride` is shorter than `cols`, or
/// the weight buffer cannot hold every row.
pub fn matvec(dst: &mut [f32], raw: &[u16], stride: usize, cols: usize, x: &[f32]) {
    assert!(x.len() >= cols, "activation shorter than cols");
    assert!(stride >= cols, "stride shorter than cols");
    let rows = dst.len();
    if rows == 0 || cols == 0 {
        return;
    }
    assert!(
        raw.len() >= (rows - 1) * stride + cols,
        "weight buffer holds {} elements, need {}",
        raw.len(),
        (rows - 1) * stride + cols
    );

    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx2 && f.fma {
            // SAFETY: avx2 and fma were detected at runtime. Bounds are
            // checked above, so every row slice used below is in range.
            unsafe { avx2::matvec(dst, raw, stride, cols, x) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let f = cpu::features();
        if f.neon {
            // SAFETY: neon was detected at runtime. Bounds are checked above,
            // so every row slice used below is in range.
            unsafe { neon::matvec(dst, raw, stride, cols, x) };
            return;
        }
    }
    scalar_matvec(dst, raw, stride, cols, x);
}

/// Reference implementation. The summation order differs from the SIMD path
/// (one running sum instead of eight lanes), so this is used only where the
/// SIMD path is unavailable.
pub fn scalar_matvec(dst: &mut [f32], raw: &[u16], stride: usize, cols: usize, x: &[f32]) {
    for (r, out) in dst.iter_mut().enumerate() {
        let row = &raw[r * stride..r * stride + cols];
        let mut sum = 0.0f32;
        for j in 0..cols {
            sum += bf16_to_f32(row[j]) * x[j];
        }
        *out = sum;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    /// Load eight BF16 values and widen them to f32 lanes.
    #[inline(always)]
    unsafe fn bf16x8(p: *const u16) -> __m256 {
        // SAFETY: the caller guarantees eight readable BF16 elements at `p`.
        unsafe {
            let v = _mm_loadu_si128(p as *const __m128i);
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16))
        }
    }

    /// Sum the eight lanes in index order (`t[0] + t[1] + ...`).
    #[inline(always)]
    unsafe fn lane_sum(v: __m256) -> f32 {
        let mut t = [0.0f32; 8];
        // SAFETY: t is eight f32 wide and aligned enough for an unaligned store.
        unsafe { _mm256_storeu_ps(t.as_mut_ptr(), v) };
        t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
    }

    /// One row through the same eight-lane pattern as the four-row kernel.
    #[inline]
    unsafe fn dot_row(row: &[u16], cols: usize, x: &[f32]) -> f32 {
        // SAFETY: `row` has at least `cols` elements and `x` has at least
        // `cols`, so every load below stays inside both slices.
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let mut j = 0;
            while j + 8 <= cols {
                let vf = bf16x8(row.as_ptr().add(j));
                let vx = _mm256_loadu_ps(x.as_ptr().add(j));
                acc = _mm256_fmadd_ps(vf, vx, acc);
                j += 8;
            }
            let mut sum = lane_sum(acc);
            while j < cols {
                sum += super::bf16_to_f32(row[j]) * x[j];
                j += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec(dst: &mut [f32], raw: &[u16], stride: usize, cols: usize, x: &[f32]) {
        let rows = dst.len();
        let mut r = 0usize;

        // SAFETY: the entry point checked `raw` against `(rows-1)*stride+cols`
        // and `x` against `cols`; `dst` supplies `rows`.
        unsafe {
            while r + 4 <= rows {
                let row0 = raw.get_unchecked(r * stride..r * stride + cols);
                let row1 = raw.get_unchecked((r + 1) * stride..(r + 1) * stride + cols);
                let row2 = raw.get_unchecked((r + 2) * stride..(r + 2) * stride + cols);
                let row3 = raw.get_unchecked((r + 3) * stride..(r + 3) * stride + cols);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();

                let mut j = 0usize;
                while j + 16 <= cols {
                    let vx0 = _mm256_loadu_ps(x.as_ptr().add(j));
                    let vx1 = _mm256_loadu_ps(x.as_ptr().add(j + 8));

                    acc0 = _mm256_fmadd_ps(bf16x8(row0.as_ptr().add(j)), vx0, acc0);
                    acc1 = _mm256_fmadd_ps(bf16x8(row1.as_ptr().add(j)), vx0, acc1);
                    acc2 = _mm256_fmadd_ps(bf16x8(row2.as_ptr().add(j)), vx0, acc2);
                    acc3 = _mm256_fmadd_ps(bf16x8(row3.as_ptr().add(j)), vx0, acc3);

                    acc0 = _mm256_fmadd_ps(bf16x8(row0.as_ptr().add(j + 8)), vx1, acc0);
                    acc1 = _mm256_fmadd_ps(bf16x8(row1.as_ptr().add(j + 8)), vx1, acc1);
                    acc2 = _mm256_fmadd_ps(bf16x8(row2.as_ptr().add(j + 8)), vx1, acc2);
                    acc3 = _mm256_fmadd_ps(bf16x8(row3.as_ptr().add(j + 8)), vx1, acc3);

                    j += 16;
                }
                while j + 8 <= cols {
                    let vx = _mm256_loadu_ps(x.as_ptr().add(j));
                    acc0 = _mm256_fmadd_ps(bf16x8(row0.as_ptr().add(j)), vx, acc0);
                    acc1 = _mm256_fmadd_ps(bf16x8(row1.as_ptr().add(j)), vx, acc1);
                    acc2 = _mm256_fmadd_ps(bf16x8(row2.as_ptr().add(j)), vx, acc2);
                    acc3 = _mm256_fmadd_ps(bf16x8(row3.as_ptr().add(j)), vx, acc3);
                    j += 8;
                }

                let mut sums = [
                    lane_sum(acc0),
                    lane_sum(acc1),
                    lane_sum(acc2),
                    lane_sum(acc3),
                ];
                while j < cols {
                    let xv = x[j];
                    sums[0] += super::bf16_to_f32(row0[j]) * xv;
                    sums[1] += super::bf16_to_f32(row1[j]) * xv;
                    sums[2] += super::bf16_to_f32(row2[j]) * xv;
                    sums[3] += super::bf16_to_f32(row3[j]) * xv;
                    j += 1;
                }
                dst[r] = sums[0];
                dst[r + 1] = sums[1];
                dst[r + 2] = sums[2];
                dst[r + 3] = sums[3];
                r += 4;
            }

            while r < rows {
                let row = raw.get_unchecked(r * stride..r * stride + cols);
                dst[r] = dot_row(row, cols, x);
                r += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// Load four BF16 values and widen them to f32 lanes.
    #[inline(always)]
    unsafe fn bf16x4(p: *const u16) -> float32x4_t {
        // SAFETY: the caller guarantees four readable BF16 elements at `p`.
        unsafe {
            let v = vld1_u16(p);
            vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(v)))
        }
    }

    #[inline(always)]
    unsafe fn lane_sum2(v0: float32x4_t, v1: float32x4_t) -> f32 {
        let mut t = [0.0f32; 8];
        // SAFETY: `t` holds eight f32s; each store writes four.
        unsafe {
            vst1q_f32(t.as_mut_ptr(), v0);
            vst1q_f32(t.as_mut_ptr().add(4), v1);
        }
        t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn matvec(dst: &mut [f32], raw: &[u16], stride: usize, cols: usize, x: &[f32]) {
        for (r, out) in dst.iter_mut().enumerate() {
            let row = &raw[r * stride..r * stride + cols];
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut j = 0usize;
            // SAFETY: `row` and `x` both have length `cols`, so each 8- or
            // 4-element load stays inside bounds.
            unsafe {
                while j + 8 <= cols {
                    let x0 = vld1q_f32(x.as_ptr().add(j));
                    let x1 = vld1q_f32(x.as_ptr().add(j + 4));
                    acc0 = vfmaq_f32(acc0, bf16x4(row.as_ptr().add(j)), x0);
                    acc1 = vfmaq_f32(acc1, bf16x4(row.as_ptr().add(j + 4)), x1);
                    j += 8;
                }
                if j + 4 <= cols {
                    let x0 = vld1q_f32(x.as_ptr().add(j));
                    acc0 = vfmaq_f32(acc0, bf16x4(row.as_ptr().add(j)), x0);
                    j += 4;
                }
                let mut sum = lane_sum2(acc0, acc1);
                while j < cols {
                    sum += super::bf16_to_f32(row[j]) * x[j];
                    j += 1;
                }
                *out = sum;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(len: usize) -> Vec<u16> {
        // Finite BF16 values spanning several exponents, deterministic.
        (0..len)
            .map(|i| {
                let sign = ((i % 2) as u16) << 15;
                let exp = (120 + (i % 11) as u16) << 7;
                let mant = (i % 128) as u16;
                sign | exp | mant
            })
            .collect()
    }

    #[test]
    fn scalar_matches_reference_definition() {
        let rows = 5;
        let cols = 37;
        let raw = pattern(rows * cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.031 - 0.5).collect();
        let mut dst = vec![0.0f32; rows];
        scalar_matvec(&mut dst, &raw, cols, cols, &x);
        for (r, got) in dst.iter().enumerate() {
            let mut want = 0.0f32;
            for j in 0..cols {
                want += bf16_to_f32(raw[r * cols + j]) * x[j];
            }
            assert_eq!(got.to_bits(), want.to_bits(), "row {r}");
        }
    }

    #[test]
    fn dispatches_without_panicking() {
        let rows = 9;
        let cols = 40;
        let raw = pattern(rows * cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.01).collect();
        let mut dst = vec![0.0f32; rows];
        matvec(&mut dst, &raw, cols, cols, &x);
        assert!(dst.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[should_panic(expected = "weight buffer")]
    fn rejects_short_weight_buffer() {
        let mut dst = vec![0.0f32; 4];
        let raw = vec![0u16; 10];
        matvec(&mut dst, &raw, 4, 4, &[0.0; 4]);
    }
}
