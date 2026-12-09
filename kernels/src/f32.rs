//! F32 matrix-vector product.
//!
//! Same arithmetic order as the scalar loop: per row, eight lane accumulators each fed by FMA over
//! consecutive groups of eight, the lanes summed left to right, then a scalar
//! multiply-add tail. On AVX2+FMA hosts the lane FMAs run as one `vfmadd` per
//! group; without FMA the plain products are summed in order.

use crate::cpu;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};

/// `dst[r] = dot(w_row_r, x)` for every row in `dst`.
///
/// # Panics
///
/// Panics when `x` is shorter than `cols`, `stride` is shorter than `cols`, or
/// `w` cannot hold every row.
pub fn matvec(dst: &mut [f32], w: &[f32], stride: usize, cols: usize, x: &[f32]) {
    assert!(x.len() >= cols, "activation shorter than cols");
    assert!(stride >= cols, "stride shorter than cols");
    let rows = dst.len();
    if rows == 0 {
        return;
    }
    assert!(
        w.len() >= (rows - 1) * stride + cols,
        "weight buffer holds {} elements, need {}",
        w.len(),
        (rows - 1) * stride + cols
    );
    let f = cpu::features();
    #[cfg(target_arch = "x86_64")]
    if f.avx2 && f.fma {
        // SAFETY: AVX2 and FMA were detected at runtime just above.
        unsafe { matvec_avx2(dst, w, stride, cols, x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if f.neon {
        // SAFETY: NEON was detected at runtime just above.
        unsafe { matvec_neon(dst, w, stride, cols, x) };
        return;
    }
    let _ = f;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = &w[r * stride..r * stride + cols];
        let mut sum = 0.0f32;
        for (wv, xv) in row.iter().zip(x) {
            sum += wv * xv;
        }
        *out = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn matvec_avx2(dst: &mut [f32], w: &[f32], stride: usize, cols: usize, x: &[f32]) {
    let full = cols - cols % 8;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = &w[r * stride..r * stride + cols];
        let mut acc = _mm256_setzero_ps();
        let mut j = 0;
        while j < full {
            // SAFETY: j + 8 <= full <= cols, and both `row` and `x` hold at
            // least `cols` elements, so each unaligned 8-float load is in bounds.
            let (wv, xv) = unsafe {
                (
                    _mm256_loadu_ps(row.as_ptr().add(j)),
                    _mm256_loadu_ps(x.as_ptr().add(j)),
                )
            };
            acc = _mm256_fmadd_ps(wv, xv, acc);
            j += 8;
        }
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` is exactly eight floats.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum = 0.0f32;
        if full > 0 {
            let mut group = lanes[0];
            for lane in &lanes[1..] {
                group += *lane;
            }
            sum += group;
        }
        while j < cols {
            sum += row[j] * x[j];
            j += 1;
        }
        *out = sum;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn matvec_neon(dst: &mut [f32], w: &[f32], stride: usize, cols: usize, x: &[f32]) {
    let full = cols - cols % 8;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = &w[r * stride..r * stride + cols];
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut j = 0;
        while j < full {
            // SAFETY: j + 8 <= full <= cols, and both `row` and `x` hold at
            // least `cols` elements, so each 4-float load is in bounds.
            unsafe {
                let w0 = vld1q_f32(row.as_ptr().add(j));
                let x0 = vld1q_f32(x.as_ptr().add(j));
                let w1 = vld1q_f32(row.as_ptr().add(j + 4));
                let x1 = vld1q_f32(x.as_ptr().add(j + 4));
                acc0 = vfmaq_f32(acc0, w0, x0);
                acc1 = vfmaq_f32(acc1, w1, x1);
            }
            j += 8;
        }
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` holds eight f32s; each store writes four.
        unsafe {
            vst1q_f32(lanes.as_mut_ptr(), acc0);
            vst1q_f32(lanes.as_mut_ptr().add(4), acc1);
        }
        let mut sum = 0.0f32;
        if full > 0 {
            let mut group = lanes[0];
            for lane in &lanes[1..] {
                group += *lane;
            }
            sum += group;
        }
        while j < cols {
            sum += row[j] * x[j];
            j += 1;
        }
        *out = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The original engine loop, kept as the order reference.
    fn reference(w: &[f32], stride: usize, cols: usize, x: &[f32], rows: usize) -> Vec<f32> {
        let f = cpu::features();
        let fma = (f.avx2 && f.fma) || f.neon;
        (0..rows)
            .map(|r| {
                let row = &w[r * stride..r * stride + cols];
                let mut sum = 0.0f32;
                if fma {
                    let mut acc = [0.0f32; 8];
                    let mut j = 0;
                    while j + 8 <= cols {
                        for k in 0..8 {
                            acc[k] = row[j + k].mul_add(x[j + k], acc[k]);
                        }
                        j += 8;
                    }
                    let mut group = acc[0];
                    for lane in &acc[1..] {
                        group += *lane;
                    }
                    sum += group;
                    while j < cols {
                        sum += row[j] * x[j];
                        j += 1;
                    }
                } else {
                    for (wv, xv) in row.iter().zip(x) {
                        sum += wv * xv;
                    }
                }
                sum
            })
            .collect()
    }

    #[test]
    fn matches_reference_bit_for_bit() {
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for &(rows, cols, stride) in &[(5, 3, 3), (7, 8, 8), (9, 37, 40), (33, 640, 640)] {
            let w: Vec<f32> = (0..rows * stride).map(|_| next()).collect();
            let x: Vec<f32> = (0..cols).map(|_| next()).collect();
            let mut dst = vec![0.0f32; rows];
            matvec(&mut dst, &w, stride, cols, &x);
            let want = reference(&w, stride, cols, &x, rows);
            let got: Vec<u32> = dst.iter().map(|v| v.to_bits()).collect();
            let want: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want, "rows {rows} cols {cols} stride {stride}");
        }
    }
}
