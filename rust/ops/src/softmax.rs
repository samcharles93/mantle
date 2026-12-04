//! Numerically stable softmax, port of `core.Softmax` (`cpu_fallback.go:118`),
//! which is what `simd.Softmax` calls.
//!
//! The Go CPU tree has no online-softmax kernel: the only "online softmax" in
//! the tree is inside the CUDA vision attention kernel, which is out of scope
//! for this unit. This module therefore contains exactly one softmax.
//!
//! # A row with no probability mass
//!
//! A fully masked window scores every position `-inf`, and one `-inf` in an
//! otherwise finite row contributes nothing. Neither case has exponentials that
//! add up to a positive number, so the result is defined here as the uniform
//! distribution `1/n`: every position in the window is equally (im)plausible,
//! and a caller that multiplies values by these probabilities gets their mean
//! rather than a NaN. Rows that do have mass are unaffected: the maximum entry
//! always exponentiates to exactly 1, so `sum >= 1` and the uniform path is not
//! taken.

use crate::fastmath::fast_exp;

/// In-place softmax.
pub fn softmax(x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }

    let mut maxv = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > maxv {
            maxv = v;
        }
    }

    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        // The difference is `-inf` for a masked position and NaN for a position
        // that is itself NaN or has no finite maximum to subtract; both take
        // zero mass instead of poisoning the row.
        let d = *v - maxv;
        let e = if d <= 0.0 { fast_exp(d) } else { 0.0 };
        *v = e;
        sum += e;
    }
    if sum.is_nan() || sum <= 0.0 {
        let uniform = 1.0 / n as f32;
        x.fill(uniform);
        return;
    }

    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_definition() {
        let inputs: &[&[f32]] = &[
            &[0.0],
            &[1.0, 2.0, 3.0],
            &[0.0; 8],
            &[-1000.0, 0.0, 1000.0, -1e30, 1e30],
            &[1e-45, -1e-45, 0.0, -0.0],
        ];
        for input in inputs {
            let mut got = input.to_vec();
            softmax(&mut got);

            let mut want = input.to_vec();
            let mut maxv = want[0];
            for v in &want[1..] {
                if *v > maxv {
                    maxv = *v;
                }
            }
            let mut sum = 0.0f32;
            for v in want.iter_mut() {
                let e = fast_exp(*v - maxv);
                *v = e;
                sum += e;
            }
            if sum != 0.0 {
                let inv = 1.0 / sum;
                for v in want.iter_mut() {
                    *v *= inv;
                }
            }
            for i in 0..input.len() {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "i={i}");
            }
        }
    }

    #[test]
    fn empty_is_a_no_op() {
        let mut x: Vec<f32> = Vec::new();
        softmax(&mut x);
        assert!(x.is_empty());
    }

    #[test]
    fn fully_masked_row_is_uniform() {
        let mut x = [f32::NEG_INFINITY; 4];
        softmax(&mut x);
        assert_eq!(x, [0.25; 4]);
    }

    #[test]
    fn row_without_mass_is_uniform() {
        // No finite maximum of its own: each lane takes zero mass, and the row
        // is a defined distribution rather than the unnormalised zeros.
        let mut x = [f32::NAN, f32::NEG_INFINITY, f32::NAN];
        softmax(&mut x);
        assert_eq!(x, [1.0 / 3.0; 3]);
        // A +inf score cannot be normalised against the others either.
        let mut z = [f32::INFINITY, 0.0];
        softmax(&mut z);
        assert_eq!(z, [0.5, 0.5]);
    }

    #[test]
    fn nan_lane_takes_zero_mass() {
        let mut y = [f32::NAN, 0.0];
        softmax(&mut y);
        assert_eq!(y, [0.0, 1.0]);
    }
}
