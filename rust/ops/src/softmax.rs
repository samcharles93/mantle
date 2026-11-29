//! Numerically stable softmax, port of `core.Softmax` (`cpu_fallback.go:118`),
//! which is what `simd.Softmax` calls.
//!
//! The Go CPU tree has no online-softmax kernel: the only "online softmax" in
//! the tree is inside the CUDA vision attention kernel, which is out of scope
//! for this unit. This module therefore contains exactly one softmax.

use crate::fastmath::fast_exp;

/// In-place softmax.
pub fn softmax(x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }

    let mut maxv = x[0];
    for &v in &x[1..] {
        if v > maxv {
            maxv = v;
        }
    }

    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = fast_exp(*v - maxv);
        *v = e;
        sum += e;
    }
    if sum == 0.0 {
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
}
