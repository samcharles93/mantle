//! Mixed-radix Cooley-Tukey FFT, ported from `internal/audio/fft.go`.
//!
//! The transform is unnormalised forward (`numpy`/`torch.fft.fft` convention)
//! and the inverse carries the `1/n` scale. Sizes the Omni stack needs are not
//! powers of two (400 = 2^4 * 5^2, 1280 = 2^8 * 5), so composite sizes split
//! off their smallest factor recursively and prime sizes fall back to a direct
//! DFT.
//!
//! Complex values are `(re, im)` pairs, matching the Go API's parallel `re` and
//! `im` slices.

use std::f64::consts::PI;

/// A precomputed FFT plan for one size: the twiddle table
/// `twiddles[k] = exp(-2*pi*i*k/n)` makes every transform allocation-light and
/// trig-free after the plan is built. Plans are safe for concurrent use.
pub struct Plan {
    n: usize,
    twiddles: Vec<(f64, f64)>,
}

impl Plan {
    /// Builds the FFT plan for size `n`.
    ///
    /// # Panics
    ///
    /// Panics when `n < 1`.
    pub fn new(n: usize) -> Self {
        assert!(n >= 1, "audio: FFT plan size must be >= 1");
        let twiddles = (0..n)
            .map(|k| {
                let angle = -2.0 * PI * k as f64 / n as f64;
                (angle.cos(), angle.sin())
            })
            .collect();
        Self { n, twiddles }
    }

    /// Forward transform, in place:
    ///
    /// `X[k] = sum_t x[t] * exp(-2*pi*i*k*t/n)`.
    ///
    /// # Panics
    ///
    /// Panics when either slice's length differs from the plan size.
    pub fn fft(&self, re: &mut [f64], im: &mut [f64]) {
        assert_eq!(
            (re.len(), im.len()),
            (self.n, self.n),
            "audio: FFT input length does not match plan size"
        );
        self.recurse(re, im, false, 1);
    }

    /// Inverse transform, in place, including the `1/n` scaling:
    /// `x[t] = (1/n) * sum_k X[k] * exp(+2*pi*i*k*t/n)`.
    ///
    /// # Panics
    ///
    /// Panics when either slice's length differs from the plan size.
    pub fn ifft(&self, re: &mut [f64], im: &mut [f64]) {
        assert_eq!(
            (re.len(), im.len()),
            (self.n, self.n),
            "audio: IFFT input length does not match plan size"
        );
        self.recurse(re, im, true, 1);
        let inv = 1.0 / self.n as f64;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= inv;
            *i *= inv;
        }
    }

    /// Decimation-in-time Cooley-Tukey transform.
    ///
    /// `tw_step` is the stride into the plan's twiddle table for the current
    /// level: a level of size `m` uses `W_m^k = twiddles[k * (n/m)]`, so
    /// `tw_step = n/m`, multiplied by the split factor at each recursion level.
    fn recurse(&self, re: &mut [f64], im: &mut [f64], inverse: bool, tw_step: usize) {
        let n = re.len();
        if n <= 1 {
            return;
        }
        let f = smallest_factor(n);
        if f == n {
            self.dft_naive(re, im, inverse, tw_step);
            return;
        }
        let n2 = n / f;
        // Decimated subsequences: sub_j[m] = x[j + f*m].
        let sub_step = tw_step * f;
        let mut subs_re = Vec::with_capacity(f);
        let mut subs_im = Vec::with_capacity(f);
        for j in 0..f {
            let mut sr = vec![0.0; n2];
            let mut si = vec![0.0; n2];
            for m in 0..n2 {
                sr[m] = re[j + f * m];
                si[m] = im[j + f * m];
            }
            self.recurse(&mut sr, &mut si, inverse, sub_step);
            subs_re.push(sr);
            subs_im.push(si);
        }
        // Combine: X[k] = sum_j W_n^(j*k) * X_j[k mod n2].
        let mut out_re = vec![0.0; n];
        let mut out_im = vec![0.0; n];
        for k in 0..n {
            let km = k % n2;
            let mut sr = 0.0;
            let mut si = 0.0;
            for j in 0..f {
                let idx = ((j * k) % n) * tw_step;
                let (wr, mut wi) = self.twiddles[idx];
                if inverse {
                    wi = -wi; // conjugate = exp(+2*pi*i*idx/n)
                }
                let (xr, xi) = (subs_re[j][km], subs_im[j][km]);
                sr += wr * xr - wi * xi;
                si += wr * xi + wi * xr;
            }
            out_re[k] = sr;
            out_im[k] = si;
        }
        re.copy_from_slice(&out_re);
        im.copy_from_slice(&out_im);
    }

    /// Direct O(n^2) DFT, the base case for prime sizes.
    fn dft_naive(&self, re: &mut [f64], im: &mut [f64], inverse: bool, tw_step: usize) {
        let n = re.len();
        let mut out_re = vec![0.0; n];
        let mut out_im = vec![0.0; n];
        for k in 0..n {
            let mut sr = 0.0;
            let mut si = 0.0;
            for t in 0..n {
                let idx = ((k * t) % n) * tw_step;
                let (wr, mut wi) = self.twiddles[idx];
                if inverse {
                    wi = -wi;
                }
                sr += wr * re[t] - wi * im[t];
                si += wr * im[t] + wi * re[t];
            }
            out_re[k] = sr;
            out_im[k] = si;
        }
        re.copy_from_slice(&out_re);
        im.copy_from_slice(&out_im);
    }
}

/// Forward transform of `(re, im)` in place, equivalent to
/// `Plan::new(re.len()).fft(re, im)`.
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    Plan::new(re.len()).fft(re, im);
}

/// Inverse transform of `(re, im)` in place, including the `1/n` scaling.
pub fn ifft(re: &mut [f64], im: &mut [f64]) {
    Plan::new(re.len()).ifft(re, im);
}

/// Smallest divisor of `n` greater than 1, or `n` itself when `n` is prime.
fn smallest_factor(n: usize) -> usize {
    let mut i = 2;
    while i * i <= n {
        if n.is_multiple_of(i) {
            return i;
        }
        i += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{max_abs_diff, naive_dft, random_pair};
    use std::f64::consts::PI;

    #[test]
    fn fft_vs_naive_dft() {
        // 400 = 2^4 * 5^2 and 1280 = 2^8 * 5 are not powers of two; cover both
        // plus small primes and composites on the way.
        for n in [1usize, 2, 3, 4, 5, 6, 7, 8, 10, 25, 160, 400, 1280] {
            let (mut re, mut im) = random_pair(n, 0x00C0_FFEE_u32.wrapping_add(n as u32));
            let (want_re, want_im) = naive_dft(&re, &im);
            fft(&mut re, &mut im);
            let scale = want_re.iter().copied().fold(1.0, f64::max);
            let d_re = max_abs_diff(&re, &want_re);
            let d_im = max_abs_diff(&im, &want_im);
            assert!(
                d_re <= 1e-6 * scale,
                "n={n}: re max diff {d_re:e} exceeds 1e-6 relative (scale {scale:e})"
            );
            assert!(
                d_im <= 1e-6 * scale,
                "n={n}: im max diff {d_im:e} exceeds 1e-6 relative (scale {scale:e})"
            );
        }
    }

    #[test]
    fn fft_known_inputs() {
        for n in [400usize, 1280] {
            // impulse at 0 -> flat spectrum of ones
            let mut re = vec![0.0; n];
            let mut im = vec![0.0; n];
            re[0] = 1.0;
            fft(&mut re, &mut im);
            for k in 0..n {
                assert!(
                    (re[k] - 1.0).abs() <= 1e-9 && im[k].abs() <= 1e-9,
                    "n={n} impulse: bin {k} = ({}, {}), want (1, 0)",
                    re[k],
                    im[k]
                );
            }
            // constant -> all energy in bin 0
            re.fill(1.0);
            im.fill(0.0);
            fft(&mut re, &mut im);
            assert!(
                (re[0] - n as f64).abs() <= 1e-9 && im[0].abs() <= 1e-9,
                "n={n} constant: bin 0 = ({}, {}), want ({n}, 0)",
                re[0],
                im[0]
            );
            for k in 1..n {
                assert!(
                    re[k].abs() <= 1e-9 && im[k].abs() <= 1e-9,
                    "n={n} constant: bin {k} = ({}, {}), want 0",
                    re[k],
                    im[k]
                );
            }
        }
    }

    #[test]
    fn ifft_round_trip() {
        for n in [5usize, 400, 1280] {
            let (mut re, mut im) = random_pair(n, 777 + n as u32);
            let (orig_re, orig_im) = (re.clone(), im.clone());
            fft(&mut re, &mut im);
            ifft(&mut re, &mut im);
            let d_re = max_abs_diff(&re, &orig_re);
            let d_im = max_abs_diff(&im, &orig_im);
            assert!(d_re <= 1e-9, "n={n}: IFFT(FFT(x)) re diff {d_re:e}");
            assert!(d_im <= 1e-9, "n={n}: IFFT(FFT(x)) im diff {d_im:e}");
        }
    }

    #[test]
    fn fft_matches_naive_dft_complex() {
        // Pure tone: x[t] = exp(2*pi*i*f*t/n) lands entirely in bin f.
        let (n, f) = (1280usize, 37usize);
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        for t in 0..n {
            let angle = 2.0 * PI * f as f64 * t as f64 / n as f64;
            re[t] = angle.cos();
            im[t] = angle.sin();
        }
        fft(&mut re, &mut im);
        for k in 0..n {
            let want = if k == f { n as f64 } else { 0.0 };
            assert!(
                (re[k] - want).abs() <= 1e-8 && im[k].abs() <= 1e-8,
                "bin {k} = ({}, {}), want ({want}, 0)",
                re[k],
                im[k]
            );
        }
    }
}
