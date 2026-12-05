//! Helpers shared by the crate's unit tests: the O(n^2) DFT reference, the
//! deterministic PRNG the Go tests use, and the difference the numerical
//! assertions are stated in terms of.

use std::f64::consts::PI;

/// O(n^2) reference transform used to validate the mixed-radix FFT and the
/// STFT's per-frame spectra.
pub fn naive_dft(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    let mut ore = vec![0.0; n];
    let mut oim = vec![0.0; n];
    for k in 0..n {
        let mut sr = 0.0;
        let mut si = 0.0;
        for t in 0..n {
            let angle = -2.0 * PI * k as f64 * t as f64 / n as f64;
            sr += re[t] * angle.cos() - im[t] * angle.sin();
            si += re[t] * angle.sin() + im[t] * angle.cos();
        }
        ore[k] = sr;
        oim[k] = si;
    }
    (ore, oim)
}

/// Deterministic PRNG, the same recurrence the Go DSP tests use.
pub struct Lcg {
    state: u32,
}

impl Lcg {
    pub fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Next value in `[-1, 1)`.
    pub fn next(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(self.state >> 8) / f64::from(1u32 << 24) * 2.0 - 1.0
    }
}

/// One random sequence of length `n`.
pub fn random_sequence(n: usize, seed: u32) -> Vec<f64> {
    let mut l = Lcg::new(seed);
    (0..n).map(|_| l.next()).collect()
}

/// Real and imaginary input pair of length `n`, drawn from one sequence.
pub fn random_pair(n: usize, seed: u32) -> (Vec<f64>, Vec<f64>) {
    let mut l = Lcg::new(seed);
    let re = (0..n).map(|_| l.next()).collect();
    let im = (0..n).map(|_| l.next()).collect();
    (re, im)
}

/// Largest elementwise absolute difference, `0` for equal-length inputs.
pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}
