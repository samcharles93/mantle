//! Hann window and short-time Fourier transform, ported from
//! `internal/audio/stft.go`.
//!
//! The transform follows `torch.stft` with `center=False`: frame `t` covers
//! samples `x[t*hop .. t*hop+n_fft]`, with no padding or reflection. A window
//! shorter than `n_fft` is padded from the left, centred, as `torch.stft` does
//! it.

use std::f64::consts::PI;

use crate::fft::Plan;

/// Periodic Hann window of length `n`, matching `torch.hann_window(n)` with its
/// default `periodic=True`:
///
/// `w[i] = 0.5 - 0.5*cos(2*pi*i/n)`, `i = 0..n-1`.
///
/// A symmetric window would divide by `n-1`; torch defaults to `n`, so the
/// window does not end at zero.
pub fn hann_window(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect()
}

/// Short-time Fourier transform with `torch.stft` `center=False` semantics.
///
/// The result has `n_fft/2 + 1` rows (bins 0..n_fft/2, like `rfft`) and
/// `max(0, 1 + (x.len() - n_fft) / hop)` columns (frames), indexed
/// `spec[bin][frame]` as `(re, im)` pairs.
///
/// # Panics
///
/// Panics when `n_fft` or `hop` is 0, when `window.len() != win_length`, or when
/// `win_length > n_fft`.
pub fn stft(
    x: &[f64],
    n_fft: usize,
    hop: usize,
    win_length: usize,
    window: &[f64],
) -> Vec<Vec<(f64, f64)>> {
    assert!(
        n_fft > 0 && hop > 0,
        "audio: STFT requires n_fft > 0 and hop > 0"
    );
    assert!(
        window.len() == win_length && win_length <= n_fft,
        "audio: STFT requires window.len() == win_length <= n_fft"
    );
    let bins = n_fft / 2 + 1;
    let frames = if x.len() >= n_fft {
        1 + (x.len() - n_fft) / hop
    } else {
        0
    };
    let mut spec = vec![vec![(0.0, 0.0); frames]; bins];
    let win_off = (n_fft - win_length) / 2; // torch pads a short window centred
    let plan = Plan::new(n_fft); // one twiddle table for all frames
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    for t in 0..frames {
        let start = t * hop;
        for i in 0..n_fft {
            re[i] = 0.0;
            im[i] = 0.0;
            if let Some(wi) = i.checked_sub(win_off)
                && wi < win_length
            {
                re[i] = x[start + i] * window[wi];
            }
        }
        plan.fft(&mut re, &mut im);
        for (k, bin) in spec.iter_mut().enumerate() {
            bin[t] = (re[k], im[k]);
        }
    }
    spec
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{max_abs_diff, naive_dft, random_sequence};

    #[test]
    fn hann_window_periodic() {
        for n in [400usize, 1280] {
            let w = hann_window(n);
            assert_eq!(w.len(), n, "n={n}");
            assert_eq!(w[0], 0.0, "n={n}: w[0] must be 0");
            // periodic Hann: w[i] = 0.5 - 0.5*cos(2*pi*i/n), symmetric w[i] == w[n-i]
            for i in 1..n {
                let want = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
                assert!(
                    (w[i] - want).abs() <= 1e-15,
                    "n={n}: w[{i}] = {}, want {want}",
                    w[i]
                );
                assert!(
                    (w[i] - w[n - i]).abs() <= 1e-15,
                    "n={n}: w[{i}]={} != w[{}]={} (periodic symmetry)",
                    w[i],
                    n - i,
                    w[n - i]
                );
            }
            // periodic window does NOT end at zero (unlike symmetric)
            assert_ne!(w[n - 1], 0.0, "n={n}: periodic window must not be 0 at n-1");
        }
    }

    #[test]
    fn stft_frame_count() {
        let w = hann_window(400);
        let spec = stft(&vec![0.0; 16000], 400, 160, 400, &w);
        assert_eq!(spec.len(), 201, "bins");
        assert_eq!(spec[0].len(), 98, "frames (1 + (16000-400)/160)");
        // short inputs: no padding with center=False
        assert_eq!(stft(&vec![0.0; 399], 400, 160, 400, &w)[0].len(), 0);
        assert_eq!(stft(&vec![0.0; 400], 400, 160, 400, &w)[0].len(), 1);
        assert_eq!(stft(&vec![0.0; 560], 400, 160, 400, &w)[0].len(), 2);
    }

    #[test]
    fn stft_matches_naive_dft() {
        // Verifies torch.stft center=False semantics: frame t starts at sample
        // t*hop, windowed by the periodic Hann window, bins 0..n_fft/2.
        let x = random_sequence(1000, 42);
        let (n_fft, hop, win) = (400usize, 160usize, 400usize);
        let w = hann_window(win);
        let spec = stft(&x, n_fft, hop, win, &w);
        let frames = spec[0].len();
        let want_frames = 1 + (x.len() - n_fft) / hop;
        assert_eq!(frames, want_frames, "frames");

        let mut worst = 0.0f64;
        for fr in 0..frames {
            let frame: Vec<f64> = (0..n_fft).map(|i| x[fr * hop + i] * w[i]).collect();
            let (ore, oim) = naive_dft(&frame, &vec![0.0; n_fft]);
            let got_re: Vec<f64> = (0..=n_fft / 2).map(|k| spec[k][fr].0).collect();
            let got_im: Vec<f64> = (0..=n_fft / 2).map(|k| spec[k][fr].1).collect();
            let d_re = max_abs_diff(&got_re, &ore[..=n_fft / 2]);
            let d_im = max_abs_diff(&got_im, &oim[..=n_fft / 2]);
            worst = worst.max(d_re).max(d_im);
            assert!(
                d_re <= 1e-9 && d_im <= 1e-9,
                "frame {fr}: max diff re {d_re:e}, im {d_im:e} (tolerance 1e-9)"
            );
        }
        println!("stft vs naive DFT: max|diff| {worst:e} (tolerance 1e-9)");
    }

    #[test]
    fn stft_frame_start_offset() {
        // Impulse at sample 160: frame 0 covers samples 0..399, so the impulse
        // sits at offset 160 of frame 0; frame 1 starts exactly at 160, so it
        // sits at offset 0; frame 2 starts at 320 and does not contain it.
        let (n_fft, hop) = (400usize, 160usize);
        let mut x = vec![0.0f64; 1000];
        x[160] = 1.0;
        let w = hann_window(n_fft);
        let spec = stft(&x, n_fft, hop, n_fft, &w);
        for (k, bin) in spec.iter().enumerate() {
            // impulse at frame offset 160 contributes w[160]*exp(-2*pi*i*k*160/400)
            let angle = -2.0 * PI * k as f64 * 160.0 / 400.0;
            let (want_re, want_im) = (w[160] * angle.cos(), w[160] * angle.sin());
            assert!(
                (bin[0].0 - want_re).abs() <= 1e-12 && (bin[0].1 - want_im).abs() <= 1e-12,
                "frame 0 bin {k} = {:?}, want ({want_re}, {want_im}) (w[160] rotated by frame offset)",
                bin[0]
            );
            assert!(
                (bin[1].0 - w[0]).abs() <= 1e-12,
                "frame 1 bin {k} = {:?}, want {} (w[0])",
                bin[1],
                w[0]
            );
            assert_eq!(
                bin[2],
                (0.0, 0.0),
                "frame 2 bin {k} (frame 2 starts at sample 320)"
            );
        }
    }

    #[test]
    fn stft_window_shorter_than_n_fft() {
        // torch.stft pads a short window to n_fft centred: left pad (n_fft-win)/2.
        let (n_fft, win) = (400usize, 200usize);
        let mut x = vec![0.0f64; 400];
        x[100] = 1.0; // first windowed sample (offset (400-200)/2 = 100)
        let w = hann_window(win);
        let spec = stft(&x, n_fft, 160, win, &w);
        for (k, bin) in spec.iter().enumerate() {
            assert!(
                (bin[0].0 - w[0]).abs() <= 1e-12 && bin[0].1.abs() <= 1e-12,
                "bin {k} = {:?}, want ({}, 0)",
                bin[0],
                w[0]
            );
        }
    }
}
