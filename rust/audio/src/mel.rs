//! Slaney mel scale, mel filterbank and the LFM3-Omni log-mel front end, ported
//! from `internal/audio/mel.go`.
//!
//! The filterbank matches `transformers.audio_utils.mel_filter_bank(..., norm=
//! "slaney", mel_scale="slaney")`, which is what `Lfm3OmniFeatureExtractor`
//! calls: linear below 1 kHz with `f_sp = 200/3` mel per Hz, logarithmic above
//! with `logstep = ln(6.4)/27`.

use crate::constants::FeatureExtractorConfig;
use crate::stft::{hann_window, stft};

/// Linear-region mel spacing: mel per Hz below `SLANEY_MIN_LOG_HZ`.
const SLANEY_F_SP: f64 = 200.0 / 3.0;
/// Frequency where the Slaney scale switches to logarithmic.
const SLANEY_MIN_LOG_HZ: f64 = 1000.0;
/// Mel value at `SLANEY_MIN_LOG_HZ`: 15.
const SLANEY_MIN_LOG_MEL: f64 = SLANEY_MIN_LOG_HZ / SLANEY_F_SP;

/// `ln(6.4)/27`, the Slaney log step.
fn slaney_logstep() -> f64 {
    6.4f64.ln() / 27.0
}

/// Converts a frequency in Hz to the Slaney mel scale.
pub fn hz_to_mel(f: f64) -> f64 {
    if f >= SLANEY_MIN_LOG_HZ {
        SLANEY_MIN_LOG_MEL + (f / SLANEY_MIN_LOG_HZ).ln() / slaney_logstep()
    } else {
        f / SLANEY_F_SP
    }
}

/// Converts a Slaney mel value back to Hz (exact inverse of [`hz_to_mel`]).
pub fn mel_to_hz(m: f64) -> f64 {
    if m >= SLANEY_MIN_LOG_MEL {
        SLANEY_MIN_LOG_HZ * (slaney_logstep() * (m - SLANEY_MIN_LOG_MEL)).exp()
    } else {
        SLANEY_F_SP * m
    }
}

/// `n` mel-spaced band edge frequencies in Hz between `fmin` and `fmax`
/// (`librosa.mel_frequencies` with `htk=False`: linspace in mel, inclusive).
pub fn mel_frequencies(n: usize, fmin: f64, fmax: f64) -> Vec<f64> {
    let lo = hz_to_mel(fmin);
    let hi = hz_to_mel(fmax);
    let span = n as f64 - 1.0; // n = 1 divides by zero, as in Go
    (0..n)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / span))
        .collect()
}

/// Center frequencies of the `n_fft/2 + 1` rfft bins: `i * sr / n_fft` for
/// `i = 0..n_fft/2` (`numpy.fft.rfftfreq`).
pub fn fft_frequencies(sr: f64, n_fft: usize) -> Vec<f64> {
    (0..=n_fft / 2)
        .map(|i| i as f64 * sr / n_fft as f64)
        .collect()
}

/// Builds the Slaney-scale, Slaney-normalised mel filterbank: `num_mels`
/// triangular filters over `n_fft/2 + 1` FFT bins spanning `[fmin, fmax]` Hz at
/// sampling rate `sr`. The result is `[num_mels][n_fft/2 + 1]`:
///
/// ```text
/// lower = (fft - f_i) / (f_{i+1} - f_i)
/// upper = (f_{i+2} - fft) / (f_{i+2} - f_{i+1})
/// w     = max(0, min(lower, upper)) * 2 / (f_{i+2} - f_i)   // slaney norm
/// ```
///
/// with all band frequencies `f_*` in Hz.
pub fn mel_filter_bank(
    sr: f64,
    n_fft: usize,
    num_mels: usize,
    fmin: f64,
    fmax: f64,
) -> Vec<Vec<f64>> {
    let fft_freqs = fft_frequencies(sr, n_fft);
    let mel_freqs = mel_frequencies(num_mels + 2, fmin, fmax);
    let fdiff: Vec<f64> = (0..=num_mels)
        .map(|i| mel_freqs[i + 1] - mel_freqs[i])
        .collect();
    (0..num_mels)
        .map(|i| {
            let enorm = 2.0 / (mel_freqs[i + 2] - mel_freqs[i]);
            fft_freqs
                .iter()
                .map(|&fft| {
                    let lower = (fft - mel_freqs[i]) / fdiff[i];
                    let upper = (mel_freqs[i + 2] - fft) / fdiff[i + 1];
                    lower.min(upper).max(0.0) * enorm
                })
                .collect()
        })
        .collect()
}

/// The LFM3-Omni log-mel front end (`feature_extraction_lfm3_omni.py`):
/// periodic Hann window, `torch.stft` with `center=False`, power spectrum,
/// Slaney mel filterbank, `log10` clamped at the log floor, then
/// `(x + offset) / divisor`.
pub struct FeatureExtractor {
    pub config: FeatureExtractorConfig,
    /// `[feature_size][n_fft/2 + 1]`.
    pub mel_filters: Vec<Vec<f64>>,
    /// Periodic Hann window of length `win_length`.
    pub window: Vec<f64>,
}

impl FeatureExtractor {
    /// Builds the extractor for `config`, precomputing the Slaney mel filterbank
    /// and the analysis window.
    pub fn new(config: FeatureExtractorConfig) -> Self {
        let sr = config.sampling_rate as f64;
        Self {
            mel_filters: mel_filter_bank(sr, config.n_fft, config.feature_size, 0.0, sr / 2.0),
            window: hann_window(config.win_length),
            config,
        }
    }

    /// Runs the full HF front end on a mono clip (`feature_extraction_lfm3_
    /// omni.py` `__call__` and `_log_mel`, lines 65-95 and 154-160): the clip is
    /// right-padded with zeros to the config's pad length, then
    ///
    /// ```text
    /// spec   = stft(clip, n_fft, hop, win, hann, center=false)
    /// power  = |spec|^2                       // [n_fft/2+1][frames]
    /// mel    = mel_filters @ power            // [num_bins][frames]
    /// logmel = clamp(log10(mel), min=log_floor)
    /// out    = (logmel + offset) / divisor
    /// ```
    ///
    /// The result is `[feature_size][num_frames]` in f64. The waveform is the
    /// only f32 value in the path; the model tower casts the result to f32 at
    /// its input projection.
    pub fn log_mel(&self, waveform: &[f32]) -> Vec<Vec<f64>> {
        let cfg = &self.config;
        let mut x = vec![0.0f64; cfg.pad_length(waveform.len())];
        for (dst, &v) in x.iter_mut().zip(waveform) {
            *dst = f64::from(v);
        }
        let spec = stft(&x, cfg.n_fft, cfg.hop_length, cfg.win_length, &self.window);
        let frames = spec[0].len();
        let mut out = vec![vec![0.0; frames]; cfg.feature_size];
        for (m, row) in out.iter_mut().enumerate() {
            let filt = &self.mel_filters[m];
            for (t, value) in row.iter_mut().enumerate() {
                let mut energy = 0.0;
                for (k, filt_k) in filt.iter().enumerate() {
                    let (re, im) = spec[k][t];
                    energy += filt_k * (re * re + im * im);
                }
                let v = energy.log10().max(cfg.log_floor); // log10(0) is -inf
                *value = (v + cfg.normalization_offset) / cfg.normalization_divisor;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::Lcg;
    use serde_json::Value;
    use std::f64::consts::PI;

    fn load(path: &str) -> Value {
        let full = format!("{}/testdata/{path}", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("read {full}: {e}"));
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {full}: {e}"))
    }

    fn f64s(v: &Value) -> Vec<f64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_f64().expect("number"))
            .collect()
    }

    fn f64ss(v: &Value) -> Vec<Vec<f64>> {
        v.as_array().expect("array").iter().map(f64s).collect()
    }

    fn obj_len(v: &Value) -> usize {
        v.as_u64().expect("integer") as usize
    }

    #[test]
    fn hz_to_mel_slaney() {
        // Slaney scale: linear below 1 kHz with f_sp = 200/3, log above with
        // min_log_mel = 15 at 1000 Hz and logstep = ln(6.4)/27.
        assert_eq!(hz_to_mel(0.0), 0.0);
        assert!((hz_to_mel(500.0) - 7.5).abs() <= 1e-12, "500 Hz -> 7.5 mel");
        assert!(
            (hz_to_mel(1000.0) - 15.0).abs() <= 1e-12,
            "1000 Hz -> 15 mel"
        );
        let logstep = 6.4f64.ln() / 27.0;
        let want = 15.0 + 8.0f64.ln() / logstep;
        assert!(
            (hz_to_mel(8000.0) - want).abs() <= 1e-12,
            "8000 Hz -> {want} mel"
        );
        for f in [0.0, 1.0, 440.0, 999.9, 1000.0, 4000.0, 8000.0] {
            let back = mel_to_hz(hz_to_mel(f));
            assert!(
                (back - f).abs() <= 1e-9 * f + 1e-12,
                "mel_to_hz(hz_to_mel({f})) = {back}"
            );
        }
    }

    #[test]
    fn mel_filter_bank_small_hand_case() {
        // sr 8000, n_fft 16 (9 bins at 500 Hz spacing), 3 mel filters over
        // 0..4000 Hz. Expected matrix computed from the auditory-toolbox Slaney
        // formulas (librosa.filters.mel with norm="slaney", htk=False) by an
        // independent implementation; stored in testdata/mel_filters_small.json.
        let fx = load("mel_filters_small.json");
        assert_eq!(obj_len(&fx["sr"]), 8000);
        assert_eq!(obj_len(&fx["nFFT"]), 16);
        assert_eq!(obj_len(&fx["numMels"]), 3);
        assert_eq!(obj_len(&fx["numBins"]), 9);

        let want = f64ss(&fx["weights"]);
        let want_sums = f64s(&fx["rowSums"]);
        let w = mel_filter_bank(8000.0, 16, 3, 0.0, 4000.0);
        assert_eq!((w.len(), w[0].len()), (3, 9), "shape");

        let mut worst = 0.0f64;
        let mut worst_sum = 0.0f64;
        for (i, row) in w.iter().enumerate() {
            for (j, &got) in row.iter().enumerate() {
                worst = worst.max((got - want[i][j]).abs());
                assert!(
                    (got - want[i][j]).abs() <= 1e-15,
                    "W[{i}][{j}] = {got}, want {}",
                    want[i][j]
                );
            }
            let sum: f64 = row.iter().sum();
            worst_sum = worst_sum.max((sum - want_sums[i]).abs());
            assert!(
                (sum - want_sums[i]).abs() <= 1e-15,
                "row {i} sum = {sum}, want {}",
                want_sums[i]
            );
        }
        println!(
            "mel small: max|diff| {worst:e}, max row-sum|diff| {worst_sum:e} (tolerance 1e-15)"
        );

        // Hand-derived structural facts for this tiny case: mel band edges
        // [0, 586.06, 1194.24, 2185.62, 4000] Hz, fft bins every 500 Hz.
        let band_hz = f64s(&fx["melBandHz"]);
        assert_eq!(band_hz[0], 0.0);
        assert_eq!(band_hz[4], 4000.0);
        assert_eq!(w[0][0], 0.0, "filter 0 must be zero at DC");
        assert!(
            w[0][1] > w[0][2] && w[0][2] > 0.0 && w[0][3] == 0.0,
            "filter 0 triangle over bins 500/1000 Hz: {:?}",
            w[0]
        );
    }

    #[test]
    fn mel_filter_bank_triangular_shapes() {
        let (sr, n_fft, num_mels) = (16000.0, 400usize, 128usize);
        let w = mel_filter_bank(sr, n_fft, num_mels, 0.0, 8000.0);
        let bands = mel_frequencies(num_mels + 2, 0.0, 8000.0);
        let freqs = fft_frequencies(sr, n_fft);
        assert_eq!(w.len(), num_mels, "rows");
        assert_eq!(w[0].len(), n_fft / 2 + 1, "bins");
        let bin_hz = sr / n_fft as f64;
        for (i, row) in w.iter().enumerate() {
            let mut argmax = 0;
            for (j, &weight) in row.iter().enumerate() {
                assert!(weight >= 0.0, "row {i} bin {j} negative weight {weight}");
                // support is strictly inside (band[i], band[i+2])
                assert!(
                    weight <= 1e-15 || (freqs[j] > bands[i] && freqs[j] < bands[i + 2]),
                    "row {i} bin {j} ({:.1} Hz) has weight {weight} outside ({:.1}, {:.1})",
                    freqs[j],
                    bands[i],
                    bands[i + 2]
                );
                if weight > row[argmax] {
                    argmax = j;
                }
            }
            assert!(row[argmax] > 0.0, "row {i} has zero peak");
            // peak near the band center, within one bin
            assert!(
                (freqs[argmax] - bands[i + 1]).abs() <= bin_hz,
                "row {i} peak at {:.1} Hz, center {:.1} Hz",
                freqs[argmax],
                bands[i + 1]
            );
            // unimodal: non-decreasing up to argmax, non-increasing after
            for j in 1..=argmax {
                assert!(
                    row[j] >= row[j - 1] - 1e-18,
                    "row {i} not rising at bin {j}: {} < {}",
                    row[j],
                    row[j - 1]
                );
            }
            for j in argmax + 1..row.len() {
                assert!(
                    row[j] <= row[j - 1] + 1e-18,
                    "row {i} not falling at bin {j}: {} > {}",
                    row[j],
                    row[j - 1]
                );
            }
        }
    }

    #[test]
    fn mel_filter_bank_omni_fixture() {
        // Full parity with the independent reference for the exact Omni
        // config: sr 16000, n_fft 400 (201 bins), 128 mel bins, fmin 0,
        // fmax 8000, slaney norm + scale.
        let fx = load("mel_filters_omni.json");
        let w = mel_filter_bank(16000.0, 400, 128, 0.0, 8000.0);
        assert_eq!((w.len(), w[0].len()), (128, 201), "shape");

        let band_hz = f64s(&fx["melBandHz"]);
        let bands = mel_frequencies(130, 0.0, 8000.0);
        let mut worst_band = 0.0f64;
        for (got, want) in bands.iter().zip(&band_hz) {
            worst_band = worst_band.max((got - want).abs());
            assert!(
                (got - want).abs() <= 1e-9,
                "mel band {got} != {want} by more than 1e-9"
            );
        }

        let bin_hz = f64s(&fx["fftBinHz"]);
        let freqs = fft_frequencies(16000.0, 400);
        let mut worst_bin = 0.0f64;
        for (got, want) in freqs.iter().zip(&bin_hz) {
            worst_bin = worst_bin.max((got - want).abs());
            assert!(
                (got - want).abs() <= 1e-9,
                "fft bin {got} != {want} by more than 1e-9"
            );
        }

        let row_sums = f64s(&fx["rowSums"]);
        let mut worst_sum = 0.0f64;
        for (i, (row, want)) in w.iter().zip(&row_sums).enumerate() {
            let sum: f64 = row.iter().sum();
            let tol = 1e-12 * want.abs().max(1.0);
            worst_sum = worst_sum.max((sum - want).abs());
            assert!(
                (sum - want).abs() <= tol,
                "row {i} sum = {sum}, want {want} (tolerance {tol:e})"
            );
        }

        let rows = fx["rows"].as_object().expect("rows object");
        let mut worst_row = 0.0f64;
        for (key, want_row) in rows {
            let i: usize = key
                .parse()
                .unwrap_or_else(|_| panic!("bad row key {key:?}"));
            let want = f64s(want_row);
            for (j, &want_j) in want.iter().enumerate() {
                worst_row = worst_row.max((w[i][j] - want_j).abs());
                let tol = 1e-12 * want_j.abs().max(1.0);
                assert!(
                    (w[i][j] - want_j).abs() <= tol,
                    "W[{i}][{j}] = {}, want {want_j} (tolerance {tol:e})",
                    w[i][j]
                );
            }
        }

        // Wrong input, same comparison: a filterbank built with the wrong
        // corner frequency must fail that assertion by a wide margin.
        let wrong = mel_filter_bank(16000.0, 400, 128, 0.0, 7800.0);
        let worst_wrong = rows
            .iter()
            .map(|(key, want_row)| {
                let i: usize = key.parse().expect("row key");
                let want = f64s(want_row);
                want.iter()
                    .enumerate()
                    .map(|(j, &want_j)| (wrong[i][j] - want_j).abs())
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);

        println!(
            "mel omni: max|diff| {worst_row:e} (rows), {worst_sum:e} (row sums), \
             {worst_band:e} (band Hz), {worst_bin:e} (fft bin Hz); \
             wrong fmax 7800: max|diff| {worst_wrong:e} (tolerance 1e-12 relative)"
        );
        assert!(
            worst_wrong > 1e-4,
            "a filterbank built with the wrong fmax must not match: {worst_wrong:e}"
        );
    }

    /// The deterministic waveform used by the reference: LCG seed 0x12345678,
    /// `u = (seed>>>8)/2^24`, `x[i] = fround(0.3*sin(2*pi*220*i/sr) +
    /// 0.2*sin(2*pi*997*i/sr) + 0.05*(2u-1))`.
    fn fixture_wave(n: usize) -> Vec<f32> {
        const SR: f64 = 16000.0;
        let mut l = Lcg::new(0x1234_5678);
        (0..n)
            .map(|i| {
                let noise = l.next();
                let v = 0.3 * (2.0 * PI * 220.0 * i as f64 / SR).sin()
                    + 0.2 * (2.0 * PI * 997.0 * i as f64 / SR).sin()
                    + 0.05 * noise;
                v as f32
            })
            .collect()
    }

    #[test]
    fn log_mel_fixtures() {
        let fx = load("logmel_fixtures.json");
        let cases = fx["cases"].as_array().expect("cases");
        assert_eq!(cases.len(), 3, "fixture case count");
        let fe = FeatureExtractor::new(FeatureExtractorConfig::default());
        for case in cases {
            let name = case["name"].as_str().expect("name");
            let num_samples = obj_len(&case["numSamples"]);
            let bins = obj_len(&case["bins"]);
            let frames = obj_len(&case["frames"]);
            let wave = fixture_wave(num_samples);
            let got = fe.log_mel(&wave);
            assert_eq!(got.len(), bins, "{name}: bins");
            assert_eq!(got[0].len(), frames, "{name}: frames");

            let mut worst = 0.0f64;
            let mut check = |m: usize, t: usize, want: f64| {
                let d = (got[m][t] - want).abs();
                worst = worst.max(d);
                assert!(
                    d <= 1e-7,
                    "{name}: logmel[{m}][{t}] = {}, want {want} (|diff| {d:e} > 1e-7)",
                    got[m][t]
                );
            };
            if let Some(values) = case.get("values") {
                let values = f64s(values);
                for m in 0..bins {
                    for t in 0..frames {
                        check(m, t, values[m * frames + t]);
                    }
                }
            }
            for (row, m) in [("row0", 0usize), ("row127", 127)] {
                if let Some(row) = case.get(row) {
                    for (t, want) in f64s(row).into_iter().enumerate() {
                        check(m, t, want);
                    }
                }
            }
            for s in case["sampled"].as_array().into_iter().flatten() {
                check(
                    obj_len(&s["m"]),
                    obj_len(&s["t"]),
                    s["v"].as_f64().expect("v"),
                );
            }

            // Wrong input, same comparison: the same waveform shifted by one
            // sample. The tolerance only means something if this separates.
            let shifted: Vec<f32> = wave
                .iter()
                .copied()
                .skip(1)
                .chain(std::iter::once(0.0f32))
                .collect();
            let wrong = fe.log_mel(&shifted);
            let mut worst_wrong = 0.0f64;
            if let Some(values) = case.get("values") {
                let values = f64s(values);
                for m in 0..bins {
                    for t in 0..frames {
                        worst_wrong = worst_wrong.max((wrong[m][t] - values[m * frames + t]).abs());
                    }
                }
            } else {
                for (t, want) in f64s(&case["row0"]).into_iter().enumerate() {
                    worst_wrong = worst_wrong.max((wrong[0][t] - want).abs());
                }
            }
            println!(
                "logmel {name}: max|diff| {worst:e} (tolerance 1e-7); \
                 one-sample shift: max|diff| {worst_wrong:e}"
            );
            assert!(
                worst_wrong > 1e-3,
                "{name}: a one-sample shift must not match the fixture: {worst_wrong:e}"
            );
        }
    }

    #[test]
    fn log_mel_silence_is_floor() {
        let fe = FeatureExtractor::new(FeatureExtractorConfig::default());
        let got = fe.log_mel(&vec![0.0f32; 16000]);
        assert_eq!((got.len(), got[0].len()), (128, 99), "shape");
        // log10(0) -> -inf -> clamp(-12) -> (-12+4)/4 = -2 exactly
        for (m, row) in got.iter().enumerate() {
            for (t, &v) in row.iter().enumerate() {
                assert_eq!(v, -2.0, "silence logmel[{m}][{t}]");
            }
        }
    }
}
