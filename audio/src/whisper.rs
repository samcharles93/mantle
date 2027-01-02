//! Whisper log-mel front end used by MiniCPM-o 5.5.
//!
//! This is the `MiniCPMAAudioProcessor` / `WhisperFeatureExtractor` path, not
//! the LFM3 one: the waveform is padded or truncated to a fixed `n_samples`
//! buffer, analysed with a centred reflect STFT (`n_fft/2` samples reflected
//! on both ends), the last frame is dropped, and the Slaney mel spectrogram is
//! normalised with a dynamic `max - dynamic_range_db` clip or a fixed
//! `log_floor_db` floor.

use crate::fft::Plan;
use crate::mel::mel_filter_bank;
use crate::stft::hann_window;

/// Mirrors the audio feature-extractor fields of MiniCPM-o's
/// `preprocessor_config.json` / `processor_config.json.audio_processor`.
#[derive(Clone, Debug, PartialEq)]
pub struct WhisperFeatureConfig {
    pub feature_size: usize,
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_samples: usize,
    pub nb_max_frames: usize,
    pub dynamic_log_norm: bool,
    pub dynamic_range_db: f64,
    pub log_floor_db: f64,
    pub padding_value: f64,
}

/// Whisper log-mel feature extractor for MiniCPM-o.
pub struct WhisperFeatureExtractor {
    config: WhisperFeatureConfig,
    /// `[feature_size][n_fft / 2 + 1]`.
    mel_filters: Vec<Vec<f64>>,
    /// Periodic Hann window of length `n_fft`.
    window: Vec<f64>,
}

impl WhisperFeatureExtractor {
    /// Builds the extractor for `cfg`, precomputing the Slaney mel filterbank
    /// and the analysis window.
    pub fn new(cfg: WhisperFeatureConfig) -> Result<Self, String> {
        if cfg.feature_size == 0 {
            return Err("whisper feature extractor: feature_size must be non-zero".to_string());
        }
        if cfg.sampling_rate == 0 {
            return Err("whisper feature extractor: sampling_rate must be non-zero".to_string());
        }
        if cfg.n_fft == 0 {
            return Err("whisper feature extractor: n_fft must be non-zero".to_string());
        }
        if cfg.hop_length == 0 {
            return Err("whisper feature extractor: hop_length must be non-zero".to_string());
        }
        if cfg.n_samples == 0 {
            return Err("whisper feature extractor: n_samples must be non-zero".to_string());
        }
        if cfg.nb_max_frames == 0 {
            return Err("whisper feature extractor: nb_max_frames must be non-zero".to_string());
        }
        let sr = cfg.sampling_rate as f64;
        let mel_filters = mel_filter_bank(sr, cfg.n_fft, cfg.feature_size, 0.0, sr / 2.0);
        let window = hann_window(cfg.n_fft);
        Ok(Self {
            config: cfg,
            mel_filters,
            window,
        })
    }

    /// The configuration this extractor was built with.
    pub fn config(&self) -> &WhisperFeatureConfig {
        &self.config
    }

    /// Extracts the Whisper log-mel spectrogram for one clip.
    ///
    /// The clip is padded with `padding_value` or truncated to `n_samples`,
    /// analysed with [`whisper_stft_centered`], and its last STFT frame is
    /// dropped to match HF's `stft[..., :-1]`. Power is projected through the
    /// Slaney filterbank, `log10`-clamped at `1e-10`, clipped against either
    /// the full-spectrogram dynamic threshold (`max - dynamic_range_db`) or
    /// `log_floor_db`, then normalised as `(x + 4) / 4`. The returned matrix is
    /// `[feature_size][min(nb_max_frames, ceil(clip_len / hop_length))]`.
    pub fn log_mel(&self, waveform: &[f32]) -> Result<Vec<Vec<f64>>, String> {
        let cfg = &self.config;
        let original_len = waveform.len();

        let mut padded = vec![cfg.padding_value; cfg.n_samples];
        for (dst, &sample) in padded.iter_mut().zip(waveform) {
            *dst = f64::from(sample);
        }

        let spec = stft_centered_with_window(&padded, cfg.n_fft, cfg.hop_length, &self.window);
        let stft_frames = spec[0].len();
        // HF drops the last frame of the centred STFT; the spectrogram used
        // for dynamic normalisation spans the whole padded buffer, then the
        // result is sliced to the clip's own frame count below.
        let available_frames = stft_frames.saturating_sub(1);
        let full_frames = available_frames.min(cfg.nb_max_frames);
        let wanted_frames = whisper_feature_frames(original_len, cfg.hop_length)
            .min(cfg.nb_max_frames)
            .min(full_frames);

        let mut log_spec = vec![vec![0.0; full_frames]; cfg.feature_size];
        for (m, row) in log_spec.iter_mut().enumerate() {
            let filt = &self.mel_filters[m];
            for (t, value) in row.iter_mut().enumerate() {
                let mut energy = 0.0;
                for (k, &weight) in filt.iter().enumerate() {
                    let (re, im) = spec[k][t];
                    energy += weight * (re * re + im * im);
                }
                *value = if energy <= 1e-10 {
                    -10.0
                } else {
                    energy.log10()
                };
            }
        }

        if cfg.dynamic_log_norm {
            if full_frames > 0 {
                let max = log_spec
                    .iter()
                    .flatten()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let threshold = max - cfg.dynamic_range_db;
                for value in log_spec.iter_mut().flatten() {
                    *value = (*value).max(threshold);
                }
            }
        } else {
            for value in log_spec.iter_mut().flatten() {
                *value = (*value).max(cfg.log_floor_db);
            }
        }

        let mut out = vec![vec![0.0; wanted_frames]; cfg.feature_size];
        for (out_row, log_row) in out.iter_mut().zip(&log_spec) {
            for (dst, &value) in out_row.iter_mut().zip(&log_row[..wanted_frames]) {
                *dst = (value + 4.0) / 4.0;
            }
        }
        Ok(out)
    }
}

/// Centred STFT with `torch.stft(..., center=True, pad_mode="reflect")`
/// semantics: `n_fft / 2` samples are reflected on both ends of `waveform`
/// (`reflect` does not repeat the edge sample), each frame is windowed by the
/// periodic Hann window and transformed with an unnormalised forward FFT.
///
/// The result is `[n_fft / 2 + 1][frames]` of `(re, im)` pairs, where
/// `frames = 1 + (waveform.len() + 2 * (n_fft / 2) - n_fft) / hop_length`
/// (no frames if the padded input is shorter than `n_fft`). Callers that
/// follow the Whisper front end drop the final frame.
///
/// # Panics
///
/// Panics when `n_fft` or `hop_length` is 0.
pub fn whisper_stft_centered(
    waveform: &[f64],
    n_fft: usize,
    hop_length: usize,
) -> Vec<Vec<(f64, f64)>> {
    assert!(
        n_fft > 0 && hop_length > 0,
        "audio: centered STFT requires n_fft > 0 and hop_length > 0"
    );
    let window = hann_window(n_fft);
    stft_centered_with_window(waveform, n_fft, hop_length, &window)
}

/// Centred reflect STFT against a precomputed analysis window of length
/// `n_fft`, shared by [`whisper_stft_centered`] and
/// [`WhisperFeatureExtractor::log_mel`].
fn stft_centered_with_window(
    waveform: &[f64],
    n_fft: usize,
    hop_length: usize,
    window: &[f64],
) -> Vec<Vec<(f64, f64)>> {
    assert!(
        n_fft > 0 && hop_length > 0 && window.len() == n_fft,
        "audio: centered STFT requires n_fft > 0, hop_length > 0 and window.len() == n_fft"
    );
    let pad = n_fft / 2;
    let bins = n_fft / 2 + 1;
    let padded_len = waveform.len() + 2 * pad;
    let frames = if padded_len >= n_fft {
        1 + (padded_len - n_fft) / hop_length
    } else {
        0
    };
    let plan = Plan::new(n_fft);
    let mut spec = vec![vec![(0.0, 0.0); frames]; bins];
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    for t in 0..frames {
        let start = t * hop_length;
        for (i, (re_i, win_i)) in re.iter_mut().zip(window).enumerate() {
            let pos = start as isize + i as isize - pad as isize;
            *re_i = reflect_sample(waveform, pos) * win_i;
        }
        im.fill(0.0);
        plan.fft(&mut re, &mut im);
        for (k, bin) in spec.iter_mut().enumerate() {
            bin[t] = (re[k], im[k]);
        }
    }
    spec
}

/// Sample at `pos` with reflect padding: `pos = -1` maps to `1`, `pos = len`
/// maps to `len - 2`. Inputs shorter than the requested padding keep folding
/// through the reflection period, and degenerate empty/single-sample inputs
/// pad with zeros / the only sample.
fn reflect_sample(waveform: &[f64], pos: isize) -> f64 {
    let len = waveform.len();
    if len == 0 {
        return 0.0;
    }
    if len == 1 {
        return waveform[0];
    }
    let period = 2 * (len as isize - 1);
    let m = pos.rem_euclid(period);
    let idx = if m < len as isize { m } else { period - m };
    waveform[idx as usize]
}

/// `ceil(samples / hop_length)`: the mel-frame count for a clip of `samples`
/// samples (`(L + 159) / 160` for the default Whisper hop).
pub fn whisper_feature_frames(samples: usize, hop_length: usize) -> usize {
    samples.div_ceil(hop_length)
}

/// `(frames - 1) / 2 + 1 = ceil(frames / 2)`: output length of Whisper's
/// stride-2 second convolution (`0` frames in, `0` frames out).
pub fn whisper_conv_frames(frames: usize) -> usize {
    if frames == 0 { 0 } else { (frames - 1) / 2 + 1 }
}

/// `(T - pool_step) / pool_step + 1` where `T = whisper_conv_frames(frames)`,
/// or `0` when `T < pool_step`: the number of tokens emitted by
/// `AvgPool1d(pool_step, stride=pool_step)` over the convolved frames.
pub fn whisper_pooled_tokens(frames: usize, pool_step: usize) -> usize {
    let conv_frames = whisper_conv_frames(frames);
    if pool_step == 0 || conv_frames < pool_step {
        0
    } else {
        (conv_frames - pool_step) / pool_step + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::naive_dft;

    fn small_config() -> WhisperFeatureConfig {
        WhisperFeatureConfig {
            feature_size: 4,
            sampling_rate: 800,
            n_fft: 16,
            hop_length: 4,
            n_samples: 64,
            nb_max_frames: 16,
            dynamic_log_norm: true,
            dynamic_range_db: 8.0,
            log_floor_db: -10.0,
            padding_value: 0.0,
        }
    }

    #[test]
    fn whisper_frame_helpers() {
        for (samples, want) in [
            (0usize, 0usize),
            (1, 1),
            (159, 1),
            (160, 1),
            (161, 2),
            (16000, 100),
            (480000, 3000),
        ] {
            assert_eq!(
                whisper_feature_frames(samples, 160),
                want,
                "whisper_feature_frames({samples})"
            );
        }
        for (frames, want) in [
            (0usize, 0usize),
            (1, 1),
            (2, 1),
            (3, 2),
            (4, 2),
            (100, 50),
            (3000, 1500),
        ] {
            assert_eq!(
                whisper_conv_frames(frames),
                want,
                "whisper_conv_frames({frames})"
            );
        }
        // task-2 examples: 1 s -> N=100 -> T=50 -> 10 tokens;
        // 30 s -> N=3000 -> T=1500 -> 300 tokens.
        assert_eq!(whisper_pooled_tokens(100, 5), 10);
        assert_eq!(whisper_pooled_tokens(3000, 5), 300);
        assert_eq!(whisper_pooled_tokens(10, 5), 1);
        assert_eq!(whisper_pooled_tokens(9, 5), 1);
        assert_eq!(whisper_pooled_tokens(8, 5), 0);
        assert_eq!(whisper_pooled_tokens(0, 5), 0);
        assert_eq!(whisper_pooled_tokens(100, 0), 0);
    }

    #[test]
    fn whisper_stft_centered_matches_reflect_naive_dft() {
        let (n_fft, hop) = (8usize, 3usize);
        let x: Vec<f64> = (0..11).map(|i| i as f64 * 0.1 - 0.4).collect();
        let spec = whisper_stft_centered(&x, n_fft, hop);
        let pad = n_fft / 2;
        let padded_len = x.len() + 2 * pad;
        let frames = 1 + (padded_len - n_fft) / hop;
        assert_eq!(spec.len(), n_fft / 2 + 1, "bins");
        assert_eq!(spec[0].len(), frames, "frames");

        // Explicit reflect pad: [x[4], x[3], x[2], x[1], x[0], .., x[10], x[9], x[8], x[7]]
        let len = x.len() as isize;
        let period = 2 * (len - 1);
        let padded: Vec<f64> = (0..padded_len)
            .map(|i| {
                let pos = i as isize - pad as isize;
                let m = pos.rem_euclid(period);
                let idx = if m < len { m } else { period - m };
                x[idx as usize]
            })
            .collect();
        let w = hann_window(n_fft);
        for t in 0..frames {
            let frame_re: Vec<f64> = padded[t * hop..t * hop + n_fft]
                .iter()
                .zip(&w)
                .map(|(sample, weight)| sample * weight)
                .collect();
            let frame_im = vec![0.0; n_fft];
            let (want_re, want_im) = naive_dft(&frame_re, &frame_im);
            for (k, bin) in spec.iter().enumerate() {
                let (re, im) = bin[t];
                assert!(
                    (re - want_re[k]).abs() <= 1e-9 && (im - want_im[k]).abs() <= 1e-9,
                    "frame {t} bin {k} = ({re}, {im}), want ({}, {})",
                    want_re[k],
                    want_im[k]
                );
            }
        }
    }

    #[test]
    fn whisper_stft_centered_reflects_both_edges() {
        // n_fft=4 -> pad 2; waveform [1,2,3,4] reflects to [3,2,1,2,3,4,3,2],
        // so the first frame is windowed [3,2,1,2] and the last [3,4,3,2].
        let x = [1.0f64, 2.0, 3.0, 4.0];
        let spec = whisper_stft_centered(&x, 4, 2);
        assert_eq!((spec.len(), spec[0].len()), (3, 3), "bins x frames");
        let w = hann_window(4);
        let frame0: Vec<f64> = [x[2], x[1], x[0], x[1]]
            .iter()
            .zip(&w)
            .map(|(sample, weight)| sample * weight)
            .collect();
        let (want_re, _) = naive_dft(&frame0, &[0.0; 4]);
        let last_frame: Vec<f64> = [x[2], x[3], x[2], x[1]]
            .iter()
            .zip(&w)
            .map(|(sample, weight)| sample * weight)
            .collect();
        let (last_re, _) = naive_dft(&last_frame, &[0.0; 4]);
        for (k, ((bin, &want), &want_last)) in spec.iter().zip(&want_re).zip(&last_re).enumerate() {
            assert!(
                (bin[0].0 - want).abs() <= 1e-12,
                "first frame bin {k} re = {}, want {want}",
                bin[0].0
            );
            assert!(
                (bin[2].0 - want_last).abs() <= 1e-12,
                "last frame bin {k} re = {}, want {want_last}",
                bin[2].0
            );
        }
    }

    #[test]
    fn whisper_log_mel_shape_matches_clip_frames() {
        let cfg = small_config();
        let ex = WhisperFeatureExtractor::new(cfg.clone()).expect("valid config");
        assert_eq!(ex.config(), &cfg, "config round-trip");
        let wave: Vec<f32> = (0..80).map(|i| (i as f64 * 0.2).sin() as f32).collect();
        for (len, want_frames) in [
            (0usize, 0usize),
            (1, 1),
            (3, 1),
            (4, 1),
            (5, 2),
            (8, 2),
            (9, 3),
            (64, 16),
            (80, 16),
        ] {
            let out = ex.log_mel(&wave[..len]).expect("log_mel");
            assert_eq!(out.len(), cfg.feature_size, "len {len}: bins");
            assert_eq!(out[0].len(), want_frames, "len {len}: frames");
        }
    }

    #[test]
    fn whisper_log_mel_pads_or_truncates_to_n_samples() {
        let mut cfg = small_config();
        // Non-zero padding value proves padding uses padding_value rather than
        // zero-filling the remainder of the buffer.
        cfg.padding_value = 0.25;
        let ex = WhisperFeatureExtractor::new(cfg.clone()).expect("valid config");

        // 10 samples -> 3 frames; the buffer is padded with padding_value
        // (0.25), so it must equal a waveform explicitly padded to n_samples.
        let wave: Vec<f32> = (0..10).map(|i| ((i as f64) * 0.37).sin() as f32).collect();
        let short = ex.log_mel(&wave).expect("log_mel short");
        assert_eq!(short[0].len(), 3, "short frames");

        let mut padded: Vec<f32> = vec![cfg.padding_value as f32; cfg.n_samples];
        padded[..wave.len()].copy_from_slice(&wave);
        let full = ex.log_mel(&padded).expect("log_mel padded");
        assert_eq!(full[0].len(), 16, "padded frames");
        for m in 0..cfg.feature_size {
            for t in 0..3 {
                assert!(
                    (short[m][t] - full[m][t]).abs() <= 1e-15,
                    "short[{m}][{t}] = {}, padded = {}",
                    short[m][t],
                    full[m][t]
                );
            }
        }

        // 80 samples truncate to the 64-sample buffer, so the result must
        // equal the first 64 samples extracted on their own.
        let long: Vec<f32> = (0..80).map(|i| ((i as f64) * 0.11).cos() as f32).collect();
        let truncated = ex.log_mel(&long).expect("log_mel long");
        let clipped = ex.log_mel(&long[..cfg.n_samples]).expect("log_mel clipped");
        assert_eq!(truncated[0].len(), 16, "truncated frames");
        assert_eq!(truncated, clipped, "truncated to n_samples");
    }

    #[test]
    fn whisper_log_mel_dynamic_max_spans_full_padded_spectrogram() {
        // Impulse at the last sample of a 12-sample clip (wanted = 3 frames)
        // with n_fft=16, pad=8, hop=4. Frames containing the impulse use
        // window offsets 15, 11, 7 and 3 for frames 1..4, so its strongest
        // frame is frame 3, beyond the 3 frames the clip returns.
        let mut cfg = small_config();
        cfg.dynamic_range_db = 0.0;
        let ex = WhisperFeatureExtractor::new(cfg.clone()).expect("valid config");
        let mut wave = vec![0.0f32; 12];
        wave[11] = 1.0;
        let out = ex.log_mel(&wave).expect("log_mel");
        assert_eq!(out[0].len(), 3, "wanted frames");

        let window = hann_window(cfg.n_fft);
        let filters = mel_filter_bank(
            cfg.sampling_rate as f64,
            cfg.n_fft,
            cfg.feature_size,
            0.0,
            cfg.sampling_rate as f64 / 2.0,
        );
        // Every FFT bin of an impulse has power w[offset]^2, so the loudest
        // mel value is max_m(sum_k W[m][k]) * w[7]^2, in padded frame 3.
        let max_row_sum = filters
            .iter()
            .map(|row| row.iter().sum::<f64>())
            .fold(0.0, f64::max);
        let max_log = (max_row_sum * window[7] * window[7]).log10();
        let want = (max_log + 4.0) / 4.0;
        for (m, row) in out.iter().enumerate() {
            for (t, &v) in row.iter().enumerate() {
                assert!(
                    (v - want).abs() <= 1e-12,
                    "dynamic max must come from padded frame 3: [{m}][{t}] = {v}, want {want}"
                );
            }
        }
    }

    #[test]
    fn whisper_log_mel_silence_dynamic_and_fixed_floor() {
        let cfg = small_config();
        let ex = WhisperFeatureExtractor::new(cfg.clone()).expect("valid config");
        let out = ex.log_mel(&[0.0f32; 16]).expect("log_mel dynamic");
        assert_eq!((out.len(), out[0].len()), (4, 4), "shape");
        for row in &out {
            for &v in row {
                assert!(
                    (v - (-1.5)).abs() <= 1e-12,
                    "dynamic silence value = {v}, want -1.5 (log10(1e-10)=-10 -> (-10+4)/4)"
                );
            }
        }

        let mut fixed = cfg;
        fixed.dynamic_log_norm = false;
        fixed.log_floor_db = -3.0;
        let ex = WhisperFeatureExtractor::new(fixed).expect("valid config");
        let out = ex.log_mel(&[0.0f32; 16]).expect("log_mel fixed");
        for row in &out {
            for &v in row {
                assert!(
                    (v - 0.25).abs() <= 1e-12,
                    "fixed silence value = {v}, want 0.25 (-3 -> (-3+4)/4)"
                );
            }
        }
    }

    #[test]
    fn whisper_log_mel_dynamic_clip_threshold() {
        let mut cfg = small_config();
        cfg.dynamic_range_db = 0.0;
        let ex = WhisperFeatureExtractor::new(cfg).expect("valid config");
        let wave: Vec<f32> = (0..32).map(|i| ((i as f64) * 0.5).sin() as f32).collect();
        let out = ex.log_mel(&wave).expect("log_mel");
        let first = out[0][0];
        assert!(
            first > -1.5,
            "non-silent clip must exceed the -10 log floor: {first}"
        );
        for (m, row) in out.iter().enumerate() {
            for (t, &v) in row.iter().enumerate() {
                assert!(
                    (v - first).abs() <= 1e-12,
                    "dynamic range 0 must clamp all values to max: [{m}][{t}] = {v}, max {first}"
                );
            }
        }
    }

    #[test]
    fn whisper_feature_extractor_rejects_zero_fields() {
        let base = small_config();
        let cases = [
            (
                "feature_size",
                WhisperFeatureConfig {
                    feature_size: 0,
                    ..base.clone()
                },
            ),
            (
                "sampling_rate",
                WhisperFeatureConfig {
                    sampling_rate: 0,
                    ..base.clone()
                },
            ),
            (
                "n_fft",
                WhisperFeatureConfig {
                    n_fft: 0,
                    ..base.clone()
                },
            ),
            (
                "hop_length",
                WhisperFeatureConfig {
                    hop_length: 0,
                    ..base.clone()
                },
            ),
            (
                "n_samples",
                WhisperFeatureConfig {
                    n_samples: 0,
                    ..base.clone()
                },
            ),
            (
                "nb_max_frames",
                WhisperFeatureConfig {
                    nb_max_frames: 0,
                    ..base.clone()
                },
            ),
        ];
        for (field, cfg) in cases {
            assert!(
                WhisperFeatureExtractor::new(cfg).is_err(),
                "zero {field} must be rejected"
            );
        }
    }
}
