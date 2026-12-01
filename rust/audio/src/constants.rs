//! Canonical LFM3-Omni-2B processor constants and the feature extractor
//! configuration, ported from `internal/audio/constants.go`.
//!
//! Input speech front end (`processor_config.json` `feature_extractor`):
//! sampling rate 16000, n_fft 400, win_length 400, hop_length 160, 128 mel
//! bins, log floor -12, normalisation `(x+4)/4`, encoder_stride 8 ->
//! `ceil(frames/8)` audio tokens per clip, nominally 16000/160/8 = 12.5 tokens
//! per second of audio.
//!
//! The codec and FSQ constants of the same Go file are not ported: speech
//! output is out of scope for the cutover.

/// Input speech sampling rate (Hz).
pub const SAMPLE_RATE: usize = 16000;
/// STFT size of the mel front end (2^4 * 5^2).
pub const N_FFT: usize = 400;
/// Analysis window length (equal to `N_FFT`).
pub const WIN_LENGTH: usize = 400;
/// STFT hop (100 frames per second).
pub const HOP_LENGTH: usize = 160;
/// Mel filterbank bins.
pub const NUM_MEL_BINS: usize = 128;
/// `clamp(min=log_floor)` applied to `log10(mel)`.
pub const LOG_FLOOR: f64 = -12.0;
/// Normalisation numerator offset: `(x + offset) / divisor`.
pub const NORMALIZATION_OFFSET: f64 = 4.0;
/// Normalisation divisor.
pub const NORMALIZATION_DIVISOR: f64 = 4.0;
/// Mel frames per audio-encoder token.
pub const ENCODER_STRIDE: usize = 8;

/// Mirrors the `feature_extractor` block of `processor_config.json`
/// (`Lfm3OmniFeatureExtractor`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureExtractorConfig {
    pub feature_size: usize,
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub log_floor: f64,
    pub normalization_offset: f64,
    pub normalization_divisor: f64,
    pub encoder_stride: usize,
    pub padding_value: f64,
}

impl Default for FeatureExtractorConfig {
    /// The LFM3-Omni-2B feature extractor configuration
    /// (`DefaultFeatureExtractorConfig` in Go).
    fn default() -> Self {
        Self {
            feature_size: NUM_MEL_BINS,
            sampling_rate: SAMPLE_RATE,
            n_fft: N_FFT,
            hop_length: HOP_LENGTH,
            win_length: WIN_LENGTH,
            log_floor: LOG_FLOOR,
            normalization_offset: NORMALIZATION_OFFSET,
            normalization_divisor: NORMALIZATION_DIVISOR,
            encoder_stride: ENCODER_STRIDE,
            padding_value: 0.0,
        }
    }
}

impl FeatureExtractorConfig {
    /// `feature_extraction_lfm3_omni.py:43-45`: right-pad a clip so its length
    /// covers a whole number of frames (at least one `n_fft` window). The
    /// Python expression `num_samples + (-(num_samples - n_fft) % hop_length)`
    /// uses floor modulo, i.e. the excess above `n_fft` is rounded up to a
    /// whole hop.
    pub fn pad_length(&self, num_samples: usize) -> usize {
        if num_samples < self.n_fft {
            return self.n_fft;
        }
        let excess = num_samples - self.n_fft;
        num_samples + (self.hop_length - excess % self.hop_length) % self.hop_length
    }

    /// `feature_extraction_lfm3_omni.py:47-49`: number of STFT frames of the
    /// right-padded clip, `1 + (padded - n_fft) / hop`.
    pub fn num_frames(&self, num_samples: usize) -> usize {
        1 + (self.pad_length(num_samples) - self.n_fft) / self.hop_length
    }

    /// `feature_extraction_lfm3_omni.py:78-79`: `ceil(num_frames /
    /// encoder_stride)`.
    pub fn num_encoder_tokens(&self, num_frames: usize) -> usize {
        num_frames.div_ceil(self.encoder_stride)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_constants() {
        assert_eq!(SAMPLE_RATE, 16000, "sample rate");
        assert_eq!(N_FFT, 400, "n_fft");
        assert_eq!(WIN_LENGTH, 400, "win_length");
        assert_eq!(HOP_LENGTH, 160, "hop_length");
        assert_eq!(NUM_MEL_BINS, 128, "num mel bins");
        assert_eq!(LOG_FLOOR, -12.0, "log floor");
        assert_eq!(NORMALIZATION_OFFSET, 4.0, "normalisation offset");
        assert_eq!(NORMALIZATION_DIVISOR, 4.0, "normalisation divisor");
        assert_eq!(ENCODER_STRIDE, 8, "encoder stride");
    }

    #[test]
    fn default_feature_extractor_config() {
        let cfg = FeatureExtractorConfig::default();
        assert_eq!(cfg.sampling_rate, SAMPLE_RATE);
        assert_eq!(cfg.n_fft, N_FFT);
        assert_eq!(cfg.win_length, WIN_LENGTH);
        assert_eq!(cfg.hop_length, HOP_LENGTH);
        assert_eq!(cfg.feature_size, NUM_MEL_BINS);
        assert_eq!(cfg.log_floor, LOG_FLOOR);
        assert_eq!(cfg.normalization_offset, NORMALIZATION_OFFSET);
        assert_eq!(cfg.normalization_divisor, NORMALIZATION_DIVISOR);
        assert_eq!(cfg.encoder_stride, ENCODER_STRIDE);
        assert_eq!(cfg.padding_value, 0.0);
    }

    #[test]
    fn frame_and_token_math() {
        let cfg = FeatureExtractorConfig::default();
        // pad_length / num_frames of feature_extraction_lfm3_omni.py:43-49.
        assert_eq!(cfg.pad_length(399), 400);
        assert_eq!(cfg.pad_length(400), 400);
        // 16000 samples: Python floor-mod pads the excess 15600 up by 80 to
        // 16080; frames = 1 + (16080-400)/160 = 99.
        assert_eq!(cfg.pad_length(16000), 16080);
        assert_eq!(cfg.num_frames(16000), 99);
        assert_eq!(cfg.num_frames(400), 1);
        // num_encoder_tokens = ceil(frames / encoder_stride) (line 78-79): 100
        // frames/s at hop 160 over stride 8 = 12.5 audio tokens per second.
        for (frames, want) in [
            (0usize, 0usize),
            (1, 1),
            (8, 1),
            (9, 2),
            (97, 13),
            (98, 13),
            (99, 13),
            (100, 13),
            (800, 100),
        ] {
            assert_eq!(
                cfg.num_encoder_tokens(frames),
                want,
                "num_encoder_tokens({frames})"
            );
        }
    }
}
