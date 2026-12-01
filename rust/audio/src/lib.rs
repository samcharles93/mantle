//! LFM3-Omni-2B audio front end, ported from the Go `internal/audio` package.
//!
//! This is the input speech path only: a RIFF/WAVE reader, a mixed-radix FFT
//! with `torch.stft(center=false)` semantics, the Slaney mel filterbank, and
//! the log-mel front end of `Lfm3OmniFeatureExtractor`. Speech *output* (the
//! LiquidCodec FSQ quantiser, `fsq.go`, and `CodecConfig`) is not ported: Go
//! has constants and a quantiser but no decoder, so it is not parity work.
//!
//! Reference points (HuggingFace LiquidAI/LFM3-Omni-2B):
//!
//! - `processor_config.json` `feature_extractor` block (16 kHz, n_fft/win 400,
//!   hop 160, 128 mel bins, log floor -12, (x+4)/4, encoder_stride 8)
//! - `feature_extraction_lfm3_omni.py:65-95` (`_log_mel`)
//!
//! Fixtures live in `testdata/`, copied from the Go tree before it was removed:
//! `logmel_fixtures.json`, `mel_filters_omni.json` and `mel_filters_small.json`.
//! They were produced by an independent reference implementation, so the tests
//! that read them compare this port against something other than itself.
//!
//! # Where f64 ends and f32 begins
//!
//! The Go path is f64 through the whole front end and hands f32 to the model
//! deliberately, and the split is kept here:
//!
//! - [`decode_wav`] returns `Vec<f32>`, matching Go's `DecodeWAV`. PCM samples
//!   are quantised to 16 bits and float WAVs are f32 on disk, so nothing is
//!   lost: the storage format is the precision.
//! - From there everything is f64: [`log_mel`](FeatureExtractor::log_mel)
//!   widens each sample once, and the window, FFT, power spectrum, mel
//!   projection, `log10` and normalisation all run in f64. Its output is
//!   `Vec<Vec<f64>>`.
//! - The model tower takes over at f32: `downsample` in
//!   `internal/backend/simd/audio_lfm3omni.go` casts each log-mel value to f32 as
//!   it copies it into the first convolution's input. That cast is the tower's,
//!   not this crate's. Narrowing earlier changes the fixture values and looks
//!   like a front-end bug.
//!
//! # Behaviour kept from the Go reader and front end
//!
//! - WAV accepts only fmt tag 1 (16-bit PCM) and tag 3 (32-bit IEEE float).
//!   `WAVE_FORMAT_EXTENSIBLE` (0xFFFE) is accepted by reading the real tag out
//!   of the first `u16` of its sub-format GUID; any other sub-format, bit
//!   depth or channel count is an error, not a fallback.
//! - RIFF chunks are word-aligned: an odd-sized chunk payload carries one pad
//!   byte that is skipped, not decoded.
//! - Stereo is averaged, and that is the only downmix: PCM16 gives
//!   `(i32(l) + i32(r)) / 65536` (sum before scale, so full-scale L+R cannot
//!   clip), float32 gives `(l + r) / 2`.
//! - Every chunk payload is bounds-checked against the file length with a u64
//!   comparison before it is sliced, so a declared size of `0xFFFFFFFF` is
//!   reported as truncated rather than reached through `int` overflow or used
//!   to allocate. Malformed files return [`WavError`] and never panic.
//! - Several `data` chunks are concatenated. A frame that straddles a chunk
//!   boundary is dropped, which is what Go's per-chunk frame loop does.
//! - Silence is not an error case: `log10(0)` is -inf, clamps to the log floor
//!   -12, and normalises to exactly -2.0. An all-zero clip is a valid input.
//!
//! The periodic Hann window divides by `n`, not `n-1` (`torch.hann_window`
//! defaults to `periodic=True`), and `torch.stft` pads a short window to
//! `n_fft` from the left, not the right.

mod constants;
mod fft;
mod mel;
mod stft;
#[cfg(test)]
mod test_support;
mod wav;

pub use constants::{
    ENCODER_STRIDE, FeatureExtractorConfig, HOP_LENGTH, LOG_FLOOR, N_FFT, NORMALIZATION_DIVISOR,
    NORMALIZATION_OFFSET, NUM_MEL_BINS, SAMPLE_RATE, WIN_LENGTH,
};
pub use fft::{Plan, fft, ifft};
pub use mel::{
    FeatureExtractor, fft_frequencies, hz_to_mel, mel_filter_bank, mel_frequencies, mel_to_hz,
};
pub use stft::{hann_window, stft};
pub use wav::{WavError, decode_wav};
