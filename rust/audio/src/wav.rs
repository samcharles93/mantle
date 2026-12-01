//! RIFF/WAVE reader, ported from `internal/audio/wav.go`.
//!
//! Supported codecs: 16-bit PCM (format tag 1) and 32-bit IEEE float (tag 3),
//! including their `WAVE_FORMAT_EXTENSIBLE` (0xFFFE) wrappers, whose real tag is
//! the first `u16` of the sub-format GUID. Mono passes through; stereo is
//! averaged. Any other codec, bit depth or channel count is rejected with a
//! descriptive error.

use std::fmt;

const FORMAT_PCM: u16 = 0x0001;
const FORMAT_IEEE_FLOAT: u16 = 0x0003;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Why a WAV file could not be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WavError {
    /// Fewer than the 12 bytes of the RIFF header.
    TooShort {
        len: usize,
    },
    /// `expected` names the marker field that did not match.
    BadMarker {
        expected: &'static str,
        found: [u8; 4],
    },
    /// A chunk header promises more payload than the file holds.
    TruncatedChunk {
        id: [u8; 4],
        size: u32,
        offset: usize,
        file_len: usize,
    },
    /// The `fmt ` payload is shorter than the fields it must carry.
    FmtTooShort {
        len: usize,
        need: usize,
    },
    /// `WAVE_FORMAT_EXTENSIBLE` with a sub-format this reader does not decode.
    UnsupportedExtensibleSubFormat(u16),
    /// The `fmt ` chunk declares a sampling rate of 0.
    ZeroSampleRate,
    MissingFmt,
    MissingData,
    /// A codec, bit depth or bit-depth/codec pairing that is not supported.
    UnsupportedCodec {
        format: u16,
        bits: u16,
    },
    UnsupportedChannels(u16),
    /// The data payload is not a whole number of frames.
    RaggedData {
        total: usize,
        frame_bytes: usize,
    },
}

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { len } => write!(
                f,
                "audio: not a RIFF/WAVE file: {len} bytes is shorter than the 12-byte header"
            ),
            Self::BadMarker { expected, found } => write!(
                f,
                "audio: not a {expected} file: got {:?}",
                String::from_utf8_lossy(found)
            ),
            Self::TruncatedChunk {
                id,
                size,
                offset,
                file_len,
            } => write!(
                f,
                "audio: truncated {:?} chunk: header promises {size} bytes at offset {offset}, file has {file_len}",
                String::from_utf8_lossy(id)
            ),
            Self::FmtTooShort { len, need } => write!(
                f,
                "audio: truncated fmt chunk: {len} bytes, need at least {need}"
            ),
            Self::UnsupportedExtensibleSubFormat(sub) => write!(
                f,
                "audio: unsupported extensible sub-format {sub} (only 16-bit PCM and 32-bit IEEE float are supported)"
            ),
            Self::ZeroSampleRate => f.write_str("audio: invalid sample rate 0"),
            Self::MissingFmt => f.write_str("audio: missing fmt chunk"),
            Self::MissingData => f.write_str("audio: missing data chunk"),
            Self::UnsupportedCodec { format, bits } => write!(
                f,
                "audio: unsupported codec: format {format} with {bits}-bit samples (only 16-bit PCM and 32-bit IEEE float are supported)"
            ),
            Self::UnsupportedChannels(n) => write!(
                f,
                "audio: unsupported channel count {n} (only mono and stereo are supported)"
            ),
            Self::RaggedData { total, frame_bytes } => write!(
                f,
                "audio: data chunk holds {total} bytes, not a whole number of {frame_bytes}-byte frames"
            ),
        }
    }
}

impl std::error::Error for WavError {}

/// Parses a RIFF/WAVE file and returns mono f32 samples in `[-1, 1]` together
/// with the file's sample rate.
///
/// Mono passes through; stereo is downmixed by averaging the channels. All
/// parsing is bounds-checked: malformed or truncated files return a
/// [`WavError`], never a panic.
pub fn decode_wav(data: &[u8]) -> Result<(Vec<f32>, usize), WavError> {
    if data.len() < 12 {
        return Err(WavError::TooShort { len: data.len() });
    }
    if &data[0..4] != b"RIFF" {
        return Err(WavError::BadMarker {
            expected: "RIFF",
            found: data[0..4].try_into().expect("4 bytes"),
        });
    }
    if &data[8..12] != b"WAVE" {
        return Err(WavError::BadMarker {
            expected: "WAVE",
            found: data[8..12].try_into().expect("4 bytes"),
        });
    }

    let mut format = 0u16;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut sample_rate = 0usize;
    let mut have_fmt = false;
    let mut data_parts: Vec<&[u8]> = Vec::new();
    let mut off = 12;
    while off + 8 <= data.len() {
        let id: [u8; 4] = data[off..off + 4].try_into().expect("4 bytes");
        let size = u32::from_le_bytes(data[off + 4..off + 8].try_into().expect("4 bytes"));
        let payload_start = off + 8;
        // overflow-safe payload end: size is u32, payload_start is usize
        if payload_start as u64 + u64::from(size) > data.len() as u64 {
            return Err(WavError::TruncatedChunk {
                id,
                size,
                offset: payload_start,
                file_len: data.len(),
            });
        }
        let payload = &data[payload_start..payload_start + size as usize];
        match &id {
            b"fmt " => {
                let fmt = parse_fmt_chunk(payload)?;
                format = fmt.format;
                channels = fmt.channels;
                bits = fmt.bits;
                sample_rate = fmt.sample_rate as usize;
                have_fmt = true;
            }
            b"data" => data_parts.push(payload),
            _ => {}
        }
        // chunks are word-aligned: odd sizes carry one pad byte
        off = payload_start + size as usize + (size & 1) as usize;
    }
    if !have_fmt {
        return Err(WavError::MissingFmt);
    }
    if data_parts.is_empty() {
        return Err(WavError::MissingData);
    }

    match format {
        FORMAT_PCM => {
            if bits != 16 {
                return Err(WavError::UnsupportedCodec { format, bits });
            }
        }
        FORMAT_IEEE_FLOAT => {
            if bits != 32 {
                return Err(WavError::UnsupportedCodec { format, bits });
            }
        }
        _ => return Err(WavError::UnsupportedCodec { format, bits }),
    }
    if channels != 1 && channels != 2 {
        return Err(WavError::UnsupportedChannels(channels));
    }

    let total: usize = data_parts.iter().map(|p| p.len()).sum();
    let frame_bytes = channels as usize * bits as usize / 8;
    if !total.is_multiple_of(frame_bytes) {
        return Err(WavError::RaggedData { total, frame_bytes });
    }
    let mut samples = Vec::with_capacity(total / frame_bytes);
    for p in data_parts {
        for frame in p.chunks_exact(frame_bytes) {
            samples.push(match (format, channels) {
                (FORMAT_PCM, 1) => f32::from(i16::from_le_bytes([frame[0], frame[1]])) / 32768.0,
                // Sum before scale: full-scale L+R in i32 cannot overflow.
                (FORMAT_PCM, _) => {
                    let l = i32::from(i16::from_le_bytes([frame[0], frame[1]]));
                    let r = i32::from(i16::from_le_bytes([frame[2], frame[3]]));
                    (l + r) as f32 / (2.0 * 32768.0)
                }
                (_, 1) => f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]),
                (_, _) => {
                    let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                    let r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
                    (l + r) / 2.0
                }
            });
        }
    }
    Ok((samples, sample_rate))
}

struct FmtChunk {
    format: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
}

/// Decodes a `fmt ` payload, accepting the plain 16/18-byte form and
/// `WAVE_FORMAT_EXTENSIBLE` (0xFFFE), whose sub-format GUID starts with the real
/// format tag.
fn parse_fmt_chunk(p: &[u8]) -> Result<FmtChunk, WavError> {
    if p.len() < 16 {
        return Err(WavError::FmtTooShort {
            len: p.len(),
            need: 16,
        });
    }
    let mut out = FmtChunk {
        format: u16::from_le_bytes([p[0], p[1]]),
        channels: u16::from_le_bytes([p[2], p[3]]),
        sample_rate: u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
        bits: u16::from_le_bytes([p[14], p[15]]),
    };
    if out.format == FORMAT_EXTENSIBLE {
        // cbSize(2) validBits(2) channelMask(4) subFormat GUID(16)
        if p.len() < 40 {
            return Err(WavError::FmtTooShort {
                len: p.len(),
                need: 40,
            });
        }
        let sub = u16::from_le_bytes([p[24], p[25]]);
        match sub {
            FORMAT_PCM | FORMAT_IEEE_FLOAT => out.format = sub,
            _ => return Err(WavError::UnsupportedExtensibleSubFormat(sub)),
        }
    }
    if out.sample_rate == 0 {
        return Err(WavError::ZeroSampleRate);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assembles a RIFF/WAVE file the way common writers do, including an
    /// optional odd-sized junk chunk before `data` to exercise chunk padding.
    fn build_wav(
        format: u16,
        channels: u16,
        sample_rate: u32,
        bits: u16,
        payload: &[u8],
        junk_odd: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&0u32.to_le_bytes()); // patched once the length is known
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        let block_align = channels * bits / 8;
        let mut fmt = [0u8; 16];
        fmt[0..2].copy_from_slice(&format.to_le_bytes());
        fmt[2..4].copy_from_slice(&channels.to_le_bytes());
        fmt[4..8].copy_from_slice(&sample_rate.to_le_bytes());
        fmt[8..12].copy_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        fmt[12..14].copy_from_slice(&block_align.to_le_bytes());
        fmt[14..16].copy_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(&fmt);
        if junk_odd {
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&[b'a', b'b', b'c', 0]); // 3 payload bytes + 1 pad
        }
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        let riff_size = (out.len() - 8) as u32;
        out[4..8].copy_from_slice(&riff_size.to_le_bytes());
        out
    }

    fn pcm16_payload(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn float32_payload(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn decode_wav_pcm16_mono() {
        let raw = build_wav(
            1,
            1,
            16000,
            16,
            &pcm16_payload(&[0, 16384, -16384, 32767, -32768]),
            false,
        );
        let (samples, sr) = decode_wav(&raw).expect("decode");
        assert_eq!(sr, 16000);
        let want = [0.0, 0.5, -0.5, 32767.0 / 32768.0, -1.0];
        assert_eq!(samples.len(), want.len(), "sample count");
        for (i, (got, want)) in samples.iter().zip(want).enumerate() {
            assert_eq!(*got, want, "sample {i}");
        }
    }

    #[test]
    fn decode_wav_pcm16_stereo_downmix() {
        // interleaved L,R pairs: (32767, 0), (-32768, 0) -> mono (l+r)/2
        let raw = build_wav(
            1,
            2,
            44100,
            16,
            &pcm16_payload(&[32767, 0, -32768, 0]),
            false,
        );
        let (samples, sr) = decode_wav(&raw).expect("decode");
        assert_eq!(sr, 44100);
        assert_eq!(samples, vec![32767.0 / 65536.0, -0.5]);
    }

    #[test]
    fn decode_wav_float32() {
        for channels in [1u16, 2] {
            let payload = if channels == 1 {
                float32_payload(&[0.25, -0.75, 1.0])
            } else {
                float32_payload(&[0.5, -0.5, -1.0, 1.0]) // L,R,L,R -> 0, 0
            };
            let raw = build_wav(3, channels, 24000, 32, &payload, false);
            let (samples, sr) = decode_wav(&raw).expect("decode");
            assert_eq!(sr, 24000, "channels {channels}");
            if channels == 1 {
                assert_eq!(samples, vec![0.25, -0.75, 1.0]);
            } else {
                assert_eq!(samples, vec![0.0, 0.0], "stereo float downmix");
            }
        }
    }

    #[test]
    fn decode_wav_skips_odd_junk_chunk() {
        let raw = build_wav(1, 1, 16000, 16, &pcm16_payload(&[16384]), true);
        let (samples, _) = decode_wav(&raw).expect("decode");
        assert_eq!(samples, vec![0.5]);
    }

    #[test]
    fn decode_wav_extensible_subformat() {
        // WAVE_FORMAT_EXTENSIBLE (0xFFFE): the real tag lives in the first u16
        // of the sub-format GUID at payload offset 24. Go accepts the wrapper
        // but never tests it, so this is the only coverage of that branch.
        fn extensible(sub: u16, channels: u16, rate: u32, bits: u16, payload: &[u8]) -> Vec<u8> {
            let mut fmt = Vec::new();
            fmt.extend_from_slice(&FORMAT_EXTENSIBLE.to_le_bytes());
            fmt.extend_from_slice(&channels.to_le_bytes());
            fmt.extend_from_slice(&rate.to_le_bytes());
            let block_align = channels * bits / 8;
            fmt.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
            fmt.extend_from_slice(&block_align.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&22u16.to_le_bytes()); // cbSize
            fmt.extend_from_slice(&bits.to_le_bytes()); // valid bits
            fmt.extend_from_slice(&0u32.to_le_bytes()); // channel mask
            fmt.extend_from_slice(&sub.to_le_bytes());
            fmt.extend_from_slice(&[0u8; 14]); // rest of the GUID
            assert_eq!(fmt.len(), 40, "extensible fmt payload size");

            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&0u32.to_le_bytes()); // patched once the length is known
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(b"fmt ");
            out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
            out.extend_from_slice(&fmt);
            out.extend_from_slice(b"data");
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(payload);
            let riff_size = (out.len() - 8) as u32;
            out[4..8].copy_from_slice(&riff_size.to_le_bytes());
            out
        }

        let raw = extensible(FORMAT_PCM, 1, 16000, 16, &pcm16_payload(&[16384]));
        let (samples, sr) = decode_wav(&raw).expect("extensible PCM16");
        assert_eq!((samples, sr), (vec![0.5], 16000));

        let raw = extensible(
            FORMAT_IEEE_FLOAT,
            2,
            24000,
            32,
            &float32_payload(&[0.5, -0.5]),
        );
        let (samples, sr) = decode_wav(&raw).expect("extensible float32");
        assert_eq!((samples, sr), (vec![0.0], 24000));

        let raw = extensible(0x0006, 1, 8000, 8, &[0x55]);
        assert_eq!(
            decode_wav(&raw),
            Err(WavError::UnsupportedExtensibleSubFormat(0x0006))
        );

        // A truncated extensible payload must be reported, not sliced.
        let mut short = extensible(FORMAT_PCM, 1, 16000, 16, &pcm16_payload(&[0]));
        short.truncate(12 + 8 + 30); // cut inside the fmt payload
        short[16..20].copy_from_slice(&30u32.to_le_bytes());
        assert_eq!(
            decode_wav(&short),
            Err(WavError::FmtTooShort { len: 30, need: 40 })
        );
    }

    #[test]
    fn decode_wav_errors() {
        let good = build_wav(1, 1, 16000, 16, &pcm16_payload(&[0]), false);
        let truncated_data = &good[..good.len() - 1]; // data promises 2 bytes, 1 present
        let mut bad_wave = good.clone();
        bad_wave[8..12].copy_from_slice(b"WAVX");
        let mut bad_riff = good.clone();
        bad_riff[0..4].copy_from_slice(b"RIFX");
        let cases: [(&str, Vec<u8>); 15] = [
            ("empty", Vec::new()),
            ("short header", b"RIFF".to_vec()),
            ("bad riff magic", bad_riff),
            ("bad wave magic", bad_wave),
            ("truncated fmt", good[..16].to_vec()),
            ("truncated data", truncated_data.to_vec()),
            ("alaw codec", build_wav(6, 1, 8000, 8, &[0x55], false)),
            ("mp3 codec", build_wav(85, 1, 44100, 0, &[], false)),
            ("pcm 8-bit", build_wav(1, 1, 16000, 8, &[128], false)),
            ("pcm 24-bit", build_wav(1, 1, 16000, 24, &[0, 0, 0], false)),
            ("float64", build_wav(3, 1, 16000, 64, &[0; 8], false)),
            ("three channels", build_wav(1, 3, 16000, 16, &[0; 6], false)),
            ("zero channels", build_wav(1, 0, 16000, 16, &[], false)),
            ("zero sample rate", build_wav(1, 1, 0, 16, &pcm16_payload(&[0]), false)),
            (
                "no data chunk",
                b"RIFF\x14\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00".to_vec(),
            ),
        ];

        for (name, data) in cases {
            let got = decode_wav(&data);
            assert!(
                got.is_err(),
                "{name}: decode succeeded with {:?}, want an error",
                got.map(|(s, sr)| (s.len(), sr))
            );
        }
    }

    #[test]
    fn decode_wav_round_trip_pcm16() {
        // float -> pcm16 -> wav -> decode stays within half a quantization step.
        let want: Vec<f32> = (0..1000)
            .map(|i| (i as f64 / 37.0).sin() as f32 * 0.9)
            .collect();
        let payload: Vec<u8> = want
            .iter()
            .flat_map(|&v| {
                let q = (f64::from(v) * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                q.to_le_bytes()
            })
            .collect();
        let raw = build_wav(1, 1, 16000, 16, &payload, false);
        let (got, _) = decode_wav(&raw).expect("decode");
        assert_eq!(got.len(), want.len(), "sample count");
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                f64::from(got - want).abs() <= 1.0 / 32768.0 + 1e-7,
                "sample {i}: got {got}, want {want}"
            );
        }
    }

    /// Pins the overflow guard: a chunk whose declared size is near 2^32 (e.g.
    /// 0xFFFFFFFF) must be rejected as truncated via the u64 bounds check,
    /// never panic or allocate.
    #[test]
    fn decode_wav_huge_chunk_size() {
        fn with_chunk_size(id: &[u8; 4], size: u32) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(
                &(4u32.wrapping_add(8 + 16 + 8).wrapping_add(size)).to_le_bytes(),
            );
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(b"fmt ");
            out.extend_from_slice(&16u32.to_le_bytes());
            let mut fmt = [0u8; 16];
            fmt[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
            fmt[2..4].copy_from_slice(&1u16.to_le_bytes()); // mono
            fmt[4..8].copy_from_slice(&16000u32.to_le_bytes());
            fmt[8..12].copy_from_slice(&32000u32.to_le_bytes());
            fmt[12..14].copy_from_slice(&2u16.to_le_bytes());
            fmt[14..16].copy_from_slice(&16u16.to_le_bytes());
            out.extend_from_slice(&fmt);
            out.extend_from_slice(id);
            out.extend_from_slice(&size.to_le_bytes());
            out // no payload follows
        }

        let cases = [
            (
                "data size 0xFFFFFFFF",
                with_chunk_size(b"data", 0xFFFF_FFFF),
            ),
            (
                "data size 0x80000000",
                with_chunk_size(b"data", 0x8000_0000),
            ),
            (
                "data size 0x7FFFFFFF",
                with_chunk_size(b"data", 0x7FFF_FFFF),
            ),
            ("fmt size 0xFFFFFFFF", with_chunk_size(b"fmt ", 0xFFFF_FFFF)),
        ];
        for (name, data) in cases {
            match decode_wav(&data) {
                Err(WavError::TruncatedChunk { .. }) => {}
                other => panic!("{name}: expected a truncated-chunk error, got {other:?}"),
            }
        }
    }
}
