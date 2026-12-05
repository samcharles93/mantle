//! Section 0x0107: an audio model's speech codec directory.

use crate::error::{McfError, Result};
use crate::le;

/// `"ATK1"` in little-endian byte order.
pub const AUDIO_TOKENIZER_MAGIC: u32 = 0x314B_5441;
/// Payload version understood by this crate.
pub const AUDIO_TOKENIZER_VERSION: u32 = 1;
/// Fixed payload header size.
pub const AUDIO_TOKENIZER_HEADER_SIZE: usize = 24;

/// Borrowed halves of a decoded audio tokenizer payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedAudioTokenizer<'a> {
    pub config_json: &'a [u8],
    pub safetensors: &'a [u8],
}

/// Owned halves of a decoded audio tokenizer payload, used when the container
/// bytes are not resident (see [`crate::File::audio_tokenizer_payload`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioTokenizerPayload {
    pub config_json: Vec<u8>,
    pub safetensors: Vec<u8>,
}

impl DecodedAudioTokenizer<'_> {
    pub fn to_owned_payload(&self) -> AudioTokenizerPayload {
        AudioTokenizerPayload {
            config_json: self.config_json.to_vec(),
            safetensors: self.safetensors.to_vec(),
        }
    }
}

/// Packs the codec's `config.json` and `model.safetensors` into one payload.
pub fn encode_audio_tokenizer_section(config_json: &[u8], safetensors: &[u8]) -> Vec<u8> {
    let total = AUDIO_TOKENIZER_HEADER_SIZE + config_json.len() + safetensors.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&AUDIO_TOKENIZER_MAGIC.to_le_bytes());
    out.extend_from_slice(&AUDIO_TOKENIZER_VERSION.to_le_bytes());
    out.extend_from_slice(&(config_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&(safetensors.len() as u64).to_le_bytes());
    out.extend_from_slice(config_json);
    out.extend_from_slice(safetensors);
    out
}

/// Parses a section 0x0107 payload. All sizes are bounds-checked with
/// overflow-safe arithmetic.
pub fn decode_audio_tokenizer_section(data: &[u8]) -> Result<DecodedAudioTokenizer<'_>> {
    if data.len() < AUDIO_TOKENIZER_HEADER_SIZE {
        return Err(McfError::AudioTokenizer(format!(
            "audio_tokenizer: section payload {} bytes, need at least {}",
            data.len(),
            AUDIO_TOKENIZER_HEADER_SIZE
        )));
    }
    let magic = le::u32_at(data, 0)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: truncated header".into()))?;
    if magic != AUDIO_TOKENIZER_MAGIC {
        return Err(McfError::AudioTokenizer(format!(
            "audio_tokenizer: bad magic {magic:#x}, want {AUDIO_TOKENIZER_MAGIC:#x}"
        )));
    }
    let version = le::u32_at(data, 4)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: truncated header".into()))?;
    if version != AUDIO_TOKENIZER_VERSION {
        return Err(McfError::AudioTokenizer(format!(
            "audio_tokenizer: unsupported payload version {version} (want {AUDIO_TOKENIZER_VERSION})"
        )));
    }
    let config_size = le::u64_at(data, 8)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: truncated header".into()))?;
    let safetensors_size = le::u64_at(data, 16)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: truncated header".into()))?;

    let payload_len = data.len() as u64;
    if config_size > payload_len || safetensors_size > payload_len {
        return Err(McfError::AudioTokenizer(format!(
            "audio_tokenizer: declared sizes ({config_size}, {safetensors_size}) exceed payload {payload_len} bytes"
        )));
    }
    let total = (AUDIO_TOKENIZER_HEADER_SIZE as u64)
        .checked_add(config_size)
        .and_then(|value| value.checked_add(safetensors_size))
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: size fields overflow".into()))?;
    if total > payload_len {
        return Err(McfError::AudioTokenizer(format!(
            "audio_tokenizer: payload truncated: header + {config_size} + {safetensors_size} bytes exceeds {payload_len}"
        )));
    }
    if total != payload_len {
        return Err(McfError::AudioTokenizer(format!(
            "audio_tokenizer: payload has {} trailing bytes",
            payload_len - total
        )));
    }

    let body = data
        .get(AUDIO_TOKENIZER_HEADER_SIZE..)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: truncated header".into()))?;
    let config_len = usize::try_from(config_size)
        .map_err(|_| McfError::AudioTokenizer("audio_tokenizer: config too large".into()))?;
    let safetensors_len = usize::try_from(safetensors_size)
        .map_err(|_| McfError::AudioTokenizer("audio_tokenizer: safetensors too large".into()))?;
    let config_json = body
        .get(..config_len)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: truncated config".into()))?;
    let st_end = config_len
        .checked_add(safetensors_len)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: size fields overflow".into()))?;
    let safetensors = body
        .get(config_len..st_end)
        .ok_or_else(|| McfError::AudioTokenizer("audio_tokenizer: truncated safetensors".into()))?;

    Ok(DecodedAudioTokenizer {
        config_json,
        safetensors,
    })
}
