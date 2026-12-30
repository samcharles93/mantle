//! Section directory records and known section types.

use std::fmt;

use crate::error::{McfError, Result};
use crate::le;

/// Fixed on-disk size of a section directory entry.
pub const SECTION_SIZE: usize = 24;

/// Section type identifier. Unknown types are preserved and tolerated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SectionType(pub u32);

impl SectionType {
    pub const MODEL_INFO: Self = Self(0x0001);
    pub const QUANT_INFO: Self = Self(0x0002);
    pub const TENSOR_INDEX: Self = Self(0x0003);
    pub const TENSOR_DATA: Self = Self(0x0004);
    pub const SPLIT_MANIFEST: Self = Self(0x0005);

    pub const HF_CONFIG_JSON: Self = Self(0x0100);
    pub const HF_GENERATION_CONFIG_JSON: Self = Self(0x0101);
    pub const TOKENIZER_JSON: Self = Self(0x0102);
    pub const TOKENIZER_CONFIG_JSON: Self = Self(0x0103);
    pub const VOCAB_JSON: Self = Self(0x0104);
    pub const MERGES_TXT: Self = Self(0x0105);
    pub const PROCESSOR_CONFIG_JSON: Self = Self(0x0106);
    pub const AUDIO_TOKENIZER: Self = Self(0x0107);
    pub const AUX_DATA: Self = Self(0x0108);
    pub const TIKTOKEN_MODEL: Self = Self(0x0109);
    pub const TEKKEN_JSON: Self = Self(0x010A);

    /// Human-readable name for known sections; `None` for unknown types.
    pub fn known_name(self) -> Option<&'static str> {
        match self {
            Self::MODEL_INFO => Some("ModelInfo"),
            Self::QUANT_INFO => Some("QuantInfo"),
            Self::TENSOR_INDEX => Some("TensorIndex"),
            Self::TENSOR_DATA => Some("TensorData"),
            Self::SPLIT_MANIFEST => Some("SplitManifest"),
            Self::HF_CONFIG_JSON => Some("HFConfigJSON"),
            Self::HF_GENERATION_CONFIG_JSON => Some("HFGenerationConfigJSON"),
            Self::TOKENIZER_JSON => Some("TokenizerJSON"),
            Self::TOKENIZER_CONFIG_JSON => Some("TokenizerConfigJSON"),
            Self::VOCAB_JSON => Some("VocabJSON"),
            Self::MERGES_TXT => Some("MergesTXT"),
            Self::PROCESSOR_CONFIG_JSON => Some("ProcessorConfigJSON"),
            Self::AUDIO_TOKENIZER => Some("AudioTokenizer"),
            Self::AUX_DATA => Some("AuxData"),
            Self::TIKTOKEN_MODEL => Some("TiktokenModel"),
            Self::TEKKEN_JSON => Some("TekkenJSON"),
            _ => None,
        }
    }
}

impl fmt::Display for SectionType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.known_name() {
            Some(name) => f.write_str(name),
            None => write!(f, "0x{:04X}", self.0),
        }
    }
}

/// One entry of the section directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section {
    pub ty: SectionType,
    pub version: u32,
    pub offset: u64,
    pub size: u64,
}

impl Section {
    pub(crate) fn decode(data: &[u8]) -> Option<Self> {
        if data.len() < SECTION_SIZE {
            return None;
        }
        Some(Self {
            ty: SectionType(le::u32_at(data, 0)?),
            version: le::u32_at(data, 4)?,
            offset: le::u64_at(data, 8)?,
            size: le::u64_at(data, 16)?,
        })
    }

    pub(crate) fn encode(&self) -> [u8; SECTION_SIZE] {
        let mut out = [0u8; SECTION_SIZE];
        out[0..4].copy_from_slice(&self.ty.0.to_le_bytes());
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..16].copy_from_slice(&self.offset.to_le_bytes());
        out[16..24].copy_from_slice(&self.size.to_le_bytes());
        out
    }

    /// Reads a section at a fixed position in a directory blob.
    pub(crate) fn decode_at(data: &[u8], index: usize) -> Result<Self> {
        let base = index
            .checked_mul(SECTION_SIZE)
            .ok_or(McfError::Corrupt("section directory offset overflow"))?;
        let end = base
            .checked_add(SECTION_SIZE)
            .ok_or(McfError::Corrupt("section directory offset overflow"))?;
        let raw = data
            .get(base..end)
            .ok_or(McfError::Corrupt("truncated section directory"))?;
        Self::decode(raw).ok_or(McfError::Corrupt("truncated section directory"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_little_endian() {
        let section = Section {
            ty: SectionType(0x1122_3344),
            version: 0x5566_7788,
            offset: 0x0102_0304_0506_0708,
            size: 0x1112_1314_1516_1718,
        };
        let raw = section.encode();
        assert_eq!(raw[0], 0x44);
        assert_eq!(raw[3], 0x11);
        assert_eq!(raw[8], 0x08);
        assert_eq!(raw[15], 0x01);
        assert_eq!(Section::decode(&raw), Some(section));
    }

    #[test]
    fn decode_short_input() {
        assert_eq!(Section::decode(&[0u8; SECTION_SIZE - 1]), None);
    }
}
