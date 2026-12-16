//! ModelInfo section (0x0001) encoder.
//!
//! Encodes the fixed header, fixed record (including reserved zero-padding
//! fields), string/blob table, and sorted extras.

use std::collections::BTreeMap;

use crate::error::{McfError, Result};
use crate::le;

pub const MODEL_INFO_VERSION_V1: u32 = 1;

/// Architecture identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Arch(pub u32);

impl Arch {
    pub const UNKNOWN: Self = Self(0);
    pub const LLAMA: Self = Self(1);
    pub const MISTRAL: Self = Self(2);
    pub const QWEN: Self = Self(3);
    pub const GEMMA: Self = Self(4);
    pub const GRANITE: Self = Self(5);
    pub const SMOLLM3: Self = Self(6);
}

/// RoPE scaling type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RopeType(pub u32);

impl RopeType {
    pub const NONE: Self = Self(0);
    pub const STANDARD: Self = Self(1);
    pub const LINEAR: Self = Self(2);
    pub const YARN: Self = Self(3);
}

pub const KV_UINT32: u32 = 1;
pub const KV_FLOAT32: u32 = 2;
pub const KV_STRING: u32 = 3;

/// Value stored in a ModelInfo extras entry.
#[derive(Clone, Debug, PartialEq)]
pub enum ExtrasValue {
    /// Stored as a length-prefixed byte blob (the on-disk form is identical to
    /// a string).
    Str(String),
    Bytes(Vec<u8>),
    /// Unsigned 32-bit integer value.
    U32(u32),
    /// Covers `float32` and `float64` (range-checked), stored as f32.
    F32(f32),
    /// Skipped silently when encoding.
    Nil,
}

/// Model metadata stored in section 0x0001.
#[derive(Clone, Debug, Default)]
pub struct ModelInfo {
    pub arch: Arch,
    pub model_name: String,
    pub base_model: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub context_length: u32,
    pub train_context: u32,
    pub rope_type: RopeType,
    pub rope_freq_base: f32,
    pub rope_scale: f32,
    pub extras: BTreeMap<String, ExtrasValue>,
}

/// Encodes a ModelInfo payload (v1).
pub fn encode_model_info(info: &ModelInfo) -> Result<Vec<u8>> {
    if !info.rope_freq_base.is_finite() || !info.rope_scale.is_finite() {
        return Err(McfError::InvalidInput("modelinfo: invalid float32"));
    }
    // Fixed header (8) + fixed record (80). Reserved struct padding fields
    // are written as zeros.
    const HEADER_SIZE: usize = 8;
    const FIXED_SIZE: usize = 80;
    let mut builder = BlobBuilder::default();
    builder.add_raw(&[0u8; HEADER_SIZE + FIXED_SIZE]);

    let model_name_off = if info.model_name.is_empty() {
        0
    } else {
        builder.add_string(&info.model_name)?
    };
    let base_model_off = if info.base_model.is_empty() {
        0
    } else {
        builder.add_string(&info.base_model)?
    };

    let mut entries: Vec<(u64, u32, u64)> = Vec::new();
    for (key, value) in &info.extras {
        if key.is_empty() {
            return Err(McfError::InvalidInput(
                "modelinfo: extras contains empty key",
            ));
        }
        let key_off = builder.add_string(key)?;
        let (kind, value_off) = match value {
            ExtrasValue::Str(text) => (KV_STRING, builder.add_string(text)?),
            ExtrasValue::Bytes(bytes) => (KV_STRING, builder.add_bytes_as_blob(bytes)?),
            ExtrasValue::U32(number) => (KV_UINT32, builder.add_u32(*number)?),
            ExtrasValue::F32(number) => (KV_FLOAT32, builder.add_f32(*number)?),
            ExtrasValue::Nil => continue,
        };
        entries.push((key_off, kind, value_off));
    }

    builder.align(8);
    let kv_off = builder.offset();
    for (key_off, kind, value_off) in &entries {
        builder.add_u64(*key_off);
        builder.add_u32_raw(*kind);
        builder.add_u32_raw(0);
        builder.add_u64(*value_off);
    }
    let kv_count = u32::try_from(entries.len())
        .map_err(|_| McfError::InvalidInput("modelinfo: too many extras"))?;

    let mut out = builder.into_inner();
    le::set_u32(&mut out, 0, MODEL_INFO_VERSION_V1).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    le::set_u32(&mut out, 4, 0).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;

    let mut offset = HEADER_SIZE;
    le::set_u32(&mut out, offset, info.arch.0).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    le::set_u32(&mut out, offset + 4, 0).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    offset += 8;
    for value in [
        info.vocab_size,
        info.hidden_size,
        info.layer_count,
        info.head_count,
        info.head_count_kv,
        info.context_length,
        info.train_context,
        info.rope_type.0,
    ] {
        le::set_u32(&mut out, offset, value).ok_or(McfError::InvalidInput(
            "modelinfo: internal size invariant failed",
        ))?;
        offset += 4;
    }
    le::set_f32(&mut out, offset, info.rope_freq_base).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    offset += 4;
    le::set_f32(&mut out, offset, info.rope_scale).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    offset += 4;
    le::set_u64(&mut out, offset, model_name_off).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    offset += 8;
    le::set_u64(&mut out, offset, base_model_off).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    offset += 8;
    le::set_u32(&mut out, offset, kv_count).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    offset += 4;
    le::set_u32(&mut out, offset, 0).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;
    offset += 4;
    le::set_u64(&mut out, offset, kv_off).ok_or(McfError::InvalidInput(
        "modelinfo: internal size invariant failed",
    ))?;

    Ok(out)
}

#[derive(Default)]
struct BlobBuilder {
    buf: Vec<u8>,
}

impl BlobBuilder {
    fn offset(&self) -> u64 {
        self.buf.len() as u64
    }

    fn align(&mut self, alignment: usize) {
        if alignment <= 1 {
            return;
        }
        let padding = (alignment - (self.buf.len() % alignment)) % alignment;
        self.buf.resize(self.buf.len() + padding, 0);
    }

    fn add_raw(&mut self, bytes: &[u8]) -> u64 {
        let offset = self.offset();
        self.buf.extend_from_slice(bytes);
        offset
    }

    fn add_u32_raw(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn add_u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn add_bytes_as_blob(&mut self, bytes: &[u8]) -> Result<u64> {
        let len = u32::try_from(bytes.len())
            .map_err(|_| McfError::InvalidInput("modelinfo: blob too large"))?;
        self.align(8);
        let offset = self.offset();
        self.add_u32_raw(len);
        self.buf.extend_from_slice(bytes);
        self.align(8);
        Ok(offset)
    }

    fn add_string(&mut self, text: &str) -> Result<u64> {
        if text.is_empty() {
            return Ok(0);
        }
        self.add_bytes_as_blob(text.as_bytes())
    }

    fn add_u32(&mut self, value: u32) -> Result<u64> {
        self.align(8);
        let offset = self.offset();
        self.add_u32_raw(value);
        self.align(8);
        Ok(offset)
    }

    fn add_f32(&mut self, value: f32) -> Result<u64> {
        if !value.is_finite() {
            return Err(McfError::InvalidInput("modelinfo: invalid float32"));
        }
        self.align(8);
        let offset = self.offset();
        self.buf.extend_from_slice(&value.to_bits().to_le_bytes());
        self.align(8);
        Ok(offset)
    }

    fn into_inner(self) -> Vec<u8> {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_model_info_rejects_non_finite_rope_fields() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let info = ModelInfo {
                arch: Arch::LLAMA,
                rope_freq_base: bad,
                ..ModelInfo::default()
            };
            assert!(encode_model_info(&info).is_err());

            let info = ModelInfo {
                arch: Arch::LLAMA,
                rope_scale: bad,
                ..ModelInfo::default()
            };
            assert!(encode_model_info(&info).is_err());
        }

        let valid = ModelInfo {
            arch: Arch::LLAMA,
            rope_freq_base: 10_000.0,
            rope_scale: 1.0,
            ..ModelInfo::default()
        };
        assert!(encode_model_info(&valid).is_ok());
    }
}
