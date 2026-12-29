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

/// ModelInfo extras key declaring whether the container is a target model or a
/// speculative drafter. Containers without this key predate typed roles.
pub const MODEL_ROLE_EXTRA: &str = "mantle.role";
/// ModelInfo extras key naming a drafter's architecture. Only meaningful when
/// [`MODEL_ROLE_EXTRA`] is `drafter`.
pub const DRAFTER_ARCH_EXTRA: &str = "mantle.drafter_arch";

/// Whether a container is a standalone target model or a speculative drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelRole {
    Target,
    Drafter,
}

impl ModelRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Drafter => "drafter",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "target" => Some(Self::Target),
            "drafter" => Some(Self::Drafter),
            _ => None,
        }
    }
}

/// Drafter architecture declared in ModelInfo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterArch {
    DSpark,
    DFlash2,
    DSpine2,
}

impl DrafterArch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DSpark => "dspark",
            Self::DFlash2 => "dflash2",
            Self::DSpine2 => "dspine2",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "dspark" => Some(Self::DSpark),
            "dflash2" => Some(Self::DFlash2),
            "dspine2" => Some(Self::DSpine2),
            _ => None,
        }
    }
}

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
#[derive(Clone, Debug, Default, PartialEq)]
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

impl ModelInfo {
    /// Declared container role, or `None` for containers written before typed
    /// roles existed.
    pub fn model_role(&self) -> Option<ModelRole> {
        match self.extras.get(MODEL_ROLE_EXTRA)? {
            ExtrasValue::Str(value) => ModelRole::parse(value),
            _ => None,
        }
    }

    pub fn set_model_role(&mut self, role: ModelRole) {
        self.extras.insert(
            MODEL_ROLE_EXTRA.to_string(),
            ExtrasValue::Str(role.as_str().to_string()),
        );
    }

    /// Declared drafter architecture, or `None` when absent or unrecognised.
    pub fn drafter_arch(&self) -> Option<DrafterArch> {
        match self.extras.get(DRAFTER_ARCH_EXTRA)? {
            ExtrasValue::Str(value) => DrafterArch::parse(value),
            _ => None,
        }
    }

    pub fn set_drafter_arch(&mut self, arch: DrafterArch) {
        self.extras.insert(
            DRAFTER_ARCH_EXTRA.to_string(),
            ExtrasValue::Str(arch.as_str().to_string()),
        );
    }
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

fn read_blob(data: &[u8], off: u64) -> Result<&[u8]> {
    const FIXED_END: u64 = 88;
    if off < FIXED_END {
        return Err(McfError::Corrupt("modelinfo: blob overlaps fixed header"));
    }
    let off = usize::try_from(off).map_err(|_| McfError::Corrupt("modelinfo: offset overflow"))?;
    let len = le::u32_at(data, off).ok_or(McfError::Corrupt("modelinfo: truncated blob length"))?;
    let start = off
        .checked_add(4)
        .ok_or(McfError::Corrupt("modelinfo: blob start overflow"))?;
    let end = start
        .checked_add(len as usize)
        .ok_or(McfError::Corrupt("modelinfo: blob end overflow"))?;
    data.get(start..end)
        .ok_or(McfError::Corrupt("modelinfo: truncated blob payload"))
}

fn read_string(data: &[u8], off: u64) -> Result<String> {
    if off == 0 {
        return Ok(String::new());
    }
    let bytes = read_blob(data, off)?;
    std::str::from_utf8(bytes)
        .map(ToOwned::to_owned)
        .map_err(|_| McfError::Corrupt("modelinfo: invalid utf-8 string"))
}

/// Decodes a ModelInfo payload (v1).
pub fn decode_model_info(data: &[u8]) -> Result<ModelInfo> {
    const HEADER_SIZE: usize = 8;
    const FIXED_SIZE: usize = 80;
    if data.len() < HEADER_SIZE + FIXED_SIZE {
        return Err(McfError::Corrupt("modelinfo: truncated header"));
    }
    let version = le::u32_at(data, 0).ok_or(McfError::Corrupt("modelinfo: missing version"))?;
    if version != MODEL_INFO_VERSION_V1 {
        return Err(McfError::UnsupportedMinor(version));
    }

    let mut offset = HEADER_SIZE;
    let arch = Arch(le::u32_at(data, offset).ok_or(McfError::Corrupt("modelinfo: arch"))?);
    offset += 8;
    let mut u32s = [0u32; 8];
    for slot in &mut u32s {
        *slot = le::u32_at(data, offset).ok_or(McfError::Corrupt("modelinfo: fixed field"))?;
        offset += 4;
    }
    let rope_freq_base =
        le::f32_at(data, offset).ok_or(McfError::Corrupt("modelinfo: rope_freq_base"))?;
    offset += 4;
    let rope_scale = le::f32_at(data, offset).ok_or(McfError::Corrupt("modelinfo: rope_scale"))?;
    offset += 4;
    if !rope_freq_base.is_finite() || !rope_scale.is_finite() {
        return Err(McfError::Corrupt("modelinfo: non-finite rope field"));
    }
    let model_name_off =
        le::u64_at(data, offset).ok_or(McfError::Corrupt("modelinfo: model_name_off"))?;
    offset += 8;
    let base_model_off =
        le::u64_at(data, offset).ok_or(McfError::Corrupt("modelinfo: base_model_off"))?;
    offset += 8;
    let kv_count = le::u32_at(data, offset).ok_or(McfError::Corrupt("modelinfo: kv_count"))?;
    offset += 8;
    let kv_off = le::u64_at(data, offset).ok_or(McfError::Corrupt("modelinfo: kv_off"))?;

    let model_name = read_string(data, model_name_off)?;
    let base_model = read_string(data, base_model_off)?;

    let mut extras = BTreeMap::new();
    if kv_count > 0 {
        if kv_off < 88 {
            return Err(McfError::Corrupt(
                "modelinfo: kv table overlaps fixed header",
            ));
        }
        let kv_start = usize::try_from(kv_off)
            .map_err(|_| McfError::Corrupt("modelinfo: kv table offset overflow"))?;
        let table_bytes = (kv_count as usize)
            .checked_mul(24)
            .ok_or(McfError::Corrupt("modelinfo: kv table size overflow"))?;
        let table_end = kv_start
            .checked_add(table_bytes)
            .ok_or(McfError::Corrupt("modelinfo: kv table end overflow"))?;
        if table_end > data.len() {
            return Err(McfError::Corrupt("modelinfo: truncated kv table"));
        }
        for i in 0..kv_count as usize {
            let entry_off = kv_start + i * 24;
            let key_off =
                le::u64_at(data, entry_off).ok_or(McfError::Corrupt("modelinfo: kv key_off"))?;
            let kind =
                le::u32_at(data, entry_off + 8).ok_or(McfError::Corrupt("modelinfo: kv kind"))?;
            let val_off = le::u64_at(data, entry_off + 16)
                .ok_or(McfError::Corrupt("modelinfo: kv val_off"))?;
            let key = read_string(data, key_off)?;
            let value = match kind {
                KV_STRING => {
                    if val_off == 0 {
                        ExtrasValue::Str(String::new())
                    } else {
                        let bytes = read_blob(data, val_off)?;
                        match std::str::from_utf8(bytes) {
                            Ok(text) => ExtrasValue::Str(text.to_owned()),
                            Err(_) => ExtrasValue::Bytes(bytes.to_vec()),
                        }
                    }
                }
                KV_UINT32 => {
                    if val_off < 88 {
                        return Err(McfError::Corrupt("modelinfo: u32 extra overlaps header"));
                    }
                    let off = usize::try_from(val_off)
                        .map_err(|_| McfError::Corrupt("modelinfo: u32 offset overflow"))?;
                    let v = le::u32_at(data, off)
                        .ok_or(McfError::Corrupt("modelinfo: truncated u32 extra"))?;
                    ExtrasValue::U32(v)
                }
                KV_FLOAT32 => {
                    if val_off < 88 {
                        return Err(McfError::Corrupt("modelinfo: f32 extra overlaps header"));
                    }
                    let off = usize::try_from(val_off)
                        .map_err(|_| McfError::Corrupt("modelinfo: f32 offset overflow"))?;
                    let v = le::f32_at(data, off)
                        .ok_or(McfError::Corrupt("modelinfo: truncated f32 extra"))?;
                    if !v.is_finite() {
                        return Err(McfError::Corrupt("modelinfo: non-finite f32 extra"));
                    }
                    ExtrasValue::F32(v)
                }
                _ => continue,
            };
            extras.insert(key, value);
        }
    }

    Ok(ModelInfo {
        arch,
        model_name,
        base_model,
        vocab_size: u32s[0],
        hidden_size: u32s[1],
        layer_count: u32s[2],
        head_count: u32s[3],
        head_count_kv: u32s[4],
        context_length: u32s[5],
        train_context: u32s[6],
        rope_type: RopeType(u32s[7]),
        rope_freq_base,
        rope_scale,
        extras,
    })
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

    #[test]
    fn model_info_round_trips_and_rejects_truncation() {
        let mut extras = BTreeMap::new();
        extras.insert("family_note".to_string(), ExtrasValue::Str("custom".into()));
        extras.insert(
            "raw".to_string(),
            ExtrasValue::Bytes(vec![0xff, 0x00, 0xfe]),
        );
        extras.insert("bits".to_string(), ExtrasValue::U32(4));
        extras.insert("scale".to_string(), ExtrasValue::F32(0.5));
        let orig = ModelInfo {
            arch: Arch::QWEN,
            model_name: "Inkling-2-Mini".into(),
            base_model: "Inkling-2-Base".into(),
            vocab_size: 201024,
            hidden_size: 2304,
            layer_count: 24,
            head_count: 24,
            head_count_kv: 8,
            context_length: 1_048_576,
            train_context: 131_072,
            rope_type: RopeType::STANDARD,
            rope_freq_base: 1_000_000.0,
            rope_scale: 1.0,
            extras,
        };
        let encoded = encode_model_info(&orig).expect("encode");
        let decoded = decode_model_info(&encoded).expect("decode");
        assert_eq!(decoded, orig);

        assert!(decode_model_info(&encoded[..20]).is_err());
        assert!(decode_model_info(&encoded[..encoded.len() - 4]).is_err());
    }

    #[test]
    fn model_role_and_drafter_arch_round_trip_through_extras() {
        let mut info = ModelInfo::default();
        assert_eq!(info.model_role(), None);
        assert_eq!(info.drafter_arch(), None);

        info.set_model_role(ModelRole::Drafter);
        info.set_drafter_arch(DrafterArch::DFlash2);
        let decoded =
            decode_model_info(&encode_model_info(&info).expect("encode")).expect("decode");
        assert_eq!(decoded.model_role(), Some(ModelRole::Drafter));
        assert_eq!(decoded.drafter_arch(), Some(DrafterArch::DFlash2));

        info.set_model_role(ModelRole::Target);
        let decoded =
            decode_model_info(&encode_model_info(&info).expect("encode")).expect("decode");
        assert_eq!(decoded.model_role(), Some(ModelRole::Target));
    }
}
