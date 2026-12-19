//! Fixed file header.

use crate::error::{McfError, Result};
use crate::le;

/// Magic bytes at the start of every MCF file.
pub const MAGIC: [u8; 4] = *b"MCF\0";

/// Fixed on-disk size of the file header.
pub const HEADER_SIZE: usize = 40;

/// Major version implemented by this crate. Breaking changes only.
pub const CURRENT_MAJOR: u16 = 1;

/// Header minor written by default; newer features raise it in the writer.
pub(crate) const BASE_MINOR: u16 = 2;

/// Highest header minor version this reader implements.
pub const CURRENT_MINOR: u16 = 7;

/// Bit 0: quantized tensor payloads follow the 64-byte internal sub-region
/// alignment rules. Required for files containing `q*`, `k*`, `uq*`, `gq*`,
/// `nvfp4`, `mxfp8`, `nq4`, `tq`, `tc*`, `aq*`, or `int*` tensors.
pub const FLAG_TENSOR_DATA_ALIGNED64: u64 = 1 << 0;

/// Parsed fixed file header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub magic: [u8; 4],
    pub major: u16,
    pub minor: u16,
    pub header_size: u32,
    pub section_count: u32,
    pub section_dir_offset: u64,
    pub file_size: u64,
    pub flags: u64,
}

impl Header {
    /// Decodes a fixed header. Returns `None` when fewer than 40 bytes are
    /// available; it does not interpret the field values.
    pub fn decode(data: &[u8]) -> Option<Self> {
        if data.len() < HEADER_SIZE {
            return None;
        }
        let magic: [u8; 4] = data.get(0..4)?.try_into().ok()?;
        Some(Self {
            magic,
            major: le::u16_at(data, 4)?,
            minor: le::u16_at(data, 6)?,
            header_size: le::u32_at(data, 8)?,
            section_count: le::u32_at(data, 12)?,
            section_dir_offset: le::u64_at(data, 16)?,
            file_size: le::u64_at(data, 24)?,
            flags: le::u64_at(data, 32)?,
        })
    }

    /// Encodes the header to its 40-byte little-endian representation.
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut out = [0u8; HEADER_SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.major.to_le_bytes());
        out[6..8].copy_from_slice(&self.minor.to_le_bytes());
        out[8..12].copy_from_slice(&self.header_size.to_le_bytes());
        out[12..16].copy_from_slice(&self.section_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.section_dir_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.file_size.to_le_bytes());
        out[32..40].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    /// Structural validity: correct magic, header size at least 40, and at
    /// least one section.
    pub fn is_valid(&self) -> bool {
        self.magic == MAGIC && self.header_size as usize >= HEADER_SIZE && self.section_count != 0
    }

    /// Whether this reader implements the file's major and minor version.
    /// A file with a newer minor is rejected rather than parsed with unknown
    /// layout semantics.
    pub fn is_compatible(&self) -> bool {
        self.major == CURRENT_MAJOR && self.minor <= CURRENT_MINOR
    }

    /// Validates a decoded header against the actual file length.
    ///
    /// An invalid fixed header is reported as `InvalidMagic` (even when only
    /// `header_size` is wrong), the exact file length must match `file_size`,
    /// and the header must fit in the file.
    pub(crate) fn validate(&self, file_len: u64) -> Result<()> {
        if !self.is_valid() {
            return Err(McfError::InvalidMagic);
        }
        if self.major != CURRENT_MAJOR {
            return Err(McfError::UnsupportedMajor(self.major));
        }
        if self.minor > CURRENT_MINOR {
            return Err(McfError::UnsupportedMinor(u32::from(self.minor)));
        }
        if self.file_size != file_len {
            return Err(McfError::Corrupt("file size does not match header"));
        }
        if (self.header_size as usize) < HEADER_SIZE {
            return Err(McfError::Corrupt("header size smaller than fixed header"));
        }
        if (self.header_size as usize) != HEADER_SIZE {
            return Err(McfError::Corrupt(
                "unexpected header size for MCF v1 container",
            ));
        }
        if u64::from(self.header_size) > file_len {
            return Err(McfError::Corrupt("header extends past end of file"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_little_endian() {
        let header = Header {
            magic: MAGIC,
            major: 0x1122,
            minor: 0x3344,
            header_size: HEADER_SIZE as u32,
            section_count: 7,
            section_dir_offset: 0x0102_0304_0506_0708,
            file_size: 0x1112_1314_1516_1718,
            flags: 0x2122_2324_2526_2728,
        };
        let raw = header.encode();
        assert_eq!(raw[4], 0x22);
        assert_eq!(raw[5], 0x11);
        assert_eq!(raw[16], 0x08);
        assert_eq!(raw[23], 0x01);
        assert_eq!(Header::decode(&raw), Some(header));
    }

    #[test]
    fn decode_short_input() {
        assert_eq!(Header::decode(&[0u8; HEADER_SIZE - 1]), None);
    }

    #[test]
    fn compatibility_covers_major_and_minor() {
        let mut header = Header {
            magic: MAGIC,
            major: CURRENT_MAJOR,
            minor: BASE_MINOR,
            header_size: HEADER_SIZE as u32,
            section_count: 1,
            section_dir_offset: 0,
            file_size: 0,
            flags: 0,
        };
        assert!(header.is_compatible());
        header.minor = CURRENT_MINOR;
        assert!(header.is_compatible());
        header.minor = CURRENT_MINOR + 1;
        assert!(!header.is_compatible());
        assert!(matches!(
            header.validate(0),
            Err(McfError::UnsupportedMinor(v)) if v == u32::from(CURRENT_MINOR + 1)
        ));
        header.minor = CURRENT_MINOR;
        header.major = CURRENT_MAJOR + 1;
        assert!(!header.is_compatible());
        assert!(matches!(
            header.validate(0),
            Err(McfError::UnsupportedMajor(v)) if v == CURRENT_MAJOR + 1
        ));
    }
}
