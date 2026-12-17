//! Generic auxiliary data section (`0x0108 AuxData`), version 1.
//!
//! Per ADR-013, `AuxData` is the single container home for non-tensor auxiliary
//! blobs such as integrity manifests, provenance records, and embedded
//! signatures. Entries are stored in strict ascending order of their UTF-8
//! names, padded to 8-byte boundaries; readers ignore unknown entry names.

use std::cmp::Ordering;

use crate::error::{McfError, Result};
use crate::le;

/// On-disk payload version of section `0x0108`.
pub const AUX_DATA_VERSION: u32 = 1;
/// Fixed header size (version + entry_count).
pub const AUX_DATA_HEADER_SIZE: usize = 8;
/// Fixed per-entry header size (name_len + kind + reserved[3] + payload_len).
pub const AUX_ENTRY_HEADER_SIZE: usize = 16;
/// Maximum entry name length in bytes.
pub const MAX_AUX_NAME_LEN: usize = 256;
/// Maximum number of entries in one `AuxData` section.
pub const MAX_AUX_ENTRIES: u32 = 1_024;
/// `AuxData` entry name for optional model calibration metadata (`calibration.json`).
pub const CALIBRATION_ENTRY_NAME: &str = "calibration.json";

/// Payload kind tag for one [`AuxData`] entry.
///
/// A kind this reader does not define parses as [`AuxKind::Unknown`] rather
/// than failing the section, so a newer writer's entries do not stop older
/// readers from finding the entries they do understand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxKind {
    Json,
    Bytes,
    Unknown(u8),
}

impl AuxKind {
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Json,
            2 => Self::Bytes,
            other => Self::Unknown(other),
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::Json => 1,
            Self::Bytes => 2,
            Self::Unknown(other) => other,
        }
    }
}

/// Borrowed view of one entry inside a parsed [`AuxData`] section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxEntry<'a> {
    pub name: &'a str,
    pub kind: AuxKind,
    pub payload: &'a [u8],
}

/// Owned entry input for [`encode_aux_data`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxEntryRecord {
    pub name: String,
    pub kind: AuxKind,
    pub payload: Vec<u8>,
}

/// Parsed, validated view over a section `0x0108` (`AuxData`) payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxData<'a> {
    entries: Vec<AuxEntry<'a>>,
}

impl<'a> AuxData<'a> {
    /// Parses and validates an `AuxData` v1 payload.
    ///
    /// Rejects unsupported versions, unsorted or duplicate entry names, non-zero
    /// reserved/padding bytes, and trailing bytes. Unknown kinds are kept as
    /// [`AuxKind::Unknown`].
    pub fn parse(section: &'a [u8]) -> Result<Self> {
        if section.len() < AUX_DATA_HEADER_SIZE {
            return Err(McfError::Corrupt("auxdata header truncated"));
        }
        let version = le::u32_at(section, 0).ok_or(McfError::Corrupt("auxdata header"))?;
        let count = le::u32_at(section, 4).ok_or(McfError::Corrupt("auxdata header"))?;
        if version != AUX_DATA_VERSION {
            return Err(McfError::UnsupportedMinor(version));
        }
        if count > MAX_AUX_ENTRIES {
            return Err(McfError::Corrupt("auxdata entry count exceeds maximum"));
        }

        let mut entries = Vec::with_capacity(count as usize);
        let mut cursor = AUX_DATA_HEADER_SIZE;
        let mut prev_name: Option<&'a str> = None;

        for _ in 0..count {
            let hdr_end = cursor
                .checked_add(AUX_ENTRY_HEADER_SIZE)
                .ok_or(McfError::Corrupt("auxdata entry offset overflow"))?;
            let hdr = section
                .get(cursor..hdr_end)
                .ok_or(McfError::Corrupt("auxdata entry header truncated"))?;
            let name_len = le::u32_at(hdr, 0).ok_or(McfError::Corrupt("auxdata entry header"))?;
            let kind_raw = *hdr
                .get(4)
                .ok_or(McfError::Corrupt("auxdata entry header"))?;
            let reserved = hdr
                .get(5..8)
                .ok_or(McfError::Corrupt("auxdata entry header"))?;
            let payload_len =
                le::u64_at(hdr, 8).ok_or(McfError::Corrupt("auxdata entry header"))?;

            if name_len == 0 || (name_len as usize) > MAX_AUX_NAME_LEN {
                return Err(McfError::Corrupt("auxdata entry name length invalid"));
            }
            let kind = AuxKind::from_u8(kind_raw);
            if reserved.iter().any(|&b| b != 0) {
                return Err(McfError::Corrupt("auxdata entry reserved bytes non-zero"));
            }

            let name_end = hdr_end
                .checked_add(name_len as usize)
                .ok_or(McfError::Corrupt("auxdata entry name overflow"))?;
            let name_bytes = section
                .get(hdr_end..name_end)
                .ok_or(McfError::Corrupt("auxdata entry name truncated"))?;
            let name = std::str::from_utf8(name_bytes)?;

            if let Some(prev) = prev_name {
                match prev.as_bytes().cmp(name.as_bytes()) {
                    Ordering::Less => {}
                    Ordering::Equal => {
                        return Err(McfError::Corrupt("auxdata contains duplicate entry name"));
                    }
                    Ordering::Greater => {
                        return Err(McfError::Corrupt("auxdata entries are not sorted by name"));
                    }
                }
            }
            prev_name = Some(name);

            let payload_len = usize::try_from(payload_len)
                .map_err(|_| McfError::Corrupt("auxdata payload too large for platform"))?;
            let payload_end = name_end
                .checked_add(payload_len)
                .ok_or(McfError::Corrupt("auxdata entry payload overflow"))?;
            let payload = section
                .get(name_end..payload_end)
                .ok_or(McfError::Corrupt("auxdata entry payload truncated"))?;

            let pad = (8 - (payload_end % 8)) % 8;
            let next_cursor = payload_end
                .checked_add(pad)
                .ok_or(McfError::Corrupt("auxdata padding overflow"))?;
            let pad_bytes = section
                .get(payload_end..next_cursor)
                .ok_or(McfError::Corrupt("auxdata padding truncated"))?;
            if pad_bytes.iter().any(|&b| b != 0) {
                return Err(McfError::Corrupt("auxdata padding bytes non-zero"));
            }

            entries.push(AuxEntry {
                name,
                kind,
                payload,
            });
            cursor = next_cursor;
        }

        if cursor != section.len() {
            return Err(McfError::Corrupt("auxdata has trailing bytes"));
        }
        Ok(Self { entries })
    }

    pub fn entries(&self) -> &[AuxEntry<'a>] {
        &self.entries
    }

    /// Looks up an entry by name via binary search.
    pub fn get(&self, name: &str) -> Option<&AuxEntry<'a>> {
        self.entries
            .binary_search_by(|entry| entry.name.as_bytes().cmp(name.as_bytes()))
            .ok()
            .map(|idx| &self.entries[idx])
    }
}

/// Deterministically encodes `entries` into a section `0x0108` (`AuxData`) v1
/// payload, sorted strictly ascending by UTF-8 name.
pub fn encode_aux_data(entries: &[AuxEntryRecord]) -> Result<Vec<u8>> {
    let count = u32::try_from(entries.len())
        .map_err(|_| McfError::InvalidInput("mcf: too many auxdata entries"))?;
    if count > MAX_AUX_ENTRIES {
        return Err(McfError::InvalidInput(
            "mcf: auxdata entry count exceeds maximum",
        ));
    }
    let mut sorted: Vec<&AuxEntryRecord> = entries.iter().collect();
    sorted.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    for pair in sorted.windows(2) {
        if pair[0].name == pair[1].name {
            return Err(McfError::InvalidInput("mcf: duplicate auxdata entry name"));
        }
    }

    let mut out = Vec::with_capacity(AUX_DATA_HEADER_SIZE);
    out.extend_from_slice(&AUX_DATA_VERSION.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());

    for entry in sorted {
        if let AuxKind::Unknown(_) = entry.kind {
            return Err(McfError::InvalidInput(
                "mcf: auxdata entry kind is not defined by this writer",
            ));
        }
        if entry.name.is_empty() || entry.name.len() > MAX_AUX_NAME_LEN {
            return Err(McfError::InvalidInput(
                "mcf: auxdata entry name length invalid",
            ));
        }
        let name_len = u32::try_from(entry.name.len())
            .map_err(|_| McfError::InvalidInput("mcf: auxdata name too long"))?;
        let payload_len = entry.payload.len() as u64;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.push(entry.kind.to_u8());
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(entry.name.as_bytes());
        out.extend_from_slice(&entry.payload);
        let pad = (8 - (out.len() % 8)) % 8;
        out.resize(out.len() + pad, 0);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_sorts_entries_and_looks_up_by_name() {
        let raw = encode_aux_data(&[
            AuxEntryRecord {
                name: "z.bin".into(),
                kind: AuxKind::Bytes,
                payload: vec![1, 2, 3],
            },
            AuxEntryRecord {
                name: "a.json".into(),
                kind: AuxKind::Json,
                payload: b"{}".to_vec(),
            },
        ])
        .expect("encode");
        let parsed = AuxData::parse(&raw).expect("parse");
        assert_eq!(parsed.entries().len(), 2);
        assert_eq!(parsed.entries()[0].name, "a.json");
        assert_eq!(parsed.entries()[1].name, "z.bin");
        assert_eq!(parsed.get("z.bin").unwrap().payload, &[1, 2, 3]);
        assert!(parsed.get("missing").is_none());
    }

    #[test]
    fn rejects_duplicates_unsorted_trailing_and_nonzero_padding() {
        let dup = encode_aux_data(&[
            AuxEntryRecord {
                name: "a".into(),
                kind: AuxKind::Json,
                payload: vec![],
            },
            AuxEntryRecord {
                name: "a".into(),
                kind: AuxKind::Bytes,
                payload: vec![],
            },
        ]);
        assert!(dup.is_err());

        let raw = encode_aux_data(&[AuxEntryRecord {
            name: "a".into(),
            kind: AuxKind::Bytes,
            payload: vec![7],
        }])
        .expect("encode");
        let mut bad_pad = raw.clone();
        *bad_pad.last_mut().unwrap() = 1;
        assert!(AuxData::parse(&bad_pad).is_err());

        let mut trailing = raw.clone();
        trailing.extend_from_slice(&[0; 8]);
        assert!(AuxData::parse(&trailing).is_err());
    }

    #[test]
    fn unknown_kind_is_kept_and_known_entries_still_resolve() {
        let raw = encode_aux_data(&[
            AuxEntryRecord {
                name: "a.json".into(),
                kind: AuxKind::Json,
                payload: b"{}".to_vec(),
            },
            AuxEntryRecord {
                name: "b.future".into(),
                kind: AuxKind::Bytes,
                payload: vec![9; 5],
            },
        ])
        .expect("encode");
        // The kind byte of the second entry: header, first entry (16 + 6 name
        // + 2 payload, padded to 24), then name_len.
        let kind_at = AUX_DATA_HEADER_SIZE + 24 + 4;
        assert_eq!(raw[kind_at], 2);
        let mut future = raw.clone();
        future[kind_at] = 0x77;
        let parsed = AuxData::parse(&future).expect("unknown kind must not fail the section");
        assert_eq!(parsed.get("a.json").unwrap().kind, AuxKind::Json);
        let unknown = parsed.get("b.future").unwrap();
        assert_eq!(unknown.kind, AuxKind::Unknown(0x77));
        assert_eq!(unknown.payload, &[9; 5]);

        // Structure is still checked around unknown entries.
        let mut bad = future.clone();
        bad[kind_at + 1] = 1;
        assert!(AuxData::parse(&bad).is_err());

        // This crate never writes a kind it does not define.
        assert!(
            encode_aux_data(&[AuxEntryRecord {
                name: "x".into(),
                kind: AuxKind::Unknown(0x77),
                payload: vec![],
            }])
            .is_err()
        );
    }
}
