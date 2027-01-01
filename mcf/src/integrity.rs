//! Cryptographic integrity manifests and zero-inference-overhead verification.
//!
//! Integrity manifests live in section `0x0108 AuxData` under the entry name
//! `"integrity.v1"` (JSON). Every metadata section gets its own BLAKE3 digest,
//! and `TensorData` gets a 16 MiB chunked BLAKE3 Merkle list so verification
//! scales linearly across CPU cores via Rayon without touching the inference
//! hot path.

use std::collections::BTreeMap;
use std::fs::{File as StdFile, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::aux_data::{
    AUX_DATA_VERSION, AuxData, AuxEntryRecord, AuxKind, MAX_AUX_NAME_LEN, encode_aux_data,
};
use crate::error::{McfError, Result};
use crate::header::{CURRENT_MAJOR, HEADER_SIZE, Header};
use crate::reader::{File, read_exact_at_file, section_size_limit};
use crate::section::{SECTION_SIZE, Section, SectionType};
use crate::split::ContainerSet;
use crate::tensor_index::TensorIndex;
use crate::validate::{validate_split_tensor_store, validate_tensor_store};

/// `AuxData` entry name for the container integrity manifest.
pub const INTEGRITY_ENTRY_NAME: &str = "integrity.v1";
/// `AuxData` entry name for optional build/upstream provenance metadata.
pub const PROVENANCE_ENTRY_NAME: &str = "provenance.v1";
/// `AuxData` entry name for an optional embedded Ed25519 signature bundle.
pub const SIGNATURE_ENTRY_NAME: &str = "signature.v1";
/// `AuxData` entry name for optional quantisation quality receipt metadata.
pub const QUALITY_ENTRY_NAME: &str = "quality.v1";

/// Integrity manifest schema version.
pub const INTEGRITY_MANIFEST_VERSION: u32 = 1;
/// Quality receipt schema version.
pub const QUALITY_RECEIPT_VERSION: u32 = 1;
/// Default chunk size (16 MiB) for parallel `TensorData` hashing.
pub const TENSOR_CHUNK_SIZE: u64 = 16 * 1024 * 1024;
/// Maximum number of chunks accepted in an untrusted manifest (16 TiB at 16 MiB).
const MAX_TENSOR_CHUNKS: usize = 1_048_576;

const HEADER_BINDING_DOMAIN: &[u8] = b"mcf-header-binding-v1\0";
const TENSOR_ROOT_DOMAIN: &[u8] = b"mcf-tensor-chunks-v1\0";
const ROOT_DIGEST_DOMAIN: &[u8] = b"mcf-integrity-root-v1\0";

/// Digest of one non-`TensorData` section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionDigest {
    pub size: u64,
    pub digest: String,
}

/// Chunked BLAKE3 digest over `SectionType::TENSOR_DATA`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkedDigest {
    pub size: u64,
    pub chunk_size: u64,
    pub chunks: Vec<String>,
    pub root: String,
}

/// Container integrity manifest stored as `AuxData` entry `"integrity.v1"`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegrityManifest {
    pub version: u32,
    pub alg: String,
    pub header_binding: String,
    pub sections: BTreeMap<String, SectionDigest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_data: Option<ChunkedDigest>,
    pub root_digest: String,
}

/// Optional provenance metadata stored as `AuxData` entry `"provenance.v1"`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub operation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant_method: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_sha256: Option<String>,
}

/// Optional quantisation quality receipt stored as `AuxData` entry `"quality.v1"`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct QualityReceipt {
    pub version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_root_digest: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_source_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
    pub positions: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub specache: bool,
    pub mean_kl: f64,
    pub median_kl: f64,
    pub p99_kl: f64,
    pub max_kl: f64,
    pub top1_agree: f64,
    pub ref_ppl: f64,
    pub model_ppl: f64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub role_dtypes: BTreeMap<String, String>,
}

/// How deeply [`verify_container`] hashes container payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    /// Validates container structure, tensor store, header binding, and every
    /// metadata section (< 2 ms). Checks `TensorData` size matches manifest
    /// without hashing weight chunks.
    Fast,
    /// Everything in [`Self::Fast`], plus parallel BLAKE3 verification of every
    /// `TensorData` chunk.
    Full,
}

/// Result status of an integrity verification pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegrityStatus {
    /// `integrity.v1` was present and all checked sections/chunks matched.
    VerifiedFull,
    /// `integrity.v1` was present and all metadata/structure matched (`TensorData` chunks skipped).
    VerifiedFast,
    /// Container has no `0x0108 AuxData` / `integrity.v1` entry (legacy v1 container).
    Absent,
}

/// Structured output from [`verify_container`].
#[derive(Clone, Debug, Serialize)]
pub struct VerifyReport {
    pub status: IntegrityStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root_digest: Option<String>,
    pub sections_checked: usize,
    pub tensor_chunks_checked: usize,
    pub tensor_chunks_total: usize,
    /// Read from `provenance.v1`, which lives in `AuxData` and is therefore
    /// outside `root_digest` and any signature: anyone can rewrite it without
    /// failing verification.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_sha256: Option<String>,
}

/// Extracts non-integrity `AuxData` entries (such as `calibration.json`) that
/// should be preserved when rewriting a container (for example `mantle quantize`).
pub fn extract_preserved_aux_entries(file: &File) -> Result<Vec<AuxEntryRecord>> {
    let Some(section) = file.section(SectionType::AUX_DATA) else {
        return Ok(Vec::new());
    };
    let bytes = file.read_section(section)?;
    let aux = AuxData::parse(&bytes)?;
    let mut out = Vec::new();
    for entry in aux.entries() {
        if matches!(
            entry.name,
            INTEGRITY_ENTRY_NAME
                | PROVENANCE_ENTRY_NAME
                | SIGNATURE_ENTRY_NAME
                | QUALITY_ENTRY_NAME
        ) || matches!(entry.kind, AuxKind::Unknown(_))
        {
            continue;
        }
        out.push(AuxEntryRecord {
            name: entry.name.to_string(),
            kind: entry.kind,
            payload: entry.payload.to_vec(),
        });
    }
    Ok(out)
}

/// Reads the payload bytes of a single named entry from section `0x0108 AuxData`,
/// returning `Ok(None)` when the section or entry is absent.
pub fn read_aux_entry_bytes(file: &File, name: &str) -> Result<Option<Vec<u8>>> {
    let Some(section) = file.section(SectionType::AUX_DATA) else {
        return Ok(None);
    };
    let bytes = file.read_section(section)?;
    let aux = AuxData::parse(&bytes)?;
    Ok(aux.get(name).map(|entry| entry.payload.to_vec()))
}

/// Encodes `manifest` (and optional `provenance` / `extra_entries`) into a
/// ready-to-write `SectionType::AUX_DATA` payload.
pub fn encode_integrity_aux_section(
    manifest: &IntegrityManifest,
    provenance: Option<&Provenance>,
    extra_entries: &[AuxEntryRecord],
) -> Result<Vec<u8>> {
    let mut records = Vec::with_capacity(2 + extra_entries.len());
    let manifest_bytes = serde_json::to_vec(manifest)
        .map_err(|_| McfError::InvalidInput("mcf: failed to encode integrity manifest"))?;
    records.push(AuxEntryRecord {
        name: INTEGRITY_ENTRY_NAME.to_string(),
        kind: AuxKind::Json,
        payload: manifest_bytes,
    });
    if let Some(prov) = provenance {
        let prov_bytes = serde_json::to_vec(prov)
            .map_err(|_| McfError::InvalidInput("mcf: failed to encode provenance"))?;
        records.push(AuxEntryRecord {
            name: PROVENANCE_ENTRY_NAME.to_string(),
            kind: AuxKind::Json,
            payload: prov_bytes,
        });
    }
    records.extend_from_slice(extra_entries);
    let _ = AUX_DATA_VERSION;
    encode_aux_data(&records)
}

/// Computes an [`IntegrityManifest`] from an already-written file handle and
/// its section list (before `AuxData` and `finalise` are written).
///
/// Uses parallel BLAKE3 over 16 MiB chunks of `TensorData`.
pub fn build_integrity_from_file(
    file: &StdFile,
    minor: u16,
    flags: u64,
    sections: &[Section],
) -> Result<IntegrityManifest> {
    let mut non_aux: Vec<Section> = sections
        .iter()
        .copied()
        .filter(|s| s.ty != SectionType::AUX_DATA)
        .collect();
    non_aux.sort_by_key(|s| s.ty.0);

    let header_binding =
        compute_header_binding(CURRENT_MAJOR, minor, HEADER_SIZE as u32, flags, &non_aux);
    let mut section_digests = BTreeMap::new();
    let mut tensor_data = None;

    for section in &non_aux {
        if section.ty == SectionType::TENSOR_DATA {
            tensor_data = Some(hash_tensor_data_file(file, section, TENSOR_CHUNK_SIZE)?);
        } else {
            let digest = hash_range_file(file, section.offset, section.size)?;
            section_digests.insert(
                section_key(section.ty),
                SectionDigest {
                    size: section.size,
                    digest,
                },
            );
        }
    }

    let root_digest = compute_root_digest(&header_binding, &section_digests, tensor_data.as_ref());
    Ok(IntegrityManifest {
        version: INTEGRITY_MANIFEST_VERSION,
        alg: "blake3".to_string(),
        header_binding,
        sections: section_digests,
        tensor_data,
        root_digest,
    })
}

/// Computes an [`IntegrityManifest`] from an in-memory container buffer
/// (for tests and `Cursor<Vec<u8>>` writers).
pub fn build_integrity_from_slice(
    data: &[u8],
    minor: u16,
    flags: u64,
    sections: &[Section],
) -> Result<IntegrityManifest> {
    let mut non_aux: Vec<Section> = sections
        .iter()
        .copied()
        .filter(|s| s.ty != SectionType::AUX_DATA)
        .collect();
    non_aux.sort_by_key(|s| s.ty.0);

    let header_binding =
        compute_header_binding(CURRENT_MAJOR, minor, HEADER_SIZE as u32, flags, &non_aux);
    let mut section_digests = BTreeMap::new();
    let mut tensor_data = None;

    for section in &non_aux {
        let start = usize::try_from(section.offset)
            .map_err(|_| McfError::Corrupt("section offset out of range"))?;
        let len = usize::try_from(section.size)
            .map_err(|_| McfError::Corrupt("section size out of range"))?;
        let end = start
            .checked_add(len)
            .ok_or(McfError::Corrupt("section range overflow"))?;
        let slice = data
            .get(start..end)
            .ok_or(McfError::Corrupt("section out of bounds"))?;
        if section.ty == SectionType::TENSOR_DATA {
            tensor_data = Some(hash_tensor_data_slice(slice, TENSOR_CHUNK_SIZE));
        } else {
            let digest = hash_slice_blake3(slice);
            section_digests.insert(
                section_key(section.ty),
                SectionDigest {
                    size: section.size,
                    digest,
                },
            );
        }
    }

    let root_digest = compute_root_digest(&header_binding, &section_digests, tensor_data.as_ref());
    Ok(IntegrityManifest {
        version: INTEGRITY_MANIFEST_VERSION,
        alg: "blake3".to_string(),
        header_binding,
        sections: section_digests,
        tensor_data,
        root_digest,
    })
}

/// Parses the optional `integrity.v1` and `provenance.v1` entries from a
/// container's `0x0108 AuxData` section.
pub fn read_integrity_metadata(
    file: &File,
) -> Result<(Option<IntegrityManifest>, Option<Provenance>)> {
    let Some(raw) = file.read_metadata_section(SectionType::AUX_DATA)? else {
        return Ok((None, None));
    };
    let aux = AuxData::parse(&raw)?;
    let manifest = match aux.get(INTEGRITY_ENTRY_NAME) {
        Some(entry) => {
            if entry.kind != AuxKind::Json {
                return Err(McfError::Integrity(
                    "integrity.v1 entry must have JSON kind".to_string(),
                ));
            }
            let parsed: IntegrityManifest = serde_json::from_slice(entry.payload)
                .map_err(|err| McfError::Integrity(format!("parse integrity.v1: {err}")))?;
            Some(parsed)
        }
        None => None,
    };
    let provenance = match aux.get(PROVENANCE_ENTRY_NAME) {
        Some(entry) => {
            if entry.kind != AuxKind::Json {
                return Err(McfError::Integrity(
                    "provenance.v1 entry must have JSON kind".to_string(),
                ));
            }
            let parsed: Provenance = serde_json::from_slice(entry.payload)
                .map_err(|err| McfError::Integrity(format!("parse provenance.v1: {err}")))?;
            Some(parsed)
        }
        None => None,
    };
    Ok((manifest, provenance))
}

/// Parses the optional `quality.v1` entry from a container's `0x0108 AuxData`
/// section.
pub fn read_quality_receipt(file: &File) -> Result<Option<QualityReceipt>> {
    let Some(raw) = file.read_metadata_section(SectionType::AUX_DATA)? else {
        return Ok(None);
    };
    let aux = AuxData::parse(&raw)?;
    let Some(entry) = aux.get(QUALITY_ENTRY_NAME) else {
        return Ok(None);
    };
    if entry.kind != AuxKind::Json {
        return Err(McfError::Integrity(
            "quality.v1 entry must have JSON kind".to_string(),
        ));
    }
    let parsed: QualityReceipt = serde_json::from_slice(entry.payload)
        .map_err(|err| McfError::Integrity(format!("parse quality.v1: {err}")))?;
    if parsed.version != QUALITY_RECEIPT_VERSION {
        return Err(McfError::Integrity(format!(
            "unsupported quality.v1 schema version {}",
            parsed.version
        )));
    }
    Ok(Some(parsed))
}

/// Inserts or replaces a single named entry in section `0x0108 AuxData` without
/// altering any non-`AuxData` section offset, size, or `root_digest`.
pub fn upsert_aux_entry_file(path: impl AsRef<Path>, entry: AuxEntryRecord) -> Result<()> {
    if entry.name.is_empty() || entry.name.len() > MAX_AUX_NAME_LEN {
        return Err(McfError::InvalidInput(
            "mcf: auxdata entry name length invalid",
        ));
    }
    let path = path.as_ref();
    let file = File::open(path)?;
    if let Some(split) = crate::split::read_split_manifest(&file)?
        && split.flags & crate::split::SPLIT_MANIFEST_FLAG_PRIMARY == 0
    {
        return Err(McfError::InvalidInput(
            "mcf: cannot update AuxData on a secondary split shard; pass shard 1",
        ));
    }
    let header = *file.header();
    let non_aux: Vec<Section> = file
        .sections()
        .iter()
        .copied()
        .filter(|s| s.ty != SectionType::AUX_DATA)
        .collect();
    let old_aux_offset = file.section(SectionType::AUX_DATA).map(|s| s.offset);

    let mut records = Vec::new();
    if let Some(raw) = file.read_metadata_section(SectionType::AUX_DATA)? {
        let aux = AuxData::parse(&raw)?;
        for existing in aux.entries() {
            if existing.name == entry.name {
                continue;
            }
            records.push(AuxEntryRecord {
                name: existing.name.to_string(),
                kind: existing.kind,
                payload: existing.payload.to_vec(),
            });
        }
    }
    drop(file);

    records.push(entry);
    let new_aux = encode_aux_data(&records)?;

    let mut start = HEADER_SIZE as u64;
    for section in &non_aux {
        let end = section
            .offset
            .checked_add(section.size)
            .ok_or(McfError::Corrupt("section range overflow"))?;
        if end > start {
            start = end;
        }
    }
    if let Some(prev_off) = old_aux_offset
        && prev_off < start
    {
        return Err(McfError::InvalidInput(
            "mcf: cannot update non-trailing AuxData section in place",
        ));
    }
    let aux_offset = start
        .checked_add(7)
        .ok_or(McfError::Corrupt("auxdata offset overflow"))?
        & !7;
    let aux_size = new_aux.len() as u64;
    let aux_end = aux_offset
        .checked_add(aux_size)
        .ok_or(McfError::Corrupt("auxdata end overflow"))?;
    let dir_offset = aux_end
        .checked_add(7)
        .ok_or(McfError::Corrupt("section directory offset overflow"))?
        & !7;

    let mut updated_sections = non_aux;
    updated_sections.push(Section {
        ty: SectionType::AUX_DATA,
        version: AUX_DATA_VERSION,
        offset: aux_offset,
        size: aux_size,
    });
    updated_sections.sort_by_key(|s| s.ty.0);

    let section_count = u32::try_from(updated_sections.len())
        .map_err(|_| McfError::InvalidInput("mcf: too many sections"))?;
    let mut dir_bytes = Vec::with_capacity(updated_sections.len() * SECTION_SIZE);
    for section in &updated_sections {
        dir_bytes.extend_from_slice(&section.encode());
    }
    let new_file_size = dir_offset
        .checked_add(dir_bytes.len() as u64)
        .ok_or(McfError::Corrupt("file size overflow"))?;

    let mut out = OpenOptions::new().read(true).write(true).open(path)?;
    let pre_pad = (aux_offset - start) as usize;
    out.seek(SeekFrom::Start(start))?;
    if pre_pad > 0 {
        out.write_all(&[0u8; 8][..pre_pad])?;
    }
    out.write_all(&new_aux)?;
    let post_pad = (dir_offset - aux_end) as usize;
    if post_pad > 0 {
        out.write_all(&[0u8; 8][..post_pad])?;
    }
    out.write_all(&dir_bytes)?;
    out.set_len(new_file_size)?;

    let new_header = Header {
        magic: header.magic,
        major: header.major,
        minor: header.minor,
        header_size: header.header_size,
        section_count,
        section_dir_offset: dir_offset,
        file_size: new_file_size,
        flags: header.flags,
    };
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&new_header.encode())?;
    out.sync_all()?;
    Ok(())
}

/// Validates and writes a `quality.v1` JSON receipt into a container's
/// `0x0108 AuxData` section in place.
pub fn write_quality_receipt_file(path: impl AsRef<Path>, receipt: &QualityReceipt) -> Result<()> {
    if receipt.version != QUALITY_RECEIPT_VERSION {
        return Err(McfError::Integrity(format!(
            "unsupported quality.v1 schema version {}",
            receipt.version
        )));
    }
    let payload = serde_json::to_vec(receipt)
        .map_err(|err| McfError::Integrity(format!("encode quality.v1: {err}")))?;
    upsert_aux_entry_file(
        path,
        AuxEntryRecord {
            name: QUALITY_ENTRY_NAME.to_string(),
            kind: AuxKind::Json,
            payload,
        },
    )
}

/// Validates container structure, tensor store invariants, and (when present)
/// its `integrity.v1` cryptographic manifest.
pub fn verify_container(file: &File, mode: VerifyMode) -> Result<VerifyReport> {
    if file.section(SectionType::SPLIT_MANIFEST).is_some() {
        return Err(McfError::InvalidInput(
            "mcf: split container must be verified with verify_container_set",
        ));
    }
    if let Some(idx_sec) = file.section(SectionType::TENSOR_INDEX) {
        let max_idx = section_size_limit(SectionType::TENSOR_INDEX).unwrap_or(256 << 20);
        if file.data().is_some() {
            let idx_bytes = file.section_data_bounded(idx_sec, max_idx)?;
            let index = TensorIndex::parse(idx_bytes)?;
            validate_tensor_store(file, &index)?;
        } else {
            let idx_bytes = file.read_section_bounded(idx_sec, max_idx)?;
            let index = TensorIndex::parse(&idx_bytes)?;
            validate_tensor_store(file, &index)?;
        }
    }
    verify_primary_integrity(file, mode)
}

/// Validates a single-file or split [`ContainerSet`], including all secondary
/// shard sizes, `SplitManifest` bindings, and (in [`VerifyMode::Full`])
/// SHA-256 digests of every secondary shard.
pub fn verify_container_set(set: &ContainerSet, mode: VerifyMode) -> Result<VerifyReport> {
    if !set.is_split() {
        return verify_container(set.primary(), mode);
    }
    let primary = set.primary();
    let idx_sec = primary
        .section(SectionType::TENSOR_INDEX)
        .ok_or(McfError::Corrupt("split container missing TensorIndex"))?;
    let max_idx = section_size_limit(SectionType::TENSOR_INDEX).unwrap_or(256 << 20);
    if primary.data().is_some() {
        let idx_bytes = primary.section_data_bounded(idx_sec, max_idx)?;
        let index = TensorIndex::parse(idx_bytes)?;
        validate_split_tensor_store(set, &index)?;
    } else {
        let idx_bytes = primary.read_section_bounded(idx_sec, max_idx)?;
        let index = TensorIndex::parse(&idx_bytes)?;
        validate_split_tensor_store(set, &index)?;
    }

    if mode == VerifyMode::Full {
        let manifest = set
            .manifest()
            .ok_or(McfError::Corrupt("split container missing SplitManifest"))?;
        manifest
            .shards
            .par_iter()
            .skip(1)
            .try_for_each(|entry| -> Result<()> {
                let shard = set.shard(entry.shard_index)?;
                let got = hash_file_sha256_bytes(shard)?;
                if got != entry.sha256 {
                    return Err(McfError::Integrity(format!(
                        "split shard {} ({}) SHA-256 mismatch (tampered or corrupted)",
                        entry.shard_index + 1,
                        entry.name
                    )));
                }
                Ok(())
            })?;
    }

    verify_primary_integrity(primary, mode)
}

fn hash_file_sha256_bytes(file: &File) -> Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    if let Some(data) = file.data() {
        hasher.update(data);
        return Ok(hasher.finalize().into());
    }
    const BUF_SIZE: u64 = 4 * 1024 * 1024;
    let total = file.len();
    let mut offset = 0u64;
    let mut buf = vec![0u8; BUF_SIZE as usize];
    while offset < total {
        let chunk = (total - offset).min(BUF_SIZE) as usize;
        file.read_range_into(offset, &mut buf[..chunk])?;
        hasher.update(&buf[..chunk]);
        offset += chunk as u64;
    }
    Ok(hasher.finalize().into())
}

fn verify_primary_integrity(file: &File, mode: VerifyMode) -> Result<VerifyReport> {
    let chat_template_sha256 = extract_chat_template_sha256(file);
    let (manifest_opt, provenance) = read_integrity_metadata(file)?;
    let Some(manifest) = manifest_opt else {
        return Ok(VerifyReport {
            status: IntegrityStatus::Absent,
            root_digest: None,
            sections_checked: 0,
            tensor_chunks_checked: 0,
            tensor_chunks_total: 0,
            provenance,
            chat_template_sha256,
        });
    };

    if manifest.version != INTEGRITY_MANIFEST_VERSION {
        return Err(McfError::Integrity(format!(
            "unsupported integrity.v1 schema version {}",
            manifest.version
        )));
    }
    if manifest.alg != "blake3" {
        return Err(McfError::Integrity(format!(
            "unsupported integrity algorithm {:?}",
            manifest.alg
        )));
    }

    let mut non_aux: Vec<Section> = file
        .sections()
        .iter()
        .copied()
        .filter(|s| s.ty != SectionType::AUX_DATA)
        .collect();
    non_aux.sort_by_key(|s| s.ty.0);

    let header = file.header();
    let expected_binding = compute_header_binding(
        header.major,
        header.minor,
        header.header_size,
        header.flags,
        &non_aux,
    );
    if manifest.header_binding != expected_binding {
        return Err(McfError::Integrity(
            "header or section directory was modified after packing".to_string(),
        ));
    }

    let expected_root = compute_root_digest(
        &manifest.header_binding,
        &manifest.sections,
        manifest.tensor_data.as_ref(),
    );
    if manifest.root_digest != expected_root {
        return Err(McfError::Integrity(
            "integrity manifest root_digest does not match its entries".to_string(),
        ));
    }

    // Verify every non-TensorData section listed in the container matches the manifest.
    let mut sections_checked = 0usize;
    let mut expected_keys = BTreeMap::new();
    for section in &non_aux {
        if section.ty == SectionType::TENSOR_DATA {
            continue;
        }
        let key = section_key(section.ty);
        let want = manifest.sections.get(&key).ok_or_else(|| {
            McfError::Integrity(format!(
                "section {} ({key}) missing from manifest",
                section.ty
            ))
        })?;
        if want.size != section.size {
            return Err(McfError::Integrity(format!(
                "section {} size mismatch: container {} != manifest {}",
                section.ty, section.size, want.size
            )));
        }
        let got = hash_section_from_mcf(file, section)?;
        if got != want.digest {
            return Err(McfError::Integrity(format!(
                "section {} ({key}) digest mismatch (file tampered or corrupted)",
                section.ty
            )));
        }
        expected_keys.insert(key, ());
        sections_checked += 1;
    }
    if expected_keys.len() != manifest.sections.len() {
        return Err(McfError::Integrity(
            "manifest lists section(s) absent from container".to_string(),
        ));
    }

    // Verify TensorData presence, size, chunk count, and (in Full mode) chunk digests.
    let td_section = file.section(SectionType::TENSOR_DATA);
    let (chunks_checked, chunks_total) = match (td_section, manifest.tensor_data.as_ref()) {
        (None, None) => (0, 0),
        (Some(_), None) | (None, Some(_)) => {
            return Err(McfError::Integrity(
                "TensorData presence disagrees with integrity manifest".to_string(),
            ));
        }
        (Some(sec), Some(td)) => {
            if td.chunk_size == 0 || td.chunks.len() > MAX_TENSOR_CHUNKS {
                return Err(McfError::Integrity(
                    "invalid TensorData chunk parameters in manifest".to_string(),
                ));
            }
            if sec.size != td.size {
                return Err(McfError::Integrity(format!(
                    "TensorData size mismatch: container {} != manifest {}",
                    sec.size, td.size
                )));
            }
            let expected_chunks = expected_chunk_count(sec.size, td.chunk_size)?;
            if td.chunks.len() != expected_chunks {
                return Err(McfError::Integrity(format!(
                    "TensorData chunk count mismatch: expected {expected_chunks}, manifest has {}",
                    td.chunks.len()
                )));
            }
            let recomputed_root = compute_tensor_root(&td.chunks, td.size)?;
            if recomputed_root != td.root {
                return Err(McfError::Integrity(
                    "TensorData chunk root does not match chunk list".to_string(),
                ));
            }
            match mode {
                VerifyMode::Fast => (0, td.chunks.len()),
                VerifyMode::Full => {
                    verify_tensor_chunks(file, sec, td)?;
                    (td.chunks.len(), td.chunks.len())
                }
            }
        }
    };

    Ok(VerifyReport {
        status: match mode {
            VerifyMode::Fast => IntegrityStatus::VerifiedFast,
            VerifyMode::Full => IntegrityStatus::VerifiedFull,
        },
        root_digest: Some(manifest.root_digest),
        sections_checked,
        tensor_chunks_checked: chunks_checked,
        tensor_chunks_total: chunks_total,
        provenance,
        chat_template_sha256,
    })
}

/// Streams a file on disk and returns its lowercase hex SHA-256 digest
/// (matching Hugging Face Git-LFS / Xet OIDs and `sha256sum`).
pub fn file_sha256(path: impl AsRef<Path>) -> Result<(String, u64)> {
    let mut file = StdFile::open(path.as_ref())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex_encode(&hasher.finalize()), total))
}

/// Computes the lowercase hex SHA-256 of an arbitrary byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex_encode(&digest)
}

/// Extracts and hashes `chat_template` from `TOKENIZER_CONFIG_JSON` if present.
pub fn extract_chat_template_sha256(file: &File) -> Option<String> {
    let raw = file
        .read_metadata_section(SectionType::TOKENIZER_CONFIG_JSON)
        .ok()??;
    let parsed: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let tpl = parsed.get("chat_template")?.as_str()?;
    if tpl.is_empty() {
        return None;
    }
    Some(sha256_hex(tpl.as_bytes()))
}

fn section_key(ty: SectionType) -> String {
    format!("0x{:04X}", ty.0)
}

fn compute_header_binding(
    major: u16,
    minor: u16,
    header_size: u32,
    flags: u64,
    sorted_non_aux_sections: &[Section],
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(HEADER_BINDING_DOMAIN);
    hasher.update(&major.to_le_bytes());
    hasher.update(&minor.to_le_bytes());
    hasher.update(&header_size.to_le_bytes());
    hasher.update(&flags.to_le_bytes());
    hasher.update(&(sorted_non_aux_sections.len() as u32).to_le_bytes());
    for section in sorted_non_aux_sections {
        hasher.update(&section.ty.0.to_le_bytes());
        hasher.update(&section.version.to_le_bytes());
        hasher.update(&section.offset.to_le_bytes());
        hasher.update(&section.size.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn compute_root_digest(
    header_binding: &str,
    sections: &BTreeMap<String, SectionDigest>,
    tensor_data: Option<&ChunkedDigest>,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(ROOT_DIGEST_DOMAIN);
    hasher.update(header_binding.as_bytes());
    hasher.update(&[0]);
    for (key, entry) in sections {
        hasher.update(key.as_bytes());
        hasher.update(&[0]);
        hasher.update(&entry.size.to_le_bytes());
        hasher.update(entry.digest.as_bytes());
        hasher.update(&[0]);
    }
    if let Some(td) = tensor_data {
        hasher.update(b"TENSOR_DATA\0");
        hasher.update(&td.size.to_le_bytes());
        hasher.update(&td.chunk_size.to_le_bytes());
        hasher.update(td.root.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn expected_chunk_count(size: u64, chunk_size: u64) -> Result<usize> {
    if size == 0 {
        return Ok(0);
    }
    usize::try_from(size.div_ceil(chunk_size))
        .map_err(|_| McfError::Integrity("TensorData chunk count overflow".to_string()))
}

fn compute_tensor_root(chunks: &[String], size: u64) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(TENSOR_ROOT_DOMAIN);
    hasher.update(&size.to_le_bytes());
    hasher.update(&(chunks.len() as u64).to_le_bytes());
    for hex in chunks {
        let bytes = hex_decode(hex)
            .ok_or_else(|| McfError::Integrity("invalid hex chunk digest".to_string()))?;
        if bytes.len() != 32 {
            return Err(McfError::Integrity(
                "chunk digest must be 32 bytes".to_string(),
            ));
        }
        hasher.update(&bytes);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn hash_slice_blake3(slice: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new();
    if slice.len() >= 256 * 1024 {
        hasher.update_rayon(slice);
    } else {
        hasher.update(slice);
    }
    hasher.finalize().to_hex().to_string()
}

fn hash_tensor_data_slice(slice: &[u8], chunk_size: u64) -> ChunkedDigest {
    let step = chunk_size as usize;
    let chunks: Vec<String> = if slice.is_empty() {
        Vec::new()
    } else {
        slice
            .par_chunks(step)
            .map(|chunk| blake3::hash(chunk).to_hex().to_string())
            .collect()
    };
    let root = compute_tensor_root(&chunks, slice.len() as u64).unwrap_or_default();
    ChunkedDigest {
        size: slice.len() as u64,
        chunk_size,
        chunks,
        root,
    }
}

fn hash_range_file(file: &StdFile, offset: u64, size: u64) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; (size.min(4 * 1024 * 1024)) as usize];
    let mut pos = 0u64;
    while pos < size {
        let take = ((size - pos).min(buf.len() as u64)) as usize;
        read_exact_at_file(file, offset + pos, &mut buf[..take])?;
        hasher.update(&buf[..take]);
        pos += take as u64;
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn hash_tensor_data_file(
    file: &StdFile,
    section: &Section,
    chunk_size: u64,
) -> Result<ChunkedDigest> {
    let count = expected_chunk_count(section.size, chunk_size)?;
    let chunks: Vec<String> = (0..count)
        .into_par_iter()
        .map(|idx| -> Result<String> {
            let rel = (idx as u64) * chunk_size;
            let len = (section.size - rel).min(chunk_size);
            hash_range_file(file, section.offset + rel, len)
        })
        .collect::<Result<Vec<_>>>()?;
    let root = compute_tensor_root(&chunks, section.size)?;
    Ok(ChunkedDigest {
        size: section.size,
        chunk_size,
        chunks,
        root,
    })
}

fn hash_section_from_mcf(file: &File, section: &Section) -> Result<String> {
    if let Ok(bytes) = file.section_data(section) {
        return Ok(hash_slice_blake3(bytes));
    }
    // Streaming read for file-backed containers (no full-section copy).
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; (section.size.min(4 * 1024 * 1024)) as usize];
    let mut pos = 0u64;
    while pos < section.size {
        let take = ((section.size - pos).min(buf.len() as u64)) as usize;
        file.read_range_into(section.offset + pos, &mut buf[..take])?;
        hasher.update(&buf[..take]);
        pos += take as u64;
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn verify_tensor_chunks(file: &File, section: &Section, td: &ChunkedDigest) -> Result<()> {
    if let Ok(bytes) = file.section_data(section) {
        let step = usize::try_from(td.chunk_size)
            .map_err(|_| McfError::Integrity("chunk_size too large for platform".to_string()))?;
        let mismatch = td
            .chunks
            .par_iter()
            .enumerate()
            .find_map_first(|(idx, want)| {
                let start = idx * step;
                let end = start.saturating_add(step).min(bytes.len());
                let got = blake3::hash(&bytes[start..end]).to_hex();
                (got.as_str() != want.as_str()).then_some(idx)
            });
        if let Some(idx) = mismatch {
            return Err(McfError::Integrity(format!(
                "TensorData chunk {idx} digest mismatch (weights tampered or corrupted)"
            )));
        }
        return Ok(());
    }

    // File-backed parallel verification without mmap.
    let mismatch: Result<Option<usize>> = (0..td.chunks.len())
        .into_par_iter()
        .try_fold(
            || None,
            |acc, idx| -> Result<Option<usize>> {
                if acc.is_some() {
                    return Ok(acc);
                }
                let rel = (idx as u64) * td.chunk_size;
                let len = (section.size - rel).min(td.chunk_size);
                let mut hasher = blake3::Hasher::new();
                let mut buf = vec![0u8; (len.min(2 * 1024 * 1024)) as usize];
                let mut pos = 0u64;
                while pos < len {
                    let take = ((len - pos).min(buf.len() as u64)) as usize;
                    file.read_range_into(section.offset + rel + pos, &mut buf[..take])?;
                    hasher.update(&buf[..take]);
                    pos += take as u64;
                }
                let got = hasher.finalize().to_hex();
                if got.as_str() != td.chunks[idx].as_str() {
                    Ok(Some(idx))
                } else {
                    Ok(None)
                }
            },
        )
        .try_reduce(|| None, |a, b| Ok(a.or(b)));
    if let Some(idx) = mismatch? {
        return Err(McfError::Integrity(format!(
            "TensorData chunk {idx} digest mismatch (weights tampered or corrupted)"
        )));
    }
    Ok(())
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

pub(crate) fn hex_decode(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &[hi_b, lo_b] in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(hi_b)?;
        let lo = hex_nibble(lo_b)?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::Writer;

    fn temp_mcf_path(label: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "mantle_mcf_quality_{label}_{}_{nanos}.mcf",
            std::process::id()
        ))
    }

    fn sample_receipt(mean_kl: f64) -> QualityReceipt {
        let mut role_dtypes = BTreeMap::new();
        role_dtypes.insert("attention".to_string(), "q8".to_string());
        QualityReceipt {
            version: QUALITY_RECEIPT_VERSION,
            reference_root_digest: Some("abc123".to_string()),
            reference_source_revision: Some("rev1".to_string()),
            corpus: Some("wikitext-2".to_string()),
            positions: 512,
            backend: Some("cuda".to_string()),
            cache_type: Some("f16".to_string()),
            specache: true,
            mean_kl,
            median_kl: mean_kl * 0.5,
            p99_kl: mean_kl * 3.0,
            max_kl: mean_kl * 5.0,
            top1_agree: 0.99,
            ref_ppl: 6.1,
            model_ppl: 6.2,
            role_dtypes,
        }
    }

    #[test]
    fn quality_receipt_add_without_existing_aux() {
        let path = temp_mcf_path("no_aux");
        let file = StdFile::create(&path).expect("create");
        let mut writer = Writer::new(file).expect("writer");
        writer
            .write_section(SectionType::HF_CONFIG_JSON, 1, br#"{"ok":true}"#)
            .expect("write section");
        writer.finalise().expect("finalise");

        let receipt = sample_receipt(0.012);
        write_quality_receipt_file(&path, &receipt).expect("write receipt");

        let reopened = File::open(&path).expect("reopen");
        assert_eq!(
            read_quality_receipt(&reopened).expect("read"),
            Some(receipt)
        );
        let preserved = extract_preserved_aux_entries(&reopened).expect("preserved");
        assert!(preserved.is_empty());
        drop(reopened);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn quality_receipt_replace_preserves_root_digest() {
        let path = temp_mcf_path("replace");
        let file = StdFile::create(&path).expect("create");
        let mut writer = Writer::new(file).expect("writer");
        writer
            .write_section(SectionType::HF_CONFIG_JSON, 1, br#"{"ok":true}"#)
            .expect("write config");
        let sections = writer.sections().to_vec();
        let minor = writer.minor();
        let flags = writer.flags();
        let raw_file = StdFile::open(&path).expect("open raw");
        let real_manifest =
            build_integrity_from_file(&raw_file, minor, flags, &sections).expect("manifest");
        drop(raw_file);
        let aux = encode_integrity_aux_section(&real_manifest, None, &[]).expect("aux");
        writer
            .write_section(SectionType::AUX_DATA, AUX_DATA_VERSION, &aux)
            .expect("write aux");
        writer.finalise().expect("finalise");

        let before = verify_container(&File::open(&path).expect("open"), VerifyMode::Full)
            .expect("verify before");
        assert_eq!(before.status, IntegrityStatus::VerifiedFull);

        let first = sample_receipt(0.02);
        write_quality_receipt_file(&path, &first).expect("write first");
        let after_first = verify_container(&File::open(&path).expect("open"), VerifyMode::Full)
            .expect("verify after first");
        assert_eq!(after_first.status, IntegrityStatus::VerifiedFull);
        assert_eq!(after_first.root_digest, before.root_digest);
        assert_eq!(
            read_quality_receipt(&File::open(&path).expect("open")).expect("read first"),
            Some(first)
        );

        let second = sample_receipt(0.01);
        write_quality_receipt_file(&path, &second).expect("write second");
        let after_second = verify_container(&File::open(&path).expect("open"), VerifyMode::Full)
            .expect("verify after second");
        assert_eq!(after_second.status, IntegrityStatus::VerifiedFull);
        assert_eq!(after_second.root_digest, before.root_digest);
        assert_eq!(
            read_quality_receipt(&File::open(&path).expect("open")).expect("read second"),
            Some(second)
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn upsert_aux_entry_rejects_secondary_split_shard() {
        use crate::split::{
            SPLIT_MANIFEST_VERSION, SPLIT_MIN_MINOR, SplitManifest, encode_split_manifest,
        };

        let path = temp_mcf_path("secondary-shard");
        let file = StdFile::create(&path).expect("create");
        let mut writer = Writer::new(file).expect("writer");
        writer.require_minor(SPLIT_MIN_MINOR).expect("minor");
        let secondary = SplitManifest {
            version: SPLIT_MANIFEST_VERSION,
            flags: 0,
            set_id: [0x11; 32],
            shard_index: 1,
            shard_count: 2,
            shards: Vec::new(),
        };
        let payload = encode_split_manifest(&secondary).expect("encode split");
        writer
            .write_section(SectionType::SPLIT_MANIFEST, 1, &payload)
            .expect("write split");
        writer.finalise().expect("finalise");

        let err = write_quality_receipt_file(&path, &sample_receipt(0.05))
            .expect_err("secondary shard must be rejected");
        assert!(err.to_string().contains("secondary split shard"), "{err}");
        let _ = std::fs::remove_file(path);
    }
}
