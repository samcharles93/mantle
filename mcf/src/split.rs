//! Split container manifests (`0x0005 SplitManifest`, v1.7) and
//! multi-shard [`ContainerSet`] reader.
//!
//! A split container partitions tensor payloads across
//! `<stem>-00001-of-0000N.mcf` .. `<stem>-0000N-of-0000N.mcf`. Every shard is a
//! standalone valid MCF file. Shard 0 (primary) holds all metadata sections,
//! `TensorIndex`, `QuantInfo`, `AuxData`, and the full `SplitManifest` naming
//! every shard along with its exact byte size and SHA-256. Secondary shards
//! hold `TensorData` and a compact `SplitManifest` binding `set_id`,
//! `shard_index`, and `shard_count`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use memmap2::Mmap;

use crate::error::{McfError, Result};
use crate::le;
use crate::reader::{File, section_size_limit};
use crate::section::SectionType;
use crate::tensor_index::{TensorIndex, TensorIndexRecord};

/// On-disk version of `SectionType::SPLIT_MANIFEST`.
pub const SPLIT_MANIFEST_VERSION: u32 = 1;
/// Flag bit 0: set on shard 0 (primary), clear on secondary shards.
pub const SPLIT_MANIFEST_FLAG_PRIMARY: u32 = 1 << 0;
/// Fixed header size of `SplitManifest` in bytes.
pub const SPLIT_MANIFEST_HEADER_SIZE: usize = 52;
/// Fixed entry header size before the UTF-8 shard basename.
const SPLIT_ENTRY_HEADER_SIZE: usize = 48;
/// Minimum MCF header minor version required for split containers.
pub const SPLIT_MIN_MINOR: u16 = 7;
/// Maximum number of shards in a split set (matches 5-digit `-NNNNN-of-NNNNN`).
pub const MAX_SPLIT_SHARDS: u32 = 99_999;
/// Maximum shard basename length in bytes.
pub const MAX_SHARD_NAME_LEN: usize = 256;

const SPLIT_SET_ID_DOMAIN: &[u8] = b"mcf-split-set-v1\0";

/// One shard entry inside a primary `SplitManifest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitShardEntry {
    pub shard_index: u32,
    pub name: String,
    pub file_size: u64,
    pub sha256: [u8; 32],
}

/// Parsed `0x0005 SplitManifest` section payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitManifest {
    pub version: u32,
    pub flags: u32,
    pub set_id: [u8; 32],
    pub shard_index: u32,
    pub shard_count: u32,
    pub shards: Vec<SplitShardEntry>,
}

impl SplitManifest {
    /// True on shard 0 (primary), false on secondary shards.
    pub fn is_primary(&self) -> bool {
        self.flags & SPLIT_MANIFEST_FLAG_PRIMARY != 0
    }

    /// Parses and validates a `SplitManifest` payload from little-endian bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < SPLIT_MANIFEST_HEADER_SIZE {
            return Err(McfError::Corrupt("split manifest header truncated"));
        }
        let version = le::u32_at(bytes, 0).ok_or(McfError::Corrupt("split manifest version"))?;
        if version != SPLIT_MANIFEST_VERSION {
            return Err(McfError::UnsupportedMinor(version));
        }
        let flags = le::u32_at(bytes, 4).ok_or(McfError::Corrupt("split manifest flags"))?;
        if flags & !SPLIT_MANIFEST_FLAG_PRIMARY != 0 {
            return Err(McfError::Corrupt("split manifest has unknown flags"));
        }
        let mut set_id = [0u8; 32];
        set_id.copy_from_slice(&bytes[8..40]);
        let shard_index =
            le::u32_at(bytes, 40).ok_or(McfError::Corrupt("split manifest shard_index"))?;
        let shard_count =
            le::u32_at(bytes, 44).ok_or(McfError::Corrupt("split manifest shard_count"))?;
        let entry_count =
            le::u32_at(bytes, 48).ok_or(McfError::Corrupt("split manifest entry_count"))?;

        if !(2..=MAX_SPLIT_SHARDS).contains(&shard_count) {
            return Err(McfError::Corrupt("split manifest shard_count out of range"));
        }
        if shard_index >= shard_count {
            return Err(McfError::Corrupt("split manifest shard_index out of range"));
        }

        let is_primary = flags & SPLIT_MANIFEST_FLAG_PRIMARY != 0;
        if is_primary {
            if shard_index != 0 {
                return Err(McfError::Corrupt(
                    "primary split manifest must have shard_index 0",
                ));
            }
            if entry_count != shard_count {
                return Err(McfError::Corrupt(
                    "primary split manifest entry_count must equal shard_count",
                ));
            }
        } else {
            if shard_index == 0 {
                return Err(McfError::Corrupt(
                    "secondary split manifest cannot have shard_index 0",
                ));
            }
            if entry_count != 0 {
                return Err(McfError::Corrupt(
                    "secondary split manifest must have entry_count 0",
                ));
            }
            if bytes.len() != SPLIT_MANIFEST_HEADER_SIZE {
                return Err(McfError::Corrupt(
                    "secondary split manifest has trailing bytes",
                ));
            }
            return Ok(Self {
                version,
                flags,
                set_id,
                shard_index,
                shard_count,
                shards: Vec::new(),
            });
        }

        let mut shards = Vec::with_capacity(entry_count as usize);
        let mut seen_names = HashSet::with_capacity(entry_count as usize);
        let mut offset = SPLIT_MANIFEST_HEADER_SIZE;
        for expected_idx in 0..entry_count {
            let hdr_end = offset
                .checked_add(SPLIT_ENTRY_HEADER_SIZE)
                .ok_or(McfError::Corrupt("split manifest entry offset overflow"))?;
            let hdr = bytes
                .get(offset..hdr_end)
                .ok_or(McfError::Corrupt("split manifest entry truncated"))?;
            let entry_shard =
                le::u32_at(hdr, 0).ok_or(McfError::Corrupt("split entry shard_index"))?;
            let name_len = le::u32_at(hdr, 4).ok_or(McfError::Corrupt("split entry name_len"))?;
            let file_size = le::u64_at(hdr, 8).ok_or(McfError::Corrupt("split entry file_size"))?;
            let mut sha256 = [0u8; 32];
            sha256.copy_from_slice(&hdr[16..48]);

            if entry_shard != expected_idx {
                return Err(McfError::Corrupt(
                    "split manifest entry shard_index out of order",
                ));
            }
            let name_len_usize = name_len as usize;
            if name_len_usize == 0 || name_len_usize > MAX_SHARD_NAME_LEN {
                return Err(McfError::Corrupt(
                    "split manifest shard name length invalid",
                ));
            }

            let name_end = hdr_end
                .checked_add(name_len_usize)
                .ok_or(McfError::Corrupt("split manifest name range overflow"))?;
            let name_bytes = bytes
                .get(hdr_end..name_end)
                .ok_or(McfError::Corrupt("split manifest shard name truncated"))?;
            let name = std::str::from_utf8(name_bytes)?.to_string();
            validate_shard_basename(&name)?;
            if !seen_names.insert(name.clone()) {
                return Err(McfError::Corrupt("duplicate shard name in split manifest"));
            }

            if expected_idx == 0 {
                if file_size != 0 || sha256 != [0u8; 32] {
                    return Err(McfError::Corrupt(
                        "split manifest shard 0 must have zero file_size and sha256",
                    ));
                }
            } else if file_size == 0 {
                return Err(McfError::Corrupt(
                    "split manifest secondary shard must have non-zero file_size",
                ));
            }

            let pad = (8 - (name_end % 8)) % 8;
            let padded_end = name_end
                .checked_add(pad)
                .ok_or(McfError::Corrupt("split manifest padding overflow"))?;
            let pad_bytes = bytes
                .get(name_end..padded_end)
                .ok_or(McfError::Corrupt("split manifest entry padding truncated"))?;
            if pad_bytes.iter().any(|&b| b != 0) {
                return Err(McfError::Corrupt(
                    "split manifest entry padding is not zero",
                ));
            }
            offset = padded_end;

            shards.push(SplitShardEntry {
                shard_index: entry_shard,
                name,
                file_size,
                sha256,
            });
        }

        if offset != bytes.len() {
            return Err(McfError::Corrupt("split manifest has trailing bytes"));
        }

        Ok(Self {
            version,
            flags,
            set_id,
            shard_index,
            shard_count,
            shards,
        })
    }

    /// Encodes this manifest into its little-endian `0x0005` section payload.
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode_split_manifest(self)
    }
}

/// Encodes a [`SplitManifest`] into its little-endian binary representation.
pub fn encode_split_manifest(manifest: &SplitManifest) -> Result<Vec<u8>> {
    if manifest.version != SPLIT_MANIFEST_VERSION {
        return Err(McfError::InvalidInput(
            "mcf: unsupported split manifest version",
        ));
    }
    if manifest.flags & !SPLIT_MANIFEST_FLAG_PRIMARY != 0 {
        return Err(McfError::InvalidInput("mcf: unknown split manifest flags"));
    }
    if !(2..=MAX_SPLIT_SHARDS).contains(&manifest.shard_count) {
        return Err(McfError::InvalidInput(
            "mcf: split shard_count must be between 2 and 99999",
        ));
    }
    if manifest.shard_index >= manifest.shard_count {
        return Err(McfError::InvalidInput(
            "mcf: split shard_index out of range",
        ));
    }

    let is_primary = manifest.is_primary();
    if is_primary {
        if manifest.shard_index != 0 {
            return Err(McfError::InvalidInput(
                "mcf: primary split manifest must have shard_index 0",
            ));
        }
        if manifest.shards.len() != manifest.shard_count as usize {
            return Err(McfError::InvalidInput(
                "mcf: primary split manifest shards length must equal shard_count",
            ));
        }
    } else {
        if manifest.shard_index == 0 {
            return Err(McfError::InvalidInput(
                "mcf: secondary split manifest cannot have shard_index 0",
            ));
        }
        if !manifest.shards.is_empty() {
            return Err(McfError::InvalidInput(
                "mcf: secondary split manifest must not carry shard entries",
            ));
        }
    }

    let entry_count = if is_primary { manifest.shard_count } else { 0 };
    let mut out = Vec::with_capacity(SPLIT_MANIFEST_HEADER_SIZE + manifest.shards.len() * 80);
    out.extend_from_slice(&manifest.version.to_le_bytes());
    out.extend_from_slice(&manifest.flags.to_le_bytes());
    out.extend_from_slice(&manifest.set_id);
    out.extend_from_slice(&manifest.shard_index.to_le_bytes());
    out.extend_from_slice(&manifest.shard_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());

    let mut seen_names = HashSet::with_capacity(manifest.shards.len());
    for (idx, entry) in manifest.shards.iter().enumerate() {
        if entry.shard_index as usize != idx {
            return Err(McfError::InvalidInput(
                "mcf: split manifest entries must be in 0..shard_count order",
            ));
        }
        validate_shard_basename(&entry.name)
            .map_err(|_| McfError::InvalidInput("mcf: invalid split shard filename"))?;
        if !seen_names.insert(entry.name.as_str()) {
            return Err(McfError::InvalidInput(
                "mcf: duplicate split shard filename",
            ));
        }
        if idx == 0 {
            if entry.file_size != 0 || entry.sha256 != [0u8; 32] {
                return Err(McfError::InvalidInput(
                    "mcf: split manifest shard 0 must have zero file_size and sha256",
                ));
            }
        } else if entry.file_size == 0 {
            return Err(McfError::InvalidInput(
                "mcf: secondary split shard must have non-zero file_size",
            ));
        }
        let name_len = u32::try_from(entry.name.len())
            .map_err(|_| McfError::InvalidInput("mcf: split shard name too large"))?;
        out.extend_from_slice(&entry.shard_index.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&entry.file_size.to_le_bytes());
        out.extend_from_slice(&entry.sha256);
        out.extend_from_slice(entry.name.as_bytes());
        let pad = (8 - (out.len() % 8)) % 8;
        out.resize(out.len() + pad, 0);
    }

    Ok(out)
}

fn validate_shard_basename(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > MAX_SHARD_NAME_LEN {
        return Err(McfError::Corrupt("split shard name length invalid"));
    }
    if name == "." || name == ".." {
        return Err(McfError::Corrupt("split shard name is dot directory"));
    }
    if name.bytes().any(|b| b == b'/' || b == b'\\' || b == 0) {
        return Err(McfError::Corrupt(
            "split shard name contains path separator or NUL",
        ));
    }
    Ok(())
}

/// Computes a deterministic 32-byte `set_id` from `shard_count` and tensor
/// placement records.
pub fn compute_split_set_id(shard_count: u32, records: &[TensorIndexRecord]) -> [u8; 32] {
    let mut sorted: Vec<&TensorIndexRecord> = records.iter().collect();
    sorted.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));

    let mut hasher = blake3::Hasher::new();
    hasher.update(SPLIT_SET_ID_DOMAIN);
    hasher.update(&shard_count.to_le_bytes());
    hasher.update(&(sorted.len() as u64).to_le_bytes());
    for rec in sorted {
        hasher.update(&(rec.name.len() as u32).to_le_bytes());
        hasher.update(rec.name.as_bytes());
        hasher.update(&rec.dtype.0.to_le_bytes());
        hasher.update(&(rec.shape.len() as u32).to_le_bytes());
        for &d in &rec.shape {
            hasher.update(&d.to_le_bytes());
        }
        hasher.update(&rec.shard_index.to_le_bytes());
        hasher.update(&rec.data_off.to_le_bytes());
        hasher.update(&rec.data_size.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Extracts `(parent_dir, stem)` from an output `.mcf` path, stripping any
/// `.mcf` extension and any trailing `-NNNNN-of-NNNNN` shard suffix.
pub fn split_shard_stem(output: &Path) -> Result<(PathBuf, String)> {
    let file_name = output
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or(McfError::InvalidInput(
            "mcf: output path has no UTF-8 filename",
        ))?;
    let stem = if let Some((base, _, _)) = parse_split_shard_name(file_name) {
        base.to_string()
    } else if let Some(stripped) = file_name.strip_suffix(".mcf") {
        stripped.to_string()
    } else if let Some(stripped) = file_name.strip_suffix(".MCF") {
        stripped.to_string()
    } else {
        file_name.to_string()
    };
    if stem.is_empty() {
        return Err(McfError::InvalidInput("mcf: empty output stem"));
    }
    let dir = match output.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    Ok((dir, stem))
}

/// Formats `<stem>-00001-of-0000N.mcf` for a 0-based `shard_index`.
pub fn split_shard_filename(stem: &str, shard_index: u32, shard_count: u32) -> Result<String> {
    if !(2..=MAX_SPLIT_SHARDS).contains(&shard_count) || shard_index >= shard_count {
        return Err(McfError::InvalidInput(
            "mcf: split shard index out of range",
        ));
    }
    let name = format!("{stem}-{:05}-of-{:05}.mcf", shard_index + 1, shard_count);
    validate_shard_basename(&name)
        .map_err(|_| McfError::InvalidInput("mcf: invalid split shard filename"))?;
    Ok(name)
}

/// Parses `<stem>-NNNNN-of-NNNNN.mcf`, returning `(stem, zero_based_index, count)`.
pub fn parse_split_shard_name(filename: &str) -> Option<(&str, u32, u32)> {
    let base = filename
        .strip_suffix(".mcf")
        .or_else(|| filename.strip_suffix(".MCF"))?;
    let prefix_end = base.len().checked_sub(15)?;
    let bytes = &base.as_bytes()[prefix_end..];
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return None;
    }
    if !bytes[1..6].iter().all(|b| b.is_ascii_digit())
        || !bytes[10..15].iter().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let suffix = std::str::from_utf8(bytes).ok()?;
    let one_based: u32 = suffix[1..6].parse().ok()?;
    let count: u32 = suffix[10..15].parse().ok()?;
    if one_based == 0 || one_based > count || count < 2 {
        return None;
    }
    let stem = &base[..prefix_end];
    if stem.is_empty() {
        return None;
    }
    Some((stem, one_based - 1, count))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenMode {
    Handle,
    Mmap,
}

/// A validated single-file or multi-shard MCF container set.
pub struct ContainerSet {
    primary: File,
    manifest: Option<SplitManifest>,
    base_dir: Option<PathBuf>,
    mode: OpenMode,
    secondary: Vec<OnceLock<File>>,
}

impl ContainerSet {
    /// Opens a single-file or split MCF container using file handles (`Read + Seek`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let primary = File::open(path)?;
        Self::from_primary(primary, path.parent(), OpenMode::Handle)
    }

    /// Opens a single-file or split MCF container through read-only memory maps.
    pub fn map(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let primary = File::map(path)?;
        Self::from_primary(primary, path.parent(), OpenMode::Mmap)
    }

    /// Wraps an already-opened single-file container. Rejects split primary files
    /// because secondary shards cannot be resolved without a directory path.
    pub fn from_file(primary: File) -> Result<Self> {
        if primary.section(SectionType::SPLIT_MANIFEST).is_some() {
            return Err(McfError::InvalidInput(
                "mcf: split container must be opened from path or with all shards",
            ));
        }
        Ok(Self {
            primary,
            manifest: None,
            base_dir: None,
            mode: OpenMode::Handle,
            secondary: Vec::new(),
        })
    }

    /// Wraps an in-memory or pre-opened vector of shards `[shard_0, shard_1, ...]`.
    pub fn from_files(mut files: Vec<File>) -> Result<Self> {
        if files.is_empty() {
            return Err(McfError::InvalidInput("mcf: empty container set"));
        }
        let primary = files.remove(0);
        let Some(manifest) = read_split_manifest(&primary)? else {
            if !files.is_empty() {
                return Err(McfError::InvalidInput(
                    "mcf: extra files passed for non-split container",
                ));
            }
            return Ok(Self {
                primary,
                manifest: None,
                base_dir: None,
                mode: OpenMode::Handle,
                secondary: Vec::new(),
            });
        };
        if !manifest.is_primary() {
            return Err(McfError::InvalidInput(
                "mcf: opened secondary split shard; open shard 1 instead",
            ));
        }
        if files.len() + 1 != manifest.shard_count as usize {
            return Err(McfError::Corrupt(
                "split container shard count does not match provided files",
            ));
        }
        let secondary = files
            .into_iter()
            .enumerate()
            .map(|(offset, file)| {
                let idx = (offset + 1) as u32;
                validate_secondary_shard(&file, &manifest, idx)?;
                let lock = OnceLock::new();
                let _ = lock.set(file);
                Ok(lock)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            primary,
            manifest: Some(manifest),
            base_dir: None,
            mode: OpenMode::Handle,
            secondary,
        })
    }

    fn from_primary(primary: File, parent: Option<&Path>, mode: OpenMode) -> Result<Self> {
        let Some(manifest) = read_split_manifest(&primary)? else {
            return Ok(Self {
                primary,
                manifest: None,
                base_dir: None,
                mode,
                secondary: Vec::new(),
            });
        };
        if !manifest.is_primary() {
            return Err(McfError::InvalidInput(
                "mcf: opened secondary split shard; open shard 1 instead",
            ));
        }
        let base_dir = match parent {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let secondary = (1..manifest.shard_count).map(|_| OnceLock::new()).collect();
        Ok(Self {
            primary,
            manifest: Some(manifest),
            base_dir: Some(base_dir),
            mode,
            secondary,
        })
    }

    pub fn primary(&self) -> &File {
        &self.primary
    }

    pub fn is_split(&self) -> bool {
        self.manifest.is_some()
    }

    pub fn manifest(&self) -> Option<&SplitManifest> {
        self.manifest.as_ref()
    }

    pub fn shard_count(&self) -> u32 {
        self.manifest.as_ref().map_or(1, |m| m.shard_count)
    }

    /// Returns shard `shard_index` (`0` = primary), lazily opening/mapping
    /// secondary shards on first access.
    pub fn shard(&self, shard_index: u32) -> Result<&File> {
        if shard_index == 0 {
            return Ok(&self.primary);
        }
        let Some(manifest) = &self.manifest else {
            return Err(McfError::Corrupt(
                "non-zero shard index in non-split container",
            ));
        };
        let slot = self
            .secondary
            .get((shard_index - 1) as usize)
            .ok_or(McfError::Corrupt("split shard index out of range"))?;
        if let Some(file) = slot.get() {
            return Ok(file);
        }
        let entry = manifest
            .shards
            .get(shard_index as usize)
            .ok_or(McfError::Corrupt("split shard index out of range"))?;
        let base_dir = self
            .base_dir
            .as_ref()
            .ok_or(McfError::Corrupt("split shard base directory missing"))?;
        let path = base_dir.join(&entry.name);
        let file = match self.mode {
            OpenMode::Handle => File::open(&path)?,
            OpenMode::Mmap => File::map(&path)?,
        };
        validate_secondary_shard(&file, manifest, shard_index)?;
        let _ = slot.set(file);
        Ok(slot.get().expect("initialized secondary shard"))
    }

    /// Total byte size across all shards in the set.
    pub fn total_size(&self) -> u64 {
        let mut total = self.primary.len();
        if let Some(manifest) = &self.manifest {
            for entry in manifest.shards.iter().skip(1) {
                total = total.saturating_add(entry.file_size);
            }
        }
        total
    }

    /// Borrowed tensor payload from an in-memory or mapped container set.
    pub fn tensor_data<'a>(&'a self, index: &TensorIndex<'_>, pos: usize) -> Result<&'a [u8]> {
        let entry = index.entry(pos)?;
        let shard = self.shard(entry.shard_index)?;
        let data = shard.data().ok_or(McfError::Corrupt(
            "tensor data requires a mapped or in-memory container",
        ))?;
        let end = entry
            .data_off
            .checked_add(entry.data_size)
            .ok_or(McfError::Corrupt("tensor data range overflow"))?;
        if end > data.len() as u64 {
            return Err(McfError::Corrupt("tensor data out of bounds"));
        }
        let start = usize::try_from(entry.data_off)
            .map_err(|_| McfError::Corrupt("tensor data out of bounds"))?;
        let end =
            usize::try_from(end).map_err(|_| McfError::Corrupt("tensor data out of bounds"))?;
        data.get(start..end)
            .ok_or(McfError::Corrupt("tensor data out of bounds"))
    }

    /// Copies a tensor payload out of any container backing (`Read + Seek`, mmap, or memory).
    pub fn read_tensor_data(&self, index: &TensorIndex<'_>, pos: usize) -> Result<Vec<u8>> {
        let entry = index.entry(pos)?;
        let shard = self.shard(entry.shard_index)?;
        shard.read_range(entry.data_off, entry.data_size)
    }

    /// Shared read-only memory mapping for `shard_index`, if opened with [`Self::map`].
    pub fn mapped_shard(&self, shard_index: u32) -> Result<Option<Arc<Mmap>>> {
        Ok(self.shard(shard_index)?.mapped())
    }
}

/// Reads and parses `SectionType::SPLIT_MANIFEST` from `file`, if present.
/// Enforces `header().minor >= SPLIT_MIN_MINOR` whenever the section exists.
pub fn read_split_manifest(file: &File) -> Result<Option<SplitManifest>> {
    let Some(section) = file.section(SectionType::SPLIT_MANIFEST) else {
        return Ok(None);
    };
    if file.header().minor < SPLIT_MIN_MINOR {
        return Err(McfError::Corrupt(
            "split manifest requires header minor version >= 7",
        ));
    }
    let limit = section_size_limit(SectionType::SPLIT_MANIFEST).unwrap_or(16 << 20);
    let bytes = file.read_section_bounded(section, limit)?;
    Ok(Some(SplitManifest::parse(&bytes)?))
}

fn validate_secondary_shard(
    file: &File,
    primary_manifest: &SplitManifest,
    expected_index: u32,
) -> Result<()> {
    let entry = primary_manifest
        .shards
        .get(expected_index as usize)
        .ok_or(McfError::Corrupt("split shard index out of range"))?;
    if file.header().minor < SPLIT_MIN_MINOR {
        return Err(McfError::Corrupt(
            "secondary split shard requires header minor >= 7",
        ));
    }
    if file.len() != entry.file_size {
        return Err(McfError::Corrupt(
            "secondary split shard file size does not match SplitManifest",
        ));
    }
    let manifest = read_split_manifest(file)?.ok_or(McfError::Corrupt(
        "secondary split shard missing SplitManifest section",
    ))?;
    if manifest.is_primary() {
        return Err(McfError::Corrupt(
            "secondary split shard has PRIMARY flag set",
        ));
    }
    if manifest.set_id != primary_manifest.set_id {
        return Err(McfError::Corrupt(
            "secondary split shard set_id does not match primary SplitManifest",
        ));
    }
    if manifest.shard_count != primary_manifest.shard_count {
        return Err(McfError::Corrupt(
            "secondary split shard shard_count does not match primary SplitManifest",
        ));
    }
    if manifest.shard_index != expected_index {
        return Err(McfError::Corrupt(
            "secondary split shard shard_index does not match expected index",
        ));
    }
    Ok(())
}
