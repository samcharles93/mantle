//! Shared split-container staging and finalisation for `pack` and `quantize`.

use std::fs;
use std::path::{Path, PathBuf};

use mcf::{
    AUX_DATA_VERSION, AuxEntryRecord, DType, FLAG_TENSOR_DATA_ALIGNED64, McfError, Provenance,
    QUANT_INFO_VERSION, SPLIT_MANIFEST_FLAG_PRIMARY, SPLIT_MANIFEST_VERSION, SPLIT_MIN_MINOR,
    SectionType, SplitManifest, SplitShardEntry, TENSOR_INDEX_VERSION, TensorIndexRecord, Writer,
    build_integrity_from_file, compute_split_set_id, encode_aux_data, encode_integrity_aux_section,
    encode_split_manifest, encode_tensor_index_section, file_sha256, split_shard_filename,
    split_shard_stem,
};

use crate::staged::StagedOutput;

/// Parses a human-friendly byte size (`1024`, `512M`, `4G`, `4GiB`, etc.).
pub(crate) fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty size".to_string());
    }
    let split_at = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let (num_str, suffix) = trimmed.split_at(split_at);
    if num_str.is_empty() {
        return Err(format!("invalid byte size {raw:?}"));
    }
    let value: u64 = num_str
        .parse()
        .map_err(|_| format!("invalid integer in byte size {raw:?}"))?;
    let unit = suffix.trim().to_ascii_lowercase();
    let mult: u64 = match unit.as_str() {
        "" | "b" => 1,
        "k" | "kb" => 1_000,
        "kib" => 1024,
        "m" | "mb" => 1_000_000,
        "mib" => 1024 * 1024,
        "g" | "gb" => 1_000_000_000,
        "gib" => 1024 * 1024 * 1024,
        "t" | "tb" => 1_000_000_000_000,
        "tib" => 1024 * 1024 * 1024 * 1024,
        _ => return Err(format!("unknown size unit {suffix:?} in {raw:?}")),
    };
    let bytes = value
        .checked_mul(mult)
        .ok_or_else(|| format!("byte size overflow in {raw:?}"))?;
    if bytes < 1024 {
        return Err(format!(
            "split size must be at least 1024 bytes (got {bytes})"
        ));
    }
    Ok(bytes)
}

/// Coordinates writing tensor payloads across one or more staged MCF shards.
pub(crate) struct SplitTracker {
    output: PathBuf,
    split_size: Option<u64>,
    stem_dir: PathBuf,
    stem: String,
    staged: Vec<StagedOutput>,
    finished_writers: Vec<Writer<fs::File>>,
    shard_tensors: Vec<usize>,
    shard_aligned64: Vec<bool>,
    shard_min_minor: Vec<u16>,
}

impl SplitTracker {
    pub(crate) fn new(
        output: PathBuf,
        primary_staged: StagedOutput,
        split_size: Option<u64>,
    ) -> Result<Self, McfError> {
        let (stem_dir, stem) = if split_size.is_some() {
            split_shard_stem(&output)?
        } else {
            (
                output
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf(),
                String::new(),
            )
        };
        Ok(Self {
            output,
            split_size,
            stem_dir,
            stem,
            staged: vec![primary_staged],
            finished_writers: Vec::new(),
            shard_tensors: vec![0],
            shard_aligned64: vec![false],
            shard_min_minor: vec![0],
        })
    }

    pub(crate) fn current_shard(&self) -> u32 {
        (self.staged.len() - 1) as u32
    }

    pub(crate) fn current_path(&self) -> &Path {
        self.staged.last().expect("at least primary shard").path()
    }

    pub(crate) fn needs_roll(
        &self,
        current_abs_offset: u64,
        align: u64,
        tensor_bytes: u64,
    ) -> bool {
        let Some(limit) = self.split_size else {
            return false;
        };
        if *self.shard_tensors.last().unwrap_or(&0) == 0 {
            return false;
        }
        let pad = if align > 1 {
            let rem = current_abs_offset % align;
            if rem == 0 { 0 } else { align - rem }
        } else {
            0
        };
        current_abs_offset
            .saturating_add(pad)
            .saturating_add(tensor_bytes)
            > limit
    }

    pub(crate) fn advance_shard(
        &mut self,
        prev_writer: Writer<fs::File>,
    ) -> Result<Writer<fs::File>, McfError> {
        self.finished_writers.push(prev_writer);
        let next_idx = self.staged.len();
        let temp_dest = self
            .stem_dir
            .join(format!("{}.shard-{next_idx}.mcf", self.stem));
        let (staged, file) = StagedOutput::create(&temp_dest)?;
        let writer = Writer::new(file)?;
        self.staged.push(staged);
        self.shard_tensors.push(0);
        self.shard_aligned64.push(false);
        self.shard_min_minor.push(0);
        Ok(writer)
    }

    pub(crate) fn record_tensor(&mut self, dtype: DType) {
        if let Some(count) = self.shard_tensors.last_mut() {
            *count += 1;
        }
        if dtype.requires_aligned64()
            && let Some(flag) = self.shard_aligned64.last_mut()
        {
            *flag = true;
        }
        let min_minor = dtype.min_minor();
        if let Some(minor) = self.shard_min_minor.last_mut() {
            *minor = (*minor).max(min_minor);
        }
    }

    pub(crate) fn finalise_all(
        mut self,
        last_writer: Writer<fs::File>,
        records: &[TensorIndexRecord],
        quant_section: Option<&[u8]>,
        extra_aux: &[AuxEntryRecord],
        include_integrity: bool,
        provenance: Option<&Provenance>,
    ) -> Result<Vec<PathBuf>, McfError> {
        self.finished_writers.push(last_writer);
        let shard_count = u32::try_from(self.finished_writers.len())
            .map_err(|_| McfError::InvalidInput("mcf: too many split shards"))?;

        let mut writers = self.finished_writers;
        let mut primary_w = writers.remove(0);

        let any_aligned64 = self.shard_aligned64.iter().any(|&v| v);
        let max_minor = self.shard_min_minor.iter().copied().max().unwrap_or(0);
        if any_aligned64 {
            primary_w.add_flags(FLAG_TENSOR_DATA_ALIGNED64)?;
        }
        primary_w.require_minor(max_minor)?;

        if shard_count == 1 {
            write_primary_metadata(
                &mut primary_w,
                self.staged[0].path(),
                records,
                quant_section,
                extra_aux,
                include_integrity,
                provenance,
            )?;
            primary_w.finalise()?;
            self.staged.remove(0).commit()?;
            return Ok(vec![self.output]);
        }

        primary_w.require_minor(SPLIT_MIN_MINOR)?;
        let set_id = compute_split_set_id(shard_count, records);
        let mut names = Vec::with_capacity(shard_count as usize);
        for idx in 0..shard_count {
            names.push(split_shard_filename(&self.stem, idx, shard_count)?);
        }

        let mut entries = Vec::with_capacity(shard_count as usize);
        entries.push(SplitShardEntry {
            shard_index: 0,
            name: names[0].clone(),
            file_size: 0,
            sha256: [0u8; 32],
        });

        for (offset, mut sec_w) in writers.into_iter().enumerate() {
            let shard_idx = (offset + 1) as u32;
            sec_w.require_minor(SPLIT_MIN_MINOR.max(self.shard_min_minor[shard_idx as usize]))?;
            if self.shard_aligned64[shard_idx as usize] {
                sec_w.add_flags(FLAG_TENSOR_DATA_ALIGNED64)?;
            }
            let compact_manifest = SplitManifest {
                version: SPLIT_MANIFEST_VERSION,
                flags: 0,
                set_id,
                shard_index: shard_idx,
                shard_count,
                shards: Vec::new(),
            };
            sec_w.write_section(
                SectionType::SPLIT_MANIFEST,
                SPLIT_MANIFEST_VERSION,
                &encode_split_manifest(&compact_manifest)?,
            )?;
            sec_w.finalise()?;

            let (sha_hex, file_size) = file_sha256(self.staged[shard_idx as usize].path())?;
            let sha256 = decode_sha256_hex(&sha_hex)?;
            entries.push(SplitShardEntry {
                shard_index: shard_idx,
                name: names[shard_idx as usize].clone(),
                file_size,
                sha256,
            });
        }

        let primary_manifest = SplitManifest {
            version: SPLIT_MANIFEST_VERSION,
            flags: SPLIT_MANIFEST_FLAG_PRIMARY,
            set_id,
            shard_index: 0,
            shard_count,
            shards: entries,
        };
        primary_w.write_section(
            SectionType::SPLIT_MANIFEST,
            SPLIT_MANIFEST_VERSION,
            &encode_split_manifest(&primary_manifest)?,
        )?;
        write_primary_metadata(
            &mut primary_w,
            self.staged[0].path(),
            records,
            quant_section,
            extra_aux,
            include_integrity,
            provenance,
        )?;
        primary_w.finalise()?;

        let mut committed = Vec::with_capacity(shard_count as usize);
        for (staged, name) in self.staged.into_iter().zip(&names) {
            let dest = self.stem_dir.join(name);
            staged.commit_to(&dest)?;
            committed.push(dest);
        }
        Ok(committed)
    }
}

fn write_primary_metadata(
    w: &mut Writer<fs::File>,
    primary_path: &Path,
    records: &[TensorIndexRecord],
    quant_section: Option<&[u8]>,
    extra_aux: &[AuxEntryRecord],
    include_integrity: bool,
    provenance: Option<&Provenance>,
) -> Result<(), McfError> {
    w.write_section(
        SectionType::TENSOR_INDEX,
        TENSOR_INDEX_VERSION,
        &encode_tensor_index_section(records)?,
    )?;
    if let Some(qbytes) = quant_section {
        w.write_section(SectionType::QUANT_INFO, QUANT_INFO_VERSION, qbytes)?;
    }
    if include_integrity {
        let verify_handle = fs::File::open(primary_path)?;
        let manifest =
            build_integrity_from_file(&verify_handle, w.minor(), w.flags(), w.sections())?;
        let aux = encode_integrity_aux_section(&manifest, provenance, extra_aux)?;
        w.write_section(SectionType::AUX_DATA, AUX_DATA_VERSION, &aux)?;
    } else if !extra_aux.is_empty() {
        let aux = encode_aux_data(extra_aux)?;
        w.write_section(SectionType::AUX_DATA, AUX_DATA_VERSION, &aux)?;
    }
    Ok(())
}

fn decode_sha256_hex(hex: &str) -> Result<[u8; 32], McfError> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(McfError::Integrity(
            "invalid SHA-256 hex length".to_string(),
        ));
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let s = std::str::from_utf8(&bytes[i * 2..i * 2 + 2])
            .map_err(|_| McfError::Integrity("invalid SHA-256 hex".to_string()))?;
        *slot = u8::from_str_radix(s, 16)
            .map_err(|_| McfError::Integrity("invalid SHA-256 hex".to_string()))?;
    }
    Ok(out)
}
