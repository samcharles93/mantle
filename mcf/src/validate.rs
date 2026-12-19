//! Cross-section MCF tensor store validation.
//!
//! Validates the invariants shared by every MCF tensor reader (inference load,
//! quantization, probing): required `TensorData` section, 64-byte alignment
//! and header flag consistency for quantized payloads, `QuantInfo` record
//! agreement with the tensor index, per-tensor bounds within `TensorData`,
//! and exact expected payload byte sizes.

use std::collections::HashMap;

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::header::FLAG_TENSOR_DATA_ALIGNED64;
use crate::quant_payload::{int_payload_size, quant_payload_size};
use crate::quantinfo::{QuantDomain, QuantInfo};
use crate::reader::File;
use crate::section::{Section, SectionType};
use crate::split::{ContainerSet, SPLIT_MIN_MINOR};
use crate::tensor_index::{TensorIndex, TensorIndexEntry};

/// Validates cross-section quantization invariants between the file header,
/// tensor index, and optional `QuantInfo` section.
///
/// Every tensor whose dtype requires 64-byte alignment must start on a 64-byte
/// file offset, carry the exact quantized payload byte count for its shape,
/// and have [`FLAG_TENSOR_DATA_ALIGNED64`] set in `header_flags`. For
/// `DType::INT8` and `DType::INT4`, the payload size is validated against the
/// record's [`QuantDomain`] when `QuantInfo` carries a record for that tensor,
/// and against either `DomainWeights` or `DomainActivations` when no record is
/// present. Every record in `quant`, if present, must reference an in-range
/// tensor whose dtype matches the record's quantization method.
pub fn validate_quant_index(
    header_flags: u64,
    index: &TensorIndex<'_>,
    quant: Option<&QuantInfo<'_>>,
) -> Result<()> {
    let mut int_domains: HashMap<usize, QuantDomain> = HashMap::new();
    if let Some(quant) = quant {
        for record in quant.records() {
            let record = record?;
            let position = record.tensor_index as usize;
            if position >= index.count() {
                return Err(McfError::Corrupt("quant record tensor index out of range"));
            }
            let entry = index.entry(position)?;
            if entry.dtype.0 != u16::from(record.method) {
                return Err(McfError::Corrupt(
                    "quant record method does not match tensor dtype",
                ));
            }
            if matches!(entry.dtype, DType::INT8 | DType::INT4) {
                let domain = QuantDomain::from_u8(record.domain)
                    .ok_or(McfError::Corrupt("quantinfo record domain invalid"))?;
                if int_domains.insert(position, domain).is_some() {
                    return Err(McfError::Corrupt("duplicate quantinfo record for tensor"));
                }
            }
        }
    }

    let mut needs_aligned = false;
    for position in 0..index.count() {
        let entry = index.entry(position)?;
        if entry.dtype.requires_aligned64() {
            let shape = index.shape(position)?;
            if matches!(entry.dtype, DType::INT8 | DType::INT4) {
                let size_ok = match int_domains.get(&position).copied() {
                    Some(domain) => {
                        let wanted = int_payload_size(&shape, entry.dtype, domain)
                            .map_err(|_| McfError::Corrupt("invalid quant tensor shape or size"))?;
                        entry.data_size == wanted
                    }
                    None => {
                        let weights = int_payload_size(&shape, entry.dtype, QuantDomain::Weights)
                            .map_err(|_| {
                            McfError::Corrupt("invalid quant tensor shape or size")
                        })?;
                        let activations =
                            int_payload_size(&shape, entry.dtype, QuantDomain::Activations)
                                .map_err(|_| {
                                    McfError::Corrupt("invalid quant tensor shape or size")
                                })?;
                        entry.data_size == weights || entry.data_size == activations
                    }
                };
                if entry.data_off % 64 != 0 {
                    return Err(McfError::Corrupt(
                        "quant tensor payload is not 64-byte aligned",
                    ));
                }
                if !size_ok {
                    return Err(McfError::Corrupt("quant tensor payload size mismatch"));
                }
            } else {
                let wanted = quant_payload_size(&shape, entry.dtype)
                    .map_err(|_| McfError::Corrupt("invalid quant tensor shape or size"))?;
                if entry.data_off % 64 != 0 {
                    return Err(McfError::Corrupt(
                        "quant tensor payload is not 64-byte aligned",
                    ));
                }
                if entry.data_size != wanted {
                    return Err(McfError::Corrupt("quant tensor payload size mismatch"));
                }
            }
            needs_aligned = true;
        }
    }
    if needs_aligned && header_flags & FLAG_TENSOR_DATA_ALIGNED64 == 0 {
        return Err(McfError::Corrupt(
            "missing FlagTensorDataAligned64 for quantized tensors",
        ));
    }

    Ok(())
}

fn check_tensor_entry_in_section(
    index: &TensorIndex<'_>,
    position: usize,
    entry: &TensorIndexEntry,
    data_section: &Section,
    spans: &mut Vec<(u64, u64)>,
) -> Result<()> {
    validate_tensor_range(entry.data_off, entry.data_size, data_section)?;
    if entry.dtype.element_size().is_some() {
        let shape = index.shape(position)?;
        let wanted = expected_tensor_size(&shape, entry.dtype)
            .map_err(|_| McfError::Corrupt("invalid tensor shape or size"))?;
        if entry.data_size != wanted {
            return Err(McfError::Corrupt("tensor payload size mismatch"));
        }
    }
    if entry.data_size > 0 {
        let end = entry
            .data_off
            .checked_add(entry.data_size)
            .ok_or(McfError::Corrupt("tensor data offset overflow"))?;
        spans.push((entry.data_off, end));
    }
    Ok(())
}

fn check_non_overlapping_spans(spans: &mut [(u64, u64)]) -> Result<()> {
    // Identical ranges are permitted (deduplicated tensors); partial overlaps are not.
    spans.sort_unstable();
    for pair in spans.windows(2) {
        let (a0, a1) = pair[0];
        let (b0, b1) = pair[1];
        if (a0, a1) == (b0, b1) {
            continue;
        }
        if a1 > b0 {
            return Err(McfError::Corrupt("tensor payloads partially overlap"));
        }
    }
    Ok(())
}

fn validate_quant_section(file: &File, index: &TensorIndex<'_>) -> Result<()> {
    match file.section(SectionType::QUANT_INFO) {
        Some(quant_section) => {
            let max_quant =
                crate::reader::section_size_limit(SectionType::QUANT_INFO).unwrap_or(64 << 20);
            if file.data().is_some() {
                let bytes = file.section_data_bounded(quant_section, max_quant)?;
                if bytes.is_empty() {
                    return Err(McfError::Corrupt("empty quantinfo section"));
                }
                let quant = QuantInfo::parse(bytes)?;
                validate_quant_index(file.header().flags, index, Some(&quant))?;
            } else {
                let bytes = file.read_section_bounded(quant_section, max_quant)?;
                if bytes.is_empty() {
                    return Err(McfError::Corrupt("empty quantinfo section"));
                }
                let quant = QuantInfo::parse(&bytes)?;
                validate_quant_index(file.header().flags, index, Some(&quant))?;
            }
        }
        None => {
            validate_quant_index(file.header().flags, index, None)?;
        }
    }
    Ok(())
}

/// Validates a container's tensor-store sections against a parsed tensor index
/// and returns its [`SectionType::TENSOR_DATA`] directory entry.
///
/// Requires `TensorData` to exist; if `QuantInfo` is present it must be
/// non-empty and parse cleanly; and [`validate_quant_index`] must pass. Works
/// on both memory-mapped/in-memory and file-backed containers without copying
/// resident bytes.
pub fn validate_tensor_store(file: &File, index: &TensorIndex<'_>) -> Result<Section> {
    if file.section(SectionType::SPLIT_MANIFEST).is_some() || index.is_sharded() {
        return Err(McfError::InvalidInput(
            "mcf: split container must be validated with validate_split_tensor_store",
        ));
    }
    let data_section = *file
        .section(SectionType::TENSOR_DATA)
        .ok_or(McfError::Corrupt("missing tensor data section"))?;

    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(index.count());
    for position in 0..index.count() {
        let entry = index.entry(position)?;
        if entry.shard_index != 0 {
            return Err(McfError::Corrupt(
                "non-zero shard_index in non-split container",
            ));
        }
        check_tensor_entry_in_section(index, position, &entry, &data_section, &mut spans)?;
    }
    check_non_overlapping_spans(&mut spans)?;
    validate_quant_section(file, index)?;

    Ok(data_section)
}

/// Validates a single-file or split [`ContainerSet`]'s tensor stores against a
/// parsed tensor index and returns the optional [`SectionType::TENSOR_DATA`]
/// directory entry for each shard in `0..set.shard_count()`.
pub fn validate_split_tensor_store(
    set: &ContainerSet,
    index: &TensorIndex<'_>,
) -> Result<Vec<Option<Section>>> {
    if !set.is_split() {
        return Ok(vec![Some(validate_tensor_store(set.primary(), index)?)]);
    }
    if set.primary().header().minor < SPLIT_MIN_MINOR {
        return Err(McfError::Corrupt(
            "split container requires header minor version >= 7",
        ));
    }
    let shard_count = set.shard_count() as usize;
    let mut data_sections = Vec::with_capacity(shard_count);
    let mut shard_flags = Vec::with_capacity(shard_count);
    for idx in 0..set.shard_count() {
        let shard = set.shard(idx)?;
        data_sections.push(shard.section(SectionType::TENSOR_DATA).copied());
        shard_flags.push(shard.header().flags);
    }

    let mut spans_per_shard: Vec<Vec<(u64, u64)>> = vec![Vec::new(); shard_count];
    let mut aligned_per_shard = vec![false; shard_count];
    for position in 0..index.count() {
        let entry = index.entry(position)?;
        let shard_idx = entry.shard_index as usize;
        if shard_idx >= shard_count {
            return Err(McfError::Corrupt("tensor shard_index out of range"));
        }
        let data_section = data_sections[shard_idx].as_ref().ok_or(McfError::Corrupt(
            "missing tensor data section in split shard",
        ))?;
        check_tensor_entry_in_section(
            index,
            position,
            &entry,
            data_section,
            &mut spans_per_shard[shard_idx],
        )?;
        if entry.dtype.requires_aligned64() {
            aligned_per_shard[shard_idx] = true;
        }
    }

    for (idx, spans) in spans_per_shard.iter_mut().enumerate() {
        check_non_overlapping_spans(spans)?;
        if aligned_per_shard[idx] && shard_flags[idx] & FLAG_TENSOR_DATA_ALIGNED64 == 0 {
            return Err(McfError::Corrupt(
                "missing FlagTensorDataAligned64 in split shard with quantized tensors",
            ));
        }
    }
    validate_quant_section(set.primary(), index)?;

    Ok(data_sections)
}

/// Checks that `[data_off, data_off + data_size)` lies strictly within
/// `data_section` without arithmetic overflow.
pub fn validate_tensor_range(data_off: u64, data_size: u64, data_section: &Section) -> Result<()> {
    let end = data_off
        .checked_add(data_size)
        .ok_or(McfError::Corrupt("tensor data offset overflow"))?;
    let section_end = data_section
        .offset
        .checked_add(data_section.size)
        .ok_or(McfError::Corrupt("tensor data offset overflow"))?;
    if data_off < data_section.offset || end > section_end {
        return Err(McfError::Corrupt("tensor data out of bounds"));
    }
    Ok(())
}

/// Exact payload size in bytes for a tensor of `shape` and `dtype`.
///
/// Rejects zero dimensions and overflow. Quantized and native expert dtypes
/// use [`quant_payload_size`]; unquantized dtypes multiply element count by
/// [`DType::element_size`].
pub fn expected_tensor_size(shape: &[u64], dtype: DType) -> Result<u64> {
    let mut elements = 1u64;
    for &dim in shape {
        if dim == 0 {
            return Err(McfError::InvalidInput("invalid dim 0"));
        }
        elements = elements
            .checked_mul(dim)
            .ok_or(McfError::InvalidInput("tensor too large"))?;
    }
    if dtype.requires_aligned64() {
        return quant_payload_size(shape, dtype);
    }
    let elem_size = dtype
        .element_size()
        .ok_or(McfError::InvalidInput("unsupported tensor dtype"))?;
    elements
        .checked_mul(elem_size as u64)
        .ok_or(McfError::InvalidInput("tensor too large"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        QUANT_INFO_VERSION, QuantDomain, QuantRecord, TENSOR_INDEX_VERSION, TensorIndexRecord,
        Writer, encode_quant_info_section, encode_tensor_index_section,
    };

    fn build_container(
        flags: u64,
        with_data: bool,
        records: Vec<TensorIndexRecord>,
        quant_payload: Option<Vec<u8>>,
        data_bytes: &[u8],
    ) -> File {
        let mut writer = Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        if flags != 0 {
            writer.add_flags(flags).expect("flags");
        }
        if with_data {
            let mut td = writer
                .begin_section(SectionType::TENSOR_DATA, 1)
                .expect("begin data");
            td.write_all(data_bytes).expect("write data");
            td.end().expect("end data");
        }
        let idx_bytes = encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx_bytes)
            .expect("write index");
        if let Some(qbytes) = quant_payload {
            writer
                .write_section(SectionType::QUANT_INFO, QUANT_INFO_VERSION, &qbytes)
                .expect("write quant");
        }
        writer.finalise().expect("finalise");
        File::from_bytes(writer.into_inner().into_inner()).expect("parse container")
    }

    fn build_quant_container(
        flags: u64,
        align_payload: bool,
        bad_size: bool,
        quant_records: Option<Vec<QuantRecord>>,
    ) -> File {
        let shape = vec![2u64, 64u64];
        let payload_len = quant_payload_size(&shape, DType::Q8).expect("q8 size") as usize;
        let mut writer = Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        if flags != 0 {
            writer.add_flags(flags).expect("flags");
        }
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin data");
        if align_payload {
            td.align(64).expect("align64");
        } else {
            td.align(64).expect("align64");
            td.write_all(&[0u8; 4]).expect("misalign");
        }
        let off = td.current_abs_offset().expect("off");
        td.write_all(&vec![0u8; payload_len + 8])
            .expect("write payload");
        td.end().expect("end data");

        let recorded_size = if bad_size {
            payload_len as u64 - 1
        } else {
            payload_len as u64
        };
        let records = vec![TensorIndexRecord {
            name: "w".to_string(),
            dtype: DType::Q8,
            shape,
            shard_index: 0,
            data_off: off,
            data_size: recorded_size,
        }];
        let idx_bytes = encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx_bytes)
            .expect("write index");
        if let Some(qrecs) = quant_records {
            let qbytes = encode_quant_info_section(&qrecs).expect("encode quant");
            writer
                .write_section(SectionType::QUANT_INFO, QUANT_INFO_VERSION, &qbytes)
                .expect("write quant");
        }
        writer.finalise().expect("finalise");
        File::from_bytes(writer.into_inner().into_inner()).expect("parse container")
    }

    #[test]
    fn validate_tensor_store_accepts_valid_quant_container() {
        let file = build_quant_container(
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            false,
            Some(vec![QuantRecord {
                tensor_index: 0,
                method: DType::Q8.0 as u8,
                domain: QuantDomain::Weights as u8,
                block_size: 32,
                super_size: 0,
                min_clip: 0.0,
                max_clip: 0.0,
            }]),
        );
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let data = validate_tensor_store(&file, &index).expect("valid store");
        let entry = index.entry(0).unwrap();
        validate_tensor_range(entry.data_off, entry.data_size, &data).expect("in range");
    }

    #[test]
    fn validate_tensor_store_rejects_missing_tensor_data() {
        let records = vec![TensorIndexRecord {
            name: "w".to_string(),
            dtype: DType::F32,
            shape: vec![4],
            shard_index: 0,
            data_off: 0,
            data_size: 16,
        }];
        let file = build_container(0, false, records, None, &[]);
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let err = validate_tensor_store(&file, &index).expect_err("missing data");
        assert!(err.to_string().contains("missing tensor data"), "{err}");
    }

    #[test]
    fn validate_tensor_store_rejects_empty_quantinfo() {
        let mut writer = Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin data");
        let off = td.current_abs_offset().expect("off");
        td.write_all(&[0u8; 8]).expect("write data");
        td.end().expect("end data");
        let records = vec![TensorIndexRecord {
            name: "w".to_string(),
            dtype: DType::F32,
            shape: vec![2],
            shard_index: 0,
            data_off: off,
            data_size: 8,
        }];
        let idx_bytes = encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx_bytes)
            .expect("write index");
        writer
            .write_section(SectionType::QUANT_INFO, QUANT_INFO_VERSION, &[])
            .expect("write quant");
        writer.finalise().expect("finalise");
        let file = File::from_bytes(writer.into_inner().into_inner()).expect("parse container");
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let err = validate_tensor_store(&file, &index).expect_err("empty quantinfo");
        assert!(err.to_string().contains("empty quantinfo"), "{err}");
    }

    #[test]
    fn validate_quant_index_rejects_missing_aligned64_flag() {
        let file = build_quant_container(0, true, false, None);
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let err = validate_tensor_store(&file, &index).expect_err("missing flag");
        assert!(err.to_string().contains("FlagTensorDataAligned64"), "{err}");
    }

    #[test]
    fn validate_quant_index_rejects_misaligned_payload() {
        let file = build_quant_container(FLAG_TENSOR_DATA_ALIGNED64, false, false, None);
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let err = validate_tensor_store(&file, &index).expect_err("misaligned");
        assert!(err.to_string().contains("64-byte aligned"), "{err}");
    }

    #[test]
    fn validate_quant_index_rejects_payload_size_mismatch() {
        let file = build_quant_container(FLAG_TENSOR_DATA_ALIGNED64, true, true, None);
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let err = validate_tensor_store(&file, &index).expect_err("bad size");
        assert!(err.to_string().contains("size mismatch"), "{err}");
    }

    #[test]
    fn validate_quant_index_rejects_out_of_range_record() {
        let file = build_quant_container(
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            false,
            Some(vec![QuantRecord {
                tensor_index: 5,
                method: DType::Q8.0 as u8,
                domain: QuantDomain::Weights as u8,
                block_size: 32,
                super_size: 0,
                min_clip: 0.0,
                max_clip: 0.0,
            }]),
        );
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let err = validate_tensor_store(&file, &index).expect_err("oob record");
        assert!(err.to_string().contains("out of range"), "{err}");
    }

    #[test]
    fn validate_quant_index_rejects_method_mismatch() {
        let file = build_quant_container(
            FLAG_TENSOR_DATA_ALIGNED64,
            true,
            false,
            Some(vec![QuantRecord {
                tensor_index: 0,
                method: DType::K4.0 as u8,
                domain: QuantDomain::Weights as u8,
                block_size: 32,
                super_size: 256,
                min_clip: 0.0,
                max_clip: 0.0,
            }]),
        );
        let index_bytes = file
            .section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap();
        let index = TensorIndex::parse(index_bytes).unwrap();
        let err = validate_tensor_store(&file, &index).expect_err("method mismatch");
        assert!(err.to_string().contains("does not match"), "{err}");
    }

    #[test]
    fn validate_tensor_range_checks_section_bounds_and_overflow() {
        let sec = Section {
            ty: SectionType::TENSOR_DATA,
            version: 1,
            offset: 128,
            size: 64,
        };
        assert!(validate_tensor_range(128, 64, &sec).is_ok());
        assert!(validate_tensor_range(140, 16, &sec).is_ok());
        assert!(validate_tensor_range(64, 16, &sec).is_err());
        assert!(validate_tensor_range(128, 65, &sec).is_err());
        assert!(validate_tensor_range(u64::MAX, 1, &sec).is_err());
    }

    #[test]
    fn expected_tensor_size_covers_dense_quant_and_errors() {
        assert_eq!(expected_tensor_size(&[], DType::F32).unwrap(), 4);
        assert_eq!(expected_tensor_size(&[4, 8], DType::BF16).unwrap(), 64);
        assert_eq!(expected_tensor_size(&[2, 64], DType::Q8).unwrap(), 192);
        assert_eq!(expected_tensor_size(&[2, 64], DType::K4).unwrap(), 192);
        assert_eq!(expected_tensor_size(&[2, 64], DType::INT8).unwrap(), 192);
        assert_eq!(expected_tensor_size(&[3, 5], DType::INT4).unwrap(), 72);
        assert!(expected_tensor_size(&[0, 8], DType::F32).is_err());
        assert!(expected_tensor_size(&[u64::MAX, 2], DType::F32).is_err());
        assert!(expected_tensor_size(&[4], DType::UNKNOWN).is_err());
    }

    #[test]
    fn int_payload_size_handles_both_domains_and_edges() {
        assert_eq!(
            int_payload_size(&[2, 37], DType::INT8, QuantDomain::Weights).unwrap(),
            64 + 74
        );
        assert_eq!(
            int_payload_size(&[2, 37], DType::INT8, QuantDomain::Activations).unwrap(),
            128 + 74
        );
        assert_eq!(
            int_payload_size(&[3, 5], DType::INT4, QuantDomain::Weights).unwrap(),
            64 + 8
        );
        assert_eq!(
            int_payload_size(&[3, 5], DType::INT4, QuantDomain::Activations).unwrap(),
            128 + 8
        );
        assert_eq!(
            int_payload_size(&[], DType::INT8, QuantDomain::Weights).unwrap(),
            65
        );
        assert_eq!(
            int_payload_size(&[], DType::INT4, QuantDomain::Activations).unwrap(),
            129
        );
        assert!(int_payload_size(&[0, 4], DType::INT8, QuantDomain::Weights).is_err());
        assert!(int_payload_size(&[u64::MAX, 2], DType::INT4, QuantDomain::Activations).is_err());
        assert!(int_payload_size(&[4], DType::Q8, QuantDomain::Weights).is_err());
    }
}
