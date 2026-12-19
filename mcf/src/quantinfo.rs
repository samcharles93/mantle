//! QuantInfo section (0x0002), version 1.

use std::collections::HashSet;

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::le;
use crate::quant_payload::{QUANT_BLOCK_SIZE, QUANT_SUPER_SIZE};

/// On-disk version of the QuantInfo payload.
pub const QUANT_INFO_VERSION: u32 = 1;
/// Fixed payload header size.
pub const QUANT_INFO_HEADER_SIZE: usize = 8;
/// Fixed record size.
pub const QUANT_RECORD_SIZE: usize = 24;

/// Reconstruction domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum QuantDomain {
    /// Symmetric weights: Z is zero.
    Weights = 0,
    /// Asymmetric activations.
    Activations = 1,
}

impl QuantDomain {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Weights),
            1 => Some(Self::Activations),
            _ => None,
        }
    }
}

/// One fixed-size quant record. The six reserved on-disk bytes are required to
/// be zero on both read and write and are not represented.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantRecord {
    pub tensor_index: u32,
    /// Cast from [`DType`], e.g. `0x31` for k4.
    pub method: u8,
    /// 0 = weights, 1 = activations.
    pub domain: u8,
    pub block_size: u16,
    pub super_size: u16,
    pub min_clip: f32,
    pub max_clip: f32,
}

/// Validated, borrowed view over a QuantInfo payload.
#[derive(Clone, Copy, Debug)]
pub struct QuantInfo<'a> {
    raw: &'a [u8],
    count: u32,
}

impl<'a> QuantInfo<'a> {
    /// Validates the header and every record (reserved bytes, unique tensor
    /// index, domain, finite clip bounds, and geometry for every known method).
    ///
    /// Unrecognised method IDs within a supported header minor are tolerated
    /// on read until a tensor with that dtype must be materialised; known
    /// non-quantized dtypes (`0x00`–`0x0C`) are still rejected. A conforming
    /// writer bumps the header minor for a new method so older readers reject
    /// the file at the header.
    pub fn parse(section: &'a [u8]) -> Result<Self> {
        if section.len() < QUANT_INFO_HEADER_SIZE {
            return Err(McfError::Corrupt("quantinfo header truncated"));
        }
        let version = le::u32_at(section, 0).ok_or(McfError::Corrupt("quantinfo header"))?;
        let count = le::u32_at(section, 4).ok_or(McfError::Corrupt("quantinfo header"))?;
        if version != QUANT_INFO_VERSION {
            return Err(McfError::UnsupportedMinor(version));
        }
        let record_bytes = u64::from(count)
            .checked_mul(QUANT_RECORD_SIZE as u64)
            .ok_or(McfError::Corrupt("quantinfo record table overflow"))?;
        let need = (QUANT_INFO_HEADER_SIZE as u64)
            .checked_add(record_bytes)
            .ok_or(McfError::Corrupt("quantinfo record table overflow"))?;
        if need > section.len() as u64 {
            return Err(McfError::Corrupt("quantinfo record table out of bounds"));
        }
        if need != section.len() as u64 {
            return Err(McfError::Corrupt("quantinfo has trailing bytes"));
        }

        let info = Self {
            raw: section,
            count,
        };
        let mut seen = HashSet::with_capacity(count as usize);
        for index in 0..count {
            let record = info.read_record(index)?;
            validate_reserved(section, index)?;
            if !seen.insert(record.tensor_index) {
                return Err(McfError::Corrupt("duplicate quantinfo record for tensor"));
            }
            if QuantDomain::from_u8(record.domain).is_none() {
                return Err(McfError::Corrupt("quantinfo record domain invalid"));
            }
            if !record.min_clip.is_finite() || !record.max_clip.is_finite() {
                return Err(McfError::Corrupt("quantinfo clip bound is not finite"));
            }
            let _ = check_quant_record(&record)?;
        }
        Ok(info)
    }

    pub fn count(&self) -> usize {
        self.count as usize
    }

    pub fn record(&self, index: usize) -> Result<QuantRecord> {
        let index =
            u32::try_from(index).map_err(|_| McfError::Corrupt("quantinfo record out of range"))?;
        if index >= self.count {
            return Err(McfError::Corrupt("quantinfo record out of range"));
        }
        self.read_record(index)
    }

    /// All records, in on-disk order.
    pub fn records(&self) -> impl Iterator<Item = Result<QuantRecord>> + '_ {
        (0..self.count as usize).map(|index| self.record(index))
    }

    fn read_record(&self, index: u32) -> Result<QuantRecord> {
        let base = (QUANT_INFO_HEADER_SIZE as u64)
            .checked_add(u64::from(index) * QUANT_RECORD_SIZE as u64)
            .ok_or(McfError::Corrupt("quantinfo record offset overflow"))?;
        let end = base
            .checked_add(QUANT_RECORD_SIZE as u64)
            .ok_or(McfError::Corrupt("quantinfo record offset overflow"))?;
        if end > self.raw.len() as u64 {
            return Err(McfError::Corrupt("quantinfo record out of bounds"));
        }
        let base = usize::try_from(base)
            .map_err(|_| McfError::Corrupt("quantinfo record out of bounds"))?;
        let raw = self
            .raw
            .get(base..base + QUANT_RECORD_SIZE)
            .ok_or(McfError::Corrupt("quantinfo record out of bounds"))?;
        Ok(QuantRecord {
            tensor_index: le::u32_at(raw, 0)
                .ok_or(McfError::Corrupt("quantinfo record truncated"))?,
            method: *raw
                .get(4)
                .ok_or(McfError::Corrupt("quantinfo record truncated"))?,
            domain: *raw
                .get(5)
                .ok_or(McfError::Corrupt("quantinfo record truncated"))?,
            block_size: le::u16_at(raw, 6)
                .ok_or(McfError::Corrupt("quantinfo record truncated"))?,
            super_size: le::u16_at(raw, 8)
                .ok_or(McfError::Corrupt("quantinfo record truncated"))?,
            min_clip: le::f32_at(raw, 16).ok_or(McfError::Corrupt("quantinfo record truncated"))?,
            max_clip: le::f32_at(raw, 20).ok_or(McfError::Corrupt("quantinfo record truncated"))?,
        })
    }
}

fn validate_reserved(section: &[u8], index: u32) -> Result<()> {
    let base = QUANT_INFO_HEADER_SIZE
        .checked_add(
            usize::try_from(index)
                .map_err(|_| McfError::Corrupt("quantinfo record out of range"))?
                .checked_mul(QUANT_RECORD_SIZE)
                .ok_or(McfError::Corrupt("quantinfo record offset overflow"))?,
        )
        .ok_or(McfError::Corrupt("quantinfo record offset overflow"))?;
    let start = base
        .checked_add(10)
        .ok_or(McfError::Corrupt("quantinfo record out of bounds"))?;
    let end = base
        .checked_add(16)
        .ok_or(McfError::Corrupt("quantinfo record out of bounds"))?;
    let reserved = section
        .get(start..end)
        .ok_or(McfError::Corrupt("quantinfo record out of bounds"))?;
    if reserved.iter().any(|byte| *byte != 0) {
        return Err(McfError::Corrupt("quantinfo reserved bytes are not zero"));
    }
    Ok(())
}

enum RecordCheck {
    Valid,
    UnknownMethod,
}

fn check_quant_record(record: &QuantRecord) -> Result<RecordCheck> {
    let method = DType(u16::from(record.method));
    let weights = QuantDomain::Weights as u8;
    if method == DType::UNKNOWN || method.element_size().is_some() {
        return Err(McfError::Corrupt("non-quantized dtype in quant record"));
    }
    match method {
        DType::Q8 | DType::Q4 => {
            if record.domain != weights
                || record.block_size != QUANT_BLOCK_SIZE as u16
                || record.super_size != 0
            {
                return Err(McfError::Corrupt("invalid q* quant record"));
            }
        }
        DType::K6 | DType::K4 | DType::K3 | DType::K2 => {
            if record.domain != weights
                || record.block_size != QUANT_BLOCK_SIZE as u16
                || record.super_size != QUANT_SUPER_SIZE as u16
            {
                return Err(McfError::Corrupt("invalid k* quant record"));
            }
        }
        DType::UQ2
        | DType::UQ3
        | DType::UQ4
        | DType::UQ5
        | DType::UQ6
        | DType::UQ7
        | DType::UQ8 => {
            if record.domain != weights
                || record.block_size != QUANT_BLOCK_SIZE as u16
                || record.super_size != QUANT_SUPER_SIZE as u16
            {
                return Err(McfError::Corrupt("invalid uq* quant record"));
            }
        }
        DType::INT8 | DType::INT4 => {
            if QuantDomain::from_u8(record.domain).is_none()
                || record.block_size != 0
                || record.super_size != 0
            {
                return Err(McfError::Corrupt("invalid int* quant record"));
            }
        }
        DType::NVFP4 => {
            if record.domain != weights || record.block_size != 16 || record.super_size != 0 {
                return Err(McfError::Corrupt("invalid nvfp4 quant record"));
            }
        }
        DType::MXFP8 => {
            if record.domain != weights || record.block_size != 32 || record.super_size != 0 {
                return Err(McfError::Corrupt("invalid mxfp8 quant record"));
            }
        }
        _ if method.is_nq() => {
            let group = crate::nq::nq_group(method).unwrap_or(0);
            if record.domain != weights
                || u32::from(record.block_size) != group
                || record.super_size != 0
            {
                return Err(McfError::Corrupt("invalid nq4 quant record"));
            }
        }
        _ if method.is_tq() => {
            let group = crate::tq::tq_group(method).unwrap_or(0);
            if record.domain != weights
                || u32::from(record.block_size) != group
                || usize::from(record.super_size) != crate::tq::TQ_SUPER_SIZE
            {
                return Err(McfError::Corrupt("invalid tq quant record"));
            }
        }
        _ if method.is_tc() => {
            let group = crate::tc::tc_params(method).map_or(0, |(_, g)| g);
            if record.domain != weights
                || u32::from(record.block_size) != group
                || usize::from(record.super_size) != crate::tc::TC_BLOCK_SIZE
            {
                return Err(McfError::Corrupt("invalid tc quant record"));
            }
        }
        _ if method.is_aq() => {
            let group = crate::aq::aq_group(method).unwrap_or(0);
            if record.domain != weights
                || u32::from(record.block_size) != group
                || record.super_size != 0
            {
                return Err(McfError::Corrupt("invalid aq4 quant record"));
            }
        }
        _ => {
            let Some((_, group)) = crate::gq::gq_params(method) else {
                return Ok(RecordCheck::UnknownMethod);
            };
            if record.domain != weights
                || record.block_size != group as u16
                || record.super_size != 0
            {
                return Err(McfError::Corrupt("invalid gq* quant record"));
            }
        }
    }
    Ok(RecordCheck::Valid)
}

/// Validates the method geometry of one record against the registry.
///
/// Rejects unknown method IDs so writers and strict validators only accept
/// methods defined by this reader/writer version.
pub fn validate_quant_record(record: &QuantRecord) -> Result<()> {
    match check_quant_record(record)? {
        RecordCheck::Valid => Ok(()),
        RecordCheck::UnknownMethod => Err(McfError::Corrupt("unknown quant method")),
    }
}

/// Builds a QuantInfo payload (v1).
pub fn encode_quant_info_section(records: &[QuantRecord]) -> Result<Vec<u8>> {
    let count = u32::try_from(records.len())
        .map_err(|_| McfError::InvalidInput("mcf: too many quant records"))?;
    let record_bytes = (records.len() as u64)
        .checked_mul(QUANT_RECORD_SIZE as u64)
        .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
    let total = (QUANT_INFO_HEADER_SIZE as u64)
        .checked_add(record_bytes)
        .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
    let total = usize::try_from(total)
        .map_err(|_| McfError::InvalidInput("mcf: quantinfo too large for this platform"))?;

    let mut out = vec![0u8; total];
    le::set_u32(&mut out, 0, QUANT_INFO_VERSION)
        .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
    le::set_u32(&mut out, 4, count).ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;

    let mut offset = QUANT_INFO_HEADER_SIZE;
    for record in records {
        if QuantDomain::from_u8(record.domain).is_none() {
            return Err(McfError::InvalidInput("mcf: invalid quant record domain"));
        }
        validate_quant_record(record)
            .map_err(|_| McfError::InvalidInput("mcf: invalid quant record"))?;
        le::set_u32(&mut out, offset, record.tensor_index)
            .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
        le::set_u8(&mut out, offset + 4, record.method)
            .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
        le::set_u8(&mut out, offset + 5, record.domain)
            .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
        le::set_u16(&mut out, offset + 6, record.block_size)
            .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
        le::set_u16(&mut out, offset + 8, record.super_size)
            .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
        le::set_f32(&mut out, offset + 16, record.min_clip)
            .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
        le::set_f32(&mut out, offset + 20, record.max_clip)
            .ok_or(McfError::InvalidInput("mcf: quantinfo too large"))?;
        offset += QUANT_RECORD_SIZE;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_quant_record_distinguishes_known_non_quant_and_future_methods() {
        let mut rec = QuantRecord {
            tensor_index: 0,
            method: DType::INT8.0 as u8,
            domain: QuantDomain::Activations as u8,
            block_size: 0,
            super_size: 0,
            min_clip: -1.0,
            max_clip: 1.0,
        };
        assert!(matches!(check_quant_record(&rec), Ok(RecordCheck::Valid)));

        rec.domain = 2;
        assert!(validate_quant_record(&rec).is_err());

        rec.domain = QuantDomain::Weights as u8;
        rec.method = DType::F32.0 as u8;
        assert!(check_quant_record(&rec).is_err());

        rec.method = DType::UNKNOWN.0 as u8;
        assert!(check_quant_record(&rec).is_err());

        rec.method = 0xE0;
        rec.block_size = 64;
        rec.super_size = 256;
        assert!(matches!(
            check_quant_record(&rec),
            Ok(RecordCheck::UnknownMethod)
        ));
        assert!(validate_quant_record(&rec).is_err());
    }
}
