//! Quantized payload size and 64-byte sub-region alignment rules.

use crate::dtype::DType;
use crate::error::{McfError, Result};

/// Elements per scale block.
pub const QUANT_BLOCK_SIZE: u64 = 32;
/// Blocks per super-block.
pub const QUANT_SUPER_BLOCKS: u64 = 8;
/// Elements per super-block.
pub const QUANT_SUPER_SIZE: u64 = QUANT_BLOCK_SIZE * QUANT_SUPER_BLOCKS;

/// `align64(x) = (x + 63) & !63`, returning `None` on overflow.
pub fn align64(value: u64) -> Option<u64> {
    value.checked_add(63).map(|sum| sum & !63)
}

pub(crate) fn checked_add(a: u64, b: u64) -> Option<u64> {
    a.checked_add(b)
}

pub(crate) fn checked_mul(a: u64, b: u64) -> Option<u64> {
    a.checked_mul(b)
}

/// Resolves `(rows, cols)` for a rank-2 `[rows, cols]` or rank-3
/// `[experts, rows, cols]` quantized tensor.
pub(crate) fn quant_rows_cols(shape: &[u64]) -> Result<(u64, u64)> {
    match shape {
        [rows, cols] => Ok((*rows, *cols)),
        [experts, rows, cols] => {
            let total_rows = checked_mul(*experts, *rows)
                .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
            Ok((total_rows, *cols))
        }
        _ => Err(McfError::InvalidInput(
            "mcf: quant tensors must be rank-2 or rank-3",
        )),
    }
}

/// Exact quantized payload size for a rank-2 or rank-3 tensor. Includes
/// internal 64-byte padding between sub-regions, but does not pad the final
/// payload.
pub fn quant_payload_size(shape: &[u64], dtype: DType) -> Result<u64> {
    if !dtype.requires_aligned64() {
        return Err(McfError::InvalidInput(
            "mcf: dtype is not a quantized payload",
        ));
    }
    if dtype.is_uq() {
        return Ok(crate::uq::uq_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if dtype.is_gq() {
        return Ok(crate::gq::gq_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if dtype.is_nq() {
        return Ok(crate::nq::nq_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if dtype.is_lq() {
        return Ok(crate::lq::lq_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if dtype.is_tq() {
        return Ok(crate::tq::tq_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if matches!(dtype, DType::NVFP4 | DType::MXFP8) {
        let format = match dtype {
            DType::MXFP8 => crate::ExpertFormat::MxFp8,
            _ => crate::ExpertFormat::NvFp4,
        };
        return Ok(crate::native_experts::expected_len(format, shape)? as u64);
    }
    let (rows, cols) = quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }

    let (bits, family) = match dtype {
        DType::Q8 => (8u64, 'q'),
        DType::Q4 => (4, 'q'),
        DType::K6 => (6, 'k'),
        DType::K4 => (4, 'k'),
        DType::K3 => (3, 'k'),
        DType::K2 => (2, 'k'),
        _ => return Err(McfError::InvalidInput("mcf: unsupported quant dtype")),
    };

    let blocks_per_row = cols.div_ceil(QUANT_BLOCK_SIZE);
    let total_blocks = checked_mul(rows, blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;

    let block_bits = checked_mul(QUANT_BLOCK_SIZE, bits)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    if block_bits % 8 != 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant block size"));
    }
    let block_data_bytes = block_bits / 8;
    let data_bytes = checked_mul(total_blocks, block_data_bytes)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let scale_bytes = checked_mul(total_blocks, 2)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;

    if family == 'q' {
        let offset =
            align64(scale_bytes).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
        return checked_add(offset, data_bytes)
            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"));
    }

    let super_blocks_per_row = blocks_per_row.div_ceil(QUANT_SUPER_BLOCKS);
    let super_count = checked_mul(rows, super_blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let super_bytes =
        checked_mul(super_count, 2).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;

    let offset =
        align64(super_bytes).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let offset = checked_add(offset, total_blocks)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let offset = align64(offset).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    checked_add(offset, data_bytes).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))
}

pub(crate) fn to_usize(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| McfError::InvalidInput("mcf: value too large"))
}
