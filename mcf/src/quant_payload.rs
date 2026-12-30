//! Quantized payload size and 64-byte sub-region alignment rules.

use std::borrow::Cow;

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::gptq::HessianFactor;
use crate::parallel;
use crate::quantinfo::QuantDomain;
use rayon::prelude::*;

/// Whether `dtype` is a quantized dtype accepted for rank-3 stacked expert
/// weights.
pub fn is_stacked_quant_dtype(dtype: DType) -> bool {
    dtype == DType::Q8 || dtype.is_nq() || dtype.is_tq() || dtype.is_tc()
}

/// Per-slice importance and Hessian calibration applied to one expert slice.
#[derive(Clone, Default)]
pub struct SliceCalibration<'a> {
    pub importance: Option<&'a [f32]>,
    /// Owned importance, used when it was derived from a calibration factor
    /// during the slice callback.
    pub own_importance: Option<Vec<f32>>,
    pub factor: Option<Cow<'a, HessianFactor>>,
}

/// Encodes a rank-3 quantized payload slice by slice, running `encode_rows`
/// over each expert in parallel, or over row chunks of the single expert
/// when `experts == 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_stacked_chunks<'a, F, E>(
    src: &[f32],
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    groups: usize,
    data_bytes_per_row: usize,
    payload: &mut [u8],
    scale_bytes: usize,
    data_off: usize,
    slice: F,
    encode_rows: E,
) -> Result<()>
where
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
    E: Fn(&[f32], usize, &SliceCalibration<'_>, &mut [u8], &mut [u8]) -> Result<()> + Sync,
{
    encode_stacked_chunks_inner(
        Some(src),
        |_, _| unreachable!(),
        experts,
        rows_per_expert,
        cols,
        groups,
        data_bytes_per_row,
        payload,
        scale_bytes,
        data_off,
        slice,
        encode_rows,
    )
}

/// Like [`encode_stacked_chunks`], but loads each expert's `[rows_per_expert, cols]`
/// `f32` values on demand into a per-worker scratch buffer instead of requiring
/// all experts in RAM at once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_stacked_chunks_from_slices<'a, L, F, E>(
    load_slice: L,
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    groups: usize,
    data_bytes_per_row: usize,
    payload: &mut [u8],
    scale_bytes: usize,
    data_off: usize,
    slice: F,
    encode_rows: E,
) -> Result<()>
where
    L: Fn(usize, &mut [f32]) -> Result<()> + Sync,
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
    E: Fn(&[f32], usize, &SliceCalibration<'_>, &mut [u8], &mut [u8]) -> Result<()> + Sync,
{
    encode_stacked_chunks_inner(
        None,
        load_slice,
        experts,
        rows_per_expert,
        cols,
        groups,
        data_bytes_per_row,
        payload,
        scale_bytes,
        data_off,
        slice,
        encode_rows,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_stacked_chunks_inner<'a, L, F, E>(
    src: Option<&[f32]>,
    load_slice: L,
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    groups: usize,
    data_bytes_per_row: usize,
    payload: &mut [u8],
    scale_bytes: usize,
    data_off: usize,
    slice: F,
    encode_rows: E,
) -> Result<()>
where
    L: Fn(usize, &mut [f32]) -> Result<()> + Sync,
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
    E: Fn(&[f32], usize, &SliceCalibration<'_>, &mut [u8], &mut [u8]) -> Result<()> + Sync,
{
    let (scales, data) = payload.split_at_mut(data_off);
    let scales = &mut scales[..scale_bytes];
    let slice_elems = rows_per_expert
        .checked_mul(cols)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    if experts == 1 {
        let mut owned = Vec::new();
        let full = match src {
            Some(s) => s,
            None => {
                owned.resize(slice_elems, 0.0);
                load_slice(0, &mut owned)?;
                &owned
            }
        };
        let chunk = parallel::chunk_len(rows_per_expert);
        scales
            .par_chunks_mut(chunk * groups * 2)
            .zip(data.par_chunks_mut(chunk * data_bytes_per_row))
            .enumerate()
            .try_for_each(|(chunk_index, (scale_slice, data_slice))| -> Result<()> {
                let chunk_rows = scale_slice.len() / (groups * 2);
                let row0 = chunk_index * chunk;
                let calibration = slice(0)?;
                encode_rows(
                    &full[row0 * cols..(row0 + chunk_rows) * cols],
                    chunk_rows,
                    &calibration,
                    scale_slice,
                    data_slice,
                )
            })
    } else if let Some(src) = src {
        scales
            .par_chunks_mut(rows_per_expert * groups * 2)
            .zip(data.par_chunks_mut(rows_per_expert * data_bytes_per_row))
            .enumerate()
            .try_for_each(|(expert, (scale_slice, data_slice))| -> Result<()> {
                let calibration = slice(expert)?;
                let start = expert * slice_elems;
                encode_rows(
                    &src[start..start + slice_elems],
                    rows_per_expert,
                    &calibration,
                    scale_slice,
                    data_slice,
                )
            })
    } else {
        scales
            .par_chunks_mut(rows_per_expert * groups * 2)
            .zip(data.par_chunks_mut(rows_per_expert * data_bytes_per_row))
            .enumerate()
            .try_for_each_init(
                || vec![0.0f32; slice_elems],
                |buf, (expert, (scale_slice, data_slice))| -> Result<()> {
                    load_slice(expert, buf)?;
                    let calibration = slice(expert)?;
                    encode_rows(buf, rows_per_expert, &calibration, scale_slice, data_slice)
                },
            )
    }
}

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

/// Exact payload size for a raw `DType::INT8` or `DType::INT4` tensor in the
/// given [`QuantDomain`].
///
/// Layout per spec:
/// - `DomainWeights`: `[Scale: f32] -> align64 (64) -> [Data]`
/// - `DomainActivations`: `[Scale: f32] -> align64 (64) -> [Zero: f32] -> align64 (128) -> [Data]`
///
/// Because `int*` is unblocked (`BlockSize = 0`), `Data` stores `elements`
/// bytes for `INT8` and `ceil(elements / 2)` bytes for `INT4`.
pub(crate) fn int_payload_size(shape: &[u64], dtype: DType, domain: QuantDomain) -> Result<u64> {
    let mut elements = 1u64;
    for &dim in shape {
        if dim == 0 {
            return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
        }
        elements = checked_mul(elements, dim)
            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    }
    let data_bytes = match dtype {
        DType::INT8 => elements,
        DType::INT4 => elements.div_ceil(2),
        _ => return Err(McfError::InvalidInput("mcf: dtype is not an int* payload")),
    };
    let after_scale = align64(4).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let data_off = match domain {
        QuantDomain::Weights => after_scale,
        QuantDomain::Activations => checked_add(after_scale, 4)
            .and_then(align64)
            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    };
    checked_add(data_off, data_bytes).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))
}

/// Exact quantized payload size for a tensor. Includes internal 64-byte padding
/// between sub-regions, but does not pad the final payload.
///
/// For `DType::INT8` and `DType::INT4`, returns the `DomainWeights` layout size
/// (`Scale -> align64 -> Data`); `DomainActivations` adds 64 bytes for the
/// aligned `Zero` region.
pub fn quant_payload_size(shape: &[u64], dtype: DType) -> Result<u64> {
    if !dtype.requires_aligned64() {
        return Err(McfError::InvalidInput(
            "mcf: dtype is not a quantized payload",
        ));
    }
    if matches!(dtype, DType::INT8 | DType::INT4) {
        return int_payload_size(shape, dtype, QuantDomain::Weights);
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
    if dtype.is_tq() {
        return Ok(crate::tq::tq_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if dtype.is_tc() {
        return Ok(crate::tc::tc_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if dtype.is_aq() {
        return Ok(crate::aq::aq_payload_layout_for(shape, dtype)?.total_bytes);
    }
    if matches!(dtype, DType::NVFP4 | DType::MXFP8 | DType::MXFP4) {
        let format = match dtype {
            DType::MXFP8 => crate::ExpertFormat::MxFp8,
            DType::MXFP4 => crate::ExpertFormat::MxFp4,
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
