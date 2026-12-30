//! Native NVFP4 (0x0080), MXFP8 (0x0081), and MXFP4 (0x0082) expert payloads,
//! MCF v1.3 / v1.8.
//!
//! Compound layouts for a rank-3 tensor `[experts, rows, cols]`, carrying the
//! published checkpoint's expert bytes unchanged. Each region is 64-byte
//! aligned, following the gq* precedent.
//!
//! NVFP4:
//! - ExpertFactor: `experts` f32 values, `amax[e] / outer_scale_denominator`
//!   folded at pack time.
//! - BlockScales: one E4M3 byte per 16 values, `experts * rows * cols / 16`.
//! - Codes: E2M1 pairs, the even element in the low nibble, row major,
//!   `experts * rows * cols / 2` bytes.
//!
//! MXFP8:
//! - BlockScales: one E8M0 byte per 32 values (`2^(s - 127)`),
//!   `experts * rows * cols / 32`.
//! - Codes: one E4M3 byte per value, row major, `experts * rows * cols`.
//!
//! MXFP4:
//! - BlockScales: one E8M0 byte per 32 values (`2^(s - 127)`),
//!   `experts * rows * cols / 32`.
//! - Codes: E2M1 pairs, the even element in the low nibble, row major,
//!   `experts * rows * cols / 2` bytes.

use std::ops::Range;

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::experts::{
    ExpertFormat, ExpertTensor, dequantize_experts_to_bf16, dequantize_experts_to_f32,
};
use crate::quant_payload::align64;

/// NVFP4 expert tensor dtype.
pub const NVFP4: DType = DType(0x0080);
/// MXFP8 expert tensor dtype.
pub const MXFP8: DType = DType(0x0081);
/// MXFP4 expert tensor dtype.
pub const MXFP4: DType = DType(0x0082);

fn err(message: &'static str) -> McfError {
    McfError::InvalidInput(message)
}

/// Region offsets and sizes of a native expert payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeExpertLayout {
    pub format: ExpertFormat,
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
    /// `None` for MXFP8.
    pub factors_off: Option<u64>,
    pub factors_len: u64,
    pub scales_off: u64,
    pub scales_len: u64,
    pub codes_off: u64,
    pub codes_len: u64,
    pub total_bytes: u64,
}

impl NativeExpertLayout {
    pub fn dtype(&self) -> DType {
        match self.format {
            ExpertFormat::NvFp4 => NVFP4,
            ExpertFormat::MxFp8 => MXFP8,
            ExpertFormat::MxFp4 => MXFP4,
        }
    }

    /// Code bytes in one row: two E2M1 codes per byte for `NVFP4`/`MXFP4`, one
    /// E4M3 per value for `MXFP8`.
    pub fn packed_cols(&self) -> usize {
        match self.format {
            ExpertFormat::NvFp4 | ExpertFormat::MxFp4 => self.cols / 2,
            ExpertFormat::MxFp8 => self.cols,
        }
    }

    /// Scale bytes in one row: one per 16 values for `NVFP4`, one per 32 for
    /// `MXFP8`.
    pub fn scale_cols(&self) -> usize {
        self.cols / self.format.block()
    }

    /// `(codes, scales, factors)` byte ranges for one expert, or `None` when
    /// `expert` is out of range.
    ///
    /// This is the one place a caller should ask where an expert lives. The
    /// per-expert strides are `rows * packed_cols()` bytes of codes and
    /// `rows * scale_cols()` bytes of scales; a reader that re-derives them from
    /// `cols` mis-slices the moment a third block format exists. The factor range
    /// is empty for `MXFP8`, which carries no per-expert factor.
    pub fn expert_ranges(
        &self,
        expert: usize,
    ) -> Option<(Range<usize>, Range<usize>, Range<usize>)> {
        if expert >= self.experts {
            return None;
        }
        let codes_per_expert = self.rows * self.packed_cols();
        let scales_per_expert = self.rows * self.scale_cols();
        let codes_off = usize::try_from(self.codes_off).ok()?;
        let scales_off = usize::try_from(self.scales_off).ok()?;
        let codes =
            codes_off + expert * codes_per_expert..codes_off + (expert + 1) * codes_per_expert;
        let scales =
            scales_off + expert * scales_per_expert..scales_off + (expert + 1) * scales_per_expert;
        let factors = match self.factors_off {
            Some(off) => {
                let at = usize::try_from(off).ok()? + expert * 4;
                at..at + 4
            }
            None => 0..0,
        };
        Some((codes, scales, factors))
    }
}

/// Computes the payload layout from a rank-3 shape without requiring an
/// existing payload length.
pub fn layout_for_shape(format: ExpertFormat, shape: &[u64]) -> Result<NativeExpertLayout> {
    if shape.len() != 3 {
        return Err(err(
            "mcf: native expert tensors are rank 3 [experts, rows, cols]",
        ));
    }
    let to_usize = |v: u64| usize::try_from(v).map_err(|_| err("mcf: expert tensor too large"));
    let (experts, rows, cols) = (
        to_usize(shape[0])?,
        to_usize(shape[1])?,
        to_usize(shape[2])?,
    );
    if experts == 0 || rows == 0 || cols == 0 {
        return Err(err("mcf: native expert tensor has an empty dimension"));
    }
    let block = format.block();
    if !cols.is_multiple_of(block) {
        return Err(err("mcf: native expert columns are not whole scale blocks"));
    }
    let elems = experts
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(cols))
        .ok_or(err("mcf: expert tensor too large"))?;
    let scales_len = (elems / block) as u64;
    let codes_len = match format {
        ExpertFormat::NvFp4 | ExpertFormat::MxFp4 => (elems / 2) as u64,
        ExpertFormat::MxFp8 => elems as u64,
    };
    let (factors_off, factors_len, scales_off) = match format {
        ExpertFormat::NvFp4 => {
            let factors_len = (experts as u64)
                .checked_mul(4)
                .ok_or(err("mcf: expert tensor too large"))?;
            let scales_off = align64(factors_len).ok_or(err("mcf: expert tensor too large"))?;
            (Some(0), factors_len, scales_off)
        }
        ExpertFormat::MxFp8 | ExpertFormat::MxFp4 => (None, 0, 0),
    };
    let codes_off = scales_off
        .checked_add(scales_len)
        .and_then(align64)
        .ok_or(err("mcf: expert tensor too large"))?;
    let total_bytes = codes_off
        .checked_add(codes_len)
        .ok_or(err("mcf: expert tensor too large"))?;
    usize::try_from(total_bytes).map_err(|_| err("mcf: expert tensor too large"))?;
    Ok(NativeExpertLayout {
        format,
        experts,
        rows,
        cols,
        factors_off,
        factors_len,
        scales_off,
        scales_len,
        codes_off,
        codes_len,
        total_bytes,
    })
}

/// Validates a rank-3 shape and computes the payload layout. `raw_len` must be
/// the exact payload size.
pub fn layout_for(
    format: ExpertFormat,
    shape: &[u64],
    raw_len: usize,
) -> Result<NativeExpertLayout> {
    let layout = layout_for_shape(format, shape)?;
    if layout.total_bytes != raw_len as u64 {
        return Err(err("mcf: native expert payload size mismatch"));
    }
    Ok(layout)
}

/// Assembles a native expert payload from the checkpoint's pieces. `factors`
/// is required for NVFP4 (already divided by the outer scale denominator) and
/// must be absent for MXFP8.
pub fn encode(
    format: ExpertFormat,
    shape: &[u64],
    codes: &[u8],
    scales: &[u8],
    factors: Option<&[f32]>,
) -> Result<Vec<u8>> {
    let layout = layout_for(format, shape, expected_len(format, shape)?)?;
    if codes.len() as u64 != layout.codes_len {
        return Err(err("mcf: native expert codes size mismatch"));
    }
    if scales.len() as u64 != layout.scales_len {
        return Err(err("mcf: native expert scales size mismatch"));
    }
    match (format, factors) {
        (ExpertFormat::NvFp4, Some(f)) => {
            if f.len() != layout.experts {
                return Err(err("mcf: native expert factor count mismatch"));
            }
            if f.iter().any(|v| !v.is_finite()) {
                return Err(err("mcf: native expert factor is not finite"));
            }
        }
        (ExpertFormat::NvFp4, None) => return Err(err("mcf: NVFP4 experts need factors")),
        (ExpertFormat::MxFp8 | ExpertFormat::MxFp4, Some(_)) => {
            return Err(err("mcf: MXFP8/MXFP4 experts carry no factors"));
        }
        (ExpertFormat::MxFp8 | ExpertFormat::MxFp4, None) => {}
    }
    let mut out = vec![0u8; layout.total_bytes as usize];
    if let (Some(off), Some(f)) = (layout.factors_off, factors) {
        for (i, value) in f.iter().enumerate() {
            let at = off as usize + i * 4;
            out[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    let s = layout.scales_off as usize;
    out[s..s + scales.len()].copy_from_slice(scales);
    let c = layout.codes_off as usize;
    out[c..c + codes.len()].copy_from_slice(codes);
    Ok(out)
}

/// The exact payload size for a shape.
pub(crate) fn expected_len(format: ExpertFormat, shape: &[u64]) -> Result<usize> {
    let layout = layout_for_shape(format, shape)?;
    Ok(layout.total_bytes as usize)
}

fn decode_with<T>(
    payload: &[u8],
    layout: &NativeExpertLayout,
    out: &mut [T],
    decode: fn(&ExpertTensor<'_>, &mut [T]) -> Result<()>,
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes {
        return Err(err("mcf: native expert payload size mismatch"));
    }
    let s = layout.scales_off as usize;
    let scales = &payload[s..s + layout.scales_len as usize];
    let c = layout.codes_off as usize;
    let codes = &payload[c..c + layout.codes_len as usize];
    let factors: Option<Vec<f32>> = layout.factors_off.map(|off| {
        let off = off as usize;
        payload[off..off + layout.factors_len as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    });
    let tensor = ExpertTensor {
        format: layout.format,
        packed: codes,
        scale: scales,
        amax: factors.as_deref(),
        // Factors are already folded; the dequantiser divides by this.
        denominator: 1.0,
        experts: layout.experts,
        rows: layout.rows,
        packed_cols: layout.packed_cols(),
    };
    decode(&tensor, out)
}

/// Dequantises one expert slice `[rows, cols]` of a native payload to `f32`,
/// exact in `f32`, without allocating or decoding the other experts.
pub fn decode_expert_slice_to_f32(
    payload: &[u8],
    layout: &NativeExpertLayout,
    expert: usize,
    out: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes {
        return Err(err("mcf: native expert payload size mismatch"));
    }
    let (codes_range, scales_range, factors_range) = layout
        .expert_ranges(expert)
        .ok_or(err("mcf: expert index out of range"))?;
    let codes = payload
        .get(codes_range)
        .ok_or(err("mcf: native expert codes out of range"))?;
    let scales = payload
        .get(scales_range)
        .ok_or(err("mcf: native expert scales out of range"))?;
    let factor = if factors_range.is_empty() {
        None
    } else {
        let bytes = payload
            .get(factors_range)
            .ok_or(err("mcf: native expert factor out of range"))?;
        let arr: [u8; 4] = bytes
            .try_into()
            .map_err(|_| err("mcf: native expert factor length mismatch"))?;
        Some([f32::from_le_bytes(arr)])
    };
    let tensor = ExpertTensor {
        format: layout.format,
        packed: codes,
        scale: scales,
        amax: factor.as_ref().map(|f| f.as_slice()),
        denominator: 1.0,
        experts: 1,
        rows: layout.rows,
        packed_cols: layout.packed_cols(),
    };
    dequantize_experts_to_f32(&tensor, out)
}

/// Dequantises a native payload to bf16 bytes, exact in f32.
pub fn decode_to_bf16(payload: &[u8], layout: &NativeExpertLayout, out: &mut [u8]) -> Result<()> {
    decode_with(payload, layout, out, dequantize_experts_to_bf16)
}

/// Dequantises a native payload to `f32`, exact in f32.
pub fn decode_to_f32(payload: &[u8], layout: &NativeExpertLayout, out: &mut [f32]) -> Result<()> {
    decode_with(payload, layout, out, dequantize_experts_to_f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp::bf16_to_f32;

    fn values(out: &[u8]) -> Vec<f32> {
        out.as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect()
    }

    #[test]
    fn nvfp4_round_trips_through_the_payload() {
        let shape = [2u64, 1, 16];
        let mut codes = [0u8; 16];
        for (i, byte) in codes.iter_mut().enumerate() {
            *byte = (2 * i) as u8 | (((2 * i + 1) as u8) << 4);
        }
        let scales = [0x38u8, 0x38];
        let factors = [2.0f32, 4.0];
        let payload =
            encode(ExpertFormat::NvFp4, &shape, &codes, &scales, Some(&factors)).expect("encode");
        let layout = layout_for(ExpertFormat::NvFp4, &shape, payload.len()).expect("layout");
        assert_eq!(layout.dtype(), NVFP4);
        let mut out = vec![0u8; 2 * 16 * 2];
        decode_to_bf16(&payload, &layout, &mut out).expect("decode");
        let got = values(&out);
        let want = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (i, &v) in want.iter().enumerate() {
            assert_eq!(got[i], v * 2.0, "expert 0 col {i}");
        }
        for (i, &v) in want.iter().enumerate() {
            assert_eq!(got[16 + i], v * 4.0, "expert 1 col {i}");
        }
    }

    #[test]
    fn mxfp8_round_trips_through_the_payload() {
        let shape = [1u64, 1, 32];
        let codes = [0x38u8; 32]; // 1.0
        let scales = [128u8]; // 2^1
        let payload = encode(ExpertFormat::MxFp8, &shape, &codes, &scales, None).expect("encode");
        let layout = layout_for(ExpertFormat::MxFp8, &shape, payload.len()).expect("layout");
        assert_eq!(layout.dtype(), MXFP8);
        assert_eq!(layout.factors_off, None);
        let mut out = vec![0u8; 32 * 2];
        decode_to_bf16(&payload, &layout, &mut out).expect("decode");
        assert!(values(&out).iter().all(|v| *v == 2.0));
    }

    #[test]
    fn mxfp4_round_trips_and_decodes_per_slice() {
        let shape = [2u64, 2, 32];
        let mut codes = [0u8; 2 * 2 * 16];
        for (i, byte) in codes.iter_mut().enumerate() {
            *byte = ((i % 7 + 1) as u8) | (((8 + (i % 7 + 1)) as u8) << 4);
        }
        let scales = [127u8, 128, 126, 129];
        let payload = encode(ExpertFormat::MxFp4, &shape, &codes, &scales, None).expect("encode");
        let layout = layout_for(ExpertFormat::MxFp4, &shape, payload.len()).expect("layout");
        assert_eq!(layout.dtype(), MXFP4);
        assert_eq!(layout.factors_off, None);
        assert_eq!(layout.scales_off, 0);
        assert_eq!(layout.codes_off, 64);

        let mut all = vec![0.0f32; 2 * 2 * 32];
        decode_to_f32(&payload, &layout, &mut all).expect("decode all");
        for e in 0..2 {
            let mut slice = vec![0.0f32; 2 * 32];
            decode_expert_slice_to_f32(&payload, &layout, e, &mut slice).expect("decode slice");
            assert_eq!(slice, all[e * 64..(e + 1) * 64], "expert {e}");
        }
    }

    #[test]
    fn shapes_and_lengths_are_validated() {
        let shape = [1u64, 1, 16];
        assert!(layout_for(ExpertFormat::NvFp4, &shape, 0).is_err());
        assert!(layout_for(ExpertFormat::NvFp4, &[1, 1], 0).is_err());
        assert!(layout_for(ExpertFormat::NvFp4, &[1, 1, 24], 0).is_err());
        assert!(encode(ExpertFormat::NvFp4, &shape, &[0; 8], &[0x38], None).is_err());
        assert!(encode(ExpertFormat::MxFp8, &shape, &[0; 16], &[0], Some(&[1.0])).is_err());
    }
}
