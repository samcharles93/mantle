//! Native NVFP4 (0x0080) and MXFP8 (0x0081) expert payloads, MCF v1.3.
//!
//! Both are compound layouts for a rank-3 tensor `[experts, rows, cols]`,
//! carrying the published checkpoint's expert bytes unchanged. Each region is
//! 64-byte aligned, following the gq* precedent.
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
        }
    }

    /// Code bytes in one row: two E2M1 codes per byte for `NVFP4`, one E4M3 per
    /// value for `MXFP8`.
    pub fn packed_cols(&self) -> usize {
        match self.format {
            ExpertFormat::NvFp4 => self.cols / 2,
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

/// Validates a rank-3 shape and computes the payload layout. `raw_len` must be
/// the exact payload size.
pub fn layout_for(
    format: ExpertFormat,
    shape: &[u64],
    raw_len: usize,
) -> Result<NativeExpertLayout> {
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
        ExpertFormat::NvFp4 => (elems / 2) as u64,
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
        ExpertFormat::MxFp8 => (None, 0, 0),
    };
    let codes_off = scales_off
        .checked_add(scales_len)
        .and_then(align64)
        .ok_or(err("mcf: expert tensor too large"))?;
    let total_bytes = codes_off
        .checked_add(codes_len)
        .ok_or(err("mcf: expert tensor too large"))?;
    if total_bytes != raw_len as u64 {
        return Err(err("mcf: native expert payload size mismatch"));
    }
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
        (ExpertFormat::MxFp8, Some(_)) => return Err(err("mcf: MXFP8 experts carry no factors")),
        (ExpertFormat::MxFp8, None) => {}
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
    // layout_for validates against a length; compute it independently here.
    if shape.len() != 3 {
        return Err(err(
            "mcf: native expert tensors are rank 3 [experts, rows, cols]",
        ));
    }
    if shape[0] == 0 || shape[1] == 0 || shape[2] == 0 {
        return Err(err("mcf: native expert tensor has an empty dimension"));
    }
    let block = format.block() as u64;
    if block == 0 || !shape[2].is_multiple_of(block) {
        return Err(err("mcf: native expert columns are not whole scale blocks"));
    }
    let elems = shape[0]
        .checked_mul(shape[1])
        .and_then(|n| n.checked_mul(shape[2]))
        .ok_or(err("mcf: expert tensor too large"))?;
    let scales = elems / block;
    let codes = match format {
        ExpertFormat::NvFp4 => elems / 2,
        ExpertFormat::MxFp8 => elems,
    };
    let factors = match format {
        ExpertFormat::NvFp4 => align64(
            shape[0]
                .checked_mul(4)
                .ok_or(err("mcf: expert tensor too large"))?,
        )
        .ok_or(err("mcf: expert tensor too large"))?,
        ExpertFormat::MxFp8 => 0,
    };
    let codes_off = factors
        .checked_add(scales)
        .and_then(align64)
        .ok_or(err("mcf: expert tensor too large"))?;
    let total = codes_off
        .checked_add(codes)
        .ok_or(err("mcf: expert tensor too large"))?;
    usize::try_from(total).map_err(|_| err("mcf: expert tensor too large"))
}

/// Dequantises a native payload to little-endian bf16 bytes, exact in f32.
pub fn decode_to_bf16(payload: &[u8], layout: &NativeExpertLayout, out: &mut [u8]) -> Result<()> {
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
        packed_cols: match layout.format {
            ExpertFormat::NvFp4 => layout.cols / 2,
            ExpertFormat::MxFp8 => layout.cols,
        },
    };
    dequantize_experts_to_bf16(&tensor, out)
}

/// Dequantises a native payload to `f32`, exact in f32.
pub fn decode_to_f32(payload: &[u8], layout: &NativeExpertLayout, out: &mut [f32]) -> Result<()> {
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
        denominator: 1.0,
        experts: layout.experts,
        rows: layout.rows,
        packed_cols: match layout.format {
            ExpertFormat::NvFp4 => layout.cols / 2,
            ExpertFormat::MxFp8 => layout.cols,
        },
    };
    dequantize_experts_to_f32(&tensor, out)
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
    fn shapes_and_lengths_are_validated() {
        let shape = [1u64, 1, 16];
        assert!(layout_for(ExpertFormat::NvFp4, &shape, 0).is_err());
        assert!(layout_for(ExpertFormat::NvFp4, &[1, 1], 0).is_err());
        assert!(layout_for(ExpertFormat::NvFp4, &[1, 1, 24], 0).is_err());
        assert!(encode(ExpertFormat::NvFp4, &shape, &[0; 8], &[0x38], None).is_err());
        assert!(encode(ExpertFormat::MxFp8, &shape, &[0; 16], &[0], Some(&[1.0])).is_err());
    }
}
