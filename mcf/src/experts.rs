//! Inkling-2-Mini expert weight import: NVFP4 and MXFP8 stacked expert tensors
//! dequantised to bf16, ported from transformers'
//! `Inkling2LoopDequantizeExperts`.
//!
//! Both formats store all experts in one tensor, expert-major. Per expert the
//! rows are contiguous.
//!
//! - NVFP4: `packed` is U8 with two E2M1 codes per byte (the even element in
//!   the low nibble), `scale` is float8 E4M3 with one scale per 16 values, and
//!   a per-expert factor `amax[e] / denominator` multiplies the result.
//! - MXFP8: `packed` is float8 E4M3 values with one power-of-two scale byte per
//!   32 values, whose value is `2^(scale - 127)`.
//!
//! Dequantisation is exact in f32; the bf16 output rounds once.

use crate::error::{McfError, Result};
use crate::fp::bf16_from_f32;
use crate::fp8::{
    MXFP4_BLOCK_SIZE, MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE, decode_mxfp4_row, decode_mxfp8_row,
    decode_nvfp4_row,
};

/// Which checkpoint expert format a tensor uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat {
    /// Codes packed two per byte, E4M3 block scale per 16, per-expert factor.
    NvFp4,
    /// E4M3 values, E8M0 block scale per 32.
    MxFp8,
    /// Codes packed two per byte, E8M0 block scale per 32.
    MxFp4,
}

impl ExpertFormat {
    /// Values per block: the scale divisor.
    pub fn block(self) -> usize {
        match self {
            Self::NvFp4 => NVFP4_BLOCK_SIZE,
            Self::MxFp8 => MXFP8_BLOCK_SIZE,
            Self::MxFp4 => MXFP4_BLOCK_SIZE,
        }
    }

    /// Output columns for a packed row of `packed_cols` bytes.
    pub fn columns(self, packed_cols: usize) -> usize {
        match self {
            Self::NvFp4 | Self::MxFp4 => packed_cols * 2,
            Self::MxFp8 => packed_cols,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::NvFp4 => "NVFP4",
            Self::MxFp8 => "MXFP8",
            Self::MxFp4 => "MXFP4",
        }
    }
}

/// One stacked expert tensor and the companion payloads its format needs.
#[derive(Clone, Copy, Debug)]
pub struct ExpertTensor<'a> {
    pub format: ExpertFormat,
    /// Codes: two E2M1 per byte (NVFP4) or one E4M3 per byte (MXFP8).
    pub packed: &'a [u8],
    /// E4M3 scale per 16 values (NVFP4) or an E8M0 scale byte per 32 (MXFP8).
    pub scale: &'a [u8],
    /// Per-expert `amax`, NVFP4 only.
    pub amax: Option<&'a [f32]>,
    /// NVFP4 per-expert factor denominator.
    pub denominator: f32,
    pub experts: usize,
    pub rows: usize,
    pub packed_cols: usize,
}

/// Dequantises a stacked expert tensor into bf16 bytes.
///
/// `out` must hold `experts * rows * cols * 2` bytes, `cols` coming from
/// [`ExpertFormat::columns`].
pub fn dequantize_experts_to_bf16(t: &ExpertTensor<'_>, out: &mut [u8]) -> Result<()> {
    let want_out = t
        .experts
        .checked_mul(t.rows)
        .and_then(|n| n.checked_mul(t.format.columns(t.packed_cols)))
        .and_then(|n| n.checked_mul(2))
        .ok_or(McfError::InvalidInput("mcf: expert tensor too large"))?;
    if out.len() != want_out {
        return Err(McfError::InvalidInput(
            "mcf: expert output buffer size mismatch",
        ));
    }
    let mut dst = out.as_chunks_mut::<2>().0.iter_mut();
    dequantize_experts_with(t, |value| {
        let bits = bf16_from_f32(value).to_le_bytes();
        let pair = dst.next().expect("length checked");
        pair[0] = bits[0];
        pair[1] = bits[1];
    })
}

/// Dequantises a stacked expert tensor into `f32` values, exact in f32.
///
/// `out` must hold `experts * rows * cols` elements, `cols` coming from
/// [`ExpertFormat::columns`].
pub fn dequantize_experts_to_f32(t: &ExpertTensor<'_>, out: &mut [f32]) -> Result<()> {
    let want_out = t
        .experts
        .checked_mul(t.rows)
        .and_then(|n| n.checked_mul(t.format.columns(t.packed_cols)))
        .ok_or(McfError::InvalidInput("mcf: expert tensor too large"))?;
    if out.len() != want_out {
        return Err(McfError::InvalidInput(
            "mcf: expert output buffer size mismatch",
        ));
    }
    let mut idx = 0usize;
    dequantize_experts_with(t, |value| {
        out[idx] = value;
        idx += 1;
    })
}

fn dequantize_experts_with(t: &ExpertTensor<'_>, mut emit: impl FnMut(f32)) -> Result<()> {
    let ExpertTensor {
        format,
        packed,
        scale,
        amax,
        denominator,
        experts,
        rows,
        packed_cols,
    } = *t;
    let cols = format.columns(packed_cols);
    let block = format.block();
    if experts == 0 || rows == 0 || packed_cols == 0 {
        return Err(McfError::InvalidInput(
            "mcf: expert tensor has an empty dimension",
        ));
    }
    if !cols.is_multiple_of(block) {
        return Err(McfError::InvalidInput(
            "mcf: expert columns are not whole scale blocks",
        ));
    }
    let scale_cols = cols / block;
    let want_packed = experts
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(packed_cols))
        .ok_or(McfError::InvalidInput("mcf: expert tensor too large"))?;
    if packed.len() != want_packed {
        return Err(McfError::InvalidInput(
            "mcf: expert packed payload size mismatch",
        ));
    }
    let want_scale = experts
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(scale_cols))
        .ok_or(McfError::InvalidInput("mcf: expert tensor too large"))?;
    if scale.len() != want_scale {
        return Err(McfError::InvalidInput(
            "mcf: expert scale payload size mismatch",
        ));
    }
    let factors: Option<Vec<f32>> = match format {
        ExpertFormat::NvFp4 => {
            let amax = amax.ok_or(McfError::InvalidInput("mcf: NVFP4 experts need amax"))?;
            if amax.len() != experts {
                return Err(McfError::InvalidInput("mcf: NVFP4 amax count mismatch"));
            }
            if !denominator.is_finite() || denominator == 0.0 {
                return Err(McfError::InvalidInput(
                    "mcf: NVFP4 denominator is not usable",
                ));
            }
            Some(amax.iter().map(|a| a / denominator).collect())
        }
        ExpertFormat::MxFp8 | ExpertFormat::MxFp4 => None,
    };

    for e in 0..experts {
        let factor = factors.as_ref().map_or(1.0, |f| f[e]);
        let packed_base = e * rows * packed_cols;
        let scale_base = e * rows * scale_cols;
        for r in 0..rows {
            let prow = &packed[packed_base + r * packed_cols..packed_base + (r + 1) * packed_cols];
            let srow = &scale[scale_base + r * scale_cols..scale_base + (r + 1) * scale_cols];
            match format {
                ExpertFormat::NvFp4 => decode_nvfp4_row(prow, srow, packed_cols, factor, &mut emit),
                ExpertFormat::MxFp8 => decode_mxfp8_row(prow, srow, cols, &mut emit),
                ExpertFormat::MxFp4 => decode_mxfp4_row(prow, srow, packed_cols, &mut emit),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp::bf16_to_f32;

    #[allow(clippy::too_many_arguments)]
    fn dequant(
        format: ExpertFormat,
        packed: &[u8],
        scale: &[u8],
        amax: Option<&[f32]>,
        denominator: f32,
        experts: usize,
        rows: usize,
        packed_cols: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let t = ExpertTensor {
            format,
            packed,
            scale,
            amax,
            denominator,
            experts,
            rows,
            packed_cols,
        };
        dequantize_experts_to_bf16(&t, out)
    }

    fn read_bf16(bytes: &[u8], index: usize) -> f32 {
        bf16_to_f32(u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]))
    }

    #[test]
    fn nvfp4_decodes_codes_scales_and_the_expert_factor() {
        // One expert, one row, 16 values: packed 8 bytes, one E4M3 scale.
        let mut packed = [0u8; 8];
        // Codes 0..15 in order: even elements low nibble, odd high nibble.
        for (i, byte) in packed.iter_mut().enumerate() {
            *byte = (2 * i) as u8 | (((2 * i + 1) as u8) << 4);
        }
        let scale = [0x38u8]; // 1.0
        let amax = [2.0f32];
        let mut out = vec![0u8; 16 * 2];
        dequant(
            ExpertFormat::NvFp4,
            &packed,
            &scale,
            Some(&amax),
            1.0,
            1,
            1,
            8,
            &mut out,
        )
        .expect("dequant");
        let want = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        // The per-expert factor is amax / denominator = 2.
        for (c, &v) in want.iter().enumerate() {
            assert_eq!(read_bf16(&out, c), v * 2.0, "col {c}");
        }
    }

    #[test]
    fn nvfp4_applies_a_per_expert_factor() {
        // Two experts, one row, 16 values of code 1 (0.5), scale 1.0, amax 4/1.
        let mut packed = [0u8; 16];
        packed.fill(0x22); // both nibbles code 2 = 1.0
        let scale = [0x38u8; 2]; // 1.0 per expert row
        let amax = [4.0f32, 8.0];
        let mut out = vec![0u8; 2 * 16 * 2];
        dequant(
            ExpertFormat::NvFp4,
            &packed,
            &scale,
            Some(&amax),
            2.0,
            2,
            1,
            8,
            &mut out,
        )
        .expect("dequant");
        // amax / denominator: 4 / 2 = 2 for the first expert, 8 / 2 = 4.
        assert_eq!(read_bf16(&out, 0), 2.0);
        assert_eq!(read_bf16(&out, 16), 4.0);
    }

    #[test]
    fn mxfp8_uses_the_e8m0_power_of_two_scale() {
        let packed = [0x38u8; 32]; // 1.0 values
        let scale = [127u8]; // 2^0
        let mut out = vec![0u8; 32 * 2];
        dequant(
            ExpertFormat::MxFp8,
            &packed,
            &scale,
            None,
            1.0,
            1,
            1,
            32,
            &mut out,
        )
        .expect("dequant");
        assert_eq!(read_bf16(&out, 0), 1.0);
        let scale = [128u8]; // 2^1
        dequant(
            ExpertFormat::MxFp8,
            &packed,
            &scale,
            None,
            1.0,
            1,
            1,
            32,
            &mut out,
        )
        .expect("dequant");
        assert_eq!(read_bf16(&out, 0), 2.0);
    }

    #[test]
    fn mxfp4_uses_e2m1_nibbles_and_e8m0_scales() {
        let mut packed = [0u8; 16];
        for (i, byte) in packed.iter_mut().enumerate().take(8) {
            *byte = (2 * i) as u8 | (((2 * i + 1) as u8) << 4);
        }
        let scale = [128u8]; // 2^1 = 2.0
        let mut out = vec![0u8; 32 * 2];
        dequant(
            ExpertFormat::MxFp4,
            &packed,
            &scale,
            None,
            1.0,
            1,
            1,
            16,
            &mut out,
        )
        .expect("dequant");
        let want = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (c, &v) in want.iter().enumerate() {
            assert_eq!(read_bf16(&out, c), v * 2.0, "col {c}");
        }
        for c in 16..32 {
            assert_eq!(read_bf16(&out, c), 0.0, "col {c}");
        }
    }

    #[test]
    fn shape_and_size_mismatches_are_refused() {
        let packed = [0u8; 8];
        let scale = [0x78u8];
        let mut out = vec![0u8; 16 * 2];
        assert!(
            dequant(
                ExpertFormat::NvFp4,
                &packed,
                &scale,
                None,
                1.0,
                1,
                1,
                8,
                &mut out
            )
            .is_err()
        );
        assert!(
            dequant(
                ExpertFormat::NvFp4,
                &packed,
                &scale,
                Some(&[1.0]),
                1.0,
                1,
                1,
                8,
                &mut out[..16]
            )
            .is_err()
        );
    }
}
