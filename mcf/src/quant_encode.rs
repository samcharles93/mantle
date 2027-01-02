//! Symmetric scalar encoders for the q* and k* families.
//!
//! Each 32-element block gets the scale that minimises its reconstruction
//! error weighted by x^2. Codes span the full two's-complement range of the bit
//! width ([-8, 7] at 4 bits); 8-bit codes stay in [-127, 127].

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{float32_to_fp16, fp16_to_f32};
use crate::le;
use crate::parallel;
use crate::quant_payload::{align64, to_usize};
use rayon::prelude::*;

/// Signed code range writers use for a bit width.
pub fn quant_code_range(bits: u32) -> (i32, i32) {
    if bits >= 8 {
        return (-127, 127);
    }
    if bits == 0 {
        return (0, 0);
    }
    let n = 1i32 << (bits - 1);
    (-n, n - 1)
}

/// Candidate span for the scale search, as fractions of the largest code
/// magnitude the group's largest |x| maps onto.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaleGrid {
    from: f64,
    to: f64,
    steps: u32,
}

pub(crate) fn grid_for_bits(bits: u32) -> ScaleGrid {
    if bits >= 8 {
        ScaleGrid {
            from: 0.9,
            to: 1.0,
            steps: 10,
        }
    } else {
        ScaleGrid {
            from: 0.85,
            to: 1.2,
            steps: 24,
        }
    }
}

/// Scale minimising `sum(w_i * (x_i - s*q_i)^2)`, where `q = clamp(round(x/s))`.
pub(crate) fn best_scale(x: &[f32], lo: i32, hi: i32, signed: bool, grid: ScaleGrid) -> f32 {
    best_scale_weighted(x, None, lo, hi, signed, grid)
}

pub(crate) fn best_scale_weighted(
    x: &[f32],
    weights: Option<&[f64]>,
    lo: i32,
    hi: i32,
    signed: bool,
    grid: ScaleGrid,
) -> f32 {
    let mut amax = 0f32;
    let mut xm = 0f32;
    for &value in x {
        let abs = value.abs();
        if abs > amax {
            amax = abs;
            xm = value;
        }
    }
    if amax == 0.0 {
        return 0.0;
    }
    let mut sign = 1.0f64;
    if signed && xm > 0.0 && -lo > hi {
        sign = -1.0;
    }
    let nmax = f64::from(-lo);
    let mut best_score = -1.0f64;
    let mut best_s = 0.0f64;

    try_scale_weighted(
        x,
        weights,
        f64::from(hi),
        sign,
        amax,
        lo,
        hi,
        &mut best_score,
        &mut best_s,
    );
    try_scale_weighted(
        x,
        weights,
        nmax,
        sign,
        amax,
        lo,
        hi,
        &mut best_score,
        &mut best_s,
    );
    for step in 0..=grid.steps {
        let factor = grid.from + (grid.to - grid.from) * f64::from(step) / f64::from(grid.steps);
        try_scale_weighted(
            x,
            weights,
            nmax * factor,
            sign,
            amax,
            lo,
            hi,
            &mut best_score,
            &mut best_s,
        );
    }
    for _ in 0..2 {
        if best_s == 0.0 {
            break;
        }
        let (score, s) = fit_score_weighted(x, weights, 1.0 / best_s, lo, hi);
        if score <= best_score {
            break;
        }
        best_score = score;
        best_s = s;
    }
    best_s as f32
}

#[allow(clippy::too_many_arguments)]
fn try_scale_weighted(
    x: &[f32],
    weights: Option<&[f64]>,
    target: f64,
    sign: f64,
    amax: f32,
    lo: i32,
    hi: i32,
    best_score: &mut f64,
    best_s: &mut f64,
) {
    let (score, s) = fit_score_weighted(x, weights, sign * target / f64::from(amax), lo, hi);
    if score > *best_score {
        *best_score = score;
        *best_s = s;
    }
}

/// Quantizes with the inverse scale and returns the weighted least-squares
/// scale for the resulting codes plus its score.
fn fit_score_weighted(
    x: &[f32],
    weights: Option<&[f64]>,
    iscale: f64,
    lo: i32,
    hi: i32,
) -> (f64, f64) {
    let mut sxq = 0f64;
    let mut sqq = 0f64;
    for (i, &value) in x.iter().enumerate() {
        let v = f64::from(value);
        let q = f64::from(clamp_code((v * iscale).round(), lo, hi));
        let weight = weights.and_then(|w| w.get(i).copied()).unwrap_or(v * v);
        sxq += weight * v * q;
        sqq += weight * q * q;
    }
    if sqq == 0.0 {
        return (-1.0, 0.0);
    }
    (sxq * sxq / sqq, sxq / sqq)
}

fn clamp_code(value: f64, lo: i32, hi: i32) -> i32 {
    if value < f64::from(lo) {
        return lo;
    }
    if value > f64::from(hi) {
        return hi;
    }
    value as i32
}

/// Fills `q` with the nearest codes under scale `s` and returns the
/// x^2-weighted squared reconstruction error.
pub(crate) fn quantize_with_scale(x: &[f32], q: &mut [i8], s: f32, lo: i32, hi: i32) -> f64 {
    quantize_with_scale_weighted(x, None, q, s, lo, hi)
}

pub(crate) fn quantize_with_scale_weighted(
    x: &[f32],
    weights: Option<&[f64]>,
    q: &mut [i8],
    s: f32,
    lo: i32,
    hi: i32,
) -> f64 {
    q.fill(0);
    if s == 0.0 {
        let mut error = 0f64;
        for (i, &value) in x.iter().enumerate() {
            let v = f64::from(value);
            let w = weights.and_then(|w| w.get(i).copied()).unwrap_or(v * v);
            error += w * v * v;
        }
        return error;
    }
    let inv = 1.0 / f64::from(s);
    let mut error = 0f64;
    for (i, (slot, &value)) in q.iter_mut().zip(x.iter()).enumerate() {
        let v = f64::from(value);
        let code = clamp_code((v * inv).round(), lo, hi);
        *slot = code as i8;
        let delta = v - f64::from(s) * f64::from(code);
        let w = weights.and_then(|w| w.get(i).copied()).unwrap_or(v * v);
        error += w * delta * delta;
    }
    error
}

/// Writes 32 signed codes as `bits`-wide two's-complement fields, LSB first.
pub(crate) fn pack_codes(dst: &mut [u8], q: &[i8; 32], bits: u32) -> Result<()> {
    if bits == 0 || bits > 32 {
        return Err(McfError::InvalidInput("mcf: invalid code block size"));
    }
    let expected = (32 * bits / 8) as usize;
    if dst.len() < expected {
        return Err(McfError::InvalidInput("mcf: invalid code block size"));
    }
    dst.fill(0);
    match bits {
        8 => {
            for (slot, &value) in dst.iter_mut().zip(q.iter()) {
                *slot = value as u8;
            }
        }
        4 => {
            for i in (0..32).step_by(2) {
                dst[i / 2] = ((q[i] as u8) & 0x0F) | ((q[i + 1] as u8) << 4);
            }
        }
        _ => {
            let mask = (1u32 << bits) - 1;
            let mut bit_pos = 0usize;
            for &value in q {
                let unsigned = u32::from(value as u8) & mask;
                for bit in 0..bits {
                    if unsigned >> bit & 1 == 1 {
                        dst[bit_pos >> 3] |= 1 << (bit_pos & 7);
                    }
                    bit_pos += 1;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn check_encode_shape(src: &[f32], rows: usize, cols: usize) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    if src.len() != expected {
        return Err(McfError::InvalidInput(
            "mcf: quant tensor source length mismatch",
        ));
    }
    if src
        .iter()
        .any(|value| value.is_nan() || value.is_infinite())
    {
        return Err(McfError::InvalidInput(
            "mcf: quant tensor contains NaN or Inf",
        ));
    }
    Ok(())
}

/// Maps a q* bit width to its dtype.
pub fn q_dtype_for_bits(bits: u32) -> Result<DType> {
    match bits {
        8 => Ok(DType::Q8),
        _ => Err(McfError::InvalidInput("mcf: unsupported q* bit width")),
    }
}

/// Maps a k* bit width to its dtype.
pub fn k_dtype_for_bits(bits: u32) -> Result<DType> {
    match bits {
        6 => Ok(DType::K6),
        4 => Ok(DType::K4),
        _ => Err(McfError::InvalidInput("mcf: unsupported k* bit width")),
    }
}

/// Encodes a row-major rank-2 tensor as a q8 payload.
pub fn encode_q_tensor(src: &[f32], rows: usize, cols: usize, bits: u32) -> Result<Vec<u8>> {
    let dtype = q_dtype_for_bits(bits)?;
    check_encode_shape(src, rows, cols)?;
    let shape = [rows as u64, cols as u64];
    let size = crate::quant_payload::quant_payload_size(&shape, dtype)?;

    let blocks_per_row = cols.div_ceil(32);
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let block_bytes = (32 * bits / 8) as usize;
    let data_off = to_usize(
        align64(
            (total_blocks as u64)
                .checked_mul(2)
                .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
        )
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    )?;

    let total = to_usize(size)?;
    let mut payload = vec![0u8; total];
    let scale_len = to_usize(
        (total_blocks as u64)
            .checked_mul(2)
            .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    )?;
    let (scales, data) = payload.split_at_mut(data_off);
    let scales = scales
        .get_mut(..scale_len)
        .ok_or(McfError::InvalidInput("mcf: quant payload too large"))?;
    let (lo, hi) = quant_code_range(bits);
    let grid = grid_for_bits(bits);

    let chunk = parallel::chunk_len(rows);
    let scale_chunk = chunk * blocks_per_row * 2;
    let data_chunk = chunk * blocks_per_row * block_bytes;
    scales
        .par_chunks_mut(scale_chunk)
        .zip(data.par_chunks_mut(data_chunk))
        .enumerate()
        .try_for_each(|(chunk_index, (scale_slice, data_slice))| -> Result<()> {
            let row0 = chunk_index * chunk;
            let chunk_rows = scale_slice.len() / (blocks_per_row * 2);
            let mut q = [0i8; 32];
            for local_row in 0..chunk_rows {
                let row = row0 + local_row;
                for block in 0..blocks_per_row {
                    let start = block * 32;
                    let end = (start + 32).min(cols);
                    let x = src.get(row * cols + start..row * cols + end).ok_or(
                        McfError::InvalidInput("mcf: quant tensor source length mismatch"),
                    )?;
                    let scale = best_scale(x, lo, hi, true, grid);
                    let h = float32_to_fp16(scale);
                    quantize_with_scale(x, &mut q[..x.len()], fp16_to_f32(h), lo, hi);
                    q[x.len()..].fill(0);
                    let block_index = local_row * blocks_per_row + block;
                    le::set_u16(scale_slice, block_index * 2, h)
                        .ok_or(McfError::InvalidInput("mcf: quant payload too large"))?;
                    let offset = block_index * block_bytes;
                    let dst = data_slice
                        .get_mut(offset..offset + block_bytes)
                        .ok_or(McfError::InvalidInput("mcf: quant payload too large"))?;
                    pack_codes(dst, &q, bits)?;
                }
            }
            Ok(())
        })?;
    Ok(payload)
}

/// Losslessly packs pre-quantized `i8` codes (`[rows, cols]`) and IEEE `f16`
/// group-32 scales (`[rows, ceil(cols / 32)]`) into an MCF [`DType::Q8`]
/// payload without re-quantizing.
pub fn pack_q8_packed(
    rows: usize,
    cols: usize,
    codes: &[i8],
    scales_f16: &[u16],
) -> Result<Vec<u8>> {
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: q8 tensor shape has zero dim"));
    }
    let blocks_per_row = cols.div_ceil(32);
    let expected_codes = rows
        .checked_mul(cols)
        .ok_or(McfError::InvalidInput("mcf: q8 tensor too large"))?;
    let expected_scales = rows
        .checked_mul(blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: q8 tensor too large"))?;
    if codes.len() != expected_codes || scales_f16.len() != expected_scales {
        return Err(McfError::InvalidInput(
            "mcf: q8 packed input slice length mismatch",
        ));
    }

    let shape = [rows as u64, cols as u64];
    let total = to_usize(crate::quant_payload::quant_payload_size(&shape, DType::Q8)?)?;
    let scale_bytes = expected_scales
        .checked_mul(2)
        .ok_or(McfError::InvalidInput("mcf: q8 tensor too large"))?;
    let data_off = to_usize(
        align64(scale_bytes as u64).ok_or(McfError::InvalidInput("mcf: q8 tensor too large"))?,
    )?;
    let row_stride = blocks_per_row * 32;

    let mut payload = vec![0u8; total];
    for (dst, &s) in payload[..scale_bytes]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(scales_f16)
    {
        *dst = s.to_le_bytes();
    }
    for (r, src_row) in codes.chunks_exact(cols).enumerate() {
        let dst_start = data_off + r * row_stride;
        for (dst, &code) in payload[dst_start..dst_start + cols].iter_mut().zip(src_row) {
            *dst = code as u8;
        }
    }
    Ok(payload)
}

/// Encodes a row-major rank-2 tensor as a k4 or k6 payload.
pub fn encode_k_tensor(src: &[f32], rows: usize, cols: usize, bits: u32) -> Result<Vec<u8>> {
    encode_k_tensor_weighted(src, rows, cols, bits, None)
}

/// Encodes a row-major rank-2 tensor as a k4 or k6 payload with optional
/// per-column activation importance weights.
pub fn encode_k_tensor_weighted(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    importance: Option<&[f32]>,
) -> Result<Vec<u8>> {
    let dtype = k_dtype_for_bits(bits)?;
    check_encode_shape(src, rows, cols)?;
    if importance.is_some_and(|imp| imp.len() != cols) {
        return Err(McfError::InvalidInput(
            "mcf: k* importance length does not match cols",
        ));
    }
    let shape = [rows as u64, cols as u64];
    let size = crate::quant_payload::quant_payload_size(&shape, dtype)?;

    let blocks_per_row = cols.div_ceil(32);
    let super_per_row = blocks_per_row.div_ceil(8);
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let block_bytes = (32 * bits / 8) as usize;
    let super_bytes = (rows as u64)
        .checked_mul(super_per_row as u64)
        .and_then(|value| value.checked_mul(2))
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?;
    let sub_off = to_usize(
        align64(super_bytes).ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    )?;
    let data_off = to_usize(
        align64(
            (sub_off as u64)
                .checked_add(total_blocks as u64)
                .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
        )
        .ok_or(McfError::InvalidInput("mcf: quant tensor too large"))?,
    )?;

    let total = to_usize(size)?;
    let mut payload = vec![0u8; total];
    let super_len = to_usize(super_bytes)?;
    let (supers, rest) = payload.split_at_mut(sub_off);
    let supers = supers
        .get_mut(..super_len)
        .ok_or(McfError::InvalidInput("mcf: quant payload too large"))?;
    let (subs_area, data) = rest.split_at_mut(data_off - sub_off);
    let subs = subs_area
        .get_mut(..total_blocks)
        .ok_or(McfError::InvalidInput("mcf: quant payload too large"))?;
    let (lo, hi) = quant_code_range(bits);
    let grid = grid_for_bits(bits);
    let search_grid = if importance.is_some() {
        ScaleGrid {
            from: 0.70,
            to: 1.25,
            steps: 28,
        }
    } else {
        grid
    };

    let chunk = parallel::chunk_len(rows);
    let super_chunk = chunk * super_per_row * 2;
    let sub_chunk = chunk * blocks_per_row;
    let data_chunk = chunk * blocks_per_row * block_bytes;
    supers
        .par_chunks_mut(super_chunk)
        .zip(subs.par_chunks_mut(sub_chunk))
        .zip(data.par_chunks_mut(data_chunk))
        .enumerate()
        .try_for_each(
            |(chunk_index, ((super_slice, sub_slice), data_slice))| -> Result<()> {
                let row0 = chunk_index * chunk;
                let chunk_rows = super_slice.len() / (super_per_row * 2);
                let mut q = [0i8; 32];
                let mut best_q = [0i8; 32];
                let mut block_scales = [0f32; 8];
                let mut super_weights = [0f64; 256];
                for local_row in 0..chunk_rows {
                    let row = row0 + local_row;
                    for super_block in 0..super_per_row {
                        let b0 = super_block * 8;
                        let b1 = (b0 + 8).min(blocks_per_row);
                        let sb_start = b0 * 32;
                        let sb_end = (b1 * 32).min(cols);
                        let sb_len = sb_end - sb_start;
                        if let Some(imp) = importance {
                            let sb_x = &src[row * cols + sb_start..row * cols + sb_end];
                            let sigma2 = if sb_len == 0 {
                                0.0
                            } else {
                                2.0 * sb_x
                                    .iter()
                                    .map(|&v| f64::from(v) * f64::from(v))
                                    .sum::<f64>()
                                    / sb_len as f64
                            };
                            for (j, (&v, &m)) in sb_x.iter().zip(&imp[sb_start..sb_end]).enumerate()
                            {
                                super_weights[j] =
                                    f64::from(m) * (sigma2 + f64::from(v) * f64::from(v)).sqrt();
                            }
                        }
                        let mut smax = 0f32;
                        for block in b0..b1 {
                            let start = block * 32;
                            let end = (start + 32).min(cols);
                            let x = src.get(row * cols + start..row * cols + end).ok_or(
                                McfError::InvalidInput("mcf: quant tensor source length mismatch"),
                            )?;
                            let blk_w = importance
                                .map(|_| &super_weights[start - sb_start..end - sb_start]);
                            let scale = best_scale_weighted(x, blk_w, lo, hi, false, search_grid);
                            block_scales[block - b0] = scale;
                            smax = smax.max(scale);
                        }
                        let h = float32_to_fp16(smax * 32.0 / 63.0);
                        let super_scale = fp16_to_f32(h);
                        le::set_u16(
                            super_slice,
                            (local_row * super_per_row + super_block) * 2,
                            h,
                        )
                        .ok_or(McfError::InvalidInput("mcf: quant payload too large"))?;
                        for block in b0..b1 {
                            let start = block * 32;
                            let end = (start + 32).min(cols);
                            let x = src.get(row * cols + start..row * cols + end).ok_or(
                                McfError::InvalidInput("mcf: quant tensor source length mismatch"),
                            )?;
                            let blk_w = importance
                                .map(|_| &super_weights[start - sb_start..end - sb_start]);
                            let sub = fit_sub_scale_weighted(
                                x,
                                blk_w,
                                &mut q,
                                &mut best_q,
                                block_scales[block - b0],
                                super_scale,
                                lo,
                                hi,
                            );
                            let block_index = local_row * blocks_per_row + block;
                            *sub_slice
                                .get_mut(block_index)
                                .ok_or(McfError::InvalidInput("mcf: quant payload too large"))? =
                                sub;
                            let offset = block_index * block_bytes;
                            let dst = data_slice
                                .get_mut(offset..offset + block_bytes)
                                .ok_or(McfError::InvalidInput("mcf: quant payload too large"))?;
                            pack_codes(dst, &best_q, bits)?;
                        }
                    }
                }
                Ok(())
            },
        )?;
    Ok(payload)
}

#[allow(clippy::too_many_arguments)]
fn fit_sub_scale_weighted(
    x: &[f32],
    weights: Option<&[f64]>,
    q: &mut [i8; 32],
    best_q: &mut [i8; 32],
    scale: f32,
    super_scale: f32,
    lo: i32,
    hi: i32,
) -> u8 {
    best_q.fill(0);
    if super_scale == 0.0 || scale == 0.0 {
        return 0;
    }
    let base = (scale / super_scale * 32.0).floor() as i64;
    let start = (base - 1).max(0);
    let end = (base + 2).min(63);
    let mut best_error = f64::INFINITY;
    let mut best = 0u8;
    let mut u = start;
    while u <= end {
        let candidate = super_scale * u as f32 / 32.0;
        let error = quantize_with_scale_weighted(x, weights, &mut q[..x.len()], candidate, lo, hi);
        if error < best_error {
            best_error = error;
            best = u as u8;
            best_q[..x.len()].copy_from_slice(&q[..x.len()]);
        }
        u += 1;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(state: &mut u64) -> f64 {
        (splitmix(state) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn synthetic_weights(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut out = vec![0f32; rows * cols];
        for row in 0..rows {
            let row_scale = 0.01 + 0.04 * unit(&mut state);
            for col in 0..cols {
                let mut value = (unit(&mut state) * 2.0 - 1.0) * row_scale;
                if splitmix(&mut state).is_multiple_of(200) {
                    value *= 6.0;
                }
                out[row * cols + col] = value as f32;
            }
        }
        out
    }

    fn absmax_error(x: &[f32], hi: i32) -> f64 {
        let mut amax = 0f64;
        for &value in x {
            amax = amax.max(f64::from(value).abs());
        }
        if amax == 0.0 {
            return 0.0;
        }
        let s = amax / f64::from(hi);
        let mut error = 0f64;
        for &value in x {
            let v = f64::from(value);
            let q = (v / s).round().clamp(f64::from(-hi), f64::from(hi));
            let delta = v - s * q;
            error += v * v * delta * delta;
        }
        error
    }

    fn unpack_codes(src: &[u8], bits: u32) -> [i8; 32] {
        let mut out = [0i8; 32];
        let mut bit_pos = 0usize;
        for slot in &mut out {
            let mut value = 0u32;
            for bit in 0..bits as usize {
                if src[bit_pos >> 3] >> (bit_pos & 7) & 1 == 1 {
                    value |= 1 << bit;
                }
                bit_pos += 1;
            }
            let shift = 32 - bits;
            *slot = ((value << shift) as i32 >> shift) as i8;
        }
        out
    }

    #[test]
    fn best_scale_never_worse_than_absmax() {
        let data = synthetic_weights(64, 256, 1);
        for bits in [2u32, 3, 4, 6, 8] {
            for signed in [false, true] {
                let (lo, hi) = quant_code_range(bits);
                let mut new_error = 0f64;
                let mut old_error = 0f64;
                let (groups, remainder) = data.as_chunks::<32>();
                assert!(remainder.is_empty());
                for group in groups {
                    let scale = best_scale(group, lo, hi, signed, grid_for_bits(bits));
                    let mut q = [0i8; 32];
                    let error = quantize_with_scale(group, &mut q, scale, lo, hi);
                    let old = absmax_error(group, -lo - i32::from(bits < 8));
                    assert!(
                        error <= old * (1.0 + 1e-9),
                        "bits={bits} signed={signed}: error {error} worse than absmax {old}"
                    );
                    new_error += error;
                    old_error += old;
                }
                if bits < 8 {
                    assert!(
                        new_error < 0.95 * old_error,
                        "bits={bits} signed={signed}: total error {new_error} not clearly below absmax {old_error}"
                    );
                }
            }
        }
    }

    #[test]
    fn best_scale_zero_group() {
        assert_eq!(best_scale(&[0f32; 32], -8, 7, true, grid_for_bits(4)), 0.0);
    }

    #[test]
    fn pack_codes_round_trip() {
        for bits in [2u32, 3, 4, 6, 8] {
            let (lo, hi) = quant_code_range(bits);
            let mut q = [0i8; 32];
            for (i, slot) in q.iter_mut().enumerate() {
                *slot = (lo + (i as i32 % (hi - lo + 1))) as i8;
            }
            let mut buf = vec![0u8; (32 * bits / 8) as usize];
            pack_codes(&mut buf, &q, bits).expect("pack");
            assert_eq!(unpack_codes(&buf, bits), q, "bits={bits}");
        }
    }

    #[test]
    fn quant_code_ranges() {
        assert_eq!(quant_code_range(8), (-127, 127));
        assert_eq!(quant_code_range(4), (-8, 7));
        assert_eq!(quant_code_range(2), (-2, 1));
    }

    #[test]
    fn pack_q8_packed_matches_q8_payload_size_and_values() {
        let rows = 3;
        let cols: usize = 40; // non-multiple of 32 exercises zero-padded tail
        let blocks_per_row = cols.div_ceil(32);
        let codes: Vec<i8> = (0..rows * cols)
            .map(|i| ((i % 255) as i32 - 127) as i8)
            .collect();
        let scales: Vec<u16> = (0..rows * blocks_per_row)
            .map(|i| float32_to_fp16(0.01 * (i as f32 + 1.0)))
            .collect();

        let payload = pack_q8_packed(rows, cols, &codes, &scales).expect("pack q8");
        let expected_size =
            crate::quant_payload::quant_payload_size(&[rows as u64, cols as u64], DType::Q8)
                .unwrap();
        assert_eq!(payload.len() as u64, expected_size);

        let scale_bytes = rows * blocks_per_row * 2;
        let data_off = align64(scale_bytes as u64).unwrap() as usize;
        for (i, &s) in scales.iter().enumerate() {
            assert_eq!(u16::from_le_bytes([payload[i * 2], payload[i * 2 + 1]]), s);
        }
        let stride = blocks_per_row * 32;
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    payload[data_off + r * stride + c] as i8,
                    codes[r * cols + c]
                );
            }
            for c in cols..stride {
                assert_eq!(payload[data_off + r * stride + c], 0);
            }
        }
        assert!(pack_q8_packed(0, cols, &[], &[]).is_err());
        assert!(pack_q8_packed(rows, cols, &codes[..1], &scales).is_err());
    }

    #[test]
    fn weighted_k_encode_matches_unweighted_on_none_and_protects_hot_columns() {
        let mut src = vec![0.01f32; 32];
        src[0] = 0.025;
        src[1] = 0.60;
        let mut imp = vec![1.0f32; 32];
        imp[0] = 300.0;
        imp[1] = 0.01;

        let plain = encode_k_tensor(&src, 1, 32, 4).unwrap();
        assert_eq!(
            plain,
            encode_k_tensor_weighted(&src, 1, 32, 4, None).unwrap()
        );
        let weighted = encode_k_tensor_weighted(&src, 1, 32, 4, Some(&imp)).unwrap();
        let sub_off = align64(2).unwrap() as usize;
        let data_off = align64((sub_off + 1) as u64).unwrap() as usize;
        let decode = |payload: &[u8]| -> Vec<f32> {
            let sup = fp16_to_f32(u16::from_le_bytes([payload[0], payload[1]]));
            let sub = payload[sub_off];
            let s = sup * f32::from(sub) / 32.0;
            let codes = unpack_codes(&payload[data_off..], 4);
            codes.iter().map(|&c| f32::from(c) * s).collect()
        };
        let (dec_plain, dec_w) = (decode(&plain), decode(&weighted));
        let act_err = |dec: &[f32]| -> f64 {
            src.iter()
                .zip(dec)
                .zip(&imp)
                .map(|((&x, &y), &w)| f64::from(w) * f64::from(x - y).powi(2))
                .sum()
        };
        assert!(
            act_err(&dec_w) < act_err(&dec_plain),
            "weighted k4 act_err {} not below unweighted {}",
            act_err(&dec_w),
            act_err(&dec_plain)
        );
    }
}
