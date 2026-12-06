//! lq2 E8-lattice vector quantization payload codec (MCF v1.4).
//!
//! Weights are coded eight at a time as points of the E8 lattice's
//! half-integer coset, scaled. A point is a magnitude pattern from
//! [`E8_GRID`] (every all-odd vector in {1, 3, 5}^8 whose squared norm is at
//! most 40) with signs, where a pattern's signed coordinates must sum to a
//! multiple of 4. Flipping one sign moves that sum by 2 mod 4, so seven sign
//! bits fix the eighth. Coding eight weights jointly on a lattice packs the
//! reconstruction points more densely than a scalar grid of the same rate,
//! which is where a 2-bit code loses most.
//!
//! A 32-weight block is one little-endian u64: bits 0..4 a sub-scale `u`,
//! then four 15-bit vector codes at bit `4 + 15 v`, each an 8-bit grid index
//! followed by 7 sign bits (bit `k` set means coordinate `k` is negative). A
//! bf16 scale per 256 columns completes it:
//! `w = S_super * (u + 1) / 16 * sign * pattern`, 2.0625 bits per weight.
//!
//! Layout: super scales, `rows * ceil(cols / 256)` bf16 values, then at the
//! next 64-byte boundary `rows * ceil(cols / 32)` blocks of 8 bytes. Indices
//! from 227 to 255 are reserved: writers never emit them and readers decode
//! them as zero, so decoding is total.

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{bf16_from_f32, bf16_to_f32};
use crate::le;
use crate::parallel;
use crate::quant_encode::check_encode_shape;
use crate::quant_payload::{
    QUANT_BLOCK_SIZE, QUANT_SUPER_SIZE, align64, checked_add, checked_mul, to_usize,
};
use rayon::prelude::*;

/// The lq2 dtype.
pub const LQ2: DType = DType(0x00B0);

/// Number of magnitude patterns in [`E8_GRID`].
pub const E8_GRID_LEN: usize = 227;

/// Bytes per 32-weight block.
pub const LQ_BLOCK_BYTES: usize = 8;

/// Every all-odd magnitude pattern in {1, 3, 5}^8 with squared norm at most
/// 40, ordered by squared norm and then lexicographically (coordinate 0 most
/// significant, smaller values first). The five shells hold 1, 8, 28, 64 and
/// 126 patterns; the set is closed under permutation, so no tie-break
/// enters the format.
pub const E8_GRID: [[u8; 8]; E8_GRID_LEN] = build_grid();

const fn build_grid() -> [[u8; 8]; E8_GRID_LEN] {
    const VALUES: [u8; 3] = [1, 3, 5];
    let mut grid = [[0u8; 8]; E8_GRID_LEN];
    let mut len = 0;
    let mut norm = 8;
    while norm <= 40 {
        let mut code = 0;
        while code < 6561 {
            let mut pattern = [0u8; 8];
            let mut rest = code;
            let mut sum = 0;
            let mut k = 8;
            while k > 0 {
                k -= 1;
                let v = VALUES[rest % 3];
                pattern[k] = v;
                sum += (v as usize) * (v as usize);
                rest /= 3;
            }
            if sum == norm {
                grid[len] = pattern;
                len += 1;
            }
            code += 1;
        }
        norm += 8;
    }
    assert!(len == E8_GRID_LEN);
    grid
}

/// Whether `dtype` is lq2.
pub fn is_lq_dtype(dtype: DType) -> bool {
    dtype == LQ2
}

/// Region offsets of an lq2 payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LQPayloadLayout {
    pub supers_per_row: u64,
    pub blocks_per_row: u64,
    pub scale_off: u64,
    pub scale_bytes: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub total_bytes: u64,
}

/// Computes the region layout for a rank-2 or rank-3 lq2 tensor.
pub fn lq_payload_layout_for(shape: &[u64], dtype: DType) -> Result<LQPayloadLayout> {
    if !is_lq_dtype(dtype) {
        return Err(McfError::InvalidInput("mcf: dtype is not lq2"));
    }
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }
    let too_large = || McfError::InvalidInput("mcf: quant tensor too large");
    let supers_per_row = cols.div_ceil(QUANT_SUPER_SIZE);
    let blocks_per_row = cols.div_ceil(QUANT_BLOCK_SIZE);
    let scale_bytes = checked_mul(rows, supers_per_row)
        .and_then(|n| checked_mul(n, 2))
        .ok_or_else(too_large)?;
    let data_bytes = checked_mul(rows, blocks_per_row)
        .and_then(|n| checked_mul(n, LQ_BLOCK_BYTES as u64))
        .ok_or_else(too_large)?;
    let data_off = align64(scale_bytes).ok_or_else(too_large)?;
    let total_bytes = checked_add(data_off, data_bytes).ok_or_else(too_large)?;
    Ok(LQPayloadLayout {
        supers_per_row,
        blocks_per_row,
        scale_off: 0,
        scale_bytes,
        data_off,
        data_bytes,
        total_bytes,
    })
}

/// The sub-scale multiplier of block code `u`: `2^(-u / 2)`.
pub fn lq_sub_scale(u: u8) -> f32 {
    (-f32::from(u & 0x0F) * 0.5).exp2()
}

/// Decodes one block into its 32 signed odd integers and returns its 4-bit
/// sub-scale code. A reserved index decodes to eight zeros.
pub fn decode_lq_block(dst: &mut [i8; 32], block: &[u8]) -> u8 {
    let mut bytes = [0u8; 8];
    for (slot, &b) in bytes.iter_mut().zip(block) {
        *slot = b;
    }
    let bits = u64::from_le_bytes(bytes);
    for (v, out) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let code = (bits >> (4 + 15 * v)) & 0x7FFF;
        let index = (code & 0xFF) as usize;
        let Some(pattern) = E8_GRID.get(index) else {
            out.fill(0);
            continue;
        };
        let signs = (code >> 8) as u8;
        let mut sum = 0i32;
        for k in 0..7 {
            let m = pattern[k] as i8;
            let value = if signs >> k & 1 == 1 { -m } else { m };
            out[k] = value;
            sum += i32::from(value);
        }
        // The eighth sign makes the signed sum a multiple of 4.
        let m = pattern[7] as i8;
        out[7] = if (sum + i32::from(m)).rem_euclid(4) == 0 {
            m
        } else {
            -m
        };
    }
    (bits & 0x0F) as u8
}

/// Decodes one row of an lq2 payload.
pub fn decode_lq_row(
    payload: &[u8],
    layout: &LQPayloadLayout,
    row: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes {
        return Err(McfError::Corrupt(
            "mcf: lq2 payload does not match its layout",
        ));
    }
    let rows = (layout.scale_bytes / 2)
        .checked_div(layout.supers_per_row)
        .ok_or(McfError::Corrupt("mcf: lq2 layout has no super-blocks"))?;
    if row as u64 >= rows {
        return Err(McfError::Corrupt("mcf: lq2 row out of range"));
    }
    if dst.len() < cols || cols as u64 > layout.blocks_per_row * 32 {
        return Err(McfError::InvalidInput("mcf: lq2 row width mismatch"));
    }
    let blocks = to_usize(layout.blocks_per_row)?;
    let supers = to_usize(layout.supers_per_row)?;
    let start = to_usize(layout.data_off)? + row * blocks * LQ_BLOCK_BYTES;
    let data = payload
        .get(start..start + blocks * LQ_BLOCK_BYTES)
        .ok_or(McfError::Corrupt("mcf: lq2 payload truncated"))?;
    let mut values = [0i8; 32];
    for (b, block) in data.as_chunks::<LQ_BLOCK_BYTES>().0.iter().enumerate() {
        let u = decode_lq_block(&mut values, block);
        let super_bits = le::u16_at(payload, (row * supers + b / 8) * 2)
            .ok_or(McfError::Corrupt("mcf: lq2 scale out of bounds"))?;
        let scale = bf16_to_f32(super_bits) * lq_sub_scale(u);
        for (i, &v) in values.iter().enumerate() {
            let col = b * 32 + i;
            if col < cols {
                dst[col] = scale * f32::from(v);
            }
        }
    }
    Ok(())
}

/// The sum of each pattern's coordinates mod 4, for the parity test.
const GRID_SUM_MOD4: [u8; E8_GRID_LEN] = {
    let mut out = [0u8; E8_GRID_LEN];
    let mut i = 0;
    while i < E8_GRID_LEN {
        let mut sum = 0usize;
        let mut k = 0;
        while k < 8 {
            sum += E8_GRID[i][k] as usize;
            k += 1;
        }
        out[i] = (sum % 4) as u8;
        i += 1;
    }
    out
};

/// Scale-free statistics of one 8-vector against every pattern, so the
/// error at any scale `d` is a few multiply-adds per pattern.
struct VectorFit {
    /// Weighted `sum(x^2)`.
    a: f64,
    /// Per pattern: weighted `sum(|x| m)`, weighted `sum(m^2)`, and the
    /// cheapest single flip `min(w |x| m)` with its coordinate.
    b: [f64; E8_GRID_LEN],
    c: [f64; E8_GRID_LEN],
    flip: [(f64, u8); E8_GRID_LEN],
    /// Coordinates whose natural sign is negative.
    negative: u8,
    neg_count: u8,
}

impl VectorFit {
    fn new(x: &[f32; 8], w: &[f64; 8]) -> Self {
        let mut fit = VectorFit {
            a: 0.0,
            b: [0.0; E8_GRID_LEN],
            c: [0.0; E8_GRID_LEN],
            flip: [(0.0, 0); E8_GRID_LEN],
            negative: 0,
            neg_count: 0,
        };
        let mut ax = [0f64; 8];
        for k in 0..8 {
            ax[k] = f64::from(x[k].abs());
            fit.a += w[k] * ax[k] * ax[k];
            if x[k] < 0.0 {
                fit.negative |= 1 << k;
                fit.neg_count += 1;
            }
        }
        for (i, pattern) in E8_GRID.iter().enumerate() {
            let (mut b, mut c) = (0f64, 0f64);
            let mut flip = (f64::INFINITY, 0u8);
            for k in 0..8 {
                let m = f64::from(pattern[k]);
                b += w[k] * ax[k] * m;
                c += w[k] * m * m;
                let cost = w[k] * ax[k] * m;
                if cost < flip.0 {
                    flip = (cost, k as u8);
                }
            }
            fit.b[i] = b;
            fit.c[i] = c;
            fit.flip[i] = flip;
        }
        fit
    }

    /// Whether the natural signs already put pattern `i` on the lattice.
    fn parity_ok(&self, i: usize) -> bool {
        (u32::from(GRID_SUM_MOD4[i]) + 4 - 2 * u32::from(self.neg_count % 2)) % 4 == 0
    }

    /// Best pattern at scale `d`: its index and the weighted squared error.
    fn best(&self, d: f64) -> (usize, f64) {
        let mut best = (0usize, f64::INFINITY);
        for i in 0..E8_GRID_LEN {
            let mut error = self.a - 2.0 * d * self.b[i] + d * d * self.c[i];
            if !self.parity_ok(i) {
                error += 4.0 * d * self.flip[i].0;
            }
            if error < best.1 {
                best = (i, error);
            }
        }
        best
    }

    /// The 15-bit code for pattern `i`: natural signs, with the cheapest
    /// coordinate flipped when parity needs it.
    fn code(&self, i: usize) -> u64 {
        let mut negative = self.negative;
        if !self.parity_ok(i) {
            negative ^= 1 << self.flip[i].1;
        }
        i as u64 | (u64::from(negative & 0x7F) << 8)
    }
}

/// Weights for the error: `x^2` plus the block's mean square. Pure `x^2`
/// would make a zero weight free to land anywhere, and the lattice has no
/// zero coordinate to fall back on.
fn block_weights(x: &[f32], importance: Option<&[f32]>) -> [f64; 32] {
    let mean = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64;
    let mut w = [0f64; 32];
    for (i, (slot, &v)) in w.iter_mut().zip(x).enumerate() {
        let imp = importance
            .and_then(|m| m.get(i))
            .map_or(1.0, |&m| f64::from(m));
        *slot = imp * (f64::from(v) * f64::from(v) + mean.max(f64::MIN_POSITIVE));
    }
    w
}

/// Per-vector fits of one 32-weight block, padding with zeros past its end.
fn block_fits(x: &[f32], importance: Option<&[f32]>) -> Vec<VectorFit> {
    let w = block_weights(x, importance);
    (0..4)
        .map(|v| {
            let mut xv = [0f32; 8];
            let mut wv = [0f64; 8];
            for k in 0..8 {
                let i = v * 8 + k;
                xv[k] = x.get(i).copied().unwrap_or(0.0);
                wv[k] = w.get(i).copied().filter(|_| i < x.len()).unwrap_or(0.0);
            }
            VectorFit::new(&xv, &wv)
        })
        .collect()
}

/// The block's error at scale `d` and the four codes achieving it.
fn block_at(fits: &[VectorFit], d: f64) -> (f64, u64) {
    let (mut error, mut codes) = (0f64, 0u64);
    for (v, fit) in fits.iter().enumerate() {
        let (i, e) = fit.best(d);
        error += e;
        codes |= fit.code(i) << (4 + 15 * v);
    }
    (error, codes)
}

/// Searches a block's continuous scale: the largest |x| placed on
/// magnitudes between 2.5 and 6.25.
fn best_block_scale(x: &[f32], fits: &[VectorFit]) -> f64 {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if amax == 0.0 {
        return 0.0;
    }
    let mut best = (0f64, f64::INFINITY);
    for step in 0..16 {
        let d = f64::from(amax) / (2.5 + 0.25 * step as f64);
        let (error, _) = block_at(fits, d);
        if error < best.1 {
            best = (d, error);
        }
    }
    best.0
}

/// Encodes one super-block (up to eight blocks) of a row: each block's best
/// scale sets the super scale at their maximum, then every block takes the
/// best of its three nearest sub-scale codes at the bf16 super scale.
fn encode_super(x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) -> u16 {
    let blocks: Vec<&[f32]> = x.chunks(32).collect();
    let fits: Vec<Vec<VectorFit>> = blocks
        .iter()
        .enumerate()
        .map(|(b, block)| block_fits(block, importance.and_then(|m| m.get(b * 32..))))
        .collect();
    let scales: Vec<f64> = blocks
        .iter()
        .zip(&fits)
        .map(|(b, f)| best_block_scale(b, f))
        .collect();
    let top = scales.iter().copied().fold(0f64, f64::max);
    if top == 0.0 {
        // Every weight is zero: a zero scale decodes the block to zero.
        for chunk in out.as_chunks_mut::<LQ_BLOCK_BYTES>().0.iter_mut() {
            *chunk = 0u64.to_le_bytes();
        }
        return 0;
    }
    let h = bf16_from_f32(top as f32);
    let s = f64::from(bf16_to_f32(h));
    for ((fit, &d), chunk) in fits
        .iter()
        .zip(&scales)
        .zip(out.as_chunks_mut::<LQ_BLOCK_BYTES>().0.iter_mut())
    {
        let ideal = if d > 0.0 {
            (-2.0 * (d / s).log2()).round() as i32
        } else {
            15
        };
        let mut best = (f64::INFINITY, 0u64);
        for u in [ideal - 1, ideal, ideal + 1] {
            let u = u.clamp(0, 15) as u8;
            let (error, codes) = block_at(fit, s * f64::from(lq_sub_scale(u)));
            if error < best.0 {
                best = (error, codes | u64::from(u));
            }
        }
        *chunk = best.1.to_le_bytes();
    }
    h
}

/// Quantizes a row-major rank-2 tensor to an lq2 payload.
pub fn encode_lq_tensor(src: &[f32], rows: usize, cols: usize) -> Result<(DType, Vec<u8>)> {
    encode_lq_tensor_weighted(src, rows, cols, None)
}

/// [`encode_lq_tensor`] with a per-column importance, typically the mean
/// square of each input channel over calibration activations. A weight's
/// error then counts in proportion to the activation it multiplies, which
/// is what the layer's output error measures.
pub fn encode_lq_tensor_weighted(
    src: &[f32],
    rows: usize,
    cols: usize,
    importance: Option<&[f32]>,
) -> Result<(DType, Vec<u8>)> {
    check_encode_shape(src, rows, cols)?;
    if importance.is_some_and(|m| m.len() != cols) {
        return Err(McfError::InvalidInput(
            "mcf: lq2 importance length is not cols",
        ));
    }
    let layout = lq_payload_layout_for(&[rows as u64, cols as u64], LQ2)?;
    let mut payload = vec![0u8; to_usize(layout.total_bytes)?];
    let scale_len = to_usize(layout.scale_bytes)?;
    let data_off = to_usize(layout.data_off)?;
    let (scales, data) = payload.split_at_mut(data_off);
    let scales = &mut scales[..scale_len];
    let supers = to_usize(layout.supers_per_row)?;
    let blocks = to_usize(layout.blocks_per_row)?;

    let chunk = parallel::chunk_len(rows);
    scales
        .par_chunks_mut(chunk * supers * 2)
        .zip(data.par_chunks_mut(chunk * blocks * LQ_BLOCK_BYTES))
        .enumerate()
        .try_for_each(|(chunk_index, (scale_slice, data_slice))| -> Result<()> {
            for local_row in 0..scale_slice.len() / (supers * 2) {
                let row = chunk_index * chunk + local_row;
                let row_src = &src[row * cols..(row + 1) * cols];
                let row_data = &mut data_slice[local_row * blocks * LQ_BLOCK_BYTES
                    ..(local_row + 1) * blocks * LQ_BLOCK_BYTES];
                for s in 0..supers {
                    let c0 = s * 256;
                    let c1 = (c0 + 256).min(cols);
                    let b0 = s * 8;
                    let b1 = c1.div_ceil(32);
                    let h = encode_super(
                        &row_src[c0..c1],
                        importance.map(|m| &m[c0..c1]),
                        &mut row_data[b0 * LQ_BLOCK_BYTES..b1 * LQ_BLOCK_BYTES],
                    );
                    le::set_u16(scale_slice, (local_row * supers + s) * 2, h)
                        .ok_or(McfError::InvalidInput("mcf: lq2 payload too large"))?;
                }
            }
            Ok(())
        })?;
    Ok((LQ2, payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, cols: usize) -> Vec<f32> {
        // Roughly Gaussian (sum of four uniforms) with sparse outliers.
        (0..rows * cols)
            .map(|i| {
                let mut acc = 0f32;
                for j in 0..4u64 {
                    let h = ((i as u64 * 4 + j).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32;
                    acc += h / 16_777_216.0 - 0.5;
                }
                if i % 211 == 0 { acc * 5.0 } else { acc }
            })
            .collect()
    }

    #[test]
    fn the_grid_is_the_e8_shells_up_to_norm_40() {
        let mut shells = [0usize; 6];
        for pattern in &E8_GRID {
            let norm: usize = pattern
                .iter()
                .map(|&m| usize::from(m) * usize::from(m))
                .sum();
            assert!(pattern.iter().all(|m| [1, 3, 5].contains(m)));
            shells[norm / 8 - 1] += 1;
        }
        assert_eq!(shells, [1, 8, 28, 64, 126, 0]);
        assert_eq!(E8_GRID[0], [1; 8]);
        assert_eq!(E8_GRID[1], [1, 1, 1, 1, 1, 1, 1, 3]);
        let mut sorted = E8_GRID.to_vec();
        sorted.dedup();
        assert_eq!(sorted.len(), E8_GRID_LEN);
    }

    #[test]
    fn every_decoded_vector_is_an_e8_point() {
        // Every index with every sign pattern decodes to odd coordinates
        // summing to a multiple of 4, i.e. twice a point of the E8 coset.
        let mut block = [0i8; 32];
        for index in 0..E8_GRID_LEN as u64 {
            for signs in 0..128u64 {
                let code = index | signs << 8;
                let bits = code << 4 | code << 19 | 5;
                let u = decode_lq_block(&mut block, &bits.to_le_bytes());
                assert_eq!(u, 5);
                for v in block.as_chunks::<8>().0.iter().take(2) {
                    let sum: i32 = v.iter().map(|&c| i32::from(c)).sum();
                    assert_eq!(sum.rem_euclid(4), 0);
                    assert!(v.iter().all(|c| c % 2 != 0));
                    let mags: Vec<u8> = v.iter().map(|c| c.unsigned_abs()).collect();
                    assert_eq!(mags, E8_GRID[index as usize]);
                }
            }
        }
        // A reserved index decodes to zero rather than reading past the grid.
        let bits = (250u64 << 4).to_le_bytes();
        decode_lq_block(&mut block, &bits);
        assert!(block[..8].iter().all(|&c| c == 0));
    }

    #[test]
    fn layout_is_two_and_a_sixteenth_bits_per_weight() {
        let layout = lq_payload_layout_for(&[64, 1024], LQ2).unwrap();
        let bits = (layout.scale_bytes + layout.data_bytes) as f64 * 8.0 / (64.0 * 1024.0);
        assert_eq!(bits, 2.0625);
        assert_eq!(layout.data_off % 64, 0);
        assert!(lq_payload_layout_for(&[4, 32], DType::K4).is_err());
    }

    #[test]
    fn lattice_points_round_trip_exactly() {
        // A row built from decodable lattice points at a bf16-exact scale.
        let mut src = vec![0f32; 256];
        let scale = 0.0625f32;
        let mut block = [0i8; 32];
        for b in 0..8u64 {
            let mut bits = 15u64;
            for v in 0..4u64 {
                let code = (b * 29 + v * 53) % E8_GRID_LEN as u64 | ((b * 7 + v) % 128) << 8;
                bits |= code << (4 + 15 * v);
            }
            decode_lq_block(&mut block, &bits.to_le_bytes());
            for (i, &c) in block.iter().enumerate() {
                src[b as usize * 32 + i] = scale * f32::from(c);
            }
        }
        let (_, payload) = encode_lq_tensor(&src, 1, 256).unwrap();
        let layout = lq_payload_layout_for(&[1, 256], LQ2).unwrap();
        let mut out = vec![0f32; 256];
        decode_lq_row(&payload, &layout, 0, 256, &mut out).unwrap();
        let err: f32 = src.iter().zip(&out).map(|(a, b)| (a - b).abs()).sum();
        assert!(err < 1e-6, "lattice input decoded with error {err}");
    }

    #[test]
    fn beats_the_scalar_two_bit_grids_per_byte() {
        // lq2 is 2.0625 bits per weight against gq2-128's 2.125 and k2's
        // 2.3125; it must still reconstruct with less squared error.
        let (rows, cols) = (16, 1024);
        let src = sample(rows, cols);
        let mse = |out: &[f32]| -> f64 {
            src.iter()
                .zip(out)
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / src.len() as f64
        };
        let (_, payload) = encode_lq_tensor(&src, rows, cols).unwrap();
        let layout = lq_payload_layout_for(&[rows as u64, cols as u64], LQ2).unwrap();
        let mut lq = vec![0f32; rows * cols];
        for r in 0..rows {
            decode_lq_row(
                &payload,
                &layout,
                r,
                cols,
                &mut lq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let (gdtype, gpayload) = crate::gq::encode_gq_tensor(&src, rows, cols, 2, 128).unwrap();
        let glayout =
            crate::gq::gq_payload_layout_for(&[rows as u64, cols as u64], gdtype).unwrap();
        let mut gq = vec![0f32; rows * cols];
        for r in 0..rows {
            crate::gq::decode_gq_row(
                &gpayload,
                &glayout,
                r,
                cols,
                &mut gq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        assert!(payload.len() < gpayload.len());
        let (e_lq, e_gq) = (mse(&lq), mse(&gq));
        assert!(e_lq < e_gq, "lq2 {e_lq:e} not below gq2-128 {e_gq:e}");
    }

    #[test]
    fn zero_rows_ragged_tails_and_corruption() {
        let (rows, cols) = (3, 300);
        let mut src = sample(rows, cols);
        src[..cols].fill(0.0);
        let (_, payload) = encode_lq_tensor(&src, rows, cols).unwrap();
        let layout = lq_payload_layout_for(&[rows as u64, cols as u64], LQ2).unwrap();
        let mut out = vec![f32::NAN; cols];
        decode_lq_row(&payload, &layout, 0, cols, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
        decode_lq_row(&payload, &layout, 2, cols, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(decode_lq_row(&payload, &layout, 3, cols, &mut out).is_err());
        assert!(decode_lq_row(&payload[1..], &layout, 0, cols, &mut out).is_err());
    }
}
