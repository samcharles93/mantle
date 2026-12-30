//! `tc2` / `tc3` cyclic shift-register trellis quantization codec (MCF v1.5).
//!
//! Each 64-weight block of a row is transformed by the exact orthogonal
//! block-64 Fast Walsh-Hadamard Transform (`H_64 = H_2^{\otimes 6} / 8`),
//! suppressing outliers into near-Gaussian coordinates, then encoded as a
//! self-contained cyclic 10-bit shift-register trellis (`V = 2` weights per
//! step, 32 steps per 64-weight block):
//!
//! - `tc2-64` (`0xB0`), `tc2-128` (`0xB1`): 2.00 bpw trellis stream (16 bytes
//!   per 64-weight block, 4 input bits/step, 64 states) + bf16 scale per group.
//! - `tc3-64` (`0xB2`), `tc3-128` (`0xB3`): 3.00 bpw trellis stream (24 bytes
//!   per 64-weight block, 6 input bits/step, 16 states) + bf16 scale per group.
//!
//! Because the 10-bit state wraps cyclically inside each 64-weight block,
//! decoding any block is $O(1)$ parallel and random-access with zero
//! cross-block dependencies, looking up `i8` pairs from the fixed 2 KiB
//! [`TC_LUT_I8`] table.

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::fp::{bf16_from_f32, bf16_to_f32};
use crate::gptq::HessianFactor;
use crate::le;
use crate::quant_encode::check_encode_shape;
use crate::quant_payload::{
    QUANT_BLOCK_SIZE, SliceCalibration, align64, checked_add, checked_mul, encode_stacked_chunks,
    encode_stacked_chunks_from_slices, to_usize,
};
use rayon::prelude::*;

const TC_BASE: u16 = 0x00B0;

/// Elements per self-contained FWHT + cyclic trellis block.
pub const TC_BLOCK_SIZE: usize = 64;

/// Number of 10-bit trellis LUT entries (2 KiB of `i8` pairs).
pub const TC_LUT_SIZE: usize = 1024;

/// Bytes per 64-weight trellis block for `bits` in `{2, 3}`.
pub const fn tc_block_bytes(bits: u32) -> usize {
    (TC_BLOCK_SIZE * bits as usize) / 8
}

/// 32 symmetric standard-normal quantiles scaled so the extremal level maps to
/// `±127` (`std ≈ 58.96` in `i8` units).
const G32: [i8; 32] = [
    -127, -99, -84, -73, -64, -56, -49, -43, -37, -31, -26, -21, -16, -12, -7, -2, 2, 7, 12, 16,
    21, 26, 31, 37, 43, 49, 56, 64, 73, 84, 99, 127,
];

/// Bijective 10-bit permutation spreading adjacent trellis transitions evenly
/// across the 32x32 2-D Gaussian grid.
const fn perm10(idx: u32) -> u32 {
    let mut x = idx & 0x3FF;
    x ^= x >> 5;
    x = x.wrapping_mul(0x2D5) & 0x3FF;
    x ^= x >> 4;
    x = x.wrapping_mul(0x1B3) & 0x3FF;
    x ^= x >> 5;
    x
}

const fn build_tc_lut() -> [[i8; 2]; TC_LUT_SIZE] {
    let mut lut = [[0i8; 2]; TC_LUT_SIZE];
    let mut i = 0u32;
    while i < TC_LUT_SIZE as u32 {
        let p = perm10(i);
        lut[i as usize] = [G32[(p & 31) as usize], G32[((p >> 5) & 31) as usize]];
        i += 1;
    }
    lut
}

/// Fixed 2 KiB deterministic `i8` pair lookup table indexed by the 10-bit
/// cyclic trellis window.
pub const TC_LUT_I8: [[i8; 2]; TC_LUT_SIZE] = build_tc_lut();

const fn build_tc_lut_f32(lane: usize) -> [f32; TC_LUT_SIZE] {
    let mut out = [0.0f32; TC_LUT_SIZE];
    let mut i = 0usize;
    while i < TC_LUT_SIZE {
        out[i] = TC_LUT_I8[i][lane] as f32;
        i += 1;
    }
    out
}

/// Structure-of-arrays `f32` copy of [`TC_LUT_I8`] (8 KiB total, L1-resident)
/// for contiguous SIMD Viterbi coding without per-transition `i8 -> f32` casts.
const TC_LUT_F32_0: [f32; TC_LUT_SIZE] = build_tc_lut_f32(0);
const TC_LUT_F32_1: [f32; TC_LUT_SIZE] = build_tc_lut_f32(1);

/// Exact RMS of [`G32`] (used for scale initialisation).
const LUT_RMS: f32 = 57.95;

/// `tc*` dtype for `(bits, group)` with `bits in {2, 3}` and `group in {64, 128}`.
pub fn tc_dtype(bits: u32, group: u32) -> Result<DType> {
    let off = match (bits, group) {
        (2, 64) => 0,
        (2, 128) => 1,
        (3, 64) => 2,
        (3, 128) => 3,
        _ => {
            return Err(McfError::InvalidInput(
                "mcf: tc* requires bits in {2, 3} and group in {64, 128}",
            ));
        }
    };
    Ok(DType(TC_BASE + off))
}

/// `(bits, group)` of a `tc*` dtype.
pub fn tc_params(dtype: DType) -> Option<(u32, u32)> {
    match dtype.0.checked_sub(TC_BASE)? {
        0 => Some((2, 64)),
        1 => Some((2, 128)),
        2 => Some((3, 64)),
        3 => Some((3, 128)),
        _ => None,
    }
}

/// Whether `dtype` is in the `tc*` family.
pub fn is_tc_dtype(dtype: DType) -> bool {
    tc_params(dtype).is_some()
}

/// Method name, e.g. `tc2-64` or `tc3-128`. `None` for other dtypes.
pub fn tc_name(dtype: DType) -> Option<String> {
    tc_params(dtype).map(|(bits, group)| format!("tc{bits}-{group}"))
}

/// Region offsets of a `tc*` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TCPayloadLayout {
    pub bits: u32,
    pub group: u32,
    pub groups_per_row: u64,
    /// 32-element blocks per row, for the runtime's block cache.
    pub blocks_per_row: u64,
    /// 64-element FWHT + trellis blocks per row.
    pub blocks64_per_row: u64,
    /// Bytes per 64-element trellis block (16 for `tc2`, 24 for `tc3`).
    pub block64_bytes: u64,
    pub scale_off: u64,
    pub scale_bytes: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub total_bytes: u64,
}

/// Computes the region layout for a rank-2 or rank-3 `tc*` tensor.
pub fn tc_payload_layout_for(shape: &[u64], dtype: DType) -> Result<TCPayloadLayout> {
    let (bits, group) =
        tc_params(dtype).ok_or(McfError::InvalidInput("mcf: dtype is not a tc* dtype"))?;
    let (rows, cols) = crate::quant_payload::quant_rows_cols(shape)?;
    if rows == 0 || cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid quant tensor shape"));
    }
    let too_large = || McfError::InvalidInput("mcf: quant tensor too large");
    let groups_per_row = cols.div_ceil(u64::from(group));
    let blocks_per_row = cols.div_ceil(QUANT_BLOCK_SIZE);
    let blocks64_per_row = cols.div_ceil(TC_BLOCK_SIZE as u64);
    let block64_bytes = tc_block_bytes(bits) as u64;
    let scale_bytes = checked_mul(rows, groups_per_row)
        .and_then(|n| checked_mul(n, 2))
        .ok_or_else(too_large)?;
    let data_bytes = checked_mul(rows, blocks64_per_row)
        .and_then(|n| checked_mul(n, block64_bytes))
        .ok_or_else(too_large)?;
    let data_off = align64(scale_bytes).ok_or_else(too_large)?;
    let total_bytes = checked_add(data_off, data_bytes).ok_or_else(too_large)?;
    Ok(TCPayloadLayout {
        bits,
        group,
        groups_per_row,
        blocks_per_row,
        blocks64_per_row,
        block64_bytes,
        scale_off: 0,
        scale_bytes,
        data_off,
        data_bytes,
        total_bytes,
    })
}

/// Deterministic balanced 64-bit Rademacher sign pattern (32 `+1`, 32 `-1`)
/// applied before `H_64` so even constant / non-zero-mean rows spread evenly
/// across all 64 transform coordinates instead of spiking into coordinate 0.
///
/// Bit `i` == 1 negates lane `i`. Forward transform: `H_64(D * x)`;
/// inverse transform: `D * H_64(y)`. Because `D^2 = I` and `H_64^2 = I`,
/// `(H_64 D w) . (H_64 D x) == w . x` identically.
pub const TC_RHT_SIGNS: u64 = 0x96A5_C35A_693C_A569;

/// Exact orthogonal block-64 Fast Walsh-Hadamard Transform (`H_64 = H_2^{\otimes 6} / 8`).
///
/// Self-inverse (`fwht64_in_place` twice returns the original vector up to
/// floating-point rounding) and preserves inner products.
pub fn fwht64_in_place(x: &mut [f32; TC_BLOCK_SIZE]) {
    let mut len = 1usize;
    while len < TC_BLOCK_SIZE {
        let step = len * 2;
        let mut i = 0usize;
        while i < TC_BLOCK_SIZE {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    const INV_SQRT64: f32 = 0.125;
    for v in x.iter_mut() {
        *v *= INV_SQRT64;
    }
}

/// Applies the deterministic Rademacher sign flip `D` (`TC_RHT_SIGNS`) in place.
#[inline]
pub fn apply_rht64_signs(x: &mut [f32; TC_BLOCK_SIZE]) {
    for (i, v) in x.iter_mut().enumerate() {
        if ((TC_RHT_SIGNS >> i) & 1) != 0 {
            *v = -*v;
        }
    }
}

/// Forward block-64 Randomized Hadamard Transform: `H_64(D * x)`.
/// Used on both weight rows at encode time and activation rows at runtime.
#[inline]
pub fn rht64_forward_in_place(x: &mut [f32; TC_BLOCK_SIZE]) {
    apply_rht64_signs(x);
    fwht64_in_place(x);
}

/// Inverse block-64 Randomized Hadamard Transform: `D * H_64(y)`.
/// Used when decoding stored `tc*` weights back to spatial coordinates.
#[inline]
pub fn rht64_inverse_in_place(x: &mut [f32; TC_BLOCK_SIZE]) {
    fwht64_in_place(x);
    apply_rht64_signs(x);
}

/// Applies [`rht64_forward_in_place`] to every full 64-element chunk of `x`.
/// Any trailing partial chunk (when `x.len() % 64 != 0`) stays in spatial
/// coordinates so the transform is strictly orthogonal on `R^{x.len()}`.
pub fn rht64_forward_slice_in_place(x: &mut [f32]) {
    for chunk in x.as_chunks_mut::<TC_BLOCK_SIZE>().0 {
        rht64_forward_in_place(chunk);
    }
}

/// In-place tiled transpose of a row-major `n x n` matrix.
fn transpose_square_in_place(m: &mut [f32], n: usize) {
    const TILE: usize = 64;
    let mut i0 = 0usize;
    while i0 < n {
        let i1 = (i0 + TILE).min(n);
        for i in i0..i1 {
            for j in (i + 1)..i1 {
                m.swap(i * n + j, j * n + i);
            }
        }
        let mut j0 = i1;
        while j0 < n {
            let j1 = (j0 + TILE).min(n);
            for i in i0..i1 {
                for j in j0..j1 {
                    m.swap(i * n + j, j * n + i);
                }
            }
            j0 = j1;
        }
        i0 = i1;
    }
}

/// Transforms a `cols x cols` symmetric Hessian `H` in place into the block-64
/// RHT basis: `H' = diag(H_64 D) * H * diag(D H_64)`. Requires `cols % 64 == 0`.
pub fn transform_hessian_fwht64_in_place(h: &mut [f32], cols: usize) -> Result<()> {
    if cols == 0 || !cols.is_multiple_of(TC_BLOCK_SIZE) || h.len() != cols.saturating_mul(cols) {
        return Err(McfError::InvalidInput(
            "mcf: tc Hessian transform requires cols x cols with cols % 64 == 0",
        ));
    }
    h.par_chunks_mut(cols)
        .for_each(rht64_forward_slice_in_place);
    transpose_square_in_place(h, cols);
    h.par_chunks_mut(cols)
        .for_each(rht64_forward_slice_in_place);
    transpose_square_in_place(h, cols);
    Ok(())
}

/// Transforms a `cols x cols` symmetric Hessian `H` into the block-64 RHT
/// basis: `H' = diag(H_64 D) * H * diag(D H_64)`. Requires `cols % 64 == 0`.
pub fn transform_hessian_fwht64(h: &[f32], cols: usize) -> Result<Vec<f32>> {
    if cols == 0 || !cols.is_multiple_of(TC_BLOCK_SIZE) || h.len() != cols.saturating_mul(cols) {
        return Err(McfError::InvalidInput(
            "mcf: tc Hessian transform requires cols x cols with cols % 64 == 0",
        ));
    }
    let mut out = h.to_vec();
    transform_hessian_fwht64_in_place(&mut out, cols)?;
    Ok(out)
}

/// Decodes one 16-byte (`tc2`) or 24-byte (`tc3`) trellis block into its 64
/// `i8` codes in the FWHT-64 basis (before multiplying by the group scale or
/// applying the inverse FWHT).
pub fn decode_tc_block_codes(dst: &mut [i8; TC_BLOCK_SIZE], src: &[u8], bits: u32) {
    match bits {
        2 => {
            let mut raw = [0u8; 16];
            let n = src.len().min(16);
            raw[..n].copy_from_slice(&src[..n]);
            let word = u128::from_le_bytes(raw);
            for t in 0..32 {
                let idx = (word.rotate_right((t * 4) as u32) & 0x3FF) as usize;
                let pair = TC_LUT_I8[idx];
                dst[2 * t] = pair[0];
                dst[2 * t + 1] = pair[1];
            }
        }
        3 => {
            let mut raw = [0u8; 24];
            let n = src.len().min(24);
            raw[..n].copy_from_slice(&src[..n]);
            let w0 = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let w1 = u64::from_le_bytes(raw[8..16].try_into().unwrap());
            let w2 = u64::from_le_bytes(raw[16..24].try_into().unwrap());
            let ws = [w0, w1, w2];
            for base in (0..32).step_by(4) {
                for t in base..base + 4 {
                    let bp = t * 6;
                    let wi = bp / 64;
                    let off = bp % 64;
                    let idx = if off <= 54 {
                        ((ws[wi] >> off) & 0x3FF) as usize
                    } else {
                        (((ws[wi] >> off) | (ws[(wi + 1) % 3] << (64 - off))) & 0x3FF) as usize
                    };
                    let pair = TC_LUT_I8[idx];
                    dst[2 * t] = pair[0];
                    dst[2 * t + 1] = pair[1];
                }
            }
        }
        _ => dst.fill(0),
    }
}

/// Decodes one row of a `tc*` payload back into spatial-domain `f32` weights
/// (`w = H_64 * (group_scale * TC_LUT_I8[idx])`).
pub fn decode_tc_row(
    payload: &[u8],
    layout: &TCPayloadLayout,
    row: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<()> {
    if payload.len() as u64 != layout.total_bytes
        || !matches!(layout.bits, 2 | 3)
        || layout.group == 0
    {
        return Err(McfError::Corrupt(
            "mcf: tc payload does not match its layout",
        ));
    }
    let rows = (layout.scale_bytes / 2)
        .checked_div(layout.groups_per_row)
        .ok_or(McfError::Corrupt("mcf: tc layout has no groups"))?;
    if row as u64 >= rows {
        return Err(McfError::Corrupt("mcf: tc row out of range"));
    }
    if dst.len() < cols || cols as u64 > layout.blocks64_per_row * TC_BLOCK_SIZE as u64 {
        return Err(McfError::InvalidInput("mcf: tc row width mismatch"));
    }
    let blocks64 = to_usize(layout.blocks64_per_row)?;
    let block_bytes = to_usize(layout.block64_bytes)?;
    let groups = to_usize(layout.groups_per_row)?;
    let group = layout.group as usize;
    let data_off = to_usize(layout.data_off)?;

    let mut codes = [0i8; TC_BLOCK_SIZE];
    let mut block_f32 = [0.0f32; TC_BLOCK_SIZE];
    for b64 in 0..blocks64 {
        let start = data_off + (row * blocks64 + b64) * block_bytes;
        let src = payload
            .get(start..start + block_bytes)
            .ok_or(McfError::Corrupt("mcf: tc payload truncated"))?;
        decode_tc_block_codes(&mut codes, src, layout.bits);
        let g = (b64 * TC_BLOCK_SIZE) / group;
        let scale_bits = le::u16_at(payload, (row * groups + g) * 2)
            .ok_or(McfError::Corrupt("mcf: tc scale out of bounds"))?;
        let scale = bf16_to_f32(scale_bits);
        for (slot, &c) in block_f32.iter_mut().zip(&codes) {
            *slot = scale * f32::from(c);
        }
        let c0 = b64 * TC_BLOCK_SIZE;
        let take = (cols - c0).min(TC_BLOCK_SIZE);
        if take == TC_BLOCK_SIZE {
            rht64_inverse_in_place(&mut block_f32);
        }
        dst[c0..c0 + take].copy_from_slice(&block_f32[..take]);
    }
    Ok(())
}

/// Packs 32 step inputs `u[0..32]` (`4` bits each for `tc2`, `6` bits each for
/// `tc3`) into the cyclic trellis bitstream for one 64-weight block.
fn pack_tc_block(dst: &mut [u8], u: &[u8; 32], bits: u32) {
    match bits {
        2 => {
            // `u[t]` lives at bit offset `(t * 4 + 6) % 128` so `idx(t) = bits[t*4..t*4+10] mod 128`.
            let mut word = 0u128;
            for (t, &val) in u.iter().enumerate() {
                let bp = (t * 4 + 6) & 127;
                let v = u128::from(val & 0x0F);
                if bp <= 124 {
                    word |= v << bp;
                } else {
                    let lo = 128 - bp;
                    word |= v << bp;
                    word |= v >> lo;
                }
            }
            dst[..16].copy_from_slice(&word.to_le_bytes());
        }
        3 => {
            // `u[t]` lives at bit offset `(t * 6 + 4) % 192` so `idx(t) = bits[t*6..t*6+10] mod 192`.
            let mut ws = [0u64; 3];
            for (t, &val) in u.iter().enumerate() {
                let bp = (t * 6 + 4) % 192;
                let wi = bp / 64;
                let off = bp % 64;
                let v = u64::from(val & 0x3F);
                ws[wi] |= v << off;
                if off > 58 {
                    ws[(wi + 1) % 3] |= v >> (64 - off);
                }
            }
            dst[0..8].copy_from_slice(&ws[0].to_le_bytes());
            dst[8..16].copy_from_slice(&ws[1].to_le_bytes());
            dst[16..24].copy_from_slice(&ws[2].to_le_bytes());
        }
        _ => {}
    }
}

/// Runs 2-pass wrap-around Viterbi (WAVA) over one 64-weight FWHT-domain block
/// with fixed scale `scale`, returning the cyclic packed input sequence `u[0..32]`
/// and decoded `i8` codes `q_out[0..64]`.
fn viterbi_block(
    x: &[f32; TC_BLOCK_SIZE],
    scale: f32,
    bits: u32,
    u_out: &mut [u8; 32],
    q_out: &mut [i8; TC_BLOCK_SIZE],
) {
    if scale == 0.0 || !scale.is_finite() {
        u_out.fill(0);
        decode_tc_block_codes(q_out, &[0u8; 24], bits);
        return;
    }
    let inv_s = 1.0f32 / scale;
    let mut y = [0.0f32; TC_BLOCK_SIZE];
    for (slot, &v) in y.iter_mut().zip(x) {
        *slot = v * inv_s;
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: avx2 and fma detected above.
        unsafe {
            viterbi_block_avx2(&y, bits, u_out, q_out);
        }
        return;
    }

    viterbi_block_scalar(&y, bits, u_out, q_out);
}

fn viterbi_backtrack(
    bits: u32,
    s_star: usize,
    prev_state: &[[u8; 64]; 32],
    prev_input: &[[u8; 64]; 32],
    u_out: &mut [u8; 32],
    q_out: &mut [i8; TC_BLOCK_SIZE],
) {
    let s_bits: usize = if bits == 2 { 6 } else { 4 };
    let mut cur = s_star;
    for t in (0..32).rev() {
        let ps = usize::from(prev_state[t][cur]);
        let u = prev_input[t][cur];
        u_out[t] = u;
        let idx = ps | (usize::from(u) << s_bits);
        let pair = TC_LUT_I8[idx];
        q_out[2 * t] = pair[0];
        q_out[2 * t + 1] = pair[1];
        cur = ps;
    }
}

fn viterbi_block_scalar(
    y: &[f32; TC_BLOCK_SIZE],
    bits: u32,
    u_out: &mut [u8; 32],
    q_out: &mut [i8; TC_BLOCK_SIZE],
) {
    let n_states: usize = if bits == 2 { 64 } else { 16 };
    let mut dp = [0.0f32; 64];
    let mut next_dp = [f32::INFINITY; 64];
    let mut prev_state = [[0u8; 64]; 32];
    let mut prev_input = [[0u8; 64]; 32];

    // Pass 1: 4 warmup steps (`t = 28..32`), enough for the 10-bit shift
    // register (`s_bits <= 6`, `k_bits >= 4`) to converge the boundary state.
    for t in 28..32 {
        let (y0, y1) = (y[2 * t], y[2 * t + 1]);
        if bits == 2 {
            for (ns, ndp) in next_dp.iter_mut().enumerate().take(64) {
                let s0 = (ns & 3) << 4;
                let i0 = ns << 4;
                let mut best = f32::INFINITY;
                for r in 0..16 {
                    let d0 = y0 - TC_LUT_F32_0[i0 + r];
                    let d1 = y1 - TC_LUT_F32_1[i0 + r];
                    let cost = dp[s0 + r] + d0 * d0 + d1 * d1;
                    if cost < best {
                        best = cost;
                    }
                }
                *ndp = best;
            }
        } else {
            for (ns, ndp) in next_dp.iter_mut().enumerate().take(16) {
                let mut best = f32::INFINITY;
                for q in 0..4 {
                    let i0 = (ns << 6) | (q << 4);
                    for r in 0..16 {
                        let d0 = y0 - TC_LUT_F32_0[i0 + r];
                        let d1 = y1 - TC_LUT_F32_1[i0 + r];
                        let cost = dp[r] + d0 * d0 + d1 * d1;
                        if cost < best {
                            best = cost;
                        }
                    }
                }
                *ndp = best;
            }
        }
        dp[..n_states].copy_from_slice(&next_dp[..n_states]);
    }
    let mut s_star = 0usize;
    let mut best_end = dp[0];
    for (s, &c) in dp[..n_states].iter().enumerate().skip(1) {
        if c < best_end {
            best_end = c;
            s_star = s;
        }
    }

    // Pass 2: pin `s_0 = s_star`, record backpointers, backtrack from `s_32 = s_star`.
    dp[..n_states].fill(f32::INFINITY);
    dp[s_star] = 0.0;
    for t in 0..32 {
        let (y0, y1) = (y[2 * t], y[2 * t + 1]);
        if bits == 2 {
            for (ns, ndp) in next_dp.iter_mut().enumerate().take(64) {
                let s0 = (ns & 3) << 4;
                let i0 = ns << 4;
                let mut best = f32::INFINITY;
                let mut best_r = 0usize;
                for r in 0..16 {
                    let d0 = y0 - TC_LUT_F32_0[i0 + r];
                    let d1 = y1 - TC_LUT_F32_1[i0 + r];
                    let cost = dp[s0 + r] + d0 * d0 + d1 * d1;
                    if cost < best {
                        best = cost;
                        best_r = r;
                    }
                }
                *ndp = best;
                prev_state[t][ns] = (s0 + best_r) as u8;
                prev_input[t][ns] = (ns >> 2) as u8;
            }
        } else {
            for (ns, ndp) in next_dp.iter_mut().enumerate().take(16) {
                let mut best = f32::INFINITY;
                let mut best_r = 0usize;
                let mut best_q = 0usize;
                for q in 0..4 {
                    let i0 = (ns << 6) | (q << 4);
                    for r in 0..16 {
                        let d0 = y0 - TC_LUT_F32_0[i0 + r];
                        let d1 = y1 - TC_LUT_F32_1[i0 + r];
                        let cost = dp[r] + d0 * d0 + d1 * d1;
                        if cost < best {
                            best = cost;
                            best_r = r;
                            best_q = q;
                        }
                    }
                }
                *ndp = best;
                prev_state[t][ns] = best_r as u8;
                prev_input[t][ns] = ((ns << 2) | best_q) as u8;
            }
        }
        dp[..n_states].copy_from_slice(&next_dp[..n_states]);
    }

    viterbi_backtrack(bits, s_star, &prev_state, &prev_input, u_out, q_out);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hmin8_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures avx2.
    unsafe {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let m4 = _mm_min_ps(lo, hi);
        let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn argmin16_avx2(
    lo: std::arch::x86_64::__m256,
    hi: std::arch::x86_64::__m256,
) -> (f32, usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures avx2.
    unsafe {
        let min8 = _mm256_min_ps(lo, hi);
        let best = hmin8_avx2(min8);
        let vb = _mm256_set1_ps(best);
        let m_lo = _mm256_movemask_ps(_mm256_cmp_ps(lo, vb, _CMP_EQ_OQ)) as u32;
        if m_lo != 0 {
            return (best, m_lo.trailing_zeros() as usize);
        }
        let m_hi = _mm256_movemask_ps(_mm256_cmp_ps(hi, vb, _CMP_EQ_OQ)) as u32;
        (best, 8 + (m_hi.trailing_zeros() as usize).min(7))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn viterbi_block_avx2(
    y: &[f32; TC_BLOCK_SIZE],
    bits: u32,
    u_out: &mut [u8; 32],
    q_out: &mut [i8; TC_BLOCK_SIZE],
) {
    use std::arch::x86_64::*;

    let n_states: usize = if bits == 2 { 64 } else { 16 };
    let mut dp = [0.0f32; 64];
    let mut next_dp = [f32::INFINITY; 64];
    let mut prev_state = [[0u8; 64]; 32];
    let mut prev_input = [[0u8; 64]; 32];
    let mut s_star = 0usize;
    let l0_ptr = TC_LUT_F32_0.as_ptr();
    let l1_ptr = TC_LUT_F32_1.as_ptr();

    // SAFETY: all pointer offsets stay strictly within `dp[0..64]` and
    // `TC_LUT_F32_{0,1}[0..1024]`, and avx2+fma are enabled by `target_feature`.
    unsafe {
        // Pass 1: 4 warmup steps (`t = 28..32`).
        for t in 28..32 {
            let vy0 = _mm256_set1_ps(y[2 * t]);
            let vy1 = _mm256_set1_ps(y[2 * t + 1]);
            if bits == 2 {
                let d0_lo = _mm256_loadu_ps(dp.as_ptr());
                let d0_hi = _mm256_loadu_ps(dp.as_ptr().add(8));
                let d1_lo = _mm256_loadu_ps(dp.as_ptr().add(16));
                let d1_hi = _mm256_loadu_ps(dp.as_ptr().add(24));
                let d2_lo = _mm256_loadu_ps(dp.as_ptr().add(32));
                let d2_hi = _mm256_loadu_ps(dp.as_ptr().add(40));
                let d3_lo = _mm256_loadu_ps(dp.as_ptr().add(48));
                let d3_hi = _mm256_loadu_ps(dp.as_ptr().add(56));
                let dp_lo_arr = [d0_lo, d1_lo, d2_lo, d3_lo];
                let dp_hi_arr = [d0_hi, d1_hi, d2_hi, d3_hi];
                for (ns, ndp) in next_dp.iter_mut().enumerate().take(64) {
                    let g = ns & 3;
                    let i0 = ns << 4;
                    let a0 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0)));
                    let b0 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0)));
                    let c_lo = _mm256_fmadd_ps(b0, b0, _mm256_fmadd_ps(a0, a0, dp_lo_arr[g]));
                    let a1 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0 + 8)));
                    let b1 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0 + 8)));
                    let c_hi = _mm256_fmadd_ps(b1, b1, _mm256_fmadd_ps(a1, a1, dp_hi_arr[g]));
                    *ndp = hmin8_avx2(_mm256_min_ps(c_lo, c_hi));
                }
            } else {
                let dp_lo = _mm256_loadu_ps(dp.as_ptr());
                let dp_hi = _mm256_loadu_ps(dp.as_ptr().add(8));
                for (ns, ndp) in next_dp.iter_mut().enumerate().take(16) {
                    let mut best_v = _mm256_set1_ps(f32::INFINITY);
                    for q in 0..4 {
                        let i0 = (ns << 6) | (q << 4);
                        let a0 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0)));
                        let b0 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0)));
                        let c_lo = _mm256_fmadd_ps(b0, b0, _mm256_fmadd_ps(a0, a0, dp_lo));
                        let a1 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0 + 8)));
                        let b1 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0 + 8)));
                        let c_hi = _mm256_fmadd_ps(b1, b1, _mm256_fmadd_ps(a1, a1, dp_hi));
                        best_v = _mm256_min_ps(best_v, _mm256_min_ps(c_lo, c_hi));
                    }
                    *ndp = hmin8_avx2(best_v);
                }
            }
            dp[..n_states].copy_from_slice(&next_dp[..n_states]);
        }

        let mut best_end = dp[0];
        for (s, &c) in dp[..n_states].iter().enumerate().skip(1) {
            if c < best_end {
                best_end = c;
                s_star = s;
            }
        }

        // Pass 2: pin `s_0 = s_star`, record backpointers.
        dp[..n_states].fill(f32::INFINITY);
        dp[s_star] = 0.0;
        for t in 0..32 {
            let vy0 = _mm256_set1_ps(y[2 * t]);
            let vy1 = _mm256_set1_ps(y[2 * t + 1]);
            if bits == 2 {
                let d0_lo = _mm256_loadu_ps(dp.as_ptr());
                let d0_hi = _mm256_loadu_ps(dp.as_ptr().add(8));
                let d1_lo = _mm256_loadu_ps(dp.as_ptr().add(16));
                let d1_hi = _mm256_loadu_ps(dp.as_ptr().add(24));
                let d2_lo = _mm256_loadu_ps(dp.as_ptr().add(32));
                let d2_hi = _mm256_loadu_ps(dp.as_ptr().add(40));
                let d3_lo = _mm256_loadu_ps(dp.as_ptr().add(48));
                let d3_hi = _mm256_loadu_ps(dp.as_ptr().add(56));
                let dp_lo_arr = [d0_lo, d1_lo, d2_lo, d3_lo];
                let dp_hi_arr = [d0_hi, d1_hi, d2_hi, d3_hi];
                for (ns, ndp) in next_dp.iter_mut().enumerate().take(64) {
                    let g = ns & 3;
                    let i0 = ns << 4;
                    let a0 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0)));
                    let b0 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0)));
                    let c_lo = _mm256_fmadd_ps(b0, b0, _mm256_fmadd_ps(a0, a0, dp_lo_arr[g]));
                    let a1 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0 + 8)));
                    let b1 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0 + 8)));
                    let c_hi = _mm256_fmadd_ps(b1, b1, _mm256_fmadd_ps(a1, a1, dp_hi_arr[g]));
                    let (best, best_r) = argmin16_avx2(c_lo, c_hi);
                    *ndp = best;
                    prev_state[t][ns] = ((g << 4) + best_r) as u8;
                    prev_input[t][ns] = (ns >> 2) as u8;
                }
            } else {
                let dp_lo = _mm256_loadu_ps(dp.as_ptr());
                let dp_hi = _mm256_loadu_ps(dp.as_ptr().add(8));
                for (ns, ndp) in next_dp.iter_mut().enumerate().take(16) {
                    let i0 = ns << 6;
                    let a0 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0)));
                    let b0 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0)));
                    let mut best_lo = _mm256_fmadd_ps(b0, b0, _mm256_fmadd_ps(a0, a0, dp_lo));
                    let a1 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(i0 + 8)));
                    let b1 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(i0 + 8)));
                    let mut best_hi = _mm256_fmadd_ps(b1, b1, _mm256_fmadd_ps(a1, a1, dp_hi));
                    let mut q_lo = _mm256_setzero_ps();
                    let mut q_hi = _mm256_setzero_ps();
                    for q in 1..4 {
                        let iq = i0 | (q << 4);
                        let vq = _mm256_set1_ps(q as f32);
                        let a0 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(iq)));
                        let b0 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(iq)));
                        let c_lo = _mm256_fmadd_ps(b0, b0, _mm256_fmadd_ps(a0, a0, dp_lo));
                        let m_lo = _mm256_cmp_ps(c_lo, best_lo, _CMP_LT_OQ);
                        best_lo = _mm256_blendv_ps(best_lo, c_lo, m_lo);
                        q_lo = _mm256_blendv_ps(q_lo, vq, m_lo);

                        let a1 = _mm256_sub_ps(vy0, _mm256_loadu_ps(l0_ptr.add(iq + 8)));
                        let b1 = _mm256_sub_ps(vy1, _mm256_loadu_ps(l1_ptr.add(iq + 8)));
                        let c_hi = _mm256_fmadd_ps(b1, b1, _mm256_fmadd_ps(a1, a1, dp_hi));
                        let m_hi = _mm256_cmp_ps(c_hi, best_hi, _CMP_LT_OQ);
                        best_hi = _mm256_blendv_ps(best_hi, c_hi, m_hi);
                        q_hi = _mm256_blendv_ps(q_hi, vq, m_hi);
                    }
                    let (best, best_r) = argmin16_avx2(best_lo, best_hi);
                    let mut qs = [0.0f32; 16];
                    _mm256_storeu_ps(qs.as_mut_ptr(), q_lo);
                    _mm256_storeu_ps(qs.as_mut_ptr().add(8), q_hi);
                    let best_q = qs[best_r] as usize;
                    *ndp = best;
                    prev_state[t][ns] = best_r as u8;
                    prev_input[t][ns] = ((ns << 2) | best_q) as u8;
                }
            }
            dp[..n_states].copy_from_slice(&next_dp[..n_states]);
        }
    }

    viterbi_backtrack(bits, s_star, &prev_state, &prev_input, u_out, q_out);
}

/// Fits the BF16 scale and encodes `n_blocks` (`1` for G=64, `2` for G=128)
/// contiguous 64-weight FWHT-domain blocks via 2-iteration Viterbi + closed-form
/// least-squares scale refinement.
fn encode_group(
    blocks: &[[f32; TC_BLOCK_SIZE]],
    block_imp: &[f32],
    bits: u32,
    u_out: &mut [[u8; 32]],
    q_out: &mut [[i8; TC_BLOCK_SIZE]],
) -> u16 {
    let mut sum_sq = 0.0f64;
    let mut count = 0.0f64;
    for (blk, &imp) in blocks.iter().zip(block_imp) {
        let w = f64::from(imp);
        for &v in blk {
            sum_sq += w * f64::from(v) * f64::from(v);
            count += w;
        }
    }
    if sum_sq == 0.0 || count == 0.0 {
        for u in u_out.iter_mut() {
            u.fill(0);
        }
        for q in q_out.iter_mut() {
            decode_tc_block_codes(q, &[0u8; 24], bits);
        }
        return 0;
    }
    let rms = (sum_sq / count).sqrt() as f32;
    let mut scale_bits = bf16_from_f32(rms / LUT_RMS);
    let mut scale = bf16_to_f32(scale_bits);
    if scale == 0.0 {
        scale_bits = bf16_from_f32(rms);
        scale = bf16_to_f32(scale_bits);
    }

    for iter in 0..2 {
        for b in 0..blocks.len() {
            viterbi_block(&blocks[b], scale, bits, &mut u_out[b], &mut q_out[b]);
        }
        if iter == 1 {
            break;
        }
        // Closed-form optimal scale given the chosen trellis codes.
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for b in 0..blocks.len() {
            let w = f64::from(block_imp[b]);
            for e in 0..TC_BLOCK_SIZE {
                let q = f64::from(q_out[b][e]);
                num += w * f64::from(blocks[b][e]) * q;
                den += w * q * q;
            }
        }
        if den > 0.0 && num > 0.0 {
            let next_bits = bf16_from_f32((num / den) as f32);
            if next_bits == scale_bits {
                break;
            }
            let next_scale = bf16_to_f32(next_bits);
            if next_scale > 0.0 {
                scale_bits = next_bits;
                scale = next_scale;
            }
        }
    }
    scale_bits
}

/// Quantizes a row-major rank-2 tensor to a `tc2`/`tc3` payload.
pub fn encode_tc_tensor(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: u32,
) -> Result<(DType, Vec<u8>)> {
    encode_tc_tensor_weighted(src, rows, cols, bits, group, None)
}

/// [`encode_tc_tensor`] with per-column importance (averaged per 64-element
/// FWHT block, which is the exact diagonal of `H_64 diag(imp) H_64`).
pub fn encode_tc_tensor_weighted(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: u32,
    importance: Option<&[f32]>,
) -> Result<(DType, Vec<u8>)> {
    encode(src, rows, cols, bits, group, importance, None)
}

/// [`encode_tc_tensor_weighted`] with block-Schur GPTQ error feedback in the
/// FWHT-64 basis. `factor` must be built on the FWHT-64-transformed Hessian
/// (`transform_hessian_fwht64` followed by `HessianFactor::from_hessian(..., false)`).
pub fn encode_tc_tensor_calibrated(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: u32,
    importance: Option<&[f32]>,
    factor: &HessianFactor,
) -> Result<(DType, Vec<u8>)> {
    encode(src, rows, cols, bits, group, importance, Some(factor))
}

fn encode(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: u32,
    importance: Option<&[f32]>,
    factor: Option<&HessianFactor>,
) -> Result<(DType, Vec<u8>)> {
    let calibration = SliceCalibration {
        importance,
        own_importance: None,
        factor: factor.map(std::borrow::Cow::Borrowed),
    };
    encode_tc_tensor_stacked(src, 1, rows, cols, bits, group, |_| Ok(calibration.clone()))
}

/// Quantizes a rank-3 [experts, rows_per_expert, cols] tensor to a tc payload.
pub fn encode_tc_tensor_stacked<'a, F>(
    src: &[f32],
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    bits: u32,
    group: u32,
    slice: F,
) -> Result<(DType, Vec<u8>)>
where
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
{
    let rows = experts
        .checked_mul(rows_per_expert)
        .ok_or(McfError::InvalidInput("mcf: tc tensor too large"))?;
    check_encode_shape(src, rows, cols)?;
    encode_tc_stacked_impl(
        Some(src),
        |_, _| unreachable!(),
        experts,
        rows_per_expert,
        cols,
        bits,
        group,
        slice,
    )
}

/// Like [`encode_tc_tensor_stacked`], streaming each expert's `[rows_per_expert, cols]`
/// `f32` values from `load_slice` instead of taking the entire rank-3 tensor upfront.
pub fn encode_tc_tensor_stacked_from_slices<'a, L, F>(
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    bits: u32,
    group: u32,
    load_slice: L,
    slice: F,
) -> Result<(DType, Vec<u8>)>
where
    L: Fn(usize, &mut [f32]) -> Result<()> + Sync,
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
{
    if cols == 0 {
        return Err(McfError::InvalidInput("mcf: invalid tc shape"));
    }
    encode_tc_stacked_impl(
        None,
        load_slice,
        experts,
        rows_per_expert,
        cols,
        bits,
        group,
        slice,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_tc_stacked_impl<'a, L, F>(
    src: Option<&[f32]>,
    load_slice: L,
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    bits: u32,
    group: u32,
    slice: F,
) -> Result<(DType, Vec<u8>)>
where
    L: Fn(usize, &mut [f32]) -> Result<()> + Sync,
    F: Fn(usize) -> Result<SliceCalibration<'a>> + Sync,
{
    let dtype = tc_dtype(bits, group)?;
    if experts == 0 || rows_per_expert == 0 {
        return Err(McfError::InvalidInput("mcf: invalid tc stacked shape"));
    }
    let layout = tc_payload_layout_for(
        &[experts as u64, rows_per_expert as u64, cols as u64],
        dtype,
    )?;
    let mut payload = vec![0u8; to_usize(layout.total_bytes)?];
    let scale_len = to_usize(layout.scale_bytes)?;
    let data_off = to_usize(layout.data_off)?;
    let groups = to_usize(layout.groups_per_row)?;
    let blocks64 = to_usize(layout.blocks64_per_row)?;
    let block_bytes = to_usize(layout.block64_bytes)?;
    let group = group as usize;
    let encode_rows_fn = |slice_src: &[f32],
                          rows: usize,
                          calibration: &SliceCalibration<'_>,
                          scales: &mut [u8],
                          data: &mut [u8]| {
        encode_tc_rows(
            slice_src,
            rows,
            cols,
            bits,
            group,
            groups,
            blocks64,
            block_bytes,
            calibration,
            scales,
            data,
        )
    };
    if let Some(src) = src {
        encode_stacked_chunks(
            src,
            experts,
            rows_per_expert,
            cols,
            groups,
            blocks64 * block_bytes,
            &mut payload,
            scale_len,
            data_off,
            slice,
            encode_rows_fn,
        )?;
    } else {
        encode_stacked_chunks_from_slices(
            load_slice,
            experts,
            rows_per_expert,
            cols,
            groups,
            blocks64 * block_bytes,
            &mut payload,
            scale_len,
            data_off,
            slice,
            encode_rows_fn,
        )?;
    }
    Ok((dtype, payload))
}

#[allow(clippy::too_many_arguments)]
fn encode_tc_rows(
    src: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: usize,
    groups: usize,
    blocks64: usize,
    block_bytes: usize,
    calibration: &SliceCalibration<'_>,
    scale_slice: &mut [u8],
    data_slice: &mut [u8],
) -> Result<()> {
    let importance = calibration
        .importance
        .or(calibration.own_importance.as_deref());
    if importance.is_some_and(|m| m.len() != cols) {
        return Err(McfError::InvalidInput(
            "mcf: tc importance length is not cols",
        ));
    }
    let factor = calibration.factor.as_deref();
    if factor.is_some_and(|f| f.cols() != cols || !cols.is_multiple_of(TC_BLOCK_SIZE)) {
        return Err(McfError::InvalidInput(
            "mcf: tc calibrated encode requires factor width == cols and cols % 64 == 0",
        ));
    }
    let b64_per_group = group / TC_BLOCK_SIZE; // 1 or 2

    // Exact diagonal of H_64 diag(imp) H_64 is the block-64 mean importance.
    let block_imp: Vec<f32> = (0..blocks64)
        .map(|b| {
            let Some(imp) = importance else {
                return 1.0f32;
            };
            let c0 = b * TC_BLOCK_SIZE;
            let c1 = (c0 + TC_BLOCK_SIZE).min(cols);
            let sum: f64 = imp[c0..c1].iter().map(|&v| f64::from(v)).sum();
            (sum / (c1 - c0).max(1) as f64) as f32
        })
        .collect();

    if let Some(factor) = factor {
        const TILE: usize = 64;
        let mut work = vec![0.0f32; TILE * cols];
        let mut err_block = vec![0.0f32; TILE * group];
        let mut u_buf = [[0u8; 32]; 2];
        let mut q_buf = [[0i8; TC_BLOCK_SIZE]; 2];
        let mut blk_in = [[0.0f32; TC_BLOCK_SIZE]; 2];
        let mut base = 0usize;
        while base < rows {
            let take = (rows - base).min(TILE);
            for r in 0..take {
                let dst_row = &mut work[r * cols..(r + 1) * cols];
                dst_row.copy_from_slice(&src[(base + r) * cols..(base + r + 1) * cols]);
                rht64_forward_slice_in_place(dst_row);
            }
            for g in 0..groups {
                let b0_blk = g * b64_per_group;
                let nb = (blocks64 - b0_blk).min(b64_per_group);
                let c0 = b0_blk * TC_BLOCK_SIZE;
                let bw = nb * TC_BLOCK_SIZE;
                let c1 = c0 + bw;
                for r in 0..take {
                    let wrow = &mut work[r * cols..(r + 1) * cols];
                    for bi in 0..nb {
                        blk_in[bi].copy_from_slice(
                            &wrow[c0 + bi * TC_BLOCK_SIZE..c0 + (bi + 1) * TC_BLOCK_SIZE],
                        );
                    }
                    let h = encode_group(
                        &blk_in[..nb],
                        &block_imp[b0_blk..b0_blk + nb],
                        bits,
                        &mut u_buf[..nb],
                        &mut q_buf[..nb],
                    );
                    let local_row = base + r;
                    le::set_u16(scale_slice, (local_row * groups + g) * 2, h)
                        .ok_or(McfError::InvalidInput("mcf: tc payload too large"))?;
                    let s = bf16_to_f32(h);
                    for (bi, u) in u_buf.iter().enumerate().take(nb) {
                        let off = (local_row * blocks64 + b0_blk + bi) * block_bytes;
                        pack_tc_block(&mut data_slice[off..off + block_bytes], u, bits);
                    }
                    let erow = &mut err_block[r * bw..(r + 1) * bw];
                    let u_mat = factor.u_matrix();
                    for dk in 0..bw {
                        let col = c0 + dk;
                        let qv = s * f32::from(q_buf[dk / TC_BLOCK_SIZE][dk % TC_BLOCK_SIZE]);
                        let urow = &u_mat[col * cols..(col + 1) * cols];
                        let e = (wrow[col] - qv) / urow[col];
                        erow[dk] = e;
                        for (w, &uij) in wrow[col + 1..c1].iter_mut().zip(&urow[col + 1..c1]) {
                            *w -= e * uij;
                        }
                    }
                }
                if c1 < cols {
                    factor.gemm_sub_trailing_rows(
                        &mut work[..take * cols],
                        &err_block[..take * bw],
                        take,
                        c0,
                        c1,
                    );
                }
            }
            base += take;
        }
        return Ok(());
    }

    let mut u_buf = [[0u8; 32]; 2];
    let mut q_buf = [[0i8; TC_BLOCK_SIZE]; 2];
    let mut blk_in = [[0.0f32; TC_BLOCK_SIZE]; 2];
    for local_row in 0..rows {
        let row_src = &src[local_row * cols..(local_row + 1) * cols];
        for g in 0..groups {
            let b0_blk = g * b64_per_group;
            let nb = (blocks64 - b0_blk).min(b64_per_group);
            for (bi, blk) in blk_in.iter_mut().enumerate().take(nb) {
                let c0 = (b0_blk + bi) * TC_BLOCK_SIZE;
                let c1 = (c0 + TC_BLOCK_SIZE).min(cols);
                blk.fill(0.0);
                blk[..c1 - c0].copy_from_slice(&row_src[c0..c1]);
                if c1 - c0 == TC_BLOCK_SIZE {
                    rht64_forward_in_place(blk);
                }
            }
            let h = encode_group(
                &blk_in[..nb],
                &block_imp[b0_blk..b0_blk + nb],
                bits,
                &mut u_buf[..nb],
                &mut q_buf[..nb],
            );
            le::set_u16(scale_slice, (local_row * groups + g) * 2, h)
                .ok_or(McfError::InvalidInput("mcf: tc payload too large"))?;
            for (bi, u) in u_buf.iter().enumerate().take(nb) {
                let off = (local_row * blocks64 + b0_blk + bi) * block_bytes;
                pack_tc_block(&mut data_slice[off..off + block_bytes], u, bits);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perm10_is_an_exact_bijection() {
        let mut seen = [false; TC_LUT_SIZE];
        for i in 0..TC_LUT_SIZE as u32 {
            let p = perm10(i) as usize;
            assert!(!seen[p], "duplicate image {p} at {i}");
            seen[p] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn dtype_ids_and_names_round_trip() {
        for (bits, group, id, name) in [
            (2, 64, 0x00B0, "tc2-64"),
            (2, 128, 0x00B1, "tc2-128"),
            (3, 64, 0x00B2, "tc3-64"),
            (3, 128, 0x00B3, "tc3-128"),
        ] {
            let dt = tc_dtype(bits, group).unwrap();
            assert_eq!(dt.0, id);
            assert_eq!(dt.min_minor(), 5);
            assert!(dt.requires_aligned64());
            assert_eq!(tc_params(dt), Some((bits, group)));
            assert_eq!(tc_name(dt).as_deref(), Some(name));
            assert_eq!(format!("{dt}"), name);
        }
        assert!(tc_dtype(4, 64).is_err());
        assert!(tc_dtype(2, 32).is_err());
    }

    #[test]
    fn fwht64_is_exact_orthogonal_involution() {
        let mut a = [0.0f32; TC_BLOCK_SIZE];
        let mut b = [0.0f32; TC_BLOCK_SIZE];
        for i in 0..TC_BLOCK_SIZE {
            a[i] = ((i as f32) * 0.37 - 5.0).sin() * 3.0;
            b[i] = ((i as f32) * 0.71 + 1.0).cos() * 2.0;
        }
        let orig_a = a;
        let dot_before: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        rht64_forward_in_place(&mut a);
        rht64_forward_in_place(&mut b);
        let dot_after: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!(
            (dot_before - dot_after).abs() < 1e-4,
            "{dot_before} vs {dot_after}"
        );
        rht64_inverse_in_place(&mut a);
        let max_err = a
            .iter()
            .zip(&orig_a)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "rht64 inverse error {max_err}");
        assert_eq!(TC_RHT_SIGNS.count_ones(), 32);
    }

    #[test]
    fn cyclic_trellis_pack_and_decode_round_trip() {
        for bits in [2u32, 3] {
            let mut x = [0.0f32; TC_BLOCK_SIZE];
            for (i, slot) in x.iter_mut().enumerate() {
                *slot = ((i as f32) * 0.43 - 1.5).sin() * 1.8;
            }
            let mut u = [0u8; 32];
            let mut q_enc = [0i8; TC_BLOCK_SIZE];
            viterbi_block(&x, 0.025, bits, &mut u, &mut q_enc);
            let mut packed = [0u8; 24];
            pack_tc_block(&mut packed[..tc_block_bytes(bits)], &u, bits);
            let mut q_dec = [0i8; TC_BLOCK_SIZE];
            decode_tc_block_codes(&mut q_dec, &packed[..tc_block_bytes(bits)], bits);
            assert_eq!(q_enc, q_dec, "bits={bits} cyclic pack/decode mismatch");
        }
    }

    #[test]
    fn trellis_beats_ternary_and_is_monotone_in_bits() {
        // Heavy-tailed LLM-like weight matrix (Gaussian + outliers).
        let (rows, cols) = (16, 256);
        let mut src = vec![0.0f32; rows * cols];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for (i, slot) in src.iter_mut().enumerate() {
            // Sum of 6 zero-mean uniforms in [-1, 1] -> near-Gaussian (mean 0, var 2) + outliers.
            let mut s = 0.0f32;
            for _ in 0..6 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
                s += u * 2.0 - 1.0;
            }
            *slot = if i % 61 == 0 { s * 5.0 } else { s };
        }
        let mse = |q: &[f32]| -> f64 {
            src.iter()
                .zip(q)
                .map(|(a, b)| {
                    let d = f64::from(a - b);
                    d * d
                })
                .sum::<f64>()
                / src.len() as f64
        };
        let shape = [rows as u64, cols as u64];
        let decode_tc = |bits: u32, group: u32| -> f64 {
            let (dt, payload) = encode_tc_tensor(&src, rows, cols, bits, group).unwrap();
            let layout = tc_payload_layout_for(&shape, dt).unwrap();
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                decode_tc_row(
                    &payload,
                    &layout,
                    r,
                    cols,
                    &mut out[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            mse(&out)
        };
        let (dt_tq, pay_tq) = crate::encode_tq_tensor(&src, rows, cols, 64).unwrap();
        let lay_tq = crate::tq_payload_layout_for(&shape, dt_tq).unwrap();
        let mut out_tq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::decode_tq_row(
                &pay_tq,
                &lay_tq,
                r,
                cols,
                &mut out_tq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let e_tq = mse(&out_tq);
        let e_tc2 = decode_tc(2, 64);
        let e_tc3 = decode_tc(3, 64);
        println!("heavy-tailed MSE: tq-64={e_tq:.5}, tc2-64={e_tc2:.5}, tc3-64={e_tc3:.5}");
        assert!(
            e_tc2 < e_tq * 0.7,
            "tc2-64 ({e_tc2:.5}) should strongly beat tq-64 ({e_tq:.5})"
        );
        assert!(
            e_tc3 < e_tc2 * 0.5,
            "tc3-64 ({e_tc3:.5}) should strongly beat tc2-64 ({e_tc2:.5})"
        );
    }

    #[test]
    fn calibrated_tc_lowers_output_error() {
        let (rows, cols, samples) = (12, 256, 384);
        let x: Vec<f32> = (0..samples * cols)
            .map(|k| {
                let (r, c) = (k / cols, k % cols);
                let s = |t: usize| {
                    (((r * 31 + t * 17) as u64).wrapping_mul(2_654_435_761) % 10_007) as f32
                        / 10_007.0
                        - 0.5
                };
                s(c % 5) + 0.5 * s(c % 3 + 7) + 0.1 * s(c + 11)
            })
            .collect();
        let w: Vec<f32> = (0..rows * cols)
            .map(|k| {
                let t = ((k as u64).wrapping_mul(2_246_822_519) % 10_007) as f32 / 10_007.0 - 0.5;
                t * t * t * 8.0
            })
            .collect();
        let mut sm = crate::SecondMoment::new(cols);
        for xr in x.chunks_exact(cols) {
            sm.push(xr);
        }
        let h = sm.mean();
        let h_fwht = transform_hessian_fwht64(&h, cols).unwrap();
        // Verify row-domain RHT + SecondMoment matches transforming the full Hessian.
        let mut sm_rot = crate::SecondMoment::new(cols);
        let mut x_rot = x.clone();
        for xr in x_rot.chunks_exact_mut(cols) {
            rht64_forward_slice_in_place(xr);
            sm_rot.push(xr);
        }
        let h_from_rot = sm_rot.mean();
        let max_rot_diff = h_fwht
            .iter()
            .zip(&h_from_rot)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_rot_diff < 1e-5,
            "row-domain RHT SecondMoment diverged from transform_hessian_fwht64 by {max_rot_diff}"
        );
        let factor =
            HessianFactor::from_hessian(&h_fwht, cols, crate::DEFAULT_DAMP, false).unwrap();

        let eval = |payload: &[u8], dt: DType| -> f64 {
            let layout = tc_payload_layout_for(&[rows as u64, cols as u64], dt).unwrap();
            let mut q = vec![0.0f32; rows * cols];
            for r in 0..rows {
                decode_tc_row(payload, &layout, r, cols, &mut q[r * cols..(r + 1) * cols]).unwrap();
            }
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for xr in x.chunks_exact(cols) {
                for r in 0..rows {
                    let (mut y, mut e) = (0.0f64, 0.0f64);
                    for c in 0..cols {
                        let xv = f64::from(xr[c]);
                        y += f64::from(w[r * cols + c]) * xv;
                        e += f64::from(w[r * cols + c] - q[r * cols + c]) * xv;
                    }
                    num += e * e;
                    den += y * y;
                }
            }
            num / den
        };

        for bits in [2u32, 3] {
            let (dt1, p1) = encode_tc_tensor(&w, rows, cols, bits, 64).unwrap();
            let (dt2, p2) =
                encode_tc_tensor_calibrated(&w, rows, cols, bits, 64, None, &factor).unwrap();
            let e_plain = eval(&p1, dt1);
            let e_cal = eval(&p2, dt2);
            println!("tc{bits}-64 output error: plain={e_plain:.5}, calibrated={e_cal:.5}");
            assert!(
                e_cal < e_plain * 0.9,
                "tc{bits}-64 calibrated ({e_cal:.5}) should beat plain ({e_plain:.5})"
            );
        }
    }
    #[test]
    fn stacked_encode_matches_flat_rows_and_slices_independently() {
        let (experts, rows, cols) = (3usize, 4usize, 128usize);
        let src: Vec<f32> = (0..experts * rows * cols)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let (dtype, flat) = encode_tc_tensor(&src, experts * rows, cols, 2, 128).unwrap();
        let (stacked_dtype, stacked) =
            encode_tc_tensor_stacked(&src, experts, rows, cols, 2, 128, |_| {
                Ok(SliceCalibration::default())
            })
            .unwrap();
        assert_eq!(dtype, stacked_dtype);
        assert_eq!(flat, stacked);
        let imp: Vec<f32> = (0..cols).map(|i| if i < 64 { 8.0 } else { 0.25 }).collect();
        let (_, one) = encode_tc_tensor_stacked(&src, experts, rows, cols, 2, 128, |e| {
            Ok(SliceCalibration {
                importance: (e == 1).then_some(imp.as_slice()),
                own_importance: None,
                factor: None,
            })
        })
        .unwrap();
        let layout =
            tc_payload_layout_for(&[experts as u64, rows as u64, cols as u64], dtype).unwrap();
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        let mut changed = false;
        for expert in 0..experts {
            for r in 0..rows {
                let row = expert * rows + r;
                decode_tc_row(&flat, &layout, row, cols, &mut a).unwrap();
                decode_tc_row(&one, &layout, row, cols, &mut b).unwrap();
                if expert == 1 {
                    changed |= a != b;
                } else {
                    assert_eq!(a, b, "row {row} changed outside expert 1");
                }
            }
        }
        assert!(changed, "importance changed no row of expert 1");
    }
    #[test]
    fn stacked_calibrated_encode_matches_flat_and_isolates_slices() {
        let (experts, rows, cols) = (2usize, 3usize, 128usize);
        let src: Vec<f32> = (0..experts * rows * cols)
            .map(|i| {
                let t = ((i as u64).wrapping_mul(2_654_435_761) % 10_007) as f32 / 10_007.0;
                (t - 0.5) * 2.0
            })
            .collect();
        let build_h = |diag: f32, adjacent: f32| -> Vec<f32> {
            let mut h = vec![0f32; cols * cols];
            for i in 0..cols {
                h[i * cols + i] = diag;
                if i + 1 < cols {
                    h[i * cols + i + 1] = adjacent;
                    h[(i + 1) * cols + i] = adjacent;
                }
            }
            h
        };
        let h1 = build_h(2.0, 0.0);
        let factor = HessianFactor::from_hessian(&h1, cols, 0.3, false).unwrap();
        let (dtype, flat) =
            encode_tc_tensor_calibrated(&src, experts * rows, cols, 2, 64, None, &factor).unwrap();
        let (_, stacked) = encode_tc_tensor_stacked(&src, experts, rows, cols, 2, 64, |_| {
            Ok(SliceCalibration {
                importance: None,
                own_importance: None,
                factor: Some(std::borrow::Cow::Borrowed(&factor)),
            })
        })
        .unwrap();
        assert_eq!(flat, stacked);
        let h2: Vec<f32> = (0..cols * cols)
            .map(|i| if i / cols == i % cols { 2.0 } else { 0.5 })
            .collect();
        let factor2 = HessianFactor::from_hessian(&h2, cols, 0.3, false).unwrap();
        assert_ne!(factor.u_matrix(), factor2.u_matrix());
        let (_, one) = encode_tc_tensor_stacked(&src, experts, rows, cols, 2, 64, |e| {
            Ok(SliceCalibration {
                importance: None,
                own_importance: None,
                factor: Some(std::borrow::Cow::Borrowed(if e == 1 {
                    &factor2
                } else {
                    &factor
                })),
            })
        })
        .unwrap();
        let layout =
            tc_payload_layout_for(&[experts as u64, rows as u64, cols as u64], dtype).unwrap();
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        let mut changed = false;
        for expert in 0..experts {
            for r in 0..rows {
                let row = expert * rows + r;
                decode_tc_row(&flat, &layout, row, cols, &mut a).unwrap();
                decode_tc_row(&one, &layout, row, cols, &mut b).unwrap();
                if expert == 1 {
                    changed |= a != b;
                } else {
                    assert_eq!(a, b, "row {row} changed outside expert 1");
                }
            }
        }
        assert!(changed, "different factor changed no row of expert 1");
    }

    #[test]
    fn stacked_from_slices_is_byte_identical_to_full_stacked() {
        let (experts, rows, cols) = (3usize, 4usize, 128usize);
        let src: Vec<f32> = (0..experts * rows * cols)
            .map(|i| (((i as f32) * 0.13).sin()) * 1.5)
            .collect();
        let imp: Vec<f32> = (0..experts * cols)
            .map(|i| 0.5 + ((i % cols) as f32) * 0.01)
            .collect();
        let slice_len = rows * cols;
        let full = encode_tc_tensor_stacked(&src, experts, rows, cols, 2, 64, |e| {
            Ok(SliceCalibration {
                importance: Some(&imp[e * cols..(e + 1) * cols]),
                own_importance: None,
                factor: None,
            })
        })
        .unwrap();
        let streamed = encode_tc_tensor_stacked_from_slices(
            experts,
            rows,
            cols,
            2,
            64,
            |e, dst| {
                dst.copy_from_slice(&src[e * slice_len..(e + 1) * slice_len]);
                Ok(())
            },
            |e| {
                Ok(SliceCalibration {
                    importance: Some(&imp[e * cols..(e + 1) * cols]),
                    own_importance: None,
                    factor: None,
                })
            },
        )
        .unwrap();
        assert_eq!(full, streamed);
    }
}
