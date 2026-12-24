//! Activation block quantization.
//!
//! Each 32-element block becomes 32 int8 values plus one f32 scale
//! `maxAbs / 127`; every value is `round(x * inv)` (half away from zero),
//! clamped to `[-127, 127]`. A zero element always gives zero, so an all-zero
//! block has scale zero and zero values. The clamp applies before the integer
//! conversion, so an all-denormal block saturates rather than depending on an
//! out-of-range float conversion.
//!
//! The AVX2 path and its scalar reference produce identical bytes for finite
//! inputs; AVX2 is selected whenever `cpu::features().avx2` is true.

use crate::cpu;

/// Symmetric magnitude bound. The signed int8 kernels and the unsigned 4-bit
/// int16 reduction tree both depend on this never being 128.
pub const QUANT_ACT_MAX_ABS: i32 = 127;
/// Elements per quantization block.
pub const BLOCK: usize = 32;

/// Optional output regions. A region that is `Some` must hold at least the
/// documented number of elements (a short slice panics).
#[derive(Default)]
pub struct QuantOutputs<'a> {
    /// Element-order int8 values, `blocks * 32`.
    pub q8: Option<&'a mut [i8]>,
    /// Element-order int8 values packed four per little-endian int32,
    /// `blocks * 8`.
    pub q32: Option<&'a mut [i32]>,
    /// Element-order values widened to int16, `blocks * 32`.
    pub q16: Option<&'a mut [i16]>,
    /// Pair order (16 even elements, then 16 odd) as int16, `blocks * 32`.
    pub q16_pair: Option<&'a mut [i16]>,
    /// Pair order as int8, `blocks * 32`.
    pub q8_pair: Option<&'a mut [i8]>,
    /// `8 * sum(block's int8 values)`, `blocks`.
    pub bias: Option<&'a mut [i32]>,
}

struct Writers<'a> {
    q8: Option<&'a mut [i8]>,
    q32: Option<&'a mut [i32]>,
    q16: Option<&'a mut [i16]>,
    q16_pair: Option<&'a mut [i16]>,
    q8_pair: Option<&'a mut [i8]>,
    bias: Option<&'a mut [i32]>,
}

fn write_block(w: &mut Writers<'_>, b: usize, q: &[i8; BLOCK]) {
    let base = b * BLOCK;
    if let Some(out) = w.q8.as_deref_mut() {
        out[base..base + BLOCK].copy_from_slice(q);
    }
    if let Some(out) = w.q32.as_deref_mut() {
        let base32 = b * 8;
        for k in 0..8 {
            out[base32 + k] = (u32::from(q[4 * k] as u8)
                | (u32::from(q[4 * k + 1] as u8) << 8)
                | (u32::from(q[4 * k + 2] as u8) << 16)
                | (u32::from(q[4 * k + 3] as u8) << 24)) as i32;
        }
    }
    let mut sum: i32 = 0;
    for (i, &v) in q.iter().enumerate() {
        sum += i32::from(v);
        if let Some(out) = w.q16.as_deref_mut() {
            out[base + i] = i16::from(v);
        }
        let pi = i / 2 + (i % 2) * 16;
        if let Some(out) = w.q16_pair.as_deref_mut() {
            out[base + pi] = i16::from(v);
        }
        if let Some(out) = w.q8_pair.as_deref_mut() {
            out[base + pi] = v;
        }
    }
    if let Some(out) = w.bias.as_deref_mut() {
        out[b] = sum << 3;
    }
}

/// Quantizes the first `blocks * 32` elements of `x`, reading elements past
/// `x.len()` as zero. Writes `scales[..blocks]` and whichever optional outputs
/// are present.
///
/// # Panics
///
/// Panics when `scales` or any supplied output is shorter than its required
/// length.
pub fn quantize_activation_blocks(
    x: &[f32],
    blocks: usize,
    scales: &mut [f32],
    outputs: QuantOutputs<'_>,
) {
    if blocks == 0 {
        return;
    }
    let n = blocks * BLOCK;
    assert!(
        scales.len() >= blocks,
        "activation scale buffer too short: {} < {blocks}",
        scales.len()
    );
    let mut w = Writers {
        q8: outputs.q8,
        q32: outputs.q32,
        q16: outputs.q16,
        q16_pair: outputs.q16_pair,
        q8_pair: outputs.q8_pair,
        bias: outputs.bias,
    };
    if let Some(out) = w.q8.as_deref() {
        assert!(out.len() >= n, "q8 buffer too short");
    }
    if let Some(out) = w.q32.as_deref() {
        assert!(out.len() >= blocks * 8, "q32 buffer too short");
    }
    if let Some(out) = w.q16.as_deref() {
        assert!(out.len() >= n, "q16 buffer too short");
    }
    if let Some(out) = w.q16_pair.as_deref() {
        assert!(out.len() >= n, "q16 pair buffer too short");
    }
    if let Some(out) = w.q8_pair.as_deref() {
        assert!(out.len() >= n, "q8 pair buffer too short");
    }
    if let Some(out) = w.bias.as_deref() {
        assert!(out.len() >= blocks, "bias buffer too short");
    }

    let f = cpu::features();
    let full = if f.avx2 || f.neon {
        blocks.min(x.len() / BLOCK)
    } else {
        0
    };
    #[cfg(target_arch = "x86_64")]
    {
        if full > 0 && f.avx2 {
            // SAFETY: avx2 was detected above; `x` holds at least `full * 32`
            // floats, `scales` holds at least `full` entries, and every active
            // output buffer in `w` was length-checked above.
            unsafe {
                avx2::quantize_slice(&x[..full * BLOCK], &mut scales[..full], &mut w);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if full > 0 && f.neon {
            // SAFETY: neon was detected above; each call reads exactly one
            // 32-element block from `x` and writes 32 int8 values.
            let mut q = [0i8; BLOCK];
            unsafe {
                for b in 0..full {
                    scales[b] = neon::quantize_block(&x[b * BLOCK..(b + 1) * BLOCK], &mut q);
                    write_block(&mut w, b, &q);
                }
            }
        }
    }
    if full < blocks {
        let mut q = [0i8; BLOCK];
        for (b, scale) in scales.iter_mut().enumerate().take(blocks).skip(full) {
            let lo = (b * BLOCK).min(x.len());
            let hi = (b * BLOCK + BLOCK).min(x.len());
            *scale = quantize_block_scalar(&x[lo..hi], &mut q);
            write_block(&mut w, b, &q);
        }
    }
}

/// Quantizes `blocks` blocks of `x` directly into signed pair-order `i8`
/// (`[even0..15, odd0..15]`), `scales[..blocks]`, and `bias_128[b] = 128 * sum(q_b)`,
/// matching [`quantize_activation_blocks`]'s `q8_pair` and `bias << 4` bit-for-bit.
pub fn quantize_i8_pair_bias_blocks(
    x: &[f32],
    blocks: usize,
    scales: &mut [f32],
    q8_pair: &mut [i8],
    bias_128: &mut [i32],
) {
    if blocks == 0 {
        return;
    }
    let n = blocks * BLOCK;
    assert!(scales.len() >= blocks, "scale buffer too short");
    assert!(q8_pair.len() >= n, "q8_pair buffer too short");
    assert!(bias_128.len() >= blocks, "bias_128 buffer too short");
    let f = cpu::features();
    let full = if f.avx2 {
        blocks.min(x.len() / BLOCK)
    } else {
        0
    };
    #[cfg(target_arch = "x86_64")]
    if full > 0 && f.avx2 {
        // SAFETY: avx2 was detected; `x` covers `full * 32` f32s, `q8_pair`
        // covers `full * 32` bytes, and `bias_128` covers `full` i32s.
        unsafe {
            avx2::quantize_i8_pair_bias_slice(
                &x[..full * BLOCK],
                &mut scales[..full],
                &mut q8_pair[..full * BLOCK],
                &mut bias_128[..full],
            )
        };
    }
    let mut q = [0i8; BLOCK];
    for b in full..blocks {
        let lo = (b * BLOCK).min(x.len());
        let hi = (b * BLOCK + BLOCK).min(x.len());
        scales[b] = quantize_block_scalar(&x[lo..hi], &mut q);
        let base = b * BLOCK;
        let mut sum = 0i32;
        for (i, &v) in q.iter().enumerate() {
            sum += i32::from(v);
            let pi = i / 2 + (i % 2) * 16;
            q8_pair[base + pi] = v;
        }
        bias_128[b] = sum << 7;
    }
}

/// Scalar reference: one block, `x` holding its first `x.len() <= 32`
/// elements and the rest read as zero. Returns the block scale.
pub fn quantize_block_scalar(x: &[f32], q: &mut [i8; BLOCK]) -> f32 {
    q.fill(0);
    let mut max_abs = 0.0f32;
    for &raw in x {
        let v = if raw < 0.0 { -raw } else { raw };
        if v > max_abs {
            max_abs = v;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let scale = max_abs / QUANT_ACT_MAX_ABS as f32;
    let inv = 1.0 / scale;
    for (i, &v) in x.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        let mut r = f64::from(v * inv).round();
        if r > f64::from(QUANT_ACT_MAX_ABS) {
            r = f64::from(QUANT_ACT_MAX_ABS);
        } else if r < f64::from(-QUANT_ACT_MAX_ABS) {
            r = f64::from(-QUANT_ACT_MAX_ABS);
        }
        q[i] = r as i8;
    }
    scale
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{BLOCK, QUANT_ACT_MAX_ABS, Writers};
    use core::arch::x86_64::*;

    // Free `#[inline(always)]` helper rather than a closure: closures inside a
    // `#[target_feature]` function do not inherit the caller's target features,
    // causing rustc to emit an out-of-line call + `vzeroupper` per 8 elements.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn quant_lane8(
        v: __m256,
        inv: __m256,
        sign: __m256,
        one: __m256,
        half: __m256,
        lim: __m256,
        neg_lim: __m256,
        zero: __m256,
    ) -> __m256i {
        // SAFETY: caller has AVX2.
        unsafe {
            let y = _mm256_mul_ps(v, inv);
            let t = _mm256_round_ps(y, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            let sgn = _mm256_or_ps(_mm256_and_ps(y, sign), one);
            let frac = _mm256_andnot_ps(sign, _mm256_sub_ps(y, t));
            let ge = _mm256_cmp_ps(frac, half, _CMP_GE_OQ);
            let mut r = _mm256_add_ps(t, _mm256_and_ps(ge, sgn));
            r = _mm256_max_ps(r, neg_lim);
            r = _mm256_min_ps(r, lim);
            let nonzero = _mm256_cmp_ps(v, zero, _CMP_NEQ_OQ);
            r = _mm256_and_ps(r, nonzero);
            _mm256_cvttps_epi32(r)
        }
    }

    #[inline(always)]
    unsafe fn quant_block_i32(x: *const f32) -> (f32, [__m256i; 4]) {
        // SAFETY: caller ensures 32 readable floats at `x` and AVX2.
        unsafe {
            let x0 = _mm256_loadu_ps(x);
            let x1 = _mm256_loadu_ps(x.add(8));
            let x2 = _mm256_loadu_ps(x.add(16));
            let x3 = _mm256_loadu_ps(x.add(24));
            let sign = _mm256_set1_ps(-0.0);
            let a0 = _mm256_andnot_ps(sign, x0);
            let a1 = _mm256_andnot_ps(sign, x1);
            let a2 = _mm256_andnot_ps(sign, x2);
            let a3 = _mm256_andnot_ps(sign, x3);
            let m = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), m);
            let mut max_abs = lanes[0];
            for &v in &lanes[1..] {
                if v > max_abs {
                    max_abs = v;
                }
            }
            let scale = _mm256_set1_ps(max_abs / QUANT_ACT_MAX_ABS as f32);
            let inv = _mm256_div_ps(_mm256_set1_ps(1.0), scale);
            let mut scale_lanes = [0.0f32; 8];
            _mm256_storeu_ps(scale_lanes.as_mut_ptr(), scale);
            let scale_out = scale_lanes[0];

            let one = _mm256_set1_ps(1.0);
            let half = _mm256_set1_ps(0.5);
            let lim = _mm256_set1_ps(QUANT_ACT_MAX_ABS as f32);
            let neg_lim = _mm256_set1_ps(-(QUANT_ACT_MAX_ABS as f32));
            let zero = _mm256_setzero_ps();

            (
                scale_out,
                [
                    quant_lane8(x0, inv, sign, one, half, lim, neg_lim, zero),
                    quant_lane8(x1, inv, sign, one, half, lim, neg_lim, zero),
                    quant_lane8(x2, inv, sign, one, half, lim, neg_lim, zero),
                    quant_lane8(x3, inv, sign, one, half, lim, neg_lim, zero),
                ],
            )
        }
    }

    #[inline(always)]
    unsafe fn pack_i16_halves([i0, i1, i2, i3]: [__m256i; 4]) -> (__m256i, __m256i) {
        // SAFETY: caller has AVX2.
        unsafe {
            let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            (p01, p23)
        }
    }

    #[inline(always)]
    unsafe fn pack_i8_elem(p01: __m256i, p23: __m256i) -> __m256i {
        // SAFETY: caller has AVX2.
        unsafe { _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8) }
    }

    #[inline(always)]
    unsafe fn pair_shuffle_mask() -> __m256i {
        // SAFETY: caller has AVX2.
        unsafe {
            _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1,
                3, 5, 7, 9, 11, 13, 15,
            )
        }
    }

    #[inline(always)]
    unsafe fn pack_i8_pair(elem: __m256i, shuf: __m256i) -> __m256i {
        // SAFETY: caller has AVX2.
        unsafe { _mm256_permute4x64_epi64(_mm256_shuffle_epi8(elem, shuf), 0xD8) }
    }

    #[inline(always)]
    unsafe fn sum_i32_x32([i0, i1, i2, i3]: [__m256i; 4]) -> i32 {
        // SAFETY: caller has AVX2.
        unsafe {
            let s = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
            _mm_cvtsi128_si32(s32)
        }
    }

    /// Quantizes `scales.len()` full 32-element blocks and writes whichever
    /// outputs are present in `w` directly from YMM registers.
    ///
    /// Mirrors `quantizeBlocksAVX2`'s per-block work: scale and reciprocal are
    /// the same two correctly rounded f32 divisions as the scalar path, the
    /// rounding is truncation plus the sign when the fraction is at least 0.5,
    /// and the clamp runs before conversion.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize_slice(x: &[f32], scales: &mut [f32], w: &mut Writers<'_>) {
        let q8_ptr = w.q8.as_deref_mut().map(<[i8]>::as_mut_ptr);
        let q32_ptr = w.q32.as_deref_mut().map(<[i32]>::as_mut_ptr);
        let q16_ptr = w.q16.as_deref_mut().map(<[i16]>::as_mut_ptr);
        let q16p_ptr = w.q16_pair.as_deref_mut().map(<[i16]>::as_mut_ptr);
        let q8p_ptr = w.q8_pair.as_deref_mut().map(<[i8]>::as_mut_ptr);
        let bias_ptr = w.bias.as_deref_mut().map(<[i32]>::as_mut_ptr);
        let need_pair = q8p_ptr.is_some() || q16p_ptr.is_some();
        let need_i8 = q8_ptr.is_some() || q32_ptr.is_some() || need_pair;
        let need_i16 = q16_ptr.is_some() || need_i8;

        // SAFETY: caller verified `x.len() == scales.len() * 32` and every
        // `Some` slice in `w` covers at least `scales.len()` blocks.
        unsafe {
            let shuf = pair_shuffle_mask();
            for (b, s) in scales.iter_mut().enumerate() {
                let (scale_out, parts) = quant_block_i32(x.as_ptr().add(b * BLOCK));
                *s = scale_out;
                if let Some(out) = bias_ptr {
                    *out.add(b) = sum_i32_x32(parts) << 3;
                }
                if !need_i16 {
                    continue;
                }
                let (p01, p23) = pack_i16_halves(parts);
                let base = b * BLOCK;
                if let Some(out) = q16_ptr {
                    _mm256_storeu_si256(out.add(base).cast::<__m256i>(), p01);
                    _mm256_storeu_si256(out.add(base + 16).cast::<__m256i>(), p23);
                }
                if !need_i8 {
                    continue;
                }
                let elem = pack_i8_elem(p01, p23);
                if let Some(out) = q8_ptr {
                    _mm256_storeu_si256(out.add(base).cast::<__m256i>(), elem);
                }
                if let Some(out) = q32_ptr {
                    // Little-endian x86_64: four consecutive i8 bytes equal the
                    // packed i32 layout in `write_block`.
                    _mm256_storeu_si256(out.add(b * 8).cast::<__m256i>(), elem);
                }
                if need_pair {
                    let pair = pack_i8_pair(elem, shuf);
                    if let Some(out) = q8p_ptr {
                        _mm256_storeu_si256(out.add(base).cast::<__m256i>(), pair);
                    }
                    if let Some(out) = q16p_ptr {
                        let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(pair));
                        let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(pair));
                        _mm256_storeu_si256(out.add(base).cast::<__m256i>(), lo);
                        _mm256_storeu_si256(out.add(base + 16).cast::<__m256i>(), hi);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_i8_pair_bias_slice(
        x: &[f32],
        scales: &mut [f32],
        q8_pair: &mut [i8],
        bias_128: &mut [i32],
    ) {
        // SAFETY: caller verified `scales.len() == bias_128.len()` and `scales.len() * 32 == x.len() == q8_pair.len()`.
        unsafe {
            let shuf = pair_shuffle_mask();
            for b in 0..scales.len() {
                let (scale_out, parts) = quant_block_i32(x.as_ptr().add(b * BLOCK));
                *scales.get_unchecked_mut(b) = scale_out;
                *bias_128.get_unchecked_mut(b) = sum_i32_x32(parts) << 7;
                let (p01, p23) = pack_i16_halves(parts);
                let elem = pack_i8_elem(p01, p23);
                let pair = pack_i8_pair(elem, shuf);
                _mm256_storeu_si256(q8_pair.as_mut_ptr().add(b * BLOCK).cast::<__m256i>(), pair);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{BLOCK, QUANT_ACT_MAX_ABS};
    use core::arch::aarch64::*;

    /// Quantizes one full 32-element block using NEON `frinta` (round half away
    /// from zero) and returns its scale.
    #[target_feature(enable = "neon")]
    pub unsafe fn quantize_block(x: &[f32], q: &mut [i8; BLOCK]) -> f32 {
        let x = &x[..BLOCK];
        // SAFETY: `x` is 32 f32s and `q` is 32 i8s.
        unsafe {
            let mut max_vec = vdupq_n_f32(0.0);
            for chunk in 0..8 {
                let v = vld1q_f32(x.as_ptr().add(chunk * 4));
                max_vec = vmaxq_f32(max_vec, vabsq_f32(v));
            }
            let max_abs = vmaxvq_f32(max_vec);
            if max_abs == 0.0 {
                q.fill(0);
                return 0.0;
            }
            let scale_out = max_abs / QUANT_ACT_MAX_ABS as f32;
            let inv = vdupq_n_f32(1.0 / scale_out);
            let lo = vdupq_n_f32(-(QUANT_ACT_MAX_ABS as f32));
            let hi = vdupq_n_f32(QUANT_ACT_MAX_ABS as f32);

            let quant4 = |offset: usize| -> int16x4_t {
                let v = vld1q_f32(x.as_ptr().add(offset));
                let scaled = vmulq_f32(v, inv);
                let clamped = vminq_f32(vmaxq_f32(vrndaq_f32(scaled), lo), hi);
                vqmovn_s32(vcvtq_s32_f32(clamped))
            };
            let p0 = vcombine_s16(quant4(0), quant4(4));
            let p1 = vcombine_s16(quant4(8), quant4(12));
            let p2 = vcombine_s16(quant4(16), quant4(20));
            let p3 = vcombine_s16(quant4(24), quant4(28));
            vst1q_s8(q.as_mut_ptr(), vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
            vst1q_s8(
                q.as_mut_ptr().add(16),
                vcombine_s8(vqmovn_s16(p2), vqmovn_s16(p3)),
            );
            scale_out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_rounds_half_away_from_zero() {
        let x = [0.5f32, 1.5, -0.5, -1.5, 2.49, -2.49, 0.0, -0.0];
        let mut q = [0i8; BLOCK];
        let scale = quantize_block_scalar(&x, &mut q);
        assert!(scale > 0.0);
        // maxAbs = 2.49 -> inv = 127/2.49, so every value saturates except 0s.
        assert_eq!(q[0], 26); // round(0.5 * 127/2.49) = round(25.5) = 26
        assert_eq!(q[2], -26);
        assert_eq!(q[6], 0);
        assert_eq!(q[7], 0);
    }

    #[test]
    fn zero_block_has_zero_scale_and_codes() {
        let x = [0.0f32; BLOCK];
        let mut scales = [1.0f32; 1];
        let mut q8 = [7i8; BLOCK];
        let mut bias = [9i32; 1];
        quantize_activation_blocks(
            &x,
            1,
            &mut scales,
            QuantOutputs {
                q8: Some(&mut q8),
                bias: Some(&mut bias),
                ..Default::default()
            },
        );
        assert_eq!(scales[0].to_bits(), 0.0f32.to_bits());
        assert!(q8.iter().all(|&v| v == 0));
        assert_eq!(bias[0], 0);
    }

    #[test]
    fn clamps_to_127_and_never_128() {
        let mut x = [0.0f32; BLOCK];
        x[0] = 1.0e30;
        x[1] = -1.0e30;
        x[2] = 1.0;
        let mut scales = [0.0f32; 1];
        let mut q8 = [0i8; BLOCK];
        let mut bias = [0i32; 1];
        quantize_activation_blocks(
            &x,
            1,
            &mut scales,
            QuantOutputs {
                q8: Some(&mut q8),
                bias: Some(&mut bias),
                ..Default::default()
            },
        );
        assert_eq!(q8[0], 127);
        assert_eq!(q8[1], -127);
        // 1.0 / (1e30/127) rounds to 0.
        assert_eq!(q8[2], 0);
        let sum: i32 = q8.iter().map(|&v| i32::from(v)).sum();
        assert_eq!(bias[0], sum << 3);
    }

    #[test]
    fn tail_block_reads_missing_elements_as_zero() {
        let x = [1.0f32, -2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut scales = [0.0f32; 2];
        let mut q8 = [1i8; 64];
        let mut q32 = [1i32; 16];
        let mut q16 = [1i16; 64];
        let mut q16p = [1i16; 64];
        let mut q8p = [1i8; 64];
        let mut bias = [1i32; 2];
        quantize_activation_blocks(
            &x,
            2,
            &mut scales,
            QuantOutputs {
                q8: Some(&mut q8),
                q32: Some(&mut q32),
                q16: Some(&mut q16),
                q16_pair: Some(&mut q16p),
                q8_pair: Some(&mut q8p),
                bias: Some(&mut bias),
            },
        );
        // Block 1 has no input: scale 0 and every output zeroed.
        assert_eq!(scales[1].to_bits(), 0.0f32.to_bits());
        assert!(q8[32..].iter().all(|&v| v == 0));
        assert!(q16[32..].iter().all(|&v| v == 0));
        assert_eq!(bias[1], 0);
        // q8/q16 are element order; pair order interleaves halves.
        for b in 0..2 {
            for i in 0..32 {
                let pi = i / 2 + (i % 2) * 16;
                assert_eq!(q16p[b * 32 + pi], i16::from(q8[b * 32 + i]));
                assert_eq!(q8p[b * 32 + pi], q8[b * 32 + i]);
            }
        }
    }

    #[test]
    fn avx2_matches_scalar_for_finite_inputs() {
        let f = cpu::features();
        if !f.avx2 {
            return;
        }
        let blocks = 7;
        let mut x = vec![0.0f32; blocks * BLOCK];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.317 - 3.0).sin() + (i as f32) * 0.0001;
        }
        // A zero block exercises the 0 * Inf masking.
        for v in x.iter_mut().take(BLOCK) {
            *v = 0.0;
        }
        let mut got = [0.0f32; 7];
        let mut got_q8 = vec![0i8; blocks * BLOCK];
        let mut got_q32 = vec![0i32; blocks * 8];
        let mut got_q16 = vec![0i16; blocks * BLOCK];
        let mut got_q16p = vec![0i16; blocks * BLOCK];
        let mut got_q8p = vec![0i8; blocks * BLOCK];
        let mut got_bias = vec![0i32; blocks];
        quantize_activation_blocks(
            &x,
            blocks,
            &mut got,
            QuantOutputs {
                q8: Some(&mut got_q8),
                q32: Some(&mut got_q32),
                q16: Some(&mut got_q16),
                q16_pair: Some(&mut got_q16p),
                q8_pair: Some(&mut got_q8p),
                bias: Some(&mut got_bias),
            },
        );
        let mut want_q8 = vec![0i8; blocks * BLOCK];
        let mut want_q32 = vec![0i32; blocks * 8];
        let mut want_q16 = vec![0i16; blocks * BLOCK];
        let mut want_q16p = vec![0i16; blocks * BLOCK];
        let mut want_q8p = vec![0i8; blocks * BLOCK];
        let mut want_bias = vec![0i32; blocks];
        let mut w = Writers {
            q8: Some(&mut want_q8),
            q32: Some(&mut want_q32),
            q16: Some(&mut want_q16),
            q16_pair: Some(&mut want_q16p),
            q8_pair: Some(&mut want_q8p),
            bias: Some(&mut want_bias),
        };
        for b in 0..blocks {
            let mut q = [0i8; BLOCK];
            let want = quantize_block_scalar(&x[b * BLOCK..(b + 1) * BLOCK], &mut q);
            write_block(&mut w, b, &q);
            assert_eq!(got[b].to_bits(), want.to_bits(), "scale block {b}");
        }
        assert_eq!(got_q8, want_q8, "q8 mismatch");
        assert_eq!(got_q32, want_q32, "q32 mismatch");
        assert_eq!(got_q16, want_q16, "q16 mismatch");
        assert_eq!(got_q16p, want_q16p, "q16_pair mismatch");
        assert_eq!(got_q8p, want_q8p, "q8_pair mismatch");
        assert_eq!(got_bias, want_bias, "bias mismatch");
    }

    #[test]
    fn i8_pair_bias_matches_quantize_activation_blocks() {
        let blocks = 5;
        let mut x = vec![0.0f32; blocks * BLOCK - 7];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.413 - 2.5).sin() * 12.0;
        }
        let mut want_scales = vec![0.0f32; blocks];
        let mut want_pair = vec![0i8; blocks * BLOCK];
        let mut want_bias = vec![0i32; blocks];
        quantize_activation_blocks(
            &x,
            blocks,
            &mut want_scales,
            QuantOutputs {
                q8_pair: Some(&mut want_pair),
                bias: Some(&mut want_bias),
                ..Default::default()
            },
        );
        let mut got_scales = vec![0.0f32; blocks];
        let mut got_i8 = vec![0i8; blocks * BLOCK];
        let mut got_bias_128 = vec![0i32; blocks];
        quantize_i8_pair_bias_blocks(&x, blocks, &mut got_scales, &mut got_i8, &mut got_bias_128);
        for b in 0..blocks {
            assert_eq!(
                got_scales[b].to_bits(),
                want_scales[b].to_bits(),
                "scale {b}"
            );
            assert_eq!(got_bias_128[b], want_bias[b] << 4, "bias_128 {b}");
        }
        assert_eq!(got_i8, want_pair);
    }
}
