//! Scalar and AVX2 kernels for native NVFP4 and MXFP8 expert rows.

use mantle_kernels::cpu;
use mcf::{E2M1_VALUES, e4m3_to_f32, e8m0_to_f32};

pub(crate) fn nvfp4_matvec_rows(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let features = cpu::features();
        if features.avx2 && features.fma {
            // SAFETY: runtime check confirmed AVX2 and FMA support.
            unsafe { nvfp4_matvec_rows_avx2(dst, codes, scales, factor, cols, x) };
            return;
        }
    }
    nvfp4_matvec_rows_scalar(dst, codes, scales, factor, cols, x);
}

pub(crate) fn nvfp4_matvec_rows_scalar(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    for (r, out) in dst.iter_mut().enumerate() {
        let prow = &codes[r * packed_cols..(r + 1) * packed_cols];
        let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
        let mut row_sum = 0.0f32;
        for (b, &scale_byte) in srow.iter().enumerate() {
            let scale = e4m3_to_f32(scale_byte) * factor;
            let pblock = &prow[b * 8..(b + 1) * 8];
            let xblock = &x[b * 16..(b + 1) * 16];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for j in 0..4 {
                let b0 = pblock[j * 2];
                let b1 = pblock[j * 2 + 1];
                s0 += E2M1_VALUES[usize::from(b0 & 0x0F)] * xblock[j * 4]
                    + E2M1_VALUES[usize::from(b0 >> 4)] * xblock[j * 4 + 1];
                s1 += E2M1_VALUES[usize::from(b1 & 0x0F)] * xblock[j * 4 + 2]
                    + E2M1_VALUES[usize::from(b1 >> 4)] * xblock[j * 4 + 3];
            }
            row_sum += scale * (s0 + s1);
        }
        *out = row_sum;
    }
}

pub(crate) fn mxfp8_matvec_rows(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    cols: usize,
    x: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let features = cpu::features();
        if features.avx2 && features.fma {
            // SAFETY: runtime check confirmed AVX2 and FMA support.
            unsafe { mxfp8_matvec_rows_avx2(dst, codes, scales, cols, x) };
            return;
        }
    }
    mxfp8_matvec_rows_scalar(dst, codes, scales, cols, x);
}

pub(crate) fn mxfp8_matvec_rows_scalar(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    cols: usize,
    x: &[f32],
) {
    let scale_cols = cols / 32;
    for (r, out) in dst.iter_mut().enumerate() {
        let prow = &codes[r * cols..(r + 1) * cols];
        let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
        let mut row_sum = 0.0f32;
        for (b, &scale_byte) in srow.iter().enumerate() {
            let scale = e8m0_to_f32(scale_byte);
            let pblock = &prow[b * 32..(b + 1) * 32];
            let xblock = &x[b * 32..(b + 1) * 32];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for j in (0..32).step_by(4) {
                s0 += e4m3_to_f32(pblock[j]) * xblock[j];
                s1 += e4m3_to_f32(pblock[j + 1]) * xblock[j + 1];
                s2 += e4m3_to_f32(pblock[j + 2]) * xblock[j + 2];
                s3 += e4m3_to_f32(pblock[j + 3]) * xblock[j + 3];
            }
            row_sum += scale * ((s0 + s1) + (s2 + s3));
        }
        *out = row_sum;
    }
}

/// Horizontal sum of eight f32 lanes, reduced the way [`mantle_ops::dot`] reduces.
///
/// # Safety
///
/// Requires AVX2 and FMA, which every caller's `target_feature` already states.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    // SAFETY: AVX2 is active on this function.
    unsafe { mantle_ops::hsum_avx2(v) }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Nvfp4ConstsAvx2 {
    /// Exact `2 * E2M1_VALUES[0..16]` signed integers so `pshufb` decodes all 16
    /// nibbles in natural element order and callers fold `0.5` into `factor`.
    lut_x2: std::arch::x86_64::__m128i,
    mask_0f: std::arch::x86_64::__m128i,
}

#[cfg(target_arch = "x86_64")]
impl Nvfp4ConstsAvx2 {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            lut_x2: _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12),
            mask_0f: _mm_set1_epi8(0x0F),
        }
    }

    /// Decodes 8 packed NVFP4 bytes into 16 contiguous `2 * w` floats `(w[0..8], w[8..16])`
    /// for batched `nvfp4_matmat_tile_avx2`, where each weight block is shared across `T` tokens.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_16_x2(
        &self,
        p_ptr: *const u8,
    ) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `p_ptr` reads 8 valid bytes under AVX2+FMA.
        unsafe {
            let raw = _mm_loadl_epi64(p_ptr.cast::<__m128i>());
            let hi = _mm_srli_epi16(raw, 4);
            let nibbles = _mm_and_si128(_mm_unpacklo_epi8(raw, hi), self.mask_0f);
            let vals_i8 = _mm_shuffle_epi8(self.lut_x2, nibbles);
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals_i8));
            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(vals_i8)));
            (w0, w1)
        }
    }

    /// Decodes 8 packed NVFP4 bytes into `(2 * w_even[0..8], 2 * w_odd[0..8])`
    /// without `vpunpcklbw` or `vpsrldq`, cutting port-5 shuffles in half when
    /// the caller deinterleaves `x[0..16]` in registers across 4 rows.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_16_even_odd_x2(
        &self,
        p_ptr: *const u8,
    ) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `p_ptr` reads 8 valid bytes under AVX2+FMA.
        unsafe {
            let raw = _mm_loadl_epi64(p_ptr.cast::<__m128i>());
            let lo = _mm_and_si128(raw, self.mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), self.mask_0f);
            let ev_i8 = _mm_shuffle_epi8(self.lut_x2, lo);
            let od_i8 = _mm_shuffle_epi8(self.lut_x2, hi);
            let w_ev = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ev_i8));
            let w_od = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(od_i8));
            (w_ev, w_od)
        }
    }
}

/// Deinterleaves 16 contiguous `f32` values into `(evens[0..8], odds[0..8])`
/// purely in YMM registers so 4-row matvec reuses them with zero memory traffic.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn deinterleave_16_reg(
    x_ptr: *const f32,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `x_ptr` reads 16 valid `f32` values under AVX2+FMA.
    unsafe {
        let x0 = _mm256_loadu_ps(x_ptr);
        let x1 = _mm256_loadu_ps(x_ptr.add(8));
        let ev = _mm256_castpd_ps(_mm256_permute4x64_pd(
            _mm256_castps_pd(_mm256_shuffle_ps(x0, x1, 0x88)),
            0xD8,
        ));
        let od = _mm256_castpd_ps(_mm256_permute4x64_pd(
            _mm256_castps_pd(_mm256_shuffle_ps(x0, x1, 0xDD)),
            0xD8,
        ));
        (ev, od)
    }
}

/// 4-row register-blocked AVX2 FMA kernel for NVFP4 matvec using in-register
/// activation deinterleaving, `pshufb(2 * E2M1)` decode, and hoisted `0.5 * factor`
/// so per-block E4M3 scales broadcast directly from the L1 LUT without port-5 stalls.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn nvfp4_matvec_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    cols: usize,
    x: &[f32],
) {
    use std::arch::x86_64::*;
    let rows = dst.len();
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    assert!(cols.is_multiple_of(16), "nvfp4 requires cols % 16 == 0");
    assert!(codes.len() >= rows * packed_cols);
    assert!(scales.len() >= rows * scale_cols);
    assert!(x.len() >= cols);
    // SAFETY: AVX2+FMA are active on this function.
    let c = unsafe { Nvfp4ConstsAvx2::new() };
    let half_factor = 0.5 * factor;
    let cp = codes.as_ptr();
    let sp = scales.as_ptr();
    let xp = x.as_ptr();

    let mut r = 0usize;
    while r + 4 <= rows {
        // SAFETY: `r + 4 <= rows`, `b * 8 + 8 <= packed_cols`, `b * 16 + 16 <= cols`.
        unsafe {
            let p0 = cp.add(r * packed_cols);
            let p1 = cp.add((r + 1) * packed_cols);
            let p2 = cp.add((r + 2) * packed_cols);
            let p3 = cp.add((r + 3) * packed_cols);
            let s0 = sp.add(r * scale_cols);
            let s1 = sp.add((r + 1) * scale_cols);
            let s2 = sp.add((r + 2) * scale_cols);
            let s3 = sp.add((r + 3) * scale_cols);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            for b in 0..scale_cols {
                let p_off = b * 8;
                let (x_ev, x_od) = deinterleave_16_reg(xp.add(b * 16));

                let (w0_ev, w0_od) = c.decode_16_even_odd_x2(p0.add(p_off));
                let sc0 = _mm256_set1_ps(e4m3_to_f32(*s0.add(b)));
                acc0 = _mm256_fmadd_ps(
                    sc0,
                    _mm256_fmadd_ps(w0_ev, x_ev, _mm256_mul_ps(w0_od, x_od)),
                    acc0,
                );

                let (w1_ev, w1_od) = c.decode_16_even_odd_x2(p1.add(p_off));
                let sc1 = _mm256_set1_ps(e4m3_to_f32(*s1.add(b)));
                acc1 = _mm256_fmadd_ps(
                    sc1,
                    _mm256_fmadd_ps(w1_ev, x_ev, _mm256_mul_ps(w1_od, x_od)),
                    acc1,
                );

                let (w2_ev, w2_od) = c.decode_16_even_odd_x2(p2.add(p_off));
                let sc2 = _mm256_set1_ps(e4m3_to_f32(*s2.add(b)));
                acc2 = _mm256_fmadd_ps(
                    sc2,
                    _mm256_fmadd_ps(w2_ev, x_ev, _mm256_mul_ps(w2_od, x_od)),
                    acc2,
                );

                let (w3_ev, w3_od) = c.decode_16_even_odd_x2(p3.add(p_off));
                let sc3 = _mm256_set1_ps(e4m3_to_f32(*s3.add(b)));
                acc3 = _mm256_fmadd_ps(
                    sc3,
                    _mm256_fmadd_ps(w3_ev, x_ev, _mm256_mul_ps(w3_od, x_od)),
                    acc3,
                );
            }
            dst[r] = hsum_avx2(acc0) * half_factor;
            dst[r + 1] = hsum_avx2(acc1) * half_factor;
            dst[r + 2] = hsum_avx2(acc2) * half_factor;
            dst[r + 3] = hsum_avx2(acc3) * half_factor;
        }
        r += 4;
    }

    while r < rows {
        // SAFETY: `r < rows` and bounds checked above.
        unsafe {
            let prow = cp.add(r * packed_cols);
            let srow = sp.add(r * scale_cols);
            let mut row_acc = _mm256_setzero_ps();
            for b in 0..scale_cols {
                let p_off = b * 8;
                let sc = _mm256_set1_ps(e4m3_to_f32(*srow.add(b)));
                let (w_ev, w_od) = c.decode_16_even_odd_x2(prow.add(p_off));
                let (x_ev, x_od) = deinterleave_16_reg(xp.add(b * 16));
                let dot = _mm256_fmadd_ps(w_ev, x_ev, _mm256_mul_ps(w_od, x_od));
                row_acc = _mm256_fmadd_ps(sc, dot, row_acc);
            }
            dst[r] = hsum_avx2(row_acc) * half_factor;
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn nvfp4_matmat_tile_avx2<const T: usize>(
    c: &Nvfp4ConstsAvx2,
    dst: *mut f32,
    codes: *const u8,
    scales: *const u8,
    half_factor: f32,
    rows_out: usize,
    packed_cols: usize,
    scale_cols: usize,
    x_ptrs: [*const f32; T],
) {
    use std::arch::x86_64::*;
    for r in 0..rows_out {
        // SAFETY: caller validated bounds for `rows_out`, `packed_cols`, `scale_cols`, and `x_ptrs`.
        unsafe {
            let prow = codes.add(r * packed_cols);
            let srow = scales.add(r * scale_cols);
            let mut acc = [_mm256_setzero_ps(); T];
            for b in 0..scale_cols {
                let scale = _mm256_set1_ps(e4m3_to_f32(*srow.add(b)));
                let (w_a, w_b) = c.decode_16_x2(prow.add(b * 8));
                let ws_a = _mm256_mul_ps(w_a, scale);
                let ws_b = _mm256_mul_ps(w_b, scale);
                let x_off = b * 16;
                for t in 0..T {
                    let x0 = _mm256_loadu_ps(x_ptrs[t].add(x_off));
                    let x1 = _mm256_loadu_ps(x_ptrs[t].add(x_off + 8));
                    acc[t] = _mm256_fmadd_ps(ws_a, x0, _mm256_fmadd_ps(ws_b, x1, acc[t]));
                }
            }
            for (t, acc_t) in acc.into_iter().enumerate() {
                *dst.add(t * rows_out + r) = hsum_avx2(acc_t) * half_factor;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn nvfp4_matmat_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    rows_out: usize,
    cols: usize,
    x: &[f32],
    n_tok: usize,
) {
    assert!(cols.is_multiple_of(16), "nvfp4 requires cols % 16 == 0");
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    assert!(dst.len() >= n_tok * rows_out);
    assert!(codes.len() >= rows_out * packed_cols);
    assert!(scales.len() >= rows_out * scale_cols);
    assert!(x.len() >= n_tok * cols);

    // SAFETY: AVX2+FMA active.
    let c = unsafe { Nvfp4ConstsAvx2::new() };
    let half_factor = 0.5 * factor;
    let mut t0 = 0usize;
    while t0 + 4 <= n_tok {
        // SAFETY: `t0 + 4 <= n_tok` and bounds asserted above.
        unsafe {
            let x_ptrs = [
                x.as_ptr().add(t0 * cols),
                x.as_ptr().add((t0 + 1) * cols),
                x.as_ptr().add((t0 + 2) * cols),
                x.as_ptr().add((t0 + 3) * cols),
            ];
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                half_factor,
                rows_out,
                packed_cols,
                scale_cols,
                x_ptrs,
            );
        }
        t0 += 4;
    }
    if t0 + 2 <= n_tok {
        // SAFETY: `t0 + 2 <= n_tok` and bounds asserted above.
        unsafe {
            let x_ptrs = [x.as_ptr().add(t0 * cols), x.as_ptr().add((t0 + 1) * cols)];
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                half_factor,
                rows_out,
                packed_cols,
                scale_cols,
                x_ptrs,
            );
        }
        t0 += 2;
    }
    if t0 < n_tok {
        // SAFETY: `t0 < n_tok` and bounds asserted above.
        unsafe {
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                half_factor,
                rows_out,
                packed_cols,
                scale_cols,
                [x.as_ptr().add(t0 * cols)],
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct E4m3ConstsAvx2 {
    mask_sign: std::arch::x86_64::__m256i,
    mask_abs: std::arch::x86_64::__m256i,
    exp_bias: std::arch::x86_64::__m256i,
    sub_thresh: std::arch::x86_64::__m256i,
    nan_code: std::arch::x86_64::__m256i,
    sub_scale: std::arch::x86_64::__m256,
    nan_val: std::arch::x86_64::__m256,
}

#[cfg(target_arch = "x86_64")]
impl E4m3ConstsAvx2 {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            mask_sign: _mm256_set1_epi32(0x80),
            mask_abs: _mm256_set1_epi32(0x7F),
            exp_bias: _mm256_set1_epi32(120 << 23),
            sub_thresh: _mm256_set1_epi32(8),
            nan_code: _mm256_set1_epi32(0x7F),
            sub_scale: _mm256_set1_ps(1.0 / 512.0),
            nan_val: _mm256_set1_ps(f32::NAN),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_8(&self, p_ptr: *const u8) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `p_ptr` reads 8 valid bytes under AVX2+FMA.
        unsafe {
            let bytes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p_ptr.cast()));
            let sign = _mm256_slli_epi32(_mm256_and_si256(bytes, self.mask_sign), 24);
            let abs = _mm256_and_si256(bytes, self.mask_abs);
            let norm_bits = _mm256_add_epi32(_mm256_slli_epi32(abs, 20), self.exp_bias);
            let sub_f = _mm256_mul_ps(_mm256_cvtepi32_ps(abs), self.sub_scale);
            let is_sub = _mm256_cmpgt_epi32(self.sub_thresh, abs);
            let mut mag_f = _mm256_blendv_ps(
                _mm256_castsi256_ps(norm_bits),
                sub_f,
                _mm256_castsi256_ps(is_sub),
            );
            let is_nan = _mm256_cmpeq_epi32(abs, self.nan_code);
            mag_f = _mm256_blendv_ps(mag_f, self.nan_val, _mm256_castsi256_ps(is_nan));
            _mm256_or_ps(mag_f, _mm256_castsi256_ps(sign))
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn mxfp8_matvec_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    cols: usize,
    x: &[f32],
) {
    use std::arch::x86_64::*;
    let scale_cols = cols / 32;
    // SAFETY: AVX2+FMA active on this function.
    let c = unsafe { E4m3ConstsAvx2::new() };

    for (r, out) in dst.iter_mut().enumerate() {
        let prow = &codes[r * cols..(r + 1) * cols];
        let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
        let mut row_acc = _mm256_setzero_ps();
        for (b, &scale_byte) in srow.iter().enumerate() {
            let scale = _mm256_set1_ps(e8m0_to_f32(scale_byte));
            let mut block_acc = _mm256_setzero_ps();
            for chunk in 0..4 {
                let off = b * 32 + chunk * 8;
                // SAFETY: `off + 8 <= cols`.
                unsafe {
                    let w = c.decode_8(prow.as_ptr().add(off));
                    let xv = _mm256_loadu_ps(x.as_ptr().add(off));
                    block_acc = _mm256_fmadd_ps(w, xv, block_acc);
                }
            }
            row_acc = _mm256_fmadd_ps(scale, block_acc, row_acc);
        }
        // SAFETY: `hsum_avx2` requires AVX2+FMA, active on this function.
        *out = unsafe { hsum_avx2(row_acc) };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mxfp8_matmat_tile_avx2<const T: usize>(
    c: &E4m3ConstsAvx2,
    dst: *mut f32,
    codes: *const u8,
    scales: *const u8,
    rows_out: usize,
    cols: usize,
    scale_cols: usize,
    x_ptrs: [*const f32; T],
) {
    use std::arch::x86_64::*;
    for r in 0..rows_out {
        // SAFETY: caller validated bounds for `rows_out`, `cols`, `scale_cols`, and `x_ptrs`.
        unsafe {
            let prow = codes.add(r * cols);
            let srow = scales.add(r * scale_cols);
            let mut acc = [_mm256_setzero_ps(); T];
            for b in 0..scale_cols {
                let scale = _mm256_set1_ps(e8m0_to_f32(*srow.add(b)));
                for chunk in 0..4 {
                    let off = b * 32 + chunk * 8;
                    let w = c.decode_8(prow.add(off));
                    let ws = _mm256_mul_ps(w, scale);
                    for t in 0..T {
                        let xv = _mm256_loadu_ps(x_ptrs[t].add(off));
                        acc[t] = _mm256_fmadd_ps(ws, xv, acc[t]);
                    }
                }
            }
            for (t, acc_t) in acc.into_iter().enumerate() {
                *dst.add(t * rows_out + r) = hsum_avx2(acc_t);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn mxfp8_matmat_rows_avx2(
    dst: &mut [f32],
    codes: &[u8],
    scales: &[u8],
    rows_out: usize,
    cols: usize,
    x: &[f32],
    n_tok: usize,
) {
    assert!(cols.is_multiple_of(32), "mxfp8 requires cols % 32 == 0");
    let scale_cols = cols / 32;
    assert!(dst.len() >= n_tok * rows_out);
    assert!(codes.len() >= rows_out * cols);
    assert!(scales.len() >= rows_out * scale_cols);
    assert!(x.len() >= n_tok * cols);

    // SAFETY: AVX2+FMA active on this function.
    let c = unsafe { E4m3ConstsAvx2::new() };
    let mut t0 = 0usize;
    while t0 + 4 <= n_tok {
        // SAFETY: `t0 + 4 <= n_tok` and bounds asserted above.
        unsafe {
            mxfp8_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                rows_out,
                cols,
                scale_cols,
                [
                    x.as_ptr().add(t0 * cols),
                    x.as_ptr().add((t0 + 1) * cols),
                    x.as_ptr().add((t0 + 2) * cols),
                    x.as_ptr().add((t0 + 3) * cols),
                ],
            );
        }
        t0 += 4;
    }
    if t0 + 2 <= n_tok {
        // SAFETY: `t0 + 2 <= n_tok` and bounds asserted above.
        unsafe {
            mxfp8_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                rows_out,
                cols,
                scale_cols,
                [x.as_ptr().add(t0 * cols), x.as_ptr().add((t0 + 1) * cols)],
            );
        }
        t0 += 2;
    }
    if t0 < n_tok {
        // SAFETY: `t0 < n_tok` and bounds asserted above.
        unsafe {
            mxfp8_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                rows_out,
                cols,
                scale_cols,
                [x.as_ptr().add(t0 * cols)],
            );
        }
    }
}
