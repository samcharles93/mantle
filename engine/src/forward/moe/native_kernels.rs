//! Scalar and AVX2 kernels for native NVFP4 and MXFP8 expert rows.

use super::NVFP4_X_SCRATCH;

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
    mag: std::arch::x86_64::__m256,
    mask_lo: std::arch::x86_64::__m256i,
    mask_low3: std::arch::x86_64::__m256i,
    mask_sign: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl Nvfp4ConstsAvx2 {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            mag: _mm256_setr_ps(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
            mask_lo: _mm256_set1_epi32(0x0F),
            mask_low3: _mm256_set1_epi32(0x07),
            mask_sign: _mm256_set1_epi32(0x08),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_16(
        &self,
        p_ptr: *const u8,
    ) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `p_ptr` reads 8 valid bytes under AVX2+FMA.
        unsafe {
            let bytes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p_ptr.cast::<__m128i>()));
            let lo_codes = _mm256_and_si256(bytes, self.mask_lo);
            let hi_codes = _mm256_srli_epi32(bytes, 4);

            let lo_mag =
                _mm256_permutevar8x32_ps(self.mag, _mm256_and_si256(lo_codes, self.mask_low3));
            let lo_sgn = _mm256_slli_epi32(_mm256_and_si256(lo_codes, self.mask_sign), 28);
            let w_lo = _mm256_xor_ps(lo_mag, _mm256_castsi256_ps(lo_sgn));

            let hi_mag =
                _mm256_permutevar8x32_ps(self.mag, _mm256_and_si256(hi_codes, self.mask_low3));
            let hi_sgn = _mm256_slli_epi32(_mm256_and_si256(hi_codes, self.mask_sign), 28);
            let w_hi = _mm256_xor_ps(hi_mag, _mm256_castsi256_ps(hi_sgn));
            (w_lo, w_hi)
        }
    }
}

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
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    // SAFETY: AVX2+FMA are active on this function.
    let c = unsafe { Nvfp4ConstsAvx2::new() };
    let half = cols / 2;

    // `x` is read once per weight row, and NVFP4 interleaves the even and odd
    // columns into one accumulator pair, so the deinterleave is hoisted out of
    // the row loop: four shuffles per row become four per call.
    NVFP4_X_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < cols {
            buf.resize(cols, 0.0);
        }
        let (x_even, x_odd) = buf.split_at_mut(half);
        // SAFETY: AVX2 and FMA are active on this function, and
        // `deinterleave_x` reads `cols` and writes `half` values into each half.
        unsafe { deinterleave_x(&x[..cols], x_even, x_odd) };

        for (r, out) in dst.iter_mut().enumerate() {
            let prow = &codes[r * packed_cols..(r + 1) * packed_cols];
            let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
            let mut row_acc = _mm256_setzero_ps();
            for (b, &scale_byte) in srow.iter().enumerate() {
                let scale = _mm256_set1_ps(e4m3_to_f32(scale_byte) * factor);
                // SAFETY: `b * 8 + 8 <= packed_cols` and `b * 8 + 8 <= half`.
                unsafe {
                    let (w_lo, w_hi) = c.decode_16(prow.as_ptr().add(b * 8));
                    let ev = _mm256_loadu_ps(x_even.as_ptr().add(b * 8));
                    let od = _mm256_loadu_ps(x_odd.as_ptr().add(b * 8));

                    let dot = _mm256_fmadd_ps(w_lo, ev, _mm256_mul_ps(w_hi, od));
                    row_acc = _mm256_fmadd_ps(scale, dot, row_acc);
                }
            }
            // SAFETY: `hsum_avx2` requires AVX2+FMA, active on this function.
            *out = unsafe { hsum_avx2(row_acc) };
        }
    });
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
    factor: f32,
    rows_out: usize,
    packed_cols: usize,
    scale_cols: usize,
    ev_ptrs: [*const f32; T],
    od_ptrs: [*const f32; T],
) {
    use std::arch::x86_64::*;
    for r in 0..rows_out {
        // SAFETY: caller validated bounds for `rows_out`, `packed_cols`, `scale_cols`, and `ev_ptrs`/`od_ptrs`.
        unsafe {
            let prow = codes.add(r * packed_cols);
            let srow = scales.add(r * scale_cols);
            let mut acc = [_mm256_setzero_ps(); T];
            for b in 0..scale_cols {
                let scale = _mm256_set1_ps(e4m3_to_f32(*srow.add(b)) * factor);
                let (w_lo, w_hi) = c.decode_16(prow.add(b * 8));
                let ws_lo = _mm256_mul_ps(w_lo, scale);
                let ws_hi = _mm256_mul_ps(w_hi, scale);
                let off = b * 8;
                for t in 0..T {
                    let ev = _mm256_loadu_ps(ev_ptrs[t].add(off));
                    let od = _mm256_loadu_ps(od_ptrs[t].add(off));
                    acc[t] = _mm256_fmadd_ps(ws_lo, ev, _mm256_fmadd_ps(ws_hi, od, acc[t]));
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
    x_even: &mut [f32],
    x_odd: &mut [f32],
) {
    assert!(cols.is_multiple_of(16), "nvfp4 requires cols % 16 == 0");
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    let half = cols / 2;
    assert!(dst.len() >= n_tok * rows_out);
    assert!(codes.len() >= rows_out * packed_cols);
    assert!(scales.len() >= rows_out * scale_cols);
    assert!(x.len() >= n_tok * cols);
    assert!(x_even.len() >= n_tok * half && x_odd.len() >= n_tok * half);

    for slot in 0..n_tok {
        // SAFETY: AVX2+FMA active and bounds asserted above.
        unsafe {
            deinterleave_x(
                &x[slot * cols..(slot + 1) * cols],
                &mut x_even[slot * half..(slot + 1) * half],
                &mut x_odd[slot * half..(slot + 1) * half],
            );
        }
    }
    // SAFETY: AVX2+FMA active.
    let c = unsafe { Nvfp4ConstsAvx2::new() };
    let mut t0 = 0usize;
    while t0 + 4 <= n_tok {
        // SAFETY: `t0 + 4 <= n_tok` and bounds asserted above.
        unsafe {
            let ev = [
                x_even.as_ptr().add(t0 * half),
                x_even.as_ptr().add((t0 + 1) * half),
                x_even.as_ptr().add((t0 + 2) * half),
                x_even.as_ptr().add((t0 + 3) * half),
            ];
            let od = [
                x_odd.as_ptr().add(t0 * half),
                x_odd.as_ptr().add((t0 + 1) * half),
                x_odd.as_ptr().add((t0 + 2) * half),
                x_odd.as_ptr().add((t0 + 3) * half),
            ];
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                factor,
                rows_out,
                packed_cols,
                scale_cols,
                ev,
                od,
            );
        }
        t0 += 4;
    }
    if t0 + 2 <= n_tok {
        // SAFETY: `t0 + 2 <= n_tok` and bounds asserted above.
        unsafe {
            let ev = [
                x_even.as_ptr().add(t0 * half),
                x_even.as_ptr().add((t0 + 1) * half),
            ];
            let od = [
                x_odd.as_ptr().add(t0 * half),
                x_odd.as_ptr().add((t0 + 1) * half),
            ];
            nvfp4_matmat_tile_avx2(
                &c,
                dst.as_mut_ptr().add(t0 * rows_out),
                codes.as_ptr(),
                scales.as_ptr(),
                factor,
                rows_out,
                packed_cols,
                scale_cols,
                ev,
                od,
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
                factor,
                rows_out,
                packed_cols,
                scale_cols,
                [x_even.as_ptr().add(t0 * half)],
                [x_odd.as_ptr().add(t0 * half)],
            );
        }
    }
}

/// Splits `cols` activations into the even and odd column halves the NVFP4
/// accumulator pair consumes, eight at a time.
///
/// # Safety
///
/// Requires AVX2. `even` and `odd` must each hold `cols / 2` values and `x` must
/// hold `cols`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn deinterleave_x(x: &[f32], even: &mut [f32], odd: &mut [f32]) {
    use std::arch::x86_64::*;
    let half = even.len();
    let mut i = 0usize;
    while i + 8 <= half {
        // SAFETY: `2 * i + 16 <= 2 * half` and `i + 8 <= half`.
        unsafe {
            let x0 = _mm256_loadu_ps(x.as_ptr().add(2 * i));
            let x1 = _mm256_loadu_ps(x.as_ptr().add(2 * i + 8));
            let ev = _mm256_castpd_ps(_mm256_permute4x64_pd(
                _mm256_castps_pd(_mm256_shuffle_ps(x0, x1, 0x88)),
                0xD8,
            ));
            let od = _mm256_castpd_ps(_mm256_permute4x64_pd(
                _mm256_castps_pd(_mm256_shuffle_ps(x0, x1, 0xDD)),
                0xD8,
            ));
            _mm256_storeu_ps(even.as_mut_ptr().add(i), ev);
            _mm256_storeu_ps(odd.as_mut_ptr().add(i), od);
        }
        i += 8;
    }
    while i < half {
        even[i] = x[2 * i];
        odd[i] = x[2 * i + 1];
        i += 1;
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
