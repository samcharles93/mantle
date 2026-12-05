//! Batched BF16 GEMM, ported from `MatMatBF16` (`matmat_bf16.go`).
//!
//! Each weight row is widened to f32 once per batch and reused for every
//! activation row. The arithmetic order is preserved exactly:
//!
//! - weight rows that Go processes in pairs keep one eight-lane FMA
//!   accumulator per output, fed in column order. Go's `matMat2x4BF16` holds
//!   two weight rows by four activation rows; this port tiles the same rows
//!   three at a time (3x4, twelve accumulators), with a 2x4 or 1x4 tile for
//!   what is left of the paired region. The tile width only changes which
//!   independent outputs share a pass, never an output's operations;
//! - each accumulator's lanes are summed left to right;
//! - columns past the last full eight-wide chunk are added scalar, in order;
//! - a trailing odd weight row uses `dotBF16Row`'s two accumulators, which are
//!   added lane-wise and then summed left to right.
//!
//! That is what makes the output bit-identical to Go.

use crate::cpu;
use crate::parallel;
use rayon::prelude::*;

/// Largest activation batch `MatMatBF16` accepts, matching
/// `smallBatchMaxRows` in the Go code.
pub const SMALL_BATCH_MAX_ROWS: usize = 16;

/// A BF16 weight matrix. `raw` holds little-endian BF16 bit patterns with
/// `stride` elements between row starts.
#[derive(Clone, Copy, Debug)]
pub struct Bf16Mat<'a> {
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub raw: &'a [u8],
}

#[inline(always)]
fn bf16_at(raw: &[u8], index: usize) -> f32 {
    let lo = raw[2 * index] as u16;
    let hi = raw[2 * index + 1] as u16;
    f32::from_bits(u32::from(lo | (hi << 8)) << 16)
}

#[inline(always)]
fn hsum8(v: &[f32; 8]) -> f32 {
    v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]
}

/// `dst[r * w.rows + i] = dot(w row i, x[r * w.cols ..])` for every activation
/// row `r` in `[0, n)`. Parallel over weight rows, like Go's pool.
///
/// # Panics
///
/// Matches Go's contract: panics with `"matmat: batch size out of range"` when
/// `n > 16`, `"matmat shape mismatch"` when `dst` or `x` is too short, and a
/// weight-buffer panic when `raw` cannot hold every row. Also panics when
/// `stride < cols`.
pub fn matmat_bf16(dst: &mut [f32], w: &Bf16Mat<'_>, x: &[f32], n: usize) {
    matmat_bf16_impl(dst, w, x, n, false)
}

/// Serial form of [`matmat_bf16`]; identical results.
pub fn matmat_bf16_serial(dst: &mut [f32], w: &Bf16Mat<'_>, x: &[f32], n: usize) {
    matmat_bf16_impl(dst, w, x, n, true)
}

fn validate(dst: &[f32], w: &Bf16Mat<'_>, x: &[f32], n: usize) {
    if w.rows == 0 || w.cols == 0 || n == 0 {
        return;
    }
    assert!(n <= SMALL_BATCH_MAX_ROWS, "matmat: batch size out of range");
    assert!(
        dst.len() >= n * w.rows && x.len() >= n * w.cols,
        "matmat shape mismatch"
    );
    assert!(w.stride >= w.cols, "matmat: stride shorter than cols");
    let needed = (w.rows - 1)
        .checked_mul(w.stride)
        .and_then(|v| v.checked_add(w.cols))
        .and_then(|v| v.checked_mul(2))
        .unwrap_or_else(|| panic!("matmat: weight buffer too small"));
    assert!(
        w.raw.len() >= needed,
        "matmat: weight buffer too small: {} bytes, need {needed}",
        w.raw.len(),
    );
}

fn matmat_bf16_impl(dst: &mut [f32], w: &Bf16Mat<'_>, x: &[f32], n: usize, serial: bool) {
    if w.rows == 0 || w.cols == 0 || n == 0 {
        return;
    }
    validate(dst, w, x, n);
    let xp = pack_activation_groups(x, n, w.cols);
    let avx2 = cpu::features().avx2 && cpu::features().fma;

    if !avx2 {
        // Go's fallback when the raw bytes cannot be viewed as uint16 or AVX2
        // is unavailable: one matvec per activation row.
        matmat_bf16_go_fallback(dst, w, x, n);
        return;
    }

    if serial {
        range(dst, w.rows, 0, w, x, &xp, n, 0, w.rows);
        return;
    }
    parallel::init();
    let workers = rayon::current_num_threads().max(1).min(w.rows.div_ceil(2));
    if workers <= 1 {
        range(dst, w.rows, 0, w, x, &xp, n, 0, w.rows);
        return;
    }
    // Go keeps chunk boundaries even so every worker runs the two-row kernel.
    let mut chunk = w.rows.div_ceil(workers);
    chunk += chunk & 1;
    let ranges: Vec<(usize, usize)> = (0..w.rows)
        .step_by(chunk)
        .map(|rs| (rs, (rs + chunk).min(w.rows)))
        .collect();
    let parts: Vec<Vec<f32>> = ranges
        .par_iter()
        .map(|&(rs, re)| {
            let width = re - rs;
            let mut buf = vec![0.0f32; n * width];
            range(&mut buf, width, rs, w, x, &xp, n, rs, re);
            buf
        })
        .collect();
    for (&(rs, re), buf) in ranges.iter().zip(&parts) {
        let width = re - rs;
        for (r, row) in buf.chunks_exact(width).enumerate() {
            dst[r * w.rows + rs..r * w.rows + re].copy_from_slice(row);
        }
    }
}

/// Interleaves activation rows in groups of four, exactly like
/// `packActivationGroups`: for group `g` and eight-wide chunk `j`, the 32
/// values at `(g*c8+j)*32` are rows `4g..4g+3` of columns `[8j, 8j+8)` in row
/// order. A partial final group is zero padded.
fn pack_activation_groups(x: &[f32], n: usize, c: usize) -> Vec<f32> {
    let groups = n.div_ceil(4);
    let c8 = c / 8;
    let mut buf = vec![0.0f32; groups * c8 * 32];
    for g in 0..groups {
        for j in 0..c8 {
            let out = &mut buf[(g * c8 + j) * 32..(g * c8 + j + 1) * 32];
            for q in 0..4 {
                let dst = &mut out[q * 8..q * 8 + 8];
                let row = 4 * g + q;
                if row < n {
                    dst.copy_from_slice(&x[row * c + 8 * j..row * c + 8 * j + 8]);
                } else {
                    dst.fill(0.0);
                }
            }
        }
    }
    buf
}

/// Computes weight rows `[rs, re)` for all activation rows into a buffer whose
/// row stride is `ld`, where column `i` lives at `i - col_base`.
#[allow(clippy::too_many_arguments)]
fn range(
    dst: &mut [f32],
    ld: usize,
    col_base: usize,
    w: &Bf16Mat<'_>,
    x: &[f32],
    xp: &[f32],
    n: usize,
    rs: usize,
    re: usize,
) {
    let c = w.cols;
    let c8 = c / 8;
    // Go runs every row of `[rs, paired)` through its two-row kernel and the
    // odd row after it (if any) through `dotBF16Row`; the two give different
    // bits, so that split is kept and only the paired region is retiled.
    let paired = rs + (re - rs) / 2 * 2;
    let tile = |dst: &mut [f32], i: usize, width: usize| {
        let mut r = 0;
        while r < n {
            let g = r / 4;
            let xg = &xp[g * c8 * 32..(g + 1) * c8 * 32];
            let valid = (n - r).min(4);
            #[cfg(target_arch = "x86_64")]
            {
                let t = avx2::Tile {
                    dst: &mut *dst,
                    ld,
                    col_base,
                    raw: w.raw,
                    stride: w.stride,
                    xg,
                    x,
                    c,
                    i,
                    r,
                    valid,
                };
                // SAFETY: `validate` proved `raw` holds every row and AVX2+FMA
                // was detected; `xg` holds exactly `c8 * 32` values and rows
                // `i..i + width` are inside `[rs, re)`.
                unsafe {
                    match width {
                        3 => avx2::matmat_wx4::<3>(t),
                        2 => avx2::matmat_wx4::<2>(t),
                        _ => avx2::matmat_wx4::<1>(t),
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                for k in 0..width {
                    tile_row_scalar(
                        dst,
                        ld,
                        col_base,
                        w.raw,
                        (i + k) * w.stride,
                        xg,
                        x,
                        c,
                        i + k,
                        r,
                        valid,
                    );
                }
            }
            r += 4;
        }
    };
    let mut i = rs;
    while i + 3 <= paired {
        tile(dst, i, 3);
        i += 3;
    }
    if i < paired {
        tile(dst, i, paired - i);
        i = paired;
    }
    if i < re {
        let w0 = i * w.stride;
        for r in 0..n {
            let xr = &x[r * c..(r + 1) * c];
            #[cfg(target_arch = "x86_64")]
            let value = {
                // SAFETY: `range` is called only after the entry point
                // detected AVX2+FMA, and the weight buffer was validated.
                unsafe { avx2::dot_bf16_row(w.raw, w0, xr) }
            };
            #[cfg(not(target_arch = "x86_64"))]
            let value = dot_bf16_row(w.raw, w0, xr);
            dst[r * ld + (i - col_base)] = value;
        }
    }
}

/// Scalar reference for the 2x4 SIMD kernel: same eight accumulators, same
/// FMA, same lane-sum order.
#[allow(clippy::too_many_arguments)]
pub fn matmat2x4_scalar(
    dst: &mut [f32],
    ld: usize,
    col_base: usize,
    raw: &[u8],
    w0: usize,
    w1: usize,
    xg: &[f32],
    x: &[f32],
    c: usize,
    i: usize,
    r: usize,
    valid: usize,
) {
    let c8 = c / 8;
    let mut a = [[0.0f32; 8]; 8];
    for j in 0..c8 {
        let blk = &xg[32 * j..32 * j + 32];
        for q in 0..4 {
            let chunk = &blk[q * 8..q * 8 + 8];
            for l in 0..8 {
                let f0 = bf16_at(raw, w0 + 8 * j + l);
                let f1 = bf16_at(raw, w1 + 8 * j + l);
                a[q][l] = chunk[l].mul_add(f0, a[q][l]);
                a[4 + q][l] = chunk[l].mul_add(f1, a[4 + q][l]);
            }
        }
    }
    let mut s0 = [0.0f32; 4];
    let mut s1 = [0.0f32; 4];
    for q in 0..4 {
        s0[q] = hsum8(&a[q]);
        s1[q] = hsum8(&a[4 + q]);
    }
    for q in 0..valid {
        let row = &x[(r + q) * c..(r + q + 1) * c];
        for (j, &xv) in row.iter().enumerate().skip(8 * c8) {
            s0[q] += bf16_at(raw, w0 + j) * xv;
            s1[q] += bf16_at(raw, w1 + j) * xv;
        }
        dst[(r + q) * ld + (i - col_base)] = s0[q];
        dst[(r + q) * ld + (i - col_base) + 1] = s1[q];
    }
}

/// One weight row of a paired-region tile, scalar: per activation row, one
/// eight-lane FMA accumulator fed in column order, summed left to right, then
/// the scalar column tail. Identical per output to [`matmat2x4_scalar`].
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn tile_row_scalar(
    dst: &mut [f32],
    ld: usize,
    col_base: usize,
    raw: &[u8],
    w0: usize,
    xg: &[f32],
    x: &[f32],
    c: usize,
    i: usize,
    r: usize,
    valid: usize,
) {
    let c8 = c / 8;
    let mut a = [[0.0f32; 8]; 4];
    for j in 0..c8 {
        for (q, acc) in a.iter_mut().enumerate() {
            for (l, slot) in acc.iter_mut().enumerate() {
                *slot = xg[32 * j + 8 * q + l].mul_add(bf16_at(raw, w0 + 8 * j + l), *slot);
            }
        }
    }
    for (q, acc) in a.iter().enumerate().take(valid) {
        let mut s = hsum8(acc);
        for (j, &xv) in x[(r + q) * c..(r + q + 1) * c]
            .iter()
            .enumerate()
            .skip(8 * c8)
        {
            s += bf16_at(raw, w0 + j) * xv;
        }
        dst[(r + q) * ld + (i - col_base)] = s;
    }
}

/// Scalar reference for `dotBF16Row`: two eight-lane accumulators, added
/// lane-wise, then summed left to right.
pub fn dot_bf16_row(raw: &[u8], w: usize, x: &[f32]) -> f32 {
    let c = x.len();
    let mut a0 = [0.0f32; 8];
    let mut a1 = [0.0f32; 8];
    let mut j = 0;
    while j + 16 <= c {
        for l in 0..8 {
            a0[l] = x[j + l].mul_add(bf16_at(raw, w + j + l), a0[l]);
            a1[l] = x[j + 8 + l].mul_add(bf16_at(raw, w + j + 8 + l), a1[l]);
        }
        j += 16;
    }
    while j + 8 <= c {
        for l in 0..8 {
            a0[l] = x[j + l].mul_add(bf16_at(raw, w + j + l), a0[l]);
        }
        j += 8;
    }
    let mut combined = [0.0f32; 8];
    for l in 0..8 {
        combined[l] = a0[l] + a1[l];
    }
    let mut sum = hsum8(&combined);
    while j < c {
        sum += bf16_at(raw, w + j) * x[j];
        j += 1;
    }
    sum
}

/// Go's non-AVX2 fallback, `matMatRangeBF16Fallback`, which runs
/// `matVecRangeBF16` per activation row. The scalar definition sums groups of
/// eight products first, then adds the group to the running sum.
fn matmat_bf16_go_fallback(dst: &mut [f32], w: &Bf16Mat<'_>, x: &[f32], n: usize) {
    for r in 0..n {
        let xr = &x[r * w.cols..(r + 1) * w.cols];
        for i in 0..w.rows {
            dst[r * w.rows + i] = matvec_bf16_row_scalar(w, xr, i);
        }
    }
}

fn matvec_bf16_row_scalar(w: &Bf16Mat<'_>, x: &[f32], i: usize) -> f32 {
    let row = i * w.stride;
    let c = w.cols;
    let mut sum = 0.0f32;
    let mut j = 0;
    while j + 7 < c {
        sum += bf16_at(w.raw, row + j) * x[j]
            + bf16_at(w.raw, row + j + 1) * x[j + 1]
            + bf16_at(w.raw, row + j + 2) * x[j + 2]
            + bf16_at(w.raw, row + j + 3) * x[j + 3]
            + bf16_at(w.raw, row + j + 4) * x[j + 4]
            + bf16_at(w.raw, row + j + 5) * x[j + 5]
            + bf16_at(w.raw, row + j + 6) * x[j + 6]
            + bf16_at(w.raw, row + j + 7) * x[j + 7];
        j += 8;
    }
    while j < c {
        sum += bf16_at(w.raw, row + j) * x[j];
        j += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    /// Widen eight BF16 values to f32 lanes (`bits << 16`, exact). The 16
    /// bytes are broadcast to both halves by the load itself and one in-lane
    /// byte shuffle drops each element into the top half of its lane, zeroing
    /// the bottom: the same bits as zero-extend-then-shift, with one ALU op
    /// instead of two.
    #[inline(always)]
    unsafe fn bf16x8(raw: *const u8) -> __m256 {
        // SAFETY: the caller guarantees eight readable BF16 elements (16
        // bytes) at `raw`.
        unsafe {
            let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(raw as *const __m128i));
            let to_high = _mm256_setr_epi8(
                -1, -1, 0, 1, -1, -1, 2, 3, -1, -1, 4, 5, -1, -1, 6, 7, //
                -1, -1, 8, 9, -1, -1, 10, 11, -1, -1, 12, 13, -1, -1, 14, 15,
            );
            _mm256_castsi256_ps(_mm256_shuffle_epi8(v, to_high))
        }
    }

    #[inline(always)]
    unsafe fn hsum8(v: __m256) -> f32 {
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` is eight f32 wide.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v) };
        lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7]
    }

    /// [`bf16x8`] stored to an array, for the exhaustive test.
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn widen_for_test(raw: *const u8) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        // SAFETY: the caller guarantees 16 readable bytes; `out` is 8 wide.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), bf16x8(raw)) };
        out
    }

    /// Arguments for [`matmat_wx4`]: weight rows `i..i + W` (row starts at
    /// `row * stride`) against packed activation group `xg`, i.e. rows
    /// `r..r + valid` of `x`.
    pub struct Tile<'a> {
        pub dst: &'a mut [f32],
        pub ld: usize,
        pub col_base: usize,
        pub raw: &'a [u8],
        pub stride: usize,
        pub xg: &'a [f32],
        pub x: &'a [f32],
        pub c: usize,
        pub i: usize,
        pub r: usize,
        pub valid: usize,
    }

    /// `matMat2x4BF16` generalised to `W` weight rows: `W * 4` eight-lane FMA
    /// accumulators, each fed in column order, then summed left to right and
    /// finished with the scalar column tail, so every output is computed
    /// exactly as Go computes it. `W = 3` fills the sixteen registers (twelve
    /// accumulators, three weight vectors, one activation vector) and reads
    /// each activation chunk once per three weight rows instead of two.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matmat_wx4<const W: usize>(t: Tile<'_>) {
        let c8 = t.c / 8;
        let mut acc = [[_mm256_setzero_ps(); 4]; W];
        let base: [usize; W] = core::array::from_fn(|k| (t.i + k) * t.stride);
        // SAFETY: every 8-element weight chunk read below is inside its row
        // (j < c8) and every activation chunk is inside `xg` (32 values per
        // j); the scalar tail reads columns below `c` of rows the caller
        // validated.
        unsafe {
            for j in 0..c8 {
                let mut f = [_mm256_setzero_ps(); W];
                for (fk, &b) in f.iter_mut().zip(&base) {
                    *fk = bf16x8(t.raw.as_ptr().add((b + 8 * j) * 2));
                }
                let blk = t.xg.as_ptr().add(32 * j);
                for q in 0..4 {
                    let v = _mm256_loadu_ps(blk.add(8 * q));
                    for (a, &fk) in acc.iter_mut().zip(&f) {
                        a[q] = _mm256_fmadd_ps(v, fk, a[q]);
                    }
                }
            }
            for (k, (a, &b)) in acc.iter().zip(&base).enumerate() {
                for q in 0..t.valid {
                    let mut s = hsum8(a[q]);
                    let row = t.x.as_ptr().add((t.r + q) * t.c);
                    for j in 8 * c8..t.c {
                        s += super::bf16_at(t.raw, b + j) * *row.add(j);
                    }
                    t.dst[(t.r + q) * t.ld + (t.i + k - t.col_base)] = s;
                }
            }
        }
    }

    /// Port of `dotBF16Row` for the trailing odd weight row.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_bf16_row(raw: &[u8], w: usize, x: &[f32]) -> f32 {
        let c = x.len();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut j = 0;
        // SAFETY: each 8-element load is in range because j + 8 <= c (or
        // j + 16 <= c for the paired loop) and `w + j + 8 <= w + c`, which the
        // caller's weight validation covers.
        unsafe {
            while j + 16 <= c {
                let f0 = bf16x8(raw.as_ptr().add((w + j) * 2));
                let f1 = bf16x8(raw.as_ptr().add((w + j + 8) * 2));
                a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x.as_ptr().add(j)), a0);
                a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x.as_ptr().add(j + 8)), a1);
                j += 16;
            }
            while j + 8 <= c {
                let f0 = bf16x8(raw.as_ptr().add((w + j) * 2));
                a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x.as_ptr().add(j)), a0);
                j += 8;
            }
            let mut sum = hsum8(_mm256_add_ps(a0, a1));
            while j < c {
                sum += super::bf16_at(raw, w + j) * x[j];
                j += 1;
            }
            sum
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern_raw(rows: usize, stride: usize, cols: usize) -> Vec<u8> {
        let mut raw = vec![0u8; rows * stride * 2];
        for i in 0..rows {
            for j in 0..cols {
                let v = if (i + j) % 2 == 0 {
                    0x3F80u16.wrapping_add(((i * 7 + j) % 64) as u16)
                } else {
                    0xBF80u16.wrapping_add(((i * 5 + j) % 64) as u16)
                };
                let off = (i * stride + j) * 2;
                raw[off..off + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        raw
    }

    fn activation(len: usize) -> Vec<f32> {
        (0..len).map(|i| (i as f32) * 0.013 - 0.7).collect()
    }

    /// The pool is process-global and fixed by the first rayon call, so a
    /// prompt whose first batched BF16 projection is 2 to 16 rows would pin it
    /// at the SMT count for the rest of the run. Each arm therefore runs in a
    /// fresh process: a check that read `rayon::current_num_threads()` here
    /// would observe whichever test reached rayon first.
    ///
    /// `MANTLE_TEST_POOL_ARM` selects the child arm. Nothing outside this test
    /// reads it, and the parent sets it on the child only.
    #[test]
    fn the_pool_size_does_not_depend_on_the_first_batch() {
        const CHILD: &str = "MANTLE_TEST_POOL_ARM";
        // Bf16Mat ops need AVX2+FMA to take the pool at all; the fallback path
        // never reaches a worker.
        if !(cpu::features().avx2 && cpu::features().fma) {
            mantle_testkit::skip!("skip: no AVX2/FMA");
            return;
        }
        if let Ok(arm) = std::env::var(CHILD) {
            let n: usize = arm.parse().expect("arm is a row count");
            let (rows, cols) = (64usize, 256usize);
            let raw = pattern_raw(rows, cols, cols);
            let x = activation(n * cols);
            let mut dst = vec![0.0f32; n * rows];
            let w = Bf16Mat {
                rows,
                cols,
                stride: cols,
                raw: &raw,
            };
            matmat_bf16(&mut dst, &w, &x, n);
            println!("threads {}", rayon::current_num_threads());
            return;
        }

        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let want = cpu::physical_cores().unwrap_or(logical).clamp(1, logical);
        let exe = std::env::current_exe().expect("test executable");
        let mut seen = Vec::new();
        for arm in [2usize, SMALL_BATCH_MAX_ROWS] {
            let out = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "gemm::bf16::tests::the_pool_size_does_not_depend_on_the_first_batch",
                    "--nocapture",
                ])
                .env(CHILD, arm.to_string())
                .output()
                .expect("spawn the child arm");
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            assert!(out.status.success(), "arm {arm} failed: {stdout}");
            let threads: usize = stdout
                .split_whitespace()
                .skip_while(|tok| *tok != "threads")
                .nth(1)
                .unwrap_or_else(|| panic!("arm {arm} printed no thread count: {stdout}"))
                .parse()
                .expect("thread count");
            seen.push((arm, threads));
        }
        for &(arm, threads) in &seen {
            assert_eq!(
                threads, want,
                "first batch of {arm} rows pinned the pool at {threads}, want {want} \
                 (logical {logical}); arms: {seen:?}"
            );
        }
    }

    #[test]
    fn scalar_reference_matches_direct_definition() {
        // The reference keeps the SIMD lane order; for a single activation row
        // and an even row count the result equals a direct FMA reduction only
        // by construction of the same order. Check a small case by re-running
        // the reference twice and against the sequential definition for cols
        // below one SIMD chunk.
        let rows = 3;
        let cols = 7; // below one 8-wide chunk, so only the scalar tail runs
        let raw = pattern_raw(rows, cols, cols);
        let x = activation(cols);
        let mut dst = vec![0.0f32; rows];
        let w = Bf16Mat {
            rows,
            cols,
            stride: cols,
            raw: &raw,
        };
        matmat_bf16_serial(&mut dst, &w, &x, 1);
        for (i, got) in dst.iter().enumerate() {
            let mut want = 0.0f32;
            for (j, &xv) in x.iter().enumerate() {
                want += bf16_at(&raw, i * cols + j) * xv;
            }
            // With no SIMD chunk, hsum8(0) is 0 and the tail runs in order.
            assert_eq!(got.to_bits(), want.to_bits(), "row {i}");
        }
    }

    #[test]
    fn avx2_matches_scalar_reference() {
        let f = cpu::features();
        if !(f.avx2 && f.fma) {
            return;
        }
        for &(rows, cols, n) in &[
            (5usize, 37usize, 1usize),
            (6, 40, 3),
            (7, 33, 7),
            (8, 24, 5),
            (9, 16, 16),
            (10, 64, 2),
            (11, 41, 4),
            (2, 8, 9),
            (3, 19, 1),
        ] {
            let raw = pattern_raw(rows, cols, cols);
            let x = activation(n * cols);
            let mut got = vec![0.0f32; n * rows];
            let mut want = vec![0.0f32; n * rows];
            let w = Bf16Mat {
                rows,
                cols,
                stride: cols,
                raw: &raw,
            };
            matmat_bf16_serial(&mut got, &w, &x, n);
            // Reference: pack, then the scalar 2x4/row kernels.
            let xp = pack_activation_groups(&x, n, cols);
            let c8 = cols / 8;
            let mut i = 0;
            while i + 1 < rows {
                let mut r = 0;
                while r < n {
                    let g = r / 4;
                    let xg = &xp[g * c8 * 32..(g + 1) * c8 * 32];
                    matmat2x4_scalar(
                        &mut want,
                        rows,
                        0,
                        &raw,
                        i * cols,
                        (i + 1) * cols,
                        xg,
                        &x,
                        cols,
                        i,
                        r,
                        (n - r).min(4),
                    );
                    r += 4;
                }
                i += 2;
            }
            if !rows.is_multiple_of(2) {
                for r in 0..n {
                    want[r * rows + rows - 1] =
                        dot_bf16_row(&raw, (rows - 1) * cols, &x[r * cols..(r + 1) * cols]);
                }
            }
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "rows={rows} cols={cols} n={n}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_widen_is_shift_by_16_for_every_pattern() {
        let f = cpu::features();
        if !(f.avx2 && f.fma) {
            return;
        }
        for start in (0..=u16::MAX).step_by(8) {
            let vals: [u16; 8] = core::array::from_fn(|k| start + k as u16);
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            // SAFETY: AVX2 is detected and `raw` holds eight BF16 values.
            let lanes = unsafe { avx2::widen_for_test(raw.as_ptr()) };
            for (&g, &v) in lanes.iter().zip(&vals) {
                assert_eq!(g.to_bits(), u32::from(v) << 16, "pattern {v:#06x}");
            }
        }
    }

    #[test]
    fn rejects_batch_over_sixteen() {
        let raw = pattern_raw(1, 8, 8);
        let w = Bf16Mat {
            rows: 1,
            cols: 8,
            stride: 8,
            raw: &raw,
        };
        let mut dst = vec![0.0f32; 17];
        let x = vec![0.0f32; 17 * 8];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            matmat_bf16_serial(&mut dst, &w, &x, 17);
        }));
        assert!(result.is_err());
    }
}
