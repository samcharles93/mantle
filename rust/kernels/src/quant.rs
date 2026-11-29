//! Quantized matrix-vector product over the load-time quant cache.
//!
//! Port of `matVecRangeQuantCached` (`internal/backend/simd/matvec_quant.go:174`).
//! The Go kernel's shape is kept: one pass computes the int32 dot of every
//! 32-element block, then the per-block scales are applied in block order. The
//! scale combination is deliberately scalar and sequential, because that is
//! what makes the result bit-identical.
//!
//! The block dot is where Rust gains over Go: `vpdpwssd` (AVX-VNNI) replaces the
//! sign-extend plus `vpmaddwd` plus add sequence. It is still exact integer
//! arithmetic, so the port stays bit-identical.

use crate::cpu;

/// Elements sharing one scale in the quantized layouts.
pub const BLOCK: usize = 32;

/// Upper bound on blocks per row handled by the fused path, matching the Go
/// kernel's fixed 256-entry dot buffer.
pub const MAX_BLOCKS_PER_ROW: usize = 256;

/// The activation row, quantized once per matvec.
#[derive(Clone, Copy, Debug)]
pub struct QuantVec<'a> {
    pub q16: &'a [i16],
    pub scales: &'a [f32],
}

/// `dst[r] = sum_b dot(q_block, x_block) * (w_scale * x_scale)`.
///
/// `q` holds the cached weights, `blocks_per_row * BLOCK` per row, one row
/// after another. `w_scales` holds `blocks_per_row` scales per row.
///
/// # Panics
///
/// Panics when the shapes do not describe whole blocks, when a scratch buffer is
/// exceeded, or when an input slice is too short.
/// IEEE binary16 bits to `f32`, exact for every pattern.
///
/// The canonical implementation is `mcf::fp16_to_f32`; this copy keeps the
/// format crate out of the kernel crate's runtime dependencies, and the test
/// below proves the two agree on all 65536 patterns.
pub fn fp16_to_f32(bits: u16) -> f32 {
    let bits32 = bits as u32;
    let sign = (bits32 >> 15) & 1;
    let exp = (bits32 >> 10) & 0x1F;
    let frac = bits32 & 0x3FF;

    let out = match exp {
        0 => {
            if frac == 0 {
                sign << 31
            } else {
                let mut frac = frac;
                let mut e = 127 - 15 + 1;
                while frac & 0x400 == 0 {
                    frac <<= 1;
                    e -= 1;
                }
                let frac = frac & 0x3FF;
                (sign << 31) | (e << 23) | (frac << 13)
            }
        }
        0x1F => (sign << 31) | 0x7F80_0000 | (frac << 13),
        _ => {
            let e = exp + (127 - 15);
            (sign << 31) | (e << 23) | (frac << 13)
        }
    };
    f32::from_bits(out)
}

/// Where the per-block weight scales come from.
///
/// A cached layout holds them widened to f32 at load; an on-disk Q payload
/// holds them as f16 next to the int8 blocks, which is the same value after
/// `fp16_to_f32` and so the same product in the fold.
#[derive(Clone, Copy, Debug)]
pub enum WScales<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
}

impl<'a> WScales<'a> {
    /// The same source starting `n` scales later, for a row-chunked caller.
    #[inline]
    pub fn offset(&self, n: usize) -> WScales<'a> {
        match *self {
            WScales::F32(s) => WScales::F32(&s[n.min(s.len())..]),
            WScales::F16(s) => WScales::F16(&s[n.min(s.len())..]),
        }
    }

    /// How many per-block scales the source holds.
    pub fn len(&self) -> usize {
        match *self {
            WScales::F32(s) => s.len(),
            WScales::F16(s) => s.len(),
        }
    }

    /// True when the source holds no scales.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Panics when the shapes do not describe whole blocks, when a scratch buffer is
/// exceeded, or when an input slice is too short.
pub fn matvec_cached(
    dst: &mut [f32],
    q: &[i8],
    w_scales: WScales<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let need = dst.len() * blocks_per_row;
    match w_scales {
        WScales::F32(s) => {
            assert!(s.len() >= need, "scale cache too short");
            matvec_with(dst, q, blocks_per_row, x, cols, |i| s[i]);
        }
        WScales::F16(s) => {
            assert!(s.len() >= need, "scale payload too short");
            matvec_with(dst, q, blocks_per_row, x, cols, |i| fp16_to_f32(s[i]));
        }
    }
}

/// The one kernel body behind every scale source, so the layouts cannot drift.
#[inline(always)]
fn matvec_with<F: Fn(usize) -> f32>(
    dst: &mut [f32],
    q: &[i8],
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
    w_scale: F,
) {
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );
    let rows = dst.len();
    let row_blocks = blocks_per_row;
    assert!(
        q.len() >= rows * row_blocks * BLOCK,
        "quant cache too short"
    );
    assert!(
        x.q16.len() >= row_blocks * BLOCK && x.scales.len() >= row_blocks,
        "quantized activation too short"
    );

    let mut dots = [0i32; MAX_BLOCKS_PER_ROW];
    for (r, out) in dst.iter_mut().enumerate() {
        let base = r * row_blocks;
        let q_row = &q[base * BLOCK..(base + row_blocks) * BLOCK];

        // Rows wider than the fused limit are processed in chunks. Chunking
        // keeps the block order, so the float combine stays bit-identical.
        let mut sum = 0.0f32;
        let mut start = 0usize;
        while start < row_blocks {
            let n = (row_blocks - start).min(MAX_BLOCKS_PER_ROW);
            let q_chunk = &q_row[start * BLOCK..(start + n) * BLOCK];
            let x_chunk = &x.q16[start * BLOCK..(start + n) * BLOCK];
            dot_blocks(q_chunk, x_chunk, &mut dots[..n]);
            for b in 0..n {
                sum += dots[b] as f32 * (w_scale(base + start + b) * x.scales[start + b]);
            }
            start += n;
        }
        *out = sum;
    }
}
/// `out[b] = dot(q[b*32..], x[b*32..])`, one tight pass over every block.
pub fn dot_blocks(q: &[i8], x: &[i16], out: &mut [i32]) {
    let blocks = out.len();
    if blocks == 0 {
        return;
    }
    assert!(q.len() >= blocks * BLOCK, "q too short for {blocks} blocks");
    assert!(x.len() >= blocks * BLOCK, "x too short for {blocks} blocks");

    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx512f && f.avx512bw && f.avx512vnni {
            // SAFETY: the three features were detected at runtime; lengths
            // checked above.
            unsafe { avx512::dot_blocks(q, x, out) };
            return;
        }
        if f.avxvnni {
            // SAFETY: avxvnni implies avx2; lengths checked above.
            unsafe { vnni::dot_blocks(q, x, out) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 detected; lengths checked above.
            unsafe { avx2::dot_blocks(q, x, out) };
            return;
        }
    }
    for (b, o) in out.iter_mut().enumerate() {
        let base = b * BLOCK;
        let mut sum = 0i32;
        for i in 0..BLOCK {
            sum += i32::from(q[base + i]) * i32::from(x[base + i]);
        }
        *o = sum;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load_i8x16_as_i16(p: *const i8) -> __m256i {
        // SAFETY: the caller guarantees 16 readable bytes at `p`.
        unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i)) }
    }

    #[inline(always)]
    unsafe fn load_i16x16(p: *const i16) -> __m256i {
        // SAFETY: the caller guarantees 16 readable i16 at `p`.
        unsafe { _mm256_loadu_si256(p as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn reduce(v: __m256i) -> i32 {
        let mut t = [0i32; 8];
        // SAFETY: t is eight i32 wide.
        unsafe { _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, v) };
        t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_blocks(q: &[i8], x: &[i16], out: &mut [i32]) {
        // SAFETY: the caller checked both inputs hold `out.len() * 32`
        // elements; each block reads exactly 32 of each.
        unsafe {
            for (b, o) in out.iter_mut().enumerate() {
                let base = b * super::BLOCK;
                let q0 = load_i8x16_as_i16(q.as_ptr().add(base));
                let q1 = load_i8x16_as_i16(q.as_ptr().add(base + 16));
                let x0 = load_i16x16(x.as_ptr().add(base));
                let x1 = load_i16x16(x.as_ptr().add(base + 16));
                let pair0 = _mm256_madd_epi16(q0, x0);
                let pair1 = _mm256_madd_epi16(q1, x1);
                *o = reduce(_mm256_add_epi32(pair0, pair1));
            }
        }
    }
}

/// AVX-512 VNNI: 32 int16 per zmm, one `vpdpwssd` per block.
///
/// Compile-verified only on the port's development machine, which has no
/// AVX-512. The per-lane integer sums are the same as the AVX2 path, so the
/// block dot stays bit-identical; it still needs a run on Zen 4/5 or a
/// Sapphire Rapids part before it is trusted.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn reduce16(v: __m512i) -> i32 {
        let mut t = [0i32; 16];
        // SAFETY: t is sixteen i32 wide.
        unsafe { _mm512_storeu_si512(t.as_mut_ptr().cast::<__m512i>(), v) };
        let mut sum = 0i32;
        for lane in t {
            sum += lane;
        }
        sum
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn dot_blocks(q: &[i8], x: &[i16], out: &mut [i32]) {
        // SAFETY: the caller checked both inputs hold `out.len() * 32`
        // elements; each block reads exactly 32 of each.
        unsafe {
            for (b, o) in out.iter_mut().enumerate() {
                let base = b * super::BLOCK;
                let qv = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                    q.as_ptr().add(base) as *const __m256i
                ));
                let xv = _mm512_loadu_si512(x.as_ptr().add(base).cast());
                let acc = _mm512_dpwssd_epi32(_mm512_setzero_si512(), qv, xv);
                *o = reduce16(acc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use core::arch::asm;
    use core::arch::x86_64::*;

    /// `vpdpwssd` with the VEX encoding.
    ///
    /// Rust's `_mm256_dpwssd_epi32` lowers to the EVEX form (`62 ...`), which
    /// faults on CPUs that have AVX-VNNI but no AVX-512, such as Alder Lake.
    /// The `{vex}` pseudo-prefix forces the 3-byte VEX encoding (`c4 ...`).
    /// Verified with `objdump`: this compiles to `vpdpwssd %ymm, %ymm, %ymm`.
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dpwssd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let mut out = acc;
        // SAFETY: caller has avx2 and avxvnni; the asm is pure register work
        // with no memory access and no clobbers beyond its operands.
        unsafe {
            asm!(
                "{{vex}} vpdpwssd {acc}, {a}, {b}",
                acc = inout(ymm_reg) out,
                a = in(ymm_reg) a,
                b = in(ymm_reg) b,
                options(pure, nomem, nostack),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn load_i8x16_as_i16(p: *const i8) -> __m256i {
        // SAFETY: the caller guarantees 16 readable bytes at `p`.
        unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i)) }
    }

    #[inline(always)]
    unsafe fn load_i16x16(p: *const i16) -> __m256i {
        // SAFETY: the caller guarantees 16 readable i16 at `p`.
        unsafe { _mm256_loadu_si256(p as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn reduce(v: __m256i) -> i32 {
        let mut t = [0i32; 8];
        // SAFETY: t is eight i32 wide.
        unsafe { _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, v) };
        // Integer addition is exact and associative, so this order is safe to
        // keep. The bit-exactness constraint is on the float scale combine.
        t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
    }

    /// Same per-lane integer result as the AVX2 path: `vpdpwssd` accumulates the
    /// two pairwise products into one i32 lane, exactly what adding the two
    /// `vpmaddwd` results does.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_blocks(q: &[i8], x: &[i16], out: &mut [i32]) {
        // SAFETY: the caller checked both inputs hold `out.len() * 32`
        // elements; each block reads exactly 32 of each.
        unsafe {
            for (b, o) in out.iter_mut().enumerate() {
                let base = b * super::BLOCK;
                let mut acc = _mm256_setzero_si256();
                acc = dpwssd(
                    acc,
                    load_i8x16_as_i16(q.as_ptr().add(base)),
                    load_i16x16(x.as_ptr().add(base)),
                );
                acc = dpwssd(
                    acc,
                    load_i8x16_as_i16(q.as_ptr().add(base + 16)),
                    load_i16x16(x.as_ptr().add(base + 16)),
                );
                *o = reduce(acc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern_q(len: usize) -> Vec<i8> {
        (0..len).map(|i| ((i as i32 % 255) - 127) as i8).collect()
    }

    fn pattern_x(len: usize) -> Vec<i16> {
        (0..len)
            .map(|i| ((i as i32 * 37 % 65535) - 32767) as i16)
            .collect()
    }

    /// The local decoder must agree with the format crate on every pattern, or
    /// the on-disk scale path and the cached path could disagree on a rounding.
    #[test]
    fn fp16_matches_the_format_crate() {
        for bits in 0..=u16::MAX {
            assert_eq!(
                super::fp16_to_f32(bits).to_bits(),
                mcf::fp16_to_f32(bits).to_bits(),
                "pattern {bits:#06x}"
            );
        }
    }

    /// Same int8 blocks, scales read as f16 on disk against scales widened to
    /// f32: the fold must land on the same bits.
    #[test]
    fn ondisk_f16_scales_match_the_f32_cache() {
        let rows = 5;
        let bpr = 3;
        let cols = bpr * BLOCK;
        let q: Vec<i8> = (0..rows * cols)
            .map(|i| ((i % 255) as i32 - 127) as i8)
            .collect();
        // Exactly representable halves, the only values a disk scale can be.
        let half: Vec<f32> = (0..rows * bpr)
            .map(|i| [0.5f32, 0.25, 1.0, -0.75, 0.125][i % 5])
            .collect();
        let f16_scales: Vec<u16> = half.iter().map(|&v| mcf::float32_to_fp16(v)).collect();
        let widened: Vec<f32> = f16_scales.iter().map(|&b| mcf::fp16_to_f32(b)).collect();

        let x16: Vec<i16> = (0..cols)
            .map(|i| ((i * 37 % 65535) as i32 - 32767) as i16)
            .collect();
        let xs: Vec<f32> = (0..bpr).map(|i| 0.002 + i as f32 * 1e-5).collect();
        let qx = QuantVec {
            q16: &x16,
            scales: &xs,
        };

        let mut cached = vec![0.0f32; rows];
        let mut ondisk = vec![0.0f32; rows];
        matvec_cached(&mut cached, &q, WScales::F32(&widened), bpr, &qx, cols);
        matvec_cached(&mut ondisk, &q, WScales::F16(&f16_scales), bpr, &qx, cols);
        for r in 0..rows {
            assert_eq!(cached[r].to_bits(), ondisk[r].to_bits(), "row {r}");
        }
    }

    #[test]
    fn block_dots_match_scalar_reference() {
        let blocks = 7;
        let q = pattern_q(blocks * BLOCK);
        let x = pattern_x(blocks * BLOCK);
        let mut got = vec![0i32; blocks];
        dot_blocks(&q, &x, &mut got);
        for b in 0..blocks {
            let mut want = 0i32;
            for i in 0..BLOCK {
                want += i32::from(q[b * BLOCK + i]) * i32::from(x[b * BLOCK + i]);
            }
            assert_eq!(got[b], want, "block {b}");
        }
    }

    /// Runs only on hardware with AVX-512 VNNI; the development machine has
    /// none, so this is the check that will verify the top tier on Zen 4/5 or
    /// Sapphire Rapids. Integer blocks are exact, so it must match the scalar
    /// reference bit for bit.
    #[test]
    fn avx512_path_matches_scalar_when_present() {
        let f = super::cpu::features();
        if !(f.avx512f && f.avx512bw && f.avx512vnni) {
            return;
        }
        let blocks = 9;
        let q = pattern_q(blocks * BLOCK);
        let x = pattern_x(blocks * BLOCK);
        let mut got = vec![0i32; blocks];
        unsafe { super::avx512::dot_blocks(&q, &x, &mut got) };
        for b in 0..blocks {
            let mut want = 0i32;
            for i in 0..BLOCK {
                want += i32::from(q[b * BLOCK + i]) * i32::from(x[b * BLOCK + i]);
            }
            assert_eq!(got[b], want, "block {b}");
        }
    }

    #[test]
    fn matvec_matches_unfused_definition() {
        let rows = 5;
        let bpr = 3;
        let cols = bpr * BLOCK;
        let q = pattern_q(rows * cols);
        let w_scales: Vec<f32> = (0..rows * bpr).map(|i| 0.001 + i as f32 * 0.0001).collect();
        let x_q16 = pattern_x(cols);
        let x_scales: Vec<f32> = (0..bpr).map(|i| 0.002 + i as f32 * 0.0002).collect();
        let x = QuantVec {
            q16: &x_q16,
            scales: &x_scales,
        };
        let mut dst = vec![0.0f32; rows];
        matvec_cached(&mut dst, &q, WScales::F32(&w_scales), bpr, &x, cols);

        for r in 0..rows {
            let mut want = 0.0f32;
            for b in 0..bpr {
                let mut dot = 0i32;
                for i in 0..BLOCK {
                    dot +=
                        i32::from(q[(r * bpr + b) * BLOCK + i]) * i32::from(x_q16[b * BLOCK + i]);
                }
                want += dot as f32 * (w_scales[r * bpr + b] * x_scales[b]);
            }
            assert_eq!(dst[r].to_bits(), want.to_bits(), "row {r}");
        }
    }

    #[test]
    fn rows_wider_than_fused_limit_chunk_in_order() {
        let rows = 1;
        let bpr = MAX_BLOCKS_PER_ROW + 7;
        let cols = bpr * BLOCK;
        let q = pattern_q(cols);
        let w_scales: Vec<f32> = (0..bpr).map(|i| 0.0005 + i as f32 * 0.00001).collect();
        let x_q16 = pattern_x(cols);
        let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 0.00002).collect();
        let x = QuantVec {
            q16: &x_q16,
            scales: &x_scales,
        };
        let mut dst = vec![0.0f32; rows];
        matvec_cached(&mut dst, &q, WScales::F32(&w_scales), bpr, &x, cols);

        let mut want = 0.0f32;
        for b in 0..bpr {
            let mut dot = 0i32;
            for i in 0..BLOCK {
                dot += i32::from(q[b * BLOCK + i]) * i32::from(x_q16[b * BLOCK + i]);
            }
            want += dot as f32 * (w_scales[b] * x_scales[b]);
        }
        assert_eq!(dst[0].to_bits(), want.to_bits());
    }

    #[test]
    #[should_panic(expected = "whole 32-element blocks")]
    fn rejects_partial_blocks() {
        let q = vec![0i8; BLOCK];
        let s = vec![1.0f32; 1];
        let x16 = vec![0i16; BLOCK];
        let xs = vec![1.0f32; 1];
        let x = QuantVec {
            q16: &x16,
            scales: &xs,
        };
        let mut dst = vec![0.0f32; 1];
        matvec_cached(&mut dst, &q, WScales::F32(&s), 1, &x, 31);
    }
}
