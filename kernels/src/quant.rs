//! Quantized matrix-vector product over the load-time quant cache.
//!
//! One pass computes the int32 dot of every 32-element block, then the
//! per-block scales are applied in block order. The scale combination is
//! deliberately scalar and sequential to keep a deterministic summation order.
//!
//! Where AVX-VNNI is available, `vpdpwssd` replaces the sign-extend plus
//! `vpmaddwd` plus add sequence; it is still exact integer arithmetic.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::cpu;

/// Elements sharing one scale in the quantized layouts.
pub const BLOCK: usize = 32;

/// Upper bound on blocks per row handled by the fused path (matches the fixed
/// 256-entry dot buffer).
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

/// On-disk `q8` weight view: `rows * blocks_per_row * 32` signed `i8` codes
/// and one `f16` scale per 32-element block.
#[derive(Clone, Copy, Debug)]
pub struct Q8Weights<'a> {
    pub q: &'a [i8],
    pub scales: &'a [u16],
}

impl<'a> Q8Weights<'a> {
    /// Slices rows starting at row offset `row0`.
    #[inline]
    pub fn slice_rows(&self, row0: usize, bpr: usize) -> Self {
        let blk_off = row0 * bpr;
        Self {
            q: &self.q[blk_off * BLOCK..],
            scales: &self.scales[blk_off..],
        }
    }
}

/// Matrix-vector product reading `q8` directly from its on-disk bytes.
pub fn matvec_raw_q8(
    dst: &mut [f32],
    w: &Q8Weights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let rows = dst.len();
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );
    assert!(
        x.q16.len() >= blocks_per_row * BLOCK && x.scales.len() >= blocks_per_row,
        "quantized activation too short"
    );
    assert!(
        w.q.len() >= rows * blocks_per_row * BLOCK,
        "q8 weights payload too short"
    );
    assert!(
        w.scales.len() >= rows * blocks_per_row,
        "q8 scales payload too short"
    );
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx2 && f.fma && f.f16c {
            // SAFETY: AVX2+FMA+F16C (and AVX-512 or AVX-VNNI when selected)
            // detected; every buffer length was asserted above.
            unsafe {
                if f.zmm_vnni() {
                    avx512::matvec_raw_q8_rows(dst, w, blocks_per_row, x);
                } else if f.avxvnni {
                    vnni::matvec_raw_q8_rows(dst, w, blocks_per_row, x);
                } else {
                    avx2::matvec_raw_q8_rows(dst, w, blocks_per_row, x);
                }
            }
            return;
        }
    }
    matvec_with(dst, w.q, blocks_per_row, x, cols, |b| {
        fp16_to_f32(w.scales[b])
    });
}

/// Packed bytes per 32-element `k6` block (`32 * 6 / 8`).
pub const K6_BLOCK_BYTES: usize = 24;

/// On-disk `k6` weight view: `rows * blocks_per_row * 24` packed 6-bit bytes,
/// `f16` super-scales (`1` per `8` blocks per row), and `u6` sub-scales
/// (`1` byte per block, low 6 bits).
#[derive(Clone, Copy, Debug)]
pub struct K6Weights<'a> {
    pub data: &'a [u8],
    pub super_scales: &'a [u16],
    pub sub_scales: &'a [u8],
    pub super_blocks_per_row: usize,
}

impl<'a> K6Weights<'a> {
    /// Slices `row` starting at row offset `row0` (`row` rows total).
    #[inline]
    pub fn slice_rows(&self, row0: usize, bpr: usize) -> Self {
        let data_off = row0 * bpr * K6_BLOCK_BYTES;
        let sub_off = row0 * bpr;
        let sup_off = row0 * self.super_blocks_per_row;
        Self {
            data: &self.data[data_off..],
            super_scales: &self.super_scales[sup_off..],
            sub_scales: &self.sub_scales[sub_off..],
            super_blocks_per_row: self.super_blocks_per_row,
        }
    }
}

/// Decodes one row of `k6` weights (`bpr` blocks) into element-order signed
/// `i8` (`bpr * 32`) and `f32` scales (`bpr`), matching `build_quant_cache`.
pub fn decode_k6_row(
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    w: &K6Weights<'_>,
    row: usize,
    bpr: usize,
) {
    assert!(dst_q.len() >= bpr * BLOCK && dst_s.len() >= bpr);
    let data_base = row * bpr * K6_BLOCK_BYTES;
    let sub_base = row * bpr;
    let sup_base = row * w.super_blocks_per_row;
    let row_data = &w.data[data_base..data_base + bpr * K6_BLOCK_BYTES];
    let row_sub = &w.sub_scales[sub_base..sub_base + bpr];
    let row_sup = &w.super_scales[sup_base..sup_base + bpr.div_ceil(8)];
    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 {
        // SAFETY: avx2 was detected and all row slices cover `bpr` blocks.
        unsafe { avx2::decode_k6_row(dst_q, dst_s, row_data, row_sup, row_sub, bpr) };
        return;
    }
    let mut sup = 0.0f32;
    for b in 0..bpr {
        if (b & 7) == 0 {
            sup = fp16_to_f32(row_sup[b >> 3]);
        }
        let u6 = row_sub[b] & 0x3F;
        let dst = &mut dst_q[b * BLOCK..(b + 1) * BLOCK];
        if sup == 0.0 || u6 == 0 {
            dst_s[b] = 0.0;
            dst.fill(0);
            continue;
        }
        dst_s[b] = sup * (f32::from(u6) / 32.0);
        let src = &row_data[b * K6_BLOCK_BYTES..(b + 1) * K6_BLOCK_BYTES];
        decode_k6_block_scalar(dst, src);
    }
}

#[inline]
fn decode_k6_block_scalar(dst: &mut [i8], src: &[u8]) {
    for t in 0..8 {
        let b0 = u32::from(src[3 * t]);
        let b1 = u32::from(src[3 * t + 1]);
        let b2 = u32::from(src[3 * t + 2]);
        let word = b0 | (b1 << 8) | (b2 << 16);
        for k in 0..4 {
            let v = ((word >> (k * 6)) & 0x3F) as u8;
            dst[4 * t + k] = ((v << 2) as i8) >> 2;
        }
    }
}

/// Shared float scale-fold over `MAX_BLOCKS_PER_ROW` chunks so cached, raw
/// `q8`, and raw `k6` accumulate in bit-identical order.
#[inline(always)]
fn matvec_fold_rows<D, S>(
    dst: &mut [f32],
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
    mut dot_chunk: D,
    w_scale: S,
) where
    D: FnMut(usize, usize, usize, &[i16], &mut [i32]),
    S: FnMut(usize, usize, usize) -> f32,
{
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );
    assert!(
        x.q16.len() >= blocks_per_row * BLOCK && x.scales.len() >= blocks_per_row,
        "quantized activation too short"
    );

    let mut dots = [0i32; MAX_BLOCKS_PER_ROW];
    let mut w_scale = w_scale;
    for (r, out) in dst.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        let mut start = 0usize;
        while start < blocks_per_row {
            let n = (blocks_per_row - start).min(MAX_BLOCKS_PER_ROW);
            let x_chunk = &x.q16[start * BLOCK..(start + n) * BLOCK];
            dot_chunk(r, start, n, x_chunk, &mut dots[..n]);
            for b in 0..n {
                let ws = w_scale(r, start, b);
                let term = if ws == 0.0 {
                    0.0
                } else {
                    dots[b] as f32 * (ws * x.scales[start + b])
                };
                sum += term;
            }
            start += n;
        }
        *out = sum;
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
    let rows = dst.len();
    assert!(
        q.len() >= rows * blocks_per_row * BLOCK,
        "quant cache too short"
    );
    matvec_fold_rows(
        dst,
        blocks_per_row,
        x,
        cols,
        |r, start, n, x_chunk, out_dots| {
            let base = r * blocks_per_row + start;
            let q_chunk = &q[base * BLOCK..(base + n) * BLOCK];
            dot_blocks(q_chunk, x_chunk, out_dots);
        },
        |r, start, b| w_scale(r * blocks_per_row + start + b),
    );
}

/// Matrix-vector product reading `k6` directly from its packed on-disk bytes.
pub fn matvec_k6(
    dst: &mut [f32],
    w: &K6Weights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let rows = dst.len();
    let super_blocks_per_row = blocks_per_row.div_ceil(8);
    assert!(
        w.super_blocks_per_row >= super_blocks_per_row,
        "k6 super_blocks_per_row too small"
    );
    assert!(
        w.data.len() >= rows * blocks_per_row * K6_BLOCK_BYTES,
        "k6 data payload too short"
    );
    assert!(
        w.sub_scales.len() >= rows * blocks_per_row,
        "k6 sub_scales payload too short"
    );
    assert!(
        w.super_scales.len() >= rows * w.super_blocks_per_row,
        "k6 super_scales payload too short"
    );
    let mut cached_sup = 0.0f32;
    matvec_fold_rows(
        dst,
        blocks_per_row,
        x,
        cols,
        |r, start, n, x_chunk, out_dots| {
            let base = r * blocks_per_row + start;
            let data_chunk = &w.data[base * K6_BLOCK_BYTES..(base + n) * K6_BLOCK_BYTES];
            dot_k6_blocks_x4(data_chunk, x_chunk, out_dots);
        },
        |r, start, b| {
            let block = start + b;
            if b == 0 || (block & 7) == 0 {
                cached_sup = fp16_to_f32(w.super_scales[r * w.super_blocks_per_row + (block >> 3)]);
            }
            let u6 = w.sub_scales[r * blocks_per_row + block] & 0x3F;
            if cached_sup == 0.0 || u6 == 0 {
                0.0
            } else {
                // `dot_k6_blocks_x4` leaves values scaled by 4 (`<< 2`), which
                // cancels identically against dividing the power-of-two sub-scale
                // denominator (`32 * 4 = 128`).
                cached_sup * (f32::from(u6) / 128.0)
            }
        },
    );
}

/// `out[b] = 4 * dot(decode_k6(data[b*24..]), x[b*32..])` so the SIMD unpacker
/// skips arithmetic right-shifting per element.
fn dot_k6_blocks_x4(data: &[u8], x: &[i16], out: &mut [i32]) {
    let blocks = out.len();
    if blocks == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avxvnni {
            // SAFETY: avxvnni implies avx2; lengths checked in matvec_k6.
            unsafe { vnni::dot_k6_blocks_x4(data, x, out) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 detected; lengths checked in matvec_k6.
            unsafe { avx2::dot_k6_blocks_x4(data, x, out) };
            return;
        }
    }
    dot_k6_blocks(data, x, out);
    for o in out.iter_mut() {
        *o *= 4;
    }
}

/// `out[b] = dot(decode_k6(data[b*24..]), x[b*32..])`.
pub fn dot_k6_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
    let blocks = out.len();
    if blocks == 0 {
        return;
    }
    assert!(
        data.len() >= blocks * K6_BLOCK_BYTES,
        "k6 data too short for {blocks} blocks"
    );
    assert!(x.len() >= blocks * BLOCK, "x too short for {blocks} blocks");
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avxvnni {
            // SAFETY: avxvnni implies avx2; lengths checked above.
            unsafe { vnni::dot_k6_blocks(data, x, out) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 detected; lengths checked above.
            unsafe { avx2::dot_k6_blocks(data, x, out) };
            return;
        }
    }
    let mut tmp = [0i8; BLOCK];
    for (b, o) in out.iter_mut().enumerate() {
        let src = &data[b * K6_BLOCK_BYTES..(b + 1) * K6_BLOCK_BYTES];
        decode_k6_block_scalar(&mut tmp, src);
        let mut sum = 0i32;
        for i in 0..BLOCK {
            sum += i32::from(tmp[i]) * i32::from(x[b * BLOCK + i]);
        }
        *o = sum;
    }
}
/// Packed bytes per 32-element `nq4` block: two 4-bit level indices a byte.
pub const NQ4_BLOCK_BYTES: usize = 16;

/// Row `r`'s bf16 group scale for block `b`, widened (exact, and the value
/// the int8 cache stores), from scale bytes. Group sizes are
/// powers of two, so the group is a shift of the block index.
#[inline]
fn group_scale(
    scales: &[u8],
    groups_per_row: usize,
    blocks_per_group: usize,
    r: usize,
    b: usize,
) -> f32 {
    debug_assert!(blocks_per_group.is_power_of_two());
    let at = (r * groups_per_row + (b >> blocks_per_group.trailing_zeros())) * 2;
    mcf::bf16_to_f32(u16::from_le_bytes([scales[at], scales[at + 1]]))
}

/// On-disk `nq4-*` weight view: `rows * blocks_per_row * 16` index bytes
/// (the even element in the low nibble) and one bf16 scale per group of
/// `blocks_per_group` blocks, `groups_per_row` to a row, as bytes so the
/// view needs no alignment.
#[derive(Clone, Copy, Debug)]
pub struct Nq4Weights<'a> {
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub groups_per_row: usize,
    pub blocks_per_group: usize,
}

impl<'a> Nq4Weights<'a> {
    /// The rows from `row0` on.
    #[inline]
    pub fn slice_rows(&self, row0: usize, bpr: usize) -> Self {
        Self {
            data: &self.data[row0 * bpr * NQ4_BLOCK_BYTES..],
            scales: &self.scales[row0 * self.groups_per_row * 2..],
            ..*self
        }
    }

    /// Row `r`'s scale for block `b`: its group's bf16 scale widened, which
    /// is exact and the value the int8 cache stores.
    #[inline]
    fn block_scale(&self, r: usize, b: usize) -> f32 {
        group_scale(
            self.scales,
            self.groups_per_row,
            self.blocks_per_group,
            r,
            b,
        )
    }
}

/// Matrix-vector product reading `nq4` from its packed on-disk bytes. Each
/// block expands to the same int8 levels the cache would hold, so the integer
/// dots and the fold match [`matvec_cached`] exactly while reading 16 bytes a
/// block instead of 32.
///
/// On AVX-VNNI hosts the dots run as `vpdpbusd` over byte planes of the
/// activation, which this call builds; callers that issue many matvecs against
/// one activation build them once with [`nq4_planes`] and use
/// [`matvec_nq4_prepared`].
pub fn matvec_nq4(
    dst: &mut [f32],
    w: &Nq4Weights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let planes = nq4_planes(x, blocks_per_row);
    matvec_nq4_prepared(
        dst,
        w,
        blocks_per_row,
        x,
        cols,
        planes.as_ref().map(Nq4Planes::as_ref_planes),
    );
}

/// [`matvec_nq4`] with the activation planes from [`nq4_planes`] or
/// [`fill_nq4_planes`] for the same `x`; `None` takes the path that reads
/// `x.q16` directly.
pub fn matvec_nq4_prepared(
    dst: &mut [f32],
    w: &Nq4Weights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
    planes: Option<Nq4PlanesRef<'_>>,
) {
    let rows = dst.len();
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );
    assert!(
        x.q16.len() >= blocks_per_row * BLOCK && x.scales.len() >= blocks_per_row,
        "quantized activation too short"
    );
    assert!(
        w.blocks_per_group.is_power_of_two()
            && w.groups_per_row * w.blocks_per_group >= blocks_per_row,
        "nq4 groups do not cover the row"
    );
    assert!(
        w.data.len() >= rows * blocks_per_row * NQ4_BLOCK_BYTES,
        "nq4 data payload too short"
    );
    assert!(
        w.scales.len() >= rows * w.groups_per_row * 2,
        "nq4 scale payload too short"
    );
    #[cfg(target_arch = "x86_64")]
    if let Some(planes) = planes {
        let f = cpu::features();
        let total_pairs = blocks_per_row.div_ceil(2);
        let need = total_pairs * NQ4_PLANE_PAIR_BYTES + NQ4_PLANE_TAG_BYTES;
        assert!(planes.data.len() >= need, "nq4 activation planes too short");
        if planes.is_i8 && matches!(w.blocks_per_group, 1 | 2 | 4 | 8) && f.zmm_vnni() {
            // SAFETY: the zmm VNNI features were detected; `planes` holds exact
            // i8 pairs and bounds were checked above.
            unsafe {
                avx512::matvec_nq4_i8_planes_rows(dst, w, blocks_per_row, x.scales, planes.data);
            }
            return;
        }
        if f.avxvnni {
            if matches!(w.blocks_per_group, 1 | 2 | 4 | 8) && f.fma {
                // SAFETY: avxvnni + fma detected; bounds checked above.
                unsafe {
                    vnni::matvec_nq4_planes_rows(
                        dst,
                        w,
                        blocks_per_row,
                        x.scales,
                        planes.data,
                        planes.is_i8,
                    );
                }
                return;
            }
            matvec_fold_rows(
                dst,
                blocks_per_row,
                x,
                cols,
                |r, start, n, _x_chunk, out_dots| {
                    let base = r * blocks_per_row + start;
                    let data_chunk = &w.data[base * NQ4_BLOCK_BYTES..(base + n) * NQ4_BLOCK_BYTES];
                    // SAFETY: avxvnni detected; `data_chunk` holds `n` blocks and `planes`
                    // covers `blocks_per_row` blocks (`start` is even).
                    unsafe {
                        vnni::dot_nq4_planes(
                            data_chunk,
                            planes.data,
                            planes.blocks,
                            start,
                            planes.is_i8,
                            out_dots,
                        );
                    }
                },
                |r, start, b| w.block_scale(r, start + b),
            );
            return;
        }
        if planes.is_i8 && matches!(w.blocks_per_group, 1 | 2 | 4 | 8) && f.avx2 && f.fma {
            // SAFETY: avx2 + fma detected; `planes` holds exact i8 pairs (`x` in [-128, 127])
            // and bounds were checked above.
            unsafe {
                avx2::matvec_nq4_i8_planes_rows(dst, w, blocks_per_row, x.scales, planes.data);
            }
            return;
        }
    }
    let _ = planes;
    #[cfg(target_arch = "x86_64")]
    if matches!(w.blocks_per_group, 1 | 2 | 4 | 8) && cpu::features().avx2 && cpu::features().fma {
        // SAFETY: avx2 + fma detected; bounds checked above.
        unsafe { avx2::matvec_nq4_rows(dst, w, blocks_per_row, x) };
        return;
    }
    matvec_fold_rows(
        dst,
        blocks_per_row,
        x,
        cols,
        |r, start, n, x_chunk, out_dots| {
            let base = r * blocks_per_row + start;
            let data_chunk = &w.data[base * NQ4_BLOCK_BYTES..(base + n) * NQ4_BLOCK_BYTES];
            dot_nq4_blocks(data_chunk, x_chunk, out_dots);
        },
        |r, start, b| w.block_scale(r, start + b),
    );
}

/// An activation split into the byte planes the `vpdpbusd` `nq4` kernel reads.
#[derive(Debug)]
pub struct Nq4Planes {
    data: Vec<u8>,
    blocks: usize,
    is_i8: bool,
}

/// Borrowed view of activation byte planes built by [`nq4_planes`] or
/// [`fill_nq4_planes`] for the `vpdpbusd` `nq4` kernel.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub struct Nq4PlanesRef<'a> {
    data: &'a [u8],
    blocks: usize,
    is_i8: bool,
}

impl Nq4Planes {
    /// Borrows the underlying byte planes.
    #[inline]
    pub fn as_ref_planes(&self) -> Nq4PlanesRef<'_> {
        Nq4PlanesRef {
            data: &self.data,
            blocks: self.blocks,
            is_i8: self.is_i8,
        }
    }
}

/// Byte length required by [`fill_nq4_planes`] for `blocks_per_row` blocks on
/// this host, or `0` when the host does not use AVX2/AVX-VNNI plane dispatch.
pub fn nq4_planes_bytes(blocks_per_row: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx2 && f.fma {
            return blocks_per_row.div_ceil(2) * NQ4_PLANE_PAIR_BYTES + NQ4_PLANE_TAG_BYTES;
        }
    }
    let _ = blocks_per_row;
    0
}

/// The planes for `x`, or `None` where the host has no AVX2+FMA plane path and
/// [`matvec_nq4_prepared`] reads `x.q16` instead.
pub fn nq4_planes(x: &QuantVec<'_>, blocks_per_row: usize) -> Option<Nq4Planes> {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx2 && f.fma {
            let (data, is_i8) = nq4_activation_planes(&x.q16[..blocks_per_row * BLOCK]);
            return Some(Nq4Planes {
                data,
                blocks: blocks_per_row,
                is_i8,
            });
        }
    }
    let _ = (x, blocks_per_row);
    None
}

/// Borrows already-populated `nq4`/`aq4` byte planes in `src` when the host
/// uses AVX2/AVX-VNNI plane dispatch, matching [`fill_nq4_planes`].
pub(crate) fn nq4_planes_ref<'a>(src: &'a [u8], blocks_per_row: usize) -> Option<Nq4PlanesRef<'a>> {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx2 && f.fma {
            let need = blocks_per_row.div_ceil(2) * NQ4_PLANE_PAIR_BYTES + NQ4_PLANE_TAG_BYTES;
            let is_i8 = src[need - 1] == NQ4_PLANES_MODE_I8;
            return Some(Nq4PlanesRef {
                data: &src[..need],
                blocks: blocks_per_row,
                is_i8,
            });
        }
    }
    let _ = (src, blocks_per_row);
    None
}

/// Splits `x` into byte planes inside caller-owned `dst` when the host uses
/// AVX2/AVX-VNNI plane dispatch, returning a borrowed view, or `None` when the
/// kernel reads `x.q16` directly.
pub fn fill_nq4_planes<'a>(
    dst: &'a mut [u8],
    x: &QuantVec<'_>,
    blocks_per_row: usize,
) -> Option<Nq4PlanesRef<'a>> {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx2 && f.fma {
            let need = blocks_per_row.div_ceil(2) * NQ4_PLANE_PAIR_BYTES + NQ4_PLANE_TAG_BYTES;
            let is_i8 =
                fill_nq4_activation_planes(&mut dst[..need], &x.q16[..blocks_per_row * BLOCK]);
            return Some(Nq4PlanesRef {
                data: &dst[..need],
                blocks: blocks_per_row,
                is_i8,
            });
        }
    }
    let _ = (dst, x, blocks_per_row);
    None
}

/// Bytes of activation planes per pair of blocks in 16-bit two-plane mode.
#[cfg(target_arch = "x86_64")]
const NQ4_PLANE_PAIR_BYTES: usize = 128;

/// Bytes of activation planes per pair of blocks in 8-bit single-plane mode:
/// `[blk A even:16 | blk B even:16 | blk A odd:16 | blk B odd:16]`.
#[cfg(target_arch = "x86_64")]
const NQ4_I8_PAIR_BYTES: usize = 64;

/// Trailing mode tag byte stored at the end of a plane buffer.
#[cfg(target_arch = "x86_64")]
const NQ4_PLANE_TAG_BYTES: usize = 1;

#[cfg(target_arch = "x86_64")]
const NQ4_PLANES_MODE_I16: u8 = 0;

#[cfg(target_arch = "x86_64")]
const NQ4_PLANES_MODE_I8: u8 = 1;

/// Unsigned-biased `nq4` levels (`NQ4_LEVELS[i] + 128`), derived at compile
/// time so the 8-bit `vpdpbusd(w_u8, x_i8)` kernel shifts the bias to `x`
/// (`128 * sum(x_b)` computed once per activation) and runs at 1 `vpdpbusd`
/// per block.
#[cfg(target_arch = "x86_64")]
pub(crate) const NQ4_LEVELS_U8: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (mcf::NQ4_LEVELS[i] as i32 + 128) as u8;
        i += 1;
    }
    t
};

const _: () = assert!(MAX_BLOCKS_PER_ROW.is_multiple_of(2));

/// Packs `x` into `vpdpbusd` activation planes, choosing the 8-bit single-plane
/// layout (`[x_i8 pairs | bias_i32 per block]`, 1 `vpdpbusd`/block) whenever
/// every `x` value lies in `[-128, 127]` (all real model activations from
/// `quantize_activation_blocks`), and falling back to exact 16-bit two-plane
/// layout otherwise. Returns `true` when the 8-bit layout was written.
#[cfg(target_arch = "x86_64")]
fn fill_nq4_activation_planes(planes: &mut [u8], x: &[i16]) -> bool {
    let blocks = x.len() / BLOCK;
    let total_pairs = blocks.div_ceil(2);
    let need = total_pairs * NQ4_PLANE_PAIR_BYTES + NQ4_PLANE_TAG_BYTES;
    assert!(
        planes.len() >= need,
        "nq4 activation plane buffer too short"
    );

    if try_fill_nq4_i8_planes(planes, x, blocks, total_pairs) {
        planes[need - 1] = NQ4_PLANES_MODE_I8;
        return true;
    }

    if !blocks.is_multiple_of(2) {
        let last = (blocks / 2) * NQ4_PLANE_PAIR_BYTES;
        planes[last..last + NQ4_PLANE_PAIR_BYTES].fill(0);
    }
    let start_blk = if cpu::features().avx2 && blocks >= 2 {
        let pairs = blocks / 2;
        // SAFETY: avx2 detected; `x` holds `pairs * 64` i16s and `planes` holds `pairs * 128` bytes.
        unsafe { avx2::fill_nq4_plane_pairs(planes.as_mut_ptr(), x.as_ptr(), pairs) };
        pairs * 2
    } else {
        0
    };
    for blk in start_blk..blocks {
        let base = (blk / 2) * NQ4_PLANE_PAIR_BYTES + (blk % 2) * 16;
        let xs = &x[blk * BLOCK..(blk + 1) * BLOCK];
        for (j, pair) in xs.as_chunks::<2>().0.iter().enumerate() {
            for (parity, &v) in pair.iter().enumerate() {
                let biased = (v as u16) ^ 0x8000;
                planes[base + parity * 32 + j] = biased as u8;
                planes[base + 64 + parity * 32 + j] = (biased >> 8) as u8;
            }
        }
    }
    planes[need - 1] = NQ4_PLANES_MODE_I16;
    false
}

/// Single-pass 8-bit activation plane packer: writes `total_pairs * 64` bytes
/// of pair-order `i8` activations followed by `total_pairs * 2` `i32` block
/// biases (`128 * sum(x_b)`). Returns `false` if any element falls outside
/// `[-128, 127]`.
#[cfg(target_arch = "x86_64")]
fn try_fill_nq4_i8_planes(planes: &mut [u8], x: &[i16], blocks: usize, total_pairs: usize) -> bool {
    let bias_off = total_pairs * NQ4_I8_PAIR_BYTES;
    let start_blk = if cpu::features().avx2 && blocks >= 2 {
        let pairs = blocks / 2;
        // SAFETY: avx2 detected; `x` covers `pairs * 64` i16s and `planes`
        // covers `total_pairs * 64 + total_pairs * 8 <= total_pairs * 128` bytes.
        let ok = unsafe {
            avx2::try_fill_nq4_i8_plane_pairs(
                planes.as_mut_ptr(),
                planes.as_mut_ptr().add(bias_off) as *mut i32,
                x.as_ptr(),
                pairs,
            )
        };
        if !ok {
            return false;
        }
        pairs * 2
    } else {
        0
    };
    if !blocks.is_multiple_of(2) {
        let last = (blocks / 2) * NQ4_I8_PAIR_BYTES;
        planes[last..last + NQ4_I8_PAIR_BYTES].fill(0);
        let pad_bias = bias_off + blocks * 4;
        planes[pad_bias..pad_bias + 4].fill(0);
    }
    for blk in start_blk..blocks {
        let base = (blk / 2) * NQ4_I8_PAIR_BYTES + (blk % 2) * 16;
        let xs = &x[blk * BLOCK..(blk + 1) * BLOCK];
        let mut sum = 0i32;
        for (j, pair) in xs.as_chunks::<2>().0.iter().enumerate() {
            for (parity, &v) in pair.iter().enumerate() {
                if !(-128..=127).contains(&v) {
                    return false;
                }
                sum += i32::from(v);
                planes[base + parity * 32 + j] = (v as i8) as u8;
            }
        }
        let b_at = bias_off + blk * 4;
        planes[b_at..b_at + 4].copy_from_slice(&(sum << 7).to_le_bytes());
    }
    true
}

#[cfg(target_arch = "x86_64")]
fn nq4_activation_planes(x: &[i16]) -> (Vec<u8>, bool) {
    let blocks = x.len() / BLOCK;
    let mut planes = vec![0u8; blocks.div_ceil(2) * NQ4_PLANE_PAIR_BYTES + NQ4_PLANE_TAG_BYTES];
    let is_i8 = fill_nq4_activation_planes(&mut planes, x);
    (planes, is_i8)
}

/// `out[b] = dot(levels(data[b*16..]), x[b*32..])`, the levels being
/// [`mcf::NQ4_LEVELS`] indexed by each nibble.
pub fn dot_nq4_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
    let blocks = out.len();
    if blocks == 0 {
        return;
    }
    assert!(
        data.len() >= blocks * NQ4_BLOCK_BYTES,
        "nq4 data too short for {blocks} blocks"
    );
    assert!(x.len() >= blocks * BLOCK, "x too short for {blocks} blocks");
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avxvnni {
            // SAFETY: avxvnni implies avx2; lengths checked above.
            unsafe { vnni::dot_nq4_blocks(data, x, out) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 detected; lengths checked above.
            unsafe { avx2::dot_nq4_blocks(data, x, out) };
            return;
        }
    }
    for (b, o) in out.iter_mut().enumerate() {
        let src = &data[b * NQ4_BLOCK_BYTES..(b + 1) * NQ4_BLOCK_BYTES];
        let xs = &x[b * BLOCK..(b + 1) * BLOCK];
        let mut sum = 0i32;
        for (pair, &byte) in xs.as_chunks::<2>().0.iter().zip(src) {
            sum += i32::from(mcf::NQ4_LEVELS[usize::from(byte & 0x0F)]) * i32::from(pair[0]);
            sum += i32::from(mcf::NQ4_LEVELS[usize::from(byte >> 4)]) * i32::from(pair[1]);
        }
        *o = sum;
    }
}

/// Expands whole `nq4` blocks (`data.len() / 16` of them) into their int8
/// levels in element order.
pub fn decode_nq4_codes(dst: &mut [i8], data: &[u8]) {
    let blocks = data.len() / NQ4_BLOCK_BYTES;
    assert!(dst.len() >= blocks * BLOCK, "nq4 code buffer too short");
    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 {
        // SAFETY: avx2 detected; `data` holds `blocks * 16` bytes and `dst`
        // `blocks * 32`.
        unsafe { avx2::decode_nq4_codes(dst, data, blocks) };
        return;
    }
    for (out, src) in dst
        .as_chunks_mut::<BLOCK>()
        .0
        .iter_mut()
        .zip(data.as_chunks::<NQ4_BLOCK_BYTES>().0)
    {
        for (pair, &byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            pair[0] = mcf::NQ4_LEVELS[usize::from(byte & 0x0F)];
            pair[1] = mcf::NQ4_LEVELS[usize::from(byte >> 4)];
        }
    }
}

/// Decodes one row into element-order int8 levels (`bpr * 32`) and per-block
/// f32 scales (`bpr`), the values `build_quant_cache` stores.
pub fn decode_nq4_row(
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    w: &Nq4Weights<'_>,
    row: usize,
    bpr: usize,
) {
    assert!(dst_q.len() >= bpr * BLOCK && dst_s.len() >= bpr);
    for (b, slot) in dst_s[..bpr].iter_mut().enumerate() {
        *slot = w.block_scale(row, b);
    }
    let start = row * bpr * NQ4_BLOCK_BYTES;
    decode_nq4_codes(dst_q, &w.data[start..start + bpr * NQ4_BLOCK_BYTES]);
}

/// On-disk `tq-*` weight view: `rows * supers_per_row * 52` bytes of ternary
/// super-blocks (256 elements in 52 bytes) and one bf16 scale per group of
/// `blocks_per_group` blocks, `groups_per_row` to a row, as bytes so the
/// view needs no alignment.
#[derive(Clone, Copy, Debug)]
pub struct TqWeights<'a> {
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub groups_per_row: usize,
    pub blocks_per_group: usize,
    pub supers_per_row: usize,
}

impl<'a> TqWeights<'a> {
    /// The rows from `row0` on.
    #[inline]
    pub fn slice_rows(&self, row0: usize, _bpr: usize) -> Self {
        Self {
            data: &self.data[row0 * self.supers_per_row * mcf::TQ_SUPER_BYTES..],
            scales: &self.scales[row0 * self.groups_per_row * 2..],
            ..*self
        }
    }

    /// Row `r`'s scale for block `b`: its group's bf16 scale widened.
    #[inline]
    fn block_scale(&self, r: usize, b: usize) -> f32 {
        group_scale(
            self.scales,
            self.groups_per_row,
            self.blocks_per_group,
            r,
            b,
        )
    }

    /// Row `r`'s super-blocks from the one holding block `start` on; `start`
    /// is a multiple of eight.
    #[inline]
    fn row_supers(&self, r: usize, start: usize, blocks: usize) -> &'a [u8] {
        debug_assert!(start.is_multiple_of(8));
        let first = r * self.supers_per_row + start / 8;
        &self.data[first * mcf::TQ_SUPER_BYTES..(first + blocks.div_ceil(8)) * mcf::TQ_SUPER_BYTES]
    }
}

/// Matrix-vector product reading `tq` from its packed on-disk bytes. Each
/// block expands to the same ternary int8 codes the cache would hold, so the
/// integer dots and the fold match [`matvec_cached`] exactly while reading
/// 6.5 bytes a block instead of 32.
pub fn matvec_tq(
    dst: &mut [f32],
    w: &TqWeights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let rows = dst.len();
    assert!(
        w.blocks_per_group.is_power_of_two()
            && w.groups_per_row * w.blocks_per_group >= blocks_per_row,
        "tq groups do not cover the row"
    );
    assert!(
        w.supers_per_row >= blocks_per_row.div_ceil(8)
            && w.data.len() >= rows * w.supers_per_row * mcf::TQ_SUPER_BYTES,
        "tq data payload too short"
    );
    assert!(
        w.scales.len() >= rows * w.groups_per_row * 2,
        "tq scale payload too short"
    );
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        assert!(
            x.q16.len() >= blocks_per_row * BLOCK && x.scales.len() >= blocks_per_row,
            "quantized activation too short"
        );
        assert_eq!(
            cols,
            blocks_per_row * BLOCK,
            "tq needs whole 32-element blocks"
        );
        if f.fma && f.avx2 && matches!(w.blocks_per_group, 2 | 4 | 8) {
            // SAFETY: the features were detected; the asserts above cover the
            // data, scale and activation extents the kernel reads.
            unsafe {
                if f.avxvnni {
                    vnni::matvec_tq_rows(dst, w, blocks_per_row, x);
                } else {
                    avx2::matvec_tq_rows(dst, w, blocks_per_row, x);
                }
            }
            return;
        }
    }
    matvec_fold_rows(
        dst,
        blocks_per_row,
        x,
        cols,
        |r, start, n, x_chunk, out_dots| {
            // Chunks start on a multiple of `MAX_BLOCKS_PER_ROW`, which is a
            // multiple of eight (asserted below), so they begin at a
            // super-block.
            dot_tq_blocks(w.row_supers(r, start, n), x_chunk, out_dots);
        },
        |r, start, b| w.block_scale(r, start + b),
    );
}

const _: () = assert!(MAX_BLOCKS_PER_ROW.is_multiple_of(8));

/// `out[b] = dot(codes(block b), x[b*32..])`, the codes being the ternary
/// values of consecutive super-blocks in `data`, which starts at one.
pub fn dot_tq_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
    let blocks = out.len();
    if blocks == 0 {
        return;
    }
    assert!(
        data.len() >= blocks.div_ceil(8) * mcf::TQ_SUPER_BYTES,
        "tq data too short for {blocks} blocks"
    );
    assert!(x.len() >= blocks * BLOCK, "x too short for {blocks} blocks");
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avxvnni {
            // SAFETY: avxvnni implies avx2; lengths checked above.
            unsafe { vnni::dot_tq_blocks(data, x, out) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 detected; lengths checked above.
            unsafe { avx2::dot_tq_blocks(data, x, out) };
            return;
        }
    }
    let mut codes = [0i8; mcf::TQ_SUPER_SIZE];
    for (b, o) in out.iter_mut().enumerate() {
        if b % 8 == 0 {
            let at = b / 8 * mcf::TQ_SUPER_BYTES;
            mcf::decode_tq_super(&mut codes, &data[at..at + mcf::TQ_SUPER_BYTES]);
        }
        let q = &codes[b % 8 * BLOCK..][..BLOCK];
        let xs = &x[b * BLOCK..(b + 1) * BLOCK];
        *o = q
            .iter()
            .zip(xs)
            .map(|(&q, &x)| i32::from(q) * i32::from(x))
            .sum();
    }
}

/// Expands `blocks` blocks of ternary super-blocks (`data` starts at one)
/// into their int8 codes in element order.
pub fn decode_tq_codes(dst: &mut [i8], data: &[u8], blocks: usize) {
    assert!(dst.len() >= blocks * BLOCK, "tq code buffer too short");
    assert!(
        data.len() >= blocks.div_ceil(8) * mcf::TQ_SUPER_BYTES,
        "tq data too short for {blocks} blocks"
    );
    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 {
        // SAFETY: avx2 detected; lengths checked above.
        unsafe { avx2::decode_tq_codes(dst, data, blocks) };
        return;
    }
    let mut codes = [0i8; mcf::TQ_SUPER_SIZE];
    for (s, src) in data
        .as_chunks::<{ mcf::TQ_SUPER_BYTES }>()
        .0
        .iter()
        .take(blocks.div_ceil(8))
        .enumerate()
    {
        mcf::decode_tq_super(&mut codes, src);
        let first = s * 8 * BLOCK;
        let n = (blocks * BLOCK - first).min(mcf::TQ_SUPER_SIZE);
        dst[first..first + n].copy_from_slice(&codes[..n]);
    }
}

/// Decodes one row into element-order ternary codes (`bpr * 32`) and
/// per-block f32 scales (`bpr`), the values `build_quant_cache` stores.
pub fn decode_tq_row(
    dst_q: &mut [i8],
    dst_s: &mut [f32],
    w: &TqWeights<'_>,
    row: usize,
    bpr: usize,
) {
    assert!(dst_q.len() >= bpr * BLOCK && dst_s.len() >= bpr);
    for (b, slot) in dst_s[..bpr].iter_mut().enumerate() {
        *slot = w.block_scale(row, b);
    }
    decode_tq_codes(dst_q, w.row_supers(row, 0, bpr), bpr);
}

/// On-disk `tc2`/`tc3` trellis weight view: `rows * blocks64_per_row *
/// block64_bytes` cyclic trellis bytes in block-64 RHT coordinates, plus
/// bf16 scales per group of `64` or `128` columns.
#[derive(Clone, Copy, Debug)]
pub struct TcWeights<'a> {
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub bits: u32,
    pub blocks64_per_row: usize,
    pub groups_per_row: usize,
    pub blocks_per_group: usize,
}

impl<'a> TcWeights<'a> {
    /// The rows from `row0` on.
    #[inline]
    pub fn slice_rows(&self, row0: usize, _bpr: usize) -> Self {
        let bbytes = mcf::tc_block_bytes(self.bits);
        Self {
            data: &self.data[row0 * self.blocks64_per_row * bbytes..],
            scales: &self.scales[row0 * self.groups_per_row * 2..],
            ..*self
        }
    }

    #[inline]
    pub(crate) fn block_scale(&self, row: usize, block: usize) -> f32 {
        group_scale(
            self.scales,
            self.groups_per_row,
            self.blocks_per_group,
            row,
            block,
        )
    }

    /// Packed bytes for row `row`'s `blocks64_per_row` 64-weight blocks.
    #[inline]
    fn row_data(&self, row: usize) -> &'a [u8] {
        let row_bytes = self.blocks64_per_row * mcf::tc_block_bytes(self.bits);
        &self.data[row * row_bytes..(row + 1) * row_bytes]
    }
}

/// Applies the forward block-64 Randomized Walsh-Hadamard Transform
/// (`H_64 * D`) in place to every full 64-element chunk of `buf`. Any trailing
/// partial chunk (`buf.len() % 64 != 0`) stays in spatial coordinates.
pub fn rht64_forward_in_place(buf: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 && buf.len() >= mcf::TC_BLOCK_SIZE {
        let full = (buf.len() / mcf::TC_BLOCK_SIZE) * mcf::TC_BLOCK_SIZE;
        // SAFETY: avx2 detected; `buf[..full]` is a multiple of 64 floats.
        unsafe { avx2::rht64_forward_slice(&mut buf[..full]) };
        return;
    }
    mcf::rht64_forward_slice_in_place(buf);
}

/// Applies the forward block-64 Randomized Walsh-Hadamard Transform
/// (`H_64 * D`) from `src` into `dst` (both of length `>= cols`).
pub fn rht64_forward_into(dst: &mut [f32], src: &[f32], cols: usize) {
    assert!(src.len() >= cols && dst.len() >= cols);
    dst[..cols].copy_from_slice(&src[..cols]);
    rht64_forward_in_place(&mut dst[..cols]);
}

/// Decodes row `row` of a `tc2`/`tc3` weight matrix into signed `i8` codes in
/// the block-64 RHT basis (`q[..blocks*32]`) and per-32-block `f32` scales
/// (`scales[..blocks]`) for the batched signed GEMM micro-kernels.
pub fn decode_tc_row_q8(
    q: &mut [i8],
    scales: &mut [f32],
    w: &TcWeights<'_>,
    row: usize,
    blocks: usize,
) {
    let blocks64 = blocks.div_ceil(2);
    let bbytes = mcf::tc_block_bytes(w.bits);
    let row_bytes = w.row_data(row);
    assert!(q.len() >= blocks * BLOCK && scales.len() >= blocks);
    assert!(row_bytes.len() >= blocks64 * bbytes);
    for (b, slot) in scales[..blocks].iter_mut().enumerate() {
        *slot = w.block_scale(row, b);
    }
    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 && matches!(w.bits, 2 | 3) {
        // SAFETY: avx2 detected; lengths checked above.
        unsafe { avx2::decode_tc_row_codes(q.as_mut_ptr(), row_bytes.as_ptr(), blocks, w.bits) };
        return;
    }
    let mut codes = [0i8; mcf::TC_BLOCK_SIZE];
    for b64 in 0..blocks64 {
        let src = &row_bytes[b64 * bbytes..(b64 + 1) * bbytes];
        mcf::decode_tc_block_codes(&mut codes, src, w.bits);
        for half in 0..2 {
            let b = b64 * 2 + half;
            if b >= blocks {
                break;
            }
            q[b * BLOCK..(b + 1) * BLOCK].copy_from_slice(&codes[half * BLOCK..(half + 1) * BLOCK]);
        }
    }
}

/// Matrix-vector product reading `tc2`/`tc3` directly from its packed on-disk
/// bytes. `x` MUST already be in the block-64 RHT basis (`rht64_forward_into`).
pub fn matvec_tc(
    dst: &mut [f32],
    w: &TcWeights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let rows = dst.len();
    if rows == 0 {
        return;
    }
    let blocks64 = blocks_per_row.div_ceil(2);
    let bbytes = mcf::tc_block_bytes(w.bits);
    assert!(matches!(w.bits, 2 | 3), "tc bits must be 2 or 3");
    assert!(
        w.blocks64_per_row >= blocks64,
        "tc blocks64_per_row too small"
    );
    assert!(
        w.blocks_per_group.is_power_of_two()
            && w.groups_per_row * w.blocks_per_group >= blocks_per_row,
        "tc groups do not cover the row"
    );
    assert!(
        w.data.len() >= rows * w.blocks64_per_row * bbytes,
        "tc data payload too short"
    );
    assert!(
        w.scales.len() >= rows * w.groups_per_row * 2,
        "tc scale payload too short"
    );
    assert!(x.q16.len() >= blocks_per_row * BLOCK && x.scales.len() >= blocks_per_row);
    let _ = cols;

    #[cfg(target_arch = "x86_64")]
    if matches!(w.blocks_per_group, 2 | 4) {
        let f = cpu::features();
        if f.avx2 && f.fma {
            // SAFETY: avx2 + fma (and avxvnni when selected) detected; bounds verified above.
            unsafe {
                if f.avxvnni {
                    vnni::matvec_tc_rows(dst, w, blocks_per_row, x);
                } else {
                    avx2::matvec_tc_rows(dst, w, blocks_per_row, x);
                }
            }
            return;
        }
    }

    let mut codes = [0i8; mcf::TC_BLOCK_SIZE];
    for (r, slot) in dst.iter_mut().enumerate() {
        let row_bytes = w.row_data(r);
        let mut acc = 0.0f32;
        for b64 in 0..blocks64 {
            let src = &row_bytes[b64 * bbytes..(b64 + 1) * bbytes];
            mcf::decode_tc_block_codes(&mut codes, src, w.bits);
            for half in 0..2 {
                let b = b64 * 2 + half;
                if b >= blocks_per_row {
                    break;
                }
                let q_slice = &codes[half * BLOCK..(half + 1) * BLOCK];
                let x_slice = &x.q16[b * BLOCK..(b + 1) * BLOCK];
                let mut dot = 0i32;
                for (&q, &xv) in q_slice.iter().zip(x_slice) {
                    dot += i32::from(q) * i32::from(xv);
                }
                acc += dot as f32 * (w.block_scale(r, b) * x.scales[b]);
            }
        }
        *slot = acc;
    }
}

/// `aq` asymmetric 4-bit weights (MCF v1.6): unsigned codes two per byte,
/// binary16 scale and bias per group, read straight from the payload.
#[derive(Clone, Copy, Debug)]
pub struct Aq4Weights<'a> {
    pub form: mcf::AqForm,
    /// Binary16 scales, `groups_per_row` per row.
    pub scales: &'a [u8],
    /// Binary16 offsets (`aq4-256`) or minimums (`aq4m-32`).
    pub bias: &'a [u8],
    /// Packed codes, `blocks_per_row * 16` bytes per row.
    pub data: &'a [u8],
    pub group: usize,
    pub groups_per_row: usize,
}

impl<'a> Aq4Weights<'a> {
    /// Splits an `aq` payload into its regions.
    pub fn from_payload(payload: &'a [u8], layout: &mcf::AQPayloadLayout) -> Option<Self> {
        if payload.len() as u64 != layout.total_bytes {
            return None;
        }
        let scale_end = usize::try_from(layout.scale_bytes).ok()?;
        let bias_off = usize::try_from(layout.bias_off).ok()?;
        let data_off = usize::try_from(layout.data_off).ok()?;
        Some(Self {
            form: layout.form,
            scales: &payload[..scale_end],
            bias: &payload[bias_off..bias_off + scale_end],
            data: &payload[data_off..],
            group: layout.group as usize,
            groups_per_row: usize::try_from(layout.groups_per_row).ok()?,
        })
    }

    /// Returns a view starting at `row0`.
    #[inline]
    pub fn slice_rows(&self, row0: usize, bpr: usize) -> Self {
        let g = row0 * self.groups_per_row * 2;
        Self {
            scales: &self.scales[g..],
            bias: &self.bias[g..],
            data: &self.data[row0 * bpr * mcf::AQ4_BLOCK_BYTES..],
            ..*self
        }
    }

    /// `(a, b)` with `w = q * a + b` for group `g` of row `row`.
    #[inline(always)]
    fn affine(&self, row: usize, g: usize) -> (f32, f32) {
        let i = (row * self.groups_per_row + g) * 2;
        let s = u16::from_le_bytes([self.scales[i], self.scales[i + 1]]);
        let b = u16::from_le_bytes([self.bias[i], self.bias[i + 1]]);
        self.form.affine(mcf::fp16_to_f32(s), mcf::fp16_to_f32(b))
    }

    fn check(&self, rows: usize, blocks_per_row: usize) {
        assert!(
            self.group.is_multiple_of(BLOCK) && self.group > 0,
            "aq group must be a multiple of {BLOCK}"
        );
        assert!(
            self.groups_per_row * self.group >= blocks_per_row * BLOCK,
            "aq groups do not cover the row"
        );
        assert!(
            self.data.len() >= rows * blocks_per_row * mcf::AQ4_BLOCK_BYTES,
            "aq data payload too short"
        );
        assert!(
            self.scales.len() >= rows * self.groups_per_row * 2
                && self.bias.len() >= rows * self.groups_per_row * 2,
            "aq scale/bias payload too short"
        );
    }
}

/// Decodes row `row` of `aq` weights into `dst[..cols]`.
pub fn decode_aq4_row(
    w: &Aq4Weights<'_>,
    row: usize,
    blocks_per_row: usize,
    cols: usize,
    dst: &mut [f32],
) {
    w.check(row + 1, blocks_per_row);
    let mut codes = [0u8; mcf::AQ4_BLOCK_SIZE];
    for blk in 0..blocks_per_row {
        let off = (row * blocks_per_row + blk) * mcf::AQ4_BLOCK_BYTES;
        mcf::decode_aq4_block(&mut codes, &w.data[off..off + mcf::AQ4_BLOCK_BYTES]);
        let c0 = blk * BLOCK;
        let (a, b) = w.affine(row, c0 / w.group);
        for (i, &q) in codes.iter().enumerate().take(cols.saturating_sub(c0)) {
            dst[c0 + i] = f32::from(q).mul_add(a, b);
        }
    }
}

/// `dst = W x` for `aq` weights against a block-quantized activation `x`.
///
/// With `w = q * a + b` per group and `x = xs * xq` per block,
/// `sum_i w_i x_i = xs * (a * dot(q, xq) + b * sum(xq))`. On x86-64 AVX2/VNNI
/// hosts, builds activation byte planes once in thread-local scratch (zero
/// per-call heap allocations) and forwards to [`matvec_aq4_prepared`].
pub fn matvec_aq4(
    dst: &mut [f32],
    w: &Aq4Weights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let rows = dst.len();
    if rows == 0 {
        return;
    }
    w.check(rows, blocks_per_row);
    assert!(x.q16.len() >= blocks_per_row * BLOCK && x.scales.len() >= blocks_per_row);
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        let bpg = w.group / BLOCK;
        if f.avx2 && f.fma && f.f16c && matches!(bpg, 1 | 2 | 4 | 8) {
            thread_local! {
                static AQ4_PLANES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            let need = nq4_planes_bytes(blocks_per_row);
            let handled = AQ4_PLANES.with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < need {
                    buf.resize(need, 0);
                }
                if let Some(planes) = fill_nq4_planes(&mut buf[..need], x, blocks_per_row)
                    && planes.is_i8
                {
                    matvec_aq4_prepared(dst, w, blocks_per_row, x, cols, Some(planes));
                    return true;
                }
                false
            });
            if handled {
                return;
            }
        }
    }
    matvec_aq4_prepared(dst, w, blocks_per_row, x, cols, None);
}

/// [`matvec_aq4`] reusing activation byte planes built once for `x`.
pub fn matvec_aq4_prepared(
    dst: &mut [f32],
    w: &Aq4Weights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
    planes: Option<Nq4PlanesRef<'_>>,
) {
    let rows = dst.len();
    if rows == 0 {
        return;
    }
    w.check(rows, blocks_per_row);
    assert!(x.q16.len() >= blocks_per_row * BLOCK && x.scales.len() >= blocks_per_row);
    let _ = cols;

    #[cfg(target_arch = "x86_64")]
    if let Some(planes) = planes {
        let f = cpu::features();
        let bpg = w.group / BLOCK;
        let total_pairs = blocks_per_row.div_ceil(2);
        let need = total_pairs * NQ4_PLANE_PAIR_BYTES + NQ4_PLANE_TAG_BYTES;
        assert!(planes.data.len() >= need, "aq4 activation planes too short");
        if planes.is_i8 && f.avx2 && f.fma && f.f16c && matches!(bpg, 1 | 2 | 4 | 8) {
            // SAFETY: avx2 + fma + f16c (and avxvnni when selected) detected;
            // `planes` holds exact i8 pairs (`x` in [-128, 127]) and bounds
            // were verified above.
            unsafe {
                if f.zmm_vnni() {
                    avx512::matvec_aq4_planes_rows(dst, w, blocks_per_row, x.scales, planes.data);
                } else if f.avxvnni {
                    vnni::matvec_aq4_planes_rows(dst, w, blocks_per_row, x.scales, planes.data);
                } else {
                    avx2::matvec_aq4_planes_rows(dst, w, blocks_per_row, x.scales, planes.data);
                }
            }
            return;
        }
    }
    let _ = planes;

    // Zero-allocation stack-chunked fallback for non-AVX2 hosts, wide i16
    // activations outside [-128, 127], or unusual group widths.
    const CHUNK: usize = 64;
    let mut xsum = [0i32; CHUNK];
    let mut q = [0i8; CHUNK * BLOCK];
    let mut dots = [0i32; CHUNK];
    let mut codes = [0u8; mcf::AQ4_BLOCK_SIZE];
    let bpg = w.group / BLOCK;
    dst.fill(0.0);
    let mut start = 0usize;
    while start < blocks_per_row {
        let n = (blocks_per_row - start).min(CHUNK);
        for (k, slot) in xsum[..n].iter_mut().enumerate() {
            let blk = start + k;
            *slot = x.q16[blk * BLOCK..(blk + 1) * BLOCK]
                .iter()
                .map(|&v| i32::from(v))
                .sum();
        }
        let x_chunk = &x.q16[start * BLOCK..(start + n) * BLOCK];
        for (row, out) in dst.iter_mut().enumerate() {
            let base = (row * blocks_per_row + start) * mcf::AQ4_BLOCK_BYTES;
            for (k, qb) in q[..n * BLOCK]
                .as_chunks_mut::<BLOCK>()
                .0
                .iter_mut()
                .enumerate()
            {
                let off = base + k * mcf::AQ4_BLOCK_BYTES;
                mcf::decode_aq4_block(&mut codes, &w.data[off..off + mcf::AQ4_BLOCK_BYTES]);
                for (d, &c) in qb.iter_mut().zip(&codes) {
                    *d = c as i8;
                }
            }
            dot_blocks(&q[..n * BLOCK], x_chunk, &mut dots[..n]);
            let mut acc = *out;
            let mut k = 0usize;
            while k < n {
                let blk = start + k;
                let g = blk / bpg;
                let (a, b) = w.affine(row, g);
                let g_end = ((g + 1) * bpg).min(start + n) - start;
                while k < g_end {
                    let b_abs = start + k;
                    acc += x.scales[b_abs] * (a * dots[k] as f32 + b * xsum[k] as f32);
                    k += 1;
                }
            }
            *out = acc;
        }
        start += n;
    }
}

/// A weight decoded from its packed on-disk form inside the matvec, with no
/// resident int8 copy.
#[derive(Clone, Copy, Debug)]
pub enum DecodedWeights<'a> {
    Q8(Q8Weights<'a>),
    K6(K6Weights<'a>),
    Nq4(Nq4Weights<'a>),
    Tq(TqWeights<'a>),
    Tc(TcWeights<'a>),
    Aq4(Aq4Weights<'a>),
}

impl<'a> DecodedWeights<'a> {
    /// The rows from `row0` on.
    #[inline]
    pub fn slice_rows(&self, row0: usize, bpr: usize) -> Self {
        match self {
            Self::Q8(w) => Self::Q8(w.slice_rows(row0, bpr)),
            Self::K6(w) => Self::K6(w.slice_rows(row0, bpr)),
            Self::Nq4(w) => Self::Nq4(w.slice_rows(row0, bpr)),
            Self::Tq(w) => Self::Tq(w.slice_rows(row0, bpr)),
            Self::Tc(w) => Self::Tc(w.slice_rows(row0, bpr)),
            Self::Aq4(w) => Self::Aq4(w.slice_rows(row0, bpr)),
        }
    }

    /// `dst = W x` over `dst.len()` rows.
    pub fn matvec(&self, dst: &mut [f32], blocks_per_row: usize, x: &QuantVec<'_>, cols: usize) {
        match self {
            Self::Q8(w) => matvec_raw_q8(dst, w, blocks_per_row, x, cols),
            Self::K6(w) => matvec_k6(dst, w, blocks_per_row, x, cols),
            Self::Nq4(w) => matvec_nq4(dst, w, blocks_per_row, x, cols),
            Self::Tq(w) => matvec_tq(dst, w, blocks_per_row, x, cols),
            Self::Tc(w) => matvec_tc(dst, w, blocks_per_row, x, cols),
            Self::Aq4(w) => matvec_aq4(dst, w, blocks_per_row, x, cols),
        }
    }

    /// [`Self::matvec`] reusing activation planes built once for `x`; `nq4`
    /// and `aq4` read them.
    pub fn matvec_prepared(
        &self,
        dst: &mut [f32],
        blocks_per_row: usize,
        x: &QuantVec<'_>,
        cols: usize,
        planes: Option<Nq4PlanesRef<'_>>,
    ) {
        match self {
            Self::Q8(w) => matvec_raw_q8(dst, w, blocks_per_row, x, cols),
            Self::K6(w) => matvec_k6(dst, w, blocks_per_row, x, cols),
            Self::Nq4(w) => matvec_nq4_prepared(dst, w, blocks_per_row, x, cols, planes),
            Self::Tq(w) => matvec_tq(dst, w, blocks_per_row, x, cols),
            Self::Tc(w) => matvec_tc(dst, w, blocks_per_row, x, cols),
            Self::Aq4(w) => matvec_aq4_prepared(dst, w, blocks_per_row, x, cols, planes),
        }
    }

    /// Whether [`Self::matvec_prepared`] can use planes for this weight.
    pub fn wants_planes(&self) -> bool {
        matches!(self, Self::Nq4(_) | Self::Aq4(_))
    }

    /// Whether the weight lives in block-64 RHT coordinates (`tc2`/`tc3`), so
    /// the caller must transform `x` with [`rht64_forward_into`] first.
    pub fn wants_rht64(&self) -> bool {
        matches!(self, Self::Tc(_))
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
        if f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni {
            // SAFETY: the four features were detected at runtime; lengths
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
    #[cfg(target_arch = "aarch64")]
    {
        if cpu::features().neon {
            // SAFETY: neon detected; lengths checked above.
            unsafe { neon::dot_blocks(q, x, out) };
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
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_i32x8(v: std::arch::x86_64::__m256i) -> i32 {
    let mut t = [0i32; 8];
    // SAFETY: t is eight i32 wide.
    unsafe { std::arch::x86_64::_mm256_storeu_si256(t.as_mut_ptr().cast(), v) };
    // Integer addition is exact and associative, so this order is safe to keep.
    t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline(always)]
    pub(super) unsafe fn load_i8x16_as_i16(p: *const i8) -> __m256i {
        // SAFETY: the caller guarantees 16 readable bytes at `p`.
        unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i)) }
    }

    #[inline(always)]
    pub(super) unsafe fn load_i16x16(p: *const i16) -> __m256i {
        // SAFETY: the caller guarantees 16 readable i16 at `p`.
        unsafe { _mm256_loadu_si256(p as *const __m256i) }
    }

    /// Unpacks one 24-byte `k6` block into 32 signed bytes scaled by 4 (`[-128, 124]`).
    #[inline(always)]
    unsafe fn unpack_k6_shl2(src: *const u8) -> __m256i {
        // SAFETY: caller guarantees 24 readable bytes at `src`.
        unsafe {
            let lo_in = _mm_loadu_si128(src as *const __m128i);
            let hi_in = _mm_loadu_si128(src.add(8) as *const __m128i);
            let raw = _mm256_set_m128i(hi_in, lo_in);
            let shuf = _mm256_setr_epi8(
                0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11, //
                4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14, 14, 15,
            );
            let w = _mm256_shuffle_epi8(raw, shuf);
            let t0 = _mm256_and_si256(_mm256_slli_epi32(w, 2), _mm256_set1_epi32(0x0000_00FC));
            let t1 = _mm256_and_si256(_mm256_slli_epi32(w, 4), _mm256_set1_epi32(0x0000_FC00));
            let t2 = _mm256_and_si256(_mm256_srli_epi32(w, 2), _mm256_set1_epi32(0x00FC_0000));
            let t3 = _mm256_and_si256(w, _mm256_set1_epi32(0xFC00_0000u32 as i32));
            _mm256_or_si256(_mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3))
        }
    }

    /// Unpacks one 24-byte `k6` block into 32 signed 16-bit values `[-128, 124]` (`v * 4`).
    #[inline(always)]
    pub(super) unsafe fn unpack_k6_i16x32_x4(src: *const u8) -> (__m256i, __m256i) {
        // SAFETY: caller guarantees 24 readable bytes at `src`.
        unsafe {
            let q_shl2 = unpack_k6_shl2(src);
            let q_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q_shl2));
            let q_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q_shl2));
            (q_lo, q_hi)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_k6_row(
        dst_q: &mut [i8],
        dst_s: &mut [f32],
        row_data: &[u8],
        row_sup: &[u16],
        row_sub: &[u8],
        bpr: usize,
    ) {
        // SAFETY: caller guarantees `avx2` and all slices cover `bpr` blocks.
        unsafe {
            let zero = _mm256_setzero_si256();
            let shuf = _mm256_setr_epi8(
                0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11, //
                4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14, 14, 15,
            );
            let m0 = _mm256_set1_epi32(0x0000_003F);
            let m1 = _mm256_set1_epi32(0x0000_3F00);
            let m2 = _mm256_set1_epi32(0x003F_0000);
            let m3 = _mm256_set1_epi32(0x3F00_0000);
            let sign_bit = _mm256_set1_epi8(0x20);
            let mut sup = 0.0f32;
            for b in 0..bpr {
                if (b & 7) == 0 {
                    sup = super::fp16_to_f32(*row_sup.get_unchecked(b >> 3));
                }
                let u6 = *row_sub.get_unchecked(b) & 0x3F;
                let dst = dst_q.as_mut_ptr().add(b * super::BLOCK) as *mut __m256i;
                if sup == 0.0 || u6 == 0 {
                    *dst_s.get_unchecked_mut(b) = 0.0;
                    _mm256_storeu_si256(dst, zero);
                    continue;
                }
                *dst_s.get_unchecked_mut(b) = sup * (f32::from(u6) / 32.0);
                let src = row_data.as_ptr().add(b * super::K6_BLOCK_BYTES);
                let lo_in = _mm_loadu_si128(src as *const __m128i);
                let hi_in = _mm_loadu_si128(src.add(8) as *const __m128i);
                let raw = _mm256_set_m128i(hi_in, lo_in);
                let w = _mm256_shuffle_epi8(raw, shuf);
                let t0 = _mm256_and_si256(w, m0);
                let t1 = _mm256_and_si256(_mm256_slli_epi32(w, 2), m1);
                let t2 = _mm256_and_si256(_mm256_srli_epi32(w, 4), m2);
                let t3 = _mm256_and_si256(_mm256_srli_epi32(w, 2), m3);
                let u6_bytes = _mm256_or_si256(_mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3));
                let signed = _mm256_sub_epi8(_mm256_xor_si256(u6_bytes, sign_bit), sign_bit);
                _mm256_storeu_si256(dst, signed);
            }
        }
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
                *o = super::reduce_i32x8(_mm256_add_epi32(pair0, pair1));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_k6_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds `out.len() * 24` bytes and `x` holds `out.len() * 32`.
        unsafe {
            for (b, o) in out.iter_mut().enumerate() {
                let (q0, q1) = unpack_k6_i16x32_x4(data.as_ptr().add(b * super::K6_BLOCK_BYTES));
                let base = b * super::BLOCK;
                let x0 = load_i16x16(x.as_ptr().add(base));
                let x1 = load_i16x16(x.as_ptr().add(base + 16));
                let pair0 = _mm256_madd_epi16(_mm256_srai_epi16(q0, 2), x0);
                let pair1 = _mm256_madd_epi16(_mm256_srai_epi16(q1, 2), x1);
                *o = super::reduce_i32x8(_mm256_add_epi32(pair0, pair1));
            }
        }
    }

    /// `out[b] = dot(unpack(data + b * bytes), x[b*32..])` for a block
    /// unpacker yielding 32 sign-extended weights in element order.
    #[target_feature(enable = "avx2")]
    unsafe fn dot_unpacked<F>(data: &[u8], bytes: usize, x: &[i16], out: &mut [i32], unpack: F)
    where
        F: Fn(*const u8) -> (__m256i, __m256i),
    {
        // SAFETY: the caller checked `data` holds `out.len() * bytes` bytes,
        // all `unpack` reads, and `x` holds `out.len() * 32` values.
        unsafe {
            for (b, o) in out.iter_mut().enumerate() {
                let (q0, q1) = unpack(data.as_ptr().add(b * bytes));
                let base = b * super::BLOCK;
                let x0 = load_i16x16(x.as_ptr().add(base));
                let x1 = load_i16x16(x.as_ptr().add(base + 16));
                let pair0 = _mm256_madd_epi16(q0, x0);
                let pair1 = _mm256_madd_epi16(q1, x1);
                *o = super::reduce_i32x8(_mm256_add_epi32(pair0, pair1));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_k6_blocks_x4(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds `out.len() * 24` bytes and `x` holds `out.len() * 32`.
        unsafe {
            dot_unpacked(data, super::K6_BLOCK_BYTES, x, out, |p| {
                unpack_k6_i16x32_x4(p)
            })
        }
    }

    /// Unpacks one 16-byte `nq4` block into its 32 levels as signed 16-bit
    /// values in element order: split the nibbles, interleave low and high so
    /// element `2i` precedes `2i+1`, and look each index up in the level
    /// table with one byte shuffle.
    #[inline(always)]
    pub(super) unsafe fn unpack_nq4_i16x32(src: *const u8) -> (__m256i, __m256i) {
        // SAFETY: the caller guarantees 16 readable bytes at `src`.
        unsafe {
            let (first, second) = nq4_levels_i8x32(src);
            (_mm256_cvtepi8_epi16(first), _mm256_cvtepi8_epi16(second))
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn try_fill_nq4_i8_plane_pairs(
        planes: *mut u8,
        bias_out: *mut i32,
        x: *const i16,
        pairs: usize,
    ) -> bool {
        // SAFETY: caller ensures `x` has `pairs * 64` i16s, `planes` has
        // `pairs * 64` bytes, and `bias_out` has `pairs * 2` i32 slots.
        unsafe {
            let c128 = _mm256_set1_epi16(128);
            let hi_mask = _mm256_set1_epi16(-256);
            let ones_i16 = _mm256_set1_epi16(1);
            let shuf = _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, //
                0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            );
            let mut overflow = _mm256_setzero_si256();
            for p in 0..pairs {
                let xp = x.add(p * 64);
                let a0 = _mm256_loadu_si256(xp.cast());
                let a1 = _mm256_loadu_si256(xp.add(16).cast());
                let b0 = _mm256_loadu_si256(xp.add(32).cast());
                let b1 = _mm256_loadu_si256(xp.add(48).cast());
                let oa = _mm256_or_si256(_mm256_add_epi16(a0, c128), _mm256_add_epi16(a1, c128));
                let ob = _mm256_or_si256(_mm256_add_epi16(b0, c128), _mm256_add_epi16(b1, c128));
                overflow =
                    _mm256_or_si256(overflow, _mm256_and_si256(_mm256_or_si256(oa, ob), hi_mask));
                let pa = _mm256_permute4x64_epi64(_mm256_packs_epi16(a0, a1), 0xD8);
                let pb = _mm256_permute4x64_epi64(_mm256_packs_epi16(b0, b1), 0xD8);
                let pa_pair = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(pa, shuf), 0xD8);
                let pb_pair = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(pb, shuf), 0xD8);
                let pp = planes.add(p * super::NQ4_I8_PAIR_BYTES);
                _mm256_storeu_si256(pp.cast(), _mm256_permute2x128_si256(pa_pair, pb_pair, 0x20));
                _mm256_storeu_si256(
                    pp.add(32).cast(),
                    _mm256_permute2x128_si256(pa_pair, pb_pair, 0x31),
                );
                let sa = _mm256_madd_epi16(_mm256_add_epi16(a0, a1), ones_i16);
                let sb = _mm256_madd_epi16(_mm256_add_epi16(b0, b1), ones_i16);
                let h = _mm256_hadd_epi32(sa, sb);
                let s128 =
                    _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
                let bias_ab = _mm_slli_epi32(_mm_hadd_epi32(s128, s128), 7);
                _mm_storel_epi64(bias_out.add(p * 2).cast(), bias_ab);
            }
            _mm256_testz_si256(overflow, overflow) != 0
        }
    }

    /// One 16-byte `nq4` block as its 32 int8 levels, elements 0..16 then
    /// 16..32.
    #[target_feature(enable = "avx2")]
    pub unsafe fn fill_nq4_plane_pairs(planes: *mut u8, x: *const i16, pairs: usize) {
        // SAFETY: caller ensures `x` has `pairs * 64` i16s and `planes` has `pairs * 128` bytes.
        unsafe {
            let bias = _mm256_set1_epi16(-32768);
            let shuf = _mm256_setr_epi8(
                0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15, 0, 4, 8, 12, 2, 6, 10, 14, 1,
                5, 9, 13, 3, 7, 11, 15,
            );
            let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for p in 0..pairs {
                let xp = x.add(p * 64);
                let pp = planes.add(p * super::NQ4_PLANE_PAIR_BYTES);
                let a0 = _mm256_xor_si256(_mm256_loadu_si256(xp.cast()), bias);
                let a1 = _mm256_xor_si256(_mm256_loadu_si256(xp.add(16).cast()), bias);
                let b0 = _mm256_xor_si256(_mm256_loadu_si256(xp.add(32).cast()), bias);
                let b1 = _mm256_xor_si256(_mm256_loadu_si256(xp.add(48).cast()), bias);
                let pa0 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(a0, shuf), perm);
                let pa1 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(a1, shuf), perm);
                let pb0 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(b0, shuf), perm);
                let pb1 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(b1, shuf), perm);
                let a_ev = _mm256_unpacklo_epi64(pa0, pa1);
                let a_od = _mm256_unpackhi_epi64(pa0, pa1);
                let b_ev = _mm256_unpacklo_epi64(pb0, pb1);
                let b_od = _mm256_unpackhi_epi64(pb0, pb1);
                _mm256_storeu_si256(pp.cast(), _mm256_permute2x128_si256(a_ev, b_ev, 0x20));
                _mm256_storeu_si256(
                    pp.add(32).cast(),
                    _mm256_permute2x128_si256(a_od, b_od, 0x20),
                );
                _mm256_storeu_si256(
                    pp.add(64).cast(),
                    _mm256_permute2x128_si256(a_ev, b_ev, 0x31),
                );
                _mm256_storeu_si256(
                    pp.add(96).cast(),
                    _mm256_permute2x128_si256(a_od, b_od, 0x31),
                );
            }
        }
    }

    #[inline(always)]
    unsafe fn nq4_levels_i8x32(src: *const u8) -> (__m128i, __m128i) {
        // SAFETY: the caller guarantees 16 readable bytes at `src`; the table
        // is exactly 16 bytes.
        unsafe {
            let v = _mm_loadu_si128(src as *const __m128i);
            let mask = _mm_set1_epi8(0x0F);
            let lo = _mm_and_si128(v, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
            let table = _mm_loadu_si128(mcf::NQ4_LEVELS.as_ptr() as *const __m128i);
            (
                _mm_shuffle_epi8(table, _mm_unpacklo_epi8(lo, hi)),
                _mm_shuffle_epi8(table, _mm_unpackhi_epi8(lo, hi)),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_nq4_codes(dst: &mut [i8], data: &[u8], blocks: usize) {
        // SAFETY: the caller checked `data` holds `blocks * 16` bytes and
        // `dst` `blocks * 32`.
        unsafe {
            for b in 0..blocks {
                let (first, second) =
                    nq4_levels_i8x32(data.as_ptr().add(b * super::NQ4_BLOCK_BYTES));
                let out = dst.as_mut_ptr().add(b * super::BLOCK) as *mut __m128i;
                _mm_storeu_si128(out, first);
                _mm_storeu_si128(out.add(1), second);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_nq4_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds `out.len() * 16` bytes and `x` holds `out.len() * 32`.
        unsafe {
            dot_unpacked(data, super::NQ4_BLOCK_BYTES, x, out, |p| {
                unpack_nq4_i16x32(p)
            })
        }
    }

    #[inline(always)]
    pub(super) unsafe fn load_bf16_scales_x8<const BPG: usize>(
        scales: *const u8,
        b: usize,
    ) -> __m256 {
        const { assert!(BPG == 1 || BPG == 2 || BPG == 4 || BPG == 8) };
        // SAFETY: caller guarantees `scales` covers the groups of `b..b+8`
        // with `b` divisible by 8.
        unsafe {
            match BPG {
                1 => {
                    let raw = _mm_loadu_si128(scales.add(b * 2) as *const __m128i);
                    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw)))
                }
                2 => {
                    let raw = _mm_loadl_epi64(scales.add((b / 2) * 2) as *const __m128i);
                    let dup = _mm_unpacklo_epi16(raw, raw);
                    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(dup)))
                }
                4 => {
                    let p = scales.add((b / 4) * 2);
                    let g0 = u32::from(u16::from_le_bytes([*p, *p.add(1)])) << 16;
                    let g1 = u32::from(u16::from_le_bytes([*p.add(2), *p.add(3)])) << 16;
                    _mm256_castsi256_ps(_mm256_set_m128i(
                        _mm_set1_epi32(g1 as i32),
                        _mm_set1_epi32(g0 as i32),
                    ))
                }
                _ => {
                    let p = scales.add((b / 8) * 2);
                    let bits = u32::from(u16::from_le_bytes([*p, *p.add(1)])) << 16;
                    _mm256_set1_ps(f32::from_bits(bits))
                }
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn load_fp16_scales_x8<const BPG: usize>(
        scales: *const u8,
        b: usize,
    ) -> __m256 {
        const { assert!(BPG == 1 || BPG == 2 || BPG == 4 || BPG == 8) };
        // SAFETY: caller verified F16C and `scales` covers the groups of
        // `b..b+8` with `b` divisible by 8.
        unsafe {
            match BPG {
                1 => _mm256_cvtph_ps(_mm_loadu_si128(scales.add(b * 2) as *const __m128i)),
                2 => {
                    let raw = _mm_loadl_epi64(scales.add((b / 2) * 2) as *const __m128i);
                    _mm256_cvtph_ps(_mm_unpacklo_epi16(raw, raw))
                }
                4 => {
                    let raw = _mm_cvtsi32_si128(core::ptr::read_unaligned(
                        scales.add((b / 4) * 2) as *const i32
                    ));
                    let f = _mm_cvtph_ps(raw);
                    let lo = _mm_shuffle_ps::<0x00>(f, f);
                    let hi = _mm_shuffle_ps::<0x55>(f, f);
                    _mm256_set_m128(hi, lo)
                }
                _ => {
                    let bits = core::ptr::read_unaligned(scales.add((b / 8) * 2) as *const u16);
                    let f = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits)));
                    _mm256_broadcastss_ps(f)
                }
            }
        }
    }

    /// Pair-of-blocks 4-bit dot kernel trait; `#[inline(always)]` trait methods
    /// inline cleanly into `#[target_feature]` callers (unlike closures, which
    /// do not inherit target features and can outline with `vzeroupper`).
    pub(super) trait Pair4Dot {
        type State: Copy;
        unsafe fn pair1(state: Self::State, v: __m256i, pp: *const u8) -> __m256i;
        unsafe fn pair2(
            state: Self::State,
            v0: __m256i,
            v1: __m256i,
            pp: *const u8,
        ) -> (__m256i, __m256i);
    }

    /// 8-block + 1-block float scale-fold trait for [`planes_4bit_rows_with`].
    pub(super) trait Fold4Row {
        unsafe fn fold8(&self, r: usize, b: usize, i_dots: __m256i, acc: __m256) -> __m256;
        unsafe fn fold1(&self, r: usize, b: usize, d: i32) -> f32;
    }

    /// Shared 2-row + 1-row matvec skeleton over 16-byte 4-bit blocks
    /// (`nq4` and `aq4`) reading pair-order byte planes.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) unsafe fn planes_4bit_rows_with<
        const PAIR_STRIDE: usize,
        D: Pair4Dot,
        F: Fold4Row,
    >(
        dst: &mut [f32],
        data_ptr: *const u8,
        blocks: usize,
        pp: *const u8,
        dot_state: D::State,
        fold: &F,
    ) {
        const { assert!(super::NQ4_BLOCK_BYTES == mcf::AQ4_BLOCK_BYTES) };
        let row_data_bytes = blocks * super::NQ4_BLOCK_BYTES;
        let rows = dst.len();
        // SAFETY: caller verified AVX2+FMA and all buffer extents.
        unsafe {
            let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            let mut r = 0usize;
            while r + 2 <= rows {
                let dp0 = data_ptr.add(r * row_data_bytes);
                let dp1 = dp0.add(row_data_bytes);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= blocks {
                    if b + 16 <= blocks {
                        _mm_prefetch(dp0.add((b + 16) * 16) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(dp0.add((b + 16) * 16 + 64) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(dp1.add((b + 16) * 16) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(dp1.add((b + 16) * 16 + 64) as *const i8, _MM_HINT_T0);
                    }
                    let p_b = pp.add((b / 2) * PAIR_STRIDE);
                    let (a0, b0) = D::pair2(
                        dot_state,
                        _mm256_loadu_si256(dp0.add(b * 16) as *const __m256i),
                        _mm256_loadu_si256(dp1.add(b * 16) as *const __m256i),
                        p_b,
                    );
                    let (a1, b1) = D::pair2(
                        dot_state,
                        _mm256_loadu_si256(dp0.add((b + 2) * 16) as *const __m256i),
                        _mm256_loadu_si256(dp1.add((b + 2) * 16) as *const __m256i),
                        p_b.add(PAIR_STRIDE),
                    );
                    let h1a = _mm256_hadd_epi32(a0, a1);
                    let h1b = _mm256_hadd_epi32(b0, b1);
                    let (a2, b2) = D::pair2(
                        dot_state,
                        _mm256_loadu_si256(dp0.add((b + 4) * 16) as *const __m256i),
                        _mm256_loadu_si256(dp1.add((b + 4) * 16) as *const __m256i),
                        p_b.add(2 * PAIR_STRIDE),
                    );
                    let (a3, b3) = D::pair2(
                        dot_state,
                        _mm256_loadu_si256(dp0.add((b + 6) * 16) as *const __m256i),
                        _mm256_loadu_si256(dp1.add((b + 6) * 16) as *const __m256i),
                        p_b.add(3 * PAIR_STRIDE),
                    );
                    let h2a = _mm256_hadd_epi32(a2, a3);
                    let h2b = _mm256_hadd_epi32(b2, b3);
                    let i0 = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(h1a, h2a), order);
                    let i1 = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(h1b, h2b), order);
                    acc0 = fold.fold8(r, b, i0, acc0);
                    acc1 = fold.fold8(r + 1, b, i1, acc1);
                    b += 8;
                }
                let mut s0 = hsum_ps(acc0);
                let mut s1 = hsum_ps(acc1);
                while b < blocks {
                    let (v0, v1) = if b + 2 <= blocks {
                        (
                            _mm256_loadu_si256(dp0.add(b * 16) as *const __m256i),
                            _mm256_loadu_si256(dp1.add(b * 16) as *const __m256i),
                        )
                    } else {
                        let mut t0 = [0u8; 32];
                        let mut t1 = [0u8; 32];
                        core::ptr::copy_nonoverlapping(dp0.add(b * 16), t0.as_mut_ptr(), 16);
                        core::ptr::copy_nonoverlapping(dp1.add(b * 16), t1.as_mut_ptr(), 16);
                        (
                            _mm256_loadu_si256(t0.as_ptr() as *const __m256i),
                            _mm256_loadu_si256(t1.as_ptr() as *const __m256i),
                        )
                    };
                    let (t0, t1) = D::pair2(dot_state, v0, v1, pp.add((b / 2) * PAIR_STRIDE));
                    let red0 = _mm256_hadd_epi32(_mm256_hadd_epi32(t0, t0), t0);
                    let red1 = _mm256_hadd_epi32(_mm256_hadd_epi32(t1, t1), t1);
                    s0 += fold.fold1(r, b, _mm256_extract_epi32::<0>(red0));
                    s1 += fold.fold1(r + 1, b, _mm256_extract_epi32::<0>(red1));
                    if b + 1 < blocks {
                        s0 += fold.fold1(r, b + 1, _mm256_extract_epi32::<4>(red0));
                        s1 += fold.fold1(r + 1, b + 1, _mm256_extract_epi32::<4>(red1));
                    }
                    b += 2;
                }
                *dst.get_unchecked_mut(r) = s0;
                *dst.get_unchecked_mut(r + 1) = s1;
                r += 2;
            }
            if r < rows {
                let dp = data_ptr.add(r * row_data_bytes);
                let mut acc = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= blocks {
                    let p_b = pp.add((b / 2) * PAIR_STRIDE);
                    let t0 = D::pair1(
                        dot_state,
                        _mm256_loadu_si256(dp.add(b * 16) as *const __m256i),
                        p_b,
                    );
                    let t1 = D::pair1(
                        dot_state,
                        _mm256_loadu_si256(dp.add((b + 2) * 16) as *const __m256i),
                        p_b.add(PAIR_STRIDE),
                    );
                    let t2 = D::pair1(
                        dot_state,
                        _mm256_loadu_si256(dp.add((b + 4) * 16) as *const __m256i),
                        p_b.add(2 * PAIR_STRIDE),
                    );
                    let t3 = D::pair1(
                        dot_state,
                        _mm256_loadu_si256(dp.add((b + 6) * 16) as *const __m256i),
                        p_b.add(3 * PAIR_STRIDE),
                    );
                    let h1 = _mm256_hadd_epi32(t0, t1);
                    let h2 = _mm256_hadd_epi32(t2, t3);
                    let i0 = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(h1, h2), order);
                    acc = fold.fold8(r, b, i0, acc);
                    b += 8;
                }
                let mut s = hsum_ps(acc);
                while b < blocks {
                    let v = if b + 2 <= blocks {
                        _mm256_loadu_si256(dp.add(b * 16) as *const __m256i)
                    } else {
                        let mut tail = [0u8; 32];
                        core::ptr::copy_nonoverlapping(dp.add(b * 16), tail.as_mut_ptr(), 16);
                        _mm256_loadu_si256(tail.as_ptr() as *const __m256i)
                    };
                    let t = D::pair1(dot_state, v, pp.add((b / 2) * PAIR_STRIDE));
                    let red = _mm256_hadd_epi32(_mm256_hadd_epi32(t, t), t);
                    s += fold.fold1(r, b, _mm256_extract_epi32::<0>(red));
                    if b + 1 < blocks {
                        s += fold.fold1(r, b + 1, _mm256_extract_epi32::<4>(red));
                    }
                    b += 2;
                }
                *dst.get_unchecked_mut(r) = s;
            }
        }
    }

    pub(super) struct Nq4Fold<'a, const BPG: usize, const SUB_BIAS: bool> {
        pub(super) w: &'a super::Nq4Weights<'a>,
        pub(super) scales_ptr: *const u8,
        pub(super) row_scale_bytes: usize,
        pub(super) xs: *const f32,
        pub(super) bias_ptr: *const i32,
    }

    impl<const BPG: usize, const SUB_BIAS: bool> Fold4Row for Nq4Fold<'_, BPG, SUB_BIAS> {
        #[inline(always)]
        unsafe fn fold8(&self, r: usize, b: usize, mut i_dots: __m256i, acc: __m256) -> __m256 {
            unsafe {
                if SUB_BIAS {
                    let bv = _mm256_loadu_si256(self.bias_ptr.add(b) as *const __m256i);
                    i_dots = _mm256_sub_epi32(i_dots, bv);
                }
                let d = _mm256_cvtepi32_ps(i_dots);
                let xsv = _mm256_loadu_ps(self.xs.add(b));
                let ws =
                    load_bf16_scales_x8::<BPG>(self.scales_ptr.add(r * self.row_scale_bytes), b);
                _mm256_fmadd_ps(d, _mm256_mul_ps(ws, xsv), acc)
            }
        }

        #[inline(always)]
        unsafe fn fold1(&self, r: usize, b: usize, mut d: i32) -> f32 {
            unsafe {
                if SUB_BIAS {
                    d -= core::ptr::read_unaligned(self.bias_ptr.add(b));
                }
                d as f32 * (self.w.block_scale(r, b) * *self.xs.add(b))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) unsafe fn nq4_planes_rows_with<
        const BPG: usize,
        const PAIR_STRIDE: usize,
        const SUB_BIAS: bool,
        D: Pair4Dot,
    >(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
        dot_state: D::State,
    ) {
        let total_pairs = blocks.div_ceil(2);
        let pp = planes.as_ptr();
        // SAFETY: caller verified AVX2+FMA and all extents.
        unsafe {
            let fold = Nq4Fold::<BPG, SUB_BIAS> {
                w,
                scales_ptr: w.scales.as_ptr(),
                row_scale_bytes: w.groups_per_row * 2,
                xs: x_scales.as_ptr(),
                bias_ptr: pp.add(total_pairs * super::NQ4_I8_PAIR_BYTES) as *const i32,
            };
            planes_4bit_rows_with::<PAIR_STRIDE, D, _>(
                dst,
                w.data.as_ptr(),
                blocks,
                pp,
                dot_state,
                &fold,
            );
        }
    }

    pub(super) struct Aq4Fold<'a, const BPG: usize, const IS_OFFSET: bool> {
        pub(super) w: &'a super::Aq4Weights<'a>,
        pub(super) scales_ptr: *const u8,
        pub(super) bias_w_ptr: *const u8,
        pub(super) row_scale_bytes: usize,
        pub(super) xs: *const f32,
        pub(super) xbias_ptr: *const i32,
    }

    impl<const BPG: usize, const IS_OFFSET: bool> Fold4Row for Aq4Fold<'_, BPG, IS_OFFSET> {
        #[inline(always)]
        unsafe fn fold8(&self, r: usize, b: usize, i_dots: __m256i, acc: __m256) -> __m256 {
            unsafe {
                let d = _mm256_cvtepi32_ps(i_dots);
                let xsum = _mm256_cvtepi32_ps(_mm256_srai_epi32::<7>(_mm256_loadu_si256(
                    self.xbias_ptr.add(b) as *const __m256i,
                )));
                let xsv = _mm256_loadu_ps(self.xs.add(b));
                let va =
                    load_fp16_scales_x8::<BPG>(self.scales_ptr.add(r * self.row_scale_bytes), b);
                let vb_raw =
                    load_fp16_scales_x8::<BPG>(self.bias_w_ptr.add(r * self.row_scale_bytes), b);
                let vb = if IS_OFFSET {
                    _mm256_mul_ps(va, vb_raw)
                } else {
                    vb_raw
                };
                let term = _mm256_fmadd_ps(va, d, _mm256_mul_ps(vb, xsum));
                _mm256_fmadd_ps(term, xsv, acc)
            }
        }

        #[inline(always)]
        unsafe fn fold1(&self, r: usize, b: usize, d: i32) -> f32 {
            unsafe {
                let xsum = core::ptr::read_unaligned(self.xbias_ptr.add(b)) >> 7;
                let (a, bv) = self.w.affine(r, b / BPG);
                *self.xs.add(b) * (a * d as f32 + bv * xsum as f32)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) unsafe fn aq4_planes_rows_with<
        const BPG: usize,
        const IS_OFFSET: bool,
        D: Pair4Dot,
    >(
        dst: &mut [f32],
        w: &super::Aq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
        dot_state: D::State,
    ) {
        let total_pairs = blocks.div_ceil(2);
        let pp = planes.as_ptr();
        // SAFETY: caller verified AVX2+FMA+F16C and all extents.
        unsafe {
            let fold = Aq4Fold::<BPG, IS_OFFSET> {
                w,
                scales_ptr: w.scales.as_ptr(),
                bias_w_ptr: w.bias.as_ptr(),
                row_scale_bytes: w.groups_per_row * 2,
                xs: x_scales.as_ptr(),
                xbias_ptr: pp.add(total_pairs * super::NQ4_I8_PAIR_BYTES) as *const i32,
            };
            planes_4bit_rows_with::<{ super::NQ4_I8_PAIR_BYTES }, D, _>(
                dst,
                w.data.as_ptr(),
                blocks,
                pp,
                dot_state,
                &fold,
            );
        }
    }

    struct Nq4Avx2I8Dot;
    impl Pair4Dot for Nq4Avx2I8Dot {
        type State = (__m256i, __m256i, __m256i);
        #[inline(always)]
        unsafe fn pair1((mask, table, ones): Self::State, v: __m256i, pp: *const u8) -> __m256i {
            unsafe {
                let xe = _mm256_loadu_si256(pp as *const __m256i);
                let xo = _mm256_loadu_si256(pp.add(32) as *const __m256i);
                let xe_abs = _mm256_abs_epi8(xe);
                let xo_abs = _mm256_abs_epi8(xo);
                nq4_avx2_i8_pair_loaded(v, xe, xo, xe_abs, xo_abs, mask, table, ones)
            }
        }
        #[inline(always)]
        unsafe fn pair2(
            (mask, table, ones): Self::State,
            v0: __m256i,
            v1: __m256i,
            pp: *const u8,
        ) -> (__m256i, __m256i) {
            unsafe {
                let xe = _mm256_loadu_si256(pp as *const __m256i);
                let xo = _mm256_loadu_si256(pp.add(32) as *const __m256i);
                let xe_abs = _mm256_abs_epi8(xe);
                let xo_abs = _mm256_abs_epi8(xo);
                (
                    nq4_avx2_i8_pair_loaded(v0, xe, xo, xe_abs, xo_abs, mask, table, ones),
                    nq4_avx2_i8_pair_loaded(v1, xe, xo, xe_abs, xo_abs, mask, table, ones),
                )
            }
        }
    }

    struct Aq4Avx2I8Dot;
    impl Pair4Dot for Aq4Avx2I8Dot {
        type State = (__m256i, __m256i);
        #[inline(always)]
        unsafe fn pair1((mask, ones): Self::State, v: __m256i, pp: *const u8) -> __m256i {
            unsafe {
                let xe = _mm256_loadu_si256(pp as *const __m256i);
                let xo = _mm256_loadu_si256(pp.add(32) as *const __m256i);
                aq4_avx2_i8_pair_loaded(v, xe, xo, mask, ones)
            }
        }
        #[inline(always)]
        unsafe fn pair2(
            (mask, ones): Self::State,
            v0: __m256i,
            v1: __m256i,
            pp: *const u8,
        ) -> (__m256i, __m256i) {
            unsafe {
                let xe = _mm256_loadu_si256(pp as *const __m256i);
                let xo = _mm256_loadu_si256(pp.add(32) as *const __m256i);
                (
                    aq4_avx2_i8_pair_loaded(v0, xe, xo, mask, ones),
                    aq4_avx2_i8_pair_loaded(v1, xe, xo, mask, ones),
                )
            }
        }
    }

    /// Exact signed-i8 x signed-i8 2-block `nq4` dot on non-VNNI AVX2:
    /// `|x|` is unsigned in `0..=128` (`vpabsb` handles `-128` as `128u8`),
    /// `sign(w, x)` is signed in `-127..=127` (since `NQ4_LEVELS` never holds
    /// `-128`), and `2 * 128 * 127 = 32512 <= 32767` never saturates `vpmaddubsw`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn nq4_avx2_i8_pair_loaded(
        v: __m256i,
        xe: __m256i,
        xo: __m256i,
        xe_abs: __m256i,
        xo_abs: __m256i,
        mask: __m256i,
        table: __m256i,
        ones: __m256i,
    ) -> __m256i {
        // SAFETY: pure register AVX2 arithmetic.
        unsafe {
            let we = _mm256_shuffle_epi8(table, _mm256_and_si256(v, mask));
            let wo = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask));
            let pe = _mm256_maddubs_epi16(xe_abs, _mm256_sign_epi8(we, xe));
            let po = _mm256_maddubs_epi16(xo_abs, _mm256_sign_epi8(wo, xo));
            _mm256_add_epi32(_mm256_madd_epi16(pe, ones), _mm256_madd_epi16(po, ones))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_nq4_i8_planes_rows(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: caller verified AVX2+FMA and all buffer bounds.
        unsafe {
            let state = (
                _mm256_set1_epi8(0x0F),
                _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    mcf::NQ4_LEVELS.as_ptr() as *const __m128i
                )),
                _mm256_set1_epi16(1),
            );
            match w.blocks_per_group {
                1 => nq4_planes_rows_with::<1, { super::NQ4_I8_PAIR_BYTES }, false, Nq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                2 => nq4_planes_rows_with::<2, { super::NQ4_I8_PAIR_BYTES }, false, Nq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                4 => nq4_planes_rows_with::<4, { super::NQ4_I8_PAIR_BYTES }, false, Nq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                _ => nq4_planes_rows_with::<8, { super::NQ4_I8_PAIR_BYTES }, false, Nq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
            }
        }
    }

    /// Exact unsigned-4bit (`0..=15`) x signed-i8 2-block `aq4` dot on non-VNNI
    /// AVX2: `pe + po` has max magnitude `4 * 15 * 128 = 7680 <= 32767`, so one
    /// `vpmaddwd` covers all 64 weights with zero saturation.
    #[inline(always)]
    unsafe fn aq4_avx2_i8_pair_loaded(
        v: __m256i,
        xe: __m256i,
        xo: __m256i,
        mask: __m256i,
        ones: __m256i,
    ) -> __m256i {
        // SAFETY: pure register AVX2 arithmetic.
        unsafe {
            let qe = _mm256_and_si256(v, mask);
            let qo = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            let pe = _mm256_maddubs_epi16(qe, xe);
            let po = _mm256_maddubs_epi16(qo, xo);
            _mm256_madd_epi16(_mm256_add_epi16(pe, po), ones)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_aq4_planes_rows(
        dst: &mut [f32],
        w: &super::Aq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: caller verified AVX2+FMA+F16C and all buffer bounds.
        unsafe {
            let state = (_mm256_set1_epi8(0x0F), _mm256_set1_epi16(1));
            let is_offset = matches!(w.form, mcf::AqForm::Offset);
            match (is_offset, w.group / super::BLOCK) {
                (true, 1) => aq4_planes_rows_with::<1, true, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                (true, 2) => aq4_planes_rows_with::<2, true, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                (true, 4) => aq4_planes_rows_with::<4, true, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                (true, _) => aq4_planes_rows_with::<8, true, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                (false, 1) => aq4_planes_rows_with::<1, false, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                (false, 2) => aq4_planes_rows_with::<2, false, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                (false, 4) => aq4_planes_rows_with::<4, false, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
                (false, _) => aq4_planes_rows_with::<8, false, Aq4Avx2I8Dot>(
                    dst, w, blocks, x_scales, planes, state,
                ),
            }
        }
    }

    #[inline(always)]
    unsafe fn nq4_avx2_block_pair(wp: *const u8, xp: *const i16) -> __m256i {
        unsafe {
            let (q0, q1) = unpack_nq4_i16x32(wp);
            _mm256_add_epi32(
                _mm256_madd_epi16(q0, load_i16x16(xp)),
                _mm256_madd_epi16(q1, load_i16x16(xp.add(16))),
            )
        }
    }

    #[inline(always)]
    pub(super) unsafe fn reduce4_blocks(
        p0: __m256i,
        p1: __m256i,
        p2: __m256i,
        p3: __m256i,
    ) -> __m128i {
        unsafe {
            let h1 = _mm256_hadd_epi32(p0, p1);
            let h2 = _mm256_hadd_epi32(p2, p3);
            let s = _mm256_hadd_epi32(h1, h2);
            _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
        }
    }

    /// 2-row unrolled `q8` raw matvec body shared by AVX2+F16C and
    /// AVX-VNNI+F16C, differing only in the per-block 32-element dot helper.
    macro_rules! raw_q8_rows_body {
        ($dst:expr, $w:expr, $blocks:expr, $x:expr, $block_dot:ident) => {{
            let q_ptr = $w.q.as_ptr();
            let s_ptr = $w.scales.as_ptr();
            let xp = $x.q16.as_ptr();
            let xs = $x.scales.as_ptr();
            let row_q = $blocks * super::BLOCK;
            let rows = $dst.len();
            let mut r = 0usize;
            while r + 2 <= rows {
                let qp0 = q_ptr.add(r * row_q);
                let qp1 = qp0.add(row_q);
                let sp0 = s_ptr.add(r * $blocks);
                let sp1 = sp0.add($blocks);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= $blocks {
                    if b + 16 <= $blocks {
                        _mm_prefetch(qp0.add((b + 16) * 32) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(qp1.add((b + 16) * 32) as *const i8, _MM_HINT_T0);
                    }
                    macro_rules! pair_dots {
                        ($k:expr) => {{
                            let kb = b + $k;
                            let x0 = load_i16x16(xp.add(kb * 32));
                            let x1 = load_i16x16(xp.add(kb * 32 + 16));
                            (
                                $block_dot(qp0.add(kb * 32), x0, x1),
                                $block_dot(qp1.add(kb * 32), x0, x1),
                            )
                        }};
                    }
                    let (a0, b0) = pair_dots!(0);
                    let (a1, b1) = pair_dots!(1);
                    let (a2, b2) = pair_dots!(2);
                    let (a3, b3) = pair_dots!(3);
                    let lo0 = super::avx2::reduce4_blocks(a0, a1, a2, a3);
                    let lo1 = super::avx2::reduce4_blocks(b0, b1, b2, b3);
                    let (a4, b4) = pair_dots!(4);
                    let (a5, b5) = pair_dots!(5);
                    let (a6, b6) = pair_dots!(6);
                    let (a7, b7) = pair_dots!(7);
                    let hi0 = super::avx2::reduce4_blocks(a4, a5, a6, a7);
                    let hi1 = super::avx2::reduce4_blocks(b4, b5, b6, b7);
                    let d0 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi0, lo0));
                    let d1 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi1, lo1));
                    let ws0 = _mm256_cvtph_ps(_mm_loadu_si128(sp0.add(b) as *const __m128i));
                    let ws1 = _mm256_cvtph_ps(_mm_loadu_si128(sp1.add(b) as *const __m128i));
                    let xsv = _mm256_loadu_ps(xs.add(b));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_mul_ps(ws0, xsv), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_mul_ps(ws1, xsv), acc1);
                    b += 8;
                }
                let mut s0 = super::avx2::hsum_ps(acc0);
                let mut s1 = super::avx2::hsum_ps(acc1);
                while b < $blocks {
                    let x0 = load_i16x16(xp.add(b * 32));
                    let x1 = load_i16x16(xp.add(b * 32 + 16));
                    let d0 = super::reduce_i32x8($block_dot(qp0.add(b * 32), x0, x1));
                    let d1 = super::reduce_i32x8($block_dot(qp1.add(b * 32), x0, x1));
                    let xsb = *xs.add(b);
                    s0 += d0 as f32 * (super::fp16_to_f32(*sp0.add(b)) * xsb);
                    s1 += d1 as f32 * (super::fp16_to_f32(*sp1.add(b)) * xsb);
                    b += 1;
                }
                *$dst.get_unchecked_mut(r) = s0;
                *$dst.get_unchecked_mut(r + 1) = s1;
                r += 2;
            }
            if r < rows {
                let qp = q_ptr.add(r * row_q);
                let sp = s_ptr.add(r * $blocks);
                let mut acc = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= $blocks {
                    macro_rules! one_dot {
                        ($k:expr) => {{
                            let kb = b + $k;
                            $block_dot(
                                qp.add(kb * 32),
                                load_i16x16(xp.add(kb * 32)),
                                load_i16x16(xp.add(kb * 32 + 16)),
                            )
                        }};
                    }
                    let lo = super::avx2::reduce4_blocks(
                        one_dot!(0),
                        one_dot!(1),
                        one_dot!(2),
                        one_dot!(3),
                    );
                    let hi = super::avx2::reduce4_blocks(
                        one_dot!(4),
                        one_dot!(5),
                        one_dot!(6),
                        one_dot!(7),
                    );
                    let d = _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
                    let ws = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(b) as *const __m128i));
                    let xsv = _mm256_loadu_ps(xs.add(b));
                    acc = _mm256_fmadd_ps(d, _mm256_mul_ps(ws, xsv), acc);
                    b += 8;
                }
                let mut s = super::avx2::hsum_ps(acc);
                while b < $blocks {
                    let d = super::reduce_i32x8($block_dot(
                        qp.add(b * 32),
                        load_i16x16(xp.add(b * 32)),
                        load_i16x16(xp.add(b * 32 + 16)),
                    ));
                    s += d as f32 * (super::fp16_to_f32(*sp.add(b)) * *xs.add(b));
                    b += 1;
                }
                *$dst.get_unchecked_mut(r) = s;
            }
        }};
    }
    pub(super) use raw_q8_rows_body;

    #[inline(always)]
    unsafe fn q8_block_dot_avx2(qp: *const i8, x0: __m256i, x1: __m256i) -> __m256i {
        // SAFETY: caller ensures 32 readable bytes at `qp`.
        unsafe {
            _mm256_add_epi32(
                _mm256_madd_epi16(load_i8x16_as_i16(qp), x0),
                _mm256_madd_epi16(load_i8x16_as_i16(qp.add(16)), x1),
            )
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_raw_q8_rows(
        dst: &mut [f32],
        w: &super::Q8Weights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: caller verified AVX2+FMA+F16C and buffer bounds.
        unsafe { raw_q8_rows_body!(dst, w, blocks, x, q8_block_dot_avx2) };
    }

    #[inline(always)]
    unsafe fn matvec_nq4_rows_bpg<const BPG: usize>(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        let data_ptr = w.data.as_ptr();
        let scales_ptr = w.scales.as_ptr();
        let row_data_bytes = blocks * super::NQ4_BLOCK_BYTES;
        let row_scale_bytes = w.groups_per_row * 2;
        let xp = x.q16.as_ptr();
        let xs = x.scales.as_ptr();
        let rows = dst.len();
        // SAFETY: caller checked `w` covers `dst.len()` rows of `blocks` blocks
        // and `x` covers `blocks` blocks.
        unsafe {
            let mut r = 0usize;
            while r + 2 <= rows {
                let dp0 = data_ptr.add(r * row_data_bytes);
                let dp1 = dp0.add(row_data_bytes);
                let sp0 = scales_ptr.add(r * row_scale_bytes);
                let sp1 = sp0.add(row_scale_bytes);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= blocks {
                    if b + 16 <= blocks {
                        _mm_prefetch(dp0.add((b + 16) * 16) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(dp0.add((b + 16) * 16 + 64) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(dp1.add((b + 16) * 16) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(dp1.add((b + 16) * 16 + 64) as *const i8, _MM_HINT_T0);
                    }
                    let lo0 = reduce4_blocks(
                        nq4_avx2_block_pair(dp0.add(b * 16), xp.add(b * 32)),
                        nq4_avx2_block_pair(dp0.add((b + 1) * 16), xp.add((b + 1) * 32)),
                        nq4_avx2_block_pair(dp0.add((b + 2) * 16), xp.add((b + 2) * 32)),
                        nq4_avx2_block_pair(dp0.add((b + 3) * 16), xp.add((b + 3) * 32)),
                    );
                    let lo1 = reduce4_blocks(
                        nq4_avx2_block_pair(dp1.add(b * 16), xp.add(b * 32)),
                        nq4_avx2_block_pair(dp1.add((b + 1) * 16), xp.add((b + 1) * 32)),
                        nq4_avx2_block_pair(dp1.add((b + 2) * 16), xp.add((b + 2) * 32)),
                        nq4_avx2_block_pair(dp1.add((b + 3) * 16), xp.add((b + 3) * 32)),
                    );
                    let hi0 = reduce4_blocks(
                        nq4_avx2_block_pair(dp0.add((b + 4) * 16), xp.add((b + 4) * 32)),
                        nq4_avx2_block_pair(dp0.add((b + 5) * 16), xp.add((b + 5) * 32)),
                        nq4_avx2_block_pair(dp0.add((b + 6) * 16), xp.add((b + 6) * 32)),
                        nq4_avx2_block_pair(dp0.add((b + 7) * 16), xp.add((b + 7) * 32)),
                    );
                    let hi1 = reduce4_blocks(
                        nq4_avx2_block_pair(dp1.add((b + 4) * 16), xp.add((b + 4) * 32)),
                        nq4_avx2_block_pair(dp1.add((b + 5) * 16), xp.add((b + 5) * 32)),
                        nq4_avx2_block_pair(dp1.add((b + 6) * 16), xp.add((b + 6) * 32)),
                        nq4_avx2_block_pair(dp1.add((b + 7) * 16), xp.add((b + 7) * 32)),
                    );
                    let d0 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi0, lo0));
                    let d1 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi1, lo1));
                    let ws0 = load_bf16_scales_x8::<BPG>(sp0, b);
                    let ws1 = load_bf16_scales_x8::<BPG>(sp1, b);
                    let xsv = _mm256_loadu_ps(xs.add(b));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_mul_ps(ws0, xsv), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_mul_ps(ws1, xsv), acc1);
                    b += 8;
                }
                let mut s0 = hsum_ps(acc0);
                let mut s1 = hsum_ps(acc1);
                while b < blocks {
                    let dot0 =
                        super::reduce_i32x8(nq4_avx2_block_pair(dp0.add(b * 16), xp.add(b * 32)));
                    let dot1 =
                        super::reduce_i32x8(nq4_avx2_block_pair(dp1.add(b * 16), xp.add(b * 32)));
                    let xsb = *xs.add(b);
                    s0 += dot0 as f32 * (w.block_scale(r, b) * xsb);
                    s1 += dot1 as f32 * (w.block_scale(r + 1, b) * xsb);
                    b += 1;
                }
                *dst.get_unchecked_mut(r) = s0;
                *dst.get_unchecked_mut(r + 1) = s1;
                r += 2;
            }
            if r < rows {
                let dp = data_ptr.add(r * row_data_bytes);
                let sp = scales_ptr.add(r * row_scale_bytes);
                let mut acc = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= blocks {
                    let lo = reduce4_blocks(
                        nq4_avx2_block_pair(dp.add(b * 16), xp.add(b * 32)),
                        nq4_avx2_block_pair(dp.add((b + 1) * 16), xp.add((b + 1) * 32)),
                        nq4_avx2_block_pair(dp.add((b + 2) * 16), xp.add((b + 2) * 32)),
                        nq4_avx2_block_pair(dp.add((b + 3) * 16), xp.add((b + 3) * 32)),
                    );
                    let hi = reduce4_blocks(
                        nq4_avx2_block_pair(dp.add((b + 4) * 16), xp.add((b + 4) * 32)),
                        nq4_avx2_block_pair(dp.add((b + 5) * 16), xp.add((b + 5) * 32)),
                        nq4_avx2_block_pair(dp.add((b + 6) * 16), xp.add((b + 6) * 32)),
                        nq4_avx2_block_pair(dp.add((b + 7) * 16), xp.add((b + 7) * 32)),
                    );
                    let dots = _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
                    let ws = load_bf16_scales_x8::<BPG>(sp, b);
                    let xsv = _mm256_loadu_ps(xs.add(b));
                    acc = _mm256_fmadd_ps(dots, _mm256_mul_ps(ws, xsv), acc);
                    b += 8;
                }
                let mut sum = hsum_ps(acc);
                while b < blocks {
                    let dot =
                        super::reduce_i32x8(nq4_avx2_block_pair(dp.add(b * 16), xp.add(b * 32)));
                    sum += dot as f32 * (w.block_scale(r, b) * *xs.add(b));
                    b += 1;
                }
                *dst.get_unchecked_mut(r) = sum;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_nq4_rows(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: forwarded from caller.
        unsafe {
            match w.blocks_per_group {
                1 => matvec_nq4_rows_bpg::<1>(dst, w, blocks, x),
                2 => matvec_nq4_rows_bpg::<2>(dst, w, blocks, x),
                4 => matvec_nq4_rows_bpg::<4>(dst, w, blocks, x),
                _ => matvec_nq4_rows_bpg::<8>(dst, w, blocks, x),
            }
        }
    }

    /// `pshufb` masks that place, for a half starting at digit position `r`,
    /// the source byte of each element in its own 16-bit lane (the high byte
    /// is zeroed by the `0x80` index). The low 128-bit lane takes elements
    /// 0..8 and the high lane 8..16, so the result is already in element
    /// order and needs no widening step.
    static TQ_SHUFFLE: [[u8; 32]; 5] = {
        let mut t = [[0x80; 32]; 5];
        let mut r = 0;
        while r < 5 {
            let mut i = 0;
            while i < 16 {
                let lane = i / 8;
                t[r][lane * 16 + (i % 8) * 2] = ((r + i) / 5) as u8;
                i += 1;
            }
            r += 1;
        }
        t
    };

    /// Per element, `ceil(2^16 / 3^(d+1))` for its digit position `d`.
    /// `v * RECIP mod 2^16` is the fraction of `v / 3^(d+1)` in 16 bits, and
    /// three times that fraction, truncated, is digit `d` of `v`; this is
    /// exact for every byte value, those above 242 included.
    static TQ_RECIP: [[u16; 16]; 5] = {
        let recip: [u16; 5] = [21846, 7282, 2428, 810, 270];
        let mut t = [[0; 16]; 5];
        let mut r = 0;
        while r < 5 {
            let mut i = 0;
            while i < 16 {
                t[r][i] = recip[(r + i) % 5];
                i += 1;
            }
            r += 1;
        }
        t
    };

    /// The 16 ternary digits starting at element `16 * K` of a super-block, as
    /// signed 16-bit values. Sixteen elements span exactly four source bytes,
    /// and the last half's four end on the super-block's last byte. `K` is a
    /// constant so the byte offset, the digit phase `16 * K % 5 = K % 5` and
    /// the table rows all fold away. The four bytes are broadcast from memory
    /// (a load-port operation) and one 256-bit shuffle both spreads and widens
    /// them.
    #[inline(always)]
    unsafe fn unpack_tq_half<const K: usize>(sup: *const u8) -> __m256i {
        // SAFETY: the caller guarantees the 52 bytes at `sup` are readable and
        // `K < 16`, so the four bytes read stay inside them.
        unsafe {
            let four = _mm_cvtsi32_si128((sup.add(16 * K / 5) as *const i32).read_unaligned());
            let spread = _mm256_shuffle_epi8(
                _mm256_broadcastd_epi32(four),
                _mm256_loadu_si256(TQ_SHUFFLE[K % 5].as_ptr() as *const __m256i),
            );
            let fraction = _mm256_mullo_epi16(
                spread,
                _mm256_loadu_si256(TQ_RECIP[K % 5].as_ptr() as *const __m256i),
            );
            _mm256_sub_epi16(
                _mm256_mulhi_epu16(fraction, _mm256_set1_epi16(3)),
                _mm256_set1_epi16(1),
            )
        }
    }

    /// Calls `f(b, q0, q1)` for each of `blocks` blocks of the super-blocks at
    /// `data`, `q0` and `q1` being the block's 32 ternary weights as signed
    /// 16-bit values in element order. The eight blocks of a super-block are
    /// unrolled so every offset is a constant.
    #[inline(always)]
    pub(super) unsafe fn for_each_tq_block<F>(data: *const u8, blocks: usize, mut f: F)
    where
        F: FnMut(usize, __m256i, __m256i),
    {
        // SAFETY: the caller guarantees `data` holds the super-blocks of
        // `blocks` blocks, `blocks.div_ceil(8) * 52` bytes.
        unsafe {
            for s in 0..blocks.div_ceil(8) {
                let sup = data.add(s * mcf::TQ_SUPER_BYTES);
                let first = s * 8;
                macro_rules! block {
                    ($j:literal) => {
                        if first + $j < blocks {
                            f(
                                first + $j,
                                unpack_tq_half::<{ 2 * $j }>(sup),
                                unpack_tq_half::<{ 2 * $j + 1 }>(sup),
                            );
                        }
                    };
                }
                block!(0);
                block!(1);
                block!(2);
                block!(3);
                block!(4);
                block!(5);
                block!(6);
                block!(7);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_tq_codes(dst: &mut [i8], data: &[u8], blocks: usize) {
        // SAFETY: the caller checked `data` holds the super-blocks of
        // `blocks` blocks and `dst` `blocks * 32` bytes.
        unsafe {
            let dst = dst.as_mut_ptr();
            for_each_tq_block(data.as_ptr(), blocks, |b, q0, q1| {
                // Packing interleaves the 128-bit lanes; the permute undoes it.
                let packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(q0, q1), 0xD8);
                _mm256_storeu_si256(dst.add(b * super::BLOCK) as *mut __m256i, packed);
            });
        }
    }

    /// One row of a `tq` matvec, returned as eight f32 partial sums: each
    /// block's integer dot is converted and scaled by its activation scale
    /// straight into a vector accumulator, and each group's sum by the group's
    /// weight scale, so the row needs one horizontal reduction in total
    /// instead of one per block. `BPG` is the blocks per scale group, which
    /// divides eight, so a group never straddles a super-block. `dot(q0, q1,
    /// x)` is the integer dot of one block's weights against its activations.
    #[inline(always)]
    pub(super) unsafe fn tq_row<const BPG: usize, D>(
        data: *const u8,
        scales: *const u8,
        x: *const i16,
        xs: *const f32,
        blocks: usize,
        dot: D,
    ) -> __m256
    where
        D: Fn(__m256i, __m256i, *const i16) -> __m256i,
    {
        const { assert!(8 % BPG == 0) };
        // SAFETY: the caller guarantees `data` holds the super-blocks of
        // `blocks` blocks, `x` and `xs` their activations and scales, and
        // `scales` one bf16 per group of `BPG` blocks.
        unsafe {
            let group_scale = |g: usize| {
                let bits = (scales.add(2 * g) as *const u16).read_unaligned();
                _mm256_set1_ps(f32::from_bits(u32::from(u16::from_le(bits)) << 16))
            };
            let mut row = _mm256_setzero_ps();
            let mut group = _mm256_setzero_ps();
            for s in 0..blocks.div_ceil(8) {
                let sup = data.add(s * mcf::TQ_SUPER_BYTES);
                let first = s * 8;
                macro_rules! block {
                    ($j:literal) => {
                        if first + $j < blocks {
                            let b = first + $j;
                            let dots = _mm256_cvtepi32_ps(dot(
                                unpack_tq_half::<{ 2 * $j }>(sup),
                                unpack_tq_half::<{ 2 * $j + 1 }>(sup),
                                x.add(b * super::BLOCK),
                            ));
                            let xscale = _mm256_broadcast_ss(&*xs.add(b));
                            group = if $j % BPG == 0 {
                                _mm256_mul_ps(dots, xscale)
                            } else {
                                _mm256_fmadd_ps(dots, xscale, group)
                            };
                            if $j % BPG == BPG - 1 {
                                row = _mm256_fmadd_ps(group, group_scale(b / BPG), row);
                            }
                        }
                    };
                }
                block!(0);
                block!(1);
                block!(2);
                block!(3);
                block!(4);
                block!(5);
                block!(6);
                block!(7);
            }
            if !blocks.is_multiple_of(BPG) {
                row = _mm256_fmadd_ps(group, group_scale(blocks / BPG), row);
            }
            row
        }
    }

    /// Two rows of a `tq` matvec evaluated together so each block's activations
    /// `(x0, x1)` and activation scale `xs[b]` are loaded once across both rows,
    /// matching the bit-exact reduction order of [`tq_row`].
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn tq_rows_2<const BPG: usize, D>(
        data0: *const u8,
        data1: *const u8,
        scales0: *const u8,
        scales1: *const u8,
        x: *const i16,
        xs: *const f32,
        blocks: usize,
        dot: D,
    ) -> (__m256, __m256)
    where
        D: Fn(__m256i, __m256i, __m256i, __m256i) -> __m256i,
    {
        const { assert!(8 % BPG == 0) };
        // SAFETY: caller guarantees `data0/1` hold `blocks.div_ceil(8)` super-blocks,
        // `x/xs` hold `blocks` blocks, and `scales0/1` hold one bf16 per group.
        unsafe {
            let group_scale = |scales: *const u8, g: usize| {
                let bits = (scales.add(2 * g) as *const u16).read_unaligned();
                _mm256_set1_ps(f32::from_bits(u32::from(u16::from_le(bits)) << 16))
            };
            let mut row0 = _mm256_setzero_ps();
            let mut row1 = _mm256_setzero_ps();
            let mut group0 = _mm256_setzero_ps();
            let mut group1 = _mm256_setzero_ps();
            let supers = blocks.div_ceil(8);
            for s in 0..supers {
                let sup0 = data0.add(s * mcf::TQ_SUPER_BYTES);
                let sup1 = data1.add(s * mcf::TQ_SUPER_BYTES);
                if s + 2 < supers {
                    _mm_prefetch(
                        data0.add((s + 2) * mcf::TQ_SUPER_BYTES) as *const i8,
                        _MM_HINT_T0,
                    );
                    _mm_prefetch(
                        data1.add((s + 2) * mcf::TQ_SUPER_BYTES) as *const i8,
                        _MM_HINT_T0,
                    );
                }
                let first = s * 8;
                macro_rules! block2 {
                    ($j:literal) => {
                        if first + $j < blocks {
                            let b = first + $j;
                            let xb = x.add(b * super::BLOCK);
                            let x0 = load_i16x16(xb);
                            let x1 = load_i16x16(xb.add(16));
                            let d0 = _mm256_cvtepi32_ps(dot(
                                unpack_tq_half::<{ 2 * $j }>(sup0),
                                unpack_tq_half::<{ 2 * $j + 1 }>(sup0),
                                x0,
                                x1,
                            ));
                            let d1 = _mm256_cvtepi32_ps(dot(
                                unpack_tq_half::<{ 2 * $j }>(sup1),
                                unpack_tq_half::<{ 2 * $j + 1 }>(sup1),
                                x0,
                                x1,
                            ));
                            let xscale = _mm256_broadcast_ss(&*xs.add(b));
                            if $j % BPG == 0 {
                                group0 = _mm256_mul_ps(d0, xscale);
                                group1 = _mm256_mul_ps(d1, xscale);
                            } else {
                                group0 = _mm256_fmadd_ps(d0, xscale, group0);
                                group1 = _mm256_fmadd_ps(d1, xscale, group1);
                            }
                            if $j % BPG == BPG - 1 {
                                let g = b / BPG;
                                row0 = _mm256_fmadd_ps(group0, group_scale(scales0, g), row0);
                                row1 = _mm256_fmadd_ps(group1, group_scale(scales1, g), row1);
                            }
                        }
                    };
                }
                block2!(0);
                block2!(1);
                block2!(2);
                block2!(3);
                block2!(4);
                block2!(5);
                block2!(6);
                block2!(7);
            }
            if !blocks.is_multiple_of(BPG) {
                let g = blocks / BPG;
                row0 = _mm256_fmadd_ps(group0, group_scale(scales0, g), row0);
                row1 = _mm256_fmadd_ps(group1, group_scale(scales1, g), row1);
            }
            (row0, row1)
        }
    }

    #[inline(always)]
    pub(super) unsafe fn hsum_ps(v: __m256) -> f32 {
        let mut t = [0.0f32; 8];
        // SAFETY: t is eight f32 wide.
        unsafe { _mm256_storeu_ps(t.as_mut_ptr(), v) };
        ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]))
    }

    /// `dst = W x` for a `tq` weight: the rows of [`tq_row`] with the
    /// block-group size fixed at compile time.
    #[inline(always)]
    pub(super) unsafe fn matvec_tq_with<D>(
        dst: &mut [f32],
        w: &super::TqWeights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
        dot: D,
    ) where
        D: Fn(__m256i, __m256i, __m256i, __m256i) -> __m256i + Copy,
    {
        let row_bytes = w.supers_per_row * mcf::TQ_SUPER_BYTES;
        let row_scales = w.groups_per_row * 2;
        let rows = dst.len();
        macro_rules! rows {
            ($bpg:literal) => {{
                let mut r = 0usize;
                while r + 2 <= rows {
                    // SAFETY: the caller checked every region covers `rows` rows of `blocks` blocks.
                    let (a0, a1) = unsafe {
                        tq_rows_2::<$bpg, _>(
                            w.data.as_ptr().add(r * row_bytes),
                            w.data.as_ptr().add((r + 1) * row_bytes),
                            w.scales.as_ptr().add(r * row_scales),
                            w.scales.as_ptr().add((r + 1) * row_scales),
                            x.q16.as_ptr(),
                            x.scales.as_ptr(),
                            blocks,
                            dot,
                        )
                    };
                    dst[r] = unsafe { hsum_ps(a0) };
                    dst[r + 1] = unsafe { hsum_ps(a1) };
                    r += 2;
                }
                if r < rows {
                    // SAFETY: `r < rows` and bounds checked by caller.
                    dst[r] = unsafe {
                        hsum_ps(tq_row::<$bpg, _>(
                            w.data.as_ptr().add(r * row_bytes),
                            w.scales.as_ptr().add(r * row_scales),
                            x.q16.as_ptr(),
                            x.scales.as_ptr(),
                            blocks,
                            |q0, q1, xp| dot(q0, q1, load_i16x16(xp), load_i16x16(xp.add(16))),
                        ))
                    };
                }
            }};
        }
        match w.blocks_per_group {
            2 => rows!(2),
            4 => rows!(4),
            _ => rows!(8),
        }
    }

    /// # Safety
    /// AVX2 and FMA must be present, `w.blocks_per_group` must be 2, 4 or 8,
    /// and `w` and `x` must cover `dst.len()` rows of `blocks` blocks.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_tq_rows(
        dst: &mut [f32],
        w: &super::TqWeights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe {
            matvec_tq_with(dst, w, blocks, x, |q0, q1, x0, x1| {
                _mm256_add_epi32(_mm256_madd_epi16(q0, x0), _mm256_madd_epi16(q1, x1))
            })
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_tq_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds the super-blocks of `out.len()`
        // blocks and `x` holds `out.len() * 32`.
        unsafe {
            let (x, out_ptr) = (x.as_ptr(), out.as_mut_ptr());
            for_each_tq_block(data.as_ptr(), out.len(), |b, q0, q1| {
                let base = b * super::BLOCK;
                let pair0 = _mm256_madd_epi16(q0, load_i16x16(x.add(base)));
                let pair1 = _mm256_madd_epi16(q1, load_i16x16(x.add(base + 16)));
                *out_ptr.add(b) = super::reduce_i32x8(_mm256_add_epi32(pair0, pair1));
            });
        }
    }

    /// AVX2 in-place block-64 Randomized Walsh-Hadamard Transform (`H_64 * D`).
    /// `x.len()` must be a multiple of 64.
    #[target_feature(enable = "avx2")]
    pub unsafe fn rht64_forward_slice(x: &mut [f32]) {
        // Precompute sign-bit masks for the 8 chunks of 8 floats from `TC_RHT_SIGNS`.
        const fn sign_chunk(chunk: usize) -> [i32; 8] {
            let mut m = [0i32; 8];
            let mut k = 0;
            while k < 8 {
                let bit = (mcf::TC_RHT_SIGNS >> (chunk * 8 + k)) & 1;
                m[k] = if bit != 0 { i32::MIN } else { 0 };
                k += 1;
            }
            m
        }
        const MASKS: [[i32; 8]; 8] = [
            sign_chunk(0),
            sign_chunk(1),
            sign_chunk(2),
            sign_chunk(3),
            sign_chunk(4),
            sign_chunk(5),
            sign_chunk(6),
            sign_chunk(7),
        ];
        // SAFETY: caller verified AVX2 and `x.len() % 64 == 0`.
        unsafe {
            let s0 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[0].as_ptr().cast()));
            let s1 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[1].as_ptr().cast()));
            let s2 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[2].as_ptr().cast()));
            let s3 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[3].as_ptr().cast()));
            let s4 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[4].as_ptr().cast()));
            let s5 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[5].as_ptr().cast()));
            let s6 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[6].as_ptr().cast()));
            let s7 = _mm256_castsi256_ps(_mm256_loadu_si256(MASKS[7].as_ptr().cast()));
            let inv8 = _mm256_set1_ps(0.125);
            let mut p = x.as_mut_ptr();
            let end = p.add(x.len());
            while p < end {
                // Stage 0: Rademacher signs `D`.
                let mut v0 = _mm256_xor_ps(_mm256_loadu_ps(p), s0);
                let mut v1 = _mm256_xor_ps(_mm256_loadu_ps(p.add(8)), s1);
                let mut v2 = _mm256_xor_ps(_mm256_loadu_ps(p.add(16)), s2);
                let mut v3 = _mm256_xor_ps(_mm256_loadu_ps(p.add(24)), s3);
                let mut v4 = _mm256_xor_ps(_mm256_loadu_ps(p.add(32)), s4);
                let mut v5 = _mm256_xor_ps(_mm256_loadu_ps(p.add(40)), s5);
                let mut v6 = _mm256_xor_ps(_mm256_loadu_ps(p.add(48)), s6);
                let mut v7 = _mm256_xor_ps(_mm256_loadu_ps(p.add(56)), s7);

                // Cross-vector stages (stride 32, 16, 8) — pure register butterflies!
                let (a, b) = (_mm256_add_ps(v0, v4), _mm256_sub_ps(v0, v4));
                v0 = a;
                v4 = b;
                let (a, b) = (_mm256_add_ps(v1, v5), _mm256_sub_ps(v1, v5));
                v1 = a;
                v5 = b;
                let (a, b) = (_mm256_add_ps(v2, v6), _mm256_sub_ps(v2, v6));
                v2 = a;
                v6 = b;
                let (a, b) = (_mm256_add_ps(v3, v7), _mm256_sub_ps(v3, v7));
                v3 = a;
                v7 = b;

                let (a, b) = (_mm256_add_ps(v0, v2), _mm256_sub_ps(v0, v2));
                v0 = a;
                v2 = b;
                let (a, b) = (_mm256_add_ps(v1, v3), _mm256_sub_ps(v1, v3));
                v1 = a;
                v3 = b;
                let (a, b) = (_mm256_add_ps(v4, v6), _mm256_sub_ps(v4, v6));
                v4 = a;
                v6 = b;
                let (a, b) = (_mm256_add_ps(v5, v7), _mm256_sub_ps(v5, v7));
                v5 = a;
                v7 = b;

                let (a, b) = (_mm256_add_ps(v0, v1), _mm256_sub_ps(v0, v1));
                v0 = a;
                v1 = b;
                let (a, b) = (_mm256_add_ps(v2, v3), _mm256_sub_ps(v2, v3));
                v2 = a;
                v3 = b;
                let (a, b) = (_mm256_add_ps(v4, v5), _mm256_sub_ps(v4, v5));
                v4 = a;
                v5 = b;
                let (a, b) = (_mm256_add_ps(v6, v7), _mm256_sub_ps(v6, v7));
                v6 = a;
                v7 = b;

                // Within-vector stages (stride 4, 2, 1) + * 0.125.
                #[inline(always)]
                unsafe fn h8(mut v: __m256, inv8: __m256) -> __m256 {
                    // SAFETY: caller has AVX2.
                    unsafe {
                        // Stride 4: swap 128-bit halves.
                        let sw4 = _mm256_permute2f128_ps::<0x01>(v, v);
                        let neg_hi = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);
                        v = _mm256_add_ps(_mm256_mul_ps(v, neg_hi), sw4);
                        // Stride 2: swap 64-bit halves within each 128-bit lane.
                        let sw2 = _mm256_permute_ps::<0b01_00_11_10>(v);
                        let neg2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
                        v = _mm256_add_ps(_mm256_mul_ps(v, neg2), sw2);
                        // Stride 1: swap adjacent floats.
                        let sw1 = _mm256_permute_ps::<0b10_11_00_01>(v);
                        let neg1 = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
                        v = _mm256_add_ps(_mm256_mul_ps(v, neg1), sw1);
                        _mm256_mul_ps(v, inv8)
                    }
                }
                _mm256_storeu_ps(p, h8(v0, inv8));
                _mm256_storeu_ps(p.add(8), h8(v1, inv8));
                _mm256_storeu_ps(p.add(16), h8(v2, inv8));
                _mm256_storeu_ps(p.add(24), h8(v3, inv8));
                _mm256_storeu_ps(p.add(32), h8(v4, inv8));
                _mm256_storeu_ps(p.add(40), h8(v5, inv8));
                _mm256_storeu_ps(p.add(48), h8(v6, inv8));
                _mm256_storeu_ps(p.add(56), h8(v7, inv8));
                p = p.add(64);
            }
        }
    }

    /// `TC_LUT_I8` packed as native-endian `u16` pairs so each lookup is one
    /// 16-bit load that packs directly into 64-bit registers without stack
    /// store-to-load forwarding stalls.
    const TC_LUT_U16: [u16; mcf::TC_LUT_SIZE] = {
        let mut out = [0u16; mcf::TC_LUT_SIZE];
        let mut i = 0;
        while i < mcf::TC_LUT_SIZE {
            let p = mcf::TC_LUT_I8[i];
            out[i] = u16::from_ne_bytes([p[0] as u8, p[1] as u8]);
            i += 1;
        }
        out
    };

    #[inline(always)]
    unsafe fn pack_tc_quad<const SHIFT: u32>(lut: *const u16, w: u32) -> u64 {
        // SAFETY: all 10-bit indices are `< 1024 == TC_LUT_U16.len()`.
        unsafe {
            let p0 = u64::from(*lut.add((w & 0x3FF) as usize));
            let p1 = u64::from(*lut.add(((w >> SHIFT) & 0x3FF) as usize));
            let p2 = u64::from(*lut.add(((w >> (2 * SHIFT)) & 0x3FF) as usize));
            let p3 = u64::from(*lut.add(((w >> (3 * SHIFT)) & 0x3FF) as usize));
            p0 | (p1 << 16) | (p2 << 32) | (p3 << 48)
        }
    }

    /// Decodes one 64-weight `tc2` (16-byte) or `tc3` (24-byte) block directly
    /// into four `xmm` registers (`[i8; 16]` each), avoiding stack byte stores
    /// and store-to-load forwarding stalls.
    #[inline(always)]
    unsafe fn decode_tc_block_xmm<const BITS: u32>(src: *const u8) -> [__m128i; 4] {
        let lut = TC_LUT_U16.as_ptr();
        // SAFETY: caller verified `src` holds 16 (`BITS == 2`) or 24 (`BITS == 3`) bytes.
        unsafe {
            if BITS == 2 {
                macro_rules! g2 {
                    ($g:literal) => {
                        pack_tc_quad::<4>(
                            lut,
                            u32::from_le(core::ptr::read_unaligned(src.add(2 * $g).cast::<u32>())),
                        )
                    };
                }
                let w7 = u32::from(u16::from_le(core::ptr::read_unaligned(
                    src.add(14).cast::<u16>(),
                ))) | (u32::from(*src) << 16);
                let q7 = pack_tc_quad::<4>(lut, w7);
                [
                    _mm_set_epi64x(g2!(1) as i64, g2!(0) as i64),
                    _mm_set_epi64x(g2!(3) as i64, g2!(2) as i64),
                    _mm_set_epi64x(g2!(5) as i64, g2!(4) as i64),
                    _mm_set_epi64x(q7 as i64, g2!(6) as i64),
                ]
            } else {
                macro_rules! g3 {
                    ($g:literal) => {
                        pack_tc_quad::<6>(
                            lut,
                            u32::from_le(core::ptr::read_unaligned(src.add(3 * $g).cast::<u32>())),
                        )
                    };
                }
                let w7 = (u32::from_le(core::ptr::read_unaligned(src.add(20).cast::<u32>())) >> 8)
                    | (u32::from(*src) << 24);
                let q7 = pack_tc_quad::<6>(lut, w7);
                [
                    _mm_set_epi64x(g3!(1) as i64, g3!(0) as i64),
                    _mm_set_epi64x(g3!(3) as i64, g3!(2) as i64),
                    _mm_set_epi64x(g3!(5) as i64, g3!(4) as i64),
                    _mm_set_epi64x(q7 as i64, g3!(6) as i64),
                ]
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_tc_row_codes(dst: *mut i8, src: *const u8, blocks: usize, bits: u32) {
        let pairs64 = blocks / 2;
        let has_odd = !blocks.is_multiple_of(2);
        let bbytes = mcf::tc_block_bytes(bits);
        // SAFETY: caller verified AVX2 and buffer lengths.
        unsafe {
            macro_rules! run_bits {
                ($bits:literal) => {{
                    for b64 in 0..pairs64 {
                        let [v0, v1, v2, v3] = decode_tc_block_xmm::<$bits>(src.add(b64 * bbytes));
                        let out = dst.add(b64 * 64) as *mut __m128i;
                        _mm_storeu_si128(out, v0);
                        _mm_storeu_si128(out.add(1), v1);
                        _mm_storeu_si128(out.add(2), v2);
                        _mm_storeu_si128(out.add(3), v3);
                    }
                    if has_odd {
                        let [v0, v1, _, _] =
                            decode_tc_block_xmm::<$bits>(src.add(pairs64 * bbytes));
                        let out = dst.add(pairs64 * 64) as *mut __m128i;
                        _mm_storeu_si128(out, v0);
                        _mm_storeu_si128(out.add(1), v1);
                    }
                }};
            }
            if bits == 2 {
                run_bits!(2);
            } else {
                run_bits!(3);
            }
        }
    }

    #[inline(always)]
    unsafe fn matvec_tc_with_bpg<const BITS: u32, const BPG: usize>(
        dst: &mut [f32],
        w: &super::TcWeights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
        mut dot_pair: impl FnMut(__m256i, __m256i, __m256i, __m256i) -> __m256i,
    ) {
        let pairs64 = blocks / 2;
        let has_odd = !blocks.is_multiple_of(2);
        let bbytes = mcf::tc_block_bytes(BITS);
        let row_bytes = w.blocks64_per_row * bbytes;
        let row_scale_bytes = w.groups_per_row * 2;
        let scales_ptr = w.scales.as_ptr();
        let xp = x.q16.as_ptr();
        let xsp = x.scales.as_ptr();
        let rows = dst.len();
        // SAFETY: caller verified AVX2+FMA and all buffer lengths.
        unsafe {
            let mut r = 0usize;
            while r + 2 <= rows {
                let dp0 = w.data.as_ptr().add(r * row_bytes);
                let dp1 = dp0.add(row_bytes);
                let sp0 = scales_ptr.add(r * row_scale_bytes);
                let sp1 = sp0.add(row_scale_bytes);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut b64 = 0usize;
                while b64 + 4 <= pairs64 {
                    if b64 + 8 < pairs64 {
                        _mm_prefetch(dp0.add((b64 + 8) * bbytes) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(dp1.add((b64 + 8) * bbytes) as *const i8, _MM_HINT_T0);
                    }
                    macro_rules! blk64_2row {
                        ($k:literal) => {{
                            let kk = b64 + $k;
                            let xbase = xp.add(kk * 64);
                            let x0 = load_i16x16(xbase);
                            let x1 = load_i16x16(xbase.add(16));
                            let x2 = load_i16x16(xbase.add(32));
                            let x3 = load_i16x16(xbase.add(48));
                            let [a0, a1, a2, a3] =
                                decode_tc_block_xmm::<BITS>(dp0.add(kk * bbytes));
                            let [b0, b1, b2, b3] =
                                decode_tc_block_xmm::<BITS>(dp1.add(kk * bbytes));
                            let p0a = dot_pair(
                                _mm256_cvtepi8_epi16(a0),
                                _mm256_cvtepi8_epi16(a1),
                                x0,
                                x1,
                            );
                            let p0b = dot_pair(
                                _mm256_cvtepi8_epi16(a2),
                                _mm256_cvtepi8_epi16(a3),
                                x2,
                                x3,
                            );
                            let p1a = dot_pair(
                                _mm256_cvtepi8_epi16(b0),
                                _mm256_cvtepi8_epi16(b1),
                                x0,
                                x1,
                            );
                            let p1b = dot_pair(
                                _mm256_cvtepi8_epi16(b2),
                                _mm256_cvtepi8_epi16(b3),
                                x2,
                                x3,
                            );
                            (p0a, p0b, p1a, p1b)
                        }};
                    }
                    let (a0, a1, b0, b1) = blk64_2row!(0);
                    let (a2, a3, b2, b3) = blk64_2row!(1);
                    let lo0 = reduce4_blocks(a0, a1, a2, a3);
                    let lo1 = reduce4_blocks(b0, b1, b2, b3);
                    let (a4, a5, b4, b5) = blk64_2row!(2);
                    let (a6, a7, b6, b7) = blk64_2row!(3);
                    let hi0 = reduce4_blocks(a4, a5, a6, a7);
                    let hi1 = reduce4_blocks(b4, b5, b6, b7);
                    let b = b64 * 2;
                    let d0 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi0, lo0));
                    let d1 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi1, lo1));
                    let ws0 = load_bf16_scales_x8::<BPG>(sp0, b);
                    let ws1 = load_bf16_scales_x8::<BPG>(sp1, b);
                    let xsv = _mm256_loadu_ps(xsp.add(b));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_mul_ps(ws0, xsv), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_mul_ps(ws1, xsv), acc1);
                    b64 += 4;
                }
                let mut s0 = hsum_ps(acc0);
                let mut s1 = hsum_ps(acc1);
                while b64 < pairs64 {
                    let xbase = xp.add(b64 * 64);
                    let x0 = load_i16x16(xbase);
                    let x1 = load_i16x16(xbase.add(16));
                    let x2 = load_i16x16(xbase.add(32));
                    let x3 = load_i16x16(xbase.add(48));
                    let [a0, a1, a2, a3] = decode_tc_block_xmm::<BITS>(dp0.add(b64 * bbytes));
                    let [b0, b1, b2, b3] = decode_tc_block_xmm::<BITS>(dp1.add(b64 * bbytes));
                    let b = b64 * 2;
                    let ws0 = w.block_scale(r, b);
                    let ws1 = w.block_scale(r + 1, b);
                    let xs0 = *xsp.add(b);
                    let xs1 = *xsp.add(b + 1);
                    let d0a = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(a0),
                        _mm256_cvtepi8_epi16(a1),
                        x0,
                        x1,
                    )) as f32;
                    let d0b = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(a2),
                        _mm256_cvtepi8_epi16(a3),
                        x2,
                        x3,
                    )) as f32;
                    let d1a = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(b0),
                        _mm256_cvtepi8_epi16(b1),
                        x0,
                        x1,
                    )) as f32;
                    let d1b = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(b2),
                        _mm256_cvtepi8_epi16(b3),
                        x2,
                        x3,
                    )) as f32;
                    s0 = d0a.mul_add(ws0 * xs0, s0);
                    s0 = d0b.mul_add(ws0 * xs1, s0);
                    s1 = d1a.mul_add(ws1 * xs0, s1);
                    s1 = d1b.mul_add(ws1 * xs1, s1);
                    b64 += 1;
                }
                if has_odd {
                    let xbase = xp.add(pairs64 * 64);
                    let x0 = load_i16x16(xbase);
                    let x1 = load_i16x16(xbase.add(16));
                    let [a0, a1, _, _] = decode_tc_block_xmm::<BITS>(dp0.add(pairs64 * bbytes));
                    let [b0, b1, _, _] = decode_tc_block_xmm::<BITS>(dp1.add(pairs64 * bbytes));
                    let b = pairs64 * 2;
                    let xs0 = *xsp.add(b);
                    let d0 = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(a0),
                        _mm256_cvtepi8_epi16(a1),
                        x0,
                        x1,
                    )) as f32;
                    let d1 = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(b0),
                        _mm256_cvtepi8_epi16(b1),
                        x0,
                        x1,
                    )) as f32;
                    s0 = d0.mul_add(w.block_scale(r, b) * xs0, s0);
                    s1 = d1.mul_add(w.block_scale(r + 1, b) * xs0, s1);
                }
                *dst.get_unchecked_mut(r) = s0;
                *dst.get_unchecked_mut(r + 1) = s1;
                r += 2;
            }
            if r < rows {
                let dp = w.data.as_ptr().add(r * row_bytes);
                let sp = scales_ptr.add(r * row_scale_bytes);
                let mut acc = _mm256_setzero_ps();
                let mut b64 = 0usize;
                while b64 + 4 <= pairs64 {
                    macro_rules! blk64_1row {
                        ($k:literal) => {{
                            let kk = b64 + $k;
                            let xbase = xp.add(kk * 64);
                            let [a0, a1, a2, a3] = decode_tc_block_xmm::<BITS>(dp.add(kk * bbytes));
                            (
                                dot_pair(
                                    _mm256_cvtepi8_epi16(a0),
                                    _mm256_cvtepi8_epi16(a1),
                                    load_i16x16(xbase),
                                    load_i16x16(xbase.add(16)),
                                ),
                                dot_pair(
                                    _mm256_cvtepi8_epi16(a2),
                                    _mm256_cvtepi8_epi16(a3),
                                    load_i16x16(xbase.add(32)),
                                    load_i16x16(xbase.add(48)),
                                ),
                            )
                        }};
                    }
                    let (a0, a1) = blk64_1row!(0);
                    let (a2, a3) = blk64_1row!(1);
                    let lo = reduce4_blocks(a0, a1, a2, a3);
                    let (a4, a5) = blk64_1row!(2);
                    let (a6, a7) = blk64_1row!(3);
                    let hi = reduce4_blocks(a4, a5, a6, a7);
                    let b = b64 * 2;
                    let d = _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
                    let ws = load_bf16_scales_x8::<BPG>(sp, b);
                    let xsv = _mm256_loadu_ps(xsp.add(b));
                    acc = _mm256_fmadd_ps(d, _mm256_mul_ps(ws, xsv), acc);
                    b64 += 4;
                }
                let mut s = hsum_ps(acc);
                while b64 < pairs64 {
                    let xbase = xp.add(b64 * 64);
                    let [a0, a1, a2, a3] = decode_tc_block_xmm::<BITS>(dp.add(b64 * bbytes));
                    let b = b64 * 2;
                    let ws = w.block_scale(r, b);
                    let da = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(a0),
                        _mm256_cvtepi8_epi16(a1),
                        load_i16x16(xbase),
                        load_i16x16(xbase.add(16)),
                    )) as f32;
                    let db = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(a2),
                        _mm256_cvtepi8_epi16(a3),
                        load_i16x16(xbase.add(32)),
                        load_i16x16(xbase.add(48)),
                    )) as f32;
                    s = da.mul_add(ws * *xsp.add(b), s);
                    s = db.mul_add(ws * *xsp.add(b + 1), s);
                    b64 += 1;
                }
                if has_odd {
                    let xbase = xp.add(pairs64 * 64);
                    let [a0, a1, _, _] = decode_tc_block_xmm::<BITS>(dp.add(pairs64 * bbytes));
                    let b = pairs64 * 2;
                    let d = super::reduce_i32x8(dot_pair(
                        _mm256_cvtepi8_epi16(a0),
                        _mm256_cvtepi8_epi16(a1),
                        load_i16x16(xbase),
                        load_i16x16(xbase.add(16)),
                    )) as f32;
                    s = d.mul_add(w.block_scale(r, b) * *xsp.add(b), s);
                }
                *dst.get_unchecked_mut(r) = s;
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn matvec_tc_with(
        dst: &mut [f32],
        w: &super::TcWeights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
        dot_pair: impl FnMut(__m256i, __m256i, __m256i, __m256i) -> __m256i,
    ) {
        // SAFETY: caller verified AVX2+FMA and all buffer lengths.
        unsafe {
            match (w.bits, w.blocks_per_group) {
                (2, 2) => matvec_tc_with_bpg::<2, 2>(dst, w, blocks, x, dot_pair),
                (2, _) => matvec_tc_with_bpg::<2, 4>(dst, w, blocks, x, dot_pair),
                (_, 2) => matvec_tc_with_bpg::<3, 2>(dst, w, blocks, x, dot_pair),
                (_, _) => matvec_tc_with_bpg::<3, 4>(dst, w, blocks, x, dot_pair),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_tc_rows(
        dst: &mut [f32],
        w: &super::TcWeights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: forwarded from caller.
        unsafe {
            matvec_tc_with(dst, w, blocks, x, |q0, q1, x0, x1| {
                _mm256_add_epi32(_mm256_madd_epi16(q0, x0), _mm256_madd_epi16(q1, x1))
            })
        }
    }
}

/// AVX-512 VNNI: 32 int16 per zmm, one `vpdpwssd` per block.
///
/// Compile-verified only on the port's development machine, which has no
/// AVX-512. The per-lane integer sums are the same as the AVX2 path, so the
/// block dot stays bit-identical; it still needs a run on Zen 4/5 or a
/// Sapphire Rapids part before it is trusted.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// NEON int8 * int16 block dot over 32-element blocks.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_blocks(q: &[i8], x: &[i16], out: &mut [i32]) {
        for (b, o) in out.iter_mut().enumerate() {
            let base = b * super::BLOCK;
            // SAFETY: caller verified `q` and `x` hold `out.len() * BLOCK`
            // elements.
            unsafe {
                let qp = q.as_ptr().add(base);
                let xp = x.as_ptr().add(base);
                let q0 = vld1q_s8(qp);
                let q1 = vld1q_s8(qp.add(16));
                let x0 = vld1q_s16(xp);
                let x1 = vld1q_s16(xp.add(8));
                let x2 = vld1q_s16(xp.add(16));
                let x3 = vld1q_s16(xp.add(24));
                let mut acc = vmull_s16(vget_low_s16(vmovl_s8(vget_low_s8(q0))), vget_low_s16(x0));
                acc = vmlal_high_s16(acc, vmovl_s8(vget_low_s8(q0)), x0);
                acc = vmlal_s16(acc, vget_low_s16(vmovl_high_s8(q0)), vget_low_s16(x1));
                acc = vmlal_high_s16(acc, vmovl_high_s8(q0), x1);
                acc = vmlal_s16(
                    acc,
                    vget_low_s16(vmovl_s8(vget_low_s8(q1))),
                    vget_low_s16(x2),
                );
                acc = vmlal_high_s16(acc, vmovl_s8(vget_low_s8(q1)), x2);
                acc = vmlal_s16(acc, vget_low_s16(vmovl_high_s8(q1)), vget_low_s16(x3));
                acc = vmlal_high_s16(acc, vmovl_high_s8(q1), x3);
                *o = vaddvq_s32(acc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    use super::avx2::hsum_ps;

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

    /// Lane sums of four accumulators, `[sum(z0), sum(z1), sum(z2), sum(z3)]`.
    /// Integer addition is exact, so the tree shape cannot change a result.
    #[inline(always)]
    unsafe fn reduce4(z0: __m512i, z1: __m512i, z2: __m512i, z3: __m512i) -> __m128i {
        // SAFETY: pure register shuffles; the caller enabled AVX-512F.
        unsafe {
            let s01 =
                _mm512_add_epi32(_mm512_unpacklo_epi32(z0, z1), _mm512_unpackhi_epi32(z0, z1));
            let s23 =
                _mm512_add_epi32(_mm512_unpacklo_epi32(z2, z3), _mm512_unpackhi_epi32(z2, z3));
            let q = _mm512_add_epi32(
                _mm512_unpacklo_epi64(s01, s23),
                _mm512_unpackhi_epi64(s01, s23),
            );
            let h = _mm256_add_epi32(_mm512_castsi512_si256(q), _mm512_extracti64x4_epi64::<1>(q));
            _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
        }
    }

    /// One 32-element block's dot as 16 partial lanes: the `i8` codes widen to
    /// `i16` and `vpdpwssd` sums adjacent pairs, as the 256-bit kernels do.
    #[inline(always)]
    unsafe fn block_partial(q: *const i8, x: *const i16) -> __m512i {
        // SAFETY: the caller guarantees 32 readable bytes at `q` and 32 `i16` at `x`.
        unsafe {
            _mm512_dpwssd_epi32(
                _mm512_setzero_si512(),
                _mm512_cvtepi8_epi16(_mm256_loadu_si256(q as *const __m256i)),
                _mm512_loadu_si512(x.cast()),
            )
        }
    }

    /// The exact dots of eight consecutive blocks, one per lane.
    #[inline(always)]
    unsafe fn dots8(q: *const i8, x: *const i16) -> __m256i {
        // SAFETY: the caller guarantees eight whole blocks at `q` and `x`.
        unsafe {
            let lo = reduce4(
                block_partial(q, x),
                block_partial(q.add(32), x.add(32)),
                block_partial(q.add(64), x.add(64)),
                block_partial(q.add(96), x.add(96)),
            );
            let hi = reduce4(
                block_partial(q.add(128), x.add(128)),
                block_partial(q.add(160), x.add(160)),
                block_partial(q.add(192), x.add(192)),
                block_partial(q.add(224), x.add(224)),
            );
            _mm256_set_m128i(hi, lo)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn dot_blocks(q: &[i8], x: &[i16], out: &mut [i32]) {
        let n = out.len();
        // SAFETY: the caller checked both inputs hold `n * 32` elements; each
        // block reads exactly 32 of each.
        unsafe {
            let (qp, xp) = (q.as_ptr(), x.as_ptr());
            let mut b = 0usize;
            while b + 4 <= n {
                let r = reduce4(
                    block_partial(qp.add(b * 32), xp.add(b * 32)),
                    block_partial(qp.add(b * 32 + 32), xp.add(b * 32 + 32)),
                    block_partial(qp.add(b * 32 + 64), xp.add(b * 32 + 64)),
                    block_partial(qp.add(b * 32 + 96), xp.add(b * 32 + 96)),
                );
                _mm_storeu_si128(out.as_mut_ptr().add(b) as *mut __m128i, r);
                b += 4;
            }
            while b < n {
                out[b] = reduce16(block_partial(qp.add(b * 32), xp.add(b * 32)));
                b += 1;
            }
        }
    }

    /// Raw `q8` matvec with the float fold of the 256-bit kernels: lane `j` of
    /// the accumulator takes block `b + j`, so results match bit for bit.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn matvec_raw_q8_rows(
        dst: &mut [f32],
        w: &super::Q8Weights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: the caller verified the features and every buffer length.
        unsafe {
            let (xp, xs) = (x.q16.as_ptr(), x.scales.as_ptr());
            let row_q = blocks * super::BLOCK;
            for (r, out) in dst.iter_mut().enumerate() {
                let qp = w.q.as_ptr().add(r * row_q);
                let sp = w.scales.as_ptr().add(r * blocks);
                let mut acc = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= blocks {
                    if b + 16 < blocks {
                        _mm_prefetch(qp.wrapping_add((b + 16) * 32), _MM_HINT_T0);
                    }
                    let d = _mm256_cvtepi32_ps(dots8(qp.add(b * 32), xp.add(b * 32)));
                    let ws = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(b) as *const __m128i));
                    let xsv = _mm256_loadu_ps(xs.add(b));
                    acc = _mm256_fmadd_ps(d, _mm256_mul_ps(ws, xsv), acc);
                    b += 8;
                }
                let mut s = hsum_ps(acc);
                while b < blocks {
                    let d = reduce16(block_partial(qp.add(b * 32), xp.add(b * 32)));
                    s += d as f32 * (super::fp16_to_f32(*sp.add(b)) * *xs.add(b));
                    b += 1;
                }
                *out = s;
            }
        }
    }

    /// Dot of four `nq4`/`aq4` blocks (64 data bytes) against the byte planes
    /// of two adjacent pairs; lane `i` of the result holds block `i`'s four
    /// partial dwords.
    pub(super) trait Quad4Dot {
        type State: Copy;
        unsafe fn quad(state: Self::State, v: __m512i, xe: __m512i, xo: __m512i) -> __m512i;
    }

    struct Nq4Quad;
    impl Quad4Dot for Nq4Quad {
        /// Nibble mask and the unsigned level table.
        type State = (__m512i, __m512i);
        #[inline(always)]
        unsafe fn quad(
            (mask, table): Self::State,
            v: __m512i,
            xe: __m512i,
            xo: __m512i,
        ) -> __m512i {
            // SAFETY: pure register arithmetic under the caller's features.
            unsafe {
                let we = _mm512_shuffle_epi8(table, _mm512_and_si512(v, mask));
                let wo =
                    _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16::<4>(v), mask));
                _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), we, xe), wo, xo)
            }
        }
    }

    struct Aq4Quad;
    impl Quad4Dot for Aq4Quad {
        type State = __m512i;
        #[inline(always)]
        unsafe fn quad(mask: Self::State, v: __m512i, xe: __m512i, xo: __m512i) -> __m512i {
            // SAFETY: pure register arithmetic under the caller's features.
            unsafe {
                let qe = _mm512_and_si512(v, mask);
                let qo = _mm512_and_si512(_mm512_srli_epi16::<4>(v), mask);
                _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), qe, xe), qo, xo)
            }
        }
    }

    /// Even and odd activation planes of four blocks. A pair's planes are
    /// `[even:32 | odd:32]`, so two pairs gather into one register each.
    #[inline(always)]
    unsafe fn planes_xe_xo(pp: *const u8) -> (__m512i, __m512i) {
        // SAFETY: the caller guarantees two whole pairs (128 bytes) at `pp`.
        unsafe {
            let ld = |off: usize| _mm256_loadu_si256(pp.add(off) as *const __m256i);
            (
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ld(0)), ld(64)),
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ld(32)), ld(96)),
            )
        }
    }

    /// Eight block dots, in block order, from two quads' partial lanes.
    #[inline(always)]
    unsafe fn dots_in_order(q0: __m512i, q1: __m512i) -> __m256i {
        // SAFETY: pure register shuffles under the caller's features.
        unsafe {
            let u = _mm512_add_epi32(_mm512_unpacklo_epi32(q0, q1), _mm512_unpackhi_epi32(q0, q1));
            let w = _mm512_add_epi32(u, _mm512_shuffle_epi32::<_MM_PERM_BADC>(u));
            let idx = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0);
            _mm512_castsi512_si256(_mm512_permutexvar_epi32(idx, w))
        }
    }

    /// Folds the blocks of one row from `b0` on into `s`, up to four blocks at
    /// a time through masked loads so no read crosses the row's end.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn fold_tail<D: Quad4Dot, F: super::avx2::Fold4Row>(
        dp: *const u8,
        pp: *const u8,
        state: D::State,
        fold: &F,
        r: usize,
        b0: usize,
        blocks: usize,
        mut s: f32,
    ) -> f32 {
        // SAFETY: `dp` holds `blocks` blocks and `pp` the pairs covering them.
        unsafe {
            let mut b = b0;
            while b < blocks {
                let n = (blocks - b).min(4);
                let mask = (u64::MAX >> (64 - n * 16)) as __mmask64;
                let v = _mm512_maskz_loadu_epi8(mask, dp.add(b * 16) as *const i8);
                let p = pp.add((b / 2) * 64);
                let ld = |off: usize| _mm256_loadu_si256(p.add(off) as *const __m256i);
                let (e1, o1) = if n > 2 {
                    (ld(64), ld(96))
                } else {
                    (_mm256_setzero_si256(), _mm256_setzero_si256())
                };
                let xe = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ld(0)), e1);
                let xo = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ld(32)), o1);
                let mut t = [0i32; 16];
                _mm512_storeu_si512(t.as_mut_ptr().cast(), D::quad(state, v, xe, xo));
                for i in 0..n {
                    let d = t[4 * i] + t[4 * i + 1] + t[4 * i + 2] + t[4 * i + 3];
                    s += fold.fold1(r, b + i, d);
                }
                b += n;
            }
            s
        }
    }

    /// Two-row-plus-one-row matvec over 16-byte 4-bit blocks and `i8` planes,
    /// the zmm form of `avx2::planes_4bit_rows_with`. Each pass folds eight
    /// blocks into the same eight-lane float accumulator as the 256-bit
    /// kernels, so outputs are bit-identical.
    #[inline(always)]
    unsafe fn planes_rows<D: Quad4Dot, F: super::avx2::Fold4Row>(
        dst: &mut [f32],
        data_ptr: *const u8,
        blocks: usize,
        pp: *const u8,
        state: D::State,
        fold: &F,
    ) {
        let row_bytes = blocks * super::NQ4_BLOCK_BYTES;
        let rows = dst.len();
        // SAFETY: the caller verified the features and every extent.
        unsafe {
            let mut r = 0usize;
            while r + 2 <= rows {
                let dp0 = data_ptr.add(r * row_bytes);
                let dp1 = dp0.add(row_bytes);
                let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                let mut b = 0usize;
                while b + 8 <= blocks {
                    if b + 20 <= blocks {
                        // Prefetch never faults, and `wrapping_add` keeps the
                        // address arithmetic defined at the end of a row.
                        for dp in [dp0, dp1] {
                            _mm_prefetch(dp.wrapping_add((b + 16) * 16) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(
                                dp.wrapping_add((b + 16) * 16 + 64) as *const i8,
                                _MM_HINT_T0,
                            );
                        }
                    }
                    let p = pp.add((b / 2) * 64);
                    let (xe0, xo0) = planes_xe_xo(p);
                    let (xe1, xo1) = planes_xe_xo(p.add(128));
                    let ld =
                        |dp: *const u8, k: usize| _mm512_loadu_si512(dp.add((b + k) * 16).cast());
                    let i0 = dots_in_order(
                        D::quad(state, ld(dp0, 0), xe0, xo0),
                        D::quad(state, ld(dp0, 4), xe1, xo1),
                    );
                    let i1 = dots_in_order(
                        D::quad(state, ld(dp1, 0), xe0, xo0),
                        D::quad(state, ld(dp1, 4), xe1, xo1),
                    );
                    acc0 = fold.fold8(r, b, i0, acc0);
                    acc1 = fold.fold8(r + 1, b, i1, acc1);
                    b += 8;
                }
                let s0 = fold_tail::<D, F>(dp0, pp, state, fold, r, b, blocks, hsum_ps(acc0));
                let s1 = fold_tail::<D, F>(dp1, pp, state, fold, r + 1, b, blocks, hsum_ps(acc1));
                *dst.get_unchecked_mut(r) = s0;
                *dst.get_unchecked_mut(r + 1) = s1;
                r += 2;
            }
            if r < rows {
                let dp = data_ptr.add(r * row_bytes);
                let mut acc = _mm256_setzero_ps();
                let mut b = 0usize;
                while b + 8 <= blocks {
                    let p = pp.add((b / 2) * 64);
                    let (xe0, xo0) = planes_xe_xo(p);
                    let (xe1, xo1) = planes_xe_xo(p.add(128));
                    let ld = |k: usize| _mm512_loadu_si512(dp.add((b + k) * 16).cast());
                    let i0 = dots_in_order(
                        D::quad(state, ld(0), xe0, xo0),
                        D::quad(state, ld(4), xe1, xo1),
                    );
                    acc = fold.fold8(r, b, i0, acc);
                    b += 8;
                }
                *dst.get_unchecked_mut(r) =
                    fold_tail::<D, F>(dp, pp, state, fold, r, b, blocks, hsum_ps(acc));
            }
        }
    }

    #[inline(always)]
    unsafe fn nq4_planes_bpg<const BPG: usize>(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: forwarded caller contract.
        unsafe {
            let pp = planes.as_ptr();
            let total_pairs = blocks.div_ceil(2);
            let fold = super::avx2::Nq4Fold::<BPG, true> {
                w,
                scales_ptr: w.scales.as_ptr(),
                row_scale_bytes: w.groups_per_row * 2,
                xs: x_scales.as_ptr(),
                bias_ptr: pp.add(total_pairs * super::NQ4_I8_PAIR_BYTES) as *const i32,
            };
            let table = _mm512_broadcast_i32x4(_mm_loadu_si128(
                super::NQ4_LEVELS_U8.as_ptr() as *const __m128i
            ));
            planes_rows::<Nq4Quad, _>(
                dst,
                w.data.as_ptr(),
                blocks,
                pp,
                (_mm512_set1_epi8(0x0F), table),
                &fold,
            );
        }
    }

    /// `nq4` matvec over exact `i8` activation planes, with the bias fold of
    /// the 256-bit kernels.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn matvec_nq4_i8_planes_rows(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: forwarded caller contract.
        unsafe {
            match w.blocks_per_group {
                1 => nq4_planes_bpg::<1>(dst, w, blocks, x_scales, planes),
                2 => nq4_planes_bpg::<2>(dst, w, blocks, x_scales, planes),
                4 => nq4_planes_bpg::<4>(dst, w, blocks, x_scales, planes),
                _ => nq4_planes_bpg::<8>(dst, w, blocks, x_scales, planes),
            }
        }
    }

    #[inline(always)]
    unsafe fn aq4_planes_bpg<const BPG: usize, const IS_OFFSET: bool>(
        dst: &mut [f32],
        w: &super::Aq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: forwarded caller contract.
        unsafe {
            let pp = planes.as_ptr();
            let total_pairs = blocks.div_ceil(2);
            let fold = super::avx2::Aq4Fold::<BPG, IS_OFFSET> {
                w,
                scales_ptr: w.scales.as_ptr(),
                bias_w_ptr: w.bias.as_ptr(),
                row_scale_bytes: w.groups_per_row * 2,
                xs: x_scales.as_ptr(),
                xbias_ptr: pp.add(total_pairs * super::NQ4_I8_PAIR_BYTES) as *const i32,
            };
            planes_rows::<Aq4Quad, _>(
                dst,
                w.data.as_ptr(),
                blocks,
                pp,
                _mm512_set1_epi8(0x0F),
                &fold,
            );
        }
    }

    /// `aq4`/`aq4m` matvec over exact `i8` activation planes.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn matvec_aq4_planes_rows(
        dst: &mut [f32],
        w: &super::Aq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: forwarded caller contract.
        unsafe {
            let offset = matches!(w.form, mcf::AqForm::Offset);
            match (offset, w.group / super::BLOCK) {
                (true, 1) => aq4_planes_bpg::<1, true>(dst, w, blocks, x_scales, planes),
                (true, 2) => aq4_planes_bpg::<2, true>(dst, w, blocks, x_scales, planes),
                (true, 4) => aq4_planes_bpg::<4, true>(dst, w, blocks, x_scales, planes),
                (true, _) => aq4_planes_bpg::<8, true>(dst, w, blocks, x_scales, planes),
                (false, 1) => aq4_planes_bpg::<1, false>(dst, w, blocks, x_scales, planes),
                (false, 2) => aq4_planes_bpg::<2, false>(dst, w, blocks, x_scales, planes),
                (false, 4) => aq4_planes_bpg::<4, false>(dst, w, blocks, x_scales, planes),
                (false, _) => aq4_planes_bpg::<8, false>(dst, w, blocks, x_scales, planes),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use core::arch::asm;
    use core::arch::x86_64::*;

    use super::avx2::{load_i8x16_as_i16, load_i16x16};

    /// Defines a wrapper around one VNNI instruction in its VEX encoding.
    ///
    /// Rust's `_mm256_dpwssd_epi32` and `_mm256_dpbusd_epi32` lower to the EVEX
    /// form (`62 ...`), which faults on CPUs that have AVX-VNNI but no
    /// AVX-512, such as Alder Lake. The `{vex}` pseudo-prefix forces the VEX
    /// encoding (`c4 ...`); objdump shows it as `{vex} vpdpwssd %ymm, %ymm,
    /// %ymm`. The prefix is spelled in this one place so no instruction can
    /// lose it.
    macro_rules! vex_vnni {
        ($name:ident, $op:literal) => {
            #[inline]
            #[target_feature(enable = "avx2,avxvnni")]
            unsafe fn $name(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
                let mut out = acc;
                // SAFETY: caller has avx2 and avxvnni; the asm is pure
                // register work with no memory access and no clobbers beyond
                // its operands.
                unsafe {
                    asm!(
                        concat!("{{vex}} ", $op, " {acc}, {a}, {b}"),
                        acc = inout(ymm_reg) out,
                        a = in(ymm_reg) a,
                        b = in(ymm_reg) b,
                        options(pure, nomem, nostack),
                    );
                }
                out
            }
        };
    }

    // Accumulates signed 16-bit pair products.
    vex_vnni!(dpwssd, "vpdpwssd");
    // Accumulates unsigned-byte by signed-byte products.
    vex_vnni!(dpbusd, "vpdpbusd");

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
                *o = super::reduce_i32x8(acc);
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_k6_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds `out.len() * 24` bytes and `x` holds `out.len() * 32`.
        unsafe {
            for (b, o) in out.iter_mut().enumerate() {
                let (q0, q1) =
                    super::avx2::unpack_k6_i16x32_x4(data.as_ptr().add(b * super::K6_BLOCK_BYTES));
                let base = b * super::BLOCK;
                let mut acc = _mm256_setzero_si256();
                acc = dpwssd(
                    acc,
                    _mm256_srai_epi16(q0, 2),
                    load_i16x16(x.as_ptr().add(base)),
                );
                acc = dpwssd(
                    acc,
                    _mm256_srai_epi16(q1, 2),
                    load_i16x16(x.as_ptr().add(base + 16)),
                );
                *o = super::reduce_i32x8(acc);
            }
        }
    }

    /// `out[b] = dot(unpack(data + b * bytes), x[b*32..])` with `vpdpwssd`.
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dot_unpacked<F>(data: &[u8], bytes: usize, x: &[i16], out: &mut [i32], unpack: F)
    where
        F: Fn(*const u8) -> (__m256i, __m256i),
    {
        // SAFETY: the caller checked `data` holds `out.len() * bytes` bytes,
        // all `unpack` reads, and `x` holds `out.len() * 32` values.
        unsafe {
            for (b, o) in out.iter_mut().enumerate() {
                let (q0, q1) = unpack(data.as_ptr().add(b * bytes));
                let base = b * super::BLOCK;
                let mut acc = _mm256_setzero_si256();
                acc = dpwssd(acc, q0, load_i16x16(x.as_ptr().add(base)));
                acc = dpwssd(acc, q1, load_i16x16(x.as_ptr().add(base + 16)));
                *o = super::reduce_i32x8(acc);
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_k6_blocks_x4(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds `out.len() * 24` bytes and `x` holds `out.len() * 32`.
        unsafe {
            dot_unpacked(data, super::K6_BLOCK_BYTES, x, out, |p| {
                super::avx2::unpack_k6_i16x32_x4(p)
            })
        }
    }

    #[inline(always)]
    unsafe fn q8_block_dot_vnni(qp: *const i8, x0: __m256i, x1: __m256i) -> __m256i {
        // SAFETY: caller verified AVX-VNNI and 32 readable bytes at `qp`.
        unsafe {
            let mut acc = _mm256_setzero_si256();
            acc = dpwssd(acc, load_i8x16_as_i16(qp), x0);
            dpwssd(acc, load_i8x16_as_i16(qp.add(16)), x1)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn matvec_raw_q8_rows(
        dst: &mut [f32],
        w: &super::Q8Weights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: caller verified AVX2+FMA+F16C+AVX-VNNI and buffer bounds.
        unsafe { super::avx2::raw_q8_rows_body!(dst, w, blocks, x, q8_block_dot_vnni) };
    }

    /// The dot of two `nq4` blocks (32 data bytes) against signed `i8`
    /// activations packed as `[blk A even:16 | blk B even:16]` and
    /// `[blk A odd:16 | blk B odd:16]`. `table_u8` holds `NQ4_LEVELS + 128`, so
    /// the raw dot equals `dot(w, x) + 128 * sum(x_b)`, leaving one bias
    /// subtraction per block amortized across 8 blocks.
    #[inline(always)]
    unsafe fn nq4_i8_pair_partials_loaded(
        v: __m256i,
        xe: __m256i,
        xo: __m256i,
        mask: __m256i,
        table_u8: __m256i,
    ) -> __m256i {
        // SAFETY: caller has AVX2+AVX-VNNI; pure register VNNI arithmetic.
        unsafe {
            let we = _mm256_shuffle_epi8(table_u8, _mm256_and_si256(v, mask));
            let wo = _mm256_shuffle_epi8(table_u8, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask));
            dpbusd(dpbusd(_mm256_setzero_si256(), we, xe), wo, xo)
        }
    }

    /// The dot of two `nq4` blocks (32 data bytes) with their activation
    /// planes, as per-lane partial sums: lane 0 holds block A's four dwords,
    /// lane 1 block B's.
    ///
    /// With `x = 256 * hi + lo` and `hi' = hi + 128`, the exact dot is
    /// `D(lo) + 256 * (D(hi') - 128 * sum(q))`, and `128 * sum(q)` comes from
    /// a dot against a constant. No step saturates, so the result equals the
    /// i16 `vpmaddwd` path bit for bit.
    #[inline(always)]
    unsafe fn nq4_pair_partials_loaded(
        v: __m256i,
        p: [__m256i; 4],
        mask: __m256i,
        table: __m256i,
        bias: __m256i,
    ) -> __m256i {
        // SAFETY: pure register VNNI work on loaded activation plane vectors.
        unsafe {
            let even = _mm256_shuffle_epi8(table, _mm256_and_si256(v, mask));
            let odd = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask));
            let zero = _mm256_setzero_si256();
            let sum_q = dpbusd(dpbusd(zero, bias, even), bias, odd);
            let lo = dpbusd(dpbusd(zero, p[0], even), p[1], odd);
            let hi = dpbusd(dpbusd(zero, p[2], even), p[3], odd);
            _mm256_add_epi32(lo, _mm256_slli_epi32(_mm256_sub_epi32(hi, sum_q), 8))
        }
    }

    #[inline(always)]
    unsafe fn nq4_pair_partials<const IS_I8: bool>(
        v: __m256i,
        planes: *const u8,
        mask: __m256i,
        table: __m256i,
        bias: __m256i,
    ) -> __m256i {
        // SAFETY: caller guarantees readable plane bytes at `planes`.
        unsafe {
            if IS_I8 {
                let xe = _mm256_loadu_si256(planes as *const __m256i);
                let xo = _mm256_loadu_si256(planes.add(32) as *const __m256i);
                nq4_i8_pair_partials_loaded(v, xe, xo, mask, table)
            } else {
                let p = [
                    _mm256_loadu_si256(planes as *const __m256i),
                    _mm256_loadu_si256(planes.add(32) as *const __m256i),
                    _mm256_loadu_si256(planes.add(64) as *const __m256i),
                    _mm256_loadu_si256(planes.add(96) as *const __m256i),
                ];
                nq4_pair_partials_loaded(v, p, mask, table, bias)
            }
        }
    }

    #[inline(always)]
    unsafe fn nq4_pair_partials_2row<const IS_I8: bool>(
        v0: __m256i,
        v1: __m256i,
        planes: *const u8,
        mask: __m256i,
        table: __m256i,
        bias: __m256i,
    ) -> (__m256i, __m256i) {
        // SAFETY: caller guarantees readable plane bytes at `planes`.
        unsafe {
            if IS_I8 {
                let xe = _mm256_loadu_si256(planes as *const __m256i);
                let xo = _mm256_loadu_si256(planes.add(32) as *const __m256i);
                (
                    nq4_i8_pair_partials_loaded(v0, xe, xo, mask, table),
                    nq4_i8_pair_partials_loaded(v1, xe, xo, mask, table),
                )
            } else {
                let p = [
                    _mm256_loadu_si256(planes as *const __m256i),
                    _mm256_loadu_si256(planes.add(32) as *const __m256i),
                    _mm256_loadu_si256(planes.add(64) as *const __m256i),
                    _mm256_loadu_si256(planes.add(96) as *const __m256i),
                ];
                (
                    nq4_pair_partials_loaded(v0, p, mask, table, bias),
                    nq4_pair_partials_loaded(v1, p, mask, table, bias),
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn nq4_planes_8blocks<const IS_I8: bool>(
        dp: *const u8,
        pp: *const u8,
        bias_ptr: *const i32,
        b_abs: usize,
        order: __m256i,
        mask: __m256i,
        table: __m256i,
        bias: __m256i,
    ) -> __m256i {
        const { assert!(super::NQ4_I8_PAIR_BYTES == 64 && super::NQ4_PLANE_PAIR_BYTES == 128) };
        let pair_stride = if IS_I8 {
            super::NQ4_I8_PAIR_BYTES
        } else {
            super::NQ4_PLANE_PAIR_BYTES
        };
        unsafe {
            let t0 = nq4_pair_partials::<IS_I8>(
                _mm256_loadu_si256(dp as *const __m256i),
                pp,
                mask,
                table,
                bias,
            );
            let t1 = nq4_pair_partials::<IS_I8>(
                _mm256_loadu_si256(dp.add(32) as *const __m256i),
                pp.add(pair_stride),
                mask,
                table,
                bias,
            );
            let t2 = nq4_pair_partials::<IS_I8>(
                _mm256_loadu_si256(dp.add(64) as *const __m256i),
                pp.add(2 * pair_stride),
                mask,
                table,
                bias,
            );
            let t3 = nq4_pair_partials::<IS_I8>(
                _mm256_loadu_si256(dp.add(96) as *const __m256i),
                pp.add(3 * pair_stride),
                mask,
                table,
                bias,
            );
            let h1 = _mm256_hadd_epi32(t0, t1);
            let h2 = _mm256_hadd_epi32(t2, t3);
            let raw = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(h1, h2), order);
            if IS_I8 {
                let bv = _mm256_loadu_si256(bias_ptr.add(b_abs) as *const __m256i);
                _mm256_sub_epi32(raw, bv)
            } else {
                raw
            }
        }
    }

    struct Nq4VnniDot<const IS_I8: bool>;
    impl<const IS_I8: bool> super::avx2::Pair4Dot for Nq4VnniDot<IS_I8> {
        type State = (__m256i, __m256i, __m256i);
        #[inline(always)]
        unsafe fn pair1((mask, table, bias): Self::State, v: __m256i, pp: *const u8) -> __m256i {
            unsafe { nq4_pair_partials::<IS_I8>(v, pp, mask, table, bias) }
        }
        #[inline(always)]
        unsafe fn pair2(
            (mask, table, bias): Self::State,
            v0: __m256i,
            v1: __m256i,
            pp: *const u8,
        ) -> (__m256i, __m256i) {
            unsafe { nq4_pair_partials_2row::<IS_I8>(v0, v1, pp, mask, table, bias) }
        }
    }

    struct Aq4VnniDot;
    impl super::avx2::Pair4Dot for Aq4VnniDot {
        type State = __m256i;
        #[inline(always)]
        unsafe fn pair1(mask: Self::State, v: __m256i, pp: *const u8) -> __m256i {
            unsafe {
                let xe = _mm256_loadu_si256(pp as *const __m256i);
                let xo = _mm256_loadu_si256(pp.add(32) as *const __m256i);
                aq4_vnni_i8_pair_loaded(v, xe, xo, mask)
            }
        }
        #[inline(always)]
        unsafe fn pair2(
            mask: Self::State,
            v0: __m256i,
            v1: __m256i,
            pp: *const u8,
        ) -> (__m256i, __m256i) {
            unsafe {
                let xe = _mm256_loadu_si256(pp as *const __m256i);
                let xo = _mm256_loadu_si256(pp.add(32) as *const __m256i);
                (
                    aq4_vnni_i8_pair_loaded(v0, xe, xo, mask),
                    aq4_vnni_i8_pair_loaded(v1, xe, xo, mask),
                )
            }
        }
    }

    #[inline(always)]
    unsafe fn matvec_nq4_planes_bpg<const BPG: usize, const IS_I8: bool>(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: caller verified AVX2+FMA+AVX-VNNI and all slice bounds.
        unsafe {
            let state = (
                _mm256_set1_epi8(0x0F),
                _mm256_broadcastsi128_si256(_mm_loadu_si128(if IS_I8 {
                    super::NQ4_LEVELS_U8.as_ptr() as *const __m128i
                } else {
                    mcf::NQ4_LEVELS.as_ptr() as *const __m128i
                })),
                _mm256_set1_epi8(-128),
            );
            if IS_I8 {
                super::avx2::nq4_planes_rows_with::<
                    BPG,
                    { super::NQ4_I8_PAIR_BYTES },
                    true,
                    Nq4VnniDot<true>,
                >(dst, w, blocks, x_scales, planes, state);
            } else {
                super::avx2::nq4_planes_rows_with::<
                    BPG,
                    { super::NQ4_PLANE_PAIR_BYTES },
                    false,
                    Nq4VnniDot<false>,
                >(dst, w, blocks, x_scales, planes, state);
            }
        }
    }

    #[inline(always)]
    unsafe fn aq4_vnni_i8_pair_loaded(
        v: __m256i,
        xe: __m256i,
        xo: __m256i,
        mask: __m256i,
    ) -> __m256i {
        // SAFETY: caller verified AVX2+AVX-VNNI; unsigned nibbles 0..=15 x signed i8.
        unsafe {
            let qe = _mm256_and_si256(v, mask);
            let qo = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            dpbusd(dpbusd(_mm256_setzero_si256(), qe, xe), qo, xo)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn matvec_aq4_planes_rows(
        dst: &mut [f32],
        w: &super::Aq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
    ) {
        // SAFETY: caller verified AVX2+FMA+F16C+AVX-VNNI and all bounds.
        unsafe {
            let mask = _mm256_set1_epi8(0x0F);
            let is_offset = matches!(w.form, mcf::AqForm::Offset);
            match (is_offset, w.group / super::BLOCK) {
                (true, 1) => super::avx2::aq4_planes_rows_with::<1, true, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
                (true, 2) => super::avx2::aq4_planes_rows_with::<2, true, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
                (true, 4) => super::avx2::aq4_planes_rows_with::<4, true, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
                (true, _) => super::avx2::aq4_planes_rows_with::<8, true, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
                (false, 1) => super::avx2::aq4_planes_rows_with::<1, false, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
                (false, 2) => super::avx2::aq4_planes_rows_with::<2, false, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
                (false, 4) => super::avx2::aq4_planes_rows_with::<4, false, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
                (false, _) => super::avx2::aq4_planes_rows_with::<8, false, Aq4VnniDot>(
                    dst, w, blocks, x_scales, planes, mask,
                ),
            }
        }
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn matvec_nq4_planes_rows(
        dst: &mut [f32],
        w: &super::Nq4Weights<'_>,
        blocks: usize,
        x_scales: &[f32],
        planes: &[u8],
        is_i8: bool,
    ) {
        // SAFETY: forwarded from caller.
        unsafe {
            match (is_i8, w.blocks_per_group) {
                (true, 1) => matvec_nq4_planes_bpg::<1, true>(dst, w, blocks, x_scales, planes),
                (true, 2) => matvec_nq4_planes_bpg::<2, true>(dst, w, blocks, x_scales, planes),
                (true, 4) => matvec_nq4_planes_bpg::<4, true>(dst, w, blocks, x_scales, planes),
                (true, _) => matvec_nq4_planes_bpg::<8, true>(dst, w, blocks, x_scales, planes),
                (false, 1) => matvec_nq4_planes_bpg::<1, false>(dst, w, blocks, x_scales, planes),
                (false, 2) => matvec_nq4_planes_bpg::<2, false>(dst, w, blocks, x_scales, planes),
                (false, 4) => matvec_nq4_planes_bpg::<4, false>(dst, w, blocks, x_scales, planes),
                (false, _) => matvec_nq4_planes_bpg::<8, false>(dst, w, blocks, x_scales, planes),
            }
        }
    }

    #[inline(always)]
    unsafe fn dot_nq4_planes_inner<const IS_I8: bool>(
        data: &[u8],
        planes: &[u8],
        total_blocks: usize,
        start_block: usize,
        out: &mut [i32],
    ) {
        let pair_stride = if IS_I8 {
            super::NQ4_I8_PAIR_BYTES
        } else {
            super::NQ4_PLANE_PAIR_BYTES
        };
        let total_pairs = total_blocks.div_ceil(2);
        let n = out.len();
        // SAFETY: the caller checked `data` holds `n * 16` bytes and `planes`
        // covers `total_blocks` blocks with even `start_block`.
        unsafe {
            let dp = data.as_ptr();
            let pp_base = planes.as_ptr();
            let pp = pp_base.add((start_block / 2) * pair_stride);
            let bias_ptr = pp_base.add(total_pairs * super::NQ4_I8_PAIR_BYTES) as *const i32;
            let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            let mask = _mm256_set1_epi8(0x0F);
            let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(if IS_I8 {
                super::NQ4_LEVELS_U8.as_ptr() as *const __m128i
            } else {
                mcf::NQ4_LEVELS.as_ptr() as *const __m128i
            }));
            let bias = _mm256_set1_epi8(-128);
            let mut b = 0;
            while b + 8 <= n {
                let r = nq4_planes_8blocks::<IS_I8>(
                    dp.add(b * 16),
                    pp.add((b / 2) * pair_stride),
                    bias_ptr,
                    start_block + b,
                    order,
                    mask,
                    table,
                    bias,
                );
                _mm256_storeu_si256(out.as_mut_ptr().add(b) as *mut __m256i, r);
                b += 8;
            }
            while b < n {
                let v = if b + 2 <= n {
                    _mm256_loadu_si256(dp.add(b * 16) as *const __m256i)
                } else {
                    let mut tail = [0u8; 32];
                    core::ptr::copy_nonoverlapping(dp.add(b * 16), tail.as_mut_ptr(), 16);
                    _mm256_loadu_si256(tail.as_ptr() as *const __m256i)
                };
                let t =
                    nq4_pair_partials::<IS_I8>(v, pp.add((b / 2) * pair_stride), mask, table, bias);
                let r = _mm256_hadd_epi32(_mm256_hadd_epi32(t, t), t);
                let mut d0 = _mm256_extract_epi32::<0>(r);
                if IS_I8 {
                    d0 -= core::ptr::read_unaligned(bias_ptr.add(start_block + b));
                }
                out[b] = d0;
                if b + 1 < n {
                    let mut d1 = _mm256_extract_epi32::<4>(r);
                    if IS_I8 {
                        d1 -= core::ptr::read_unaligned(bias_ptr.add(start_block + b + 1));
                    }
                    out[b + 1] = d1;
                }
                b += 2;
            }
        }
    }

    /// `out[b] = dot(levels(data[b*16..]), x_{start_block+b})` from the planes
    /// of `super::fill_nq4_activation_planes`. Eight blocks at a time share one
    /// horizontal-add tree.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_nq4_planes(
        data: &[u8],
        planes: &[u8],
        total_blocks: usize,
        start_block: usize,
        is_i8: bool,
        out: &mut [i32],
    ) {
        // SAFETY: forwarded from caller.
        unsafe {
            if is_i8 {
                dot_nq4_planes_inner::<true>(data, planes, total_blocks, start_block, out);
            } else {
                dot_nq4_planes_inner::<false>(data, planes, total_blocks, start_block, out);
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_nq4_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds `out.len() * 16` bytes and `x` holds `out.len() * 32`.
        unsafe {
            dot_unpacked(data, super::NQ4_BLOCK_BYTES, x, out, |p| {
                super::avx2::unpack_nq4_i16x32(p)
            })
        }
    }

    /// # Safety
    /// As [`avx2::matvec_tq_rows`], plus AVX-VNNI.
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn matvec_tq_rows(
        dst: &mut [f32],
        w: &super::TqWeights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe {
            super::avx2::matvec_tq_with(dst, w, blocks, x, |q0, q1, x0, x1| {
                dpwssd(dpwssd(_mm256_setzero_si256(), q0, x0), q1, x1)
            })
        }
    }

    /// # Safety
    /// Caller verified `avx2,fma,avxvnni` and bounds in [`super::matvec_tc`].
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn matvec_tc_rows(
        dst: &mut [f32],
        w: &super::TcWeights<'_>,
        blocks: usize,
        x: &super::QuantVec<'_>,
    ) {
        // SAFETY: forwarded from caller.
        unsafe {
            super::avx2::matvec_tc_with(dst, w, blocks, x, |q0, q1, x0, x1| {
                dpwssd(dpwssd(_mm256_setzero_si256(), q0, x0), q1, x1)
            })
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_tq_blocks(data: &[u8], x: &[i16], out: &mut [i32]) {
        // SAFETY: caller checked `data` holds the super-blocks of `out.len()`
        // blocks and `x` holds `out.len() * 32`.
        unsafe {
            let (x, out_ptr) = (x.as_ptr(), out.as_mut_ptr());
            super::avx2::for_each_tq_block(data.as_ptr(), out.len(), |b, q0, q1| {
                let base = b * super::BLOCK;
                let mut acc = _mm256_setzero_si256();
                acc = dpwssd(acc, q0, load_i16x16(x.add(base)));
                acc = dpwssd(acc, q1, load_i16x16(x.add(base + 16)));
                *out_ptr.add(b) = super::reduce_i32x8(acc);
            });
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

    /// `matvec_aq4` against an f64 sum over the format crate's own decode,
    /// for both forms, a partial final group, and odd row counts; then the
    /// same weights read with the other form must miss by far more.
    #[test]
    fn matvec_aq4_matches_format_decode_for_both_forms() {
        for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
            let dtype = mcf::aq_dtype(form);
            let (rows, cols) = (7usize, 320usize);
            let bpr = cols / BLOCK;
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173).sin() * 1.7 - 0.2 + (i % 11) as f32 * 0.03)
                .collect();
            let payload = mcf::encode_aq_tensor(&src, rows, cols, dtype).unwrap();
            let layout = mcf::aq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
            let w = Aq4Weights::from_payload(&payload, &layout).unwrap();

            let x16 = pattern_x(cols);
            let xs: Vec<f32> = (0..bpr).map(|b| 1.0 / 32768.0 + b as f32 * 1e-6).collect();
            let x = QuantVec {
                q16: &x16,
                scales: &xs,
            };

            let mut got = vec![0.0f32; rows];
            matvec_aq4(&mut got, &w, bpr, &x, cols);

            let mut dense = vec![0.0f32; cols];
            let mut decoded = vec![0.0f32; cols];
            for (r, &got_r) in got.iter().enumerate() {
                mcf::decode_aq_row(&payload, &layout, r, &mut dense).unwrap();
                decode_aq4_row(&w, r, bpr, cols, &mut decoded);
                for c in 0..cols {
                    let tol = dense[c].abs() * 2e-7;
                    assert!((decoded[c] - dense[c]).abs() <= tol, "{form:?} r{r} c{c}");
                }
                let want: f64 = (0..cols)
                    .map(|c| f64::from(dense[c]) * f64::from(x16[c]) * f64::from(xs[c / BLOCK]))
                    .sum();
                let err = (f64::from(got_r) - want).abs();
                assert!(
                    err <= 1e-4 * want.abs().max(1.0),
                    "{form:?} row {r}: {got_r} vs {want}",
                );
            }

            let other = match form {
                mcf::AqForm::Offset => mcf::AqForm::Min,
                mcf::AqForm::Min => mcf::AqForm::Offset,
            };
            let wrong = Aq4Weights { form: other, ..w };
            let mut miss = vec![0.0f32; rows];
            matvec_aq4(&mut miss, &wrong, bpr, &x, cols);
            let worst = got
                .iter()
                .zip(&miss)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst > 1e-2,
                "{form:?}: the form is not visible in the output ({worst})"
            );

            let mut sliced = vec![0.0f32; rows - 3];
            matvec_aq4(&mut sliced, &w.slice_rows(3, bpr), bpr, &x, cols);
            assert_eq!(sliced, got[3..], "{form:?}: slice_rows disagrees");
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_and_vnni_block_dots_match_scalar_on_unaligned_inputs() {
        let features = super::cpu::features();
        if !features.avx2 {
            return;
        }
        let blocks = 7;
        let mut q_storage = pattern_q(blocks * BLOCK + 1);
        let mut x_storage = pattern_x(blocks * BLOCK + 1);
        q_storage[1] = i8::MIN;
        q_storage[2] = i8::MAX;
        x_storage[1] = i16::MIN;
        x_storage[2] = i16::MAX;
        let q = &q_storage[1..];
        let x = &x_storage[1..];
        let want = (0..blocks)
            .map(|b| {
                (0..BLOCK)
                    .map(|i| i32::from(q[b * BLOCK + i]) * i32::from(x[b * BLOCK + i]))
                    .sum::<i32>()
            })
            .collect::<Vec<_>>();

        let mut avx2_got = vec![0i32; blocks];
        // SAFETY: AVX2 was detected and both slices cover `blocks * BLOCK` elements.
        unsafe { super::avx2::dot_blocks(q, x, &mut avx2_got) };
        assert_eq!(avx2_got, want, "AVX2");

        if features.avxvnni {
            let mut vnni_got = vec![0i32; blocks];
            // SAFETY: AVX-VNNI implies AVX2 here, and both slices cover every block.
            unsafe { super::vnni::dot_blocks(q, x, &mut vnni_got) };
            assert_eq!(vnni_got, want, "AVX-VNNI");
        }
    }

    /// Runs only on hardware with AVX-512 VNNI; the development machine has
    /// none, so this is the check that will verify the top tier on Zen 4/5 or
    /// Sapphire Rapids. Integer blocks are exact, so it must match the scalar
    /// reference bit for bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_path_matches_scalar_when_present() {
        let f = super::cpu::features();
        if !f.zmm_vnni() {
            return;
        }
        for blocks in (0..=19usize).chain([MAX_BLOCKS_PER_ROW + 3]) {
            let q = pattern_q(blocks * BLOCK);
            let x = pattern_x(blocks * BLOCK);
            let mut got = vec![0i32; blocks];
            unsafe { super::avx512::dot_blocks(&q, &x, &mut got) };
            for b in 0..blocks {
                let mut want = 0i32;
                for i in 0..BLOCK {
                    want += i32::from(q[b * BLOCK + i]) * i32::from(x[b * BLOCK + i]);
                }
                assert_eq!(got[b], want, "blocks={blocks} block {b}");
            }
        }
    }

    /// The 512-bit raw `q8` rows reduce the same integer dots and fold them in
    /// the same lane order, so every output equals the 256-bit kernels' bits.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_raw_q8_rows_match_avx2_and_vnni_bit_for_bit() {
        let f = super::cpu::features();
        if !f.zmm_vnni() || !f.avxvnni {
            return;
        }
        for rows in [1usize, 2, 3, 6] {
            for bpr in [1usize, 3, 7, 8, 9, 15, 16, 17, 23, 33] {
                let cols = bpr * BLOCK;
                let q = pattern_q(rows * cols);
                let scales: Vec<u16> = (0..rows * bpr)
                    .map(|i| mcf::float32_to_fp16(((i % 19) as f32 - 9.0) * 0.0625))
                    .collect();
                let x_q16 = pattern_x(cols);
                let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-5).collect();
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let w = Q8Weights {
                    q: &q,
                    scales: &scales,
                };
                let (mut a, mut v, mut z) =
                    (vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows]);
                unsafe {
                    super::avx2::matvec_raw_q8_rows(&mut a, &w, bpr, &x);
                    super::vnni::matvec_raw_q8_rows(&mut v, &w, bpr, &x);
                    super::avx512::matvec_raw_q8_rows(&mut z, &w, bpr, &x);
                }
                for r in 0..rows {
                    assert_eq!(
                        z[r].to_bits(),
                        a[r].to_bits(),
                        "avx2 rows={rows} bpr={bpr} r={r}"
                    );
                    assert_eq!(
                        z[r].to_bits(),
                        v[r].to_bits(),
                        "vnni rows={rows} bpr={bpr} r={r}"
                    );
                }
            }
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

    #[test]
    fn matvec_k6_matches_cached_and_decodes_exact_bits() {
        let rows = 3;
        let bpr = MAX_BLOCKS_PER_ROW + 5;
        let cols = bpr * BLOCK;
        let sbpr = bpr.div_ceil(8);
        let mut data = vec![0u8; rows * bpr * K6_BLOCK_BYTES];
        let mut sub_scales = vec![0u8; rows * bpr];
        let mut super_scales = vec![0u16; rows * sbpr];
        let mut want_q = vec![0i8; rows * cols];
        let mut want_s = vec![0.0f32; rows * bpr];

        for r in 0..rows {
            for sb in 0..sbpr {
                super_scales[r * sbpr + sb] = if (r + sb) % 7 == 0 {
                    0
                } else {
                    mcf::float32_to_fp16(0.25 + ((r * 3 + sb) % 5) as f32 * 0.125)
                };
            }
            for b in 0..bpr {
                let u6 = if (r + b) % 11 == 0 {
                    0
                } else {
                    ((b * 13 + r * 7) % 63 + 1) as u8
                };
                sub_scales[r * bpr + b] = u6;
                let sup = super::fp16_to_f32(super_scales[r * sbpr + (b >> 3)]);
                let blk_dst = &mut want_q[(r * bpr + b) * BLOCK..(r * bpr + b + 1) * BLOCK];
                let src =
                    &mut data[(r * bpr + b) * K6_BLOCK_BYTES..(r * bpr + b + 1) * K6_BLOCK_BYTES];
                for (i, dst) in blk_dst.iter_mut().enumerate().take(BLOCK) {
                    let val = (((b * 5 + i * 11 + r * 3) % 64) as i32) - 32;
                    let raw6 = (val as u8) & 0x3F;
                    let bit = i * 6;
                    src[bit >> 3] |= raw6 << (bit & 7);
                    if (bit & 7) > 2 {
                        src[(bit >> 3) + 1] |= raw6 >> (8 - (bit & 7));
                    }
                    if sup != 0.0 && u6 != 0 {
                        *dst = val as i8;
                    }
                }
                want_s[r * bpr + b] = if sup == 0.0 || u6 == 0 {
                    0.0
                } else {
                    sup * (f32::from(u6) / 32.0)
                };
            }
        }

        let w = K6Weights {
            data: &data,
            super_scales: &super_scales,
            sub_scales: &sub_scales,
            super_blocks_per_row: sbpr,
        };
        let mut dec_q = vec![0i8; cols];
        let mut dec_s = vec![0.0f32; bpr];
        for r in 0..rows {
            decode_k6_row(&mut dec_q, &mut dec_s, &w, r, bpr);
            assert_eq!(dec_q, &want_q[r * cols..(r + 1) * cols], "decode q row {r}");
            assert_eq!(dec_s, &want_s[r * bpr..(r + 1) * bpr], "decode s row {r}");
        }

        let x_q16 = pattern_x(cols);
        let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-5).collect();
        let x = QuantVec {
            q16: &x_q16,
            scales: &x_scales,
        };
        let mut cached = vec![0.0f32; rows];
        let mut raw = vec![0.0f32; rows];
        matvec_cached(&mut cached, &want_q, WScales::F32(&want_s), bpr, &x, cols);
        matvec_k6(&mut raw, &w, bpr, &x, cols);
        for r in 0..rows {
            assert_eq!(raw[r].to_bits(), cached[r].to_bits(), "row {r}");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_nq4_within_bound(
        label: &str,
        got: &[f32],
        cached: &[f32],
        q: &[i8],
        w_scales: &[f32],
        x_q16: &[i16],
        x_scales: &[f32],
        bpr: usize,
    ) {
        let cols = bpr * BLOCK;
        for r in 0..got.len() {
            let (mut exact, mut mass) = (0.0f64, 0.0f64);
            for b in 0..bpr {
                let dot: i64 = (0..BLOCK)
                    .map(|i| {
                        i64::from(q[r * cols + b * BLOCK + i]) * i64::from(x_q16[b * BLOCK + i])
                    })
                    .sum();
                let term = dot as f64 * f64::from(w_scales[r * bpr + b]) * f64::from(x_scales[b]);
                exact += term;
                mass += term.abs();
            }
            let eps = mass.max(1e-30) * f64::from(f32::EPSILON);
            let ratio = (f64::from(got[r]) - exact).abs() / eps;
            assert!(
                ratio < 4.0,
                "{label} row {r}: {} vs {exact}, {ratio} eps of the term mass",
                got[r]
            );
            let apart = (f64::from(got[r]) - f64::from(cached[r])).abs();
            assert!(
                apart <= 16.0 * eps,
                "{label} row {r} against the cached fold: {apart} > {}",
                16.0 * eps
            );
        }
    }

    /// Block counts that leave a lone block, a lone pair, a full eight-block
    /// group or a second `MAX_BLOCKS_PER_ROW` chunk, with activations at the
    /// i16 extremes where a bias or split error would show.
    #[test]
    fn matvec_nq4_matches_the_cache_for_ragged_block_counts() {
        use crate::gemm::layout::quant_layout;
        use crate::gemm::quant::{QuantMat, build_quant_cache};
        let rows = 5usize;
        for bpr in [1usize, 2, 3, 7, 8, 9, 13, 17, MAX_BLOCKS_PER_ROW + 3] {
            let cols = bpr * BLOCK;
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
                .collect();
            let (dtype, raw) = mcf::encode_nq_tensor(&src, rows, cols, 32).expect("encode nq4");
            let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
            let w = Nq4Weights {
                data: &raw[layout.data_off..layout.data_off + rows * bpr * NQ4_BLOCK_BYTES],
                scales: &raw[layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
                groups_per_row: layout.groups_per_row,
                blocks_per_group: layout.group / BLOCK,
            };
            let built = build_quant_cache(&QuantMat {
                rows,
                cols,
                dtype,
                raw: &raw,
                cache: None,
                packed4x8: None,
            })
            .expect("build cache");
            let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-5).collect();
            for extreme in [false, true] {
                let x_q16: Vec<i16> = if extreme {
                    (0..cols)
                        .map(|i| if i % 3 == 0 { i16::MIN } else { i16::MAX })
                        .collect()
                } else {
                    pattern_x(cols)
                };
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let mut cached = vec![0.0f32; rows];
                let mut got = vec![0.0f32; rows];
                let mut direct = vec![0.0f32; rows];
                matvec_cached(
                    &mut cached,
                    &built.q,
                    WScales::F32(&built.scales),
                    bpr,
                    &x,
                    cols,
                );
                matvec_nq4(&mut got, &w, bpr, &x, cols);
                matvec_nq4_prepared(&mut direct, &w, bpr, &x, cols, None);
                assert_nq4_within_bound(
                    &format!("bpr {bpr} extreme {extreme}"),
                    &got,
                    &cached,
                    &built.q,
                    &built.scales,
                    &x_q16,
                    &x_scales,
                    bpr,
                );
                assert_nq4_within_bound(
                    &format!("direct bpr {bpr} extreme {extreme}"),
                    &direct,
                    &cached,
                    &built.q,
                    &built.scales,
                    &x_q16,
                    &x_scales,
                    bpr,
                );
            }
        }
    }

    /// `nq4` read from its packed bytes must reproduce the int8 cache it
    /// replaces: every level and scale against an independent reading of the
    /// payload (the cache shares [`decode_nq4_codes`], so comparing the two
    /// alone would miss a decoder bug), then the matvec within the f32
    /// accumulation bound across group sizes 32, 64, 128 and 256.
    #[test]
    fn matvec_nq4_matches_cached_matvec() {
        use crate::gemm::layout::quant_layout;
        use crate::gemm::quant::{QuantMat, build_quant_cache};
        let (rows, cols) = (37usize, 512usize);
        let bpr = cols / BLOCK;
        for group in [32u32, 64, 128] {
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
                .collect();
            let (dtype, raw) = mcf::encode_nq_tensor(&src, rows, cols, group).expect("encode nq4");
            let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
            let w = Nq4Weights {
                data: &raw[layout.data_off..layout.data_off + rows * bpr * NQ4_BLOCK_BYTES],
                scales: &raw[layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
                groups_per_row: layout.groups_per_row,
                blocks_per_group: layout.group / BLOCK,
            };
            let built = build_quant_cache(&QuantMat {
                rows,
                cols,
                dtype,
                raw: &raw,
                cache: None,
                packed4x8: None,
            })
            .expect("build cache");

            let mut q = vec![0i8; cols];
            let mut s = vec![0.0f32; bpr];
            for r in 0..rows {
                decode_nq4_row(&mut q, &mut s, &w, r, bpr);
                for c in 0..cols {
                    let byte = w.data[(r * cols + c) / 2];
                    let index = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    assert_eq!(
                        q[c],
                        mcf::NQ4_LEVELS[usize::from(index)],
                        "level r={r} c={c}"
                    );
                }
                for (b, &got) in s.iter().enumerate() {
                    let at = (r * layout.groups_per_row + b * BLOCK / layout.group) * 2;
                    let want =
                        mcf::bf16_to_f32(u16::from_le_bytes([w.scales[at], w.scales[at + 1]]));
                    assert_eq!(got.to_bits(), want.to_bits(), "scale r={r} b={b}");
                }
                assert_eq!(q, &built.q[r * cols..(r + 1) * cols], "cache q row {r}");
                assert_eq!(s, &built.scales[r * bpr..(r + 1) * bpr], "cache s row {r}");
            }

            let x_q16 = pattern_x(cols);
            let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-5).collect();
            let x = QuantVec {
                q16: &x_q16,
                scales: &x_scales,
            };
            let mut cached = vec![0.0f32; rows];
            let mut got = vec![0.0f32; rows];
            let mut direct = vec![0.0f32; rows];
            matvec_cached(
                &mut cached,
                &built.q,
                WScales::F32(&built.scales),
                bpr,
                &x,
                cols,
            );
            matvec_nq4(&mut got, &w, bpr, &x, cols);
            matvec_nq4_prepared(&mut direct, &w, bpr, &x, cols, None);
            assert_nq4_within_bound(
                &format!("group {group}"),
                &got,
                &cached,
                &built.q,
                &built.scales,
                &x_q16,
                &x_scales,
                bpr,
            );
            assert_nq4_within_bound(
                &format!("direct group {group}"),
                &direct,
                &cached,
                &built.q,
                &built.scales,
                &x_q16,
                &x_scales,
                bpr,
            );
        }
    }

    /// Every byte value, those above 242 that a writer never produces
    /// included, must decode as `decode_tq_super` does, at every digit
    /// position and block phase, and the dot must agree with it.
    #[test]
    fn tq_decode_matches_the_scalar_reference_for_every_byte() {
        let supers = 5usize;
        let blocks = supers * 8;
        for shift in 0..4usize {
            let data: Vec<u8> = (0..supers * mcf::TQ_SUPER_BYTES)
                .map(|i| (i * 7 + shift * 61) as u8)
                .collect();
            let mut want = vec![0i8; blocks * BLOCK];
            for (out, src) in want
                .as_chunks_mut::<{ mcf::TQ_SUPER_SIZE }>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<{ mcf::TQ_SUPER_BYTES }>().0)
            {
                mcf::decode_tq_super(out, src);
            }
            let mut got = vec![0i8; blocks * BLOCK];
            decode_tq_codes(&mut got, &data, blocks);
            assert_eq!(got, want, "codes shift {shift}");

            let x = pattern_x(blocks * BLOCK);
            let mut dots = vec![0i32; blocks];
            dot_tq_blocks(&data, &x, &mut dots);
            for (b, &d) in dots.iter().enumerate() {
                let sum: i32 = (0..BLOCK)
                    .map(|i| i32::from(want[b * BLOCK + i]) * i32::from(x[b * BLOCK + i]))
                    .sum();
                assert_eq!(d, sum, "dot shift {shift} block {b}");
            }
        }
    }

    /// `tq` read from its packed bytes must reproduce the int8 cache: every
    /// code and scale against an independent reading of the payload (the
    /// cache decodes through `mcf`, the matvec through its own unpacker, so
    /// each is checked against the byte layout itself), then the matvec bit
    /// for bit. 576 columns end in a partial super-block; the wide shape
    /// takes a full chunk of blocks and then an odd remainder. Groups of 128
    /// and 256 make one scale span several blocks.
    #[test]
    fn matvec_tq_matches_cached_matvec() {
        use crate::gemm::layout::quant_layout;
        use crate::gemm::quant::{QuantMat, build_quant_cache};
        for (rows, cols) in [(37usize, 576usize), (5, (MAX_BLOCKS_PER_ROW + 5) * BLOCK)] {
            let bpr = cols / BLOCK;
            let supers = cols.div_ceil(mcf::TQ_SUPER_SIZE);
            for group in [64u32, 128, 256] {
                let src: Vec<f32> = (0..rows * cols)
                    .map(|i| {
                        ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0
                    })
                    .collect();
                let (dtype, raw) =
                    mcf::encode_tq_tensor(&src, rows, cols, group).expect("encode tq");
                let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
                let w = TqWeights {
                    data: &raw
                        [layout.data_off..layout.data_off + rows * supers * mcf::TQ_SUPER_BYTES],
                    scales: &raw
                        [layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
                    groups_per_row: layout.groups_per_row,
                    blocks_per_group: layout.group / BLOCK,
                    supers_per_row: supers,
                };
                let built = build_quant_cache(&QuantMat {
                    rows,
                    cols,
                    dtype,
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                })
                .expect("build cache");

                let mut q = vec![0i8; cols];
                let mut s = vec![0.0f32; bpr];
                for r in 0..rows {
                    decode_tq_row(&mut q, &mut s, &w, r, bpr);
                    for (c, &level) in q.iter().enumerate() {
                        let (sup, e) = (c / 256, c % 256);
                        let byte = w.data[(r * supers + sup) * mcf::TQ_SUPER_BYTES + e / 5];
                        let digit = (u32::from(byte) / 3u32.pow((e % 5) as u32)) % 3;
                        assert_eq!(i32::from(level), digit as i32 - 1, "code r={r} c={c}");
                    }
                    for (b, &got) in s.iter().enumerate() {
                        let at = (r * layout.groups_per_row + b * BLOCK / layout.group) * 2;
                        let want =
                            mcf::bf16_to_f32(u16::from_le_bytes([w.scales[at], w.scales[at + 1]]));
                        assert_eq!(got.to_bits(), want.to_bits(), "scale r={r} b={b}");
                    }
                    assert_eq!(q, &built.q[r * cols..(r + 1) * cols], "cache q row {r}");
                    assert_eq!(s, &built.scales[r * bpr..(r + 1) * bpr], "cache s row {r}");
                }

                let x_q16 = pattern_x(cols);
                let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-5).collect();
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let mut cached = vec![0.0f32; rows];
                let mut got = vec![0.0f32; rows];
                matvec_cached(
                    &mut cached,
                    &built.q,
                    WScales::F32(&built.scales),
                    bpr,
                    &x,
                    cols,
                );
                matvec_tq(&mut got, &w, bpr, &x, cols);
                // The vector kernel sums in a different order from the cached
                // fold, so the contract is a bound on the error against the
                // exact value: the sum of f32 terms drifts by at most a few
                // epsilons of the sum of their magnitudes.
                let mut worst = 0.0f64;
                for r in 0..rows {
                    let (mut exact, mut mass) = (0.0f64, 0.0f64);
                    for b in 0..bpr {
                        let dot: i64 = (0..BLOCK)
                            .map(|i| {
                                i64::from(built.q[r * cols + b * BLOCK + i])
                                    * i64::from(x_q16[b * BLOCK + i])
                            })
                            .sum();
                        let term = dot as f64
                            * f64::from(built.scales[r * bpr + b])
                            * f64::from(x_scales[b]);
                        exact += term;
                        mass += term.abs();
                    }
                    let eps = mass * f64::from(f32::EPSILON);
                    let ratio = (f64::from(got[r]) - exact).abs() / eps;
                    worst = worst.max(ratio);
                    assert!(
                        ratio < 4.0,
                        "{rows}x{cols} group {group} row {r}: {} vs {exact}, {ratio} eps of the term mass",
                        got[r]
                    );
                    // The cached fold has the same bound, so the two agree to
                    // twice it.
                    let apart = (f64::from(got[r]) - f64::from(cached[r])).abs();
                    assert!(apart <= 16.0 * eps, "row {r} against the cached fold");
                }
                eprintln!("{rows}x{cols} group {group}: worst error {worst:.2} eps of term mass");
            }
        }
    }

    #[test]
    fn fill_nq4_planes_matches_allocating_planes_on_dirty_scratch() {
        for bpr in [1usize, 2, 3, 7, 8] {
            let cols = bpr * BLOCK;
            let x_scales = vec![0.01f32; bpr];
            let i8_vals: Vec<i16> = (0..cols)
                .map(|i| ((i as i32 * 13 % 256) - 128) as i16)
                .collect();
            for x_q16 in [pattern_x(cols), i8_vals] {
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let owned = nq4_planes(&x, bpr);
                let need = nq4_planes_bytes(bpr);
                // Seed with non-zero bytes to prove odd block counts still zero
                // the trailing half of the last pair.
                let mut scratch = vec![0xAAu8; need];
                let borrowed = fill_nq4_planes(&mut scratch, &x, bpr);
                match (owned, borrowed) {
                    (Some(a), Some(b)) => {
                        assert_eq!(a.is_i8, b.is_i8, "mode mismatch bpr={bpr}");
                        assert_eq!(a.blocks, b.blocks, "blocks mismatch bpr={bpr}");
                        #[cfg(target_arch = "x86_64")]
                        if a.is_i8 {
                            let active = bpr.div_ceil(2) * (NQ4_I8_PAIR_BYTES + 8);
                            assert_eq!(&a.data[..active], &b.data[..active], "i8 bpr={bpr}");
                            assert_eq!(a.data[need - 1], b.data[need - 1], "tag bpr={bpr}");
                        } else {
                            assert_eq!(a.data.as_slice(), b.data, "i16 bpr={bpr}");
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        assert_eq!(a.data.as_slice(), b.data, "bpr={bpr}");
                    }
                    (None, None) => assert_eq!(need, 0),
                    other => panic!("plane presence mismatch for bpr={bpr}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn matvec_nq4_i8_planes_match_i16_and_cached() {
        use crate::gemm::layout::quant_layout;
        use crate::gemm::quant::{QuantMat, build_quant_cache};
        let rows = 5usize;
        for group in [32usize, 64, 128] {
            for bpr in [1usize, 2, 3, 7, 8, 9, 17, MAX_BLOCKS_PER_ROW + 3] {
                if !bpr.is_multiple_of(group / BLOCK) {
                    continue;
                }
                let cols = bpr * BLOCK;
                let src: Vec<f32> = (0..rows * cols)
                    .map(|i| {
                        ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0
                    })
                    .collect();
                let (dtype, raw) =
                    mcf::encode_nq_tensor(&src, rows, cols, group as u32).expect("encode nq4");
                let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
                let w = Nq4Weights {
                    data: &raw[layout.data_off..layout.data_off + rows * bpr * NQ4_BLOCK_BYTES],
                    scales: &raw
                        [layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
                    groups_per_row: layout.groups_per_row,
                    blocks_per_group: layout.group / BLOCK,
                };
                let built = build_quant_cache(&QuantMat {
                    rows,
                    cols,
                    dtype,
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                })
                .expect("build cache");
                let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-5).collect();
                // Exact i8 boundaries (-128 and +127) exercise the 1-vpdpbusd/block
                // path; adding a single out-of-range element (+128 or -129) must
                // fall back to 16-bit two-plane mode.
                let x_i8: Vec<i16> = (0..cols)
                    .map(|i| match i % 5 {
                        0 => -128,
                        1 => 127,
                        2 => -127,
                        3 => 0,
                        _ => ((i as i32 * 17 % 255) - 127) as i16,
                    })
                    .collect();
                let x = QuantVec {
                    q16: &x_i8,
                    scales: &x_scales,
                };
                let planes = nq4_planes(&x, bpr);
                #[cfg(target_arch = "x86_64")]
                if cpu::features().avxvnni {
                    assert!(
                        planes.as_ref().expect("planes").is_i8,
                        "group={group} bpr={bpr} should select i8 planes"
                    );
                }
                let mut got = vec![0.0f32; rows];
                let mut unplaned = vec![0.0f32; rows];
                let mut cached = vec![0.0f32; rows];
                matvec_nq4_prepared(
                    &mut got,
                    &w,
                    bpr,
                    &x,
                    cols,
                    planes.as_ref().map(Nq4Planes::as_ref_planes),
                );
                matvec_nq4_prepared(&mut unplaned, &w, bpr, &x, cols, None);
                matvec_cached(
                    &mut cached,
                    &built.q,
                    WScales::F32(&built.scales),
                    bpr,
                    &x,
                    cols,
                );
                assert_nq4_within_bound(
                    &format!("i8 group={group} bpr={bpr}"),
                    &got,
                    &cached,
                    &built.q,
                    &built.scales,
                    &x_i8,
                    &x_scales,
                    bpr,
                );
                for r in 0..rows {
                    assert_eq!(
                        got[r].to_bits(),
                        unplaned[r].to_bits(),
                        "i8 planes vs avx2/scalar row {r} group={group} bpr={bpr}"
                    );
                }

                // Force 16-bit fallback with one out-of-range element at the end.
                let mut x_oob = x_i8;
                *x_oob.last_mut().unwrap() = 128;
                let x_fallback = QuantVec {
                    q16: &x_oob,
                    scales: &x_scales,
                };
                let fb_planes = nq4_planes(&x_fallback, bpr);
                #[cfg(target_arch = "x86_64")]
                if cpu::features().avxvnni {
                    assert!(
                        !fb_planes.as_ref().expect("planes").is_i8,
                        "value 128 must select i16 planes"
                    );
                }
                let mut got_fb = vec![0.0f32; rows];
                let mut cached_fb = vec![0.0f32; rows];
                matvec_nq4_prepared(
                    &mut got_fb,
                    &w,
                    bpr,
                    &x_fallback,
                    cols,
                    fb_planes.as_ref().map(Nq4Planes::as_ref_planes),
                );
                matvec_cached(
                    &mut cached_fb,
                    &built.q,
                    WScales::F32(&built.scales),
                    bpr,
                    &x_fallback,
                    cols,
                );
                assert_nq4_within_bound(
                    &format!("i16-fallback group={group} bpr={bpr}"),
                    &got_fb,
                    &cached_fb,
                    &built.q,
                    &built.scales,
                    &x_oob,
                    &x_scales,
                    bpr,
                );
            }
        }
    }

    #[test]
    fn matvec_raw_q8_matches_cached_for_ragged_shapes() {
        for rows in [1usize, 2, 5] {
            for bpr in [1usize, 2, 3, 7, 8, 9, 17, MAX_BLOCKS_PER_ROW + 3] {
                let cols = bpr * BLOCK;
                let q = pattern_q(rows * cols);
                let f16_scales: Vec<u16> = (0..rows * bpr)
                    .map(|i| mcf::float32_to_fp16(((i % 19) as f32 - 9.0) * 0.0625))
                    .collect();
                let widened: Vec<f32> = f16_scales.iter().map(|&b| fp16_to_f32(b)).collect();
                let x_q16 = pattern_x(cols);
                let x_scales: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-5).collect();
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let w = Q8Weights {
                    q: &q,
                    scales: &f16_scales,
                };
                let mut got = vec![0.0f32; rows];
                let mut cached = vec![0.0f32; rows];
                matvec_raw_q8(&mut got, &w, bpr, &x, cols);
                matvec_cached(&mut cached, &q, WScales::F32(&widened), bpr, &x, cols);
                assert_nq4_within_bound(
                    &format!("raw_q8 rows={rows} bpr={bpr}"),
                    &got,
                    &cached,
                    &q,
                    &widened,
                    &x_q16,
                    &x_scales,
                    bpr,
                );
            }
        }
    }

    #[test]
    fn rht64_and_matvec_tc_match_spatial_reference() {
        use crate::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
        let (rows, cols) = (17, 256);
        let bpr = cols / BLOCK;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.29 - 1.3).sin() * 2.1)
            .collect();
        let x_wrong: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.73 + 0.5).cos() * 2.1)
            .collect();

        let mut x_rht = vec![0.0f32; cols];
        rht64_forward_into(&mut x_rht, &x, cols);
        let mut x_rht_ref = x.clone();
        mcf::rht64_forward_slice_in_place(&mut x_rht_ref);
        let rht_diff = x_rht
            .iter()
            .zip(&x_rht_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(rht_diff < 1e-5, "AVX2 rht64 mismatch: {rht_diff}");

        let mut x_q16 = vec![0i16; cols];
        let mut x_scales = vec![0.0f32; bpr];
        quantize_activation_blocks(
            &x_rht,
            bpr,
            &mut x_scales,
            QuantOutputs {
                q16: Some(&mut x_q16),
                ..Default::default()
            },
        );
        let qx = QuantVec {
            q16: &x_q16,
            scales: &x_scales,
        };

        let src: Vec<f32> = (0..rows * cols)
            .map(|k| ((k as f32) * 0.17 - 0.9).sin() * 1.4)
            .collect();
        let shape = [rows as u64, cols as u64];
        for (bits, group) in [(2u32, 64u32), (2, 128), (3, 64), (3, 128)] {
            let (dtype, payload) = mcf::encode_tc_tensor(&src, rows, cols, bits, group).unwrap();
            let layout = mcf::tc_payload_layout_for(&shape, dtype).unwrap();
            let data_off = layout.data_off as usize;
            let scale_len = layout.scale_bytes as usize;
            let w = TcWeights {
                data: &payload[data_off..],
                scales: &payload[..scale_len],
                bits,
                blocks64_per_row: layout.blocks64_per_row as usize,
                groups_per_row: layout.groups_per_row as usize,
                blocks_per_group: (group as usize) / BLOCK,
            };
            let mut got = vec![0.0f32; rows];
            matvec_tc(&mut got, &w, bpr, &qx, cols);

            // Spatial reference: decode_tc_row -> exact f32 dot with x (and wrong x).
            let mut want = vec![0.0f32; rows];
            let mut wrong = vec![0.0f32; rows];
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..rows {
                mcf::decode_tc_row(&payload, &layout, r, cols, &mut row_f32).unwrap();
                want[r] = row_f32.iter().zip(&x).map(|(a, b)| a * b).sum();
                wrong[r] = row_f32.iter().zip(&x_wrong).map(|(a, b)| a * b).sum();
            }
            let norm = want.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let rel = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt()
                / norm;
            let wrong_rel = got
                .iter()
                .zip(&wrong)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt()
                / norm;
            println!("tc{bits}-{group}: rel={rel:.4e}, wrong_x_rel={wrong_rel:.4e}");
            assert!(rel < 2e-2, "tc{bits}-{group} rel={rel:.4e} too large");
            assert!(
                wrong_rel > 0.5,
                "tc{bits}-{group} wrong_x discrimination too weak: {wrong_rel:.4e}"
            );
        }
    }

    /// Guards against Rust's 128/256-bit VNNI intrinsics lowering to AVX-512
    /// EVEX (`0x62`), which raises SIGILL on Alder Lake and other AVX-VNNI-only
    /// CPUs: checks both source files and (on Linux x86_64 with `objdump`)
    /// every compiled non-ZMM `vpdpbusd`/`vpdpwssd` instruction in this test
    /// binary for the 3-byte VEX prefix (`0xc4`).
    #[test]
    fn vnni_256_instructions_use_vex_encoding() {
        let forbidden = [
            concat!("_mm_dpbusd", "_epi32"),
            concat!("_mm256_dpbusd", "_epi32"),
            concat!("_mm_dpwssd", "_epi32"),
            concat!("_mm256_dpwssd", "_epi32"),
        ];
        let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stack = vec![src_root];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read kernels/src") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                    let text = std::fs::read_to_string(&path).expect("read rs file");
                    for (line_no, line) in text.lines().enumerate() {
                        let code = line.split("//").next().unwrap_or("");
                        for pat in forbidden {
                            assert!(
                                !code.contains(pat),
                                "{}:{} uses EVEX-lowering intrinsic `{pat}`; use the `{{vex}}` asm wrapper instead",
                                path.display(),
                                line_no + 1,
                            );
                        }
                    }
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            let exe = std::env::current_exe().expect("current_exe");
            let Ok(raw) = std::process::Command::new("objdump")
                .arg("-d")
                .arg(&exe)
                .output()
            else {
                return;
            };
            if !raw.status.success() {
                return;
            }
            let text = String::from_utf8_lossy(&raw.stdout);
            let mut vex_busd = 0usize;
            let mut vex_wssd = 0usize;
            for line in text.lines() {
                let is_busd = line.contains("vpdpbusd");
                let is_wssd = line.contains("vpdpwssd");
                if !is_busd && !is_wssd {
                    continue;
                }
                if line.contains("%zmm") {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                assert!(cols.len() >= 3, "unexpected objdump line: {line}");
                let first_byte = cols[1].split_whitespace().next().unwrap_or("");
                assert_eq!(
                    first_byte, "c4",
                    "non-ZMM VNNI instruction does not use VEX (0xc4) encoding: {line}"
                );
                if is_busd {
                    vex_busd += 1;
                }
                if is_wssd {
                    vex_wssd += 1;
                }
            }
            assert!(
                vex_busd > 0 && vex_wssd > 0,
                "expected VEX vpdpbusd ({vex_busd}) and vpdpwssd ({vex_wssd}) in binary"
            );
        }
    }

    /// Regression test for odd and ragged `tc2`/`tc3` block counts across
    /// AVX2, AVX-VNNI, `matvec_tc`, and `decode_tc_row_q8`.
    #[test]
    fn matvec_tc_handles_odd_and_ragged_blocks() {
        for bits in [2u32, 3] {
            for group in [64u32, 128] {
                let dtype = mcf::tc_dtype(bits, group).expect("tc dtype");
                let bpg = (group as usize) / BLOCK;
                for rows in [1usize, 2, 3, 5] {
                    for cols in [32usize, 70, 96, 160, 224, 288, 352] {
                        let bpr = cols.div_ceil(BLOCK);
                        let src: Vec<f32> = (0..rows * cols)
                            .map(|i| {
                                ((i as f32) * 0.137).sin() * 1.3 + ((i % 7) as f32 - 3.0) * 0.09
                            })
                            .collect();
                        let (enc_dtype, payload) =
                            mcf::encode_tc_tensor(&src, rows, cols, bits, group).expect("enc");
                        assert_eq!(enc_dtype, dtype);
                        let layout = mcf::tc_payload_layout_for(&[rows as u64, cols as u64], dtype)
                            .expect("layout");
                        let b64_pr = layout.blocks64_per_row as usize;
                        let gpr = layout.groups_per_row as usize;
                        let scale_bytes = rows * gpr * 2;
                        let data_off = layout.data_off as usize;
                        let data_bytes = rows * b64_pr * mcf::tc_block_bytes(bits);
                        let w = TcWeights {
                            data: &payload[data_off..data_off + data_bytes],
                            scales: &payload[..scale_bytes],
                            bits,
                            blocks64_per_row: b64_pr,
                            groups_per_row: gpr,
                            blocks_per_group: bpg,
                        };

                        let x_q16: Vec<i16> = (0..bpr * BLOCK)
                            .map(|i| ((i as i32 * 29 % 255) - 127) as i16)
                            .collect();
                        let x_scales: Vec<f32> =
                            (0..bpr).map(|b| 0.002 + b as f32 * 3e-4).collect();
                        let x = QuantVec {
                            q16: &x_q16,
                            scales: &x_scales,
                        };

                        // Reference decode via mcf::decode_tc_block_codes.
                        let bbytes = mcf::tc_block_bytes(bits);
                        let mut ref_q = vec![0i8; bpr * BLOCK];
                        let mut ref_s = vec![0.0f32; bpr];
                        let mut want = vec![0.0f64; rows];
                        let mut codes = [0i8; mcf::TC_BLOCK_SIZE];
                        for (r, slot) in want.iter_mut().enumerate() {
                            decode_tc_row_q8(&mut ref_q, &mut ref_s, &w, r, bpr);
                            let row_bytes = w.row_data(r);
                            let mut sum = 0.0f64;
                            for b64 in 0..bpr.div_ceil(2) {
                                mcf::decode_tc_block_codes(
                                    &mut codes,
                                    &row_bytes[b64 * bbytes..(b64 + 1) * bbytes],
                                    bits,
                                );
                                for half in 0..2 {
                                    let b = b64 * 2 + half;
                                    if b >= bpr {
                                        break;
                                    }
                                    assert_eq!(
                                        &ref_q[b * BLOCK..(b + 1) * BLOCK],
                                        &codes[half * BLOCK..(half + 1) * BLOCK],
                                        "decode_tc_row_q8 mismatch tc{bits}-{group} cols={cols} r={r} b={b}"
                                    );
                                    let dot: i64 = codes[half * BLOCK..(half + 1) * BLOCK]
                                        .iter()
                                        .zip(&x_q16[b * BLOCK..(b + 1) * BLOCK])
                                        .map(|(&q, &xv)| i64::from(q) * i64::from(xv))
                                        .sum();
                                    sum += dot as f64
                                        * (f64::from(w.block_scale(r, b)) * f64::from(x_scales[b]));
                                }
                            }
                            *slot = sum;
                        }

                        let mut got = vec![0.0f32; rows];
                        matvec_tc(&mut got, &w, bpr, &x, cols);
                        for (r, (&g, &w_val)) in got.iter().zip(&want).enumerate() {
                            let err = (f64::from(g) - w_val).abs();
                            assert!(
                                err <= 1e-4 * w_val.abs().max(1.0),
                                "matvec_tc tc{bits}-{group} rows={rows} cols={cols} r={r}: {g} vs {w_val}"
                            );
                        }

                        #[cfg(target_arch = "x86_64")]
                        {
                            let f = super::cpu::features();
                            if f.avx2 && f.fma {
                                let mut got_avx2 = vec![0.0f32; rows];
                                unsafe { avx2::matvec_tc_rows(&mut got_avx2, &w, bpr, &x) };
                                for (r, (&g, &w_val)) in got_avx2.iter().zip(&want).enumerate() {
                                    let err = (f64::from(g) - w_val).abs();
                                    assert!(
                                        err <= 1e-4 * w_val.abs().max(1.0),
                                        "avx2::matvec_tc_rows tc{bits}-{group} rows={rows} cols={cols} r={r}: {g} vs {w_val}"
                                    );
                                }
                                if f.avxvnni {
                                    let mut got_vnni = vec![0.0f32; rows];
                                    unsafe { vnni::matvec_tc_rows(&mut got_vnni, &w, bpr, &x) };
                                    assert_eq!(
                                        got_vnni.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                        got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                        "vnni vs avx2 bit mismatch tc{bits}-{group} rows={rows} cols={cols}"
                                    );
                                }
                            }
                        }

                        if rows >= 3 {
                            let mut sliced = vec![0.0f32; rows - 1];
                            matvec_tc(&mut sliced, &w.slice_rows(1, bpr), bpr, &x, cols);
                            assert_eq!(
                                sliced.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                got[1..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                "slice_rows bit mismatch tc{bits}-{group} rows={rows} cols={cols}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Exercises the Skylake non-VNNI AVX2 `i8` plane paths for both `nq4` and
    /// `aq4` directly (even on AVX-VNNI hosts) including `x = -128` and `+127`
    /// boundaries, verifying bit-identical output against VNNI and reference.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_non_vnni_i8_planes_match_vnni_and_reference_for_nq4_and_aq4() {
        use crate::gemm::layout::quant_layout;
        let f = super::cpu::features();
        if !(f.avx2 && f.fma && f.f16c) {
            return;
        }
        // 1. nq4 across group sizes, odd/even blocks, and -128/+127 boundaries.
        for group in [32usize, 64, 128] {
            for bpr in [1usize, 2, 3, 7, 8, 9, 17] {
                if !bpr.is_multiple_of(group / BLOCK) {
                    continue;
                }
                let rows = 5usize;
                let cols = bpr * BLOCK;
                let src: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i as f32) * 0.191).cos() * 1.5)
                    .collect();
                let (dtype, raw) =
                    mcf::encode_nq_tensor(&src, rows, cols, group as u32).expect("encode nq4");
                let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
                let w = Nq4Weights {
                    data: &raw[layout.data_off..layout.data_off + rows * bpr * NQ4_BLOCK_BYTES],
                    scales: &raw
                        [layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
                    groups_per_row: layout.groups_per_row,
                    blocks_per_group: layout.group / BLOCK,
                };
                let mut x_q16: Vec<i16> = (0..cols)
                    .map(|i| ((i as i32 * 37 % 256) - 128) as i16)
                    .collect();
                x_q16[0] = -128;
                x_q16[1] = 127;
                let x_scales: Vec<f32> = (0..bpr).map(|i| 0.003 + i as f32 * 1e-4).collect();
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let planes = nq4_planes(&x, bpr).expect("planes");
                assert!(planes.is_i8, "boundary -128..=127 must stay in i8 mode");

                let mut got_avx2 = vec![0.0f32; rows];
                unsafe {
                    avx2::matvec_nq4_i8_planes_rows(
                        &mut got_avx2,
                        &w,
                        bpr,
                        &x_scales,
                        &planes.data,
                    );
                }
                let mut got_i16 = vec![0.0f32; rows];
                unsafe { avx2::matvec_nq4_rows(&mut got_i16, &w, bpr, &x) };
                assert_eq!(
                    got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    got_i16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "avx2 i8 planes vs i16 mismatch group={group} bpr={bpr}"
                );
                if f.avxvnni {
                    let mut got_vnni = vec![0.0f32; rows];
                    unsafe {
                        vnni::matvec_nq4_planes_rows(
                            &mut got_vnni,
                            &w,
                            bpr,
                            &x_scales,
                            &planes.data,
                            true,
                        );
                    }
                    assert_eq!(
                        got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        got_vnni.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "avx2 i8 planes vs vnni mismatch group={group} bpr={bpr}"
                    );
                }
            }
        }

        // 2. aq4 (Offset aq4-256 and Min aq4m-32) with odd/even blocks and boundaries.
        for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
            let dtype = mcf::aq_dtype(form);
            for bpr in [1usize, 3, 7, 8, 10, 17] {
                let rows = 5usize;
                let cols = bpr * BLOCK;
                let src: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i as f32) * 0.173).sin() * 1.7 - 0.2)
                    .collect();
                let payload = mcf::encode_aq_tensor(&src, rows, cols, dtype).expect("enc aq");
                let layout =
                    mcf::aq_payload_layout_for(&[rows as u64, cols as u64], dtype).expect("layout");
                let w = Aq4Weights::from_payload(&payload, &layout).expect("aq weights");
                let mut x_q16: Vec<i16> = (0..cols)
                    .map(|i| ((i as i32 * 41 % 256) - 128) as i16)
                    .collect();
                x_q16[0] = -128;
                x_q16[1] = 127;
                let x_scales: Vec<f32> = (0..bpr).map(|i| 0.002 + i as f32 * 2e-4).collect();
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let planes = nq4_planes(&x, bpr).expect("planes");
                assert!(planes.is_i8);

                let mut got_avx2 = vec![0.0f32; rows];
                unsafe {
                    avx2::matvec_aq4_planes_rows(&mut got_avx2, &w, bpr, &x_scales, &planes.data);
                }
                let mut got_fallback = vec![0.0f32; rows];
                matvec_aq4_prepared(&mut got_fallback, &w, bpr, &x, cols, None);
                for (r, (&a, &fb)) in got_avx2.iter().zip(&got_fallback).enumerate() {
                    let err = (a - fb).abs();
                    assert!(
                        err <= 1e-4 * fb.abs().max(1.0),
                        "aq4 avx2 vs fallback {form:?} bpr={bpr} r={r}: {a} vs {fb}"
                    );
                }
                if f.avxvnni {
                    let mut got_vnni = vec![0.0f32; rows];
                    unsafe {
                        vnni::matvec_aq4_planes_rows(
                            &mut got_vnni,
                            &w,
                            bpr,
                            &x_scales,
                            &planes.data,
                        );
                    }
                    assert_eq!(
                        got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        got_vnni.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "aq4 avx2 vs vnni bit mismatch {form:?} bpr={bpr}"
                    );
                }
            }
        }
    }

    /// The zmm i8-plane kernels fold the same integer dots in the same lane
    /// order as the AVX2 ones, so every output must match bit for bit across
    /// row counts (2-row and 1-row passes) and block counts (8-block passes
    /// plus 1 to 7 tail blocks, odd ones included). A perturbed activation
    /// must change the output, so a kernel that ignored the planes would fail.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_i8_planes_match_avx2_bit_for_bit_for_nq4_and_aq4() {
        use crate::gemm::layout::quant_layout;
        let f = super::cpu::features();
        if !f.zmm_vnni() {
            return;
        }
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for rows in [1usize, 2, 3, 6] {
            for bpr in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 17, 23, 24, 33] {
                let cols = bpr * BLOCK;
                let mut x_q16: Vec<i16> = (0..cols)
                    .map(|i| ((i as i32 * 37 % 256) - 128) as i16)
                    .collect();
                x_q16[0] = -128;
                x_q16[1] = 127;
                let x_scales: Vec<f32> = (0..bpr).map(|i| 0.003 + i as f32 * 1e-4).collect();
                let x = QuantVec {
                    q16: &x_q16,
                    scales: &x_scales,
                };
                let planes = nq4_planes(&x, bpr).expect("planes");
                assert!(planes.is_i8);
                let src: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i as f32) * 0.191).cos() * 1.5)
                    .collect();

                for group in [32usize, 64, 128] {
                    if !bpr.is_multiple_of(group / BLOCK) {
                        continue;
                    }
                    let (dtype, raw) =
                        mcf::encode_nq_tensor(&src, rows, cols, group as u32).expect("nq4");
                    let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
                    let w = Nq4Weights {
                        data: &raw[layout.data_off..layout.data_off + rows * bpr * NQ4_BLOCK_BYTES],
                        scales: &raw
                            [layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
                        groups_per_row: layout.groups_per_row,
                        blocks_per_group: layout.group / BLOCK,
                    };
                    if !matches!(w.blocks_per_group, 1 | 2 | 4 | 8) {
                        continue;
                    }
                    let (mut a, mut z) = (vec![0.0f32; rows], vec![0.0f32; rows]);
                    unsafe {
                        avx2::matvec_nq4_i8_planes_rows(&mut a, &w, bpr, &x_scales, &planes.data);
                        avx512::matvec_nq4_i8_planes_rows(&mut z, &w, bpr, &x_scales, &planes.data);
                    }
                    assert_eq!(
                        bits(&z),
                        bits(&a),
                        "nq4 rows={rows} bpr={bpr} group={group}"
                    );
                    let mut bent = x_q16.clone();
                    bent[cols - 1] = bent[cols - 1].wrapping_neg().clamp(-127, 127);
                    let bent_x = QuantVec {
                        q16: &bent,
                        scales: &x_scales,
                    };
                    let bent_planes = nq4_planes(&bent_x, bpr).expect("planes");
                    let mut zb = vec![0.0f32; rows];
                    unsafe {
                        avx512::matvec_nq4_i8_planes_rows(
                            &mut zb,
                            &w,
                            bpr,
                            &x_scales,
                            &bent_planes.data,
                        );
                    }
                    assert_ne!(bits(&zb), bits(&z), "nq4 kernel ignored the last block");
                }

                for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
                    let dtype = mcf::aq_dtype(form);
                    let payload = mcf::encode_aq_tensor(&src, rows, cols, dtype).expect("aq");
                    let layout = mcf::aq_payload_layout_for(&[rows as u64, cols as u64], dtype)
                        .expect("layout");
                    let w = Aq4Weights::from_payload(&payload, &layout).expect("aq weights");
                    let (mut a, mut z) = (vec![0.0f32; rows], vec![0.0f32; rows]);
                    unsafe {
                        avx2::matvec_aq4_planes_rows(&mut a, &w, bpr, &x_scales, &planes.data);
                        avx512::matvec_aq4_planes_rows(&mut z, &w, bpr, &x_scales, &planes.data);
                    }
                    assert_eq!(bits(&z), bits(&a), "aq4 {form:?} rows={rows} bpr={bpr}");
                }
            }
        }
    }
}
