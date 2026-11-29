//! Shared-memory kernels for the decode-path attention unit.
//!
//! These are the KV dot products and value accumulations that `RunAttnHeads`
//! calls. `mantle-ops` already ports `Dot` (with its AVX-512/AVX2/scalar
//! dispatch) and `fastTanh`'s `FastExp`; the two KV-only variants `DotF16` and
//! `DotQ8` are not ported there, so they live here:
//!
//! * [`dot_f32`] forwards to the `mantle-ops` port of `Dot` (`ops.go:28`).
//! * [`dot_f16`] ports `dotF16SIMD`/`dotScalarF16` (`f16_vec.go:48`,
//!   `ops.go:44`), including the exact mixed vector-and-tail reduction.
//! * [`dot_q8`] has no SIMD form in Go: `DotQ8` (`ops.go:183`) is a single
//!   scalar left-to-right sum, and reassociating it would change the bits.
//!   [`dot_q8_x8`] vectorises across cache positions instead: each lane holds
//!   one position's dot, still summed left to right.
//! * [`accumulate_scaled_f32`] and [`accumulate_scaled_f16`] port the two
//!   `accumulateScaled*` helpers (`f16_vec.go:70`) used by the vector-V path.
//!   [`accumulate_scaled_q8`] is the same shape for Go's scalar q8 value loop
//!   (`attnpool.go:94`).
//!
//! Every kernel also has a `_group` form for `G` query heads that share one
//! KV head (grouped-query attention). It reads and converts each KV row once
//! and runs the `G` heads' accumulators side by side; each head still performs
//! exactly the operations, in exactly the order, of the single-head kernel, so
//! lane `i` of a group result is bit-identical to a single-head call for head
//! `i`. The single-head functions are the `G = 1` case.
//!
//! # f16 conversion
//!
//! Go has no F16C (`archsimd` cannot emit it), so `f16x8ToF32` rebuilds the
//! float from bit fields in about a dozen integer ops. Where the host has F16C
//! the f16 kernels use one `vcvtph2ps` instead. The two conversions agree on
//! every half value except the 1022 signalling NaNs: Go's `fp16ToF32` keeps
//! the quiet bit clear, `vcvtph2ps` sets it (payload and sign unchanged). The
//! kernels never expose a converted value: each one goes straight into a
//! multiply or FMA, and x86 arithmetic quiets a signalling NaN operand the same
//! way, so kernel outputs stay bit-identical to Go. The `snan_f16_hd16` fixture
//! pins that down, and the emulated conversion remains for AVX2 hosts without
//! F16C. Scalar tails keep the Go-exact table.
//!
//! Every unsafe block and every intrinsic lives in this file. `lib.rs` contains
//! no `unsafe`. Dispatch is by `is_x86_feature_detected!`, cached in a
//! `OnceLock`, with a scalar reference for each kernel.

use std::sync::OnceLock;

/// Instruction-set features this unit dispatches on. Go gates on
/// `cpu.HasAVX2` and `cpu.HasFMA`; the AVX-512 tier is not part of this unit
/// (the Go `Dot` AVX-512 path exists but is unreachable on the reference
/// machine, an i5-12500H with no AVX-512).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub avx2: bool,
    pub fma: bool,
    /// Hardware half-to-float conversion (`vcvtph2ps`). Go never uses it; see
    /// the module docs for why the results still match.
    pub f16c: bool,
}

static FEATURES: OnceLock<Features> = OnceLock::new();

/// Detect (once) and return the host's features.
pub fn features() -> Features {
    *FEATURES.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            Features {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Features::default()
        }
    })
}

/// Most query heads one `_group` kernel call serves. Four covers LFM3's
/// 16-over-4 layout in one pass and keeps every AVX2 accumulator in a
/// register; wider groups run as several passes.
pub const MAX_GROUP: usize = 4;

/// 2^-24, one subnormal f16 ulp, as an f32 bit pattern (`0x33800000`).
const F16_SUB_SCALE: u32 = 0x3380_0000;

/// Convert IEEE half bits to f32, bit-for-bit as `core.fp16ToF32`
/// (`internal/backend/core/dtype.go:80`): normals rebias, Inf and NaN keep
/// their mantissa bits, and subnormals become `mantissa * 2^-24`.
pub fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign = u32::from(h >> 15) & 1;
    let exp = u32::from(h >> 10) & 0x1f;
    let mut frac = u32::from(h & 0x3ff);
    let bits = match exp {
        0 => {
            if frac == 0 {
                sign << 31
            } else {
                let mut e: u32 = 127 - 15 + 1;
                while (frac & 0x400) == 0 {
                    frac <<= 1;
                    e -= 1;
                }
                frac &= 0x3ff;
                (sign << 31) | (e << 23) | (frac << 13)
            }
        }
        0x1f => (sign << 31) | 0x7f80_0000 | (frac << 13),
        _ => {
            let e = exp + (127 - 15);
            (sign << 31) | (e << 23) | (frac << 13)
        }
    };
    f32::from_bits(bits)
}

/// Table-backed half conversion, mirroring Go's `fp16Table`.
pub fn f16_to_f32(h: u16) -> f32 {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    let table = TABLE.get_or_init(|| (0..=u16::MAX).map(f16_to_f32_scalar).collect());
    match table.get(h as usize) {
        Some(&v) => v,
        None => f16_to_f32_scalar(h),
    }
}

/// Panic unless every query row has the same length and `kv_len` covers it.
/// Returns that length.
fn check_group<const G: usize>(qs: &[&[f32]; G], kv_len: usize, what: &str) -> usize {
    let n = qs.first().map_or(0, |q| q.len());
    for q in qs {
        assert_eq!(q.len(), n, "{what}: query rows differ in length");
    }
    assert!(kv_len >= n, "{what}: length mismatch");
    n
}

/// Panic unless `out` holds `G` rows of `head_dim` and `v` covers one row.
fn check_out_group<const G: usize>(out: &[f32], head_dim: usize, v_len: usize, what: &str) {
    assert_eq!(out.len(), G * head_dim, "{what}: out is not G rows");
    assert!(v_len >= head_dim, "{what}: v too short");
}

/// Dot product of two f32 rows, the `mantle-ops` port of `Dot` (`ops.go:28`).
///
/// `mantle-ops` owns this dispatch (AVX-512, then AVX2+FMA, then scalar); the
/// port is already checked bit-for-bit against the Go kernel there.
///
/// # Panics
///
/// Panics when `b` is shorter than `a`, matching the Go slice bounds.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    mantle_ops::dot(a, b)
}

/// Scalar reference for [`dot_f32`], from `mantle-ops`.
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    mantle_ops::dot_scalar(a, b)
}

/// [`dot_f32`] of `G` query rows against one key row, loading the row once.
///
/// Lane `i` is bit-identical to `dot_f32(qs[i], k)`. The grouped kernel copies
/// the AVX2 shape of `mantle_ops::dot`, so it only runs where `mantle-ops`
/// would pick that path; on AVX-512 hosts each head goes through
/// `mantle_ops::dot` itself.
///
/// # Panics
///
/// Panics when the query rows differ in length or `k` is shorter than them.
pub fn dot_f32_group<const G: usize>(qs: &[&[f32]; G], k: &[f32]) -> [f32; G] {
    check_group(qs, k.len(), "dot");
    #[cfg(target_arch = "x86_64")]
    {
        let f = mantle_ops::cpu::features();
        if !f.avx512f && f.avx2 && f.fma {
            // SAFETY: avx2 and fma are detected and `k` covers every row.
            return unsafe { avx2::dot_f32_group(qs, k) };
        }
    }
    qs.map(|q| dot_f32(q, k))
}

/// Dot product of an f32 query row and an f16 KV row, port of `DotF16`
/// (`ops.go:37`) and `dotF16SIMD` (`f16_vec.go:48`).
///
/// # Panics
///
/// Panics when `b` is shorter than `a`, matching the Go slice bounds.
pub fn dot_f16(a: &[f32], b: &[u16]) -> f32 {
    assert!(b.len() >= a.len(), "dotF16: length mismatch");
    dot_f16_group(&[a], b)[0]
}

/// Scalar reference for [`dot_f16`], port of `dotScalarF16`.
pub fn dot_f16_scalar(a: &[f32], b: &[u16]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * f16_to_f32(y);
    }
    sum
}

/// [`dot_f16`] of `G` query rows against one f16 key row, converting the row
/// once. Lane `i` is bit-identical to `dot_f16(qs[i], k)`.
///
/// # Panics
///
/// Panics when the query rows differ in length or `k` is shorter than them.
pub fn dot_f16_group<const G: usize>(qs: &[&[f32]; G], k: &[u16]) -> [f32; G] {
    check_group(qs, k.len(), "dotF16");
    #[cfg(target_arch = "x86_64")]
    {
        let f = features();
        if f.avx2 && f.fma && f.f16c {
            // SAFETY: avx2, fma and f16c are detected and `k` covers every row.
            return unsafe { avx2::dot_f16_group_f16c(qs, k) };
        }
        if f.avx2 && f.fma {
            // SAFETY: avx2 and fma are detected and `k` covers every row.
            return unsafe { avx2::dot_f16_group(qs, k) };
        }
    }
    qs.map(|q| dot_f16_scalar(q, k))
}

/// Dot product of an f32 query row and a q8 KV row, port of `DotQ8`
/// (`ops.go:183`). The Go function is scalar and this one keeps that order.
///
/// # Panics
///
/// Panics when `b` is shorter than `a`, matching the Go slice bounds.
pub fn dot_q8(a: &[f32], b: &[i8], scale: f32) -> f32 {
    assert!(b.len() >= a.len(), "dotQ8: length mismatch");
    dot_q8_sum(a, b) * scale
}

/// The loop inside `DotQ8`: one rounded multiply, then one rounded add, from
/// index 0 upward.
fn dot_q8_sum(a: &[f32], b: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * f32::from(y);
    }
    sum
}

/// Unscaled `DotQ8` sums of one query row against eight q8 KV rows.
///
/// Lane `j` is bit-identical to `dot_q8(a, rows[j], 1.0)`: the vector form
/// puts one row in each lane and adds the terms of every row in index order,
/// so eight independent sequential dots run side by side and none is
/// reassociated. The rows may sit anywhere in the cache (a ring wrap is fine).
///
/// # Panics
///
/// Panics when any row is shorter than `a`, matching [`dot_q8`].
pub fn dot_q8_x8(a: &[f32], rows: &[&[i8]; 8]) -> [f32; 8] {
    dot_q8_x8_group(&[a], rows)[0]
}

/// Scalar reference for [`dot_q8_x8`]: eight separate `DotQ8` sums.
pub fn dot_q8_x8_scalar(a: &[f32], rows: &[&[i8]; 8]) -> [f32; 8] {
    rows.map(|row| dot_q8_sum(a, row))
}

/// [`dot_q8_x8`] for `G` query rows: each block of the eight KV rows is
/// converted and transposed once and then folded into every head. Entry
/// `[i][j]` is bit-identical to `dot_q8(qs[i], rows[j], 1.0)`.
///
/// # Panics
///
/// Panics when the query rows differ in length or any KV row is shorter than
/// them.
pub fn dot_q8_x8_group<const G: usize>(qs: &[&[f32]; G], rows: &[&[i8]; 8]) -> [[f32; 8]; G] {
    let n = check_group(qs, usize::MAX, "dotQ8");
    for row in rows {
        assert!(row.len() >= n, "dotQ8: length mismatch");
    }
    #[cfg(target_arch = "x86_64")]
    {
        if features().avx2 {
            // SAFETY: avx2 is detected and every KV row covers the query rows.
            return unsafe { avx2::dot_q8_x8_group(qs, rows) };
        }
    }
    qs.map(|q| dot_q8_x8_scalar(q, rows))
}

/// `out[d] += s * v[d]`, port of `accumulateScaledF32` (`f16_vec.go:83`).
///
/// The result is per-lane identical to the scalar d-outer loop: each `out[d]`
/// still accumulates positions in ascending order with one multiply and one
/// add.
///
/// # Panics
///
/// Panics when `v` is shorter than `out`.
pub fn accumulate_scaled_f32(out: &mut [f32], s: f32, v: &[f32]) {
    assert!(v.len() >= out.len(), "accumulateScaledF32: v too short");
    let head_dim = out.len();
    accumulate_scaled_f32_group(out, head_dim, &[s], v);
}

/// Scalar reference for [`accumulate_scaled_f32`].
pub fn accumulate_scaled_f32_scalar(out: &mut [f32], s: f32, v: &[f32]) {
    for (o, &x) in out.iter_mut().zip(v.iter()) {
        *o += s * x;
    }
}

/// [`accumulate_scaled_f32`] for `G` heads sharing one value row: `out` holds
/// the heads' rows back to back (`G * head_dim`), and row `i` gets
/// `out_i[d] += s[i] * v[d]`.
///
/// # Panics
///
/// Panics when `out` is not `G * head_dim` long or `v` is shorter than a row.
pub fn accumulate_scaled_f32_group<const G: usize>(
    out: &mut [f32],
    head_dim: usize,
    s: &[f32; G],
    v: &[f32],
) {
    check_out_group::<G>(out, head_dim, v.len(), "accumulateScaledF32");
    #[cfg(target_arch = "x86_64")]
    {
        if features().avx2 {
            // SAFETY: avx2 is detected and the lengths were checked.
            unsafe { avx2::accumulate_scaled_f32_group(out, head_dim, s, v) };
            return;
        }
    }
    for (row, &si) in out.chunks_exact_mut(head_dim.max(1)).zip(s) {
        accumulate_scaled_f32_scalar(row, si, v);
    }
}

/// `out[d] += s * v[d]` with an f16 row, port of `accumulateScaledF16`
/// (`f16_vec.go:74`).
///
/// # Panics
///
/// Panics when `v` is shorter than `out`.
pub fn accumulate_scaled_f16(out: &mut [f32], s: f32, v: &[u16]) {
    assert!(v.len() >= out.len(), "accumulateScaledF16: v too short");
    let head_dim = out.len();
    accumulate_scaled_f16_group(out, head_dim, &[s], v);
}

/// Scalar reference for [`accumulate_scaled_f16`].
pub fn accumulate_scaled_f16_scalar(out: &mut [f32], s: f32, v: &[u16]) {
    for (o, &x) in out.iter_mut().zip(v.iter()) {
        *o += s * f16_to_f32(x);
    }
}

/// [`accumulate_scaled_f16`] for `G` heads sharing one value row, converting
/// the row once. Layout as in [`accumulate_scaled_f32_group`].
///
/// # Panics
///
/// Panics when `out` is not `G * head_dim` long or `v` is shorter than a row.
pub fn accumulate_scaled_f16_group<const G: usize>(
    out: &mut [f32],
    head_dim: usize,
    s: &[f32; G],
    v: &[u16],
) {
    check_out_group::<G>(out, head_dim, v.len(), "accumulateScaledF16");
    #[cfg(target_arch = "x86_64")]
    {
        let f = features();
        if f.avx2 && f.f16c {
            // SAFETY: avx2 and f16c are detected and the lengths were checked.
            unsafe { avx2::accumulate_scaled_f16_group_f16c(out, head_dim, s, v) };
            return;
        }
        if f.avx2 {
            // SAFETY: avx2 is detected and the lengths were checked.
            unsafe { avx2::accumulate_scaled_f16_group(out, head_dim, s, v) };
            return;
        }
    }
    for (row, &si) in out.chunks_exact_mut(head_dim.max(1)).zip(s) {
        accumulate_scaled_f16_scalar(row, si, v);
    }
}

/// `out[d] += s * f32(v[d]) * scale` for a q8 value row.
///
/// Go's q8 value loop (`attnpool.go:94`) is scalar and d-outer:
/// `sum += scores[t] * float32(v) * vScale[t]`, two products rounded left to
/// right and then an add, with positions in ascending order. Calling this once
/// per position in ascending order gives every `out[d]` exactly that sequence,
/// as long as `out` starts at `+0.0` like Go's `sum`.
///
/// # Panics
///
/// Panics when `v` is shorter than `out`.
pub fn accumulate_scaled_q8(out: &mut [f32], s: f32, scale: f32, v: &[i8]) {
    assert!(v.len() >= out.len(), "accumulateScaledQ8: v too short");
    let head_dim = out.len();
    accumulate_scaled_q8_group(out, head_dim, &[s], scale, v);
}

/// Scalar reference for [`accumulate_scaled_q8`].
pub fn accumulate_scaled_q8_scalar(out: &mut [f32], s: f32, scale: f32, v: &[i8]) {
    for (o, &x) in out.iter_mut().zip(v.iter()) {
        *o += s * f32::from(x) * scale;
    }
}

/// [`accumulate_scaled_q8`] for `G` heads sharing one value row and its
/// per-position `scale`, converting the row once. Layout as in
/// [`accumulate_scaled_f32_group`].
///
/// # Panics
///
/// Panics when `out` is not `G * head_dim` long or `v` is shorter than a row.
pub fn accumulate_scaled_q8_group<const G: usize>(
    out: &mut [f32],
    head_dim: usize,
    s: &[f32; G],
    scale: f32,
    v: &[i8],
) {
    check_out_group::<G>(out, head_dim, v.len(), "accumulateScaledQ8");
    #[cfg(target_arch = "x86_64")]
    {
        if features().avx2 {
            // SAFETY: avx2 is detected and the lengths were checked.
            unsafe { avx2::accumulate_scaled_q8_group(out, head_dim, s, scale, v) };
            return;
        }
    }
    for (row, &si) in out.chunks_exact_mut(head_dim.max(1)).zip(s) {
        accumulate_scaled_q8_scalar(row, si, scale, v);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    //! AVX2/FMA kernels. The public wrappers check features and lengths before
    //! calling these `#[target_feature]` functions; every pointer offset below
    //! stays inside a length the wrapper checked.
    //!
    //! Group accumulators are arrays indexed by head. With `G` a constant the
    //! loops over heads unroll and the arrays live in registers.

    use core::arch::x86_64::*;

    use super::{F16_SUB_SCALE, f16_to_f32};

    /// `t[0] + t[1] + ... + t[7]`, left to right, matching Go's `hsum8` and
    /// the inline reduction in `dotSIMD`/`dotF16SIMD`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum8(v: __m256) -> f32 {
        let mut t = [0.0f32; 8];
        // SAFETY: `t` holds exactly eight f32 values.
        unsafe { _mm256_storeu_ps(t.as_mut_ptr(), v) };
        t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
    }

    /// Widen eight f16 bit patterns to f32 lanes, bit-for-bit with
    /// `f16x8ToF32` (`f16_vec.go:31`).
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn f16x8_to_f32(p: *const u16) -> __m256 {
        // SAFETY: the caller guarantees eight readable u16 values at `p`.
        let u = unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i)) };
        let exp_mant = _mm256_set1_epi32(0x7fff);
        let exp_mask = _mm256_set1_epi32(0x7c00);
        let bias = _mm256_set1_epi32(112 << 23);
        let em = _mm256_and_si256(u, exp_mant);
        let e = _mm256_and_si256(em, exp_mask);
        let mut bits = _mm256_add_epi32(_mm256_slli_epi32(em, 13), bias);
        // Inf/NaN: a second bias moves exponent 31+112 up to 255.
        let is_inf = _mm256_cmpeq_epi32(e, exp_mask);
        bits = _mm256_add_epi32(bits, _mm256_and_si256(bias, is_inf));
        // With a zero exponent em is the bare mantissa, so the subnormal
        // value is em * 2^-24; zero stays zero.
        let is_sub = _mm256_cmpeq_epi32(e, _mm256_setzero_si256());
        let sub = _mm256_mul_ps(
            _mm256_cvtepi32_ps(em),
            _mm256_castsi256_ps(_mm256_set1_epi32(F16_SUB_SCALE as i32)),
        );
        let sub_bits = _mm256_castps_si256(sub);
        let not_sub = _mm256_xor_si256(is_sub, _mm256_set1_epi32(-1));
        bits = _mm256_or_si256(
            _mm256_and_si256(bits, not_sub),
            _mm256_and_si256(sub_bits, is_sub),
        );
        let sign = _mm256_slli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x8000)), 16);
        _mm256_castsi256_ps(_mm256_or_si256(bits, sign))
    }

    /// Widen eight f16 bit patterns with `vcvtph2ps`. Equal to
    /// [`f16x8_to_f32`] except that a signalling NaN comes out quiet.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn f16x8_to_f32_f16c(p: *const u16) -> __m256 {
        // SAFETY: the caller guarantees eight readable u16 values at `p`.
        unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)) }
    }

    /// Sign-extend eight q8 values at `p` and convert them to f32 (exact).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn q8x8_to_f32(p: *const i8) -> __m256 {
        // SAFETY: the caller guarantees eight readable bytes at `p`.
        unsafe { _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i))) }
    }

    /// 8x8 transpose: lane `j` of output `k` is lane `k` of input `j`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose8(r: [__m256; 8]) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xee>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xee>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xee>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xee>(t5, t7);
        [
            _mm256_permute2f128_ps::<0x20>(u0, u4),
            _mm256_permute2f128_ps::<0x20>(u1, u5),
            _mm256_permute2f128_ps::<0x20>(u2, u6),
            _mm256_permute2f128_ps::<0x20>(u3, u7),
            _mm256_permute2f128_ps::<0x31>(u0, u4),
            _mm256_permute2f128_ps::<0x31>(u1, u5),
            _mm256_permute2f128_ps::<0x31>(u2, u6),
            _mm256_permute2f128_ps::<0x31>(u3, u7),
        ]
    }

    /// The shared shape of `dotSIMD` and `dotF16SIMD`: two FMA accumulators
    /// over sixteen-wide steps, one more eight-wide step into the first, the
    /// left-to-right `hsum8` of their sum, then a scalar tail. `load_k` yields
    /// eight key lanes at an offset; `k_tail` yields one key value.
    ///
    /// # Safety
    ///
    /// avx2 and fma must be available, every query row must be `n` long, and
    /// `load_k(i)` must be valid for `i + 8 <= n`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_group_fma<const G: usize>(
        qs: &[&[f32]; G],
        n: usize,
        load_k: impl Fn(usize) -> __m256,
        k_tail: impl Fn(usize) -> f32,
    ) -> [f32; G] {
        let mut acc0 = [_mm256_setzero_ps(); G];
        let mut acc1 = [_mm256_setzero_ps(); G];
        let mut i = 0usize;
        // SAFETY (all loads below): every query row is `n` long and each load
        // at `i` or `i + 8` satisfies the loop bound.
        while i + 16 <= n {
            let k0 = load_k(i);
            let k1 = load_k(i + 8);
            for ((a0, a1), q) in acc0.iter_mut().zip(acc1.iter_mut()).zip(qs) {
                let (q0, q1) = unsafe {
                    (
                        _mm256_loadu_ps(q.as_ptr().add(i)),
                        _mm256_loadu_ps(q.as_ptr().add(i + 8)),
                    )
                };
                *a0 = _mm256_fmadd_ps(q0, k0, *a0);
                *a1 = _mm256_fmadd_ps(q1, k1, *a1);
            }
            i += 16;
        }
        if i + 8 <= n {
            let k0 = load_k(i);
            for (a0, q) in acc0.iter_mut().zip(qs) {
                let q0 = unsafe { _mm256_loadu_ps(q.as_ptr().add(i)) };
                *a0 = _mm256_fmadd_ps(q0, k0, *a0);
            }
            i += 8;
        }
        let mut out = [0.0f32; G];
        for (((o, a0), a1), q) in out.iter_mut().zip(acc0).zip(acc1).zip(qs) {
            let mut sum = hsum8(_mm256_add_ps(a0, a1));
            for (t, &x) in q.iter().enumerate().take(n).skip(i) {
                sum += x * k_tail(t);
            }
            *o = sum;
        }
        out
    }

    /// Grouped `mantle_ops::dot` (AVX2 path). Caller: features detected and
    /// `k` covers the equal-length query rows.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f32_group<const G: usize>(qs: &[&[f32]; G], k: &[f32]) -> [f32; G] {
        let n = qs[0].len();
        // SAFETY: `k` is at least `n` long, so eight lanes at `i + 8 <= n` and
        // single values below `n` are in range.
        unsafe {
            dot_group_fma(
                qs,
                n,
                |i| _mm256_loadu_ps(k.as_ptr().add(i)),
                |t| *k.get_unchecked(t),
            )
        }
    }

    /// Grouped `dotF16SIMD`. Caller: features detected and `k` covers the
    /// equal-length query rows.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f16_group<const G: usize>(qs: &[&[f32]; G], k: &[u16]) -> [f32; G] {
        let n = qs[0].len();
        // SAFETY: `k` is at least `n` long, so eight lanes at `i + 8 <= n` and
        // single values below `n` are in range.
        unsafe {
            dot_group_fma(
                qs,
                n,
                |i| f16x8_to_f32(k.as_ptr().add(i)),
                |t| f16_to_f32(*k.get_unchecked(t)),
            )
        }
    }

    /// [`dot_f16_group`] with the F16C conversion. Caller: avx2, fma and f16c
    /// detected and `k` covers the equal-length query rows.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_f16_group_f16c<const G: usize>(
        qs: &[&[f32]; G],
        k: &[u16],
    ) -> [f32; G] {
        let n = qs[0].len();
        // SAFETY: `k` is at least `n` long, so eight lanes at `i + 8 <= n` and
        // single values below `n` are in range.
        unsafe {
            dot_group_fma(
                qs,
                n,
                |i| f16x8_to_f32_f16c(k.as_ptr().add(i)),
                |t| f16_to_f32(*k.get_unchecked(t)),
            )
        }
    }

    /// Grouped [`super::dot_q8_x8`]. Each block of eight columns is loaded
    /// row-wise, transposed once so lane `j` holds row `j`, and folded into
    /// every head in column order with a separate multiply and add (no FMA,
    /// which `DotQ8` does not use). Columns past the last full block finish
    /// per lane in scalar, continuing the same running sums.
    ///
    /// Caller: avx2 detected, query rows of equal length `n`, every KV row at
    /// least `n` long.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_q8_x8_group<const G: usize>(
        qs: &[&[f32]; G],
        rows: &[&[i8]; 8],
    ) -> [[f32; 8]; G] {
        let n = qs[0].len();
        let mut acc = [_mm256_setzero_ps(); G];
        let mut d = 0usize;
        while d + 8 <= n {
            // SAFETY: every row is at least `n` long and `d + 8 <= n`.
            let c = unsafe {
                transpose8([
                    q8x8_to_f32(rows[0].as_ptr().add(d)),
                    q8x8_to_f32(rows[1].as_ptr().add(d)),
                    q8x8_to_f32(rows[2].as_ptr().add(d)),
                    q8x8_to_f32(rows[3].as_ptr().add(d)),
                    q8x8_to_f32(rows[4].as_ptr().add(d)),
                    q8x8_to_f32(rows[5].as_ptr().add(d)),
                    q8x8_to_f32(rows[6].as_ptr().add(d)),
                    q8x8_to_f32(rows[7].as_ptr().add(d)),
                ])
            };
            for (a, q) in acc.iter_mut().zip(qs) {
                for (&x, &col) in q[d..d + 8].iter().zip(&c) {
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_set1_ps(x), col));
                }
            }
            d += 8;
        }
        let mut sums = [[0.0f32; 8]; G];
        for ((lanes, a), q) in sums.iter_mut().zip(acc).zip(qs) {
            // SAFETY: `lanes` holds exactly eight f32 values.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), a) };
            for (sum, row) in lanes.iter_mut().zip(rows) {
                for (&x, &y) in q[d..].iter().zip(&row[d..n]) {
                    *sum += x * f32::from(y);
                }
            }
        }
        sums
    }

    /// Shared body of the grouped value accumulations: for each eight-wide
    /// block, `term(x, i)` turns the converted value lanes `x` into head `i`'s
    /// product and it is added to that head's row; `tail(row, i, d)` finishes
    /// columns past the last full block with the scalar reference.
    ///
    /// # Safety
    ///
    /// avx2 must be available, `out` must be `G * head_dim` long and
    /// `load_v(d)` must be valid for `d + 8 <= head_dim`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn accumulate_group<const G: usize>(
        out: &mut [f32],
        head_dim: usize,
        load_v: impl Fn(usize) -> __m256,
        term: impl Fn(__m256, usize) -> __m256,
        tail: impl Fn(&mut [f32], usize, usize),
    ) {
        let mut d = 0usize;
        while d + 8 <= head_dim {
            let x = load_v(d);
            for i in 0..G {
                // SAFETY: `i * head_dim + d + 8 <= G * head_dim == out.len()`.
                unsafe {
                    let p = out.as_mut_ptr().add(i * head_dim + d);
                    _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), term(x, i)));
                }
            }
            d += 8;
        }
        if d < head_dim {
            for (i, row) in out.chunks_exact_mut(head_dim).enumerate() {
                tail(&mut row[d..], i, d);
            }
        }
    }

    /// Caller: avx2 detected, `out` is `G * head_dim`, `v` covers a row.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn accumulate_scaled_f32_group<const G: usize>(
        out: &mut [f32],
        head_dim: usize,
        s: &[f32; G],
        v: &[f32],
    ) {
        let mut sv = [_mm256_setzero_ps(); G];
        for (dst, &x) in sv.iter_mut().zip(s) {
            *dst = _mm256_set1_ps(x);
        }
        // SAFETY: `v` is at least `head_dim` long; the loads stay below it.
        unsafe {
            accumulate_group::<G>(
                out,
                head_dim,
                |d| _mm256_loadu_ps(v.as_ptr().add(d)),
                |x, i| _mm256_mul_ps(sv[i], x),
                |row, i, d| super::accumulate_scaled_f32_scalar(row, s[i], &v[d..]),
            )
        }
    }

    /// Caller: avx2 detected, `out` is `G * head_dim`, `v` covers a row.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn accumulate_scaled_f16_group<const G: usize>(
        out: &mut [f32],
        head_dim: usize,
        s: &[f32; G],
        v: &[u16],
    ) {
        let mut sv = [_mm256_setzero_ps(); G];
        for (dst, &x) in sv.iter_mut().zip(s) {
            *dst = _mm256_set1_ps(x);
        }
        // SAFETY: `v` is at least `head_dim` long; the loads stay below it.
        unsafe {
            accumulate_group::<G>(
                out,
                head_dim,
                |d| f16x8_to_f32(v.as_ptr().add(d)),
                |x, i| _mm256_mul_ps(sv[i], x),
                |row, i, d| super::accumulate_scaled_f16_scalar(row, s[i], &v[d..]),
            )
        }
    }

    /// [`accumulate_scaled_f16_group`] with the F16C conversion. Caller: avx2
    /// and f16c detected, `out` is `G * head_dim`, `v` covers a row.
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn accumulate_scaled_f16_group_f16c<const G: usize>(
        out: &mut [f32],
        head_dim: usize,
        s: &[f32; G],
        v: &[u16],
    ) {
        let mut sv = [_mm256_setzero_ps(); G];
        for (dst, &x) in sv.iter_mut().zip(s) {
            *dst = _mm256_set1_ps(x);
        }
        // SAFETY: `v` is at least `head_dim` long; the loads stay below it.
        unsafe {
            accumulate_group::<G>(
                out,
                head_dim,
                |d| f16x8_to_f32_f16c(v.as_ptr().add(d)),
                |x, i| _mm256_mul_ps(sv[i], x),
                |row, i, d| super::accumulate_scaled_f16_scalar(row, s[i], &v[d..]),
            )
        }
    }

    /// `(s * v) * scale` per lane, then the add, as Go's q8 value loop
    /// rounds it. Caller: avx2 detected, `out` is `G * head_dim`, `v` covers
    /// a row.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn accumulate_scaled_q8_group<const G: usize>(
        out: &mut [f32],
        head_dim: usize,
        s: &[f32; G],
        scale: f32,
        v: &[i8],
    ) {
        let mut sv = [_mm256_setzero_ps(); G];
        for (dst, &x) in sv.iter_mut().zip(s) {
            *dst = _mm256_set1_ps(x);
        }
        let kv = _mm256_set1_ps(scale);
        // SAFETY: `v` is at least `head_dim` long; the loads stay below it.
        unsafe {
            accumulate_group::<G>(
                out,
                head_dim,
                |d| q8x8_to_f32(v.as_ptr().add(d)),
                |x, i| _mm256_mul_ps(_mm256_mul_ps(sv[i], x), kv),
                |row, i, d| super::accumulate_scaled_q8_scalar(row, s[i], scale, &v[d..]),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::_mm256_storeu_ps;

    #[test]
    fn f16_scalar_and_vector_decode_agree_for_every_pattern() {
        #[cfg(target_arch = "x86_64")]
        let avx2_on = features().avx2;
        for h in 0..=u16::MAX {
            let scalar = f16_to_f32_scalar(h);
            assert_eq!(
                f16_to_f32(h).to_bits(),
                scalar.to_bits(),
                "table mismatch at {h:#06x}"
            );
            #[cfg(target_arch = "x86_64")]
            if avx2_on {
                let mut v = [0.0f32; 8];
                let mut hv = [0u16; 8];
                for (i, slot) in hv.iter_mut().enumerate() {
                    *slot = h.wrapping_add(i as u16);
                }
                // SAFETY: avx2 is detected; the pointer is eight u16 wide.
                let got = unsafe { avx2::f16x8_to_f32(hv.as_ptr()) };
                // SAFETY: writing eight lanes into an eight-f32 array.
                unsafe { _mm256_storeu_ps(v.as_mut_ptr(), got) };
                for (i, slot) in hv.iter().enumerate() {
                    assert_eq!(
                        v[i].to_bits(),
                        f16_to_f32_scalar(*slot).to_bits(),
                        "simd mismatch at {slot:#06x}"
                    );
                }
            }
        }
    }

    #[test]
    fn dot_matches_scalar_within_rounding() {
        // The SIMD paths reduce eight lanes separately, so they can differ
        // from one running sum by an ulp. Bit-exact agreement with Go's SIMD
        // path is checked by the fixture parity test instead.
        let a: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.031).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 - 10.0) * 0.017).collect();
        let got = dot_f32(&a, &b);
        let want = dot_f32_scalar(&a, &b);
        assert!((got - want).abs() <= (want.abs() + 1.0) * 1e-5);
        let h: Vec<u16> = (0..37)
            .map(|i| 0x3c00u16.wrapping_add((i as u16).wrapping_mul(37)))
            .collect();
        let got = dot_f16(&a, &h);
        let want = dot_f16_scalar(&a, &h);
        assert!((got - want).abs() <= (want.abs() + 1.0) * 1e-5);
    }

    /// Deterministic values spread over several binades, so a reassociated sum
    /// would round differently from the sequential one.
    fn wide_f32(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let mant = (x >> 9) as f32 / (1u32 << 23) as f32 - 0.5;
                let exp = ((x >> 3) % 24) as i32 - 12;
                mant * 2f32.powi(exp)
            })
            .collect()
    }

    fn wide_i8(n: usize, seed: u32) -> Vec<i8> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(22_695_477).wrapping_add(1);
                (x >> 16) as u8 as i8
            })
            .collect()
    }

    #[test]
    fn dot_q8_x8_matches_eight_sequential_dots() {
        for n in [0usize, 1, 7, 8, 9, 12, 15, 16, 31, 64, 100, 128, 256] {
            let a = wide_f32(n, 7 + n as u32);
            // Rows of different lengths beyond n: only the first n count.
            let cache: Vec<Vec<i8>> = (0..8)
                .map(|j| {
                    let mut r = wide_i8(n + j, 31 * (j as u32 + 1) + n as u32);
                    if n > 0 {
                        r[0] = -128;
                        r[n - 1] = 127;
                    }
                    r
                })
                .collect();
            let rows: [&[i8]; 8] = std::array::from_fn(|j| cache[j].as_slice());
            let got = dot_q8_x8(&a, &rows);
            for (j, row) in rows.iter().enumerate() {
                let want = dot_q8(&a, row, 1.0);
                assert_eq!(
                    got[j].to_bits(),
                    want.to_bits(),
                    "n={n} lane {j}: got {} want {want}",
                    got[j]
                );
            }
            assert_eq!(
                dot_q8_x8_scalar(&a, &rows).map(f32::to_bits),
                got.map(f32::to_bits)
            );
        }
    }

    #[test]
    #[should_panic(expected = "dotQ8: length mismatch")]
    fn dot_q8_x8_rejects_short_row() {
        let a = [1.0f32; 9];
        let long = [1i8; 9];
        let short = [1i8; 8];
        let rows = [&long[..], &long, &long, &long, &short, &long, &long, &long];
        dot_q8_x8(&a, &rows);
    }

    #[test]
    fn accumulate_scaled_q8_matches_go_value_loop() {
        // Ten positions accumulated position-outer must equal the d-outer
        // loop of attnpool.go:94 for every lane, including the scalar tail.
        for hd in [1usize, 8, 12, 64, 67] {
            let positions = 10;
            let scores = wide_f32(positions, 3);
            let scales: Vec<f32> = wide_f32(positions, 5).iter().map(|v| v.abs()).collect();
            let cache = wide_i8(positions * hd, 11 + hd as u32);
            let mut got = vec![0.0f32; hd];
            for t in 0..positions {
                accumulate_scaled_q8(&mut got, scores[t], scales[t], &cache[t * hd..(t + 1) * hd]);
            }
            for (d, g) in got.iter().enumerate() {
                let mut sum = 0.0f32;
                for t in 0..positions {
                    sum += scores[t] * f32::from(cache[t * hd + d]) * scales[t];
                }
                assert_eq!(g.to_bits(), sum.to_bits(), "hd={hd} d={d}");
            }
        }
    }

    #[test]
    fn value_accumulation_matches_scalar() {
        let mut a = vec![0.3f32; 24];
        let mut b = a.clone();
        let v: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.011).collect();
        accumulate_scaled_f32(&mut a, 0.7, &v);
        accumulate_scaled_f32_scalar(&mut b, 0.7, &v);
        assert_eq!(a, b);

        let h: Vec<u16> = (0..24).map(|i| (i as u16).wrapping_mul(1237)).collect();
        let mut c = vec![0.3f32; 24];
        let mut d = c.clone();
        accumulate_scaled_f16(&mut c, 0.7, &h);
        accumulate_scaled_f16_scalar(&mut d, 0.7, &h);
        assert_eq!(c, d);
    }

    /// `G` query rows of length `n` with different seeds.
    fn queries<const G: usize>(n: usize, seed: u32) -> [Vec<f32>; G] {
        std::array::from_fn(|i| wide_f32(n, seed + 101 * i as u32))
    }

    fn check_dot_groups<const G: usize>() {
        for n in [
            0usize, 1, 7, 8, 9, 12, 15, 16, 17, 24, 31, 64, 100, 128, 131,
        ] {
            let qv = queries::<G>(n, 17 + n as u32);
            let qs: [&[f32]; G] = std::array::from_fn(|i| qv[i].as_slice());
            let k = wide_f32(n + 3, 5 + n as u32);
            let got = dot_f32_group(&qs, &k);
            let h: Vec<u16> = (0..n + 3)
                .map(|i| (i as u16).wrapping_mul(7919).wrapping_add(n as u16))
                .collect();
            let got16 = dot_f16_group(&qs, &h);
            for i in 0..G {
                assert_eq!(
                    got[i].to_bits(),
                    dot_f32(qs[i], &k).to_bits(),
                    "f32 G={G} n={n} head {i}"
                );
                assert_eq!(
                    got16[i].to_bits(),
                    dot_f16(qs[i], &h).to_bits(),
                    "f16 G={G} n={n} head {i}"
                );
            }

            let cache: Vec<Vec<i8>> = (0..8).map(|j| wide_i8(n + j, 3 + j as u32)).collect();
            let rows: [&[i8]; 8] = std::array::from_fn(|j| cache[j].as_slice());
            let got8 = dot_q8_x8_group(&qs, &rows);
            for i in 0..G {
                for j in 0..8 {
                    assert_eq!(
                        got8[i][j].to_bits(),
                        dot_q8(qs[i], rows[j], 1.0).to_bits(),
                        "q8 G={G} n={n} head {i} row {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn grouped_dots_match_single_head_dots() {
        check_dot_groups::<1>();
        check_dot_groups::<2>();
        check_dot_groups::<3>();
        check_dot_groups::<4>();
    }

    fn check_accumulate_groups<const G: usize>() {
        for hd in [1usize, 4, 8, 12, 16, 64, 67] {
            let s: [f32; G] = std::array::from_fn(|i| wide_f32(1, 9 + i as u32)[0]);
            let start = wide_f32(G * hd, 41 + hd as u32);
            let v = wide_f32(hd, 43);
            let v16: Vec<u16> = (0..hd).map(|i| (i as u16).wrapping_mul(4099)).collect();
            let v8 = wide_i8(hd, 47);

            let mut got = start.clone();
            accumulate_scaled_f32_group(&mut got, hd, &s, &v);
            let mut got16 = start.clone();
            accumulate_scaled_f16_group(&mut got16, hd, &s, &v16);
            let mut got8 = start.clone();
            accumulate_scaled_q8_group(&mut got8, hd, &s, 0.37, &v8);
            for (i, &si) in s.iter().enumerate() {
                let row = i * hd..(i + 1) * hd;
                let mut want = start[row.clone()].to_vec();
                accumulate_scaled_f32_scalar(&mut want, si, &v);
                assert_eq!(
                    got[row.clone()]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "f32 G={G} hd={hd} head {i}"
                );
                let mut want = start[row.clone()].to_vec();
                accumulate_scaled_f16_scalar(&mut want, si, &v16);
                assert_eq!(
                    got16[row.clone()]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "f16 G={G} hd={hd} head {i}"
                );
                let mut want = start[row.clone()].to_vec();
                accumulate_scaled_q8_scalar(&mut want, si, 0.37, &v8);
                assert_eq!(
                    got8[row].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "q8 G={G} hd={hd} head {i}"
                );
            }
        }
    }

    #[test]
    fn grouped_accumulations_match_scalar_per_head() {
        check_accumulate_groups::<1>();
        check_accumulate_groups::<2>();
        check_accumulate_groups::<3>();
        check_accumulate_groups::<4>();
    }

    #[test]
    #[should_panic(expected = "query rows differ in length")]
    fn grouped_dot_rejects_ragged_queries() {
        let a = [1.0f32; 8];
        let b = [1.0f32; 9];
        let k = [1.0f32; 9];
        dot_f32_group(&[&a[..], &b[..]], &k);
    }

    fn is_signalling_nan(h: u16) -> bool {
        (h & 0x7c00) == 0x7c00 && (h & 0x3ff) != 0 && (h & 0x200) == 0
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f16c_differs_from_go_only_by_quieting_signalling_nans() {
        let f = features();
        if !(f.avx2 && f.f16c) {
            return;
        }
        let mut quieted = 0;
        for h in 0..=u16::MAX {
            let hv = [h; 8];
            let mut v = [0.0f32; 8];
            // SAFETY: avx2 and f16c are detected; eight u16 in, eight f32 out.
            unsafe { _mm256_storeu_ps(v.as_mut_ptr(), avx2::f16x8_to_f32_f16c(hv.as_ptr())) };
            let go = f16_to_f32_scalar(h).to_bits();
            if is_signalling_nan(h) {
                assert_eq!(v[0].to_bits(), go | 0x0040_0000, "{h:#06x}");
                quieted += 1;
            } else {
                assert_eq!(v[0].to_bits(), go, "{h:#06x}");
            }
        }
        assert_eq!(quieted, 1022);
    }

    fn check_f16c_kernels<const G: usize>() {
        for n in [8usize, 12, 16, 24, 64, 67, 128] {
            let qv = queries::<G>(n, 23 + n as u32);
            let qs: [&[f32]; G] = std::array::from_fn(|i| qv[i].as_slice());
            let mut k: Vec<u16> = (0..n)
                .map(|i| (i as u16).wrapping_mul(2741).wrapping_add(n as u16) & 0x7bff)
                .collect();
            // One clean row, then rows with a signalling NaN in a vector block
            // and in the scalar tail (when there is one).
            for (row, snan) in [
                (0usize, None),
                (1, Some((3usize, 0x7d23u16))),
                (2, Some((n - 1, 0xfd55))),
            ] {
                if let Some((at, bits)) = snan {
                    k[at] = bits;
                }
                // SAFETY: avx2, fma and f16c are checked by the caller; `k`
                // covers every query row.
                let (hw, emu) = unsafe {
                    (
                        avx2::dot_f16_group_f16c(&qs, &k),
                        avx2::dot_f16_group(&qs, &k),
                    )
                };
                assert_eq!(
                    hw.map(f32::to_bits),
                    emu.map(f32::to_bits),
                    "dot G={G} n={n} row {row}"
                );

                let s: [f32; G] = std::array::from_fn(|i| 0.25 + i as f32);
                let start = wide_f32(G * n, 61);
                let (mut hw_out, mut emu_out) = (start.clone(), start);
                // SAFETY: as above; `out` is G rows of n and `k` covers a row.
                unsafe {
                    avx2::accumulate_scaled_f16_group_f16c(&mut hw_out, n, &s, &k);
                    avx2::accumulate_scaled_f16_group(&mut emu_out, n, &s, &k);
                }
                assert_eq!(
                    hw_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    emu_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "accumulate G={G} n={n} row {row}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f16c_kernels_match_emulated_kernels_including_signalling_nans() {
        let f = features();
        if !(f.avx2 && f.fma && f.f16c) {
            return;
        }
        check_f16c_kernels::<1>();
        check_f16c_kernels::<2>();
        check_f16c_kernels::<3>();
        check_f16c_kernels::<4>();
    }
}
