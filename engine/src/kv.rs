//! KV cache storage and writes.
//!
//! Two behaviours are easy to get wrong and are preserved deliberately:
//!
//! - f32 to f16 **truncates** (`mant >> 13`), it does not round to nearest.
//!   f32 subnormals become signed zero. `half`'s `f16::from_f32` rounds and
//!   would differ on most values. The store saturates to the f16 range before
//!   truncating, so a value past 65504 becomes 65504 rather than an infinity
//!   that a softmax would turn into NaN.
//! - q8 rounding is `int32(v * inv + 0.5)` for non-negative and
//!   `int32(v * inv - 0.5)` for negative, with `int32` truncating toward zero,
//!   which is round-half-away-from-zero.
//!
//! q8 scales are **per block**, not per position: row `pos` owns
//! [`q8_row_scales`]`(kv_stride)` scale slots at `pos * blocks`, one for each
//! [`KV_Q8_BLOCK`]-element block of the row. See [`mantle_ops::attn`] for the
//! reader side of the same layout.
use mantle_ops::attn::{KV_Q8_BLOCK, q8_row_scales, simd::f16_to_f32};
use mantle_ops::rope::apply_rope_sincos;

/// Minimum leading attention-sink tokens preserved when excising a middle span
/// from a KV cache. Cutting positions `0..4` collapses next-token distributions
/// by more than two orders of magnitude in KL divergence.
pub const MIN_EXCISE_SINK_TOKENS: usize = 4;

/// Parameters for rotating cached key rows by a constant signed position delta
/// `R(delta)` in place when excising a middle span from a KV cache.
#[derive(Clone, Copy, Debug)]
pub struct RopeShift<'a> {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inv_freq: &'a [f64],
    pub delta: isize,
}

/// Positions are materialised in pages of this many entries, matching
/// `kvCachePageSize`.
pub const KV_CACHE_PAGE: usize = 256;

/// Element encoding of one cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    F32,
    F16,
    Q8,
}

/// Backing storage for one attention cache.
#[derive(Clone, Debug)]
pub enum KvStorage {
    F32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    Q8 {
        k: Vec<i8>,
        v: Vec<i8>,
        k_scales: Vec<f32>,
        v_scales: Vec<f32>,
    },
}

/// One layer's KV cache. Positions up to `cap` are materialised; the cache
/// grows in pages until `cache_len` and then wraps.
#[derive(Clone, Debug)]
pub struct AttnCache {
    storage: KvStorage,
    kv_stride: usize,
    cache_len: usize,
    cap: usize,
}

impl AttnCache {
    /// Create an empty cache. `cache_len` is the maximum number of positions,
    /// which the engine sets from the effective context length.
    pub fn new(dtype: KvDtype, kv_stride: usize, cache_len: usize) -> Self {
        let storage = match dtype {
            KvDtype::F32 => KvStorage::F32 {
                k: Vec::new(),
                v: Vec::new(),
            },
            KvDtype::F16 => KvStorage::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            KvDtype::Q8 => KvStorage::Q8 {
                k: Vec::new(),
                v: Vec::new(),
                k_scales: Vec::new(),
                v_scales: Vec::new(),
            },
        };
        Self {
            storage,
            kv_stride,
            cache_len,
            cap: 0,
        }
    }

    pub fn dtype(&self) -> KvDtype {
        match self.storage {
            KvStorage::F32 { .. } => KvDtype::F32,
            KvStorage::F16 { .. } => KvDtype::F16,
            KvStorage::Q8 { .. } => KvDtype::Q8,
        }
    }

    pub fn kv_stride(&self) -> usize {
        self.kv_stride
    }

    pub fn cache_len(&self) -> usize {
        self.cache_len
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes the cache holds once `positions` positions are stored, keys and
    /// values together, with q8 scales. Capped at [`Self::cache_len`], so a
    /// sliding window's cache stops growing at the window. `None` on overflow.
    pub fn bytes_at(&self, positions: usize) -> Option<usize> {
        let stride = self.kv_stride;
        let row = match self.storage {
            KvStorage::F32 { .. } => stride.checked_mul(4)?,
            KvStorage::F16 { .. } => stride.checked_mul(2)?,
            KvStorage::Q8 { .. } => stride.checked_add(q8_row_scales(stride).checked_mul(4)?)?,
        };
        positions
            .min(self.cache_len)
            .checked_mul(row)?
            .checked_mul(2)
    }

    /// Materialise positions up to and including `pos`, in pages, capped at
    /// `cache_len`. A no-op when already materialised.
    pub fn ensure_pos(&mut self, pos: usize) {
        let needed = pos + 1;
        if needed <= self.cap {
            return;
        }
        let pages = needed.div_ceil(KV_CACHE_PAGE) * KV_CACHE_PAGE;
        let new_cap = pages.min(self.cache_len);
        if new_cap <= self.cap {
            return;
        }
        let grow = new_cap - self.cap;
        let stride = self.kv_stride;
        let elems = grow
            .checked_mul(stride)
            .expect("kv cache element count overflow");
        match &mut self.storage {
            KvStorage::F32 { k, v } => {
                let next = k
                    .len()
                    .checked_add(elems)
                    .expect("kv cache length overflow");
                k.resize(next, 0.0);
                v.resize(next, 0.0);
            }
            KvStorage::F16 { k, v } => {
                let next = k
                    .len()
                    .checked_add(elems)
                    .expect("kv cache length overflow");
                k.resize(next, 0);
                v.resize(next, 0);
            }
            KvStorage::Q8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                let blocks = q8_row_scales(stride);
                let scale_elems = grow
                    .checked_mul(blocks)
                    .expect("kv scale element count overflow");
                let next = k
                    .len()
                    .checked_add(elems)
                    .expect("kv cache length overflow");
                let next_scales = k_scales
                    .len()
                    .checked_add(scale_elems)
                    .expect("kv scale length overflow");
                k.resize(next, 0);
                v.resize(next, 0);
                k_scales.resize(next_scales, 0.0);
                v_scales.resize(next_scales, 0.0);
            }
        }
        self.cap = new_cap;
    }

    /// Write one position. `pos` must already be materialised and inside
    /// `cache_len`; the caller applies ring wrapping.
    ///
    /// # Panics
    ///
    /// Panics when the inputs are shorter than `kv_stride`, when `pos` is not
    /// materialised, or when a q8 scale slot is missing.
    pub fn store(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        assert!(
            k.len() >= self.kv_stride && v.len() >= self.kv_stride,
            "kv vectors shorter than stride"
        );
        assert!(pos < self.cap, "kv position not materialised");
        let stride = self.kv_stride;
        let off = pos * stride;
        match &mut self.storage {
            KvStorage::F32 { k: dk, v: dv } => {
                dk[off..off + stride].copy_from_slice(&k[..stride]);
                dv[off..off + stride].copy_from_slice(&v[..stride]);
            }
            KvStorage::F16 { k: dk, v: dv } => {
                for i in 0..stride {
                    dk[off + i] = f32_to_f16_trunc(clamp_f16(k[i]));
                    dv[off + i] = f32_to_f16_trunc(clamp_f16(v[i]));
                }
            }
            KvStorage::Q8 {
                k: dk,
                v: dv,
                k_scales,
                v_scales,
            } => {
                let blocks = q8_row_scales(stride);
                let slot = pos * blocks;
                store_q8(
                    &k[..stride],
                    &mut dk[off..off + stride],
                    &mut k_scales[slot..][..blocks],
                );
                store_q8(
                    &v[..stride],
                    &mut dv[off..off + stride],
                    &mut v_scales[slot..][..blocks],
                );
            }
        }
    }

    /// Copies the rows at `positions` (cache slots, not sequence positions)
    /// into `dst` rows `0..positions.len()`, in order and in their stored
    /// encoding, so attention over `dst` reads exactly the values it would
    /// read here. `dst` must share the encoding and the row width.
    pub fn gather(&self, positions: &[usize], dst: &mut AttnCache) -> Result<(), String> {
        let stride = self.kv_stride;
        if dst.kv_stride != stride || dst.dtype() != self.dtype() {
            return Err("kv gather: destination encoding or width differs".into());
        }
        if positions.len() > dst.cache_len {
            return Err(format!(
                "kv gather: {} rows into a cache of {}",
                positions.len(),
                dst.cache_len
            ));
        }
        if let Some(&bad) = positions.iter().find(|&&pos| pos >= self.cap) {
            return Err(format!("kv gather: position {bad} is not materialised"));
        }
        if let Some(last) = positions.len().checked_sub(1) {
            dst.ensure_pos(last);
        }
        fn rows<T: Copy>(src: &[T], dst: &mut [T], positions: &[usize], width: usize) {
            for (row, &pos) in positions.iter().enumerate() {
                dst[row * width..(row + 1) * width]
                    .copy_from_slice(&src[pos * width..(pos + 1) * width]);
            }
        }
        match (&self.storage, &mut dst.storage) {
            (KvStorage::F32 { k, v }, KvStorage::F32 { k: dk, v: dv }) => {
                rows(k, dk, positions, stride);
                rows(v, dv, positions, stride);
            }
            (KvStorage::F16 { k, v }, KvStorage::F16 { k: dk, v: dv }) => {
                rows(k, dk, positions, stride);
                rows(v, dv, positions, stride);
            }
            (
                KvStorage::Q8 {
                    k,
                    v,
                    k_scales,
                    v_scales,
                },
                KvStorage::Q8 {
                    k: dk,
                    v: dv,
                    k_scales: dks,
                    v_scales: dvs,
                },
            ) => {
                let blocks = q8_row_scales(stride);
                rows(k, dk, positions, stride);
                rows(v, dv, positions, stride);
                rows(k_scales, dks, positions, blocks);
                rows(v_scales, dvs, positions, blocks);
            }
            _ => unreachable!("encodings were compared above"),
        }
        Ok(())
    }

    /// Excises cache rows `[cut_start, cut_end)` out of `0..cur_len` in place,
    /// compacting the surviving tail `[cut_end, cur_len)` down to
    /// `[cut_start, cut_start + tail_len)`.
    ///
    /// Values are moved verbatim without re-quantization. Keys are moved
    /// verbatim when `rope_shift` is `None` (or empty/zero delta), or rotated
    /// by `R(delta)` with unit attention factor so `R(-delta)(alpha R(p) k) = alpha R(p - delta) k`.
    pub fn excise(
        &mut self,
        cut_start: usize,
        cut_end: usize,
        cur_len: usize,
        rope_shift: Option<RopeShift<'_>>,
    ) -> Result<(), String> {
        if cut_start >= cut_end || cut_end > cur_len {
            return Err(format!(
                "kv excise: invalid range [{cut_start}, {cut_end}) for length {cur_len}"
            ));
        }
        if cur_len > self.cap || cur_len > self.cache_len {
            return Err(format!(
                "kv excise: length {cur_len} exceeds materialised cap {} / cache_len {}",
                self.cap, self.cache_len
            ));
        }
        let tail_len = cur_len - cut_end;
        if tail_len == 0 {
            return Ok(());
        }
        let stride = self.kv_stride;
        let active_shift = rope_shift.filter(|s| !s.inv_freq.is_empty() && s.delta != 0);
        let (cosv, sinv, kv_heads, head_dim) = match active_shift {
            Some(shift) => {
                if shift.kv_heads * shift.head_dim != stride {
                    return Err(format!(
                        "kv excise: shift geometry {}x{} != kv_stride {stride}",
                        shift.kv_heads, shift.head_dim
                    ));
                }
                if shift.inv_freq.len() * 2 > shift.head_dim {
                    return Err("kv excise: rotary dim exceeds head_dim".into());
                }
                let delta_f = shift.delta as f64;
                let mut cosv = Vec::with_capacity(shift.inv_freq.len());
                let mut sinv = Vec::with_capacity(shift.inv_freq.len());
                for &freq in shift.inv_freq {
                    let (s, c) = (delta_f * freq).sin_cos();
                    cosv.push(c as f32);
                    sinv.push(s as f32);
                }
                (cosv, sinv, shift.kv_heads, shift.head_dim)
            }
            None => (Vec::new(), Vec::new(), 0, 0),
        };

        match &mut self.storage {
            KvStorage::F32 { k, v } => {
                v.copy_within(cut_end * stride..cur_len * stride, cut_start * stride);
                k.copy_within(cut_end * stride..cur_len * stride, cut_start * stride);
                if active_shift.is_some() {
                    for row in 0..tail_len {
                        let off = (cut_start + row) * stride;
                        apply_rope_sincos(
                            &mut k[off..off + stride],
                            kv_heads,
                            head_dim,
                            &cosv,
                            &sinv,
                        );
                    }
                }
            }
            KvStorage::F16 { k, v } => {
                v.copy_within(cut_end * stride..cur_len * stride, cut_start * stride);
                if active_shift.is_none() {
                    k.copy_within(cut_end * stride..cur_len * stride, cut_start * stride);
                } else {
                    let mut buf = vec![0.0f32; stride];
                    for row in 0..tail_len {
                        let src = (cut_end + row) * stride;
                        let dst = (cut_start + row) * stride;
                        for j in 0..stride {
                            buf[j] = f16_to_f32(k[src + j]);
                        }
                        apply_rope_sincos(&mut buf, kv_heads, head_dim, &cosv, &sinv);
                        for j in 0..stride {
                            k[dst + j] = f32_to_f16_trunc(clamp_f16(buf[j]));
                        }
                    }
                }
            }
            KvStorage::Q8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                let blocks = q8_row_scales(stride);
                v.copy_within(cut_end * stride..cur_len * stride, cut_start * stride);
                v_scales.copy_within(cut_end * blocks..cur_len * blocks, cut_start * blocks);
                if active_shift.is_none() {
                    k.copy_within(cut_end * stride..cur_len * stride, cut_start * stride);
                    k_scales.copy_within(cut_end * blocks..cur_len * blocks, cut_start * blocks);
                } else {
                    let mut buf = vec![0.0f32; stride];
                    for row in 0..tail_len {
                        let src = (cut_end + row) * stride;
                        let dst = (cut_start + row) * stride;
                        let src_s = (cut_end + row) * blocks;
                        let dst_s = (cut_start + row) * blocks;
                        for b in 0..blocks {
                            let scale = k_scales[src_s + b];
                            let lo = b * KV_Q8_BLOCK;
                            let hi = (lo + KV_Q8_BLOCK).min(stride);
                            for j in lo..hi {
                                buf[j] = f32::from(k[src + j]) * scale;
                            }
                        }
                        apply_rope_sincos(&mut buf, kv_heads, head_dim, &cosv, &sinv);
                        store_q8(
                            &buf,
                            &mut k[dst..dst + stride],
                            &mut k_scales[dst_s..dst_s + blocks],
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Copy a single stored row (`src_pos`) from `src` into `dst_pos` of `self`
    /// without dequantising or reallocating. Both caches must share `kv_stride`
    /// and storage dtype.
    pub fn copy_row_from(&mut self, dst_pos: usize, src: &Self, src_pos: usize) {
        debug_assert_eq!(self.kv_stride, src.kv_stride);
        debug_assert!(src_pos < src.cap);
        self.ensure_pos(dst_pos);
        let stride = self.kv_stride;
        let src_off = src_pos * stride;
        let dst_off = dst_pos * stride;
        match (&mut self.storage, &src.storage) {
            (KvStorage::F32 { k: dk, v: dv }, KvStorage::F32 { k: sk, v: sv }) => {
                dk[dst_off..dst_off + stride].copy_from_slice(&sk[src_off..src_off + stride]);
                dv[dst_off..dst_off + stride].copy_from_slice(&sv[src_off..src_off + stride]);
            }
            (KvStorage::F16 { k: dk, v: dv }, KvStorage::F16 { k: sk, v: sv }) => {
                dk[dst_off..dst_off + stride].copy_from_slice(&sk[src_off..src_off + stride]);
                dv[dst_off..dst_off + stride].copy_from_slice(&sv[src_off..src_off + stride]);
            }
            (
                KvStorage::Q8 {
                    k: dk,
                    v: dv,
                    k_scales: dks,
                    v_scales: dvs,
                },
                KvStorage::Q8 {
                    k: sk,
                    v: sv,
                    k_scales: sks,
                    v_scales: svs,
                },
            ) => {
                dk[dst_off..dst_off + stride].copy_from_slice(&sk[src_off..src_off + stride]);
                dv[dst_off..dst_off + stride].copy_from_slice(&sv[src_off..src_off + stride]);
                let blocks = q8_row_scales(stride);
                let src_s = src_pos * blocks;
                let dst_s = dst_pos * blocks;
                dks[dst_s..dst_s + blocks].copy_from_slice(&sks[src_s..src_s + blocks]);
                dvs[dst_s..dst_s + blocks].copy_from_slice(&svs[src_s..src_s + blocks]);
            }
            _ => unreachable!("AttnCache::copy_row_from requires matching dtypes"),
        }
    }

    /// Materialise the first `rows` cache rows (capped at `self.cap`) as f32
    /// key and value slices for attention kernels that only read f32.
    ///
    /// F32 storage returns a zero-copy view of the backing vectors. F16 and Q8
    /// decode into `k_buf` and `v_buf`, which the caller should reuse across
    /// layers to avoid reallocating. Q8 dequantization walks the per-block
    /// scales so a row width that isn't a multiple of `KV_Q8_BLOCK` still
    /// decodes cleanly without out-of-bounds access.
    pub fn materialize_f32<'a>(
        &'a self,
        rows: usize,
        k_buf: &'a mut Vec<f32>,
        v_buf: &'a mut Vec<f32>,
    ) -> (&'a [f32], &'a [f32]) {
        let stride = self.kv_stride;
        let n_rows = rows.min(self.cap);
        let elems = n_rows * stride;
        match &self.storage {
            KvStorage::F32 { k, v } => (&k[..elems], &v[..elems]),
            KvStorage::F16 { k, v } => {
                k_buf.resize(elems, 0.0);
                v_buf.resize(elems, 0.0);
                for (dst, &h) in k_buf[..elems].iter_mut().zip(&k[..elems]) {
                    *dst = f16_to_f32(h);
                }
                for (dst, &h) in v_buf[..elems].iter_mut().zip(&v[..elems]) {
                    *dst = f16_to_f32(h);
                }
                (&k_buf[..elems], &v_buf[..elems])
            }
            KvStorage::Q8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                let blocks = q8_row_scales(stride);
                k_buf.resize(elems, 0.0);
                v_buf.resize(elems, 0.0);
                for row in 0..n_rows {
                    let off = row * stride;
                    let slot = row * blocks;
                    for b in 0..blocks {
                        let lo = b * KV_Q8_BLOCK;
                        let hi = (lo + KV_Q8_BLOCK).min(stride);
                        let ks = k_scales[slot + b];
                        let vs = v_scales[slot + b];
                        for j in lo..hi {
                            k_buf[off + j] = f32::from(k[off + j]) * ks;
                            v_buf[off + j] = f32::from(v[off + j]) * vs;
                        }
                    }
                }
                (&k_buf[..elems], &v_buf[..elems])
            }
        }
    }

    pub fn k_f32(&self) -> Option<&[f32]> {
        match &self.storage {
            KvStorage::F32 { k, .. } => Some(k),
            _ => None,
        }
    }

    pub fn v_f32(&self) -> Option<&[f32]> {
        match &self.storage {
            KvStorage::F32 { v, .. } => Some(v),
            _ => None,
        }
    }

    pub fn k_f16(&self) -> Option<&[u16]> {
        match &self.storage {
            KvStorage::F16 { k, .. } => Some(k),
            _ => None,
        }
    }

    pub fn v_f16(&self) -> Option<&[u16]> {
        match &self.storage {
            KvStorage::F16 { v, .. } => Some(v),
            _ => None,
        }
    }

    /// The q8 key cache: `i8` values and the per-block scale row, laid out as
    /// `scales[pos * q8_row_scales(kv_stride) + block]`.
    pub fn k_q8(&self) -> Option<(&[i8], &[f32])> {
        match &self.storage {
            KvStorage::Q8 { k, k_scales, .. } => Some((k, k_scales)),
            _ => None,
        }
    }

    /// The q8 value cache, same layout as [`Self::k_q8`].
    pub fn v_q8(&self) -> Option<(&[i8], &[f32])> {
        match &self.storage {
            KvStorage::Q8 { v, v_scales, .. } => Some((v, v_scales)),
            _ => None,
        }
    }
}

/// Saturate to the f16 range before truncating.
///
/// [`f32_to_f16_trunc`] turns anything above 65504 into infinity, and an
/// infinite key or value is NaN once it reaches a softmax or an `inf * 0` in
/// the value accumulation. Saturation keeps an out-of-range activation finite
/// at the cost of one clamp.
fn clamp_f16(f: f32) -> f32 {
    f.clamp(-F16_MAX, F16_MAX)
}

/// The largest finite f16, `0x7BFF`.
const F16_MAX: f32 = 65504.0;

/// Convert `f32` to `f16` by truncating the mantissa.
///
/// The mantissa is shifted right by 13 with no rounding, f32 subnormals become
/// signed zero, and f16 overflow becomes infinity. NaN stays NaN with the quiet
/// bit set.
pub fn f32_to_f16_trunc(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;

    let (out_exp, out_mant) = match exp {
        0 => (0u16, 0u16),
        0xFF => {
            if mant != 0 {
                (0x1F, 0x200)
            } else {
                (0x1F, 0)
            }
        }
        _ => {
            let new_exp = exp - 127 + 15;
            if new_exp >= 31 {
                (0x1F, 0)
            } else if new_exp <= 0 {
                (0, 0)
            } else {
                (new_exp as u16, (mant >> 13) as u16)
            }
        }
    };
    (sign << 15) | (out_exp << 10) | out_mant
}

/// Per-block q8 quantization of one row: one absmax scale per
/// [`KV_Q8_BLOCK`]-element block, so an outlier block cannot flatten the
/// resolution of the rest of the row.
fn store_q8(src: &[f32], dst: &mut [i8], scales: &mut [f32]) {
    for ((src_block, dst_block), scale) in src
        .chunks(KV_Q8_BLOCK)
        .zip(dst.chunks_mut(KV_Q8_BLOCK))
        .zip(scales.iter_mut())
    {
        let mut max_abs = 0.0f32;
        for &v in src_block {
            let a = if v < 0.0 { -v } else { v };
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            *scale = 0.0;
            dst_block.fill(0);
            continue;
        }
        *scale = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        for (d, &v) in dst_block.iter_mut().zip(src_block) {
            let q = if v < 0.0 {
                (v * inv - 0.5) as i32
            } else {
                (v * inv + 0.5) as i32
            }
            .clamp(-127, 127);
            *d = q as i8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_copies_the_stored_rows_in_order() {
        let stride = 40; // more than one q8 block per row
        let row = |pos: usize, sign: f32| -> Vec<f32> {
            (0..stride)
                .map(|i| sign * ((pos * stride + i) as f32 * 0.37).sin() * (1.0 + pos as f32))
                .collect()
        };
        for dtype in [KvDtype::F32, KvDtype::F16, KvDtype::Q8] {
            let mut cache = AttnCache::new(dtype, stride, 16);
            cache.ensure_pos(9);
            for pos in 0..10 {
                cache.store(pos, &row(pos, 1.0), &row(pos, -1.0));
            }
            let picks = [7usize, 2, 9];
            let mut want = AttnCache::new(dtype, stride, 4);
            want.ensure_pos(picks.len() - 1);
            for (slot, &pos) in picks.iter().enumerate() {
                want.store(slot, &row(pos, 1.0), &row(pos, -1.0));
            }
            let mut got = AttnCache::new(dtype, stride, 4);
            cache.gather(&picks, &mut got).expect("gather");
            let rows = picks.len() * stride;
            let blocks = picks.len() * q8_row_scales(stride);
            match (&got.storage, &want.storage) {
                (KvStorage::F32 { k, v }, KvStorage::F32 { k: wk, v: wv }) => {
                    assert_eq!((&k[..rows], &v[..rows]), (&wk[..rows], &wv[..rows]));
                }
                (KvStorage::F16 { k, v }, KvStorage::F16 { k: wk, v: wv }) => {
                    assert_eq!((&k[..rows], &v[..rows]), (&wk[..rows], &wv[..rows]));
                }
                (
                    KvStorage::Q8 {
                        k,
                        v,
                        k_scales,
                        v_scales,
                    },
                    KvStorage::Q8 {
                        k: wk,
                        v: wv,
                        k_scales: wks,
                        v_scales: wvs,
                    },
                ) => {
                    assert_eq!((&k[..rows], &v[..rows]), (&wk[..rows], &wv[..rows]));
                    assert_eq!(&k_scales[..blocks], &wks[..blocks]);
                    assert_eq!(&v_scales[..blocks], &wvs[..blocks]);
                }
                _ => panic!("encoding changed"),
            }
            // A mismatched destination or an unstored row is refused.
            assert!(
                cache
                    .gather(&picks, &mut AttnCache::new(dtype, stride + 1, 4))
                    .is_err()
            );
            assert!(
                cache
                    .gather(&[300], &mut AttnCache::new(dtype, stride, 4))
                    .is_err()
            );
            assert!(
                cache
                    .gather(&[0; 5], &mut AttnCache::new(dtype, stride, 4))
                    .is_err()
            );
        }
    }

    #[test]
    fn half_truncates_not_rounds() {
        // 1/3 in f32 has mantissa 0x2AAAAB; truncating keeps the top 10 bits, 0x155.
        assert_eq!(f32_to_f16_trunc(1.0 / 3.0), 0x3555);
        // Nearest-even would round up to 0x3556.
        assert_ne!(f32_to_f16_trunc(1.0 / 3.0), 0x3556);
    }

    #[test]
    fn half_edge_values() {
        assert_eq!(f32_to_f16_trunc(0.0), 0x0000);
        assert_eq!(f32_to_f16_trunc(-0.0), 0x8000);
        assert_eq!(f32_to_f16_trunc(1.0), 0x3C00);
        assert_eq!(f32_to_f16_trunc(-2.0), 0xC000);
        // f32 subnormal flushes to signed zero.
        assert_eq!(f32_to_f16_trunc(f32::from_bits(1)), 0x0000);
        assert_eq!(f32_to_f16_trunc(-f32::from_bits(1)), 0x8000);
        // f16 overflow becomes infinity.
        assert_eq!(f32_to_f16_trunc(70000.0), 0x7C00);
        assert_eq!(f32_to_f16_trunc(-70000.0), 0xFC00);
        // NaN keeps sign and sets the quiet bit.
        assert_eq!(f32_to_f16_trunc(f32::NAN), 0x7E00);
        assert_eq!(f32_to_f16_trunc(-f32::NAN), 0xFE00);
    }

    #[test]
    fn cache_grows_in_pages_and_caps() {
        let mut c = AttnCache::new(KvDtype::F32, 4, 600);
        c.ensure_pos(0);
        assert_eq!(c.cap(), 256);
        assert_eq!(c.k_f32().unwrap().len(), 256 * 4);
        c.ensure_pos(300);
        assert_eq!(c.cap(), 512);
        c.ensure_pos(599);
        assert_eq!(c.cap(), 600);
        c.ensure_pos(599);
        assert_eq!(c.cap(), 600);
    }

    #[test]
    fn f16_store_saturates_instead_of_overflowing() {
        let mut c = AttnCache::new(KvDtype::F16, 2, 4);
        c.ensure_pos(0);
        c.store(0, &[70_000.0, -1.0e9], &[f32::INFINITY, 65_519.0]);
        let k = c.k_f16().unwrap();
        let v = c.v_f16().unwrap();
        // Anything above the f16 maximum stores as the maximum, not as an
        // infinity that turns a softmax into NaN.
        assert_eq!(&k[..2], &[0x7BFF, 0xFBFF]);
        assert_eq!(&v[..2], &[0x7BFF, 0x7BFF]);
        for &h in k.iter().chain(v.iter()).take(4) {
            assert_ne!(h & 0x7C00, 0x7C00, "stored an infinity: {h:#06x}");
        }
        // NaN is still NaN: the clamp does not invent a value for it.
        c.store(0, &[f32::NAN, 0.0], &[0.0, 0.0]);
        assert_eq!(c.k_f16().unwrap()[0], 0x7E00);
    }

    #[test]
    fn q8_rounds_half_away_from_zero_and_clamps() {
        let mut c = AttnCache::new(KvDtype::Q8, 4, 8);
        c.ensure_pos(0);
        c.store(0, &[1.0, -1.0, 0.5, -0.5], &[0.0, 0.0, 0.0, 0.0]);
        let (k, scales) = c.k_q8().unwrap();
        assert_eq!(scales[0], 1.0 / 127.0);
        assert_eq!(&k[..4], &[127, -127, 64, -64]);
    }

    #[test]
    fn q8_scales_are_per_block() {
        // Two blocks of 32: an outlier in the first must not cost the second
        // its resolution, which is the whole point of the layout.
        let mut c = AttnCache::new(KvDtype::Q8, 64, 4);
        c.ensure_pos(0);
        let mut k = vec![0.0f32; 64];
        k[0] = 100.0;
        k[1] = -50.0;
        k[32] = 0.1;
        k[33] = -0.05;
        c.store(0, &k, &vec![0.0f32; 64]);
        let (q, scales) = c.k_q8().unwrap();
        assert_eq!(scales[..2], [100.0 / 127.0, 0.1 / 127.0]);
        assert_eq!(&q[..2], &[127, -64]);
        // The second block still spans the full int8 range.
        assert_eq!(&q[32..34], &[127, -64]);
    }

    #[test]
    fn q8_scale_slots_follow_the_pages() {
        let mut c = AttnCache::new(KvDtype::Q8, 64, 600);
        c.ensure_pos(0);
        let (_, scales) = c.k_q8().unwrap();
        assert_eq!(scales.len(), 256 * 2);
        c.ensure_pos(300);
        assert_eq!(c.k_q8().unwrap().1.len(), 512 * 2);
        // A page of positions past the last block leaves the tail slot alone.
        c.ensure_pos(599);
        assert_eq!(c.k_q8().unwrap().1.len(), 600 * 2);
    }

    #[test]
    fn zero_vector_q8_gets_zero_scale() {
        let mut c = AttnCache::new(KvDtype::Q8, 3, 4);
        c.ensure_pos(0);
        c.store(0, &[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]);
        let (k, scales) = c.k_q8().unwrap();
        assert_eq!(scales[0], 0.0);
        assert_eq!(&k[..3], &[0, 0, 0]);
    }

    #[test]
    fn excise_with_rope_shift_matches_direct_rope_at_compacted_positions() {
        use mantle_ops::rope::apply_rope;
        let kv_heads = 2;
        let head_dim = 64;
        let stride = kv_heads * head_dim;
        // Partial RoPE (rotary_dim = 32 < head_dim = 64) + non-unit attention factor.
        let half = 16;
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / 10_000f64.powf((2 * i) as f64 / (2 * half) as f64))
            .collect();
        let attn_factor = 1.15f32;
        let cur_len = 24;
        let cut_start = 4;
        let cut_end = 16;
        let delta = (cut_end - cut_start) as isize;

        let raw_k = |pos: usize| -> Vec<f32> {
            (0..stride)
                .map(|j| ((pos * 31 + j * 17) as f32 * 0.13).sin() * 2.0)
                .collect()
        };
        let raw_v = |pos: usize| -> Vec<f32> {
            (0..stride)
                .map(|j| ((pos * 19 + j * 23) as f32 * 0.11).cos() * 1.5)
                .collect()
        };

        for (dtype, tol) in [
            (KvDtype::F32, 1e-5f32),
            (KvDtype::F16, 1e-2),
            (KvDtype::Q8, 5e-2),
        ] {
            let mut shifted = AttnCache::new(dtype, stride, 32);
            let mut unshifted = AttnCache::new(dtype, stride, 32);
            shifted.ensure_pos(cur_len - 1);
            unshifted.ensure_pos(cur_len - 1);
            for pos in 0..cur_len {
                let mut k = raw_k(pos);
                apply_rope(&mut k, kv_heads, head_dim, pos, &inv_freq, attn_factor);
                let v = raw_v(pos);
                shifted.store(pos, &k, &v);
                unshifted.store(pos, &k, &v);
            }
            shifted
                .excise(
                    cut_start,
                    cut_end,
                    cur_len,
                    Some(RopeShift {
                        kv_heads,
                        head_dim,
                        inv_freq: &inv_freq,
                        delta: -delta,
                    }),
                )
                .expect("shifted excise");
            unshifted
                .excise(cut_start, cut_end, cur_len, None)
                .expect("unshifted excise");

            let new_len = cur_len - (cut_end - cut_start);
            let decode_k = |cache: &AttnCache, row: usize| -> Vec<f32> {
                match dtype {
                    KvDtype::F32 => {
                        cache.k_f32().unwrap()[row * stride..(row + 1) * stride].to_vec()
                    }
                    KvDtype::F16 => cache.k_f16().unwrap()[row * stride..(row + 1) * stride]
                        .iter()
                        .map(|&h| f16_to_f32(h))
                        .collect(),
                    KvDtype::Q8 => {
                        let (q, sc) = cache.k_q8().unwrap();
                        let blocks = q8_row_scales(stride);
                        (0..stride)
                            .map(|j| {
                                f32::from(q[row * stride + j]) * sc[row * blocks + j / KV_Q8_BLOCK]
                            })
                            .collect()
                    }
                }
            };

            let mut max_err = 0.0f32;
            let mut wrong_form_err = 0.0f32;
            for dst_pos in cut_start..new_len {
                let orig_pos = dst_pos + (cut_end - cut_start);
                let mut want_k = raw_k(orig_pos);
                apply_rope(
                    &mut want_k,
                    kv_heads,
                    head_dim,
                    dst_pos,
                    &inv_freq,
                    attn_factor,
                );
                for (a, b) in decode_k(&shifted, dst_pos).iter().zip(&want_k) {
                    max_err = max_err.max((a - b).abs());
                }
                for (a, b) in decode_k(&unshifted, dst_pos).iter().zip(&want_k) {
                    wrong_form_err = wrong_form_err.max((a - b).abs());
                }
            }
            assert!(
                max_err <= tol,
                "dtype={dtype:?} max_err={max_err} > tol={tol} (wrong_form_err={wrong_form_err})"
            );
            assert!(
                wrong_form_err > 1.0,
                "dtype={dtype:?} unshifted wrong-form error too small: {wrong_form_err}"
            );
        }
    }
}
