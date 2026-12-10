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
use mantle_ops::attn::{KV_Q8_BLOCK, q8_row_scales};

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
}
