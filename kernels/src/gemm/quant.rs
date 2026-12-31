//! Batched quantized GEMM, packed 4-bit weight decoding, and repacked 8-row
//! micro-kernels.
//!
//! The fused micro-kernels (cached int8 2x2 and 2x4, unsigned packed 4-bit 2x2
//! and 2x4, and 8-row repacked 8x4/8x2/8x1) all compute the same value per
//! output: an exact int32 dot for each 32-element block, then, in block order,
//!
//! ```text
//! sum += f32(dot) * (w_scale * x_scale)
//! ```
//!
//! with one independent lane per output. Integer dots are exact, so the shared
//! AVX2/scalar block-dot folds the scales in that exact order.
//!
//! The activation rows are quantized with [`crate::gemm::quant_act`].
//! Interleaved copies of the activations (pair order for the packed kernels,
//! quad order plus scale/bias metadata for the repacked kernels) are built so
//! the micro-kernels can consume the interleaved weight layouts directly
//! instead of decoding nibbles per row.

use crate::gemm::layout::{
    BLOCK, Family, QuantLayout, decode_packed4_row, grouped_regions, is_packed4_dtype,
    packed4_row_scales, quant_layout,
};
use crate::gemm::quant_act::{
    QuantOutputs, quantize_activation_blocks, quantize_i8_pair_bias_blocks,
};
use crate::quant::{
    Aq4Weights, K6_BLOCK_BYTES, K6Weights, NQ4_BLOCK_BYTES, Nq4Weights, TcWeights, TqWeights,
    decode_k6_row, decode_nq4_row, decode_tc_row_q8, decode_tq_row, rht64_forward_into,
};
use crate::{cpu, parallel};
use mcf::{DType, TQ_SUPER_BYTES, bf16_to_f32, fp16_to_f32};
use rayon::prelude::*;

/// Load-time int8 cache, mirroring `core.QuantCache` (`Q`, `Scales`,
/// `BlocksPerRow`) restricted to the signed cache the batched kernels read.
#[derive(Clone, Copy, Debug)]
pub struct QuantCacheRef<'a> {
    pub q: &'a [i8],
    pub scales: &'a [f32],
    pub blocks_per_row: usize,
}

/// Load-time 8-row interleaved unsigned 4-bit repack, mirroring
/// `core.Packed4x8`. See [`build_packed4x8`] for the byte layout.
#[derive(Clone, Copy, Debug)]
pub struct Packed4x8Ref<'a> {
    pub data: &'a [u8],
    pub groups: usize,
    pub blocks_per_row: usize,
}

/// A quantized weight matrix plus the optional load-time caches `Mat` carries.
#[derive(Clone, Copy, Debug)]
pub struct QuantMat<'a> {
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    pub raw: &'a [u8],
    pub cache: Option<QuantCacheRef<'a>>,
    pub packed4x8: Option<Packed4x8Ref<'a>>,
}

fn cache_valid(w: &QuantMat<'_>, cache: &QuantCacheRef<'_>) -> bool {
    if cache.blocks_per_row == 0 || w.rows == 0 {
        return false;
    }
    if w.dtype.is_uq() {
        return false;
    }
    let blocks_per_row = w.cols.div_ceil(32);
    if blocks_per_row != cache.blocks_per_row {
        return false;
    }
    let Some(total_blocks) = w.rows.checked_mul(blocks_per_row) else {
        return false;
    };
    if cache.scales.len() < total_blocks {
        return false;
    }
    let Some(q_len) = total_blocks.checked_mul(32) else {
        return false;
    };
    cache.q.len() >= q_len
}

fn valid_cache<'a>(w: &QuantMat<'a>) -> Option<QuantCacheRef<'a>> {
    w.cache.filter(|c| cache_valid(w, c))
}

/// Per-block weight scales of an element-order int8 matrix, `[rows, blocks]`.
#[derive(Clone, Copy, Debug)]
enum BlockScales<'a> {
    /// The resident cache's widened scales.
    F32(&'a [f32]),
    /// Raw `q8` scales as stored on disk (IEEE half).
    F16(&'a [u16]),
}

/// An element-order int8 weight the signed micro-kernels can fold:
/// `q` is `[rows, blocks*32]`, `scales` is `[rows, blocks]`.
#[derive(Clone, Copy, Debug)]
struct Int8Weights<'a> {
    q: &'a [i8],
    scales: BlockScales<'a>,
}

impl Int8Weights<'_> {
    /// Row `i`'s scales as f32: borrowed for the cache, widened into `buf` for
    /// raw `q8`. The widening is exact, so both sources fold the same values.
    fn scale_row<'b>(&'b self, i: usize, blocks: usize, buf: &'b mut [f32]) -> &'b [f32] {
        match self.scales {
            BlockScales::F32(scales) => &scales[i * blocks..(i + 1) * blocks],
            BlockScales::F16(scales) => {
                let src = &scales[i * blocks..(i + 1) * blocks];
                for (dst, &bits) in buf[..blocks].iter_mut().zip(src) {
                    *dst = fp16_to_f32(bits);
                }
                &buf[..blocks]
            }
        }
    }
}

/// A raw `q8` payload viewed in place. The Q-family layout is `rows*blocks`
/// f16 scales, then `rows*blocks*32` int8 at `data_off`, which is the cache's
/// element order with half-width scales, so no copy is needed. `None` unless
/// the layout validates, every row is whole blocks, the scale region is
/// 2-byte aligned.
fn raw_q8<'a>(w: &QuantMat<'a>) -> Option<Int8Weights<'a>> {
    if w.dtype != DType::Q8 || !w.cols.is_multiple_of(32) {
        return None;
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len()).ok()?;
    if layout.family != Family::Q || layout.bits != 8 || layout.blocks_per_row * 32 != w.cols {
        return None;
    }
    let data = w
        .raw
        .get(layout.data_off..layout.data_off.checked_add(layout.data_bytes)?)?;
    let scale_bytes = w.raw.get(
        layout.scale_off
            ..layout
                .scale_off
                .checked_add(layout.scale_count.checked_mul(2)?)?,
    )?;
    if data.len() < w.rows * w.cols
        || scale_bytes.len() < w.rows * layout.blocks_per_row * 2
        || !(scale_bytes.as_ptr() as usize).is_multiple_of(2)
    {
        return None;
    }
    // SAFETY: every byte is a valid i8; the u16 view is whole elements, the
    // pointer was checked for 2-byte alignment, and both views borrow `w.raw`
    // immutably for its lifetime.
    let (q, scales) = unsafe {
        (
            std::slice::from_raw_parts(data.as_ptr().cast::<i8>(), data.len()),
            std::slice::from_raw_parts(scale_bytes.as_ptr().cast::<u16>(), scale_bytes.len() / 2),
        )
    };
    Some(Int8Weights {
        q,
        scales: BlockScales::F16(scales),
    })
}

/// Signed weight source for the cached-style micro-kernels: resident int8
/// cache, raw `q8` in place, or raw `k6`, `nq4` or `tq` decoded on the fly per row.
#[derive(Clone, Copy, Debug)]
enum SignedWeights<'a> {
    Int8(Int8Weights<'a>),
    K6(K6Weights<'a>),
    Nq4(Nq4Weights<'a>),
    Tq(TqWeights<'a>),
    Tc(TcWeights<'a>),
}

impl<'a> SignedWeights<'a> {
    fn row_slices<'b>(
        &'b self,
        i: usize,
        blocks: usize,
        qbuf: &'b mut [i8],
        sbuf: &'b mut [f32],
    ) -> (&'b [i8], &'b [f32]) {
        let row_len = blocks * BLOCK;
        match self {
            SignedWeights::Int8(w) => (
                &w.q[i * row_len..(i + 1) * row_len],
                w.scale_row(i, blocks, sbuf),
            ),
            decoded => {
                decoded.decode_row(i, blocks, &mut qbuf[..row_len], &mut sbuf[..blocks]);
                (&qbuf[..row_len], &sbuf[..blocks])
            }
        }
    }

    /// Decodes row `i` of a packed source into `q` and `s`. The int8 sources
    /// are read in place and never come here.
    fn decode_row(&self, i: usize, blocks: usize, q: &mut [i8], s: &mut [f32]) {
        match self {
            SignedWeights::Int8(_) => unreachable!("int8 weights are read in place"),
            SignedWeights::K6(w) => decode_k6_row(q, s, w, i, blocks),
            SignedWeights::Nq4(w) => decode_nq4_row(q, s, w, i, blocks),
            SignedWeights::Tq(w) => decode_tq_row(q, s, w, i, blocks),
            SignedWeights::Tc(w) => decode_tc_row_q8(q, s, w, i, blocks),
        }
    }
}

/// Raw `k6` payload viewed in place: `rows * blocks * 24` packed bytes,
/// `f16` super-scales (`1` per `8` blocks), and `u6` sub-scales (`1` per block).
fn raw_k6<'a>(w: &QuantMat<'a>) -> Option<K6Weights<'a>> {
    if w.dtype != DType::K6 || !w.cols.is_multiple_of(32) {
        return None;
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len()).ok()?;
    if layout.family != Family::K || layout.bits != 6 || layout.blocks_per_row * 32 != w.cols {
        return None;
    }
    let data = w
        .raw
        .get(layout.data_off..layout.data_off.checked_add(layout.data_bytes)?)?;
    let scale_bytes = w.raw.get(
        layout.scale_off
            ..layout
                .scale_off
                .checked_add(layout.scale_count.checked_mul(2)?)?,
    )?;
    let sub_scales = w
        .raw
        .get(layout.sub_scale_off..layout.sub_scale_off.checked_add(layout.sub_scale_count)?)?;
    let sbpr = layout.blocks_per_row.div_ceil(8);
    if data.len() < w.rows * layout.blocks_per_row * K6_BLOCK_BYTES
        || scale_bytes.len() < w.rows * sbpr * 2
        || sub_scales.len() < w.rows * layout.blocks_per_row
        || !(scale_bytes.as_ptr() as usize).is_multiple_of(2)
    {
        return None;
    }
    // SAFETY: `scale_bytes` is 2-byte aligned and all slices borrow `w.raw`
    // immutably.
    let super_scales = unsafe {
        std::slice::from_raw_parts(scale_bytes.as_ptr().cast::<u16>(), scale_bytes.len() / 2)
    };
    Some(K6Weights {
        data,
        super_scales,
        sub_scales,
        super_blocks_per_row: sbpr,
    })
}

fn signed_weights<'a>(w: &QuantMat<'a>) -> Option<SignedWeights<'a>> {
    int8_weights(w)
        .map(SignedWeights::Int8)
        .or_else(|| raw_k6(w).map(SignedWeights::K6))
        .or_else(|| raw_nq4(w).map(SignedWeights::Nq4))
        .or_else(|| raw_tq(w).map(SignedWeights::Tq))
        .or_else(|| raw_tc(w).map(SignedWeights::Tc))
}

/// Raw `tc*` payload viewed in place: bf16 group scales, then 16-byte (`tc2`)
/// or 24-byte (`tc3`) 64-weight trellis blocks.
fn raw_tc<'a>(w: &QuantMat<'a>) -> Option<TcWeights<'a>> {
    if !w.dtype.is_tc() || !w.cols.is_multiple_of(32) {
        return None;
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len()).ok()?;
    let blocks64_per_row = layout.blocks_per_row.div_ceil(2);
    if layout.family != Family::C || layout.blocks_per_row * BLOCK != w.cols {
        return None;
    }
    let bbytes = mcf::tc_block_bytes(layout.bits as u32);
    let regions = grouped_regions(w.raw, &layout, w.rows, blocks64_per_row * bbytes)?;
    Some(TcWeights {
        data: regions.data,
        scales: regions.scales,
        bits: layout.bits as u32,
        blocks64_per_row,
        groups_per_row: regions.groups_per_row,
        blocks_per_group: regions.blocks_per_group,
    })
}

/// Raw `tq-*` payload viewed in place: bf16 group scales, then 52-byte
/// super-blocks of 256 ternary digits. `None` unless the layout validates and
/// the regions cover every row.
fn raw_tq<'a>(w: &QuantMat<'a>) -> Option<TqWeights<'a>> {
    if !w.dtype.is_tq() || !w.cols.is_multiple_of(32) {
        return None;
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len()).ok()?;
    let supers_per_row = layout.blocks_per_row.div_ceil(8);
    if layout.family != Family::T || layout.blocks_per_row * BLOCK != w.cols {
        return None;
    }
    let regions = grouped_regions(w.raw, &layout, w.rows, supers_per_row * TQ_SUPER_BYTES)?;
    Some(TqWeights {
        data: regions.data,
        scales: regions.scales,
        groups_per_row: regions.groups_per_row,
        blocks_per_group: regions.blocks_per_group,
        supers_per_row,
    })
}

fn raw_aq4<'a>(w: &QuantMat<'a>) -> Option<Aq4Weights<'a>> {
    if !w.dtype.is_aq() || !w.cols.is_multiple_of(BLOCK) {
        return None;
    }
    let layout = mcf::aq_payload_layout_for(&[w.rows as u64, w.cols as u64], w.dtype).ok()?;
    Aq4Weights::from_payload(w.raw, &layout)
}

/// Raw `nq4-*` payload viewed in place: the gq4 layout, bf16 group scales
/// then 16 index bytes per block. `None` unless the layout validates and the
/// regions cover every row.
fn raw_nq4<'a>(w: &QuantMat<'a>) -> Option<Nq4Weights<'a>> {
    if !w.dtype.is_nq() || !w.cols.is_multiple_of(32) {
        return None;
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len()).ok()?;
    if layout.family != Family::N || layout.blocks_per_row * BLOCK != w.cols {
        return None;
    }
    let regions = grouped_regions(
        w.raw,
        &layout,
        w.rows,
        layout.blocks_per_row * NQ4_BLOCK_BYTES,
    )?;
    Some(Nq4Weights {
        data: regions.data,
        scales: regions.scales,
        groups_per_row: regions.groups_per_row,
        blocks_per_group: regions.blocks_per_group,
    })
}

/// The element-order int8 source of `w`: the resident cache when it is
/// valid, otherwise a raw `q8` payload read from the mapping.
fn int8_weights<'a>(w: &QuantMat<'a>) -> Option<Int8Weights<'a>> {
    valid_cache(w)
        .map(|cache| Int8Weights {
            q: cache.q,
            scales: BlockScales::F32(cache.scales),
        })
        .or_else(|| raw_q8(w))
}

/// An int8 cache rebuilt from a raw payload, mirroring `BuildQuantCache` for
/// the signed q*/k*/gq* families. UQ codebook payloads have no int8 cache and
/// are rejected, exactly as `canBatchQuant` rejects them.
#[derive(Clone, Debug)]
pub struct BuiltQuantCache {
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
    pub blocks_per_row: usize,
}

/// Rebuilds the int8 cache from `w.raw`.
pub fn build_quant_cache(w: &QuantMat<'_>) -> Result<BuiltQuantCache, String> {
    if w.raw.is_empty() {
        return Err("quant cache: missing raw payload".into());
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len())?;
    let total_blocks = w
        .rows
        .checked_mul(layout.blocks_per_row)
        .ok_or_else(|| "quant cache: payload too large".to_string())?;
    let mut q = vec![0i8; total_blocks * BLOCK];
    let mut scales = vec![0.0f32; total_blocks];
    let scale_bytes = layout.scale_count * 2;
    let scales_raw = w
        .raw
        .get(layout.scale_off..layout.scale_off + scale_bytes)
        .ok_or_else(|| "quant cache: scale region out of range".to_string())?;
    let data = w
        .raw
        .get(layout.data_off..layout.data_off + layout.data_bytes)
        .ok_or_else(|| "quant cache: data region out of range".to_string())?;
    let u16_at = |raw: &[u8], idx: usize| -> u16 {
        let off = idx * 2;
        let lo = raw.get(off).copied().unwrap_or(0) as u16;
        let hi = raw.get(off + 1).copied().unwrap_or(0) as u16;
        lo | (hi << 8)
    };
    match layout.family {
        crate::gemm::layout::Family::Q => {
            for b in 0..total_blocks {
                let scale = fp16_to_f32(u16_at(scales_raw, b));
                scales[b] = scale;
                if scale == 0.0 {
                    continue;
                }
                let src = &data[b * layout.block_data_bytes..(b + 1) * layout.block_data_bytes];
                decode_block(&mut q[b * BLOCK..(b + 1) * BLOCK], src, layout.bits);
            }
        }
        crate::gemm::layout::Family::K => {
            let sub_raw = w
                .raw
                .get(layout.sub_scale_off..layout.sub_scale_off + layout.sub_scale_count)
                .ok_or_else(|| "quant cache: sub-scale region out of range".to_string())?;
            let super_blocks_per_row = layout.blocks_per_row.div_ceil(8);
            for r in 0..w.rows {
                for b in 0..layout.blocks_per_row {
                    let block = r * layout.blocks_per_row + b;
                    let super_scale =
                        fp16_to_f32(u16_at(scales_raw, r * super_blocks_per_row + b / 8));
                    let u6 = sub_raw.get(block).copied().unwrap_or(0) & 0x3F;
                    if super_scale == 0.0 || u6 == 0 {
                        continue;
                    }
                    scales[block] = super_scale * (f32::from(u6) / 32.0);
                    let src = &data
                        [block * layout.block_data_bytes..(block + 1) * layout.block_data_bytes];
                    decode_block(&mut q[block * BLOCK..(block + 1) * BLOCK], src, layout.bits);
                }
            }
        }
        crate::gemm::layout::Family::N | crate::gemm::layout::Family::T => {
            let bpr = layout.blocks_per_row;
            for r in 0..w.rows {
                crate::gemm::layout::packed4_row_scales(
                    &layout,
                    w.raw,
                    r,
                    &mut scales[r * bpr..(r + 1) * bpr],
                );
                crate::gemm::layout::decode_row_codes(
                    &layout,
                    w.raw,
                    r,
                    &mut q[r * bpr * BLOCK..(r + 1) * bpr * BLOCK],
                )?;
            }
        }
        crate::gemm::layout::Family::C => {
            return Err("quant cache: tc* decodes in RHT-64 basis on the fly".into());
        }
        crate::gemm::layout::Family::A => {
            return Err("quant cache: aq4* decodes on the fly".into());
        }
        crate::gemm::layout::Family::G => {
            for r in 0..w.rows {
                for b in 0..layout.blocks_per_row {
                    let block = r * layout.blocks_per_row + b;
                    let group = b * 32 / layout.group;
                    let scale = bf16_to_f32(u16_at(scales_raw, r * layout.groups_per_row + group));
                    scales[block] = scale;
                    if scale == 0.0 {
                        continue;
                    }
                    let src = &data
                        [block * layout.block_data_bytes..(block + 1) * layout.block_data_bytes];
                    decode_block(&mut q[block * BLOCK..(block + 1) * BLOCK], src, layout.bits);
                }
            }
        }
    }
    Ok(BuiltQuantCache {
        q,
        scales,
        blocks_per_row: layout.blocks_per_row,
    })
}

fn decode_block(dst: &mut [i8], src: &[u8], bits: usize) {
    match bits {
        8 => {
            for (slot, &byte) in dst.iter_mut().zip(src) {
                *slot = byte as i8;
            }
        }
        4 => {
            for i in 0..16 {
                let byte = src.get(i).copied().unwrap_or(0);
                let lo = (byte & 0x0F) as i8;
                let hi = ((byte >> 4) & 0x0F) as i8;
                dst[2 * i] = (lo << 4) >> 4;
                dst[2 * i + 1] = (hi << 4) >> 4;
            }
        }
        _ => {
            let mut bit = 0usize;
            for slot in dst.iter_mut().take(BLOCK) {
                let mut value = 0u8;
                for k in 0..bits {
                    let byte = src.get(bit >> 3).copied().unwrap_or(0);
                    if (byte >> (bit & 7)) & 1 == 1 {
                        value |= 1 << k;
                    }
                    bit += 1;
                }
                let shift = 8 - bits;
                *slot = ((value << shift) as i8) >> shift;
            }
        }
    }
}

/// An 8-row interleaved unsigned 4-bit repack rebuilt from `w.raw`, mirroring
/// `simd.BuildPacked4x8` byte for byte.
#[derive(Clone, Debug)]
pub struct BuiltPacked4x8 {
    pub data: Vec<u8>,
    pub groups: usize,
    pub blocks_per_row: usize,
}

/// Repacks a packed 4-bit payload (`q4`, `k4`, `gq*4`) into 8-row interleaved
/// groups of unsigned `[0, 15]` nibbles (`w + 8`), exactly as
/// `BuildPacked4x8` does.
///
/// For group `g` (rows `8g..8g+7`) and block `b`, the output holds 128 bytes
/// in four 32-byte chunks `s = 0..3`. Within chunk `s` byte `j*4 + t` (`j` in
/// `0..8`, `t` in `0..4`) stores the low nibble of column `32b + 8s + t` and
/// the high nibble of column `32b + 8s + 4 + t`, both biased by `+8`.
pub fn build_packed4x8(w: &QuantMat<'_>) -> Result<BuiltPacked4x8, String> {
    if w.raw.is_empty() {
        return Err("repack4x8: missing raw payload".into());
    }
    if !is_packed4_dtype(w.dtype) {
        return Err("repack4x8: unsupported dtype".into());
    }
    if w.rows < 8 || w.cols == 0 || !w.cols.is_multiple_of(32) {
        return Err("repack4x8: shape requires R>=8 and C%32==0".into());
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len())?;
    let bpr = layout.blocks_per_row;
    let groups = w.rows / 8;
    let data_len = groups
        .checked_mul(bpr)
        .ok_or_else(|| "repack4x8: size overflow".to_string())?;
    let data_bytes = data_len
        .checked_mul(128)
        .ok_or_else(|| "repack4x8: byte size overflow".to_string())?;
    let data_end = layout
        .data_off
        .checked_add(layout.data_bytes)
        .ok_or_else(|| "repack4x8: data region overflow".to_string())?;
    let src = &w.raw[layout.data_off..data_end];
    let mut dst = vec![0u8; data_bytes];
    for g in 0..groups {
        for b in 0..bpr {
            let out_blk = &mut dst[(g * bpr + b) * 128..(g * bpr + b + 1) * 128];
            for j in 0..8 {
                let in_start = ((g * 8 + j) * bpr + b) * 16;
                let in_blk = &src[in_start..in_start + 16];
                for s in 0..4 {
                    let (b0, b1, b2, b3) = (
                        in_blk[4 * s],
                        in_blk[4 * s + 1],
                        in_blk[4 * s + 2],
                        in_blk[4 * s + 3],
                    );
                    let u0 = (b0 & 0x0F) ^ 8;
                    let u1 = (b0 >> 4) ^ 8;
                    let u2 = (b1 & 0x0F) ^ 8;
                    let u3 = (b1 >> 4) ^ 8;
                    let u4 = (b2 & 0x0F) ^ 8;
                    let u5 = (b2 >> 4) ^ 8;
                    let u6 = (b3 & 0x0F) ^ 8;
                    let u7 = (b3 >> 4) ^ 8;
                    let out = &mut out_blk[s * 32 + j * 4..s * 32 + j * 4 + 4];
                    out[0] = u0 | (u4 << 4);
                    out[1] = u1 | (u5 << 4);
                    out[2] = u2 | (u6 << 4);
                    out[3] = u3 | (u7 << 4);
                }
            }
        }
    }
    Ok(BuiltPacked4x8 {
        data: dst,
        groups,
        blocks_per_row: bpr,
    })
}

/// A `k4` payload laid out block-major for a GPU kernel: the same nibble bytes
/// and scales, restrided so every row's 16 packed bytes for one block sit next
/// to each other and a workgroup of rows reads one contiguous run per block.
#[derive(Clone, Debug)]
pub struct BuiltPacked4BlockMajor {
    /// `[block][row][16]` packed signed nibbles, rows in matrix order.
    pub data: Vec<u8>,
    /// `[block][row]` sub-scale as the `u6` value widened to f32, which is
    /// exact and keeps every buffer word-aligned for the kernel.
    pub subs: Vec<f32>,
    /// `[superblock][row]` super-scale, already divided by 32 as the kernels do.
    pub supers: Vec<f32>,
    pub rows: usize,
    pub blocks_per_row: usize,
}

/// Repacks a `k4` payload into [`BuiltPacked4BlockMajor`].
///
/// Nothing is decoded: the nibble and sub-scale bytes are copied and only their
/// strides change, so a kernel folding this layout folds exactly the values,
/// and in exactly the block order, that `matvec_packed4` folds.
pub fn build_packed4_block_major(w: &QuantMat<'_>) -> Result<BuiltPacked4BlockMajor, String> {
    if w.dtype != DType::K4 {
        return Err(
            "repack block-major: k4 only, the other packed dtypes have no sub-scales".into(),
        );
    }
    if w.cols == 0 || !w.cols.is_multiple_of(32) {
        return Err("repack block-major: columns must be whole 32-element blocks".into());
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len())?;
    if layout.family != Family::K {
        return Err("repack block-major: payload is not a k-family layout".into());
    }
    let blocks = layout.blocks_per_row;
    let sbpr = blocks.div_ceil(8);
    let rows = w.rows;
    let data_bytes = rows
        .checked_mul(blocks)
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| "repack block-major: data size overflow".to_string())?;
    let scales_end = layout
        .scale_off
        .checked_add(layout.scale_count.checked_mul(2).ok_or("overflow")?)
        .ok_or("overflow")?;
    let subs_end = layout
        .sub_scale_off
        .checked_add(layout.sub_scale_count)
        .ok_or("overflow")?;
    let src_data = w
        .raw
        .get(layout.data_off..layout.data_off.saturating_add(layout.data_bytes))
        .ok_or("repack block-major: data region out of bounds")?;
    let src_scales = w
        .raw
        .get(layout.scale_off..scales_end)
        .ok_or("repack block-major: scale region out of bounds")?;
    let src_subs = w
        .raw
        .get(layout.sub_scale_off..subs_end)
        .ok_or("repack block-major: sub-scale region out of bounds")?;
    if src_data.len() < data_bytes
        || src_subs.len() < rows * blocks
        || src_scales.len() < rows * sbpr * 2
    {
        return Err("repack block-major: payload shorter than the shape needs".into());
    }

    let mut data = vec![0u8; data_bytes];
    for b in 0..blocks {
        for r in 0..rows {
            let src = (r * blocks + b) * 16;
            let dst = (b * rows + r) * 16;
            data[dst..dst + 16].copy_from_slice(&src_data[src..src + 16]);
        }
    }
    let mut subs = vec![0.0f32; rows * blocks];
    for b in 0..blocks {
        for r in 0..rows {
            subs[b * rows + r] = f32::from(src_subs[r * blocks + b] & 0x3F);
        }
    }
    let mut supers = vec![0.0f32; rows * sbpr];
    for sb in 0..sbpr {
        for r in 0..rows {
            let off = (r * sbpr + sb) * 2;
            let bits = u16::from_le_bytes([src_scales[off], src_scales[off + 1]]);
            supers[sb * rows + r] = fp16_to_f32(bits) * (1.0 / 32.0);
        }
    }
    Ok(BuiltPacked4BlockMajor {
        data,
        subs,
        supers,
        rows,
        blocks_per_row: blocks,
    })
}

fn packed4x8_valid(w: &QuantMat<'_>, p: &Packed4x8Ref<'_>) -> bool {
    if p.groups == 0 || p.blocks_per_row == 0 || w.rows == 0 || w.cols == 0 {
        return false;
    }
    if !w.cols.is_multiple_of(32) || w.cols / 32 != p.blocks_per_row {
        return false;
    }
    if w.rows / 8 != p.groups {
        return false;
    }
    let Some(want) = p.groups.checked_mul(p.blocks_per_row) else {
        return false;
    };
    let Some(want_bytes) = want.checked_mul(128) else {
        return false;
    };
    p.data.len() >= want_bytes
}

fn valid_packed4x8<'a>(w: &QuantMat<'a>) -> Option<Packed4x8Ref<'a>> {
    w.packed4x8.filter(|p| packed4x8_valid(w, p))
}

/// `canBatchQuant`: the host ISA and the weight layout the batched kernel
/// needs. Also guarantees `w.cols % 32 == 0`; wide projections chunk token rows
/// inside [`matmat_quant_impl`] to keep activation-table scratch bounded.
pub fn can_batch_quant(w: &QuantMat<'_>) -> bool {
    let f = cpu::features();
    if !(f.avx2 || f.neon)
        || w.raw.is_empty()
        || !w.dtype.requires_aligned64()
        || w.dtype.is_uq()
        || !w.cols.is_multiple_of(32)
    {
        return false;
    }
    if w.cache.is_none() && (can_nq4_prequant(w) || can_aq4_prequant(w)) {
        return true;
    }
    if signed_weights(w).is_some() {
        return f.avx2;
    }
    is_packed4_dtype(w.dtype)
}

/// Transient byte ceiling for the per-call activation tables built by
/// [`matmat_quant_impl`] and [`matmat_quant_rows_serial`]. Worst-case repacked
/// tables take 80 bytes per `(row, block)`: `q32` 32, `quad_act` 32,
/// `quad_meta` 8, `bias` 4 and `scales` 4.
const ACTIVATION_TABLE_BUDGET_BYTES: usize = 32 << 20;
const WORST_CASE_TABLE_BYTES_PER_BLOCK: usize = 80;

fn activation_table_chunk_rows(blocks: usize) -> usize {
    let per_row = blocks
        .saturating_mul(WORST_CASE_TABLE_BYTES_PER_BLOCK)
        .max(1);
    (ACTIVATION_TABLE_BUDGET_BYTES / per_row).max(1)
}

/// Quantized activation rows in element order: `q8` is `[n, blocks*32]` and
/// `scales` is `[n, blocks]`.
pub struct QuantRows {
    pub n: usize,
    pub blocks: usize,
    pub q8: Vec<i8>,
    pub scales: Vec<f32>,
}

/// Which interleaved activation tables a weight layout reads.
#[derive(Clone, Copy, Default)]
struct Needs {
    /// Element-order int8 (`q8`) for the cached signed micro-kernels.
    normal: bool,
    /// Pair-order int8, bias and quad scales for the packed unsigned kernels.
    packed: bool,
    /// Packed int32 and quad/pair metadata for the repacked 8-row kernels.
    repacked: bool,
    /// Block-64 RHT forward transform on activation rows before quantizing (`tc*`).
    rht64: bool,
}

impl Needs {
    fn for_weight(w: &QuantMat<'_>) -> Self {
        if signed_weights(w).is_some() {
            return Self {
                normal: true,
                rht64: w.dtype.is_tc(),
                ..Self::default()
            };
        }
        if is_packed4_dtype(w.dtype) {
            if valid_packed4x8(w).is_some() {
                // A repacked weight still needs the packed tables for any
                // trailing R % 8 rows.
                Self {
                    packed: !w.rows.is_multiple_of(8),
                    repacked: true,
                    ..Self::default()
                }
            } else {
                Self {
                    packed: true,
                    ..Self::default()
                }
            }
        } else {
            // Unreachable after `can_batch_quant`; keep the cached layout so a
            // future non-AVX2 caller has something to compute with.
            Self {
                normal: true,
                ..Self::default()
            }
        }
    }
}

/// Quantized activation tables read by the batched quantized kernels.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct ActivationTables {
    rows: QuantRows,
    q8_pair: Vec<i8>,
    q32: Vec<i32>,
    bias: Vec<i32>,
    quad_scales: Vec<f32>,
    quad_bias: Vec<i32>,
    tail_pair_scales: Vec<f32>,
    tail_pair_bias: Vec<i32>,
    quad_act: Vec<i32>,
    quad_meta: Vec<u32>,
    tail_pair_act: Vec<i32>,
    tail_pair_meta: Vec<u32>,
    odd_row_meta: Vec<u32>,
}

/// Fills the 8-wide quad scale and bias vectors of 4-row group `qi`.
fn fill_quad_scale_bias(
    qs: &mut [f32],
    qb: &mut [i32],
    scales: &[f32],
    bias: &[i32],
    qi: usize,
    blocks: usize,
) {
    let r0 = 4 * qi;
    for b in 0..blocks {
        let s0 = scales[r0 * blocks + b];
        let s1 = scales[(r0 + 1) * blocks + b];
        let s2 = scales[(r0 + 2) * blocks + b];
        let s3 = scales[(r0 + 3) * blocks + b];
        let base = b * 8;
        qs[base..base + 8].copy_from_slice(&[s0, s1, s0, s1, s2, s3, s2, s3]);
        let b0 = bias[r0 * blocks + b];
        let b1 = bias[(r0 + 1) * blocks + b];
        let b2 = bias[(r0 + 2) * blocks + b];
        let b3 = bias[(r0 + 3) * blocks + b];
        qb[base..base + 8].copy_from_slice(&[b0, b1, b0, b1, b2, b3, b2, b3]);
    }
}

/// Fills the 32-wide quad activation and 8-wide metadata vectors of 4-row
/// group `qi` for the repacked kernels.
fn fill_quad_act(
    act: &mut [i32],
    meta: &mut [u32],
    q32: &[i32],
    scales: &[f32],
    bias: &[i32],
    qi: usize,
    blocks: usize,
) {
    let r0 = 4 * qi;
    for b in 0..blocks {
        let base = b * 32;
        for k in 0..8 {
            for j in 0..4 {
                act[base + 4 * k + j] = q32[(r0 + j) * blocks * 8 + b * 8 + k];
            }
        }
        let mbase = b * 8;
        for j in 0..4 {
            meta[mbase + j] = scales[(r0 + j) * blocks + b].to_bits();
            meta[mbase + 4 + j] = bias[(r0 + j) * blocks + b] as u32;
        }
    }
}

impl ActivationTables {
    fn build(x: &[f32], n: usize, blocks: usize, needs: Needs, parallel: bool) -> Self {
        let cols = blocks * BLOCK;
        let mut q8 = if needs.normal {
            vec![0i8; n * cols]
        } else {
            Vec::new()
        };
        let mut q8_pair = if needs.packed {
            vec![0i8; n * cols]
        } else {
            Vec::new()
        };
        let mut q32 = if needs.repacked {
            vec![0i32; n * blocks * 8]
        } else {
            Vec::new()
        };
        let mut scales = vec![0.0f32; n * blocks];
        let mut bias = if needs.packed || needs.repacked {
            vec![0i32; n * blocks]
        } else {
            Vec::new()
        };

        if parallel {
            // One row is one `quantize_activation_blocks` call whichever task
            // takes it, so the bytes do not depend on the split.
            let xrows = &x[..n * cols];
            if needs.normal && needs.rht64 {
                xrows
                    .par_chunks(cols)
                    .zip(q8.par_chunks_mut(cols))
                    .zip(scales.par_chunks_mut(blocks))
                    .for_each_init(
                        || vec![0.0f32; cols],
                        |rht_buf, ((row, q8_row), s_row)| {
                            rht64_forward_into(rht_buf, row, cols);
                            quantize_activation_blocks(
                                rht_buf,
                                blocks,
                                s_row,
                                QuantOutputs {
                                    q8: Some(q8_row),
                                    ..Default::default()
                                },
                            );
                        },
                    );
            } else if needs.normal {
                xrows
                    .par_chunks(cols)
                    .zip(q8.par_chunks_mut(cols))
                    .zip(scales.par_chunks_mut(blocks))
                    .for_each(|((row, q8_row), s_row)| {
                        quantize_activation_blocks(
                            row,
                            blocks,
                            s_row,
                            QuantOutputs {
                                q8: Some(q8_row),
                                ..Default::default()
                            },
                        );
                    });
            } else if needs.packed && needs.repacked {
                xrows
                    .par_chunks(cols)
                    .zip(q8_pair.par_chunks_mut(cols))
                    .zip(q32.par_chunks_mut(blocks * 8))
                    .zip(scales.par_chunks_mut(blocks))
                    .zip(bias.par_chunks_mut(blocks))
                    .for_each(|((((row, qp_row), q32_row), s_row), b_row)| {
                        quantize_activation_blocks(
                            row,
                            blocks,
                            s_row,
                            QuantOutputs {
                                q8_pair: Some(qp_row),
                                q32: Some(q32_row),
                                bias: Some(b_row),
                                ..Default::default()
                            },
                        );
                    });
            } else if needs.packed {
                xrows
                    .par_chunks(cols)
                    .zip(q8_pair.par_chunks_mut(cols))
                    .zip(scales.par_chunks_mut(blocks))
                    .zip(bias.par_chunks_mut(blocks))
                    .for_each(|(((row, qp_row), s_row), b_row)| {
                        quantize_activation_blocks(
                            row,
                            blocks,
                            s_row,
                            QuantOutputs {
                                q8_pair: Some(qp_row),
                                bias: Some(b_row),
                                ..Default::default()
                            },
                        );
                    });
            } else if needs.repacked {
                xrows
                    .par_chunks(cols)
                    .zip(q32.par_chunks_mut(blocks * 8))
                    .zip(scales.par_chunks_mut(blocks))
                    .zip(bias.par_chunks_mut(blocks))
                    .for_each(|(((row, q32_row), s_row), b_row)| {
                        quantize_activation_blocks(
                            row,
                            blocks,
                            s_row,
                            QuantOutputs {
                                q32: Some(q32_row),
                                bias: Some(b_row),
                                ..Default::default()
                            },
                        );
                    });
            } else {
                xrows
                    .par_chunks(cols)
                    .zip(scales.par_chunks_mut(blocks))
                    .for_each(|(row, s_row)| {
                        quantize_activation_blocks(row, blocks, s_row, QuantOutputs::default());
                    });
            }
        } else {
            let mut rht_buf = if needs.rht64 {
                vec![0.0f32; cols]
            } else {
                Vec::new()
            };
            for r in 0..n {
                let row = if needs.rht64 {
                    rht64_forward_into(&mut rht_buf, &x[r * cols..(r + 1) * cols], cols);
                    rht_buf.as_slice()
                } else {
                    &x[r * cols..(r + 1) * cols]
                };
                let q8_row = if needs.normal {
                    Some(&mut q8[r * cols..(r + 1) * cols])
                } else {
                    None
                };
                let q8_pair_row = if needs.packed {
                    Some(&mut q8_pair[r * cols..(r + 1) * cols])
                } else {
                    None
                };
                let q32_row = if needs.repacked {
                    Some(&mut q32[r * blocks * 8..(r + 1) * blocks * 8])
                } else {
                    None
                };
                let bias_row = if needs.packed || needs.repacked {
                    Some(&mut bias[r * blocks..(r + 1) * blocks])
                } else {
                    None
                };
                quantize_activation_blocks(
                    row,
                    blocks,
                    &mut scales[r * blocks..(r + 1) * blocks],
                    QuantOutputs {
                        q8: q8_row,
                        q32: q32_row,
                        q8_pair: q8_pair_row,
                        bias: bias_row,
                        ..Default::default()
                    },
                );
            }
        }

        let groups4 = n / 4;
        let mut quad_scales = Vec::new();
        let mut quad_bias = Vec::new();
        let mut tail_pair_scales = Vec::new();
        let mut tail_pair_bias = Vec::new();
        if needs.packed {
            quad_scales = vec![0.0f32; groups4 * blocks * 8];
            quad_bias = vec![0i32; groups4 * blocks * 8];
            if parallel {
                quad_scales
                    .par_chunks_mut(blocks * 8)
                    .zip(quad_bias.par_chunks_mut(blocks * 8))
                    .enumerate()
                    .for_each(|(qi, (qs, qb))| {
                        fill_quad_scale_bias(qs, qb, &scales, &bias, qi, blocks);
                    });
            } else {
                for qi in 0..groups4 {
                    let base = qi * blocks * 8;
                    fill_quad_scale_bias(
                        &mut quad_scales[base..base + blocks * 8],
                        &mut quad_bias[base..base + blocks * 8],
                        &scales,
                        &bias,
                        qi,
                        blocks,
                    );
                }
            }
            if n % 4 >= 2 {
                let r0 = 4 * groups4;
                tail_pair_scales = vec![0.0f32; blocks * 4];
                tail_pair_bias = vec![0i32; blocks * 4];
                for b in 0..blocks {
                    let s0 = scales[r0 * blocks + b];
                    let s1 = scales[(r0 + 1) * blocks + b];
                    let base = b * 4;
                    tail_pair_scales[base..base + 4].copy_from_slice(&[s0, s1, s0, s1]);
                    let b0 = bias[r0 * blocks + b];
                    let b1 = bias[(r0 + 1) * blocks + b];
                    tail_pair_bias[base..base + 4].copy_from_slice(&[b0, b1, b0, b1]);
                }
            }
        }

        let mut quad_act = Vec::new();
        let mut quad_meta = Vec::new();
        let mut tail_pair_act = Vec::new();
        let mut tail_pair_meta = Vec::new();
        let mut odd_row_meta = Vec::new();
        if needs.repacked {
            quad_act = vec![0i32; groups4 * blocks * 32];
            quad_meta = vec![0u32; groups4 * blocks * 8];
            if parallel {
                quad_act
                    .par_chunks_mut(blocks * 32)
                    .zip(quad_meta.par_chunks_mut(blocks * 8))
                    .enumerate()
                    .for_each(|(qi, (act, meta))| {
                        fill_quad_act(act, meta, &q32, &scales, &bias, qi, blocks);
                    });
            } else {
                for qi in 0..groups4 {
                    let base = qi * blocks * 32;
                    let mbase = qi * blocks * 8;
                    fill_quad_act(
                        &mut quad_act[base..base + blocks * 32],
                        &mut quad_meta[mbase..mbase + blocks * 8],
                        &q32,
                        &scales,
                        &bias,
                        qi,
                        blocks,
                    );
                }
            }
            let r0 = 4 * groups4;
            if n % 4 >= 2 {
                tail_pair_act = vec![0i32; blocks * 16];
                tail_pair_meta = vec![0u32; blocks * 8];
                for b in 0..blocks {
                    for k in 0..8 {
                        for j in 0..2 {
                            tail_pair_act[b * 16 + 2 * k + j] =
                                q32[(r0 + j) * blocks * 8 + b * 8 + k];
                        }
                    }
                    for j in 0..2 {
                        tail_pair_meta[b * 8 + j] = scales[(r0 + j) * blocks + b].to_bits();
                        tail_pair_meta[b * 8 + 4 + j] = bias[(r0 + j) * blocks + b] as u32;
                    }
                }
            }
            let r = r0 + if n % 4 >= 2 { 2 } else { 0 };
            if r < n {
                odd_row_meta = vec![0u32; blocks * 8];
                for b in 0..blocks {
                    odd_row_meta[b * 8] = scales[r * blocks + b].to_bits();
                    odd_row_meta[b * 8 + 4] = bias[r * blocks + b] as u32;
                }
            }
        }

        Self {
            rows: QuantRows {
                n,
                blocks,
                q8,
                scales,
            },
            q8_pair,
            q32,
            bias,
            quad_scales,
            quad_bias,
            tail_pair_scales,
            tail_pair_bias,
            quad_act,
            quad_meta,
            tail_pair_act,
            tail_pair_meta,
            odd_row_meta,
        }
    }
}

/// `dst[r * w.rows + i] = dot(w row i, x[r * w.cols ..])`.
///
/// # Panics
///
/// Panics with `"matmat shape mismatch"` when `dst` or `x` is too short, when
/// the weight is not a cached-int8 or packed 4-bit quant weight on an AVX2
/// host, and with the layout error when a packed weight's raw payload does not
/// match its shape.
pub fn matmat_quant(dst: &mut [f32], w: &QuantMat<'_>, x: &[f32], n: usize) {
    matmat_quant_impl(dst, w, x, n, false)
}

/// Serial form of [`matmat_quant`]; same results as the parallel form.
pub fn matmat_quant_serial(dst: &mut [f32], w: &QuantMat<'_>, x: &[f32], n: usize) {
    matmat_quant_impl(dst, w, x, n, true)
}

/// Pre-quantized activation batch for [`matmat_nq4_prequant`], holding signed
/// pair-order `i8` activations (`[even0..15, odd0..15]`), per-block `f32`
/// scales, and `bias_128[b] = 128 * sum(q_b)` so a caller can quantize shared
/// inputs once and reuse the buffers across multiple matrix multiplies without
/// heap churn.
#[derive(Clone, Debug, Default)]
pub struct Nq4ActBatch {
    pub n: usize,
    pub blocks: usize,
    pub q8_pair: Vec<i8>,
    pub scales: Vec<f32>,
    pub bias_128: Vec<i32>,
}

impl Nq4ActBatch {
    pub const fn new() -> Self {
        Self {
            n: 0,
            blocks: 0,
            q8_pair: Vec::new(),
            scales: Vec::new(),
            bias_128: Vec::new(),
        }
    }

    /// Quantizes `n` rows of length `cols` (a multiple of 32) from `x`.
    pub fn quantize_rows(&mut self, x: &[f32], n: usize, cols: usize, parallel_rows: bool) {
        assert!(
            cols.is_multiple_of(BLOCK),
            "nq4 batch cols must be 32-aligned"
        );
        let blocks = cols / BLOCK;
        self.n = n;
        self.blocks = blocks;
        let need_q = n * cols;
        let need_s = n * blocks;
        if self.q8_pair.len() < need_q {
            self.q8_pair.resize(need_q, 0);
        }
        if self.scales.len() < need_s {
            self.scales.resize(need_s, 0.0);
        }
        if self.bias_128.len() < need_s {
            self.bias_128.resize(need_s, 0);
        }
        if n == 0 || cols == 0 {
            return;
        }
        assert!(x.len() >= need_q, "nq4 batch input shorter than n * cols");
        let xrows = &x[..need_q];
        let q8_out = &mut self.q8_pair[..need_q];
        let s_out = &mut self.scales[..need_s];
        let b_out = &mut self.bias_128[..need_s];
        if parallel_rows && n >= 4 {
            parallel::init();
            xrows
                .par_chunks_exact(cols)
                .zip(q8_out.par_chunks_exact_mut(cols))
                .zip(s_out.par_chunks_exact_mut(blocks))
                .zip(b_out.par_chunks_exact_mut(blocks))
                .for_each(|(((xr, qr), sr), br)| {
                    quantize_i8_pair_bias_blocks(xr, blocks, sr, qr, br)
                });
        } else {
            for (((xr, qr), sr), br) in xrows
                .chunks_exact(cols)
                .zip(q8_out.chunks_exact_mut(cols))
                .zip(s_out.chunks_exact_mut(blocks))
                .zip(b_out.chunks_exact_mut(blocks))
            {
                quantize_i8_pair_bias_blocks(xr, blocks, sr, qr, br);
            }
        }
    }

    /// Gathers pre-quantized rows indexed by `group[..].1` from `src`.
    pub fn gather_from_selections(&mut self, src: &Self, group: &[(usize, usize, f32)]) {
        let n = group.len();
        let blocks = src.blocks;
        let row_bytes = blocks * BLOCK;
        self.n = n;
        self.blocks = blocks;
        let need_q = n * row_bytes;
        let need_s = n * blocks;
        if self.q8_pair.len() < need_q {
            self.q8_pair.resize(need_q, 0);
        }
        if self.scales.len() < need_s {
            self.scales.resize(need_s, 0.0);
        }
        if self.bias_128.len() < need_s {
            self.bias_128.resize(need_s, 0);
        }
        for (slot, &(_, pos, _)) in group.iter().enumerate() {
            let src_q = pos * row_bytes;
            let dst_q = slot * row_bytes;
            self.q8_pair[dst_q..dst_q + row_bytes]
                .copy_from_slice(&src.q8_pair[src_q..src_q + row_bytes]);
            let src_s = pos * blocks;
            let dst_s = slot * blocks;
            self.scales[dst_s..dst_s + blocks].copy_from_slice(&src.scales[src_s..src_s + blocks]);
            self.bias_128[dst_s..dst_s + blocks]
                .copy_from_slice(&src.bias_128[src_s..src_s + blocks]);
        }
    }
}

/// Smallest token batch for which the lane-per-row 512-bit kernels beat the
/// row-major ones: below it the per-block weight transpose is not amortized.
#[cfg(target_arch = "x86_64")]
const ZMM_MIN_TOKENS: usize = 4;

/// Returns `true` when `w` is an `nq4` weight supported by [`matmat_nq4_prequant`]
/// on this host CPU.
pub fn can_nq4_prequant(w: &QuantMat<'_>) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if !(f.avx2 && f.fma) {
            return false;
        }
        raw_nq4(w).is_some_and(|nq4| matches!(nq4.blocks_per_group, 1 | 2 | 4 | 8))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = w;
        false
    }
}

/// Returns `true` when `w` is an `aq4` weight supported by [`matmat_aq4_prequant`]
/// on this host CPU.
pub fn can_aq4_prequant(w: &QuantMat<'_>) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if !(f.avx2 && f.fma && f.f16c) {
            return false;
        }
        raw_aq4(w).is_some_and(|aq| matches!(aq.group / BLOCK, 1 | 2 | 4 | 8))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = w;
        false
    }
}

fn check_strided_dst(dst_len: usize, ld: usize, n: usize, row_count: usize, label: &str) {
    assert!(ld >= row_count, "{label} ld shorter than row_count");
    let min_len = (n - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(row_count))
        .expect("prequant dst length overflow");
    assert!(dst_len >= min_len, "{label} dst too short");
}

/// Direct `nq4 x q8` batched matrix multiply reading pre-quantized activation
/// rows from `act` without intermediate `i8` weight decoding or heap
/// allocation. Returns `false` if the weight or host CPU is unsupported.
pub fn matmat_nq4_prequant(
    dst: &mut [f32],
    w: &QuantMat<'_>,
    row0: usize,
    row_count: usize,
    act: &Nq4ActBatch,
) -> bool {
    matmat_nq4_prequant_strided(dst, row_count, w, row0, row_count, act)
}

/// Strided form of [`matmat_nq4_prequant`] writing `[act.n, row_count]` into a
/// buffer with row stride `ld >= row_count`.
pub fn matmat_nq4_prequant_strided(
    dst: &mut [f32],
    ld: usize,
    w: &QuantMat<'_>,
    row0: usize,
    row_count: usize,
    act: &Nq4ActBatch,
) -> bool {
    if row_count == 0 || act.n == 0 || w.cols == 0 {
        return true;
    }
    check_strided_dst(dst.len(), ld, act.n, row_count, "nq4 prequant");
    // SAFETY: `dst` has exclusive access to at least `(act.n - 1) * ld + row_count`
    // floats with `ld >= row_count`.
    unsafe { matmat_nq4_prequant_raw(dst.as_mut_ptr(), ld, w, row0, row_count, act) }
}

/// Raw-pointer backend for [`matmat_nq4_prequant_strided`] so parallel workers
/// can write disjoint column bands of one output matrix without aliasing `&mut`.
///
/// # Safety
///
/// For every `r in 0..act.n`, the range `dst.add(r * ld) .. dst.add(r * ld + row_count)`
/// must be valid for writes and disjoint from every concurrent access, with
/// `ld >= row_count`.
pub unsafe fn matmat_nq4_prequant_raw(
    dst: *mut f32,
    ld: usize,
    w: &QuantMat<'_>,
    row0: usize,
    row_count: usize,
    act: &Nq4ActBatch,
) -> bool {
    if row_count == 0 || act.n == 0 || w.cols == 0 {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if !(f.avx2 && f.fma) {
            return false;
        }
        let Some(nq4) = raw_nq4(w) else {
            return false;
        };
        if !matches!(nq4.blocks_per_group, 1 | 2 | 4 | 8) {
            return false;
        }
        let Some(row1) = row0.checked_add(row_count) else {
            return false;
        };
        if row1 > w.rows || w.cols != act.blocks * BLOCK || ld < row_count {
            return false;
        }
        // SAFETY: avx2 + fma (and avxvnni/avx512 when selected) detected; row
        // bounds verified and caller guarantees disjoint writable `dst` ranges.
        unsafe {
            if f.zmm_vnni() && act.n >= ZMM_MIN_TOKENS {
                avx512::matmat_nq4_prequant(
                    dst,
                    ld,
                    &nq4,
                    row0,
                    row1,
                    act.blocks,
                    &act.q8_pair[..act.n * act.blocks * BLOCK],
                    &act.scales[..act.n * act.blocks],
                    &act.bias_128[..act.n * act.blocks],
                    act.n,
                );
            } else if f.avxvnni {
                avx2::matmat_nq4_prequant_vnni(
                    dst,
                    ld,
                    &nq4,
                    row0,
                    row1,
                    act.blocks,
                    &act.q8_pair[..act.n * act.blocks * BLOCK],
                    &act.scales[..act.n * act.blocks],
                    &act.bias_128[..act.n * act.blocks],
                    act.n,
                );
            } else {
                avx2::matmat_nq4_prequant_avx2(
                    dst,
                    ld,
                    &nq4,
                    row0,
                    row1,
                    act.blocks,
                    &act.q8_pair[..act.n * act.blocks * BLOCK],
                    &act.scales[..act.n * act.blocks],
                    act.n,
                );
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, ld, w, row0, row_count, act);
        false
    }
}

/// Direct `aq4 x q8` batched matrix multiply reading pre-quantized activation
/// rows from `act` without intermediate `i8` weight decoding or heap
/// allocation. Returns `false` if the weight or host CPU is unsupported.
pub fn matmat_aq4_prequant(
    dst: &mut [f32],
    w: &QuantMat<'_>,
    row0: usize,
    row_count: usize,
    act: &Nq4ActBatch,
) -> bool {
    matmat_aq4_prequant_strided(dst, row_count, w, row0, row_count, act)
}

/// Strided form of [`matmat_aq4_prequant`] writing `[act.n, row_count]` into a
/// buffer with row stride `ld >= row_count`.
pub fn matmat_aq4_prequant_strided(
    dst: &mut [f32],
    ld: usize,
    w: &QuantMat<'_>,
    row0: usize,
    row_count: usize,
    act: &Nq4ActBatch,
) -> bool {
    if row_count == 0 || act.n == 0 || w.cols == 0 {
        return true;
    }
    check_strided_dst(dst.len(), ld, act.n, row_count, "aq4 prequant");
    // SAFETY: `dst` has exclusive access to at least `(act.n - 1) * ld + row_count`
    // floats with `ld >= row_count`.
    unsafe { matmat_aq4_prequant_raw(dst.as_mut_ptr(), ld, w, row0, row_count, act) }
}

/// Raw-pointer backend for [`matmat_aq4_prequant_strided`] so parallel workers
/// can write disjoint column bands of one output matrix without aliasing `&mut`.
///
/// # Safety
///
/// For every `r in 0..act.n`, the range `dst.add(r * ld) .. dst.add(r * ld + row_count)`
/// must be valid for writes and disjoint from every concurrent access, with
/// `ld >= row_count`.
unsafe fn matmat_aq4_prequant_raw(
    dst: *mut f32,
    ld: usize,
    w: &QuantMat<'_>,
    row0: usize,
    row_count: usize,
    act: &Nq4ActBatch,
) -> bool {
    if row_count == 0 || act.n == 0 || w.cols == 0 {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if !(f.avx2 && f.fma && f.f16c) {
            return false;
        }
        let Some(aq4) = raw_aq4(w) else {
            return false;
        };
        if !matches!(aq4.group / BLOCK, 1 | 2 | 4 | 8) {
            return false;
        }
        let Some(row1) = row0.checked_add(row_count) else {
            return false;
        };
        if row1 > w.rows || w.cols != act.blocks * BLOCK || ld < row_count {
            return false;
        }
        // SAFETY: avx2 + fma + f16c (and avxvnni/avx512 when selected) detected;
        // row bounds verified and caller guarantees disjoint writable `dst` ranges.
        unsafe {
            if f.zmm_vnni() && act.n >= ZMM_MIN_TOKENS {
                avx512::matmat_aq4_prequant(
                    dst,
                    ld,
                    &aq4,
                    row0,
                    row1,
                    act.blocks,
                    &act.q8_pair[..act.n * act.blocks * BLOCK],
                    &act.scales[..act.n * act.blocks],
                    &act.bias_128[..act.n * act.blocks],
                    act.n,
                );
            } else if f.avxvnni {
                avx2::matmat_aq4_prequant_vnni(
                    dst,
                    ld,
                    &aq4,
                    row0,
                    row1,
                    act.blocks,
                    &act.q8_pair[..act.n * act.blocks * BLOCK],
                    &act.scales[..act.n * act.blocks],
                    &act.bias_128[..act.n * act.blocks],
                    act.n,
                );
            } else {
                avx2::matmat_aq4_prequant_avx2(
                    dst,
                    ld,
                    &aq4,
                    row0,
                    row1,
                    act.blocks,
                    &act.q8_pair[..act.n * act.blocks * BLOCK],
                    &act.scales[..act.n * act.blocks],
                    &act.bias_128[..act.n * act.blocks],
                    act.n,
                );
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, ld, w, row0, row_count, act);
        false
    }
}

/// Evaluates two packed 4-bit (`nq4` or `aq4`) matrix multiplies that share
/// `[n, cols]` activation `x`, quantizing `x` once into thread-local scratch
/// and writing both outputs directly in parallel without intermediate buffers.
/// Returns `false` if either weight or the host CPU is unsupported.
pub fn matmat_quant_pair(
    dst_a: &mut [f32],
    w_a: &QuantMat<'_>,
    dst_b: &mut [f32],
    w_b: &QuantMat<'_>,
    x: &[f32],
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if w_a.cols != w_b.cols
            || w_a.cache.is_some()
            || w_b.cache.is_some()
            || !(can_nq4_prequant(w_a) || can_aq4_prequant(w_a))
            || !(can_nq4_prequant(w_b) || can_aq4_prequant(w_b))
        {
            return false;
        }
        if n == 0 || w_a.cols == 0 {
            return true;
        }
        assert!(
            dst_a.len() >= n * w_a.rows && dst_b.len() >= n * w_b.rows && x.len() >= n * w_a.cols,
            "matmat pair shape mismatch"
        );
        let work = n
            .saturating_mul(w_a.rows.max(w_b.rows))
            .saturating_mul(w_a.cols);
        let par_quant = work >= (1 << 17);
        with_dense_nq4_act(|act| {
            act.quantize_rows(x, n, w_a.cols, par_quant);
            if w_a.rows > 0 {
                matmat_prequant_par(dst_a, w_a, act, false);
            }
            if w_b.rows > 0 {
                matmat_prequant_par(dst_b, w_b, act, false);
            }
        });
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst_a, w_a, dst_b, w_b, x, n);
        false
    }
}

/// Serial [`matmat_quant`] restricted to contiguous weight rows
/// `row0..row0 + row_count`, writing `[n, row_count]` row-major.
///
/// Used by grouped MoE prefill so each worker processes one active expert's row
/// slice on a stack without spawning nested parallel work or re-decoding the
/// expert weights per token.
///
/// # Panics
///
/// Panics on out-of-range rows, insufficient buffers, or unsupported layout.
pub fn matmat_quant_rows_serial(
    dst: &mut [f32],
    w: &QuantMat<'_>,
    row0: usize,
    row_count: usize,
    x: &[f32],
    n: usize,
) {
    if w.rows == 0 || w.cols == 0 || n == 0 || row_count == 0 {
        return;
    }
    assert!(
        can_batch_quant(w),
        "matmat: MatMatQuant needs a cached int8 or packed 4-bit quant weight on an AVX2 host"
    );
    let row1 = row0.checked_add(row_count).expect("row range overflow");
    assert!(row1 <= w.rows, "matmat row range past matrix");
    assert!(
        dst.len() >= n * row_count && x.len() >= n * w.cols,
        "matmat shape mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    if w.cache.is_none() && (can_nq4_prequant(w) || can_aq4_prequant(w)) {
        thread_local! {
            static SERIAL_4BIT_ACT: std::cell::RefCell<Nq4ActBatch> =
                const { std::cell::RefCell::new(Nq4ActBatch::new()) };
        }
        SERIAL_4BIT_ACT.with(|cell| {
            let mut act = cell.borrow_mut();
            act.quantize_rows(x, n, w.cols, false);
            let ok = if can_nq4_prequant(w) {
                matmat_nq4_prequant(dst, w, row0, row_count, &act)
            } else {
                matmat_aq4_prequant(dst, w, row0, row_count, &act)
            };
            debug_assert!(ok);
        });
        return;
    }
    let blocks = w.cols / 32;
    let mut needs = Needs::for_weight(w);
    if needs.repacked && (!row0.is_multiple_of(8) || !row_count.is_multiple_of(8)) {
        needs.packed = true;
    }
    let chunk_n = activation_table_chunk_rows(blocks);
    let mut tok0 = 0usize;
    while tok0 < n {
        let cur = (n - tok0).min(chunk_n);
        let x_slice = &x[tok0 * w.cols..(tok0 + cur) * w.cols];
        let dst_slice = &mut dst[tok0 * row_count..(tok0 + cur) * row_count];
        let tables = ActivationTables::build(x_slice, cur, blocks, needs, false);
        matmat_quant_range(dst_slice, row_count, w, &tables, cur, row0, row1);
        tok0 += cur;
    }
}

/// Computes a packed Q4, K4 or GQ4 decode matvec. The optional 8-row repack
/// changes only the integer dot products, not the order of the float fold.
pub fn matvec_packed4(dst: &mut [f32], w: &QuantMat<'_>, x: &[f32]) -> Result<(), String> {
    matvec_packed4_impl(dst, w, x, false)
}

/// Single-threaded form of [`matvec_packed4`].
pub fn matvec_packed4_serial(dst: &mut [f32], w: &QuantMat<'_>, x: &[f32]) -> Result<(), String> {
    matvec_packed4_impl(dst, w, x, true)
}

/// [`matvec_packed4`] over `N` matrices that share the activation `x`, with one
/// activation quantisation and one pool dispatch.
///
/// The matrices must share `cols` and layout. Each destination slice is split
/// into row chunks before the dispatch, so a chunk belongs to exactly one matrix
/// and rayon gets disjoint `&mut` slices: every row is computed by the same
/// kernel with the same order as [`matvec_packed4`], and chunk starts stay on
/// 8-row boundaries because `per` is a multiple of 8.
pub fn matvec_packed4_group<const N: usize>(
    dst: [&mut [f32]; N],
    w: [&QuantMat<'_>; N],
    x: &[f32],
) -> Result<(), String> {
    if N < 2 {
        for (out, m) in dst.into_iter().zip(w) {
            matvec_packed4(out, m, x)?;
        }
        return Ok(());
    }
    let cols = w[0].cols;
    for (out, m) in dst.iter().zip(&w) {
        if !is_packed4_dtype(m.dtype) || out.len() < m.rows || x.len() < m.cols {
            return Err("invalid packed-4 matvec shape or dtype".into());
        }
    }
    // One activation table only serves matrices of one shape and codec; a mixed
    // group (k4 beside gq4, say) is valid and runs one matrix at a time.
    let _uniform = w.iter().all(|m| m.cols == cols && m.dtype == w[0].dtype);
    #[cfg(target_arch = "x86_64")]
    if _uniform && cpu::features().avx2 && cols.is_multiple_of(BLOCK) {
        let mut layouts: [Option<QuantLayout>; N] = [None; N];
        for (slot, m) in layouts.iter_mut().zip(&w) {
            *slot = Some(quant_layout(m.rows, m.cols, m.dtype, m.raw.len())?);
        }
        let layouts: [QuantLayout; N] = layouts.map(|l| l.expect("filled above"));
        let blocks = layouts[0].blocks_per_row;
        let packed: [QuantMat<'_>; N] = std::array::from_fn(|i| QuantMat {
            cache: None,
            ..*w[i]
        });
        let tables = ActivationTables::build(x, 1, blocks, Needs::for_weight(&packed[0]), false);
        let total: usize = dst.iter().map(|d| d.len()).sum();
        if total.saturating_mul(cols) < parallel::MIN_WORK {
            for ((out, m), layout) in dst.into_iter().zip(packed).zip(&layouts) {
                // SAFETY: AVX2 detected, payload and vector bounds validated above.
                unsafe {
                    packed_avx2_range(out, out.len(), &m, &tables, 1, 0, out.len(), layout);
                }
            }
            return Ok(());
        }
        parallel::init();
        let threads = rayon::current_num_threads().max(1);
        let per = total.div_ceil(threads * 4).max(8).next_multiple_of(8);
        let mut jobs = Vec::with_capacity(total.div_ceil(per) + N);
        for ((out, m), layout) in dst.into_iter().zip(packed).zip(&layouts) {
            for (i, chunk) in out.chunks_mut(per).enumerate() {
                let r0 = i * per;
                jobs.push((m, layout, chunk, r0));
            }
        }
        jobs.into_par_iter().for_each(|(m, layout, out, r0)| {
            // SAFETY: AVX2 detected; each chunk is a disjoint row range of its
            // own matrix, and the payload bounds were validated above.
            unsafe {
                packed_avx2_range(out, out.len(), &m, &tables, 1, r0, r0 + out.len(), layout);
            }
        });
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    if _uniform && cpu::features().neon && cols.is_multiple_of(BLOCK) {
        let mut layouts: [Option<QuantLayout>; N] = [None; N];
        for (slot, m) in layouts.iter_mut().zip(&w) {
            *slot = Some(quant_layout(m.rows, m.cols, m.dtype, m.raw.len())?);
        }
        let layouts: [QuantLayout; N] = layouts.map(|l| l.expect("filled above"));
        let blocks = layouts[0].blocks_per_row;
        let mut q_pair = vec![0i8; blocks * BLOCK];
        let mut x_scales = vec![0.0f32; blocks];
        quantize_activation_blocks(
            x,
            blocks,
            &mut x_scales,
            QuantOutputs {
                q8_pair: Some(&mut q_pair),
                ..Default::default()
            },
        );
        let dotprod = cpu::features().dotprod;
        let total: usize = dst.iter().map(|d| d.len()).sum();
        if total.saturating_mul(cols) < parallel::MIN_WORK {
            for ((out, m), layout) in dst.into_iter().zip(w).zip(&layouts) {
                neon_packed4::matvec_range(out, m.raw, layout, &q_pair, &x_scales, 0, dotprod);
            }
            return Ok(());
        }
        parallel::init();
        let threads = rayon::current_num_threads().max(1);
        let per = total.div_ceil(threads * 4).max(8).next_multiple_of(8);
        let mut jobs = Vec::with_capacity(total.div_ceil(per) + N);
        for ((out, m), layout) in dst.into_iter().zip(w).zip(&layouts) {
            for (i, chunk) in out.chunks_mut(per).enumerate() {
                jobs.push((m.raw, *layout, chunk, i * per));
            }
        }
        jobs.into_par_iter().for_each(|(raw, layout, out, r0)| {
            neon_packed4::matvec_range(out, raw, &layout, &q_pair, &x_scales, r0, dotprod);
        });
        return Ok(());
    }
    for (out, m) in dst.into_iter().zip(w) {
        matvec_packed4(out, m, x)?;
    }
    Ok(())
}

fn matvec_packed4_impl(
    dst: &mut [f32],
    w: &QuantMat<'_>,
    x: &[f32],
    serial: bool,
) -> Result<(), String> {
    if !is_packed4_dtype(w.dtype) || dst.len() < w.rows || x.len() < w.cols {
        return Err("invalid packed-4 matvec shape or dtype".into());
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len())?;
    let dst = &mut dst[..w.rows];
    let x = &x[..w.cols];
    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 && w.cols.is_multiple_of(BLOCK) {
        let packed = QuantMat { cache: None, ..*w };
        let tables = ActivationTables::build(
            x,
            1,
            layout.blocks_per_row,
            Needs::for_weight(&packed),
            false,
        );
        let run = |rs, out: &mut [f32]| {
            // SAFETY: AVX2, payload and vector bounds validated above. Each chunk starts on a repack boundary.
            unsafe {
                packed_avx2_range(
                    out,
                    out.len(),
                    &packed,
                    &tables,
                    1,
                    rs,
                    rs + out.len(),
                    &layout,
                )
            }
        };
        if !serial && w.rows.saturating_mul(w.cols) >= parallel::MIN_WORK {
            parallel::init();
            let per = w
                .rows
                .div_ceil(rayon::current_num_threads() * 4)
                .next_multiple_of(8);
            dst.par_chunks_mut(per)
                .enumerate()
                .for_each(|(i, out)| run(i * per, out));
        } else {
            run(0, dst);
        }
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    if cpu::features().neon && w.cols.is_multiple_of(BLOCK) {
        matvec_packed4_neon(dst, w, x, &layout, serial);
        return Ok(());
    }
    let _ = serial;
    matvec_packed4_scalar(dst, w, x, &layout);
    Ok(())
}

#[cfg(target_arch = "aarch64")]
fn matvec_packed4_neon(
    dst: &mut [f32],
    w: &QuantMat<'_>,
    x: &[f32],
    layout: &QuantLayout,
    serial: bool,
) {
    let blocks = layout.blocks_per_row;
    let mut q_pair = vec![0i8; blocks * BLOCK];
    let mut x_scales = vec![0.0f32; blocks];
    quantize_activation_blocks(
        x,
        blocks,
        &mut x_scales,
        QuantOutputs {
            q8_pair: Some(&mut q_pair),
            ..Default::default()
        },
    );
    let dotprod = cpu::features().dotprod;
    let run_chunk = |rs: usize, out: &mut [f32]| {
        neon_packed4::matvec_range(out, w.raw, layout, &q_pair, &x_scales, rs, dotprod);
    };
    if !serial && w.rows.saturating_mul(w.cols) >= parallel::MIN_WORK {
        parallel::init();
        let per = w
            .rows
            .div_ceil(rayon::current_num_threads() * 4)
            .max(8)
            .next_multiple_of(8);
        dst.par_chunks_mut(per)
            .enumerate()
            .for_each(|(i, out)| run_chunk(i * per, out));
    } else {
        run_chunk(0, dst);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_packed4 {
    use super::{BLOCK, Family, QuantLayout, packed4_row_scales};
    use core::arch::aarch64::*;
    use mcf::fp16_to_f32;

    #[inline(always)]
    fn u16_le(bytes: &[u8], off: usize) -> u16 {
        u16::from_le_bytes([bytes[off], bytes[off + 1]])
    }

    /// Unpack 16 packed-4 bytes into signed even/odd int8x16 lanes.
    #[inline(always)]
    unsafe fn unpack4(wp: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: caller guarantees 16 readable bytes at `wp`.
        unsafe {
            let packed = vld1q_u8(wp);
            let w_even = vshrq_n_s8::<4>(vreinterpretq_s8_u8(vshlq_n_u8::<4>(packed)));
            let w_odd = vshrq_n_s8::<4>(vreinterpretq_s8_u8(packed));
            (w_even, w_odd)
        }
    }

    /// Unreduced 4-lane int32 dot product of 32 packed-4 weights against pair-ordered activations.
    #[inline(always)]
    unsafe fn dot_block_dotprod_v(wp: *const u8, q_even: int8x16_t, q_odd: int8x16_t) -> int32x4_t {
        // SAFETY: caller guarantees 16 readable bytes at `wp` and `dotprod` enabled.
        unsafe {
            let (w_even, w_odd) = unpack4(wp);
            let acc = vdotq_s32(vdupq_n_s32(0), w_even, q_even);
            vdotq_s32(acc, w_odd, q_odd)
        }
    }

    /// Unpack 16 packed-4 bytes in registers into signed even/odd int8x16 lanes
    /// and dot against pair-ordered activations using `sdot`.
    #[inline(always)]
    unsafe fn dot_block_dotprod(wp: *const u8, q_even: int8x16_t, q_odd: int8x16_t) -> i32 {
        // SAFETY: caller guarantees 16 readable bytes at `wp` and `dotprod` enabled.
        unsafe { vaddvq_s32(dot_block_dotprod_v(wp, q_even, q_odd)) }
    }

    /// Baseline NEON fallback (no `dotprod`) for 16 packed-4 bytes.
    #[inline(always)]
    unsafe fn dot_block_neon(wp: *const u8, q_even: int8x16_t, q_odd: int8x16_t) -> i32 {
        // SAFETY: caller guarantees 16 readable bytes at `wp` and `neon` enabled.
        unsafe {
            let packed = vld1q_u8(wp);
            let w_even = vshrq_n_s8::<4>(vreinterpretq_s8_u8(vshlq_n_u8::<4>(packed)));
            let w_odd = vshrq_n_s8::<4>(vreinterpretq_s8_u8(packed));
            let p0 = vmull_s8(vget_low_s8(w_even), vget_low_s8(q_even));
            let p1 = vmull_high_s8(w_even, q_even);
            let p2 = vmull_s8(vget_low_s8(w_odd), vget_low_s8(q_odd));
            let p3 = vmull_high_s8(w_odd, q_odd);
            let s0 = vaddq_s16(p0, p1);
            let s1 = vaddq_s16(p2, p3);
            vaddvq_s32(vaddq_s32(vpaddlq_s16(s0), vpaddlq_s16(s1)))
        }
    }

    pub fn matvec_range(
        dst: &mut [f32],
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        r0: usize,
        dotprod: bool,
    ) {
        // SAFETY: `neon` (and `dotprod` when flag is set) were detected at runtime;
        // payload and slice bounds were validated by `quant_layout` and callers.
        unsafe {
            if layout.family == Family::K {
                if dotprod {
                    k4_range_dotprod(dst, raw, layout, q_pair, x_scales, r0);
                } else {
                    k4_range_neon(dst, raw, layout, q_pair, x_scales, r0);
                }
            } else if dotprod {
                generic_range_dotprod(dst, raw, layout, q_pair, x_scales, r0);
            } else {
                generic_range_neon(dst, raw, layout, q_pair, x_scales, r0);
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn k4_range_dotprod(
        dst: &mut [f32],
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        r0: usize,
    ) {
        let bpr = layout.blocks_per_row;
        let sbpr = bpr.div_ceil(8);
        let row_bytes = bpr * 16;
        let scales = &raw[layout.scale_off..layout.scale_off + layout.scale_count * 2];
        let subs = &raw[layout.sub_scale_off..layout.sub_scale_off + layout.sub_scale_count];
        let data = &raw[layout.data_off..];
        let mut i = 0usize;
        // SAFETY: `quant_layout` verified all region sizes for `r0 + dst.len()` rows.
        unsafe {
            while i + 4 <= dst.len() {
                let r = r0 + i;
                let base0 = data.as_ptr().add(r * row_bytes);
                let base1 = base0.add(row_bytes);
                let base2 = base1.add(row_bytes);
                let base3 = base2.add(row_bytes);
                let sub0 = r * bpr;
                let sub1 = (r + 1) * bpr;
                let sub2 = (r + 2) * bpr;
                let sub3 = (r + 3) * bpr;
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;
                for sb in 0..sbpr {
                    let b0 = sb * 8;
                    let b_end = (b0 + 8).min(bpr);
                    let sup0 = fp16_to_f32(u16_le(scales, (r * sbpr + sb) * 2)) * (1.0 / 32.0);
                    let sup1 =
                        fp16_to_f32(u16_le(scales, ((r + 1) * sbpr + sb) * 2)) * (1.0 / 32.0);
                    let sup2 =
                        fp16_to_f32(u16_le(scales, ((r + 2) * sbpr + sb) * 2)) * (1.0 / 32.0);
                    let sup3 =
                        fp16_to_f32(u16_le(scales, ((r + 3) * sbpr + sb) * 2)) * (1.0 / 32.0);
                    let mut s0 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut s3 = 0.0f32;
                    for b in b0..b_end {
                        let qp = q_pair.as_ptr().add(b * BLOCK);
                        let q_even = vld1q_s8(qp);
                        let q_odd = vld1q_s8(qp.add(16));
                        let xs = *x_scales.get_unchecked(b);
                        let off = b * 16;
                        let d0 = dot_block_dotprod(base0.add(off), q_even, q_odd) as f32;
                        let d1 = dot_block_dotprod(base1.add(off), q_even, q_odd) as f32;
                        let d2 = dot_block_dotprod(base2.add(off), q_even, q_odd) as f32;
                        let d3 = dot_block_dotprod(base3.add(off), q_even, q_odd) as f32;
                        let u0 = f32::from(*subs.get_unchecked(sub0 + b) & 0x3F);
                        let u1 = f32::from(*subs.get_unchecked(sub1 + b) & 0x3F);
                        let u2 = f32::from(*subs.get_unchecked(sub2 + b) & 0x3F);
                        let u3 = f32::from(*subs.get_unchecked(sub3 + b) & 0x3F);
                        s0 = (d0 * u0).mul_add(xs, s0);
                        s1 = (d1 * u1).mul_add(xs, s1);
                        s2 = (d2 * u2).mul_add(xs, s2);
                        s3 = (d3 * u3).mul_add(xs, s3);
                    }
                    acc0 = s0.mul_add(sup0, acc0);
                    acc1 = s1.mul_add(sup1, acc1);
                    acc2 = s2.mul_add(sup2, acc2);
                    acc3 = s3.mul_add(sup3, acc3);
                }
                dst[i] = acc0;
                dst[i + 1] = acc1;
                dst[i + 2] = acc2;
                dst[i + 3] = acc3;
                i += 4;
            }
            while i < dst.len() {
                let r = r0 + i;
                let base = data.as_ptr().add(r * row_bytes);
                let sub = r * bpr;
                let mut sum = 0.0f32;
                let mut sup = 0.0f32;
                for b in 0..bpr {
                    if (b & 7) == 0 {
                        sup = fp16_to_f32(u16_le(scales, (r * sbpr + (b >> 3)) * 2)) * (1.0 / 32.0);
                    }
                    let qp = q_pair.as_ptr().add(b * BLOCK);
                    let d = dot_block_dotprod(base.add(b * 16), vld1q_s8(qp), vld1q_s8(qp.add(16)))
                        as f32;
                    sum += d * (sup * f32::from(subs[sub + b] & 0x3F) * x_scales[b]);
                }
                dst[i] = sum;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn k4_range_neon(
        dst: &mut [f32],
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        r0: usize,
    ) {
        let bpr = layout.blocks_per_row;
        let sbpr = bpr.div_ceil(8);
        let row_bytes = bpr * 16;
        let scales = &raw[layout.scale_off..layout.scale_off + layout.scale_count * 2];
        let subs = &raw[layout.sub_scale_off..layout.sub_scale_off + layout.sub_scale_count];
        let data = &raw[layout.data_off..];
        // SAFETY: `quant_layout` verified all region sizes for `r0 + dst.len()` rows.
        unsafe {
            for (i, out) in dst.iter_mut().enumerate() {
                let r = r0 + i;
                let base = data.as_ptr().add(r * row_bytes);
                let sub = r * bpr;
                let mut sum = 0.0f32;
                let mut sup = 0.0f32;
                for b in 0..bpr {
                    if (b & 7) == 0 {
                        sup = fp16_to_f32(u16_le(scales, (r * sbpr + (b >> 3)) * 2)) * (1.0 / 32.0);
                    }
                    let qp = q_pair.as_ptr().add(b * BLOCK);
                    let d =
                        dot_block_neon(base.add(b * 16), vld1q_s8(qp), vld1q_s8(qp.add(16))) as f32;
                    sum += d * (sup * f32::from(subs[sub + b] & 0x3F) * x_scales[b]);
                }
                *out = sum;
            }
        }
    }

    #[inline(always)]
    unsafe fn generic_range_with<F>(
        dst: &mut [f32],
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        r0: usize,
        mut dot_block: F,
    ) where
        F: FnMut(*const u8, int8x16_t, int8x16_t) -> i32,
    {
        let bpr = layout.blocks_per_row;
        let row_bytes = bpr * 16;
        let data = &raw[layout.data_off..];
        let mut w_scales = vec![0.0f32; bpr];
        // SAFETY: `quant_layout` verified all region sizes for `r0 + dst.len()` rows.
        unsafe {
            for (i, out) in dst.iter_mut().enumerate() {
                let r = r0 + i;
                packed4_row_scales(layout, raw, r, &mut w_scales);
                let base = data.as_ptr().add(r * row_bytes);
                let mut sum = 0.0f32;
                for b in 0..bpr {
                    let qp = q_pair.as_ptr().add(b * BLOCK);
                    let d = dot_block(base.add(b * 16), vld1q_s8(qp), vld1q_s8(qp.add(16))) as f32;
                    sum += d * (w_scales[b] * x_scales[b]);
                }
                *out = sum;
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn generic_range_dotprod(
        dst: &mut [f32],
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        r0: usize,
    ) {
        // SAFETY: `dotprod` enabled by `target_feature`; bounds checked by caller.
        unsafe {
            generic_range_with(dst, raw, layout, q_pair, x_scales, r0, |wp, qe, qo| {
                dot_block_dotprod(wp, qe, qo)
            });
        }
    }

    /// Batched prefill GEMM over rows `[i0, i1)` and `n` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn matmat_range(
        dst: &mut [f32],
        ld: usize,
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        n: usize,
        i0: usize,
        i1: usize,
        dotprod: bool,
    ) {
        let width = i1 - i0;
        let bpr = layout.blocks_per_row;
        let stride_q = bpr * BLOCK;
        let mut tok = 0usize;
        if layout.family == Family::K && dotprod {
            // i8mm keeps the dotprod tile's fold order, so it is a drop-in on
            // hosts that have it.
            let i8mm = crate::cpu::features().i8mm;
            while tok + 4 <= n {
                // SAFETY: `dotprod` detected; `q_pair` and `x_scales` hold `n` tokens
                // and `dst` holds `n * ld` outputs.
                unsafe {
                    if i8mm {
                        k4_tile4_i8mm(dst, ld, raw, layout, q_pair, x_scales, tok, i0, width);
                    } else {
                        k4_tile4_dotprod(dst, ld, raw, layout, q_pair, x_scales, tok, i0, width);
                    }
                }
                tok += 4;
            }
        }
        while tok < n {
            matvec_range(
                &mut dst[tok * ld..tok * ld + width],
                raw,
                layout,
                &q_pair[tok * stride_q..(tok + 1) * stride_q],
                &x_scales[tok * bpr..(tok + 1) * bpr],
                i0,
                dotprod,
            );
            tok += 1;
        }
    }

    /// 4-token tile for `Family::K` prefill: unpacks each weight block once
    /// and dots it against four activation tokens.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn k4_tile4_dotprod(
        dst: &mut [f32],
        ld: usize,
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        tok0: usize,
        i0: usize,
        width: usize,
    ) {
        let bpr = layout.blocks_per_row;
        let sbpr = bpr.div_ceil(8);
        let row_bytes = bpr * 16;
        let stride_q = bpr * BLOCK;
        let scales = &raw[layout.scale_off..layout.scale_off + layout.scale_count * 2];
        let subs = &raw[layout.sub_scale_off..layout.sub_scale_off + layout.sub_scale_count];
        let data = &raw[layout.data_off..];
        let q0_base = q_pair.as_ptr().wrapping_add(tok0 * stride_q);
        let q1_base = q0_base.wrapping_add(stride_q);
        let q2_base = q1_base.wrapping_add(stride_q);
        let q3_base = q2_base.wrapping_add(stride_q);
        let xs0 = &x_scales[tok0 * bpr..(tok0 + 1) * bpr];
        let xs1 = &x_scales[(tok0 + 1) * bpr..(tok0 + 2) * bpr];
        let xs2 = &x_scales[(tok0 + 2) * bpr..(tok0 + 3) * bpr];
        let xs3 = &x_scales[(tok0 + 3) * bpr..(tok0 + 4) * bpr];
        // SAFETY: caller verified `tok0 + 4 <= n`, `i0 + width <= rows`, and
        // `quant_layout` validated all weight slices.
        unsafe {
            for col in 0..width {
                let r = i0 + col;
                let wbase = data.as_ptr().add(r * row_bytes);
                let sub_base = r * bpr;
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;
                for sb in 0..sbpr {
                    let b0 = sb * 8;
                    let b_end = (b0 + 8).min(bpr);
                    let sup = fp16_to_f32(u16_le(scales, (r * sbpr + sb) * 2)) * (1.0 / 32.0);
                    let mut s0 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut s3 = 0.0f32;
                    for b in b0..b_end {
                        let (w_even, w_odd) = unpack4(wbase.add(b * 16));
                        let qoff = b * BLOCK;
                        let d0 = vaddvq_s32(vdotq_s32(
                            vdotq_s32(vdupq_n_s32(0), w_even, vld1q_s8(q0_base.add(qoff))),
                            w_odd,
                            vld1q_s8(q0_base.add(qoff + 16)),
                        )) as f32;
                        let d1 = vaddvq_s32(vdotq_s32(
                            vdotq_s32(vdupq_n_s32(0), w_even, vld1q_s8(q1_base.add(qoff))),
                            w_odd,
                            vld1q_s8(q1_base.add(qoff + 16)),
                        )) as f32;
                        let d2 = vaddvq_s32(vdotq_s32(
                            vdotq_s32(vdupq_n_s32(0), w_even, vld1q_s8(q2_base.add(qoff))),
                            w_odd,
                            vld1q_s8(q2_base.add(qoff + 16)),
                        )) as f32;
                        let d3 = vaddvq_s32(vdotq_s32(
                            vdotq_s32(vdupq_n_s32(0), w_even, vld1q_s8(q3_base.add(qoff))),
                            w_odd,
                            vld1q_s8(q3_base.add(qoff + 16)),
                        )) as f32;
                        let u = f32::from(*subs.get_unchecked(sub_base + b) & 0x3F);
                        s0 = (d0 * u).mul_add(*xs0.get_unchecked(b), s0);
                        s1 = (d1 * u).mul_add(*xs1.get_unchecked(b), s1);
                        s2 = (d2 * u).mul_add(*xs2.get_unchecked(b), s2);
                        s3 = (d3 * u).mul_add(*xs3.get_unchecked(b), s3);
                    }
                    acc0 = s0.mul_add(sup, acc0);
                    acc1 = s1.mul_add(sup, acc1);
                    acc2 = s2.mul_add(sup, acc2);
                    acc3 = s3.mul_add(sup, acc3);
                }
                dst[tok0 * ld + col] = acc0;
                dst[(tok0 + 1) * ld + col] = acc1;
                dst[(tok0 + 2) * ld + col] = acc2;
                dst[(tok0 + 3) * ld + col] = acc3;
            }
        }
    }

    /// `smmla` through one macro, because `vmmlaq_s32` is still unstable in
    /// Rust (`stdarch_neon_i8mm`), so the instruction has to come from inline
    /// asm, and a macro keeps the accumulator in a register instead of paying
    /// a call.
    ///
    /// `smmla` computes a 2x2 int32 matrix from an 8-deep dot, and both
    /// operands are shaped as two 8-element halves: `a` holds rows 0 and 1, `b`
    /// holds columns 0 and 1, and element `i` of each half multiplies the same
    /// `k`. The result is row major, `[m00, m01, m10, m11]`. The bytes are not
    /// interleaved: a probe that set one byte at index 9 landed in column 1 at
    /// depth 1, not column 1 at depth 4.
    macro_rules! smmla {
        ($acc:ident, $a:expr, $b:expr) => {
            // SAFETY: every call site is a kernel running under `neon,i8mm`.
            core::arch::asm!(
                "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) $acc,
                a = in(vreg) $a,
                b = in(vreg) $b,
                options(pure, nomem, nostack),
            )
        };
    }

    /// 4-token prefill tile on ARMv8.6 `i8mm`: eight weight rows at a time.
    ///
    /// Each packed-4 block contributes four 8-lane chunks per parity (even
    /// lanes and odd lanes, low and high half), and one `smmla` carries two
    /// rows by two tokens, so the eight activation operands built per block
    /// serve four row pairs instead of one row. Rows `strip..strip+8` of the
    /// destination are written; [`k4_tile4_i8mm`] handles the `width % 8` tail.
    ///
    /// The scale fold keeps the block and superblock order of
    /// [`k4_tile4_dotprod`], so the results are bit-identical to it: the
    /// integer dots are exact and every lane folds the same products in the
    /// same order.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon,i8mm")]
    unsafe fn k4_strip8_tile4_i8mm(
        dst: &mut [f32],
        ld: usize,
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        tok0: usize,
        i0: usize,
        strip: usize,
    ) {
        let bpr = layout.blocks_per_row;
        let sbpr = bpr.div_ceil(8);
        let row_bytes = bpr * 16;
        let stride_q = bpr * BLOCK;
        let scales = &raw[layout.scale_off..layout.scale_off + layout.scale_count * 2];
        let subs = &raw[layout.sub_scale_off..layout.sub_scale_off + layout.sub_scale_count];
        let data = &raw[layout.data_off..];
        let q_base = q_pair.as_ptr().wrapping_add(tok0 * stride_q);
        let xs_base = x_scales.as_ptr().wrapping_add(tok0 * bpr);
        let r0 = i0 + strip;

        // `acc[rp*2 + tp]` is row pair `rp` (rows `r0 + 2rp`, `r0 + 2rp + 1`)
        // against token pair `tp` (tokens `tok0 + 2tp`, `tok0 + 2tp + 1`), with
        // lanes `[row0 token0, row0 token1, row1 token0, row1 token1]`.
        let mut acc = [vdupq_n_f32(0.0); 8];

        // SAFETY: the caller checked `tok0 + 4 <= n` and that rows
        // `r0 .. r0 + 8` are inside the matrix, so every weight, activation,
        // sub-scale and super-scale index below is in bounds.
        unsafe {
            for sb in 0..sbpr {
                let b0 = sb * 8;
                let b_end = (b0 + 8).min(bpr);
                // Per-block accumulator, reset with each superblock.
                let mut s = [vdupq_n_f32(0.0); 8];
                for b in b0..b_end {
                    let qoff = b * BLOCK;
                    // Activation operands: one set per token pair and chunk.
                    let q0e = vld1q_s8(q_base.add(qoff));
                    let q0o = vld1q_s8(q_base.add(qoff + 16));
                    let q1e = vld1q_s8(q_base.add(stride_q + qoff));
                    let q1o = vld1q_s8(q_base.add(stride_q + qoff + 16));
                    let q2e = vld1q_s8(q_base.add(2 * stride_q + qoff));
                    let q2o = vld1q_s8(q_base.add(2 * stride_q + qoff + 16));
                    let q3e = vld1q_s8(q_base.add(3 * stride_q + qoff));
                    let q3o = vld1q_s8(q_base.add(3 * stride_q + qoff + 16));
                    let b01 = [
                        vcombine_s8(vget_low_s8(q0e), vget_low_s8(q1e)),
                        vcombine_s8(vget_high_s8(q0e), vget_high_s8(q1e)),
                        vcombine_s8(vget_low_s8(q0o), vget_low_s8(q1o)),
                        vcombine_s8(vget_high_s8(q0o), vget_high_s8(q1o)),
                    ];
                    let b23 = [
                        vcombine_s8(vget_low_s8(q2e), vget_low_s8(q3e)),
                        vcombine_s8(vget_high_s8(q2e), vget_high_s8(q3e)),
                        vcombine_s8(vget_low_s8(q2o), vget_low_s8(q3o)),
                        vcombine_s8(vget_high_s8(q2o), vget_high_s8(q3o)),
                    ];
                    // Activation scales for this block, repeated over the
                    // rows so they match the accumulator lane order.
                    let xs01 = {
                        let pair = vzip1_f32(
                            vdup_n_f32(*xs_base.add(b)),
                            vdup_n_f32(*xs_base.add(bpr + b)),
                        );
                        vcombine_f32(pair, pair)
                    };
                    let xs23 = {
                        let pair = vzip1_f32(
                            vdup_n_f32(*xs_base.add(2 * bpr + b)),
                            vdup_n_f32(*xs_base.add(3 * bpr + b)),
                        );
                        vcombine_f32(pair, pair)
                    };

                    for rp in 0..4usize {
                        let ra = r0 + 2 * rp;
                        let (wa_even, wa_odd) = unpack4(data.as_ptr().add(ra * row_bytes + b * 16));
                        let (wb_even, wb_odd) =
                            unpack4(data.as_ptr().add((ra + 1) * row_bytes + b * 16));
                        let a_chunks = [
                            vcombine_s8(vget_low_s8(wa_even), vget_low_s8(wb_even)),
                            vcombine_s8(vget_high_s8(wa_even), vget_high_s8(wb_even)),
                            vcombine_s8(vget_low_s8(wa_odd), vget_low_s8(wb_odd)),
                            vcombine_s8(vget_high_s8(wa_odd), vget_high_s8(wb_odd)),
                        ];
                        let mut d01 = vdupq_n_s32(0);
                        let mut d23 = vdupq_n_s32(0);
                        for c in 0..4 {
                            smmla!(d01, a_chunks[c], b01[c]);
                            smmla!(d23, a_chunks[c], b23[c]);
                        }
                        let ua = f32::from(*subs.get_unchecked(ra * bpr + b) & 0x3F);
                        let ub = f32::from(*subs.get_unchecked((ra + 1) * bpr + b) & 0x3F);
                        let vu = vcombine_f32(vdup_n_f32(ua), vdup_n_f32(ub));
                        // `(d * u).mul_add(xs, s)`: `d * u` rounds once, then
                        // one fused multiply-add, as the scalar fold does.
                        s[rp * 2] = vfmaq_f32(s[rp * 2], vmulq_f32(vcvtq_f32_s32(d01), vu), xs01);
                        s[rp * 2 + 1] =
                            vfmaq_f32(s[rp * 2 + 1], vmulq_f32(vcvtq_f32_s32(d23), vu), xs23);
                    }
                }
                for rp in 0..4usize {
                    let ra = r0 + 2 * rp;
                    let sup_a = fp16_to_f32(u16_le(scales, (ra * sbpr + sb) * 2)) * (1.0 / 32.0);
                    let sup_b =
                        fp16_to_f32(u16_le(scales, ((ra + 1) * sbpr + sb) * 2)) * (1.0 / 32.0);
                    let vsup = vcombine_f32(vdup_n_f32(sup_a), vdup_n_f32(sup_b));
                    for tp in 0..2usize {
                        acc[rp * 2 + tp] = vfmaq_f32(acc[rp * 2 + tp], s[rp * 2 + tp], vsup);
                    }
                }
            }

            let mut lanes = [0.0f32; 32];
            for rp in 0..4usize {
                for tp in 0..2usize {
                    vst1q_f32(lanes.as_mut_ptr().add(rp * 8 + tp * 4), acc[rp * 2 + tp]);
                }
            }
            for rp in 0..4usize {
                for tp in 0..2usize {
                    let col_a = strip + 2 * rp;
                    for lane in 0..4usize {
                        let col = col_a + lane / 2;
                        let tok = tok0 + 2 * tp + lane % 2;
                        dst[tok * ld + col] = lanes[rp * 8 + tp * 4 + lane];
                    }
                }
            }
        }
    }

    /// [`k4_strip8_tile4_i8mm`] over `width` rows: whole strips of eight, then
    /// the `width % 8` tail through [`k4_tile4_dotprod`].
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    unsafe fn k4_tile4_i8mm(
        dst: &mut [f32],
        ld: usize,
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        tok0: usize,
        i0: usize,
        width: usize,
    ) {
        let mut done = 0usize;
        while done + 8 <= width {
            // SAFETY: rows `i0 + done .. i0 + done + 8` are inside the matrix
            // and the token tile was checked by the caller.
            unsafe {
                k4_strip8_tile4_i8mm(dst, ld, raw, layout, q_pair, x_scales, tok0, i0, done);
            }
            done += 8;
        }
        if done < width {
            // SAFETY: `dst` shifts with the row offset, so the dotprod tail
            // writes the rows the strip loop did not reach.
            unsafe {
                k4_tile4_dotprod(
                    &mut dst[done..],
                    ld,
                    raw,
                    layout,
                    q_pair,
                    x_scales,
                    tok0,
                    i0 + done,
                    width - done,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn generic_range_neon(
        dst: &mut [f32],
        raw: &[u8],
        layout: &QuantLayout,
        q_pair: &[i8],
        x_scales: &[f32],
        r0: usize,
    ) {
        // SAFETY: `neon` enabled by `target_feature`; bounds checked by caller.
        unsafe {
            generic_range_with(dst, raw, layout, q_pair, x_scales, r0, |wp, qe, qo| {
                dot_block_neon(wp, qe, qo)
            });
        }
    }
    #[cfg(test)]
    mod tile_tests {
        use super::*;
        use crate::gemm::layout::quant_layout;
        use crate::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
        use mcf::DType;

        /// Scalar mirror of one output: the exact integer dot per block, the
        /// per-block fold, then the per-superblock fold.
        fn reference_row(
            raw: &[u8],
            layout: &QuantLayout,
            row: usize,
            xq: &[i8],
            xs: &[f32],
        ) -> f32 {
            let blocks = layout.blocks_per_row;
            let sbpr = blocks.div_ceil(8);
            let row_bytes = blocks * 16;
            let scales = &raw[layout.scale_off..layout.scale_off + layout.scale_count * 2];
            let subs = &raw[layout.sub_scale_off..layout.sub_scale_off + layout.sub_scale_count];
            let data = &raw[layout.data_off..layout.data_off + layout.data_bytes];
            let mut acc = 0.0f32;
            for sb in 0..sbpr {
                let b0 = sb * 8;
                let b_end = (b0 + 8).min(blocks);
                let off = (row * sbpr + sb) * 2;
                let sup =
                    fp16_to_f32(u16::from_le_bytes([scales[off], scales[off + 1]])) * (1.0 / 32.0);
                let mut s = 0.0f32;
                for b in b0..b_end {
                    let base = row * row_bytes + b * 16;
                    let even = &xq[b * BLOCK..b * BLOCK + 16];
                    let odd = &xq[b * BLOCK + 16..b * BLOCK + 32];
                    let mut d = 0i32;
                    for i in 0..16 {
                        let byte = data[base + i] as i8;
                        let lo = i32::from((byte << 4) >> 4);
                        let hi = i32::from(byte >> 4);
                        d += lo * i32::from(even[i]) + hi * i32::from(odd[i]);
                    }
                    let u = f32::from(subs[row * blocks + b] & 0x3F);
                    s = (d as f32 * u).mul_add(xs[b], s);
                }
                acc = s.mul_add(sup, acc);
            }
            acc
        }

        /// Both prefill tiles against the scalar mirror, for a `rows` by `cols`
        /// k4 matrix and four tokens.
        fn check(rows: usize, cols: usize) {
            let n = 4usize;
            let size = mcf::quant_payload_size(&[rows as u64, cols as u64], DType::K4)
                .expect("size") as usize;
            let layout = quant_layout(rows, cols, DType::K4, size).expect("layout");
            let mut raw = vec![0u8; size];
            for sb in 0..layout.scale_count {
                let off = layout.scale_off + sb * 2;
                raw[off..off + 2].copy_from_slice(&(0x3800u16 + (sb as u16 % 0x400)).to_le_bytes());
            }
            for b in 0..layout.sub_scale_count {
                raw[layout.sub_scale_off + b] = 1 + (b * 29 % 63) as u8;
            }
            for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
                *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
            }

            let blocks = layout.blocks_per_row;
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
                .collect();
            let mut xq = vec![0i8; n * blocks * BLOCK];
            let mut xs = vec![0.0f32; n * blocks];
            for t in 0..n {
                quantize_activation_blocks(
                    &x[t * cols..(t + 1) * cols],
                    blocks,
                    &mut xs[t * blocks..(t + 1) * blocks],
                    QuantOutputs {
                        q8_pair: Some(&mut xq[t * blocks * BLOCK..(t + 1) * blocks * BLOCK]),
                        ..Default::default()
                    },
                );
            }

            let ld = rows;
            let mut tile = vec![0.0f32; n * rows];
            let mut strip = vec![0.0f32; n * rows];
            // SAFETY: the fixture covers every row, block and token the tiles
            // read, and the host has both features (checked by the caller).
            unsafe {
                k4_tile4_dotprod(&mut tile, ld, &raw, &layout, &xq, &xs, 0, 0, rows);
                k4_tile4_i8mm(&mut strip, ld, &raw, &layout, &xq, &xs, 0, 0, rows);
            }
            for t in 0..n {
                for r in 0..rows {
                    let want = reference_row(
                        &raw,
                        &layout,
                        r,
                        &xq[t * blocks * BLOCK..(t + 1) * blocks * BLOCK],
                        &xs[t * blocks..(t + 1) * blocks],
                    );
                    assert_eq!(
                        tile[t * rows + r].to_bits(),
                        want.to_bits(),
                        "dotprod rows={rows} cols={cols} token {t} row {r}: {} vs {want}",
                        tile[t * rows + r]
                    );
                    assert_eq!(
                        strip[t * rows + r].to_bits(),
                        want.to_bits(),
                        "i8mm rows={rows} cols={cols} token {t} row {r}: {} vs {want} \
                         (dotprod {})",
                        strip[t * rows + r],
                        tile[t * rows + r]
                    );
                }
            }
        }

        /// A single block, a partial superblock, a full superblock plus a
        /// partial one, and row counts with and without a strip remainder.
        #[test]
        fn i8mm_strip_matches_the_dotprod_tile() {
            let f = crate::cpu::features();
            if !f.dotprod || !f.i8mm || !f.neon {
                return;
            }
            for (rows, blocks) in [(9usize, 1usize), (20, 2), (8, 8), (17, 9), (5, 3)] {
                check(rows, blocks * BLOCK);
            }
        }
    }
}

fn matvec_packed4_scalar(dst: &mut [f32], w: &QuantMat<'_>, x: &[f32], layout: &QuantLayout) {
    let blocks = layout.blocks_per_row;
    let mut q = vec![0; blocks * BLOCK];
    let mut x_scales = vec![0.0; blocks];
    quantize_activation_blocks(
        x,
        blocks,
        &mut x_scales,
        QuantOutputs {
            q8: Some(&mut q),
            ..Default::default()
        },
    );
    let mut weights = vec![0; q.len()];
    let mut w_scales = vec![0.0; blocks];
    for (r, out) in dst.iter_mut().enumerate() {
        decode_packed4_row(layout, w.raw, r, &mut weights);
        packed4_row_scales(layout, w.raw, r, &mut w_scales);
        let mut sum = 0.0;
        for (b, (wc, xc)) in weights
            .as_chunks::<BLOCK>()
            .0
            .iter()
            .zip(q.as_chunks::<BLOCK>().0)
            .enumerate()
        {
            let dot: i32 = wc
                .iter()
                .zip(xc)
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum();
            sum += dot as f32 * (w_scales[b] * x_scales[b]);
        }
        *out = sum;
    }
}

/// Dequantizes one embedding row from its Q, K or GQ payload.
pub fn dequantize_row(dst: &mut [f32], w: &QuantMat<'_>, row: usize) -> Result<(), String> {
    if row >= w.rows || dst.len() < w.cols {
        return Err("quantized row out of range or destination too short".into());
    }
    let layout = quant_layout(w.rows, w.cols, w.dtype, w.raw.len())?;
    if layout.family == Family::A {
        let aq_layout = mcf::aq_payload_layout_for(&[w.rows as u64, w.cols as u64], w.dtype)
            .map_err(|e| e.to_string())?;
        return mcf::decode_aq_row(w.raw, &aq_layout, row, &mut dst[..w.cols])
            .map_err(|e| e.to_string());
    }
    if layout.family == Family::C {
        let tc_layout = mcf::tc_payload_layout_for(&[w.rows as u64, w.cols as u64], w.dtype)
            .map_err(|e| e.to_string())?;
        return mcf::decode_tc_row(w.raw, &tc_layout, row, w.cols, &mut dst[..w.cols])
            .map_err(|e| e.to_string());
    }
    let blocks = layout.blocks_per_row;
    let mut scales = vec![0.0; blocks];
    packed4_row_scales(&layout, w.raw, row, &mut scales);
    if matches!(layout.family, Family::N | Family::T) {
        let mut codes = vec![0i8; blocks * BLOCK];
        crate::gemm::layout::decode_row_codes(&layout, w.raw, row, &mut codes)?;
        for (col, slot) in dst[..w.cols].iter_mut().enumerate() {
            *slot = f32::from(codes[col]) * scales[col / BLOCK];
        }
        return Ok(());
    }
    let width = layout.block_data_bytes;
    let start = layout.data_off + row * blocks * width;
    let data = &w.raw[start..start + blocks * width];
    let mut codes = [0; BLOCK];
    for ((out, bytes), scale) in dst[..w.cols]
        .chunks_mut(BLOCK)
        .zip(data.chunks_exact(width))
        .zip(scales)
    {
        if scale == 0.0 && layout.family != Family::G {
            out.fill(0.0);
        } else {
            decode_block(&mut codes, bytes, layout.bits);
            for (slot, code) in out.iter_mut().zip(codes) {
                *slot = f32::from(code) * scale;
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

#[cfg(target_arch = "x86_64")]
impl SendMutPtr {
    #[inline]
    fn as_ptr(self) -> *mut f32 {
        self.0
    }
}

// SAFETY: Parallel pre-quantized workers only write disjoint column ranges
// `dst[r * ld + i0 .. r * ld + i1]` for `r in 0..n` where `[i0, i1)`
// partitions `0..w.rows`.
#[cfg(target_arch = "x86_64")]
unsafe impl Send for SendMutPtr {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for SendMutPtr {}

#[cfg(target_arch = "x86_64")]
fn with_dense_nq4_act<R>(f: impl FnOnce(&mut Nq4ActBatch) -> R) -> R {
    thread_local! {
        static DENSE_NQ4_ACT: std::cell::Cell<Nq4ActBatch> =
            const { std::cell::Cell::new(Nq4ActBatch::new()) };
    }
    struct ActGuard(Nq4ActBatch);
    impl Drop for ActGuard {
        fn drop(&mut self) {
            let cur = std::mem::take(&mut self.0);
            let _ = DENSE_NQ4_ACT.try_with(|cell| {
                let prev = cell.take();
                cell.set(if cur.q8_pair.capacity() >= prev.q8_pair.capacity() {
                    cur
                } else {
                    prev
                });
            });
        }
    }
    let mut guard = ActGuard(DENSE_NQ4_ACT.with(std::cell::Cell::take));
    f(&mut guard.0)
}

#[cfg(target_arch = "x86_64")]
fn matmat_prequant_par(dst: &mut [f32], w: &QuantMat<'_>, act: &Nq4ActBatch, serial: bool) {
    let n = act.n;
    let is_nq4 = can_nq4_prequant(w);
    let work = n.saturating_mul(w.rows).saturating_mul(w.cols);
    let par = !serial && work >= (1 << 17);
    if !par {
        let ok = if is_nq4 {
            matmat_nq4_prequant(dst, w, 0, w.rows, act)
        } else {
            matmat_aq4_prequant(dst, w, 0, w.rows, act)
        };
        debug_assert!(ok);
        return;
    }
    parallel::init();
    let threads = rayon::current_num_threads().max(1).min(w.rows.max(1));
    if threads <= 1 {
        let ok = if is_nq4 {
            matmat_nq4_prequant(dst, w, 0, w.rows, act)
        } else {
            matmat_aq4_prequant(dst, w, 0, w.rows, act)
        };
        debug_assert!(ok);
        return;
    }
    let align = if n == 1 { 8 } else { 4 };
    let per = w.rows.div_ceil(threads).next_multiple_of(align);
    let ld = w.rows;
    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
    (0..w.rows.div_ceil(per)).into_par_iter().for_each(|t| {
        let i0 = t * per;
        let i1 = (i0 + per).min(w.rows);
        let width = i1 - i0;
        // SAFETY: `dst` holds at least `n * ld` floats with `ld = w.rows`.
        // Worker `t` writes only `dst[r * ld + i0 .. r * ld + i1]` across
        // `r in 0..n`; because `[i0, i1)` partitions `0..w.rows`, all worker
        // writes are strictly non-overlapping.
        let ok = unsafe {
            let col_ptr = dst_ptr.as_ptr().add(i0);
            if is_nq4 {
                matmat_nq4_prequant_raw(col_ptr, ld, w, i0, width, act)
            } else {
                matmat_aq4_prequant_raw(col_ptr, ld, w, i0, width, act)
            }
        };
        debug_assert!(ok);
    });
}

fn matmat_quant_impl(dst: &mut [f32], w: &QuantMat<'_>, x: &[f32], n: usize, serial: bool) {
    if w.rows == 0 || w.cols == 0 || n == 0 {
        return;
    }
    assert!(
        can_batch_quant(w),
        "matmat: MatMatQuant needs a cached int8 or packed 4-bit quant weight on an AVX2 host"
    );
    assert!(
        dst.len() >= n * w.rows && x.len() >= n * w.cols,
        "matmat shape mismatch"
    );

    #[cfg(target_arch = "x86_64")]
    if w.cache.is_none() && (can_nq4_prequant(w) || can_aq4_prequant(w)) {
        let work = n.saturating_mul(w.rows).saturating_mul(w.cols);
        let par = !serial && work >= (1 << 17);
        with_dense_nq4_act(|act| {
            act.quantize_rows(x, n, w.cols, par);
            matmat_prequant_par(dst, w, act, serial);
        });
        return;
    }

    let blocks = w.cols / 32;
    let needs = Needs::for_weight(w);
    let chunk_n = activation_table_chunk_rows(blocks);
    if n > chunk_n {
        let mut tok0 = 0usize;
        while tok0 < n {
            let cur = (n - tok0).min(chunk_n);
            matmat_quant_impl(
                &mut dst[tok0 * w.rows..(tok0 + cur) * w.rows],
                w,
                &x[tok0 * w.cols..(tok0 + cur) * w.cols],
                cur,
                serial,
            );
            tok0 += cur;
        }
        return;
    }
    let work = n.saturating_mul(w.rows).saturating_mul(w.cols);
    if serial || work < (1 << 17) {
        let tables = ActivationTables::build(x, n, blocks, needs, false);
        matmat_quant_range(dst, w.rows, w, &tables, n, 0, w.rows);
        return;
    }

    parallel::init();
    let threads = rayon::current_num_threads().max(1).min(w.rows.max(1));
    if threads <= 1 {
        let tables = ActivationTables::build(x, n, blocks, needs, false);
        matmat_quant_range(dst, w.rows, w, &tables, n, 0, w.rows);
        return;
    }
    // Quantise the activation rows in parallel; a serial build would dominate
    // the all-core path.
    let tables = ActivationTables::build(x, n, blocks, needs, true);
    // The repacked kernels consume whole 8-row groups, so a parallel split
    // must not straddle one. Every chunk start is therefore a multiple of 8;
    // the final chunk also owns any R % 8 tail.
    let per = if signed_weights(w).is_none() && valid_packed4x8(w).is_some() {
        let groups = (w.rows / 8).max(1);
        let chunks = threads.min(groups);
        (groups.div_ceil(chunks) * 8).max(8)
    } else {
        w.rows.div_ceil(threads)
    };
    let parts: Vec<Vec<f32>> = (0..w.rows.div_ceil(per))
        .into_par_iter()
        .map(|t| {
            let i0 = t * per;
            let i1 = (i0 + per).min(w.rows);
            let width = i1 - i0;
            let mut buf = vec![0.0f32; n * width];
            matmat_quant_range(&mut buf, width, w, &tables, n, i0, i1);
            buf
        })
        .collect();
    for (t, buf) in parts.iter().enumerate() {
        let i0 = t * per;
        let i1 = (i0 + per).min(w.rows);
        let width = i1 - i0;
        for (r, row) in buf.chunks_exact(width).enumerate() {
            dst[r * w.rows + i0..r * w.rows + i1].copy_from_slice(row);
        }
    }
}

/// Computes weight rows `[i0, i1)` into a buffer whose row stride is `ld`
/// (column `i` lives at `i - i0`).
fn matmat_quant_range(
    dst: &mut [f32],
    ld: usize,
    w: &QuantMat<'_>,
    t: &ActivationTables,
    n: usize,
    i0: usize,
    i1: usize,
) {
    let blocks = w.cols / 32;
    if let Some(weights) = signed_weights(w) {
        cached_range(dst, ld, &t.rows, weights, n, blocks, i0, i1);
        return;
    }
    let _layout = match quant_layout(w.rows, w.cols, w.dtype, w.raw.len()) {
        Ok(layout) => layout,
        Err(err) => panic!("{err}"),
    };
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: `can_batch_quant` has established AVX2 and a packed
            // 4-bit layout; the kernels bounds-check their own slices.
            unsafe {
                packed_avx2_range(dst, ld, w, t, n, i0, i1, &_layout);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cpu::features().neon {
            neon_packed4::matmat_range(
                dst,
                ld,
                w.raw,
                &_layout,
                &t.q8_pair,
                &t.rows.scales,
                n,
                i0,
                i1,
                cpu::features().dotprod,
            );
            return;
        }
    }
    // `can_batch_quant` requires AVX2 or NEON for packed weights, so this is
    // only reached on a host where the public entry point already panicked.
    unreachable!("packed quant kernels require AVX2 or NEON");
}

/// [`cached_range`] on zmm lanes: sixteen weight rows per tile, every
/// activation row against them. Same per-output block-order fold, so the
/// result equals the 256-bit shapes bit for bit.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn cached_range_zmm(
    dst: &mut [f32],
    ld: usize,
    rows: &QuantRows,
    weights: SignedWeights<'_>,
    n: usize,
    blocks: usize,
    i0: usize,
    i1: usize,
) {
    #[derive(Default)]
    struct ZmmScratch {
        qbuf: Vec<i8>,
        sbuf: Vec<f32>,
        tmp: Vec<f32>,
        x_bias: Vec<i32>,
    }
    thread_local! {
        static ZMM_SCRATCH: std::cell::RefCell<ZmmScratch> =
            std::cell::RefCell::new(ZmmScratch::default());
    }
    let row_len = blocks * BLOCK;
    ZMM_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let ZmmScratch {
            qbuf,
            sbuf,
            tmp,
            x_bias,
        } = &mut *guard;
        if !matches!(weights, SignedWeights::Int8(_)) && qbuf.len() < 16 * row_len {
            qbuf.resize(16 * row_len, 0);
        }
        sbuf.resize(16 * blocks, 0.0);
        tmp.resize(blocks, 0.0);
        x_bias.resize(n * blocks, 0);
        for (bias, block) in x_bias.iter_mut().zip(rows.q8.as_chunks::<BLOCK>().0) {
            *bias = 128 * block.iter().map(|&v| i32::from(v)).sum::<i32>();
        }
        let mut i = i0;
        while i < i1 {
            let valid = (i1 - i).min(16);
            let mut ptrs = [std::ptr::null::<i8>(); 16];
            for l in 0..valid {
                let slot = &mut sbuf[l * blocks..(l + 1) * blocks];
                ptrs[l] = match weights {
                    SignedWeights::Int8(w) => {
                        slot.copy_from_slice(w.scale_row(i + l, blocks, tmp));
                        w.q[(i + l) * row_len..(i + l + 1) * row_len].as_ptr()
                    }
                    decoded => {
                        let q = &mut qbuf[l * row_len..(l + 1) * row_len];
                        decoded.decode_row(i + l, blocks, q, slot);
                        q.as_ptr()
                    }
                };
            }
            for l in valid..16 {
                ptrs[l] = ptrs[valid - 1];
            }
            // SAFETY: zmm VNNI was detected by the caller; each pointer covers
            // a `blocks * 32` row, `sbuf` holds 16 rows of scales and the
            // activation tables cover `n` rows.
            unsafe {
                avx512::int8_tile(
                    dst,
                    ld,
                    i - i0,
                    valid,
                    &ptrs,
                    sbuf,
                    &rows.q8,
                    &rows.scales,
                    x_bias,
                    n,
                    blocks,
                );
            }
            i += 16;
        }
    });
}

/// Cached int8 path over the element-order int8 cache.
///
/// Every output is `sum += f32(dot_b) * (w_scale_b * x_scale_b)` folded in
/// block order with a separate multiply and add; only the integer block dots
/// (exact) and the grouping of independent outputs differ between the shapes
/// below:
///
/// - activation rows in groups of four: two weight rows at a time in a 2x4
///   lane layout;
/// - the remaining `n % 4` activation rows: eight weight rows per pass, one
///   weight row per lane, so a block's eight dots share one reduction tree;
/// - weight rows left over from either: the single-row fold.
#[allow(clippy::too_many_arguments)]
fn cached_range(
    dst: &mut [f32],
    ld: usize,
    rows: &QuantRows,
    weights: SignedWeights<'_>,
    n: usize,
    blocks: usize,
    i0: usize,
    i1: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if cpu::features().zmm_vnni() && n >= ZMM_MIN_TOKENS {
        cached_range_zmm(dst, ld, rows, weights, n, blocks, i0, i1);
        return;
    }
    #[derive(Default)]
    struct CachedRangeScratch {
        sbuf0: Vec<f32>,
        sbuf1: Vec<f32>,
        dec_qbuf: Vec<i8>,
        dec_sbuf: Vec<f32>,
        sums: Vec<f32>,
        ws8: Vec<f32>,
        dots: Vec<i32>,
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<CachedRangeScratch> =
            std::cell::RefCell::new(CachedRangeScratch::default());
    }

    let row_len = blocks * BLOCK;
    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.sbuf0.len() < blocks {
            sc.sbuf0.resize(blocks, 0.0);
        }
        if sc.sbuf1.len() < blocks {
            sc.sbuf1.resize(blocks, 0.0);
        }
        if sc.dots.len() < blocks {
            sc.dots.resize(blocks, 0);
        }
        let max_rows = if matches!(weights, SignedWeights::Int8(_)) {
            0
        } else if !n.is_multiple_of(4) && cpu::features().avx2 {
            8
        } else {
            2
        };
        if sc.dec_qbuf.len() < max_rows * row_len {
            sc.dec_qbuf.resize(max_rows * row_len, 0);
        }
        if sc.dec_sbuf.len() < max_rows * blocks {
            sc.dec_sbuf.resize(max_rows * blocks, 0.0);
        }
        let grouped = n / 4 * 4;
        if grouped > 0 && sc.sums.len() < 2 * grouped {
            sc.sums.resize(2 * grouped, 0.0);
        }
        if grouped < n && sc.ws8.len() < blocks * 8 {
            sc.ws8.resize(blocks * 8, 0.0);
        }
        // `dec_sbuf` and `ws8` exist for the x86_64 eight-row tail path only.
        #[cfg(target_arch = "x86_64")]
        let CachedRangeScratch {
            sbuf0,
            sbuf1,
            dec_qbuf,
            dec_sbuf,
            sums,
            ws8,
            dots,
        } = &mut *sc;
        #[cfg(not(target_arch = "x86_64"))]
        let CachedRangeScratch {
            sbuf0,
            sbuf1,
            dec_qbuf,
            sums,
            dots,
            ..
        } = &mut *sc;

        if grouped > 0 {
            let mut i = i0;
            while i + 1 < i1 {
                match weights {
                    SignedWeights::Int8(w) => {
                        let w0 = &w.q[i * row_len..(i + 1) * row_len];
                        let w1 = &w.q[(i + 1) * row_len..(i + 2) * row_len];
                        pair_accumulate(
                            w0,
                            w.scale_row(i, blocks, &mut sbuf0[..blocks]),
                            w1,
                            w.scale_row(i + 1, blocks, &mut sbuf1[..blocks]),
                            &rows.q8,
                            &rows.scales,
                            grouped,
                            blocks,
                            &mut sums[..2 * grouped],
                        );
                    }
                    decoded => {
                        decoded.decode_row(
                            i,
                            blocks,
                            &mut dec_qbuf[..row_len],
                            &mut sbuf0[..blocks],
                        );
                        decoded.decode_row(
                            i + 1,
                            blocks,
                            &mut dec_qbuf[row_len..2 * row_len],
                            &mut sbuf1[..blocks],
                        );
                        pair_accumulate(
                            &dec_qbuf[..row_len],
                            &sbuf0[..blocks],
                            &dec_qbuf[row_len..2 * row_len],
                            &sbuf1[..blocks],
                            &rows.q8,
                            &rows.scales,
                            grouped,
                            blocks,
                            &mut sums[..2 * grouped],
                        );
                    }
                }
                for r in 0..grouped {
                    dst[r * ld + (i - i0)] = sums[2 * r];
                    dst[r * ld + (i - i0) + 1] = sums[2 * r + 1];
                }
                i += 2;
            }
            if i < i1 {
                let (wi, si) = weights.row_slices(i, blocks, dec_qbuf, sbuf0);
                single_row_fold(
                    dst,
                    ld,
                    rows,
                    wi,
                    si,
                    0..grouped,
                    blocks,
                    i - i0,
                    &mut dots[..blocks],
                );
            }
        }

        if grouped < n {
            let mut i = i0;
            #[cfg(target_arch = "x86_64")]
            {
                let f = cpu::features();
                if f.avx2 {
                    let tail = n - grouped;
                    let mut out = [[0.0f32; 8]; 3];
                    while i + 8 <= i1 {
                        let w8: [&[i8]; 8] = match weights {
                            SignedWeights::Int8(w) => {
                                for j in 0..8 {
                                    let s_row = w.scale_row(i + j, blocks, &mut sbuf0[..blocks]);
                                    for (b, &v) in s_row.iter().enumerate() {
                                        ws8[b * 8 + j] = v;
                                    }
                                }
                                std::array::from_fn(|j| {
                                    &w.q[(i + j) * row_len..(i + j + 1) * row_len]
                                })
                            }
                            decoded => {
                                for j in 0..8 {
                                    let (qs, ss) = (
                                        &mut dec_qbuf[j * row_len..(j + 1) * row_len],
                                        &mut dec_sbuf[j * blocks..(j + 1) * blocks],
                                    );
                                    decoded.decode_row(i + j, blocks, qs, ss);
                                    for (b, &v) in ss.iter().enumerate() {
                                        ws8[b * 8 + j] = v;
                                    }
                                }
                                let ptr = dec_qbuf.as_ptr();
                                // SAFETY: `dec_qbuf` has `8 * row_len` immutable elements for this call.
                                unsafe {
                                    std::array::from_fn(|j| {
                                        std::slice::from_raw_parts(ptr.add(j * row_len), row_len)
                                    })
                                }
                            }
                        };
                        // SAFETY: avx2 (and avxvnni for the VNNI form) was
                        // detected; every weight row holds `blocks*32` bytes,
                        // `ws8` holds `blocks*8` scales, the activation tables
                        // hold `n` rows, and `out` has room for the `n % 4 <= 3`
                        // tail rows.
                        unsafe {
                            if f.avxvnni {
                                avx2::rows8_accumulate_vnni(
                                    &w8,
                                    &ws8[..blocks * 8],
                                    &rows.q8,
                                    &rows.scales,
                                    grouped,
                                    tail,
                                    blocks,
                                    &mut out,
                                );
                            } else {
                                avx2::rows8_accumulate(
                                    &w8,
                                    &ws8[..blocks * 8],
                                    &rows.q8,
                                    &rows.scales,
                                    grouped,
                                    tail,
                                    blocks,
                                    &mut out,
                                );
                            }
                        }
                        for (t, lanes) in out[..tail].iter().enumerate() {
                            let r = grouped + t;
                            dst[r * ld + (i - i0)..r * ld + (i - i0) + 8].copy_from_slice(lanes);
                        }
                        i += 8;
                    }
                }
            }
            while i < i1 {
                let (wi, si) = weights.row_slices(i, blocks, dec_qbuf, sbuf0);
                single_row_fold(
                    dst,
                    ld,
                    rows,
                    wi,
                    si,
                    grouped..n,
                    blocks,
                    i - i0,
                    &mut dots[..blocks],
                );
                i += 1;
            }
        }
    });
}

/// One weight row against activation rows `rs`: exact block dots, then the
/// block-order fold. `col` is the output column within `dst`.
#[allow(clippy::too_many_arguments)]
fn single_row_fold(
    dst: &mut [f32],
    ld: usize,
    rows: &QuantRows,
    w: &[i8],
    ws: &[f32],
    rs: std::ops::Range<usize>,
    blocks: usize,
    col: usize,
    dots: &mut [i32],
) {
    for r in rs {
        let x_row = &rows.q8[r * blocks * BLOCK..(r + 1) * blocks * BLOCK];
        block_dots(w, x_row, dots);
        let x_scales = &rows.scales[r * blocks..(r + 1) * blocks];
        let mut sum = 0.0f32;
        for b in 0..blocks {
            // Keep the multiply and add separate (`sum += dots * (ws * xs)`),
            // rather than contracting into FMA.
            let block = (dots[b] as f32) * (ws[b] * x_scales[b]);
            sum += block;
        }
        dst[r * ld + col] = sum;
    }
}

/// Fills `out[b*8 + j]` with row `r + j`'s block-`b` weight scale for the eight
/// consecutive packed rows starting at `r`.
///
/// For k-family rows whose width is a multiple of eight, one superblock (eight
/// blocks) of all eight rows is computed with a vectorised 8x8 transpose
/// because it dominates the small-batch repacked kernel. The scalar arm is
/// bit-identical except for the sign of a zero (which a fresh float sum cannot
/// observe).
#[cfg(target_arch = "x86_64")]
fn packed4_group_weight_scales(
    layout: &QuantLayout,
    raw: &[u8],
    r: usize,
    out: &mut [f32],
    tmp: &mut [f32],
) {
    let bpr = layout.blocks_per_row;
    if layout.family == crate::gemm::layout::Family::K && bpr.is_multiple_of(8) {
        let scale_end = layout.scale_off + layout.scale_count * 2;
        let sub_end = layout.sub_scale_off + layout.sub_scale_count;
        if let (Some(scales_raw), Some(sub_raw)) = (
            raw.get(layout.scale_off..scale_end),
            raw.get(layout.sub_scale_off..sub_end),
        ) {
            #[cfg(target_arch = "x86_64")]
            {
                if cpu::features().avx2 {
                    // SAFETY: avx2 was detected; the scale and sub-scale
                    // regions cover every row and block this call reads.
                    unsafe {
                        avx2::group_weight_scales_k(out, scales_raw, sub_raw, r, bpr);
                    }
                    return;
                }
            }
            let _ = (scales_raw, sub_raw);
        }
    }
    for j in 0..8 {
        packed4_row_scales(layout, raw, r + j, &mut tmp[..bpr]);
        for b in 0..bpr {
            out[b * 8 + j] = tmp[b];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn packed_avx2_range(
    dst: &mut [f32],
    ld: usize,
    w: &QuantMat<'_>,
    t: &ActivationTables,
    n: usize,
    i0: usize,
    i1: usize,
    layout: &QuantLayout,
) {
    let blocks = layout.blocks_per_row;
    let cols = blocks * BLOCK;
    let data = &w.raw[layout.data_off..layout.data_off + layout.data_bytes];
    let row_bytes = blocks * 16;
    let grouped = valid_packed4x8(w);
    let vnni = cpu::features().avxvnni;
    let zmm = cpu::features().zmm_vnni() && n >= ZMM_MIN_TOKENS;
    let mut i = i0;

    if let Some(p4) = grouped
        && i0.is_multiple_of(8)
        && p4.groups > 0
    {
        let mut w_scales = vec![0.0f32; blocks * 8];
        let mut w_scales_next = vec![0.0f32; blocks * 8];
        let mut scale_tmp = vec![0.0f32; blocks];
        let mut quads_done = false;
        while i + 7 < i1 && i / 8 < p4.groups {
            packed4_group_weight_scales(layout, w.raw, i, &mut w_scales, &mut scale_tmp);
            let g = i / 8;
            let w_data = &p4.data[g * blocks * 128..(g + 1) * blocks * 128];
            let mut r = 0;
            if std::mem::take(&mut quads_done) {
                r = n / 4 * 4;
            } else if zmm && i + 15 < i1 && g + 1 < p4.groups {
                // Two groups per zmm pass; the next iteration only finishes
                // the `n % 4` tail tokens of its own group.
                packed4_group_weight_scales(
                    layout,
                    w.raw,
                    i + 8,
                    &mut w_scales_next,
                    &mut scale_tmp,
                );
                let w_next = &p4.data[(g + 1) * blocks * 128..(g + 2) * blocks * 128];
                while r + 3 < n {
                    let mut out = [0.0f32; 64];
                    // SAFETY: zmm VNNI was detected; both groups hold
                    // blocks*128 bytes and blocks*8 scales, and the quad
                    // tables hold blocks*32 int32 and blocks*8 u32.
                    unsafe {
                        avx512::repacked_16x4(
                            w_data,
                            w_next,
                            &w_scales,
                            &w_scales_next,
                            &t.quad_act[(r / 4) * blocks * 32..],
                            &t.quad_meta[(r / 4) * blocks * 8..],
                            &mut out,
                        );
                    }
                    for m in 0..4 {
                        dst[(r + m) * ld + (i - i0)..][..16].copy_from_slice(&out[m * 16..][..16]);
                    }
                    r += 4;
                }
                quads_done = true;
            }
            while r + 3 < n {
                let mut out = [0.0f32; 32];
                // SAFETY: the group data holds blocks*128 bytes, the quad
                // tables hold blocks*32 int32 and blocks*8 u32, and
                // `w_scales` holds blocks*8 f32 for this group.
                unsafe {
                    if vnni {
                        avx2::repacked_8x4_vnni(
                            w_data,
                            &w_scales,
                            &t.quad_act[(r / 4) * blocks * 32..],
                            &t.quad_meta[(r / 4) * blocks * 8..],
                            &mut out,
                        );
                    } else {
                        avx2::repacked_8x4(
                            w_data,
                            &w_scales,
                            &t.quad_act[(r / 4) * blocks * 32..],
                            &t.quad_meta[(r / 4) * blocks * 8..],
                            &mut out,
                        );
                    }
                }
                for m in 0..4 {
                    for j in 0..8 {
                        dst[(r + m) * ld + (i - i0) + j] = out[m * 8 + j];
                    }
                }
                r += 4;
            }
            if r + 1 < n {
                let mut out = [0.0f32; 16];
                // SAFETY: the tail pair tables hold blocks*16 int32 and
                // blocks*8 u32.
                unsafe {
                    if vnni {
                        avx2::repacked_8x2_vnni(
                            w_data,
                            &w_scales,
                            &t.tail_pair_act,
                            &t.tail_pair_meta,
                            &mut out,
                        );
                    } else {
                        avx2::repacked_8x2(
                            w_data,
                            &w_scales,
                            &t.tail_pair_act,
                            &t.tail_pair_meta,
                            &mut out,
                        );
                    }
                }
                for m in 0..2 {
                    for j in 0..8 {
                        dst[(r + m) * ld + (i - i0) + j] = out[m * 8 + j];
                    }
                }
                r += 2;
            }
            if r < n {
                let mut out = [0.0f32; 8];
                // SAFETY: row `r`'s q32 slice holds blocks*8 int32 and the
                // odd-row metadata holds blocks*8 u32.
                unsafe {
                    if vnni {
                        avx2::repacked_8x1_vnni(
                            w_data,
                            &w_scales,
                            &t.q32[r * blocks * 8..(r + 1) * blocks * 8],
                            &t.odd_row_meta,
                            &mut out,
                        );
                    } else {
                        avx2::repacked_8x1(
                            w_data,
                            &w_scales,
                            &t.q32[r * blocks * 8..(r + 1) * blocks * 8],
                            &t.odd_row_meta,
                            &mut out,
                        );
                    }
                }
                for j in 0..8 {
                    dst[r * ld + (i - i0) + j] = out[j];
                }
            }
            i += 8;
        }
    }

    if i == i1 {
        return;
    }
    if n == 1 {
        let mut ws = vec![0.0; blocks];
        let dot = if vnni {
            avx2::packed_decode_row_vnni
        } else {
            avx2::packed_decode_row
        };
        for (r, out) in (i..i1).zip(&mut dst[i - i0..]) {
            packed4_row_scales(layout, w.raw, r, &mut ws);
            // SAFETY: ISA detection selected the function and all slices cover one row.
            *out = unsafe {
                dot(
                    &data[r * row_bytes..(r + 1) * row_bytes],
                    &ws,
                    &t.q8_pair,
                    &t.rows.scales,
                    &t.bias,
                )
            };
        }
        return;
    }
    // Remaining (or all) rows run the per-row-pair packed kernels.
    let mut u0 = vec![0u8; cols];
    let mut u1 = vec![0u8; cols];
    let mut ws0 = vec![0.0f32; blocks];
    let mut ws1 = vec![0.0f32; blocks];
    let mut w_quads = vec![0.0f32; blocks * 8];
    let mut w_pairs = vec![0.0f32; blocks * 4];
    while i + 1 < i1 {
        // SAFETY: row `i`'s payload holds blocks*16 bytes and both scratch
        // rows hold blocks*32 bytes.
        unsafe {
            avx2::decode_packed4_row_unsigned(
                &mut u0,
                &data[i * row_bytes..(i + 1) * row_bytes],
                blocks,
            );
            avx2::decode_packed4_row_unsigned(
                &mut u1,
                &data[(i + 1) * row_bytes..(i + 2) * row_bytes],
                blocks,
            );
        }
        packed4_row_scales(layout, w.raw, i, &mut ws0);
        packed4_row_scales(layout, w.raw, i + 1, &mut ws1);
        for b in 0..blocks {
            let (a, d) = (ws0[b], ws1[b]);
            w_quads[8 * b..8 * b + 4].copy_from_slice(&[a, a, d, d]);
            w_quads[8 * b + 4..8 * b + 8].copy_from_slice(&[a, a, d, d]);
            w_pairs[4 * b..4 * b + 4].copy_from_slice(&[a, a, d, d]);
        }
        let mut r = 0;
        while r + 3 < n {
            let x0 = &t.q8_pair[r * cols..(r + 1) * cols];
            let x1 = &t.q8_pair[(r + 1) * cols..(r + 2) * cols];
            let x2 = &t.q8_pair[(r + 2) * cols..(r + 3) * cols];
            let x3 = &t.q8_pair[(r + 3) * cols..(r + 4) * cols];
            let mut out = [0.0f32; 8];
            // SAFETY: the four activation rows hold cols bytes each, the
            // weight tables blocks*8 f32, and the quad tables blocks*8
            // elements for group r/4.
            unsafe {
                avx2::packed_2x4(
                    &u0,
                    &u1,
                    x0,
                    x1,
                    x2,
                    x3,
                    &w_quads,
                    &t.quad_scales[(r / 4) * blocks * 8..],
                    &t.quad_bias[(r / 4) * blocks * 8..],
                    &mut out,
                );
            }
            dst[r * ld + (i - i0)] = out[0];
            dst[(r + 1) * ld + (i - i0)] = out[1];
            dst[r * ld + (i - i0) + 1] = out[2];
            dst[(r + 1) * ld + (i - i0) + 1] = out[3];
            dst[(r + 2) * ld + (i - i0)] = out[4];
            dst[(r + 3) * ld + (i - i0)] = out[5];
            dst[(r + 2) * ld + (i - i0) + 1] = out[6];
            dst[(r + 3) * ld + (i - i0) + 1] = out[7];
            r += 4;
        }
        if r + 1 < n {
            let x0 = &t.q8_pair[r * cols..(r + 1) * cols];
            let x1 = &t.q8_pair[(r + 1) * cols..(r + 2) * cols];
            let mut out = [0.0f32; 4];
            // SAFETY: as for the 2x4 call, with blocks*4 pair elements.
            unsafe {
                avx2::packed_2x2(
                    &u0,
                    &u1,
                    x0,
                    x1,
                    &w_pairs,
                    &t.tail_pair_scales,
                    &t.tail_pair_bias,
                    &mut out,
                );
            }
            dst[r * ld + (i - i0)] = out[0];
            dst[(r + 1) * ld + (i - i0)] = out[1];
            dst[r * ld + (i - i0) + 1] = out[2];
            dst[(r + 1) * ld + (i - i0) + 1] = out[3];
            r += 2;
        }
        if r < n {
            let x = &t.q8_pair[r * cols..(r + 1) * cols];
            let xs = &t.rows.scales[r * blocks..(r + 1) * blocks];
            let xb = &t.bias[r * blocks..(r + 1) * blocks];
            // SAFETY: both weight rows and the activation row hold cols
            // elements; scale and bias hold blocks.
            let d0 = unsafe { avx2::packed_unsigned_row(&u0, &ws0, x, xs, xb) };
            let d1 = unsafe { avx2::packed_unsigned_row(&u1, &ws1, x, xs, xb) };
            dst[r * ld + (i - i0)] = d0;
            dst[r * ld + (i - i0) + 1] = d1;
        }
        i += 2;
    }
    if i < i1 {
        // SAFETY: row `i`'s payload holds blocks*16 bytes.
        unsafe {
            avx2::decode_packed4_row_unsigned(
                &mut u0,
                &data[i * row_bytes..(i + 1) * row_bytes],
                blocks,
            );
        }
        packed4_row_scales(layout, w.raw, i, &mut ws0);
        for r in 0..n {
            let x = &t.q8_pair[r * cols..(r + 1) * cols];
            let xs = &t.rows.scales[r * blocks..(r + 1) * blocks];
            let xb = &t.bias[r * blocks..(r + 1) * blocks];
            // SAFETY: the row buffers hold cols elements; scale and bias hold
            // blocks.
            let d = unsafe { avx2::packed_unsigned_row(&u0, &ws0, x, xs, xb) };
            dst[r * ld + (i - i0)] = d;
        }
    }
}

/// Accumulates two weight rows against `n` activation rows (a multiple of
/// four), block-major so each weight block is loaded once for all rows. `sums[2*r]` and
/// `sums[2*r+1]` are the two outputs for activation row `r`; the float fold
/// stays in block order, one independent accumulator per output.
#[allow(clippy::too_many_arguments)]
fn pair_accumulate(
    w0: &[i8],
    ws0: &[f32],
    w1: &[i8],
    ws1: &[f32],
    q8: &[i8],
    x_scales: &[f32],
    n: usize,
    blocks: usize,
    sums: &mut [f32],
) {
    debug_assert_eq!(n % 4, 0, "pair_accumulate takes whole groups of four rows");
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx2 {
            // SAFETY: avx2 (and avxvnni for the VNNI form) was detected; all
            // four weight buffers hold `blocks*32` elements, `q8` holds `n`
            // such rows and `sums` holds `2*n`.
            unsafe {
                if f.avxvnni {
                    avx2::pair_accumulate_vnni(w0, ws0, w1, ws1, q8, x_scales, n, blocks, sums);
                } else {
                    avx2::pair_accumulate(w0, ws0, w1, ws1, q8, x_scales, n, blocks, sums);
                }
            }
            return;
        }
    }
    sums[..2 * n].fill(0.0);
    for b in 0..blocks {
        let base = b * BLOCK;
        for r in 0..n {
            let mut d0 = 0i32;
            let mut d1 = 0i32;
            let xb = r * blocks * BLOCK + base;
            for k in 0..BLOCK {
                let xv = i32::from(q8[xb + k]);
                d0 += i32::from(w0[base + k]) * xv;
                d1 += i32::from(w1[base + k]) * xv;
            }
            let xs = x_scales[r * blocks + b];
            sums[2 * r] += (d0 as f32) * (ws0[b] * xs);
            sums[2 * r + 1] += (d1 as f32) * (ws1[b] * xs);
        }
    }
}

/// `out[b] = exact int32 dot of block b`, for signed int8 weights and signed
/// int8 activations.
fn block_dots(w: &[i8], x: &[i8], out: &mut [i32]) {
    let blocks = out.len();
    if blocks == 0 {
        return;
    }
    assert!(
        w.len() >= blocks * BLOCK && x.len() >= blocks * BLOCK,
        "quant row too short"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: avx2 was detected; the length check above guarantees
            // every block reads 32 bytes from each input.
            unsafe { avx2::block_dots(w, x, out) };
            return;
        }
    }
    for (b, slot) in out.iter_mut().enumerate() {
        let base = b * BLOCK;
        let mut sum = 0i32;
        for i in 0..BLOCK {
            sum += i32::from(w[base + i]) * i32::from(x[base + i]);
        }
        *slot = sum;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::BLOCK;
    use super::fp16_to_f32;
    use crate::quant::{Aq4Weights, NQ4_BLOCK_BYTES, Nq4Weights};
    use core::arch::x86_64::*;

    /// Fills `out[b*8 + j] = weight_scale[r + j][b]` for a k-family group
    /// whose blocks per row is a multiple of eight: one superblock (eight
    /// blocks) of all eight rows is computed as eight 8-wide rows and
    /// transposed into block-major order.
    ///
    /// The mul-then-mask order (`super * (u6 / 32)`, masked by `u6 != 0`)
    /// can yield a signed zero when the superblock scale is zero, which a fresh
    /// float sum cannot observe.
    #[target_feature(enable = "avx2")]
    pub unsafe fn group_weight_scales_k(
        out: &mut [f32],
        scales_raw: &[u8],
        sub_raw: &[u8],
        r: usize,
        bpr: usize,
    ) {
        let spr = bpr / 8;
        let low6 = _mm256_set1_epi32(0x3F);
        let zero_i = _mm256_setzero_si256();
        let inv32 = _mm256_set1_ps(1.0 / 32.0);
        // SAFETY: the caller guarantees the f16 scale row and the sub-scale
        // rows cover all `bpr` blocks of the eight rows starting at `r`; the
        // eight 8-byte sub-scale loads and the 64-float stores per superblock
        // stay inside their slices.
        unsafe {
            for sb in 0..spr {
                let mut rows = [_mm256_setzero_ps(); 8];
                for (j, row) in rows.iter_mut().enumerate() {
                    let soff = ((r + j) * spr + sb) * 2;
                    let lo = *scales_raw.get_unchecked(soff) as u16;
                    let hi = *scales_raw.get_unchecked(soff + 1) as u16;
                    let sv = _mm256_set1_ps(fp16_to_f32(lo | (hi << 8)));
                    let off = (r + j) * bpr + sb * 8;
                    let bytes = _mm_loadl_epi64(sub_raw.as_ptr().add(off).cast::<__m128i>());
                    let u6 = _mm256_and_si256(_mm256_cvtepu8_epi32(bytes), low6);
                    let q = _mm256_mul_ps(_mm256_cvtepi32_ps(u6), inv32);
                    let keep = _mm256_castsi256_ps(_mm256_cmpgt_epi32(u6, zero_i));
                    *row = _mm256_and_ps(_mm256_mul_ps(sv, q), keep);
                }

                // 8x8 f32 transpose: row j holds blocks 0..7 of weight row j.
                let t0 = _mm256_unpacklo_ps(rows[0], rows[1]);
                let t1 = _mm256_unpackhi_ps(rows[0], rows[1]);
                let t2 = _mm256_unpacklo_ps(rows[2], rows[3]);
                let t3 = _mm256_unpackhi_ps(rows[2], rows[3]);
                let t4 = _mm256_unpacklo_ps(rows[4], rows[5]);
                let t5 = _mm256_unpackhi_ps(rows[4], rows[5]);
                let t6 = _mm256_unpacklo_ps(rows[6], rows[7]);
                let t7 = _mm256_unpackhi_ps(rows[6], rows[7]);
                let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
                let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
                let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
                let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
                let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
                let cols = [
                    _mm256_permute2f128_ps(s0, s4, 0x20),
                    _mm256_permute2f128_ps(s1, s5, 0x20),
                    _mm256_permute2f128_ps(s2, s6, 0x20),
                    _mm256_permute2f128_ps(s3, s7, 0x20),
                    _mm256_permute2f128_ps(s0, s4, 0x31),
                    _mm256_permute2f128_ps(s1, s5, 0x31),
                    _mm256_permute2f128_ps(s2, s6, 0x31),
                    _mm256_permute2f128_ps(s3, s7, 0x31),
                ];
                for (k, col) in cols.iter().enumerate() {
                    _mm256_storeu_ps(out.as_mut_ptr().add((sb * 8 + k) * 8), *col);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn extend_i8x16(p: *const i8) -> __m256i {
        // SAFETY: the caller guarantees 16 readable bytes at `p`.
        unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i)) }
    }

    #[inline(always)]
    unsafe fn reduce8(v: __m256i) -> i32 {
        let mut lanes = [0i32; 8];
        // SAFETY: `lanes` is eight i32 wide.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), v) };
        // Integer addition is exact; the float scale fold above is what must
        // keep its order.
        lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn block_dots(w: &[i8], x: &[i8], out: &mut [i32]) {
        // SAFETY: the caller checked both inputs hold `out.len() * 32`
        // elements; each block reads exactly 32 bytes of each.
        unsafe {
            for (b, slot) in out.iter_mut().enumerate() {
                let base = b * BLOCK;
                let w0 = extend_i8x16(w.as_ptr().add(base));
                let w1 = extend_i8x16(w.as_ptr().add(base + 16));
                let x0 = extend_i8x16(x.as_ptr().add(base));
                let x1 = extend_i8x16(x.as_ptr().add(base + 16));
                let p0 = _mm256_madd_epi16(w0, x0);
                let p1 = _mm256_madd_epi16(w1, x1);
                *slot = reduce8(_mm256_add_epi32(p0, p1));
            }
        }
    }

    #[inline(always)]
    unsafe fn hsum8_epi32(v: __m256i) -> i32 {
        // SAFETY: pure register work on a 256-bit vector.
        unsafe {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256(v, 1);
            let mut s = _mm_add_epi32(lo, hi);
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            _mm_cvtsi128_si32(s)
        }
    }

    /// Reduces eight 8-lane block-dot vectors to one integer vector holding
    /// their eight totals in order `[a0,a1,a2,a3, a4,a5,a6,a7]`. Integer
    /// addition is exact, so this order cannot change an output.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn reduce_8x8_i32(
        a0: __m256i,
        a1: __m256i,
        a2: __m256i,
        a3: __m256i,
        a4: __m256i,
        a5: __m256i,
        a6: __m256i,
        a7: __m256i,
    ) -> __m256i {
        // SAFETY: pure register work on 256-bit vectors.
        unsafe {
            let p01 = _mm256_hadd_epi32(a0, a1);
            let p23 = _mm256_hadd_epi32(a2, a3);
            let p45 = _mm256_hadd_epi32(a4, a5);
            let p67 = _mm256_hadd_epi32(a6, a7);
            let q03 = _mm256_hadd_epi32(p01, p23);
            let q47 = _mm256_hadd_epi32(p45, p67);
            let t03 = _mm256_add_epi32(q03, _mm256_permute2x128_si256(q03, q03, 0x01));
            let t47 = _mm256_add_epi32(q47, _mm256_permute2x128_si256(q47, q47, 0x01));
            _mm256_permute2x128_si256(t03, t47, 0x20)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn reduce_8x8(
        a0: __m256i,
        a1: __m256i,
        a2: __m256i,
        a3: __m256i,
        a4: __m256i,
        a5: __m256i,
        a6: __m256i,
        a7: __m256i,
    ) -> __m256 {
        // SAFETY: pure register work on 256-bit vectors.
        unsafe { _mm256_cvtepi32_ps(reduce_8x8_i32(a0, a1, a2, a3, a4, a5, a6, a7)) }
    }

    /// `vpmaddubsw` then `vpmaddwd` with ones: eight int32 partial sums of
    /// `|w| * sign(x, w)`. No saturation is possible because `|w| <= 128` and
    /// `|x| <= 127` keep every byte pair below 32767.
    #[inline(always)]
    unsafe fn dot_madd(abs_w: __m256i, signed_x: __m256i) -> __m256i {
        // SAFETY: pure register work.
        unsafe { _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, signed_x), _mm256_set1_epi16(1)) }
    }

    /// The same eight partial sums as [`dot_madd`] (different lane split,
    /// same total) from one VEX `vpdpbusd`.
    #[inline(always)]
    unsafe fn dot_vnni(abs_w: __m256i, signed_x: __m256i) -> __m256i {
        // SAFETY: only reached from `avx2,avxvnni` functions.
        unsafe { dpbusd(_mm256_setzero_si256(), abs_w, signed_x) }
    }

    /// Two weight rows against groups of four activation rows in a 2x4 shape:
    /// per block, the eight exact `|w| * sign(x, w)`
    /// dots go through one combined horizontal tree into a single Float32x8
    /// lane per output, folded with `sum += dots * (w_scale * x_scale)` in
    /// block order. Each group runs over every block with its accumulator in
    /// a register; the two weight rows stay in L1 between groups.
    ///
    /// The lane order is
    /// `[(x0,w0),(x0,w1),(x1,w0),(x1,w1),...,(x3,w0),(x3,w1)]`, so lane
    /// `2q+j` is activation row `r+q`, weight row `j`, and it is stored to
    /// `sums[2*(r+q) + j]`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn pair_accumulate_with(
        w0: &[i8],
        ws0: &[f32],
        w1: &[i8],
        ws1: &[f32],
        q8: &[i8],
        x_scales: &[f32],
        n: usize,
        blocks: usize,
        sums: &mut [f32],
        dot: impl Fn(__m256i, __m256i) -> __m256i,
    ) {
        // SAFETY: `w0`/`w1` hold `blocks*32` bytes, `q8` holds `n*blocks*32`,
        // `x_scales` holds `n*blocks` and `sums` holds `2*n`; every access
        // below stays inside those.
        unsafe {
            for r in (0..n).step_by(4) {
                let mut acc = _mm256_setzero_ps();
                for b in 0..blocks {
                    let base = b * BLOCK;
                    let wv0 = _mm256_loadu_si256(w0.as_ptr().add(base).cast::<__m256i>());
                    let wv1 = _mm256_loadu_si256(w1.as_ptr().add(base).cast::<__m256i>());
                    let a0 = _mm256_abs_epi8(wv0);
                    let a1 = _mm256_abs_epi8(wv1);
                    let row = |q: usize| {
                        let xb = (r + q) * blocks * BLOCK + base;
                        _mm256_loadu_si256(q8.as_ptr().add(xb).cast::<__m256i>())
                    };
                    let (x0, x1, x2, x3) = (row(0), row(1), row(2), row(3));
                    let dots = reduce_8x8(
                        dot(a0, _mm256_sign_epi8(x0, wv0)),
                        dot(a1, _mm256_sign_epi8(x0, wv1)),
                        dot(a0, _mm256_sign_epi8(x1, wv0)),
                        dot(a1, _mm256_sign_epi8(x1, wv1)),
                        dot(a0, _mm256_sign_epi8(x2, wv0)),
                        dot(a1, _mm256_sign_epi8(x2, wv1)),
                        dot(a0, _mm256_sign_epi8(x3, wv0)),
                        dot(a1, _mm256_sign_epi8(x3, wv1)),
                    );
                    let wsb = _mm256_setr_ps(
                        ws0[b], ws1[b], ws0[b], ws1[b], ws0[b], ws1[b], ws0[b], ws1[b],
                    );
                    let xs = |q: usize| *x_scales.get_unchecked((r + q) * blocks + b);
                    let (xs0, xs1, xs2, xs3) = (xs(0), xs(1), xs(2), xs(3));
                    let xs = _mm256_setr_ps(xs0, xs0, xs1, xs1, xs2, xs2, xs3, xs3);
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(dots, _mm256_mul_ps(wsb, xs)));
                }
                _mm256_storeu_ps(sums.as_mut_ptr().add(2 * r), acc);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn pair_accumulate(
        w0: &[i8],
        ws0: &[f32],
        w1: &[i8],
        ws1: &[f32],
        q8: &[i8],
        x_scales: &[f32],
        n: usize,
        blocks: usize,
        sums: &mut [f32],
    ) {
        // SAFETY: forwarded caller contract.
        unsafe {
            pair_accumulate_with(w0, ws0, w1, ws1, q8, x_scales, n, blocks, sums, |a, x| {
                dot_madd(a, x)
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn pair_accumulate_vnni(
        w0: &[i8],
        ws0: &[f32],
        w1: &[i8],
        ws1: &[f32],
        q8: &[i8],
        x_scales: &[f32],
        n: usize,
        blocks: usize,
        sums: &mut [f32],
    ) {
        // SAFETY: forwarded caller contract; avxvnni is enabled here.
        unsafe {
            pair_accumulate_with(w0, ws0, w1, ws1, q8, x_scales, n, blocks, sums, |a, x| {
                dot_vnni(a, x)
            })
        }
    }

    /// Eight weight rows against activation rows `first..first + count`
    /// (`count <= 3`), one weight row per lane. Per block, the eight exact
    /// dots share one reduction tree and lane `j` folds
    /// `acc += f32(dot) * (w_scale_j * x_scale)` in block order, exactly the
    /// single-row fold. `ws8[b*8 + j]` is weight row `j`'s block-`b` scale;
    /// `out[t]` receives activation row `first + t`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn rows8_accumulate_with(
        w: &[&[i8]; 8],
        ws8: &[f32],
        q8: &[i8],
        x_scales: &[f32],
        first: usize,
        count: usize,
        blocks: usize,
        out: &mut [[f32; 8]; 3],
        dot: impl Fn(__m256i, __m256i) -> __m256i,
    ) {
        // SAFETY: every weight row holds `blocks*32` bytes, `ws8` holds
        // `blocks*8`, and activation rows `first..first+count` exist in `q8`
        // and `x_scales`.
        unsafe {
            for (t, lanes) in out.iter_mut().enumerate().take(count) {
                let r = first + t;
                let mut acc = _mm256_setzero_ps();
                for b in 0..blocks {
                    let base = b * BLOCK;
                    let xv = _mm256_loadu_si256(q8.as_ptr().add(r * blocks * BLOCK + base).cast());
                    let d = |j: usize| {
                        let wv = _mm256_loadu_si256(w[j].as_ptr().add(base).cast::<__m256i>());
                        dot(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv))
                    };
                    let dots = reduce_8x8(d(0), d(1), d(2), d(3), d(4), d(5), d(6), d(7));
                    let wsb = _mm256_loadu_ps(ws8.as_ptr().add(b * 8));
                    let xs = _mm256_set1_ps(*x_scales.get_unchecked(r * blocks + b));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(dots, _mm256_mul_ps(wsb, xs)));
                }
                _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rows8_accumulate(
        w: &[&[i8]; 8],
        ws8: &[f32],
        q8: &[i8],
        x_scales: &[f32],
        first: usize,
        count: usize,
        blocks: usize,
        out: &mut [[f32; 8]; 3],
    ) {
        // SAFETY: forwarded caller contract.
        unsafe {
            rows8_accumulate_with(w, ws8, q8, x_scales, first, count, blocks, out, |a, x| {
                dot_madd(a, x)
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn rows8_accumulate_vnni(
        w: &[&[i8]; 8],
        ws8: &[f32],
        q8: &[i8],
        x_scales: &[f32],
        first: usize,
        count: usize,
        blocks: usize,
        out: &mut [[f32; 8]; 3],
    ) {
        // SAFETY: forwarded caller contract; avxvnni is enabled here.
        unsafe {
            rows8_accumulate_with(w, ws8, q8, x_scales, first, count, blocks, out, |a, x| {
                dot_vnni(a, x)
            })
        }
    }

    /// Expands a packed 4-bit row into `blocks*32` unsigned `[0, 15]` codes in
    /// pair order (16 even elements, then 16 odd), matching
    /// `decodePacked4RowUnsigned`. `(nibble ^ 8)` maps the signed range
    /// `[-8, 7]` to `[0, 15]`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_packed4_row_unsigned(dst: &mut [u8], data: &[u8], blocks: usize) {
        // SAFETY: the caller guarantees `blocks*16` readable bytes at the
        // start of `data` and `blocks*32` writable bytes at `dst`.
        unsafe {
            for b in 0..blocks {
                let v = unpack_unsigned(data.as_ptr().add(b * 16));
                _mm256_storeu_si256(dst.as_mut_ptr().add(b * 32).cast::<__m256i>(), v);
            }
        }
    }

    #[inline(always)]
    unsafe fn unpack_unsigned(raw: *const u8) -> __m256i {
        // SAFETY: the caller supplies 16 readable bytes and AVX2.
        unsafe {
            let v = _mm_loadu_si128(raw.cast::<__m128i>());
            let mask = _mm_set1_epi8(0x0f);
            let eight = _mm_set1_epi8(8);
            let even = _mm_xor_si128(_mm_and_si128(v, mask), eight);
            let odd = _mm_xor_si128(_mm_and_si128(_mm_srli_epi16(v, 4), mask), eight);
            _mm256_set_m128i(odd, even)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn packed_decode_row(
        raw: &[u8],
        ws: &[f32],
        x: &[i8],
        xs: &[f32],
        bias: &[i32],
    ) -> f32 {
        // SAFETY: the caller established AVX2 and each buffer covers a row.
        unsafe {
            packed_decode_row_with(raw, ws, x, xs, bias, |w, a| {
                _mm256_madd_epi16(_mm256_maddubs_epi16(w, a), _mm256_set1_epi16(1))
            })
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn packed_decode_row_vnni(
        raw: &[u8],
        ws: &[f32],
        x: &[i8],
        xs: &[f32],
        bias: &[i32],
    ) -> f32 {
        // SAFETY: the caller established AVX-VNNI and each buffer covers a row.
        unsafe {
            packed_decode_row_with(raw, ws, x, xs, bias, |w, a| {
                dpbusd(_mm256_setzero_si256(), w, a)
            })
        }
    }

    #[inline(always)]
    unsafe fn packed_decode_row_with(
        raw: &[u8],
        ws: &[f32],
        x: &[i8],
        xs: &[f32],
        bias: &[i32],
        dot: impl Fn(__m256i, __m256i) -> __m256i,
    ) -> f32 {
        let mut sum = 0.0;
        // SAFETY: every loop iteration reads one complete block from each row.
        unsafe {
            for (b, &scale) in ws.iter().enumerate() {
                let w = unpack_unsigned(raw.as_ptr().add(b * 16));
                let a = _mm256_loadu_si256(x.as_ptr().add(b * BLOCK).cast());
                let d = hsum8_epi32(dot(w, a)) - bias[b];
                sum += d as f32 * (scale * xs[b]);
            }
        }
        sum
    }

    /// Two unsigned packed weight rows against four pair-order activation
    /// rows, port of `quantDotUnsigned2x4`. The horizontal-add tree folds the
    /// four `vpmaddubsw` pair-sum vectors for each activation pair into eight
    /// exact block dots; `vpmaddwd` with ones widens them, the per-block
    /// `8*sum(x)` bias is subtracted in int32, and the result is folded with
    /// `sum += dots * (w_scale * x_scale)` in block order.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn packed_2x4(
        u0: &[u8],
        u1: &[u8],
        x0: &[i8],
        x1: &[i8],
        x2: &[i8],
        x3: &[i8],
        w_quads: &[f32],
        x_quads: &[f32],
        x_bias: &[i32],
        out: &mut [f32; 8],
    ) {
        let blocks = w_quads.len() / 8;
        let mut sum = _mm256_setzero_ps();
        // SAFETY: every input holds `blocks*32` elements (weight tables hold
        // `blocks*8`); each iteration reads one block and stays in bounds.
        unsafe {
            for b in 0..blocks {
                let base = b * BLOCK;
                let wa = _mm256_loadu_si256(u0.as_ptr().add(base).cast::<__m256i>());
                let we = _mm256_loadu_si256(u1.as_ptr().add(base).cast::<__m256i>());
                let xa = _mm256_loadu_si256(x0.as_ptr().add(base).cast::<__m256i>());
                let xb = _mm256_loadu_si256(x1.as_ptr().add(base).cast::<__m256i>());
                let xc = _mm256_loadu_si256(x2.as_ptr().add(base).cast::<__m256i>());
                let xd = _mm256_loadu_si256(x3.as_ptr().add(base).cast::<__m256i>());
                let c00 = _mm256_maddubs_epi16(wa, xa);
                let c01 = _mm256_maddubs_epi16(wa, xb);
                let c10 = _mm256_maddubs_epi16(we, xa);
                let c11 = _mm256_maddubs_epi16(we, xb);
                let h01 =
                    _mm256_hadd_epi16(_mm256_hadd_epi16(c00, c01), _mm256_hadd_epi16(c10, c11));
                let c20 = _mm256_maddubs_epi16(wa, xc);
                let c21 = _mm256_maddubs_epi16(wa, xd);
                let c30 = _mm256_maddubs_epi16(we, xc);
                let c31 = _mm256_maddubs_epi16(we, xd);
                let h23 =
                    _mm256_hadd_epi16(_mm256_hadd_epi16(c20, c21), _mm256_hadd_epi16(c30, c31));
                let s16 = _mm256_add_epi16(
                    _mm256_permute2x128_si256(h01, h23, 0x20),
                    _mm256_permute2x128_si256(h01, h23, 0x31),
                );
                let d32 = _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
                let bias = _mm256_loadu_si256(x_bias.as_ptr().add(b * 8).cast::<__m256i>());
                let dots = _mm256_cvtepi32_ps(_mm256_sub_epi32(d32, bias));
                let ws = _mm256_loadu_ps(w_quads.as_ptr().add(b * 8));
                let xs = _mm256_loadu_ps(x_quads.as_ptr().add(b * 8));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(dots, _mm256_mul_ps(ws, xs)));
            }
            _mm256_storeu_ps(out.as_mut_ptr(), sum);
        }
    }

    /// Two unsigned packed weight rows against two activation rows, port of
    /// `quantDotUnsigned2x2` (the `n % 4 == 2` tail).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn packed_2x2(
        u0: &[u8],
        u1: &[u8],
        x0: &[i8],
        x1: &[i8],
        w_pairs: &[f32],
        x_pairs: &[f32],
        x_bias: &[i32],
        out: &mut [f32; 4],
    ) {
        let blocks = w_pairs.len() / 4;
        let mut sum = _mm_setzero_ps();
        // SAFETY: every input holds `blocks*32` elements (weight tables hold
        // `blocks*4`); each iteration reads one block and stays in bounds.
        unsafe {
            for b in 0..blocks {
                let base = b * BLOCK;
                let wa = _mm256_loadu_si256(u0.as_ptr().add(base).cast::<__m256i>());
                let we = _mm256_loadu_si256(u1.as_ptr().add(base).cast::<__m256i>());
                let xa = _mm256_loadu_si256(x0.as_ptr().add(base).cast::<__m256i>());
                let xb = _mm256_loadu_si256(x1.as_ptr().add(base).cast::<__m256i>());
                let h = _mm256_hadd_epi16(
                    _mm256_hadd_epi16(_mm256_maddubs_epi16(wa, xa), _mm256_maddubs_epi16(wa, xb)),
                    _mm256_hadd_epi16(_mm256_maddubs_epi16(we, xa), _mm256_maddubs_epi16(we, xb)),
                );
                let lo = _mm256_castsi256_si128(h);
                let hi = _mm256_extracti128_si256(h, 1);
                let s16 = _mm_add_epi16(lo, hi);
                let d32 = _mm_madd_epi16(s16, _mm_set1_epi16(1));
                let bias = _mm_loadu_si128(x_bias.as_ptr().add(b * 4).cast::<__m128i>());
                let dots = _mm_cvtepi32_ps(_mm_sub_epi32(d32, bias));
                let ws = _mm_loadu_ps(w_pairs.as_ptr().add(b * 4));
                let xs = _mm_loadu_ps(x_pairs.as_ptr().add(b * 4));
                sum = _mm_add_ps(sum, _mm_mul_ps(dots, _mm_mul_ps(ws, xs)));
            }
            _mm_storeu_ps(out.as_mut_ptr(), sum);
        }
    }

    /// One unsigned packed weight row against one activation row, port of
    /// `quantDotUnsignedRow` (the `n % 2 == 1` tail).
    #[target_feature(enable = "avx2")]
    pub unsafe fn packed_unsigned_row(
        u: &[u8],
        ws: &[f32],
        x: &[i8],
        xs: &[f32],
        x_bias: &[i32],
    ) -> f32 {
        let blocks = ws.len();
        let ones = _mm256_set1_epi16(1);
        let mut sum = 0.0f32;
        // SAFETY: `u`/`x` hold `blocks*32` elements and the scale/bias rows
        // hold `blocks`; each iteration reads one block.
        unsafe {
            for b in 0..blocks {
                let base = b * BLOCK;
                let w = _mm256_loadu_si256(u.as_ptr().add(base).cast::<__m256i>());
                let v = _mm256_loadu_si256(x.as_ptr().add(base).cast::<__m256i>());
                let d = _mm256_madd_epi16(_mm256_maddubs_epi16(w, v), ones);
                let dot = hsum8_epi32(d) - x_bias[b];
                sum += (dot as f32) * (ws[b] * xs[b]);
            }
        }
        sum
    }

    /// Eight repacked weight rows against four activation rows, port of
    /// `quantDotRepacked8x4`. The 128-byte block holds four 32-byte slices;
    /// each slice covers 8 columns of all eight rows, low nibbles in the
    /// first four columns and high nibbles in the next four. Per slice the
    /// weights are unpacked in registers, `vpmaddubsw` folds them against the
    /// broadcast activation quarter, and the eight 16-bit pair sums are
    /// widened by one `vpmaddwd` after the four slices, giving an exact int32
    /// dot per (row, column) in one 8-lane vector per activation row.
    #[target_feature(enable = "avx2")]
    pub unsafe fn repacked_8x4(
        w_data: &[u8],
        w_scales: &[f32],
        x_quad: &[i32],
        x_meta: &[u32],
        out: &mut [f32; 32],
    ) {
        let bpr = w_scales.len() / 8;
        let mask = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut sum2 = _mm256_setzero_ps();
        let mut sum3 = _mm256_setzero_ps();
        // SAFETY: `w_data` holds `bpr*128` bytes, `w_scales` `bpr*8` f32,
        // `x_quad` `bpr*32` i32 and `x_meta` `bpr*8` u32; each iteration
        // stays inside those.
        unsafe {
            for b in 0..bpr {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut acc2 = _mm256_setzero_si256();
                let mut acc3 = _mm256_setzero_si256();
                for s in 0..4 {
                    let raw =
                        _mm256_loadu_si256(w_data.as_ptr().add(b * 128 + s * 32).cast::<__m256i>());
                    let w_lo = _mm256_and_si256(raw, mask);
                    let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                    let x_lo0 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s)));
                    let x_hi0 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1)));
                    let x_lo1 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s) + 1));
                    let x_hi1 =
                        _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1) + 1));
                    let x_lo2 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s) + 2));
                    let x_hi2 =
                        _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1) + 2));
                    let x_lo3 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s) + 3));
                    let x_hi3 =
                        _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1) + 3));
                    acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(w_lo, x_lo0));
                    acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(w_hi, x_hi0));
                    acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(w_lo, x_lo1));
                    acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(w_hi, x_hi1));
                    acc2 = _mm256_add_epi16(acc2, _mm256_maddubs_epi16(w_lo, x_lo2));
                    acc2 = _mm256_add_epi16(acc2, _mm256_maddubs_epi16(w_hi, x_hi2));
                    acc3 = _mm256_add_epi16(acc3, _mm256_maddubs_epi16(w_lo, x_lo3));
                    acc3 = _mm256_add_epi16(acc3, _mm256_maddubs_epi16(w_hi, x_hi3));
                }
                let ws = _mm256_loadu_ps(w_scales.as_ptr().add(b * 8));
                let meta = x_meta.as_ptr().add(b * 8);
                let d0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_madd_epi16(acc0, ones),
                    _mm256_set1_epi32(*meta.add(4) as i32),
                ));
                let d1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_madd_epi16(acc1, ones),
                    _mm256_set1_epi32(*meta.add(5) as i32),
                ));
                let d2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_madd_epi16(acc2, ones),
                    _mm256_set1_epi32(*meta.add(6) as i32),
                ));
                let d3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_madd_epi16(acc3, ones),
                    _mm256_set1_epi32(*meta.add(7) as i32),
                ));
                let x0 = _mm256_set1_ps(f32::from_bits(*meta));
                let x1 = _mm256_set1_ps(f32::from_bits(*meta.add(1)));
                let x2 = _mm256_set1_ps(f32::from_bits(*meta.add(2)));
                let x3 = _mm256_set1_ps(f32::from_bits(*meta.add(3)));
                sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, _mm256_mul_ps(ws, x0)));
                sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, _mm256_mul_ps(ws, x1)));
                sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(d2, _mm256_mul_ps(ws, x2)));
                sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(d3, _mm256_mul_ps(ws, x3)));
            }
            _mm256_storeu_ps(out.as_mut_ptr(), sum0);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), sum1);
            _mm256_storeu_ps(out.as_mut_ptr().add(16), sum2);
            _mm256_storeu_ps(out.as_mut_ptr().add(24), sum3);
        }
    }

    /// Eight repacked weight rows against two activation rows, port of
    /// `quantDotRepacked8x2` (the `n % 4 == 2` tail).
    #[target_feature(enable = "avx2")]
    pub unsafe fn repacked_8x2(
        w_data: &[u8],
        w_scales: &[f32],
        x_pair: &[i32],
        x_meta: &[u32],
        out: &mut [f32; 16],
    ) {
        let bpr = w_scales.len() / 8;
        let mask = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        // SAFETY: `w_data` holds `bpr*128` bytes, `w_scales` `bpr*8` f32,
        // `x_pair` `bpr*16` i32 and `x_meta` `bpr*8` u32.
        unsafe {
            for b in 0..bpr {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                for s in 0..4 {
                    let raw =
                        _mm256_loadu_si256(w_data.as_ptr().add(b * 128 + s * 32).cast::<__m256i>());
                    let w_lo = _mm256_and_si256(raw, mask);
                    let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                    let lo = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s));
                    let hi = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s + 2));
                    let lo1 = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s + 1));
                    let hi1 = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s + 3));
                    acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(w_lo, lo));
                    acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(w_hi, hi));
                    acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(w_lo, lo1));
                    acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(w_hi, hi1));
                }
                let ws = _mm256_loadu_ps(w_scales.as_ptr().add(b * 8));
                let meta = x_meta.as_ptr().add(b * 8);
                let d0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_madd_epi16(acc0, ones),
                    _mm256_set1_epi32(*meta.add(4) as i32),
                ));
                let d1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_madd_epi16(acc1, ones),
                    _mm256_set1_epi32(*meta.add(5) as i32),
                ));
                let x0 = _mm256_set1_ps(f32::from_bits(*meta));
                let x1 = _mm256_set1_ps(f32::from_bits(*meta.add(1)));
                sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, _mm256_mul_ps(ws, x0)));
                sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, _mm256_mul_ps(ws, x1)));
            }
            _mm256_storeu_ps(out.as_mut_ptr(), sum0);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), sum1);
        }
    }

    /// Eight repacked weight rows against one activation row, port of
    /// `quantDotRepacked8x1` (the `n % 2 == 1` tail).
    #[target_feature(enable = "avx2")]
    pub unsafe fn repacked_8x1(
        w_data: &[u8],
        w_scales: &[f32],
        x_row: &[i32],
        x_meta: &[u32],
        out: &mut [f32; 8],
    ) {
        let bpr = w_scales.len() / 8;
        let mask = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut sum0 = _mm256_setzero_ps();
        // SAFETY: `w_data` holds `bpr*128` bytes, `w_scales` `bpr*8` f32,
        // `x_row` `bpr*8` i32 and `x_meta` `bpr*8` u32.
        unsafe {
            for b in 0..bpr {
                let mut acc0 = _mm256_setzero_si256();
                for s in 0..4 {
                    let raw =
                        _mm256_loadu_si256(w_data.as_ptr().add(b * 128 + s * 32).cast::<__m256i>());
                    let w_lo = _mm256_and_si256(raw, mask);
                    let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                    let lo = _mm256_set1_epi32(*x_row.get_unchecked(b * 8 + 2 * s));
                    let hi = _mm256_set1_epi32(*x_row.get_unchecked(b * 8 + 2 * s + 1));
                    acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(w_lo, lo));
                    acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(w_hi, hi));
                }
                let ws = _mm256_loadu_ps(w_scales.as_ptr().add(b * 8));
                let meta = x_meta.as_ptr().add(b * 8);
                let d0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_madd_epi16(acc0, ones),
                    _mm256_set1_epi32(*meta.add(4) as i32),
                ));
                let x0 = _mm256_set1_ps(f32::from_bits(*meta));
                sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, _mm256_mul_ps(ws, x0)));
            }
            _mm256_storeu_ps(out.as_mut_ptr(), sum0);
        }
    }

    /// `vpdpbusd` with the 3-byte VEX encoding (`c4 ...`).
    ///
    /// Rust's `_mm256_dpbusd_epi32` lowers to EVEX (`62 ...`), which faults on
    /// CPUs with AVX-VNNI but no AVX-512, such as Alder Lake. The `{vex}`
    /// pseudo-prefix forces the VEX form.
    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dpbusd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let mut out = acc;
        // SAFETY: the caller has avx2 and avxvnni; this is pure register work
        // with no memory access and no clobbers beyond its operands.
        unsafe {
            core::arch::asm!(
                "{{vex}} vpdpbusd {acc}, {a}, {b}",
                acc = inout(ymm_reg) out,
                a = in(ymm_reg) a,
                b = in(ymm_reg) b,
                options(pure, nomem, nostack),
            );
        }
        out
    }

    /// `quantDotRepacked8x4` using AVX-VNNI: `vpdpbusd` fuses the unsigned
    /// byte multiply, the pairwise int16 add and the int32 accumulate, so each
    /// 32-byte weight slice yields its exact int32 block dots directly, with
    /// no `vphaddw` tree and no `vpmaddwd`. The float fold is unchanged.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn repacked_8x4_vnni(
        w_data: &[u8],
        w_scales: &[f32],
        x_quad: &[i32],
        x_meta: &[u32],
        out: &mut [f32; 32],
    ) {
        let bpr = w_scales.len() / 8;
        let mask = _mm256_set1_epi8(0x0F);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut sum2 = _mm256_setzero_ps();
        let mut sum3 = _mm256_setzero_ps();
        // SAFETY: `w_data` holds `bpr*128` bytes, `w_scales` `bpr*8` f32,
        // `x_quad` `bpr*32` i32 and `x_meta` `bpr*8` u32; each iteration
        // stays inside those.
        unsafe {
            for b in 0..bpr {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut acc2 = _mm256_setzero_si256();
                let mut acc3 = _mm256_setzero_si256();
                for s in 0..4 {
                    let raw =
                        _mm256_loadu_si256(w_data.as_ptr().add(b * 128 + s * 32).cast::<__m256i>());
                    let w_lo = _mm256_and_si256(raw, mask);
                    let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                    let lo0 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s)));
                    let hi0 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1)));
                    let lo1 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s) + 1));
                    let hi1 =
                        _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1) + 1));
                    let lo2 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s) + 2));
                    let hi2 =
                        _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1) + 2));
                    let lo3 = _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s) + 3));
                    let hi3 =
                        _mm256_set1_epi32(*x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1) + 3));
                    acc0 = dpbusd(acc0, w_lo, lo0);
                    acc0 = dpbusd(acc0, w_hi, hi0);
                    acc1 = dpbusd(acc1, w_lo, lo1);
                    acc1 = dpbusd(acc1, w_hi, hi1);
                    acc2 = dpbusd(acc2, w_lo, lo2);
                    acc2 = dpbusd(acc2, w_hi, hi2);
                    acc3 = dpbusd(acc3, w_lo, lo3);
                    acc3 = dpbusd(acc3, w_hi, hi3);
                }
                let ws = _mm256_loadu_ps(w_scales.as_ptr().add(b * 8));
                let meta = x_meta.as_ptr().add(b * 8);
                let d0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    acc0,
                    _mm256_set1_epi32(*meta.add(4) as i32),
                ));
                let d1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    acc1,
                    _mm256_set1_epi32(*meta.add(5) as i32),
                ));
                let d2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    acc2,
                    _mm256_set1_epi32(*meta.add(6) as i32),
                ));
                let d3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    acc3,
                    _mm256_set1_epi32(*meta.add(7) as i32),
                ));
                let x0 = _mm256_set1_ps(f32::from_bits(*meta));
                let x1 = _mm256_set1_ps(f32::from_bits(*meta.add(1)));
                let x2 = _mm256_set1_ps(f32::from_bits(*meta.add(2)));
                let x3 = _mm256_set1_ps(f32::from_bits(*meta.add(3)));
                sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, _mm256_mul_ps(ws, x0)));
                sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, _mm256_mul_ps(ws, x1)));
                sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(d2, _mm256_mul_ps(ws, x2)));
                sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(d3, _mm256_mul_ps(ws, x3)));
            }
            _mm256_storeu_ps(out.as_mut_ptr(), sum0);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), sum1);
            _mm256_storeu_ps(out.as_mut_ptr().add(16), sum2);
            _mm256_storeu_ps(out.as_mut_ptr().add(24), sum3);
        }
    }

    /// VNNI sibling of `repacked_8x2` (`n % 4 == 2` tail).
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn repacked_8x2_vnni(
        w_data: &[u8],
        w_scales: &[f32],
        x_pair: &[i32],
        x_meta: &[u32],
        out: &mut [f32; 16],
    ) {
        let bpr = w_scales.len() / 8;
        let mask = _mm256_set1_epi8(0x0F);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        // SAFETY: `w_data` holds `bpr*128` bytes, `w_scales` `bpr*8` f32,
        // `x_pair` `bpr*16` i32 and `x_meta` `bpr*8` u32.
        unsafe {
            for b in 0..bpr {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                for s in 0..4 {
                    let raw =
                        _mm256_loadu_si256(w_data.as_ptr().add(b * 128 + s * 32).cast::<__m256i>());
                    let w_lo = _mm256_and_si256(raw, mask);
                    let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                    let lo0 = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s));
                    let hi0 = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s + 2));
                    let lo1 = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s + 1));
                    let hi1 = _mm256_set1_epi32(*x_pair.get_unchecked(b * 16 + 4 * s + 3));
                    acc0 = dpbusd(acc0, w_lo, lo0);
                    acc0 = dpbusd(acc0, w_hi, hi0);
                    acc1 = dpbusd(acc1, w_lo, lo1);
                    acc1 = dpbusd(acc1, w_hi, hi1);
                }
                let ws = _mm256_loadu_ps(w_scales.as_ptr().add(b * 8));
                let meta = x_meta.as_ptr().add(b * 8);
                let d0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    acc0,
                    _mm256_set1_epi32(*meta.add(4) as i32),
                ));
                let d1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    acc1,
                    _mm256_set1_epi32(*meta.add(5) as i32),
                ));
                let x0 = _mm256_set1_ps(f32::from_bits(*meta));
                let x1 = _mm256_set1_ps(f32::from_bits(*meta.add(1)));
                sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, _mm256_mul_ps(ws, x0)));
                sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, _mm256_mul_ps(ws, x1)));
            }
            _mm256_storeu_ps(out.as_mut_ptr(), sum0);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), sum1);
        }
    }

    /// VNNI sibling of `repacked_8x1` (`n % 2 == 1` tail).
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn repacked_8x1_vnni(
        w_data: &[u8],
        w_scales: &[f32],
        x_row: &[i32],
        x_meta: &[u32],
        out: &mut [f32; 8],
    ) {
        let bpr = w_scales.len() / 8;
        let mask = _mm256_set1_epi8(0x0F);
        let mut sum0 = _mm256_setzero_ps();
        // SAFETY: `w_data` holds `bpr*128` bytes, `w_scales` `bpr*8` f32,
        // `x_row` `bpr*8` i32 and `x_meta` `bpr*8` u32.
        unsafe {
            for b in 0..bpr {
                let mut acc0 = _mm256_setzero_si256();
                for s in 0..4 {
                    let raw =
                        _mm256_loadu_si256(w_data.as_ptr().add(b * 128 + s * 32).cast::<__m256i>());
                    let w_lo = _mm256_and_si256(raw, mask);
                    let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                    let lo = _mm256_set1_epi32(*x_row.get_unchecked(b * 8 + 2 * s));
                    let hi = _mm256_set1_epi32(*x_row.get_unchecked(b * 8 + 2 * s + 1));
                    acc0 = dpbusd(acc0, w_lo, lo);
                    acc0 = dpbusd(acc0, w_hi, hi);
                }
                let ws = _mm256_loadu_ps(w_scales.as_ptr().add(b * 8));
                let meta = x_meta.as_ptr().add(b * 8);
                let d0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    acc0,
                    _mm256_set1_epi32(*meta.add(4) as i32),
                ));
                let x0 = _mm256_set1_ps(f32::from_bits(*meta));
                sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, _mm256_mul_ps(ws, x0)));
            }
            _mm256_storeu_ps(out.as_mut_ptr(), sum0);
        }
    }

    #[inline(always)]
    unsafe fn unpack_nq4_pair_u8(p: *const u8, mask128: __m128i, table256: __m256i) -> __m256i {
        // SAFETY: caller ensures 16 readable bytes at `p` and AVX2.
        unsafe {
            let v = _mm_loadu_si128(p.cast::<__m128i>());
            let lo = _mm_and_si128(v, mask128);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask128);
            _mm256_shuffle_epi8(table256, _mm256_set_m128i(hi, lo))
        }
    }

    #[inline(always)]
    unsafe fn reduce_4x8(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
        // SAFETY: pure register work on 256-bit vectors.
        unsafe {
            let p01 = _mm256_hadd_epi32(a0, a1);
            let p23 = _mm256_hadd_epi32(a2, a3);
            let q03 = _mm256_hadd_epi32(p01, p23);
            _mm_add_epi32(
                _mm256_castsi256_si128(q03),
                _mm256_extracti128_si256(q03, 1),
            )
        }
    }

    #[inline(always)]
    unsafe fn bf16_bits(p: *const u8, off: usize) -> i32 {
        // SAFETY: caller guarantees `p` covers `off..off + 2`.
        unsafe { (u16::from_le_bytes([*p.add(off), *p.add(off + 1)]) as i32) << 16 }
    }

    #[inline(always)]
    unsafe fn load_bf16_scales_x4<const BPG: usize>(sp: [*const u8; 4], b: usize) -> __m128 {
        // SAFETY: caller guarantees `sp[j]` covers group `b / BPG`.
        unsafe {
            let off = (b / BPG) * 2;
            _mm_castsi128_ps(_mm_setr_epi32(
                bf16_bits(sp[0], off),
                bf16_bits(sp[1], off),
                bf16_bits(sp[2], off),
                bf16_bits(sp[3], off),
            ))
        }
    }

    #[inline(always)]
    unsafe fn load_bf16_scales_x8_ptrs<const BPG: usize>(sp: [*const u8; 8], b: usize) -> __m256 {
        // SAFETY: caller guarantees `sp[j]` covers group `b / BPG`.
        unsafe {
            let off = (b / BPG) * 2;
            _mm256_castsi256_ps(_mm256_setr_epi32(
                bf16_bits(sp[0], off),
                bf16_bits(sp[1], off),
                bf16_bits(sp[2], off),
                bf16_bits(sp[3], off),
                bf16_bits(sp[4], off),
                bf16_bits(sp[5], off),
                bf16_bits(sp[6], off),
                bf16_bits(sp[7], off),
            ))
        }
    }

    #[inline(always)]
    unsafe fn unpack_aq4_pair_u8(p: *const u8, mask128: __m128i) -> __m256i {
        // SAFETY: caller ensures 16 readable bytes at `p` and AVX2.
        unsafe {
            let v = _mm_loadu_si128(p.cast::<__m128i>());
            let lo = _mm_and_si128(v, mask128);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask128);
            _mm256_set_m128i(hi, lo)
        }
    }

    #[inline(always)]
    unsafe fn load_fp16_x4(sp: [*const u8; 4], off: usize) -> __m128 {
        // SAFETY: caller verified F16C and `sp[j]` covers `off..off + 2`.
        unsafe {
            let u0 = u16::from_le_bytes([*sp[0].add(off), *sp[0].add(off + 1)]);
            let u1 = u16::from_le_bytes([*sp[1].add(off), *sp[1].add(off + 1)]);
            let u2 = u16::from_le_bytes([*sp[2].add(off), *sp[2].add(off + 1)]);
            let u3 = u16::from_le_bytes([*sp[3].add(off), *sp[3].add(off + 1)]);
            _mm_cvtph_ps(_mm_setr_epi16(
                u0 as i16, u1 as i16, u2 as i16, u3 as i16, 0, 0, 0, 0,
            ))
        }
    }

    #[inline(always)]
    unsafe fn load_fp16_x8_ptrs(sp: [*const u8; 8], off: usize) -> __m256 {
        // SAFETY: caller verified F16C and `sp[j]` covers `off..off + 2`.
        unsafe {
            let mut raw = [0u16; 8];
            for (j, slot) in raw.iter_mut().enumerate() {
                *slot = u16::from_le_bytes([*sp[j].add(off), *sp[j].add(off + 1)]);
            }
            _mm256_cvtph_ps(_mm_loadu_si128(raw.as_ptr() as *const __m128i))
        }
    }

    /// Pre-quantized 4-bit block dot trait; `#[inline(always)]` methods inline
    /// into `#[target_feature]` callers (unlike closures, which do not inherit
    /// target features and outline with `vzeroupper` + per-intrinsic calls).
    trait Nq4BlockDot {
        type State: Copy;
        unsafe fn prep_x(xv: __m256i) -> __m256i;
        unsafe fn dot(state: Self::State, w: __m256i, xv: __m256i, xp: __m256i) -> __m256i;
    }

    struct Nq4VnniBlockDot;
    impl Nq4BlockDot for Nq4VnniBlockDot {
        type State = __m256i;
        #[inline(always)]
        unsafe fn prep_x(xv: __m256i) -> __m256i {
            xv
        }
        #[inline(always)]
        unsafe fn dot(zero: Self::State, w: __m256i, _xv: __m256i, xp: __m256i) -> __m256i {
            unsafe { dpbusd(zero, w, xp) }
        }
    }

    struct Nq4Avx2BlockDot;
    impl Nq4BlockDot for Nq4Avx2BlockDot {
        type State = __m256i;
        #[inline(always)]
        unsafe fn prep_x(xv: __m256i) -> __m256i {
            unsafe { _mm256_abs_epi8(xv) }
        }
        #[inline(always)]
        unsafe fn dot(ones: Self::State, w: __m256i, xv: __m256i, x_abs: __m256i) -> __m256i {
            unsafe { _mm256_madd_epi16(_mm256_maddubs_epi16(x_abs, _mm256_sign_epi8(w, xv)), ones) }
        }
    }

    trait Aq4BlockDot {
        type State: Copy;
        unsafe fn dot(state: Self::State, w: __m256i, xv: __m256i) -> __m256i;
    }

    struct Aq4VnniBlockDot;
    impl Aq4BlockDot for Aq4VnniBlockDot {
        type State = __m256i;
        #[inline(always)]
        unsafe fn dot(zero: Self::State, w: __m256i, xv: __m256i) -> __m256i {
            unsafe { dpbusd(zero, w, xv) }
        }
    }

    struct Aq4Avx2BlockDot;
    impl Aq4BlockDot for Aq4Avx2BlockDot {
        type State = __m256i;
        #[inline(always)]
        unsafe fn dot(ones: Self::State, w: __m256i, xv: __m256i) -> __m256i {
            unsafe { _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones) }
        }
    }

    /// Tile runner trait for [`dispatch_prequant_tiles`] so every arm carries
    /// `#[inline(always)]` instead of closures that drop `#[target_feature]`.
    trait PrequantTiles {
        unsafe fn run_1row(&self, dst: *mut f32, tile_r0: usize, tile_r1: usize, r: usize);
        unsafe fn run_2p<const PAIRS: usize, const M: usize>(
            &self,
            dst: *mut f32,
            tile_r0: usize,
            tile_r1: usize,
            r: usize,
        );
        unsafe fn run_3row(&self, dst: *mut f32, tile_r0: usize, tile_r1: usize, r: usize);
    }

    /// Shared row-tile and token-batch dispatcher for pre-quantized 4-bit GEMM
    /// (`nq4` and `aq4`, both AVX2 and AVX-VNNI).
    #[inline(always)]
    unsafe fn dispatch_prequant_tiles<T: PrequantTiles>(
        dst: *mut f32,
        row0: usize,
        row1: usize,
        blocks: usize,
        n: usize,
        tiles: &T,
    ) {
        let row_count = row1 - row0;
        let row_tile = if n <= 8 {
            row_count
        } else if blocks > 128 {
            32
        } else {
            64
        };
        unsafe {
            let mut tile_r0 = row0;
            while tile_r0 < row1 {
                let tile_r1 = (tile_r0 + row_tile).min(row1);
                if n == 1 {
                    tiles.run_1row(dst, tile_r0, tile_r1, 0);
                    tile_r0 = tile_r1;
                    continue;
                }
                let mut r = 0usize;
                while r + 8 <= n {
                    tiles.run_2p::<4, 8>(dst, tile_r0, tile_r1, r);
                    r += 8;
                }
                match n - r {
                    7 => {
                        tiles.run_2p::<3, 6>(dst, tile_r0, tile_r1, r);
                        tiles.run_1row(dst, tile_r0, tile_r1, r + 6);
                    }
                    6 => tiles.run_2p::<3, 6>(dst, tile_r0, tile_r1, r),
                    5 => {
                        tiles.run_2p::<2, 4>(dst, tile_r0, tile_r1, r);
                        tiles.run_1row(dst, tile_r0, tile_r1, r + 4);
                    }
                    4 => tiles.run_2p::<2, 4>(dst, tile_r0, tile_r1, r),
                    3 => tiles.run_3row(dst, tile_r0, tile_r1, r),
                    2 => tiles.run_2p::<1, 2>(dst, tile_r0, tile_r1, r),
                    1 => tiles.run_1row(dst, tile_r0, tile_r1, r),
                    _ => {}
                }
                tile_r0 = tile_r1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn nq4_8x1_with<const BPG: usize, const SUB_BIAS: bool, D: Nq4BlockDot>(
        dst: *mut f32,
        nq4: &Nq4Weights<'_>,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: *const i32,
        table256: __m256i,
        state: D::State,
    ) -> usize {
        let data_ptr = nq4.data.as_ptr();
        let scales_ptr = nq4.scales.as_ptr();
        let row_data = blocks * NQ4_BLOCK_BYTES;
        let row_scale = nq4.groups_per_row * 2;
        let mut i = row_start;
        // SAFETY: bounds checked in `matmat_nq4_prequant`; AVX2+FMA enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            while i + 8 <= row_end {
                let dp: [*const u8; 8] = std::array::from_fn(|j| data_ptr.add((i + j) * row_data));
                let sp: [*const u8; 8] =
                    std::array::from_fn(|j| scales_ptr.add((i + j) * row_scale));
                let mut acc = _mm256_setzero_ps();
                for b in 0..blocks {
                    let xv = _mm256_loadu_si256(q8_pair.as_ptr().add(b * BLOCK).cast());
                    let xp = D::prep_x(xv);
                    let d0 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[0].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let d1 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[1].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let d2 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[2].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let d3 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[3].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let d4 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[4].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let d5 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[5].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let d6 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[6].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let d7 = D::dot(
                        state,
                        unpack_nq4_pair_u8(dp[7].add(b * 16), mask128, table256),
                        xv,
                        xp,
                    );
                    let mut raw = reduce_8x8_i32(d0, d1, d2, d3, d4, d5, d6, d7);
                    if SUB_BIAS {
                        raw = _mm256_sub_epi32(raw, _mm256_set1_epi32(*bias_128.add(b)));
                    }
                    let dots = _mm256_cvtepi32_ps(raw);
                    let wsb = load_bf16_scales_x8_ptrs::<BPG>(sp, b);
                    let xs = _mm256_set1_ps(*x_scales.get_unchecked(b));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(dots, _mm256_mul_ps(wsb, xs)));
                }
                _mm256_storeu_ps(dst.add(i - row_start), acc);
                i += 8;
            }
        }
        i
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn nq4_4x2p_with<
        const PAIRS: usize,
        const BPG: usize,
        const SUB_BIAS: bool,
        D: Nq4BlockDot,
    >(
        dst: *mut f32,
        ld: usize,
        nq4: &Nq4Weights<'_>,
        row0: usize,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: *const i32,
        r0: usize,
        table256: __m256i,
        state: D::State,
    ) -> usize {
        let data_ptr = nq4.data.as_ptr();
        let scales_ptr = nq4.scales.as_ptr();
        let row_data = blocks * NQ4_BLOCK_BYTES;
        let row_scale = nq4.groups_per_row * 2;
        let row_len = blocks * BLOCK;
        let mut i = row_start;
        // SAFETY: bounds checked in `matmat_nq4_prequant`; AVX2+FMA enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            while i + 4 <= row_end {
                let dp: [*const u8; 4] = std::array::from_fn(|j| data_ptr.add((i + j) * row_data));
                let sp: [*const u8; 4] =
                    std::array::from_fn(|j| scales_ptr.add((i + j) * row_scale));
                let mut acc = [_mm256_setzero_ps(); PAIRS];
                for b in 0..blocks {
                    let w0 = unpack_nq4_pair_u8(dp[0].add(b * 16), mask128, table256);
                    let w1 = unpack_nq4_pair_u8(dp[1].add(b * 16), mask128, table256);
                    let w2 = unpack_nq4_pair_u8(dp[2].add(b * 16), mask128, table256);
                    let w3 = unpack_nq4_pair_u8(dp[3].add(b * 16), mask128, table256);
                    let ws128 = load_bf16_scales_x4::<BPG>(sp, b);
                    let ws256 = _mm256_set_m128(ws128, ws128);
                    for (p, acc_p) in acc.iter_mut().enumerate() {
                        let ra = r0 + p * 2;
                        let rb = ra + 1;
                        let xa = _mm256_loadu_si256(
                            q8_pair.as_ptr().add(ra * row_len + b * BLOCK).cast(),
                        );
                        let xpa = D::prep_x(xa);
                        let raw_a = reduce_4x8(
                            D::dot(state, w0, xa, xpa),
                            D::dot(state, w1, xa, xpa),
                            D::dot(state, w2, xa, xpa),
                            D::dot(state, w3, xa, xpa),
                        );
                        let xb = _mm256_loadu_si256(
                            q8_pair.as_ptr().add(rb * row_len + b * BLOCK).cast(),
                        );
                        let xpb = D::prep_x(xb);
                        let raw_b = reduce_4x8(
                            D::dot(state, w0, xb, xpb),
                            D::dot(state, w1, xb, xpb),
                            D::dot(state, w2, xb, xpb),
                            D::dot(state, w3, xb, xpb),
                        );
                        let mut raw256 = _mm256_set_m128i(raw_b, raw_a);
                        if SUB_BIAS {
                            let bias_a = _mm_set1_epi32(*bias_128.add(ra * blocks + b));
                            let bias_b = _mm_set1_epi32(*bias_128.add(rb * blocks + b));
                            raw256 = _mm256_sub_epi32(raw256, _mm256_set_m128i(bias_b, bias_a));
                        }
                        let dots = _mm256_cvtepi32_ps(raw256);
                        let xs_a = _mm_set1_ps(*x_scales.get_unchecked(ra * blocks + b));
                        let xs_b = _mm_set1_ps(*x_scales.get_unchecked(rb * blocks + b));
                        let xs256 = _mm256_set_m128(xs_b, xs_a);
                        *acc_p =
                            _mm256_add_ps(*acc_p, _mm256_mul_ps(dots, _mm256_mul_ps(ws256, xs256)));
                    }
                }
                let col = i - row0;
                for (p, &acc_p) in acc.iter().enumerate() {
                    let ra = r0 + p * 2;
                    let rb = ra + 1;
                    _mm_storeu_ps(dst.add(ra * ld + col), _mm256_castps256_ps128(acc_p));
                    _mm_storeu_ps(dst.add(rb * ld + col), _mm256_extractf128_ps::<1>(acc_p));
                }
                i += 4;
            }
        }
        i
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn nq4_4xm_with<
        const M: usize,
        const BPG: usize,
        const SUB_BIAS: bool,
        D: Nq4BlockDot,
    >(
        dst: *mut f32,
        ld: usize,
        nq4: &Nq4Weights<'_>,
        row0: usize,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: *const i32,
        r0: usize,
        table256: __m256i,
        state: D::State,
    ) -> usize {
        let data_ptr = nq4.data.as_ptr();
        let scales_ptr = nq4.scales.as_ptr();
        let row_data = blocks * NQ4_BLOCK_BYTES;
        let row_scale = nq4.groups_per_row * 2;
        let row_len = blocks * BLOCK;
        let mut i = row_start;
        // SAFETY: bounds checked in `matmat_nq4_prequant`; AVX2+FMA enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            while i + 4 <= row_end {
                let dp: [*const u8; 4] = std::array::from_fn(|j| data_ptr.add((i + j) * row_data));
                let sp: [*const u8; 4] =
                    std::array::from_fn(|j| scales_ptr.add((i + j) * row_scale));
                let mut acc = [_mm_setzero_ps(); M];
                for b in 0..blocks {
                    let w0 = unpack_nq4_pair_u8(dp[0].add(b * 16), mask128, table256);
                    let w1 = unpack_nq4_pair_u8(dp[1].add(b * 16), mask128, table256);
                    let w2 = unpack_nq4_pair_u8(dp[2].add(b * 16), mask128, table256);
                    let w3 = unpack_nq4_pair_u8(dp[3].add(b * 16), mask128, table256);
                    let ws = load_bf16_scales_x4::<BPG>(sp, b);
                    for (t, acc_t) in acc.iter_mut().enumerate() {
                        let r = r0 + t;
                        let xv = _mm256_loadu_si256(
                            q8_pair.as_ptr().add(r * row_len + b * BLOCK).cast(),
                        );
                        let xp = D::prep_x(xv);
                        let mut raw = reduce_4x8(
                            D::dot(state, w0, xv, xp),
                            D::dot(state, w1, xv, xp),
                            D::dot(state, w2, xv, xp),
                            D::dot(state, w3, xv, xp),
                        );
                        if SUB_BIAS {
                            raw = _mm_sub_epi32(raw, _mm_set1_epi32(*bias_128.add(r * blocks + b)));
                        }
                        let dots = _mm_cvtepi32_ps(raw);
                        let xs = _mm_set1_ps(*x_scales.get_unchecked(r * blocks + b));
                        *acc_t = _mm_add_ps(*acc_t, _mm_mul_ps(dots, _mm_mul_ps(ws, xs)));
                    }
                }
                for (t, &acc_t) in acc.iter().enumerate() {
                    let out_ptr = dst.add((r0 + t) * ld + (i - row0));
                    _mm_storeu_ps(out_ptr, acc_t);
                }
                i += 4;
            }
        }
        i
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn nq4_1xm_with<
        const M: usize,
        const BPG: usize,
        const SUB_BIAS: bool,
        D: Nq4BlockDot,
    >(
        dst: *mut f32,
        ld: usize,
        nq4: &Nq4Weights<'_>,
        row0: usize,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: *const i32,
        r0: usize,
        table256: __m256i,
        state: D::State,
    ) {
        let data_ptr = nq4.data.as_ptr();
        let scales_ptr = nq4.scales.as_ptr();
        let row_data = blocks * NQ4_BLOCK_BYTES;
        let row_scale = nq4.groups_per_row * 2;
        let row_len = blocks * BLOCK;
        // SAFETY: bounds checked in `matmat_nq4_prequant`; AVX2+FMA enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            for i in row_start..row_end {
                let dp = data_ptr.add(i * row_data);
                let sp = scales_ptr.add(i * row_scale);
                let mut acc = [0.0f32; M];
                for b in 0..blocks {
                    let w = unpack_nq4_pair_u8(dp.add(b * 16), mask128, table256);
                    let off = (b / BPG) * 2;
                    let ws = f32::from_bits(
                        (u32::from(u16::from_le_bytes([*sp.add(off), *sp.add(off + 1)]))) << 16,
                    );
                    for (t, acc_t) in acc.iter_mut().enumerate() {
                        let r = r0 + t;
                        let xv = _mm256_loadu_si256(
                            q8_pair.as_ptr().add(r * row_len + b * BLOCK).cast(),
                        );
                        let xp = D::prep_x(xv);
                        let mut d = hsum8_epi32(D::dot(state, w, xv, xp));
                        if SUB_BIAS {
                            d -= *bias_128.add(r * blocks + b);
                        }
                        let xs = *x_scales.get_unchecked(r * blocks + b);
                        *acc_t += (d as f32) * (ws * xs);
                    }
                }
                for (t, &v) in acc.iter().enumerate() {
                    *dst.add((r0 + t) * ld + (i - row0)) = v;
                }
            }
        }
    }

    struct Nq4TileRunner<'a, const BPG: usize, const SUB_BIAS: bool, D: Nq4BlockDot> {
        ld: usize,
        nq4: &'a Nq4Weights<'a>,
        row0: usize,
        blocks: usize,
        q8_pair: &'a [i8],
        x_scales: &'a [f32],
        bias_128: *const i32,
        table256: __m256i,
        state: D::State,
    }

    impl<const BPG: usize, const SUB_BIAS: bool, D: Nq4BlockDot> PrequantTiles
        for Nq4TileRunner<'_, BPG, SUB_BIAS, D>
    {
        #[inline(always)]
        unsafe fn run_1row(&self, dst: *mut f32, tile_r0: usize, tile_r1: usize, r: usize) {
            let row_len = self.blocks * BLOCK;
            let col0 = tile_r0 - self.row0;
            unsafe {
                let next = nq4_8x1_with::<BPG, SUB_BIAS, D>(
                    dst.add(r * self.ld + col0),
                    self.nq4,
                    tile_r0,
                    tile_r1,
                    self.blocks,
                    &self.q8_pair[r * row_len..(r + 1) * row_len],
                    &self.x_scales[r * self.blocks..(r + 1) * self.blocks],
                    if SUB_BIAS {
                        self.bias_128.add(r * self.blocks)
                    } else {
                        self.bias_128
                    },
                    self.table256,
                    self.state,
                );
                let tail = nq4_4xm_with::<1, BPG, SUB_BIAS, D>(
                    dst,
                    self.ld,
                    self.nq4,
                    self.row0,
                    next,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.table256,
                    self.state,
                );
                nq4_1xm_with::<1, BPG, SUB_BIAS, D>(
                    dst,
                    self.ld,
                    self.nq4,
                    self.row0,
                    tail,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.table256,
                    self.state,
                );
            }
        }

        #[inline(always)]
        unsafe fn run_2p<const PAIRS: usize, const M: usize>(
            &self,
            dst: *mut f32,
            tile_r0: usize,
            tile_r1: usize,
            r: usize,
        ) {
            unsafe {
                let next = nq4_4x2p_with::<PAIRS, BPG, SUB_BIAS, D>(
                    dst,
                    self.ld,
                    self.nq4,
                    self.row0,
                    tile_r0,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.table256,
                    self.state,
                );
                nq4_1xm_with::<M, BPG, SUB_BIAS, D>(
                    dst,
                    self.ld,
                    self.nq4,
                    self.row0,
                    next,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.table256,
                    self.state,
                );
            }
        }

        #[inline(always)]
        unsafe fn run_3row(&self, dst: *mut f32, tile_r0: usize, tile_r1: usize, r: usize) {
            unsafe {
                let next = nq4_4xm_with::<3, BPG, SUB_BIAS, D>(
                    dst,
                    self.ld,
                    self.nq4,
                    self.row0,
                    tile_r0,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.table256,
                    self.state,
                );
                nq4_1xm_with::<3, BPG, SUB_BIAS, D>(
                    dst,
                    self.ld,
                    self.nq4,
                    self.row0,
                    next,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.table256,
                    self.state,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn nq4_prequant_with<const BPG: usize, const SUB_BIAS: bool, D: Nq4BlockDot>(
        dst: *mut f32,
        ld: usize,
        nq4: &Nq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: *const i32,
        n: usize,
        table256: __m256i,
        state: D::State,
    ) {
        let runner = Nq4TileRunner::<BPG, SUB_BIAS, D> {
            ld,
            nq4,
            row0,
            blocks,
            q8_pair,
            x_scales,
            bias_128,
            table256,
            state,
        };
        unsafe { dispatch_prequant_tiles(dst, row0, row1, blocks, n, &runner) };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn matmat_nq4_prequant_vnni(
        dst: *mut f32,
        ld: usize,
        nq4: &Nq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        n: usize,
    ) {
        // SAFETY: forwarded from `matmat_nq4_prequant`.
        unsafe {
            let table256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                crate::quant::NQ4_LEVELS_U8.as_ptr() as *const __m128i,
            ));
            let zero = _mm256_setzero_si256();
            let bp = bias_128.as_ptr();
            match nq4.blocks_per_group {
                1 => nq4_prequant_with::<1, true, Nq4VnniBlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, zero,
                ),
                2 => nq4_prequant_with::<2, true, Nq4VnniBlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, zero,
                ),
                4 => nq4_prequant_with::<4, true, Nq4VnniBlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, zero,
                ),
                _ => nq4_prequant_with::<8, true, Nq4VnniBlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, zero,
                ),
            }
        }
    }

    /// Non-VNNI AVX2 direct `nq4 x q8` prefill kernel: `|x|` (`0..=128`) is
    /// computed once per token across 4 weight rows and multiplied by
    /// `sign(w, x)` (`-127..=127`) with `vpmaddubsw` + `vpmaddwd`, zero
    /// saturation and zero bias subtraction.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matmat_nq4_prequant_avx2(
        dst: *mut f32,
        ld: usize,
        nq4: &Nq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        n: usize,
    ) {
        // SAFETY: forwarded from `matmat_nq4_prequant`.
        unsafe {
            let table256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                mcf::NQ4_LEVELS.as_ptr() as *const __m128i
            ));
            let ones = _mm256_set1_epi16(1);
            let bp = core::ptr::null();
            match nq4.blocks_per_group {
                1 => nq4_prequant_with::<1, false, Nq4Avx2BlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, ones,
                ),
                2 => nq4_prequant_with::<2, false, Nq4Avx2BlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, ones,
                ),
                4 => nq4_prequant_with::<4, false, Nq4Avx2BlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, ones,
                ),
                _ => nq4_prequant_with::<8, false, Nq4Avx2BlockDot>(
                    dst, ld, nq4, row0, row1, blocks, q8_pair, x_scales, bp, n, table256, ones,
                ),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn aq4_8x1_with<const BPG: usize, const IS_OFFSET: bool, D: Aq4BlockDot>(
        dst: *mut f32,
        aq4: &Aq4Weights<'_>,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        state: D::State,
    ) -> usize {
        let data_ptr = aq4.data.as_ptr();
        let scales_ptr = aq4.scales.as_ptr();
        let bias_w_ptr = aq4.bias.as_ptr();
        let row_data = blocks * mcf::AQ4_BLOCK_BYTES;
        let row_scale = aq4.groups_per_row * 2;
        let mut i = row_start;
        // SAFETY: bounds checked in `matmat_aq4_prequant`; AVX2+FMA+F16C enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            while i + 8 <= row_end {
                let dp: [*const u8; 8] = std::array::from_fn(|j| data_ptr.add((i + j) * row_data));
                let sp: [*const u8; 8] =
                    std::array::from_fn(|j| scales_ptr.add((i + j) * row_scale));
                let bp: [*const u8; 8] =
                    std::array::from_fn(|j| bias_w_ptr.add((i + j) * row_scale));
                let mut acc = _mm256_setzero_ps();
                let mut b0 = 0usize;
                while b0 < blocks {
                    let off = (b0 / BPG) * 2;
                    let wa = load_fp16_x8_ptrs(sp, off);
                    let wb_raw = load_fp16_x8_ptrs(bp, off);
                    let wb = if IS_OFFSET {
                        _mm256_mul_ps(wa, wb_raw)
                    } else {
                        wb_raw
                    };
                    let b_end = (b0 + BPG).min(blocks);
                    for b in b0..b_end {
                        let xv = _mm256_loadu_si256(q8_pair.as_ptr().add(b * BLOCK).cast());
                        let raw = reduce_8x8_i32(
                            D::dot(state, unpack_aq4_pair_u8(dp[0].add(b * 16), mask128), xv),
                            D::dot(state, unpack_aq4_pair_u8(dp[1].add(b * 16), mask128), xv),
                            D::dot(state, unpack_aq4_pair_u8(dp[2].add(b * 16), mask128), xv),
                            D::dot(state, unpack_aq4_pair_u8(dp[3].add(b * 16), mask128), xv),
                            D::dot(state, unpack_aq4_pair_u8(dp[4].add(b * 16), mask128), xv),
                            D::dot(state, unpack_aq4_pair_u8(dp[5].add(b * 16), mask128), xv),
                            D::dot(state, unpack_aq4_pair_u8(dp[6].add(b * 16), mask128), xv),
                            D::dot(state, unpack_aq4_pair_u8(dp[7].add(b * 16), mask128), xv),
                        );
                        let dots = _mm256_cvtepi32_ps(raw);
                        let xsum = _mm256_set1_ps((*bias_128.get_unchecked(b) >> 7) as f32);
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(b));
                        let term = _mm256_fmadd_ps(wa, dots, _mm256_mul_ps(wb, xsum));
                        acc = _mm256_fmadd_ps(term, xs, acc);
                    }
                    b0 = b_end;
                }
                _mm256_storeu_ps(dst.add(i - row_start), acc);
                i += 8;
            }
        }
        i
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn aq4_4x2p_with<
        const PAIRS: usize,
        const BPG: usize,
        const IS_OFFSET: bool,
        D: Aq4BlockDot,
    >(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        r0: usize,
        state: D::State,
    ) -> usize {
        let data_ptr = aq4.data.as_ptr();
        let scales_ptr = aq4.scales.as_ptr();
        let bias_w_ptr = aq4.bias.as_ptr();
        let row_data = blocks * mcf::AQ4_BLOCK_BYTES;
        let row_scale = aq4.groups_per_row * 2;
        let row_len = blocks * BLOCK;
        let mut i = row_start;
        // SAFETY: bounds checked in `matmat_aq4_prequant`; AVX2+FMA+F16C enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            while i + 4 <= row_end {
                let dp: [*const u8; 4] = std::array::from_fn(|j| data_ptr.add((i + j) * row_data));
                let sp: [*const u8; 4] =
                    std::array::from_fn(|j| scales_ptr.add((i + j) * row_scale));
                let bp: [*const u8; 4] =
                    std::array::from_fn(|j| bias_w_ptr.add((i + j) * row_scale));
                let mut acc = [_mm256_setzero_ps(); PAIRS];
                let mut b0 = 0usize;
                while b0 < blocks {
                    let off = (b0 / BPG) * 2;
                    let wa128 = load_fp16_x4(sp, off);
                    let wb128_raw = load_fp16_x4(bp, off);
                    let wb128 = if IS_OFFSET {
                        _mm_mul_ps(wa128, wb128_raw)
                    } else {
                        wb128_raw
                    };
                    let wa256 = _mm256_set_m128(wa128, wa128);
                    let wb256 = _mm256_set_m128(wb128, wb128);
                    let b_end = (b0 + BPG).min(blocks);
                    for b in b0..b_end {
                        let w0 = unpack_aq4_pair_u8(dp[0].add(b * 16), mask128);
                        let w1 = unpack_aq4_pair_u8(dp[1].add(b * 16), mask128);
                        let w2 = unpack_aq4_pair_u8(dp[2].add(b * 16), mask128);
                        let w3 = unpack_aq4_pair_u8(dp[3].add(b * 16), mask128);
                        for (p, acc_p) in acc.iter_mut().enumerate() {
                            let ra = r0 + p * 2;
                            let rb = ra + 1;
                            let xa = _mm256_loadu_si256(
                                q8_pair.as_ptr().add(ra * row_len + b * BLOCK).cast(),
                            );
                            let raw_a = reduce_4x8(
                                D::dot(state, w0, xa),
                                D::dot(state, w1, xa),
                                D::dot(state, w2, xa),
                                D::dot(state, w3, xa),
                            );
                            let xb = _mm256_loadu_si256(
                                q8_pair.as_ptr().add(rb * row_len + b * BLOCK).cast(),
                            );
                            let raw_b = reduce_4x8(
                                D::dot(state, w0, xb),
                                D::dot(state, w1, xb),
                                D::dot(state, w2, xb),
                                D::dot(state, w3, xb),
                            );
                            let dots = _mm256_cvtepi32_ps(_mm256_set_m128i(raw_b, raw_a));
                            let xsum_a =
                                _mm_set1_ps((*bias_128.get_unchecked(ra * blocks + b) >> 7) as f32);
                            let xsum_b =
                                _mm_set1_ps((*bias_128.get_unchecked(rb * blocks + b) >> 7) as f32);
                            let xsum256 = _mm256_set_m128(xsum_b, xsum_a);
                            let xs_a = _mm_set1_ps(*x_scales.get_unchecked(ra * blocks + b));
                            let xs_b = _mm_set1_ps(*x_scales.get_unchecked(rb * blocks + b));
                            let xs256 = _mm256_set_m128(xs_b, xs_a);
                            let term = _mm256_fmadd_ps(wa256, dots, _mm256_mul_ps(wb256, xsum256));
                            *acc_p = _mm256_fmadd_ps(term, xs256, *acc_p);
                        }
                    }
                    b0 = b_end;
                }
                let col = i - row0;
                for (p, &acc_p) in acc.iter().enumerate() {
                    let ra = r0 + p * 2;
                    let rb = ra + 1;
                    _mm_storeu_ps(dst.add(ra * ld + col), _mm256_castps256_ps128(acc_p));
                    _mm_storeu_ps(dst.add(rb * ld + col), _mm256_extractf128_ps::<1>(acc_p));
                }
                i += 4;
            }
        }
        i
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn aq4_4xm_with<
        const M: usize,
        const BPG: usize,
        const IS_OFFSET: bool,
        D: Aq4BlockDot,
    >(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        r0: usize,
        state: D::State,
    ) -> usize {
        let data_ptr = aq4.data.as_ptr();
        let scales_ptr = aq4.scales.as_ptr();
        let bias_w_ptr = aq4.bias.as_ptr();
        let row_data = blocks * mcf::AQ4_BLOCK_BYTES;
        let row_scale = aq4.groups_per_row * 2;
        let row_len = blocks * BLOCK;
        let mut i = row_start;
        // SAFETY: bounds checked in `matmat_aq4_prequant`; AVX2+FMA+F16C enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            while i + 4 <= row_end {
                let dp: [*const u8; 4] = std::array::from_fn(|j| data_ptr.add((i + j) * row_data));
                let sp: [*const u8; 4] =
                    std::array::from_fn(|j| scales_ptr.add((i + j) * row_scale));
                let bp: [*const u8; 4] =
                    std::array::from_fn(|j| bias_w_ptr.add((i + j) * row_scale));
                let mut acc = [_mm_setzero_ps(); M];
                let mut b0 = 0usize;
                while b0 < blocks {
                    let off = (b0 / BPG) * 2;
                    let wa = load_fp16_x4(sp, off);
                    let wb_raw = load_fp16_x4(bp, off);
                    let wb = if IS_OFFSET {
                        _mm_mul_ps(wa, wb_raw)
                    } else {
                        wb_raw
                    };
                    let b_end = (b0 + BPG).min(blocks);
                    for b in b0..b_end {
                        let w0 = unpack_aq4_pair_u8(dp[0].add(b * 16), mask128);
                        let w1 = unpack_aq4_pair_u8(dp[1].add(b * 16), mask128);
                        let w2 = unpack_aq4_pair_u8(dp[2].add(b * 16), mask128);
                        let w3 = unpack_aq4_pair_u8(dp[3].add(b * 16), mask128);
                        for (t, acc_t) in acc.iter_mut().enumerate() {
                            let r = r0 + t;
                            let xv = _mm256_loadu_si256(
                                q8_pair.as_ptr().add(r * row_len + b * BLOCK).cast(),
                            );
                            let raw = reduce_4x8(
                                D::dot(state, w0, xv),
                                D::dot(state, w1, xv),
                                D::dot(state, w2, xv),
                                D::dot(state, w3, xv),
                            );
                            let dots = _mm_cvtepi32_ps(raw);
                            let xsum =
                                _mm_set1_ps((*bias_128.get_unchecked(r * blocks + b) >> 7) as f32);
                            let xs = _mm_set1_ps(*x_scales.get_unchecked(r * blocks + b));
                            let term = _mm_fmadd_ps(wa, dots, _mm_mul_ps(wb, xsum));
                            *acc_t = _mm_fmadd_ps(term, xs, *acc_t);
                        }
                    }
                    b0 = b_end;
                }
                for (t, &acc_t) in acc.iter().enumerate() {
                    let out_ptr = dst.add((r0 + t) * ld + (i - row0));
                    _mm_storeu_ps(out_ptr, acc_t);
                }
                i += 4;
            }
        }
        i
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn aq4_1xm_with<
        const M: usize,
        const BPG: usize,
        const IS_OFFSET: bool,
        D: Aq4BlockDot,
    >(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row_start: usize,
        row_end: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        r0: usize,
        state: D::State,
    ) {
        let data_ptr = aq4.data.as_ptr();
        let scales_ptr = aq4.scales.as_ptr();
        let bias_w_ptr = aq4.bias.as_ptr();
        let row_data = blocks * mcf::AQ4_BLOCK_BYTES;
        let row_scale = aq4.groups_per_row * 2;
        let row_len = blocks * BLOCK;
        // SAFETY: bounds checked in `matmat_aq4_prequant`; AVX2+FMA+F16C enabled.
        unsafe {
            let mask128 = _mm_set1_epi8(0x0F);
            for i in row_start..row_end {
                let dp = data_ptr.add(i * row_data);
                let sp = scales_ptr.add(i * row_scale);
                let bp = bias_w_ptr.add(i * row_scale);
                let mut acc = [0.0f32; M];
                let mut b0 = 0usize;
                while b0 < blocks {
                    let off = (b0 / BPG) * 2;
                    let wa = fp16_to_f32(u16::from_le_bytes([*sp.add(off), *sp.add(off + 1)]));
                    let wb_raw = fp16_to_f32(u16::from_le_bytes([*bp.add(off), *bp.add(off + 1)]));
                    let wb = if IS_OFFSET { wa * wb_raw } else { wb_raw };
                    let b_end = (b0 + BPG).min(blocks);
                    for b in b0..b_end {
                        let w = unpack_aq4_pair_u8(dp.add(b * 16), mask128);
                        for (t, acc_t) in acc.iter_mut().enumerate() {
                            let r = r0 + t;
                            let xv = _mm256_loadu_si256(
                                q8_pair.as_ptr().add(r * row_len + b * BLOCK).cast(),
                            );
                            let d = hsum8_epi32(D::dot(state, w, xv)) as f32;
                            let xsum = (*bias_128.get_unchecked(r * blocks + b) >> 7) as f32;
                            let xs = *x_scales.get_unchecked(r * blocks + b);
                            // Hardware FMA through the intrinsic: `f32::mul_add`
                            // can fall back to a libm `fmaf` that double-rounds.
                            let fma = |a: f32, b: f32, c: f32| {
                                _mm_cvtss_f32(_mm_fmadd_ss(
                                    _mm_set_ss(a),
                                    _mm_set_ss(b),
                                    _mm_set_ss(c),
                                ))
                            };
                            *acc_t = fma(fma(wa, d, wb * xsum), xs, *acc_t);
                        }
                    }
                    b0 = b_end;
                }
                for (t, &v) in acc.iter().enumerate() {
                    *dst.add((r0 + t) * ld + (i - row0)) = v;
                }
            }
        }
    }

    struct Aq4TileRunner<'a, const BPG: usize, const IS_OFFSET: bool, D: Aq4BlockDot> {
        ld: usize,
        aq4: &'a Aq4Weights<'a>,
        row0: usize,
        blocks: usize,
        q8_pair: &'a [i8],
        x_scales: &'a [f32],
        bias_128: &'a [i32],
        state: D::State,
    }

    impl<const BPG: usize, const IS_OFFSET: bool, D: Aq4BlockDot> PrequantTiles
        for Aq4TileRunner<'_, BPG, IS_OFFSET, D>
    {
        #[inline(always)]
        unsafe fn run_1row(&self, dst: *mut f32, tile_r0: usize, tile_r1: usize, r: usize) {
            let row_len = self.blocks * BLOCK;
            let col0 = tile_r0 - self.row0;
            unsafe {
                let next = aq4_8x1_with::<BPG, IS_OFFSET, D>(
                    dst.add(r * self.ld + col0),
                    self.aq4,
                    tile_r0,
                    tile_r1,
                    self.blocks,
                    &self.q8_pair[r * row_len..(r + 1) * row_len],
                    &self.x_scales[r * self.blocks..(r + 1) * self.blocks],
                    &self.bias_128[r * self.blocks..(r + 1) * self.blocks],
                    self.state,
                );
                let tail = aq4_4xm_with::<1, BPG, IS_OFFSET, D>(
                    dst,
                    self.ld,
                    self.aq4,
                    self.row0,
                    next,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.state,
                );
                aq4_1xm_with::<1, BPG, IS_OFFSET, D>(
                    dst,
                    self.ld,
                    self.aq4,
                    self.row0,
                    tail,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.state,
                );
            }
        }

        #[inline(always)]
        unsafe fn run_2p<const PAIRS: usize, const M: usize>(
            &self,
            dst: *mut f32,
            tile_r0: usize,
            tile_r1: usize,
            r: usize,
        ) {
            unsafe {
                let next = aq4_4x2p_with::<PAIRS, BPG, IS_OFFSET, D>(
                    dst,
                    self.ld,
                    self.aq4,
                    self.row0,
                    tile_r0,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.state,
                );
                aq4_1xm_with::<M, BPG, IS_OFFSET, D>(
                    dst,
                    self.ld,
                    self.aq4,
                    self.row0,
                    next,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.state,
                );
            }
        }

        #[inline(always)]
        unsafe fn run_3row(&self, dst: *mut f32, tile_r0: usize, tile_r1: usize, r: usize) {
            unsafe {
                let next = aq4_4xm_with::<3, BPG, IS_OFFSET, D>(
                    dst,
                    self.ld,
                    self.aq4,
                    self.row0,
                    tile_r0,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.state,
                );
                aq4_1xm_with::<3, BPG, IS_OFFSET, D>(
                    dst,
                    self.ld,
                    self.aq4,
                    self.row0,
                    next,
                    tile_r1,
                    self.blocks,
                    self.q8_pair,
                    self.x_scales,
                    self.bias_128,
                    r,
                    self.state,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn aq4_prequant_with<const BPG: usize, const IS_OFFSET: bool, D: Aq4BlockDot>(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        n: usize,
        state: D::State,
    ) {
        let runner = Aq4TileRunner::<BPG, IS_OFFSET, D> {
            ld,
            aq4,
            row0,
            blocks,
            q8_pair,
            x_scales,
            bias_128,
            state,
        };
        unsafe { dispatch_prequant_tiles(dst, row0, row1, blocks, n, &runner) };
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn dispatch_aq4_prequant<D: Aq4BlockDot>(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        n: usize,
        state: D::State,
    ) {
        let is_offset = matches!(aq4.form, mcf::AqForm::Offset);
        // SAFETY: forwarded from caller.
        unsafe {
            match (is_offset, aq4.group / BLOCK) {
                (true, 1) => aq4_prequant_with::<1, true, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
                (true, 2) => aq4_prequant_with::<2, true, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
                (true, 4) => aq4_prequant_with::<4, true, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
                (true, _) => aq4_prequant_with::<8, true, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
                (false, 1) => aq4_prequant_with::<1, false, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
                (false, 2) => aq4_prequant_with::<2, false, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
                (false, 4) => aq4_prequant_with::<4, false, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
                (false, _) => aq4_prequant_with::<8, false, D>(
                    dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, state,
                ),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn matmat_aq4_prequant_vnni(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        n: usize,
    ) {
        // SAFETY: forwarded from `matmat_aq4_prequant`.
        unsafe {
            let zero = _mm256_setzero_si256();
            dispatch_aq4_prequant::<Aq4VnniBlockDot>(
                dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, zero,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matmat_aq4_prequant_avx2(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        n: usize,
    ) {
        // SAFETY: forwarded from `matmat_aq4_prequant`; unsigned 4-bit `0..=15`
        // x signed `i8` has max pair sum `2 * 15 * 128 = 3840 << 32767`.
        unsafe {
            let ones = _mm256_set1_epi16(1);
            dispatch_aq4_prequant::<Aq4Avx2BlockDot>(
                dst, ld, aq4, row0, row1, blocks, q8_pair, x_scales, bias_128, n, ones,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::BLOCK;
    use crate::quant::{Aq4Weights, NQ4_BLOCK_BYTES, Nq4Weights};
    use core::arch::x86_64::*;

    /// Tokens whose float accumulators stay live across a row tile's blocks.
    const TOKEN_CHUNK: usize = 32;

    /// Transposes sixteen rows of sixteen dwords: lane `l` of `out[c]` is
    /// dword `c` of `r[l]`.
    #[inline(always)]
    unsafe fn transpose16(r: [__m512i; 16]) -> [__m512i; 16] {
        // SAFETY: pure register shuffles under the caller's AVX-512F.
        unsafe {
            let mut t = [_mm512_setzero_si512(); 16];
            for i in 0..8 {
                t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
                t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
            }
            // u[g][k] lane L holds column 4L + k of rows 4g..4g+3.
            let mut u = [[_mm512_setzero_si512(); 4]; 4];
            for g in 0..4 {
                let (a, b, c, d) = (t[4 * g], t[4 * g + 1], t[4 * g + 2], t[4 * g + 3]);
                u[g][0] = _mm512_unpacklo_epi64(a, c);
                u[g][1] = _mm512_unpackhi_epi64(a, c);
                u[g][2] = _mm512_unpacklo_epi64(b, d);
                u[g][3] = _mm512_unpackhi_epi64(b, d);
            }
            let mut out = [_mm512_setzero_si512(); 16];
            for k in 0..4 {
                let x0 = _mm512_shuffle_i32x4::<0x88>(u[0][k], u[1][k]);
                let x1 = _mm512_shuffle_i32x4::<0xDD>(u[0][k], u[1][k]);
                let y0 = _mm512_shuffle_i32x4::<0x88>(u[2][k], u[3][k]);
                let y1 = _mm512_shuffle_i32x4::<0xDD>(u[2][k], u[3][k]);
                out[k] = _mm512_shuffle_i32x4::<0x88>(x0, y0);
                out[8 + k] = _mm512_shuffle_i32x4::<0xDD>(x0, y0);
                out[4 + k] = _mm512_shuffle_i32x4::<0x88>(x1, y1);
                out[12 + k] = _mm512_shuffle_i32x4::<0xDD>(x1, y1);
            }
            out
        }
    }

    /// A 4-bit format the lane-per-row kernel can fold: how a block's nibble
    /// dwords become `u8` weights, which per-group scale vectors a row tile
    /// needs, and how one token's dot joins the float accumulator.
    trait Kind4 {
        /// Scale vectors of one group, one lane per row.
        type Group: Copy;
        /// Reads group scales at byte offset `off` of each lane's scale row.
        unsafe fn group(
            &self,
            sp: &[*const u8; 16],
            bp: &[*const u8; 16],
            off: usize,
        ) -> Self::Group;
        /// `u8` weights for the low and high nibbles of the dword `nj`.
        unsafe fn weights(&self, nj: __m512i) -> (__m512i, __m512i);
        /// Adds one block of one token to `facc`; `bias` is the activation's
        /// `bias_128` entry for the block.
        unsafe fn fold(
            &self,
            g: Self::Group,
            dot: __m512i,
            facc: __m512,
            xs: f32,
            bias: i32,
        ) -> __m512;
    }

    struct Nq4Kind {
        table: __m512i,
        nibble: __m512i,
    }

    impl Kind4 for Nq4Kind {
        type Group = __m512;
        #[inline(always)]
        unsafe fn group(&self, sp: &[*const u8; 16], _bp: &[*const u8; 16], off: usize) -> __m512 {
            // SAFETY: each lane's scale row covers `off..off + 2`.
            unsafe {
                let bits: [u32; 16] = std::array::from_fn(|l| {
                    u32::from(u16::from_le_bytes([*sp[l].add(off), *sp[l].add(off + 1)])) << 16
                });
                _mm512_loadu_ps(bits.as_ptr().cast())
            }
        }
        #[inline(always)]
        unsafe fn weights(&self, nj: __m512i) -> (__m512i, __m512i) {
            // SAFETY: pure register arithmetic under the caller's features.
            unsafe {
                (
                    _mm512_shuffle_epi8(self.table, _mm512_and_si512(nj, self.nibble)),
                    _mm512_shuffle_epi8(
                        self.table,
                        _mm512_and_si512(_mm512_srli_epi16::<4>(nj), self.nibble),
                    ),
                )
            }
        }
        #[inline(always)]
        unsafe fn fold(
            &self,
            ws: __m512,
            dot: __m512i,
            facc: __m512,
            xs: f32,
            bias: i32,
        ) -> __m512 {
            // SAFETY: pure register arithmetic under the caller's features.
            unsafe {
                let dots = _mm512_cvtepi32_ps(_mm512_sub_epi32(dot, _mm512_set1_epi32(bias)));
                _mm512_add_ps(
                    facc,
                    _mm512_mul_ps(dots, _mm512_mul_ps(ws, _mm512_set1_ps(xs))),
                )
            }
        }
    }

    struct Aq4Kind<const IS_OFFSET: bool> {
        nibble: __m512i,
    }

    impl<const IS_OFFSET: bool> Kind4 for Aq4Kind<IS_OFFSET> {
        /// Scale and offset-or-minimum, as the 256-bit fold forms them.
        type Group = (__m512, __m512);
        #[inline(always)]
        unsafe fn group(
            &self,
            sp: &[*const u8; 16],
            bp: &[*const u8; 16],
            off: usize,
        ) -> (__m512, __m512) {
            // SAFETY: each lane's scale and bias rows cover `off..off + 2`.
            unsafe {
                let load = |p: &[*const u8; 16]| {
                    let raw: [u16; 16] = std::array::from_fn(|l| {
                        u16::from_le_bytes([*p[l].add(off), *p[l].add(off + 1)])
                    });
                    _mm512_cvtph_ps(_mm256_loadu_si256(raw.as_ptr() as *const __m256i))
                };
                let wa = load(sp);
                let wb_raw = load(bp);
                (
                    wa,
                    if IS_OFFSET {
                        _mm512_mul_ps(wa, wb_raw)
                    } else {
                        wb_raw
                    },
                )
            }
        }
        #[inline(always)]
        unsafe fn weights(&self, nj: __m512i) -> (__m512i, __m512i) {
            // SAFETY: pure register arithmetic under the caller's features.
            unsafe {
                (
                    _mm512_and_si512(nj, self.nibble),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(nj), self.nibble),
                )
            }
        }
        #[inline(always)]
        unsafe fn fold(
            &self,
            (wa, wb): (__m512, __m512),
            dot: __m512i,
            facc: __m512,
            xs: f32,
            bias: i32,
        ) -> __m512 {
            // SAFETY: pure register arithmetic under the caller's features.
            unsafe {
                let xsum = _mm512_set1_ps((bias >> 7) as f32);
                let term = _mm512_fmadd_ps(wa, _mm512_cvtepi32_ps(dot), _mm512_mul_ps(wb, xsum));
                _mm512_fmadd_ps(term, _mm512_set1_ps(xs), facc)
            }
        }
    }

    /// Shape of a 4-bit weight matrix and its activation batch.
    struct Tiles<'a> {
        ld: usize,
        data: *const u8,
        scales: *const u8,
        bias_w: *const u8,
        row_scale: usize,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &'a [i8],
        x_scales: &'a [f32],
        bias_128: &'a [i32],
        n: usize,
    }

    /// One lane per weight row: sixteen rows' 4-bit blocks are transposed so
    /// each `vpdpbusd` yields sixteen finished block dots and the per-block
    /// horizontal reduction of the row-major kernels disappears. The weight
    /// transpose and nibble decode run once per block and serve every token
    /// of the chunk. Per output the float fold is the 256-bit kernels' in
    /// block order, so results match them bit for bit.
    #[inline(always)]
    unsafe fn prequant_tiles<K: Kind4, const BPG: usize>(dst: *mut f32, kind: &K, t: &Tiles<'_>) {
        let Tiles {
            ld,
            data,
            scales,
            bias_w,
            row_scale,
            row0,
            row1,
            blocks,
            q8_pair,
            x_scales,
            bias_128,
            n,
        } = *t;
        let row_data = blocks * NQ4_BLOCK_BYTES;
        let row_len = blocks * BLOCK;
        // SAFETY: the caller verified the features, `row1 <= rows`, and that
        // `q8_pair`, `x_scales`, `bias_128` and `dst` cover `n` tokens.
        unsafe {
            let mut tile = row0;
            while tile < row1 {
                let valid = (row1 - tile).min(16);
                let lane_mask = ((1u32 << valid) - 1) as __mmask16;
                // Lanes past the last row re-read the final valid row and are
                // never stored.
                let row_of = |l: usize| tile + l.min(valid - 1);
                let dp: [*const u8; 16] = std::array::from_fn(|l| data.add(row_of(l) * row_data));
                let sp: [*const u8; 16] =
                    std::array::from_fn(|l| scales.add(row_of(l) * row_scale));
                let bp: [*const u8; 16] =
                    std::array::from_fn(|l| bias_w.add(row_of(l) * row_scale));
                let mut tok0 = 0usize;
                while tok0 < n {
                    let tcnt = (n - tok0).min(TOKEN_CHUNK);
                    let mut facc = [_mm512_setzero_ps(); TOKEN_CHUNK];
                    let mut grp = kind.group(&sp, &bp, 0);
                    let mut b4 = 0usize;
                    while b4 < blocks {
                        let nb = (blocks - b4).min(4);
                        let byte_mask = u64::MAX >> (64 - nb * NQ4_BLOCK_BYTES);
                        let rows16: [__m512i; 16] = std::array::from_fn(|l| {
                            _mm512_maskz_loadu_epi8(byte_mask, dp[l].add(b4 * 16) as *const i8)
                        });
                        let cols = transpose16(rows16);
                        for kb in 0..nb {
                            let b = b4 + kb;
                            let mut w = [_mm512_setzero_si512(); 8];
                            for j in 0..4 {
                                (w[j], w[4 + j]) = kind.weights(cols[4 * kb + j]);
                            }
                            if b.is_multiple_of(BPG) {
                                grp = kind.group(&sp, &bp, (b / BPG) * 2);
                            }
                            for (tt, facc_t) in facc[..tcnt].iter_mut().enumerate() {
                                let tok = tok0 + tt;
                                let xp = q8_pair
                                    .as_ptr()
                                    .add(tok * row_len + b * BLOCK)
                                    .cast::<i32>();
                                let mut acc = _mm512_setzero_si512();
                                for (j, wj) in w.iter().enumerate() {
                                    let xd = core::ptr::read_unaligned(xp.add(j));
                                    acc = _mm512_dpbusd_epi32(acc, *wj, _mm512_set1_epi32(xd));
                                }
                                *facc_t = kind.fold(
                                    grp,
                                    acc,
                                    *facc_t,
                                    *x_scales.get_unchecked(tok * blocks + b),
                                    *bias_128.get_unchecked(tok * blocks + b),
                                );
                            }
                        }
                        b4 += 4;
                    }
                    for (tt, &facc_t) in facc[..tcnt].iter().enumerate() {
                        _mm512_mask_storeu_ps(
                            dst.add((tok0 + tt) * ld + (tile - row0)),
                            lane_mask,
                            facc_t,
                        );
                    }
                    tok0 += tcnt;
                }
                tile += 16;
            }
        }
    }

    /// Batched `nq4 x q8` over weight rows `row0..row1`, `dst` laid out with
    /// row stride `ld >= row1 - row0`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn matmat_nq4_prequant(
        dst: *mut f32,
        ld: usize,
        nq4: &Nq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        n: usize,
    ) {
        // SAFETY: forwarded from `matmat_nq4_prequant`.
        unsafe {
            let kind = Nq4Kind {
                table: _mm512_broadcast_i32x4(_mm_loadu_si128(
                    crate::quant::NQ4_LEVELS_U8.as_ptr() as *const __m128i,
                )),
                nibble: _mm512_set1_epi8(0x0F),
            };
            let t = Tiles {
                ld,
                data: nq4.data.as_ptr(),
                scales: nq4.scales.as_ptr(),
                bias_w: nq4.scales.as_ptr(),
                row_scale: nq4.groups_per_row * 2,
                row0,
                row1,
                blocks,
                q8_pair,
                x_scales,
                bias_128,
                n,
            };
            match nq4.blocks_per_group {
                1 => prequant_tiles::<_, 1>(dst, &kind, &t),
                2 => prequant_tiles::<_, 2>(dst, &kind, &t),
                4 => prequant_tiles::<_, 4>(dst, &kind, &t),
                _ => prequant_tiles::<_, 8>(dst, &kind, &t),
            }
        }
    }

    /// Batched `aq4 x q8` over weight rows `row0..row1`, `dst` laid out with
    /// row stride `ld >= row1 - row0`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn matmat_aq4_prequant(
        dst: *mut f32,
        ld: usize,
        aq4: &Aq4Weights<'_>,
        row0: usize,
        row1: usize,
        blocks: usize,
        q8_pair: &[i8],
        x_scales: &[f32],
        bias_128: &[i32],
        n: usize,
    ) {
        // SAFETY: forwarded from `matmat_aq4_prequant`.
        unsafe {
            let nibble = _mm512_set1_epi8(0x0F);
            let t = Tiles {
                ld,
                data: aq4.data.as_ptr(),
                scales: aq4.scales.as_ptr(),
                bias_w: aq4.bias.as_ptr(),
                row_scale: aq4.groups_per_row * 2,
                row0,
                row1,
                blocks,
                q8_pair,
                x_scales,
                bias_128,
                n,
            };
            let offset = matches!(aq4.form, mcf::AqForm::Offset);
            match (offset, aq4.group / BLOCK) {
                (true, 1) => prequant_tiles::<_, 1>(dst, &Aq4Kind::<true> { nibble }, &t),
                (true, 2) => prequant_tiles::<_, 2>(dst, &Aq4Kind::<true> { nibble }, &t),
                (true, 4) => prequant_tiles::<_, 4>(dst, &Aq4Kind::<true> { nibble }, &t),
                (true, _) => prequant_tiles::<_, 8>(dst, &Aq4Kind::<true> { nibble }, &t),
                (false, 1) => prequant_tiles::<_, 1>(dst, &Aq4Kind::<false> { nibble }, &t),
                (false, 2) => prequant_tiles::<_, 2>(dst, &Aq4Kind::<false> { nibble }, &t),
                (false, 4) => prequant_tiles::<_, 4>(dst, &Aq4Kind::<false> { nibble }, &t),
                (false, _) => prequant_tiles::<_, 8>(dst, &Aq4Kind::<false> { nibble }, &t),
            }
        }
    }

    /// One tile of up to sixteen signed-int8 weight rows against `n`
    /// activation rows (`q8` in element order), one zmm lane per weight row:
    /// the sixteen rows' blocks are transposed once and serve every token. The
    /// weights are biased to unsigned (`w ^ 0x80 = w + 128`) for `vpdpbusd`,
    /// and `x_bias = 128 * sum(x_block)` removes the bias, so each block dot is
    /// exact. The float fold is the 256-bit kernels'
    /// `acc += f32(dot) * (w_scale * x_scale)` in block order.
    ///
    /// `rows` are the row base pointers (lanes `valid..16` repeat a valid row
    /// and are never stored) and `w_scales` holds `[16][blocks]` scales.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn int8_tile(
        dst: &mut [f32],
        ld: usize,
        col: usize,
        valid: usize,
        rows: &[*const i8; 16],
        w_scales: &[f32],
        q8: &[i8],
        x_scales: &[f32],
        x_bias: &[i32],
        n: usize,
        blocks: usize,
    ) {
        let row_len = blocks * BLOCK;
        // SAFETY: each row pointer covers `blocks * 32` bytes (loads past the
        // end are masked), `w_scales` holds `16 * blocks` floats, and `q8`,
        // `x_scales`, `x_bias` and `dst` cover `n` tokens.
        unsafe {
            let flip = _mm512_set1_epi8(i8::MIN);
            let lane_mask = ((1u32 << valid) - 1) as __mmask16;
            let mut tok0 = 0usize;
            while tok0 < n {
                let tcnt = (n - tok0).min(TOKEN_CHUNK);
                let mut facc = [_mm512_setzero_ps(); TOKEN_CHUNK];
                let mut b2 = 0usize;
                while b2 < blocks {
                    let nb = (blocks - b2).min(2);
                    let byte_mask = u64::MAX >> (64 - nb * BLOCK);
                    let rows16: [__m512i; 16] = std::array::from_fn(|l| {
                        _mm512_maskz_loadu_epi8(byte_mask, rows[l].add(b2 * BLOCK))
                    });
                    let cols = transpose16(rows16);
                    for kb in 0..nb {
                        let b = b2 + kb;
                        let w: [__m512i; 8] =
                            std::array::from_fn(|j| _mm512_xor_si512(cols[8 * kb + j], flip));
                        let ws_lanes: [f32; 16] = std::array::from_fn(|l| w_scales[l * blocks + b]);
                        let ws = _mm512_loadu_ps(ws_lanes.as_ptr());
                        for (tt, facc_t) in facc[..tcnt].iter_mut().enumerate() {
                            let tok = tok0 + tt;
                            let xp = q8.as_ptr().add(tok * row_len + b * BLOCK).cast::<i32>();
                            let mut acc = _mm512_setzero_si512();
                            for (j, wj) in w.iter().enumerate() {
                                let xd = core::ptr::read_unaligned(xp.add(j));
                                acc = _mm512_dpbusd_epi32(acc, *wj, _mm512_set1_epi32(xd));
                            }
                            acc = _mm512_sub_epi32(
                                acc,
                                _mm512_set1_epi32(*x_bias.get_unchecked(tok * blocks + b)),
                            );
                            let xs = _mm512_set1_ps(*x_scales.get_unchecked(tok * blocks + b));
                            *facc_t = _mm512_add_ps(
                                *facc_t,
                                _mm512_mul_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(ws, xs)),
                            );
                        }
                    }
                    b2 += 2;
                }
                for (tt, &facc_t) in facc[..tcnt].iter().enumerate() {
                    _mm512_mask_storeu_ps(
                        dst.as_mut_ptr().add((tok0 + tt) * ld + col),
                        lane_mask,
                        facc_t,
                    );
                }
                tok0 += tcnt;
            }
        }
    }

    /// [`super::avx2::repacked_8x4_vnni`] over two adjacent 8-row groups at
    /// once: one zmm lane per row, rows `0..8` from `w0` and `8..16` from
    /// `w1`. The integer dots and the float fold are the 256-bit kernel's per
    /// row, so `out[m * 16 + j]` equals what it yields for token `m`, row `j`.
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn repacked_16x4(
        w0: &[u8],
        w1: &[u8],
        s0: &[f32],
        s1: &[f32],
        x_quad: &[i32],
        x_meta: &[u32],
        out: &mut [f32; 64],
    ) {
        let bpr = s0.len() / 8;
        // SAFETY: each group holds `bpr * 128` bytes and `bpr * 8` scales,
        // `x_quad` `bpr * 32` i32 and `x_meta` `bpr * 8` u32.
        unsafe {
            let mask = _mm512_set1_epi8(0x0F);
            let mut sum = [_mm512_setzero_ps(); 4];
            for b in 0..bpr {
                let mut acc = [_mm512_setzero_si512(); 4];
                for s in 0..4 {
                    let raw = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(
                            w0.as_ptr().add(b * 128 + s * 32).cast(),
                        )),
                        _mm256_loadu_si256(w1.as_ptr().add(b * 128 + s * 32).cast()),
                    );
                    let w_lo = _mm512_and_si512(raw, mask);
                    let w_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(raw), mask);
                    for (m, acc_m) in acc.iter_mut().enumerate() {
                        let lo = *x_quad.get_unchecked(b * 32 + 4 * (2 * s) + m);
                        let hi = *x_quad.get_unchecked(b * 32 + 4 * (2 * s + 1) + m);
                        *acc_m = _mm512_dpbusd_epi32(*acc_m, w_lo, _mm512_set1_epi32(lo));
                        *acc_m = _mm512_dpbusd_epi32(*acc_m, w_hi, _mm512_set1_epi32(hi));
                    }
                }
                let ws = _mm512_castsi512_ps(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_loadu_si256(s0.as_ptr().add(b * 8).cast())),
                    _mm256_loadu_si256(s1.as_ptr().add(b * 8).cast()),
                ));
                let meta = x_meta.as_ptr().add(b * 8);
                for (m, (acc_m, sum_m)) in acc.iter().zip(sum.iter_mut()).enumerate() {
                    let d = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                        *acc_m,
                        _mm512_set1_epi32(*meta.add(4 + m) as i32),
                    ));
                    let xs = _mm512_set1_ps(f32::from_bits(*meta.add(m)));
                    *sum_m = _mm512_add_ps(*sum_m, _mm512_mul_ps(d, _mm512_mul_ps(ws, xs)));
                }
            }
            for (m, sum_m) in sum.iter().enumerate() {
                _mm512_storeu_ps(out.as_mut_ptr().add(m * 16), *sum_m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Raw `q8` read from the payload must fold exactly what the resident
    /// int8 cache folds: same int8, scales widened exactly, same order. Row
    /// counts hit the pair, eight-row and single-row arms; `n` covers whole
    /// groups of four plus every tail length; both serial and all-core.
    fn assert_raw_matches_cached(dtype: DType, raw: &[u8], rows: usize, cols: usize) {
        let raw_w = QuantMat {
            rows,
            cols,
            dtype,
            raw,
            cache: None,
            packed4x8: None,
        };
        assert!(can_batch_quant(&raw_w) || !cpu::features().avx2);
        if !cpu::features().avx2 {
            return;
        }
        let built = build_quant_cache(&raw_w).expect("build cache");
        let cached_w = QuantMat {
            cache: Some(QuantCacheRef {
                q: &built.q,
                scales: &built.scales,
                blocks_per_row: built.blocks_per_row,
            }),
            ..raw_w
        };
        for n in 1..=9usize {
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
                .collect();
            let mut want = vec![0.0f32; n * rows];
            let mut got = vec![0.0f32; n * rows];
            matmat_quant_serial(&mut want, &cached_w, &x, n);
            matmat_quant_serial(&mut got, &raw_w, &x, n);
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "serial {dtype} rows={rows} n={n}");
            matmat_quant(&mut got, &raw_w, &x, n);
            assert_eq!(
                bits(&got),
                bits(&want),
                "parallel {dtype} rows={rows} n={n}"
            );
        }
    }

    #[test]
    fn raw_q8_matches_cached_q8() {
        let cols = 512usize;
        for rows in [37usize, 300] {
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
                .collect();
            let raw = mcf::encode_q_tensor(&src, rows, cols, 8).expect("encode q8");
            assert_raw_matches_cached(DType::Q8, &raw, rows, cols);
        }
    }

    #[test]
    fn raw_k6_matches_cached_k6() {
        let cols = 512usize;
        for rows in [37usize, 300] {
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
                .collect();
            let raw = mcf::encode_k_tensor(&src, rows, cols, 6).expect("encode k6");
            assert_raw_matches_cached(DType::K6, &raw, rows, cols);
        }
    }

    #[test]
    fn raw_nq4_matches_cached_nq4() {
        let cols = 512usize;
        for group in [32u32, 64, 128] {
            for rows in [37usize, 300] {
                let src: Vec<f32> = (0..rows * cols)
                    .map(|i| {
                        ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0
                    })
                    .collect();
                let (dtype, raw) =
                    mcf::encode_nq_tensor(&src, rows, cols, group).expect("encode nq4");
                assert_raw_matches_cached(dtype, &raw, rows, cols);
            }
        }
    }

    #[test]
    fn raw_tq_matches_cached_tq() {
        // 576 columns end in a partial super-block.
        let cols = 576usize;
        for group in [64u32, 128, 256] {
            for rows in [37usize, 300] {
                let src: Vec<f32> = (0..rows * cols)
                    .map(|i| {
                        ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0
                    })
                    .collect();
                let (dtype, raw) =
                    mcf::encode_tq_tensor(&src, rows, cols, group).expect("encode tq");
                assert_raw_matches_cached(dtype, &raw, rows, cols);
            }
        }
    }

    /// A row wider than the 8192 columns the kernels used to refuse must still
    /// take the batched kernels, and the parallel split, which is by weight row
    /// and never by block, must reproduce the serial result bit for bit at that
    /// width. `q8` reads its int8 payload in place; `k4` goes through the packed
    /// 4-bit arm.
    #[test]
    fn a_wide_row_is_batched() {
        let cols = 10240usize;
        let rows = 16usize;
        assert!(
            cols / BLOCK > 256,
            "the case must be past the old 8192-column cap"
        );
        if !cpu::features().avx2 {
            return;
        }

        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
            .collect();
        let q8 = mcf::encode_q_tensor(&src, rows, cols, 8).expect("encode q8");

        let size = mcf::quant_payload_size(&[rows as u64, cols as u64], DType::K4).expect("k4 size")
            as usize;
        let mut k4 = vec![0u8; size];
        let layout = quant_layout(rows, cols, DType::K4, size).expect("k4 layout");
        for c in 0..layout.scale_count {
            let off = layout.scale_off + c * 2;
            k4[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        for (i, byte) in k4[layout.data_off..].iter_mut().enumerate() {
            *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
        }

        let x: Vec<f32> = (0..4 * cols)
            .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
            .collect();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for (dtype, raw) in [(DType::Q8, &q8), (DType::K4, &k4)] {
            let w = QuantMat {
                rows,
                cols,
                dtype,
                raw,
                cache: None,
                packed4x8: None,
            };
            assert!(
                can_batch_quant(&w),
                "{dtype:?}: a {}-block row must be batchable",
                cols / BLOCK
            );
            for n in [2usize, 4] {
                let mut want = vec![0.0f32; n * rows];
                let mut got = vec![0.0f32; n * rows];
                matmat_quant_serial(&mut want, &w, &x[..n * cols], n);
                matmat_quant(&mut got, &w, &x[..n * cols], n);
                assert_eq!(bits(&got), bits(&want), "{dtype:?} n={n}");
            }
        }
    }

    /// Two matrices over one activation, above `MIN_WORK`, with row counts that
    /// do not divide the chunk size evenly: the grouped dispatch must reproduce
    /// the separate calls bit for bit.
    #[test]
    fn packed4_group_matches_separate_calls() {
        let cols = 512usize;
        let (rows_a, rows_b) = (2048usize, 1024usize);
        let mk = |rows: usize| -> Vec<u8> {
            let size = mcf::quant_payload_size(&[rows as u64, cols as u64], DType::K4)
                .expect("size") as usize;
            let mut raw = vec![0u8; size];
            let layout = quant_layout(rows, cols, DType::K4, size).expect("layout");
            for c in 0..layout.scale_count {
                let off = layout.scale_off + c * 2;
                raw[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            }
            for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
                *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3]
            }
            raw
        };
        let (raw_a, raw_b) = (mk(rows_a), mk(rows_b));
        let wa = QuantMat {
            rows: rows_a,
            cols,
            dtype: DType::K4,
            raw: &raw_a,
            cache: None,
            packed4x8: None,
        };
        let wb = QuantMat {
            rows: rows_b,
            cols,
            dtype: DType::K4,
            raw: &raw_b,
            cache: None,
            packed4x8: None,
        };
        let x: Vec<f32> = (0..cols).map(|i| ((i % 37) as f32 - 18.0) * 0.01).collect();

        let mut sep_a = vec![0.0f32; rows_a];
        let mut sep_b = vec![0.0f32; rows_b];
        matvec_packed4(&mut sep_a, &wa, &x).expect("a");
        matvec_packed4(&mut sep_b, &wb, &x).expect("b");

        let mut got_a = vec![0.0f32; rows_a];
        let mut got_b = vec![0.0f32; rows_b];
        matvec_packed4_group([&mut got_a[..], &mut got_b[..]], [&wa, &wb], &x).expect("group");
        for (r, (a, b)) in sep_a.iter().zip(&got_a).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "matrix a row {r}");
        }
        for (r, (a, b)) in sep_b.iter().zip(&got_b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "matrix b row {r}");
        }
    }

    /// The batched prefill tile (i8mm where the host has it, dotprod
    /// otherwise) must reproduce the single-token matvec bit for bit: both fold
    /// exact integer dots in block order and then per superblock. The row
    /// counts cover a strip remainder and a width below one strip, and nine
    /// blocks leave the last superblock partial.
    #[test]
    fn packed4_prefill_tile_matches_single_token_matvec() {
        if !cpu::features().dotprod {
            // The tile is an aarch64 dotprod kernel; the x86_64 batched path
            // folds its scales flat per block and is not the same function.
            return;
        }
        let cols = 9 * BLOCK;
        let n = 5usize;
        for rows in [20usize, 5] {
            let size = mcf::quant_payload_size(&[rows as u64, cols as u64], DType::K4)
                .expect("size") as usize;
            let layout = quant_layout(rows, cols, DType::K4, size).expect("layout");
            let mut raw = vec![0u8; size];
            for sb in 0..layout.scale_count {
                let off = layout.scale_off + sb * 2;
                raw[off..off + 2].copy_from_slice(&(0x3800u16 + (sb as u16 % 0x400)).to_le_bytes());
            }
            for b in 0..layout.sub_scale_count {
                raw[layout.sub_scale_off + b] = 1 + (b * 29 % 63) as u8;
            }
            for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
                *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
            }
            let w = QuantMat {
                rows,
                cols,
                dtype: DType::K4,
                raw: &raw,
                cache: None,
                packed4x8: None,
            };
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
                .collect();

            let mut want = vec![0.0f32; n * rows];
            for t in 0..n {
                matvec_packed4(
                    &mut want[t * rows..(t + 1) * rows],
                    &w,
                    &x[t * cols..(t + 1) * cols],
                )
                .expect("single token");
            }
            let mut got = vec![0.0f32; n * rows];
            matmat_quant(&mut got, &w, &x, n);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                // The single-token kernel's four-row block folds per
                // superblock but its leftover rows fold flat per block, so only
                // the grouped rows are bit-comparable across the two.
                if i % rows < rows / 4 * 4 {
                    assert_eq!(g.to_bits(), w.to_bits(), "rows={rows} index {i}");
                } else {
                    let tol = 1e-5 * w.abs().max(1.0);
                    assert!(
                        (g - w).abs() <= tol,
                        "rows={rows} index {i}: {g} vs {w} beyond {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed4_partial_block_and_embedding_lookup() {
        let (rows, cols) = (2, 33);
        let layout = quant_layout(rows, cols, DType::Q4, 128).unwrap();
        let mut raw = [0x87; 128];
        for scale in raw[..8].as_chunks_mut::<2>().0 {
            *scale = 0x3c00_u16.to_le_bytes();
        }
        raw[6..8].fill(0);
        let w = QuantMat {
            rows,
            cols,
            dtype: DType::Q4,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };
        let mut got = [f32::NAN; 3];
        matvec_packed4(&mut got, &w, &[1.0; 34]).unwrap();
        assert_eq!(got[0], -9.0);
        assert_eq!(got[1], -16.0);
        assert!(got[2].is_nan());
        let mut out = [f32::NAN; 34];
        dequantize_row(&mut out, &w, 1).unwrap();
        for pair in out[..32].as_chunks::<2>().0 {
            assert_eq!(*pair, [7.0, -8.0]);
        }
        assert_eq!(out[32].to_bits(), 0);
        assert!(out[33].is_nan());
        assert!(dequantize_row(&mut out, &w, rows).is_err());
        assert!(
            matvec_packed4(
                &mut got,
                &QuantMat {
                    raw: &raw[..127],
                    ..w
                },
                &[1.0; 33]
            )
            .is_err()
        );
        // The scalar path pads each row separately, not the matrix as one stream.
        assert_eq!(layout.blocks_per_row, 2);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn packed_decode_avx2_and_vnni_match_scalar() {
        let features = cpu::features();
        if !features.avx2 {
            return;
        }
        let raw: Vec<_> = (0..48).map(|i| (i * 37) as u8).collect();
        let x: Vec<_> = (0..96).map(|i| ((i * 97 % 255) - 127) as i8).collect();
        let ws = [0.3125, 0.03125, 0.125];
        let xs = [0.625, 0.015625, 0.5];
        let mut xp = [0; 96];
        let mut bias = [0; 3];
        let mut want = 0.0;
        for b in 0..3 {
            let mut weights = [0; BLOCK];
            decode_block(&mut weights, &raw[b * 16..(b + 1) * 16], 4);
            let mut dot = 0;
            for i in 0..BLOCK {
                let a = x[b * BLOCK + i];
                xp[b * BLOCK + i / 2 + (i % 2) * 16] = a;
                bias[b] += 8 * i32::from(a);
                dot += i32::from(weights[i]) * i32::from(a);
            }
            want += dot as f32 * (ws[b] * xs[b]);
        }
        // SAFETY: each buffer holds three blocks, and the ISA was detected above.
        unsafe {
            assert_eq!(
                avx2::packed_decode_row(&raw, &ws, &xp, &xs, &bias).to_bits(),
                want.to_bits()
            );
            if features.avxvnni {
                assert_eq!(
                    avx2::packed_decode_row_vnni(&raw, &ws, &xp, &xs, &bias).to_bits(),
                    want.to_bits()
                );
            }
        }
    }

    #[test]
    fn parallel_repacked_writes_tail_after_even_group_split() {
        if !cpu::features().avx2 {
            return;
        }
        let (rows, cols, n) = (17, 1024, 8);
        let blocks = rows * cols / BLOCK;
        let data_off = (blocks * 2).next_multiple_of(64);
        let mut raw = vec![0x11; data_off + blocks * 16];
        for scale in raw[..blocks * 2].as_chunks_mut::<2>().0 {
            *scale = 0x3c00_u16.to_le_bytes();
        }
        let mut w = QuantMat {
            rows,
            cols,
            dtype: DType::Q4,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };
        let packed = build_packed4x8(&w).unwrap();
        w.packed4x8 = Some(Packed4x8Ref {
            data: &packed.data,
            groups: packed.groups,
            blocks_per_row: packed.blocks_per_row,
        });
        let x = vec![1.0; n * cols];
        let mut want = vec![0.0; n * rows];
        matmat_quant_serial(&mut want, &w, &x, n);
        let mut got = vec![f32::NAN; n * rows];
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| matmat_quant(&mut got, &w, &x, n));
        assert_eq!(got, want);
    }

    fn pattern_i8(len: usize, seed: i32) -> Vec<i8> {
        (0..len)
            .map(|i| (((i as i32 * 37 + seed) % 255) - 127) as i8)
            .collect()
    }

    /// Every cached-path shape (pairs over groups of four, eight-row passes
    /// over the `n % 4` tail, single-row leftovers) must fold each output
    /// exactly as `sum += f32(dot_b) * (w_scale_b * x_scale_b)` in block order.
    /// The lane-per-row int8 kernel against the integer definition, across
    /// block counts with odd tails (two blocks per transpose), row counts that
    /// leave partial 16-row tiles, chunked token counts and offset ranges.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cached_range_zmm_matches_the_scalar_definition_for_wide_shapes() {
        if !cpu::features().zmm_vnni() {
            return;
        }
        let scale = |i: usize| 0.0011 + (i % 37) as f32 * 0.00071;
        for blocks in [1usize, 2, 3, 5, 8, 9, 17] {
            let row_len = blocks * BLOCK;
            for wrows in [1usize, 15, 16, 17, 33, 40] {
                let mut q = pattern_i8(wrows * row_len, 5 + wrows as i32);
                q[0] = i8::MIN;
                q[row_len - 1] = i8::MAX;
                let ws: Vec<f32> = (0..wrows * blocks).map(|i| scale(i * 7)).collect();
                let cache = Int8Weights {
                    q: &q,
                    scales: BlockScales::F32(&ws),
                };
                for n in [4usize, 5, 31, 32, 33, 70] {
                    let mut xq = pattern_i8(n * row_len, 11 + n as i32);
                    for v in xq.iter_mut() {
                        *v = (*v).max(-127);
                    }
                    let xs: Vec<f32> = (0..n * blocks).map(|i| scale(i * 3 + 1)).collect();
                    let rows = QuantRows {
                        n,
                        blocks,
                        q8: xq,
                        scales: xs,
                    };
                    let (i0, i1) = (wrows / 3, wrows);
                    let ld = i1 - i0;
                    let mut got = vec![f32::NAN; n * ld];
                    cached_range(
                        &mut got,
                        ld,
                        &rows,
                        SignedWeights::Int8(cache),
                        n,
                        blocks,
                        i0,
                        i1,
                    );
                    for r in 0..n {
                        for i in i0..i1 {
                            let mut want = 0.0f32;
                            for b in 0..blocks {
                                let dot: i32 = (0..BLOCK)
                                    .map(|k| {
                                        i32::from(q[i * row_len + b * BLOCK + k])
                                            * i32::from(rows.q8[r * row_len + b * BLOCK + k])
                                    })
                                    .sum();
                                want += (dot as f32)
                                    * (ws[i * blocks + b] * rows.scales[r * blocks + b]);
                            }
                            let g = got[r * ld + (i - i0)];
                            assert_eq!(
                                g.to_bits(),
                                want.to_bits(),
                                "blocks={blocks} wrows={wrows} n={n} r={r} i={i}: {g} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cached_range_matches_block_order_fold() {
        let blocks = 5;
        let row_len = blocks * BLOCK;
        let scale = |i: usize| 0.0011 + (i % 37) as f32 * 0.00071;
        for wrows in [1usize, 2, 7, 8, 9, 13, 16, 19] {
            let q = pattern_i8(wrows * row_len, 3 + wrows as i32);
            let ws: Vec<f32> = (0..wrows * blocks).map(|i| scale(i * 7)).collect();
            let cache = Int8Weights {
                q: &q,
                scales: BlockScales::F32(&ws),
            };
            for n in 1..=9usize {
                let mut xq = pattern_i8(n * row_len, 11 + n as i32);
                for v in xq.iter_mut() {
                    *v = (*v).max(-127); // activations never hold -128
                }
                let xs: Vec<f32> = (0..n * blocks).map(|i| scale(i * 3 + 1)).collect();
                let rows = QuantRows {
                    n,
                    blocks,
                    q8: xq,
                    scales: xs,
                };
                // Offset the range like a parallel chunk would.
                for (i0, i1) in [(0, wrows), (wrows / 3, wrows)] {
                    let ld = i1 - i0;
                    let mut got = vec![f32::NAN; n * ld];
                    cached_range(
                        &mut got,
                        ld,
                        &rows,
                        SignedWeights::Int8(cache),
                        n,
                        blocks,
                        i0,
                        i1,
                    );
                    for r in 0..n {
                        for i in i0..i1 {
                            let mut want = 0.0f32;
                            for b in 0..blocks {
                                let mut dot = 0i32;
                                for k in 0..BLOCK {
                                    dot += i32::from(q[i * row_len + b * BLOCK + k])
                                        * i32::from(rows.q8[r * row_len + b * BLOCK + k]);
                                }
                                want += (dot as f32)
                                    * (ws[i * blocks + b] * rows.scales[r * blocks + b]);
                            }
                            let g = got[r * ld + (i - i0)];
                            assert_eq!(
                                g.to_bits(),
                                want.to_bits(),
                                "wrows={wrows} n={n} range={i0}..{i1} r={r} i={i}: {g} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn avx2_block_dots_match_scalar() {
        let blocks = 9;
        let w = pattern_i8(blocks * BLOCK, 11);
        let x = pattern_i8(blocks * BLOCK, 29);
        let mut got = vec![0i32; blocks];
        block_dots(&w, &x, &mut got);
        for b in 0..blocks {
            let mut want = 0i32;
            for i in 0..BLOCK {
                want += i32::from(w[b * BLOCK + i]) * i32::from(x[b * BLOCK + i]);
            }
            assert_eq!(got[b], want, "block {b}");
        }
    }

    // The repacked AVX2 kernels are not reached on an AVX-VNNI host (the VNNI
    // sibling wins the dispatch), so check both against a scalar reference.

    #[cfg(target_arch = "x86_64")]
    fn pattern_bytes(len: usize, seed: u32) -> Vec<u8> {
        (0..len)
            .map(|i| ((i as u32).wrapping_mul(37).wrapping_add(seed) & 0xFF) as u8)
            .collect()
    }

    /// Signed 4-bit code `col` of row `j` in repacked block `b`.
    #[cfg(target_arch = "x86_64")]
    fn repacked_w(wd: &[u8], b: usize, col: usize, j: usize) -> i32 {
        let byte = wd[b * 128 + (col / 8) * 32 + j * 4 + (col % 4)];
        let u = if col % 8 < 4 { byte & 0x0F } else { byte >> 4 };
        i32::from(u) - 8
    }

    /// Activation byte `col` of quad row `m` in block `b`.
    #[cfg(target_arch = "x86_64")]
    fn quad_x(xq: &[i32], b: usize, col: usize, m: usize) -> i32 {
        let v = xq[b * 32 + 4 * (col / 4) + m] as u32;
        (((v >> (8 * (col % 4))) & 0xFF) as u8 as i8) as i32
    }

    #[cfg(target_arch = "x86_64")]
    fn scalar_8x4(wd: &[u8], ws: &[f32], xq: &[i32], xm: &[u32], bpr: usize) -> [f32; 32] {
        let mut out = [0.0f32; 32];
        for b in 0..bpr {
            for m in 0..4 {
                let bias = xm[b * 8 + 4 + m] as i32;
                let xs = f32::from_bits(xm[b * 8 + m]);
                for j in 0..8 {
                    let mut dot = 0i32;
                    for c in 0..32 {
                        dot += (repacked_w(wd, b, c, j) + 8) * quad_x(xq, b, c, m);
                    }
                    out[m * 8 + j] += ((dot - bias) as f32) * (ws[b * 8 + j] * xs);
                }
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    fn scalar_8x2(wd: &[u8], ws: &[f32], xp: &[i32], xm: &[u32], bpr: usize) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for b in 0..bpr {
            for m in 0..2 {
                let bias = xm[b * 8 + 4 + m] as i32;
                let xs = f32::from_bits(xm[b * 8 + m]);
                for j in 0..8 {
                    let mut dot = 0i32;
                    for c in 0..32 {
                        let v = xp[b * 16 + 2 * (c / 4) + m] as u32;
                        let x = (((v >> (8 * (c % 4))) & 0xFF) as u8 as i8) as i32;
                        dot += (repacked_w(wd, b, c, j) + 8) * x;
                    }
                    out[m * 8 + j] += ((dot - bias) as f32) * (ws[b * 8 + j] * xs);
                }
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    fn scalar_8x1(wd: &[u8], ws: &[f32], xr: &[i32], xm: &[u32], bpr: usize) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        for b in 0..bpr {
            let bias = xm[b * 8 + 4] as i32;
            let xs = f32::from_bits(xm[b * 8]);
            for j in 0..8 {
                let mut dot = 0i32;
                for c in 0..32 {
                    let v = xr[b * 8 + c / 4] as u32;
                    let x = (((v >> (8 * (c % 4))) & 0xFF) as u8 as i8) as i32;
                    dot += (repacked_w(wd, b, c, j) + 8) * x;
                }
                out[j] += ((dot - bias) as f32) * (ws[b * 8 + j] * xs);
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn repacked_avx2_and_vnni_match_scalar() {
        let f = cpu::features();
        if !f.avx2 {
            return;
        }
        let bpr = 3;
        let wd = pattern_bytes(bpr * 128, 7);
        let ws: Vec<f32> = (0..bpr * 8)
            .map(|i| ((i as f32) * 0.017 - 0.2).abs() + 0.001)
            .collect();
        let xq_bytes = pattern_bytes(bpr * 32 * 4, 19);
        let mut xq = vec![0i32; bpr * 32];
        for (i, chunk) in xq_bytes.as_chunks::<4>().0.iter().enumerate() {
            xq[i] = i32::from_le_bytes(*chunk);
        }
        let mut xm = vec![0u32; bpr * 8];
        let mut xp = vec![0i32; bpr * 16];
        let mut xr = vec![0i32; bpr * 8];
        for b in 0..bpr {
            for m in 0..4 {
                xm[b * 8 + m] = ((0.01 + 0.02 * ((b * 4 + m) as f32)).to_bits()).to_le();
                xm[b * 8 + 4 + m] = ((b as i32 * 37 + m as i32) * 3 - 11) as u32;
            }
            for k in 0..8 {
                xp[b * 16 + 2 * k] = xq[b * 32 + 4 * k];
                xp[b * 16 + 2 * k + 1] = xq[b * 32 + 4 * k + 1];
                xr[b * 8 + k] = xq[b * 32 + 4 * k];
            }
        }
        let mut pm = vec![0u32; bpr * 8];
        let mut rm = vec![0u32; bpr * 8];
        for b in 0..bpr {
            for m in 0..2 {
                pm[b * 8 + m] = xm[b * 8 + m];
                pm[b * 8 + 4 + m] = xm[b * 8 + 4 + m];
            }
            rm[b * 8] = xm[b * 8];
            rm[b * 8 + 4] = xm[b * 8 + 4];
        }

        let want4 = scalar_8x4(&wd, &ws, &xq, &xm, bpr);
        let mut got4 = [0.0f32; 32];
        // SAFETY: avx2 was detected above; each kernel bounds its own slices.
        unsafe { avx2::repacked_8x4(&wd, &ws, &xq, &xm, &mut got4) };
        for i in 0..32 {
            assert_eq!(got4[i].to_bits(), want4[i].to_bits(), "8x4 lane {i}");
        }
        if f.avxvnni {
            let mut v4 = [0.0f32; 32];
            // SAFETY: avxvnni was detected above.
            unsafe { avx2::repacked_8x4_vnni(&wd, &ws, &xq, &xm, &mut v4) };
            for i in 0..32 {
                assert_eq!(v4[i].to_bits(), want4[i].to_bits(), "8x4 vnni lane {i}");
            }
        }

        let want2 = scalar_8x2(&wd, &ws, &xp, &pm, bpr);
        let mut got2 = [0.0f32; 16];
        // SAFETY: avx2 was detected above.
        unsafe { avx2::repacked_8x2(&wd, &ws, &xp, &pm, &mut got2) };
        for i in 0..16 {
            assert_eq!(got2[i].to_bits(), want2[i].to_bits(), "8x2 lane {i}");
        }
        if f.avxvnni {
            let mut v2 = [0.0f32; 16];
            // SAFETY: avxvnni was detected above.
            unsafe { avx2::repacked_8x2_vnni(&wd, &ws, &xp, &pm, &mut v2) };
            for i in 0..16 {
                assert_eq!(v2[i].to_bits(), want2[i].to_bits(), "8x2 vnni lane {i}");
            }
        }

        let want1 = scalar_8x1(&wd, &ws, &xr, &rm, bpr);
        let mut got1 = [0.0f32; 8];
        // SAFETY: avx2 was detected above.
        unsafe { avx2::repacked_8x1(&wd, &ws, &xr, &rm, &mut got1) };
        for i in 0..8 {
            assert_eq!(got1[i].to_bits(), want1[i].to_bits(), "8x1 lane {i}");
        }
        if f.avxvnni {
            let mut v1 = [0.0f32; 8];
            // SAFETY: avxvnni was detected above.
            unsafe { avx2::repacked_8x1_vnni(&wd, &ws, &xr, &rm, &mut v1) };
            for i in 0..8 {
                assert_eq!(v1[i].to_bits(), want1[i].to_bits(), "8x1 vnni lane {i}");
            }
        }
    }

    /// The table families (nq4, tq) reach the kernels only through the int8
    /// cache, so the cache, `dequantize_row` and `mcf`'s own row decoder must
    /// agree bit for bit, and the batched GEMM over the cache must match an
    /// f32 product of the decoded weights within the activation quantisation
    /// bound. 320 columns leave a ragged nq4-128 group and half a tq
    /// super-block of padding.
    #[test]
    fn table_families_decode_and_multiply_through_the_int8_cache() {
        let (rows, cols) = (37usize, 320usize);
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
            .collect();
        let shape = [rows as u64, cols as u64];
        let mut cases: Vec<(DType, Vec<u8>, Vec<f32>)> = Vec::new();
        for group in [32, 64, 128] {
            let (dtype, raw) = mcf::encode_nq_tensor(&src, rows, cols, group).expect("nq4");
            let layout = mcf::nq_payload_layout_for(&shape, dtype).expect("layout");
            let mut want = vec![0f32; rows * cols];
            for r in 0..rows {
                mcf::decode_nq_row(&raw, &layout, r, cols, &mut want[r * cols..(r + 1) * cols])
                    .expect("decode");
            }
            cases.push((dtype, raw, want));
        }
        for group in [64, 128, 256] {
            let (dtype, raw) = mcf::encode_tq_tensor(&src, rows, cols, group).expect("tq");
            let layout = mcf::tq_payload_layout_for(&shape, dtype).expect("layout");
            let mut want = vec![0f32; rows * cols];
            for r in 0..rows {
                mcf::decode_tq_row(&raw, &layout, r, cols, &mut want[r * cols..(r + 1) * cols])
                    .expect("decode");
            }
            cases.push((dtype, raw, want));
        }
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for (dtype, raw, want) in &cases {
            let w = QuantMat {
                rows,
                cols,
                dtype: *dtype,
                raw,
                cache: None,
                packed4x8: None,
            };
            let mut row = vec![0f32; cols];
            let built = build_quant_cache(&w).expect("build cache");
            let bpr = built.blocks_per_row;
            for r in 0..rows {
                dequantize_row(&mut row, &w, r).expect("dequantize");
                assert_eq!(
                    bits(&row),
                    bits(&want[r * cols..(r + 1) * cols]),
                    "{dtype} row {r}"
                );
                let from_cache: Vec<f32> = (0..cols)
                    .map(|c| f32::from(built.q[r * bpr * 32 + c]) * built.scales[r * bpr + c / 32])
                    .collect();
                assert_eq!(bits(&from_cache), bits(&row), "{dtype} cache row {r}");
            }
            if !cpu::features().avx2 {
                continue;
            }
            let cached = QuantMat {
                cache: Some(QuantCacheRef {
                    q: &built.q,
                    scales: &built.scales,
                    blocks_per_row: bpr,
                }),
                ..w
            };
            assert!(
                can_batch_quant(&cached),
                "{dtype} must batch over its cache"
            );
            let n = 3;
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
                .collect();
            let mut got = vec![0f32; n * rows];
            matmat_quant(&mut got, &cached, &x, n);
            let mut worst = 0f64;
            for t in 0..n {
                for r in 0..rows {
                    let (mut exact, mut mass) = (0f64, 0f64);
                    for c in 0..cols {
                        let p = f64::from(want[r * cols + c]) * f64::from(x[t * cols + c]);
                        exact += p;
                        mass += p.abs();
                    }
                    let err = (f64::from(got[t * rows + r]) - exact).abs() / mass.max(1e-30);
                    worst = worst.max(err);
                }
            }
            // q8 activations carry at most half a step in 127 per block.
            assert!(
                worst < 4e-3,
                "{dtype}: GEMM error {worst:e} of the product mass"
            );
        }

        // Discrimination: the nq4 payload read as uniform gq4 codes, the
        // mistake a family mix-up would make, is far from the true decode.
        let (_, raw, want) = &cases[0];
        let gq4 = mcf::gq_dtype(4, 32).expect("gq4");
        let mut misread = vec![0f32; cols];
        dequantize_row(
            &mut misread,
            &QuantMat {
                rows,
                cols,
                dtype: gq4,
                raw,
                cache: None,
                packed4x8: None,
            },
            0,
        )
        .expect("misread");
        let off: f32 = misread
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / want[..cols].iter().map(|v| v.abs()).sum::<f32>();
        assert!(off > 0.5, "misreading nq4 as gq4 only moves the row {off}");
    }

    #[test]
    fn matmat_quant_rows_serial_matches_nq4_matvec_and_whole_slice() {
        if !cpu::features().avx2 {
            return;
        }
        let experts = 3usize;
        let rows = 16usize;
        for group in [32u32, 64, 128] {
            for cols in [64usize, 288] {
                let values: Vec<f32> = (0..experts * rows * cols)
                    .map(|i| (((i * 29 + 7) % 101) as f32 / 50.0 - 1.0) * 0.4)
                    .collect();
                let (dtype, stack_raw) =
                    mcf::encode_nq_tensor(&values, experts * rows, cols, group)
                        .expect("encode nq4 stack");
                let stack = QuantMat {
                    rows: experts * rows,
                    cols,
                    dtype,
                    raw: &stack_raw,
                    cache: None,
                    packed4x8: None,
                };
                assert!(can_batch_quant(&stack));

                let expert = 1usize;
                let slice_vals = &values[expert * rows * cols..(expert + 1) * rows * cols];
                let (_, slice_raw) =
                    mcf::encode_nq_tensor(slice_vals, rows, cols, group).expect("encode nq4 slice");
                let slice_w = QuantMat {
                    rows,
                    cols,
                    dtype,
                    raw: &slice_raw,
                    cache: None,
                    packed4x8: None,
                };
                let nq4 = raw_nq4(&slice_w).expect("raw_nq4");

                for n in [1usize, 2, 3, 4, 5, 7, 12] {
                    let x: Vec<f32> = (0..n * cols)
                        .map(|i| ((i * 17 + 3) % 73) as f32 / 36.0 - 1.0)
                        .collect();
                    let mut got = vec![0.0f32; n * rows];
                    matmat_quant_rows_serial(&mut got, &stack, expert * rows, rows, &x, n);

                    let mut exact_slice = vec![0.0f32; n * rows];
                    matmat_quant_serial(&mut exact_slice, &slice_w, &x, n);
                    let ref_mag = exact_slice
                        .iter()
                        .fold(0.0f32, |m, v| m.max(v.abs()))
                        .max(1e-30);
                    let slice_rel = got
                        .iter()
                        .zip(&exact_slice)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max)
                        / ref_mag;
                    assert!(
                        slice_rel < 5e-3,
                        "group={group} cols={cols} n={n}: rel {slice_rel:.3e} vs exact slice"
                    );

                    let blocks = cols / 32;
                    let mut q16 = vec![0i16; cols];
                    let mut scales = vec![0.0f32; blocks];
                    let mut row_out = vec![0.0f32; rows];
                    for t in 0..n {
                        quantize_activation_blocks(
                            &x[t * cols..(t + 1) * cols],
                            blocks,
                            &mut scales,
                            QuantOutputs {
                                q16: Some(&mut q16),
                                ..Default::default()
                            },
                        );
                        let qv = crate::quant::QuantVec {
                            q16: &q16,
                            scales: &scales,
                        };
                        crate::quant::matvec_nq4(&mut row_out, &nq4, blocks, &qv, cols);
                        let scale = row_out
                            .iter()
                            .fold(0.0f32, |m, v| m.max(v.abs()))
                            .max(1e-30);
                        let diff = got[t * rows..(t + 1) * rows]
                            .iter()
                            .zip(&row_out)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            diff / scale < 5e-3,
                            "group={group} cols={cols} n={n} t={t}: rel diff {:.3e} against matvec_nq4",
                            diff / scale
                        );
                        if n >= 2 {
                            let wrong_t = (t + 1) % n;
                            let wrong = got[wrong_t * rows..(wrong_t + 1) * rows]
                                .iter()
                                .zip(&row_out)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                wrong / scale > 10.0 * (diff / scale).max(1e-6),
                                "group={group} cols={cols} n={n} t={t}: cannot discriminate token rows"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matmat_nq4_prequant_matches_serial_exactly() {
        let f = cpu::features();
        if !f.avx2 || !f.avxvnni {
            return;
        }
        let rows = 19;
        let row0 = 5;
        let row_count = 13;
        for group in [32u32, 64, 128] {
            for cols in [256usize, 512] {
                let values: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i * 29 + 7) % 101) as f32 / 50.0 - 1.0) * 0.4)
                    .collect();
                let (dtype, raw) = mcf::encode_nq_tensor(&values, rows, cols, group).expect("nq4");
                let w = QuantMat {
                    rows,
                    cols,
                    dtype,
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                };
                for n in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 15] {
                    let x: Vec<f32> = (0..n * cols)
                        .map(|i| ((i as f32) * 0.137 - 1.2).sin() * 2.5)
                        .collect();
                    let mut want = vec![0.0f32; n * row_count];
                    matmat_quant_rows_serial(&mut want, &w, row0, row_count, &x, n);

                    let mut act = Nq4ActBatch::default();
                    act.quantize_rows(&x, n, cols, n >= 4);
                    let mut got = vec![0.0f32; n * row_count];
                    assert!(matmat_nq4_prequant(&mut got, &w, row0, row_count, &act));

                    for i in 0..got.len() {
                        assert_eq!(
                            got[i].to_bits(),
                            want[i].to_bits(),
                            "bit mismatch at group={group} cols={cols} n={n} idx={i}: got={} want={}",
                            got[i],
                            want[i]
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn matmat_nq4_prequant_avx2_matches_vnni_and_cached() {
        let f = cpu::features();
        if !(f.avx2 && f.fma) {
            return;
        }
        let rows = 19;
        let row0 = 5;
        let row_count = 13;
        for group in [32u32, 64, 128] {
            let cols = 256usize;
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 29 + 7) % 101) as f32 / 50.0 - 1.0) * 0.4)
                .collect();
            let (dtype, raw) = mcf::encode_nq_tensor(&values, rows, cols, group).expect("nq4");
            let w = QuantMat {
                rows,
                cols,
                dtype,
                raw: &raw,
                cache: None,
                packed4x8: None,
            };
            let built = build_quant_cache(&w).expect("cache");
            let cached_w = QuantMat {
                cache: Some(QuantCacheRef {
                    q: &built.q,
                    scales: &built.scales,
                    blocks_per_row: built.blocks_per_row,
                }),
                ..w
            };
            let nq4 = raw_nq4(&w).expect("raw nq4");
            for n in [1usize, 2, 3, 5, 7, 8, 9, 14] {
                let x: Vec<f32> = (0..n * cols)
                    .map(|i| ((i as f32) * 0.137 - 1.2).sin() * 2.5)
                    .collect();
                let mut act = Nq4ActBatch::default();
                act.quantize_rows(&x, n, cols, false);
                let mut got_avx2 = vec![0.0f32; n * row_count];
                unsafe {
                    avx2::matmat_nq4_prequant_avx2(
                        got_avx2.as_mut_ptr(),
                        row_count,
                        &nq4,
                        row0,
                        row0 + row_count,
                        act.blocks,
                        &act.q8_pair[..n * cols],
                        &act.scales[..n * act.blocks],
                        n,
                    );
                }
                let mut want_cached = vec![0.0f32; n * row_count];
                matmat_quant_rows_serial(&mut want_cached, &cached_w, row0, row_count, &x, n);
                for i in 0..got_avx2.len() {
                    assert_eq!(
                        got_avx2[i].to_bits(),
                        want_cached[i].to_bits(),
                        "avx2 vs cached bit mismatch group={group} n={n} idx={i}: {} vs {}",
                        got_avx2[i],
                        want_cached[i]
                    );
                }
                if f.avxvnni {
                    let mut got_vnni = vec![0.0f32; n * row_count];
                    unsafe {
                        avx2::matmat_nq4_prequant_vnni(
                            got_vnni.as_mut_ptr(),
                            row_count,
                            &nq4,
                            row0,
                            row0 + row_count,
                            act.blocks,
                            &act.q8_pair[..n * cols],
                            &act.scales[..n * act.blocks],
                            &act.bias_128[..n * act.blocks],
                            n,
                        );
                    }
                    assert_eq!(
                        got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        got_vnni.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "avx2 vs vnni bit mismatch group={group} n={n}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn k4_repacked_zmm_pairs_match_one_token_at_a_time_bit_for_bit() {
        let f = cpu::features();
        if !(f.zmm_vnni() && f.avxvnni) {
            return;
        }
        let cols = 9 * BLOCK;
        for rows in [8usize, 16, 17, 24, 31, 40, 45] {
            let size = mcf::quant_payload_size(&[rows as u64, cols as u64], DType::K4)
                .expect("size") as usize;
            let layout = quant_layout(rows, cols, DType::K4, size).expect("layout");
            let mut raw = vec![0u8; size];
            for sb in 0..layout.scale_count {
                let off = layout.scale_off + sb * 2;
                raw[off..off + 2].copy_from_slice(&(0x3800u16 + (sb as u16 % 0x400)).to_le_bytes());
            }
            for b in 0..layout.sub_scale_count {
                raw[layout.sub_scale_off + b] = 1 + (b * 29 % 63) as u8;
            }
            for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
                *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
            }
            let mut w = QuantMat {
                rows,
                cols,
                dtype: DType::K4,
                raw: &raw,
                cache: None,
                packed4x8: None,
            };
            let built = build_packed4x8(&w).expect("repack");
            w.packed4x8 = Some(Packed4x8Ref {
                data: &built.data,
                groups: built.groups,
                blocks_per_row: built.blocks_per_row,
            });
            for n in [4usize, 5, 6, 7, 8, 9, 11, 32] {
                let x: Vec<f32> = (0..n * cols)
                    .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
                    .collect();
                let mut want = vec![0.0f32; n * rows];
                for t in 0..n {
                    matmat_quant_serial(
                        &mut want[t * rows..(t + 1) * rows],
                        &w,
                        &x[t * cols..(t + 1) * cols],
                        1,
                    );
                }
                let mut got = vec![f32::NAN; n * rows];
                matmat_quant_serial(&mut got, &w, &x, n);
                for (i, (g, v)) in got.iter().zip(&want).enumerate() {
                    if i % rows < rows / 8 * 8 {
                        assert_eq!(g.to_bits(), v.to_bits(), "rows={rows} n={n} index {i}");
                    } else {
                        assert!(
                            (g - v).abs() <= 1e-4 * v.abs().max(1.0),
                            "tail rows={rows} n={n} index {i}: {g} vs {v}"
                        );
                    }
                }
                assert!(got.iter().any(|v| *v != 0.0));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn repacked_16x4_zmm_matches_two_8x4_vnni_bit_for_bit() {
        let f = cpu::features();
        if !(f.zmm_vnni() && f.avxvnni) {
            return;
        }
        for bpr in [1usize, 2, 3, 5, 8, 9, 17] {
            let w0 = pattern_bytes(bpr * 128, 11);
            let w1 = pattern_bytes(bpr * 128, 29);
            let s0: Vec<f32> = (0..bpr * 8).map(|i| 0.01 + i as f32 * 0.003).collect();
            let s1: Vec<f32> = (0..bpr * 8).map(|i| 0.5 - i as f32 * 0.002).collect();
            let quad_bytes = pattern_bytes(bpr * 32 * 4, 47);
            let x_quad: Vec<i32> = quad_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect();
            let x_meta: Vec<u32> = (0..bpr * 8)
                .map(|k| {
                    if k % 8 < 4 {
                        (0.001 * (k + 1) as f32).to_bits()
                    } else {
                        ((k * 37) % 4001) as u32
                    }
                })
                .collect();
            let (mut o0, mut o1) = ([0.0f32; 32], [0.0f32; 32]);
            let mut oz = [f32::NAN; 64];
            unsafe {
                avx2::repacked_8x4_vnni(&w0, &s0, &x_quad, &x_meta, &mut o0);
                avx2::repacked_8x4_vnni(&w1, &s1, &x_quad, &x_meta, &mut o1);
                avx512::repacked_16x4(&w0, &w1, &s0, &s1, &x_quad, &x_meta, &mut oz);
            }
            for m in 0..4 {
                for j in 0..8 {
                    assert_eq!(
                        oz[m * 16 + j].to_bits(),
                        o0[m * 8 + j].to_bits(),
                        "g0 bpr={bpr} m={m} j={j}"
                    );
                    assert_eq!(
                        oz[m * 16 + 8 + j].to_bits(),
                        o1[m * 8 + j].to_bits(),
                        "g1 bpr={bpr} m={m} j={j}"
                    );
                }
            }
            assert!(oz.iter().any(|v| *v != 0.0));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn matmat_nq4_prequant_zmm_matches_vnni_and_cached_bit_for_bit() {
        let f = cpu::features();
        if !(f.zmm_vnni() && f.avxvnni) {
            return;
        }
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for (rows, row0, row_count) in [
            (1usize, 0usize, 1usize),
            (19, 5, 13),
            (17, 0, 17),
            (33, 1, 32),
            (40, 0, 40),
        ] {
            for blocks in [1usize, 2, 3, 4, 5, 8, 9, 13, 17] {
                let cols = blocks * BLOCK;
                for group in [32u32, 64, 128] {
                    if !blocks.is_multiple_of(group as usize / BLOCK) {
                        continue;
                    }
                    let values: Vec<f32> = (0..rows * cols)
                        .map(|i| (((i * 29 + 7) % 101) as f32 / 50.0 - 1.0) * 0.4)
                        .collect();
                    let (dtype, raw) =
                        mcf::encode_nq_tensor(&values, rows, cols, group).expect("nq4");
                    let w = QuantMat {
                        rows,
                        cols,
                        dtype,
                        raw: &raw,
                        cache: None,
                        packed4x8: None,
                    };
                    let built = build_quant_cache(&w).expect("cache");
                    let cached_w = QuantMat {
                        cache: Some(QuantCacheRef {
                            q: &built.q,
                            scales: &built.scales,
                            blocks_per_row: built.blocks_per_row,
                        }),
                        ..w
                    };
                    let nq4 = raw_nq4(&w).expect("raw nq4");
                    for n in [4usize, 5, 7, 8, 9, 31, 32, 33, 70] {
                        let x: Vec<f32> = (0..n * cols)
                            .map(|i| ((i as f32) * 0.137 - 1.2).sin() * 2.5)
                            .collect();
                        let mut act = Nq4ActBatch::default();
                        act.quantize_rows(&x, n, cols, false);
                        let args = (
                            &nq4,
                            row0,
                            row0 + row_count,
                            act.blocks,
                            &act.q8_pair[..n * cols],
                            &act.scales[..n * act.blocks],
                            &act.bias_128[..n * act.blocks],
                            n,
                        );
                        let mut vnni = vec![0.0f32; n * row_count];
                        let mut zmm = vec![f32::NAN; n * row_count];
                        unsafe {
                            avx2::matmat_nq4_prequant_vnni(
                                vnni.as_mut_ptr(),
                                row_count,
                                args.0,
                                args.1,
                                args.2,
                                args.3,
                                args.4,
                                args.5,
                                args.6,
                                args.7,
                            );
                            avx512::matmat_nq4_prequant(
                                zmm.as_mut_ptr(),
                                row_count,
                                args.0,
                                args.1,
                                args.2,
                                args.3,
                                args.4,
                                args.5,
                                args.6,
                                args.7,
                            );
                        }
                        let ctx = format!(
                            "rows={rows} row0={row0} count={row_count} blocks={blocks} group={group} n={n}"
                        );
                        assert_eq!(bits(&zmm), bits(&vnni), "zmm vs vnni {ctx}");
                        let mut want = vec![0.0f32; n * row_count];
                        matmat_quant_rows_serial(&mut want, &cached_w, row0, row_count, &x, n);
                        assert_eq!(bits(&zmm), bits(&want), "zmm vs cached {ctx}");
                        assert!(zmm.iter().any(|v| *v != 0.0), "all-zero output {ctx}");
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn matmat_aq4_prequant_zmm_matches_vnni_and_avx2_bit_for_bit() {
        let f = cpu::features();
        if !(f.zmm_vnni() && f.avxvnni) {
            return;
        }
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
            let dtype = mcf::aq_dtype(form);
            for (rows, row0, row_count) in [
                (1usize, 0usize, 1usize),
                (19, 5, 13),
                (33, 1, 32),
                (40, 0, 40),
            ] {
                for blocks in [1usize, 2, 3, 4, 5, 8, 9, 13, 17, 33] {
                    let cols = blocks * BLOCK;
                    let values: Vec<f32> = (0..rows * cols)
                        .map(|i| (((i * 31 + 11) % 103) as f32 / 51.0 - 1.0) * 0.8)
                        .collect();
                    let raw = mcf::encode_aq_tensor(&values, rows, cols, dtype).expect("aq4");
                    let w = QuantMat {
                        rows,
                        cols,
                        dtype,
                        raw: &raw,
                        cache: None,
                        packed4x8: None,
                    };
                    let aq4 = raw_aq4(&w).expect("raw aq4");
                    if !matches!(aq4.group / BLOCK, 1 | 2 | 4 | 8) {
                        continue;
                    }
                    for n in [4usize, 5, 7, 8, 9, 31, 32, 33, 70] {
                        let x: Vec<f32> = (0..n * cols)
                            .map(|i| ((i as f32) * 0.173 - 0.7).cos() * 2.0)
                            .collect();
                        let mut act = Nq4ActBatch::default();
                        act.quantize_rows(&x, n, cols, false);
                        let q8 = &act.q8_pair[..n * cols];
                        let sc = &act.scales[..n * act.blocks];
                        let bi = &act.bias_128[..n * act.blocks];
                        let (mut vnni, mut avx2_out, mut zmm) = (
                            vec![0.0f32; n * row_count],
                            vec![0.0f32; n * row_count],
                            vec![f32::NAN; n * row_count],
                        );
                        unsafe {
                            avx2::matmat_aq4_prequant_vnni(
                                vnni.as_mut_ptr(),
                                row_count,
                                &aq4,
                                row0,
                                row0 + row_count,
                                act.blocks,
                                q8,
                                sc,
                                bi,
                                n,
                            );
                            avx2::matmat_aq4_prequant_avx2(
                                avx2_out.as_mut_ptr(),
                                row_count,
                                &aq4,
                                row0,
                                row0 + row_count,
                                act.blocks,
                                q8,
                                sc,
                                bi,
                                n,
                            );
                            avx512::matmat_aq4_prequant(
                                zmm.as_mut_ptr(),
                                row_count,
                                &aq4,
                                row0,
                                row0 + row_count,
                                act.blocks,
                                q8,
                                sc,
                                bi,
                                n,
                            );
                        }
                        let ctx = format!(
                            "{form:?} rows={rows} row0={row0} count={row_count} blocks={blocks} n={n}"
                        );
                        assert_eq!(bits(&zmm), bits(&vnni), "zmm vs vnni {ctx}");
                        assert_eq!(bits(&zmm), bits(&avx2_out), "zmm vs avx2 {ctx}");
                        assert!(zmm.iter().any(|v| *v != 0.0), "all-zero output {ctx}");
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn matmat_aq4_prequant_matches_matvec_and_wide_rows() {
        let f = cpu::features();
        if !(f.avx2 && f.fma && f.f16c) {
            return;
        }
        for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
            let dtype = mcf::aq_dtype(form);
            // Cover both a partial final group (320 on aq4-256) and a width
            // above MAX_BLOCKS_PER_ROW (9216 = 288 blocks).
            for (rows, cols, row0, row_count, ns) in [
                (
                    19usize,
                    320usize,
                    5usize,
                    13usize,
                    &[1usize, 2, 3, 5, 7, 8, 9][..],
                ),
                (11usize, 9216usize, 0usize, 11usize, &[1usize, 4][..]),
            ] {
                let values: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i * 31 + 11) % 103) as f32 / 51.0 - 1.0) * 0.8)
                    .collect();
                let raw = mcf::encode_aq_tensor(&values, rows, cols, dtype).expect("aq4");
                let w = QuantMat {
                    rows,
                    cols,
                    dtype,
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                };
                assert!(can_aq4_prequant(&w));
                assert!(can_batch_quant(&w));
                let aq4 = raw_aq4(&w).expect("raw aq4");
                for &n in ns {
                    let x: Vec<f32> = (0..n * cols)
                        .map(|i| ((i as f32) * 0.173 - 0.7).cos() * 2.0)
                        .collect();
                    let mut act = Nq4ActBatch::default();
                    act.quantize_rows(&x, n, cols, false);

                    let mut got_avx2 = vec![0.0f32; n * row_count];
                    unsafe {
                        avx2::matmat_aq4_prequant_avx2(
                            got_avx2.as_mut_ptr(),
                            row_count,
                            &aq4,
                            row0,
                            row0 + row_count,
                            act.blocks,
                            &act.q8_pair[..n * cols],
                            &act.scales[..n * act.blocks],
                            &act.bias_128[..n * act.blocks],
                            n,
                        );
                    }
                    if f.avxvnni {
                        let mut got_vnni = vec![0.0f32; n * row_count];
                        unsafe {
                            avx2::matmat_aq4_prequant_vnni(
                                got_vnni.as_mut_ptr(),
                                row_count,
                                &aq4,
                                row0,
                                row0 + row_count,
                                act.blocks,
                                &act.q8_pair[..n * cols],
                                &act.scales[..n * act.blocks],
                                &act.bias_128[..n * act.blocks],
                                n,
                            );
                        }
                        assert_eq!(
                            got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            got_vnni.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "aq4 prequant avx2 vs vnni mismatch {form:?} cols={cols} n={n}"
                        );
                    }

                    // Full-matrix parallel `matmat_quant` and serial slice match reference decode.
                    if row0 == 0 && row_count == rows {
                        let mut got_par = vec![0.0f32; n * rows];
                        matmat_quant(&mut got_par, &w, &x, n);
                        assert_eq!(
                            got_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "aq4 matmat_quant par vs avx2 mismatch {form:?} cols={cols} n={n}"
                        );
                    }
                    let mut got_serial = vec![0.0f32; n * row_count];
                    matmat_quant_rows_serial(&mut got_serial, &w, row0, row_count, &x, n);
                    assert_eq!(
                        got_serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        got_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "aq4 serial slice vs avx2 mismatch {form:?} cols={cols} n={n}"
                    );

                    // Compare against per-row `matvec_aq4` with the same quantized activations.
                    let mut q16 = vec![0i16; cols];
                    let mut xsc = vec![0.0f32; act.blocks];
                    let mut mv = vec![0.0f32; row_count];
                    let sub_aq4 = aq4.slice_rows(row0, act.blocks);
                    for r in 0..n {
                        quantize_activation_blocks(
                            &x[r * cols..(r + 1) * cols],
                            act.blocks,
                            &mut xsc,
                            QuantOutputs {
                                q16: Some(&mut q16),
                                ..Default::default()
                            },
                        );
                        let qv = crate::quant::QuantVec {
                            q16: &q16,
                            scales: &xsc,
                        };
                        crate::quant::matvec_aq4(&mut mv, &sub_aq4, act.blocks, &qv, cols);
                        for j in 0..row_count {
                            let g = got_avx2[r * row_count + j];
                            let wv = mv[j];
                            assert!(
                                (g - wv).abs() <= 1e-4 * wv.abs().max(1.0),
                                "aq4 prequant vs matvec {form:?} cols={cols} n={n} r={r} j={j}: {g} vs {wv}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod block_major_tests {
    use super::*;

    /// The repack is a stride change: every nibble byte, sub-scale and
    /// super-scale in the block-major buffers must be the value the payload
    /// holds for that (block, row), read back out of the row-major source.
    #[test]
    fn block_major_repack_moves_every_value_without_touching_it() {
        let (rows, cols) = (24usize, 5 * BLOCK);
        let size = mcf::quant_payload_size(&[rows as u64, cols as u64], DType::K4).expect("k4 size")
            as usize;
        let layout = quant_layout(rows, cols, DType::K4, size).expect("k4 layout");
        let mut raw = vec![0u8; size];
        for sb in 0..layout.scale_count {
            let off = layout.scale_off + sb * 2;
            raw[off..off + 2].copy_from_slice(&(0x3800u16 + (sb as u16 % 0x400)).to_le_bytes());
        }
        for b in 0..layout.sub_scale_count {
            raw[layout.sub_scale_off + b] = 1 + (b * 29 % 63) as u8;
        }
        for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
            *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
        }
        let w = QuantMat {
            rows,
            cols,
            dtype: DType::K4,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };

        let m = build_packed4_block_major(&w).expect("repack");
        let blocks = layout.blocks_per_row;
        let sbpr = blocks.div_ceil(8);
        assert_eq!(m.rows, rows);
        assert_eq!(m.blocks_per_row, blocks);

        let row_len = blocks * 16;
        for b in 0..blocks {
            let sb = b / 8;
            for r in 0..rows {
                let src = &raw[layout.data_off + r * row_len + b * 16..][..16];
                let dst = &m.data[(b * rows + r) * 16..][..16];
                assert_eq!(src, dst, "nibbles block {b} row {r}");
                let sub = raw[layout.sub_scale_off + r * blocks + b] & 0x3F;
                assert_eq!(
                    m.subs[b * rows + r],
                    f32::from(sub),
                    "sub block {b} row {r}"
                );
                let off = layout.scale_off + (r * sbpr + sb) * 2;
                let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
                let want = fp16_to_f32(bits) * (1.0 / 32.0);
                assert_eq!(
                    m.supers[sb * rows + r].to_bits(),
                    want.to_bits(),
                    "super {sb} row {r}"
                );
            }
        }

        // Only a k-family payload has the two scales this layout carries.
        let not_k4 = QuantMat {
            dtype: DType::Q8,
            ..w
        };
        assert!(build_packed4_block_major(&not_k4).is_err());
    }

    #[test]
    fn matmat_quant_tc_matches_spatial_reference_with_discrimination() {
        if !cpu::features().avx2 {
            return;
        }
        let (rows, cols, n) = (19usize, 192usize, 5usize);
        let mut rng = 0x51a7_33c9_1234_5678u64;
        let mut next = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 32) as f32 / (u32::MAX as f32) - 0.5) * 2.0
        };
        let w_src: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
        let x: Vec<f32> = (0..n * cols).map(|_| next()).collect();
        let x_wrong: Vec<f32> = (0..n * cols).map(|_| next()).collect();

        for (bits, group) in [(2u32, 64u32), (2, 128), (3, 64), (3, 128)] {
            let (dtype, raw) = mcf::encode_tc_tensor(&w_src, rows, cols, bits, group).unwrap();
            let w = QuantMat {
                rows,
                cols,
                dtype,
                raw: &raw,
                cache: None,
                packed4x8: None,
            };
            assert!(can_batch_quant(&w), "{dtype} should be batchable on AVX2");
            let mut got = vec![0.0f32; n * rows];
            matmat_quant(&mut got, &w, &x, n);

            let mut decoded = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dequantize_row(&mut decoded[r * cols..(r + 1) * cols], &w, r).unwrap();
            }
            let mut want = vec![0.0f32; n * rows];
            let mut wrong_ref = vec![0.0f32; n * rows];
            for t in 0..n {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    let mut wacc = 0.0f32;
                    for c in 0..cols {
                        acc += decoded[r * cols + c] * x[t * cols + c];
                        wacc += decoded[r * cols + c] * x_wrong[t * cols + c];
                    }
                    want[t * rows + r] = acc;
                    wrong_ref[t * rows + r] = wacc;
                }
            }
            let norm: f64 = want
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                .sqrt();
            let err: f64 = got
                .iter()
                .zip(&want)
                .map(|(a, b)| {
                    let d = f64::from(*a) - f64::from(*b);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let wrong_err: f64 = got
                .iter()
                .zip(&wrong_ref)
                .map(|(a, b)| {
                    let d = f64::from(*a) - f64::from(*b);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let rel = err / norm;
            let wrong_rel = wrong_err / norm;
            eprintln!("matmat_quant {dtype}: rel={rel:.5e} wrong_x_rel={wrong_rel:.5e}");
            assert!(rel < 0.02, "{dtype} matmat_quant rel={rel}");
            assert!(
                wrong_rel > 0.5,
                "{dtype} discrimination wrong_rel={wrong_rel}"
            );
        }
    }

    #[test]
    fn dequantize_row_matches_mcf_for_both_aq4_forms() {
        for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
            let dtype = mcf::aq_dtype(form);
            let rows = 3;
            let cols = 256;
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 19 + 7) % 97) as f32 / 48.0 - 1.0) * 0.8)
                .collect();
            let payload = mcf::encode_aq_tensor(&values, rows, cols, dtype).expect("encode aq");
            let aq_layout = mcf::aq_payload_layout_for(&[rows as u64, cols as u64], dtype).unwrap();
            let w = QuantMat {
                rows,
                cols,
                dtype,
                raw: &payload,
                cache: None,
                packed4x8: None,
            };
            let mut got = vec![0.0f32; cols];
            let mut want = vec![0.0f32; cols];
            for r in 0..rows {
                dequantize_row(&mut got, &w, r).expect("dequantize");
                mcf::decode_aq_row(&payload, &aq_layout, r, &mut want).expect("mcf decode");
                assert_eq!(got, want, "{dtype} row {r}");
            }
        }
    }

    #[test]
    fn wide_projection_above_1024_blocks_batches_and_chunks_scratch() {
        if !cpu::features().avx2 {
            return;
        }
        // 1056 blocks = 33,792 columns (above the old 1024-block hard cap).
        let rows = 4usize;
        let cols = 1056 * BLOCK;
        let n = 3usize;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let (dtype, raw) = mcf::encode_tq_tensor(&src, rows, cols, 64).expect("encode tq64");
        let w = QuantMat {
            raw: &raw,
            dtype,
            rows,
            cols,
            cache: None,
            packed4x8: None,
        };
        assert!(can_batch_quant(&w), "wide tq64 must stay batch-eligible");
        assert!(activation_table_chunk_rows(cols / BLOCK) >= 1);
        let x: Vec<f32> = (0..n * cols)
            .map(|i| (((i * 19) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let mut got = vec![0.0f32; n * rows];
        matmat_quant(&mut got, &w, &x, n);
        let mut deq = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row(&mut deq, &w, r).expect("dequantize");
            for t in 0..n {
                let want: f32 = deq
                    .iter()
                    .zip(&x[t * cols..(t + 1) * cols])
                    .map(|(a, b)| a * b)
                    .sum();
                let actual = got[t * rows + r];
                assert!(
                    (actual - want).abs() <= 5e-2 * want.abs().max(1.0),
                    "wide batched tq64 row {r} tok {t}: got {actual}, want {want}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn matmat_prequant_parallel_strided_and_pair_match_serial_bit_for_bit() {
        let f = cpu::features();
        if !(f.avx2 && f.fma && f.f16c) {
            return;
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let cases = [
            // `n = 9`: exercises 4x2p (8) + 1row (1) and ZMM when present.
            (131usize, 256usize, 9usize),
            // `n = 1`: exercises the 8x1 + 4xm + 1xm parallel strided path.
            (521usize, 256usize, 1usize),
        ];
        for (rows, cols, n) in cases {
            assert!(
                n * rows * cols >= (1 << 17),
                "test shape must cross parallel work threshold"
            );
            let vals_a: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 31 + 11) % 103) as f32 / 51.0 - 1.0) * 0.8)
                .collect();
            let vals_b: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 23 + 17) % 97) as f32 / 48.0 - 1.0) * 0.7)
                .collect();
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i as f32) * 0.173 - 0.7).cos() * 2.0)
                .collect();

            // `aq4-256` (both Offset and Min forms)
            for form in [mcf::AqForm::Offset, mcf::AqForm::Min] {
                let dtype = mcf::aq_dtype(form);
                let raw_a = mcf::encode_aq_tensor(&vals_a, rows, cols, dtype).expect("aq4 a");
                let raw_b = mcf::encode_aq_tensor(&vals_b, rows, cols, dtype).expect("aq4 b");
                let wa = QuantMat {
                    rows,
                    cols,
                    dtype,
                    raw: &raw_a,
                    cache: None,
                    packed4x8: None,
                };
                let wb = QuantMat {
                    rows,
                    cols,
                    dtype,
                    raw: &raw_b,
                    cache: None,
                    packed4x8: None,
                };
                let mut serial_a = vec![0.0f32; n * rows];
                let mut serial_b = vec![0.0f32; n * rows];
                matmat_quant_serial(&mut serial_a, &wa, &x, n);
                matmat_quant_serial(&mut serial_b, &wb, &x, n);

                let mut par_a = vec![f32::NAN; n * rows];
                matmat_quant(&mut par_a, &wa, &x, n);
                assert_eq!(
                    bits(&par_a),
                    bits(&serial_a),
                    "aq4 parallel strided vs serial {form:?} rows={rows} n={n}"
                );

                let mut pair_a = vec![f32::NAN; n * rows];
                let mut pair_b = vec![f32::NAN; n * rows];
                assert!(matmat_quant_pair(&mut pair_a, &wa, &mut pair_b, &wb, &x, n));
                assert_eq!(
                    bits(&pair_a),
                    bits(&serial_a),
                    "aq4 pair_a vs serial {form:?} rows={rows} n={n}"
                );
                assert_eq!(
                    bits(&pair_b),
                    bits(&serial_b),
                    "aq4 pair_b vs serial {form:?} rows={rows} n={n}"
                );

                // Direct strided call into a sub-range with sentinel guard columns.
                let mut act = Nq4ActBatch::default();
                act.quantize_rows(&x, n, cols, false);
                let sub_r0 = 7usize;
                let sub_count = 37usize;
                let sentinel = f32::from_bits(0x7fc0_1234);
                let mut strided = vec![sentinel; n * rows];
                assert!(matmat_aq4_prequant_strided(
                    &mut strided[sub_r0..],
                    rows,
                    &wa,
                    sub_r0,
                    sub_count,
                    &act,
                ));
                for r in 0..n {
                    for c in 0..rows {
                        let got_bits = strided[r * rows + c].to_bits();
                        let want_bits = if c >= sub_r0 && c < sub_r0 + sub_count {
                            serial_a[r * rows + c].to_bits()
                        } else {
                            sentinel.to_bits()
                        };
                        assert_eq!(
                            got_bits, want_bits,
                            "aq4 strided mismatch {form:?} r={r} c={c} rows={rows} n={n}"
                        );
                    }
                }
            }

            // `nq4-32`
            let (nq_dtype, raw_a) =
                mcf::encode_nq_tensor(&vals_a, rows, cols, 32).expect("nq4-32 a");
            let (_, raw_b) = mcf::encode_nq_tensor(&vals_b, rows, cols, 32).expect("nq4-32 b");
            let wa = QuantMat {
                rows,
                cols,
                dtype: nq_dtype,
                raw: &raw_a,
                cache: None,
                packed4x8: None,
            };
            let wb = QuantMat {
                rows,
                cols,
                dtype: nq_dtype,
                raw: &raw_b,
                cache: None,
                packed4x8: None,
            };
            let mut serial_a = vec![0.0f32; n * rows];
            let mut serial_b = vec![0.0f32; n * rows];
            matmat_quant_serial(&mut serial_a, &wa, &x, n);
            matmat_quant_serial(&mut serial_b, &wb, &x, n);

            let mut par_a = vec![f32::NAN; n * rows];
            matmat_quant(&mut par_a, &wa, &x, n);
            assert_eq!(
                bits(&par_a),
                bits(&serial_a),
                "nq4-32 parallel strided vs serial rows={rows} n={n}"
            );

            let mut pair_a = vec![f32::NAN; n * rows];
            let mut pair_b = vec![f32::NAN; n * rows];
            assert!(matmat_quant_pair(&mut pair_a, &wa, &mut pair_b, &wb, &x, n));
            assert_eq!(
                bits(&pair_a),
                bits(&serial_a),
                "nq4-32 pair_a vs serial rows={rows} n={n}"
            );
            assert_eq!(
                bits(&pair_b),
                bits(&serial_b),
                "nq4-32 pair_b vs serial rows={rows} n={n}"
            );

            let mut act = Nq4ActBatch::default();
            act.quantize_rows(&x, n, cols, false);
            let sub_r0 = 7usize;
            let sub_count = 37usize;
            let sentinel = f32::from_bits(0x7fc0_1234);
            let mut strided = vec![sentinel; n * rows];
            assert!(matmat_nq4_prequant_strided(
                &mut strided[sub_r0..],
                rows,
                &wa,
                sub_r0,
                sub_count,
                &act,
            ));
            for r in 0..n {
                for c in 0..rows {
                    let got_bits = strided[r * rows + c].to_bits();
                    let want_bits = if c >= sub_r0 && c < sub_r0 + sub_count {
                        serial_a[r * rows + c].to_bits()
                    } else {
                        sentinel.to_bits()
                    };
                    assert_eq!(
                        got_bits, want_bits,
                        "nq4-32 strided mismatch r={r} c={c} rows={rows} n={n}"
                    );
                }
            }
        }
    }
}
