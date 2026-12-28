//! Three-tier CUDA SpeCache runtime: paged host KV, VRAM key proxy, and
//! head-major VRAM exact cache with epoch-pinned CLOCK/LRU replacement.

use std::collections::HashMap;

use mantle_engine::runtime::{Instance, Layer};

use super::{
    DeviceAttention, DeviceError, DeviceKv, DeviceKvStorage, DeviceKvType, DeviceSpecacheOptions,
    DeviceSpecacheStats, layer_head_count, shape, unsupported,
};
use crate::{
    Cuda, DeviceBuffer, PinnedBuffer, SPECACHE_PROXY_BLOCK, SpecacheKvCache, SpecacheKvCacheMut,
    SpecacheProxyBits, SpecacheSlotMode, StreamEvent, specache_append_kv, specache_append_kv_rows,
    specache_append_kv_with_mirror, specache_attend_gathered, specache_attend_gathered_with_mode,
    specache_calib_stats, specache_prefill_tile_merge, specache_quantize_keys,
    specache_scatter_misses, specache_score_proxy_topk, specache_score_scratch_bytes,
    store_kv_f16_rows, store_kv_fp4_rows, store_kv_pairs_f16, store_kv_pairs_fp4,
    store_kv_pairs_q8_row_broadcast, store_kv_q8_rows,
};

/// Tokens per lazily allocated Tier-1 host RAM KV page.
const PAGE_TOKENS: usize = 1024;

/// Maximum rows per double-buffered VRAM tile during chunked exact long prefill.
pub(super) const SPECACHE_PREFILL_TILE_ROWS: usize = 2048;

/// Maximum rows per batched QSA+SpeCache sparse prefill attention launch.
const QSA_PREFILL_BATCH_SLOTS: usize = 64;

/// Maximum context length using O(1) dense `Vec<u32>` `PosToSlot` tables.
const DENSE_U32_MAX_CONTEXT: usize = 2_097_152;

/// Minimum initial rows to trigger immediate GPU calibration on chunk 0.
const CALIB_MIN_ROWS: usize = 16;

/// Maximum rows read from host KV during lazy calibration when a short prompt
/// crosses `sinks + recent` during decode.
const LAZY_CALIB_MAX_ROWS: usize = 256;

/// Chunk rows used when re-quantizing past host KV into `k_proxy` on lazy calibration.
const LAZY_QUANT_CHUNK_ROWS: usize = 128;

const EMPTY_SLOT_U16: u16 = u16::MAX;
const EMPTY_SLOT_U32: u32 = u32::MAX;
const EMPTY_POS: usize = usize::MAX;

/// True when `layer` owns a full-attention KV cache and should use SpeCache.
///
/// SWA ring layers keep their compact dense rings, recurrent layers hold no KV,
/// and shared-KV consumer layers read their owner's cache.
pub(super) fn layer_uses_specache(layer: &Layer, specache: Option<&DeviceSpecacheOptions>) -> bool {
    specache.is_some()
        && !layer.is_recurrent
        && layer.shared_kv_source.is_none()
        && layer.kv_stride() > 0
        && layer.attn_window == 0
}

fn round_specache_buf(bytes: usize, granule: usize) -> Option<usize> {
    if granule > 1 && bytes >= granule {
        bytes.div_ceil(granule).checked_mul(granule)
    } else {
        Some(bytes)
    }
}

const fn scale_blocks_per_elems(kv_type: DeviceKvType, elems: usize) -> usize {
    match kv_type {
        DeviceKvType::Fp4 => elems / 16,
        DeviceKvType::F16 | DeviceKvType::Q8 => elems / 32,
    }
}

fn fp4_e4m3_to_f32(s: u8) -> f32 {
    f32::from_bits(((s & 0x7F) as u32) << 20) * f32::from_bits(0x7B80_0000)
}

fn fp4_hadamard_sign(i: usize) -> f32 {
    let mut x = (i as u32)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(0x85EB_CA77);
    x ^= x >> 16;
    x = x.wrapping_mul(0xC2B2_AE3D);
    if (x & 1) != 0 { -1.0 } else { 1.0 }
}

fn fp4_inverse_hadamard_head(head: &mut [f32]) {
    let d = head.len();
    debug_assert!(d.is_power_of_two());
    let mut s = 1usize;
    while s < d {
        let mut i = 0usize;
        while i < d {
            for j in 0..s {
                let a = head[i + j];
                let b = head[i + j + s];
                head[i + j] = a + b;
                head[i + j + s] = a - b;
            }
            i += s << 1;
        }
        s <<= 1;
    }
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    for (i, v) in head.iter_mut().enumerate() {
        *v = *v * inv_sqrt_d * fp4_hadamard_sign(i);
    }
}

fn exact_kv_buf_sizes(kv_type: DeviceKvType, rows: usize, width: usize) -> Option<[usize; 4]> {
    let elems = rows.checked_mul(width)?;
    match kv_type {
        DeviceKvType::F16 => {
            let side = elems.checked_mul(2)?;
            Some([side, side, 0, 0])
        }
        DeviceKvType::Q8 => {
            let blocks = width / 32;
            let scales = rows.checked_mul(blocks)?.checked_mul(4)?;
            Some([elems, scales, elems, scales])
        }
        DeviceKvType::Fp4 => {
            let packed = rows.checked_mul(width / 2)?;
            let scales = rows.checked_mul(width / 16)?;
            Some([packed, scales, packed, scales])
        }
    }
}

fn sum_rounded(bufs: &[usize], granule: usize) -> Option<usize> {
    bufs.iter().filter(|&&b| b > 0).try_fold(0usize, |acc, &b| {
        acc.checked_add(round_specache_buf(b, granule)?)
    })
}

/// Maximum positions a QSA layer can attend in one step (`(keep + 1) * ratio - 1`).
pub(super) fn qsa_max_selected(budget: usize, compress_ratio: usize) -> usize {
    let ratio = compress_ratio.max(1);
    let keep = budget / ratio;
    (keep + 1).saturating_mul(ratio).saturating_sub(1)
}

/// Planned VRAM bytes for one SpeCache layer at `context` positions.
pub(super) fn planned_specache_layer_bytes(
    kv_type: DeviceKvType,
    kv_stride: usize,
    context: usize,
    opts: &DeviceSpecacheOptions,
    qsa_max_selected: Option<usize>,
    granule: usize,
) -> Result<usize, DeviceError> {
    let overflow = || shape("specache kv", "allocation size overflows usize");
    let (proxy_bytes, calib_bytes, total_slots) = if let Some(qsa_sel) = qsa_max_selected {
        (0, 0, qsa_sel.max(opts.hot_cache_slots).min(context).max(1))
    } else {
        let proxy_bytes = context
            .checked_mul(opts.bits.row_bytes(kv_stride))
            .ok_or_else(overflow)?;
        let calib_bytes = if opts.calibrate_channels {
            kv_stride
                .checked_mul(3)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(overflow)?
        } else {
            0
        };
        let total_slots = opts
            .sinks
            .saturating_add(opts.recent)
            .saturating_add(opts.hot_cache_slots)
            .min(context)
            .max(1);
        (proxy_bytes, calib_bytes, total_slots)
    };
    let exact_bufs = exact_kv_buf_sizes(kv_type, total_slots, kv_stride).ok_or_else(overflow)?;
    let mut all = [0usize; 6];
    all[0] = proxy_bytes;
    all[1] = calib_bytes;
    all[2..6].copy_from_slice(&exact_bufs);
    sum_rounded(&all, granule).ok_or_else(overflow)
}

/// Model-wide geometry summary across all SpeCache KV-owning layers.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SpecacheModelDims {
    pub(super) layer_count: usize,
    pub(super) max_n_head: usize,
    pub(super) max_kv_heads: usize,
    pub(super) max_head_dim: usize,
    pub(super) max_kv_stride: usize,
    pub(super) max_qsa_selected: usize,
    pub(super) has_non_qsa: bool,
}

impl SpecacheModelDims {
    pub(super) fn from_instance(
        instance: &Instance,
        specache: Option<&DeviceSpecacheOptions>,
    ) -> Self {
        let mut dims = Self::default();
        if specache.is_none() {
            return dims;
        }
        for layer in &instance.layers {
            if !layer_uses_specache(layer, specache) {
                continue;
            }
            dims.layer_count += 1;
            dims.max_n_head = dims.max_n_head.max(layer_head_count(instance, layer));
            dims.max_kv_heads = dims.max_kv_heads.max(layer.head_kv);
            dims.max_head_dim = dims.max_head_dim.max(layer.head_dim);
            dims.max_kv_stride = dims.max_kv_stride.max(layer.kv_stride());
            if let Some(qsa) = &layer.qsa_indexer {
                dims.max_qsa_selected = dims
                    .max_qsa_selected
                    .max(qsa_max_selected(qsa.budget, qsa.compress_ratio));
            } else {
                dims.has_non_qsa = true;
            }
        }
        dims
    }

    /// Maximum consumer query head count across all layers reading a SpeCache owner.
    pub(super) fn with_consumers(
        mut self,
        instance: &Instance,
        specache: Option<&DeviceSpecacheOptions>,
    ) -> Self {
        if specache.is_none() || self.layer_count == 0 {
            return self;
        }
        for layer in &instance.layers {
            if let Some(src) = layer.shared_kv_source
                && instance
                    .layers
                    .get(src)
                    .is_some_and(|owner| layer_uses_specache(owner, specache))
            {
                self.max_n_head = self.max_n_head.max(layer_head_count(instance, layer));
            }
        }
        self
    }
}

/// Planned VRAM bytes for [`SpecacheShared`] at `context` positions.
pub(super) fn planned_specache_shared_bytes(
    dims: &SpecacheModelDims,
    kv_type: DeviceKvType,
    context: usize,
    opts: &DeviceSpecacheOptions,
    granule: usize,
) -> Result<usize, DeviceError> {
    if dims.layer_count == 0 {
        return Ok(0);
    }
    let overflow = || shape("specache shared", "allocation size overflows usize");
    let window_cap = opts.sinks.saturating_add(opts.recent).min(context).max(1);
    let qsa_cap = dims.max_qsa_selected.min(context);
    let max_middle = context.saturating_sub(opts.sinks.saturating_add(opts.recent));
    let score_scratch = if dims.has_non_qsa {
        specache_score_scratch_bytes(dims.max_n_head, dims.max_kv_heads, max_middle, opts.top_k)
    } else {
        0
    };
    let tile_rows = SPECACHE_PREFILL_TILE_ROWS.min(context).max(1);
    let max_slot_stride = opts
        .sinks
        .saturating_add(opts.top_k)
        .saturating_add(opts.recent)
        .max(window_cap)
        .max(qsa_cap);
    let max_miss_rows = dims
        .max_kv_heads
        .checked_mul(opts.top_k.max(window_cap).max(qsa_cap))
        .ok_or_else(overflow)?;

    let topk_pos_bytes = dims
        .max_kv_heads
        .checked_mul(opts.top_k)
        .ok_or_else(overflow)?
        .max(qsa_cap)
        .checked_mul(4)
        .ok_or_else(overflow)?;
    let slot_table_bytes = dims
        .max_kv_heads
        .checked_mul(max_slot_stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let id_slot_bytes = dims
        .max_kv_heads
        .checked_mul(window_cap)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let miss_desc_bytes = max_miss_rows
        .checked_mul(2)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let qsa_batch_slot_bytes = if qsa_cap > 0 {
        QSA_PREFILL_BATCH_SLOTS
            .checked_mul(qsa_cap.saturating_add(1))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(overflow)?
    } else {
        0
    };
    let miss_kv_bufs =
        exact_kv_buf_sizes(kv_type, max_miss_rows, dims.max_head_dim).ok_or_else(overflow)?;
    let tile_bufs =
        exact_kv_buf_sizes(kv_type, tile_rows, dims.max_kv_stride).ok_or_else(overflow)?;
    let d2h_bufs =
        exact_kv_buf_sizes(kv_type, dims.layer_count, dims.max_kv_stride).ok_or_else(overflow)?;

    let mut total = sum_rounded(
        &[
            score_scratch,
            topk_pos_bytes,
            slot_table_bytes,
            id_slot_bytes,
            miss_desc_bytes,
            qsa_batch_slot_bytes,
        ],
        granule,
    )
    .ok_or_else(overflow)?;
    total = total
        .checked_add(sum_rounded(&miss_kv_bufs, granule).ok_or_else(overflow)?)
        .and_then(|v| {
            let one_tile = sum_rounded(&tile_bufs, granule)?;
            v.checked_add(one_tile.checked_mul(2)?)
        })
        .and_then(|v| v.checked_add(sum_rounded(&d2h_bufs, granule)?))
        .ok_or_else(overflow)?;
    Ok(total)
}

// ---------------------------------------------------------------------------
// Exact F16 / Q8 device & pinned buffer pairs
// ---------------------------------------------------------------------------

enum ExactKvDev {
    F16 {
        k: DeviceBuffer,
        v: DeviceBuffer,
    },
    Q8 {
        k: DeviceBuffer,
        k_scales: DeviceBuffer,
        v: DeviceBuffer,
        v_scales: DeviceBuffer,
    },
    Fp4 {
        k: DeviceBuffer,
        k_scales: DeviceBuffer,
        v: DeviceBuffer,
        v_scales: DeviceBuffer,
    },
}

impl ExactKvDev {
    fn alloc(
        cuda: &Cuda,
        kv_type: DeviceKvType,
        rows: usize,
        width: usize,
    ) -> Result<Self, DeviceError> {
        let elems = rows
            .checked_mul(width)
            .ok_or_else(|| shape("specache kv", "device buffer size overflows usize"))?;
        Ok(match kv_type {
            DeviceKvType::F16 => Self::F16 {
                k: cuda.alloc_f16(elems)?,
                v: cuda.alloc_f16(elems)?,
            },
            DeviceKvType::Q8 => {
                if !width.is_multiple_of(32) {
                    return Err(unsupported(format!(
                        "Q8 SpeCache requires width ({width}) to be a multiple of 32"
                    )));
                }
                let scale_elems = rows
                    .checked_mul(width / 32)
                    .ok_or_else(|| shape("specache kv", "scale buffer size overflows usize"))?;
                Self::Q8 {
                    k: cuda.alloc_i8(elems)?,
                    k_scales: cuda.alloc_f32(scale_elems)?,
                    v: cuda.alloc_i8(elems)?,
                    v_scales: cuda.alloc_f32(scale_elems)?,
                }
            }
            DeviceKvType::Fp4 => {
                if !width.is_multiple_of(16) {
                    return Err(unsupported(format!(
                        "FP4 SpeCache requires width ({width}) to be a multiple of 16"
                    )));
                }
                let packed_bytes = rows
                    .checked_mul(width / 2)
                    .ok_or_else(|| shape("specache kv", "FP4 packed size overflows usize"))?;
                let scale_bytes = rows
                    .checked_mul(width / 16)
                    .ok_or_else(|| shape("specache kv", "FP4 scale size overflows usize"))?;
                Self::Fp4 {
                    k: cuda.alloc_u8(packed_bytes)?,
                    k_scales: cuda.alloc_u8(scale_bytes)?,
                    v: cuda.alloc_u8(packed_bytes)?,
                    v_scales: cuda.alloc_u8(scale_bytes)?,
                }
            }
        })
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::F16 { k, v } => k.byte_len() + v.byte_len(),
            Self::Q8 {
                k,
                k_scales,
                v,
                v_scales,
            }
            | Self::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
            } => k.byte_len() + k_scales.byte_len() + v.byte_len() + v_scales.byte_len(),
        }
    }

    fn as_view(&self) -> SpecacheKvCache<'_> {
        match self {
            Self::F16 { k, v } => SpecacheKvCache::F16 { k, v },
            Self::Q8 {
                k,
                k_scales,
                v,
                v_scales,
            } => SpecacheKvCache::Q8 {
                k_q8: k,
                k_scales,
                v_q8: v,
                v_scales,
            },
            Self::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
            } => SpecacheKvCache::Fp4 {
                k_fp4: k,
                k_scales,
                v_fp4: v,
                v_scales,
            },
        }
    }

    fn as_view_mut(&mut self) -> SpecacheKvCacheMut<'_> {
        match self {
            Self::F16 { k, v } => SpecacheKvCacheMut::F16 { k, v },
            Self::Q8 {
                k,
                k_scales,
                v,
                v_scales,
            } => SpecacheKvCacheMut::Q8 {
                k_q8: k,
                k_scales,
                v_q8: v,
                v_scales,
            },
            Self::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
            } => SpecacheKvCacheMut::Fp4 {
                k_fp4: k,
                k_scales,
                v_fp4: v,
                v_scales,
            },
        }
    }
}

enum ExactKvPinned {
    F16 {
        k: PinnedBuffer,
        v: PinnedBuffer,
    },
    Q8 {
        k: PinnedBuffer,
        k_scales: PinnedBuffer,
        v: PinnedBuffer,
        v_scales: PinnedBuffer,
    },
    Fp4 {
        k: PinnedBuffer,
        k_scales: PinnedBuffer,
        v: PinnedBuffer,
        v_scales: PinnedBuffer,
    },
}

impl ExactKvPinned {
    fn alloc(
        cuda: &Cuda,
        kv_type: DeviceKvType,
        rows: usize,
        width: usize,
    ) -> Result<Self, DeviceError> {
        let elems = rows
            .checked_mul(width)
            .ok_or_else(|| shape("specache pinned", "buffer size overflows usize"))?;
        Ok(match kv_type {
            DeviceKvType::F16 => {
                let bytes = elems
                    .checked_mul(2)
                    .ok_or_else(|| shape("specache pinned", "f16 byte size overflows usize"))?;
                Self::F16 {
                    k: cuda.alloc_pinned_bytes(bytes)?,
                    v: cuda.alloc_pinned_bytes(bytes)?,
                }
            }
            DeviceKvType::Q8 => {
                let scale_elems = rows
                    .checked_mul(width / 32)
                    .ok_or_else(|| shape("specache pinned", "scale count overflows usize"))?;
                Self::Q8 {
                    k: cuda.alloc_pinned_bytes(elems)?,
                    k_scales: cuda.alloc_pinned_f32(scale_elems)?,
                    v: cuda.alloc_pinned_bytes(elems)?,
                    v_scales: cuda.alloc_pinned_f32(scale_elems)?,
                }
            }
            DeviceKvType::Fp4 => {
                let packed_bytes = rows
                    .checked_mul(width / 2)
                    .ok_or_else(|| shape("specache pinned", "FP4 packed size overflows usize"))?;
                let scale_bytes = rows
                    .checked_mul(width / 16)
                    .ok_or_else(|| shape("specache pinned", "FP4 scale size overflows usize"))?;
                Self::Fp4 {
                    k: cuda.alloc_pinned_bytes(packed_bytes)?,
                    k_scales: cuda.alloc_pinned_bytes(scale_bytes)?,
                    v: cuda.alloc_pinned_bytes(packed_bytes)?,
                    v_scales: cuda.alloc_pinned_bytes(scale_bytes)?,
                }
            }
        })
    }

    /// Queues async H2D of `elems` elements and `scale_elems` scales from
    /// offset `0` of `self` into offset `0` of `dev`, returning transferred bytes.
    fn upload_to_dev(
        &self,
        cuda: &Cuda,
        dev: &ExactKvDev,
        elems: usize,
        scale_elems: usize,
    ) -> Result<usize, DeviceError> {
        match (self, dev) {
            (Self::F16 { k: pk, v: pv }, ExactKvDev::F16 { k: dk, v: dv }) => {
                dk.upload_u16_from_pinned_at(cuda, 0, pk, 0, elems)?;
                dv.upload_u16_from_pinned_at(cuda, 0, pv, 0, elems)?;
                Ok(elems * 4)
            }
            (
                Self::Q8 {
                    k: pk,
                    k_scales: pks,
                    v: pv,
                    v_scales: pvs,
                },
                ExactKvDev::Q8 {
                    k: dk,
                    k_scales: dks,
                    v: dv,
                    v_scales: dvs,
                },
            ) => {
                dk.upload_i8_from_pinned_at(cuda, 0, pk, 0, elems)?;
                dks.upload_f32_from_pinned_at(cuda, 0, pks, 0, scale_elems)?;
                dv.upload_i8_from_pinned_at(cuda, 0, pv, 0, elems)?;
                dvs.upload_f32_from_pinned_at(cuda, 0, pvs, 0, scale_elems)?;
                Ok(elems * 2 + scale_elems * 8)
            }
            (
                Self::Fp4 {
                    k: pk,
                    k_scales: pks,
                    v: pv,
                    v_scales: pvs,
                },
                ExactKvDev::Fp4 {
                    k: dk,
                    k_scales: dks,
                    v: dv,
                    v_scales: dvs,
                },
            ) => {
                let packed_bytes = elems / 2;
                dk.upload_bytes_from_pinned_at(cuda, 0, pk, 0, packed_bytes)?;
                dks.upload_bytes_from_pinned_at(cuda, 0, pks, 0, scale_elems)?;
                dv.upload_bytes_from_pinned_at(cuda, 0, pv, 0, packed_bytes)?;
                dvs.upload_bytes_from_pinned_at(cuda, 0, pvs, 0, scale_elems)?;
                Ok(packed_bytes * 2 + scale_elems * 2)
            }
            _ => Err(shape(
                "specache transfer",
                "F16/Q8/FP4 staging dtype mismatch",
            )),
        }
    }

    /// Queues async D2H of `elems` elements and `scale_elems` scales from
    /// offset `dev_elem_off` / `dev_scale_off` into `pin_elem_off` / `pin_scale_off`.
    #[allow(clippy::too_many_arguments)]
    fn download_from_dev_at(
        &mut self,
        cuda: &Cuda,
        dev: &ExactKvDev,
        dev_elem_off: usize,
        dev_scale_off: usize,
        pin_elem_off: usize,
        pin_scale_off: usize,
        elems: usize,
        scale_elems: usize,
    ) -> Result<(), DeviceError> {
        match (self, dev) {
            (Self::F16 { k: pk, v: pv }, ExactKvDev::F16 { k: dk, v: dv }) => {
                dk.download_u16_into_pinned_at(cuda, dev_elem_off, pk, pin_elem_off, elems)?;
                dv.download_u16_into_pinned_at(cuda, dev_elem_off, pv, pin_elem_off, elems)?;
                Ok(())
            }
            (
                Self::Q8 {
                    k: pk,
                    k_scales: pks,
                    v: pv,
                    v_scales: pvs,
                },
                ExactKvDev::Q8 {
                    k: dk,
                    k_scales: dks,
                    v: dv,
                    v_scales: dvs,
                },
            ) => {
                dk.download_i8_into_pinned_at(cuda, dev_elem_off, pk, pin_elem_off, elems)?;
                dks.download_f32_into_pinned_at(
                    cuda,
                    dev_scale_off,
                    pks,
                    pin_scale_off,
                    scale_elems,
                )?;
                dv.download_i8_into_pinned_at(cuda, dev_elem_off, pv, pin_elem_off, elems)?;
                dvs.download_f32_into_pinned_at(
                    cuda,
                    dev_scale_off,
                    pvs,
                    pin_scale_off,
                    scale_elems,
                )?;
                Ok(())
            }
            (
                Self::Fp4 {
                    k: pk,
                    k_scales: pks,
                    v: pv,
                    v_scales: pvs,
                },
                ExactKvDev::Fp4 {
                    k: dk,
                    k_scales: dks,
                    v: dv,
                    v_scales: dvs,
                },
            ) => {
                let dev_byte_off = dev_elem_off / 2;
                let pin_byte_off = pin_elem_off / 2;
                let packed_bytes = elems / 2;
                dk.download_bytes_into_pinned_at(
                    cuda,
                    dev_byte_off,
                    pk,
                    pin_byte_off,
                    packed_bytes,
                )?;
                dks.download_bytes_into_pinned_at(
                    cuda,
                    dev_scale_off,
                    pks,
                    pin_scale_off,
                    scale_elems,
                )?;
                dv.download_bytes_into_pinned_at(
                    cuda,
                    dev_byte_off,
                    pv,
                    pin_byte_off,
                    packed_bytes,
                )?;
                dvs.download_bytes_into_pinned_at(
                    cuda,
                    dev_scale_off,
                    pvs,
                    pin_scale_off,
                    scale_elems,
                )?;
                Ok(())
            }
            _ => Err(shape(
                "specache transfer",
                "F16/Q8/FP4 staging dtype mismatch",
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Tier 1: Lazily paged host KV storage (token-major pages of PAGE_TOKENS rows)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(super) enum HostKvPage {
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    Q8 {
        k: Vec<i8>,
        k_scales: Vec<f32>,
        v: Vec<i8>,
        v_scales: Vec<f32>,
    },
    Fp4 {
        k: Vec<u8>,
        k_scales: Vec<u8>,
        v: Vec<u8>,
        v_scales: Vec<u8>,
    },
}

impl HostKvPage {
    fn byte_len(&self) -> usize {
        match self {
            Self::F16 { k, v } => (k.len() + v.len()) * 2,
            Self::Q8 {
                k,
                k_scales,
                v,
                v_scales,
            } => k.len() + v.len() + (k_scales.len() + v_scales.len()) * 4,
            Self::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
            } => k.len() + v.len() + k_scales.len() + v_scales.len(),
        }
    }
    fn alloc(kv_type: DeviceKvType, kv_stride: usize) -> (Self, usize) {
        let elems = PAGE_TOKENS * kv_stride;
        match kv_type {
            DeviceKvType::F16 => (
                Self::F16 {
                    k: vec![0u16; elems],
                    v: vec![0u16; elems],
                },
                elems * 4,
            ),
            DeviceKvType::Q8 => {
                let scale_elems = PAGE_TOKENS * (kv_stride / 32);
                (
                    Self::Q8 {
                        k: vec![0i8; elems],
                        k_scales: vec![0.0f32; scale_elems],
                        v: vec![0i8; elems],
                        v_scales: vec![0.0f32; scale_elems],
                    },
                    elems * 2 + scale_elems * 8,
                )
            }
            DeviceKvType::Fp4 => {
                let packed_bytes = PAGE_TOKENS * (kv_stride / 2);
                let scale_bytes = PAGE_TOKENS * (kv_stride / 16);
                (
                    Self::Fp4 {
                        k: vec![0u8; packed_bytes],
                        k_scales: vec![0u8; scale_bytes],
                        v: vec![0u8; packed_bytes],
                        v_scales: vec![0u8; scale_bytes],
                    },
                    packed_bytes * 2 + scale_bytes * 2,
                )
            }
        }
    }
}

struct PagedHostKv {
    kv_type: DeviceKvType,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    head_blocks: usize,
    blocks_per_row: usize,
    max_context: usize,
    pages: Vec<Option<HostKvPage>>,
    allocated_bytes: usize,
}

impl PagedHostKv {
    fn new(kv_type: DeviceKvType, kv_heads: usize, head_dim: usize, max_context: usize) -> Self {
        let kv_stride = kv_heads * head_dim;
        let head_blocks = scale_blocks_per_elems(kv_type, head_dim);
        let blocks_per_row = kv_heads * head_blocks;
        let num_pages = max_context.div_ceil(PAGE_TOKENS).max(1);
        Self {
            kv_type,
            kv_heads,
            head_dim,
            kv_stride,
            head_blocks,
            blocks_per_row,
            max_context,
            pages: (0..num_pages).map(|_| None).collect(),
            allocated_bytes: 0,
        }
    }

    fn max_capacity_bytes(&self) -> usize {
        match self.kv_type {
            DeviceKvType::F16 => self.max_context * self.kv_stride * 4,
            DeviceKvType::Q8 => self.max_context * (self.kv_stride * 2 + self.blocks_per_row * 8),
            DeviceKvType::Fp4 => self.max_context * (self.kv_stride + self.blocks_per_row * 2),
        }
    }

    fn snapshot_bytes_up_to(&self, pos: usize) -> usize {
        let live_pages = pos.div_ceil(PAGE_TOKENS).min(self.pages.len());
        self.pages[..live_pages]
            .iter()
            .filter_map(Option::as_ref)
            .map(HostKvPage::byte_len)
            .sum()
    }

    fn snapshot_up_to(&self, pos: usize) -> (Vec<Option<HostKvPage>>, usize) {
        let live_pages = pos.div_ceil(PAGE_TOKENS).min(self.pages.len());
        let pages: Vec<Option<HostKvPage>> = self.pages[..live_pages].to_vec();
        let bytes = pages
            .iter()
            .filter_map(Option::as_ref)
            .map(HostKvPage::byte_len)
            .sum();
        (pages, bytes)
    }

    fn restore_from(&mut self, saved: &[Option<HostKvPage>]) {
        let mut allocated = 0usize;
        for (i, dst) in self.pages.iter_mut().enumerate() {
            if let Some(Some(page)) = saved.get(i) {
                allocated += page.byte_len();
                *dst = Some(page.clone());
            } else {
                *dst = None;
            }
        }
        self.allocated_bytes = allocated;
    }

    fn ensure_page_mut(&mut self, page_idx: usize) -> &mut HostKvPage {
        if self.pages[page_idx].is_none() {
            let (page, bytes) = HostKvPage::alloc(self.kv_type, self.kv_stride);
            self.pages[page_idx] = Some(page);
            self.allocated_bytes += bytes;
        }
        self.pages[page_idx].as_mut().expect("page allocated above")
    }

    /// Writes `n_rows` contiguous token rows starting at `start_pos` from
    /// `src` (at element/scale offset `src_elem_off` / `src_scale_off`).
    fn write_rows_from_pinned(
        &mut self,
        start_pos: usize,
        n_rows: usize,
        src: &ExactKvPinned,
        src_elem_off: usize,
        src_scale_off: usize,
    ) -> Result<(), DeviceError> {
        let mut written = 0usize;
        while written < n_rows {
            let pos = start_pos + written;
            let page_idx = pos / PAGE_TOKENS;
            let row_in_page = pos % PAGE_TOKENS;
            let take = (n_rows - written).min(PAGE_TOKENS - row_in_page);
            let elem_len = take * self.kv_stride;
            let scale_len = take * self.blocks_per_row;
            let dst_e = row_in_page * self.kv_stride;
            let dst_s = row_in_page * self.blocks_per_row;
            let src_e = src_elem_off + written * self.kv_stride;
            let src_s = src_scale_off + written * self.blocks_per_row;
            let page = self.ensure_page_mut(page_idx);
            match (page, src) {
                (HostKvPage::F16 { k: dk, v: dv }, ExactKvPinned::F16 { k: sk, v: sv }) => {
                    dk[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sk.as_u16_slice()[src_e..src_e + elem_len]);
                    dv[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sv.as_u16_slice()[src_e..src_e + elem_len]);
                }
                (
                    HostKvPage::Q8 {
                        k: dk,
                        k_scales: dks,
                        v: dv,
                        v_scales: dvs,
                    },
                    ExactKvPinned::Q8 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    },
                ) => {
                    dk[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sk.as_i8_slice()[src_e..src_e + elem_len]);
                    dks[dst_s..dst_s + scale_len]
                        .copy_from_slice(&sks.as_slice()[src_s..src_s + scale_len]);
                    dv[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sv.as_i8_slice()[src_e..src_e + elem_len]);
                    dvs[dst_s..dst_s + scale_len]
                        .copy_from_slice(&svs.as_slice()[src_s..src_s + scale_len]);
                }
                (
                    HostKvPage::Fp4 {
                        k: dk,
                        k_scales: dks,
                        v: dv,
                        v_scales: dvs,
                    },
                    ExactKvPinned::Fp4 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    },
                ) => {
                    let dst_b = dst_e / 2;
                    let src_b = src_e / 2;
                    let byte_len = elem_len / 2;
                    dk[dst_b..dst_b + byte_len]
                        .copy_from_slice(&sk.as_u8_slice()[src_b..src_b + byte_len]);
                    dks[dst_s..dst_s + scale_len]
                        .copy_from_slice(&sks.as_u8_slice()[src_s..src_s + scale_len]);
                    dv[dst_b..dst_b + byte_len]
                        .copy_from_slice(&sv.as_u8_slice()[src_b..src_b + byte_len]);
                    dvs[dst_s..dst_s + scale_len]
                        .copy_from_slice(&svs.as_u8_slice()[src_s..src_s + scale_len]);
                }
                _ => {
                    return Err(shape(
                        "specache host kv",
                        "host page and pinned staging dtype mismatch",
                    ));
                }
            }
            written += take;
        }
        Ok(())
    }

    /// Copies `n_rows` contiguous token rows starting at `start_pos` into `dst`
    /// starting at offset `0`.
    fn read_rows_into_pinned(
        &self,
        start_pos: usize,
        n_rows: usize,
        dst: &mut ExactKvPinned,
    ) -> Result<(), DeviceError> {
        let mut copied = 0usize;
        while copied < n_rows {
            let pos = start_pos + copied;
            let page_idx = pos / PAGE_TOKENS;
            let row_in_page = pos % PAGE_TOKENS;
            let take = (n_rows - copied).min(PAGE_TOKENS - row_in_page);
            let elem_len = take * self.kv_stride;
            let scale_len = take * self.blocks_per_row;
            let src_e = row_in_page * self.kv_stride;
            let src_s = row_in_page * self.blocks_per_row;
            let dst_e = copied * self.kv_stride;
            let dst_s = copied * self.blocks_per_row;
            let page = self.pages[page_idx].as_ref().ok_or_else(|| {
                shape(
                    "specache host kv",
                    format!("unallocated host KV page {page_idx} at pos {pos}"),
                )
            })?;
            match (page, &mut *dst) {
                (HostKvPage::F16 { k: sk, v: sv }, ExactKvPinned::F16 { k: dk, v: dv }) => {
                    dk.as_u16_mut_slice()[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sk[src_e..src_e + elem_len]);
                    dv.as_u16_mut_slice()[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sv[src_e..src_e + elem_len]);
                }
                (
                    HostKvPage::Q8 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    },
                    ExactKvPinned::Q8 {
                        k: dk,
                        k_scales: dks,
                        v: dv,
                        v_scales: dvs,
                    },
                ) => {
                    dk.as_i8_mut_slice()[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sk[src_e..src_e + elem_len]);
                    dks.as_mut_slice()[dst_s..dst_s + scale_len]
                        .copy_from_slice(&sks[src_s..src_s + scale_len]);
                    dv.as_i8_mut_slice()[dst_e..dst_e + elem_len]
                        .copy_from_slice(&sv[src_e..src_e + elem_len]);
                    dvs.as_mut_slice()[dst_s..dst_s + scale_len]
                        .copy_from_slice(&svs[src_s..src_s + scale_len]);
                }
                (
                    HostKvPage::Fp4 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    },
                    ExactKvPinned::Fp4 {
                        k: dk,
                        k_scales: dks,
                        v: dv,
                        v_scales: dvs,
                    },
                ) => {
                    let dst_b = dst_e / 2;
                    let src_b = src_e / 2;
                    let byte_len = elem_len / 2;
                    dk.as_u8_mut_slice()[dst_b..dst_b + byte_len]
                        .copy_from_slice(&sk[src_b..src_b + byte_len]);
                    dks.as_u8_mut_slice()[dst_s..dst_s + scale_len]
                        .copy_from_slice(&sks[src_s..src_s + scale_len]);
                    dv.as_u8_mut_slice()[dst_b..dst_b + byte_len]
                        .copy_from_slice(&sv[src_b..src_b + byte_len]);
                    dvs.as_u8_mut_slice()[dst_s..dst_s + scale_len]
                        .copy_from_slice(&svs[src_s..src_s + scale_len]);
                }
                _ => {
                    return Err(shape(
                        "specache host kv",
                        "host page and pinned tile dtype mismatch",
                    ));
                }
            }
            copied += take;
        }
        Ok(())
    }

    /// Gathers a batch of `(kv_h, _vram_slot, token_pos)` head-rows into `dst`
    /// packed contiguously by `self.head_dim` / `self.head_blocks`.
    fn gather_head_rows_into_pinned(
        &self,
        entries: &[(usize, usize, usize)],
        dst: &mut ExactKvPinned,
    ) -> Result<(), DeviceError> {
        let hd = self.head_dim;
        let hb = self.head_blocks;
        match dst {
            ExactKvPinned::F16 { k: dk, v: dv } => {
                let dk_s = dk.as_u16_mut_slice();
                let dv_s = dv.as_u16_mut_slice();
                for (m, &(kv_h, _, pos)) in entries.iter().enumerate() {
                    let page_idx = pos / PAGE_TOKENS;
                    let row = pos % PAGE_TOKENS;
                    let Some(HostKvPage::F16 { k: sk, v: sv }) = self.pages[page_idx].as_ref()
                    else {
                        return Err(shape(
                            "specache host kv",
                            format!("missing F16 page {page_idx} for pos {pos}"),
                        ));
                    };
                    let src_off = row * self.kv_stride + kv_h * hd;
                    let dst_off = m * hd;
                    dk_s[dst_off..dst_off + hd].copy_from_slice(&sk[src_off..src_off + hd]);
                    dv_s[dst_off..dst_off + hd].copy_from_slice(&sv[src_off..src_off + hd]);
                }
            }
            ExactKvPinned::Q8 {
                k: dk,
                k_scales: dks,
                v: dv,
                v_scales: dvs,
            } => {
                let dk_s = dk.as_i8_mut_slice();
                let dks_s = dks.as_mut_slice();
                let dv_s = dv.as_i8_mut_slice();
                let dvs_s = dvs.as_mut_slice();
                for (m, &(kv_h, _, pos)) in entries.iter().enumerate() {
                    let page_idx = pos / PAGE_TOKENS;
                    let row = pos % PAGE_TOKENS;
                    let Some(HostKvPage::Q8 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    }) = self.pages[page_idx].as_ref()
                    else {
                        return Err(shape(
                            "specache host kv",
                            format!("missing Q8 page {page_idx} for pos {pos}"),
                        ));
                    };
                    let src_e = row * self.kv_stride + kv_h * hd;
                    let src_s = row * self.blocks_per_row + kv_h * hb;
                    let dst_e = m * hd;
                    let dst_s = m * hb;
                    dk_s[dst_e..dst_e + hd].copy_from_slice(&sk[src_e..src_e + hd]);
                    dks_s[dst_s..dst_s + hb].copy_from_slice(&sks[src_s..src_s + hb]);
                    dv_s[dst_e..dst_e + hd].copy_from_slice(&sv[src_e..src_e + hd]);
                    dvs_s[dst_s..dst_s + hb].copy_from_slice(&svs[src_s..src_s + hb]);
                }
            }
            ExactKvPinned::Fp4 {
                k: dk,
                k_scales: dks,
                v: dv,
                v_scales: dvs,
            } => {
                let dk_s = dk.as_u8_mut_slice();
                let dks_s = dks.as_u8_mut_slice();
                let dv_s = dv.as_u8_mut_slice();
                let dvs_s = dvs.as_u8_mut_slice();
                let hd_bytes = hd / 2;
                let row_bytes = self.kv_stride / 2;
                for (m, &(kv_h, _, pos)) in entries.iter().enumerate() {
                    let page_idx = pos / PAGE_TOKENS;
                    let row = pos % PAGE_TOKENS;
                    let Some(HostKvPage::Fp4 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    }) = self.pages[page_idx].as_ref()
                    else {
                        return Err(shape(
                            "specache host kv",
                            format!("missing FP4 page {page_idx} for pos {pos}"),
                        ));
                    };
                    let src_b = row * row_bytes + kv_h * hd_bytes;
                    let src_s = row * self.blocks_per_row + kv_h * hb;
                    let dst_b = m * hd_bytes;
                    let dst_s = m * hb;
                    dk_s[dst_b..dst_b + hd_bytes].copy_from_slice(&sk[src_b..src_b + hd_bytes]);
                    dks_s[dst_s..dst_s + hb].copy_from_slice(&sks[src_s..src_s + hb]);
                    dv_s[dst_b..dst_b + hd_bytes].copy_from_slice(&sv[src_b..src_b + hd_bytes]);
                    dvs_s[dst_s..dst_s + hb].copy_from_slice(&svs[src_s..src_s + hb]);
                }
            }
        }
        Ok(())
    }

    /// Dequantizes keys `[start_pos .. start_pos + n_rows)` into `out_f32`
    /// (`[n_rows, kv_stride]`) for lazy calibration or re-quantization.
    fn dequantize_keys_f32(
        &self,
        start_pos: usize,
        n_rows: usize,
        out_f32: &mut [f32],
    ) -> Result<(), DeviceError> {
        let stride = self.kv_stride;
        for r in 0..n_rows {
            let pos = start_pos + r;
            let page_idx = pos / PAGE_TOKENS;
            let row = pos % PAGE_TOKENS;
            let page = self.pages[page_idx].as_ref().ok_or_else(|| {
                shape(
                    "specache host kv",
                    format!("missing page {page_idx} during lazy calibration at pos {pos}"),
                )
            })?;
            let dst = &mut out_f32[r * stride..(r + 1) * stride];
            match page {
                HostKvPage::F16 { k, .. } => {
                    let src = &k[row * stride..(row + 1) * stride];
                    for (d, &bits) in dst.iter_mut().zip(src) {
                        let sign = ((bits & 0x8000) as u32) << 16;
                        let exp = ((bits >> 10) & 0x1F) as u32;
                        let frac = (bits & 0x03FF) as u32;
                        *d = if exp == 0 {
                            if frac == 0 {
                                f32::from_bits(sign)
                            } else {
                                let mag = (frac as f32) * (1.0f32 / 16_777_216.0);
                                if sign != 0 { -mag } else { mag }
                            }
                        } else if exp == 31 {
                            f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
                        } else {
                            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
                        };
                    }
                }
                HostKvPage::Q8 { k, k_scales, .. } => {
                    let q_row = &k[row * stride..(row + 1) * stride];
                    let s_row =
                        &k_scales[row * self.blocks_per_row..(row + 1) * self.blocks_per_row];
                    for (blk, &scale) in s_row.iter().enumerate() {
                        let base = blk * 32;
                        for j in 0..32 {
                            dst[base + j] = (q_row[base + j] as f32) * scale;
                        }
                    }
                }
                HostKvPage::Fp4 { k, k_scales, .. } => {
                    const E2M1_LUT: [f32; 16] = [
                        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0,
                        -4.0, -6.0,
                    ];
                    let row_bytes = stride / 2;
                    let q_row = &k[row * row_bytes..(row + 1) * row_bytes];
                    let s_row =
                        &k_scales[row * self.blocks_per_row..(row + 1) * self.blocks_per_row];
                    for (blk, &scale_u8) in s_row.iter().enumerate() {
                        let scale = fp4_e4m3_to_f32(scale_u8);
                        let elem_base = blk * 16;
                        let byte_base = blk * 8;
                        for j in 0..8 {
                            let b = q_row[byte_base + j];
                            dst[elem_base + 2 * j] = E2M1_LUT[(b & 0x0F) as usize] * scale;
                            dst[elem_base + 2 * j + 1] = E2M1_LUT[(b >> 4) as usize] * scale;
                        }
                    }
                    for h in 0..self.kv_heads {
                        let hd = self.head_dim;
                        fp4_inverse_hadamard_head(&mut dst[h * hd..(h + 1) * hd]);
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Per-KV-head epoch-pinned CLOCK/LRU hot cache metadata
// ---------------------------------------------------------------------------

enum PosToSlot {
    DenseU16(Vec<u16>),
    DenseU32(Vec<u32>),
    Sparse(HashMap<usize, u32>),
}

impl PosToSlot {
    fn new(max_context: usize, capacity: usize) -> Self {
        if max_context <= 65_536 && capacity < EMPTY_SLOT_U16 as usize {
            Self::DenseU16(vec![EMPTY_SLOT_U16; max_context])
        } else if max_context <= DENSE_U32_MAX_CONTEXT && capacity < EMPTY_SLOT_U32 as usize {
            Self::DenseU32(vec![EMPTY_SLOT_U32; max_context])
        } else {
            Self::Sparse(HashMap::with_capacity(capacity))
        }
    }

    #[inline]
    fn get(&self, pos: usize) -> Option<usize> {
        match self {
            Self::DenseU16(tbl) => {
                let v = *tbl.get(pos)?;
                (v != EMPTY_SLOT_U16).then_some(v as usize)
            }
            Self::DenseU32(tbl) => {
                let v = *tbl.get(pos)?;
                (v != EMPTY_SLOT_U32).then_some(v as usize)
            }
            Self::Sparse(map) => map.get(&pos).map(|&v| v as usize),
        }
    }

    #[inline]
    fn insert(&mut self, pos: usize, slot: usize) {
        match self {
            Self::DenseU16(tbl) => tbl[pos] = slot as u16,
            Self::DenseU32(tbl) => tbl[pos] = slot as u32,
            Self::Sparse(map) => {
                map.insert(pos, slot as u32);
            }
        }
    }

    #[inline]
    fn remove(&mut self, pos: usize) {
        match self {
            Self::DenseU16(tbl) => {
                if let Some(entry) = tbl.get_mut(pos) {
                    *entry = EMPTY_SLOT_U16;
                }
            }
            Self::DenseU32(tbl) => {
                if let Some(entry) = tbl.get_mut(pos) {
                    *entry = EMPTY_SLOT_U32;
                }
            }
            Self::Sparse(map) => {
                map.remove(&pos);
            }
        }
    }
}

struct HeadHotCache {
    capacity: usize,
    pos_to_slot: PosToSlot,
    slot_to_pos: Vec<usize>,
    slot_epoch: Vec<u64>,
    slot_refbit: Vec<u8>,
    clock_hand: usize,
    epoch: u64,
}

impl HeadHotCache {
    fn new(max_context: usize, capacity: usize) -> Self {
        Self {
            capacity,
            pos_to_slot: PosToSlot::new(max_context, capacity),
            slot_to_pos: vec![EMPTY_POS; capacity],
            slot_epoch: vec![0; capacity],
            slot_refbit: vec![0; capacity],
            clock_hand: 0,
            epoch: 0,
        }
    }

    fn reset(&mut self) {
        for &pos in &self.slot_to_pos {
            if pos != EMPTY_POS {
                self.pos_to_slot.remove(pos);
            }
        }
        self.slot_to_pos.fill(EMPTY_POS);
        self.slot_epoch.fill(0);
        self.slot_refbit.fill(0);
        self.clock_hand = 0;
        self.epoch = 0;
    }

    fn invalidate_from(&mut self, cut_pos: usize) {
        for s in 0..self.capacity {
            let p = self.slot_to_pos[s];
            if p != EMPTY_POS && p >= cut_pos {
                self.pos_to_slot.remove(p);
                self.slot_to_pos[s] = EMPTY_POS;
                self.slot_epoch[s] = 0;
                self.slot_refbit[s] = 0;
            }
        }
    }

    fn advance_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slot_epoch.fill(0);
            self.epoch = 1;
        }
    }

    /// Pins a hit in the current epoch so misses later in the same step cannot
    /// evict it.
    #[inline]
    fn lookup_and_pin(&mut self, pos: usize) -> Option<usize> {
        let slot = self.pos_to_slot.get(pos)?;
        self.slot_epoch[slot] = self.epoch;
        self.slot_refbit[slot] = 1;
        Some(slot)
    }

    /// Like [`Self::lookup_and_pin`], also returning whether `slot` was newly
    /// pinned in the current epoch.
    #[inline]
    fn lookup_and_pin_counted(&mut self, pos: usize) -> Option<(usize, bool)> {
        let slot = self.pos_to_slot.get(pos)?;
        let newly_pinned = self.slot_epoch[slot] != self.epoch;
        self.slot_epoch[slot] = self.epoch;
        self.slot_refbit[slot] = 1;
        Some((slot, newly_pinned))
    }

    #[inline]
    fn is_pinned_pos(&self, pos: usize) -> bool {
        self.pos_to_slot
            .get(pos)
            .is_some_and(|slot| self.slot_epoch[slot] == self.epoch)
    }

    /// Records identity-mapped positions `[start..end)` (`slot == pos`) without
    /// running CLOCK scans.
    fn record_identity_range(&mut self, start: usize, end: usize) {
        debug_assert!(end <= self.capacity);
        for p in start..end {
            let old_pos = self.slot_to_pos[p];
            if old_pos != EMPTY_POS && old_pos != p {
                self.pos_to_slot.remove(old_pos);
            }
            self.slot_to_pos[p] = p;
            self.slot_epoch[p] = self.epoch;
            self.slot_refbit[p] = 1;
            self.pos_to_slot.insert(p, p);
        }
        if end < self.capacity {
            self.clock_hand = end;
        } else {
            self.clock_hand = 0;
        }
    }

    /// Claims one slot not pinned by the current epoch via CLOCK second-chance.
    fn claim_slot(&mut self, pos: usize) -> Result<usize, DeviceError> {
        let cap = self.capacity;
        if cap == 0 {
            return Err(shape("specache lru", "hot cache has zero capacity"));
        }
        let max_steps = cap.saturating_mul(2).saturating_add(1);
        for _ in 0..max_steps {
            let s = self.clock_hand;
            self.clock_hand = if s + 1 == cap { 0 } else { s + 1 };
            if self.slot_epoch[s] == self.epoch {
                continue;
            }
            let old_pos = self.slot_to_pos[s];
            if old_pos != EMPTY_POS && self.slot_refbit[s] != 0 {
                self.slot_refbit[s] = 0;
                continue;
            }
            if old_pos != EMPTY_POS {
                self.pos_to_slot.remove(old_pos);
            }
            self.slot_to_pos[s] = pos;
            self.slot_epoch[s] = self.epoch;
            self.slot_refbit[s] = 1;
            self.pos_to_slot.insert(pos, s);
            return Ok(s);
        }
        Err(shape(
            "specache lru",
            "all hot cache slots are pinned in the current step",
        ))
    }
}

// ---------------------------------------------------------------------------
// Per-layer three-tier SpeCache state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct SpecacheLayerStats {
    proxy_steps: u64,
    lru_hits: u64,
    lru_misses: u64,
    bytes_fetched_h2d: u64,
}

/// Host-side snapshot of one [`SpecacheLayer`] for live-sequence parking.
pub(super) struct SpecacheHostSnapshot {
    pub(super) kv_index: usize,
    pub(super) len: usize,
    pub(super) quantized_len: usize,
    pub(super) calibrated: bool,
    pub(super) calib_end: usize,
    pub(super) pages: Vec<Option<HostKvPage>>,
}

pub(super) struct SpecacheLayer {
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    head_blocks: usize,
    blocks_per_row: usize,
    sinks: usize,
    recent: usize,
    total_slots: usize,
    top_k: usize,
    bits: SpecacheProxyBits,
    qsa_indexed: bool,
    /// True on QSA layers while every stored token `p in 0..len` sits directly
    /// at `slot == p` in `exact_cache` (zero D2H/H2D/CPU hot-cache overhead).
    identity_mapped: bool,
    calibrate_channels: bool,
    layer_id: usize,
    kv_index: usize,
    k_proxy: Option<DeviceBuffer>,
    /// Packed `[mean | rms | inv_rms]` (`3 * kv_stride` F32) when `calibrate_channels`.
    calib: Option<DeviceBuffer>,
    calibrated: bool,
    calib_end: usize,
    quantized_len: usize,
    len: usize,
    exact_cache: ExactKvDev,
    host_kv: PagedHostKv,
    hot_caches: Vec<HeadHotCache>,
    stats: SpecacheLayerStats,
}

type CalibViews = (
    std::mem::ManuallyDrop<DeviceBuffer>,
    std::mem::ManuallyDrop<DeviceBuffer>,
    std::mem::ManuallyDrop<DeviceBuffer>,
);

impl SpecacheLayer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        cuda: &Cuda,
        kv_type: DeviceKvType,
        kv_heads: usize,
        head_dim: usize,
        max_context: usize,
        opts: &DeviceSpecacheOptions,
        qsa_max_selected: Option<usize>,
        layer_id: usize,
        kv_index: usize,
    ) -> Result<Self, DeviceError> {
        let kv_stride = kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| shape("specache", "kv_stride overflows usize"))?;
        if !head_dim.is_multiple_of(SPECACHE_PROXY_BLOCK) {
            return Err(unsupported(format!(
                "SpeCache requires head_dim ({head_dim}) to be a multiple of {SPECACHE_PROXY_BLOCK}"
            )));
        }
        let qsa_indexed = qsa_max_selected.is_some();
        let (sinks, recent, hot_slots, k_proxy, calib, calibrate_channels) =
            if let Some(qsa_sel) = qsa_max_selected {
                let hot_slots = qsa_sel.max(opts.hot_cache_slots).min(max_context).max(1);
                (0, 0, hot_slots, None, None, false)
            } else {
                let sinks = opts.sinks.min(max_context);
                let recent = opts.recent.min(max_context.saturating_sub(sinks));
                let hot_slots = opts
                    .hot_cache_slots
                    .min(max_context.saturating_sub(sinks + recent));
                let proxy_bytes = max_context
                    .checked_mul(opts.bits.row_bytes(kv_stride))
                    .ok_or_else(|| shape("specache", "proxy byte size overflows usize"))?;
                let k_proxy = Some(cuda.alloc_u8(proxy_bytes)?);
                let calib = if opts.calibrate_channels {
                    Some(cuda.alloc_f32(kv_stride * 3)?)
                } else {
                    None
                };
                (
                    sinks,
                    recent,
                    hot_slots,
                    k_proxy,
                    calib,
                    opts.calibrate_channels,
                )
            };
        let total_slots = (sinks + recent + hot_slots).max(1);
        let exact_cache = ExactKvDev::alloc(cuda, kv_type, kv_heads * total_slots, head_dim)?;
        let host_kv = PagedHostKv::new(kv_type, kv_heads, head_dim, max_context);
        // QSA selects identical token positions across all KV heads, so a single
        // shared hot-cache table tracks every head's slot assignment.
        let hot_cache_count = if qsa_indexed { 1 } else { kv_heads };
        let hot_caches = (0..hot_cache_count)
            .map(|_| HeadHotCache::new(max_context, hot_slots))
            .collect();

        let head_blocks = scale_blocks_per_elems(kv_type, head_dim);
        let blocks_per_row = kv_heads * head_blocks;
        Ok(Self {
            kv_heads,
            head_dim,
            kv_stride,
            head_blocks,
            blocks_per_row,
            sinks,
            recent,
            total_slots,
            top_k: opts.top_k,
            bits: opts.bits,
            qsa_indexed,
            identity_mapped: qsa_indexed,
            calibrate_channels,
            layer_id,
            kv_index,
            k_proxy,
            calib,
            calibrated: false,
            calib_end: 0,
            quantized_len: 0,
            len: 0,
            exact_cache,
            host_kv,
            hot_caches,
            stats: SpecacheLayerStats::default(),
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        self.proxy_vram_bytes() + self.exact_cache_vram_bytes()
    }

    pub(super) fn proxy_vram_bytes(&self) -> usize {
        self.k_proxy.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.calib.as_ref().map_or(0, DeviceBuffer::byte_len)
    }

    pub(super) fn exact_cache_vram_bytes(&self) -> usize {
        self.exact_cache.byte_len()
    }

    pub(super) fn max_host_kv_bytes(&self) -> usize {
        self.host_kv.max_capacity_bytes()
    }

    pub(super) fn set_len(&mut self, len: usize) {
        self.len = len;
    }

    pub(super) fn accumulate_stats(&self, out: &mut DeviceSpecacheStats) {
        out.proxy_steps += self.stats.proxy_steps;
        out.lru_hits += self.stats.lru_hits;
        out.lru_misses += self.stats.lru_misses;
        out.bytes_fetched_h2d += self.stats.bytes_fetched_h2d;
        out.host_kv_bytes_allocated += self.host_kv.allocated_bytes;
    }

    pub(super) fn reset(&mut self) {
        self.calibrated = false;
        self.calib_end = 0;
        self.quantized_len = 0;
        self.len = 0;
        self.identity_mapped = self.qsa_indexed;
        for hc in &mut self.hot_caches {
            hc.reset();
        }
        self.stats = SpecacheLayerStats::default();
    }

    #[inline]
    pub(super) fn total_slots(&self) -> usize {
        self.total_slots
    }

    #[inline]
    pub(super) fn is_identity_mapped(&self) -> bool {
        self.identity_mapped
    }

    #[inline]
    pub(super) fn clear_identity_mapped(&mut self) {
        self.identity_mapped = false;
    }

    pub(super) fn snapshot_host_bytes(&self, pos: usize) -> usize {
        self.host_kv.snapshot_bytes_up_to(pos)
    }

    pub(super) fn snapshot_host(&self, pos: usize) -> SpecacheHostSnapshot {
        let (pages, _host_bytes) = self.host_kv.snapshot_up_to(pos);
        SpecacheHostSnapshot {
            kv_index: self.kv_index,
            len: self.len.min(pos),
            quantized_len: self.quantized_len.min(pos),
            calibrated: self.calibrated,
            calib_end: self.calib_end,
            pages,
        }
    }

    pub(super) fn k_proxy_park_slice(&self, pos: usize) -> Option<(&DeviceBuffer, usize)> {
        let buf = self.k_proxy.as_ref()?;
        let bytes = pos
            .saturating_mul(self.bits.row_bytes(self.kv_stride))
            .min(buf.byte_len());
        Some((buf, bytes))
    }

    pub(super) fn calib_park_slice(&self) -> Option<(&DeviceBuffer, usize)> {
        let buf = self.calib.as_ref()?;
        Some((buf, buf.byte_len()))
    }

    pub(super) fn restore_host_and_seed(
        &mut self,
        cuda: &Cuda,
        shared: &mut SpecacheShared,
        snap: &SpecacheHostSnapshot,
    ) -> Result<(), DeviceError> {
        self.host_kv.restore_from(&snap.pages);
        self.len = snap.len;
        self.quantized_len = snap.quantized_len;
        self.calibrated = snap.calibrated;
        self.calib_end = snap.calib_end;
        for hc in &mut self.hot_caches {
            hc.reset();
        }
        self.identity_mapped = self.qsa_indexed && snap.len <= self.total_slots;
        if snap.len == 0 {
            return Ok(());
        }
        if self.qsa_indexed {
            if self.identity_mapped {
                let mut entries = std::mem::take(&mut shared.miss_entries);
                entries.clear();
                for pos in 0..snap.len {
                    for kv_h in 0..self.kv_heads {
                        entries.push((kv_h, pos, pos));
                    }
                }
                let res = scatter_entries_from_host(cuda, shared, self, &entries);
                shared.miss_entries = entries;
                res?;
                self.hot_caches[0].record_identity_range(0, snap.len);
            }
        } else {
            let sink_hi = snap.len.min(self.sinks);
            if sink_hi > 0 {
                seed_vram_window_positions(cuda, shared, self, 0, sink_hi)?;
            }
            let recent_lo = snap.len.saturating_sub(self.recent).max(self.sinks);
            if recent_lo < snap.len {
                seed_vram_window_positions(cuda, shared, self, recent_lo, snap.len)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn slot_for_pos(&self, pos: usize) -> usize {
        if pos < self.sinks {
            pos
        } else {
            self.sinks + ((pos - self.sinks) % self.recent.max(1))
        }
    }

    #[inline]
    fn window_cap(&self) -> usize {
        self.sinks + self.recent
    }

    fn calib_views(&self) -> Result<Option<CalibViews>, DeviceError> {
        let Some(calib) = &self.calib else {
            return Ok(None);
        };
        let s = self.kv_stride;
        Ok(Some((
            calib.view(0, s)?,
            calib.view(s, s)?,
            calib.view(2 * s, s)?,
        )))
    }

    fn rms_view(&self) -> Result<Option<std::mem::ManuallyDrop<DeviceBuffer>>, DeviceError> {
        if !self.calibrate_channels || !self.calibrated {
            return Ok(None);
        }
        let Some(calib) = &self.calib else {
            return Ok(None);
        };
        Ok(Some(calib.view(self.kv_stride, self.kv_stride)?))
    }

    fn quantize_device_keys(
        &mut self,
        cuda: &Cuda,
        keys_f32: &DeviceBuffer,
        start_pos: usize,
        n_rows: usize,
    ) -> Result<(), DeviceError> {
        if n_rows == 0 {
            return Ok(());
        }
        if self.k_proxy.is_none() {
            return Ok(());
        }
        let mut calib_views = None;
        if self.calibrate_channels && self.calibrated {
            let Some(views) = self.calib_views()? else {
                return Err(shape("specache", "missing calibration buffer"));
            };
            calib_views = Some(views);
        }
        let k_proxy = self
            .k_proxy
            .as_mut()
            .ok_or_else(|| shape("specache", "missing k_proxy buffer"))?;
        let (mean, inv_rms) = match &calib_views {
            Some((mean, _, inv_rms)) => (Some(&**mean), Some(&**inv_rms)),
            None => (None, None),
        };
        specache_quantize_keys(
            cuda,
            keys_f32,
            mean,
            inv_rms,
            k_proxy,
            start_pos,
            n_rows,
            self.kv_stride,
            self.bits,
        )?;
        self.quantized_len = self.quantized_len.max(start_pos + n_rows);
        Ok(())
    }

    /// Runs GPU calibration directly over `keys_f32` (`[n_rows, kv_stride]`)
    /// and sets `calibrated = true`.
    fn calibrate_on_device_keys(
        &mut self,
        cuda: &Cuda,
        keys_f32: &DeviceBuffer,
        n_rows: usize,
    ) -> Result<(), DeviceError> {
        let Some((mut mean, mut rms, mut inv_rms)) = self.calib_views()? else {
            self.calibrated = true;
            self.calib_end = n_rows;
            return Ok(());
        };
        specache_calib_stats(
            cuda,
            keys_f32,
            &mut mean,
            &mut rms,
            &mut inv_rms,
            n_rows,
            self.kv_stride,
        )?;
        self.calibrated = true;
        self.calib_end = n_rows;
        Ok(())
    }

    /// Lazy calibration when a short prompt crosses `sinks + recent` during
    /// decode or after a rewind past `calib_end`: dequantizes `[0..history_len)`
    /// from Tier-1 host KV, computes channel stats on GPU, and quantizes all
    /// `[0..history_len)` into `k_proxy` using the production kernels.
    fn lazy_calibrate_and_quantize_prefix(
        &mut self,
        cuda: &Cuda,
        history_len: usize,
    ) -> Result<(), DeviceError> {
        if history_len == 0 {
            return Ok(());
        }
        let stride = self.kv_stride;
        if self.calibrate_channels && !self.calibrated {
            let calib_n = history_len.min(LAZY_CALIB_MAX_ROWS);
            let mut host_f32 = vec![0.0f32; calib_n * stride];
            self.host_kv
                .dequantize_keys_f32(0, calib_n, &mut host_f32)?;
            let dev_f32 = cuda.alloc_from(&host_f32)?;
            self.calibrate_on_device_keys(cuda, &dev_f32, calib_n)?;
            // Quantize the already-uploaded prefix immediately.
            self.quantize_device_keys(cuda, &dev_f32, 0, calib_n)?;
            cuda.synchronize()?;
            if history_len > calib_n {
                self.quantize_host_range(cuda, calib_n, history_len)?;
            }
            return Ok(());
        }
        if self.quantized_len < history_len {
            let start = self.quantized_len;
            self.quantize_host_range(cuda, start, history_len)?;
        }
        Ok(())
    }

    fn quantize_host_range(
        &mut self,
        cuda: &Cuda,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<(), DeviceError> {
        if start_pos >= end_pos {
            return Ok(());
        }
        let stride = self.kv_stride;
        let max_chunk = (end_pos - start_pos).min(LAZY_QUANT_CHUNK_ROWS);
        let mut host_f32 = vec![0.0f32; max_chunk * stride];
        let dev_f32 = cuda.alloc_f32(max_chunk * stride)?;
        let mut pos = start_pos;
        while pos < end_pos {
            let take = (end_pos - pos).min(max_chunk);
            self.host_kv
                .dequantize_keys_f32(pos, take, &mut host_f32[..take * stride])?;
            dev_f32.upload_f32_at(cuda, 0, &host_f32[..take * stride])?;
            self.quantize_device_keys(cuda, &dev_f32, pos, take)?;
            cuda.synchronize()?;
            pos += take;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shared model-wide SpeCache scratch, staging, and prefill tiles
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct PendingD2h {
    kv_index: usize,
    layer_id: usize,
    pos: usize,
}

pub(super) struct SpecacheShared {
    tile_rows: usize,
    window_cap: usize,
    max_slot_stride: usize,
    max_miss_rows: usize,
    max_kv_stride: usize,
    max_blocks_per_row: usize,
    qsa_batch_slot_stride: usize,
    score_scratch: Option<DeviceBuffer>,
    dev_topk_pos: DeviceBuffer,
    dev_slot_table: DeviceBuffer,
    identity_slot_table: DeviceBuffer,
    dev_qsa_batch_slots: Option<DeviceBuffer>,
    dev_miss_desc: DeviceBuffer,
    dev_miss_kv: ExactKvDev,
    prefill_tiles: [ExactKvDev; 2],
    d2h_dev: ExactKvDev,
    pinned_topk_pos: PinnedBuffer,
    pinned_slot_table: PinnedBuffer,
    pinned_qsa_batch_slots: Option<PinnedBuffer>,
    pinned_miss_desc: PinnedBuffer,
    pinned_miss_kv: ExactKvPinned,
    pinned_prefill_tiles: [ExactKvPinned; 2],
    d2h_pinned: ExactKvPinned,
    topk_done: StreamEvent,
    d2h_done: StreamEvent,
    miss_h2d_done: StreamEvent,
    miss_h2d_in_flight: bool,
    tile_h2d_done: [StreamEvent; 2],
    tile_pinned_in_flight: [bool; 2],
    pending_d2h: Vec<PendingD2h>,
    miss_entries: Vec<(usize, usize, usize)>,
    qsa_pos_host: Vec<i32>,
}

impl SpecacheShared {
    pub(super) fn new(
        cuda: &Cuda,
        dims: &SpecacheModelDims,
        kv_type: DeviceKvType,
        context: usize,
        opts: &DeviceSpecacheOptions,
    ) -> Result<Self, DeviceError> {
        let overflow = || shape("specache shared", "allocation size overflows usize");
        let window_cap = opts.sinks.saturating_add(opts.recent).min(context).max(1);
        let qsa_cap = dims.max_qsa_selected.min(context);
        let max_middle = context.saturating_sub(opts.sinks.saturating_add(opts.recent));
        let score_scratch_len = if dims.has_non_qsa {
            specache_score_scratch_bytes(dims.max_n_head, dims.max_kv_heads, max_middle, opts.top_k)
        } else {
            0
        };
        let tile_rows = SPECACHE_PREFILL_TILE_ROWS.min(context).max(1);
        let max_slot_stride = opts
            .sinks
            .saturating_add(opts.top_k)
            .saturating_add(opts.recent)
            .max(window_cap)
            .max(qsa_cap);
        let max_miss_rows = dims
            .max_kv_heads
            .checked_mul(opts.top_k.max(window_cap).max(qsa_cap))
            .ok_or_else(overflow)?;

        let topk_len = dims
            .max_kv_heads
            .checked_mul(opts.top_k)
            .ok_or_else(overflow)?
            .max(qsa_cap);
        let slot_table_len = dims
            .max_kv_heads
            .checked_mul(max_slot_stride)
            .ok_or_else(overflow)?;
        let id_slot_len = dims
            .max_kv_heads
            .checked_mul(window_cap)
            .ok_or_else(overflow)?;
        let miss_desc_len = max_miss_rows.checked_mul(2).ok_or_else(overflow)?;
        let qsa_batch_slot_stride = if qsa_cap > 0 {
            qsa_cap.saturating_add(1)
        } else {
            0
        };
        let qsa_batch_slots_len = QSA_PREFILL_BATCH_SLOTS
            .checked_mul(qsa_batch_slot_stride)
            .ok_or_else(overflow)?;

        let score_scratch = (score_scratch_len > 0)
            .then(|| cuda.alloc_u8(score_scratch_len))
            .transpose()?;
        let dev_topk_pos = cuda.alloc_i32(topk_len)?;
        let dev_slot_table = cuda.alloc_i32(slot_table_len)?;
        let identity_slot_table = cuda.alloc_i32(id_slot_len)?;
        let dev_qsa_batch_slots = (qsa_batch_slots_len > 0)
            .then(|| cuda.alloc_i32(qsa_batch_slots_len))
            .transpose()?;
        let mut id_host = vec![0i32; id_slot_len];
        for kv_h in 0..dims.max_kv_heads {
            let base = kv_h * window_cap;
            for i in 0..window_cap {
                id_host[base + i] = i as i32;
            }
        }
        identity_slot_table.upload_i32(cuda, &id_host)?;

        let dev_miss_desc = cuda.alloc_i32(miss_desc_len)?;
        let dev_miss_kv = ExactKvDev::alloc(cuda, kv_type, max_miss_rows, dims.max_head_dim)?;
        let prefill_tiles = [
            ExactKvDev::alloc(cuda, kv_type, tile_rows, dims.max_kv_stride)?,
            ExactKvDev::alloc(cuda, kv_type, tile_rows, dims.max_kv_stride)?,
        ];
        let d2h_dev = ExactKvDev::alloc(cuda, kv_type, dims.layer_count, dims.max_kv_stride)?;

        let pinned_topk_pos = PinnedBuffer::new(cuda, topk_len)?;
        let pinned_slot_table = PinnedBuffer::new(cuda, slot_table_len)?;
        let pinned_qsa_batch_slots = (qsa_batch_slots_len > 0)
            .then(|| PinnedBuffer::new(cuda, qsa_batch_slots_len))
            .transpose()?;
        let pinned_miss_desc = PinnedBuffer::new(cuda, miss_desc_len)?;
        let pinned_miss_kv = ExactKvPinned::alloc(cuda, kv_type, max_miss_rows, dims.max_head_dim)?;
        let pinned_prefill_tiles = [
            ExactKvPinned::alloc(cuda, kv_type, tile_rows, dims.max_kv_stride)?,
            ExactKvPinned::alloc(cuda, kv_type, tile_rows, dims.max_kv_stride)?,
        ];
        let d2h_pinned = ExactKvPinned::alloc(cuda, kv_type, dims.layer_count, dims.max_kv_stride)?;

        Ok(Self {
            tile_rows,
            window_cap,
            max_slot_stride,
            max_miss_rows,
            max_kv_stride: dims.max_kv_stride,
            max_blocks_per_row: scale_blocks_per_elems(kv_type, dims.max_kv_stride),
            qsa_batch_slot_stride,
            score_scratch,
            dev_topk_pos,
            dev_slot_table,
            identity_slot_table,
            dev_qsa_batch_slots,
            dev_miss_desc,
            dev_miss_kv,
            prefill_tiles,
            d2h_dev,
            pinned_topk_pos,
            pinned_slot_table,
            pinned_qsa_batch_slots,
            pinned_miss_desc,
            pinned_miss_kv,
            pinned_prefill_tiles,
            d2h_pinned,
            topk_done: StreamEvent::new(cuda)?,
            d2h_done: StreamEvent::new(cuda)?,
            miss_h2d_done: StreamEvent::new(cuda)?,
            miss_h2d_in_flight: false,
            tile_h2d_done: [StreamEvent::new(cuda)?, StreamEvent::new(cuda)?],
            tile_pinned_in_flight: [false, false],
            pending_d2h: Vec::with_capacity(dims.layer_count),
            miss_entries: Vec::with_capacity(max_miss_rows),
            qsa_pos_host: Vec::with_capacity(qsa_cap),
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        self.score_scratch
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len)
            + self.dev_topk_pos.byte_len()
            + self.dev_slot_table.byte_len()
            + self.identity_slot_table.byte_len()
            + self
                .dev_qsa_batch_slots
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.dev_miss_desc.byte_len()
            + self.dev_miss_kv.byte_len()
            + self.prefill_tiles[0].byte_len()
            + self.prefill_tiles[1].byte_len()
            + self.d2h_dev.byte_len()
    }

    pub(super) fn wait_miss_h2d(&mut self) -> Result<(), DeviceError> {
        if self.miss_h2d_in_flight {
            self.miss_h2d_done.synchronize()?;
            self.miss_h2d_in_flight = false;
        }
        Ok(())
    }

    fn wait_tile_pinned(&mut self, buf_idx: usize) -> Result<(), DeviceError> {
        if self.tile_pinned_in_flight[buf_idx] {
            self.tile_h2d_done[buf_idx].synchronize()?;
            self.tile_pinned_in_flight[buf_idx] = false;
        }
        Ok(())
    }

    /// Discards pending D2H writes after synchronizing the in-flight DMA event
    /// so `d2h_pinned` is idle before reset.
    pub(super) fn discard_pending_d2h(&mut self) -> Result<(), DeviceError> {
        if !self.pending_d2h.is_empty() {
            self.d2h_done.synchronize()?;
            self.pending_d2h.clear();
        }
        self.wait_miss_h2d()?;
        self.wait_tile_pinned(0)?;
        self.wait_tile_pinned(1)?;
        Ok(())
    }
}

/// Drains any pending asynchronous single-token D2H mirrors from `d2h_pinned`
/// into each SpeCache layer's Tier-1 paged host KV.
pub(super) fn flush_pending_d2h_all(
    kv: &mut [Option<DeviceKv>],
    shared: &mut SpecacheShared,
) -> Result<(), DeviceError> {
    if shared.pending_d2h.is_empty() {
        return Ok(());
    }
    shared.d2h_done.synchronize()?;
    let max_stride = shared.max_kv_stride;
    let max_bpr = shared.max_blocks_per_row;
    for entry in shared.pending_d2h.drain(..) {
        if let Some(Some(cache)) = kv.get_mut(entry.kv_index)
            && let DeviceKvStorage::Specache(sc) = &mut cache.storage
        {
            sc.host_kv.write_rows_from_pinned(
                entry.pos,
                1,
                &shared.d2h_pinned,
                entry.layer_id * max_stride,
                entry.layer_id * max_bpr,
            )?;
        }
    }
    Ok(())
}

/// Gathers `(kv_h, vram_slot, token_pos)` entries from `layer.host_kv` into
/// `shared`'s reusable pinned buffers, uploads them, and runs
/// `specache_scatter_misses` into `layer.exact_cache`.
fn scatter_entries_from_host(
    cuda: &Cuda,
    shared: &mut SpecacheShared,
    layer: &mut SpecacheLayer,
    entries: &[(usize, usize, usize)],
) -> Result<(), DeviceError> {
    if entries.is_empty() {
        return Ok(());
    }
    let hd = layer.head_dim;
    let hb = layer.head_blocks;
    let max_batch = shared.max_miss_rows;
    for chunk in entries.chunks(max_batch) {
        shared.wait_miss_h2d()?;
        let n = chunk.len();
        {
            let desc = shared.pinned_miss_desc.as_i32_mut_slice();
            for (i, &(kv_h, slot, _)) in chunk.iter().enumerate() {
                desc[i * 2] = kv_h as i32;
                desc[i * 2 + 1] = slot as i32;
            }
        }
        layer
            .host_kv
            .gather_head_rows_into_pinned(chunk, &mut shared.pinned_miss_kv)?;
        shared
            .dev_miss_desc
            .upload_i32_from_pinned_at(cuda, &shared.pinned_miss_desc, 0, n * 2)?;
        let fetched_bytes =
            shared
                .pinned_miss_kv
                .upload_to_dev(cuda, &shared.dev_miss_kv, n * hd, n * hb)?;
        layer.stats.bytes_fetched_h2d += fetched_bytes as u64;
        shared.miss_h2d_done.record(cuda)?;
        shared.miss_h2d_in_flight = true;
        specache_scatter_misses(
            cuda,
            shared.dev_miss_kv.as_view(),
            layer.exact_cache.as_view_mut(),
            &shared.dev_miss_desc,
            n,
            layer.kv_heads,
            layer.total_slots,
            hd,
        )?;
    }
    Ok(())
}

/// Seeds VRAM exact cache slots for all KV heads across `positions`, mapping
/// each `pos` to its sink (`0..S`) or recent-ring (`S..S+W`) slot.
fn seed_vram_window_positions(
    cuda: &Cuda,
    shared: &mut SpecacheShared,
    layer: &mut SpecacheLayer,
    pos_start: usize,
    pos_end: usize,
) -> Result<(), DeviceError> {
    if pos_start >= pos_end {
        return Ok(());
    }
    let mut entries = std::mem::take(&mut shared.miss_entries);
    entries.clear();
    for pos in pos_start..pos_end {
        let slot = layer.slot_for_pos(pos);
        for kv_h in 0..layer.kv_heads {
            entries.push((kv_h, slot, pos));
        }
    }
    let res = scatter_entries_from_host(cuda, shared, layer, &entries);
    shared.miss_entries = entries;
    res
}

/// Rewinds every SpeCache layer to `new_pos`, invalidating hot-cache slots
/// `>= new_pos` and restoring VRAM recent-ring positions `[max(S, new_pos-W)..new_pos)`
/// from intact Tier-1 host KV.
pub(super) fn rewind_specache_layers(
    cuda: &Cuda,
    kv: &mut [Option<DeviceKv>],
    shared: &mut SpecacheShared,
    new_pos: usize,
) -> Result<(), DeviceError> {
    flush_pending_d2h_all(kv, shared)?;
    for slot in kv.iter_mut().flatten() {
        let DeviceKvStorage::Specache(sc) = &mut slot.storage else {
            continue;
        };
        if new_pos == 0 {
            sc.reset();
            continue;
        }
        sc.len = new_pos;
        if sc.calibrate_channels && new_pos < sc.calib_end {
            sc.calibrated = false;
            sc.calib_end = 0;
            sc.quantized_len = 0;
        } else {
            sc.quantized_len = sc.quantized_len.min(new_pos);
        }
        for hc in &mut sc.hot_caches {
            hc.invalidate_from(new_pos);
        }
        // Sinks `[0..min(S, new_pos))` are never overwritten after initial write,
        // while the recent ring `[S..S+W)` may have wrapped over tokens `< new_pos`.
        let recent_start = new_pos.saturating_sub(sc.recent).max(sc.sinks);
        if recent_start < new_pos {
            seed_vram_window_positions(cuda, shared, sc, recent_start, new_pos)?;
        }
    }
    shared.wait_miss_h2d()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Single-token decode path
// ---------------------------------------------------------------------------

impl SpecacheLayer {
    /// Queues an async D2H copy from `shared.d2h_dev` (already populated by
    /// the fused `specache_append_kv_with_mirror` kernel) into
    /// `shared.d2h_pinned` for draining into `host_kv`.
    pub(super) fn queue_mirror_d2h_async(
        &self,
        cuda: &Cuda,
        shared: &mut SpecacheShared,
        pos: usize,
    ) -> Result<(), DeviceError> {
        let row_off = self.layer_id * shared.max_kv_stride;
        let scale_off = self.layer_id * shared.max_blocks_per_row;
        shared.d2h_pinned.download_from_dev_at(
            cuda,
            &shared.d2h_dev,
            row_off,
            scale_off,
            row_off,
            scale_off,
            self.kv_stride,
            self.blocks_per_row,
        )?;
        shared.d2h_done.record(cuda)?;
        shared.pending_d2h.push(PendingD2h {
            kv_index: self.kv_index,
            layer_id: self.layer_id,
            pos,
        });
        Ok(())
    }

    /// Converts `(k_normed, v_source)` at `pos` into `shared.d2h_dev` and queues
    /// an async D2H copy into `shared.d2h_pinned` for draining into `host_kv`.
    pub(super) fn mirror_decode_kv_async(
        &self,
        cuda: &Cuda,
        shared: &mut SpecacheShared,
        k_normed: &DeviceBuffer,
        v_source: &DeviceBuffer,
        pos: usize,
    ) -> Result<(), DeviceError> {
        let kv_stride = self.kv_stride;
        let row_off = self.layer_id * shared.max_kv_stride;
        let scale_off = self.layer_id * shared.max_blocks_per_row;
        match &mut shared.d2h_dev {
            ExactKvDev::F16 { k, v } => {
                let mut k_row = k.view(row_off, kv_stride)?;
                let mut v_row = v.view(row_off, kv_stride)?;
                store_kv_pairs_f16(
                    cuda, &mut k_row, &mut v_row, k_normed, v_source, 0, kv_stride,
                )?;
            }
            ExactKvDev::Q8 {
                k,
                k_scales,
                v,
                v_scales,
            } => {
                let mut k_row = k.view(row_off, kv_stride)?;
                let mut ks_row = k_scales.view(scale_off, self.blocks_per_row)?;
                let mut v_row = v.view(row_off, kv_stride)?;
                let mut vs_row = v_scales.view(scale_off, self.blocks_per_row)?;
                store_kv_pairs_q8_row_broadcast(
                    cuda,
                    &mut k_row,
                    &mut ks_row,
                    &mut v_row,
                    &mut vs_row,
                    k_normed,
                    v_source,
                    0,
                    kv_stride,
                    self.blocks_per_row,
                )?;
            }
            ExactKvDev::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
            } => {
                let mut k_row = k.view(row_off / 2, kv_stride / 2)?;
                let mut ks_row = k_scales.view(scale_off, self.blocks_per_row)?;
                let mut v_row = v.view(row_off / 2, kv_stride / 2)?;
                let mut vs_row = v_scales.view(scale_off, self.blocks_per_row)?;
                store_kv_pairs_fp4(
                    cuda,
                    &mut k_row,
                    &mut ks_row,
                    &mut v_row,
                    &mut vs_row,
                    k_normed,
                    v_source,
                    None,
                    0,
                    self.kv_heads,
                    self.head_dim,
                    kv_stride,
                )?;
            }
        }
        shared.d2h_pinned.download_from_dev_at(
            cuda,
            &shared.d2h_dev,
            row_off,
            scale_off,
            row_off,
            scale_off,
            kv_stride,
            self.blocks_per_row,
        )?;
        shared.d2h_done.record(cuda)?;
        shared.pending_d2h.push(PendingD2h {
            kv_index: self.kv_index,
            layer_id: self.layer_id,
            pos,
        });
        Ok(())
    }

    /// Writes `(k_normed, v_source)` at `pos` into `exact_cache[write_slot]`
    /// and mirrors it asynchronously into `host_kv` using a single fused kernel
    /// whenever the dtype block layout aligns per head.
    fn append_and_mirror_decode_slot(
        &mut self,
        cuda: &Cuda,
        shared: &mut SpecacheShared,
        k_normed: &DeviceBuffer,
        v_source: &DeviceBuffer,
        pos: usize,
        write_slot: usize,
    ) -> Result<(), DeviceError> {
        let kv_heads = self.kv_heads;
        let head_dim = self.head_dim;
        let can_fuse_mirror = match &shared.d2h_dev {
            ExactKvDev::F16 { .. } => true,
            ExactKvDev::Q8 { .. } => {
                head_dim.is_multiple_of(32) && self.blocks_per_row == kv_heads * (head_dim / 32)
            }
            ExactKvDev::Fp4 { .. } => {
                head_dim.is_multiple_of(16) && self.blocks_per_row == kv_heads * (head_dim / 16)
            }
        };
        if can_fuse_mirror {
            let row_off = self.layer_id * shared.max_kv_stride;
            let scale_off = self.layer_id * shared.max_blocks_per_row;
            match &mut shared.d2h_dev {
                ExactKvDev::F16 { k, v } => {
                    let mut k_row = k.view(row_off, self.kv_stride)?;
                    let mut v_row = v.view(row_off, self.kv_stride)?;
                    specache_append_kv_with_mirror(
                        cuda,
                        k_normed,
                        v_source,
                        self.exact_cache.as_view_mut(),
                        Some(SpecacheKvCacheMut::F16 {
                            k: &mut k_row,
                            v: &mut v_row,
                        }),
                        None,
                        write_slot,
                        kv_heads,
                        self.total_slots,
                        head_dim,
                    )?;
                }
                ExactKvDev::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                } => {
                    let mut k_row = k.view(row_off, self.kv_stride)?;
                    let mut ks_row = k_scales.view(scale_off, self.blocks_per_row)?;
                    let mut v_row = v.view(row_off, self.kv_stride)?;
                    let mut vs_row = v_scales.view(scale_off, self.blocks_per_row)?;
                    specache_append_kv_with_mirror(
                        cuda,
                        k_normed,
                        v_source,
                        self.exact_cache.as_view_mut(),
                        Some(SpecacheKvCacheMut::Q8 {
                            k_q8: &mut k_row,
                            k_scales: &mut ks_row,
                            v_q8: &mut v_row,
                            v_scales: &mut vs_row,
                        }),
                        None,
                        write_slot,
                        kv_heads,
                        self.total_slots,
                        head_dim,
                    )?;
                }
                ExactKvDev::Fp4 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                } => {
                    let mut k_row = k.view(row_off / 2, self.kv_stride / 2)?;
                    let mut ks_row = k_scales.view(scale_off, self.blocks_per_row)?;
                    let mut v_row = v.view(row_off / 2, self.kv_stride / 2)?;
                    let mut vs_row = v_scales.view(scale_off, self.blocks_per_row)?;
                    specache_append_kv_with_mirror(
                        cuda,
                        k_normed,
                        v_source,
                        self.exact_cache.as_view_mut(),
                        Some(SpecacheKvCacheMut::Fp4 {
                            k_fp4: &mut k_row,
                            k_scales: &mut ks_row,
                            v_fp4: &mut v_row,
                            v_scales: &mut vs_row,
                        }),
                        None,
                        write_slot,
                        kv_heads,
                        self.total_slots,
                        head_dim,
                    )?;
                }
            }
            self.queue_mirror_d2h_async(cuda, shared, pos)?;
        } else {
            specache_append_kv(
                cuda,
                k_normed,
                v_source,
                self.exact_cache.as_view_mut(),
                None,
                write_slot,
                kv_heads,
                self.total_slots,
                head_dim,
            )?;
            self.mirror_decode_kv_async(cuda, shared, k_normed, v_source, pos)?;
        }
        Ok(())
    }

    /// Directly populates `exact_cache` slots `[start_pos..start_pos + n)` on
    /// GPU and registers them in the identity-mapped QSA hot cache.
    pub(super) fn seed_qsa_identity_prefill(
        &mut self,
        cuda: &Cuda,
        k_normed: &DeviceBuffer,
        v: &DeviceBuffer,
        start_pos: usize,
        n: usize,
    ) -> Result<(), DeviceError> {
        debug_assert!(self.identity_mapped && start_pos + n <= self.total_slots);
        specache_append_kv_rows(
            cuda,
            k_normed,
            v,
            self.exact_cache.as_view_mut(),
            start_pos,
            n,
            self.kv_heads,
            self.total_slots,
            self.head_dim,
        )?;
        self.hot_caches[0].record_identity_range(start_pos, start_pos + n);
        Ok(())
    }

    /// True when the exact cache can execute through the Split-K GQA
    /// head-major `softmax.cu` kernel (`F16` / `Q8` with 32-aligned `head_dim`).
    pub(super) fn supports_fast_head_major(&self) -> bool {
        matches!(
            self.exact_cache.as_view(),
            SpecacheKvCache::F16 { .. } | SpecacheKvCache::Q8 { .. }
        ) && self.head_dim.is_multiple_of(32)
    }

    /// True when [`Self::decode_qsa_attention`] can also fuse the output gate
    /// and Q8 activation quantization epilogue directly into the attention
    /// kernel.
    pub(super) fn supports_fast_epilogue(&self) -> bool {
        self.supports_fast_head_major()
            && crate::supports_fused_out_gate_quant(self.head_dim, self.head_dim)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_qsa_fast_head_major(
        &self,
        cuda: &Cuda,
        q: &DeviceBuffer,
        q_offset: usize,
        out: &mut DeviceBuffer,
        out_offset: usize,
        splits: &mut crate::AttentionSplits,
        pos_start: (usize, usize),
        n_head: usize,
        scale: f32,
        softcap: f32,
        epilogue: Option<crate::AttentionOutEpilogue<'_>>,
        selected_pos: Option<crate::SelectedRows<'_>>,
    ) -> Result<(), DeviceError> {
        let (kf16, vf16, kq8, vq8, ksc, vsc, use_q8) = match self.exact_cache.as_view() {
            SpecacheKvCache::F16 { k, v } => (Some(k), Some(v), None, None, None, None, false),
            SpecacheKvCache::Q8 {
                k_q8,
                k_scales,
                v_q8,
                v_scales,
            } => (
                None,
                None,
                Some(k_q8),
                Some(v_q8),
                Some(k_scales),
                Some(v_scales),
                true,
            ),
            SpecacheKvCache::Fp4 { .. } => {
                unreachable!("supports_fast_head_major excludes FP4")
            }
        };
        crate::attention_decode_head_major_mixed(
            cuda,
            q,
            q_offset,
            out,
            out_offset,
            splits,
            kf16,
            vf16,
            kq8,
            vq8,
            ksc,
            vsc,
            use_q8,
            pos_start,
            self.head_dim,
            n_head,
            self.kv_heads,
            self.total_slots,
            scale,
            softcap,
            epilogue,
            selected_pos,
        )?;
        Ok(())
    }

    /// Runs QSA decode store + attention on a SpeCache layer.
    ///
    /// While `pos < total_slots` and identity-mapped, every token sits directly
    /// at `slot == pos` in VRAM so decode avoids D2H selection download, CPU
    /// hot-cache lookup, and H2D slot upload completely. Past `total_slots`,
    /// resolves through a single shared O(1) `HeadHotCache` and fused KV mirror.
    /// Returns `true` when `epilogue` was fused into the attention kernel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_qsa_attention(
        &mut self,
        cuda: &Cuda,
        shared: &mut SpecacheShared,
        q_normed: &DeviceBuffer,
        k_normed: &DeviceBuffer,
        v_source: &DeviceBuffer,
        attn_out: &mut DeviceBuffer,
        splits: &mut crate::AttentionSplits,
        epilogue: Option<crate::AttentionOutEpilogue<'_>>,
        selected_dev: Option<(&DeviceBuffer, usize)>,
        owns_kv: bool,
        pos: usize,
        n_head: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<bool, DeviceError> {
        let kv_heads = self.kv_heads;
        let head_dim = self.head_dim;
        let fast = self.supports_fast_head_major();
        let fused_epilogue = fast && epilogue.is_some() && self.supports_fast_epilogue();
        let active_epilogue = if fused_epilogue { epilogue } else { None };

        // Fast zero-sync GPU path when every token `0..=pos` fits identity-mapped in VRAM.
        if self.identity_mapped && pos < self.total_slots {
            if owns_kv {
                self.append_and_mirror_decode_slot(cuda, shared, k_normed, v_source, pos, pos)?;
                self.hot_caches[0].record_identity_range(pos, pos + 1);
                self.len = pos + 1;
            }
            if fast {
                match selected_dev {
                    None => self.attend_qsa_fast_head_major(
                        cuda,
                        q_normed,
                        0,
                        attn_out,
                        0,
                        splits,
                        (pos, 0),
                        n_head,
                        scale,
                        softcap,
                        active_epilogue,
                        None,
                    )?,
                    Some((dev_pos, len)) => self.attend_qsa_fast_head_major(
                        cuda,
                        q_normed,
                        0,
                        attn_out,
                        0,
                        splits,
                        (len - 1, 0),
                        n_head,
                        scale,
                        softcap,
                        active_epilogue,
                        Some(crate::SelectedRows {
                            positions: dev_pos,
                            rows: 1,
                            stride: 0,
                            dev_sel: None,
                        }),
                    )?,
                }
                return Ok(fused_epilogue);
            }
            match selected_dev {
                None => specache_attend_gathered_with_mode(
                    cuda,
                    q_normed,
                    self.exact_cache.as_view(),
                    None,
                    None,
                    attn_out,
                    1,
                    n_head,
                    kv_heads,
                    head_dim,
                    self.total_slots,
                    0,
                    pos + 1,
                    SpecacheSlotMode::IdentityPrefix,
                    scale,
                    softcap,
                )?,
                Some((dev_pos, len)) => specache_attend_gathered_with_mode(
                    cuda,
                    q_normed,
                    self.exact_cache.as_view(),
                    Some(dev_pos),
                    None,
                    attn_out,
                    1,
                    n_head,
                    kv_heads,
                    head_dim,
                    self.total_slots,
                    len,
                    len,
                    SpecacheSlotMode::SharedRow,
                    scale,
                    softcap,
                )?,
            }
            return Ok(false);
        }

        // Transition out of identity mode: resolve via shared O(1) CLOCK/LRU cache.
        self.identity_mapped = false;
        let mut qsa_pos = std::mem::take(&mut shared.qsa_pos_host);
        qsa_pos.clear();
        let res = (|| -> Result<bool, DeviceError> {
            match selected_dev {
                None => {
                    qsa_pos.extend(0..=(pos as i32));
                }
                Some((dev_pos, len)) => {
                    qsa_pos.resize(len, 0);
                    dev_pos.download_i32_prefix(cuda, &mut qsa_pos)?;
                }
            }
            let attended_len = qsa_pos.len();
            if attended_len == 0 {
                return Err(shape("qsa", "selected_positions must be non-empty"));
            }
            if attended_len > self.total_slots {
                return Err(shape(
                    "qsa",
                    format!(
                        "selected_len ({attended_len}) exceeds SpeCache hot slots ({})",
                        self.total_slots
                    ),
                ));
            }
            shared.wait_miss_h2d()?;
            let hc = &mut self.hot_caches[0];
            hc.advance_epoch();
            if owns_kv {
                let write_slot = hc.claim_slot(pos)?;
                self.append_and_mirror_decode_slot(
                    cuda, shared, k_normed, v_source, pos, write_slot,
                )?;
                self.len = pos + 1;
            }

            let mut miss_entries = std::mem::take(&mut shared.miss_entries);
            miss_entries.clear();
            {
                let hc = &mut self.hot_caches[0];
                let slot_tbl = shared.pinned_slot_table.as_i32_mut_slice();
                let dst_row = &mut slot_tbl[..attended_len];
                for (j, &pos_i32) in qsa_pos.iter().enumerate() {
                    if pos_i32 >= 0
                        && let Some(slot) = hc.lookup_and_pin(pos_i32 as usize)
                    {
                        dst_row[j] = slot as i32;
                        self.stats.lru_hits += kv_heads as u64;
                    } else {
                        dst_row[j] = -1;
                    }
                }
                for (j, &pos_i32) in qsa_pos.iter().enumerate() {
                    if dst_row[j] >= 0 || pos_i32 < 0 {
                        continue;
                    }
                    let tok_pos = pos_i32 as usize;
                    let slot = hc.claim_slot(tok_pos)?;
                    dst_row[j] = slot as i32;
                    self.stats.lru_misses += kv_heads as u64;
                    for kv_h in 0..kv_heads {
                        miss_entries.push((kv_h, slot, tok_pos));
                    }
                }
            }

            let scatter_res = scatter_entries_from_host(cuda, shared, self, &miss_entries);
            shared.miss_entries = miss_entries;
            scatter_res?;

            shared.dev_slot_table.upload_i32_from_pinned_at(
                cuda,
                &shared.pinned_slot_table,
                0,
                attended_len,
            )?;
            shared.miss_h2d_done.record(cuda)?;
            shared.miss_h2d_in_flight = true;

            if fast {
                self.attend_qsa_fast_head_major(
                    cuda,
                    q_normed,
                    0,
                    attn_out,
                    0,
                    splits,
                    (attended_len - 1, 0),
                    n_head,
                    scale,
                    softcap,
                    active_epilogue,
                    Some(crate::SelectedRows {
                        positions: &shared.dev_slot_table,
                        rows: 1,
                        stride: 0,
                        dev_sel: None,
                    }),
                )?;
                Ok(fused_epilogue)
            } else {
                specache_attend_gathered_with_mode(
                    cuda,
                    q_normed,
                    self.exact_cache.as_view(),
                    Some(&shared.dev_slot_table),
                    None,
                    attn_out,
                    1,
                    n_head,
                    kv_heads,
                    head_dim,
                    self.total_slots,
                    attended_len,
                    attended_len,
                    SpecacheSlotMode::SharedRow,
                    scale,
                    softcap,
                )?;
                Ok(false)
            }
        })();
        shared.qsa_pos_host = qsa_pos;
        res
    }

    /// Runs batched QSA sparse prefill attention for `rows` queries starting at
    /// `row_offset` inside `(q_normed, attn_out)`.
    ///
    /// When `identity_mapped` holds, launches a single GPU kernel reading
    /// `selected_dev` directly (zero D2H/CPU/H2D). Otherwise downloads
    /// `selected_dev` once per tile and packs consecutive queries whose union
    /// fits in `total_slots` into deduplicated miss scatters and batched
    /// `grid=(n_head, sub_rows)` attention launches.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_qsa_selected_batch(
        &mut self,
        cuda: &Cuda,
        shared: &mut SpecacheShared,
        q_normed: &DeviceBuffer,
        attn_out: &mut DeviceBuffer,
        splits: &mut crate::AttentionSplits,
        selected_dev: &DeviceBuffer,
        sel_host: &mut [i32],
        row_offset: usize,
        rows: usize,
        stride: usize,
        q_dim: usize,
        n_head: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<(), DeviceError> {
        let kv_heads = self.kv_heads;
        let head_dim = self.head_dim;
        let fast = self.supports_fast_head_major();

        // Regime A: all KV positions sit at `slot == pos` in VRAM.
        if self.identity_mapped {
            if fast {
                return self.attend_qsa_fast_head_major(
                    cuda,
                    q_normed,
                    row_offset * q_dim,
                    attn_out,
                    row_offset * q_dim,
                    splits,
                    (0, 0),
                    n_head,
                    scale,
                    softcap,
                    None,
                    Some(crate::SelectedRows {
                        positions: selected_dev,
                        rows,
                        stride,
                        dev_sel: None,
                    }),
                );
            }
            let q_tile = q_normed.view(row_offset * q_dim, rows * q_dim)?;
            let mut out_tile = attn_out.view(row_offset * q_dim, rows * q_dim)?;
            return specache_attend_gathered_with_mode(
                cuda,
                &q_tile,
                self.exact_cache.as_view(),
                Some(selected_dev),
                None,
                &mut out_tile,
                rows,
                n_head,
                kv_heads,
                head_dim,
                self.total_slots,
                stride,
                0,
                SpecacheSlotMode::PackedQsaRows,
                scale,
                softcap,
            )
            .map_err(DeviceError::from);
        }

        // Regime B: download tile selection once, pack sub-batches into VRAM hot cache.
        selected_dev.download_i32_prefix(cuda, &mut sel_host[..rows * stride])?;
        if stride > shared.qsa_batch_slot_stride {
            return Err(shape(
                "qsa",
                format!(
                    "QSA selection stride ({stride}) exceeds batch slot stride ({})",
                    shared.qsa_batch_slot_stride
                ),
            ));
        }
        let max_batch_rows = QSA_PREFILL_BATCH_SLOTS;
        let mut cursor = 0usize;
        while cursor < rows {
            shared.wait_miss_h2d()?;
            let batch_start = cursor;
            let mut sub_rows = 0usize;
            let mut pinned_in_epoch = 0usize;
            let mut miss_entries = std::mem::take(&mut shared.miss_entries);
            miss_entries.clear();

            {
                let hc = &mut self.hot_caches[0];
                hc.advance_epoch();
                let batch_tbl = shared
                    .pinned_qsa_batch_slots
                    .as_mut()
                    .ok_or_else(|| shape("qsa", "missing pinned_qsa_batch_slots"))?
                    .as_i32_mut_slice();
                while cursor < rows && sub_rows < max_batch_rows {
                    let row_slice = &sel_host[cursor * stride..(cursor + 1) * stride];
                    let row_len = row_slice[0] as usize;
                    if row_len == 0 || row_len > self.total_slots {
                        shared.miss_entries = miss_entries;
                        return Err(shape(
                            "qsa",
                            format!(
                                "selected_len ({row_len}) out of range 1..={}",
                                self.total_slots
                            ),
                        ));
                    }
                    let positions = &row_slice[1..=row_len];
                    if sub_rows > 0 {
                        let mut extra_needed = 0usize;
                        for &pos_i32 in positions {
                            if pos_i32 >= 0 && !hc.is_pinned_pos(pos_i32 as usize) {
                                extra_needed += 1;
                            }
                        }
                        if pinned_in_epoch + extra_needed > self.total_slots {
                            break;
                        }
                    }

                    let dst_row = &mut batch_tbl[sub_rows * stride..(sub_rows + 1) * stride];
                    dst_row[0] = row_len as i32;
                    for (j, &pos_i32) in positions.iter().enumerate() {
                        if pos_i32 >= 0
                            && let Some((slot, newly_pinned)) =
                                hc.lookup_and_pin_counted(pos_i32 as usize)
                        {
                            dst_row[1 + j] = slot as i32;
                            pinned_in_epoch += usize::from(newly_pinned);
                            self.stats.lru_hits += kv_heads as u64;
                        } else {
                            dst_row[1 + j] = -1;
                        }
                    }
                    for (j, &pos_i32) in positions.iter().enumerate() {
                        if dst_row[1 + j] >= 0 || pos_i32 < 0 {
                            continue;
                        }
                        let tok_pos = pos_i32 as usize;
                        let slot = hc.claim_slot(tok_pos)?;
                        dst_row[1 + j] = slot as i32;
                        pinned_in_epoch += 1;
                        self.stats.lru_misses += kv_heads as u64;
                        for kv_h in 0..kv_heads {
                            miss_entries.push((kv_h, slot, tok_pos));
                        }
                    }
                    sub_rows += 1;
                    cursor += 1;
                }
            }

            let scatter_res = scatter_entries_from_host(cuda, shared, self, &miss_entries);
            shared.miss_entries = miss_entries;
            scatter_res?;

            let dev_batch = shared
                .dev_qsa_batch_slots
                .as_ref()
                .ok_or_else(|| shape("qsa", "missing dev_qsa_batch_slots"))?;
            let pinned_batch = shared
                .pinned_qsa_batch_slots
                .as_ref()
                .ok_or_else(|| shape("qsa", "missing pinned_qsa_batch_slots"))?;
            dev_batch.upload_i32_from_pinned_at(cuda, pinned_batch, 0, sub_rows * stride)?;
            shared.miss_h2d_done.record(cuda)?;
            shared.miss_h2d_in_flight = true;

            if fast {
                self.attend_qsa_fast_head_major(
                    cuda,
                    q_normed,
                    (row_offset + batch_start) * q_dim,
                    attn_out,
                    (row_offset + batch_start) * q_dim,
                    splits,
                    (0, 0),
                    n_head,
                    scale,
                    softcap,
                    None,
                    Some(crate::SelectedRows {
                        positions: dev_batch,
                        rows: sub_rows,
                        stride,
                        dev_sel: None,
                    }),
                )?;
            } else {
                let q_batch =
                    q_normed.view((row_offset + batch_start) * q_dim, sub_rows * q_dim)?;
                let mut out_batch =
                    attn_out.view((row_offset + batch_start) * q_dim, sub_rows * q_dim)?;
                specache_attend_gathered_with_mode(
                    cuda,
                    &q_batch,
                    self.exact_cache.as_view(),
                    Some(dev_batch),
                    None,
                    &mut out_batch,
                    sub_rows,
                    n_head,
                    kv_heads,
                    head_dim,
                    self.total_slots,
                    stride,
                    0,
                    SpecacheSlotMode::PackedQsaRows,
                    scale,
                    softcap,
                )?;
            }
        }
        Ok(())
    }

    /// Mirrors `n` prefill KV rows at `[start_pos .. start_pos + n)` into `host_kv`.
    pub(super) fn mirror_prefill_kv_to_host(
        &mut self,
        cuda: &Cuda,
        shared: &mut SpecacheShared,
        k_normed: &DeviceBuffer,
        v: &DeviceBuffer,
        start_pos: usize,
        n: usize,
    ) -> Result<(), DeviceError> {
        let tile_rows = shared.tile_rows;
        let kv_stride = self.kv_stride;
        let blocks_per_row = self.blocks_per_row;
        let mut off = 0usize;
        while off < n {
            let take = (n - off).min(tile_rows);
            shared.wait_tile_pinned(0)?;
            convert_chunk_to_tile(
                cuda,
                &mut shared.prefill_tiles[0],
                k_normed,
                v,
                off,
                take,
                self.kv_heads,
                self.head_dim,
                kv_stride,
                blocks_per_row,
            )?;
            shared.pinned_prefill_tiles[0].download_from_dev_at(
                cuda,
                &shared.prefill_tiles[0],
                0,
                0,
                0,
                0,
                take * kv_stride,
                take * blocks_per_row,
            )?;
            shared.tile_h2d_done[0].record(cuda)?;
            shared.tile_h2d_done[0].synchronize()?;
            self.host_kv.write_rows_from_pinned(
                start_pos + off,
                take,
                &shared.pinned_prefill_tiles[0],
                0,
                0,
            )?;
            off += take;
        }
        Ok(())
    }
}

/// Runs SpeCache decode store + attention for one layer at `pos`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_specache_decode_attention(
    cuda: &Cuda,
    shared: &mut SpecacheShared,
    layer: &mut SpecacheLayer,
    attention: &DeviceAttention,
    q_normed: &DeviceBuffer,
    k_normed: &DeviceBuffer,
    v_source: &DeviceBuffer,
    attn_out: &mut DeviceBuffer,
    pos: usize,
    n_head: usize,
    softcap: f32,
) -> Result<(), DeviceError> {
    let kv_heads = layer.kv_heads;
    let head_dim = layer.head_dim;

    if attention.owns_kv {
        let write_slot = layer.slot_for_pos(pos);
        layer.append_and_mirror_decode_slot(cuda, shared, k_normed, v_source, pos, write_slot)?;

        // 3. Proxy quantization (with lazy calibration if a tiny prompt crosses
        //    `sinks + recent` during decode).
        if !layer.calibrate_channels || layer.calibrated {
            if layer.quantized_len < pos {
                layer.lazy_calibrate_and_quantize_prefix(cuda, pos)?;
            }
            layer.quantize_device_keys(cuda, k_normed, pos, 1)?;
        } else if pos >= layer.window_cap() {
            layer.lazy_calibrate_and_quantize_prefix(cuda, pos)?;
            layer.quantize_device_keys(cuda, k_normed, pos, 1)?;
        }
        layer.len = pos + 1;
    }

    // 4. Attention: exact over `[0..=pos]` when within `sinks + recent`,
    //    else proxy Top-K + CLOCK/LRU miss fetch + gathered exact attention.
    let window_cap = layer.window_cap();
    if pos < window_cap {
        return specache_attend_gathered(
            cuda,
            q_normed,
            layer.exact_cache.as_view(),
            &shared.identity_slot_table,
            None,
            attn_out,
            n_head,
            kv_heads,
            head_dim,
            layer.total_slots,
            shared.window_cap,
            pos + 1,
            attention.scale,
            softcap,
        )
        .map_err(DeviceError::from);
    }

    let middle_start = layer.sinks;
    let middle_end = pos + 1 - layer.recent;
    let top_k = layer.top_k;
    layer.stats.proxy_steps += 1;

    let k_proxy = layer
        .k_proxy
        .as_ref()
        .ok_or_else(|| shape("specache", "missing k_proxy buffer"))?;
    let rms_opt = layer.rms_view()?;
    let score_scratch = shared
        .score_scratch
        .as_mut()
        .ok_or_else(|| shape("specache", "missing score_scratch buffer"))?;
    specache_score_proxy_topk(
        cuda,
        q_normed,
        rms_opt.as_deref(),
        k_proxy,
        &mut shared.dev_topk_pos,
        score_scratch,
        middle_start,
        middle_end,
        top_k,
        n_head,
        kv_heads,
        head_dim,
        layer.bits,
        attention.scale,
        softcap,
    )?;

    let topk_len = kv_heads * top_k;
    shared.dev_topk_pos.download_words_into_pinned_at(
        cuda,
        &mut shared.pinned_topk_pos,
        0,
        topk_len,
    )?;
    shared.topk_done.record(cuda)?;
    shared.topk_done.synchronize()?;
    // Previous stream-ordered H2D copies from `pinned_miss_*` / `pinned_slot_table`
    // finished ahead of `topk_done`.
    shared.miss_h2d_in_flight = false;

    let middle_actual = (middle_end - middle_start).min(top_k);
    let slot_stride = shared.max_slot_stride;
    let attended_len = layer.sinks + middle_actual + layer.recent;
    let hot_base = window_cap;

    let mut miss_entries = std::mem::take(&mut shared.miss_entries);
    miss_entries.clear();
    {
        let topk_host = shared.pinned_topk_pos.as_i32_slice();
        let slot_tbl = shared.pinned_slot_table.as_i32_mut_slice();
        for kv_h in 0..kv_heads {
            let hc = &mut layer.hot_caches[kv_h];
            hc.advance_epoch();
            let topk_row = &topk_host[kv_h * top_k..kv_h * top_k + middle_actual];
            let dst_row = &mut slot_tbl[kv_h * slot_stride..kv_h * slot_stride + attended_len];

            // Sinks `0..S`.
            for (i, slot) in dst_row[..layer.sinks].iter_mut().enumerate() {
                *slot = i as i32;
            }

            // Pass 1: resolve and epoch-pin all hits so misses in this step
            // cannot evict a hit from the same step.
            for (j, &pos_i32) in topk_row.iter().enumerate() {
                if pos_i32 >= 0
                    && let Some(local_slot) = hc.lookup_and_pin(pos_i32 as usize)
                {
                    dst_row[layer.sinks + j] = (hot_base + local_slot) as i32;
                    layer.stats.lru_hits += 1;
                } else {
                    dst_row[layer.sinks + j] = -1;
                }
            }

            // Pass 2: claim slots for misses and queue host KV gather.
            for (j, &pos_i32) in topk_row.iter().enumerate() {
                if dst_row[layer.sinks + j] >= 0 || pos_i32 < 0 {
                    continue;
                }
                let tok_pos = pos_i32 as usize;
                let local_slot = hc.claim_slot(tok_pos)?;
                let vram_slot = hot_base + local_slot;
                dst_row[layer.sinks + j] = vram_slot as i32;
                layer.stats.lru_misses += 1;
                miss_entries.push((kv_h, vram_slot, tok_pos));
            }

            // Recent window `[pos + 1 - W ..= pos]` in chronological order.
            let recent_base = pos + 1 - layer.recent;
            for r in 0..layer.recent {
                let p = recent_base + r;
                let slot = layer.sinks + ((p - layer.sinks) % layer.recent);
                dst_row[layer.sinks + middle_actual + r] = slot as i32;
            }
        }
    }

    let scatter_res = scatter_entries_from_host(cuda, shared, layer, &miss_entries);
    shared.miss_entries = miss_entries;
    scatter_res?;

    shared.dev_slot_table.upload_i32_from_pinned_at(
        cuda,
        &shared.pinned_slot_table,
        0,
        kv_heads * slot_stride,
    )?;

    specache_attend_gathered(
        cuda,
        q_normed,
        layer.exact_cache.as_view(),
        &shared.dev_slot_table,
        None,
        attn_out,
        n_head,
        kv_heads,
        head_dim,
        layer.total_slots,
        slot_stride,
        attended_len,
        attention.scale,
        softcap,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Chunked exact long prefill path (double-buffered VRAM KV tiles)
// ---------------------------------------------------------------------------

/// Converts `take` rows of `(k_normed, v)` starting at row offset `row_off`
/// into `tile` (token-major `[take, kv_stride]`, F16, Q8, or FP4).
#[allow(clippy::too_many_arguments)]
fn convert_chunk_to_tile(
    cuda: &Cuda,
    tile: &mut ExactKvDev,
    k_normed: &DeviceBuffer,
    v: &DeviceBuffer,
    row_off: usize,
    take: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    blocks_per_row: usize,
) -> Result<(), DeviceError> {
    let k_view = k_normed.view(row_off * kv_stride, take * kv_stride)?;
    let v_view = v.view(row_off * kv_stride, take * kv_stride)?;
    match tile {
        ExactKvDev::F16 { k, v: dv } => {
            store_kv_f16_rows(cuda, k, dv, &k_view, &v_view, 0, 0, take, kv_stride, take)?;
        }
        ExactKvDev::Q8 {
            k,
            k_scales,
            v: dv,
            v_scales,
        } => {
            store_kv_q8_rows(
                cuda,
                k,
                k_scales,
                dv,
                v_scales,
                &k_view,
                &v_view,
                0,
                0,
                take,
                kv_stride,
                blocks_per_row,
                take,
            )?;
        }
        ExactKvDev::Fp4 {
            k,
            k_scales,
            v: dv,
            v_scales,
        } => {
            store_kv_fp4_rows(
                cuda, k, k_scales, dv, v_scales, &k_view, &v_view, 0, 0, take, kv_heads, head_dim,
                kv_stride, take,
            )?;
        }
    }
    Ok(())
}

/// Double-buffered exact causal prefill attention over `[0 .. start_pos + n)`
/// from `layer.host_kv` for `n` queries starting at `start_pos`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_specache_prefill_dense_tiles(
    cuda: &Cuda,
    shared: &mut SpecacheShared,
    layer: &mut SpecacheLayer,
    attention: &DeviceAttention,
    q_normed: &DeviceBuffer,
    attn_out: &mut DeviceBuffer,
    row_max: &mut DeviceBuffer,
    row_sum: &mut DeviceBuffer,
    start_pos: usize,
    n: usize,
    n_head: usize,
    softcap: f32,
) -> Result<(), DeviceError> {
    let kv_heads = layer.kv_heads;
    let head_dim = layer.head_dim;
    let kv_stride = layer.kv_stride;
    let blocks_per_row = layer.blocks_per_row;
    let tile_rows = shared.tile_rows;
    let end_pos = start_pos + n;

    let num_tiles = end_pos.div_ceil(tile_rows);
    let len0 = end_pos.min(tile_rows);
    shared.wait_tile_pinned(0)?;
    layer
        .host_kv
        .read_rows_into_pinned(0, len0, &mut shared.pinned_prefill_tiles[0])?;
    let bytes0 = shared.pinned_prefill_tiles[0].upload_to_dev(
        cuda,
        &shared.prefill_tiles[0],
        len0 * kv_stride,
        len0 * blocks_per_row,
    )?;
    layer.stats.bytes_fetched_h2d += bytes0 as u64;
    shared.tile_h2d_done[0].record(cuda)?;
    shared.tile_pinned_in_flight[0] = true;

    for t in 0..num_tiles {
        let cur = t & 1;
        let next = cur ^ 1;
        let tile_start = t * tile_rows;
        let tile_len = (end_pos - tile_start).min(tile_rows);
        let is_first = t == 0;
        let is_last = t + 1 == num_tiles;

        if !is_last {
            let next_start = (t + 1) * tile_rows;
            let next_len = (end_pos - next_start).min(tile_rows);
            shared.wait_tile_pinned(next)?;
            layer.host_kv.read_rows_into_pinned(
                next_start,
                next_len,
                &mut shared.pinned_prefill_tiles[next],
            )?;

            let (aux, guard) = cuda.fork_aux()?;
            let fetched = shared.pinned_prefill_tiles[next].upload_to_dev(
                &aux,
                &shared.prefill_tiles[next],
                next_len * kv_stride,
                next_len * blocks_per_row,
            )?;
            layer.stats.bytes_fetched_h2d += fetched as u64;
            shared.tile_h2d_done[next].record(&aux)?;
            shared.tile_pinned_in_flight[next] = true;

            specache_prefill_tile_merge(
                cuda,
                q_normed,
                shared.prefill_tiles[cur].as_view(),
                attn_out,
                row_max,
                row_sum,
                n,
                start_pos,
                tile_start,
                tile_len,
                n_head,
                kv_heads,
                head_dim,
                is_first,
                false,
                attention.scale,
                softcap,
            )?;
            guard.join()?;
        } else {
            specache_prefill_tile_merge(
                cuda,
                q_normed,
                shared.prefill_tiles[cur].as_view(),
                attn_out,
                row_max,
                row_sum,
                n,
                start_pos,
                tile_start,
                tile_len,
                n_head,
                kv_heads,
                head_dim,
                is_first,
                true,
                attention.scale,
                softcap,
            )?;
        }
    }
    Ok(())
}

/// Runs SpeCache chunked exact prefill for one KV-owning layer over
/// `[start_pos .. start_pos + n)` using double-buffered VRAM tiles with
/// `aux_stream` H2D overlapped against `specache_prefill_tile_merge`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_specache_prefill_attention(
    cuda: &Cuda,
    shared: &mut SpecacheShared,
    layer: &mut SpecacheLayer,
    attention: &DeviceAttention,
    q_normed: &DeviceBuffer,
    k_normed: &DeviceBuffer,
    v: &DeviceBuffer,
    attn_out: &mut DeviceBuffer,
    row_max: &mut DeviceBuffer,
    row_sum: &mut DeviceBuffer,
    start_pos: usize,
    n: usize,
    n_head: usize,
    softcap: f32,
) -> Result<(), DeviceError> {
    let kv_heads = layer.kv_heads;
    let head_dim = layer.head_dim;
    let kv_stride = layer.kv_stride;
    let blocks_per_row = layer.blocks_per_row;
    let tile_rows = shared.tile_rows;
    let end_pos = start_pos + n;

    // 1. Fast path: calibrate + quantize directly on device `k_normed` when
    //    possible; otherwise mirror first and trigger lazy calibration if needed.
    //    QSA layers skip proxy quantization altogether.
    let mut deferred_calib = false;
    if !layer.qsa_indexed {
        if !layer.calibrate_channels || layer.calibrated {
            if layer.quantized_len < start_pos {
                layer.lazy_calibrate_and_quantize_prefix(cuda, start_pos)?;
            }
            layer.quantize_device_keys(cuda, k_normed, start_pos, n)?;
        } else if start_pos == 0 && (n >= CALIB_MIN_ROWS || n >= layer.window_cap()) {
            layer.calibrate_on_device_keys(cuda, k_normed, n)?;
            layer.quantize_device_keys(cuda, k_normed, 0, n)?;
        } else if end_pos >= CALIB_MIN_ROWS || end_pos >= layer.window_cap() {
            deferred_calib = true;
        }
    }

    // 2. Fast single-tile path when `start_pos == 0 && n <= tile_rows`:
    //    convert once into `prefill_tiles[0]`, overlap async D2H on `aux_stream`
    //    with exact diagonal attention on primary stream.
    if start_pos == 0 && n <= tile_rows {
        shared.wait_tile_pinned(0)?;
        convert_chunk_to_tile(
            cuda,
            &mut shared.prefill_tiles[0],
            k_normed,
            v,
            0,
            n,
            kv_heads,
            head_dim,
            kv_stride,
            blocks_per_row,
        )?;
        {
            let (aux, guard) = cuda.fork_aux()?;
            shared.pinned_prefill_tiles[0].download_from_dev_at(
                &aux,
                &shared.prefill_tiles[0],
                0,
                0,
                0,
                0,
                n * kv_stride,
                n * blocks_per_row,
            )?;
            shared.tile_h2d_done[0].record(&aux)?;
            specache_prefill_tile_merge(
                cuda,
                q_normed,
                shared.prefill_tiles[0].as_view(),
                attn_out,
                row_max,
                row_sum,
                n,
                0,
                0,
                n,
                n_head,
                kv_heads,
                head_dim,
                true,
                true,
                attention.scale,
                softcap,
            )?;
            guard.join()?;
        }
        shared.tile_h2d_done[0].synchronize()?;
        layer
            .host_kv
            .write_rows_from_pinned(0, n, &shared.pinned_prefill_tiles[0], 0, 0)?;
    } else {
        layer.mirror_prefill_kv_to_host(cuda, shared, k_normed, v, start_pos, n)?;
        run_specache_prefill_dense_tiles(
            cuda, shared, layer, attention, q_normed, attn_out, row_max, row_sum, start_pos, n,
            n_head, softcap,
        )?;
    }

    if deferred_calib {
        layer.lazy_calibrate_and_quantize_prefix(cuda, end_pos)?;
    }

    // 3. Seed newly written sink/recent slots for proxy SpeCache, or populate
    //    identity-mapped VRAM slots directly on GPU for short QSA prefills.
    if layer.qsa_indexed {
        if layer.identity_mapped && end_pos <= layer.total_slots {
            layer.seed_qsa_identity_prefill(cuda, k_normed, v, start_pos, n)?;
        } else {
            layer.identity_mapped = false;
        }
    } else {
        let sink_lo = start_pos.min(layer.sinks);
        let sink_hi = end_pos.min(layer.sinks);
        if sink_lo < sink_hi {
            seed_vram_window_positions(cuda, shared, layer, sink_lo, sink_hi)?;
        }
        let recent_lo = end_pos
            .saturating_sub(layer.recent)
            .max(layer.sinks)
            .max(start_pos);
        if recent_lo < end_pos {
            seed_vram_window_positions(cuda, shared, layer, recent_lo, end_pos)?;
        }
    }

    layer.len = end_pos;
    Ok(())
}
