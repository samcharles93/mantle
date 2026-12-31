//! Device KV cache storage, its allocation and its host snapshots.

use super::*;
use crate::zero_f32_async;

/// Backing storage for one attention layer's device KV cache.
pub(super) enum DeviceKvStorage {
    F16 {
        k: DeviceBuffer,
        v: DeviceBuffer,
    },
    Q8 {
        k: DeviceBuffer,
        k_scales: DeviceBuffer,
        v: DeviceBuffer,
        v_scales: DeviceBuffer,
        blocks_per_row: usize,
    },
    Fp4 {
        k: DeviceBuffer,
        k_scales: DeviceBuffer,
        v: DeviceBuffer,
        v_scales: DeviceBuffer,
        groups_per_row: usize,
    },
    Specache(Box<SpecacheLayer>),
}

pub(super) enum DeviceKvSnapshot {
    F16 {
        k: Vec<u8>,
        v: Vec<u8>,
    },
    Q8 {
        k: Vec<u8>,
        k_scales: Vec<u8>,
        v: Vec<u8>,
        v_scales: Vec<u8>,
    },
    Fp4 {
        k: Vec<u8>,
        k_scales: Vec<u8>,
        v: Vec<u8>,
        v_scales: Vec<u8>,
    },
}

#[cfg(test)]
pub(super) fn snapshot_prefix_bytes_async(
    buf: &DeviceBuffer,
    elems: usize,
    cuda: &Cuda,
) -> Result<Vec<u8>, DeviceError> {
    if elems == 0 {
        return Ok(Vec::new());
    }
    Ok(buf.view(0, elems)?.snapshot_bytes_async(cuda)?)
}

pub(super) fn upload_prefix_bytes_async(
    buf: &DeviceBuffer,
    bytes: &[u8],
    cuda: &Cuda,
) -> Result<(), DeviceError> {
    if bytes.is_empty() {
        return Ok(());
    }
    Ok(buf.upload_bytes_at(cuda, 0, bytes)?)
}

impl DeviceKvSnapshot {
    #[cfg(test)]
    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::F16 { k, v } => k.len() + v.len(),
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
            } => k.len() + k_scales.len() + v.len() + v_scales.len(),
        }
    }

    pub(super) fn capture_async(
        storage: &DeviceKvStorage,
        cuda: &Cuda,
    ) -> Result<Self, DeviceError> {
        Ok(match storage {
            DeviceKvStorage::F16 { k, v } => Self::F16 {
                k: k.snapshot_bytes_async(cuda)?,
                v: v.snapshot_bytes_async(cuda)?,
            },
            DeviceKvStorage::Q8 {
                k,
                k_scales,
                v,
                v_scales,
                ..
            } => Self::Q8 {
                k: k.snapshot_bytes_async(cuda)?,
                k_scales: k_scales.snapshot_bytes_async(cuda)?,
                v: v.snapshot_bytes_async(cuda)?,
                v_scales: v_scales.snapshot_bytes_async(cuda)?,
            },
            DeviceKvStorage::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
                ..
            } => Self::Fp4 {
                k: k.snapshot_bytes_async(cuda)?,
                k_scales: k_scales.snapshot_bytes_async(cuda)?,
                v: v.snapshot_bytes_async(cuda)?,
                v_scales: v_scales.snapshot_bytes_async(cuda)?,
            },
            DeviceKvStorage::Specache(_) => {
                return Err(unsupported(
                    "ring KV snapshot is not applicable to SpeCache layers",
                ));
            }
        })
    }

    #[cfg(test)]
    pub(super) fn capture_prefix_async(
        storage: &DeviceKvStorage,
        kv_stride: usize,
        rows: usize,
        cuda: &Cuda,
    ) -> Result<Self, DeviceError> {
        let elems = rows
            .checked_mul(kv_stride)
            .ok_or_else(|| shape("kv snapshot", "row element count overflows usize"))?;
        Ok(match storage {
            DeviceKvStorage::F16 { k, v } => Self::F16 {
                k: snapshot_prefix_bytes_async(k, elems, cuda)?,
                v: snapshot_prefix_bytes_async(v, elems, cuda)?,
            },
            DeviceKvStorage::Q8 {
                k,
                k_scales,
                v,
                v_scales,
                blocks_per_row,
            } => {
                let scale_elems = rows
                    .checked_mul(*blocks_per_row)
                    .ok_or_else(|| shape("kv snapshot", "scale element count overflows usize"))?;
                Self::Q8 {
                    k: snapshot_prefix_bytes_async(k, elems, cuda)?,
                    k_scales: snapshot_prefix_bytes_async(k_scales, scale_elems, cuda)?,
                    v: snapshot_prefix_bytes_async(v, elems, cuda)?,
                    v_scales: snapshot_prefix_bytes_async(v_scales, scale_elems, cuda)?,
                }
            }
            DeviceKvStorage::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
                groups_per_row,
            } => {
                let packed_bytes = rows
                    .checked_mul(kv_stride / 2)
                    .ok_or_else(|| shape("kv snapshot", "packed byte count overflows usize"))?;
                let scale_bytes = rows
                    .checked_mul(*groups_per_row)
                    .ok_or_else(|| shape("kv snapshot", "scale byte count overflows usize"))?;
                Self::Fp4 {
                    k: snapshot_prefix_bytes_async(k, packed_bytes, cuda)?,
                    k_scales: snapshot_prefix_bytes_async(k_scales, scale_bytes, cuda)?,
                    v: snapshot_prefix_bytes_async(v, packed_bytes, cuda)?,
                    v_scales: snapshot_prefix_bytes_async(v_scales, scale_bytes, cuda)?,
                }
            }
            DeviceKvStorage::Specache(_) => {
                return Err(unsupported(
                    "ring KV snapshot is not applicable to SpeCache layers",
                ));
            }
        })
    }

    pub(super) fn restore_async(
        &self,
        storage: &mut DeviceKvStorage,
        cuda: &Cuda,
    ) -> Result<(), DeviceError> {
        self.restore_prefix_async(storage, cuda)
    }

    pub(super) fn restore_prefix_async(
        &self,
        storage: &mut DeviceKvStorage,
        cuda: &Cuda,
    ) -> Result<(), DeviceError> {
        match (self, storage) {
            (Self::F16 { k: sk, v: sv }, DeviceKvStorage::F16 { k, v }) => {
                upload_prefix_bytes_async(k, sk, cuda)?;
                upload_prefix_bytes_async(v, sv, cuda)?;
                Ok(())
            }
            (
                Self::Q8 {
                    k: sk,
                    k_scales: sks,
                    v: sv,
                    v_scales: svs,
                },
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                },
            )
            | (
                Self::Fp4 {
                    k: sk,
                    k_scales: sks,
                    v: sv,
                    v_scales: svs,
                },
                DeviceKvStorage::Fp4 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                },
            ) => {
                upload_prefix_bytes_async(k, sk, cuda)?;
                upload_prefix_bytes_async(k_scales, sks, cuda)?;
                upload_prefix_bytes_async(v, sv, cuda)?;
                upload_prefix_bytes_async(v_scales, svs, cuda)?;
                Ok(())
            }
            _ => Err(shape("checkpoint", "kv snapshot dtype mismatch")),
        }
    }
}

/// One layer's device KV cache, allocated once for the layer's cache length.
pub(super) struct DeviceKv {
    pub(super) storage: DeviceKvStorage,
    pub(super) kv_stride: usize,
    pub(super) cache_len: usize,
    /// True when the layer's cache wraps: its length is the sliding window,
    /// which is shorter than the context this run can reach. Attention takes
    /// this from here and never re-derives it from a position count.
    pub(super) ring: bool,
    /// Raw indexer keys of the incomplete compression block, `[ratio, head_dim]` f32.
    pub(super) qsa_tail: Option<DeviceBuffer>,
    /// Compressed normalised, first-position-rotated keys, `[blocks, head_dim]` f32.
    pub(super) qsa_blocks: Option<DeviceBuffer>,
}

impl DeviceKv {
    pub(super) fn live_rows(&self, pos: usize) -> usize {
        if self.ring && pos > self.cache_len {
            self.cache_len
        } else {
            pos.min(self.cache_len)
        }
    }

    pub(super) fn byte_len(&self) -> usize {
        kv_storage_byte_len(&self.storage)
            + self.qsa_tail.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.qsa_blocks.as_ref().map_or(0, DeviceBuffer::byte_len)
    }
}

pub(super) fn kv_storage_byte_len(storage: &DeviceKvStorage) -> usize {
    match storage {
        DeviceKvStorage::F16 { k, v } => k.byte_len() + v.byte_len(),
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            ..
        }
        | DeviceKvStorage::Fp4 {
            k,
            k_scales,
            v,
            v_scales,
            ..
        } => k.byte_len() + k_scales.byte_len() + v.byte_len() + v_scales.byte_len(),
        DeviceKvStorage::Specache(sc) => sc.byte_len(),
    }
}

/// Rounds one device allocation to the allocator granule.
///
/// `cudaMalloc` rounds allocations at or above `granule` up to a multiple of
/// it; smaller allocations stay exact. `granule <= 1` disables rounding.
#[cfg(test)]
fn round_kv_buffer_bytes(bytes: usize, granule: usize) -> usize {
    if granule > 1 && bytes >= granule {
        bytes.div_ceil(granule).saturating_mul(granule)
    } else {
        bytes
    }
}

/// Allocator-granule-rounded VRAM footprint of one [`DeviceKvStorage`], split
/// exactly as [`allocate_kv_storage`] allocates it: F16 has separate K and V
/// buffers; Q8 and FP4 each have separate K, K-scale, V and V-scale buffers.
///
/// With `granule <= 1` this equals [`kv_storage_byte_len`] for the storage
/// `allocate_kv_storage` would build. Products saturate at `usize::MAX`
/// because the checked overflow path lives in `allocate_kv_storage` itself.
///
/// Scale overhead and granule waste:
/// - Q8 scale bytes per side are `rows * (stride / 32) * 4`, one eighth of
///   the data bytes. The data product `rows * stride` overflows `usize` only
///   when the checked allocation would also reject the size; the scale
///   multiply is checked there as well.
/// - FP4 packed bytes per side are `rows * (stride / 2)` and scale bytes are
///   `rows * (stride / 16)`, one eighth of the packed bytes. Both products are
///   checked in `allocate_kv_storage`.
/// - Granule rounding applies per buffer, not to the layer total. A small
///   context whose K, V or scale buffer is below the granule wastes nothing,
///   while an odd buffer size just above a granule multiple can waste up to
///   nearly one granule on each of the four buffers. Q8 scales cross the
///   granule before the data for the same row count because each scale is 4
///   bytes, so odd row counts can round data and scales independently.
#[cfg(test)]
pub(super) fn kv_storage_footprint_bytes(
    kv_type: DeviceKvType,
    cache_len: usize,
    kv_stride: usize,
    granule: usize,
) -> usize {
    let elems = cache_len.saturating_mul(kv_stride);
    let (data_bytes, scale_bytes) = match kv_type {
        DeviceKvType::F16 => (elems.saturating_mul(2), 0),
        DeviceKvType::Q8 => {
            debug_assert!(
                kv_stride.is_multiple_of(32),
                "Q8 KV cache requires kv_stride ({kv_stride}) to be a multiple of 32"
            );
            let scales = cache_len.saturating_mul(kv_stride / 32).saturating_mul(4);
            (elems, scales)
        }
        DeviceKvType::Fp4 => {
            debug_assert!(
                kv_stride.is_multiple_of(16),
                "FP4 KV cache requires kv_stride ({kv_stride}) to be a multiple of 16"
            );
            let packed = cache_len.saturating_mul(kv_stride / 2);
            let scales = cache_len.saturating_mul(kv_stride / 16);
            (packed, scales)
        }
    };
    // K and V each own a data buffer, plus a scale buffer for Q8 and FP4.
    let per_side = round_kv_buffer_bytes(data_bytes, granule)
        .saturating_add(round_kv_buffer_bytes(scale_bytes, granule));
    per_side.saturating_mul(2)
}

pub(super) fn allocate_kv_storage(
    cuda: &Cuda,
    kv_type: DeviceKvType,
    rows: usize,
    stride: usize,
) -> Result<DeviceKvStorage, DeviceError> {
    let elems = rows
        .checked_mul(stride)
        .ok_or_else(|| shape("kv cache", "layer allocation overflows usize"))?;
    Ok(match kv_type {
        DeviceKvType::F16 => DeviceKvStorage::F16 {
            k: cuda.alloc_f16(elems)?,
            v: cuda.alloc_f16(elems)?,
        },
        DeviceKvType::Q8 => {
            if !stride.is_multiple_of(32) {
                return Err(unsupported(format!(
                    "Q8 KV cache requires kv_stride ({stride}) to be a multiple of 32"
                )));
            }
            let blocks_per_row = stride / 32;
            let scale_elems = rows
                .checked_mul(blocks_per_row)
                .ok_or_else(|| shape("kv cache", "scale allocation overflows usize"))?;
            DeviceKvStorage::Q8 {
                k: cuda.alloc_i8(elems)?,
                k_scales: cuda.alloc_f32(scale_elems)?,
                v: cuda.alloc_i8(elems)?,
                v_scales: cuda.alloc_f32(scale_elems)?,
                blocks_per_row,
            }
        }
        DeviceKvType::Fp4 => {
            if !stride.is_multiple_of(16) {
                return Err(unsupported(format!(
                    "FP4 KV cache requires kv_stride ({stride}) to be a multiple of 16"
                )));
            }
            let packed_bytes = rows
                .checked_mul(stride / 2)
                .ok_or_else(|| shape("kv cache", "FP4 packed allocation overflows usize"))?;
            let groups_per_row = stride / 16;
            let scale_bytes = rows
                .checked_mul(groups_per_row)
                .ok_or_else(|| shape("kv cache", "FP4 scale allocation overflows usize"))?;
            DeviceKvStorage::Fp4 {
                k: cuda.alloc_u8(packed_bytes)?,
                k_scales: cuda.alloc_u8(scale_bytes)?,
                v: cuda.alloc_u8(packed_bytes)?,
                v_scales: cuda.alloc_u8(scale_bytes)?,
                groups_per_row,
            }
        }
    })
}

/// Per-layer DeltaNet recurrent buffers owned by a single [`DeviceSequenceState`].
pub(super) struct DeviceDeltaNetState {
    pub(super) conv_state: DeviceBuffer,
    pub(super) recurrent_state: DeviceBuffer,
}

/// Per-layer Mamba recurrent buffers owned by a single [`DeviceSequenceState`].
pub(super) struct DeviceMambaState {
    pub(super) conv_state: DeviceBuffer,
    pub(super) ssm_state: DeviceBuffer,
}

/// Per-sequence n-gram history and dilated-conv state for one layer.
pub(super) struct DeviceNgramState {
    pub(super) history: Vec<i64>,
    pub(super) eos_token: i64,
    pub(super) conv_state: DeviceBuffer,
}

/// Per-sequence device KV cache, recurrent state, and position for GPU
/// continuous batching.
pub struct DeviceSequenceState {
    pub(super) pos: usize,
    pub(super) kv: Vec<Option<DeviceKv>>,
    pub(super) short_conv: Vec<Option<DeviceBuffer>>,
    pub(super) delta_net: Vec<Option<DeviceDeltaNetState>>,
    pub(super) mamba: Vec<Option<DeviceMambaState>>,
    pub(super) ngram: Vec<Option<DeviceNgramState>>,
    pub(super) looped: Option<super::looped::DeviceLoopedSeqState>,
    pub(super) latent_loop: Option<super::latent_loop::DeviceLatentLoopSeqState>,
    pub(super) mistral5: Option<super::mistral5::DeviceMistral5SeqState>,
    /// Set by [`Self::reset`] so GPU recurrent buffers are zeroed before the
    /// next prefill or decode step without requiring `&Cuda` in `reset()`.
    pub(super) recurrent_dirty: bool,
    /// Completion of an asynchronous D2H park that read this slot.
    pub(super) slot_free_event: Option<crate::SharedEvent>,
}

impl DeviceSequenceState {
    /// Allocate an empty device sequence state sized for `model`'s attention
    /// and recurrent (short-conv / DeltaNet) layers.
    pub fn new(model: &DeviceModel) -> Result<Self, DeviceError> {
        if model.specache_enabled {
            return Err(unsupported(
                "continuous batch sequence state is not supported when SpeCache is enabled",
            ));
        }
        let mut kv = Vec::with_capacity(model.kv.len());
        for slot in &model.kv {
            let entry = match slot {
                Some(src) => {
                    let mut qsa_tail = src
                        .qsa_tail
                        .as_ref()
                        .map(|buf| model.cuda.alloc_f32(buf.len()))
                        .transpose()?;
                    if let Some(buf) = qsa_tail.as_mut() {
                        zero_f32_async(&model.cuda, buf)?;
                    }
                    let qsa_blocks = src
                        .qsa_blocks
                        .as_ref()
                        .map(|buf| model.cuda.alloc_f32(buf.len()))
                        .transpose()?;
                    Some(DeviceKv {
                        storage: allocate_kv_storage(
                            &model.cuda,
                            model.kv_type,
                            src.cache_len,
                            src.kv_stride,
                        )?,
                        kv_stride: src.kv_stride,
                        cache_len: src.cache_len,
                        ring: src.ring,
                        qsa_tail,
                        qsa_blocks,
                    })
                }
                None => None,
            };
            kv.push(entry);
        }
        let mut short_conv = Vec::with_capacity(model.layers.len());
        let mut delta_net = Vec::with_capacity(model.layers.len());
        let mut mamba = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let sc = match &layer.short_conv {
                Some(conv) => {
                    let mut buf = model.cuda.alloc_f32(conv.state.len())?;
                    zero_f32_async(&model.cuda, &mut buf)?;
                    Some(buf)
                }
                None => None,
            };
            short_conv.push(sc);
            let dn = match &layer.delta_net {
                Some(dn) => {
                    let mut conv_state = model.cuda.alloc_f32(dn.conv_state.len())?;
                    zero_f32_async(&model.cuda, &mut conv_state)?;
                    let mut recurrent_state = model.cuda.alloc_f32(dn.recurrent_state.len())?;
                    zero_f32_async(&model.cuda, &mut recurrent_state)?;
                    Some(DeviceDeltaNetState {
                        conv_state,
                        recurrent_state,
                    })
                }
                None => None,
            };
            delta_net.push(dn);
            let mb = match &layer.mamba {
                Some(m) => {
                    let mut conv_state = model.cuda.alloc_f32(m.conv_state.len())?;
                    zero_f32_async(&model.cuda, &mut conv_state)?;
                    let mut ssm_state = model.cuda.alloc_f32(m.ssm_state.len())?;
                    zero_f32_async(&model.cuda, &mut ssm_state)?;
                    Some(DeviceMambaState {
                        conv_state,
                        ssm_state,
                    })
                }
                None => None,
            };
            mamba.push(mb);
        }
        let mut ngram = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let state = match &layer.ngram_embed {
                Some(ng) => {
                    let mut conv_state = model.cuda.alloc_f32(ng.conv_state.len())?;
                    zero_f32_async(&model.cuda, &mut conv_state)?;
                    Some(DeviceNgramState {
                        history: vec![ng.inner.eos_token; ng.inner.history.len()],
                        eos_token: ng.inner.eos_token,
                        conv_state,
                    })
                }
                None => None,
            };
            ngram.push(state);
        }
        let looped = model
            .looped
            .as_deref()
            .map(|l| l.new_sequence_state(&model.cuda, model.kv_type))
            .transpose()?;
        let latent_loop = model
            .latent_loop
            .as_deref()
            .map(|ll| ll.new_sequence_state(&model.cuda, model.kv_type))
            .transpose()?;
        let mistral5 = model
            .mistral5
            .as_deref()
            .map(|m5| m5.new_sequence_state(&model.cuda, model.kv_type))
            .transpose()?;
        let slot_free_event = Some(model.cuda.acquire_event()?.record_on(model.cuda.stream)?);
        Ok(Self {
            pos: 0,
            kv,
            short_conv,
            delta_net,
            mamba,
            ngram,
            looped,
            latent_loop,
            mistral5,
            recurrent_dirty: false,
            slot_free_event,
        })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.recurrent_dirty = self.short_conv.iter().any(Option::is_some)
            || self.delta_net.iter().any(Option::is_some)
            || self.mamba.iter().any(Option::is_some)
            || self.ngram.iter().any(Option::is_some)
            || self.kv.iter().flatten().any(|kv| kv.qsa_tail.is_some())
            || self.looped.as_ref().is_some_and(|l| l.has_recurrent())
            || self
                .latent_loop
                .as_ref()
                .is_some_and(|ll| ll.has_recurrent())
            || self.mistral5.as_ref().is_some_and(|m5| m5.has_recurrent());
    }

    /// Waits for any park that was still reading this recycled slot to finish.
    pub(super) fn wait_slot_ready_on(
        &mut self,
        stream: crate::ffi::CudaStream,
    ) -> Result<(), DeviceError> {
        if let Some(event) = self.slot_free_event.as_ref()
            && !event.is_ready()?
        {
            event.wait_on(stream)?;
        }
        self.slot_free_event = None;
        Ok(())
    }

    /// Zeroes recurrent state buffers on the GPU if [`Self::reset`] was called
    /// since the last run.
    pub(super) fn ensure_clean(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.wait_slot_ready_on(cuda.stream)?;
        if !self.recurrent_dirty {
            return Ok(());
        }
        for buf in self.short_conv.iter_mut().flatten() {
            zero_f32_async(cuda, buf)?;
        }
        for dn in self.delta_net.iter_mut().flatten() {
            zero_f32_async(cuda, &mut dn.conv_state)?;
            zero_f32_async(cuda, &mut dn.recurrent_state)?;
        }
        for m in self.mamba.iter_mut().flatten() {
            zero_f32_async(cuda, &mut m.conv_state)?;
            zero_f32_async(cuda, &mut m.ssm_state)?;
        }
        for kv in self.kv.iter_mut().flatten() {
            if let Some(tail) = &mut kv.qsa_tail {
                zero_f32_async(cuda, tail)?;
            }
        }
        for state in self.ngram.iter_mut().flatten() {
            state.history.fill(state.eos_token);
            zero_f32_async(cuda, &mut state.conv_state)?;
        }
        if let Some(looped) = &mut self.looped {
            looped.reset_recurrent(cuda)?;
        }
        if let Some(ll) = &mut self.latent_loop {
            ll.reset_recurrent(cuda)?;
        }
        if let Some(m5) = &mut self.mistral5 {
            m5.reset_recurrent(cuda)?;
        }
        self.recurrent_dirty = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_snapshot_byte_len_accounts_for_f16_and_q8_payloads() {
        let f16 = DeviceKvSnapshot::F16 {
            k: vec![0u8; 64],
            v: vec![0u8; 64],
        };
        assert_eq!(f16.byte_len(), 128);

        let q8 = DeviceKvSnapshot::Q8 {
            k: vec![0u8; 32],
            k_scales: vec![0u8; 4],
            v: vec![0u8; 32],
            v_scales: vec![0u8; 4],
        };
        assert_eq!(q8.byte_len(), 72);

        let fp4 = DeviceKvSnapshot::Fp4 {
            k: vec![0u8; 16],
            k_scales: vec![0u8; 2],
            v: vec![0u8; 16],
            v_scales: vec![0u8; 2],
        };
        assert_eq!(fp4.byte_len(), 36);
    }

    #[test]
    fn kv_storage_footprint_matches_byte_len_and_rounds_per_buffer() {
        let stride = 256usize;
        for kv_type in [DeviceKvType::F16, DeviceKvType::Q8, DeviceKvType::Fp4] {
            for granule in [0usize, 1] {
                for cache_len in [0usize, 1, 17, 4096, 16384] {
                    let elems = cache_len * stride;
                    let exact = match kv_type {
                        DeviceKvType::F16 => elems * 2 * 2,
                        DeviceKvType::Q8 => {
                            let scales = cache_len * (stride / 32) * 4;
                            2 * (elems + scales)
                        }
                        DeviceKvType::Fp4 => {
                            let packed = cache_len * (stride / 2);
                            let scales = cache_len * (stride / 16);
                            2 * (packed + scales)
                        }
                    };
                    assert_eq!(
                        kv_storage_footprint_bytes(kv_type, cache_len, stride, granule),
                        exact,
                        "granule <= 1 must match kv_storage_byte_len exactly"
                    );
                }
            }

            // Just over a whole granule in the data buffer rounds only that
            // buffer; a sub-granule scale buffer stays exact.
            let cache_len = (ALLOC_GRANULE / stride) + 1;
            let elems = cache_len * stride;
            let (data, scale) = match kv_type {
                DeviceKvType::F16 => (elems * 2, 0),
                DeviceKvType::Q8 => (elems, cache_len * (stride / 32) * 4),
                DeviceKvType::Fp4 => (cache_len * (stride / 2), cache_len * (stride / 16)),
            };
            let round = |bytes: usize| {
                if bytes >= ALLOC_GRANULE {
                    bytes.div_ceil(ALLOC_GRANULE) * ALLOC_GRANULE
                } else {
                    bytes
                }
            };
            let exact_total = 2 * (data + scale);
            let expected = 2 * (round(data) + round(scale));
            assert_eq!(
                kv_storage_footprint_bytes(kv_type, cache_len, stride, ALLOC_GRANULE),
                expected
            );
            assert!(expected >= exact_total);
        }
    }

    #[test]
    fn kv_snapshot_prefix_capture_and_restore_copies_only_live_rows() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let cache_len = 16usize;
        let stride = 32usize;
        let live_rows = 4usize;

        for kv_type in [DeviceKvType::F16, DeviceKvType::Q8, DeviceKvType::Fp4] {
            let mut src =
                allocate_kv_storage(&cuda, kv_type, cache_len, stride).expect("alloc src");
            let full_bytes = kv_storage_byte_len(&src);

            match &mut src {
                DeviceKvStorage::F16 { k, v } => {
                    let k_data: Vec<u8> = (0..k.byte_len()).map(|i| (i % 251) as u8).collect();
                    let v_data: Vec<u8> =
                        (0..v.byte_len()).map(|i| ((i + 17) % 251) as u8).collect();
                    k.upload_bytes(&cuda, &k_data).expect("upload f16 k");
                    v.upload_bytes(&cuda, &v_data).expect("upload f16 v");
                }
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                }
                | DeviceKvStorage::Fp4 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                } => {
                    let k_data: Vec<u8> = (0..k.byte_len()).map(|i| (i % 241) as u8).collect();
                    let ks_data: Vec<u8> = (0..k_scales.byte_len())
                        .map(|i| ((i + 5) % 241) as u8)
                        .collect();
                    let v_data: Vec<u8> =
                        (0..v.byte_len()).map(|i| ((i + 19) % 241) as u8).collect();
                    let vs_data: Vec<u8> = (0..v_scales.byte_len())
                        .map(|i| ((i + 29) % 241) as u8)
                        .collect();
                    k.upload_bytes(&cuda, &k_data).expect("upload kv k");
                    k_scales
                        .upload_bytes(&cuda, &ks_data)
                        .expect("upload kv k_scales");
                    v.upload_bytes(&cuda, &v_data).expect("upload kv v");
                    v_scales
                        .upload_bytes(&cuda, &vs_data)
                        .expect("upload kv v_scales");
                }
                DeviceKvStorage::Specache(_) => unreachable!(),
            }

            let snap = DeviceKvSnapshot::capture_prefix_async(&src, stride, live_rows, &cuda)
                .expect("capture prefix");
            cuda.synchronize().expect("sync capture");

            assert_eq!(snap.byte_len(), full_bytes * live_rows / cache_len);
            assert!(snap.byte_len() < full_bytes);

            let mut dst =
                allocate_kv_storage(&cuda, kv_type, cache_len, stride).expect("alloc dst");
            match &mut dst {
                DeviceKvStorage::F16 { k, v } => {
                    k.upload_bytes(&cuda, &vec![0u8; k.byte_len()])
                        .expect("zero f16 k");
                    v.upload_bytes(&cuda, &vec![0u8; v.byte_len()])
                        .expect("zero f16 v");
                }
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                }
                | DeviceKvStorage::Fp4 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                } => {
                    k.upload_bytes(&cuda, &vec![0u8; k.byte_len()])
                        .expect("zero kv k");
                    k_scales
                        .upload_bytes(&cuda, &vec![0u8; k_scales.byte_len()])
                        .expect("zero kv k_scales");
                    v.upload_bytes(&cuda, &vec![0u8; v.byte_len()])
                        .expect("zero kv v");
                    v_scales
                        .upload_bytes(&cuda, &vec![0u8; v_scales.byte_len()])
                        .expect("zero kv v_scales");
                }
                DeviceKvStorage::Specache(_) => unreachable!(),
            }

            snap.restore_prefix_async(&mut dst, &cuda)
                .expect("restore prefix");
            cuda.synchronize().expect("sync restore");

            let restored = DeviceKvSnapshot::capture_prefix_async(&dst, stride, live_rows, &cuda)
                .expect("capture restored");
            let full_dst = DeviceKvSnapshot::capture_async(&dst, &cuda).expect("capture full dst");
            cuda.synchronize().expect("sync verify");

            match (&snap, &restored, &full_dst) {
                (
                    DeviceKvSnapshot::F16 { k: sk, v: sv },
                    DeviceKvSnapshot::F16 { k: rk, v: rv },
                    DeviceKvSnapshot::F16 { k: fk, v: fv },
                ) => {
                    assert_eq!(sk, rk);
                    assert_eq!(sv, rv);
                    assert!(fk[sk.len()..].iter().all(|&b| b == 0));
                    assert!(fv[sv.len()..].iter().all(|&b| b == 0));
                }
                (
                    DeviceKvSnapshot::Q8 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    },
                    DeviceKvSnapshot::Q8 {
                        k: rk,
                        k_scales: rks,
                        v: rv,
                        v_scales: rvs,
                    },
                    DeviceKvSnapshot::Q8 {
                        k: fk,
                        k_scales: fks,
                        v: fv,
                        v_scales: fvs,
                    },
                )
                | (
                    DeviceKvSnapshot::Fp4 {
                        k: sk,
                        k_scales: sks,
                        v: sv,
                        v_scales: svs,
                    },
                    DeviceKvSnapshot::Fp4 {
                        k: rk,
                        k_scales: rks,
                        v: rv,
                        v_scales: rvs,
                    },
                    DeviceKvSnapshot::Fp4 {
                        k: fk,
                        k_scales: fks,
                        v: fv,
                        v_scales: fvs,
                    },
                ) => {
                    assert_eq!(sk, rk);
                    assert_eq!(sks, rks);
                    assert_eq!(sv, rv);
                    assert_eq!(svs, rvs);
                    assert!(fk[sk.len()..].iter().all(|&b| b == 0));
                    assert!(fks[sks.len()..].iter().all(|&b| b == 0));
                    assert!(fv[sv.len()..].iter().all(|&b| b == 0));
                    assert!(fvs[svs.len()..].iter().all(|&b| b == 0));
                }
                _ => unreachable!(),
            }

            let zero_snap = DeviceKvSnapshot::capture_prefix_async(&src, stride, 0, &cuda)
                .expect("capture zero rows");
            assert_eq!(zero_snap.byte_len(), 0);
        }
    }
}
