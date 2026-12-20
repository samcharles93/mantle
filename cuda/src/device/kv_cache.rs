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
}

impl DeviceKvSnapshot {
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
        match (self, storage) {
            (Self::F16 { k: sk, v: sv }, DeviceKvStorage::F16 { k, v }) => {
                k.upload_bytes_at(cuda, 0, sk)?;
                v.upload_bytes_at(cuda, 0, sv)?;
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
            ) => {
                k.upload_bytes_at(cuda, 0, sk)?;
                k_scales.upload_bytes_at(cuda, 0, sks)?;
                v.upload_bytes_at(cuda, 0, sv)?;
                v_scales.upload_bytes_at(cuda, 0, svs)?;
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
        } => k.byte_len() + k_scales.byte_len() + v.byte_len() + v_scales.byte_len(),
        DeviceKvStorage::Specache(sc) => sc.byte_len(),
    }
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
    })
}

/// Per-layer DeltaNet recurrent buffers owned by a single [`DeviceSequenceState`].
pub(super) struct DeviceDeltaNetState {
    pub(super) conv_state: DeviceBuffer,
    pub(super) recurrent_state: DeviceBuffer,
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
    pub(super) ngram: Vec<Option<DeviceNgramState>>,
    /// Set by [`Self::reset`] so GPU recurrent buffers are zeroed before the
    /// next prefill or decode step without requiring `&Cuda` in `reset()`.
    pub(super) recurrent_dirty: bool,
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
        Ok(Self {
            pos: 0,
            kv,
            short_conv,
            delta_net,
            ngram,
            recurrent_dirty: false,
        })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.recurrent_dirty = self.short_conv.iter().any(Option::is_some)
            || self.delta_net.iter().any(Option::is_some)
            || self.ngram.iter().any(Option::is_some)
            || self.kv.iter().flatten().any(|kv| kv.qsa_tail.is_some());
    }

    /// Zeroes recurrent state buffers on the GPU if [`Self::reset`] was called
    /// since the last run.
    pub(super) fn ensure_clean(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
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
        for kv in self.kv.iter_mut().flatten() {
            if let Some(tail) = &mut kv.qsa_tail {
                zero_f32_async(cuda, tail)?;
            }
        }
        for state in self.ngram.iter_mut().flatten() {
            state.history.fill(state.eos_token);
            zero_f32_async(cuda, &mut state.conv_state)?;
        }
        self.recurrent_dirty = false;
        Ok(())
    }
}
