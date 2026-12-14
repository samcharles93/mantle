//! Device KV cache storage, its allocation and its host snapshots.

use super::*;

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

/// Per-sequence device KV cache and position state for GPU continuous batching.
pub struct DeviceSequenceState {
    pub(super) pos: usize,
    pub(super) kv: Vec<Option<DeviceKv>>,
}

impl DeviceSequenceState {
    /// Allocate an empty device sequence state sized for `model`'s attention layers.
    pub fn new(model: &DeviceModel) -> Result<Self, DeviceError> {
        let mut kv = Vec::with_capacity(model.kv.len());
        for slot in &model.kv {
            let entry = match slot {
                Some(src) => Some(DeviceKv {
                    storage: allocate_kv_storage(
                        &model.cuda,
                        model.kv_type,
                        src.cache_len,
                        src.kv_stride,
                    )?,
                    kv_stride: src.kv_stride,
                    cache_len: src.cache_len,
                    ring: src.ring,
                    qsa_tail: None,
                    qsa_blocks: None,
                }),
                None => None,
            };
            kv.push(entry);
        }
        Ok(Self { pos: 0, kv })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}
