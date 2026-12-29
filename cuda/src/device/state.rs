//! Checkpoints, rewind and reset of the per-position device state.

use super::*;
use crate::{excise_kv_f16, excise_kv_q8};

pub(super) const MAX_DEVICE_CHECKPOINTS: usize = 2;

pub(super) struct VerifyDeviceState {
    pub(super) valid: bool,
    pub(super) pos: usize,
    pub(super) rope_delta: isize,
    pub(super) multimodal_prefill_end: usize,
    pub(super) short_conv: Vec<(usize, DeviceBuffer)>,
    pub(super) delta_net: Vec<(usize, DeviceBuffer, DeviceBuffer)>,
    pub(super) mamba: Vec<(usize, DeviceBuffer, DeviceBuffer)>,
    pub(super) ngram_embed: Vec<(usize, Vec<i64>, DeviceBuffer)>,
    pub(super) qsa_tail: Vec<(usize, DeviceBuffer)>,
}

pub(super) struct DeviceCheckpoint {
    pub(super) pos: usize,
    pub(super) rope_delta: isize,
    pub(super) multimodal_prefill_end: usize,
    pub(super) short_conv: Vec<(usize, Vec<u8>)>,
    pub(super) delta_net: Vec<(usize, Vec<u8>, Vec<u8>)>,
    pub(super) mamba: Vec<(usize, Vec<u8>, Vec<u8>)>,
    pub(super) ngram_embed: Vec<(usize, Vec<i64>, Vec<u8>)>,
    pub(super) qsa_tail: Vec<(usize, Vec<u8>)>,
    pub(super) ring_kv: Vec<(usize, DeviceKvSnapshot)>,
    pub(super) looped: Option<looped::LoopedCheckpoint>,
    pub(super) latent_loop: Option<latent_loop::LatentLoopCheckpoint>,
    pub(super) mistral5: Option<mistral5::Mistral5Checkpoint>,
    pub(super) mtp: Option<mtp::MtpCheckpoint>,
    pub(super) nextn_mtp: Option<nextn_mtp::NextnMtpCheckpoint>,
    pub(super) sidecar: Option<sidecar::SidecarCheckpoint>,
    pub(super) sidecar_gdn_boundaries: Vec<(usize, [bool; 3], Vec<u8>)>,
}

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::rc::Rc;

use crate::SharedEvent;
use crate::ffi;

/// Default size of one pinned host chunk in the parking pool.
pub const DEFAULT_PINNED_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const SMALL_SLICE_ALIGN: usize = 256;
const LARGE_SLICE_ALIGN: usize = 4096;
const LARGE_SLICE_THRESHOLD: usize = 64 * 1024;

/// Exact host footprint of one parked sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParkedFootprint {
    /// Device payload bytes moved by DMA.
    pub device_bytes: usize,
    /// Host-only bytes (n-gram histories) kept beside the DMA payload.
    pub host_only_bytes: usize,
    /// Total bytes charged against the parked-sequence cache cap.
    pub host_bytes: usize,
    /// Pinned chunks needed after alignment and splitting.
    pub pinned_chunks: usize,
}

#[derive(Clone, Copy)]
struct DeviceSlice {
    dev_ptr: *mut c_void,
    bytes: usize,
}

#[derive(Clone, Copy)]
struct PackedSegment {
    slice_idx: usize,
    slice_byte_offset: usize,
    chunk_slot: usize,
    chunk_offset: usize,
    len: usize,
}

fn align_up(value: usize, align: usize) -> usize {
    (value + (align - 1)) & !(align - 1)
}

struct RawPinnedChunk {
    ptr: *mut u8,
    len: usize,
}

impl RawPinnedChunk {
    fn alloc_uninit(len: usize) -> Result<Self, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let code = unsafe { ffi::cudaMallocHost(&mut ptr, len) };
        if code != ffi::CUDA_SUCCESS {
            let _ = unsafe { ffi::cudaGetLastError() };
            return Err(CudaError::from_code("cudaMallocHost", code));
        }
        if ptr.is_null() {
            return Err(CudaError::invalid(
                "cudaMallocHost",
                "runtime returned a null pointer",
            ));
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len,
        })
    }
}

impl Drop for RawPinnedChunk {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::cudaFreeHost(self.ptr.cast::<c_void>());
            }
        }
    }
}

struct PendingChunkReturn {
    chunks: Vec<usize>,
    gates: Vec<SharedEvent>,
}

pub(crate) struct StagingRing {
    chunks: [RawPinnedChunk; 2],
    in_use: [Option<SharedEvent>; 2],
    next: usize,
}

impl StagingRing {
    fn new(chunk_bytes: usize) -> Result<Self, CudaError> {
        let first = RawPinnedChunk::alloc_uninit(chunk_bytes)?;
        let second = RawPinnedChunk::alloc_uninit(chunk_bytes)?;
        Ok(Self {
            chunks: [first, second],
            in_use: [None, None],
            next: 0,
        })
    }

    fn chunk_bytes(&self) -> usize {
        self.chunks[0].len
    }

    fn acquire_slot(&mut self) -> Result<(usize, *mut u8, usize), DeviceError> {
        let idx = self.next;
        if let Some(event) = &self.in_use[idx] {
            event.synchronize()?;
        }
        self.in_use[idx] = None;
        self.next ^= 1;
        Ok((idx, self.chunks[idx].ptr, self.chunks[idx].len))
    }

    fn mark_busy(&mut self, idx: usize, event: SharedEvent) {
        self.in_use[idx] = Some(event);
    }

    fn sync_all(&mut self) -> Result<(), DeviceError> {
        let mut result = Ok(());
        for slot in &mut self.in_use {
            if let Some(event) = slot.take()
                && let Err(err) = event.synchronize()
                && result.is_ok()
            {
                result = Err(err.into());
            }
        }
        result
    }
}

impl Drop for StagingRing {
    fn drop(&mut self) {
        let _ = self.sync_all();
    }
}

/// Worker-owned pool of fixed-size page-locked host chunks.
pub struct PinnedChunkPool {
    chunk_bytes: usize,
    chunks: Vec<RawPinnedChunk>,
    free: Vec<usize>,
    pending_reclaim: VecDeque<PendingChunkReturn>,
    quarantined: Vec<usize>,
    last_error: Option<String>,
    staging: Option<StagingRing>,
}

impl PinnedChunkPool {
    /// Preallocates up to max_pinned_bytes of pinned chunks, with room for two
    /// reserved staging chunks inside that budget.
    pub fn new(max_pinned_bytes: usize, chunk_bytes: usize) -> Rc<RefCell<Self>> {
        let total_budget_chunks = max_pinned_bytes.checked_div(chunk_bytes).unwrap_or(0);
        let staging = if total_budget_chunks >= 2 {
            StagingRing::new(chunk_bytes).ok()
        } else {
            None
        };
        let staging_chunks = usize::from(staging.is_some()) * 2;
        let pool_target = total_budget_chunks.saturating_sub(staging_chunks);
        let mut chunks = Vec::with_capacity(pool_target);
        let mut free = Vec::with_capacity(pool_target);
        for idx in 0..pool_target {
            match RawPinnedChunk::alloc_uninit(chunk_bytes) {
                Ok(chunk) => {
                    chunks.push(chunk);
                    free.push(idx);
                }
                Err(_) => break,
            }
        }
        Rc::new(RefCell::new(Self {
            chunk_bytes,
            chunks,
            free,
            pending_reclaim: VecDeque::new(),
            quarantined: Vec::new(),
            last_error: None,
            staging,
        }))
    }

    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    pub fn total_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn free_chunks(&self) -> usize {
        self.free.len()
    }

    pub fn quarantined_chunks(&self) -> usize {
        self.quarantined.len()
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn chunk_ptr(&self, idx: usize) -> *mut u8 {
        self.chunks[idx].ptr
    }

    fn latch_error(&mut self, message: String) {
        if self.last_error.is_none() {
            self.last_error = Some(message);
        }
    }

    fn reclaim_ready(&mut self) {
        let count = self.pending_reclaim.len();
        for _ in 0..count {
            let Some(item) = self.pending_reclaim.pop_front() else {
                break;
            };
            let mut still_pending = Vec::new();
            let mut failed = None;
            for event in item.gates {
                match event.is_ready() {
                    Ok(true) => {}
                    Ok(false) => still_pending.push(event),
                    Err(err) => {
                        failed = Some(err.to_string());
                        break;
                    }
                }
            }
            if let Some(message) = failed {
                self.latch_error(message);
                self.quarantined.extend(item.chunks);
            } else if still_pending.is_empty() {
                self.free.extend(item.chunks);
            } else {
                self.pending_reclaim.push_back(PendingChunkReturn {
                    chunks: item.chunks,
                    gates: still_pending,
                });
            }
        }
    }

    fn try_alloc_guarded(
        pool: &Rc<RefCell<Self>>,
        needed_chunks: usize,
    ) -> Option<ChunkAllocGuard> {
        let chunks = {
            let mut pool = pool.borrow_mut();
            pool.reclaim_ready();
            if pool.free.len() < needed_chunks {
                return None;
            }
            let split_at = pool.free.len() - needed_chunks;
            pool.free.split_off(split_at)
        };
        Some(ChunkAllocGuard {
            pool: Rc::clone(pool),
            chunks,
            dma_submitted_stream: None,
        })
    }

    fn release_after(&mut self, chunks: Vec<usize>, gates: Vec<SharedEvent>) {
        if chunks.is_empty() {
            return;
        }
        let mut still_pending = Vec::new();
        for event in gates {
            match event.is_ready() {
                Ok(true) => {}
                Ok(false) => still_pending.push(event),
                Err(err) => {
                    self.latch_error(err.to_string());
                    self.quarantined.extend(chunks);
                    return;
                }
            }
        }
        if still_pending.is_empty() {
            self.free.extend(chunks);
        } else {
            self.pending_reclaim.push_back(PendingChunkReturn {
                chunks,
                gates: still_pending,
            });
        }
    }
}

impl Drop for PinnedChunkPool {
    fn drop(&mut self) {
        if let Some(staging) = self.staging.as_mut() {
            let _ = staging.sync_all();
        }
        for item in self.pending_reclaim.drain(..) {
            for event in item.gates {
                let _ = event.synchronize();
            }
        }
    }
}

struct ChunkAllocGuard {
    pool: Rc<RefCell<PinnedChunkPool>>,
    chunks: Vec<usize>,
    dma_submitted_stream: Option<ffi::CudaStream>,
}

impl ChunkAllocGuard {
    fn chunks(&self) -> &[usize] {
        &self.chunks
    }

    fn mark_dma_submitted(&mut self, stream: ffi::CudaStream) {
        self.dma_submitted_stream = Some(stream);
    }

    fn into_chunks(mut self) -> Vec<usize> {
        self.dma_submitted_stream = None;
        std::mem::take(&mut self.chunks)
    }
}

impl Drop for ChunkAllocGuard {
    fn drop(&mut self) {
        let chunks = std::mem::take(&mut self.chunks);
        if chunks.is_empty() {
            return;
        }
        let mut pool = self.pool.borrow_mut();
        if let Some(stream) = self.dma_submitted_stream {
            let code = unsafe { ffi::cudaStreamSynchronize(stream) };
            if code == ffi::CUDA_SUCCESS {
                pool.free.extend(chunks);
            } else {
                let _ = unsafe { ffi::cudaGetLastError() };
                pool.latch_error(format!(
                    "cudaStreamSynchronize failed while releasing pinned chunks: {code}"
                ));
                pool.quarantined.extend(chunks);
            }
        } else {
            pool.free.extend(chunks);
        }
    }
}

pub(crate) struct PinnedBacking {
    pool: Rc<RefCell<PinnedChunkPool>>,
    chunks: Vec<usize>,
    segments: Vec<PackedSegment>,
    park_done: Option<SharedEvent>,
    restore_leases: RefCell<Vec<SharedEvent>>,
}

impl Drop for PinnedBacking {
    fn drop(&mut self) {
        let mut gates: Vec<SharedEvent> = std::mem::take(self.restore_leases.get_mut());
        if let Some(event) = self.park_done.take() {
            gates.push(event);
        }
        let chunks = std::mem::take(&mut self.chunks);
        if let Ok(mut pool) = self.pool.try_borrow_mut() {
            pool.release_after(chunks, gates);
        }
    }
}

pub(crate) struct PageableBacking {
    data: Vec<u8>,
    slice_offsets: Vec<(usize, usize)>,
}

pub(crate) enum SnapshotBacking {
    Pinned(PinnedBacking),
    Pageable(PageableBacking),
}

struct ParkMetadata {
    pos: usize,
    recurrent_dirty: bool,
    slice_lens: Vec<usize>,
    ngram_histories: Vec<(usize, Vec<i64>)>,
    specache_layers: Vec<SpecacheHostSnapshot>,
}

/// Host-RAM snapshot of a DeviceSequenceState parked off the GPU.
pub struct ParkedDeviceSequence {
    metadata: ParkMetadata,
    backing: SnapshotBacking,
    host_bytes: usize,
    device_bytes: usize,
}

impl ParkedDeviceSequence {
    /// Sequence position at which this state was parked.
    pub fn pos(&self) -> usize {
        self.metadata.pos
    }

    /// Total host-RAM payload bytes held by this parked sequence.
    pub fn host_bytes(&self) -> usize {
        self.host_bytes
    }

    /// Device payload bytes moved by DMA when restoring this sequence.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }
}

/// Restore in flight on the copy stream.
pub struct PendingRestore {
    seq: DeviceSequenceState,
    restore_done: SharedEvent,
    _pool: Rc<RefCell<PinnedChunkPool>>,
}

impl PendingRestore {
    /// Non-blocking poll for continuous batching.
    pub fn is_ready(&self) -> Result<bool, DeviceError> {
        Ok(self.restore_done.is_ready()?)
    }

    /// Consume into a ready sequence, ordering the compute stream after the
    /// restore when it has not completed yet.
    pub fn attach_to_primary(
        self,
        model: &DeviceModel,
    ) -> Result<DeviceSequenceState, DeviceError> {
        if !self.restore_done.is_ready()? {
            self.restore_done.wait_on(model.cuda.stream)?;
        }
        Ok(self.seq)
    }
}

fn sync_stream(stream: ffi::CudaStream) -> Result<(), DeviceError> {
    let code = unsafe { ffi::cudaStreamSynchronize(stream) };
    if code == ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        let _ = unsafe { ffi::cudaGetLastError() };
        Err(CudaError::from_code("cudaStreamSynchronize", code).into())
    }
}

fn pack_slices_into_chunks(
    slices: &[DeviceSlice],
    chunk_bytes: usize,
) -> (usize, usize, Vec<PackedSegment>) {
    let mut segments = Vec::with_capacity(slices.len() + 16);
    let mut device_bytes = 0usize;
    let mut used_any = false;
    let mut cur_chunk = 0usize;
    let mut cur_off = 0usize;
    if chunk_bytes == 0 {
        return (0, 0, segments);
    }
    for (slice_idx, slice) in slices.iter().enumerate() {
        if slice.bytes == 0 {
            continue;
        }
        used_any = true;
        device_bytes += slice.bytes;
        let align = if slice.bytes >= LARGE_SLICE_THRESHOLD {
            LARGE_SLICE_ALIGN
        } else {
            SMALL_SLICE_ALIGN
        };
        if slice.bytes <= chunk_bytes {
            let offset = align_up(cur_off, align);
            if offset + slice.bytes > chunk_bytes {
                cur_chunk += 1;
                segments.push(PackedSegment {
                    slice_idx,
                    slice_byte_offset: 0,
                    chunk_slot: cur_chunk,
                    chunk_offset: 0,
                    len: slice.bytes,
                });
                cur_off = slice.bytes;
            } else {
                segments.push(PackedSegment {
                    slice_idx,
                    slice_byte_offset: 0,
                    chunk_slot: cur_chunk,
                    chunk_offset: offset,
                    len: slice.bytes,
                });
                cur_off = offset + slice.bytes;
            }
        } else {
            if cur_off > 0 {
                cur_chunk += 1;
                cur_off = 0;
            }
            let mut slice_off = 0usize;
            while slice_off < slice.bytes {
                let space = chunk_bytes - cur_off;
                let take = (slice.bytes - slice_off).min(space);
                segments.push(PackedSegment {
                    slice_idx,
                    slice_byte_offset: slice_off,
                    chunk_slot: cur_chunk,
                    chunk_offset: cur_off,
                    len: take,
                });
                slice_off += take;
                cur_off += take;
                if cur_off == chunk_bytes && slice_off < slice.bytes {
                    cur_chunk += 1;
                    cur_off = 0;
                }
            }
        }
    }
    let pinned_chunks = if used_any { cur_chunk + 1 } else { 0 };
    (device_bytes, pinned_chunks, segments)
}

fn flush_capture_batch(
    cuda: &Cuda,
    pool: &Rc<RefCell<PinnedChunkPool>>,
    ops: &mut Vec<(*const c_void, usize)>,
    pending_bytes: &mut usize,
    inflight: &mut Option<(usize, *const u8, usize, SharedEvent)>,
    data: &mut Vec<u8>,
) -> Result<(), DeviceError> {
    if *pending_bytes == 0 {
        return Ok(());
    }
    let (slot_idx, stage_ptr) = {
        let mut pool = pool.borrow_mut();
        let staging = pool
            .staging
            .as_mut()
            .ok_or_else(|| unsupported("pinned staging ring is unavailable"))?;
        let (slot_idx, stage_ptr, _) = staging.acquire_slot()?;
        (slot_idx, stage_ptr)
    };
    let mut batch = Vec::with_capacity(ops.len());
    let mut offset = 0usize;
    for &(dev_src, len) in ops.iter() {
        let dst = unsafe { stage_ptr.add(offset) }.cast::<c_void>();
        batch.push((dst, dev_src, len));
        offset += len;
    }
    unsafe { cuda.memcpy_batch_async_on(cuda.d2h_stream(), false, &batch)? };
    let event = cuda.acquire_event()?.record_on(cuda.d2h_stream())?;
    {
        let mut pool = pool.borrow_mut();
        let staging = pool
            .staging
            .as_mut()
            .ok_or_else(|| unsupported("pinned staging ring is unavailable"))?;
        staging.mark_busy(slot_idx, event.clone());
    }
    if let Some((_, prev_ptr, prev_len, prev_event)) = inflight.take() {
        prev_event.synchronize()?;
        let prev = unsafe { std::slice::from_raw_parts(prev_ptr, prev_len) };
        data.extend_from_slice(prev);
    }
    *inflight = Some((slot_idx, stage_ptr.cast_const(), *pending_bytes, event));
    ops.clear();
    *pending_bytes = 0;
    Ok(())
}

fn capture_pageable_via_staging(
    cuda: &Cuda,
    pool: &Rc<RefCell<PinnedChunkPool>>,
    slices: &[DeviceSlice],
    device_bytes: usize,
    mut slot_free_event: Option<&mut Option<SharedEvent>>,
) -> Result<PageableBacking, DeviceError> {
    let mut data: Vec<u8> = Vec::with_capacity(device_bytes);
    let mut slice_offsets = Vec::with_capacity(slices.len());
    let mut running = 0usize;
    for slice in slices {
        slice_offsets.push((running, slice.bytes));
        running += slice.bytes;
    }
    let has_staging = pool
        .try_borrow()
        .ok()
        .and_then(|pool| pool.staging.as_ref().map(|staging| staging.chunk_bytes()));
    let Some(chunk_cap) = has_staging else {
        let mut cursor = 0usize;
        let mut ops = Vec::with_capacity(slices.len());
        for slice in slices {
            if slice.bytes == 0 {
                continue;
            }
            let dst = unsafe { data.as_mut_ptr().add(cursor) }.cast::<c_void>();
            ops.push((dst, slice.dev_ptr.cast_const(), slice.bytes));
            cursor += slice.bytes;
        }
        if let Err(err) = unsafe { cuda.memcpy_batch_async_on(cuda.d2h_stream(), false, &ops) } {
            if let Some(slot_ev) = slot_free_event.as_deref_mut()
                && let Ok(event) = cuda
                    .acquire_event()
                    .and_then(|event| event.record_on(cuda.d2h_stream()))
            {
                *slot_ev = Some(event);
            } else {
                let _ = sync_stream(cuda.d2h_stream());
            }
            return Err(err.into());
        }
        if let Err(err) = sync_stream(cuda.d2h_stream()) {
            if let Some(slot_ev) = slot_free_event.as_deref_mut()
                && let Ok(event) = cuda
                    .acquire_event()
                    .and_then(|event| event.record_on(cuda.d2h_stream()))
            {
                *slot_ev = Some(event);
            } else {
                let _ = sync_stream(cuda.d2h_stream());
            }
            return Err(err);
        }
        unsafe { data.set_len(device_bytes) };
        if let Some(slot_ev) = slot_free_event.as_deref_mut() {
            *slot_ev = None;
        }
        return Ok(PageableBacking {
            data,
            slice_offsets,
        });
    };

    let mut inflight: Option<(usize, *const u8, usize, SharedEvent)> = None;
    let mut pending_ops: Vec<(*const c_void, usize)> = Vec::new();
    let mut pending_bytes = 0usize;
    let result: Result<(), DeviceError> = (|| {
        for slice in slices {
            if slice.bytes == 0 {
                continue;
            }
            let mut slice_off = 0usize;
            while slice_off < slice.bytes {
                if pending_bytes == chunk_cap {
                    flush_capture_batch(
                        cuda,
                        pool,
                        &mut pending_ops,
                        &mut pending_bytes,
                        &mut inflight,
                        &mut data,
                    )?;
                }
                let space = chunk_cap - pending_bytes;
                let take = (slice.bytes - slice_off).min(space);
                let src = unsafe { slice.dev_ptr.cast::<u8>().add(slice_off) }
                    .cast_const()
                    .cast::<c_void>();
                pending_ops.push((src, take));
                pending_bytes += take;
                slice_off += take;
            }
        }
        flush_capture_batch(
            cuda,
            pool,
            &mut pending_ops,
            &mut pending_bytes,
            &mut inflight,
            &mut data,
        )?;
        if let Some((_, prev_ptr, prev_len, prev_event)) = inflight.take() {
            prev_event.synchronize()?;
            let prev = unsafe { std::slice::from_raw_parts(prev_ptr, prev_len) };
            data.extend_from_slice(prev);
        }
        Ok(())
    })();

    if let Err(err) = result {
        if let Some(slot_ev) = slot_free_event.as_deref_mut()
            && let Ok(event) = cuda
                .acquire_event()
                .and_then(|event| event.record_on(cuda.d2h_stream()))
        {
            *slot_ev = Some(event);
        } else {
            let _ = sync_stream(cuda.d2h_stream());
        }
        return Err(err);
    }
    debug_assert_eq!(data.len(), device_bytes);
    if let Some(slot_ev) = slot_free_event {
        *slot_ev = None;
    }
    Ok(PageableBacking {
        data,
        slice_offsets,
    })
}

fn restore_pageable_via_staging(
    cuda: &Cuda,
    pool: &Rc<RefCell<PinnedChunkPool>>,
    pageable: &PageableBacking,
    dst_slices: &[DeviceSlice],
) -> Result<SharedEvent, DeviceError> {
    if dst_slices.len() != pageable.slice_offsets.len() {
        return Err(shape(
            "restore_parked_sequence",
            "pageable slice count mismatch",
        ));
    }
    let has_staging = pool
        .try_borrow()
        .ok()
        .and_then(|pool| pool.staging.as_ref().map(|staging| staging.chunk_bytes()));
    let Some(chunk_cap) = has_staging else {
        let mut ops = Vec::with_capacity(dst_slices.len());
        for (slice, &(offset, len)) in dst_slices.iter().zip(pageable.slice_offsets.iter()) {
            if slice.bytes != len {
                return Err(shape("restore_parked_sequence", "slice byte mismatch"));
            }
            if len == 0 {
                continue;
            }
            let src = unsafe { pageable.data.as_ptr().add(offset) }.cast::<c_void>();
            ops.push((slice.dev_ptr, src, len));
        }
        unsafe { cuda.memcpy_batch_async_on(cuda.h2d_stream(), true, &ops)? };
        sync_stream(cuda.h2d_stream())?;
        return Ok(cuda.acquire_event()?.record_on(cuda.h2d_stream())?);
    };

    let mut ops: Vec<(*mut c_void, usize, usize)> = Vec::new();
    let mut batch_bytes = 0usize;
    let mut last_event: Option<SharedEvent> = None;
    let flush = |ops: &mut Vec<(*mut c_void, usize, usize)>,
                 batch_bytes: &mut usize,
                 last_event: &mut Option<SharedEvent>|
     -> Result<(), DeviceError> {
        if *batch_bytes == 0 {
            return Ok(());
        }
        let (slot_idx, stage_ptr) = {
            let mut pool = pool.borrow_mut();
            let staging = pool
                .staging
                .as_mut()
                .ok_or_else(|| unsupported("pinned staging ring is unavailable"))?;
            let (slot_idx, stage_ptr, _) = staging.acquire_slot()?;
            (slot_idx, stage_ptr)
        };
        let mut dma_batch = Vec::with_capacity(ops.len());
        let mut stage_off = 0usize;
        for &(dev_dst, host_off, len) in ops.iter() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pageable.data.as_ptr().add(host_off),
                    stage_ptr.add(stage_off),
                    len,
                );
            }
            let src = unsafe { stage_ptr.add(stage_off) }.cast::<c_void>();
            dma_batch.push((dev_dst, src.cast_const(), len));
            stage_off += len;
        }
        unsafe { cuda.memcpy_batch_async_on(cuda.h2d_stream(), true, &dma_batch)? };
        let event = cuda.acquire_event()?.record_on(cuda.h2d_stream())?;
        {
            let mut pool = pool.borrow_mut();
            let staging = pool
                .staging
                .as_mut()
                .ok_or_else(|| unsupported("pinned staging ring is unavailable"))?;
            staging.mark_busy(slot_idx, event.clone());
        }
        *last_event = Some(event);
        ops.clear();
        *batch_bytes = 0;
        Ok(())
    };

    for (slice, &(base_off, len)) in dst_slices.iter().zip(pageable.slice_offsets.iter()) {
        if slice.bytes != len {
            return Err(shape("restore_parked_sequence", "slice byte mismatch"));
        }
        let mut rem_off = 0usize;
        while rem_off < len {
            if batch_bytes == chunk_cap {
                flush(&mut ops, &mut batch_bytes, &mut last_event)?;
            }
            let space = chunk_cap - batch_bytes;
            let take = (len - rem_off).min(space);
            let dev_dst = unsafe { slice.dev_ptr.cast::<u8>().add(rem_off) }.cast::<c_void>();
            ops.push((dev_dst, base_off + rem_off, take));
            batch_bytes += take;
            rem_off += take;
        }
    }
    flush(&mut ops, &mut batch_bytes, &mut last_event)?;
    match last_event {
        Some(event) => Ok(event),
        None => Ok(cuda.acquire_event()?.record_on(cuda.h2d_stream())?),
    }
}

impl DeviceModel {
    /// Clear the position and the recurrent states (short-conv and DeltaNet).
    /// KV rows are not zeroed: attention only reads positions that were written
    /// at or before the current one.
    pub fn reset(&mut self) -> Result<(), DeviceError> {
        self.pos = 0;
        self.rope_delta = 0;
        self.multimodal_prefill_end = 0;
        self.checkpoints.clear();
        self.clear_pending_verify();
        self.scratch.host_dense_decode.drain();
        self.last_verify_rollback_mode = VerifyRollbackMode::None;
        for layer in &mut self.layers {
            if let Some(conv) = &mut layer.short_conv {
                scale_f32_in_place(&self.cuda, &mut conv.state, 0.0)?;
            }
            if let Some(dn) = &mut layer.delta_net {
                scale_f32_in_place(&self.cuda, &mut dn.conv_state, 0.0)?;
                scale_f32_in_place(&self.cuda, &mut dn.recurrent_state, 0.0)?;
            }
            if let Some(m) = &mut layer.mamba {
                scale_f32_in_place(&self.cuda, &mut m.conv_state, 0.0)?;
                scale_f32_in_place(&self.cuda, &mut m.ssm_state, 0.0)?;
            }
            if let Some(ngram) = &mut layer.ngram_embed {
                ngram.reset(&self.cuda)?;
            }
        }
        if let Some(looped) = &mut self.looped {
            looped.reset(&self.cuda)?;
        }
        if let Some(ll) = &mut self.latent_loop {
            ll.reset(&self.cuda)?;
        }
        if let Some(m5) = &mut self.mistral5 {
            m5.reset(&self.cuda)?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.reset(&self.cuda)?;
        }
        if let Some(nextn) = &mut self.nextn_mtp {
            nextn.reset(&self.cuda)?;
        }
        if let Some(cap) = &mut self.sidecar_capture {
            cap.reset(&self.cuda)?;
        }
        if let Some(sc_drafter) = &mut self.sidecar {
            sc_drafter.reset(&self.cuda)?;
        }
        self.last_sidecar_drafted = None;
        if let Some(sc) = self.specache.as_deref_mut() {
            sc.discard_pending_d2h()?;
        }
        for cache in self.kv.iter_mut().flatten() {
            if let Some(tail) = &mut cache.qsa_tail {
                scale_f32_in_place(&self.cuda, tail, 0.0)?;
            }
            if let DeviceKvStorage::Specache(sc) = &mut cache.storage {
                sc.reset();
            }
        }
        Ok(())
    }

    pub(super) fn has_non_kv_state(&self) -> bool {
        self.looped.is_some()
            || self.latent_loop.is_some()
            || self.mistral5.is_some()
            || self.mtp.is_some()
            || self.nextn_mtp.is_some()
            || self.layers.iter().any(|l| {
                l.short_conv.is_some()
                    || l.delta_net.is_some()
                    || l.mamba.is_some()
                    || l.ngram_embed.is_some()
                    || l.attention
                        .as_ref()
                        .is_some_and(|a| a.qsa_indexer.is_some())
            })
    }

    pub(super) fn has_wrapped_cache(&self) -> bool {
        self.kv
            .iter()
            .flatten()
            .any(|c| c.ring && self.pos > c.cache_len)
            || self
                .looped
                .as_deref()
                .is_some_and(|l| l.kv_would_overflow_ring(&self.layers, self.pos))
    }

    /// True when the model holds recurrent, QSA, looped, MTP, or ring-KV state
    /// that needs a turn-boundary checkpoint to rewind across edits or thinking tags.
    pub fn needs_checkpoint(&self) -> bool {
        self.has_non_kv_state()
            || self.kv.iter().flatten().any(|c| c.ring)
            || self
                .looped
                .as_deref()
                .is_some_and(looped::DeviceLooped::has_ring_kv)
            || self
                .sidecar
                .as_deref()
                .is_some_and(sidecar::DeviceSidecarDrafter::has_ring_kv)
    }

    /// Snapshots mutable device recurrent, QSA-tail, looped, MTP, and ring-KV
    /// state into host RAM at the current position.
    pub fn checkpoint(&mut self) -> Result<(), DeviceError> {
        let ckpt = self.snapshot()?;
        let pos = ckpt.pos;
        self.checkpoints.retain(|c| c.pos < pos);
        self.checkpoints.push(ckpt);
        while self.checkpoints.len() > MAX_DEVICE_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        Ok(())
    }

    /// Whether the model's recurrent/ngram/QSA-tail verify state can be saved
    /// and restored via async device-to-device copies without host sync.
    pub(super) fn can_use_verify_device_state(&self) -> bool {
        self.looped.is_none()
            && self.latent_loop.is_none()
            && self.mistral5.is_none()
            && self.mtp.is_none()
            && self.kv.iter().flatten().all(|c| !c.ring)
    }

    /// Device bytes required to allocate `VerifyDeviceState` across all layers.
    pub(super) fn verify_device_state_bytes(&self) -> usize {
        let mut bytes = 0usize;
        for layer in &self.layers {
            if let Some(conv) = &layer.short_conv {
                bytes = bytes.saturating_add(conv.state.byte_len());
            }
            if let Some(dn) = &layer.delta_net {
                bytes = bytes
                    .saturating_add(dn.conv_state.byte_len())
                    .saturating_add(dn.recurrent_state.byte_len());
            }
            if let Some(m) = &layer.mamba {
                bytes = bytes
                    .saturating_add(m.conv_state.byte_len())
                    .saturating_add(m.ssm_state.byte_len());
            }
            if let Some(ngram) = &layer.ngram_embed {
                bytes = bytes.saturating_add(ngram.conv_state.byte_len());
            }
        }
        for cache in self.kv.iter().flatten() {
            if let Some(tail) = &cache.qsa_tail {
                bytes = bytes.saturating_add(tail.byte_len());
            }
        }
        bytes
    }

    /// Saves recurrent, ngram, and QSA-tail state into reusable device buffers
    /// via async D2D copies (no host allocation, no PCIe D2H, no stream sync).
    pub(super) fn save_verify_device_state(&mut self) -> Result<(), DeviceError> {
        if self.verify_device_state.is_none() {
            let needed = self.verify_device_state_bytes();
            let (free, _) = self.cuda.mem_info()?;
            if free < needed.saturating_add(PREFILL_WORKSPACE_HEADROOM) {
                return Err(CudaError::invalid(
                    "verify_device_state",
                    format!(
                        "insufficient free VRAM for verify checkpoint ({free} B < {} B)",
                        needed.saturating_add(PREFILL_WORKSPACE_HEADROOM)
                    ),
                )
                .into());
            }
            let mut short_conv = Vec::new();
            let mut delta_net = Vec::new();
            let mut mamba = Vec::new();
            let mut ngram_embed = Vec::new();
            for (i, layer) in self.layers.iter().enumerate() {
                if let Some(conv) = &layer.short_conv {
                    short_conv.push((
                        i,
                        self.cuda
                            .alloc_typed(conv.state.dtype(), conv.state.len())?,
                    ));
                }
                if let Some(dn) = &layer.delta_net {
                    delta_net.push((
                        i,
                        self.cuda
                            .alloc_typed(dn.conv_state.dtype(), dn.conv_state.len())?,
                        self.cuda
                            .alloc_typed(dn.recurrent_state.dtype(), dn.recurrent_state.len())?,
                    ));
                }
                if let Some(m) = &layer.mamba {
                    mamba.push((
                        i,
                        self.cuda
                            .alloc_typed(m.conv_state.dtype(), m.conv_state.len())?,
                        self.cuda
                            .alloc_typed(m.ssm_state.dtype(), m.ssm_state.len())?,
                    ));
                }
                if let Some(ngram) = &layer.ngram_embed {
                    ngram_embed.push((
                        i,
                        vec![0i64; ngram.inner.history.len()],
                        self.cuda
                            .alloc_typed(ngram.conv_state.dtype(), ngram.conv_state.len())?,
                    ));
                }
            }
            let mut qsa_tail = Vec::new();
            for (i, cache) in self.kv.iter().enumerate() {
                if let Some(cache) = cache
                    && let Some(tail) = &cache.qsa_tail
                {
                    qsa_tail.push((i, self.cuda.alloc_typed(tail.dtype(), tail.len())?));
                }
            }
            self.verify_device_state = Some(VerifyDeviceState {
                valid: false,
                pos: self.pos,
                rope_delta: self.rope_delta,
                multimodal_prefill_end: self.multimodal_prefill_end,
                short_conv,
                delta_net,
                mamba,
                ngram_embed,
                qsa_tail,
            });
            if let Err(err) = super::ensure_prefill_headroom(&self.cuda) {
                self.verify_device_state = None;
                return Err(err.into());
            }
        }
        let state = self
            .verify_device_state
            .as_mut()
            .expect("verify_device_state initialized");
        state.valid = false;
        state.pos = self.pos;
        state.rope_delta = self.rope_delta;
        state.multimodal_prefill_end = self.multimodal_prefill_end;
        for (i, dst) in &state.short_conv {
            if let Some(conv) = &self.layers[*i].short_conv {
                super::looped::copy_d2d(&self.cuda, dst, 0, &conv.state, 0, conv.state.len())?;
            }
        }
        for (i, dst_conv, dst_rec) in &state.delta_net {
            if let Some(dn) = &self.layers[*i].delta_net {
                super::looped::copy_d2d(
                    &self.cuda,
                    dst_conv,
                    0,
                    &dn.conv_state,
                    0,
                    dn.conv_state.len(),
                )?;
                super::looped::copy_d2d(
                    &self.cuda,
                    dst_rec,
                    0,
                    &dn.recurrent_state,
                    0,
                    dn.recurrent_state.len(),
                )?;
            }
        }
        for (i, dst_conv, dst_ssm) in &state.mamba {
            if let Some(m) = &self.layers[*i].mamba {
                super::looped::copy_d2d(
                    &self.cuda,
                    dst_conv,
                    0,
                    &m.conv_state,
                    0,
                    m.conv_state.len(),
                )?;
                super::looped::copy_d2d(
                    &self.cuda,
                    dst_ssm,
                    0,
                    &m.ssm_state,
                    0,
                    m.ssm_state.len(),
                )?;
            }
        }
        for (i, dst_hist, dst_conv) in &mut state.ngram_embed {
            if let Some(ngram) = &self.layers[*i].ngram_embed {
                dst_hist.clear();
                dst_hist.extend_from_slice(&ngram.inner.history);
                super::looped::copy_d2d(
                    &self.cuda,
                    dst_conv,
                    0,
                    &ngram.conv_state,
                    0,
                    ngram.conv_state.len(),
                )?;
            }
        }
        for (i, dst) in &state.qsa_tail {
            if let Some(cache) = &self.kv[*i]
                && let Some(tail) = &cache.qsa_tail
            {
                super::looped::copy_d2d(&self.cuda, dst, 0, tail, 0, tail.len())?;
            }
        }
        state.valid = true;
        Ok(())
    }

    pub(super) fn disarm_verify_device_state(&mut self) {
        if let Some(state) = &mut self.verify_device_state {
            state.valid = false;
        }
    }

    pub(super) fn clear_pending_verify(&mut self) {
        self.verify_block = None;
        self.disarm_verify_device_state();
        self.disarm_hybrid_rollback();
        if let Some(looped) = self.looped.as_deref_mut() {
            looped.clear_verify_state();
        }
        if !self.preserve_sidecar_verify {
            self.last_sidecar_commit = None;
            if let Some(cap) = self.sidecar_capture.as_mut() {
                for ring in &mut cap.gdn_boundaries {
                    ring.verify_rows = 0;
                }
            }
        }
    }

    /// Restores recurrent, ngram, and QSA-tail state from the device-resident
    /// verify checkpoint via async D2D copies.
    ///
    /// When `specache_rewind_pos` is `Some(pos)`, SpeCache layers rewind to
    /// `pos` instead of `state.pos` so accepted verify rows stay intact when
    /// hybrid replay or snapshot rollback skips attention replay.
    pub(super) fn restore_verify_device_state(
        &mut self,
        specache_rewind_pos: Option<usize>,
    ) -> Result<usize, DeviceError> {
        let mut state = self
            .verify_device_state
            .take()
            .ok_or_else(|| shape("restore_verify_device_state", "no saved verify state"))?;
        if !state.valid {
            self.verify_device_state = Some(state);
            return Err(shape(
                "restore_verify_device_state",
                "no saved verify state",
            ));
        }
        state.valid = false;
        let res = (|| -> Result<usize, DeviceError> {
            for (i, src) in &state.short_conv {
                if let Some(conv) = &self.layers[*i].short_conv {
                    super::looped::copy_d2d(&self.cuda, &conv.state, 0, src, 0, src.len())?;
                }
            }
            for (i, src_conv, src_rec) in &state.delta_net {
                if let Some(dn) = &self.layers[*i].delta_net {
                    super::looped::copy_d2d(
                        &self.cuda,
                        &dn.conv_state,
                        0,
                        src_conv,
                        0,
                        src_conv.len(),
                    )?;
                    super::looped::copy_d2d(
                        &self.cuda,
                        &dn.recurrent_state,
                        0,
                        src_rec,
                        0,
                        src_rec.len(),
                    )?;
                }
            }
            for (i, src_conv, src_ssm) in &state.mamba {
                if let Some(m) = &self.layers[*i].mamba {
                    super::looped::copy_d2d(
                        &self.cuda,
                        &m.conv_state,
                        0,
                        src_conv,
                        0,
                        src_conv.len(),
                    )?;
                    super::looped::copy_d2d(
                        &self.cuda,
                        &m.ssm_state,
                        0,
                        src_ssm,
                        0,
                        src_ssm.len(),
                    )?;
                }
            }
            for (i, src_hist, src_conv) in &state.ngram_embed {
                if let Some(ngram) = &mut self.layers[*i].ngram_embed {
                    ngram.inner.history.copy_from_slice(src_hist);
                    super::looped::copy_d2d(
                        &self.cuda,
                        &ngram.conv_state,
                        0,
                        src_conv,
                        0,
                        src_conv.len(),
                    )?;
                }
            }
            for (i, src) in &state.qsa_tail {
                if let Some(cache) = &self.kv[*i]
                    && let Some(tail) = &cache.qsa_tail
                {
                    super::looped::copy_d2d(&self.cuda, tail, 0, src, 0, src.len())?;
                }
            }
            if let Some(sc) = self.specache.as_deref_mut() {
                let target = specache_rewind_pos.unwrap_or(state.pos);
                rewind_specache_layers(&self.cuda, &mut self.kv, sc, target)?;
            }
            self.pos = state.pos;
            self.rope_delta = state.rope_delta;
            self.multimodal_prefill_end = state.multimodal_prefill_end;
            Ok(state.pos)
        })();
        self.verify_device_state = Some(state);
        res
    }

    /// Copies the recurrent, QSA-tail, looped, MTP and ring-KV state at the
    /// current position into host RAM.
    pub(super) fn snapshot(&self) -> Result<DeviceCheckpoint, DeviceError> {
        let mut short_conv = Vec::new();
        let mut delta_net = Vec::new();
        let mut mamba = Vec::new();
        let mut ngram_embed = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                short_conv.push((i, conv.state.snapshot_bytes_async(&self.cuda)?));
            }
            if let Some(dn) = &layer.delta_net {
                delta_net.push((
                    i,
                    dn.conv_state.snapshot_bytes_async(&self.cuda)?,
                    dn.recurrent_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
            if let Some(m) = &layer.mamba {
                mamba.push((
                    i,
                    m.conv_state.snapshot_bytes_async(&self.cuda)?,
                    m.ssm_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
            if let Some(ngram) = &layer.ngram_embed {
                ngram_embed.push((
                    i,
                    ngram.inner.history.clone(),
                    ngram.conv_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
        }
        let mut qsa_tail = Vec::new();
        let mut ring_kv = Vec::new();
        for (i, cache) in self.kv.iter().enumerate() {
            let Some(cache) = cache else { continue };
            if let Some(tail) = &cache.qsa_tail {
                qsa_tail.push((i, tail.snapshot_bytes_async(&self.cuda)?));
            }
            if cache.ring {
                ring_kv.push((
                    i,
                    DeviceKvSnapshot::capture_async(&cache.storage, &self.cuda)?,
                ));
            }
        }
        let looped = self
            .looped
            .as_deref()
            .map(|l| l.checkpoint_async(&self.cuda))
            .transpose()?;
        let latent_loop = self
            .latent_loop
            .as_deref()
            .map(|ll| ll.checkpoint_async(&self.cuda))
            .transpose()?;
        let mistral5 = self
            .mistral5
            .as_deref()
            .map(|m5| m5.checkpoint_async(&self.cuda))
            .transpose()?;
        let mtp = self
            .mtp
            .as_deref()
            .map(|m| m.checkpoint_async(&self.cuda))
            .transpose()?;
        let nextn_mtp = self
            .nextn_mtp
            .as_deref()
            .map(|m| m.checkpoint_async(&self.cuda))
            .transpose()?;
        let sidecar = self
            .sidecar
            .as_deref()
            .map(|sc| sc.checkpoint_async(&self.cuda))
            .transpose()?
            .flatten();
        let mut sidecar_gdn_boundaries = Vec::new();
        if let Some(cap) = self.sidecar_capture.as_ref() {
            for ring in &cap.gdn_boundaries {
                sidecar_gdn_boundaries.push((
                    ring.layer,
                    ring.valid,
                    ring.buf.snapshot_bytes_async(&self.cuda)?,
                ));
            }
        }
        self.cuda.synchronize()?;

        Ok(DeviceCheckpoint {
            pos: self.pos,
            rope_delta: self.rope_delta,
            multimodal_prefill_end: self.multimodal_prefill_end,
            short_conv,
            delta_net,
            mamba,
            ngram_embed,
            qsa_tail,
            ring_kv,
            looped,
            latent_loop,
            mistral5,
            mtp,
            nextn_mtp,
            sidecar,
            sidecar_gdn_boundaries,
        })
    }

    pub(super) fn restore_checkpoint(&mut self, idx: usize) -> Result<usize, DeviceError> {
        // The list is moved out for the restore, which needs `self` mutably.
        let checkpoints = std::mem::take(&mut self.checkpoints);
        let restored = self.restore_snapshot(&checkpoints[idx]);
        self.checkpoints = checkpoints;
        let pos = restored?;
        self.checkpoints.truncate(idx + 1);
        Ok(pos)
    }

    /// Writes a snapshot's state back to the device and moves to its position.
    pub(super) fn restore_snapshot(
        &mut self,
        ckpt: &DeviceCheckpoint,
    ) -> Result<usize, DeviceError> {
        self.restore_snapshot_inner(ckpt, false)
    }

    pub(super) fn restore_snapshot_preserving_sidecar(
        &mut self,
        ckpt: &DeviceCheckpoint,
    ) -> Result<usize, DeviceError> {
        self.restore_snapshot_inner(ckpt, true)
    }

    fn restore_snapshot_inner(
        &mut self,
        ckpt: &DeviceCheckpoint,
        preserve_sidecar: bool,
    ) -> Result<usize, DeviceError> {
        self.clear_pending_verify();
        for (i, state) in &ckpt.short_conv {
            if let Some(conv) = &mut self.layers[*i].short_conv {
                conv.state.upload_bytes_at(&self.cuda, 0, state)?;
            }
        }
        for (i, conv_state, rec_state) in &ckpt.delta_net {
            if let Some(dn) = &mut self.layers[*i].delta_net {
                dn.conv_state.upload_bytes_at(&self.cuda, 0, conv_state)?;
                dn.recurrent_state
                    .upload_bytes_at(&self.cuda, 0, rec_state)?;
            }
        }
        for (i, conv_state, ssm_state) in &ckpt.mamba {
            if let Some(m) = &mut self.layers[*i].mamba {
                m.conv_state.upload_bytes_at(&self.cuda, 0, conv_state)?;
                m.ssm_state.upload_bytes_at(&self.cuda, 0, ssm_state)?;
            }
        }
        for (i, history, conv_state) in &ckpt.ngram_embed {
            if let Some(ngram) = &mut self.layers[*i].ngram_embed {
                ngram.inner.history.copy_from_slice(history);
                ngram
                    .conv_state
                    .upload_bytes_at(&self.cuda, 0, conv_state)?;
            }
        }
        for (i, tail) in &ckpt.qsa_tail {
            if let Some(cache) = &mut self.kv[*i]
                && let Some(dst) = &mut cache.qsa_tail
            {
                dst.upload_bytes_at(&self.cuda, 0, tail)?;
            }
        }
        for (i, snap) in &ckpt.ring_kv {
            if let Some(cache) = &mut self.kv[*i] {
                snap.restore_async(&mut cache.storage, &self.cuda)?;
            }
        }
        if let (Some(looped), Some(saved)) = (&mut self.looped, &ckpt.looped) {
            looped.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let (Some(ll), Some(saved)) = (&mut self.latent_loop, &ckpt.latent_loop) {
            ll.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let (Some(m5), Some(saved)) = (&mut self.mistral5, &ckpt.mistral5) {
            m5.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let (Some(mtp), Some(saved)) = (&mut self.mtp, &ckpt.mtp) {
            mtp.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let (Some(nextn), Some(saved)) = (&mut self.nextn_mtp, &ckpt.nextn_mtp) {
            nextn.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let Some(cap) = self.sidecar_capture.as_mut() {
            for (layer, valid, bytes) in &ckpt.sidecar_gdn_boundaries {
                if let Some(ring) = cap.gdn_boundaries.iter_mut().find(|r| r.layer == *layer) {
                    ring.buf.upload_bytes_at(&self.cuda, 0, bytes)?;
                    ring.valid = *valid;
                    if !preserve_sidecar {
                        ring.verify_rows = 0;
                    }
                }
            }
        }
        let restored_sidecar = if !preserve_sidecar
            && let (Some(sc_drafter), Some(saved)) = (self.sidecar.as_deref_mut(), &ckpt.sidecar)
        {
            sc_drafter.restore_checkpoint_async(&self.cuda, saved)?;
            true
        } else {
            false
        };
        if let Some(sc) = self.specache.as_deref_mut() {
            rewind_specache_layers(&self.cuda, &mut self.kv, sc, ckpt.pos)?;
        }
        self.cuda.synchronize()?;

        self.pos = ckpt.pos;
        self.rope_delta = ckpt.rope_delta;
        self.multimodal_prefill_end = ckpt.multimodal_prefill_end;
        if !preserve_sidecar {
            if !restored_sidecar && let Some(sc_drafter) = self.sidecar.as_deref_mut() {
                if ckpt.pos == 0 {
                    sc_drafter.reset(&self.cuda)?;
                } else {
                    sc_drafter.truncate(&self.cuda, ckpt.pos)?;
                }
            }
            self.last_sidecar_drafted = None;
        }
        Ok(ckpt.pos)
    }

    /// Moves back to `pos` when the KV rows before it are still intact.
    ///
    /// Checkpoints past `pos` belong to the abandoned continuation. Keeping
    /// them would let a later rewind, once a ring cache has wrapped, restore
    /// ring KV from that continuation instead of the current one.
    pub(super) fn rewind_kv_only(&mut self, pos: usize) {
        self.rewind_kv_only_inner(pos, false);
    }

    pub(super) fn rewind_kv_only_preserving_sidecar(&mut self, pos: usize) {
        self.rewind_kv_only_inner(pos, true);
    }

    fn rewind_kv_only_inner(&mut self, pos: usize, preserve_sidecar: bool) {
        self.clear_pending_verify();
        if let Some(sc) = self.specache.as_deref_mut()
            && let Err(err) = rewind_specache_layers(&self.cuda, &mut self.kv, sc, pos)
        {
            self.reset_error = Some(err);
            return;
        }
        if !preserve_sidecar {
            if pos == 0 {
                if let Some(cap) = self.sidecar_capture.as_mut()
                    && let Err(err) = cap.reset(&self.cuda)
                {
                    self.reset_error = Some(err);
                    return;
                }
                if let Some(sc_drafter) = self.sidecar.as_deref_mut()
                    && let Err(err) = sc_drafter.reset(&self.cuda)
                {
                    self.reset_error = Some(err);
                    return;
                }
            } else if let Some(sc_drafter) = self.sidecar.as_deref_mut()
                && let Err(err) = sc_drafter.truncate(&self.cuda, pos)
            {
                self.reset_error = Some(err);
                return;
            }
            self.last_sidecar_drafted = None;
        }
        self.pos = pos;
        if pos == 0 {
            self.rope_delta = 0;
            self.multimodal_prefill_end = 0;
        }
        self.checkpoints.retain(|c| c.pos <= pos);
    }

    /// Highest position `<= pos` that [`Self::rewind_to`] can preserve without
    /// discarding the live session (pure read-only query).
    pub fn live_rewind_target(&self, pos: usize) -> usize {
        if pos >= self.pos {
            return self.pos;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            if pos > 0 && self.rope_delta != 0 && pos < self.multimodal_prefill_end {
                return 0;
            }
            return pos;
        }
        self.checkpoints
            .iter()
            .rev()
            .find(|c| {
                c.pos <= pos
                    && (c.pos == 0 || self.rope_delta == 0 || c.pos >= self.multimodal_prefill_end)
            })
            .map_or(0, |c| c.pos)
    }

    /// Highest saved checkpoint strictly before the current live position, if
    /// any. Lets `mantle serve` park a pre-thinking checkpoint alongside the
    /// live end-of-turn state before a side request resets the session.
    pub fn latest_checkpoint_pos(&self) -> Option<usize> {
        self.checkpoints
            .iter()
            .rev()
            .find(|c| {
                c.pos > 0
                    && c.pos < self.pos
                    && (self.rope_delta == 0 || c.pos >= self.multimodal_prefill_end)
            })
            .map(|c| c.pos)
    }

    /// True when the model has no recurrent, looped, or ring-KV state so any
    /// parked snapshot can be rewound to a shorter common prefix after restore.
    pub fn can_arbitrary_rewind_any(&self) -> bool {
        !self.has_non_kv_state() && !self.has_sidecar() && self.kv.iter().flatten().all(|k| !k.ring)
    }

    /// Rewinds to the highest valid state at or before `pos`, restoring a saved
    /// checkpoint when recurrent, QSA, looped, MTP, or wrapped ring-KV state
    /// prevents arbitrary-position rewind.
    pub fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        if pos > self.pos {
            return None;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            if pos > 0 && self.rope_delta != 0 && pos < self.multimodal_prefill_end {
                return None;
            }
            if self
                .sidecar
                .as_deref()
                .is_some_and(sidecar::DeviceSidecarDrafter::has_wrapped_kv)
                && let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos)
            {
                return match self.restore_checkpoint(idx) {
                    Ok(restored) => Some(restored),
                    Err(err) => {
                        self.reset_error = Some(err);
                        None
                    }
                };
            }
            self.rewind_kv_only(pos);
            return self.reset_error.is_none().then_some(pos);
        }
        let idx = self.checkpoints.iter().rposition(|c| {
            c.pos <= pos
                && (c.pos == 0 || self.rope_delta == 0 || c.pos >= self.multimodal_prefill_end)
        })?;
        match self.restore_checkpoint(idx) {
            Ok(restored) => Some(restored),
            Err(err) => {
                self.reset_error = Some(err);
                None
            }
        }
    }

    /// Move back to `pos`, keeping the KV rows before it; the rows after are
    /// overwritten as new positions arrive. Returns `true` when non-recurrent
    /// and unwrapped, or when an exact checkpoint exists at `pos`.
    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos {
            return false;
        }
        if pos > 0 && self.rope_delta != 0 && pos < self.multimodal_prefill_end {
            return false;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            if self
                .sidecar
                .as_deref()
                .is_some_and(sidecar::DeviceSidecarDrafter::has_wrapped_kv)
                && let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos)
            {
                return match self.restore_checkpoint(idx) {
                    Ok(_) => {
                        if pos == 0 {
                            self.rope_delta = 0;
                            self.multimodal_prefill_end = 0;
                        }
                        true
                    }
                    Err(err) => {
                        self.reset_error = Some(err);
                        false
                    }
                };
            }
            self.rewind_kv_only(pos);
            return self.reset_error.is_none();
        }
        let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos) else {
            return false;
        };
        match self.restore_checkpoint(idx) {
            Ok(_) => {
                if pos == 0 {
                    self.rope_delta = 0;
                    self.multimodal_prefill_end = 0;
                }
                true
            }
            Err(err) => {
                self.reset_error = Some(err);
                false
            }
        }
    }

    /// True when mid-history KV excision is supported on this device model.
    pub fn can_excise_kv(&self) -> bool {
        !self.specache_enabled
            && self.kv_type != DeviceKvType::Fp4
            && !self.needs_checkpoint()
            && !self.has_sidecar()
            && self.rope_delta == 0
    }

    /// Excise KV rows `[cut_start, cut_end)` across all KV-owning attention
    /// layers on the GPU, rotating surviving tail keys by `R(-(cut_end - cut_start))`.
    pub fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> Result<usize, DeviceError> {
        if self.rope_delta != 0 {
            return Err(unsupported("cannot excise KV with active MRoPE rope_delta"));
        }
        if !self.can_excise_kv() {
            return Err(unsupported(
                "excise_kv requires unwrapped full-attention caches without recurrent state",
            ));
        }
        if cut_start < mantle_engine::kv::MIN_EXCISE_SINK_TOKENS {
            return Err(shape(
                "excise_kv",
                format!(
                    "cut_start ({cut_start}) must preserve at least {} attention-sink tokens",
                    mantle_engine::kv::MIN_EXCISE_SINK_TOKENS
                ),
            ));
        }
        if cut_start >= cut_end || cut_end > self.pos {
            return Err(shape(
                "excise_kv",
                format!(
                    "invalid range [{cut_start}, {cut_end}) for pos {}",
                    self.pos
                ),
            ));
        }
        let cur_len = self.pos;
        let delta = cut_end - cut_start;
        for (layer, cache_slot) in self.layers.iter().zip(self.kv.iter_mut()) {
            let Some(attn) = layer.attention.as_ref() else {
                continue;
            };
            if !attn.owns_kv {
                continue;
            }
            let Some(cache) = cache_slot.as_mut() else {
                continue;
            };
            let (inv_freq, half) = if attn.apply_rope && attn.rope_half > 0 {
                (Some(attn.rope_inv_freq.as_ref()), attn.rope_half)
            } else {
                (None, 0)
            };
            match &mut cache.storage {
                DeviceKvStorage::F16 { k, v } => {
                    excise_kv_f16(
                        &self.cuda,
                        k,
                        v,
                        inv_freq,
                        cut_start,
                        cut_end,
                        cur_len,
                        attn.kv_heads,
                        attn.head_dim,
                        half,
                    )?;
                }
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    blocks_per_row,
                } => {
                    excise_kv_q8(
                        &self.cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        inv_freq,
                        cut_start,
                        cut_end,
                        cur_len,
                        attn.kv_heads,
                        attn.head_dim,
                        half,
                        *blocks_per_row,
                    )?;
                }
                DeviceKvStorage::Fp4 { .. } => {
                    return Err(unsupported("excise_kv does not support FP4 KV cache"));
                }
                DeviceKvStorage::Specache(_) => {
                    return Err(unsupported("excise_kv does not support SpeCache"));
                }
            }
        }
        self.pos -= delta;
        self.checkpoints.clear();
        self.clear_pending_verify();
        self.graphs.invalidate_state_graphs();
        Ok(delta)
    }

    fn validate_park_slot(&self, op: &str, seq: &DeviceSequenceState) -> Result<(), DeviceError> {
        if seq.kv.len() != self.kv.len() {
            return Err(shape(
                op,
                format!("expected {} KV slots, got {}", self.kv.len(), seq.kv.len()),
            ));
        }
        if seq.short_conv.len() != self.layers.len()
            || seq.delta_net.len() != self.layers.len()
            || seq.mamba.len() != self.layers.len()
            || seq.ngram.len() != self.layers.len()
        {
            return Err(shape(
                op,
                format!(
                    "expected {} recurrent slots, got {} short-conv, {} DeltaNet, {} Mamba and {} n-gram",
                    self.layers.len(),
                    seq.short_conv.len(),
                    seq.delta_net.len(),
                    seq.mamba.len(),
                    seq.ngram.len()
                ),
            ));
        }
        for (i, (model_kv, seq_kv)) in self.kv.iter().zip(seq.kv.iter()).enumerate() {
            match (model_kv, seq_kv) {
                (None, None) => {}
                (Some(model_kv), Some(seq_kv)) => {
                    if model_kv.qsa_tail.is_some() != seq_kv.qsa_tail.is_some()
                        || model_kv.qsa_blocks.is_some() != seq_kv.qsa_blocks.is_some()
                    {
                        return Err(shape(op, format!("layer {i}: QSA slot mismatch")));
                    }
                }
                _ => return Err(shape(op, format!("layer {i}: KV slot mismatch"))),
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.short_conv.is_some() != seq.short_conv[i].is_some() {
                return Err(shape(op, format!("layer {i}: short-conv slot mismatch")));
            }
            if layer.delta_net.is_some() != seq.delta_net[i].is_some() {
                return Err(shape(op, format!("layer {i}: DeltaNet slot mismatch")));
            }
            if layer.mamba.is_some() != seq.mamba[i].is_some() {
                return Err(shape(op, format!("layer {i}: Mamba slot mismatch")));
            }
            if layer.ngram_embed.is_some() != seq.ngram[i].is_some() {
                return Err(shape(op, format!("layer {i}: n-gram slot mismatch")));
            }
        }
        match (self.looped.as_deref(), seq.looped.as_ref()) {
            (Some(looped), Some(seq_looped)) => looped.validate_sequence_state(op, seq_looped)?,
            (None, None) => {}
            _ => return Err(shape(op, "looped sequence state mismatch")),
        }
        match (self.latent_loop.as_deref(), seq.latent_loop.as_ref()) {
            (Some(ll), Some(seq_ll)) => ll.validate_sequence_state(op, seq_ll)?,
            (None, None) => {}
            _ => return Err(shape(op, "latent-loop sequence state mismatch")),
        }
        match (self.mistral5.as_deref(), seq.mistral5.as_ref()) {
            (Some(m5), Some(seq_m5)) => m5.validate_sequence_state(op, seq_m5)?,
            (None, None) => {}
            _ => return Err(shape(op, "mistral5 sequence state mismatch")),
        }
        Ok(())
    }

    fn walk_park_layout(
        &self,
        seq: &DeviceSequenceState,
    ) -> Result<(Vec<DeviceSlice>, usize), DeviceError> {
        let mut slices = Vec::with_capacity(128);
        let mut host_only_bytes = 0usize;
        let mut push = |buf: &DeviceBuffer, bytes: usize| -> Result<(), DeviceError> {
            if bytes == 0 {
                return Ok(());
            }
            if bytes > buf.byte_len() {
                return Err(shape(
                    "park_sequence",
                    format!(
                        "slice of {bytes} bytes exceeds buffer capacity {}",
                        buf.byte_len()
                    ),
                ));
            }
            slices.push(DeviceSlice {
                dev_ptr: buf.raw_pointer(),
                bytes,
            });
            Ok(())
        };
        for (i, slot) in seq.kv.iter().enumerate() {
            let Some(seq_kv) = slot else {
                continue;
            };
            push_kv_park_slices(seq_kv, seq.pos, &mut push)?;
            if let Some(tail) = &seq_kv.qsa_tail {
                push(tail, tail.byte_len())?;
            }
            if let Some(blocks) = &seq_kv.qsa_blocks {
                let live_elems = self
                    .layers
                    .get(i)
                    .and_then(|layer| layer.attention.as_ref())
                    .and_then(|attn| attn.qsa_indexer.as_ref())
                    .map_or(0, |qsa| {
                        (seq.pos / qsa.compress_ratio)
                            .saturating_mul(qsa.head_dim)
                            .min(blocks.len())
                    });
                push(blocks, live_elems.saturating_mul(4))?;
            }
        }
        for buf in seq.short_conv.iter().flatten() {
            push(buf, buf.byte_len())?;
        }
        for dn in seq.delta_net.iter().flatten() {
            push(&dn.conv_state, dn.conv_state.byte_len())?;
            push(&dn.recurrent_state, dn.recurrent_state.byte_len())?;
        }
        for m in seq.mamba.iter().flatten() {
            push(&m.conv_state, m.conv_state.byte_len())?;
            push(&m.ssm_state, m.ssm_state.byte_len())?;
        }
        for ng in seq.ngram.iter().flatten() {
            host_only_bytes = host_only_bytes
                .checked_add(ng.history.len().saturating_mul(std::mem::size_of::<i64>()))
                .ok_or_else(|| shape("park_sequence", "n-gram history bytes overflow"))?;
            push(&ng.conv_state, ng.conv_state.byte_len())?;
        }
        if let Some(looped) = &seq.looped {
            looped.walk_park_layout(seq.pos, &mut push)?;
        }
        if let Some(ll) = &seq.latent_loop {
            ll.walk_park_layout(seq.pos, &mut push)?;
        }
        if let Some(m5) = &seq.mistral5 {
            m5.walk_park_layout(seq.pos, &mut push)?;
        }
        Ok((slices, host_only_bytes))
    }

    fn walk_live_park_layout(&self, pos: usize) -> Result<(Vec<DeviceSlice>, usize), DeviceError> {
        let mut slices = Vec::with_capacity(128);
        let mut host_only_bytes = 0usize;
        let mut push = |buf: &DeviceBuffer, bytes: usize| -> Result<(), DeviceError> {
            if bytes == 0 {
                return Ok(());
            }
            if bytes > buf.byte_len() {
                return Err(shape(
                    "park_live_sequence",
                    format!(
                        "slice of {bytes} bytes exceeds buffer capacity {}",
                        buf.byte_len()
                    ),
                ));
            }
            slices.push(DeviceSlice {
                dev_ptr: buf.raw_pointer(),
                bytes,
            });
            Ok(())
        };
        for (i, slot) in self.kv.iter().enumerate() {
            let Some(live_kv) = slot else {
                continue;
            };
            match &live_kv.storage {
                DeviceKvStorage::Specache(sc) => {
                    host_only_bytes = host_only_bytes
                        .checked_add(sc.snapshot_host_bytes(pos))
                        .ok_or_else(|| {
                            shape("park_live_sequence", "SpeCache host bytes overflow")
                        })?;
                    if let Some((buf, bytes)) = sc.k_proxy_park_slice(pos) {
                        push(buf, bytes)?;
                    }
                    if let Some((buf, bytes)) = sc.calib_park_slice() {
                        push(buf, bytes)?;
                    }
                }
                _ => push_kv_park_slices(live_kv, pos, &mut push)?,
            }
            if let Some(tail) = &live_kv.qsa_tail {
                push(tail, tail.byte_len())?;
            }
            if let Some(blocks) = &live_kv.qsa_blocks {
                let live_elems = self
                    .layers
                    .get(i)
                    .and_then(|layer| layer.attention.as_ref())
                    .and_then(|attn| attn.qsa_indexer.as_ref())
                    .map_or(0, |qsa| {
                        (pos / qsa.compress_ratio)
                            .saturating_mul(qsa.head_dim)
                            .min(blocks.len())
                    });
                push(blocks, live_elems.saturating_mul(4))?;
            }
        }
        for layer in &self.layers {
            if let Some(conv) = &layer.short_conv {
                push(&conv.state, conv.state.byte_len())?;
            }
        }
        for layer in &self.layers {
            if let Some(dn) = &layer.delta_net {
                push(&dn.conv_state, dn.conv_state.byte_len())?;
                push(&dn.recurrent_state, dn.recurrent_state.byte_len())?;
            }
        }
        for layer in &self.layers {
            if let Some(m) = &layer.mamba {
                push(&m.conv_state, m.conv_state.byte_len())?;
                push(&m.ssm_state, m.ssm_state.byte_len())?;
            }
        }
        for layer in &self.layers {
            if let Some(ng) = &layer.ngram_embed {
                host_only_bytes = host_only_bytes
                    .checked_add(
                        ng.inner
                            .history
                            .len()
                            .saturating_mul(std::mem::size_of::<i64>()),
                    )
                    .ok_or_else(|| shape("park_live_sequence", "n-gram history bytes overflow"))?;
                push(&ng.conv_state, ng.conv_state.byte_len())?;
            }
        }
        if let Some(looped) = self.looped.as_deref() {
            looped.walk_live_park_layout(pos, &mut push)?;
        }
        if let Some(ll) = self.latent_loop.as_deref() {
            ll.walk_live_park_layout(pos, &mut push)?;
        }
        if let Some(m5) = self.mistral5.as_deref() {
            m5.walk_live_park_layout(pos, &mut push)?;
        }
        Ok((slices, host_only_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_slices_to_backing(
        &self,
        pool: &Rc<RefCell<PinnedChunkPool>>,
        slices: &[DeviceSlice],
        device_bytes: usize,
        pinned_chunks: usize,
        segments: Vec<PackedSegment>,
        evict_for_chunks: &mut dyn FnMut(usize),
        slot_free_event: Option<&mut Option<SharedEvent>>,
        wait_primary_stream: bool,
    ) -> Result<SnapshotBacking, DeviceError> {
        let step_done = self.cuda.acquire_event()?.record_on(self.cuda.stream)?;
        step_done.wait_on(self.cuda.d2h_stream())?;

        let total_chunks = pool.borrow().total_chunks();
        let mut guard = if pinned_chunks <= total_chunks {
            let mut guard = PinnedChunkPool::try_alloc_guarded(pool, pinned_chunks);
            if guard.is_none() && pinned_chunks > 0 {
                evict_for_chunks(pinned_chunks);
                guard = PinnedChunkPool::try_alloc_guarded(pool, pinned_chunks);
            }
            guard
        } else {
            None
        };

        if let Some(mut chunk_guard) = guard.take() {
            let mut ops = Vec::with_capacity(segments.len());
            {
                let pool_ref = pool.borrow();
                for segment in &segments {
                    let slice = slices[segment.slice_idx];
                    let src = unsafe { slice.dev_ptr.cast::<u8>().add(segment.slice_byte_offset) }
                        .cast_const()
                        .cast::<c_void>();
                    let dst = unsafe {
                        pool_ref
                            .chunk_ptr(chunk_guard.chunks()[segment.chunk_slot])
                            .add(segment.chunk_offset)
                    }
                    .cast::<c_void>();
                    ops.push((dst, src, segment.len));
                }
            }
            chunk_guard.mark_dma_submitted(self.cuda.d2h_stream());
            unsafe {
                self.cuda
                    .memcpy_batch_async_on(self.cuda.d2h_stream(), false, &ops)?;
            }
            let d2h_done = self
                .cuda
                .acquire_event()?
                .record_on(self.cuda.d2h_stream())?;
            if let Some(slot_ev) = slot_free_event {
                *slot_ev = Some(d2h_done.clone());
            }
            if wait_primary_stream {
                d2h_done.wait_on(self.cuda.stream)?;
            }
            let chunks = chunk_guard.into_chunks();
            return Ok(SnapshotBacking::Pinned(PinnedBacking {
                pool: Rc::clone(pool),
                chunks,
                segments,
                park_done: Some(d2h_done),
                restore_leases: RefCell::new(Vec::new()),
            }));
        }

        let pageable =
            capture_pageable_via_staging(&self.cuda, pool, slices, device_bytes, slot_free_event)?;
        Ok(SnapshotBacking::Pageable(pageable))
    }

    fn restore_backing_to_slices(
        &self,
        pool: &Rc<RefCell<PinnedChunkPool>>,
        parked: &ParkedDeviceSequence,
        dst_slices: &[DeviceSlice],
    ) -> Result<SharedEvent, DeviceError> {
        if dst_slices.len() != parked.metadata.slice_lens.len() {
            return Err(shape(
                "restore_parked_sequence",
                format!(
                    "slice count mismatch: target {}, parked {}",
                    dst_slices.len(),
                    parked.metadata.slice_lens.len()
                ),
            ));
        }
        let mut dst_device_bytes = 0usize;
        for (slice, &want) in dst_slices.iter().zip(parked.metadata.slice_lens.iter()) {
            if slice.bytes != want {
                return Err(shape(
                    "restore_parked_sequence",
                    format!("slice byte mismatch: target {}, parked {want}", slice.bytes),
                ));
            }
            dst_device_bytes += slice.bytes;
        }
        if dst_device_bytes != parked.device_bytes {
            return Err(shape(
                "restore_parked_sequence",
                format!(
                    "restore byte mismatch: target {dst_device_bytes}, parked {}",
                    parked.device_bytes
                ),
            ));
        }
        match &parked.backing {
            SnapshotBacking::Pinned(pinned) => {
                if let Some(park_done) = &pinned.park_done
                    && !park_done.is_ready()?
                {
                    park_done.wait_on(self.cuda.h2d_stream())?;
                }
                let mut ops = Vec::with_capacity(pinned.segments.len());
                {
                    let pool_ref = pinned.pool.borrow();
                    for segment in &pinned.segments {
                        let dst = unsafe {
                            dst_slices[segment.slice_idx]
                                .dev_ptr
                                .cast::<u8>()
                                .add(segment.slice_byte_offset)
                        }
                        .cast::<c_void>();
                        let src = unsafe {
                            pool_ref
                                .chunk_ptr(pinned.chunks[segment.chunk_slot])
                                .add(segment.chunk_offset)
                        }
                        .cast_const()
                        .cast::<c_void>();
                        ops.push((dst, src, segment.len));
                    }
                }
                if let Err(err) = unsafe {
                    self.cuda
                        .memcpy_batch_async_on(self.cuda.h2d_stream(), true, &ops)
                } {
                    let _ = sync_stream(self.cuda.h2d_stream());
                    return Err(err.into());
                }
                let restore_done = match self
                    .cuda
                    .acquire_event()
                    .and_then(|event| event.record_on(self.cuda.h2d_stream()))
                {
                    Ok(event) => event,
                    Err(err) => {
                        let _ = sync_stream(self.cuda.h2d_stream());
                        return Err(err.into());
                    }
                };
                {
                    let mut leases = pinned.restore_leases.borrow_mut();
                    leases.retain(|event| !matches!(event.is_ready(), Ok(true)));
                    leases.push(restore_done.clone());
                }
                Ok(restore_done)
            }
            SnapshotBacking::Pageable(pageable) => {
                match restore_pageable_via_staging(&self.cuda, pool, pageable, dst_slices) {
                    Ok(event) => Ok(event),
                    Err(err) => {
                        let _ = sync_stream(self.cuda.h2d_stream());
                        Err(err)
                    }
                }
            }
        }
    }

    /// Blocks until all compute and copy streams have drained.
    pub fn drain_copy_streams(&self) -> Result<(), DeviceError> {
        Ok(self.cuda.drain_all_streams()?)
    }

    /// Exact host footprint of parking seq into chunks of chunk_bytes.
    pub fn estimate_parked_footprint(
        &self,
        seq: &DeviceSequenceState,
        chunk_bytes: usize,
    ) -> Result<ParkedFootprint, DeviceError> {
        let (slices, host_only_bytes) = self.walk_park_layout(seq)?;
        let (device_bytes, pinned_chunks, _) = pack_slices_into_chunks(&slices, chunk_bytes);
        Ok(ParkedFootprint {
            device_bytes,
            host_only_bytes,
            host_bytes: device_bytes + host_only_bytes,
            pinned_chunks,
        })
    }

    /// Exact host footprint of parking the live single-request state without
    /// allocating a second VRAM sequence slot.
    pub fn estimate_live_parked_footprint(
        &self,
        chunk_bytes: usize,
    ) -> Result<ParkedFootprint, DeviceError> {
        if self.rope_delta != 0
            || self.mtp.is_some()
            || self.nextn_mtp.is_some()
            || self.has_sidecar()
        {
            return Err(unsupported(
                "live sequence parking is unsupported with active MRoPE delta, MTP, or sidecar",
            ));
        }
        let (slices, host_only_bytes) = self.walk_live_park_layout(self.pos)?;
        let (device_bytes, pinned_chunks, _) = pack_slices_into_chunks(&slices, chunk_bytes);
        Ok(ParkedFootprint {
            device_bytes,
            host_only_bytes,
            host_bytes: device_bytes + host_only_bytes,
            pinned_chunks,
        })
    }

    /// Snapshots the live single-request VRAM (and SpeCache host) state into
    /// pinned host RAM without allocating any extra VRAM or clearing `self`.
    /// Orders `self.cuda.stream` after the D2H event so subsequent rewinds or
    /// resets cannot overwrite live buffers while DMA is reading them.
    pub fn park_live_sequence_async(
        &mut self,
        pool: &Rc<RefCell<PinnedChunkPool>>,
        evict_for_chunks: &mut dyn FnMut(usize),
    ) -> Result<ParkedDeviceSequence, DeviceError> {
        if self.rope_delta != 0
            || self.mtp.is_some()
            || self.nextn_mtp.is_some()
            || self.has_sidecar()
        {
            return Err(unsupported(
                "live sequence parking is unsupported with active MRoPE delta, MTP, or sidecar",
            ));
        }
        if let Some(sc) = self.specache.as_deref_mut() {
            flush_pending_d2h_all(&mut self.kv, sc)?;
        }
        let pos = self.pos;
        let (slices, host_only_bytes) = self.walk_live_park_layout(pos)?;
        let chunk_bytes = pool.borrow().chunk_bytes();
        let (device_bytes, pinned_chunks, segments) = pack_slices_into_chunks(&slices, chunk_bytes);
        let footprint = ParkedFootprint {
            device_bytes,
            host_only_bytes,
            host_bytes: device_bytes + host_only_bytes,
            pinned_chunks,
        };
        let specache_layers: Vec<SpecacheHostSnapshot> = self
            .kv
            .iter()
            .flatten()
            .filter_map(|kv| match &kv.storage {
                DeviceKvStorage::Specache(sc) => Some(sc.snapshot_host(pos)),
                _ => None,
            })
            .collect();
        let metadata = ParkMetadata {
            pos,
            recurrent_dirty: false,
            slice_lens: slices.iter().map(|slice| slice.bytes).collect(),
            ngram_histories: self
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| {
                    l.ngram_embed
                        .as_ref()
                        .map(|ng| (i, ng.inner.history.clone()))
                })
                .collect(),
            specache_layers,
        };
        let backing = self.capture_slices_to_backing(
            pool,
            &slices,
            footprint.device_bytes,
            pinned_chunks,
            segments,
            evict_for_chunks,
            None,
            true,
        )?;
        Ok(ParkedDeviceSequence {
            metadata,
            backing,
            host_bytes: footprint.host_bytes,
            device_bytes: footprint.device_bytes,
        })
    }

    /// Restores a parked sequence directly into `self`'s live VRAM (and
    /// SpeCache host) state without allocating a second VRAM slot, keeping the
    /// fast single-request CUDA-graphed decode path active.
    pub fn restore_live_sequence(
        &mut self,
        pool: &Rc<RefCell<PinnedChunkPool>>,
        parked: &ParkedDeviceSequence,
    ) -> Result<(), DeviceError> {
        if self.rope_delta != 0
            || self.mtp.is_some()
            || self.nextn_mtp.is_some()
            || self.has_sidecar()
        {
            return Err(unsupported(
                "live sequence restore is unsupported with active MRoPE delta, MTP, or sidecar",
            ));
        }
        let has_specache_kv = self
            .kv
            .iter()
            .flatten()
            .any(|k| matches!(k.storage, DeviceKvStorage::Specache(_)));
        if has_specache_kv != !parked.metadata.specache_layers.is_empty() {
            return Err(shape("restore_live_sequence", "SpeCache snapshot mismatch"));
        }
        let pos = parked.metadata.pos;
        for dst_kv in self.kv.iter().flatten() {
            if !dst_kv.ring && pos > dst_kv.cache_len {
                return Err(DeviceError::ContextExceeded {
                    pos: pos - 1,
                    max: dst_kv.cache_len,
                });
            }
        }
        if let Some(looped) = self.looped.as_deref() {
            looped.check_live_restore_context(pos)?;
        }
        if let Some(ll) = self.latent_loop.as_deref() {
            ll.check_live_restore_context(pos)?;
        }
        if let Some(m5) = self.mistral5.as_deref() {
            m5.check_live_restore_context(pos)?;
        }
        if let Some(sc) = self.specache.as_deref_mut() {
            sc.discard_pending_d2h()?;
        }
        let stream_done = self.cuda.acquire_event()?.record_on(self.cuda.stream)?;
        stream_done.wait_on(self.cuda.h2d_stream())?;

        let (dst_slices, _) = self.walk_live_park_layout(pos)?;
        let restore_done = self.restore_backing_to_slices(pool, parked, &dst_slices)?;
        if !restore_done.is_ready()? {
            restore_done.wait_on(self.cuda.stream)?;
        }
        for (idx, history) in &parked.metadata.ngram_histories {
            let ng = self
                .layers
                .get_mut(*idx)
                .and_then(|l| l.ngram_embed.as_mut())
                .ok_or_else(|| shape("restore_live_sequence", "missing n-gram slot"))?;
            if ng.inner.history.len() != history.len() {
                return Err(shape(
                    "restore_live_sequence",
                    "n-gram history shape mismatch",
                ));
            }
            ng.inner.history.copy_from_slice(history);
        }
        if let Some(shared) = self.specache.as_deref_mut() {
            for snap in &parked.metadata.specache_layers {
                let Some(Some(kv_slot)) = self.kv.get_mut(snap.kv_index) else {
                    return Err(shape("restore_live_sequence", "missing SpeCache KV slot"));
                };
                let DeviceKvStorage::Specache(sc_layer) = &mut kv_slot.storage else {
                    return Err(shape("restore_live_sequence", "expected SpeCache storage"));
                };
                sc_layer.restore_host_and_seed(&self.cuda, shared, snap)?;
            }
            shared.wait_miss_h2d()?;
        }
        self.pos = pos;
        self.rope_delta = 0;
        self.multimodal_prefill_end = 0;
        self.checkpoints.clear();
        self.clear_pending_verify();
        self.graphs.invalidate_state_graphs();
        Ok(())
    }

    /// Snapshot seq into pinned host chunks, falling back to pageable staging.
    /// Snapshot a live `seq` into pinned host RAM without consuming it, so
    /// concurrently admitted batch requests can restore its prefilled prefix
    /// while `seq` continues decoding. Orders the primary stream after the
    /// async D2H event so subsequent decode steps cannot race the snapshot.
    pub fn snapshot_active_sequence_async(
        &self,
        pool: &Rc<RefCell<PinnedChunkPool>>,
        seq: &mut DeviceSequenceState,
        evict_for_chunks: &mut dyn FnMut(usize),
    ) -> Result<ParkedDeviceSequence, DeviceError> {
        let parked = self.park_sequence_async(pool, seq, evict_for_chunks)?;
        seq.wait_slot_ready_on(self.cuda.stream)?;
        Ok(parked)
    }

    pub fn park_sequence_async(
        &self,
        pool: &Rc<RefCell<PinnedChunkPool>>,
        seq: &mut DeviceSequenceState,
        evict_for_chunks: &mut dyn FnMut(usize),
    ) -> Result<ParkedDeviceSequence, DeviceError> {
        if self.specache_enabled {
            return Err(unsupported(
                "sequence parking is not supported when SpeCache is enabled",
            ));
        }
        self.validate_park_slot("park_sequence", seq)?;
        let (slices, host_only_bytes) = self.walk_park_layout(seq)?;
        let chunk_bytes = pool.borrow().chunk_bytes();
        let (device_bytes, pinned_chunks, segments) = pack_slices_into_chunks(&slices, chunk_bytes);
        let footprint = ParkedFootprint {
            device_bytes,
            host_only_bytes,
            host_bytes: device_bytes + host_only_bytes,
            pinned_chunks,
        };
        let metadata = ParkMetadata {
            pos: seq.pos,
            recurrent_dirty: seq.recurrent_dirty,
            slice_lens: slices.iter().map(|slice| slice.bytes).collect(),
            ngram_histories: seq
                .ngram
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| slot.as_ref().map(|ng| (i, ng.history.clone())))
                .collect(),
            specache_layers: Vec::new(),
        };
        let backing = self.capture_slices_to_backing(
            pool,
            &slices,
            footprint.device_bytes,
            pinned_chunks,
            segments,
            evict_for_chunks,
            Some(&mut seq.slot_free_event),
            false,
        )?;
        Ok(ParkedDeviceSequence {
            metadata,
            backing,
            host_bytes: footprint.host_bytes,
            device_bytes: footprint.device_bytes,
        })
    }

    /// Restore a parked sequence asynchronously onto the H2D stream.
    pub fn restore_parked_sequence_async(
        &self,
        pool: &Rc<RefCell<PinnedChunkPool>>,
        parked: &ParkedDeviceSequence,
        mut target: DeviceSequenceState,
    ) -> Result<PendingRestore, DeviceError> {
        if self.specache_enabled || !parked.metadata.specache_layers.is_empty() {
            return Err(unsupported(
                "sequence parking is not supported when SpeCache is enabled",
            ));
        }
        self.validate_park_slot("restore_parked_sequence", &target)?;
        for dst_kv in target.kv.iter().flatten() {
            if !dst_kv.ring && parked.metadata.pos > dst_kv.cache_len {
                return Err(DeviceError::ContextExceeded {
                    pos: parked.metadata.pos - 1,
                    max: dst_kv.cache_len,
                });
            }
        }
        if let Some(looped) = &target.looped {
            looped.check_restore_context(parked.metadata.pos)?;
        }
        if let Some(ll) = &target.latent_loop {
            ll.check_restore_context(parked.metadata.pos)?;
        }
        if let Some(m5) = &target.mistral5 {
            m5.check_restore_context(parked.metadata.pos)?;
        }
        target.wait_slot_ready_on(self.cuda.h2d_stream())?;
        target.pos = parked.metadata.pos;
        target.recurrent_dirty = parked.metadata.recurrent_dirty;
        for (idx, history) in &parked.metadata.ngram_histories {
            let ng = target
                .ngram
                .get_mut(*idx)
                .and_then(Option::as_mut)
                .ok_or_else(|| shape("restore_parked_sequence", "missing n-gram slot"))?;
            if ng.history.len() != history.len() {
                return Err(shape(
                    "restore_parked_sequence",
                    "n-gram history shape mismatch",
                ));
            }
            ng.history.copy_from_slice(history);
        }
        let (dst_slices, _) = self.walk_park_layout(&target)?;
        let restore_done = self.restore_backing_to_slices(pool, parked, &dst_slices)?;
        Ok(PendingRestore {
            seq: target,
            restore_done,
            _pool: Rc::clone(pool),
        })
    }
}
pub(super) fn push_kv_park_slices(
    seq_kv: &DeviceKv,
    pos: usize,
    push: &mut impl FnMut(&DeviceBuffer, usize) -> Result<(), DeviceError>,
) -> Result<(), DeviceError> {
    let rows = seq_kv.live_rows(pos);
    match &seq_kv.storage {
        DeviceKvStorage::F16 { k, v } => {
            let elems = rows
                .checked_mul(seq_kv.kv_stride)
                .ok_or_else(|| shape("park_sequence", "KV row count overflow"))?;
            let bytes = elems
                .checked_mul(2)
                .ok_or_else(|| shape("park_sequence", "KV byte count overflow"))?;
            push(k, bytes)?;
            push(v, bytes)?;
        }
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => {
            let elems = rows
                .checked_mul(seq_kv.kv_stride)
                .ok_or_else(|| shape("park_sequence", "KV row count overflow"))?;
            let scale_elems = rows
                .checked_mul(*blocks_per_row)
                .ok_or_else(|| shape("park_sequence", "scale count overflow"))?;
            let scale_bytes = scale_elems
                .checked_mul(4)
                .ok_or_else(|| shape("park_sequence", "scale byte count overflow"))?;
            push(k, elems)?;
            push(k_scales, scale_bytes)?;
            push(v, elems)?;
            push(v_scales, scale_bytes)?;
        }
        DeviceKvStorage::Fp4 {
            k,
            k_scales,
            v,
            v_scales,
            groups_per_row,
        } => {
            let packed_bytes = rows
                .checked_mul(seq_kv.kv_stride / 2)
                .ok_or_else(|| shape("park_sequence", "FP4 KV byte count overflow"))?;
            let scale_bytes = rows
                .checked_mul(*groups_per_row)
                .ok_or_else(|| shape("park_sequence", "FP4 scale byte count overflow"))?;
            push(k, packed_bytes)?;
            push(k_scales, scale_bytes)?;
            push(v, packed_bytes)?;
            push(v_scales, scale_bytes)?;
        }
        DeviceKvStorage::Specache(_) => {
            return Err(unsupported(
                "sequence parking is not supported when SpeCache is enabled",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(bytes: usize) -> DeviceSlice {
        DeviceSlice {
            dev_ptr: std::ptr::null_mut(),
            bytes,
        }
    }

    #[test]
    fn packing_splits_large_slices_and_aligns_small_ones() {
        const CHUNK: usize = 16 * 1024 * 1024;
        let slices = vec![
            slice(100),
            slice(0),
            slice(100),
            slice(32 * 1024 * 1024),
            slice(17),
        ];
        let (device_bytes, chunks, segments) = pack_slices_into_chunks(&slices, CHUNK);
        assert_eq!(device_bytes, 100 + 100 + 32 * 1024 * 1024 + 17);
        assert_eq!(chunks, 4);
        assert_eq!(segments.iter().map(|s| s.len).sum::<usize>(), device_bytes);
        assert_eq!(segments[0].chunk_slot, 0);
        assert_eq!(segments[0].chunk_offset, 0);
        assert_eq!(segments[1].chunk_slot, 0);
        assert_eq!(segments[1].chunk_offset, SMALL_SLICE_ALIGN);
        let large: Vec<_> = segments.iter().filter(|s| s.slice_idx == 3).collect();
        assert_eq!(large.len(), 2);
        assert_eq!(large[0].chunk_offset, 0);
        assert_eq!(large[0].len, CHUNK);
        assert_eq!(large[1].slice_byte_offset, CHUNK);
        assert_eq!(large[1].len, CHUNK);
        for segment in &segments {
            assert!(segment.chunk_slot < chunks);
            assert!(segment.chunk_offset + segment.len <= CHUNK);
        }
    }

    #[test]
    fn zero_byte_slices_need_no_chunks() {
        let (device_bytes, chunks, segments) =
            pack_slices_into_chunks(&[slice(0), slice(0)], DEFAULT_PINNED_CHUNK_BYTES);
        assert_eq!(device_bytes, 0);
        assert_eq!(chunks, 0);
        assert!(segments.is_empty());
    }
}
