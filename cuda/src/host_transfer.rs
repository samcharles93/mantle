//! Pinned host staging, copy stream, event and two-bank transfer helpers.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{CudaError, DeviceBuffer, check};

/// `cudaHostAllocWriteCombined`: bypasses CPU cache on H2D-only staging writes,
/// eliminating read-for-ownership traffic on host RAM during expert streaming.
pub(crate) const CUDA_HOST_ALLOC_WRITE_COMBINED: u32 = 0x04;

unsafe extern "C" {
    fn cudaHostAlloc(ptr: *mut *mut std::ffi::c_void, size: usize, flags: u32) -> i32;
}

/// Page-locked write-combined host byte buffer for asynchronous H2D expert transfers.
pub(crate) struct PinnedByteBuffer {
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
}

impl PinnedByteBuffer {
    pub(crate) fn alloc(bytes: usize) -> Result<Self, CudaError> {
        const OP: &str = "cudaHostAlloc (expert stage)";
        if bytes == 0 {
            return Err(CudaError::invalid(OP, "staging size must be non-zero"));
        }
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter and `bytes > 0`.
        let mut code = unsafe { cudaHostAlloc(&mut raw, bytes, CUDA_HOST_ALLOC_WRITE_COMBINED) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot before fallback.
            let _ = unsafe { ffi::cudaGetLastError() };
            raw = std::ptr::null_mut();
            // SAFETY: fallback to default page-locked host allocation.
            code = unsafe { ffi::cudaMallocHost(&mut raw, bytes) };
            if code != ffi::CUDA_SUCCESS {
                // SAFETY: clears sticky thread-local error slot on failure.
                let _ = unsafe { ffi::cudaGetLastError() };
            }
        }
        check(code, OP)?;
        if raw.is_null() {
            return Err(CudaError::invalid(OP, "runtime returned a null pointer"));
        }
        Ok(Self {
            ptr: raw.cast::<u8>(),
            len: bytes,
        })
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr.cast_const()
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was allocated for `self.len` bytes by `cudaMallocHost`
        // and is uniquely borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedByteBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `cudaMallocHost` and is freed once here.
            unsafe {
                ffi::cudaFreeHost(self.ptr.cast());
            }
        }
    }
}

/// Non-blocking CUDA stream dedicated to host-to-device expert DMA transfers.
pub(crate) struct CopyStream {
    pub(crate) raw: ffi::CudaStream,
}

impl CopyStream {
    pub(crate) fn new() -> Result<Self, CudaError> {
        const OP: &str = "cudaStreamCreateWithFlags";
        let mut raw: ffi::CudaStream = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter.
        let code =
            unsafe { ffi::cudaStreamCreateWithFlags(&mut raw, ffi::CUDA_STREAM_NON_BLOCKING) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, OP)?;
        if raw.is_null() {
            return Err(CudaError::invalid(OP, "runtime returned a null stream"));
        }
        Ok(Self { raw })
    }

    pub(crate) fn upload_u8_at(
        &self,
        dst: &DeviceBuffer,
        byte_offset: usize,
        src: *const u8,
        bytes: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D expert pool)";
        if bytes == 0 {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(OP, "destination range overflows"))?;
        if end > dst.byte_len() {
            return Err(CudaError::invalid(OP, "destination range outside buffer"));
        }
        let base = dst.u8_ptr(OP)?;
        // SAFETY: `byte_offset + bytes <= dst.byte_len()` was validated above,
        // `src` points into a live pinned staging buffer, and `self.raw` is live.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                base.add(byte_offset).cast(),
                src.cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                self.raw,
            )
        };
        check(code, OP)
    }

    pub(crate) fn upload_u16_at(
        &self,
        dst: &DeviceBuffer,
        elem_offset: usize,
        src: *const u8,
        bytes: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D expert scales)";
        if bytes == 0 {
            return Ok(());
        }
        if !bytes.is_multiple_of(2) {
            return Err(CudaError::invalid(OP, "scale byte length must be even"));
        }
        let byte_offset = elem_offset
            .checked_mul(2)
            .ok_or_else(|| CudaError::invalid(OP, "scale offset overflows"))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(OP, "scale destination range overflows"))?;
        if end > dst.byte_len() {
            return Err(CudaError::invalid(OP, "scale range outside buffer"));
        }
        let base = dst.u16_ptr(OP)?;
        // SAFETY: `elem_offset * 2 + bytes <= dst.byte_len()` was validated above,
        // `src` points into a live pinned staging buffer, and `self.raw` is live.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                base.add(elem_offset).cast(),
                src.cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                self.raw,
            )
        };
        check(code, OP)
    }
}

impl Drop for CopyStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` came from `cudaStreamCreateWithFlags` and is freed once.
            unsafe {
                ffi::cudaStreamDestroy(self.raw);
            }
        }
    }
}

/// Non-timing CUDA event coordinating the H2D copy stream and compute stream.
pub(crate) struct AsyncEvent {
    pub(crate) raw: ffi::CudaEvent,
}

impl AsyncEvent {
    pub(crate) fn new() -> Result<Self, CudaError> {
        const OP: &str = "cudaEventCreateWithFlags (moe stream)";
        let mut raw: ffi::CudaEvent = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter.
        let code =
            unsafe { ffi::cudaEventCreateWithFlags(&mut raw, ffi::CUDA_EVENT_DISABLE_TIMING) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, OP)?;
        if raw.is_null() {
            return Err(CudaError::invalid(OP, "runtime returned a null event"));
        }
        Ok(Self { raw })
    }

    pub(crate) fn record(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.raw` and `stream` are live CUDA handles.
        check(
            unsafe { ffi::cudaEventRecord(self.raw, stream) },
            "cudaEventRecord",
        )
    }

    pub(crate) fn wait_on(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.raw` and `stream` are live CUDA handles.
        check(
            unsafe { ffi::cudaStreamWaitEvent(stream, self.raw, 0) },
            "cudaStreamWaitEvent",
        )
    }

    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        // SAFETY: `self.raw` is a live CUDA event handle.
        check(
            unsafe { ffi::cudaEventSynchronize(self.raw) },
            "cudaEventSynchronize",
        )
    }
}

impl Drop for AsyncEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` came from `cudaEventCreateWithFlags` and is destroyed once.
            unsafe {
                ffi::cudaEventDestroy(self.raw);
            }
        }
    }
}

/// Shared two-bank pinned staging and copy stream for overlapped MoE prefill
/// expert streaming. Owned by [`TableRoutedBatchScratch`] so one pair of
/// pinned staging buffers serves every host-routed layer in the model.
pub(crate) struct StreamTransfer {
    pub(crate) stream: CopyStream,
    pub(crate) stages: [Option<PinnedByteBuffer>; 2],
    pub(crate) h2d_done: [AsyncEvent; 2],
    pub(crate) h2d_pending: [bool; 2],
    pub(crate) compute_done: [AsyncEvent; 2],
    pub(crate) compute_pending: [bool; 2],
    pub(crate) gu_q_ops: Vec<(usize, usize, usize)>,
    pub(crate) gu_s_ops: Vec<(usize, usize, usize)>,
    pub(crate) dn_q_ops: Vec<(usize, usize, usize)>,
    pub(crate) dn_s_ops: Vec<(usize, usize, usize)>,
}

impl StreamTransfer {
    pub(crate) fn new() -> Result<Self, CudaError> {
        Ok(Self {
            stream: CopyStream::new()?,
            stages: [None, None],
            h2d_done: [AsyncEvent::new()?, AsyncEvent::new()?],
            h2d_pending: [false, false],
            compute_done: [AsyncEvent::new()?, AsyncEvent::new()?],
            compute_pending: [false, false],
            gu_q_ops: Vec::new(),
            gu_s_ops: Vec::new(),
            dn_q_ops: Vec::new(),
            dn_s_ops: Vec::new(),
        })
    }

    pub(crate) fn record_compute_done(
        &mut self,
        bank: usize,
        compute_stream: ffi::CudaStream,
    ) -> Result<(), CudaError> {
        self.compute_done[bank].record(compute_stream)?;
        self.compute_pending[bank] = true;
        Ok(())
    }

    pub(crate) fn wait_compute_on_h2d(&self, bank: usize) -> Result<(), CudaError> {
        if self.compute_pending[bank] {
            self.compute_done[bank].wait_on(self.stream.raw)?;
        }
        Ok(())
    }

    pub(crate) fn record_h2d_done(&mut self, bank: usize) -> Result<(), CudaError> {
        self.h2d_done[bank].record(self.stream.raw)?;
        self.h2d_pending[bank] = true;
        Ok(())
    }

    pub(crate) fn wait_h2d_on_compute(
        &self,
        bank: usize,
        compute_stream: ffi::CudaStream,
    ) -> Result<(), CudaError> {
        if self.h2d_pending[bank] {
            self.h2d_done[bank].wait_on(compute_stream)?;
        }
        Ok(())
    }
}

impl Drop for StreamTransfer {
    fn drop(&mut self) {
        // Ensure no asynchronous DMA still reads `stages` before they are freed.
        for bank in 0..2 {
            if self.h2d_pending[bank] {
                let _ = self.h2d_done[bank].synchronize();
                self.h2d_pending[bank] = false;
            }
        }
    }
}

/// Active transfer context temporarily attached to [`TableExpertPool`] during
/// one `upload` callback in [`routed_table_pooled_chunk`].
pub(crate) struct ActiveTransfer {
    pub(crate) transfer: StreamTransfer,
    pub(crate) bank: usize,
    pub(crate) did_async: bool,
}
