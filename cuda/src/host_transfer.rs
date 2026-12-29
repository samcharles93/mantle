//! Pinned host staging, copy stream, event and two-bank transfer helpers.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{CudaError, DeviceBuffer, OwnedEvent, check};
use std::sync::atomic::{AtomicU64, Ordering};

/// Minimum unpinned host memory kept available before pinning stacked MoE
/// experts for direct PCIe DMA (6 GiB).
pub(crate) const MIN_UNPINNED_HOST_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Minimum percentage of pre-pin available host memory kept unpinned.
pub(crate) const MIN_UNPINNED_HOST_PERCENT: u64 = 55;

/// Total host bytes currently pinned across all live `PinnedStackedExperts`.
static PINNED_EXPERT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Parses `MANTLE_PIN_EXPERTS`, enabled by default and disabled for `0`/`false`/`off`/`no`.
pub(crate) fn pin_experts_env_enabled(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        !v.eq_ignore_ascii_case("0")
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("off")
            && !v.eq_ignore_ascii_case("no")
    })
}

pub(crate) fn pin_experts_enabled() -> bool {
    pin_experts_env_enabled(std::env::var("MANTLE_PIN_EXPERTS").ok().as_deref())
}

/// Parses `MemAvailable:` from Linux `/proc/meminfo` text into bytes.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
pub(crate) fn parse_meminfo_available_bytes(content: &str) -> Option<u64> {
    for line in content.lines() {
        let Some(rest) = line.strip_prefix("MemAvailable:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let value: u64 = parts.next()?.parse().ok()?;
        let mult = match parts.next().unwrap_or("kB") {
            "kB" | "KiB" => 1024u64,
            "B" => 1u64,
            "mB" | "MiB" => 1024 * 1024,
            _ => return None,
        };
        return value.checked_mul(mult);
    }
    None
}

fn linux_mem_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_available_bytes(&content)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Returns `true` when pinning `request_bytes` leaves at least
/// `max(6 GiB, 55% of baseline available RAM)` unpinned, where `baseline`
/// reconstructs pre-pin available RAM from `mem_available_bytes + already_pinned_bytes`.
pub(crate) fn can_pin_host_bytes(
    mem_available_bytes: u64,
    already_pinned_bytes: u64,
    request_bytes: u64,
) -> bool {
    if request_bytes == 0 {
        return false;
    }
    let Some(remaining) = mem_available_bytes.checked_sub(request_bytes) else {
        return false;
    };
    let baseline = mem_available_bytes.saturating_add(already_pinned_bytes);
    let pct_floor =
        (u128::from(baseline) * u128::from(MIN_UNPINNED_HOST_PERCENT)).div_ceil(100) as u64;
    let floor = MIN_UNPINNED_HOST_BYTES.max(pct_floor);
    remaining >= floor
}

/// Reserves `request_bytes` against the host pinned-memory safety cap.
pub(crate) fn try_reserve_pinned_host_bytes(request_bytes: u64) -> bool {
    let mut current = PINNED_EXPERT_BYTES.load(Ordering::Relaxed);
    loop {
        let Some(mem_available) = linux_mem_available_bytes() else {
            return false;
        };
        if !can_pin_host_bytes(mem_available, current, request_bytes) {
            return false;
        }
        let Some(next) = current.checked_add(request_bytes) else {
            return false;
        };
        match PINNED_EXPERT_BYTES.compare_exchange_weak(
            current,
            next,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

/// Releases `bytes` previously reserved by [`try_reserve_pinned_host_bytes`].
pub(crate) fn release_pinned_host_bytes(bytes: u64) {
    let _ = PINNED_EXPERT_BYTES.try_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

/// `cudaHostAllocWriteCombined`: bypasses CPU cache on H2D-only staging writes,
/// eliminating read-for-ownership traffic on host RAM during expert streaming.
pub(crate) const CUDA_HOST_ALLOC_WRITE_COMBINED: u32 = 0x04;

unsafe extern "C" {
    fn cudaHostAlloc(ptr: *mut *mut std::ffi::c_void, size: usize, flags: u32) -> i32;
}

/// Owns page-locked host memory obtained from `cudaMallocHost` or `cudaHostAlloc`
/// and releases it through `cudaFreeHost` on drop.
pub(crate) struct PinnedHostAllocation {
    ptr: *mut u8,
}

impl PinnedHostAllocation {
    /// Allocates `bytes` of default page-locked host memory without initialising it.
    pub(crate) fn alloc_default(bytes: usize, operation: &'static str) -> Result<Self, CudaError> {
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter and callers pass a non-zero size.
        let code = unsafe { ffi::cudaMallocHost(&mut raw, bytes) };
        Self::from_alloc(raw, code, operation)
    }

    /// Attempts write-combined page-locked host memory without initialising it,
    /// falling back to default page-locked memory when the hint is rejected.
    pub(crate) fn alloc_write_combined(
        bytes: usize,
        operation: &'static str,
    ) -> Result<Self, CudaError> {
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter and callers pass a non-zero size.
        let mut code = unsafe { cudaHostAlloc(&mut raw, bytes, CUDA_HOST_ALLOC_WRITE_COMBINED) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot before fallback.
            let _ = unsafe { ffi::cudaGetLastError() };
            raw = std::ptr::null_mut();
            // SAFETY: fallback to default page-locked host allocation.
            code = unsafe { ffi::cudaMallocHost(&mut raw, bytes) };
        }
        Self::from_alloc(raw, code, operation)
    }

    fn from_alloc(
        raw: *mut std::ffi::c_void,
        code: i32,
        operation: &'static str,
    ) -> Result<Self, CudaError> {
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears sticky thread-local error slot so subsequent kernel
            // launches do not inherit this allocation failure.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, operation)?;
        if raw.is_null() {
            return Err(CudaError::invalid(
                operation,
                "runtime returned a null pointer",
            ));
        }
        Ok(Self {
            ptr: raw.cast::<u8>(),
        })
    }

    pub(crate) fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for PinnedHostAllocation {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `cudaMallocHost` or `cudaHostAlloc` and
            // is freed once here.
            unsafe {
                ffi::cudaFreeHost(self.ptr.cast());
            }
        }
    }
}

/// Page-locked write-combined host byte buffer for asynchronous H2D expert transfers.
pub(crate) struct PinnedByteBuffer {
    allocation: PinnedHostAllocation,
    pub(crate) len: usize,
}

impl PinnedByteBuffer {
    pub(crate) fn alloc(bytes: usize) -> Result<Self, CudaError> {
        const OP: &str = "cudaHostAlloc (expert stage)";
        if bytes == 0 {
            return Err(CudaError::invalid(OP, "staging size must be non-zero"));
        }
        Ok(Self {
            allocation: PinnedHostAllocation::alloc_write_combined(bytes, OP)?,
            len: bytes,
        })
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.allocation.ptr().cast_const()
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.allocation` owns `self.len` live bytes and `&mut self`
        // guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.allocation.ptr(), self.len) }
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
    event: OwnedEvent,
}

impl AsyncEvent {
    pub(crate) fn new() -> Result<Self, CudaError> {
        Ok(Self {
            event: OwnedEvent::new("cudaEventCreateWithFlags (moe stream)")?,
        })
    }

    pub(crate) fn record(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        self.event.record(stream)
    }

    pub(crate) fn wait_on(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        self.event.wait_on(stream)
    }

    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        self.event.synchronize()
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
