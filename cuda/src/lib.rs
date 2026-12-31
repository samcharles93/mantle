//! Rust host layer for the preserved Mantle CUDA C kernels.
//!
//! The `.cu` files in `kernels/` are compiled by `build.rs` into
//! `libmantle_cuda_kernels.a`; this crate owns that build and wraps every
//! `extern "C"` launch surface plus the runtime calls needed to move data.
//!
//! Kernel launches are asynchronous on the crate's stream; call
//! [`Cuda::synchronize`] before reading results that were not fetched with the
//! blocking [`DeviceBuffer::download`] helper, or use [`Cuda::finish_into`].
//!
//! All safe wrappers validate buffer element counts and dtypes before the
//! launch. A buffer is typed ([`DType`]) so an `f16` cache cannot be passed
//! where an `f32` tensor is expected.

mod aq;
mod attn;
mod blas;
mod device;
mod dflash_ops;
mod dspark_ops;
mod dspine_ops;
mod elementwise;
mod ffi;
mod fused;
mod graph;
mod host_transfer;
mod latent_loop;
mod matvec;
mod mistral5;
mod moe;
mod mtp;
mod nvtx;
mod profile;
mod qsa;
mod recurrent;
#[cfg(test)]
mod residual_timing;
mod screen;
mod sidecar_conv;
mod sigma;
pub mod slab;
mod specache;
mod streams;
mod tc_encode;
mod vision;

pub use aq::*;
pub use attn::*;
pub use blas::*;
pub use device::*;
pub use dflash_ops::*;
pub use dspark_ops::*;
pub use dspine_ops::*;
pub use elementwise::*;
pub use fused::*;
pub use latent_loop::*;
pub use matvec::*;
pub use mistral5::*;
pub use moe::*;
pub use mtp::*;
pub use profile::{Aggregate, Compute, Cost, Op, ProfileHandle, Stage};
pub use qsa::*;
pub use recurrent::*;
pub use screen::*;
pub use sidecar_conv::*;
pub use sigma::*;
pub use specache::*;
pub use streams::*;
pub use tc_encode::*;
pub use vision::*;

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::fmt;
use std::rc::Rc;

use crate::host_transfer::PinnedHostAllocation;

const UNAVAILABLE_CODE: i32 = -1;
const INVALID_CODE: i32 = -2;

/// Element type of a device allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
    /// IEEE binary16, stored as raw `u16` bits on the host.
    F16,
    /// Brain float16, stored as raw `u16` bits on the host.
    BF16,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer (packed 4-bit payloads, 6-bit sub-scales).
    U8,
    /// Signed 32-bit integer (indices, segment tables).
    I32,
    /// Unsigned 64-bit integer (packed QSA block sort keys).
    U64,
}

impl DType {
    /// Size of one element in bytes.
    pub const fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::U64 => 8,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

/// Error returned by CUDA runtime calls and by this crate's validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaError {
    code: i32,
    operation: &'static str,
    message: String,
    unavailable: bool,
}

impl CudaError {
    /// The CUDA runtime code, or a negative sentinel for validation and
    /// initialization failures raised before the runtime was called.
    pub fn code(&self) -> i32 {
        self.code
    }

    /// True when the failure means there is no usable CUDA device or driver,
    /// which callers use to skip device tests cleanly.
    pub fn is_unavailable(&self) -> bool {
        self.unavailable
    }

    fn from_code(operation: &'static str, code: i32) -> Self {
        Self {
            code,
            operation,
            message: ffi::error_message(code),
            // cudaErrorInitializationError, cudaErrorInsufficientDriver, cudaErrorNoDevice.
            unavailable: matches!(code, 3 | 35 | 100),
        }
    }

    fn invalid(operation: &'static str, message: impl Into<String>) -> Self {
        Self {
            code: INVALID_CODE,
            operation,
            message: message.into(),
            unavailable: false,
        }
    }

    /// A failure returned by a library other than the CUDA runtime (cuBLAS),
    /// whose status codes do not share the runtime's meaning.
    pub(crate) fn external(operation: &'static str, code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            operation,
            message: message.into(),
            unavailable: false,
        }
    }

    fn unavailable(operation: &'static str, message: impl Into<String>) -> Self {
        Self {
            code: UNAVAILABLE_CODE,
            operation,
            message: message.into(),
            unavailable: true,
        }
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.code < 0 {
            write!(formatter, "{}: {}", self.operation, self.message)
        } else {
            write!(
                formatter,
                "{} failed (CUDA error {}): {}",
                self.operation, self.code, self.message
            )
        }
    }
}

impl std::error::Error for CudaError {}

fn check(code: i32, operation: &'static str) -> Result<(), CudaError> {
    if code == ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::from_code(operation, code))
    }
}

/// A CUDA stream, and the device context every buffer and launch uses.
///
/// Constructing this initialises the CUDA runtime on device 0. Dropping it
/// destroys the stream; buffers are freed independently.
pub struct Cuda {
    pub(crate) stream: ffi::CudaStream,
    aux_stream: ffi::CudaStream,
    h2d_stream: ffi::CudaStream,
    d2h_stream: ffi::CudaStream,
    fork_event: ffi::CudaEvent,
    join_event: ffi::CudaEvent,
    event_pool: Option<Rc<EventPool>>,
    batch_scratch: RefCell<BatchCopyScratch>,
    weight_slab: RefCell<Option<crate::slab::DeviceSlabPool>>,
    owns_handles: bool,
    /// Multiprocessors on the device, which sizes how widely a launch splits.
    sm_count: usize,
    /// `(major, minor)` compute capability of the active device.
    compute_cap: (i32, i32),
    /// Present when per-operation timing is on; see [`profile`].
    profiler: Option<std::rc::Rc<profile::Recorder>>,
}

/// RAII join guard returned by [`Cuda::fork_aux`].
///
/// Dropping this guard joins `aux_stream` back onto `primary` even if an early
/// `?` return exits before [`Self::join`], keeping CUDA graph capture valid.
pub(crate) struct AuxJoinGuard<'a> {
    primary: ffi::CudaStream,
    aux: ffi::CudaStream,
    join_event: ffi::CudaEvent,
    joined: bool,
    _marker: std::marker::PhantomData<&'a Cuda>,
}

fn join_streams(
    primary: ffi::CudaStream,
    aux: ffi::CudaStream,
    join_event: ffi::CudaEvent,
) -> Result<(), CudaError> {
    // SAFETY: `aux` and `join_event` are live handles created in `Cuda::new`.
    check(
        unsafe { ffi::cudaEventRecord(join_event, aux) },
        "cudaEventRecord",
    )?;
    // SAFETY: `primary` and `join_event` are live handles; flags = 0.
    check(
        unsafe { ffi::cudaStreamWaitEvent(primary, join_event, 0) },
        "cudaStreamWaitEvent",
    )
}

impl AuxJoinGuard<'_> {
    pub(crate) fn join(mut self) -> Result<(), CudaError> {
        self.joined = true;
        join_streams(self.primary, self.aux, self.join_event)
    }
}

impl Drop for AuxJoinGuard<'_> {
    fn drop(&mut self) {
        if !self.joined {
            let _ = join_streams(self.primary, self.aux, self.join_event);
        }
    }
}

#[derive(Default)]
struct BatchCopyScratch {
    dsts: Vec<*mut c_void>,
    srcs: Vec<*const c_void>,
    sizes: Vec<usize>,
}

impl Cuda {
    /// Returns the number of visible CUDA devices.
    pub fn device_count() -> Result<i32, CudaError> {
        let mut count = 0;
        // SAFETY: `count` is a valid pointer to an i32 the runtime writes.
        check(
            unsafe { ffi::cudaGetDeviceCount(&mut count) },
            "cudaGetDeviceCount",
        )?;
        Ok(count)
    }

    /// Returns `(free, total)` device memory in bytes for the current device.
    pub fn mem_info(&self) -> Result<(usize, usize), CudaError> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: both out-parameters are valid pointers to usize.
        check(
            unsafe { ffi::cudaMemGetInfo(&mut free, &mut total) },
            "cudaMemGetInfo",
        )?;
        Ok((free, total))
    }

    /// Creates a stream on the default device, or reports unavailability.
    pub fn new() -> Result<Self, CudaError> {
        let count = Self::device_count()?;
        if count <= 0 {
            return Err(CudaError::unavailable(
                "cudaGetDeviceCount",
                "no CUDA device is visible",
            ));
        }
        let mut stream: ffi::CudaStream = std::ptr::null_mut();
        let mut aux_stream: ffi::CudaStream = std::ptr::null_mut();
        let mut h2d_stream: ffi::CudaStream = std::ptr::null_mut();
        let mut d2h_stream: ffi::CudaStream = std::ptr::null_mut();
        let mut fork_event: ffi::CudaEvent = std::ptr::null_mut();
        let mut join_event: ffi::CudaEvent = std::ptr::null_mut();
        let mut device = 0i32;
        let mut sms = 0i32;
        let mut major = 0i32;
        let mut minor = 0i32;
        let init_res = (|| -> Result<(), CudaError> {
            // SAFETY: valid out-parameters for stream, event, and device queries.
            check(
                unsafe {
                    ffi::cudaStreamCreateWithFlags(&mut stream, ffi::CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags",
            )?;
            check(
                unsafe {
                    ffi::cudaStreamCreateWithFlags(&mut aux_stream, ffi::CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags",
            )?;
            check(
                unsafe {
                    ffi::cudaStreamCreateWithFlags(&mut h2d_stream, ffi::CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(h2d)",
            )?;
            check(
                unsafe {
                    ffi::cudaStreamCreateWithFlags(&mut d2h_stream, ffi::CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(d2h)",
            )?;
            check(
                unsafe {
                    ffi::cudaEventCreateWithFlags(&mut fork_event, ffi::CUDA_EVENT_DISABLE_TIMING)
                },
                "cudaEventCreateWithFlags",
            )?;
            check(
                unsafe {
                    ffi::cudaEventCreateWithFlags(&mut join_event, ffi::CUDA_EVENT_DISABLE_TIMING)
                },
                "cudaEventCreateWithFlags",
            )?;
            check(unsafe { ffi::cudaGetDevice(&mut device) }, "cudaGetDevice")?;
            check(
                unsafe {
                    ffi::cudaDeviceGetAttribute(
                        &mut sms,
                        ffi::CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT,
                        device,
                    )
                },
                "cudaDeviceGetAttribute",
            )?;
            check(
                unsafe {
                    ffi::cudaDeviceGetAttribute(
                        &mut major,
                        ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                        device,
                    )
                },
                "cudaDeviceGetAttribute",
            )?;
            check(
                unsafe {
                    ffi::cudaDeviceGetAttribute(
                        &mut minor,
                        ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
                        device,
                    )
                },
                "cudaDeviceGetAttribute",
            )?;
            Ok(())
        })();
        if let Err(err) = init_res {
            // SAFETY: clean up any partially initialized handles once on error.
            unsafe {
                if !join_event.is_null() {
                    let _ = ffi::cudaEventDestroy(join_event);
                }
                if !fork_event.is_null() {
                    let _ = ffi::cudaEventDestroy(fork_event);
                }
                if !d2h_stream.is_null() {
                    let _ = ffi::cudaStreamDestroy(d2h_stream);
                }
                if !h2d_stream.is_null() {
                    let _ = ffi::cudaStreamDestroy(h2d_stream);
                }
                if !aux_stream.is_null() {
                    let _ = ffi::cudaStreamDestroy(aux_stream);
                }
                if !stream.is_null() {
                    let _ = ffi::cudaStreamDestroy(stream);
                }
            }
            return Err(err);
        }
        Ok(Self {
            stream,
            aux_stream,
            h2d_stream,
            d2h_stream,
            fork_event,
            join_event,
            event_pool: Some(EventPool::new()),
            batch_scratch: RefCell::new(BatchCopyScratch::default()),
            weight_slab: RefCell::new(None),
            owns_handles: true,
            sm_count: usize::try_from(sms).unwrap_or(1).max(1),
            compute_cap: (major, minor),
            profiler: None,
        })
    }

    /// Forks the execution timeline onto the internal non-blocking auxiliary
    /// stream so cuBLAS-free kernels can overlap work on the primary stream.
    ///
    /// Callers must pass only pure CUDA kernels on the returned view (never
    /// cuBLAS handles, which remain bound to `self.stream`).
    pub(crate) fn fork_aux(
        &self,
    ) -> Result<(std::mem::ManuallyDrop<Self>, AuxJoinGuard<'_>), CudaError> {
        // SAFETY: `stream`, `aux_stream`, and `fork_event` are live handles.
        check(
            unsafe { ffi::cudaEventRecord(self.fork_event, self.stream) },
            "cudaEventRecord",
        )?;
        check(
            unsafe { ffi::cudaStreamWaitEvent(self.aux_stream, self.fork_event, 0) },
            "cudaStreamWaitEvent",
        )?;
        let aux_view = std::mem::ManuallyDrop::new(Self {
            stream: self.aux_stream,
            aux_stream: self.aux_stream,
            h2d_stream: self.h2d_stream,
            d2h_stream: self.d2h_stream,
            fork_event: self.fork_event,
            join_event: self.join_event,
            event_pool: None,
            batch_scratch: RefCell::new(BatchCopyScratch::default()),
            weight_slab: RefCell::new(None),
            owns_handles: false,
            sm_count: self.sm_count,
            compute_cap: self.compute_cap,
            profiler: None,
        });
        let guard = AuxJoinGuard {
            primary: self.stream,
            aux: self.aux_stream,
            join_event: self.join_event,
            joined: false,
            _marker: std::marker::PhantomData,
        };
        Ok((aux_view, guard))
    }

    /// Multiprocessors on the device.
    pub fn sm_count(&self) -> usize {
        self.sm_count
    }

    /// `(major, minor)` compute capability of the active CUDA device.
    pub fn compute_cap(&self) -> (i32, i32) {
        self.compute_cap
    }

    /// Whether Hopper+ Programmatic Dependent Launch (`sm_90+`) is supported.
    pub fn supports_pdl(&self) -> bool {
        self.compute_cap.0 >= 9
    }

    /// Turns on per-operation timing for work queued on this stream.
    pub(crate) fn with_profiler(mut self) -> Result<Self, CudaError> {
        self.profiler = Some(profile::Recorder::new(self.stream)?);
        Ok(self)
    }

    /// A handle to the profile table, when timing is on.
    pub fn profile_handle(&self) -> Option<ProfileHandle> {
        self.profiler.clone().map(ProfileHandle)
    }

    /// Allocates `len` `f32` elements of device memory.
    pub fn alloc(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::F32, len)
    }

    /// Allocates `len` elements of `dtype` device memory.
    pub fn alloc_typed(&self, dtype: DType, len: usize) -> Result<DeviceBuffer, CudaError> {
        if len == 0 {
            return Err(CudaError::invalid(
                "cudaMalloc",
                "allocation length must be greater than zero",
            ));
        }
        let bytes = len
            .checked_mul(dtype.size())
            .ok_or_else(|| CudaError::invalid("cudaMalloc", "allocation size overflows usize"))?;
        let mut pointer: *mut c_void = std::ptr::null_mut();
        // SAFETY: `pointer` is a valid out-parameter and `bytes` was checked.
        let code = unsafe { ffi::cudaMalloc(&mut pointer, bytes) };
        if code != ffi::CUDA_SUCCESS {
            // The failure is reported by the returned error. Clear the runtime's
            // last-error slot too: every kernel wrapper in `kernels/` returns
            // `cudaGetLastError()`, so a stale entry here would make the next
            // launch report this allocation's failure as its own.
            // SAFETY: cudaGetLastError takes no arguments and only reads and
            // resets the per-thread error slot.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, "cudaMalloc")?;
        Ok(DeviceBuffer {
            pointer,
            len,
            dtype,
            slab_owner: None,
        })
    }

    /// Installs a pre-reserved weight slab pool for the upcoming model upload so
    /// mid-sized weight buffers share 64 MiB slabs instead of wasting 2 MiB
    /// `cudaMalloc` granules individually.
    pub(crate) fn begin_weight_slab_for(&self, sizes: &[usize]) -> Result<(), CudaError> {
        if sizes.len() < 2 {
            return Ok(());
        }
        let mut pool = crate::slab::DeviceSlabPool::new();
        pool.reserve(self, sizes)?;
        *self.weight_slab.borrow_mut() = Some(pool);
        Ok(())
    }

    /// Releases the pool handle after model upload; uploaded weight buffers keep
    /// their own `Rc` references to the backing slabs until dropped.
    pub(crate) fn end_weight_slab(&self) {
        *self.weight_slab.borrow_mut() = None;
    }

    /// Allocates a weight buffer from the active slab pool when it would
    /// otherwise incur 2 MiB allocator granule waste; falls back to direct
    /// `cudaMalloc` otherwise.
    pub(crate) fn alloc_weight_typed(
        &self,
        dtype: DType,
        len: usize,
    ) -> Result<DeviceBuffer, CudaError> {
        let bytes = len
            .checked_mul(dtype.size())
            .ok_or_else(|| CudaError::invalid("cudaMalloc", "allocation size overflows usize"))?;
        if crate::slab::slab_eligible_bytes(bytes)
            && let Some(pool) = self.weight_slab.borrow_mut().as_mut()
        {
            return pool.alloc_typed(self, dtype, len);
        }
        self.alloc_typed(dtype, len)
    }

    /// Allocates `len` `f32` elements.
    pub fn alloc_f32(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::F32, len)
    }

    /// Allocates `len` `f64` elements.
    pub fn alloc_f64(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::F64, len)
    }

    /// Allocates `len` `f16` elements (raw bits on the host side).
    pub fn alloc_f16(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::F16, len)
    }

    /// Allocates `len` `bf16` elements (raw bits on the host side).
    pub fn alloc_bf16(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::BF16, len)
    }

    /// Allocates `len` `i8` elements.
    pub fn alloc_i8(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::I8, len)
    }

    /// Allocates `len` `u8` elements.
    pub fn alloc_u8(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::U8, len)
    }

    /// Allocates `len` `i32` elements.
    pub fn alloc_i32(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::I32, len)
    }

    /// Allocates `len` `u64` elements.
    pub fn alloc_u64(&self, len: usize) -> Result<DeviceBuffer, CudaError> {
        self.alloc_typed(DType::U64, len)
    }

    /// Allocates `len` `f32` elements of page-locked (pinned) host memory.
    pub fn alloc_pinned_f32(&self, len: usize) -> Result<PinnedBuffer, CudaError> {
        PinnedBuffer::new(self, len)
    }

    /// Allocates at least `bytes` bytes of page-locked (pinned) host memory,
    /// rounded up to a 4-byte boundary.
    pub fn alloc_pinned_bytes(&self, bytes: usize) -> Result<PinnedBuffer, CudaError> {
        if bytes == 0 {
            return Err(CudaError::invalid(
                "cudaMallocHost",
                "allocation byte length must be greater than zero",
            ));
        }
        PinnedBuffer::new(self, bytes.div_ceil(DType::F32.size()))
    }

    /// Allocates a device buffer and copies `data` into it, synchronously.
    pub fn alloc_from(&self, data: &[f32]) -> Result<DeviceBuffer, CudaError> {
        let buffer = self.alloc(data.len())?;
        buffer.upload(self, data)?;
        Ok(buffer)
    }

    /// Allocates a device buffer and copies `data` into it, synchronously.
    pub fn alloc_from_f64(&self, data: &[f64]) -> Result<DeviceBuffer, CudaError> {
        let buffer = self.alloc_f64(data.len())?;
        buffer.upload_f64(self, data)?;
        Ok(buffer)
    }

    pub(crate) fn h2d_stream(&self) -> ffi::CudaStream {
        self.h2d_stream
    }

    pub(crate) fn d2h_stream(&self) -> ffi::CudaStream {
        self.d2h_stream
    }

    pub(crate) fn acquire_event(&self) -> Result<UnrecordedEvent, CudaError> {
        let pool = self.event_pool.as_ref().ok_or_else(|| {
            CudaError::invalid("acquire_event", "auxiliary stream view has no event pool")
        })?;
        EventPool::acquire(pool)
    }

    /// Synchronises the compute stream, the kernel-fork stream and both copy streams.
    pub fn drain_all_streams(&self) -> Result<(), CudaError> {
        self.synchronize()?;
        for (stream, op) in [
            (self.aux_stream, "cudaStreamSynchronize(aux)"),
            (self.h2d_stream, "cudaStreamSynchronize(h2d)"),
            (self.d2h_stream, "cudaStreamSynchronize(d2h)"),
        ] {
            check(unsafe { ffi::cudaStreamSynchronize(stream) }, op)?;
        }
        Ok(())
    }

    /// Queues a batch of H2D or D2H copies on an explicit stream.
    ///
    /// # Safety
    /// Every source and destination must stay valid until an event recorded on
    /// `stream` after this call completes.
    pub(crate) unsafe fn memcpy_batch_async_on(
        &self,
        stream: ffi::CudaStream,
        is_h2d: bool,
        ops: &[(*mut c_void, *const c_void, usize)],
    ) -> Result<(), CudaError> {
        if ops.is_empty() {
            return Ok(());
        }
        let mut scratch = self.batch_scratch.borrow_mut();
        scratch.dsts.clear();
        scratch.srcs.clear();
        scratch.sizes.clear();
        for &(dst, src, len) in ops {
            if len == 0 {
                continue;
            }
            scratch.dsts.push(dst);
            scratch.srcs.push(src);
            scratch.sizes.push(len);
        }
        if scratch.sizes.is_empty() {
            return Ok(());
        }
        let code = unsafe {
            ffi::mantle_memcpy_batch_async(
                scratch.dsts.as_ptr(),
                scratch.srcs.as_ptr(),
                scratch.sizes.as_ptr(),
                scratch.sizes.len(),
                i32::from(is_h2d),
                stream,
            )
        };
        if code != ffi::CUDA_SUCCESS {
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, "mantle_memcpy_batch_async")
    }

    /// Blocks until all work previously queued on this stream has completed.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        // SAFETY: `self.stream` was created by cudaStreamCreate and is live.
        check(
            unsafe { ffi::cudaStreamSynchronize(self.stream) },
            "cudaStreamSynchronize",
        )
    }

    pub(crate) fn begin_graph_capture(&self) -> Result<(), CudaError> {
        // SAFETY: `self.stream` is live; mode 1 is `cudaStreamCaptureModeThreadLocal`
        // so unrelated threads in the same process (e.g. parallel tests) are not
        // rejected with `cudaErrorStreamCaptureUnsupported` while this thread captures.
        let code = unsafe { ffi::cudaStreamBeginCapture(self.stream, 1) };
        if code != ffi::CUDA_SUCCESS {
            // Clear the per-thread error slot so a rejected capture cannot
            // poison the eager fallback launch that runs right after.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, "cudaStreamBeginCapture")
    }

    pub(crate) fn end_graph_capture(&self) -> Result<ffi::CudaGraph, CudaError> {
        let mut graph: ffi::CudaGraph = std::ptr::null_mut();
        // SAFETY: `graph` is a valid out-parameter and `self.stream` is live.
        let code = unsafe { ffi::cudaStreamEndCapture(self.stream, &mut graph) };
        let result = check(code, "cudaStreamEndCapture");
        if result.is_err() {
            // Clear the per-thread error slot so an invalidated capture cannot
            // poison the eager fallback launch that runs right after.
            let _ = unsafe { ffi::cudaGetLastError() };
            if !graph.is_null() {
                let _ = Self::destroy_graph(graph);
            }
        }
        result?;
        if graph.is_null() {
            return Err(CudaError::invalid(
                "cudaStreamEndCapture",
                "runtime returned a null graph",
            ));
        }
        Ok(graph)
    }

    pub(crate) fn instantiate_graph(
        graph: ffi::CudaGraph,
    ) -> Result<ffi::CudaGraphExec, CudaError> {
        let mut exec: ffi::CudaGraphExec = std::ptr::null_mut();
        // SAFETY: `exec` is a valid out-parameter and `graph` is a captured graph.
        let code = unsafe { ffi::cudaGraphInstantiateWithFlags(&mut exec, graph, 0) };
        let result = check(code, "cudaGraphInstantiateWithFlags");
        if result.is_err() {
            // A failed instantiation (e.g. OOM on a tight-VRAM model) leaves
            // the per-thread error slot set; clear it so the direct-launch
            // fallback does not observe a stale error on its next kernel.
            let _ = unsafe { ffi::cudaGetLastError() };
            if !exec.is_null() {
                let _ = Self::destroy_graph_exec(exec);
            }
        }
        result?;
        if exec.is_null() {
            return Err(CudaError::invalid(
                "cudaGraphInstantiateWithFlags",
                "runtime returned a null graph executable",
            ));
        }
        Ok(exec)
    }

    pub(crate) fn launch_graph(&self, exec: ffi::CudaGraphExec) -> Result<(), CudaError> {
        // SAFETY: `exec` is an instantiated graph and `self.stream` is live.
        let code = unsafe { ffi::cudaGraphLaunch(exec, self.stream) };
        if code != ffi::CUDA_SUCCESS {
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, "cudaGraphLaunch")
    }

    pub(crate) fn destroy_graph(graph: ffi::CudaGraph) -> Result<(), CudaError> {
        // SAFETY: `graph` was returned by cudaStreamEndCapture and is destroyed once.
        let code = unsafe { ffi::cudaGraphDestroy(graph) };
        if code != ffi::CUDA_SUCCESS {
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, "cudaGraphDestroy")
    }

    pub(crate) fn destroy_graph_exec(exec: ffi::CudaGraphExec) -> Result<(), CudaError> {
        // SAFETY: `exec` was returned by cudaGraphInstantiateWithFlags and is destroyed once.
        let code = unsafe { ffi::cudaGraphExecDestroy(exec) };
        if code != ffi::CUDA_SUCCESS {
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, "cudaGraphExecDestroy")
    }

    /// Blocks once and copies `buffer` into `out`.
    ///
    /// Convenience for tests and benchmarks: equivalent to a stream
    /// synchronisation followed by [`DeviceBuffer::download`].
    pub fn finish_into(&self, buffer: &DeviceBuffer, out: &mut [f32]) -> Result<(), CudaError> {
        self.synchronize()?;
        buffer.download(self, out)
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        if !self.owns_handles {
            return;
        }
        // SAFETY: all handles are owned by this `Cuda` and drained before destruction.
        unsafe {
            for stream in [
                self.d2h_stream,
                self.h2d_stream,
                self.aux_stream,
                self.stream,
            ] {
                if !stream.is_null() {
                    let _ = ffi::cudaStreamSynchronize(stream);
                }
            }
            if !self.join_event.is_null() {
                let _ = ffi::cudaEventDestroy(self.join_event);
            }
            if !self.fork_event.is_null() {
                let _ = ffi::cudaEventDestroy(self.fork_event);
            }
            if !self.d2h_stream.is_null() {
                let _ = ffi::cudaStreamDestroy(self.d2h_stream);
            }
            if !self.h2d_stream.is_null() {
                let _ = ffi::cudaStreamDestroy(self.h2d_stream);
            }
            if !self.aux_stream.is_null() {
                let _ = ffi::cudaStreamDestroy(self.aux_stream);
            }
            if !self.stream.is_null() {
                let _ = ffi::cudaStreamDestroy(self.stream);
            }
        }
    }
}

/// A typed device allocation.
///
/// The buffer is neither `Send` nor `Sync`: the raw pointer keeps it on the
/// thread whose CUDA context created it.
pub struct DeviceBuffer {
    pointer: *mut c_void,
    len: usize,
    dtype: DType,
    slab_owner: Option<Rc<DeviceBuffer>>,
}

impl DeviceBuffer {
    /// Number of elements of [`DeviceBuffer::dtype`].
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always false; allocation rejects empty buffers.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Element type of this allocation.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Size of the allocation in bytes.
    pub fn byte_len(&self) -> usize {
        self.len * self.dtype.size()
    }

    /// Device address of the first element, for alignment checks only.
    pub(crate) fn address(&self) -> usize {
        self.pointer as usize
    }

    pub(crate) fn raw_pointer(&self) -> *mut c_void {
        self.pointer
    }

    /// Non-owning sub-range view into this buffer, wrapped in `ManuallyDrop` so
    /// dropping it never frees the parent allocation.
    pub(crate) fn view(
        &self,
        offset: usize,
        len: usize,
    ) -> Result<std::mem::ManuallyDrop<DeviceBuffer>, CudaError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| CudaError::invalid("DeviceBuffer::view", "offset overflow"))?;
        if len == 0 || end > self.len {
            return Err(CudaError::invalid(
                "DeviceBuffer::view",
                format!("range {offset}..{end} out of bounds for len {}", self.len),
            ));
        }
        let byte_offset = offset * self.dtype.size();
        // SAFETY: `end <= self.len` guarantees `byte_offset` stays within the
        // allocated CUDA buffer, and `ManuallyDrop` prevents `cudaFree`.
        let pointer = unsafe { self.pointer.cast::<u8>().add(byte_offset).cast() };
        Ok(std::mem::ManuallyDrop::new(DeviceBuffer {
            pointer,
            len,
            dtype: self.dtype,
            slab_owner: None,
        }))
    }

    /// Creates a typed `DeviceBuffer` backed by a sub-range of a shared `U8`
    /// VRAM slab. Dropping the returned buffer releases its `Rc` to `owner`
    /// instead of calling `cudaFree`.
    pub(crate) fn from_slab_slice(
        owner: &Rc<DeviceBuffer>,
        byte_offset: usize,
        len: usize,
        dtype: DType,
    ) -> Result<Self, CudaError> {
        const OP: &str = "DeviceBuffer::from_slab_slice";
        if len == 0 {
            return Err(CudaError::invalid(
                OP,
                "allocation length must be greater than zero",
            ));
        }
        let bytes = len
            .checked_mul(dtype.size())
            .ok_or_else(|| CudaError::invalid(OP, "slice size overflows usize"))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(OP, "slice offset overflows usize"))?;
        if end > owner.byte_len() {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "slice {byte_offset}..{end} out of bounds for slab of {} bytes",
                    owner.byte_len()
                ),
            ));
        }
        // SAFETY: `end <= owner.byte_len()` keeps `pointer` strictly within the
        // live CUDA allocation owned by `owner`, and `slab_owner` keeps it alive.
        let pointer = unsafe { owner.pointer.cast::<u8>().add(byte_offset).cast() };
        Ok(Self {
            pointer,
            len,
            dtype,
            slab_owner: Some(Rc::clone(owner)),
        })
    }

    /// Copies `data` into the buffer and waits for the transfer.
    ///
    /// # Errors
    /// Returns an error unless the buffer is `f32` and `data.len()` equals
    /// [`DeviceBuffer::len`].
    pub fn upload(&self, cuda: &Cuda, data: &[f32]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::F32, "cudaMemcpyAsync (H2D)")?;
        self.check_host_len(data.len(), "cudaMemcpyAsync (H2D)")?;
        self.copy_to_device(cuda, pointer, data.as_ptr().cast())
    }

    /// Copies `data` into an `f64` buffer and waits.
    pub fn upload_f64(&self, cuda: &Cuda, data: &[f64]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::F64, "cudaMemcpyAsync (H2D)")?;
        self.check_host_len(data.len(), "cudaMemcpyAsync (H2D)")?;
        self.copy_to_device(cuda, pointer, data.as_ptr().cast())
    }

    /// Copies `data` into an `f16` or `bf16` buffer and waits.
    pub fn upload_u16(&self, cuda: &Cuda, data: &[u16]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr_either(&[DType::F16, DType::BF16], "cudaMemcpyAsync (H2D)")?;
        self.check_host_len(data.len(), "cudaMemcpyAsync (H2D)")?;
        self.copy_to_device(cuda, pointer, data.as_ptr().cast())
    }

    /// Copies `data` into an `i8` buffer and waits.
    pub fn upload_i8(&self, cuda: &Cuda, data: &[i8]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::I8, "cudaMemcpyAsync (H2D)")?;
        self.check_host_len(data.len(), "cudaMemcpyAsync (H2D)")?;
        self.copy_to_device(cuda, pointer, data.as_ptr().cast())
    }

    /// Copies `data` into a `u8` buffer and waits.
    pub fn upload_u8(&self, cuda: &Cuda, data: &[u8]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::U8, "cudaMemcpyAsync (H2D)")?;
        self.check_host_len(data.len(), "cudaMemcpyAsync (H2D)")?;
        self.copy_to_device(cuda, pointer, data.as_ptr().cast())
    }

    /// Copies `data` into a `u32`-width f32 buffer starting at `element_offset`.
    ///
    /// The copy is queued on the stream and not synchronised; callers place
    /// several chunks of one allocation and synchronise once at the end.
    pub fn upload_f32_at(
        &self,
        cuda: &Cuda,
        element_offset: usize,
        data: &[f32],
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D)";
        if self.dtype != DType::F32 {
            return Err(CudaError::invalid(OP, "buffer must be F32"));
        }
        let offset_bytes = element_offset
            .checked_mul(4)
            .ok_or_else(|| CudaError::invalid(OP, "element offset overflows usize"))?;
        let bytes = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| CudaError::invalid(OP, "chunk length overflows usize"))?;
        let end = offset_bytes
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(OP, "chunk end overflows usize"))?;
        if end > self.byte_len() {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "chunk ends at byte {end}, buffer has {} bytes",
                    self.byte_len()
                ),
            ));
        }
        // SAFETY: the destination range was checked inside this allocation and
        // the source slice is live for `bytes` bytes.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                (self.pointer as usize + offset_bytes) as *mut c_void,
                data.as_ptr().cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Copies `data` into an `i32` buffer and waits.
    pub fn upload_i32(&self, cuda: &Cuda, data: &[i32]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::I32, "cudaMemcpyAsync (H2D)")?;
        self.check_host_len(data.len(), "cudaMemcpyAsync (H2D)")?;
        self.copy_to_device(cuda, pointer, data.as_ptr().cast())
    }

    /// Copies `data` into a `u64` buffer and waits.
    pub fn upload_u64(&self, cuda: &Cuda, data: &[u64]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::U64, "cudaMemcpyAsync (H2D)")?;
        self.check_host_len(data.len(), "cudaMemcpyAsync (H2D)")?;
        self.copy_to_device(cuda, pointer, data.as_ptr().cast())
    }

    /// Copies raw bytes into the buffer, preserving the on-disk encoding.
    ///
    /// Used to upload BF16/F32 weight payloads without a host conversion. The
    /// byte count must equal [`DeviceBuffer::byte_len`].
    pub fn upload_bytes(&self, cuda: &Cuda, data: &[u8]) -> Result<(), CudaError> {
        self.upload_bytes_at(cuda, 0, data)?;
        cuda.synchronize()
    }

    /// Copies raw bytes into the buffer starting at `element_offset`.
    ///
    /// The copy is queued on the stream and not synchronised: a caller placing
    /// several chunks of one allocation does so once and synchronises at the
    /// end. `element_offset` is in elements of this buffer's dtype.
    pub fn upload_bytes_at(
        &self,
        cuda: &Cuda,
        element_offset: usize,
        data: &[u8],
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D)";
        if !data.len().is_multiple_of(self.dtype.size()) {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "chunk length {} is not a multiple of the {} byte element",
                    data.len(),
                    self.dtype.size()
                ),
            ));
        }
        let offset_bytes = element_offset
            .checked_mul(self.dtype.size())
            .ok_or_else(|| CudaError::invalid(OP, "element offset overflows usize"))?;
        let end = offset_bytes
            .checked_add(data.len())
            .ok_or_else(|| CudaError::invalid(OP, "chunk end overflows usize"))?;
        if end > self.byte_len() {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "chunk ends at byte {end}, buffer has {} bytes",
                    self.byte_len()
                ),
            ));
        }
        // SAFETY: the destination range was checked inside this allocation and
        // the source is live for `data.len()` bytes.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                (self.pointer as usize + offset_bytes) as *mut c_void,
                data.as_ptr().cast(),
                data.len(),
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Queues a device-to-device copy of `len` elements between two buffers of
    /// the same dtype, starting at the given element offsets.
    ///
    /// The copy is not synchronised; it is ordered after earlier work on the
    /// stream, which is what the per-token path relies on.
    pub fn copy_device_range(
        &self,
        cuda: &Cuda,
        dst: &DeviceBuffer,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (D2D)";
        if dst.dtype != src.dtype {
            return Err(CudaError::invalid(
                OP,
                format!("dtype mismatch: dst {:?}, src {:?}", dst.dtype, src.dtype),
            ));
        }
        let elem = dst.dtype.size();
        let dst_end = dst_offset
            .checked_add(len)
            .ok_or_else(|| CudaError::invalid(OP, "destination range overflows"))?;
        let src_end = src_offset
            .checked_add(len)
            .ok_or_else(|| CudaError::invalid(OP, "source range overflows"))?;
        if dst_end > dst.len || src_end > src.len {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "range out of bounds: dst {dst_offset}+{len} of {}, src {src_offset}+{len} of {}",
                    dst.len, src.len
                ),
            ));
        }
        let bytes = len
            .checked_mul(elem)
            .ok_or_else(|| CudaError::invalid(OP, "copy length overflows usize"))?;
        let dst_ptr = (dst.pointer as usize + dst_offset * elem) as *mut c_void;
        let src_ptr = (src.pointer as usize + src_offset * elem) as *const c_void;
        // SAFETY: both ranges were checked inside their allocations and the
        // stream is live.
        check(
            unsafe {
                ffi::cudaMemcpyAsync(
                    dst_ptr,
                    src_ptr,
                    bytes,
                    ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    cuda.stream,
                )
            },
            OP,
        )
    }

    /// Copies the buffer into `out` and waits for the transfer.
    ///
    /// # Errors
    /// Returns an error unless the buffer is `f32` and `out.len()` equals
    /// [`DeviceBuffer::len`].
    pub fn download(&self, cuda: &Cuda, out: &mut [f32]) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (D2H)";
        self.check_host_len(out.len(), OP)?;
        let pointer = self.typed_ptr(DType::F32, OP)?;
        self.copy_from_device(cuda, pointer, out.as_mut_ptr().cast())
    }

    /// Copies `data` into the first `data.len()` `i32` elements of the buffer
    /// on `cuda`'s stream without synchronizing.
    pub fn upload_i32_async(&self, cuda: &Cuda, data: &[i32]) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D i32 async)";
        if self.dtype != DType::I32 {
            return Err(CudaError::invalid(OP, "buffer must be I32"));
        }
        if data.is_empty() {
            return Ok(());
        }
        self.require_len(data.len(), OP)?;
        let bytes = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| CudaError::invalid(OP, "i32 byte length overflows usize"))?;
        // SAFETY: `data` holds `data.len()` initialized i32 values (`bytes`
        // readable bytes) and small pageable H2D transfers are staged by CUDA
        // before returning.
        let raw = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes) };
        self.upload_bytes_at(cuda, 0, raw)
    }

    /// Copies `data` into the first `data.len()` `i32` elements of the buffer
    /// and waits for the transfer.
    pub fn upload_i32_prefix(&self, cuda: &Cuda, data: &[i32]) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D prefix)";
        if data.is_empty() {
            return Ok(());
        }
        self.require_len(data.len(), OP)?;
        let pointer = self.typed_ptr(DType::I32, OP)?;
        let bytes = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| CudaError::invalid(OP, "prefix byte length overflows usize"))?;
        // SAFETY: `self` holds at least `data.len()` i32 elements and `data` is
        // valid for `bytes` readable bytes; synchronized before returning.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                pointer,
                data.as_ptr().cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        };
        check(code, OP)?;
        cuda.synchronize()
    }

    /// Copies all bytes of the buffer to host memory without synchronising.
    /// The caller must synchronise the stream before reading `out`.
    pub fn download_bytes_async(&self, cuda: &Cuda, out: &mut [u8]) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (D2H bytes)";
        if out.len() != self.byte_len() {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "buffer has {} bytes, output has {}",
                    self.byte_len(),
                    out.len()
                ),
            ));
        }
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: `self.pointer` covers `out.len()` device bytes and `out` is live
        // until the caller synchronises the stream.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                out.as_mut_ptr().cast(),
                self.pointer,
                out.len(),
                ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Allocates a host `Vec<u8>` matching this buffer's byte length and queues an
    /// asynchronous device-to-host copy onto `cuda.stream`.
    pub fn snapshot_bytes_async(&self, cuda: &Cuda) -> Result<Vec<u8>, CudaError> {
        let mut buf = vec![0u8; self.byte_len()];
        self.download_bytes_async(cuda, &mut buf)?;
        Ok(buf)
    }

    /// Copies the first `out.len()` elements of dtype `expected` from the
    /// device buffer into `dst_ptr` and waits.
    fn download_prefix_raw(
        &self,
        cuda: &Cuda,
        expected: DType,
        dst_ptr: *mut c_void,
        len: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (D2H prefix)";
        if len == 0 {
            return Ok(());
        }
        self.require_len(len, OP)?;
        let pointer = self.typed_ptr(expected, OP)?;
        let bytes = len
            .checked_mul(expected.size())
            .ok_or_else(|| CudaError::invalid(OP, "prefix byte length overflows usize"))?;
        // SAFETY: caller ensures `dst_ptr` is valid for `bytes` writable bytes;
        // `self` was verified to hold at least `len` elements of `expected`.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                dst_ptr,
                pointer,
                bytes,
                ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                cuda.stream,
            )
        };
        check(code, OP)?;
        cuda.synchronize()
    }

    /// Copies `data` into the first `data.len()` elements of an `f32` buffer on
    /// `cuda.stream` without synchronising.
    pub fn upload_f32_prefix_async(&self, cuda: &Cuda, data: &[f32]) -> Result<(), CudaError> {
        self.upload_f32_at(cuda, 0, data)
    }

    /// Copies the first `out.len()` bytes of the `U8` buffer into `out` and
    /// waits.
    pub fn download_u8_prefix(&self, cuda: &Cuda, out: &mut [u8]) -> Result<(), CudaError> {
        self.download_prefix_raw(cuda, DType::U8, out.as_mut_ptr().cast(), out.len())
    }

    /// Copies the first `out.len()` `f32` elements of the buffer into `out` and
    /// waits.
    pub fn download_f32_prefix(&self, cuda: &Cuda, out: &mut [f32]) -> Result<(), CudaError> {
        self.download_prefix_raw(cuda, DType::F32, out.as_mut_ptr().cast(), out.len())
    }

    fn pinned_f32_copy_args(
        &self,
        pinned_len: usize,
        len: usize,
        operation: &'static str,
    ) -> Result<(*mut c_void, usize), CudaError> {
        self.require_len(len, operation)?;
        let device_ptr = self.typed_ptr(DType::F32, operation)?;
        if pinned_len < len {
            return Err(CudaError::invalid(
                operation,
                format!("pinned buffer has {pinned_len} elements, transfer needs {len}"),
            ));
        }
        let bytes = len
            .checked_mul(DType::F32.size())
            .ok_or_else(|| CudaError::invalid(operation, "transfer byte length overflows usize"))?;
        Ok((device_ptr, bytes))
    }

    /// Queues an asynchronous device-to-host copy of the first `len` 32-bit
    /// elements (`F32` or `I32`) into `dst[dst_offset .. dst_offset + len]` on
    /// `cuda`'s stream without synchronizing.
    pub fn download_words_into_pinned_at(
        &self,
        cuda: &Cuda,
        dst: &mut PinnedBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (D2H pinned slice)";
        if len == 0 {
            return Ok(());
        }
        if !matches!(self.dtype, DType::F32 | DType::I32) {
            return Err(CudaError::invalid(
                OP,
                format!("expected 32-bit F32 or I32 buffer, got {:?}", self.dtype),
            ));
        }
        self.require_len(len, OP)?;
        let end = dst_offset
            .checked_add(len)
            .ok_or_else(|| CudaError::invalid(OP, "pinned slice end overflows usize"))?;
        if dst.len < end {
            return Err(CudaError::invalid(
                OP,
                format!("pinned buffer has {} elements, slice needs {end}", dst.len),
            ));
        }
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| CudaError::invalid(OP, "transfer byte length overflows usize"))?;
        // SAFETY: `self` holds at least `len` 4-byte elements, `dst` holds at
        // least `dst_offset + len` writable page-locked 4-byte slots, and
        // `cuda.stream` is live.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                dst.pointer().add(dst_offset).cast(),
                self.pointer.cast_const(),
                bytes,
                ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Queues an asynchronous device-to-host copy of the first `len` `f32`
    /// elements into page-locked `dst` on `cuda`'s stream without synchronizing.
    ///
    /// The caller must synchronize the stream (or an event recorded after this
    /// call) before reading `dst`.
    pub fn download_f32_into_pinned(
        &self,
        cuda: &Cuda,
        dst: &mut PinnedBuffer,
        len: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (D2H pinned)";
        if len == 0 {
            return Ok(());
        }
        let _ = self.typed_ptr(DType::F32, OP)?;
        self.download_words_into_pinned_at(cuda, dst, 0, len)
    }

    /// Queues an asynchronous host-to-device copy of the first `len` `f32`
    /// elements from page-locked `src` on `cuda`'s stream without synchronizing.
    ///
    /// The caller must keep `src` unmodified and alive until the copy completes
    /// on `cuda`'s stream.
    pub fn upload_f32_from_pinned(
        &self,
        cuda: &Cuda,
        src: &PinnedBuffer,
        len: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D pinned)";
        if len == 0 {
            return Ok(());
        }
        let (dst_ptr, bytes) = self.pinned_f32_copy_args(src.len, len, OP)?;
        // SAFETY: `self` holds at least `len` writable f32 elements, `src` holds
        // at least `len` readable page-locked f32 elements, and `cuda.stream` is live.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                dst_ptr,
                src.pointer().cast_const().cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Queues an asynchronous host-to-device copy of `len` `i32` elements from
    /// page-locked `src[src_offset..src_offset + len]` into `self[0..len]` on
    /// `cuda`'s stream without synchronizing.
    pub fn upload_i32_from_pinned_at(
        &self,
        cuda: &Cuda,
        src: &PinnedBuffer,
        src_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D pinned i32)";
        if len == 0 {
            return Ok(());
        }
        let dst_ptr = self.typed_ptr(DType::I32, OP)?;
        self.require_len(len, OP)?;
        let end = src_offset
            .checked_add(len)
            .ok_or_else(|| CudaError::invalid(OP, "pinned slice end overflows usize"))?;
        if src.len < end {
            return Err(CudaError::invalid(
                OP,
                format!("pinned buffer has {} elements, slice needs {end}", src.len),
            ));
        }
        let bytes = len
            .checked_mul(DType::I32.size())
            .ok_or_else(|| CudaError::invalid(OP, "transfer byte length overflows usize"))?;
        // SAFETY: `self` holds at least `len` writable i32 elements, `src`
        // holds at least `src_offset + len` readable 4-byte page-locked slots,
        // and `cuda.stream` is live.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                dst_ptr,
                src.pointer().add(src_offset).cast_const().cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_pinned_bytes_at(
        &self,
        cuda: &Cuda,
        dev_byte_offset: usize,
        pin_ptr: *mut c_void,
        pin_byte_len: usize,
        pin_byte_offset: usize,
        bytes: usize,
        to_device: bool,
        operation: &'static str,
    ) -> Result<(), CudaError> {
        let dev_end = dev_byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(operation, "device byte range overflows usize"))?;
        if dev_end > self.byte_len() {
            return Err(CudaError::invalid(
                operation,
                format!(
                    "device range {dev_byte_offset}..{dev_end} out of bounds for {} bytes",
                    self.byte_len()
                ),
            ));
        }
        let pin_end = pin_byte_offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(operation, "pinned byte range overflows usize"))?;
        if pin_end > pin_byte_len {
            return Err(CudaError::invalid(
                operation,
                format!(
                    "pinned range {pin_byte_offset}..{pin_end} out of bounds for {pin_byte_len} bytes"
                ),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: both byte ranges were verified within their live allocations,
        // and `cuda.stream` is live.
        let code = unsafe {
            let dev_p = self
                .pointer
                .cast::<u8>()
                .add(dev_byte_offset)
                .cast::<c_void>();
            let host_p = pin_ptr.cast::<u8>().add(pin_byte_offset).cast::<c_void>();
            if to_device {
                ffi::cudaMemcpyAsync(
                    dev_p,
                    host_p.cast_const(),
                    bytes,
                    ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                    cuda.stream,
                )
            } else {
                ffi::cudaMemcpyAsync(
                    host_p,
                    dev_p.cast_const(),
                    bytes,
                    ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                    cuda.stream,
                )
            }
        };
        check(code, operation)
    }

    /// Queues an asynchronous host-to-device copy of `bytes` raw bytes from
    /// page-locked `src[src_byte_offset..]` into `self[dst_byte_offset..]` on
    /// `cuda`'s stream without synchronizing.
    pub fn upload_bytes_from_pinned_at(
        &self,
        cuda: &Cuda,
        dst_byte_offset: usize,
        src: &PinnedBuffer,
        src_byte_offset: usize,
        bytes: usize,
    ) -> Result<(), CudaError> {
        self.copy_pinned_bytes_at(
            cuda,
            dst_byte_offset,
            src.pointer().cast(),
            src.byte_len(),
            src_byte_offset,
            bytes,
            true,
            "cudaMemcpyAsync (H2D pinned bytes)",
        )
    }

    /// Queues an asynchronous device-to-host copy of `bytes` raw bytes from
    /// `self[src_byte_offset..]` into page-locked `dst[dst_byte_offset..]` on
    /// `cuda`'s stream without synchronizing.
    pub fn download_bytes_into_pinned_at(
        &self,
        cuda: &Cuda,
        src_byte_offset: usize,
        dst: &mut PinnedBuffer,
        dst_byte_offset: usize,
        bytes: usize,
    ) -> Result<(), CudaError> {
        self.copy_pinned_bytes_at(
            cuda,
            src_byte_offset,
            dst.pointer().cast(),
            dst.byte_len(),
            dst_byte_offset,
            bytes,
            false,
            "cudaMemcpyAsync (D2H pinned bytes)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_typed_pinned_at(
        &self,
        cuda: &Cuda,
        dtypes: &[DType],
        elem_size: usize,
        dev_offset: usize,
        pin_ptr: *mut c_void,
        pin_byte_len: usize,
        pin_offset: usize,
        len: usize,
        to_device: bool,
        operation: &'static str,
    ) -> Result<(), CudaError> {
        let _ = self.typed_ptr_either(dtypes, operation)?;
        let dev_byte_offset = dev_offset
            .checked_mul(elem_size)
            .ok_or_else(|| CudaError::invalid(operation, "device offset overflows usize"))?;
        let pin_byte_offset = pin_offset
            .checked_mul(elem_size)
            .ok_or_else(|| CudaError::invalid(operation, "pinned offset overflows usize"))?;
        let bytes = len
            .checked_mul(elem_size)
            .ok_or_else(|| CudaError::invalid(operation, "transfer byte length overflows usize"))?;
        self.copy_pinned_bytes_at(
            cuda,
            dev_byte_offset,
            pin_ptr,
            pin_byte_len,
            pin_byte_offset,
            bytes,
            to_device,
            operation,
        )
    }

    /// Queues an asynchronous H2D copy of `len` `u16` (`F16`/`BF16`) elements
    /// from `src[src_offset..]` into `self[dst_offset..]`.
    pub fn upload_u16_from_pinned_at(
        &self,
        cuda: &Cuda,
        dst_offset: usize,
        src: &PinnedBuffer,
        src_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        self.copy_typed_pinned_at(
            cuda,
            &[DType::F16, DType::BF16],
            2,
            dst_offset,
            src.pointer().cast(),
            src.byte_len(),
            src_offset,
            len,
            true,
            "cudaMemcpyAsync (H2D pinned u16)",
        )
    }

    /// Queues an asynchronous D2H copy of `len` `u16` (`F16`/`BF16`) elements
    /// from `self[src_offset..]` into `dst[dst_offset..]`.
    pub fn download_u16_into_pinned_at(
        &self,
        cuda: &Cuda,
        src_offset: usize,
        dst: &mut PinnedBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        self.copy_typed_pinned_at(
            cuda,
            &[DType::F16, DType::BF16],
            2,
            src_offset,
            dst.pointer().cast(),
            dst.byte_len(),
            dst_offset,
            len,
            false,
            "cudaMemcpyAsync (D2H pinned u16)",
        )
    }

    /// Queues an asynchronous H2D copy of `len` `i8` elements from
    /// `src[src_offset..]` into `self[dst_offset..]`.
    pub fn upload_i8_from_pinned_at(
        &self,
        cuda: &Cuda,
        dst_offset: usize,
        src: &PinnedBuffer,
        src_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        self.copy_typed_pinned_at(
            cuda,
            &[DType::I8],
            1,
            dst_offset,
            src.pointer().cast(),
            src.byte_len(),
            src_offset,
            len,
            true,
            "cudaMemcpyAsync (H2D pinned i8)",
        )
    }

    /// Queues an asynchronous D2H copy of `len` `i8` elements from
    /// `self[src_offset..]` into `dst[dst_offset..]`.
    pub fn download_i8_into_pinned_at(
        &self,
        cuda: &Cuda,
        src_offset: usize,
        dst: &mut PinnedBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        self.copy_typed_pinned_at(
            cuda,
            &[DType::I8],
            1,
            src_offset,
            dst.pointer().cast(),
            dst.byte_len(),
            dst_offset,
            len,
            false,
            "cudaMemcpyAsync (D2H pinned i8)",
        )
    }

    /// Queues an asynchronous H2D copy of `len` `f32` elements from
    /// `src[src_offset..]` into `self[dst_offset..]`.
    pub fn upload_f32_from_pinned_at(
        &self,
        cuda: &Cuda,
        dst_offset: usize,
        src: &PinnedBuffer,
        src_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        self.copy_typed_pinned_at(
            cuda,
            &[DType::F32],
            4,
            dst_offset,
            src.pointer().cast(),
            src.byte_len(),
            src_offset,
            len,
            true,
            "cudaMemcpyAsync (H2D pinned f32)",
        )
    }

    /// Queues an asynchronous D2H copy of `len` `f32` elements from
    /// `self[src_offset..]` into `dst[dst_offset..]`.
    pub fn download_f32_into_pinned_at(
        &self,
        cuda: &Cuda,
        src_offset: usize,
        dst: &mut PinnedBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        self.copy_typed_pinned_at(
            cuda,
            &[DType::F32],
            4,
            src_offset,
            dst.pointer().cast(),
            dst.byte_len(),
            dst_offset,
            len,
            false,
            "cudaMemcpyAsync (D2H pinned f32)",
        )
    }

    /// Copies `data` into the first `data.len()` `f64` elements of the buffer
    /// asynchronously on `cuda`'s stream.
    pub fn upload_f64_prefix_async(&self, cuda: &Cuda, data: &[f64]) -> Result<(), CudaError> {
        const OP: &str = "cudaMemcpyAsync (H2D f64 prefix)";
        if data.is_empty() {
            return Ok(());
        }
        self.require_len(data.len(), OP)?;
        let pointer = self.typed_ptr(DType::F64, OP)?;
        let bytes = data
            .len()
            .checked_mul(DType::F64.size())
            .ok_or_else(|| CudaError::invalid(OP, "prefix byte length overflows usize"))?;
        // SAFETY: `self` holds at least `data.len()` f64 elements and `data` is
        // valid for `bytes` readable bytes.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                pointer,
                data.as_ptr().cast(),
                bytes,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Copies the first `out.len()` `f64` elements of the buffer into `out` and
    /// waits.
    pub fn download_f64_prefix(&self, cuda: &Cuda, out: &mut [f64]) -> Result<(), CudaError> {
        self.download_prefix_raw(cuda, DType::F64, out.as_mut_ptr().cast(), out.len())
    }

    /// Copies the first `out.len()` `i32` elements of the buffer into `out` and
    /// waits.
    pub fn download_i32_prefix(&self, cuda: &Cuda, out: &mut [i32]) -> Result<(), CudaError> {
        self.download_prefix_raw(cuda, DType::I32, out.as_mut_ptr().cast(), out.len())
    }

    /// Copies an `f16` or `bf16` buffer into `out` and waits.
    pub fn download_u16(&self, cuda: &Cuda, out: &mut [u16]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr_either(&[DType::F16, DType::BF16], "cudaMemcpyAsync (D2H)")?;
        self.copy_from_device(cuda, pointer, out.as_mut_ptr().cast())
    }

    /// Copies an `i8` buffer into `out` and waits.
    pub fn download_i8(&self, cuda: &Cuda, out: &mut [i8]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::I8, "cudaMemcpyAsync (D2H)")?;
        self.copy_from_device(cuda, pointer, out.as_mut_ptr().cast())
    }

    /// Copies a `u8` buffer into `out` and waits.
    pub fn download_u8(&self, cuda: &Cuda, out: &mut [u8]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::U8, "cudaMemcpyAsync (D2H)")?;
        self.copy_from_device(cuda, pointer, out.as_mut_ptr().cast())
    }

    /// Copies an `i32` buffer into `out` and waits.
    pub fn download_i32(&self, cuda: &Cuda, out: &mut [i32]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::I32, "cudaMemcpyAsync (D2H)")?;
        self.copy_from_device(cuda, pointer, out.as_mut_ptr().cast())
    }

    /// Copies a `u64` buffer into `out` and waits.
    pub fn download_u64(&self, cuda: &Cuda, out: &mut [u64]) -> Result<(), CudaError> {
        let pointer = self.typed_ptr(DType::U64, "cudaMemcpyAsync (D2H)")?;
        self.copy_from_device(cuda, pointer, out.as_mut_ptr().cast())
    }

    fn copy_to_device(
        &self,
        cuda: &Cuda,
        dst: *mut c_void,
        src: *const c_void,
    ) -> Result<(), CudaError> {
        // SAFETY: destination and source are live for `self.byte_len()` bytes:
        // the destination was allocated by cudaMalloc with that size and the
        // source slice length was checked against it.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                dst,
                src,
                self.byte_len(),
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                cuda.stream,
            )
        };
        check(code, "cudaMemcpyAsync (H2D)")?;
        cuda.synchronize()
    }

    fn copy_from_device(
        &self,
        cuda: &Cuda,
        src: *mut c_void,
        dst: *mut c_void,
    ) -> Result<(), CudaError> {
        // SAFETY: both sides are live with `self.byte_len()` bytes. The kernel
        // work queued earlier on the same stream completes before this copy.
        let code = unsafe {
            ffi::cudaMemcpyAsync(
                dst,
                src,
                self.byte_len(),
                ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                cuda.stream,
            )
        };
        check(code, "cudaMemcpyAsync (D2H)")?;
        cuda.synchronize()
    }

    fn check_host_len(&self, host_len: usize, operation: &'static str) -> Result<(), CudaError> {
        if host_len != self.len {
            return Err(CudaError::invalid(
                operation,
                format!(
                    "host slice has {host_len} elements, device buffer has {}",
                    self.len
                ),
            ));
        }
        Ok(())
    }

    /// Checks the buffer dtype and returns its pointer as `c_void`.
    pub(crate) fn typed_ptr(
        &self,
        dtype: DType,
        operation: &'static str,
    ) -> Result<*mut c_void, CudaError> {
        if self.dtype != dtype {
            return Err(CudaError::invalid(
                operation,
                format!("expected a {:?} buffer, got {:?}", dtype, self.dtype),
            ));
        }
        Ok(self.pointer)
    }

    fn typed_ptr_either(
        &self,
        dtypes: &[DType],
        operation: &'static str,
    ) -> Result<*mut c_void, CudaError> {
        if !dtypes.contains(&self.dtype) {
            return Err(CudaError::invalid(
                operation,
                format!("expected one of {dtypes:?}, got {:?}", self.dtype),
            ));
        }
        Ok(self.pointer)
    }

    /// Checks the buffer holds at least `required` elements.
    pub(crate) fn require_len(
        &self,
        required: usize,
        operation: &'static str,
    ) -> Result<(), CudaError> {
        if self.len < required {
            return Err(CudaError::invalid(
                operation,
                format!("buffer has {} elements, kernel needs {required}", self.len),
            ));
        }
        Ok(())
    }

    pub(crate) fn f32_ptr(&self, operation: &'static str) -> Result<*mut f32, CudaError> {
        Ok(self.typed_ptr(DType::F32, operation)?.cast())
    }

    pub(crate) fn f32_const(&self, operation: &'static str) -> Result<*const f32, CudaError> {
        Ok(self.typed_ptr(DType::F32, operation)?.cast_const().cast())
    }

    pub(crate) fn f32_const_at(
        &self,
        operation: &'static str,
        offset: usize,
        need: usize,
    ) -> Result<*const f32, CudaError> {
        let end = offset
            .checked_add(need)
            .ok_or_else(|| CudaError::invalid(operation, "f32 buffer offset overflows"))?;
        self.require_len(end, operation)?;
        let base = self.f32_const(operation)?;
        // SAFETY: `offset + need <= self.len` is checked above.
        Ok(unsafe { base.add(offset) })
    }

    pub(crate) fn f32_ptr_at(
        &mut self,
        operation: &'static str,
        offset: usize,
        need: usize,
    ) -> Result<*mut f32, CudaError> {
        let end = offset
            .checked_add(need)
            .ok_or_else(|| CudaError::invalid(operation, "f32 buffer offset overflows"))?;
        self.require_len(end, operation)?;
        let base = self.f32_ptr(operation)?;
        // SAFETY: `offset + need <= self.len` is checked above.
        Ok(unsafe { base.add(offset) })
    }

    pub(crate) fn f64_ptr(&self, operation: &'static str) -> Result<*mut f64, CudaError> {
        Ok(self.typed_ptr(DType::F64, operation)?.cast())
    }

    pub(crate) fn f64_const(&self, operation: &'static str) -> Result<*const f64, CudaError> {
        Ok(self.typed_ptr(DType::F64, operation)?.cast_const().cast())
    }

    pub(crate) fn u16_ptr(&self, operation: &'static str) -> Result<*mut u16, CudaError> {
        let pointer = self.typed_ptr_either(&[DType::F16, DType::BF16], operation)?;
        Ok(pointer.cast())
    }

    pub(crate) fn u16_const(&self, operation: &'static str) -> Result<*const u16, CudaError> {
        let pointer = self.typed_ptr_either(&[DType::F16, DType::BF16], operation)?;
        Ok(pointer.cast_const().cast())
    }

    pub(crate) fn i8_ptr(&self, operation: &'static str) -> Result<*mut i8, CudaError> {
        Ok(self.typed_ptr(DType::I8, operation)?.cast())
    }

    pub(crate) fn i8_const(&self, operation: &'static str) -> Result<*const i8, CudaError> {
        Ok(self.typed_ptr(DType::I8, operation)?.cast_const().cast())
    }

    pub(crate) fn u8_ptr(&self, operation: &'static str) -> Result<*mut u8, CudaError> {
        Ok(self.typed_ptr(DType::U8, operation)?.cast())
    }

    pub(crate) fn u8_const(&self, operation: &'static str) -> Result<*const u8, CudaError> {
        Ok(self.typed_ptr(DType::U8, operation)?.cast_const().cast())
    }

    pub(crate) fn i32_ptr(&self, operation: &'static str) -> Result<*mut i32, CudaError> {
        Ok(self.typed_ptr(DType::I32, operation)?.cast())
    }

    pub(crate) fn i32_const(&self, operation: &'static str) -> Result<*const i32, CudaError> {
        Ok(self.typed_ptr(DType::I32, operation)?.cast_const().cast())
    }

    pub(crate) fn i32_const_at(
        &self,
        operation: &'static str,
        index: usize,
    ) -> Result<*const i32, CudaError> {
        self.require_len(index + 1, operation)?;
        let base = self.i32_const(operation)?;
        // SAFETY: `index < self.len` is checked above.
        Ok(unsafe { base.add(index) })
    }

    pub(crate) fn u64_ptr(&self, operation: &'static str) -> Result<*mut u64, CudaError> {
        Ok(self.typed_ptr(DType::U64, operation)?.cast())
    }

    pub(crate) fn u64_const(&self, operation: &'static str) -> Result<*const u64, CudaError> {
        Ok(self.typed_ptr(DType::U64, operation)?.cast_const().cast())
    }
}

impl fmt::Debug for DeviceBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeviceBuffer")
            .field("pointer", &self.pointer)
            .field("len", &self.len)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.slab_owner.is_none() && !self.pointer.is_null() {
            // SAFETY: the pointer came from cudaMalloc and is freed once here.
            unsafe {
                ffi::cudaFree(self.pointer);
            }
        }
    }
}

/// Page-locked (pinned) host buffer of `f32` elements allocated via
/// `cudaMallocHost`.
///
/// Enables truly asynchronous DMA transfers with [`DeviceBuffer`] without
/// hidden staging copies in the CUDA driver. Neither `Send` nor `Sync`: the
/// raw pointer keeps it on the thread whose CUDA context created it.
pub struct PinnedBuffer {
    allocation: PinnedHostAllocation,
    len: usize,
}

impl PinnedBuffer {
    /// Allocates `len` zero-initialised `f32` elements of page-locked host memory.
    pub fn new(_cuda: &Cuda, len: usize) -> Result<Self, CudaError> {
        const OP: &str = "cudaMallocHost";
        if len == 0 {
            return Err(CudaError::invalid(
                OP,
                "allocation length must be greater than zero",
            ));
        }
        let bytes = len
            .checked_mul(DType::F32.size())
            .ok_or_else(|| CudaError::invalid(OP, "allocation size overflows usize"))?;
        let allocation = PinnedHostAllocation::alloc_default(bytes, OP)?;
        let pointer = allocation.ptr().cast::<f32>();
        if !(pointer as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            return Err(CudaError::invalid(
                OP,
                "runtime returned a misaligned host pointer",
            ));
        }
        // SAFETY: `pointer` is non-null, aligned for `f32`, and valid for `len`
        // elements; zero-initialising ensures `as_slice` never reads uninit memory.
        unsafe {
            std::ptr::write_bytes(pointer, 0, len);
        }
        Ok(Self { allocation, len })
    }

    fn pointer(&self) -> *mut f32 {
        self.allocation.ptr().cast::<f32>()
    }

    /// Number of `f32` elements in this buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Total capacity of this pinned buffer in bytes (`len * 4`).
    pub fn byte_len(&self) -> usize {
        self.len * DType::F32.size()
    }

    /// Always false; allocation rejects empty buffers.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Shared view of the pinned host elements.
    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: `self.pointer()` is valid, aligned, initialised, and lives for
        // `&self`'s borrow.
        unsafe { std::slice::from_raw_parts(self.pointer(), self.len) }
    }

    /// Exclusive view of the pinned host elements.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: `self.pointer()` is valid, aligned, initialised, and uniquely
        // borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.pointer(), self.len) }
    }

    /// Shared `i32` view of the pinned 4-byte host slots.
    pub fn as_i32_slice(&self) -> &[i32] {
        // SAFETY: `i32` and `f32` have identical size and 4-byte alignment, and
        // `self.pointer()` is valid and initialised for `self.len` 4-byte words.
        unsafe { std::slice::from_raw_parts(self.pointer().cast::<i32>(), self.len) }
    }

    /// Exclusive `i32` view of the pinned 4-byte host slots.
    pub fn as_i32_mut_slice(&mut self) -> &mut [i32] {
        // SAFETY: `i32` and `f32` have identical size and 4-byte alignment, and
        // `self.pointer()` is valid, initialised, and uniquely borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.pointer().cast::<i32>(), self.len) }
    }

    /// Shared `u8` byte view of the pinned buffer (`len * 4` bytes).
    pub fn as_u8_slice(&self) -> &[u8] {
        // SAFETY: `self.pointer()` is valid and initialised for `self.byte_len()` bytes.
        unsafe { std::slice::from_raw_parts(self.pointer().cast::<u8>(), self.byte_len()) }
    }

    /// Exclusive `u8` byte view of the pinned buffer (`len * 4` bytes).
    pub fn as_u8_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.pointer()` is valid, initialised, and uniquely borrowed for `self.byte_len()` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.pointer().cast::<u8>(), self.byte_len()) }
    }

    /// Shared `u16` view of the pinned buffer (`len * 2` elements).
    pub fn as_u16_slice(&self) -> &[u16] {
        // SAFETY: `self.pointer()` is 4-byte aligned (>= align_of::<u16>()), valid,
        // and initialised for `self.len * 2` u16 elements.
        unsafe { std::slice::from_raw_parts(self.pointer().cast::<u16>(), self.len * 2) }
    }

    /// Exclusive `u16` view of the pinned buffer (`len * 2` elements).
    pub fn as_u16_mut_slice(&mut self) -> &mut [u16] {
        // SAFETY: `self.pointer()` is 4-byte aligned, valid, initialised, and uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.pointer().cast::<u16>(), self.len * 2) }
    }

    /// Shared `i8` view of the pinned buffer (`len * 4` elements).
    pub fn as_i8_slice(&self) -> &[i8] {
        // SAFETY: `self.pointer()` is valid and initialised for `self.byte_len()` i8 elements.
        unsafe { std::slice::from_raw_parts(self.pointer().cast::<i8>(), self.byte_len()) }
    }

    /// Exclusive `i8` view of the pinned buffer (`len * 4` elements).
    pub fn as_i8_mut_slice(&mut self) -> &mut [i8] {
        // SAFETY: `self.pointer()` is valid, initialised, and uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.pointer().cast::<i8>(), self.byte_len()) }
    }
}

impl fmt::Debug for PinnedBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinnedBuffer")
            .field("pointer", &self.pointer())
            .field("len", &self.len)
            .finish()
    }
}

/// Owns a non-timing CUDA event handle. `operation` prefixes allocation errors
/// because callers report the failing runtime call in their own context.
pub(crate) struct OwnedEvent {
    raw: ffi::CudaEvent,
}

impl OwnedEvent {
    pub(crate) fn new(operation: &'static str) -> Result<Self, CudaError> {
        let mut raw: ffi::CudaEvent = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-parameter.
        let code =
            unsafe { ffi::cudaEventCreateWithFlags(&mut raw, ffi::CUDA_EVENT_DISABLE_TIMING) };
        if code != ffi::CUDA_SUCCESS {
            // SAFETY: clears the thread's last-error slot.
            let _ = unsafe { ffi::cudaGetLastError() };
        }
        check(code, operation)?;
        if raw.is_null() {
            return Err(CudaError::invalid(
                operation,
                "runtime returned a null event",
            ));
        }
        Ok(Self { raw })
    }

    pub(crate) fn record(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.raw` and `stream` are live handles.
        check(
            unsafe { ffi::cudaEventRecord(self.raw, stream) },
            "cudaEventRecord",
        )
    }

    pub(crate) fn wait_on(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.raw` and `stream` are live handles.
        check(
            unsafe { ffi::cudaStreamWaitEvent(stream, self.raw, 0) },
            "cudaStreamWaitEvent",
        )
    }

    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        // SAFETY: `self.raw` is a live event handle.
        check(
            unsafe { ffi::cudaEventSynchronize(self.raw) },
            "cudaEventSynchronize",
        )
    }
}

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` came from cudaEventCreateWithFlags and is destroyed once.
            unsafe {
                ffi::cudaEventDestroy(self.raw);
            }
        }
    }
}

/// Non-timing CUDA event used to synchronise host reads/writes against specific
/// transfers on a stream without draining work queued after the event.
pub(crate) struct StreamEvent {
    event: OwnedEvent,
}

impl StreamEvent {
    pub(crate) fn new(_cuda: &Cuda) -> Result<Self, CudaError> {
        Ok(Self {
            event: OwnedEvent::new("cudaEventCreateWithFlags")?,
        })
    }

    pub(crate) fn record(&self, cuda: &Cuda) -> Result<(), CudaError> {
        self.event.record(cuda.stream)
    }

    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        self.event.synchronize()
    }
}

/// Worker-local pool of non-timing CUDA events.
///
/// Events are created once and reused only after `cudaEventQuery` reports
/// completion, so a pooled handle is never re-recorded while work from a prior
/// record is still pending.
pub(crate) struct EventPool {
    free: RefCell<Vec<ffi::CudaEvent>>,
    pending_reclaim: RefCell<Vec<ffi::CudaEvent>>,
    quarantined: RefCell<Vec<ffi::CudaEvent>>,
    last_error: Cell<Option<i32>>,
}

impl EventPool {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            free: RefCell::new(Vec::with_capacity(64)),
            pending_reclaim: RefCell::new(Vec::with_capacity(64)),
            quarantined: RefCell::new(Vec::new()),
            last_error: Cell::new(None),
        })
    }

    #[cfg(test)]
    pub(crate) fn last_error(&self) -> Option<i32> {
        self.last_error.get()
    }

    pub(crate) fn reclaim_ready(&self) {
        let pending = std::mem::take(&mut *self.pending_reclaim.borrow_mut());
        if pending.is_empty() {
            return;
        }
        let mut still_pending = Vec::new();
        for event in pending {
            let code = unsafe { ffi::cudaEventQuery(event) };
            if code == ffi::CUDA_SUCCESS {
                self.free.borrow_mut().push(event);
            } else if code == ffi::CUDA_ERROR_NOT_READY {
                still_pending.push(event);
            } else {
                let _ = unsafe { ffi::cudaGetLastError() };
                if self.last_error.get().is_none() {
                    self.last_error.set(Some(code));
                }
                self.quarantined.borrow_mut().push(event);
            }
        }
        if !still_pending.is_empty() {
            self.pending_reclaim.borrow_mut().extend(still_pending);
        }
    }

    fn acquire(pool: &Rc<Self>) -> Result<UnrecordedEvent, CudaError> {
        pool.reclaim_ready();
        let recycled = {
            let mut free = pool.free.borrow_mut();
            free.pop()
        };
        let raw = if let Some(event) = recycled {
            event
        } else {
            let mut event: ffi::CudaEvent = std::ptr::null_mut();
            let code = unsafe {
                ffi::cudaEventCreateWithFlags(&mut event, ffi::CUDA_EVENT_DISABLE_TIMING)
            };
            if code != ffi::CUDA_SUCCESS {
                let _ = unsafe { ffi::cudaGetLastError() };
                return Err(CudaError::from_code("cudaEventCreateWithFlags", code));
            }
            if event.is_null() {
                return Err(CudaError::invalid(
                    "cudaEventCreateWithFlags",
                    "runtime returned a null event",
                ));
            }
            event
        };
        Ok(UnrecordedEvent {
            raw: Some(raw),
            pool: Rc::clone(pool),
        })
    }
}

impl Drop for EventPool {
    fn drop(&mut self) {
        for event in self
            .free
            .get_mut()
            .drain(..)
            .chain(self.pending_reclaim.get_mut().drain(..))
            .chain(self.quarantined.get_mut().drain(..))
        {
            unsafe {
                let _ = ffi::cudaEventDestroy(event);
            }
        }
    }
}

struct PooledEventInner {
    raw: ffi::CudaEvent,
    pool: Rc<EventPool>,
}

impl Drop for PooledEventInner {
    fn drop(&mut self) {
        self.pool.pending_reclaim.borrow_mut().push(self.raw);
    }
}

/// An event acquired from the pool and not yet recorded.
pub(crate) struct UnrecordedEvent {
    raw: Option<ffi::CudaEvent>,
    pool: Rc<EventPool>,
}

impl UnrecordedEvent {
    pub(crate) fn record_on(mut self, stream: ffi::CudaStream) -> Result<SharedEvent, CudaError> {
        let raw = self
            .raw
            .take()
            .expect("UnrecordedEvent raw handle already consumed");
        let code = unsafe { ffi::cudaEventRecord(raw, stream) };
        if code != ffi::CUDA_SUCCESS {
            let _ = unsafe { ffi::cudaGetLastError() };
            self.pool.pending_reclaim.borrow_mut().push(raw);
            return Err(CudaError::from_code("cudaEventRecord", code));
        }
        Ok(SharedEvent {
            inner: Rc::new(PooledEventInner {
                raw,
                pool: Rc::clone(&self.pool),
            }),
        })
    }
}

impl Drop for UnrecordedEvent {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            self.pool.free.borrow_mut().push(raw);
        }
    }
}

/// A recorded event shared between a slot lease and a snapshot.
#[derive(Clone)]
pub(crate) struct SharedEvent {
    inner: Rc<PooledEventInner>,
}

impl SharedEvent {
    pub(crate) fn wait_on(&self, stream: ffi::CudaStream) -> Result<(), CudaError> {
        check(
            unsafe { ffi::cudaStreamWaitEvent(stream, self.inner.raw, 0) },
            "cudaStreamWaitEvent",
        )
    }

    pub(crate) fn is_ready(&self) -> Result<bool, CudaError> {
        let code = unsafe { ffi::cudaEventQuery(self.inner.raw) };
        if code == ffi::CUDA_SUCCESS {
            Ok(true)
        } else if code == ffi::CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            let _ = unsafe { ffi::cudaGetLastError() };
            Err(CudaError::from_code("cudaEventQuery", code))
        }
    }

    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        check(
            unsafe { ffi::cudaEventSynchronize(self.inner.raw) },
            "cudaEventSynchronize",
        )
    }
}

pub(crate) fn require(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(), CudaError> {
    let got = buffer.len;
    if got < needed {
        return Err(CudaError::invalid(
            operation,
            format!("{name} holds {got} elements, kernel needs {needed}"),
        ));
    }
    Ok(())
}

pub(crate) fn require_typed(
    operation: &'static str,
    buffer: &DeviceBuffer,
    needed: usize,
    dtype: DType,
    name: &'static str,
    expected: &'static str,
) -> Result<(), CudaError> {
    if buffer.dtype() != dtype {
        return Err(CudaError::invalid(
            operation,
            format!("{name} must be {expected}, got {:?}", buffer.dtype()),
        ));
    }
    require(operation, buffer, needed, name)
}

/// Converts a host length to a positive CUDA `int` dimension.
pub(crate) fn dim(
    operation: &'static str,
    name: &'static str,
    value: usize,
) -> Result<i32, CudaError> {
    if value == 0 {
        return Err(CudaError::invalid(
            operation,
            format!("{name} must be greater than zero"),
        ));
    }
    i32::try_from(value).map_err(|_| {
        CudaError::invalid(
            operation,
            format!("{name} = {value} does not fit in a CUDA int"),
        )
    })
}

/// Converts a host length to a CUDA `int`, allowing zero.
pub(crate) fn count(
    operation: &'static str,
    name: &'static str,
    value: usize,
) -> Result<i32, CudaError> {
    i32::try_from(value).map_err(|_| {
        CudaError::invalid(
            operation,
            format!("{name} = {value} does not fit in a CUDA int"),
        )
    })
}

/// `out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]`.
///
/// Uses one block, 256 shared-memory reduction slots, and `rsqrtf` for the
/// scale. The launch is asynchronous.
pub fn rmsnorm(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
) -> Result<(), CudaError> {
    let n = x.len;
    if out.len != n || weight.len != n {
        return Err(CudaError::invalid(
            "mantleCudaRMSNormF32",
            format!(
                "shape mismatch: out={}, x={}, weight={}",
                out.len, n, weight.len
            ),
        ));
    }
    let n_cuda = dim("mantleCudaRMSNormF32", "n", n)?;
    let out_ptr = out.f32_ptr("mantleCudaRMSNormF32")?;
    let x_ptr = x.f32_const("mantleCudaRMSNormF32")?;
    let weight_ptr = weight.f32_const("mantleCudaRMSNormF32")?;
    // SAFETY: all three buffers hold `n` f32 elements, `n_cuda` is the same
    // value as an int, and the stream is live for the duration of the launch.
    check(
        unsafe { ffi::mantleCudaRMSNormF32(out_ptr, x_ptr, weight_ptr, eps, n_cuda, cuda.stream) },
        "mantleCudaRMSNormF32",
    )
}

/// Shared validation and launch for an in-place binary `f32` op over the
/// first `n` elements.
pub(crate) fn launch_binary_f32_in_place(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    n: usize,
    op: &'static str,
    kernel: unsafe extern "C" fn(*mut f32, *const f32, i32, ffi::CudaStream) -> i32,
) -> Result<(), CudaError> {
    dst.require_len(n, op)?;
    src.require_len(n, op)?;
    let n_cuda = dim(op, "n", n)?;
    let dst_ptr = dst.f32_ptr(op)?;
    let src_ptr = src.f32_const(op)?;
    // SAFETY: both buffers hold at least `n` f32 elements and the stream is live.
    check(unsafe { kernel(dst_ptr, src_ptr, n_cuda, cuda.stream) }, op)
}

/// `dst[i] += src[i]` for the first `n` elements. The launch is asynchronous.
pub fn add_vectors_n(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    launch_binary_f32_in_place(
        cuda,
        dst,
        src,
        n,
        "mantleCudaAddVectorsF32",
        ffi::mantleCudaAddVectorsF32,
    )
}

/// `dst[i] += src[i]` for every element. The launch is asynchronous.
pub fn add_vectors(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
) -> Result<(), CudaError> {
    if dst.len != src.len {
        return Err(CudaError::invalid(
            "mantleCudaAddVectorsF32",
            format!("shape mismatch: dst={}, src={}", dst.len, src.len),
        ));
    }
    add_vectors_n(cuda, dst, src, dst.len)
}

/// Rounds the first `n` elements in place to BF16 precision
/// (round-to-nearest-even), keeping the values as `f32`. The launch is
/// asynchronous.
pub fn round_bf16_n(cuda: &Cuda, data: &mut DeviceBuffer, n: usize) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaRoundBF16InPlaceF32";
    data.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let data_ptr = data.f32_ptr(OP)?;
    // SAFETY: the buffer holds at least `n` f32 elements and is mutated in
    // place on a live stream; `&mut` gives exclusive access for the call.
    check(
        unsafe { ffi::mantleCudaRoundBF16InPlaceF32(data_ptr, n_cuda, cuda.stream) },
        OP,
    )
}

/// Rounds every element in place to BF16 precision (round-to-nearest-even),
/// keeping the value as `f32`. The launch is asynchronous.
pub fn round_bf16(cuda: &Cuda, data: &mut DeviceBuffer) -> Result<(), CudaError> {
    round_bf16_n(cuda, data, data.len)
}

#[cfg(test)]
mod tests {
    use super::{Cuda, DType, DeviceBuffer, PinnedBuffer, StreamEvent, require, require_typed};

    #[test]
    fn buffer_validation_preserves_error_messages() {
        let buffer = DeviceBuffer {
            pointer: std::ptr::null_mut(),
            len: 2,
            dtype: DType::F16,
            slab_owner: None,
        };

        let error = require("validate", &buffer, 3, "weights").unwrap_err();
        assert_eq!(
            error.to_string(),
            "validate: weights holds 2 elements, kernel needs 3"
        );
        let error = require_typed(
            "validate",
            &buffer,
            2,
            DType::F32,
            "weights",
            "an f32 buffer",
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "validate: weights must be an f32 buffer, got F16"
        );
        assert!(
            require_typed(
                "validate",
                &buffer,
                2,
                DType::F16,
                "weights",
                "an f16 buffer",
            )
            .is_ok()
        );
    }

    #[test]
    fn pinned_buffer_alloc_slice_and_async_round_trip() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        // Zero-length allocations must be rejected cleanly.
        assert!(cuda.alloc_pinned_f32(0).is_err());
        assert!(PinnedBuffer::new(&cuda, 0).is_err());

        let len = 257usize;
        let mut src = cuda.alloc_pinned_f32(len).expect("alloc src pinned");
        let mut dst = cuda.alloc_pinned_f32(len).expect("alloc dst pinned");
        assert_eq!(src.len(), len);
        assert!(!src.is_empty());
        assert!(
            src.as_slice().iter().all(|&v| v == 0.0),
            "new PinnedBuffer must be zero-initialised"
        );

        let pattern: Vec<f32> = (0..len)
            .map(|i| ((i as f32) * 0.125 - 16.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        src.as_mut_slice().copy_from_slice(&pattern);
        assert_eq!(src.as_slice(), pattern.as_slice());

        let dev = cuda.alloc_f32(len).expect("alloc device f32");
        let event = StreamEvent::new(&cuda).expect("create event");

        // Full async round-trip through DeviceBuffer.
        dev.upload_f32_from_pinned(&cuda, &src, len)
            .expect("upload_f32_from_pinned");
        dev.download_f32_into_pinned(&cuda, &mut dst, len)
            .expect("download_f32_into_pinned");
        event.record(&cuda).expect("record event");
        event.synchronize().expect("sync event");
        assert_eq!(dst.as_slice(), pattern.as_slice());

        // Partial prefix transfer must update only the requested prefix.
        let prefix = 64usize;
        dst.as_mut_slice().fill(-999.0);
        for (i, slot) in src.as_mut_slice()[..prefix].iter_mut().enumerate() {
            *slot = (i as f32) * 3.5 + 1.0;
        }
        dev.upload_f32_from_pinned(&cuda, &src, prefix)
            .expect("upload prefix");
        dev.download_f32_into_pinned(&cuda, &mut dst, prefix)
            .expect("download prefix");
        cuda.synchronize().expect("sync prefix");
        assert_eq!(&dst.as_slice()[..prefix], &src.as_slice()[..prefix]);
        assert!(
            dst.as_slice()[prefix..].iter().all(|&v| v == -999.0),
            "tail elements past prefix must remain untouched"
        );

        // Bounds checks must reject lengths past either buffer.
        assert!(dev.upload_f32_from_pinned(&cuda, &src, len + 1).is_err());
        assert!(
            dev.download_f32_into_pinned(&cuda, &mut dst, len + 1)
                .is_err()
        );
        let short = cuda.alloc_f32(16).expect("short device buffer");
        assert!(short.upload_f32_from_pinned(&cuda, &src, 32).is_err());
        assert!(short.download_f32_into_pinned(&cuda, &mut dst, 32).is_err());
        let non_f32 = cuda.alloc_i32(len).expect("i32 device buffer");
        assert!(non_f32.upload_f32_from_pinned(&cuda, &src, 8).is_err());
        assert!(
            non_f32
                .download_f32_into_pinned(&cuda, &mut dst, 8)
                .is_err()
        );
    }

    #[test]
    fn fork_aux_stream_captures_and_replays_in_cuda_graph() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let a = cuda.alloc_from(&[1.0f32, 2.0, 3.0, 4.0]).expect("alloc a");
        let b = cuda
            .alloc_from(&[10.0f32, 20.0, 30.0, 40.0])
            .expect("alloc b");
        let mut out_aux = cuda.alloc_f32(4).expect("alloc aux");
        let mut out_main = cuda.alloc_f32(4).expect("alloc main");

        let mut graph_fn = |c: &Cuda| -> Result<(), super::CudaError> {
            out_main.copy_device_range(c, &out_main, 0, &a, 0, 4)?;
            out_aux.copy_device_range(c, &out_aux, 0, &b, 0, 4)?;
            {
                let (aux, join) = c.fork_aux()?;
                crate::add_vectors(&aux, &mut out_aux, &a)?;
                crate::add_vectors(c, &mut out_main, &b)?;
                join.join()?;
            }
            crate::add_vectors(c, &mut out_main, &out_aux)?;
            Ok(())
        };
        let graph =
            crate::graph::capture_graph_no_warmup(&cuda, &mut graph_fn).expect("capture graph");

        graph.launch(&cuda).expect("launch graph");
        let mut got = vec![0.0f32; 4];
        out_main.download(&cuda, &mut got).expect("download");
        assert_eq!(got, vec![22.0, 44.0, 66.0, 88.0]);
    }
}

#[cfg(test)]
mod event_pool_tests {
    use super::*;

    #[test]
    fn event_pool_records_and_reclaims() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let event = cuda
            .acquire_event()
            .expect("acquire")
            .record_on(cuda.stream)
            .expect("record");
        event.wait_on(cuda.stream).expect("wait");
        cuda.synchronize().expect("sync");
        assert!(event.is_ready().expect("ready"));
        let pool = cuda.event_pool.as_ref().expect("pool");
        assert_eq!(pool.last_error(), None);
        drop(event);
        pool.reclaim_ready();
        assert_eq!(pool.last_error(), None);
    }
}
