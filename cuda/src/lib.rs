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

mod attn;
mod blas;
mod device;
mod elementwise;
mod ffi;
mod fused;
mod graph;
mod matvec;
mod moe;
mod mtp;
mod nvtx;
mod profile;
mod qsa;
mod recurrent;
mod streams;
mod vision;

pub use attn::*;
pub use blas::*;
pub use device::*;
pub use elementwise::*;
pub use fused::*;
pub use matvec::*;
pub use moe::*;
pub use mtp::*;
pub use profile::{Aggregate, Compute, Cost, Op, ProfileHandle, Stage};
pub use qsa::*;
pub use recurrent::*;
pub use streams::*;
pub use vision::*;

use std::ffi::c_void;
use std::fmt;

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
    stream: ffi::CudaStream,
    /// Multiprocessors on the device, which sizes how widely a launch splits.
    sm_count: usize,
    /// Present when per-operation timing is on; see [`profile`].
    profiler: Option<std::rc::Rc<profile::Recorder>>,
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
        // SAFETY: `stream` is a valid out-parameter for cudaStreamCreate.
        check(
            unsafe { ffi::cudaStreamCreate(&mut stream) },
            "cudaStreamCreate",
        )?;
        let mut device = 0i32;
        let mut sms = 0i32;
        // SAFETY: both out-parameters are valid pointers to i32.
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
        Ok(Self {
            stream,
            sm_count: usize::try_from(sms).unwrap_or(1).max(1),
            profiler: None,
        })
    }

    /// Multiprocessors on the device.
    pub fn sm_count(&self) -> usize {
        self.sm_count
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
        })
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

    /// Blocks until all work previously queued on this stream has completed.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        // SAFETY: `self.stream` was created by cudaStreamCreate and is live.
        check(
            unsafe { ffi::cudaStreamSynchronize(self.stream) },
            "cudaStreamSynchronize",
        )
    }

    pub(crate) fn begin_graph_capture(&self) -> Result<(), CudaError> {
        // SAFETY: `self.stream` is live; mode 0 is the runtime's global capture mode.
        check(
            unsafe { ffi::cudaStreamBeginCapture(self.stream, 0) },
            "cudaStreamBeginCapture",
        )
    }

    pub(crate) fn end_graph_capture(&self) -> Result<ffi::CudaGraph, CudaError> {
        let mut graph: ffi::CudaGraph = std::ptr::null_mut();
        // SAFETY: `graph` is a valid out-parameter and `self.stream` is live.
        let code = unsafe { ffi::cudaStreamEndCapture(self.stream, &mut graph) };
        let result = check(code, "cudaStreamEndCapture");
        if result.is_err() && !graph.is_null() {
            let _ = Self::destroy_graph(graph);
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
        if result.is_err() && !exec.is_null() {
            let _ = Self::destroy_graph_exec(exec);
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
        check(
            unsafe { ffi::cudaGraphLaunch(exec, self.stream) },
            "cudaGraphLaunch",
        )
    }

    pub(crate) fn destroy_graph(graph: ffi::CudaGraph) -> Result<(), CudaError> {
        // SAFETY: `graph` was returned by cudaStreamEndCapture and is destroyed once.
        check(unsafe { ffi::cudaGraphDestroy(graph) }, "cudaGraphDestroy")
    }

    pub(crate) fn destroy_graph_exec(exec: ffi::CudaGraphExec) -> Result<(), CudaError> {
        // SAFETY: `exec` was returned by cudaGraphInstantiateWithFlags and is destroyed once.
        check(
            unsafe { ffi::cudaGraphExecDestroy(exec) },
            "cudaGraphExecDestroy",
        )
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
        if !self.stream.is_null() {
            // SAFETY: the stream is owned by this `Cuda` and is destroyed once.
            unsafe {
                ffi::cudaStreamDestroy(self.stream);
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
        let pointer = self.typed_ptr(DType::F32, "cudaMemcpyAsync (D2H)")?;
        self.copy_from_device(cuda, pointer, out.as_mut_ptr().cast())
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

    /// Copies the first `out.len()` `f32` elements of the buffer into `out` and
    /// waits.
    pub fn download_f32_prefix(&self, cuda: &Cuda, out: &mut [f32]) -> Result<(), CudaError> {
        self.download_prefix_raw(cuda, DType::F32, out.as_mut_ptr().cast(), out.len())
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
        if !self.pointer.is_null() {
            // SAFETY: the pointer came from cudaMalloc and is freed once here.
            unsafe {
                ffi::cudaFree(self.pointer);
            }
        }
    }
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

/// `dst[i] += src[i]` for the first `n` elements. The launch is asynchronous.
pub fn add_vectors_n(
    cuda: &Cuda,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaAddVectorsF32";
    dst.require_len(n, OP)?;
    src.require_len(n, OP)?;
    let n_cuda = dim(OP, "n", n)?;
    let dst_ptr = dst.f32_ptr(OP)?;
    let src_ptr = src.f32_const(OP)?;
    // SAFETY: both buffers hold at least `n` f32 elements and the stream is live.
    check(
        unsafe { ffi::mantleCudaAddVectorsF32(dst_ptr, src_ptr, n_cuda, cuda.stream) },
        OP,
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
