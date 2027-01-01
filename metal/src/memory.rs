//! Unified-memory Metal buffer management and slab arena allocator.
//!
//! Apple Silicon shares physical DRAM between CPU and GPU (`StorageModeShared`),
//! so weights, KV caches, and scratch buffers are written directly without a
//! staging bounce copy.

use crate::context::MetalDevice;
use crate::error::MetalError;

/// Default slab size for sub-allocated model weights (128 MiB).
pub const DEFAULT_SLAB_BYTES: u64 = 128 * 1024 * 1024;
/// Buffer offset alignment required across all Metal GPU families.
pub const DEFAULT_BUFFER_ALIGN: u64 = 256;

#[derive(Clone, Debug)]
pub struct MemoryInfo {
    pub total: usize,
    pub used: usize,
    pub free: usize,
}

pub fn query_memory_info(dev: &MetalDevice, allocated_by_arena: usize) -> MemoryInfo {
    let total = dev.info().recommended_working_set_bytes as usize;
    let driver_used = dev.current_allocated_bytes() as usize;
    let used = driver_used.max(allocated_by_arena);
    let free = total.saturating_sub(used);
    MemoryInfo { total, used, free }
}

/// An owned Metal buffer backed by shared CPU/GPU memory.
pub struct MetalBuffer {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(crate) buffer: metal::Buffer,
    size: u64,
}

impl MetalBuffer {
    /// Allocate a zero-initialised shared buffer of at least `size` bytes.
    pub fn new_shared(dev: &MetalDevice, size: u64) -> Result<Self, MetalError> {
        let alloc_size = size.max(16);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if alloc_size > dev.info().max_buffer_length {
                return Err(MetalError::Metal(format!(
                    "buffer size {alloc_size} exceeds max_buffer_length {}",
                    dev.info().max_buffer_length
                )));
            }
            let buffer = dev
                .raw()
                .new_buffer(alloc_size, metal::MTLResourceOptions::StorageModeShared);
            // Zero newly allocated buffers to mirror deterministic state init.
            unsafe {
                std::ptr::write_bytes(buffer.contents().cast::<u8>(), 0, alloc_size as usize);
            }
            Ok(Self {
                buffer,
                size: alloc_size,
            })
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (dev, alloc_size);
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    /// Allocate a shared buffer initialised with `data`.
    pub fn from_bytes(dev: &MetalDevice, data: &[u8]) -> Result<Self, MetalError> {
        let buf = Self::new_shared(dev, data.len() as u64)?;
        if !data.is_empty() {
            buf.write_bytes(0, data)?;
        }
        Ok(buf)
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn as_slice(&self) -> BufferSlice {
        BufferSlice {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            buffer: self.buffer.clone(),
            offset: 0,
            size: self.size,
        }
    }

    pub fn subslice(&self, offset: u64, size: u64) -> Result<BufferSlice, MetalError> {
        if offset.saturating_add(size) > self.size {
            return Err(MetalError::Metal(format!(
                "buffer subslice [{offset}..{}] exceeds buffer size {}",
                offset.saturating_add(size),
                self.size
            )));
        }
        Ok(BufferSlice {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            buffer: self.buffer.clone(),
            offset,
            size,
        })
    }

    pub fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), MetalError> {
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| MetalError::Metal("buffer write offset overflow".into()))?;
        if end > self.size {
            return Err(MetalError::Metal(format!(
                "buffer write [{offset}..{end}] exceeds buffer size {}",
                self.size
            )));
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if !data.is_empty() {
                unsafe {
                    let dst = self.buffer.contents().cast::<u8>().add(offset as usize);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                }
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (offset, data);
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    pub fn read_bytes(&self, offset: u64, dst: &mut [u8]) -> Result<(), MetalError> {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| MetalError::Metal("buffer read offset overflow".into()))?;
        if end > self.size {
            return Err(MetalError::Metal(format!(
                "buffer read [{offset}..{end}] exceeds buffer size {}",
                self.size
            )));
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if !dst.is_empty() {
                unsafe {
                    let src = self.buffer.contents().cast::<u8>().add(offset as usize);
                    std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
                }
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (offset, dst);
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    pub fn read_f32(&self, offset_bytes: u64, dst: &mut [f32]) -> Result<(), MetalError> {
        let bytes = crate::as_bytes_mut(dst);
        self.read_bytes(offset_bytes, bytes)
    }

    pub fn read_u32_at(&self, offset_bytes: u64) -> Result<u32, MetalError> {
        let mut bytes = [0u8; 4];
        self.read_bytes(offset_bytes, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub fn zero(&self) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        unsafe {
            std::ptr::write_bytes(self.buffer.contents().cast::<u8>(), 0, self.size as usize);
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn raw(&self) -> &metal::Buffer {
        &self.buffer
    }
}

/// Borrowed view into a `MetalBuffer` or arena slab.
#[derive(Clone)]
pub struct BufferSlice {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(crate) buffer: metal::Buffer,
    pub offset: u64,
    pub size: u64,
}

impl BufferSlice {
    pub fn write_bytes(&self, local_offset: u64, data: &[u8]) -> Result<(), MetalError> {
        let end = local_offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| MetalError::Metal("slice write offset overflow".into()))?;
        if end > self.size {
            return Err(MetalError::Metal(format!(
                "slice write [{local_offset}..{end}] exceeds slice size {}",
                self.size
            )));
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if !data.is_empty() {
                unsafe {
                    let dst = self
                        .buffer
                        .contents()
                        .cast::<u8>()
                        .add((self.offset + local_offset) as usize);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                }
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (local_offset, data);
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    pub fn read_bytes(&self, local_offset: u64, dst: &mut [u8]) -> Result<(), MetalError> {
        let end = local_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| MetalError::Metal("slice read offset overflow".into()))?;
        if end > self.size {
            return Err(MetalError::Metal(format!(
                "slice read [{local_offset}..{end}] exceeds slice size {}",
                self.size
            )));
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if !dst.is_empty() {
                unsafe {
                    let src = self
                        .buffer
                        .contents()
                        .cast::<u8>()
                        .add((self.offset + local_offset) as usize);
                    std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
                }
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (local_offset, dst);
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn raw(&self) -> &metal::Buffer {
        &self.buffer
    }
}

struct Slab {
    buffer: MetalBuffer,
    cursor: u64,
}

/// Bump-allocating slab arena for resident model weights.
pub struct MetalArena {
    slabs: Vec<Slab>,
    align: u64,
    slab_bytes: u64,
    allocated_bytes: usize,
}

impl MetalArena {
    pub fn new(dev: &MetalDevice) -> Self {
        Self {
            slabs: Vec::new(),
            align: dev
                .caps()
                .min_buffer_offset_alignment
                .max(DEFAULT_BUFFER_ALIGN),
            slab_bytes: DEFAULT_SLAB_BYTES,
            allocated_bytes: 0,
        }
    }

    pub fn align(&self) -> u64 {
        self.align
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Allocate an aligned slice of `size` bytes from the arena.
    pub fn alloc(&mut self, dev: &MetalDevice, size: u64) -> Result<BufferSlice, MetalError> {
        let req = size.max(16);
        let align_mask = self.align - 1;

        // Large allocations (>= half slab) get a dedicated buffer so they don't fragment slabs.
        if req >= self.slab_bytes / 2 {
            let buffer = MetalBuffer::new_shared(dev, req)?;
            let slice = buffer.as_slice();
            self.allocated_bytes = self.allocated_bytes.saturating_add(req as usize);
            self.slabs.push(Slab {
                buffer,
                cursor: req,
            });
            return Ok(slice);
        }

        if let Some(slab) = self.slabs.last_mut() {
            let aligned = (slab.cursor + align_mask) & !align_mask;
            if let Some(end) = aligned.checked_add(req)
                && end <= slab.buffer.size()
            {
                slab.cursor = end;
                self.allocated_bytes = self.allocated_bytes.saturating_add(req as usize);
                return slab.buffer.subslice(aligned, req);
            }
        }

        let buffer = MetalBuffer::new_shared(dev, self.slab_bytes)?;
        let slice = buffer.subslice(0, req)?;
        self.allocated_bytes = self.allocated_bytes.saturating_add(req as usize);
        self.slabs.push(Slab {
            buffer,
            cursor: req,
        });
        Ok(slice)
    }

    /// Allocate an aligned slice and copy `bytes` directly into shared memory.
    pub fn upload(&mut self, dev: &MetalDevice, bytes: &[u8]) -> Result<BufferSlice, MetalError> {
        let slice = self.alloc(dev, bytes.len() as u64)?;
        if !bytes.is_empty() {
            slice.write_bytes(0, bytes)?;
        }
        Ok(slice)
    }
}
