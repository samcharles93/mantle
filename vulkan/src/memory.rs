//! Device memory allocation: slabbed `DeviceArena`, standalone `DeviceBuffer`,
//! persistently mapped `StagingBuffer`, and `VK_EXT_memory_budget` queries.

use std::ptr::{self, NonNull};

use ash::vk;

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;

/// Default slab size for resident weight sub-allocation (128 MiB).
const DEFAULT_SLAB_BYTES: vk::DeviceSize = 128 * 1024 * 1024;
/// Default persistently mapped staging buffer size (64 MiB).
pub const DEFAULT_STAGING_BYTES: vk::DeviceSize = 64 * 1024 * 1024;

/// A lightweight descriptor-bindable view into a `vk::Buffer`.
#[derive(Clone, Copy, Debug)]
pub struct BufferSlice {
    pub buffer: vk::Buffer,
    pub offset: vk::DeviceSize,
    pub size: vk::DeviceSize,
}

impl BufferSlice {
    /// Returns a sub-range of this slice, or an error if out of bounds.
    pub fn subslice(
        self,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) -> Result<Self, VulkanError> {
        let end = offset
            .checked_add(size)
            .ok_or_else(|| VulkanError::Vulkan("buffer subslice overflow".into()))?;
        if end > self.size {
            return Err(VulkanError::Vulkan(format!(
                "buffer subslice [{offset}..{end}) exceeds slice size {}",
                self.size
            )));
        }
        Ok(Self {
            buffer: self.buffer,
            offset: self.offset + offset,
            size,
        })
    }
}

/// An owned `vk::Buffer` backed by its own `vk::DeviceMemory`.
pub struct DeviceBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    mapped: Option<NonNull<u8>>,
}

// SAFETY: `DeviceBuffer` owns its Vulkan handles and mapped host pointer; access
// is synchronised externally by `&mut` or command submission barriers.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocates a `DEVICE_LOCAL` storage + transfer buffer.
    pub fn new_device_local(dev: &VulkanDevice, size: vk::DeviceSize) -> Result<Self, VulkanError> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let preferred = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        Self::new_with_flags(dev, size, usage, preferred, None, false)
    }

    /// Allocates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` buffer.
    pub fn new_host_visible(
        dev: &VulkanDevice,
        size: vk::DeviceSize,
        prefer_device_local: bool,
    ) -> Result<Self, VulkanError> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let preferred = if prefer_device_local {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        };
        let fallback =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        Self::new_with_flags(dev, size, usage, preferred, Some(fallback), true)
    }

    fn new_with_flags(
        dev: &VulkanDevice,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        preferred: vk::MemoryPropertyFlags,
        fallback: Option<vk::MemoryPropertyFlags>,
        map_persistent: bool,
    ) -> Result<Self, VulkanError> {
        let alloc_size = size.max(16);
        let info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&info, None) }
            .map_err(|e| VulkanError::Vulkan(format!("create_buffer({alloc_size}): {e}")))?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mem_type = find_memory_type(&dev.memory_properties, req.memory_type_bits, preferred)
            .or_else(|| {
                fallback.and_then(|fb| {
                    find_memory_type(&dev.memory_properties, req.memory_type_bits, fb)
                })
            });
        let Some(mem_type) = mem_type else {
            unsafe { dev.device.destroy_buffer(buffer, None) };
            return Err(VulkanError::Vulkan(
                "no suitable Vulkan memory type for buffer".into(),
            ));
        };

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { dev.device.allocate_memory(&alloc, None) } {
            Ok(mem) => mem,
            Err(e) => {
                unsafe { dev.device.destroy_buffer(buffer, None) };
                return Err(VulkanError::Vulkan(format!(
                    "allocate_memory({}): {e}",
                    req.size
                )));
            }
        };
        if let Err(e) = unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
            }
            return Err(VulkanError::Vulkan(format!("bind_buffer_memory: {e}")));
        }

        let mapped = if map_persistent {
            let ptr = unsafe {
                dev.device
                    .map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| {
                unsafe {
                    dev.device.destroy_buffer(buffer, None);
                    dev.device.free_memory(memory, None);
                }
                VulkanError::Vulkan(format!("map_memory: {e}"))
            })?;
            NonNull::new(ptr.cast::<u8>())
        } else {
            None
        };

        Ok(Self {
            buffer,
            memory,
            size: alloc_size,
            mapped,
        })
    }

    pub fn as_slice(&self) -> BufferSlice {
        BufferSlice {
            buffer: self.buffer,
            offset: 0,
            size: self.size,
        }
    }

    pub fn mapped_ptr(&self) -> Option<NonNull<u8>> {
        self.mapped
    }

    /// Writes `data` into a persistently mapped host-visible buffer.
    pub fn write_host(&self, offset: usize, data: &[u8]) -> Result<(), VulkanError> {
        let Some(ptr) = self.mapped else {
            return Err(VulkanError::Vulkan("buffer is not host-mapped".into()));
        };
        let end = offset
            .checked_add(data.len())
            .ok_or_else(|| VulkanError::Vulkan("write offset overflow".into()))?;
        if end as vk::DeviceSize > self.size {
            return Err(VulkanError::Vulkan(format!(
                "write [{offset}..{end}) past buffer size {}",
                self.size
            )));
        }
        // SAFETY: `ptr` is valid for `self.size` bytes and `data` fits within bounds.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr().add(offset), data.len());
        }
        Ok(())
    }

    /// Reads `dst.len()` bytes from a persistently mapped host-visible buffer.
    pub fn read_host(&self, offset: usize, dst: &mut [u8]) -> Result<(), VulkanError> {
        let Some(ptr) = self.mapped else {
            return Err(VulkanError::Vulkan("buffer is not host-mapped".into()));
        };
        let end = offset
            .checked_add(dst.len())
            .ok_or_else(|| VulkanError::Vulkan("read offset overflow".into()))?;
        if end as vk::DeviceSize > self.size {
            return Err(VulkanError::Vulkan(format!(
                "read [{offset}..{end}) past buffer size {}",
                self.size
            )));
        }
        // SAFETY: `ptr` is valid for `self.size` bytes and `dst` fits within bounds.
        unsafe {
            ptr::copy_nonoverlapping(ptr.as_ptr().add(offset), dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        if self.buffer == vk::Buffer::null() {
            return;
        }
        unsafe {
            if self.mapped.take().is_some() {
                dev.device.unmap_memory(self.memory);
            }
            dev.device.destroy_buffer(self.buffer, None);
            dev.device.free_memory(self.memory, None);
        }
        self.buffer = vk::Buffer::null();
        self.memory = vk::DeviceMemory::null();
    }
}

struct ArenaSlab {
    buf: DeviceBuffer,
    cursor: vk::DeviceSize,
}

/// Slab-based `DEVICE_LOCAL` sub-allocator for resident model weights.
pub struct DeviceArena {
    slabs: Vec<ArenaSlab>,
    dedicated: Vec<DeviceBuffer>,
    slab_size: vk::DeviceSize,
    alignment: vk::DeviceSize,
    used_bytes: u64,
    allocated_bytes: u64,
}

impl DeviceArena {
    pub fn new(dev: &VulkanDevice) -> Self {
        let alignment = dev.caps.min_storage_buffer_offset_alignment.max(256);
        Self {
            slabs: Vec::new(),
            dedicated: Vec::new(),
            slab_size: DEFAULT_SLAB_BYTES,
            alignment,
            used_bytes: 0,
            allocated_bytes: 0,
        }
    }

    /// Sub-allocates an aligned `BufferSlice` of at least `size` bytes.
    pub fn alloc(
        &mut self,
        dev: &VulkanDevice,
        size: vk::DeviceSize,
    ) -> Result<BufferSlice, VulkanError> {
        let req_size = size.max(16);
        let aligned_size = align_up(req_size, self.alignment);

        if aligned_size > self.slab_size / 2 {
            let buf = DeviceBuffer::new_device_local(dev, aligned_size)?;
            let slice = BufferSlice {
                buffer: buf.buffer,
                offset: 0,
                size: req_size,
            };
            self.used_bytes += req_size;
            self.allocated_bytes += buf.size;
            self.dedicated.push(buf);
            return Ok(slice);
        }

        for slab in &mut self.slabs {
            let start = align_up(slab.cursor, self.alignment);
            if start + req_size <= slab.buf.size {
                slab.cursor = start + req_size;
                self.used_bytes += req_size;
                return Ok(BufferSlice {
                    buffer: slab.buf.buffer,
                    offset: start,
                    size: req_size,
                });
            }
        }

        let buf = DeviceBuffer::new_device_local(dev, self.slab_size)?;
        self.allocated_bytes += buf.size;
        let slice = BufferSlice {
            buffer: buf.buffer,
            offset: 0,
            size: req_size,
        };
        self.used_bytes += req_size;
        self.slabs.push(ArenaSlab {
            buf,
            cursor: req_size,
        });
        Ok(slice)
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len() + self.dedicated.len()
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        for slab in &mut self.slabs {
            slab.buf.destroy(dev);
        }
        for buf in &mut self.dedicated {
            buf.destroy(dev);
        }
        self.slabs.clear();
        self.dedicated.clear();
        self.used_bytes = 0;
        self.allocated_bytes = 0;
    }
}

/// Persistently mapped staging buffer for chunked H2D / D2H transfers.
pub struct StagingBuffer {
    buf: DeviceBuffer,
}

impl StagingBuffer {
    pub fn new(dev: &VulkanDevice, capacity: vk::DeviceSize) -> Result<Self, VulkanError> {
        let buf = DeviceBuffer::new_host_visible(dev, capacity.max(4096), false)?;
        Ok(Self { buf })
    }

    pub fn capacity(&self) -> usize {
        self.buf.size as usize
    }

    pub fn as_slice(&self) -> BufferSlice {
        self.buf.as_slice()
    }

    pub fn write(&self, offset: usize, data: &[u8]) -> Result<(), VulkanError> {
        self.buf.write_host(offset, data)
    }

    pub fn read(&self, offset: usize, dst: &mut [u8]) -> Result<(), VulkanError> {
        self.buf.read_host(offset, dst)
    }

    /// Uploads `data` to `dst` in chunks, submitting via `cmd` and waiting.
    pub fn upload_bytes(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        dst: BufferSlice,
        data: &[u8],
    ) -> Result<(), VulkanError> {
        if data.is_empty() {
            return Ok(());
        }
        if (data.len() as vk::DeviceSize) > dst.size {
            return Err(VulkanError::Vulkan(format!(
                "upload {} bytes exceeds destination slice {}",
                data.len(),
                dst.size
            )));
        }
        let chunk_cap = self.capacity();
        let mut offset = 0usize;
        while offset < data.len() {
            let len = (data.len() - offset).min(chunk_cap);
            self.write(0, &data[offset..offset + len])?;
            let src_slice = self.buf.as_slice().subslice(0, len as vk::DeviceSize)?;
            let dst_slice = dst.subslice(offset as vk::DeviceSize, len as vk::DeviceSize)?;
            cmd.begin(dev)?;
            cmd.copy_buffer(dev, src_slice, dst_slice);
            cmd.transfer_to_compute_barrier(dev);
            cmd.submit_and_wait(dev)?;
            offset += len;
        }
        Ok(())
    }

    /// Finish the recorded compute batch with a strided readback into the
    /// final host rows. Only the last row's padding can be omitted per copy.
    pub(crate) fn readback_rows(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        src: BufferSlice,
        stride: usize,
        rows: &mut [Vec<f32>],
    ) -> Result<(), VulkanError> {
        debug_assert!(!rows.is_empty());
        let width = rows[0].len();
        debug_assert!(width > 0 && width <= stride && rows.iter().all(|r| r.len() == width));
        let stride = stride * size_of::<f32>();
        let row_bytes = width * size_of::<f32>();
        if row_bytes > self.capacity() {
            cmd.submit_and_wait(dev)?;
            for (i, row) in rows.iter_mut().enumerate() {
                let slice = src.subslice((i * stride) as u64, row_bytes as u64)?;
                self.download_bytes(dev, cmd, slice, crate::as_bytes_mut(row))?;
            }
            return Ok(());
        }

        let per_copy = 1 + (self.capacity() - row_bytes) / stride;
        for (batch, chunk) in rows.chunks_mut(per_copy).enumerate() {
            if batch != 0 {
                cmd.begin(dev)?;
            }
            let offset = batch * per_copy * stride;
            let bytes = ((chunk.len() - 1) * stride + row_bytes) as u64;
            cmd.compute_to_transfer_barrier(dev);
            cmd.copy_buffer(
                dev,
                src.subslice(offset as u64, bytes)?,
                self.as_slice().subslice(0, bytes)?,
            );
            cmd.submit_and_wait(dev)?;
            for (i, row) in chunk.iter_mut().enumerate() {
                self.read(i * stride, crate::as_bytes_mut(row))?;
            }
        }
        Ok(())
    }

    /// Downloads `dst.len()` bytes from `src` in chunks via `cmd`.
    pub fn download_bytes(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        src: BufferSlice,
        dst: &mut [u8],
    ) -> Result<(), VulkanError> {
        if dst.is_empty() {
            return Ok(());
        }
        if (dst.len() as vk::DeviceSize) > src.size {
            return Err(VulkanError::Vulkan(format!(
                "download {} bytes exceeds source slice {}",
                dst.len(),
                src.size
            )));
        }
        let chunk_cap = self.capacity();
        let mut offset = 0usize;
        while offset < dst.len() {
            let len = (dst.len() - offset).min(chunk_cap);
            let src_slice = src.subslice(offset as vk::DeviceSize, len as vk::DeviceSize)?;
            let dst_slice = self.buf.as_slice().subslice(0, len as vk::DeviceSize)?;
            cmd.begin(dev)?;
            cmd.compute_to_transfer_barrier(dev);
            cmd.copy_buffer(dev, src_slice, dst_slice);
            cmd.submit_and_wait(dev)?;
            self.read(0, &mut dst[offset..offset + len])?;
            offset += len;
        }
        Ok(())
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        self.buf.destroy(dev);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VramInfo {
    pub total: u64,
    pub free: u64,
}

/// Queries total and free `DEVICE_LOCAL` VRAM using `VK_EXT_memory_budget`
/// when available, falling back to `device_local_heap_bytes - tracked_used`.
pub fn query_vram_info(dev: &VulkanDevice, tracked_used: u64) -> VramInfo {
    if dev.caps.memory_budget {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            dev.instance
                .get_physical_device_memory_properties2(dev.physical_device, &mut props2);
        }
        let mut total = 0u64;
        let mut free = 0u64;
        for i in 0..dev.memory_properties.memory_heap_count as usize {
            if dev.memory_properties.memory_heaps[i]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            {
                let heap_budget = budget.heap_budget[i];
                let heap_usage = budget.heap_usage[i];
                total += dev.memory_properties.memory_heaps[i].size;
                free += heap_budget.saturating_sub(heap_usage);
            }
        }
        if total > 0 {
            return VramInfo { total, free };
        }
    }
    let total = dev.caps.device_local_heap_bytes;
    VramInfo {
        total,
        free: total.saturating_sub(tracked_used),
    }
}

fn align_up(value: vk::DeviceSize, alignment: vk::DeviceSize) -> vk::DeviceSize {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..props.memory_type_count {
        let supported = (type_bits & (1 << i)) != 0;
        let flags = props.memory_types[i as usize].property_flags;
        if supported && flags.contains(required) {
            return Some(i);
        }
    }
    None
}
