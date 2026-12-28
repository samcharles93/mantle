//! Device memory allocation and model I/O. Shared device-local mappings bypass
//! staging for weights, tokens and output; other allocations use chunked copies.

use std::ptr::{self, NonNull};
use std::sync::OnceLock;

use ash::vk;
use ash::vk::MemoryPropertyFlags as Memory;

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
        if end > self.size || self.offset.checked_add(end).is_none() {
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
    non_coherent_atom: Option<vk::DeviceSize>,
}

// SAFETY: `DeviceBuffer` owns its Vulkan handles and mapped host pointer; access
// is synchronised externally by `&mut` or command submission barriers.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocates a `DEVICE_LOCAL` storage + transfer buffer.
    pub fn new_device_local(dev: &VulkanDevice, size: vk::DeviceSize) -> Result<Self, VulkanError> {
        Self::new_with_flags(dev, size, &[Memory::DEVICE_LOCAL])
    }

    /// Prefer a direct mapping only for model I/O on a unified device. Internal
    /// activations and KV buffers never need a mapping, even on the same heap.
    fn new_io(dev: &VulkanDevice, size: vk::DeviceSize) -> Result<Self, VulkanError> {
        if !dev.caps.unified_memory || size > isize::MAX as u64 {
            return Self::new_device_local(dev, size);
        }
        Self::new_with_flags(dev, size, &Self::io_preferences())
    }

    fn io_preferences() -> [Memory; 4] {
        let shared = Memory::DEVICE_LOCAL | Memory::HOST_VISIBLE;
        [
            shared | Memory::HOST_COHERENT | Memory::HOST_CACHED,
            shared | Memory::HOST_COHERENT,
            shared,
            Memory::DEVICE_LOCAL,
        ]
    }

    /// Allocates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` buffer.
    pub fn new_host_visible(
        dev: &VulkanDevice,
        size: vk::DeviceSize,
        prefer_device_local: bool,
    ) -> Result<Self, VulkanError> {
        if size > isize::MAX as u64 {
            return Err(VulkanError::Vulkan("host mapping too large".into()));
        }
        let host = Memory::HOST_VISIBLE | Memory::HOST_COHERENT;
        let preferred = if prefer_device_local {
            host | Memory::DEVICE_LOCAL
        } else {
            host
        };
        Self::new_with_flags(dev, size, &[preferred, host])
    }

    fn new_with_flags(
        dev: &VulkanDevice,
        size: vk::DeviceSize,
        preferences: &[Memory],
    ) -> Result<Self, VulkanError> {
        let alloc_size = storage_size(size)?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&info, None) }
            .map_err(|e| VulkanError::Vulkan(format!("create_buffer({alloc_size}): {e}")))?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mut bits = req.memory_type_bits;
        let Some(mut candidate) = find_memory_type(&dev.memory_properties, bits, preferences)
        else {
            unsafe { dev.device.destroy_buffer(buffer, None) };
            return Err(VulkanError::Vulkan(
                "no suitable Vulkan memory type for buffer".into(),
            ));
        };

        let (memory, selected) = loop {
            let (index, flags) = candidate;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(index);
            match unsafe { dev.device.allocate_memory(&alloc, None) } {
                Ok(mem) => break (mem, flags),
                Err(e) => {
                    // A host-visible heap can fill before the local-only heap.
                    bits &= !(1 << index);
                    if matches!(
                        e,
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
                    ) && let Some(next) =
                        find_memory_type(&dev.memory_properties, bits, preferences)
                    {
                        candidate = next;
                        continue;
                    }
                    unsafe { dev.device.destroy_buffer(buffer, None) };
                    return Err(VulkanError::Vulkan(format!(
                        "allocate_memory({}): {e}",
                        req.size
                    )));
                }
            }
        };
        if let Err(e) = unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
            }
            return Err(VulkanError::Vulkan(format!("bind_buffer_memory: {e}")));
        }

        let mapped = if selected.contains(Memory::HOST_VISIBLE) {
            let result = unsafe {
                dev.device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            };
            match result {
                Ok(ptr) => match NonNull::new(ptr.cast::<u8>()) {
                    Some(ptr) => Some(ptr),
                    None => {
                        unsafe {
                            dev.device.unmap_memory(memory);
                            dev.device.destroy_buffer(buffer, None);
                            dev.device.free_memory(memory, None);
                        }
                        return Err(VulkanError::Vulkan("null mapped address".into()));
                    }
                },
                // The bound storage buffer remains usable for staged transfers.
                Err(
                    vk::Result::ERROR_MEMORY_MAP_FAILED
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY
                    | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                ) if preferences.contains(&Memory::DEVICE_LOCAL) => None,
                Err(e) => {
                    unsafe {
                        dev.device.destroy_buffer(buffer, None);
                        dev.device.free_memory(memory, None);
                    }
                    return Err(VulkanError::Vulkan(format!("map_memory: {e}")));
                }
            }
        } else {
            None
        };
        let non_coherent_atom = (mapped.is_some() && !selected.contains(Memory::HOST_COHERENT))
            .then(|| unsafe {
                dev.instance
                    .get_physical_device_properties(dev.physical_device)
                    .limits
                    .non_coherent_atom_size
            });

        Ok(Self {
            buffer,
            memory,
            size: alloc_size,
            mapped,
            non_coherent_atom,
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

    /// The entire allocation is mapped. Synchronize only touched atoms, using
    /// WHOLE_SIZE for the tail when the last atom extends past the buffer.
    fn cache_range(&self, offset: u64, size: u64) -> Option<vk::MappedMemoryRange<'static>> {
        let atom = self.non_coherent_atom?;
        if size == 0 {
            return None;
        }
        let start = offset - offset % atom;
        let end = (offset + size).next_multiple_of(atom);
        Some(
            vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(start)
                .size(if end > self.size {
                    vk::WHOLE_SIZE
                } else {
                    end - start
                }),
        )
    }

    fn write_input(&self, dev: &VulkanDevice, offset: u64, data: &[u8]) -> Result<(), VulkanError> {
        let start = usize::try_from(offset)
            .map_err(|_| VulkanError::Vulkan("mapped write offset overflow".into()))?;
        self.write_host(start, data)?;
        if let Some(range) = self.cache_range(offset, data.len() as u64) {
            unsafe { dev.device.flush_mapped_memory_ranges(&[range]) }
                .map_err(|e| VulkanError::Vulkan(format!("flush_mapped_memory_ranges: {e}")))?;
        }
        Ok(())
    }

    fn finish_output(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        bytes: usize,
    ) -> Result<(), VulkanError> {
        cmd.compute_to_host_barrier(dev);
        cmd.submit_and_wait(dev)?;
        if let Some(range) = self.cache_range(0, bytes as u64) {
            unsafe { dev.device.invalidate_mapped_memory_ranges(&[range]) }.map_err(|e| {
                VulkanError::Vulkan(format!("invalidate_mapped_memory_ranges: {e}"))
            })?;
        }
        Ok(())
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
        self.alloc_with_buffer(dev, size).map(|(_, slice)| slice)
    }

    fn alloc_with_buffer(
        &mut self,
        dev: &VulkanDevice,
        size: vk::DeviceSize,
    ) -> Result<(&DeviceBuffer, BufferSlice), VulkanError> {
        let req_size = storage_size(size)?;
        let aligned_size = req_size
            .checked_next_multiple_of(self.alignment)
            .ok_or_else(|| VulkanError::Vulkan("arena size overflow".into()))?;

        if aligned_size > self.slab_size / 2 {
            let buf = DeviceBuffer::new_io(dev, aligned_size)?;
            self.used_bytes += req_size;
            self.allocated_bytes += buf.size;
            self.dedicated.push(buf);
            let buf = self.dedicated.last().expect("dedicated buffer");
            return Ok((buf, buf.as_slice().subslice(0, req_size)?));
        }

        let index = if let Some(i) = self
            .slabs
            .iter()
            .position(|s| s.cursor + aligned_size <= s.buf.size)
        {
            i
        } else {
            let buf = DeviceBuffer::new_io(dev, self.slab_size)?;
            self.allocated_bytes += buf.size;
            self.slabs.push(ArenaSlab { buf, cursor: 0 });
            self.slabs.len() - 1
        };
        let slab = &mut self.slabs[index];
        let slice = slab.buf.as_slice().subslice(slab.cursor, req_size)?;
        slab.cursor += aligned_size;
        self.used_bytes += req_size;
        Ok((&slab.buf, slice))
    }

    pub(crate) fn upload(
        &mut self,
        dev: &VulkanDevice,
        transfers: &ModelTransfers,
        cmd: &mut CommandRecorder,
        data: &[u8],
    ) -> Result<BufferSlice, VulkanError> {
        let (buf, slice) = self.alloc_with_buffer(dev, data.len() as u64)?;
        if buf.mapped.is_some() {
            buf.write_input(dev, slice.offset, data)?;
        } else if !data.is_empty() {
            transfers
                .staging(dev)?
                .upload_bytes(dev, cmd, slice, data)?;
        }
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

/// Model I/O chooses per allocation. A fully mapped model needs no staging
/// allocation, but a single unmappable slab or output can still use one.
pub(crate) struct ModelTransfers {
    staging: OnceLock<StagingBuffer>,
    capacity: u64,
}

impl ModelTransfers {
    pub(crate) fn new(dev: &VulkanDevice, capacity: u64) -> Result<Self, VulkanError> {
        let transfers = Self {
            staging: OnceLock::new(),
            capacity,
        };
        if !dev.caps.unified_memory {
            transfers.staging(dev)?;
        }
        Ok(transfers)
    }

    pub(crate) fn staging(&self, dev: &VulkanDevice) -> Result<&StagingBuffer, VulkanError> {
        if self.staging.get().is_none()
            && let Err(mut unused) = self.staging.set(StagingBuffer::new(dev, self.capacity)?)
        {
            unused.destroy(dev);
        }
        Ok(self.staging.get().expect("initialized staging buffer"))
    }

    pub(crate) fn alloc_io(
        &self,
        dev: &VulkanDevice,
        size: u64,
    ) -> Result<DeviceBuffer, VulkanError> {
        let mut buf = DeviceBuffer::new_io(dev, size)?;
        // Resolve any fallback at load time, not mid-recording.
        if buf.mapped.is_none()
            && let Err(e) = self.staging(dev)
        {
            buf.destroy(dev);
            return Err(e);
        }
        Ok(buf)
    }

    /// Previous users of both the input and the shared staging buffer are
    /// retired by submit_and_wait before the next batch can write either.
    pub(crate) fn begin_tokens(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        dst: &DeviceBuffer,
        tokens: &[u32],
    ) -> Result<(), VulkanError> {
        let data = crate::as_bytes(tokens);
        if data.is_empty() {
            return Err(VulkanError::Vulkan("empty token batch".into()));
        }
        if dst.mapped.is_some() {
            dst.write_input(dev, 0, data)?;
            cmd.begin(dev)?;
        } else {
            let staging = self.staging(dev)?;
            let target = dst.as_slice().subslice(0, data.len() as u64)?;
            let source = staging.as_slice().subslice(0, target.size)?;
            staging.write(0, data)?;
            cmd.begin(dev)?;
            cmd.copy_buffer(dev, source, target);
        }
        cmd.inputs_to_compute_barrier(dev);
        Ok(())
    }

    pub(crate) fn readback_argmax(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        src: &DeviceBuffer,
    ) -> Result<u32, VulkanError> {
        let mut index = [[0u32; 1]];
        self.readback_rows(dev, cmd, src, 1, &mut index)?;
        Ok(index[0][0])
    }

    pub(crate) fn readback_logits(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        src: &DeviceBuffer,
        stride: usize,
        rows: &mut [Vec<f32>],
    ) -> Result<(), VulkanError> {
        self.readback_rows(dev, cmd, src, stride, rows)
    }

    /// Finish a batch into f32 logits or a single u32 argmax. Strides are in
    /// elements; only the final row's padding may be omitted from the source.
    fn readback_rows<T>(
        &self,
        dev: &VulkanDevice,
        cmd: &mut CommandRecorder,
        src: &DeviceBuffer,
        stride: usize,
        rows: &mut [impl AsMut<[T]>],
    ) -> Result<(), VulkanError> {
        let width = rows.first_mut().map_or(0, |r| r.as_mut().len());
        if width == 0 || width > stride || rows.iter_mut().any(|r| r.as_mut().len() != width) {
            return Err(VulkanError::Vulkan("invalid readback row shape".into()));
        }
        let overflow = || VulkanError::Vulkan("readback size overflow".into());
        let stride = stride.checked_mul(size_of::<T>()).ok_or_else(overflow)?;
        let row_bytes = width * size_of::<T>();
        let span = (rows.len() - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(overflow)?;
        let slice = src.as_slice().subslice(0, span as u64)?;
        if src.mapped.is_some() {
            src.finish_output(dev, cmd, span)?;
            for (i, row) in rows.iter_mut().enumerate() {
                src.read_host(i * stride, crate::as_bytes_mut(row.as_mut()))?;
            }
            return Ok(());
        }

        let staging = self.staging(dev)?;
        if row_bytes > staging.capacity() {
            cmd.submit_and_wait(dev)?;
            for (i, row) in rows.iter_mut().enumerate() {
                let row_slice = slice.subslice((i * stride) as u64, row_bytes as u64)?;
                staging.download_bytes(dev, cmd, row_slice, crate::as_bytes_mut(row.as_mut()))?;
            }
            return Ok(());
        }

        let per_copy = 1 + (staging.capacity() - row_bytes) / stride;
        for (batch, chunk) in rows.chunks_mut(per_copy).enumerate() {
            if batch != 0 {
                cmd.begin(dev)?;
            }
            let offset = batch * per_copy * stride;
            let bytes = ((chunk.len() - 1) * stride + row_bytes) as u64;
            cmd.compute_to_transfer_barrier(dev);
            cmd.copy_buffer(
                dev,
                slice.subslice(offset as u64, bytes)?,
                staging.as_slice().subslice(0, bytes)?,
            );
            cmd.transfer_to_host_barrier(dev);
            cmd.submit_and_wait(dev)?;
            for (i, row) in chunk.iter_mut().enumerate() {
                staging.read(i * stride, crate::as_bytes_mut(row.as_mut()))?;
            }
        }
        Ok(())
    }

    pub(crate) fn destroy(&mut self, dev: &VulkanDevice) {
        if let Some(mut staging) = self.staging.take() {
            staging.destroy(dev);
        }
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
            cmd.transfer_to_host_barrier(dev);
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

// Packed half weights are read as uints. A descriptor ending halfway through
// the final word makes even its low half an out-of-bounds load on robust drivers.
fn storage_size(bytes: vk::DeviceSize) -> Result<vk::DeviceSize, VulkanError> {
    bytes
        .max(16)
        .checked_next_multiple_of(4)
        .ok_or_else(|| VulkanError::Vulkan("storage buffer size overflow".into()))
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    preferences: &[Memory],
) -> Option<(u32, Memory)> {
    // Retrying after allocation failure must not select an AMD device-coherent
    // type: the device does not enable the deviceCoherentMemory feature.
    let unsupported = Memory::DEVICE_COHERENT_AMD | Memory::PROTECTED | Memory::LAZILY_ALLOCATED;
    preferences.iter().find_map(|&required| {
        (0..props.memory_type_count)
            .find(|&i| {
                let flags = props.memory_types[i as usize].property_flags;
                type_bits & (1 << i) != 0
                    && flags.contains(required)
                    && !flags.intersects(unsupported)
            })
            .map(|i| (i, required))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{
        elementwise::argmax, matmul::WeightMeta, norm_rope::embed_gather, register_all_ops,
    };
    use crate::pipeline::PipelineRegistry;

    #[test]
    fn io_memory_selection_respects_buffer_bits_and_falls_back_to_local() {
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 5,
            ..Default::default()
        };
        let local = Memory::DEVICE_LOCAL;
        let host = Memory::HOST_VISIBLE;
        let coherent = host | Memory::HOST_COHERENT;
        let types = [
            local,
            coherent,
            local | host,
            local | coherent,
            local | coherent | Memory::DEVICE_COHERENT_AMD,
        ];
        for (ty, flags) in props.memory_types.iter_mut().zip(types) {
            ty.property_flags = flags;
        }
        let select = |bits| find_memory_type(&props, bits, &DeviceBuffer::io_preferences());
        assert_eq!(select(0b1111), Some((3, local | coherent)));
        assert_eq!(select(0b0111), Some((2, local | host)));
        assert_eq!(select(0b0011), Some((0, local)));
        assert_eq!(select(0b10001), Some((0, local)));
        assert_eq!(select(0b0010), None);
    }

    #[test]
    fn non_coherent_cache_ranges_cover_partial_atoms_and_allocation_tail() {
        let buf = DeviceBuffer {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 301,
            mapped: None,
            non_coherent_atom: Some(64),
        };
        let range = |start, len| buf.cache_range(start, len).map(|r| (r.offset, r.size));
        assert_eq!(range(95, 40), Some((64, 128)));
        assert_eq!(range(128, 64), Some((128, 64)));
        assert_eq!(range(290, 11), Some((256, vk::WHOLE_SIZE)));
        assert_eq!(range(128, 0), None);
    }

    #[test]
    fn model_io_roundtrips_tokens_weights_padded_logits_and_argmax() {
        let mut dev = match VulkanDevice::new() {
            Ok(dev) => dev,
            Err(e) => {
                eprintln!("skipping model I/O: {e}");
                return;
            }
        };
        let mut reg = PipelineRegistry::new();
        register_all_ops(&dev, &mut reg).unwrap();
        let mut cmd = CommandRecorder::new(&dev, false).unwrap();
        // Exercise the fallback on UMA too. A non-UMA test device may still
        // have a suitable small shared heap; the real type bits decide.
        for unified in [false, true] {
            dev.caps.unified_memory = unified;
            let mut io = ModelTransfers::new(&dev, 4096).unwrap();
            let mut arena = DeviceArena::new(&dev);
            arena.slab_size = 4 * arena.alignment;
            assert!(arena.alloc(&dev, u64::MAX).is_err());
            let mut tokens = io.alloc_io(&dev, 16).unwrap();
            let mut logits = io.alloc_io(&dev, 32).unwrap();
            let mut result = io.alloc_io(&dev, 4).unwrap();
            let mut vals = DeviceBuffer::new_device_local(&dev, 4).unwrap();
            let mut ids = DeviceBuffer::new_device_local(&dev, 4).unwrap();
            let req = unsafe { dev.device.get_buffer_memory_requirements(tokens.buffer) };
            let direct = unified
                && find_memory_type(
                    &dev.memory_properties,
                    req.memory_type_bits,
                    &[Memory::DEVICE_LOCAL | Memory::HOST_VISIBLE],
                )
                .is_some();
            eprintln!("{} unified={unified} mapped={direct}", dev.info().name);
            assert_eq!(tokens.mapped.is_some(), direct);
            assert!(io.begin_tokens(&dev, &mut cmd, &tokens, &[0; 5]).is_err());
            let mut data = vec![4.0f32, 9.0, 2.0, 999.0, 8.0, -1.0, 3.0, 999.0];
            arena.upload(&dev, &io, &mut cmd, &[0; 16]).unwrap();
            for greedy in [false, true] {
                if greedy {
                    // Force a dedicated weight allocation instead of a slab.
                    data.resize(arena.slab_size as usize / 4, 0.0);
                }
                let table = arena
                    .upload(&dev, &io, &mut cmd, crate::as_bytes(&data))
                    .unwrap();
                assert_eq!(table.offset == 0, greedy);
                let batch: &[u32] = if greedy { &[0] } else { &[1, 0] };
                io.begin_tokens(&dev, &mut cmd, &tokens, batch).unwrap();
                embed_gather(
                    &dev,
                    &reg,
                    &mut cmd,
                    table,
                    &WeightMeta::dense(mcf::DType::F32, 2, 4, 4),
                    tokens.as_slice(),
                    logits.as_slice(),
                    batch.len() as u32,
                    1.0,
                    None,
                )
                .unwrap();
                if greedy {
                    cmd.barrier(&dev);
                    argmax(
                        &dev,
                        &reg,
                        &mut cmd,
                        logits.as_slice(),
                        vals.as_slice(),
                        ids.as_slice(),
                        result.as_slice(),
                        3,
                        None,
                    )
                    .unwrap();
                    assert_eq!(io.readback_argmax(&dev, &mut cmd, &result).unwrap(), 1);
                } else {
                    let mut rows = vec![vec![0.0; 3]; 2];
                    assert!(
                        io.readback_logits(&dev, &mut cmd, &logits, 6, &mut rows)
                            .is_err()
                    );
                    io.readback_logits(&dev, &mut cmd, &logits, 4, &mut rows)
                        .unwrap();
                    assert_eq!(rows, [[8.0, -1.0, 3.0], [4.0, 9.0, 2.0]]);
                }
            }
            assert_eq!(io.staging.get().is_none(), direct);
            for buf in [&mut tokens, &mut logits, &mut result, &mut vals, &mut ids] {
                buf.destroy(&dev);
            }
            arena.destroy(&dev);
            io.destroy(&dev);
        }
        cmd.destroy(&dev);
        reg.destroy(&dev);
    }
}
