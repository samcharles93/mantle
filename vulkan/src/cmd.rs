//! Single-submit command buffer recording with push-descriptor or resettable-pool dispatch.

use ash::vk;

use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{BufferSlice, DeviceBuffer};
use crate::pipeline::ComputePipeline;
use crate::profile::GpuProfiler;

const POOL_MAX_SETS: u32 = 4096;
const POOL_MAX_DESCRIPTORS: u32 = 32768;

/// Records multiple compute dispatches, barriers, and transfers into a single
/// command buffer and executes them with one queue submit and one fence wait.
pub struct CommandRecorder {
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    desc_pool: vk::DescriptorPool,
    profiler: GpuProfiler,
    recording: bool,
    bound_pipeline: vk::Pipeline,
    // Reusable scratch for descriptor updates to avoid per-dispatch heap allocs.
    buf_infos: Vec<vk::DescriptorBufferInfo>,
    writes: Vec<vk::WriteDescriptorSet<'static>>,
    workspace: Vec<DeviceBuffer>,
    tc_lut: Option<DeviceBuffer>,
}

// SAFETY: `CommandRecorder` is used with `&mut self` across a single device.
unsafe impl Send for CommandRecorder {}
unsafe impl Sync for CommandRecorder {}

impl CommandRecorder {
    pub fn new(dev: &VulkanDevice, profile: bool) -> Result<Self, VulkanError> {
        let cb_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(dev.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cbs = unsafe { dev.device.allocate_command_buffers(&cb_info) }
            .map_err(|e| VulkanError::Vulkan(format!("allocate_command_buffers: {e}")))?;
        let cb = cbs[0];

        let fence_info = vk::FenceCreateInfo::default();
        let fence = match unsafe { dev.device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe { dev.device.free_command_buffers(dev.command_pool, &[cb]) };
                return Err(VulkanError::Vulkan(format!("create_fence: {e}")));
            }
        };

        let desc_pool = if dev.push_descriptor.is_none() {
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(POOL_MAX_DESCRIPTORS)];
            let dp_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(POOL_MAX_SETS)
                .pool_sizes(&pool_sizes);
            match unsafe { dev.device.create_descriptor_pool(&dp_info, None) } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        dev.device.destroy_fence(fence, None);
                        dev.device.free_command_buffers(dev.command_pool, &[cb]);
                    }
                    return Err(VulkanError::Vulkan(format!("create_descriptor_pool: {e}")));
                }
            }
        } else {
            vk::DescriptorPool::null()
        };

        let profiler = match GpuProfiler::new(dev, profile) {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    if desc_pool != vk::DescriptorPool::null() {
                        dev.device.destroy_descriptor_pool(desc_pool, None);
                    }
                    dev.device.destroy_fence(fence, None);
                    dev.device.free_command_buffers(dev.command_pool, &[cb]);
                }
                return Err(e);
            }
        };

        Ok(Self {
            cb,
            fence,
            desc_pool,
            profiler,
            recording: false,
            bound_pipeline: vk::Pipeline::null(),
            buf_infos: Vec::with_capacity(16),
            writes: Vec::with_capacity(16),
            workspace: Vec::new(),
            tc_lut: None,
        })
    }

    /// Earlier dispatches in this recording may still reference a smaller
    /// allocation. Retire it only once the submission fence has signalled.
    pub(crate) fn reserve_workspace(
        &mut self,
        dev: &VulkanDevice,
        bytes: u64,
    ) -> Result<BufferSlice, VulkanError> {
        if self.workspace.last().is_none_or(|b| b.size < bytes) {
            self.workspace
                .push(DeviceBuffer::new_device_local(dev, bytes)?);
        }
        self.workspace
            .last()
            .expect("reserved workspace")
            .as_slice()
            .subslice(0, bytes)
    }

    pub(crate) fn tc_lut(&mut self, dev: &VulkanDevice) -> Result<BufferSlice, VulkanError> {
        if let Some(lut) = &self.tc_lut {
            return Ok(lut.as_slice());
        }
        let data = crate::as_bytes(mcf::TC_LUT_I8.as_flattened());
        let mut buf = DeviceBuffer::new_host_visible(dev, data.len() as u64, true)?;
        if let Err(e) = buf.write_host(0, data) {
            buf.destroy(dev);
            return Err(e);
        }
        let slice = buf.as_slice();
        self.tc_lut = Some(buf);
        Ok(slice)
    }

    pub fn profiler(&self) -> &GpuProfiler {
        &self.profiler
    }

    pub fn profiler_mut(&mut self) -> &mut GpuProfiler {
        &mut self.profiler
    }

    /// Starts a fresh command buffer recording batch.
    pub fn begin(&mut self, dev: &VulkanDevice) -> Result<(), VulkanError> {
        if self.recording {
            return Err(VulkanError::Vulkan(
                "command recorder already recording".into(),
            ));
        }
        unsafe {
            if self.desc_pool != vk::DescriptorPool::null() {
                dev.device
                    .reset_descriptor_pool(self.desc_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| VulkanError::Vulkan(format!("reset_descriptor_pool: {e}")))?;
            }
            dev.device
                .reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| VulkanError::Vulkan(format!("reset_command_buffer: {e}")))?;
        }
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { dev.device.begin_command_buffer(self.cb, &begin_info) }
            .map_err(|e| VulkanError::Vulkan(format!("begin_command_buffer: {e}")))?;
        self.profiler.begin_batch(dev, self.cb);
        self.bound_pipeline = vk::Pipeline::null();
        self.recording = true;
        Ok(())
    }

    /// Records one compute dispatch with optional profiler label.
    pub fn dispatch(
        &mut self,
        dev: &VulkanDevice,
        pipeline: &ComputePipeline,
        bindings: &[BufferSlice],
        push: &[u8],
        groups: [u32; 3],
        label: Option<&'static str>,
    ) -> Result<(), VulkanError> {
        if !self.recording {
            return Err(VulkanError::Vulkan("command recorder not begun".into()));
        }
        if bindings.len() != pipeline.bindings {
            return Err(VulkanError::Vulkan(format!(
                "pipeline expects {} bindings, got {}",
                pipeline.bindings,
                bindings.len()
            )));
        }
        if push.len() != pipeline.push_size {
            return Err(VulkanError::Vulkan(format!(
                "pipeline expects {} push bytes, got {}",
                pipeline.push_size,
                push.len()
            )));
        }

        let span = if label.is_some() {
            self.profiler.begin_span(dev, self.cb)
        } else {
            None
        };

        self.buf_infos.clear();
        for b in bindings {
            self.buf_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .offset(b.offset)
                    .range(b.size),
            );
        }

        unsafe {
            if pipeline.pipeline != self.bound_pipeline {
                dev.device.cmd_bind_pipeline(
                    self.cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.pipeline,
                );
                self.bound_pipeline = pipeline.pipeline;
            }

            if let Some(push_ext) = &dev.push_descriptor {
                self.writes.clear();
                for (i, info) in self.buf_infos.iter().enumerate() {
                    // SAFETY: `p_buffer_info` points into `self.buf_infos` which stays
                    // immutable for the duration of `cmd_push_descriptor_set`.
                    let write = vk::WriteDescriptorSet::default()
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&*(info as *const _)));
                    self.writes.push(write);
                }
                push_ext.cmd_push_descriptor_set(
                    self.cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &self.writes,
                );
            } else {
                let set_layouts = [pipeline.descriptor_set_layout];
                let alloc_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.desc_pool)
                    .set_layouts(&set_layouts);
                let sets = dev
                    .device
                    .allocate_descriptor_sets(&alloc_info)
                    .map_err(|e| VulkanError::Vulkan(format!("allocate_descriptor_sets: {e}")))?;
                let desc_set = sets[0];
                self.writes.clear();
                for (i, info) in self.buf_infos.iter().enumerate() {
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&*(info as *const _)));
                    self.writes.push(write);
                }
                dev.device.update_descriptor_sets(&self.writes, &[]);
                dev.device.cmd_bind_descriptor_sets(
                    self.cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[desc_set],
                    &[],
                );
            }

            if !push.is_empty() {
                dev.device.cmd_push_constants(
                    self.cb,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            dev.device
                .cmd_dispatch(self.cb, groups[0], groups[1], groups[2]);
        }

        if let Some(lbl) = label {
            self.profiler.end_span(dev, self.cb, lbl, span);
        }
        Ok(())
    }

    fn pipeline_barrier(
        &self,
        dev: &VulkanDevice,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
    ) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)];
        unsafe {
            dev.device.cmd_pipeline_barrier(
                self.cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Inserts a compute-to-compute memory barrier (SHADER_WRITE -> SHADER_READ).
    pub fn barrier(&self, dev: &VulkanDevice) {
        self.pipeline_barrier(
            dev,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        );
    }

    /// Inserts a transfer-write to compute-read/write barrier.
    pub fn transfer_to_compute_barrier(&self, dev: &VulkanDevice) {
        self.pipeline_barrier(
            dev,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        );
    }

    /// Queue submission publishes flushed host writes. Also order transfer
    /// writes (including recurrent state resets) even when tokens are mapped.
    pub(crate) fn inputs_to_compute_barrier(&self, dev: &VulkanDevice) {
        self.pipeline_barrier(
            dev,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::HOST_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        );
    }

    pub(crate) fn compute_to_host_barrier(&self, dev: &VulkanDevice) {
        self.pipeline_barrier(
            dev,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::HOST_READ,
        );
    }

    pub(crate) fn transfer_to_host_barrier(&self, dev: &VulkanDevice) {
        self.pipeline_barrier(
            dev,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::HOST_READ,
        );
    }

    /// Inserts a compute-write to transfer-read barrier.
    pub fn compute_to_transfer_barrier(&self, dev: &VulkanDevice) {
        self.pipeline_barrier(
            dev,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
    }

    /// Copies `min(src.size, dst.size)` bytes between two buffer slices.
    pub fn copy_buffer(&self, dev: &VulkanDevice, src: BufferSlice, dst: BufferSlice) {
        let size = src.size.min(dst.size);
        let region = [vk::BufferCopy::default()
            .src_offset(src.offset)
            .dst_offset(dst.offset)
            .size(size)];
        unsafe {
            dev.device
                .cmd_copy_buffer(self.cb, src.buffer, dst.buffer, &region);
        }
    }

    /// Fills a buffer slice with a 32-bit constant (size must be a multiple of 4).
    pub fn fill_buffer(&self, dev: &VulkanDevice, dst: BufferSlice, value: u32) {
        let aligned_size = dst.size - (dst.size % 4);
        if aligned_size == 0 {
            return;
        }
        unsafe {
            dev.device
                .cmd_fill_buffer(self.cb, dst.buffer, dst.offset, aligned_size, value);
        }
    }

    /// Ends recording, submits to the compute queue, waits on the fence, and collects timestamps.
    pub fn submit_and_wait(&mut self, dev: &VulkanDevice) -> Result<(), VulkanError> {
        if !self.recording {
            return Err(VulkanError::Vulkan("command recorder not begun".into()));
        }
        self.recording = false;
        unsafe { dev.device.end_command_buffer(self.cb) }
            .map_err(|e| VulkanError::Vulkan(format!("end_command_buffer: {e}")))?;

        let submit_cbs = [self.cb];
        let submits = [vk::SubmitInfo::default().command_buffers(&submit_cbs)];
        unsafe {
            dev.device
                .reset_fences(&[self.fence])
                .map_err(|e| VulkanError::Vulkan(format!("reset_fences: {e}")))?;
            dev.device
                .queue_submit(dev.queue, &submits, self.fence)
                .map_err(|e| VulkanError::Vulkan(format!("queue_submit: {e}")))?;
            if let Err(e) = dev.device.wait_for_fences(&[self.fence], true, u64::MAX) {
                // A failed wait doesn't cancel the submission. Drain it before
                // the caller can unmap, overwrite or free a referenced buffer.
                dev.device.queue_wait_idle(dev.queue).map_err(|idle| {
                    VulkanError::Vulkan(format!("wait_for_fences: {e}; queue_wait_idle: {idle}"))
                })?;
                return Err(VulkanError::Vulkan(format!("wait_for_fences: {e}")));
            }
        }
        for mut old in self
            .workspace
            .drain(..self.workspace.len().saturating_sub(1))
        {
            old.destroy(dev);
        }
        self.profiler.collect(dev)?;
        Ok(())
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        for mut buf in self.workspace.drain(..) {
            buf.destroy(dev);
        }
        if let Some(mut lut) = self.tc_lut.take() {
            lut.destroy(dev);
        }
        self.profiler.destroy(dev);
        unsafe {
            if self.desc_pool != vk::DescriptorPool::null() {
                dev.device.destroy_descriptor_pool(self.desc_pool, None);
                self.desc_pool = vk::DescriptorPool::null();
            }
            dev.device.destroy_fence(self.fence, None);
            dev.device
                .free_command_buffers(dev.command_pool, &[self.cb]);
        }
    }
}
