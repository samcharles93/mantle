//! Vulkan compute backend prototype for Mantle (targeted at Pixel Tensor
//! Mali-G715 / PowerVR GPUs and desktop Vulkan devices).
//!
//! Uses `ash` with dynamic `libvulkan.so` loading, so no link-time Vulkan SDK
//! is required for host or `aarch64-linux-android` builds.

use std::ffi::CStr;
use std::ptr;

use ash::vk;

const F32_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/f32_matvec.spv"));

#[repr(C)]
#[derive(Clone, Copy)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    stride: u32,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub api_version: (u32, u32, u32),
    pub unified_memory: bool,
}

pub struct VulkanContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    info: DeviceInfo,
}

impl VulkanContext {
    /// Initialise Vulkan, pick the best compute-capable GPU, and build the
    /// `f32_matvec` compute pipeline.
    pub fn new() -> Result<Self, String> {
        // SAFETY: loads the system Vulkan loader (`libvulkan.so` / `libvulkan.so.1`).
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("vulkan load: {e}"))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"mantle")
            .application_version(vk::make_api_version(0, 1, 1, 0))
            .engine_name(c"mantle")
            .engine_version(vk::make_api_version(0, 1, 1, 0))
            .api_version(vk::API_VERSION_1_1);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: `create_info` points to valid stack structs for the call.
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("create_instance: {e}"))?;

        let res = Self::init_with_instance(entry, instance);
        if res.is_err() {
            // `init_with_instance` cleans up `instance` on error when needed.
        }
        res
    }

    fn init_with_instance(entry: ash::Entry, instance: ash::Instance) -> Result<Self, String> {
        // SAFETY: `instance` is valid.
        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        if physical_devices.is_empty() {
            // SAFETY: `instance` has no child objects yet.
            unsafe { instance.destroy_instance(None) };
            return Err("no Vulkan physical devices found".into());
        }

        let (physical_device, queue_family, props) = pick_device(&instance, &physical_devices)
            .ok_or_else(|| {
                // SAFETY: `instance` has no child objects yet.
                unsafe { instance.destroy_instance(None) };
                "no Vulkan device with a compute queue".to_string()
            })?;

        let mem_props =
            // SAFETY: `physical_device` is valid.
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let unified_memory = find_memory_type(
            &mem_props,
            u32::MAX,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .is_some();

        let name = CStr::from_bytes_until_nul(
            // SAFETY: `device_name` is a fixed `[c_char; 256]` from Vulkan.
            unsafe {
                std::slice::from_raw_parts(
                    props.device_name.as_ptr().cast::<u8>(),
                    props.device_name.len(),
                )
            },
        )
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unknown".into());

        let info = DeviceInfo {
            name,
            api_version: (
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
            ),
            unified_memory,
        };

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
        // SAFETY: `physical_device` and `device_info` are valid.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| format!("create_device: {e}"))?;

        // SAFETY: `queue_family` and index 0 were created above.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is valid.
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("create_command_pool: {e}"))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is valid.
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("create_descriptor_set_layout: {e}"))?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<MatvecParams>() as u32)];
        let set_layouts = [descriptor_set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_range);
        // SAFETY: `device` is valid.
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("create_pipeline_layout: {e}"))?;

        let words = spv_to_u32(F32_MATVEC_SPV)?;
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is valid SPIR-V from `glslc`.
        let shader_module = unsafe { device.create_shader_module(&sm_info, None) }
            .map_err(|e| format!("create_shader_module: {e}"))?;

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        // SAFETY: `shader_module` and `pipeline_layout` are valid.
        let pipelines =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) }
                .map_err(|(_, e)| format!("create_compute_pipelines: {e}"))?;
        // SAFETY: pipeline creation copied the SPIR-V module.
        unsafe { device.destroy_shader_module(shader_module, None) };

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            command_pool,
            descriptor_set_layout,
            pipeline_layout,
            pipeline: pipelines[0],
            info,
        })
    }

    pub fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    /// `dst[r] = dot(w_row_r, x)` executed on the Vulkan compute queue.
    pub fn f32_matvec(
        &self,
        dst: &mut [f32],
        w: &[f32],
        stride: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<(), String> {
        assert!(x.len() >= cols, "activation shorter than cols");
        assert!(stride >= cols, "stride shorter than cols");
        let rows = dst.len();
        if rows == 0 || cols == 0 {
            dst.fill(0.0);
            return Ok(());
        }
        assert!(
            w.len() >= (rows - 1) * stride + cols,
            "weight buffer too short"
        );

        let w_bytes = std::mem::size_of_val(w) as vk::DeviceSize;
        let x_bytes = (cols * size_of::<f32>()) as vk::DeviceSize;
        let dst_bytes = std::mem::size_of_val(dst) as vk::DeviceSize;

        let buf_w = self.create_host_buffer(w_bytes)?;
        let buf_x = self.create_host_buffer(x_bytes)?;
        let buf_dst = self.create_host_buffer(dst_bytes)?;

        let result = (|| -> Result<(), String> {
            self.write_buffer(&buf_w, w)?;
            self.write_buffer(&buf_x, &x[..cols])?;

            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(3)];
            let dp_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            // SAFETY: `self.device` is valid.
            let desc_pool = unsafe { self.device.create_descriptor_pool(&dp_info, None) }
                .map_err(|e| format!("create_descriptor_pool: {e}"))?;

            let set_layouts = [self.descriptor_set_layout];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&set_layouts);
            // SAFETY: `desc_pool` has capacity for 1 set with 3 storage buffers.
            let sets = unsafe { self.device.allocate_descriptor_sets(&alloc_info) }
                .map_err(|e| format!("allocate_descriptor_sets: {e}"))?;
            let desc_set = sets[0];

            let info_w = [vk::DescriptorBufferInfo::default()
                .buffer(buf_w.buffer)
                .offset(0)
                .range(w_bytes)];
            let info_x = [vk::DescriptorBufferInfo::default()
                .buffer(buf_x.buffer)
                .offset(0)
                .range(x_bytes)];
            let info_dst = [vk::DescriptorBufferInfo::default()
                .buffer(buf_dst.buffer)
                .offset(0)
                .range(dst_bytes)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info_w),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info_x),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info_dst),
            ];
            // SAFETY: `desc_set` and all buffer infos are valid.
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };

            let cb_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: `self.command_pool` is valid.
            let cbs = unsafe { self.device.allocate_command_buffers(&cb_info) }
                .map_err(|e| format!("allocate_command_buffers: {e}"))?;
            let cb = cbs[0];

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            let params = MatvecParams {
                rows: u32::try_from(rows).map_err(|_| "rows overflow u32")?,
                cols: u32::try_from(cols).map_err(|_| "cols overflow u32")?,
                stride: u32::try_from(stride).map_err(|_| "stride overflow u32")?,
            };
            // SAFETY: `params` is `#[repr(C)]` POD.
            let push_bytes = unsafe {
                std::slice::from_raw_parts(
                    (&raw const params).cast::<u8>(),
                    size_of::<MatvecParams>(),
                )
            };

            // SAFETY: recording valid compute commands into `cb`.
            unsafe {
                self.device
                    .begin_command_buffer(cb, &begin_info)
                    .map_err(|e| format!("begin_command_buffer: {e}"))?;
                self.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                self.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[desc_set],
                    &[],
                );
                self.device.cmd_push_constants(
                    cb,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes,
                );
                self.device.cmd_dispatch(cb, params.rows, 1, 1);
                self.device
                    .end_command_buffer(cb)
                    .map_err(|e| format!("end_command_buffer: {e}"))?;
            }

            let fence_info = vk::FenceCreateInfo::default();
            // SAFETY: `self.device` is valid.
            let fence = unsafe { self.device.create_fence(&fence_info, None) }
                .map_err(|e| format!("create_fence: {e}"))?;
            let submit_cbs = [cb];
            let submits = [vk::SubmitInfo::default().command_buffers(&submit_cbs)];
            // SAFETY: `cb` is recorded and `fence` is unsignalled.
            unsafe {
                self.device
                    .queue_submit(self.queue, &submits, fence)
                    .map_err(|e| format!("queue_submit: {e}"))?;
                self.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences: {e}"))?;
                self.device.destroy_fence(fence, None);
                self.device.free_command_buffers(self.command_pool, &[cb]);
                self.device.destroy_descriptor_pool(desc_pool, None);
            }

            self.read_buffer(&buf_dst, dst)?;
            Ok(())
        })();

        self.destroy_buffer(buf_w);
        self.destroy_buffer(buf_x);
        self.destroy_buffer(buf_dst);
        result
    }

    fn create_host_buffer(&self, size: vk::DeviceSize) -> Result<HostBuffer, String> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `self.device` is valid.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|e| format!("create_buffer: {e}"))?;
        // SAFETY: `buffer` is valid.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        let preferred = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let fallback =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_type = find_memory_type(&mem_props, req.memory_type_bits, preferred)
            .or_else(|| find_memory_type(&mem_props, req.memory_type_bits, fallback))
            .ok_or_else(|| "no host-visible Vulkan memory type".to_string())?;

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc` uses a valid memory type and size.
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| format!("allocate_memory: {e}"))?;
        // SAFETY: `memory` satisfies `req`.
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("bind_buffer_memory: {e}"))?;
        Ok(HostBuffer {
            buffer,
            memory,
            size,
        })
    }

    fn write_buffer(&self, buf: &HostBuffer, data: &[f32]) -> Result<(), String> {
        // SAFETY: `buf.memory` is host-visible and `buf.size >= size_of_val(data)`.
        unsafe {
            let mapped = self
                .device
                .map_memory(buf.memory, 0, buf.size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map_memory: {e}"))?;
            ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<f32>(), data.len());
            self.device.unmap_memory(buf.memory);
        }
        Ok(())
    }

    fn read_buffer(&self, buf: &HostBuffer, dst: &mut [f32]) -> Result<(), String> {
        // SAFETY: `buf.memory` is host-visible/coherent and GPU work has finished.
        unsafe {
            let mapped = self
                .device
                .map_memory(buf.memory, 0, buf.size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map_memory: {e}"))?;
            ptr::copy_nonoverlapping(mapped.cast::<f32>(), dst.as_mut_ptr(), dst.len());
            self.device.unmap_memory(buf.memory);
        }
        Ok(())
    }

    fn destroy_buffer(&self, buf: HostBuffer) {
        // SAFETY: buffer is no longer referenced by any submitted work.
        unsafe {
            self.device.destroy_buffer(buf.buffer, None);
            self.device.free_memory(buf.memory, None);
        }
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // SAFETY: all objects belong to `self.device`/`self.instance` and are
        // destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

struct HostBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

fn pick_device(
    instance: &ash::Instance,
    devices: &[vk::PhysicalDevice],
) -> Option<(vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> {
    let mut best: Option<(i32, vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> = None;
    for &dev in devices {
        // SAFETY: `dev` is a valid physical device handle.
        let props = unsafe { instance.get_physical_device_properties(dev) };
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(dev) };
        let Some((qidx, _)) = qfams
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            continue;
        };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
            _ => 0,
        };
        if best.as_ref().is_none_or(|(s, _, _, _)| score > *s) {
            best = Some((score, dev, qidx as u32, props));
        }
    }
    best.map(|(_, dev, qidx, props)| (dev, qidx, props))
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

fn spv_to_u32(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() {
        return Err("SPIR-V byte length is not a multiple of 4".into());
    }
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_matvec_matches_scalar_when_vulkan_present() {
        let Ok(ctx) = VulkanContext::new() else {
            return;
        };
        let rows = 17;
        let cols = 131;
        let stride = 136;
        let w: Vec<f32> = (0..rows * stride)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mut got = vec![0.0f32; rows];
        ctx.f32_matvec(&mut got, &w, stride, cols, &x)
            .expect("vulkan f32_matvec");

        for (r, &g) in got.iter().enumerate() {
            let mut want = 0.0f32;
            for c in 0..cols {
                want += w[r * stride + c] * x[c];
            }
            assert!(
                (g - want).abs() < 1e-4,
                "row {r}: got {g}, want {want} (device {:?})",
                ctx.device_info()
            );
        }
    }
}
