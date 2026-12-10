//! Vulkan compute backend for Mantle (targeted at Pixel Tensor Mali-G715 /
//! PowerVR GPUs and desktop Vulkan devices).
//!
//! Uses `ash` with dynamic `libvulkan.so` loading, so no link-time Vulkan SDK
//! is required for host or `aarch64-linux-android` builds.
//!
//! # Layout and numerical contracts
//!
//! `k4` weights are repacked block-major (see
//! [`mantle_kernels::gemm::quant::build_packed4_block_major`]) and uploaded once
//! per matrix, so the buffers stay resident in `DEVICE_LOCAL | HOST_VISIBLE`
//! memory instead of being copied per call.
//!
//! One invocation owns one output row and walks every block of it, which keeps
//! the scale fold in the same order as the CPU kernel: integer block dots are
//! exact, so `k4_matvec` is bit-identical to
//! [`mantle_kernels::gemm::quant::matvec_packed4`], not merely close.

use std::mem::size_of;
use std::ptr;

use ash::vk;
use mantle_kernels::gemm::quant::BuiltPacked4BlockMajor;
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};

const F32_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/f32_matvec.spv"));
const K4_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k4_matvec.spv"));

/// Invocations per workgroup in both shaders.
const WORKGROUP: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct K4Params {
    rows: u32,
    blocks: u32,
    super_blocks: u32,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub api_version: (u32, u32, u32),
    pub unified_memory: bool,
}

/// A compute pipeline with its descriptor set layout and push-constant size.
struct Pipeline {
    descriptor_set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

pub struct VulkanContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    f32_matvec: Pipeline,
    k4_matvec: Pipeline,
    info: DeviceInfo,
}

/// A resident `k4` weight matrix: repacked block-major and uploaded once.
///
/// Borrows the context, so it cannot outlive the device that owns its memory.
pub struct K4Matrix<'a> {
    ctx: &'a VulkanContext,
    data: HostBuffer,
    subs: HostBuffer,
    supers: HostBuffer,
    rows: usize,
    blocks: usize,
}

impl Drop for K4Matrix<'_> {
    fn drop(&mut self) {
        self.ctx.destroy_buffer(&self.data);
        self.ctx.destroy_buffer(&self.subs);
        self.ctx.destroy_buffer(&self.supers);
    }
}

impl K4Matrix<'_> {
    /// Output rows of the matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// 32-element blocks per row.
    pub fn blocks_per_row(&self) -> usize {
        self.blocks
    }
}

impl VulkanContext {
    /// Initialise Vulkan, pick the best compute-capable GPU, and build the
    /// `f32_matvec` and `k4_matvec` compute pipelines.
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

        Self::init_with_instance(entry, instance)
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

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
        // SAFETY: `device_info` describes one compute queue.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| format!("create_device: {e}"))?;
        // SAFETY: `queue_family` came from this device.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is valid.
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("create_command_pool: {e}"))?;

        let f32_matvec = build_pipeline(&device, F32_MATVEC_SPV, 3, size_of::<MatvecParams>())?;
        let k4_matvec = build_pipeline(&device, K4_MATVEC_SPV, 6, size_of::<K4Params>())?;

        let heap = unsafe {
            instance
                .get_physical_device_memory_properties(physical_device)
                .memory_types
        };
        let unified_memory = (0..vk::MAX_MEMORY_TYPES).any(|i| {
            let flags = heap[i].property_flags;
            flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        });
        let name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".to_string());
        let v = props.api_version;
        let info = DeviceInfo {
            name,
            api_version: (
                vk::api_version_major(v),
                vk::api_version_minor(v),
                vk::api_version_patch(v),
            ),
            unified_memory,
        };

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            command_pool,
            f32_matvec,
            k4_matvec,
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

        let buf_w = self.create_host_buffer(byte_len(w))?;
        let buf_x = self.create_host_buffer(byte_len(&x[..cols]))?;
        let buf_dst = self.create_host_buffer(byte_len(dst))?;

        let result = (|| -> Result<(), String> {
            self.write_bytes(&buf_w, as_bytes(&w[..(rows - 1) * stride + cols]))?;
            self.write_bytes(&buf_x, as_bytes(&x[..cols]))?;
            let params = MatvecParams {
                rows: u32::try_from(rows).map_err(|_| "rows overflow u32")?,
                cols: u32::try_from(cols).map_err(|_| "cols overflow u32")?,
                stride: u32::try_from(stride).map_err(|_| "stride overflow u32")?,
            };
            // The f32 shader gives each row one workgroup of 64 threads that
            // reduce in shared memory, so dispatch one group per row.
            let groups = u32::try_from(rows).map_err(|_| "rows overflow u32")?;
            self.dispatch(
                &self.f32_matvec,
                &[&buf_w, &buf_x, &buf_dst],
                push_bytes(&params),
                groups,
            )?;
            self.read_buffer(&buf_dst, dst)
        })();

        self.destroy_buffer(&buf_w);
        self.destroy_buffer(&buf_x);
        self.destroy_buffer(&buf_dst);
        result
    }

    /// Repacks and uploads a `k4` matrix into resident buffers.
    ///
    /// The repack is a pure stride change (see
    /// [`BuiltPacked4BlockMajor`]), so the resident bytes fold exactly the
    /// values the CPU kernel folds. Costs one extra pass over the payload at
    /// load time and one copy in device memory.
    pub fn upload_k4(&self, w: &BuiltPacked4BlockMajor) -> Result<K4Matrix<'_>, String> {
        let data = self.upload_bytes(&w.data)?;
        let subs = self.upload_f32(&w.subs)?;
        let supers = self.upload_f32(&w.supers)?;
        Ok(K4Matrix {
            ctx: self,
            data,
            subs,
            supers,
            rows: w.rows,
            blocks: w.blocks_per_row,
        })
    }

    /// `dst[row] = sum over blocks of dot(w4_row_block, x_block) * scales`,
    /// bit-identical to the CPU `k4` matvec.
    ///
    /// The activation is quantised on the host, with the same kernel the CPU
    /// path uses, so both sides fold the same integers.
    pub fn k4_matvec(&self, dst: &mut [f32], w: &K4Matrix<'_>, x: &[f32]) -> Result<(), String> {
        let blocks = w.blocks;
        let rows = w.rows;
        if dst.len() < rows {
            return Err(format!("dst holds {} rows, matrix has {rows}", dst.len()));
        }
        if blocks == 0 || rows == 0 {
            dst.fill(0.0);
            return Ok(());
        }
        if x.len() < blocks * 32 {
            return Err(format!(
                "activation holds {} values, {blocks} blocks need {}",
                x.len(),
                blocks * 32
            ));
        }

        let mut xq = vec![0i8; blocks * 32];
        let mut xscales = vec![0.0f32; blocks];
        quantize_activation_blocks(
            x,
            blocks,
            &mut xscales,
            QuantOutputs {
                q8_pair: Some(&mut xq),
                ..Default::default()
            },
        );

        let buf_xq = self.create_host_buffer(xq.len() as vk::DeviceSize)?;
        let buf_xs = self.upload_f32(&xscales)?;
        let buf_dst = self.create_host_buffer(byte_len(&dst[..rows]))?;

        let result = (|| -> Result<(), String> {
            self.write_bytes(&buf_xq, as_bytes(&xq))?;
            let params = K4Params {
                rows: u32::try_from(rows).map_err(|_| "rows overflow u32")?,
                blocks: u32::try_from(blocks).map_err(|_| "blocks overflow u32")?,
                super_blocks: u32::try_from(blocks.div_ceil(8))
                    .map_err(|_| "super blocks overflow u32")?,
            };
            let groups = u32::try_from(rows.div_ceil(WORKGROUP as usize))
                .map_err(|_| "rows overflow u32")?;
            self.dispatch(
                &self.k4_matvec,
                &[&w.data, &w.subs, &w.supers, &buf_xq, &buf_xs, &buf_dst],
                push_bytes(&params),
                groups,
            )?;
            self.read_buffer(&buf_dst, &mut dst[..rows])
        })();

        self.destroy_buffer(&buf_xq);
        self.destroy_buffer(&buf_xs);
        self.destroy_buffer(&buf_dst);
        result
    }

    fn create_host_buffer(&self, size: vk::DeviceSize) -> Result<HostBuffer, String> {
        let size = size.max(4);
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

    fn upload_bytes(&self, data: &[u8]) -> Result<HostBuffer, String> {
        let buf = self.create_host_buffer(data.len() as vk::DeviceSize)?;
        self.write_bytes(&buf, data)?;
        Ok(buf)
    }

    fn upload_f32(&self, data: &[f32]) -> Result<HostBuffer, String> {
        let buf = self.create_host_buffer(byte_len(data))?;
        self.write_bytes(&buf, as_bytes(data))?;
        Ok(buf)
    }

    fn write_bytes(&self, buf: &HostBuffer, data: &[u8]) -> Result<(), String> {
        if data.len() as vk::DeviceSize > buf.size {
            return Err("write past the end of a Vulkan buffer".into());
        }
        // SAFETY: `buf.memory` is host-visible and `data` fits in `buf.size`.
        unsafe {
            let mapped = self
                .device
                .map_memory(buf.memory, 0, buf.size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map_memory: {e}"))?;
            ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
            self.device.unmap_memory(buf.memory);
        }
        Ok(())
    }

    fn read_buffer(&self, buf: &HostBuffer, dst: &mut [f32]) -> Result<(), String> {
        let bytes = byte_len(dst);
        if bytes > buf.size {
            return Err("read past the end of a Vulkan buffer".into());
        }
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

    fn destroy_buffer(&self, buf: &HostBuffer) {
        // SAFETY: buffer is no longer referenced by any submitted work.
        unsafe {
            self.device.destroy_buffer(buf.buffer, None);
            self.device.free_memory(buf.memory, None);
        }
    }

    /// Records and runs one dispatch, then waits for it to finish.
    fn dispatch(
        &self,
        pipeline: &Pipeline,
        buffers: &[&HostBuffer],
        push: &[u8],
        groups: u32,
    ) -> Result<(), String> {
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(buffers.len() as u32)];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `self.device` is valid.
        let desc_pool = unsafe { self.device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| format!("create_descriptor_pool: {e}"))?;

        let result = (|| -> Result<(), String> {
            let set_layouts = [pipeline.descriptor_set_layout];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&set_layouts);
            // SAFETY: `desc_pool` has capacity for one set of `buffers.len()`
            // storage buffers, matching the pipeline layout.
            let sets = unsafe { self.device.allocate_descriptor_sets(&alloc_info) }
                .map_err(|e| format!("allocate_descriptor_sets: {e}"))?;
            let desc_set = sets[0];

            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
                .iter()
                .map(|b| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b.buffer)
                        .offset(0)
                        .range(b.size)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            // SAFETY: every write targets this set with a live buffer.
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
            // SAFETY: recording valid compute commands into `cb`.
            unsafe {
                self.device
                    .begin_command_buffer(cb, &begin_info)
                    .map_err(|e| format!("begin_command_buffer: {e}"))?;
                self.device.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[desc_set],
                    &[],
                );
                self.device.cmd_push_constants(
                    cb,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
                self.device.cmd_dispatch(cb, groups, 1, 1);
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
            }
            Ok(())
        })();

        // SAFETY: the fence has been waited on, so no work references the pool.
        unsafe { self.device.destroy_descriptor_pool(desc_pool, None) };
        result
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // SAFETY: all objects belong to `self.device`/`self.instance` and are
        // destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.device_wait_idle();
            for p in [&self.f32_matvec, &self.k4_matvec] {
                self.device.destroy_pipeline(p.pipeline, None);
                self.device.destroy_pipeline_layout(p.layout, None);
                self.device
                    .destroy_descriptor_set_layout(p.descriptor_set_layout, None);
            }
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

fn build_pipeline(
    device: &ash::Device,
    spv: &[u8],
    bindings: usize,
    push_size: usize,
) -> Result<Pipeline, String> {
    let binding_defs: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..bindings)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding_defs);
    // SAFETY: `device` is valid.
    let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
        .map_err(|e| format!("create_descriptor_set_layout: {e}"))?;

    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_size as u32)];
    let set_layouts = [descriptor_set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_range);
    // SAFETY: `device` is valid.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .map_err(|e| format!("create_pipeline_layout: {e}"))?;

    let words = spv_to_u32(spv)?;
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
        .layout(layout)];
    // SAFETY: `shader_module` and `layout` are valid.
    let pipelines =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) }
            .map_err(|(_, e)| format!("create_compute_pipelines: {e}"))?;
    // SAFETY: pipeline creation copied the SPIR-V module.
    unsafe { device.destroy_shader_module(shader_module, None) };

    Ok(Pipeline {
        descriptor_set_layout,
        layout,
        pipeline: pipelines[0],
    })
}

/// Bytes of a POD slice (`f32`, `i8`, `u8`).
fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: every caller passes a plain-old-data element type, so the bytes
    // are valid to read and the slice cannot be mutated while this borrow lives.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn byte_len<T>(v: &[T]) -> vk::DeviceSize {
    std::mem::size_of_val(v) as vk::DeviceSize
}

fn push_bytes<T>(params: &T) -> &[u8] {
    // SAFETY: `T` is a `#[repr(C)]` push-constant struct of plain integers.
    unsafe { std::slice::from_raw_parts((params as *const T).cast::<u8>(), size_of::<T>()) }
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
/// The shader's fold, in Rust: one output row at a time over the block-major
/// buffers. The GPU test compares against this, and it is compared against the
/// CPU `k4` matvec, so a desynchronised shader cannot pass both.
fn k4_reference(dst: &mut [f32], w: &BuiltPacked4BlockMajor, xq: &[i8], xscales: &[f32]) {
    let rows = w.rows;
    let blocks = w.blocks_per_row;
    let sbpr = blocks.div_ceil(8);
    for (row, out) in dst[..rows].iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for sb in 0..sbpr {
            let b0 = sb * 8;
            let b_end = (b0 + 8).min(blocks);
            let mut s = 0.0f32;
            for b in b0..b_end {
                let base = (b * rows + row) * 16;
                let even = &xq[b * 32..b * 32 + 16];
                let odd = &xq[b * 32 + 16..b * 32 + 32];
                let mut dot = 0i32;
                for i in 0..16 {
                    let byte = w.data[base + i];
                    let lo = i32::from((byte << 4) as i8 >> 4);
                    let hi = i32::from(byte as i8 >> 4);
                    dot += lo * i32::from(even[i]) + hi * i32::from(odd[i]);
                }
                let u = w.subs[b * rows + row];
                s = (dot as f32 * u).mul_add(xscales[b], s);
            }
            acc = s.mul_add(w.supers[sb * rows + row], acc);
        }
        *out = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_kernels::gemm::layout::quant_layout;
    use mantle_kernels::gemm::quant::{QuantMat, build_packed4_block_major, matvec_packed4};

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

    /// A `k4` payload with real super and sub scales and random nibbles.
    fn k4_fixture(rows: usize, cols: usize) -> Vec<u8> {
        let size = mcf::quant_payload_size(&[rows as u64, cols as u64], mcf::DType::K4)
            .expect("size") as usize;
        let layout = quant_layout(rows, cols, mcf::DType::K4, size).expect("layout");
        let mut raw = vec![0u8; size];
        // Super scales in `[0.5, 1.0)`, sub scales in `[1, 63]`: every block
        // takes the fold below the early-out for a zero scale.
        for sb in 0..layout.scale_count {
            let off = layout.scale_off + sb * 2;
            let bits = 0x3800u16 + ((sb * 37) % 0x400) as u16;
            raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
        for b in 0..layout.sub_scale_count {
            raw[layout.sub_scale_off + b] = 1 + (b * 29 % 63) as u8;
        }
        for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
            *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
        }
        raw
    }

    #[test]
    fn k4_reference_and_shader_match_the_cpu_matvec() {
        let Ok(ctx) = VulkanContext::new() else {
            return;
        };
        let (rows, blocks) = (96usize, 9usize);
        let cols = blocks * 32;
        let raw = k4_fixture(rows, cols);
        let w = QuantMat {
            rows,
            cols,
            dtype: mcf::DType::K4,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
            .collect();

        let mut want = vec![0.0f32; rows];
        matvec_packed4(&mut want, &w, &x).expect("cpu matvec");

        let repacked = build_packed4_block_major(&w).expect("repack");
        let mut xq = vec![0i8; blocks * 32];
        let mut xscales = vec![0.0f32; blocks];
        quantize_activation_blocks(
            &x,
            blocks,
            &mut xscales,
            QuantOutputs {
                q8_pair: Some(&mut xq),
                ..Default::default()
            },
        );
        let mut reference = vec![0.0f32; rows];
        k4_reference(&mut reference, &repacked, &xq, &xscales);

        let matrix = ctx.upload_k4(&repacked).expect("upload");
        let mut got = vec![0.0f32; rows];
        ctx.k4_matvec(&mut got, &matrix, &x).expect("vulkan k4");

        for r in 0..rows {
            // Not a bit comparison: the x86 repacked kernel folds the two scales
            // flat per block while the aarch64 kernel, which this shader
            // mirrors, folds per superblock, so the two CPU paths already
            // differ in the last bit.
            let tol = 1e-5 * want[r].abs().max(1.0);
            assert!(
                (reference[r] - want[r]).abs() <= tol,
                "row {r}: block-major fold {} vs matvec_packed4 {}",
                reference[r],
                want[r]
            );
            assert_eq!(
                got[r].to_bits(),
                reference[r].to_bits(),
                "row {r}: the shader differs from its reference (device {:?})",
                ctx.device_info()
            );
        }
    }
}
