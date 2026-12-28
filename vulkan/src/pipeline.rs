//! Compute pipeline creation and caching.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use ash::vk;

use crate::context::VulkanDevice;
use crate::error::VulkanError;

/// A non-native size that the enabled compute stage can require for this workgroup.
#[derive(Clone, Copy)]
pub(crate) struct RequiredSubgroupSize(u32);

impl RequiredSubgroupSize {
    pub(crate) fn new(dev: &VulkanDevice, size: u32, invocations: u32) -> Option<Self> {
        let caps = dev.caps();
        (size != caps.subgroup_size
            && invocations <= caps.max_workgroup_invocations
            && caps.subgroup_size_control?.supports(size, invocations))
        .then_some(Self(size))
    }

    pub(crate) fn get(self) -> u32 {
        self.0
    }
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

struct FnvHasher(u64);

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut hash = self.0;
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        self.0 = hash;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 ^= u64::from(i);
        self.0 = self.0.wrapping_mul(FNV_PRIME);
    }
}

struct FnvBuildHasher;

impl BuildHasher for FnvBuildHasher {
    type Hasher = FnvHasher;

    #[inline]
    fn build_hasher(&self) -> FnvHasher {
        FnvHasher(FNV_OFFSET_BASIS)
    }
}

/// A compiled Vulkan compute pipeline with its descriptor set layout and push-constant size.
pub struct ComputePipeline {
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pub bindings: usize,
    pub push_size: usize,
    pub uses_push_descriptor: bool,
}

impl ComputePipeline {
    pub fn build(
        dev: &VulkanDevice,
        spv: &[u8],
        bindings: usize,
        push_size: usize,
    ) -> Result<Self, VulkanError> {
        Self::build_with_subgroup(dev, spv, bindings, push_size, None)
    }

    fn build_with_subgroup(
        dev: &VulkanDevice,
        spv: &[u8],
        bindings: usize,
        push_size: usize,
        required_subgroup: Option<RequiredSubgroupSize>,
    ) -> Result<Self, VulkanError> {
        let binding_defs: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();

        let uses_push_descriptor = dev.caps.push_descriptors;
        let dsl_flags = if uses_push_descriptor {
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(dsl_flags)
            .bindings(&binding_defs);
        let descriptor_set_layout =
            unsafe { dev.device.create_descriptor_set_layout(&dsl_info, None) }
                .map_err(|e| VulkanError::Vulkan(format!("create_descriptor_set_layout: {e}")))?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_size as u32)];
        let set_layouts = [descriptor_set_layout];
        let mut pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if push_size > 0 {
            pl_info = pl_info.push_constant_ranges(&push_range);
        }
        let layout = match unsafe { dev.device.create_pipeline_layout(&pl_info, None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe {
                    dev.device
                        .destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return Err(VulkanError::Vulkan(format!("create_pipeline_layout: {e}")));
            }
        };

        let words = spv_to_u32(spv)?;
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let shader_module = match unsafe { dev.device.create_shader_module(&sm_info, None) } {
            Ok(sm) => sm,
            Err(e) => {
                unsafe {
                    dev.device.destroy_pipeline_layout(layout, None);
                    dev.device
                        .destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return Err(VulkanError::Vulkan(format!("create_shader_module: {e}")));
            }
        };

        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        if let Some(size) = required_subgroup {
            subgroup.required_subgroup_size = size.get();
            stage = stage.push_next(&mut subgroup);
        }
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipelines = unsafe {
            dev.device
                .create_compute_pipelines(dev.pipeline_cache, &cp_info, None)
        };
        unsafe { dev.device.destroy_shader_module(shader_module, None) };

        let pipelines = match pipelines {
            Ok(p) => p,
            Err((_, e)) => {
                unsafe {
                    dev.device.destroy_pipeline_layout(layout, None);
                    dev.device
                        .destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return Err(VulkanError::Vulkan(format!(
                    "create_compute_pipelines: {e}"
                )));
            }
        };

        Ok(Self {
            descriptor_set_layout,
            layout,
            pipeline: pipelines[0],
            bindings,
            push_size,
            uses_push_descriptor,
        })
    }

    pub fn destroy(&self, dev: &VulkanDevice) {
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
            dev.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
        }
    }
}

/// Registry of compiled compute pipelines keyed by shader name.
pub struct PipelineRegistry {
    pipelines: HashMap<&'static str, ComputePipeline, FnvBuildHasher>,
}

impl PipelineRegistry {
    pub fn new() -> Self {
        Self {
            pipelines: HashMap::with_hasher(FnvBuildHasher),
        }
    }

    pub fn register(
        &mut self,
        dev: &VulkanDevice,
        name: &'static str,
        spv: &[u8],
        bindings: usize,
        push_size: usize,
    ) -> Result<(), VulkanError> {
        self.register_with_subgroup(dev, name, spv, bindings, push_size, None)
    }

    pub(crate) fn register_with_subgroup(
        &mut self,
        dev: &VulkanDevice,
        name: &'static str,
        spv: &[u8],
        bindings: usize,
        push_size: usize,
        required_subgroup: Option<RequiredSubgroupSize>,
    ) -> Result<(), VulkanError> {
        let pipe =
            ComputePipeline::build_with_subgroup(dev, spv, bindings, push_size, required_subgroup)?;
        if let Some(old) = self.pipelines.insert(name, pipe) {
            old.destroy(dev);
        }
        Ok(())
    }

    #[inline]
    pub fn get(&self, name: &str) -> Result<&ComputePipeline, VulkanError> {
        self.pipelines
            .get(name)
            .ok_or_else(|| VulkanError::Vulkan(format!("missing pipeline {name:?}")))
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        for (_, pipe) in self.pipelines.drain() {
            pipe.destroy(dev);
        }
    }
}

impl Default for PipelineRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn spv_to_u32(bytes: &[u8]) -> Result<Vec<u32>, VulkanError> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(VulkanError::Vulkan(
            "SPIR-V byte length is not a multiple of 4".into(),
        ));
    }
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}
