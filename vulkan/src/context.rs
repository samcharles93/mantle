//! Vulkan instance, physical device selection, capability probing, and logical device.

use std::ffi::CStr;
use std::sync::Mutex;

use ash::vk;

use crate::error::VulkanError;

// Serialise Vulkan instance/device creation and teardown so parallel unit
// tests do not contend inside the driver's loader/ICD global state.
static DRIVER_INIT_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub api_version: (u32, u32, u32),
    pub unified_memory: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopMatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// Limits for requiring a specific subgroup size in a compute shader stage.
#[derive(Clone, Copy, Debug)]
pub struct ComputeSubgroupSizes {
    pub min: u32,
    pub max: u32,
    pub max_workgroup_subgroups: u32,
}

impl ComputeSubgroupSizes {
    pub fn supports(self, size: u32, invocations: u32) -> bool {
        size.is_power_of_two()
            && invocations > 0
            && (self.min..=self.max).contains(&size)
            && invocations.div_ceil(size) <= self.max_workgroup_subgroups
    }
}

#[derive(Clone, Debug)]
pub struct DeviceCaps {
    pub api_version: (u32, u32, u32),
    pub subgroup_size: u32,
    pub subgroup_arithmetic: bool,
    pub subgroup_size_control: Option<ComputeSubgroupSizes>,
    pub integer_dot_product: bool,
    pub storage_16bit: bool,
    pub storage_8bit: bool,
    pub float16: bool,
    pub int8: bool,
    pub float64: bool,
    pub vulkan_memory_model: bool,
    pub push_descriptors: bool,
    pub memory_budget: bool,
    pub coop_matrix_bf16: Option<CoopMatrixShape>,
    pub coop_matrix_f16: Option<CoopMatrixShape>,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_workgroup_count: [u32; 3],
    pub max_storage_buffer_range: u32,
    pub max_workgroup_invocations: u32,
    pub timestamp_period_ns: f32,
    pub timestamp_valid_bits: u32,
    pub unified_memory: bool,
    pub is_integrated: bool,
    pub device_local_heap_bytes: u64,
}

pub struct VulkanDevice {
    _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) queue: vk::Queue,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) pipeline_cache: vk::PipelineCache,
    pub(crate) push_descriptor: Option<ash::khr::push_descriptor::Device>,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) caps: DeviceCaps,
    pub(crate) info: DeviceInfo,
}

impl VulkanDevice {
    /// Initialise Vulkan, pick the best compute-capable GPU, probe and enable
    /// optional extensions/features, and create a logical device and pipeline cache.
    pub fn new() -> Result<Self, VulkanError> {
        let _guard = DRIVER_INIT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: loads the system Vulkan loader (`libvulkan.so` / `libvulkan.so.1`).
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| VulkanError::Vulkan(format!("vulkan load: {e}")))?;

        let instance_ver = unsafe { entry.try_enumerate_instance_version() }
            .unwrap_or(Some(vk::API_VERSION_1_1))
            .unwrap_or(vk::API_VERSION_1_1);
        let target_api = if instance_ver >= vk::API_VERSION_1_3 {
            vk::API_VERSION_1_3
        } else if instance_ver >= vk::API_VERSION_1_2 {
            vk::API_VERSION_1_2
        } else {
            vk::API_VERSION_1_1
        };

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"mantle")
            .application_version(vk::make_api_version(0, 1, 4, 0))
            .engine_name(c"mantle")
            .engine_version(vk::make_api_version(0, 1, 4, 0))
            .api_version(target_api);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: `create_info` points to valid stack structs for the call.
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| VulkanError::Vulkan(format!("create_instance: {e}")))?;

        Self::init_with_instance(entry, instance, target_api)
    }

    fn init_with_instance(
        entry: ash::Entry,
        instance: ash::Instance,
        instance_api: u32,
    ) -> Result<Self, VulkanError> {
        // SAFETY: `instance` is valid.
        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| VulkanError::Vulkan(format!("enumerate_physical_devices: {e}")))?;
        if physical_devices.is_empty() {
            // SAFETY: `instance` has no child objects yet.
            unsafe { instance.destroy_instance(None) };
            return Err(VulkanError::Vulkan(
                "no Vulkan physical devices found".into(),
            ));
        }

        let (physical_device, queue_family, props, qfam_props) =
            pick_device(&instance, &physical_devices).ok_or_else(|| {
                // SAFETY: `instance` has no child objects yet.
                unsafe { instance.destroy_instance(None) };
                VulkanError::Vulkan("no Vulkan device with a compute queue".into())
            })?;

        let device_api = props.api_version.min(instance_api);

        let available_exts =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
                .unwrap_or_default();
        let has_ext = |name: &CStr| {
            available_exts.iter().any(|e| {
                e.extension_name_as_c_str()
                    .is_ok_and(|ext_name| ext_name == name)
            })
        };

        let has_push_desc = has_ext(ash::khr::push_descriptor::NAME);
        let has_mem_budget = has_ext(ash::ext::memory_budget::NAME);
        let has_int_dot = has_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME);
        let has_16bit_storage = has_ext(vk::KHR_16BIT_STORAGE_NAME);
        let has_8bit_storage = has_ext(vk::KHR_8BIT_STORAGE_NAME);
        let has_f16_i8 = has_ext(vk::KHR_SHADER_FLOAT16_INT8_NAME);
        let has_coop_mat = has_ext(ash::khr::cooperative_matrix::NAME);
        let has_size_control =
            device_api >= vk::API_VERSION_1_3 || has_ext(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME);

        // Query subgroup properties and features via PhysicalDeviceProperties2 / Features2.
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut size_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        if has_size_control {
            props2 = props2.push_next(&mut size_props);
        }
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

        let mut f_int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        let mut f_16bit = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut f_8bit = vk::PhysicalDevice8BitStorageFeatures::default();
        let mut f_f16_i8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut f_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut f_mem_model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut f_size = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();

        let mut features2 = vk::PhysicalDeviceFeatures2::default();
        if has_size_control {
            features2 = features2.push_next(&mut f_size);
        }
        if has_int_dot {
            features2 = features2.push_next(&mut f_int_dot);
        }
        if has_16bit_storage {
            features2 = features2.push_next(&mut f_16bit);
        }
        if has_8bit_storage {
            features2 = features2.push_next(&mut f_8bit);
        }
        if has_f16_i8 {
            features2 = features2.push_next(&mut f_f16_i8);
        }
        if has_coop_mat {
            features2 = features2.push_next(&mut f_coop);
        }
        if device_api >= vk::API_VERSION_1_2 {
            features2 = features2.push_next(&mut f_mem_model);
        }
        unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
        let base_features = features2.features;

        let integer_dot_product = has_int_dot && f_int_dot.shader_integer_dot_product == vk::TRUE;
        let storage_16bit = has_16bit_storage && f_16bit.storage_buffer16_bit_access == vk::TRUE;
        let storage_8bit = has_8bit_storage && f_8bit.storage_buffer8_bit_access == vk::TRUE;
        let float16 = has_f16_i8 && f_f16_i8.shader_float16 == vk::TRUE;
        let int8 = has_f16_i8 && f_f16_i8.shader_int8 == vk::TRUE;
        let float64 = base_features.shader_float64 == vk::TRUE;
        let vulkan_memory_model = device_api >= vk::API_VERSION_1_2
            && f_mem_model.vulkan_memory_model == vk::TRUE
            && f_mem_model.vulkan_memory_model_device_scope == vk::TRUE;
        let coop_matrix_supported = has_coop_mat
            && f_coop.cooperative_matrix == vk::TRUE
            && vulkan_memory_model
            && float16
            && storage_16bit;
        let subgroup_size_control = (has_size_control
            && f_size.subgroup_size_control == vk::TRUE
            && size_props
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE))
        .then_some(ComputeSubgroupSizes {
            min: size_props.min_subgroup_size,
            max: size_props.max_subgroup_size,
            max_workgroup_subgroups: size_props.max_compute_workgroup_subgroups,
        });

        let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if subgroup_size_control.is_some() && device_api < vk::API_VERSION_1_3 {
            enabled_exts.push(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME.as_ptr());
        }
        if has_push_desc {
            enabled_exts.push(ash::khr::push_descriptor::NAME.as_ptr());
        }
        if has_mem_budget {
            enabled_exts.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if has_int_dot && integer_dot_product {
            enabled_exts.push(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME.as_ptr());
        }
        if has_16bit_storage && storage_16bit {
            enabled_exts.push(vk::KHR_16BIT_STORAGE_NAME.as_ptr());
        }
        if has_8bit_storage && storage_8bit {
            enabled_exts.push(vk::KHR_8BIT_STORAGE_NAME.as_ptr());
        }
        if has_f16_i8 && (float16 || int8) {
            enabled_exts.push(vk::KHR_SHADER_FLOAT16_INT8_NAME.as_ptr());
        }
        if coop_matrix_supported {
            enabled_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }

        // Enable only the probed features we use.
        let mut en_features = vk::PhysicalDeviceFeatures::default();
        if float64 {
            en_features.shader_float64 = vk::TRUE;
        }
        if base_features.shader_int64 == vk::TRUE {
            en_features.shader_int64 = vk::TRUE;
        }

        let mut en_int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(integer_dot_product);
        let mut en_16bit = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(storage_16bit);
        let mut en_8bit = vk::PhysicalDevice8BitStorageFeatures::default()
            .storage_buffer8_bit_access(storage_8bit);
        let mut en_f16_i8 = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(float16)
            .shader_int8(int8);
        let mut en_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
            .cooperative_matrix(coop_matrix_supported);
        let mut en_mem_model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model(vulkan_memory_model)
            .vulkan_memory_model_device_scope(vulkan_memory_model);

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&enabled_exts)
            .enabled_features(&en_features);

        let mut en_size =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
        if subgroup_size_control.is_some() {
            device_info = device_info.push_next(&mut en_size);
        }
        if integer_dot_product {
            device_info = device_info.push_next(&mut en_int_dot);
        }
        if storage_16bit {
            device_info = device_info.push_next(&mut en_16bit);
        }
        if storage_8bit {
            device_info = device_info.push_next(&mut en_8bit);
        }
        if float16 || int8 {
            device_info = device_info.push_next(&mut en_f16_i8);
        }
        if coop_matrix_supported {
            device_info = device_info.push_next(&mut en_coop);
        }
        if vulkan_memory_model {
            device_info = device_info.push_next(&mut en_mem_model);
        }

        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| VulkanError::Vulkan(format!("create_device: {e}")))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| VulkanError::Vulkan(format!("create_command_pool: {e}")))?;

        let cache_info = vk::PipelineCacheCreateInfo::default();
        let pipeline_cache = unsafe { device.create_pipeline_cache(&cache_info, None) }
            .map_err(|e| VulkanError::Vulkan(format!("create_pipeline_cache: {e}")))?;

        let push_descriptor =
            has_push_desc.then(|| ash::khr::push_descriptor::Device::new(&instance, &device));

        let (coop_matrix_bf16, coop_matrix_f16) = if coop_matrix_supported {
            probe_coop_matrix(&entry, &instance, physical_device)
        } else {
            (None, None)
        };

        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let device_local_heap_bytes = max_device_local_heap_bytes(&memory_properties);
        let is_integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let unified_memory = is_integrated
            && has_large_host_visible_device_local(&memory_properties, device_local_heap_bytes);

        let name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".to_string());
        let api_version = (
            vk::api_version_major(device_api),
            vk::api_version_minor(device_api),
            vk::api_version_patch(device_api),
        );

        let subgroup_arithmetic = subgroup_props
            .supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
            && subgroup_props
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC);

        let caps = DeviceCaps {
            api_version,
            subgroup_size: subgroup_props.subgroup_size,
            subgroup_arithmetic,
            subgroup_size_control,
            integer_dot_product,
            storage_16bit,
            storage_8bit,
            float16,
            int8,
            float64,
            vulkan_memory_model,
            push_descriptors: has_push_desc,
            memory_budget: has_mem_budget,
            coop_matrix_bf16,
            coop_matrix_f16,
            min_storage_buffer_offset_alignment: props
                .limits
                .min_storage_buffer_offset_alignment
                .max(16),
            max_workgroup_count: props.limits.max_compute_work_group_count,
            max_storage_buffer_range: props.limits.max_storage_buffer_range,
            max_workgroup_invocations: props.limits.max_compute_work_group_invocations,
            timestamp_period_ns: props.limits.timestamp_period,
            timestamp_valid_bits: qfam_props.timestamp_valid_bits,
            unified_memory,
            is_integrated,
            device_local_heap_bytes,
        };
        let info = DeviceInfo {
            name,
            api_version,
            unified_memory,
        };

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            command_pool,
            pipeline_cache,
            push_descriptor,
            memory_properties,
            caps,
            info,
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        let _guard = DRIVER_INIT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: all objects belong to `self.device`/`self.instance` and are
        // destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn pick_device(
    instance: &ash::Instance,
    devices: &[vk::PhysicalDevice],
) -> Option<(
    vk::PhysicalDevice,
    u32,
    vk::PhysicalDeviceProperties,
    vk::QueueFamilyProperties,
)> {
    let mut best: Option<(
        i32,
        vk::PhysicalDevice,
        u32,
        vk::PhysicalDeviceProperties,
        vk::QueueFamilyProperties,
    )> = None;
    for &dev in devices {
        let props = unsafe { instance.get_physical_device_properties(dev) };
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(dev) };
        let Some((qidx, qfam)) = qfams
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
        if best.as_ref().is_none_or(|(s, _, _, _, _)| score > *s) {
            best = Some((score, dev, qidx as u32, props, *qfam));
        }
    }
    best.map(|(_, dev, qidx, props, qfam)| (dev, qidx, props, qfam))
}

fn max_device_local_heap_bytes(props: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    (0..props.memory_heap_count as usize)
        .filter(|&i| {
            props.memory_heaps[i]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
        .map(|i| props.memory_heaps[i].size)
        .max()
        .unwrap_or(0)
}

fn has_large_host_visible_device_local(
    props: &vk::PhysicalDeviceMemoryProperties,
    max_device_local_heap: u64,
) -> bool {
    if max_device_local_heap == 0 {
        return false;
    }
    let threshold = max_device_local_heap / 2;
    (0..props.memory_type_count as usize).any(|i| {
        let ty = props.memory_types[i];
        let flags = ty.property_flags;
        let heap_size = props.memory_heaps[ty.heap_index as usize].size;
        flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && heap_size >= threshold
    })
}

fn probe_coop_matrix(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> (Option<CoopMatrixShape>, Option<CoopMatrixShape>) {
    let coop = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let Ok(props) =
        (unsafe { coop.get_physical_device_cooperative_matrix_properties(physical_device) })
    else {
        return (None, None);
    };
    let mut best_bf16: Option<CoopMatrixShape> = None;
    let mut best_f16: Option<CoopMatrixShape> = None;
    const COMPONENT_TYPE_BFLOAT16_KHR: vk::ComponentTypeKHR =
        vk::ComponentTypeKHR::from_raw(1000141000);
    for p in props {
        if p.scope != vk::ScopeKHR::SUBGROUP
            || p.c_type != vk::ComponentTypeKHR::FLOAT32
            || p.result_type != vk::ComponentTypeKHR::FLOAT32
            || p.a_type != p.b_type
        {
            continue;
        }
        let shape = CoopMatrixShape {
            m: p.m_size,
            n: p.n_size,
            k: p.k_size,
        };
        if p.a_type == COMPONENT_TYPE_BFLOAT16_KHR && best_bf16.is_none() {
            best_bf16 = Some(shape);
        } else if p.a_type == vk::ComponentTypeKHR::FLOAT16 && best_f16.is_none() {
            best_f16 = Some(shape);
        }
    }
    (best_bf16, best_f16)
}

#[cfg(test)]
mod tests {
    use super::ComputeSubgroupSizes;

    #[test]
    fn required_compute_subgroup_checks_range_and_workgroup_capacity() {
        let sizes = ComputeSubgroupSizes {
            min: 32,
            max: 64,
            max_workgroup_subgroups: 4,
        };
        for size in [0, 16, 48, 128] {
            assert!(!sizes.supports(size, 64));
        }
        assert!(sizes.supports(32, 128));
        assert!(!sizes.supports(32, 129));
        assert!(sizes.supports(64, 129));
    }
}
