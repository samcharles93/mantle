//! Metal device initialisation and capability discovery.

use crate::error::MetalError;

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub unified_memory: bool,
    pub recommended_working_set_bytes: u64,
    pub max_buffer_length: u64,
    pub max_threads_per_threadgroup: u64,
    pub simd_width: u32,
}

#[derive(Clone, Debug)]
pub struct DeviceCaps {
    pub simd_width: u32,
    pub min_buffer_offset_alignment: u64,
    pub max_threadgroup_memory_bytes: u64,
    pub has_unified_memory: bool,
    pub has_bfloat16: bool,
    pub has_dynamic_libraries: bool,
}

/// Handle to the active Metal GPU device and its default command queue.
pub struct MetalDevice {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(crate) device: metal::Device,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(crate) queue: metal::CommandQueue,
    info: DeviceInfo,
    caps: DeviceCaps,
}

impl MetalDevice {
    /// Initialise the system default Metal GPU device and create a command queue.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let device = metal::Device::system_default()
                .ok_or_else(|| MetalError::Metal("no Metal GPU device available".into()))?;
            let queue = device.new_command_queue();
            let unified_memory = device.has_unified_memory();
            let max_tg = device.max_threads_per_threadgroup();
            let max_threads = max_tg.width.max(max_tg.height).max(max_tg.depth);
            let recommended = device.recommended_max_working_set_size();
            let max_buf = device.max_buffer_length();
            let tg_mem = device.max_threadgroup_memory_length();

            // Apple Silicon GPUs always execute SIMD groups of 32 lanes.
            let simd_width = 32u32;
            let info = DeviceInfo {
                name: device.name().to_string(),
                unified_memory,
                recommended_working_set_bytes: recommended,
                max_buffer_length: max_buf,
                max_threads_per_threadgroup: max_threads,
                simd_width,
            };
            let caps = DeviceCaps {
                simd_width,
                min_buffer_offset_alignment: 256,
                max_threadgroup_memory_bytes: tg_mem,
                has_unified_memory: unified_memory,
                has_bfloat16: device.supports_family(metal::MTLGPUFamily::Apple6),
                has_dynamic_libraries: device.supports_dynamic_libraries(),
            };
            Ok(Self {
                device,
                queue,
                info,
                caps,
            })
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn raw(&self) -> &metal::Device {
        &self.device
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn queue(&self) -> &metal::CommandQueue {
        &self.queue
    }

    /// Bytes currently allocated by this Metal device.
    pub fn current_allocated_bytes(&self) -> u64 {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            self.device.current_allocated_size()
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            0
        }
    }

    /// Estimated free working-set memory available for weights and KV cache.
    pub fn free_memory_bytes(&self) -> usize {
        let total = self.info.recommended_working_set_bytes;
        let used = self.current_allocated_bytes();
        total.saturating_sub(used) as usize
    }
}
