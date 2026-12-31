//! Options and residency report types for `VulkanModel`.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanKvType {
    F16,
    Q8,
}

impl fmt::Display for VulkanKvType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F16 => f.write_str("f16"),
            Self::Q8 => f.write_str("q8"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct VulkanDeviceOptions {
    pub max_context: usize,
    /// KV cache dtype. The CLI and app default to Q8 and pass it explicitly
    /// (app/src/main.rs `load_vulkan`); the library `Default` stays F16 so the
    /// oracle parity tests in vulkan/tests/ keep their F16 baselines.
    pub kv_type: VulkanKvType,
    pub disable_swa: bool,
    pub fit_context: Option<usize>,
    pub vram_budget: Option<usize>,
    pub profile: bool,
}

impl Default for VulkanDeviceOptions {
    fn default() -> Self {
        Self {
            max_context: 4096,
            kv_type: VulkanKvType::F16,
            disable_swa: false,
            fit_context: None,
            vram_budget: None,
            profile: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VulkanResidencyReport {
    pub device_name: String,
    pub context: usize,
    pub requested_context: Option<usize>,
    pub weights_bytes: usize,
    pub kv_bytes: usize,
    pub scratch_bytes: usize,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
    pub kv_type: VulkanKvType,
}
