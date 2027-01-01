//! Options and residency report types for `MetalModel`.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalKvType {
    F16,
    Q8,
}

impl fmt::Display for MetalKvType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F16 => f.write_str("f16"),
            Self::Q8 => f.write_str("q8"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MetalDeviceOptions {
    pub max_context: usize,
    /// KV cache dtype. The CLI and app default to Q8 and pass it explicitly;
    /// the library `Default` stays F16 so parity tests keep F16 baselines.
    pub kv_type: MetalKvType,
    pub disable_swa: bool,
    pub fit_context: Option<usize>,
    pub memory_budget: Option<usize>,
    pub profile: bool,
}

impl Default for MetalDeviceOptions {
    fn default() -> Self {
        Self {
            max_context: 4096,
            kv_type: MetalKvType::F16,
            disable_swa: false,
            fit_context: None,
            memory_budget: None,
            profile: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MetalResidencyReport {
    pub device_name: String,
    pub context: usize,
    pub requested_context: Option<usize>,
    pub weights_bytes: usize,
    pub kv_bytes: usize,
    pub scratch_bytes: usize,
    pub total_memory_bytes: usize,
    pub free_memory_bytes: usize,
    pub kv_type: MetalKvType,
}
