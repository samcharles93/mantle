//! Compiled Metal library loader and compute pipeline state cache.

use std::collections::HashMap;

use crate::context::MetalDevice;
use crate::error::MetalError;

#[cfg(any(target_os = "macos", target_os = "ios"))]
const MANTLE_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mantle.metallib"));

/// Lazily creates and caches `MTLComputePipelineState` objects from the
/// bundled `mantle.metallib`.
pub struct PipelineRegistry {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    library: metal::Library,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pipelines: HashMap<String, metal::ComputePipelineState>,
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    pipelines: HashMap<String, ()>,
}

impl PipelineRegistry {
    pub fn new(dev: &MetalDevice) -> Result<Self, MetalError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let library = dev
                .raw()
                .new_library_with_data(MANTLE_METALLIB)
                .map_err(|e| MetalError::Metal(format!("load mantle.metallib: {e}")))?;
            Ok(Self {
                library,
                pipelines: HashMap::new(),
            })
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = dev;
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    /// Pre-warm a list of kernel entry points.
    pub fn preload(&mut self, dev: &MetalDevice, names: &[&str]) -> Result<(), MetalError> {
        for &name in names {
            let _ = self.get(dev, name)?;
        }
        Ok(())
    }

    /// Look up or compile a compute pipeline by MSL kernel function name.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn get(
        &mut self,
        dev: &MetalDevice,
        name: &str,
    ) -> Result<&metal::ComputePipelineState, MetalError> {
        if !self.pipelines.contains_key(name) {
            let func = self
                .library
                .get_function(name, None)
                .map_err(|e| MetalError::Metal(format!("missing Metal kernel `{name}`: {e}")))?;
            let state = dev
                .raw()
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| MetalError::Metal(format!("build compute pipeline `{name}`: {e}")))?;
            self.pipelines.insert(name.to_string(), state);
        }
        Ok(self.pipelines.get(name).expect("pipeline just inserted"))
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    pub fn get(&mut self, _dev: &MetalDevice, _name: &str) -> Result<&(), MetalError> {
        Err(MetalError::Metal(
            "Metal backend is only available on macOS and iOS".into(),
        ))
    }

    pub fn cached_count(&self) -> usize {
        self.pipelines.len()
    }
}
