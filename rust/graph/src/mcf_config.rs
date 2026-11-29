//! MCF entry point for config-driven graph construction.
//!
//! Reads only section `0x0100` (HF config JSON) through the `mcf` crate; no
//! tensor data is touched.

use std::path::Path;

use mcf::{File, SectionType};

use crate::detect::ArchSpec;
use crate::error::GraphError;
use crate::instance::{Instance, load_instance};

/// Reads the HF config JSON section from an MCF container.
pub fn read_hf_config_json(path: impl AsRef<Path>) -> Result<Vec<u8>, GraphError> {
    let file = File::open(path).map_err(|err| GraphError::Mcf(err.to_string()))?;
    let section = file
        .section(SectionType::HF_CONFIG_JSON)
        .ok_or_else(|| GraphError::Mcf("missing HFConfigJSON section".to_owned()))?;
    file.read_section(section)
        .map_err(|err| GraphError::Mcf(err.to_string()))
}

/// Opens an MCF container, detects the architecture and derives the
/// graph-relevant instance.
pub fn load_instance_from_mcf(path: impl AsRef<Path>) -> Result<(ArchSpec, Instance), GraphError> {
    let config_json = read_hf_config_json(path)?;
    load_instance(&config_json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_typed_error() {
        let err = read_hf_config_json("/nonexistent/definitely-not-a-model.mcf")
            .expect_err("missing file");
        assert!(matches!(err, GraphError::Mcf(_)));
    }
}
