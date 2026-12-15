//! Typed errors for config parsing, architecture detection and RoPE setup.

use std::fmt;

/// Failure modes of the model config layer.
///
/// The variants keep distinct failure modes so callers can classify a failure
/// (the fixture generator and the graph layer both do this) without matching on
/// message text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// Invalid JSON or a shape mismatch.
    Json(String),
    /// `intermediate_size` was neither a JSON integer nor an integer array.
    FlexInt(String),
    /// `sliding_window_pattern` was neither an integer nor a boolean array.
    SlidingWindowPattern,
    /// The config has MoE fields but the architecture is not afmoe or gemma4.
    MoeUnsupported,
    /// A DSpark draft checkpoint was passed to the target-model detector.
    Dspark,
    /// No architecture matched the model type or architecture names.
    UnsupportedArchitecture {
        model_type: String,
        architectures: Vec<String>,
    },
    /// A RoPE call received a non-positive head dimension.
    InvalidHeadDim(i64),
    /// A RoPE call received an odd head dimension.
    OddHeadDim(i64),
    /// Zero-tail partial RoPE only supports the default rope type.
    ZeroTailRopeType(String),
    /// A declared `rope_type` this runtime does not implement. Loading it
    /// unscaled would run long contexts on the wrong frequencies.
    UnsupportedRopeType(String),
    /// A declared RoPE field this runtime does not implement, with its value.
    UnsupportedRopeField { field: &'static str, value: String },
    /// A layer type outside the architecture's declared spellings.
    UnsupportedLayerType { layer: usize, value: String },
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(message) => f.write_str(message),
            Self::FlexInt(raw) => {
                write!(f, "intermediate_size must be int or int array, got {raw}")
            }
            Self::SlidingWindowPattern => {
                f.write_str("sliding_window_pattern must be int or bool array")
            }
            Self::MoeUnsupported => f.write_str("moe models are not supported by this runtime"),
            Self::Dspark => f.write_str("DSpark draft models require a speculative runtime"),
            Self::UnsupportedArchitecture {
                model_type,
                architectures,
            } => write!(
                f,
                "unsupported model_type {model_type:?} (architectures={})",
                format_string_slice(architectures)
            ),
            Self::InvalidHeadDim(head_dim) => write!(f, "invalid head_dim {head_dim}"),
            Self::OddHeadDim(head_dim) => {
                write!(f, "head_dim must be even, got {head_dim}")
            }
            Self::ZeroTailRopeType(name) => {
                write!(f, "zero-tail rope does not support rope_type {name:?}")
            }
            Self::UnsupportedRopeType(name) => {
                write!(f, "rope_type {name:?} is not implemented")
            }
            Self::UnsupportedRopeField { field, value } => {
                write!(f, "rope field {field}={value} is not implemented")
            }
            Self::UnsupportedLayerType { layer, value } => {
                write!(
                    f,
                    "layer_types[{layer}]={value:?} is not a supported layer type"
                )
            }
        }
    }
}

impl std::error::Error for ModelError {}

/// Formats a slice of strings as `[a b c]`.
fn format_string_slice(items: &[String]) -> String {
    let mut out = String::from("[");
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(item);
    }
    out.push(']');
    out
}

impl From<serde_json::Error> for ModelError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error.to_string())
    }
}
