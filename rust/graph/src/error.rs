//! Typed errors for graph construction and configuration parsing.
//!
//! The Go reference returns `fmt.Errorf` strings. Rust callers get a small
//! closed enum so malformed input is handled without panicking.

use std::fmt;

/// Every fallible operation in this crate returns this error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A graph had no nodes.
    EmptyGraph,
    /// A node failed structural validation.
    InvalidNode {
        index: usize,
        name: String,
        reason: String,
    },
    /// A node input referenced a tensor no earlier node produced.
    UnproducedInput {
        index: usize,
        name: String,
        input: i64,
    },
    /// The node parameters do not match the node branch.
    ParamsBranchMismatch {
        name: String,
        branch: String,
        expected: &'static str,
    },
    /// The graph layer has no builder for the detected architecture.
    UnsupportedArchitecture(String),
    /// A model configuration is missing a value the loader would infer from
    /// tensor shapes. The graph fixture path never reads tensor data.
    MissingConfigField(&'static str),
    /// A configuration value is out of range for graph construction.
    InvalidConfig(String),
    /// Architecture detection failed.
    Detect(DetectError),
    /// JSON in an MCF config section could not be decoded.
    ConfigJson(String),
    /// The MCF container could not be opened or read.
    Mcf(String),
}

/// Reasons architecture detection rejects a config.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DetectError {
    /// DSpark draft models need a speculative runtime.
    Dspark,
    /// Mixture-of-experts models are unsupported except afmoe/gemma4.
    MoeUnsupported,
    /// No architecture rule matched the model type.
    Unsupported {
        model_type: String,
        architectures: Vec<String>,
    },
    /// The config was absent.
    Nil,
}

impl DetectError {
    /// Stable identifier used by the fixture report.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Dspark => "dspark",
            Self::MoeUnsupported => "moe_unsupported",
            Self::Unsupported { .. } => "unsupported",
            Self::Nil => "nil",
        }
    }
}

impl fmt::Display for DetectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dspark => f.write_str("DSpark draft models require a speculative runtime"),
            Self::MoeUnsupported => f.write_str("moe models are not supported by this runtime"),
            Self::Unsupported {
                model_type,
                architectures,
            } => write!(
                f,
                "unsupported model_type {model_type:?} (architectures={architectures:?})"
            ),
            Self::Nil => f.write_str("nil config"),
        }
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => f.write_str("graph is empty"),
            Self::InvalidNode {
                index,
                name,
                reason,
            } => write!(f, "node {index} {name:?}: {reason}"),
            Self::UnproducedInput { index, name, input } => write!(
                f,
                "node {index} {name:?}: input tensor {input} not produced by any prior node"
            ),
            Self::ParamsBranchMismatch {
                name,
                branch,
                expected,
            } => write!(f, "node {name:?}: Branch{branch} requires {expected}"),
            Self::UnsupportedArchitecture(arch) => {
                write!(f, "no graph builder for architecture {arch:?}")
            }
            Self::MissingConfigField(field) => {
                write!(f, "config is missing {field}")
            }
            Self::InvalidConfig(message) => write!(f, "invalid config: {message}"),
            Self::Detect(err) => write!(f, "{err}"),
            Self::ConfigJson(message) => write!(f, "config json: {message}"),
            Self::Mcf(message) => write!(f, "mcf: {message}"),
        }
    }
}

impl std::error::Error for GraphError {}

impl From<DetectError> for GraphError {
    fn from(value: DetectError) -> Self {
        Self::Detect(value)
    }
}
