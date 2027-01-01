//! Error types for the Metal compute backend.

use std::fmt;

use human_repr::HumanCount;
use mantle_engine::loader::LoadError;

/// Errors from Metal initialisation, allocation, loading, and execution.
#[derive(Debug)]
pub enum MetalError {
    /// A Metal API, shader, or pipeline failure.
    Metal(String),
    /// The model could not be loaded by the engine loader.
    Load(LoadError),
    /// The model or tensor uses a feature not supported by the Metal path.
    Unsupported(String),
    /// A tensor shape or layout does not match what the kernel expects.
    Shape { tensor: String, message: String },
    /// Available unified/GPU memory cannot hold the requested model, scratch, and KV cache.
    InsufficientMemory {
        needed: usize,
        free: usize,
        weights: usize,
        kv: usize,
        scratch: usize,
        context: usize,
    },
    /// Token position exceeded the allocated KV cache capacity.
    ContextExceeded { pos: usize, max: usize },
    /// Token id is outside the embedding vocabulary.
    TokenOutOfRange { token: u32, vocab: usize },
    /// A quantized weight payload is malformed or unsupported.
    Quant { tensor: String, message: String },
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metal(msg) => write!(f, "metal: {msg}"),
            Self::Load(err) => write!(f, "{err}"),
            Self::Unsupported(msg) => write!(f, "unsupported on metal: {msg}"),
            Self::Shape { tensor, message } => write!(f, "{tensor}: {message}"),
            Self::InsufficientMemory {
                needed,
                free,
                weights,
                kv,
                scratch: _,
                context,
            } => {
                let bytes = |n: &usize| u64::try_from(*n).unwrap_or(u64::MAX).human_count_bytes();
                write!(
                    f,
                    "needs {} GPU memory (weights {}, KV {} @ {context} ctx), {} free",
                    bytes(needed),
                    bytes(weights),
                    bytes(kv),
                    bytes(free)
                )
            }
            Self::ContextExceeded { pos, max } => {
                write!(f, "context length exceeded: {pos} >= {max}")
            }
            Self::TokenOutOfRange { token, vocab } => {
                write!(f, "token id {token} out of range (vocab {vocab})")
            }
            Self::Quant { tensor, message } => write!(f, "{tensor}: {message}"),
        }
    }
}

impl std::error::Error for MetalError {}

impl From<LoadError> for MetalError {
    fn from(err: LoadError) -> Self {
        Self::Load(err)
    }
}

impl From<MetalError> for String {
    fn from(err: MetalError) -> Self {
        err.to_string()
    }
}
