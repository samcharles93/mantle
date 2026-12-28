//! Configuration, error types and error constructors for the forward pass.

use crate::runtime::{Instance, LoopKvMode};

/// Logit and residual multipliers passed from the runtime config rather than
/// derived from the container.
///
/// The dense llama/qwen3 fixtures set none of them, so [`Default`] is neutral:
/// no scaling, no softcaps. A caller loading a family that does set them passes
/// the values explicitly rather than having them guessed here.
#[derive(Clone, Copy, Debug)]
pub struct ForwardConfig {
    /// `lm_head_multiplier`; 0 and 1 both mean "unscaled".
    pub lm_head_multiplier: f32,
    /// `final_logit_softcapping`; 0 disables it.
    pub final_logit_softcap: f32,
    /// `attn_logit_softcapping`; 0 disables it.
    pub attn_logit_softcap: f32,
    /// `embedding_multiplier`; 0 and 1 both mean "unscaled".
    pub embedding_multiplier: f32,
    /// `residual_multiplier`; 0 is normalised to 1.
    pub residual_scale: f32,
    /// Optional epsilon for post-attention and post-FFN norms; 0 falls back to `rms_epsilon`.
    pub post_norm_eps: f32,
    /// Whether the batched prefill path may run. `MANTLE_CPU_BATCHED_PREFILL=0`
    /// forces the same fallback; this field also lets tests exercise the
    /// per-token path without touching the process environment.
    pub prefill_enabled: bool,
    /// Chunk size for batched prefill. 0 reads `MANTLE_CPU_MAX_BATCH` and then
    /// falls back to 64; any positive value is clamped to `[1, 4096]`.
    pub prefill_max_batch: usize,
    /// Whether tiled prefill attention splits across KV heads when row tiles
    /// alone do not saturate the worker pool. `MANTLE_PREFILL_KV_SPLIT=0`
    /// disables it globally; this field also lets tests and benchmarks toggle
    /// it without mutating the process environment.
    pub prefill_kv_split: bool,
    /// Lookahead page-cache prefetching for mmap'd [`NgramEmbedding`] tables.
    ///
    /// Enabled by default; `MANTLE_ENGRAM_PREFETCH=0` disables it. On Unix,
    /// [`Model`] advises `MADV_RANDOM` on the table shards to disable
    /// sequential readahead and issues page-coalesced `madvise(MADV_WILLNEED)`
    /// for the upcoming token or batch across all engram layers before layer 0
    /// runs. Windows batches the same ranges through `PrefetchVirtualMemory`.
    pub engram_prefetch: bool,
    /// Optional recurrent-stage pass count for latent-looped decoders (`None`
    /// uses the model config's default).
    pub loop_passes: Option<usize>,
    /// Optional KV-cache mode override for latent-looped decoders (`None` uses
    /// the mode declared in the model config).
    pub loop_kv_mode: Option<LoopKvMode>,
}

impl ForwardConfig {
    /// The multipliers and softcaps the loaded config declares. The dense
    /// fixtures set none, so this is [`Default`] for them; Gemma and Granite
    /// set one or more.
    pub fn from_instance(instance: &Instance) -> Self {
        let cfg = &instance.config;
        Self {
            lm_head_multiplier: cfg.lm_head_multiplier,
            final_logit_softcap: cfg.final_logit_softcap,
            attn_logit_softcap: cfg.attn_logit_softcap,
            embedding_multiplier: cfg.embedding_multiplier,
            residual_scale: cfg.residual_scale,
            post_norm_eps: cfg.post_norm_eps as f32,
            ..Self::default()
        }
    }
}

impl Default for ForwardConfig {
    fn default() -> Self {
        Self {
            lm_head_multiplier: 0.0,
            final_logit_softcap: 0.0,
            attn_logit_softcap: 0.0,
            embedding_multiplier: 0.0,
            residual_scale: 0.0,
            post_norm_eps: 0.0,
            prefill_enabled: true,
            prefill_max_batch: 0,
            prefill_kv_split: true,
            engram_prefetch: true,
            loop_passes: None,
            loop_kv_mode: None,
        }
    }
}

/// Errors from the forward pass.
///
/// Every shape or dtype problem names the tensor it came from. [`Model::new`]
/// validates all shapes once, so a per-token error is a caller mistake (token
/// id, context length) or an unsupported weight variant.
#[derive(Debug)]
pub enum ForwardError {
    ContextExceeded { pos: usize, max: usize },
    TokenOutOfRange { token: i32, vocab: usize },
    Shape { tensor: String, message: String },
    Unsupported { tensor: String, message: String },
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ContextExceeded { pos, max } => {
                write!(f, "context length exceeded: {pos} >= {max}")
            }
            Self::TokenOutOfRange { token, vocab } => {
                write!(f, "token id out of range: {token} (vocab {vocab})")
            }
            Self::Shape { tensor, message } => write!(f, "{tensor}: {message}"),
            Self::Unsupported { tensor, message } => write!(f, "{tensor}: unsupported: {message}"),
        }
    }
}

impl std::error::Error for ForwardError {}

/// Why the shared decoder refuses a multi-stream (hyper-connection) layer:
/// those run in their architecture's own forward driver.
pub(crate) const STREAMS_REFUSED: &str =
    "the shared decoder runs single-stream layers only; this one has residual streams";

pub(crate) fn shape_error(tensor: &str, message: impl Into<String>) -> ForwardError {
    ForwardError::Shape {
        tensor: tensor.to_string(),
        message: message.into(),
    }
}

pub(super) fn unsupported(tensor: &str, message: impl Into<String>) -> ForwardError {
    ForwardError::Unsupported {
        tensor: tensor.to_string(),
        message: message.into(),
    }
}
