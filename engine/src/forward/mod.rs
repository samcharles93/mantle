//! Per-token forward pass for the dense, LFM2/LFM3 hybrid and routed decoders.
//!
//! # Order of operations
//!
//! Per layer, with deterministic evaluation order and rounding:
//!
//! 1. RMSNorm of the residual stream. A recurrent (\`conv\`) layer then runs the
//!    short-conv block instead of steps 2-7; every layer continues at step 8.
//! 2. Q, K and V projections (a fused Q+gate tensor projects through all rows,
//!    then splits per head), then any biases.
//! 3. Per-head RMSNorm of Q and K (qwen3-style) and the optional V norm.
//! 4. RoPE for Q and K with the layer's inverse frequencies and scale.
//! 5. KV store through \`engine::kv\` at \`pos % cache_len\`.
//! 6. Decode attention over \`[start, pos]\` with \`run_attn_heads\`.
//! 7. Optional attention output gate, then the Wo projection.
//! 8. Residual add, optional post-attention norm.
//! 9. FFN norm, gate/up, SiLU (or GELU) times up, down, optional post-FFN
//!    norm, residual add.
//! 10. Output norm and LM head, then any head multiplier and logit softcap.
//!
//! Sums are never reassociated and \`mul_add\` is used only where FMA is
//! explicitly intended.
//!
//! # Weight variants
//!
//! Dense weights, cached int8 weights and packed Q4/K4/GQ4 weights are supported.
//! Other uncached quantized projections return [\`ForwardError::Unsupported\`].
//! Embedding lookup reads the original payload, not a matvec cache.
//!
//! # RoPE and batched prefill
//!
//! The per-token path computes each RoPE angle per call without reading
//! precomputed cos/sin tables. Batched prefill lives in \`prefill\`; the
//! per-token path here runs one token at a time through \`forward_token\`.

mod attention;
mod checkpoint;
mod config;
pub mod dsa;
mod ffn;
mod math;
mod matvec;
mod model;
mod recurrent;
mod scratch;
mod token;
mod validate;

pub(crate) mod latent_loop;
pub(crate) mod mistral5;
pub(crate) mod moe;
pub(crate) mod qsa;
pub(crate) mod streams;

pub(crate) use self::attention::*;
pub(crate) use self::checkpoint::*;
pub use self::config::*;
pub use self::ffn::*;
pub(crate) use self::math::*;
pub(crate) use self::matvec::*;
pub use self::mistral5::{
    run_mistral5_host_dense_ffn, run_mistral5_host_experts, run_mistral5_host_shared_ffn,
};
pub use self::model::*;
pub use self::moe::*;
pub(crate) use self::recurrent::*;
pub(crate) use self::scratch::*;
pub(crate) use self::validate::*;
pub use streams::{
    advise_engram_shards, engram_prefetch_enabled, gather_engram_rows_into,
    prefetch_engram_block_rows,
};
#[cfg(test)]
mod tests;

use self::latent_loop::{GdpDims, GdpScratch, LatentLoopState, gdp_step, relu2_ffn_into};
use self::mistral5::{Mistral5Dims, Mistral5Scratch};
use self::streams::{StreamDims, StreamScratch, Sublayer};
