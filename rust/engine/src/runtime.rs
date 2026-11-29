//! Loaded runtime state for the dense decoder architectures.
//!
//! Port of the structures the Go dense loader builds: `core.Instance`,
//! `core.Layer`, `core.Mat` with its optional int8 cache and packed-4 repack,
//! and the per-layer attention cache. Weights are `engine::model::Mat` views
//! over the mapped container, so nothing here copies payload bytes.
//!
//! The model config and RoPE resolution live in crate [`mantle_model`]; the
//! quant cache and packed-4 layouts live in [`mantle_gemm`]. This module only
//! holds the shapes the runtime reads.

use crate::kv::{AttnCache, KvDtype};
use crate::model::Mat;
use mantle_gemm::quant::{BuiltPacked4x8, BuiltQuantCache};
use mantle_model::RopeTables;
use mantle_model::rope::RopeScaling;

/// One matrix the loader attached, with the tensor name it resolved to.
///
/// Go keeps the resolved name only in the loader's argument, not on `Mat`, so
/// the Rust structure carries it: the loader fixture compares names, and a
/// missing or renamed tensor must be an error naming the tensor.
#[derive(Clone, Debug)]
pub enum Weight {
    /// f32, bf16 or f16 payload read directly from the mapping.
    Dense { name: String, mat: Mat },
    /// Quantized payload with the load-time int8 cache built.
    Quant {
        name: String,
        mat: Mat,
        cache: BuiltQuantCache,
    },
    /// Packed 4-bit payload with the load-time 8-row interleaved repack built.
    Packed4 {
        name: String,
        mat: Mat,
        packed: BuiltPacked4x8,
    },
    /// Quantized payload used as-is: no cache and no repack was built (for
    /// example a k4 embedding loaded with `allowRepack == false`).
    QuantRaw { name: String, mat: Mat },
}

impl Weight {
    pub fn name(&self) -> &str {
        match self {
            Self::Dense { name, .. }
            | Self::Quant { name, .. }
            | Self::Packed4 { name, .. }
            | Self::QuantRaw { name, .. } => name,
        }
    }

    pub fn mat(&self) -> &Mat {
        match self {
            Self::Dense { mat, .. }
            | Self::Quant { mat, .. }
            | Self::Packed4 { mat, .. }
            | Self::QuantRaw { mat, .. } => mat,
        }
    }

    pub fn rows(&self) -> usize {
        self.mat().rows
    }

    pub fn cols(&self) -> usize {
        self.mat().cols
    }

    pub fn stride(&self) -> usize {
        self.mat().stride
    }

    pub fn quant_cache(&self) -> Option<&BuiltQuantCache> {
        match self {
            Self::Quant { cache, .. } => Some(cache),
            _ => None,
        }
    }

    pub fn packed4(&self) -> Option<&BuiltPacked4x8> {
        match self {
            Self::Packed4 { packed, .. } => Some(packed),
            _ => None,
        }
    }

    pub fn raw(&self) -> &[u8] {
        self.mat().raw()
    }
}

/// A short-convolution kernel (`conv.conv.weight`).
///
/// Go's `loadConvKernel` reads the rank-3 `[channels, 1, kernel_len]` tensor and
/// decodes it to f32 regardless of the on-disk dtype, so this copies the values
/// out of the mapping rather than keeping a view. `rows` is the channel count
/// (the model hidden size) and `cols` is the kernel length; `data` is row-major.
#[derive(Clone, Debug)]
pub struct ConvKernel {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl ConvKernel {
    /// One channel's kernel taps, `data[i * cols .. (i + 1) * cols]`.
    pub fn row(&self, index: usize) -> &[f32] {
        &self.data[index * self.cols..(index + 1) * self.cols]
    }
}

/// The recurrent short-conv block of one LFM2/LFM3 layer.
///
/// `state` is Go's `ShortConvState.Buf`: `(kernel_len - 1) * hidden` floats, the
/// gated convolution input for the preceding positions, oldest first.
pub struct ShortConvLayer {
    pub kernel: ConvKernel,
    pub in_proj: Weight,
    pub out_proj: Weight,
    pub state: Vec<f32>,
}

/// A 1-D tensor decoded to f32 (norms, biases), with its source name and dtype.
#[derive(Clone, Debug)]
pub struct LoadedVec {
    pub name: String,
    pub dtype: mcf::DType,
    pub values: Vec<f32>,
}

impl LoadedVec {
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// The subset of the Go `core.ModelConfig` the dense runtime needs.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub block_count: usize,
    pub embedding_length: usize,
    pub ffn_length: usize,
    pub head_count: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub head_count_kv: Vec<usize>,
    pub rms_epsilon: f64,
    pub rope_freq_base: f64,
    pub rope_freq_base_local: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub context_length: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub attention_bias: bool,
    pub hidden_act: String,
    pub cache_type: KvDtype,
}

/// One decoder layer.
///
/// The per-layer rope vectors are `None` unless the architecture computes them
/// per layer (zero-tail partial RoPE); otherwise the instance-level vectors in
/// [`Instance`] apply, which is what Go's attention path does.
pub struct Layer {
    pub index: usize,
    pub is_recurrent: bool,
    pub head_kv: usize,
    pub head_dim: usize,
    pub kv_head_dim: usize,
    pub attn_type: String,
    pub attn_window: usize,
    pub attn_scale: f32,
    pub no_rope: bool,
    pub fused_q_gate: bool,
    pub value_from_key: bool,
    pub apply_v_norm: bool,
    /// Go stores the sharing source as `-1` for "none".
    pub shared_kv_source: Option<usize>,
    pub store_full_kv: bool,
    pub rope_inv_freq: Option<Vec<f64>>,
    pub rope_attn_scale: f32,
    pub layer_scale: f32,
    pub ffn_activation: String,

    pub attn_norm: LoadedVec,
    pub post_attn_norm: Option<LoadedVec>,
    pub ffn_norm: LoadedVec,
    pub post_ffn_norm: Option<LoadedVec>,
    pub attn_q_norm: Option<LoadedVec>,
    pub attn_k_norm: Option<LoadedVec>,

    /// Attention projections. `None` on a recurrent (short-conv) layer, which
    /// has no Q/K/V/O tensors at all.
    pub wq: Option<Weight>,
    pub wk: Option<Weight>,
    pub wv: Option<Weight>,
    pub wo: Option<Weight>,

    pub wq_bias: Option<LoadedVec>,
    pub wk_bias: Option<LoadedVec>,
    pub wv_bias: Option<LoadedVec>,

    pub attn_gate: Option<Weight>,

    /// The recurrent short-conv block; set exactly when `is_recurrent`.
    pub short_conv: Option<ShortConvLayer>,

    pub ffn_up: Weight,
    pub ffn_gate: Weight,
    pub ffn_down: Weight,

    pub attn_cache: AttnCache,
}

impl Layer {
    /// The inverse frequencies and attention scale this layer rotates with.
    ///
    /// Mirrors the fallback chain in Go's `RunAttnHeads`: a per-layer vector
    /// wins, then the instance vector, with the local (sliding-window) variant
    /// selected for sliding-attention layers.
    pub fn rope<'a>(&'a self, instance: &'a Instance) -> (&'a [f64], f32) {
        if let Some(freq) = &self.rope_inv_freq {
            return (freq, self.rope_attn_scale);
        }
        if self.attn_type == "sliding_attention"
            && let Some(local) = &instance.rope_inv_freq_local
        {
            return (local, instance.rope_attn_scale_local);
        }
        (&instance.rope_inv_freq, instance.rope_attn_scale)
    }

    pub fn kv_stride(&self) -> usize {
        self.head_kv * self.head_dim
    }
}

/// The loaded model.
pub struct Instance {
    pub config: ModelConfig,
    pub embeddings: Weight,
    pub output_norm: LoadedVec,
    pub output: Weight,
    pub layers: Vec<Layer>,

    pub max_context: usize,
    pub rms_epsilon: f32,
    pub head_dim: usize,
    pub head_count: usize,
    pub max_head_kv: usize,
    pub max_q_dim: usize,
    pub max_kv_stride: usize,

    pub rope_inv_freq: Vec<f64>,
    pub rope_attn_scale: f32,
    pub rope_inv_freq_local: Option<Vec<f64>>,
    pub rope_attn_scale_local: f32,
    pub mu_p_scale: f32,
    pub rope_local_only: bool,
}

impl Instance {
    /// Build the cos/sin tables for the full context, exactly as Go's
    /// `PrecomputeRoPETables` does. The loader leaves them uninitialised, so
    /// the caller decides when the memory is worth it.
    pub fn precompute_rope_tables(&self) -> RopeTables {
        mantle_model::precompute_rope_tables(
            &self.rope_inv_freq,
            self.max_context,
            self.rope_attn_scale,
        )
    }
}
