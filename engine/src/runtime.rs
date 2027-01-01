//! Loaded runtime state for the dense decoder architectures.
//!
//! Holds the loaded instance, layer weights (with optional int8 cache and
//! packed-4 repack), and the per-layer attention cache. Weights are
//! `engine::model::Mat` views over the mapped container, so nothing here copies
//! payload bytes.
//!
//! The model config and RoPE resolution live in crate [`mantle_model`]; the
//! quant cache and packed-4 layouts live in [`mantle_kernels::gemm`]. This module only
//! holds the shapes the runtime reads.

use crate::audio::AudioTower;
use crate::kv::{AttnCache, KvDtype};
use crate::loader::LoadError;
use crate::model::{Mat, NativeExpertMat};
use crate::vision::VisionTower;
use mantle_kernels::cpu;
use mantle_kernels::gemm::gemm::{DEFAULT_TILE_N, PackedWeightF32};
use mantle_kernels::gemm::quant::{BuiltPacked4x8, BuiltQuantCache};
use mantle_model::MtpHFConfig;
use mantle_model::RopeTables;
use mantle_model::SingleForwardHFConfig;
use mantle_model::rope::RopeScaling;
pub use mantle_model::{GdpChannelOrder, GdpSpec};
pub use mantle_ops::GateActivation;
use mcf::DType;
use std::sync::Arc;

/// One matrix the loader attached, with the tensor name it resolved to.
///
/// Carries the resolved tensor name so loader fixtures can compare names and a
/// missing or renamed tensor produces an error naming the tensor.
#[derive(Clone, Debug)]
pub enum Weight {
    /// f32, bf16 or f16 payload read directly from the mapping.
    Dense { name: String, mat: Mat },
    /// Dense BF16 payload with persistent column-tile-packed `f32` panels for
    /// repeated GEMM passes (such as CPU diffusion).
    DensePacked {
        name: String,
        mat: Mat,
        packed: Arc<PackedWeightF32>,
    },
    /// Quantized payload with the load-time int8 cache built.
    Quant {
        name: String,
        mat: Mat,
        cache: Arc<BuiltQuantCache>,
    },
    /// Packed 4-bit payload with the load-time 8-row interleaved repack built.
    Packed4 {
        name: String,
        mat: Mat,
        packed: Arc<BuiltPacked4x8>,
    },
    /// Quantized payload used as-is: no cache and no repack was built (for
    /// example a k4 embedding loaded with `allowRepack == false`).
    QuantRaw { name: String, mat: Mat },
}

impl Weight {
    pub fn name(&self) -> &str {
        match self {
            Self::Dense { name, .. }
            | Self::DensePacked { name, .. }
            | Self::Quant { name, .. }
            | Self::Packed4 { name, .. }
            | Self::QuantRaw { name, .. } => name,
        }
    }

    pub fn mat(&self) -> &Mat {
        match self {
            Self::Dense { mat, .. }
            | Self::DensePacked { mat, .. }
            | Self::Quant { mat, .. }
            | Self::Packed4 { mat, .. }
            | Self::QuantRaw { mat, .. } => mat,
        }
    }

    pub fn packed_f32(&self) -> Option<&PackedWeightF32> {
        match self {
            Self::DensePacked { packed, .. } => Some(packed),
            _ => None,
        }
    }

    /// Pre-pack a BF16 dense weight into persistent `f32` column panels for
    /// `gemm_par_wt`. No-op for non-BF16, already-packed, quantized, or tiny
    /// weights, or on hosts without AVX2.
    pub fn pack_bf16_in_place(&mut self) {
        if !cpu::features().avx2 {
            return;
        }
        let Self::Dense { name, mat } = self else {
            return;
        };
        if mat.dtype != DType::BF16 || mat.rows < 32 || mat.cols < 32 {
            return;
        }
        let packed = Arc::new(PackedWeightF32::from_bf16(
            mat.rows,
            mat.cols,
            mat.stride,
            mat.raw(),
            DEFAULT_TILE_N,
        ));
        let name = std::mem::take(name);
        let mat = mat.clone();
        *self = Self::DensePacked { name, mat, packed };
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

    pub fn quant_cache_arc(&self) -> Option<&Arc<BuiltQuantCache>> {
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

    pub fn packed4_arc(&self) -> Option<&Arc<BuiltPacked4x8>> {
        match self {
            Self::Packed4 { packed, .. } => Some(packed),
            _ => None,
        }
    }

    pub fn raw(&self) -> &[u8] {
        self.mat().raw()
    }
}

/// A depthwise convolution kernel: one contiguous tap row per channel.
///
/// Reads the rank-3 `[channels, 1, kernel_len]` short-conv tensor and decodes
/// it to f32 regardless of the on-disk dtype, copying the values out of the
/// mapping rather than keeping a view. A 2-D spatial kernel is `[channels, 1, k, k]`,
/// which makes `cols` the flattened `k * k`. `rows` is the channel count (the
/// model hidden size); `data` is row-major.
#[derive(Clone, Debug)]
pub struct ConvKernel {
    pub name: String,
    pub dtype: mcf::DType,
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

/// One of a loop layer's four message gates.
///
/// `down` projects the concatenated normalised hidden state and message to
/// `loop_gate_rank`; `forget` and `gain` project that rank back to the hidden
/// width.
pub struct MessageGate {
    pub down: Weight,
    pub forget: Weight,
    pub gain: Weight,
}

/// The four message gates of a loop layer.
pub struct LayerControllers {
    pub attn: MessageGate,
    pub key: MessageGate,
    pub value: MessageGate,
    pub mlp: MessageGate,
}

/// The cross-pass message queries, four per loop layer in reference order
/// (query, key, value, mlp).
pub struct MessageQueries {
    pub values: Vec<f32>,
    pub rows: usize,
}

/// The block-attention residual queries for one layer: the attention input
/// rows (three on a full layer, one on a sliding layer) and the FFN input row.
pub struct BlockResidualQueries {
    /// The attention-input rows. Layer 0 has none: its attention input is the
    /// step input.
    pub attn: Option<LoadedVec>,
    pub attn_rows: usize,
    pub ffn: LoadedVec,
}

/// Relative-position bias weights, clip scale, projection and extent.
pub struct RelativeBias {
    pub w: Weight,
    pub clip_scale: LoadedVec,
    /// The `[d_rel, extent]` bias table, decoded like a norm.
    pub proj: LoadedVec,
    pub extent: usize,
}

/// A dynamic depthwise convolution: a static `[kernel, channels]` table in
/// backward-distance order plus a per-token projection.
pub struct DynamicConv {
    pub static_w: Vec<f32>,
    pub weight_proj: Weight,
    pub heads: usize,
    pub head_dim: usize,
    pub kernel: usize,
}

/// A depthwise convolution's weights. Its state belongs to the execution plan.
pub enum DepthwiseConv {
    Static(ConvKernel),
    Dynamic(DynamicConv),
}

impl DepthwiseConv {
    pub fn channels(&self) -> usize {
        match self {
            Self::Static(kernel) => kernel.rows,
            Self::Dynamic(dynamic) => dynamic.heads * dynamic.head_dim,
        }
    }

    pub fn kernel(&self) -> usize {
        match self {
            Self::Static(kernel) => kernel.cols,
            Self::Dynamic(dynamic) => dynamic.kernel,
        }
    }

    pub fn state_len(&self) -> usize {
        mantle_ops::conv::short_conv_state_len(self.kernel(), self.channels())
    }
}

/// The recurrent short-conv block of one LFM2/LFM3 layer.
///
/// `state` holds `(kernel_len - 1) * hidden` floats: the gated convolution
/// input for the preceding positions, oldest first.
pub struct ShortConvLayer {
    pub kernel: ConvKernel,
    pub in_proj: Weight,
    pub out_proj: Weight,
    pub state: Vec<f32>,
}

/// The Gated DeltaNet (`linear_attention`) block of one Qwen3.5 layer.
///
/// Five projections, a depthwise conv kernel, the gated norm weights and the
/// per-value-head gates, plus the two recurrent buffers allocated at load time.
pub struct DeltaNetLayer {
    pub qkv_proj: Weight,
    pub a_proj: Weight,
    pub b_proj: Weight,
    pub z_proj: Weight,
    pub out_proj: Weight,
    pub conv: ConvKernel,
    pub norm: LoadedVec,
    pub a_log: LoadedVec,
    pub dt_bias: LoadedVec,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub head_key_dim: usize,
    pub head_value_dim: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// `(kernel_len - 1) * conv_dim` floats, oldest first.
    pub conv_state: Vec<f32>,
    /// `num_value_heads * head_key_dim * head_value_dim` floats.
    pub recurrent_state: Vec<f32>,
    /// The activation on `z` before it gates the normalised output.
    pub output_gate: GateActivation,
}

/// A linear projection with an additive bias vector (`W x + b`).
pub struct LinearBias {
    pub weight: Weight,
    pub bias: LoadedVec,
}

/// KV cache policy for recurrent-stage attention layers in a latent-looped
/// decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopKvMode {
    /// Each loop visit maintains its own independent KV cache.
    PerLoop,
    /// All loop visits share one KV cache slot per layer, retaining the final
    /// loop's keys and values for subsequent positions.
    LastLoop,
}

/// Runtime stage split, loop bounds, and conditioning dimensions for a
/// latent-looped decoder (`input -> recurrent^k -> output`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatentLoopConfig {
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    pub default_loops: usize,
    pub max_loops: usize,
    pub cond_hidden_size: usize,
    pub adapter_rank: usize,
    pub input_mixing: bool,
    pub kv_mode: LoopKvMode,
}

/// Scalar `(progress, budget)` sinusoidal-to-MLP loop conditioner weights.
pub struct LoopConditionerWeights {
    pub mlp_0: LinearBias,
    pub mlp_2: LinearBias,
}

/// Entry modulation, optional input mixing, and exit gating at the boundary of
/// a latent-recurrent stage.
pub struct LoopSeamWeights {
    pub entry_norm: LoadedVec,
    pub entry_gamma: LinearBias,
    pub entry_beta: LinearBias,
    pub exit_gate: LinearBias,
    pub input_mix: Option<LinearBias>,
}

/// Learned interpolation from a recurrent pass output back into the latent
/// state, conditioned on `loop_input`.
pub struct LoopStateUpdateWeights {
    pub base_alpha_raw: LoadedVec,
    pub proj: LinearBias,
}

/// Model-level weights for a latent-looped decoder.
pub struct LatentLoopWeights {
    pub conditioner: LoopConditionerWeights,
    pub seam: LoopSeamWeights,
    pub state_update: LoopStateUpdateWeights,
}

/// Gated DeltaProduct (GDP) linear-attention weights (`M`-step Householder
/// delta rule per token).
///
/// For non-looped single-pass models, `conv_state` and `recurrent_state` live
/// directly on this struct. For latent-looped models, per-visit states live on
/// the forward execution state and these buffers stay empty.
pub struct GdpLayer {
    pub q_proj: Weight,
    pub k_proj: Weight,
    pub v_proj: Weight,
    pub a_proj: Weight,
    pub b_proj: Weight,
    pub z_proj: Weight,
    pub out_proj: Weight,
    pub conv: ConvKernel,
    pub norm: LoadedVec,
    pub a_log: LoadedVec,
    pub dt_bias: LoadedVec,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub head_key_dim: usize,
    pub head_value_dim: usize,
    pub num_householder: usize,
    pub channel_order: GdpChannelOrder,
    pub head_major: bool,
    /// Optional lower clamp on the log-decay exponent `g` (e.g. `-20.0` on Mistral 5 Flash).
    pub decay_lower_bound: Option<f32>,
    pub norm_before_gate: bool,
    pub l2_eps: f32,
    /// `(kernel_len - 1) * conv_dim` floats for single-pass models.
    pub conv_state: Vec<f32>,
    /// `num_value_heads * head_key_dim * head_value_dim` floats for single-pass models.
    pub recurrent_state: Vec<f32>,
}

impl GdpLayer {
    pub fn q_dim(&self) -> usize {
        self.num_key_heads * self.head_key_dim
    }

    pub fn k_dim(&self) -> usize {
        self.q_dim() * self.num_householder
    }

    pub fn v_dim(&self) -> usize {
        self.num_value_heads * self.head_value_dim
    }

    pub fn v_proj_dim(&self) -> usize {
        self.v_dim() * self.num_householder
    }

    pub fn b_dim(&self) -> usize {
        self.num_value_heads * self.num_householder
    }

    pub fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_proj_dim()
    }
}

/// Per-layer FiLM modulation (`scale`, `shift`, `gate`) and optional gated
/// low-rank adapter (`up_proj(adapter_gate(c) * down_proj(y))`).
pub struct LoopConditioning {
    pub adapter_gate: LinearBias,
    pub down_proj: Weight,
    pub up_proj: Weight,
    pub gamma_head: LinearBias,
    pub beta_head: LinearBias,
    pub gate_head: LinearBias,
    pub rank: usize,
}

pub use mantle_model::mamba::MixerControls;

/// The Mamba-2 block of one hybrid layer.
///
/// Falcon-H1 adds the block to attention; Granite uses it instead of attention
/// on recurrent layers. `conv_state` and `ssm_state` are
/// allocated at load time (`(kernel - 1) * conv_channels` and
/// `heads * head_dim * d_state`).
pub struct MambaLayer {
    pub controls: mantle_model::mamba::MixerControls,
    pub in_proj: Weight,
    pub out_proj: Weight,
    pub conv: ConvKernel,
    /// `conv1d.bias`, absent when the checkpoint does not store one.
    pub conv_bias: Option<LoadedVec>,
    pub a_log: LoadedVec,
    pub d: LoadedVec,
    pub dt_bias: LoadedVec,
    /// The per-block RMS norm, only for checkpoints that set `mamba_rms_norm`.
    pub norm: Option<LoadedVec>,
    pub inner: usize,
    pub head_count: usize,
    pub head_dim: usize,
    pub d_state: usize,
    pub groups: usize,
    pub group_size: usize,
    pub conv_kernel: usize,
    pub conv_channels: usize,
    /// `(conv_kernel - 1) * conv_channels` floats, oldest first.
    pub conv_state: Vec<f32>,
    /// `head_count * head_dim * d_state` floats, per head and channel.
    pub ssm_state: Vec<f32>,
}

/// One expert of a mixture-of-experts FFN with separate gate and up weights.
#[derive(Clone)]
pub struct MoEExpert {
    pub up: Weight,
    pub gate: Weight,
    pub down: Weight,
}

/// One stacked rank-3 expert weight (`[experts, rows, cols]`), either a
/// flattened dense [`Mat`] or a zero-copy native [`NativeExpertMat`]
/// (`NVFP4` / `MXFP8`) decoded per block in `f32` during the matvec.
#[derive(Clone, Debug)]
pub enum StackedMat {
    Dense(Mat),
    Native(NativeExpertMat),
    /// A row-coded quantised payload (nq4) over the flattened
    /// `[experts * rows, cols]` matrix, decoded in the matvec.
    Quant(Mat),
}

impl StackedMat {
    pub fn dtype(&self) -> DType {
        match self {
            Self::Dense(mat) | Self::Quant(mat) => mat.dtype,
            Self::Native(native) => native.dtype,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Dense(mat) | Self::Quant(mat) => mat.rows,
            Self::Native(native) => native.layout.experts * native.layout.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Dense(mat) | Self::Quant(mat) => mat.cols,
            Self::Native(native) => native.layout.cols,
        }
    }

    pub fn stride(&self) -> usize {
        match self {
            Self::Dense(mat) | Self::Quant(mat) => mat.stride,
            Self::Native(native) => native.layout.cols,
        }
    }

    pub fn raw(&self) -> &[u8] {
        match self {
            Self::Dense(mat) | Self::Quant(mat) => mat.raw(),
            Self::Native(native) => native.raw(),
        }
    }
}

/// How a stacked expert's `2 * intermediate` gate/up rows are ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackedRows {
    /// Even rows gate, odd rows up, unit by unit.
    Interleaved,
    /// The `intermediate` gate rows first, then the `intermediate` up rows.
    Halves,
}

impl StackedRows {
    /// Where unit `unit`'s gate and up values sit in one expert's
    /// `2 * width` gate/up output.
    #[inline]
    pub fn gate_up_index(self, unit: usize, width: usize) -> (usize, usize) {
        match self {
            Self::Interleaved => (2 * unit, 2 * unit + 1),
            Self::Halves => (unit, width + unit),
        }
    }
}

/// Stacked expert tensors: `gate_up` is `[experts, 2*intermediate, hidden]`
/// with its rows ordered by `rows`; `down` is `[experts, hidden,
/// intermediate]`.
#[derive(Clone)]
pub struct StackedExperts {
    pub gate_up_name: String,
    pub down_name: String,
    pub gate_up: StackedMat,
    pub down: StackedMat,
    pub experts: usize,
    pub intermediate: usize,
    pub rows: StackedRows,
}

/// Where a routed block's experts live.
#[derive(Clone)]
pub enum MoEExperts {
    /// One `(gate, up, down)` weight triple per expert.
    Separate(Vec<MoEExpert>),
    /// One stacked gate/up tensor with interleaved rows and one stacked down
    /// tensor.
    Stacked(Box<StackedExperts>),
}

impl MoEExperts {
    pub fn len(&self) -> usize {
        match self {
            Self::Separate(experts) => experts.len(),
            Self::Stacked(stacked) => stacked.experts,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl MoELayer {
    /// Bytes of the block's matrices as stored: the router, every expert and
    /// the shared expert.
    pub fn weight_bytes(&self) -> usize {
        let triple = |up: &Weight, gate: &Weight, down: &Weight| {
            up.raw().len() + gate.raw().len() + down.raw().len()
        };
        let experts = match &self.experts {
            MoEExperts::Separate(experts) => experts
                .iter()
                .map(|expert| triple(&expert.up, &expert.gate, &expert.down))
                .sum(),
            MoEExperts::Stacked(stacked) => stacked.gate_up.raw().len() + stacked.down.raw().len(),
        };
        let shared = self
            .shared
            .as_ref()
            .map_or(0, |shared| triple(&shared.up, &shared.gate, &shared.down));
        self.router.raw().len() + experts + shared
    }
}

/// The routed-expert activation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoEActivation {
    /// `silu(gate) * up`.
    Silu,
    /// `softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)`.
    SoftcappedSwiglu { gate_cap: f32, up_cap: f32 },
}

/// The always-on shared expert.
#[derive(Clone)]
pub struct MoEShared {
    pub up: Weight,
    pub gate: Weight,
    pub down: Weight,
    pub intermediate: usize,
    /// `[1, hidden]`. When present the expert's output is scaled by
    /// `sigmoid(output_gate · x)` before it joins the routed sum.
    pub output_gate: Option<Weight>,
}

/// A mixture-of-experts block.
#[derive(Clone)]
pub struct MoELayer {
    pub router: Weight,
    pub expert_bias: LoadedVec,
    /// The always-on expert, absent for architectures that route every expert.
    pub shared: Option<MoEShared>,
    pub experts: MoEExperts,
    pub activation: MoEActivation,
    pub router_score: mantle_ops::RouterScore,
    pub top_k: usize,
    pub route_scale: f32,
    /// Added to the routed-weight denominator before normalising.
    pub norm_eps: f32,
}

/// A 1-D affine scale and bias pair: `(x + bias) * scale`.
#[derive(Clone, Debug)]
pub struct AffineScaleBias {
    pub scale: LoadedVec,
    pub bias: LoadedVec,
}

/// Per-sublayer affine residual mixing (`ZayaResidualScaling`):
/// `(hidden + hidden.bias) * hidden.scale + (residual + residual.bias) * residual.scale`.
#[derive(Clone, Debug)]
pub struct ResidualScaling {
    pub hidden: AffineScaleBias,
    pub residual: AffineScaleBias,
}

/// Snapshot of one CCA layer's recurrent history for speculative rollback and
/// non-mutating canvas passes.
#[derive(Clone, Debug)]
pub struct CcaState {
    pub qk_history: Vec<f32>,
    pub delayed_v_state: Vec<f32>,
}

/// Compressed Convolutional Attention (CCA) projection state and weights
/// (`ZayaCCAProjection` + `ZayaQKNorm`).
pub struct CcaLayer {
    /// Current-token value projection, `[kv_dim / 2, hidden]`.
    pub v_proj_current: Weight,
    /// Previous-token delayed value projection, `[kv_dim / 2, hidden]`.
    pub v_proj_delayed: Weight,
    /// Depthwise causal Q/K conv weights, `[qk_dim * cca_time0]` row-major.
    pub conv_qk_depthwise_weight: Vec<f32>,
    /// Depthwise causal Q/K conv bias, `[qk_dim]`.
    pub conv_qk_depthwise_bias: LoadedVec,
    /// Head-grouped causal Q/K conv weights packed as
    /// `[num_q + num_kv, cca_time1, head_dim, head_dim]`.
    pub conv_qk_grouped_weight: Vec<f32>,
    /// Head-grouped causal Q/K conv bias, `[qk_dim]`.
    pub conv_qk_grouped_bias: LoadedVec,
    /// Learned per-KV-head L2 QK-norm temperature, `[num_kv]`.
    pub qk_norm_temp: LoadedVec,
    pub cca_time0: usize,
    pub cca_time1: usize,
    pub qk_dim: usize,
    pub delayed_v_dim: usize,
    /// Preceding `((cca_time0 - 1) + (cca_time1 - 1))` raw `[q_proj, k_proj]`
    /// vectors, oldest first.
    pub qk_history: Vec<f32>,
    /// Previous token's `v_proj_delayed(x)` vector (`[delayed_v_dim]`).
    pub delayed_v_state: Vec<f32>,
}

impl CcaLayer {
    /// Number of prior tokens of raw `[q_proj, k_proj]` history kept for the
    /// two-stage causal convolution.
    pub fn conv_len(&self) -> usize {
        (self.cca_time0 - 1) + (self.cca_time1 - 1)
    }

    pub fn snapshot(&self) -> CcaState {
        CcaState {
            qk_history: self.qk_history.clone(),
            delayed_v_state: self.delayed_v_state.clone(),
        }
    }

    pub fn restore(&mut self, state: &CcaState) {
        self.qk_history.copy_from_slice(&state.qk_history);
        self.delayed_v_state.copy_from_slice(&state.delayed_v_state);
    }

    pub fn reset(&mut self) {
        self.qk_history.fill(0.0);
        self.delayed_v_state.fill(0.0);
    }

    /// Shift `curr_qk` into `qk_history` and replace `delayed_v_state` with
    /// `curr_delayed_v`.
    pub fn advance(&mut self, curr_qk: &[f32], curr_delayed_v: &[f32]) {
        let conv_len = self.conv_len();
        if conv_len > 0 {
            if conv_len > 1 {
                self.qk_history.copy_within(self.qk_dim.., 0);
            }
            let tail = (conv_len - 1) * self.qk_dim;
            self.qk_history[tail..tail + self.qk_dim].copy_from_slice(&curr_qk[..self.qk_dim]);
        }
        self.delayed_v_state
            .copy_from_slice(&curr_delayed_v[..self.delayed_v_dim]);
    }
}

/// Cross-layer EDA MLP router with a skip-expert class (`ZayaRouter`).
pub struct EdaRouter {
    pub down_proj: Weight,
    pub down_bias: LoadedVec,
    /// Cross-layer router state scale (`None` on layer 0, `Some` on layers > 0).
    pub states_scale: Option<LoadedVec>,
    pub mlp_norm: LoadedVec,
    pub fc1: Weight,
    pub fc1_bias: LoadedVec,
    pub fc2: Weight,
    pub fc2_bias: LoadedVec,
    pub out_proj: Weight,
    /// Selection-only balancing biases, length `num_experts + 1` (f32).
    pub balancing_biases: LoadedVec,
    pub router_hidden: usize,
}

/// ZAYA top-1 MoE block: cross-layer EDA router + stacked-halves SiLU experts.
pub struct ZayaMoeLayer {
    pub router: EdaRouter,
    pub experts: StackedExperts,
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

/// Hidden-state capture for a loaded model.
///
/// The buffer holds only the rows of the most recent forward, not a
/// whole-context cache. Capture is opt-in and costs one length check per tap
/// site when disabled. `layers` lists decoder layer indices in concatenation
/// order; `-1` selects the embedding output. The list is caller-supplied and
/// never inferred from the container.
#[derive(Clone, Debug)]
pub struct HiddenTaps {
    layers: Vec<i32>,
    slots: Vec<i32>,
    embedding_slot: i32,
    host: Vec<f32>,
    hidden: usize,
    capacity: usize,
    rows: usize,
}

impl Default for HiddenTaps {
    fn default() -> Self {
        Self {
            layers: Vec::new(),
            slots: Vec::new(),
            embedding_slot: -1,
            host: Vec::new(),
            hidden: 0,
            capacity: 0,
            rows: 0,
        }
    }
}

impl HiddenTaps {
    /// Validate tap layer indices and allocate the capture buffer.
    pub fn configure(
        &mut self,
        layers: &[i32],
        capacity: usize,
        layer_count: usize,
        hidden: usize,
    ) -> Result<(), String> {
        if layers.is_empty() {
            *self = Self::default();
            return Ok(());
        }
        if hidden == 0 {
            return Err("model has no embedding length".to_string());
        }
        if capacity == 0 {
            return Err("capacity must be positive".to_string());
        }
        let mut previous = -2i32;
        for &layer in layers {
            if layer < -1 || layer >= layer_count as i32 {
                return Err(format!(
                    "hidden tap layer {layer} out of range [-1, {}]",
                    layer_count as i32 - 1
                ));
            }
            if layer <= previous {
                return Err(format!(
                    "hidden tap layers must be strictly increasing: {layer} follows {previous}"
                ));
            }
            previous = layer;
        }
        let row_floats = capacity
            .checked_mul(hidden)
            .ok_or_else(|| "row size overflows usize".to_string())?;
        let total = row_floats
            .checked_mul(layers.len())
            .ok_or_else(|| "buffer size overflows usize".to_string())?;
        let mut slots = vec![-1i32; layer_count];
        let mut embedding_slot = -1i32;
        for (slot, &layer) in layers.iter().enumerate() {
            if layer == -1 {
                embedding_slot = slot as i32;
            } else {
                slots[layer as usize] = slot as i32;
            }
        }
        *self = Self {
            layers: layers.to_vec(),
            slots,
            embedding_slot,
            host: vec![0.0; total],
            hidden,
            capacity,
            rows: 0,
        };
        Ok(())
    }

    pub fn enabled(&self) -> bool {
        !self.layers.is_empty()
    }

    pub fn layers(&self) -> &[i32] {
        &self.layers
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The whole slot-major buffer, `layers.len() * capacity * hidden` floats.
    pub fn host(&self) -> &[f32] {
        &self.host
    }

    /// The tap slot for decoder `layer`, or -1 when it is not tapped.
    /// `layer == -1` selects the embedding output.
    pub fn slot_for(&self, layer: i32) -> i32 {
        if !self.enabled() {
            return -1;
        }
        if layer == -1 {
            return self.embedding_slot;
        }
        if layer < 0 || layer as usize >= self.slots.len() {
            return -1;
        }
        self.slots[layer as usize]
    }

    /// One tap row, or `None` when the slot or row is out of range.
    pub fn row(&self, slot: usize, row: usize) -> Option<&[f32]> {
        if slot >= self.layers.len() || row >= self.capacity || self.hidden == 0 {
            return None;
        }
        let base = (slot * self.capacity + row) * self.hidden;
        self.host.get(base..base + self.hidden)
    }

    /// Start a forward: `rows` always describes the forward just performed.
    pub fn reset_rows(&mut self) {
        if !self.layers.is_empty() {
            self.rows = 0;
        }
    }

    /// Store a row into `slot`; an untapped slot or out-of-range row is ignored.
    pub fn store_row(&mut self, slot: i32, row: usize, x: &[f32]) {
        if slot < 0 || row >= self.capacity || x.len() < self.hidden {
            return;
        }
        let base = (slot as usize * self.capacity + row) * self.hidden;
        let Some(dst) = self.host.get_mut(base..base + self.hidden) else {
            return;
        };
        dst.copy_from_slice(&x[..self.hidden]);
        if row + 1 > self.rows {
            self.rows = row + 1;
        }
    }

    /// Store row `row` for the tap slot of `layer`, when tapped.
    pub fn store(&mut self, layer: i32, row: usize, x: &[f32]) {
        let slot = self.slot_for(layer);
        if slot >= 0 {
            self.store_row(slot, row, x);
        }
    }
}

/// Per-token activation capture for the trace surface.
///
/// Every method is read-only and fires at most once per token per layer, in
/// layer order. Each method defaults to nothing, so a sink records only the
/// vectors it wants and the rest cost one branch. Recording cannot change a
/// numeric result; the forward pass hands over buffers it would otherwise keep
/// to itself.
///
/// The Gemma 4 per-layer input vectors (`per_layer_residual_outputs`,
/// `per_layer_inputs_raw`, `per_layer_inputs_projected`) are not on this sink:
/// they are outside the unit that added it, so a trace of a Gemma 4 model is
/// missing them rather than reporting them as empty.
pub trait TraceSink {
    /// Residual stream after the embedding (`layer == -1`) and after each
    /// decoder layer.
    fn hidden_state(&mut self, _layer: i32, _values: &[f32]) {}

    /// Attention branch output after any post-attention norm, before its
    /// residual add.
    fn attention_output(&mut self, _layer: usize, _values: &[f32]) {}

    /// FFN block output after any post-FFN norm, before its residual add.
    fn ffn_output(&mut self, _layer: usize, _values: &[f32]) {}

    /// Residual after the FFN add, taken before the Gemma 4 per-layer input
    /// residual and layer scale.
    fn post_ffn_hidden(&mut self, _layer: usize, _values: &[f32]) {}

    /// The positions a selecting attention layer attended to, ascending;
    /// not called while it attends to every position.
    fn attention_selection(&mut self, _layer: usize, _positions: &[usize]) {}

    /// Top-k routed expert indices and their weights for one layer.
    fn router_selection(&mut self, _layer: usize, _indices: &[usize], _weights: &[f32]) {}

    /// Whether this sink wants head-averaged post-softmax attention weights.
    /// Defaults to `false` so tracing incurs no extra work unless opted in.
    fn wants_attention_weights(&self) -> bool {
        false
    }

    /// Head-averaged post-softmax attention probabilities for one attention
    /// layer at the current token. When [`Self::attention_selection`] was not
    /// called for this layer/token, `weights[i]` corresponds to position
    /// `start + i`; when a QSA selection was emitted, `weights[i]` corresponds
    /// to `positions[i]` (with `start == 0`).
    fn attention_weights(&mut self, _layer: usize, _start: usize, _weights: &[f32]) {}
}

/// Model configuration needed by the dense runtime.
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
    /// Optional epsilon for post-attention and post-FFN norms; 0 falls back to `rms_epsilon`.
    pub post_norm_eps: f64,
    pub rope_freq_base: f64,
    pub rope_freq_base_local: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub context_length: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    /// The layer spacing the block-attention residual groups; 0 when unused.
    pub block_residual_layers: usize,
    /// The looped layer range and the checkpoint's maximum pass count.
    pub loop_layer_start: usize,
    pub loop_layer_end: usize,
    pub loop_passes_max: usize,
    /// The query/key and relative-state L2 clip thresholds.
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub log_scaling_alpha: f32,
    pub log_scaling_n_floor: usize,
    pub d_rel: usize,
    /// The head is trimmed to this many rows; 0 keeps the full vocabulary.
    pub unpadded_vocab_size: usize,
    pub layer_types: Vec<String>,
    pub attention_bias: bool,
    pub hidden_act: String,
    pub cache_type: KvDtype,
    /// `embedding_multiplier`; 0 and 1 both mean unscaled.
    pub embedding_multiplier: f32,
    /// `lm_head_multiplier`; derived from `logits_scaling` when unset.
    pub lm_head_multiplier: f32,
    /// `final_logit_softcapping`; 0 disables it.
    pub final_logit_softcap: f32,
    /// `attn_logit_softcapping`; 0 disables it.
    pub attn_logit_softcap: f32,
    /// `residual_multiplier`, normalised to 1 when unset.
    pub residual_scale: f32,
    /// `attention_in_multiplier`; 0 and 1 both mean unscaled.
    pub attention_in_multiplier: f32,
    /// `attention_out_multiplier`; 0 and 1 both mean unscaled.
    pub attention_out_multiplier: f32,
    /// `ssm_in_multiplier`; applied to the Mamba block input when not 0 or 1.
    pub ssm_in_multiplier: f32,
    /// `ssm_out_multiplier`; applied to the Mamba block output when not 0 or 1.
    pub ssm_out_multiplier: f32,
    /// `mamba_rms_norm`: the gated RMS norm instead of the gate multiply.
    pub mamba_rms_norm: bool,
    /// `mamba_norm_before_gate`: norm before gating, or after.
    pub mamba_norm_before_gate: bool,
    /// `time_step_min`, `time_step_max`, `time_step_floor` (kept in f64).
    pub time_step_min: f64,
    pub time_step_max: f64,
    pub time_step_floor: f64,
    /// Mamba block geometry, all zero when the model has no Mamba layers.
    pub mamba_inner: usize,
    pub mamba_head_count: usize,
    pub mamba_head_dim: usize,
    pub mamba_d_state: usize,
    pub mamba_groups: usize,
    pub mamba_conv_channels: usize,
    pub mamba_conv_kernel: usize,
    /// Optional `mtp_config` parsed from the container's config.json.
    pub mtp_config: Option<MtpHFConfig>,
    /// Optional `single_forward` diffusion config parsed from config.json.
    pub single_forward: Option<SingleForwardHFConfig>,
    /// Latent-loop stage split, loop bounds, and KV cache policy when the
    /// architecture runs an `input -> recurrent^k -> output` schedule.
    pub latent_loop: Option<LatentLoopConfig>,
    /// NemoChonk / Mistral 5 wide-residual, DSA, and latent-shortcut MoE config.
    pub mistral5: Option<Mistral5Config>,
}

/// Validated runtime configuration for NemoChonk / Mistral 5 (`mistral_large5`).
#[derive(Clone, Debug, PartialEq)]
pub struct Mistral5Config {
    pub num_residual_streams: usize,
    pub wide_residual_max_forget: f32,
    pub activ_tanh_clamp_scale: f32,
    pub moe_latent_size: usize,
    pub moe_shortcut_pos1: bool,
    pub moe_expert_latent_rms_norm: bool,
    /// True when `router_bias_space == "logit"`, false for `"score"`.
    pub moe_router_bias_in_logit_space: bool,
    pub dsa_topk: usize,
    pub dsa_norm_eps: f32,
}

/// Static logit parameters for one Mistral 5 wide-residual connection.
pub struct WideResidualConn {
    pub read_logit: LoadedVec,
    pub write_logit: LoadedVec,
    pub retention_logit: LoadedVec,
}

/// Mistral 5 DeepSeek-style Sparse Attention (DSA) per-token indexer.
pub struct DsaIndexer {
    pub wq_b: Weight,
    pub wk: Weight,
    pub q_norm: LoadedVec,
    pub q_norm_bias: LoadedVec,
    pub k_norm: LoadedVec,
    pub k_norm_bias: LoadedVec,
    pub weights_proj: Weight,
    pub heads: usize,
    pub head_dim: usize,
    pub topk: usize,
    pub norm_eps: f32,
    /// Cached LayerNormed indexer keys, `[max_context * head_dim]`.
    pub key_cache: Vec<f32>,
    /// Gathered top-k KV rows when `pos + 1 > topk`.
    pub selected: Option<crate::kv::AttnCache>,
    /// Ascending selected causal positions for the current step (empty when dense).
    pub selection: Vec<usize>,
}

impl DsaIndexer {
    pub fn reset(&mut self) {
        self.key_cache.fill(0.0);
        self.selection.clear();
    }
}

/// How a Mistral 5 full-attention block computes sparse key indices.
pub enum DsaIndexerMode {
    None,
    Full(Box<DsaIndexer>),
    Shared { source_block: usize },
}

/// One routed expert operating in Mistral 5's compressed latent space.
#[derive(Clone)]
pub struct LatentShortcutMoeExpert {
    pub w1: Weight,
    pub w2: Weight,
}

/// Stacked rank-3 experts `[experts, expert_hidden, latent]` /
/// `[experts, latent, expert_hidden]` for Mistral 5 latent MoE layers.
#[derive(Clone)]
pub struct StackedLatentExperts {
    pub w1_name: String,
    pub w2_name: String,
    pub w1: StackedMat,
    pub w2: StackedMat,
    pub experts: usize,
    pub expert_hidden: usize,
    pub latent: usize,
}

/// Mistral 5 routed expert storage: either per-expert weights or two stacked
/// rank-3 matrices (`experts.w1.weight`, `experts.w2.weight`).
#[derive(Clone)]
pub enum LatentMoeExperts {
    Separate(Vec<LatentShortcutMoeExpert>),
    Stacked(Box<StackedLatentExperts>),
}

impl LatentMoeExperts {
    pub fn len(&self) -> usize {
        match self {
            Self::Stacked(stacked) => stacked.experts,
            Self::Separate(experts) => experts.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Optional dense shared expert running beside the routed latent experts.
pub struct LatentShortcutSharedExpert {
    pub w1: Weight,
    pub w2: Weight,
}

/// Mistral 5 latent shortcut MoE block (`E` sublayer).
pub struct LatentShortcutMoeLayer {
    pub shortcut_read_logit: LoadedVec,
    pub shortcut_pre_norm: LoadedVec,
    pub down_proj: Weight,
    pub latent_norm: Option<LoadedVec>,
    pub up_proj: Weight,
    pub router: Weight,
    pub router_biases: Option<LoadedVec>,
    pub top_k: usize,
    pub routed_scale: f32,
    pub router_bias_in_logit_space: bool,
    pub experts: LatentMoeExperts,
    pub shared: Option<LatentShortcutSharedExpert>,
}

/// Feed-forward sublayer attached to a Mistral 5 decoder block.
pub enum Mistral5Ffn {
    None,
    Dense {
        ffn_conn: WideResidualConn,
        ffn_norm: LoadedVec,
        w1: Weight,
        w2: Weight,
    },
    Moe {
        ffn_conn: WideResidualConn,
        ffn_norm: Option<LoadedVec>,
        moe: Box<LatentShortcutMoeLayer>,
    },
}

/// Per-block Mistral 5 wide-residual, DSA indexer, and FFN state.
pub struct Mistral5Layer {
    pub attn_conn: WideResidualConn,
    pub dsa_indexer: DsaIndexerMode,
    pub ffn: Mistral5Ffn,
}

/// Model-level Mistral 5 weights.
pub struct Mistral5Globals {
    pub wide_residual_readout: LoadedVec,
}

impl ModelConfig {
    /// Default number of recurrent loop passes when the caller does not specify
    /// `--loops`.
    pub fn default_loop_passes(&self) -> usize {
        if let Some(loop_cfg) = &self.latent_loop {
            loop_cfg.default_loops.max(1)
        } else {
            self.loop_passes_max.max(1)
        }
    }

    /// Resolves an optional server-wide loop-pass preference: returns `Some`
    /// clamped into `1..=max_loops` for variable-loop (`latent_loop`) models
    /// and `None` for non-looped or fixed-depth looped models so a multi-model
    /// server never degrades fixed-depth checkpoints.
    pub fn resolve_optional_loop_passes(&self, requested: usize) -> Option<usize> {
        self.latent_loop.as_ref().map(|loop_cfg| {
            let max_loops = loop_cfg.max_loops.max(1);
            requested.clamp(1, max_loops)
        })
    }
}

/// Validated runtime configuration for the tap drafter.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub target_layer_ids: Vec<usize>,
}

impl MtpConfig {
    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

/// Loaded weights for one tap-drafter transformer layer.
pub struct TapDrafterLayerWeights {
    pub index: usize,
    pub is_local: bool,
    pub sliding_window: usize,
    pub dflare_norm: LoadedVec,
    pub input_layernorm: LoadedVec,
    pub post_attention_layernorm: LoadedVec,
    pub q_proj: Weight,
    pub q_norm: LoadedVec,
    pub k_proj: Weight,
    pub k_norm: LoadedVec,
    pub v_proj: Weight,
    pub k_proj_ctx: Weight,
    pub k_norm_ctx: LoadedVec,
    pub v_proj_ctx: Weight,
    pub o_proj: Weight,
    pub gate_proj: Weight,
    pub up_proj: Weight,
    pub down_proj: Weight,
}

/// Loaded weights for the tap drafter's RNN-hidden Markov head.
pub struct TapDrafterMarkovWeights {
    pub dflare_norm: LoadedVec,
    pub markov_w1: Weight,
    pub rnn_proj_weight: Weight,
    pub rnn_proj_bias: LoadedVec,
    pub hidden_out_weight: Weight,
    pub hidden_out_bias: LoadedVec,
}

/// A multi-layer speculative drafter that reads hidden-state taps from the
/// target and closes with a Markov head (Inkling-2-Mini ships one), loaded
/// from the target container.
pub struct TapDrafterWeights {
    pub config: MtpConfig,
    /// Row-wise softmax of `mtp.fuse_weight` in f32: `[num_layers + 1][num_taps]`.
    pub fuse_alpha: Vec<Vec<f32>>,
    pub mask_embed: LoadedVec,
    pub norm: LoadedVec,
    pub layers: Vec<TapDrafterLayerWeights>,
    pub markov: TapDrafterMarkovWeights,
}

/// A single next-token prediction block that mixes the next token's embedding
/// with the trunk's hidden state (Qwen4 ships one), loaded from the target
/// container.
///
/// The block shares the target's token tables, so the embedding and output
/// projection stay on [`Instance`]; what lives here is the mixed input and the
/// block itself.
pub struct NextnMtpWeights {
    /// `[hidden]`: the norm over the next token's embedding.
    pub embedding_norm: LoadedVec,
    /// `[streams * hidden]`: one RMS over the whole trunk residual, not one per
    /// stream.
    pub hidden_norm: LoadedVec,
    /// `[hidden, hidden]`: the embedding half of the reference's fused
    /// `eh_proj`, which the checkpoint ships unfused.
    pub embedding_proj: Weight,
    /// `[hidden, hidden]`: the hidden-state half of the same projection.
    pub hidden_proj: Weight,
    /// The single full-attention block, indexed past the decoder's layers.
    pub layer: Layer,
    /// Reduces the block's streams before the shared head; its `inject` is
    /// absent because the head does not write back.
    pub head_mixer: StreamMixer,
}

/// Per-layer inputs: a token embedding and a residual projection that give
/// every decoder layer its own input segment (Gemma 4 E2B/E4B use them).
///
/// `embeddings` is `[vocab, layer_count * hidden_size]`; `projection` maps the
/// residual stream to the same total width, one segment per decoder layer.
pub struct PerLayerInputs {
    pub embeddings: Weight,
    pub projection: Weight,
    pub projection_norm: LoadedVec,
    /// `hidden_size_per_layer_input`, the width of one segment.
    pub hidden_size: usize,
    pub layer_count: usize,
    pub embedding_scale: f32,
    pub projection_scale: f32,
    pub input_scale: f32,
}

impl PerLayerInputs {
    pub fn total_size(&self) -> usize {
        self.layer_count * self.hidden_size
    }
}

/// One layer's gate and projection for its per-layer input segment.
pub struct PerLayerInputLayer {
    pub input_gate: Weight,
    pub projection: Weight,
    pub post_norm: LoadedVec,
}

/// One expert of a parallel MoE block. Gemma 4's E2B/E4B checkpoints set
/// `enable_moe_block: false`; the loader rejects a checkpoint that enables
/// the block rather than silently running the dense FFN.
pub struct ParallelMoeExpert {
    pub gate_up: Weight,
    pub down: Weight,
}

/// A routed MoE block that runs beside the layer's dense FFN, each with its
/// own norms, and adds its output to it (Gemma 4's `enable_moe_block`).
pub struct ParallelMoeLayer {
    pub router_proj: Weight,
    pub router_scale: Vec<f32>,
    pub router_per_expert_scale: Vec<f32>,
    pub pre_norm2: Vec<f32>,
    pub post_norm1: Vec<f32>,
    pub post_norm2: Vec<f32>,
    pub experts: Vec<ParallelMoeExpert>,
    pub top_k: usize,
    pub intermediate: usize,
    pub scalar_root_size: f32,
}

/// How a layer's sublayers read and update the residual.
///
/// The architecture spec decides the form; the loader never infers it from
/// which tensors happen to exist.
pub enum Residual {
    /// One residual stream. Each sublayer reads it through its own RMSNorm and
    /// adds its output back.
    Single {
        attn_norm: LoadedVec,
        ffn_norm: LoadedVec,
    },
    /// Several parallel residual streams (hyper-connections). Each sublayer
    /// reads a learned mix of the normalised streams and writes its output back
    /// into every stream with a learned per-stream weight.
    Streams {
        attn: Box<StreamMixer>,
        ffn: Box<StreamMixer>,
    },
}

/// A hyper-connection mixer over `streams` copies of a `hidden`-wide residual.
///
/// With `n` the grouped RMSNorm of the streams, the sublayer input is
/// `mean_s(sigmoid(up(silu(down(n) / streams)))[s] * n[s])`, and with `inject`
/// present each stream `s` gains `2 * sigmoid(inject(n) / streams)[s]` times
/// the sublayer output.
pub struct StreamMixer {
    pub streams: usize,
    /// The grouped RMSNorm weight, `[streams * hidden]`, as applied (a
    /// one-centred checkpoint weight has had its one added at load).
    pub norm: LoadedVec,
    /// `[rank, streams * hidden]`.
    pub down: Weight,
    /// `[streams * hidden, rank]`.
    pub up: Weight,
    /// `[streams, streams * hidden]`. Absent on the mixer that reduces the
    /// streams to one before the output head.
    pub inject: Option<Weight>,
}

/// A hashed n-gram embedding injected into the residual streams.
///
/// Each token hashes its last `ngram_size - 1` predecessors (within the
/// current EOS-delimited segment, padded with `eos_token`) into
/// `(ngram_size - 1) * heads_per_ngram` table rows. The concatenated rows
/// feed a value and a per-stream key; the stream-normalised query gates the
/// value per stream, and a dilated causal conv adds local context. The table
/// stays mapped: a token reads `heads` rows of `head_dim`.
#[derive(Clone)]
pub struct NgramEmbedding {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos_token: i64,
    /// One odd multiplier per history position, mixed by XOR.
    pub multipliers: Vec<i64>,
    /// Each head's first row in the concatenated table.
    pub head_offsets: Vec<i64>,
    /// Each head's modulus.
    pub head_sizes: Vec<i64>,
    /// The table in equal shards of `shard_rows` rows, `[shard_rows, head_dim]`.
    pub shards: Vec<Weight>,
    pub shard_rows: usize,
    pub head_dim: usize,
    /// `[streams * hidden, heads * head_dim]`.
    pub key_proj: Weight,
    /// `[hidden, heads * head_dim]`.
    pub value_proj: Weight,
    /// Grouped RMSNorms over `streams * hidden`, as applied.
    pub norm_key: LoadedVec,
    pub norm_query: LoadedVec,
    pub norm_conv: LoadedVec,
    /// Depthwise `[streams * hidden, kernel]` taps, spaced `conv_dilation`.
    pub conv: ConvKernel,
    pub conv_dilation: usize,
    /// The previous `ngram_size - 1` tokens, newest last; EOS before the first.
    pub history: Vec<i64>,
    /// `(kernel - 1) * conv_dilation * streams * hidden` floats, oldest first.
    pub conv_state: Vec<f32>,
}

impl NgramEmbedding {
    /// Forget the history and the conv state, as at the start of a sequence.
    pub fn reset(&mut self) {
        self.history.fill(self.eos_token);
        self.conv_state.fill(0.0);
    }

    /// Hash `token` and its predecessor window into one table row per head.
    ///
    /// History position `k` (one back is `k = 1`) holds the token `k` steps
    /// back, or `eos_token` once an EOS lies between it and the current token
    /// so a segment never hashes across a document boundary.
    pub fn hash_rows(&self, token: i64, rows: &mut Vec<i64>) {
        self.hash_rows_with_history(&self.history, token, rows);
    }

    /// Hash `token` against an explicit `history` window (oldest first, length
    /// `ngram_size - 1`) without reading or mutating `self.history`.
    pub fn hash_rows_with_history(&self, history: &[i64], token: i64, rows: &mut Vec<i64>) {
        let n = self.ngram_size;
        let mut stack_ctx = [0i64; 8];
        let mut heap_ctx = Vec::new();
        let context: &mut [i64] = if n <= stack_ctx.len() {
            &mut stack_ctx[..n]
        } else {
            heap_ctx.resize(n, 0);
            &mut heap_ctx
        };
        context[0] = token;
        let mut cut = false;
        for back in 1..n {
            let previous = history[n - 1 - back];
            context[back] = if cut { self.eos_token } else { previous };
            cut |= previous == self.eos_token;
        }
        rows.clear();
        for ngram in 2..=n {
            let mut mixed = 0i64;
            for (position, &id) in context.iter().take(ngram).enumerate() {
                mixed ^= id.wrapping_mul(self.multipliers[position]);
            }
            let first = (ngram - 2) * self.heads_per_ngram;
            for head in first..first + self.heads_per_ngram {
                rows.push(mixed.rem_euclid(self.head_sizes[head]) + self.head_offsets[head]);
            }
        }
    }

    /// Append every table row index that `tokens` will read in sequence,
    /// advancing a local copy of `history` so `self.history` is untouched.
    pub fn collect_batch_rows(&self, history: &[i64], tokens: &[i32], out: &mut Vec<usize>) {
        let mut row_buf = Vec::with_capacity(self.head_sizes.len());
        self.collect_batch_rows_with_buf(history, tokens, &mut row_buf, out);
    }

    /// Same as [`Self::collect_batch_rows`], reusing caller-owned scratch
    /// `row_buf` so single-token decode lookahead does not allocate.
    pub fn collect_batch_rows_with_buf(
        &self,
        history: &[i64],
        tokens: &[i32],
        row_buf: &mut Vec<i64>,
        out: &mut Vec<usize>,
    ) {
        if let [only] = tokens {
            self.hash_rows_with_history(history, i64::from(*only), row_buf);
            for &row in row_buf.iter() {
                if let Ok(r) = usize::try_from(row) {
                    out.push(r);
                }
            }
            return;
        }
        let mut local_history = history.to_vec();
        for &tok in tokens {
            let tok = i64::from(tok);
            self.hash_rows_with_history(&local_history, tok, row_buf);
            for &row in row_buf.iter() {
                if let Ok(r) = usize::try_from(row) {
                    out.push(r);
                }
            }
            if !local_history.is_empty() {
                local_history.rotate_left(1);
                if let Some(newest) = local_history.last_mut() {
                    *newest = tok;
                }
            }
        }
    }

    /// Shift `token` into the predecessor window after consuming the current step.
    pub fn advance_history(&mut self, token: i64) {
        self.history.rotate_left(1);
        if let Some(newest) = self.history.last_mut() {
            *newest = token;
        }
    }
}

/// The query-selected attention indexer of one attention layer.
///
/// `qk_proj` projects `heads` query heads and one key head of `head_dim`;
/// each query keeps the `budget / compress_ratio` best complete key blocks of
/// `compress_ratio` tokens plus its own partial block.
pub struct QsaIndexer {
    pub qk_proj: Weight,
    pub q_norm: LoadedVec,
    pub k_norm: LoadedVec,
    pub heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
    /// Raw keys of the incomplete block, `[compress_ratio, head_dim]`.
    pub tail: Vec<f32>,
    /// One normalised, rotated key per complete block, `[blocks, head_dim]`.
    pub blocks: Vec<f32>,
    /// The selected positions' rows, gathered for attention in the layer
    /// cache's encoding; created on the first selection.
    pub selected: Option<crate::kv::AttnCache>,
    /// The positions the current query attends to, ascending; empty while
    /// it attends to every position.
    pub selection: Vec<usize>,
}

impl QsaIndexer {
    /// Forget the compressed keys, as at the start of a sequence.
    pub fn reset(&mut self) {
        self.tail.fill(0.0);
        self.blocks.clear();
        self.selection.clear();
    }
}

/// What the output head reads.
pub enum HeadInput {
    /// The single residual stream through the final RMSNorm.
    Norm(LoadedVec),
    /// The streams reduced to one by a mixer, with no norm after it.
    Streams(Box<StreamMixer>),
}

impl HeadInput {
    /// The final norm, when the head reads a single normalised stream.
    pub fn norm(&self) -> Option<&LoadedVec> {
        match self {
            Self::Norm(norm) => Some(norm),
            Self::Streams(_) => None,
        }
    }

    pub fn norm_mut(&mut self) -> Option<&mut LoadedVec> {
        match self {
            Self::Norm(norm) => Some(norm),
            Self::Streams(_) => None,
        }
    }
}

/// One decoder layer.
///
/// The per-layer rope vectors are `None` unless the architecture computes them
/// per layer (zero-tail partial RoPE); otherwise the instance-level vectors in
/// [`Instance`] apply.
pub struct Layer {
    pub index: usize,
    pub is_recurrent: bool,
    /// True when the layer executes a single sublayer (`linear_attention`,
    /// `full_attention`, or `mlp`) with one pre-norm rather than paired
    /// attention + FFN sublayers.
    pub single_sublayer: bool,
    /// Query head count resolved from the config, one source for every layer.
    pub head_count: usize,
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
    /// Source layer index when KV sharing is enabled; `None` means unshared.
    pub shared_kv_source: Option<usize>,
    pub store_full_kv: bool,
    pub rope_inv_freq: Option<Vec<f64>>,
    pub rope_attn_scale: f32,
    /// llama 4's per-position query scale (`llama_4_scaling_beta`), when set.
    pub llama4_query_scale: Option<mantle_model::Llama4QueryScale>,
    pub layer_scale: f32,
    /// The raw `layer_scalar` tensor behind [`Layer::layer_scale`], when the
    /// architecture stores one; kept for the loader manifest.
    pub layer_scalar: Option<LoadedVec>,
    pub ffn_activation: String,
    /// Round intermediate activations to BF16 (set for every `gemma4` layer).
    pub round_activations_bf16: bool,
    /// Per-layer input gate/projection, when the config declares one.
    pub per_layer_input: Option<PerLayerInputLayer>,
    /// Parallel MoE block, when `enable_moe_block` is set. The E2B/E4B
    /// checkpoints leave it disabled, so this is `None` for every model in the
    /// corpus.
    pub parallel_moe: Option<ParallelMoeLayer>,

    /// How the attention and FFN sublayers read and update the residual.
    pub residual: Residual,
    pub post_attn_norm: Option<LoadedVec>,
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

    /// The block-attention residual queries for this layer.
    pub block_residual: Option<BlockResidualQueries>,
    /// Relative-position bias weights and extent.
    pub relative_bias: Option<RelativeBias>,
    /// The attention sink projection, one row per head.
    pub attn_sink: Option<Weight>,
    /// The query L2 clip scale, `[heads * head_dim]`.
    pub q_l2_clip: Option<LoadedVec>,
    /// The key and value input norms of a full layer.
    pub key_input_norm: Option<LoadedVec>,
    pub value_input_norm: Option<LoadedVec>,
    /// The key and value depthwise convolutions.
    pub key_conv: Option<DepthwiseConv>,
    pub value_conv: Option<DepthwiseConv>,
    /// The post-attention and post-FFN depthwise convolutions.
    pub post_attn_conv: Option<DepthwiseConv>,
    pub post_ffn_conv: Option<DepthwiseConv>,
    /// The four message gates of a loop layer.
    pub controllers: Option<LayerControllers>,

    /// The recurrent short-conv block; set exactly when `is_recurrent` and the
    /// layer is an LFM2/LFM3 conv layer.
    pub short_conv: Option<ShortConvLayer>,

    /// The Gated DeltaNet block; set exactly when `is_recurrent` and the layer
    /// is a Qwen3.5 `linear_attention` layer.
    pub delta_net: Option<DeltaNetLayer>,
    /// Gated DeltaProduct (GDP) linear-attention block.
    pub gdp: Option<Box<GdpLayer>>,
    /// Per-layer FiLM and gated low-rank adapter conditioning for a latent-loop
    /// stage.
    pub loop_conditioning: Option<Box<LoopConditioning>>,
    /// A hashed n-gram embedding added to the streams before the layer.
    pub ngram_embed: Option<Box<NgramEmbedding>>,
    /// The QSA indexer of an attention layer that selects its keys.
    pub qsa_indexer: Option<Box<QsaIndexer>>,

    /// Replaces attention on recurrent layers, runs alongside it otherwise.
    pub mamba: Option<MambaLayer>,

    /// Compressed Convolutional Attention projection block (ZAYA).
    pub cca: Option<Box<CcaLayer>>,
    /// Per-sublayer affine residual scaling after attention and MLP (ZAYA).
    pub post_attn_residual_scale: Option<ResidualScaling>,
    pub post_mlp_residual_scale: Option<ResidualScaling>,

    /// A mixture-of-experts FFN block that replaces the dense FFN.
    pub moe: Option<MoELayer>,
    /// ZAYA top-1 EDA-routed MoE block with a skip expert.
    pub zaya_moe: Option<Box<ZayaMoeLayer>>,
    /// NemoChonk / Mistral 5 wide-residual, DSA, and latent-shortcut MoE block.
    pub mistral5: Option<Box<Mistral5Layer>>,

    pub ffn_up: Option<Weight>,
    pub ffn_gate: Option<Weight>,
    pub ffn_down: Option<Weight>,

    pub attn_cache: AttnCache,
}

impl Layer {
    /// Pre-pack BF16 attention and FFN projection weights into persistent
    /// `f32` column panels for repeated GEMM passes.
    pub fn pack_bf16_panels(&mut self) {
        for slot in [
            &mut self.wq,
            &mut self.wk,
            &mut self.wv,
            &mut self.wo,
            &mut self.ffn_up,
            &mut self.ffn_gate,
            &mut self.ffn_down,
        ]
        .into_iter()
        .flatten()
        {
            slot.pack_bf16_in_place();
        }
    }
    /// The attention and FFN input norms of a single-stream layer; `None` for a
    /// layer whose residual is a set of streams.
    pub fn single_norms(&self) -> Option<(&LoadedVec, &LoadedVec)> {
        match &self.residual {
            Residual::Single {
                attn_norm,
                ffn_norm,
            } => Some((attn_norm, ffn_norm)),
            Residual::Streams { .. } => None,
        }
    }

    /// The inverse frequencies and attention scale this layer rotates with.
    ///
    /// Uses the fallback chain: a per-layer vector wins, then the instance
    /// vector, with the local (sliding-window) variant selected for
    /// sliding-attention layers.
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

/// A multimodal tower a container can declare beside the text decoder.
///
/// A tower declares itself in the config (`vision_config`,
/// `audio_encoder_config`); whether this build constructs it is a property of
/// the build, not of the container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tower {
    Vision,
    Audio,
}

impl Tower {
    pub fn noun(self) -> &'static str {
        match self {
            Self::Vision => "vision",
            Self::Audio => "audio",
        }
    }
}

impl std::fmt::Display for Tower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.noun())
    }
}

/// The loaded model.
pub struct Instance {
    pub config: ModelConfig,
    pub embeddings: Weight,
    /// What the output head reads: the final norm or the stream mixer.
    pub head_input: HeadInput,
    pub output: Weight,
    pub layers: Vec<Layer>,

    pub max_context: usize,
    /// The embedding norm, when the architecture has one.
    pub embedding_norm: Option<LoadedVec>,
    /// Embedding affine scaling (`(h + bias) * scale`), used by ZAYA.
    pub input_affine: Option<AffineScaleBias>,
    /// The final block-attention residual query.
    pub attention_residual_output_query: Option<LoadedVec>,
    /// The cross-pass message queries, when the model loops.
    pub message_queries: Option<MessageQueries>,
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
    /// Per-pair 3D MRoPE axis assignment when the config specifies `mrope_section`.
    pub mrope: Option<mantle_ops::rope::MropeSpec>,
    /// Present only when the config sets `hidden_size_per_layer_input`.
    pub per_layer_inputs: Option<PerLayerInputs>,

    /// The audio tower, when the container declares one and this build built
    /// it.
    pub audio: Option<AudioTower>,
    /// The vision tower, when the container declares one and this build built
    /// it.
    pub vision: Option<VisionTower>,
    /// Towers the container declares, whether or not this build built them.
    ///
    /// A declared tower is not a load error: the text decoder still runs, and
    /// the refusal waits for a request that needs the tower.
    pub declared_towers: Vec<Tower>,
    /// Loaded tap-drafter weights, populated ONLY when the caller
    /// explicitly sets [`crate::loader::LoadOptions::load_mtp`].
    pub tap_drafter: Option<Box<TapDrafterWeights>>,
    /// Loaded next-token prediction block, populated ONLY when the caller explicitly
    /// sets [`crate::loader::LoadOptions::load_mtp`].
    pub nextn_mtp: Option<Box<NextnMtpWeights>>,
    /// Model-level loop conditioner, seam, and state-update weights for a
    /// latent-looped decoder.
    pub latent_loop: Option<Box<LatentLoopWeights>>,
    /// Model-level NemoChonk / Mistral 5 wide-residual readout weights.
    pub mistral5: Option<Box<Mistral5Globals>>,
}

/// One weight in a loaded model, for swapping it in place.
pub struct WeightSlot<'a> {
    pub weight: &'a mut Weight,
    /// What the loader passed as `allow_repack` for this matrix; a replacement
    /// should be built with the same so it runs on the same kernel.
    pub allow_repack: bool,
}

/// One rank-3 stacked expert tensor slot, for swapping quantised weights in
/// place during probing.
pub struct StackedWeightSlot<'a> {
    pub name: &'a str,
    pub weight: &'a mut StackedMat,
    pub experts: usize,
    pub rows_per_expert: usize,
    pub cols: usize,
}

impl Instance {
    /// Every text-decoder weight the forward reads, with whether the loader
    /// allowed the packed 4-bit repack for it.
    ///
    /// Covers the embeddings, head, per-layer projections, gates, convolution
    /// projections, controllers and separately stored experts. Interleaved
    /// expert stacks are not [`Weight`]s and are absent, as are the audio and
    /// vision towers.
    pub fn weight_slots(&mut self) -> Vec<WeightSlot<'_>> {
        // The loader reads these without the repack; every layer matrix with it.
        let mut fixed: Vec<&mut Weight> = vec![&mut self.embeddings, &mut self.output];
        if let Some(ple) = self.per_layer_inputs.as_mut() {
            fixed.extend([&mut ple.embeddings, &mut ple.projection]);
        }
        let mut out: Vec<&mut Weight> = Vec::new();
        if let Some(lp) = self.latent_loop.as_mut() {
            out.extend([
                &mut lp.conditioner.mlp_0.weight,
                &mut lp.conditioner.mlp_2.weight,
                &mut lp.seam.entry_gamma.weight,
                &mut lp.seam.entry_beta.weight,
                &mut lp.seam.exit_gate.weight,
                &mut lp.state_update.proj.weight,
            ]);
            if let Some(input_mix) = lp.seam.input_mix.as_mut() {
                out.push(&mut input_mix.weight);
            }
        }
        for layer in &mut self.layers {
            out.extend(
                [
                    layer.wq.as_mut(),
                    layer.wk.as_mut(),
                    layer.wv.as_mut(),
                    layer.wo.as_mut(),
                    layer.attn_gate.as_mut(),
                    layer.attn_sink.as_mut(),
                    layer.ffn_up.as_mut(),
                    layer.ffn_gate.as_mut(),
                    layer.ffn_down.as_mut(),
                ]
                .into_iter()
                .flatten(),
            );
            if let Some(bias) = layer.relative_bias.as_mut() {
                out.push(&mut bias.w);
            }
            for conv in [
                layer.key_conv.as_mut(),
                layer.value_conv.as_mut(),
                layer.post_attn_conv.as_mut(),
                layer.post_ffn_conv.as_mut(),
            ]
            .into_iter()
            .flatten()
            {
                if let DepthwiseConv::Dynamic(dynamic) = conv {
                    out.push(&mut dynamic.weight_proj);
                }
            }
            if let Some(controllers) = layer.controllers.as_mut() {
                for gate in [
                    &mut controllers.attn,
                    &mut controllers.key,
                    &mut controllers.value,
                    &mut controllers.mlp,
                ] {
                    out.extend([&mut gate.down, &mut gate.forget, &mut gate.gain]);
                }
            }
            if let Some(conv) = layer.short_conv.as_mut() {
                out.extend([&mut conv.in_proj, &mut conv.out_proj]);
            }
            if let Some(delta) = layer.delta_net.as_mut() {
                out.extend([
                    &mut delta.qkv_proj,
                    &mut delta.a_proj,
                    &mut delta.b_proj,
                    &mut delta.z_proj,
                    &mut delta.out_proj,
                ]);
            }
            if let Some(gdp) = layer.gdp.as_mut() {
                out.extend([
                    &mut gdp.q_proj,
                    &mut gdp.k_proj,
                    &mut gdp.v_proj,
                    &mut gdp.a_proj,
                    &mut gdp.b_proj,
                    &mut gdp.z_proj,
                    &mut gdp.out_proj,
                ]);
            }
            if let Some(lc) = layer.loop_conditioning.as_mut() {
                out.extend([
                    &mut lc.adapter_gate.weight,
                    &mut lc.down_proj,
                    &mut lc.up_proj,
                    &mut lc.gamma_head.weight,
                    &mut lc.beta_head.weight,
                    &mut lc.gate_head.weight,
                ]);
            }
            if let Some(mamba) = layer.mamba.as_mut() {
                out.extend([&mut mamba.in_proj, &mut mamba.out_proj]);
            }
            if let Some(cca) = layer.cca.as_mut() {
                out.extend([&mut cca.v_proj_current, &mut cca.v_proj_delayed]);
            }
            if let Some(zmoe) = layer.zaya_moe.as_mut() {
                out.extend([
                    &mut zmoe.router.down_proj,
                    &mut zmoe.router.fc1,
                    &mut zmoe.router.fc2,
                    &mut zmoe.router.out_proj,
                ]);
            }
            if let Some(moe) = layer.moe.as_mut() {
                out.push(&mut moe.router);
                if let Some(shared) = moe.shared.as_mut() {
                    out.extend([&mut shared.up, &mut shared.gate, &mut shared.down]);
                    out.extend(shared.output_gate.as_mut());
                }
                if let MoEExperts::Separate(experts) = &mut moe.experts {
                    for expert in experts {
                        out.extend([&mut expert.up, &mut expert.gate, &mut expert.down]);
                    }
                }
            }
            if let Some(ple) = layer.per_layer_input.as_mut() {
                fixed.extend([&mut ple.input_gate, &mut ple.projection]);
            }
            if let Some(ngram) = layer.ngram_embed.as_mut() {
                out.extend([&mut ngram.key_proj, &mut ngram.value_proj]);
            }
            if let Some(moe) = layer.parallel_moe.as_mut() {
                out.push(&mut moe.router_proj);
                for expert in &mut moe.experts {
                    out.extend([&mut expert.gate_up, &mut expert.down]);
                }
            }
            if let Some(m5) = layer.mistral5.as_mut() {
                if let DsaIndexerMode::Full(idx) = &mut m5.dsa_indexer {
                    out.extend([&mut idx.wq_b, &mut idx.wk, &mut idx.weights_proj]);
                }
                match &mut m5.ffn {
                    Mistral5Ffn::None => {}
                    Mistral5Ffn::Dense { w1, w2, .. } => out.extend([w1, w2]),
                    Mistral5Ffn::Moe { moe, .. } => {
                        out.extend([&mut moe.down_proj, &mut moe.up_proj, &mut moe.router]);
                        if let Some(shared) = moe.shared.as_mut() {
                            out.extend([&mut shared.w1, &mut shared.w2]);
                        }
                        if let LatentMoeExperts::Separate(experts) = &mut moe.experts {
                            for expert in experts {
                                out.extend([&mut expert.w1, &mut expert.w2]);
                            }
                        }
                    }
                }
            }
        }
        let slot = |allow_repack| {
            move |weight| WeightSlot {
                weight,
                allow_repack,
            }
        };
        fixed
            .into_iter()
            .map(slot(false))
            .chain(out.into_iter().map(slot(true)))
            .collect()
    }

    /// The names of every tensor the text forward pass runs a matvec against,
    /// so an input activation vector exists for it: the set a calibration or
    /// tap session can ever record.
    ///
    /// Covers the layer projections, routers, experts (separate and stacked),
    /// recurrent and indexer projections, per-layer input gates and
    /// projections, the n-gram key and value projections and the output head.
    /// Row-lookup tables (`embeddings`, the per-layer embedding, the n-gram
    /// shards) are excluded unless the head is tied to one, in which case the
    /// head's matvec reads it under the same name. The audio and vision towers
    /// and `nextn_mtp` are not part of the text forward pass.
    pub fn calibratable_weight_names(&mut self) -> std::collections::BTreeSet<String> {
        let mut lookups: Vec<String> = vec![self.embeddings.name().to_string()];
        if let Some(ple) = &self.per_layer_inputs {
            lookups.push(ple.embeddings.name().to_string());
        }
        let head = self.output.name().to_string();
        let mut names: std::collections::BTreeSet<String> = self
            .weight_slots()
            .iter()
            .map(|slot| slot.weight.name().to_string())
            .collect();
        for lookup in lookups {
            if lookup != head {
                names.remove(&lookup);
            }
        }
        for layer in &self.layers {
            if let Some(moe) = &layer.moe
                && let MoEExperts::Stacked(stacked) = &moe.experts
            {
                names.extend([stacked.gate_up_name.clone(), stacked.down_name.clone()]);
            }
            if let Some(zmoe) = &layer.zaya_moe {
                names.extend([
                    zmoe.experts.gate_up_name.clone(),
                    zmoe.experts.down_name.clone(),
                ]);
            }
            if let Some(m5) = &layer.mistral5
                && let Mistral5Ffn::Moe { moe, .. } = &m5.ffn
                && let LatentMoeExperts::Stacked(stacked) = &moe.experts
            {
                names.extend([stacked.w1_name.clone(), stacked.w2_name.clone()]);
            }
        }
        names
    }

    /// Every slot holding the weight called `name`. A head tied to the
    /// embedding is a second slot with the embedding's name, so swapping a
    /// tensor means swapping all of them, as a container with that tensor
    /// quantised would.
    pub fn weight_slots_named(&mut self, name: &str) -> Vec<WeightSlot<'_>> {
        self.weight_slots()
            .into_iter()
            .filter(|slot| slot.weight.name() == name)
            .collect()
    }

    /// Every stacked expert tensor slot holding `name`.
    pub fn stacked_slots_named(&mut self, name: &str) -> Vec<StackedWeightSlot<'_>> {
        let hidden = self.config.embedding_length;
        let mut out = Vec::new();
        for layer in &mut self.layers {
            if let Some(moe) = layer.moe.as_mut()
                && let MoEExperts::Stacked(stacked) = &mut moe.experts
            {
                Self::push_stacked_slots(stacked, name, hidden, &mut out);
            }
            if let Some(zmoe) = layer.zaya_moe.as_mut() {
                Self::push_stacked_slots(&mut zmoe.experts, name, hidden, &mut out);
            }
            if let Some(m5) = layer.mistral5.as_mut()
                && let Mistral5Ffn::Moe { moe, .. } = &mut m5.ffn
                && let LatentMoeExperts::Stacked(stacked) = &mut moe.experts
            {
                if stacked.w1_name == name {
                    out.push(StackedWeightSlot {
                        name: &stacked.w1_name,
                        weight: &mut stacked.w1,
                        experts: stacked.experts,
                        rows_per_expert: stacked.expert_hidden,
                        cols: stacked.latent,
                    });
                }
                if stacked.w2_name == name {
                    out.push(StackedWeightSlot {
                        name: &stacked.w2_name,
                        weight: &mut stacked.w2,
                        experts: stacked.experts,
                        rows_per_expert: stacked.latent,
                        cols: stacked.expert_hidden,
                    });
                }
            }
        }
        out
    }

    fn push_stacked_slots<'a>(
        stacked: &'a mut StackedExperts,
        name: &str,
        hidden: usize,
        out: &mut Vec<StackedWeightSlot<'a>>,
    ) {
        if stacked.gate_up_name == name {
            out.push(StackedWeightSlot {
                name: &stacked.gate_up_name,
                weight: &mut stacked.gate_up,
                experts: stacked.experts,
                rows_per_expert: 2 * stacked.intermediate,
                cols: hidden,
            });
        }
        if stacked.down_name == name {
            out.push(StackedWeightSlot {
                name: &stacked.down_name,
                weight: &mut stacked.down,
                experts: stacked.experts,
                rows_per_expert: hidden,
                cols: stacked.intermediate,
            });
        }
    }

    /// Checks a request that needs `tower`, naming the model and the tower when
    /// this load cannot serve it.
    ///
    /// A tower the container declares but this build did not construct is a
    /// request error, not a load error: the failure is named at the point a
    /// caller actually asks for media, and never degrades to text silently.
    pub fn require_tower(&self, tower: Tower) -> Result<(), LoadError> {
        if !self.declared_towers.contains(&tower) {
            return Err(LoadError::Unsupported(format!(
                "{}: no {} tower",
                self.config.arch,
                tower.noun()
            )));
        }
        let built = match tower {
            Tower::Audio => self.audio.is_some(),
            Tower::Vision => self.vision.is_some(),
        };
        if !built {
            return Err(LoadError::Unsupported(format!(
                "{}: {} tower declared but not built in this binary",
                self.config.arch,
                tower.noun()
            )));
        }
        Ok(())
    }

    /// Lowers the context limit; never raises it. The caches grow in pages as
    /// positions arrive, so a lower limit bounds them without reallocating.
    pub(crate) fn limit_context(&mut self, context: usize) {
        self.max_context = self.max_context.min(context.max(1));
    }

    /// Build the cos/sin tables for the full context. The loader leaves them
    /// uninitialised, so the caller decides when the memory is worth it.
    pub fn precompute_rope_tables(&self) -> RopeTables {
        mantle_model::precompute_rope_tables(
            &self.rope_inv_freq,
            self.max_context,
            self.rope_attn_scale,
        )
    }

    /// Bytes of KV cache the layers hold once `context` positions are stored.
    ///
    /// Recurrent layers hold none and a shared-KV consumer reads its source's
    /// cache. A block-attention architecture keeps its caches in its execution
    /// plan, not on the layers, so it counts zero here and its driver sizes
    /// them. `None` on overflow.
    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        self.layers
            .iter()
            .filter(|layer| !layer.is_recurrent && layer.shared_kv_source.is_none())
            .try_fold(0usize, |total, layer| {
                total.checked_add(layer.attn_cache.bytes_at(context)?)
            })
    }
}

/// The largest context in `1..=max` whose KV cache, as `bytes` reports it,
/// fits in `budget`. `None` when not even one position fits.
///
/// `bytes` must never fall as the context grows, which holds for every cache
/// that only ever stores more positions.
pub fn largest_context_within(
    max: usize,
    budget: usize,
    bytes: impl Fn(usize) -> Option<usize>,
) -> Option<usize> {
    let fits = |context: usize| bytes(context).is_some_and(|used| used <= budget);
    if max == 0 || !fits(1) {
        return None;
    }
    if fits(max) {
        return Some(max);
    }
    let (mut lo, mut hi) = (1, max);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

#[cfg(test)]
mod tests {
    use super::HiddenTaps;

    #[test]
    fn hidden_taps_slots_and_rows() {
        let mut taps = HiddenTaps::default();
        assert!(!taps.enabled());
        assert_eq!(taps.slot_for(-1), -1);
        taps.configure(&[-1, 1, 3], 2, 4, 3).expect("configure");
        assert!(taps.enabled());
        assert_eq!(taps.slot_for(-1), 0);
        assert_eq!(taps.slot_for(0), -1);
        assert_eq!(taps.slot_for(1), 1);
        assert_eq!(taps.slot_for(3), 2);
        assert_eq!(taps.slot_for(4), -1);
        assert_eq!(taps.rows(), 0);
        taps.store(1, 0, &[1.0, 2.0, 3.0]);
        taps.store(3, 1, &[4.0, 5.0, 6.0]);
        assert_eq!(taps.rows(), 2);
        assert_eq!(taps.row(1, 0), Some(&[1.0, 2.0, 3.0][..]));
        assert_eq!(taps.row(2, 1), Some(&[4.0, 5.0, 6.0][..]));
        // An untapped layer or out-of-range row is ignored.
        taps.store(0, 0, &[9.0, 9.0, 9.0]);
        taps.store(1, 2, &[9.0, 9.0, 9.0]);
        assert_eq!(taps.row(0, 0), Some(&[0.0, 0.0, 0.0][..]));
        taps.reset_rows();
        assert_eq!(taps.rows(), 0);
    }

    #[test]
    fn hidden_tap_lists_are_validated() {
        let mut taps = HiddenTaps::default();
        assert!(taps.configure(&[0, 0], 1, 4, 3).is_err());
        assert!(taps.configure(&[4], 1, 4, 3).is_err());
        assert!(taps.configure(&[-2], 1, 4, 3).is_err());
        assert!(taps.configure(&[0], 0, 4, 3).is_err());
        taps.configure(&[], 1, 4, 3).expect("empty disables");
        assert!(!taps.enabled());
        assert!(taps.host().is_empty());
    }

    #[test]
    fn stacked_slots_named_exposes_expert_stack_dimensions() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
        let mut instance =
            crate::loader::load_model(&path, 0, &crate::loader::LoadOptions::default())
                .expect("load tiny qwen4");
        let gate_up = "model.language_model.layers.0.mlp.experts.gate_up_proj";
        let down = "model.language_model.layers.0.mlp.experts.down_proj";
        let (experts, gate_rows, hidden) = {
            let mut slots = instance.stacked_slots_named(gate_up);
            assert_eq!(slots.len(), 1);
            let slot = &mut slots[0];
            assert_eq!(slot.name, gate_up);
            (slot.experts, slot.rows_per_expert, slot.cols)
        };
        assert!(experts > 1);
        assert_eq!(gate_rows % 2, 0);
        let intermediate = gate_rows / 2;
        let mut down_slots = instance.stacked_slots_named(down);
        assert_eq!(down_slots.len(), 1);
        let down_slot = &mut down_slots[0];
        assert_eq!(down_slot.experts, experts);
        assert_eq!(down_slot.rows_per_expert, hidden);
        assert_eq!(down_slot.cols, intermediate);
        assert!(instance.stacked_slots_named("no.such.tensor").is_empty());
    }

    #[test]
    fn stacked_slots_named_exposes_mistral5_latent_expert_stack_dimensions() {
        use super::{
            DsaIndexerMode, LatentMoeExperts, LatentShortcutMoeLayer, LoadedVec, Mistral5Ffn,
            Mistral5Layer, StackedLatentExperts, StackedMat, Weight, WideResidualConn,
        };
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
        let mut instance =
            crate::loader::load_model(&path, 0, &crate::loader::LoadOptions::default())
                .expect("load tiny qwen4");
        let w1_mat = crate::model::Mat::from_owned(8, 64, mcf::DType::F32, vec![0u8; 8 * 64 * 4])
            .expect("w1 mat");
        let w2_mat = crate::model::Mat::from_owned(128, 4, mcf::DType::F32, vec![0u8; 128 * 4 * 4])
            .expect("w2 mat");
        let dummy = Weight::Dense {
            name: "dummy".to_string(),
            mat: crate::model::Mat::from_owned(64, 64, mcf::DType::F32, vec![0u8; 64 * 64 * 4])
                .expect("dummy mat"),
        };
        let lv = |name: &str, values: Vec<f32>| LoadedVec {
            name: name.to_string(),
            dtype: mcf::DType::F32,
            values,
        };
        let make_conn = || WideResidualConn {
            read_logit: lv("r", vec![0.0]),
            write_logit: lv("w", vec![0.0]),
            retention_logit: lv("ret", vec![0.0]),
        };
        instance.layers[0].mistral5 = Some(Box::new(Mistral5Layer {
            attn_conn: make_conn(),
            dsa_indexer: DsaIndexerMode::None,
            ffn: Mistral5Ffn::Moe {
                ffn_conn: make_conn(),
                ffn_norm: None,
                moe: Box::new(LatentShortcutMoeLayer {
                    shortcut_read_logit: lv("sr", vec![0.0]),
                    shortcut_pre_norm: lv("sn", vec![1.0; 64]),
                    down_proj: dummy.clone(),
                    latent_norm: None,
                    up_proj: dummy.clone(),
                    router: dummy,
                    router_biases: None,
                    top_k: 1,
                    routed_scale: 1.0,
                    router_bias_in_logit_space: false,
                    experts: LatentMoeExperts::Stacked(Box::new(StackedLatentExperts {
                        w1_name: "layers.3.experts.w1.weight".to_string(),
                        w2_name: "layers.3.experts.w2.weight".to_string(),
                        w1: StackedMat::Dense(w1_mat),
                        w2: StackedMat::Dense(w2_mat),
                        experts: 2,
                        expert_hidden: 4,
                        latent: 64,
                    })),
                    shared: None,
                }),
            },
        }));
        let s1 = instance.stacked_slots_named("layers.3.experts.w1.weight");
        assert_eq!(s1.len(), 1);
        assert_eq!(
            (s1[0].experts, s1[0].rows_per_expert, s1[0].cols),
            (2, 4, 64)
        );
        let s2 = instance.stacked_slots_named("layers.3.experts.w2.weight");
        assert_eq!(s2.len(), 1);
        assert_eq!(
            (s2[0].experts, s2[0].rows_per_expert, s2[0].cols),
            (2, 64, 4)
        );
    }

    #[test]
    fn resolve_optional_loop_passes_ignores_non_looped_and_clamps_looped() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
        let mut cfg = crate::loader::load_model(&path, 0, &crate::loader::LoadOptions::default())
            .expect("load tiny qwen4")
            .config;
        cfg.loop_layer_start = 0;
        cfg.loop_layer_end = 0;
        cfg.loop_passes_max = 0;
        cfg.latent_loop = None;
        assert_eq!(cfg.resolve_optional_loop_passes(2), None);

        // Fixed-depth block-residual looped model (e.g. Inkling-2-Mini, is_varloop=false)
        // keeps its trained pass count under a server-wide `--loops` setting.
        cfg.loop_layer_start = 6;
        cfg.loop_layer_end = 18;
        cfg.loop_passes_max = 3;
        assert_eq!(cfg.resolve_optional_loop_passes(2), None);
        assert_eq!(cfg.resolve_optional_loop_passes(5), None);

        // Latent-looped model (e.g. Dory2.0 with default 4, max 4 loops).
        cfg.loop_layer_start = 0;
        cfg.loop_layer_end = 0;
        cfg.loop_passes_max = 0;
        cfg.latent_loop = Some(super::LatentLoopConfig {
            n_input_layers: 2,
            n_recurrent_layers: 12,
            n_output_layers: 2,
            default_loops: 4,
            max_loops: 4,
            cond_hidden_size: 16,
            adapter_rank: 0,
            input_mixing: false,
            kv_mode: super::LoopKvMode::PerLoop,
        });
        assert_eq!(cfg.resolve_optional_loop_passes(2), Some(2));
        assert_eq!(cfg.resolve_optional_loop_passes(8), Some(4));
    }
}
